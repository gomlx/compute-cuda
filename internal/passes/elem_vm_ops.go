// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"encoding/binary"
	"math"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
)

const (
	// maxMultiElemVMElements is the maximum per-tensor element count eligible for
	// horizontal multi-tensor batching. Larger tensors (> 256 KiB FP32) already saturate GPU SMs.
	maxMultiElemVMElements = 65536
)

// FusedElemVMSpec describes a single fused point-wise multi-input / multi-output
// register-VM cluster executed by `fused_elem_vm_<domain>` in kernels/gomlx/elem_vm.cu.
//
// The cluster is anchored at leadNode = max(MemberIDs) so all external inputs are
// already materialized and all external consumers run strictly after the lead step.
type FusedElemVMSpec struct {
	Prog               ptx.ElemVMProgram
	Shape              shapes.Shape // output dimensions (all outputs share these dimensions; may be dynamic)
	FullShapeInputSlot int          // index in InputIDs with ModeFull used to resolve concrete dynamic shape at runtime (-1 if static)
	NumInputs          int
	InputIDs           []int // external input node IDs, aligned 1:1 with lead.Inputs
	OutIDs             []int // escaping output node IDs (1..ElemVMMaxOutputs)
	OutShapes          []shapes.Shape
	MemberIDs          []int   // all fused node IDs (sorted ascending)
	ReusePrefs         [][]int // per output slot: preferred mode-0 input slot indices for in-place reuse
	NumRegs            int     // peak VM register count used by Prog (1..ElemVMMaxRegs)
}

// FusedMultiElemVMItem describes one tensor instance inside a horizontal multi-tensor VM batch.
type FusedMultiElemVMItem struct {
	Shape      shapes.Shape
	N          uint32
	VarInSlots []int // indices into batch lead.Inputs corresponding to item.in_ptrs[0..len-1]
	InFullIDs  []int // node IDs of this item's mode-0 (full contiguous) inputs
	OutIDs     []int // escaping output node IDs for this item
	OutShapes  []shapes.Shape
	ReusePrefs [][]int // per output slot: preferred node IDs (mode-0 inputs) for in-place reuse
}

// FusedMultiElemVMSpec describes 2..ElemVMMultiMaxItems independent FusedElemVM clusters
// sharing the exact same bytecode ElemVMProgram, executed together in one GPU launch by
// `fused_multi_tensor_vm_<domain>` in kernels/gomlx/elem_vm.cu.
type FusedMultiElemVMSpec struct {
	Prog         ptx.ElemVMProgram
	NumProgIn    int
	VarSlotMap   [ptx.ElemVMMaxInputs]uint8 // 0xFF => shared, else index in item.VarInSlots
	SharedInSlot [ptx.ElemVMMaxInputs]int   // index into lead.Inputs when VarSlotMap[j]==0xFF, else -1
	Items        []FusedMultiElemVMItem
	AllMemberIDs []int
}

func elemVMDomainForDType(dt dtypes.DType) (uint8, bool) {
	switch dt {
	case dtypes.Float32, dtypes.Float16, dtypes.BFloat16:
		return ptx.ElemVMDomainF32, true
	case dtypes.Float64:
		return ptx.ElemVMDomainF64, true
	case dtypes.Int8:
		return ptx.ElemVMDomainI8, true
	case dtypes.Int16:
		return ptx.ElemVMDomainI16, true
	case dtypes.Int32:
		return ptx.ElemVMDomainI32, true
	case dtypes.Int64:
		return ptx.ElemVMDomainI64, true
	case dtypes.Uint8:
		return ptx.ElemVMDomainU8, true
	case dtypes.Uint16:
		return ptx.ElemVMDomainU16, true
	case dtypes.Uint32:
		return ptx.ElemVMDomainU32, true
	case dtypes.Uint64:
		return ptx.ElemVMDomainU64, true
	case dtypes.Bool:
		return ptx.ElemVMDomainAny, true
	default:
		return 0, false
	}
}

func isElemVMFloatDomain(d uint8) bool {
	return d == ptx.ElemVMDomainF32 || d == ptx.ElemVMDomainF64
}

func isElemVMSignedIntDomain(d uint8) bool {
	return d >= ptx.ElemVMDomainI8 && d <= ptx.ElemVMDomainI64
}

func isElemVMIntDomain(d uint8) bool {
	return d >= ptx.ElemVMDomainI8 && d <= ptx.ElemVMDomainU64
}

func mergeElemVMDomains(a, b uint8) (uint8, bool) {
	if a == b {
		return a, true
	}
	if a == ptx.ElemVMDomainAny {
		return b, true
	}
	if b == ptx.ElemVMDomainAny {
		return a, true
	}
	return 0, false
}

func concreteElemVMDomain(d uint8) uint8 {
	if d == ptx.ElemVMDomainAny {
		return ptx.ElemVMDomainF32
	}
	return d
}

func elemVMDTypeMatchesDomain(dt dtypes.DType, domain uint8) bool {
	if dt == dtypes.Bool {
		return true
	}
	if domain == ptx.ElemVMDomainAny {
		return false
	}
	d, ok := elemVMDomainForDType(dt)
	return ok && d == domain
}

// elemVMNodeOp maps an eligible IR node to its ElemVM opcode and compute domain.
// Returns ok=false if the node cannot be represented inside an ElemVM cluster.
// Integer and pure-Bool scalar nodes are excluded so host-cached scalar int/bool propagation
// (hasHostScalarInt / hasHostScalarBool) and hostOnly dynamic-shape arithmetic remain intact,
// while float-domain scalar chains (e.g. DynamicQuantizeLinear scale/zero-point computation)
// are allowed to fuse as long as no non-float scalar escapes the cluster.
func elemVMNodeOp(node *Node) (op uint8, domain uint8, ok bool) {
	if !node.Shape.Ok() || node.Shape.IsZeroSize() {
		return 0, 0, false
	}
	op, domain, ok = elemVMNodeOpCore(node)
	if !ok {
		return 0, 0, false
	}
	if !node.Shape.IsDynamic() && node.Shape.Size() == 1 && !isElemVMFloatDomain(domain) {
		return 0, 0, false
	}
	return op, domain, true
}

func elemVMNodeOpCore(node *Node) (op uint8, domain uint8, ok bool) {
	dt := node.Shape.DType
	d, dOK := elemVMDomainForDType(dt)
	if !dOK {
		return 0, 0, false
	}

	switch node.OpType {
	// --- Unary float-only ops ---
	case compute.OpTypeSqrt:
		return ptx.VMOpSqrt, d, isElemVMFloatDomain(d) && len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt
	case compute.OpTypeRsqrt:
		return ptx.VMOpRsqrt, d, isElemVMFloatDomain(d) && len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt
	case compute.OpTypeExp:
		return ptx.VMOpExp, d, isElemVMFloatDomain(d) && len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt
	case compute.OpTypeExpm1:
		return ptx.VMOpExpm1, d, isElemVMFloatDomain(d) && len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt
	case compute.OpTypeLog:
		return ptx.VMOpLog, d, isElemVMFloatDomain(d) && len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt
	case compute.OpTypeLog1p:
		return ptx.VMOpLog1p, d, isElemVMFloatDomain(d) && len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt
	case compute.OpTypeSin:
		return ptx.VMOpSin, d, isElemVMFloatDomain(d) && len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt
	case compute.OpTypeCos:
		return ptx.VMOpCos, d, isElemVMFloatDomain(d) && len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt
	case compute.OpTypeTanh:
		return ptx.VMOpTanh, d, isElemVMFloatDomain(d) && len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt
	case compute.OpTypeLogistic:
		return ptx.VMOpSigmoid, d, isElemVMFloatDomain(d) && len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt
	case compute.OpTypeFloor:
		return ptx.VMOpFloor, d, isElemVMFloatDomain(d) && len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt
	case compute.OpTypeCeil:
		return ptx.VMOpCeil, d, isElemVMFloatDomain(d) && len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt
	case compute.OpTypeRound:
		return ptx.VMOpRound, d, isElemVMFloatDomain(d) && len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt
	case compute.OpTypeErf:
		return ptx.VMOpErf, d, isElemVMFloatDomain(d) && len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt

	// --- Unary float predicates -> Bool ---
	case compute.OpTypeIsFinite:
		if dt != dtypes.Bool || len(node.Inputs) != 1 {
			return 0, 0, false
		}
		inDom, inOK := elemVMDomainForDType(node.Inputs[0].Shape.DType)
		return ptx.VMOpIsFinite, inDom, inOK && isElemVMFloatDomain(inDom)
	case compute.OpTypeIsNaN:
		if dt != dtypes.Bool || len(node.Inputs) != 1 {
			return 0, 0, false
		}
		inDom, inOK := elemVMDomainForDType(node.Inputs[0].Shape.DType)
		return ptx.VMOpIsNaN, inDom, inOK && isElemVMFloatDomain(inDom)

	// --- Unary float + integer ops ---
	case compute.OpTypeNeg:
		return ptx.VMOpNeg, d, (isElemVMFloatDomain(d) || isElemVMSignedIntDomain(d)) &&
			len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt
	case compute.OpTypeAbs:
		return ptx.VMOpAbs, d, d != ptx.ElemVMDomainAny &&
			len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt
	case compute.OpTypeSign:
		return ptx.VMOpSign, d, d != ptx.ElemVMDomainAny &&
			len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt

	// --- Unary integer & bool bitwise/logical ops ---
	case compute.OpTypeLogicalNot:
		return ptx.VMOpLogicalNot, ptx.ElemVMDomainAny, dt == dtypes.Bool && len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dtypes.Bool
	case compute.OpTypeBitwiseNot:
		if len(node.Inputs) != 1 || node.Inputs[0].Shape.DType != dt {
			return 0, 0, false
		}
		if dt == dtypes.Bool {
			return ptx.VMOpLogicalNot, ptx.ElemVMDomainAny, true
		}
		return ptx.VMOpBitNot, d, isElemVMIntDomain(d)
	case compute.OpTypeBitCount:
		return ptx.VMOpBitCount, d, isElemVMIntDomain(d) && len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt
	case compute.OpTypeClz:
		return ptx.VMOpClz, d, isElemVMIntDomain(d) && len(node.Inputs) == 1 && node.Inputs[0].Shape.DType == dt

	// --- FusedActivation (single-input float) ---
	case compute.OpTypeFusedActivation:
		if !isElemVMFloatDomain(d) || len(node.Inputs) != 1 || node.Inputs[0].Shape.DType != dt {
			return 0, 0, false
		}
		p, isAct := node.Data.(FusedActivationParams)
		if !isAct {
			return 0, 0, false
		}
		switch p.Cfg.Type {
		case compute.ActivationSigmoid:
			return ptx.VMOpSigmoid, d, true
		case compute.ActivationRelu:
			return ptx.VMOpRelu, d, true
		case compute.ActivationTanh:
			return ptx.VMOpTanh, d, true
		case compute.ActivationSilu:
			return ptx.VMOpSilu, d, true
		case compute.ActivationSoftplus:
			if p.Cfg.Beta == 0 || p.Cfg.Beta == 1 {
				return ptx.VMOpSoftplus, d, true
			}
			return 0, 0, false
		case compute.ActivationRelu2:
			return ptx.VMOpRelu2, d, true
		default:
			return 0, 0, false
		}

	// --- Binary arithmetic ops (all float + integer dtypes) ---
	case compute.OpTypeAdd:
		return ptx.VMOpAdd, d, d != ptx.ElemVMDomainAny && len(node.Inputs) == 2 && node.Inputs[0].Shape.DType == dt && node.Inputs[1].Shape.DType == dt
	case compute.OpTypeSub:
		return ptx.VMOpSub, d, d != ptx.ElemVMDomainAny && len(node.Inputs) == 2 && node.Inputs[0].Shape.DType == dt && node.Inputs[1].Shape.DType == dt
	case compute.OpTypeMul:
		return ptx.VMOpMul, d, d != ptx.ElemVMDomainAny && len(node.Inputs) == 2 && node.Inputs[0].Shape.DType == dt && node.Inputs[1].Shape.DType == dt
	case compute.OpTypeDiv:
		return ptx.VMOpDiv, d, d != ptx.ElemVMDomainAny && len(node.Inputs) == 2 && node.Inputs[0].Shape.DType == dt && node.Inputs[1].Shape.DType == dt
	case compute.OpTypePow:
		return ptx.VMOpPow, d, d != ptx.ElemVMDomainAny && len(node.Inputs) == 2 && node.Inputs[0].Shape.DType == dt && node.Inputs[1].Shape.DType == dt
	case compute.OpTypeRem:
		return ptx.VMOpRem, d, d != ptx.ElemVMDomainAny && len(node.Inputs) == 2 && node.Inputs[0].Shape.DType == dt && node.Inputs[1].Shape.DType == dt
	case compute.OpTypeAtan2:
		return ptx.VMOpAtan2, d, isElemVMFloatDomain(d) && len(node.Inputs) == 2 && node.Inputs[0].Shape.DType == dt && node.Inputs[1].Shape.DType == dt
	case compute.OpTypeMax:
		if len(node.Inputs) != 2 || node.Inputs[0].Shape.DType != dt || node.Inputs[1].Shape.DType != dt {
			return 0, 0, false
		}
		if dt == dtypes.Bool {
			return ptx.VMOpLogOr, ptx.ElemVMDomainAny, true
		}
		return ptx.VMOpMax, d, true
	case compute.OpTypeMin:
		if len(node.Inputs) != 2 || node.Inputs[0].Shape.DType != dt || node.Inputs[1].Shape.DType != dt {
			return 0, 0, false
		}
		if dt == dtypes.Bool {
			return ptx.VMOpLogAnd, ptx.ElemVMDomainAny, true
		}
		return ptx.VMOpMin, d, true

	// --- Binary integer bitwise & shift ops ---
	case compute.OpTypeBitwiseAnd:
		if len(node.Inputs) != 2 || node.Inputs[0].Shape.DType != dt || node.Inputs[1].Shape.DType != dt {
			return 0, 0, false
		}
		if dt == dtypes.Bool {
			return ptx.VMOpLogAnd, ptx.ElemVMDomainAny, true
		}
		return ptx.VMOpBitAnd, d, isElemVMIntDomain(d)
	case compute.OpTypeBitwiseOr:
		if len(node.Inputs) != 2 || node.Inputs[0].Shape.DType != dt || node.Inputs[1].Shape.DType != dt {
			return 0, 0, false
		}
		if dt == dtypes.Bool {
			return ptx.VMOpLogOr, ptx.ElemVMDomainAny, true
		}
		return ptx.VMOpBitOr, d, isElemVMIntDomain(d)
	case compute.OpTypeBitwiseXor:
		if len(node.Inputs) != 2 || node.Inputs[0].Shape.DType != dt || node.Inputs[1].Shape.DType != dt {
			return 0, 0, false
		}
		if dt == dtypes.Bool {
			return ptx.VMOpLogXor, ptx.ElemVMDomainAny, true
		}
		return ptx.VMOpBitXor, d, isElemVMIntDomain(d)
	case compute.OpTypeShiftLeft:
		return ptx.VMOpShl, d, isElemVMIntDomain(d) && len(node.Inputs) == 2 && node.Inputs[0].Shape.DType == dt && node.Inputs[1].Shape.DType == dt
	case compute.OpTypeShiftRightArithmetic:
		return ptx.VMOpShrArith, d, isElemVMIntDomain(d) && len(node.Inputs) == 2 && node.Inputs[0].Shape.DType == dt && node.Inputs[1].Shape.DType == dt
	case compute.OpTypeShiftRightLogical:
		return ptx.VMOpShrLog, d, isElemVMIntDomain(d) && len(node.Inputs) == 2 && node.Inputs[0].Shape.DType == dt && node.Inputs[1].Shape.DType == dt

	// --- Comparisons (all supported dtypes -> Bool) ---
	case compute.OpTypeEqual, compute.OpTypeNotEqual,
		compute.OpTypeGreaterThan, compute.OpTypeGreaterOrEqual,
		compute.OpTypeLessThan, compute.OpTypeLessOrEqual:
		if dt != dtypes.Bool || len(node.Inputs) != 2 || node.Inputs[0].Shape.DType != node.Inputs[1].Shape.DType {
			return 0, 0, false
		}
		inDom, inOK := elemVMDomainForDType(node.Inputs[0].Shape.DType)
		if !inOK {
			return 0, 0, false
		}
		switch node.OpType {
		case compute.OpTypeEqual:
			return ptx.VMOpEq, inDom, true
		case compute.OpTypeNotEqual:
			return ptx.VMOpNe, inDom, true
		case compute.OpTypeGreaterThan:
			return ptx.VMOpGt, inDom, true
		case compute.OpTypeGreaterOrEqual:
			return ptx.VMOpGe, inDom, true
		case compute.OpTypeLessThan:
			return ptx.VMOpLt, inDom, true
		case compute.OpTypeLessOrEqual:
			return ptx.VMOpLe, inDom, true
		}

	// --- Logical Bool ops ---
	case compute.OpTypeLogicalAnd:
		return ptx.VMOpLogAnd, ptx.ElemVMDomainAny, dt == dtypes.Bool && len(node.Inputs) == 2 && node.Inputs[0].Shape.DType == dtypes.Bool && node.Inputs[1].Shape.DType == dtypes.Bool
	case compute.OpTypeLogicalOr:
		return ptx.VMOpLogOr, ptx.ElemVMDomainAny, dt == dtypes.Bool && len(node.Inputs) == 2 && node.Inputs[0].Shape.DType == dtypes.Bool && node.Inputs[1].Shape.DType == dtypes.Bool
	case compute.OpTypeLogicalXor:
		return ptx.VMOpLogXor, ptx.ElemVMDomainAny, dt == dtypes.Bool && len(node.Inputs) == 2 && node.Inputs[0].Shape.DType == dtypes.Bool && node.Inputs[1].Shape.DType == dtypes.Bool

	// --- Ternary ops ---
	case compute.OpTypeWhere:
		if len(node.Inputs) != 3 || node.Inputs[0].Shape.DType != dtypes.Bool {
			return 0, 0, false
		}
		if node.Inputs[1].Shape.DType == dt && node.Inputs[2].Shape.DType == dt {
			return ptx.VMOpWhere, d, true
		}
		return 0, 0, false
	case compute.OpTypeClamp:
		return ptx.VMOpClamp, d, d != ptx.ElemVMDomainAny && len(node.Inputs) == 3 &&
			node.Inputs[0].Shape.DType == dt &&
			node.Inputs[1].Shape.DType == dt &&
			node.Inputs[2].Shape.DType == dt

	// --- Within-domain ConvertDType (e.g. F32<->F16<->BF16<->Bool, F64<->Bool, IntK<->Bool) ---
	case compute.OpTypeConvertDType:
		if len(node.Inputs) != 1 {
			return 0, 0, false
		}
		inDom, inOK := elemVMDomainForDType(node.Inputs[0].Shape.DType)
		if !inOK {
			return 0, 0, false
		}
		mergedDom, mOK := mergeElemVMDomains(inDom, d)
		if !mOK {
			return 0, 0, false
		}
		switch dt {
		case dtypes.Bool:
			return ptx.VMOpToBool, mergedDom, true
		case dtypes.Float16:
			return ptx.VMOpRoundF16, mergedDom, true
		case dtypes.BFloat16:
			return ptx.VMOpRoundBF16, mergedDom, true
		default:
			return ptx.VMOpCopy, mergedDom, true
		}
	}
	return 0, 0, false
}

// classifyBroadcastToElemVM checks whether broadcasting srcShape into dstShape via axes
// maps to one of ElemVM's 5 compact index modes (Full, Scalar, Div, Mod, DivMod).
// Dynamic dimensions are supported whenever all divisor/modulo parameters (inner runs) are
// statically known and every copied dynamic axis carries an identical non-empty axis name.
func classifyBroadcastToElemVM(srcShape, dstShape shapes.Shape, axes []int) (mode uint8, p1, p2 uint32, ok bool) {
	if !srcShape.Ok() || !dstShape.Ok() {
		return 0, 0, 0, false
	}
	if srcShape.IsZeroSize() || dstShape.IsZeroSize() {
		return 0, 0, 0, false
	}
	if !srcShape.IsDynamic() && srcShape.Size() == 1 {
		return ptx.ElemVMModeScalar, 0, 0, true
	}
	if len(axes) != srcShape.Rank() {
		return 0, 0, 0, false
	}

	// Mark which non-trivial (>1 or dynamic) dst axes receive copied src axes, verifying ascending order.
	dstRank := dstShape.Rank()
	copied := make([]bool, dstRank)
	prevOut := -1
	for inAxis, outAxis := range axes {
		if outAxis < 0 || outAxis >= dstRank {
			return 0, 0, 0, false
		}
		srcDim := srcShape.Dimensions[inAxis]
		dstDim := dstShape.Dimensions[outAxis]
		if srcDim == 1 {
			continue
		}
		if srcDim == shapes.DynamicDim {
			// A dynamic source axis is safely copied only when it shares a named dynamic axis
			// with dst (guaranteeing srcDim == dstDim rather than runtime size-1 broadcasting).
			srcName := srcShape.AxisName(inAxis)
			if dstDim != shapes.DynamicDim || srcName == "" || srcName != dstShape.AxisName(outAxis) {
				return 0, 0, 0, false
			}
		} else if srcDim != dstDim {
			return 0, 0, 0, false
		}
		if outAxis <= prevOut {
			// Transposing broadcast not representable as contiguous div/mod.
			return 0, 0, 0, false
		}
		prevOut = outAxis
		copied[outAxis] = true
	}

	// Collapse consecutive copied / broadcast non-trivial runs.
	type run struct {
		isCopied  bool
		isDynamic bool
		size      int
	}
	var runs []run
	for d, dim := range dstShape.Dimensions {
		if dim == 1 {
			continue
		}
		c := copied[d]
		dyn := dim == shapes.DynamicDim
		if len(runs) > 0 && runs[len(runs)-1].isCopied == c {
			if dyn {
				runs[len(runs)-1].isDynamic = true
			} else if !runs[len(runs)-1].isDynamic {
				runs[len(runs)-1].size *= dim
			}
		} else {
			sz := dim
			if dyn {
				sz = 0
			}
			runs = append(runs, run{isCopied: c, isDynamic: dyn, size: sz})
		}
	}
	if len(runs) == 0 {
		return ptx.ElemVMModeScalar, 0, 0, true
	}
	if len(runs) == 1 {
		if runs[0].isCopied {
			if !srcShape.IsDynamic() && !dstShape.IsDynamic() && srcShape.Size() != dstShape.Size() {
				return 0, 0, 0, false
			}
			return ptx.ElemVMModeFull, 0, 0, true
		}
		return ptx.ElemVMModeScalar, 0, 0, true
	}
	if len(runs) == 2 {
		if runs[0].isCopied && !runs[1].isCopied {
			if runs[1].isDynamic || runs[1].size <= 0 || runs[1].size > math.MaxUint32 {
				return 0, 0, 0, false
			}
			return ptx.ElemVMModeDiv, uint32(runs[1].size), 0, true
		}
		if !runs[0].isCopied && runs[1].isCopied {
			if runs[1].isDynamic || runs[1].size <= 0 || runs[1].size > math.MaxUint32 {
				return 0, 0, 0, false
			}
			return ptx.ElemVMModeMod, uint32(runs[1].size), 0, true
		}
	}
	if len(runs) == 3 && !runs[0].isCopied && runs[1].isCopied && !runs[2].isCopied {
		if runs[1].isDynamic || runs[2].isDynamic || runs[1].size <= 0 || runs[2].size <= 0 ||
			runs[2].size > math.MaxUint32 || runs[1].size > math.MaxUint32 {
			return 0, 0, 0, false
		}
		return ptx.ElemVMModeDivMod, uint32(runs[2].size), uint32(runs[1].size), true
	}
	if len(runs) == 3 && runs[0].isCopied && !runs[1].isCopied && runs[2].isCopied {
		if runs[1].isDynamic || runs[2].isDynamic || runs[1].size <= 0 || runs[2].size <= 0 {
			return 0, 0, 0, false
		}
		outerStride := int64(runs[1].size) * int64(runs[2].size)
		if runs[2].size > math.MaxUint32 || outerStride > math.MaxUint32 {
			return 0, 0, 0, false
		}
		return ptx.ElemVMModeOuterInner, uint32(runs[2].size), uint32(outerStride), true
	}
	return 0, 0, 0, false
}

// shapesHaveSameSymbolicDims reports whether a and b have identical rank and dimensions,
// requiring matching non-empty AxisNames on any DynamicDim axis so unrelated dynamic tensors
// are never falsely treated as identical.
func shapesHaveSameSymbolicDims(a, b shapes.Shape) bool {
	if a.Rank() != b.Rank() {
		return false
	}
	for i, da := range a.Dimensions {
		db := b.Dimensions[i]
		if da != db {
			return false
		}
		if da == shapes.DynamicDim {
			na, nb := a.AxisName(i), b.AxisName(i)
			if na == "" || nb == "" || na != nb {
				return false
			}
		}
	}
	return true
}

// resolveElemVMExternalInput maps an external operand node (possibly a BroadcastInDim,
// DynamicBroadcastInDim, or right-aligned NumPy-broadcasted operand) to its underlying source
// node and ElemVM mode, verifying that the source dtype is loadable by `domain`.
func resolveElemVMExternalInput(opIn *Node, targetShape shapes.Shape, domain uint8) (src *Node, mode uint8, p1, p2 uint32, foldedBcast bool, ok bool) {
	if !opIn.Shape.Ok() {
		return nil, 0, 0, 0, false, false
	}
	if (opIn.OpType == compute.OpTypeBroadcastInDim || opIn.OpType == compute.OpTypeDynamicBroadcastInDim) &&
		len(opIn.Inputs) >= 1 && opIn.Shape.EqualDimensions(targetShape) {
		bSrc := opIn.Inputs[0]
		if bp, hasAxes := opIn.Data.(BroadcastAxesProvider); hasAxes {
			if _, dtOK := ptx.ElemVMDTypeCode(bSrc.Shape.DType); dtOK && elemVMDTypeMatchesDomain(bSrc.Shape.DType, domain) {
				if m, d1, d2, mOK := classifyBroadcastToElemVM(bSrc.Shape, targetShape, bp.GetBroadcastAxes()); mOK {
					return bSrc, m, d1, d2, true, true
				}
			}
		}
	}
	if _, dtOK := ptx.ElemVMDTypeCode(opIn.Shape.DType); !dtOK || !elemVMDTypeMatchesDomain(opIn.Shape.DType, domain) {
		return nil, 0, 0, 0, false, false
	}
	if !opIn.Shape.IsDynamic() && opIn.Shape.Size() == 1 {
		return opIn, ptx.ElemVMModeScalar, 0, 0, false, true
	}
	if opIn.Shape.EqualDimensions(targetShape) {
		// Elementwise ops in compute require matching runtime dims on equal-rank operands
		// (unless a size-1 dim is broadcast, which EqualDimensions already rules out when dims match).
		// For dynamic dims, verify no unnamed dynamic mismatch by relying on the op's own input contract.
		return opIn, ptx.ElemVMModeFull, 0, 0, false, true
	}
	if opIn.Shape.Rank() <= targetShape.Rank() {
		axes := make([]int, opIn.Shape.Rank())
		off := targetShape.Rank() - opIn.Shape.Rank()
		for i := range axes {
			axes[i] = off + i
		}
		if m, d1, d2, mOK := classifyBroadcastToElemVM(opIn.Shape, targetShape, axes); mOK {
			return opIn, m, d1, d2, false, true
		}
	}
	return nil, 0, 0, 0, false, false
}

// extractInlineScalarConst evaluates host-backed scalar constants (and trivial pure-constant
// scalar expressions like OneMinus(beta1) or 2*l2) for `domain`, returning the 64-bit
// bit-encoded value expected by ElemVMProgram.Consts.
func extractInlineScalarConst(node *Node, domain uint8) (uint64, bool) {
	if node == nil || !node.Shape.Ok() || node.Shape.IsDynamic() || node.Shape.Size() != 1 {
		return 0, false
	}
	switch domain {
	case ptx.ElemVMDomainF32:
		if f, ok := evalInlineScalarFloat32(node, 0); ok {
			return uint64(math.Float32bits(f)), true
		}
		return 0, false
	case ptx.ElemVMDomainF64:
		if d, ok := evalInlineScalarFloat64(node, 0); ok {
			return math.Float64bits(d), true
		}
		return 0, false
	default:
		if isElemVMIntDomain(domain) {
			return evalInlineScalarInt(node, domain, 0)
		}
		return 0, false
	}
}

func evalInlineScalarFloat32(node *Node, depth int) (float32, bool) {
	if node == nil || depth > 6 || !node.Shape.Ok() || node.Shape.IsDynamic() || node.Shape.Size() != 1 {
		return 0, false
	}
	dt := node.Shape.DType
	switch node.OpType {
	case compute.OpTypeConstant:
		switch dt {
		case dtypes.Float32:
			if len(node.ConstBytes) == 4 {
				return math.Float32frombits(binary.LittleEndian.Uint32(node.ConstBytes)), true
			}
		case dtypes.Float16:
			if len(node.ConstBytes) == 2 {
				return float16.FromBits(binary.LittleEndian.Uint16(node.ConstBytes)).Float32(), true
			}
		case dtypes.BFloat16:
			if len(node.ConstBytes) == 2 {
				return bfloat16.FromBits(binary.LittleEndian.Uint16(node.ConstBytes)).Float32(), true
			}
		case dtypes.Bool:
			if len(node.ConstBytes) == 1 {
				if node.ConstBytes[0] != 0 {
					return 1.0, true
				}
				return 0.0, true
			}
		}
		return 0, false
	case compute.OpTypeReshape, compute.OpTypeIdentity, compute.OpTypeBroadcastInDim:
		if len(node.Inputs) == 1 {
			return evalInlineScalarFloat32(node.Inputs[0], depth+1)
		}
	case compute.OpTypeNeg:
		if dt == dtypes.Float32 && len(node.Inputs) == 1 {
			if a, ok := evalInlineScalarFloat32(node.Inputs[0], depth+1); ok {
				return -a, true
			}
		}
	case compute.OpTypeAdd, compute.OpTypeSub, compute.OpTypeMul, compute.OpTypeDiv:
		if dt == dtypes.Float32 && len(node.Inputs) == 2 {
			a, okA := evalInlineScalarFloat32(node.Inputs[0], depth+1)
			b, okB := evalInlineScalarFloat32(node.Inputs[1], depth+1)
			if !okA || !okB {
				return 0, false
			}
			switch node.OpType {
			case compute.OpTypeAdd:
				return a + b, true
			case compute.OpTypeSub:
				return a - b, true
			case compute.OpTypeMul:
				return a * b, true
			case compute.OpTypeDiv:
				return a / b, true
			}
		}
	}
	return 0, false
}

func evalInlineScalarFloat64(node *Node, depth int) (float64, bool) {
	if node == nil || depth > 6 || !node.Shape.Ok() || node.Shape.IsDynamic() || node.Shape.Size() != 1 {
		return 0, false
	}
	dt := node.Shape.DType
	switch node.OpType {
	case compute.OpTypeConstant:
		switch dt {
		case dtypes.Float64:
			if len(node.ConstBytes) == 8 {
				return math.Float64frombits(binary.LittleEndian.Uint64(node.ConstBytes)), true
			}
		case dtypes.Bool:
			if len(node.ConstBytes) == 1 {
				if node.ConstBytes[0] != 0 {
					return 1.0, true
				}
				return 0.0, true
			}
		}
		return 0, false
	case compute.OpTypeReshape, compute.OpTypeIdentity, compute.OpTypeBroadcastInDim:
		if len(node.Inputs) == 1 {
			return evalInlineScalarFloat64(node.Inputs[0], depth+1)
		}
	case compute.OpTypeNeg:
		if dt == dtypes.Float64 && len(node.Inputs) == 1 {
			if a, ok := evalInlineScalarFloat64(node.Inputs[0], depth+1); ok {
				return -a, true
			}
		}
	case compute.OpTypeAdd, compute.OpTypeSub, compute.OpTypeMul, compute.OpTypeDiv:
		if dt == dtypes.Float64 && len(node.Inputs) == 2 {
			a, okA := evalInlineScalarFloat64(node.Inputs[0], depth+1)
			b, okB := evalInlineScalarFloat64(node.Inputs[1], depth+1)
			if !okA || !okB {
				return 0, false
			}
			switch node.OpType {
			case compute.OpTypeAdd:
				return a + b, true
			case compute.OpTypeSub:
				return a - b, true
			case compute.OpTypeMul:
				return a * b, true
			case compute.OpTypeDiv:
				return a / b, true
			}
		}
	}
	return 0, false
}

func evalInlineScalarInt(node *Node, domain uint8, depth int) (uint64, bool) {
	if node == nil || depth > 6 || !node.Shape.Ok() || node.Shape.IsDynamic() || node.Shape.Size() != 1 {
		return 0, false
	}
	dt := node.Shape.DType
	if !elemVMDTypeMatchesDomain(dt, domain) {
		return 0, false
	}
	switch node.OpType {
	case compute.OpTypeConstant:
		switch dt {
		case dtypes.Bool:
			if len(node.ConstBytes) == 1 {
				if node.ConstBytes[0] != 0 {
					return 1, true
				}
				return 0, true
			}
		case dtypes.Int8:
			if len(node.ConstBytes) == 1 {
				return uint64(int64(int8(node.ConstBytes[0]))), true
			}
		case dtypes.Int16:
			if len(node.ConstBytes) == 2 {
				return uint64(int64(int16(binary.LittleEndian.Uint16(node.ConstBytes)))), true
			}
		case dtypes.Int32:
			if len(node.ConstBytes) == 4 {
				return uint64(int64(int32(binary.LittleEndian.Uint32(node.ConstBytes)))), true
			}
		case dtypes.Int64:
			if len(node.ConstBytes) == 8 {
				return binary.LittleEndian.Uint64(node.ConstBytes), true
			}
		case dtypes.Uint8:
			if len(node.ConstBytes) == 1 {
				return uint64(node.ConstBytes[0]), true
			}
		case dtypes.Uint16:
			if len(node.ConstBytes) == 2 {
				return uint64(binary.LittleEndian.Uint16(node.ConstBytes)), true
			}
		case dtypes.Uint32:
			if len(node.ConstBytes) == 4 {
				return uint64(binary.LittleEndian.Uint32(node.ConstBytes)), true
			}
		case dtypes.Uint64:
			if len(node.ConstBytes) == 8 {
				return binary.LittleEndian.Uint64(node.ConstBytes), true
			}
		}
		return 0, false
	case compute.OpTypeReshape, compute.OpTypeIdentity, compute.OpTypeBroadcastInDim:
		if len(node.Inputs) == 1 {
			return evalInlineScalarInt(node.Inputs[0], domain, depth+1)
		}
	}
	return 0, false
}
