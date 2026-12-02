// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"encoding/binary"
	"math"
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
)

const (
	// Maximum per-tensor element count eligible for horizontal multi-tensor batching.
	// Larger tensors (> 256 KiB FP32) already saturate GPU SMs on their own.
	maxMultiElemVMElements = 65536
)

// fusedElemVMSpec describes a single fused point-wise multi-input / multi-output
// register-VM cluster executed by `fused_elem_vm` in kernels/gomlx/elem_vm.cu.
//
// The cluster is anchored at leadNode = max(memberIDs) so all external inputs are
// already materialized and all external consumers run strictly after the lead step.
type fusedElemVMSpec struct {
	prog       ptx.ElemVMProgram
	shape      shapes.Shape // output dimensions (all outputs share these dimensions)
	numInputs  int
	inputIDs   []int   // external input irNode IDs, aligned 1:1 with lead.inputs
	outIDs     []int   // escaping output irNode IDs (1..ElemVMMaxOutputs)
	outShapes  []shapes.Shape
	memberIDs  []int   // all fused irNode IDs (sorted ascending)
	reusePrefs [][]int // per output slot: preferred mode-0 input slot indices for in-place reuse
}

// fusedMultiElemVMItem describes one tensor instance inside a horizontal multi-tensor VM batch.
type fusedMultiElemVMItem struct {
	shape      shapes.Shape
	n          uint32
	varInSlots []int   // indices into batch lead.inputs corresponding to item.in_ptrs[0..len-1]
	inFullIDs  []int   // irNode IDs of this item's mode-0 (full contiguous) inputs
	outIDs     []int   // escaping output irNode IDs for this item
	outShapes  []shapes.Shape
	reusePrefs [][]int // per output slot: preferred irNode IDs (mode-0 inputs) for in-place reuse
}

// fusedMultiElemVMSpec describes 2..ElemVMMultiMaxItems independent fusedElemVM clusters
// sharing the exact same bytecode ElemVMProgram, executed together in one GPU launch by
// `fused_multi_tensor_vm` in kernels/gomlx/elem_vm.cu.
type fusedMultiElemVMSpec struct {
	prog         ptx.ElemVMProgram
	numProgIn    int
	varSlotMap   [ptx.ElemVMMaxInputs]uint8 // 0xFF => shared, else index in item.varInSlots
	sharedInSlot [ptx.ElemVMMaxInputs]int   // index into lead.inputs when varSlotMap[j]==0xFF, else -1
	items        []fusedMultiElemVMItem
	allMemberIDs []int
}

// fuseElementwiseSubgraphsPass performs two coordinated compile-time optimizations:
//
//  1. Vertical + Diamond + Multi-Output Point-Wise DAG Fusion:
//     Partitions eligible static-shape elementwise graphs across all non-complex dtypes
//     (Float32/Float16/BFloat16, Float64, Int8/16/32/64, Uint8/16/32/64, and Bool) — folding
//     BroadcastInDim operands into 5 compact index modes plus inline scalar constants — into
//     cycle-free `fusedElemVMSpec` clusters executed by `fused_elem_vm_<domain>`.
//
//  2. Horizontal Multi-Tensor Batching (foreach / multi_tensor_apply):
//     Groups independent small clusters (N <= 65536) sharing the exact same `ElemVMProgram`
//     (e.g., all Adam/AdamW variable updates across a model) into a single
//     `fusedMultiElemVMSpec` executed by `fused_multi_tensor_vm_<domain>`.
//
// Runs at priority 60 — after all domain-specific passes (ScalarBroadcastFold, FuseActMul,
// FuseConvBiasAct, FuseSiblingDense, FuseLayerNormResidual) so specialized cuBLASLt/cuDNN/
// LayerNorm fusions take precedence.
type fuseElementwiseSubgraphsPass struct{}

func (*fuseElementwiseSubgraphsPass) Name() string { return "FuseElementwiseSubgraphs" }

func init() {
	registerGraphPass(60, &fuseElementwiseSubgraphsPass{})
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
func elemVMNodeOp(node *irNode) (op uint8, domain uint8, ok bool) {
	if !node.shape.Ok() || node.shape.IsDynamic() || node.shape.IsZeroSize() {
		return 0, 0, false
	}
	dt := node.shape.DType
	d, dOK := elemVMDomainForDType(dt)
	if !dOK {
		return 0, 0, false
	}

	switch node.opType {
	// --- Unary float-only ops ---
	case compute.OpTypeSqrt:
		return ptx.VMOpSqrt, d, isElemVMFloatDomain(d) && len(node.inputs) == 1 && node.inputs[0].shape.DType == dt
	case compute.OpTypeRsqrt:
		return ptx.VMOpRsqrt, d, isElemVMFloatDomain(d) && len(node.inputs) == 1 && node.inputs[0].shape.DType == dt
	case compute.OpTypeExp:
		return ptx.VMOpExp, d, isElemVMFloatDomain(d) && len(node.inputs) == 1 && node.inputs[0].shape.DType == dt
	case compute.OpTypeExpm1:
		return ptx.VMOpExpm1, d, isElemVMFloatDomain(d) && len(node.inputs) == 1 && node.inputs[0].shape.DType == dt
	case compute.OpTypeLog:
		return ptx.VMOpLog, d, isElemVMFloatDomain(d) && len(node.inputs) == 1 && node.inputs[0].shape.DType == dt
	case compute.OpTypeLog1p:
		return ptx.VMOpLog1p, d, isElemVMFloatDomain(d) && len(node.inputs) == 1 && node.inputs[0].shape.DType == dt
	case compute.OpTypeSin:
		return ptx.VMOpSin, d, isElemVMFloatDomain(d) && len(node.inputs) == 1 && node.inputs[0].shape.DType == dt
	case compute.OpTypeCos:
		return ptx.VMOpCos, d, isElemVMFloatDomain(d) && len(node.inputs) == 1 && node.inputs[0].shape.DType == dt
	case compute.OpTypeTanh:
		return ptx.VMOpTanh, d, isElemVMFloatDomain(d) && len(node.inputs) == 1 && node.inputs[0].shape.DType == dt
	case compute.OpTypeLogistic:
		return ptx.VMOpSigmoid, d, isElemVMFloatDomain(d) && len(node.inputs) == 1 && node.inputs[0].shape.DType == dt
	case compute.OpTypeFloor:
		return ptx.VMOpFloor, d, isElemVMFloatDomain(d) && len(node.inputs) == 1 && node.inputs[0].shape.DType == dt
	case compute.OpTypeCeil:
		return ptx.VMOpCeil, d, isElemVMFloatDomain(d) && len(node.inputs) == 1 && node.inputs[0].shape.DType == dt
	case compute.OpTypeRound:
		return ptx.VMOpRound, d, isElemVMFloatDomain(d) && len(node.inputs) == 1 && node.inputs[0].shape.DType == dt
	case compute.OpTypeErf:
		return ptx.VMOpErf, d, isElemVMFloatDomain(d) && len(node.inputs) == 1 && node.inputs[0].shape.DType == dt

	// --- Unary float predicates -> Bool ---
	case compute.OpTypeIsFinite:
		if dt != dtypes.Bool || len(node.inputs) != 1 {
			return 0, 0, false
		}
		inDom, inOK := elemVMDomainForDType(node.inputs[0].shape.DType)
		return ptx.VMOpIsFinite, inDom, inOK && isElemVMFloatDomain(inDom)
	case compute.OpTypeIsNaN:
		if dt != dtypes.Bool || len(node.inputs) != 1 {
			return 0, 0, false
		}
		inDom, inOK := elemVMDomainForDType(node.inputs[0].shape.DType)
		return ptx.VMOpIsNaN, inDom, inOK && isElemVMFloatDomain(inDom)

	// --- Unary float + integer ops ---
	case compute.OpTypeNeg:
		return ptx.VMOpNeg, d, (isElemVMFloatDomain(d) || isElemVMSignedIntDomain(d)) &&
			len(node.inputs) == 1 && node.inputs[0].shape.DType == dt
	case compute.OpTypeAbs:
		return ptx.VMOpAbs, d, d != ptx.ElemVMDomainAny &&
			len(node.inputs) == 1 && node.inputs[0].shape.DType == dt
	case compute.OpTypeSign:
		return ptx.VMOpSign, d, d != ptx.ElemVMDomainAny &&
			len(node.inputs) == 1 && node.inputs[0].shape.DType == dt

	// --- Unary integer & bool bitwise/logical ops ---
	case compute.OpTypeLogicalNot:
		return ptx.VMOpLogicalNot, ptx.ElemVMDomainAny, dt == dtypes.Bool && len(node.inputs) == 1 && node.inputs[0].shape.DType == dtypes.Bool
	case compute.OpTypeBitwiseNot:
		if len(node.inputs) != 1 || node.inputs[0].shape.DType != dt {
			return 0, 0, false
		}
		if dt == dtypes.Bool {
			return ptx.VMOpLogicalNot, ptx.ElemVMDomainAny, true
		}
		return ptx.VMOpBitNot, d, isElemVMIntDomain(d)
	case compute.OpTypeBitCount:
		return ptx.VMOpBitCount, d, isElemVMIntDomain(d) && len(node.inputs) == 1 && node.inputs[0].shape.DType == dt
	case compute.OpTypeClz:
		return ptx.VMOpClz, d, isElemVMIntDomain(d) && len(node.inputs) == 1 && node.inputs[0].shape.DType == dt

	// --- FusedActivation (single-input float) ---
	case compute.OpTypeFusedActivation:
		if !isElemVMFloatDomain(d) || len(node.inputs) != 1 || node.inputs[0].shape.DType != dt {
			return 0, 0, false
		}
		p, isAct := node.data.(fusedActivationParams)
		if !isAct {
			return 0, 0, false
		}
		switch p.cfg.Type {
		case compute.ActivationSigmoid:
			return ptx.VMOpSigmoid, d, true
		case compute.ActivationRelu:
			return ptx.VMOpRelu, d, true
		case compute.ActivationTanh:
			return ptx.VMOpTanh, d, true
		case compute.ActivationSilu:
			return ptx.VMOpSilu, d, true
		default:
			return 0, 0, false
		}

	// --- Binary arithmetic ops (all float + integer dtypes) ---
	case compute.OpTypeAdd:
		return ptx.VMOpAdd, d, d != ptx.ElemVMDomainAny && len(node.inputs) == 2 && node.inputs[0].shape.DType == dt && node.inputs[1].shape.DType == dt
	case compute.OpTypeSub:
		return ptx.VMOpSub, d, d != ptx.ElemVMDomainAny && len(node.inputs) == 2 && node.inputs[0].shape.DType == dt && node.inputs[1].shape.DType == dt
	case compute.OpTypeMul:
		return ptx.VMOpMul, d, d != ptx.ElemVMDomainAny && len(node.inputs) == 2 && node.inputs[0].shape.DType == dt && node.inputs[1].shape.DType == dt
	case compute.OpTypeDiv:
		return ptx.VMOpDiv, d, d != ptx.ElemVMDomainAny && len(node.inputs) == 2 && node.inputs[0].shape.DType == dt && node.inputs[1].shape.DType == dt
	case compute.OpTypePow:
		return ptx.VMOpPow, d, d != ptx.ElemVMDomainAny && len(node.inputs) == 2 && node.inputs[0].shape.DType == dt && node.inputs[1].shape.DType == dt
	case compute.OpTypeRem:
		return ptx.VMOpRem, d, d != ptx.ElemVMDomainAny && len(node.inputs) == 2 && node.inputs[0].shape.DType == dt && node.inputs[1].shape.DType == dt
	case compute.OpTypeAtan2:
		return ptx.VMOpAtan2, d, isElemVMFloatDomain(d) && len(node.inputs) == 2 && node.inputs[0].shape.DType == dt && node.inputs[1].shape.DType == dt
	case compute.OpTypeMax:
		if len(node.inputs) != 2 || node.inputs[0].shape.DType != dt || node.inputs[1].shape.DType != dt {
			return 0, 0, false
		}
		if dt == dtypes.Bool {
			return ptx.VMOpLogOr, ptx.ElemVMDomainAny, true
		}
		return ptx.VMOpMax, d, true
	case compute.OpTypeMin:
		if len(node.inputs) != 2 || node.inputs[0].shape.DType != dt || node.inputs[1].shape.DType != dt {
			return 0, 0, false
		}
		if dt == dtypes.Bool {
			return ptx.VMOpLogAnd, ptx.ElemVMDomainAny, true
		}
		return ptx.VMOpMin, d, true

	// --- Binary integer bitwise & shift ops ---
	case compute.OpTypeBitwiseAnd:
		if len(node.inputs) != 2 || node.inputs[0].shape.DType != dt || node.inputs[1].shape.DType != dt {
			return 0, 0, false
		}
		if dt == dtypes.Bool {
			return ptx.VMOpLogAnd, ptx.ElemVMDomainAny, true
		}
		return ptx.VMOpBitAnd, d, isElemVMIntDomain(d)
	case compute.OpTypeBitwiseOr:
		if len(node.inputs) != 2 || node.inputs[0].shape.DType != dt || node.inputs[1].shape.DType != dt {
			return 0, 0, false
		}
		if dt == dtypes.Bool {
			return ptx.VMOpLogOr, ptx.ElemVMDomainAny, true
		}
		return ptx.VMOpBitOr, d, isElemVMIntDomain(d)
	case compute.OpTypeBitwiseXor:
		if len(node.inputs) != 2 || node.inputs[0].shape.DType != dt || node.inputs[1].shape.DType != dt {
			return 0, 0, false
		}
		if dt == dtypes.Bool {
			return ptx.VMOpLogXor, ptx.ElemVMDomainAny, true
		}
		return ptx.VMOpBitXor, d, isElemVMIntDomain(d)
	case compute.OpTypeShiftLeft:
		return ptx.VMOpShl, d, isElemVMIntDomain(d) && len(node.inputs) == 2 && node.inputs[0].shape.DType == dt && node.inputs[1].shape.DType == dt
	case compute.OpTypeShiftRightArithmetic:
		return ptx.VMOpShrArith, d, isElemVMIntDomain(d) && len(node.inputs) == 2 && node.inputs[0].shape.DType == dt && node.inputs[1].shape.DType == dt
	case compute.OpTypeShiftRightLogical:
		return ptx.VMOpShrLog, d, isElemVMIntDomain(d) && len(node.inputs) == 2 && node.inputs[0].shape.DType == dt && node.inputs[1].shape.DType == dt

	// --- Comparisons (all supported dtypes -> Bool) ---
	case compute.OpTypeEqual, compute.OpTypeNotEqual,
		compute.OpTypeGreaterThan, compute.OpTypeGreaterOrEqual,
		compute.OpTypeLessThan, compute.OpTypeLessOrEqual:
		if dt != dtypes.Bool || len(node.inputs) != 2 || node.inputs[0].shape.DType != node.inputs[1].shape.DType {
			return 0, 0, false
		}
		inDom, inOK := elemVMDomainForDType(node.inputs[0].shape.DType)
		if !inOK {
			return 0, 0, false
		}
		switch node.opType {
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
		return ptx.VMOpLogAnd, ptx.ElemVMDomainAny, dt == dtypes.Bool && len(node.inputs) == 2 && node.inputs[0].shape.DType == dtypes.Bool && node.inputs[1].shape.DType == dtypes.Bool
	case compute.OpTypeLogicalOr:
		return ptx.VMOpLogOr, ptx.ElemVMDomainAny, dt == dtypes.Bool && len(node.inputs) == 2 && node.inputs[0].shape.DType == dtypes.Bool && node.inputs[1].shape.DType == dtypes.Bool
	case compute.OpTypeLogicalXor:
		return ptx.VMOpLogXor, ptx.ElemVMDomainAny, dt == dtypes.Bool && len(node.inputs) == 2 && node.inputs[0].shape.DType == dtypes.Bool && node.inputs[1].shape.DType == dtypes.Bool

	// --- Ternary ops ---
	case compute.OpTypeWhere:
		if len(node.inputs) != 3 || node.inputs[0].shape.DType != dtypes.Bool {
			return 0, 0, false
		}
		if node.inputs[1].shape.DType == dt && node.inputs[2].shape.DType == dt {
			return ptx.VMOpWhere, d, true
		}
		return 0, 0, false
	case compute.OpTypeClamp:
		return ptx.VMOpClamp, d, d != ptx.ElemVMDomainAny && len(node.inputs) == 3 &&
			node.inputs[0].shape.DType == dt &&
			node.inputs[1].shape.DType == dt &&
			node.inputs[2].shape.DType == dt

	// --- Within-domain ConvertDType (e.g. F32<->F16<->BF16<->Bool, F64<->Bool, IntK<->Bool) ---
	case compute.OpTypeConvertDType:
		if len(node.inputs) != 1 {
			return 0, 0, false
		}
		inDom, inOK := elemVMDomainForDType(node.inputs[0].shape.DType)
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
func classifyBroadcastToElemVM(srcShape, dstShape shapes.Shape, axes []int) (mode uint8, p1, p2 uint32, ok bool) {
	if !srcShape.Ok() || !dstShape.Ok() || srcShape.IsDynamic() || dstShape.IsDynamic() {
		return 0, 0, 0, false
	}
	if srcShape.IsZeroSize() || dstShape.IsZeroSize() {
		return 0, 0, 0, false
	}
	srcSize := srcShape.Size()
	dstSize := dstShape.Size()
	if srcSize == 1 {
		return ptx.ElemVMModeScalar, 0, 0, true
	}
	if len(axes) != srcShape.Rank() {
		return 0, 0, 0, false
	}

	// Mark which non-trivial (>1) dst axes receive copied src axes, verifying ascending order.
	dstRank := dstShape.Rank()
	copied := make([]bool, dstRank)
	prevOut := -1
	for inAxis, outAxis := range axes {
		if outAxis < 0 || outAxis >= dstRank {
			return 0, 0, 0, false
		}
		if srcShape.Dimensions[inAxis] == 1 {
			continue
		}
		if srcShape.Dimensions[inAxis] != dstShape.Dimensions[outAxis] {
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
		isCopied bool
		size     int
	}
	var runs []run
	for d, dim := range dstShape.Dimensions {
		if dim <= 1 {
			continue
		}
		c := copied[d]
		if len(runs) > 0 && runs[len(runs)-1].isCopied == c {
			runs[len(runs)-1].size *= dim
		} else {
			runs = append(runs, run{isCopied: c, size: dim})
		}
	}
	if len(runs) == 0 {
		return ptx.ElemVMModeScalar, 0, 0, true
	}
	if len(runs) == 1 {
		if runs[0].isCopied {
			if srcSize == dstSize {
				return ptx.ElemVMModeFull, 0, 0, true
			}
			return 0, 0, 0, false
		}
		return ptx.ElemVMModeScalar, 0, 0, true
	}
	if len(runs) == 2 {
		if runs[0].isCopied && !runs[1].isCopied {
			// [OuterCopied, InnerBroadcast]: in_idx = i / InnerBroadcast
			if runs[1].size > math.MaxUint32 {
				return 0, 0, 0, false
			}
			return ptx.ElemVMModeDiv, uint32(runs[1].size), 0, true
		}
		if !runs[0].isCopied && runs[1].isCopied {
			// [OuterBroadcast, InnerCopied]: in_idx = i % InnerCopied
			if runs[1].size > math.MaxUint32 {
				return 0, 0, 0, false
			}
			return ptx.ElemVMModeMod, uint32(runs[1].size), 0, true
		}
	}
	if len(runs) == 3 && !runs[0].isCopied && runs[1].isCopied && !runs[2].isCopied {
		// [OuterBroadcast, MidCopied, InnerBroadcast]: in_idx = (i / InnerBroadcast) % MidCopied
		if runs[2].size > math.MaxUint32 || runs[1].size > math.MaxUint32 {
			return 0, 0, 0, false
		}
		return ptx.ElemVMModeDivMod, uint32(runs[2].size), uint32(runs[1].size), true
	}
	return 0, 0, 0, false
}

// resolveElemVMExternalInput maps an external operand node (possibly a BroadcastInDim or
// right-aligned NumPy-broadcasted operand) to its underlying source node and ElemVM mode,
// verifying that the source dtype is loadable by `domain`.
func resolveElemVMExternalInput(opIn *irNode, targetShape shapes.Shape, domain uint8) (src *irNode, mode uint8, p1, p2 uint32, foldedBcast bool, ok bool) {
	if !opIn.shape.Ok() || opIn.shape.IsDynamic() {
		return nil, 0, 0, 0, false, false
	}
	// Fold BroadcastInDim feeding directly into the cluster.
	if opIn.opType == compute.OpTypeBroadcastInDim && len(opIn.inputs) == 1 && opIn.shape.EqualDimensions(targetShape) {
		bSrc := opIn.inputs[0]
		if _, dtOK := ptx.ElemVMDTypeCode(bSrc.shape.DType); dtOK && elemVMDTypeMatchesDomain(bSrc.shape.DType, domain) {
			axes := opIn.data.(broadcastInDimParams).broadcastAxes
			if m, d1, d2, mOK := classifyBroadcastToElemVM(bSrc.shape, targetShape, axes); mOK {
				return bSrc, m, d1, d2, true, true
			}
		}
	}
	if _, dtOK := ptx.ElemVMDTypeCode(opIn.shape.DType); !dtOK || !elemVMDTypeMatchesDomain(opIn.shape.DType, domain) {
		return nil, 0, 0, 0, false, false
	}
	if opIn.shape.EqualDimensions(targetShape) {
		return opIn, ptx.ElemVMModeFull, 0, 0, false, true
	}
	if opIn.shape.Size() == 1 {
		return opIn, ptx.ElemVMModeScalar, 0, 0, false, true
	}
	// Right-aligned implicit broadcast (matching ptx.BuildBroadcastSpec).
	if opIn.shape.Rank() <= targetShape.Rank() {
		axes := make([]int, opIn.shape.Rank())
		off := targetShape.Rank() - opIn.shape.Rank()
		for i := range axes {
			axes[i] = off + i
		}
		if m, d1, d2, mOK := classifyBroadcastToElemVM(opIn.shape, targetShape, axes); mOK {
			return opIn, m, d1, d2, false, true
		}
	}
	return nil, 0, 0, 0, false, false
}

// extractInlineScalarConst evaluates host-backed scalar constants (and trivial pure-constant
// scalar expressions like OneMinus(beta1) or 2*l2) for `domain`, returning the 64-bit
// bit-encoded value expected by ElemVMProgram.Consts.
func extractInlineScalarConst(node *irNode, domain uint8) (uint64, bool) {
	if node == nil || !node.shape.Ok() || node.shape.IsDynamic() || node.shape.Size() != 1 {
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

func evalInlineScalarFloat32(node *irNode, depth int) (float32, bool) {
	if node == nil || depth > 6 || !node.shape.Ok() || node.shape.IsDynamic() || node.shape.Size() != 1 {
		return 0, false
	}
	dt := node.shape.DType
	switch node.opType {
	case compute.OpTypeConstant:
		if node.constBuf != nil || node.sharedConst != nil {
			return 0, false
		}
		switch dt {
		case dtypes.Float32:
			if len(node.constBytes) == 4 {
				return math.Float32frombits(binary.LittleEndian.Uint32(node.constBytes)), true
			}
		case dtypes.Float16:
			if len(node.constBytes) == 2 {
				return float16.FromBits(binary.LittleEndian.Uint16(node.constBytes)).Float32(), true
			}
		case dtypes.BFloat16:
			if len(node.constBytes) == 2 {
				return bfloat16.FromBits(binary.LittleEndian.Uint16(node.constBytes)).Float32(), true
			}
		case dtypes.Bool:
			if len(node.constBytes) == 1 {
				if node.constBytes[0] != 0 {
					return 1.0, true
				}
				return 0.0, true
			}
		}
		return 0, false
	case compute.OpTypeReshape, compute.OpTypeIdentity, compute.OpTypeBroadcastInDim:
		if len(node.inputs) == 1 {
			return evalInlineScalarFloat32(node.inputs[0], depth+1)
		}
	case compute.OpTypeNeg:
		if dt == dtypes.Float32 && len(node.inputs) == 1 {
			if a, ok := evalInlineScalarFloat32(node.inputs[0], depth+1); ok {
				return -a, true
			}
		}
	case compute.OpTypeAdd, compute.OpTypeSub, compute.OpTypeMul, compute.OpTypeDiv:
		if dt == dtypes.Float32 && len(node.inputs) == 2 {
			a, okA := evalInlineScalarFloat32(node.inputs[0], depth+1)
			b, okB := evalInlineScalarFloat32(node.inputs[1], depth+1)
			if !okA || !okB {
				return 0, false
			}
			switch node.opType {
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

func evalInlineScalarFloat64(node *irNode, depth int) (float64, bool) {
	if node == nil || depth > 6 || !node.shape.Ok() || node.shape.IsDynamic() || node.shape.Size() != 1 {
		return 0, false
	}
	dt := node.shape.DType
	switch node.opType {
	case compute.OpTypeConstant:
		if node.constBuf != nil || node.sharedConst != nil {
			return 0, false
		}
		switch dt {
		case dtypes.Float64:
			if len(node.constBytes) == 8 {
				return math.Float64frombits(binary.LittleEndian.Uint64(node.constBytes)), true
			}
		case dtypes.Bool:
			if len(node.constBytes) == 1 {
				if node.constBytes[0] != 0 {
					return 1.0, true
				}
				return 0.0, true
			}
		}
		return 0, false
	case compute.OpTypeReshape, compute.OpTypeIdentity, compute.OpTypeBroadcastInDim:
		if len(node.inputs) == 1 {
			return evalInlineScalarFloat64(node.inputs[0], depth+1)
		}
	case compute.OpTypeNeg:
		if dt == dtypes.Float64 && len(node.inputs) == 1 {
			if a, ok := evalInlineScalarFloat64(node.inputs[0], depth+1); ok {
				return -a, true
			}
		}
	case compute.OpTypeAdd, compute.OpTypeSub, compute.OpTypeMul, compute.OpTypeDiv:
		if dt == dtypes.Float64 && len(node.inputs) == 2 {
			a, okA := evalInlineScalarFloat64(node.inputs[0], depth+1)
			b, okB := evalInlineScalarFloat64(node.inputs[1], depth+1)
			if !okA || !okB {
				return 0, false
			}
			switch node.opType {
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

func evalInlineScalarInt(node *irNode, domain uint8, depth int) (uint64, bool) {
	if node == nil || depth > 6 || !node.shape.Ok() || node.shape.IsDynamic() || node.shape.Size() != 1 {
		return 0, false
	}
	dt := node.shape.DType
	if !elemVMDTypeMatchesDomain(dt, domain) {
		return 0, false
	}
	switch node.opType {
	case compute.OpTypeConstant:
		if node.constBuf != nil || node.sharedConst != nil {
			return 0, false
		}
		switch dt {
		case dtypes.Bool:
			if len(node.constBytes) == 1 {
				if node.constBytes[0] != 0 {
					return 1, true
				}
				return 0, true
			}
		case dtypes.Int8:
			if len(node.constBytes) == 1 {
				return uint64(int64(int8(node.constBytes[0]))), true
			}
		case dtypes.Int16:
			if len(node.constBytes) == 2 {
				return uint64(int64(int16(binary.LittleEndian.Uint16(node.constBytes)))), true
			}
		case dtypes.Int32:
			if len(node.constBytes) == 4 {
				return uint64(int64(int32(binary.LittleEndian.Uint32(node.constBytes)))), true
			}
		case dtypes.Int64:
			if len(node.constBytes) == 8 {
				return binary.LittleEndian.Uint64(node.constBytes), true
			}
		case dtypes.Uint8:
			if len(node.constBytes) == 1 {
				return uint64(node.constBytes[0]), true
			}
		case dtypes.Uint16:
			if len(node.constBytes) == 2 {
				return uint64(binary.LittleEndian.Uint16(node.constBytes)), true
			}
		case dtypes.Uint32:
			if len(node.constBytes) == 4 {
				return uint64(binary.LittleEndian.Uint32(node.constBytes)), true
			}
		case dtypes.Uint64:
			if len(node.constBytes) == 8 {
				return binary.LittleEndian.Uint64(node.constBytes), true
			}
		}
		return 0, false
	case compute.OpTypeReshape, compute.OpTypeIdentity, compute.OpTypeBroadcastInDim:
		if len(node.inputs) == 1 {
			return evalInlineScalarInt(node.inputs[0], domain, depth+1)
		}
	}
	return 0, false
}

type elemVMInputKey struct {
	nodeID int
	mode   uint8
	p1     uint32
	p2     uint32
}

// isHalfPrecisionRoundingConsumer reports whether an internal consumer of a Float16/BFloat16
// intermediate node requires the intermediate value to be rounded to its nominal half-precision
// representation before execution (e.g. equality/ordering comparisons, IsFinite/IsNaN overflow
// detection, or explicit ConvertDType).
func isHalfPrecisionRoundingConsumer(op compute.OpType) bool {
	switch op {
	case compute.OpTypeEqual, compute.OpTypeNotEqual,
		compute.OpTypeGreaterThan, compute.OpTypeGreaterOrEqual,
		compute.OpTypeLessThan, compute.OpTypeLessOrEqual,
		compute.OpTypeIsFinite, compute.OpTypeIsNaN,
		compute.OpTypeConvertDType:
		return true
	default:
		return false
	}
}

// compileClusterToElemVM compiles a sorted list of member node IDs into an ElemVMProgram
// using linear-scan register allocation over the 16-register thread-local register file.
// All VMOpStoreOutput instructions are strictly placed at the end of the bytecode stream
// so in-place reuse of mode-0 inputs is always race-free.
func compileClusterToElemVM(
	fn *Function,
	state *compileOptState,
	consumers [][]int,
	capturedBy [][]int,
	members []int,
	targetShape shapes.Shape,
	domain uint8,
) (spec fusedElemVMSpec, foldedAnyBcast bool, ok bool) {
	concreteDomain := concreteElemVMDomain(domain)
	memberSet := make(map[int]int, len(members)) // nodeID -> local index 0..len(members)-1
	for idx, id := range members {
		memberSet[id] = idx
	}

	// 1. Identify escaping outputs (function outputs or consumed outside members)
	//    and check whether any internal F16/BF16 member needs exact rounding for a comparison/cast.
	var outIDs []int
	var outShapes []shapes.Shape
	isEscaping := make([]bool, len(members))
	needsHalfRound := make([]uint8, len(members)) // 0=none, VMOpRoundF16, or VMOpRoundBF16
	for idx, id := range members {
		nodeDT := fn.nodes[id].shape.DType
		escapes := state.isOutput[id] || len(capturedBy[id]) > 0
		for _, cid := range consumers[id] {
			if _, inCluster := memberSet[cid]; !inCluster {
				escapes = true
			} else if concreteDomain == ptx.ElemVMDomainF32 &&
				(nodeDT == dtypes.Float16 || nodeDT == dtypes.BFloat16) &&
				isHalfPrecisionRoundingConsumer(fn.nodes[cid].opType) {
				if nodeDT == dtypes.Float16 {
					needsHalfRound[idx] = ptx.VMOpRoundF16
				} else {
					needsHalfRound[idx] = ptx.VMOpRoundBF16
				}
			}
		}
		if escapes {
			isEscaping[idx] = true
			outIDs = append(outIDs, id)
			outShapes = append(outShapes, fn.nodes[id].shape.Clone())
		}
	}
	if len(outIDs) == 0 || len(outIDs) > ptx.ElemVMMaxOutputs {
		return fusedElemVMSpec{}, false, false
	}

	// 2. Resolve operands of every member node into internal refs, inline constants, or external inputs.
	type operandRef struct {
		kind uint8 // 0=internal member idx, 1=external input slot, 2=inline const slot
		idx  int
	}
	nodeOperands := make([][]operandRef, len(members))
	var prog ptx.ElemVMProgram
	prog.Domain = concreteDomain
	var inputIDs []int
	inputKeyToSlot := make(map[elemVMInputKey]int, 8)
	var constCount int
	constBitsToSlot := make(map[uint64]int, 8)

	for mIdx, id := range members {
		node := fn.nodes[id]
		refs := make([]operandRef, len(node.inputs))
		for argI, inNode := range node.inputs {
			if internalIdx, isInt := memberSet[inNode.id]; isInt {
				refs[argI] = operandRef{kind: 0, idx: internalIdx}
				continue
			}
			src, mode, p1, p2, folded, rOK := resolveElemVMExternalInput(inNode, targetShape, concreteDomain)
			if !rOK {
				return fusedElemVMSpec{}, false, false
			}
			if folded {
				foldedAnyBcast = true
			}
			// Try inlining scalar constants directly into prog.Consts.
			if mode == ptx.ElemVMModeScalar {
				if cbits, isConst := extractInlineScalarConst(src, concreteDomain); isConst {
					if cSlot, exists := constBitsToSlot[cbits]; exists {
						refs[argI] = operandRef{kind: 2, idx: cSlot}
						continue
					}
					if constCount < ptx.ElemVMMaxConsts {
						cSlot := constCount
						constCount++
						prog.Consts[cSlot] = cbits
						constBitsToSlot[cbits] = cSlot
						refs[argI] = operandRef{kind: 2, idx: cSlot}
						continue
					}
				}
			}
			key := elemVMInputKey{nodeID: src.id, mode: mode, p1: p1, p2: p2}
			slot, exists := inputKeyToSlot[key]
			if !exists {
				if len(inputIDs) >= ptx.ElemVMMaxInputs {
					return fusedElemVMSpec{}, false, false
				}
				dtCode, dtOK := ptx.ElemVMDTypeCode(src.shape.DType)
				if !dtOK {
					return fusedElemVMSpec{}, false, false
				}
				slot = len(inputIDs)
				inputKeyToSlot[key] = slot
				inputIDs = append(inputIDs, src.id)
				prog.InDTypes[slot] = dtCode
				prog.InModes[slot] = mode
				prog.InParam1[slot] = p1
				prog.InParam2[slot] = p2
				if mode == ptx.ElemVMModeDiv || mode == ptx.ElemVMModeMod || mode == ptx.ElemVMModeDivMod {
					prog.InMul1[slot], prog.InShift1[slot] = ptx.MagicDivU32(p1)
				}
				if mode == ptx.ElemVMModeDivMod {
					prog.InMul2[slot], prog.InShift2[slot] = ptx.MagicDivU32(p2)
				}
			}
			refs[argI] = operandRef{kind: 1, idx: slot}
		}
		nodeOperands[mIdx] = refs
	}

	// 3. Compute last-use step within `members` for linear-scan register freeing.
	// Escaping outputs stay live until len(members) (the final STORE_OUTPUT block).
	intLastUse := make([]int, len(members))
	for i := range intLastUse {
		if isEscaping[i] {
			intLastUse[i] = len(members)
		} else {
			intLastUse[i] = -1
		}
	}
	extLastUse := make([]int, len(inputIDs))
	for i := range extLastUse {
		extLastUse[i] = -1
	}
	constLastUse := make([]int, constCount)
	for i := range constLastUse {
		constLastUse[i] = -1
	}
	for mIdx, refs := range nodeOperands {
		for _, r := range refs {
			switch r.kind {
			case 0:
				if mIdx > intLastUse[r.idx] {
					intLastUse[r.idx] = mIdx
				}
			case 1:
				if mIdx > extLastUse[r.idx] {
					extLastUse[r.idx] = mIdx
				}
			case 2:
				if mIdx > constLastUse[r.idx] {
					constLastUse[r.idx] = mIdx
				}
			}
		}
	}

	// 4. Emit bytecode instructions with deterministic linear-scan register allocation.
	var regInUse [ptx.ElemVMMaxRegs]bool
	allocReg := func() (uint8, bool) {
		for r := range ptx.ElemVMMaxRegs {
			if !regInUse[r] {
				regInUse[r] = true
				return uint8(r), true
			}
		}
		return 0, false
	}
	freeReg := func(r uint8) {
		regInUse[r] = false
	}

	instCount := 0
	emit := func(op, dst, src0, src1 uint8) bool {
		if instCount >= ptx.ElemVMMaxInsts {
			return false
		}
		prog.Insts[instCount] = ptx.EncodeElemVMInst(op, dst, src0, src1)
		instCount++
		return true
	}

	intReg := make([]int, len(members))
	for i := range intReg {
		intReg[i] = -1
	}
	extReg := make([]int, len(inputIDs))
	for i := range extReg {
		extReg[i] = -1
	}
	constReg := make([]int, constCount)
	for i := range constReg {
		constReg[i] = -1
	}

	for mIdx, id := range members {
		node := fn.nodes[id]
		vmOp, nodeDom, opOK := elemVMNodeOp(node)
		if !opOK {
			return fusedElemVMSpec{}, false, false
		}
		if _, domOK := mergeElemVMDomains(nodeDom, concreteDomain); !domOK {
			return fusedElemVMSpec{}, false, false
		}
		refs := nodeOperands[mIdx]
		var argRegs [3]uint8
		for argI, r := range refs {
			switch r.kind {
			case 0:
				argRegs[argI] = uint8(intReg[r.idx])
			case 1:
				if extReg[r.idx] < 0 {
					reg, rOK := allocReg()
					if !rOK {
						return fusedElemVMSpec{}, false, false
					}
					if !emit(ptx.VMOpLoadInput, reg, uint8(r.idx), 0) {
						return fusedElemVMSpec{}, false, false
					}
					extReg[r.idx] = int(reg)
				}
				argRegs[argI] = uint8(extReg[r.idx])
			case 2:
				if constReg[r.idx] < 0 {
					reg, rOK := allocReg()
					if !rOK {
						return fusedElemVMSpec{}, false, false
					}
					if !emit(ptx.VMOpLoadConst, reg, uint8(r.idx), 0) {
						return fusedElemVMSpec{}, false, false
					}
					constReg[r.idx] = int(reg)
				}
				argRegs[argI] = uint8(constReg[r.idx])
			}
		}

		// Free operand registers whose last use is this instruction BEFORE allocating dst
		// (allows dst to reuse a dead operand register in the same instruction: r[d] = op(r[d], r[b])).
		for _, r := range refs {
			switch r.kind {
			case 0:
				if intLastUse[r.idx] == mIdx && intReg[r.idx] >= 0 {
					freeReg(uint8(intReg[r.idx]))
					intReg[r.idx] = -1
				}
			case 1:
				if extLastUse[r.idx] == mIdx && extReg[r.idx] >= 0 {
					freeReg(uint8(extReg[r.idx]))
					extReg[r.idx] = -1
				}
			case 2:
				if constLastUse[r.idx] == mIdx && constReg[r.idx] >= 0 {
					freeReg(uint8(constReg[r.idx]))
					constReg[r.idx] = -1
				}
			}
		}

		dst, rOK := allocReg()
		if !rOK {
			return fusedElemVMSpec{}, false, false
		}
		intReg[mIdx] = int(dst)

		switch len(refs) {
		case 1:
			if !emit(vmOp, dst, argRegs[0], 0) {
				return fusedElemVMSpec{}, false, false
			}
		case 2:
			if !emit(vmOp, dst, argRegs[0], argRegs[1]) {
				return fusedElemVMSpec{}, false, false
			}
		case 3:
			packed := (argRegs[1] & 0xF) | ((argRegs[2] & 0xF) << 4)
			if !emit(vmOp, dst, argRegs[0], packed) {
				return fusedElemVMSpec{}, false, false
			}
		default:
			return fusedElemVMSpec{}, false, false
		}

		// If this internal Float16/BFloat16 intermediate feeds a comparison, IsFinite/IsNaN,
		// or ConvertDType inside the cluster, round it to exact half-precision in-place.
		if roundOp := needsHalfRound[mIdx]; roundOp != 0 && vmOp != roundOp {
			if !emit(roundOp, dst, dst, 0) {
				return fusedElemVMSpec{}, false, false
			}
		}
	}

	// Emit all STORE_OUTPUT instructions strictly after all loads and arithmetic.
	for outSlot, outID := range outIDs {
		dtCode, dtOK := ptx.ElemVMDTypeCode(fn.nodes[outID].shape.DType)
		if !dtOK {
			return fusedElemVMSpec{}, false, false
		}
		prog.OutDTypes[outSlot] = dtCode
		mIdx := memberSet[outID]
		if !emit(ptx.VMOpStoreOutput, uint8(outSlot), uint8(intReg[mIdx]), 0) {
			return fusedElemVMSpec{}, false, false
		}
	}
	prog.NumInsts = uint8(instCount)

	// 5. Compute preferred mode-0 input slots for in-place reuse per output (BFS backwards
	// from each output inside members, preferring Parameter inputs so donated model variables
	// keep identical CUdeviceptrs across steps for 100% CUDA Graph cache hits).
	// Never reuse an input node if any slot reads that same node with a non-Full broadcast mode.
	nonFullNodeID := make(map[int]bool)
	for slot, id := range inputIDs {
		if prog.InModes[slot] != ptx.ElemVMModeFull {
			nonFullNodeID[id] = true
		}
	}
	reusePrefs := make([][]int, len(outIDs))
	for outSlot, outID := range outIDs {
		outDT := fn.nodes[outID].shape.DType
		var paramPrefs, otherPrefs []int
		seenSlot := make([]bool, len(inputIDs))
		visitedMem := make([]bool, len(members))
		queue := []int{memberSet[outID]}
		visitedMem[memberSet[outID]] = true
		for len(queue) > 0 {
			cur := queue[0]
			queue = queue[1:]
			for _, ref := range nodeOperands[cur] {
				if ref.kind == 0 {
					if !visitedMem[ref.idx] {
						visitedMem[ref.idx] = true
						queue = append(queue, ref.idx)
					}
				} else if ref.kind == 1 && !seenSlot[ref.idx] {
					seenSlot[ref.idx] = true
					if prog.InModes[ref.idx] == ptx.ElemVMModeFull && !nonFullNodeID[inputIDs[ref.idx]] && fn.nodes[inputIDs[ref.idx]].shape.DType == outDT {
						if fn.nodes[inputIDs[ref.idx]].opType == compute.OpTypeParameter {
							paramPrefs = append(paramPrefs, ref.idx)
						} else {
							otherPrefs = append(otherPrefs, ref.idx)
						}
					}
				}
			}
		}
		// Fallback: any remaining mode-0 input of matching dtype.
		for slot := range inputIDs {
			if !seenSlot[slot] && prog.InModes[slot] == ptx.ElemVMModeFull && !nonFullNodeID[inputIDs[slot]] && fn.nodes[inputIDs[slot]].shape.DType == outDT {
				otherPrefs = append(otherPrefs, slot)
			}
		}
		reusePrefs[outSlot] = append(paramPrefs, otherPrefs...)
	}

	return fusedElemVMSpec{
		prog:       prog,
		shape:      targetShape.Clone(),
		numInputs:  len(inputIDs),
		inputIDs:   inputIDs,
		outIDs:     outIDs,
		outShapes:  outShapes,
		memberIDs:  members,
		reusePrefs: reusePrefs,
	}, foldedAnyBcast, true
}

func shapeDimsKey(s shapes.Shape) string {
	// Include only dimensions (not dtype), so Float32 and Bool ops of identical dims fuse together.
	return shapes.Make(dtypes.Float32, s.Dimensions...).String()
}

func (*fuseElementwiseSubgraphsPass) Apply(fn *Function, state *compileOptState) bool {
	nNodes := len(fn.nodes)
	if nNodes < 2 {
		return false
	}

	// 1. Identify pure constant-expression nodes so hoistConstExprsLocked can pre-evaluate them
	//    at Compile() time rather than executing them inside an ElemVM at runtime.
	isConstExpr := make([]bool, nNodes)
	for step, node := range fn.nodes {
		if !state.live[step] || node.parentNode != nil || node.isCaptured || node.isMultiOutput {
			continue
		}
		if node.opType == compute.OpTypeConstant {
			isConstExpr[step] = true
			continue
		}
		if node.shape.IsDynamic() || !isPureConstExprOp(node.opType) {
			continue
		}
		if _, isGD := state.fusedGatedDense[step]; isGD {
			continue
		}
		if _, isMD := state.fusedMultiDense[step]; isMD {
			continue
		}
		if _, isSkipped := state.multiDenseSkipped[step]; isSkipped {
			continue
		}
		if node.shape.ByteSize() > maxHoistSingleTensorBytes {
			continue
		}
		allConst := true
		for _, in := range node.inputs {
			if !isConstExpr[in.id] {
				allConst = false
				break
			}
		}
		if allConst {
			isConstExpr[step] = true
		}
	}

	// 2. Build live consumer and closure-capture adjacency lists.
	consumers := make([][]int, nNodes)
	capturedBy := make([][]int, nNodes)
	for step, node := range fn.nodes {
		if !state.live[step] {
			continue
		}
		if _, skipped := state.multiDenseSkipped[step]; skipped {
			continue
		}
		for _, in := range node.inputs {
			consumers[in.id] = append(consumers[in.id], step)
		}
		for _, capList := range node.closureCaptures {
			for _, cn := range capList {
				capturedBy[cn.id] = append(capturedBy[cn.id], step)
			}
		}
	}

	// 3. Collect eligible nodes as initial singleton clusters.
	type vmCluster struct {
		id       int
		dimKey   string
		domain   uint8
		shape    shapes.Shape
		members  []int // sorted ascending
		execStep int   // members[len-1]
		dead     bool
	}
	nodeToCluster := make([]*vmCluster, nNodes)
	var clusters []*vmCluster
	for step, node := range fn.nodes {
		if !state.live[step] || node.parentNode != nil || node.isCaptured || node.isMultiOutput {
			continue
		}
		if isConstExpr[step] {
			continue
		}
		if _, ok := state.fusedActMul[step]; ok {
			continue
		}
		if _, ok := state.fusedGatedDense[step]; ok {
			continue
		}
		if _, ok := state.fusedMultiDense[step]; ok {
			continue
		}
		if _, ok := state.multiDenseSkipped[step]; ok {
			continue
		}
		_, nodeDom, opOK := elemVMNodeOp(node)
		if !opOK {
			continue
		}
		// Ensure all operands can be resolved into ElemVM inputs for this domain.
		operandsOK := true
		for _, in := range node.inputs {
			if _, _, _, _, _, rOK := resolveElemVMExternalInput(in, node.shape, nodeDom); !rOK {
				operandsOK = false
				break
			}
		}
		if !operandsOK {
			continue
		}
		c := &vmCluster{
			id:       len(clusters),
			dimKey:   shapeDimsKey(node.shape),
			domain:   nodeDom,
			shape:    node.shape.Clone(),
			members:  []int{step},
			execStep: step,
		}
		nodeToCluster[step] = c
		clusters = append(clusters, c)
	}
	if len(clusters) == 0 {
		return false
	}

	// canMergeValid checks the cycle-free topological anchor invariant:
	// when M = A ∪ B executes at newExecStep = max(A.execStep, B.execStep),
	// every live external consumer or closure capture of any m ∈ M must have id > newExecStep.
	tryMerge := func(a, b *vmCluster) bool {
		if a == nil || b == nil || a == b || a.dead || b.dead || a.dimKey != b.dimKey {
			return false
		}
		mergedDom, domOK := mergeElemVMDomains(a.domain, b.domain)
		if !domOK {
			return false
		}
		merged := make([]int, 0, len(a.members)+len(b.members))
		i, j := 0, 0
		for i < len(a.members) && j < len(b.members) {
			if a.members[i] < b.members[j] {
				merged = append(merged, a.members[i])
				i++
			} else {
				merged = append(merged, b.members[j])
				j++
			}
		}
		merged = append(merged, a.members[i:]...)
		merged = append(merged, b.members[j:]...)
		if len(merged) > ptx.ElemVMMaxInsts {
			return false
		}
		newExecStep := merged[len(merged)-1]

		memSet := make(map[int]struct{}, len(merged))
		for _, id := range merged {
			memSet[id] = struct{}{}
		}
		for _, id := range merged {
			for _, cid := range consumers[id] {
				if _, inM := memSet[cid]; !inM && cid <= newExecStep {
					return false
				}
			}
			for _, capID := range capturedBy[id] {
				if capID <= newExecStep {
					return false
				}
			}
		}

		if _, _, ok := compileClusterToElemVM(fn, state, consumers, capturedBy, merged, a.shape, mergedDom); !ok {
			return false
		}
		a.members = merged
		a.domain = mergedDom
		a.execStep = newExecStep
		for _, id := range b.members {
			nodeToCluster[id] = a
		}
		b.dead = true
		return true
	}

	// 4. Greedy iterative merging:
	//    (a) Vertical producer -> consumer merges (handles chains & diamonds),
	//    (b) Shared non-scalar input sibling merges (handles multi-output patterns like
	//        Adam's m1'/m2'/w' and PWL's leftWeights/rightWeights).
	for pass := range 4 {
		changed := false
		// (a) Vertical merges in topological order.
		for _, c := range clusters {
			if c.dead {
				continue
			}
			for _, mID := range slices.Clone(c.members) {
				for _, in := range fn.nodes[mID].inputs {
					prod := nodeToCluster[in.id]
					if prod != nil && prod != c && !prod.dead {
						if tryMerge(c, prod) {
							changed = true
						}
					}
				}
			}
		}
		// (b) Sibling merges sharing a non-scalar external input (same dimKey).
		type sibKey struct {
			dimKey string
			srcID  int
		}
		byInput := make(map[sibKey][]*vmCluster)
		var sibOrder []sibKey
		for _, c := range clusters {
			if c.dead {
				continue
			}
			seenIn := make(map[int]bool)
			for _, mID := range c.members {
				for _, in := range fn.nodes[mID].inputs {
					if nodeToCluster[in.id] == c {
						continue
					}
					src, mode, _, _, _, rOK := resolveElemVMExternalInput(in, c.shape, c.domain)
					if !rOK || mode == ptx.ElemVMModeScalar || isConstExpr[src.id] {
						continue
					}
					if seenIn[src.id] {
						continue
					}
					seenIn[src.id] = true
					sk := sibKey{dimKey: c.dimKey, srcID: src.id}
					if _, exists := byInput[sk]; !exists {
						sibOrder = append(sibOrder, sk)
					}
					byInput[sk] = append(byInput[sk], c)
				}
			}
		}
		for _, sk := range sibOrder {
			list := byInput[sk]
			if len(list) < 2 {
				continue
			}
			lead := list[0]
			for _, other := range list[1:] {
				if lead.dead {
					lead = other
					continue
				}
				if tryMerge(lead, other) {
					changed = true
				}
			}
		}
		if !changed && pass >= 0 {
			break
		}
	}

	// 5. Finalize valid clusters (keep clusters with >= 2 ops or that fold a BroadcastInDim).
	var compiledSpecs []fusedElemVMSpec
	for _, c := range clusters {
		if c.dead {
			continue
		}
		spec, foldedBcast, ok := compileClusterToElemVM(fn, state, consumers, capturedBy, c.members, c.shape, c.domain)
		if !ok {
			continue
		}
		if len(spec.memberIDs) < 2 && !foldedBcast {
			continue
		}
		compiledSpecs = append(compiledSpecs, spec)
	}
	if len(compiledSpecs) == 0 {
		return false
	}

	// Sort clusters by execStep ascending.
	slices.SortFunc(compiledSpecs, func(a, b fusedElemVMSpec) int {
		return a.memberIDs[len(a.memberIDs)-1] - b.memberIDs[len(b.memberIDs)-1]
	})

	// 6. Horizontal Multi-Tensor Batching:
	//    Group independent small clusters (N <= maxMultiElemVMElements, modes 0/1 only)
	//    that share the exact same ElemVMProgram into single `fused_multi_tensor_vm` launches.
	batchedIdx := make([]bool, len(compiledSpecs))
	type multiGroupKey struct {
		prog       ptx.ElemVMProgram
		numInputs  int
		numOutputs int
	}
	multiGroups := make(map[multiGroupKey][]int)
	var multiGroupOrder []multiGroupKey

	for idx, spec := range compiledSpecs {
		n := spec.shape.Size()
		if n <= 0 || n > maxMultiElemVMElements || len(spec.outIDs) > ptx.ElemVMMultiMaxOut {
			continue
		}
		modesOK := true
		for i := range spec.numInputs {
			m := spec.prog.InModes[i]
			if m != ptx.ElemVMModeFull && m != ptx.ElemVMModeScalar {
				modesOK = false
				break
			}
		}
		if !modesOK {
			continue
		}
		gk := multiGroupKey{
			prog:       spec.prog,
			numInputs:  spec.numInputs,
			numOutputs: len(spec.outIDs),
		}
		if _, exists := multiGroups[gk]; !exists {
			multiGroupOrder = append(multiGroupOrder, gk)
		}
		multiGroups[gk] = append(multiGroups[gk], idx)
	}

	commitSingle := func(spec fusedElemVMSpec) {
		leadID := spec.memberIDs[len(spec.memberIDs)-1]
		lead := fn.nodes[leadID]
		// Wire lead.inputs to unique external input nodes (deduplicated preserving slot order).
		leadInputs := make([]*irNode, len(spec.inputIDs))
		for i, id := range spec.inputIDs {
			leadInputs[i] = fn.nodes[id]
		}
		lead.inputs = leadInputs
		if state.fusedElemVM == nil {
			state.fusedElemVM = make(map[int]fusedElemVMSpec)
		}
		state.fusedElemVM[leadID] = spec
		for _, mID := range spec.memberIDs {
			if mID == leadID {
				continue
			}
			fn.nodes[mID].inputs = nil
			if state.elemVMSkipped == nil {
				state.elemVMSkipped = make(map[int]int)
			}
			state.elemVMSkipped[mID] = leadID
		}
	}

	for _, gk := range multiGroupOrder {
		idxs := multiGroups[gk]
		if len(idxs) < 2 {
			continue
		}
		// Partition idxs into valid chunks of up to ElemVMMultiMaxItems.
		usedInGroup := make([]bool, len(idxs))
		for start := 0; start < len(idxs); start++ {
			if usedInGroup[start] {
				continue
			}
			chunk := []int{idxs[start]}
			chunkPos := []int{start}
			for j := start + 1; j < len(idxs) && len(chunk) < ptx.ElemVMMultiMaxItems; j++ {
				if usedInGroup[j] {
					continue
				}
				cand := append(slices.Clone(chunk), idxs[j])
				if _, ok := tryBuildMultiElemVM(fn, consumers, capturedBy, compiledSpecs, cand); ok {
					chunk = cand
					chunkPos = append(chunkPos, j)
				}
			}
			if len(chunk) < 2 {
				continue
			}
			mspec, ok := tryBuildMultiElemVM(fn, consumers, capturedBy, compiledSpecs, chunk)
			if !ok {
				continue
			}
			for _, p := range chunkPos {
				usedInGroup[p] = true
				batchedIdx[idxs[p]] = true
			}
			leadID := mspec.allMemberIDs[len(mspec.allMemberIDs)-1]
			// Build deduplicated lead.inputs from shared slots + per-item varying slots.
			nodeToLeadIn := make(map[int]int, 32)
			var leadInputs []*irNode
			addLeadIn := func(nodeID int) int {
				if pos, exists := nodeToLeadIn[nodeID]; exists {
					return pos
				}
				pos := len(leadInputs)
				nodeToLeadIn[nodeID] = pos
				leadInputs = append(leadInputs, fn.nodes[nodeID])
				return pos
			}
			for slot := range mspec.numProgIn {
				if mspec.varSlotMap[slot] == ptx.ElemVMSharedSlotMark {
					sharedNodeID := compiledSpecs[chunk[0]].inputIDs[slot]
					mspec.sharedInSlot[slot] = addLeadIn(sharedNodeID)
				} else {
					mspec.sharedInSlot[slot] = -1
				}
			}
			for itemI, specIdx := range chunk {
				sp := compiledSpecs[specIdx]
				varSlots := make([]int, 0, ptx.ElemVMMultiMaxIn)
				for slot := range sp.numInputs {
					if mspec.varSlotMap[slot] != ptx.ElemVMSharedSlotMark {
						varSlots = append(varSlots, addLeadIn(sp.inputIDs[slot]))
					}
				}
				mspec.items[itemI].varInSlots = varSlots
			}

			fn.nodes[leadID].inputs = leadInputs
			if state.fusedMultiElemVM == nil {
				state.fusedMultiElemVM = make(map[int]fusedMultiElemVMSpec)
			}
			state.fusedMultiElemVM[leadID] = mspec
			for _, mID := range mspec.allMemberIDs {
				if mID == leadID {
					continue
				}
				fn.nodes[mID].inputs = nil
				if state.elemVMSkipped == nil {
					state.elemVMSkipped = make(map[int]int)
				}
				state.elemVMSkipped[mID] = leadID
			}
		}
	}

	// Commit remaining unbatched clusters as single-tensor fusedElemVM nodes.
	for idx, spec := range compiledSpecs {
		if !batchedIdx[idx] {
			commitSingle(spec)
		}
	}
	return true
}

// tryBuildMultiElemVM validates that `chunk` of isomorphic fusedElemVMSpecs is cycle-free,
// mutually independent, and fits within ElemVMMultiMaxIn varying inputs per item.
func tryBuildMultiElemVM(
	fn *Function,
	consumers [][]int,
	capturedBy [][]int,
	allSpecs []fusedElemVMSpec,
	chunk []int,
) (fusedMultiElemVMSpec, bool) {
	first := allSpecs[chunk[0]]
	numProgIn := first.numInputs

	// Classify each program input slot as shared (identical node ID across all items) or varying.
	var varSlotMap [ptx.ElemVMMaxInputs]uint8
	for i := range varSlotMap {
		varSlotMap[i] = ptx.ElemVMSharedSlotMark
	}
	numVar := 0
	for slot := range numProgIn {
		sharedID := first.inputIDs[slot]
		allSame := true
		for _, idx := range chunk[1:] {
			if allSpecs[idx].inputIDs[slot] != sharedID {
				allSame = false
				break
			}
		}
		if !allSame {
			if numVar >= ptx.ElemVMMultiMaxIn {
				return fusedMultiElemVMSpec{}, false
			}
			varSlotMap[slot] = uint8(numVar)
			numVar++
		}
	}

	// Collect all member IDs and verify batchExecStep cycle-freedom + mutual independence.
	var allMembers []int
	for _, idx := range chunk {
		allMembers = append(allMembers, allSpecs[idx].memberIDs...)
	}
	slices.Sort(allMembers)
	batchExecStep := allMembers[len(allMembers)-1]
	memSet := make(map[int]struct{}, len(allMembers))
	for _, id := range allMembers {
		memSet[id] = struct{}{}
	}

	// No cluster in the chunk may depend on any member of another cluster in the chunk,
	// and every external consumer/capture of any member must occur strictly after batchExecStep.
	for _, idx := range chunk {
		sp := allSpecs[idx]
		for _, inID := range sp.inputIDs {
			if _, inChunk := memSet[inID]; inChunk {
				return fusedMultiElemVMSpec{}, false
			}
		}
		for _, id := range sp.memberIDs {
			for _, cid := range consumers[id] {
				if _, inChunk := memSet[cid]; !inChunk && cid <= batchExecStep {
					return fusedMultiElemVMSpec{}, false
				}
			}
			for _, capID := range capturedBy[id] {
				if capID <= batchExecStep {
					return fusedMultiElemVMSpec{}, false
				}
			}
		}
	}

	items := make([]fusedMultiElemVMItem, len(chunk))
	for i, idx := range chunk {
		sp := allSpecs[idx]
		// Translate per-output reusePrefs from local input slot -> external irNode ID.
		prefs := make([][]int, len(sp.outIDs))
		for outSlot, slots := range sp.reusePrefs {
			ids := make([]int, len(slots))
			for k, s := range slots {
				ids[k] = sp.inputIDs[s]
			}
			prefs[outSlot] = ids
		}
		var fullIDs []int
		for slot, inID := range sp.inputIDs {
			if sp.prog.InModes[slot] == ptx.ElemVMModeFull {
				fullIDs = append(fullIDs, inID)
			}
		}
		items[i] = fusedMultiElemVMItem{
			shape:      sp.shape.Clone(),
			n:          uint32(sp.shape.Size()),
			inFullIDs:  fullIDs,
			outIDs:     slices.Clone(sp.outIDs),
			outShapes:  slices.Clone(sp.outShapes),
			reusePrefs: prefs,
		}
	}

	return fusedMultiElemVMSpec{
		prog:         first.prog,
		numProgIn:    numProgIn,
		varSlotMap:   varSlotMap,
		items:        items,
		allMemberIDs: allMembers,
	}, true
}
