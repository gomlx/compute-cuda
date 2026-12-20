// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
)

type hostMetaVal struct {
	shape          shapes.Shape
	hasScalarInt   bool
	scalarInt      int64
	hasScalarBool  bool
	scalarBool     bool
	hasScalarFloat bool
	scalarFloat    float64
	intVec         []int64
}

func isDynDimSpecOp(op compute.OpType) bool {
	switch op {
	case compute.OpTypeDynamicReshape,
		compute.OpTypeDynamicBroadcastInDim,
		compute.OpTypeDynamicIota,
		compute.OpTypeDynamicPad:
		return true
	default:
		return false
	}
}

func isHostValueEvaluatableOp(node *irNode) bool {
	if node == nil || node.parentNode != nil || node.isMultiOutput {
		return false
	}
	if node.opType == compute.OpTypeParameter || node.opType == compute.OpTypeConstant || node.isCaptured {
		return true
	}
	switch node.opType {
	case compute.OpTypeDynamicShape,
		compute.OpTypeDynamicDimensionSize,
		compute.OpTypeDynamicReshape,
		compute.OpTypeDynamicBroadcastInDim,
		compute.OpTypeDynamicIota,
		compute.OpTypeReshape,
		compute.OpTypeIdentity,
		compute.OpTypeOptimizationBarrier,
		compute.OpTypeSchedulingBarrier,
		compute.OpTypeBroadcastInDim,
		compute.OpTypeSlice,
		compute.OpTypeConcatenate,
		compute.OpTypeGather,
		compute.OpTypeConvertDType,
		compute.OpTypeWhere,
		compute.OpTypeLogicalNot,
		compute.OpTypeCeil, compute.OpTypeFloor, compute.OpTypeRound, compute.OpTypeNeg, compute.OpTypeAbs,
		compute.OpTypeAdd, compute.OpTypeSub, compute.OpTypeMul, compute.OpTypeDiv, compute.OpTypeRem,
		compute.OpTypeMax, compute.OpTypeMin,
		compute.OpTypeEqual, compute.OpTypeEqualTotalOrder,
		compute.OpTypeNotEqual, compute.OpTypeNotEqualTotalOrder,
		compute.OpTypeLessThan, compute.OpTypeLessThanTotalOrder,
		compute.OpTypeLessOrEqual, compute.OpTypeLessOrEqualTotalOrder,
		compute.OpTypeGreaterThan, compute.OpTypeGreaterThanTotalOrder,
		compute.OpTypeGreaterOrEqual, compute.OpTypeGreaterOrEqualTotalOrder,
		compute.OpTypeLogicalAnd, compute.OpTypeLogicalOr, compute.OpTypeLogicalXor,
		compute.OpTypeReduceProduct, compute.OpTypeReduceSum, compute.OpTypeReduceMin, compute.OpTypeReduceMax:
		return true
	default:
		return false
	}
}

// analyzeClosureHostEval precomputes at Compile() time the minimal topological subset of
// nodes (cf.hostEvalSteps) needed to evaluate:
//  1. Every dynamic dimension spec value (DynamicReshape/DynamicBroadcastInDim/DynamicIota/DynamicPad)
//     so closure CUDA Graph replay can verify shape invariance before GraphLaunch.
//  2. Any pure host-computable scalar/1D integer/bool outputs (e.g. While loop counters) so
//     host-cached metadata propagates across GraphLaunch iterations without D2H syncs.
func analyzeClosureHostEval(cf *compiledFunc) {
	if cf == nil || len(cf.nodes) == 0 {
		return
	}
	n := len(cf.nodes)
	needed := make([]bool, n)
	var queue []int
	mark := func(id int) {
		if id >= 0 && id < n && !needed[id] {
			needed[id] = true
			queue = append(queue, id)
		}
	}

	// 1. Mark all dynamic dim-spec ops and their transitive input dependencies.
	for step, node := range cf.nodes {
		if !cf.live[step] || node.parentNode != nil {
			continue
		}
		if isDynDimSpecOp(node.opType) {
			cf.hasDynDimSpecOps = true
			mark(step)
		}
	}

	// 2. Check which scalar/1D integer/bool/float outputs are purely host-computable from params/captures/consts.
	isHostEvalShape := func(s shapes.Shape) bool {
		if s.IsDynamic() || s.Rank() > 1 || s.Size() <= 0 {
			return false
		}
		if s.DType.IsInt() && s.Size() <= maxHostIntVecLen {
			return true
		}
		if s.Size() == 1 && (s.DType == dtypes.Bool || s.DType == dtypes.Float32 || s.DType == dtypes.Float64) {
			return true
		}
		return false
	}
	canHostVal := make([]bool, n)
	for step, node := range cf.nodes {
		if !cf.live[step] || node.parentNode != nil {
			continue
		}
		if node.opType == compute.OpTypeParameter || node.opType == compute.OpTypeConstant || node.isCaptured {
			if isHostEvalShape(node.shape) {
				canHostVal[step] = true
			}
			continue
		}
		if node.opType == compute.OpTypeDynamicShape || node.opType == compute.OpTypeDynamicDimensionSize {
			canHostVal[step] = true
			continue
		}
		if _, isSkipped := cf.elemVMSkipped[step]; isSkipped {
			continue
		}
		if _, isVM := cf.fusedElemVM[step]; isVM {
			continue
		}
		if _, isMVM := cf.fusedMultiElemVM[step]; isMVM {
			continue
		}
		if _, isVMR := cf.fusedElemVMReduce[step]; isVMR {
			continue
		}
		if !isHostValueEvaluatableOp(node) {
			continue
		}
		if isHostEvalShape(node.shape) {
			allOk := true
			for _, in := range node.inputs {
				if !canHostVal[in.id] {
					allOk = false
					break
				}
			}
			if allOk {
				canHostVal[step] = true
			}
		}
	}
	cf.hostEvalOutputs = make([]bool, len(cf.outputIDs))
	for j, outID := range cf.outputIDs {
		if canHostVal[outID] {
			cf.hostEvalOutputs[j] = true
			mark(outID)
		}
	}

	// Backward closure over all marked nodes.
	for len(queue) > 0 {
		id := queue[len(queue)-1]
		queue = queue[:len(queue)-1]
		node := cf.nodes[id]
		if node.isCaptured || node.opType == compute.OpTypeParameter || node.opType == compute.OpTypeConstant {
			continue
		}
		if leadID, ok := cf.elemVMSkipped[id]; ok {
			mark(leadID)
			continue
		}
		if leadID, ok := cf.multiDenseSkipped[id]; ok {
			mark(leadID)
			continue
		}
		if leadID, ok := cf.multiSliceSkipped[id]; ok {
			mark(leadID)
			continue
		}
		if leadID, ok := cf.qkvPrepSkipped[id]; ok {
			mark(leadID)
			continue
		}
		if leadID, ok := cf.layerNormSumSkipped[id]; ok {
			mark(leadID)
			continue
		}
		for _, in := range node.inputs {
			mark(in.id)
		}
	}

	var steps []int
	for id, need := range needed {
		if need {
			steps = append(steps, id)
		}
	}
	cf.hostEvalSteps = steps
}

// evalClosureHostMeta evaluates cf.hostEvalSteps purely on the host in nanoseconds to:
//   - derive the exact dynDimSpecKey for every DynamicReshape/DynamicBroadcastInDim/DynamicIota/DynamicPad
//     in cf (returning ok=false if any dynamic dim spec cannot be resolved on host), and
//   - compute updated host-cached scalar/1D values for any pure host-computable outputs (e.g. loop counters).
func evalClosureHostMeta(cf *compiledFunc, paramBufs, capBufs []*Buffer) (dimSpecKey string, outMeta []hostMetaVal, ok bool) {
	if len(cf.hostEvalSteps) == 0 {
		return "", nil, !cf.hasDynDimSpecOps
	}
	meta := make([]hostMetaVal, len(cf.nodes))
	var specInts []int64
	var bufScratch [8]Buffer
	var bufPtrsScratch [8]*Buffer

	bufsForNode := func(node *irNode) []*Buffer {
		k := len(node.inputs)
		var ptrs []*Buffer
		if k <= len(bufPtrsScratch) {
			ptrs = bufPtrsScratch[:k]
		} else {
			ptrs = make([]*Buffer, k)
		}
		for i, in := range node.inputs {
			m := &meta[in.id]
			var b *Buffer
			if i < len(bufScratch) {
				b = &bufScratch[i]
			} else {
				b = &Buffer{}
			}
			*b = Buffer{
				shape:              m.shape,
				hasHostScalarInt:   m.hasScalarInt,
				hostScalarInt:      m.scalarInt,
				hasHostScalarBool:  m.hasScalarBool,
				hostScalarBool:     m.scalarBool,
				hasHostScalarFloat: m.hasScalarFloat,
				hostScalarFloat:    m.scalarFloat,
				hostIntVec:         m.intVec,
			}
			ptrs[i] = b
		}
		return ptrs
	}

	setScalarInt := func(m *hostMetaVal, v int64) {
		m.hasScalarInt = true
		m.scalarInt = v
		if m.shape.Rank() == 1 && m.shape.Dimensions[0] == 1 {
			m.intVec = []int64{v}
		}
	}
	setIntVec := func(m *hostMetaVal, vec []int64) {
		m.intVec = vec
		if len(vec) == 1 {
			m.hasScalarInt = true
			m.scalarInt = vec[0]
		}
	}

	for _, step := range cf.hostEvalSteps {
		node := cf.nodes[step]
		m := &meta[step]
		switch {
		case node.isCaptured:
			cb := capBufs[node.captureIdx]
			m.shape = cb.shape
			m.hasScalarInt = cb.hasHostScalarInt
			m.scalarInt = cb.hostScalarInt
			m.hasScalarBool = cb.hasHostScalarBool
			m.scalarBool = cb.hostScalarBool
			m.hasScalarFloat = cb.hasHostScalarFloat
			m.scalarFloat = cb.hostScalarFloat
			m.intVec = cb.hostIntVec

		case node.opType == compute.OpTypeParameter:
			pb := paramBufs[node.paramIdx]
			m.shape = pb.shape
			m.hasScalarInt = pb.hasHostScalarInt
			m.scalarInt = pb.hostScalarInt
			m.hasScalarBool = pb.hasHostScalarBool
			m.scalarBool = pb.hostScalarBool
			m.hasScalarFloat = pb.hasHostScalarFloat
			m.scalarFloat = pb.hostScalarFloat
			m.intVec = pb.hostIntVec

		case node.opType == compute.OpTypeConstant || (len(cf.constHoisted) > step && cf.constHoisted[step]):
			cb := cf.constBufs[step]
			if cb == nil {
				m.shape = node.shape
				continue
			}
			m.shape = cb.shape
			m.hasScalarInt = cb.hasHostScalarInt
			m.scalarInt = cb.hostScalarInt
			m.hasScalarBool = cb.hasHostScalarBool
			m.scalarBool = cb.hostScalarBool
			m.hasScalarFloat = cb.hasHostScalarFloat
			m.scalarFloat = cb.hostScalarFloat
			m.intVec = cb.hostIntVec

		case cf.fusedElemVM != nil && cf.fusedElemVM[step].Prog.NumInsts > 0:
			spec := cf.fusedElemVM[step]
			var dynDims []int
			if spec.Shape.IsDynamic() {
				dynDims = meta[node.inputs[spec.FullShapeInputSlot].id].shape.Dimensions
			}
			for outSlot, outID := range spec.OutIDs {
				outShape := spec.OutShapes[outSlot]
				if dynDims != nil {
					outShape = shapes.Make(outShape.DType, dynDims...)
				}
				meta[outID].shape = outShape
			}

		case cf.elemVMSkipped != nil && cf.elemVMSkipped[step] > 0:
			// Already populated by the FusedElemVM leader step.

		case node.opType == compute.OpTypeDynamicShape:
			inShape := meta[node.inputs[0].id].shape
			rank := inShape.Rank()
			m.shape = shapes.Make(dtypes.Int64, rank)
			if rank > 0 && rank <= maxHostIntVecLen {
				dims := make([]int64, rank)
				for i, d := range inShape.Dimensions {
					dims[i] = int64(d)
				}
				setIntVec(m, dims)
			}

		case node.opType == compute.OpTypeDynamicDimensionSize:
			axis := node.data.(dynamicDimSizeParams).axis
			inShape := meta[node.inputs[0].id].shape
			m.shape = shapes.Make(dtypes.Int64)
			setScalarInt(m, int64(inShape.Dimensions[axis]))

		case node.opType == compute.OpTypeDynamicReshape:
			opMeta := &meta[node.inputs[0].id]
			specs := node.data.(dynamicReshapeParams).specs
			dims := make([]int, len(specs))
			valIdx := 1
			knownProd := 1
			inferredIdx := -1
			for i, sp := range specs {
				if sp.Name == "" {
					dims[i] = sp.Static
					knownProd *= sp.Static
				} else if sp.Value != nil {
					vm := &meta[node.inputs[valIdx].id]
					valIdx++
					if !vm.hasScalarInt || vm.scalarInt < 0 {
						if debugCUDAGraph {
							inN := node.inputs[valIdx-1]
							fmt.Fprintf(os.Stderr, "[cudagraph] closure %q hostEval fail at %s step=%d specInput id=%d op=%s shape=%s hasScalarInt=%v\n",
								cf.name, node.opType, step, inN.id, inN.opType, inN.shape, vm.hasScalarInt)
						}
						return "", nil, false
					}
					specInts = append(specInts, vm.scalarInt)
					dims[i] = int(vm.scalarInt)
					knownProd *= dims[i]
				} else {
					inferredIdx = i
				}
			}
			if inferredIdx >= 0 {
				if knownProd == 0 {
					return "", nil, false
				}
				total := opMeta.shape.Size()
				if total%knownProd != 0 {
					return "", nil, false
				}
				dims[inferredIdx] = total / knownProd
			}
			m.shape = shapes.Make(opMeta.shape.DType, dims...)
			if opMeta.hasScalarInt && m.shape.Size() == 1 {
				setScalarInt(m, opMeta.scalarInt)
			} else if len(opMeta.intVec) == m.shape.Size() && m.shape.Rank() == 1 {
				setIntVec(m, opMeta.intVec)
			}
			if opMeta.hasScalarBool && m.shape.Size() == 1 && m.shape.DType == dtypes.Bool {
				m.hasScalarBool = true
				m.scalarBool = opMeta.scalarBool
			}

		case node.opType == compute.OpTypeDynamicBroadcastInDim:
			opMeta := &meta[node.inputs[0].id]
			p := node.data.(dynamicBroadcastInDimParams)
			dims := make([]int, len(p.specs))
			valIdx := 1
			for i, sp := range p.specs {
				if sp.Name == "" {
					dims[i] = sp.Static
				} else if sp.Value != nil {
					vm := &meta[node.inputs[valIdx].id]
					valIdx++
					if !vm.hasScalarInt || vm.scalarInt < 0 {
						if debugCUDAGraph {
							inN := node.inputs[valIdx-1]
							fmt.Fprintf(os.Stderr, "[cudagraph] closure %q hostEval fail at %s step=%d specInput id=%d op=%s shape=%s hasScalarInt=%v\n",
								cf.name, node.opType, step, inN.id, inN.opType, inN.shape, vm.hasScalarInt)
						}
						return "", nil, false
					}
					specInts = append(specInts, vm.scalarInt)
					dims[i] = int(vm.scalarInt)
				} else {
					resolved := false
					for opAxis, outAxis := range p.broadcastAxes {
						if outAxis == i {
							dims[i] = opMeta.shape.Dimensions[opAxis]
							resolved = true
							break
						}
					}
					if !resolved {
						return "", nil, false
					}
				}
			}
			m.shape = shapes.Make(opMeta.shape.DType, dims...)
			if m.shape.Size() == 1 && opMeta.hasScalarInt {
				setScalarInt(m, opMeta.scalarInt)
			} else if m.shape.Rank() == 1 && m.shape.Size() > 0 && m.shape.Size() <= maxHostIntVecLen && opMeta.hasScalarInt {
				vec := make([]int64, m.shape.Size())
				for i := range vec {
					vec[i] = opMeta.scalarInt
				}
				setIntVec(m, vec)
			}

		case node.opType == compute.OpTypeDynamicIota:
			p := node.data.(dynamicIotaParams)
			dims := make([]int, len(p.specs))
			valIdx := 0
			for i, sp := range p.specs {
				if sp.Name == "" {
					dims[i] = sp.Static
				} else if sp.Value != nil {
					vm := &meta[node.inputs[valIdx].id]
					valIdx++
					if !vm.hasScalarInt || vm.scalarInt < 0 {
						if debugCUDAGraph {
							inN := node.inputs[valIdx-1]
							fmt.Fprintf(os.Stderr, "[cudagraph] closure %q hostEval fail at %s step=%d specInput id=%d op=%s shape=%s hasScalarInt=%v\n",
								cf.name, node.opType, step, inN.id, inN.opType, inN.shape, vm.hasScalarInt)
						}
						return "", nil, false
					}
					specInts = append(specInts, vm.scalarInt)
					dims[i] = int(vm.scalarInt)
				} else if node.shape.Dimensions[i] >= 0 {
					dims[i] = node.shape.Dimensions[i]
				} else {
					return "", nil, false
				}
			}
			m.shape = shapes.Make(node.shape.DType, dims...)
			if m.shape.Rank() == 1 && m.shape.DType.IsInt() && m.shape.Size() > 0 && m.shape.Size() <= maxHostIntVecLen {
				vec := make([]int64, m.shape.Size())
				for i := range vec {
					vec[i] = int64(i)
				}
				setIntVec(m, vec)
			}

		case node.opType == compute.OpTypeDynamicPad:
			opShape := meta[node.inputs[0].id].shape
			dynCfgs := node.data.(dynamicPadParams).axesConfig
			axesCfg := make([]compute.PadAxis, len(dynCfgs))
			valIdx := 2
			for i, cfg := range dynCfgs {
				start, end, interior := cfg.Start, cfg.End, cfg.Interior
				if cfg.StartValue != nil {
					vm := &meta[node.inputs[valIdx].id]
					valIdx++
					if !vm.hasScalarInt {
						return "", nil, false
					}
					specInts = append(specInts, vm.scalarInt)
					start = int(vm.scalarInt)
				}
				if cfg.EndValue != nil {
					vm := &meta[node.inputs[valIdx].id]
					valIdx++
					if !vm.hasScalarInt {
						return "", nil, false
					}
					specInts = append(specInts, vm.scalarInt)
					end = int(vm.scalarInt)
				}
				if cfg.InteriorValue != nil {
					vm := &meta[node.inputs[valIdx].id]
					valIdx++
					if !vm.hasScalarInt || vm.scalarInt < 0 {
						if debugCUDAGraph {
							inN := node.inputs[valIdx-1]
							fmt.Fprintf(os.Stderr, "[cudagraph] closure %q hostEval fail at %s step=%d specInput id=%d op=%s shape=%s hasScalarInt=%v\n",
								cf.name, node.opType, step, inN.id, inN.opType, inN.shape, vm.hasScalarInt)
						}
						return "", nil, false
					}
					specInts = append(specInts, vm.scalarInt)
					interior = int(vm.scalarInt)
				}
				axesCfg[i] = compute.PadAxis{Start: start, End: end, Interior: interior}
			}
			sh, err := shapeinference.Pad(opShape, axesCfg...)
			if err != nil {
				return "", nil, false
			}
			m.shape = sh

		default:
			inBufs := bufsForNode(node)
			if cf.nodeHasDynamic[step] {
				sh, err := resolveConcreteShape(node, inBufs)
				if err != nil {
					return "", nil, false
				}
				m.shape = sh
			} else {
				m.shape = node.shape
			}
			switch {
			case node.opType == compute.OpTypeLogicalNot && m.shape.Size() == 1 && m.shape.DType == dtypes.Bool && inBufs[0].hasHostScalarBool:
				m.hasScalarBool = true
				m.scalarBool = !inBufs[0].hostScalarBool

			case isUnaryElementwiseOp(node.opType) && m.shape.Size() == 1 && (m.shape.DType == dtypes.Float32 || m.shape.DType == dtypes.Float64) && inBufs[0].hasHostScalarFloat:
				if fv, fOk := evalHostScalarFloatUnary(node.opType, m.shape.DType, inBufs[0].hostScalarFloat); fOk {
					m.hasScalarFloat = true
					m.scalarFloat = fv
				}

			case isBinaryElementwiseOp(node.opType):
				if m.shape.Size() == 1 && m.shape.DType.IsInt() && inBufs[0].hasHostScalarInt && inBufs[1].hasHostScalarInt {
					if v, vOk := evalHostScalarIntBinary(node.opType, m.shape.DType, inBufs[0].hostScalarInt, inBufs[1].hostScalarInt); vOk {
						setScalarInt(m, v)
					}
				} else if m.shape.Rank() == 1 && m.shape.Size() > 1 && m.shape.Size() <= maxHostIntVecLen && m.shape.DType.IsInt() {
					if vec, vOk := evalHostIntVecBinary(node.opType, m.shape.DType, inBufs[0], inBufs[1], m.shape.Size()); vOk {
						setIntVec(m, vec)
					}
				} else if m.shape.Size() == 1 && (m.shape.DType == dtypes.Float32 || m.shape.DType == dtypes.Float64) &&
					inBufs[0].hasHostScalarFloat && inBufs[1].hasHostScalarFloat {
					if fv, fOk := evalHostScalarFloatBinary(node.opType, m.shape.DType, inBufs[0].hostScalarFloat, inBufs[1].hostScalarFloat); fOk {
						m.hasScalarFloat = true
						m.scalarFloat = fv
					}
				} else if m.shape.Size() == 1 && m.shape.DType == dtypes.Bool {
					if inBufs[0].hasHostScalarInt && inBufs[1].hasHostScalarInt && inBufs[0].shape.DType == inBufs[1].shape.DType {
						if bv, bOk := evalHostScalarIntCompare(node.opType, inBufs[0].hostScalarInt, inBufs[1].hostScalarInt); bOk {
							m.hasScalarBool = true
							m.scalarBool = bv
						}
					} else if inBufs[0].hasHostScalarBool && inBufs[1].hasHostScalarBool {
						if bv, bOk := evalHostScalarBoolBinary(node.opType, inBufs[0].hostScalarBool, inBufs[1].hostScalarBool); bOk {
							m.hasScalarBool = true
							m.scalarBool = bv
						}
					}
				}

			case node.opType == compute.OpTypeWhere:
				if m.shape.Size() == 1 && m.shape.DType.IsInt() &&
					inBufs[0].hasHostScalarBool && inBufs[1].hasHostScalarInt && inBufs[2].hasHostScalarInt {
					if inBufs[0].hostScalarBool {
						setScalarInt(m, inBufs[1].hostScalarInt)
					} else {
						setScalarInt(m, inBufs[2].hostScalarInt)
					}
				}

			case node.opType == compute.OpTypeConvertDType:
				if m.shape.Size() == 1 && m.shape.DType.IsInt() {
					if inBufs[0].hasHostScalarInt {
						if v, vOk := convertHostScalarInt(m.shape.DType, inBufs[0].hostScalarInt); vOk {
							setScalarInt(m, v)
						}
					} else if inBufs[0].hasHostScalarFloat {
						if v, vOk := convertHostFloatToScalarInt(m.shape.DType, inBufs[0].hostScalarFloat); vOk {
							setScalarInt(m, v)
						}
					}
				} else if m.shape.Size() == 1 && (m.shape.DType == dtypes.Float32 || m.shape.DType == dtypes.Float64) {
					if inBufs[0].hasHostScalarInt {
						fv := float64(inBufs[0].hostScalarInt)
						if m.shape.DType == dtypes.Float32 {
							fv = float64(float32(fv))
						}
						m.hasScalarFloat = true
						m.scalarFloat = fv
					} else if inBufs[0].hasHostScalarFloat {
						fv := inBufs[0].hostScalarFloat
						if m.shape.DType == dtypes.Float32 {
							fv = float64(float32(fv))
						}
						m.hasScalarFloat = true
						m.scalarFloat = fv
					}
				} else if m.shape.Rank() == 1 && m.shape.Size() > 1 && m.shape.Size() <= maxHostIntVecLen &&
					m.shape.DType.IsInt() && len(inBufs[0].hostIntVec) == m.shape.Size() {
					vec := make([]int64, m.shape.Size())
					allOk := true
					for i, v := range inBufs[0].hostIntVec {
						cv, cOk := convertHostScalarInt(m.shape.DType, v)
						if !cOk {
							allOk = false
							break
						}
						vec[i] = cv
					}
					if allOk {
						setIntVec(m, vec)
					}
				}

			case node.opType == compute.OpTypeReshape || node.opType == compute.OpTypeIdentity ||
				node.opType == compute.OpTypeOptimizationBarrier || node.opType == compute.OpTypeSchedulingBarrier:
				src := inBufs[0]
				if src.hasHostScalarInt && m.shape.Size() == 1 && m.shape.DType == src.shape.DType {
					setScalarInt(m, src.hostScalarInt)
				} else if len(src.hostIntVec) > 0 && len(src.hostIntVec) == m.shape.Size() && m.shape.DType == src.shape.DType {
					if m.shape.Rank() == 1 {
						setIntVec(m, src.hostIntVec)
					} else if m.shape.Size() == 1 {
						setScalarInt(m, src.hostIntVec[0])
					}
				}
				if src.hasHostScalarBool && m.shape.Size() == 1 && m.shape.DType == dtypes.Bool {
					m.hasScalarBool = true
					m.scalarBool = src.hostScalarBool
				}

			case node.opType == compute.OpTypeBroadcastInDim:
				src := inBufs[0]
				if m.shape.Size() == 1 && src.hasHostScalarInt && m.shape.DType == src.shape.DType {
					setScalarInt(m, src.hostScalarInt)
				} else if m.shape.Rank() == 1 && m.shape.Size() > 0 && m.shape.Size() <= maxHostIntVecLen &&
					src.hasHostScalarInt && m.shape.DType == src.shape.DType {
					vec := make([]int64, m.shape.Size())
					for i := range vec {
						vec[i] = src.hostScalarInt
					}
					setIntVec(m, vec)
				}

			case node.opType == compute.OpTypeSlice:
				sp := node.data.(sliceParams)
				if m.shape.Rank() == 1 && len(inBufs[0].hostIntVec) > 0 && m.shape.DType == inBufs[0].shape.DType &&
					m.shape.Size() <= maxHostIntVecLen && len(sp.Starts) == 1 && len(sp.Strides) == 1 {
					st, lim, stride := sp.Starts[0], sp.Limits[0], sp.Strides[0]
					if lim == shapes.DynamicDim {
						lim = len(inBufs[0].hostIntVec)
					}
					if stride > 0 && st >= 0 && lim <= len(inBufs[0].hostIntVec) {
						vec := make([]int64, 0, m.shape.Dimensions[0])
						for idx := st; idx < lim; idx += stride {
							vec = append(vec, inBufs[0].hostIntVec[idx])
						}
						setIntVec(m, vec)
					}
				}

			case node.opType == compute.OpTypeConcatenate:
				if m.shape.Rank() == 1 && m.shape.DType.IsInt() && m.shape.Size() <= maxHostIntVecLen {
					allHost := true
					for _, ib := range inBufs {
						if len(ib.hostIntVec) != ib.shape.Size() {
							allHost = false
							break
						}
					}
					if allHost {
						vec := make([]int64, 0, m.shape.Size())
						for _, ib := range inBufs {
							vec = append(vec, ib.hostIntVec...)
						}
						setIntVec(m, vec)
					}
				}

			case node.opType == compute.OpTypeGather:
				gp := node.data.(gatherParams)
				if vec, gOk := evalHostGather1D(gp, inBufs[0], inBufs[1], m.shape); gOk {
					if m.shape.Rank() == 1 {
						setIntVec(m, vec)
					} else {
						setScalarInt(m, vec[0])
					}
				}

			case isReduceOp(node.opType):
				if m.shape.Size() == 1 && m.shape.DType.IsInt() && inBufs[0].shape.Rank() == 1 &&
					len(inBufs[0].hostIntVec) == inBufs[0].shape.Size() {
					if v, rOk := evalHostReduceIntVec(node.opType, m.shape.DType, inBufs[0].hostIntVec); rOk {
						setScalarInt(m, v)
					}
				}
			}
		}
	}

	if len(specInts) > 0 {
		var sb strings.Builder
		sb.Grow(len(specInts) * 4)
		for i, v := range specInts {
			if i > 0 {
				sb.WriteByte(',')
			}
			sb.WriteString(strconv.FormatInt(v, 10))
		}
		dimSpecKey = sb.String()
	}
	if len(cf.hostEvalOutputs) > 0 {
		outMeta = make([]hostMetaVal, len(cf.outputIDs))
		for j, outID := range cf.outputIDs {
			if cf.hostEvalOutputs[j] {
				outMeta[j] = meta[outID]
			}
		}
	}
	return dimSpecKey, outMeta, true
}

func (e *capturedGraphEntry) directCapsMatch(capBufs []*Buffer) bool {
	for _, dc := range e.directCaps {
		ptr, err := capBufs[dc.paramIdx].devicePtrLocked()
		if err != nil || ptr != dc.ptr {
			return false
		}
	}
	return true
}

func buildClosureGraphCacheKey(paramBufs []*Buffer, donate []bool, capBufs []*Buffer, dimSpecKey string) string {
	var sb strings.Builder
	sb.Grow((len(paramBufs)+len(capBufs))*16 + len(dimSpecKey) + 4)
	for i, buf := range paramBufs {
		if i > 0 {
			sb.WriteByte(';')
		}
		sb.WriteString(buf.shape.String())
		if i < len(donate) && donate[i] && buf.isUniquelyOwnedLocked() {
			sb.WriteString(":d")
		}
	}
	if len(capBufs) > 0 {
		sb.WriteString("|c:")
		for i, buf := range capBufs {
			if i > 0 {
				sb.WriteByte(';')
			}
			sb.WriteString(buf.shape.String())
		}
	}
	if dimSpecKey != "" {
		sb.WriteString("|d:")
		sb.WriteString(dimSpecKey)
	}
	return sb.String()
}

func applyHostOutMeta(outs []*Buffer, outMeta []hostMetaVal) {
	for j, om := range outMeta {
		if j >= len(outs) || outs[j] == nil {
			continue
		}
		if om.hasScalarInt {
			setBufferHostScalarInt(outs[j], om.scalarInt)
		} else if len(om.intVec) > 0 {
			setBufferHostIntVec(outs[j], om.intVec)
		}
		if om.hasScalarBool {
			outs[j].hasHostScalarBool = true
			outs[j].hostScalarBool = om.scalarBool
		}
		if om.hasScalarFloat {
			outs[j].hasHostScalarFloat = true
			outs[j].hostScalarFloat = om.scalarFloat
		}
	}
}

func copyStagedCapsOnce(api *driver.API, lane *execLane, entry *capturedGraphEntry, capBufs []*Buffer, loopCapsCopied *map[*capturedGraphEntry]bool) error {
	if len(entry.stagedCaps) == 0 {
		return nil
	}
	if *loopCapsCopied != nil && (*loopCapsCopied)[entry] {
		return nil
	}
	arenaPtr := lane.graphArenaPtr
	stream := lane.stream
	for _, sc := range entry.stagedCaps {
		srcPtr, err := capBufs[sc.paramIdx].devicePtrLocked()
		if err != nil {
			return err
		}
		if err := api.MemcpyDtoDAsync(arenaPtr+driver.DevicePtr(sc.offset), srcPtr, sc.byteSize, stream); err != nil {
			return err
		}
	}
	if *loopCapsCopied == nil {
		*loopCapsCopied = make(map[*capturedGraphEntry]bool, 2)
	}
	(*loopCapsCopied)[entry] = true
	return nil
}

// execClosureWithCUDAGraphInContext attempts to execute a loop body closure cf via a captured
// CUDA Graph backed by lane's shared VRAM arena, avoiding per-iteration kernel launch overhead.
// Returns handled=false (with nil error) if this invocation should fall back to eager execution.
func (e *Executable) execClosureWithCUDAGraphInContext(
	cf *compiledFunc,
	lane *execLane,
	paramBufs []*Buffer,
	donate []bool,
	capBufs []*Buffer,
	deviceNum compute.DeviceNum,
	consumedDonate []bool,
	loopCapsCopied *map[*capturedGraphEntry]bool,
) (outBufs []*Buffer, handled bool, err error) {
	b := e.backend
	api := b.api
	stream := lane.stream

	// 1. Evaluate dynamic dim specs & host-computable outputs on host before touching the cache.
	dimSpecKey, outHostMeta, hostOk := evalClosureHostMeta(cf, paramBufs, capBufs)
	if !hostOk {
		return nil, false, nil
	}

	cmap := e.closureGraphCaches[lane.index]
	if cmap == nil {
		cmap = make(map[*compiledFunc]*laneGraphCache, 2)
		e.closureGraphCaches[lane.index] = cmap
	}
	cache := cmap[cf]
	if cache == nil {
		cache = &laneGraphCache{entries: make(map[string]*capturedGraphEntry)}
		cmap[cf] = cache
	}

	key := buildClosureGraphCacheKey(paramBufs, donate, capBufs, dimSpecKey)
	entry := cache.entries[key]
	if entry != nil && entry.disabled {
		return nil, false, nil
	}

	// Fast path: cache hit with matching arena generation, direct param ptrs, and direct cap ptrs!
	if entry != nil && entry.graphExec != 0 && entry.arenaGen == lane.graphArenaGen &&
		entry.directPtrsMatch(paramBufs, nil) && entry.directCapsMatch(capBufs) {
		entry.lastUsed = cache.nextSeq()
		if err := copyStagedCapsOnce(api, lane, entry, capBufs, loopCapsCopied); err != nil {
			return nil, true, err
		}
		outs, rErr := e.replayCUDAGraphInContext(lane, entry, paramBufs, capBufs, donate, deviceNum, consumedDonate)
		if rErr == nil {
			applyHostOutMeta(outs, outHostMeta)
		}
		return outs, true, rErr
	}

	// Defer capture on the very first observation of a key so iteration 0 warms up cuBLAS/PTX
	// and avoids wasting capture effort on one-off keys (e.g., 1-trip loops or init-iter keys).
	if entry == nil || entry.seenCount == 0 {
		if entry == nil {
			if len(cache.entries) >= maxCachedGraphsPerLane {
				var lruKey string
				var lruEntry *capturedGraphEntry
				for k, old := range cache.entries {
					if lruEntry == nil || old.lastUsed < lruEntry.lastUsed {
						lruKey = k
						lruEntry = old
					}
				}
				if lruEntry != nil {
					if lruEntry.graphExec != 0 {
						_ = api.GraphExecDestroy(lruEntry.graphExec)
						lruEntry.graphExec = 0
					}
					delete(cache.entries, lruKey)
				}
			}
			entry = &capturedGraphEntry{}
			cache.entries[key] = entry
		}
		entry.seenCount++
		entry.lastUsed = cache.nextSeq()
		return nil, false, nil
	}

	// Classify params and captures into staged vs direct slots, promoting changing non-in-place
	// inputs and changing captures (<= maxGraphStageInputBytes) so subsequent calls replay with 0 updates.
	var stagedParams map[int]bool
	var stagedCapSet map[int]bool
	var currentStagedBytes uintptr
	if len(entry.stagedParams) > 0 {
		stagedParams = make(map[int]bool, len(entry.stagedParams)+4)
		for k := range entry.stagedParams {
			stagedParams[k] = true
			if k < len(paramBufs) {
				currentStagedBytes += alignUp256(uintptr(paramBufs[k].shape.ByteSize()))
			}
		}
	}
	if len(entry.stagedCapSet) > 0 {
		stagedCapSet = make(map[int]bool, len(entry.stagedCapSet)+4)
		for k := range entry.stagedCapSet {
			stagedCapSet[k] = true
			if k < len(capBufs) {
				currentStagedBytes += alignUp256(uintptr(capBufs[k].shape.ByteSize()))
			}
		}
	}
	if entry.graphExec != 0 {
		donatedOutParams := make(map[int]bool, len(entry.outputSources))
		for j, os := range entry.outputSources {
			// Only keep a donated param direct when it maps back to the same state slot j;
			// cross-slot swaps (e.g. Paddle set_value_0 <- fill_constant_9) ping-pong pointers
			// every iteration and should be promoted to fixed arena staging slots.
			if os.kind == outSourceDonatedInput && os.paramIdx == j {
				donatedOutParams[os.paramIdx] = true
			}
		}
		for _, di := range entry.directInputs {
			if donatedOutParams[di.paramIdx] {
				continue
			}
			ptr, pErr := paramBufs[di.paramIdx].devicePtrLocked()
			if pErr == nil && ptr != di.ptr {
				byteSize := uintptr(paramBufs[di.paramIdx].shape.ByteSize())
				aligned := alignUp256(byteSize)
				if byteSize > 0 && byteSize <= maxGraphStageInputBytes && currentStagedBytes+aligned <= maxGraphTotalStagedBytes {
					if stagedParams == nil {
						stagedParams = make(map[int]bool, 4)
					}
					stagedParams[di.paramIdx] = true
					currentStagedBytes += aligned
				}
			}
		}
		for _, dc := range entry.directCaps {
			ptr, pErr := capBufs[dc.paramIdx].devicePtrLocked()
			if pErr == nil && ptr != dc.ptr {
				byteSize := uintptr(capBufs[dc.paramIdx].shape.ByteSize())
				aligned := alignUp256(byteSize)
				if byteSize > 0 && byteSize <= maxGraphStageInputBytes && currentStagedBytes+aligned <= maxGraphTotalStagedBytes {
					if stagedCapSet == nil {
						stagedCapSet = make(map[int]bool, 4)
					}
					stagedCapSet[dc.paramIdx] = true
					currentStagedBytes += aligned
				}
			}
		}
	}

	var stagedInputs []stagedInputSlot
	var directInputs []directInputSlot
	var stagedCaps []stagedInputSlot
	var directCaps []directInputSlot
	var stagedPrefix uintptr
	paramShapes := make([]shapes.Shape, len(paramBufs))
	for i, buf := range paramBufs {
		paramShapes[i] = buf.shape
		byteSize := uintptr(buf.shape.ByteSize())
		if byteSize == 0 {
			continue
		}
		shouldStage := (stagedParams != nil && stagedParams[i]) || isPreStagedInput(buf, byteSize)
		if shouldStage {
			if stagedParams == nil {
				stagedParams = make(map[int]bool, 4)
			}
			stagedParams[i] = true
			off := stagedPrefix
			stagedPrefix += alignUp256(byteSize)
			stagedInputs = append(stagedInputs, stagedInputSlot{
				paramIdx: i,
				offset:   off,
				byteSize: byteSize,
			})
		} else {
			ptr, pErr := buf.devicePtrLocked()
			if pErr != nil {
				return nil, false, pErr
			}
			directInputs = append(directInputs, directInputSlot{
				paramIdx: i,
				ptr:      ptr,
			})
		}
	}
	for i, buf := range capBufs {
		byteSize := uintptr(buf.shape.ByteSize())
		if byteSize == 0 {
			continue
		}
		if stagedCapSet != nil && stagedCapSet[i] {
			off := stagedPrefix
			stagedPrefix += alignUp256(byteSize)
			stagedCaps = append(stagedCaps, stagedInputSlot{
				paramIdx: i,
				offset:   off,
				byteSize: byteSize,
			})
		} else {
			ptr, pErr := buf.devicePtrLocked()
			if pErr != nil {
				return nil, false, pErr
			}
			directCaps = append(directCaps, directInputSlot{
				paramIdx: i,
				ptr:      ptr,
			})
		}
	}

	// Preload PTX modules and warm up cuBLAS/cuDNN outside capture.
	if err := b.ptxReg.PreloadModulesInContext(cf.neededPTXModules); err != nil {
		return nil, false, nil
	}
	if cf.usesCuBLAS {
		if err := lane.warmupCuBLASForCaptureInContext(); err != nil {
			return nil, false, nil
		}
	}
	if cf.usesCuDNN && b.cfg.useCuDNN {
		_, _, _, _ = lane.initCuDNNInContext()
	}

	neededBytes := estimateGraphArenaBytes(cf, paramShapes, stagedPrefix)
	if entry.neededArenaBytes > neededBytes {
		neededBytes = entry.neededArenaBytes
	}

	var capturedGraph driver.Graph
	var outSources []graphOutSource
	var arenaGen uint64
	var finalHighWater uintptr

	for attempt := range 2 {
		arenaPtr, gen, aErr := lane.ensureGraphArenaInContext(neededBytes)
		if aErr != nil {
			return nil, false, nil
		}
		arenaGen = gen

		captureParams := make([]*Buffer, len(paramBufs))
		captureDonate := make([]bool, len(paramBufs))
		proxyParamStorages := make(map[*bufferStorage]int, len(directInputs))
		stagedIdx := 0
		for i, buf := range paramBufs {
			byteSize := uintptr(buf.shape.ByteSize())
			var st *bufferStorage
			if byteSize == 0 {
				st = &bufferStorage{backend: b, deviceNum: deviceNum, arenaOwned: true}
			} else if stagedIdx < len(stagedInputs) && stagedInputs[stagedIdx].paramIdx == i {
				si := stagedInputs[stagedIdx]
				stagedIdx++
				st = &bufferStorage{
					backend:    b,
					deviceNum:  deviceNum,
					byteSize:   si.byteSize,
					ptr:        arenaPtr + driver.DevicePtr(si.offset),
					arenaOwned: true,
				}
			} else {
				ptr, _ := buf.devicePtrLocked()
				st = &bufferStorage{
					backend:    b,
					deviceNum:  deviceNum,
					byteSize:   byteSize,
					ptr:        ptr,
					arenaOwned: true,
				}
				proxyParamStorages[st] = i
				if i < len(donate) && donate[i] && buf.isUniquelyOwnedLocked() {
					captureDonate[i] = true
				}
			}
			st.refs.Store(1)
			captureParams[i] = &Buffer{
				backend:            b,
				shape:              buf.shape.Clone(),
				deviceNum:          deviceNum,
				storage:            st,
				hasHostScalarInt:   buf.hasHostScalarInt,
				hostScalarInt:      buf.hostScalarInt,
				hasHostScalarBool:  buf.hasHostScalarBool,
				hostScalarBool:     buf.hostScalarBool,
				hasHostScalarFloat: buf.hasHostScalarFloat,
				hostScalarFloat:    buf.hostScalarFloat,
				hostIntVec:         slices.Clone(buf.hostIntVec),
			}
		}

		captureCaps := make([]*Buffer, len(capBufs))
		proxyCapStorages := make(map[*bufferStorage]int, len(directCaps))
		stagedCapIdx := 0
		for i, buf := range capBufs {
			byteSize := uintptr(buf.shape.ByteSize())
			var st *bufferStorage
			if byteSize == 0 {
				st = &bufferStorage{backend: b, deviceNum: deviceNum, arenaOwned: true}
			} else if stagedCapIdx < len(stagedCaps) && stagedCaps[stagedCapIdx].paramIdx == i {
				sc := stagedCaps[stagedCapIdx]
				stagedCapIdx++
				st = &bufferStorage{
					backend:    b,
					deviceNum:  deviceNum,
					byteSize:   sc.byteSize,
					ptr:        arenaPtr + driver.DevicePtr(sc.offset),
					arenaOwned: true,
				}
			} else {
				ptr, _ := buf.devicePtrLocked()
				st = &bufferStorage{
					backend:    b,
					deviceNum:  deviceNum,
					byteSize:   byteSize,
					ptr:        ptr,
					arenaOwned: true,
				}
				proxyCapStorages[st] = i
			}
			st.refs.Store(1)
			captureCaps[i] = &Buffer{
				backend:            b,
				shape:              buf.shape.Clone(),
				deviceNum:          deviceNum,
				storage:            st,
				hasHostScalarInt:   buf.hasHostScalarInt,
				hostScalarInt:      buf.hostScalarInt,
				hasHostScalarBool:  buf.hasHostScalarBool,
				hostScalarBool:     buf.hostScalarBool,
				hasHostScalarFloat: buf.hasHostScalarFloat,
				hostScalarFloat:    buf.hostScalarFloat,
				hostIntVec:         slices.Clone(buf.hostIntVec),
			}
		}

		constStorageMap := make(map[*bufferStorage]*Buffer, len(cf.constBufs))
		for _, cb := range cf.constBufs {
			if cb != nil && cb.storage != nil {
				constStorageMap[cb.storage] = cb
			}
		}

		capArena := newGraphCaptureArena(arenaPtr, lane.graphArenaCap, stagedPrefix)
		capConsumed := make([]bool, len(paramBufs))

		if bErr := api.StreamBeginCapture(stream, driver.StreamCaptureModeThreadLocal); bErr != nil {
			e.recordCaptureFailure(cache, key)
			return nil, false, nil
		}
		lane.activeArena = capArena
		capOuts, capErr := e.execFuncInContextWithProf(cf, captureParams, captureDonate, captureCaps, nil, deviceNum, stream, capConsumed, nil)
		lane.activeArena = nil

		g, endErr := api.StreamEndCapture(stream)
		if capErr != nil || endErr != nil || g == 0 {
			if debugCUDAGraph {
				fmt.Fprintf(os.Stderr, "[cudagraph] closure %q capture failed (attempt %d): capErr=%v endErr=%v g=%v\n", cf.name, attempt, capErr, endErr, g)
			}
			if g != 0 {
				_ = api.GraphDestroy(g)
			}
			for _, ob := range capOuts {
				_ = ob.finalizeOnStreamInContextLocked(stream)
			}
			e.recordCaptureFailure(cache, key)
			return nil, false, nil
		}

		if capArena.overflowed && attempt == 0 {
			_ = api.GraphDestroy(g)
			for _, ob := range capOuts {
				_ = ob.finalizeOnStreamInContextLocked(stream)
			}
			peak := max(capArena.peakHighWater, capArena.highWater)
			neededBytes = alignUp256(peak + peak/4 + (64 << 10))
			continue
		}

		sources := make([]graphOutSource, len(capOuts))
		allClassified := true
		arenaEnd := arenaPtr + driver.DevicePtr(lane.graphArenaCap)
		for j, ob := range capOuts {
			outShape := ob.shape.Clone()
			byteSize := uintptr(outShape.ByteSize())
			if byteSize == 0 {
				sources[j] = graphOutSource{kind: outSourceZero, shape: outShape}
				continue
			}
			if pIdx, isProxy := proxyParamStorages[ob.storage]; isProxy {
				kind := outSourceAliasInput
				if capConsumed[pIdx] {
					kind = outSourceDonatedInput
				}
				sources[j] = graphOutSource{
					kind:       kind,
					shape:      outShape,
					byteSize:   byteSize,
					byteOffset: ob.byteOffset,
					paramIdx:   pIdx,
				}
				continue
			}
			if cIdx, isCapProxy := proxyCapStorages[ob.storage]; isCapProxy {
				sources[j] = graphOutSource{
					kind:       outSourceAliasCap,
					shape:      outShape,
					byteSize:   byteSize,
					byteOffset: ob.byteOffset,
					paramIdx:   cIdx,
				}
				continue
			}
			if cb, isConst := constStorageMap[ob.storage]; isConst {
				sources[j] = graphOutSource{
					kind:       outSourceConst,
					shape:      outShape,
					byteSize:   byteSize,
					byteOffset: ob.byteOffset,
					constBuf:   cb,
				}
				continue
			}
			obPtr, pErr := ob.devicePtrLocked()
			if pErr == nil && obPtr >= arenaPtr && obPtr+driver.DevicePtr(byteSize) <= arenaEnd {
				sources[j] = graphOutSource{
					kind:     outSourceArena,
					shape:    outShape,
					byteSize: byteSize,
					offset:   uintptr(obPtr - arenaPtr),
				}
				continue
			}
			allClassified = false
			break
		}
		for _, ob := range capOuts {
			_ = ob.finalizeOnStreamInContextLocked(stream)
		}
		if !allClassified {
			if debugCUDAGraph {
				fmt.Fprintf(os.Stderr, "[cudagraph] closure %q capture failed: unclassified output\n", cf.name)
			}
			_ = api.GraphDestroy(g)
			e.recordCaptureFailure(cache, key)
			return nil, false, nil
		}

		capturedGraph = g
		outSources = sources
		finalHighWater = max(capArena.peakHighWater, capArena.highWater)
		break
	}

	if capturedGraph == 0 {
		e.recordCaptureFailure(cache, key)
		return nil, false, nil
	}

	entry.lastUsed = cache.nextSeq()
	if entry.graphExec != 0 {
		updated, _ := api.GraphExecUpdate(entry.graphExec, capturedGraph)
		if !updated {
			_ = api.GraphExecDestroy(entry.graphExec)
			entry.graphExec = 0
		}
	}
	if entry.graphExec == 0 {
		ge, iErr := api.GraphInstantiate(capturedGraph, 0)
		_ = api.GraphDestroy(capturedGraph)
		if iErr != nil {
			e.recordCaptureFailure(cache, key)
			return nil, false, nil
		}
		entry.graphExec = ge
	} else {
		_ = api.GraphDestroy(capturedGraph)
	}

	entry.arenaGen = arenaGen
	if finalHighWater > entry.neededArenaBytes {
		entry.neededArenaBytes = finalHighWater
	}
	entry.stagedPrefix = stagedPrefix
	entry.stagedParams = stagedParams
	entry.stagedInputs = stagedInputs
	entry.directInputs = directInputs
	entry.stagedCapSet = stagedCapSet
	entry.stagedCaps = stagedCaps
	entry.directCaps = directCaps
	entry.outputSources = outSources
	entry.captureFailures = 0

	if debugCUDAGraph {
		fmt.Fprintf(os.Stderr, "[cudagraph] closure %q lane=%d captured/updated: staged=%d direct=%d stagedCaps=%d directCaps=%d highWater=%d KiB\n",
			cf.name, lane.index, len(stagedInputs), len(directInputs), len(stagedCaps), len(directCaps), finalHighWater>>10)
	}

	// Force stagedCaps upload on this freshly captured/updated entry.
	if *loopCapsCopied != nil {
		delete(*loopCapsCopied, entry)
	}
	if err := copyStagedCapsOnce(api, lane, entry, capBufs, loopCapsCopied); err != nil {
		return nil, true, err
	}
	outs, rErr := e.replayCUDAGraphInContext(lane, entry, paramBufs, capBufs, donate, deviceNum, consumedDonate)
	if rErr == nil {
		applyHostOutMeta(outs, outHostMeta)
	}
	return outs, true, rErr
}

// tryRunInArenaWhileLoop executes steady-state iterations of a While loop directly inside
// lane's CUDA Graph arena when:
//   - condCF directly returns state[condParamIdx],
//   - bodyCF has a cached CUDA Graph entry with all state params staged in [0, stagedPrefix),
//     all outputs in [stagedPrefix, arenaCap) (outSourceArena), and matching directCaps/arenaGen.
//
// Keeping state resident in the arena cuts per-iteration D2D copies in half (arena[out]->arena[in]
// instead of state->arena[in] + arena[out]->state) and eliminates all per-iteration Buffer
// adoption/finalization overhead. Returns (finalState, done, err); if done is false, state has
// been materialized back to normal Buffers so the caller seamlessly continues the outer loop.
func (e *Executable) tryRunInArenaWhileLoop(
	bodyCF *compiledFunc,
	lane *execLane,
	fastCond *fastWhileCond,
	condCaps []*Buffer,
	state []*Buffer,
	stateOwned []bool,
	donate []bool,
	capBufs []*Buffer,
	deviceNum compute.DeviceNum,
	loopCapsCopied *map[*capturedGraphEntry]bool,
) (newState []*Buffer, done bool, err error) {
	if fastCond == nil {
		return state, false, nil
	}
	cmap := e.closureGraphCaches[lane.index]
	if cmap == nil {
		return state, false, nil
	}
	cache := cmap[bodyCF]
	if cache == nil {
		return state, false, nil
	}

	dimSpecKey, outHostMeta, hostOk := evalClosureHostMeta(bodyCF, state, capBufs)
	if !hostOk {
		return state, false, nil
	}
	key := buildClosureGraphCacheKey(state, donate, capBufs, dimSpecKey)
	entry := cache.entries[key]
	if entry == nil || entry.disabled || entry.graphExec == 0 || len(entry.directInputs) != 0 {
		// An all-staged, all-arena-output GraphExec never mutates paramBufs directly
		// (only reads them once into arena[0..stagedPrefix)), so we can reuse the
		// steady-state all-donated entry right from iteration 0!
		allDonate := make([]bool, len(state))
		for i := range allDonate {
			allDonate[i] = true
		}
		var sb strings.Builder
		for i, buf := range state {
			if i > 0 {
				sb.WriteByte(';')
			}
			sb.WriteString(buf.shape.String())
			sb.WriteString(":d")
		}
		if len(capBufs) > 0 {
			sb.WriteString("|c:")
			for i, buf := range capBufs {
				if i > 0 {
					sb.WriteByte(';')
				}
				sb.WriteString(buf.shape.String())
			}
		}
		if dimSpecKey != "" {
			sb.WriteString("|d:")
			sb.WriteString(dimSpecKey)
		}
		if alt := cache.entries[sb.String()]; alt != nil && !alt.disabled && alt.graphExec != 0 && len(alt.directInputs) == 0 {
			entry = alt
		}
	}
	if entry == nil || entry.disabled || entry.graphExec == 0 || entry.arenaGen != lane.graphArenaGen {
		return state, false, nil
	}
	if len(entry.directInputs) != 0 || !entry.directCapsMatch(capBufs) {
		return state, false, nil
	}
	if len(entry.outputSources) != len(state) {
		return state, false, nil
	}
	// Map each state slot to its staged input slot and verify all non-zero outputs live in arena.
	inSlots := make([]stagedInputSlot, len(state))
	hasInSlot := make([]bool, len(state))
	for _, si := range entry.stagedInputs {
		inSlots[si.paramIdx] = si
		hasInSlot[si.paramIdx] = true
	}
	for j, src := range entry.outputSources {
		if !state[j].shape.Equal(src.shape) {
			return state, false, nil
		}
		if src.kind == outSourceZero {
			continue
		}
		if src.kind != outSourceArena || !hasInSlot[j] || inSlots[j].byteSize != src.byteSize {
			return state, false, nil
		}
	}
	var condSrc graphOutSource
	if fastCond.hasBoolParam {
		if fastCond.boolParamIdx < 0 || fastCond.boolParamIdx >= len(entry.outputSources) {
			return state, false, nil
		}
		condSrc = entry.outputSources[fastCond.boolParamIdx]
		if condSrc.kind != outSourceArena || condSrc.byteSize != 1 {
			return state, false, nil
		}
	}

	b := e.backend
	api := b.api
	stream := lane.stream
	arenaPtr := lane.graphArenaPtr

	if err := copyStagedCapsOnce(api, lane, entry, capBufs, loopCapsCopied); err != nil {
		return state, false, err
	}
	// Upload current state once into the arena's staged input slots.
	for _, si := range entry.stagedInputs {
		srcPtr, pErr := state[si.paramIdx].devicePtrLocked()
		if pErr != nil {
			return state, false, pErr
		}
		if cErr := api.MemcpyDtoDAsync(arenaPtr+driver.DevicePtr(si.offset), srcPtr, si.byteSize, stream); cErr != nil {
			return state, false, cErr
		}
	}

	// Lightweight shadow buffers holding shapes + host metadata for evalClosureHostMeta across iterations.
	hostShadow := make([]*Buffer, len(state))
	for i, sb := range state {
		hostShadow[i] = &Buffer{
			shape:              sb.shape,
			hasHostScalarInt:   sb.hasHostScalarInt,
			hostScalarInt:      sb.hostScalarInt,
			hasHostScalarBool:  sb.hasHostScalarBool,
			hostScalarBool:     sb.hostScalarBool,
			hasHostScalarFloat: sb.hasHostScalarFloat,
			hostScalarFloat:    sb.hostScalarFloat,
			hostIntVec:         sb.hostIntVec,
		}
	}

	var keepByte byte
	var condVal bool
	ranAny := false
	itersRun := 0

	for {
		if ranAny {
			nextDimKey, nextMeta, nextOk := evalClosureHostMeta(bodyCF, hostShadow, capBufs)
			if !nextOk || nextDimKey != dimSpecKey {
				break
			}
			outHostMeta = nextMeta
			// Copy previous iteration's arena outputs directly into staged input slots (disjoint regions).
			for j, src := range entry.outputSources {
				if src.kind != outSourceArena {
					continue
				}
				if cErr := api.MemcpyDtoDAsync(
					arenaPtr+driver.DevicePtr(inSlots[j].offset),
					arenaPtr+driver.DevicePtr(src.offset),
					src.byteSize,
					stream,
				); cErr != nil {
					return state, false, cErr
				}
			}
		}

		entry.lastUsed = cache.nextSeq()
		if lErr := api.GraphLaunch(entry.graphExec, stream); lErr != nil {
			return state, false, lErr
		}
		ranAny = true
		itersRun++

		// Refresh shadow host metadata for the integer bound check & next iteration's shape check.
		for j := range hostShadow {
			hostShadow[j].hasHostScalarInt = false
			hostShadow[j].hasHostScalarBool = false
			hostShadow[j].hasHostScalarFloat = false
			hostShadow[j].hostIntVec = nil
		}
		applyHostOutMeta(hostShadow, outHostMeta)

		// Evaluate integer bound guard purely on host first (0 GPU calls, 0 syncs on pure counted loops!).
		intKeep, intResolved := fastCond.evalIntGuard(hostShadow, condCaps)
		if !intResolved {
			// Cannot evaluate int guard on host; materialize and hand back to outer loop.
			condVal = true
			break
		}
		if !intKeep {
			condVal = false
			break
		}
		if !fastCond.hasBoolParam {
			// Pure counted loop: zero D2H copies and zero StreamSynchronize between iterations!
			condVal = true
			continue
		}

		// Read the 1-byte loop continuation flag directly from the arena output slot.
		if mErr := api.MemcpyDtoHAsync(
			unsafe.Pointer(&keepByte),
			arenaPtr+driver.DevicePtr(condSrc.offset),
			1,
			stream,
		); mErr != nil {
			return state, false, mErr
		}
		if sErr := api.StreamSynchronize(stream); sErr != nil {
			return state, false, sErr
		}
		condVal = keepByte != 0
		hostShadow[fastCond.boolParamIdx].hasHostScalarBool = true
		hostShadow[fastCond.boolParamIdx].hostScalarBool = condVal

		if !condVal {
			break
		}
	}

	// Materialize latest arena outputs back into owned state buffers once.
	outState := make([]*Buffer, len(state))
	for j, src := range entry.outputSources {
		var dst *Buffer
		if stateOwned[j] && state[j] != nil && state[j].isUniquelyOwnedLocked() && state[j].shape.Equal(src.shape) {
			dst = state[j]
			state[j] = nil
			stateOwned[j] = false
			dst.hasHostScalarInt = false
			dst.hasHostScalarBool = false
			dst.hasHostScalarFloat = false
			dst.hostIntVec = nil
		} else {
			var aErr error
			dst, aErr = b.allocBufferOnStreamInContextLocked(deviceNum, src.shape, stream, false)
			if aErr != nil {
				for k := range j {
					if outState[k] != nil {
						_ = outState[k].finalizeOnStreamInContextLocked(stream)
					}
				}
				return state, false, aErr
			}
		}
		if src.kind == outSourceArena {
			dstPtr, pErr := dst.devicePtrLocked()
			if pErr != nil {
				_ = dst.finalizeOnStreamInContextLocked(stream)
				for k := range j {
					if outState[k] != nil {
						_ = outState[k].finalizeOnStreamInContextLocked(stream)
					}
				}
				return state, false, pErr
			}
			if cErr := api.MemcpyDtoDAsync(dstPtr, arenaPtr+driver.DevicePtr(src.offset), src.byteSize, stream); cErr != nil {
				_ = dst.finalizeOnStreamInContextLocked(stream)
				for k := range j {
					if outState[k] != nil {
						_ = outState[k].finalizeOnStreamInContextLocked(stream)
					}
				}
				return state, false, cErr
			}
		}
		dst.hasHostScalarInt = hostShadow[j].hasHostScalarInt
		dst.hostScalarInt = hostShadow[j].hostScalarInt
		dst.hasHostScalarBool = hostShadow[j].hasHostScalarBool
		dst.hostScalarBool = hostShadow[j].hostScalarBool
		dst.hasHostScalarFloat = hostShadow[j].hasHostScalarFloat
		dst.hostScalarFloat = hostShadow[j].hostScalarFloat
		dst.hostIntVec = hostShadow[j].hostIntVec
		outState[j] = dst
	}
	// Free any remaining old owned state buffers that weren't reused.
	for i, sb := range state {
		if sb != nil && stateOwned[i] {
			_ = sb.finalizeOnStreamInContextLocked(stream)
		}
		state[i] = nil
		stateOwned[i] = false
	}
	if debugCUDAGraph {
		fmt.Fprintf(os.Stderr, "[cudagraph] in-arena while ran %d iters (done=%v)\n", itersRun, !condVal)
	}
	return outState, !condVal, nil
}
