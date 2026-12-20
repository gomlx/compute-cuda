// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"strings"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

// validateDynamicInputs verifies concrete runtime input buffers against expected (possibly dynamic)
// parameter shapes and checks consistency of named dynamic axes across parameters.
func validateDynamicInputs(execName string, inputNames []string, expected []shapes.Shape, actual []*Buffer) error {
	namedDims := make(map[string]int)
	for i, exp := range expected {
		got := actual[i].shape
		if got.DType != exp.DType {
			return errors.Errorf("backend %q: Executable %q input %d (%q) dtype mismatch: got %s, want %s",
				BackendName, execName, i, inputNames[i], got, exp)
		}
		if got.Rank() != exp.Rank() {
			return errors.Errorf("backend %q: Executable %q input %d (%q) rank mismatch: got %s, want %s",
				BackendName, execName, i, inputNames[i], got, exp)
		}
		for d, expDim := range exp.Dimensions {
			gotDim := got.Dimensions[d]
			if expDim != shapes.DynamicDim {
				if gotDim != expDim {
					return errors.Errorf("backend %q: Executable %q input %d (%q) axis %d mismatch: got %s, want %s",
						BackendName, execName, i, inputNames[i], d, got, exp)
				}
				continue
			}
			axisName := exp.AxisName(d)
			if axisName != "" && !strings.HasPrefix(axisName, "#") {
				if prev, ok := namedDims[axisName]; ok && prev != gotDim {
					return errors.Errorf("backend %q: Executable %q dynamic axis %q mismatch: %d vs %d",
						BackendName, execName, axisName, prev, gotDim)
				}
				namedDims[axisName] = gotDim
			}
		}
	}
	return nil
}

// resolveConcreteShape derives a node's concrete runtime shape from its concrete input buffers.
func resolveConcreteShape(node *irNode, inBufs []*Buffer) (shapes.Shape, error) {
	switch {
	case isUnaryElementwiseOp(node.opType),
		node.opType == compute.OpTypeConvertDType,
		node.opType == compute.OpTypeIdentity,
		node.opType == compute.OpTypeOptimizationBarrier,
		node.opType == compute.OpTypeSchedulingBarrier,
		node.opType == compute.OpTypeReverse,
		node.opType == compute.OpTypeCumSum,
		node.opType == compute.OpTypeCumMax,
		node.opType == compute.OpTypeDynamicUpdateSlice,
		node.opType == compute.OpTypeSelectAndScatterMax,
		node.opType == compute.OpTypeSelectAndScatterMin,
		node.opType == compute.OpTypeBatchNormForInference,
		node.opType == compute.OpTypeFusedSoftmax,
		node.opType == compute.OpTypeFusedLayerNorm,
		node.opType == compute.OpTypeFusedRoPE,
		node.opType == compute.OpTypeFusedScaledDotProductAttention:
		s := inBufs[0].shape.Clone()
		s.DType = node.shape.DType
		return s, nil

	case node.opType == compute.OpTypeFusedActivation:
		return shapeinference.FusedActivation(inBufs[0].shape, node.data.(fusedActivationParams).Cfg)

	case node.opType == compute.OpTypeFusedActivationVJP:
		p := node.data.(fusedActivationVJPParams)
		yShape, xShape := shapes.Invalid(), shapes.Invalid()
		idx := 0
		if p.HasY {
			yShape = inBufs[idx].shape
			idx++
		}
		if p.HasX {
			xShape = inBufs[idx].shape
			idx++
		}
		return shapeinference.FusedActivationVJP(yShape, xShape, inBufs[idx].shape, p.Cfg)

	case node.opType == compute.OpTypeFusedLinearAttention:
		return inBufs[2].shape.Clone(), nil

	case node.opType == compute.OpTypeFusedDense:
		p := node.data.(fusedDenseParams)
		// Pass Invalid biasShape because FuseDenseBiasAct may attach a reshaped/leading-ones
		// channel bias (e.g. [1, 1, 1, N]) whose size equals N without changing the output shape.
		return shapeinference.FusedDense(inBufs[0].shape, inBufs[1].shape, shapes.Invalid(), p.Options)

	case node.opType == compute.OpTypeQuantizedGather:
		p := node.data.(quantGatherParams)
		idxDims := inBufs[1].shape.Dimensions
		outDims := slices.Clone(idxDims)
		outDims[len(outDims)-1] = p.info.K
		return shapes.Make(node.shape.DType, outDims...), nil

	case node.opType == compute.OpTypeFusedQuantizedDense:
		p := node.data.(fusedQuantizedDenseParams)
		xDims := inBufs[0].shape.Dimensions
		outDims := append(slices.Clone(xDims[:len(xDims)-1]), p.info.N)
		return shapes.Make(node.shape.DType, outDims...), nil

	case isBinaryElementwiseOp(node.opType):
		if node.opType == compute.OpTypeComplex {
			s, err := shapeinference.BinaryOp(compute.OpTypeAdd, inBufs[0].shape, inBufs[1].shape)
			if err != nil {
				return shapes.Invalid(), err
			}
			s.DType = node.shape.DType
			return s, nil
		}
		if _, ok := ptx.CmpOpCode(node.opType); ok {
			return shapeinference.ComparisonOp(node.opType, inBufs[0].shape, inBufs[1].shape)
		}
		return shapeinference.BinaryOp(node.opType, inBufs[0].shape, inBufs[1].shape)

	case node.opType == compute.OpTypeWhere:
		return shapeinference.Where(inBufs[0].shape, inBufs[1].shape, inBufs[2].shape)

	case node.opType == compute.OpTypeClamp:
		s01, err := shapeinference.BinaryOp(compute.OpTypeMin, inBufs[0].shape, inBufs[1].shape)
		if err != nil {
			return shapes.Invalid(), err
		}
		return shapeinference.BinaryOp(compute.OpTypeMax, s01, inBufs[2].shape)

	case node.opType == compute.OpTypeBitcast:
		return shapeinference.Bitcast(inBufs[0].shape, node.shape.DType)

	case node.opType == compute.OpTypeReshape:
		dims := slices.Clone(node.shape.Dimensions)
		inSym := node.inputs[0].shape
		inConcrete := inBufs[0].shape
		var inDynVals []int
		for d, dim := range inSym.Dimensions {
			if dim == shapes.DynamicDim {
				inDynVals = append(inDynVals, inConcrete.Dimensions[d])
			}
		}
		dynPos := 0
		for d, dim := range dims {
			if dim == shapes.DynamicDim {
				if dynPos < len(inDynVals) {
					dims[d] = inDynVals[dynPos]
					dynPos++
				}
			}
		}
		return shapeinference.Reshape(inConcrete, dims)

	case node.opType == compute.OpTypeTranspose:
		return shapeinference.Transpose(inBufs[0].shape, node.data.(transposeParams).permutation)

	case node.opType == compute.OpTypeSlice:
		p := node.data.(sliceParams)
		limits := slices.Clone(p.Limits)
		for d, lim := range limits {
			if lim == shapes.DynamicDim {
				limits[d] = inBufs[0].shape.Dimensions[d]
			}
		}
		return shapeinference.Slice(inBufs[0].shape, p.Starts, limits, p.Strides)

	case node.opType == compute.OpTypeConcatenate:
		inShapes := make([]shapes.Shape, len(inBufs))
		for i, b := range inBufs {
			inShapes[i] = b.shape
		}
		return shapeinference.Concatenate(inShapes, node.data.(concatParams).axis)

	case node.opType == compute.OpTypePad:
		return shapeinference.Pad(inBufs[0].shape, node.data.(padParams).axesConfig...)

	case node.opType == compute.OpTypeGather:
		p := node.data.(gatherParams)
		if p.fused2D {
			outDims := slices.Clone(inBufs[0].shape.Dimensions)
			outDims[p.axis1] = inBufs[1].shape.Size()
			outDims[p.axis2] = inBufs[2].shape.Size()
			return shapes.Make(inBufs[0].shape.DType, outDims...), nil
		}
		sliceSizes := slices.Clone(p.sliceSizes)
		for d, sz := range sliceSizes {
			if sz == shapes.DynamicDim {
				sliceSizes[d] = inBufs[0].shape.Dimensions[d]
			}
		}
		return shapeinference.Gather(inBufs[0].shape, inBufs[1].shape, p.indexVectorAxis,
			p.offsetOutputAxes, p.collapsedSliceAxes, p.startIndexMap, sliceSizes, p.indicesAreSorted)

	case node.opType == compute.OpTypeScatterSum || node.opType == compute.OpTypeScatterMax || node.opType == compute.OpTypeScatterMin:
		p := node.data.(scatterParams)
		return shapeinference.Scatter(inBufs[0].shape, inBufs[1].shape, inBufs[2].shape,
			p.indexVectorAxis, p.updateWindowAxes, p.insertedWindowAxes, p.scatterAxesToOperandAxes)

	case node.opType == compute.OpTypeDynamicSlice:
		return shapeinference.DynamicSlice(inBufs[0].shape, node.data.(dynamicSliceParams).sliceDims)

	case isReduceOp(node.opType):
		if inBufs[0].shape.IsScalar() {
			return inBufs[0].shape.Clone(), nil
		}
		return shapeinference.Reduce(inBufs[0].shape, node.data.(reduceParams).Axes)

	case node.opType == compute.OpTypeArgMinMax:
		return shapeinference.ArgMinMax(inBufs[0].shape, node.data.(argMinMaxParams).axis, node.shape.DType)

	case node.opType == compute.OpTypeDotGeneral:
		p := node.data.(dotGeneralParams)
		return shapeinference.DotGeneral(inBufs[0].shape, p.lhsContractingAxes, p.lhsBatchAxes,
			inBufs[1].shape, p.rhsContractingAxes, p.rhsBatchAxes, p.config)

	case node.opType == compute.OpTypeConvGeneral:
		p := node.data.(convGeneralParams)
		return shapeinference.ConvGeneral(inBufs[0].shape, inBufs[1].shape, p.Axes,
			p.Strides, p.Paddings, p.InputDilations, p.KernelDilations, p.ChannelGroupCount, p.BatchGroupCount)

	case node.opType == compute.OpTypeReduceWindow:
		p := node.data.(reduceWindowParams)
		return shapeinference.ReduceWindow(inBufs[0].shape, p.windowDimensions, p.strides, p.inputDilations, p.windowDilations, p.paddings)

	default:
		return node.shape.Clone(), nil
	}
}

const maxHostIntVecLen = 16

func decodeHostIntVecBytes(shape shapes.Shape, raw []byte) ([]int64, bool) {
	if shape.Rank() != 1 || shape.IsDynamic() || !shape.DType.IsInt() {
		return nil, false
	}
	n := shape.Dimensions[0]
	if n <= 0 || n > maxHostIntVecLen {
		return nil, false
	}
	elemSize := shape.DType.Size()
	if len(raw) < n*elemSize {
		return nil, false
	}
	out := make([]int64, n)
	for i := range n {
		off := i * elemSize
		switch shape.DType {
		case dtypes.Int8:
			out[i] = int64(*(*int8)(unsafe.Pointer(&raw[off])))
		case dtypes.Int16:
			out[i] = int64(*(*int16)(unsafe.Pointer(&raw[off])))
		case dtypes.Int32:
			out[i] = int64(*(*int32)(unsafe.Pointer(&raw[off])))
		case dtypes.Int64:
			out[i] = *(*int64)(unsafe.Pointer(&raw[off]))
		case dtypes.Uint8:
			out[i] = int64(*(*uint8)(unsafe.Pointer(&raw[off])))
		case dtypes.Uint16:
			out[i] = int64(*(*uint16)(unsafe.Pointer(&raw[off])))
		case dtypes.Uint32:
			out[i] = int64(*(*uint32)(unsafe.Pointer(&raw[off])))
		case dtypes.Uint64:
			u := *(*uint64)(unsafe.Pointer(&raw[off]))
			if u > math.MaxInt64 {
				return nil, false
			}
			out[i] = int64(u)
		default:
			return nil, false
		}
	}
	return out, true
}

func decodeScalarIntBytes(shape shapes.Shape, raw []byte) (int64, bool) {
	if !shape.IsScalar() || !shape.DType.IsInt() || len(raw) < shape.DType.Size() {
		return 0, false
	}
	switch shape.DType {
	case dtypes.Int8:
		return int64(*(*int8)(unsafe.Pointer(&raw[0]))), true
	case dtypes.Int16:
		return int64(*(*int16)(unsafe.Pointer(&raw[0]))), true
	case dtypes.Int32:
		return int64(*(*int32)(unsafe.Pointer(&raw[0]))), true
	case dtypes.Int64:
		return *(*int64)(unsafe.Pointer(&raw[0])), true
	case dtypes.Uint8:
		return int64(*(*uint8)(unsafe.Pointer(&raw[0]))), true
	case dtypes.Uint16:
		return int64(*(*uint16)(unsafe.Pointer(&raw[0]))), true
	case dtypes.Uint32:
		return int64(*(*uint32)(unsafe.Pointer(&raw[0]))), true
	case dtypes.Uint64:
		u := *(*uint64)(unsafe.Pointer(&raw[0]))
		if u > math.MaxInt64 {
			return 0, false
		}
		return int64(u), true
	default:
		return 0, false
	}
}

func setBufferHostScalarInt(buf *Buffer, val int64) {
	buf.hasHostScalarInt = true
	buf.hostScalarInt = val
	if buf.shape.Rank() == 1 && buf.shape.Dimensions[0] == 1 {
		buf.hostIntVec = []int64{val}
	}
}

func setBufferHostIntVec(buf *Buffer, vec []int64) {
	buf.hostIntVec = vec
	if len(vec) == 1 {
		buf.hasHostScalarInt = true
		buf.hostScalarInt = vec[0]
	}
}

func propagateHostShapeMeta(dst, src *Buffer) {
	if src == nil || dst == nil {
		return
	}
	outShape := dst.shape
	if src.hasHostScalarInt && outShape.Size() == 1 && outShape.DType == src.shape.DType {
		setBufferHostScalarInt(dst, src.hostScalarInt)
	} else if len(src.hostIntVec) > 0 && len(src.hostIntVec) == outShape.Size() && outShape.DType == src.shape.DType {
		if outShape.Rank() == 1 {
			setBufferHostIntVec(dst, src.hostIntVec)
		} else if outShape.Size() == 1 {
			setBufferHostScalarInt(dst, src.hostIntVec[0])
		}
	}
	if src.hasHostScalarBool && outShape.Size() == 1 && outShape.DType == dtypes.Bool {
		dst.hasHostScalarBool = true
		dst.hostScalarBool = src.hostScalarBool
	}
	if src.hasHostScalarFloat && outShape.Size() == 1 && outShape.DType == src.shape.DType {
		dst.hasHostScalarFloat = true
		dst.hostScalarFloat = src.hostScalarFloat
	}
}

func evalHostIntVecBinary(op compute.OpType, dtype dtypes.DType, a, b *Buffer, outLen int) ([]int64, bool) {
	if outLen <= 0 || outLen > maxHostIntVecLen || (dtype != dtypes.Int64 && dtype != dtypes.Int32) {
		return nil, false
	}
	aVec, bVec := a.hostIntVec, b.hostIntVec
	aScalar, bScalar := a.hasHostScalarInt, b.hasHostScalarInt
	if len(aVec) != outLen && !aScalar {
		return nil, false
	}
	if len(bVec) != outLen && !bScalar {
		return nil, false
	}
	out := make([]int64, outLen)
	for i := range outLen {
		av := a.hostScalarInt
		if len(aVec) == outLen {
			av = aVec[i]
		}
		bv := b.hostScalarInt
		if len(bVec) == outLen {
			bv = bVec[i]
		}
		v, ok := evalHostScalarIntBinary(op, dtype, av, bv)
		if !ok {
			return nil, false
		}
		out[i] = v
	}
	return out, true
}

func evalHostGather1D(gp gatherParams, operand, indices *Buffer, outShape shapes.Shape) ([]int64, bool) {
	if gp.fused2D || operand.shape.Rank() != 1 || len(operand.hostIntVec) != operand.shape.Size() {
		return nil, false
	}
	if len(gp.startIndexMap) != 1 || gp.startIndexMap[0] != 0 || len(gp.sliceSizes) != 1 || gp.sliceSizes[0] != 1 {
		return nil, false
	}
	if !outShape.DType.IsInt() || outShape.Size() <= 0 || outShape.Size() > maxHostIntVecLen {
		return nil, false
	}
	if outShape.Rank() > 1 {
		return nil, false
	}
	n := len(operand.hostIntVec)
	clampIdx := func(idx int64) int {
		if idx < 0 {
			return 0
		}
		if int(idx) >= n {
			return n - 1
		}
		return int(idx)
	}
	if indices.hasHostScalarInt && outShape.Size() == 1 {
		return []int64{operand.hostIntVec[clampIdx(indices.hostScalarInt)]}, true
	}
	if len(indices.hostIntVec) == outShape.Size() {
		out := make([]int64, len(indices.hostIntVec))
		for i, idx := range indices.hostIntVec {
			out[i] = operand.hostIntVec[clampIdx(idx)]
		}
		return out, true
	}
	return nil, false
}

func evalHostReduceIntVec(op compute.OpType, dtype dtypes.DType, vec []int64) (int64, bool) {
	if len(vec) == 0 || (dtype != dtypes.Int64 && dtype != dtypes.Int32) {
		return 0, false
	}
	var acc int64
	switch op {
	case compute.OpTypeReduceProduct:
		acc = 1
		for _, v := range vec {
			acc *= v
		}
	case compute.OpTypeReduceSum:
		for _, v := range vec {
			acc += v
		}
	case compute.OpTypeReduceMin:
		acc = vec[0]
		for _, v := range vec[1:] {
			if v < acc {
				acc = v
			}
		}
	case compute.OpTypeReduceMax:
		acc = vec[0]
		for _, v := range vec[1:] {
			if v > acc {
				acc = v
			}
		}
	default:
		return 0, false
	}
	return convertHostScalarInt(dtype, acc)
}

func decodeScalarFloatBytes(shape shapes.Shape, raw []byte) (float64, bool) {
	if shape.IsDynamic() || shape.Size() != 1 || shape.Rank() > 1 || len(raw) < shape.DType.Size() {
		return 0, false
	}
	switch shape.DType {
	case dtypes.Float32:
		return float64(*(*float32)(unsafe.Pointer(&raw[0]))), true
	case dtypes.Float64:
		return *(*float64)(unsafe.Pointer(&raw[0])), true
	default:
		return 0, false
	}
}

func evalHostScalarFloatUnary(op compute.OpType, dtype dtypes.DType, v float64) (float64, bool) {
	if dtype != dtypes.Float32 && dtype != dtypes.Float64 {
		return 0, false
	}
	var res float64
	switch op {
	case compute.OpTypeCeil:
		res = math.Ceil(v)
	case compute.OpTypeFloor:
		res = math.Floor(v)
	case compute.OpTypeRound:
		res = math.RoundToEven(v)
	case compute.OpTypeNeg:
		res = -v
	case compute.OpTypeAbs:
		res = math.Abs(v)
	default:
		return 0, false
	}
	if dtype == dtypes.Float32 {
		res = float64(float32(res))
	}
	return res, true
}

func evalHostScalarFloatBinary(op compute.OpType, dtype dtypes.DType, a, b float64) (float64, bool) {
	if dtype != dtypes.Float32 && dtype != dtypes.Float64 {
		return 0, false
	}
	var res float64
	switch op {
	case compute.OpTypeAdd:
		res = a + b
	case compute.OpTypeSub:
		res = a - b
	case compute.OpTypeMul:
		res = a * b
	case compute.OpTypeDiv:
		if b == 0 {
			return 0, false
		}
		res = a / b
	case compute.OpTypeMax:
		res = math.Max(a, b)
	case compute.OpTypeMin:
		res = math.Min(a, b)
	default:
		return 0, false
	}
	if dtype == dtypes.Float32 {
		res = float64(float32(res))
	}
	return res, true
}

func convertHostFloatToScalarInt(dtype dtypes.DType, v float64) (int64, bool) {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, false
	}
	return convertHostScalarInt(dtype, int64(v))
}

func convertHostScalarInt(dtype dtypes.DType, v int64) (int64, bool) {
	switch dtype {
	case dtypes.Int64:
		return v, true
	case dtypes.Int32:
		return int64(int32(v)), true
	case dtypes.Int16:
		return int64(int16(v)), true
	case dtypes.Int8:
		return int64(int8(v)), true
	default:
		return 0, false
	}
}

func evalHostScalarIntBinary(op compute.OpType, dtype dtypes.DType, a, b int64) (int64, bool) {
	if dtype != dtypes.Int64 && dtype != dtypes.Int32 {
		return 0, false
	}
	var res int64
	switch op {
	case compute.OpTypeAdd:
		res = a + b
	case compute.OpTypeSub:
		res = a - b
	case compute.OpTypeMul:
		res = a * b
	case compute.OpTypeDiv:
		if b == 0 {
			return 0, false
		}
		res = a / b
	case compute.OpTypeRem:
		if b == 0 {
			return 0, false
		}
		res = a % b
	case compute.OpTypeMax:
		res = max(a, b)
	case compute.OpTypeMin:
		res = min(a, b)
	default:
		return 0, false
	}
	return convertHostScalarInt(dtype, res)
}

func evalHostScalarIntCompare(op compute.OpType, a, b int64) (bool, bool) {
	switch op {
	case compute.OpTypeEqual, compute.OpTypeEqualTotalOrder:
		return a == b, true
	case compute.OpTypeNotEqual, compute.OpTypeNotEqualTotalOrder:
		return a != b, true
	case compute.OpTypeLessThan, compute.OpTypeLessThanTotalOrder:
		return a < b, true
	case compute.OpTypeLessOrEqual, compute.OpTypeLessOrEqualTotalOrder:
		return a <= b, true
	case compute.OpTypeGreaterThan, compute.OpTypeGreaterThanTotalOrder:
		return a > b, true
	case compute.OpTypeGreaterOrEqual, compute.OpTypeGreaterOrEqualTotalOrder:
		return a >= b, true
	default:
		return false, false
	}
}

func evalHostScalarBoolBinary(op compute.OpType, a, b bool) (bool, bool) {
	switch op {
	case compute.OpTypeLogicalAnd:
		return a && b, true
	case compute.OpTypeLogicalOr:
		return a || b, true
	case compute.OpTypeLogicalXor:
		return a != b, true
	case compute.OpTypeEqual, compute.OpTypeEqualTotalOrder:
		return a == b, true
	case compute.OpTypeNotEqual, compute.OpTypeNotEqualTotalOrder:
		return a != b, true
	default:
		return false, false
	}
}

func (e *Executable) readScalarIntInContext(buf *Buffer, stream driver.Stream) (int, error) {
	if buf.shape.Size() != 1 {
		return 0, errors.Errorf("backend %q: expected scalar integer buffer, got %s", BackendName, buf.shape)
	}
	if buf.hasHostScalarInt {
		return int(buf.hostScalarInt), nil
	}
	ptr, err := buf.devicePtrLocked()
	if err != nil {
		return 0, err
	}
	var raw [8]byte
	byteSize := uintptr(buf.shape.DType.Size())
	if err := e.backend.api.MemcpyDtoHAsync(unsafe.Pointer(&raw[0]), ptr, byteSize, stream); err != nil {
		return 0, err
	}
	if err := e.backend.api.StreamSynchronize(stream); err != nil {
		return 0, err
	}
	switch buf.shape.DType {
	case dtypes.Int8:
		return int(*(*int8)(unsafe.Pointer(&raw[0]))), nil
	case dtypes.Int16:
		return int(*(*int16)(unsafe.Pointer(&raw[0]))), nil
	case dtypes.Int32:
		return int(*(*int32)(unsafe.Pointer(&raw[0]))), nil
	case dtypes.Int64:
		return int(*(*int64)(unsafe.Pointer(&raw[0]))), nil
	case dtypes.Uint8:
		return int(*(*uint8)(unsafe.Pointer(&raw[0]))), nil
	case dtypes.Uint16:
		return int(*(*uint16)(unsafe.Pointer(&raw[0]))), nil
	case dtypes.Uint32:
		return int(*(*uint32)(unsafe.Pointer(&raw[0]))), nil
	case dtypes.Uint64:
		return int(*(*uint64)(unsafe.Pointer(&raw[0]))), nil
	default:
		return 0, errors.Errorf("backend %q: unsupported integer dtype %s for scalar int", BackendName, buf.shape.DType)
	}
}

func (e *Executable) readScalarBoolInContext(buf *Buffer, stream driver.Stream) (bool, error) {
	if buf.shape.Size() != 1 || buf.shape.DType != dtypes.Bool {
		return false, errors.Errorf("backend %q: expected scalar Bool buffer, got %s", BackendName, buf.shape)
	}
	if buf.hasHostScalarBool {
		return buf.hostScalarBool, nil
	}
	ptr, err := buf.devicePtrLocked()
	if err != nil {
		return false, err
	}
	var b byte
	if err := e.backend.api.MemcpyDtoHAsync(unsafe.Pointer(&b), ptr, 1, stream); err != nil {
		return false, err
	}
	if err := e.backend.api.StreamSynchronize(stream); err != nil {
		return false, err
	}
	return b != 0, nil
}

func (e *Executable) uploadHostBytesInContext(src []byte, dst *Buffer, stream driver.Stream) error {
	if len(src) == 0 {
		return nil
	}
	dstPtr, err := dst.devicePtrLocked()
	if err != nil {
		return err
	}
	if err := e.backend.api.MemcpyHtoDAsync(dstPtr, unsafe.Pointer(unsafe.SliceData(src)), uintptr(len(src)), stream); err != nil {
		return err
	}
	// Sync before host slice src can be garbage collected.
	err = e.backend.api.StreamSynchronize(stream)
	runtime.KeepAlive(src)
	return err
}

func (e *Executable) writeInlineI64InContext(vals []int64, dst *Buffer, stream driver.Stream) error {
	n := len(vals)
	if n == 0 {
		return nil
	}
	if n <= ptx.MaxBroadcastRank {
		dstPtr, err := dst.devicePtrLocked()
		if err != nil {
			return err
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, "write_i64_inline")
		if err != nil {
			return err
		}
		var spec ptx.InlineI64Spec
		for i, v := range vals {
			spec.Vals[i] = v
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(dstPtr))
		ka.PushUint32(uint32(n))
		arena.PushValue(ka, spec)
		err = e.backend.api.LaunchKernel(fn, 1, 1, 1, uint32(n), 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}
	srcBytes := unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), n*8)
	err := e.uploadHostBytesInContext(srcBytes, dst, stream)
	runtime.KeepAlive(vals)
	return err
}

func (e *Executable) execDynamicShapeInContext(cf *compiledFunc, node *irNode, in *Buffer, deviceNum compute.DeviceNum, stream driver.Stream) (*Buffer, error) {
	rank := in.shape.Rank()
	var dims []int64
	if rank > 0 {
		dims = make([]int64, rank)
		for i, d := range in.shape.Dimensions {
			dims[i] = int64(d)
		}
	}
	if cf != nil && cf.hostOnly != nil && cf.hostOnly[node.id] {
		buf := &Buffer{
			backend:    e.backend,
			shape:      shapes.Make(dtypes.Int64, rank),
			deviceNum:  deviceNum,
			hostIntVec: dims,
		}
		if rank == 1 {
			buf.hasHostScalarInt = true
			buf.hostScalarInt = dims[0]
		}
		return buf, nil
	}
	outBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dtypes.Int64, rank), stream)
	if err != nil {
		return nil, err
	}
	if rank == 0 {
		return outBuf, nil
	}
	if err := e.writeInlineI64InContext(dims, outBuf, stream); err != nil {
		_ = outBuf.finalizeOnStreamInContextLocked(stream)
		return nil, err
	}
	if rank <= maxHostIntVecLen {
		outBuf.hostIntVec = dims
		if rank == 1 {
			outBuf.hasHostScalarInt = true
			outBuf.hostScalarInt = dims[0]
		}
	}
	return outBuf, nil
}

func (e *Executable) execDynamicDimSizeInContext(cf *compiledFunc, node *irNode, in *Buffer, deviceNum compute.DeviceNum, stream driver.Stream) (*Buffer, error) {
	axis := node.data.(dynamicDimSizeParams).axis
	val := int64(in.shape.Dimensions[axis])
	if cf != nil && cf.hostOnly[node.id] {
		return &Buffer{
			backend:          e.backend,
			shape:            shapes.Make(dtypes.Int64),
			deviceNum:        deviceNum,
			hasHostScalarInt: true,
			hostScalarInt:    val,
		}, nil
	}
	outBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dtypes.Int64), stream)
	if err != nil {
		return nil, err
	}
	vals := [1]int64{val}
	if err := e.writeInlineI64InContext(vals[:], outBuf, stream); err != nil {
		_ = outBuf.finalizeOnStreamInContextLocked(stream)
		return nil, err
	}
	outBuf.hasHostScalarInt = true
	outBuf.hostScalarInt = val
	return outBuf, nil
}

func (e *Executable) execDynamicReshapeInContext(node *irNode, inBufs []*Buffer, deviceNum compute.DeviceNum, stream driver.Stream) (*Buffer, error) {
	operand := inBufs[0]
	specs := node.data.(dynamicReshapeParams).specs
	dims := make([]int, len(specs))
	valIdx := 1
	knownProd := 1
	inferredIdx := -1

	for i, spec := range specs {
		if spec.Name == "" {
			dims[i] = spec.Static
			knownProd *= spec.Static
		} else if spec.Value != nil {
			sz, err := e.readScalarIntInContext(inBufs[valIdx], stream)
			if err != nil {
				return nil, err
			}
			valIdx++
			if sz < 0 {
				return nil, errors.Errorf("backend %q: DynamicReshape axis %q size %d < 0", BackendName, spec.Name, sz)
			}
			dims[i] = sz
			knownProd *= sz
		} else {
			inferredIdx = i
		}
	}

	if inferredIdx >= 0 {
		if knownProd == 0 {
			return nil, errors.Errorf("backend %q: DynamicReshape cannot infer dimension when product of other dims is 0", BackendName)
		}
		total := operand.shape.Size()
		if total%knownProd != 0 {
			return nil, errors.Errorf("backend %q: DynamicReshape volume %d not divisible by %d", BackendName, total, knownProd)
		}
		dims[inferredIdx] = total / knownProd
	}
	targetShape := shapes.Make(operand.shape.DType, dims...)
	if targetShape.Size() != operand.shape.Size() {
		return nil, errors.Errorf("backend %q: DynamicReshape size mismatch %s != %s", BackendName, targetShape, operand.shape)
	}
	outBuf, err := operand.aliasWithShapeOffsetLocked(targetShape, 0, false)
	if err != nil {
		return nil, err
	}
	propagateHostShapeMeta(outBuf, operand)
	return outBuf, nil
}

func (e *Executable) execDynamicBroadcastInDimInContext(node *irNode, inBufs []*Buffer, deviceNum compute.DeviceNum, stream driver.Stream) (*Buffer, error) {
	operand := inBufs[0]
	p := node.data.(dynamicBroadcastInDimParams)
	dims := make([]int, len(p.specs))
	valIdx := 1

	for i, spec := range p.specs {
		if spec.Name == "" {
			dims[i] = spec.Static
		} else if spec.Value != nil {
			sz, err := e.readScalarIntInContext(inBufs[valIdx], stream)
			if err != nil {
				return nil, err
			}
			valIdx++
			if sz < 0 {
				return nil, errors.Errorf("backend %q: DynamicBroadcastInDim axis %q size %d < 0", BackendName, spec.Name, sz)
			}
			dims[i] = sz
		} else {
			resolved := false
			for opAxis, outAxis := range p.broadcastAxes {
				if outAxis == i {
					dims[i] = operand.shape.Dimensions[opAxis]
					resolved = true
					break
				}
			}
			if !resolved {
				return nil, errors.Errorf("backend %q: DynamicBroadcastInDim could not resolve axis %d (%q)", BackendName, i, spec.Name)
			}
		}
	}

	targetShape := shapes.Make(operand.shape.DType, dims...)
	// Validate runtime broadcast compatibility for every mapped operand axis.
	for opAxis, outAxis := range p.broadcastAxes {
		inDim := operand.shape.Dimensions[opAxis]
		outDim := targetShape.Dimensions[outAxis]
		if inDim != 1 && inDim != outDim {
			return nil, errors.Errorf("backend %q: DynamicBroadcastInDim runtime mismatch: operand[%d]=%d cannot broadcast to target[%d]=%d",
				BackendName, opAxis, inDim, outAxis, outDim)
		}
	}

	// Zero-copy view when broadcast preserves element order and total size (only inserts/keeps size-1 dims).
	if isZeroCopyBroadcast(operand.shape, targetShape, p.broadcastAxes) {
		outBuf, err := operand.aliasWithShapeOffsetLocked(targetShape, 0, false)
		if err != nil {
			return nil, err
		}
		propagateHostShapeMeta(outBuf, operand)
		return outBuf, nil
	}

	outBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, targetShape, stream)
	if err != nil {
		return nil, err
	}
	if err := e.execBroadcastWithAxesInContext(operand, outBuf, p.broadcastAxes, stream); err != nil {
		_ = outBuf.finalizeOnStreamInContextLocked(stream)
		return nil, err
	}
	if targetShape.Rank() == 1 && targetShape.Size() > 0 && targetShape.Size() <= maxHostIntVecLen &&
		operand.hasHostScalarInt && targetShape.DType == operand.shape.DType {
		vec := make([]int64, targetShape.Size())
		for i := range vec {
			vec[i] = operand.hostScalarInt
		}
		setBufferHostIntVec(outBuf, vec)
	}
	return outBuf, nil
}

func (e *Executable) execDynamicIotaInContext(node *irNode, inBufs []*Buffer, deviceNum compute.DeviceNum, stream driver.Stream) (*Buffer, error) {
	p := node.data.(dynamicIotaParams)
	dims := make([]int, len(p.specs))
	valIdx := 0

	for i, spec := range p.specs {
		if spec.Name == "" {
			dims[i] = spec.Static
		} else if spec.Value != nil {
			sz, err := e.readScalarIntInContext(inBufs[valIdx], stream)
			if err != nil {
				return nil, err
			}
			valIdx++
			if sz < 0 {
				return nil, errors.Errorf("backend %q: DynamicIota axis %q size %d < 0", BackendName, spec.Name, sz)
			}
			dims[i] = sz
		} else if node.shape.Dimensions[i] >= 0 {
			dims[i] = node.shape.Dimensions[i]
		} else {
			return nil, errors.Errorf("backend %q: DynamicIota unresolved axis %d (%q)", BackendName, i, spec.Name)
		}
	}
	targetShape := shapes.Make(node.shape.DType, dims...)
	outBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, targetShape, stream)
	if err != nil {
		return nil, err
	}
	if err := e.execIotaAxisInContext(p.iotaAxis, outBuf, stream); err != nil {
		_ = outBuf.finalizeOnStreamInContextLocked(stream)
		return nil, err
	}
	if targetShape.Rank() == 1 && targetShape.DType.IsInt() && targetShape.Size() > 0 && targetShape.Size() <= maxHostIntVecLen {
		vec := make([]int64, targetShape.Size())
		for i := range vec {
			vec[i] = int64(i)
		}
		setBufferHostIntVec(outBuf, vec)
	}
	return outBuf, nil
}

func (e *Executable) execDynamicPadInContext(node *irNode, inBufs []*Buffer, deviceNum compute.DeviceNum, stream driver.Stream) (*Buffer, error) {
	operand := inBufs[0]
	fill := inBufs[1]
	dynCfgs := node.data.(dynamicPadParams).axesConfig
	axesCfg := make([]compute.PadAxis, len(dynCfgs))
	valIdx := 2

	for i, cfg := range dynCfgs {
		start := cfg.Start
		if cfg.StartValue != nil {
			v, err := e.readScalarIntInContext(inBufs[valIdx], stream)
			if err != nil {
				return nil, err
			}
			valIdx++
			start = v
		}
		end := cfg.End
		if cfg.EndValue != nil {
			v, err := e.readScalarIntInContext(inBufs[valIdx], stream)
			if err != nil {
				return nil, err
			}
			valIdx++
			end = v
		}
		interior := cfg.Interior
		if cfg.InteriorValue != nil {
			v, err := e.readScalarIntInContext(inBufs[valIdx], stream)
			if err != nil {
				return nil, err
			}
			valIdx++
			interior = v
		}
		if interior < 0 {
			return nil, errors.Errorf("backend %q: DynamicPad interior padding %d < 0", BackendName, interior)
		}
		axesCfg[i] = compute.PadAxis{Start: start, End: end, Interior: interior}
	}

	allZeroPad := true
	for _, cfg := range axesCfg {
		if cfg.Start != 0 || cfg.End != 0 || cfg.Interior != 0 {
			allZeroPad = false
			break
		}
	}
	if allZeroPad {
		return operand.aliasWithShapeOffsetLocked(operand.shape, 0, false)
	}

	outShape, err := shapeinference.Pad(operand.shape, axesCfg...)
	if err != nil {
		return nil, err
	}
	outBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
	if err != nil {
		return nil, err
	}
	if err := e.execPadWithConfigInContext(operand, fill, outBuf, axesCfg, stream); err != nil {
		_ = outBuf.finalizeOnStreamInContextLocked(stream)
		return nil, err
	}
	return outBuf, nil
}

func (e *Executable) execNonZeroInContext(node *irNode, in *Buffer, deviceNum compute.DeviceNum, stream driver.Stream) (*Buffer, error) {
	cfg := node.data.(compute.NonZeroConfig)
	rank := in.shape.Rank()
	total := in.shape.Size()

	var positions []int
	if total > 0 {
		byteSize := int(in.shape.ByteSize())
		hostBytes := make([]byte, byteSize)
		inPtr, err := in.devicePtrLocked()
		if err != nil {
			return nil, err
		}
		if err := e.backend.api.MemcpyDtoHAsync(unsafe.Pointer(&hostBytes[0]), inPtr, uintptr(byteSize), stream); err != nil {
			return nil, err
		}
		if err := e.backend.api.StreamSynchronize(stream); err != nil {
			return nil, err
		}
		positions = findNonZeroPositions(in.shape.DType, hostBytes, total)
		runtime.KeepAlive(hostBytes)
	}

	count := len(positions)
	outDims := []int{count, rank}
	if cfg.Transpose {
		outDims = []int{rank, count}
	}
	outShape := shapes.Make(dtypes.Int64, outDims...)
	outBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
	if err != nil {
		return nil, err
	}
	if outShape.IsZeroSize() {
		return outBuf, nil
	}

	coords := make([]int64, count*rank)
	for col, pos := range positions {
		p := pos
		for axis := rank - 1; axis >= 0; axis-- {
			dim := in.shape.Dimensions[axis]
			coord := int64(p % dim)
			if cfg.Transpose {
				coords[axis*count+col] = coord
			} else {
				coords[col*rank+axis] = coord
			}
			p /= dim
		}
	}
	srcBytes := unsafe.Slice((*byte)(unsafe.Pointer(&coords[0])), len(coords)*8)
	if err := e.uploadHostBytesInContext(srcBytes, outBuf, stream); err != nil {
		_ = outBuf.finalizeOnStreamInContextLocked(stream)
		return nil, err
	}
	runtime.KeepAlive(coords)
	return outBuf, nil
}

func findNonZeroPositions(dt dtypes.DType, raw []byte, n int) []int {
	base := unsafe.Pointer(unsafe.SliceData(raw))
	var pos []int
	switch dt {
	case dtypes.Bool:
		s := unsafe.Slice((*byte)(base), n)
		for i, v := range s {
			if v != 0 {
				pos = append(pos, i)
			}
		}
	case dtypes.Int8, dtypes.Uint8:
		s := unsafe.Slice((*uint8)(base), n)
		for i, v := range s {
			if v != 0 {
				pos = append(pos, i)
			}
		}
	case dtypes.Int16, dtypes.Uint16:
		s := unsafe.Slice((*uint16)(base), n)
		for i, v := range s {
			if v != 0 {
				pos = append(pos, i)
			}
		}
	case dtypes.Int32, dtypes.Uint32:
		s := unsafe.Slice((*uint32)(base), n)
		for i, v := range s {
			if v != 0 {
				pos = append(pos, i)
			}
		}
	case dtypes.Int64, dtypes.Uint64:
		s := unsafe.Slice((*uint64)(base), n)
		for i, v := range s {
			if v != 0 {
				pos = append(pos, i)
			}
		}
	case dtypes.Float16:
		s := unsafe.Slice((*float16.Float16)(base), n)
		for i, v := range s {
			if v.Float32() != 0 {
				pos = append(pos, i)
			}
		}
	case dtypes.BFloat16:
		s := unsafe.Slice((*bfloat16.BFloat16)(base), n)
		for i, v := range s {
			if v.Float32() != 0 {
				pos = append(pos, i)
			}
		}
	case dtypes.Float32:
		s := unsafe.Slice((*float32)(base), n)
		for i, v := range s {
			if v != 0 || math.IsNaN(float64(v)) {
				pos = append(pos, i)
			}
		}
	case dtypes.Float64:
		s := unsafe.Slice((*float64)(base), n)
		for i, v := range s {
			if v != 0 || math.IsNaN(v) {
				pos = append(pos, i)
			}
		}
	case dtypes.Complex64:
		s := unsafe.Slice((*complex64)(base), n)
		for i, v := range s {
			if v != 0 {
				pos = append(pos, i)
			}
		}
	case dtypes.Complex128:
		s := unsafe.Slice((*complex128)(base), n)
		for i, v := range s {
			if v != 0 {
				pos = append(pos, i)
			}
		}
	}
	return pos
}

var _ = fmt.Sprintf
