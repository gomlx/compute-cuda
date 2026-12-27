// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

type transposeParams struct {
	permutation []int
	scaleIdx    int  // >0: input index for pre-transpose column scale [cols]
	resIdx      int  // >0: input index for post-transpose residual [outShape]
	cacheWeight bool // true: static conv weight transpose eligible for backend caching
}

// GetPermutation returns the transpose permutation (implements passes.TransposePermInfo).
func (p transposeParams) GetPermutation() []int { return p.permutation }

func (p transposeParams) HasTransposeScale() bool    { return p.scaleIdx > 0 }
func (p transposeParams) HasTransposeResidual() bool { return p.resIdx > 0 }
func (p transposeParams) WithTransposeScale(inputIdx int) any {
	p.scaleIdx = inputIdx
	return p
}
func (p transposeParams) WithTransposeResidual(inputIdx int) any {
	p.resIdx = inputIdx
	return p
}

type concatParams struct {
	axis int
}

// GetAxis returns the concatenation axis (implements passes.AxisProvider).
func (p concatParams) GetAxis() int { return p.axis }

type padParams struct {
	axesConfig []compute.PadAxis
}

type reverseParams struct {
	axes []int
}

type iotaParams struct {
	iotaAxis int
}

// GetAxis returns the iota axis (implements passes.AxisProvider).
func (p iotaParams) GetAxis() int { return p.iotaAxis }

type gatherParams struct {
	indexVectorAxis    int
	offsetOutputAxes   []int
	collapsedSliceAxes []int
	startIndexMap      []int
	sliceSizes         []int
	indicesAreSorted   bool

	// Pass-fused 2D separable Gather (FuseGather2D): inputs = [operand, idx1, idx2]
	// gathering along adjacent axes axis1 and axis2 (= axis1 + 1).
	fused2D bool
	axis1   int
	axis2   int
}

// IsAxis0ScalarGather reports whether this Gather extracts a single full slice along axis 0
// using a scalar/size-1 index (e.g. historyState[commitIdx] for speculative linear-state rollback).
func (p gatherParams) IsAxis0ScalarGather(opShape, idxShape, outShape shapes.Shape) bool {
	if p.fused2D || opShape.IsDynamic() || idxShape.IsDynamic() || outShape.IsDynamic() {
		return false
	}
	opRank := opShape.Rank()
	if opRank < 2 || outShape.Rank() != opRank-1 || idxShape.Size() != 1 {
		return false
	}
	if len(p.startIndexMap) != 1 || p.startIndexMap[0] != 0 ||
		len(p.collapsedSliceAxes) != 1 || p.collapsedSliceAxes[0] != 0 ||
		len(p.sliceSizes) != opRank || p.sliceSizes[0] != 1 ||
		len(p.offsetOutputAxes) != opRank-1 {
		return false
	}
	for a := 1; a < opRank; a++ {
		if p.sliceSizes[a] != opShape.Dimensions[a] ||
			outShape.Dimensions[a-1] != opShape.Dimensions[a] ||
			p.offsetOutputAxes[a-1] != a-1 {
			return false
		}
	}
	return true
}

// SingleAxisGatherAxis checks if this Gather is a rank-preserving single-axis gather along
// one axis (preserving all other axes in identical positions, including dynamic batch axes).
func (p gatherParams) SingleAxisGatherAxis(opShape, idxShape, outShape shapes.Shape) (int, bool) {
	if p.fused2D {
		return -1, false
	}
	opRank := opShape.Rank()
	outRank := outShape.Rank()
	idxRank := idxShape.Rank()
	if opRank < 2 || opRank != outRank || idxRank == 0 || idxShape.IsDynamic() || idxShape.Size() <= 0 {
		return -1, false
	}
	if len(p.startIndexMap) != 1 || len(p.collapsedSliceAxes) != 1 || len(p.sliceSizes) != opRank || len(p.offsetOutputAxes) != opRank-1 {
		return -1, false
	}
	axis := p.startIndexMap[0]
	if axis < 0 || axis >= opRank || p.collapsedSliceAxes[0] != axis {
		return -1, false
	}
	if p.indexVectorAxis < 0 || p.indexVectorAxis > idxRank {
		return -1, false
	}
	if p.indexVectorAxis < idxRank && idxShape.Dimensions[p.indexVectorAxis] != 1 {
		return -1, false
	}
	// Verify all non-gathered axes match operand dimensions and stay at the same axis index.
	k := 0
	for d := range opRank {
		if d == axis {
			if p.sliceSizes[d] != 1 {
				return -1, false
			}
			continue
		}
		ss := p.sliceSizes[d]
		if ss != shapes.DynamicDim && ss != opShape.Dimensions[d] {
			return -1, false
		}
		if p.offsetOutputAxes[k] != d {
			return -1, false
		}
		k++
	}
	return axis, true
}

func (p gatherParams) WithFusedGather2D(axis1, axis2 int) any {
	p.fused2D = true
	p.axis1 = axis1
	p.axis2 = axis2
	return p
}

type scatterParams struct {
	indexVectorAxis          int
	updateWindowAxes         []int
	insertedWindowAxes       []int
	scatterAxesToOperandAxes []int
	indicesAreSorted         bool
	uniqueIndices            bool
}

type dynamicSliceParams struct {
	sliceDims []int
}

func (f *Function) Reshape(x compute.Value, dimensions ...int) (compute.Value, error) {
	if err := f.checkWritable("Reshape"); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(x, "Reshape")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.Reshape(xNode.shape, dimensions)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: Reshape(%s -> %v)", BackendName, xNode.shape, dimensions)
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeReshape,
		shape:  outShape,
		inputs: []*irNode{xNode},
	}), nil
}

func (f *Function) Transpose(x compute.Value, permutation ...int) (compute.Value, error) {
	if err := f.checkWritable("Transpose"); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(x, "Transpose")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.Transpose(xNode.shape, permutation)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: Transpose(%s, %v)", BackendName, xNode.shape, permutation)
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeTranspose,
		shape:  outShape,
		inputs: []*irNode{xNode},
		data:   transposeParams{permutation: slices.Clone(permutation)},
	}), nil
}

func (f *Function) BroadcastInDim(operand compute.Value, outputShape shapes.Shape, broadcastAxes []int) (compute.Value, error) {
	if err := f.checkWritable("BroadcastInDim"); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(operand, "BroadcastInDim")
	if err != nil {
		return nil, err
	}
	if err := shapeinference.BroadcastInDim(xNode.shape, outputShape, broadcastAxes, f.knownDynamicAxisNames()); err != nil {
		return nil, errors.Wrapf(err, "backend %q: BroadcastInDim(%s -> %s, axes=%v)", BackendName, xNode.shape, outputShape, broadcastAxes)
	}
	if outputShape.IsDynamic() {
		specs := make([]compute.DynamicDimensionSpec, outputShape.Rank())
		for i, dim := range outputShape.Dimensions {
			if dim == shapes.DynamicDim {
				specs[i] = compute.DynamicDimensionSpec{Name: outputShape.AxisName(i)}
			} else {
				specs[i] = compute.DynamicDimensionSpec{Static: dim}
			}
		}
		return f.DynamicBroadcastInDim(operand, broadcastAxes, specs...)
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeBroadcastInDim,
		shape:  outputShape.Clone(),
		inputs: []*irNode{xNode},
		data:   broadcastInDimParams{BroadcastAxes: slices.Clone(broadcastAxes)},
	}), nil
}

func (f *Function) Slice(x compute.Value, starts, limits, strides []int) (compute.Value, error) {
	if err := f.checkWritable("Slice"); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(x, "Slice")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.Slice(xNode.shape, starts, limits, strides)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: Slice(%s)", BackendName, xNode.shape)
	}
	normStrides := slices.Clone(strides)
	if len(normStrides) == 0 {
		normStrides = make([]int, len(starts))
		for i := range normStrides {
			normStrides[i] = 1
		}
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeSlice,
		shape:  outShape,
		inputs: []*irNode{xNode},
		data: sliceParams{
			Starts:  slices.Clone(starts),
			Limits:  slices.Clone(limits),
			Strides: normStrides,
		},
	}), nil
}

func (f *Function) Concatenate(axis int, operands ...compute.Value) (compute.Value, error) {
	if err := f.checkWritable("Concatenate"); err != nil {
		return nil, err
	}
	if len(operands) == 0 {
		return nil, errors.Errorf("backend %q: Concatenate requires at least one operand", BackendName)
	}
	nodes := make([]*irNode, len(operands))
	inShapes := make([]shapes.Shape, len(operands))
	for i, op := range operands {
		n, err := f.unwrapNode(op, "Concatenate")
		if err != nil {
			return nil, err
		}
		nodes[i] = n
		inShapes[i] = n.shape
	}
	outShape, err := shapeinference.Concatenate(inShapes, axis)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: Concatenate(axis=%d)", BackendName, axis)
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeConcatenate,
		shape:  outShape,
		inputs: nodes,
		data:   concatParams{axis: axis},
	}), nil
}

func (f *Function) Pad(x, fillValue compute.Value, axesConfig ...compute.PadAxis) (compute.Value, error) {
	if err := f.checkWritable("Pad"); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(x, "Pad(x)")
	if err != nil {
		return nil, err
	}
	fillNode, err := f.unwrapNode(fillValue, "Pad(fillValue)")
	if err != nil {
		return nil, err
	}
	if !fillNode.shape.IsScalar() {
		return nil, errors.Errorf("backend %q: Pad fillValue must be scalar, got %s", BackendName, fillNode.shape)
	}
	if fillNode.shape.DType != xNode.shape.DType {
		return nil, errors.Errorf("backend %q: Pad fillValue dtype %s != operand dtype %s", BackendName, fillNode.shape.DType, xNode.shape.DType)
	}
	outShape, err := shapeinference.Pad(xNode.shape, axesConfig...)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: Pad(%s)", BackendName, xNode.shape)
	}
	return f.addNode(&irNode{
		opType: compute.OpTypePad,
		shape:  outShape,
		inputs: []*irNode{xNode, fillNode},
		data:   padParams{axesConfig: slices.Clone(axesConfig)},
	}), nil
}

func (f *Function) Reverse(x compute.Value, axes ...int) (compute.Value, error) {
	if err := f.checkWritable("Reverse"); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(x, "Reverse")
	if err != nil {
		return nil, err
	}
	rank := xNode.shape.Rank()
	for _, a := range axes {
		if a < 0 || a >= rank {
			return nil, errors.Errorf("backend %q: Reverse axis %d out of range for rank %d", BackendName, a, rank)
		}
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeReverse,
		shape:  xNode.shape.Clone(),
		inputs: []*irNode{xNode},
		data:   reverseParams{axes: slices.Clone(axes)},
	}), nil
}

func (f *Function) Iota(shape shapes.Shape, iotaAxis int) (compute.Value, error) {
	if err := f.checkWritable("Iota"); err != nil {
		return nil, err
	}
	if !shape.Ok() {
		return nil, errors.Errorf("backend %q: Iota requires valid shape, got %s", BackendName, shape)
	}
	if shape.IsDynamic() {
		specs := make([]compute.DynamicDimensionSpec, shape.Rank())
		for i, dim := range shape.Dimensions {
			if dim == shapes.DynamicDim {
				specs[i] = compute.DynamicDimensionSpec{Name: shape.AxisName(i)}
			} else {
				specs[i] = compute.DynamicDimensionSpec{Static: dim}
			}
		}
		return f.DynamicIota(shape.DType, iotaAxis, specs...)
	}
	if iotaAxis < 0 || iotaAxis >= shape.Rank() {
		return nil, errors.Errorf("backend %q: Iota axis %d out of range for %s", BackendName, iotaAxis, shape)
	}
	if !f.builder.backend.capabilities.DTypes[shape.DType] {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: Iota unsupported dtype %s", BackendName, shape.DType)
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeIota,
		shape:  shape.Clone(),
		data:   iotaParams{iotaAxis: iotaAxis},
	}), nil
}

func (f *Function) Gather(
	operand, startIndices compute.Value,
	indexVectorAxis int,
	offsetOutputAxes, collapsedSliceAxes, startIndexMap, sliceSizes []int,
	indicesAreSorted bool,
) (compute.Value, error) {
	if err := f.checkWritable("Gather"); err != nil {
		return nil, err
	}
	opNode, err := f.unwrapNode(operand, "Gather(operand)")
	if err != nil {
		return nil, err
	}
	idxNode, err := f.unwrapNode(startIndices, "Gather(startIndices)")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.Gather(opNode.shape, idxNode.shape, indexVectorAxis, offsetOutputAxes, collapsedSliceAxes, startIndexMap, sliceSizes, indicesAreSorted)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: Gather", BackendName)
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeGather,
		shape:  outShape,
		inputs: []*irNode{opNode, idxNode},
		data: gatherParams{
			indexVectorAxis:    indexVectorAxis,
			offsetOutputAxes:   slices.Clone(offsetOutputAxes),
			collapsedSliceAxes: slices.Clone(collapsedSliceAxes),
			startIndexMap:      slices.Clone(startIndexMap),
			sliceSizes:         slices.Clone(sliceSizes),
			indicesAreSorted:   indicesAreSorted,
		},
	}), nil
}

func (f *Function) addScatterOp(
	op compute.OpType,
	operand, scatterIndices, updates compute.Value,
	indexVectorAxis int,
	updateWindowAxes, insertedWindowAxes, scatterAxesToOperandAxes []int,
	indicesAreSorted, uniqueIndices bool,
) (compute.Value, error) {
	if err := f.checkWritable(op.String()); err != nil {
		return nil, err
	}
	opNode, err := f.unwrapNode(operand, op.String()+"(operand)")
	if err != nil {
		return nil, err
	}
	idxNode, err := f.unwrapNode(scatterIndices, op.String()+"(indices)")
	if err != nil {
		return nil, err
	}
	updNode, err := f.unwrapNode(updates, op.String()+"(updates)")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.Scatter(opNode.shape, idxNode.shape, updNode.shape, indexVectorAxis, updateWindowAxes, insertedWindowAxes, scatterAxesToOperandAxes)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: %s", BackendName, op)
	}
	return f.addNode(&irNode{
		opType: op,
		shape:  outShape,
		inputs: []*irNode{opNode, idxNode, updNode},
		data: scatterParams{
			indexVectorAxis:          indexVectorAxis,
			updateWindowAxes:         slices.Clone(updateWindowAxes),
			insertedWindowAxes:       slices.Clone(insertedWindowAxes),
			scatterAxesToOperandAxes: slices.Clone(scatterAxesToOperandAxes),
			indicesAreSorted:         indicesAreSorted,
			uniqueIndices:            uniqueIndices,
		},
	}), nil
}

func (f *Function) ScatterSum(operand, scatterIndices, updates compute.Value, indexVectorAxis int, updateWindowAxes, insertedWindowAxes, scatterAxesToOperandAxes []int, indicesAreSorted, uniqueIndices bool) (compute.Value, error) {
	return f.addScatterOp(compute.OpTypeScatterSum, operand, scatterIndices, updates, indexVectorAxis, updateWindowAxes, insertedWindowAxes, scatterAxesToOperandAxes, indicesAreSorted, uniqueIndices)
}

func (f *Function) ScatterMax(operand, scatterIndices, updates compute.Value, indexVectorAxis int, updateWindowAxes, insertedWindowAxes, scatterAxesToOperandAxes []int, indicesAreSorted, uniqueIndices bool) (compute.Value, error) {
	return f.addScatterOp(compute.OpTypeScatterMax, operand, scatterIndices, updates, indexVectorAxis, updateWindowAxes, insertedWindowAxes, scatterAxesToOperandAxes, indicesAreSorted, uniqueIndices)
}

func (f *Function) ScatterMin(operand, scatterIndices, updates compute.Value, indexVectorAxis int, updateWindowAxes, insertedWindowAxes, scatterAxesToOperandAxes []int, indicesAreSorted, uniqueIndices bool) (compute.Value, error) {
	return f.addScatterOp(compute.OpTypeScatterMin, operand, scatterIndices, updates, indexVectorAxis, updateWindowAxes, insertedWindowAxes, scatterAxesToOperandAxes, indicesAreSorted, uniqueIndices)
}

func (f *Function) DynamicSlice(operand compute.Value, startIndices []compute.Value, sliceDims []int) (compute.Value, error) {
	if err := f.checkWritable("DynamicSlice"); err != nil {
		return nil, err
	}
	opNode, err := f.unwrapNode(operand, "DynamicSlice(operand)")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.DynamicSlice(opNode.shape, sliceDims)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: DynamicSlice", BackendName)
	}
	inputs := make([]*irNode, 1+len(startIndices))
	inputs[0] = opNode
	for i, idx := range startIndices {
		n, err := f.unwrapNode(idx, "DynamicSlice(startIndex)")
		if err != nil {
			return nil, err
		}
		if !n.shape.DType.IsInt() {
			return nil, errors.Errorf("backend %q: DynamicSlice index %d must be integer, got %s", BackendName, i, n.shape)
		}
		inputs[1+i] = n
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeDynamicSlice,
		shape:  outShape,
		inputs: inputs,
		data:   dynamicSliceParams{sliceDims: slices.Clone(sliceDims)},
	}), nil
}

func (f *Function) DynamicUpdateSlice(operand, update compute.Value, startIndices []compute.Value) (compute.Value, error) {
	if err := f.checkWritable("DynamicUpdateSlice"); err != nil {
		return nil, err
	}
	opNode, err := f.unwrapNode(operand, "DynamicUpdateSlice(operand)")
	if err != nil {
		return nil, err
	}
	updNode, err := f.unwrapNode(update, "DynamicUpdateSlice(update)")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.DynamicUpdateSlice(opNode.shape, updNode.shape)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: DynamicUpdateSlice", BackendName)
	}
	inputs := make([]*irNode, 2+len(startIndices))
	inputs[0] = opNode
	inputs[1] = updNode
	for i, idx := range startIndices {
		n, err := f.unwrapNode(idx, "DynamicUpdateSlice(startIndex)")
		if err != nil {
			return nil, err
		}
		if !n.shape.DType.IsInt() {
			return nil, errors.Errorf("backend %q: DynamicUpdateSlice index %d must be integer, got %s", BackendName, i, n.shape)
		}
		inputs[2+i] = n
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeDynamicUpdateSlice,
		shape:  outShape,
		inputs: inputs,
	}), nil
}
