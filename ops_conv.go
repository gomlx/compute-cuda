// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

type reduceWindowParams struct {
	reductionType    compute.ReduceOpType
	windowDimensions []int
	strides          []int
	inputDilations   []int
	windowDilations  []int
	paddings         [][2]int
	hasPostScale     bool
	postScale        float64
}

// CanFuseReduceWindowPostScale reports whether this ReduceWindow is a 2D NHWC or NCHW float
// Sum reduction guaranteed to execute on the 2D ReduceWindow fast paths supporting postScale.
func (p reduceWindowParams) CanFuseReduceWindowPostScale(inShape, outShape shapes.Shape) bool {
	if p.reductionType != compute.ReduceOpSum || p.hasPostScale {
		return false
	}
	if inShape.Rank() != 4 || outShape.Rank() != 4 {
		return false
	}
	dt := outShape.DType
	if dt != dtypes.Float32 && dt != dtypes.Float64 && dt != dtypes.Float16 && dt != dtypes.BFloat16 {
		return false
	}
	for _, d := range p.inputDilations {
		if d > 1 {
			return false
		}
	}
	w0, w1, w2, w3 := 1, 1, 1, 1
	if len(p.windowDimensions) == 4 {
		w0, w1, w2, w3 = p.windowDimensions[0], p.windowDimensions[1], p.windowDimensions[2], p.windowDimensions[3]
	}
	s0, s1, s2, s3 := w0, w1, w2, w3
	if len(p.strides) == 4 {
		s0, s1, s2, s3 = p.strides[0], p.strides[1], p.strides[2], p.strides[3]
	}
	// NHWC: window on axes (1, 2), batch/channel axes (0, 3) unreduced.
	if inShape.Dimensions[0] == outShape.Dimensions[0] && inShape.Dimensions[3] == outShape.Dimensions[3] &&
		w0 == 1 && w3 == 1 && s0 == 1 && s3 == 1 {
		padOK := true
		padH, padW := 0, 0
		if len(p.paddings) == 4 {
			if p.paddings[0][0] != 0 || p.paddings[0][1] != 0 || p.paddings[3][0] != 0 || p.paddings[3][1] != 0 {
				padOK = false
			}
			padH, padW = p.paddings[1][0], p.paddings[2][0]
		}
		if padOK && (w1 > 1 || w2 > 1 || s1 > 1 || s2 > 1 || padH != 0 || padW != 0) {
			return true
		}
	}
	// NCHW: window on axes (2, 3), batch/channel axes (0, 1) unreduced.
	if inShape.Dimensions[0] == outShape.Dimensions[0] && inShape.Dimensions[1] == outShape.Dimensions[1] &&
		w0 == 1 && w1 == 1 && s0 == 1 && s1 == 1 {
		padOK := true
		if len(p.paddings) == 4 {
			if p.paddings[0][0] != 0 || p.paddings[0][1] != 0 || p.paddings[1][0] != 0 || p.paddings[1][1] != 0 {
				padOK = false
			}
		}
		if padOK {
			return true
		}
	}
	return false
}

func (p reduceWindowParams) WithReduceWindowPostScale(scale float64) any {
	p.hasPostScale = true
	p.postScale = scale
	return p
}

type selectAndScatterParams struct {
	windowDimensions []int
	windowStrides    []int
	paddings         [][2]int
	isMin            bool
}

type batchNormParams struct {
	epsilon     float32
	featureAxis int
}

func (f *Function) ConvGeneral(
	input, kernel compute.Value,
	axes compute.ConvolveAxesConfig,
	strides []int,
	paddings [][2]int,
	inputDilations, kernelDilations []int,
	channelGroupCount, batchGroupCount int,
) (compute.Value, error) {
	if err := f.checkWritable("ConvGeneral"); err != nil {
		return nil, err
	}
	inNode, err := f.unwrapNode(input, "ConvGeneral(input)")
	if err != nil {
		return nil, err
	}
	kNode, err := f.unwrapNode(kernel, "ConvGeneral(kernel)")
	if err != nil {
		return nil, err
	}
	if channelGroupCount <= 0 {
		channelGroupCount = 1
	}
	if batchGroupCount <= 0 {
		batchGroupCount = 1
	}
	outShape, err := shapeinference.ConvGeneral(
		inNode.shape, kNode.shape, axes,
		strides, paddings, inputDilations, kernelDilations,
		channelGroupCount, batchGroupCount,
	)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: ConvGeneral(%s, %s)", BackendName, inNode.shape, kNode.shape)
	}
	axesCopy := axes
	axesCopy.InputSpatial = slices.Clone(axes.InputSpatial)
	axesCopy.KernelSpatial = slices.Clone(axes.KernelSpatial)
	axesCopy.OutputSpatial = slices.Clone(axes.OutputSpatial)

	return f.addNode(&irNode{
		opType: compute.OpTypeConvGeneral,
		shape:  outShape,
		inputs: []*irNode{inNode, kNode},
		data: convGeneralParams{
			Axes:              axesCopy,
			Strides:           slices.Clone(strides),
			Paddings:          slices.Clone(paddings),
			InputDilations:    slices.Clone(inputDilations),
			KernelDilations:   slices.Clone(kernelDilations),
			ChannelGroupCount: channelGroupCount,
			BatchGroupCount:   batchGroupCount,
		},
	}), nil
}

func (f *Function) ReduceWindow(
	input compute.Value,
	reductionType compute.ReduceOpType,
	windowDimensions, strides, inputDilations, windowDilations []int,
	paddings [][2]int,
) (compute.Value, error) {
	if err := f.checkWritable("ReduceWindow"); err != nil {
		return nil, err
	}
	inNode, err := f.unwrapNode(input, "ReduceWindow")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.ReduceWindow(
		inNode.shape, windowDimensions, strides, inputDilations, windowDilations, paddings,
	)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: ReduceWindow(%s)", BackendName, inNode.shape)
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeReduceWindow,
		shape:  outShape,
		inputs: []*irNode{inNode},
		data: reduceWindowParams{
			reductionType:    reductionType,
			windowDimensions: slices.Clone(windowDimensions),
			strides:          slices.Clone(strides),
			inputDilations:   slices.Clone(inputDilations),
			windowDilations:  slices.Clone(windowDilations),
			paddings:         slices.Clone(paddings),
		},
	}), nil
}

func (f *Function) addSelectAndScatterOp(
	op compute.OpType,
	operand, source compute.Value,
	windowDimensions, windowStrides []int,
	paddings [][2]int,
	isMin bool,
) (compute.Value, error) {
	if err := f.checkWritable(op.String()); err != nil {
		return nil, err
	}
	opNode, err := f.unwrapNode(operand, op.String()+"(operand)")
	if err != nil {
		return nil, err
	}
	srcNode, err := f.unwrapNode(source, op.String()+"(source)")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.SelectAndScatter(opNode.shape, srcNode.shape, windowDimensions, windowStrides, paddings)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: %s", BackendName, op)
	}
	return f.addNode(&irNode{
		opType: op,
		shape:  outShape,
		inputs: []*irNode{opNode, srcNode},
		data: selectAndScatterParams{
			windowDimensions: slices.Clone(windowDimensions),
			windowStrides:    slices.Clone(windowStrides),
			paddings:         slices.Clone(paddings),
			isMin:            isMin,
		},
	}), nil
}

func (f *Function) SelectAndScatterMax(operand, source compute.Value, windowDimensions, windowStrides []int, paddings [][2]int) (compute.Value, error) {
	return f.addSelectAndScatterOp(compute.OpTypeSelectAndScatterMax, operand, source, windowDimensions, windowStrides, paddings, false)
}

func (f *Function) SelectAndScatterMin(operand, source compute.Value, windowDimensions, windowStrides []int, paddings [][2]int) (compute.Value, error) {
	return f.addSelectAndScatterOp(compute.OpTypeSelectAndScatterMin, operand, source, windowDimensions, windowStrides, paddings, true)
}

func validateBatchNormAxisAndVec(op string, operandShape shapes.Shape, featureAxis int, vecName string, vecShape shapes.Shape) error {
	if !operandShape.DType.IsFloat() {
		return errors.Errorf("backend %q: %s requires floating-point operand, got %s", BackendName, op, operandShape.DType)
	}
	if featureAxis < 0 || featureAxis >= operandShape.Rank() {
		return errors.Errorf("backend %q: %s featureAxis %d out of range for %s", BackendName, op, featureAxis, operandShape)
	}
	c := operandShape.Dimensions[featureAxis]
	if vecShape.Rank() != 1 || vecShape.Dimensions[0] != c || vecShape.DType != operandShape.DType {
		return errors.Errorf("backend %q: %s %s shape %s must be 1D [%d] of dtype %s",
			BackendName, op, vecName, vecShape, c, operandShape.DType)
	}
	return nil
}

func (f *Function) BatchNormForInference(operand, scale, offset, mean, variance compute.Value, epsilon float32, featureAxis int) (compute.Value, error) {
	if err := f.checkWritable("BatchNormForInference"); err != nil {
		return nil, err
	}
	opNode, err := f.unwrapNode(operand, "BatchNormForInference(operand)")
	if err != nil {
		return nil, err
	}
	scNode, err := f.unwrapNode(scale, "BatchNormForInference(scale)")
	if err != nil {
		return nil, err
	}
	offNode, err := f.unwrapNode(offset, "BatchNormForInference(offset)")
	if err != nil {
		return nil, err
	}
	meanNode, err := f.unwrapNode(mean, "BatchNormForInference(mean)")
	if err != nil {
		return nil, err
	}
	varNode, err := f.unwrapNode(variance, "BatchNormForInference(variance)")
	if err != nil {
		return nil, err
	}
	for _, check := range []struct {
		name string
		s    shapes.Shape
	}{
		{"scale", scNode.shape},
		{"offset", offNode.shape},
		{"mean", meanNode.shape},
		{"variance", varNode.shape},
	} {
		if err := validateBatchNormAxisAndVec("BatchNormForInference", opNode.shape, featureAxis, check.name, check.s); err != nil {
			return nil, err
		}
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeBatchNormForInference,
		shape:  opNode.shape.Clone(),
		inputs: []*irNode{opNode, scNode, offNode, meanNode, varNode},
		data:   batchNormParams{epsilon: epsilon, featureAxis: featureAxis},
	}), nil
}

func (f *Function) BatchNormForTraining(operand, scale, offset compute.Value, epsilon float32, featureAxis int) (compute.Value, compute.Value, compute.Value, error) {
	if err := f.checkWritable("BatchNormForTraining"); err != nil {
		return nil, nil, nil, err
	}
	opNode, err := f.unwrapNode(operand, "BatchNormForTraining(operand)")
	if err != nil {
		return nil, nil, nil, err
	}
	scNode, err := f.unwrapNode(scale, "BatchNormForTraining(scale)")
	if err != nil {
		return nil, nil, nil, err
	}
	offNode, err := f.unwrapNode(offset, "BatchNormForTraining(offset)")
	if err != nil {
		return nil, nil, nil, err
	}
	if err := validateBatchNormAxisAndVec("BatchNormForTraining", opNode.shape, featureAxis, "scale", scNode.shape); err != nil {
		return nil, nil, nil, err
	}
	if err := validateBatchNormAxisAndVec("BatchNormForTraining", opNode.shape, featureAxis, "offset", offNode.shape); err != nil {
		return nil, nil, nil, err
	}
	statShape := shapes.Make(opNode.shape.DType, opNode.shape.Dimensions[featureAxis])
	projs := f.addMultiOutputNode(
		compute.OpTypeBatchNormForTraining,
		[]shapes.Shape{opNode.shape.Clone(), statShape.Clone(), statShape},
		[]*irNode{opNode, scNode, offNode},
		batchNormParams{epsilon: epsilon, featureAxis: featureAxis},
	)
	return projs[0], projs[1], projs[2], nil
}

func (f *Function) BatchNormGradient(operand, scale, mean, variance, gradOutput compute.Value, epsilon float32, featureAxis int) (compute.Value, compute.Value, compute.Value, error) {
	if err := f.checkWritable("BatchNormGradient"); err != nil {
		return nil, nil, nil, err
	}
	opNode, err := f.unwrapNode(operand, "BatchNormGradient(operand)")
	if err != nil {
		return nil, nil, nil, err
	}
	scNode, err := f.unwrapNode(scale, "BatchNormGradient(scale)")
	if err != nil {
		return nil, nil, nil, err
	}
	meanNode, err := f.unwrapNode(mean, "BatchNormGradient(mean)")
	if err != nil {
		return nil, nil, nil, err
	}
	varNode, err := f.unwrapNode(variance, "BatchNormGradient(variance)")
	if err != nil {
		return nil, nil, nil, err
	}
	gradNode, err := f.unwrapNode(gradOutput, "BatchNormGradient(gradOutput)")
	if err != nil {
		return nil, nil, nil, err
	}
	if !gradNode.shape.Equal(opNode.shape) {
		return nil, nil, nil, errors.Errorf("backend %q: BatchNormGradient gradOutput shape %s != operand shape %s", BackendName, gradNode.shape, opNode.shape)
	}
	for _, check := range []struct {
		name string
		s    shapes.Shape
	}{
		{"scale", scNode.shape},
		{"mean", meanNode.shape},
		{"variance", varNode.shape},
	} {
		if err := validateBatchNormAxisAndVec("BatchNormGradient", opNode.shape, featureAxis, check.name, check.s); err != nil {
			return nil, nil, nil, err
		}
	}
	statShape := shapes.Make(opNode.shape.DType, opNode.shape.Dimensions[featureAxis])
	projs := f.addMultiOutputNode(
		compute.OpTypeBatchNormGradient,
		[]shapes.Shape{opNode.shape.Clone(), statShape.Clone(), statShape},
		[]*irNode{opNode, scNode, meanNode, varNode, gradNode},
		batchNormParams{epsilon: epsilon, featureAxis: featureAxis},
	)
	return projs[0], projs[1], projs[2], nil
}
