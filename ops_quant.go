// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

type quantGatherParams struct {
	info        shapeinference.QuantizedGatherInfo
	scheme      compute.QuantizationScheme
	ggmlType    compute.GGMLQuantType
	packedDType dtypes.DType
	scaleIdx    int
	zpIdx       int
}

type fusedQuantizedDenseParams struct {
	info            shapeinference.QuantizedDenseInfo
	wScheme         compute.QuantizationScheme
	wGGMLType       compute.GGMLQuantType
	wPackedDType    dtypes.DType
	xHasQuant       bool
	xScheme         compute.QuantizationScheme
	xGGMLType       compute.GGMLQuantType
	outHasQuant     bool
	quantizedMatmul bool
	weightLayout    compute.DenseLayout
	activation      compute.ActivationConfig
	wScaleIdx       int
	wZPIdx          int
	xScaleIdx       int
	xZPIdx          int
	biasIdx         int
	biasIsI32       bool
	colScaleIdx     int
	residualIdx     int
	outScaleIdx     int
	outZPIdx        int
}

// GGMLSiblingMergeInfo reports whether this FusedQuantizedDense node is a plain float-in/float-out
// GGML projection with no bias or activation, eligible for sibling merging in FuseSiblingDense.
func (p fusedQuantizedDenseParams) GGMLSiblingMergeInfo() (compute.GGMLQuantType, compute.DenseLayout, bool, bool) {
	if p.wScheme != compute.QuantGGML || p.xHasQuant || p.outHasQuant || p.biasIdx >= 0 ||
		p.colScaleIdx >= 0 || p.residualIdx >= 0 ||
		p.activation.Type != compute.ActivationNone || p.weightLayout != compute.DenseLayoutOutputsInput {
		return 0, 0, false, false
	}
	return p.wGGMLType, p.weightLayout, p.quantizedMatmul, true
}

func (p fusedQuantizedDenseParams) CanFuseQuantizedDenseBias() bool {
	return !p.outHasQuant && p.biasIdx < 0 && p.colScaleIdx < 0 && p.residualIdx < 0 && p.activation.Type == compute.ActivationNone
}

func (p fusedQuantizedDenseParams) WithFusedQuantizedDenseBias(biasIdx int) any {
	p.biasIdx = biasIdx
	return p
}

func (p fusedQuantizedDenseParams) CanFuseQuantizedDenseColScale() bool {
	return !p.outHasQuant && !p.quantizedMatmul && !p.biasIsI32 &&
		p.colScaleIdx < 0 && p.residualIdx < 0 &&
		p.activation.Type == compute.ActivationNone &&
		(p.wScheme == compute.QuantLinear || p.wScheme == compute.QuantNF4 || p.wScheme == compute.QuantFP4)
}

func (p fusedQuantizedDenseParams) WithFusedQuantizedDenseColScale(colScaleIdx int) any {
	p.colScaleIdx = colScaleIdx
	return p
}

func (p fusedQuantizedDenseParams) CanFuseQuantizedDenseResidual() bool {
	return !p.outHasQuant && !p.quantizedMatmul && !p.biasIsI32 &&
		p.residualIdx < 0 &&
		p.activation.Type == compute.ActivationNone &&
		(p.wScheme == compute.QuantLinear || p.wScheme == compute.QuantNF4 || p.wScheme == compute.QuantFP4)
}

func (p fusedQuantizedDenseParams) WithFusedQuantizedDenseResidual(residualIdx int) any {
	p.residualIdx = residualIdx
	return p
}

func (p fusedQuantizedDenseParams) CanFuseQuantizedDenseActivation() bool {
	return !p.outHasQuant && p.colScaleIdx < 0 && p.residualIdx < 0 && p.activation.Type == compute.ActivationNone
}

func (p fusedQuantizedDenseParams) WithFusedQuantizedDenseActivation(cfg compute.ActivationConfig) any {
	p.activation = cfg
	return p
}

// Linear4BitSiblingMergeInfo reports whether this FusedQuantizedDense node is a packed 4-bit
// QuantLinear projection eligible for zero-copy sibling multi-output grouping in FuseSiblingDense.
func (p fusedQuantizedDenseParams) Linear4BitSiblingMergeInfo() (
	wsRowBlk, wsColBlk, wsNumColBlks int,
	wzRowBlk, wzColBlk, wzNumColBlks int,
	wScaleIdx, wZPIdx, biasIdx int,
	act compute.ActivationType,
	quantizedMatmul bool,
	ok bool,
) {
	if p.wScheme != compute.QuantLinear || p.xHasQuant || p.outHasQuant ||
		p.colScaleIdx >= 0 || p.residualIdx >= 0 ||
		p.weightLayout != compute.DenseLayoutOutputsInput ||
		p.wScaleIdx < 0 || p.activation.Type == compute.ActivationSwiGLU {
		return 0, 0, 0, 0, 0, 0, -1, -1, -1, 0, false, false
	}
	return max(1, p.info.WeightScaleLayout.RowBlockSize),
		max(1, p.info.WeightScaleLayout.ColBlockSize),
		max(1, p.info.WeightScaleLayout.NumColBlocks),
		max(1, p.info.WeightZeroPointLayout.RowBlockSize),
		max(1, p.info.WeightZeroPointLayout.ColBlockSize),
		max(1, p.info.WeightZeroPointLayout.NumColBlocks),
		p.wScaleIdx, p.wZPIdx, p.biasIdx,
		p.activation.Type, p.quantizedMatmul, true
}

// FP4SiblingMergeInfo reports whether this FusedQuantizedDense node is a packed 4-bit
// QuantFP4 projection eligible for zero-copy sibling gated or multi-output fusion.
func (p fusedQuantizedDenseParams) FP4SiblingMergeInfo() (
	packedDType dtypes.DType,
	wsRowBlk, wsColBlk, wsNumColBlks int,
	wScaleIdx, biasIdx int,
	act compute.ActivationType,
	ok bool,
) {
	if p.wScheme != compute.QuantFP4 || p.xHasQuant || p.outHasQuant ||
		p.colScaleIdx >= 0 || p.residualIdx >= 0 ||
		p.weightLayout != compute.DenseLayoutOutputsInput ||
		p.wScaleIdx < 0 || p.activation.Type == compute.ActivationSwiGLU {
		return dtypes.InvalidDType, 0, 0, 0, -1, -1, 0, false
	}
	return p.wPackedDType,
		max(1, p.info.WeightScaleLayout.RowBlockSize),
		max(1, p.info.WeightScaleLayout.ColBlockSize),
		max(1, p.info.WeightScaleLayout.NumColBlocks),
		p.wScaleIdx, p.biasIdx,
		p.activation.Type, true
}

type fusedQuantizedDenseVJPParams struct {
	info         shapeinference.QuantizedDenseInfo
	wScheme      compute.QuantizationScheme
	wGGMLType    compute.GGMLQuantType
	wPackedDType dtypes.DType
	weightLayout compute.DenseLayout
	activation   compute.ActivationConfig
	yIdx         int
	dOutIdx      int
	wScaleIdx    int
	wZPIdx       int
	biasIdx      int
}

func (f *Function) unwrapQuantization(
	opName, label string,
	q *compute.Quantization,
	inputs *[]*irNode,
) (*shapeinference.QuantizationShapes, int, int, error) {
	if q == nil {
		return nil, -1, -1, nil
	}
	qs := &shapeinference.QuantizationShapes{
		Scheme:         q.Scheme,
		Scale:          shapes.Invalid(),
		ZeroPoint:      shapes.Invalid(),
		BlockAxis:      q.BlockAxis,
		BlockSize:      q.BlockSize,
		GGMLType:       q.GGMLType,
		QuantizedDType: q.QuantizedDType,
		PackedDType:    q.PackedDType,
	}
	scaleIdx, zpIdx := -1, -1
	if q.Scale != nil {
		sn, err := f.unwrapNode(q.Scale, opName+"("+label+".Scale)")
		if err != nil {
			return nil, -1, -1, err
		}
		qs.Scale = sn.shape
		scaleIdx = len(*inputs)
		*inputs = append(*inputs, sn)
	}
	if q.ZeroPoint != nil {
		zn, err := f.unwrapNode(q.ZeroPoint, opName+"("+label+".ZeroPoint)")
		if err != nil {
			return nil, -1, -1, err
		}
		qs.ZeroPoint = zn.shape
		zpIdx = len(*inputs)
		*inputs = append(*inputs, zn)
	}
	return qs, scaleIdx, zpIdx, nil
}

// QuantizedGather performs quantized row gather (embedding lookup) with on-the-fly
// unpacking or dequantization across QuantNone, QuantLinear, QuantNF4, QuantFP4, and all 12 QuantGGML types.
func (f *Function) QuantizedGather(x, indices compute.Value, xQuantization *compute.Quantization) (compute.Value, error) {
	if err := f.checkWritable("QuantizedGather"); err != nil {
		return nil, err
	}
	xn, err := f.unwrapNode(x, "QuantizedGather(x)")
	if err != nil {
		return nil, err
	}
	idxNode, err := f.unwrapNode(indices, "QuantizedGather(indices)")
	if err != nil {
		return nil, err
	}

	inputs := []*irNode{xn, idxNode}
	qs, scaleIdx, zpIdx, err := f.unwrapQuantization("QuantizedGather", "xQuantization", xQuantization, &inputs)
	if err != nil {
		return nil, err
	}

	info, err := shapeinference.QuantizedGatherWithInfo(xn.shape, idxNode.shape, qs)
	if err != nil {
		return nil, err
	}

	p := quantGatherParams{
		info:     info,
		scheme:   compute.QuantNone,
		scaleIdx: scaleIdx,
		zpIdx:    zpIdx,
	}
	if xQuantization != nil {
		p.scheme = xQuantization.Scheme
		p.ggmlType = xQuantization.GGMLType
		p.packedDType = xQuantization.PackedDType
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeQuantizedGather,
		shape:  info.OutputShape,
		inputs: inputs,
		data:   p,
	}), nil
}

// FusedQuantizedDense performs fused quantized matrix multiplication + optional bias +
// optional activation + optional output re-quantization across QuantLinear, QuantNF4, QuantFP4, and QuantGGML.
func (f *Function) FusedQuantizedDense(x, weight, bias compute.Value, options compute.FusedQuantizedDenseConfig) (compute.Value, error) {
	if err := f.checkWritable("FusedQuantizedDense"); err != nil {
		return nil, err
	}
	xn, err := f.unwrapNode(x, "FusedQuantizedDense(x)")
	if err != nil {
		return nil, err
	}
	wn, err := f.unwrapNode(weight, "FusedQuantizedDense(weight)")
	if err != nil {
		return nil, err
	}

	inputs := []*irNode{xn, wn}
	biasShape := shapes.Invalid()
	biasIdx := -1
	biasIsI32 := false
	if bias != nil {
		bn, err := f.unwrapNode(bias, "FusedQuantizedDense(bias)")
		if err != nil {
			return nil, err
		}
		biasShape = bn.shape
		biasIdx = len(inputs)
		biasIsI32 = bn.shape.DType == dtypes.Int32
		inputs = append(inputs, bn)
	}

	wQS, wScaleIdx, wZPIdx, err := f.unwrapQuantization("FusedQuantizedDense", "WeightQuantization", options.WeightQuantization, &inputs)
	if err != nil {
		return nil, err
	}
	xQS, xScaleIdx, xZPIdx, err := f.unwrapQuantization("FusedQuantizedDense", "XQuantization", options.XQuantization, &inputs)
	if err != nil {
		return nil, err
	}
	outQS, outScaleIdx, outZPIdx, err := f.unwrapQuantization("FusedQuantizedDense", "OutputQuantization", options.OutputQuantization, &inputs)
	if err != nil {
		return nil, err
	}

	cfgShapes := shapeinference.QuantizedDenseConfigShapes{
		WeightQuantization: wQS,
		XQuantization:      xQS,
		OutputQuantization: outQS,
		QuantizedMatmul:    options.QuantizedMatmul,
		Activation:         options.Activation,
		WeightLayout:       options.WeightLayout,
	}
	info, err := shapeinference.FusedQuantizedDenseWithInfo(xn.shape, wn.shape, biasShape, cfgShapes)
	if err != nil {
		return nil, err
	}
	if err := validateSupportedActivation("FusedQuantizedDense", options.Activation); err != nil {
		return nil, err
	}

	p := fusedQuantizedDenseParams{
		info:            info,
		wScheme:         options.WeightQuantization.Scheme,
		wGGMLType:       options.WeightQuantization.GGMLType,
		wPackedDType:    options.WeightQuantization.PackedDType,
		xHasQuant:       options.XQuantization != nil,
		outHasQuant:     options.OutputQuantization != nil,
		quantizedMatmul: options.QuantizedMatmul,
		weightLayout:    options.WeightLayout,
		activation:      options.Activation,
		wScaleIdx:       wScaleIdx,
		wZPIdx:          wZPIdx,
		xScaleIdx:       xScaleIdx,
		xZPIdx:          xZPIdx,
		biasIdx:         biasIdx,
		biasIsI32:       biasIsI32,
		colScaleIdx:     -1,
		residualIdx:     -1,
		outScaleIdx:     outScaleIdx,
		outZPIdx:        outZPIdx,
	}
	if options.XQuantization != nil {
		p.xScheme = options.XQuantization.Scheme
		p.xGGMLType = options.XQuantization.GGMLType
	}

	return f.addNode(&irNode{
		opType: compute.OpTypeFusedQuantizedDense,
		shape:  info.OutputShape,
		inputs: inputs,
		data:   p,
	}), nil
}

// FusedQuantizedDenseVJP computes gradients (dx, dBias) for FusedQuantizedDense keeping quantized weights frozen.
func (f *Function) FusedQuantizedDenseVJP(
	x, weight, bias, y, dOutput compute.Value,
	options compute.FusedQuantizedDenseConfig,
) (dx, dBias compute.Value, err error) {
	if err := f.checkWritable("FusedQuantizedDenseVJP"); err != nil {
		return nil, nil, err
	}
	wn, err := f.unwrapNode(weight, "FusedQuantizedDenseVJP(weight)")
	if err != nil {
		return nil, nil, err
	}
	dOutNode, err := f.unwrapNode(dOutput, "FusedQuantizedDenseVJP(dOutput)")
	if err != nil {
		return nil, nil, err
	}

	inputs := []*irNode{wn, dOutNode}
	dOutIdx := 1

	xShape := shapes.Invalid()
	if x != nil {
		xn, err := f.unwrapNode(x, "FusedQuantizedDenseVJP(x)")
		if err != nil {
			return nil, nil, err
		}
		xShape = xn.shape
		inputs = append(inputs, xn)
	}
	yShape := shapes.Invalid()
	yIdx := -1
	if y != nil {
		yn, err := f.unwrapNode(y, "FusedQuantizedDenseVJP(y)")
		if err != nil {
			return nil, nil, err
		}
		yShape = yn.shape
		yIdx = len(inputs)
		inputs = append(inputs, yn)
	}
	biasShape := shapes.Invalid()
	biasIdx := -1
	if bias != nil {
		bn, err := f.unwrapNode(bias, "FusedQuantizedDenseVJP(bias)")
		if err != nil {
			return nil, nil, err
		}
		biasShape = bn.shape
		biasIdx = len(inputs)
		inputs = append(inputs, bn)
	}

	wQS, wScaleIdx, wZPIdx, err := f.unwrapQuantization("FusedQuantizedDenseVJP", "WeightQuantization", options.WeightQuantization, &inputs)
	if err != nil {
		return nil, nil, err
	}
	xQS, _, _, err := f.unwrapQuantization("FusedQuantizedDenseVJP", "XQuantization", options.XQuantization, &inputs)
	if err != nil {
		return nil, nil, err
	}
	outQS, _, _, err := f.unwrapQuantization("FusedQuantizedDenseVJP", "OutputQuantization", options.OutputQuantization, &inputs)
	if err != nil {
		return nil, nil, err
	}

	cfgShapes := shapeinference.QuantizedDenseConfigShapes{
		WeightQuantization: wQS,
		XQuantization:      xQS,
		OutputQuantization: outQS,
		QuantizedMatmul:    options.QuantizedMatmul,
		Activation:         options.Activation,
		WeightLayout:       options.WeightLayout,
	}
	dxShape, dBiasShape, err := shapeinference.FusedQuantizedDenseVJP(xShape, wn.shape, biasShape, yShape, dOutNode.shape, cfgShapes)
	if err != nil {
		return nil, nil, err
	}
	if err := validateSupportedActivation("FusedQuantizedDenseVJP", options.Activation); err != nil {
		return nil, nil, err
	}
	// Derive resolved weight layout metadata via forward shape inference on effective dxShape.
	info, err := shapeinference.FusedQuantizedDenseWithInfo(dxShape, wn.shape, biasShape, cfgShapes)
	if err != nil {
		return nil, nil, errors.Wrapf(err, "backend %q: FusedQuantizedDenseVJP layout resolution", BackendName)
	}

	outShapes := []shapes.Shape{dxShape}
	if bias != nil {
		outShapes = append(outShapes, dBiasShape)
	}
	projs := f.addMultiOutputNode(compute.OpTypeFusedQuantizedDenseVJP, outShapes, inputs, fusedQuantizedDenseVJPParams{
		info:         info,
		wScheme:      options.WeightQuantization.Scheme,
		wGGMLType:    options.WeightQuantization.GGMLType,
		wPackedDType: options.WeightQuantization.PackedDType,
		weightLayout: options.WeightLayout,
		activation:   options.Activation,
		yIdx:         yIdx,
		dOutIdx:      dOutIdx,
		wScaleIdx:    wScaleIdx,
		wZPIdx:       wZPIdx,
		biasIdx:      biasIdx,
	})
	dx = projs[0]
	if bias != nil {
		dBias = projs[1]
	}
	return dx, dBias, nil
}
