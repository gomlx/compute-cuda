// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

type fusedSoftmaxParams struct {
	axis int
}

// GetSoftmaxAxis implements passes.SoftmaxAxisInfo.
func (p fusedSoftmaxParams) GetSoftmaxAxis() int { return p.axis }

type fusedLayerNormVJPParams struct {
	axes         []int
	epsilon      float64
	hasGamma     bool
	hasBeta      bool
	isRMSNorm    bool
	gammaOffset  float64
	dGammaOutIdx int
	dBetaOutIdx  int
}

type fusedDenseVJPParams struct {
	options compute.DenseConfig
	hasBias bool
}

type fusedQKVParams struct {
	inFeatures int
	qDim       int
	kvDim      int
	hasBiasQ   bool
	hasBiasK   bool
	hasBiasV   bool
}

type fusedTopKParams struct {
	k        int
	axis     int
	smallest bool
}

type fusedRoPEParams struct {
	seqAxis     int
	dimStart    int
	interleaved bool
	inverse     bool
}

// RoPEParams returns the RoPE configuration (implements passes.RoPEParamsInfo).
func (p fusedRoPEParams) RoPEParams() (seqAxis, dimStart int, interleaved, inverse bool) {
	return p.seqAxis, p.dimStart, p.interleaved, p.inverse
}

func validateSupportedActivation(opName string, cfg compute.ActivationConfig) error {
	switch cfg.Type {
	case compute.ActivationNone,
		compute.ActivationRelu,
		compute.ActivationSigmoid,
		compute.ActivationHardSigmoid,
		compute.ActivationLeakyRelu,
		compute.ActivationSelu,
		compute.ActivationSilu,
		compute.ActivationHardSwish,
		compute.ActivationTanh,
		compute.ActivationGelu,
		compute.ActivationGeluApproximate,
		compute.ActivationSwiGLU,
		compute.ActivationSoftplus,
		compute.ActivationRelu2:
		return nil
	default:
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: %s unsupported activation %s", BackendName, opName, cfg.Type)
	}
}

// FusedActivation applies the configured activation function (including SwiGLU).
func (f *Function) FusedActivation(x compute.Value, cfg compute.ActivationConfig) (compute.Value, error) {
	if err := f.checkWritable("FusedActivation"); err != nil {
		return nil, err
	}
	xn, err := f.unwrapNode(x, "FusedActivation")
	if err != nil {
		return nil, err
	}
	if !isFusedFloatDType(xn.shape.DType) {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedActivation unsupported dtype %s", BackendName, xn.shape.DType)
	}
	outShape, err := shapeinference.FusedActivation(xn.shape, cfg)
	if err != nil {
		return nil, err
	}
	if err := validateSupportedActivation("FusedActivation", cfg); err != nil {
		return nil, err
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeFusedActivation,
		shape:  outShape,
		inputs: []*irNode{xn},
		data:   fusedActivationParams{Cfg: cfg},
	}), nil
}

// FusedActivationVJP computes the VJP of FusedActivation.
func (f *Function) FusedActivationVJP(y, x, dOutput compute.Value, cfg compute.ActivationConfig) (compute.Value, error) {
	if err := f.checkWritable("FusedActivationVJP"); err != nil {
		return nil, err
	}
	var yn, xn *irNode
	var err error
	yShape, xShape := shapes.Invalid(), shapes.Invalid()
	if y != nil {
		yn, err = f.unwrapNode(y, "FusedActivationVJP(y)")
		if err != nil {
			return nil, err
		}
		yShape = yn.shape
	}
	if x != nil {
		xn, err = f.unwrapNode(x, "FusedActivationVJP(x)")
		if err != nil {
			return nil, err
		}
		xShape = xn.shape
	}
	dOutNode, err := f.unwrapNode(dOutput, "FusedActivationVJP(dOutput)")
	if err != nil {
		return nil, err
	}
	if !isFusedFloatDType(dOutNode.shape.DType) {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedActivationVJP unsupported dtype %s", BackendName, dOutNode.shape.DType)
	}
	outShape, err := shapeinference.FusedActivationVJP(yShape, xShape, dOutNode.shape, cfg)
	if err != nil {
		return nil, err
	}
	if err := validateSupportedActivation("FusedActivationVJP", cfg); err != nil {
		return nil, err
	}
	inputs := make([]*irNode, 0, 3)
	if yn != nil {
		inputs = append(inputs, yn)
	}
	if xn != nil {
		inputs = append(inputs, xn)
	}
	inputs = append(inputs, dOutNode)
	return f.addNode(&irNode{
		opType: compute.OpTypeFusedActivationVJP,
		shape:  outShape,
		inputs: inputs,
		data: fusedActivationVJPParams{
			Cfg:  cfg,
			HasY: yn != nil,
			HasX: xn != nil,
		},
	}), nil
}

// FusedSoftmax computes softmax along the specified non-negative axis.
func (f *Function) FusedSoftmax(x compute.Value, axis int) (compute.Value, error) {
	if err := f.checkWritable("FusedSoftmax"); err != nil {
		return nil, err
	}
	xn, err := f.unwrapNode(x, "FusedSoftmax")
	if err != nil {
		return nil, err
	}
	if !isFusedFloatDType(xn.shape.DType) {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedSoftmax unsupported dtype %s", BackendName, xn.shape.DType)
	}
	if axis < 0 || axis >= xn.shape.Rank() {
		return nil, errors.Errorf("backend %q: FusedSoftmax: axis %d out of range for rank %d (must be non-negative)", BackendName, axis, xn.shape.Rank())
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeFusedSoftmax,
		shape:  xn.shape.Clone(),
		inputs: []*irNode{xn},
		data:   fusedSoftmaxParams{axis: axis},
	}), nil
}

func normalizeLayerNormAxes(opName string, xShape shapes.Shape, axes []int) ([]int, int, bool, error) {
	rank := xShape.Rank()
	if len(axes) == 0 {
		if rank == 0 {
			return nil, 0, false, errors.Errorf("backend %q: %s: cannot normalize scalar (rank 0)", BackendName, opName)
		}
		axes = []int{rank - 1}
	}
	normAxes := make([]int, len(axes))
	seen := make([]bool, rank)
	normSize := 1
	normDynamic := false
	for i, a := range axes {
		if a < 0 {
			a += rank
		}
		if a < 0 || a >= rank {
			return nil, 0, false, errors.Errorf("backend %q: %s: axis %d out of range for rank %d", BackendName, opName, axes[i], rank)
		}
		if seen[a] {
			return nil, 0, false, errors.Errorf("backend %q: %s: duplicate axis %d", BackendName, opName, a)
		}
		seen[a] = true
		normAxes[i] = a
		if xShape.Dimensions[a] == shapes.DynamicDim {
			normDynamic = true
		} else {
			normSize *= xShape.Dimensions[a]
		}
	}
	return normAxes, normSize, normDynamic, nil
}

func validateLayerNormNormDType(opName string, xDType, normDType dtypes.DType) error {
	if normDType == dtypes.InvalidDType {
		return nil
	}
	switch xDType {
	case dtypes.Float16, dtypes.BFloat16:
		if normDType != dtypes.Float32 {
			return errors.Wrapf(compute.ErrNotImplemented, "backend %q: %s NormalizationDType %s not supported for %s input", BackendName, opName, normDType, xDType)
		}
	default:
		if normDType != xDType {
			return errors.Wrapf(compute.ErrNotImplemented, "backend %q: %s NormalizationDType %s not supported for %s input", BackendName, opName, normDType, xDType)
		}
	}
	return nil
}

// FusedLayerNorm applies layer normalization or RMS normalization over specified axes with optional gamma and beta.
func (f *Function) FusedLayerNorm(x, gamma, beta compute.Value, config compute.FusedLayerNormConfig) (compute.Value, error) {
	if err := f.checkWritable("FusedLayerNorm"); err != nil {
		return nil, err
	}
	xn, err := f.unwrapNode(x, "FusedLayerNorm(x)")
	if err != nil {
		return nil, err
	}
	if !isFusedFloatDType(xn.shape.DType) {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLayerNorm unsupported dtype %s", BackendName, xn.shape.DType)
	}
	if err := validateLayerNormNormDType("FusedLayerNorm", xn.shape.DType, config.NormalizationDType); err != nil {
		return nil, err
	}
	normAxes, normSize, normDynamic, err := normalizeLayerNormAxes("FusedLayerNorm", xn.shape, config.Axes)
	if err != nil {
		return nil, err
	}

	layerNormParamDTypeOK := func(paramDT, xDT dtypes.DType) bool {
		if paramDT == xDT {
			return true
		}
		return paramDT == dtypes.Float32 && (xDT == dtypes.Float16 || xDT == dtypes.BFloat16)
	}

	inputs := []*irNode{xn}
	if gamma != nil {
		gn, err := f.unwrapNode(gamma, "FusedLayerNorm(gamma)")
		if err != nil {
			return nil, err
		}
		if !layerNormParamDTypeOK(gn.shape.DType, xn.shape.DType) {
			return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLayerNorm gamma dtype %s != x dtype %s", BackendName, gn.shape.DType, xn.shape.DType)
		}
		if !normDynamic && !gn.shape.IsDynamic() && gn.shape.Size() != normSize {
			return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLayerNorm gamma size %d != normSize %d", BackendName, gn.shape.Size(), normSize)
		}
		inputs = append(inputs, gn)
	}
	if beta != nil {
		bn, err := f.unwrapNode(beta, "FusedLayerNorm(beta)")
		if err != nil {
			return nil, err
		}
		if !layerNormParamDTypeOK(bn.shape.DType, xn.shape.DType) {
			return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLayerNorm beta dtype %s != x dtype %s", BackendName, bn.shape.DType, xn.shape.DType)
		}
		if !normDynamic && !bn.shape.IsDynamic() && bn.shape.Size() != normSize {
			return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLayerNorm beta size %d != normSize %d", BackendName, bn.shape.Size(), normSize)
		}
		inputs = append(inputs, bn)
	}

	return f.addNode(&irNode{
		opType: compute.OpTypeFusedLayerNorm,
		shape:  xn.shape.Clone(),
		inputs: inputs,
		data: fusedLayerNormParams{
			Axes:        normAxes,
			Epsilon:     config.Epsilon,
			HasGamma:    gamma != nil,
			HasBeta:     beta != nil,
			IsRMSNorm:   config.RMSNorm,
			GammaOffset: config.GammaOffset,
		},
	}), nil
}

// FusedLayerNormVJP computes gradients (dx, dGamma, dBeta) for FusedLayerNorm.
func (f *Function) FusedLayerNormVJP(x, dOutput, gamma, beta compute.Value, config compute.FusedLayerNormConfig) (dx, dGamma, dBeta compute.Value, err error) {
	if err := f.checkWritable("FusedLayerNormVJP"); err != nil {
		return nil, nil, nil, err
	}
	xn, err := f.unwrapNode(x, "FusedLayerNormVJP(x)")
	if err != nil {
		return nil, nil, nil, err
	}
	dyNode, err := f.unwrapNode(dOutput, "FusedLayerNormVJP(dOutput)")
	if err != nil {
		return nil, nil, nil, err
	}
	if !isFusedFloatDType(xn.shape.DType) {
		return nil, nil, nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLayerNormVJP unsupported dtype %s", BackendName, xn.shape.DType)
	}
	if err := validateLayerNormNormDType("FusedLayerNormVJP", xn.shape.DType, config.NormalizationDType); err != nil {
		return nil, nil, nil, err
	}
	if dyNode.shape.DType != xn.shape.DType || dyNode.shape.Rank() != xn.shape.Rank() {
		return nil, nil, nil, errors.Errorf("backend %q: FusedLayerNormVJP dOutput %s incompatible with x %s", BackendName, dyNode.shape, xn.shape)
	}
	normAxes, normSize, normDynamic, err := normalizeLayerNormAxes("FusedLayerNormVJP", xn.shape, config.Axes)
	if err != nil {
		return nil, nil, nil, err
	}

	inputs := []*irNode{xn, dyNode}
	outShapes := []shapes.Shape{xn.shape.Clone()}
	dGammaIdx := -1
	dBetaIdx := -1

	if gamma != nil {
		gn, err := f.unwrapNode(gamma, "FusedLayerNormVJP(gamma)")
		if err != nil {
			return nil, nil, nil, err
		}
		if gn.shape.DType != xn.shape.DType {
			return nil, nil, nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLayerNormVJP gamma dtype %s != x dtype %s", BackendName, gn.shape.DType, xn.shape.DType)
		}
		if !normDynamic && !gn.shape.IsDynamic() && gn.shape.Size() != normSize {
			return nil, nil, nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLayerNormVJP gamma size %d != normSize %d", BackendName, gn.shape.Size(), normSize)
		}
		inputs = append(inputs, gn)
		dGammaIdx = len(outShapes)
		outShapes = append(outShapes, gn.shape.Clone())
	}
	if beta != nil {
		bn, err := f.unwrapNode(beta, "FusedLayerNormVJP(beta)")
		if err != nil {
			return nil, nil, nil, err
		}
		if bn.shape.DType != xn.shape.DType {
			return nil, nil, nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLayerNormVJP beta dtype %s != x dtype %s", BackendName, bn.shape.DType, xn.shape.DType)
		}
		if !normDynamic && !bn.shape.IsDynamic() && bn.shape.Size() != normSize {
			return nil, nil, nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLayerNormVJP beta size %d != normSize %d", BackendName, bn.shape.Size(), normSize)
		}
		inputs = append(inputs, bn)
		dBetaIdx = len(outShapes)
		outShapes = append(outShapes, bn.shape.Clone())
	}

	projs := f.addMultiOutputNode(compute.OpTypeFusedLayerNormVJP, outShapes, inputs, fusedLayerNormVJPParams{
		axes:         normAxes,
		epsilon:      config.Epsilon,
		hasGamma:     gamma != nil,
		hasBeta:      beta != nil,
		isRMSNorm:    config.RMSNorm,
		gammaOffset:  config.GammaOffset,
		dGammaOutIdx: dGammaIdx,
		dBetaOutIdx:  dBetaIdx,
	})
	dx = projs[0]
	if dGammaIdx >= 0 {
		dGamma = projs[dGammaIdx]
	}
	if dBetaIdx >= 0 {
		dBeta = projs[dBetaIdx]
	}
	return dx, dGamma, dBeta, nil
}

// FusedDense performs fused matmul + optional bias + optional activation.
func (f *Function) FusedDense(x, weight, bias compute.Value, options compute.DenseConfig) (compute.Value, error) {
	if err := f.checkWritable("FusedDense"); err != nil {
		return nil, err
	}
	xn, err := f.unwrapNode(x, "FusedDense(x)")
	if err != nil {
		return nil, err
	}
	wn, err := f.unwrapNode(weight, "FusedDense(weight)")
	if err != nil {
		return nil, err
	}
	if !isFusedFloatDType(xn.shape.DType) {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedDense unsupported dtype %s", BackendName, xn.shape.DType)
	}
	biasShape := shapes.Invalid()
	inputs := []*irNode{xn, wn}
	if bias != nil {
		bn, err := f.unwrapNode(bias, "FusedDense(bias)")
		if err != nil {
			return nil, err
		}
		biasShape = bn.shape
		inputs = append(inputs, bn)
	}
	outShape, err := shapeinference.FusedDense(xn.shape, wn.shape, biasShape, options)
	if err != nil {
		return nil, err
	}
	if err := validateSupportedActivation("FusedDense", options.Activation); err != nil {
		return nil, err
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeFusedDense,
		shape:  outShape,
		inputs: inputs,
		data: fusedDenseParams{
			Options: options,
			HasBias: bias != nil,
		},
	}), nil
}

// FusedDenseVJP computes gradients (dx, dWeight, dBias) for FusedDense.
func (f *Function) FusedDenseVJP(x, weight, bias, y, dOutput compute.Value, options compute.DenseConfig) (dx, dWeight, dBias compute.Value, err error) {
	if err := f.checkWritable("FusedDenseVJP"); err != nil {
		return nil, nil, nil, err
	}
	xn, err := f.unwrapNode(x, "FusedDenseVJP(x)")
	if err != nil {
		return nil, nil, nil, err
	}
	wn, err := f.unwrapNode(weight, "FusedDenseVJP(weight)")
	if err != nil {
		return nil, nil, nil, err
	}
	yn, err := f.unwrapNode(y, "FusedDenseVJP(y)")
	if err != nil {
		return nil, nil, nil, err
	}
	dOutNode, err := f.unwrapNode(dOutput, "FusedDenseVJP(dOutput)")
	if err != nil {
		return nil, nil, nil, err
	}
	if !isFusedFloatDType(xn.shape.DType) {
		return nil, nil, nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedDenseVJP unsupported dtype %s", BackendName, xn.shape.DType)
	}

	biasShape := shapes.Invalid()
	inputs := []*irNode{xn, wn, yn, dOutNode}
	if bias != nil {
		bn, err := f.unwrapNode(bias, "FusedDenseVJP(bias)")
		if err != nil {
			return nil, nil, nil, err
		}
		biasShape = bn.shape
		inputs = append(inputs, bn)
	}

	dxShape, dWShape, dBShape, err := shapeinference.FusedDenseVJP(xn.shape, wn.shape, biasShape, yn.shape, dOutNode.shape, options)
	if err != nil {
		return nil, nil, nil, err
	}
	if err := validateSupportedActivation("FusedDenseVJP", options.Activation); err != nil {
		return nil, nil, nil, err
	}
	outShapes := []shapes.Shape{dxShape, dWShape}
	if bias != nil {
		outShapes = append(outShapes, dBShape)
	}
	projs := f.addMultiOutputNode(compute.OpTypeFusedDenseVJP, outShapes, inputs, fusedDenseVJPParams{
		options: options,
		hasBias: bias != nil,
	})
	dx = projs[0]
	dWeight = projs[1]
	if bias != nil {
		dBias = projs[2]
	}
	return dx, dWeight, dBias, nil
}

func isSDPABatchOrHeadCompatible(dim int, name string, targetDim int, targetName string) bool {
	if dim == 1 {
		return true
	}
	if dim > 0 && targetDim > 0 {
		return dim == targetDim
	}
	if dim < 0 && targetDim < 0 {
		if name != "" && targetName != "" {
			return shapes.AxisNamesCompatible(name, targetName)
		}
		return true
	}
	return false
}

func isSDPASeqDimCompatible(dim int, name string, targetDim int, targetName string) bool {
	if dim == 1 {
		return true
	}
	if dim > 0 && targetDim > 0 {
		return dim == targetDim
	}
	if dim < 0 && targetDim < 0 {
		if name != "" && targetName != "" {
			return shapes.AxisNamesCompatible(name, targetName)
		}
		return true
	}
	return false
}

func validateSDPAExtraTensor(
	opName, label string,
	s shapes.Shape,
	axesLayout compute.AttentionAxesLayout,
	batchDim int, batchName string,
	numHeadsDim int, numHeadsName string,
	seqDim int, seqName string,
	kvDim int, kvName string,
) error {
	rank := s.Rank()
	if rank < 2 || rank > 4 {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: %s: %s rank %d not supported (expected 2, 3, or 4)", BackendName, opName, label, rank)
	}
	var mBatchDim, mHeadsDim, mSeqDim, mKVDim int
	var mBatchName, mHeadsName, mSeqName, mKVName string
	switch rank {
	case 4:
		if axesLayout == compute.AttentionAxesLayoutBSHD {
			mBatchDim, mBatchName = s.Dimensions[0], s.AxisName(0)
			mSeqDim, mSeqName = s.Dimensions[1], s.AxisName(1)
			mHeadsDim, mHeadsName = s.Dimensions[2], s.AxisName(2)
			mKVDim, mKVName = s.Dimensions[3], s.AxisName(3)
		} else {
			mBatchDim, mBatchName = s.Dimensions[0], s.AxisName(0)
			mHeadsDim, mHeadsName = s.Dimensions[1], s.AxisName(1)
			mSeqDim, mSeqName = s.Dimensions[2], s.AxisName(2)
			mKVDim, mKVName = s.Dimensions[3], s.AxisName(3)
		}
	case 3:
		mBatchDim, mBatchName = s.Dimensions[0], s.AxisName(0)
		mHeadsDim = 1
		mSeqDim, mSeqName = s.Dimensions[1], s.AxisName(1)
		mKVDim, mKVName = s.Dimensions[2], s.AxisName(2)
	case 2:
		mBatchDim, mHeadsDim = 1, 1
		mSeqDim, mSeqName = s.Dimensions[0], s.AxisName(0)
		mKVDim, mKVName = s.Dimensions[1], s.AxisName(1)
		if mSeqName != "" && mSeqName == batchName {
			return errors.Wrapf(compute.ErrNotImplemented, "backend %q: %s: 2D %s has batch axis %q instead of query sequence axis", BackendName, opName, label, mSeqName)
		}
	}
	if !isSDPABatchOrHeadCompatible(mBatchDim, mBatchName, batchDim, batchName) ||
		!isSDPABatchOrHeadCompatible(mHeadsDim, mHeadsName, numHeadsDim, numHeadsName) ||
		!isSDPABatchOrHeadCompatible(mSeqDim, mSeqName, seqDim, seqName) ||
		!isSDPASeqDimCompatible(mKVDim, mKVName, kvDim, kvName) {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: %s: %s shape %s incompatible with attention scores", BackendName, opName, label, s)
	}
	return nil
}

// FusedScaledDotProductAttention computes FlashAttention-style multi-head scaled dot-product attention.
func (f *Function) FusedScaledDotProductAttention(
	query, key, value compute.Value,
	axesLayout compute.AttentionAxesLayout,
	options *compute.ScaledDotProductAttentionConfig,
) (output compute.Value, statesForVJP []compute.Value, err error) {
	if err := f.checkWritable("FusedScaledDotProductAttention"); err != nil {
		return nil, nil, err
	}
	qn, err := f.unwrapNode(query, "FusedScaledDotProductAttention(query)")
	if err != nil {
		return nil, nil, err
	}
	kn, err := f.unwrapNode(key, "FusedScaledDotProductAttention(key)")
	if err != nil {
		return nil, nil, err
	}
	vn, err := f.unwrapNode(value, "FusedScaledDotProductAttention(value)")
	if err != nil {
		return nil, nil, err
	}
	if qn.shape.Rank() != 4 || kn.shape.Rank() != 4 || vn.shape.Rank() != 4 {
		return nil, nil, errors.Errorf("backend %q: FusedScaledDotProductAttention: Q/K/V must be rank 4, got %s, %s, %s",
			BackendName, qn.shape, kn.shape, vn.shape)
	}
	if !isFusedFloatDType(qn.shape.DType) {
		return nil, nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedScaledDotProductAttention unsupported dtype %s", BackendName, qn.shape.DType)
	}
	if kn.shape.DType != qn.shape.DType || vn.shape.DType != qn.shape.DType {
		return nil, nil, errors.Errorf("backend %q: FusedScaledDotProductAttention: Q/K/V dtypes must match, got %s, %s, %s",
			BackendName, qn.shape.DType, kn.shape.DType, vn.shape.DType)
	}
	headDim := qn.shape.Dimensions[3]
	if headDim > 1024 {
		return nil, nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedScaledDotProductAttention headDim %d exceeds max 1024", BackendName, headDim)
	}

	numHeads := qn.shape.Dimensions[axesLayout.HeadsAxis()]
	numKVHeads := kn.shape.Dimensions[axesLayout.HeadsAxis()]
	if numHeads <= 0 || numKVHeads <= 0 || numHeads%numKVHeads != 0 {
		return nil, nil, errors.Errorf("backend %q: FusedScaledDotProductAttention: numHeads (%d) must be positive and divisible by numKVHeads (%d)",
			BackendName, numHeads, numKVHeads)
	}

	var batchDim, seqDim, kvDim int
	var batchName, numHeadsName, seqName, kvName string
	batchDim, batchName = qn.shape.Dimensions[0], qn.shape.AxisName(0)
	if axesLayout == compute.AttentionAxesLayoutBSHD {
		seqDim, seqName = qn.shape.Dimensions[1], qn.shape.AxisName(1)
		numHeadsName = qn.shape.AxisName(2)
		kvDim, kvName = kn.shape.Dimensions[1], kn.shape.AxisName(1)
	} else {
		numHeadsName = qn.shape.AxisName(1)
		seqDim, seqName = qn.shape.Dimensions[2], qn.shape.AxisName(2)
		kvDim, kvName = kn.shape.Dimensions[2], kn.shape.AxisName(2)
	}

	inputs := []*irNode{qn, kn, vn}
	var scale float64
	var causal, hasMask, hasSeqLens, hasBias bool
	if options != nil {
		scale = options.Scale
		causal = options.Causal
		if (options.QuerySeqLen != nil) != (options.KeyValueSeqLen != nil) {
			return nil, nil, errors.Errorf("backend %q: FusedScaledDotProductAttention: QuerySeqLen and KeyValueSeqLen must both be set or both nil", BackendName)
		}
		if options.Mask != nil {
			mn, err := f.unwrapNode(options.Mask, "FusedScaledDotProductAttention(mask)")
			if err != nil {
				return nil, nil, err
			}
			if mn.shape.DType != dtypes.Bool && mn.shape.DType != qn.shape.DType {
				return nil, nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedScaledDotProductAttention mask dtype %s not supported (expected Bool or %s)",
					BackendName, mn.shape.DType, qn.shape.DType)
			}
			if err := validateSDPAExtraTensor("FusedScaledDotProductAttention", "mask", mn.shape, axesLayout,
				batchDim, batchName, numHeads, numHeadsName, seqDim, seqName, kvDim, kvName); err != nil {
				return nil, nil, err
			}
			inputs = append(inputs, mn)
			hasMask = true
		}
		if options.QuerySeqLen != nil {
			qln, err := f.unwrapNode(options.QuerySeqLen, "FusedScaledDotProductAttention(QuerySeqLen)")
			if err != nil {
				return nil, nil, err
			}
			kvln, err := f.unwrapNode(options.KeyValueSeqLen, "FusedScaledDotProductAttention(KeyValueSeqLen)")
			if err != nil {
				return nil, nil, err
			}
			if qln.shape.DType != dtypes.Int32 || kvln.shape.DType != dtypes.Int32 || qln.shape.Rank() != 1 || kvln.shape.Rank() != 1 {
				return nil, nil, errors.Errorf("backend %q: FusedScaledDotProductAttention: QuerySeqLen/KeyValueSeqLen must be 1D Int32, got %s and %s",
					BackendName, qln.shape, kvln.shape)
			}
			inputs = append(inputs, qln, kvln)
			hasSeqLens = true
		}
		if options.Bias != nil {
			bn, err := f.unwrapNode(options.Bias, "FusedScaledDotProductAttention(bias)")
			if err != nil {
				return nil, nil, err
			}
			if bn.shape.DType != qn.shape.DType {
				return nil, nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedScaledDotProductAttention bias dtype %s != query dtype %s",
					BackendName, bn.shape.DType, qn.shape.DType)
			}
			if err := validateSDPAExtraTensor("FusedScaledDotProductAttention", "bias", bn.shape, axesLayout,
				batchDim, batchName, numHeads, numHeadsName, seqDim, seqName, kvDim, kvName); err != nil {
				return nil, nil, err
			}
			inputs = append(inputs, bn)
			hasBias = true
		}
	}
	if scale == 0 && headDim > 0 {
		scale = 1.0 / math.Sqrt(float64(headDim))
	}

	out := f.addNode(&irNode{
		opType: compute.OpTypeFusedScaledDotProductAttention,
		shape:  qn.shape.Clone(),
		inputs: inputs,
		data: fusedSDPAParams{
			NumHeads:   numHeads,
			NumKVHeads: numKVHeads,
			AxesLayout: axesLayout,
			Scale:      scale,
			Causal:     causal,
			HasMask:    hasMask,
			HasSeqLens: hasSeqLens,
			HasBias:    hasBias,
		},
	})
	return out, nil, nil
}

// FusedAttentionQKVProjection performs fused Q/K/V linear projection + split + optional biases.
func (f *Function) FusedAttentionQKVProjection(
	x, wQKV, biasQ, biasK, biasV compute.Value,
	queryDim, keyValueDim int,
) (query, key, value compute.Value, err error) {
	if err := f.checkWritable("FusedAttentionQKVProjection"); err != nil {
		return nil, nil, nil, err
	}
	if queryDim <= 0 || keyValueDim <= 0 {
		return nil, nil, nil, errors.Errorf("backend %q: FusedAttentionQKVProjection: queryDim (%d) and keyValueDim (%d) must be > 0",
			BackendName, queryDim, keyValueDim)
	}
	xn, err := f.unwrapNode(x, "FusedAttentionQKVProjection(x)")
	if err != nil {
		return nil, nil, nil, err
	}
	wn, err := f.unwrapNode(wQKV, "FusedAttentionQKVProjection(wQKV)")
	if err != nil {
		return nil, nil, nil, err
	}
	if !isFusedFloatDType(xn.shape.DType) {
		return nil, nil, nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedAttentionQKVProjection unsupported dtype %s", BackendName, xn.shape.DType)
	}
	if xn.shape.Rank() < 1 {
		return nil, nil, nil, errors.Errorf("backend %q: FusedAttentionQKVProjection: x must have rank >= 1, got %d", BackendName, xn.shape.Rank())
	}
	if wn.shape.Rank() != 2 {
		return nil, nil, nil, errors.Errorf("backend %q: FusedAttentionQKVProjection: wQKV must have rank 2, got %s", BackendName, wn.shape)
	}
	if xn.shape.DType != wn.shape.DType {
		return nil, nil, nil, errors.Errorf("backend %q: FusedAttentionQKVProjection: x (%s) and wQKV (%s) dtypes must match", BackendName, xn.shape.DType, wn.shape.DType)
	}
	inFeatures := xn.shape.Dimensions[xn.shape.Rank()-1]
	if inFeatures == shapes.DynamicDim {
		return nil, nil, nil, errors.Errorf("backend %q: FusedAttentionQKVProjection: x last dimension (inFeatures) cannot be dynamic", BackendName)
	}
	totalOut := queryDim + 2*keyValueDim
	if wn.shape.Dimensions[0] != inFeatures || wn.shape.Dimensions[1] != totalOut {
		return nil, nil, nil, errors.Errorf("backend %q: FusedAttentionQKVProjection: wQKV shape %s does not match [%d, %d]",
			BackendName, wn.shape, inFeatures, totalOut)
	}

	inputs := []*irNode{xn, wn}
	checkBias := func(b compute.Value, name string, dim int) error {
		if b == nil {
			return nil
		}
		bn, err := f.unwrapNode(b, "FusedAttentionQKVProjection("+name+")")
		if err != nil {
			return err
		}
		if bn.shape.DType != xn.shape.DType || bn.shape.Rank() != 1 || bn.shape.Dimensions[0] != dim {
			return errors.Errorf("backend %q: FusedAttentionQKVProjection: %s shape %s must be [%d] %s",
				BackendName, name, bn.shape, dim, xn.shape.DType)
		}
		inputs = append(inputs, bn)
		return nil
	}
	if err := checkBias(biasQ, "biasQ", queryDim); err != nil {
		return nil, nil, nil, err
	}
	if err := checkBias(biasK, "biasK", keyValueDim); err != nil {
		return nil, nil, nil, err
	}
	if err := checkBias(biasV, "biasV", keyValueDim); err != nil {
		return nil, nil, nil, err
	}

	batchDims := xn.shape.Dimensions[:xn.shape.Rank()-1]
	qDims := append(slices.Clone(batchDims), queryDim)
	kvDims := append(slices.Clone(batchDims), keyValueDim)
	var qShape, kShape, vShape shapes.Shape
	if xn.shape.IsDynamic() || len(xn.shape.AxisNames) > 0 {
		var qAxes, kvAxes []string
		if len(xn.shape.AxisNames) > 0 {
			batchAxes := xn.shape.AxisNames[:xn.shape.Rank()-1]
			qAxes = append(slices.Clone(batchAxes), "")
			kvAxes = append(slices.Clone(batchAxes), "")
		} else {
			qAxes = make([]string, len(qDims))
			kvAxes = make([]string, len(kvDims))
		}
		qShape = shapes.MakeDynamic(xn.shape.DType, qDims, qAxes)
		kShape = shapes.MakeDynamic(xn.shape.DType, kvDims, kvAxes)
		vShape = shapes.MakeDynamic(xn.shape.DType, kvDims, kvAxes)
	} else {
		qShape = shapes.Make(xn.shape.DType, qDims...)
		kShape = shapes.Make(xn.shape.DType, kvDims...)
		vShape = shapes.Make(xn.shape.DType, kvDims...)
	}

	projs := f.addMultiOutputNode(compute.OpTypeFusedAttentionQKVProjection, []shapes.Shape{qShape, kShape, vShape}, inputs, fusedQKVParams{
		inFeatures: inFeatures,
		qDim:       queryDim,
		kvDim:      keyValueDim,
		hasBiasQ:   biasQ != nil,
		hasBiasK:   biasK != nil,
		hasBiasV:   biasV != nil,
	})
	return projs[0], projs[1], projs[2], nil
}

// FusedTopK selects the k largest (or smallest) elements and their Int32 indices along cfg.Axis.
func (f *Function) FusedTopK(operand compute.Value, k int, cfg compute.FusedTopKConfig) (values, indices compute.Value, err error) {
	if err := f.checkWritable("FusedTopK"); err != nil {
		return nil, nil, err
	}
	opNode, err := f.unwrapNode(operand, "FusedTopK")
	if err != nil {
		return nil, nil, err
	}
	valShape, idxShape, err := shapeinference.FusedTopK(opNode.shape, k, cfg)
	if err != nil {
		return nil, nil, err
	}
	axis := cfg.Axis
	if axis < 0 {
		axis += opNode.shape.Rank()
	}
	projs := f.addMultiOutputNode(compute.OpTypeFusedTopK, []shapes.Shape{valShape, idxShape}, []*irNode{opNode}, fusedTopKParams{
		k:        k,
		axis:     axis,
		smallest: cfg.Smallest,
	})
	return projs[0], projs[1], nil
}

// FusedRoPE applies Rotary Position Embeddings to x using pre-computed cos and sin tables.
func (f *Function) FusedRoPE(x, cos, sin compute.Value, config compute.FusedRoPEConfig) (compute.Value, error) {
	if err := f.checkWritable("FusedRoPE"); err != nil {
		return nil, err
	}
	xn, err := f.unwrapNode(x, "FusedRoPE(x)")
	if err != nil {
		return nil, err
	}
	cosn, err := f.unwrapNode(cos, "FusedRoPE(cos)")
	if err != nil {
		return nil, err
	}
	sinn, err := f.unwrapNode(sin, "FusedRoPE(sin)")
	if err != nil {
		return nil, err
	}
	if !isFusedFloatDType(xn.shape.DType) {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedRoPE unsupported dtype %s", BackendName, xn.shape.DType)
	}
	outShape, err := shapeinference.FusedRoPE(xn.shape, cosn.shape, sinn.shape, config)
	if err != nil {
		return nil, err
	}
	if xn.shape.Rank()-1 > ptx.MaxBroadcastRank {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedRoPE outer rank %d exceeds max %d", BackendName, xn.shape.Rank()-1, ptx.MaxBroadcastRank)
	}
	seqAxis := config.SeqAxis
	if seqAxis < 0 {
		seqAxis += xn.shape.Rank()
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeFusedRoPE,
		shape:  outShape,
		inputs: []*irNode{xn, cosn, sinn},
		data: fusedRoPEParams{
			seqAxis:     seqAxis,
			dimStart:    config.DimStart,
			interleaved: config.Interleaved,
			inverse:     config.Inverse,
		},
	}), nil
}

type fusedLinearAttentionParams struct {
	axesLayout       compute.AttentionAxesLayout
	logDecayIdx      int
	betaIdx          int
	initStateIdx     int
	channelDecay     bool
	useQKL2Norm      bool
	queryScale       float64
	tiledKVHeads     bool
	returnFinalState bool
	quantizedMatmuls bool
}

// FusedLinearAttention computes multi-head causal linear attention / gated delta-rule recurrences
// (Simple, Mamba-2/SSD, GLA, DeltaNet, Gated DeltaNet, KDA) in a single fused CUDA kernel.
func (f *Function) FusedLinearAttention(
	query, key, value compute.Value,
	axesLayout compute.AttentionAxesLayout,
	options *compute.FusedLinearAttentionConfig,
) (output, finalState compute.Value, err error) {
	if err := f.checkWritable("FusedLinearAttention"); err != nil {
		return nil, nil, err
	}
	qn, err := f.unwrapNode(query, "FusedLinearAttention(query)")
	if err != nil {
		return nil, nil, err
	}
	kn, err := f.unwrapNode(key, "FusedLinearAttention(key)")
	if err != nil {
		return nil, nil, err
	}
	vn, err := f.unwrapNode(value, "FusedLinearAttention(value)")
	if err != nil {
		return nil, nil, err
	}
	if !isFusedFloatDType(qn.shape.DType) {
		return nil, nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLinearAttention unsupported dtype %s", BackendName, qn.shape.DType)
	}

	var cfg compute.FusedLinearAttentionConfig
	if options != nil {
		cfg = *options
	}

	inputs := []*irNode{qn, kn, vn}
	params := fusedLinearAttentionParams{
		axesLayout:       axesLayout,
		logDecayIdx:      -1,
		betaIdx:          -1,
		initStateIdx:     -1,
		useQKL2Norm:      cfg.UseQKL2Norm,
		queryScale:       cfg.QueryScale,
		tiledKVHeads:     cfg.TiledKVHeads,
		returnFinalState: cfg.ReturnFinalState,
		quantizedMatmuls: cfg.QuantizedMatmuls,
	}

	var logDecayShape, betaShape, initStateShape shapes.Shape
	if cfg.LogDecay != nil {
		gn, err := f.unwrapNode(cfg.LogDecay, "FusedLinearAttention(logDecay)")
		if err != nil {
			return nil, nil, err
		}
		if !isFusedFloatDType(gn.shape.DType) {
			return nil, nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLinearAttention unsupported LogDecay dtype %s", BackendName, gn.shape.DType)
		}
		params.logDecayIdx = len(inputs)
		params.channelDecay = gn.shape.Rank() == 4
		inputs = append(inputs, gn)
		logDecayShape = gn.shape
	}
	if cfg.Beta != nil {
		bn, err := f.unwrapNode(cfg.Beta, "FusedLinearAttention(beta)")
		if err != nil {
			return nil, nil, err
		}
		if !isFusedFloatDType(bn.shape.DType) {
			return nil, nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLinearAttention unsupported Beta dtype %s", BackendName, bn.shape.DType)
		}
		params.betaIdx = len(inputs)
		inputs = append(inputs, bn)
		betaShape = bn.shape
	}
	if cfg.InitialState != nil {
		sn, err := f.unwrapNode(cfg.InitialState, "FusedLinearAttention(initialState)")
		if err != nil {
			return nil, nil, err
		}
		if !isFusedFloatDType(sn.shape.DType) {
			return nil, nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLinearAttention unsupported InitialState dtype %s", BackendName, sn.shape.DType)
		}
		params.initStateIdx = len(inputs)
		inputs = append(inputs, sn)
		initStateShape = sn.shape
	}

	outShape, finalStateShape, err := shapeinference.FusedLinearAttention(
		qn.shape, kn.shape, vn.shape, axesLayout, logDecayShape, betaShape, initStateShape, cfg.ReturnFinalState,
	)
	if err != nil {
		return nil, nil, err
	}

	if cfg.ReturnFinalState {
		projs := f.addMultiOutputNode(compute.OpTypeFusedLinearAttention, []shapes.Shape{outShape, finalStateShape}, inputs, params)
		return projs[0], projs[1], nil
	}
	outNode := f.addNode(&irNode{
		opType: compute.OpTypeFusedLinearAttention,
		shape:  outShape,
		inputs: inputs,
		data:   params,
	})
	return outNode, nil, nil
}
