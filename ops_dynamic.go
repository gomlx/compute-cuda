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

type dynamicDimSizeParams struct {
	axis int
}

func (p dynamicDimSizeParams) GetAxis() int { return p.axis }

type dynamicReshapeParams struct {
	specs []compute.DynamicDimensionSpec
}

type dynamicBroadcastInDimParams struct {
	broadcastAxes []int
	specs         []compute.DynamicDimensionSpec
}

func (p dynamicBroadcastInDimParams) GetBroadcastAxes() []int { return p.broadcastAxes }

type dynamicIotaParams struct {
	iotaAxis int
	specs    []compute.DynamicDimensionSpec
}

type dynamicPadParams struct {
	axesConfig []compute.DynamicPadAxis
}

func (f *Function) DynamicShape(operand compute.Value) (compute.Value, error) {
	if err := f.checkWritable("DynamicShape"); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(operand, "DynamicShape")
	if err != nil {
		return nil, err
	}
	outShape := shapes.Make(dtypes.Int64, xNode.shape.Rank())
	return f.addNode(&irNode{
		opType: compute.OpTypeDynamicShape,
		shape:  outShape,
		inputs: []*irNode{xNode},
	}), nil
}

func (f *Function) DynamicDimensionSize(operand compute.Value, axis int) (compute.Value, error) {
	if err := f.checkWritable("DynamicDimensionSize"); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(operand, "DynamicDimensionSize")
	if err != nil {
		return nil, err
	}
	if axis < 0 || axis >= xNode.shape.Rank() {
		return nil, errors.Errorf("backend %q: DynamicDimensionSize axis %d out of range for rank %d", BackendName, axis, xNode.shape.Rank())
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeDynamicDimensionSize,
		shape:  shapes.Make(dtypes.Int64),
		inputs: []*irNode{xNode},
		data:   dynamicDimSizeParams{axis: axis},
	}), nil
}

func (f *Function) DynamicReshape(operand compute.Value, dimensions ...compute.DynamicDimensionSpec) (compute.Value, error) {
	if err := f.checkWritable("DynamicReshape"); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(operand, "DynamicReshape(operand)")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.DynamicReshape(xNode.shape, dimensions)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: DynamicReshape", BackendName)
	}
	resolvedSpecs := slices.Clone(dimensions)
	inputs := []*irNode{xNode}
	for i := range resolvedSpecs {
		spec := &resolvedSpecs[i]
		if spec.Value != nil {
			vn, err := f.unwrapNode(spec.Value, "DynamicReshape(dimValue)")
			if err != nil {
				return nil, err
			}
			inputs = append(inputs, vn)
		}
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeDynamicReshape,
		shape:  outShape,
		inputs: inputs,
		data:   dynamicReshapeParams{specs: resolvedSpecs},
	}), nil
}

func (f *Function) DynamicBroadcastInDim(operand compute.Value, broadcastAxes []int, dimensions ...compute.DynamicDimensionSpec) (compute.Value, error) {
	if err := f.checkWritable("DynamicBroadcastInDim"); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(operand, "DynamicBroadcastInDim(operand)")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.DynamicBroadcastInDim(xNode.shape, broadcastAxes, dimensions, f.knownDynamicAxisNames())
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: DynamicBroadcastInDim", BackendName)
	}
	resolvedSpecs := slices.Clone(dimensions)
	inputs := []*irNode{xNode}
	for i := range resolvedSpecs {
		spec := &resolvedSpecs[i]
		if spec.Name != "" && spec.Value == nil {
			mappedFromOperand := false
			for opAxis, outAxis := range broadcastAxes {
				if outAxis == i && xNode.shape.Dimensions[opAxis] == shapes.DynamicDim && xNode.shape.AxisName(opAxis) == spec.Name {
					mappedFromOperand = true
					break
				}
			}
			if !mappedFromOperand {
				dimNode, ok, err := f.dynamicAxisValue(spec.Name)
				if err != nil {
					return nil, err
				}
				if ok {
					spec.Value = dimNode
				}
			}
		}
		if spec.Value != nil {
			vn, err := f.unwrapNode(spec.Value, "DynamicBroadcastInDim(dimValue)")
			if err != nil {
				return nil, err
			}
			inputs = append(inputs, vn)
		}
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeDynamicBroadcastInDim,
		shape:  outShape,
		inputs: inputs,
		data: dynamicBroadcastInDimParams{
			broadcastAxes: slices.Clone(broadcastAxes),
			specs:         resolvedSpecs,
		},
	}), nil
}

func (f *Function) DynamicIota(dtype dtypes.DType, iotaAxis int, dimensions ...compute.DynamicDimensionSpec) (compute.Value, error) {
	if err := f.checkWritable("DynamicIota"); err != nil {
		return nil, err
	}
	if !f.builder.backend.capabilities.DTypes[dtype] {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: DynamicIota unsupported dtype %s", BackendName, dtype)
	}
	outShape, err := shapeinference.DynamicIota(dtype, iotaAxis, dimensions, f.knownDynamicAxisNames())
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: DynamicIota", BackendName)
	}
	resolvedSpecs := slices.Clone(dimensions)
	var inputs []*irNode
	for i := range resolvedSpecs {
		spec := &resolvedSpecs[i]
		if spec.Name != "" && spec.Value == nil {
			dimNode, ok, err := f.dynamicAxisValue(spec.Name)
			if err != nil {
				return nil, err
			}
			if ok {
				spec.Value = dimNode
			}
		}
		if spec.Value != nil {
			vn, err := f.unwrapNode(spec.Value, "DynamicIota(dimValue)")
			if err != nil {
				return nil, err
			}
			inputs = append(inputs, vn)
		}
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeDynamicIota,
		shape:  outShape,
		inputs: inputs,
		data: dynamicIotaParams{
			iotaAxis: iotaAxis,
			specs:    resolvedSpecs,
		},
	}), nil
}

func (f *Function) DynamicPad(x, fillValue compute.Value, axesConfig ...compute.DynamicPadAxis) (compute.Value, error) {
	if err := f.checkWritable("DynamicPad"); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(x, "DynamicPad(x)")
	if err != nil {
		return nil, err
	}
	fillNode, err := f.unwrapNode(fillValue, "DynamicPad(fillValue)")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.DynamicPad(xNode.shape, axesConfig...)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: DynamicPad", BackendName)
	}
	inputs := []*irNode{xNode, fillNode}
	for _, cfg := range axesConfig {
		if cfg.StartValue != nil {
			n, err := f.unwrapNode(cfg.StartValue, "DynamicPad(StartValue)")
			if err != nil {
				return nil, err
			}
			inputs = append(inputs, n)
		}
		if cfg.EndValue != nil {
			n, err := f.unwrapNode(cfg.EndValue, "DynamicPad(EndValue)")
			if err != nil {
				return nil, err
			}
			inputs = append(inputs, n)
		}
		if cfg.InteriorValue != nil {
			n, err := f.unwrapNode(cfg.InteriorValue, "DynamicPad(InteriorValue)")
			if err != nil {
				return nil, err
			}
			inputs = append(inputs, n)
		}
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeDynamicPad,
		shape:  outShape,
		inputs: inputs,
		data:   dynamicPadParams{axesConfig: slices.Clone(axesConfig)},
	}), nil
}

func (f *Function) NonZero(operand compute.Value, cfg compute.NonZeroConfig) (compute.Value, error) {
	if err := f.checkWritable("NonZero"); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(operand, "NonZero")
	if err != nil {
		return nil, err
	}
	known := f.knownDynamicAxisNames()
	if cfg.CountAxisName == "" {
		for {
			cfg.CountAxisName = shapes.UniqueAxisName("#nonzeros")
			if !known.Has(cfg.CountAxisName) {
				break
			}
		}
	} else if known.Has(cfg.CountAxisName) {
		return nil, errors.Errorf("backend %q: NonZero count axis name %q is already in use", BackendName, cfg.CountAxisName)
	}
	known.Insert(cfg.CountAxisName)

	outShape, err := shapeinference.NonZero(xNode.shape, cfg)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: NonZero", BackendName)
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeNonZero,
		shape:  outShape,
		inputs: []*irNode{xNode},
		data:   cfg,
	}), nil
}
