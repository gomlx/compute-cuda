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

type reduceParams struct {
	axes []int
}

type argMinMaxParams struct {
	axis  int
	isMin bool
}

type scanParams struct {
	axis      int
	exclusive bool
	reverse   bool
}

type rngParams struct {
	algorithm        compute.RNGAlgorithm
	axisInputIndices []int
}

func (f *Function) addReduceOp(op compute.OpType, x compute.Value, axes ...int) (compute.Value, error) {
	if err := f.checkWritable(op.String()); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(x, op.String())
	if err != nil {
		return nil, err
	}

	dt := xNode.shape.DType
	switch op {
	case compute.OpTypeReduceSum, compute.OpTypeReduceProduct:
		if !dt.IsFloat() && !dt.IsInt() && !dt.IsComplex() {
			return nil, errors.Errorf("backend %q: %s does not support dtype %s", BackendName, op, dt)
		}
	case compute.OpTypeReduceMax, compute.OpTypeReduceMin:
		if !dt.IsFloat() && !dt.IsInt() && dt != dtypes.Bool {
			return nil, errors.Errorf("backend %q: %s does not support dtype %s", BackendName, op, dt)
		}
	case compute.OpTypeReduceBitwiseAnd, compute.OpTypeReduceBitwiseOr, compute.OpTypeReduceBitwiseXor:
		if !dt.IsInt() && dt != dtypes.Bool {
			return nil, errors.Errorf("backend %q: %s requires integer or bool dtype, got %s", BackendName, op, dt)
		}
	case compute.OpTypeReduceLogicalAnd, compute.OpTypeReduceLogicalOr, compute.OpTypeReduceLogicalXor:
		if dt != dtypes.Bool {
			return nil, errors.Errorf("backend %q: %s requires Bool dtype, got %s", BackendName, op, dt)
		}
	}

	// Empty axes reduces all dimensions to a scalar (compute.StandardOps contract).
	normAxes := slices.Clone(axes)
	if len(normAxes) == 0 {
		normAxes = make([]int, xNode.shape.Rank())
		for i := range normAxes {
			normAxes[i] = i
		}
	} else {
		// Reject duplicate axes.
		seen := make(map[int]bool, len(normAxes))
		for _, a := range normAxes {
			if a < 0 || a >= xNode.shape.Rank() {
				return nil, errors.Errorf("backend %q: %s axis %d out of range for %s", BackendName, op, a, xNode.shape)
			}
			if seen[a] {
				return nil, errors.Errorf("backend %q: %s duplicate axis %d", BackendName, op, a)
			}
			seen[a] = true
		}
	}

	var outShape shapes.Shape
	if xNode.shape.IsScalar() {
		outShape = xNode.shape.Clone()
	} else {
		outShape, err = shapeinference.Reduce(xNode.shape, normAxes)
		if err != nil {
			return nil, errors.Wrapf(err, "backend %q: %s(%s, axes=%v)", BackendName, op, xNode.shape, normAxes)
		}
	}

	return f.addNode(&irNode{
		opType: op,
		shape:  outShape,
		inputs: []*irNode{xNode},
		data:   reduceParams{axes: normAxes},
	}), nil
}

func (f *Function) ReduceSum(x compute.Value, axes ...int) (compute.Value, error) {
	return f.addReduceOp(compute.OpTypeReduceSum, x, axes...)
}

func (f *Function) ReduceProduct(x compute.Value, axes ...int) (compute.Value, error) {
	return f.addReduceOp(compute.OpTypeReduceProduct, x, axes...)
}

func (f *Function) ReduceMax(x compute.Value, axes ...int) (compute.Value, error) {
	return f.addReduceOp(compute.OpTypeReduceMax, x, axes...)
}

func (f *Function) ReduceMin(x compute.Value, axes ...int) (compute.Value, error) {
	return f.addReduceOp(compute.OpTypeReduceMin, x, axes...)
}

func (f *Function) ReduceBitwiseAnd(x compute.Value, axes ...int) (compute.Value, error) {
	return f.addReduceOp(compute.OpTypeReduceBitwiseAnd, x, axes...)
}

func (f *Function) ReduceBitwiseOr(x compute.Value, axes ...int) (compute.Value, error) {
	return f.addReduceOp(compute.OpTypeReduceBitwiseOr, x, axes...)
}

func (f *Function) ReduceBitwiseXor(x compute.Value, axes ...int) (compute.Value, error) {
	return f.addReduceOp(compute.OpTypeReduceBitwiseXor, x, axes...)
}

func (f *Function) ReduceLogicalAnd(x compute.Value, axes ...int) (compute.Value, error) {
	return f.addReduceOp(compute.OpTypeReduceLogicalAnd, x, axes...)
}

func (f *Function) ReduceLogicalOr(x compute.Value, axes ...int) (compute.Value, error) {
	return f.addReduceOp(compute.OpTypeReduceLogicalOr, x, axes...)
}

func (f *Function) ReduceLogicalXor(x compute.Value, axes ...int) (compute.Value, error) {
	return f.addReduceOp(compute.OpTypeReduceLogicalXor, x, axes...)
}

func (f *Function) ArgMinMax(x compute.Value, axis int, outputDType dtypes.DType, isMin bool) (compute.Value, error) {
	if err := f.checkWritable("ArgMinMax"); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(x, "ArgMinMax")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.ArgMinMax(xNode.shape, axis, outputDType)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: ArgMinMax(%s, axis=%d)", BackendName, xNode.shape, axis)
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeArgMinMax,
		shape:  outShape,
		inputs: []*irNode{xNode},
		data:   argMinMaxParams{axis: axis, isMin: isMin},
	}), nil
}

func (f *Function) CumSum(operand compute.Value, axis int, options compute.CumSumOptions) (compute.Value, error) {
	if err := f.checkWritable("CumSum"); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(operand, "CumSum")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.CumSum(xNode.shape, axis)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: CumSum(%s, axis=%d)", BackendName, xNode.shape, axis)
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeCumSum,
		shape:  outShape,
		inputs: []*irNode{xNode},
		data:   scanParams{axis: axis, exclusive: options.Exclusive, reverse: options.Reverse},
	}), nil
}

func (f *Function) CumMax(operand compute.Value, axis int, options compute.CumSumOptions) (compute.Value, error) {
	if err := f.checkWritable("CumMax"); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(operand, "CumMax")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.CumMax(xNode.shape, axis)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: CumMax(%s, axis=%d)", BackendName, xNode.shape, axis)
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeCumMax,
		shape:  outShape,
		inputs: []*irNode{xNode},
		data:   scanParams{axis: axis, exclusive: options.Exclusive, reverse: options.Reverse},
	}), nil
}

func (f *Function) RNGBitGenerator(state compute.Value, shape shapes.Shape, algorithm compute.RNGAlgorithm) (compute.Value, compute.Value, error) {
	if err := f.checkWritable("RNGBitGenerator"); err != nil {
		return nil, nil, err
	}
	stateNode, err := f.unwrapNode(state, "RNGBitGenerator(state)")
	if err != nil {
		return nil, nil, err
	}
	caps := f.builder.backend.capabilities
	expectedStateShape, err := caps.RNGStateShape(algorithm)
	if err != nil {
		return nil, nil, errors.Wrapf(err, "backend %q: RNGBitGenerator(%s)", BackendName, algorithm)
	}
	newStateShape, valuesShape, err := shapeinference.RNGBitGenerator(expectedStateShape, stateNode.shape, shape)
	if err != nil {
		return nil, nil, errors.Wrapf(err, "backend %q: RNGBitGenerator", BackendName)
	}

	inputs := []*irNode{stateNode}
	var axisInputIndices []int
	if shape.IsDynamic() {
		axisInputIndices = make([]int, shape.Rank())
		known := f.knownDynamicAxisNames()
		for i, dim := range shape.Dimensions {
			axisInputIndices[i] = -1
			if dim != shapes.DynamicDim {
				continue
			}
			axisName := shape.AxisName(i)
			if axisName == "" {
				return nil, nil, errors.Errorf("backend %q: RNGBitGenerator dynamic axis %d must have a name", BackendName, i)
			}
			dimNode, ok, err := f.dynamicAxisValue(axisName)
			if err != nil {
				return nil, nil, err
			}
			if ok {
				axisInputIndices[i] = len(inputs)
				inputs = append(inputs, dimNode)
			} else if !known.Has(axisName) {
				return nil, nil, errors.Errorf("backend %q: RNGBitGenerator unknown dynamic axis %q", BackendName, axisName)
			}
		}
	}

	resolved := caps.ResolveRNGAlgorithm(algorithm)
	projs := f.addMultiOutputNode(
		compute.OpTypeRNGBitGenerator,
		[]shapes.Shape{newStateShape, valuesShape},
		inputs,
		rngParams{algorithm: resolved, axisInputIndices: axisInputIndices},
	)
	return projs[0], projs[1], nil
}
