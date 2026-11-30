// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

type callParams struct {
	target *Function
}

type ifParams struct {
	trueBranch  *Function
	falseBranch *Function
}

type whileParams struct {
	cond *Function
	body *Function
}

type sortParams struct {
	comparator *Function
	axis       int
	isStable   bool
}

func (f *Function) validateClosure(op, role string, fn compute.Function) (*Function, error) {
	cf, ok := fn.(*Function)
	if !ok || cf == nil {
		return nil, errors.Errorf("backend %q: %s %s must be a *cudabackend.Function, got %T", BackendName, op, role, fn)
	}
	if cf.builder != f.builder {
		return nil, errors.Errorf("backend %q: %s %s belongs to a different builder", BackendName, op, role)
	}
	if cf.parent != f {
		return nil, errors.Errorf("backend %q: %s %s must be a direct closure of %q", BackendName, op, role, f.name)
	}
	if !cf.returned {
		return nil, errors.Errorf("backend %q: %s %s must have Return() called before use", BackendName, op, role)
	}
	return cf, nil
}

func (f *Function) Call(target compute.Function, inputs ...compute.Value) ([]compute.Value, error) {
	if err := f.checkWritable("Call"); err != nil {
		return nil, err
	}
	targetFn, ok := target.(*Function)
	if !ok || targetFn == nil {
		return nil, errors.Errorf("backend %q: Call target must be *cudabackend.Function, got %T", BackendName, target)
	}
	if targetFn.builder != f.builder {
		return nil, errors.Errorf("backend %q: Call target belongs to a different builder", BackendName)
	}
	if !targetFn.returned {
		return nil, errors.Errorf("backend %q: Call target %q must have Return() called first", BackendName, targetFn.name)
	}
	if len(inputs) != len(targetFn.params) {
		return nil, errors.Errorf("backend %q: Call(%q) expected %d inputs, got %d",
			BackendName, targetFn.name, len(targetFn.params), len(inputs))
	}
	inNodes := make([]*irNode, len(inputs))
	for i, v := range inputs {
		n, err := f.unwrapNode(v, "Call")
		if err != nil {
			return nil, err
		}
		if !n.shape.Equal(targetFn.params[i].shape) {
			return nil, errors.Errorf("backend %q: Call(%q) arg %d shape %s != param shape %s",
				BackendName, targetFn.name, i, n.shape, targetFn.params[i].shape)
		}
		inNodes[i] = n
	}
	outShapes := make([]shapes.Shape, len(targetFn.outputs))
	for i, out := range targetFn.outputs {
		outShapes[i] = out.shape.Clone()
	}
	projs := f.addMultiOutputNode(compute.OpTypeCall, outShapes, inNodes, callParams{target: targetFn})
	res := make([]compute.Value, len(projs))
	for i, p := range projs {
		res[i] = p
	}
	return res, nil
}

func (f *Function) If(pred compute.Value, trueBranch, falseBranch compute.Function) ([]compute.Value, error) {
	if err := f.checkWritable("If"); err != nil {
		return nil, err
	}
	predNode, err := f.unwrapNode(pred, "If(pred)")
	if err != nil {
		return nil, err
	}
	if !predNode.shape.IsScalar() || predNode.shape.DType != dtypes.Bool {
		return nil, errors.Errorf("backend %q: If pred must be scalar Bool, got %s", BackendName, predNode.shape)
	}
	trueFn, err := f.validateClosure("If", "trueBranch", trueBranch)
	if err != nil {
		return nil, err
	}
	falseFn, err := f.validateClosure("If", "falseBranch", falseBranch)
	if err != nil {
		return nil, err
	}
	if len(trueFn.params) != 0 || len(falseFn.params) != 0 {
		return nil, errors.Errorf("backend %q: If branches must take 0 parameters", BackendName)
	}
	if len(trueFn.outputs) != len(falseFn.outputs) {
		return nil, errors.Errorf("backend %q: If branches output count mismatch (%d vs %d)",
			BackendName, len(trueFn.outputs), len(falseFn.outputs))
	}
	outShapes := make([]shapes.Shape, len(trueFn.outputs))
	for i := range trueFn.outputs {
		if !trueFn.outputs[i].shape.Equal(falseFn.outputs[i].shape) {
			return nil, errors.Errorf("backend %q: If output %d shape mismatch (%s vs %s)",
				BackendName, i, trueFn.outputs[i].shape, falseFn.outputs[i].shape)
		}
		outShapes[i] = trueFn.outputs[i].shape.Clone()
	}
	projs := f.addMultiOutputNode(compute.OpTypeIf, outShapes, []*irNode{predNode}, ifParams{
		trueBranch:  trueFn,
		falseBranch: falseFn,
	})
	parent := projs[0].parentNode
	parent.closureCaptures = [][]*irNode{trueFn.capturedParents, falseFn.capturedParents}

	res := make([]compute.Value, len(projs))
	for i, p := range projs {
		res[i] = p
	}
	return res, nil
}

func (f *Function) While(cond, body compute.Function, initialState ...compute.Value) ([]compute.Value, error) {
	if err := f.checkWritable("While"); err != nil {
		return nil, err
	}
	if len(initialState) == 0 {
		return nil, errors.Errorf("backend %q: While requires at least one initial state value", BackendName)
	}
	stateNodes := make([]*irNode, len(initialState))
	for i, v := range initialState {
		n, err := f.unwrapNode(v, "While(initialState)")
		if err != nil {
			return nil, err
		}
		stateNodes[i] = n
	}
	condFn, err := f.validateClosure("While", "cond", cond)
	if err != nil {
		return nil, err
	}
	bodyFn, err := f.validateClosure("While", "body", body)
	if err != nil {
		return nil, err
	}
	if len(condFn.params) != len(stateNodes) || len(bodyFn.params) != len(stateNodes) {
		return nil, errors.Errorf("backend %q: While cond/body params must match %d initialState values", BackendName, len(stateNodes))
	}
	for i, st := range stateNodes {
		if !condFn.params[i].shape.Equal(st.shape) {
			return nil, errors.Errorf("backend %q: While cond param %d shape %s != state %s", BackendName, i, condFn.params[i].shape, st.shape)
		}
		if !bodyFn.params[i].shape.Equal(st.shape) {
			return nil, errors.Errorf("backend %q: While body param %d shape %s != state %s", BackendName, i, bodyFn.params[i].shape, st.shape)
		}
	}
	if len(condFn.outputs) != 1 || !condFn.outputs[0].shape.IsScalar() || condFn.outputs[0].shape.DType != dtypes.Bool {
		return nil, errors.Errorf("backend %q: While cond must return a single scalar Bool", BackendName)
	}
	if len(bodyFn.outputs) != len(stateNodes) {
		return nil, errors.Errorf("backend %q: While body must return %d values, got %d", BackendName, len(stateNodes), len(bodyFn.outputs))
	}
	outShapes := make([]shapes.Shape, len(stateNodes))
	for i, out := range bodyFn.outputs {
		if !out.shape.Equal(stateNodes[i].shape) {
			return nil, errors.Errorf("backend %q: While body output %d shape %s != state %s", BackendName, i, out.shape, stateNodes[i].shape)
		}
		outShapes[i] = stateNodes[i].shape.Clone()
	}

	projs := f.addMultiOutputNode(compute.OpTypeWhile, outShapes, stateNodes, whileParams{
		cond: condFn,
		body: bodyFn,
	})
	parent := projs[0].parentNode
	parent.closureCaptures = [][]*irNode{condFn.capturedParents, bodyFn.capturedParents}

	res := make([]compute.Value, len(projs))
	for i, p := range projs {
		res[i] = p
	}
	return res, nil
}

func (f *Function) Sort(comparator compute.Function, axis int, isStable bool, inputs ...compute.Value) ([]compute.Value, error) {
	if err := f.checkWritable("Sort"); err != nil {
		return nil, err
	}
	if len(inputs) == 0 {
		return nil, errors.Errorf("backend %q: Sort requires at least one input", BackendName)
	}
	inNodes := make([]*irNode, len(inputs))
	for i, v := range inputs {
		n, err := f.unwrapNode(v, "Sort")
		if err != nil {
			return nil, err
		}
		inNodes[i] = n
	}
	compFn, err := f.validateClosure("Sort", "comparator", comparator)
	if err != nil {
		return nil, err
	}
	firstShape := inNodes[0].shape
	for i, n := range inNodes[1:] {
		if !firstShape.EqualDimensions(n.shape) {
			return nil, errors.Errorf("backend %q: Sort input %d dims %s != input 0 dims %s", BackendName, i+1, n.shape, firstShape)
		}
	}
	rank := firstShape.Rank()
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis >= rank {
		return nil, errors.Errorf("backend %q: Sort axis %d out of range for rank %d", BackendName, axis, rank)
	}
	if len(compFn.params) != 2*len(inNodes) {
		return nil, errors.Errorf("backend %q: Sort comparator expects %d params, got %d", BackendName, 2*len(inNodes), len(compFn.params))
	}
	for i, n := range inNodes {
		for side := range 2 {
			p := compFn.params[2*i+side]
			if !p.shape.IsScalar() || p.shape.DType != n.shape.DType {
				return nil, errors.Errorf("backend %q: Sort comparator param %d must be scalar %s, got %s",
					BackendName, 2*i+side, n.shape.DType, p.shape)
			}
		}
	}
	if len(compFn.outputs) != 1 || !compFn.outputs[0].shape.IsScalar() || compFn.outputs[0].shape.DType != dtypes.Bool {
		return nil, errors.Errorf("backend %q: Sort comparator must return scalar Bool", BackendName)
	}

	outShapes := make([]shapes.Shape, len(inNodes))
	for i, n := range inNodes {
		outShapes[i] = n.shape.Clone()
	}
	projs := f.addMultiOutputNode(compute.OpTypeSort, outShapes, inNodes, sortParams{
		comparator: compFn,
		axis:       axis,
		isStable:   isStable,
	})
	parent := projs[0].parentNode
	parent.closureCaptures = [][]*irNode{compFn.capturedParents}

	res := make([]compute.Value, len(projs))
	for i, p := range projs {
		res[i] = p
	}
	return res, nil
}
