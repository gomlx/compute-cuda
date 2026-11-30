// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/notimplemented"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

// irNode represents a single SSA operation recorded during graph building.
type irNode struct {
	id        int
	opType    compute.OpType
	shape     shapes.Shape
	inputs    []*irNode
	paramIdx  int
	paramName string
}

// Builder implements compute.Builder for the CUDA backend.
type Builder struct {
	notimplemented.Builder

	backend  *Backend
	name     string
	mainFn   *Function
	compiled bool
}

var _ compute.Builder = (*Builder)(nil)

func newBuilder(b *Backend, name string) *Builder {
	errFn := func(op compute.OpType) error {
		if b.IsFinalized() {
			return errors.Wrapf(compute.ErrBackendFinalized, "backend %q: builder %q op %s", BackendName, name, op)
		}
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: op %s not yet implemented", BackendName, op)
	}
	builder := &Builder{
		Builder: notimplemented.Builder{ErrFn: errFn},
		backend: b,
		name:    name,
	}
	builder.mainFn = newFunction(builder, compute.MainName, nil, errFn)
	return builder
}

// Name returns the computation name.
func (b *Builder) Name() string {
	return b.name
}

// Main returns the main function of this computation.
func (b *Builder) Main() compute.Function {
	return b.mainFn
}

// NewFunction returns ErrNotImplemented until sub-functions are added in Milestone 6g.
func (b *Builder) NewFunction(name string) (compute.Function, error) {
	if b.backend.IsFinalized() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: NewFunction(%q)", BackendName, name)
	}
	return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: NewFunction not yet implemented", BackendName)
}

// OpShape returns the shape of a computation value.
func (b *Builder) OpShape(op compute.Value) (shapes.Shape, error) {
	if b.backend.IsFinalized() {
		return shapes.Invalid(), errors.Wrapf(compute.ErrBackendFinalized, "backend %q: OpShape", BackendName)
	}
	n, err := b.mainFn.unwrapNode(op, "OpShape")
	if err != nil {
		return shapes.Invalid(), err
	}
	return n.shape.Clone(), nil
}

// Compile validates and lowers the recorded graph into a runnable *Executable.
func (b *Builder) Compile() (compute.Executable, error) {
	if !b.backend.lifecycle.Enter() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Builder.Compile(%q)", BackendName, b.name)
	}
	defer b.backend.lifecycle.Leave()

	if b.compiled {
		return nil, errors.Errorf("backend %q: Builder %q has already been compiled", BackendName, b.name)
	}
	if !b.mainFn.returned {
		return nil, errors.Errorf("backend %q: Builder %q: Main().Return() must be called before Compile()", BackendName, b.name)
	}
	b.compiled = true

	inputNames := make([]string, len(b.mainFn.params))
	inputShapes := make([]shapes.Shape, len(b.mainFn.params))
	for i, p := range b.mainFn.params {
		inputNames[i] = p.paramName
		inputShapes[i] = p.shape.Clone()
	}

	outputIDs := make([]int, len(b.mainFn.outputs))
	outputShapes := make([]shapes.Shape, len(b.mainFn.outputs))
	for i, out := range b.mainFn.outputs {
		outputIDs[i] = out.id
		outputShapes[i] = out.shape.Clone()
	}

	// Compute last-use index for each node so intermediate VRAM can be freed eagerly during Execute.
	lastUse := make([]int, len(b.mainFn.nodes))
	for i := range lastUse {
		lastUse[i] = -1
	}
	for step, node := range b.mainFn.nodes {
		for _, in := range node.inputs {
			if step > lastUse[in.id] {
				lastUse[in.id] = step
			}
		}
	}
	isOutput := make([]bool, len(b.mainFn.nodes))
	for _, outID := range outputIDs {
		isOutput[outID] = true
		lastUse[outID] = len(b.mainFn.nodes) // outputs live past the final node
	}

	exec := &Executable{
		backend:      b.backend,
		name:         b.name,
		nodes:        b.mainFn.nodes,
		inputNames:   inputNames,
		inputShapes:  inputShapes,
		outputIDs:    outputIDs,
		outputShapes: outputShapes,
		lastUse:      lastUse,
		isOutput:     isOutput,
	}
	exec.trackHandle = b.backend.execTracker.Track(exec)
	return exec, nil
}

// Function implements compute.Function for the CUDA backend.
type Function struct {
	notimplemented.Function

	builder  *Builder
	name     string
	parent   *Function
	nodes    []*irNode
	params   []*irNode
	outputs  []*irNode
	returned bool
}

var _ compute.Function = (*Function)(nil)

func newFunction(builder *Builder, name string, parent *Function, errFn func(compute.OpType) error) *Function {
	return &Function{
		Function: notimplemented.Function{ErrFn: errFn},
		builder:  builder,
		name:     name,
		parent:   parent,
	}
}

// Name returns the function name ("" for closures).
func (f *Function) Name() string {
	return f.name
}

// Builder returns the owning builder.
func (f *Function) Builder() compute.Builder {
	return f.builder
}

// Parent returns the parent function for closures, or nil for top-level functions.
func (f *Function) Parent() compute.Function {
	if f.parent == nil {
		return nil
	}
	return f.parent
}

func (f *Function) checkWritable(op string) error {
	if f.builder.backend.IsFinalized() {
		return errors.Wrapf(compute.ErrBackendFinalized, "backend %q: %s", BackendName, op)
	}
	if f.returned {
		return errors.Errorf("backend %q: function %q already returned (cannot add %s)", BackendName, f.name, op)
	}
	if f.builder.compiled {
		return errors.Errorf("backend %q: builder %q already compiled (cannot add %s)", BackendName, f.builder.name, op)
	}
	return nil
}

func (f *Function) unwrapNode(v compute.Value, op string) (*irNode, error) {
	n, ok := v.(*irNode)
	if !ok || n == nil {
		return nil, errors.Errorf("backend %q: %s: invalid compute.Value %T", BackendName, op, v)
	}
	if n.id < 0 || n.id >= len(f.nodes) || f.nodes[n.id] != n {
		return nil, errors.Errorf("backend %q: %s: value does not belong to function %q", BackendName, op, f.name)
	}
	return n, nil
}

func (f *Function) addNode(n *irNode) *irNode {
	n.id = len(f.nodes)
	f.nodes = append(f.nodes, n)
	return n
}

// Shape returns the inferred shape of value v.
func (f *Function) Shape(v compute.Value) (shapes.Shape, error) {
	if f.builder.backend.IsFinalized() {
		return shapes.Invalid(), errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Function.Shape", BackendName)
	}
	n, err := f.unwrapNode(v, "Shape")
	if err != nil {
		return shapes.Invalid(), err
	}
	return n.shape.Clone(), nil
}

// Parameter creates a computation input parameter.
func (f *Function) Parameter(name string, shape shapes.Shape, sharding *compute.ShardingSpec) (compute.Value, error) {
	if err := f.checkWritable("Parameter"); err != nil {
		return nil, err
	}
	if !shape.Ok() {
		return nil, errors.Errorf("backend %q: Parameter(%q): invalid shape %s", BackendName, name, shape)
	}
	if shape.IsDynamic() {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: dynamic shapes not yet implemented", BackendName)
	}
	if !f.builder.backend.capabilities.DTypes[shape.DType] {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: Parameter(%q): unsupported dtype %s", BackendName, name, shape.DType)
	}
	n := f.addNode(&irNode{
		opType:    compute.OpTypeParameter,
		shape:     shape.Clone(),
		paramIdx:  len(f.params),
		paramName: name,
	})
	f.params = append(f.params, n)
	return n, nil
}

// Return marks the outputs of this function.
func (f *Function) Return(outputs []compute.Value, shardings []*compute.ShardingSpec) error {
	if err := f.checkWritable("Return"); err != nil {
		return err
	}
	nodes := make([]*irNode, len(outputs))
	for i, v := range outputs {
		n, err := f.unwrapNode(v, "Return")
		if err != nil {
			return err
		}
		nodes[i] = n
	}
	f.outputs = nodes
	f.returned = true
	return nil
}

// Add performs element-wise addition (with compile-time scalar / dim-1 broadcasting).
func (f *Function) Add(lhs, rhs compute.Value) (compute.Value, error) {
	if err := f.checkWritable("Add"); err != nil {
		return nil, err
	}
	lNode, err := f.unwrapNode(lhs, "Add(lhs)")
	if err != nil {
		return nil, err
	}
	rNode, err := f.unwrapNode(rhs, "Add(rhs)")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.BinaryOp(compute.OpTypeAdd, lNode.shape, rNode.shape)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: Add(%s, %s)", BackendName, lNode.shape, rNode.shape)
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeAdd,
		shape:  outShape,
		inputs: []*irNode{lNode, rNode},
	}), nil
}
