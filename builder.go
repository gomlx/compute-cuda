// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/notimplemented"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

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

// Compile compiles the computation built in this builder.
func (b *Builder) Compile() (compute.Executable, error) {
	if !b.backend.lifecycle.Enter() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Builder.Compile(%q)", BackendName, b.name)
	}
	defer b.backend.lifecycle.Leave()
	return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: Builder.Compile not yet implemented", BackendName)
}

// OpShape returns the shape of a computation value.
func (b *Builder) OpShape(op compute.Value) (shapes.Shape, error) {
	if b.backend.IsFinalized() {
		return shapes.Invalid(), errors.Wrapf(compute.ErrBackendFinalized, "backend %q: OpShape", BackendName)
	}
	return shapes.Invalid(), errors.Wrapf(compute.ErrNotImplemented, "backend %q: OpShape not yet implemented", BackendName)
}

// Function implements compute.Function for the CUDA backend.
type Function struct {
	notimplemented.Function

	builder *Builder
	name    string
	parent  *Function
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
