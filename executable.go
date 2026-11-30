// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/xsync"
	"github.com/pkg/errors"
)

// Executable represents a compiled CUDA computation ready to run.
type Executable struct {
	backend      *Backend
	name         string
	inputNames   []string
	inputShapes  []shapes.Shape
	outputShapes []shapes.Shape

	lifecycle   xsync.Lifecycle
	trackHandle *xsync.WeakHandle[Executable]
}

var _ compute.Executable = (*Executable)(nil)

// Finalize releases resources associated with this executable.
// Finalize is goroutine-safe, idempotent, and safe to call after Backend.Finalize().
func (e *Executable) Finalize() {
	if e == nil {
		return
	}
	e.lifecycle.Finalize(func() {
		if e.trackHandle != nil {
			e.trackHandle.Untrack()
			e.trackHandle = nil
		}
	})
}

// Inputs returns the parameter names and shapes in order of creation.
func (e *Executable) Inputs() ([]string, []shapes.Shape) {
	return e.inputNames, e.inputShapes
}

// Outputs returns the output shapes in order passed to Function.Return.
func (e *Executable) Outputs() []shapes.Shape {
	return e.outputShapes
}

// Execute runs the compiled computation on the GPU.
func (e *Executable) Execute(inputs []compute.Buffer, donate []bool, defaultDevice compute.DeviceNum) ([]compute.Buffer, error) {
	if !e.backend.lifecycle.Enter() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Executable.Execute(%q)", BackendName, e.name)
	}
	defer e.backend.lifecycle.Leave()
	if !e.lifecycle.Enter() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Executable %q is finalized", BackendName, e.name)
	}
	defer e.lifecycle.Leave()
	return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: Executable.Execute not yet implemented", BackendName)
}
