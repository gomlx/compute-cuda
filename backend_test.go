// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend_test

import (
	"slices"
	"testing"

	"github.com/gomlx/compute"
	cudabackend "github.com/gomlx/compute-cuda"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/backendtest"
)

func TestBackendRegistrationAndConfig(t *testing.T) {
	if !slices.Contains(compute.List(), cudabackend.BackendName) {
		t.Fatalf("expected %q to be registered in compute.List(), got %v", cudabackend.BackendName, compute.List())
	}

	b, err := compute.NewWithConfig("cuda")
	if err != nil {
		t.Fatalf("compute.NewWithConfig(\"cuda\") failed: %+v", err)
	}
	defer b.Finalize()

	if b.Name() != cudabackend.BackendName {
		t.Errorf("Name() = %q, want %q", b.Name(), cudabackend.BackendName)
	}
	if b.String() != cudabackend.BackendName {
		t.Errorf("String() = %q, want %q", b.String(), cudabackend.BackendName)
	}
	if b.NumDevices() < 1 {
		t.Errorf("NumDevices() = %d, want >= 1", b.NumDevices())
	}
	if b.HasSharedBuffers() {
		t.Errorf("HasSharedBuffers() = true, want false")
	}
	t.Logf("Backend description: %s", b.Description())
	t.Logf("Device 0: %s", b.DeviceDescription(0))

	bDev0, err := compute.NewWithConfig("cuda:device=0")
	if err != nil {
		t.Fatalf("compute.NewWithConfig(\"cuda:device=0\") failed: %+v", err)
	}
	bDev0.Finalize()

	for _, badCfg := range []string{"unknown_opt", "device=", "device=-1", "device=abc"} {
		if _, err := cudabackend.New(badCfg); err == nil {
			t.Errorf("New(%q): expected error, got nil", badCfg)
		}
	}
}

func TestDummyLifecycleAndNotImplemented(t *testing.T) {
	b, err := cudabackend.New("")
	if err != nil {
		t.Fatalf("New(\"\") failed: %+v", err)
	}
	if b.IsFinalized() {
		t.Fatalf("fresh backend reported IsFinalized() == true")
	}

	shape := shapes.Make(dtypes.Float32, 4)
	if _, err := b.BufferFromFlatData(0, []float32{1, 2, 3, 4}, shape); !compute.IsNotImplemented(err) {
		t.Errorf("BufferFromFlatData before finalize: expected ErrNotImplemented, got %v", err)
	}
	if _, _, err := b.NewSharedBuffer(0, shape); !compute.IsNotImplemented(err) {
		t.Errorf("NewSharedBuffer before finalize: expected ErrNotImplemented, got %v", err)
	}

	builder := b.Builder("dummy_test")
	if builder.Name() != "dummy_test" {
		t.Errorf("Builder.Name() = %q, want %q", builder.Name(), "dummy_test")
	}
	if _, err := builder.Main().Parameter("x", shape, nil); !compute.IsNotImplemented(err) {
		t.Errorf("Parameter on dummy skeleton: expected ErrNotImplemented, got %v", err)
	}
	if _, err := builder.Compile(); !compute.IsNotImplemented(err) {
		t.Errorf("Compile on dummy skeleton: expected ErrNotImplemented, got %v", err)
	}

	// Finalize must be idempotent and subsequent operations must report ErrBackendFinalized.
	b.Finalize()
	b.Finalize()
	if !b.IsFinalized() {
		t.Fatalf("expected IsFinalized() == true after Finalize()")
	}
	if _, err := b.BufferFromFlatData(0, []float32{1, 2, 3, 4}, shape); !compute.IsBackendFinalized(err) {
		t.Errorf("BufferFromFlatData after Finalize: expected ErrBackendFinalized, got %v", err)
	}
	if _, _, err := b.NewSharedBuffer(0, shape); !compute.IsBackendFinalized(err) {
		t.Errorf("NewSharedBuffer after Finalize: expected ErrBackendFinalized, got %v", err)
	}
	if _, err := builder.Compile(); !compute.IsBackendFinalized(err) {
		t.Errorf("Builder.Compile after Finalize: expected ErrBackendFinalized, got %v", err)
	}
}

func TestCompliance(t *testing.T) {
	b, err := cudabackend.New("")
	if err != nil {
		t.Fatalf("cudabackend.New failed: %+v", err)
	}
	defer b.Finalize()

	if !b.Capabilities().Operations[compute.OpTypeParameter] {
		t.Skip("skipping backendtest.RunAll until graph compilation (OpTypeParameter) is implemented in Milestone 4")
	}
	backendtest.RunAll(t, b, nil)
}

func TestFinalize(t *testing.T) {
	backendtest.TestFinalize(t, func() (compute.Backend, error) {
		return cudabackend.New("")
	})
}

func BenchmarkCompliance(b *testing.B) {
	backend, err := cudabackend.New("")
	if err != nil {
		b.Fatalf("cudabackend.New failed: %+v", err)
	}
	defer backend.Finalize()

	backendtest.RunAllBenchmarks(b, backend)
}
