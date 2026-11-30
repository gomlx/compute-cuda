// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend_test

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/gomlx/compute"
	cudabackend "github.com/gomlx/compute-cuda"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/backendtest"
)

func newBackendOrSkip(t testing.TB, cfg string) compute.Backend {
	t.Helper()
	b, err := cudabackend.New(cfg)
	if err != nil {
		if errors.Is(err, driver.ErrDriverUnavailable) {
			t.Skipf("skipping CUDA backend test: %v", err)
		}
		t.Fatalf("cudabackend.New(%q) failed: %+v", cfg, err)
	}
	return b
}

func TestBackendRegistrationAndConfig(t *testing.T) {
	if !slices.Contains(compute.List(), cudabackend.BackendName) {
		t.Fatalf("expected %q to be registered in compute.List(), got %v", cudabackend.BackendName, compute.List())
	}

	b, err := compute.NewWithConfig("cuda")
	if err != nil {
		if errors.Is(err, driver.ErrDriverUnavailable) {
			t.Skipf("skipping CUDA backend test: %v", err)
		}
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
	if !strings.Contains(b.Description(), "CUDA") {
		t.Errorf("unexpected Description(): %q", b.Description())
	}
	t.Logf("Backend description: %s", b.Description())
	t.Logf("Device 0: %s", b.DeviceDescription(0))

	bDev0 := newBackendOrSkip(t, "device=0")
	bDev0.Finalize()

	for _, badCfg := range []string{"unknown_opt", "device=", "device=-1", "device=abc", "device=99"} {
		if _, err := cudabackend.New(badCfg); err == nil {
			t.Errorf("New(%q): expected error, got nil", badCfg)
		}
	}
}

func TestLifecycleAndNotImplemented(t *testing.T) {
	b := newBackendOrSkip(t, "")
	if b.IsFinalized() {
		t.Fatalf("fresh backend reported IsFinalized() == true")
	}

	shape := shapes.Make(dtypes.Float32, 4)
	buf, err := b.BufferFromFlatData(0, []float32{1, 2, 3, 4}, shape)
	if err != nil {
		t.Fatalf("BufferFromFlatData before finalize failed: %+v", err)
	}
	if err := buf.Finalize(); err != nil {
		t.Fatalf("buf.Finalize() failed: %+v", err)
	}
	if _, _, err := b.NewSharedBuffer(0, shape); !compute.IsNotImplemented(err) {
		t.Errorf("NewSharedBuffer before finalize: expected ErrNotImplemented, got %v", err)
	}

	builder := b.Builder("lifecycle_test")
	if builder.Name() != "lifecycle_test" {
		t.Errorf("Builder.Name() = %q, want %q", builder.Name(), "lifecycle_test")
	}
	if _, err := builder.Main().Parameter("x", shape, nil); !compute.IsNotImplemented(err) {
		t.Errorf("Parameter before implementation: expected ErrNotImplemented, got %v", err)
	}
	if _, err := builder.Compile(); !compute.IsNotImplemented(err) {
		t.Errorf("Compile before implementation: expected ErrNotImplemented, got %v", err)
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
	b := newBackendOrSkip(t, "")
	defer b.Finalize()

	if !b.Capabilities().Operations[compute.OpTypeParameter] {
		t.Skip("skipping backendtest.RunAll until graph compilation (OpTypeParameter) is implemented in Milestone 4")
	}
	backendtest.RunAll(t, b, nil)
}

func TestFinalize(t *testing.T) {
	// Skip cleanly if no CUDA driver is available.
	b := newBackendOrSkip(t, "")
	b.Finalize()

	backendtest.TestFinalize(t, func() (compute.Backend, error) {
		return cudabackend.New("")
	})
}

func BenchmarkCompliance(b *testing.B) {
	backend := newBackendOrSkip(b, "")
	defer backend.Finalize()

	backendtest.RunAllBenchmarks(b, backend)
}
