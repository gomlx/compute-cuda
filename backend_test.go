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

	for _, badCfg := range []string{"unknown_opt", "device=", "device=-1", "device=abc"} {
		if _, err := cudabackend.New(badCfg); err == nil {
			t.Errorf("New(%q): expected error, got nil", badCfg)
		}
	}

	// Out-of-range device ordinal should return a clear error listing valid range, env var, and available devices.
	_, err = cudabackend.New("device=99")
	if err == nil {
		t.Errorf("New(%q): expected error, got nil", "device=99")
	} else {
		msg := err.Error()
		for _, want := range []string{"requested device=99", "valid range: 0..", "CUDA_VISIBLE_DEVICES", "device 0:"} {
			if !strings.Contains(msg, want) {
				t.Errorf("New(\"device=99\") error missing %q:\n%s", want, msg)
			}
		}
		t.Logf("Out-of-range device error:\n%s", msg)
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
	p, err := builder.Main().Parameter("x", shape, nil)
	if err != nil {
		t.Fatalf("Parameter failed: %+v", err)
	}
	if _, err := builder.Main().FFT(p, compute.FFTForward, []int{4}); !compute.IsNotImplemented(err) {
		t.Errorf("FFT before implementation: expected ErrNotImplemented, got %v", err)
	}
	if err := builder.Main().Return([]compute.Value{p}, nil); err != nil {
		t.Fatalf("Return failed: %+v", err)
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

func TestSingleOpAddEndToEnd(t *testing.T) {
	b := newBackendOrSkip(t, "")
	defer b.Finalize()

	shape := shapes.Make(dtypes.Float32, 4)
	builder := b.Builder("add_f32")
	fn := builder.Main()
	x, err := fn.Parameter("x", shape, nil)
	if err != nil {
		t.Fatalf("Parameter(x) failed: %+v", err)
	}
	y, err := fn.Parameter("y", shape, nil)
	if err != nil {
		t.Fatalf("Parameter(y) failed: %+v", err)
	}
	z, err := fn.Add(x, y)
	if err != nil {
		t.Fatalf("Add failed: %+v", err)
	}
	if err := fn.Return([]compute.Value{z}, nil); err != nil {
		t.Fatalf("Return failed: %+v", err)
	}
	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile failed: %+v", err)
	}
	defer exec.Finalize()

	bx, err := b.BufferFromFlatData(0, []float32{1, 2.5, -3, 4}, shape)
	if err != nil {
		t.Fatalf("BufferFromFlatData(x) failed: %+v", err)
	}
	defer func() { _ = bx.Finalize() }()
	by, err := b.BufferFromFlatData(0, []float32{10, 0.5, 3, -100}, shape)
	if err != nil {
		t.Fatalf("BufferFromFlatData(y) failed: %+v", err)
	}
	defer func() { _ = by.Finalize() }()

	outs, err := exec.Execute([]compute.Buffer{bx, by}, []bool{false, false}, 0)
	if err != nil {
		t.Fatalf("Execute failed: %+v", err)
	}
	defer func() { _ = outs[0].Finalize() }()

	got := make([]float32, 4)
	if err := outs[0].ToFlatData(got); err != nil {
		t.Fatalf("ToFlatData failed: %+v", err)
	}
	want := []float32{11, 3, 0, -96}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("got[%d] = %v, want %v", i, got[i], want[i])
		}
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
