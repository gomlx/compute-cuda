// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"errors"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func newInternalBackendOrSkip(t *testing.T, cfg string) *Backend {
	t.Helper()
	raw, err := New(cfg)
	if err != nil {
		if errors.Is(err, driver.ErrDriverUnavailable) {
			t.Skipf("skipping CUDA backend test: %v", err)
		}
		t.Fatalf("New(%q) failed: %+v", cfg, err)
	}
	return raw.(*Backend)
}

func TestParseConfigTF32(t *testing.T) {
	cfg, err := parseConfig("")
	if err != nil {
		t.Fatalf("parseConfig(\"\") failed: %v", err)
	}
	if !cfg.tf32 {
		t.Errorf("default tf32 = false, want true")
	}

	for _, tc := range []struct {
		in   string
		want bool
	}{
		{"tf32", true},
		{"tf32=true", true},
		{"tf32=1", true},
		{"notf32", false},
		{"tf32=false", false},
		{"tf32=0", false},
		{"device=0,notf32", false},
	} {
		got, err := parseConfig(tc.in)
		if err != nil {
			t.Fatalf("parseConfig(%q) failed: %v", tc.in, err)
		}
		if got.tf32 != tc.want {
			t.Errorf("parseConfig(%q).tf32 = %v, want %v", tc.in, got.tf32, tc.want)
		}
	}

	if _, err := parseConfig("tf32=maybe"); err == nil {
		t.Errorf("parseConfig(\"tf32=maybe\") expected error, got nil")
	}
}

func TestCompileDCE(t *testing.T) {
	b := newInternalBackendOrSkip(t, "")
	defer b.Finalize()

	shape := shapes.Make(dtypes.Float32, 4)
	builder := b.Builder("dce_test")
	fn := builder.Main()

	x, err := fn.Parameter("x", shape, nil)
	if err != nil {
		t.Fatalf("Parameter failed: %+v", err)
	}
	liveConst, err := fn.Constant([]float32{1, 2, 3, 4}, 4)
	if err != nil {
		t.Fatalf("live Constant failed: %+v", err)
	}
	liveOut, err := fn.Add(x, liveConst)
	if err != nil {
		t.Fatalf("Add(live) failed: %+v", err)
	}

	// Build an unreachable dead branch with its own constant and ops.
	deadConst, err := fn.Constant([]float32{9, 9, 9, 9}, 4)
	if err != nil {
		t.Fatalf("dead Constant failed: %+v", err)
	}
	deadMul, err := fn.Mul(x, deadConst)
	if err != nil {
		t.Fatalf("Mul(dead) failed: %+v", err)
	}

	if err := fn.Return([]compute.Value{liveOut}, nil); err != nil {
		t.Fatalf("Return failed: %+v", err)
	}
	execRaw, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile failed: %+v", err)
	}
	exec := execRaw.(*Executable)
	defer exec.Finalize()

	cf := exec.mainFn
	if !cf.live[liveOut.(*irNode).id] {
		t.Errorf("expected liveOut to be live")
	}
	if !cf.live[liveConst.(*irNode).id] {
		t.Errorf("expected liveConst to be live")
	}
	if cf.live[deadConst.(*irNode).id] {
		t.Errorf("expected deadConst to be pruned by DCE")
	}
	if cf.live[deadMul.(*irNode).id] {
		t.Errorf("expected deadMul to be pruned by DCE")
	}
	if _, uploaded := cf.constBufs[deadConst.(*irNode).id]; uploaded {
		t.Errorf("deadConst should not have been uploaded to GPU VRAM")
	}
	if _, uploaded := cf.constBufs[liveConst.(*irNode).id]; !uploaded {
		t.Errorf("liveConst should have been uploaded to GPU VRAM")
	}

	bx, err := b.BufferFromFlatData(0, []float32{10, 20, 30, 40}, shape)
	if err != nil {
		t.Fatalf("BufferFromFlatData failed: %+v", err)
	}
	defer func() { _ = bx.Finalize() }()

	outs, err := exec.Execute([]compute.Buffer{bx}, []bool{false}, 0)
	if err != nil {
		t.Fatalf("Execute failed: %+v", err)
	}
	defer func() { _ = outs[0].Finalize() }()

	got := make([]float32, 4)
	if err := outs[0].ToFlatData(got); err != nil {
		t.Fatalf("ToFlatData failed: %+v", err)
	}
	want := []float32{11, 22, 33, 44}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("got[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestDynamicDimSizeHostOnly(t *testing.T) {
	b := newInternalBackendOrSkip(t, "")
	defer b.Finalize()

	dynShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2, 3}, []string{"B", "", ""})
	builder := b.Builder("dyn_host_only")
	fn := builder.Main()

	x, err := fn.Parameter("x", dynShape, nil)
	if err != nil {
		t.Fatalf("Parameter failed: %+v", err)
	}
	// dimBOnlyReshape is only consumed by DynamicReshape -> should be hostOnly.
	dimBOnlyReshape, err := fn.DynamicDimensionSize(x, 0)
	if err != nil {
		t.Fatalf("DynamicDimensionSize(0) failed: %+v", err)
	}
	// dimBEscaped is returned as a function output -> must be materialized on GPU.
	dimBEscaped, err := fn.DynamicDimensionSize(x, 0)
	if err != nil {
		t.Fatalf("DynamicDimensionSize(0) escaped failed: %+v", err)
	}
	reshaped, err := fn.DynamicReshape(x,
		compute.DynamicDimensionSpec{Name: "B", Value: dimBOnlyReshape},
		compute.DynamicDimensionSpec{Static: 6},
	)
	if err != nil {
		t.Fatalf("DynamicReshape failed: %+v", err)
	}
	if err := fn.Return([]compute.Value{reshaped, dimBEscaped}, nil); err != nil {
		t.Fatalf("Return failed: %+v", err)
	}
	execRaw, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile failed: %+v", err)
	}
	exec := execRaw.(*Executable)
	defer exec.Finalize()

	cf := exec.mainFn
	if !cf.hostOnly[dimBOnlyReshape.(*irNode).id] {
		t.Errorf("expected dimBOnlyReshape to be marked hostOnly")
	}
	if cf.hostOnly[dimBEscaped.(*irNode).id] {
		t.Errorf("expected dimBEscaped (returned output) NOT to be marked hostOnly")
	}

	// Execute with B=2 -> reshaped [2, 6] and dimBEscaped == 2.
	inData := make([]float32, 12)
	for i := range inData {
		inData[i] = float32(i + 1)
	}
	bx, err := b.BufferFromFlatData(0, inData, shapes.Make(dtypes.Float32, 2, 2, 3))
	if err != nil {
		t.Fatalf("BufferFromFlatData failed: %+v", err)
	}
	defer func() { _ = bx.Finalize() }()

	outs, err := exec.Execute([]compute.Buffer{bx}, []bool{false}, 0)
	if err != nil {
		t.Fatalf("Execute failed: %+v", err)
	}
	defer func() {
		for _, o := range outs {
			_ = o.Finalize()
		}
	}()

	outShape, err := outs[0].Shape()
	if err != nil {
		t.Fatalf("outs[0].Shape() failed: %+v", err)
	}
	if !outShape.Equal(shapes.Make(dtypes.Float32, 2, 6)) {
		t.Errorf("reshaped shape = %s, want (Float32)[2 6]", outShape)
	}
	gotDim := make([]int64, 1)
	if err := outs[1].ToFlatData(gotDim); err != nil {
		t.Fatalf("outs[1].ToFlatData failed: %+v", err)
	}
	if gotDim[0] != 2 {
		t.Errorf("dimBEscaped = %d, want 2", gotDim[0])
	}
}
