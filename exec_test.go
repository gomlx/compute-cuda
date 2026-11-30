// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend_test

import (
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

func TestMultiOpGraphExecutionAndDAG(t *testing.T) {
	b := newBackendOrSkip(t, "")
	defer b.Finalize()

	// Build a multi-op diamond DAG:
	//   sum = x + c
	//   negSum = -sum
	//   negX = -x
	//   out0 = negSum
	//   out1 = negX + sum  (should equal c!)
	shape := shapes.Make(dtypes.Float32, 2, 3)
	builder := b.Builder("multi_op_dag")
	fn := builder.Main()

	x, err := fn.Parameter("x", shape, nil)
	if err != nil {
		t.Fatalf("Parameter failed: %+v", err)
	}
	c, err := fn.Constant([]float32{10, 20, 30, 40, 50, 60}, 2, 3)
	if err != nil {
		t.Fatalf("Constant failed: %+v", err)
	}
	sum, err := fn.Add(x, c)
	if err != nil {
		t.Fatalf("Add(x, c) failed: %+v", err)
	}
	negSum, err := fn.Neg(sum)
	if err != nil {
		t.Fatalf("Neg(sum) failed: %+v", err)
	}
	negX, err := fn.Neg(x)
	if err != nil {
		t.Fatalf("Neg(x) failed: %+v", err)
	}
	out1, err := fn.Add(negX, sum)
	if err != nil {
		t.Fatalf("Add(negX, sum) failed: %+v", err)
	}
	if err := fn.Return([]compute.Value{negSum, out1}, nil); err != nil {
		t.Fatalf("Return failed: %+v", err)
	}

	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile failed: %+v", err)
	}
	defer exec.Finalize()

	// Execute twice with different inputs to confirm constants stay intact across calls.
	for runIdx, inVals := range [][]float32{
		{1, 2, 3, 4, 5, 6},
		{-10, 0, 5.5, -40, 2.5, 100},
	} {
		inBuf, err := b.BufferFromFlatData(0, inVals, shape)
		if err != nil {
			t.Fatalf("run %d BufferFromFlatData failed: %+v", runIdx, err)
		}
		outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
		_ = inBuf.Finalize()
		if err != nil {
			t.Fatalf("run %d Execute failed: %+v", runIdx, err)
		}
		if len(outs) != 2 {
			t.Fatalf("run %d expected 2 outputs, got %d", runIdx, len(outs))
		}

		got0 := make([]float32, 6)
		got1 := make([]float32, 6)
		if err := outs[0].ToFlatData(got0); err != nil {
			t.Fatalf("run %d outs[0].ToFlatData failed: %+v", runIdx, err)
		}
		if err := outs[1].ToFlatData(got1); err != nil {
			t.Fatalf("run %d outs[1].ToFlatData failed: %+v", runIdx, err)
		}
		_ = outs[0].Finalize()
		_ = outs[1].Finalize()

		cVals := []float32{10, 20, 30, 40, 50, 60}
		want0 := make([]float32, 6)
		for i := range want0 {
			want0[i] = -(inVals[i] + cVals[i])
		}
		if ok, diff := testutil.IsEqual(want0, got0); !ok {
			t.Errorf("run %d out0 mismatch:\n%s", runIdx, diff)
		}
		if ok, diff := testutil.IsEqual(cVals, got1); !ok {
			t.Errorf("run %d out1 mismatch:\n%s", runIdx, diff)
		}
	}
}

func TestDonatedInputReuseLoop(t *testing.T) {
	b := newBackendOrSkip(t, "")
	defer b.Finalize()

	shape := shapes.Make(dtypes.Float32, 4)
	builder := b.Builder("donate_loop")
	fn := builder.Main()
	x, _ := fn.Parameter("x", shape, nil)
	step, _ := fn.Constant([]float32{1, 2, 3, 4}, 4)
	sum, _ := fn.Add(x, step)
	neg, _ := fn.Neg(sum)
	_ = fn.Return([]compute.Value{neg}, nil)

	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile failed: %+v", err)
	}
	defer exec.Finalize()

	cur, err := b.BufferFromFlatData(0, []float32{10, 20, 30, 40}, shape)
	if err != nil {
		t.Fatalf("BufferFromFlatData failed: %+v", err)
	}

	// Step 1: -(10+1, 20+2, 30+3, 40+4) = (-11, -22, -33, -44)
	// Step 2: -(-11+1, -22+2, -33+3, -44+4) = (10, 20, 30, 40)
	// Step 3: -(10+1, 20+2, 30+3, 40+4) = (-11, -22, -33, -44)
	for i := range 3 {
		prev := cur
		outs, err := exec.Execute([]compute.Buffer{cur}, []bool{true}, 0)
		if err != nil {
			t.Fatalf("step %d Execute failed: %+v", i, err)
		}
		// Donated input must be invalidated; ToFlatData must fail and Finalize must be a no-op.
		if err := prev.ToFlatData(make([]float32, 4)); err == nil {
			t.Errorf("step %d: expected ToFlatData on donated buffer to fail", i)
		}
		if err := prev.Finalize(); err != nil {
			t.Errorf("step %d: Finalize on donated buffer should be no-op, got: %+v", i, err)
		}
		cur = outs[0]
	}
	defer func() { _ = cur.Finalize() }()

	got := make([]float32, 4)
	if err := cur.ToFlatData(got); err != nil {
		t.Fatalf("final ToFlatData failed: %+v", err)
	}
	want := []float32{-11, -22, -33, -44}
	if ok, diff := testutil.IsEqual(want, got); !ok {
		t.Errorf("donate loop mismatch:\n%s", diff)
	}
}

func TestMultiOpNoIntermediateVRAMLeak(t *testing.T) {
	b := newBackendOrSkip(t, "")
	defer b.Finalize()

	api, err := driver.Load()
	if err != nil {
		t.Skipf("driver unavailable: %v", err)
	}
	dc, err := driver.RetainDeviceContext(api, 0)
	if err != nil {
		t.Fatalf("RetainDeviceContext failed: %+v", err)
	}
	defer func() { _ = dc.Release() }()

	const elems = 1 << 16 // 256 KiB per intermediate
	shape := shapes.Make(dtypes.Float32, elems)
	builder := b.Builder("leak_check_4ops")
	fn := builder.Main()
	x, _ := fn.Parameter("x", shape, nil)
	a, _ := fn.Add(x, x)
	n1, _ := fn.Neg(a)
	b2, _ := fn.Add(n1, x)
	n2, _ := fn.Neg(b2)
	_ = fn.Return([]compute.Value{n2}, nil)

	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile failed: %+v", err)
	}
	defer exec.Finalize()

	inBuf, err := b.BufferFromFlatData(0, make([]float32, elems), shape)
	if err != nil {
		t.Fatalf("BufferFromFlatData failed: %+v", err)
	}
	defer func() { _ = inBuf.Finalize() }()

	// Warmup.
	outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
	if err != nil {
		t.Fatalf("warmup Execute failed: %+v", err)
	}
	_ = outs[0].Finalize()

	var freeBefore uint64
	_ = dc.WithContext(func() error {
		freeBefore, _, err = api.MemGetInfo()
		return err
	})

	// 500 runs x 4 ops x 256 KiB = ~500 MiB of intermediate traffic.
	for range 500 {
		outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
		if err != nil {
			t.Fatalf("Execute failed: %+v", err)
		}
		_ = outs[0].Finalize()
	}

	var freeAfter uint64
	_ = dc.WithContext(func() error {
		freeAfter, _, err = api.MemGetInfo()
		return err
	})

	const maxAllowedDrop = 16 << 20
	if freeBefore > freeAfter && (freeBefore-freeAfter) > maxAllowedDrop {
		t.Errorf("possible intermediate VRAM leak: freeBefore=%d, freeAfter=%d (dropped %d bytes)",
			freeBefore, freeAfter, freeBefore-freeAfter)
	}
}
