// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

func TestControlFlowIfAndWhile(t *testing.T) {
	b, err := New("")
	if err != nil {
		t.Skipf("CUDA backend unavailable: %v", err)
	}
	defer b.Finalize()

	t.Run("IfWithCaptures", func(t *testing.T) {
		builder := b.Builder("test_if_captures")
		mainFn := builder.Main()
		pred, _ := mainFn.Parameter("pred", shapes.Make(dtypes.Bool), nil)
		x, _ := mainFn.Parameter("x", shapes.Make(dtypes.Float32, 3), nil)

		tBranch, _ := mainFn.Closure()
		two, _ := tBranch.Constant([]float32{2})
		tx, _ := tBranch.Mul(x, two)
		_ = tBranch.Return([]compute.Value{tx}, nil)

		fBranch, _ := mainFn.Closure()
		fx, _ := fBranch.Neg(x)
		_ = fBranch.Return([]compute.Value{fx}, nil)

		outs, err := mainFn.If(pred, tBranch, fBranch)
		if err != nil {
			t.Fatalf("If failed: %+v", err)
		}
		_ = mainFn.Return(outs, nil)

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile failed: %+v", err)
		}
		defer exec.Finalize()

		bX, _ := testutil.ToBuffer(b, []float32{1, 2, 3})
		defer bX.Finalize()

		for _, tc := range []struct {
			cond bool
			want []float32
		}{
			{true, []float32{2, 4, 6}},
			{false, []float32{-1, -2, -3}},
		} {
			bP, _ := testutil.ToBuffer(b, tc.cond)
			res, err := exec.Execute([]compute.Buffer{bP, bX}, nil, 0)
			bP.Finalize()
			if err != nil {
				t.Fatalf("Execute(cond=%v) failed: %+v", tc.cond, err)
			}
			got, _ := testutil.FromBuffer(b, res[0])
			res[0].Finalize()
			if ok, diff := testutil.IsEqual(tc.want, got); !ok {
				t.Errorf("If(cond=%v) mismatch:\n%s", tc.cond, diff)
			}
		}
	})

	t.Run("WhileWithCaptures", func(t *testing.T) {
		// Sum 1..N using While(i < limit, {i+1, acc+step*i})
		builder := b.Builder("test_while_captures")
		mainFn := builder.Main()
		limit, _ := mainFn.Parameter("limit", shapes.Make(dtypes.Int32), nil)
		step, _ := mainFn.Parameter("step", shapes.Make(dtypes.Int32), nil)
		zero, _ := mainFn.Constant([]int32{0})

		condFn, _ := mainFn.Closure()
		ci, _ := condFn.Parameter("i", shapes.Make(dtypes.Int32), nil)
		_, _ = condFn.Parameter("acc", shapes.Make(dtypes.Int32), nil)
		lt, _ := condFn.LessThan(ci, limit)
		_ = condFn.Return([]compute.Value{lt}, nil)

		bodyFn, _ := mainFn.Closure()
		bi, _ := bodyFn.Parameter("i", shapes.Make(dtypes.Int32), nil)
		bAcc, _ := bodyFn.Parameter("acc", shapes.Make(dtypes.Int32), nil)
		one, _ := bodyFn.Constant([]int32{1})
		nextI, _ := bodyFn.Add(bi, one)
		inc, _ := bodyFn.Mul(nextI, step)
		nextAcc, _ := bodyFn.Add(bAcc, inc)
		_ = bodyFn.Return([]compute.Value{nextI, nextAcc}, nil)

		outs, err := mainFn.While(condFn, bodyFn, zero, zero)
		if err != nil {
			t.Fatalf("While failed: %+v", err)
		}
		_ = mainFn.Return(outs, nil)

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile failed: %+v", err)
		}
		defer exec.Finalize()

		bLim, _ := testutil.ToBuffer(b, int32(5))
		bStep, _ := testutil.ToBuffer(b, int32(10))
		defer bLim.Finalize()
		defer bStep.Finalize()

		res, err := exec.Execute([]compute.Buffer{bLim, bStep}, nil, 0)
		if err != nil {
			t.Fatalf("Execute failed: %+v", err)
		}
		defer res[0].Finalize()
		defer res[1].Finalize()

		gotI, _ := testutil.FromBuffer(b, res[0])
		gotAcc, _ := testutil.FromBuffer(b, res[1])
		// sum_{k=1..5} 10*k = 150
		if gotI != int32(5) || gotAcc != int32(150) {
			t.Fatalf("While got (i=%v, acc=%v), want (5, 150)", gotI, gotAcc)
		}
	})
}
