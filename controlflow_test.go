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

// TestMultiOutputDeadProjectionsSurviveLayoutAndConvAffinePasses verifies that
// convertNCHWToNHWCPass (layout_opt.go) and foldConvAffinePass (conv_affine_opt.go)
// preserve exact multiOutputs slot indices (and non-nil entries) when a live
// multi-output op (such as While) has dead/unused earlier projection outputs.
func TestMultiOutputDeadProjectionsSurviveLayoutAndConvAffinePasses(t *testing.T) {
	b, err := New("notf32")
	if err != nil {
		t.Skipf("CUDA backend unavailable: %v", err)
	}
	defer b.Finalize()

	nchwAxes := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 1, InputSpatial: []int{2, 3},
		KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2, 3},
		OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2, 3},
	}

	runCase := func(t *testing.T, numConvs int, withAffine bool) {
		must := func(v compute.Value, err error) compute.Value {
			t.Helper()
			if err != nil {
				t.Fatalf("builder op failed: %+v", err)
			}
			return v
		}
		builder := b.Builder("test_multioutput_dead_projs")
		fn := builder.Main()
		const C = 4
		x := must(fn.Parameter("x", shapes.Make(dtypes.Float32, 1, C, 4, 4), nil))

		// Identity 1x1 conv weights (C, C, 1, 1) as constant.
		wData := make([]float32, C*C)
		for i := range C {
			wData[i*C+i] = 1
		}
		w := must(fn.Constant(wData, C, C, 1, 1))
		scale := must(fn.Constant([]float32{1, 1, 1, 1}, 1, C, 1, 1))
		bias := must(fn.Constant([]float32{0.5, 0.5, 0.5, 0.5}, 1, C, 1, 1))

		cur := x
		for range numConvs {
			cur = must(fn.ConvGeneral(cur, w, nchwAxes, []int{1, 1}, nil, nil, nil, 1, 1))
			if withAffine {
				cur = must(fn.Mul(cur, scale))
				cur = must(fn.Add(cur, bias))
			}
		}
		// Reduce spatial dims -> [1, C]
		feat := must(fn.ReduceSum(cur, 2, 3))

		// While loop with 3 outputs: (Int64) iter [DEAD], (Bool) keep [DEAD], (Float32)[1, C] acc [LIVE].
		iter0 := must(fn.Constant([]int64{0}))
		keep0 := must(fn.Constant([]bool{true}))
		limit := must(fn.Constant([]int64{3}))
		oneI64 := must(fn.Constant([]int64{1}))

		condFn, err := fn.Closure()
		if err != nil {
			t.Fatalf("cond closure: %v", err)
		}
		cIter := must(condFn.Parameter("i", shapes.Make(dtypes.Int64), nil))
		cKeep := must(condFn.Parameter("keep", shapes.Make(dtypes.Bool), nil))
		_ = must(condFn.Parameter("acc", shapes.Make(dtypes.Float32, 1, C), nil))
		cLt := must(condFn.LessThan(cIter, limit))
		cOut := must(condFn.LogicalAnd(cKeep, cLt))
		if err := condFn.Return([]compute.Value{cOut}, nil); err != nil {
			t.Fatalf("cond return: %v", err)
		}

		bodyFn, err := fn.Closure()
		if err != nil {
			t.Fatalf("body closure: %v", err)
		}
		bIter := must(bodyFn.Parameter("i", shapes.Make(dtypes.Int64), nil))
		bKeep := must(bodyFn.Parameter("keep", shapes.Make(dtypes.Bool), nil))
		bAcc := must(bodyFn.Parameter("acc", shapes.Make(dtypes.Float32, 1, C), nil))
		nextIter := must(bodyFn.Add(bIter, oneI64))
		nextAcc := must(bodyFn.Add(bAcc, feat))
		if err := bodyFn.Return([]compute.Value{nextIter, bKeep, nextAcc}, nil); err != nil {
			t.Fatalf("body return: %v", err)
		}

		whileOuts, err := fn.While(condFn, bodyFn, iter0, keep0, feat)
		if err != nil {
			t.Fatalf("While failed: %v", err)
		}
		// Only consume whileOuts[2]; whileOuts[0] (Int64) and whileOuts[1] (Bool) are dead!
		// Gather along axis 1 to also exercise Gather shape validation on the projection output.
		idx := must(fn.Constant([]int64{0, 2}, 2, 1))
		gathered := must(fn.Gather(whileOuts[2], idx, 1, []int{0}, []int{1}, []int{1}, []int{1, 1}, true))
		if err := fn.Return([]compute.Value{gathered}, nil); err != nil {
			t.Fatalf("Return: %v", err)
		}

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		inData := make([]float32, C*16)
		for i := range inData {
			inData[i] = 1
		}
		inBuf, err := b.BufferFromFlatData(0, inData, shapes.Make(dtypes.Float32, 1, C, 4, 4))
		if err != nil {
			t.Fatalf("BufferFromFlatData: %v", err)
		}
		defer inBuf.Finalize()

		outs, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		defer outs[0].Finalize()

		gotAny, err := testutil.FromBuffer(b, outs[0])
		if err != nil {
			t.Fatalf("FromBuffer: %v", err)
		}
		got := gotAny.([][]float32)[0]
		// Each spatial pixel starts at 1, adds 0.5 per conv when withAffine=true;
		// ReduceSum over 16 pixels gives feat = 16*(1 + 0.5*numConvs);
		// While runs 3 iterations starting from acc=feat -> final acc = 4*feat.
		perPixel := float32(1)
		if withAffine {
			perPixel += 0.5 * float32(numConvs)
		}
		wantVal := 4 * 16 * perPixel
		for i, v := range got {
			if v != wantVal {
				t.Fatalf("got[%d] = %g, want %g", i, v, wantVal)
			}
		}
	}

	t.Run("LayoutOptOnly", func(t *testing.T) {
		runCase(t, 4, false)
	})
	t.Run("ConvAffineOptOnly", func(t *testing.T) {
		runCase(t, 1, true)
	})
	t.Run("LayoutOptAndConvAffineOpt", func(t *testing.T) {
		runCase(t, 4, true)
	})
}
