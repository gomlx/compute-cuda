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

// TestWhileOptimizationsAndCUDAGraph verifies:
//  1. Pure small If -> Where lowering inside a While body (eliminating OpTypeIf).
//  2. While pass-through state elimination, inter-iteration dead state elimination, and LICM.
//  3. In-arena CUDA Graph capture & replay for While bodies (including dynamic dim-spec
//     constant-size ops like runtimeRange), and safety for growing-shape dynamic loops.
func TestWhileOptimizationsAndCUDAGraph(t *testing.T) {
	b, err := New("notf32")
	if err != nil {
		t.Skipf("CUDA backend unavailable: %v", err)
	}
	defer b.Finalize()

	t.Run("PassThroughDeadStateLICMAndIfToWhere", func(t *testing.T) {
		builder := b.Builder("test_while_opt_licm_if")
		fn := builder.Main()
		must := func(v compute.Value, err error) compute.Value {
			t.Helper()
			if err != nil {
				t.Fatalf("builder op failed: %+v", err)
			}
			return v
		}

		x := must(fn.Parameter("x", shapes.Make(dtypes.Float32, 2, 4), nil))
		w := must(fn.Parameter("w", shapes.Make(dtypes.Float32, 3, 4), nil)) // transposed inside loop (invariant!)
		iter0 := must(fn.Constant([]int64{0}))
		keep0 := must(fn.Constant([]bool{true}))
		acc0 := must(fn.Constant(make([]float32, 6), 2, 3))
		deadCycle0 := must(fn.Constant([]float32{1, 2, 3, 4}, 4))
		limit := must(fn.Constant([]int64{8}))
		stopAt := must(fn.Constant([]int64{5}))
		oneI64 := must(fn.Constant([]int64{1}))
		zeroI64 := must(fn.Constant([]int64{0}))
		oneF32 := must(fn.Constant([]float32{1}))

		// States: [0: iter, 1: keep, 2: acc, 3: passThroughX, 4: passThroughW, 5: deadCycle]
		condFn, _ := fn.Closure()
		cIter := must(condFn.Parameter("i", shapes.Make(dtypes.Int64), nil))
		cKeep := must(condFn.Parameter("k", shapes.Make(dtypes.Bool), nil))
		_ = must(condFn.Parameter("acc", shapes.Make(dtypes.Float32, 2, 3), nil))
		_ = must(condFn.Parameter("px", shapes.Make(dtypes.Float32, 2, 4), nil))
		_ = must(condFn.Parameter("pw", shapes.Make(dtypes.Float32, 3, 4), nil))
		_ = must(condFn.Parameter("dc", shapes.Make(dtypes.Float32, 4), nil))
		cLt := must(condFn.LessThan(cIter, limit))
		cOut := must(condFn.LogicalAnd(cKeep, cLt))
		_ = condFn.Return([]compute.Value{cOut}, nil)

		bodyFn, _ := fn.Closure()
		bIter := must(bodyFn.Parameter("i", shapes.Make(dtypes.Int64), nil))
		_ = must(bodyFn.Parameter("k", shapes.Make(dtypes.Bool), nil))
		bAcc := must(bodyFn.Parameter("acc", shapes.Make(dtypes.Float32, 2, 3), nil))
		bPX := must(bodyFn.Parameter("px", shapes.Make(dtypes.Float32, 2, 4), nil))
		bPW := must(bodyFn.Parameter("pw", shapes.Make(dtypes.Float32, 3, 4), nil))
		bDC := must(bodyFn.Parameter("dc", shapes.Make(dtypes.Float32, 4), nil))

		// Loop-invariant Transpose + DotGeneral over pass-through states: should be hoisted!
		wT := must(bodyFn.Transpose(bPW, 1, 0))
		invProj := must(bodyFn.DotGeneral(bPX, []int{1}, nil, wT, []int{0}, nil, compute.DotGeneralConfig{}))
		nextAcc := must(bodyFn.Add(bAcc, invProj))

		// Dead self-cycle state: should be eliminated completely!
		nextDC := must(bodyFn.Add(bDC, oneF32))

		// Pure small If inside loop body: if (i < 5) { i + 1 } else { 0 } -> lowered to Where!
		pred := must(bodyFn.LessThan(bIter, stopAt))
		tFn, _ := bodyFn.Closure()
		tVal := must(tFn.Add(bIter, oneI64))
		_ = tFn.Return([]compute.Value{tVal}, nil)
		fFn, _ := bodyFn.Closure()
		_ = fFn.Return([]compute.Value{zeroI64}, nil)
		ifOuts, err := bodyFn.If(pred, tFn, fFn)
		if err != nil {
			t.Fatalf("body If: %v", err)
		}
		nextKeep := must(bodyFn.LessThan(ifOuts[0], stopAt))
		nextIter := must(bodyFn.Add(bIter, oneI64))
		_ = bodyFn.Return([]compute.Value{nextIter, nextKeep, nextAcc, bPX, bPW, nextDC}, nil)

		outs, err := fn.While(condFn, bodyFn, iter0, keep0, acc0, x, w, deadCycle0)
		if err != nil {
			t.Fatalf("While: %v", err)
		}
		// Only return acc (slot 2) and pass-through x (slot 3); deadCycle (slot 5) is unused.
		_ = fn.Return([]compute.Value{outs[2], outs[3]}, nil)

		execIface, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer execIface.Finalize()
		exec := execIface.(*Executable)

		// Verify compile-time optimizations fired:
		// 1. Pass-through states (3, 4) and deadCycle (5) eliminated -> 3 live While states (iter, keep, acc).
		var whileNode *irNode
		for _, nd := range exec.mainFn.nodes {
			if nd.opType == compute.OpTypeWhile && nd.parentNode == nil {
				whileNode = nd
				break
			}
		}
		if whileNode == nil {
			t.Fatalf("expected While node in mainFn")
		}
		if len(whileNode.inputs) != 3 {
			t.Fatalf("expected 3 compacted While states (iter, keep, acc), got %d", len(whileNode.inputs))
		}
		// 2. Simple If inside body lowered to Where -> bodyCF is CUDA-Graph capturable with no OpTypeIf.
		bodyCF := exec.compiledMap[whileNode.data.(whileParams).body]
		if !bodyCF.graphCapturable {
			t.Fatalf("expected While bodyCF to be graphCapturable after If->Where lowering")
		}
		for _, nd := range bodyCF.nodes {
			if bodyCF.live[nd.id] && nd.opType == compute.OpTypeIf {
				t.Fatalf("expected OpTypeIf inside While body to be lowered to Where")
			}
			if bodyCF.live[nd.id] && nd.opType == compute.OpTypeDotGeneral {
				t.Fatalf("expected loop-invariant DotGeneral to be hoisted out of While body")
			}
		}

		// Execute multiple times (warming up + exercising in-arena CUDA Graph replay) and verify exact values.
		xData := []float32{1, 2, 3, 4, 5, 6, 7, 8}
		wData := []float32{
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 1,
		}
		bX, _ := b.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, 2, 4))
		bW, _ := b.BufferFromFlatData(0, wData, shapes.Make(dtypes.Float32, 3, 4))
		defer bX.Finalize()
		defer bW.Finalize()

		// Loop runs for i=0,1,2,3,4 (5 iterations; when i=4, ifOuts[0]=5 -> nextKeep=false).
		// Each step adds x @ w^T = [[1, 2, 7], [5, 6, 15]], so 5*proj = [[5, 10, 35], [25, 30, 75]].
		wantAcc := [][]float32{{5, 10, 35}, {25, 30, 75}}
		for run := range 4 {
			res, err := exec.Execute([]compute.Buffer{bX, bW}, nil, 0)
			if err != nil {
				t.Fatalf("Execute run %d: %+v", run, err)
			}
			gotAcc, _ := testutil.FromBuffer(b, res[0])
			gotX, _ := testutil.FromBuffer(b, res[1])
			res[0].Finalize()
			res[1].Finalize()
			if ok, diff := testutil.IsEqual(wantAcc, gotAcc); !ok {
				t.Fatalf("run %d acc mismatch:\n%s", run, diff)
			}
			wantX := [][]float32{{1, 2, 3, 4}, {5, 6, 7, 8}}
			if ok, diff := testutil.IsEqual(wantX, gotX); !ok {
				t.Fatalf("run %d pass-through x mismatch:\n%s", run, diff)
			}
		}
	})

	t.Run("WhileWithGrowingDynamicIotaSafety", func(t *testing.T) {
		// Verify that when a While body contains DynamicIota whose concrete length CHANGES
		// each iteration (length = i + 1), evalClosureHostMeta detects the changing dimSpecKey
		// and NEVER replays a stale-shape CUDA Graph.
		builder := b.Builder("test_while_growing_dyn_iota")
		fn := builder.Main()
		must := func(v compute.Value, err error) compute.Value {
			t.Helper()
			if err != nil {
				t.Fatalf("builder op failed: %+v", err)
			}
			return v
		}

		iter0 := must(fn.Constant([]int64{0}))
		sum0 := must(fn.Constant([]int64{0}))
		limit := must(fn.Constant([]int64{6}))
		one := must(fn.Constant([]int64{1}))

		condFn, _ := fn.Closure()
		ci := must(condFn.Parameter("i", shapes.Make(dtypes.Int64), nil))
		_ = must(condFn.Parameter("s", shapes.Make(dtypes.Int64), nil))
		lt := must(condFn.LessThan(ci, limit))
		_ = condFn.Return([]compute.Value{lt}, nil)

		bodyFn, _ := fn.Closure()
		bi := must(bodyFn.Parameter("i", shapes.Make(dtypes.Int64), nil))
		bs := must(bodyFn.Parameter("s", shapes.Make(dtypes.Int64), nil))
		nextI := must(bodyFn.Add(bi, one))
		// DynamicIota of length (i + 1): values [0..i], sum = i*(i+1)/2.
		iotaVec := must(bodyFn.DynamicIota(dtypes.Int64, 0, compute.DynamicDimensionSpec{Name: "#grow", Value: nextI}))
		stepSum := must(bodyFn.ReduceSum(iotaVec, 0))
		nextS := must(bodyFn.Add(bs, stepSum))
		_ = bodyFn.Return([]compute.Value{nextI, nextS}, nil)

		outs, err := fn.While(condFn, bodyFn, iter0, sum0)
		if err != nil {
			t.Fatalf("While: %v", err)
		}
		_ = fn.Return([]compute.Value{outs[1]}, nil)

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		// sum_{i=0..5} i*(i+1)/2 = 0 + 1 + 3 + 6 + 10 + 15 = 35.
		for run := range 3 {
			res, err := exec.Execute(nil, nil, 0)
			if err != nil {
				t.Fatalf("Execute run %d: %+v", run, err)
			}
			got, _ := testutil.FromBuffer(b, res[0])
			res[0].Finalize()
			if got != int64(35) {
				t.Fatalf("run %d got %v, want 35", run, got)
			}
		}
	})

	t.Run("VaryingShapePassThroughGuardAndGraphSkip", func(t *testing.T) {
		// Verify that:
		//  1. A varying-shape pass-through slot (static init [2] -> dynamic param [dyn_pt],
		//     body.Output == body.Param) is NOT stripped by eliminateWhilePassThroughState.
		//  2. An exact-shape pass-through slot (static [2] -> static [2]) IS still eliminated.
		//  3. hasVaryingShape is set to true and CUDA Graph body capture is skipped.
		builder := b.Builder("test_while_varying_passthrough")
		fn := builder.Main()
		must := func(v compute.Value, err error) compute.Value {
			t.Helper()
			if err != nil {
				t.Fatalf("builder op failed: %+v", err)
			}
			return v
		}

		steps := must(fn.Parameter("steps", shapes.Make(dtypes.Int64), nil))
		initIter := must(fn.Constant([]int64{0}))
		initHist := must(fn.Constant([]int64{10}, 1))
		initVaryingPT := must(fn.Constant([]float32{3, 4}, 2))
		initStaticPT := must(fn.Constant([]float32{1, 2}, 2))

		histParamShape := shapes.MakeDynamic(dtypes.Int64, []int{shapes.DynamicDim}, []string{"hist_len"})
		dynPTShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim}, []string{"dyn_pt"})
		staticPTShape := shapes.Make(dtypes.Float32, 2)

		condFn, _ := fn.Closure()
		cIter := must(condFn.Parameter("i", shapes.Make(dtypes.Int64), nil))
		_ = must(condFn.Parameter("hist", histParamShape, nil))
		_ = must(condFn.Parameter("vpt", dynPTShape, nil))
		_ = must(condFn.Parameter("spt", staticPTShape, nil))
		cKeep := must(condFn.LessThan(cIter, steps))
		_ = condFn.Return([]compute.Value{cKeep}, nil)

		bodyFn, _ := fn.Closure()
		bIter := must(bodyFn.Parameter("i", shapes.Make(dtypes.Int64), nil))
		bHist := must(bodyFn.Parameter("hist", histParamShape, nil))
		bVPT := must(bodyFn.Parameter("vpt", dynPTShape, nil))
		bSPT := must(bodyFn.Parameter("spt", staticPTShape, nil))
		one := must(bodyFn.Constant([]int64{1}))
		nextIter := must(bodyFn.Add(bIter, one))
		elem := must(bodyFn.Reshape(nextIter, 1))
		nextHist := must(bodyFn.Concatenate(0, bHist, elem))
		_ = bodyFn.Return([]compute.Value{nextIter, nextHist, bVPT, bSPT}, nil)

		outs, err := fn.While(condFn, bodyFn, initIter, initHist, initVaryingPT, initStaticPT)
		if err != nil {
			t.Fatalf("While: %+v", err)
		}
		_ = fn.Return([]compute.Value{outs[1], outs[2], outs[3]}, nil)

		execIface, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer execIface.Finalize()
		exec := execIface.(*Executable)

		var whileNode *irNode
		for _, nd := range exec.mainFn.nodes {
			if nd.opType == compute.OpTypeWhile && nd.parentNode == nil {
				whileNode = nd
				break
			}
		}
		if whileNode == nil {
			t.Fatalf("expected While node in mainFn")
		}
		wp := whileNode.data.(whileParams)
		if !wp.hasVaryingShape {
			t.Fatalf("expected hasVaryingShape=true on While node")
		}
		// 4 initial states minus 1 exact-shape pass-through (spt) = 3 remaining states (iter, hist, vpt).
		if len(whileNode.inputs) != 3 {
			t.Fatalf("expected 3 While states (varying pass-through preserved, static pass-through eliminated), got %d", len(whileNode.inputs))
		}

		for _, tc := range []struct {
			steps    int64
			wantHist []int64
		}{
			{0, []int64{10}},
			{1, []int64{10, 1}},
			{4, []int64{10, 1, 2, 3, 4}},
			{4, []int64{10, 1, 2, 3, 4}},
			{4, []int64{10, 1, 2, 3, 4}},
		} {
			bSteps, err := testutil.ToBuffer(b, tc.steps)
			if err != nil {
				t.Fatalf("ToBuffer(steps): %+v", err)
			}
			res, err := exec.Execute([]compute.Buffer{bSteps}, nil, 0)
			_ = bSteps.Finalize()
			if err != nil {
				t.Fatalf("Execute(steps=%d): %+v", tc.steps, err)
			}
			gotHist, _ := testutil.FromBuffer(b, res[0])
			gotVPT, _ := testutil.FromBuffer(b, res[1])
			gotSPT, _ := testutil.FromBuffer(b, res[2])
			for _, rb := range res {
				_ = rb.Finalize()
			}
			if ok, diff := testutil.IsEqual(tc.wantHist, gotHist); !ok {
				t.Fatalf("steps=%d hist mismatch:\n%s", tc.steps, diff)
			}
			if ok, diff := testutil.IsEqual([]float32{3, 4}, gotVPT); !ok {
				t.Fatalf("steps=%d vpt mismatch:\n%s", tc.steps, diff)
			}
			if ok, diff := testutil.IsEqual([]float32{1, 2}, gotSPT); !ok {
				t.Fatalf("steps=%d spt mismatch:\n%s", tc.steps, diff)
			}
		}

		// Verify bodyCF captured per-step CUDA Graph entries after warmup for repeated varying shapes.
		bodyCF := exec.compiledMap[wp.body]
		capturedGraphs := 0
		for _, cmap := range exec.closureGraphCaches {
			if cmap != nil && cmap[bodyCF] != nil {
				for _, ent := range cmap[bodyCF].entries {
					if ent != nil && ent.graphExec != 0 {
						capturedGraphs++
					}
				}
			}
		}
		if capturedGraphs < 4 {
			t.Fatalf("expected >= 4 captured per-step CUDA Graph entries for repeated varying-shape While body, got %d", capturedGraphs)
		}
	})

	t.Run("DynamicSameByteSizeShapeSwapSafety", func(t *testing.T) {
		// Verify that when a dynamic state [d0, d1] swaps dimensions [2, 3] <-> [3, 2]
		// via Transpose + DynamicReshape (preserving the symbolic shape [d0, d1] so
		// hasVaryingShape=false, with identical byteSize), tryRunInArenaWhileLoop checks
		// exact concrete shape equality and never replays a mismatched-shape graph in-arena.
		builder := b.Builder("test_while_same_bytes_swap")
		fn := builder.Main()
		must := func(v compute.Value, err error) compute.Value {
			t.Helper()
			if err != nil {
				t.Fatalf("builder op failed: %+v", err)
			}
			return v
		}

		dyn2D := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim}, []string{"d0", "d1"})
		steps := must(fn.Parameter("steps", shapes.Make(dtypes.Int64), nil))
		initX := must(fn.Parameter("x", dyn2D, nil))
		initIter := must(fn.Constant([]int64{0}))

		condFn, _ := fn.Closure()
		ci := must(condFn.Parameter("i", shapes.Make(dtypes.Int64), nil))
		_ = must(condFn.Parameter("x", dyn2D, nil))
		keep := must(condFn.LessThan(ci, steps))
		_ = condFn.Return([]compute.Value{keep}, nil)

		bodyFn, _ := fn.Closure()
		bi := must(bodyFn.Parameter("i", shapes.Make(dtypes.Int64), nil))
		bx := must(bodyFn.Parameter("x", dyn2D, nil))
		oneI64 := must(bodyFn.Constant([]int64{1}))
		nextI := must(bodyFn.Add(bi, oneI64))
		dim0 := must(bodyFn.DynamicDimensionSize(bx, 0))
		dim1 := must(bodyFn.DynamicDimensionSize(bx, 1))
		transposed := must(bodyFn.Transpose(bx, 1, 0))
		nextX := must(bodyFn.DynamicReshape(transposed,
			compute.DynamicDimensionSpec{Name: "d0", Value: dim1},
			compute.DynamicDimensionSpec{Name: "d1", Value: dim0},
		))
		_ = bodyFn.Return([]compute.Value{nextI, nextX}, nil)

		outs, err := fn.While(condFn, bodyFn, initIter, initX)
		if err != nil {
			t.Fatalf("While: %+v", err)
		}
		_ = fn.Return([]compute.Value{outs[1]}, nil)

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		inData := []float32{1, 2, 3, 4, 5, 6}
		inBuf, err := b.BufferFromFlatData(0, inData, shapes.Make(dtypes.Float32, 2, 3))
		if err != nil {
			t.Fatalf("BufferFromFlatData: %+v", err)
		}
		defer inBuf.Finalize()

		wantEven := [][]float32{{1, 2, 3}, {4, 5, 6}}
		wantOdd := [][]float32{{1, 4}, {2, 5}, {3, 6}}
		for _, stepsVal := range []int64{5, 6, 7, 8} {
			bSteps, err := testutil.ToBuffer(b, stepsVal)
			if err != nil {
				t.Fatalf("ToBuffer(steps): %+v", err)
			}
			res, err := exec.Execute([]compute.Buffer{bSteps, inBuf}, nil, 0)
			_ = bSteps.Finalize()
			if err != nil {
				t.Fatalf("Execute(steps=%d): %+v", stepsVal, err)
			}
			got, _ := testutil.FromBuffer(b, res[0])
			_ = res[0].Finalize()
			want := wantEven
			if stepsVal%2 == 1 {
				want = wantOdd
			}
			if ok, diff := testutil.IsEqual(want, got); !ok {
				t.Fatalf("steps=%d mismatch:\n%s", stepsVal, diff)
			}
		}
	})
}

// TestVaryingShapeWhileCUDAGraphAndPrefix exercises:
//  1. Pre-While encoder prefix CUDA Graph capture (including a hostOnly dim crossing splitStep),
//  2. Varying-shape While body CUDA Graph capture with self-packed arena outputs,
//  3. In-arena varying-shape While replay across multiple Execute() calls and dynamic batch sizes,
//  4. Captured max-trip-count scalar bound + boolean continuation flag fast-path condition.
func TestVaryingShapeWhileCUDAGraphAndPrefix(t *testing.T) {
	b := newInternalBackendOrSkip(t, "")
	defer b.Finalize()

	builder := b.Builder("varying_while_prefix_graph")
	fn := builder.Main()
	must := func(v compute.Value, err error) compute.Value {
		t.Helper()
		if err != nil {
			t.Fatalf("builder error: %+v", err)
		}
		return v
	}

	dynIn := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 16}, []string{"B", ""})
	x := must(fn.Parameter("x", dynIn, nil))
	w := must(fn.Parameter("w", shapes.Make(dtypes.Float32, 16, 16), nil))
	maxSteps := must(fn.Parameter("max_steps", shapes.Make(dtypes.Int64), nil))

	// Build a >= 20 GPU-op encoder prefix so analyzeCUDAGraphEligibility enables prefixCF.
	enc := x
	stepScale := must(fn.Constant([]float32{0.1}))
	for range 18 {
		d := must(fn.DotGeneral(enc, []int{1}, nil, w, []int{0}, nil, compute.DotGeneralConfig{}))
		enc = must(fn.Add(enc, must(fn.Mul(d, stepScale))))
	}
	// Host-only dynamic dimension that crosses splitStep and is used after While.
	batchDim := must(fn.DynamicDimensionSize(x, 0))

	// Initial empty growing state: [B, 0, 16] (zero-size on iteration 0, growing by +1 each step).
	zeroF := must(fn.Constant([]float32{0}))
	zeroDim := must(fn.Constant([]int64{0}))
	initCache := must(fn.DynamicBroadcastInDim(zeroF, []int{},
		compute.DynamicDimensionSpec{Name: "B", Value: batchDim},
		compute.DynamicDimensionSpec{Name: "T", Value: zeroDim},
		compute.DynamicDimensionSpec{Static: 16},
	))
	initIter := must(fn.Constant([]int64{0}))
	initKeep := must(fn.Constant([]bool{true}))

	dynCache := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim, 16}, []string{"B", "T", ""})

	condFn, _ := fn.Closure()
	ci := must(condFn.Parameter("i", shapes.Make(dtypes.Int64), nil))
	ckeep := must(condFn.Parameter("keep", shapes.Make(dtypes.Bool), nil))
	_ = must(condFn.Parameter("cache", dynCache, nil))
	underLim := must(condFn.LessThan(ci, maxSteps))
	condOut := must(condFn.LogicalAnd(ckeep, underLim))
	_ = condFn.Return([]compute.Value{condOut}, nil)

	bodyFn, _ := fn.Closure()
	bi := must(bodyFn.Parameter("i", shapes.Make(dtypes.Int64), nil))
	_ = must(bodyFn.Parameter("keep", shapes.Make(dtypes.Bool), nil))
	bcache := must(bodyFn.Parameter("cache", dynCache, nil))
	oneI64 := must(bodyFn.Constant([]int64{1}))
	nextI := must(bodyFn.Add(bi, oneI64))
	// Stop at iteration 4 via boolean flag (or earlier via maxSteps).
	stopAt := must(bodyFn.Constant([]int64{4}))
	nextKeep := must(bodyFn.LessThan(nextI, stopAt))

	// Append a [B, 1, 16] slice derived from captured encoder output + weight parameter.
	bDimBody := must(bodyFn.DynamicDimensionSize(enc, 0))
	stepToken := must(bodyFn.DotGeneral(enc, []int{1}, nil, w, []int{0}, nil, compute.DotGeneralConfig{}))
	stepToken3D := must(bodyFn.DynamicReshape(stepToken,
		compute.DynamicDimensionSpec{Name: "B", Value: bDimBody},
		compute.DynamicDimensionSpec{Static: 1},
		compute.DynamicDimensionSpec{Static: 16},
	))
	nextCache := must(bodyFn.Concatenate(1, bcache, stepToken3D))
	_ = bodyFn.Return([]compute.Value{nextI, nextKeep, nextCache}, nil)

	outs, err := fn.While(condFn, bodyFn, initIter, initKeep, initCache)
	if err != nil {
		t.Fatalf("While: %+v", err)
	}
	// Reshape final cache using host-only batchDim crossing splitStep: [B, 4*16].
	finalFlat := must(fn.DynamicReshape(outs[2],
		compute.DynamicDimensionSpec{Name: "B", Value: batchDim},
		compute.DynamicDimensionSpec{Static: 64},
	))
	_ = fn.Return([]compute.Value{outs[0], finalFlat}, nil)

	execRaw, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	exec := execRaw.(*Executable)
	defer exec.Finalize()

	if exec.mainFn.prefixCF == nil {
		t.Fatalf("expected pre-While encoder prefixCF to be enabled")
	}

	// Identity weight matrix so every step multiplies by I and enc = (1.5)^18 * x.
	wData := make([]float32, 16*16)
	for i := range 16 {
		wData[i*16+i] = 1.0
	}
	wBuf, err := b.BufferFromFlatData(0, wData, shapes.Make(dtypes.Float32, 16, 16))
	if err != nil {
		t.Fatalf("BufferFromFlatData(w): %+v", err)
	}
	defer wBuf.Finalize()

	maxStepsBuf, err := testutil.ToBuffer(b, int64(10))
	if err != nil {
		t.Fatalf("ToBuffer(maxSteps): %+v", err)
	}
	defer maxStepsBuf.Finalize()

	scale := float32(1.0)
	for range 18 {
		scale *= 1.1
	}

	// Run 4 iterations at B=1 (warmup -> capture -> in-arena varying replay x2) and 4 at B=2
	// using fresh input buffers each call to exercise adaptive input staging too.
	for _, batch := range []int{1, 2} {
		for call := range 4 {
			xData := make([]float32, batch*16)
			for i := range xData {
				xData[i] = float32(call+1) * 0.01 * float32(i+1)
			}
			xBuf, err := b.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, batch, 16))
			if err != nil {
				t.Fatalf("BufferFromFlatData(x): %+v", err)
			}
			res, err := exec.Execute([]compute.Buffer{xBuf, wBuf, maxStepsBuf}, nil, 0)
			_ = xBuf.Finalize()
			if err != nil {
				t.Fatalf("Execute(B=%d, call=%d): %+v", batch, call, err)
			}
			gotIter, _ := testutil.FromBuffer(b, res[0])
			_ = res[0].Finalize()
			if gotIter.(int64) != 4 {
				t.Fatalf("B=%d call=%d: got iter=%v, want 4", batch, call, gotIter)
			}
			gotFlat := make([]float32, batch*64)
			_ = res[1].ToFlatData(gotFlat)
			_ = res[1].Finalize()
			for bi := range batch {
				for step := range 4 {
					for c := range 16 {
						want := xData[bi*16+c] * scale
						got := gotFlat[bi*64+step*16+c]
						absWant := want
						if absWant < 0 {
							absWant = -absWant
						}
						tol := float32(5e-3)*absWant + 1e-3
						if diff := got - want; diff < -tol || diff > tol {
							t.Fatalf("B=%d call=%d [%d,%d,%d]: got=%v want=%v (tol=%v)", batch, call, bi, step, c, got, want, tol)
						}
					}
				}
			}
		}
	}
}
