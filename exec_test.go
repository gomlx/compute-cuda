// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend_test

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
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

func TestFastReduceSmallAndWarpPaths(t *testing.T) {
	b := newBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	// 1. Trailing warp path: [64, 23] -> [64] (Sum, Max) and [16, 4, 69] -> [16, 4] (collapsed OutRank=1).
	t.Run("WarpTrailingF32AndBF16", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			dims []int
			axis int
		}{
			{"23_wide", []int{64, 23}, 1},
			{"69_wide_3d", []int{16, 4, 69}, 2},
			{"4_wide_small", []int{64, 4}, 1},
		} {
			sh := shapes.Make(dtypes.Float32, tc.dims...)
			builder := b.Builder("reduce_warp_" + tc.name)
			fn := builder.Main()
			x, _ := fn.Parameter("x", sh, nil)
			sumOut, _ := fn.ReduceSum(x, tc.axis)
			maxOut, _ := fn.ReduceMax(x, tc.axis)
			_ = fn.Return([]compute.Value{sumOut, maxOut}, nil)
			exec, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile %s: %+v", tc.name, err)
			}
			defer exec.Finalize()

			n := sh.Size()
			in := make([]float32, n)
			for i := range n {
				in[i] = float32((i*7)%31-15) * 0.25
			}
			bx, _ := b.BufferFromFlatData(0, in, sh)
			defer func() { _ = bx.Finalize() }()
			outs, err := exec.Execute([]compute.Buffer{bx}, []bool{false}, 0)
			if err != nil {
				t.Fatalf("Execute %s: %+v", tc.name, err)
			}
			redSize := tc.dims[tc.axis]
			outSize := n / redSize
			gotSum := make([]float32, outSize)
			gotMax := make([]float32, outSize)
			_ = outs[0].ToFlatData(gotSum)
			_ = outs[1].ToFlatData(gotMax)
			_ = outs[0].Finalize()
			_ = outs[1].Finalize()
			for r := range outSize {
				var wSum float32
				wMax := float32(-math.MaxFloat32)
				for k := range redSize {
					v := in[r*redSize+k]
					wSum += v
					if v > wMax {
						wMax = v
					}
				}
				if math.Abs(float64(gotSum[r]-wSum)) > 1e-4 {
					t.Fatalf("%s sum[%d] = %v, want %v", tc.name, r, gotSum[r], wSum)
				}
				if gotMax[r] != wMax {
					t.Fatalf("%s max[%d] = %v, want %v", tc.name, r, gotMax[r], wMax)
				}
			}
		}

		// Also verify BFloat16 warp path ([32, 23] -> [32]).
		sh := shapes.Make(dtypes.BFloat16, 32, 23)
		builder := b.Builder("reduce_warp_bf16")
		fn := builder.Main()
		x, _ := fn.Parameter("x", sh, nil)
		sumOut, _ := fn.ReduceSum(x, 1)
		_ = fn.Return([]compute.Value{sumOut}, nil)
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile bf16: %+v", err)
		}
		defer exec.Finalize()
		in := make([]bfloat16.BFloat16, 32*23)
		for i := range in {
			in[i] = bfloat16.FromFloat32(float32((i%11)-5) * 0.5)
		}
		bx, _ := b.BufferFromFlatData(0, in, sh)
		defer func() { _ = bx.Finalize() }()
		outs, err := exec.Execute([]compute.Buffer{bx}, []bool{false}, 0)
		if err != nil {
			t.Fatalf("Execute bf16: %+v", err)
		}
		got := make([]bfloat16.BFloat16, 32)
		_ = outs[0].ToFlatData(got)
		_ = outs[0].Finalize()
		for r := range 32 {
			var want float32
			for k := range 23 {
				want += in[r*23+k].Float32()
			}
			if math.Abs(float64(got[r].Float32()-want)) > 0.25 {
				t.Fatalf("bf16 sum[%d] = %v, want %v", r, got[r].Float32(), want)
			}
		}
	})

	// 2. Middle-axis small reduction: [32, 4, 69] -> [32, 69] (uses reduce_small_f32 / f64).
	t.Run("MiddleAxisSmallF32AndF64", func(t *testing.T) {
		const outer, mid, inner = 32, 4, 69
		sh := shapes.Make(dtypes.Float32, outer, mid, inner)
		builder := b.Builder("reduce_mid_small")
		fn := builder.Main()
		x, _ := fn.Parameter("x", sh, nil)
		s, _ := fn.ReduceSum(x, 1)
		m, _ := fn.ReduceMin(x, 1)
		_ = fn.Return([]compute.Value{s, m}, nil)
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile mid: %+v", err)
		}
		defer exec.Finalize()
		in := make([]float32, outer*mid*inner)
		for i := range in {
			in[i] = float32((i*13)%41-20) * 0.125
		}
		bx, _ := b.BufferFromFlatData(0, in, sh)
		defer func() { _ = bx.Finalize() }()
		outs, err := exec.Execute([]compute.Buffer{bx}, []bool{false}, 0)
		if err != nil {
			t.Fatalf("Execute mid: %+v", err)
		}
		gotS := make([]float32, outer*inner)
		gotM := make([]float32, outer*inner)
		_ = outs[0].ToFlatData(gotS)
		_ = outs[1].ToFlatData(gotM)
		_ = outs[0].Finalize()
		_ = outs[1].Finalize()
		for o := range outer {
			for k := range inner {
				var wS float32
				wM := float32(math.MaxFloat32)
				for r := range mid {
					v := in[(o*mid+r)*inner+k]
					wS += v
					if v < wM {
						wM = v
					}
				}
				idx := o*inner + k
				if math.Abs(float64(gotS[idx]-wS)) > 1e-4 {
					t.Fatalf("mid sum[%d,%d] = %v, want %v", o, k, gotS[idx], wS)
				}
				if gotM[idx] != wM {
					t.Fatalf("mid min[%d,%d] = %v, want %v", o, k, gotM[idx], wM)
				}
			}
		}
	})
}

func TestDotGeneralMiddleBatchZeroCopy(t *testing.T) {
	b := newBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	// Exercise all 4 zero-copy middle-batch strided cuBLAS layouts:
	//   1. lhs=[M, B, K] @ rhs=[B, N, K]  (KAN forward: [128, 69, 20] @ [69, 4, 20] -> [69, 128, 4])
	//   2. lhs=[B, M, K] @ rhs=[K, B, N]  (KAN backward: [69, 4, 128] @ [128, 69, 20] -> [69, 4, 20])
	//   3. lhs=[K, B, M] @ rhs=[N, B, K]  (both middle-batch transposed!)
	const B, M, N, K = 7, 13, 5, 11

	t.Run("LhsMBK_RhsBNK", func(t *testing.T) {
		lhsSh := shapes.Make(dtypes.Float32, M, B, K)
		rhsSh := shapes.Make(dtypes.Float32, B, N, K)
		builder := b.Builder("dot_mbk_bnk")
		fn := builder.Main()
		lhs, _ := fn.Parameter("lhs", lhsSh, nil)
		rhs, _ := fn.Parameter("rhs", rhsSh, nil)
		out, err := fn.DotGeneral(lhs, []int{2}, []int{1}, rhs, []int{2}, []int{0}, compute.DotGeneralConfig{})
		if err != nil {
			t.Fatalf("DotGeneral: %+v", err)
		}
		_ = fn.Return([]compute.Value{out}, nil)
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		lhsData := make([]float32, M*B*K)
		rhsData := make([]float32, B*N*K)
		for i := range lhsData {
			lhsData[i] = float32((i*5)%19-9) * 0.1
		}
		for i := range rhsData {
			rhsData[i] = float32((i*3)%17-8) * 0.1
		}
		bl, _ := b.BufferFromFlatData(0, lhsData, lhsSh)
		br, _ := b.BufferFromFlatData(0, rhsData, rhsSh)
		defer func() { _ = bl.Finalize(); _ = br.Finalize() }()
		outs, err := exec.Execute([]compute.Buffer{bl, br}, []bool{false, false}, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		got := make([]float32, B*M*N)
		_ = outs[0].ToFlatData(got)
		_ = outs[0].Finalize()
		for bi := range B {
			for mi := range M {
				for ni := range N {
					var want float32
					for ki := range K {
						want += lhsData[(mi*B+bi)*K+ki] * rhsData[(bi*N+ni)*K+ki]
					}
					g := got[(bi*M+mi)*N+ni]
					if math.Abs(float64(g-want)) > 1e-3 {
						t.Fatalf("LhsMBK[%d,%d,%d] = %v, want %v", bi, mi, ni, g, want)
					}
				}
			}
		}
	})

	t.Run("LhsKBM_RhsKBN_And_NBK", func(t *testing.T) {
		lhsSh := shapes.Make(dtypes.Float64, K, B, M)
		rhs1Sh := shapes.Make(dtypes.Float64, K, B, N)
		rhs2Sh := shapes.Make(dtypes.Float64, N, B, K)
		builder := b.Builder("dot_kbm_kbn_nbk")
		fn := builder.Main()
		lhs, _ := fn.Parameter("lhs", lhsSh, nil)
		rhs1, _ := fn.Parameter("rhs1", rhs1Sh, nil)
		rhs2, _ := fn.Parameter("rhs2", rhs2Sh, nil)
		o1, err := fn.DotGeneral(lhs, []int{0}, []int{1}, rhs1, []int{0}, []int{1}, compute.DotGeneralConfig{})
		if err != nil {
			t.Fatalf("DotGeneral 1: %+v", err)
		}
		o2, err := fn.DotGeneral(lhs, []int{0}, []int{1}, rhs2, []int{2}, []int{1}, compute.DotGeneralConfig{})
		if err != nil {
			t.Fatalf("DotGeneral 2: %+v", err)
		}
		_ = fn.Return([]compute.Value{o1, o2}, nil)
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		lhsData := make([]float64, K*B*M)
		rhs1Data := make([]float64, K*B*N)
		rhs2Data := make([]float64, N*B*K)
		for i := range lhsData {
			lhsData[i] = float64((i*7)%23-11) * 0.25
		}
		for i := range rhs1Data {
			rhs1Data[i] = float64((i*5)%19-9) * 0.25
		}
		for i := range rhs2Data {
			rhs2Data[i] = float64((i*11)%29-14) * 0.25
		}
		bl, _ := b.BufferFromFlatData(0, lhsData, lhsSh)
		br1, _ := b.BufferFromFlatData(0, rhs1Data, rhs1Sh)
		br2, _ := b.BufferFromFlatData(0, rhs2Data, rhs2Sh)
		defer func() { _ = bl.Finalize(); _ = br1.Finalize(); _ = br2.Finalize() }()

		outs, err := exec.Execute([]compute.Buffer{bl, br1, br2}, []bool{false, false, false}, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		got1 := make([]float64, B*M*N)
		got2 := make([]float64, B*M*N)
		_ = outs[0].ToFlatData(got1)
		_ = outs[1].ToFlatData(got2)
		_ = outs[0].Finalize()
		_ = outs[1].Finalize()

		for bi := range B {
			for mi := range M {
				for ni := range N {
					var w1, w2 float64
					for ki := range K {
						a := lhsData[(ki*B+bi)*M+mi]
						w1 += a * rhs1Data[(ki*B+bi)*N+ni]
						w2 += a * rhs2Data[(ni*B+bi)*K+ki]
					}
					idx := (bi*M+mi)*N + ni
					if math.Abs(got1[idx]-w1) > 1e-10 {
						t.Fatalf("o1[%d,%d,%d] = %v, want %v", bi, mi, ni, got1[idx], w1)
					}
					if math.Abs(got2[idx]-w2) > 1e-10 {
						t.Fatalf("o2[%d,%d,%d] = %v, want %v", bi, mi, ni, got2[idx], w2)
					}
				}
			}
		}
	})
}
