// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

func TestFusedDenseVJPAndSwiGLUVJP(t *testing.T) {
	b, err := New("")
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer b.Finalize()

	t.Run("FusedDenseVJP_Relu_WithBias", func(t *testing.T) {
		x := [][]float32{{1, 2}, {3, -1}}
		w := [][]float32{{1, -2, 0.5}, {0.5, 1, -1}}
		bias := []float32{0.1, -0.2, 0.3}
		dOut := [][]float32{{1, 2, -1}, {0.5, -1, 2}}

		// Forward: z = x @ w + bias = [[2.1, -0.2, -1.2], [2.6, -7.2, 2.8]]
		// y = relu(z) = [[2.1, 0, 0], [2.6, 0, 2.8]]
		// dZ = [[1, 0, 0], [0.5, 0, 2]]
		outs, err := testutil.Exec(b, []any{x, w, bias, dOut}, func(f compute.Function, p []compute.Value) ([]compute.Value, error) {
			cfg := compute.DenseConfig{
				Activation:   compute.ActivationConfig{Type: compute.ActivationRelu},
				WeightLayout: compute.DenseLayoutInputOutputs,
			}
			y, err := f.FusedDense(p[0], p[1], p[2], cfg)
			if err != nil {
				return nil, err
			}
			dx, dw, db, err := f.FusedDenseVJP(p[0], p[1], p[2], y, p[3], cfg)
			if err != nil {
				return nil, err
			}
			return []compute.Value{dx, dw, db}, nil
		})
		if err != nil {
			t.Fatalf("FusedDenseVJP failed: %+v", err)
		}
		// dx = dZ @ w^T = [[1, 0.5], [1.5, -1.75]]
		wantDX := [][]float32{{1, 0.5}, {1.5, -1.75}}
		// dW = x^T @ dZ = [[2.5, 0, 6], [1.5, 0, -2]]
		wantDW := [][]float32{{2.5, 0, 6}, {1.5, 0, -2}}
		wantDB := []float32{1.5, 0, 2}
		if ok, diff := testutil.IsInDelta(wantDX, outs[0], 1e-4); !ok {
			t.Errorf("dx mismatch:\n%s", diff)
		}
		if ok, diff := testutil.IsInDelta(wantDW, outs[1], 1e-4); !ok {
			t.Errorf("dW mismatch:\n%s", diff)
		}
		if ok, diff := testutil.IsInDelta(wantDB, outs[2], 1e-4); !ok {
			t.Errorf("dBias mismatch:\n%s", diff)
		}
	})

	t.Run("FusedDenseVJP_OutputsInput_NoBias", func(t *testing.T) {
		x := [][]float32{{1, 2}, {3, 4}}
		wT := [][]float32{{1, 0.5}, {-2, 1}} // [N=2, K=2]
		dOut := [][]float32{{2, -1}, {0.5, 3}}

		outs, err := testutil.Exec(b, []any{x, wT, dOut}, func(f compute.Function, p []compute.Value) ([]compute.Value, error) {
			cfg := compute.DenseConfig{
				Activation:   compute.ActivationConfig{Type: compute.ActivationNone},
				WeightLayout: compute.DenseLayoutOutputsInput,
			}
			y, err := f.FusedDense(p[0], p[1], nil, cfg)
			if err != nil {
				return nil, err
			}
			dx, dw, db, err := f.FusedDenseVJP(p[0], p[1], nil, y, p[2], cfg)
			if err != nil {
				return nil, err
			}
			if db != nil {
				t.Errorf("expected nil dBias when bias is nil")
			}
			return []compute.Value{dx, dw}, nil
		})
		if err != nil {
			t.Fatalf("FusedDenseVJP OutputsInput failed: %+v", err)
		}
		// dx = dOut @ wT = [[4, 0], [-5.5, 3.25]]
		wantDX := [][]float32{{4, 0}, {-5.5, 3.25}}
		// dW = dOut^T @ x = [[3.5, 6], [8, 10]]
		wantDW := [][]float32{{3.5, 6}, {8, 10}}
		if ok, diff := testutil.IsInDelta(wantDX, outs[0], 1e-4); !ok {
			t.Errorf("dx mismatch:\n%s", diff)
		}
		if ok, diff := testutil.IsInDelta(wantDW, outs[1], 1e-4); !ok {
			t.Errorf("dW mismatch:\n%s", diff)
		}
	})

	t.Run("SwiGLUVJP", func(t *testing.T) {
		x := [][]float32{{1.0, -0.5, 2.0, 3.0}}
		dOut := [][]float32{{0.5, -1.5}}
		got, err := testutil.Exec1(b, []any{x, dOut}, func(f compute.Function, p []compute.Value) (compute.Value, error) {
			return f.FusedActivationVJP(nil, p[0], p[1], compute.ActivationConfig{Type: compute.ActivationSwiGLU})
		})
		if err != nil {
			t.Fatalf("SwiGLU VJP failed: %+v", err)
		}
		sig := func(v float64) float64 { return 1.0 / (1.0 + math.Exp(-v)) }
		s0, s1 := sig(1.0), sig(-0.5)
		sw0, sw1 := 1.0*s0, -0.5*s1
		dsw0, dsw1 := s0+sw0*(1-s0), s1+sw1*(1-s1)
		want := [][]float32{{
			float32(0.5 * 2.0 * dsw0),
			float32(-1.5 * 3.0 * dsw1),
			float32(0.5 * sw0),
			float32(-1.5 * sw1),
		}}
		if ok, diff := testutil.IsInDelta(want, got, 1e-5); !ok {
			t.Errorf("SwiGLU VJP mismatch:\n%s", diff)
		}
	})

	t.Run("FusedTopK_LargeK", func(t *testing.T) {
		const n, k = 100, 70
		in := make([]float32, n)
		for i := range n {
			in[i] = float32(i)
		}
		vals, idxs, err := testutil.Exec2(b, []any{in}, func(f compute.Function, p []compute.Value) (compute.Value, compute.Value, error) {
			return f.FusedTopK(p[0], k, compute.FusedTopKConfig{Axis: 0})
		})
		if err != nil {
			t.Fatalf("FusedTopK large k failed: %+v", err)
		}
		gotVals := vals.([]float32)
		gotIdxs := idxs.([]int32)
		for i := range k {
			wantV := float32(n - 1 - i)
			wantI := int32(n - 1 - i)
			if gotVals[i] != wantV || gotIdxs[i] != wantI {
				t.Fatalf("at %d: got (%v, %d), want (%v, %d)", i, gotVals[i], gotIdxs[i], wantV, wantI)
			}
		}
	})
}

// TestFusedSoftmaxAndLayerNormDeterminism is a regression test for shared-memory WAR
// synchronization races in multi-warp block reductions (e.g., SegFormer [16384, 256] softmax
// and large-outer LayerNorm forward/VJP kernels).
func TestFusedSoftmaxAndLayerNormDeterminism(t *testing.T) {
	b, err := New("")
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer b.Finalize()

	t.Run("FusedSoftmax_16384x256", func(t *testing.T) {
		const rows, cols = 16384, 256
		rng := rand.New(rand.NewSource(123))
		in := make([]float32, rows*cols)
		for i := range in {
			in[i] = float32(rng.NormFloat64() * 2.0)
		}

		shape := shapes.Make(dtypes.Float32, rows, cols)
		builder := b.Builder("softmax_det")
		fn := builder.Main()
		x, err := fn.Parameter("x", shape, nil)
		if err != nil {
			t.Fatalf("Parameter failed: %+v", err)
		}
		y, err := fn.FusedSoftmax(x, 1)
		if err != nil {
			t.Fatalf("FusedSoftmax failed: %+v", err)
		}
		if err := fn.Return([]compute.Value{y}, nil); err != nil {
			t.Fatalf("Return failed: %+v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile failed: %+v", err)
		}
		defer exec.Finalize()

		inBuf, err := b.BufferFromFlatData(0, in, shape)
		if err != nil {
			t.Fatalf("BufferFromFlatData failed: %+v", err)
		}
		defer inBuf.Finalize()

		run := func() []float32 {
			outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
			if err != nil {
				t.Fatalf("Execute failed: %+v", err)
			}
			defer outs[0].Finalize()
			got := make([]float32, rows*cols)
			if err := outs[0].ToFlatData(got); err != nil {
				t.Fatalf("ToFlatData failed: %+v", err)
			}
			return got
		}

		got1 := run()
		got2 := run()
		if !slices.Equal(got1, got2) {
			t.Fatalf("FusedSoftmax is non-deterministic across runs")
		}

		// Verify against CPU reference across all rows.
		var maxDiff float64
		for r := range rows {
			base := r * cols
			rowMax := float64(in[base])
			for c := 1; c < cols; c++ {
				if v := float64(in[base+c]); v > rowMax {
					rowMax = v
				}
			}
			var sum float64
			for c := range cols {
				sum += math.Exp(float64(in[base+c]) - rowMax)
			}
			for c := range cols {
				want := math.Exp(float64(in[base+c])-rowMax) / sum
				if d := math.Abs(float64(got1[base+c]) - want); d > maxDiff {
					maxDiff = d
				}
			}
		}
		if maxDiff > 1e-6 {
			t.Fatalf("FusedSoftmax maxDiff=%g exceeds 1e-6", maxDiff)
		}
	})

	for _, tc := range []struct {
		name     string
		rows     int
		normSize int
	}{
		{name: "LayerNorm_General_4096x257", rows: 4096, normSize: 257},
		{name: "LayerNorm_BlockVec_4096x512", rows: 4096, normSize: 512},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(456))
			in := make([]float32, tc.rows*tc.normSize)
			for i := range in {
				in[i] = float32(rng.NormFloat64() * 3.0 + 1.5)
			}
			shape := shapes.Make(dtypes.Float32, tc.rows, tc.normSize)
			const eps = 1e-5

			builder := b.Builder(tc.name)
			fn := builder.Main()
			x, err := fn.Parameter("x", shape, nil)
			if err != nil {
				t.Fatalf("Parameter failed: %+v", err)
			}
			y, err := fn.FusedLayerNorm(x, nil, nil, compute.FusedLayerNormConfig{Axes: []int{1}, Epsilon: eps})
			if err != nil {
				t.Fatalf("FusedLayerNorm failed: %+v", err)
			}
			if err := fn.Return([]compute.Value{y}, nil); err != nil {
				t.Fatalf("Return failed: %+v", err)
			}
			exec, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			inBuf, err := b.BufferFromFlatData(0, in, shape)
			if err != nil {
				t.Fatalf("BufferFromFlatData failed: %+v", err)
			}
			defer inBuf.Finalize()

			run := func() []float32 {
				outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
				if err != nil {
					t.Fatalf("Execute failed: %+v", err)
				}
				defer outs[0].Finalize()
				got := make([]float32, tc.rows*tc.normSize)
				if err := outs[0].ToFlatData(got); err != nil {
					t.Fatalf("ToFlatData failed: %+v", err)
				}
				return got
			}

			got1 := run()
			got2 := run()
			if !slices.Equal(got1, got2) {
				t.Fatalf("%s is non-deterministic across runs", tc.name)
			}

			var maxDiff float64
			for r := range tc.rows {
				base := r * tc.normSize
				var sum float64
				for c := range tc.normSize {
					sum += float64(in[base+c])
				}
				mean := sum / float64(tc.normSize)
				var varSum float64
				for c := range tc.normSize {
					d := float64(in[base+c]) - mean
					varSum += d * d
				}
				invStd := 1.0 / math.Sqrt(varSum/float64(tc.normSize)+eps)
				for c := range tc.normSize {
					want := (float64(in[base+c]) - mean) * invStd
					if d := math.Abs(float64(got1[base+c]) - want); d > maxDiff {
						maxDiff = d
					}
				}
			}
			if maxDiff > 1e-5 {
				t.Fatalf("%s maxDiff=%g exceeds 1e-5", tc.name, maxDiff)
			}
		})
	}
}

// TestFusedSiblingDenseInterleavedConstBias verifies that FuseSiblingDense applies all
// sibling biases even when non-lead constant bias nodes are created after the lead FusedDense
// node (the standard Q/K/V projection IR order in transformers and VITS).
func TestFusedSiblingDenseInterleavedConstBias(t *testing.T) {
	b, err := New("notf32")
	if err != nil {
		t.Skipf("CUDA backend unavailable: %v", err)
	}
	defer b.Finalize()

	const (
		M = 4
		K = 8
		N = 8
	)
	xData := make([]float32, M*K)
	w0Data := make([]float32, K*N)
	w1Data := make([]float32, K*N)
	b0Data := make([]float32, N)
	b1Data := make([]float32, N)
	for i := range xData {
		xData[i] = float32((i%5)-2) * 0.25
	}
	for i := range w0Data {
		w0Data[i] = float32((i%7)-3) * 0.1
		w1Data[i] = float32(((i*3)%7)-3) * 0.1
	}
	for i := range N {
		b0Data[i] = float32(i+1) * 0.1
		b1Data[i] = float32(i+1) * 0.75
	}

	builder := b.Builder("sibling_dense_interleaved_bias")
	f := builder.Main()
	x, err := f.Parameter("x", shapes.Make(dtypes.Float32, M, K), nil)
	if err != nil {
		t.Fatalf("Parameter x: %+v", err)
	}
	// Create w0, b0, y0 FIRST, then w1, b1, y1 AFTER y0 so b1.ID > y0.ID.
	w0, err := f.Constant(w0Data, K, N)
	if err != nil {
		t.Fatalf("Constant w0: %+v", err)
	}
	b0, err := f.Constant(b0Data, N)
	if err != nil {
		t.Fatalf("Constant b0: %+v", err)
	}
	y0, err := f.FusedDense(x, w0, b0, compute.DenseConfig{WeightLayout: compute.DenseLayoutInputOutputs})
	if err != nil {
		t.Fatalf("FusedDense y0: %+v", err)
	}
	w1, err := f.Constant(w1Data, K, N)
	if err != nil {
		t.Fatalf("Constant w1: %+v", err)
	}
	b1, err := f.Constant(b1Data, N)
	if err != nil {
		t.Fatalf("Constant b1: %+v", err)
	}
	y1, err := f.FusedDense(x, w1, b1, compute.DenseConfig{WeightLayout: compute.DenseLayoutInputOutputs})
	if err != nil {
		t.Fatalf("FusedDense y1: %+v", err)
	}
	if err := f.Return([]compute.Value{y0, y1}, nil); err != nil {
		t.Fatalf("Return: %+v", err)
	}
	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	defer exec.Finalize()

	xBuf, err := b.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, M, K))
	if err != nil {
		t.Fatalf("BufferFromFlatData: %+v", err)
	}
	defer xBuf.Finalize()

	outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
	if err != nil {
		t.Fatalf("Execute: %+v", err)
	}
	defer outs[0].Finalize()
	defer outs[1].Finalize()

	got0 := make([]float32, M*N)
	got1 := make([]float32, M*N)
	if err := outs[0].ToFlatData(got0); err != nil {
		t.Fatalf("ToFlatData y0: %+v", err)
	}
	if err := outs[1].ToFlatData(got1); err != nil {
		t.Fatalf("ToFlatData y1: %+v", err)
	}

	for m := range M {
		for n := range N {
			var want0, want1 float64
			for k := range K {
				xv := float64(xData[m*K+k])
				want0 += xv * float64(w0Data[k*N+n])
				want1 += xv * float64(w1Data[k*N+n])
			}
			want0 += float64(b0Data[n])
			want1 += float64(b1Data[n])
			if d := math.Abs(float64(got0[m*N+n]) - want0); d > 1e-5 {
				t.Fatalf("y0[%d,%d]=%g want=%g (diff=%g)", m, n, got0[m*N+n], want0, d)
			}
			if d := math.Abs(float64(got1[m*N+n]) - want1); d > 1e-5 {
				t.Fatalf("y1[%d,%d]=%g want=%g (diff=%g)", m, n, got1[m*N+n], want1, d)
			}
		}
	}
}

func totalOrderF32Go(f float32) int32 {
	u := math.Float32bits(f)
	if (u & 0x80000000) != 0 {
		u ^= 0x7fffffff
	}
	return int32(u)
}

func totalOrderF64Go(f float64) int64 {
	u := math.Float64bits(f)
	if (u & 0x8000000000000000) != 0 {
		u ^= 0x7fffffffffffffff
	}
	return int64(u)
}

func totalOrderU16FloatGo(u uint16) int16 {
	if (u & 0x8000) != 0 {
		u ^= 0x7fff
	}
	return int16(u)
}

func TestFusedTopKComprehensive(t *testing.T) {
	b, err := New("")
	if err != nil {
		t.Skipf("CUDA unavailable: %v", err)
	}
	defer b.Finalize()

	checkTopKF32 := func(t *testing.T, name string, dims []int, axis, k int, smallest bool, data []float32) {
		t.Helper()
		t.Run(name, func(t *testing.T) {
			shape := shapes.Make(dtypes.Float32, dims...)
			builder := b.Builder("topk_" + name)
			fn := builder.Main()
			x, err := fn.Parameter("x", shape, nil)
			if err != nil {
				t.Fatalf("Parameter: %+v", err)
			}
			v, idx, err := fn.FusedTopK(x, k, compute.FusedTopKConfig{Axis: axis, Smallest: smallest})
			if err != nil {
				t.Fatalf("FusedTopK: %+v", err)
			}
			if err := fn.Return([]compute.Value{v, idx}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			exec, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			// Run twice so CUDA Graph capture + replay are both exercised.
			for run := range 2 {
				inBuf, err := b.BufferFromFlatData(0, data, shape)
				if err != nil {
					t.Fatalf("BufferFromFlatData: %+v", err)
				}
				outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
				inBuf.Finalize()
				if err != nil {
					t.Fatalf("Execute run %d: %+v", run, err)
				}
				outShape, err := outs[0].Shape()
				if err != nil {
					t.Fatalf("Shape: %+v", err)
				}
				gotVals := make([]float32, outShape.Size())
				gotIdxs := make([]int32, outShape.Size())
				if err := outs[0].ToFlatData(gotVals); err != nil {
					t.Fatalf("ToFlatData vals: %+v", err)
				}
				if err := outs[1].ToFlatData(gotIdxs); err != nil {
					t.Fatalf("ToFlatData idxs: %+v", err)
				}
				outs[0].Finalize()
				outs[1].Finalize()

				outer, inner := 1, 1
				for i := range axis {
					outer *= dims[i]
				}
				axisDim := dims[axis]
				for i := axis + 1; i < len(dims); i++ {
					inner *= dims[i]
				}
				type pair struct {
					v float32
					i int32
				}
				tmp := make([]pair, axisDim)
				for o := range outer {
					for in := range inner {
						base := o*axisDim*inner + in
						for j := range axisDim {
							tmp[j] = pair{data[base+j*inner], int32(j)}
						}
						slices.SortFunc(tmp, func(a, b pair) int {
							ka, kb := totalOrderF32Go(a.v), totalOrderF32Go(b.v)
							if ka != kb {
								if smallest {
									if ka < kb {
										return -1
									}
									return 1
								}
								if ka > kb {
									return -1
								}
								return 1
							}
							if a.i < b.i {
								return -1
							}
							if a.i > b.i {
								return 1
							}
							return 0
						})
						outBase := o*k*inner + in
						for p := range k {
							gv := gotVals[outBase+p*inner]
							gi := gotIdxs[outBase+p*inner]
							if gi != tmp[p].i || math.Float32bits(gv) != math.Float32bits(tmp[p].v) {
								t.Fatalf("run=%d slice=(%d,%d) pos=%d: got (%v [0x%08x], %d), want (%v [0x%08x], %d)",
									run, o, in, p, gv, math.Float32bits(gv), gi, tmp[p].v, math.Float32bits(tmp[p].v), tmp[p].i)
							}
						}
					}
				}
			}
		})
	}

	rng := rand.New(rand.NewSource(42))

	// 1. Single-stage shapes (small, medium, exact k, k=1, k=64).
	randData := func(n int) []float32 {
		d := make([]float32, n)
		for i := range d {
			d[i] = float32(rng.NormFloat64() * 5.0)
		}
		return d
	}
	checkTopKF32(t, "Small_k1", []int{4, 37}, 1, 1, false, randData(4*37))
	checkTopKF32(t, "Small_k16_Exact", []int{3, 16}, 1, 16, false, randData(3*16))
	checkTopKF32(t, "Medium_k64_Smallest", []int{2, 600}, 1, 64, true, randData(2*600))

	// 2. 2-stage split path (DFlash2 vocab shape, odd axisDim, k=64, non-trailing axis).
	checkTopKF32(t, "Split_Vocab_15x202048_k16", []int{1, 15, 202048}, 2, 16, false, randData(15*202048))
	checkTopKF32(t, "Split_Odd_3x65537_k64_Smallest", []int{3, 65537}, 1, 64, true, randData(3*65537))
	checkTopKF32(t, "Split_NonTrailing_2x4097x3_k16", []int{2, 4097, 3}, 1, 16, false, randData(2*4097*3))

	// 3. Adversarial inputs forcing repeated mid-loop bitonic flushes (strictly ascending/descending, all-equal).
	asc := make([]float32, 2*5000)
	for i := range asc {
		asc[i] = float32(i)
	}
	checkTopKF32(t, "Adversarial_Ascending_Largest", []int{2, 5000}, 1, 32, false, asc)
	checkTopKF32(t, "Adversarial_Ascending_Smallest", []int{2, 5000}, 1, 32, true, asc)

	eq := make([]float32, 3*4096)
	for i := range eq {
		eq[i] = 1.25
	}
	checkTopKF32(t, "Adversarial_AllEqual_LowerIdxTies", []int{3, 4096}, 1, 16, false, eq)

	// 4. Special IEEE float values: -0.0 vs +0.0, +/-Inf, NaN, repeated ties.
	special := make([]float32, 3000)
	for i := range special {
		special[i] = float32((i % 7) - 3)
	}
	special[10] = float32(math.Copysign(0, -1))
	special[20] = 0.0
	special[500] = float32(math.Inf(1))
	special[1500] = float32(math.Inf(-1))
	special[2500] = float32(math.NaN())
	checkTopKF32(t, "Special_IEEE_TotalOrder_Largest", []int{1, 3000}, 1, 16, false, special)
	checkTopKF32(t, "Special_IEEE_TotalOrder_Smallest", []int{1, 3000}, 1, 16, true, special)

	// 5. All remaining sortable dtypes across both single-stage (n=300) and 2-stage split (n=5000).
	for _, n := range []int{300, 5000} {
		const k = 16
		t.Run(fmt.Sprintf("AllDTypes_n%d", n), func(t *testing.T) {
			runTyped := func(dt dtypes.DType, flat any, lessFn func(a, b int) bool) {
				t.Helper()
				shape := shapes.Make(dt, 2, n)
				builder := b.Builder(fmt.Sprintf("topk_%s_%d", dt, n))
				fn := builder.Main()
				x, err := fn.Parameter("x", shape, nil)
				if err != nil {
					t.Fatalf("Parameter %s: %+v", dt, err)
				}
				v, idx, err := fn.FusedTopK(x, k, compute.FusedTopKConfig{Axis: 1})
				if err != nil {
					t.Fatalf("FusedTopK %s: %+v", dt, err)
				}
				if err := fn.Return([]compute.Value{v, idx}, nil); err != nil {
					t.Fatalf("Return %s: %+v", dt, err)
				}
				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile %s: %+v", dt, err)
				}
				defer exec.Finalize()

				inBuf, err := b.BufferFromFlatData(0, flat, shape)
				if err != nil {
					t.Fatalf("BufferFromFlatData %s: %+v", dt, err)
				}
				defer inBuf.Finalize()
				outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
				if err != nil {
					t.Fatalf("Execute %s: %+v", dt, err)
				}
				defer outs[0].Finalize()
				defer outs[1].Finalize()

				gotIdxs := make([]int32, 2*k)
				if err := outs[1].ToFlatData(gotIdxs); err != nil {
					t.Fatalf("ToFlatData %s: %+v", dt, err)
				}
				for row := range 2 {
					order := make([]int, n)
					for j := range n {
						order[j] = row*n + j
					}
					slices.SortFunc(order, func(a, b int) int {
						if lessFn(a, b) {
							return -1
						}
						if lessFn(b, a) {
							return 1
						}
						return a - b
					})
					for p := range k {
						wantIdx := int32(order[p] - row*n)
						if gotIdxs[row*k+p] != wantIdx {
							t.Fatalf("dtype=%s n=%d row=%d pos=%d: got idx=%d want=%d", dt, n, row, p, gotIdxs[row*k+p], wantIdx)
						}
					}
				}
			}

			// Float64
			f64 := make([]float64, 2*n)
			for i := range f64 {
				f64[i] = rng.NormFloat64() * 10
			}
			runTyped(dtypes.Float64, f64, func(a, b int) bool { return totalOrderF64Go(f64[a]) > totalOrderF64Go(f64[b]) })

			// Float16
			f16 := make([]float16.Float16, 2*n)
			for i := range f16 {
				f16[i] = float16.FromFloat32(float32(rng.NormFloat64() * 5))
			}
			runTyped(dtypes.Float16, f16, func(a, b int) bool { return totalOrderU16FloatGo(uint16(f16[a])) > totalOrderU16FloatGo(uint16(f16[b])) })

			// BFloat16
			bf16 := make([]bfloat16.BFloat16, 2*n)
			for i := range bf16 {
				bf16[i] = bfloat16.FromFloat32(float32(rng.NormFloat64() * 5))
			}
			runTyped(dtypes.BFloat16, bf16, func(a, b int) bool { return totalOrderU16FloatGo(uint16(bf16[a])) > totalOrderU16FloatGo(uint16(bf16[b])) })

			// Signed & unsigned integers
			i8 := make([]int8, 2*n)
			i16 := make([]int16, 2*n)
			i32 := make([]int32, 2*n)
			i64 := make([]int64, 2*n)
			u8 := make([]uint8, 2*n)
			u16 := make([]uint16, 2*n)
			u32 := make([]uint32, 2*n)
			u64 := make([]uint64, 2*n)
			for i := range 2 * n {
				v := rng.Int63()
				i8[i] = int8(v)
				i16[i] = int16(v)
				i32[i] = int32(v)
				i64[i] = v - (1 << 62)
				u8[i] = uint8(v)
				u16[i] = uint16(v)
				u32[i] = uint32(v)
				u64[i] = uint64(v)
			}
			runTyped(dtypes.Int8, i8, func(a, b int) bool { return i8[a] > i8[b] })
			runTyped(dtypes.Int16, i16, func(a, b int) bool { return i16[a] > i16[b] })
			runTyped(dtypes.Int32, i32, func(a, b int) bool { return i32[a] > i32[b] })
			runTyped(dtypes.Int64, i64, func(a, b int) bool { return i64[a] > i64[b] })
			runTyped(dtypes.Uint8, u8, func(a, b int) bool { return u8[a] > u8[b] })
			runTyped(dtypes.Uint16, u16, func(a, b int) bool { return u16[a] > u16[b] })
			runTyped(dtypes.Uint32, u32, func(a, b int) bool { return u32[a] > u32[b] })
			runTyped(dtypes.Uint64, u64, func(a, b int) bool { return u64[a] > u64[b] })
		})
	}
}

func BenchmarkFusedTopK(b *testing.B) {
	be, err := New("")
	if err != nil {
		b.Skipf("CUDA unavailable: %v", err)
	}
	defer be.Finalize()

	cases := []struct {
		name  string
		dt    dtypes.DType
		rows  int
		vocab int
		k     int
	}{
		{"DFlash2_F32_15x202048_k16", dtypes.Float32, 15, 202048, 16},
		{"DFlash2_BF16_15x202048_k16", dtypes.BFloat16, 15, 202048, 16},
		{"DFlash2_F16_15x202048_k16", dtypes.Float16, 15, 202048, 16},
		{"Vocab_F32_1x202048_k64", dtypes.Float32, 1, 202048, 64},
		{"MoE_F32_4096x128_k8", dtypes.Float32, 4096, 128, 8},
	}

	rng := rand.New(rand.NewSource(7))
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			shape := shapes.Make(tc.dt, tc.rows, tc.vocab)
			var flat any
			switch tc.dt {
			case dtypes.Float32:
				d := make([]float32, tc.rows*tc.vocab)
				for i := range d {
					d[i] = float32(rng.NormFloat64())
				}
				flat = d
			case dtypes.BFloat16:
				d := make([]bfloat16.BFloat16, tc.rows*tc.vocab)
				for i := range d {
					d[i] = bfloat16.FromFloat32(float32(rng.NormFloat64()))
				}
				flat = d
			case dtypes.Float16:
				d := make([]float16.Float16, tc.rows*tc.vocab)
				for i := range d {
					d[i] = float16.FromFloat32(float32(rng.NormFloat64()))
				}
				flat = d
			}

			builder := be.Builder("bench_" + tc.name)
			fn := builder.Main()
			x, err := fn.Parameter("x", shape, nil)
			if err != nil {
				b.Fatalf("Parameter: %+v", err)
			}
			v, idx, err := fn.FusedTopK(x, tc.k, compute.FusedTopKConfig{Axis: 1})
			if err != nil {
				b.Fatalf("FusedTopK: %+v", err)
			}
			if err := fn.Return([]compute.Value{v, idx}, nil); err != nil {
				b.Fatalf("Return: %+v", err)
			}
			exec, err := builder.Compile()
			if err != nil {
				b.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			inBuf, err := be.BufferFromFlatData(0, flat, shape)
			if err != nil {
				b.Fatalf("BufferFromFlatData: %+v", err)
			}
			defer inBuf.Finalize()

			// Warmup (captures CUDA Graph).
			for range 5 {
				outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
				if err != nil {
					b.Fatalf("Execute: %+v", err)
				}
				outs[0].Finalize()
				outs[1].Finalize()
			}

			bytes := float64(shape.ByteSize())
			b.ResetTimer()
			for range b.N {
				outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
				if err != nil {
					b.Fatalf("Execute: %+v", err)
				}
				outs[0].Finalize()
				outs[1].Finalize()
			}
			b.StopTimer()
			b.ReportMetric(bytes/b.Elapsed().Seconds()*float64(b.N)/1e9, "GB/s")
		})
	}
}

