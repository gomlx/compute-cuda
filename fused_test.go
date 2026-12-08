// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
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

