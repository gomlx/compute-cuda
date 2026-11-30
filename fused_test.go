// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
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
