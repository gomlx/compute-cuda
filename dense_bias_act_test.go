// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func TestFuseDenseAndQuantizedDenseBiasAct(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,notf32,graph=true")
	defer b.Finalize()

	applyAct := func(v float64, act compute.ActivationType) float64 {
		switch act {
		case compute.ActivationRelu:
			if v > 0 {
				return v
			}
			return 0
		case compute.ActivationGelu:
			return 0.5 * v * (1.0 + math.Erf(v/math.Sqrt2))
		case compute.ActivationGeluApproximate:
			inner := math.Sqrt(2.0/math.Pi) * (v + 0.044715*v*v*v)
			return 0.5 * v * (1.0 + math.Tanh(inner))
		case compute.ActivationSilu:
			return v / (1.0 + math.Exp(-v))
		default:
			return v
		}
	}

	// 1. Float FusedDense + Add(bias) + FusedActivation across F32, F16, BF16, F64.
	denseCases := []struct {
		name     string
		dt       dtypes.DType
		M, K, N  int
		withBias bool
		act      compute.ActivationType
	}{
		{name: "f32_bias_gelu", dt: dtypes.Float32, M: 16, K: 32, N: 48, withBias: true, act: compute.ActivationGelu},
		{name: "f16_bias_gelu_vec8", dt: dtypes.Float16, M: 16, K: 32, N: 64, withBias: true, act: compute.ActivationGelu},
		{name: "f16_bias_relu_lt", dt: dtypes.Float16, M: 16, K: 32, N: 64, withBias: true, act: compute.ActivationRelu},
		{name: "bf16_bias_silu_vec8", dt: dtypes.BFloat16, M: 12, K: 32, N: 48, withBias: true, act: compute.ActivationSilu},
		{name: "f64_bias_gelu_approx", dt: dtypes.Float64, M: 8, K: 16, N: 24, withBias: true, act: compute.ActivationGeluApproximate},
	}

	for _, tc := range denseCases {
		t.Run("dense/"+tc.name, func(t *testing.T) {
			xVals := make([]float64, tc.M*tc.K)
			for i := range xVals {
				xVals[i] = float64((i*7+3)%17-8) * 0.1
			}
			wVals := make([]float64, tc.K*tc.N)
			for i := range wVals {
				wVals[i] = float64((i*11+5)%19-9) * 0.08
			}
			bVals := make([]float64, tc.N)
			for i := range bVals {
				bVals[i] = float64((i*5+1)%13-6) * 0.15
			}

			bldr := b.Builder("fdba_" + tc.name)
			fn := bldr.Main()
			px, _ := fn.Parameter("x", shapes.Make(tc.dt, tc.M, tc.K), nil)
			pw, _ := fn.Parameter("w", shapes.Make(tc.dt, tc.K, tc.N), nil)
			pb, _ := fn.Parameter("b", shapes.Make(tc.dt, tc.N), nil)
			// Emit FusedDense with nil bias & ActivationNone, followed by separate Add(bias) + FusedActivation.
			cur, err := fn.FusedDense(px, pw, nil, compute.DenseConfig{})
			if err != nil {
				t.Fatalf("FusedDense: %+v", err)
			}
			if tc.withBias {
				bReshaped, _ := fn.Reshape(pb, 1, tc.N)
				cur, err = fn.Add(cur, bReshaped)
				if err != nil {
					t.Fatalf("Add bias: %+v", err)
				}
			}
			cur, err = fn.FusedActivation(cur, compute.ActivationConfig{Type: tc.act})
			if err != nil {
				t.Fatalf("FusedActivation: %+v", err)
			}
			_ = fn.Return([]compute.Value{cur}, nil)

			execIface, err := bldr.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer execIface.Finalize()
			exec := execIface.(*Executable)

			// Verify FuseDenseBiasAct fused both Add(bias) and FusedActivation into FusedDense.
			liveDense := 0
			for i, n := range exec.mainFn.nodes {
				if !exec.mainFn.live[i] {
					continue
				}
				if n.opType == compute.OpTypeAdd || n.opType == compute.OpTypeFusedActivation {
					t.Errorf("expected %s to fuse into FusedDense, still live at node %d", n.opType, i)
				}
				if n.opType == compute.OpTypeFusedDense {
					liveDense++
					p := n.data.(fusedDenseParams)
					if p.HasBias != tc.withBias || p.Options.Activation.Type != tc.act {
						t.Errorf("fused dense got HasBias=%v Act=%v, want %v %v", p.HasBias, p.Options.Activation.Type, tc.withBias, tc.act)
					}
				}
			}
			if liveDense != 1 {
				t.Fatalf("expected 1 live FusedDense, got %d", liveDense)
			}

			bx := mmqBufFromFloat64s(t, b, tc.dt, xVals, tc.M, tc.K)
			defer bx.Finalize()
			bw := mmqBufFromFloat64s(t, b, tc.dt, wVals, tc.K, tc.N)
			defer bw.Finalize()
			bb := mmqBufFromFloat64s(t, b, tc.dt, bVals, tc.N)
			defer bb.Finalize()

			outs, err := exec.Execute([]compute.Buffer{bx, bw, bb}, nil, 0)
			if err != nil {
				t.Fatalf("Execute 1: %+v", err)
			}
			outs[0].Finalize()
			outs, err = exec.Execute([]compute.Buffer{bx, bw, bb}, nil, 0)
			if err != nil {
				t.Fatalf("Execute 2: %+v", err)
			}
			defer outs[0].Finalize()
			got := bufferToFloat64s(t, outs[0])

			tol := 1e-4
			if tc.dt == dtypes.Float16 {
				tol = 5e-3
			} else if tc.dt == dtypes.BFloat16 {
				tol = 3e-2
			}
			maxDiff := 0.0
			for m := range tc.M {
				for n := range tc.N {
					sum := 0.0
					for k := range tc.K {
						sum += xVals[m*tc.K+k] * wVals[k*tc.N+n]
					}
					if tc.withBias {
						sum += bVals[n]
					}
					want := applyAct(sum, tc.act)
					if d := math.Abs(got[m*tc.N+n] - want); d > maxDiff {
						maxDiff = d
					}
				}
			}
			if maxDiff > tol {
				t.Errorf("%s: maxDiff=%g > tol=%g", tc.name, maxDiff, tol)
			}
		})
	}

	// 2. FusedQuantizedDense (QuantLinear packed 4-bit & QuantNF4) + Add(bias) + FusedActivation(GELU).
	for _, scheme := range []compute.QuantizationScheme{compute.QuantLinear, compute.QuantNF4} {
		for _, dt := range []dtypes.DType{dtypes.Float32, dtypes.Float16} {
			name := fmt.Sprintf("qd_%v_%s", scheme, dt)
			t.Run(name, func(t *testing.T) {
				const M, K, N = 16, 64, 48
				xVals := make([]float64, M*K)
				for i := range xVals {
					xVals[i] = float64((i*7+1)%15-7) * 0.05
				}
				wBytes := make([]uint8, (N*K)/2)
				for i := range wBytes {
					wBytes[i] = uint8((i*3+1)&0x0F) | uint8(((i*5+7)&0x0F)<<4)
				}
				wsVals := make([]float64, N*(K/32))
				for i := range wsVals {
					wsVals[i] = 0.02 + float64(i%5)*0.005
				}
				bVals := make([]float64, N)
				for i := range bVals {
					bVals[i] = float64((i*7+3)%13-6) * 0.05
				}

				build := func(fuseSeparate bool) ([]float64, *Executable) {
					bldr := b.Builder(name)
					fn := bldr.Main()
					px, _ := fn.Parameter("x", shapes.Make(dt, M, K), nil)
					pw, _ := fn.Parameter("w", shapes.Make(dtypes.Uint8, N, K/2), nil)
					pws, _ := fn.Parameter("ws", shapes.Make(dt, N, K/32), nil)
					pb, _ := fn.Parameter("b", shapes.Make(dt, N), nil)
					wq := &compute.Quantization{
						Scheme:      scheme,
						Scale:       pws,
						PackedDType: dtypes.Uint4,
						BlockAxis:   1,
						BlockSize:   32,
					}
					var y compute.Value
					var err error
					if fuseSeparate {
						y, err = fn.FusedQuantizedDense(px, pw, nil, compute.FusedQuantizedDenseConfig{
							WeightLayout:       compute.DenseLayoutOutputsInput,
							WeightQuantization: wq,
						})
						if err != nil {
							t.Fatalf("QD: %+v", err)
						}
						bView, _ := fn.Reshape(pb, 1, N)
						y, err = fn.Add(y, bView)
						if err != nil {
							t.Fatalf("Add: %+v", err)
						}
						y, err = fn.FusedActivation(y, compute.ActivationConfig{Type: compute.ActivationGelu})
						if err != nil {
							t.Fatalf("Act: %+v", err)
						}
					} else {
						y, err = fn.FusedQuantizedDense(px, pw, pb, compute.FusedQuantizedDenseConfig{
							WeightLayout:       compute.DenseLayoutOutputsInput,
							WeightQuantization: wq,
							Activation:         compute.ActivationConfig{Type: compute.ActivationGelu},
						})
						if err != nil {
							t.Fatalf("QD direct: %+v", err)
						}
					}
					_ = fn.Return([]compute.Value{y}, nil)
					execIface, err := bldr.Compile()
					if err != nil {
						t.Fatalf("Compile: %+v", err)
					}
					exec := execIface.(*Executable)
					bx := mmqBufFromFloat64s(t, b, dt, xVals, M, K)
					defer bx.Finalize()
					bw, _ := b.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, N, K/2))
					defer bw.Finalize()
					bws := mmqBufFromFloat64s(t, b, dt, wsVals, N, K/32)
					defer bws.Finalize()
					bb := mmqBufFromFloat64s(t, b, dt, bVals, N)
					defer bb.Finalize()
					outs, err := exec.Execute([]compute.Buffer{bx, bw, bws, bb}, nil, 0)
					if err != nil {
						t.Fatalf("Execute: %+v", err)
					}
					defer outs[0].Finalize()
					return bufferToFloat64s(t, outs[0]), exec
				}

				got, execFused := build(true)
				defer execFused.Finalize()
				for i, n := range execFused.mainFn.nodes {
					if !execFused.mainFn.live[i] {
						continue
					}
					if n.opType == compute.OpTypeAdd || n.opType == compute.OpTypeFusedActivation {
						t.Errorf("expected %s to fuse into FusedQuantizedDense, still live at %d", n.opType, i)
					}
				}
				ref, execRef := build(false)
				defer execRef.Finalize()

				maxDiff := 0.0
				for i := range ref {
					if d := math.Abs(got[i] - ref[i]); d > maxDiff {
						maxDiff = d
					}
				}
				if maxDiff > 1e-5 {
					t.Errorf("%s: fused vs direct maxDiff=%g", name, maxDiff)
				}
			})
		}
	}
}
