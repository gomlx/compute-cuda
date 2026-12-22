// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
)

func denseFloat64sToTypedFlat(dt dtypes.DType, vals []float64) any {
	switch dt {
	case dtypes.Float32:
		out := make([]float32, len(vals))
		for i, v := range vals {
			out[i] = float32(v)
		}
		return out
	case dtypes.Float64:
		out := make([]float64, len(vals))
		copy(out, vals)
		return out
	case dtypes.Float16:
		out := make([]float16.Float16, len(vals))
		for i, v := range vals {
			out[i] = float16.FromFloat32(float32(v))
		}
		return out
	case dtypes.BFloat16:
		out := make([]bfloat16.BFloat16, len(vals))
		for i, v := range vals {
			out[i] = bfloat16.FromFloat32(float32(v))
		}
		return out
	default:
		panic(fmt.Sprintf("unsupported dtype %s", dt))
	}
}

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

func TestFuseDenseColScaleAndResidual(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,notf32,graph=true")
	defer b.Finalize()

	cases := []struct {
		name      string
		dt        dtypes.DType
		M, K, N   int
		layout    compute.DenseLayout
		constW    bool
		withBias  bool
		withScale bool
		withRes   bool
	}{
		{"f32_const_io_bias_scale_res", dtypes.Float32, 32, 16, 48, compute.DenseLayoutInputOutputs, true, true, true, true},
		{"f32_const_oi_bias_scale_res", dtypes.Float32, 32, 16, 48, compute.DenseLayoutOutputsInput, true, true, true, true},
		{"f16_const_io_bias_scale_res", dtypes.Float16, 32, 16, 64, compute.DenseLayoutInputOutputs, true, true, true, true},
		{"bf16_const_oi_bias_scale_res", dtypes.BFloat16, 24, 16, 48, compute.DenseLayoutOutputsInput, true, true, true, true},
		{"f64_const_io_bias_scale_res", dtypes.Float64, 8, 12, 16, compute.DenseLayoutInputOutputs, true, true, true, true},
		{"f32_param_largeM_scale_res", dtypes.Float32, 80, 16, 48, compute.DenseLayoutInputOutputs, false, true, true, true},
		{"f32_param_smallM_scale_res", dtypes.Float32, 4, 32, 48, compute.DenseLayoutInputOutputs, false, true, true, true},
		{"f16_param_scale_res", dtypes.Float16, 16, 32, 64, compute.DenseLayoutInputOutputs, false, true, true, true},
		{"f32_const_bias_res_only", dtypes.Float32, 16, 32, 48, compute.DenseLayoutInputOutputs, true, true, false, true},
		{"f16_const_res_only", dtypes.Float16, 16, 32, 64, compute.DenseLayoutInputOutputs, true, false, false, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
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
				bVals[i] = float64((i*5+1)%13-6) * 0.12
			}
			sVals := make([]float64, tc.N)
			for i := range sVals {
				sVals[i] = 0.05 + float64(i%7)*0.15
			}
			rVals := make([]float64, tc.M*tc.N)
			for i := range rVals {
				rVals[i] = float64((i*13+2)%19-9) * 0.1
			}

			wDims := []int{tc.K, tc.N}
			if tc.layout == compute.DenseLayoutOutputsInput {
				wDims = []int{tc.N, tc.K}
			}

			bldr := b.Builder("fdcsr_" + tc.name)
			fn := bldr.Main()
			px, _ := fn.Parameter("x", shapes.Make(tc.dt, tc.M, tc.K), nil)
			var params []compute.Buffer
			bx := mmqBufFromFloat64s(t, b, tc.dt, xVals, tc.M, tc.K)
			defer bx.Finalize()
			params = append(params, bx)

			makeVal := func(name string, vals []float64, dims ...int) compute.Value {
				if tc.constW {
					flat := denseFloat64sToTypedFlat(tc.dt, vals)
					v, err := fn.Constant(flat, dims...)
					if err != nil {
						t.Fatalf("Constant %s: %+v", name, err)
					}
					return v
				}
				pv, err := fn.Parameter(name, shapes.Make(tc.dt, dims...), nil)
				if err != nil {
					t.Fatalf("Parameter %s: %+v", name, err)
				}
				buf := mmqBufFromFloat64s(t, b, tc.dt, vals, dims...)
				t.Cleanup(func() { buf.Finalize() })
				params = append(params, buf)
				return pv
			}

			pw := makeVal("w", wVals, wDims...)
			var pb compute.Value
			if tc.withBias {
				pb = makeVal("b", bVals, tc.N)
			}
			cur, err := fn.FusedDense(px, pw, pb, compute.DenseConfig{WeightLayout: tc.layout})
			if err != nil {
				t.Fatalf("FusedDense: %+v", err)
			}
			if tc.withScale {
				ps := makeVal("s", sVals, tc.N)
				sView, _ := fn.Reshape(ps, 1, tc.N)
				cur, err = fn.Mul(cur, sView)
				if err != nil {
					t.Fatalf("Mul scale: %+v", err)
				}
			}
			if tc.withRes {
				pr, _ := fn.Parameter("r", shapes.Make(tc.dt, tc.M, tc.N), nil)
				br := mmqBufFromFloat64s(t, b, tc.dt, rVals, tc.M, tc.N)
				defer br.Finalize()
				params = append(params, br)
				cur, err = fn.Add(cur, pr)
				if err != nil {
					t.Fatalf("Add res: %+v", err)
				}
			}
			_ = fn.Return([]compute.Value{cur}, nil)

			execIface, err := bldr.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer execIface.Finalize()
			exec := execIface.(*Executable)

			denseID := -1
			for i, n := range exec.mainFn.nodes {
				if !exec.mainFn.live[i] {
					continue
				}
				if n.opType == compute.OpTypeMul || n.opType == compute.OpTypeAdd {
					t.Errorf("expected %s to fuse into FusedDense, still live at %d", n.opType, i)
				}
				if n.opType == compute.OpTypeFusedDense {
					denseID = i
					p := n.data.(fusedDenseParams)
					if p.HasBias != tc.withBias || p.HasColScale != tc.withScale || p.HasResidual != tc.withRes {
						t.Errorf("fused params got (bias=%v,scale=%v,res=%v), want (%v,%v,%v)",
							p.HasBias, p.HasColScale, p.HasResidual, tc.withBias, tc.withScale, tc.withRes)
					}
				}
			}
			if denseID < 0 {
				t.Fatalf("expected 1 live FusedDense")
			}
			if tc.constW && tc.withScale && (tc.dt != dtypes.Float16 || tc.withRes) {
				if exec.mainFn.scaledDenseWeights[denseID] == nil {
					t.Errorf("expected compile-time pre-folded scaledDenseWeights for %s", tc.name)
				}
			}

			// Execute twice to verify CUDA Graph capture + replay.
			outs, err := exec.Execute(params, nil, 0)
			if err != nil {
				t.Fatalf("Execute 1: %+v", err)
			}
			outs[0].Finalize()
			outs, err = exec.Execute(params, nil, 0)
			if err != nil {
				t.Fatalf("Execute 2: %+v", err)
			}
			defer outs[0].Finalize()
			got := bufferToFloat64s(t, outs[0])

			tol := 2e-4
			if tc.dt == dtypes.Float16 {
				tol = 8e-3
			} else if tc.dt == dtypes.BFloat16 {
				tol = 4e-2
			}
			maxDiff := 0.0
			for m := range tc.M {
				for n := range tc.N {
					sum := 0.0
					for k := range tc.K {
						var wv float64
						if tc.layout == compute.DenseLayoutOutputsInput {
							wv = wVals[n*tc.K+k]
						} else {
							wv = wVals[k*tc.N+n]
						}
						sum += xVals[m*tc.K+k] * wv
					}
					if tc.withBias {
						sum += bVals[n]
					}
					if tc.withScale {
						sum *= sVals[n]
					}
					if tc.withRes {
						sum += rVals[m*tc.N+n]
					}
					if d := math.Abs(got[m*tc.N+n] - sum); d > maxDiff {
						maxDiff = d
					}
				}
			}
			if maxDiff > tol {
				t.Errorf("%s: maxDiff=%g > tol=%g", tc.name, maxDiff, tol)
			}
		})
	}
}

func TestFuseQuantizedDenseColScaleAndResidual(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,notf32,graph=true")
	defer b.Finalize()

	cases := []struct {
		name     string
		scheme   compute.QuantizationScheme
		wDT      dtypes.DType
		dt       dtypes.DType
		M, K, N  int
		layout   compute.DenseLayout
		constAux bool
	}{
		{"q4_f32_oi_const", compute.QuantLinear, dtypes.Uint4, dtypes.Float32, 32, 64, 48, compute.DenseLayoutOutputsInput, true},
		{"q4_f16_oi_const", compute.QuantLinear, dtypes.Uint4, dtypes.Float16, 32, 64, 64, compute.DenseLayoutOutputsInput, true},
		{"q4_bf16_oi_param", compute.QuantLinear, dtypes.Int4, dtypes.BFloat16, 16, 64, 48, compute.DenseLayoutOutputsInput, false},
		{"q4_f16_oi_param", compute.QuantLinear, dtypes.Uint4, dtypes.Float16, 16, 64, 64, compute.DenseLayoutOutputsInput, false},
		{"q4_f32_m1_const", compute.QuantLinear, dtypes.Uint4, dtypes.Float32, 1, 64, 48, compute.DenseLayoutOutputsInput, true},
		{"nf4_f32_oi_const", compute.QuantNF4, dtypes.Uint4, dtypes.Float32, 32, 64, 48, compute.DenseLayoutOutputsInput, true},
		{"nf4_f16_oi_const", compute.QuantNF4, dtypes.Uint4, dtypes.Float16, 24, 64, 64, compute.DenseLayoutOutputsInput, true},
		{"fp4_f32_oi_const", compute.QuantFP4, dtypes.Uint4, dtypes.Float32, 32, 64, 48, compute.DenseLayoutOutputsInput, true},
		{"fp4_bf16_oi_param", compute.QuantFP4, dtypes.Uint4, dtypes.BFloat16, 24, 64, 64, compute.DenseLayoutOutputsInput, false},
		{"i8_f32_io_const", compute.QuantLinear, dtypes.Int8, dtypes.Float32, 16, 32, 48, compute.DenseLayoutInputOutputs, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			xVals := make([]float64, tc.M*tc.K)
			for i := range xVals {
				xVals[i] = float64((i*7+1)%15-7) * 0.05
			}
			bVals := make([]float64, tc.N)
			sVals := make([]float64, tc.N)
			for i := range tc.N {
				bVals[i] = float64((i*7+3)%13-6) * 0.05
				sVals[i] = 0.1 + float64(i%5)*0.15
			}
			rVals := make([]float64, tc.M*tc.N)
			for i := range rVals {
				rVals[i] = float64((i*9+2)%17-8) * 0.08
			}

			is4Bit := tc.wDT == dtypes.Uint4 || tc.wDT == dtypes.Int4
			var wShape shapes.Shape
			var wFlat any
			var wsShape shapes.Shape
			var wsVals []float64
			blockAxis := 1
			if tc.layout == compute.DenseLayoutOutputsInput {
				if is4Bit {
					wShape = shapes.Make(dtypes.Uint8, tc.N, tc.K/2)
					wb := make([]uint8, tc.N*(tc.K/2))
					for i := range wb {
						wb[i] = uint8((i*3+1)&0x0F) | uint8(((i*5+7)&0x0F)<<4)
					}
					wFlat = wb
				} else {
					wShape = shapes.Make(dtypes.Int8, tc.N, tc.K)
					wi := make([]int8, tc.N*tc.K)
					for i := range wi {
						wi[i] = int8((i*7+3)%31 - 15)
					}
					wFlat = wi
				}
				wsShape = shapes.Make(tc.dt, tc.N, tc.K/32)
				wsVals = make([]float64, tc.N*(tc.K/32))
			} else {
				blockAxis = 0
				wShape = shapes.Make(dtypes.Int8, tc.K, tc.N)
				wi := make([]int8, tc.K*tc.N)
				for i := range wi {
					wi[i] = int8((i*7+3)%31 - 15)
				}
				wFlat = wi
				wsShape = shapes.Make(tc.dt, tc.K/32, tc.N)
				wsVals = make([]float64, (tc.K/32)*tc.N)
			}
			for i := range wsVals {
				wsVals[i] = 0.02 + float64(i%5)*0.005
			}

			run := func(fused bool) ([]float64, *Executable) {
				bldr := b.Builder(fmt.Sprintf("qcsr_%s_%v", tc.name, fused))
				fn := bldr.Main()
				px, _ := fn.Parameter("x", shapes.Make(tc.dt, tc.M, tc.K), nil)
				pw, _ := fn.Parameter("w", wShape, nil)
				pws, _ := fn.Parameter("ws", wsShape, nil)
				pr, _ := fn.Parameter("r", shapes.Make(tc.dt, tc.M, tc.N), nil)

				bx := mmqBufFromFloat64s(t, b, tc.dt, xVals, tc.M, tc.K)
				defer bx.Finalize()
				bw, _ := b.BufferFromFlatData(0, wFlat, wShape)
				defer bw.Finalize()
				bws := mmqBufFromFloat64s(t, b, tc.dt, wsVals, wsShape.Dimensions...)
				defer bws.Finalize()
				br := mmqBufFromFloat64s(t, b, tc.dt, rVals, tc.M, tc.N)
				defer br.Finalize()
				params := []compute.Buffer{bx, bw, bws, br}

				var pb, ps compute.Value
				if tc.constAux && fused {
					pb, _ = fn.Constant(denseFloat64sToTypedFlat(tc.dt, bVals), tc.N)
					ps, _ = fn.Constant(denseFloat64sToTypedFlat(tc.dt, sVals), tc.N)
				} else {
					pb, _ = fn.Parameter("b", shapes.Make(tc.dt, tc.N), nil)
					ps, _ = fn.Parameter("s", shapes.Make(tc.dt, tc.N), nil)
					bb := mmqBufFromFloat64s(t, b, tc.dt, bVals, tc.N)
					defer bb.Finalize()
					bs := mmqBufFromFloat64s(t, b, tc.dt, sVals, tc.N)
					defer bs.Finalize()
					params = append(params, bb, bs)
				}

				wq := &compute.Quantization{
					Scheme:    tc.scheme,
					Scale:     pws,
					BlockAxis: blockAxis,
					BlockSize: 32,
				}
				if is4Bit {
					wq.PackedDType = tc.wDT
				}
				y, err := fn.FusedQuantizedDense(px, pw, pb, compute.FusedQuantizedDenseConfig{
					WeightLayout:       tc.layout,
					WeightQuantization: wq,
				})
				if err != nil {
					t.Fatalf("FusedQuantizedDense: %+v", err)
				}
				if fused {
					sView, _ := fn.Reshape(ps, 1, tc.N)
					y, err = fn.Mul(y, sView)
					if err != nil {
						t.Fatalf("Mul: %+v", err)
					}
					y, err = fn.Add(y, pr)
					if err != nil {
						t.Fatalf("Add: %+v", err)
					}
					_ = fn.Return([]compute.Value{y}, nil)
				} else {
					// Return raw dense output too so FuseDenseBiasAct does not fuse Mul/Add (reference path).
					sView, _ := fn.Reshape(ps, 1, tc.N)
					yScaled, _ := fn.Mul(y, sView)
					yOut, _ := fn.Add(yScaled, pr)
					_ = fn.Return([]compute.Value{yOut, y}, nil)
				}

				execIface, err := bldr.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				exec := execIface.(*Executable)
				outs, err := exec.Execute(params, nil, 0)
				if err != nil {
					t.Fatalf("Execute 1: %+v", err)
				}
				for _, o := range outs {
					o.Finalize()
				}
				outs, err = exec.Execute(params, nil, 0)
				if err != nil {
					t.Fatalf("Execute 2: %+v", err)
				}
				defer func() {
					for _, o := range outs {
						o.Finalize()
					}
				}()
				return bufferToFloat64s(t, outs[0]), exec
			}

			got, execFused := run(true)
			defer execFused.Finalize()
			for i, n := range execFused.mainFn.nodes {
				if !execFused.mainFn.live[i] {
					continue
				}
				if n.opType == compute.OpTypeMul || n.opType == compute.OpTypeAdd {
					t.Errorf("expected %s to fuse into FusedQuantizedDense, still live at %d", n.opType, i)
				}
			}
			ref, execRef := run(false)
			defer execRef.Finalize()

			tol := 1e-4
			if tc.dt == dtypes.Float16 {
				tol = 5e-3
			} else if tc.dt == dtypes.BFloat16 {
				tol = 3e-2
			}
			maxDiff := 0.0
			for i := range ref {
				if d := math.Abs(got[i] - ref[i]); d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > tol {
				t.Errorf("%s: fused vs ref maxDiff=%g > tol=%g", tc.name, maxDiff, tol)
			}
		})
	}
}

func TestFuseDotGeneralToFusedDense(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,notf32,graph=true")
	defer b.Finalize()

	for _, tc := range []struct {
		name      string
		dt        dtypes.DType
		rhsConAx  int
		withAct   bool
		withRes   bool
		constW    bool
		dynBatch  bool
	}{
		{"f32_kn_bias_gelu", dtypes.Float32, 0, true, false, false, false},
		{"f32_kn_dynbatch_4d_bias_gelu", dtypes.Float32, 0, true, false, false, true},
		{"f16_nk_bias_gelu", dtypes.Float16, 1, true, false, false, false},
		{"f32_kn_bias_scale_res", dtypes.Float32, 0, false, true, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const B, S, K, N = 4, 8, 16, 32
			M := B * S
			xVals := make([]float64, M*K)
			wVals := make([]float64, K*N)
			bVals := make([]float64, N)
			sVals := make([]float64, N)
			rVals := make([]float64, M*N)
			for i := range xVals {
				xVals[i] = float64((i*5+1)%13-6) * 0.1
			}
			for i := range wVals {
				wVals[i] = float64((i*7+3)%15-7) * 0.08
			}
			for i := range N {
				bVals[i] = float64((i*3+2)%11-5) * 0.1
				sVals[i] = 0.2 + float64(i%5)*0.15
			}
			for i := range rVals {
				rVals[i] = float64((i*11+1)%17-8) * 0.05
			}

			wDims := []int{K, N}
			if tc.rhsConAx == 1 {
				wDims = []int{N, K}
			}

			bldr := b.Builder("dg_dense_" + tc.name)
			fn := bldr.Main()
			xParamShape := shapes.Make(tc.dt, B, S, K)
			if tc.dynBatch {
				xParamShape = shapes.MakeDynamic(tc.dt, []int{shapes.DynamicDim, S, K}, []string{"batch", "", ""})
			}
			px, _ := fn.Parameter("x", xParamShape, nil)
			bx := mmqBufFromFloat64s(t, b, tc.dt, xVals, B, S, K)
			defer bx.Finalize()
			params := []compute.Buffer{bx}

			var pw, pb compute.Value
			if tc.constW {
				pw, _ = fn.Constant(denseFloat64sToTypedFlat(tc.dt, wVals), wDims...)
				pb, _ = fn.Constant(denseFloat64sToTypedFlat(tc.dt, bVals), N)
			} else {
				pw, _ = fn.Parameter("w", shapes.Make(tc.dt, wDims...), nil)
				bShape := shapes.Make(tc.dt, N)
				bDims := []int{N}
				if tc.dynBatch {
					// Exercise leading-ones channel bias (e.g. [1, 1, N]) under dynamic shapes.
					bShape = shapes.Make(tc.dt, 1, 1, N)
					bDims = []int{1, 1, N}
				}
				pb, _ = fn.Parameter("b", bShape, nil)
				bw := mmqBufFromFloat64s(t, b, tc.dt, wVals, wDims...)
				defer bw.Finalize()
				bb := mmqBufFromFloat64s(t, b, tc.dt, bVals, bDims...)
				defer bb.Finalize()
				params = append(params, bw, bb)
			}

			cur, err := fn.DotGeneral(px, []int{2}, nil, pw, []int{tc.rhsConAx}, nil, compute.DotGeneralConfig{})
			if err != nil {
				t.Fatalf("DotGeneral: %+v", err)
			}
			bView := pb
			if !tc.dynBatch {
				bView, _ = fn.Reshape(pb, 1, 1, N)
			}
			cur, _ = fn.Add(cur, bView)
			if tc.withAct {
				cur, _ = fn.FusedActivation(cur, compute.ActivationConfig{Type: compute.ActivationGelu})
			}
			if tc.withRes {
				ps, _ := fn.Constant(denseFloat64sToTypedFlat(tc.dt, sVals), N)
				sView, _ := fn.Reshape(ps, 1, 1, N)
				cur, _ = fn.Mul(cur, sView)
				pr, _ := fn.Parameter("r", shapes.Make(tc.dt, B, S, N), nil)
				br := mmqBufFromFloat64s(t, b, tc.dt, rVals, B, S, N)
				defer br.Finalize()
				params = append(params, br)
				cur, _ = fn.Add(cur, pr)
			}
			_ = fn.Return([]compute.Value{cur}, nil)

			execIface, err := bldr.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer execIface.Finalize()
			exec := execIface.(*Executable)
			liveDense := 0
			for i, n := range exec.mainFn.nodes {
				if !exec.mainFn.live[i] {
					continue
				}
				if n.opType == compute.OpTypeDotGeneral || n.opType == compute.OpTypeAdd || n.opType == compute.OpTypeMul || n.opType == compute.OpTypeFusedActivation {
					t.Errorf("expected %s to fuse into FusedDense, still live at %d", n.opType, i)
				}
				if n.opType == compute.OpTypeFusedDense {
					liveDense++
				}
			}
			if liveDense != 1 {
				t.Fatalf("expected 1 live FusedDense, got %d", liveDense)
			}

			outs, err := exec.Execute(params, nil, 0)
			if err != nil {
				t.Fatalf("Execute 1: %+v", err)
			}
			outs[0].Finalize()
			outs, err = exec.Execute(params, nil, 0)
			if err != nil {
				t.Fatalf("Execute 2: %+v", err)
			}
			defer outs[0].Finalize()
			got := bufferToFloat64s(t, outs[0])

			tol := 2e-4
			if tc.dt == dtypes.Float16 {
				tol = 6e-3
			}
			maxDiff := 0.0
			for m := range M {
				for n := range N {
					sum := bVals[n]
					for k := range K {
						wv := wVals[k*N+n]
						if tc.rhsConAx == 1 {
							wv = wVals[n*K+k]
						}
						sum += xVals[m*K+k] * wv
					}
					if tc.withAct {
						sum = 0.5 * sum * (1.0 + math.Erf(sum/math.Sqrt2))
					}
					if tc.withRes {
						sum = sum*sVals[n] + rVals[m*N+n]
					}
					if d := math.Abs(got[m*N+n] - sum); d > maxDiff {
						maxDiff = d
					}
				}
			}
			if maxDiff > tol {
				t.Errorf("%s: maxDiff=%g > tol=%g", tc.name, maxDiff, tol)
			}
		})
	}
}
