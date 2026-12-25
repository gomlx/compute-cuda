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

func TestFusedLayerNormWideAndSandwich(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	// 1. Wide trailing RMSNorm (normSize=6656, nVecs=1664 > 1024 for F32; nVecs=832 for F16/BF16).
	for _, dt := range []dtypes.DType{dtypes.Float32, dtypes.Float16, dtypes.BFloat16} {
		t.Run("Wide6656_"+dt.String(), func(t *testing.T) {
			const outer, normSize = 3, 6656
			const eps = 1e-6
			inShape := shapes.Make(dt, outer, normSize)
			gShape := shapes.Make(dt, normSize)

			xF32 := make([]float32, outer*normSize)
			gF32 := make([]float32, normSize)
			for i := range xF32 {
				xF32[i] = float32((i*31+7)%97-48) * 0.03
			}
			for i := range gF32 {
				gF32[i] = 0.5 + float32((i*13)%29)*0.02
			}

			bldr := b.Builder("ln_wide6656_" + dt.String())
			fn := bldr.Main()
			px, _ := fn.Parameter("x", inShape, nil)
			pg, _ := fn.Parameter("g", gShape, nil)
			out, err := fn.FusedLayerNorm(px, pg, nil, compute.FusedLayerNormConfig{Axes: []int{1}, Epsilon: eps, RMSNorm: true})
			if err != nil {
				t.Fatalf("FusedLayerNorm: %+v", err)
			}
			_ = fn.Return([]compute.Value{out}, nil)
			exec, err := bldr.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			xb := makeTypedBuf(t, b, dt, xF32, inShape)
			gb := makeTypedBuf(t, b, dt, gF32, gShape)
			defer xb.Finalize()
			defer gb.Finalize()

			tol := 1e-4
			if dt == dtypes.Float16 {
				tol = 5e-3
			} else if dt == dtypes.BFloat16 {
				tol = 2e-2
			}

			for iter := range 2 {
				outs, err := exec.Execute([]compute.Buffer{xb, gb}, []bool{false, false}, 0)
				if err != nil {
					t.Fatalf("iter %d Execute: %+v", iter, err)
				}
				got := bufferToFloat64s(t, outs[0])
				_ = outs[0].Finalize()
				for r := range outer {
					var sq float64
					for c := range normSize {
						v := float64(xF32[r*normSize+c])
						sq += v * v
					}
					inv := 1.0 / math.Sqrt(sq/float64(normSize)+eps)
					for c := range normSize {
						want := float64(xF32[r*normSize+c]) * inv * float64(gF32[c])
						if diff := math.Abs(got[r*normSize+c] - want); diff > tol || math.IsNaN(got[r*normSize+c]) {
							t.Fatalf("iter %d [%d,%d]: got %v want %v (diff %v > %v)", iter, r, c, got[r*normSize+c], want, diff, tol)
						}
					}
				}
			}
		})
	}

	// 2. Sandwich-norm fusion (PostNorm + ResidualAdd + NextPreNorm), both single-output
	//    (LayerNormResidualPostNorm) and dual-output (LayerNormResidualPostNormWriteSum).
	for _, dt := range []dtypes.DType{dtypes.Float32, dtypes.Float16, dtypes.BFloat16} {
		for _, writeSum := range []bool{false, true} {
			name := fmt.Sprintf("Sandwich_%s_WriteSum%v", dt, writeSum)
			t.Run(name, func(t *testing.T) {
				const outer, normSize = 2, 1024
				const eps1, eps2 = 1e-6, 1e-5
				inShape := shapes.Make(dt, 1, outer, normSize)
				gShape := shapes.Make(dt, normSize)

				xF32 := make([]float32, outer*normSize)
				resF32 := make([]float32, outer*normSize)
				g1F32 := make([]float32, normSize)
				g2F32 := make([]float32, normSize)
				for i := range xF32 {
					xF32[i] = float32((i*19+3)%89-44) * 0.03
					resF32[i] = float32((i*23+11)%83-41) * 0.025
				}
				for i := range normSize {
					g1F32[i] = 0.7 + float32((i*7)%23)*0.02
					g2F32[i] = 0.6 + float32((i*11)%19)*0.02
				}

				bldr := b.Builder(name)
				fn := bldr.Main()
				px, _ := fn.Parameter("x", inShape, nil)
				pres, _ := fn.Parameter("res", inShape, nil)
				pg1, _ := fn.Parameter("g1", gShape, nil)
				pg2, _ := fn.Parameter("g2", gShape, nil)

				ln1, err := fn.FusedLayerNorm(px, pg1, nil, compute.FusedLayerNormConfig{Axes: []int{2}, Epsilon: eps1, RMSNorm: true})
				if err != nil {
					t.Fatalf("ln1: %+v", err)
				}
				sum, err := fn.Add(ln1, pres)
				if err != nil {
					t.Fatalf("Add: %+v", err)
				}
				ln2, err := fn.FusedLayerNorm(sum, pg2, nil, compute.FusedLayerNormConfig{Axes: []int{2}, Epsilon: eps2, RMSNorm: true})
				if err != nil {
					t.Fatalf("ln2: %+v", err)
				}
				if writeSum {
					_ = fn.Return([]compute.Value{ln2, sum}, nil)
				} else {
					_ = fn.Return([]compute.Value{ln2}, nil)
				}
				execIface, err := bldr.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer execIface.Finalize()
				exec := execIface.(*Executable)

				fusedSandwich := false
				for _, node := range exec.mainFn.nodes {
					if exec.mainFn.live[node.id] && node.opType == compute.OpTypeFusedLayerNorm {
						p := node.data.(fusedLayerNormParams)
						if isLayerNormPostNorm(p.ResidualMode) {
							fusedSandwich = true
							if writeSum && p.ResidualMode != layerNormResidualPostNormWriteSum {
								t.Fatalf("expected PostNormWriteSum mode, got %d", p.ResidualMode)
							}
							if !writeSum && p.ResidualMode != layerNormResidualPostNorm {
								t.Fatalf("expected PostNorm mode, got %d", p.ResidualMode)
							}
						}
					}
				}
				if !fusedSandwich {
					t.Fatalf("expected sandwich-norm fusion to trigger")
				}

				xb := makeTypedBuf(t, b, dt, xF32, inShape)
				rb := makeTypedBuf(t, b, dt, resF32, inShape)
				g1b := makeTypedBuf(t, b, dt, g1F32, gShape)
				g2b := makeTypedBuf(t, b, dt, g2F32, gShape)
				defer xb.Finalize()
				defer rb.Finalize()
				defer g1b.Finalize()
				defer g2b.Finalize()

				tol := 2e-4
				if dt == dtypes.Float16 {
					tol = 8e-3
				} else if dt == dtypes.BFloat16 {
					tol = 3e-2
				}

				for iter := range 2 {
					outs, err := exec.Execute([]compute.Buffer{xb, rb, g1b, g2b}, []bool{false, false, false, false}, 0)
					if err != nil {
						t.Fatalf("iter %d Execute: %+v", iter, err)
					}
					gotOut := bufferToFloat64s(t, outs[0])
					_ = outs[0].Finalize()
					var gotSum []float64
					if writeSum {
						gotSum = bufferToFloat64s(t, outs[1])
						_ = outs[1].Finalize()
					}

					for r := range outer {
						var sq1 float64
						for c := range normSize {
							v := float64(xF32[r*normSize+c])
							sq1 += v * v
						}
						inv1 := 1.0 / math.Sqrt(sq1/float64(normSize)+eps1)
						rowSum := make([]float64, normSize)
						var sq2 float64
						for c := range normSize {
							s := float64(xF32[r*normSize+c])*inv1*float64(g1F32[c]) + float64(resF32[r*normSize+c])
							rowSum[c] = s
							sq2 += s * s
						}
						inv2 := 1.0 / math.Sqrt(sq2/float64(normSize)+eps2)
						for c := range normSize {
							wantOut := rowSum[c] * inv2 * float64(g2F32[c])
							if diff := math.Abs(gotOut[r*normSize+c] - wantOut); diff > tol || math.IsNaN(gotOut[r*normSize+c]) {
								t.Fatalf("iter %d out[%d,%d]: got %v want %v (diff %v > %v)", iter, r, c, gotOut[r*normSize+c], wantOut, diff, tol)
							}
							if writeSum {
								if diff := math.Abs(gotSum[r*normSize+c] - rowSum[c]); diff > tol || math.IsNaN(gotSum[r*normSize+c]) {
									t.Fatalf("iter %d sum[%d,%d]: got %v want %v (diff %v > %v)", iter, r, c, gotSum[r*normSize+c], rowSum[c], diff, tol)
								}
							}
						}
					}
				}
			})
		}
	}
}

func TestProducerToQ8SoAFusion(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	const K = 1024
	const N = 4352 // > 4096 so FusedQuantizedDense routes to SoA Q4_K M=1

	wBytesPerRow := (K / compute.GGMLQ4_K.ValuesPerBlock()) * compute.GGMLQ4_K.BytesPerBlock()
	w1Raw := makeDeterministicGGMLWeights(compute.GGMLQ4_K, N, K)
	w2Raw := make([]uint8, len(w1Raw))
	// Rotate rows by 1 so w2 differs from w1 while keeping valid FP16 (d, dmin) superblock headers.
	copy(w2Raw, w1Raw[wBytesPerRow:])
	copy(w2Raw[(N-1)*wBytesPerRow:], w1Raw[:wBytesPerRow])

	xF32 := make([]float32, K)
	resF32 := make([]float32, K)
	g1F32 := make([]float32, K)
	g2F32 := make([]float32, K)
	for i := range K {
		xF32[i] = float32((i*17+5)%61-30) * 0.04
		resF32[i] = float32((i*29+3)%59-29) * 0.03
		g1F32[i] = 0.8 + float32((i*7)%17)*0.02
		g2F32[i] = 0.08 + float32((i*11)%19)*0.004
	}

	for _, dt := range []dtypes.DType{dtypes.Float32, dtypes.Float16, dtypes.BFloat16} {
		for _, mode := range []string{"LayerNorm_Single", "Sandwich_Gated", "ActMul_Single"} {
			t.Run(mode+"_"+dt.String(), func(t *testing.T) {
				buildExec := func(quantizedMatmul bool) *Executable {
					bldr := b.Builder(fmt.Sprintf("q8fuse_%s_%s_%v", mode, dt, quantizedMatmul))
					fn := bldr.Main()
					inShape := shapes.Make(dt, 1, 1, K)
					gShape := shapes.Make(dt, K)
					wShape := shapes.Make(dtypes.Uint8, N, wBytesPerRow)
					px, _ := fn.Parameter("x", inShape, nil)
					pres, _ := fn.Parameter("res", inShape, nil)
					pg1, _ := fn.Parameter("g1", gShape, nil)
					pg2, _ := fn.Parameter("g2", gShape, nil)
					cw1, _ := fn.Constant(w1Raw, N, wBytesPerRow)
					cw2, _ := fn.Constant(w2Raw, N, wBytesPerRow)
					_ = wShape

					var prod compute.Value
					var err error
					switch mode {
					case "LayerNorm_Single":
						prod, err = fn.FusedLayerNorm(px, pg1, nil, compute.FusedLayerNormConfig{Axes: []int{2}, Epsilon: 1e-6, RMSNorm: true})
					case "Sandwich_Gated":
						ln1, e1 := fn.FusedLayerNorm(px, pg1, nil, compute.FusedLayerNormConfig{Axes: []int{2}, Epsilon: 1e-6, RMSNorm: true})
						if e1 != nil {
							t.Fatal(e1)
						}
						sum, e2 := fn.Add(ln1, pres)
						if e2 != nil {
							t.Fatal(e2)
						}
						prod, err = fn.FusedLayerNorm(sum, pg2, nil, compute.FusedLayerNormConfig{Axes: []int{2}, Epsilon: 1e-6, RMSNorm: true})
					case "ActMul_Single":
						act, e1 := fn.FusedActivation(px, compute.ActivationConfig{Type: compute.ActivationSigmoid})
						if e1 != nil {
							t.Fatal(e1)
						}
						prod, err = fn.Mul(act, pres)
					}
					if err != nil {
						t.Fatalf("producer: %+v", err)
					}
					prod2D, _ := fn.Reshape(prod, 1, K)

					qCfg := compute.FusedQuantizedDenseConfig{
						WeightLayout:       compute.DenseLayoutOutputsInput,
						WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: compute.GGMLQ4_K},
						QuantizedMatmul:    quantizedMatmul,
					}
					var out compute.Value
					if mode == "Sandwich_Gated" {
						d1, e1 := fn.FusedQuantizedDense(prod2D, cw1, nil, qCfg)
						d2, e2 := fn.FusedQuantizedDense(prod2D, cw2, nil, qCfg)
						if e1 != nil || e2 != nil {
							t.Fatalf("dense: %v %v", e1, e2)
						}
						a1, _ := fn.FusedActivation(d1, compute.ActivationConfig{Type: compute.ActivationSilu})
						out, err = fn.Mul(a1, d2)
					} else {
						out, err = fn.FusedQuantizedDense(prod2D, cw1, nil, qCfg)
					}
					if err != nil {
						t.Fatalf("consumer: %+v", err)
					}
					_ = fn.Return([]compute.Value{out}, nil)
					ex, err := bldr.Compile()
					if err != nil {
						t.Fatalf("Compile: %+v", err)
					}
					return ex.(*Executable)
				}

				execFused := buildExec(true)
				defer execFused.Finalize()
				execRef := buildExec(false)
				defer execRef.Finalize()

				// Verify producer Q8 emission was planned for the quantizedMatmul executable.
				emitted := 0
				for _, mode := range execFused.mainFn.lnEmitQ8SoA {
					if mode != q8EmitNone {
						emitted++
					}
				}
				if emitted != 1 {
					t.Fatalf("expected lnEmitQ8SoA count=1, got %d", emitted)
				}

				inShape := shapes.Make(dt, 1, 1, K)
				gShape := shapes.Make(dt, K)
				xb := makeTypedBuf(t, b, dt, xF32, inShape)
				rb := makeTypedBuf(t, b, dt, resF32, inShape)
				g1b := makeTypedBuf(t, b, dt, g1F32, gShape)
				g2b := makeTypedBuf(t, b, dt, g2F32, gShape)
				defer xb.Finalize()
				defer rb.Finalize()
				defer g1b.Finalize()
				defer g2b.Finalize()

				refOuts, err := execRef.Execute([]compute.Buffer{xb, rb, g1b, g2b}, []bool{false, false, false, false}, 0)
				if err != nil {
					t.Fatalf("ref Execute: %+v", err)
				}
				want := bufferToFloat64s(t, refOuts[0])
				_ = refOuts[0].Finalize()

				for iter := range 2 {
					outs, err := execFused.Execute([]compute.Buffer{xb, rb, g1b, g2b}, []bool{false, false, false, false}, 0)
					if err != nil {
						t.Fatalf("iter %d Execute: %+v", iter, err)
					}
					got := bufferToFloat64s(t, outs[0])
					_ = outs[0].Finalize()
					// Q8_1 quantization error vs float reference: check cosine similarity > 0.999.
					var dot, ng, nw float64
					for i := range want {
						if math.IsNaN(got[i]) || math.IsInf(got[i], 0) {
							t.Fatalf("iter %d invalid output[%d]=%v", iter, i, got[i])
						}
						dot += got[i] * want[i]
						ng += got[i] * got[i]
						nw += want[i] * want[i]
					}
					cos := dot / (math.Sqrt(ng*nw) + 1e-12)
					if cos < 0.999 {
						t.Fatalf("iter %d cosine similarity %.6f < 0.999", iter, cos)
					}
				}
			})
		}
	}
}

func TestQ8KMMQQ4KAndQ5K(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()
	if !b.devCtx.Info().SupportsInt8TensorCore() {
		t.Skip("requires sm_80+ for INT8 Tensor Core MMQ")
	}

	cases := []struct {
		name    string
		gt      compute.GGMLQuantType
		dt      dtypes.DType
		M, K, N int
		bias    bool
		act     compute.ActivationType
	}{
		{"Q4K_tiny_F32", compute.GGMLQ4_K, dtypes.Float32, 8, 512, 256, true, compute.ActivationSilu},
		{"Q4K_small_F16", compute.GGMLQ4_K, dtypes.Float16, 48, 512, 64, true, compute.ActivationGelu},
		{"Q4K_med_F32", compute.GGMLQ4_K, dtypes.Float32, 288, 512, 1024, false, compute.ActivationNone},
		{"Q4K_splitK_BF16", compute.GGMLQ4_K, dtypes.BFloat16, 32, 2048, 256, true, compute.ActivationNone},
		{"Q5K_tiny_F32", compute.GGMLQ5_K, dtypes.Float32, 12, 512, 192, false, compute.ActivationNone},
		{"Q5K_med_BF16", compute.GGMLQ5_K, dtypes.BFloat16, 128, 512, 512, true, compute.ActivationSilu},
		{"Q5K_splitK_F32", compute.GGMLQ5_K, dtypes.Float32, 24, 2048, 256, false, compute.ActivationNone},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			wBytesPerRow := (tc.K / tc.gt.ValuesPerBlock()) * tc.gt.BytesPerBlock()
			wRaw := makeDeterministicGGMLWeights(tc.gt, tc.N, tc.K)
			xF32 := make([]float32, tc.M*tc.K)
			for i := range xF32 {
				xF32[i] = float32((i*29+13)%73-36) * 0.03
			}
			biasF32 := make([]float32, tc.N)
			for i := range biasF32 {
				biasF32[i] = float32((i*7)%23-11) * 0.05
			}

			run := func(quantizedMatmul bool) []float64 {
				bldr := b.Builder(fmt.Sprintf("%s_%v", tc.name, quantizedMatmul))
				fn := bldr.Main()
				px, _ := fn.Parameter("x", shapes.Make(tc.dt, tc.M, tc.K), nil)
				cw, _ := fn.Constant(wRaw, tc.N, wBytesPerRow)
				var cb compute.Value
				if tc.bias {
					cb, _ = fn.Constant(float32ToTypedSlice(tc.dt, biasF32), tc.N)
				}
				cfg := compute.FusedQuantizedDenseConfig{
					WeightLayout:       compute.DenseLayoutOutputsInput,
					WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: tc.gt},
					Activation:         compute.ActivationConfig{Type: tc.act},
					QuantizedMatmul:    quantizedMatmul,
				}
				out, err := fn.FusedQuantizedDense(px, cw, cb, cfg)
				if err != nil {
					t.Fatalf("FusedQuantizedDense: %+v", err)
				}
				_ = fn.Return([]compute.Value{out}, nil)
				exec, err := bldr.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				xb := makeTypedBuf(t, b, tc.dt, xF32, shapes.Make(tc.dt, tc.M, tc.K))
				defer xb.Finalize()

				var res []float64
				for iter := range 2 {
					outs, err := exec.Execute([]compute.Buffer{xb}, []bool{false}, 0)
					if err != nil {
						t.Fatalf("iter %d Execute: %+v", iter, err)
					}
					res = bufferToFloat64s(t, outs[0])
					_ = outs[0].Finalize()
				}
				return res
			}

			want := run(false)
			got := run(true)
			var dot, ng, nw float64
			for i := range want {
				if math.IsNaN(got[i]) || math.IsInf(got[i], 0) {
					t.Fatalf("invalid output[%d]=%v", i, got[i])
				}
				dot += got[i] * want[i]
				ng += got[i] * got[i]
				nw += want[i] * want[i]
			}
			cos := dot / (math.Sqrt(ng*nw) + 1e-12)
			if cos < 0.998 {
				t.Fatalf("cosine similarity %.6f < 0.998", cos)
			}
		})
	}
}

func TestScalarCSEPass(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	bldr := b.Builder("scalar_cse_test")
	fn := bldr.Main()
	pPos, _ := fn.Parameter("pos", shapes.Make(dtypes.Int32), nil)

	// Build 12 identical sliding-window index expressions (Rem + Min + Add + BroadcastInDim).
	var rems []compute.Value
	for range 12 {
		cWin, _ := fn.Constant([]int32{512})
		cCap, _ := fn.Constant([]int32{2048})
		cOne, _ := fn.Constant([]int32{1})
		r, _ := fn.Rem(pPos, cWin)
		p1, _ := fn.Add(pPos, cOne)
		m, _ := fn.Min(p1, cCap)
		s, _ := fn.Add(r, m)
		bc, _ := fn.BroadcastInDim(s, shapes.Make(dtypes.Int32, 4), nil)
		rems = append(rems, bc)
	}
	acc := rems[0]
	for i := 1; i < len(rems); i++ {
		acc, _ = fn.Add(acc, rems[i])
	}
	_ = fn.Return([]compute.Value{acc}, nil)

	execIface, err := bldr.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	defer execIface.Finalize()
	exec := execIface.(*Executable)

	remCount, minCount := 0, 0
	for _, node := range exec.mainFn.nodes {
		if !exec.mainFn.live[node.id] {
			continue
		}
		if node.opType == compute.OpTypeRem {
			remCount++
		}
		if node.opType == compute.OpTypeMin {
			minCount++
		}
	}
	if remCount != 1 || minCount != 1 {
		t.Fatalf("expected ScalarCSE to deduplicate Rem/Min to 1 each, got Rem=%d Min=%d", remCount, minCount)
	}

	posBuf, _ := b.BufferFromFlatData(0, []int32{600}, shapes.Make(dtypes.Int32))
	defer posBuf.Finalize()
	outs, err := exec.Execute([]compute.Buffer{posBuf}, []bool{false}, 0)
	if err != nil {
		t.Fatalf("Execute: %+v", err)
	}
	got := make([]int32, 4)
	if err := outs[0].ToFlatData(got); err != nil {
		t.Fatal(err)
	}
	_ = outs[0].Finalize()
	// (600 % 512) + min(601, 2048) = 88 + 601 = 689; * 12 = 8268
	for i, v := range got {
		if v != 8268 {
			t.Fatalf("got[%d]=%d, want 8268", i, v)
		}
	}
}

func TestFuseAttentionQKVPrepInterleavedAndNoPE(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	const (
		B, numQH, numKVH, S, kvCap, D = 1, 8, 2, 1, 32, 64
		eps                           = 1e-6
	)

	// 1. Interleaved RoPE + Q/K RMSNorm + donated KV cache DUS (BSHD & BHSD).
	for _, dt := range []dtypes.DType{dtypes.Float32, dtypes.Float16, dtypes.BFloat16} {
		t.Run("Interleaved_BSHD_"+dt.String(), func(t *testing.T) {
			qShape := shapes.Make(dt, B, S, numQH, D)
			kvShape := shapes.Make(dt, B, S, numKVH, D)
			cacheShape := shapes.Make(dt, B, kvCap, numKVH, D)
			cShape := shapes.Make(dt, B, S, 1, D/2)
			gShape := shapes.Make(dt, D)

			qF32 := make([]float32, B*S*numQH*D)
			kF32 := make([]float32, B*S*numKVH*D)
			vF32 := make([]float32, B*S*numKVH*D)
			cosF32 := make([]float32, D/2)
			sinF32 := make([]float32, D/2)
			qgF32 := make([]float32, D)
			kgF32 := make([]float32, D)
			for i := range qF32 {
				qF32[i] = float32((i*13+5)%53-26) * 0.04
			}
			for i := range kF32 {
				kF32[i] = float32((i*17+3)%47-23) * 0.04
				vF32[i] = float32((i*19+7)%43-21) * 0.04
			}
			for i := range D / 2 {
				ang := float64(i) * 0.13
				cosF32[i] = float32(math.Cos(ang))
				sinF32[i] = float32(math.Sin(ang))
			}
			for i := range D {
				qgF32[i] = 0.8 + float32(i%11)*0.03
				kgF32[i] = 0.9 + float32(i%9)*0.02
			}

			bldr := b.Builder("qkv_interleaved_" + dt.String())
			fn := bldr.Main()
			pq, _ := fn.Parameter("q", qShape, nil)
			pk, _ := fn.Parameter("k", kvShape, nil)
			pv, _ := fn.Parameter("v", kvShape, nil)
			pcos, _ := fn.Parameter("cos", cShape, nil)
			psin, _ := fn.Parameter("sin", cShape, nil)
			pkc, _ := fn.Parameter("kcache", cacheShape, nil)
			pvc, _ := fn.Parameter("vcache", cacheShape, nil)
			ppos, _ := fn.Parameter("pos", shapes.Make(dtypes.Int32), nil)
			cqg, _ := fn.Constant(float32ToTypedSlice(dt, qgF32), D)
			ckg, _ := fn.Constant(float32ToTypedSlice(dt, kgF32), D)
			c0, _ := fn.Constant([]int32{0})

			qn, _ := fn.FusedLayerNorm(pq, cqg, nil, compute.FusedLayerNormConfig{Axes: []int{3}, Epsilon: eps, RMSNorm: true})
			kn, _ := fn.FusedLayerNorm(pk, ckg, nil, compute.FusedLayerNormConfig{Axes: []int{3}, Epsilon: eps, RMSNorm: true})
			qr, _ := fn.FusedRoPE(qn, pcos, psin, compute.FusedRoPEConfig{SeqAxis: 1, Interleaved: true})
			kr, _ := fn.FusedRoPE(kn, pcos, psin, compute.FusedRoPEConfig{SeqAxis: 1, Interleaved: true})
			kOut, _ := fn.DynamicUpdateSlice(pkc, kr, []compute.Value{c0, ppos, c0, c0})
			vOut, _ := fn.DynamicUpdateSlice(pvc, pv, []compute.Value{c0, ppos, c0, c0})
			_ = fn.Return([]compute.Value{qr, kOut, vOut}, nil)

			execIface, err := bldr.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer execIface.Finalize()
			exec := execIface.(*Executable)
			if len(exec.mainFn.fusedQKVPrep) != 1 {
				t.Fatalf("expected 1 interleaved fusedQKVPrep, got %d", len(exec.mainFn.fusedQKVPrep))
			}

			qb := makeTypedBuf(t, b, dt, qF32, qShape)
			kb := makeTypedBuf(t, b, dt, kF32, kvShape)
			vb := makeTypedBuf(t, b, dt, vF32, kvShape)
			cosb := makeTypedBuf(t, b, dt, cosF32, cShape)
			sinb := makeTypedBuf(t, b, dt, sinF32, cShape)
			kcb := makeTypedBuf(t, b, dt, make([]float32, B*kvCap*numKVH*D), cacheShape)
			vcb := makeTypedBuf(t, b, dt, make([]float32, B*kvCap*numKVH*D), cacheShape)
			posb, _ := b.BufferFromFlatData(0, []int32{5}, shapes.Make(dtypes.Int32))
			defer func() {
				_ = qb.Finalize()
				_ = kb.Finalize()
				_ = vb.Finalize()
				_ = cosb.Finalize()
				_ = sinb.Finalize()
				_ = posb.Finalize()
			}()
			_ = gShape

			outs, err := exec.Execute([]compute.Buffer{qb, kb, vb, cosb, sinb, kcb, vcb, posb}, []bool{false, false, false, false, false, true, true, false}, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			gotQ := bufferToFloat64s(t, outs[0])
			gotKC := bufferToFloat64s(t, outs[1])
			gotVC := bufferToFloat64s(t, outs[2])
			_ = outs[0].Finalize()
			_ = outs[1].Finalize()
			_ = outs[2].Finalize()

			tol := 2e-4
			if dt == dtypes.Float16 {
				tol = 5e-3
			} else if dt == dtypes.BFloat16 {
				tol = 2e-2
			}
			// Verify interleaved RoPE on Q head 0 and K head 0 at cache pos=5.
			checkInterleavedHead := func(label string, src, gamma []float32, got []float64) {
				var sq float64
				for d := range D {
					v := float64(src[d])
					sq += v * v
				}
				inv := 1.0 / math.Sqrt(sq/float64(D)+eps)
				for pair := range D / 2 {
					x0 := float64(src[2*pair]) * inv * float64(gamma[2*pair])
					x1 := float64(src[2*pair+1]) * inv * float64(gamma[2*pair+1])
					c, s := float64(cosF32[pair]), float64(sinF32[pair])
					w0 := x0*c - x1*s
					w1 := x0*s + x1*c
					if diff := math.Abs(got[2*pair] - w0); diff > tol {
						t.Fatalf("%s[%d]: got %v want %v (diff %v)", label, 2*pair, got[2*pair], w0, diff)
					}
					if diff := math.Abs(got[2*pair+1] - w1); diff > tol {
						t.Fatalf("%s[%d]: got %v want %v (diff %v)", label, 2*pair+1, got[2*pair+1], w1, diff)
					}
				}
			}
			checkInterleavedHead("Q", qF32[:D], qgF32, gotQ[:D])
			kOff := 5 * numKVH * D
			checkInterleavedHead("K@pos5", kF32[:D], kgF32, gotKC[kOff:kOff+D])
			for d := range D {
				if diff := math.Abs(gotVC[kOff+d] - float64(vF32[d])); diff > tol {
					t.Fatalf("V@pos5[%d]: got %v want %v", d, gotVC[kOff+d], vF32[d])
				}
			}
		})

		// 2. NoPE (Q/K RMSNorm + donated KV cache DUS without RoPE).
		t.Run("NoPE_BSHD_"+dt.String(), func(t *testing.T) {
			qShape := shapes.Make(dt, B, S, numQH, D)
			kvShape := shapes.Make(dt, B, S, numKVH, D)
			cacheShape := shapes.Make(dt, B, kvCap, numKVH, D)

			qF32 := make([]float32, B*S*numQH*D)
			kF32 := make([]float32, B*S*numKVH*D)
			vF32 := make([]float32, B*S*numKVH*D)
			qgF32 := make([]float32, D)
			kgF32 := make([]float32, D)
			for i := range qF32 {
				qF32[i] = float32((i*11+3)%49-24) * 0.04
			}
			for i := range kF32 {
				kF32[i] = float32((i*13+7)%43-21) * 0.04
				vF32[i] = float32((i*23+1)%41-20) * 0.04
			}
			for i := range D {
				qgF32[i] = 0.75 + float32(i%7)*0.03
				kgF32[i] = 0.85 + float32(i%5)*0.04
			}

			bldr := b.Builder("qkv_nope_" + dt.String())
			fn := bldr.Main()
			pq, _ := fn.Parameter("q", qShape, nil)
			pk, _ := fn.Parameter("k", kvShape, nil)
			pv, _ := fn.Parameter("v", kvShape, nil)
			pkc, _ := fn.Parameter("kcache", cacheShape, nil)
			pvc, _ := fn.Parameter("vcache", cacheShape, nil)
			ppos, _ := fn.Parameter("pos", shapes.Make(dtypes.Int32), nil)
			cqg, _ := fn.Constant(float32ToTypedSlice(dt, qgF32), D)
			ckg, _ := fn.Constant(float32ToTypedSlice(dt, kgF32), D)
			c0, _ := fn.Constant([]int32{0})

			qn, _ := fn.FusedLayerNorm(pq, cqg, nil, compute.FusedLayerNormConfig{Axes: []int{3}, Epsilon: eps, RMSNorm: true})
			kn, _ := fn.FusedLayerNorm(pk, ckg, nil, compute.FusedLayerNormConfig{Axes: []int{3}, Epsilon: eps, RMSNorm: true})
			kOut, _ := fn.DynamicUpdateSlice(pkc, kn, []compute.Value{c0, ppos, c0, c0})
			vOut, _ := fn.DynamicUpdateSlice(pvc, pv, []compute.Value{c0, ppos, c0, c0})
			_ = fn.Return([]compute.Value{qn, kOut, vOut}, nil)

			execIface, err := bldr.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer execIface.Finalize()
			exec := execIface.(*Executable)
			if len(exec.mainFn.fusedQKVPrep) != 1 {
				t.Fatalf("expected 1 NoPE fusedQKVPrep, got %d", len(exec.mainFn.fusedQKVPrep))
			}

			qb := makeTypedBuf(t, b, dt, qF32, qShape)
			kb := makeTypedBuf(t, b, dt, kF32, kvShape)
			vb := makeTypedBuf(t, b, dt, vF32, kvShape)
			kcb := makeTypedBuf(t, b, dt, make([]float32, B*kvCap*numKVH*D), cacheShape)
			vcb := makeTypedBuf(t, b, dt, make([]float32, B*kvCap*numKVH*D), cacheShape)
			posb, _ := b.BufferFromFlatData(0, []int32{7}, shapes.Make(dtypes.Int32))
			defer func() {
				_ = qb.Finalize()
				_ = kb.Finalize()
				_ = vb.Finalize()
				_ = posb.Finalize()
			}()

			outs, err := exec.Execute([]compute.Buffer{qb, kb, vb, kcb, vcb, posb}, []bool{false, false, false, true, true, false}, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			gotQ := bufferToFloat64s(t, outs[0])
			gotKC := bufferToFloat64s(t, outs[1])
			gotVC := bufferToFloat64s(t, outs[2])
			_ = outs[0].Finalize()
			_ = outs[1].Finalize()
			_ = outs[2].Finalize()

			tol := 2e-4
			if dt == dtypes.Float16 {
				tol = 5e-3
			} else if dt == dtypes.BFloat16 {
				tol = 2e-2
			}
			checkRMSHead := func(label string, src, gamma []float32, got []float64) {
				var sq float64
				for d := range D {
					v := float64(src[d])
					sq += v * v
				}
				inv := 1.0 / math.Sqrt(sq/float64(D)+eps)
				for d := range D {
					w := float64(src[d]) * inv * float64(gamma[d])
					if diff := math.Abs(got[d] - w); diff > tol {
						t.Fatalf("%s[%d]: got %v want %v (diff %v)", label, d, got[d], w, diff)
					}
				}
			}
			checkRMSHead("NoPE_Q", qF32[:D], qgF32, gotQ[:D])
			kOff := 7 * numKVH * D
			checkRMSHead("NoPE_K@pos7", kF32[:D], kgF32, gotKC[kOff:kOff+D])
			for d := range D {
				if diff := math.Abs(gotVC[kOff+d] - float64(vF32[d])); diff > tol {
					t.Fatalf("NoPE_V@pos7[%d]: got %v want %v", d, gotVC[kOff+d], vF32[d])
				}
			}
		})
	}
}

func TestSDPACausalBoundedAndQueryTiledBSHD(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	// Covers:
	// - Causal-bounded effTotalKV = min(KV, S) when KV=2048 > S=64 (GQA 32:2, BSHD).
	// - Query-tiled BSHD (S=1024, KV=1024, H=32, KVH=2, D=128 -> scoresBytes=128 MiB > 32 MiB)
	//   and warp softmax register cache up to kvLen=1024.
	cases := []struct {
		name      string
		dt        dtypes.DType
		S, KV     int
		H, KVH, D int
	}{
		{"CausalBounded_F32", dtypes.Float32, 64, 2048, 32, 2, 128},
		{"CausalBounded_BF16", dtypes.BFloat16, 64, 2048, 32, 2, 128},
		{"QueryTiled1024_F32", dtypes.Float32, 1024, 1024, 32, 2, 128},
		{"QueryTiled1024_F16", dtypes.Float16, 1024, 1024, 32, 2, 128},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			qShape := shapes.Make(tc.dt, 1, tc.S, tc.H, tc.D)
			kvShape := shapes.Make(tc.dt, 1, tc.KV, tc.KVH, tc.D)
			scale := 1.0 / math.Sqrt(float64(tc.D))

			qF32 := make([]float32, tc.S*tc.H*tc.D)
			kF32 := make([]float32, tc.KV*tc.KVH*tc.D)
			vF32 := make([]float32, tc.KV*tc.KVH*tc.D)
			for i := range qF32 {
				qF32[i] = float32((i*17+3)%41-20) * 0.03
			}
			for i := range kF32 {
				kF32[i] = float32((i*13+5)%37-18) * 0.03
				vF32[i] = float32((i*11+7)%43-21) * 0.03
			}
			// Inject extreme values beyond S in K/V to verify causal clamping never reads k >= S.
			if tc.KV > tc.S {
				for pos := tc.S; pos < tc.KV; pos++ {
					for kh := range tc.KVH {
						base := (pos*tc.KVH + kh) * tc.D
						for d := range tc.D {
							kF32[base+d] = 1e4
							vF32[base+d] = 1e4
						}
					}
				}
			}

			bldr := b.Builder("sdpa_" + tc.name)
			fn := bldr.Main()
			pq, _ := fn.Parameter("q", qShape, nil)
			pk, _ := fn.Parameter("k", kvShape, nil)
			pv, _ := fn.Parameter("v", kvShape, nil)
			out, _, err := fn.FusedScaledDotProductAttention(pq, pk, pv, compute.AttentionAxesLayoutBSHD, &compute.ScaledDotProductAttentionConfig{
				Scale:  scale,
				Causal: true,
			})
			if err != nil {
				t.Fatalf("FusedSDPA: %+v", err)
			}
			_ = fn.Return([]compute.Value{out}, nil)
			exec, err := bldr.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			qb := makeTypedBuf(t, b, tc.dt, qF32, qShape)
			kb := makeTypedBuf(t, b, tc.dt, kF32, kvShape)
			vb := makeTypedBuf(t, b, tc.dt, vF32, kvShape)
			defer qb.Finalize()
			defer kb.Finalize()
			defer vb.Finalize()

			outs, err := exec.Execute([]compute.Buffer{qb, kb, vb}, []bool{false, false, false}, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			got := bufferToFloat64s(t, outs[0])
			_ = outs[0].Finalize()

			tol := 2e-3
			if tc.dt == dtypes.Float16 {
				tol = 1e-2
			} else if tc.dt == dtypes.BFloat16 {
				tol = 4e-2
			}
			// Spot-check first, middle, and last query positions across several heads.
			gqa := tc.H / tc.KVH
			for _, qPos := range []int{0, tc.S / 2, tc.S - 1} {
				for _, h := range []int{0, gqa - 1, gqa, tc.H - 1} {
					kh := h / gqa
					qBase := (qPos*tc.H + h) * tc.D
					scores := make([]float64, qPos+1)
					maxS := -math.MaxFloat64
					for kPos := 0; kPos <= qPos; kPos++ {
						kBase := (kPos*tc.KVH + kh) * tc.D
						var dot float64
						for d := range tc.D {
							dot += float64(qF32[qBase+d]) * float64(kF32[kBase+d])
						}
						s := dot * scale
						scores[kPos] = s
						if s > maxS {
							maxS = s
						}
					}
					var sumExp float64
					for kPos := range scores {
						scores[kPos] = math.Exp(scores[kPos] - maxS)
						sumExp += scores[kPos]
					}
					for d := range tc.D {
						var want float64
						for kPos := range scores {
							vBase := (kPos*tc.KVH + kh) * tc.D
							want += (scores[kPos] / sumExp) * float64(vF32[vBase+d])
						}
						g := got[qBase+d]
						if diff := math.Abs(g - want); diff > tol || math.IsNaN(g) {
							t.Fatalf("qPos=%d h=%d d=%d: got %v want %v (diff %v > %v)", qPos, h, d, g, want, diff, tol)
						}
					}
				}
			}
		})
	}
}

func TestQ4KM1SoA1RowAnd2RowAndArenaEstimate(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	// Exercise both 1-row/warp (N=4352 <= 64*SMs, K<=8192) and 2-rows/warp (N=12288 > 64*SMs or K>8192)
	// plus verify estimateGraphArenaBytes stays tight for M=1 Q4_K (does not overestimate dequant [N,K] buffer).
	const K = 512
	const N1 = 4352
	const N2 = 12288
	wBytesPerRow := (K / compute.GGMLQ4_K.ValuesPerBlock()) * compute.GGMLQ4_K.BytesPerBlock()
	w1Raw := makeDeterministicGGMLWeights(compute.GGMLQ4_K, N1, K)
	w2Raw := makeDeterministicGGMLWeights(compute.GGMLQ4_K, N2, K)

	bldr := b.Builder("q4k_m1_soa_arena")
	fn := bldr.Main()
	px, _ := fn.Parameter("x", shapes.Make(dtypes.Float32, 1, K), nil)
	cw1, _ := fn.Constant(w1Raw, N1, wBytesPerRow)
	cw2, _ := fn.Constant(w2Raw, N2, wBytesPerRow)
	qCfg := compute.FusedQuantizedDenseConfig{
		WeightLayout:       compute.DenseLayoutOutputsInput,
		WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: compute.GGMLQ4_K},
		QuantizedMatmul:    true,
	}
	y1, err := fn.FusedQuantizedDense(px, cw1, nil, qCfg)
	if err != nil {
		t.Fatal(err)
	}
	y2, err := fn.FusedQuantizedDense(px, cw2, nil, qCfg)
	if err != nil {
		t.Fatal(err)
	}
	_ = fn.Return([]compute.Value{y1, y2}, nil)
	execIface, err := bldr.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	defer execIface.Finalize()
	exec := execIface.(*Executable)

	estBytes := estimateGraphArenaBytes(exec.mainFn, []shapes.Shape{shapes.Make(dtypes.Float32, 1, K)}, 0)
	// If it falsely estimated FP32/BF16 dequantization of (N1+N2)*K, it would be > 16 MiB;
	// accurate M=1 SoA estimate should be well under 2 MiB.
	if estBytes > 2<<20 {
		t.Fatalf("estimateGraphArenaBytes over-estimated M=1 Q4_K arena: %d bytes (want <= 2 MiB)", estBytes)
	}

	xF32 := make([]float32, K)
	for i := range K {
		xF32[i] = float32((i*13+5)%47-23) * 0.04
	}
	xb := makeTypedBuf(t, b, dtypes.Float32, xF32, shapes.Make(dtypes.Float32, 1, K))
	defer xb.Finalize()

	for iter := range 2 {
		outs, err := exec.Execute([]compute.Buffer{xb}, []bool{false}, 0)
		if err != nil {
			t.Fatalf("iter %d Execute: %+v", iter, err)
		}
		g1 := bufferToFloat64s(t, outs[0])
		g2 := bufferToFloat64s(t, outs[1])
		_ = outs[0].Finalize()
		_ = outs[1].Finalize()
		if len(g1) != N1 || len(g2) != N2 {
			t.Fatalf("unexpected output lengths %d, %d", len(g1), len(g2))
		}
		for i, v := range g1 {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				t.Fatalf("y1[%d]=%v", i, v)
			}
		}
		for i, v := range g2 {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				t.Fatalf("y2[%d]=%v", i, v)
			}
		}
	}
}

func TestFuseAttentionQKVPrepDynamicShapes(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	const (
		B      = 1
		Hq     = 4
		Hkv    = 2
		D      = 64
		halfD  = 32
		kvCap  = 32
		eps    = 1e-6
	)

	type modeCase struct {
		name        string
		dt          dtypes.DType
		interleaved bool
		nope        bool
		bhsd        bool
	}
	cases := []modeCase{
		{"F32_SplitHalf_BSHD", dtypes.Float32, false, false, false},
		{"BF16_Interleaved_BSHD", dtypes.BFloat16, true, false, false},
		{"F16_SplitHalf_BHSD", dtypes.Float16, false, false, true},
		{"F32_NoPE_BSHD", dtypes.Float32, false, true, false},
		{"BF16_NoPE_BHSD", dtypes.BFloat16, false, true, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			seqAxis := 1
			if tc.bhsd {
				seqAxis = 2
			}
			// Build dynamic-S graph: Q [B, -1, Hq*D], K [B, -1, Hkv*D], V [B, -1, Hkv*D],
			// DynamicReshape -> [B, -1, H, D] (+ optional Transpose for BHSD) -> RMSNorm -> RoPE -> K/V DUS.
			bld := b.Builder("dyn_qkv_" + tc.name)
			fn := bld.Main()
			pqFlat, _ := fn.Parameter("q_in", shapes.MakeDynamic(tc.dt, []int{B, -1, Hq * D}, []string{"", "S", ""}), nil)
			pkFlat, _ := fn.Parameter("k_in", shapes.MakeDynamic(tc.dt, []int{B, -1, Hkv * D}, []string{"", "S", ""}), nil)
			pvFlat, _ := fn.Parameter("v_in", shapes.MakeDynamic(tc.dt, []int{B, -1, Hkv * D}, []string{"", "S", ""}), nil)
			var cacheShape shapes.Shape
			if tc.bhsd {
				cacheShape = shapes.Make(tc.dt, B, Hkv, kvCap, D)
			} else {
				cacheShape = shapes.Make(tc.dt, B, kvCap, Hkv, D)
			}
			pkCache, _ := fn.Parameter("k_cache", cacheShape, nil)
			pvCache, _ := fn.Parameter("v_cache", cacheShape, nil)
			pPos, _ := fn.Parameter("pos", shapes.Make(dtypes.Int32), nil)
			var pCos, pSin compute.Value
			if !tc.nope {
				pCos, _ = fn.Parameter("cos", shapes.MakeDynamic(tc.dt, []int{-1, halfD}, []string{"S", ""}), nil)
				pSin, _ = fn.Parameter("sin", shapes.MakeDynamic(tc.dt, []int{-1, halfD}, []string{"S", ""}), nil)
			}

			sDim, err := fn.DynamicDimensionSize(pqFlat, 1)
			if err != nil {
				t.Fatal(err)
			}
			q4d, err := fn.DynamicReshape(pqFlat,
				compute.DynamicDimensionSpec{Static: B},
				compute.DynamicDimensionSpec{Name: "S", Value: sDim},
				compute.DynamicDimensionSpec{Static: Hq},
				compute.DynamicDimensionSpec{Static: D},
			)
			if err != nil {
				t.Fatal(err)
			}
			k4d, err := fn.DynamicReshape(pkFlat,
				compute.DynamicDimensionSpec{Static: B},
				compute.DynamicDimensionSpec{Name: "S", Value: sDim},
				compute.DynamicDimensionSpec{Static: Hkv},
				compute.DynamicDimensionSpec{Static: D},
			)
			if err != nil {
				t.Fatal(err)
			}
			v4d, err := fn.DynamicReshape(pvFlat,
				compute.DynamicDimensionSpec{Static: B},
				compute.DynamicDimensionSpec{Name: "S", Value: sDim},
				compute.DynamicDimensionSpec{Static: Hkv},
				compute.DynamicDimensionSpec{Static: D},
			)
			if err != nil {
				t.Fatal(err)
			}
			if tc.bhsd {
				q4d, _ = fn.Transpose(q4d, 0, 2, 1, 3)
				k4d, _ = fn.Transpose(k4d, 0, 2, 1, 3)
				v4d, _ = fn.Transpose(v4d, 0, 2, 1, 3)
			}

			qgVals := make([]float32, D)
			kgVals := make([]float32, D)
			qgF64 := make([]float64, D)
			kgF64 := make([]float64, D)
			for i := range D {
				qgVals[i] = 0.8 + 0.01*float32(i)
				kgVals[i] = 1.1 - 0.005*float32(i)
				qgF64[i] = float64(qgVals[i])
				kgF64[i] = float64(kgVals[i])
			}
			cQG, _ := fn.Constant(floatSliceForDType(tc.dt, qgF64), D)
			cKG, _ := fn.Constant(floatSliceForDType(tc.dt, kgF64), D)

			qNorm, err := fn.FusedLayerNorm(q4d, cQG, nil, compute.FusedLayerNormConfig{Axes: []int{3}, Epsilon: eps, RMSNorm: true})
			if err != nil {
				t.Fatal(err)
			}
			kNorm, err := fn.FusedLayerNorm(k4d, cKG, nil, compute.FusedLayerNormConfig{Axes: []int{3}, Epsilon: eps, RMSNorm: true})
			if err != nil {
				t.Fatal(err)
			}

			qReady, kReady := qNorm, kNorm
			if !tc.nope {
				rcfg := compute.FusedRoPEConfig{SeqAxis: seqAxis, Interleaved: tc.interleaved}
				qReady, err = fn.FusedRoPE(qNorm, pCos, pSin, rcfg)
				if err != nil {
					t.Fatal(err)
				}
				kReady, err = fn.FusedRoPE(kNorm, pCos, pSin, rcfg)
				if err != nil {
					t.Fatal(err)
				}
			}

			z0, _ := fn.Constant([]int32{0})
			var starts []compute.Value
			if tc.bhsd {
				starts = []compute.Value{z0, z0, pPos, z0}
			} else {
				starts = []compute.Value{z0, pPos, z0, z0}
			}
			kOut, err := fn.DynamicUpdateSlice(pkCache, kReady, starts)
			if err != nil {
				t.Fatal(err)
			}
			vOut, err := fn.DynamicUpdateSlice(pvCache, v4d, starts)
			if err != nil {
				t.Fatal(err)
			}
			if err := fn.Return([]compute.Value{qReady, kOut, vOut}, nil); err != nil {
				t.Fatal(err)
			}
			execI, err := bld.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer execI.Finalize()
			exec := execI.(*Executable)
			if len(exec.mainFn.fusedQKVPrep) != 1 {
				t.Fatalf("expected 1 dynamic fusedQKVPrep, got %d", len(exec.mainFn.fusedQKVPrep))
			}

			// Execute at two distinct runtime sequence lengths (S=5, pos=2 and S=13, pos=7) and compare vs CPU reference!
			for _, runCase := range [][2]int{{5, 2}, {13, 7}} {
				S, pos := runCase[0], runCase[1]
				qF32 := make([]float32, B*S*Hq*D)
				kF32 := make([]float32, B*S*Hkv*D)
				vF32 := make([]float32, B*S*Hkv*D)
				for i := range qF32 {
					qF32[i] = float32((i%23)-11) * 0.07
				}
				for i := range kF32 {
					kF32[i] = float32((i%19)-9) * 0.08
					vF32[i] = float32((i%17)-8) * 0.06
				}
				kcF32 := make([]float32, cacheShape.Size())
				vcF32 := make([]float32, cacheShape.Size())

				bq := makeTypedBuf(t, b, tc.dt, qF32, shapes.Make(tc.dt, B, S, Hq*D))
				bkBuf := makeTypedBuf(t, b, tc.dt, kF32, shapes.Make(tc.dt, B, S, Hkv*D))
				bvBuf := makeTypedBuf(t, b, tc.dt, vF32, shapes.Make(tc.dt, B, S, Hkv*D))
				bkc := makeTypedBuf(t, b, tc.dt, kcF32, cacheShape)
				bvc := makeTypedBuf(t, b, tc.dt, vcF32, cacheShape)
				bPos, _ := b.BufferFromFlatData(0, []int32{int32(pos)}, shapes.Make(dtypes.Int32))
				ins := []compute.Buffer{bq, bkBuf, bvBuf, bkc, bvc, bPos}
				var cosF32, sinF32 []float32
				var bCos, bSin compute.Buffer
				if !tc.nope {
					cosF32 = make([]float32, S*halfD)
					sinF32 = make([]float32, S*halfD)
					for s := range S {
						for d := range halfD {
							ang := float64(s+1) * float64(d+1) * 0.03
							cosF32[s*halfD+d] = float32(math.Cos(ang))
							sinF32[s*halfD+d] = float32(math.Sin(ang))
						}
					}
					bCos = makeTypedBuf(t, b, tc.dt, cosF32, shapes.Make(tc.dt, S, halfD))
					bSin = makeTypedBuf(t, b, tc.dt, sinF32, shapes.Make(tc.dt, S, halfD))
					ins = append(ins, bCos, bSin)
				}

				outs, err := exec.Execute(ins, nil, 0)
				if err != nil {
					t.Fatalf("Execute(S=%d, pos=%d): %+v", S, pos, err)
				}
				gotQ := bufferToFloat64s(t, outs[0])
				gotK := bufferToFloat64s(t, outs[1])
				gotV := bufferToFloat64s(t, outs[2])

				// Compute CPU reference for Q and K/V cache slices.
				refHead := func(src []float32, H int, gamma []float32, h, s int) []float64 {
					base := (s*H + h) * D
					var sumSq float64
					for d := range D {
						v := float64(src[base+d])
						sumSq += v * v
					}
					invRms := 1.0 / math.Sqrt(sumSq/float64(D)+eps)
					res := make([]float64, D)
					for d := range D {
						res[d] = float64(src[base+d]) * invRms * float64(gamma[d])
					}
					if !tc.nope {
						for d := range halfD {
							i0, i1 := d, d+halfD
							if tc.interleaved {
								i0, i1 = 2*d, 2*d+1
							}
							c := float64(cosF32[s*halfD+d])
							sn := float64(sinF32[s*halfD+d])
							a, bv := res[i0], res[i1]
							res[i0] = a*c - bv*sn
							res[i1] = bv*c + a*sn
						}
					}
					return res
				}
				tol := 1e-4
				if tc.dt != dtypes.Float32 {
					tol = 2.5e-2
				}
				for s := range S {
					for h := range Hq {
						want := refHead(qF32, Hq, qgVals, h, s)
						var off int
						if tc.bhsd {
							off = (h*S + s) * D
						} else {
							off = (s*Hq + h) * D
						}
						for d := range D {
							if diff := math.Abs(gotQ[off+d] - want[d]); diff > tol {
								t.Fatalf("S=%d Q[s=%d,h=%d,d=%d]: got=%v want=%v diff=%v", S, s, h, d, gotQ[off+d], want[d], diff)
							}
						}
					}
					for h := range Hkv {
						wantK := refHead(kF32, Hkv, kgVals, h, s)
						var off int
						if tc.bhsd {
							off = (h*kvCap + (pos + s)) * D
						} else {
							off = ((pos+s)*Hkv + h) * D
						}
						vBase := (s*Hkv + h) * D
						for d := range D {
							if diff := math.Abs(gotK[off+d] - wantK[d]); diff > tol {
								t.Fatalf("S=%d K[s=%d,h=%d,d=%d]: got=%v want=%v diff=%v", S, s, h, d, gotK[off+d], wantK[d], diff)
							}
							if diff := math.Abs(gotV[off+d] - float64(vF32[vBase+d])); diff > tol {
								t.Fatalf("S=%d V[s=%d,h=%d,d=%d]: got=%v want=%v diff=%v", S, s, h, d, gotV[off+d], vF32[vBase+d], diff)
							}
						}
					}
				}

				for _, o := range outs {
					_ = o.Finalize()
				}
				for _, ib := range ins {
					_ = ib.Finalize()
				}
			}
		})
	}
}

// TestHalfPrecisionF32NormWeightsAndDecomposedFusion verifies native Float32 gamma/beta
// support on Float16/BFloat16 FusedLayerNorm (warp, block, scalar, mid-axis, sandwich-norm),
// FusedQKVPrep (with Float32 Q/K gamma + cos/sin), and FuseDecomposedNorm collapsing
// mixed-precision F16/BF16 -> F32 -> Div(x, Sqrt(Mean(x^2)+eps)) * (gamma+off) -> F16/BF16
// directly into FusedLayerNorm and downstream Sandwich-Norm under CUDA Graphs.
func TestHalfPrecisionF32NormWeightsAndDecomposedFusion(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	for _, dt := range []dtypes.DType{dtypes.Float16, dtypes.BFloat16} {
		tol := 0.03
		if dt == dtypes.BFloat16 {
			tol = 0.06
		}
		t.Run(dt.String(), func(t *testing.T) {
			// 1. Direct FusedLayerNorm (warp D=128, block D=1024, odd scalar D=13, mid-axis [2,16,8])
			// with Float32 gamma & beta.
			for _, cfg := range []struct {
				name    string
				dims    []int
				axes    []int
				rms     bool
				hasBeta bool
				gOff    float64
			}{
				{"Warp_RMSNorm_D128", []int{4, 128}, []int{1}, true, false, 1.0},
				{"Block_LayerNorm_D1024", []int{3, 1024}, []int{1}, false, true, 0.0},
				{"Scalar_RMSNorm_D13", []int{2, 13}, []int{1}, true, false, 0.5},
				{"MidAxis_LayerNorm_2x16x8", []int{2, 16, 8}, []int{1}, false, true, 0.0},
			} {
				t.Run(cfg.name, func(t *testing.T) {
					bld := b.Builder("f32norm_" + dt.String() + "_" + cfg.name)
					fn := bld.Main()
					xShape := shapes.Make(dt, cfg.dims...)
					normDim := cfg.dims[cfg.axes[0]]
					px, _ := fn.Parameter("x", xShape, nil)
					gF32 := make([]float32, normDim)
					bF32 := make([]float32, normDim)
					for i := range normDim {
						gF32[i] = 0.7 + 0.01*float32(i%31)
						bF32[i] = -0.2 + 0.005*float32(i%23)
					}
					cG, _ := fn.Constant(gF32, normDim)
					var cB compute.Value
					if cfg.hasBeta {
						cB, _ = fn.Constant(bF32, normDim)
					}
					y, err := fn.FusedLayerNorm(px, cG, cB, compute.FusedLayerNormConfig{
						Axes:               cfg.axes,
						Epsilon:            1e-5,
						RMSNorm:            cfg.rms,
						GammaOffset:        cfg.gOff,
						NormalizationDType: dtypes.Float32,
					})
					if err != nil {
						t.Fatalf("FusedLayerNorm: %+v", err)
					}
					if err := fn.Return([]compute.Value{y}, nil); err != nil {
						t.Fatal(err)
					}
					exec, err := bld.Compile()
					if err != nil {
						t.Fatalf("Compile: %+v", err)
					}
					defer exec.Finalize()

					xF32 := make([]float32, xShape.Size())
					for i := range xF32 {
						xF32[i] = float32(((i*7 + 3) % 29) - 14) * 0.11
					}
					bx := makeTypedBuf(t, b, dt, xF32, xShape)
					defer bx.Finalize()
					// Read back quantized input so reference matches exact input values.
					xIn := bufferToFloat64s(t, bx)

					var got []float64
					for range 2 {
						outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
						if err != nil {
							t.Fatalf("Execute: %+v", err)
						}
						got = bufferToFloat64s(t, outs[0])
						_ = outs[0].Finalize()
					}

					// CPU reference for arbitrary single axis.
					outer, inner := 1, 1
					for a := 0; a < cfg.axes[0]; a++ {
						outer *= cfg.dims[a]
					}
					for a := cfg.axes[0] + 1; a < len(cfg.dims); a++ {
						inner *= cfg.dims[a]
					}
					for o := range outer {
						for in := range inner {
							mean := 0.0
							if !cfg.rms {
								for k := range normDim {
									mean += xIn[(o*normDim+k)*inner+in]
								}
								mean /= float64(normDim)
							}
							sq := 0.0
							for k := range normDim {
								d := xIn[(o*normDim+k)*inner+in] - mean
								sq += d * d
							}
							invStd := 1.0 / math.Sqrt(sq/float64(normDim)+1e-5)
							for k := range normDim {
								idx := (o*normDim+k)*inner + in
								want := (xIn[idx] - mean) * invStd * (float64(gF32[k]) + cfg.gOff)
								if cfg.hasBeta {
									want += float64(bF32[k])
								}
								if diff := math.Abs(got[idx] - want); diff > tol {
									t.Fatalf("idx=%d got=%v want=%v diff=%v", idx, got[idx], want, diff)
								}
							}
						}
					}
				})
			}

			// 2. FuseDecomposedNorm (rmsNormDecomposed F16/BF16 -> F32 -> F16/BF16 with Float32 gamma+offset)
			//    + FuseLayerNormResidual Sandwich-Norm (PostNorm + ResidualAdd + PreNorm WriteSum).
			t.Run("DecomposedRMSNormToSandwichNorm", func(t *testing.T) {
				const M, D = 5, 1024
				const eps1, eps2 = 1e-8, 1e-5
				bld := b.Builder("decomposed_sandwich_" + dt.String())
				fn := bld.Main()
				px, _ := fn.Parameter("x", shapes.Make(dt, M, D), nil)
				pres, _ := fn.Parameter("res", shapes.Make(dt, M, D), nil)
				g1 := make([]float32, D)
				g2 := make([]float32, D)
				for i := range D {
					g1[i] = 0.6 + 0.004*float32(i%29)
					g2[i] = 0.9 - 0.003*float32(i%37)
				}
				cG1, _ := fn.Constant(g1, D)
				cG2, _ := fn.Constant(g2, D)

				buildDecomposedRMS := func(inp compute.Value, gamma compute.Value, eps, gOff float64) compute.Value {
					xf, _ := fn.ConvertDType(inp, dtypes.Float32)
					sq, _ := fn.Mul(xf, xf)
					sum, _ := fn.ReduceSum(sq, 1)
					sumKeep, _ := fn.Reshape(sum, M, 1)
					cInvD, _ := fn.Constant([]float32{float32(1.0 / float64(D))})
					invDB, _ := fn.BroadcastInDim(cInvD, shapes.Make(dtypes.Float32, M, 1), nil)
					mean, _ := fn.Mul(sumKeep, invDB)
					cEps, _ := fn.Constant([]float32{float32(eps)})
					epsB, _ := fn.BroadcastInDim(cEps, shapes.Make(dtypes.Float32, M, 1), nil)
					addE, _ := fn.Add(mean, epsB)
					rms, _ := fn.Sqrt(addE)
					rmsB, _ := fn.BroadcastInDim(rms, shapes.Make(dtypes.Float32, M, D), []int{0, 1})
					normed, _ := fn.Div(xf, rmsB)
					scale := gamma
					if gOff != 0 {
						cOff, _ := fn.Constant([]float32{float32(gOff)})
						offB, _ := fn.BroadcastInDim(cOff, shapes.Make(dtypes.Float32, D), nil)
						scale, _ = fn.Add(scale, offB)
					}
					scaleR, _ := fn.Reshape(scale, 1, D)
					scaleB, _ := fn.BroadcastInDim(scaleR, shapes.Make(dtypes.Float32, M, D), []int{0, 1})
					scaled, _ := fn.Mul(normed, scaleB)
					out, _ := fn.ConvertDType(scaled, dt)
					return out
				}

				postNorm := buildDecomposedRMS(px, cG1, eps1, 1.0)
				sumNode, _ := fn.Add(postNorm, pres)
				nextNorm := buildDecomposedRMS(sumNode, cG2, eps2, 0.0)
				if err := fn.Return([]compute.Value{nextNorm, sumNode}, nil); err != nil {
					t.Fatal(err)
				}
				execI, err := bld.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer execI.Finalize()
				exec := execI.(*Executable)

				// Verify BOTH decomposed RMSNorms + residual Add collapsed into ONE sandwich FusedLayerNorm!
				liveLN, liveAdd, liveConv := 0, 0, 0
				for i, n := range exec.mainFn.nodes {
					if !exec.mainFn.live[i] {
						continue
					}
					if _, skipped := exec.mainFn.layerNormSumSkipped[i]; skipped {
						continue
					}
					switch n.opType {
					case compute.OpTypeFusedLayerNorm:
						liveLN++
					case compute.OpTypeAdd:
						liveAdd++
					case compute.OpTypeConvertDType:
						liveConv++
					}
				}
				if liveLN != 1 || liveAdd != 0 || liveConv != 0 {
					t.Fatalf("expected 1 fused sandwich FusedLayerNorm (0 Add, 0 ConvertDType), got LN=%d Add=%d Conv=%d", liveLN, liveAdd, liveConv)
				}

				xF32 := make([]float32, M*D)
				rF32 := make([]float32, M*D)
				for i := range xF32 {
					xF32[i] = float32(((i*11 + 5) % 31) - 15) * 0.09
					rF32[i] = float32(((i*13 + 7) % 23) - 11) * 0.07
				}
				bx := makeTypedBuf(t, b, dt, xF32, shapes.Make(dt, M, D))
				defer bx.Finalize()
				br := makeTypedBuf(t, b, dt, rF32, shapes.Make(dt, M, D))
				defer br.Finalize()
				xIn := bufferToFloat64s(t, bx)
				rIn := bufferToFloat64s(t, br)

				var gotOut, gotSum []float64
				for range 2 {
					outs, err := exec.Execute([]compute.Buffer{bx, br}, nil, 0)
					if err != nil {
						t.Fatalf("Execute: %+v", err)
					}
					gotOut = bufferToFloat64s(t, outs[0])
					gotSum = bufferToFloat64s(t, outs[1])
					_ = outs[0].Finalize()
					_ = outs[1].Finalize()
				}

				for m := range M {
					sq1 := 0.0
					for d := range D {
						v := xIn[m*D+d]
						sq1 += v * v
					}
					inv1 := 1.0 / math.Sqrt(sq1/float64(D)+eps1)
					sumRow := make([]float64, D)
					sq2 := 0.0
					for d := range D {
						s := xIn[m*D+d]*inv1*(float64(g1[d])+1.0) + rIn[m*D+d]
						sumRow[d] = s
						sq2 += s * s
					}
					inv2 := 1.0 / math.Sqrt(sq2/float64(D)+eps2)
					for d := range D {
						idx := m*D + d
						if diff := math.Abs(gotSum[idx] - sumRow[d]); diff > tol {
							t.Fatalf("sum[%d,%d] got=%v want=%v diff=%v", m, d, gotSum[idx], sumRow[d], diff)
						}
						wantOut := sumRow[d] * inv2 * float64(g2[d])
						if diff := math.Abs(gotOut[idx] - wantOut); diff > tol {
							t.Fatalf("out[%d,%d] got=%v want=%v diff=%v", m, d, gotOut[idx], wantOut, diff)
						}
					}
				}
			})

			// 3. FusedQKVPrep with Float16/BFloat16 Q/K/V + Float32 Q/K gamma + Float32 cos/sin.
			t.Run("FusedQKVPrep_F32GammaAndCosSin", func(t *testing.T) {
				const B, S, Hq, Hkv, D, kvCap = 1, 5, 4, 2, 128, 32
				const halfD = D / 2
				const eps = 1e-5
				bld := b.Builder("qkv_f32gamma_" + dt.String())
				fn := bld.Main()
				pq, _ := fn.Parameter("q", shapes.Make(dt, B, S, Hq, D), nil)
				pk, _ := fn.Parameter("k", shapes.Make(dt, B, S, Hkv, D), nil)
				pv, _ := fn.Parameter("v", shapes.Make(dt, B, S, Hkv, D), nil)
				pkc, _ := fn.Parameter("kc", shapes.Make(dt, B, kvCap, Hkv, D), nil)
				pvc, _ := fn.Parameter("vc", shapes.Make(dt, B, kvCap, Hkv, D), nil)
				pPos, _ := fn.Parameter("pos", shapes.Make(dtypes.Int32), nil)
				pCos, _ := fn.Parameter("cos", shapes.Make(dtypes.Float32, S, halfD), nil)
				pSin, _ := fn.Parameter("sin", shapes.Make(dtypes.Float32, S, halfD), nil)

				qg := make([]float32, D)
				kg := make([]float32, D)
				for i := range D {
					qg[i] = 1.2 + 0.005*float32(i)
					kg[i] = 0.8 + 0.004*float32(i)
				}
				cQG, _ := fn.Constant(qg, D)
				cKG, _ := fn.Constant(kg, D)
				qn, err := fn.FusedLayerNorm(pq, cQG, nil, compute.FusedLayerNormConfig{Axes: []int{3}, Epsilon: eps, RMSNorm: true})
				if err != nil {
					t.Fatal(err)
				}
				kn, err := fn.FusedLayerNorm(pk, cKG, nil, compute.FusedLayerNormConfig{Axes: []int{3}, Epsilon: eps, RMSNorm: true})
				if err != nil {
					t.Fatal(err)
				}
				qr, err := fn.FusedRoPE(qn, pCos, pSin, compute.FusedRoPEConfig{SeqAxis: 1})
				if err != nil {
					t.Fatal(err)
				}
				kr, err := fn.FusedRoPE(kn, pCos, pSin, compute.FusedRoPEConfig{SeqAxis: 1})
				if err != nil {
					t.Fatal(err)
				}
				z0, _ := fn.Constant([]int32{0})
				kOut, _ := fn.DynamicUpdateSlice(pkc, kr, []compute.Value{z0, pPos, z0, z0})
				vOut, _ := fn.DynamicUpdateSlice(pvc, pv, []compute.Value{z0, pPos, z0, z0})
				if err := fn.Return([]compute.Value{qr, kOut, vOut}, nil); err != nil {
					t.Fatal(err)
				}
				execI, err := bld.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer execI.Finalize()
				exec := execI.(*Executable)
				if len(exec.mainFn.fusedQKVPrep) != 1 {
					t.Fatalf("expected 1 fusedQKVPrep with F32 Q/K gamma, got %d", len(exec.mainFn.fusedQKVPrep))
				}

				qF32 := make([]float32, B*S*Hq*D)
				kF32 := make([]float32, B*S*Hkv*D)
				vF32 := make([]float32, B*S*Hkv*D)
				for i := range qF32 {
					qF32[i] = float32((i%23)-11) * 0.06
				}
				for i := range kF32 {
					kF32[i] = float32((i%19)-9) * 0.07
					vF32[i] = float32((i%17)-8) * 0.05
				}
				cosF32 := make([]float32, S*halfD)
				sinF32 := make([]float32, S*halfD)
				for s := range S {
					for d := range halfD {
						ang := float64(s+1) * float64(d+1) * 0.02
						cosF32[s*halfD+d] = float32(math.Cos(ang))
						sinF32[s*halfD+d] = float32(math.Sin(ang))
					}
				}
				bq := makeTypedBuf(t, b, dt, qF32, shapes.Make(dt, B, S, Hq, D))
				bkBuf := makeTypedBuf(t, b, dt, kF32, shapes.Make(dt, B, S, Hkv, D))
				bvBuf := makeTypedBuf(t, b, dt, vF32, shapes.Make(dt, B, S, Hkv, D))
				bkc := makeTypedBuf(t, b, dt, make([]float32, B*kvCap*Hkv*D), shapes.Make(dt, B, kvCap, Hkv, D))
				bvc := makeTypedBuf(t, b, dt, make([]float32, B*kvCap*Hkv*D), shapes.Make(dt, B, kvCap, Hkv, D))
				bPos, _ := b.BufferFromFlatData(0, []int32{3}, shapes.Make(dtypes.Int32))
				bCos, _ := b.BufferFromFlatData(0, cosF32, shapes.Make(dtypes.Float32, S, halfD))
				bSin, _ := b.BufferFromFlatData(0, sinF32, shapes.Make(dtypes.Float32, S, halfD))
				ins := []compute.Buffer{bq, bkBuf, bvBuf, bkc, bvc, bPos, bCos, bSin}
				defer func() {
					for _, ib := range ins {
						_ = ib.Finalize()
					}
				}()
				qIn := bufferToFloat64s(t, bq)
				kIn := bufferToFloat64s(t, bkBuf)

				outs, err := exec.Execute(ins, nil, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				gotQ := bufferToFloat64s(t, outs[0])
				gotK := bufferToFloat64s(t, outs[1])
				for _, o := range outs {
					_ = o.Finalize()
				}
				checkHead := func(in []float64, got []float64, gamma []float32, numH, dstPosOffset int, label string) {
					for s := range S {
						for h := range numH {
							inOff := (s*numH + h) * D
							outOff := ((dstPosOffset+s)*numH + h) * D
							sq := 0.0
							for d := range D {
								sq += in[inOff+d] * in[inOff+d]
							}
							invR := 1.0 / math.Sqrt(sq/float64(D)+eps)
							for d := range halfD {
								a := in[inOff+d] * invR * float64(gamma[d])
								bv := in[inOff+d+halfD] * invR * float64(gamma[d+halfD])
								c := float64(cosF32[s*halfD+d])
								sn := float64(sinF32[s*halfD+d])
								w0 := a*c - bv*sn
								w1 := bv*c + a*sn
								if diff := math.Abs(got[outOff+d] - w0); diff > tol {
									t.Fatalf("%s[s=%d,h=%d,d=%d] got=%v want=%v diff=%v", label, s, h, d, got[outOff+d], w0, diff)
								}
								if diff := math.Abs(got[outOff+d+halfD] - w1); diff > tol {
									t.Fatalf("%s[s=%d,h=%d,d=%d] got=%v want=%v diff=%v", label, s, h, d+halfD, got[outOff+d+halfD], w1, diff)
								}
							}
						}
					}
				}
				checkHead(qIn, gotQ, qg, Hq, 0, "Q")
				checkHead(kIn, gotK, kg, Hkv, 3, "K")
			})
		})
	}
}


// TestFuseActMulLogisticTanhAndQ8KEpilogue verifies:
// 1. FuseActMul matches standard OpTypeLogistic (Sigmoid) and OpTypeTanh (Tanh).
// 2. planLayerNormQ8Fusion emits SoA Q8_K directly from FusedLayerNorm, Sandwich-Norm, and
//    FusedActMul for M >= 2 (e.g. M=5 nano_m8) across Float32, Float16, and BFloat16 under CUDA Graphs,
//    matching non-quantized float dequantization within Q4_K+Q8_K tolerances.
func TestFuseActMulLogisticTanhAndQ8KEpilogue(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()
	if !b.devCtx.Info().SupportsInt8TensorCore() {
		t.Skip("requires sm_80+ for repacked nano_m8 / Q8_K")
	}

	const (
		M = 5
		K = 512
		N = 64
	)
	bpr := (K / compute.GGMLQ4_K.ValuesPerBlock()) * compute.GGMLQ4_K.BytesPerBlock()
	wBytes := makeDeterministicGGMLWeights(compute.GGMLQ4_K, N, K)
	wShape := shapes.Make(dtypes.Uint8, N, bpr)

	xF32 := make([]float32, M*K)
	resF32 := make([]float32, M*K)
	gateF32 := make([]float32, M*K)
	g1F32 := make([]float32, K)
	g2F32 := make([]float32, K)
	for i := range xF32 {
		xF32[i] = float32(((i*13)%29)-14) * 0.08
		resF32[i] = float32(((i*7)%23)-11) * 0.06
		gateF32[i] = float32(((i*11)%19)-9) * 0.09
	}
	for i := range K {
		g1F32[i] = 0.8 + float32(i%11)*0.04
		g2F32[i] = 0.9 + float32(i%7)*0.05
	}

	for _, dt := range []dtypes.DType{dtypes.Float32, dtypes.Float16, dtypes.BFloat16} {
		t.Run(dt.String(), func(t *testing.T) {
			buildExec := func(quantizedMatmul bool, useTanh bool) *Executable {
				bld := b.Builder("test_q8k_epilogue_" + dt.String())
				f := bld.Main()
				px, _ := f.Parameter("x", shapes.Make(dt, 1, M, K), nil)
				pres, _ := f.Parameter("res", shapes.Make(dt, 1, M, K), nil)
				pgate, _ := f.Parameter("gate", shapes.Make(dt, 1, M, K), nil)
				pg1, _ := f.Parameter("g1", shapes.Make(dt, K), nil)
				pg2, _ := f.Parameter("g2", shapes.Make(dt, K), nil)

				// Sandwich-Norm (RMSNorm + ResidualAdd + RMSNorm) -> FusedQuantizedDense (Q4_K)
				n1, _ := f.FusedLayerNorm(px, pg1, nil, compute.FusedLayerNormConfig{Axes: []int{2}, Epsilon: 1e-6, RMSNorm: true})
				sum1, _ := f.Add(n1, pres)
				n2, _ := f.FusedLayerNorm(sum1, pg2, nil, compute.FusedLayerNormConfig{Axes: []int{2}, Epsilon: 1e-6, RMSNorm: true})

				// Standard OpTypeLogistic or OpTypeTanh * up -> FuseActMul -> FusedQuantizedDense (Q4_K)
				var actGate compute.Value
				if useTanh {
					actGate, _ = f.Tanh(pgate)
				} else {
					actGate, _ = f.Logistic(pgate)
				}
				gated, _ := f.Mul(n1, actGate)

				wBuf1, _ := b.BufferFromFlatData(0, wBytes, wShape)
				w1, _ := f.ConstantFromBuffer(wBuf1, true)
				_ = wBuf1.Finalize()
				wBuf2, _ := b.BufferFromFlatData(0, wBytes, wShape)
				w2, _ := f.ConstantFromBuffer(wBuf2, true)
				_ = wBuf2.Finalize()

				cfg := compute.FusedQuantizedDenseConfig{
					WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: compute.GGMLQ4_K},
					QuantizedMatmul:    quantizedMatmul,
					WeightLayout:       compute.DenseLayoutOutputsInput,
				}
				y1, err := f.FusedQuantizedDense(n2, w1, nil, cfg)
				if err != nil {
					t.Fatalf("FusedQuantizedDense(y1): %+v", err)
				}
				y2, err := f.FusedQuantizedDense(gated, w2, nil, cfg)
				if err != nil {
					t.Fatalf("FusedQuantizedDense(y2): %+v", err)
				}
				if err := f.Return([]compute.Value{y1, y2}, nil); err != nil {
					t.Fatalf("Return: %+v", err)
				}
				execRaw, err := bld.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				return execRaw.(*Executable)
			}

			for _, useTanh := range []bool{false, true} {
				execFused := buildExec(true, useTanh)
				defer execFused.Finalize()
				execRef := buildExec(true, useTanh)
				defer execRef.Finalize()
				execRef.mainFn.lnEmitQ8SoA = nil
				execExact := buildExec(false, useTanh)
				defer execExact.Finalize()

				if len(execFused.mainFn.fusedActMul) != 1 {
					t.Fatalf("expected 1 fusedActMul (useTanh=%v), got %d", useTanh, len(execFused.mainFn.fusedActMul))
				}
				q8kCount := 0
				for _, m := range execFused.mainFn.lnEmitQ8SoA {
					if m == q8EmitQ8_K {
						q8kCount++
					}
				}
				if q8kCount < 2 {
					t.Fatalf("expected >= 2 Q8_K fused producers (LayerNorm + ActMul), got %d", q8kCount)
				}

				bx := makeTypedBuf(t, b, dt, xF32, shapes.Make(dt, 1, M, K))
				br := makeTypedBuf(t, b, dt, resF32, shapes.Make(dt, 1, M, K))
				bg := makeTypedBuf(t, b, dt, gateF32, shapes.Make(dt, 1, M, K))
				bg1 := makeTypedBuf(t, b, dt, g1F32, shapes.Make(dt, K))
				bg2 := makeTypedBuf(t, b, dt, g2F32, shapes.Make(dt, K))
				defer bx.Finalize()
				defer br.Finalize()
				defer bg.Finalize()
				defer bg1.Finalize()
				defer bg2.Finalize()
				ins := []compute.Buffer{bx, br, bg, bg1, bg2}

				refOuts, err := execRef.Execute(ins, nil, 0)
				if err != nil {
					t.Fatalf("ref Execute: %+v", err)
				}
				ref0 := bufferToFloat64s(t, refOuts[0])
				ref1 := bufferToFloat64s(t, refOuts[1])
				for _, o := range refOuts {
					_ = o.Finalize()
				}

				exactOuts, err := execExact.Execute(ins, nil, 0)
				if err != nil {
					t.Fatalf("exact Execute: %+v", err)
				}
				ex0 := bufferToFloat64s(t, exactOuts[0])
				ex1 := bufferToFloat64s(t, exactOuts[1])
				for _, o := range exactOuts {
					_ = o.Finalize()
				}
				for iter := range 2 {
					outs, err := execFused.Execute(ins, nil, 0)
					if err != nil {
						t.Fatalf("fused Execute iter=%d: %+v", iter, err)
					}
					got0 := bufferToFloat64s(t, outs[0])
					got1 := bufferToFloat64s(t, outs[1])
					for _, o := range outs {
						_ = o.Finalize()
					}
					var errFused0, errRef0, errFused1, errRef1 float64
					var maxRefErr0, maxRefErr1 float64
					for i := range ref0 {
						eF0 := math.Abs(got0[i] - ex0[i])
						eR0 := math.Abs(ref0[i] - ex0[i])
						eF1 := math.Abs(got1[i] - ex1[i])
						eR1 := math.Abs(ref1[i] - ex1[i])
						errFused0 += eF0
						errRef0 += eR0
						errFused1 += eF1
						errRef1 += eR1
						if eR0 > maxRefErr0 {
							maxRefErr0 = eR0
						}
						if eR1 > maxRefErr1 {
							maxRefErr1 = eR1
						}
						if dt == dtypes.Float32 {
							if d := math.Abs(got0[i] - ref0[i]); d > 1e-4+1e-4*math.Abs(ref0[i]) {
								t.Fatalf("F32 useTanh=%v iter=%d y1[%d]: got=%v ref=%v diff=%v", useTanh, iter, i, got0[i], ref0[i], d)
							}
							if d := math.Abs(got1[i] - ref1[i]); d > 1e-4+1e-4*math.Abs(ref1[i]) {
								t.Fatalf("F32 useTanh=%v iter=%d y2[%d]: got=%v ref=%v diff=%v", useTanh, iter, i, got1[i], ref1[i], d)
							}
						}
					}
					if errFused0 > errRef0*1.15+1e-2 || errFused1 > errRef1*1.15+1e-2 {
						t.Fatalf("useTanh=%v iter=%d MAE regressed vs unfused Q8_K: y1 %.4f vs %.4f, y2 %.4f vs %.4f",
							useTanh, iter, errFused0/float64(len(ref0)), errRef0/float64(len(ref0)), errFused1/float64(len(ref1)), errRef1/float64(len(ref1)))
					}
					if dt != dtypes.Float32 {
						for i := range ref0 {
							if eF0 := math.Abs(got0[i] - ex0[i]); eF0 > maxRefErr0*1.5+0.5 {
								t.Fatalf("%s useTanh=%v iter=%d y1[%d]: got=%v exact=%v err=%v > 1.5*maxRefErr(%v)", dt, useTanh, iter, i, got0[i], ex0[i], eF0, maxRefErr0)
							}
							if eF1 := math.Abs(got1[i] - ex1[i]); eF1 > maxRefErr1*1.5+0.5 {
								t.Fatalf("%s useTanh=%v iter=%d y2[%d]: got=%v exact=%v err=%v > 1.5*maxRefErr(%v)", dt, useTanh, iter, i, got1[i], ex1[i], eF1, maxRefErr1)
							}
						}
					}
				}
			}
		})
	}
}

// TestFuseAttentionQKVPrepScatterAndKOnly verifies:
// 1. Ring-wrapped sliding-window FusedDUSChain absorbed into FusedQKVPrep (fused_qkv_prep_scatter_*)
//    for both RoPE and NoPE layers (including wrap-around and duplicate-index last-write-wins).
// 2. Pass 3 K-only RoPE + K/V cache DUS (QOutID == -1) with dynamic sequence length (DFlash2 ctxKV).
func TestFuseAttentionQKVPrepScatterAndKOnly(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	const (
		B     = 1
		S     = 5
		Hq    = 4
		Hkv   = 2
		D     = 64
		halfD = D / 2
		kvCap = 8
		eps   = 1e-6
	)

	for _, dt := range []dtypes.DType{dtypes.Float32, dtypes.Float16, dtypes.BFloat16} {
		tol := 1e-4
		if dt == dtypes.Float16 {
			tol = 2e-2
		} else if dt == dtypes.BFloat16 {
			tol = 5e-2
		}

		// 1. Ring-wrapped scatter FusedDUSChain absorbed into RoPE and NoPE FusedQKVPrep.
		for _, nope := range []bool{false, true} {
			modeName := "RoPE_Scatter"
			if nope {
				modeName = "NoPE_Scatter"
			}
			t.Run(dt.String()+"/"+modeName, func(t *testing.T) {
				bld := b.Builder("test_qkv_scatter_" + dt.String())
				f := bld.Main()
				pq, _ := f.Parameter("q", shapes.Make(dt, B, S, Hq*D), nil)
				pk, _ := f.Parameter("k", shapes.Make(dt, B, S, Hkv*D), nil)
				pv, _ := f.Parameter("v", shapes.Make(dt, B, S, Hkv*D), nil)
				pkc, _ := f.Parameter("kc", shapes.Make(dt, B, kvCap, Hkv, D), nil)
				pvc, _ := f.Parameter("vc", shapes.Make(dt, B, kvCap, Hkv, D), nil)
				pPos, _ := f.Parameter("pos", shapes.Make(dtypes.Int32), nil)
				var pCos, pSin compute.Value
				if !nope {
					pCos, _ = f.Parameter("cos", shapes.Make(dtypes.Float32, S, halfD), nil)
					pSin, _ = f.Parameter("sin", shapes.Make(dtypes.Float32, S, halfD), nil)
				}

				qgVals := make([]float32, D)
				kgVals := make([]float32, D)
				for d := range D {
					qgVals[d] = 0.8 + float32(d%7)*0.05
					kgVals[d] = 0.9 + float32(d%5)*0.04
				}
				qgConst, _ := f.Constant(qgVals, D)
				kgConst, _ := f.Constant(kgVals, D)

				q4, _ := f.Reshape(pq, B, S, Hq, D)
				k4, _ := f.Reshape(pk, B, S, Hkv, D)
				v4, _ := f.Reshape(pv, B, S, Hkv, D)
				qn, _ := f.FusedLayerNorm(q4, qgConst, nil, compute.FusedLayerNormConfig{Axes: []int{3}, Epsilon: eps, RMSNorm: true})
				kn, _ := f.FusedLayerNorm(k4, kgConst, nil, compute.FusedLayerNormConfig{Axes: []int{3}, Epsilon: eps, RMSNorm: true})
				qOut, kReady := qn, kn
				if !nope {
					qOut, _ = f.FusedRoPE(qn, pCos, pSin, compute.FusedRoPEConfig{SeqAxis: 1})
					kReady, _ = f.FusedRoPE(kn, pCos, pSin, compute.FusedRoPEConfig{SeqAxis: 1})
				}

				// Ring-wrapped 5-step DUS chain: dst[s] = (pos + s) % kvCap.
				z0, _ := f.Constant([]int32{0})
				capC, _ := f.Constant([]int32{kvCap})
				kcCur, vcCur := pkc, pvc
				for s := range S {
					var posS compute.Value = pPos
					if s > 0 {
						sC, _ := f.Constant([]int32{int32(s)})
						posS, _ = f.Add(pPos, sC)
					}
					idxS, _ := f.Rem(posS, capC)
					ks, _ := f.Slice(kReady, []int{0, s, 0, 0}, []int{B, s + 1, Hkv, D}, []int{1, 1, 1, 1})
					vs, _ := f.Slice(v4, []int{0, s, 0, 0}, []int{B, s + 1, Hkv, D}, []int{1, 1, 1, 1})
					kcCur, _ = f.DynamicUpdateSlice(kcCur, ks, []compute.Value{z0, idxS, z0, z0})
					vcCur, _ = f.DynamicUpdateSlice(vcCur, vs, []compute.Value{z0, idxS, z0, z0})
				}
				if err := f.Return([]compute.Value{qOut, kcCur, vcCur}, nil); err != nil {
					t.Fatalf("Return: %+v", err)
				}
				execRaw, err := bld.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				exec := execRaw.(*Executable)
				defer exec.Finalize()

				if len(exec.mainFn.fusedQKVPrep) != 1 {
					t.Fatalf("expected 1 fusedQKVPrep, got %d", len(exec.mainFn.fusedQKVPrep))
				}
				if len(exec.mainFn.fusedDUSChain) != 0 {
					t.Fatalf("expected FusedDUSChain to be absorbed into FusedQKVPrep, got %d remaining", len(exec.mainFn.fusedDUSChain))
				}

				qF32 := make([]float32, B*S*Hq*D)
				kF32 := make([]float32, B*S*Hkv*D)
				vF32 := make([]float32, B*S*Hkv*D)
				for i := range qF32 {
					qF32[i] = float32((i%19)-9) * 0.08
				}
				for i := range kF32 {
					kF32[i] = float32((i%17)-8) * 0.07
					vF32[i] = float32((i%13)-6) * 0.09
				}
				kcF32 := make([]float32, B*kvCap*Hkv*D)
				vcF32 := make([]float32, B*kvCap*Hkv*D)

				// Start at pos=6 so 5 tokens wrap around kvCap=8: slots [6, 7, 0, 1, 2]!
				const startPos = 6
				bq := makeTypedBuf(t, b, dt, qF32, shapes.Make(dt, B, S, Hq*D))
				bkBuf := makeTypedBuf(t, b, dt, kF32, shapes.Make(dt, B, S, Hkv*D))
				bvBuf := makeTypedBuf(t, b, dt, vF32, shapes.Make(dt, B, S, Hkv*D))
				bkc := makeTypedBuf(t, b, dt, kcF32, shapes.Make(dt, B, kvCap, Hkv, D))
				bvc := makeTypedBuf(t, b, dt, vcF32, shapes.Make(dt, B, kvCap, Hkv, D))
				bPos, _ := b.BufferFromFlatData(0, []int32{startPos}, shapes.Make(dtypes.Int32))
				ins := []compute.Buffer{bq, bkBuf, bvBuf, bkc, bvc, bPos}
				var cosF32, sinF32 []float32
				if !nope {
					cosF32 = make([]float32, S*halfD)
					sinF32 = make([]float32, S*halfD)
					for s := range S {
						for d := range halfD {
							ang := float64(s+1) * float64(d+1) * 0.04
							cosF32[s*halfD+d] = float32(math.Cos(ang))
							sinF32[s*halfD+d] = float32(math.Sin(ang))
						}
					}
					bCos, _ := b.BufferFromFlatData(0, cosF32, shapes.Make(dtypes.Float32, S, halfD))
					bSin, _ := b.BufferFromFlatData(0, sinF32, shapes.Make(dtypes.Float32, S, halfD))
					ins = append(ins, bCos, bSin)
				}
				defer func() {
					for _, ib := range ins {
						_ = ib.Finalize()
					}
				}()

				outs, err := exec.Execute(ins, nil, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				gotQ := bufferToFloat64s(t, outs[0])
				gotK := bufferToFloat64s(t, outs[1])
				gotV := bufferToFloat64s(t, outs[2])
				for _, o := range outs {
					_ = o.Finalize()
				}

				refHead := func(src []float32, H int, gamma []float32, h, s int) []float64 {
					base := (s*H + h) * D
					sq := 0.0
					for d := range D {
						v := float64(src[base+d])
						sq += v * v
					}
					invR := 1.0 / math.Sqrt(sq/float64(D)+eps)
					res := make([]float64, D)
					for d := range D {
						res[d] = float64(src[base+d]) * invR * float64(gamma[d])
					}
					if !nope {
						for d := range halfD {
							c := float64(cosF32[s*halfD+d])
							sn := float64(sinF32[s*halfD+d])
							a, bv := res[d], res[d+halfD]
							res[d] = a*c - bv*sn
							res[d+halfD] = bv*c + a*sn
						}
					}
					return res
				}
				for s := range S {
					dstSlot := (startPos + s) % kvCap
					for h := range Hq {
						want := refHead(qF32, Hq, qgVals, h, s)
						off := (s*Hq + h) * D
						for d := range D {
							if diff := math.Abs(gotQ[off+d] - want[d]); diff > tol {
								t.Fatalf("Q[s=%d,h=%d,d=%d] got=%v want=%v diff=%v", s, h, d, gotQ[off+d], want[d], diff)
							}
						}
					}
					for h := range Hkv {
						wantK := refHead(kF32, Hkv, kgVals, h, s)
						off := (dstSlot*Hkv + h) * D
						vBase := (s*Hkv + h) * D
						for d := range D {
							if diff := math.Abs(gotK[off+d] - wantK[d]); diff > tol {
								t.Fatalf("K[slot=%d,h=%d,d=%d] got=%v want=%v diff=%v", dstSlot, h, d, gotK[off+d], wantK[d], diff)
							}
							if diff := math.Abs(gotV[off+d] - float64(vF32[vBase+d])); diff > tol {
								t.Fatalf("V[slot=%d,h=%d,d=%d] got=%v want=%v diff=%v", dstSlot, h, d, gotV[off+d], vF32[vBase+d], diff)
							}
						}
					}
				}
			})
		}

		// 2. K-only RoPE + K/V cache DUS with dynamic sequence length (DFlash2 ctxKV pattern).
		t.Run(dt.String()+"/KOnly_DynamicCtxKV", func(t *testing.T) {
			bld := b.Builder("test_qkv_konly_" + dt.String())
			f := bld.Main()
			pk, _ := f.Parameter("k", shapes.MakeDynamic(dt, []int{B, shapes.DynamicDim, Hkv * D}, []string{"", "ctx", ""}), nil)
			pv, _ := f.Parameter("v", shapes.MakeDynamic(dt, []int{B, shapes.DynamicDim, Hkv * D}, []string{"", "ctx", ""}), nil)
			pkc, _ := f.Parameter("kc", shapes.Make(dt, B, kvCap, Hkv, D), nil)
			pvc, _ := f.Parameter("vc", shapes.Make(dt, B, kvCap, Hkv, D), nil)
			pPos, _ := f.Parameter("pos", shapes.Make(dtypes.Int32), nil)
			pCos, _ := f.Parameter("cos", shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, halfD}, []string{"ctx", ""}), nil)
			pSin, _ := f.Parameter("sin", shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, halfD}, []string{"ctx", ""}), nil)

			kgVals := make([]float32, D)
			for d := range D {
				kgVals[d] = 0.85 + float32(d%5)*0.05
			}
			kgConst, _ := f.Constant(kgVals, D)

			ctxDim, _ := f.DynamicDimensionSize(pk, 1)
			k4, _ := f.DynamicReshape(pk, compute.DynamicDimensionSpec{Static: B}, compute.DynamicDimensionSpec{Name: "ctx", Value: ctxDim}, compute.DynamicDimensionSpec{Static: Hkv}, compute.DynamicDimensionSpec{Static: D})
			v4, _ := f.DynamicReshape(pv, compute.DynamicDimensionSpec{Static: B}, compute.DynamicDimensionSpec{Name: "ctx", Value: ctxDim}, compute.DynamicDimensionSpec{Static: Hkv}, compute.DynamicDimensionSpec{Static: D})
			kn, _ := f.FusedLayerNorm(k4, kgConst, nil, compute.FusedLayerNormConfig{Axes: []int{3}, Epsilon: eps, RMSNorm: true})
			kr, _ := f.FusedRoPE(kn, pCos, pSin, compute.FusedRoPEConfig{SeqAxis: 1})
			z0, _ := f.Constant([]int32{0})
			kcOut, _ := f.DynamicUpdateSlice(pkc, kr, []compute.Value{z0, pPos, z0, z0})
			vcOut, _ := f.DynamicUpdateSlice(pvc, v4, []compute.Value{z0, pPos, z0, z0})
			if err := f.Return([]compute.Value{kcOut, vcOut}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			execRaw, err := bld.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			exec := execRaw.(*Executable)
			defer exec.Finalize()

			if len(exec.mainFn.fusedQKVPrep) != 1 {
				t.Fatalf("expected 1 K-only fusedQKVPrep, got %d", len(exec.mainFn.fusedQKVPrep))
			}
			for _, sp := range exec.mainFn.fusedQKVPrep {
				if sp.QOutID != -1 {
					t.Fatalf("expected QOutID == -1 for K-only QKVPrep, got %d", sp.QOutID)
				}
			}

			for _, runCase := range [][2]int{{3, 1}, {2, 4}} {
				curS, pos := runCase[0], runCase[1]
				kF32 := make([]float32, B*curS*Hkv*D)
				vF32 := make([]float32, B*curS*Hkv*D)
				for i := range kF32 {
					kF32[i] = float32((i%15)-7) * 0.08
					vF32[i] = float32((i%11)-5) * 0.09
				}
				cosF32 := make([]float32, curS*halfD)
				sinF32 := make([]float32, curS*halfD)
				for s := range curS {
					for d := range halfD {
						ang := float64(s+1) * float64(d+1) * 0.03
						cosF32[s*halfD+d] = float32(math.Cos(ang))
						sinF32[s*halfD+d] = float32(math.Sin(ang))
					}
				}
				bkBuf := makeTypedBuf(t, b, dt, kF32, shapes.Make(dt, B, curS, Hkv*D))
				bvBuf := makeTypedBuf(t, b, dt, vF32, shapes.Make(dt, B, curS, Hkv*D))
				bkc := makeTypedBuf(t, b, dt, make([]float32, B*kvCap*Hkv*D), shapes.Make(dt, B, kvCap, Hkv, D))
				bvc := makeTypedBuf(t, b, dt, make([]float32, B*kvCap*Hkv*D), shapes.Make(dt, B, kvCap, Hkv, D))
				bPos, _ := b.BufferFromFlatData(0, []int32{int32(pos)}, shapes.Make(dtypes.Int32))
				bCos, _ := b.BufferFromFlatData(0, cosF32, shapes.Make(dtypes.Float32, curS, halfD))
				bSin, _ := b.BufferFromFlatData(0, sinF32, shapes.Make(dtypes.Float32, curS, halfD))
				ins := []compute.Buffer{bkBuf, bvBuf, bkc, bvc, bPos, bCos, bSin}
				outs, err := exec.Execute(ins, nil, 0)
				if err != nil {
					t.Fatalf("Execute(S=%d, pos=%d): %+v", curS, pos, err)
				}
				gotK := bufferToFloat64s(t, outs[0])
				gotV := bufferToFloat64s(t, outs[1])
				for _, o := range outs {
					_ = o.Finalize()
				}
				for _, ib := range ins {
					_ = ib.Finalize()
				}
				for s := range curS {
					for h := range Hkv {
						base := (s*Hkv + h) * D
						sq := 0.0
						for d := range D {
							v := float64(kF32[base+d])
							sq += v * v
						}
						invR := 1.0 / math.Sqrt(sq/float64(D)+eps)
						off := ((pos+s)*Hkv + h) * D
						for d := range halfD {
							a := float64(kF32[base+d]) * invR * float64(kgVals[d])
							bv := float64(kF32[base+d+halfD]) * invR * float64(kgVals[d+halfD])
							c := float64(cosF32[s*halfD+d])
							sn := float64(sinF32[s*halfD+d])
							w0 := a*c - bv*sn
							w1 := bv*c + a*sn
							if diff := math.Abs(gotK[off+d] - w0); diff > tol {
								t.Fatalf("S=%d K[s=%d,h=%d,d=%d] got=%v want=%v diff=%v", curS, s, h, d, gotK[off+d], w0, diff)
							}
							if diff := math.Abs(gotK[off+d+halfD] - w1); diff > tol {
								t.Fatalf("S=%d K[s=%d,h=%d,d=%d] got=%v want=%v diff=%v", curS, s, h, d+halfD, gotK[off+d+halfD], w1, diff)
							}
						}
						for d := range D {
							if diff := math.Abs(gotV[off+d] - float64(vF32[base+d])); diff > tol {
								t.Fatalf("S=%d V[s=%d,h=%d,d=%d] got=%v want=%v diff=%v", curS, s, h, d, gotV[off+d], vF32[base+d], diff)
							}
						}
					}
				}
			}
		})
	}
}

func TestFusedLayerNormScaledSandwichAndDenseMulGate(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	t.Run("ScaledSandwich_BF16_WriteSum", func(t *testing.T) {
		dt := dtypes.BFloat16
		const outer, normSize = 2, 1536
		const eps1, eps2 = 1e-6, 1e-6
		inShape := shapes.Make(dt, 1, outer, normSize)
		gShape := shapes.Make(dt, normSize)
		scShape := shapes.Make(dt, 1)

		xF32 := make([]float32, outer*normSize)
		resF32 := make([]float32, outer*normSize)
		g1F32 := make([]float32, normSize)
		g2F32 := make([]float32, normSize)
		for i := range xF32 {
			xF32[i] = float32((i%19)-9) * 0.13
			resF32[i] = float32(((i*7)%23)-11) * 0.11
		}
		for i := range normSize {
			g1F32[i] = 0.8 + float32(i%11)*0.07
			g2F32[i] = 1.1 + float32((i*3)%13)*0.05
		}
		scVal := float32(0.0178)

		bld := b.Builder("scaled_sandwich_bf16")
		fn := bld.Main()
		xP, _ := fn.Parameter("x", inShape, nil)
		resP, _ := fn.Parameter("res", inShape, nil)
		g1P, _ := fn.Parameter("g1", gShape, nil)
		g2P, _ := fn.Parameter("g2", gShape, nil)
		scP, _ := fn.Parameter("sc", scShape, nil)

		ln1, err := fn.FusedLayerNorm(xP, g1P, nil, compute.FusedLayerNormConfig{Axes: []int{2}, Epsilon: eps1, RMSNorm: true})
		if err != nil {
			t.Fatal(err)
		}
		added, err := fn.Add(resP, ln1)
		if err != nil {
			t.Fatal(err)
		}
		sc0, err := fn.Reshape(scP)
		if err != nil {
			t.Fatal(err)
		}
		scBC, err := fn.BroadcastInDim(sc0, inShape, nil)
		if err != nil {
			t.Fatal(err)
		}
		scaled, err := fn.Mul(added, scBC)
		if err != nil {
			t.Fatal(err)
		}
		ln2, err := fn.FusedLayerNorm(scaled, g2P, nil, compute.FusedLayerNormConfig{Axes: []int{2}, Epsilon: eps2, RMSNorm: true})
		if err != nil {
			t.Fatal(err)
		}
		if err := fn.Return([]compute.Value{ln2, scaled}, nil); err != nil {
			t.Fatal(err)
		}
		execI, err := bld.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer execI.Finalize()
		exec := execI.(*Executable)

		foundScaled := false
		for i, n := range exec.mainFn.nodes {
			if exec.mainFn.live[i] && n.opType == compute.OpTypeFusedLayerNorm {
				p := n.data.(fusedLayerNormParams)
				if p.ResidualMode == layerNormResidualPostNormWriteSum && p.HasResScale {
					foundScaled = true
				}
			}
		}
		if !foundScaled {
			t.Fatalf("expected scaled sandwich-norm fusion (HasResScale=true) to fire")
		}

		xb := makeTypedBuf(t, b, dt, xF32, inShape)
		rb := makeTypedBuf(t, b, dt, resF32, inShape)
		g1b := makeTypedBuf(t, b, dt, g1F32, gShape)
		g2b := makeTypedBuf(t, b, dt, g2F32, gShape)
		scb := makeTypedBuf(t, b, dt, []float32{scVal}, scShape)
		defer xb.Finalize()
		defer rb.Finalize()
		defer g1b.Finalize()
		defer g2b.Finalize()
		defer scb.Finalize()

		outs, err := exec.Execute([]compute.Buffer{xb, rb, g1b, g2b, scb}, []bool{false, false, false, false, false}, 0)
		if err != nil {
			t.Fatal(err)
		}
		gotOut := bufferToFloat64s(t, outs[0])
		gotSum := bufferToFloat64s(t, outs[1])
		_ = outs[0].Finalize()
		_ = outs[1].Finalize()

		for r := range outer {
			var sq1 float64
			for c := range normSize {
				v := float64(xF32[r*normSize+c])
				sq1 += v * v
			}
			inv1 := 1.0 / math.Sqrt(sq1/float64(normSize)+eps1)
			rowSum := make([]float64, normSize)
			var sq2 float64
			for c := range normSize {
				s := (float64(xF32[r*normSize+c])*inv1*float64(g1F32[c]) + float64(resF32[r*normSize+c])) * float64(scVal)
				rowSum[c] = s
				sq2 += s * s
			}
			inv2 := 1.0 / math.Sqrt(sq2/float64(normSize)+eps2)
			for c := range normSize {
				wantOut := rowSum[c] * inv2 * float64(g2F32[c])
				if diff := math.Abs(gotOut[r*normSize+c] - wantOut); diff > 4e-2 || math.IsNaN(gotOut[r*normSize+c]) {
					t.Fatalf("out[%d,%d]: got=%v want=%v diff=%v", r, c, gotOut[r*normSize+c], wantOut, diff)
				}
				if diff := math.Abs(gotSum[r*normSize+c] - rowSum[c]); diff > 5e-3 || math.IsNaN(gotSum[r*normSize+c]) {
					t.Fatalf("sum[%d,%d]: got=%v want=%v diff=%v", r, c, gotSum[r*normSize+c], rowSum[c], diff)
				}
			}
		}
	})

	for _, M := range []int{1, 4} {
		t.Run(fmt.Sprintf("DenseMulGate_BF16_M%d", M), func(t *testing.T) {
			dt := dtypes.BFloat16
			const K, N = 1536, 256
			xShape := shapes.Make(dt, 1, M, K)
			wShape := shapes.Make(dt, N, K)
			gShape := shapes.Make(dt, 1, M, N)

			xF32 := make([]float32, M*K)
			wF32 := make([]float32, N*K)
			gF32 := make([]float32, M*N)
			for i := range xF32 {
				xF32[i] = float32((i%13)-6) * 0.03
			}
			for i := range wF32 {
				wF32[i] = float32(((i*5)%17)-8) * 0.02
			}
			for i := range gF32 {
				gF32[i] = float32(((i*3)%11)-5) * 0.15
			}

			bld := b.Builder(fmt.Sprintf("dense_mulgate_M%d", M))
			fn := bld.Main()
			xP, _ := fn.Parameter("x", xShape, nil)
			wP, _ := fn.Parameter("w", wShape, nil)
			gP, _ := fn.Parameter("g", gShape, nil)
			dOut, err := fn.FusedDense(xP, wP, nil, compute.DenseConfig{
				WeightLayout: compute.DenseLayoutOutputsInput,
				Activation:   compute.ActivationConfig{Type: compute.ActivationGelu},
			})
			if err != nil {
				t.Fatal(err)
			}
			out, err := fn.Mul(dOut, gP)
			if err != nil {
				t.Fatal(err)
			}
			if err := fn.Return([]compute.Value{out}, nil); err != nil {
				t.Fatal(err)
			}
			execI, err := bld.Compile()
			if err != nil {
				t.Fatal(err)
			}
			defer execI.Finalize()
			exec := execI.(*Executable)
			found := false
			for i, n := range exec.mainFn.nodes {
				if exec.mainFn.live[i] && n.opType == compute.OpTypeFusedDense && n.data.(fusedDenseParams).HasMulGate {
					found = true
				}
			}
			if !found {
				t.Fatalf("expected HasMulGate fusion to fire")
			}

			xb := makeTypedBuf(t, b, dt, xF32, xShape)
			wb := makeTypedBuf(t, b, dt, wF32, wShape)
			gb := makeTypedBuf(t, b, dt, gF32, gShape)
			defer xb.Finalize()
			defer wb.Finalize()
			defer gb.Finalize()

			outs, err := exec.Execute([]compute.Buffer{xb, wb, gb}, []bool{false, false, false}, 0)
			if err != nil {
				t.Fatal(err)
			}
			got := bufferToFloat64s(t, outs[0])
			_ = outs[0].Finalize()
			for m := range M {
				for n := range N {
					var dot float64
					for k := range K {
						dot += float64(xF32[m*K+k]) * float64(wF32[n*K+k])
					}
					c := math.Sqrt(2.0 / math.Pi)
					gelu := 0.5 * dot * (1.0 + math.Tanh(c*(dot+0.044715*dot*dot*dot)))
					want := gelu * float64(gF32[m*N+n])
					if diff := math.Abs(got[m*N+n] - want); diff > 3e-2 || math.IsNaN(got[m*N+n]) {
						t.Fatalf("M=%d out[%d,%d]: got=%v want=%v diff=%v", M, m, n, got[m*N+n], want, diff)
					}
				}
			}
		})
	}
}

func typedFlatSlice(dt dtypes.DType, src []float32) any {
	switch dt {
	case dtypes.Float16:
		d := make([]float16.Float16, len(src))
		for i, v := range src {
			d[i] = float16.FromFloat32(v)
		}
		return d
	case dtypes.BFloat16:
		d := make([]bfloat16.BFloat16, len(src))
		for i, v := range src {
			d[i] = bfloat16.FromFloat32(v)
		}
		return d
	default:
		return src
	}
}

func TestFuseAttentionQKVPrepD512VNormAndQOnly(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	dt := dtypes.BFloat16
	const (
		B     = 1
		Hq    = 4
		Hkv   = 1
		D     = 512
		halfD = 64 // partial RoPE (0.25 of 512, matching Gemma 4 global layers)
		kvCap = 16
		eps   = 1e-6
	)

	t.Run("D512_FullQKV_ScalelessVNorm", func(t *testing.T) {
		for _, curS := range []int{1, 3} {
			bld := b.Builder(fmt.Sprintf("qkvprep_d512_vnorm_S%d", curS))
			fn := bld.Main()
			qP, _ := fn.Parameter("q", shapes.Make(dt, B, curS, Hq*D), nil)
			kP, _ := fn.Parameter("k", shapes.Make(dt, B, curS, Hkv*D), nil)
			vP, _ := fn.Parameter("v", shapes.Make(dt, B, curS, Hkv*D), nil)
			kcP, _ := fn.Parameter("kc", shapes.Make(dt, B, kvCap, Hkv, D), nil)
			vcP, _ := fn.Parameter("vc", shapes.Make(dt, B, kvCap, Hkv, D), nil)
			posP, _ := fn.Parameter("pos", shapes.Make(dtypes.Int32), nil)
			cosP, _ := fn.Parameter("cos", shapes.Make(dtypes.Float32, curS, halfD), nil)
			sinP, _ := fn.Parameter("sin", shapes.Make(dtypes.Float32, curS, halfD), nil)

			qgVals := make([]float32, D)
			kgVals := make([]float32, D)
			for d := range D {
				qgVals[d] = 0.8 + 0.001*float32(d%17)
				kgVals[d] = 1.1 - 0.001*float32(d%13)
			}
			qgC, _ := fn.Constant(typedFlatSlice(dt, qgVals), D)
			kgC, _ := fn.Constant(typedFlatSlice(dt, kgVals), D)
			z0, _ := fn.Constant([]int32{0})

			q4, _ := fn.Reshape(qP, B, curS, Hq, D)
			k4, _ := fn.Reshape(kP, B, curS, Hkv, D)
			v4, _ := fn.Reshape(vP, B, curS, Hkv, D)
			qn, _ := fn.FusedLayerNorm(q4, qgC, nil, compute.FusedLayerNormConfig{Axes: []int{3}, Epsilon: eps, RMSNorm: true})
			kn, _ := fn.FusedLayerNorm(k4, kgC, nil, compute.FusedLayerNormConfig{Axes: []int{3}, Epsilon: eps, RMSNorm: true})
			vn, _ := fn.FusedLayerNorm(v4, nil, nil, compute.FusedLayerNormConfig{Axes: []int{3}, Epsilon: eps, RMSNorm: true})
			qr, _ := fn.FusedRoPE(qn, cosP, sinP, compute.FusedRoPEConfig{SeqAxis: 1})
			kr, _ := fn.FusedRoPE(kn, cosP, sinP, compute.FusedRoPEConfig{SeqAxis: 1})
			kOut, _ := fn.DynamicUpdateSlice(kcP, kr, []compute.Value{z0, posP, z0, z0})
			vOut, _ := fn.DynamicUpdateSlice(vcP, vn, []compute.Value{z0, posP, z0, z0})
			if err := fn.Return([]compute.Value{qr, kOut, vOut}, nil); err != nil {
				t.Fatal(err)
			}

			execI, err := bld.Compile()
			if err != nil {
				t.Fatal(err)
			}
			defer execI.Finalize()
			exec := execI.(*Executable)
			if len(exec.mainFn.fusedQKVPrep) != 1 {
				t.Fatalf("S=%d: expected 1 fusedQKVPrep, got %d", curS, len(exec.mainFn.fusedQKVPrep))
			}
			for _, sp := range exec.mainFn.fusedQKVPrep {
				if !sp.HasVNorm {
					t.Fatalf("S=%d: expected HasVNorm=true", curS)
				}
			}

			qF32 := make([]float32, B*curS*Hq*D)
			kF32 := make([]float32, B*curS*Hkv*D)
			vF32 := make([]float32, B*curS*Hkv*D)
			for i := range qF32 {
				qF32[i] = float32((i%17)-8) * 0.05
			}
			for i := range kF32 {
				kF32[i] = float32((i%13)-6) * 0.06
				vF32[i] = float32((i%11)-5) * 0.07
			}
			cosF32 := make([]float32, curS*halfD)
			sinF32 := make([]float32, curS*halfD)
			for s := range curS {
				for d := range halfD {
					ang := float64(s+2) * float64(d+1) * 0.02
					cosF32[s*halfD+d] = float32(math.Cos(ang))
					sinF32[s*halfD+d] = float32(math.Sin(ang))
				}
			}
			const pos = 3
			ins := []compute.Buffer{
				makeTypedBuf(t, b, dt, qF32, shapes.Make(dt, B, curS, Hq*D)),
				makeTypedBuf(t, b, dt, kF32, shapes.Make(dt, B, curS, Hkv*D)),
				makeTypedBuf(t, b, dt, vF32, shapes.Make(dt, B, curS, Hkv*D)),
				makeTypedBuf(t, b, dt, make([]float32, B*kvCap*Hkv*D), shapes.Make(dt, B, kvCap, Hkv, D)),
				makeTypedBuf(t, b, dt, make([]float32, B*kvCap*Hkv*D), shapes.Make(dt, B, kvCap, Hkv, D)),
			}
			bPos, _ := b.BufferFromFlatData(0, []int32{pos}, shapes.Make(dtypes.Int32))
			bCos, _ := b.BufferFromFlatData(0, cosF32, shapes.Make(dtypes.Float32, curS, halfD))
			bSin, _ := b.BufferFromFlatData(0, sinF32, shapes.Make(dtypes.Float32, curS, halfD))
			ins = append(ins, bPos, bCos, bSin)
			outs, err := exec.Execute(ins, nil, 0)
			if err != nil {
				t.Fatal(err)
			}
			gotQ := bufferToFloat64s(t, outs[0])
			gotK := bufferToFloat64s(t, outs[1])
			gotV := bufferToFloat64s(t, outs[2])
			for _, o := range outs {
				_ = o.Finalize()
			}
			for _, ib := range ins {
				_ = ib.Finalize()
			}

			for s := range curS {
				// Verify Q (norm + partial RoPE + pass-through tail [2*halfD..D))
				for h := range Hq {
					base := (s*Hq + h) * D
					var sq float64
					for d := range D {
						v := float64(qF32[base+d])
						sq += v * v
					}
					invR := 1.0 / math.Sqrt(sq/float64(D)+eps)
					for d := range halfD {
						a := float64(qF32[base+d]) * invR * float64(qgVals[d])
						bv := float64(qF32[base+d+halfD]) * invR * float64(qgVals[d+halfD])
						c := float64(cosF32[s*halfD+d])
						sn := float64(sinF32[s*halfD+d])
						if diff := math.Abs(gotQ[base+d] - (a*c - bv*sn)); diff > 3e-2 {
							t.Fatalf("S=%d Q[%d,%d,%d] got=%v want=%v", curS, s, h, d, gotQ[base+d], a*c-bv*sn)
						}
						if diff := math.Abs(gotQ[base+d+halfD] - (bv*c + a*sn)); diff > 3e-2 {
							t.Fatalf("S=%d Q[%d,%d,%d] got=%v want=%v", curS, s, h, d+halfD, gotQ[base+d+halfD], bv*c+a*sn)
						}
					}
					for d := 2 * halfD; d < D; d++ {
						want := float64(qF32[base+d]) * invR * float64(qgVals[d])
						if diff := math.Abs(gotQ[base+d] - want); diff > 3e-2 {
							t.Fatalf("S=%d Q tail[%d,%d,%d] got=%v want=%v", curS, s, h, d, gotQ[base+d], want)
						}
					}
				}
				// Verify K + V in cache at pos+s (including scaleless V RMSNorm)
				base := s * D
				cacheOff := (pos + s) * D
				var sqK, sqV float64
				for d := range D {
					sqK += float64(kF32[base+d]) * float64(kF32[base+d])
					sqV += float64(vF32[base+d]) * float64(vF32[base+d])
				}
				invRK := 1.0 / math.Sqrt(sqK/float64(D)+eps)
				invRV := 1.0 / math.Sqrt(sqV/float64(D)+eps)
				for d := range halfD {
					a := float64(kF32[base+d]) * invRK * float64(kgVals[d])
					bv := float64(kF32[base+d+halfD]) * invRK * float64(kgVals[d+halfD])
					c := float64(cosF32[s*halfD+d])
					sn := float64(sinF32[s*halfD+d])
					if diff := math.Abs(gotK[cacheOff+d] - (a*c - bv*sn)); diff > 3e-2 {
						t.Fatalf("S=%d K[%d,%d] got=%v want=%v", curS, s, d, gotK[cacheOff+d], a*c-bv*sn)
					}
				}
				for d := range D {
					wantV := float64(vF32[base+d]) * invRV
					if diff := math.Abs(gotV[cacheOff+d] - wantV); diff > 3e-2 {
						t.Fatalf("S=%d V[%d,%d] got=%v want=%v", curS, s, d, gotV[cacheOff+d], wantV)
					}
				}
			}
		}
	})

	t.Run("D512_QOnly_KVShared", func(t *testing.T) {
		const curS = 2
		bld := b.Builder("qkvprep_d512_qonly")
		fn := bld.Main()
		qP, _ := fn.Parameter("q", shapes.Make(dt, B, curS, Hq*D), nil)
		cosP, _ := fn.Parameter("cos", shapes.Make(dtypes.Float32, curS, halfD), nil)
		sinP, _ := fn.Parameter("sin", shapes.Make(dtypes.Float32, curS, halfD), nil)
		qgVals := make([]float32, D)
		for d := range D {
			qgVals[d] = 0.9 + 0.002*float32(d%11)
		}
		qgC, _ := fn.Constant(typedFlatSlice(dt, qgVals), D)
		q4, _ := fn.Reshape(qP, B, curS, Hq, D)
		qn, _ := fn.FusedLayerNorm(q4, qgC, nil, compute.FusedLayerNormConfig{Axes: []int{3}, Epsilon: eps, RMSNorm: true})
		qr, _ := fn.FusedRoPE(qn, cosP, sinP, compute.FusedRoPEConfig{SeqAxis: 1})
		if err := fn.Return([]compute.Value{qr}, nil); err != nil {
			t.Fatal(err)
		}
		execI, err := bld.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer execI.Finalize()
		exec := execI.(*Executable)
		if len(exec.mainFn.fusedQKVPrep) != 1 {
			t.Fatalf("expected 1 Q-only fusedQKVPrep, got %d", len(exec.mainFn.fusedQKVPrep))
		}
		for _, sp := range exec.mainFn.fusedQKVPrep {
			if sp.KOutID != -1 || sp.QOutID < 0 {
				t.Fatalf("expected Q-only QKVPrep (KOutID==-1, QOutID>=0), got KOutID=%d QOutID=%d", sp.KOutID, sp.QOutID)
			}
		}

		qF32 := make([]float32, B*curS*Hq*D)
		for i := range qF32 {
			qF32[i] = float32((i%19)-9) * 0.04
		}
		cosF32 := make([]float32, curS*halfD)
		sinF32 := make([]float32, curS*halfD)
		for s := range curS {
			for d := range halfD {
				ang := float64(s+1) * float64(d+1) * 0.025
				cosF32[s*halfD+d] = float32(math.Cos(ang))
				sinF32[s*halfD+d] = float32(math.Sin(ang))
			}
		}
		bq := makeTypedBuf(t, b, dt, qF32, shapes.Make(dt, B, curS, Hq*D))
		bCos, _ := b.BufferFromFlatData(0, cosF32, shapes.Make(dtypes.Float32, curS, halfD))
		bSin, _ := b.BufferFromFlatData(0, sinF32, shapes.Make(dtypes.Float32, curS, halfD))
		defer bq.Finalize()
		defer bCos.Finalize()
		defer bSin.Finalize()

		outs, err := exec.Execute([]compute.Buffer{bq, bCos, bSin}, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		gotQ := bufferToFloat64s(t, outs[0])
		_ = outs[0].Finalize()
		for s := range curS {
			for h := range Hq {
				base := (s*Hq + h) * D
				var sq float64
				for d := range D {
					sq += float64(qF32[base+d]) * float64(qF32[base+d])
				}
				invR := 1.0 / math.Sqrt(sq/float64(D)+eps)
				for d := range halfD {
					a := float64(qF32[base+d]) * invR * float64(qgVals[d])
					bv := float64(qF32[base+d+halfD]) * invR * float64(qgVals[d+halfD])
					c := float64(cosF32[s*halfD+d])
					sn := float64(sinF32[s*halfD+d])
					if diff := math.Abs(gotQ[base+d] - (a*c - bv*sn)); diff > 3e-2 {
						t.Fatalf("Q-only[%d,%d,%d] got=%v want=%v", s, h, d, gotQ[base+d], a*c-bv*sn)
					}
				}
			}
		}
	})
}

func TestZeroCopyHalfGatedMultiAndWideKGEMV(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	for _, dt := range []dtypes.DType{dtypes.BFloat16, dtypes.Float16} {
		t.Run("Gated_"+dt.String(), func(t *testing.T) {
			const (
				K       = 1536
				halfDim = 128
			)
			for _, M := range []int{1, 4} {
				wgF32 := make([]float32, halfDim*K)
				wuF32 := make([]float32, halfDim*K)
				for i := range wgF32 {
					wgF32[i] = float32(((i*3)%17)-8) * 0.015
					wuF32[i] = float32(((i*7)%15)-7) * 0.015
				}
				bld := b.Builder(fmt.Sprintf("zc_gated_%s_M%d", dt, M))
				fn := bld.Main()
				xP, _ := fn.Parameter("x", shapes.Make(dt, M, K), nil)
				wgC, _ := fn.Constant(typedFlatSlice(dt, wgF32), halfDim, K)
				wuC, _ := fn.Constant(typedFlatSlice(dt, wuF32), halfDim, K)
				gOut, _ := fn.FusedDense(xP, wgC, nil, compute.DenseConfig{WeightLayout: compute.DenseLayoutOutputsInput})
				uOut, _ := fn.FusedDense(xP, wuC, nil, compute.DenseConfig{WeightLayout: compute.DenseLayoutOutputsInput})
				gAct, _ := fn.FusedActivation(gOut, compute.ActivationConfig{Type: compute.ActivationGelu})
				out, _ := fn.Mul(gAct, uOut)
				if err := fn.Return([]compute.Value{out}, nil); err != nil {
					t.Fatal(err)
				}
				execI, err := bld.Compile()
				if err != nil {
					t.Fatal(err)
				}
				defer execI.Finalize()
				exec := execI.(*Executable)
				if len(exec.mainFn.fusedGatedDense) != 1 {
					t.Fatalf("expected 1 fusedGatedDense, got %d", len(exec.mainFn.fusedGatedDense))
				}
				if len(exec.mainFn.mergedWeights) != 0 {
					t.Fatalf("expected 0 mergedWeights for zero-copy %s gated dense, got %d", dt, len(exec.mainFn.mergedWeights))
				}

				xF32 := make([]float32, M*K)
				for i := range xF32 {
					xF32[i] = float32((i%13)-6) * 0.03
				}
				xb := makeTypedBuf(t, b, dt, xF32, shapes.Make(dt, M, K))
				defer xb.Finalize()
				outs, err := exec.Execute([]compute.Buffer{xb}, nil, 0)
				if err != nil {
					t.Fatal(err)
				}
				got := bufferToFloat64s(t, outs[0])
				_ = outs[0].Finalize()
				c := math.Sqrt(2.0 / math.Pi)
				for m := range M {
					for n := range halfDim {
						var dg, du float64
						for k := range K {
							xv := float64(xF32[m*K+k])
							dg += xv * float64(wgF32[n*K+k])
							du += xv * float64(wuF32[n*K+k])
						}
						gelu := 0.5 * dg * (1.0 + math.Tanh(c*(dg+0.044715*dg*dg*dg)))
						want := gelu * du
						if diff := math.Abs(got[m*halfDim+n] - want); diff > 6e-2 {
							t.Fatalf("%s M=%d [%d,%d] got=%v want=%v diff=%v", dt, M, m, n, got[m*halfDim+n], want, diff)
						}
					}
				}
			}
		})

		t.Run("MultiQKV_"+dt.String(), func(t *testing.T) {
			const K = 1536
			dims := []int{256, 64, 64}
			for _, M := range []int{1, 4} {
				ws := make([][]float32, 3)
				bs := make([][]float32, 3)
				for m, d := range dims {
					ws[m] = make([]float32, d*K)
					bs[m] = make([]float32, d)
					for i := range ws[m] {
						ws[m][i] = float32(((i*(m+3))%17)-8) * 0.015
					}
					for i := range bs[m] {
						bs[m][i] = float32((i%9)-4) * 0.05
					}
				}
				bld := b.Builder(fmt.Sprintf("zc_multi_%s_M%d", dt, M))
				fn := bld.Main()
				xP, _ := fn.Parameter("x", shapes.Make(dt, M, K), nil)
				var ret []compute.Value
				for m, d := range dims {
					wC, _ := fn.Constant(typedFlatSlice(dt, ws[m]), d, K)
					bC, _ := fn.Constant(typedFlatSlice(dt, bs[m]), d)
					o, _ := fn.FusedDense(xP, wC, bC, compute.DenseConfig{WeightLayout: compute.DenseLayoutOutputsInput})
					ret = append(ret, o)
				}
				if err := fn.Return(ret, nil); err != nil {
					t.Fatal(err)
				}
				execI, err := bld.Compile()
				if err != nil {
					t.Fatal(err)
				}
				defer execI.Finalize()
				exec := execI.(*Executable)
				if len(exec.mainFn.fusedMultiDense) != 1 {
					t.Fatalf("expected 1 fusedMultiDense, got %d", len(exec.mainFn.fusedMultiDense))
				}
				if len(exec.mainFn.mergedWeights) != 0 {
					t.Fatalf("expected 0 mergedWeights for zero-copy %s multi dense, got %d", dt, len(exec.mainFn.mergedWeights))
				}

				xF32 := make([]float32, M*K)
				for i := range xF32 {
					xF32[i] = float32((i%11)-5) * 0.03
				}
				xb := makeTypedBuf(t, b, dt, xF32, shapes.Make(dt, M, K))
				defer xb.Finalize()
				outs, err := exec.Execute([]compute.Buffer{xb}, nil, 0)
				if err != nil {
					t.Fatal(err)
				}
				for idx, d := range dims {
					got := bufferToFloat64s(t, outs[idx])
					_ = outs[idx].Finalize()
					for r := range M {
						for n := range d {
							want := float64(bs[idx][n])
							for k := range K {
								want += float64(xF32[r*K+k]) * float64(ws[idx][n*K+k])
							}
							if diff := math.Abs(got[r*d+n] - want); diff > 6e-2 {
								t.Fatalf("%s M=%d member=%d [%d,%d] got=%v want=%v diff=%v", dt, M, idx, r, n, got[r*d+n], want, diff)
							}
						}
					}
				}
			}
		})
	}

	t.Run("WideK_k8_k4_k2_BF16", func(t *testing.T) {
		dt := dtypes.BFloat16
		for _, tc := range []struct {
			name string
			N, K int
		}{
			{"k8_r1_K4096", 64, 4096},
			{"k4_r1_K2048", 64, 2048},
			{"k2_r1_K1536", 600, 1536},
		} {
			xF32 := make([]float32, tc.K)
			wF32 := make([]float32, tc.N*tc.K)
			for i := range xF32 {
				xF32[i] = float32((i%13)-6) * 0.02
			}
			for i := range wF32 {
				wF32[i] = float32(((i*5)%17)-8) * 0.015
			}
			bld := b.Builder(tc.name)
			fn := bld.Main()
			xP, _ := fn.Parameter("x", shapes.Make(dt, 1, tc.K), nil)
			wP, _ := fn.Parameter("w", shapes.Make(dt, tc.N, tc.K), nil)
			out, _ := fn.FusedDense(xP, wP, nil, compute.DenseConfig{WeightLayout: compute.DenseLayoutOutputsInput})
			if err := fn.Return([]compute.Value{out}, nil); err != nil {
				t.Fatal(err)
			}
			execI, err := bld.Compile()
			if err != nil {
				t.Fatal(err)
			}
			defer execI.Finalize()
			xb := makeTypedBuf(t, b, dt, xF32, shapes.Make(dt, 1, tc.K))
			wb := makeTypedBuf(t, b, dt, wF32, shapes.Make(dt, tc.N, tc.K))
			defer xb.Finalize()
			defer wb.Finalize()
			outs, err := execI.Execute([]compute.Buffer{xb, wb}, nil, 0)
			if err != nil {
				t.Fatal(err)
			}
			got := bufferToFloat64s(t, outs[0])
			_ = outs[0].Finalize()
			for n := range tc.N {
				var want float64
				for k := range tc.K {
					want += float64(xF32[k]) * float64(wF32[n*tc.K+k])
				}
				if diff := math.Abs(got[n] - want); diff > 6e-2 {
					t.Fatalf("%s[%d] got=%v want=%v diff=%v", tc.name, n, got[n], want, diff)
				}
			}
		}
	})
}
