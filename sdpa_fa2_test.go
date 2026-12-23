// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func TestSDPAFA2PrefillComprehensive(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()
	if !b.devCtx.Info().SupportsInt8TensorCore() {
		t.Skip("requires sm_80+ for Tensor-Core FlashAttention-2")
	}

	type testCase struct {
		name      string
		dt        dtypes.DType
		layout    compute.AttentionAxesLayout
		B, S, KV  int
		H, KVH, D int
		causal    bool
		maskMode  int // 0=none, 1=bool (sliding window + all-false row), 2=additive
		window    int
		hasBias   bool
		hasSeqLen bool
	}

	cases := []testCase{
		{"F32_BSHD_GQA_D128_Causal_Odd", dtypes.Float32, compute.AttentionAxesLayoutBSHD, 1, 137, 256, 8, 2, 128, true, 0, 0, false, false},
		{"F32_BSHD_GQA_D128_SlidingBool", dtypes.Float32, compute.AttentionAxesLayoutBSHD, 1, 192, 512, 8, 2, 128, false, 1, 64, false, false},
		{"F32_BHSD_MHA_D64_AddMask_Bias", dtypes.Float32, compute.AttentionAxesLayoutBHSD, 2, 73, 97, 4, 4, 64, false, 2, 0, true, false},
		{"F32_BSHD_GQA_D96_SeqLens", dtypes.Float32, compute.AttentionAxesLayoutBSHD, 2, 80, 128, 6, 2, 96, true, 0, 0, false, true},
		{"F16_BSHD_GQA_D128_SlidingBool", dtypes.Float16, compute.AttentionAxesLayoutBSHD, 1, 192, 512, 8, 2, 128, false, 1, 64, false, false},
		{"F16_BHSD_GQA_D256_Causal", dtypes.Float16, compute.AttentionAxesLayoutBHSD, 1, 96, 128, 4, 2, 256, true, 0, 0, false, false},
		{"BF16_BSHD_GQA_D128_Causal_Bias", dtypes.BFloat16, compute.AttentionAxesLayoutBSHD, 1, 129, 160, 8, 2, 128, true, 0, 0, true, false},
		{"BF16_BHSD_MHA_D48_AddMask", dtypes.BFloat16, compute.AttentionAxesLayoutBHSD, 2, 65, 81, 4, 4, 48, false, 2, 0, false, false},
		{"BF16_BSHD_GQA_D256_SlidingBool", dtypes.BFloat16, compute.AttentionAxesLayoutBSHD, 1, 70, 192, 4, 2, 256, false, 1, 48, false, false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var qShape, kvShape, maskShape, biasShape shapes.Shape
			if tc.layout == compute.AttentionAxesLayoutBSHD {
				qShape = shapes.Make(tc.dt, tc.B, tc.S, tc.H, tc.D)
				kvShape = shapes.Make(tc.dt, tc.B, tc.KV, tc.KVH, tc.D)
				maskShape = shapes.Make(dtypes.Bool, tc.B, tc.S, 1, tc.KV)
				if tc.maskMode == 2 {
					maskShape = shapes.Make(tc.dt, tc.B, tc.S, 1, tc.KV)
				}
				biasShape = shapes.Make(tc.dt, tc.B, tc.S, 1, tc.KV)
			} else {
				qShape = shapes.Make(tc.dt, tc.B, tc.H, tc.S, tc.D)
				kvShape = shapes.Make(tc.dt, tc.B, tc.KVH, tc.KV, tc.D)
				maskShape = shapes.Make(dtypes.Bool, tc.B, 1, tc.S, tc.KV)
				if tc.maskMode == 2 {
					maskShape = shapes.Make(tc.dt, tc.B, 1, tc.S, tc.KV)
				}
				biasShape = shapes.Make(tc.dt, tc.B, 1, tc.S, tc.KV)
			}

			scale := 1.0 / math.Sqrt(float64(tc.D))
			qF32 := make([]float32, qShape.Size())
			kF32 := make([]float32, kvShape.Size())
			vF32 := make([]float32, kvShape.Size())
			for i := range qF32 {
				qF32[i] = float32((i*17+3)%41-20) * 0.04
			}
			for i := range kF32 {
				kF32[i] = float32((i*13+5)%37-18) * 0.04
				vF32[i] = float32((i*11+7)%43-21) * 0.04
			}

			var boolMask []bool
			var addMaskF32 []float32
			if tc.maskMode == 1 {
				boolMask = make([]bool, tc.B*tc.S*tc.KV)
				for bi := range tc.B {
					for s := range tc.S {
						// Leave the very last row completely masked to test NaN-free all-masked handling.
						if s == tc.S-1 {
							continue
						}
						lo := 0
						if tc.window > 0 && s >= tc.window {
							lo = s - tc.window + 1
						}
						for kv := lo; kv <= s && kv < tc.KV; kv++ {
							boolMask[(bi*tc.S+s)*tc.KV+kv] = true
						}
					}
				}
			} else if tc.maskMode == 2 {
				addMaskF32 = make([]float32, tc.B*tc.S*tc.KV)
				for bi := range tc.B {
					for s := range tc.S {
						for kv := range tc.KV {
							if kv <= s+4 {
								addMaskF32[(bi*tc.S+s)*tc.KV+kv] = float32((s+kv)%7-3) * 0.05
							} else {
								addMaskF32[(bi*tc.S+s)*tc.KV+kv] = float32(math.Inf(-1))
							}
						}
					}
				}
			}

			var biasF32 []float32
			if tc.hasBias {
				biasF32 = make([]float32, tc.B*tc.S*tc.KV)
				for i := range biasF32 {
					biasF32[i] = float32((i*7+1)%13-6) * 0.03
				}
			}

			var qLensData, kvLensData []int32
			if tc.hasSeqLen {
				qLensData = make([]int32, tc.B)
				kvLensData = make([]int32, tc.B)
				for bi := range tc.B {
					qLensData[bi] = int32(tc.S - bi*13 - 5)
					kvLensData[bi] = int32(tc.KV - bi*20 - 10)
				}
			}

			bldr := b.Builder("fa2_" + tc.name)
			fn := bldr.Main()
			pq, _ := fn.Parameter("q", qShape, nil)
			pk, _ := fn.Parameter("k", kvShape, nil)
			pv, _ := fn.Parameter("v", kvShape, nil)
			cfg := &compute.ScaledDotProductAttentionConfig{
				Scale:  scale,
				Causal: tc.causal,
			}
			var params []compute.Buffer
			qb := makeTypedBuf(t, b, tc.dt, qF32, qShape)
			kb := makeTypedBuf(t, b, tc.dt, kF32, kvShape)
			vb := makeTypedBuf(t, b, tc.dt, vF32, kvShape)
			defer qb.Finalize()
			defer kb.Finalize()
			defer vb.Finalize()
			params = append(params, qb, kb, vb)

			if tc.maskMode == 1 {
				pm, _ := fn.Parameter("mask", maskShape, nil)
				cfg.Mask = pm
				mb, err := b.BufferFromFlatData(0, boolMask, maskShape)
				if err != nil {
					t.Fatal(err)
				}
				defer mb.Finalize()
				params = append(params, mb)
			} else if tc.maskMode == 2 {
				pm, _ := fn.Parameter("mask", maskShape, nil)
				cfg.Mask = pm
				mb := makeTypedBuf(t, b, tc.dt, addMaskF32, maskShape)
				defer mb.Finalize()
				params = append(params, mb)
			}
			if tc.hasBias {
				pb, _ := fn.Parameter("bias", biasShape, nil)
				cfg.Bias = pb
				bb := makeTypedBuf(t, b, tc.dt, biasF32, biasShape)
				defer bb.Finalize()
				params = append(params, bb)
			}
			if tc.hasSeqLen {
				pql, _ := fn.Parameter("qlens", shapes.Make(dtypes.Int32, tc.B), nil)
				pkvl, _ := fn.Parameter("kvlens", shapes.Make(dtypes.Int32, tc.B), nil)
				cfg.QuerySeqLen = pql
				cfg.KeyValueSeqLen = pkvl
				qlb, _ := b.BufferFromFlatData(0, qLensData, shapes.Make(dtypes.Int32, tc.B))
				kvlb, _ := b.BufferFromFlatData(0, kvLensData, shapes.Make(dtypes.Int32, tc.B))
				defer qlb.Finalize()
				defer kvlb.Finalize()
				params = append(params, qlb, kvlb)
			}

			out, _, err := fn.FusedScaledDotProductAttention(pq, pk, pv, tc.layout, cfg)
			if err != nil {
				t.Fatalf("FusedSDPA: %+v", err)
			}
			_ = fn.Return([]compute.Value{out}, nil)
			exec, err := bldr.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			donate := make([]bool, len(params))
			tol := 2e-3
			if tc.dt == dtypes.Float16 {
				tol = 1e-2
			} else if tc.dt == dtypes.BFloat16 {
				tol = 3e-2
			}

			qIdx := func(bi, hi, si, di int) int {
				if tc.layout == compute.AttentionAxesLayoutBSHD {
					return ((bi*tc.S+si)*tc.H+hi)*tc.D + di
				}
				return ((bi*tc.H+hi)*tc.S+si)*tc.D + di
			}
			kvIdx := func(bi, khi, ki, di int) int {
				if tc.layout == compute.AttentionAxesLayoutBSHD {
					return ((bi*tc.KV+ki)*tc.KVH+khi)*tc.D + di
				}
				return ((bi*tc.KVH+khi)*tc.KV+ki)*tc.D + di
			}

			for iter := range 2 {
				outs, err := exec.Execute(params, donate, 0)
				if err != nil {
					t.Fatalf("iter %d Execute: %+v", iter, err)
				}
				got := bufferToFloat64s(t, outs[0])
				_ = outs[0].Finalize()

				gqa := tc.H / tc.KVH
				for bi := range tc.B {
					qLim := tc.S
					kvLim := tc.KV
					if tc.hasSeqLen {
						qLim = int(qLensData[bi])
						kvLim = int(kvLensData[bi])
					}
					// Spot-check start, middle, tile boundary, and last rows.
					checkRows := []int{0, 1, 15, 16, 63, 64, tc.S / 2, tc.S - 2, tc.S - 1}
					for _, si := range checkRows {
						if si < 0 || si >= tc.S {
							continue
						}
						for hi := range tc.H {
							khi := hi / gqa
							if si >= qLim {
								for di := range tc.D {
									g := got[qIdx(bi, hi, si, di)]
									if g != 0.0 {
										t.Fatalf("iter %d b=%d h=%d s=%d d=%d (past qLim=%d): got %v want 0", iter, bi, hi, si, di, qLim, g)
									}
								}
								continue
							}
							scores := make([]float64, kvLim)
							maxS := math.Inf(-1)
							for ki := range kvLim {
								if tc.causal && ki > si {
									scores[ki] = math.Inf(-1)
									continue
								}
								if tc.maskMode == 1 && !boolMask[(bi*tc.S+si)*tc.KV+ki] {
									scores[ki] = math.Inf(-1)
									continue
								}
								var dot float64
								for di := range tc.D {
									dot += float64(qF32[qIdx(bi, hi, si, di)]) * float64(kF32[kvIdx(bi, khi, ki, di)])
								}
								s := dot * scale
								if tc.hasBias {
									s += float64(biasF32[(bi*tc.S+si)*tc.KV+ki])
								}
								if tc.maskMode == 2 {
									s += float64(addMaskF32[(bi*tc.S+si)*tc.KV+ki])
								}
								scores[ki] = s
								if s > maxS {
									maxS = s
								}
							}
							var sumExp float64
							if !math.IsInf(maxS, -1) {
								for ki := range kvLim {
									if !math.IsInf(scores[ki], -1) {
										scores[ki] = math.Exp(scores[ki] - maxS)
										sumExp += scores[ki]
									} else {
										scores[ki] = 0
									}
								}
							}
							for di := range tc.D {
								var want float64
								if sumExp > 0 {
									for ki := range kvLim {
										if scores[ki] > 0 {
											want += (scores[ki] / sumExp) * float64(vF32[kvIdx(bi, khi, ki, di)])
										}
									}
								}
								g := got[qIdx(bi, hi, si, di)]
								if diff := math.Abs(g - want); diff > tol || math.IsNaN(g) {
									t.Fatalf("iter %d b=%d h=%d s=%d d=%d: got %v want %v (diff %v > %v)", iter, bi, hi, si, di, g, want, diff, tol)
								}
							}
						}
					}
				}
			}
		})
	}
}

func BenchmarkSDPAFA2Prefill(b *testing.B) {
	cases := []struct {
		name      string
		cfg       string
		dt        dtypes.DType
		S, KV     int
		H, KVH, D int
		boolWin   int // 0 => causal only; >0 => sliding window Bool mask
	}{
		{"F32_FA2_S1024_KV2048_Causal", "streams=1,graph=true", dtypes.Float32, 1024, 2048, 32, 2, 128, 0},
		{"F32_FA2_S1024_KV2048_Win512", "streams=1,graph=true", dtypes.Float32, 1024, 2048, 32, 2, 128, 512},
		{"F32_Batched_notf32_S1024_KV2048_Win512", "streams=1,graph=true,notf32", dtypes.Float32, 1024, 2048, 32, 2, 128, 512},
		{"BF16_FA2_S1024_KV2048_Causal", "streams=1,graph=true", dtypes.BFloat16, 1024, 2048, 32, 2, 128, 0},
		{"BF16_FA2_S1024_KV2048_Win512", "streams=1,graph=true", dtypes.BFloat16, 1024, 2048, 32, 2, 128, 512},
		{"F16_FA2_S1024_KV2048_Causal", "streams=1,graph=true", dtypes.Float16, 1024, 2048, 32, 2, 128, 0},
		{"F32_FA2_S2048_KV2048_Causal", "streams=1,graph=true", dtypes.Float32, 2048, 2048, 32, 2, 128, 0},
		{"BF16_FA2_S2048_KV2048_Causal", "streams=1,graph=true", dtypes.BFloat16, 2048, 2048, 32, 2, 128, 0},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			be := newInternalBackendOrSkip(b, tc.cfg)
			defer be.Finalize()
			if !be.devCtx.Info().SupportsInt8TensorCore() {
				b.Skip("requires sm_80+")
			}

			qShape := shapes.Make(tc.dt, 1, tc.S, tc.H, tc.D)
			kvShape := shapes.Make(tc.dt, 1, tc.KV, tc.KVH, tc.D)
			maskShape := shapes.Make(dtypes.Bool, 1, tc.S, 1, tc.KV)

			bldr := be.Builder("bench_" + tc.name)
			fn := bldr.Main()
			pq, _ := fn.Parameter("q", qShape, nil)
			pk, _ := fn.Parameter("k", kvShape, nil)
			pv, _ := fn.Parameter("v", kvShape, nil)
			cfg := &compute.ScaledDotProductAttentionConfig{
				Scale:  1.0 / math.Sqrt(float64(tc.D)),
				Causal: tc.boolWin == 0,
			}
			var params []compute.Buffer
			qData := make([]float64, qShape.Size())
			kvData := make([]float64, kvShape.Size())
			for i := range qData {
				qData[i] = float64((i*13)%29-14) * 0.02
			}
			for i := range kvData {
				kvData[i] = float64((i*7)%23-11) * 0.02
			}
			qb := mmqBufFromFloat64s(b, be, tc.dt, qData, 1, tc.S, tc.H, tc.D)
			kb := mmqBufFromFloat64s(b, be, tc.dt, kvData, 1, tc.KV, tc.KVH, tc.D)
			vb := mmqBufFromFloat64s(b, be, tc.dt, kvData, 1, tc.KV, tc.KVH, tc.D)
			defer qb.Finalize()
			defer kb.Finalize()
			defer vb.Finalize()
			params = append(params, qb, kb, vb)

			if tc.boolWin > 0 {
				pm, _ := fn.Parameter("mask", maskShape, nil)
				cfg.Mask = pm
				bm := make([]bool, tc.S*tc.KV)
				for s := range tc.S {
					lo := max(0, s-tc.boolWin+1)
					for k := lo; k <= s && k < tc.KV; k++ {
						bm[s*tc.KV+k] = true
					}
				}
				mb, _ := be.BufferFromFlatData(0, bm, maskShape)
				defer mb.Finalize()
				params = append(params, mb)
			}

			out, _, err := fn.FusedScaledDotProductAttention(pq, pk, pv, compute.AttentionAxesLayoutBSHD, cfg)
			if err != nil {
				b.Fatalf("FusedSDPA: %+v", err)
			}
			_ = fn.Return([]compute.Value{out}, nil)
			exec, err := bldr.Compile()
			if err != nil {
				b.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			donate := make([]bool, len(params))
			for range 3 {
				outs, err := exec.Execute(params, donate, 0)
				if err != nil {
					b.Fatal(err)
				}
				_ = outs[0].Finalize()
			}
			syncGPU := func() {
				_ = be.devCtx.WithContext(func() error { return be.api.CtxSynchronize() })
			}
			syncGPU()

			b.ResetTimer()
			for range b.N {
				outs, err := exec.Execute(params, donate, 0)
				if err != nil {
					b.Fatal(err)
				}
				_ = outs[0].Finalize()
			}
			syncGPU()
			b.StopTimer()

			usPerOp := float64(b.Elapsed().Microseconds()) / float64(b.N)
			b.ReportMetric(usPerOp*52.0/1000.0, "ms/52layers")
			b.ReportMetric(usPerOp, "µs/layer")
		})
	}
}

func TestSDPAFA2GQASplitKVComprehensive(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()
	if !b.devCtx.Info().SupportsInt8TensorCore() {
		t.Skip("requires sm_80+ for Tensor-Core FlashAttention-2")
	}

	type testCase struct {
		name         string
		dt           dtypes.DType
		layout       compute.AttentionAxesLayout
		B, S, KV     int
		H, KVH, D    int
		causal       bool
		maskMode     int // 0=none, 1=bool, 2=additive
		headVaryMask bool
		window       int
		hasBias      bool
		hasSeqLen    bool
	}

	cases := []testCase{
		// Muse Verify geometry: S=16, GQA=16:1, KV=1152 (multi-split) + sliding Bool mask + all-false row.
		{"Verify_F32_BSHD_GQA16_S16_KV1152_Bool", dtypes.Float32, compute.AttentionAxesLayoutBSHD, 1, 16, 1152, 32, 2, 128, false, 1, false, 256, false, false},
		// Muse Draft geometry: S=16, GQA=4:1, KV=2064 (multi-split) + bidirectional block Bool mask.
		{"Draft_F32_BSHD_GQA4_S16_KV2064_Bool", dtypes.Float32, compute.AttentionAxesLayoutBSHD, 1, 16, 2064, 32, 8, 128, false, 1, false, 512, false, false},
		// Single-split (numSplits == 1) direct-out path: small KV=48.
		{"SingleSplit_F32_BSHD_GQA8_S16_KV48_Causal", dtypes.Float32, compute.AttentionAxesLayoutBSHD, 1, 16, 48, 16, 2, 128, true, 0, false, 0, false, false},
		// Odd seqLen=5, D=64, BHSD, MHA (G=1), additive mask + bias.
		{"OddS5_F32_BHSD_MHA_D64_KV512_AddBias", dtypes.Float32, compute.AttentionAxesLayoutBHSD, 2, 5, 512, 4, 4, 64, false, 2, false, 0, true, false},
		// Head-varying Bool mask (mask_head_stride != 0).
		{"HeadVaryMask_F32_BSHD_GQA4_S12_KV384", dtypes.Float32, compute.AttentionAxesLayoutBSHD, 1, 12, 384, 8, 2, 64, false, 1, true, 128, false, false},
		// Dynamic SeqLens with padded Q and KV (incl. qLim < S).
		{"SeqLens_F32_BSHD_GQA4_S16_KV512_D96", dtypes.Float32, compute.AttentionAxesLayoutBSHD, 2, 16, 512, 8, 2, 96, true, 0, false, 0, false, true},
		// Float16 D=128 & D=256 (multi-split + single-split).
		{"F16_BSHD_GQA16_S16_KV1024_D128_Bool", dtypes.Float16, compute.AttentionAxesLayoutBSHD, 1, 16, 1024, 32, 2, 128, false, 1, false, 300, false, false},
		{"F16_BHSD_GQA4_S8_KV512_D256_Causal", dtypes.Float16, compute.AttentionAxesLayoutBHSD, 1, 8, 512, 8, 2, 256, true, 0, false, 0, false, false},
		{"F16_BSHD_GQA4_S16_KV32_D256_SingleSplit", dtypes.Float16, compute.AttentionAxesLayoutBSHD, 1, 16, 32, 8, 2, 256, false, 0, false, 0, false, false},
		// BFloat16 D=64, D=128, D=256.
		{"BF16_BSHD_GQA16_S16_KV1152_D128_CausalBias", dtypes.BFloat16, compute.AttentionAxesLayoutBSHD, 1, 16, 1152, 32, 2, 128, true, 0, false, 0, true, false},
		{"BF16_BHSD_GQA2_S11_KV400_D48_AddMask", dtypes.BFloat16, compute.AttentionAxesLayoutBHSD, 2, 11, 400, 4, 2, 48, false, 2, false, 0, false, false},
		{"BF16_BSHD_GQA4_S16_KV640_D256_Bool", dtypes.BFloat16, compute.AttentionAxesLayoutBSHD, 1, 16, 640, 8, 2, 256, false, 1, false, 200, false, false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			maskHeads := 1
			if tc.headVaryMask {
				maskHeads = tc.H
			}
			var qShape, kvShape, maskShape, biasShape shapes.Shape
			if tc.layout == compute.AttentionAxesLayoutBSHD {
				qShape = shapes.Make(tc.dt, tc.B, tc.S, tc.H, tc.D)
				kvShape = shapes.Make(tc.dt, tc.B, tc.KV, tc.KVH, tc.D)
				maskShape = shapes.Make(dtypes.Bool, tc.B, tc.S, maskHeads, tc.KV)
				if tc.maskMode == 2 {
					maskShape = shapes.Make(tc.dt, tc.B, tc.S, maskHeads, tc.KV)
				}
				biasShape = shapes.Make(tc.dt, tc.B, tc.S, 1, tc.KV)
			} else {
				qShape = shapes.Make(tc.dt, tc.B, tc.H, tc.S, tc.D)
				kvShape = shapes.Make(tc.dt, tc.B, tc.KVH, tc.KV, tc.D)
				maskShape = shapes.Make(dtypes.Bool, tc.B, maskHeads, tc.S, tc.KV)
				if tc.maskMode == 2 {
					maskShape = shapes.Make(tc.dt, tc.B, maskHeads, tc.S, tc.KV)
				}
				biasShape = shapes.Make(tc.dt, tc.B, 1, tc.S, tc.KV)
			}

			scale := 1.0 / math.Sqrt(float64(tc.D))
			qF32 := make([]float32, qShape.Size())
			kF32 := make([]float32, kvShape.Size())
			vF32 := make([]float32, kvShape.Size())
			for i := range qF32 {
				qF32[i] = float32((i*17+3)%41-20) * 0.04
			}
			for i := range kF32 {
				kF32[i] = float32((i*13+5)%37-18) * 0.04
				vF32[i] = float32((i*11+7)%43-21) * 0.04
			}

			maskIdx := func(bi, hi, si, ki int) int {
				mh := 0
				if tc.headVaryMask {
					mh = hi
				}
				if tc.layout == compute.AttentionAxesLayoutBSHD {
					return ((bi*tc.S+si)*maskHeads+mh)*tc.KV + ki
				}
				return ((bi*maskHeads+mh)*tc.S+si)*tc.KV + ki
			}

			var boolMask []bool
			var addMaskF32 []float32
			if tc.maskMode == 1 {
				boolMask = make([]bool, maskShape.Size())
				for bi := range tc.B {
					for hi := range maskHeads {
						for si := range tc.S {
							// Leave the last query row all-false to test NaN-free all-masked handling.
							if si == tc.S-1 {
								continue
							}
							anchor := tc.KV/2 + si
							if tc.headVaryMask {
								anchor = (tc.KV/2 + si + hi*17) % tc.KV
							}
							lo := max(0, anchor-tc.window+1)
							hiK := min(tc.KV-1, anchor)
							for ki := lo; ki <= hiK; ki++ {
								boolMask[maskIdx(bi, hi, si, ki)] = true
							}
						}
					}
				}
			} else if tc.maskMode == 2 {
				addMaskF32 = make([]float32, maskShape.Size())
				for bi := range tc.B {
					for hi := range maskHeads {
						for si := range tc.S {
							for ki := range tc.KV {
								if ki <= tc.KV/2+si {
									addMaskF32[maskIdx(bi, hi, si, ki)] = float32((si+ki)%7-3) * 0.05
								} else {
									addMaskF32[maskIdx(bi, hi, si, ki)] = float32(math.Inf(-1))
								}
							}
						}
					}
				}
			}

			var biasF32 []float32
			if tc.hasBias {
				biasF32 = make([]float32, tc.B*tc.S*tc.KV)
				for i := range biasF32 {
					biasF32[i] = float32((i*7+1)%13-6) * 0.03
				}
			}

			var qLensData, kvLensData []int32
			if tc.hasSeqLen {
				qLensData = make([]int32, tc.B)
				kvLensData = make([]int32, tc.B)
				for bi := range tc.B {
					qLensData[bi] = int32(tc.S - bi*5 - 2)
					kvLensData[bi] = int32(tc.KV - bi*80 - 30)
				}
			}

			bldr := b.Builder("fa2_gqa_" + tc.name)
			fn := bldr.Main()
			pq, _ := fn.Parameter("q", qShape, nil)
			pk, _ := fn.Parameter("k", kvShape, nil)
			pv, _ := fn.Parameter("v", kvShape, nil)
			cfg := &compute.ScaledDotProductAttentionConfig{
				Scale:  scale,
				Causal: tc.causal,
			}
			var params []compute.Buffer
			qb := makeTypedBuf(t, b, tc.dt, qF32, qShape)
			kb := makeTypedBuf(t, b, tc.dt, kF32, kvShape)
			vb := makeTypedBuf(t, b, tc.dt, vF32, kvShape)
			defer qb.Finalize()
			defer kb.Finalize()
			defer vb.Finalize()
			params = append(params, qb, kb, vb)

			if tc.maskMode == 1 {
				pm, _ := fn.Parameter("mask", maskShape, nil)
				cfg.Mask = pm
				mb, err := b.BufferFromFlatData(0, boolMask, maskShape)
				if err != nil {
					t.Fatal(err)
				}
				defer mb.Finalize()
				params = append(params, mb)
			} else if tc.maskMode == 2 {
				pm, _ := fn.Parameter("mask", maskShape, nil)
				cfg.Mask = pm
				mb := makeTypedBuf(t, b, tc.dt, addMaskF32, maskShape)
				defer mb.Finalize()
				params = append(params, mb)
			}
			if tc.hasBias {
				pb, _ := fn.Parameter("bias", biasShape, nil)
				cfg.Bias = pb
				bb := makeTypedBuf(t, b, tc.dt, biasF32, biasShape)
				defer bb.Finalize()
				params = append(params, bb)
			}
			if tc.hasSeqLen {
				pql, _ := fn.Parameter("qlens", shapes.Make(dtypes.Int32, tc.B), nil)
				pkvl, _ := fn.Parameter("kvlens", shapes.Make(dtypes.Int32, tc.B), nil)
				cfg.QuerySeqLen = pql
				cfg.KeyValueSeqLen = pkvl
				qlb, _ := b.BufferFromFlatData(0, qLensData, shapes.Make(dtypes.Int32, tc.B))
				kvlb, _ := b.BufferFromFlatData(0, kvLensData, shapes.Make(dtypes.Int32, tc.B))
				defer qlb.Finalize()
				defer kvlb.Finalize()
				params = append(params, qlb, kvlb)
			}

			out, _, err := fn.FusedScaledDotProductAttention(pq, pk, pv, tc.layout, cfg)
			if err != nil {
				t.Fatalf("FusedSDPA: %+v", err)
			}
			_ = fn.Return([]compute.Value{out}, nil)
			exec, err := bldr.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			donate := make([]bool, len(params))
			tol := 2e-3
			if tc.dt == dtypes.Float16 {
				tol = 1e-2
			} else if tc.dt == dtypes.BFloat16 {
				tol = 3e-2
			}

			qIdx := func(bi, hi, si, di int) int {
				if tc.layout == compute.AttentionAxesLayoutBSHD {
					return ((bi*tc.S+si)*tc.H+hi)*tc.D + di
				}
				return ((bi*tc.H+hi)*tc.S+si)*tc.D + di
			}
			kvIdx := func(bi, khi, ki, di int) int {
				if tc.layout == compute.AttentionAxesLayoutBSHD {
					return ((bi*tc.KV+ki)*tc.KVH+khi)*tc.D + di
				}
				return ((bi*tc.KVH+khi)*tc.KV+ki)*tc.D + di
			}

			for iter := range 2 {
				outs, err := exec.Execute(params, donate, 0)
				if err != nil {
					t.Fatalf("iter %d Execute: %+v", iter, err)
				}
				got := bufferToFloat64s(t, outs[0])
				_ = outs[0].Finalize()

				gqa := tc.H / tc.KVH
				for bi := range tc.B {
					qLim := tc.S
					kvLim := tc.KV
					if tc.hasSeqLen {
						qLim = int(qLensData[bi])
						kvLim = int(kvLensData[bi])
					}
					for si := range tc.S {
						for hi := range tc.H {
							khi := hi / gqa
							if si >= qLim {
								for di := range tc.D {
									g := got[qIdx(bi, hi, si, di)]
									if g != 0.0 {
										t.Fatalf("iter %d b=%d h=%d s=%d d=%d (past qLim=%d): got %v want 0", iter, bi, hi, si, di, qLim, g)
									}
								}
								continue
							}
							scores := make([]float64, kvLim)
							maxS := math.Inf(-1)
							for ki := range kvLim {
								if tc.causal && ki > si {
									scores[ki] = math.Inf(-1)
									continue
								}
								if tc.maskMode == 1 && !boolMask[maskIdx(bi, hi, si, ki)] {
									scores[ki] = math.Inf(-1)
									continue
								}
								var dot float64
								for di := range tc.D {
									dot += float64(qF32[qIdx(bi, hi, si, di)]) * float64(kF32[kvIdx(bi, khi, ki, di)])
								}
								s := dot * scale
								if tc.hasBias {
									s += float64(biasF32[(bi*tc.S+si)*tc.KV+ki])
								}
								if tc.maskMode == 2 {
									s += float64(addMaskF32[maskIdx(bi, hi, si, ki)])
								}
								scores[ki] = s
								if s > maxS {
									maxS = s
								}
							}
							var sumExp float64
							if !math.IsInf(maxS, -1) {
								for ki := range kvLim {
									if !math.IsInf(scores[ki], -1) {
										scores[ki] = math.Exp(scores[ki] - maxS)
										sumExp += scores[ki]
									} else {
										scores[ki] = 0
									}
								}
							}
							for di := range tc.D {
								var want float64
								if sumExp > 0 {
									for ki := range kvLim {
										if scores[ki] > 0 {
											want += (scores[ki] / sumExp) * float64(vF32[kvIdx(bi, khi, ki, di)])
										}
									}
								}
								g := got[qIdx(bi, hi, si, di)]
								if diff := math.Abs(g - want); diff > tol || math.IsNaN(g) {
									t.Fatalf("iter %d b=%d h=%d s=%d d=%d: got %v want %v (diff %v > %v)", iter, bi, hi, si, di, g, want, diff, tol)
								}
							}
						}
					}
				}
			}
		})
	}
}

func BenchmarkSDPAFA2GQASplitKV(b *testing.B) {
	cases := []struct {
		name      string
		dt        dtypes.DType
		S, KV     int
		H, KVH, D int
		actKV     int // active prefix in Bool mask
		layers    int
	}{
		{"MuseVerify_F32_GQA16_S16_KV1152_Act1024", dtypes.Float32, 16, 1152, 32, 2, 128, 1024, 52},
		{"MuseVerify_F32_GQA16_S16_KV1152_Act320", dtypes.Float32, 16, 1152, 32, 2, 128, 320, 52},
		{"MuseVerify_F16_GQA16_S5_KV2048_Act320", dtypes.Float16, 5, 2048, 32, 2, 128, 320, 52},
		{"MuseVerify_F16_GQA16_S5_KV2048_Act1024", dtypes.Float16, 5, 2048, 32, 2, 128, 1024, 52},
		{"MuseVerify_F16_GQA16_S8_KV2048_Act1024", dtypes.Float16, 8, 2048, 32, 2, 128, 1024, 52},
		{"MuseDraft_F16_GQA4_S5_KV2058_Act320", dtypes.Float16, 5, 2058, 32, 8, 128, 320, 5},
		{"MuseDraft_F32_GQA4_S16_KV2064_Act1024", dtypes.Float32, 16, 2064, 32, 8, 128, 1024, 5},
		{"Verify_BF16_GQA16_S16_KV1152_Act1024", dtypes.BFloat16, 16, 1152, 32, 2, 128, 1024, 52},
		{"Verify_F16_GQA8_S16_KV2048_Act1024", dtypes.Float16, 16, 2048, 32, 4, 128, 1024, 32},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			be := newInternalBackendOrSkip(b, "streams=1,graph=true")
			defer be.Finalize()
			if !be.devCtx.Info().SupportsInt8TensorCore() {
				b.Skip("requires sm_80+")
			}

			qShape := shapes.Make(tc.dt, 1, tc.S, tc.H, tc.D)
			kvShape := shapes.Make(tc.dt, 1, tc.KV, tc.KVH, tc.D)
			maskShape := shapes.Make(dtypes.Bool, 1, tc.S, 1, tc.KV)

			bldr := be.Builder("bench_gqa_" + tc.name)
			fn := bldr.Main()
			pq, _ := fn.Parameter("q", qShape, nil)
			pk, _ := fn.Parameter("k", kvShape, nil)
			pv, _ := fn.Parameter("v", kvShape, nil)
			pm, _ := fn.Parameter("mask", maskShape, nil)

			// Chain tc.layers SDPA calls inside a single CUDA Graph to amortize Go call overhead.
			cur := pq
			cfg := &compute.ScaledDotProductAttentionConfig{
				Scale: 1.0 / math.Sqrt(float64(tc.D)),
				Mask:  pm,
			}
			for range tc.layers {
				var err error
				cur, _, err = fn.FusedScaledDotProductAttention(cur, pk, pv, compute.AttentionAxesLayoutBSHD, cfg)
				if err != nil {
					b.Fatalf("FusedSDPA: %+v", err)
				}
			}
			_ = fn.Return([]compute.Value{cur}, nil)
			exec, err := bldr.Compile()
			if err != nil {
				b.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			qData := make([]float64, qShape.Size())
			kvData := make([]float64, kvShape.Size())
			for i := range qData {
				qData[i] = float64((i*13)%29-14) * 0.02
			}
			for i := range kvData {
				kvData[i] = float64((i*7)%23-11) * 0.02
			}
			qb := mmqBufFromFloat64s(b, be, tc.dt, qData, 1, tc.S, tc.H, tc.D)
			kb := mmqBufFromFloat64s(b, be, tc.dt, kvData, 1, tc.KV, tc.KVH, tc.D)
			vb := mmqBufFromFloat64s(b, be, tc.dt, kvData, 1, tc.KV, tc.KVH, tc.D)
			bm := make([]bool, tc.S*tc.KV)
			for s := range tc.S {
				for k := range tc.actKV {
					bm[s*tc.KV+k] = true
				}
			}
			mb, _ := be.BufferFromFlatData(0, bm, maskShape)
			defer qb.Finalize()
			defer kb.Finalize()
			defer vb.Finalize()
			defer mb.Finalize()

			params := []compute.Buffer{qb, kb, vb, mb}
			donate := []bool{false, false, false, false}
			for range 5 {
				outs, err := exec.Execute(params, donate, 0)
				if err != nil {
					b.Fatal(err)
				}
				_ = outs[0].Finalize()
			}
			syncGPU := func() {
				_ = be.devCtx.WithContext(func() error { return be.api.CtxSynchronize() })
			}
			syncGPU()

			b.ResetTimer()
			for range b.N {
				outs, err := exec.Execute(params, donate, 0)
				if err != nil {
					b.Fatal(err)
				}
				_ = outs[0].Finalize()
			}
			syncGPU()
			b.StopTimer()

			usPerLayer := float64(b.Elapsed().Microseconds()) / (float64(b.N) * float64(tc.layers))
			b.ReportMetric(usPerLayer*float64(tc.layers)/1000.0, "ms/model")
			b.ReportMetric(usPerLayer, "µs/layer")
		})
	}
}
