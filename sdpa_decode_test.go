// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func sdpaFillTypedSlice(dt dtypes.DType, vals []float32) any {
	f64 := make([]float64, len(vals))
	for i, v := range vals {
		f64[i] = float64(v)
	}
	return floatSliceForDType(dt, f64)
}

// BenchmarkSDPADecodeGQA benchmarks multi-layer cold-KV decode SDPA latency (µs/layer)
// inside a CUDA Graph across Muse-Glimmer (32:2 GQA) and general GQA/MHA configs.
func BenchmarkSDPADecodeGQA(b *testing.B) {
	bk := newInternalBackendOrSkip(b, "streams=1,graph=true")
	defer bk.Finalize()
	syncGPU := func() {
		if err := bk.devCtx.WithContext(func() error { return bk.api.CtxSynchronize() }); err != nil {
			b.Fatal(err)
		}
	}

	type benchCase struct {
		name     string
		dt       dtypes.DType
		layout   compute.AttentionAxesLayout
		B        int
		H        int
		KVH      int
		D        int
		kvLen    int
		activeKV int // if > 0, use Bool mask with [0..activeKV) = true, rest false; if 0, no mask
		layers   int
	}
	cases := []benchCase{
		{"Muse_F32_BSHD_GQA16_D128_KV1152_Act320", dtypes.Float32, compute.AttentionAxesLayoutBSHD, 1, 32, 2, 128, 1152, 320, 52},
		{"Muse_F32_BSHD_GQA16_D128_KV1152_Act1024", dtypes.Float32, compute.AttentionAxesLayoutBSHD, 1, 32, 2, 128, 1152, 1024, 52},
		{"Muse_F32_BSHD_GQA16_D128_KV2048_Act512", dtypes.Float32, compute.AttentionAxesLayoutBSHD, 1, 32, 2, 128, 2048, 512, 32},
		{"Muse_F32_BSHD_GQA16_D128_KV4096_Act2048", dtypes.Float32, compute.AttentionAxesLayoutBSHD, 1, 32, 2, 128, 4096, 2048, 16},
		{"GQA16_BF16_BSHD_D128_KV1152_Act320", dtypes.BFloat16, compute.AttentionAxesLayoutBSHD, 1, 32, 2, 128, 1152, 320, 52},
		{"GQA8_BF16_BSHD_D128_KV2048_Act1024", dtypes.BFloat16, compute.AttentionAxesLayoutBSHD, 1, 32, 4, 128, 2048, 1024, 32},
		{"GQA8_F16_BHSD_D128_KV2048_Act1024", dtypes.Float16, compute.AttentionAxesLayoutBHSD, 1, 32, 4, 128, 2048, 1024, 32},
		{"GQA4_F32_BSHD_D128_KV2048_Act1024", dtypes.Float32, compute.AttentionAxesLayoutBSHD, 1, 32, 8, 128, 2048, 1024, 16},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			bld := bk.Builder("bench_sdpa_" + tc.name)
			fn := bld.Main()

			var qShape, kvShape shapes.Shape
			if tc.layout == compute.AttentionAxesLayoutBSHD {
				qShape = shapes.Make(tc.dt, tc.B, 1, tc.H, tc.D)
				kvShape = shapes.Make(tc.dt, tc.B, tc.kvLen, tc.KVH, tc.D)
			} else {
				qShape = shapes.Make(tc.dt, tc.B, tc.H, 1, tc.D)
				kvShape = shapes.Make(tc.dt, tc.B, tc.KVH, tc.kvLen, tc.D)
			}
			pq, err := fn.Parameter("q", qShape, nil)
			if err != nil {
				b.Fatal(err)
			}
			var pMask compute.Value
			if tc.activeKV > 0 {
				pMask, err = fn.Parameter("mask", shapes.Make(dtypes.Bool, tc.B, 1, 1, tc.kvLen), nil)
				if err != nil {
					b.Fatal(err)
				}
			}

			kvData := make([]float32, kvShape.Size())
			for i := range kvData {
				kvData[i] = float32((i%17)-8) * 0.03
			}
			kvTyped := sdpaFillTypedSlice(tc.dt, kvData)
			scale := 1.0 / math.Sqrt(float64(tc.D))

			var layerOuts []compute.Value
			for l := range tc.layers {
				kb, err := bk.BufferFromFlatData(0, kvTyped, kvShape)
				if err != nil {
					b.Fatal(err)
				}
				vb, err := bk.BufferFromFlatData(0, kvTyped, kvShape)
				if err != nil {
					b.Fatal(err)
				}
				ck, err := fn.ConstantFromBuffer(kb, true)
				if err != nil {
					b.Fatal(err)
				}
				cv, err := fn.ConstantFromBuffer(vb, true)
				if err != nil {
					b.Fatal(err)
				}
				_ = l
				y, _, err := fn.FusedScaledDotProductAttention(pq, ck, cv, tc.layout, &compute.ScaledDotProductAttentionConfig{
					Scale: scale,
					Mask:  pMask,
				})
				if err != nil {
					b.Fatal(err)
				}
				layerOuts = append(layerOuts, y)
			}
			// Sum all layer outputs to keep them all live with minimal overhead.
			acc := layerOuts[0]
			for i := 1; i < len(layerOuts); i++ {
				acc, err = fn.Add(acc, layerOuts[i])
				if err != nil {
					b.Fatal(err)
				}
			}
			if err := fn.Return([]compute.Value{acc}, nil); err != nil {
				b.Fatal(err)
			}
			exec, err := bld.Compile()
			if err != nil {
				b.Fatal(err)
			}
			defer exec.Finalize()

			qData := make([]float32, qShape.Size())
			for i := range qData {
				qData[i] = float32((i%13)-6) * 0.04
			}
			bq, err := bk.BufferFromFlatData(0, sdpaFillTypedSlice(tc.dt, qData), qShape)
			if err != nil {
				b.Fatal(err)
			}
			defer bq.Finalize()
			ins := []compute.Buffer{bq}
			if tc.activeKV > 0 {
				mData := make([]bool, tc.B*tc.kvLen)
				for i := 0; i < tc.activeKV && i < tc.kvLen; i++ {
					mData[i] = true
				}
				bm, err := bk.BufferFromFlatData(0, mData, shapes.Make(dtypes.Bool, tc.B, 1, 1, tc.kvLen))
				if err != nil {
					b.Fatal(err)
				}
				defer bm.Finalize()
				ins = append(ins, bm)
			}

			for range 3 {
				outs, err := exec.Execute(ins, nil, 0)
				if err != nil {
					b.Fatal(err)
				}
				_ = outs[0].Finalize()
			}
			syncGPU()

			elemBytes := int64(tc.dt.Size())
			effKV := tc.kvLen
			if tc.activeKV > 0 {
				effKV = tc.activeKV
			}
			activeKVBytes := int64(tc.layers) * 2 * int64(tc.B*tc.KVH*effKV*tc.D) * elemBytes

			b.ResetTimer()
			for range b.N {
				outs, err := exec.Execute(ins, nil, 0)
				if err != nil {
					b.Fatal(err)
				}
				_ = outs[0].Finalize()
			}
			syncGPU()
			elapsed := b.Elapsed()
			b.StopTimer()

			usPerLayer := float64(elapsed.Nanoseconds()) / (1000.0 * float64(b.N) * float64(tc.layers))
			gbps := (float64(activeKVBytes) * float64(b.N)) / float64(elapsed.Nanoseconds())
			b.ReportMetric(usPerLayer, "us/layer")
			b.ReportMetric(gbps, "eff_GB/s")
		})
	}
}

// TestSDPADecodeGQAComprehensive verifies numerical accuracy of the vectorized decode SDPA
// kernels (Split-KV up to 128 splits + 4-warp float4 active-split reduction + single-pass
// DirectOut) against an exact CPU FP64 reference across Float32/Float16/BFloat16, BSHD/BHSD,
// GQA ratios (1:1, 3:1, 4:1, 8:1, 16:1), odd headDim/kvLen, Bool masks (active prefix,
// sliding window, all-false row), causal, KeyValueSeqLen, and CUDA Graph capture/replay.
func TestSDPADecodeGQAComprehensive(t *testing.T) {
	bk := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer bk.Finalize()

	type testCase struct {
		name     string
		dt       dtypes.DType
		layout   compute.AttentionAxesLayout
		B, S, KV int
		H, KVH   int
		D        int
		causal   bool
		maskMode int // 0=none, 1=bool prefix (actKV), 2=bool sliding/strided, 3=all-false
		actKV    int
		hasSeq   bool
	}
	cases := []testCase{
		{"Muse_F32_BSHD_GQA16_KV1152_Act320", dtypes.Float32, compute.AttentionAxesLayoutBSHD, 1, 1, 1152, 32, 2, 128, false, 1, 320, false},
		{"Muse_F32_BSHD_GQA16_KV1152_Act1024", dtypes.Float32, compute.AttentionAxesLayoutBSHD, 1, 1, 1152, 32, 2, 128, false, 1, 1024, false},
		{"Muse_F32_BSHD_GQA16_KV2048_Act517_Odd", dtypes.Float32, compute.AttentionAxesLayoutBSHD, 1, 1, 2048, 32, 2, 128, false, 1, 517, false},
		{"Muse_F32_BSHD_GQA16_KV1152_AllFalse", dtypes.Float32, compute.AttentionAxesLayoutBSHD, 1, 1, 1152, 32, 2, 128, false, 3, 0, false},
		{"BF16_BSHD_GQA16_KV1152_Act323", dtypes.BFloat16, compute.AttentionAxesLayoutBSHD, 1, 1, 1152, 32, 2, 128, false, 1, 323, false},
		{"F16_BHSD_GQA8_KV1536_Act777", dtypes.Float16, compute.AttentionAxesLayoutBHSD, 1, 1, 1536, 16, 2, 128, false, 1, 777, false},
		{"F16_BSHD_GQA4_D256_KV512_Window", dtypes.Float16, compute.AttentionAxesLayoutBSHD, 1, 1, 512, 8, 2, 256, false, 2, 100, false},
		{"BF16_BHSD_GQA3_D96_KV300_Odd", dtypes.BFloat16, compute.AttentionAxesLayoutBHSD, 1, 1, 300, 6, 2, 96, false, 2, 80, false},
		{"F32_BSHD_GQA4_D64_KV192_DirectOut", dtypes.Float32, compute.AttentionAxesLayoutBSHD, 1, 1, 192, 8, 2, 64, false, 1, 123, false},
		{"F32_BHSD_MHA_D128_KV512_SeqLen", dtypes.Float32, compute.AttentionAxesLayoutBHSD, 2, 1, 512, 4, 4, 128, false, 0, 0, true},
		{"F32_BHSD_MHA_D128_KV512_Causal", dtypes.Float32, compute.AttentionAxesLayoutBHSD, 2, 1, 512, 4, 4, 128, true, 0, 0, true},
		{"BF16_BSHD_GQA8_D512_KV1024_SeqLen", dtypes.BFloat16, compute.AttentionAxesLayoutBSHD, 1, 1, 1024, 8, 1, 512, false, 0, 0, true},
		{"BF16_BSHD_GQA8_D512_KV128_DirectOut", dtypes.BFloat16, compute.AttentionAxesLayoutBSHD, 1, 1, 128, 8, 1, 512, false, 1, 97, false},
		{"F16_BSHD_GQA8_D512_KV1024_BoolMask", dtypes.Float16, compute.AttentionAxesLayoutBSHD, 1, 1, 1024, 8, 1, 512, false, 1, 777, false},
		{"BF16_BHSD_GQA8_D512_KV1024_AllFalse", dtypes.BFloat16, compute.AttentionAxesLayoutBHSD, 1, 1, 1024, 8, 1, 512, false, 3, 0, false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var qShape, kvShape, maskShape shapes.Shape
			if tc.layout == compute.AttentionAxesLayoutBSHD {
				qShape = shapes.Make(tc.dt, tc.B, tc.S, tc.H, tc.D)
				kvShape = shapes.Make(tc.dt, tc.B, tc.KV, tc.KVH, tc.D)
				maskShape = shapes.Make(dtypes.Bool, tc.B, tc.S, 1, tc.KV)
			} else {
				qShape = shapes.Make(tc.dt, tc.B, tc.H, tc.S, tc.D)
				kvShape = shapes.Make(tc.dt, tc.B, tc.KVH, tc.KV, tc.D)
				maskShape = shapes.Make(dtypes.Bool, tc.B, 1, tc.S, tc.KV)
			}

			qF32 := make([]float32, qShape.Size())
			kF32 := make([]float32, kvShape.Size())
			vF32 := make([]float32, kvShape.Size())
			for i := range qF32 {
				qF32[i] = float32(((i*17+3)%41)-20) * 0.04
			}
			for i := range kF32 {
				kF32[i] = float32(((i*13+5)%37)-18) * 0.04
				vF32[i] = float32(((i*11+7)%43)-21) * 0.04
			}
			scale := 1.0 / math.Sqrt(float64(tc.D))

			var maskBool []bool
			if tc.maskMode > 0 {
				maskBool = make([]bool, tc.B*tc.S*tc.KV)
				for bi := range tc.B {
					for s := range tc.S {
						for kv := range tc.KV {
							idx := (bi*tc.S+s)*tc.KV + kv
							switch tc.maskMode {
							case 1:
								maskBool[idx] = kv < tc.actKV
							case 2:
								lo := max(0, tc.KV-tc.actKV-s*5)
								hi := min(tc.KV, lo+tc.actKV)
								maskBool[idx] = kv >= lo && kv < hi
							case 3:
								maskBool[idx] = false
							}
						}
					}
				}
			}
			var qLens, kvLens []int32
			if tc.hasSeq {
				qLens = make([]int32, tc.B)
				kvLens = make([]int32, tc.B)
				for bi := range tc.B {
					qLens[bi] = int32(tc.S)
					kvLens[bi] = int32(tc.KV - bi*137)
				}
			}

			bld := bk.Builder("sdpa_decode_" + tc.name)
			fn := bld.Main()
			pq, err := fn.Parameter("q", qShape, nil)
			if err != nil {
				t.Fatal(err)
			}
			pk, err := fn.Parameter("k", kvShape, nil)
			if err != nil {
				t.Fatal(err)
			}
			pv, err := fn.Parameter("v", kvShape, nil)
			if err != nil {
				t.Fatal(err)
			}
			cfg := &compute.ScaledDotProductAttentionConfig{
				Scale:  scale,
				Causal: tc.causal,
			}
			if tc.maskMode > 0 {
				pm, err := fn.Parameter("mask", maskShape, nil)
				if err != nil {
					t.Fatal(err)
				}
				cfg.Mask = pm
			}
			if tc.hasSeq {
				pql, err := fn.Parameter("ql", shapes.Make(dtypes.Int32, tc.B), nil)
				if err != nil {
					t.Fatal(err)
				}
				pkvl, err := fn.Parameter("kvl", shapes.Make(dtypes.Int32, tc.B), nil)
				if err != nil {
					t.Fatal(err)
				}
				cfg.QuerySeqLen = pql
				cfg.KeyValueSeqLen = pkvl
			}
			y, _, err := fn.FusedScaledDotProductAttention(pq, pk, pv, tc.layout, cfg)
			if err != nil {
				t.Fatal(err)
			}
			if err := fn.Return([]compute.Value{y}, nil); err != nil {
				t.Fatal(err)
			}
			exec, err := bld.Compile()
			if err != nil {
				t.Fatal(err)
			}
			defer exec.Finalize()

			bq, _ := bk.BufferFromFlatData(0, sdpaFillTypedSlice(tc.dt, qF32), qShape)
			bkBuf, _ := bk.BufferFromFlatData(0, sdpaFillTypedSlice(tc.dt, kF32), kvShape)
			bvBuf, _ := bk.BufferFromFlatData(0, sdpaFillTypedSlice(tc.dt, vF32), kvShape)
			defer bq.Finalize()
			defer bkBuf.Finalize()
			defer bvBuf.Finalize()
			ins := []compute.Buffer{bq, bkBuf, bvBuf}
			if tc.maskMode > 0 {
				bm, _ := bk.BufferFromFlatData(0, maskBool, maskShape)
				defer bm.Finalize()
				ins = append(ins, bm)
			}
			if tc.hasSeq {
				bql, _ := bk.BufferFromFlatData(0, qLens, shapes.Make(dtypes.Int32, tc.B))
				bkvl, _ := bk.BufferFromFlatData(0, kvLens, shapes.Make(dtypes.Int32, tc.B))
				defer bql.Finalize()
				defer bkvl.Finalize()
				ins = append(ins, bql, bkvl)
			}

			// Run twice to exercise both CUDA Graph capture and replay.
			var got []float32
			for range 2 {
				outs, err := exec.Execute(ins, nil, 0)
				if err != nil {
					t.Fatal(err)
				}
				got = repackReadFloat32s(t, bk, outs[0])
				_ = outs[0].Finalize()
			}

			// Read back quantized inputs for exact FP64 reference.
			qRef := repackReadFloat32s(t, bk, bq)
			kRef := repackReadFloat32s(t, bk, bkBuf)
			vRef := repackReadFloat32s(t, bk, bvBuf)
			want := make([]float32, len(got))
			groupSize := tc.H / tc.KVH
			idxQ := func(bi, s, h, d int) int {
				if tc.layout == compute.AttentionAxesLayoutBSHD {
					return ((bi*tc.S+s)*tc.H+h)*tc.D + d
				}
				return ((bi*tc.H+h)*tc.S+s)*tc.D + d
			}
			idxKV := func(bi, kv, kvh, d int) int {
				if tc.layout == compute.AttentionAxesLayoutBSHD {
					return ((bi*tc.KV+kv)*tc.KVH+kvh)*tc.D + d
				}
				return ((bi*tc.KVH+kvh)*tc.KV+kv)*tc.D + d
			}
			scores := make([]float64, tc.KV)
			for bi := range tc.B {
				kvLim := tc.KV
				if tc.hasSeq && int(kvLens[bi]) < kvLim {
					kvLim = int(kvLens[bi])
				}
				for h := range tc.H {
					kvh := h / groupSize
					for s := range tc.S {
						lim := kvLim
						if tc.causal && s+1 < lim {
							lim = s + 1
						}
						maxS := math.Inf(-1)
						for kv := range lim {
							if tc.maskMode > 0 && !maskBool[(bi*tc.S+s)*tc.KV+kv] {
								scores[kv] = math.Inf(-1)
								continue
							}
							var dot float64
							for d := range tc.D {
								dot += float64(qRef[idxQ(bi, s, h, d)]) * float64(kRef[idxKV(bi, kv, kvh, d)])
							}
							sc := dot * scale
							scores[kv] = sc
							if sc > maxS {
								maxS = sc
							}
						}
						if math.IsInf(maxS, -1) {
							continue
						}
						var sumExp float64
						for kv := range lim {
							if math.IsInf(scores[kv], -1) {
								scores[kv] = 0
							} else {
								e := math.Exp(scores[kv] - maxS)
								scores[kv] = e
								sumExp += e
							}
						}
						for d := range tc.D {
							var acc float64
							for kv := range lim {
								if scores[kv] != 0 {
									acc += scores[kv] * float64(vRef[idxKV(bi, kv, kvh, d)])
								}
							}
							want[idxQ(bi, s, h, d)] = float32(acc / sumExp)
						}
					}
				}
			}

			absTol := float32(1e-4)
			if tc.dt == dtypes.Float16 {
				absTol = 3e-3
			} else if tc.dt == dtypes.BFloat16 {
				absTol = 1.5e-2
			}
			var maxDiff float32
			for i := range got {
				if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
					t.Fatalf("non-finite output at %d: %v", i, got[i])
				}
				diff := float32(math.Abs(float64(got[i] - want[i])))
				if diff > maxDiff {
					maxDiff = diff
				}
			}
			if maxDiff > absTol {
				t.Fatalf("maxDiff=%v exceeds absTol=%v", maxDiff, absTol)
			}
		})
	}
}
