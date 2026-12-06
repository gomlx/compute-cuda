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

func TestArgMinMaxLargeMultiBlock(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	cases := []struct {
		name      string
		dt        dtypes.DType
		outer     int
		axisDim   int
		isMin     bool
		injectNaN bool
	}{
		{"F32_Vocab248320_Max", dtypes.Float32, 1, 248320, false, false},
		{"F32_Odd10003_Min", dtypes.Float32, 3, 10003, true, false},
		{"F32_NaNWins_Max", dtypes.Float32, 2, 16384, false, true},
		{"F16_Large16384_Max", dtypes.Float16, 2, 16384, false, false},
		{"BF16_Large16384_Min", dtypes.BFloat16, 2, 16384, true, false},
		{"F64_Large16384_Max", dtypes.Float64, 2, 16384, false, false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			inShape := shapes.Make(tc.dt, tc.outer, tc.axisDim)
			bldr := b.Builder("argminmax_" + tc.name)
			fn := bldr.Main()
			px, _ := fn.Parameter("x", inShape, nil)
			out, err := fn.ArgMinMax(px, 1, dtypes.Int32, tc.isMin)
			if err != nil {
				t.Fatalf("ArgMinMax: %+v", err)
			}
			_ = fn.Return([]compute.Value{out}, nil)
			exec, err := bldr.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			n := tc.outer * tc.axisDim
			want := make([]int32, tc.outer)
			var inBuf compute.Buffer
			switch tc.dt {
			case dtypes.Float32:
				data := make([]float32, n)
				for o := range tc.outer {
					target := (o*3571 + tc.axisDim/2 + 17) % tc.axisDim
					for c := range tc.axisDim {
						v := float32((c*13+o*7)%97-48) * 0.01
						data[o*tc.axisDim+c] = v
					}
					if tc.injectNaN {
						data[o*tc.axisDim+target] = float32(math.NaN())
					} else if tc.isMin {
						data[o*tc.axisDim+target] = -5.0
						// Duplicate value at a later index verifies first-index tie-breaking.
						if target+5 < tc.axisDim {
							data[o*tc.axisDim+target+5] = -5.0
						}
					} else {
						data[o*tc.axisDim+target] = 5.0
						if target+5 < tc.axisDim {
							data[o*tc.axisDim+target+5] = 5.0
						}
					}
					want[o] = int32(target)
				}
				inBuf, err = b.BufferFromFlatData(0, data, inShape)
			case dtypes.Float64:
				data := make([]float64, n)
				for o := range tc.outer {
					target := (o*1999 + tc.axisDim - 3) % tc.axisDim
					for c := range tc.axisDim {
						data[o*tc.axisDim+c] = float64((c*17+o)%83-41) * 0.01
					}
					data[o*tc.axisDim+target] = 9.0
					want[o] = int32(target)
				}
				inBuf, err = b.BufferFromFlatData(0, data, inShape)
			case dtypes.Float16:
				data := make([]float16.Float16, n)
				for o := range tc.outer {
					target := (o*2003 + 9123) % tc.axisDim
					for c := range tc.axisDim {
						data[o*tc.axisDim+c] = float16.FromFloat32(float32((c*7+o)%41-20) * 0.02)
					}
					data[o*tc.axisDim+target] = float16.FromFloat32(4.0)
					want[o] = int32(target)
				}
				inBuf, err = b.BufferFromFlatData(0, data, inShape)
			case dtypes.BFloat16:
				data := make([]bfloat16.BFloat16, n)
				for o := range tc.outer {
					target := (o*2003 + 7777) % tc.axisDim
					for c := range tc.axisDim {
						data[o*tc.axisDim+c] = bfloat16.FromFloat32(float32((c*7+o)%41-20) * 0.02)
					}
					data[o*tc.axisDim+target] = bfloat16.FromFloat32(-4.0)
					want[o] = int32(target)
				}
				inBuf, err = b.BufferFromFlatData(0, data, inShape)
			}
			if err != nil {
				t.Fatalf("BufferFromFlatData: %+v", err)
			}
			defer inBuf.Finalize()

			// Run twice to exercise both CUDA Graph capture and replay.
			for iter := range 2 {
				outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
				if err != nil {
					t.Fatalf("iter %d Execute: %+v", iter, err)
				}
				got := make([]int32, tc.outer)
				if err := outs[0].ToFlatData(got); err != nil {
					_ = outs[0].Finalize()
					t.Fatalf("ToFlatData: %+v", err)
				}
				_ = outs[0].Finalize()
				for o := range tc.outer {
					if got[o] != want[o] {
						t.Fatalf("iter %d row %d: got %d, want %d", iter, o, got[o], want[o])
					}
				}
			}
		})
	}
}

func TestSDPASplitKVFlashDecoding(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	cases := []struct {
		name     string
		dt       dtypes.DType
		seqLen   int
		kvLen    int
		numH     int
		numKVH   int
		headDim  int
		boolMask bool
		validKV  int
		addMask  bool
	}{
		{"F32_GQA_D256_BoolMask", dtypes.Float32, 1, 1536, 16, 4, 256, true, 129, false},
		{"F32_GQA_D128_AddMask_S2", dtypes.Float32, 2, 512, 8, 2, 128, false, 512, true},
		{"BF16_GQA_D256_BoolMask", dtypes.BFloat16, 1, 1024, 16, 4, 256, true, 64, false},
		{"F16_MHA_D64_NoMask", dtypes.Float16, 1, 384, 4, 4, 64, false, 384, false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			const B = 1
			scale := 1.0 / math.Sqrt(float64(tc.headDim))
			qShape := shapes.Make(tc.dt, B, tc.numH, tc.seqLen, tc.headDim)
			kvShape := shapes.Make(tc.dt, B, tc.numKVH, tc.kvLen, tc.headDim)

			qF32 := make([]float32, qShape.Size())
			kF32 := make([]float32, kvShape.Size())
			vF32 := make([]float32, kvShape.Size())
			for i := range qF32 {
				qF32[i] = float32((i*7+3)%19-9) * 0.05
			}
			for i := range kF32 {
				kF32[i] = float32((i*11+5)%17-8) * 0.05
				vF32[i] = float32((i*13+1)%15-7) * 0.05
			}

			var boolMaskData []bool
			var addMaskData []float32
			if tc.boolMask {
				boolMaskData = make([]bool, B*1*tc.seqLen*tc.kvLen)
				for s := range tc.seqLen {
					for kv := range tc.kvLen {
						boolMaskData[s*tc.kvLen+kv] = kv < tc.validKV
					}
				}
			}
			if tc.addMask {
				addMaskData = make([]float32, B*1*tc.seqLen*tc.kvLen)
				for s := range tc.seqLen {
					for kv := range tc.kvLen {
						if kv < 200+s {
							addMaskData[s*tc.kvLen+kv] = float32(kv%5) * 0.02
						} else {
							addMaskData[s*tc.kvLen+kv] = float32(math.Inf(-1))
						}
					}
				}
			}

			// Compute exact FP64 CPU reference.
			want := make([]float64, qShape.Size())
			groupSize := tc.numH / tc.numKVH
			for h := range tc.numH {
				kvh := h / groupSize
				for s := range tc.seqLen {
					scores := make([]float64, tc.kvLen)
					maxScore := math.Inf(-1)
					for kv := range tc.kvLen {
						if tc.boolMask && !boolMaskData[s*tc.kvLen+kv] {
							scores[kv] = math.Inf(-1)
							continue
						}
						dot := 0.0
						for d := range tc.headDim {
							qv := float64(qF32[(h*tc.seqLen+s)*tc.headDim+d])
							kvVal := float64(kF32[(kvh*tc.kvLen+kv)*tc.headDim+d])
							dot += qv * kvVal
						}
						sc := dot * scale
						if tc.addMask {
							sc += float64(addMaskData[s*tc.kvLen+kv])
						}
						scores[kv] = sc
						if sc > maxScore {
							maxScore = sc
						}
					}
					sumExp := 0.0
					for kv := range tc.kvLen {
						if !math.IsInf(scores[kv], -1) {
							scores[kv] = math.Exp(scores[kv] - maxScore)
							sumExp += scores[kv]
						} else {
							scores[kv] = 0
						}
					}
					for d := range tc.headDim {
						acc := 0.0
						for kv := range tc.kvLen {
							if scores[kv] != 0 {
								acc += (scores[kv] / sumExp) * float64(vF32[(kvh*tc.kvLen+kv)*tc.headDim+d])
							}
						}
						want[(h*tc.seqLen+s)*tc.headDim+d] = acc
					}
				}
			}

			bldr := b.Builder("sdpa_splitkv_" + tc.name)
			fn := bldr.Main()
			pq, _ := fn.Parameter("q", qShape, nil)
			pk, _ := fn.Parameter("k", kvShape, nil)
			pv, _ := fn.Parameter("v", kvShape, nil)
			params := []compute.Buffer{
				makeTypedBuf(t, b, tc.dt, qF32, qShape),
				makeTypedBuf(t, b, tc.dt, kF32, kvShape),
				makeTypedBuf(t, b, tc.dt, vF32, kvShape),
			}
			var maskVal compute.Value
			if tc.boolMask {
				mShape := shapes.Make(dtypes.Bool, B, 1, tc.seqLen, tc.kvLen)
				maskVal, _ = fn.Parameter("mask", mShape, nil)
				mb, err := b.BufferFromFlatData(0, boolMaskData, mShape)
				if err != nil {
					t.Fatal(err)
				}
				params = append(params, mb)
			} else if tc.addMask {
				mShape := shapes.Make(tc.dt, B, 1, tc.seqLen, tc.kvLen)
				maskVal, _ = fn.Parameter("mask", mShape, nil)
				params = append(params, makeTypedBuf(t, b, tc.dt, addMaskData, mShape))
			}
			defer func() {
				for _, p := range params {
					_ = p.Finalize()
				}
			}()

			out, _, err := fn.FusedScaledDotProductAttention(pq, pk, pv, compute.AttentionAxesLayoutBHSD, &compute.ScaledDotProductAttentionConfig{
				Scale: scale,
				Mask:  maskVal,
			})
			if err != nil {
				t.Fatalf("FusedScaledDotProductAttention: %+v", err)
			}
			_ = fn.Return([]compute.Value{out}, nil)
			exec, err := bldr.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			donate := make([]bool, len(params))
			tol := 1e-3
			if tc.dt == dtypes.Float16 || tc.dt == dtypes.BFloat16 {
				tol = 1.5e-2
			}
			for iter := range 2 {
				outs, err := exec.Execute(params, donate, 0)
				if err != nil {
					t.Fatalf("iter %d Execute: %+v", iter, err)
				}
				got := bufferToFloat64s(t, outs[0])
				_ = outs[0].Finalize()
				for i := range want {
					if diff := math.Abs(got[i] - want[i]); diff > tol || math.IsNaN(got[i]) {
						t.Fatalf("iter %d idx %d: got %v, want %v (diff %v > %v)", iter, i, got[i], want[i], diff, tol)
					}
				}
			}
		})
	}
}

func makeTypedBuf(t *testing.T, b *Backend, dt dtypes.DType, src []float32, shape shapes.Shape) compute.Buffer {
	t.Helper()
	var (
		buf compute.Buffer
		err error
	)
	switch dt {
	case dtypes.Float32:
		buf, err = b.BufferFromFlatData(0, src, shape)
	case dtypes.Float16:
		d := make([]float16.Float16, len(src))
		for i, v := range src {
			d[i] = float16.FromFloat32(v)
		}
		buf, err = b.BufferFromFlatData(0, d, shape)
	case dtypes.BFloat16:
		d := make([]bfloat16.BFloat16, len(src))
		for i, v := range src {
			d[i] = bfloat16.FromFloat32(v)
		}
		buf, err = b.BufferFromFlatData(0, d, shape)
	default:
		t.Fatalf("unsupported test dtype %s", dt)
	}
	if err != nil {
		t.Fatalf("BufferFromFlatData(%s): %+v", dt, err)
	}
	return buf
}

func TestFuseLayerNormResidualPreWriteSumAndSiLUGate(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	for _, normSize := range []int{256, 2560, 4096} {
		t.Run(fmt.Sprintf("NormSize_%d", normSize), func(t *testing.T) {
			const outer = 3
			shape := shapes.Make(dtypes.Float32, outer, normSize)
			gammaShape := shapes.Make(dtypes.Float32, normSize)

			xData := make([]float32, outer*normSize)
			resData := make([]float32, outer*normSize)
			gateData := make([]float32, outer*normSize)
			gammaData := make([]float32, normSize)
			for i := range xData {
				xData[i] = float32((i*7+1)%17-8) * 0.1
				resData[i] = float32((i*5+3)%13-6) * 0.1
				gateData[i] = float32((i*3+2)%11-5) * 0.15
			}
			for i := range gammaData {
				gammaData[i] = 0.8 + float32(i%9)*0.05
			}

			bldr := b.Builder(fmt.Sprintf("ln_prewritesum_silugate_%d", normSize))
			fn := bldr.Main()
			px, _ := fn.Parameter("x", shape, nil)
			pres, _ := fn.Parameter("res", shape, nil)
			pgate, _ := fn.Parameter("gate", shape, nil)
			pgamma, _ := fn.Constant(gammaData, normSize)

			// 1. Multi-consumer / output Pre-Norm Add + RMSNorm -> LayerNormResidualPreWriteSum.
			sumNode, _ := fn.Add(px, pres)
			normed, err := fn.FusedLayerNorm(sumNode, pgamma, nil, compute.FusedLayerNormConfig{
				Axes:    []int{-1},
				Epsilon: 1e-6,
				RMSNorm: true,
			})
			if err != nil {
				t.Fatalf("FusedLayerNorm 1: %+v", err)
			}

			// 2. Post-norm SiLU gate (RMSNormGated): Mul(Silu(gate), RMSNorm(normed)) -> LayerNormResidualPostSiLUGate.
			normed2, err := fn.FusedLayerNorm(normed, pgamma, nil, compute.FusedLayerNormConfig{
				Axes:    []int{-1},
				Epsilon: 1e-6,
				RMSNorm: true,
			})
			if err != nil {
				t.Fatalf("FusedLayerNorm 2: %+v", err)
			}
			siluGate, _ := fn.FusedActivation(pgate, compute.ActivationConfig{Type: compute.ActivationSilu})
			gatedOut, _ := fn.Mul(siluGate, normed2)

			// Return both sumNode (making Add multi-consumer/output) and gatedOut.
			_ = fn.Return([]compute.Value{sumNode, gatedOut}, nil)
			exec, err := bldr.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			cf := exec.(*Executable).mainFn
			if len(cf.layerNormSumSkipped) != 1 {
				t.Fatalf("expected 1 layerNormSumSkipped entry (PreWriteSum fusion), got %d", len(cf.layerNormSumSkipped))
			}
			foundPreWrite, foundSiLUGate := false, false
			for _, n := range cf.nodes {
				if !cf.live[n.id] || n.opType != compute.OpTypeFusedLayerNorm {
					continue
				}
				p := n.data.(fusedLayerNormParams)
				if p.ResidualMode == layerNormResidualPreWriteSum {
					foundPreWrite = true
				}
				if p.ResidualMode == layerNormResidualPostSiLUGate {
					foundSiLUGate = true
				}
			}
			if !foundPreWrite || !foundSiLUGate {
				t.Fatalf("expected both PreWriteSum (%v) and PostSiLUGate (%v) fusions", foundPreWrite, foundSiLUGate)
			}

			// CPU reference.
			wantSum := make([]float64, outer*normSize)
			wantNorm1 := make([]float64, outer*normSize)
			wantGated := make([]float64, outer*normSize)
			for r := range outer {
				sq := 0.0
				for c := range normSize {
					idx := r*normSize + c
					s := float64(xData[idx]) + float64(resData[idx])
					wantSum[idx] = s
					sq += s * s
				}
				inv := 1.0 / math.Sqrt(sq/float64(normSize)+1e-6)
				sq2 := 0.0
				for c := range normSize {
					idx := r*normSize + c
					v := wantSum[idx] * inv * float64(gammaData[c])
					wantNorm1[idx] = v
					sq2 += v * v
				}
				inv2 := 1.0 / math.Sqrt(sq2/float64(normSize)+1e-6)
				for c := range normSize {
					idx := r*normSize + c
					g := float64(gateData[idx])
					silu := g / (1.0 + math.Exp(-g))
					wantGated[idx] = wantNorm1[idx] * inv2 * float64(gammaData[c]) * silu
				}
			}

			bx, _ := b.BufferFromFlatData(0, xData, shape)
			bres, _ := b.BufferFromFlatData(0, resData, shape)
			bgate, _ := b.BufferFromFlatData(0, gateData, shape)
			defer func() {
				_ = bx.Finalize()
				_ = bres.Finalize()
				_ = bgate.Finalize()
			}()
			_ = gammaShape

			for iter := range 2 {
				outs, err := exec.Execute([]compute.Buffer{bx, bres, bgate}, []bool{false, false, false}, 0)
				if err != nil {
					t.Fatalf("iter %d Execute: %+v", iter, err)
				}
				gotSum := bufferToFloat64s(t, outs[0])
				gotGated := bufferToFloat64s(t, outs[1])
				_ = outs[0].Finalize()
				_ = outs[1].Finalize()
				for i := range wantSum {
					if diff := math.Abs(gotSum[i] - wantSum[i]); diff > 1e-4 {
						t.Fatalf("iter %d sum[%d]: got %v want %v", iter, i, gotSum[i], wantSum[i])
					}
					if diff := math.Abs(gotGated[i] - wantGated[i]); diff > 1e-3 {
						t.Fatalf("iter %d gated[%d]: got %v want %v", iter, i, gotGated[i], wantGated[i])
					}
				}
			}
		})
	}
}

func TestFuseActMulDynamicBroadcastNotDropped(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	const H = 32
	dtBias := make([]float32, H)
	negExpA := make([]float32, H)
	for i := range H {
		dtBias[i] = 0.5 + float32(i)*0.03
		negExpA[i] = -(0.2 + float32(i%7)*0.1)
	}

	// Regression test for DeltaNet decay chain under dynamic sequence axis:
	//   logDecay = Mul(negExpA [1, 1, 32], Softplus(Add(a [1, ?seq_len, 32], dt_bias [1, 1, 32])))
	// ShapesMatchForBinaryFusion must never pair dynamic axis with static 1 (which previously
	// caused FuseActMul to fuse then silently drop Softplus at runtime).
	dynShape := shapes.MakeDynamic(dtypes.Float32, []int{1, shapes.DynamicDim, H}, []string{"", "seq_len", ""})
	bldr := b.Builder("dyn_softplus_broadcast_regression")
	fn := bldr.Main()
	pa, _ := fn.Parameter("a", dynShape, nil)
	cBias, _ := fn.Constant(dtBias, 1, 1, H)
	cNegExpA, _ := fn.Constant(negExpA, 1, 1, H)
	added, _ := fn.Add(pa, cBias)
	sp, err := fn.FusedActivation(added, compute.ActivationConfig{Type: compute.ActivationSoftplus})
	if err != nil {
		t.Fatalf("FusedActivation(Softplus): %+v", err)
	}
	logDecay, _ := fn.Mul(cNegExpA, sp)
	_ = fn.Return([]compute.Value{logDecay}, nil)

	exec, err := bldr.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	defer exec.Finalize()

	for _, seqLen := range []int{1, 15, 64} {
		aData := make([]float32, seqLen*H)
		want := make([]float64, seqLen*H)
		for s := range seqLen {
			for h := range H {
				v := float32((s*13+h*7)%23-11) * 0.4
				aData[s*H+h] = v
				x := float64(v) + float64(dtBias[h])
				var spVal float64
				if x > 0 {
					spVal = x + math.Log1p(math.Exp(-x))
				} else {
					spVal = math.Log1p(math.Exp(x))
				}
				want[s*H+h] = float64(negExpA[h]) * spVal
			}
		}
		ba, err := b.BufferFromFlatData(0, aData, shapes.Make(dtypes.Float32, 1, seqLen, H))
		if err != nil {
			t.Fatal(err)
		}
		outs, err := exec.Execute([]compute.Buffer{ba}, []bool{true}, 0)
		if err != nil {
			t.Fatalf("S=%d Execute: %+v", seqLen, err)
		}
		got := bufferToFloat64s(t, outs[0])
		_ = outs[0].Finalize()
		for i := range want {
			if diff := math.Abs(got[i] - want[i]); diff > 1e-4 || math.IsNaN(got[i]) {
				t.Fatalf("S=%d idx=%d: got %v, want %v (diff %v)", seqLen, i, got[i], want[i], diff)
			}
		}
	}
}

func TestSDPASplitKVGQAVec(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	cases := []struct {
		name     string
		dt       dtypes.DType
		layout   compute.AttentionAxesLayout
		batch    int
		numH     int
		numKVH   int
		kvLen    int
		headDim  int
		qLens    []int32
		kvLens   []int32
		boolMask bool
		validKV  int
		causal   bool
	}{
		{"F16_BHSD_GQA4_D128_SeqLens473", dtypes.Float16, compute.AttentionAxesLayoutBHSD, 1, 32, 8, 1536, 128, []int32{1}, []int32{473}, false, 0, false},
		{"F16_BSHD_GQA4_D128_SeqLens19", dtypes.Float16, compute.AttentionAxesLayoutBSHD, 1, 32, 8, 512, 128, []int32{1}, []int32{19}, false, 0, false},
		{"F16_BHSD_GQA6_D80_PartialLanes", dtypes.Float16, compute.AttentionAxesLayoutBHSD, 1, 12, 2, 256, 80, []int32{1}, []int32{177}, false, 0, false},
		{"F16_BHSD_GQA8_D256_Vec32", dtypes.Float16, compute.AttentionAxesLayoutBHSD, 1, 16, 2, 512, 256, []int32{1}, []int32{311}, false, 0, false},
		{"BF16_BHSD_GQA4_D128_BoolMask", dtypes.BFloat16, compute.AttentionAxesLayoutBHSD, 1, 16, 4, 512, 128, nil, nil, true, 137, false},
		{"BF16_BSHD_GQA2_D256_Vec32", dtypes.BFloat16, compute.AttentionAxesLayoutBSHD, 1, 8, 4, 384, 256, []int32{1}, []int32{384}, false, 0, false},
		{"F32_BHSD_MHA_D64_Vec16", dtypes.Float32, compute.AttentionAxesLayoutBHSD, 1, 8, 8, 512, 64, []int32{1}, []int32{1}, false, 0, false},
		{"F32_BHSD_GQA4_D128_Vec32", dtypes.Float32, compute.AttentionAxesLayoutBHSD, 1, 16, 4, 512, 128, []int32{1}, []int32{255}, false, 0, false},
		{"F16_BHSD_B2_EdgeSeqLensZeroAndPadded", dtypes.Float16, compute.AttentionAxesLayoutBHSD, 2, 8, 2, 256, 128, []int32{1, 0}, []int32{0, 120}, false, 0, false},
		{"F16_BHSD_B2_MixedSeqLens", dtypes.Float16, compute.AttentionAxesLayoutBHSD, 2, 12, 2, 512, 128, []int32{1, 1}, []int32{17, 419}, false, 0, false},
		{"F16_BHSD_Causal", dtypes.Float16, compute.AttentionAxesLayoutBHSD, 1, 8, 2, 256, 128, nil, nil, false, 0, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			const seqLen = 1
			scale := 1.0 / math.Sqrt(float64(tc.headDim))
			var qShape, kvShape shapes.Shape
			if tc.layout == compute.AttentionAxesLayoutBHSD {
				qShape = shapes.Make(tc.dt, tc.batch, tc.numH, seqLen, tc.headDim)
				kvShape = shapes.Make(tc.dt, tc.batch, tc.numKVH, tc.kvLen, tc.headDim)
			} else {
				qShape = shapes.Make(tc.dt, tc.batch, seqLen, tc.numH, tc.headDim)
				kvShape = shapes.Make(tc.dt, tc.batch, tc.kvLen, tc.numKVH, tc.headDim)
			}

			qF32 := make([]float32, qShape.Size())
			kF32 := make([]float32, kvShape.Size())
			vF32 := make([]float32, kvShape.Size())
			for i := range qF32 {
				qF32[i] = float32((i*7+3)%19-9) * 0.05
			}
			for i := range kF32 {
				kF32[i] = float32((i*11+5)%17-8) * 0.05
				vF32[i] = float32((i*13+1)%15-7) * 0.05
			}

			var boolMaskData []bool
			if tc.boolMask {
				boolMaskData = make([]bool, tc.batch*1*seqLen*tc.kvLen)
				for bi := range tc.batch {
					for kv := range tc.kvLen {
						boolMaskData[bi*tc.kvLen+kv] = kv < tc.validKV
					}
				}
			}

			qIdx := func(bi, h, d int) int {
				// For seqLen == 1, BHSD and BSHD have identical flat offsets ((bi*numH+h)*D + d).
				return (bi*tc.numH+h)*tc.headDim + d
			}
			kvIdx := func(bi, kvh, kv, d int) int {
				if tc.layout == compute.AttentionAxesLayoutBHSD {
					return ((bi*tc.numKVH+kvh)*tc.kvLen+kv)*tc.headDim + d
				}
				return ((bi*tc.kvLen+kv)*tc.numKVH+kvh)*tc.headDim + d
			}

			// Exact FP64 CPU reference.
			want := make([]float64, qShape.Size())
			groupSize := tc.numH / tc.numKVH
			for bi := range tc.batch {
				paddedQ := false
				kvLim := tc.kvLen
				if tc.qLens != nil {
					if tc.qLens[bi] <= 0 {
						paddedQ = true
					}
				}
				if tc.kvLens != nil {
					if tc.kvLens[bi] <= 0 {
						kvLim = 0
					} else if int(tc.kvLens[bi]) < kvLim {
						kvLim = int(tc.kvLens[bi])
					}
				}
				if tc.causal && 1 < kvLim {
					kvLim = 1
				}
				if paddedQ || kvLim == 0 {
					continue
				}
				for h := range tc.numH {
					kvh := h / groupSize
					scores := make([]float64, kvLim)
					maxScore := math.Inf(-1)
					for kv := range kvLim {
						if tc.boolMask && !boolMaskData[bi*tc.kvLen+kv] {
							scores[kv] = math.Inf(-1)
							continue
						}
						dot := 0.0
						for d := range tc.headDim {
							dot += float64(qF32[qIdx(bi, h, d)]) * float64(kF32[kvIdx(bi, kvh, kv, d)])
						}
						sc := dot * scale
						scores[kv] = sc
						if sc > maxScore {
							maxScore = sc
						}
					}
					if math.IsInf(maxScore, -1) {
						continue
					}
					sumExp := 0.0
					for kv := range kvLim {
						if !math.IsInf(scores[kv], -1) {
							scores[kv] = math.Exp(scores[kv] - maxScore)
							sumExp += scores[kv]
						} else {
							scores[kv] = 0
						}
					}
					for d := range tc.headDim {
						acc := 0.0
						for kv := range kvLim {
							if scores[kv] != 0 {
								acc += (scores[kv] / sumExp) * float64(vF32[kvIdx(bi, kvh, kv, d)])
							}
						}
						want[qIdx(bi, h, d)] = acc
					}
				}
			}

			bldr := b.Builder("sdpa_splitkv_gqa_vec_" + tc.name)
			fn := bldr.Main()
			pq, _ := fn.Parameter("q", qShape, nil)
			pk, _ := fn.Parameter("k", kvShape, nil)
			pv, _ := fn.Parameter("v", kvShape, nil)
			params := []compute.Buffer{
				makeTypedBuf(t, b, tc.dt, qF32, qShape),
				makeTypedBuf(t, b, tc.dt, kF32, kvShape),
				makeTypedBuf(t, b, tc.dt, vF32, kvShape),
			}
			cfg := &compute.ScaledDotProductAttentionConfig{
				Scale:  scale,
				Causal: tc.causal,
			}
			if tc.boolMask {
				mShape := shapes.Make(dtypes.Bool, tc.batch, 1, seqLen, tc.kvLen)
				maskVal, _ := fn.Parameter("mask", mShape, nil)
				mb, err := b.BufferFromFlatData(0, boolMaskData, mShape)
				if err != nil {
					t.Fatal(err)
				}
				params = append(params, mb)
				cfg.Mask = maskVal
			}
			if tc.qLens != nil {
				lShape := shapes.Make(dtypes.Int32, tc.batch)
				qLenVal, _ := fn.Parameter("q_lens", lShape, nil)
				kvLenVal, _ := fn.Parameter("kv_lens", lShape, nil)
				qlb, err := b.BufferFromFlatData(0, tc.qLens, lShape)
				if err != nil {
					t.Fatal(err)
				}
				kvlb, err := b.BufferFromFlatData(0, tc.kvLens, lShape)
				if err != nil {
					t.Fatal(err)
				}
				params = append(params, qlb, kvlb)
				cfg.QuerySeqLen = qLenVal
				cfg.KeyValueSeqLen = kvLenVal
			}
			defer func() {
				for _, p := range params {
					_ = p.Finalize()
				}
			}()

			out, _, err := fn.FusedScaledDotProductAttention(pq, pk, pv, tc.layout, cfg)
			if err != nil {
				t.Fatalf("FusedScaledDotProductAttention: %+v", err)
			}
			_ = fn.Return([]compute.Value{out}, nil)
			exec, err := bldr.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			donate := make([]bool, len(params))
			tol := 1e-3
			if tc.dt == dtypes.Float16 || tc.dt == dtypes.BFloat16 {
				tol = 1.5e-2
			}
			for iter := range 3 {
				outs, err := exec.Execute(params, donate, 0)
				if err != nil {
					t.Fatalf("iter %d Execute: %+v", iter, err)
				}
				got := bufferToFloat64s(t, outs[0])
				_ = outs[0].Finalize()
				for i := range want {
					if diff := math.Abs(got[i] - want[i]); diff > tol || math.IsNaN(got[i]) {
						t.Fatalf("iter %d idx %d: got %v want %v (diff %v > %v)", iter, i, got[i], want[i], diff, tol)
					}
				}
			}
		})
	}
}

func BenchmarkSDPASplitKVGQA(b *testing.B) {
	backend, err := New("streams=1,graph=true")
	if err != nil {
		b.Skipf("CUDA backend unavailable: %v", err)
	}
	defer backend.Finalize()
	cb := backend.(*Backend)

	const (
		B       = 1
		numH    = 32
		numKVH  = 8
		seqLen  = 1
		kvCap   = 1536
		headDim = 128
	)
	scale := 1.0 / math.Sqrt(float64(headDim))
	qShape := shapes.Make(dtypes.Float16, B, numH, seqLen, headDim)
	kvShape := shapes.Make(dtypes.Float16, B, numKVH, kvCap, headDim)
	lenShape := shapes.Make(dtypes.Int32, B)

	qData := make([]float16.Float16, qShape.Size())
	kData := make([]float16.Float16, kvShape.Size())
	vData := make([]float16.Float16, kvShape.Size())
	for i := range qData {
		qData[i] = float16.FromFloat32(float32((i*7+3)%19-9) * 0.05)
	}
	for i := range kData {
		kData[i] = float16.FromFloat32(float32((i*11+5)%17-8) * 0.05)
		vData[i] = float16.FromFloat32(float32((i*13+1)%15-7) * 0.05)
	}

	// Chain 36 SDPA calls inside one graph to measure pure back-to-back GPU kernel time
	// matching a 36-layer Qwen3-4B decode step with zero per-op Go/sync overhead.
	const layers = 36
	bldr := cb.Builder("bench_sdpa_gqa")
	fn := bldr.Main()
	pq, _ := fn.Parameter("q", qShape, nil)
	pk, _ := fn.Parameter("k", kvShape, nil)
	pv, _ := fn.Parameter("v", kvShape, nil)
	pql, _ := fn.Parameter("ql", lenShape, nil)
	pkvl, _ := fn.Parameter("kvl", lenShape, nil)
	cur := pq
	for range layers {
		var err error
		cur, _, err = fn.FusedScaledDotProductAttention(cur, pk, pv, compute.AttentionAxesLayoutBHSD, &compute.ScaledDotProductAttentionConfig{
			Scale:          scale,
			QuerySeqLen:    pql,
			KeyValueSeqLen: pkvl,
		})
		if err != nil {
			b.Fatal(err)
		}
	}
	_ = fn.Return([]compute.Value{cur}, nil)
	exec, err := bldr.Compile()
	if err != nil {
		b.Fatal(err)
	}
	defer exec.Finalize()

	qb, _ := cb.BufferFromFlatData(0, qData, qShape)
	kb, _ := cb.BufferFromFlatData(0, kData, kvShape)
	vb, _ := cb.BufferFromFlatData(0, vData, kvShape)
	qlb, _ := cb.BufferFromFlatData(0, []int32{1}, lenShape)
	defer func() {
		_ = qb.Finalize()
		_ = kb.Finalize()
		_ = vb.Finalize()
		_ = qlb.Finalize()
	}()

	for _, kvLim := range []int32{150, 470, 700, 1024, 1536} {
		b.Run(fmt.Sprintf("L2_F16_H32_KV8_D128_kv%d", kvLim), func(b *testing.B) {
			kvlb, _ := cb.BufferFromFlatData(0, []int32{kvLim}, lenShape)
			defer kvlb.Finalize()
			params := []compute.Buffer{qb, kb, vb, qlb, kvlb}
			donate := []bool{false, false, false, false, false}
			// Warm up CUDA graph capture.
			for range 5 {
				outs, err := exec.Execute(params, donate, 0)
				if err != nil {
					b.Fatal(err)
				}
				_ = outs[0].Finalize()
			}
			syncGPU := func() {
				if err := cb.devCtx.WithContext(func() error { return cb.api.CtxSynchronize() }); err != nil {
					b.Fatal(err)
				}
			}
			syncGPU()

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				outs, err := exec.Execute(params, donate, 0)
				if err != nil {
					b.Fatal(err)
				}
				_ = outs[0].Finalize()
			}
			syncGPU()
			elapsed := b.Elapsed()
			b.StopTimer()
			perLayerUs := float64(elapsed.Nanoseconds()) / (float64(b.N) * float64(layers) * 1000.0)
			b.ReportMetric(perLayerUs, "µs/layer")
		})
	}

	// Cold-DRAM 36-layer benchmark: 36 distinct K and V buffers (226 MB total, exceeding L2)
	// matching real Qwen3-4B decode memory traffic.
	coldBldr := cb.Builder("bench_sdpa_gqa_cold")
	coldFn := coldBldr.Main()
	cpq, _ := coldFn.Parameter("q", qShape, nil)
	cpql, _ := coldFn.Parameter("ql", lenShape, nil)
	cpkvl, _ := coldFn.Parameter("kvl", lenShape, nil)
	coldParams := []compute.Buffer{qb, qlb, nil}
	coldCur := cpq
	for l := range layers {
		pkL, _ := coldFn.Parameter(fmt.Sprintf("k%d", l), kvShape, nil)
		pvL, _ := coldFn.Parameter(fmt.Sprintf("v%d", l), kvShape, nil)
		kbL, _ := cb.BufferFromFlatData(0, kData, kvShape)
		vbL, _ := cb.BufferFromFlatData(0, vData, kvShape)
		coldParams = append(coldParams, kbL, vbL)
		var err error
		coldCur, _, err = coldFn.FusedScaledDotProductAttention(coldCur, pkL, pvL, compute.AttentionAxesLayoutBHSD, &compute.ScaledDotProductAttentionConfig{
			Scale:          scale,
			QuerySeqLen:    cpql,
			KeyValueSeqLen: cpkvl,
		})
		if err != nil {
			b.Fatal(err)
		}
	}
	defer func() {
		for _, p := range coldParams[3:] {
			_ = p.Finalize()
		}
	}()
	_ = coldFn.Return([]compute.Value{coldCur}, nil)
	coldExec, err := coldBldr.Compile()
	if err != nil {
		b.Fatal(err)
	}
	defer coldExec.Finalize()
	coldDonate := make([]bool, len(coldParams))
	for _, kvLim := range []int32{150, 470, 700, 1024, 1536} {
		b.Run(fmt.Sprintf("ColdDRAM_F16_H32_KV8_D128_kv%d", kvLim), func(b *testing.B) {
			kvlb, _ := cb.BufferFromFlatData(0, []int32{kvLim}, lenShape)
			defer kvlb.Finalize()
			coldParams[2] = kvlb
			for range 5 {
				outs, err := coldExec.Execute(coldParams, coldDonate, 0)
				if err != nil {
					b.Fatal(err)
				}
				_ = outs[0].Finalize()
			}
			syncGPU := func() {
				if err := cb.devCtx.WithContext(func() error { return cb.api.CtxSynchronize() }); err != nil {
					b.Fatal(err)
				}
			}
			syncGPU()

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				outs, err := coldExec.Execute(coldParams, coldDonate, 0)
				if err != nil {
					b.Fatal(err)
				}
				_ = outs[0].Finalize()
			}
			syncGPU()
			elapsed := b.Elapsed()
			b.StopTimer()
			perLayerUs := float64(elapsed.Nanoseconds()) / (float64(b.N) * float64(layers) * 1000.0)
			kvBytes := float64(layers) * 2.0 * float64(numKVH) * float64(kvLim) * float64(headDim) * 2.0
			gbps := (kvBytes * float64(b.N)) / float64(elapsed.Nanoseconds())
			b.ReportMetric(perLayerUs, "µs/layer")
			b.ReportMetric(gbps, "GB/s")
		})
	}
}

func TestFuseAttentionQKVPrep(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	refQKVPrep := func(
		qIn, kIn, vIn []float32,
		qGamma, kGamma []float32,
		cosData, sinData []float32,
		kCacheInit, vCacheInit []float32,
		B, numQH, numKVH, S, kvCap, D, halfD int,
		seqAxis int,
		qInBHSD, kInBHSD, vInBHSD bool,
		hasQNorm, hasKNorm bool,
		qEps, qGOff, kEps, kGOff float64,
		hasKCache, hasVCache bool,
		pos int,
	) (wantQ, wantK, wantV []float64) {
		outBHSD := seqAxis == 2
		idx4 := func(bi, hi, si, di, H, Slen int, bhsd bool) int {
			if bhsd {
				return ((bi*H+hi)*Slen+si)*D + di
			}
			return ((bi*Slen+si)*H+hi)*D + di
		}
		applyNormRoPE := func(in []float32, gamma []float32, H int, inBHSD, hasNorm bool, eps, gOff float64, dst []float64, dstSlen, dstPos int) {
			for bi := range B {
				for hi := range H {
					for si := range S {
						vec := make([]float64, D)
						sumSq := 0.0
						for di := range D {
							v := float64(in[idx4(bi, hi, si, di, H, S, inBHSD)])
							vec[di] = v
							sumSq += v * v
						}
						if hasNorm {
							invRMS := 1.0 / math.Sqrt(sumSq/float64(D)+eps)
							for di := range D {
								g := 1.0
								if gamma != nil {
									g = float64(gamma[di]) + gOff
								}
								vec[di] *= invRMS * g
							}
						}
						cBase := (bi*S + si) * halfD
						for di := range halfD {
							a := vec[di]
							bv := vec[di+halfD]
							c := float64(cosData[cBase+di])
							sn := float64(sinData[cBase+di])
							dst[idx4(bi, hi, dstPos+si, di, H, dstSlen, outBHSD)] = a*c - bv*sn
							dst[idx4(bi, hi, dstPos+si, di+halfD, H, dstSlen, outBHSD)] = bv*c + a*sn
						}
						for di := 2 * halfD; di < D; di++ {
							dst[idx4(bi, hi, dstPos+si, di, H, dstSlen, outBHSD)] = vec[di]
						}
					}
				}
			}
		}

		wantQ = make([]float64, B*numQH*S*D)
		applyNormRoPE(qIn, qGamma, numQH, qInBHSD, hasQNorm, qEps, qGOff, wantQ, S, 0)

		clampedPos := pos
		if hasKCache {
			if clampedPos < 0 {
				clampedPos = 0
			}
			if clampedPos > kvCap-S {
				clampedPos = kvCap - S
			}
			wantK = make([]float64, len(kCacheInit))
			for i, v := range kCacheInit {
				wantK[i] = float64(v)
			}
			applyNormRoPE(kIn, kGamma, numKVH, kInBHSD, hasKNorm, kEps, kGOff, wantK, kvCap, clampedPos)
		} else {
			wantK = make([]float64, B*numKVH*S*D)
			applyNormRoPE(kIn, kGamma, numKVH, kInBHSD, hasKNorm, kEps, kGOff, wantK, S, 0)
		}

		if hasVCache {
			wantV = make([]float64, len(vCacheInit))
			for i, v := range vCacheInit {
				wantV[i] = float64(v)
			}
			for bi := range B {
				for hi := range numKVH {
					for si := range S {
						for di := range D {
							wantV[idx4(bi, hi, clampedPos+si, di, numKVH, kvCap, outBHSD)] = float64(vIn[idx4(bi, hi, si, di, numKVH, S, vInBHSD)])
						}
					}
				}
			}
		}
		return wantQ, wantK, wantV
	}

	cases := []struct {
		name      string
		dt        dtypes.DType
		cosDT     dtypes.DType
		B         int
		numQH     int
		numKVH    int
		S         int
		kvCap     int
		D         int
		halfD     int
		seqAxis   int
		qkvProj3D bool // Qwen3 ONNX style: [B, S, H*D] -> Reshape [B*S*H, D] -> RMSNorm -> Reshape -> Transpose([0,2,1,3])
		hasNorm   bool
		gammaOff  float64
		hasCache  bool
		donateKV  bool
		positions []int32
	}{
		{"Qwen3_F16_BHSD_S1_Donated", dtypes.Float16, dtypes.Float16, 1, 32, 8, 1, 64, 128, 64, 2, true, true, 0.0, true, true, []int32{0, 5, 19, -3, 999}},
		{"Qwen3_F16_BHSD_S5_Prefill_Donated", dtypes.Float16, dtypes.Float16, 1, 16, 4, 5, 64, 128, 64, 2, true, true, 0.0, true, true, []int32{0, 12}},
		{"Qwen3_F16_BHSD_S1_NonDonated", dtypes.Float16, dtypes.Float16, 1, 8, 2, 1, 32, 128, 64, 2, true, true, 0.0, true, false, []int32{3, 10}},
		{"Llama_F32_BSHD_NoNorm_S4", dtypes.Float32, dtypes.Float32, 2, 8, 4, 4, 32, 128, 64, 1, false, false, 0.0, true, true, []int32{0, 7, 100}},
		{"Qwen35_BF16_PartialRoPE_F32Cos_GammaOff1_NoCache", dtypes.BFloat16, dtypes.Float32, 2, 8, 2, 3, 0, 256, 32, 1, false, true, 1.0, false, false, []int32{0}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			const eps = 1e-6
			outBHSD := tc.seqAxis == 2
			make4D := func(H, Slen int) shapes.Shape {
				if outBHSD {
					return shapes.Make(tc.dt, tc.B, H, Slen, tc.D)
				}
				return shapes.Make(tc.dt, tc.B, Slen, H, tc.D)
			}

			var qInShape, kInShape, vInShape shapes.Shape
			if tc.qkvProj3D {
				qInShape = shapes.Make(tc.dt, tc.B, tc.S, tc.numQH*tc.D)
				kInShape = shapes.Make(tc.dt, tc.B, tc.S, tc.numKVH*tc.D)
				vInShape = shapes.Make(tc.dt, tc.B, tc.S, tc.numKVH*tc.D)
			} else {
				qInShape = make4D(tc.numQH, tc.S)
				kInShape = make4D(tc.numKVH, tc.S)
				vInShape = make4D(tc.numKVH, tc.S)
			}
			var cosShape shapes.Shape
			if outBHSD {
				cosShape = shapes.Make(tc.cosDT, tc.B, 1, tc.S, tc.halfD)
			} else {
				cosShape = shapes.Make(tc.cosDT, tc.B, tc.S, 1, tc.halfD)
			}
			gammaShape := shapes.Make(tc.dt, tc.D)

			bldr := b.Builder("qkv_prep_" + tc.name)
			fn := bldr.Main()
			pq, _ := fn.Parameter("q", qInShape, nil)
			pk, _ := fn.Parameter("k", kInShape, nil)
			pcos, _ := fn.Parameter("cos", cosShape, nil)
			psin, _ := fn.Parameter("sin", cosShape, nil)

			qGammaData := make([]float32, tc.D)
			kGammaData := make([]float32, tc.D)
			for i := range tc.D {
				qGammaData[i] = 0.8 + float32(i%7)*0.05
				kGammaData[i] = 0.9 + float32(i%5)*0.04
			}

			var qCur, kCur compute.Value = pq, pk
			if tc.qkvProj3D {
				if tc.hasNorm {
					qg, _ := fn.Constant(float32ToTypedSlice(tc.dt, qGammaData), tc.D)
					kg, _ := fn.Constant(float32ToTypedSlice(tc.dt, kGammaData), tc.D)
					q2, _ := fn.Reshape(qCur, tc.B*tc.S*tc.numQH, tc.D)
					q2, _ = fn.FusedLayerNorm(q2, qg, nil, compute.FusedLayerNormConfig{Axes: []int{1}, Epsilon: eps, RMSNorm: true, GammaOffset: tc.gammaOff})
					q2, _ = fn.Reshape(q2, tc.B, tc.S, tc.numQH*tc.D)
					qCur = q2
					k2, _ := fn.Reshape(kCur, tc.B*tc.S*tc.numKVH, tc.D)
					k2, _ = fn.FusedLayerNorm(k2, kg, nil, compute.FusedLayerNormConfig{Axes: []int{1}, Epsilon: eps, RMSNorm: true, GammaOffset: tc.gammaOff})
					k2, _ = fn.Reshape(k2, tc.B, tc.S, tc.numKVH*tc.D)
					kCur = k2
				}
				qCur, _ = fn.Reshape(qCur, tc.B, tc.S, tc.numQH, tc.D)
				qCur, _ = fn.Transpose(qCur, 0, 2, 1, 3)
				kCur, _ = fn.Reshape(kCur, tc.B, tc.S, tc.numKVH, tc.D)
				kCur, _ = fn.Transpose(kCur, 0, 2, 1, 3)
			} else if tc.hasNorm {
				qg, _ := fn.Constant(float32ToTypedSlice(tc.dt, qGammaData), tc.D)
				kg, _ := fn.Constant(float32ToTypedSlice(tc.dt, kGammaData), tc.D)
				qCur, _ = fn.FusedLayerNorm(qCur, qg, nil, compute.FusedLayerNormConfig{Axes: []int{3}, Epsilon: eps, RMSNorm: true, GammaOffset: tc.gammaOff})
				kCur, _ = fn.FusedLayerNorm(kCur, kg, nil, compute.FusedLayerNormConfig{Axes: []int{3}, Epsilon: eps, RMSNorm: true, GammaOffset: tc.gammaOff})
			}

			qOut, err := fn.FusedRoPE(qCur, pcos, psin, compute.FusedRoPEConfig{SeqAxis: tc.seqAxis})
			if err != nil {
				t.Fatal(err)
			}
			kOut, err := fn.FusedRoPE(kCur, pcos, psin, compute.FusedRoPEConfig{SeqAxis: tc.seqAxis})
			if err != nil {
				t.Fatal(err)
			}

			var outsVals []compute.Value
			var kvCacheShape shapes.Shape
			if tc.hasCache {
				kvCacheShape = make4D(tc.numKVH, tc.kvCap)
				pv, _ := fn.Parameter("v", vInShape, nil)
				pkCache, _ := fn.Parameter("k_cache", kvCacheShape, nil)
				pvCache, _ := fn.Parameter("v_cache", kvCacheShape, nil)
				ppos, _ := fn.Parameter("pos", shapes.Make(dtypes.Int32), nil)
				zero, _ := fn.Constant([]int32{0})
				starts := []compute.Value{zero, zero, zero, zero}
				starts[tc.seqAxis] = ppos
				kOut, err = fn.DynamicUpdateSlice(pkCache, kOut, starts)
				if err != nil {
					t.Fatal(err)
				}
				vCur := pv
				if tc.qkvProj3D {
					vCur, _ = fn.Reshape(vCur, tc.B, tc.S, tc.numKVH, tc.D)
					vCur, _ = fn.Transpose(vCur, 0, 2, 1, 3)
				}
				vOut, err := fn.DynamicUpdateSlice(pvCache, vCur, starts)
				if err != nil {
					t.Fatal(err)
				}
				outsVals = []compute.Value{qOut, kOut, vOut}
			} else {
				outsVals = []compute.Value{qOut, kOut}
			}
			_ = gammaShape
			_ = fn.Return(outsVals, nil)

			execIface, err := bldr.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer execIface.Finalize()
			exec := execIface.(*Executable)

			if len(exec.mainFn.fusedQKVPrep) != 1 {
				t.Fatalf("expected 1 fusedQKVPrep entry, got %d", len(exec.mainFn.fusedQKVPrep))
			}
			for _, sp := range exec.mainFn.fusedQKVPrep {
				if sp.HasQNorm != tc.hasNorm || sp.HasKNorm != tc.hasNorm {
					t.Fatalf("HasQNorm=%v HasKNorm=%v want %v", sp.HasQNorm, sp.HasKNorm, tc.hasNorm)
				}
				if sp.HasKCache != tc.hasCache || sp.HasVCache != tc.hasCache {
					t.Fatalf("HasKCache=%v HasVCache=%v want %v", sp.HasKCache, sp.HasVCache, tc.hasCache)
				}
			}

			qF32 := make([]float32, qInShape.Size())
			kF32 := make([]float32, kInShape.Size())
			vF32 := make([]float32, vInShape.Size())
			for i := range qF32 {
				qF32[i] = float32((i*7+3)%19-9) * 0.1
			}
			for i := range kF32 {
				kF32[i] = float32((i*11+5)%17-8) * 0.1
			}
			for i := range vF32 {
				vF32[i] = float32((i*13+2)%15-7) * 0.1
			}
			cosF32 := make([]float32, cosShape.Size())
			sinF32 := make([]float32, cosShape.Size())
			for i := range cosF32 {
				ang := float64(i%31) * 0.17
				cosF32[i] = float32(math.Cos(ang))
				sinF32[i] = float32(math.Sin(ang))
			}

			var kCacheF32, vCacheF32 []float32
			if tc.hasCache {
				kCacheF32 = make([]float32, kvCacheShape.Size())
				vCacheF32 = make([]float32, kvCacheShape.Size())
				for i := range kCacheF32 {
					kCacheF32[i] = float32((i*5+1)%13-6) * 0.05
					vCacheF32[i] = float32((i*3+4)%11-5) * 0.05
				}
			}

			tol := 1e-3
			if tc.dt == dtypes.Float16 {
				tol = 5e-3
			} else if tc.dt == dtypes.BFloat16 {
				tol = 2.5e-2
			}

			var kCacheBuf, vCacheBuf compute.Buffer
			if tc.hasCache {
				kCacheBuf = makeTypedBuf(t, b, tc.dt, kCacheF32, kvCacheShape)
				vCacheBuf = makeTypedBuf(t, b, tc.dt, vCacheF32, kvCacheShape)
				defer func() {
					if kCacheBuf != nil {
						_ = kCacheBuf.Finalize()
					}
					if vCacheBuf != nil {
						_ = vCacheBuf.Finalize()
					}
				}()
			}

			qb := makeTypedBuf(t, b, tc.dt, qF32, qInShape)
			kb := makeTypedBuf(t, b, tc.dt, kF32, kInShape)
			cosb := makeTypedBuf(t, b, tc.cosDT, cosF32, cosShape)
			sinb := makeTypedBuf(t, b, tc.cosDT, sinF32, cosShape)
			var vb compute.Buffer
			if tc.hasCache {
				vb = makeTypedBuf(t, b, tc.dt, vF32, vInShape)
				defer vb.Finalize()
			}
			defer func() {
				_ = qb.Finalize()
				_ = kb.Finalize()
				_ = cosb.Finalize()
				_ = sinb.Finalize()
			}()

			// Keep running CPU reference cache state when donating in-place across steps.
			curKCache := append([]float32(nil), kCacheF32...)
			curVCache := append([]float32(nil), vCacheF32...)

			for stepIdx, posVal := range tc.positions {
				var params []compute.Buffer
				var donate []bool
				var posBuf compute.Buffer
				if tc.hasCache {
					var err error
					posBuf, err = b.BufferFromFlatData(0, []int32{posVal}, shapes.Make(dtypes.Int32))
					if err != nil {
						t.Fatal(err)
					}
					params = []compute.Buffer{qb, kb, cosb, sinb, vb, kCacheBuf, vCacheBuf, posBuf}
					donate = []bool{false, false, false, false, false, tc.donateKV, tc.donateKV, false}
				} else {
					params = []compute.Buffer{qb, kb, cosb, sinb}
					donate = []bool{false, false, false, false}
				}

				outs, err := exec.Execute(params, donate, 0)
				if posBuf != nil {
					_ = posBuf.Finalize()
				}
				if err != nil {
					t.Fatalf("step %d pos=%d Execute: %+v", stepIdx, posVal, err)
				}

				wantQ, wantK, wantV := refQKVPrep(
					qF32, kF32, vF32, qGammaData, kGammaData, cosF32, sinF32, curKCache, curVCache,
					tc.B, tc.numQH, tc.numKVH, tc.S, tc.kvCap, tc.D, tc.halfD,
					tc.seqAxis, !tc.qkvProj3D && outBHSD, !tc.qkvProj3D && outBHSD, !tc.qkvProj3D && outBHSD,
					tc.hasNorm, tc.hasNorm, eps, tc.gammaOff, eps, tc.gammaOff,
					tc.hasCache, tc.hasCache, int(posVal),
				)

				gotQ := bufferToFloat64s(t, outs[0])
				gotK := bufferToFloat64s(t, outs[1])
				_ = outs[0].Finalize()
				for i := range wantQ {
					if diff := math.Abs(gotQ[i] - wantQ[i]); diff > tol || math.IsNaN(gotQ[i]) {
						t.Fatalf("step %d pos=%d Q[%d]: got %v want %v (diff %v > %v)", stepIdx, posVal, i, gotQ[i], wantQ[i], diff, tol)
					}
				}
				for i := range wantK {
					if diff := math.Abs(gotK[i] - wantK[i]); diff > tol || math.IsNaN(gotK[i]) {
						t.Fatalf("step %d pos=%d K[%d]: got %v want %v (diff %v > %v)", stepIdx, posVal, i, gotK[i], wantK[i], diff, tol)
					}
				}
				if tc.hasCache {
					gotV := bufferToFloat64s(t, outs[2])
					for i := range wantV {
						if diff := math.Abs(gotV[i] - wantV[i]); diff > tol || math.IsNaN(gotV[i]) {
							t.Fatalf("step %d pos=%d V[%d]: got %v want %v (diff %v > %v)", stepIdx, posVal, i, gotV[i], wantV[i], diff, tol)
						}
					}
					if tc.donateKV {
						// Next step receives the updated donated caches in-place.
						kCacheBuf = outs[1]
						vCacheBuf = outs[2]
						for i := range wantK {
							curKCache[i] = float32(wantK[i])
							curVCache[i] = float32(wantV[i])
						}
					} else {
						_ = outs[1].Finalize()
						_ = outs[2].Finalize()
					}
				} else {
					_ = outs[1].Finalize()
				}
			}
		})
	}

	// Cross-layer shared cos/sin safety test: 2 consecutive layers sharing the exact same cos/sin
	// must form 2 independent layer-local fusedQKVPrep entries (never pairing Layer 0 with Layer 1).
	t.Run("TwoLayersSharedCosSin", func(t *testing.T) {
		const (
			B, H, KVH, S, D = 1, 8, 2, 1, 64
			halfD           = D / 2
		)
		qShape := shapes.Make(dtypes.Float16, B, H, S, D)
		kvShape := shapes.Make(dtypes.Float16, B, KVH, S, D)
		cShape := shapes.Make(dtypes.Float16, B, 1, S, halfD)

		bldr := b.Builder("qkv_prep_two_layers")
		fn := bldr.Main()
		pq0, _ := fn.Parameter("q0", qShape, nil)
		pk0, _ := fn.Parameter("k0", kvShape, nil)
		pv0, _ := fn.Parameter("v0", kvShape, nil)
		pq1, _ := fn.Parameter("q1", qShape, nil)
		pk1, _ := fn.Parameter("k1", kvShape, nil)
		pv1, _ := fn.Parameter("v1", kvShape, nil)
		pcos, _ := fn.Parameter("cos", cShape, nil)
		psin, _ := fn.Parameter("sin", cShape, nil)

		rq0, _ := fn.FusedRoPE(pq0, pcos, psin, compute.FusedRoPEConfig{SeqAxis: 2})
		rk0, _ := fn.FusedRoPE(pk0, pcos, psin, compute.FusedRoPEConfig{SeqAxis: 2})
		att0, _, _ := fn.FusedScaledDotProductAttention(rq0, rk0, pv0, compute.AttentionAxesLayoutBHSD, &compute.ScaledDotProductAttentionConfig{Scale: 0.125})

		rq1, _ := fn.FusedRoPE(pq1, pcos, psin, compute.FusedRoPEConfig{SeqAxis: 2})
		rk1, _ := fn.FusedRoPE(pk1, pcos, psin, compute.FusedRoPEConfig{SeqAxis: 2})
		att1, _, _ := fn.FusedScaledDotProductAttention(rq1, rk1, pv1, compute.AttentionAxesLayoutBHSD, &compute.ScaledDotProductAttentionConfig{Scale: 0.125})

		sum, _ := fn.Add(att0, att1)
		_ = fn.Return([]compute.Value{sum}, nil)

		execIface, err := bldr.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer execIface.Finalize()
		exec := execIface.(*Executable)
		if len(exec.mainFn.fusedQKVPrep) != 2 {
			t.Fatalf("expected 2 layer-local fusedQKVPrep entries, got %d", len(exec.mainFn.fusedQKVPrep))
		}
	})
}

func float32ToTypedSlice(dt dtypes.DType, src []float32) any {
	switch dt {
	case dtypes.Float32:
		return src
	case dtypes.Float16:
		out := make([]float16.Float16, len(src))
		for i, v := range src {
			out[i] = float16.FromFloat32(v)
		}
		return out
	case dtypes.BFloat16:
		out := make([]bfloat16.BFloat16, len(src))
		for i, v := range src {
			out[i] = bfloat16.FromFloat32(v)
		}
		return out
	default:
		panic(fmt.Sprintf("unsupported dtype %s", dt))
	}
}
