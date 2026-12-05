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
