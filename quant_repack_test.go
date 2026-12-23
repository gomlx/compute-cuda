// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"bytes"
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func repackReadFloat32s(t *testing.T, _ *Backend, buf compute.Buffer) []float32 {
	t.Helper()
	f64 := bufferToFloat64s(t, buf)
	out := make([]float32, len(f64))
	for i, v := range f64 {
		out[i] = float32(v)
	}
	return out
}

func assertRelCloseF32(t *testing.T, label string, got, want []float32, relTol, absTol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length mismatch got=%d want=%d", label, len(got), len(want))
	}
	var maxDiff, maxRef float64
	maxIdx := -1
	for i := range want {
		g := float64(got[i])
		w := float64(want[i])
		if math.IsNaN(g) || math.IsInf(g, 0) {
			t.Fatalf("%s[%d]: non-finite got=%v want=%v", label, i, g, w)
		}
		if aw := math.Abs(w); aw > maxRef {
			maxRef = aw
		}
		d := math.Abs(g - w)
		if d > maxDiff {
			maxDiff = d
			maxIdx = i
		}
	}
	thresh := absTol + relTol*maxRef
	if maxDiff > thresh {
		t.Fatalf("%s: maxDiff=%.6g > thresh=%.6g (maxRef=%.6g, worst[%d] got=%.6g want=%.6g)",
			label, maxDiff, thresh, maxRef, maxIdx, got[maxIdx], want[maxIdx])
	}
}

// TestGGMLRepackUnpackRoundTrip verifies bit-exact lossless round-tripping
// (native -> quant_repack_ggml_* -> quant_unpack_ggml_* == native) for all 4 repacked GGML formats.
func TestGGMLRepackUnpackRoundTrip(t *testing.T) {
	bk := newInternalBackendOrSkip(t, "streams=1,nograph")
	defer bk.Finalize()
	if !bk.devCtx.Info().SupportsInt8TensorCore() {
		t.Skip("GPU does not support sm_80+ INT8 Tensor Cores")
	}

	types := []compute.GGMLQuantType{
		compute.GGMLQ4_K,
		compute.GGMLQ5_K,
		compute.GGMLQ8_0,
		compute.GGMLQ4_0,
	}
	for _, qt := range types {
		t.Run(qt.String(), func(t *testing.T) {
			const (
				N = 64
				K = 512
			)
			rfmt, _, ok := ggmlTypeToRepackFormat(qt)
			if !ok {
				t.Fatalf("expected repack format for %s", qt)
			}
			wBytes := makeDeterministicGGMLWeights(qt, N, K)
			bpr := len(wBytes) / N
			sh := shapes.Make(dtypes.Uint8, N, bpr)

			srcBufI, err := bk.BufferFromFlatData(0, wBytes, sh)
			if err != nil {
				t.Fatalf("BufferFromFlatData: %+v", err)
			}
			defer srcBufI.Finalize()
			srcBuf := srcBufI.(*Buffer)

			var repackedBuf, unpackedBuf *Buffer
			lane := bk.acquireExecLane()
			err = bk.devCtx.WithContext(func() error {
				stream := lane.stream
				var allocErr error
				repackedBuf, allocErr = bk.newDeviceBufferOnStreamInContextLocked(0, sh, stream)
				if allocErr != nil {
					return allocErr
				}
				unpackedBuf, allocErr = bk.newDeviceBufferOnStreamInContextLocked(0, sh, stream)
				if allocErr != nil {
					return allocErr
				}
				sp, _ := srcBuf.devicePtrLocked()
				rp, _ := repackedBuf.devicePtrLocked()
				up, _ := unpackedBuf.devicePtrLocked()
				if err := bk.launchRepackGGMLInContext(rfmt, sp, rp, N, K, uint64(bpr), stream); err != nil {
					return err
				}
				if err := bk.launchUnpackGGMLInContext(rfmt, rp, up, N, K, uint64(bpr), stream); err != nil {
					return err
				}
				return bk.api.StreamSynchronize(stream)
			})
			bk.releaseExecLane(lane)
			if err != nil {
				t.Fatalf("repack/unpack failed: %+v", err)
			}
			defer repackedBuf.Finalize()
			defer unpackedBuf.Finalize()

			got := make([]uint8, len(wBytes))
			if err := unpackedBuf.ToFlatData(got); err != nil {
				t.Fatalf("ToFlatData: %+v", err)
			}
			if !bytes.Equal(got, wBytes) {
				for i := range wBytes {
					if got[i] != wBytes[i] {
						t.Fatalf("%s round-trip mismatch at byte %d: got 0x%02x want 0x%02x", qt, i, got[i], wBytes[i])
					}
				}
			}
		})
	}
}

// TestGGMLRepackedAndNonRepackedAllFormats verifies numerical accuracy across all 4 formats
// (Q4_K, Q5_K, Q8_0, Q4_0) and all 3 float dtypes (F32, F16, BF16) for BOTH:
//   - Repacked donated constants (ConstantFromBuffer(w, true))
//   - Non-repacked constants (ConstantFromBuffer(w, false)) & Parameter weights
// covering M=1 (standalone, gated, multi), M=8 (tiny+SplitK), M=48 (small), M=128 (med),
// bias + activation, CUDA Graph capture/replay, cross-graph SharedConstant reuse, and
// QuantizedGather / tied-embedding safety.
func TestGGMLRepackedAndNonRepackedAllFormats(t *testing.T) {
	bk := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer bk.Finalize()
	if !bk.devCtx.Info().SupportsInt8TensorCore() {
		t.Skip("GPU does not support sm_80+ INT8 Tensor Cores")
	}

	formats := []compute.GGMLQuantType{
		compute.GGMLQ4_K,
		compute.GGMLQ5_K,
		compute.GGMLQ8_0,
		compute.GGMLQ4_0,
	}
	floatDTypes := []dtypes.DType{
		dtypes.Float32,
		dtypes.Float16,
		dtypes.BFloat16,
	}

	// 1. Standalone FusedQuantizedDense: donated (repacked) vs non-donated (native) vs Parameter (native)
	// across all 4 formats, all 3 dtypes, M=1 / M=8 (tiny+SplitK) / M=48 (small) / M=128 (med).
	type standaloneCase struct {
		name     string
		M, K, N  int
		withBias bool
		act      compute.ActivationType
	}
	standaloneCases := []standaloneCase{
		{"M1_nobias", 1, 512, 64, false, compute.ActivationNone},
		{"M1_bias_silu", 1, 512, 96, true, compute.ActivationSilu},
		{"M8_tiny_splitk", 8, 1024, 64, true, compute.ActivationGelu},
		{"M48_small", 48, 512, 64, false, compute.ActivationNone},
		{"M128_med_bias", 128, 512, 128, true, compute.ActivationRelu},
	}

	for _, qt := range formats {
		expectedFmt, _, _ := ggmlTypeToRepackFormat(qt)
		for _, dt := range floatDTypes {
			for _, sc := range standaloneCases {
				name := fmt.Sprintf("Standalone/%s/%s/%s", qt, dt, sc.name)
				t.Run(name, func(t *testing.T) {
					wBytes := makeDeterministicGGMLWeights(qt, sc.N, sc.K)
					bpr := len(wBytes) / sc.N
					wShape := shapes.Make(dtypes.Uint8, sc.N, bpr)

					xVals := make([]float64, sc.M*sc.K)
					for i := range xVals {
						xVals[i] = float64((i%19)-9) * 0.05
					}
					var biasVals []float64
					if sc.withBias {
						biasVals = make([]float64, sc.N)
						for i := range biasVals {
							biasVals[i] = float64((i%11)-5) * 0.1
						}
					}

					cfg := compute.FusedQuantizedDenseConfig{
						WeightLayout:       compute.DenseLayoutOutputsInput,
						WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: qt},
						QuantizedMatmul:    true,
						Activation:         compute.ActivationConfig{Type: sc.act},
					}
					refCfg := cfg
					refCfg.QuantizedMatmul = false // float dequant + cuBLAS reference

					runGraph := func(mode string, useCfg compute.FusedQuantizedDenseConfig) ([]float32, ggmlRepackFormat) {
						bld := bk.Builder("test_" + mode)
						fn := bld.Main()
						px, err := fn.Parameter("x", shapes.Make(dt, sc.M, sc.K), nil)
						if err != nil {
							t.Fatal(err)
						}
						var pw compute.Value
						var wParamBuf compute.Buffer
						switch mode {
						case "donated":
							wb, err := bk.BufferFromFlatData(0, wBytes, wShape)
							if err != nil {
								t.Fatal(err)
							}
							pw, err = fn.ConstantFromBuffer(wb, true)
							if err != nil {
								t.Fatal(err)
							}
						case "nondonated":
							wb, err := bk.BufferFromFlatData(0, wBytes, wShape)
							if err != nil {
								t.Fatal(err)
							}
							defer wb.Finalize()
							pw, err = fn.ConstantFromBuffer(wb, false)
							if err != nil {
								t.Fatal(err)
							}
						case "param":
							pw, err = fn.Parameter("w", wShape, nil)
							if err != nil {
								t.Fatal(err)
							}
							wParamBuf, err = bk.BufferFromFlatData(0, wBytes, wShape)
							if err != nil {
								t.Fatal(err)
							}
							defer wParamBuf.Finalize()
						}
						var biasVal compute.Value
						if sc.withBias {
							biasVal, err = fn.Constant(floatSliceForDType(dt, biasVals), sc.N)
							if err != nil {
								t.Fatal(err)
							}
						}
						y, err := fn.FusedQuantizedDense(px, pw, biasVal, useCfg)
						if err != nil {
							t.Fatal(err)
						}
						if err := fn.Return([]compute.Value{y}, nil); err != nil {
							t.Fatal(err)
						}
						execI, err := bld.Compile()
						if err != nil {
							t.Fatal(err)
						}
						defer execI.Finalize()
						exec := execI.(*Executable)

						var gotFmt ggmlRepackFormat
						if mode != "param" {
							wNodeID := pw.(*irNode).id
							if cb := exec.mainFn.constBufs[wNodeID]; cb != nil && cb.storage != nil {
								gotFmt = cb.storage.repackFmt
							}
						}

						bx := mmqBufFromFloat64s(t, bk, dt, xVals, sc.M, sc.K)
						defer bx.Finalize()
						ins := []compute.Buffer{bx}
						if wParamBuf != nil {
							ins = append(ins, wParamBuf)
						}
						// Run twice to exercise both capture and replay on CUDA Graph!
						var last []float32
						for range 2 {
							outs, err := exec.Execute(ins, nil, 0)
							if err != nil {
								t.Fatal(err)
							}
							last = repackReadFloat32s(t, bk, outs[0])
							_ = outs[0].Finalize()
						}
						return last, gotFmt
					}

					refOut, _ := runGraph("param", refCfg)
					repackedOut, repackedFmt := runGraph("donated", cfg)
					nativeConstOut, nativeConstFmt := runGraph("nondonated", cfg)
					nativeParamOut, _ := runGraph("param", cfg)

					if repackedFmt != expectedFmt {
						t.Fatalf("donated constant expected repackFmt=%d, got %d", expectedFmt, repackedFmt)
					}
					if nativeConstFmt != repackNone {
						t.Fatalf("non-donated constant must NOT repack: got repackFmt=%d", nativeConstFmt)
					}

					relTol, absTol := 0.025, 0.05
					if dt != dtypes.Float32 {
						relTol, absTol = 0.04, 0.1
					}
					assertRelCloseF32(t, "repacked_vs_ref", repackedOut, refOut, relTol, absTol)
					assertRelCloseF32(t, "repacked_vs_native_const", repackedOut, nativeConstOut, relTol, absTol)
					assertRelCloseF32(t, "repacked_vs_native_param", repackedOut, nativeParamOut, relTol, absTol)
				})
			}
		}
	}

	// 2. FusedGatedDense (gate+up+SiLU) and FusedMultiDense (Q+K+V) for M=1 and M=64 across all 4 formats
	// comparing donated (repacked merged) vs non-donated (native merged).
	for _, qt := range formats {
		expectedFmt, _, _ := ggmlTypeToRepackFormat(qt)
		for _, M := range []int{1, 64} {
			t.Run(fmt.Sprintf("GatedAndMulti/%s/M%d", qt, M), func(t *testing.T) {
				const (
					K       = 512
					halfDim = 64
				)
				qDims := []int{64, 32, 32}
				wGate := makeDeterministicGGMLWeights(qt, halfDim, K)
				wUp := makeDeterministicGGMLWeights(qt, halfDim, K)
				for i := range wUp {
					wUp[i] ^= 0x11
				}
				wQKV := make([][]uint8, len(qDims))
				for i, d := range qDims {
					w := makeDeterministicGGMLWeights(qt, d, K)
					for j := range w {
						w[j] ^= uint8(i * 7)
					}
					wQKV[i] = w
				}
				bpr := len(wGate) / halfDim

				xVals := make([]float64, M*K)
				for i := range xVals {
					xVals[i] = float64((i%23)-11) * 0.04
				}

				run := func(donate bool) (gatedOut []float32, qkvOuts [][]float32, gatedFmt, multiFmt ggmlRepackFormat) {
					bld := bk.Builder(fmt.Sprintf("gm_%v", donate))
					fn := bld.Main()
					px, err := fn.Parameter("x", shapes.Make(dtypes.Float32, M, K), nil)
					if err != nil {
						t.Fatal(err)
					}
					mkConst := func(data []uint8, N int) compute.Value {
						buf, err := bk.BufferFromFlatData(0, data, shapes.Make(dtypes.Uint8, N, bpr))
						if err != nil {
							t.Fatal(err)
						}
						if !donate {
							defer buf.Finalize()
						}
						v, err := fn.ConstantFromBuffer(buf, donate)
						if err != nil {
							t.Fatal(err)
						}
						return v
					}
					cfg := compute.FusedQuantizedDenseConfig{
						WeightLayout:       compute.DenseLayoutOutputsInput,
						WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: qt},
						QuantizedMatmul:    true,
					}
					wg := mkConst(wGate, halfDim)
					wu := mkConst(wUp, halfDim)
					gOut, err := fn.FusedQuantizedDense(px, wg, nil, cfg)
					if err != nil {
						t.Fatal(err)
					}
					uOut, err := fn.FusedQuantizedDense(px, wu, nil, cfg)
					if err != nil {
						t.Fatal(err)
					}
					gAct, err := fn.FusedActivation(gOut, compute.ActivationConfig{Type: compute.ActivationSilu})
					if err != nil {
						t.Fatal(err)
					}
					glu, err := fn.Mul(gAct, uOut)
					if err != nil {
						t.Fatal(err)
					}

					// MultiDense on a separate LayerNorm'd branch so gate+up and QKV are distinct groups.
					gamma, _ := fn.Constant(floatSliceForDType(dtypes.Float32, makeOnes(K)), K)
					xNorm, err := fn.FusedLayerNorm(px, gamma, nil, compute.FusedLayerNormConfig{Axes: []int{1}, Epsilon: 1e-5, RMSNorm: true})
					if err != nil {
						t.Fatal(err)
					}
					outsVal := []compute.Value{glu}
					for i, d := range qDims {
						wv := mkConst(wQKV[i], d)
						o, err := fn.FusedQuantizedDense(xNorm, wv, nil, cfg)
						if err != nil {
							t.Fatal(err)
						}
						outsVal = append(outsVal, o)
					}
					if err := fn.Return(outsVal, nil); err != nil {
						t.Fatal(err)
					}
					execI, err := bld.Compile()
					if err != nil {
						t.Fatal(err)
					}
					defer execI.Finalize()
					exec := execI.(*Executable)
					for id := range exec.mainFn.fusedGatedDense {
						if mb := exec.mainFn.mergedWeights[id]; mb != nil {
							gatedFmt = mb.storage.repackFmt
						}
					}
					for id := range exec.mainFn.fusedMultiDense {
						if mb := exec.mainFn.mergedWeights[id]; mb != nil {
							multiFmt = mb.storage.repackFmt
						}
					}

					bx := mmqBufFromFloat64s(t, bk, dtypes.Float32, xVals, M, K)
					defer bx.Finalize()
					outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
					if err != nil {
						t.Fatal(err)
					}
					gatedOut = repackReadFloat32s(t, bk, outs[0])
					qkvOuts = make([][]float32, len(qDims))
					for i := range qDims {
						qkvOuts[i] = repackReadFloat32s(t, bk, outs[1+i])
					}
					for _, o := range outs {
						_ = o.Finalize()
					}
					return gatedOut, qkvOuts, gatedFmt, multiFmt
				}

				gRep, qkvRep, gFmt, mFmt := run(true)
				gNat, qkvNat, gNatFmt, mNatFmt := run(false)
				if gFmt != expectedFmt || mFmt != expectedFmt {
					t.Fatalf("donated merged expected repackFmt=%d, got gated=%d multi=%d", expectedFmt, gFmt, mFmt)
				}
				if gNatFmt != repackNone || mNatFmt != repackNone {
					t.Fatalf("non-donated merged must stay native, got gated=%d multi=%d", gNatFmt, mNatFmt)
				}
				assertRelCloseF32(t, "gated", gRep, gNat, 0.02, 0.05)
				for i := range qDims {
					assertRelCloseF32(t, fmt.Sprintf("multi[%d]", i), qkvRep[i], qkvNat[i], 0.02, 0.05)
				}
			})
		}
	}

	// 3. Cross-Graph SharedConstant Reuse + QuantizedGather / Tied-Embedding Safety
	t.Run("SharedConstantCrossGraphAndGatherSafety", func(t *testing.T) {
		const (
			N = 64
			K = 512
		)
		qt := compute.GGMLQ4_K
		wBytes := makeDeterministicGGMLWeights(qt, N, K)
		bpr := len(wBytes) / N
		wShape := shapes.Make(dtypes.Uint8, N, bpr)

		// Graph 1: Prefill (M=32) with donated SharedConstant -> repacks sc.buf in-place!
		wb, err := bk.BufferFromFlatData(0, wBytes, wShape)
		if err != nil {
			t.Fatal(err)
		}
		b1 := bk.Builder("g1_prefill")
		f1 := b1.Main()
		px1, _ := f1.Parameter("x", shapes.Make(dtypes.Float32, 32, K), nil)
		cw, err := f1.ConstantFromBuffer(wb, true)
		if err != nil {
			t.Fatal(err)
		}
		cfg := compute.FusedQuantizedDenseConfig{
			WeightLayout:       compute.DenseLayoutOutputsInput,
			WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: qt},
			QuantizedMatmul:    true,
		}
		y1, err := f1.FusedQuantizedDense(px1, cw, nil, cfg)
		if err != nil {
			t.Fatal(err)
		}
		if err := f1.Return([]compute.Value{y1}, nil); err != nil {
			t.Fatal(err)
		}
		e1I, err := b1.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer e1I.Finalize()
		e1 := e1I.(*Executable)
		if cb := e1.mainFn.constBufs[cw.(*irNode).id]; cb == nil || cb.storage.repackFmt != repackQ4K {
			t.Fatalf("Graph 1 expected repacked Q4_K constant, got %v", cb)
		}

		// Graph 2: Decode (M=1) reusing the SAME SharedConstant cw -> already repacked!
		b2 := bk.Builder("g2_decode")
		f2 := b2.Main()
		px2, _ := f2.Parameter("x", shapes.Make(dtypes.Float32, 1, K), nil)
		y2, err := f2.FusedQuantizedDense(px2, cw, nil, cfg)
		if err != nil {
			t.Fatal(err)
		}
		if err := f2.Return([]compute.Value{y2}, nil); err != nil {
			t.Fatal(err)
		}
		e2, err := b2.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer e2.Finalize()

		// Graph 3: QuantizedGather on the SAME (now repacked!) SharedConstant cw -> defensive unpack!
		b3 := bk.Builder("g3_gather_after_repack")
		f3 := b3.Main()
		pIdx, _ := f3.Parameter("idx", shapes.Make(dtypes.Int32, 4, 1), nil)
		gOut, err := f3.QuantizedGather(cw, pIdx, &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: qt})
		if err != nil {
			t.Fatal(err)
		}
		if err := f3.Return([]compute.Value{gOut}, nil); err != nil {
			t.Fatal(err)
		}
		e3, err := b3.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer e3.Finalize()

		// Reference QuantizedGather on fresh native weights.
		bRef := bk.Builder("g3_gather_ref")
		fRef := bRef.Main()
		pIdxRef, _ := fRef.Parameter("idx", shapes.Make(dtypes.Int32, 4, 1), nil)
		wbNative, _ := bk.BufferFromFlatData(0, wBytes, wShape)
		defer wbNative.Finalize()
		cwNative, _ := fRef.ConstantFromBuffer(wbNative, false)
		gOutRef, err := fRef.QuantizedGather(cwNative, pIdxRef, &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: qt})
		if err != nil {
			t.Fatal(err)
		}
		if err := fRef.Return([]compute.Value{gOutRef}, nil); err != nil {
			t.Fatal(err)
		}
		eRef, err := bRef.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer eRef.Finalize()

		idxBuf, _ := bk.BufferFromFlatData(0, []int32{0, 7, 15, 63}, shapes.Make(dtypes.Int32, 4, 1))
		defer idxBuf.Finalize()
		gotG, err := e3.Execute([]compute.Buffer{idxBuf}, nil, 0)
		if err != nil {
			t.Fatalf("QuantizedGather on repacked shared constant failed: %+v", err)
		}
		refG, err := eRef.Execute([]compute.Buffer{idxBuf}, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		assertRelCloseF32(t, "gather_after_repack", repackReadFloat32s(t, bk, gotG[0]), repackReadFloat32s(t, bk, refG[0]), 0, 0)
		_ = gotG[0].Finalize()
		_ = refG[0].Finalize()

		// Graph 4: Single graph with tied embeddings (both QuantizedGather and FusedQuantizedDense
		// on a fresh donated constant) -> skips in-place repack cleanly!
		wbTied, _ := bk.BufferFromFlatData(0, wBytes, wShape)
		b4 := bk.Builder("g4_tied")
		f4 := b4.Main()
		pIdx4, _ := f4.Parameter("idx", shapes.Make(dtypes.Int32, 2, 1), nil)
		cwTied, _ := f4.ConstantFromBuffer(wbTied, true)
		emb, err := f4.QuantizedGather(cwTied, pIdx4, &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: qt})
		if err != nil {
			t.Fatal(err)
		}
		logits, err := f4.FusedQuantizedDense(emb, cwTied, nil, cfg)
		if err != nil {
			t.Fatal(err)
		}
		if err := f4.Return([]compute.Value{logits}, nil); err != nil {
			t.Fatal(err)
		}
		e4I, err := b4.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer e4I.Finalize()
		e4 := e4I.(*Executable)
		if cb := e4.mainFn.constBufs[cwTied.(*irNode).id]; cb == nil || cb.storage.repackFmt != repackNone {
			t.Fatalf("tied embedding constant must remain native (repackNone), got %v", cb.storage.repackFmt)
		}
		idx2, _ := bk.BufferFromFlatData(0, []int32{3, 19}, shapes.Make(dtypes.Int32, 2, 1))
		defer idx2.Finalize()
		o4, err := e4.Execute([]compute.Buffer{idx2}, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		_ = o4[0].Finalize()
	})
}

func makeOnes(n int) []float64 {
	v := make([]float64, n)
	for i := range v {
		v[i] = 1.0
	}
	return v
}

// BenchmarkGGMLRepackedPrefill compares Native vs Repacked GGML Tensor-Core MMQ prefill
// across all 4 formats (Q4_K, Q5_K, Q8_0, Q4_0) and Muse-Glimmer-1.5-30B projection shapes.
func BenchmarkGGMLRepackedPrefill(b *testing.B) {
	bk := newInternalBackendOrSkip(b, "streams=1,nograph")
	defer bk.Finalize()
	if !bk.devCtx.Info().SupportsInt8TensorCore() {
		b.Skip("GPU does not support sm_80+ INT8 Tensor Cores")
	}
	syncGPU := func() {
		if err := bk.devCtx.WithContext(func() error { return bk.api.CtxSynchronize() }); err != nil {
			b.Fatal(err)
		}
	}

	type benchCase struct {
		name    string
		qt      compute.GGMLQuantType
		M, K, N int
	}
	cases := []benchCase{
		{"Q4_K_M1024_gate_up_39936x6656", compute.GGMLQ4_K, 1024, 6656, 39936},
		{"Q4_K_M1024_down_6656x19968", compute.GGMLQ4_K, 1024, 19968, 6656},
		{"Q4_K_M1024_qkvg_8704x6656", compute.GGMLQ4_K, 1024, 6656, 8704},
		{"Q4_K_M1024_o_6656x4096", compute.GGMLQ4_K, 1024, 4096, 6656},
		{"Q4_K_M288_gate_up_39936x6656", compute.GGMLQ4_K, 288, 6656, 39936},
		{"Q4_K_M288_down_6656x19968", compute.GGMLQ4_K, 288, 19968, 6656},
		{"Q5_K_M1024_gate_up_18432x4096", compute.GGMLQ5_K, 1024, 4096, 18432},
		{"Q8_0_M1024_gate_up_18432x4096", compute.GGMLQ8_0, 1024, 4096, 18432},
		{"Q4_0_M1024_gate_up_18432x4096", compute.GGMLQ4_0, 1024, 4096, 18432},
	}

	for _, tc := range cases {
		for _, donate := range []bool{false, true} {
			mode := "native"
			if donate {
				mode = "repacked"
			}
			b.Run(fmt.Sprintf("%s_%s", tc.name, mode), func(b *testing.B) {
				bpr := (tc.K / tc.qt.ValuesPerBlock()) * tc.qt.BytesPerBlock()
				wShape := shapes.Make(dtypes.Uint8, tc.N, bpr)
				wBytes := make([]uint8, tc.N*bpr)
				bw, err := bk.BufferFromFlatData(0, wBytes, wShape)
				if err != nil {
					b.Fatal(err)
				}
				if !donate {
					defer bw.Finalize()
				}

				bld := bk.Builder("bench_" + tc.name + "_" + mode)
				fn := bld.Main()
				px, err := fn.Parameter("x", shapes.Make(dtypes.Float32, tc.M, tc.K), nil)
				if err != nil {
					b.Fatal(err)
				}
				cw, err := fn.ConstantFromBuffer(bw, donate)
				if err != nil {
					b.Fatal(err)
				}
				y, err := fn.FusedQuantizedDense(px, cw, nil, compute.FusedQuantizedDenseConfig{
					WeightLayout:       compute.DenseLayoutOutputsInput,
					WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: tc.qt},
					QuantizedMatmul:    true,
				})
				if err != nil {
					b.Fatal(err)
				}
				if err := fn.Return([]compute.Value{y}, nil); err != nil {
					b.Fatal(err)
				}
				exec, err := bld.Compile()
				if err != nil {
					b.Fatal(err)
				}
				defer exec.Finalize()

				xF32 := make([]float32, tc.M*tc.K)
				for i := range xF32 {
					xF32[i] = float32((i%13)-6) * 0.02
				}
				bx, err := bk.BufferFromFlatData(0, xF32, shapes.Make(dtypes.Float32, tc.M, tc.K))
				if err != nil {
					b.Fatal(err)
				}
				defer bx.Finalize()
				ins := []compute.Buffer{bx}
				for range 3 {
					outs, err := exec.Execute(ins, nil, 0)
					if err != nil {
						b.Fatal(err)
					}
					_ = outs[0].Finalize()
				}
				syncGPU()

				flops := 2.0 * float64(tc.M) * float64(tc.K) * float64(tc.N)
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
				tflops := (flops * float64(b.N)) / (float64(elapsed.Nanoseconds()) * 1e3)
				b.ReportMetric(tflops, "TFLOPS")
			})
		}
	}
}

// BenchmarkGGMLRepackedM1ColdDRAM compares cold-DRAM M=1 decode bandwidth (GB/s) of
// Native vs Repacked weights across Q4_K (all Muse-Glimmer shapes) and Q5_K/Q8_0/Q4_0.
func BenchmarkGGMLRepackedM1ColdDRAM(b *testing.B) {
	bk := newInternalBackendOrSkip(b, "streams=1,graph=true")
	defer bk.Finalize()
	if !bk.devCtx.Info().SupportsInt8TensorCore() {
		b.Skip("GPU does not support sm_80+ INT8 Tensor Cores")
	}
	syncGPU := func() {
		if err := bk.devCtx.WithContext(func() error { return bk.api.CtxSynchronize() }); err != nil {
			b.Fatal(err)
		}
	}

	type coldCase struct {
		name   string
		qt     compute.GGMLQuantType
		K      int
		Ns     []int
		gated  bool
		layers int
	}
	cases := []coldCase{
		{"Q4_K_qkvg_multi_8704x6656", compute.GGMLQ4_K, 6656, []int{4096, 256, 256, 4096}, false, 16},
		{"Q4_K_attn_o_6656x4096", compute.GGMLQ4_K, 4096, []int{6656}, false, 32},
		{"Q4_K_ffn_gated_19968x6656", compute.GGMLQ4_K, 6656, []int{19968, 19968}, true, 4},
		{"Q4_K_ffn_down_6656x19968", compute.GGMLQ4_K, 19968, []int{6656}, false, 8},
		{"Q4_K_lm_head_202048x6656", compute.GGMLQ4_K, 6656, []int{202048}, false, 1},
		{"Q5_K_ffn_down_6656x19968", compute.GGMLQ5_K, 19968, []int{6656}, false, 6},
		{"Q8_0_ffn_down_6656x19968", compute.GGMLQ8_0, 19968, []int{6656}, false, 4},
		{"Q4_0_ffn_down_6656x19968", compute.GGMLQ4_0, 19968, []int{6656}, false, 8},
	}

	for _, tc := range cases {
		for _, donate := range []bool{false, true} {
			mode := "native"
			if donate {
				mode = "repacked"
			}
			b.Run(fmt.Sprintf("%s_%s", tc.name, mode), func(b *testing.B) {
				bpr := (tc.K / tc.qt.ValuesPerBlock()) * tc.qt.BytesPerBlock()
				bld := bk.Builder("cold_" + tc.name + "_" + mode)
				fn := bld.Main()
				pxAll, err := fn.Parameter("x_all", shapes.Make(dtypes.Float32, tc.layers, tc.K), nil)
				if err != nil {
					b.Fatal(err)
				}
				var totalBytes int64
				var scalars []compute.Value
				var keepAliveBufs []compute.Buffer
				defer func() {
					for _, kb := range keepAliveBufs {
						_ = kb.Finalize()
					}
				}()
				for l := range tc.layers {
					pxL, err := fn.Slice(pxAll, []int{l, 0}, []int{l + 1, tc.K}, []int{1, 1})
					if err != nil {
						b.Fatal(err)
					}
					var outs []compute.Value
					for _, N := range tc.Ns {
						wBytes := make([]uint8, N*bpr)
						wb, err := bk.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, N, bpr))
						if err != nil {
							b.Fatal(err)
						}
						if !donate {
							keepAliveBufs = append(keepAliveBufs, wb)
						}
						cw, err := fn.ConstantFromBuffer(wb, donate)
						if err != nil {
							b.Fatal(err)
						}
						y, err := fn.FusedQuantizedDense(pxL, cw, nil, compute.FusedQuantizedDenseConfig{
							WeightLayout:       compute.DenseLayoutOutputsInput,
							WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: tc.qt},
							QuantizedMatmul:    true,
						})
						if err != nil {
							b.Fatal(err)
						}
						outs = append(outs, y)
						totalBytes += int64(N * bpr)
					}
					if tc.gated {
						act, _ := fn.FusedActivation(outs[0], compute.ActivationConfig{Type: compute.ActivationSilu})
						mul, _ := fn.Mul(act, outs[1])
						s0, _ := fn.Slice(mul, []int{0, 0}, []int{1, 1}, []int{1, 1})
						scalars = append(scalars, s0)
					} else {
						for _, y := range outs {
							s0, _ := fn.Slice(y, []int{0, 0}, []int{1, 1}, []int{1, 1})
							scalars = append(scalars, s0)
						}
					}
				}
				sum := scalars[0]
				for i := 1; i < len(scalars); i++ {
					sum, _ = fn.Add(sum, scalars[i])
				}
				if err := fn.Return([]compute.Value{sum}, nil); err != nil {
					b.Fatal(err)
				}
				exec, err := bld.Compile()
				if err != nil {
					b.Fatal(err)
				}
				defer exec.Finalize()

				xF32 := make([]float32, tc.layers*tc.K)
				for i := range xF32 {
					xF32[i] = float32((i%13)-6) * 0.02
				}
				bx, err := bk.BufferFromFlatData(0, xF32, shapes.Make(dtypes.Float32, tc.layers, tc.K))
				if err != nil {
					b.Fatal(err)
				}
				defer bx.Finalize()
				ins := []compute.Buffer{bx}
				for range 3 {
					outs, err := exec.Execute(ins, nil, 0)
					if err != nil {
						b.Fatal(err)
					}
					_ = outs[0].Finalize()
				}
				syncGPU()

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
				gbps := (float64(totalBytes) * float64(b.N)) / float64(elapsed.Nanoseconds())
				usPerLayer := float64(elapsed.Microseconds()) / (float64(b.N) * float64(tc.layers))
				b.ReportMetric(gbps, "GB/s")
				b.ReportMetric(usPerLayer, "us/layer")
			})
		}
	}
}

// TestGGMLRepackedGatedPrefill tests the single-kernel fused gated prefill MMQ kernels
// (quant_mmq_repacked_gated_*_{tiny,small,med,xl}) across all 4 formats, all 3 float dtypes,
// and multiple activations (SiLU, GELU, GELUApprox, ReLU) against the non-repacked path.
func TestGGMLRepackedGatedPrefill(t *testing.T) {
	bk := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer bk.Finalize()
	if !bk.devCtx.Info().SupportsInt8TensorCore() {
		t.Skip("GPU does not support sm_80+ INT8 Tensor Cores")
	}

	type gatedCase struct {
		name    string
		qt      compute.GGMLQuantType
		dt      dtypes.DType
		M, K    int
		halfDim int
		act     compute.ActivationType
	}
	cases := []gatedCase{
		{"Q4_K_F32_M8_tiny_SiLU", compute.GGMLQ4_K, dtypes.Float32, 8, 512, 64, compute.ActivationSilu},
		{"Q4_K_BF16_M48_small_GELU", compute.GGMLQ4_K, dtypes.BFloat16, 48, 512, 64, compute.ActivationGelu},
		{"Q4_K_F16_M128_med_GELUApprox", compute.GGMLQ4_K, dtypes.Float16, 128, 512, 11520, compute.ActivationGeluApproximate},
		{"Q4_K_F32_M256_xl_SiLU", compute.GGMLQ4_K, dtypes.Float32, 256, 512, 6144, compute.ActivationSilu},
		{"Q5_K_F32_M256_xl_ReLU", compute.GGMLQ5_K, dtypes.Float32, 256, 512, 6144, compute.ActivationRelu},
		{"Q8_0_BF16_M256_xl_SiLU", compute.GGMLQ8_0, dtypes.BFloat16, 256, 512, 6144, compute.ActivationSilu},
		{"Q4_0_F16_M256_xl_GELU", compute.GGMLQ4_0, dtypes.Float16, 256, 512, 6144, compute.ActivationGelu},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			wGate := makeDeterministicGGMLWeights(tc.qt, tc.halfDim, tc.K)
			wUp := makeDeterministicGGMLWeights(tc.qt, tc.halfDim, tc.K)
			for i := range wUp {
				wUp[i] ^= 0x15
			}
			bpr := len(wGate) / tc.halfDim
			wShape := shapes.Make(dtypes.Uint8, tc.halfDim, bpr)

			xVals := make([]float64, tc.M*tc.K)
			for i := range xVals {
				xVals[i] = float64((i%19)-9) * 0.01
			}

			run := func(donate bool) []float32 {
				bld := bk.Builder(fmt.Sprintf("gated_%s_%v", tc.name, donate))
				fn := bld.Main()
				px, _ := fn.Parameter("x", shapes.Make(tc.dt, tc.M, tc.K), nil)
				bg, _ := bk.BufferFromFlatData(0, wGate, wShape)
				bu, _ := bk.BufferFromFlatData(0, wUp, wShape)
				if !donate {
					defer bg.Finalize()
					defer bu.Finalize()
				}
				wg, _ := fn.ConstantFromBuffer(bg, donate)
				wu, _ := fn.ConstantFromBuffer(bu, donate)
				cfg := compute.FusedQuantizedDenseConfig{
					WeightLayout:       compute.DenseLayoutOutputsInput,
					WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: tc.qt},
					QuantizedMatmul:    true,
				}
				gOut, _ := fn.FusedQuantizedDense(px, wg, nil, cfg)
				uOut, _ := fn.FusedQuantizedDense(px, wu, nil, cfg)
				gAct, _ := fn.FusedActivation(gOut, compute.ActivationConfig{Type: tc.act})
				glu, _ := fn.Mul(gAct, uOut)
				if err := fn.Return([]compute.Value{glu}, nil); err != nil {
					t.Fatal(err)
				}
				exec, err := bld.Compile()
				if err != nil {
					t.Fatal(err)
				}
				defer exec.Finalize()

				bx := mmqBufFromFloat64s(t, bk, tc.dt, xVals, tc.M, tc.K)
				defer bx.Finalize()
				outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
				if err != nil {
					t.Fatal(err)
				}
				res := repackReadFloat32s(t, bk, outs[0])
				_ = outs[0].Finalize()
				return res
			}

			got := run(true)
			want := run(false)
			relTol, absTol := 0.02, 0.05
			if tc.dt != dtypes.Float32 {
				relTol, absTol = 0.04, 0.1
			}
			assertRelCloseF32(t, tc.name, got, want, relTol, absTol)
		})
	}
}

// BenchmarkGGMLRepackedGatedPrefill benchmarks end-to-end FusedGatedDense prefill
// (Native MMQ + mergedBuf + fused_glu_act vs. Single-Kernel Fused Repacked Gated MMQ).
func BenchmarkGGMLRepackedGatedPrefill(b *testing.B) {
	bk := newInternalBackendOrSkip(b, "streams=1,nograph")
	defer bk.Finalize()
	if !bk.devCtx.Info().SupportsInt8TensorCore() {
		b.Skip("GPU does not support sm_80+ INT8 Tensor Cores")
	}
	syncGPU := func() {
		if err := bk.devCtx.WithContext(func() error { return bk.api.CtxSynchronize() }); err != nil {
			b.Fatal(err)
		}
	}

	type benchCase struct {
		name    string
		qt      compute.GGMLQuantType
		M, K    int
		halfDim int
	}
	cases := []benchCase{
		{"Q4_K_M1024_19968x6656", compute.GGMLQ4_K, 1024, 6656, 19968},
		{"Q4_K_M288_19968x6656", compute.GGMLQ4_K, 288, 6656, 19968},
		{"Q5_K_M1024_9216x4096", compute.GGMLQ5_K, 1024, 4096, 9216},
		{"Q8_0_M1024_9216x4096", compute.GGMLQ8_0, 1024, 4096, 9216},
		{"Q4_0_M1024_9216x4096", compute.GGMLQ4_0, 1024, 4096, 9216},
	}

	for _, tc := range cases {
		for _, donate := range []bool{false, true} {
			mode := "native_2kernel"
			if donate {
				mode = "repacked_fused"
			}
			b.Run(fmt.Sprintf("%s_%s", tc.name, mode), func(b *testing.B) {
				bpr := (tc.K / tc.qt.ValuesPerBlock()) * tc.qt.BytesPerBlock()
				wShape := shapes.Make(dtypes.Uint8, tc.halfDim, bpr)
				wBytes := make([]uint8, tc.halfDim*bpr)
				bg, _ := bk.BufferFromFlatData(0, wBytes, wShape)
				bu, _ := bk.BufferFromFlatData(0, wBytes, wShape)
				if !donate {
					defer bg.Finalize()
					defer bu.Finalize()
				}

				bld := bk.Builder("bench_gated_" + tc.name + "_" + mode)
				fn := bld.Main()
				px, _ := fn.Parameter("x", shapes.Make(dtypes.Float32, tc.M, tc.K), nil)
				wg, _ := fn.ConstantFromBuffer(bg, donate)
				wu, _ := fn.ConstantFromBuffer(bu, donate)
				cfg := compute.FusedQuantizedDenseConfig{
					WeightLayout:       compute.DenseLayoutOutputsInput,
					WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: tc.qt},
					QuantizedMatmul:    true,
				}
				gOut, _ := fn.FusedQuantizedDense(px, wg, nil, cfg)
				uOut, _ := fn.FusedQuantizedDense(px, wu, nil, cfg)
				gAct, _ := fn.FusedActivation(gOut, compute.ActivationConfig{Type: compute.ActivationSilu})
				glu, _ := fn.Mul(gAct, uOut)
				if err := fn.Return([]compute.Value{glu}, nil); err != nil {
					b.Fatal(err)
				}
				exec, err := bld.Compile()
				if err != nil {
					b.Fatal(err)
				}
				defer exec.Finalize()

				xF32 := make([]float32, tc.M*tc.K)
				for i := range xF32 {
					xF32[i] = float32((i%13)-6) * 0.02
				}
				bx, _ := bk.BufferFromFlatData(0, xF32, shapes.Make(dtypes.Float32, tc.M, tc.K))
				defer bx.Finalize()
				ins := []compute.Buffer{bx}
				for range 3 {
					outs, err := exec.Execute(ins, nil, 0)
					if err != nil {
						b.Fatal(err)
					}
					_ = outs[0].Finalize()
				}
				syncGPU()

				flops := 2.0 * float64(tc.M) * float64(tc.K) * float64(2*tc.halfDim)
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
				tflops := (flops * float64(b.N)) / (float64(elapsed.Nanoseconds()) * 1e3)
				b.ReportMetric(tflops, "TFLOPS")
			})
		}
	}
}

// TestGGMLRepackedM1WarpVariants exercises the 4-, 8-, and 16-warp repacked M=1 MMVQ
// kernels (standalone, lockstep gated, and multi-output) across all 4 formats (Q4_K, Q5_K,
// Q8_0, Q4_0), all 3 float dtypes (F32, F16, BF16), and non-power-of-2 superblock counts
// (K=1024/2048/4608) against the non-repacked native path.
func TestGGMLRepackedM1WarpVariants(t *testing.T) {
	bk := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer bk.Finalize()
	if !bk.devCtx.Info().SupportsInt8TensorCore() {
		t.Skip("GPU does not support sm_80+ INT8 Tensor Cores")
	}

	type testCase struct {
		name string
		qt   compute.GGMLQuantType
		dt   dtypes.DType
		K    int
	}
	cases := []testCase{
		{"Q4_K_F32_K1024_w4_gated_w8", compute.GGMLQ4_K, dtypes.Float32, 1024},
		{"Q4_K_F32_K2048_w8_gated_w16", compute.GGMLQ4_K, dtypes.Float32, 2048},
		{"Q4_K_BF16_K4608_w16", compute.GGMLQ4_K, dtypes.BFloat16, 4608},
		{"Q4_K_F16_K4608_w16", compute.GGMLQ4_K, dtypes.Float16, 4608},
		{"Q5_K_F32_K4608_w16", compute.GGMLQ5_K, dtypes.Float32, 4608},
		{"Q8_0_BF16_K4608_w16", compute.GGMLQ8_0, dtypes.BFloat16, 4608},
		{"Q4_0_F16_K4608_w16", compute.GGMLQ4_0, dtypes.Float16, 4608},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			const (
				N       = 64
				halfDim = 48
			)
			multiDims := []int{32, 16, 32}

			wStd := makeDeterministicGGMLWeights(tc.qt, N, tc.K)
			wGate := makeDeterministicGGMLWeights(tc.qt, halfDim, tc.K)
			wUp := makeDeterministicGGMLWeights(tc.qt, halfDim, tc.K)
			for i := range wUp {
				wUp[i] ^= 0x3C
			}
			wMulti := make([][]uint8, len(multiDims))
			for i, d := range multiDims {
				w := makeDeterministicGGMLWeights(tc.qt, d, tc.K)
				for j := range w {
					w[j] ^= uint8((i + 1) * 13)
				}
				wMulti[i] = w
			}
			bpr := len(wStd) / N

			xVals := make([]float64, tc.K)
			for i := range xVals {
				xVals[i] = float64((i%19)-9) * 0.015
			}
			biasVals := make([]float64, N)
			for i := range biasVals {
				biasVals[i] = float64((i%7)-3) * 0.05
			}

			run := func(donate bool) (stdOut, gatedOut, m0Out, m1Out, m2Out []float32) {
				bld := bk.Builder("m1_warp_" + tc.name)
				fn := bld.Main()
				px, err := fn.Parameter("x", shapes.Make(tc.dt, 1, tc.K), nil)
				if err != nil {
					t.Fatal(err)
				}
				cfg := compute.FusedQuantizedDenseConfig{
					WeightLayout:       compute.DenseLayoutOutputsInput,
					WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: tc.qt},
					QuantizedMatmul:    true,
				}
				makeConst := func(data []uint8, rows int) compute.Value {
					buf, err := bk.BufferFromFlatData(0, data, shapes.Make(dtypes.Uint8, rows, bpr))
					if err != nil {
						t.Fatal(err)
					}
					if !donate {
						t.Cleanup(func() { _ = buf.Finalize() })
					}
					cv, err := fn.ConstantFromBuffer(buf, donate)
					if err != nil {
						t.Fatal(err)
					}
					return cv
				}
				cwStd := makeConst(wStd, N)
				cBias, err := fn.Constant(floatSliceForDType(tc.dt, biasVals), N)
				if err != nil {
					t.Fatal(err)
				}
				stdCfg := cfg
				stdCfg.Activation = compute.ActivationConfig{Type: compute.ActivationSilu}
				yStd, err := fn.FusedQuantizedDense(px, cwStd, cBias, stdCfg)
				if err != nil {
					t.Fatal(err)
				}

				cwG := makeConst(wGate, halfDim)
				cwU := makeConst(wUp, halfDim)
				gOut, err := fn.FusedQuantizedDense(px, cwG, nil, cfg)
				if err != nil {
					t.Fatal(err)
				}
				uOut, err := fn.FusedQuantizedDense(px, cwU, nil, cfg)
				if err != nil {
					t.Fatal(err)
				}
				gAct, err := fn.FusedActivation(gOut, compute.ActivationConfig{Type: compute.ActivationSilu})
				if err != nil {
					t.Fatal(err)
				}
				yGated, err := fn.Mul(gAct, uOut)
				if err != nil {
					t.Fatal(err)
				}

				px2, err := fn.Parameter("x2", shapes.Make(tc.dt, 1, tc.K), nil)
				if err != nil {
					t.Fatal(err)
				}
				mVals := make([]compute.Value, len(multiDims))
				for i, d := range multiDims {
					cwm := makeConst(wMulti[i], d)
					mVals[i], err = fn.FusedQuantizedDense(px2, cwm, nil, cfg)
					if err != nil {
						t.Fatal(err)
					}
				}
				if err := fn.Return([]compute.Value{yStd, yGated, mVals[0], mVals[1], mVals[2]}, nil); err != nil {
					t.Fatal(err)
				}
				exec, err := bld.Compile()
				if err != nil {
					t.Fatal(err)
				}
				defer exec.Finalize()

				bx := mmqBufFromFloat64s(t, bk, tc.dt, xVals, 1, tc.K)
				defer bx.Finalize()
				ins := []compute.Buffer{bx, bx}
				var last [5][]float32
				for range 2 {
					outs, err := exec.Execute(ins, nil, 0)
					if err != nil {
						t.Fatal(err)
					}
					for i := range 5 {
						last[i] = repackReadFloat32s(t, bk, outs[i])
						_ = outs[i].Finalize()
					}
				}
				return last[0], last[1], last[2], last[3], last[4]
			}

			rStd, rGated, rM0, rM1, rM2 := run(true)
			nStd, nGated, nM0, nM1, nM2 := run(false)
			relTol, absTol := 0.025, 0.05
			if tc.dt != dtypes.Float32 {
				relTol, absTol = 0.04, 0.1
			}
			assertRelCloseF32(t, "standalone", rStd, nStd, relTol, absTol)
			assertRelCloseF32(t, "gated", rGated, nGated, relTol, absTol)
			assertRelCloseF32(t, "multi_0", rM0, nM0, relTol, absTol)
			assertRelCloseF32(t, "multi_1", rM1, nM1, relTol, absTol)
			assertRelCloseF32(t, "multi_2", rM2, nM2, relTol, absTol)
		})
	}
}

func BenchmarkGGMLRepackedM16ColdDRAM(b *testing.B) {
	bk := newInternalBackendOrSkip(b, "streams=1,graph=true")
	defer bk.Finalize()
	if !bk.devCtx.Info().SupportsInt8TensorCore() {
		b.Skip("GPU does not support sm_80+ INT8 Tensor Cores")
	}
	syncGPU := func() {
		if err := bk.devCtx.WithContext(func() error { return bk.api.CtxSynchronize() }); err != nil {
			b.Fatal(err)
		}
	}

	type coldCase struct {
		name   string
		qt     compute.GGMLQuantType
		M      int
		K      int
		Ns     []int
		gated  bool
		layers int
	}
	cases := []coldCase{
		{"Q4_K_M16_qkvg_8704x6656", compute.GGMLQ4_K, 16, 6656, []int{4096, 256, 256, 4096}, false, 8},
		{"Q4_K_M16_attn_o_6656x4096", compute.GGMLQ4_K, 16, 4096, []int{6656}, false, 16},
		{"Q4_K_M16_ffn_gated_19968x6656", compute.GGMLQ4_K, 16, 6656, []int{19968, 19968}, true, 2},
		{"Q4_K_M16_ffn_down_6656x19968", compute.GGMLQ4_K, 16, 19968, []int{6656}, false, 4},
		{"Q6_K_M16_lm_head_202048x6656", compute.GGMLQ6_K, 16, 6656, []int{202048}, false, 1},
		{"Q6_K_M15_lm_head_202048x6656", compute.GGMLQ6_K, 15, 6656, []int{202048}, false, 1},
		{"Q4_K_M16_lm_head_202048x6656", compute.GGMLQ4_K, 16, 6656, []int{202048}, false, 1},
		{"Q5_K_M16_ffn_down_6656x19968", compute.GGMLQ5_K, 16, 19968, []int{6656}, false, 4},
		{"Q8_0_M16_ffn_down_6656x19968", compute.GGMLQ8_0, 16, 19968, []int{6656}, false, 2},
		{"Q4_0_M16_ffn_down_6656x19968", compute.GGMLQ4_0, 16, 19968, []int{6656}, false, 4},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			bpr := (tc.K / tc.qt.ValuesPerBlock()) * tc.qt.BytesPerBlock()
			bld := bk.Builder("cold_m16_" + tc.name)
			fn := bld.Main()
			pxAll, err := fn.Parameter("x_all", shapes.Make(dtypes.Float32, tc.layers, tc.M, tc.K), nil)
			if err != nil {
				b.Fatal(err)
			}
			var totalBytes int64
			var scalars []compute.Value
			for l := range tc.layers {
				pxL, err := fn.Slice(pxAll, []int{l, 0, 0}, []int{l + 1, tc.M, tc.K}, []int{1, 1, 1})
				if err != nil {
					b.Fatal(err)
				}
				pxL, err = fn.Reshape(pxL, tc.M, tc.K)
				if err != nil {
					b.Fatal(err)
				}
				var outs []compute.Value
				for _, N := range tc.Ns {
					wBytes := make([]uint8, N*bpr)
					wb, err := bk.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, N, bpr))
					if err != nil {
						b.Fatal(err)
					}
					cw, err := fn.ConstantFromBuffer(wb, true)
					if err != nil {
						b.Fatal(err)
					}
					y, err := fn.FusedQuantizedDense(pxL, cw, nil, compute.FusedQuantizedDenseConfig{
						WeightLayout:       compute.DenseLayoutOutputsInput,
						WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: tc.qt},
						QuantizedMatmul:    true,
					})
					if err != nil {
						b.Fatal(err)
					}
					outs = append(outs, y)
					totalBytes += int64(N * bpr)
				}
				if tc.gated {
					act, _ := fn.FusedActivation(outs[0], compute.ActivationConfig{Type: compute.ActivationSilu})
					mul, _ := fn.Mul(act, outs[1])
					s0, _ := fn.Slice(mul, []int{0, 0}, []int{1, 1}, []int{1, 1})
					scalars = append(scalars, s0)
				} else {
					for _, y := range outs {
						s0, _ := fn.Slice(y, []int{0, 0}, []int{1, 1}, []int{1, 1})
						scalars = append(scalars, s0)
					}
				}
			}
			sum := scalars[0]
			for i := 1; i < len(scalars); i++ {
				sum, _ = fn.Add(sum, scalars[i])
			}
			if err := fn.Return([]compute.Value{sum}, nil); err != nil {
				b.Fatal(err)
			}
			exec, err := bld.Compile()
			if err != nil {
				b.Fatal(err)
			}
			defer exec.Finalize()

			xF32 := make([]float32, tc.layers*tc.M*tc.K)
			for i := range xF32 {
				xF32[i] = float32((i%13)-6) * 0.02
			}
			bx, err := bk.BufferFromFlatData(0, xF32, shapes.Make(dtypes.Float32, tc.layers, tc.M, tc.K))
			if err != nil {
				b.Fatal(err)
			}
			defer bx.Finalize()
			ins := []compute.Buffer{bx}
			for range 3 {
				outs, err := exec.Execute(ins, nil, 0)
				if err != nil {
					b.Fatal(err)
				}
				_ = outs[0].Finalize()
			}
			syncGPU()

			b.ResetTimer()
			for range b.N {
				outs, err := exec.Execute(ins, nil, 0)
				if err != nil {
					b.Fatal(err)
				}
				_ = outs[0].Finalize()
			}
			syncGPU()
			b.StopTimer()

			sec := b.Elapsed().Seconds() / float64(b.N)
			usPerLayer := sec * 1e6 / float64(tc.layers)
			gbps := (float64(totalBytes) / 1e9) / sec
			b.ReportMetric(usPerLayer, "µs/layer")
			b.ReportMetric(gbps, "GB/s")
		})
	}
}

func TestGGMLRepackedM16SplitK(t *testing.T) {
	bk := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer bk.Finalize()
	if !bk.devCtx.Info().SupportsInt8TensorCore() {
		t.Skip("GPU does not support sm_80+ INT8 Tensor Cores")
	}

	// Verify chooseMMQSplitK selects high-occupancy 1-wave Split-K for tiny M<=16 tiles
	// on typical LLM shapes (170 SMs: qkvg->5, attn_o/ffn_down->6, lm_head->1).
	if sk := chooseMMQSplitK(16, 8704, 136, 26, 2, 170, true); sk != 5 {
		t.Fatalf("qkvg splitK: got %d, want 5", sk)
	}
	if sk := chooseMMQSplitK(16, 6656, 104, 78, 2, 170, true); sk != 6 {
		t.Fatalf("ffn_down splitK: got %d, want 6", sk)
	}
	if sk := chooseMMQSplitK(16, 202048, 3157, 26, 2, 170, true); sk != 1 {
		t.Fatalf("lm_head splitK: got %d, want 1", sk)
	}

	// End-to-end numerical parity (repacked Split-K vs native dequant+GEMM) for M=16
	// across Q4_K, Q5_K, Q8_0, Q4_0 and Float32/BFloat16 with CUDA Graph replay.
	cases := []struct {
		name string
		qt   compute.GGMLQuantType
		dt   dtypes.DType
		M, K, N int
	}{
		{"Q4K_F32_M16_K3072_N512", compute.GGMLQ4_K, dtypes.Float32, 16, 3072, 512},
		{"Q4K_BF16_M15_K3072_N512", compute.GGMLQ4_K, dtypes.BFloat16, 15, 3072, 512},
		{"Q5K_F32_M16_K3072_N512", compute.GGMLQ5_K, dtypes.Float32, 16, 3072, 512},
		{"Q80_F32_M16_K3072_N512", compute.GGMLQ8_0, dtypes.Float32, 16, 3072, 512},
		{"Q40_F16_M16_K3072_N512", compute.GGMLQ4_0, dtypes.Float16, 16, 3072, 512},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			wBytes := makeDeterministicGGMLWeights(tc.qt, tc.N, tc.K)
			xVals := make([]float64, tc.M*tc.K)
			for i := range xVals {
				xVals[i] = float64((i*7+3)%19-9) * 0.03
			}
			bpr := (tc.K / tc.qt.ValuesPerBlock()) * tc.qt.BytesPerBlock()

			run := func(donate bool) []float32 {
				bld := bk.Builder("m16sk_" + tc.name)
				fn := bld.Main()
				px, err := fn.Parameter("x", shapes.Make(tc.dt, tc.M, tc.K), nil)
				if err != nil {
					t.Fatal(err)
				}
				wb, err := bk.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, tc.N, bpr))
				if err != nil {
					t.Fatal(err)
				}
				if !donate {
					defer wb.Finalize()
				}
				cw, err := fn.ConstantFromBuffer(wb, donate)
				if err != nil {
					t.Fatal(err)
				}
				y, err := fn.FusedQuantizedDense(px, cw, nil, compute.FusedQuantizedDenseConfig{
					WeightLayout:       compute.DenseLayoutOutputsInput,
					WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: tc.qt},
					QuantizedMatmul:    donate,
				})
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

				bx := mmqBufFromFloat64s(t, bk, tc.dt, xVals, tc.M, tc.K)
				defer bx.Finalize()
				var out []float32
				for range 2 {
					outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
					if err != nil {
						t.Fatal(err)
					}
					out = repackReadFloat32s(t, bk, outs[0])
					_ = outs[0].Finalize()
				}
				return out
			}

			got := run(true)
			want := run(false)
			relTol, absTol := 0.03, 0.08
			if tc.dt != dtypes.Float32 {
				relTol, absTol = 0.05, 0.15
			}
			assertRelCloseF32(t, tc.name, got, want, relTol, absTol)
		})
	}
}

func TestGGMLRepackedMultiSplitK(t *testing.T) {
	bk := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer bk.Finalize()
	if !bk.devCtx.Info().SupportsInt8TensorCore() {
		t.Skip("GPU does not support sm_80+ INT8 Tensor Cores")
	}

	cases := []struct {
		name    string
		qt      compute.GGMLQuantType
		dt      dtypes.DType
		M, K    int
		dims    []int
		hasBias []bool
	}{
		{"Q4K_F32_M16_4out_nobias_vec4", compute.GGMLQ4_K, dtypes.Float32, 16, 3072, []int{256, 128, 128, 256}, nil},
		{"Q4K_F32_M16_4out_partialbias_vec4", compute.GGMLQ4_K, dtypes.Float32, 16, 3072, []int{256, 128, 128, 256}, []bool{true, false, true, true}},
		{"Q4K_BF16_M15_3out_bias_vec4", compute.GGMLQ4_K, dtypes.BFloat16, 15, 3072, []int{256, 128, 128}, []bool{true, true, true}},
		{"Q4K_F16_M16_3out_odd_scalar", compute.GGMLQ4_K, dtypes.Float16, 16, 3072, []int{129, 63, 130}, []bool{true, false, true}},
		{"Q5K_F32_M32_small_3out_bias", compute.GGMLQ5_K, dtypes.Float32, 32, 3072, []int{192, 64, 192}, []bool{true, true, false}},
		{"Q80_F32_M16_3out_nobias", compute.GGMLQ8_0, dtypes.Float32, 16, 3072, []int{256, 128, 256}, nil},
		{"Q40_BF16_M16_3out_bias", compute.GGMLQ4_0, dtypes.BFloat16, 16, 3072, []int{256, 128, 256}, []bool{true, true, true}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			bpr := (tc.K / tc.qt.ValuesPerBlock()) * tc.qt.BytesPerBlock()
			wList := make([][]uint8, len(tc.dims))
			biasList := make([][]float64, len(tc.dims))
			for i, d := range tc.dims {
				wb := makeDeterministicGGMLWeights(tc.qt, d, tc.K)
				// Perturb each member slightly so outputs differ.
				for j := range wb {
					wb[j] ^= byte((i + 1) * 17)
				}
				wList[i] = wb
				if tc.hasBias != nil && tc.hasBias[i] {
					bv := make([]float64, d)
					for j := range bv {
						bv[j] = float64(((j*5+i*11)%23)-11) * 0.05
					}
					biasList[i] = bv
				}
			}
			xVals := make([]float64, tc.M*tc.K)
			for i := range xVals {
				xVals[i] = float64((i*7+3)%19-9) * 0.03
			}

			run := func(donate bool) [][]float32 {
				bld := bk.Builder("multisk_" + tc.name)
				fn := bld.Main()
				px, err := fn.Parameter("x", shapes.Make(tc.dt, tc.M, tc.K), nil)
				if err != nil {
					t.Fatal(err)
				}
				outs := make([]compute.Value, len(tc.dims))
				for i, d := range tc.dims {
					wb, err := bk.BufferFromFlatData(0, wList[i], shapes.Make(dtypes.Uint8, d, bpr))
					if err != nil {
						t.Fatal(err)
					}
					if !donate {
						defer wb.Finalize()
					}
					cw, err := fn.ConstantFromBuffer(wb, donate)
					if err != nil {
						t.Fatal(err)
					}
					var cb compute.Value
					if biasList[i] != nil {
						bb := mmqBufFromFloat64s(t, bk, tc.dt, biasList[i], d)
						defer bb.Finalize()
						cb, err = fn.ConstantFromBuffer(bb, false)
						if err != nil {
							t.Fatal(err)
						}
					}
					y, err := fn.FusedQuantizedDense(px, cw, cb, compute.FusedQuantizedDenseConfig{
						WeightLayout:       compute.DenseLayoutOutputsInput,
						WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: tc.qt},
						QuantizedMatmul:    donate,
					})
					if err != nil {
						t.Fatal(err)
					}
					outs[i] = y
				}
				if err := fn.Return(outs, nil); err != nil {
					t.Fatal(err)
				}
				exec, err := bld.Compile()
				if err != nil {
					t.Fatal(err)
				}
				defer exec.Finalize()

				bx := mmqBufFromFloat64s(t, bk, tc.dt, xVals, tc.M, tc.K)
				defer bx.Finalize()
				res := make([][]float32, len(tc.dims))
				for range 2 {
					obufs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
					if err != nil {
						t.Fatal(err)
					}
					for i, ob := range obufs {
						res[i] = repackReadFloat32s(t, bk, ob)
						_ = ob.Finalize()
					}
				}
				return res
			}

			got := run(true)
			want := run(false)
			relTol, absTol := 0.03, 0.08
			if tc.dt != dtypes.Float32 {
				relTol, absTol = 0.05, 0.15
			}
			for i := range tc.dims {
				assertRelCloseF32(t, fmt.Sprintf("%s_out%d", tc.name, i), got[i], want[i], relTol, absTol)
			}
		})
	}
}

// TestGGMLRepackedMultiRowMMVQ validates the M=2..8 multi-row repacked DP4A MMVQ kernels
// across standalone (with/without bias+activation), single-kernel gated MLP, and single-kernel
// multi-output (including partial bias & odd member dims), covering M=2,3,4,5,6,7,8, all 4
// repacked GGML formats (Q4_K, Q5_K, Q8_0, Q4_0), and Float32/Float16/BFloat16 with CUDA Graphs.
func TestGGMLRepackedMultiRowMMVQ(t *testing.T) {
	bk := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer bk.Finalize()
	if !bk.devCtx.Info().SupportsInt8TensorCore() {
		t.Skip("GPU does not support sm_80+ INT8 Tensor Cores")
	}

	type mrCase struct {
		name    string
		mode    string // "standalone", "gated", "multi"
		qt      compute.GGMLQuantType
		dt      dtypes.DType
		M, K    int
		dims    []int
		hasBias []bool
		act     compute.ActivationType
	}
	cases := []mrCase{
		{"Standalone_Q4K_F32_M2_bias_silu", "standalone", compute.GGMLQ4_K, dtypes.Float32, 2, 1024, []int{256}, []bool{true}, compute.ActivationSilu},
		{"Standalone_Q4K_BF16_M3_nobias", "standalone", compute.GGMLQ4_K, dtypes.BFloat16, 3, 1024, []int{256}, nil, compute.ActivationNone},
		{"Standalone_Q4K_F16_M4_bias_gelu", "standalone", compute.GGMLQ4_K, dtypes.Float16, 4, 1024, []int{256}, []bool{true}, compute.ActivationGelu},
		{"Standalone_Q4K_F32_M5_nobias", "standalone", compute.GGMLQ4_K, dtypes.Float32, 5, 2560, []int{512}, nil, compute.ActivationNone},
		{"Standalone_Q4K_BF16_M6_bias", "standalone", compute.GGMLQ4_K, dtypes.BFloat16, 6, 1024, []int{256}, []bool{true}, compute.ActivationNone},
		{"Standalone_Q4K_F16_M7_nobias", "standalone", compute.GGMLQ4_K, dtypes.Float16, 7, 1024, []int{256}, nil, compute.ActivationNone},
		{"Standalone_Q4K_F32_M8_bias_relu", "standalone", compute.GGMLQ4_K, dtypes.Float32, 8, 2560, []int{512}, []bool{true}, compute.ActivationRelu},
		{"Standalone_Q5K_F32_M5_bias", "standalone", compute.GGMLQ5_K, dtypes.Float32, 5, 2560, []int{256}, []bool{true}, compute.ActivationNone},
		{"Standalone_Q5K_BF16_M8_nobias", "standalone", compute.GGMLQ5_K, dtypes.BFloat16, 8, 1024, []int{256}, nil, compute.ActivationNone},
		{"Standalone_Q80_F16_M5_bias", "standalone", compute.GGMLQ8_0, dtypes.Float16, 5, 2560, []int{256}, []bool{true}, compute.ActivationNone},
		{"Standalone_Q80_F32_M8_nobias", "standalone", compute.GGMLQ8_0, dtypes.Float32, 8, 1024, []int{256}, nil, compute.ActivationNone},
		{"Standalone_Q40_BF16_M5_nobias", "standalone", compute.GGMLQ4_0, dtypes.BFloat16, 5, 2560, []int{256}, nil, compute.ActivationNone},
		{"Standalone_Q40_F32_M8_bias", "standalone", compute.GGMLQ4_0, dtypes.Float32, 8, 1024, []int{256}, []bool{true}, compute.ActivationNone},
		{"Gated_Q4K_F32_M5_SiLU", "gated", compute.GGMLQ4_K, dtypes.Float32, 5, 2560, []int{256, 256}, nil, compute.ActivationSilu},
		{"Gated_Q4K_BF16_M8_GELU", "gated", compute.GGMLQ4_K, dtypes.BFloat16, 8, 1024, []int{256, 256}, nil, compute.ActivationGelu},
		{"Gated_Q5K_F16_M4_SiLU", "gated", compute.GGMLQ5_K, dtypes.Float16, 4, 1024, []int{256, 256}, nil, compute.ActivationSilu},
		{"Gated_Q80_F32_M7_SiLU", "gated", compute.GGMLQ8_0, dtypes.Float32, 7, 1024, []int{256, 256}, nil, compute.ActivationSilu},
		{"Gated_Q40_BF16_M5_SiLU", "gated", compute.GGMLQ4_0, dtypes.BFloat16, 5, 1024, []int{256, 256}, nil, compute.ActivationSilu},
		{"Multi_Q4K_F32_M5_4out_nobias", "multi", compute.GGMLQ4_K, dtypes.Float32, 5, 2560, []int{256, 64, 64, 256}, nil, compute.ActivationNone},
		{"Multi_Q4K_BF16_M8_3out_partialbias", "multi", compute.GGMLQ4_K, dtypes.BFloat16, 8, 1024, []int{129, 63, 128}, []bool{true, false, true}, compute.ActivationNone},
		{"Multi_Q5K_F16_M5_3out_bias", "multi", compute.GGMLQ5_K, dtypes.Float16, 5, 1024, []int{128, 64, 128}, []bool{true, true, true}, compute.ActivationNone},
		{"Multi_Q80_F32_M3_3out_nobias", "multi", compute.GGMLQ8_0, dtypes.Float32, 3, 1024, []int{128, 64, 128}, nil, compute.ActivationNone},
		{"Multi_Q40_F32_M8_3out_bias", "multi", compute.GGMLQ4_0, dtypes.Float32, 8, 1024, []int{128, 64, 128}, []bool{true, true, false}, compute.ActivationNone},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			bpr := (tc.K / tc.qt.ValuesPerBlock()) * tc.qt.BytesPerBlock()
			wList := make([][]uint8, len(tc.dims))
			biasList := make([][]float64, len(tc.dims))
			for i, d := range tc.dims {
				wb := makeDeterministicGGMLWeights(tc.qt, d, tc.K)
				for j := range wb {
					wb[j] ^= byte((i + 1) * 19)
				}
				wList[i] = wb
				if tc.hasBias != nil && tc.hasBias[i] {
					bv := make([]float64, d)
					for j := range bv {
						bv[j] = float64(((j*5+i*11)%23)-11) * 0.05
					}
					biasList[i] = bv
				}
			}
			xVals := make([]float64, tc.M*tc.K)
			for i := range xVals {
				xVals[i] = float64((i*7+3)%19-9) * 0.03
			}

			run := func(donate bool) [][]float32 {
				bld := bk.Builder("mr_" + tc.name)
				fn := bld.Main()
				px, err := fn.Parameter("x", shapes.Make(tc.dt, tc.M, tc.K), nil)
				if err != nil {
					t.Fatal(err)
				}
				projs := make([]compute.Value, len(tc.dims))
				for i, d := range tc.dims {
					wb, err := bk.BufferFromFlatData(0, wList[i], shapes.Make(dtypes.Uint8, d, bpr))
					if err != nil {
						t.Fatal(err)
					}
					if !donate {
						defer wb.Finalize()
					}
					cw, err := fn.ConstantFromBuffer(wb, donate)
					if err != nil {
						t.Fatal(err)
					}
					var cb compute.Value
					if biasList[i] != nil {
						bb := mmqBufFromFloat64s(t, bk, tc.dt, biasList[i], d)
						defer bb.Finalize()
						cb, err = fn.ConstantFromBuffer(bb, false)
						if err != nil {
							t.Fatal(err)
						}
					}
					actCfg := compute.ActivationConfig{Type: compute.ActivationNone}
					if tc.mode == "standalone" {
						actCfg.Type = tc.act
					}
					y, err := fn.FusedQuantizedDense(px, cw, cb, compute.FusedQuantizedDenseConfig{
						WeightLayout:       compute.DenseLayoutOutputsInput,
						WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: tc.qt},
						Activation:         actCfg,
						QuantizedMatmul:    donate,
					})
					if err != nil {
						t.Fatal(err)
					}
					projs[i] = y
				}
				var retVals []compute.Value
				if tc.mode == "gated" {
					act, err := fn.FusedActivation(projs[0], compute.ActivationConfig{Type: tc.act})
					if err != nil {
						t.Fatal(err)
					}
					mul, err := fn.Mul(act, projs[1])
					if err != nil {
						t.Fatal(err)
					}
					retVals = []compute.Value{mul}
				} else {
					retVals = projs
				}
				if err := fn.Return(retVals, nil); err != nil {
					t.Fatal(err)
				}
				exec, err := bld.Compile()
				if err != nil {
					t.Fatal(err)
				}
				defer exec.Finalize()

				bx := mmqBufFromFloat64s(t, bk, tc.dt, xVals, tc.M, tc.K)
				defer bx.Finalize()
				res := make([][]float32, len(retVals))
				for range 2 {
					obufs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
					if err != nil {
						t.Fatal(err)
					}
					for i, ob := range obufs {
						res[i] = repackReadFloat32s(t, bk, ob)
						_ = ob.Finalize()
					}
				}
				return res
			}

			got := run(true)
			want := run(false)
			relTol, absTol := 0.03, 0.08
			if tc.dt != dtypes.Float32 {
				relTol, absTol = 0.05, 0.18
			}
			for i := range got {
				assertRelCloseF32(t, fmt.Sprintf("%s_out%d", tc.name, i), got[i], want[i], relTol, absTol)
			}
		})
	}
}

// BenchmarkGGMLRepackedMultiRowColdDRAM measures cold-DRAM bandwidth (GB/s) and µs/layer
// for M=5 and M=8 multi-row repacked MMVQ across Muse-Glimmer Q4_K shapes and Q5_K/Q8_0/Q4_0.
func BenchmarkGGMLRepackedMultiRowColdDRAM(b *testing.B) {
	bk := newInternalBackendOrSkip(b, "streams=1,graph=true")
	defer bk.Finalize()
	if !bk.devCtx.Info().SupportsInt8TensorCore() {
		b.Skip("GPU does not support sm_80+ INT8 Tensor Cores")
	}
	syncGPU := func() {
		if err := bk.devCtx.WithContext(func() error { return bk.api.CtxSynchronize() }); err != nil {
			b.Fatal(err)
		}
	}

	type coldCase struct {
		name   string
		qt     compute.GGMLQuantType
		M      int
		K      int
		Ns     []int
		gated  bool
		layers int
	}
	cases := []coldCase{
		{"Q4_K_M5_qkvg_8704x6656", compute.GGMLQ4_K, 5, 6656, []int{4096, 256, 256, 4096}, false, 8},
		{"Q4_K_M5_attn_o_6656x4096", compute.GGMLQ4_K, 5, 4096, []int{6656}, false, 16},
		{"Q4_K_M5_ffn_gated_19968x6656", compute.GGMLQ4_K, 5, 6656, []int{19968, 19968}, true, 2},
		{"Q4_K_M5_ffn_down_6656x19968", compute.GGMLQ4_K, 5, 19968, []int{6656}, false, 4},
		{"Q4_K_M5_lm_head_202048x6656", compute.GGMLQ4_K, 5, 6656, []int{202048}, false, 1},
		{"Q4_K_M8_qkvg_8704x6656", compute.GGMLQ4_K, 8, 6656, []int{4096, 256, 256, 4096}, false, 8},
		{"Q4_K_M8_attn_o_6656x4096", compute.GGMLQ4_K, 8, 4096, []int{6656}, false, 16},
		{"Q4_K_M8_ffn_gated_19968x6656", compute.GGMLQ4_K, 8, 6656, []int{19968, 19968}, true, 2},
		{"Q4_K_M8_ffn_down_6656x19968", compute.GGMLQ4_K, 8, 19968, []int{6656}, false, 4},
		{"Q4_K_M8_lm_head_202048x6656", compute.GGMLQ4_K, 8, 6656, []int{202048}, false, 1},
		{"Q5_K_M5_ffn_down_6656x19968", compute.GGMLQ5_K, 5, 19968, []int{6656}, false, 4},
		{"Q8_0_M5_ffn_down_6656x19968", compute.GGMLQ8_0, 5, 19968, []int{6656}, false, 2},
		{"Q4_0_M5_ffn_down_6656x19968", compute.GGMLQ4_0, 5, 19968, []int{6656}, false, 4},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			bpr := (tc.K / tc.qt.ValuesPerBlock()) * tc.qt.BytesPerBlock()
			bld := bk.Builder("cold_mr_" + tc.name)
			fn := bld.Main()
			pxAll, err := fn.Parameter("x_all", shapes.Make(dtypes.Float32, tc.layers, tc.M, tc.K), nil)
			if err != nil {
				b.Fatal(err)
			}
			var totalBytes int64
			var scalars []compute.Value
			for l := range tc.layers {
				pxL, err := fn.Slice(pxAll, []int{l, 0, 0}, []int{l + 1, tc.M, tc.K}, []int{1, 1, 1})
				if err != nil {
					b.Fatal(err)
				}
				pxL, err = fn.Reshape(pxL, tc.M, tc.K)
				if err != nil {
					b.Fatal(err)
				}
				var outs []compute.Value
				for _, N := range tc.Ns {
					wBytes := make([]uint8, N*bpr)
					wb, err := bk.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, N, bpr))
					if err != nil {
						b.Fatal(err)
					}
					cw, err := fn.ConstantFromBuffer(wb, true)
					if err != nil {
						b.Fatal(err)
					}
					y, err := fn.FusedQuantizedDense(pxL, cw, nil, compute.FusedQuantizedDenseConfig{
						WeightLayout:       compute.DenseLayoutOutputsInput,
						WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: tc.qt},
						QuantizedMatmul:    true,
					})
					if err != nil {
						b.Fatal(err)
					}
					outs = append(outs, y)
					totalBytes += int64(N * bpr)
				}
				if tc.gated {
					act, _ := fn.FusedActivation(outs[0], compute.ActivationConfig{Type: compute.ActivationSilu})
					mul, _ := fn.Mul(act, outs[1])
					s0, _ := fn.Slice(mul, []int{0, 0}, []int{1, 1}, []int{1, 1})
					scalars = append(scalars, s0)
				} else {
					for _, y := range outs {
						s0, _ := fn.Slice(y, []int{0, 0}, []int{1, 1}, []int{1, 1})
						scalars = append(scalars, s0)
					}
				}
			}
			sum := scalars[0]
			for i := 1; i < len(scalars); i++ {
				sum, _ = fn.Add(sum, scalars[i])
			}
			if err := fn.Return([]compute.Value{sum}, nil); err != nil {
				b.Fatal(err)
			}
			exec, err := bld.Compile()
			if err != nil {
				b.Fatal(err)
			}
			defer exec.Finalize()

			xF32 := make([]float32, tc.layers*tc.M*tc.K)
			for i := range xF32 {
				xF32[i] = float32((i%13)-6) * 0.02
			}
			bx, err := bk.BufferFromFlatData(0, xF32, shapes.Make(dtypes.Float32, tc.layers, tc.M, tc.K))
			if err != nil {
				b.Fatal(err)
			}
			defer bx.Finalize()
			ins := []compute.Buffer{bx}
			for range 3 {
				outs, err := exec.Execute(ins, nil, 0)
				if err != nil {
					b.Fatal(err)
				}
				_ = outs[0].Finalize()
			}
			syncGPU()

			b.ResetTimer()
			for range b.N {
				outs, err := exec.Execute(ins, nil, 0)
				if err != nil {
					b.Fatal(err)
				}
				_ = outs[0].Finalize()
			}
			syncGPU()
			b.StopTimer()

			sec := b.Elapsed().Seconds() / float64(b.N)
			usPerLayer := sec * 1e6 / float64(tc.layers)
			gbps := (float64(totalBytes) / 1e9) / sec
			b.ReportMetric(usPerLayer, "µs/layer")
			b.ReportMetric(gbps, "GB/s")
		})
	}
}
