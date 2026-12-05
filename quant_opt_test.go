// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"encoding/binary"
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
)

func makeDeterministicGGMLWeights(gt compute.GGMLQuantType, rows, K int) []uint8 {
	vpb := gt.ValuesPerBlock()
	bpb := gt.BytesPerBlock()
	blocksPerRow := K / vpb
	bytesPerRow := blocksPerRow * bpb
	w := make([]uint8, rows*bytesPerRow)
	for r := range rows {
		for blk := range blocksPerRow {
			off := r*bytesPerRow + blk*bpb
			dBits := float16.FromFloat32(0.03 + float32((r*3+blk)%7)*0.005).Bits()
			dminBits := float16.FromFloat32(0.01 + float32((r+blk*2)%5)*0.003).Bits()
			// Populate payload with deterministic non-zero bytes first, then set valid finite scales.
			for j := range bpb {
				w[off+j] = uint8((r*37 + blk*19 + j*13 + 5) & 0xFF)
			}
			switch gt {
			case compute.GGMLQ4_0, compute.GGMLQ5_0, compute.GGMLQ8_0, compute.GGMLIQ4NL:
				binary.LittleEndian.PutUint16(w[off:off+2], dBits)
			case compute.GGMLQ4_1, compute.GGMLQ5_1, compute.GGMLQ4_K, compute.GGMLQ5_K:
				binary.LittleEndian.PutUint16(w[off:off+2], dBits)
				binary.LittleEndian.PutUint16(w[off+2:off+4], dminBits)
			case compute.GGMLQ2_K:
				binary.LittleEndian.PutUint16(w[off+80:off+82], dBits)
				binary.LittleEndian.PutUint16(w[off+82:off+84], dminBits)
			case compute.GGMLQ3_K:
				binary.LittleEndian.PutUint16(w[off+108:off+110], dBits)
			case compute.GGMLQ6_K:
				binary.LittleEndian.PutUint16(w[off+208:off+210], dBits)
			case compute.GGMLQ8_K:
				binary.LittleEndian.PutUint32(w[off:off+4], math.Float32bits(0.02+float32((r+blk)%5)*0.004))
			}
		}
	}
	return w
}

func TestGGMLVecDequantAll12TypesAndDTypes(t *testing.T) {
	bFast := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer bFast.Finalize()
	bRef := newInternalBackendOrSkip(t, "streams=1,notf32,nograph")
	defer bRef.Finalize()

	allTypes := []compute.GGMLQuantType{
		compute.GGMLQ4_0, compute.GGMLQ4_1, compute.GGMLQ5_0, compute.GGMLQ5_1,
		compute.GGMLQ8_0, compute.GGMLIQ4NL,
		compute.GGMLQ2_K, compute.GGMLQ3_K, compute.GGMLQ4_K, compute.GGMLQ5_K,
		compute.GGMLQ6_K, compute.GGMLQ8_K,
	}

	const (
		M = 48 // >= 32 -> exercises BF16 Tensor Core prefill + quant_dequant_ggml_vec_*
		K = 256
		N = 32
	)
	xF64 := make([]float64, M*K)
	for i := range xF64 {
		xF64[i] = float64((i*7+3)%17-8) * 0.05
	}

	for _, gt := range allTypes {
		wBytes := makeDeterministicGGMLWeights(gt, N, K)
		bpr := (K / gt.ValuesPerBlock()) * gt.BytesPerBlock()

		// Compute FP32 reference using M=1 rows (scalar quant_dense_ggml_float, no dequant GEMM).
		refOut := make([]float64, M*N)
		{
			bldr := bRef.Builder("ref_row")
			fn := bldr.Main()
			px, _ := fn.Parameter("x", shapes.Make(dtypes.Float32, 1, K), nil)
			pw, _ := fn.Parameter("w", shapes.Make(dtypes.Uint8, N, bpr), nil)
			y, err := fn.FusedQuantizedDense(px, pw, nil, compute.FusedQuantizedDenseConfig{
				WeightLayout:       compute.DenseLayoutOutputsInput,
				WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: gt},
			})
			if err != nil {
				t.Fatalf("ref FusedQuantizedDense(%s): %+v", gt, err)
			}
			_ = fn.Return([]compute.Value{y}, nil)
			exec, err := bldr.Compile()
			if err != nil {
				t.Fatalf("ref Compile(%s): %+v", gt, err)
			}
			bw, _ := bRef.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, N, bpr))
			for m := range M {
				rowX := make([]float32, K)
				for k := range K {
					rowX[k] = float32(xF64[m*K+k])
				}
				bx, _ := bRef.BufferFromFlatData(0, rowX, shapes.Make(dtypes.Float32, 1, K))
				outs, err := exec.Execute([]compute.Buffer{bx, bw}, []bool{true, false}, 0)
				if err != nil {
					t.Fatalf("ref Execute(%s): %+v", gt, err)
				}
				rowGot := bufferToFloat64s(t, outs[0])
				copy(refOut[m*N:(m+1)*N], rowGot)
				_ = outs[0].Finalize()
			}
			_ = bw.Finalize()
			exec.Finalize()
		}

		// Compute max output magnitude for cancellation-aware BF16/F16 tolerances.
		maxRefMag := 1.0
		for _, v := range refOut {
			if math.Abs(v) > maxRefMag {
				maxRefMag = math.Abs(v)
			}
		}

		// 1. Exact Float32 vectorized dequant check (notf32 => quant_dequant_ggml_vec_f32) at tight 1e-4 tol.
		t.Run(fmt.Sprintf("%s_Float32_ExactVecF32", gt), func(t *testing.T) {
			bldr := bRef.Builder("vec_deq_f32")
			fn := bldr.Main()
			px, _ := fn.Parameter("x", shapes.Make(dtypes.Float32, M, K), nil)
			pw, _ := fn.Parameter("w", shapes.Make(dtypes.Uint8, N, bpr), nil)
			y, err := fn.FusedQuantizedDense(px, pw, nil, compute.FusedQuantizedDenseConfig{
				WeightLayout:       compute.DenseLayoutOutputsInput,
				WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: gt},
			})
			if err != nil {
				t.Fatalf("FusedQuantizedDense: %+v", err)
			}
			_ = fn.Return([]compute.Value{y}, nil)
			exec, err := bldr.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			bx, _ := bRef.BufferFromFlatData(0, floatSliceForDType(dtypes.Float32, xF64), shapes.Make(dtypes.Float32, M, K))
			bw, _ := bRef.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, N, bpr))
			defer func() {
				_ = bx.Finalize()
				_ = bw.Finalize()
			}()
			outs, err := exec.Execute([]compute.Buffer{bx, bw}, nil, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			got := bufferToFloat64s(t, outs[0])
			_ = outs[0].Finalize()
			for i := range refOut {
				diff := math.Abs(got[i] - refOut[i])
				limit := 1e-4 + 1e-4*maxRefMag
				if math.IsNaN(got[i]) || diff > limit {
					t.Fatalf("%s/F32Exact idx %d: got %v, want %v (diff %v > %v)", gt, i, got[i], refOut[i], diff, limit)
				}
			}
		})

		// 2. Fast-path Tensor Core checks: Float32 (BF16 TC), BFloat16 (vec_bf16), Float16 (vec_f16).
		for _, tc := range []struct {
			dt     dtypes.DType
			relTol float64
		}{
			{dtypes.Float32, 2e-2},
			{dtypes.BFloat16, 2.5e-2},
			{dtypes.Float16, 1e-2},
		} {
			t.Run(fmt.Sprintf("%s_%s", gt, tc.dt), func(t *testing.T) {
				bldr := bFast.Builder("vec_deq")
				fn := bldr.Main()
				px, _ := fn.Parameter("x", shapes.Make(tc.dt, M, K), nil)
				pw, _ := fn.Parameter("w", shapes.Make(dtypes.Uint8, N, bpr), nil)
				y, err := fn.FusedQuantizedDense(px, pw, nil, compute.FusedQuantizedDenseConfig{
					WeightLayout:       compute.DenseLayoutOutputsInput,
					WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: gt},
					QuantizedMatmul:    true,
				})
				if err != nil {
					t.Fatalf("FusedQuantizedDense: %+v", err)
				}
				_ = fn.Return([]compute.Value{y}, nil)
				exec, err := bldr.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				bx, _ := bFast.BufferFromFlatData(0, floatSliceForDType(tc.dt, xF64), shapes.Make(tc.dt, M, K))
				bw, _ := bFast.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, N, bpr))
				defer func() {
					_ = bx.Finalize()
					_ = bw.Finalize()
				}()

				outs, err := exec.Execute([]compute.Buffer{bx, bw}, nil, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				got := bufferToFloat64s(t, outs[0])
				_ = outs[0].Finalize()

				limit := 0.05 + tc.relTol*maxRefMag*2.0
				for i := range refOut {
					diff := math.Abs(got[i] - refOut[i])
					if math.IsNaN(got[i]) || diff > limit {
						t.Fatalf("%s/%s idx %d: got %v, want %v (diff %v > %v)", gt, tc.dt, i, got[i], refOut[i], diff, limit)
					}
				}
			})
		}
	}
}

func TestFuseSiblingGGMLGatedAndMultiDense(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	const K = 256
	for _, M := range []int{4, 48} { // 4 -> decode DP4A/warp; 48 -> prefill BF16 mergedBuf + vec8 epilogue
		t.Run(fmt.Sprintf("M%d", M), func(t *testing.T) {
			xF64 := make([]float64, M*K)
			for i := range xF64 {
				xF64[i] = float64((i*11+5)%19-9) * 0.05
			}
			xF32 := floatSliceForDType(dtypes.Float32, xF64).([]float32)

			// 1. Gated MLP (Q4_K): Silu(dense(x, wGate)) * dense(x, wUp)
			const halfDim = 64
			wGate := makeDeterministicGGMLWeights(compute.GGMLQ4_K, halfDim, K)
			wUp := makeDeterministicGGMLWeights(compute.GGMLQ4_K, halfDim, K)
			bprQ4K := (K / compute.GGMLQ4_K.ValuesPerBlock()) * compute.GGMLQ4_K.BytesPerBlock()

			// 2. Multi-RHS sibling projections (Q8_0): 4 projections [32, 32, 64, 128]
			qDims := []int{32, 32, 64, 128}
			wMulti := make([][]uint8, len(qDims))
			for i, d := range qDims {
				wMulti[i] = makeDeterministicGGMLWeights(compute.GGMLQ8_0, d, K)
			}
			bprQ8 := (K / compute.GGMLQ8_0.ValuesPerBlock()) * compute.GGMLQ8_0.BytesPerBlock()

			buildAndRun := func(useConstants bool) (gluOut []float64, multiOuts [][]float64, cuExec *Executable) {
				bldr := b.Builder(fmt.Sprintf("ggml_sib_%v", useConstants))
				fn := bldr.Main()
				px, _ := fn.Parameter("x", shapes.Make(dtypes.Float32, M, K), nil)
				var params []compute.Buffer
				bx, _ := b.BufferFromFlatData(0, xF32, shapes.Make(dtypes.Float32, M, K))
				params = append(params, bx)

				makeWeight := func(name string, data []uint8, rows, bpr int) compute.Value {
					if useConstants {
						v, err := fn.Constant(data, rows, bpr)
						if err != nil {
							t.Fatal(err)
						}
						return v
					}
					v, err := fn.Parameter(name, shapes.Make(dtypes.Uint8, rows, bpr), nil)
					if err != nil {
						t.Fatal(err)
					}
					buf, _ := b.BufferFromFlatData(0, data, shapes.Make(dtypes.Uint8, rows, bpr))
					params = append(params, buf)
					return v
				}

				q4Cfg := compute.FusedQuantizedDenseConfig{
					WeightLayout:       compute.DenseLayoutOutputsInput,
					WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: compute.GGMLQ4_K},
					QuantizedMatmul:    true,
				}
				q8Cfg := compute.FusedQuantizedDenseConfig{
					WeightLayout:       compute.DenseLayoutOutputsInput,
					WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: compute.GGMLQ8_0},
					QuantizedMatmul:    true,
				}

				wg := makeWeight("wg", wGate, halfDim, bprQ4K)
				wu := makeWeight("wu", wUp, halfDim, bprQ4K)
				gOut, err := fn.FusedQuantizedDense(px, wg, nil, q4Cfg)
				if err != nil {
					t.Fatal(err)
				}
				uOut, err := fn.FusedQuantizedDense(px, wu, nil, q4Cfg)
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

				retVals := []compute.Value{glu}
				for i, d := range qDims {
					wm := makeWeight(fmt.Sprintf("wm%d", i), wMulti[i], d, bprQ8)
					mo, err := fn.FusedQuantizedDense(px, wm, nil, q8Cfg)
					if err != nil {
						t.Fatal(err)
					}
					retVals = append(retVals, mo)
				}
				if err := fn.Return(retVals, nil); err != nil {
					t.Fatal(err)
				}
				exec, err := bldr.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer func() {
					for _, pb := range params {
						_ = pb.Finalize()
					}
				}()

				// Run twice to exercise CUDA Graph capture + replay.
				for run := range 2 {
					outs, err := exec.Execute(params, nil, 0)
					if err != nil {
						t.Fatalf("run %d Execute: %+v", run, err)
					}
					gluOut = bufferToFloat64s(t, outs[0])
					multiOuts = make([][]float64, len(qDims))
					for i := range qDims {
						multiOuts[i] = bufferToFloat64s(t, outs[1+i])
					}
					for _, ob := range outs {
						_ = ob.Finalize()
					}
				}
				return gluOut, multiOuts, exec.(*Executable)
			}

			refGLU, refMulti, refExec := buildAndRun(false)
			defer refExec.Finalize()
			gotGLU, gotMulti, fusedExec := buildAndRun(true)
			defer fusedExec.Finalize()

			if len(fusedExec.mainFn.fusedGatedDense) != 1 {
				t.Fatalf("expected 1 GGML FusedGatedDense, got %d", len(fusedExec.mainFn.fusedGatedDense))
			}
			if len(fusedExec.mainFn.fusedMultiDense) != 1 {
				t.Fatalf("expected 1 GGML FusedMultiDense, got %d", len(fusedExec.mainFn.fusedMultiDense))
			}

			for i := range refGLU {
				diff := math.Abs(gotGLU[i] - refGLU[i])
				limit := 3e-2 + 2e-2*math.Abs(refGLU[i])
				if diff > limit {
					t.Fatalf("M=%d GLU[%d]: got %v, want %v (diff %v)", M, i, gotGLU[i], refGLU[i], diff)
				}
			}
			for mIdx := range qDims {
				for i := range refMulti[mIdx] {
					diff := math.Abs(gotMulti[mIdx][i] - refMulti[mIdx][i])
					limit := 3e-2 + 2e-2*math.Abs(refMulti[mIdx][i])
					if diff > limit {
						t.Fatalf("M=%d Multi[%d][%d]: got %v, want %v (diff %v)", M, mIdx, i, gotMulti[mIdx][i], refMulti[mIdx][i], diff)
					}
				}
			}
		})
	}
}

func TestGGMLMMVQM1AllVariants(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	formats := []compute.GGMLQuantType{
		compute.GGMLQ4_K,
		compute.GGMLQ6_K,
		compute.GGMLQ8_0,
		compute.GGMLQ4_0,
		compute.GGMLQ4_1,
	}
	const halfDim = 32
	for _, K := range []int{512, 2048} {
		// Use integer-scaled values in [-9, 9] scaled by 1/127 so Q8_1 quantization is exact,
		// verifying mathematical correctness of all 1-warp, 4-warp (row4), and multi-output kernels.
		xData := make([]float32, K)
		for i := range xData {
			xData[i] = float32((i*11+3)%19-9) / 127.0
		}
		for _, gt := range formats {
			t.Run(fmt.Sprintf("%s_K%d", gt, K), func(t *testing.T) {
				bpr := (K / gt.ValuesPerBlock()) * gt.BytesPerBlock()
				wSingle := makeDeterministicGGMLWeights(gt, 24, K)
				wGate := makeDeterministicGGMLWeights(gt, halfDim, K)
				wUp := makeDeterministicGGMLWeights(gt, halfDim, K)
				qDims := []int{16, 8, 12}
				wMulti := make([][]uint8, len(qDims))
				for i, d := range qDims {
					wMulti[i] = makeDeterministicGGMLWeights(gt, d, K)
				}

				run := func(qmm bool) (single, gated []float64, multi [][]float64) {
					bldr := b.Builder(fmt.Sprintf("mmvq_m1_%s_%v", gt, qmm))
					fn := bldr.Main()
					px, _ := fn.Parameter("x", shapes.Make(dtypes.Float32, 1, K), nil)
					mk := func(w []uint8, rows int) compute.Value {
						wc, _ := fn.Constant(w, rows, bpr)
						y, err := fn.FusedQuantizedDense(px, wc, nil, compute.FusedQuantizedDenseConfig{
							WeightLayout:       compute.DenseLayoutOutputsInput,
							WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: gt},
							QuantizedMatmul:    qmm,
						})
						if err != nil {
							t.Fatalf("FusedQuantizedDense: %+v", err)
						}
						return y
					}
					ySingle := mk(wSingle, 24)
					yGate := mk(wGate, halfDim)
					yUp := mk(wUp, halfDim)
					yAct, _ := fn.FusedActivation(yGate, compute.ActivationConfig{Type: compute.ActivationSilu})
					yGated, _ := fn.Mul(yAct, yUp)
					ret := []compute.Value{ySingle, yGated}
					for i, d := range qDims {
						ret = append(ret, mk(wMulti[i], d))
					}
					if err := fn.Return(ret, nil); err != nil {
						t.Fatal(err)
					}
					exec, err := bldr.Compile()
					if err != nil {
						t.Fatalf("Compile: %+v", err)
					}
					defer exec.Finalize()

					bx, _ := b.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, 1, K))
					defer bx.Finalize()
					for range 2 {
						outs, err := exec.Execute([]compute.Buffer{bx}, []bool{false}, 0)
						if err != nil {
							t.Fatalf("Execute: %+v", err)
						}
						single = bufferToFloat64s(t, outs[0])
						gated = bufferToFloat64s(t, outs[1])
						multi = make([][]float64, len(qDims))
						for i := range qDims {
							multi[i] = bufferToFloat64s(t, outs[2+i])
						}
						for _, o := range outs {
							_ = o.Finalize()
						}
					}
					return single, gated, multi
				}

				refS, refG, refM := run(false)
				gotS, gotG, gotM := run(true)
				check := func(label string, got, ref []float64, relTol float64) {
					maxMag := 1.0
					for _, v := range ref {
						if a := math.Abs(v); a > maxMag {
							maxMag = a
						}
					}
					for i := range ref {
						diff := math.Abs(got[i] - ref[i])
						limit := 5e-2 + relTol*math.Abs(ref[i]) + 1e-3*maxMag
						if diff > limit || math.IsNaN(got[i]) {
							t.Fatalf("%s[%d]: got %v, want %v (diff %v, maxMag %v)", label, i, got[i], ref[i], diff, maxMag)
						}
					}
				}
				check("single", gotS, refS, 3e-2)
				// silu(gate)*up is quadratic in Q8_1 quantization error (~2x single-projection error).
				check("gated", gotG, refG, 7e-2)
				for i := range qDims {
					check(fmt.Sprintf("multi[%d]", i), gotM[i], refM[i], 3e-2)
				}
			})
		}
	}
}
