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

func mmqBufFromFloat64s(t testing.TB, b *Backend, dt dtypes.DType, vals []float64, dims ...int) compute.Buffer {
	t.Helper()
	buf, err := b.BufferFromFlatData(0, floatSliceForDType(dt, vals), shapes.Make(dt, dims...))
	if err != nil {
		t.Fatalf("BufferFromFlatData(%s %v): %+v", dt, dims, err)
	}
	return buf
}

func TestGGMLInt8TensorCoreMMQAll12Types(t *testing.T) {
	bFast := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer bFast.Finalize()
	if !bFast.devCtx.Info().SupportsInt8TensorCore() {
		t.Skip("GPU does not support sm_80+ INT8 Tensor Cores")
	}
	bRef := newInternalBackendOrSkip(t, "streams=1,notf32,nograph")
	defer bRef.Finalize()

	allTypes := []compute.GGMLQuantType{
		compute.GGMLQ4_0, compute.GGMLQ4_1, compute.GGMLQ5_0, compute.GGMLQ5_1,
		compute.GGMLQ8_0, compute.GGMLIQ4NL,
		compute.GGMLQ2_K, compute.GGMLQ3_K, compute.GGMLQ4_K, compute.GGMLQ5_K,
		compute.GGMLQ6_K, compute.GGMLQ8_K,
	}

	type testCase struct {
		name      string
		M, K, N   int
		dt        dtypes.DType
		withBias  bool
		act       compute.ActivationType
		onlyVPB32 bool
	}
	cases := []testCase{
		// Small tile (64x64) with odd M, N (exercises general smem epilogue + bounds checks).
		{name: "small_odd_f32", M: 33, K: 256, N: 37, dt: dtypes.Float32},
		// Large tile (128x128) with even N (exercises vectorized float2 fast epilogue).
		{name: "large_f32", M: 133, K: 256, N: 136, dt: dtypes.Float32},
		// Large tile with BFloat16 input/output (exercises bf16x2 fast epilogue).
		{name: "large_bf16", M: 133, K: 256, N: 136, dt: dtypes.BFloat16},
		// Small tile with Float16 + bias + SiLU (exercises general smem epilogue + activation).
		{name: "small_f16_bias_silu", M: 24, K: 256, N: 40, dt: dtypes.Float16, withBias: true, act: compute.ActivationSilu},
		// Large tile with bias + GELUApprox (exercises general smem epilogue on 128x128).
		{name: "large_f32_bias_gelu", M: 130, K: 256, N: 130, dt: dtypes.Float32, withBias: true, act: compute.ActivationGeluApproximate},
		// Odd-block K (K % 64 == 32) for 32-element GGML types.
		{name: "k96_vpb32", M: 35, K: 96, N: 36, dt: dtypes.Float32, onlyVPB32: true},
	}

	for _, tc := range cases {
		xF64 := make([]float64, tc.M*tc.K)
		for i := range xF64 {
			xF64[i] = float64((i*7+5)%19-9) * 0.04
		}
		var biasF64 []float64
		if tc.withBias {
			biasF64 = make([]float64, tc.N)
			for i := range biasF64 {
				biasF64[i] = float64((i*5+1)%11-5) * 0.05
			}
		}

		for _, gt := range allTypes {
			if tc.onlyVPB32 && gt.ValuesPerBlock() != 32 {
				continue
			}
			// Keep test fast while hitting every single GGML type on both small and large tiles,
			// and representative types from every family on extra dtype/bias/activation cases.
			if tc.name != "small_odd_f32" && tc.name != "large_f32" && tc.name != "k96_vpb32" {
				switch gt {
				case compute.GGMLQ8_0, compute.GGMLQ4_K, compute.GGMLQ2_K, compute.GGMLQ6_K:
				default:
					continue
				}
			}

			t.Run(fmt.Sprintf("%s/%s", tc.name, gt), func(t *testing.T) {
				wBytes := makeDeterministicGGMLWeights(gt, tc.N, tc.K)
				bpr := (tc.K / gt.ValuesPerBlock()) * gt.BytesPerBlock()

				run := func(b *Backend, dt dtypes.DType, quantMatmul bool) []float64 {
					bldr := b.Builder("mmq_" + tc.name)
					fn := bldr.Main()
					px, _ := fn.Parameter("x", shapes.Make(dt, tc.M, tc.K), nil)
					pw, _ := fn.Parameter("w", shapes.Make(dtypes.Uint8, tc.N, bpr), nil)
					var pb compute.Value
					if tc.withBias {
						pb, _ = fn.Parameter("b", shapes.Make(dt, tc.N), nil)
					}
					y, err := fn.FusedQuantizedDense(px, pw, pb, compute.FusedQuantizedDenseConfig{
						WeightLayout:       compute.DenseLayoutOutputsInput,
						WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: gt},
						Activation:         compute.ActivationConfig{Type: tc.act},
						QuantizedMatmul:    quantMatmul,
					})
					if err != nil {
						t.Fatalf("FusedQuantizedDense(%s): %+v", gt, err)
					}
					_ = fn.Return([]compute.Value{y}, nil)
					exec, err := bldr.Compile()
					if err != nil {
						t.Fatalf("Compile(%s): %+v", gt, err)
					}
					defer exec.Finalize()

					bx := mmqBufFromFloat64s(t, b, dt, xF64, tc.M, tc.K)
					defer bx.Finalize()
					bw, _ := b.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, tc.N, bpr))
					defer bw.Finalize()
					ins := []compute.Buffer{bx, bw}
					if tc.withBias {
						bb := mmqBufFromFloat64s(t, b, dt, biasF64, tc.N)
						defer bb.Finalize()
						ins = append(ins, bb)
					}

					var got []float64
					// Run twice on bFast to exercise CUDA Graph capture + replay.
					iters := 1
					if quantMatmul {
						iters = 2
					}
					for range iters {
						outs, err := exec.Execute(ins, nil, 0)
						if err != nil {
							t.Fatalf("Execute(%s): %+v", gt, err)
						}
						got = bufferToFloat64s(t, outs[0])
						_ = outs[0].Finalize()
					}
					return got
				}

				ref := run(bRef, dtypes.Float32, false)
				got := run(bFast, tc.dt, true)

				maxRef := 1.0
				for _, v := range ref {
					if a := math.Abs(v); a > maxRef {
						maxRef = a
					}
				}
				// Dynamic Q8_1 quantization step is 1/127 (~0.8% of per-block amax); allow
				// cancellation-aware tolerance plus BF16/F16 rounding when tc.dt != Float32.
				relTol := 0.03
				if tc.dt == dtypes.BFloat16 {
					relTol = 0.05
				}
				absTol := 0.03*maxRef + 0.05
				for i := range ref {
					diff := math.Abs(got[i] - ref[i])
					tol := absTol + relTol*math.Abs(ref[i])
					if math.IsNaN(got[i]) || math.IsInf(got[i], 0) || diff > tol {
						t.Fatalf("%s/%s idx %d: got=%v want=%v (diff=%v tol=%v maxRef=%v)",
							tc.name, gt, i, got[i], ref[i], diff, tol, maxRef)
					}
				}
			})
		}
	}
}

func TestGGMLInt8MMQSiblingQ8Cache(t *testing.T) {
	bFast := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer bFast.Finalize()
	if !bFast.devCtx.Info().SupportsInt8TensorCore() {
		t.Skip("GPU does not support sm_80+ INT8 Tensor Cores")
	}
	bRef := newInternalBackendOrSkip(t, "streams=1,notf32,nograph")
	defer bRef.Finalize()

	const (
		M = 132
		K = 256
		N = 130
	)
	xF64 := make([]float64, M*K)
	for i := range xF64 {
		xF64[i] = float64((i*11+3)%17-8) * 0.04
	}
	wQ4K := makeDeterministicGGMLWeights(compute.GGMLQ4_K, N, K)
	wQ80 := makeDeterministicGGMLWeights(compute.GGMLQ8_0, N, K)
	bprQ4K := (K / compute.GGMLQ4_K.ValuesPerBlock()) * compute.GGMLQ4_K.BytesPerBlock()
	bprQ80 := (K / compute.GGMLQ8_0.ValuesPerBlock()) * compute.GGMLQ8_0.BytesPerBlock()

	// Two sibling FusedQuantizedDense ops with DIFFERENT GGML types sharing X:
	// exercises q8QuantCache reuse across calls inside CUDA Graph capture/replay.
	run := func(b *Backend, quantMatmul bool) ([]float64, []float64) {
		bldr := b.Builder("sibling_q8_cache")
		fn := bldr.Main()
		px, _ := fn.Parameter("x", shapes.Make(dtypes.Float32, M, K), nil)
		c1, _ := fn.Constant(wQ4K, N, bprQ4K)
		c2, _ := fn.Constant(wQ80, N, bprQ80)
		y1, err := fn.FusedQuantizedDense(px, c1, nil, compute.FusedQuantizedDenseConfig{
			WeightLayout:       compute.DenseLayoutOutputsInput,
			WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: compute.GGMLQ4_K},
			QuantizedMatmul:    quantMatmul,
		})
		if err != nil {
			t.Fatalf("FusedQuantizedDense(Q4_K): %+v", err)
		}
		y2, err := fn.FusedQuantizedDense(px, c2, nil, compute.FusedQuantizedDenseConfig{
			WeightLayout:       compute.DenseLayoutOutputsInput,
			WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: compute.GGMLQ8_0},
			QuantizedMatmul:    quantMatmul,
		})
		if err != nil {
			t.Fatalf("FusedQuantizedDense(Q8_0): %+v", err)
		}
		_ = fn.Return([]compute.Value{y1, y2}, nil)
		exec, err := bldr.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		bx := mmqBufFromFloat64s(t, b, dtypes.Float32, xF64, M, K)
		defer bx.Finalize()
		var out1, out2 []float64
		for range 2 {
			outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			out1 = bufferToFloat64s(t, outs[0])
			out2 = bufferToFloat64s(t, outs[1])
			_ = outs[0].Finalize()
			_ = outs[1].Finalize()
		}
		return out1, out2
	}

	ref1, ref2 := run(bRef, false)
	got1, got2 := run(bFast, true)
	for label, pair := range map[string][2][]float64{"Q4_K": {ref1, got1}, "Q8_0": {ref2, got2}} {
		ref, got := pair[0], pair[1]
		maxRef := 1.0
		for _, v := range ref {
			if a := math.Abs(v); a > maxRef {
				maxRef = a
			}
		}
		tolBase := 0.03*maxRef + 0.05
		for i := range ref {
			if diff := math.Abs(got[i] - ref[i]); diff > tolBase+0.03*math.Abs(ref[i]) {
				t.Fatalf("%s idx %d: got=%v want=%v diff=%v", label, i, got[i], ref[i], diff)
			}
		}
	}
}

func TestQuantLinearInt8TensorCoreMMQ(t *testing.T) {
	bFast := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer bFast.Finalize()
	if !bFast.devCtx.Info().SupportsInt8TensorCore() {
		t.Skip("GPU does not support sm_80+ INT8 Tensor Cores")
	}
	bRef := newInternalBackendOrSkip(t, "streams=1,notf32,nograph")
	defer bRef.Finalize()

	type linCase struct {
		name      string
		wDT       dtypes.DType
		layout    compute.DenseLayout
		M, K, N   int
		groupK    int // 0 -> per-channel (blockSize=K)
		withZP    bool
		withBias  bool
		act       compute.ActivationType
		xDT       dtypes.DType
	}
	cases := []linCase{
		{name: "Int8_OI_large_sym", wDT: dtypes.Int8, layout: compute.DenseLayoutOutputsInput, M: 133, K: 128, N: 135, xDT: dtypes.Float32},
		{name: "Uint8_OI_large_zp_relu", wDT: dtypes.Uint8, layout: compute.DenseLayoutOutputsInput, M: 130, K: 128, N: 132, withZP: true, withBias: true, act: compute.ActivationRelu, xDT: dtypes.Float32},
		{name: "Int8_IO_small_group32", wDT: dtypes.Int8, layout: compute.DenseLayoutInputOutputs, M: 33, K: 96, N: 37, groupK: 32, xDT: dtypes.Float32},
		{name: "Uint8_IO_small_zp_bf16", wDT: dtypes.Uint8, layout: compute.DenseLayoutInputOutputs, M: 24, K: 96, N: 36, groupK: 32, withZP: true, xDT: dtypes.BFloat16},
		{name: "Int8_OI_small_group32_f16_silu", wDT: dtypes.Int8, layout: compute.DenseLayoutOutputsInput, M: 28, K: 96, N: 40, groupK: 32, withBias: true, act: compute.ActivationSilu, xDT: dtypes.Float16},
		{name: "Uint8_OI_large_group64_zp", wDT: dtypes.Uint8, layout: compute.DenseLayoutOutputsInput, M: 130, K: 128, N: 130, groupK: 64, withZP: true, xDT: dtypes.Float32},
		{name: "Int8_OI_tiny_splitk_oddN", wDT: dtypes.Int8, layout: compute.DenseLayoutOutputsInput, M: 7, K: 1024, N: 37, groupK: 32, withBias: true, act: compute.ActivationRelu, xDT: dtypes.Float32},
		{name: "Uint8_OI_small_splitk_bf16", wDT: dtypes.Uint8, layout: compute.DenseLayoutOutputsInput, M: 48, K: 1024, N: 128, groupK: 64, withZP: true, withBias: true, act: compute.ActivationSilu, xDT: dtypes.BFloat16},
		{name: "Uint4_OI_group32_f16", wDT: dtypes.Uint4, layout: compute.DenseLayoutOutputsInput, M: 32, K: 128, N: 64, groupK: 32, withZP: true, xDT: dtypes.Float16},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			xF64 := make([]float64, tc.M*tc.K)
			for i := range xF64 {
				xF64[i] = float64((i*7+3)%17-8) * 0.05
			}
			blkK := tc.groupK
			if blkK == 0 {
				blkK = tc.K
			}
			numKBlks := tc.K / blkK

			var wShape, wParamShape, sShape shapes.Shape
			blockAxis := 1
			if tc.layout == compute.DenseLayoutOutputsInput {
				wShape = shapes.Make(tc.wDT, tc.N, tc.K)
				sShape = shapes.Make(dtypes.Float32, tc.N, numKBlks)
			} else {
				wShape = shapes.Make(tc.wDT, tc.K, tc.N)
				sShape = shapes.Make(dtypes.Float32, numKBlks, tc.N)
				blockAxis = 0
			}
			wParamShape = wShape
			isSubByte := tc.wDT == dtypes.Int4 || tc.wDT == dtypes.Uint4 || tc.wDT == dtypes.Int2 || tc.wDT == dtypes.Uint2

			// Build packed or byte weight data deterministically.
			var wFlat any
			switch tc.wDT {
			case dtypes.Int8:
				data := make([]int8, tc.N*tc.K)
				for i := range data {
					data[i] = int8((i*13+5)%25 - 12)
				}
				wFlat = data
			case dtypes.Uint8:
				data := make([]uint8, tc.N*tc.K)
				for i := range data {
					data[i] = uint8(110 + (i*11+3)%40)
				}
				wFlat = data
			case dtypes.Int4, dtypes.Uint4:
				data := make([]uint8, (tc.N*tc.K)/2)
				for i := range data {
					data[i] = uint8(((i*7 + 3) & 0x0F) | (((i*13 + 5) & 0x0F) << 4))
				}
				wFlat = data
				wParamShape = shapes.Make(dtypes.Uint8, len(data))
			case dtypes.Int2, dtypes.Uint2:
				data := make([]uint8, (tc.N*tc.K)/4)
				for i := range data {
					data[i] = uint8((i*29 + 7) & 0xFF)
				}
				wFlat = data
				wParamShape = shapes.Make(dtypes.Uint8, len(data))
			}

			scaleData := make([]float32, sShape.Size())
			for i := range scaleData {
				scaleData[i] = 0.02 + float32(i%7)*0.005
			}
			var zpData []float32
			if tc.withZP {
				zpData = make([]float32, sShape.Size())
				for i := range zpData {
					switch tc.wDT {
					case dtypes.Uint8:
						zpData[i] = float32(125 + i%7)
					case dtypes.Uint4:
						zpData[i] = float32(6 + i%4)
					case dtypes.Uint2:
						zpData[i] = float32(1 + i%2)
					default:
						zpData[i] = float32((i % 5) - 2)
					}
				}
			}
			var biasF64 []float64
			if tc.withBias {
				biasF64 = make([]float64, tc.N)
				for i := range biasF64 {
					biasF64[i] = float64((i*3)%9-4) * 0.05
				}
			}

			run := func(b *Backend, dt dtypes.DType, quantMatmul bool) []float64 {
				bldr := b.Builder("mmq_lin_" + tc.name)
				fn := bldr.Main()
				px, _ := fn.Parameter("x", shapes.Make(dt, tc.M, tc.K), nil)
				pw, err := fn.Parameter("w", wParamShape, nil)
				if err != nil {
					t.Fatalf("Parameter(w %s): %+v", wParamShape, err)
				}
				if isSubByte {
					pw, err = fn.Bitcast(pw, tc.wDT)
					if err != nil {
						t.Fatalf("Bitcast(%s): %+v", tc.wDT, err)
					}
					pw, err = fn.Reshape(pw, wShape.Dimensions...)
					if err != nil {
						t.Fatalf("Reshape(%s): %+v", wShape, err)
					}
				}
				ps, _ := fn.Parameter("s", sShape, nil)
				var pzp, pb compute.Value
				if tc.withZP {
					pzp, _ = fn.Parameter("zp", sShape, nil)
				}
				if tc.withBias {
					pb, _ = fn.Parameter("b", shapes.Make(dt, tc.N), nil)
				}
				y, err := fn.FusedQuantizedDense(px, pw, pb, compute.FusedQuantizedDenseConfig{
					WeightLayout: tc.layout,
					WeightQuantization: &compute.Quantization{
						Scheme:    compute.QuantLinear,
						Scale:     ps,
						ZeroPoint: pzp,
						BlockAxis: blockAxis,
						BlockSize: blkK,
					},
					Activation:      compute.ActivationConfig{Type: tc.act},
					QuantizedMatmul: quantMatmul,
				})
				if err != nil {
					t.Fatalf("FusedQuantizedDense(%s): %+v", tc.name, err)
				}
				_ = fn.Return([]compute.Value{y}, nil)
				exec, err := bldr.Compile()
				if err != nil {
					t.Fatalf("Compile(%s): %+v", tc.name, err)
				}
				defer exec.Finalize()

				bx := mmqBufFromFloat64s(t, b, dt, xF64, tc.M, tc.K)
				defer bx.Finalize()
				bw, err := b.BufferFromFlatData(0, wFlat, wParamShape)
				if err != nil {
					t.Fatalf("BufferFromFlatData(w): %+v", err)
				}
				defer bw.Finalize()
				bs, _ := b.BufferFromFlatData(0, scaleData, sShape)
				defer bs.Finalize()
				ins := []compute.Buffer{bx, bw, bs}
				if tc.withZP {
					bzp, _ := b.BufferFromFlatData(0, zpData, sShape)
					defer bzp.Finalize()
					ins = append(ins, bzp)
				}
				if tc.withBias {
					bb := mmqBufFromFloat64s(t, b, dt, biasF64, tc.N)
					defer bb.Finalize()
					ins = append(ins, bb)
				}
				var got []float64
				iters := 1
				if quantMatmul {
					iters = 2
				}
				for range iters {
					outs, err := exec.Execute(ins, nil, 0)
					if err != nil {
						t.Fatalf("Execute(%s): %+v", tc.name, err)
					}
					got = bufferToFloat64s(t, outs[0])
					_ = outs[0].Finalize()
				}
				return got
			}

			ref := run(bRef, dtypes.Float32, false)
			got := run(bFast, tc.xDT, true)
			maxRef := 1.0
			for _, v := range ref {
				if a := math.Abs(v); a > maxRef {
					maxRef = a
				}
			}
			relTol := 0.03
			if tc.xDT == dtypes.BFloat16 {
				relTol = 0.05
			}
			absTol := 0.03*maxRef + 0.05
			for i := range ref {
				diff := math.Abs(got[i] - ref[i])
				tol := absTol + relTol*math.Abs(ref[i])
				if math.IsNaN(got[i]) || math.IsInf(got[i], 0) || diff > tol {
					t.Fatalf("%s idx %d: got=%v want=%v (diff=%v tol=%v)", tc.name, i, got[i], ref[i], diff, tol)
				}
			}
		})
	}
}

func TestGGMLMMQTinyAndSplitK(t *testing.T) {
	bFast := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer bFast.Finalize()
	if !bFast.devCtx.Info().SupportsInt8TensorCore() {
		t.Skip("GPU does not support sm_80+ INT8 Tensor Cores")
	}
	bRef := newInternalBackendOrSkip(t, "streams=1,notf32,nograph")
	defer bRef.Finalize()

	// Verify Split-K selection triggers on small-M shapes with large K and stays disabled on large grids.
	tile, _, _, _, _, _, splitK := chooseMMQTileAndSplitK(8, 2560, 2560, 170)
	if tile != 0 || splitK < 2 {
		t.Fatalf("chooseMMQTileAndSplitK(M=8,K=2560,N=2560,SM=170) = (tile=%d, splitK=%d), want tiny + splitK>=2", tile, splitK)
	}
	tile, _, _, _, _, _, splitK = chooseMMQTileAndSplitK(96, 9216, 2560, 170)
	if tile != 2 || splitK < 2 {
		t.Fatalf("chooseMMQTileAndSplitK(M=96,K=9216,N=2560,SM=170) = (tile=%d, splitK=%d), want large + splitK>=2", tile, splitK)
	}
	_, _, _, _, _, _, splitK = chooseMMQTileAndSplitK(1024, 2560, 18432, 170)
	if splitK != 1 {
		t.Fatalf("chooseMMQTileAndSplitK(M=1024,K=2560,N=18432,SM=170) splitK=%d, want 1", splitK)
	}

	type splitCase struct {
		name     string
		ggmlType compute.GGMLQuantType
		M, K, N  int
		dt       dtypes.DType
		withBias bool
		act      compute.ActivationType
	}
	cases := []splitCase{
		{name: "Q4_K_tiny_M5_splitK_f32", ggmlType: compute.GGMLQ4_K, M: 5, K: 1024, N: 128, dt: dtypes.Float32, withBias: true, act: compute.ActivationSilu},
		{name: "Q4_K_tiny_M16_splitK_oddN_bf16", ggmlType: compute.GGMLQ4_K, M: 16, K: 1024, N: 69, dt: dtypes.BFloat16, withBias: true, act: compute.ActivationRelu},
		{name: "Q8_0_small_M48_splitK_f16", ggmlType: compute.GGMLQ8_0, M: 48, K: 1024, N: 128, dt: dtypes.Float16},
		{name: "Q6_K_tiny_M9_splitK_f32", ggmlType: compute.GGMLQ6_K, M: 9, K: 1024, N: 64, dt: dtypes.Float32},
		{name: "Q3_K_tiny_M12_splitK_oddN_f32", ggmlType: compute.GGMLQ3_K, M: 12, K: 1024, N: 67, dt: dtypes.Float32},
		{name: "Q2_K_tiny_M7_splitK_f32", ggmlType: compute.GGMLQ2_K, M: 7, K: 1024, N: 64, dt: dtypes.Float32},
		{name: "Q5_K_large_M80_splitK_bf16", ggmlType: compute.GGMLQ5_K, M: 80, K: 1024, N: 128, dt: dtypes.BFloat16},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			xF64 := make([]float64, tc.M*tc.K)
			for i := range xF64 {
				xF64[i] = float64((i*11+5)%19-9) * 0.04
			}
			wPacked := makeDeterministicGGMLWeights(tc.ggmlType, tc.N, tc.K)
			bpr := (tc.K / tc.ggmlType.ValuesPerBlock()) * tc.ggmlType.BytesPerBlock()

			var biasF64 []float64
			if tc.withBias {
				biasF64 = make([]float64, tc.N)
				for i := range biasF64 {
					biasF64[i] = float64((i%7)-3) * 0.1
				}
			}

			run := func(b *Backend, dt dtypes.DType, quantMatmul bool) []float64 {
				bld := b.Builder("mmq_splitk_" + tc.name)
				fn := bld.Main()
				px, err := fn.Parameter("x", shapes.Make(dt, tc.M, tc.K), nil)
				if err != nil {
					t.Fatalf("Parameter(x): %+v", err)
				}
				pw, err := fn.Parameter("w", shapes.Make(dtypes.Uint8, tc.N, bpr), nil)
				if err != nil {
					t.Fatalf("Parameter(w): %+v", err)
				}
				var pBias compute.Value
				if tc.withBias {
					pBias, err = fn.Parameter("bias", shapes.Make(dt, tc.N), nil)
					if err != nil {
						t.Fatalf("Parameter(bias): %+v", err)
					}
				}
				cfg := compute.FusedQuantizedDenseConfig{
					WeightQuantization: &compute.Quantization{
						Scheme:   compute.QuantGGML,
						GGMLType: tc.ggmlType,
					},
					WeightLayout:    compute.DenseLayoutOutputsInput,
					QuantizedMatmul: quantMatmul,
					Activation:      compute.ActivationConfig{Type: tc.act},
				}
				out, err := fn.FusedQuantizedDense(px, pw, pBias, cfg)
				if err != nil {
					t.Fatalf("FusedQuantizedDense: %+v", err)
				}
				if err := fn.Return([]compute.Value{out}, nil); err != nil {
					t.Fatalf("Return: %+v", err)
				}
				exec, err := bld.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				bx := mmqBufFromFloat64s(t, b, dt, xF64, tc.M, tc.K)
				defer bx.Finalize()
				bw, err := b.BufferFromFlatData(0, wPacked, shapes.Make(dtypes.Uint8, tc.N, bpr))
				if err != nil {
					t.Fatalf("BufferFromFlatData(w): %+v", err)
				}
				defer bw.Finalize()
				ins := []compute.Buffer{bx, bw}
				if tc.withBias {
					bb := mmqBufFromFloat64s(t, b, dt, biasF64, tc.N)
					defer bb.Finalize()
					ins = append(ins, bb)
				}
				var got []float64
				iters := 1
				if quantMatmul {
					iters = 2 // exercise CUDA Graph capture + replay
				}
				for range iters {
					outs, err := exec.Execute(ins, nil, 0)
					if err != nil {
						t.Fatalf("Execute: %+v", err)
					}
					got = bufferToFloat64s(t, outs[0])
					_ = outs[0].Finalize()
				}
				return got
			}

			ref := run(bRef, dtypes.Float32, false)
			got := run(bFast, tc.dt, true)
			maxRef := 1.0
			for _, v := range ref {
				if a := math.Abs(v); a > maxRef {
					maxRef = a
				}
			}
			relTol := 0.04
			if tc.dt == dtypes.BFloat16 {
				relTol = 0.06
			}
			absTol := 0.04*maxRef + 0.08
			for i := range ref {
				diff := math.Abs(got[i] - ref[i])
				tol := absTol + relTol*math.Abs(ref[i])
				if math.IsNaN(got[i]) || math.IsInf(got[i], 0) || diff > tol {
					t.Fatalf("%s idx %d: got=%v want=%v (diff=%v tol=%v)", tc.name, i, got[i], ref[i], diff, tol)
				}
			}
		})
	}
}

func TestQuantLinear4BitM1(t *testing.T) {
	bFast := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer bFast.Finalize()
	bRef := newInternalBackendOrSkip(t, "streams=1,notf32,nograph")
	defer bRef.Finalize()

	type m1Case struct {
		name      string
		wDT       dtypes.DType
		xDT       dtypes.DType
		sDT       dtypes.DType
		K, N      int
		groupK    int    // 0 = per-row, -1 = per-tensor
		zpMode    string // "none", "scalar", "row", "block"
		withBias  bool
		act       compute.ActivationType
		siblings  int // >1 exercises q8QuantCache reuse across sibling projections
	}
	cases := []m1Case{
		{name: "Uint4_f16_grp32_scalarZP_row4", wDT: dtypes.Uint4, xDT: dtypes.Float16, sDT: dtypes.Float16, K: 2560, N: 128, groupK: 32, zpMode: "scalar", siblings: 3},
		{name: "Uint4_f16_grp32_blockZP_1warp", wDT: dtypes.Uint4, xDT: dtypes.Float16, sDT: dtypes.Float16, K: 256, N: 96, groupK: 32, zpMode: "block", withBias: true, act: compute.ActivationSilu},
		{name: "Uint4_bf16_grp64_blockZP", wDT: dtypes.Uint4, xDT: dtypes.BFloat16, sDT: dtypes.BFloat16, K: 1024, N: 64, groupK: 64, zpMode: "block", withBias: true, act: compute.ActivationRelu},
		{name: "Uint4_f32_grp128_noZP", wDT: dtypes.Uint4, xDT: dtypes.Float32, sDT: dtypes.Float32, K: 512, N: 80, groupK: 128, zpMode: "none"},
		{name: "Int4_f16_grp32_noZP_row4", wDT: dtypes.Int4, xDT: dtypes.Float16, sDT: dtypes.Float16, K: 1024, N: 64, groupK: 32, zpMode: "none", siblings: 2},
		{name: "Int4_bf16_perRow_rowZP", wDT: dtypes.Int4, xDT: dtypes.BFloat16, sDT: dtypes.Float32, K: 256, N: 64, groupK: 0, zpMode: "row"},
		{name: "Int4_f32_perTensor_scalarZP", wDT: dtypes.Int4, xDT: dtypes.Float32, sDT: dtypes.Float32, K: 256, N: 48, groupK: -1, zpMode: "scalar"},
		{name: "Uint4_f16_grp32_oddN255_row2", wDT: dtypes.Uint4, xDT: dtypes.Float16, sDT: dtypes.Float16, K: 1024, N: 255, groupK: 32, zpMode: "scalar", withBias: true},
		{name: "Uint4_f16_grp32_largeN4097_1warp", wDT: dtypes.Uint4, xDT: dtypes.Float16, sDT: dtypes.Float16, K: 512, N: 4097, groupK: 32, zpMode: "scalar"},
		{name: "Uint4_bf16_grp32_f16scale_row2", wDT: dtypes.Uint4, xDT: dtypes.BFloat16, sDT: dtypes.Float16, K: 1024, N: 129, groupK: 32, zpMode: "scalar", act: compute.ActivationSilu},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			xF64 := make([]float64, tc.K)
			for i := range xF64 {
				xF64[i] = float64((i*7+3)%17-8) * 0.05
			}
			wBytes := make([]uint8, (tc.N*tc.K)/2)
			for i := range wBytes {
				wBytes[i] = uint8(((i*7 + 3) & 0x0F) | (((i*13 + 5) & 0x0F) << 4))
			}

			var sShape shapes.Shape
			var blockSize int
			switch {
			case tc.groupK == -1:
				sShape = shapes.Make(tc.sDT, 1, 1)
				blockSize = 0
			case tc.groupK == 0:
				sShape = shapes.Make(tc.sDT, tc.N, 1)
				blockSize = tc.K
			default:
				sShape = shapes.Make(tc.sDT, tc.N, tc.K/tc.groupK)
				blockSize = tc.groupK
			}
			sF64 := make([]float64, sShape.Size())
			for i := range sF64 {
				sF64[i] = 0.02 + float64(i%7)*0.005
			}

			var zpShape shapes.Shape
			var zpData []uint8
			switch tc.zpMode {
			case "scalar":
				zpShape = shapes.Make(dtypes.Uint8)
				zpData = []uint8{8}
			case "row":
				zpShape = shapes.Make(dtypes.Uint8, tc.N, 1)
				zpData = make([]uint8, tc.N)
				for i := range zpData {
					zpData[i] = uint8(6 + i%4)
				}
			case "block":
				blk := tc.groupK
				if blk <= 0 {
					blk = 32
				}
				zpShape = shapes.Make(dtypes.Uint8, tc.N, tc.K/blk)
				zpData = make([]uint8, zpShape.Size())
				for i := range zpData {
					zpData[i] = uint8(5 + i%5)
				}
			}

			var biasF64 []float64
			if tc.withBias {
				biasF64 = make([]float64, tc.N)
				for i := range biasF64 {
					biasF64[i] = float64((i*3)%9-4) * 0.05
				}
			}

			// Compute exact CPU float64 reference.
			ref := make([]float64, tc.N)
			for n := 0; n < tc.N; n++ {
				var sum float64
				for k := 0; k < tc.K; k++ {
					b := wBytes[(n*tc.K+k)/2]
					var q int
					if k&1 == 0 {
						q = int(b & 0x0F)
					} else {
						q = int(b >> 4)
					}
					if tc.wDT == dtypes.Int4 && q >= 8 {
						q -= 16
					}
					var ws float64
					switch {
					case tc.groupK == -1:
						ws = sF64[0]
					case tc.groupK == 0:
						ws = sF64[n]
					default:
						ws = sF64[n*(tc.K/tc.groupK)+k/tc.groupK]
					}
					var wz float64
					switch tc.zpMode {
					case "scalar":
						wz = float64(zpData[0])
					case "row":
						wz = float64(zpData[n])
					case "block":
						blk := tc.groupK
						if blk <= 0 {
							blk = 32
						}
						wz = float64(zpData[n*(tc.K/blk)+k/blk])
					}
					sum += xF64[k] * (float64(q) - wz) * ws
				}
				if tc.withBias {
					sum += biasF64[n]
				}
				switch tc.act {
				case compute.ActivationRelu:
					if sum < 0 {
						sum = 0
					}
				case compute.ActivationSilu:
					sum = sum / (1.0 + math.Exp(-sum))
				}
				ref[n] = sum
			}

			sibs := max(1, tc.siblings)
			run := func(b *Backend, quantMatmul bool) [][]float64 {
				bld := b.Builder("lin4_m1_" + tc.name)
				fn := bld.Main()
				px, err := fn.Parameter("x", shapes.Make(tc.xDT, 1, tc.K), nil)
				if err != nil {
					t.Fatalf("Parameter(x): %+v", err)
				}
				pwRaw, err := fn.Parameter("w", shapes.Make(dtypes.Uint8, len(wBytes)), nil)
				if err != nil {
					t.Fatalf("Parameter(w): %+v", err)
				}
				pwBit, err := fn.Bitcast(pwRaw, tc.wDT)
				if err != nil {
					t.Fatalf("Bitcast(w): %+v", err)
				}
				pw, err := fn.Reshape(pwBit, tc.N, tc.K)
				if err != nil {
					t.Fatalf("Reshape(w): %+v", err)
				}
				ps, err := fn.Parameter("s", sShape, nil)
				if err != nil {
					t.Fatalf("Parameter(s): %+v", err)
				}
				var pzp, pbias compute.Value
				if tc.zpMode != "none" {
					pzp, err = fn.Parameter("zp", zpShape, nil)
					if err != nil {
						t.Fatalf("Parameter(zp): %+v", err)
					}
				}
				if tc.withBias {
					pbias, err = fn.Parameter("bias", shapes.Make(tc.xDT, tc.N), nil)
					if err != nil {
						t.Fatalf("Parameter(bias): %+v", err)
					}
				}
				wq := &compute.Quantization{
					Scheme:    compute.QuantLinear,
					Scale:     ps,
					ZeroPoint: pzp,
					BlockAxis: 1,
					BlockSize: blockSize,
				}
				if tc.groupK == -1 && tc.zpMode == "block" {
					wq.BlockSize = 32
				}
				cfg := compute.FusedQuantizedDenseConfig{
					WeightQuantization: wq,
					WeightLayout:       compute.DenseLayoutOutputsInput,
					QuantizedMatmul:    quantMatmul,
					Activation:         compute.ActivationConfig{Type: tc.act},
				}
				outsVals := make([]compute.Value, sibs)
				for s := range sibs {
					outsVals[s], err = fn.FusedQuantizedDense(px, pw, pbias, cfg)
					if err != nil {
						t.Fatalf("FusedQuantizedDense[%d]: %+v", s, err)
					}
				}
				if err := fn.Return(outsVals, nil); err != nil {
					t.Fatalf("Return: %+v", err)
				}
				exec, err := bld.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				bx := mmqBufFromFloat64s(t, b, tc.xDT, xF64, 1, tc.K)
				defer bx.Finalize()
				bw, err := b.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, len(wBytes)))
				if err != nil {
					t.Fatalf("BufferFromFlatData(w): %+v", err)
				}
				defer bw.Finalize()
				bs := mmqBufFromFloat64s(t, b, tc.sDT, sF64, sShape.Dimensions...)
				defer bs.Finalize()
				ins := []compute.Buffer{bx, bw, bs}
				if tc.zpMode != "none" {
					bzp, err := b.BufferFromFlatData(0, zpData, zpShape)
					if err != nil {
						t.Fatalf("BufferFromFlatData(zp): %+v", err)
					}
					defer bzp.Finalize()
					ins = append(ins, bzp)
				}
				if tc.withBias {
					bb := mmqBufFromFloat64s(t, b, tc.xDT, biasF64, tc.N)
					defer bb.Finalize()
					ins = append(ins, bb)
				}

				var res [][]float64
				for range 2 {
					outs, err := exec.Execute(ins, nil, 0)
					if err != nil {
						t.Fatalf("Execute: %+v", err)
					}
					res = make([][]float64, len(outs))
					for i, ob := range outs {
						res[i] = bufferToFloat64s(t, ob)
						_ = ob.Finalize()
					}
				}
				return res
			}

			for _, quantMatmul := range []bool{false, true} {
				b := bFast
				if !quantMatmul {
					b = bRef
				}
				outs := run(b, quantMatmul)
				maxRef := 1.0
				for _, v := range ref {
					if a := math.Abs(v); a > maxRef {
						maxRef = a
					}
				}
				tol := 0.01*maxRef + 0.02
				if quantMatmul {
					tol = 0.03*maxRef + 0.05
				}
				for s, got := range outs {
					for i := range ref {
						diff := math.Abs(got[i] - ref[i])
						if math.IsNaN(got[i]) || math.IsInf(got[i], 0) || diff > tol {
							t.Fatalf("quantMatmul=%v sib=%d idx=%d: got=%v want=%v (diff=%v tol=%v)", quantMatmul, s, i, got[i], ref[i], diff, tol)
						}
					}
				}
			}
		})
	}
}

func TestQuantLinear4BitM1MultiAndSelfSilu(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	const K = 128
	const nQ, nK, nV = 64, 32, 32
	const nGate = 48
	const grp = 32
	numBlks := K / grp

	makeW := func(n, seed int) ([]uint8, []float64) {
		wb := make([]uint8, (n*K)/2)
		for i := range wb {
			wb[i] = uint8(((i*7 + seed) & 0x0F) | (((i*13 + seed + 1) & 0x0F) << 4))
		}
		sc := make([]float64, n*numBlks)
		for i := range sc {
			sc[i] = 0.02 + float64((i+seed)%7)*0.004
		}
		return wb, sc
	}
	wQ, sQ := makeW(nQ, 1)
	wK, sK := makeW(nK, 3)
	wV, sV := makeW(nV, 5)
	wGate, sGate := makeW(nGate, 7)
	wUp, sUp := makeW(nGate, 11)

	cpuLinear4 := func(x []float64, M, N int, wb []uint8, sc []float64) []float64 {
		out := make([]float64, M*N)
		for m := 0; m < M; m++ {
			for n := 0; n < N; n++ {
				var sum float64
				for k := 0; k < K; k++ {
					by := wb[(n*K+k)/2]
					var q int
					if k&1 == 0 {
						q = int(by & 0x0F)
					} else {
						q = int(by >> 4)
					}
					sum += x[m*K+k] * (float64(q) - 8.0) * sc[n*numBlks+k/grp]
				}
				out[m*N+n] = sum
			}
		}
		return out
	}

	// Upload weights/scales as GPU buffers and bind via ConstantFromBuffer (zero-copy shared constant path).
	newBufU8 := func(data []uint8, dims ...int) compute.Buffer {
		buf, err := b.BufferFromFlatData(0, data, shapes.Make(dtypes.Uint8, dims...))
		if err != nil {
			t.Fatalf("BufferFromFlatData(u8): %+v", err)
		}
		t.Cleanup(func() { _ = buf.Finalize() })
		return buf
	}
	newBufF16 := func(data []float64, dims ...int) compute.Buffer {
		buf := mmqBufFromFloat64s(t, b, dtypes.Float16, data, dims...)
		t.Cleanup(func() { _ = buf.Finalize() })
		return buf
	}
	cvWQ, cvSQ := newBufU8(wQ, nQ, numBlks, grp/2), newBufF16(sQ, nQ*numBlks)
	cvWK, cvSK := newBufU8(wK, nK, numBlks, grp/2), newBufF16(sK, nK*numBlks)
	cvWV, cvSV := newBufU8(wV, nV, numBlks, grp/2), newBufF16(sV, nV*numBlks)
	cvWG, cvSG := newBufU8(wGate, nGate, numBlks, grp/2), newBufF16(sGate, nGate*numBlks)
	cvWU, cvSU := newBufU8(wUp, nGate, numBlks, grp/2), newBufF16(sUp, nGate*numBlks)
	cvZP := newBufU8([]uint8{8})

	for _, M := range []int{1, 8} {
		t.Run(fmt.Sprintf("M=%d", M), func(t *testing.T) {
			bld := b.Builder(fmt.Sprintf("lin4_multi_silu_M%d", M))
			fn := bld.Main()
			px, err := fn.Parameter("x", shapes.Make(dtypes.Float16, M, K), nil)
			if err != nil {
				t.Fatalf("Parameter(x): %+v", err)
			}
			pxMLP, err := fn.Parameter("x_mlp", shapes.Make(dtypes.Float16, M, K), nil)
			if err != nil {
				t.Fatalf("Parameter(x_mlp): %+v", err)
			}
			zpVal, err := fn.ConstantFromBuffer(cvZP, false)
			if err != nil {
				t.Fatalf("ConstantFromBuffer(zp): %+v", err)
			}
			buildProj := func(x compute.Value, wBuf, sBuf compute.Buffer, N int) compute.Value {
				wRaw, err := fn.ConstantFromBuffer(wBuf, false)
				if err != nil {
					t.Fatalf("ConstantFromBuffer(w): %+v", err)
				}
				wFlat, err := fn.Reshape(wRaw, N, K/2)
				if err != nil {
					t.Fatalf("Reshape(wFlat): %+v", err)
				}
				wBit, err := fn.Bitcast(wFlat, dtypes.Uint4)
				if err != nil {
					t.Fatalf("Bitcast(w): %+v", err)
				}
				w2D, err := fn.Reshape(wBit, N, K)
				if err != nil {
					t.Fatalf("Reshape(w2D): %+v", err)
				}
				sRaw, err := fn.ConstantFromBuffer(sBuf, false)
				if err != nil {
					t.Fatalf("ConstantFromBuffer(s): %+v", err)
				}
				s2D, err := fn.Reshape(sRaw, N, numBlks)
				if err != nil {
					t.Fatalf("Reshape(s2D): %+v", err)
				}
				out, err := fn.FusedQuantizedDense(x, w2D, nil, compute.FusedQuantizedDenseConfig{
					WeightQuantization: &compute.Quantization{
						Scheme:    compute.QuantLinear,
						Scale:     s2D,
						ZeroPoint: zpVal,
						BlockAxis: 1,
						BlockSize: grp,
					},
					WeightLayout:    compute.DenseLayoutOutputsInput,
					QuantizedMatmul: true,
				})
				if err != nil {
					t.Fatalf("FusedQuantizedDense: %+v", err)
				}
				return out
			}

			outQ := buildProj(px, cvWQ, cvSQ, nQ)
			outK := buildProj(px, cvWK, cvSK, nK)
			outV := buildProj(px, cvWV, cvSV, nV)
			outGate := buildProj(pxMLP, cvWG, cvSG, nGate)
			outUp := buildProj(pxMLP, cvWU, cvSU, nGate)
			// Emit ONNX-style SiLU(gate)*up: Mul(Mul(gate, Sigmoid(gate)), up).
			sigGate, err := fn.FusedActivation(outGate, compute.ActivationConfig{Type: compute.ActivationSigmoid})
			if err != nil {
				t.Fatalf("FusedActivation(Sigmoid): %+v", err)
			}
			siluGate, err := fn.Mul(outGate, sigGate)
			if err != nil {
				t.Fatalf("Mul(gate, sig): %+v", err)
			}
			mlpOut, err := fn.Mul(siluGate, outUp)
			if err != nil {
				t.Fatalf("Mul(silu, up): %+v", err)
			}
			if err := fn.Return([]compute.Value{outQ, outK, outV, mlpOut}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			rawExec, err := bld.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer rawExec.Finalize()
			ce := rawExec.(*Executable)

			// Verify compile-time optimizations:
			// 1. Zero live Bitcast nodes (all folded zero-copy into aliased Constants).
			for id, n := range ce.mainFn.nodes {
				if ce.mainFn.live[id] && n.opType == compute.OpTypeBitcast {
					t.Fatalf("expected Bitcast on constant weight to be folded, found live node %d", id)
				}
			}
			// 2. Two zero-copy IsLinear4Bit FusedMultiDense groups (QKV + gate/up) with zero mergedWeights allocated.
			if len(ce.mainFn.fusedMultiDense) != 2 {
				t.Fatalf("expected 2 FusedMultiDense groups (QKV + gate/up), got %d", len(ce.mainFn.fusedMultiDense))
			}
			for id, spec := range ce.mainFn.fusedMultiDense {
				if !spec.IsLinear4Bit {
					t.Fatalf("FusedMultiDense node %d: expected IsLinear4Bit=true", id)
				}
			}
			if len(ce.mainFn.mergedWeights) != 0 {
				t.Fatalf("expected 0 mergedWeights allocations (zero-copy 4-bit), got %d", len(ce.mainFn.mergedWeights))
			}
			// 3. Self-gated Sigmoid*gate*up collapsed into a single FusedActMul(ActivationSilu).
			siluCount := 0
			for id, act := range ce.mainFn.fusedActMul {
				if ce.mainFn.live[id] && act == compute.ActivationSilu {
					siluCount++
				}
			}
			if siluCount != 1 {
				t.Fatalf("expected 1 collapsed FusedActMul(ActivationSilu), got %d", siluCount)
			}

			x1 := make([]float64, M*K)
			x2 := make([]float64, M*K)
			for i := range x1 {
				x1[i] = float64((i*7+3)%17-8) * 0.05
				x2[i] = float64((i*11+5)%15-7) * 0.05
			}
			bx1 := mmqBufFromFloat64s(t, b, dtypes.Float16, x1, M, K)
			defer bx1.Finalize()
			bx2 := mmqBufFromFloat64s(t, b, dtypes.Float16, x2, M, K)
			defer bx2.Finalize()

			wantQ := cpuLinear4(x1, M, nQ, wQ, sQ)
			wantK := cpuLinear4(x1, M, nK, wK, sK)
			wantV := cpuLinear4(x1, M, nV, wV, sV)
			refGate := cpuLinear4(x2, M, nGate, wGate, sGate)
			refUp := cpuLinear4(x2, M, nGate, wUp, sUp)
			wantMLP := make([]float64, len(refGate))
			for i := range refGate {
				g := refGate[i]
				wantMLP[i] = (g / (1.0 + math.Exp(-g))) * refUp[i]
			}
			wants := [][]float64{wantQ, wantK, wantV, wantMLP}

			for iter := range 2 {
				outs, err := rawExec.Execute([]compute.Buffer{bx1, bx2}, nil, 0)
				if err != nil {
					t.Fatalf("Execute iter %d: %+v", iter, err)
				}
				for oi, ob := range outs {
					got := bufferToFloat64s(t, ob)
					_ = ob.Finalize()
					want := wants[oi]
					maxRef := 1.0
					for _, v := range want {
						if a := math.Abs(v); a > maxRef {
							maxRef = a
						}
					}
					tol := 0.04*maxRef + 0.05
					for i := range want {
						if diff := math.Abs(got[i] - want[i]); math.IsNaN(got[i]) || diff > tol {
							t.Fatalf("iter=%d out=%d idx=%d: got=%v want=%v (diff=%v tol=%v)", iter, oi, i, got[i], want[i], diff, tol)
						}
					}
				}
			}
		})
	}
}

func BenchmarkQuantLinear4BitM1(b *testing.B) {
	bk := newInternalBackendOrSkip(b, "streams=1,graph=true")
	defer bk.Finalize()

	type shapeCase struct {
		name string
		K, N int
	}
	shapesList := []shapeCase{
		{"k_proj_1024x2560", 2560, 1024},
		{"q_proj_4096x2560", 2560, 4096},
		{"o_proj_2560x4096", 4096, 2560},
		{"gate_9728x2560", 2560, 9728},
		{"down_2560x9728", 9728, 2560},
		{"lm_head_151936x2560", 2560, 151936},
	}

	for _, sc := range shapesList {
		for _, quantMatmul := range []bool{true, false} {
			mode := "dp4a"
			if !quantMatmul {
				mode = "fp32"
			}
			b.Run(fmt.Sprintf("%s_%s", sc.name, mode), func(b *testing.B) {
				bld := bk.Builder("bench_" + sc.name)
				fn := bld.Main()
				px, err := fn.Parameter("x", shapes.Make(dtypes.Float16, 1, sc.K), nil)
				if err != nil {
					b.Fatal(err)
				}
				pwRaw, err := fn.Parameter("w", shapes.Make(dtypes.Uint8, (sc.N*sc.K)/2), nil)
				if err != nil {
					b.Fatal(err)
				}
				pwBit, err := fn.Bitcast(pwRaw, dtypes.Uint4)
				if err != nil {
					b.Fatal(err)
				}
				pw, err := fn.Reshape(pwBit, sc.N, sc.K)
				if err != nil {
					b.Fatal(err)
				}
				ps, err := fn.Parameter("s", shapes.Make(dtypes.Float16, sc.N, sc.K/32), nil)
				if err != nil {
					b.Fatal(err)
				}
				pzp, err := fn.Parameter("zp", shapes.Make(dtypes.Uint8), nil)
				if err != nil {
					b.Fatal(err)
				}
				out, err := fn.FusedQuantizedDense(px, pw, nil, compute.FusedQuantizedDenseConfig{
					WeightQuantization: &compute.Quantization{
						Scheme:    compute.QuantLinear,
						Scale:     ps,
						ZeroPoint: pzp,
						BlockAxis: 1,
						BlockSize: 32,
					},
					WeightLayout:    compute.DenseLayoutOutputsInput,
					QuantizedMatmul: quantMatmul,
				})
				if err != nil {
					b.Fatal(err)
				}
				if err := fn.Return([]compute.Value{out}, nil); err != nil {
					b.Fatal(err)
				}
				exec, err := bld.Compile()
				if err != nil {
					b.Fatal(err)
				}
				defer exec.Finalize()

				xF64 := make([]float64, sc.K)
				for i := range xF64 {
					xF64[i] = 0.01 * float64((i%13)-6)
				}
				bx := mmqBufFromFloat64s(b, bk, dtypes.Float16, xF64, 1, sc.K)
				defer bx.Finalize()
				wBytes := make([]uint8, (sc.N*sc.K)/2)
				bw, err := bk.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, len(wBytes)))
				if err != nil {
					b.Fatal(err)
				}
				defer bw.Finalize()
				sF64 := make([]float64, sc.N*(sc.K/32))
				for i := range sF64 {
					sF64[i] = 0.01
				}
				bs := mmqBufFromFloat64s(b, bk, dtypes.Float16, sF64, sc.N, sc.K/32)
				defer bs.Finalize()
				bzp, err := bk.BufferFromFlatData(0, []uint8{8}, shapes.Make(dtypes.Uint8))
				if err != nil {
					b.Fatal(err)
				}
				defer bzp.Finalize()

				ins := []compute.Buffer{bx, bw, bs, bzp}
				// Warmup + graph capture
				for range 5 {
					outs, err := exec.Execute(ins, nil, 0)
					if err != nil {
						b.Fatal(err)
					}
					_ = outs[0].Finalize()
				}

				bytesPerOp := int64((sc.N*sc.K)/2 + sc.N*(sc.K/32)*2)
				b.SetBytes(bytesPerOp)
				b.ResetTimer()
				for range b.N {
					outs, err := exec.Execute(ins, nil, 0)
					if err != nil {
						b.Fatal(err)
					}
					_ = outs[0].Finalize()
				}
			})
		}
	}
}

func BenchmarkQuantLinear4BitM1ColdDRAM(b *testing.B) {
	bk := newInternalBackendOrSkip(b, "streams=1,graph=true")
	defer bk.Finalize()

	type coldCase struct {
		name   string
		K      int
		Ns     []int // >1 triggers FusedMultiDense (quant_linear_4bit_m1_multi)
		layers int
	}
	cases := []coldCase{
		{"QKV_multi_4096_1024_1024x2560", 2560, []int{4096, 1024, 1024}, 36},
		{"o_proj_2560x4096", 4096, []int{2560}, 36},
		{"gate_up_multi_9728_9728x2560", 2560, []int{9728, 9728}, 24},
		{"down_proj_2560x9728", 9728, []int{2560}, 36},
		{"lm_head_151936x2560", 2560, []int{151936}, 2},
	}

	syncGPU := func() {
		if err := bk.devCtx.WithContext(func() error { return bk.api.CtxSynchronize() }); err != nil {
			b.Fatal(err)
		}
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			bld := bk.Builder("cold_" + tc.name)
			fn := bld.Main()
			pxAll, err := fn.Parameter("x_all", shapes.Make(dtypes.Float16, tc.layers, tc.K), nil)
			if err != nil {
				b.Fatal(err)
			}
			czp, err := fn.Constant([]uint8{8})
			if err != nil {
				b.Fatal(err)
			}

			var totalBytes int64
			var scalars []compute.Value
			for l := range tc.layers {
				// Zero-copy axis-0 slice gives each layer a distinct input node ID (preventing
				// cross-layer FuseSiblingDense grouping) with only 1 graph input parameter.
				pxL, err := fn.Slice(pxAll, []int{l, 0}, []int{l + 1, tc.K}, []int{1, 1})
				if err != nil {
					b.Fatal(err)
				}
				for _, N := range tc.Ns {
					wBytes := make([]uint8, (N*tc.K)/2)
					cwRaw, err := fn.Constant(wBytes, len(wBytes))
					if err != nil {
						b.Fatal(err)
					}
					cwBit, err := fn.Bitcast(cwRaw, dtypes.Uint4)
					if err != nil {
						b.Fatal(err)
					}
					cw, err := fn.Reshape(cwBit, N, tc.K)
					if err != nil {
						b.Fatal(err)
					}
					sF64 := make([]float64, N*(tc.K/32))
					for i := range sF64 {
						sF64[i] = 0.01
					}
					cs, err := fn.Constant(floatSliceForDType(dtypes.Float16, sF64), N, tc.K/32)
					if err != nil {
						b.Fatal(err)
					}
					out, err := fn.FusedQuantizedDense(pxL, cw, nil, compute.FusedQuantizedDenseConfig{
						WeightQuantization: &compute.Quantization{
							Scheme:    compute.QuantLinear,
							Scale:     cs,
							ZeroPoint: czp,
							BlockAxis: 1,
							BlockSize: 32,
						},
						WeightLayout:    compute.DenseLayoutOutputsInput,
						QuantizedMatmul: true,
					})
					if err != nil {
						b.Fatal(err)
					}
					// Keep every output live via a zero-copy [1,1] slice concatenated once at the end,
					// so Execute returns 1 small buffer instead of 108 buffers.
					s0, err := fn.Slice(out, []int{0, 0}, []int{1, 1}, []int{1, 1})
					if err != nil {
						b.Fatal(err)
					}
					scalars = append(scalars, s0)
					totalBytes += int64((N*tc.K)/2 + N*(tc.K/32)*2)
				}
			}
			finalOut, err := fn.Concatenate(1, scalars...)
			if err != nil {
				b.Fatal(err)
			}
			if err := fn.Return([]compute.Value{finalOut}, nil); err != nil {
				b.Fatal(err)
			}
			execIface, err := bld.Compile()
			if err != nil {
				b.Fatal(err)
			}
			defer execIface.Finalize()
			exec := execIface.(*Executable)
			if len(tc.Ns) > 1 && len(exec.mainFn.fusedMultiDense) != tc.layers {
				b.Fatalf("expected %d fusedMultiDense groups, got %d", tc.layers, len(exec.mainFn.fusedMultiDense))
			}

			xF64 := make([]float64, tc.layers*tc.K)
			for i := range xF64 {
				xF64[i] = 0.01 * float64((i%13)-6)
			}
			ins := []compute.Buffer{mmqBufFromFloat64s(b, bk, dtypes.Float16, xF64, tc.layers, tc.K)}
			defer ins[0].Finalize()

			// Warm up CUDA Graph capture.
			for range 3 {
				outs, err := exec.Execute(ins, nil, 0)
				if err != nil {
					b.Fatal(err)
				}
				for _, o := range outs {
					_ = o.Finalize()
				}
			}
			syncGPU()

			b.ResetTimer()
			for range b.N {
				outs, err := exec.Execute(ins, nil, 0)
				if err != nil {
					b.Fatal(err)
				}
				for _, o := range outs {
					_ = o.Finalize()
				}
			}
			syncGPU()
			elapsed := b.Elapsed()
			b.StopTimer()
			perLayerUs := float64(elapsed.Nanoseconds()) / (float64(b.N) * float64(tc.layers) * 1000.0)
			gbps := (float64(totalBytes) * float64(b.N)) / float64(elapsed.Nanoseconds())
			b.ReportMetric(perLayerUs, "µs/layer")
			b.ReportMetric(gbps, "GB/s")
		})
	}
}

func BenchmarkGGMLQ4KPrefill(b *testing.B) {
	bk := newInternalBackendOrSkip(b, "streams=1,nograph")
	defer bk.Finalize()
	syncGPU := func() {
		if err := bk.devCtx.WithContext(func() error { return bk.api.CtxSynchronize() }); err != nil {
			b.Fatal(err)
		}
	}
	type shapeCase struct {
		name    string
		M, K, N int
	}
	cases := []shapeCase{
		{"M1024_gate_up_39936x6656", 1024, 6656, 39936},
		{"M1024_down_6656x19968", 1024, 19968, 6656},
		{"M1024_qkvg_8704x6656", 1024, 6656, 8704},
		{"M1024_o_6656x4096", 1024, 4096, 6656},
		{"M288_gate_up_39936x6656", 288, 6656, 39936},
		{"M288_down_6656x19968", 288, 19968, 6656},
		{"M288_qkvg_8704x6656", 288, 6656, 8704},
	}
	for _, sc := range cases {
		for _, qm := range []bool{true, false} {
			mode := "mmq"
			if !qm {
				mode = "dequant_bf16_cublas"
			}
			b.Run(fmt.Sprintf("%s_%s", sc.name, mode), func(b *testing.B) {
				bpr := (sc.K / compute.GGMLQ4_K.ValuesPerBlock()) * compute.GGMLQ4_K.BytesPerBlock()
				bld := bk.Builder("bench_q4k_" + sc.name)
				fn := bld.Main()
				px, err := fn.Parameter("x", shapes.Make(dtypes.Float32, sc.M, sc.K), nil)
				if err != nil {
					b.Fatal(err)
				}
				pw, err := fn.Parameter("w", shapes.Make(dtypes.Uint8, sc.N, bpr), nil)
				if err != nil {
					b.Fatal(err)
				}
				y, err := fn.FusedQuantizedDense(px, pw, nil, compute.FusedQuantizedDenseConfig{
					WeightLayout:       compute.DenseLayoutOutputsInput,
					WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: compute.GGMLQ4_K},
					QuantizedMatmul:    qm,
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

				xF32 := make([]float32, sc.M*sc.K)
				for i := range xF32 {
					xF32[i] = float32((i%13)-6) * 0.02
				}
				bx, err := bk.BufferFromFlatData(0, xF32, shapes.Make(dtypes.Float32, sc.M, sc.K))
				if err != nil {
					b.Fatal(err)
				}
				defer bx.Finalize()
				wBytes := make([]uint8, sc.N*bpr)
				bw, err := bk.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, sc.N, bpr))
				if err != nil {
					b.Fatal(err)
				}
				defer bw.Finalize()
				ins := []compute.Buffer{bx, bw}
				for range 3 {
					outs, err := exec.Execute(ins, nil, 0)
					if err != nil {
						b.Fatal(err)
					}
					_ = outs[0].Finalize()
				}
				syncGPU()

				flops := 2.0 * float64(sc.M) * float64(sc.K) * float64(sc.N)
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

func BenchmarkGGMLQ4KM1ColdDRAM(b *testing.B) {
	bk := newInternalBackendOrSkip(b, "streams=1,graph=true")
	defer bk.Finalize()
	syncGPU := func() {
		if err := bk.devCtx.WithContext(func() error { return bk.api.CtxSynchronize() }); err != nil {
			b.Fatal(err)
		}
	}
	type coldCase struct {
		name   string
		K      int
		Ns     []int
		gated  bool
		layers int
	}
	cases := []coldCase{
		{"qkvg_multi_8704x6656", 6656, []int{4096, 256, 256, 4096}, false, 16},
		{"attn_o_6656x4096", 4096, []int{6656}, false, 32},
		{"ffn_gated_19968x6656", 6656, []int{19968, 19968}, true, 4},
		{"ffn_down_6656x19968", 19968, []int{6656}, false, 8},
		{"lm_head_202048x6656", 6656, []int{202048}, false, 1},
	}
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			bpr := (tc.K / compute.GGMLQ4_K.ValuesPerBlock()) * compute.GGMLQ4_K.BytesPerBlock()
			bld := bk.Builder("cold_q4k_" + tc.name)
			fn := bld.Main()
			pxAll, err := fn.Parameter("x_all", shapes.Make(dtypes.Float32, tc.layers, tc.K), nil)
			if err != nil {
				b.Fatal(err)
			}
			var totalBytes int64
			var scalars []compute.Value
			for l := range tc.layers {
				pxL, err := fn.Slice(pxAll, []int{l, 0}, []int{l + 1, tc.K}, []int{1, 1})
				if err != nil {
					b.Fatal(err)
				}
				var outs []compute.Value
				for _, N := range tc.Ns {
					wBytes := make([]uint8, N*bpr)
					cw, err := fn.Constant(wBytes, N, bpr)
					if err != nil {
						b.Fatal(err)
					}
					y, err := fn.FusedQuantizedDense(pxL, cw, nil, compute.FusedQuantizedDenseConfig{
						WeightLayout:       compute.DenseLayoutOutputsInput,
						WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: compute.GGMLQ4_K},
						QuantizedMatmul:    true,
					})
					if err != nil {
						b.Fatal(err)
					}
					outs = append(outs, y)
					totalBytes += int64(N * bpr)
				}
				if tc.gated {
					act, err := fn.FusedActivation(outs[0], compute.ActivationConfig{Type: compute.ActivationSilu})
					if err != nil {
						b.Fatal(err)
					}
					mul, err := fn.Mul(act, outs[1])
					if err != nil {
						b.Fatal(err)
					}
					s0, err := fn.Slice(mul, []int{0, 0}, []int{1, 1}, []int{1, 1})
					if err != nil {
						b.Fatal(err)
					}
					scalars = append(scalars, s0)
				} else {
					for _, y := range outs {
						s0, err := fn.Slice(y, []int{0, 0}, []int{1, 1}, []int{1, 1})
						if err != nil {
							b.Fatal(err)
						}
						scalars = append(scalars, s0)
					}
				}
			}
			finalOut, err := fn.Concatenate(1, scalars...)
			if err != nil {
				b.Fatal(err)
			}
			if err := fn.Return([]compute.Value{finalOut}, nil); err != nil {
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
				for _, o := range outs {
					_ = o.Finalize()
				}
			}
			syncGPU()

			b.ResetTimer()
			for range b.N {
				outs, err := exec.Execute(ins, nil, 0)
				if err != nil {
					b.Fatal(err)
				}
				for _, o := range outs {
					_ = o.Finalize()
				}
			}
			syncGPU()
			elapsed := b.Elapsed()
			b.StopTimer()
			perLayerUs := float64(elapsed.Nanoseconds()) / (float64(b.N) * float64(tc.layers) * 1000.0)
			gbps := (float64(totalBytes) * float64(b.N)) / float64(elapsed.Nanoseconds())
			b.ReportMetric(perLayerUs, "µs/layer")
			b.ReportMetric(gbps, "GB/s")
		})
	}
}

func BenchmarkDecodeNonGEMVComponents(b *testing.B) {
	bk := newInternalBackendOrSkip(b, "streams=1,graph=true")
	defer bk.Finalize()
	syncGPU := func() {
		if err := bk.devCtx.WithContext(func() error { return bk.api.CtxSynchronize() }); err != nil {
			b.Fatal(err)
		}
	}

	b.Run("RMSNorm_1x6656_x209", func(b *testing.B) {
		bld := bk.Builder("bench_rmsnorm_6656")
		fn := bld.Main()
		px, _ := fn.Parameter("x", shapes.Make(dtypes.Float32, 1, 6656), nil)
		pg, _ := fn.Parameter("g", shapes.Make(dtypes.Float32, 6656), nil)
		cur := px
		for range 209 {
			var err error
			cur, err = fn.FusedLayerNorm(cur, pg, nil, compute.FusedLayerNormConfig{
				Axes:    []int{1},
				Epsilon: 1e-6,
				RMSNorm: true,
			})
			if err != nil {
				b.Fatal(err)
			}
		}
		_ = fn.Return([]compute.Value{cur}, nil)
		exec, err := bld.Compile()
		if err != nil {
			b.Fatal(err)
		}
		defer exec.Finalize()
		xF := make([]float32, 6656)
		gF := make([]float32, 6656)
		for i := range xF {
			xF[i] = 0.1
			gF[i] = 1.0
		}
		bx, _ := bk.BufferFromFlatData(0, xF, shapes.Make(dtypes.Float32, 1, 6656))
		bg, _ := bk.BufferFromFlatData(0, gF, shapes.Make(dtypes.Float32, 6656))
		defer bx.Finalize()
		defer bg.Finalize()
		ins := []compute.Buffer{bx, bg}
		for range 5 {
			outs, _ := exec.Execute(ins, nil, 0)
			_ = outs[0].Finalize()
		}
		syncGPU()
		b.ResetTimer()
		for range b.N {
			outs, _ := exec.Execute(ins, nil, 0)
			_ = outs[0].Finalize()
		}
		syncGPU()
		elapsed := b.Elapsed()
		b.StopTimer()
		b.ReportMetric(float64(elapsed.Nanoseconds())/(float64(b.N)*1000.0), "µs/209ops")
		b.ReportMetric(float64(elapsed.Nanoseconds())/(float64(b.N)*209.0*1000.0), "µs/op")
	})

	for _, effKV := range []int32{300, 1024} {
		b.Run(fmt.Sprintf("SDPA_GQA32x2_kv2048_eff%d_x52", effKV), func(b *testing.B) {
			bld := bk.Builder("bench_sdpa")
			fn := bld.Main()
			pq, _ := fn.Parameter("q", shapes.Make(dtypes.Float32, 1, 1, 32, 128), nil)
			pk, _ := fn.Parameter("k", shapes.Make(dtypes.Float32, 1, 2048, 2, 128), nil)
			pv, _ := fn.Parameter("v", shapes.Make(dtypes.Float32, 1, 2048, 2, 128), nil)
			pkvl, _ := fn.Parameter("kvlen", shapes.Make(dtypes.Int32, 1), nil)
			pql, _ := fn.Parameter("qlen", shapes.Make(dtypes.Int32, 1), nil)
			var acc compute.Value
			for i := range 52 {
				out, _, err := fn.FusedScaledDotProductAttention(pq, pk, pv, compute.AttentionAxesLayoutBSHD, &compute.ScaledDotProductAttentionConfig{
					Scale:          1.0 / math.Sqrt(128.0),
					QuerySeqLen:    pql,
					KeyValueSeqLen: pkvl,
				})
				if err != nil {
					b.Fatal(err)
				}
				if i == 0 {
					acc = out
				} else {
					acc, _ = fn.Add(acc, out)
				}
			}
			_ = fn.Return([]compute.Value{acc}, nil)
			exec, err := bld.Compile()
			if err != nil {
				b.Fatal(err)
			}
			defer exec.Finalize()
			bq, _ := bk.BufferFromFlatData(0, make([]float32, 32*128), shapes.Make(dtypes.Float32, 1, 1, 32, 128))
			bkB, _ := bk.BufferFromFlatData(0, make([]float32, 2048*2*128), shapes.Make(dtypes.Float32, 1, 2048, 2, 128))
			bvB, _ := bk.BufferFromFlatData(0, make([]float32, 2048*2*128), shapes.Make(dtypes.Float32, 1, 2048, 2, 128))
			blB, _ := bk.BufferFromFlatData(0, []int32{effKV}, shapes.Make(dtypes.Int32, 1))
			bqL, _ := bk.BufferFromFlatData(0, []int32{1}, shapes.Make(dtypes.Int32, 1))
			defer bq.Finalize()
			defer bkB.Finalize()
			defer bvB.Finalize()
			defer blB.Finalize()
			defer bqL.Finalize()
			ins := []compute.Buffer{bq, bkB, bvB, blB, bqL}
			for range 5 {
				outs, _ := exec.Execute(ins, nil, 0)
				_ = outs[0].Finalize()
			}
			syncGPU()
			b.ResetTimer()
			for range b.N {
				outs, _ := exec.Execute(ins, nil, 0)
				_ = outs[0].Finalize()
			}
			syncGPU()
			elapsed := b.Elapsed()
			b.StopTimer()
			b.ReportMetric(float64(elapsed.Nanoseconds())/(float64(b.N)*1000.0), "µs/52ops")
			b.ReportMetric(float64(elapsed.Nanoseconds())/(float64(b.N)*52.0*1000.0), "µs/op")
		})
	}
}
