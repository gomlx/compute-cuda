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

func mmqBufFromFloat64s(t *testing.T, b *Backend, dt dtypes.DType, vals []float64, dims ...int) compute.Buffer {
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
