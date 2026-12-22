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

func TestLinearNF4LargeMDequantGemm(t *testing.T) {
	bFast := newInternalBackendOrSkip(t, "streams=1,notf32,graph=true")
	defer bFast.Finalize()
	bRef := newInternalBackendOrSkip(t, "streams=1,notf32,nograph")
	defer bRef.Finalize()

	type testCase struct {
		name      string
		scheme    compute.QuantizationScheme
		wDType    dtypes.DType // logical weight dtype (Uint8/Int8/Uint4/Int4)
		packed4   bool         // pack 2x 4-bit nibbles per Uint8 byte
		dt        dtypes.DType // float x & out dtype
		layout    compute.DenseLayout
		blockAxis int
		blockSize int
		withZP    bool
		withBias  bool
		act       compute.ActivationType
		M, K, N   int
	}

	cases := []testCase{
		{
			name: "u4_packed_f32_kn_block32_zp_bias_gelu",
			scheme: compute.QuantLinear, wDType: dtypes.Uint4, packed4: true,
			dt: dtypes.Float32, layout: compute.DenseLayoutInputOutputs,
			blockAxis: 0, blockSize: 32, withZP: true, withBias: true, act: compute.ActivationGeluApproximate,
			M: 24, K: 64, N: 48,
		},
		{
			name: "i4_packed_f16_nk_block32_bias_relu",
			scheme: compute.QuantLinear, wDType: dtypes.Int4, packed4: true,
			dt: dtypes.Float16, layout: compute.DenseLayoutOutputsInput,
			blockAxis: 1, blockSize: 32, withZP: false, withBias: true, act: compute.ActivationRelu,
			M: 16, K: 64, N: 40,
		},
		{
			name: "i8_bf16_nk_percol_bias_leaky",
			scheme: compute.QuantLinear, wDType: dtypes.Int8,
			dt: dtypes.BFloat16, layout: compute.DenseLayoutOutputsInput,
			blockAxis: 1, blockSize: 64, withZP: true, withBias: true, act: compute.ActivationLeakyRelu,
			M: 12, K: 64, N: 36,
		},
		{
			name: "nf4_packed_f32_nk_block32_bias_gelu",
			scheme: compute.QuantNF4, wDType: dtypes.Uint4, packed4: true,
			dt: dtypes.Float32, layout: compute.DenseLayoutOutputsInput,
			blockAxis: 1, blockSize: 32, withZP: false, withBias: true, act: compute.ActivationGelu,
			M: 20, K: 64, N: 44,
		},
		{
			name: "nf4_packed_f16_kn_block32",
			scheme: compute.QuantNF4, wDType: dtypes.Uint4, packed4: true,
			dt: dtypes.Float16, layout: compute.DenseLayoutInputOutputs,
			blockAxis: 0, blockSize: 32, withZP: false, withBias: false, act: compute.ActivationNone,
			M: 16, K: 64, N: 32,
		},
		{
			name: "fp4_packed_f32_nk_block16_bias_silu",
			scheme: compute.QuantFP4, wDType: dtypes.Uint4, packed4: true,
			dt: dtypes.Float32, layout: compute.DenseLayoutOutputsInput,
			blockAxis: 1, blockSize: 16, withZP: false, withBias: true, act: compute.ActivationSilu,
			M: 20, K: 64, N: 44,
		},
		{
			name: "fp4_packed_bf16_nk_block16_bias_gelu",
			scheme: compute.QuantFP4, wDType: dtypes.Uint4, packed4: true,
			dt: dtypes.BFloat16, layout: compute.DenseLayoutOutputsInput,
			blockAxis: 1, blockSize: 16, withZP: false, withBias: true, act: compute.ActivationGelu,
			M: 16, K: 64, N: 48,
		},
		{
			name: "fp4_packed_f16_kn_block32",
			scheme: compute.QuantFP4, wDType: dtypes.Uint4, packed4: true,
			dt: dtypes.Float16, layout: compute.DenseLayoutInputOutputs,
			blockAxis: 0, blockSize: 32, withZP: false, withBias: false, act: compute.ActivationNone,
			M: 16, K: 64, N: 32,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			xF64 := make([]float64, tc.M*tc.K)
			for i := range xF64 {
				xF64[i] = float64((i*7+5)%17-8) * 0.05
			}
			rows, cols := tc.K, tc.N
			if tc.layout == compute.DenseLayoutOutputsInput {
				rows, cols = tc.N, tc.K
			}

			// Build deterministic weight bytes.
			var wShape shapes.Shape
			var wData any
			if tc.packed4 {
				wBytes := make([]uint8, (rows*cols)/2)
				for i := range wBytes {
					lo := uint8((i*3 + 1) & 0x0F)
					hi := uint8((i*5 + 7) & 0x0F)
					wBytes[i] = lo | (hi << 4)
				}
				if tc.layout == compute.DenseLayoutOutputsInput {
					wShape = shapes.Make(dtypes.Uint8, tc.N, tc.K/2)
				} else {
					wShape = shapes.Make(dtypes.Uint8, tc.K, tc.N/2)
				}
				wData = wBytes
			} else {
				wVals := make([]int8, rows*cols)
				for i := range wVals {
					wVals[i] = int8((i*11+3)%31 - 15)
				}
				wShape = shapes.Make(dtypes.Int8, rows, cols)
				wData = wVals
			}

			scaleRows, scaleCols := rows, cols
			if tc.blockAxis == 0 {
				scaleRows = rows / tc.blockSize
			} else {
				scaleCols = cols / tc.blockSize
			}
			wsF64 := make([]float64, scaleRows*scaleCols)
			for i := range wsF64 {
				wsF64[i] = 0.02 + float64((i*3+1)%7)*0.006
			}
			var wzF64 []float64
			if tc.withZP {
				wzF64 = make([]float64, scaleRows*scaleCols)
				for i := range wzF64 {
					wzF64[i] = float64((i*5)%7 - 3)
				}
			}
			var biasF64 []float64
			if tc.withBias {
				biasF64 = make([]float64, tc.N)
				for i := range biasF64 {
					biasF64[i] = float64((i*7+2)%13-6) * 0.04
				}
			}

			buildAndRun := func(b *Backend, M int, xSlice []float64, replay bool) []float64 {
				bldr := b.Builder("qd_" + tc.name)
				fn := bldr.Main()
				px, _ := fn.Parameter("x", shapes.Make(tc.dt, M, tc.K), nil)
				pw, _ := fn.Parameter("w", wShape, nil)
				pws, _ := fn.Parameter("ws", shapes.Make(tc.dt, scaleRows, scaleCols), nil)
				var pwz, pb compute.Value
				if tc.withZP {
					pwz, _ = fn.Parameter("wz", shapes.Make(tc.dt, scaleRows, scaleCols), nil)
				}
				if tc.withBias {
					pb, _ = fn.Parameter("b", shapes.Make(tc.dt, tc.N), nil)
				}
				wQuant := &compute.Quantization{
					Scheme:    tc.scheme,
					Scale:     pws,
					ZeroPoint: pwz,
					BlockAxis: tc.blockAxis,
					BlockSize: tc.blockSize,
				}
				if tc.packed4 {
					wQuant.PackedDType = tc.wDType
				}
				y, err := fn.FusedQuantizedDense(px, pw, pb, compute.FusedQuantizedDenseConfig{
					WeightLayout:       tc.layout,
					WeightQuantization: wQuant,
					Activation:         compute.ActivationConfig{Type: tc.act},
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

				bx := mmqBufFromFloat64s(t, b, tc.dt, xSlice, M, tc.K)
				defer bx.Finalize()
				bw, err := b.BufferFromFlatData(0, wData, wShape)
				if err != nil {
					t.Fatalf("w buffer: %+v", err)
				}
				defer bw.Finalize()
				bws := mmqBufFromFloat64s(t, b, tc.dt, wsF64, scaleRows, scaleCols)
				defer bws.Finalize()
				args := []compute.Buffer{bx, bw, bws}
				if tc.withZP {
					bwz := mmqBufFromFloat64s(t, b, tc.dt, wzF64, scaleRows, scaleCols)
					defer bwz.Finalize()
					args = append(args, bwz)
				}
				if tc.withBias {
					bb := mmqBufFromFloat64s(t, b, tc.dt, biasF64, tc.N)
					defer bb.Finalize()
					args = append(args, bb)
				}
				outs, err := exec.Execute(args, nil, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				if replay {
					outs[0].Finalize()
					outs, err = exec.Execute(args, nil, 0)
					if err != nil {
						t.Fatalf("Execute replay: %+v", err)
					}
				}
				defer outs[0].Finalize()
				return bufferToFloat64s(t, outs[0])
			}

			// Reference: run M=1 row-by-row through the scalar kernel (M < 8).
			ref := make([]float64, tc.M*tc.N)
			for m := range tc.M {
				row := buildAndRun(bRef, 1, xF64[m*tc.K:(m+1)*tc.K], false)
				copy(ref[m*tc.N:(m+1)*tc.N], row)
			}

			// Fast path: M >= 8 with CUDA Graph capture + replay.
			got := buildAndRun(bFast, tc.M, xF64, true)
			tol := 1e-4
			if tc.dt == dtypes.Float16 {
				tol = 5e-3
			} else if tc.dt == dtypes.BFloat16 {
				tol = 3e-2
			}
			maxDiff := 0.0
			for i := range ref {
				d := math.Abs(got[i] - ref[i])
				if d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > tol {
				t.Errorf("%s: maxDiff=%g > tol=%g (got[:4]=%v ref[:4]=%v)", tc.name, maxDiff, tol, got[:4], ref[:4])
			}
		})
	}
}

func TestPreQuantizedXLargeMDequantGemm(t *testing.T) {
	bFast := newInternalBackendOrSkip(t, "streams=1,notf32,graph=true")
	defer bFast.Finalize()
	bRef := newInternalBackendOrSkip(t, "streams=1,notf32,nograph")
	defer bRef.Finalize()

	type testCase struct {
		name     string
		xDType   dtypes.DType
		wDType   dtypes.DType
		layout   compute.DenseLayout
		perRowX  bool
		withXZP  bool
		withWZP  bool
		withBias bool
		act      compute.ActivationType
		M, K, N  int
	}
	cases := []testCase{
		{
			name: "u8_i8_kn_scalar_xzp_wzp_bias",
			xDType: dtypes.Uint8, wDType: dtypes.Int8, layout: compute.DenseLayoutInputOutputs,
			perRowX: false, withXZP: true, withWZP: true, withBias: true, act: compute.ActivationNone,
			M: 20, K: 64, N: 48,
		},
		{
			name: "i8_u8_nk_perrow_wzp_bias_relu",
			xDType: dtypes.Int8, wDType: dtypes.Uint8, layout: compute.DenseLayoutOutputsInput,
			perRowX: true, withXZP: false, withWZP: true, withBias: true, act: compute.ActivationRelu,
			M: 16, K: 48, N: 36,
		},
		{
			name: "u8_u8_kn_perrow_xzp_bias_gelu",
			xDType: dtypes.Uint8, wDType: dtypes.Uint8, layout: compute.DenseLayoutInputOutputs,
			perRowX: true, withXZP: true, withWZP: false, withBias: true, act: compute.ActivationGeluApproximate,
			M: 12, K: 64, N: 40,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rows, cols := tc.K, tc.N
			if tc.layout == compute.DenseLayoutOutputsInput {
				rows, cols = tc.N, tc.K
			}

			var xU8 []uint8
			var xI8 []int8
			if tc.xDType == dtypes.Uint8 {
				xU8 = make([]uint8, tc.M*tc.K)
				for i := range xU8 {
					xU8[i] = uint8((i*13 + 7) % 251)
				}
			} else {
				xI8 = make([]int8, tc.M*tc.K)
				for i := range xI8 {
					xI8[i] = int8((i*13+7)%201 - 100)
				}
			}

			var wData any
			if tc.wDType == dtypes.Int8 {
				w := make([]int8, rows*cols)
				for i := range w {
					w[i] = int8((i*17+3)%181 - 90)
				}
				wData = w
			} else {
				w := make([]uint8, rows*cols)
				for i := range w {
					w[i] = uint8((i*17 + 3) % 241)
				}
				wData = w
			}

			xsLen := 1
			if tc.perRowX {
				xsLen = tc.M
			}
			xsVals := make([]float32, xsLen)
			for i := range xsVals {
				xsVals[i] = 0.005 + float32(i%5)*0.001
			}
			xzpU8 := make([]uint8, xsLen)
			xzpI8 := make([]int8, xsLen)
			for i := range xsLen {
				xzpU8[i] = uint8(120 + i%11)
				xzpI8[i] = int8(-5 + i%9)
			}

			wsVals := make([]float32, tc.N)
			wzpI8 := make([]int8, tc.N)
			wzpU8 := make([]uint8, tc.N)
			for i := range tc.N {
				wsVals[i] = 0.004 + float32(i%7)*0.001
				wzpI8[i] = int8((i % 5) - 2)
				wzpU8[i] = uint8(115 + i%13)
			}
			biasVals := make([]float32, tc.N)
			for i := range tc.N {
				biasVals[i] = float32((i*5+1)%11-5) * 0.03
			}

			wsShape := shapes.Make(dtypes.Float32, 1, tc.N)
			wzpShape := shapes.Make(tc.wDType, 1, tc.N)
			if tc.layout == compute.DenseLayoutOutputsInput {
				wsShape = shapes.Make(dtypes.Float32, tc.N, 1)
				wzpShape = shapes.Make(tc.wDType, tc.N, 1)
			}

			run := func(b *Backend, M, rowOffset int, replay bool) []float64 {
				bldr := b.Builder(fmt.Sprintf("preq_%s_%d", tc.name, M))
				fn := bldr.Main()
				px, _ := fn.Parameter("x", shapes.Make(tc.xDType, M, tc.K), nil)
				pw, _ := fn.Parameter("w", shapes.Make(tc.wDType, rows, cols), nil)
				pws, _ := fn.Parameter("ws", wsShape, nil)
				var pwz, pxs, pxz, pb compute.Value
				if tc.withWZP {
					pwz, _ = fn.Parameter("wz", wzpShape, nil)
				}
				xsShape := shapes.Make(dtypes.Float32)
				xzShape := shapes.Make(tc.xDType)
				if tc.perRowX {
					xsShape = shapes.Make(dtypes.Float32, M, 1)
					xzShape = shapes.Make(tc.xDType, M, 1)
				}
				pxs, _ = fn.Parameter("xs", xsShape, nil)
				if tc.withXZP {
					pxz, _ = fn.Parameter("xz", xzShape, nil)
				}
				if tc.withBias {
					pb, _ = fn.Parameter("b", shapes.Make(dtypes.Float32, tc.N), nil)
				}
				y, err := fn.FusedQuantizedDense(px, pw, pb, compute.FusedQuantizedDenseConfig{
					WeightLayout: tc.layout,
					WeightQuantization: &compute.Quantization{
						Scheme:    compute.QuantLinear,
						Scale:     pws,
						ZeroPoint: pwz,
					},
					XQuantization: &compute.Quantization{
						Scheme:    compute.QuantLinear,
						Scale:     pxs,
						ZeroPoint: pxz,
					},
					Activation: compute.ActivationConfig{Type: tc.act},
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

				var bx compute.Buffer
				if tc.xDType == dtypes.Uint8 {
					bx, err = b.BufferFromFlatData(0, xU8[rowOffset*tc.K:(rowOffset+M)*tc.K], shapes.Make(dtypes.Uint8, M, tc.K))
				} else {
					bx, err = b.BufferFromFlatData(0, xI8[rowOffset*tc.K:(rowOffset+M)*tc.K], shapes.Make(dtypes.Int8, M, tc.K))
				}
				if err != nil {
					t.Fatalf("bx: %+v", err)
				}
				defer bx.Finalize()
				bw, _ := b.BufferFromFlatData(0, wData, shapes.Make(tc.wDType, rows, cols))
				defer bw.Finalize()
				bws, _ := b.BufferFromFlatData(0, wsVals, wsShape)
				defer bws.Finalize()
				args := []compute.Buffer{bx, bw, bws}
				if tc.withWZP {
					var bwz compute.Buffer
					if tc.wDType == dtypes.Int8 {
						bwz, _ = b.BufferFromFlatData(0, wzpI8, wzpShape)
					} else {
						bwz, _ = b.BufferFromFlatData(0, wzpU8, wzpShape)
					}
					defer bwz.Finalize()
					args = append(args, bwz)
				}
				var bxs compute.Buffer
				if tc.perRowX {
					bxs, _ = b.BufferFromFlatData(0, xsVals[rowOffset:rowOffset+M], xsShape)
				} else {
					bxs, _ = b.BufferFromFlatData(0, xsVals[:1], xsShape)
				}
				defer bxs.Finalize()
				args = append(args, bxs)
				if tc.withXZP {
					var bxz compute.Buffer
					if tc.xDType == dtypes.Uint8 {
						if tc.perRowX {
							bxz, _ = b.BufferFromFlatData(0, xzpU8[rowOffset:rowOffset+M], xzShape)
						} else {
							bxz, _ = b.BufferFromFlatData(0, xzpU8[:1], xzShape)
						}
					} else {
						if tc.perRowX {
							bxz, _ = b.BufferFromFlatData(0, xzpI8[rowOffset:rowOffset+M], xzShape)
						} else {
							bxz, _ = b.BufferFromFlatData(0, xzpI8[:1], xzShape)
						}
					}
					defer bxz.Finalize()
					args = append(args, bxz)
				}
				if tc.withBias {
					bb, _ := b.BufferFromFlatData(0, biasVals, shapes.Make(dtypes.Float32, tc.N))
					defer bb.Finalize()
					args = append(args, bb)
				}

				outs, err := exec.Execute(args, nil, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				if replay {
					outs[0].Finalize()
					outs, err = exec.Execute(args, nil, 0)
					if err != nil {
						t.Fatalf("Execute replay: %+v", err)
					}
				}
				defer outs[0].Finalize()
				return bufferToFloat64s(t, outs[0])
			}

			ref := make([]float64, tc.M*tc.N)
			for m := range tc.M {
				row := run(bRef, 1, m, false)
				copy(ref[m*tc.N:(m+1)*tc.N], row)
			}
			got := run(bFast, tc.M, 0, true)
			maxDiff := 0.0
			for i := range ref {
				d := math.Abs(got[i] - ref[i])
				if d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > 1e-4 {
				t.Errorf("%s: maxDiff=%g > 1e-4 (got[:4]=%v ref[:4]=%v)", tc.name, maxDiff, got[:4], ref[:4])
			}
		})
	}
}

// TestQuantDequantPrefetchMultiLayerCUDAGraph verifies the double-buffered CUDA Graph
// weight-dequantization prefetcher (quantDequantPrefetcher) across a 5-layer stacked
// FusedQuantizedDense network (wrapping around the 2-slot ring multiple times) against
// eager cuda:nograph execution.
func TestQuantDequantPrefetchMultiLayerCUDAGraph(t *testing.T) {
	bGraph, err := New("notf32")
	if err != nil {
		t.Skipf("CUDA backend unavailable: %v", err)
	}
	defer bGraph.Finalize()

	bEager, err := New("notf32,nograph")
	if err != nil {
		t.Fatalf("New(notf32,nograph): %v", err)
	}
	defer bEager.Finalize()

	const (
		numLayers = 5
		M         = 32
		D         = 64
		blk       = 32
	)

	build := func(b compute.Backend, dt dtypes.DType) (compute.Executable, []compute.Buffer) {
		builder := b.Builder("quant_prefetch_" + dt.String())
		f := builder.Main()
		x, _ := f.Parameter("x", shapes.Make(dt, M, D), nil)
		var bufs []compute.Buffer
		makeF := func(seed, n int, scale float64) []float64 {
			v := make([]float64, n)
			for i := range v {
				v[i] = float64(((i*17+seed)%19)-9) * scale
			}
			return v
		}
		bufs = append(bufs, makeTypedConvBuf(t, b, dt, makeF(1, M*D, 0.05), M, D))

		cur := x
		for layer := range numLayers {
			pw, _ := f.Parameter("w", shapes.Make(dtypes.Uint8, D, D/2), nil)
			ps, _ := f.Parameter("ws", shapes.Make(dt, D, D/blk), nil)
			pzp, _ := f.Parameter("wzp", shapes.Make(dtypes.Uint8, D, D/blk), nil)
			pb, _ := f.Parameter("b", shapes.Make(dt, D), nil)

			wPacked := make([]uint8, D*(D/2))
			for i := range wPacked {
				lo := uint8((i*7 + layer*3) % 16)
				hi := uint8((i*11 + layer*5 + 1) % 16)
				wPacked[i] = lo | (hi << 4)
			}
			bw, err := b.BufferFromFlatData(0, wPacked, shapes.Make(dtypes.Uint8, D, D/2))
			if err != nil {
				t.Fatalf("BufferFromFlatData w: %+v", err)
			}
			bs := makeTypedConvBuf(t, b, dt, makeF(10+layer, D*(D/blk), 0.02), D, D/blk)
			zpData := make([]uint8, D*(D/blk))
			for i := range zpData {
				zpData[i] = uint8(6 + (i+layer)%4)
			}
			bzp, err := b.BufferFromFlatData(0, zpData, shapes.Make(dtypes.Uint8, D, D/blk))
			if err != nil {
				t.Fatalf("BufferFromFlatData zp: %+v", err)
			}
			bb := makeTypedConvBuf(t, b, dt, makeF(30+layer, D, 0.03), D)
			bufs = append(bufs, bw, bs, bzp, bb)

			qCfg := &compute.Quantization{
				Scheme:      compute.QuantLinear,
				Scale:       ps,
				ZeroPoint:   pzp,
				BlockAxis:   1,
				BlockSize:   blk,
				PackedDType: dtypes.Uint4,
			}
			act := compute.ActivationGelu
			if layer == numLayers-1 {
				act = compute.ActivationNone
			}
			y, err := f.FusedQuantizedDense(cur, pw, pb, compute.FusedQuantizedDenseConfig{
				WeightLayout:       compute.DenseLayoutOutputsInput,
				WeightQuantization: qCfg,
				Activation:         compute.ActivationConfig{Type: act},
			})
			if err != nil {
				t.Fatalf("layer %d FusedQuantizedDense: %+v", layer, err)
			}
			// Add residual on even layers to exercise cuBLASLt beta=1.0 + prefetch ring.
			if layer%2 == 1 {
				y, err = f.Add(y, cur)
				if err != nil {
					t.Fatalf("layer %d Add residual: %+v", layer, err)
				}
			}
			cur = y
		}
		if err := f.Return([]compute.Value{cur}, nil); err != nil {
			t.Fatalf("Return: %+v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		return exec, bufs
	}

	for _, dt := range []dtypes.DType{dtypes.Float16, dtypes.Float32} {
		t.Run(dt.String(), func(t *testing.T) {
			execG, bufsG := build(bGraph, dt)
			defer execG.Finalize()
			defer func() {
				for _, buf := range bufsG {
					_ = buf.Finalize()
				}
			}()

			execE, bufsE := build(bEager, dt)
			defer execE.Finalize()
			defer func() {
				for _, buf := range bufsE {
					_ = buf.Finalize()
				}
			}()

			// Run 3 times on graph backend (capture + 2 replays, including swapping input x).
			for run := range 3 {
				if run == 2 {
					vals := make([]float64, M*D)
					for i := range vals {
						vals[i] = float64(((i*23+99)%17)-8) * 0.04
					}
					_ = bufsG[0].Finalize()
					_ = bufsE[0].Finalize()
					bufsG[0] = makeTypedConvBuf(t, bGraph, dt, vals, M, D)
					bufsE[0] = makeTypedConvBuf(t, bEager, dt, vals, M, D)
				}
				outsE, err := execE.Execute(bufsE, nil, 0)
				if err != nil {
					t.Fatalf("run %d eager Execute: %+v", run, err)
				}
				want := readTypedConvBufF64(t, outsE[0])
				_ = outsE[0].Finalize()

				outsG, err := execG.Execute(bufsG, nil, 0)
				if err != nil {
					t.Fatalf("run %d graph Execute: %+v", run, err)
				}
				got := readTypedConvBufF64(t, outsG[0])
				_ = outsG[0].Finalize()

				var maxDiff float64
				for i := range want {
					if d := math.Abs(got[i] - want[i]); d > maxDiff {
						maxDiff = d
					}
				}
				if maxDiff > 1e-5 {
					t.Fatalf("run %d graph prefetch vs eager maxDiff=%g > 1e-5", run, maxDiff)
				}
			}
		})
	}
}
