// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func TestQuantFP4M1(t *testing.T) {
	bFast := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer bFast.Finalize()

	type m1Case struct {
		name     string
		wDT      dtypes.DType // Uint4 or Int4 (PackedDType on Uint8 storage)
		xDT      dtypes.DType
		sDT      dtypes.DType
		K, N     int
		groupK   int // >0 = block size, 0 = per-row, -1 = per-tensor
		withBias bool
		act      compute.ActivationType
	}
	cases := []m1Case{
		// NVFP4 (group_size=16) across F16/BF16/F32, 1-warp and 4-warp (row4) paths:
		{name: "NVFP4_g16_f16_1warp", wDT: dtypes.Uint4, xDT: dtypes.Float16, sDT: dtypes.Float16, K: 256, N: 96, groupK: 16, withBias: true, act: compute.ActivationSilu},
		{name: "NVFP4_g16_bf16_row4", wDT: dtypes.Uint4, xDT: dtypes.BFloat16, sDT: dtypes.BFloat16, K: 2048, N: 128, groupK: 16, withBias: true, act: compute.ActivationRelu},
		{name: "NVFP4_g16_f32_row4", wDT: dtypes.Uint4, xDT: dtypes.Float32, sDT: dtypes.Float32, K: 1024, N: 64, groupK: 16},
		{name: "NVFP4_g16_f16_row4_oddN255", wDT: dtypes.Uint4, xDT: dtypes.Float16, sDT: dtypes.Float16, K: 1024, N: 255, groupK: 16, withBias: true},
		{name: "NVFP4_g16_bf16_largeN4097_1warp", wDT: dtypes.Uint4, xDT: dtypes.BFloat16, sDT: dtypes.Float32, K: 1024, N: 4097, groupK: 16},
		{name: "NVFP4_g16_Int4_bf16_f16scale", wDT: dtypes.Int4, xDT: dtypes.BFloat16, sDT: dtypes.Float16, K: 1024, N: 129, groupK: 16, act: compute.ActivationGelu},
		// OCP MXFP4 (group_size=32) including non-multiple-of-32 K (K=48, multiple of 16):
		{name: "MXFP4_g32_f16_row4", wDT: dtypes.Uint4, xDT: dtypes.Float16, sDT: dtypes.Float16, K: 1024, N: 96, groupK: 32, withBias: true, act: compute.ActivationSilu},
		{name: "MXFP4_g32_bf16_nonDivK48", wDT: dtypes.Uint4, xDT: dtypes.BFloat16, sDT: dtypes.BFloat16, K: 48, N: 32, groupK: 32},
		// Larger power-of-two block size, per-row, and per-tensor scales:
		{name: "FP4_g64_f32_1warp", wDT: dtypes.Uint4, xDT: dtypes.Float32, sDT: dtypes.Float32, K: 512, N: 80, groupK: 64},
		{name: "FP4_perRow_bf16", wDT: dtypes.Uint4, xDT: dtypes.BFloat16, sDT: dtypes.Float32, K: 256, N: 64, groupK: 0, withBias: true},
		{name: "FP4_perTensor_f32", wDT: dtypes.Uint4, xDT: dtypes.Float32, sDT: dtypes.Float32, K: 256, N: 48, groupK: -1},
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
				numColBlks := (tc.K + tc.groupK - 1) / tc.groupK
				sShape = shapes.Make(tc.sDT, tc.N, numColBlks)
				blockSize = tc.groupK
			}
			sF64 := make([]float64, sShape.Size())
			for i := range sF64 {
				sF64[i] = 0.02 + float64(i%7)*0.005
			}

			var biasF64 []float64
			if tc.withBias {
				biasF64 = make([]float64, tc.N)
				for i := range biasF64 {
					biasF64[i] = float64((i*3)%9-4) * 0.05
				}
			}

			// Compute exact CPU float64 reference using compute.FP4E2M1LookupTable.
			ref := make([]float64, tc.N)
			for n := range tc.N {
				var sum float64
				for k := range tc.K {
					b := wBytes[(n*tc.K+k)/2]
					var nib uint8
					if k&1 == 0 {
						nib = b & 0x0F
					} else {
						nib = b >> 4
					}
					var ws float64
					switch {
					case tc.groupK == -1:
						ws = sF64[0]
					case tc.groupK == 0:
						ws = sF64[n]
					default:
						numColBlks := (tc.K + tc.groupK - 1) / tc.groupK
						ws = sF64[n*numColBlks+k/tc.groupK]
					}
					sum += xF64[k] * float64(compute.FP4E2M1LookupTable[nib]) * ws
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
				case compute.ActivationGelu:
					sum = 0.5 * sum * (1.0 + math.Erf(sum/math.Sqrt2))
				}
				ref[n] = sum
			}

			bldr := bFast.Builder("fp4_m1_" + tc.name)
			fn := bldr.Main()
			px, _ := fn.Parameter("x", shapes.Make(tc.xDT, 1, tc.K), nil)
			pw, _ := fn.Parameter("w", shapes.Make(dtypes.Uint8, tc.N, tc.K/2), nil)
			ps, _ := fn.Parameter("ws", sShape, nil)
			var pb compute.Value
			if tc.withBias {
				pb, _ = fn.Parameter("b", shapes.Make(tc.xDT, tc.N), nil)
			}
			y, err := fn.FusedQuantizedDense(px, pw, pb, compute.FusedQuantizedDenseConfig{
				WeightLayout: compute.DenseLayoutOutputsInput,
				WeightQuantization: &compute.Quantization{
					Scheme:      compute.QuantFP4,
					Scale:       ps,
					BlockAxis:   1,
					BlockSize:   blockSize,
					PackedDType: tc.wDT,
				},
				Activation: compute.ActivationConfig{Type: tc.act},
			})
			if err != nil {
				t.Fatalf("FusedQuantizedDense: %+v", err)
			}
			if err := fn.Return([]compute.Value{y}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			exec, err := bldr.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			bx := mmqBufFromFloat64s(t, bFast, tc.xDT, xF64, 1, tc.K)
			defer bx.Finalize()
			bw, err := bFast.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, tc.N, tc.K/2))
			if err != nil {
				t.Fatalf("BufferFromFlatData(w): %+v", err)
			}
			defer bw.Finalize()
			bs := mmqBufFromFloat64s(t, bFast, tc.sDT, sF64, sShape.Dimensions...)
			defer bs.Finalize()
			args := []compute.Buffer{bx, bw, bs}
			if tc.withBias {
				bb := mmqBufFromFloat64s(t, bFast, tc.xDT, biasF64, tc.N)
				defer bb.Finalize()
				args = append(args, bb)
			}

			// Execute twice to exercise CUDA Graph capture + replay.
			var got []float64
			for run := range 2 {
				outs, err := exec.Execute(args, nil, 0)
				if err != nil {
					t.Fatalf("run %d Execute: %+v", run, err)
				}
				got = bufferToFloat64s(t, outs[0])
				_ = outs[0].Finalize()
			}

			absTol, relTol := 2e-4, 2e-4
			if tc.xDT == dtypes.Float16 || tc.sDT == dtypes.Float16 {
				absTol, relTol = 1e-2, 1e-2
			}
			if tc.xDT == dtypes.BFloat16 || tc.sDT == dtypes.BFloat16 {
				absTol, relTol = 5e-2, 4e-2
			}
			for i := range ref {
				diff := math.Abs(got[i] - ref[i])
				limit := absTol + relTol*math.Abs(ref[i])
				if math.IsNaN(got[i]) || diff > limit {
					t.Fatalf("%s[%d]: got %v, want %v (diff %v > limit %v)", tc.name, i, got[i], ref[i], diff, limit)
				}
			}
		})
	}
}

// TestQuantFP4UnpackedUint8LargeM verifies that unpacked Uint8 weights with QuantFP4 or
// QuantNF4 at M >= 8 (and cols % 8 == 0) do not mis-dispatch to the packed 4-bit kernel.
func TestQuantFP4UnpackedUint8LargeM(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,notf32,graph=true")
	defer b.Finalize()

	const (
		M = 16
		K = 64
		N = 32
		G = 16
	)
	xF32 := make([]float32, M*K)
	for i := range xF32 {
		xF32[i] = float32((i*7+5)%17-8) * 0.05
	}
	wU8 := make([]uint8, N*K)
	for i := range wU8 {
		wU8[i] = uint8((i*5 + 3) & 0x0F)
	}
	wsF32 := make([]float32, N*(K/G))
	for i := range wsF32 {
		wsF32[i] = 0.03 + float32(i%5)*0.01
	}

	for _, tc := range []struct {
		name   string
		scheme compute.QuantizationScheme
		lut    [16]float32
	}{
		{"QuantFP4_unpacked_u8", compute.QuantFP4, compute.FP4E2M1LookupTable},
		{"QuantNF4_unpacked_u8", compute.QuantNF4, compute.NF4LookupTable},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bldr := b.Builder(tc.name)
			fn := bldr.Main()
			px, _ := fn.Parameter("x", shapes.Make(dtypes.Float32, M, K), nil)
			pw, _ := fn.Parameter("w", shapes.Make(dtypes.Uint8, N, K), nil)
			ps, _ := fn.Parameter("ws", shapes.Make(dtypes.Float32, N, K/G), nil)
			y, err := fn.FusedQuantizedDense(px, pw, nil, compute.FusedQuantizedDenseConfig{
				WeightLayout: compute.DenseLayoutOutputsInput,
				WeightQuantization: &compute.Quantization{
					Scheme:    tc.scheme,
					Scale:     ps,
					BlockAxis: 1,
					BlockSize: G,
				},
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

			bx, _ := b.BufferFromFlatData(0, xF32, shapes.Make(dtypes.Float32, M, K))
			defer bx.Finalize()
			bw, _ := b.BufferFromFlatData(0, wU8, shapes.Make(dtypes.Uint8, N, K))
			defer bw.Finalize()
			bs, _ := b.BufferFromFlatData(0, wsF32, shapes.Make(dtypes.Float32, N, K/G))
			defer bs.Finalize()

			outs, err := exec.Execute([]compute.Buffer{bx, bw, bs}, nil, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			got := bufferToFloat64s(t, outs[0])
			_ = outs[0].Finalize()

			for m := range M {
				for n := range N {
					var want float64
					for k := range K {
						want += float64(xF32[m*K+k]) * float64(tc.lut[wU8[n*K+k]&0x0F]) * float64(wsF32[n*(K/G)+k/G])
					}
					if d := math.Abs(got[m*N+n] - want); d > 1e-4 {
						t.Fatalf("%s[%d,%d]: got %v, want %v (diff %v)", tc.name, m, n, got[m*N+n], want, d)
					}
				}
			}
		})
	}
}

// TestQuantFP4PrefetchMultiLayerCUDAGraph verifies quantDequantPrefetcher with stacked
// QuantFP4 layers (wrapping around the 2-slot double-buffered arena ring) against eager cuda:nograph.
func TestQuantFP4PrefetchMultiLayerCUDAGraph(t *testing.T) {
	bGraph := newInternalBackendOrSkip(t, "notf32")
	defer bGraph.Finalize()
	bEager := newInternalBackendOrSkip(t, "notf32,nograph")
	defer bEager.Finalize()

	const (
		numLayers = 5
		M         = 32
		D         = 64
		blk       = 16
	)

	build := func(b compute.Backend, dt dtypes.DType) (compute.Executable, []compute.Buffer) {
		builder := b.Builder("fp4_prefetch_" + dt.String())
		f := builder.Main()
		x, _ := f.Parameter("x", shapes.Make(dt, M, D), nil)
		makeF := func(seed, n int, scale float64) []float64 {
			v := make([]float64, n)
			for i := range v {
				v[i] = float64(((i*17+seed)%19)-9) * scale
			}
			return v
		}
		bufs := []compute.Buffer{makeTypedConvBuf(t, b, dt, makeF(1, M*D, 0.05), M, D)}

		cur := x
		for layer := range numLayers {
			pw, _ := f.Parameter("w", shapes.Make(dtypes.Uint8, D, D/2), nil)
			ps, _ := f.Parameter("ws", shapes.Make(dt, D, D/blk), nil)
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
			bb := makeTypedConvBuf(t, b, dt, makeF(30+layer, D, 0.03), D)
			bufs = append(bufs, bw, bs, bb)

			act := compute.ActivationGelu
			if layer == numLayers-1 {
				act = compute.ActivationNone
			}
			y, err := f.FusedQuantizedDense(cur, pw, pb, compute.FusedQuantizedDenseConfig{
				WeightLayout: compute.DenseLayoutOutputsInput,
				WeightQuantization: &compute.Quantization{
					Scheme:      compute.QuantFP4,
					Scale:       ps,
					BlockAxis:   1,
					BlockSize:   blk,
					PackedDType: dtypes.Uint4,
				},
				Activation: compute.ActivationConfig{Type: act},
			})
			if err != nil {
				t.Fatalf("layer %d FusedQuantizedDense: %+v", layer, err)
			}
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

	for _, dt := range []dtypes.DType{dtypes.BFloat16, dtypes.Float16, dtypes.Float32} {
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
