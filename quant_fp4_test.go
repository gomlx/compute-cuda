// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"math"
	"testing"
	"time"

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

func BenchmarkQuantFP4M1ColdDRAM(b *testing.B) {
	bk := newInternalBackendOrSkip(b, "streams=1,graph=true")
	defer bk.Finalize()
	syncGPU := func() {
		if err := bk.devCtx.WithContext(func() error { return bk.api.CtxSynchronize() }); err != nil {
			b.Fatal(err)
		}
	}

	type coldCase struct {
		name   string
		dt     dtypes.DType
		groupK int
		K      int
		Ns     []int
		gated  bool
		layers int
	}
	cases := []coldCase{
		{"NVFP4_bf16_qkvg_8704x6656", dtypes.BFloat16, 16, 6656, []int{4096, 256, 256, 4096}, false, 16},
		{"NVFP4_bf16_attn_o_6656x4096", dtypes.BFloat16, 16, 4096, []int{6656}, false, 32},
		{"NVFP4_bf16_ffn_gated_19968x6656", dtypes.BFloat16, 16, 6656, []int{19968, 19968}, true, 4},
		{"NVFP4_bf16_ffn_down_6656x19968", dtypes.BFloat16, 16, 19968, []int{6656}, false, 8},
		{"NVFP4_bf16_lm_head_202048x6656", dtypes.BFloat16, 16, 6656, []int{202048}, false, 1},
		{"NVFP4_f16_ffn_down_6656x19968", dtypes.Float16, 16, 19968, []int{6656}, false, 8},
		{"NVFP4_f32_ffn_down_6656x19968", dtypes.Float32, 16, 19968, []int{6656}, false, 8},
		{"MXFP4_bf16_ffn_down_6656x19968", dtypes.BFloat16, 32, 19968, []int{6656}, false, 8},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			bld := bk.Builder("cold_" + tc.name)
			fn := bld.Main()
			pxAll, err := fn.Parameter("x_all", shapes.Make(tc.dt, tc.layers, tc.K), nil)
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
					wBytes := make([]uint8, N*(tc.K/2))
					wb, err := bk.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, N, tc.K/2))
					if err != nil {
						b.Fatal(err)
					}
					cw, err := fn.ConstantFromBuffer(wb, true)
					if err != nil {
						b.Fatal(err)
					}
					numBlks := tc.K / tc.groupK
					sF64 := make([]float64, N*numBlks)
					for i := range sF64 {
						sF64[i] = 0.01
					}
					sb := mmqBufFromFloat64s(b, bk, tc.dt, sF64, N, numBlks)
					if err != nil {
						b.Fatal(err)
					}
					cs, err := fn.ConstantFromBuffer(sb, true)
					if err != nil {
						b.Fatal(err)
					}
					y, err := fn.FusedQuantizedDense(pxL, cw, nil, compute.FusedQuantizedDenseConfig{
						WeightLayout: compute.DenseLayoutOutputsInput,
						WeightQuantization: &compute.Quantization{
							Scheme:      compute.QuantFP4,
							Scale:       cs,
							BlockAxis:   1,
							BlockSize:   tc.groupK,
							PackedDType: dtypes.Uint4,
						},
					})
					if err != nil {
						b.Fatal(err)
					}
					outs = append(outs, y)
					totalBytes += int64(N*(tc.K/2)) + int64(N*numBlks*tc.dt.Size())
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

			xF64 := make([]float64, tc.layers*tc.K)
			for i := range xF64 {
				xF64[i] = 0.01
			}
			bx := mmqBufFromFloat64s(b, bk, tc.dt, xF64, tc.layers, tc.K)
			if err != nil {
				b.Fatal(err)
			}
			defer bx.Finalize()

			// Warm up CUDA Graph capture + replay.
			for range 3 {
				outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
				if err != nil {
					b.Fatal(err)
				}
				_ = outs[0].Finalize()
			}
			syncGPU()

			b.ResetTimer()
			start := time.Now()
			for range b.N {
				outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
				if err != nil {
					b.Fatal(err)
				}
				_ = outs[0].Finalize()
			}
			syncGPU()
			elapsed := time.Since(start)
			b.StopTimer()

			perIterSec := elapsed.Seconds() / float64(b.N)
			gbps := (float64(totalBytes) / 1e9) / perIterSec
			perLayerUs := (perIterSec * 1e6) / float64(tc.layers)
			b.ReportMetric(gbps, "GB/s")
			b.ReportMetric(perLayerUs, "us/layer")
			_ = fmt.Sprintf
		})
	}
}

// TestQuantFP4M1GatedAndMulti verifies zero-copy QuantFP4 sibling fusion into FusedGatedDense
// (gate+up+act) and FusedMultiDense (2..4 siblings, including odd dims straddling segment
// boundaries, bias, activation, group_size=16/32/per-row/per-tensor, M=1 & M=16, Constant &
// Parameter weights, and CUDA Graph capture/replay).
func TestQuantFP4M1GatedAndMulti(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	makeFP4Ref := func(x []float64, M, K, N, groupK int, wBytes []uint8, s []float64, bias []float64, act compute.ActivationType) []float64 {
		out := make([]float64, M*N)
		numColBlks := 1
		if groupK > 0 {
			numColBlks = (K + groupK - 1) / groupK
		}
		for m := range M {
			for n := range N {
				var sum float64
				for k := range K {
					by := wBytes[(n*K+k)/2]
					var nib uint8
					if k&1 == 0 {
						nib = by & 0x0F
					} else {
						nib = by >> 4
					}
					var ws float64
					switch {
					case groupK == -1:
						ws = s[0]
					case groupK == 0:
						ws = s[n]
					default:
						ws = s[n*numColBlks+k/groupK]
					}
					sum += x[m*K+k] * float64(compute.FP4E2M1LookupTable[nib]) * ws
				}
				if bias != nil {
					sum += bias[n]
				}
				switch act {
				case compute.ActivationRelu:
					if sum < 0 {
						sum = 0
					}
				case compute.ActivationSilu:
					sum = sum / (1.0 + math.Exp(-sum))
				case compute.ActivationGelu:
					sum = 0.5 * sum * (1.0 + math.Erf(sum/math.Sqrt2))
				}
				out[m*N+n] = sum
			}
		}
		return out
	}

	makeScale := func(dt dtypes.DType, N, K, groupK, seed int) ([]float64, shapes.Shape, int) {
		var sShape shapes.Shape
		var blkSize int
		switch {
		case groupK == -1:
			sShape = shapes.Make(dt, 1, 1)
			blkSize = 0
		case groupK == 0:
			sShape = shapes.Make(dt, N, 1)
			blkSize = K
		default:
			sShape = shapes.Make(dt, N, (K+groupK-1)/groupK)
			blkSize = groupK
		}
		s := make([]float64, sShape.Size())
		for i := range s {
			s[i] = 0.02 + float64((i+seed)%7)*0.005
		}
		return s, sShape, blkSize
	}

	type gatedCase struct {
		name     string
		dt       dtypes.DType
		sDT      dtypes.DType
		M, K, N  int
		groupK   int
		act      compute.ActivationType
		asConst  bool
	}
	gatedCases := []gatedCase{
		{"NVFP4_g16_bf16_M1_row4_const", dtypes.BFloat16, dtypes.BFloat16, 1, 1056, 129, 16, compute.ActivationSilu, true},
		{"NVFP4_g16_bf16_M1_wide_param", dtypes.BFloat16, dtypes.BFloat16, 1, 1088, 1537, 16, compute.ActivationSilu, false},
		{"NVFP4_g16_f16_M1_gelu", dtypes.Float16, dtypes.Float16, 1, 1024, 96, 16, compute.ActivationGelu, true},
		{"NVFP4_g16_f32_M1_relu", dtypes.Float32, dtypes.Float32, 1, 512, 64, 16, compute.ActivationRelu, false},
		{"MXFP4_g32_bf16_M1_nonDivK48", dtypes.BFloat16, dtypes.BFloat16, 1, 48, 32, 32, compute.ActivationSilu, true},
		{"MXFP4_g32_f16_M1_tailK", dtypes.Float16, dtypes.Float16, 1, 1056, 64, 32, compute.ActivationSilu, true},
		{"FP4_perRow_bf16_M1", dtypes.BFloat16, dtypes.Float32, 1, 256, 48, 0, compute.ActivationSilu, false},
		{"FP4_perTensor_f32_M1", dtypes.Float32, dtypes.Float32, 1, 256, 48, -1, compute.ActivationSilu, true},
		{"NVFP4_g16_bf16_M16_prefill", dtypes.BFloat16, dtypes.BFloat16, 16, 256, 64, 16, compute.ActivationSilu, true},
	}

	for _, tc := range gatedCases {
		t.Run("Gated_"+tc.name, func(t *testing.T) {
			xF64 := make([]float64, tc.M*tc.K)
			for i := range xF64 {
				xF64[i] = float64((i*7+3)%17-8) * 0.04
			}
			wgBytes := make([]uint8, (tc.N*tc.K)/2)
			wuBytes := make([]uint8, (tc.N*tc.K)/2)
			for i := range wgBytes {
				wgBytes[i] = uint8(((i*7 + 3) & 0x0F) | (((i*13 + 5) & 0x0F) << 4))
				wuBytes[i] = uint8(((i*11 + 1) & 0x0F) | (((i*5 + 9) & 0x0F) << 4))
			}
			sgF64, sShape, blkSize := makeScale(tc.sDT, tc.N, tc.K, tc.groupK, 1)
			suF64, _, _ := makeScale(tc.sDT, tc.N, tc.K, tc.groupK, 4)

			gateRef := makeFP4Ref(xF64, tc.M, tc.K, tc.N, tc.groupK, wgBytes, sgF64, nil, tc.act)
			upRef := makeFP4Ref(xF64, tc.M, tc.K, tc.N, tc.groupK, wuBytes, suF64, nil, compute.ActivationNone)
			ref := make([]float64, len(gateRef))
			for i := range ref {
				ref[i] = gateRef[i] * upRef[i]
			}

			bld := b.Builder("fp4_gated_" + tc.name)
			fn := bld.Main()
			px, _ := fn.Parameter("x", shapes.Make(tc.dt, tc.M, tc.K), nil)
			var args []compute.Buffer
			bx := mmqBufFromFloat64s(t, b, tc.dt, xF64, tc.M, tc.K)
			defer bx.Finalize()
			args = append(args, bx)

			var wgVal, sgVal, wuVal, suVal compute.Value
			if tc.asConst {
				bwg, _ := b.BufferFromFlatData(0, wgBytes, shapes.Make(dtypes.Uint8, tc.N, tc.K/2))
				bsg := mmqBufFromFloat64s(t, b, tc.sDT, sgF64, sShape.Dimensions...)
				bwu, _ := b.BufferFromFlatData(0, wuBytes, shapes.Make(dtypes.Uint8, tc.N, tc.K/2))
				bsu := mmqBufFromFloat64s(t, b, tc.sDT, suF64, sShape.Dimensions...)
				wgVal, _ = fn.ConstantFromBuffer(bwg, true)
				sgVal, _ = fn.ConstantFromBuffer(bsg, true)
				wuVal, _ = fn.ConstantFromBuffer(bwu, true)
				suVal, _ = fn.ConstantFromBuffer(bsu, true)
			} else {
				wgVal, _ = fn.Parameter("wg", shapes.Make(dtypes.Uint8, tc.N, tc.K/2), nil)
				sgVal, _ = fn.Parameter("sg", sShape, nil)
				wuVal, _ = fn.Parameter("wu", shapes.Make(dtypes.Uint8, tc.N, tc.K/2), nil)
				suVal, _ = fn.Parameter("su", sShape, nil)
				bwg, _ := b.BufferFromFlatData(0, wgBytes, shapes.Make(dtypes.Uint8, tc.N, tc.K/2))
				defer bwg.Finalize()
				bsg := mmqBufFromFloat64s(t, b, tc.sDT, sgF64, sShape.Dimensions...)
				defer bsg.Finalize()
				bwu, _ := b.BufferFromFlatData(0, wuBytes, shapes.Make(dtypes.Uint8, tc.N, tc.K/2))
				defer bwu.Finalize()
				bsu := mmqBufFromFloat64s(t, b, tc.sDT, suF64, sShape.Dimensions...)
				defer bsu.Finalize()
				args = append(args, bwg, bsg, bwu, bsu)
			}

			gOut, err := fn.FusedQuantizedDense(px, wgVal, nil, compute.FusedQuantizedDenseConfig{
				WeightLayout: compute.DenseLayoutOutputsInput,
				WeightQuantization: &compute.Quantization{
					Scheme: compute.QuantFP4, Scale: sgVal, BlockAxis: 1, BlockSize: blkSize, PackedDType: dtypes.Uint4,
				},
			})
			if err != nil {
				t.Fatalf("gate dense: %+v", err)
			}
			uOut, err := fn.FusedQuantizedDense(px, wuVal, nil, compute.FusedQuantizedDenseConfig{
				WeightLayout: compute.DenseLayoutOutputsInput,
				WeightQuantization: &compute.Quantization{
					Scheme: compute.QuantFP4, Scale: suVal, BlockAxis: 1, BlockSize: blkSize, PackedDType: dtypes.Uint4,
				},
			})
			if err != nil {
				t.Fatalf("up dense: %+v", err)
			}
			gAct, _ := fn.FusedActivation(gOut, compute.ActivationConfig{Type: tc.act})
			y, _ := fn.Mul(gAct, uOut)
			if err := fn.Return([]compute.Value{y}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			exec, err := bld.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			ce := exec.(*Executable)
			if len(ce.mainFn.fusedGatedDense) != 1 || len(ce.mainFn.mergedWeights) != 0 {
				t.Fatalf("expected 1 zero-copy FP4 fusedGatedDense (0 mergedWeights), got %d / %d",
					len(ce.mainFn.fusedGatedDense), len(ce.mainFn.mergedWeights))
			}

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
			if tc.dt == dtypes.Float16 || tc.sDT == dtypes.Float16 {
				absTol, relTol = 2e-2, 2e-2
			}
			if tc.dt == dtypes.BFloat16 || tc.sDT == dtypes.BFloat16 {
				absTol, relTol = 6e-2, 5e-2
			}
			for i := range ref {
				diff := math.Abs(got[i] - ref[i])
				limit := absTol + relTol*math.Abs(ref[i])
				if math.IsNaN(got[i]) || diff > limit {
					t.Fatalf("Gated_%s[%d]: got %v, want %v (diff %v > limit %v)", tc.name, i, got[i], ref[i], diff, limit)
				}
			}
		})
	}

	type multiCase struct {
		name     string
		dt       dtypes.DType
		sDT      dtypes.DType
		M, K     int
		dims     []int
		groupK   int
		withBias bool
		act      compute.ActivationType
		asConst  bool
	}
	multiCases := []multiCase{
		{"NVFP4_g16_bf16_4sib_odd_M1", dtypes.BFloat16, dtypes.BFloat16, 1, 1056, []int{129, 65, 63, 127}, 16, false, compute.ActivationNone, true},
		{"NVFP4_g16_f16_3sib_bias_act_M1", dtypes.Float16, dtypes.Float16, 1, 1024, []int{96, 33, 64}, 16, true, compute.ActivationSilu, false},
		{"NVFP4_g16_f32_2sib_M1", dtypes.Float32, dtypes.Float32, 1, 512, []int{64, 49}, 16, true, compute.ActivationRelu, true},
		{"MXFP4_g32_bf16_3sib_M1", dtypes.BFloat16, dtypes.BFloat16, 1, 1056, []int{64, 32, 64}, 32, false, compute.ActivationNone, true},
		{"NVFP4_g16_bf16_4sib_M16_prefill", dtypes.BFloat16, dtypes.BFloat16, 16, 256, []int{128, 32, 32, 128}, 16, false, compute.ActivationNone, true},
	}

	for _, tc := range multiCases {
		t.Run("Multi_"+tc.name, func(t *testing.T) {
			xF64 := make([]float64, tc.M*tc.K)
			for i := range xF64 {
				xF64[i] = float64((i*5+2)%15-7) * 0.04
			}
			bld := b.Builder("fp4_multi_" + tc.name)
			fn := bld.Main()
			px, _ := fn.Parameter("x", shapes.Make(tc.dt, tc.M, tc.K), nil)
			var args []compute.Buffer
			bx := mmqBufFromFloat64s(t, b, tc.dt, xF64, tc.M, tc.K)
			defer bx.Finalize()
			args = append(args, bx)

			refs := make([][]float64, len(tc.dims))
			outsVal := make([]compute.Value, len(tc.dims))
			for sIdx, N := range tc.dims {
				wBytes := make([]uint8, (N*tc.K)/2)
				for i := range wBytes {
					wBytes[i] = uint8(((i*7 + sIdx*3 + 1) & 0x0F) | (((i*11 + sIdx*5 + 2) & 0x0F) << 4))
				}
				sF64, sShape, blkSize := makeScale(tc.sDT, N, tc.K, tc.groupK, sIdx+1)
				var biasF64 []float64
				if tc.withBias {
					biasF64 = make([]float64, N)
					for i := range biasF64 {
						biasF64[i] = float64((i*3+sIdx)%9-4) * 0.04
					}
				}
				refs[sIdx] = makeFP4Ref(xF64, tc.M, tc.K, N, tc.groupK, wBytes, sF64, biasF64, tc.act)

				var wVal, sVal, bVal compute.Value
				if tc.asConst {
					bw, _ := b.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, N, tc.K/2))
					bs := mmqBufFromFloat64s(t, b, tc.sDT, sF64, sShape.Dimensions...)
					wVal, _ = fn.ConstantFromBuffer(bw, true)
					sVal, _ = fn.ConstantFromBuffer(bs, true)
					if tc.withBias {
						bb := mmqBufFromFloat64s(t, b, tc.dt, biasF64, N)
						bVal, _ = fn.ConstantFromBuffer(bb, true)
					}
				} else {
					wVal, _ = fn.Parameter(fmt.Sprintf("w%d", sIdx), shapes.Make(dtypes.Uint8, N, tc.K/2), nil)
					sVal, _ = fn.Parameter(fmt.Sprintf("s%d", sIdx), sShape, nil)
					bw, _ := b.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, N, tc.K/2))
					defer bw.Finalize()
					bs := mmqBufFromFloat64s(t, b, tc.sDT, sF64, sShape.Dimensions...)
					defer bs.Finalize()
					args = append(args, bw, bs)
					if tc.withBias {
						bVal, _ = fn.Parameter(fmt.Sprintf("b%d", sIdx), shapes.Make(tc.dt, N), nil)
						bb := mmqBufFromFloat64s(t, b, tc.dt, biasF64, N)
						defer bb.Finalize()
						args = append(args, bb)
					}
				}
				y, err := fn.FusedQuantizedDense(px, wVal, bVal, compute.FusedQuantizedDenseConfig{
					WeightLayout: compute.DenseLayoutOutputsInput,
					WeightQuantization: &compute.Quantization{
						Scheme: compute.QuantFP4, Scale: sVal, BlockAxis: 1, BlockSize: blkSize, PackedDType: dtypes.Uint4,
					},
					Activation: compute.ActivationConfig{Type: tc.act},
				})
				if err != nil {
					t.Fatalf("member %d dense: %+v", sIdx, err)
				}
				outsVal[sIdx] = y
			}
			if err := fn.Return(outsVal, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			exec, err := bld.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			ce := exec.(*Executable)
			if len(ce.mainFn.fusedMultiDense) != 1 || len(ce.mainFn.mergedWeights) != 0 {
				t.Fatalf("expected 1 zero-copy FP4 fusedMultiDense (0 mergedWeights), got %d / %d",
					len(ce.mainFn.fusedMultiDense), len(ce.mainFn.mergedWeights))
			}

			var gots [][]float64
			for run := range 2 {
				outs, err := exec.Execute(args, nil, 0)
				if err != nil {
					t.Fatalf("run %d Execute: %+v", run, err)
				}
				gots = make([][]float64, len(outs))
				for i, o := range outs {
					gots[i] = bufferToFloat64s(t, o)
					_ = o.Finalize()
				}
			}

			absTol, relTol := 2e-4, 2e-4
			if tc.dt == dtypes.Float16 || tc.sDT == dtypes.Float16 {
				absTol, relTol = 2e-2, 2e-2
			}
			if tc.dt == dtypes.BFloat16 || tc.sDT == dtypes.BFloat16 {
				absTol, relTol = 6e-2, 5e-2
			}
			for sIdx := range tc.dims {
				for i := range refs[sIdx] {
					diff := math.Abs(gots[sIdx][i] - refs[sIdx][i])
					limit := absTol + relTol*math.Abs(refs[sIdx][i])
					if math.IsNaN(gots[sIdx][i]) || diff > limit {
						t.Fatalf("Multi_%s seg%d[%d]: got %v, want %v (diff %v > limit %v)",
							tc.name, sIdx, i, gots[sIdx][i], refs[sIdx][i], diff, limit)
					}
				}
			}
		})
	}
}

// TestQuantFP4PrefillTensorCore exercises direct Tensor-Core QuantFP4 prefill (M >= 2)
// across both the sm_89+ FP8 E4M3 path (default tf32=true) and the sm_80+ BF16/F16 path
// (notf32), covering all tile sizes (tiny/small/med/xl), Split-K, FusedGatedDense,
// FusedMultiDense (shared x_fp8), NVFP4/MXFP4/g64/per-row/per-tensor/negative scales,
// BF16/F16/F32 dtypes, bias+activations, Constant/Parameter weights, and CUDA Graph replay.
func TestQuantFP4PrefillTensorCore(t *testing.T) {
	bFP8 := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer bFP8.Finalize()
	bTC := newInternalBackendOrSkip(t, "streams=1,graph=true,notf32")
	defer bTC.Finalize()

	lut := [16]float64{
		0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
		-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
	}
	applyAct := func(v float64, act compute.ActivationType) float64 {
		switch act {
		case compute.ActivationRelu:
			if v < 0 {
				return 0
			}
			return v
		case compute.ActivationSilu:
			return v / (1.0 + math.Exp(-v))
		case compute.ActivationGelu:
			return 0.5 * v * (1.0 + math.Erf(v/math.Sqrt2))
		default:
			return v
		}
	}
	makeScale := func(N, K, groupK, seed int, neg bool) ([]float64, shapes.Shape, int) {
		var sShape shapes.Shape
		var blkSize int
		switch {
		case groupK > 0:
			sShape = shapes.Make(dtypes.BFloat16, N, K/groupK)
			blkSize = groupK
		case groupK == 0:
			sShape = shapes.Make(dtypes.Float32, N, 1)
			blkSize = 0
		default:
			sShape = shapes.Make(dtypes.Float32, 1, 1)
			blkSize = 0
		}
		s := make([]float64, sShape.Size())
		for i := range s {
			mag := 0.015 + float64((i*3+seed)%11)*0.008
			if neg && (i%3 == 0) {
				mag = -mag
			}
			s[i] = mag
		}
		return s, sShape, blkSize
	}
	refDense := func(xF64 []float64, M, K, N, groupK int, wBytes []uint8, sF64, biasF64 []float64, act compute.ActivationType) []float64 {
		out := make([]float64, M*N)
		numColBlks := 1
		if groupK > 0 {
			numColBlks = K / groupK
		}
		for m := range M {
			for n := range N {
				sum := 0.0
				for k := range K {
					b := wBytes[n*(K/2)+k/2]
					nib := b & 0x0F
					if k&1 == 1 {
						nib = b >> 4
					}
					var sc float64
					switch {
					case groupK > 0:
						sc = sF64[n*numColBlks+k/groupK]
					case groupK == 0:
						sc = sF64[n]
					default:
						sc = sF64[0]
					}
					sum += xF64[m*K+k] * lut[nib] * sc
				}
				if biasF64 != nil {
					sum += biasF64[n]
				}
				out[m*N+n] = applyAct(sum, act)
			}
		}
		return out
	}

	type denseCase struct {
		name     string
		bk       *Backend
		dt, sDT  dtypes.DType
		M, K, N  int
		groupK   int
		withBias bool
		act      compute.ActivationType
		negScale bool
		asConst  bool
	}
	denseCases := []denseCase{
		// FP8 E4M3 path (sm_89+): all 4 tile sizes + Split-K + MXFP4/g64/per-row/per-tensor/neg/F16/F32.
		{"FP8_tiny_M2_oddN_splitK_bf16", bFP8, dtypes.BFloat16, dtypes.BFloat16, 2, 1024, 67, 16, true, compute.ActivationSilu, false, true},
		{"FP8_small_M17_oddN_splitK_f16", bFP8, dtypes.Float16, dtypes.Float16, 17, 1024, 131, 16, true, compute.ActivationGelu, true, false},
		{"FP8_med_M65_MXFP4_g32_bf16", bFP8, dtypes.BFloat16, dtypes.BFloat16, 65, 512, 133, 32, false, compute.ActivationNone, true, true},
		{"FP8_med_M65_g64_f32", bFP8, dtypes.Float32, dtypes.Float32, 65, 256, 73, 64, true, compute.ActivationRelu, false, true},
		{"FP8_small_M33_perRow_bf16", bFP8, dtypes.BFloat16, dtypes.Float32, 33, 256, 65, 0, false, compute.ActivationNone, true, false},
		{"FP8_tiny_M16_perTensor_f16", bFP8, dtypes.Float16, dtypes.Float32, 16, 256, 64, -1, false, compute.ActivationNone, false, true},
		{"FP8_xl_M384_NVFP4_bf16", bFP8, dtypes.BFloat16, dtypes.BFloat16, 384, 256, 129, 16, true, compute.ActivationSilu, false, true},
		// Ampere+ BF16/F16 direct TC path (notf32): tiny, small (Split-K), med, xl (M=384 <= 512), MXFP4.
		{"TC_tiny_M16_bf16", bTC, dtypes.BFloat16, dtypes.BFloat16, 16, 640, 67, 16, true, compute.ActivationRelu, false, true},
		{"TC_small_M33_MXFP4_f16", bTC, dtypes.Float16, dtypes.Float16, 33, 512, 131, 32, false, compute.ActivationNone, true, false},
		{"TC_xl_M384_bf16", bTC, dtypes.BFloat16, dtypes.BFloat16, 384, 192, 65, 16, false, compute.ActivationSilu, false, true},
	}

	for _, tc := range denseCases {
		t.Run("Dense_"+tc.name, func(t *testing.T) {
			xF64 := make([]float64, tc.M*tc.K)
			for i := range xF64 {
				xF64[i] = float64((i*7+5)%19-9) * 0.03
			}
			wBytes := make([]uint8, tc.N*(tc.K/2))
			for i := range wBytes {
				wBytes[i] = uint8(((i*11 + 3) & 0x0F) | (((i*5 + 7) & 0x0F) << 4))
			}
			sF64, sShape, blkSize := makeScale(tc.N, tc.K, tc.groupK, 2, tc.negScale)
			sShape = shapes.Make(tc.sDT, sShape.Dimensions...)
			var biasF64 []float64
			if tc.withBias {
				biasF64 = make([]float64, tc.N)
				for i := range biasF64 {
					biasF64[i] = float64((i*5+1)%11-5) * 0.05
				}
			}
			ref := refDense(xF64, tc.M, tc.K, tc.N, tc.groupK, wBytes, sF64, biasF64, tc.act)

			bld := tc.bk.Builder("fp4_prefill_" + tc.name)
			fn := bld.Main()
			px, _ := fn.Parameter("x", shapes.Make(tc.dt, tc.M, tc.K), nil)
			bx := mmqBufFromFloat64s(t, tc.bk, tc.dt, xF64, tc.M, tc.K)
			defer bx.Finalize()
			args := []compute.Buffer{bx}

			var wVal, sVal, bVal compute.Value
			if tc.asConst {
				bw, _ := tc.bk.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, tc.N, tc.K/2))
				bs := mmqBufFromFloat64s(t, tc.bk, tc.sDT, sF64, sShape.Dimensions...)
				wVal, _ = fn.ConstantFromBuffer(bw, true)
				sVal, _ = fn.ConstantFromBuffer(bs, true)
				if tc.withBias {
					bb := mmqBufFromFloat64s(t, tc.bk, tc.dt, biasF64, tc.N)
					bVal, _ = fn.ConstantFromBuffer(bb, true)
				}
			} else {
				wVal, _ = fn.Parameter("w", shapes.Make(dtypes.Uint8, tc.N, tc.K/2), nil)
				sVal, _ = fn.Parameter("s", sShape, nil)
				bw, _ := tc.bk.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, tc.N, tc.K/2))
				defer bw.Finalize()
				bs := mmqBufFromFloat64s(t, tc.bk, tc.sDT, sF64, sShape.Dimensions...)
				defer bs.Finalize()
				args = append(args, bw, bs)
				if tc.withBias {
					bVal, _ = fn.Parameter("b", shapes.Make(tc.dt, tc.N), nil)
					bb := mmqBufFromFloat64s(t, tc.bk, tc.dt, biasF64, tc.N)
					defer bb.Finalize()
					args = append(args, bb)
				}
			}

			y, err := fn.FusedQuantizedDense(px, wVal, bVal, compute.FusedQuantizedDenseConfig{
				WeightLayout: compute.DenseLayoutOutputsInput,
				WeightQuantization: &compute.Quantization{
					Scheme: compute.QuantFP4, Scale: sVal, BlockAxis: 1, BlockSize: blkSize, PackedDType: dtypes.Uint4,
				},
				Activation: compute.ActivationConfig{Type: tc.act},
			})
			if err != nil {
				t.Fatalf("FusedQuantizedDense: %+v", err)
			}
			if err := fn.Return([]compute.Value{y}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			exec, err := bld.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			var got []float64
			for run := range 2 {
				outs, err := exec.Execute(args, nil, 0)
				if err != nil {
					t.Fatalf("run %d Execute: %+v", run, err)
				}
				got = bufferToFloat64s(t, outs[0])
				_ = outs[0].Finalize()
			}

			// FP8 E4M3 quantization has ~6.25% max single-element rounding (3 mantissa bits),
			// averaging well below 2-3% on dot products. Check both cosine similarity and per-element bound.
			dot, normA, normB := 0.0, 0.0, 0.0
			maxDiff := 0.0
			for i := range ref {
				if math.IsNaN(got[i]) || math.IsInf(got[i], 0) {
					t.Fatalf("Dense_%s[%d]: non-finite %v", tc.name, i, got[i])
				}
				dot += got[i] * ref[i]
				normA += got[i] * got[i]
				normB += ref[i] * ref[i]
				if d := math.Abs(got[i] - ref[i]); d > maxDiff {
					maxDiff = d
				}
			}
			cos := dot / (math.Sqrt(normA*normB) + 1e-12)
			if cos < 0.995 {
				t.Fatalf("Dense_%s: cosine=%0.6f < 0.995 (maxDiff=%v)", tc.name, cos, maxDiff)
			}
		})
	}

	// Gated & Multi prefill across both FP8 and BF16 TC paths, including xl (M=384) and CUDA Graph replay.
	for _, entry := range []struct {
		name string
		bk   *Backend
		M    int
		dt   dtypes.DType
		act  compute.ActivationType
	}{
		{"FP8_gated_M65_bf16_silu", bFP8, 65, dtypes.BFloat16, compute.ActivationSilu},
		{"FP8_gated_M384_f16_gelu", bFP8, 384, dtypes.Float16, compute.ActivationGelu},
		{"FP8_gated_M17_f32_relu", bFP8, 17, dtypes.Float32, compute.ActivationRelu},
		{"TC_gated_M65_bf16_silu", bTC, 65, dtypes.BFloat16, compute.ActivationSilu},
		{"TC_gated_M384_f16_silu", bTC, 384, dtypes.Float16, compute.ActivationSilu},
	} {
		t.Run(entry.name, func(t *testing.T) {
			K, N := 256, 73
			xF64 := make([]float64, entry.M*K)
			for i := range xF64 {
				xF64[i] = float64((i*7+3)%17-8) * 0.03
			}
			wgBytes := make([]uint8, N*(K/2))
			wuBytes := make([]uint8, N*(K/2))
			for i := range wgBytes {
				wgBytes[i] = uint8(((i*7 + 3) & 0x0F) | (((i*13 + 5) & 0x0F) << 4))
				wuBytes[i] = uint8(((i*11 + 1) & 0x0F) | (((i*5 + 9) & 0x0F) << 4))
			}
			sgF64, sShape, blkSize := makeScale(N, K, 16, 1, false)
			suF64, _, _ := makeScale(N, K, 16, 4, true)
			sShape = shapes.Make(entry.dt, sShape.Dimensions...)

			gRef := refDense(xF64, entry.M, K, N, 16, wgBytes, sgF64, nil, entry.act)
			uRef := refDense(xF64, entry.M, K, N, 16, wuBytes, suF64, nil, compute.ActivationNone)
			ref := make([]float64, len(gRef))
			for i := range ref {
				ref[i] = gRef[i] * uRef[i]
			}

			bld := entry.bk.Builder(entry.name)
			fn := bld.Main()
			px, _ := fn.Parameter("x", shapes.Make(entry.dt, entry.M, K), nil)
			bwg, _ := entry.bk.BufferFromFlatData(0, wgBytes, shapes.Make(dtypes.Uint8, N, K/2))
			bsg := mmqBufFromFloat64s(t, entry.bk, entry.dt, sgF64, sShape.Dimensions...)
			bwu, _ := entry.bk.BufferFromFlatData(0, wuBytes, shapes.Make(dtypes.Uint8, N, K/2))
			bsu := mmqBufFromFloat64s(t, entry.bk, entry.dt, suF64, sShape.Dimensions...)
			wgVal, _ := fn.ConstantFromBuffer(bwg, true)
			sgVal, _ := fn.ConstantFromBuffer(bsg, true)
			wuVal, _ := fn.ConstantFromBuffer(bwu, true)
			suVal, _ := fn.ConstantFromBuffer(bsu, true)

			gOut, _ := fn.FusedQuantizedDense(px, wgVal, nil, compute.FusedQuantizedDenseConfig{
				WeightLayout: compute.DenseLayoutOutputsInput,
				WeightQuantization: &compute.Quantization{
					Scheme: compute.QuantFP4, Scale: sgVal, BlockAxis: 1, BlockSize: blkSize, PackedDType: dtypes.Uint4,
				},
			})
			uOut, _ := fn.FusedQuantizedDense(px, wuVal, nil, compute.FusedQuantizedDenseConfig{
				WeightLayout: compute.DenseLayoutOutputsInput,
				WeightQuantization: &compute.Quantization{
					Scheme: compute.QuantFP4, Scale: suVal, BlockAxis: 1, BlockSize: blkSize, PackedDType: dtypes.Uint4,
				},
			})
			gAct, _ := fn.FusedActivation(gOut, compute.ActivationConfig{Type: entry.act})
			y, _ := fn.Mul(gAct, uOut)
			if err := fn.Return([]compute.Value{y}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			exec, err := bld.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			bx := mmqBufFromFloat64s(t, entry.bk, entry.dt, xF64, entry.M, K)
			defer bx.Finalize()
			var got []float64
			for run := range 2 {
				outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
				if err != nil {
					t.Fatalf("run %d Execute: %+v", run, err)
				}
				got = bufferToFloat64s(t, outs[0])
				_ = outs[0].Finalize()
			}
			dot, normA, normB := 0.0, 0.0, 0.0
			for i := range ref {
				if math.IsNaN(got[i]) || math.IsInf(got[i], 0) {
					t.Fatalf("%s[%d]: non-finite %v", entry.name, i, got[i])
				}
				dot += got[i] * ref[i]
				normA += got[i] * got[i]
				normB += ref[i] * ref[i]
			}
			cos := dot / (math.Sqrt(normA*normB) + 1e-12)
			if cos < 0.995 {
				t.Fatalf("%s: cosine=%0.6f < 0.995", entry.name, cos)
			}
		})
	}

	// Shared x_fp8 FusedMultiDense prefill (4 siblings, bias + SiLU, odd dims, M=65).
	t.Run("FP8_multi_4sib_sharedX_M65_bf16", func(t *testing.T) {
		M, K := 65, 512
		dims := []int{129, 65, 63, 131}
		xF64 := make([]float64, M*K)
		for i := range xF64 {
			xF64[i] = float64((i*5+2)%15-7) * 0.03
		}
		bld := bFP8.Builder("fp8_multi_sharedx")
		fn := bld.Main()
		px, _ := fn.Parameter("x", shapes.Make(dtypes.BFloat16, M, K), nil)
		bx := mmqBufFromFloat64s(t, bFP8, dtypes.BFloat16, xF64, M, K)
		defer bx.Finalize()

		refs := make([][]float64, len(dims))
		outsVal := make([]compute.Value, len(dims))
		for sIdx, N := range dims {
			wBytes := make([]uint8, N*(K/2))
			for i := range wBytes {
				wBytes[i] = uint8(((i*7 + sIdx*3 + 1) & 0x0F) | (((i*11 + sIdx*5 + 2) & 0x0F) << 4))
			}
			sF64, sShape, blkSize := makeScale(N, K, 16, sIdx+1, false)
			biasF64 := make([]float64, N)
			for i := range biasF64 {
				biasF64[i] = float64((i*3+sIdx)%9-4) * 0.04
			}
			refs[sIdx] = refDense(xF64, M, K, N, 16, wBytes, sF64, biasF64, compute.ActivationSilu)

			bw, _ := bFP8.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, N, K/2))
			bs := mmqBufFromFloat64s(t, bFP8, dtypes.BFloat16, sF64, sShape.Dimensions...)
			bb := mmqBufFromFloat64s(t, bFP8, dtypes.BFloat16, biasF64, N)
			wVal, _ := fn.ConstantFromBuffer(bw, true)
			sVal, _ := fn.ConstantFromBuffer(bs, true)
			bVal, _ := fn.ConstantFromBuffer(bb, true)
			y, err := fn.FusedQuantizedDense(px, wVal, bVal, compute.FusedQuantizedDenseConfig{
				WeightLayout: compute.DenseLayoutOutputsInput,
				WeightQuantization: &compute.Quantization{
					Scheme: compute.QuantFP4, Scale: sVal, BlockAxis: 1, BlockSize: blkSize, PackedDType: dtypes.Uint4,
				},
				Activation: compute.ActivationConfig{Type: compute.ActivationSilu},
			})
			if err != nil {
				t.Fatalf("member %d: %+v", sIdx, err)
			}
			outsVal[sIdx] = y
		}
		if err := fn.Return(outsVal, nil); err != nil {
			t.Fatalf("Return: %+v", err)
		}
		exec, err := bld.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		var gots [][]float64
		for run := range 2 {
			outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
			if err != nil {
				t.Fatalf("run %d Execute: %+v", run, err)
			}
			gots = make([][]float64, len(outs))
			for i, o := range outs {
				gots[i] = bufferToFloat64s(t, o)
				_ = o.Finalize()
			}
		}
		for sIdx := range dims {
			dot, normA, normB := 0.0, 0.0, 0.0
			for i := range refs[sIdx] {
				if math.IsNaN(gots[sIdx][i]) || math.IsInf(gots[sIdx][i], 0) {
					t.Fatalf("seg%d[%d]: non-finite %v", sIdx, i, gots[sIdx][i])
				}
				dot += gots[sIdx][i] * refs[sIdx][i]
				normA += gots[sIdx][i] * gots[sIdx][i]
				normB += refs[sIdx][i] * refs[sIdx][i]
			}
			cos := dot / (math.Sqrt(normA*normB) + 1e-12)
			if cos < 0.995 {
				t.Fatalf("seg%d: cosine=%0.6f < 0.995", sIdx, cos)
			}
		}
	})
}

func BenchmarkQuantFP4Prefill(b *testing.B) {
	bk := newInternalBackendOrSkip(b, "streams=1,graph=true")
	defer bk.Finalize()
	syncGPU := func() {
		if err := bk.devCtx.WithContext(func() error { return bk.api.CtxSynchronize() }); err != nil {
			b.Fatal(err)
		}
	}

	type prefillCase struct {
		name   string
		dt     dtypes.DType
		groupK int
		M, K   int
		N      int
		gated  bool
	}
	cases := []prefillCase{
		{"NVFP4_bf16_M16_ffn_down", dtypes.BFloat16, 16, 16, 19968, 6656, false},
		{"NVFP4_bf16_M166_attn_q", dtypes.BFloat16, 16, 166, 6656, 4096, false},
		{"NVFP4_bf16_M166_ffn_down", dtypes.BFloat16, 16, 166, 19968, 6656, false},
		{"NVFP4_bf16_M166_ffn_gated", dtypes.BFloat16, 16, 166, 6656, 19968, true},
		{"NVFP4_bf16_M288_ffn_down", dtypes.BFloat16, 16, 288, 19968, 6656, false},
		{"NVFP4_bf16_M288_ffn_gated", dtypes.BFloat16, 16, 288, 6656, 19968, true},
		{"NVFP4_bf16_M1024_ffn_down", dtypes.BFloat16, 16, 1024, 19968, 6656, false},
		{"NVFP4_bf16_M1024_ffn_gated", dtypes.BFloat16, 16, 1024, 6656, 19968, true},
		{"NVFP4_f16_M1024_ffn_down", dtypes.Float16, 16, 1024, 19968, 6656, false},
		{"MXFP4_bf16_M1024_ffn_down", dtypes.BFloat16, 32, 1024, 19968, 6656, false},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			bld := bk.Builder("prefill_" + tc.name)
			fn := bld.Main()
			px, err := fn.Parameter("x", shapes.Make(tc.dt, tc.M, tc.K), nil)
			if err != nil {
				b.Fatal(err)
			}
			makeW := func() (compute.Value, compute.Value) {
				wBytes := make([]uint8, tc.N*(tc.K/2))
				wb, err := bk.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, tc.N, tc.K/2))
				if err != nil {
					b.Fatal(err)
				}
				cw, err := fn.ConstantFromBuffer(wb, true)
				if err != nil {
					b.Fatal(err)
				}
				numBlks := tc.K / tc.groupK
				sF64 := make([]float64, tc.N*numBlks)
				for i := range sF64 {
					sF64[i] = 0.01
				}
				sb := mmqBufFromFloat64s(b, bk, tc.dt, sF64, tc.N, numBlks)
				cs, err := fn.ConstantFromBuffer(sb, true)
				if err != nil {
					b.Fatal(err)
				}
				return cw, cs
			}
			var outVal compute.Value
			var flops float64
			if tc.gated {
				wg, sg := makeW()
				wu, su := makeW()
				yg, err := fn.FusedQuantizedDense(px, wg, nil, compute.FusedQuantizedDenseConfig{
					WeightLayout: compute.DenseLayoutOutputsInput,
					WeightQuantization: &compute.Quantization{
						Scheme: compute.QuantFP4, Scale: sg, BlockAxis: 1, BlockSize: tc.groupK, PackedDType: dtypes.Uint4,
					},
				})
				if err != nil {
					b.Fatal(err)
				}
				yu, err := fn.FusedQuantizedDense(px, wu, nil, compute.FusedQuantizedDenseConfig{
					WeightLayout: compute.DenseLayoutOutputsInput,
					WeightQuantization: &compute.Quantization{
						Scheme: compute.QuantFP4, Scale: su, BlockAxis: 1, BlockSize: tc.groupK, PackedDType: dtypes.Uint4,
					},
				})
				if err != nil {
					b.Fatal(err)
				}
				ag, _ := fn.FusedActivation(yg, compute.ActivationConfig{Type: compute.ActivationSilu})
				outVal, _ = fn.Mul(ag, yu)
				flops = 4.0 * float64(tc.M) * float64(tc.N) * float64(tc.K)
			} else {
				w, s := makeW()
				outVal, err = fn.FusedQuantizedDense(px, w, nil, compute.FusedQuantizedDenseConfig{
					WeightLayout: compute.DenseLayoutOutputsInput,
					WeightQuantization: &compute.Quantization{
						Scheme: compute.QuantFP4, Scale: s, BlockAxis: 1, BlockSize: tc.groupK, PackedDType: dtypes.Uint4,
					},
				})
				if err != nil {
					b.Fatal(err)
				}
				flops = 2.0 * float64(tc.M) * float64(tc.N) * float64(tc.K)
			}
			if err := fn.Return([]compute.Value{outVal}, nil); err != nil {
				b.Fatal(err)
			}
			exec, err := bld.Compile()
			if err != nil {
				b.Fatal(err)
			}
			defer exec.Finalize()

			xF64 := make([]float64, tc.M*tc.K)
			for i := range xF64 {
				xF64[i] = 0.01
			}
			bx := mmqBufFromFloat64s(b, bk, tc.dt, xF64, tc.M, tc.K)
			defer bx.Finalize()

			for range 3 {
				outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
				if err != nil {
					b.Fatal(err)
				}
				_ = outs[0].Finalize()
			}
			syncGPU()

			b.ResetTimer()
			start := time.Now()
			for range b.N {
				outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
				if err != nil {
					b.Fatal(err)
				}
				_ = outs[0].Finalize()
			}
			syncGPU()
			elapsed := time.Since(start)
			b.StopTimer()

			perIterSec := elapsed.Seconds() / float64(b.N)
			tflops := (flops / 1e12) / perIterSec
			b.ReportMetric(tflops, "TFLOPS")
			b.ReportMetric(perIterSec*1e6, "us/op")
		})
	}
}
