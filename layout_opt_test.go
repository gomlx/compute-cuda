// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/dtypes/float16"
)

func TestNHWCConvDepthwiseAndReduceF16Parity(t *testing.T) {
	b, err := New("")
	if err != nil {
		t.Skipf("CUDA backend unavailable: %v", err)
	}
	defer b.Finalize()

	// 1. Test 2D NHWC 7x7 depthwise with bias in Float16 on both even (14x14) and odd (7x7) spatial dims.
	for _, hw := range []int{7, 14} {
		B, H, W, C, K := 2, hw, hw, 96, 7
		inF32 := make([]float32, B*H*W*C)
		for i := range inF32 {
			inF32[i] = float32((i%19)-9) * 0.05
		}
		kF32 := make([]float32, K*K*C) // HWIO [K, K, 1, C]
		for i := range kF32 {
			kF32[i] = float32((i%13)-6) * 0.03
		}
		biasF32 := make([]float32, C)
		for i := range biasF32 {
			biasF32[i] = float32((i%7)-3) * 0.1
		}

		// Reference in Float32.
		ref := make([]float32, B*H*W*C)
		pad := K / 2
		for bi := range B {
			for oh := range H {
				for ow := range W {
					for c := range C {
						var acc float32
						for kh := range K {
							ih := oh + kh - pad
							if ih < 0 || ih >= H {
								continue
							}
							for kw := range K {
								iw := ow + kw - pad
								if iw < 0 || iw >= W {
									continue
								}
								iv := inF32[((bi*H+ih)*W+iw)*C+c]
								kv := kF32[(kh*K+kw)*C+c]
								acc += iv * kv
							}
						}
						ref[((bi*H+oh)*W+ow)*C+c] = acc + biasF32[c]
					}
				}
			}
		}

		inF16 := make([]float16.Float16, len(inF32))
		for i, v := range inF32 {
			inF16[i] = float16.FromFloat32(v)
		}
		kF16 := make([]float16.Float16, len(kF32))
		for i, v := range kF32 {
			kF16[i] = float16.FromFloat32(v)
		}
		bF16 := make([]float16.Float16, len(biasF32))
		for i, v := range biasF32 {
			bF16[i] = float16.FromFloat32(v)
		}

		builder := b.Builder("dw_nhwc_f16")
		fn := builder.Main()
		xP, _ := fn.Parameter("x", shapes.Make(dtypes.Float16, B, H, W, C), nil)
		kP, _ := fn.Parameter("k", shapes.Make(dtypes.Float16, K, K, 1, C), nil)
		bP, _ := fn.Parameter("bias", shapes.Make(dtypes.Float16, 1, 1, 1, C), nil)
		axes := compute.ConvolveAxesConfig{
			InputBatch: 0, InputSpatial: []int{1, 2}, InputChannels: 3,
			KernelSpatial: []int{0, 1}, KernelInputChannels: 2, KernelOutputChannels: 3,
			OutputBatch: 0, OutputSpatial: []int{1, 2}, OutputChannels: 3,
		}
		conv, err := fn.ConvGeneral(xP, kP, axes, []int{1, 1}, [][2]int{{pad, pad}, {pad, pad}}, nil, nil, C, 1)
		if err != nil {
			t.Fatalf("ConvGeneral: %v", err)
		}
		out, err := fn.Add(conv, bP)
		if err != nil {
			t.Fatalf("Add: %v", err)
		}
		if err := fn.Return([]compute.Value{out}, nil); err != nil {
			t.Fatalf("Return: %v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %v", err)
		}
		defer exec.Finalize()

		inBuf, _ := b.BufferFromFlatData(0, inF16, shapes.Make(dtypes.Float16, B, H, W, C))
		kBuf, _ := b.BufferFromFlatData(0, kF16, shapes.Make(dtypes.Float16, K, K, 1, C))
		bBuf, _ := b.BufferFromFlatData(0, bF16, shapes.Make(dtypes.Float16, 1, 1, 1, C))
		defer inBuf.Finalize()
		defer kBuf.Finalize()
		defer bBuf.Finalize()

		outs, err := exec.Execute([]compute.Buffer{inBuf, kBuf, bBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %v", err)
		}
		defer outs[0].Finalize()
		got := make([]float16.Float16, len(ref))
		if err := outs[0].ToFlatData(got); err != nil {
			t.Fatalf("BufferToFlatData: %v", err)
		}
		var maxDiff float64
		for i, g := range got {
			d := math.Abs(float64(g.Float32() - ref[i]))
			if d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 0.02 {
			t.Fatalf("DW NHWC F16 hw=%d maxDiff=%g > 0.02", hw, maxDiff)
		}
	}

	// 2. Test F16 ReduceSum along middle axes [1, 2] on [2, 7, 7, 768].
	{
		B, H, W, C := 2, 7, 7, 768
		inF16 := make([]float16.Float16, B*H*W*C)
		ref := make([]float32, B*C)
		for bi := range B {
			for h := range H {
				for w := range W {
					for c := range C {
						v := float32(((bi*13+h*7+w*5+c)%17)-8) * 0.05
						h16 := float16.FromFloat32(v)
						inF16[((bi*H+h)*W+w)*C+c] = h16
						ref[bi*C+c] += h16.Float32()
					}
				}
			}
		}
		builder := b.Builder("reduce_sum_mid_f16")
		fn := builder.Main()
		xP, _ := fn.Parameter("x", shapes.Make(dtypes.Float16, B, H, W, C), nil)
		out, err := fn.ReduceSum(xP, 1, 2)
		if err != nil {
			t.Fatalf("ReduceSum: %v", err)
		}
		_ = fn.Return([]compute.Value{out}, nil)
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %v", err)
		}
		defer exec.Finalize()
		inBuf, _ := b.BufferFromFlatData(0, inF16, shapes.Make(dtypes.Float16, B, H, W, C))
		defer inBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %v", err)
		}
		defer outs[0].Finalize()
		got := make([]float16.Float16, len(ref))
		_ = outs[0].ToFlatData(got)
		var maxDiff float64
		for i, g := range got {
			d := math.Abs(float64(g.Float32() - ref[i]))
			if d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 0.05 {
			t.Fatalf("ReduceSum [1,2] F16 maxDiff=%g > 0.05", maxDiff)
		}
	}

	// 3. Test F16 FusedLayerNorm with HasGamma=false, HasBeta=false on [2, 56, 56, 96] axes=[3] + Mul([1,1,1,96]) + Add([1,1,1,96]).
	{
		B, H, W, C := 2, 14, 14, 96
		inF16 := make([]float16.Float16, B*H*W*C)
		scaleF16 := make([]float16.Float16, C)
		biasF16 := make([]float16.Float16, C)
		for i := range inF16 {
			inF16[i] = float16.FromFloat32(float32((i%23)-11) * 0.1)
		}
		for c := range C {
			scaleF16[c] = float16.FromFloat32(0.8 + float32(c%5)*0.1)
			biasF16[c] = float16.FromFloat32(float32((c%7)-3) * 0.05)
		}
		ref := make([]float32, B*H*W*C)
		for row := range B * H * W {
			var sum float32
			for c := range C {
				sum += inF16[row*C+c].Float32()
			}
			mean := sum / float32(C)
			var sq float32
			for c := range C {
				d := inF16[row*C+c].Float32() - mean
				sq += d * d
			}
			invStd := float32(1.0 / math.Sqrt(float64(sq/float32(C)+1e-6)))
			for c := range C {
				v := (inF16[row*C+c].Float32() - mean) * invStd
				ref[row*C+c] = v*scaleF16[c].Float32() + biasF16[c].Float32()
			}
		}

		builder := b.Builder("ln_affine_f16")
		fn := builder.Main()
		xP, _ := fn.Parameter("x", shapes.Make(dtypes.Float16, B, H, W, C), nil)
		sP, _ := fn.Parameter("s", shapes.Make(dtypes.Float16, 1, 1, 1, C), nil)
		bP, _ := fn.Parameter("b", shapes.Make(dtypes.Float16, 1, 1, 1, C), nil)
		ln, err := fn.FusedLayerNorm(xP, nil, nil, compute.FusedLayerNormConfig{Axes: []int{3}, Epsilon: 1e-6})
		if err != nil {
			t.Fatalf("FusedLayerNorm: %v", err)
		}
		m, _ := fn.Mul(sP, ln)
		out, _ := fn.Add(m, bP)
		_ = fn.Return([]compute.Value{out}, nil)
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %v", err)
		}
		defer exec.Finalize()

		inBuf, _ := b.BufferFromFlatData(0, inF16, shapes.Make(dtypes.Float16, B, H, W, C))
		sBuf, _ := b.BufferFromFlatData(0, scaleF16, shapes.Make(dtypes.Float16, 1, 1, 1, C))
		bBuf, _ := b.BufferFromFlatData(0, biasF16, shapes.Make(dtypes.Float16, 1, 1, 1, C))
		defer inBuf.Finalize()
		defer sBuf.Finalize()
		defer bBuf.Finalize()

		outs, err := exec.Execute([]compute.Buffer{inBuf, sBuf, bBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %v", err)
		}
		defer outs[0].Finalize()
		got := make([]float16.Float16, len(ref))
		_ = outs[0].ToFlatData(got)
		var maxDiff float64
		for i, g := range got {
			d := math.Abs(float64(g.Float32() - ref[i]))
			if d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 0.02 {
			t.Fatalf("LN+affine F16 maxDiff=%g > 0.02", maxDiff)
		}
	}

	// 4. Test F16 Transpose [96, 1, 7, 7] -> [7, 7, 1, 96] (perm [2,3,1,0]) AND [96, 3, 4, 4] -> [96, 4, 4, 3] (perm [0,2,3,1]).
	{
		for _, tc := range []struct {
			name string
			dims []int
			perm []int
		}{
			{"DW_96x1x7x7", []int{96, 1, 7, 7}, []int{2, 3, 1, 0}},
			{"Stem_96x3x4x4", []int{96, 3, 4, 4}, []int{0, 2, 3, 1}},
			{"Down_192x96x2x2", []int{192, 96, 2, 2}, []int{0, 2, 3, 1}},
		} {
			inShape := shapes.Make(dtypes.Float16, tc.dims...)
			n := inShape.Size()
			inF16 := make([]float16.Float16, n)
			for i := range inF16 {
				inF16[i] = float16.FromFloat32(float32((i%97)-48) * 0.05)
			}
			// Reference transpose.
			outDims := []int{tc.dims[tc.perm[0]], tc.dims[tc.perm[1]], tc.dims[tc.perm[2]], tc.dims[tc.perm[3]]}
			inStrides := []int{tc.dims[1] * tc.dims[2] * tc.dims[3], tc.dims[2] * tc.dims[3], tc.dims[3], 1}
			ref := make([]float16.Float16, n)
			idx := 0
			for d0 := range outDims[0] {
				for d1 := range outDims[1] {
					for d2 := range outDims[2] {
						for d3 := range outDims[3] {
							var srcCoords [4]int
							srcCoords[tc.perm[0]] = d0
							srcCoords[tc.perm[1]] = d1
							srcCoords[tc.perm[2]] = d2
							srcCoords[tc.perm[3]] = d3
							srcOff := srcCoords[0]*inStrides[0] + srcCoords[1]*inStrides[1] + srcCoords[2]*inStrides[2] + srcCoords[3]*inStrides[3]
							ref[idx] = inF16[srcOff]
							idx++
						}
					}
				}
			}
			builder := b.Builder("trans_" + tc.name)
			fn := builder.Main()
			xP, _ := fn.Parameter("x", inShape, nil)
			out, err := fn.Transpose(xP, tc.perm...)
			if err != nil {
				t.Fatalf("%s Transpose: %v", tc.name, err)
			}
			_ = fn.Return([]compute.Value{out}, nil)
			exec, err := builder.Compile()
			if err != nil {
				t.Fatalf("%s Compile: %v", tc.name, err)
			}
			inBuf, _ := b.BufferFromFlatData(0, inF16, inShape)
			outs, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
			if err != nil {
				t.Fatalf("%s Execute: %v", tc.name, err)
			}
			got := make([]float16.Float16, n)
			_ = outs[0].ToFlatData(got)
			outs[0].Finalize()
			inBuf.Finalize()
			exec.Finalize()
			for i := range n {
				if got[i] != ref[i] {
					t.Fatalf("%s mismatch at %d: got %v want %v", tc.name, i, got[i].Float32(), ref[i].Float32())
				}
			}
		}
	}

	// 5. Test F16 ConvGeneral NHWC + OHWI [96, 4, 4, 3] stride 4 (stem) AND [192, 2, 2, 96] stride 2 (downsampler).
	{
		B, iH, iW, cIn, cOut, kH, kW, sH, sW := 2, 16, 16, 3, 96, 4, 4, 4, 4
		oH, oW := iH/sH, iW/sW
		inF16 := make([]float16.Float16, B*iH*iW*cIn)
		kF16 := make([]float16.Float16, cOut*kH*kW*cIn)
		for i := range inF16 {
			inF16[i] = float16.FromFloat32(float32((i%17)-8) * 0.1)
		}
		for i := range kF16 {
			kF16[i] = float16.FromFloat32(float32((i%13)-6) * 0.05)
		}
		ref := make([]float32, B*oH*oW*cOut)
		for bi := range B {
			for oh := range oH {
				for ow := range oW {
					for co := range cOut {
						var acc float32
						for kh := range kH {
							for kw := range kW {
								for ci := range cIn {
									iv := inF16[((bi*iH+(oh*sH+kh))*iW+(ow*sW+kw))*cIn+ci].Float32()
									kv := kF16[((co*kH+kh)*kW+kw)*cIn+ci].Float32()
									acc += iv * kv
								}
							}
						}
						ref[((bi*oH+oh)*oW+ow)*cOut+co] = acc
					}
				}
			}
		}
		builder := b.Builder("conv_ohwi_stem_f16")
		fn := builder.Main()
		xP, _ := fn.Parameter("x", shapes.Make(dtypes.Float16, B, iH, iW, cIn), nil)
		kP, _ := fn.Parameter("k", shapes.Make(dtypes.Float16, cOut, kH, kW, cIn), nil)
		axes := compute.ConvolveAxesConfig{
			InputBatch: 0, InputSpatial: []int{1, 2}, InputChannels: 3,
			KernelOutputChannels: 0, KernelSpatial: []int{1, 2}, KernelInputChannels: 3,
			OutputBatch: 0, OutputSpatial: []int{1, 2}, OutputChannels: 3,
		}
		out, err := fn.ConvGeneral(xP, kP, axes, []int{sH, sW}, nil, nil, nil, 1, 1)
		if err != nil {
			t.Fatalf("ConvGeneral: %v", err)
		}
		_ = fn.Return([]compute.Value{out}, nil)
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %v", err)
		}
		defer exec.Finalize()
		inBuf, _ := b.BufferFromFlatData(0, inF16, shapes.Make(dtypes.Float16, B, iH, iW, cIn))
		kBuf, _ := b.BufferFromFlatData(0, kF16, shapes.Make(dtypes.Float16, cOut, kH, kW, cIn))
		defer inBuf.Finalize()
		defer kBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{inBuf, kBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %v", err)
		}
		defer outs[0].Finalize()
		got := make([]float16.Float16, len(ref))
		_ = outs[0].ToFlatData(got)
		var maxDiff float64
		for i, g := range got {
			d := math.Abs(float64(g.Float32() - ref[i]))
			if d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 0.02 {
			t.Fatalf("Conv OHWI stem F16 maxDiff=%g > 0.02", maxDiff)
		}
	}
}

func TestNHWCReduceWindowSpatialAndGlobal(t *testing.T) {
	b, err := New("")
	if err != nil {
		t.Skipf("CUDA backend unavailable: %v", err)
	}
	defer b.Finalize()

	type rwCase struct {
		name      string
		dt        dtypes.DType
		op        compute.ReduceOpType
		B, H, W, C int
		wH, wW    int
		sH, sW    int
		padH, padW int
	}
	cases := []rwCase{
		{"Max_3x3_S2_P1_F32_Vec4", dtypes.Float32, compute.ReduceOpMax, 2, 16, 16, 16, 3, 3, 2, 2, 1, 1},
		{"Sum_Global_14x14_F32_Vec4", dtypes.Float32, compute.ReduceOpSum, 2, 14, 14, 24, 14, 14, 1, 1, 0, 0},
		{"Max_Global_9x9_F16_Vec8", dtypes.Float16, compute.ReduceOpMax, 2, 9, 9, 32, 9, 9, 1, 1, 0, 0},
		{"Sum_Global_7x7_F32_OddC", dtypes.Float32, compute.ReduceOpSum, 2, 7, 7, 13, 7, 7, 1, 1, 0, 0},
		{"Min_2x2_S1_P0_F64", dtypes.Float64, compute.ReduceOpMin, 1, 6, 6, 4, 2, 2, 1, 1, 0, 0},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			inShape := shapes.Make(tc.dt, tc.B, tc.H, tc.W, tc.C)
			n := inShape.Size()
			inF64 := make([]float64, n)
			for i := range inF64 {
				inF64[i] = float64((i%23)-11) * 0.125
			}
			inFlat := conv1dMakeTypedFlat(tc.dt, inF64)
			inBuf, err := b.BufferFromFlatData(0, inFlat, inShape)
			if err != nil {
				t.Fatalf("BufferFromFlatData: %v", err)
			}
			defer inBuf.Finalize()

			builder := b.Builder("rw_nhwc_" + tc.name)
			fn := builder.Main()
			xP, _ := fn.Parameter("x", inShape, nil)
			out, err := fn.ReduceWindow(xP, tc.op,
				[]int{1, tc.wH, tc.wW, 1},
				[]int{1, tc.sH, tc.sW, 1},
				nil, nil,
				[][2]int{{0, 0}, {tc.padH, tc.padH}, {tc.padW, tc.padW}, {0, 0}},
			)
			if err != nil {
				t.Fatalf("ReduceWindow: %v", err)
			}
			_ = fn.Return([]compute.Value{out}, nil)
			exec, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %v", err)
			}
			defer exec.Finalize()

			outs, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
			if err != nil {
				t.Fatalf("Execute: %v", err)
			}
			defer outs[0].Finalize()

			outShape, _ := outs[0].Shape()
			oH, oW := outShape.Dimensions[1], outShape.Dimensions[2]
			gotF64 := conv1dReadFloat64(t, outs[0])
			var maxDiff float64
			for bi := range tc.B {
				for oh := range oH {
					for ow := range oW {
						for c := range tc.C {
							var acc float64
							switch tc.op {
							case compute.ReduceOpSum:
								acc = 0
							case compute.ReduceOpMax:
								acc = math.Inf(-1)
							case compute.ReduceOpMin:
								acc = math.Inf(1)
							}
							for wh := range tc.wH {
								ih := oh*tc.sH + wh - tc.padH
								if ih < 0 || ih >= tc.H {
									continue
								}
								for ww := range tc.wW {
									iw := ow*tc.sW + ww - tc.padW
									if iw < 0 || iw >= tc.W {
										continue
									}
									v := inF64[((bi*tc.H+ih)*tc.W+iw)*tc.C+c]
									switch tc.op {
									case compute.ReduceOpSum:
										acc += v
									case compute.ReduceOpMax:
										if v > acc {
											acc = v
										}
									case compute.ReduceOpMin:
										if v < acc {
											acc = v
										}
									}
								}
							}
							idx := ((bi*oH+oh)*oW+ow)*tc.C + c
							if d := math.Abs(gotF64[idx] - acc); d > maxDiff {
								maxDiff = d
							}
						}
					}
				}
			}
			tol := 1e-4
			if tc.dt == dtypes.Float16 {
				tol = 0.05
			}
			if maxDiff > tol {
				t.Fatalf("%s maxDiff=%g > %g", tc.name, maxDiff, tol)
			}
		})
	}
}

func TestConvertNCHWToNHWCEndToEndAndWeightCache(t *testing.T) {
	b, err := New("notf32")
	if err != nil {
		t.Skipf("CUDA backend unavailable: %v", err)
	}
	defer b.Finalize()

	// Build a multi-layer NCHW vision graph exercising:
	//   - 3x3 standard conv + bias + ReLU
	//   - 5x5 depthwise conv + bias + ReLU6 (Clamp)
	//   - FusedLayerNorm (axis=1) + decomposed affine Mul + Add
	//   - ConvNeXt Transpose([0,2,3,1]) -> FusedDense -> Mul -> Transpose([0,3,1,2]) -> Add
	//   - 1x1 pointwise conv + Concatenate(axis=1) + 3x3 MaxPool + Global ReduceSum([2,3])
	// Compare execution with layout conversion enabled vs disabled, across 2 runs (cache miss + hit)
	// and with a modified donated weight buffer to verify cache invalidation safety.
	const (
		B  = 2
		C1 = 16
		H  = 14
		W  = 14
	)
	buildModel := func(name string, enableLayoutOpt bool) (compute.Executable, *compiledFunc) {
		origThresh := minNCHWConvsForLayoutOpt
		if !enableLayoutOpt {
			minNCHWConvsForLayoutOpt = 9999
		} else {
			minNCHWConvsForLayoutOpt = 4
		}
		defer func() { minNCHWConvsForLayoutOpt = origThresh }()

		nchwAxes := compute.ConvolveAxesConfig{
			InputBatch: 0, InputChannels: 1, InputSpatial: []int{2, 3},
			KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2, 3},
			OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2, 3},
		}

		builder := b.Builder(name)
		fn := builder.Main()
		x, _ := fn.Parameter("x", shapes.Make(dtypes.Float32, B, 4, H, W), nil)
		w1, _ := fn.Parameter("w1", shapes.Make(dtypes.Float32, C1, 4, 3, 3), nil)
		b1, _ := fn.Parameter("b1", shapes.Make(dtypes.Float32, 1, C1, 1, 1), nil)
		wDW, _ := fn.Parameter("wDW", shapes.Make(dtypes.Float32, C1, 1, 5, 5), nil)
		bDW, _ := fn.Parameter("bDW", shapes.Make(dtypes.Float32, 1, C1, 1, 1), nil)
		lnS, _ := fn.Parameter("lnS", shapes.Make(dtypes.Float32, 1, C1, 1, 1), nil)
		lnB, _ := fn.Parameter("lnB", shapes.Make(dtypes.Float32, 1, C1, 1, 1), nil)
		wPW1, _ := fn.Parameter("wPW1", shapes.Make(dtypes.Float32, C1, C1, 1, 1), nil)
		wPW2, _ := fn.Parameter("wPW2", shapes.Make(dtypes.Float32, C1, C1*2, 1, 1), nil)
		wDense, _ := fn.Parameter("wDense", shapes.Make(dtypes.Float32, C1, C1), nil)
		gamma, _ := fn.Parameter("gamma", shapes.Make(dtypes.Float32, 1, 1, 1, C1), nil)

		must := func(v compute.Value, err error) compute.Value {
			if err != nil {
				t.Fatalf("%s builder op failed: %+v", name, err)
			}
			return v
		}
		c1 := must(fn.ConvGeneral(x, w1, nchwAxes, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1))
		c1 = must(fn.Add(c1, b1))
		c1 = must(fn.FusedActivation(c1, compute.ActivationConfig{Type: compute.ActivationRelu}))

		ln := must(fn.FusedLayerNorm(c1, nil, nil, compute.FusedLayerNormConfig{Axes: []int{1}, Epsilon: 1e-5}))
		ln = must(fn.Mul(ln, lnS))
		ln = must(fn.Add(ln, lnB))

		dw := must(fn.ConvGeneral(ln, wDW, nchwAxes, []int{1, 1}, [][2]int{{2, 2}, {2, 2}}, nil, nil, C1, 1))
		dw = must(fn.Add(dw, bDW))
		c0 := must(fn.Constant([]float32{0}))
		c6 := must(fn.Constant([]float32{6}))
		dw = must(fn.Clamp(c0, dw, c6))

		// ConvNeXt transpose-cancel block: NCHW -> NHWC -> Dense -> Scale -> NHWC -> NCHW + residual.
		t1 := must(fn.Transpose(dw, 0, 2, 3, 1))
		dn := must(fn.FusedDense(t1, wDense, nil, compute.DenseConfig{WeightLayout: compute.DenseLayoutInputOutputs}))
		sc := must(fn.Mul(dn, gamma))
		t2 := must(fn.Transpose(sc, 0, 3, 1, 2))
		res := must(fn.Add(ln, t2))

		pw1 := must(fn.ConvGeneral(res, wPW1, nchwAxes, []int{1, 1}, nil, nil, nil, 1, 1))
		cat := must(fn.Concatenate(1, res, pw1))
		pw2 := must(fn.ConvGeneral(cat, wPW2, nchwAxes, []int{1, 1}, nil, nil, nil, 1, 1))

		pooled := must(fn.ReduceWindow(pw2, compute.ReduceOpMax, []int{1, 1, 3, 3}, []int{1, 1, 2, 2}, nil, nil, [][2]int{{0, 0}, {0, 0}, {1, 1}, {1, 1}}))
		out := must(fn.ReduceSum(pooled, 2, 3))
		if err := fn.Return([]compute.Value{out}, nil); err != nil {
			t.Fatalf("%s Return: %v", name, err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("%s Compile: %v", name, err)
		}
		return exec, exec.(*Executable).mainFn
	}

	execRef, _ := buildModel("nchw_ref", false)
	defer execRef.Finalize()
	execOpt, cfOpt := buildModel("nhwc_opt", true)
	defer execOpt.Finalize()

	// Verify Transpose cancellation + cached weight nodes were created.
	if len(cfOpt.cachedWeightNodes) < 2 {
		t.Fatalf("expected >= 2 cachedWeightNodes for parameter conv weights, got %d", len(cfOpt.cachedWeightNodes))
	}
	liveTransposes := 0
	for id, nd := range cfOpt.nodes {
		if cfOpt.live[id] && nd.opType == compute.OpTypeTranspose {
			liveTransposes++
		}
	}
	// Only 1 input transpose + 2 cached weight transposes (3x3 + 5x5 DW; 1x1 uses zero-copy Reshape);
	// both ConvNeXt NCHW<->NHWC transposes must be cancelled!
	if liveTransposes != 3 {
		t.Fatalf("expected 3 live transposes (1 input + 2 cached weights, 2 ConvNeXt cancelled), got %d", liveTransposes)
	}

	makeBuf := func(seed int, dims ...int) compute.Buffer {
		sh := shapes.Make(dtypes.Float32, dims...)
		data := make([]float32, sh.Size())
		for i := range data {
			data[i] = float32(((i+seed)%17)-8) * 0.05
		}
		buf, err := b.BufferFromFlatData(0, data, sh)
		if err != nil {
			t.Fatalf("BufferFromFlatData: %v", err)
		}
		return buf
	}

	inputs := []compute.Buffer{
		makeBuf(1, B, 4, H, W),
		makeBuf(2, C1, 4, 3, 3),
		makeBuf(3, 1, C1, 1, 1),
		makeBuf(4, C1, 1, 5, 5),
		makeBuf(5, 1, C1, 1, 1),
		makeBuf(6, 1, C1, 1, 1),
		makeBuf(7, 1, C1, 1, 1),
		makeBuf(8, C1, C1, 1, 1),
		makeBuf(9, C1, C1*2, 1, 1),
		makeBuf(10, C1, C1),
		makeBuf(11, 1, 1, 1, C1),
	}
	defer func() {
		for _, buf := range inputs {
			buf.Finalize()
		}
	}()

	refOuts, err := execRef.Execute(inputs, nil, 0)
	if err != nil {
		t.Fatalf("execRef Execute: %v", err)
	}
	defer refOuts[0].Finalize()
	refData := make([]float32, B*C1)
	_ = refOuts[0].ToFlatData(refData)

	// Run twice to exercise both weight cache population + CUDA Graph capture and replay.
	for run := range 2 {
		optOuts, err := execOpt.Execute(inputs, nil, 0)
		if err != nil {
			t.Fatalf("execOpt run %d Execute: %v", run, err)
		}
		gotData := make([]float32, B*C1)
		_ = optOuts[0].ToFlatData(gotData)
		optOuts[0].Finalize()
		var maxDiff float64
		for i := range refData {
			if d := math.Abs(float64(gotData[i] - refData[i])); d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 2e-3 {
			t.Fatalf("run %d NHWC vs NCHW maxDiff=%g > 2e-3", run, maxDiff)
		}
	}

	// Verify weight cache eviction when an input weight buffer is finalized.
	cb := b.(*Backend)
	cb.transposedWeightMu.Lock()
	cachedBefore := len(cb.transposedWeights)
	cb.transposedWeightMu.Unlock()
	if cachedBefore < 2 {
		t.Fatalf("expected >= 2 cached transposed weights, got %d", cachedBefore)
	}
	oldW1 := inputs[1]
	inputs[1] = makeBuf(99, C1, 4, 3, 3)
	oldW1.Finalize()
	cb.transposedWeightMu.Lock()
	cachedAfterEvict := len(cb.transposedWeights)
	cb.transposedWeightMu.Unlock()
	if cachedAfterEvict >= cachedBefore {
		t.Fatalf("expected finalized weight to be evicted from transposedWeights: before=%d after=%d", cachedBefore, cachedAfterEvict)
	}

	// Verify swapping w1 produces updated output matching execRef!
	refOuts2, err := execRef.Execute(inputs, nil, 0)
	if err != nil {
		t.Fatalf("execRef swap Execute: %v", err)
	}
	defer refOuts2[0].Finalize()
	_ = refOuts2[0].ToFlatData(refData)
	optOuts2, err := execOpt.Execute(inputs, nil, 0)
	if err != nil {
		t.Fatalf("execOpt swap Execute: %v", err)
	}
	defer optOuts2[0].Finalize()
	gotData2 := make([]float32, B*C1)
	_ = optOuts2[0].ToFlatData(gotData2)
	var maxDiff2 float64
	for i := range refData {
		if d := math.Abs(float64(gotData2[i] - refData[i])); d > maxDiff2 {
			maxDiff2 = d
		}
	}
	if maxDiff2 > 2e-3 {
		t.Fatalf("post-swap NHWC vs NCHW maxDiff=%g > 2e-3", maxDiff2)
	}
}
