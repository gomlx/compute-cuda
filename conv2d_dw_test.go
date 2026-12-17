// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func conv2dDWReference(
	inF64, kF64 []float64,
	isNCHW, isOIHW bool,
	B, iH, iW, cIn, oH, oW, cOut, kH, kW, sH, sW, pH, pW, dH, dW int,
) []float64 {
	mult := cOut / cIn
	out := make([]float64, B*cOut*oH*oW)
	for b := range B {
		for co := range cOut {
			ci := co / mult
			for oh := range oH {
				for ow := range oW {
					var sum float64
					for kh := range kH {
						ih := oh*sH + kh*dH - pH
						if ih < 0 || ih >= iH {
							continue
						}
						for kw := range kW {
							iw := ow*sW + kw*dW - pW
							if iw < 0 || iw >= iW {
								continue
							}
							var inIdx, kIdx int
							if isNCHW {
								inIdx = ((b*cIn+ci)*iH+ih)*iW + iw
							} else {
								inIdx = ((b*iH+ih)*iW+iw)*cIn + ci
							}
							if isOIHW {
								kIdx = (co*kH+kh)*kW + kw
							} else {
								kIdx = (kh*kW+kw)*cOut + co
							}
							sum += inF64[inIdx] * kF64[kIdx]
						}
					}
					var outIdx int
					if isNCHW {
						outIdx = ((b*cOut+co)*oH+oh)*oW + ow
					} else {
						outIdx = ((b*oH+oh)*oW+ow)*cOut + co
					}
					out[outIdx] = sum
				}
			}
		}
	}
	return out
}

func TestConv2DDepthwiseFastPaths(t *testing.T) {
	b, err := New("")
	if err != nil {
		t.Skipf("skipping CUDA test: %v", err)
	}
	defer b.Finalize()

	type tc struct {
		name           string
		dt             dtypes.DType
		isNCHW         bool
		isOIHW         bool
		B, iH, iW      int
		cIn, mult      int
		kH, kW         int
		sH, sW         int
		pHLow, pHHigh  int
		pWLow, pWHigh  int
		dH, dW         int
	}
	cases := []tc{
		// ConvNeXt 7x7 NCHW smem path (oW >= 20)
		{"NCHW_7x7_S1_F32_Smem", dtypes.Float32, true, true, 2, 28, 28, 8, 1, 7, 7, 1, 1, 3, 3, 3, 3, 1, 1},
		{"NCHW_7x7_S1_F16_Smem", dtypes.Float16, true, true, 2, 28, 28, 8, 1, 7, 7, 1, 1, 3, 3, 3, 3, 1, 1},
		{"NCHW_7x7_S1_BF16_Smem", dtypes.BFloat16, true, true, 2, 24, 24, 6, 1, 7, 7, 1, 1, 3, 3, 3, 3, 1, 1},
		// MobileNet 3x3 s1/s2 and 5x5 NCHW smem + general small-map paths
		{"NCHW_3x3_S1_F32_Smem", dtypes.Float32, true, true, 2, 35, 37, 12, 1, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
		{"NCHW_3x3_S2_AsymPad_F32_Smem", dtypes.Float32, true, true, 2, 56, 56, 8, 1, 3, 3, 2, 2, 0, 1, 0, 1, 1, 1},
		{"NCHW_5x5_S1_F64_Smem", dtypes.Float64, true, true, 1, 24, 24, 4, 1, 5, 5, 1, 1, 2, 2, 2, 2, 1, 1},
		{"NCHW_7x7_S1_Small14_F32", dtypes.Float32, true, true, 2, 14, 14, 16, 1, 7, 7, 1, 1, 3, 3, 3, 3, 1, 1},
		{"NCHW_5x5_S2_Small7_F16", dtypes.Float16, true, true, 2, 14, 14, 16, 1, 5, 5, 2, 2, 2, 2, 2, 2, 1, 1},
		{"NCHW_7x7_S1_56x56_F16_SmemR4", dtypes.Float16, true, true, 1, 56, 56, 8, 1, 7, 7, 1, 1, 3, 3, 3, 3, 1, 1},
		{"NCHW_5x5_S1_18x18_F16_SmemR4", dtypes.Float16, true, true, 2, 18, 18, 12, 1, 5, 5, 1, 1, 2, 2, 2, 2, 1, 1},
		{"NCHW_7x7_S1_7x7_F16_SmemR4", dtypes.Float16, true, true, 2, 7, 7, 16, 1, 7, 7, 1, 1, 3, 3, 3, 3, 1, 1},
		{"NCHW_5x5_S1_9x9_BF16_SmemR4", dtypes.BFloat16, true, true, 2, 9, 9, 12, 1, 5, 5, 1, 1, 2, 2, 2, 2, 1, 1},
		{"NCHW_3x3_S1_Tiny4x4_F32_Fallback", dtypes.Float32, true, true, 2, 4, 4, 8, 1, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
		{"NCHW_3x3_Dil2_Mult2_F32", dtypes.Float32, true, false, 2, 24, 24, 4, 2, 3, 3, 1, 1, 2, 2, 2, 2, 2, 2},
		{"NCHW_2x4_S1_F32_Smem", dtypes.Float32, true, true, 1, 24, 24, 4, 1, 2, 4, 1, 1, 0, 1, 1, 2, 1, 1},
		// Int32 ConvInteger depthwise (both smem and general)
		{"NCHW_3x3_S1_I32_Smem", dtypes.Int32, true, true, 2, 28, 28, 8, 1, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
		{"NCHW_7x7_S1_I32_Small14", dtypes.Int32, true, true, 2, 14, 14, 8, 1, 7, 7, 1, 1, 3, 3, 3, 3, 1, 1},
		// NHWC paths (vec4 F32, scalar odd-C, F16, BF16, F64, I32, mult=2)
		{"NHWC_3x3_S1_F32_Vec4", dtypes.Float32, false, false, 2, 24, 24, 16, 1, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
		{"NHWC_5x5_S2_F32_OddC", dtypes.Float32, false, true, 2, 19, 17, 7, 1, 5, 5, 2, 2, 2, 1, 1, 2, 1, 1},
		{"NHWC_3x3_S1_F16", dtypes.Float16, false, false, 2, 16, 16, 8, 1, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
		{"NHWC_3x3_S1_BF16", dtypes.BFloat16, false, false, 2, 16, 16, 8, 1, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
		{"NHWC_3x3_Mult2_I32", dtypes.Int32, false, false, 2, 12, 12, 5, 2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			cOut := c.cIn * c.mult
			effKH := (c.kH-1)*c.dH + 1
			effKW := (c.kW-1)*c.dW + 1
			oH := (c.iH+c.pHLow+c.pHHigh-effKH)/c.sH + 1
			oW := (c.iW+c.pWLow+c.pWHigh-effKW)/c.sW + 1

			var inShape, kShape shapes.Shape
			var axes compute.ConvolveAxesConfig
			if c.isNCHW {
				inShape = shapes.Make(c.dt, c.B, c.cIn, c.iH, c.iW)
				axes.InputBatch = 0
				axes.InputChannels = 1
				axes.InputSpatial = []int{2, 3}
				axes.OutputBatch = 0
				axes.OutputChannels = 1
				axes.OutputSpatial = []int{2, 3}
			} else {
				inShape = shapes.Make(c.dt, c.B, c.iH, c.iW, c.cIn)
				axes.InputBatch = 0
				axes.InputChannels = 3
				axes.InputSpatial = []int{1, 2}
				axes.OutputBatch = 0
				axes.OutputChannels = 3
				axes.OutputSpatial = []int{1, 2}
			}
			if c.isOIHW {
				kShape = shapes.Make(c.dt, cOut, 1, c.kH, c.kW)
				axes.KernelOutputChannels = 0
				axes.KernelInputChannels = 1
				axes.KernelSpatial = []int{2, 3}
			} else {
				kShape = shapes.Make(c.dt, c.kH, c.kW, 1, cOut)
				axes.KernelSpatial = []int{0, 1}
				axes.KernelInputChannels = 2
				axes.KernelOutputChannels = 3
			}

			inF64 := make([]float64, inShape.Size())
			for i := range inF64 {
				if c.dt == dtypes.Int32 {
					inF64[i] = float64((i%17) - 8)
				} else {
					inF64[i] = float64((i%23)-11) * 0.125
				}
			}
			kF64 := make([]float64, kShape.Size())
			for i := range kF64 {
				if c.dt == dtypes.Int32 {
					kF64[i] = float64((i%11) - 5)
				} else {
					kF64[i] = float64((i%19)-9) * 0.125
				}
			}

			want := conv2dDWReference(inF64, kF64, c.isNCHW, c.isOIHW,
				c.B, c.iH, c.iW, c.cIn, oH, oW, cOut, c.kH, c.kW,
				c.sH, c.sW, c.pHLow, c.pWLow, c.dH, c.dW)

			builder := b.Builder(c.name)
			fn := builder.Main()
			xVal, err := fn.Parameter("x", inShape, nil)
			if err != nil {
				t.Fatalf("Parameter x: %+v", err)
			}
			kVal, err := fn.Parameter("k", kShape, nil)
			if err != nil {
				t.Fatalf("Parameter k: %+v", err)
			}
			outVal, err := fn.ConvGeneral(
				xVal, kVal, axes,
				[]int{c.sH, c.sW},
				[][2]int{{c.pHLow, c.pHHigh}, {c.pWLow, c.pWHigh}},
				nil,
				[]int{c.dH, c.dW},
				c.cIn, 1,
			)
			if err != nil {
				t.Fatalf("ConvGeneral: %+v", err)
			}
			if err := fn.Return([]compute.Value{outVal}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			exec, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			var inFlat, kFlat any
			if c.dt == dtypes.Int32 {
				inI32 := make([]int32, len(inF64))
				for i, v := range inF64 {
					inI32[i] = int32(v)
				}
				kI32 := make([]int32, len(kF64))
				for i, v := range kF64 {
					kI32[i] = int32(v)
				}
				inFlat, kFlat = inI32, kI32
			} else {
				inFlat = conv1dMakeTypedFlat(c.dt, inF64)
				kFlat = conv1dMakeTypedFlat(c.dt, kF64)
			}

			inBuf, err := b.BufferFromFlatData(0, inFlat, inShape)
			if err != nil {
				t.Fatalf("BufferFromFlatData in: %+v", err)
			}
			defer inBuf.Finalize()
			kBuf, err := b.BufferFromFlatData(0, kFlat, kShape)
			if err != nil {
				t.Fatalf("BufferFromFlatData k: %+v", err)
			}
			defer kBuf.Finalize()

			// Run twice to exercise both CUDA Graph capture and replay.
			for run := range 2 {
				outs, err := exec.Execute([]compute.Buffer{inBuf, kBuf}, nil, 0)
				if err != nil {
					t.Fatalf("run %d Execute: %+v", run, err)
				}
				var got []float64
				if c.dt == dtypes.Int32 {
					tmp := make([]int32, len(want))
					if err := outs[0].ToFlatData(tmp); err != nil {
						t.Fatalf("ToFlatData: %+v", err)
					}
					got = make([]float64, len(tmp))
					for i, v := range tmp {
						got[i] = float64(v)
					}
				} else {
					got = conv1dReadFloat64(t, outs[0])
				}
				outs[0].Finalize()

				tol := 1e-4
				switch c.dt {
				case dtypes.Float64:
					tol = 1e-12
				case dtypes.Float16:
					tol = 2e-2
				case dtypes.BFloat16:
					tol = 1e-1
				case dtypes.Int32:
					tol = 0
				}
				for i := range want {
					diff := math.Abs(got[i] - want[i])
					if diff > tol {
						t.Fatalf("run %d mismatch at %d: got %v, want %v (diff=%v > tol=%v)", run, i, got[i], want[i], diff, tol)
					}
				}
			}
		})
	}
}
