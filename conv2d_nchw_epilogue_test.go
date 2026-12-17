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

func TestConv2DNCHWAndClampEpilogueFusion(t *testing.T) {
	bFast := newInternalBackendOrSkip(t, "streams=1,notf32,graph=true")
	defer bFast.Finalize()
	bNoCuDNN := newInternalBackendOrSkip(t, "streams=1,notf32,nocudnn,graph=true")
	defer bNoCuDNN.Finalize()

	nchwAxes := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 1, InputSpatial: []int{2, 3},
		KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2, 3},
		OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2, 3},
	}
	nhwcAxes := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 3, InputSpatial: []int{1, 2},
		KernelSpatial: []int{0, 1}, KernelInputChannels: 2, KernelOutputChannels: 3,
		OutputBatch: 0, OutputChannels: 3, OutputSpatial: []int{1, 2},
	}

	type testCase struct {
		name      string
		dt        dtypes.DType
		nhwc      bool
		B, cIn    int
		iH, iW    int
		cOut      int
		kH, kW    int
		groups    int
		stride    int
		pad       int
		inDil     int
		withBias  bool
		withRes   bool
		act       compute.ActivationType
		withClamp bool
		paramBnd  bool // pass clamp min/max as runtime Parameters (ONNX opset 11+ Clip)
		noCuDNN   bool
	}

	cases := []testCase{
		// NCHW 2D depthwise smem path (oW >= 20) with Bias + Residual + Clamp (ReLU6) in F32 & F16.
		{
			name: "dw_nchw_smem_f32_bias_res_clamp_param",
			dt: dtypes.Float32, B: 2, cIn: 8, iH: 24, iW: 24, cOut: 8, kH: 3, kW: 3,
			groups: 8, stride: 1, pad: 1, withBias: true, withRes: true, withClamp: true, paramBnd: true,
		},
		{
			name: "dw_nchw_smem_f16_bias_hardswish",
			dt: dtypes.Float16, B: 2, cIn: 12, iH: 24, iW: 28, cOut: 12, kH: 5, kW: 5,
			groups: 12, stride: 1, pad: 2, withBias: true, act: compute.ActivationHardSwish,
		},
		// NCHW 2D depthwise small spatial (7x7 -> non-smem) with Bias + Clamp in BF16 & F64.
		{
			name: "dw_nchw_small_bf16_bias_clamp",
			dt: dtypes.BFloat16, B: 2, cIn: 8, iH: 7, iW: 7, cOut: 8, kH: 3, kW: 3,
			groups: 8, stride: 1, pad: 1, withBias: true, withClamp: true,
		},
		{
			name: "dw_nchw_small_f64_bias_res_silu",
			dt: dtypes.Float64, B: 2, cIn: 4, iH: 7, iW: 7, cOut: 4, kH: 3, kW: 3,
			groups: 4, stride: 1, pad: 1, withBias: true, withRes: true, act: compute.ActivationSilu,
		},
		// NCHW 1x1 pointwise: vec4 F32 (HW=16x16), vec8 F16 (HW=16x16), vec4 F16 (HW=14x14), scalar (HW=7x7), and HW=1 (cuBLASLt).
		{
			name: "pw1x1_nchw_vec4_f32_bias_res_clamp",
			dt: dtypes.Float32, B: 2, cIn: 8, iH: 16, iW: 16, cOut: 12, kH: 1, kW: 1,
			groups: 1, stride: 1, pad: 0, withBias: true, withRes: true, withClamp: true, paramBnd: true,
		},
		{
			name: "pw1x1_nchw_vec8_f16_bias_relu",
			dt: dtypes.Float16, B: 2, cIn: 16, iH: 16, iW: 16, cOut: 16, kH: 1, kW: 1,
			groups: 1, stride: 1, pad: 0, withBias: true, act: compute.ActivationRelu,
		},
		{
			name: "pw1x1_nchw_vec4_f16_hw196_bias_clamp",
			dt: dtypes.Float16, B: 2, cIn: 8, iH: 14, iW: 14, cOut: 8, kH: 1, kW: 1,
			groups: 1, stride: 1, pad: 0, withBias: true, withClamp: true,
		},
		{
			name: "pw1x1_nchw_scalar_hw49_bf16_bias_gelu",
			dt: dtypes.BFloat16, B: 2, cIn: 8, iH: 7, iW: 7, cOut: 8, kH: 1, kW: 1,
			groups: 1, stride: 1, pad: 0, withBias: true, act: compute.ActivationGelu,
		},
		{
			name: "pw1x1_nchw_hw1_f32_bias_hardsigmoid",
			dt: dtypes.Float32, B: 4, cIn: 16, iH: 1, iW: 1, cOut: 8, kH: 1, kW: 1,
			groups: 1, stride: 1, pad: 0, withBias: true, act: compute.ActivationHardSigmoid,
		},
		// NCHW 3x3 standard via cuDNN and via nocudnn im2col, grouped, and transposed.
		{
			name: "std3x3_nchw_cudnn_f32_bias_res_relu",
			dt: dtypes.Float32, B: 2, cIn: 8, iH: 16, iW: 16, cOut: 8, kH: 3, kW: 3,
			groups: 1, stride: 1, pad: 1, withBias: true, withRes: true, act: compute.ActivationRelu,
		},
		{
			name: "std3x3_nchw_im2col_f16_bias_clamp",
			dt: dtypes.Float16, B: 2, cIn: 8, iH: 16, iW: 16, cOut: 8, kH: 3, kW: 3,
			groups: 1, stride: 1, pad: 1, withBias: true, withClamp: true, noCuDNN: true,
		},
		{
			name: "grouped3x3_nchw_f32_bias_leaky",
			dt: dtypes.Float32, B: 2, cIn: 8, iH: 12, iW: 12, cOut: 8, kH: 3, kW: 3,
			groups: 2, stride: 1, pad: 1, withBias: true, act: compute.ActivationLeakyRelu,
		},
		{
			name: "transposed_nchw_f32_bias_clamp",
			dt: dtypes.Float32, B: 2, cIn: 4, iH: 8, iW: 8, cOut: 6, kH: 3, kW: 3,
			groups: 1, stride: 1, pad: 1, inDil: 2, withBias: true, withClamp: true,
		},
		// NHWC depthwise + standard with Clamp (exercises fused_bias_act_cl_ep_*).
		{
			name: "dw_nhwc_f32_bias_res_clamp",
			dt: dtypes.Float32, nhwc: true, B: 2, cIn: 8, iH: 12, iW: 12, cOut: 8, kH: 3, kW: 3,
			groups: 8, stride: 1, pad: 1, withBias: true, withRes: true, withClamp: true, paramBnd: true,
		},
		{
			name: "std3x3_nhwc_f16_bias_clamp",
			dt: dtypes.Float16, nhwc: true, B: 2, cIn: 4, iH: 12, iW: 12, cOut: 8, kH: 3, kW: 3,
			groups: 1, stride: 1, pad: 1, withBias: true, withClamp: true,
		},
	}

	applyActHost := func(v float64, act compute.ActivationType) float64 {
		switch act {
		case compute.ActivationRelu:
			if v > 0 {
				return v
			}
			return 0
		case compute.ActivationHardSigmoid:
			u := 0.2*v + 0.5
			if u < 0 {
				return 0
			}
			if u > 1 {
				return 1
			}
			return u
		case compute.ActivationHardSwish:
			u := (v + 3.0) / 6.0
			if u < 0 {
				u = 0
			} else if u > 1 {
				u = 1
			}
			return v * u
		case compute.ActivationLeakyRelu:
			if v >= 0 {
				return v
			}
			return 0.3 * v
		case compute.ActivationSilu:
			return v / (1.0 + math.Exp(-v))
		case compute.ActivationGelu:
			return 0.5 * v * (1.0 + math.Erf(v/math.Sqrt2))
		default:
			return v
		}
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			b := bFast
			if tc.noCuDNN {
				b = bNoCuDNN
			}
			axes := nchwAxes
			inShape := shapes.Make(tc.dt, tc.B, tc.cIn, tc.iH, tc.iW)
			kShape := shapes.Make(tc.dt, tc.cOut, tc.cIn/tc.groups, tc.kH, tc.kW)
			if tc.nhwc {
				axes = nhwcAxes
				inShape = shapes.Make(tc.dt, tc.B, tc.iH, tc.iW, tc.cIn)
				kShape = shapes.Make(tc.dt, tc.kH, tc.kW, tc.cIn/tc.groups, tc.cOut)
			}

			inVals := make([]float64, inShape.Size())
			for i := range inVals {
				inVals[i] = float64((i*7+3)%23-11) * 0.15
			}
			kVals := make([]float64, kShape.Size())
			for i := range kVals {
				kVals[i] = float64((i*11+5)%19-9) * 0.1
			}
			bVals := make([]float64, tc.cOut)
			for i := range bVals {
				bVals[i] = float64((i*5+2)%13-6) * 0.25
			}

			var inDil []int
			if tc.inDil > 1 {
				inDil = []int{tc.inDil, tc.inDil}
			}
			paddings := [][2]int{{tc.pad, tc.pad}, {tc.pad, tc.pad}}
			strides := []int{tc.stride, tc.stride}

			// 1. Run unfused plain ConvGeneral first to get ground-truth conv output shape and values.
			var convOutVals []float64
			var outShape shapes.Shape
			{
				bldr := b.Builder("plain_" + tc.name)
				fn := bldr.Main()
				px, _ := fn.Parameter("x", inShape, nil)
				pk, _ := fn.Parameter("k", kShape, nil)
				y, err := fn.ConvGeneral(px, pk, axes, strides, paddings, inDil, nil, tc.groups, 1)
				if err != nil {
					t.Fatalf("plain ConvGeneral: %+v", err)
				}
				_ = fn.Return([]compute.Value{y}, nil)
				exec, err := bldr.Compile()
				if err != nil {
					t.Fatalf("plain Compile: %+v", err)
				}
				defer exec.Finalize()
				bx := mmqBufFromFloat64s(t, b, tc.dt, inVals, inShape.Dimensions...)
				defer bx.Finalize()
				bk := mmqBufFromFloat64s(t, b, tc.dt, kVals, kShape.Dimensions...)
				defer bk.Finalize()
				outs, err := exec.Execute([]compute.Buffer{bx, bk}, nil, 0)
				if err != nil {
					t.Fatalf("plain Execute: %+v", err)
				}
				defer outs[0].Finalize()
				outShape = outs[0].(*Buffer).shape
				convOutVals = bufferToFloat64s(t, outs[0])
			}

			resVals := make([]float64, outShape.Size())
			for i := range resVals {
				resVals[i] = float64((i*13+1)%17-8) * 0.2
			}
			const clampLo, clampHi = 0.0, 6.0

			// 2. Build fused graph: Conv -> +Bias -> +Res -> Activation -> Clamp.
			bldr := b.Builder("fused_" + tc.name)
			fn := bldr.Main()
			px, _ := fn.Parameter("x", inShape, nil)
			pk, _ := fn.Parameter("k", kShape, nil)
			cur, err := fn.ConvGeneral(px, pk, axes, strides, paddings, inDil, nil, tc.groups, 1)
			if err != nil {
				t.Fatalf("fused ConvGeneral: %+v", err)
			}
			var args []compute.Buffer
			bx := mmqBufFromFloat64s(t, b, tc.dt, inVals, inShape.Dimensions...)
			defer bx.Finalize()
			bk := mmqBufFromFloat64s(t, b, tc.dt, kVals, kShape.Dimensions...)
			defer bk.Finalize()
			args = append(args, bx, bk)

			if tc.withBias {
				pb, _ := fn.Parameter("b", shapes.Make(tc.dt, tc.cOut), nil)
				var bView compute.Value
				if tc.nhwc {
					bView, _ = fn.Reshape(pb, 1, 1, 1, tc.cOut)
				} else {
					bView, _ = fn.Reshape(pb, 1, tc.cOut, 1, 1)
				}
				cur, err = fn.Add(cur, bView)
				if err != nil {
					t.Fatalf("Add bias: %+v", err)
				}
				bb := mmqBufFromFloat64s(t, b, tc.dt, bVals, tc.cOut)
				defer bb.Finalize()
				args = append(args, bb)
			}
			if tc.withRes {
				pr, _ := fn.Parameter("res", outShape, nil)
				cur, err = fn.Add(cur, pr)
				if err != nil {
					t.Fatalf("Add res: %+v", err)
				}
				br := mmqBufFromFloat64s(t, b, tc.dt, resVals, outShape.Dimensions...)
				defer br.Finalize()
				args = append(args, br)
			}
			if tc.act != compute.ActivationNone {
				cur, err = fn.FusedActivation(cur, compute.ActivationConfig{Type: tc.act})
				if err != nil {
					t.Fatalf("FusedActivation: %+v", err)
				}
			}
			if tc.withClamp {
				var pMin, pMax compute.Value
				if tc.paramBnd {
					pMin, _ = fn.Parameter("cmin", shapes.Make(tc.dt), nil)
					pMax, _ = fn.Parameter("cmax", shapes.Make(tc.dt), nil)
					bMin := mmqBufFromFloat64s(t, b, tc.dt, []float64{clampLo})
					defer bMin.Finalize()
					bMax := mmqBufFromFloat64s(t, b, tc.dt, []float64{clampHi})
					defer bMax.Finalize()
					args = append(args, bMin, bMax)
				} else {
					pMin, _ = fn.Constant(floatSliceForDType(tc.dt, []float64{clampLo}))
					pMax, _ = fn.Constant(floatSliceForDType(tc.dt, []float64{clampHi}))
				}
				cur, err = fn.Clamp(pMin, cur, pMax)
				if err != nil {
					t.Fatalf("Clamp: %+v", err)
				}
			}
			_ = fn.Return([]compute.Value{cur}, nil)

			execIface, err := bldr.Compile()
			if err != nil {
				t.Fatalf("fused Compile: %+v", err)
			}
			defer execIface.Finalize()
			exec := execIface.(*Executable)

			// Verify FuseConvBiasAct fused all epilogue ops into the ConvGeneral node.
			liveConv := 0
			for i, n := range exec.mainFn.nodes {
				if !exec.mainFn.live[i] {
					continue
				}
				if n.opType == compute.OpTypeAdd || n.opType == compute.OpTypeFusedActivation || n.opType == compute.OpTypeClamp {
					t.Errorf("expected %s to be fused into ConvGeneral, still live at node %d", n.opType, i)
				}
				if n.opType == compute.OpTypeConvGeneral {
					liveConv++
					cp := n.data.(convGeneralParams)
					if cp.HasBias != tc.withBias || cp.HasResidual != tc.withRes || cp.Activation != tc.act || cp.HasClamp != tc.withClamp {
						t.Errorf("fused conv flags got (bias=%v res=%v act=%v clamp=%v), want (%v %v %v %v)",
							cp.HasBias, cp.HasResidual, cp.Activation, cp.HasClamp,
							tc.withBias, tc.withRes, tc.act, tc.withClamp)
					}
				}
			}
			if liveConv != 1 {
				t.Fatalf("expected 1 live ConvGeneral node, got %d", liveConv)
			}

			// Execute twice to verify CUDA Graph capture + replay.
			outs, err := exec.Execute(args, nil, 0)
			if err != nil {
				t.Fatalf("Execute 1: %+v", err)
			}
			outs[0].Finalize()
			outs, err = exec.Execute(args, nil, 0)
			if err != nil {
				t.Fatalf("Execute 2 (replay): %+v", err)
			}
			defer outs[0].Finalize()
			got := bufferToFloat64s(t, outs[0])

			// Compute expected reference from convOutVals + host epilogue.
			tol := 1e-4
			if tc.dt == dtypes.Float16 {
				tol = 1e-2
			} else if tc.dt == dtypes.BFloat16 {
				tol = 5e-2
			}
			hw := outShape.Dimensions[2] * outShape.Dimensions[3]
			maxDiff := 0.0
			for idx, base := range convOutVals {
				var c int
				if tc.nhwc {
					c = idx % tc.cOut
				} else {
					c = (idx / hw) % tc.cOut
				}
				v := base
				if tc.withBias {
					v += bVals[c]
				}
				if tc.withRes {
					v += resVals[idx]
				}
				if tc.act != compute.ActivationNone {
					v = applyActHost(v, tc.act)
				}
				if tc.withClamp {
					if v < clampLo {
						v = clampLo
					} else if v > clampHi {
						v = clampHi
					}
				}
				d := math.Abs(got[idx] - v)
				if d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > tol {
				t.Errorf("%s: maxDiff=%g > tol=%g (got[:4]=%v, firstConv=%v)", fmt.Sprintf("%s/%s", tc.name, tc.dt), maxDiff, tol, got[:4], convOutVals[:4])
			}
		})
	}
}
