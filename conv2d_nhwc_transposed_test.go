// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
)

func refConv2DNHWCTransposedF64(
	in []float64, B, iH, iW, cIn int,
	k []float64, kH, kW, cOut int, layout string,
	inDilH, inDilW, padH, padW, oH, oW int,
	bias, res []float64, act compute.ActivationType, actParam float64,
	hasClamp bool, cMin, cMax float64,
) []float64 {
	out := make([]float64, B*oH*oW*cOut)
	for b := range B {
		for oh := range oH {
			for ow := range oW {
				for co := range cOut {
					var acc float64
					for kh := range kH {
						numH := oh - padH + kh
						if numH < 0 || numH%inDilH != 0 {
							continue
						}
						ih := numH / inDilH
						if ih < 0 || ih >= iH {
							continue
						}
						for kw := range kW {
							numW := ow - padW + kw
							if numW < 0 || numW%inDilW != 0 {
								continue
							}
							iw := numW / inDilW
							if iw < 0 || iw >= iW {
								continue
							}
							for ci := range cIn {
								iv := in[((b*iH+ih)*iW+iw)*cIn+ci]
								var kv float64
								switch layout {
								case "HWOI":
									kv = k[((kh*kW+kw)*cOut+co)*cIn+ci]
								case "HWIO":
									kv = k[((kh*kW+kw)*cIn+ci)*cOut+co]
								case "OHWI":
									kv = k[((co*kH+kh)*kW+kw)*cIn+ci]
								}
								acc += iv * kv
							}
						}
					}
					if bias != nil {
						acc += bias[co]
					}
					outIdx := ((b*oH+oh)*oW+ow)*cOut + co
					if res != nil {
						acc += res[outIdx]
					}
					switch act {
					case compute.ActivationRelu:
						if acc < 0 {
							acc = 0
						}
					case compute.ActivationSigmoid:
						acc = 1.0 / (1.0 + math.Exp(-acc))
					case compute.ActivationHardSigmoid:
						alpha := actParam
						if alpha == 0 {
							alpha = 0.2
						}
						acc = math.Min(1.0, math.Max(0.0, alpha*acc+0.5))
					}
					if hasClamp {
						acc = math.Min(cMax, math.Max(cMin, acc))
					}
					out[outIdx] = acc
				}
			}
		}
	}
	return out
}

func makeTypedConvBuf(t *testing.T, b compute.Backend, dt dtypes.DType, vals []float64, dims ...int) compute.Buffer {
	t.Helper()
	sh := shapes.Make(dt, dims...)
	var flat any
	switch dt {
	case dtypes.Float32:
		s := make([]float32, len(vals))
		for i, v := range vals {
			s[i] = float32(v)
		}
		flat = s
	case dtypes.Float64:
		flat = vals
	case dtypes.Float16:
		s := make([]float16.Float16, len(vals))
		for i, v := range vals {
			s[i] = float16.FromFloat32(float32(v))
		}
		flat = s
	case dtypes.BFloat16:
		s := make([]bfloat16.BFloat16, len(vals))
		for i, v := range vals {
			s[i] = bfloat16.FromFloat32(float32(v))
		}
		flat = s
	default:
		t.Fatalf("unsupported dtype %s", dt)
	}
	buf, err := b.BufferFromFlatData(0, flat, sh)
	if err != nil {
		t.Fatalf("BufferFromFlatData(%s): %+v", dt, err)
	}
	return buf
}

func readTypedConvBufF64(t *testing.T, buf compute.Buffer) []float64 {
	t.Helper()
	sh, err := buf.Shape()
	if err != nil {
		t.Fatalf("Shape: %+v", err)
	}
	n := sh.Size()
	out := make([]float64, n)
	switch sh.DType {
	case dtypes.Float32:
		s := make([]float32, n)
		if err := buf.ToFlatData(s); err != nil {
			t.Fatalf("ToFlatData: %+v", err)
		}
		for i, v := range s {
			out[i] = float64(v)
		}
	case dtypes.Float64:
		if err := buf.ToFlatData(out); err != nil {
			t.Fatalf("ToFlatData: %+v", err)
		}
	case dtypes.Float16:
		s := make([]float16.Float16, n)
		if err := buf.ToFlatData(s); err != nil {
			t.Fatalf("ToFlatData: %+v", err)
		}
		for i, v := range s {
			out[i] = float64(v.Float32())
		}
	case dtypes.BFloat16:
		s := make([]bfloat16.BFloat16, n)
		if err := buf.ToFlatData(s); err != nil {
			t.Fatalf("ToFlatData: %+v", err)
		}
		for i, v := range s {
			out[i] = float64(v.Float32())
		}
	default:
		t.Fatalf("unsupported dtype %s", sh.DType)
	}
	return out
}

func TestConv2DNHWCTransposedAndEpilogues(t *testing.T) {
	b, err := New("notf32")
	if err != nil {
		t.Skipf("CUDA backend unavailable: %v", err)
	}
	defer b.Finalize()

	type tc struct {
		name           string
		dt             dtypes.DType
		layout         string
		B, iH, iW, cIn int
		kH, kW, cOut   int
		inDilH, inDilW int
		pad            [][2]int
		withBias       bool
		withRes        bool
		act            compute.ActivationType
		withClamp      bool
		tol            float64
	}
	cases := []tc{
		{
			name: "F32_HWOI_Vec4_BiasRelu", dt: dtypes.Float32, layout: "HWOI",
			B: 2, iH: 6, iW: 5, cIn: 12, kH: 2, kW: 2, cOut: 16,
			inDilH: 2, inDilW: 2, pad: [][2]int{{1, 1}, {1, 1}},
			withBias: true, act: compute.ActivationRelu, tol: 1e-4,
		},
		{
			name: "F32_HWOI_C1_BiasSigmoid", dt: dtypes.Float32, layout: "HWOI",
			B: 2, iH: 8, iW: 8, cIn: 8, kH: 2, kW: 2, cOut: 1,
			inDilH: 2, inDilW: 2, pad: [][2]int{{1, 1}, {1, 1}},
			withBias: true, act: compute.ActivationSigmoid, tol: 1e-4,
		},
		{
			name: "F32_HWIO_4x4_AsymPad_BiasResClamp", dt: dtypes.Float32, layout: "HWIO",
			B: 2, iH: 5, iW: 4, cIn: 6, kH: 4, kW: 4, cOut: 8,
			inDilH: 2, inDilW: 2, pad: [][2]int{{2, 1}, {1, 2}},
			withBias: true, withRes: true, withClamp: true, tol: 1e-4,
		},
		{
			name: "F32_OHWI_ScalarC3_InDil3x2", dt: dtypes.Float32, layout: "OHWI",
			B: 2, iH: 4, iW: 5, cIn: 5, kH: 3, kW: 4, cOut: 3,
			inDilH: 3, inDilW: 2, pad: [][2]int{{1, 2}, {2, 1}},
			withBias: true, act: compute.ActivationRelu, tol: 1e-4,
		},
		{
			name: "F16_HWOI_Vec8_BiasResRelu", dt: dtypes.Float16, layout: "HWOI",
			B: 2, iH: 5, iW: 5, cIn: 8, kH: 2, kW: 2, cOut: 16,
			inDilH: 2, inDilW: 2, pad: [][2]int{{1, 1}, {1, 1}},
			withBias: true, withRes: true, act: compute.ActivationRelu, tol: 2e-2,
		},
		{
			name: "BF16_HWOI_Vec8_BiasSigmoid", dt: dtypes.BFloat16, layout: "HWOI",
			B: 2, iH: 5, iW: 5, cIn: 8, kH: 2, kW: 2, cOut: 16,
			inDilH: 2, inDilW: 2, pad: [][2]int{{1, 1}, {1, 1}},
			withBias: true, act: compute.ActivationSigmoid, tol: 3e-2,
		},
		{
			name: "F64_HWOI_Vec2_BiasResClamp", dt: dtypes.Float64, layout: "HWOI",
			B: 2, iH: 4, iW: 4, cIn: 4, kH: 3, kW: 3, cOut: 6,
			inDilH: 2, inDilW: 2, pad: [][2]int{{1, 1}, {1, 1}},
			withBias: true, withRes: true, withClamp: true, tol: 1e-11,
		},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if c.dt == dtypes.BFloat16 && !b.Capabilities().DTypes[dtypes.BFloat16] {
				t.Skip("BF16 unsupported")
			}
			var axes compute.ConvolveAxesConfig
			var kDims []int
			axes = compute.ConvolveAxesConfig{
				InputBatch: 0, InputSpatial: []int{1, 2}, InputChannels: 3,
				OutputBatch: 0, OutputSpatial: []int{1, 2}, OutputChannels: 3,
			}
			switch c.layout {
			case "HWOI":
				kDims = []int{c.kH, c.kW, c.cOut, c.cIn}
				axes.KernelSpatial = []int{0, 1}
				axes.KernelOutputChannels = 2
				axes.KernelInputChannels = 3
			case "HWIO":
				kDims = []int{c.kH, c.kW, c.cIn, c.cOut}
				axes.KernelSpatial = []int{0, 1}
				axes.KernelInputChannels = 2
				axes.KernelOutputChannels = 3
			case "OHWI":
				kDims = []int{c.cOut, c.kH, c.kW, c.cIn}
				axes.KernelOutputChannels = 0
				axes.KernelSpatial = []int{1, 2}
				axes.KernelInputChannels = 3
			}

			inSh := shapes.Make(c.dt, c.B, c.iH, c.iW, c.cIn)
			kSh := shapes.Make(c.dt, kDims...)
			oH := (c.iH-1)*c.inDilH + 1 + c.pad[0][0] + c.pad[0][1] - c.kH + 1
			oW := (c.iW-1)*c.inDilW + 1 + c.pad[1][0] + c.pad[1][1] - c.kW + 1

			inVals := make([]float64, inSh.Size())
			for i := range inVals {
				inVals[i] = float64((i*7)%19-9) * 0.125
			}
			kVals := make([]float64, kSh.Size())
			for i := range kVals {
				kVals[i] = float64((i*11)%17-8) * 0.1
			}
			var biasVals, resVals []float64
			if c.withBias {
				biasVals = make([]float64, c.cOut)
				for i := range biasVals {
					biasVals[i] = float64(i%5-2) * 0.2
				}
			}
			if c.withRes {
				resVals = make([]float64, c.B*oH*oW*c.cOut)
				for i := range resVals {
					resVals[i] = float64((i*13)%15-7) * 0.1
				}
			}

			builder := b.Builder("conv2d_nhwc_transposed_" + c.name)
			f := builder.Main()
			px, _ := f.Parameter("x", inSh, nil)
			pk, _ := f.Parameter("k", kSh, nil)
			var params []compute.Buffer
			bx := makeTypedConvBuf(t, b, c.dt, inVals, c.B, c.iH, c.iW, c.cIn)
			bk := makeTypedConvBuf(t, b, c.dt, kVals, kDims...)
			defer func() { _ = bx.Finalize(); _ = bk.Finalize() }()
			params = append(params, bx, bk)

			y, err := f.ConvGeneral(px, pk, axes, []int{1, 1}, c.pad, []int{c.inDilH, c.inDilW}, []int{1, 1}, 1, 1)
			if err != nil {
				t.Fatalf("ConvGeneral: %+v", err)
			}
			if c.withBias {
				pb, _ := f.Parameter("b", shapes.Make(c.dt, 1, 1, 1, c.cOut), nil)
				y, err = f.Add(y, pb)
				if err != nil {
					t.Fatalf("Add bias: %+v", err)
				}
				bb := makeTypedConvBuf(t, b, c.dt, biasVals, 1, 1, 1, c.cOut)
				defer func() { _ = bb.Finalize() }()
				params = append(params, bb)
			}
			if c.withRes {
				pr, _ := f.Parameter("r", shapes.Make(c.dt, c.B, oH, oW, c.cOut), nil)
				y, err = f.Add(y, pr)
				if err != nil {
					t.Fatalf("Add res: %+v", err)
				}
				br := makeTypedConvBuf(t, b, c.dt, resVals, c.B, oH, oW, c.cOut)
				defer func() { _ = br.Finalize() }()
				params = append(params, br)
			}
			if c.act != compute.ActivationNone {
				y, err = f.FusedActivation(y, compute.ActivationConfig{Type: c.act})
				if err != nil {
					t.Fatalf("FusedActivation: %+v", err)
				}
			}
			if c.withClamp {
				lo, _ := f.Constant(makeTypedScalar(c.dt, -0.5))
				hi, _ := f.Constant(makeTypedScalar(c.dt, 0.75))
				y, err = f.Clamp(lo, y, hi)
				if err != nil {
					t.Fatalf("Clamp: %+v", err)
				}
			}
			if err := f.Return([]compute.Value{y}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			execRaw, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer execRaw.Finalize()

			want := refConv2DNHWCTransposedF64(
				inVals, c.B, c.iH, c.iW, c.cIn,
				kVals, c.kH, c.kW, c.cOut, c.layout,
				c.inDilH, c.inDilW, c.pad[0][0], c.pad[1][0], oH, oW,
				biasVals, resVals, c.act, 0, c.withClamp, -0.5, 0.75,
			)
			// Execute twice to exercise CUDA Graph capture and replay.
			for run := range 2 {
				outs, err := execRaw.Execute(params, nil, 0)
				if err != nil {
					t.Fatalf("run %d Execute: %+v", run, err)
				}
				got := readTypedConvBufF64(t, outs[0])
				_ = outs[0].Finalize()
				var maxDiff float64
				for i := range want {
					if d := math.Abs(got[i] - want[i]); d > maxDiff {
						maxDiff = d
					}
				}
				if maxDiff > c.tol {
					t.Fatalf("run %d maxDiff=%g > tol=%g", run, maxDiff, c.tol)
				}
			}
		})
	}
}

func makeTypedScalar(dt dtypes.DType, v float64) any {
	switch dt {
	case dtypes.Float32:
		return []float32{float32(v)}
	case dtypes.Float64:
		return []float64{v}
	case dtypes.Float16:
		return []float16.Float16{float16.FromFloat32(float32(v))}
	case dtypes.BFloat16:
		return []bfloat16.BFloat16{bfloat16.FromFloat32(float32(v))}
	default:
		panic("unsupported scalar dtype")
	}
}

func TestConvDecomposedHardSigmoidFusion(t *testing.T) {
	b, err := New("notf32")
	if err != nil {
		t.Skipf("CUDA backend unavailable: %v", err)
	}
	defer b.Finalize()

	alpha := 1.0 / 6.0
	for _, dt := range []dtypes.DType{dtypes.Float32, dtypes.Float16, dtypes.BFloat16, dtypes.Float64} {
		t.Run(dt.String(), func(t *testing.T) {
			if dt == dtypes.BFloat16 && !b.Capabilities().DTypes[dtypes.BFloat16] {
				t.Skip("BF16 unsupported")
			}
			B, H, W, cIn, cOut := 2, 1, 1, 8, 16
			inSh := shapes.Make(dt, B, H, W, cIn)
			kSh := shapes.Make(dt, cOut, 1, 1, cIn)
			bSh := shapes.Make(dt, 1, 1, 1, cOut)

			inVals := make([]float64, inSh.Size())
			for i := range inVals {
				inVals[i] = float64((i*5)%19-9) * 0.4
			}
			kVals := make([]float64, kSh.Size())
			for i := range kVals {
				kVals[i] = float64((i*7)%13-6) * 0.25
			}
			bVals := make([]float64, cOut)
			for i := range bVals {
				bVals[i] = float64(i%7-3) * 0.3
			}

			builder := b.Builder("conv_hardsigmoid_" + dt.String())
			f := builder.Main()
			px, _ := f.Parameter("x", inSh, nil)
			pk, _ := f.Parameter("k", kSh, nil)
			pb, _ := f.Parameter("b", bSh, nil)
			axes := compute.ConvolveAxesConfig{
				InputBatch: 0, InputSpatial: []int{1, 2}, InputChannels: 3,
				KernelOutputChannels: 0, KernelSpatial: []int{1, 2}, KernelInputChannels: 3,
				OutputBatch: 0, OutputSpatial: []int{1, 2}, OutputChannels: 3,
			}
			conv, err := f.ConvGeneral(px, pk, axes, []int{1, 1}, [][2]int{{0, 0}, {0, 0}}, nil, nil, 1, 1)
			if err != nil {
				t.Fatalf("ConvGeneral: %+v", err)
			}
			withBias, _ := f.Add(conv, pb)
			cAlpha, _ := f.Constant(makeTypedScalar(dt, alpha))
			cBeta, _ := f.Constant(makeTypedScalar(dt, 0.5))
			cZero, _ := f.Constant(makeTypedScalar(dt, 0.0))
			cOne, _ := f.Constant(makeTypedScalar(dt, 1.0))
			scaled, _ := f.Mul(withBias, cAlpha)
			shifted, _ := f.Add(scaled, cBeta)
			clamped, _ := f.Clamp(cZero, shifted, cOne)
			_ = f.Return([]compute.Value{clamped}, nil)

			execRaw, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer execRaw.Finalize()

			exec := execRaw.(*Executable)
			var convCount, clampCount int
			for i, node := range exec.mainFn.nodes {
				if !exec.mainFn.live[i] {
					continue
				}
				switch node.opType {
				case compute.OpTypeConvGeneral:
					convCount++
					p := node.data.(convGeneralParams)
					if p.Activation != compute.ActivationHardSigmoid {
						t.Fatalf("expected ActivationHardSigmoid, got %v", p.Activation)
					}
					if math.Abs(p.ActivationParam-alpha) > 1e-3 {
						t.Fatalf("expected ActivationParam~=%g, got %g", alpha, p.ActivationParam)
					}
				case compute.OpTypeClamp:
					clampCount++
				}
			}
			if convCount != 1 || clampCount != 0 {
				t.Fatalf("expected fused 1 ConvGeneral and 0 Clamp, got conv=%d clamp=%d", convCount, clampCount)
			}

			bx := makeTypedConvBuf(t, b, dt, inVals, B, H, W, cIn)
			bk := makeTypedConvBuf(t, b, dt, kVals, cOut, 1, 1, cIn)
			bb := makeTypedConvBuf(t, b, dt, bVals, 1, 1, 1, cOut)
			defer func() { _ = bx.Finalize(); _ = bk.Finalize(); _ = bb.Finalize() }()

			outs, err := execRaw.Execute([]compute.Buffer{bx, bk, bb}, nil, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			got := readTypedConvBufF64(t, outs[0])
			_ = outs[0].Finalize()
			want := refConv2DNHWCTransposedF64(
				inVals, B, H, W, cIn,
				kVals, 1, 1, cOut, "OHWI",
				1, 1, 0, 0, H, W,
				bVals, nil, compute.ActivationHardSigmoid, alpha, false, 0, 0,
			)
			tol := 1e-4
			if dt == dtypes.Float16 || dt == dtypes.BFloat16 {
				tol = 2e-2
			} else if dt == dtypes.Float64 {
				tol = 1e-11
			}
			var maxDiff float64
			for i := range want {
				if d := math.Abs(got[i] - want[i]); d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > tol {
				t.Fatalf("%s maxDiff=%g > tol=%g", dt, maxDiff, tol)
			}
		})
	}
}

func TestLayoutOptTransposedConvPropagation(t *testing.T) {
	b, err := New("notf32")
	if err != nil {
		t.Skipf("CUDA backend unavailable: %v", err)
	}
	defer b.Finalize()

	B, H, W, C := 2, 8, 8, 8
	nchwAxes := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 1, InputSpatial: []int{2, 3},
		KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2, 3},
		OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2, 3},
	}

	buildGraph := func(name string) (*Executable, []compute.Buffer) {
		builder := b.Builder(name)
		f := builder.Main()
		px, _ := f.Parameter("x", shapes.Make(dtypes.Float32, B, 4, H, W), nil)
		pw1, _ := f.Parameter("w1", shapes.Make(dtypes.Float32, C, 4, 3, 3), nil)
		pw2, _ := f.Parameter("w2", shapes.Make(dtypes.Float32, C, C, 1, 1), nil)
		pw3, _ := f.Parameter("w3", shapes.Make(dtypes.Float32, C, C, 3, 3), nil)
		pwt1, _ := f.Parameter("wt1", shapes.Make(dtypes.Float32, 4, C, 2, 2), nil)
		pbt1, _ := f.Parameter("bt1", shapes.Make(dtypes.Float32, 1, 4, 1, 1), nil)
		pwt2, _ := f.Parameter("wt2", shapes.Make(dtypes.Float32, 1, 4, 2, 2), nil)
		pbt2, _ := f.Parameter("bt2", shapes.Make(dtypes.Float32, 1, 1, 1, 1), nil)

		y, _ := f.ConvGeneral(px, pw1, nchwAxes, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
		y, _ = f.FusedActivation(y, compute.ActivationConfig{Type: compute.ActivationRelu})
		y, _ = f.ConvGeneral(y, pw2, nchwAxes, []int{1, 1}, [][2]int{{0, 0}, {0, 0}}, nil, nil, 1, 1)
		y, _ = f.FusedActivation(y, compute.ActivationConfig{Type: compute.ActivationRelu})
		y, _ = f.ConvGeneral(y, pw3, nchwAxes, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
		y, _ = f.FusedActivation(y, compute.ActivationConfig{Type: compute.ActivationRelu})
		// 2x upsample ConvTranspose + Bias + ReLU -> [B, 4, 16, 16]
		y, _ = f.ConvGeneral(y, pwt1, nchwAxes, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, []int{2, 2}, []int{1, 1}, 1, 1)
		y, _ = f.Add(y, pbt1)
		y, _ = f.FusedActivation(y, compute.ActivationConfig{Type: compute.ActivationRelu})
		// 2x upsample ConvTranspose + Bias + Sigmoid -> [B, 1, 32, 32] (C=1 zero-copy output!)
		y, _ = f.ConvGeneral(y, pwt2, nchwAxes, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, []int{2, 2}, []int{1, 1}, 1, 1)
		y, _ = f.Add(y, pbt2)
		y, _ = f.FusedActivation(y, compute.ActivationConfig{Type: compute.ActivationSigmoid})
		_ = f.Return([]compute.Value{y}, nil)
		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile(%s): %+v", name, err)
		}

		makeBuf := func(seed int, dims ...int) compute.Buffer {
			sh := shapes.Make(dtypes.Float32, dims...)
			vals := make([]float64, sh.Size())
			for i := range vals {
				vals[i] = float64(((i*17+seed)%19)-9) * 0.08
			}
			return makeTypedConvBuf(t, b, dtypes.Float32, vals, dims...)
		}
		bufs := []compute.Buffer{
			makeBuf(1, B, 4, H, W),
			makeBuf(2, C, 4, 3, 3),
			makeBuf(3, C, C, 1, 1),
			makeBuf(4, C, C, 3, 3),
			makeBuf(5, 4, C, 2, 2),
			makeBuf(6, 1, 4, 1, 1),
			makeBuf(7, 1, 4, 2, 2),
			makeBuf(8, 1, 1, 1, 1),
		}
		return execRaw.(*Executable), bufs
	}

	origMin := minNCHWConvsForLayoutOpt
	minNCHWConvsForLayoutOpt = 999
	execRef, bufs := buildGraph("dbnet_nchw_ref")
	minNCHWConvsForLayoutOpt = origMin
	defer execRef.Finalize()
	defer func() {
		for _, buf := range bufs {
			_ = buf.Finalize()
		}
	}()

	execOpt, bufsOpt := buildGraph("dbnet_nhwc_opt")
	defer execOpt.Finalize()
	for _, buf := range bufsOpt {
		_ = buf.Finalize()
	}

	// Verify all 5 convs (including both transposed convs) are in NHWC layout and no non-trivial
	// NHWC->NCHW transpose exists in the compiled graph.
	var nhwcConvs, nonCachedTransposes int
	for i, node := range execOpt.mainFn.nodes {
		if !execOpt.mainFn.live[i] {
			continue
		}
		if node.opType == compute.OpTypeConvGeneral {
			p := node.data.(convGeneralParams)
			if p.Axes.OutputChannels == 3 {
				nhwcConvs++
			}
		}
		if node.opType == compute.OpTypeTranspose {
			tp := node.data.(transposeParams)
			if !tp.cacheWeight {
				nonCachedTransposes++
			}
		}
	}
	if nhwcConvs != 5 {
		t.Fatalf("expected all 5 convs (including 2 ConvTranspose) in NHWC, got %d", nhwcConvs)
	}
	// Only the entry NCHW->NHWC transpose should remain (the final C=1 output is reshaped zero-copy).
	if nonCachedTransposes != 1 {
		t.Fatalf("expected 1 non-cached Transpose (entry only), got %d", nonCachedTransposes)
	}

	refOuts, err := execRef.Execute(bufs, nil, 0)
	if err != nil {
		t.Fatalf("execRef Execute: %+v", err)
	}
	refData := readTypedConvBufF64(t, refOuts[0])
	_ = refOuts[0].Finalize()

	for run := range 2 {
		optOuts, err := execOpt.Execute(bufs, nil, 0)
		if err != nil {
			t.Fatalf("execOpt run %d Execute: %+v", run, err)
		}
		gotData := readTypedConvBufF64(t, optOuts[0])
		_ = optOuts[0].Finalize()
		var maxDiff float64
		for i := range refData {
			if d := math.Abs(gotData[i] - refData[i]); d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 1e-4 {
			t.Fatalf("run %d NHWC vs NCHW maxDiff=%g > 1e-4", run, maxDiff)
		}
	}
}
