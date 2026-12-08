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

func conv1dMakeTypedFlat(dt dtypes.DType, vals []float64) any {
	switch dt {
	case dtypes.Float32:
		out := make([]float32, len(vals))
		for i, v := range vals {
			out[i] = float32(v)
		}
		return out
	case dtypes.Float64:
		out := make([]float64, len(vals))
		copy(out, vals)
		return out
	case dtypes.Float16:
		out := make([]float16.Float16, len(vals))
		for i, v := range vals {
			out[i] = float16.FromFloat32(float32(v))
		}
		return out
	case dtypes.BFloat16:
		out := make([]bfloat16.BFloat16, len(vals))
		for i, v := range vals {
			out[i] = bfloat16.FromFloat32(float32(v))
		}
		return out
	default:
		panic("unsupported dtype")
	}
}

func conv1dReadFloat64(t *testing.T, buf compute.Buffer) []float64 {
	t.Helper()
	sh, err := buf.Shape()
	if err != nil {
		t.Fatalf("Shape: %+v", err)
	}
	n := sh.Size()
	out := make([]float64, n)
	switch sh.DType {
	case dtypes.Float32:
		tmp := make([]float32, n)
		if err := buf.ToFlatData(tmp); err != nil {
			t.Fatalf("ToFlatData: %+v", err)
		}
		for i, v := range tmp {
			out[i] = float64(v)
		}
	case dtypes.Float64:
		if err := buf.ToFlatData(out); err != nil {
			t.Fatalf("ToFlatData: %+v", err)
		}
	case dtypes.Float16:
		tmp := make([]float16.Float16, n)
		if err := buf.ToFlatData(tmp); err != nil {
			t.Fatalf("ToFlatData: %+v", err)
		}
		for i, v := range tmp {
			out[i] = float64(v.Float32())
		}
	case dtypes.BFloat16:
		tmp := make([]bfloat16.BFloat16, n)
		if err := buf.ToFlatData(tmp); err != nil {
			t.Fatalf("ToFlatData: %+v", err)
		}
		for i, v := range tmp {
			out[i] = float64(v.Float32())
		}
	default:
		t.Fatalf("unsupported dtype %s", sh.DType)
	}
	return out
}

func conv1dNLCReference(
	inF64, kF64, biasF64, resF64 []float64,
	B, inS, cIn, outS, cOut, K, stride, padLow, inDil, kDil int,
	isKOI bool,
	leakySlope float64,
	hasLeaky bool,
) []float64 {
	dilIn := (inS-1)*inDil + 1
	want := make([]float64, B*outS*cOut)
	for bb := range B {
		for os := range outS {
			for co := range cOut {
				acc := 0.0
				for k := range K {
					pos := os*stride + k*kDil - padLow
					if pos < 0 || pos >= dilIn || pos%inDil != 0 {
						continue
					}
					ipos := pos / inDil
					inBase := (bb*inS + ipos) * cIn
					for ci := range cIn {
						var kv float64
						if isKOI {
							kv = kF64[(k*cOut+co)*cIn+ci]
						} else {
							kv = kF64[(k*cIn+ci)*cOut+co]
						}
						acc += inF64[inBase+ci] * kv
					}
				}
				if biasF64 != nil {
					acc += biasF64[co]
				}
				idx := (bb*outS+os)*cOut + co
				if resF64 != nil {
					acc += resF64[idx]
				}
				if hasLeaky && acc < 0 {
					acc *= leakySlope
				}
				want[idx] = acc
			}
		}
	}
	return want
}

func TestConv1DNLCFastPaths(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	type tcSpec struct {
		name      string
		dt        dtypes.DType
		B, inS    int
		cIn, cOut int
		K         int
		stride    int
		padLow    int
		padHigh   int
		inDil     int
		kDil      int
		isKOI     bool
		withBias  bool
		withRes   bool
		withLeaky bool
		tol       float64
	}
	cases := []tcSpec{
		// Pointwise K=1 zero-copy direct GEMM.
		{"pointwise_f32_bias_leaky", dtypes.Float32, 2, 17, 16, 32, 1, 1, 0, 0, 1, 1, false, true, false, true, 1e-3},
		{"pointwise_f64_koi", dtypes.Float64, 2, 9, 8, 12, 1, 1, 0, 0, 1, 1, true, false, false, false, 1e-10},
		// Transposed 1D conv (col2im_1d_nlc_vec4_f32 & scalar all dtypes).
		{"transpose_f32_s8_k16_vec4", dtypes.Float32, 2, 13, 24, 32, 16, 1, 11, 11, 8, 1, false, true, true, true, 1e-2},
		{"transpose_f32_s2_k4_unaligned", dtypes.Float32, 2, 15, 11, 13, 4, 1, 2, 2, 2, 1, false, true, false, true, 1e-2},
		{"transpose_f32_koi_s4_k8", dtypes.Float32, 1, 9, 12, 16, 8, 1, 5, 5, 4, 1, true, false, false, false, 1e-2},
		{"transpose_f64_s2_k4", dtypes.Float64, 2, 10, 8, 8, 4, 1, 2, 2, 2, 1, false, true, true, true, 1e-10},
		{"transpose_f16_s2_k4", dtypes.Float16, 2, 12, 16, 16, 4, 1, 2, 2, 2, 1, false, true, false, true, 5e-2},
		{"transpose_bf16_s2_k4", dtypes.BFloat16, 2, 12, 16, 16, 4, 1, 2, 2, 2, 1, false, true, false, true, 1e-1},
		// Large-T implicit-GEMM Tensor Core (outS >= 4096, im2col >= 8 MiB) covering n32 & m128n64, dilated & non-multiple sizes.
		{"tc_f32_n32_dil3_bias_res_leaky", dtypes.Float32, 1, 4103, 32, 32, 7, 1, 9, 9, 1, 3, false, true, true, true, 2e-2},
		{"tc_f32_n32_cout1_convpost", dtypes.Float32, 1, 4100, 32, 1, 7, 1, 3, 3, 1, 1, false, false, false, false, 2e-2},
		{"tc_f32_m128n64_c64_dil5", dtypes.Float32, 1, 4111, 64, 64, 11, 1, 25, 25, 1, 5, false, true, true, true, 5e-2},
		{"tc_f32_m128n64_c128_stride2", dtypes.Float32, 1, 8200, 64, 128, 3, 2, 1, 1, 1, 1, false, true, false, false, 5e-2},
		{"tc_f16_n32_k7", dtypes.Float16, 1, 4100, 32, 32, 7, 1, 3, 3, 1, 1, false, true, true, true, 8e-2},
		{"tc_bf16_n64_k7", dtypes.BFloat16, 1, 4100, 64, 64, 7, 1, 3, 3, 1, 1, false, true, false, true, 2e-1},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.dt == dtypes.BFloat16 && !b.devCtx.Info().SupportsNativeBF16() {
				t.Skip("BF16 not natively supported on this GPU")
			}

			dilIn := (tc.inS-1)*tc.inDil + 1
			effK := (tc.K-1)*tc.kDil + 1
			outS := (dilIn+tc.padLow+tc.padHigh-effK)/tc.stride + 1

			inShape := shapes.Make(tc.dt, tc.B, tc.inS, tc.cIn)
			outShape := shapes.Make(tc.dt, tc.B, outS, tc.cOut)
			axes := compute.ConvolveAxesConfig{
				InputBatch:           0,
				InputSpatial:         []int{1},
				InputChannels:        2,
				KernelSpatial:        []int{0},
				KernelInputChannels:  1,
				KernelOutputChannels: 2,
				OutputBatch:          0,
				OutputSpatial:        []int{1},
				OutputChannels:       2,
			}
			var kShape shapes.Shape
			if tc.isKOI {
				kShape = shapes.Make(tc.dt, tc.K, tc.cOut, tc.cIn)
				axes.KernelOutputChannels = 1
				axes.KernelInputChannels = 2
			} else {
				kShape = shapes.Make(tc.dt, tc.K, tc.cIn, tc.cOut)
			}

			inF64 := make([]float64, inShape.Size())
			for i := range inF64 {
				inF64[i] = float64((i*7+3)%17-8) * 0.0625
			}
			kF64 := make([]float64, kShape.Size())
			for i := range kF64 {
				kF64[i] = float64((i*5+1)%11-5) * 0.0625
			}
			var biasF64, resF64 []float64
			if tc.withBias {
				biasF64 = make([]float64, tc.cOut)
				for i := range biasF64 {
					biasF64[i] = float64((i%7)-3) * 0.125
				}
			}
			if tc.withRes {
				resF64 = make([]float64, outShape.Size())
				for i := range resF64 {
					resF64[i] = float64((i*3+2)%13-6) * 0.0625
				}
			}

			const leakySlope = 0.1
			want := conv1dNLCReference(inF64, kF64, biasF64, resF64,
				tc.B, tc.inS, tc.cIn, outS, tc.cOut, tc.K, tc.stride, tc.padLow, tc.inDil, tc.kDil,
				tc.isKOI, leakySlope, tc.withLeaky)

			builder := b.Builder("conv1d_nlc_" + tc.name)
			f := builder.Main()
			xVal, err := f.Parameter("x", inShape, nil)
			if err != nil {
				t.Fatalf("Parameter x: %+v", err)
			}
			kVal, err := f.Parameter("k", kShape, nil)
			if err != nil {
				t.Fatalf("Parameter k: %+v", err)
			}
			cur, err := f.ConvGeneral(
				xVal, kVal, axes,
				[]int{tc.stride}, [][2]int{{tc.padLow, tc.padHigh}},
				[]int{tc.inDil}, []int{tc.kDil}, 1, 1,
			)
			if err != nil {
				t.Fatalf("ConvGeneral: %+v", err)
			}

			var params []compute.Buffer
			xBuf, err := b.BufferFromFlatData(0, conv1dMakeTypedFlat(tc.dt, inF64), inShape)
			if err != nil {
				t.Fatalf("BufferFromFlatData x: %+v", err)
			}
			defer xBuf.Finalize()
			kBuf, err := b.BufferFromFlatData(0, conv1dMakeTypedFlat(tc.dt, kF64), kShape)
			if err != nil {
				t.Fatalf("BufferFromFlatData k: %+v", err)
			}
			defer kBuf.Finalize()
			params = append(params, xBuf, kBuf)

			if tc.withBias {
				bShape := shapes.Make(tc.dt, 1, 1, tc.cOut)
				bVal, err := f.Parameter("b", bShape, nil)
				if err != nil {
					t.Fatalf("Parameter b: %+v", err)
				}
				cur, err = f.Add(cur, bVal)
				if err != nil {
					t.Fatalf("Add bias: %+v", err)
				}
				bBuf, err := b.BufferFromFlatData(0, conv1dMakeTypedFlat(tc.dt, biasF64), bShape)
				if err != nil {
					t.Fatalf("BufferFromFlatData b: %+v", err)
				}
				defer bBuf.Finalize()
				params = append(params, bBuf)
			}
			if tc.withRes {
				rVal, err := f.Parameter("res", outShape, nil)
				if err != nil {
					t.Fatalf("Parameter res: %+v", err)
				}
				cur, err = f.Add(cur, rVal)
				if err != nil {
					t.Fatalf("Add res: %+v", err)
				}
				rBuf, err := b.BufferFromFlatData(0, conv1dMakeTypedFlat(tc.dt, resF64), outShape)
				if err != nil {
					t.Fatalf("BufferFromFlatData res: %+v", err)
				}
				defer rBuf.Finalize()
				params = append(params, rBuf)
			}
			if tc.withLeaky {
				zeroVal, err := f.Constant(conv1dMakeTypedFlat(tc.dt, []float64{0.0}))
				if err != nil {
					t.Fatalf("Constant 0: %+v", err)
				}
				slopeVal, err := f.Constant(conv1dMakeTypedFlat(tc.dt, []float64{leakySlope}))
				if err != nil {
					t.Fatalf("Constant slope: %+v", err)
				}
				cond, err := f.GreaterOrEqual(cur, zeroVal)
				if err != nil {
					t.Fatalf("GreaterOrEqual: %+v", err)
				}
				neg, err := f.Mul(cur, slopeVal)
				if err != nil {
					t.Fatalf("Mul slope: %+v", err)
				}
				cur, err = f.Where(cond, cur, neg)
				if err != nil {
					t.Fatalf("Where leaky: %+v", err)
				}
			}

			if err := f.Return([]compute.Value{cur}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			execRaw, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			exec := execRaw.(*Executable)
			defer exec.Finalize()

			// Verify FuseConvBiasAct fused bias+residual+LeakyReLU into the single 1D ConvGeneral node.
			if !tc.isKOI && (tc.withBias || tc.withRes || tc.withLeaky) {
				liveNonParam := 0
				for step, node := range exec.mainFn.nodes {
					if !exec.mainFn.live[step] || node.opType == compute.OpTypeParameter || node.opType == compute.OpTypeConstant {
						continue
					}
					liveNonParam++
					if node.opType != compute.OpTypeConvGeneral {
						t.Errorf("expected fused OpTypeConvGeneral, got live op %s", node.opType)
					}
					cp := node.data.(convGeneralParams)
					if cp.HasBias != tc.withBias || cp.HasResidual != tc.withRes {
						t.Errorf("fused conv flags HasBias=%v HasRes=%v, want %v %v", cp.HasBias, cp.HasResidual, tc.withBias, tc.withRes)
					}
					slopeTol := 1e-6
					if tc.dt == dtypes.Float16 || tc.dt == dtypes.BFloat16 {
						slopeTol = 1e-3
					}
					if tc.withLeaky && (cp.Activation != compute.ActivationLeakyRelu || math.Abs(cp.ActivationParam-leakySlope) > slopeTol) {
						t.Errorf("fused conv leaky act=%v param=%v, want LeakyRelu %v", cp.Activation, cp.ActivationParam, leakySlope)
					}
				}
				if liveNonParam != 1 {
					t.Errorf("expected 1 fused live op, got %d", liveNonParam)
				}
			}

			outs, err := exec.Execute(params, nil, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			defer outs[0].Finalize()

			got := conv1dReadFloat64(t, outs[0])
			if len(got) != len(want) {
				t.Fatalf("output len %d != %d", len(got), len(want))
			}
			maxDiff := 0.0
			for i := range want {
				if d := math.Abs(got[i] - want[i]); d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > tc.tol {
				t.Errorf("%s: max abs diff %.6f > tol %.6f (got[0]=%v want[0]=%v)", tc.name, maxDiff, tc.tol, got[0], want[0])
			}
		})
	}
}

func TestElemVMReg8FastPathAndDynamicGraphDeferral(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	dynShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 32}, []string{"T", ""})
	builder := b.Builder("elemvm_reg8_dyn")
	f := builder.Main()
	x, _ := f.Parameter("x", dynShape, nil)
	zeroC, _ := f.Constant([]float32{0.0})
	slopeC, _ := f.Constant([]float32{0.1})
	cond, _ := f.GreaterOrEqual(x, zeroC)
	neg, _ := f.Mul(x, slopeC)
	y, _ := f.Where(cond, x, neg)
	_ = f.Return([]compute.Value{y}, nil)

	execRaw, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	exec := execRaw.(*Executable)
	defer exec.Finalize()

	// Verify cluster uses <= 8 VM registers (triggering fused_elem_vm_vec_reg8_f32).
	foundReg8 := false
	for _, spec := range exec.mainFn.fusedElemVM {
		if spec.NumRegs > 0 && spec.NumRegs <= 8 {
			foundReg8 = true
		}
	}
	if !foundReg8 {
		t.Fatalf("expected FusedElemVM cluster with NumRegs <= 8")
	}

	runLen := func(T int) []float32 {
		sh := shapes.Make(dtypes.Float32, T, 32)
		in := make([]float32, sh.Size())
		for i := range in {
			in[i] = float32((i%11)-5) * 0.5
		}
		buf, err := b.BufferFromFlatData(0, in, sh)
		if err != nil {
			t.Fatalf("BufferFromFlatData: %+v", err)
		}
		defer buf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{buf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute(T=%d): %+v", T, err)
		}
		defer outs[0].Finalize()
		got := make([]float32, sh.Size())
		if err := outs[0].ToFlatData(got); err != nil {
			t.Fatalf("ToFlatData: %+v", err)
		}
		for i, v := range in {
			want := v
			if want < 0 {
				want *= 0.1
			}
			if math.Abs(float64(got[i]-want)) > 1e-5 {
				t.Fatalf("T=%d idx=%d: got=%v want=%v", T, i, got[i], want)
			}
		}
		return got
	}

	// Call #1 for T=64: dynamic executable should run eagerly (seenCount=1, graphExec=0).
	runLen(64)
	if b.api.HasGraphAPI() && exec.mainFn.graphCapturable {
		cache := exec.graphCaches[0]
		if cache == nil || len(cache.entries) != 1 {
			t.Fatalf("expected 1 cache placeholder after call #1, got %v", cache)
		}
		for _, entry := range cache.entries {
			if entry.graphExec != 0 || entry.seenCount != 1 {
				t.Errorf("expected deferred capture on call #1 (graphExec=0, seenCount=1), got graphExec=%v seenCount=%d",
					entry.graphExec, entry.seenCount)
			}
		}
		// Call #2 for T=64: should capture CUDA Graph now.
		runLen(64)
		for _, entry := range cache.entries {
			if entry.graphExec == 0 {
				t.Errorf("expected CUDA Graph to be captured on call #2 of repeated dynamic shape")
			}
		}
		// Call #3 for T=64: fast replay!
		runLen(64)
	}
}
