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

func hardSwishF64(x float64) float64 {
	v := x + 3.0
	if v < 0 {
		v = 0
	} else if v > 6 {
		v = 6
	}
	return x * v / 6.0
}

func hardSigmoidF64(x, alpha float64) float64 {
	v := x*alpha + 0.5
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

func newConvAffineTestBackend(t *testing.T) *Backend {
	t.Helper()
	b, err := New("")
	if err != nil {
		t.Skipf("CUDA backend unavailable: %v", err)
	}
	t.Cleanup(func() { b.Finalize() })
	return b.(*Backend)
}

func TestElimIdentityUnblocksConvFusion(t *testing.T) {
	b := newConvAffineTestBackend(t)

	const (
		B    = 2
		H    = 4
		W    = 4
		cIn  = 4
		cOut = 8
	)
	bld := b.Builder("test_elim_identity_conv")
	fn := bld.Main()
	x, err := fn.Parameter("x", shapes.Make(dtypes.Float32, B, H, W, cIn), nil)
	if err != nil {
		t.Fatalf("Parameter: %+v", err)
	}
	wData := make([]float32, 1*1*cIn*cOut)
	for i := range wData {
		wData[i] = float32((i%7)-3) * 0.125
	}
	biasData := make([]float32, cOut)
	for i := range biasData {
		biasData[i] = float32(i-3) * 0.2
	}
	wNode, err := fn.Constant(wData, 1, 1, cIn, cOut)
	if err != nil {
		t.Fatalf("Constant w: %+v", err)
	}
	bNode, err := fn.Constant(biasData, 1, 1, 1, cOut)
	if err != nil {
		t.Fatalf("Constant bias: %+v", err)
	}
	axes := compute.ConvolveAxesConfig{
		InputBatch: 0, InputSpatial: []int{1, 2}, InputChannels: 3,
		KernelSpatial: []int{0, 1}, KernelInputChannels: 2, KernelOutputChannels: 3,
		OutputBatch: 0, OutputSpatial: []int{1, 2}, OutputChannels: 3,
	}
	c1, err := fn.ConvGeneral(x, wNode, axes, []int{1, 1}, nil, nil, nil, 1, 1)
	if err != nil {
		t.Fatalf("ConvGeneral 1: %+v", err)
	}
	add1, err := fn.Add(c1, bNode)
	if err != nil {
		t.Fatalf("Add 1: %+v", err)
	}
	id1, err := fn.Identity(add1)
	if err != nil {
		t.Fatalf("Identity 1: %+v", err)
	}
	id2, err := fn.Identity(id1)
	if err != nil {
		t.Fatalf("Identity 2: %+v", err)
	}
	relu, err := fn.FusedActivation(id2, compute.ActivationConfig{Type: compute.ActivationRelu})
	if err != nil {
		t.Fatalf("FusedActivation Relu: %+v", err)
	}

	// Second 1x1 conv with Identity before decomposed HardSigmoid(alpha=1/6, beta=0.5).
	w2Data := make([]float32, 1*1*cOut*cOut)
	for i := range w2Data {
		w2Data[i] = float32((i%5)-2) * 0.1
	}
	w2Node, err := fn.Constant(w2Data, 1, 1, cOut, cOut)
	if err != nil {
		t.Fatalf("Constant w2: %+v", err)
	}
	c2, err := fn.ConvGeneral(relu, w2Node, axes, []int{1, 1}, nil, nil, nil, 1, 1)
	if err != nil {
		t.Fatalf("ConvGeneral 2: %+v", err)
	}
	add2, err := fn.Add(c2, bNode)
	if err != nil {
		t.Fatalf("Add 2: %+v", err)
	}
	id3, err := fn.Identity(add2)
	if err != nil {
		t.Fatalf("Identity 3: %+v", err)
	}
	alphaC, _ := fn.Constant([]float32{1.0 / 6.0})
	betaC, _ := fn.Constant([]float32{0.5})
	zeroC, _ := fn.Constant([]float32{0.0})
	oneC, _ := fn.Constant([]float32{1.0})
	mulA, _ := fn.Mul(id3, alphaC)
	addB, _ := fn.Add(mulA, betaC)
	hsig, _ := fn.Clamp(zeroC, addB, oneC)
	// Also test an escaping Identity on the function output.
	outID, _ := fn.Identity(hsig)

	if err := fn.Return([]compute.Value{outID}, nil); err != nil {
		t.Fatalf("Return: %+v", err)
	}
	exec, err := bld.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	defer exec.Finalize()

	cudaExec := exec.(*Executable)
	cf := cudaExec.mainFn
	liveConvs := 0
	liveActs := 0
	liveClamps := 0
	liveInternalIDs := 0
	for id, n := range cf.nodes {
		if !cf.live[id] {
			continue
		}
		switch n.opType {
		case compute.OpTypeConvGeneral:
			liveConvs++
			p := n.data.(convGeneralParams)
			if !p.HasBias || (p.Activation == compute.ActivationNone && !p.HasClamp) {
				t.Errorf("conv node %d expected fused bias+act/clamp, got hasBias=%v act=%v hasClamp=%v", id, p.HasBias, p.Activation, p.HasClamp)
			}
		case compute.OpTypeFusedActivation:
			liveActs++
		case compute.OpTypeClamp:
			liveClamps++
		case compute.OpTypeIdentity:
			if !cf.isOutput[id] {
				liveInternalIDs++
			}
		}
	}
	if liveConvs != 2 || liveActs != 0 || liveClamps != 0 || liveInternalIDs != 0 {
		t.Fatalf("unexpected live ops: convs=%d acts=%d clamps=%d internalIDs=%d", liveConvs, liveActs, liveClamps, liveInternalIDs)
	}

	// Execute twice (triggers CUDA Graph capture + replay) and verify numerical values.
	inData := make([]float32, B*H*W*cIn)
	for i := range inData {
		inData[i] = float32((i%11)-5) * 0.25
	}
	for run := range 2 {
		inBuf, err := b.BufferFromFlatData(0, inData, shapes.Make(dtypes.Float32, B, H, W, cIn))
		if err != nil {
			t.Fatalf("run %d BufferFromFlatData: %+v", run, err)
		}
		outs, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
		_ = inBuf.Finalize()
		if err != nil {
			t.Fatalf("run %d Execute: %+v", run, err)
		}
		got := make([]float32, B*H*W*cOut)
		if err := outs[0].ToFlatData(got); err != nil {
			_ = outs[0].Finalize()
			t.Fatalf("run %d BufferToFlatData: %+v", run, err)
		}
		_ = outs[0].Finalize()

		// Compute reference.
		for bi := range B {
			for hi := range H {
				for wi := range W {
					var h1 [cOut]float64
					for co := range cOut {
						sum := float64(biasData[co])
						for ci := range cIn {
							sum += float64(inData[((bi*H+hi)*W+wi)*cIn+ci]) * float64(wData[ci*cOut+co])
						}
						if sum < 0 {
							sum = 0
						}
						h1[co] = sum
					}
					for co := range cOut {
						sum := float64(biasData[co])
						for ci := range cOut {
							sum += h1[ci] * float64(w2Data[ci*cOut+co])
						}
						want := hardSigmoidF64(sum, 1.0/6.0)
						idx := ((bi*H+hi)*W+wi)*cOut + co
						if diff := math.Abs(float64(got[idx]) - want); diff > 1e-4 {
							t.Fatalf("run %d idx %d: got %g, want %g (diff=%g)", run, idx, got[idx], want, diff)
						}
					}
				}
			}
		}
	}
}

func TestFoldConvAffineAndBatchNorm(t *testing.T) {
	b := newConvAffineTestBackend(t)

	t.Run("NCHWTrunkDecomposedBNAndHardSwish", func(t *testing.T) {
		// 4-conv NCHW trunk (triggers layout_opt NCHW->NHWC + foldConvAffinePass + FuseConvBiasAct),
		// mixing standard 3x3, depthwise 3x3, 1x1 pointwise, and native BatchNormForInference.
		const (
			B = 2
			H = 8
			W = 8
			C = 8
		)
		bld := b.Builder("test_conv_bn_nchw_trunk")
		fn := bld.Main()
		x, err := fn.Parameter("x", shapes.Make(dtypes.Float32, B, C, H, W), nil)
		if err != nil {
			t.Fatalf("Parameter: %+v", err)
		}
		axes := compute.ConvolveAxesConfig{
			InputBatch: 0, InputChannels: 1, InputSpatial: []int{2, 3},
			KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2, 3},
			OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2, 3},
		}

		makeVec := func(seed float32, positive bool) []float32 {
			v := make([]float32, C)
			for i := range C {
				val := seed + float32(i)*0.17
				if positive {
					val = float32(math.Abs(float64(val))) + 0.1
				} else if i%2 == 1 {
					val = -val
				}
				v[i] = val
			}
			return v
		}
		makeKernel := func(o, inC, kh, kw int, scale float32) []float32 {
			k := make([]float32, o*inC*kh*kw)
			for i := range k {
				k[i] = float32(((i*7)%13)-6) * scale
			}
			return k
		}

		addDecomposedBN := func(cur compute.Value, gamma, beta, mean, variance []float32, eps float32) compute.Value {
			gC, _ := fn.Constant(gamma, 1, C, 1, 1)
			bC, _ := fn.Constant(beta, 1, C, 1, 1)
			mC, _ := fn.Constant(mean, 1, C, 1, 1)
			vC, _ := fn.Constant(variance, 1, C, 1, 1)
			eC, _ := fn.Constant([]float32{eps})
			sub, _ := fn.Sub(cur, mC)
			vEps, _ := fn.Add(vC, eC)
			den, _ := fn.Sqrt(vEps)
			div, _ := fn.Div(sub, den)
			mul, _ := fn.Mul(div, gC)
			add, _ := fn.Add(mul, bC)
			return add
		}

		// Layer 1: 3x3 standard conv + decomposed BN + HardSwish.
		k1, _ := fn.Constant(makeKernel(C, C, 3, 3, 0.05), C, C, 3, 3)
		c1, _ := fn.ConvGeneral(x, k1, axes, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
		bn1 := addDecomposedBN(c1, makeVec(1.2, true), makeVec(0.3, false), makeVec(0.1, false), makeVec(0.5, true), 1e-5)
		a1, _ := fn.FusedActivation(bn1, compute.ActivationConfig{Type: compute.ActivationHardSwish})

		// Layer 2: 3x3 depthwise conv + decomposed BN + HardSwish.
		k2, _ := fn.Constant(makeKernel(C, 1, 3, 3, 0.08), C, 1, 3, 3)
		c2, _ := fn.ConvGeneral(a1, k2, axes, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, C, 1)
		bn2 := addDecomposedBN(c2, makeVec(0.9, true), makeVec(-0.2, false), makeVec(0.05, false), makeVec(0.25, true), 1e-5)
		a2, _ := fn.FusedActivation(bn2, compute.ActivationConfig{Type: compute.ActivationHardSwish})

		// Layer 3: 1x1 pointwise conv + pre-existing conv bias + decomposed BN + HardSwish.
		k3, _ := fn.Constant(makeKernel(C, C, 1, 1, 0.06), C, C, 1, 1)
		cb3, _ := fn.Constant(makeVec(0.15, false), 1, C, 1, 1)
		c3, _ := fn.ConvGeneral(a2, k3, axes, []int{1, 1}, nil, nil, nil, 1, 1)
		c3b, _ := fn.Add(c3, cb3)
		bn3 := addDecomposedBN(c3b, makeVec(1.5, true), makeVec(0.1, false), makeVec(-0.1, false), makeVec(0.4, true), 1e-5)
		a3, _ := fn.FusedActivation(bn3, compute.ActivationConfig{Type: compute.ActivationHardSwish})

		// Layer 4: 1x1 pointwise conv + native BatchNormForInference + ReLU.
		k4, _ := fn.Constant(makeKernel(C, C, 1, 1, 0.07), C, C, 1, 1)
		c4, _ := fn.ConvGeneral(a3, k4, axes, []int{1, 1}, nil, nil, nil, 1, 1)
		sc4, _ := fn.Constant(makeVec(1.1, true), C)
		off4, _ := fn.Constant(makeVec(0.2, false), C)
		mn4, _ := fn.Constant(makeVec(0.05, false), C)
		vr4, _ := fn.Constant(makeVec(0.3, true), C)
		bn4, _ := fn.BatchNormForInference(c4, sc4, off4, mn4, vr4, 1e-5, 1)
		a4, _ := fn.FusedActivation(bn4, compute.ActivationConfig{Type: compute.ActivationRelu})

		if err := fn.Return([]compute.Value{a4}, nil); err != nil {
			t.Fatalf("Return: %+v", err)
		}
		exec, err := bld.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		cudaExec := exec.(*Executable)
		cf := cudaExec.mainFn
		liveConvs := 0
		liveActs := 0
		liveAdds := 0
		liveBNs := 0
		liveElemVMs := len(cf.fusedElemVM)
		for id, n := range cf.nodes {
			if !cf.live[id] || cf.constHoisted[id] {
				continue
			}
			switch n.opType {
			case compute.OpTypeConvGeneral:
				liveConvs++
				p := n.data.(convGeneralParams)
				if !p.HasBias || p.Activation == compute.ActivationNone {
					t.Errorf("conv node %d expected fused bias+act, got hasBias=%v act=%v", id, p.HasBias, p.Activation)
				}
				if !cf.constHoisted[n.inputs[1].id] {
					t.Errorf("conv node %d kernel input %d expected to be const-hoisted", id, n.inputs[1].id)
				}
			case compute.OpTypeFusedActivation:
				liveActs++
			case compute.OpTypeAdd:
				liveAdds++
			case compute.OpTypeBatchNormForInference:
				liveBNs++
			}
		}
		if liveConvs != 4 || liveActs != 0 || liveAdds != 0 || liveBNs != 0 || liveElemVMs != 0 {
			t.Fatalf("expected all 4 conv+BN+act layers folded; got convs=%d acts=%d adds=%d bns=%d elemVMs=%d",
				liveConvs, liveActs, liveAdds, liveBNs, liveElemVMs)
		}

		// Compare against an un-folded reference graph using runtime Parameter weights.
		refBld := b.Builder("test_conv_bn_nchw_ref")
		rfn := refBld.Main()
		rx, _ := rfn.Parameter("x", shapes.Make(dtypes.Float32, B, C, H, W), nil)
		rk1, _ := rfn.Parameter("k1", shapes.Make(dtypes.Float32, C, C, 3, 3), nil)
		rk2, _ := rfn.Parameter("k2", shapes.Make(dtypes.Float32, C, 1, 3, 3), nil)
		rk3, _ := rfn.Parameter("k3", shapes.Make(dtypes.Float32, C, C, 1, 1), nil)
		rk4, _ := rfn.Parameter("k4", shapes.Make(dtypes.Float32, C, C, 1, 1), nil)
		addRefBN := func(cur compute.Value, gamma, beta, mean, variance []float32, eps float32) compute.Value {
			gC, _ := rfn.Constant(gamma, 1, C, 1, 1)
			bC, _ := rfn.Constant(beta, 1, C, 1, 1)
			mC, _ := rfn.Constant(mean, 1, C, 1, 1)
			vC, _ := rfn.Constant(variance, 1, C, 1, 1)
			eC, _ := rfn.Constant([]float32{eps})
			sub, _ := rfn.Sub(cur, mC)
			vEps, _ := rfn.Add(vC, eC)
			den, _ := rfn.Sqrt(vEps)
			div, _ := rfn.Div(sub, den)
			mul, _ := rfn.Mul(div, gC)
			add, _ := rfn.Add(mul, bC)
			return add
		}
		rc1, _ := rfn.ConvGeneral(rx, rk1, axes, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
		rbn1 := addRefBN(rc1, makeVec(1.2, true), makeVec(0.3, false), makeVec(0.1, false), makeVec(0.5, true), 1e-5)
		ra1, _ := rfn.FusedActivation(rbn1, compute.ActivationConfig{Type: compute.ActivationHardSwish})
		rc2, _ := rfn.ConvGeneral(ra1, rk2, axes, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, C, 1)
		rbn2 := addRefBN(rc2, makeVec(0.9, true), makeVec(-0.2, false), makeVec(0.05, false), makeVec(0.25, true), 1e-5)
		ra2, _ := rfn.FusedActivation(rbn2, compute.ActivationConfig{Type: compute.ActivationHardSwish})
		rcb3, _ := rfn.Constant(makeVec(0.15, false), 1, C, 1, 1)
		rc3, _ := rfn.ConvGeneral(ra2, rk3, axes, []int{1, 1}, nil, nil, nil, 1, 1)
		rc3b, _ := rfn.Add(rc3, rcb3)
		rbn3 := addRefBN(rc3b, makeVec(1.5, true), makeVec(0.1, false), makeVec(-0.1, false), makeVec(0.4, true), 1e-5)
		ra3, _ := rfn.FusedActivation(rbn3, compute.ActivationConfig{Type: compute.ActivationHardSwish})
		rc4, _ := rfn.ConvGeneral(ra3, rk4, axes, []int{1, 1}, nil, nil, nil, 1, 1)
		rsc4, _ := rfn.Constant(makeVec(1.1, true), C)
		roff4, _ := rfn.Constant(makeVec(0.2, false), C)
		rmn4, _ := rfn.Constant(makeVec(0.05, false), C)
		rvr4, _ := rfn.Constant(makeVec(0.3, true), C)
		rbn4, _ := rfn.BatchNormForInference(rc4, rsc4, roff4, rmn4, rvr4, 1e-5, 1)
		ra4, _ := rfn.FusedActivation(rbn4, compute.ActivationConfig{Type: compute.ActivationRelu})
		if err := rfn.Return([]compute.Value{ra4}, nil); err != nil {
			t.Fatalf("ref Return: %+v", err)
		}
		refExec, err := refBld.Compile()
		if err != nil {
			t.Fatalf("ref Compile: %+v", err)
		}
		defer refExec.Finalize()

		inData := make([]float32, B*C*H*W)
		for i := range inData {
			inData[i] = float32(((i*5)%17)-8) * 0.2
		}
		rk1Buf, _ := b.BufferFromFlatData(0, makeKernel(C, C, 3, 3, 0.05), shapes.Make(dtypes.Float32, C, C, 3, 3))
		rk2Buf, _ := b.BufferFromFlatData(0, makeKernel(C, 1, 3, 3, 0.08), shapes.Make(dtypes.Float32, C, 1, 3, 3))
		rk3Buf, _ := b.BufferFromFlatData(0, makeKernel(C, C, 1, 1, 0.06), shapes.Make(dtypes.Float32, C, C, 1, 1))
		rk4Buf, _ := b.BufferFromFlatData(0, makeKernel(C, C, 1, 1, 0.07), shapes.Make(dtypes.Float32, C, C, 1, 1))
		defer rk1Buf.Finalize()
		defer rk2Buf.Finalize()
		defer rk3Buf.Finalize()
		defer rk4Buf.Finalize()

		inRefBuf, _ := b.BufferFromFlatData(0, inData, shapes.Make(dtypes.Float32, B, C, H, W))
		defer inRefBuf.Finalize()
		refOuts, err := refExec.Execute([]compute.Buffer{inRefBuf, rk1Buf, rk2Buf, rk3Buf, rk4Buf}, nil, 0)
		if err != nil {
			t.Fatalf("ref Execute: %+v", err)
		}
		want := make([]float32, B*C*H*W)
		_ = refOuts[0].ToFlatData(want)
		_ = refOuts[0].Finalize()

		// Run twice on folded exec to test both capture and CUDA Graph replay.
		for run := range 2 {
			inBuf, _ := b.BufferFromFlatData(0, inData, shapes.Make(dtypes.Float32, B, C, H, W))
			outs, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
			_ = inBuf.Finalize()
			if err != nil {
				t.Fatalf("run %d Execute: %+v", run, err)
			}
			got := make([]float32, B*C*H*W)
			_ = outs[0].ToFlatData(got)
			_ = outs[0].Finalize()
			var maxDiff float64
			for i := range want {
				if d := math.Abs(float64(got[i]) - float64(want[i])); d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > 1e-2 {
				t.Fatalf("run %d maxDiff=%g exceeds 1e-2", run, maxDiff)
			}
		}
	})

	t.Run("DTypesF64BF16AndF16Safety", func(t *testing.T) {
		const (
			B = 2
			T = 6
			C = 4
		)
		axes1D := compute.ConvolveAxesConfig{
			InputBatch: 0, InputSpatial: []int{1}, InputChannels: 2,
			KernelSpatial: []int{0}, KernelInputChannels: 1, KernelOutputChannels: 2,
			OutputBatch: 0, OutputSpatial: []int{1}, OutputChannels: 2,
		}
		for _, tc := range []struct {
			name       string
			dt         dtypes.DType
			expectFold bool
			tol        float64
		}{
			{"Float64", dtypes.Float64, true, 1e-10},
			{"BFloat16", dtypes.BFloat16, true, 5e-2},
			{"Float16NotFolded", dtypes.Float16, false, 2e-2},
		} {
			t.Run(tc.name, func(t *testing.T) {
				if tc.dt == dtypes.BFloat16 && !b.devCtx.Info().SupportsNativeBF16() {
					t.Skip("GPU lacks native BF16")
				}
				bld := b.Builder("test_conv_affine_" + tc.name)
				fn := bld.Main()
				x, _ := fn.Parameter("x", shapes.Make(tc.dt, B, T, C), nil)
				kF32 := make([]float32, 3*C*C)
				for i := range kF32 {
					kF32[i] = float32((i%5)-2) * 0.1
				}
				scF32 := []float32{1.5, -0.75, 2.0, 0.5}
				bsF32 := []float32{0.1, -0.2, 0.3, -0.1}
				inF32 := make([]float32, B*T*C)
				for i := range inF32 {
					inF32[i] = float32((i%7)-3) * 0.25
				}

				toSlice := func(src []float32) any {
					switch tc.dt {
					case dtypes.Float64:
						out := make([]float64, len(src))
						for i, v := range src {
							out[i] = float64(v)
						}
						return out
					case dtypes.BFloat16:
						out := make([]bfloat16.BFloat16, len(src))
						for i, v := range src {
							out[i] = bfloat16.FromFloat32(v)
						}
						return out
					case dtypes.Float16:
						out := make([]float16.Float16, len(src))
						for i, v := range src {
							out[i] = float16.FromFloat32(v)
						}
						return out
					default:
						return src
					}
				}
				kNode, _ := fn.Constant(toSlice(kF32), 3, C, C)
				scNode, _ := fn.Constant(toSlice(scF32), 1, 1, C)
				bsNode, _ := fn.Constant(toSlice(bsF32), 1, 1, C)

				c, _ := fn.ConvGeneral(x, kNode, axes1D, []int{1}, [][2]int{{1, 1}}, nil, nil, 1, 1)
				m, _ := fn.Mul(c, scNode)
				a, _ := fn.Add(m, bsNode)
				y, _ := fn.FusedActivation(a, compute.ActivationConfig{Type: compute.ActivationHardSwish})
				if err := fn.Return([]compute.Value{y}, nil); err != nil {
					t.Fatalf("Return: %+v", err)
				}
				exec, err := bld.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				cf := exec.(*Executable).mainFn
				hasFoldedAct := false
				for id, n := range cf.nodes {
					if cf.live[id] && n.opType == compute.OpTypeConvGeneral {
						p := n.data.(convGeneralParams)
						if p.HasBias && p.Activation == compute.ActivationHardSwish {
							hasFoldedAct = true
						}
					}
				}
				if hasFoldedAct != tc.expectFold {
					t.Fatalf("dtype %s: hasFoldedAct=%v, want %v", tc.dt, hasFoldedAct, tc.expectFold)
				}

				inBuf, err := b.BufferFromFlatData(0, toSlice(inF32), shapes.Make(tc.dt, B, T, C))
				if err != nil {
					t.Fatalf("BufferFromFlatData: %+v", err)
				}
				outs, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
				_ = inBuf.Finalize()
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				defer outs[0].Finalize()

				gotF64 := make([]float64, B*T*C)
				switch tc.dt {
				case dtypes.Float64:
					_ = outs[0].ToFlatData(gotF64)
				case dtypes.BFloat16:
					tmp := make([]bfloat16.BFloat16, B*T*C)
					_ = outs[0].ToFlatData(tmp)
					for i, v := range tmp {
						gotF64[i] = float64(v.Float32())
					}
				case dtypes.Float16:
					tmp := make([]float16.Float16, B*T*C)
					_ = outs[0].ToFlatData(tmp)
					for i, v := range tmp {
						gotF64[i] = float64(v.Float32())
					}
				}

				for bi := range B {
					for ti := range T {
						for co := range C {
							sum := 0.0
							for kw := range 3 {
								it := ti + kw - 1
								if it < 0 || it >= T {
									continue
								}
								for ci := range C {
									sum += float64(inF32[(bi*T+it)*C+ci]) * float64(kF32[(kw*C+ci)*C+co])
								}
							}
							want := hardSwishF64(sum*float64(scF32[co]) + float64(bsF32[co]))
							idx := (bi*T+ti)*C + co
							if diff := math.Abs(gotF64[idx] - want); diff > tc.tol {
								t.Fatalf("idx %d: got %g, want %g (diff=%g > %g)", idx, gotF64[idx], want, diff, tc.tol)
							}
						}
					}
				}
			})
		}
	})
}

func TestHostOnlyDynamicShapeVectorAndCUDAGraph(t *testing.T) {
	b := newConvAffineTestBackend(t)

	// Reproduces ONNX dynamic Shape -> Slice -> Concat([batch], [-1]) -> Slice -> Reshape([])
	// -> Equal(0) -> Where(eq, DynamicDimensionSize, val) -> DynamicReshape -> DotGeneral.
	const (
		C = 16
		N = 4
	)
	bld := b.Builder("test_host_only_dyn_shape_vec")
	fn := bld.Main()
	inSym := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, C, 1, 1}, []string{"batch", "", "", ""})
	x, err := fn.Parameter("x", inSym, nil)
	if err != nil {
		t.Fatalf("Parameter: %+v", err)
	}
	wData := make([]float32, C*N)
	for i := range wData {
		wData[i] = float32((i%5)-2) * 0.25
	}
	wNode, _ := fn.Constant(wData, C, N)

	dynShape, err := fn.DynamicShape(x)
	if err != nil {
		t.Fatalf("DynamicShape: %+v", err)
	}
	sl0, err := fn.Slice(dynShape, []int{0}, []int{1}, []int{1})
	if err != nil {
		t.Fatalf("Slice 0: %+v", err)
	}
	negOne, err := fn.Constant([]int64{-1}, 1)
	if err != nil {
		t.Fatalf("Constant [-1]: %+v", err)
	}
	cat, err := fn.Concatenate(0, sl0, negOne)
	if err != nil {
		t.Fatalf("Concatenate: %+v", err)
	}
	sl1, err := fn.Slice(cat, []int{0}, []int{1}, []int{1})
	if err != nil {
		t.Fatalf("Slice 1: %+v", err)
	}
	dimScalar, err := fn.Reshape(sl1)
	if err != nil {
		t.Fatalf("Reshape scalar: %+v", err)
	}
	zeroI64, err := fn.Constant([]int64{0})
	if err != nil {
		t.Fatalf("Constant 0: %+v", err)
	}
	isZero, err := fn.Equal(dimScalar, zeroI64)
	if err != nil {
		t.Fatalf("Equal: %+v", err)
	}
	dimB, err := fn.DynamicDimensionSize(x, 0)
	if err != nil {
		t.Fatalf("DynamicDimensionSize: %+v", err)
	}
	resolvedB, err := fn.Where(isZero, dimB, dimScalar)
	if err != nil {
		t.Fatalf("Where: %+v", err)
	}
	reshaped, err := fn.DynamicReshape(x,
		compute.DynamicDimensionSpec{Name: "batch", Value: resolvedB},
		compute.DynamicDimensionSpec{Static: C},
	)
	if err != nil {
		t.Fatalf("DynamicReshape: %+v", err)
	}
	dot, err := fn.DotGeneral(reshaped, []int{1}, nil, wNode, []int{0}, nil, compute.DotGeneralConfig{})
	if err != nil {
		t.Fatalf("DotGeneral: %+v", err)
	}
	act, err := fn.FusedActivation(dot, compute.ActivationConfig{Type: compute.ActivationRelu})
	if err != nil {
		t.Fatalf("FusedActivation: %+v", err)
	}
	twoC, _ := fn.Constant([]float32{2.0})
	out, err := fn.Mul(act, twoC)
	if err != nil {
		t.Fatalf("Mul: %+v", err)
	}
	if err := fn.Return([]compute.Value{out}, nil); err != nil {
		t.Fatalf("Return: %+v", err)
	}
	exec, err := bld.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	defer exec.Finalize()

	cudaExec := exec.(*Executable)
	cf := cudaExec.mainFn
	for _, check := range []struct {
		name string
		val  compute.Value
	}{
		{"DynamicShape", dynShape},
		{"Slice0", sl0},
		{"Concatenate", cat},
		{"Slice1", sl1},
		{"ReshapeScalar", dimScalar},
		{"Equal", isZero},
		{"DynamicDimensionSize", dimB},
		{"Where", resolvedB},
	} {
		id := check.val.(*irNode).id
		if !cf.hostOnly[id] {
			t.Errorf("expected %s (node %d) to be marked hostOnly", check.name, id)
		}
	}

	// Execute 3 times per batch size (run 1 = eager warmup for dynamic graph, run 2 = capture,
	// run 3 = CUDA Graph replay) and verify both results and zero capture failures.
	for _, B := range []int{1, 4, 16} {
		inData := make([]float32, B*C)
		for i := range inData {
			inData[i] = float32((i%9)-4) * 0.2
		}
		for run := range 3 {
			inBuf, err := b.BufferFromFlatData(0, inData, shapes.Make(dtypes.Float32, B, C, 1, 1))
			if err != nil {
				t.Fatalf("B=%d run=%d BufferFromFlatData: %+v", B, run, err)
			}
			outs, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
			_ = inBuf.Finalize()
			if err != nil {
				t.Fatalf("B=%d run=%d Execute: %+v", B, run, err)
			}
			got := make([]float32, B*N)
			if err := outs[0].ToFlatData(got); err != nil {
				_ = outs[0].Finalize()
				t.Fatalf("B=%d run=%d BufferToFlatData: %+v", B, run, err)
			}
			_ = outs[0].Finalize()

			for bi := range B {
				for ni := range N {
					sum := 0.0
					for ci := range C {
						sum += float64(inData[bi*C+ci]) * float64(wData[ci*N+ni])
					}
					if sum < 0 {
						sum = 0
					}
					want := sum * 2.0
					if diff := math.Abs(float64(got[bi*N+ni]) - want); diff > 2e-3 {
						t.Fatalf("B=%d run=%d [%d,%d]: got %g, want %g", B, run, bi, ni, got[bi*N+ni], want)
					}
				}
			}
		}
	}

	// Verify CUDA Graph captured cleanly for all 3 dynamic batch shapes with zero capture failures.
	cache := cudaExec.graphCaches[0]
	if cache == nil || len(cache.entries) < 3 {
		t.Fatalf("expected >= 3 captured dynamic-shape CUDA Graph entries, got %v", cache)
	}
	for key, entry := range cache.entries {
		if entry.captureFailures != 0 || entry.disabled || entry.graphExec == 0 {
			t.Errorf("graph key %q failed capture: failures=%d disabled=%v graphExec=%v",
				key, entry.captureFailures, entry.disabled, entry.graphExec)
		}
	}
}
