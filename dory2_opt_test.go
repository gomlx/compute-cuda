// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/passes"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/shapes"
)

func toBF16Slice(xs []float32) []bfloat16.BFloat16 {
	out := make([]bfloat16.BFloat16, len(xs))
	for i, v := range xs {
		out[i] = bfloat16.FromFloat32(v)
	}
	return out
}

func fromBF16Slice(xs []bfloat16.BFloat16) []float32 {
	out := make([]float32, len(xs))
	for i, v := range xs {
		out[i] = v.Float32()
	}
	return out
}

func TestRelu2FusedDenseAndElemVM(t *testing.T) {
	bRaw, err := New("")
	if err != nil {
		t.Fatal(err)
	}
	defer bRaw.Finalize()
	b := bRaw.(*Backend)

	// 1. FusedDense with ActivationRelu2 (M=1 GEMV + M=4 GEMM) in BFloat16.
	for _, M := range []int{1, 4} {
		const K, N = 32, 64
		xF32 := make([]float32, M*K)
		wF32 := make([]float32, N*K)
		for i := range xF32 {
			xF32[i] = float32((i%11)-5) * 0.15
		}
		for i := range wF32 {
			wF32[i] = float32(((i*7)%13)-6) * 0.12
		}
		xBF := toBF16Slice(xF32)
		wBF := toBF16Slice(wF32)

		bld := b.Builder("relu2_dense")
		fn := bld.Main()
		xNode, err := fn.Parameter("x", shapes.Make(dtypes.BFloat16, M, K), nil)
		if err != nil {
			t.Fatal(err)
		}
		wNode, err := fn.Constant(wBF, N, K)
		if err != nil {
			t.Fatal(err)
		}
		dense, err := fn.(compute.FusedOps).FusedDense(xNode, wNode, nil, compute.DenseConfig{
			WeightLayout: compute.DenseLayoutOutputsInput,
		})
		if err != nil {
			t.Fatal(err)
		}
		outNode, err := fn.(compute.FusedOps).FusedActivation(dense, compute.ActivationConfig{
			Type: compute.ActivationRelu2,
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := fn.Return([]compute.Value{outNode}, nil); err != nil {
			t.Fatal(err)
		}
		exec, err := bld.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()

		xBuf, err := b.BufferFromFlatData(0, xBF, shapes.Make(dtypes.BFloat16, M, K))
		if err != nil {
			t.Fatal(err)
		}
		defer xBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer outs[0].Finalize()
		gotBF := make([]bfloat16.BFloat16, M*N)
		if err := outs[0].ToFlatData(gotBF); err != nil {
			t.Fatal(err)
		}
		got := fromBF16Slice(gotBF)
		for m := range M {
			for n := range N {
				var sum float64
				for k := range K {
					sum += float64(xBF[m*K+k].Float32()) * float64(wBF[n*K+k].Float32())
				}
				want := 0.0
				if sum > 0 {
					want = sum * sum
				}
				diff := math.Abs(float64(got[m*N+n]) - want)
				tol := math.Max(0.05, math.Abs(want)*0.02)
				if diff > tol {
					t.Fatalf("M=%d [%d,%d]: got=%v want=%v (diff=%v)", M, m, n, got[m*N+n], want, diff)
				}
			}
		}
	}

	// 2. ElemVM with ActivationRelu2 fused inside an elementwise subgraph.
	{
		const N = 128
		a := make([]float32, N)
		c := make([]float32, N)
		for i := range N {
			a[i] = float32(i-64) * 0.05
			c[i] = float32((i%9)-4) * 0.2
		}
		bld := b.Builder("relu2_elemvm")
		fn := bld.Main()
		aNode, _ := fn.Parameter("a", shapes.Make(dtypes.Float32, N), nil)
		cNode, _ := fn.Parameter("c", shapes.Make(dtypes.Float32, N), nil)
		sNode, _ := fn.Add(aNode, cNode)
		rNode, _ := fn.(compute.FusedOps).FusedActivation(sNode, compute.ActivationConfig{Type: compute.ActivationRelu2})
		oNode, _ := fn.Add(rNode, cNode)
		if err := fn.Return([]compute.Value{oNode}, nil); err != nil {
			t.Fatal(err)
		}
		exec, err := bld.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()
		ce := exec.(*Executable)
		if len(ce.mainFn.fusedElemVM) != 1 {
			t.Fatalf("expected Relu2 chain to fuse into 1 FusedElemVM, got %d", len(ce.mainFn.fusedElemVM))
		}
		aBuf, _ := b.BufferFromFlatData(0, a, shapes.Make(dtypes.Float32, N))
		cBuf, _ := b.BufferFromFlatData(0, c, shapes.Make(dtypes.Float32, N))
		defer aBuf.Finalize()
		defer cBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{aBuf, cBuf}, []bool{false, false}, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer outs[0].Finalize()
		got := make([]float32, N)
		_ = outs[0].ToFlatData(got)
		for i := range N {
			v := float64(a[i] + c[i])
			if v < 0 {
				v = 0
			}
			want := v*v + float64(c[i])
			if math.Abs(float64(got[i])-want) > 1e-4 {
				t.Fatalf("ElemVM Relu2 [%d]: got=%v want=%v", i, got[i], want)
			}
		}
	}
}

func TestConstDenseHoistAndAdaLNGammaScale(t *testing.T) {
	bRaw, err := New("")
	if err != nil {
		t.Fatal(err)
	}
	defer bRaw.Finalize()
	b := bRaw.(*Backend)

	const B, D, H = 2, 64, 16
	xF32 := make([]float32, B*D)
	for i := range xF32 {
		xF32[i] = float32((i%13)-6) * 0.2
	}
	xBF := toBF16Slice(xF32)

	loopEmbF32 := make([]float32, H)
	for i := range H {
		loopEmbF32[i] = float32(i+1) * 0.05
	}
	loopEmbBF := toBF16Slice(loopEmbF32)

	wScaleF32 := make([]float32, D*H)
	wShiftF32 := make([]float32, D*H)
	for i := range wScaleF32 {
		wScaleF32[i] = float32(((i*3)%11)-5) * 0.04
		wShiftF32[i] = float32(((i*5)%9)-4) * 0.03
	}
	wScaleBF := toBF16Slice(wScaleF32)
	wShiftBF := toBF16Slice(wShiftF32)

	gammaF32 := make([]float32, D)
	for i := range D {
		gammaF32[i] = 0.8 + float32(i%7)*0.05
	}
	oneBF := []bfloat16.BFloat16{bfloat16.FromFloat32(1.0)}

	bld := b.Builder("const_dense_adaln")
	fn := bld.Main()
	xNode, _ := fn.Parameter("x", shapes.Make(dtypes.BFloat16, B, D), nil)
	embC, _ := fn.Constant(loopEmbBF, 1, H)
	wScaleC, _ := fn.Constant(wScaleBF, D, H)
	wShiftC, _ := fn.Constant(wShiftBF, D, H)
	gammaC, _ := fn.Constant(gammaF32, D)
	oneC, _ := fn.Constant(oneBF)

	// Pure-constant conditioning projections: should be hoisted at compile time!
	scaleDelta, _ := fn.(compute.FusedOps).FusedDense(embC, wScaleC, nil, compute.DenseConfig{WeightLayout: compute.DenseLayoutOutputsInput})
	oneBcast, _ := fn.BroadcastInDim(oneC, shapes.Make(dtypes.BFloat16, 1, D), nil)
	scale1D, _ := fn.Add(scaleDelta, oneBcast)
	shift1D, _ := fn.(compute.FusedOps).FusedDense(embC, wShiftC, nil, compute.DenseConfig{WeightLayout: compute.DenseLayoutOutputsInput})

	// RMSNorm(x, gamma[F32]) * scale1D[BF16] + shift1D[BF16] -> folded into FusedLayerNorm(HasGammaScale, HasBeta)!
	ln, _ := fn.(compute.FusedOps).FusedLayerNorm(xNode, gammaC, nil, compute.FusedLayerNormConfig{
		Axes:    []int{1},
		Epsilon: 1e-5,
		RMSNorm: true,
	})
	scaleB, _ := fn.BroadcastInDim(scale1D, shapes.Make(dtypes.BFloat16, B, D), []int{0, 1})
	shiftB, _ := fn.BroadcastInDim(shift1D, shapes.Make(dtypes.BFloat16, B, D), []int{0, 1})
	scaled, _ := fn.Mul(ln, scaleB)
	outNode, _ := fn.Add(scaled, shiftB)
	if err := fn.Return([]compute.Value{outNode}, nil); err != nil {
		t.Fatal(err)
	}

	exec, err := bld.Compile()
	if err != nil {
		t.Fatal(err)
	}
	defer exec.Finalize()
	ce := exec.(*Executable)

	liveDense := 0
	hasPreFoldedGamma := false
	for id, nd := range ce.mainFn.nodes {
		if !ce.mainFn.live[id] {
			continue
		}
		if nd.opType == compute.OpTypeFusedDense && ce.mainFn.constBufs[id] == nil {
			liveDense++
		}
		if nd.opType == compute.OpTypeFusedLayerNorm {
			if p, ok := nd.data.(fusedLayerNormParams); ok && p.HasGammaScale && ce.mainFn.scaledNormGamma[id] != nil {
				hasPreFoldedGamma = true
			}
		}
	}
	if liveDense != 0 {
		t.Fatalf("expected pure-constant FusedDense nodes to be hoisted, found %d live runtime FusedDense", liveDense)
	}
	if !hasPreFoldedGamma {
		t.Fatalf("expected AdaLN FusedLayerNorm(HasGammaScale) with compile-time pre-folded gamma*scale")
	}

	xBuf, _ := b.BufferFromFlatData(0, xBF, shapes.Make(dtypes.BFloat16, B, D))
	defer xBuf.Finalize()
	outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer outs[0].Finalize()
	gotBF := make([]bfloat16.BFloat16, B*D)
	_ = outs[0].ToFlatData(gotBF)
	got := fromBF16Slice(gotBF)

	// Reference FP64 computation.
	scaleRef := make([]float64, D)
	shiftRef := make([]float64, D)
	for d := range D {
		var s, sh float64
		for h := range H {
			e := float64(loopEmbBF[h].Float32())
			s += e * float64(wScaleBF[d*H+h].Float32())
			sh += e * float64(wShiftBF[d*H+h].Float32())
		}
		scaleRef[d] = s + 1.0
		shiftRef[d] = sh
	}
	for row := range B {
		var sq float64
		for d := range D {
			v := float64(xBF[row*D+d].Float32())
			sq += v * v
		}
		invRMS := 1.0 / math.Sqrt(sq/float64(D)+1e-5)
		for d := range D {
			v := float64(xBF[row*D+d].Float32())
			want := v*invRMS*float64(gammaF32[d])*scaleRef[d] + shiftRef[d]
			if math.Abs(float64(got[row*D+d])-want) > 0.03 {
				t.Fatalf("[%d,%d]: got=%v want=%v", row, d, got[row*D+d], want)
			}
		}
	}
}

func TestFusedLinearAttentionDory2BF16Chunkwise(t *testing.T) {
	bRaw, err := New("")
	if err != nil {
		t.Fatal(err)
	}
	defer bRaw.Finalize()
	b := bRaw.(*Backend)

	// Matches Dory2.0 Gated Delta Product ratios: Dk=64, Dv=32, 12x GVA head repeat, BF16, S>=256.
	const B, S, Hk, Hv, Dk, Dv = 1, 320, 2, 24, 64, 32
	qF32 := make([]float32, B*S*Hk*Dk)
	kF32 := make([]float32, B*S*Hk*Dk)
	vF32 := make([]float32, B*S*Hv*Dv)
	gF32 := make([]float32, B*S*Hv)
	betaF32 := make([]float32, B*S*Hv)
	for i := range qF32 {
		qF32[i] = float32(((i*17)%23)-11) * 0.08
		kF32[i] = float32(((i*13)%19)-9) * 0.08
	}
	for i := range vF32 {
		vF32[i] = float32(((i*11)%21)-10) * 0.08
	}
	for i := range gF32 {
		gF32[i] = -0.02 - float32(i%7)*0.015
		betaF32[i] = 0.05 + float32(i%11)*0.04
	}
	qBF, kBF, vBF := toBF16Slice(qF32), toBF16Slice(kF32), toBF16Slice(vF32)
	q64, k64, v64 := make([]float64, len(qBF)), make([]float64, len(kBF)), make([]float64, len(vBF))
	for i := range qBF {
		q64[i] = float64(qBF[i].Float32())
		k64[i] = float64(kBF[i].Float32())
	}
	for i := range vBF {
		v64[i] = float64(vBF[i].Float32())
	}
	g64, beta64 := make([]float64, len(gF32)), make([]float64, len(betaF32))
	for i := range gF32 {
		g64[i] = float64(gF32[i])
		beta64[i] = float64(betaF32[i])
	}

	bld := b.Builder("la_dory2_bf16")
	fn := bld.Main()
	qNode, _ := fn.Parameter("q", shapes.Make(dtypes.BFloat16, B, S, Hk, Dk), nil)
	kNode, _ := fn.Parameter("k", shapes.Make(dtypes.BFloat16, B, S, Hk, Dk), nil)
	vNode, _ := fn.Parameter("v", shapes.Make(dtypes.BFloat16, B, S, Hv, Dv), nil)
	gNode, _ := fn.Parameter("g", shapes.Make(dtypes.Float32, B, S, Hv), nil)
	betaNode, _ := fn.Parameter("beta", shapes.Make(dtypes.Float32, B, S, Hv), nil)
	outNode, stNode, err := fn.(compute.FusedOps).FusedLinearAttention(
		qNode, kNode, vNode, compute.AttentionAxesLayoutBSHD,
		&compute.FusedLinearAttentionConfig{
			LogDecay:         gNode,
			Beta:             betaNode,
			UseQKL2Norm:      true,
			ReturnFinalState: true,
		},
	)
	if err != nil {
		t.Fatal(err)
	}
	if err := fn.Return([]compute.Value{outNode, stNode}, nil); err != nil {
		t.Fatal(err)
	}
	exec, err := bld.Compile()
	if err != nil {
		t.Fatal(err)
	}
	defer exec.Finalize()

	qBuf, _ := b.BufferFromFlatData(0, qBF, shapes.Make(dtypes.BFloat16, B, S, Hk, Dk))
	kBuf, _ := b.BufferFromFlatData(0, kBF, shapes.Make(dtypes.BFloat16, B, S, Hk, Dk))
	vBuf, _ := b.BufferFromFlatData(0, vBF, shapes.Make(dtypes.BFloat16, B, S, Hv, Dv))
	gBuf, _ := b.BufferFromFlatData(0, gF32, shapes.Make(dtypes.Float32, B, S, Hv))
	betaBuf, _ := b.BufferFromFlatData(0, betaF32, shapes.Make(dtypes.Float32, B, S, Hv))
	defer qBuf.Finalize()
	defer kBuf.Finalize()
	defer vBuf.Finalize()
	defer gBuf.Finalize()
	defer betaBuf.Finalize()

	outs, err := exec.Execute([]compute.Buffer{qBuf, kBuf, vBuf, gBuf, betaBuf}, make([]bool, 5), 0)
	if err != nil {
		t.Fatal(err)
	}
	defer outs[0].Finalize()
	defer outs[1].Finalize()

	gotOutBF := make([]bfloat16.BFloat16, B*S*Hv*Dv)
	gotSt := make([]float32, B*Hv*Dk*Dv)
	_ = outs[0].ToFlatData(gotOutBF)
	_ = outs[1].ToFlatData(gotSt)
	gotOut := fromBF16Slice(gotOutBF)

	wantOut, wantSt := refLinearAttnF64(q64, k64, v64, g64, beta64, nil, B, S, Hk, Hv, Dk, Dv, true, false, true, false, 0)
	var maxOutDiff, maxStDiff float64
	for i := range wantOut {
		if d := math.Abs(float64(gotOut[i]) - wantOut[i]); d > maxOutDiff {
			maxOutDiff = d
		}
	}
	for i := range wantSt {
		if d := math.Abs(float64(gotSt[i]) - wantSt[i]); d > maxStDiff {
			maxStDiff = d
		}
	}
	if maxOutDiff > 0.03 {
		t.Fatalf("BF16 chunkwise out max diff=%v > 0.03", maxOutDiff)
	}
	if maxStDiff > 0.03 {
		t.Fatalf("BF16 chunkwise finalState max diff=%v > 0.03", maxStDiff)
	}
}

func TestRMSNormGatedGroupStaticAndDynamic(t *testing.T) {
	bRaw, err := New("")
	if err != nil {
		t.Fatal(err)
	}
	defer bRaw.Finalize()
	b := bRaw.(*Backend)

	const numGroups, groupSize = 8, 384
	const totalD = numGroups * groupSize
	const eps = 1e-5

	runCase := func(name string, dynamic bool, seqLen int) {
		t.Run(name, func(t *testing.T) {
			xF32 := make([]float32, seqLen*totalD)
			zF32 := make([]float32, seqLen*totalD)
			wF32 := make([]float32, totalD)
			for i := range xF32 {
				xF32[i] = float32(((i*7)%19)-9) * 0.15
				zF32[i] = float32(((i*5)%17)-8) * 0.2
			}
			for i := range wF32 {
				wF32[i] = 0.5 + float32(i%13)*0.07
			}
			xBF, zBF := toBF16Slice(xF32), toBF16Slice(zF32)

			bld := b.Builder("rmsnorm_gated_group_" + name)
			fn := bld.Main()
			var inShape shapes.Shape
			if dynamic {
				inShape = shapes.MakeDynamic(dtypes.BFloat16, []int{1, shapes.DynamicDim, totalD}, []string{"", "seq_len", ""})
			} else {
				inShape = shapes.Make(dtypes.BFloat16, 1, seqLen, totalD)
			}
			xNode, _ := fn.Parameter("x", inShape, nil)
			zNode, _ := fn.Parameter("z", inShape, nil)
			wNode, _ := fn.Constant(wF32, totalD)

			x32, _ := fn.ConvertDType(xNode, dtypes.Float32)
			z32, _ := fn.ConvertDType(zNode, dtypes.Float32)
			zSilu, _ := fn.(compute.FusedOps).FusedActivation(z32, compute.ActivationConfig{Type: compute.ActivationSilu})
			gated, _ := fn.Mul(x32, zSilu)
			var grouped, unGrouped, wBcast compute.Value
			if dynamic {
				dS, _ := fn.DynamicDimensionSize(gated, 1)
				grouped, _ = fn.DynamicReshape(gated,
					compute.DynamicDimensionSpec{Static: 1},
					compute.DynamicDimensionSpec{Name: "seq_len", Value: dS},
					compute.DynamicDimensionSpec{Static: numGroups},
					compute.DynamicDimensionSpec{Static: groupSize},
				)
				ln, _ := fn.(compute.FusedOps).FusedLayerNorm(grouped, nil, nil, compute.FusedLayerNormConfig{
					Axes:    []int{3},
					Epsilon: eps,
					RMSNorm: true,
				})
				unGrouped, _ = fn.DynamicReshape(ln,
					compute.DynamicDimensionSpec{Static: 1},
					compute.DynamicDimensionSpec{Name: "seq_len", Value: dS},
					compute.DynamicDimensionSpec{Static: totalD},
				)
				wBcast, _ = fn.DynamicBroadcastInDim(wNode, []int{2},
					compute.DynamicDimensionSpec{Static: 1},
					compute.DynamicDimensionSpec{Name: "seq_len", Value: dS},
					compute.DynamicDimensionSpec{Static: totalD},
				)
			} else {
				grouped, _ = fn.Reshape(gated, 1, seqLen, numGroups, groupSize)
				ln, _ := fn.(compute.FusedOps).FusedLayerNorm(grouped, nil, nil, compute.FusedLayerNormConfig{
					Axes:    []int{3},
					Epsilon: eps,
					RMSNorm: true,
				})
				unGrouped, _ = fn.Reshape(ln, 1, seqLen, totalD)
				wBcast, _ = fn.BroadcastInDim(wNode, shapes.Make(dtypes.Float32, 1, seqLen, totalD), []int{2})
			}
			scaled, _ := fn.Mul(unGrouped, wBcast)
			outNode, _ := fn.ConvertDType(scaled, dtypes.BFloat16)
			if err := fn.Return([]compute.Value{outNode}, nil); err != nil {
				t.Fatal(err)
			}

			exec, err := bld.Compile()
			if err != nil {
				t.Fatal(err)
			}
			defer exec.Finalize()
			ce := exec.(*Executable)
			fused := false
			for id, nd := range ce.mainFn.nodes {
				if ce.mainFn.live[id] && nd.opType == compute.OpTypeFusedLayerNorm {
					if p, ok := nd.data.(fusedLayerNormParams); ok && p.ResidualMode == passes.LayerNormResidualPreSiLUGateGroup {
						fused = true
					}
				}
			}
			if !fused {
				t.Fatalf("expected RMSNormGatedGroup fusion (dynamic=%v)", dynamic)
			}

			rtShape := shapes.Make(dtypes.BFloat16, 1, seqLen, totalD)
			xBuf, _ := b.BufferFromFlatData(0, xBF, rtShape)
			zBuf, _ := b.BufferFromFlatData(0, zBF, rtShape)
			defer xBuf.Finalize()
			defer zBuf.Finalize()
			outs, err := exec.Execute([]compute.Buffer{xBuf, zBuf}, []bool{false, false}, 0)
			if err != nil {
				t.Fatal(err)
			}
			defer outs[0].Finalize()
			gotBF := make([]bfloat16.BFloat16, seqLen*totalD)
			_ = outs[0].ToFlatData(gotBF)
			got := fromBF16Slice(gotBF)

			for s := range seqLen {
				for g := range numGroups {
					base := s*totalD + g*groupSize
					ys := make([]float64, groupSize)
					var sq float64
					for c := range groupSize {
						xv := float64(xBF[base+c].Float32())
						zv := float64(zBF[base+c].Float32())
						y := xv * (zv / (1.0 + math.Exp(-zv)))
						ys[c] = y
						sq += y * y
					}
					invRMS := 1.0 / math.Sqrt(sq/float64(groupSize)+eps)
					for c := range groupSize {
						want := ys[c] * invRMS * float64(wF32[g*groupSize+c])
						if math.Abs(float64(got[base+c])-want) > 0.03 {
							t.Fatalf("[s=%d,g=%d,c=%d]: got=%v want=%v", s, g, c, got[base+c], want)
						}
					}
				}
			}
		})
	}

	runCase("StaticDecode", false, 1)
	runCase("DynamicPrefill", true, 5)
}

func TestHalfMultiDense6Way(t *testing.T) {
	bRaw, err := New("")
	if err != nil {
		t.Fatal(err)
	}
	defer bRaw.Finalize()
	b := bRaw.(*Backend)

	dims := []int{64, 32, 16, 48, 24, 8}
	const K = 64
	for _, M := range []int{1, 5} {
		xF32 := make([]float32, M*K)
		for i := range xF32 {
			xF32[i] = float32(((i*3)%13)-6) * 0.1
		}
		xBF := toBF16Slice(xF32)

		bld := b.Builder("half_multidense_6way")
		fn := bld.Main()
		xNode, _ := fn.Parameter("x", shapes.Make(dtypes.BFloat16, M, K), nil)
		wSlices := make([][]bfloat16.BFloat16, len(dims))
		outVals := make([]compute.Value, len(dims))
		for m, d := range dims {
			wf := make([]float32, d*K)
			for i := range wf {
				wf[i] = float32(((i*(m+5))%17)-8) * 0.07
			}
			wSlices[m] = toBF16Slice(wf)
			wNode, _ := fn.Constant(wSlices[m], d, K)
			v, err := fn.(compute.FusedOps).FusedDense(xNode, wNode, nil, compute.DenseConfig{
				WeightLayout: compute.DenseLayoutOutputsInput,
			})
			if err != nil {
				t.Fatal(err)
			}
			outVals[m] = v
		}
		if err := fn.Return(outVals, nil); err != nil {
			t.Fatal(err)
		}
		exec, err := bld.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()
		ce := exec.(*Executable)
		if len(ce.mainFn.fusedMultiDense) != 1 {
			t.Fatalf("M=%d: expected 1 6-way FusedMultiDense, got %d", M, len(ce.mainFn.fusedMultiDense))
		}
		for _, spec := range ce.mainFn.fusedMultiDense {
			if len(spec.MemberDims) != 6 {
				t.Fatalf("M=%d: expected 6 merged members, got %d", M, len(spec.MemberDims))
			}
		}

		xBuf, _ := b.BufferFromFlatData(0, xBF, shapes.Make(dtypes.BFloat16, M, K))
		defer xBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
		if err != nil {
			t.Fatal(err)
		}
		for m, d := range dims {
			defer outs[m].Finalize()
			gotBF := make([]bfloat16.BFloat16, M*d)
			_ = outs[m].ToFlatData(gotBF)
			got := fromBF16Slice(gotBF)
			for r := range M {
				for col := range d {
					var want float64
					for k := range K {
						want += float64(xBF[r*K+k].Float32()) * float64(wSlices[m][col*K+k].Float32())
					}
					if math.Abs(float64(got[r*d+col])-want) > 0.04 {
						t.Fatalf("M=%d member=%d [%d,%d]: got=%v want=%v", M, m, r, col, got[r*d+col], want)
					}
				}
			}
		}
	}
}

func TestConv1DDepthwiseNativeBF16SiLUSandwich(t *testing.T) {
	bRaw, err := New("")
	if err != nil {
		t.Fatal(err)
	}
	defer bRaw.Finalize()
	b := bRaw.(*Backend)

	const B, inS, K, C = 1, 12, 4, 64
	outS := inS - K + 1
	xF32 := make([]float32, B*inS*C)
	kF32 := make([]float32, K*1*C)
	for i := range xF32 {
		xF32[i] = float32(((i*7)%17)-8) * 0.12
	}
	for i := range kF32 {
		kF32[i] = float32(((i*11)%13)-6) * 0.1
	}
	xBF, kBF := toBF16Slice(xF32), toBF16Slice(kF32)

	bld := b.Builder("conv1d_dw_bf16_silu")
	fn := bld.Main()
	xNode, _ := fn.Parameter("x", shapes.Make(dtypes.BFloat16, B, inS, C), nil)
	kNode, _ := fn.Constant(kBF, K, 1, C)
	x32, _ := fn.ConvertDType(xNode, dtypes.Float32)
	k32, _ := fn.ConvertDType(kNode, dtypes.Float32)
	conv, err := fn.ConvGeneral(x32, k32, compute.ConvolveAxesConfig{
		InputBatch:           0,
		InputSpatial:         []int{1},
		InputChannels:        2,
		KernelSpatial:        []int{0},
		KernelInputChannels:  1,
		KernelOutputChannels: 2,
		OutputBatch:          0,
		OutputSpatial:        []int{1},
		OutputChannels:       2,
	}, []int{1}, [][2]int{{0, 0}}, nil, nil, C, 1)
	if err != nil {
		t.Fatal(err)
	}
	convBF, _ := fn.ConvertDType(conv, dtypes.BFloat16)
	outNode, _ := fn.(compute.FusedOps).FusedActivation(convBF, compute.ActivationConfig{Type: compute.ActivationSilu})
	if err := fn.Return([]compute.Value{outNode}, nil); err != nil {
		t.Fatal(err)
	}

	exec, err := bld.Compile()
	if err != nil {
		t.Fatal(err)
	}
	defer exec.Finalize()
	ce := exec.(*Executable)
	fusedNative := false
	for id, nd := range ce.mainFn.nodes {
		if ce.mainFn.live[id] && nd.opType == compute.OpTypeConvGeneral {
			p := nd.data.(convGeneralParams)
			if nd.shape.DType == dtypes.BFloat16 && p.Activation == compute.ActivationSilu {
				fusedNative = true
			}
		}
	}
	if !fusedNative {
		t.Fatalf("expected 1D depthwise BF16->F32->Conv->SiLU->BF16 to fuse into native BF16 ConvGeneral(ActivationSilu)")
	}

	xBuf, _ := b.BufferFromFlatData(0, xBF, shapes.Make(dtypes.BFloat16, B, inS, C))
	defer xBuf.Finalize()
	outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer outs[0].Finalize()
	gotBF := make([]bfloat16.BFloat16, B*outS*C)
	_ = outs[0].ToFlatData(gotBF)
	got := fromBF16Slice(gotBF)

	for s := range outS {
		for c := range C {
			var acc float64
			for k := range K {
				acc += float64(xBF[(s+k)*C+c].Float32()) * float64(kBF[k*C+c].Float32())
			}
			want := acc / (1.0 + math.Exp(-acc))
			if math.Abs(float64(got[s*C+c])-want) > 0.03 {
				t.Fatalf("[%d,%d]: got=%v want=%v", s, c, got[s*C+c], want)
			}
		}
	}
}

func TestFusedConv1DStepVec8Concat3(t *testing.T) {
	bRaw, err := New("")
	if err != nil {
		t.Fatal(err)
	}
	defer bRaw.Finalize()
	b := bRaw.(*Backend)

	const B, K = 1, 4
	const c0, c1, c2 = 64, 32, 16
	const C = c0 + c1 + c2

	stF32 := make([]float32, B*(K-1)*C)
	vF32 := make([]float32, B*1*c0)
	kF32 := make([]float32, B*1*c1)
	qF32 := make([]float32, B*1*c2)
	wF32 := make([]float32, 1*K*C)
	for i := range stF32 {
		stF32[i] = float32(((i*3)%15)-7) * 0.1
	}
	for i := range vF32 {
		vF32[i] = float32(((i*5)%13)-6) * 0.12
	}
	for i := range kF32 {
		kF32[i] = float32(((i*7)%11)-5) * 0.12
	}
	for i := range qF32 {
		qF32[i] = float32(((i*9)%13)-6) * 0.12
	}
	for i := range wF32 {
		wF32[i] = float32(((i*11)%17)-8) * 0.08
	}
	stBF, vBF, kBF, qBF := toBF16Slice(stF32), toBF16Slice(vF32), toBF16Slice(kF32), toBF16Slice(qF32)

	bld := b.Builder("conv1d_step_vec8_concat3")
	fn := bld.Main()
	stNode, _ := fn.Parameter("state", shapes.Make(dtypes.BFloat16, B, K-1, C), nil)
	vNode, _ := fn.Parameter("v", shapes.Make(dtypes.BFloat16, B, 1, c0), nil)
	kNode, _ := fn.Parameter("k", shapes.Make(dtypes.BFloat16, B, 1, c1), nil)
	qNode, _ := fn.Parameter("q", shapes.Make(dtypes.BFloat16, B, 1, c2), nil)
	wNode, _ := fn.Constant(wF32, 1, K, C)

	xCat, _ := fn.Concatenate(2, vNode, kNode, qNode)
	padded, _ := fn.Concatenate(1, stNode, xCat)
	newSt, _ := fn.Slice(padded, []int{0, 1, 0}, []int{B, K, C}, []int{1, 1, 1})
	padded32, _ := fn.ConvertDType(padded, dtypes.Float32)
	prod, _ := fn.Mul(padded32, wNode)
	red, _ := fn.ReduceSum(prod, 1)
	redBF, _ := fn.ConvertDType(red, dtypes.BFloat16)
	res, _ := fn.Reshape(redBF, B, 1, C)
	outNode, _ := fn.(compute.FusedOps).FusedActivation(res, compute.ActivationConfig{Type: compute.ActivationSilu})
	if err := fn.Return([]compute.Value{outNode, newSt}, nil); err != nil {
		t.Fatal(err)
	}

	exec, err := bld.Compile()
	if err != nil {
		t.Fatal(err)
	}
	defer exec.Finalize()
	ce := exec.(*Executable)
	if len(ce.mainFn.fusedConv1DStep) != 1 {
		t.Fatalf("expected 1 fusedConv1DStep, got %d", len(ce.mainFn.fusedConv1DStep))
	}
	for _, spec := range ce.mainFn.fusedConv1DStep {
		if spec.XConcatCount != 3 {
			t.Fatalf("expected XConcatCount=3, got %d", spec.XConcatCount)
		}
	}

	stBuf, _ := b.BufferFromFlatData(0, stBF, shapes.Make(dtypes.BFloat16, B, K-1, C))
	vBuf, _ := b.BufferFromFlatData(0, vBF, shapes.Make(dtypes.BFloat16, B, 1, c0))
	kBuf, _ := b.BufferFromFlatData(0, kBF, shapes.Make(dtypes.BFloat16, B, 1, c1))
	qBuf, _ := b.BufferFromFlatData(0, qBF, shapes.Make(dtypes.BFloat16, B, 1, c2))
	defer vBuf.Finalize()
	defer kBuf.Finalize()
	defer qBuf.Finalize()

	// Donate stBuf to test safe in-place shift + vec8 BF16 execution!
	outs, err := exec.Execute([]compute.Buffer{stBuf, vBuf, kBuf, qBuf}, []bool{true, false, false, false}, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer outs[0].Finalize()
	defer outs[1].Finalize()

	gotOutBF := make([]bfloat16.BFloat16, B*1*C)
	gotStBF := make([]bfloat16.BFloat16, B*(K-1)*C)
	_ = outs[0].ToFlatData(gotOutBF)
	_ = outs[1].ToFlatData(gotStBF)
	gotOut := fromBF16Slice(gotOutBF)

	xAll := make([]bfloat16.BFloat16, 0, C)
	xAll = append(xAll, vBF...)
	xAll = append(xAll, kBF...)
	xAll = append(xAll, qBF...)

	for c := range C {
		var acc float64
		for tIdx := range K - 1 {
			acc += float64(stBF[tIdx*C+c].Float32()) * float64(wF32[tIdx*C+c])
		}
		acc += float64(xAll[c].Float32()) * float64(wF32[(K-1)*C+c])
		want := acc / (1.0 + math.Exp(-acc))
		if math.Abs(float64(gotOut[c])-want) > 0.02 {
			t.Fatalf("out[%d]: got=%v want=%v", c, gotOut[c], want)
		}
		for tIdx := range K - 2 {
			if gotStBF[tIdx*C+c] != stBF[(tIdx+1)*C+c] {
				t.Fatalf("newState[%d,%d]: got=%v want=%v", tIdx, c, gotStBF[tIdx*C+c], stBF[(tIdx+1)*C+c])
			}
		}
		if gotStBF[(K-2)*C+c] != xAll[c] {
			t.Fatalf("newState[%d,%d]: got=%v want=%v", K-2, c, gotStBF[(K-2)*C+c], xAll[c])
		}
	}
}
