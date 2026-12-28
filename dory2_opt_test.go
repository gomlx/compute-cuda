// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/passes"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
)

func toF16Slice(xs []float32) []float16.Float16 {
	out := make([]float16.Float16, len(xs))
	for i, v := range xs {
		out[i] = float16.FromFloat32(v)
	}
	return out
}

func fromF16Slice(xs []float16.Float16) []float32 {
	out := make([]float32, len(xs))
	for i, v := range xs {
		out[i] = v.Float32()
	}
	return out
}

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

func TestSmallMHalfGEMMAndMultiDense(t *testing.T) {
	bRaw, err := New("")
	if err != nil {
		t.Fatal(err)
	}
	defer bRaw.Finalize()
	b := bRaw.(*Backend)

	// 1. Test FusedDense M in {2, 3, 4, 5, 8} across BF16 & F16 with bias + colScale + residual + Relu2 + mulGate.
	for _, dt := range []dtypes.DType{dtypes.BFloat16, dtypes.Float16} {
		for _, tc := range []struct {
			name    string
			M, K, N int
		}{
			{"M2_SmallN_k8", 2, 512, 128},
			{"M3_MedN_k4", 3, 256, 384},
			{"M4_WideN_k2", 4, 256, 640},
			{"M5_UnalignedK_r1", 5, 68, 96},
			{"M8_MaxSmallM", 8, 128, 192},
		} {
			t.Run(dt.String()+"_"+tc.name, func(t *testing.T) {
				M, K, N := tc.M, tc.K, tc.N
				xF32 := make([]float32, M*K)
				wF32 := make([]float32, N*K)
				biasF32 := make([]float32, N)
				scaleF32 := make([]float32, N)
				resF32 := make([]float32, M*N)
				gateF32 := make([]float32, M*N)
				for i := range xF32 {
					xF32[i] = float32(((i*7)%13)-6) * 0.08
				}
				for i := range wF32 {
					wF32[i] = float32(((i*11)%15)-7) * 0.04
				}
				for i := range biasF32 {
					biasF32[i] = float32(((i*5)%9)-4) * 0.05
					scaleF32[i] = 0.5 + float32((i%7))*0.15
				}
				for i := range resF32 {
					resF32[i] = float32(((i*3)%11)-5) * 0.05
					gateF32[i] = float32(((i*13)%9)-4) * 0.1
				}

				bld := b.Builder("small_m_dense_" + dt.String() + "_" + tc.name)
				fn := bld.Main()
				xNode, _ := fn.Parameter("x", shapes.Make(dt, 1, M, K), nil)
				resNode, _ := fn.Parameter("res", shapes.Make(dt, 1, M, N), nil)
				gateNode, _ := fn.Parameter("gate", shapes.Make(dt, 1, M, N), nil)
				var wNode, bNode, sNode compute.Value
				if dt == dtypes.BFloat16 {
					wNode, _ = fn.Constant(toBF16Slice(wF32), N, K)
					bNode, _ = fn.Constant(toBF16Slice(biasF32), N)
					sNode, _ = fn.Constant(toBF16Slice(scaleF32), 1, 1, N)
				} else {
					wNode, _ = fn.Constant(toF16Slice(wF32), N, K)
					bNode, _ = fn.Constant(toF16Slice(biasF32), N)
					sNode, _ = fn.Constant(toF16Slice(scaleF32), 1, 1, N)
				}
				dOut, err := fn.(compute.FusedOps).FusedDense(xNode, wNode, bNode, compute.DenseConfig{
					WeightLayout: compute.DenseLayoutOutputsInput,
				})
				if err != nil {
					t.Fatal(err)
				}
				sBcast, _ := fn.BroadcastInDim(sNode, shapes.Make(dt, 1, M, N), []int{0, 1, 2})
				scaled, _ := fn.Mul(dOut, sBcast)
				withRes, _ := fn.Add(scaled, resNode)
				actOut, _ := fn.(compute.FusedOps).FusedActivation(withRes, compute.ActivationConfig{Type: compute.ActivationRelu2})
				finalOut, _ := fn.Mul(actOut, gateNode)
				if err := fn.Return([]compute.Value{finalOut}, nil); err != nil {
					t.Fatal(err)
				}

				exec, err := bld.Compile()
				if err != nil {
					t.Fatal(err)
				}
				defer exec.Finalize()

				var xBuf, resBuf, gateBuf compute.Buffer
				if dt == dtypes.BFloat16 {
					xBuf, _ = b.BufferFromFlatData(0, toBF16Slice(xF32), shapes.Make(dt, 1, M, K))
					resBuf, _ = b.BufferFromFlatData(0, toBF16Slice(resF32), shapes.Make(dt, 1, M, N))
					gateBuf, _ = b.BufferFromFlatData(0, toBF16Slice(gateF32), shapes.Make(dt, 1, M, N))
				} else {
					xBuf, _ = b.BufferFromFlatData(0, toF16Slice(xF32), shapes.Make(dt, 1, M, K))
					resBuf, _ = b.BufferFromFlatData(0, toF16Slice(resF32), shapes.Make(dt, 1, M, N))
					gateBuf, _ = b.BufferFromFlatData(0, toF16Slice(gateF32), shapes.Make(dt, 1, M, N))
				}
				defer xBuf.Finalize()
				defer resBuf.Finalize()
				defer gateBuf.Finalize()

				outs, err := exec.Execute([]compute.Buffer{xBuf, resBuf, gateBuf}, nil, 0)
				if err != nil {
					t.Fatal(err)
				}
				defer outs[0].Finalize()

				var got []float32
				if dt == dtypes.BFloat16 {
					raw := make([]bfloat16.BFloat16, M*N)
					_ = outs[0].ToFlatData(raw)
					got = fromBF16Slice(raw)
				} else {
					raw := make([]float16.Float16, M*N)
					_ = outs[0].ToFlatData(raw)
					got = fromF16Slice(raw)
				}

				maxErr := 0.0
				for m := range M {
					for n := range N {
						var acc float64
						for k := range K {
							acc += float64(xF32[m*K+k]) * float64(wF32[n*K+k])
						}
						v := (acc+float64(biasF32[n]))*float64(scaleF32[n]) + float64(resF32[m*N+n])
						if v < 0 {
							v = 0
						}
						want := v * v * float64(gateF32[m*N+n])
						diff := math.Abs(float64(got[m*N+n]) - want)
						if diff > maxErr {
							maxErr = diff
						}
					}
				}
				tol := 0.08
				if dt == dtypes.Float16 {
					tol = 0.03
				}
				if maxErr > tol {
					t.Fatalf("%s %s maxErr=%v > %v", dt, tc.name, maxErr, tol)
				}
			})
		}
	}

	// 2. Test 6-way zero-copy Half FusedMultiDense for M = 2 and M = 4 (BF16 & F16).
	for _, dt := range []dtypes.DType{dtypes.BFloat16, dtypes.Float16} {
		for _, M := range []int{2, 4} {
			t.Run(fmt.Sprintf("Multi6_%s_M%d", dt, M), func(t *testing.T) {
				const K = 128
				dims := [6]int{192, 64, 32, 96, 16, 48}
				xF32 := make([]float32, M*K)
				for i := range xF32 {
					xF32[i] = float32(((i*5)%13)-6) * 0.07
				}
				ws := make([][]float32, 6)
				bs := make([][]float32, 6)
				for s := range 6 {
					ws[s] = make([]float32, dims[s]*K)
					bs[s] = make([]float32, dims[s])
					for i := range ws[s] {
						ws[s][i] = float32((((i+s*17)*7)%15)-7) * 0.05
					}
					for i := range bs[s] {
						bs[s][i] = float32((((i+s*3)*5)%9)-4) * 0.04
					}
				}

				bld := b.Builder(fmt.Sprintf("multi6_%s_m%d", dt, M))
				fn := bld.Main()
				xNode, _ := fn.Parameter("x", shapes.Make(dt, 1, M, K), nil)
				outNodes := make([]compute.Value, 6)
				for s := range 6 {
					var wNode, bNode compute.Value
					if dt == dtypes.BFloat16 {
						wNode, _ = fn.Constant(toBF16Slice(ws[s]), dims[s], K)
						bNode, _ = fn.Constant(toBF16Slice(bs[s]), dims[s])
					} else {
						wNode, _ = fn.Constant(toF16Slice(ws[s]), dims[s], K)
						bNode, _ = fn.Constant(toF16Slice(bs[s]), dims[s])
					}
					var err error
					outNodes[s], err = fn.(compute.FusedOps).FusedDense(xNode, wNode, bNode, compute.DenseConfig{
						WeightLayout: compute.DenseLayoutOutputsInput,
					})
					if err != nil {
						t.Fatal(err)
					}
				}
				if err := fn.Return(outNodes, nil); err != nil {
					t.Fatal(err)
				}
				exec, err := bld.Compile()
				if err != nil {
					t.Fatal(err)
				}
				defer exec.Finalize()
				ce := exec.(*Executable)
				if len(ce.mainFn.fusedMultiDense) != 1 {
					t.Fatalf("expected 1 fusedMultiDense, got %d", len(ce.mainFn.fusedMultiDense))
				}

				var xBuf compute.Buffer
				if dt == dtypes.BFloat16 {
					xBuf, _ = b.BufferFromFlatData(0, toBF16Slice(xF32), shapes.Make(dt, 1, M, K))
				} else {
					xBuf, _ = b.BufferFromFlatData(0, toF16Slice(xF32), shapes.Make(dt, 1, M, K))
				}
				defer xBuf.Finalize()

				outs, err := exec.Execute([]compute.Buffer{xBuf}, nil, 0)
				if err != nil {
					t.Fatal(err)
				}
				for s := range 6 {
					defer outs[s].Finalize()
					var got []float32
					if dt == dtypes.BFloat16 {
						raw := make([]bfloat16.BFloat16, M*dims[s])
						_ = outs[s].ToFlatData(raw)
						got = fromBF16Slice(raw)
					} else {
						raw := make([]float16.Float16, M*dims[s])
						_ = outs[s].ToFlatData(raw)
						got = fromF16Slice(raw)
					}
					for m := range M {
						for n := range dims[s] {
							var acc float64
							for k := range K {
								acc += float64(xF32[m*K+k]) * float64(ws[s][n*K+k])
							}
							want := acc + float64(bs[s][n])
							if math.Abs(float64(got[m*dims[s]+n])-want) > 0.05 {
								t.Fatalf("s=%d m=%d n=%d got=%v want=%v", s, m, n, got[m*dims[s]+n], want)
							}
						}
					}
				}
			})
		}
	}
}

func TestGQASplitKVFA2SmallSeqLen(t *testing.T) {
	bRaw, err := New("")
	if err != nil {
		t.Fatal(err)
	}
	defer bRaw.Finalize()
	b := bRaw.(*Backend)
	if !b.devCtx.Info().SupportsNativeBF16() {
		t.Skip("requires sm_80+")
	}

	const B, numH, numKVH, kvLen, D = 1, 24, 8, 256, 128
	scale := 1.0 / math.Sqrt(float64(D))

	for _, seqLen := range []int{2, 4} {
		t.Run(fmt.Sprintf("S%d", seqLen), func(t *testing.T) {
			qF32 := make([]float32, B*seqLen*numH*D)
			kF32 := make([]float32, B*kvLen*numKVH*D)
			vF32 := make([]float32, B*kvLen*numKVH*D)
			for i := range qF32 {
				qF32[i] = float32(((i*7)%13)-6) * 0.1
			}
			for i := range kF32 {
				kF32[i] = float32(((i*11)%15)-7) * 0.1
				vF32[i] = float32(((i*5)%11)-5) * 0.1
			}
			// Mask valid keys [0, 200+q) for each query q (causal suffix decode/verify mask).
			mask := make([]bool, B*1*seqLen*kvLen)
			for q := range seqLen {
				validLen := 200 + q + 1
				for k := range validLen {
					mask[q*kvLen+k] = true
				}
			}

			bld := b.Builder(fmt.Sprintf("gqa_splitkv_s%d", seqLen))
			fn := bld.Main()
			qNode, _ := fn.Parameter("q", shapes.Make(dtypes.BFloat16, B, seqLen, numH, D), nil)
			kNode, _ := fn.Parameter("k", shapes.Make(dtypes.BFloat16, B, kvLen, numKVH, D), nil)
			vNode, _ := fn.Parameter("v", shapes.Make(dtypes.BFloat16, B, kvLen, numKVH, D), nil)
			mNode, _ := fn.Parameter("mask", shapes.Make(dtypes.Bool, seqLen, kvLen), nil)
			out, _, err := fn.(compute.FusedOps).FusedScaledDotProductAttention(
				qNode, kNode, vNode, compute.AttentionAxesLayoutBSHD,
				&compute.ScaledDotProductAttentionConfig{
					Scale: scale,
					Mask:  mNode,
				},
			)
			if err != nil {
				t.Fatal(err)
			}
			if err := fn.Return([]compute.Value{out}, nil); err != nil {
				t.Fatal(err)
			}
			exec, err := bld.Compile()
			if err != nil {
				t.Fatal(err)
			}
			defer exec.Finalize()

			qBuf, _ := b.BufferFromFlatData(0, toBF16Slice(qF32), shapes.Make(dtypes.BFloat16, B, seqLen, numH, D))
			kBuf, _ := b.BufferFromFlatData(0, toBF16Slice(kF32), shapes.Make(dtypes.BFloat16, B, kvLen, numKVH, D))
			vBuf, _ := b.BufferFromFlatData(0, toBF16Slice(vF32), shapes.Make(dtypes.BFloat16, B, kvLen, numKVH, D))
			mBuf, _ := b.BufferFromFlatData(0, mask, shapes.Make(dtypes.Bool, seqLen, kvLen))
			defer qBuf.Finalize()
			defer kBuf.Finalize()
			defer vBuf.Finalize()
			defer mBuf.Finalize()

			// Run twice to exercise CUDA Graph capture + replay.
			for run := range 2 {
				outs, err := exec.Execute([]compute.Buffer{qBuf, kBuf, vBuf, mBuf}, nil, 0)
				if err != nil {
					t.Fatalf("run %d: %v", run, err)
				}
				gotBF := make([]bfloat16.BFloat16, B*seqLen*numH*D)
				_ = outs[0].ToFlatData(gotBF)
				outs[0].Finalize()
				got := fromBF16Slice(gotBF)

				group := numH / numKVH
				maxErr := 0.0
				for q := range seqLen {
					validLen := 200 + q + 1
					for h := range numH {
						kvh := h / group
						scores := make([]float64, validLen)
						maxS := math.Inf(-1)
						for k := range validLen {
							var dot float64
							for d := range D {
								dot += float64(qF32[(q*numH+h)*D+d]) * float64(kF32[(k*numKVH+kvh)*D+d])
							}
							s := dot * scale
							scores[k] = s
							if s > maxS {
								maxS = s
							}
						}
						sumE := 0.0
						for k := range validLen {
							scores[k] = math.Exp(scores[k] - maxS)
							sumE += scores[k]
						}
						for d := range D {
							var acc float64
							for k := range validLen {
								acc += (scores[k] / sumE) * float64(vF32[(k*numKVH+kvh)*D+d])
							}
							diff := math.Abs(float64(got[(q*numH+h)*D+d]) - acc)
							if diff > maxErr {
								maxErr = diff
							}
						}
					}
				}
				if maxErr > 0.02 {
					t.Fatalf("S=%d run=%d maxErr=%v > 0.02", seqLen, run, maxErr)
				}
			}
		})
	}
}

func TestFuseLinearAttnHistoryWithCompactAndGates(t *testing.T) {
	bRaw, err := New("")
	if err != nil {
		t.Fatal(err)
	}
	defer bRaw.Finalize()
	b := bRaw.(*Backend)

	const (
		B  = 1
		H  = 4
		m  = 3
		Hk = 2
		Hv = 6
		Dk = 64
		Dv = 32
	)
	S := H * m

	qRealF32 := make([]float32, B*H*1*Hk*Dk)
	kF32 := make([]float32, B*S*Hk*Dk)
	vF32 := make([]float32, B*S*Hv*Dv)
	aRawF32 := make([]float32, B*H*Hv)
	bRawF32 := make([]float32, B*S*Hv)
	dtBiasF32 := make([]float32, Hv)
	negExpAF32 := make([]float32, Hv)
	histInit := make([]float32, H*B*Hv*Dk*Dv)

	for i := range qRealF32 {
		qRealF32[i] = float32(((i*7)%13)-6) * 0.1
	}
	for i := range kF32 {
		kF32[i] = float32(((i*11)%15)-7) * 0.1
	}
	for i := range vF32 {
		vF32[i] = float32(((i*5)%11)-5) * 0.1
	}
	for i := range aRawF32 {
		aRawF32[i] = float32(((i*3)%13)-6) * 0.2
	}
	for i := range bRawF32 {
		bRawF32[i] = float32(((i*9)%15)-7) * 0.25
	}
	for h := range Hv {
		dtBiasF32[h] = 0.5 + float32(h)*0.1
		negExpAF32[h] = -float32(math.Exp(float64(-0.5 - float64(h)*0.1)))
	}
	for i := range histInit {
		histInit[i] = float32(((i*13)%17)-8) * 0.03
	}

	qRealBF := toBF16Slice(qRealF32)
	kBF := toBF16Slice(kF32)
	vBF := toBF16Slice(vF32)
	aRawBF := toBF16Slice(aRawF32)
	bRawBF := toBF16Slice(bRawF32)

	bld := b.Builder("linear_attn_hist_gdp")
	fn := bld.Main()
	qIn, _ := fn.Parameter("q_real", shapes.Make(dtypes.BFloat16, B, H, 1, Hk, Dk), nil)
	kIn, _ := fn.Parameter("k_virt", shapes.Make(dtypes.BFloat16, B, S, Hk, Dk), nil)
	vIn, _ := fn.Parameter("v_virt", shapes.Make(dtypes.BFloat16, B, S, Hv, Dv), nil)
	aIn, _ := fn.Parameter("a_raw", shapes.Make(dtypes.BFloat16, B, H, Hv), nil)
	bIn, _ := fn.Parameter("b_raw", shapes.Make(dtypes.BFloat16, B, H, m*Hv), nil)
	histIn, _ := fn.Parameter("hist_state", shapes.Make(dtypes.Float32, H, B, Hv, Dk, Dv), nil)
	commitIn, _ := fn.Parameter("commit_idx", shapes.Make(dtypes.Int32), nil)

	// Build GDP zero-padded Q, softplus logDecay, and sigmoid beta.
	qZeroScalar, _ := fn.Constant([]bfloat16.BFloat16{bfloat16.FromFloat32(0)})
	qZeros, _ := fn.BroadcastInDim(qZeroScalar, shapes.Make(dtypes.BFloat16, B, H, m-1, Hk, Dk), nil)
	qCat, _ := fn.Concatenate(2, qZeros, qIn)
	qVirt, _ := fn.Reshape(qCat, B, S, Hk, Dk)

	aF32Node, _ := fn.ConvertDType(aIn, dtypes.Float32)
	biasConst, _ := fn.Constant(dtBiasF32, 1, 1, Hv)
	biasBcast, _ := fn.BroadcastInDim(biasConst, shapes.Make(dtypes.Float32, B, H, Hv), []int{0, 1, 2})
	aPlusB, _ := fn.Add(aF32Node, biasBcast)
	spNode, _ := fn.(compute.FusedOps).FusedActivation(aPlusB, compute.ActivationConfig{Type: compute.ActivationSoftplus})
	scaleConst, _ := fn.Constant(negExpAF32, 1, 1, Hv)
	scaleBcast, _ := fn.BroadcastInDim(scaleConst, shapes.Make(dtypes.Float32, B, H, Hv), []int{0, 1, 2})
	gReal, _ := fn.Mul(scaleBcast, spNode)
	gExp, _ := fn.Reshape(gReal, B, H, 1, Hv)
	gZeroScalar, _ := fn.Constant([]float32{0})
	gZeros, _ := fn.BroadcastInDim(gZeroScalar, shapes.Make(dtypes.Float32, B, H, m-1, Hv), nil)
	gCat, _ := fn.Concatenate(2, gExp, gZeros)
	gVirt, _ := fn.Reshape(gCat, B, S, Hv)

	bF32Node, _ := fn.ConvertDType(bIn, dtypes.Float32)
	bSig, _ := fn.Logistic(bF32Node)
	bVirt, _ := fn.Reshape(bSig, B, S, Hv)

	// Gather starting state from hist_state[commit_idx].
	commit1D, _ := fn.Reshape(commitIn, 1)
	curState, err := fn.Gather(histIn, commit1D, 0, []int{0, 1, 2, 3}, []int{0}, []int{0}, []int{1, B, Hv, Dk, Dv}, false)
	if err != nil {
		t.Fatal(err)
	}

	outs := make([]compute.Value, H)
	states := make([]compute.Value, H)
	for tok := range H {
		s0, s1 := tok*m, (tok+1)*m
		qTok, _ := fn.Slice(qVirt, []int{0, s0, 0, 0}, []int{B, s1, Hk, Dk}, []int{1, 1, 1, 1})
		kTok, _ := fn.Slice(kIn, []int{0, s0, 0, 0}, []int{B, s1, Hk, Dk}, []int{1, 1, 1, 1})
		vTok, _ := fn.Slice(vIn, []int{0, s0, 0, 0}, []int{B, s1, Hv, Dv}, []int{1, 1, 1, 1})
		gTok, _ := fn.Slice(gVirt, []int{0, s0, 0}, []int{B, s1, Hv}, []int{1, 1, 1})
		bTok, _ := fn.Slice(bVirt, []int{0, s0, 0}, []int{B, s1, Hv}, []int{1, 1, 1})
		tokOut, nextSt, err := fn.(compute.FusedOps).FusedLinearAttention(
			qTok, kTok, vTok, compute.AttentionAxesLayoutBSHD,
			&compute.FusedLinearAttentionConfig{
				LogDecay:         gTok,
				Beta:             bTok,
				InitialState:     curState,
				UseQKL2Norm:      true,
				ReturnFinalState: true,
			},
		)
		if err != nil {
			t.Fatal(err)
		}
		curState = nextSt
		states[tok], _ = fn.Reshape(nextSt, 1, B, Hv, Dk, Dv)
		outs[tok], _ = fn.Slice(tokOut, []int{0, m - 1, 0, 0}, []int{B, m, Hv, Dv}, []int{1, 1, 1, 1})
	}
	coreOut, _ := fn.Concatenate(1, outs...)
	newHist, _ := fn.Concatenate(0, states...)
	if err := fn.Return([]compute.Value{coreOut, newHist}, nil); err != nil {
		t.Fatal(err)
	}

	exec, err := bld.Compile()
	if err != nil {
		t.Fatal(err)
	}
	defer exec.Finalize()
	ce := exec.(*Executable)
	if len(ce.mainFn.fusedLinearAttnHist) != 1 {
		t.Fatalf("expected 1 fusedLinearAttnHist, got %d", len(ce.mainFn.fusedLinearAttnHist))
	}
	for _, spec := range ce.mainFn.fusedLinearAttnHist {
		if !spec.HasCommitIdx || !spec.CompactQ || !spec.CompactG || !spec.BetaApplySigmoid || !spec.GModeSoftplus || !spec.KeepLastSubStep {
			t.Fatalf("unexpected spec flags: %+v", spec)
		}
	}

	qBuf, _ := b.BufferFromFlatData(0, qRealBF, shapes.Make(dtypes.BFloat16, B, H, 1, Hk, Dk))
	kBuf, _ := b.BufferFromFlatData(0, kBF, shapes.Make(dtypes.BFloat16, B, S, Hk, Dk))
	vBuf, _ := b.BufferFromFlatData(0, vBF, shapes.Make(dtypes.BFloat16, B, S, Hv, Dv))
	aBuf, _ := b.BufferFromFlatData(0, aRawBF, shapes.Make(dtypes.BFloat16, B, H, Hv))
	bBuf, _ := b.BufferFromFlatData(0, bRawBF, shapes.Make(dtypes.BFloat16, B, H, m*Hv))
	defer qBuf.Finalize()
	defer kBuf.Finalize()
	defer vBuf.Finalize()
	defer aBuf.Finalize()
	defer bBuf.Finalize()

	// Run twice (commitIdx=2 donated in-place, then commitIdx=0 exercising CUDA Graph replay!).
	for _, commitSlot := range []int32{2, 0} {
		histCopy := make([]float32, len(histInit))
		copy(histCopy, histInit)
		histBuf, _ := b.BufferFromFlatData(0, histCopy, shapes.Make(dtypes.Float32, H, B, Hv, Dk, Dv))
		cBuf, _ := b.BufferFromFlatData(0, []int32{commitSlot}, shapes.Make(dtypes.Int32))

		res, err := exec.Execute(
			[]compute.Buffer{qBuf, kBuf, vBuf, aBuf, bBuf, histBuf, cBuf},
			[]bool{false, false, false, false, false, true, false},
			0,
		)
		cBuf.Finalize()
		if err != nil {
			t.Fatalf("commitSlot=%d: %v", commitSlot, err)
		}
		gotOutBF := make([]bfloat16.BFloat16, B*H*Hv*Dv)
		gotHist := make([]float32, len(histInit))
		_ = res[0].ToFlatData(gotOutBF)
		_ = res[1].ToFlatData(gotHist)
		res[0].Finalize()
		res[1].Finalize()
		gotOut := fromBF16Slice(gotOutBF)

		// Float64 reference matching BF16 inputs.
		qScale := 1.0 / math.Sqrt(float64(Dk))
		slotSize := B * Hv * Dk * Dv
		state := make([]float64, slotSize)
		for i := range slotSize {
			state[i] = float64(histInit[int(commitSlot)*slotSize+i])
		}
		group := Hv / Hk
		for tok := range H {
			for sub := range m {
				tStep := tok*m + sub
				for hv := range Hv {
					hk := hv / group
					var kVec [Dk]float64
					kSq := 0.0
					for d := range Dk {
						v := float64(kBF[(tStep*Hk+hk)*Dk+d].Float32())
						kVec[d] = v
						kSq += v * v
					}
					invK := 1.0 / math.Sqrt(kSq+1e-6)
					for d := range Dk {
						kVec[d] *= invK
					}
					gVal := 1.0
					if sub == 0 {
						x := float64(aRawBF[tok*Hv+hv].Float32()) + float64(dtBiasF32[hv])
						var sp float64
						if x > 0 {
							sp = x + math.Log1p(math.Exp(-x))
						} else {
							sp = math.Log1p(math.Exp(x))
						}
						gVal = math.Exp(float64(negExpAF32[hv]) * sp)
					}
					bv := float64(bRawBF[tStep*Hv+hv].Float32())
					beta := 1.0 / (1.0 + math.Exp(-bv))

					sOff := hv * Dk * Dv
					for dv := range Dv {
						var kv float64
						for dk := range Dk {
							kv += state[sOff+dk*Dv+dv] * kVec[dk]
						}
						vVal := float64(vBF[(tStep*Hv+hv)*Dv+dv].Float32())
						delta := (vVal - gVal*kv) * beta
						for dk := range Dk {
							state[sOff+dk*Dv+dv] = gVal*state[sOff+dk*Dv+dv] + kVec[dk]*delta
						}
					}

					if sub == m-1 {
						var qVec [Dk]float64
						qSq := 0.0
						for d := range Dk {
							v := float64(qRealBF[(tok*Hk+hk)*Dk+d].Float32())
							qVec[d] = v
							qSq += v * v
						}
						invQ := qScale / math.Sqrt(qSq+1e-6)
						for d := range Dk {
							qVec[d] *= invQ
						}
						for dv := range Dv {
							var o float64
							for dk := range Dk {
								o += state[sOff+dk*Dv+dv] * qVec[dk]
							}
							got := float64(gotOut[(tok*Hv+hv)*Dv+dv])
							if math.Abs(got-o) > 0.03 {
								t.Fatalf("commit=%d out[tok=%d hv=%d dv=%d]: got=%v want=%v", commitSlot, tok, hv, dv, got, o)
							}
						}
					}
				}
			}
			for i := range slotSize {
				got := float64(gotHist[tok*slotSize+i])
				if math.Abs(got-state[i]) > 1e-3 {
					t.Fatalf("commit=%d hist[tok=%d idx=%d]: got=%v want=%v", commitSlot, tok, i, got, state[i])
				}
			}
		}
	}
}

func TestFusedConv1DStepMultiHistoryAndSplit(t *testing.T) {
	bRaw, err := New("")
	if err != nil {
		t.Fatal(err)
	}
	defer bRaw.Finalize()
	b := bRaw.(*Backend)

	const B, S, K = 1, 4, 4
	const padLen = K - 1
	const histLen = padLen + S - 1 // 6
	const c0, c1, c2 = 64, 32, 16
	const C = c0 + c1 + c2

	histF32 := make([]float32, B*histLen*C)
	vF32 := make([]float32, B*S*c0)
	kF32 := make([]float32, B*S*c1)
	qF32 := make([]float32, B*S*c2)
	wF32 := make([]float32, K*1*C)
	for i := range histF32 {
		histF32[i] = float32(((i*3)%15)-7) * 0.1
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
	histBF := toBF16Slice(histF32)
	vBF, kBF, qBF := toBF16Slice(vF32), toBF16Slice(kF32), toBF16Slice(qF32)
	wBF := toBF16Slice(wF32)

	bld := b.Builder("conv1d_multi_hist_split")
	fn := bld.Main()
	histIn, _ := fn.Parameter("hist", shapes.Make(dtypes.BFloat16, B, histLen, C), nil)
	vIn, _ := fn.Parameter("v", shapes.Make(dtypes.BFloat16, B, S, c0), nil)
	kIn, _ := fn.Parameter("k", shapes.Make(dtypes.BFloat16, B, S, c1), nil)
	qIn, _ := fn.Parameter("q", shapes.Make(dtypes.BFloat16, B, S, c2), nil)
	commitIn, _ := fn.Parameter("commit_idx", shapes.Make(dtypes.Int32), nil)
	wNode, _ := fn.Constant(wBF, K, 1, C)

	// Build activeConvState = GatherAxis(hist, Iota(3) + commit_idx, 1).
	iota3, _ := fn.Iota(shapes.Make(dtypes.Int32, padLen), 0)
	cBcast, _ := fn.BroadcastInDim(commitIn, shapes.Make(dtypes.Int32, padLen), nil)
	idx1D, _ := fn.Add(iota3, cBcast)
	idx2D, _ := fn.Reshape(idx1D, padLen, 1)
	activeSt, err := fn.Gather(histIn, idx2D, 1, []int{0, 2}, []int{1}, []int{1}, []int{B, 1, C}, false)
	if err != nil {
		t.Fatal(err)
	}

	xCat, _ := fn.Concatenate(2, vIn, kIn, qIn)
	padded, _ := fn.Concatenate(1, activeSt, xCat)
	newHist, _ := fn.Slice(padded, []int{0, 1, 0}, []int{B, histLen + 1, C}, []int{1, 1, 1})
	convOut, err := fn.ConvGeneral(
		padded, wNode,
		compute.ConvolveAxesConfig{
			InputBatch: 0, InputSpatial: []int{1}, InputChannels: 2,
			KernelSpatial: []int{0}, KernelInputChannels: 1, KernelOutputChannels: 2,
			OutputBatch: 0, OutputSpatial: []int{1}, OutputChannels: 2,
		},
		[]int{1}, nil, nil, nil, C, 1,
	)
	if err != nil {
		t.Fatal(err)
	}
	actOut, _ := fn.(compute.FusedOps).FusedActivation(convOut, compute.ActivationConfig{Type: compute.ActivationSilu})
	vOut, _ := fn.Slice(actOut, []int{0, 0, 0}, []int{B, S, c0}, []int{1, 1, 1})
	kOut, _ := fn.Slice(actOut, []int{0, 0, c0}, []int{B, S, c0 + c1}, []int{1, 1, 1})
	qOut, _ := fn.Slice(actOut, []int{0, 0, c0 + c1}, []int{B, S, C}, []int{1, 1, 1})
	if err := fn.Return([]compute.Value{vOut, kOut, qOut, newHist}, nil); err != nil {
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
		if spec.S != S || !spec.HasCommitIdx || spec.XConcatCount != 3 || spec.OutSplitCount != 3 {
			t.Fatalf("unexpected spec: %+v", spec)
		}
	}

	vBuf, _ := b.BufferFromFlatData(0, vBF, shapes.Make(dtypes.BFloat16, B, S, c0))
	kBuf, _ := b.BufferFromFlatData(0, kBF, shapes.Make(dtypes.BFloat16, B, S, c1))
	qBuf, _ := b.BufferFromFlatData(0, qBF, shapes.Make(dtypes.BFloat16, B, S, c2))
	defer vBuf.Finalize()
	defer kBuf.Finalize()
	defer qBuf.Finalize()

	for _, commitSlot := range []int32{2, 0} {
		hCopy := make([]bfloat16.BFloat16, len(histBF))
		copy(hCopy, histBF)
		hBuf, _ := b.BufferFromFlatData(0, hCopy, shapes.Make(dtypes.BFloat16, B, histLen, C))
		cBuf, _ := b.BufferFromFlatData(0, []int32{commitSlot}, shapes.Make(dtypes.Int32))

		outs, err := exec.Execute(
			[]compute.Buffer{hBuf, vBuf, kBuf, qBuf, cBuf},
			[]bool{true, false, false, false, false},
			0,
		)
		cBuf.Finalize()
		if err != nil {
			t.Fatalf("commitSlot=%d: %v", commitSlot, err)
		}
		gotV := make([]bfloat16.BFloat16, B*S*c0)
		gotK := make([]bfloat16.BFloat16, B*S*c1)
		gotQ := make([]bfloat16.BFloat16, B*S*c2)
		gotH := make([]bfloat16.BFloat16, B*histLen*C)
		_ = outs[0].ToFlatData(gotV)
		_ = outs[1].ToFlatData(gotK)
		_ = outs[2].ToFlatData(gotQ)
		_ = outs[3].ToFlatData(gotH)
		for _, o := range outs {
			o.Finalize()
		}

		// Reference padded [padLen+S, C].
		padRef := make([]bfloat16.BFloat16, (padLen+S)*C)
		for tIdx := range padLen {
			copy(padRef[tIdx*C:(tIdx+1)*C], histBF[(int(commitSlot)+tIdx)*C:(int(commitSlot)+tIdx+1)*C])
		}
		for sIdx := range S {
			row := padRef[(padLen+sIdx)*C : (padLen+sIdx+1)*C]
			copy(row[0:c0], vBF[sIdx*c0:(sIdx+1)*c0])
			copy(row[c0:c0+c1], kBF[sIdx*c1:(sIdx+1)*c1])
			copy(row[c0+c1:C], qBF[sIdx*c2:(sIdx+1)*c2])
		}
		for tIdx := range histLen {
			for c := range C {
				if gotH[tIdx*C+c] != padRef[(1+tIdx)*C+c] {
					t.Fatalf("commit=%d newHist[%d,%d]: got=%v want=%v", commitSlot, tIdx, c, gotH[tIdx*C+c], padRef[(1+tIdx)*C+c])
				}
			}
		}
		for sIdx := range S {
			for c := range C {
				var acc float64
				for kIdx := range K {
					acc += float64(padRef[(sIdx+kIdx)*C+c].Float32()) * float64(wBF[kIdx*C+c].Float32())
				}
				want := acc / (1.0 + math.Exp(-acc))
				var got float32
				if c < c0 {
					got = gotV[sIdx*c0+c].Float32()
				} else if c < c0+c1 {
					got = gotK[sIdx*c1+(c-c0)].Float32()
				} else {
					got = gotQ[sIdx*c2+(c-c0-c1)].Float32()
				}
				if math.Abs(float64(got)-want) > 0.025 {
					t.Fatalf("commit=%d out[s=%d c=%d]: got=%v want=%v", commitSlot, sIdx, c, got, want)
				}
			}
		}
	}
}

func TestFusedLinearAttentionCompactAndGather(t *testing.T) {
	bRaw, err := New("")
	if err != nil {
		t.Fatal(err)
	}
	defer bRaw.Finalize()
	b := bRaw.(*Backend)

	const (
		B     = 1
		Toks  = 2
		m     = 3
		H     = 4
		Hk    = 2
		Hv    = 6
		Dk    = 64
		Dv    = 32
	)
	S := Toks * m

	qRealF32 := make([]float32, B*Toks*1*Hk*Dk)
	kF32 := make([]float32, B*S*Hk*Dk)
	vF32 := make([]float32, B*S*Hv*Dv)
	aRawF32 := make([]float32, B*Toks*Hv)
	bRawF32 := make([]float32, B*S*Hv)
	dtBiasF32 := make([]float32, Hv)
	negExpAF32 := make([]float32, Hv)
	histInit := make([]float32, H*B*Hv*Dk*Dv)
	for i := range qRealF32 {
		qRealF32[i] = float32(((i*5)%13)-6) * 0.1
	}
	for i := range kF32 {
		kF32[i] = float32(((i*7)%15)-7) * 0.1
	}
	for i := range vF32 {
		vF32[i] = float32(((i*3)%11)-5) * 0.1
	}
	for i := range aRawF32 {
		aRawF32[i] = float32(((i*11)%13)-6) * 0.2
	}
	for i := range bRawF32 {
		bRawF32[i] = float32(((i*9)%15)-7) * 0.25
	}
	for h := range Hv {
		dtBiasF32[h] = 0.4 + float32(h)*0.12
		negExpAF32[h] = -float32(math.Exp(float64(-0.4 - float64(h)*0.12)))
	}
	for i := range histInit {
		histInit[i] = float32(((i*17)%15)-7) * 0.03
	}
	qRealBF, kBF, vBF := toBF16Slice(qRealF32), toBF16Slice(kF32), toBF16Slice(vF32)
	aRawBF, bRawBF := toBF16Slice(aRawF32), toBF16Slice(bRawF32)

	bld := b.Builder("linear_attn_compact_gather")
	fn := bld.Main()
	qIn, _ := fn.Parameter("q_real", shapes.Make(dtypes.BFloat16, B, Toks, 1, Hk, Dk), nil)
	kIn, _ := fn.Parameter("k_virt", shapes.Make(dtypes.BFloat16, B, S, Hk, Dk), nil)
	vIn, _ := fn.Parameter("v_virt", shapes.Make(dtypes.BFloat16, B, S, Hv, Dv), nil)
	aIn, _ := fn.Parameter("a_raw", shapes.Make(dtypes.BFloat16, B, Toks, Hv), nil)
	bIn, _ := fn.Parameter("b_raw", shapes.Make(dtypes.BFloat16, B, Toks, m*Hv), nil)
	histIn, _ := fn.Parameter("hist_state", shapes.Make(dtypes.Float32, H, B, Hv, Dk, Dv), nil)
	commitIn, _ := fn.Parameter("commit_idx", shapes.Make(dtypes.Int32), nil)

	qZeroScalar, _ := fn.Constant([]bfloat16.BFloat16{bfloat16.FromFloat32(0)})
	qZeros, _ := fn.BroadcastInDim(qZeroScalar, shapes.Make(dtypes.BFloat16, B, Toks, m-1, Hk, Dk), nil)
	qCat, _ := fn.Concatenate(2, qZeros, qIn)
	qVirt, _ := fn.Reshape(qCat, B, S, Hk, Dk)

	aF32Node, _ := fn.ConvertDType(aIn, dtypes.Float32)
	biasConst, _ := fn.Constant(dtBiasF32, 1, 1, Hv)
	biasBcast, _ := fn.BroadcastInDim(biasConst, shapes.Make(dtypes.Float32, B, Toks, Hv), []int{0, 1, 2})
	aPlusB, _ := fn.Add(aF32Node, biasBcast)
	spNode, _ := fn.(compute.FusedOps).FusedActivation(aPlusB, compute.ActivationConfig{Type: compute.ActivationSoftplus})
	scaleConst, _ := fn.Constant(negExpAF32, 1, 1, Hv)
	scaleBcast, _ := fn.BroadcastInDim(scaleConst, shapes.Make(dtypes.Float32, B, Toks, Hv), []int{0, 1, 2})
	gReal, _ := fn.Mul(scaleBcast, spNode)
	gExp, _ := fn.Reshape(gReal, B, Toks, 1, Hv)
	gZeroScalar, _ := fn.Constant([]float32{0})
	gZeros, _ := fn.BroadcastInDim(gZeroScalar, shapes.Make(dtypes.Float32, B, Toks, m-1, Hv), nil)
	gCat, _ := fn.Concatenate(2, gExp, gZeros)
	gVirt, _ := fn.Reshape(gCat, B, S, Hv)

	bF32Node, _ := fn.ConvertDType(bIn, dtypes.Float32)
	bSig, _ := fn.Logistic(bF32Node)
	bVirt, _ := fn.Reshape(bSig, B, S, Hv)

	commit1D, _ := fn.Reshape(commitIn, 1)
	initSt, err := fn.Gather(histIn, commit1D, 0, []int{0, 1, 2, 3}, []int{0}, []int{0}, []int{1, B, Hv, Dk, Dv}, false)
	if err != nil {
		t.Fatal(err)
	}
	outNode, stNode, err := fn.(compute.FusedOps).FusedLinearAttention(
		qVirt, kIn, vIn, compute.AttentionAxesLayoutBSHD,
		&compute.FusedLinearAttentionConfig{
			LogDecay:         gVirt,
			Beta:             bVirt,
			InitialState:     initSt,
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

	qBuf, _ := b.BufferFromFlatData(0, qRealBF, shapes.Make(dtypes.BFloat16, B, Toks, 1, Hk, Dk))
	kBuf, _ := b.BufferFromFlatData(0, kBF, shapes.Make(dtypes.BFloat16, B, S, Hk, Dk))
	vBuf, _ := b.BufferFromFlatData(0, vBF, shapes.Make(dtypes.BFloat16, B, S, Hv, Dv))
	aBuf, _ := b.BufferFromFlatData(0, aRawBF, shapes.Make(dtypes.BFloat16, B, Toks, Hv))
	bBuf, _ := b.BufferFromFlatData(0, bRawBF, shapes.Make(dtypes.BFloat16, B, Toks, m*Hv))
	histBuf, _ := b.BufferFromFlatData(0, histInit, shapes.Make(dtypes.Float32, H, B, Hv, Dk, Dv))
	cBuf, _ := b.BufferFromFlatData(0, []int32{3}, shapes.Make(dtypes.Int32))
	defer qBuf.Finalize()
	defer kBuf.Finalize()
	defer vBuf.Finalize()
	defer aBuf.Finalize()
	defer bBuf.Finalize()
	defer histBuf.Finalize()
	defer cBuf.Finalize()

	res, err := exec.Execute([]compute.Buffer{qBuf, kBuf, vBuf, aBuf, bBuf, histBuf, cBuf}, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	gotOutBF := make([]bfloat16.BFloat16, B*S*Hv*Dv)
	gotSt := make([]float32, B*Hv*Dk*Dv)
	_ = res[0].ToFlatData(gotOutBF)
	_ = res[1].ToFlatData(gotSt)
	res[0].Finalize()
	res[1].Finalize()
	gotOut := fromBF16Slice(gotOutBF)

	// Reference check (commitSlot=3, S=6).
	qScale := 1.0 / math.Sqrt(float64(Dk))
	slotSize := B * Hv * Dk * Dv
	state := make([]float64, slotSize)
	for i := range slotSize {
		state[i] = float64(histInit[3*slotSize+i])
	}
	group := Hv / Hk
	for tok := range Toks {
		for sub := range m {
			tStep := tok*m + sub
			for hv := range Hv {
				hk := hv / group
				var kVec [Dk]float64
				kSq := 0.0
				for d := range Dk {
					v := float64(kBF[(tStep*Hk+hk)*Dk+d].Float32())
					kVec[d] = v
					kSq += v * v
				}
				invK := 1.0 / math.Sqrt(kSq+1e-6)
				for d := range Dk {
					kVec[d] *= invK
				}
				gVal := 1.0
				if sub == 0 {
					x := float64(aRawBF[tok*Hv+hv].Float32()) + float64(dtBiasF32[hv])
					var sp float64
					if x > 0 {
						sp = x + math.Log1p(math.Exp(-x))
					} else {
						sp = math.Log1p(math.Exp(x))
					}
					gVal = math.Exp(float64(negExpAF32[hv]) * sp)
				}
				beta := 1.0 / (1.0 + math.Exp(-float64(bRawBF[tStep*Hv+hv].Float32())))
				sOff := hv * Dk * Dv
				for dv := range Dv {
					var kv float64
					for dk := range Dk {
						kv += state[sOff+dk*Dv+dv] * kVec[dk]
					}
					vVal := float64(vBF[(tStep*Hv+hv)*Dv+dv].Float32())
					delta := (vVal - gVal*kv) * beta
					for dk := range Dk {
						state[sOff+dk*Dv+dv] = gVal*state[sOff+dk*Dv+dv] + kVec[dk]*delta
					}
				}
				if sub < m-1 {
					for dv := range Dv {
						if gotOut[(tStep*Hv+hv)*Dv+dv] != 0 {
							t.Fatalf("non-final sub-step out[%d,%d,%d] = %v, want 0", tStep, hv, dv, gotOut[(tStep*Hv+hv)*Dv+dv])
						}
					}
				} else {
					var qVec [Dk]float64
					qSq := 0.0
					for d := range Dk {
						v := float64(qRealBF[(tok*Hk+hk)*Dk+d].Float32())
						qVec[d] = v
						qSq += v * v
					}
					invQ := qScale / math.Sqrt(qSq+1e-6)
					for d := range Dk {
						qVec[d] *= invQ
					}
					for dv := range Dv {
						var o float64
						for dk := range Dk {
							o += state[sOff+dk*Dv+dv] * qVec[dk]
						}
						got := float64(gotOut[(tStep*Hv+hv)*Dv+dv])
						if math.Abs(got-o) > 0.03 {
							t.Fatalf("out[t=%d hv=%d dv=%d]: got=%v want=%v", tStep, hv, dv, got, o)
						}
					}
				}
			}
		}
	}
	for i := range slotSize {
		if math.Abs(float64(gotSt[i])-state[i]) > 1e-3 {
			t.Fatalf("finalState[%d]: got=%v want=%v", i, gotSt[i], state[i])
		}
	}
}

// TestDory2NVFP4ConstHoistAndEpilogue verifies:
//  1. Pure-constant QuantFP4 projections (e.g. Dory2.0 NVFP4 AdaLN beta_head/gate_head) are
//     constant-hoisted at Compile() time via IsPureConstExprOp(OpTypeFusedQuantizedDense).
//  2. QuantFP4 M=1 (quant_fp4_m1*) and M=4 (FP4-FP8 TC) paths execute fused colScale + residual
//     epilogues accurately, including when the residual buffer is donated in-place (out == res).
func TestDory2NVFP4ConstHoistAndEpilogue(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	fp4LUT := [16]float64{0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}
	const (
		K      = 128
		N      = 64
		condD  = 64
		blkSz  = 16
		nBlks  = K / blkSz
		cBlks  = condD / blkSz
	)

	makeFP4Weights := func(rows, cols, seed int) ([]uint8, []bfloat16.BFloat16, []float64) {
		packed := make([]uint8, rows*(cols/2))
		scales := make([]bfloat16.BFloat16, rows*(cols/blkSz))
		deq := make([]float64, rows*cols)
		for r := range rows {
			for bIdx := range cols / blkSz {
				s := bfloat16.FromFloat32(float32(0.25 + float64((r*7+bIdx*3+seed)%5)*0.125))
				scales[r*(cols/blkSz)+bIdx] = s
				sf := float64(s.Float32())
				for j := range blkSz {
					c := bIdx*blkSz + j
					q := uint8((r*13 + c*5 + seed) & 0x0F)
					byteIdx := r*(cols/2) + c/2
					if c%2 == 0 {
						packed[byteIdx] |= q
					} else {
						packed[byteIdx] |= q << 4
					}
					deq[r*cols+c] = fp4LUT[q] * sf
				}
			}
		}
		return packed, scales, deq
	}

	// AdaLN gate_head weights (NVFP4 [N, condD]) + bias [N] + constant cond [1, condD].
	wGateP, sGateBF, wGateDeq := makeFP4Weights(N, condD, 1)
	bGateBF := make([]bfloat16.BFloat16, N)
	condBF := make([]bfloat16.BFloat16, condD)
	for i := range N {
		bGateBF[i] = bfloat16.FromFloat32(float32(0.1*float64(i%7) - 0.3))
	}
	for i := range condD {
		condBF[i] = bfloat16.FromFloat32(float32(0.15*float64((i%5)-2) + 0.05))
	}
	// Compute expected hoisted gate = 1 + (cond @ wGate^T + bGate).
	gateRef := make([]float64, N)
	for n := range N {
		sum := float64(bGateBF[n].Float32())
		for c := range condD {
			sum += float64(condBF[c].Float32()) * wGateDeq[n*condD+c]
		}
		gateRef[n] = float64(bfloat16.FromFloat32(float32(sum + 1.0)).Float32())
	}

	// Runtime NVFP4 projection weights [N, K] + bias [N].
	wProjP, sProjBF, wProjDeq := makeFP4Weights(N, K, 11)
	bProjBF := make([]bfloat16.BFloat16, N)
	for i := range N {
		bProjBF[i] = bfloat16.FromFloat32(float32(0.05 * float64((i%9)-4)))
	}

	for _, M := range []int{1, 4} {
		t.Run(fmt.Sprintf("M=%d", M), func(t *testing.T) {
			bld := b.Builder(fmt.Sprintf("nvfp4_hoist_epilogue_m%d", M))
			fn := bld.Main()

			xParam, err := fn.Parameter("x", shapes.Make(dtypes.BFloat16, M, K), nil)
			if err != nil {
				t.Fatal(err)
			}
			resParam, err := fn.Parameter("res", shapes.Make(dtypes.BFloat16, M, N), nil)
			if err != nil {
				t.Fatal(err)
			}

			// Constant AdaLN gate_head (NVFP4) -> AddScalar(1.0) -> should be constant-hoisted.
			condC, _ := fn.Constant(condBF, 1, condD)
			wGateC, _ := fn.Constant(wGateP, N, condD/2)
			sGateC, _ := fn.Constant(sGateBF, N, cBlks)
			bGateC, _ := fn.Constant(bGateBF, N)
			oneC, _ := fn.Constant([]bfloat16.BFloat16{bfloat16.FromFloat32(1.0)})
			oneB, _ := fn.BroadcastInDim(oneC, shapes.Make(dtypes.BFloat16, 1, N), nil)
			gateRaw, err := fn.FusedQuantizedDense(condC, wGateC, bGateC, compute.FusedQuantizedDenseConfig{
				WeightLayout: compute.DenseLayoutOutputsInput,
				WeightQuantization: &compute.Quantization{
					Scheme:      compute.QuantFP4,
					Scale:       sGateC,
					BlockAxis:   1,
					BlockSize:   blkSz,
					PackedDType: dtypes.Uint4,
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			gate1, err := fn.Add(gateRaw, oneB) // [1, N]
			if err != nil {
				t.Fatal(err)
			}
			gateB, err := fn.BroadcastInDim(gate1, shapes.Make(dtypes.BFloat16, M, N), []int{0, 1})
			if err != nil {
				t.Fatal(err)
			}

			// Runtime NVFP4 projection + bias -> * gate -> + res.
			wProjC, _ := fn.Constant(wProjP, N, K/2)
			sProjC, _ := fn.Constant(sProjBF, N, nBlks)
			bProjC, _ := fn.Constant(bProjBF, N)
			proj, err := fn.FusedQuantizedDense(xParam, wProjC, bProjC, compute.FusedQuantizedDenseConfig{
				WeightLayout: compute.DenseLayoutOutputsInput,
				WeightQuantization: &compute.Quantization{
					Scheme:      compute.QuantFP4,
					Scale:       sProjC,
					BlockAxis:   1,
					BlockSize:   blkSz,
					PackedDType: dtypes.Uint4,
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			scaled, err := fn.Mul(proj, gateB)
			if err != nil {
				t.Fatal(err)
			}
			out, err := fn.Add(scaled, resParam)
			if err != nil {
				t.Fatal(err)
			}
			if err := fn.Return([]compute.Value{out}, nil); err != nil {
				t.Fatal(err)
			}

			rawExec, err := bld.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer rawExec.Finalize()

			ce := rawExec.(*Executable)
			// Verify constant AdaLN gate_head was hoisted (only 1 live FusedQuantizedDense remains).
			liveQD := 0
			for id, n := range ce.mainFn.nodes {
				if ce.mainFn.live[id] && !ce.mainFn.constHoisted[id] && n.opType == compute.OpTypeFusedQuantizedDense {
					liveQD++
				}
			}
			if liveQD != 1 {
				t.Fatalf("expected 1 live runtime FusedQuantizedDense after AdaLN const-hoisting, got %d", liveQD)
			}

			xBF := make([]bfloat16.BFloat16, M*K)
			resBF := make([]bfloat16.BFloat16, M*N)
			for i := range xBF {
				xBF[i] = bfloat16.FromFloat32(float32(((i*7+3)%11)-5) * 0.1)
			}
			for i := range resBF {
				resBF[i] = bfloat16.FromFloat32(float32(((i*5+1)%9)-4) * 0.25)
			}

			// Execute twice: once non-donated, once donating res (out == res aliasing).
			for _, donateRes := range []bool{false, true} {
				xBuf, err := b.BufferFromFlatData(0, xBF, shapes.Make(dtypes.BFloat16, M, K))
				if err != nil {
					t.Fatal(err)
				}
				resBuf, err := b.BufferFromFlatData(0, resBF, shapes.Make(dtypes.BFloat16, M, N))
				if err != nil {
					t.Fatal(err)
				}
				outs, err := rawExec.Execute([]compute.Buffer{xBuf, resBuf}, []bool{false, donateRes}, 0)
				if err != nil {
					t.Fatalf("Execute(donateRes=%v): %+v", donateRes, err)
				}
				gotBF := make([]bfloat16.BFloat16, M*N)
				if err := outs[0].ToFlatData(gotBF); err != nil {
					t.Fatal(err)
				}
				_ = outs[0].Finalize()
				_ = xBuf.Finalize()
				if !donateRes {
					_ = resBuf.Finalize()
				}

				for m := range M {
					for n := range N {
						acc := float64(bProjBF[n].Float32())
						absAcc := math.Abs(acc)
						for k := range K {
							term := float64(xBF[m*K+k].Float32()) * wProjDeq[n*K+k]
							acc += term
							absAcc += math.Abs(term)
						}
						want := acc*gateRef[n] + float64(resBF[m*N+n].Float32())
						got := float64(gotBF[m*N+n].Float32())
						// FP8 E4M3 activation quantization on M>=2 has ~6.25% (1/16) step size.
						tol := 0.06*math.Abs(want) + 0.04*absAcc*math.Abs(gateRef[n]) + 0.08
						if math.IsNaN(got) || math.Abs(got-want) > tol {
							t.Fatalf("donateRes=%v [m=%d,n=%d]: got=%v want=%v (tol=%v)", donateRes, m, n, got, want, tol)
						}
					}
				}
			}
		})
	}
}

// TestReduceSumExpSubFastPath verifies the zero-spill vectorized fused_reduce_sum_exp_sub_{f32,bf16,f16}
// fast path for full-tensor LogSumExp / softmax denominator reductions (e.g. LoopDrafter confidence).
func TestReduceSumExpSubFastPath(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	const n = 4099 // > 512 and non-multiple-of-8 to exercise both vec and tail loops.
	for _, dt := range []dtypes.DType{dtypes.Float32, dtypes.BFloat16, dtypes.Float16} {
		t.Run(dt.String(), func(t *testing.T) {
			bld := b.Builder("reduce_sum_exp_sub_" + dt.String())
			fn := bld.Main()
			xP, err := fn.Parameter("x", shapes.Make(dt, n), nil)
			if err != nil {
				t.Fatal(err)
			}
			pred, err := fn.ArgMinMax(xP, 0, dtypes.Int32, false)
			if err != nil {
				t.Fatal(err)
			}
			pred2D, err := fn.Reshape(pred, 1)
			if err != nil {
				t.Fatal(err)
			}
			maxElem, err := fn.Gather(xP, pred2D, 0, nil, []int{0}, []int{0}, []int{1}, true)
			if err != nil {
				t.Fatal(err)
			}
			maxSc, err := fn.Reshape(maxElem)
			if err != nil {
				t.Fatal(err)
			}
			if dt != dtypes.Float32 {
				maxSc, err = fn.ConvertDType(maxSc, dtypes.Float32)
				if err != nil {
					t.Fatal(err)
				}
			}
			xF32 := xP
			if dt != dtypes.Float32 {
				xF32, err = fn.ConvertDType(xP, dtypes.Float32)
				if err != nil {
					t.Fatal(err)
				}
			}
			maxB, err := fn.BroadcastInDim(maxSc, shapes.Make(dtypes.Float32, n), nil)
			if err != nil {
				t.Fatal(err)
			}
			diff, err := fn.Sub(xF32, maxB)
			if err != nil {
				t.Fatal(err)
			}
			expV, err := fn.Exp(diff)
			if err != nil {
				t.Fatal(err)
			}
			sumExp, err := fn.ReduceSum(expV, 0)
			if err != nil {
				t.Fatal(err)
			}
			if err := fn.Return([]compute.Value{pred, sumExp}, nil); err != nil {
				t.Fatal(err)
			}
			rawExec, err := bld.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer rawExec.Finalize()

			ce := rawExec.(*Executable)
			matched := false
			for _, rspec := range ce.mainFn.fusedElemVMReduce {
				if _, _, _, ok := matchReduceSumExpSub(rspec); ok {
					matched = true
					break
				}
			}
			if !matched {
				t.Fatalf("expected matchReduceSumExpSub fast path to match for %s", dt)
			}

			vals := make([]float32, n)
			var maxV float32 = -1e30
			for i := range n {
				v := float32(((i*37+11)%201)-100) * 0.05
				if i == 1234 {
					v = 8.5
				}
				switch dt {
				case dtypes.BFloat16:
					v = bfloat16.FromFloat32(v).Float32()
				case dtypes.Float16:
					v = float16.FromFloat32(v).Float32()
				}
				vals[i] = v
				if v > maxV {
					maxV = v
				}
			}
			var wantSum float64
			for _, v := range vals {
				wantSum += math.Exp(float64(v - maxV))
			}

			var xBuf compute.Buffer
			switch dt {
			case dtypes.Float32:
				xBuf, err = b.BufferFromFlatData(0, vals, shapes.Make(dt, n))
			case dtypes.BFloat16:
				bf := make([]bfloat16.BFloat16, n)
				for i, v := range vals {
					bf[i] = bfloat16.FromFloat32(v)
				}
				xBuf, err = b.BufferFromFlatData(0, bf, shapes.Make(dt, n))
			case dtypes.Float16:
				f16 := make([]float16.Float16, n)
				for i, v := range vals {
					f16[i] = float16.FromFloat32(v)
				}
				xBuf, err = b.BufferFromFlatData(0, f16, shapes.Make(dt, n))
			}
			if err != nil {
				t.Fatal(err)
			}
			defer xBuf.Finalize()

			outs, err := rawExec.Execute([]compute.Buffer{xBuf}, nil, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			gotPred := make([]int32, 1)
			gotSum := make([]float32, 1)
			_ = outs[0].ToFlatData(gotPred)
			_ = outs[1].ToFlatData(gotSum)
			_ = outs[0].Finalize()
			_ = outs[1].Finalize()

			if gotPred[0] != 1234 {
				t.Fatalf("pred: got=%d want=1234", gotPred[0])
			}
			if rel := math.Abs(float64(gotSum[0])-wantSum) / wantSum; rel > 1e-4 {
				t.Fatalf("sumExp: got=%v want=%v (rel=%v)", gotSum[0], wantSum, rel)
			}
		})
	}
}

// TestBucketedVerifyConv1DAndLinearAttnHist verifies that FuseConv1DStep and FuseLinearAttnHistory
// absorb trailing zero-offset DynamicUpdateSlice nodes emitted by bucketed speculative verify
// (S < historySlots), clamp commitIdx against full historySlots (including commitIdx >= S), and
// preserve untouched tail history slots in both donated and non-donated execution modes.
func TestBucketedVerifyConv1DAndLinearAttnHist(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	t.Run("Conv1DStep_S4_Hist8", func(t *testing.T) {
		const (
			B, S, K, histSlots = 1, 4, 4, 8
			padLen             = K - 1
			histLen            = padLen + histSlots - 1 // 10
			newLen             = padLen + S - 1         // 6
			c0, c1, c2         = 32, 32, 16
			C                  = c0 + c1 + c2
		)
		histBF := make([]bfloat16.BFloat16, B*histLen*C)
		vBF := make([]bfloat16.BFloat16, B*S*c0)
		kBF := make([]bfloat16.BFloat16, B*S*c1)
		qBF := make([]bfloat16.BFloat16, B*S*c2)
		wBF := make([]bfloat16.BFloat16, K*C)
		for i := range histBF {
			histBF[i] = bfloat16.FromFloat32(float32(((i*13+5)%41)-20) * 0.08)
		}
		for i := range vBF {
			vBF[i] = bfloat16.FromFloat32(float32(((i*7+1)%29)-14) * 0.1)
		}
		for i := range kBF {
			kBF[i] = bfloat16.FromFloat32(float32(((i*11+3)%31)-15) * 0.1)
		}
		for i := range qBF {
			qBF[i] = bfloat16.FromFloat32(float32(((i*17+9)%23)-11) * 0.1)
		}
		for i := range wBF {
			wBF[i] = bfloat16.FromFloat32(float32(((i*19+2)%19)-9) * 0.15)
		}

		bld := b.Builder("bucketed_conv1d_s4_h8")
		fn := bld.Main()
		histIn, _ := fn.Parameter("hist", shapes.Make(dtypes.BFloat16, B, histLen, C), nil)
		vIn, _ := fn.Parameter("v", shapes.Make(dtypes.BFloat16, B, S, c0), nil)
		kIn, _ := fn.Parameter("k", shapes.Make(dtypes.BFloat16, B, S, c1), nil)
		qIn, _ := fn.Parameter("q", shapes.Make(dtypes.BFloat16, B, S, c2), nil)
		commitIn, _ := fn.Parameter("commit", shapes.Make(dtypes.Int32), nil)
		wNode, _ := fn.Constant(wBF, K, 1, C)

		iotaN, _ := fn.Iota(shapes.Make(dtypes.Int32, padLen), 0)
		commitB, _ := fn.BroadcastInDim(commitIn, shapes.Make(dtypes.Int32, padLen), nil)
		idx1D, _ := fn.Add(iotaN, commitB)
		idx2D, _ := fn.Reshape(idx1D, padLen, 1)
		activeSt, err := fn.Gather(histIn, idx2D, 1, []int{0, 2}, []int{1}, []int{1}, []int{B, 1, C}, false)
		if err != nil {
			t.Fatal(err)
		}
		xCat, _ := fn.Concatenate(2, vIn, kIn, qIn)
		padded, _ := fn.Concatenate(1, activeSt, xCat)
		convUpd, _ := fn.Slice(padded, []int{0, 1, 0}, []int{B, padLen + S, C}, []int{1, 1, 1})
		zero, _ := fn.Constant([]int32{0})
		newHist, err := fn.DynamicUpdateSlice(histIn, convUpd, []compute.Value{zero, zero, zero})
		if err != nil {
			t.Fatal(err)
		}
		convOut, err := fn.ConvGeneral(
			padded, wNode,
			compute.ConvolveAxesConfig{
				InputBatch: 0, InputSpatial: []int{1}, InputChannels: 2,
				KernelSpatial: []int{0}, KernelInputChannels: 1, KernelOutputChannels: 2,
				OutputBatch: 0, OutputSpatial: []int{1}, OutputChannels: 2,
			},
			[]int{1}, nil, nil, nil, C, 1,
		)
		if err != nil {
			t.Fatal(err)
		}
		actOut, _ := fn.(compute.FusedOps).FusedActivation(convOut, compute.ActivationConfig{Type: compute.ActivationSilu})
		vOut, _ := fn.Slice(actOut, []int{0, 0, 0}, []int{B, S, c0}, []int{1, 1, 1})
		kOut, _ := fn.Slice(actOut, []int{0, 0, c0}, []int{B, S, c0 + c1}, []int{1, 1, 1})
		qOut, _ := fn.Slice(actOut, []int{0, 0, c0 + c1}, []int{B, S, C}, []int{1, 1, 1})
		if err := fn.Return([]compute.Value{vOut, kOut, qOut, newHist}, nil); err != nil {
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
		for _, n := range ce.mainFn.nodes {
			if n.opType == compute.OpTypeDynamicUpdateSlice {
				if _, skip := ce.mainFn.conv1DStepSkipped[n.id]; !skip {
					if _, lead := ce.mainFn.fusedConv1DStep[n.id]; !lead {
						t.Fatalf("unexpected live DynamicUpdateSlice node %d", n.id)
					}
				}
			}
		}

		vBuf, _ := b.BufferFromFlatData(0, vBF, shapes.Make(dtypes.BFloat16, B, S, c0))
		kBuf, _ := b.BufferFromFlatData(0, kBF, shapes.Make(dtypes.BFloat16, B, S, c1))
		qBuf, _ := b.BufferFromFlatData(0, qBF, shapes.Make(dtypes.BFloat16, B, S, c2))
		defer vBuf.Finalize()
		defer kBuf.Finalize()
		defer qBuf.Finalize()

		for _, donate := range []bool{true, false} {
			for _, commitSlot := range []int32{7, 3, 0} {
				hCopy := make([]bfloat16.BFloat16, len(histBF))
				copy(hCopy, histBF)
				hBuf, _ := b.BufferFromFlatData(0, hCopy, shapes.Make(dtypes.BFloat16, B, histLen, C))
				cBuf, _ := b.BufferFromFlatData(0, []int32{commitSlot}, shapes.Make(dtypes.Int32))
				outs, err := exec.Execute(
					[]compute.Buffer{hBuf, vBuf, kBuf, qBuf, cBuf},
					[]bool{donate, false, false, false, false},
					0,
				)
				cBuf.Finalize()
				if !donate {
					hBuf.Finalize()
				}
				if err != nil {
					t.Fatalf("donate=%v commitSlot=%d: %v", donate, commitSlot, err)
				}
				gotV := make([]bfloat16.BFloat16, B*S*c0)
				gotK := make([]bfloat16.BFloat16, B*S*c1)
				gotQ := make([]bfloat16.BFloat16, B*S*c2)
				gotH := make([]bfloat16.BFloat16, B*histLen*C)
				_ = outs[0].ToFlatData(gotV)
				_ = outs[1].ToFlatData(gotK)
				_ = outs[2].ToFlatData(gotQ)
				_ = outs[3].ToFlatData(gotH)
				for _, o := range outs {
					o.Finalize()
				}

				padRef := make([]bfloat16.BFloat16, (padLen+S)*C)
				for tIdx := range padLen {
					copy(padRef[tIdx*C:(tIdx+1)*C], histBF[(int(commitSlot)+tIdx)*C:(int(commitSlot)+tIdx+1)*C])
				}
				for sIdx := range S {
					row := padRef[(padLen+sIdx)*C : (padLen+sIdx+1)*C]
					copy(row[0:c0], vBF[sIdx*c0:(sIdx+1)*c0])
					copy(row[c0:c0+c1], kBF[sIdx*c1:(sIdx+1)*c1])
					copy(row[c0+c1:C], qBF[sIdx*c2:(sIdx+1)*c2])
				}
				for tIdx := range histLen {
					for c := range C {
						var want bfloat16.BFloat16
						if tIdx < newLen {
							want = padRef[(1+tIdx)*C+c]
						} else {
							want = histBF[tIdx*C+c]
						}
						if gotH[tIdx*C+c] != want {
							t.Fatalf("donate=%v commit=%d newHist[%d,%d]: got=%v want=%v", donate, commitSlot, tIdx, c, gotH[tIdx*C+c], want)
						}
					}
				}
				for sIdx := range S {
					for c := range C {
						var acc float64
						for kIdx := range K {
							acc += float64(padRef[(sIdx+kIdx)*C+c].Float32()) * float64(wBF[kIdx*C+c].Float32())
						}
						want := acc / (1.0 + math.Exp(-acc))
						var got float32
						if c < c0 {
							got = gotV[sIdx*c0+c].Float32()
						} else if c < c0+c1 {
							got = gotK[sIdx*c1+(c-c0)].Float32()
						} else {
							got = gotQ[sIdx*c2+(c-c0-c1)].Float32()
						}
						if math.Abs(float64(got)-want) > 0.025 {
							t.Fatalf("donate=%v commit=%d out[s=%d c=%d]: got=%v want=%v", donate, commitSlot, sIdx, c, got, want)
						}
					}
				}
			}
		}
	})

	t.Run("LinearAttnHist_H4_Hist8", func(t *testing.T) {
		const (
			B, H, histSlots, m = 1, 4, 8, 3
			S                  = H * m
			Hk, Hv, Dk, Dv     = 2, 4, 32, 16
		)
		qBF := make([]bfloat16.BFloat16, B*S*Hk*Dk)
		kBF := make([]bfloat16.BFloat16, B*S*Hk*Dk)
		vBF := make([]bfloat16.BFloat16, B*S*Hv*Dv)
		gF32 := make([]float32, B*S*Hv)
		betaF32 := make([]float32, B*S*Hv)
		histInit := make([]float32, histSlots*B*Hv*Dk*Dv)
		for i := range qBF {
			qBF[i] = bfloat16.FromFloat32(float32(((i*13+7)%29)-14) * 0.08)
			kBF[i] = bfloat16.FromFloat32(float32(((i*17+3)%31)-15) * 0.08)
		}
		for i := range vBF {
			vBF[i] = bfloat16.FromFloat32(float32(((i*11+5)%23)-11) * 0.08)
		}
		for i := range gF32 {
			gF32[i] = -0.05 - float32(i%5)*0.02
			betaF32[i] = 0.2 + float32(i%4)*0.15
		}
		for i := range histInit {
			histInit[i] = float32(((i*7+1)%37)-18) * 0.04
		}

		bld := b.Builder("bucketed_linattn_h4_hist8")
		fn := bld.Main()
		fops := fn.(compute.FusedOps)
		qIn, _ := fn.Parameter("q", shapes.Make(dtypes.BFloat16, B, S, Hk, Dk), nil)
		kIn, _ := fn.Parameter("k", shapes.Make(dtypes.BFloat16, B, S, Hk, Dk), nil)
		vIn, _ := fn.Parameter("v", shapes.Make(dtypes.BFloat16, B, S, Hv, Dv), nil)
		gIn, _ := fn.Parameter("g", shapes.Make(dtypes.Float32, B, S, Hv), nil)
		bIn, _ := fn.Parameter("beta", shapes.Make(dtypes.Float32, B, S, Hv), nil)
		histIn, _ := fn.Parameter("hist", shapes.Make(dtypes.Float32, histSlots, B, Hv, Dk, Dv), nil)
		commitIn, _ := fn.Parameter("commit", shapes.Make(dtypes.Int32), nil)

		cIdx1, _ := fn.Reshape(commitIn, 1)
		curSt, err := fn.Gather(histIn, cIdx1, 0, []int{0, 1, 2, 3}, []int{0}, []int{0}, []int{1, B, Hv, Dk, Dv}, false)
		if err != nil {
			t.Fatal(err)
		}

		tokOuts := make([]compute.Value, H)
		recReshapes := make([]compute.Value, H)
		for tok := range H {
			qs, _ := fn.Slice(qIn, []int{0, tok * m, 0, 0}, []int{B, (tok + 1) * m, Hk, Dk}, []int{1, 1, 1, 1})
			ks, _ := fn.Slice(kIn, []int{0, tok * m, 0, 0}, []int{B, (tok + 1) * m, Hk, Dk}, []int{1, 1, 1, 1})
			vs, _ := fn.Slice(vIn, []int{0, tok * m, 0, 0}, []int{B, (tok + 1) * m, Hv, Dv}, []int{1, 1, 1, 1})
			gs, _ := fn.Slice(gIn, []int{0, tok * m, 0}, []int{B, (tok + 1) * m, Hv}, []int{1, 1, 1})
			bs, _ := fn.Slice(bIn, []int{0, tok * m, 0}, []int{B, (tok + 1) * m, Hv}, []int{1, 1, 1})
			oTok, stTok, err := fops.FusedLinearAttention(qs, ks, vs, compute.AttentionAxesLayoutBSHD, &compute.FusedLinearAttentionConfig{
				LogDecay:         gs,
				Beta:             bs,
				InitialState:     curSt,
				UseQKL2Norm:      true,
				ReturnFinalState: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			curSt = stTok
			lastO, _ := fn.Slice(oTok, []int{0, m - 1, 0, 0}, []int{B, m, Hv, Dv}, []int{1, 1, 1, 1})
			tokOuts[tok] = lastO
			stExp, _ := fn.Reshape(stTok, 1, B, Hv, Dk, Dv)
			recReshapes[tok] = stExp
		}
		coreOut, _ := fn.Concatenate(1, tokOuts...)
		stacked, _ := fn.Concatenate(0, recReshapes...)
		zero, _ := fn.Constant([]int32{0})
		newHist, err := fn.DynamicUpdateSlice(histIn, stacked, []compute.Value{zero, zero, zero, zero, zero})
		if err != nil {
			t.Fatal(err)
		}
		if err := fn.Return([]compute.Value{coreOut, newHist}, nil); err != nil {
			t.Fatal(err)
		}

		exec, err := bld.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()
		ce := exec.(*Executable)
		if len(ce.mainFn.fusedLinearAttnHist) != 1 {
			t.Fatalf("expected 1 fusedLinearAttnHist, got %d", len(ce.mainFn.fusedLinearAttnHist))
		}
		for _, n := range ce.mainFn.nodes {
			if n.opType == compute.OpTypeDynamicUpdateSlice {
				if _, skip := ce.mainFn.linearAttnHistSkipped[n.id]; !skip {
					if _, lead := ce.mainFn.fusedLinearAttnHist[n.id]; !lead {
						t.Fatalf("unexpected live DynamicUpdateSlice node %d", n.id)
					}
				}
			}
		}

		qBuf, _ := b.BufferFromFlatData(0, qBF, shapes.Make(dtypes.BFloat16, B, S, Hk, Dk))
		kBuf, _ := b.BufferFromFlatData(0, kBF, shapes.Make(dtypes.BFloat16, B, S, Hk, Dk))
		vBuf, _ := b.BufferFromFlatData(0, vBF, shapes.Make(dtypes.BFloat16, B, S, Hv, Dv))
		gBuf, _ := b.BufferFromFlatData(0, gF32, shapes.Make(dtypes.Float32, B, S, Hv))
		bBuf, _ := b.BufferFromFlatData(0, betaF32, shapes.Make(dtypes.Float32, B, S, Hv))
		defer qBuf.Finalize()
		defer kBuf.Finalize()
		defer vBuf.Finalize()
		defer gBuf.Finalize()
		defer bBuf.Finalize()

		slotSize := B * Hv * Dk * Dv
		qScale := 1.0 / math.Sqrt(float64(Dk))
		group := Hv / Hk

		for _, donate := range []bool{true, false} {
			for _, commitSlot := range []int32{7, 5, 0} {
				hCopy := make([]float32, len(histInit))
				copy(hCopy, histInit)
				hBuf, _ := b.BufferFromFlatData(0, hCopy, shapes.Make(dtypes.Float32, histSlots, B, Hv, Dk, Dv))
				cBuf, _ := b.BufferFromFlatData(0, []int32{commitSlot}, shapes.Make(dtypes.Int32))
				outs, err := exec.Execute(
					[]compute.Buffer{qBuf, kBuf, vBuf, gBuf, bBuf, hBuf, cBuf},
					[]bool{false, false, false, false, false, donate, false},
					0,
				)
				cBuf.Finalize()
				if !donate {
					hBuf.Finalize()
				}
				if err != nil {
					t.Fatalf("donate=%v commitSlot=%d: %v", donate, commitSlot, err)
				}
				gotOutBF := make([]bfloat16.BFloat16, B*H*Hv*Dv)
				gotHist := make([]float32, histSlots*slotSize)
				_ = outs[0].ToFlatData(gotOutBF)
				_ = outs[1].ToFlatData(gotHist)
				outs[0].Finalize()
				outs[1].Finalize()

				// CPU reference starting from histInit[commitSlot].
				state := make([]float64, slotSize)
				for i := range slotSize {
					state[i] = float64(histInit[int(commitSlot)*slotSize+i])
				}
				for tok := range H {
					for sub := range m {
						tStep := tok*m + sub
						for hv := range Hv {
							hk := hv / group
							var kVec [Dk]float64
							kSq := 0.0
							for d := range Dk {
								val := float64(kBF[(tStep*Hk+hk)*Dk+d].Float32())
								kVec[d] = val
								kSq += val * val
							}
							invK := 1.0 / math.Sqrt(kSq+1e-6)
							for d := range Dk {
								kVec[d] *= invK
							}
							gVal := math.Exp(float64(gF32[tStep*Hv+hv]))
							beta := float64(betaF32[tStep*Hv+hv])
							sOff := hv * Dk * Dv
							for dv := range Dv {
								var kv float64
								for dk := range Dk {
									kv += state[sOff+dk*Dv+dv] * kVec[dk]
								}
								vVal := float64(vBF[(tStep*Hv+hv)*Dv+dv].Float32())
								delta := (vVal - gVal*kv) * beta
								for dk := range Dk {
									state[sOff+dk*Dv+dv] = gVal*state[sOff+dk*Dv+dv] + kVec[dk]*delta
								}
							}
							if sub == m-1 {
								var qVec [Dk]float64
								qSq := 0.0
								for d := range Dk {
									val := float64(qBF[(tStep*Hk+hk)*Dk+d].Float32())
									qVec[d] = val
									qSq += val * val
								}
								invQ := qScale / math.Sqrt(qSq+1e-6)
								for d := range Dk {
									qVec[d] *= invQ
								}
								for dv := range Dv {
									var o float64
									for dk := range Dk {
										o += state[sOff+dk*Dv+dv] * qVec[dk]
									}
									got := float64(gotOutBF[(tok*Hv+hv)*Dv+dv].Float32())
									if math.Abs(got-o) > 0.03 {
										t.Fatalf("donate=%v commit=%d out[tok=%d hv=%d dv=%d]: got=%v want=%v", donate, commitSlot, tok, hv, dv, got, o)
									}
								}
							}
						}
					}
					for i := range slotSize {
						if math.Abs(float64(gotHist[tok*slotSize+i])-state[i]) > 2e-3 {
							t.Fatalf("donate=%v commit=%d hist[slot=%d idx=%d]: got=%v want=%v", donate, commitSlot, tok, i, gotHist[tok*slotSize+i], state[i])
						}
					}
				}
				// Verify untouched tail slots [H..histSlots-1] remain bit-exact!
				for slot := H; slot < histSlots; slot++ {
					for i := range slotSize {
						idx := slot*slotSize + i
						if gotHist[idx] != histInit[idx] {
							t.Fatalf("donate=%v commit=%d tail hist[slot=%d idx=%d]: got=%v want=%v", donate, commitSlot, slot, i, gotHist[idx], histInit[idx])
						}
					}
				}
			}
		}
	})
}

// TestInPlaceHistorySlotWriteFusion verifies single-step dynamic-offset history write fusion
// (LoopDrafter dynamic-confidence step0/stepNext):
//  1. FuseConv1DStep absorbs chained Slice(padded) -> Slice(lastFrame) -> DynamicUpdateSlice(hist, lastFrame, [0, writeOff, 0]).
//  2. FuseLinearAttnHistory Phase 2 absorbs ExpandDims(proj1, 0) -> DynamicUpdateSlice(hist, recUpd, [writeSlot, 0, 0, 0, 0]).
//
// Both are verified for zero live DynamicUpdateSlice, donated and non-donated execution, and
// both readSlot == writeSlot and readSlot != writeSlot.
func TestInPlaceHistorySlotWriteFusion(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	t.Run("Conv1DStep_DynamicWriteOff", func(t *testing.T) {
		const (
			B, S, K, histSlots = 1, 1, 4, 7
			padLen             = K - 1
			histLen            = padLen + histSlots - 1 // 9
			c0, c1, c2         = 32, 32, 16
			C                  = c0 + c1 + c2
		)
		histBF := make([]bfloat16.BFloat16, B*histLen*C)
		vBF := make([]bfloat16.BFloat16, B*S*c0)
		kBF := make([]bfloat16.BFloat16, B*S*c1)
		qBF := make([]bfloat16.BFloat16, B*S*c2)
		wBF := make([]bfloat16.BFloat16, K*C)
		for i := range histBF {
			histBF[i] = bfloat16.FromFloat32(float32(((i*13+5)%41)-20) * 0.08)
		}
		for i := range vBF {
			vBF[i] = bfloat16.FromFloat32(float32(((i*7+1)%29)-14) * 0.1)
		}
		for i := range kBF {
			kBF[i] = bfloat16.FromFloat32(float32(((i*11+3)%31)-15) * 0.1)
		}
		for i := range qBF {
			qBF[i] = bfloat16.FromFloat32(float32(((i*17+9)%23)-11) * 0.1)
		}
		for i := range wBF {
			wBF[i] = bfloat16.FromFloat32(float32(((i*19+2)%19)-9) * 0.15)
		}

		bld := b.Builder("inplace_conv1d_writeoff")
		fn := bld.Main()
		histIn, _ := fn.Parameter("hist", shapes.Make(dtypes.BFloat16, B, histLen, C), nil)
		vIn, _ := fn.Parameter("v", shapes.Make(dtypes.BFloat16, B, S, c0), nil)
		kIn, _ := fn.Parameter("k", shapes.Make(dtypes.BFloat16, B, S, c1), nil)
		qIn, _ := fn.Parameter("q", shapes.Make(dtypes.BFloat16, B, S, c2), nil)
		readIn, _ := fn.Parameter("readSlot", shapes.Make(dtypes.Int32), nil)
		writeOffIn, _ := fn.Parameter("writeOff", shapes.Make(dtypes.Int32), nil)
		wNode, _ := fn.Constant(wBF, 1, K, C)
		wF32, _ := fn.ConvertDType(wNode, dtypes.Float32)

		iotaN, _ := fn.Iota(shapes.Make(dtypes.Int32, padLen), 0)
		readB, _ := fn.BroadcastInDim(readIn, shapes.Make(dtypes.Int32, padLen), nil)
		idx1D, _ := fn.Add(iotaN, readB)
		idx2D, _ := fn.Reshape(idx1D, padLen, 1)
		activeSt, err := fn.Gather(histIn, idx2D, 1, []int{0, 2}, []int{1}, []int{1}, []int{B, 1, C}, false)
		if err != nil {
			t.Fatal(err)
		}
		xCat, _ := fn.Concatenate(2, vIn, kIn, qIn)
		padded, _ := fn.Concatenate(1, activeSt, xCat)
		stepConvState, _ := fn.Slice(padded, []int{0, 1, 0}, []int{B, padLen + 1, C}, []int{1, 1, 1})
		paddedF32, _ := fn.ConvertDType(padded, dtypes.Float32)
		prod, _ := fn.Mul(paddedF32, wF32)
		red, _ := fn.ReduceSum(prod, 1)
		redBF, _ := fn.ConvertDType(red, dtypes.BFloat16)
		out3D, _ := fn.Reshape(redBF, B, 1, C)
		actOut, _ := fn.(compute.FusedOps).FusedActivation(out3D, compute.ActivationConfig{Type: compute.ActivationSilu})
		// Emit trailing subSlice + DUS AFTER actOut (just like LoopDrafter.updateHistoryCacheSlot).
		lastFrame, _ := fn.Slice(stepConvState, []int{0, padLen - 1, 0}, []int{B, padLen, C}, []int{1, 1, 1})
		zero, _ := fn.Constant([]int32{0})
		newHist, err := fn.DynamicUpdateSlice(histIn, lastFrame, []compute.Value{zero, writeOffIn, zero})
		if err != nil {
			t.Fatal(err)
		}
		if err := fn.Return([]compute.Value{actOut, newHist}, nil); err != nil {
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
			if !spec.HasWriteOff || spec.NewStateStart != padLen || spec.NewStateLen != 1 {
				t.Fatalf("unexpected spec: %+v", spec)
			}
		}
		for _, n := range ce.mainFn.nodes {
			if n.opType == compute.OpTypeDynamicUpdateSlice {
				if _, skip := ce.mainFn.conv1DStepSkipped[n.id]; !skip {
					t.Fatalf("unexpected live DynamicUpdateSlice node %d", n.id)
				}
			}
		}

		vBuf, _ := b.BufferFromFlatData(0, vBF, shapes.Make(dtypes.BFloat16, B, S, c0))
		kBuf, _ := b.BufferFromFlatData(0, kBF, shapes.Make(dtypes.BFloat16, B, S, c1))
		qBuf, _ := b.BufferFromFlatData(0, qBF, shapes.Make(dtypes.BFloat16, B, S, c2))
		defer vBuf.Finalize()
		defer kBuf.Finalize()
		defer qBuf.Finalize()

		for _, donate := range []bool{true, false} {
			for _, tc := range [][2]int32{{0, 3}, {2, 5}, {3, 3}} {
				readSlot, writeOff := tc[0], tc[1]
				hCopy := make([]bfloat16.BFloat16, len(histBF))
				copy(hCopy, histBF)
				hBuf, _ := b.BufferFromFlatData(0, hCopy, shapes.Make(dtypes.BFloat16, B, histLen, C))
				rBuf, _ := b.BufferFromFlatData(0, []int32{readSlot}, shapes.Make(dtypes.Int32))
				wBuf, _ := b.BufferFromFlatData(0, []int32{writeOff}, shapes.Make(dtypes.Int32))
				outs, err := exec.Execute(
					[]compute.Buffer{hBuf, vBuf, kBuf, qBuf, rBuf, wBuf},
					[]bool{donate, false, false, false, false, false},
					0,
				)
				rBuf.Finalize()
				wBuf.Finalize()
				if !donate {
					hBuf.Finalize()
				}
				if err != nil {
					t.Fatalf("donate=%v read=%d write=%d: %v", donate, readSlot, writeOff, err)
				}
				gotOut := make([]bfloat16.BFloat16, C)
				gotH := make([]bfloat16.BFloat16, histLen*C)
				_ = outs[0].ToFlatData(gotOut)
				_ = outs[1].ToFlatData(gotH)
				outs[0].Finalize()
				outs[1].Finalize()

				xRow := make([]bfloat16.BFloat16, C)
				copy(xRow[0:c0], vBF)
				copy(xRow[c0:c0+c1], kBF)
				copy(xRow[c0+c1:C], qBF)

				for tIdx := range histLen {
					for c := range C {
						want := histBF[tIdx*C+c]
						if tIdx == int(writeOff) {
							want = xRow[c]
						}
						if gotH[tIdx*C+c] != want {
							t.Fatalf("donate=%v read=%d write=%d hist[%d,%d]: got=%v want=%v", donate, readSlot, writeOff, tIdx, c, gotH[tIdx*C+c], want)
						}
					}
				}
				for c := range C {
					var acc float64
					for kIdx := range padLen {
						acc += float64(histBF[(int(readSlot)+kIdx)*C+c].Float32()) * float64(wBF[kIdx*C+c].Float32())
					}
					acc += float64(xRow[c].Float32()) * float64(wBF[padLen*C+c].Float32())
					want := acc / (1.0 + math.Exp(-acc))
					if math.Abs(float64(gotOut[c].Float32())-want) > 0.025 {
						t.Fatalf("donate=%v read=%d write=%d out[%d]: got=%v want=%v", donate, readSlot, writeOff, c, gotOut[c].Float32(), want)
					}
				}
			}
		}
	})

	t.Run("LinearAttn_SingleSlotOutHistWrite", func(t *testing.T) {
		const (
			B, S, histSlots = 1, 3, 7
			Hk, Hv, Dk, Dv  = 2, 4, 32, 16
		)
		qBF := make([]bfloat16.BFloat16, B*S*Hk*Dk)
		kBF := make([]bfloat16.BFloat16, B*S*Hk*Dk)
		vBF := make([]bfloat16.BFloat16, B*S*Hv*Dv)
		gF32 := make([]float32, B*S*Hv)
		betaF32 := make([]float32, B*S*Hv)
		histInit := make([]float32, histSlots*B*Hv*Dk*Dv)
		for i := range qBF {
			qBF[i] = bfloat16.FromFloat32(float32(((i*13+7)%29)-14) * 0.08)
			kBF[i] = bfloat16.FromFloat32(float32(((i*17+3)%31)-15) * 0.08)
		}
		for i := range vBF {
			vBF[i] = bfloat16.FromFloat32(float32(((i*11+5)%23)-11) * 0.08)
		}
		for i := range gF32 {
			gF32[i] = -0.05 - float32(i%5)*0.02
			betaF32[i] = 0.2 + float32(i%4)*0.15
		}
		for i := range histInit {
			histInit[i] = float32(((i*7+1)%37)-18) * 0.04
		}

		bld := b.Builder("inplace_linattn_write_slot")
		fn := bld.Main()
		fops := fn.(compute.FusedOps)
		qIn, _ := fn.Parameter("q", shapes.Make(dtypes.BFloat16, B, S, Hk, Dk), nil)
		kIn, _ := fn.Parameter("k", shapes.Make(dtypes.BFloat16, B, S, Hk, Dk), nil)
		vIn, _ := fn.Parameter("v", shapes.Make(dtypes.BFloat16, B, S, Hv, Dv), nil)
		gIn, _ := fn.Parameter("g", shapes.Make(dtypes.Float32, B, S, Hv), nil)
		bIn, _ := fn.Parameter("beta", shapes.Make(dtypes.Float32, B, S, Hv), nil)
		histIn, _ := fn.Parameter("hist", shapes.Make(dtypes.Float32, histSlots, B, Hv, Dk, Dv), nil)
		readIn, _ := fn.Parameter("readSlot", shapes.Make(dtypes.Int32), nil)
		writeIn, _ := fn.Parameter("writeSlot", shapes.Make(dtypes.Int32), nil)

		rIdx1, _ := fn.Reshape(readIn, 1)
		initSt, err := fn.Gather(histIn, rIdx1, 0, []int{0, 1, 2, 3}, []int{0}, []int{0}, []int{1, B, Hv, Dk, Dv}, false)
		if err != nil {
			t.Fatal(err)
		}
		outNode, stNode, err := fops.FusedLinearAttention(qIn, kIn, vIn, compute.AttentionAxesLayoutBSHD, &compute.FusedLinearAttentionConfig{
			LogDecay:         gIn,
			Beta:             bIn,
			InitialState:     initSt,
			UseQKL2Norm:      true,
			ReturnFinalState: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		stExp, _ := fn.Reshape(stNode, 1, B, Hv, Dk, Dv)
		zero, _ := fn.Constant([]int32{0})
		newHist, err := fn.DynamicUpdateSlice(histIn, stExp, []compute.Value{writeIn, zero, zero, zero, zero})
		if err != nil {
			t.Fatal(err)
		}
		if err := fn.Return([]compute.Value{outNode, newHist}, nil); err != nil {
			t.Fatal(err)
		}

		exec, err := bld.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()
		ce := exec.(*Executable)
		foundFused := false
		for _, n := range ce.mainFn.nodes {
			if n.opType == compute.OpTypeFusedLinearAttention {
				if p, ok := n.data.(fusedLinearAttentionParams); ok && p.HasOutHistWrite {
					foundFused = true
				}
			}
			if n.opType == compute.OpTypeDynamicUpdateSlice {
				if _, skip := ce.mainFn.linearAttnHistSkipped[n.id]; !skip {
					t.Fatalf("unexpected live DynamicUpdateSlice node %d", n.id)
				}
			}
		}
		if !foundFused {
			t.Fatalf("expected FusedLinearAttention with HasOutHistWrite=true")
		}

		qBuf, _ := b.BufferFromFlatData(0, qBF, shapes.Make(dtypes.BFloat16, B, S, Hk, Dk))
		kBuf, _ := b.BufferFromFlatData(0, kBF, shapes.Make(dtypes.BFloat16, B, S, Hk, Dk))
		vBuf, _ := b.BufferFromFlatData(0, vBF, shapes.Make(dtypes.BFloat16, B, S, Hv, Dv))
		gBuf, _ := b.BufferFromFlatData(0, gF32, shapes.Make(dtypes.Float32, B, S, Hv))
		bBuf, _ := b.BufferFromFlatData(0, betaF32, shapes.Make(dtypes.Float32, B, S, Hv))
		defer qBuf.Finalize()
		defer kBuf.Finalize()
		defer vBuf.Finalize()
		defer gBuf.Finalize()
		defer bBuf.Finalize()

		slotSize := B * Hv * Dk * Dv
		qScale := 1.0 / math.Sqrt(float64(Dk))
		group := Hv / Hk

		for _, donate := range []bool{true, false} {
			for _, tc := range [][2]int32{{2, 3}, {5, 0}, {4, 4}} {
				readSlot, writeSlot := tc[0], tc[1]
				hCopy := make([]float32, len(histInit))
				copy(hCopy, histInit)
				hBuf, _ := b.BufferFromFlatData(0, hCopy, shapes.Make(dtypes.Float32, histSlots, B, Hv, Dk, Dv))
				rBuf, _ := b.BufferFromFlatData(0, []int32{readSlot}, shapes.Make(dtypes.Int32))
				wBuf, _ := b.BufferFromFlatData(0, []int32{writeSlot}, shapes.Make(dtypes.Int32))
				outs, err := exec.Execute(
					[]compute.Buffer{qBuf, kBuf, vBuf, gBuf, bBuf, hBuf, rBuf, wBuf},
					[]bool{false, false, false, false, false, donate, false, false},
					0,
				)
				rBuf.Finalize()
				wBuf.Finalize()
				if !donate {
					hBuf.Finalize()
				}
				if err != nil {
					t.Fatalf("donate=%v read=%d write=%d: %v", donate, readSlot, writeSlot, err)
				}
				gotOutBF := make([]bfloat16.BFloat16, B*S*Hv*Dv)
				gotHist := make([]float32, histSlots*slotSize)
				_ = outs[0].ToFlatData(gotOutBF)
				_ = outs[1].ToFlatData(gotHist)
				outs[0].Finalize()
				outs[1].Finalize()

				state := make([]float64, slotSize)
				for i := range slotSize {
					state[i] = float64(histInit[int(readSlot)*slotSize+i])
				}
				for tStep := range S {
					for hv := range Hv {
						hk := hv / group
						var kVec, qVec [Dk]float64
						kSq, qSq := 0.0, 0.0
						for d := range Dk {
							kv := float64(kBF[(tStep*Hk+hk)*Dk+d].Float32())
							qv := float64(qBF[(tStep*Hk+hk)*Dk+d].Float32())
							kVec[d] = kv
							qVec[d] = qv
							kSq += kv * kv
							qSq += qv * qv
						}
						invK := 1.0 / math.Sqrt(kSq+1e-6)
						invQ := qScale / math.Sqrt(qSq+1e-6)
						for d := range Dk {
							kVec[d] *= invK
							qVec[d] *= invQ
						}
						gVal := math.Exp(float64(gF32[tStep*Hv+hv]))
						beta := float64(betaF32[tStep*Hv+hv])
						sOff := hv * Dk * Dv
						for dv := range Dv {
							var kv float64
							for dk := range Dk {
								kv += state[sOff+dk*Dv+dv] * kVec[dk]
							}
							vVal := float64(vBF[(tStep*Hv+hv)*Dv+dv].Float32())
							delta := (vVal - gVal*kv) * beta
							for dk := range Dk {
								state[sOff+dk*Dv+dv] = gVal*state[sOff+dk*Dv+dv] + kVec[dk]*delta
							}
							var o float64
							for dk := range Dk {
								o += state[sOff+dk*Dv+dv] * qVec[dk]
							}
							got := float64(gotOutBF[(tStep*Hv+hv)*Dv+dv].Float32())
							if math.Abs(got-o) > 0.03 {
								t.Fatalf("donate=%v read=%d write=%d out[t=%d hv=%d dv=%d]: got=%v want=%v", donate, readSlot, writeSlot, tStep, hv, dv, got, o)
							}
						}
					}
				}
				for slot := range histSlots {
					for i := range slotSize {
						idx := slot*slotSize + i
						if slot == int(writeSlot) {
							if math.Abs(float64(gotHist[idx])-state[i]) > 2e-3 {
								t.Fatalf("donate=%v read=%d write=%d hist[slot=%d idx=%d]: got=%v want=%v", donate, readSlot, writeSlot, slot, i, gotHist[idx], state[i])
							}
						} else if gotHist[idx] != histInit[idx] {
							t.Fatalf("donate=%v read=%d write=%d untouched hist[slot=%d idx=%d]: got=%v want=%v", donate, readSlot, writeSlot, slot, i, gotHist[idx], histInit[idx])
						}
					}
				}
			}
		}
	})
}
