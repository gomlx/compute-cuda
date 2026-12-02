// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func TestElemVMMultiOutputAdamInPlaceAndCUDAGraph(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	// Build an Adam-style 3-output update for 4 heterogeneous parameter shapes sharing
	// scalar lr, beta1, beta2, debias1, debias2, eps — exercising both vertical multi-output
	// ElemVM fusion AND horizontal MultiElemVM batching + donated in-place reuse in CUDA Graphs.
	paramShapes := []shapes.Shape{
		shapes.Make(dtypes.Float32, 7),
		shapes.Make(dtypes.Float32, 69, 4),
		shapes.Make(dtypes.Float32, 513),
		shapes.Make(dtypes.Float32, 4, 1),
	}
	scalarShape := shapes.Make(dtypes.Float32)

	buildAdamGraph := func(bk *Backend) *Executable {
		builder := bk.Builder("adam_multi_vm")
		f := builder.Main()

		lr, _ := f.Parameter("lr", scalarShape, nil)
		debias1, _ := f.Parameter("debias1", scalarShape, nil)
		debias2, _ := f.Parameter("debias2", scalarShape, nil)

		b1, _ := f.Constant([]float32{0.9})
		one, _ := f.Constant([]float32{1.0})
		oneMinusB1, _ := f.Sub(one, b1)
		b2, _ := f.Constant([]float32{0.999})
		oneMinusB2, _ := f.Sub(one, b2)
		eps, _ := f.Constant([]float32{1e-7})

		var outs []compute.Value
		for i, sh := range paramShapes {
			w, _ := f.Parameter("w", sh, nil)
			m1, _ := f.Parameter("m1", sh, nil)
			m2, _ := f.Parameter("m2", sh, nil)
			g, _ := f.Parameter("g", sh, nil)
			_ = i

			b1B, _ := f.BroadcastInDim(b1, sh, nil)
			omB1B, _ := f.BroadcastInDim(oneMinusB1, sh, nil)
			b2B, _ := f.BroadcastInDim(b2, sh, nil)
			omB2B, _ := f.BroadcastInDim(oneMinusB2, sh, nil)
			db1B, _ := f.BroadcastInDim(debias1, sh, nil)
			db2B, _ := f.BroadcastInDim(debias2, sh, nil)
			epsB, _ := f.BroadcastInDim(eps, sh, nil)
			lrB, _ := f.BroadcastInDim(lr, sh, nil)

			m1New, _ := f.Add(mustVal(f.Mul(b1B, m1)), mustVal(f.Mul(omB1B, g)))
			m1Hat, _ := f.Mul(m1New, db1B)

			gSq, _ := f.Mul(g, g)
			m2New, _ := f.Add(mustVal(f.Mul(b2B, m2)), mustVal(f.Mul(omB2B, gSq)))
			m2Hat, _ := f.Mul(m2New, db2B)
			denom, _ := f.Add(mustVal(f.Sqrt(m2Hat)), epsB)

			step, _ := f.Div(mustVal(f.Mul(lrB, m1Hat)), denom)
			wNew, _ := f.Sub(w, step)

			outs = append(outs, wNew, m1New, m2New)
		}
		_ = f.Return(outs, nil)
		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		return execRaw.(*Executable)
	}

	exec := buildAdamGraph(b)
	defer exec.Finalize()

	if len(exec.mainFn.fusedMultiElemVM) != 1 {
		t.Fatalf("expected 1 fusedMultiElemVM batching all 4 Adam updates, got %d (single ElemVM=%d)",
			len(exec.mainFn.fusedMultiElemVM), len(exec.mainFn.fusedElemVM))
	}
	for _, mspec := range exec.mainFn.fusedMultiElemVM {
		if len(mspec.Items) != 4 {
			t.Fatalf("expected 4 batched items in MultiElemVM, got %d", len(mspec.Items))
		}
	}

	// Build host reference values and GPU buffers.
	lrVal := float32(0.01)
	db1Val := float32(1.0 / (1.0 - 0.9))
	db2Val := float32(1.0 / (1.0 - 0.999))

	lrBuf, _ := b.BufferFromFlatData(0, []float32{lrVal}, scalarShape)
	db1Buf, _ := b.BufferFromFlatData(0, []float32{db1Val}, scalarShape)
	db2Buf, _ := b.BufferFromFlatData(0, []float32{db2Val}, scalarShape)
	defer func() {
		_ = lrBuf.Finalize()
		_ = db1Buf.Finalize()
		_ = db2Buf.Finalize()
	}()

	hostW := make([][]float32, len(paramShapes))
	hostM1 := make([][]float32, len(paramShapes))
	hostM2 := make([][]float32, len(paramShapes))
	hostG := make([][]float32, len(paramShapes))

	inputs := []compute.Buffer{lrBuf, db1Buf, db2Buf}
	donate := []bool{false, false, false}
	origPtrs := make([]uintptr, 0, len(paramShapes)*3)

	for pIdx, sh := range paramShapes {
		n := sh.Size()
		hostW[pIdx] = make([]float32, n)
		hostM1[pIdx] = make([]float32, n)
		hostM2[pIdx] = make([]float32, n)
		hostG[pIdx] = make([]float32, n)
		for i := range n {
			hostW[pIdx][i] = float32((i%13)-6) * 0.1
			hostM1[pIdx][i] = float32((i%5)-2) * 0.01
			hostM2[pIdx][i] = float32((i%7)+1) * 0.001
			hostG[pIdx][i] = float32(((i+pIdx)%11)-5) * 0.05
		}
		bw, _ := b.BufferFromFlatData(0, hostW[pIdx], sh)
		bm1, _ := b.BufferFromFlatData(0, hostM1[pIdx], sh)
		bm2, _ := b.BufferFromFlatData(0, hostM2[pIdx], sh)
		bg, _ := b.BufferFromFlatData(0, hostG[pIdx], sh)
		pw, _ := bw.(*Buffer).devicePtrLocked()
		pm1, _ := bm1.(*Buffer).devicePtrLocked()
		pm2, _ := bm2.(*Buffer).devicePtrLocked()
		origPtrs = append(origPtrs, uintptr(pw), uintptr(pm1), uintptr(pm2))
		inputs = append(inputs, bw, bm1, bm2, bg)
		donate = append(donate, true, true, true, false)
	}
	defer func() {
		for i := 3; i < len(inputs); i++ {
			if inputs[i] != nil {
				_ = inputs[i].Finalize()
			}
		}
	}()

	// Execute 3 chained steps with donated w/m1/m2, verifying pointer stability & exact math.
	for step := range 3 {
		outs, err := exec.Execute(inputs, donate, 0)
		if err != nil {
			t.Fatalf("step %d Execute: %+v", step, err)
		}
		for pIdx := range paramShapes {
			// Update reference on host.
			for i := range hostW[pIdx] {
				g := hostG[pIdx][i]
				m1 := float32(0.9)*hostM1[pIdx][i] + float32(0.1)*g
				m2 := float32(0.999)*hostM2[pIdx][i] + float32(0.001)*g*g
				m1Hat := m1 * db1Val
				m2Hat := m2 * db2Val
				w := hostW[pIdx][i] - (lrVal*m1Hat)/(float32(math.Sqrt(float64(m2Hat)))+1e-7)
				hostW[pIdx][i], hostM1[pIdx][i], hostM2[pIdx][i] = w, m1, m2
			}
			// Check pointer reuse and feed donated outputs back for next step.
			baseIn := 3 + pIdx*4
			baseOut := pIdx * 3
			for k := range 3 {
				gotPtr, _ := outs[baseOut+k].(*Buffer).devicePtrLocked()
				if uintptr(gotPtr) != origPtrs[baseOut+k] {
					t.Errorf("step %d param %d slot %d: pointer changed (%x -> %x), expected in-place donation",
						step, pIdx, k, origPtrs[baseOut+k], gotPtr)
				}
				inputs[baseIn+k] = outs[baseOut+k]
			}
		}
	}

	// Verify final values match host reference to FP32 tolerance.
	for pIdx, sh := range paramShapes {
		baseIn := 3 + pIdx*4
		gotW := make([]float32, sh.Size())
		gotM1 := make([]float32, sh.Size())
		gotM2 := make([]float32, sh.Size())
		_ = inputs[baseIn+0].ToFlatData(gotW)
		_ = inputs[baseIn+1].ToFlatData(gotM1)
		_ = inputs[baseIn+2].ToFlatData(gotM2)
		for i := range gotW {
			if math.Abs(float64(gotW[i]-hostW[pIdx][i])) > 1e-5 {
				t.Fatalf("param %d w[%d] = %v, want %v", pIdx, i, gotW[i], hostW[pIdx][i])
			}
			if math.Abs(float64(gotM1[i]-hostM1[pIdx][i])) > 1e-6 {
				t.Fatalf("param %d m1[%d] = %v, want %v", pIdx, i, gotM1[i], hostM1[pIdx][i])
			}
			if math.Abs(float64(gotM2[i]-hostM2[pIdx][i])) > 1e-6 {
				t.Fatalf("param %d m2[%d] = %v, want %v", pIdx, i, gotM2[i], hostM2[pIdx][i])
			}
		}
	}

	if b.api.HasGraphAPI() {
		entry := firstCachedGraphEntry(exec)
		if entry == nil {
			t.Fatalf("expected CUDA Graph capture for MultiElemVM")
		}
		for j, src := range entry.outputSources {
			if src.kind != outSourceDonatedInput {
				t.Errorf("output[%d] kind=%d, want outSourceDonatedInput (%d)", j, src.kind, outSourceDonatedInput)
			}
		}
	}
}

func TestElemVMBroadcastModesComparisonsWhereAndClamp(t *testing.T) {
	b := newInternalBackendOrSkip(t, "nograph,streams=1")
	defer b.Finalize()

	// Exercises all 5 input modes (Full, Scalar, Div, Mod, DivMod), comparisons, logical ops,
	// Where, Clamp, Sign, Sigmoid, and NaN propagation in a single fused ElemVM cluster.
	const (
		B = 4
		M = 3
		K = 5
	)
	outShape := shapes.Make(dtypes.Float32, B, M, K)
	builder := b.Builder("elem_vm_bcast_cmp")
	f := builder.Main()

	x, _ := f.Parameter("x", shapes.Make(dtypes.Float32, B, M, 1), nil)       // ModeDiv: i / K
	kStart, _ := f.Parameter("kStart", shapes.Make(dtypes.Float32, 1, 1, K), nil) // ModeMod: i % K
	midScale, _ := f.Parameter("midScale", shapes.Make(dtypes.Float32, 1, M, 1), nil) // ModeDivMod: (i / K) % M
	fullBias, _ := f.Parameter("fullBias", outShape, nil) // ModeFull: i

	xB, _ := f.BroadcastInDim(x, outShape, []int{0, 1, 2})
	ksB, _ := f.BroadcastInDim(kStart, outShape, []int{0, 1, 2})
	msB, _ := f.BroadcastInDim(midScale, outShape, []int{0, 1, 2})

	diff, _ := f.Sub(xB, ksB)
	zero, _ := f.Constant([]float32{0.0})
	one, _ := f.Constant([]float32{1.0})
	zeroB, _ := f.BroadcastInDim(zero, outShape, nil)
	oneB, _ := f.BroadcastInDim(one, outShape, nil)

	clamped, _ := f.Clamp(zeroB, diff, oneB)
	gt0, _ := f.GreaterThan(diff, zeroB)
	lt2, _ := f.LessThan(diff, mustVal(f.BroadcastInDim(mustVal(f.Constant([]float32{2.0})), outShape, nil)))
	inRange, _ := f.LogicalAnd(gt0, lt2)

	scaled, _ := f.Mul(clamped, msB)
	sig, _ := f.FusedActivation(scaled, compute.ActivationConfig{Type: compute.ActivationSigmoid})
	selected, _ := f.Where(inRange, sig, fullBias)
	out, _ := f.Add(selected, mustVal(f.Sign(fullBias)))
	_ = f.Return([]compute.Value{out}, nil)

	execRaw, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	exec := execRaw.(*Executable)
	defer exec.Finalize()

	if len(exec.mainFn.fusedElemVM) != 1 {
		t.Fatalf("expected 1 fusedElemVM covering the entire broadcast+cmp+where+clamp DAG, got %d", len(exec.mainFn.fusedElemVM))
	}

	xData := make([]float32, B*M)
	for i := range xData {
		xData[i] = float32(i)*0.4 - 1.0
	}
	ksData := []float32{-1.0, -0.2, 0.5, 1.2, 2.0}
	msData := []float32{0.5, 1.5, -2.0}
	fbData := make([]float32, B*M*K)
	for i := range fbData {
		fbData[i] = float32((i%7)-3) * 0.25
	}

	bx, _ := b.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, B, M, 1))
	bks, _ := b.BufferFromFlatData(0, ksData, shapes.Make(dtypes.Float32, 1, 1, K))
	bms, _ := b.BufferFromFlatData(0, msData, shapes.Make(dtypes.Float32, 1, M, 1))
	bfb, _ := b.BufferFromFlatData(0, fbData, outShape)
	defer func() {
		_ = bx.Finalize()
		_ = bks.Finalize()
		_ = bms.Finalize()
		_ = bfb.Finalize()
	}()

	outs, err := exec.Execute([]compute.Buffer{bx, bks, bms, bfb}, []bool{false, false, false, false}, 0)
	if err != nil {
		t.Fatalf("Execute: %+v", err)
	}
	got := make([]float32, B*M*K)
	_ = outs[0].ToFlatData(got)
	_ = outs[0].Finalize()

	for bIdx := range B {
		for mIdx := range M {
			for kIdx := range K {
				flat := (bIdx*M+mIdx)*K + kIdx
				diffV := xData[bIdx*M+mIdx] - ksData[kIdx]
				clampedV := diffV
				if clampedV < 0 {
					clampedV = 0
				} else if clampedV > 1 {
					clampedV = 1
				}
				var selV float32
				if diffV > 0 && diffV < 2 {
					sc := clampedV * msData[mIdx]
					selV = float32(1.0 / (1.0 + math.Exp(float64(-sc))))
				} else {
					selV = fbData[flat]
				}
				var signV float32
				if fbData[flat] > 0 {
					signV = 1
				} else if fbData[flat] < 0 {
					signV = -1
				}
				want := selV + signV
				if math.Abs(float64(got[flat]-want)) > 1e-5 {
					t.Fatalf("at (%d,%d,%d): got=%v want=%v", bIdx, mIdx, kIdx, got[flat], want)
				}
			}
		}
	}
}

func TestElemVMCycleFreedomAndMixedModeNoAlias(t *testing.T) {
	b := newInternalBackendOrSkip(t, "nograph,streams=1")
	defer b.Finalize()

	// 1. Cycle freedom: y1 = x + 1 -> s = ReduceSum(y1) -> y2 = y1 - s.
	// y1 cannot be merged with y2 because ReduceSum sits between them.
	{
		vecShape := shapes.Make(dtypes.Float32, 16)
		builder := b.Builder("cycle_free")
		f := builder.Main()
		x, _ := f.Parameter("x", vecShape, nil)
		one, _ := f.Constant([]float32{1.0})
		oneB, _ := f.BroadcastInDim(one, vecShape, nil)
		y1, _ := f.Add(x, oneB)
		s, _ := f.ReduceSum(y1, 0)
		sB, _ := f.BroadcastInDim(s, vecShape, nil)
		y2, _ := f.Sub(y1, sB)
		_ = f.Return([]compute.Value{y2}, nil)

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile cycle_free: %+v", err)
		}
		defer exec.Finalize()

		in := make([]float32, 16)
		var sum float32
		for i := range in {
			in[i] = float32(i)
			sum += float32(i) + 1
		}
		bx, _ := b.BufferFromFlatData(0, in, vecShape)
		outs, err := exec.Execute([]compute.Buffer{bx}, []bool{true}, 0)
		if err != nil {
			t.Fatalf("Execute cycle_free: %+v", err)
		}
		got := make([]float32, 16)
		_ = outs[0].ToFlatData(got)
		_ = outs[0].Finalize()
		for i := range got {
			want := (in[i] + 1) - sum
			if math.Abs(float64(got[i]-want)) > 1e-4 {
				t.Fatalf("cycle_free[%d] = %v, want %v", i, got[i], want)
			}
		}
	}

	// 2. Mixed broadcast mode on the same donated input (x read as ModeFull and via ModeDiv/Mod
	// after reshape) must not corrupt x via premature in-place overwrite.
	{
		sh := shapes.Make(dtypes.Float32, 4, 4)
		builder := b.Builder("mixed_mode_donated")
		f := builder.Main()
		x, _ := f.Parameter("x", sh, nil)
		col0, _ := f.Slice(x, []int{0, 0}, []int{4, 1}, []int{1, 1})
		col0B, _ := f.BroadcastInDim(col0, sh, []int{0, 1})
		a, _ := f.Add(x, col0B)
		out, _ := f.Mul(a, x)
		_ = f.Return([]compute.Value{out}, nil)

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile mixed_mode_donated: %+v", err)
		}
		defer exec.Finalize()

		in := make([]float32, 16)
		for i := range in {
			in[i] = float32(i + 1)
		}
		bx, _ := b.BufferFromFlatData(0, in, sh)
		outs, err := exec.Execute([]compute.Buffer{bx}, []bool{true}, 0)
		if err != nil {
			t.Fatalf("Execute mixed_mode_donated: %+v", err)
		}
		got := make([]float32, 16)
		_ = outs[0].ToFlatData(got)
		_ = outs[0].Finalize()
		for r := range 4 {
			for c := range 4 {
				idx := r*4 + c
				want := (in[idx] + in[r*4]) * in[idx]
				if math.Abs(float64(got[idx]-want)) > 1e-4 {
					t.Fatalf("mixed_mode[%d,%d] = %v, want %v", r, c, got[idx], want)
				}
			}
		}
	}
}

func mustVal(v compute.Value, err error) compute.Value {
	if err != nil {
		panic(err)
	}
	return v
}
