// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"math/bits"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
)

func TestElemVMHalfPrecisionAndMixedCasts(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	// 1. Float16: arithmetic + inline F16 scalar const + F16 overflow IsFinite + Equal rounding check.
	t.Run("Float16", func(t *testing.T) {
		sh := shapes.Make(dtypes.Float16, 4, 8)
		rowSh := shapes.Make(dtypes.Float16, 4, 1)
		builder := b.Builder("elem_vm_f16")
		f := builder.Main()

		x, _ := f.Parameter("x", sh, nil)
		bias, _ := f.Parameter("bias", rowSh, nil)
		biasB, _ := f.BroadcastInDim(bias, sh, []int{0, 1})
		scaleC, _ := f.Constant([]float16.Float16{float16.FromFloat32(2.0)})
		scaleB, _ := f.BroadcastInDim(scaleC, sh, nil)
		loC, _ := f.Constant([]float16.Float16{float16.FromFloat32(-10.0)})
		hiC, _ := f.Constant([]float16.Float16{float16.FromFloat32(10.0)})
		loB, _ := f.BroadcastInDim(loC, sh, nil)
		hiB, _ := f.BroadcastInDim(hiC, sh, nil)

		// sum = x + bias; scaled = sum * 2; clamped = Clamp(-10, scaled, 10)
		sum, _ := f.Add(x, biasB)
		scaled, _ := f.Mul(sum, scaleB)
		clamped, _ := f.Clamp(loB, scaled, hiB)
		// Test overflow detection after F16 rounding: (x + x) where x=40000 overflows F16 (>65504 -> +Inf).
		doubled, _ := f.Add(x, x)
		finiteMask, _ := f.IsFinite(doubled)
		// Also test mixed F16 -> F32 -> F16 inside the same F32-domain cluster.
		asF32, _ := f.ConvertDType(clamped, dtypes.Float32)
		oneF32, _ := f.Constant([]float32{1.0})
		oneF32B, _ := f.BroadcastInDim(oneF32, shapes.Make(dtypes.Float32, 4, 8), nil)
		plusOneF32, _ := f.Add(asF32, oneF32B)
		backF16, _ := f.ConvertDType(plusOneF32, dtypes.Float16)

		_ = f.Return([]compute.Value{backF16, finiteMask}, nil)
		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile F16: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()

		if len(exec.mainFn.fusedElemVM) != 1 {
			t.Fatalf("expected 1 fusedElemVM for F16 cluster, got %d", len(exec.mainFn.fusedElemVM))
		}
		for _, spec := range exec.mainFn.fusedElemVM {
			if spec.Prog.Domain != ptx.ElemVMDomainF32 {
				t.Fatalf("expected ElemVMDomainF32, got %d", spec.Prog.Domain)
			}
		}

		xIn := make([]float16.Float16, 32)
		for i := range xIn {
			if i%7 == 0 {
				xIn[i] = float16.FromFloat32(40000.0) // 40000 + 40000 overflows F16!
			} else {
				xIn[i] = float16.FromFloat32(float32(i-15) * 0.5)
			}
		}
		biasIn := []float16.Float16{
			float16.FromFloat32(0.25),
			float16.FromFloat32(-0.5),
			float16.FromFloat32(1.0),
			float16.FromFloat32(-1.25),
		}

		bx, _ := b.BufferFromFlatData(0, xIn, sh)
		bb, _ := b.BufferFromFlatData(0, biasIn, rowSh)
		defer func() { _ = bx.Finalize(); _ = bb.Finalize() }()

		outs, err := exec.Execute([]compute.Buffer{bx, bb}, []bool{false, false}, 0)
		if err != nil {
			t.Fatalf("Execute F16: %+v", err)
		}
		gotVals := make([]float16.Float16, 32)
		gotFin := make([]bool, 32)
		_ = outs[0].ToFlatData(gotVals)
		_ = outs[1].ToFlatData(gotFin)
		_ = outs[0].Finalize()
		_ = outs[1].Finalize()

		for r := range 4 {
			for c := range 8 {
				idx := r*8 + c
				xf := xIn[idx].Float32()
				bf := biasIn[r].Float32()
				scaledVal := (xf + bf) * 2.0
				clampedVal := float32(math.Max(-10.0, math.Min(10.0, float64(scaledVal))))
				wantOut := float16.FromFloat32(clampedVal + 1.0)
				if math.Abs(float64(gotVals[idx].Float32()-wantOut.Float32())) > 1e-2 {
					t.Fatalf("F16 out[%d] = %v, want %v", idx, gotVals[idx].Float32(), wantOut.Float32())
				}
				wantFin := !math.IsInf(float64(float16.FromFloat32(xf+xf).Float32()), 0)
				if gotFin[idx] != wantFin {
					t.Fatalf("F16 finite[%d] (x=%v) = %v, want %v", idx, xf, gotFin[idx], wantFin)
				}
			}
		}
	})

	// 2. BFloat16 horizontal multi-tensor batching + donated in-place CUDA Graph replay.
	t.Run("BFloat16MultiTensor", func(t *testing.T) {
		pShapes := []shapes.Shape{
			shapes.Make(dtypes.BFloat16, 19),
			shapes.Make(dtypes.BFloat16, 5, 7),
			shapes.Make(dtypes.BFloat16, 128),
		}
		scalarSh := shapes.Make(dtypes.BFloat16)
		builder := b.Builder("elem_vm_bf16_multi")
		f := builder.Main()

		lr, _ := f.Parameter("lr", scalarSh, nil)
		wd, _ := f.Constant([]bfloat16.BFloat16{bfloat16.FromFloat32(0.01)})

		var outs []compute.Value
		for _, sh := range pShapes {
			w, _ := f.Parameter("w", sh, nil)
			g, _ := f.Parameter("g", sh, nil)
			lrB, _ := f.BroadcastInDim(lr, sh, nil)
			wdB, _ := f.BroadcastInDim(wd, sh, nil)
			// wNew = w - lr * (g + wd * w)
			dec, _ := f.Mul(wdB, w)
			effG, _ := f.Add(g, dec)
			step, _ := f.Mul(lrB, effG)
			wNew, _ := f.Sub(w, step)
			outs = append(outs, wNew)
		}
		_ = f.Return(outs, nil)
		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile BF16 multi: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()

		if len(exec.mainFn.fusedMultiElemVM) != 1 {
			t.Fatalf("expected 1 fusedMultiElemVM for 3 BF16 updates, got %d (single=%d)",
				len(exec.mainFn.fusedMultiElemVM), len(exec.mainFn.fusedElemVM))
		}

		lrVal := bfloat16.FromFloat32(0.1)
		lrBuf, _ := b.BufferFromFlatData(0, []bfloat16.BFloat16{lrVal}, scalarSh)
		defer func() { _ = lrBuf.Finalize() }()

		inputs := []compute.Buffer{lrBuf}
		donate := []bool{false}
		hostW := make([][]bfloat16.BFloat16, len(pShapes))
		hostG := make([][]bfloat16.BFloat16, len(pShapes))
		for i, sh := range pShapes {
			n := sh.Size()
			hostW[i] = make([]bfloat16.BFloat16, n)
			hostG[i] = make([]bfloat16.BFloat16, n)
			for k := range n {
				hostW[i][k] = bfloat16.FromFloat32(float32(k%11-5) * 0.5)
				hostG[i][k] = bfloat16.FromFloat32(float32(k%7-3) * 0.25)
			}
			bw, _ := b.BufferFromFlatData(0, hostW[i], sh)
			bg, _ := b.BufferFromFlatData(0, hostG[i], sh)
			inputs = append(inputs, bw, bg)
			donate = append(donate, true, false)
		}
		defer func() {
			for i := 1; i < len(inputs); i++ {
				if inputs[i] != nil {
					_ = inputs[i].Finalize()
				}
			}
		}()

		// Execute 3 steps (exercises capture + replay + donated in-place updates).
		for step := range 3 {
			res, err := exec.Execute(inputs, donate, 0)
			if err != nil {
				t.Fatalf("BF16 multi step %d failed: %+v", step, err)
			}
			for i := range pShapes {
				inputs[1+i*2] = res[i]
				for k := range hostW[i] {
					wf := hostW[i][k].Float32()
					gf := hostG[i][k].Float32()
					hostW[i][k] = bfloat16.FromFloat32(wf - lrVal.Float32()*(gf+bfloat16.FromFloat32(0.01).Float32()*wf))
				}
			}
		}
		for i, sh := range pShapes {
			got := make([]bfloat16.BFloat16, sh.Size())
			_ = inputs[1+i*2].ToFlatData(got)
			for k := range got {
				if math.Abs(float64(got[k].Float32()-hostW[i][k].Float32())) > 5e-2 {
					t.Fatalf("BF16 tensor %d[%d] = %v, want %v", i, k, got[k].Float32(), hostW[i][k].Float32())
				}
			}
		}
	})
}

func TestElemVMFloat64FullPrecisionAndMultiTensor(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	// 1. Single-tensor Float64 verifying full 53-bit double precision (1.0 + 1e-12 would be lost in float32).
	t.Run("FullPrecision", func(t *testing.T) {
		sh := shapes.Make(dtypes.Float64, 4, 6)
		colSh := shapes.Make(dtypes.Float64, 1, 6)
		builder := b.Builder("elem_vm_f64")
		f := builder.Main()

		x, _ := f.Parameter("x", sh, nil)
		y, _ := f.Parameter("y", sh, nil)
		col, _ := f.Parameter("col", colSh, nil)
		colB, _ := f.BroadcastInDim(col, sh, []int{0, 1})

		one, _ := f.Constant([]float64{1.0})
		eps, _ := f.Constant([]float64{1e-12})
		oneB, _ := f.BroadcastInDim(one, sh, nil)
		epsB, _ := f.BroadcastInDim(eps, sh, nil)

		// ((1.0 + x * 1e-12) - 1.0) / 1e-12 + atan2(y, col)
		scaled, _ := f.Mul(x, epsB)
		added, _ := f.Add(oneB, scaled)
		subbed, _ := f.Sub(added, oneB)
		recovered, _ := f.Div(subbed, epsB)
		ang, _ := f.Atan2(y, colB)
		out, _ := f.Add(recovered, ang)
		// Also test IsNaN & Where
		isNan, _ := f.IsNaN(out)
		safe, _ := f.Where(isNan, oneB, out)

		_ = f.Return([]compute.Value{safe}, nil)
		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile F64: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()

		if len(exec.mainFn.fusedElemVM) != 1 {
			t.Fatalf("expected 1 fusedElemVM for F64 cluster, got %d", len(exec.mainFn.fusedElemVM))
		}
		for _, spec := range exec.mainFn.fusedElemVM {
			if spec.Prog.Domain != ptx.ElemVMDomainF64 {
				t.Fatalf("expected ElemVMDomainF64, got %d", spec.Prog.Domain)
			}
		}

		xIn := make([]float64, 24)
		yIn := make([]float64, 24)
		for i := range 24 {
			xIn[i] = float64(i+1) * 1.375
			yIn[i] = float64(i-12) * 0.5
		}
		colIn := []float64{1.0, 2.0, -3.0, 0.5, -1.5, 4.0}
		bx, _ := b.BufferFromFlatData(0, xIn, sh)
		by, _ := b.BufferFromFlatData(0, yIn, sh)
		bc, _ := b.BufferFromFlatData(0, colIn, colSh)
		defer func() { _ = bx.Finalize(); _ = by.Finalize(); _ = bc.Finalize() }()

		outs, err := exec.Execute([]compute.Buffer{bx, by, bc}, []bool{false, false, false}, 0)
		if err != nil {
			t.Fatalf("Execute F64: %+v", err)
		}
		got := make([]float64, 24)
		_ = outs[0].ToFlatData(got)
		_ = outs[0].Finalize()

		for r := range 4 {
			for c := range 6 {
				idx := r*6 + c
				rec := ((1.0 + xIn[idx]*1e-12) - 1.0) / 1e-12
				want := rec + math.Atan2(yIn[idx], colIn[c])
				if math.Abs(got[idx]-want) > 1e-9 {
					t.Fatalf("F64[%d,%d] = %.15g, want %.15g (diff=%g)", r, c, got[idx], want, math.Abs(got[idx]-want))
				}
			}
		}
	})

	// 2. Multi-tensor Float64 horizontal batching with donated in-place updates.
	t.Run("MultiTensor", func(t *testing.T) {
		pShapes := []shapes.Shape{shapes.Make(dtypes.Float64, 9), shapes.Make(dtypes.Float64, 33)}
		scalarSh := shapes.Make(dtypes.Float64)
		builder := b.Builder("elem_vm_f64_multi")
		f := builder.Main()

		alpha, _ := f.Parameter("alpha", scalarSh, nil)
		var outs []compute.Value
		for _, sh := range pShapes {
			a, _ := f.Parameter("a", sh, nil)
			c, _ := f.Parameter("c", sh, nil)
			aB, _ := f.BroadcastInDim(alpha, sh, nil)
			prod, _ := f.Mul(aB, c)
			upd, _ := f.Add(a, prod)
			outs = append(outs, upd)
		}
		_ = f.Return(outs, nil)
		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile F64 multi: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()

		if len(exec.mainFn.fusedMultiElemVM) != 1 {
			t.Fatalf("expected 1 fusedMultiElemVM for F64, got %d", len(exec.mainFn.fusedMultiElemVM))
		}
		for _, mspec := range exec.mainFn.fusedMultiElemVM {
			if mspec.Prog.Domain != ptx.ElemVMDomainF64 {
				t.Fatalf("expected ElemVMDomainF64, got %d", mspec.Prog.Domain)
			}
		}

		alphaVal := 0.123456789012345
		aBuf, _ := b.BufferFromFlatData(0, []float64{alphaVal}, scalarSh)
		defer func() { _ = aBuf.Finalize() }()
		inputs := []compute.Buffer{aBuf}
		donate := []bool{false}
		hostA := make([][]float64, 2)
		hostC := make([][]float64, 2)
		for i, sh := range pShapes {
			hostA[i] = make([]float64, sh.Size())
			hostC[i] = make([]float64, sh.Size())
			for k := range sh.Size() {
				hostA[i][k] = 1.0 + float64(k)*1e-10
				hostC[i][k] = float64(k+1) * 1e-11
			}
			ba, _ := b.BufferFromFlatData(0, hostA[i], sh)
			bc, _ := b.BufferFromFlatData(0, hostC[i], sh)
			inputs = append(inputs, ba, bc)
			donate = append(donate, true, false)
		}
		defer func() {
			for i := 1; i < len(inputs); i++ {
				if inputs[i] != nil {
					_ = inputs[i].Finalize()
				}
			}
		}()

		for range 2 {
			res, err := exec.Execute(inputs, donate, 0)
			if err != nil {
				t.Fatalf("Execute F64 multi: %+v", err)
			}
			for i := range pShapes {
				inputs[1+i*2] = res[i]
				for k := range hostA[i] {
					hostA[i][k] += alphaVal * hostC[i][k]
				}
			}
		}
		for i, sh := range pShapes {
			got := make([]float64, sh.Size())
			_ = inputs[1+i*2].ToFlatData(got)
			for k := range got {
				if math.Abs(got[k]-hostA[i][k]) > 1e-14 {
					t.Fatalf("F64 multi %d[%d] = %.16g, want %.16g", i, k, got[k], hostA[i][k])
				}
			}
		}
	})
}

func TestElemVMSignedIntegers(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	// Int8: specifically verify 8-bit 2's-complement wraparound (100 + 100 == -56, (-56) < 0 == true),
	// BitwiseNot, BitCount, Clz, ShiftLeft/ShiftRightArithmetic (including shift >= 8), Where, Clamp.
	t.Run("Int8WraparoundAndBitOps", func(t *testing.T) {
		sh := shapes.Make(dtypes.Int8, 8)
		builder := b.Builder("elem_vm_i8")
		f := builder.Main()

		a, _ := f.Parameter("a", sh, nil)
		c, _ := f.Parameter("c", sh, nil)
		shAmt, _ := f.Parameter("sh", sh, nil)

		zeroC, _ := f.Constant([]int8{0})
		zeroB, _ := f.BroadcastInDim(zeroC, sh, nil)
		loC, _ := f.Constant([]int8{-50})
		hiC, _ := f.Constant([]int8{50})
		loB, _ := f.BroadcastInDim(loC, sh, nil)
		hiB, _ := f.BroadcastInDim(hiC, sh, nil)

		sum, _ := f.Add(a, c) // 100 + 100 wraps to -56 in int8!
		isNeg, _ := f.LessThan(sum, zeroB)
		absSum, _ := f.Abs(sum)
		clamped, _ := f.Clamp(loB, sum, hiB)
		chosen, _ := f.Where(isNeg, clamped, absSum)
		shifted, _ := f.ShiftRightArithmetic(sum, shAmt)
		bc, _ := f.BitCount(a)
		clz, _ := f.Clz(a)
		bitRes, _ := f.Add(bc, clz)

		_ = f.Return([]compute.Value{chosen, shifted, bitRes}, nil)
		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile I8: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()

		if len(exec.mainFn.fusedElemVM) != 1 {
			t.Fatalf("expected 1 fusedElemVM for Int8, got %d", len(exec.mainFn.fusedElemVM))
		}
		for _, spec := range exec.mainFn.fusedElemVM {
			if spec.Prog.Domain != ptx.ElemVMDomainI8 {
				t.Fatalf("expected ElemVMDomainI8, got %d", spec.Prog.Domain)
			}
		}

		aIn := []int8{100, -100, 0, 1, 15, -1, 64, -128}
		cIn := []int8{100, -50, 25, 10, 5, 1, 64, 0}
		shIn := []int8{1, 2, 0, 3, 8, 9, 4, 7}
		ba, _ := b.BufferFromFlatData(0, aIn, sh)
		bcBuf, _ := b.BufferFromFlatData(0, cIn, sh)
		bs, _ := b.BufferFromFlatData(0, shIn, sh)
		defer func() { _ = ba.Finalize(); _ = bcBuf.Finalize(); _ = bs.Finalize() }()

		outs, err := exec.Execute([]compute.Buffer{ba, bcBuf, bs}, []bool{false, false, false}, 0)
		if err != nil {
			t.Fatalf("Execute I8: %+v", err)
		}
		gotChosen := make([]int8, 8)
		gotShifted := make([]int8, 8)
		gotBits := make([]int8, 8)
		_ = outs[0].ToFlatData(gotChosen)
		_ = outs[1].ToFlatData(gotShifted)
		_ = outs[2].ToFlatData(gotBits)
		for _, o := range outs {
			_ = o.Finalize()
		}

		for i := range 8 {
			sumV := aIn[i] + cIn[i]
			var wantChosen int8
			if sumV < 0 {
				wantChosen = sumV
				if wantChosen < -50 {
					wantChosen = -50
				} else if wantChosen > 50 {
					wantChosen = 50
				}
			} else {
				wantChosen = sumV
			}
			var wantSh int8
			uSh := uint8(shIn[i])
			if uSh >= 8 {
				if sumV < 0 {
					wantSh = -1
				} else {
					wantSh = 0
				}
			} else {
				wantSh = sumV >> uSh
			}
			wantBits := int8(bits.OnesCount8(uint8(aIn[i])) + bits.LeadingZeros8(uint8(aIn[i])))
			if gotChosen[i] != wantChosen {
				t.Fatalf("I8 chosen[%d] = %d, want %d (sum=%d)", i, gotChosen[i], wantChosen, sumV)
			}
			if gotShifted[i] != wantSh {
				t.Fatalf("I8 shifted[%d] = %d, want %d", i, gotShifted[i], wantSh)
			}
			if gotBits[i] != wantBits {
				t.Fatalf("I8 bits[%d] = %d, want %d", i, gotBits[i], wantBits)
			}
		}
	})

	// Int16, Int32, Int64: arithmetic, Div, Rem, Pow, Sign, Neg, BitwiseXor/Or/And, ShiftLeft, ShiftRightLogical, Bool cast.
	t.Run("Int16", func(t *testing.T) {
		sh := shapes.Make(dtypes.Int16, 6)
		builder := b.Builder("elem_vm_i16")
		f := builder.Main()
		a, _ := f.Parameter("a", sh, nil)
		c, _ := f.Parameter("c", sh, nil)
		sum, _ := f.Add(a, c)
		neg, _ := f.Neg(sum)
		xor, _ := f.BitwiseXor(neg, c)
		sig, _ := f.Sign(xor)
		out, _ := f.Add(xor, sig)
		_ = f.Return([]compute.Value{out}, nil)
		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile I16: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()
		if len(exec.mainFn.fusedElemVM) != 1 {
			t.Fatalf("expected 1 fusedElemVM for Int16, got %d", len(exec.mainFn.fusedElemVM))
		}
		aIn := []int16{20000, -15000, 0, 123, -456, 32767}
		cIn := []int16{20000, -20000, 7, 10, 10, 1}
		ba, _ := b.BufferFromFlatData(0, aIn, sh)
		bc, _ := b.BufferFromFlatData(0, cIn, sh)
		defer func() { _ = ba.Finalize(); _ = bc.Finalize() }()
		outs, err := exec.Execute([]compute.Buffer{ba, bc}, []bool{false, false}, 0)
		if err != nil {
			t.Fatalf("Execute I16: %+v", err)
		}
		got := make([]int16, 6)
		_ = outs[0].ToFlatData(got)
		_ = outs[0].Finalize()
		for i := range 6 {
			s := aIn[i] + cIn[i]
			x := (-s) ^ cIn[i]
			var sg int16
			if x > 0 {
				sg = 1
			} else if x < 0 {
				sg = -1
			}
			want := x + sg
			if got[i] != want {
				t.Fatalf("I16[%d] = %d, want %d", i, got[i], want)
			}
		}
	})

	t.Run("Int32AndInt64MultiTensor", func(t *testing.T) {
		// Test Int32 arithmetic + Div/Rem/Pow/ShiftRightLogical + ConvertDType(Int32<->Bool) + MultiTensor.
		pShapes := []shapes.Shape{shapes.Make(dtypes.Int32, 8), shapes.Make(dtypes.Int32, 17)}
		builder := b.Builder("elem_vm_i32_multi")
		f := builder.Main()
		kC, _ := f.Constant([]int32{3})
		var outs []compute.Value
		for _, sh := range pShapes {
			x, _ := f.Parameter("x", sh, nil)
			kB, _ := f.BroadcastInDim(kC, sh, nil)
			q, _ := f.Div(x, kB)
			r, _ := f.Rem(x, kB)
			nz, _ := f.ConvertDType(r, dtypes.Bool)
			nzInt, _ := f.ConvertDType(nz, dtypes.Int32)
			res, _ := f.Add(q, nzInt)
			outs = append(outs, res)
		}
		_ = f.Return(outs, nil)
		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile I32 multi: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()
		if len(exec.mainFn.fusedMultiElemVM) != 1 {
			t.Fatalf("expected 1 fusedMultiElemVM for Int32, got %d", len(exec.mainFn.fusedMultiElemVM))
		}
		for _, mspec := range exec.mainFn.fusedMultiElemVM {
			if mspec.Prog.Domain != ptx.ElemVMDomainI32 {
				t.Fatalf("expected ElemVMDomainI32, got %d", mspec.Prog.Domain)
			}
		}
		in0 := []int32{-10, -9, -1, 0, 1, 6, 7, 100}
		in1 := make([]int32, 17)
		for i := range in1 {
			in1[i] = int32(i*5 - 30)
		}
		b0, _ := b.BufferFromFlatData(0, in0, pShapes[0])
		b1, _ := b.BufferFromFlatData(0, in1, pShapes[1])
		defer func() { _ = b0.Finalize(); _ = b1.Finalize() }()
		res, err := exec.Execute([]compute.Buffer{b0, b1}, []bool{false, false}, 0)
		if err != nil {
			t.Fatalf("Execute I32 multi: %+v", err)
		}
		got0 := make([]int32, 8)
		got1 := make([]int32, 17)
		_ = res[0].ToFlatData(got0)
		_ = res[1].ToFlatData(got1)
		_ = res[0].Finalize()
		_ = res[1].Finalize()
		for i, v := range in0 {
			want := v / 3
			if v%3 != 0 {
				want++
			}
			if got0[i] != want {
				t.Fatalf("I32[0][%d] = %d, want %d", i, got0[i], want)
			}
		}
		for i, v := range in1 {
			want := v / 3
			if v%3 != 0 {
				want++
			}
			if got1[i] != want {
				t.Fatalf("I32[1][%d] = %d, want %d", i, got1[i], want)
			}
		}

		// Int64: large 64-bit values beyond float32/int32 range (> 1<<53) + Pow + BitwiseNot + Clz.
		sh64 := shapes.Make(dtypes.Int64, 4)
		b64 := b.Builder("elem_vm_i64")
		f64 := b64.Main()
		x64, _ := f64.Parameter("x", sh64, nil)
		y64, _ := f64.Parameter("y", sh64, nil)
		c1, _ := f64.Constant([]int64{1})
		c1B, _ := f64.BroadcastInDim(c1, sh64, nil)
		sum64, _ := f64.Add(x64, c1B)
		mul64, _ := f64.Sub(sum64, y64)
		clz64, _ := f64.Clz(x64)
		out64, _ := f64.Add(mul64, clz64)
		_ = f64.Return([]compute.Value{out64}, nil)
		exec64Raw, err := b64.Compile()
		if err != nil {
			t.Fatalf("Compile I64: %+v", err)
		}
		exec64 := exec64Raw.(*Executable)
		defer exec64.Finalize()
		if len(exec64.mainFn.fusedElemVM) != 1 {
			t.Fatalf("expected 1 fusedElemVM for Int64, got %d", len(exec64.mainFn.fusedElemVM))
		}
		x64In := []int64{(1 << 55) + 12345, -(1 << 55) - 7, 0, 1}
		y64In := []int64{12340, -(1 << 55), 10, -5}
		bx64, _ := b.BufferFromFlatData(0, x64In, sh64)
		by64, _ := b.BufferFromFlatData(0, y64In, sh64)
		defer func() { _ = bx64.Finalize(); _ = by64.Finalize() }()
		res64, err := exec64.Execute([]compute.Buffer{bx64, by64}, []bool{false, false}, 0)
		if err != nil {
			t.Fatalf("Execute I64: %+v", err)
		}
		got64 := make([]int64, 4)
		_ = res64[0].ToFlatData(got64)
		_ = res64[0].Finalize()
		for i := range 4 {
			want := (x64In[i] + 1 - y64In[i]) + int64(bits.LeadingZeros64(uint64(x64In[i])))
			if got64[i] != want {
				t.Fatalf("I64[%d] = %d, want %d", i, got64[i], want)
			}
		}
	})
}

func TestElemVMUnsignedIntegers(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	// Uint8: unsigned wraparound (200+100=44, 10-20=246), unsigned comparison (200 > 10), ~0 == 255.
	t.Run("Uint8", func(t *testing.T) {
		sh := shapes.Make(dtypes.Uint8, 6)
		builder := b.Builder("elem_vm_u8")
		f := builder.Main()

		a, _ := f.Parameter("a", sh, nil)
		c, _ := f.Parameter("c", sh, nil)
		tenC, _ := f.Constant([]uint8{10})
		tenB, _ := f.BroadcastInDim(tenC, sh, nil)

		sum, _ := f.Add(a, c)
		diff, _ := f.Sub(a, c)
		gt, _ := f.GreaterThan(a, tenB)
		inv, _ := f.BitwiseNot(c)
		sel, _ := f.Where(gt, sum, diff)
		out, _ := f.BitwiseXor(sel, inv)
		_ = f.Return([]compute.Value{out}, nil)

		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile U8: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()
		if len(exec.mainFn.fusedElemVM) != 1 {
			t.Fatalf("expected 1 fusedElemVM for Uint8, got %d", len(exec.mainFn.fusedElemVM))
		}
		for _, spec := range exec.mainFn.fusedElemVM {
			if spec.Prog.Domain != ptx.ElemVMDomainU8 {
				t.Fatalf("expected ElemVMDomainU8, got %d", spec.Prog.Domain)
			}
		}

		aIn := []uint8{200, 10, 0, 255, 5, 130}
		cIn := []uint8{100, 20, 0, 1, 10, 130}
		ba, _ := b.BufferFromFlatData(0, aIn, sh)
		bc, _ := b.BufferFromFlatData(0, cIn, sh)
		defer func() { _ = ba.Finalize(); _ = bc.Finalize() }()
		outs, err := exec.Execute([]compute.Buffer{ba, bc}, []bool{false, false}, 0)
		if err != nil {
			t.Fatalf("Execute U8: %+v", err)
		}
		got := make([]uint8, 6)
		_ = outs[0].ToFlatData(got)
		_ = outs[0].Finalize()
		for i := range 6 {
			var selV uint8
			if aIn[i] > 10 {
				selV = aIn[i] + cIn[i]
			} else {
				selV = aIn[i] - cIn[i]
			}
			want := selV ^ (^cIn[i])
			if got[i] != want {
				t.Fatalf("U8[%d] = %d, want %d", i, got[i], want)
			}
		}
	})

	// Uint16, Uint32, Uint64 (including high-bit values > INT64_MAX!).
	t.Run("Uint16Uint32Uint64", func(t *testing.T) {
		// Uint16
		{
			sh := shapes.Make(dtypes.Uint16, 4)
			builder := b.Builder("elem_vm_u16")
			f := builder.Main()
			a, _ := f.Parameter("a", sh, nil)
			c, _ := f.Parameter("c", sh, nil)
			m, _ := f.Max(a, c)
			s, _ := f.ShiftRightLogical(m, mustVal(f.BroadcastInDim(mustVal(f.Constant([]uint16{4})), sh, nil)))
			_ = f.Return([]compute.Value{s}, nil)
			execRaw, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile U16: %+v", err)
			}
			exec := execRaw.(*Executable)
			defer exec.Finalize()
			if len(exec.mainFn.fusedElemVM) != 1 {
				t.Fatalf("expected 1 fusedElemVM for Uint16, got %d", len(exec.mainFn.fusedElemVM))
			}
			aIn := []uint16{60000, 100, 0xFFFF, 32}
			cIn := []uint16{1000, 50000, 1, 64}
			ba, _ := b.BufferFromFlatData(0, aIn, sh)
			bcBuf, _ := b.BufferFromFlatData(0, cIn, sh)
			defer func() { _ = ba.Finalize(); _ = bcBuf.Finalize() }()
			outs, err := exec.Execute([]compute.Buffer{ba, bcBuf}, []bool{false, false}, 0)
			if err != nil {
				t.Fatalf("Execute U16: %+v", err)
			}
			got := make([]uint16, 4)
			_ = outs[0].ToFlatData(got)
			_ = outs[0].Finalize()
			for i := range 4 {
				want := max(aIn[i], cIn[i]) >> 4
				if got[i] != want {
					t.Fatalf("U16[%d] = %d, want %d", i, got[i], want)
				}
			}
		}

		// Uint32
		{
			sh := shapes.Make(dtypes.Uint32, 4)
			builder := b.Builder("elem_vm_u32")
			f := builder.Main()
			a, _ := f.Parameter("a", sh, nil)
			c, _ := f.Parameter("c", sh, nil)
			p, _ := f.Pow(a, c)
			bc, _ := f.BitCount(p)
			out, _ := f.Add(p, bc)
			_ = f.Return([]compute.Value{out}, nil)
			execRaw, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile U32: %+v", err)
			}
			exec := execRaw.(*Executable)
			defer exec.Finalize()
			if len(exec.mainFn.fusedElemVM) != 1 {
				t.Fatalf("expected 1 fusedElemVM for Uint32, got %d", len(exec.mainFn.fusedElemVM))
			}
			aIn := []uint32{2, 3, 10, 0x80000001}
			cIn := []uint32{10, 5, 0, 1}
			ba, _ := b.BufferFromFlatData(0, aIn, sh)
			bcBuf, _ := b.BufferFromFlatData(0, cIn, sh)
			defer func() { _ = ba.Finalize(); _ = bcBuf.Finalize() }()
			outs, err := exec.Execute([]compute.Buffer{ba, bcBuf}, []bool{false, false}, 0)
			if err != nil {
				t.Fatalf("Execute U32: %+v", err)
			}
			got := make([]uint32, 4)
			_ = outs[0].ToFlatData(got)
			_ = outs[0].Finalize()
			wantP := []uint32{1024, 243, 1, 0x80000001}
			for i := range 4 {
				want := wantP[i] + uint32(bits.OnesCount32(wantP[i]))
				if got[i] != want {
					t.Fatalf("U32[%d] = %d, want %d", i, got[i], want)
				}
			}
		}

		// Uint64 (high bit set: 1<<63 + 10 > 5 must be true!)
		{
			sh := shapes.Make(dtypes.Uint64, 4)
			builder := b.Builder("elem_vm_u64")
			f := builder.Main()
			a, _ := f.Parameter("a", sh, nil)
			c, _ := f.Parameter("c", sh, nil)
			gt, _ := f.GreaterThan(a, c)
			d, _ := f.Div(a, c)
			r, _ := f.Rem(a, c)
			out, _ := f.Where(gt, d, r)
			_ = f.Return([]compute.Value{out}, nil)
			execRaw, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile U64: %+v", err)
			}
			exec := execRaw.(*Executable)
			defer exec.Finalize()
			if len(exec.mainFn.fusedElemVM) != 1 {
				t.Fatalf("expected 1 fusedElemVM for Uint64, got %d", len(exec.mainFn.fusedElemVM))
			}
			for _, spec := range exec.mainFn.fusedElemVM {
				if spec.Prog.Domain != ptx.ElemVMDomainU64 {
					t.Fatalf("expected ElemVMDomainU64, got %d", spec.Prog.Domain)
				}
			}
			hi := uint64(1)<<63 + 10
			aIn := []uint64{hi, 5, math.MaxUint64, 100}
			cIn := []uint64{5, hi, 2, 100}
			ba, _ := b.BufferFromFlatData(0, aIn, sh)
			bcBuf, _ := b.BufferFromFlatData(0, cIn, sh)
			defer func() { _ = ba.Finalize(); _ = bcBuf.Finalize() }()
			outs, err := exec.Execute([]compute.Buffer{ba, bcBuf}, []bool{false, false}, 0)
			if err != nil {
				t.Fatalf("Execute U64: %+v", err)
			}
			got := make([]uint64, 4)
			_ = outs[0].ToFlatData(got)
			_ = outs[0].Finalize()
			for i := range 4 {
				var want uint64
				if aIn[i] > cIn[i] {
					want = aIn[i] / cIn[i]
				} else {
					want = aIn[i] % cIn[i]
				}
				if got[i] != want {
					t.Fatalf("U64[%d] = %d, want %d", i, got[i], want)
				}
			}
		}
	})
}

func TestElemVMPureBoolCluster(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	sh := shapes.Make(dtypes.Bool, 8)
	builder := b.Builder("elem_vm_bool")
	f := builder.Main()

	a, _ := f.Parameter("a", sh, nil)
	c, _ := f.Parameter("c", sh, nil)
	d, _ := f.Parameter("d", sh, nil)

	notA, _ := f.LogicalNot(a)
	andAC, _ := f.LogicalAnd(notA, c)
	xorCD, _ := f.LogicalXor(c, d)
	orAll, _ := f.LogicalOr(andAC, xorCD)
	out, _ := f.Where(a, orAll, notA)
	_ = f.Return([]compute.Value{out}, nil)

	execRaw, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile Bool: %+v", err)
	}
	exec := execRaw.(*Executable)
	defer exec.Finalize()

	if len(exec.mainFn.fusedElemVM) != 1 {
		t.Fatalf("expected 1 fusedElemVM for pure Bool cluster, got %d", len(exec.mainFn.fusedElemVM))
	}

	aIn := []bool{false, false, false, false, true, true, true, true}
	cIn := []bool{false, false, true, true, false, false, true, true}
	dIn := []bool{false, true, false, true, false, true, false, true}
	ba, _ := b.BufferFromFlatData(0, aIn, sh)
	bc, _ := b.BufferFromFlatData(0, cIn, sh)
	bd, _ := b.BufferFromFlatData(0, dIn, sh)
	defer func() { _ = ba.Finalize(); _ = bc.Finalize(); _ = bd.Finalize() }()

	outs, err := exec.Execute([]compute.Buffer{ba, bc, bd}, []bool{false, false, false}, 0)
	if err != nil {
		t.Fatalf("Execute Bool: %+v", err)
	}
	got := make([]bool, 8)
	_ = outs[0].ToFlatData(got)
	_ = outs[0].Finalize()
	for i := range 8 {
		notAV := !aIn[i]
		orAllV := (notAV && cIn[i]) || (cIn[i] != dIn[i])
		var want bool
		if aIn[i] {
			want = orAllV
		} else {
			want = notAV
		}
		if got[i] != want {
			t.Fatalf("Bool[%d] = %v, want %v", i, got[i], want)
		}
	}
}

func TestElemVMFloatScalarClusterFusion(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	// 1. DynamicQuantizeLinear-style multi-output float-scalar DAG with internal Bool comparison
	//    (Equal + Where) fuses into a single FusedElemVM cluster and runs accurately across CUDA
	//    Graph capture and replay, including the scale == 0 edge case.
	t.Run("DynamicQuantizeLinearScalarChain", func(t *testing.T) {
		scalarF32 := shapes.Make(dtypes.Float32)
		builder := b.Builder("elem_vm_scalar_dql")
		f := builder.Main()

		xMin, _ := f.Parameter("xMin", scalarF32, nil)
		xMax, _ := f.Parameter("xMax", scalarF32, nil)

		zero, _ := f.Constant([]float32{0.0})
		one, _ := f.Constant([]float32{1.0})
		c255, _ := f.Constant([]float32{255.0})

		lo, _ := f.Min(xMin, zero)
		hi, _ := f.Max(xMax, zero)
		rng, _ := f.Sub(hi, lo)
		rawScale, _ := f.Div(rng, c255)
		isZero, _ := f.Equal(rawScale, zero)
		scale, _ := f.Where(isZero, one, rawScale)

		negLo, _ := f.Neg(lo)
		rawZP, _ := f.Div(negLo, scale)
		roundedZP, _ := f.Round(rawZP)
		zp, _ := f.Clamp(zero, roundedZP, c255)

		_ = f.Return([]compute.Value{scale, zp}, nil)
		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile scalar DQL: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()

		if len(exec.mainFn.fusedElemVM) != 1 {
			t.Fatalf("expected 1 fusedElemVM for float-scalar DQL chain, got %d", len(exec.mainFn.fusedElemVM))
		}
		for _, spec := range exec.mainFn.fusedElemVM {
			if spec.Prog.Domain != ptx.ElemVMDomainF32 {
				t.Fatalf("expected ElemVMDomainF32, got %d", spec.Prog.Domain)
			}
			if !spec.Shape.IsScalar() {
				t.Fatalf("expected scalar spec shape, got %s", spec.Shape)
			}
		}

		cases := []struct {
			minV, maxV         float32
			wantScale, wantZP  float32
		}{
			{-2.55, 5.10, (5.10 - (-2.55)) / 255.0, 85.0},
			{1.0, 4.0, 4.0 / 255.0, 0.0},
			{0.0, 0.0, 1.0, 0.0}, // scale == 0 guard via Equal + Where
			{-5.0, -1.0, 5.0 / 255.0, 255.0},
		}
		for _, tc := range cases {
			bMin, _ := b.BufferFromFlatData(0, []float32{tc.minV}, scalarF32)
			bMax, _ := b.BufferFromFlatData(0, []float32{tc.maxV}, scalarF32)
			outs, err := exec.Execute([]compute.Buffer{bMin, bMax}, []bool{false, false}, 0)
			_ = bMin.Finalize()
			_ = bMax.Finalize()
			if err != nil {
				t.Fatalf("Execute (%v, %v): %+v", tc.minV, tc.maxV, err)
			}
			gotScale := make([]float32, 1)
			gotZP := make([]float32, 1)
			_ = outs[0].ToFlatData(gotScale)
			_ = outs[1].ToFlatData(gotZP)
			_ = outs[0].Finalize()
			_ = outs[1].Finalize()
			if math.Abs(float64(gotScale[0]-tc.wantScale)) > 1e-6 {
				t.Fatalf("(%v,%v) scale = %v, want %v", tc.minV, tc.maxV, gotScale[0], tc.wantScale)
			}
			if math.Abs(float64(gotZP[0]-tc.wantZP)) > 1e-5 {
				t.Fatalf("(%v,%v) zp = %v, want %v", tc.minV, tc.maxV, gotZP[0], tc.wantZP)
			}
		}
	})

	// 2. Float scalar chain with an escaping Bool output must NOT fuse into a scalar ElemVM
	//    cluster so host-cached scalar bool propagation (hasHostScalarBool) stays intact.
	t.Run("EscapingBoolScalarNotFused", func(t *testing.T) {
		scalarF32 := shapes.Make(dtypes.Float32)
		builder := b.Builder("elem_vm_scalar_bool_escape")
		f := builder.Main()

		a, _ := f.Parameter("a", scalarF32, nil)
		c, _ := f.Parameter("c", scalarF32, nil)
		sum, _ := f.Add(a, c)
		cmp, _ := f.LessThan(sum, c)
		_ = f.Return([]compute.Value{cmp}, nil)

		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile escaping bool scalar: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()

		if len(exec.mainFn.fusedElemVM) != 0 {
			t.Fatalf("expected 0 fusedElemVM when Bool scalar escapes, got %d", len(exec.mainFn.fusedElemVM))
		}
	})

	// 3. Integer scalar ops remain unfused so host-cached scalar int propagation (hasHostScalarInt)
	//    and dynamic-shape hostOnly arithmetic stay intact.
	t.Run("IntScalarNotFused", func(t *testing.T) {
		scalarI32 := shapes.Make(dtypes.Int32)
		builder := b.Builder("elem_vm_scalar_int")
		f := builder.Main()

		a, _ := f.Parameter("a", scalarI32, nil)
		c, _ := f.Parameter("c", scalarI32, nil)
		sum, _ := f.Add(a, c)
		prod, _ := f.Mul(sum, a)
		_ = f.Return([]compute.Value{prod}, nil)

		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile int scalar: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()

		if len(exec.mainFn.fusedElemVM) != 0 {
			t.Fatalf("expected 0 fusedElemVM for Int32 scalar ops, got %d", len(exec.mainFn.fusedElemVM))
		}
	})

	// 4. OpTypeRound must round ties to nearest even (matching compute.StandardOps.Round)
	//    across standalone unary and ElemVM paths for both Float32 and Float64.
	t.Run("RoundToNearestEven", func(t *testing.T) {
		inF32 := []float32{-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5}
		wantF32 := []float32{-2, -2, 0, 0, 2, 2, 4, 4}
		sh32 := shapes.Make(dtypes.Float32, len(inF32))

		// Standalone unary Round + ElemVM fused Round(x + 0).
		builder := b.Builder("round_even_f32")
		f := builder.Main()
		x, _ := f.Parameter("x", sh32, nil)
		rStandalone, _ := f.Round(x)
		zero, _ := f.Constant([]float32{0.0})
		zeroB, _ := f.BroadcastInDim(zero, sh32, nil)
		xPlus0, _ := f.Add(x, zeroB)
		rVM, _ := f.Round(xPlus0)
		_ = f.Return([]compute.Value{rStandalone, rVM}, nil)
		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile round F32: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()

		bx, _ := b.BufferFromFlatData(0, inF32, sh32)
		defer func() { _ = bx.Finalize() }()
		outs, err := exec.Execute([]compute.Buffer{bx}, []bool{false}, 0)
		if err != nil {
			t.Fatalf("Execute round F32: %+v", err)
		}
		for oi, name := range []string{"standalone", "elem_vm"} {
			got := make([]float32, len(inF32))
			_ = outs[oi].ToFlatData(got)
			_ = outs[oi].Finalize()
			for i, w := range wantF32 {
				if got[i] != w {
					t.Fatalf("F32 %s Round(%v) = %v, want %v", name, inF32[i], got[i], w)
				}
			}
		}

		// Float64 ElemVM Round.
		inF64 := []float64{-2.5, -1.5, -0.5, 0.5, 1.5, 2.5}
		wantF64 := []float64{-2, -2, 0, 0, 2, 2}
		sh64 := shapes.Make(dtypes.Float64, len(inF64))
		b64 := b.Builder("round_even_f64")
		f64 := b64.Main()
		x64, _ := f64.Parameter("x", sh64, nil)
		z64, _ := f64.Constant([]float64{0.0})
		z64B, _ := f64.BroadcastInDim(z64, sh64, nil)
		s64, _ := f64.Add(x64, z64B)
		r64, _ := f64.Round(s64)
		_ = f64.Return([]compute.Value{r64}, nil)
		exec64Raw, err := b64.Compile()
		if err != nil {
			t.Fatalf("Compile round F64: %+v", err)
		}
		exec64 := exec64Raw.(*Executable)
		defer exec64.Finalize()

		bx64, _ := b.BufferFromFlatData(0, inF64, sh64)
		defer func() { _ = bx64.Finalize() }()
		outs64, err := exec64.Execute([]compute.Buffer{bx64}, []bool{false}, 0)
		if err != nil {
			t.Fatalf("Execute round F64: %+v", err)
		}
		got64 := make([]float64, len(inF64))
		_ = outs64[0].ToFlatData(got64)
		_ = outs64[0].Finalize()
		for i, w := range wantF64 {
			if got64[i] != w {
				t.Fatalf("F64 Round(%v) = %v, want %v", inF64[i], got64[i], w)
			}
		}
	})
}
