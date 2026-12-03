// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"bytes"
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
)

func TestConv1DDepthwiseFastPath(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	type convCase struct {
		name      string
		dt        dtypes.DType
		B, inS, C int
		K         int
		stride    int
		padLow    int
		padHigh   int
		inDil     int
		kDil      int
		kCOI      bool // false => [K, 1, C], true => [C, 1, K]
		tol       float64
	}
	cases := []convCase{
		{"f32_vec4_causal", dtypes.Float32, 3, 19, 32, 4, 1, 0, 0, 1, 1, false, 1e-5},
		{"f32_unaligned_C", dtypes.Float32, 2, 13, 13, 4, 1, 1, 1, 1, 1, false, 1e-5},
		{"f32_kCOI_stride_dil", dtypes.Float32, 2, 11, 16, 3, 2, 2, 1, 1, 2, true, 1e-5},
		{"f32_inDil", dtypes.Float32, 2, 7, 12, 3, 1, 1, 1, 2, 1, false, 1e-5},
		{"f64_vec2", dtypes.Float64, 2, 15, 16, 4, 1, 0, 0, 1, 1, false, 1e-10},
		{"f64_unaligned", dtypes.Float64, 2, 10, 5, 3, 2, 1, 1, 1, 1, true, 1e-10},
		{"f16_vec8", dtypes.Float16, 2, 18, 32, 4, 1, 0, 0, 1, 1, false, 2e-2},
		{"f16_unaligned", dtypes.Float16, 2, 12, 11, 3, 1, 1, 1, 1, 2, false, 2e-2},
		{"bf16_vec8", dtypes.BFloat16, 3, 20, 64, 4, 1, 0, 0, 1, 1, false, 5e-2},
		{"bf16_unaligned_kCOI", dtypes.BFloat16, 2, 14, 13, 4, 2, 1, 2, 1, 1, true, 5e-2},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			inShape := shapes.Make(tc.dt, tc.B, tc.inS, tc.C)
			var kShape shapes.Shape
			axes := compute.ConvolveAxesConfig{
				InputBatch:           0,
				InputSpatial:         []int{1},
				InputChannels:        2,
				KernelInputChannels:  1,
				KernelOutputChannels: 2,
				KernelSpatial:        []int{0},
				OutputBatch:          0,
				OutputSpatial:        []int{1},
				OutputChannels:       2,
			}
			if tc.kCOI {
				kShape = shapes.Make(tc.dt, tc.C, 1, tc.K)
				axes.KernelOutputChannels = 0
				axes.KernelInputChannels = 1
				axes.KernelSpatial = []int{2}
			} else {
				kShape = shapes.Make(tc.dt, tc.K, 1, tc.C)
			}

			inF64 := make([]float64, inShape.Size())
			for i := range inF64 {
				inF64[i] = float64((i*7+3)%19-9) * 0.125
			}
			kF64 := make([]float64, kShape.Size())
			for i := range kF64 {
				kF64[i] = float64((i*5+1)%13-6) * 0.25
			}

			// Compute CPU reference in float64.
			dilIn := (tc.inS-1)*tc.inDil + 1
			effK := (tc.K-1)*tc.kDil + 1
			outS := (dilIn+tc.padLow+tc.padHigh-effK)/tc.stride + 1
			want := make([]float64, tc.B*outS*tc.C)
			for bb := range tc.B {
				for os := range outS {
					for c := range tc.C {
						acc := 0.0
						for k := range tc.K {
							pos := os*tc.stride + k*tc.kDil - tc.padLow
							if pos < 0 || pos >= dilIn || pos%tc.inDil != 0 {
								continue
							}
							ipos := pos / tc.inDil
							iv := inF64[(bb*tc.inS+ipos)*tc.C+c]
							var kv float64
							if tc.kCOI {
								kv = kF64[c*tc.K+k]
							} else {
								kv = kF64[k*tc.C+c]
							}
							acc += iv * kv
						}
						want[(bb*outS+os)*tc.C+c] = acc
					}
				}
			}

			builder := b.Builder("conv1d_dw_" + tc.name)
			mainFn := builder.Main()
			xP, err := mainFn.Parameter("x", inShape, nil)
			if err != nil {
				t.Fatalf("Parameter x: %+v", err)
			}
			wP, err := mainFn.Parameter("w", kShape, nil)
			if err != nil {
				t.Fatalf("Parameter w: %+v", err)
			}
			y, err := mainFn.ConvGeneral(
				xP, wP, axes,
				[]int{tc.stride}, [][2]int{{tc.padLow, tc.padHigh}},
				[]int{tc.inDil}, []int{tc.kDil},
				tc.C, 1,
			)
			if err != nil {
				t.Fatalf("ConvGeneral: %+v", err)
			}
			if err := mainFn.Return([]compute.Value{y}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			exec, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			inBuf := makeTypedFloatBuf(t, b, inShape, inF64)
			defer inBuf.Finalize()
			kBuf := makeTypedFloatBuf(t, b, kShape, kF64)
			defer kBuf.Finalize()

			// Run twice to exercise both first-run capture and CUDA Graph replay.
			for iter := range 2 {
				outs, err := exec.Execute([]compute.Buffer{inBuf, kBuf}, nil, 0)
				if err != nil {
					t.Fatalf("Execute iter %d: %+v", iter, err)
				}
				got := readTypedFloatBuf(t, b, outs[0], tc.dt)
				outs[0].Finalize()
				if len(got) != len(want) {
					t.Fatalf("iter %d: len=%d, want %d", iter, len(got), len(want))
				}
				for i := range want {
					if diff := math.Abs(got[i] - want[i]); diff > tc.tol {
						t.Fatalf("iter %d idx %d: got %g, want %g (diff %g > tol %g)", iter, i, got[i], want[i], diff, tc.tol)
					}
				}
			}
		})
	}
}

func makeTypedFloatBuf(t *testing.T, b *Backend, sh shapes.Shape, vals []float64) compute.Buffer {
	t.Helper()
	var flat any
	switch sh.DType {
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
		t.Fatalf("unsupported float dtype %s", sh.DType)
	}
	buf, err := b.BufferFromFlatData(0, flat, sh)
	if err != nil {
		t.Fatalf("BufferFromFlatData(%s): %+v", sh, err)
	}
	return buf
}

func readTypedFloatBuf(t *testing.T, _ *Backend, buf compute.Buffer, dt dtypes.DType) []float64 {
	t.Helper()
	sh, err := buf.Shape()
	if err != nil {
		t.Fatalf("Shape: %+v", err)
	}
	n := sh.Size()
	out := make([]float64, n)
	switch dt {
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
		t.Fatalf("unsupported float dtype %s", dt)
	}
	return out
}

func TestAxis0GatherFastPaths(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	// Test both Tier 2 (runtime GPU scalar index -> gather_axis0_b<1..16>) and Tier 1 (const host-scalar -> zero-copy view)
	// across all 15 GoMLX dtypes, aligned & unaligned inner sizes, clamping, and multi-row slices.
	for _, dt := range all15DTypes {
		for _, inner := range []int{16, 7} { // 16 => 16B aligned for all dtypes, 7 => unaligned
			t.Run(fmt.Sprintf("%s_inner%d", dt, inner), func(t *testing.T) {
				opShape := shapes.Make(dt, 4, 3, inner)
				raw := fillPatternBytes(opShape, byte(dt+3))
				sliceBytes := 3 * inner * dt.Size()

				// 1. Runtime parameter index (exercises gather_axis0_b<vec> + CUDA Graph replay).
				builder := b.Builder("gather_axis0_rt")
				mainFn := builder.Main()
				opP, err := mainFn.Parameter("op", opShape, nil)
				if err != nil {
					t.Fatalf("Parameter op: %+v", err)
				}
				idxP, err := mainFn.Parameter("idx", shapes.Make(dtypes.Int32), nil)
				if err != nil {
					t.Fatalf("Parameter idx: %+v", err)
				}
				gOut, err := mainFn.Gather(opP, idxP, 0, []int{0, 1}, []int{0}, []int{0}, []int{1, 3, inner}, false)
				if err != nil {
					t.Fatalf("Gather: %+v", err)
				}
				if err := mainFn.Return([]compute.Value{gOut}, nil); err != nil {
					t.Fatalf("Return: %+v", err)
				}
				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				opBuf := uploadRawBytes(t, b, opShape, raw)
				defer opBuf.Finalize()

				for _, idxVal := range []int32{0, 2, 3, -5, 99} {
					idxBuf, err := b.BufferFromFlatData(0, []int32{idxVal}, shapes.Make(dtypes.Int32))
					if err != nil {
						t.Fatalf("idx buf: %+v", err)
					}
					outs, err := exec.Execute([]compute.Buffer{opBuf, idxBuf}, nil, 0)
					idxBuf.Finalize()
					if err != nil {
						t.Fatalf("Execute idx=%d: %+v", idxVal, err)
					}
					got := downloadRawBytes(t, b, outs[0])
					outs[0].Finalize()

					clamped := max(0, min(3, int(idxVal)))
					want := raw[clamped*sliceBytes : (clamped+1)*sliceBytes]
					if !bytes.Equal(got, want) {
						t.Fatalf("runtime gather %s inner=%d idx=%d mismatch", dt, inner, idxVal)
					}
				}

				// 2. Host-cached constant index + multi-row slice (sliceSizes[0]=2, collapsed=nil).
				builder2 := b.Builder("gather_axis0_const_multirow")
				fn2 := builder2.Main()
				opP2, _ := fn2.Parameter("op", opShape, nil)
				cIdx, err := fn2.Constant([]int32{2}, 1) // [1]
				if err != nil {
					t.Fatalf("Constant: %+v", err)
				}
				cIdxScalar, err := fn2.Reshape(cIdx) // scalar () with hostScalarInt=2
				if err != nil {
					t.Fatalf("Reshape: %+v", err)
				}
				gOut2, err := fn2.Gather(opP2, cIdxScalar, 0, []int{0, 1, 2}, nil, []int{0}, []int{2, 3, inner}, false)
				if err != nil {
					t.Fatalf("Gather multirow: %+v", err)
				}
				if err := fn2.Return([]compute.Value{gOut2}, nil); err != nil {
					t.Fatalf("Return: %+v", err)
				}
				exec2, err := builder2.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec2.Finalize()

				outs2, err := exec2.Execute([]compute.Buffer{opBuf}, nil, 0)
				if err != nil {
					t.Fatalf("Execute multirow: %+v", err)
				}
				got2 := downloadRawBytes(t, b, outs2[0])
				outs2[0].Finalize()
				want2 := raw[2*sliceBytes : 4*sliceBytes]
				if !bytes.Equal(got2, want2) {
					t.Fatalf("host-cached multirow gather %s inner=%d mismatch", dt, inner)
				}
			})
		}
	}
}

func TestWhileDonationAndAxis0DynamicUpdateSlice(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	// 1. Axis-0 DynamicUpdateSlice across all 15 dtypes (both runtime and host-scalar start0, plus clamping).
	for _, dt := range all15DTypes {
		t.Run("dus_axis0_"+dt.String(), func(t *testing.T) {
			opShape := shapes.Make(dt, 4, 2, 8)
			updShape := shapes.Make(dt, 1, 2, 8)
			opRaw := fillPatternBytes(opShape, byte(dt+1))
			updRaw := fillPatternBytes(updShape, byte(dt+77))
			sliceBytes := int(updShape.ByteSize())

			builder := b.Builder("dus_axis0_" + dt.String())
			fn := builder.Main()
			opP, _ := fn.Parameter("op", opShape, nil)
			updP, _ := fn.Parameter("upd", updShape, nil)
			s0P, _ := fn.Parameter("s0", shapes.Make(dtypes.Int32), nil)
			z, _ := fn.Constant([]int32{0})
			out, err := fn.DynamicUpdateSlice(opP, updP, []compute.Value{s0P, z, z})
			if err != nil {
				t.Fatalf("DynamicUpdateSlice: %+v", err)
			}
			if err := fn.Return([]compute.Value{out}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			exec, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			for _, s0 := range []int32{0, 2, 3, -3, 10} {
				opBuf := uploadRawBytes(t, b, opShape, opRaw)
				updBuf := uploadRawBytes(t, b, updShape, updRaw)
				s0Buf, _ := b.BufferFromFlatData(0, []int32{s0}, shapes.Make(dtypes.Int32))
				outs, err := exec.Execute([]compute.Buffer{opBuf, updBuf, s0Buf}, []bool{true, false, false}, 0)
				updBuf.Finalize()
				s0Buf.Finalize()
				if err != nil {
					t.Fatalf("Execute s0=%d: %+v", s0, err)
				}
				got := downloadRawBytes(t, b, outs[0])
				outs[0].Finalize()

				want := append([]byte(nil), opRaw...)
				clamped := max(0, min(3, int(s0)))
				copy(want[clamped*sliceBytes:(clamped+1)*sliceBytes], updRaw)
				if !bytes.Equal(got, want) {
					t.Fatalf("DUS %s s0=%d mismatch", dt, s0)
				}
			}
		})
	}

	// 2. While loop with host-scalar bool condition, zero-copy Gather, and donated in-place DynamicUpdateSlice.
	t.Run("while_chunk_scan", func(t *testing.T) {
		const numChunks = 4
		const rows = 8
		const cols = 16
		srcShape := shapes.Make(dtypes.Float32, numChunks, rows, cols)
		stateShape := shapes.Make(dtypes.Float32, rows, cols)

		srcData := make([]float32, srcShape.Size())
		for i := range srcData {
			srcData[i] = float32((i%23)-11) * 0.25
		}

		builder := b.Builder("while_chunk_scan")
		mainFn := builder.Main()
		srcP, _ := mainFn.Parameter("src", srcShape, nil)
		zeroI32, _ := mainFn.Constant([]int32{0})
		oneI32, _ := mainFn.Constant([]int32{1})
		nChunksConst, _ := mainFn.Constant([]int32{numChunks})
		zeroF32, _ := mainFn.Constant([]float32{0})
		initSt, _ := mainFn.BroadcastInDim(zeroF32, stateShape, nil)
		initOut, _ := mainFn.BroadcastInDim(zeroF32, srcShape, nil)

		condFn, err := mainFn.Closure()
		if err != nil {
			t.Fatalf("cond Closure: %+v", err)
		}
		cIdx, _ := condFn.Parameter("idx", shapes.Make(dtypes.Int32), nil)
		_, _ = condFn.Parameter("st", stateShape, nil)
		_, _ = condFn.Parameter("out", srcShape, nil)
		keep, err := condFn.LessThan(cIdx, nChunksConst)
		if err != nil {
			t.Fatalf("LessThan: %+v", err)
		}
		if err := condFn.Return([]compute.Value{keep}, nil); err != nil {
			t.Fatalf("cond Return: %+v", err)
		}

		bodyFn, err := mainFn.Closure()
		if err != nil {
			t.Fatalf("body Closure: %+v", err)
		}
		bIdx, _ := bodyFn.Parameter("idx", shapes.Make(dtypes.Int32), nil)
		bSt, _ := bodyFn.Parameter("st", stateShape, nil)
		bOut, _ := bodyFn.Parameter("out", srcShape, nil)
		expIdx, err := bodyFn.Reshape(bIdx, 1) // mirrors GoMLX graph.Gather's ExpandDims(idx, -1)
		if err != nil {
			t.Fatalf("body Reshape idx: %+v", err)
		}
		chunk, err := bodyFn.Gather(srcP, expIdx, 0, []int{0, 1}, []int{0}, []int{0}, []int{1, rows, cols}, false)
		if err != nil {
			t.Fatalf("body Gather: %+v", err)
		}
		newSt, err := bodyFn.Add(bSt, chunk)
		if err != nil {
			t.Fatalf("body Add: %+v", err)
		}
		expChunk, err := bodyFn.Reshape(newSt, 1, rows, cols)
		if err != nil {
			t.Fatalf("body Reshape: %+v", err)
		}
		newOut, err := bodyFn.DynamicUpdateSlice(bOut, expChunk, []compute.Value{bIdx, zeroI32, zeroI32})
		if err != nil {
			t.Fatalf("body DUS: %+v", err)
		}
		nextIdx, err := bodyFn.Add(bIdx, oneI32)
		if err != nil {
			t.Fatalf("body Add idx: %+v", err)
		}
		if err := bodyFn.Return([]compute.Value{nextIdx, newSt, newOut}, nil); err != nil {
			t.Fatalf("body Return: %+v", err)
		}

		wOuts, err := mainFn.While(condFn, bodyFn, zeroI32, initSt, initOut)
		if err != nil {
			t.Fatalf("While: %+v", err)
		}
		if err := mainFn.Return([]compute.Value{wOuts[1], wOuts[2]}, nil); err != nil {
			t.Fatalf("main Return: %+v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		srcBuf, err := b.BufferFromFlatData(0, srcData, srcShape)
		if err != nil {
			t.Fatalf("BufferFromFlatData: %+v", err)
		}
		defer srcBuf.Finalize()

		outs, err := exec.Execute([]compute.Buffer{srcBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		gotSt := make([]float32, stateShape.Size())
		gotOut := make([]float32, srcShape.Size())
		if err := outs[0].ToFlatData(gotSt); err != nil {
			t.Fatalf("toFlat st: %+v", err)
		}
		if err := outs[1].ToFlatData(gotOut); err != nil {
			t.Fatalf("toFlat out: %+v", err)
		}
		outs[0].Finalize()
		outs[1].Finalize()

		// Verify prefix sums across axis 0.
		acc := make([]float32, rows*cols)
		for c := range numChunks {
			for k := range rows * cols {
				acc[k] += srcData[c*rows*cols+k]
				got := gotOut[c*rows*cols+k]
				if math.Abs(float64(got-acc[k])) > 1e-5 {
					t.Fatalf("out[%d,%d] = %v, want %v", c, k, got, acc[k])
				}
			}
		}
		for k := range rows * cols {
			if math.Abs(float64(gotSt[k]-acc[k])) > 1e-5 {
				t.Fatalf("finalSt[%d] = %v, want %v", k, gotSt[k], acc[k])
			}
		}
	})

	// 3. Aliased init state buffers passed twice to While must not double-donate or corrupt.
	t.Run("while_aliased_init", func(t *testing.T) {
		sh := shapes.Make(dtypes.Float32, 8)
		builder := b.Builder("while_aliased_init")
		mainFn := builder.Main()
		xP, _ := mainFn.Parameter("x", sh, nil)
		oneF, _ := mainFn.Constant([]float32{1})
		oneVec, _ := mainFn.BroadcastInDim(oneF, sh, nil)
		initBuf, _ := mainFn.Add(xP, oneVec) // uniquely owned in outer graph, passed TWICE to While!
		zeroI, _ := mainFn.Constant([]int32{0})
		oneI, _ := mainFn.Constant([]int32{1})
		twoI, _ := mainFn.Constant([]int32{2})

		condFn, _ := mainFn.Closure()
		ci, _ := condFn.Parameter("i", shapes.Make(dtypes.Int32), nil)
		_, _ = condFn.Parameter("a", sh, nil)
		_, _ = condFn.Parameter("b", sh, nil)
		k, _ := condFn.LessThan(ci, twoI)
		_ = condFn.Return([]compute.Value{k}, nil)

		bodyFn, _ := mainFn.Closure()
		bi, _ := bodyFn.Parameter("i", shapes.Make(dtypes.Int32), nil)
		ba, _ := bodyFn.Parameter("a", sh, nil)
		bb, _ := bodyFn.Parameter("b", sh, nil)
		na, _ := bodyFn.Add(ba, oneVec)
		nb, _ := bodyFn.Mul(bb, ba)
		ni, _ := bodyFn.Add(bi, oneI)
		_ = bodyFn.Return([]compute.Value{ni, na, nb}, nil)

		wOuts, err := mainFn.While(condFn, bodyFn, zeroI, initBuf, initBuf)
		if err != nil {
			t.Fatalf("While: %+v", err)
		}
		_ = mainFn.Return([]compute.Value{wOuts[1], wOuts[2]}, nil)
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		inData := []float32{1, 2, 3, 4, 5, 6, 7, 8}
		xBuf, _ := b.BufferFromFlatData(0, inData, sh)
		defer xBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{xBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		gotA := make([]float32, 8)
		gotB := make([]float32, 8)
		_ = outs[0].ToFlatData(gotA)
		_ = outs[1].ToFlatData(gotB)
		outs[0].Finalize()
		outs[1].Finalize()
		for i := range 8 {
			a0 := inData[i] + 1 // init
			// iter 0: a1 = a0+1, b1 = a0*a0
			// iter 1: a2 = a1+1, b2 = b1*a1 = a0*a0*(a0+1)
			wantA := a0 + 2
			wantB := a0 * a0 * (a0 + 1)
			if gotA[i] != wantA || gotB[i] != wantB {
				t.Fatalf("idx %d: got (%v, %v), want (%v, %v)", i, gotA[i], gotB[i], wantA, wantB)
			}
		}
	})
}

func TestConvertDTypeVectorizedAndFP32Path(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	pairs := [][2]dtypes.DType{
		{dtypes.BFloat16, dtypes.Float32},
		{dtypes.Float32, dtypes.BFloat16},
		{dtypes.Float16, dtypes.Float32},
		{dtypes.Float32, dtypes.Float16},
		{dtypes.BFloat16, dtypes.Float16},
		{dtypes.Float16, dtypes.BFloat16},
		{dtypes.Int32, dtypes.Float32},
		{dtypes.Float32, dtypes.Int32},
		{dtypes.Int16, dtypes.BFloat16},
		{dtypes.BFloat16, dtypes.Int16},
		{dtypes.Bool, dtypes.Float32},
		{dtypes.Float32, dtypes.Bool},
		{dtypes.Float64, dtypes.Float32},
		{dtypes.Float32, dtypes.Float64},
	}

	for _, pair := range pairs {
		srcDT, dstDT := pair[0], pair[1]
		for _, n := range []int{64, 13} { // 64 => vec8 aligned, 13 => scalar FP32/general path
			t.Run(fmt.Sprintf("%s_to_%s_n%d", srcDT, dstDT, n), func(t *testing.T) {
				srcShape := shapes.Make(srcDT, n)
				builder := b.Builder("convert_test")
				fn := builder.Main()
				xP, _ := fn.Parameter("x", srcShape, nil)
				y, err := fn.ConvertDType(xP, dstDT)
				if err != nil {
					t.Fatalf("ConvertDType: %+v", err)
				}
				_ = fn.Return([]compute.Value{y}, nil)
				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				vals := make([]float64, n)
				for i := range n {
					vals[i] = float64((i%17)-8) * 0.5
				}
				srcBuf := makeAnyNumericBuf(t, b, srcShape, vals)
				defer srcBuf.Finalize()

				outs, err := exec.Execute([]compute.Buffer{srcBuf}, nil, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				got := readAnyNumericBuf(t, b, outs[0], dstDT)
				outs[0].Finalize()

				// Roundtrip reference through srcDT then dstDT.
				for i := range n {
					want := castThroughDType(castThroughDType(vals[i], srcDT), dstDT)
					if math.Abs(got[i]-want) > 1e-3 {
						t.Fatalf("idx %d: got %v, want %v (orig %v)", i, got[i], want, vals[i])
					}
				}
			})
		}
	}
}

func castThroughDType(v float64, dt dtypes.DType) float64 {
	switch dt {
	case dtypes.Bool:
		if v != 0 {
			return 1
		}
		return 0
	case dtypes.Int16:
		return float64(int16(v))
	case dtypes.Int32:
		return float64(int32(v))
	case dtypes.Float16:
		return float64(float16.FromFloat32(float32(v)).Float32())
	case dtypes.BFloat16:
		return float64(bfloat16.FromFloat32(float32(v)).Float32())
	case dtypes.Float32:
		return float64(float32(v))
	case dtypes.Float64:
		return v
	default:
		return v
	}
}

func makeAnyNumericBuf(t *testing.T, b *Backend, sh shapes.Shape, vals []float64) compute.Buffer {
	t.Helper()
	var flat any
	switch sh.DType {
	case dtypes.Bool:
		s := make([]bool, len(vals))
		for i, v := range vals {
			s[i] = v != 0
		}
		flat = s
	case dtypes.Int16:
		s := make([]int16, len(vals))
		for i, v := range vals {
			s[i] = int16(v)
		}
		flat = s
	case dtypes.Int32:
		s := make([]int32, len(vals))
		for i, v := range vals {
			s[i] = int32(v)
		}
		flat = s
	default:
		return makeTypedFloatBuf(t, b, sh, vals)
	}
	buf, err := b.BufferFromFlatData(0, flat, sh)
	if err != nil {
		t.Fatalf("BufferFromFlatData: %+v", err)
	}
	return buf
}

func readAnyNumericBuf(t *testing.T, b *Backend, buf compute.Buffer, dt dtypes.DType) []float64 {
	t.Helper()
	sh, _ := buf.Shape()
	n := sh.Size()
	out := make([]float64, n)
	switch dt {
	case dtypes.Bool:
		s := make([]bool, n)
		_ = buf.ToFlatData(s)
		for i, v := range s {
			if v {
				out[i] = 1
			}
		}
		return out
	case dtypes.Int16:
		s := make([]int16, n)
		_ = buf.ToFlatData(s)
		for i, v := range s {
			out[i] = float64(v)
		}
		return out
	case dtypes.Int32:
		s := make([]int32, n)
		_ = buf.ToFlatData(s)
		for i, v := range s {
			out[i] = float64(v)
		}
		return out
	default:
		return readTypedFloatBuf(t, b, buf, dt)
	}
}

func TestPadVectorizedAndCollapsed(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	// 1. All 15 dtypes with aligned trailing unpadded axis (exercises pad_vec16_b<1|2|4|8> and pad_b16)
	//    plus unaligned trailing axis (exercises 32-bit pad_b<1|2|4|8|16>).
	for _, dt := range all15DTypes {
		for _, inner := range []int{16, 5} {
			t.Run(fmt.Sprintf("%s_inner%d", dt, inner), func(t *testing.T) {
				inShape := shapes.Make(dt, 2, 3, 5, inner)
				axesCfg := []compute.PadAxis{
					{},
					{},
					{Start: 1, End: 2, Interior: 0},
					{},
				}
				outShape := shapes.Make(dt, 2, 3, 8, inner)

				inRaw := fillPatternBytes(inShape, byte(dt+11))
				fillRaw := fillPatternBytes(shapes.Make(dt), byte(dt+99))
				eb := dt.Size()

				builder := b.Builder("pad_vec_" + dt.String())
				fn := builder.Main()
				inP, _ := fn.Parameter("in", inShape, nil)
				fillP, _ := fn.Parameter("fill", shapes.Make(dt), nil)
				out, err := fn.Pad(inP, fillP, axesCfg...)
				if err != nil {
					t.Fatalf("Pad: %+v", err)
				}
				_ = fn.Return([]compute.Value{out}, nil)
				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				inBuf := uploadRawBytes(t, b, inShape, inRaw)
				defer inBuf.Finalize()
				fillBuf := uploadRawBytes(t, b, shapes.Make(dt), fillRaw)
				defer fillBuf.Finalize()

				for iter := range 2 {
					outs, err := exec.Execute([]compute.Buffer{inBuf, fillBuf}, nil, 0)
					if err != nil {
						t.Fatalf("Execute iter %d: %+v", iter, err)
					}
					got := downloadRawBytes(t, b, outs[0])
					outs[0].Finalize()

					want := make([]byte, outShape.ByteSize())
					for outer := range 6 {
						for s := range 8 {
							for c := range inner {
								dstOff := ((outer*8 + s)*inner + c) * eb
								if s >= 1 && s < 6 {
									srcOff := ((outer*5 + (s - 1))*inner + c) * eb
									copy(want[dstOff:dstOff+eb], inRaw[srcOff:srcOff+eb])
								} else {
									copy(want[dstOff:dstOff+eb], fillRaw)
								}
							}
						}
					}
					if !bytes.Equal(got, want) {
						t.Fatalf("pad %s inner=%d iter=%d mismatch", dt, inner, iter)
					}
				}
			})
		}
	}

	// 2. Interior padding + negative cropping on Float32.
	t.Run("interior_and_negative_crop", func(t *testing.T) {
		inShape := shapes.Make(dtypes.Float32, 4, 16)
		inData := make([]float32, inShape.Size())
		for i := range inData {
			inData[i] = float32(i + 1)
		}
		axesCfg := []compute.PadAxis{
			{Start: -1, End: 1, Interior: 1}, // effective len = (4-1)*2+1 -1 +1 = 7 -> in idx 0 at pos -1 (cropped), 1 at pos 1, 2 at pos 3, 3 at pos 5
			{},
		}
		builder := b.Builder("pad_interior_crop")
		fn := builder.Main()
		inP, _ := fn.Parameter("in", inShape, nil)
		fillP, _ := fn.Parameter("fill", shapes.Make(dtypes.Float32), nil)
		out, err := fn.Pad(inP, fillP, axesCfg...)
		if err != nil {
			t.Fatalf("Pad: %+v", err)
		}
		_ = fn.Return([]compute.Value{out}, nil)
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		inBuf, _ := b.BufferFromFlatData(0, inData, inShape)
		defer inBuf.Finalize()
		fillBuf, _ := b.BufferFromFlatData(0, []float32{-7.5}, shapes.Make(dtypes.Float32))
		defer fillBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{inBuf, fillBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		got := make([]float32, 7*16)
		if err := outs[0].ToFlatData(got); err != nil {
			t.Fatalf("ToFlatData: %+v", err)
		}
		outs[0].Finalize()
		for r := range 7 {
			for c := range 16 {
				shifted := r - (-1) // r + 1
				var want float32 = -7.5
				if shifted >= 0 && shifted%2 == 0 && shifted/2 < 4 {
					want = inData[(shifted/2)*16+c]
				}
				if got[r*16+c] != want {
					t.Fatalf("(%d,%d): got %v, want %v", r, c, got[r*16+c], want)
				}
			}
		}
	})
}
