// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func TestTransposeTiledAllByteWidthsAndLayouts(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	type layoutCase struct {
		name string
		dims []int
		perm []int
	}
	layouts := []layoutCase{
		{name: "2d_odd", dims: []int{37, 53}, perm: []int{1, 0}},
		{name: "2d_mult32", dims: []int{64, 96}, perm: []int{1, 0}},
		{name: "nchw_to_nhwc_56x56", dims: []int{3, 48, 56, 56}, perm: []int{0, 2, 3, 1}},
		{name: "nhwc_to_nchw_7x7", dims: []int{4, 7, 7, 65}, perm: []int{0, 3, 1, 2}},
		{name: "bhsd_mat_transpose", dims: []int{2, 3, 19, 35}, perm: []int{0, 1, 3, 2}},
		{name: "with_unit_axes", dims: []int{1, 13, 1, 29, 1}, perm: []int{0, 3, 2, 1, 4}},
		{name: "identity_ignoring_ones", dims: []int{4, 1, 17, 1}, perm: []int{0, 2, 1, 3}},
	}

	// Verify matchBatched2DTranspose matcher directly on all cases.
	for _, lc := range layouts {
		_, _, _, ok := matchBatched2DTranspose(lc.dims, lc.perm)
		wantOK := lc.name != "identity_ignoring_ones"
		if ok != wantOK {
			t.Fatalf("matchBatched2DTranspose(%s): got ok=%v, want %v", lc.name, ok, wantOK)
		}
	}

	// Verify correctness across all 5 element byte widths (b1, b2, b4, b8, b16) and CUDA Graph replay.
	testDTypes := []dtypes.DType{
		dtypes.Uint8,      // b1
		dtypes.Uint16,     // b2
		dtypes.Uint32,     // b4
		dtypes.Uint64,     // b8
		dtypes.Complex128, // b16
	}

	refTransposeIdx := func(inDims, outDims, perm []int, outLinear int) int {
		rank := len(outDims)
		var outCoords [8]int
		rem := outLinear
		for d := rank - 1; d >= 0; d-- {
			outCoords[d] = rem % outDims[d]
			rem /= outDims[d]
		}
		var inCoords [8]int
		for d := range rank {
			inCoords[perm[d]] = outCoords[d]
		}
		inIdx := 0
		for d := range rank {
			inIdx = inIdx*inDims[d] + inCoords[d]
		}
		return inIdx
	}

	for _, dt := range testDTypes {
		for _, lc := range layouts {
			t.Run(fmt.Sprintf("%s/%s", dt, lc.name), func(t *testing.T) {
				inShape := shapes.Make(dt, lc.dims...)
				outDims := make([]int, len(lc.perm))
				for i, p := range lc.perm {
					outDims[i] = lc.dims[p]
				}
				n := inShape.Size()

				// Build a 2-op graph (Transpose + Transpose back? No, Transpose + Reverse/Transpose)
				// using 2 Transposes? Use Transpose(x, perm) directly and verify eager + graph via a 2-output graph.
				bldr := b.Builder("tr_" + lc.name)
				fn := bldr.Main()
				px, _ := fn.Parameter("x", inShape, nil)
				y1, err := fn.Transpose(px, lc.perm...)
				if err != nil {
					t.Fatalf("Transpose: %+v", err)
				}
				// Add a second Transpose (inverse perm) so liveGPUOps >= 2 triggers CUDA Graph capture + replay.
				invPerm := make([]int, len(lc.perm))
				for i, p := range lc.perm {
					invPerm[p] = i
				}
				y2, err := fn.Transpose(y1, invPerm...)
				if err != nil {
					t.Fatalf("Transpose inv: %+v", err)
				}
				_ = fn.Return([]compute.Value{y1, y2}, nil)
				exec, err := bldr.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				runCheck := func(flatIn any, allocOut func() any, verify func(inData, got1, got2 any)) {
					bx, err := b.BufferFromFlatData(0, flatIn, inShape)
					if err != nil {
						t.Fatalf("BufferFromFlatData: %+v", err)
					}
					defer bx.Finalize()
					outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
					if err != nil {
						t.Fatalf("Execute 1: %+v", err)
					}
					outs[0].Finalize()
					outs[1].Finalize()
					// Second call exercises CUDA Graph replay.
					outs, err = exec.Execute([]compute.Buffer{bx}, nil, 0)
					if err != nil {
						t.Fatalf("Execute 2: %+v", err)
					}
					defer outs[0].Finalize()
					defer outs[1].Finalize()
					g1 := allocOut()
					g2 := allocOut()
					if err := outs[0].ToFlatData(g1); err != nil {
						t.Fatalf("ToFlatData 0: %+v", err)
					}
					if err := outs[1].ToFlatData(g2); err != nil {
						t.Fatalf("ToFlatData 1: %+v", err)
					}
					verify(flatIn, g1, g2)
				}

				switch dt {
				case dtypes.Uint8:
					in := make([]uint8, n)
					for i := range in {
						in[i] = uint8((i*7 + 3) & 0xFF)
					}
					runCheck(in, func() any { return make([]uint8, n) }, func(a, b1, b2 any) {
						sIn, g1, g2 := a.([]uint8), b1.([]uint8), b2.([]uint8)
						for i := range n {
							want := sIn[refTransposeIdx(lc.dims, outDims, lc.perm, i)]
							if g1[i] != want {
								t.Fatalf("y1[%d]=%d want %d", i, g1[i], want)
							}
							if g2[i] != sIn[i] {
								t.Fatalf("y2[%d]=%d want %d", i, g2[i], sIn[i])
							}
						}
					})
				case dtypes.Uint16:
					in := make([]uint16, n)
					for i := range in {
						in[i] = uint16((i*13 + 5) & 0xFFFF)
					}
					runCheck(in, func() any { return make([]uint16, n) }, func(a, b1, b2 any) {
						sIn, g1, g2 := a.([]uint16), b1.([]uint16), b2.([]uint16)
						for i := range n {
							want := sIn[refTransposeIdx(lc.dims, outDims, lc.perm, i)]
							if g1[i] != want {
								t.Fatalf("y1[%d]=%d want %d", i, g1[i], want)
							}
							if g2[i] != sIn[i] {
								t.Fatalf("y2[%d]=%d want %d", i, g2[i], sIn[i])
							}
						}
					})
				case dtypes.Uint32:
					in := make([]uint32, n)
					for i := range in {
						in[i] = uint32(i*31 + 17)
					}
					runCheck(in, func() any { return make([]uint32, n) }, func(a, b1, b2 any) {
						sIn, g1, g2 := a.([]uint32), b1.([]uint32), b2.([]uint32)
						for i := range n {
							want := sIn[refTransposeIdx(lc.dims, outDims, lc.perm, i)]
							if g1[i] != want {
								t.Fatalf("y1[%d]=%d want %d", i, g1[i], want)
							}
							if g2[i] != sIn[i] {
								t.Fatalf("y2[%d]=%d want %d", i, g2[i], sIn[i])
							}
						}
					})
				case dtypes.Uint64:
					in := make([]uint64, n)
					for i := range in {
						in[i] = uint64(i)*1000003 + 7
					}
					runCheck(in, func() any { return make([]uint64, n) }, func(a, b1, b2 any) {
						sIn, g1, g2 := a.([]uint64), b1.([]uint64), b2.([]uint64)
						for i := range n {
							want := sIn[refTransposeIdx(lc.dims, outDims, lc.perm, i)]
							if g1[i] != want {
								t.Fatalf("y1[%d]=%d want %d", i, g1[i], want)
							}
							if g2[i] != sIn[i] {
								t.Fatalf("y2[%d]=%d want %d", i, g2[i], sIn[i])
							}
						}
					})
				case dtypes.Complex128:
					in := make([]complex128, n)
					for i := range in {
						in[i] = complex(float64(i), float64(-i*3-1))
					}
					runCheck(in, func() any { return make([]complex128, n) }, func(a, b1, b2 any) {
						sIn, g1, g2 := a.([]complex128), b1.([]complex128), b2.([]complex128)
						for i := range n {
							want := sIn[refTransposeIdx(lc.dims, outDims, lc.perm, i)]
							if g1[i] != want {
								t.Fatalf("y1[%d]=%v want %v", i, g1[i], want)
							}
							if g2[i] != sIn[i] {
								t.Fatalf("y2[%d]=%v want %v", i, g2[i], sIn[i])
							}
						}
					})
				}
			})
		}
	}
}
