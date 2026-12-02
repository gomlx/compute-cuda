// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"bytes"
	"fmt"
	"runtime"
	"testing"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

var all15DTypes = []dtypes.DType{
	dtypes.Bool,
	dtypes.Int8,
	dtypes.Uint8,
	dtypes.Int16,
	dtypes.Uint16,
	dtypes.Float16,
	dtypes.BFloat16,
	dtypes.Int32,
	dtypes.Uint32,
	dtypes.Float32,
	dtypes.Int64,
	dtypes.Uint64,
	dtypes.Float64,
	dtypes.Complex64,
	dtypes.Complex128,
}

// fillPatternBytes returns deterministic non-trivial raw bytes for a buffer of shape sh.
func fillPatternBytes(sh shapes.Shape, seed byte) []byte {
	n := int(sh.ByteSize())
	out := make([]byte, n)
	if sh.DType == dtypes.Bool {
		for i := range n {
			out[i] = byte((i + int(seed)) & 1)
		}
		return out
	}
	for i := range n {
		out[i] = byte((i*31 + int(seed)*17 + 5) & 0xFF)
	}
	return out
}

// uploadRawBytes creates a device Buffer of shape sh containing exact raw bytes.
func uploadRawBytes(t *testing.T, b *Backend, sh shapes.Shape, raw []byte) *Buffer {
	t.Helper()
	if int64(len(raw)) != sh.ByteSize() {
		t.Fatalf("uploadRawBytes(%s): len(raw)=%d, want %d", sh, len(raw), sh.ByteSize())
	}
	var buf *Buffer
	err := b.devCtx.WithContext(func() error {
		var allocErr error
		copyStream := b.devCtx.CopyStream()
		buf, allocErr = b.newDeviceBufferOnStreamInContextLocked(0, sh, copyStream)
		if allocErr != nil {
			return allocErr
		}
		if len(raw) == 0 {
			return nil
		}
		dstPtr, pErr := buf.devicePtrLocked()
		if pErr != nil {
			_ = buf.finalizeOnStreamInContextLocked(copyStream)
			return pErr
		}
		if cErr := b.api.MemcpyHtoDAsync(dstPtr, unsafe.Pointer(unsafe.SliceData(raw)), uintptr(len(raw)), copyStream); cErr != nil {
			_ = buf.finalizeOnStreamInContextLocked(copyStream)
			return cErr
		}
		return b.api.StreamSynchronize(copyStream)
	})
	runtime.KeepAlive(raw)
	if err != nil {
		t.Fatalf("uploadRawBytes(%s): %+v", sh, err)
	}
	buf.promoteToTrackedLocked()
	return buf
}

// downloadRawBytes copies raw bytes back from a device Buffer.
func downloadRawBytes(t *testing.T, b *Backend, buf compute.Buffer) []byte {
	t.Helper()
	cb := buf.(*Buffer)
	n := cb.shape.ByteSize()
	out := make([]byte, n)
	if n == 0 {
		return out
	}
	err := b.devCtx.WithContext(func() error {
		srcPtr, pErr := cb.devicePtrLocked()
		if pErr != nil {
			return pErr
		}
		if cErr := b.api.MemcpyDtoHAsync(unsafe.Pointer(unsafe.SliceData(out)), srcPtr, uintptr(n), b.devCtx.CopyStream()); cErr != nil {
			return cErr
		}
		return b.api.StreamSynchronize(b.devCtx.CopyStream())
	})
	runtime.KeepAlive(out)
	if err != nil {
		t.Fatalf("downloadRawBytes(%s): %+v", cb.shape, err)
	}
	return out
}

// refConcatBytes computes byte-exact reference Concatenate along axis.
func refConcatBytes(inputs [][]byte, inShapes []shapes.Shape, axis int) []byte {
	elemBytes := inShapes[0].DType.Size()
	rank := inShapes[0].Rank()
	outer := 1
	for d := range axis {
		outer *= inShapes[0].Dimensions[d]
	}
	inner := 1
	for d := axis + 1; d < rank; d++ {
		inner *= inShapes[0].Dimensions[d]
	}
	outAxisDim := 0
	for _, s := range inShapes {
		outAxisDim += s.Dimensions[axis]
	}
	outRowBytes := outAxisDim * inner * elemBytes
	out := make([]byte, outer*outRowBytes)
	for row := range outer {
		colOff := 0
		for k, s := range inShapes {
			wBytes := s.Dimensions[axis] * inner * elemBytes
			if wBytes == 0 {
				continue
			}
			srcOff := row * wBytes
			dstOff := row*outRowBytes + colOff
			copy(out[dstOff:dstOff+wBytes], inputs[k][srcOff:srcOff+wBytes])
			colOff += wBytes
		}
	}
	return out
}

// refSliceBytes computes byte-exact reference single-axis unit-stride Slice.
func refSliceBytes(src []byte, srcShape shapes.Shape, axis, start, limit int) []byte {
	elemBytes := srcShape.DType.Size()
	rank := srcShape.Rank()
	outer := 1
	for d := range axis {
		outer *= srcShape.Dimensions[d]
	}
	inner := 1
	for d := axis + 1; d < rank; d++ {
		inner *= srcShape.Dimensions[d]
	}
	srcRowBytes := srcShape.Dimensions[axis] * inner * elemBytes
	startBytes := start * inner * elemBytes
	wBytes := (limit - start) * inner * elemBytes
	out := make([]byte, outer*wBytes)
	for row := range outer {
		srcOff := row*srcRowBytes + startBytes
		dstOff := row * wBytes
		copy(out[dstOff:dstOff+wBytes], src[srcOff:srcOff+wBytes])
	}
	return out
}

func TestConcatMultiAllDTypesAndShapes(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	type concatCase struct {
		name  string
		axis  int
		dims  [][]int
	}
	cases := []concatCase{
		{
			name: "last_axis_unaligned",
			axis: 1,
			dims: [][]int{{5, 1}, {5, 3}, {5, 2}, {5, 5}},
		},
		{
			name: "last_axis_vec16_aligned",
			axis: 1,
			dims: [][]int{{4, 16}, {4, 32}, {4, 16}},
		},
		{
			name: "middle_axis",
			axis: 1,
			dims: [][]int{{3, 2, 5}, {3, 4, 5}, {3, 1, 5}},
		},
		{
			name: "leading_axis_outer1",
			axis: 0,
			dims: [][]int{{2, 7}, {3, 7}, {1, 7}},
		},
	}

	for _, dt := range all15DTypes {
		for _, tc := range cases {
			t.Run(fmt.Sprintf("%s/%s", dt, tc.name), func(t *testing.T) {
				builder := b.Builder("concat_" + dt.String() + "_" + tc.name)
				f := builder.Main()

				inShapes := make([]shapes.Shape, len(tc.dims))
				inVals := make([]compute.Value, len(tc.dims))
				rawInputs := make([][]byte, len(tc.dims))
				bufInputs := make([]compute.Buffer, len(tc.dims))
				for i, d := range tc.dims {
					sh := shapes.Make(dt, d...)
					inShapes[i] = sh
					v, err := f.Parameter(fmt.Sprintf("x%d", i), sh, nil)
					if err != nil {
						t.Fatalf("Parameter: %+v", err)
					}
					inVals[i] = v
					raw := fillPatternBytes(sh, byte(i+1))
					rawInputs[i] = raw
					buf := uploadRawBytes(t, b, sh, raw)
					defer buf.Finalize()
					bufInputs[i] = buf
				}
				outVal, err := f.Concatenate(tc.axis, inVals...)
				if err != nil {
					t.Fatalf("Concatenate: %+v", err)
				}
				if err := f.Return([]compute.Value{outVal}, nil); err != nil {
					t.Fatalf("Return: %+v", err)
				}
				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				outs, err := exec.Execute(bufInputs, nil, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				defer outs[0].Finalize()

				got := downloadRawBytes(t, b, outs[0])
				want := refConcatBytes(rawInputs, inShapes, tc.axis)
				if !bytes.Equal(got, want) {
					t.Fatalf("Concatenate(%s, %s) byte mismatch (len=%d)", dt, tc.name, len(got))
				}
			})
		}
	}
}

func TestConcatMultiChunkingAndEmpty(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	// 30 inputs (> 24 chunk limit), including one empty [4, 0] operand in the middle.
	testDTypes := []dtypes.DType{dtypes.Uint8, dtypes.Float16, dtypes.Float32, dtypes.Complex128}
	for _, dt := range testDTypes {
		t.Run(dt.String(), func(t *testing.T) {
			builder := b.Builder("concat_chunk_" + dt.String())
			f := builder.Main()

			const nInputs = 30
			inShapes := make([]shapes.Shape, nInputs)
			inVals := make([]compute.Value, nInputs)
			rawInputs := make([][]byte, nInputs)
			bufInputs := make([]compute.Buffer, nInputs)
			for i := range nInputs {
				w := (i % 4) + 1
				if i == 12 {
					w = 0 // empty operand
				}
				sh := shapes.Make(dt, 4, w)
				inShapes[i] = sh
				v, err := f.Parameter(fmt.Sprintf("x%d", i), sh, nil)
				if err != nil {
					t.Fatalf("Parameter: %+v", err)
				}
				inVals[i] = v
				raw := fillPatternBytes(sh, byte(i+3))
				rawInputs[i] = raw
				buf := uploadRawBytes(t, b, sh, raw)
				defer buf.Finalize()
				bufInputs[i] = buf
			}
			outVal, err := f.Concatenate(1, inVals...)
			if err != nil {
				t.Fatalf("Concatenate: %+v", err)
			}
			if err := f.Return([]compute.Value{outVal}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			exec, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			outs, err := exec.Execute(bufInputs, nil, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			defer outs[0].Finalize()

			got := downloadRawBytes(t, b, outs[0])
			want := refConcatBytes(rawInputs, inShapes, 1)
			if !bytes.Equal(got, want) {
				t.Fatalf("Concatenate chunked(%s) byte mismatch (len=%d)", dt, len(got))
			}
		})
	}
}

func TestConcatMultiDynamicShape(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	builder := b.Builder("concat_dyn")
	f := builder.Main()
	s0 := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 3}, []string{"B", ""})
	s1 := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 5}, []string{"B", ""})
	s2 := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2}, []string{"B", ""})
	p0, err := f.Parameter("p0", s0, nil)
	if err != nil {
		t.Fatalf("Parameter p0: %+v", err)
	}
	p1, err := f.Parameter("p1", s1, nil)
	if err != nil {
		t.Fatalf("Parameter p1: %+v", err)
	}
	p2, err := f.Parameter("p2", s2, nil)
	if err != nil {
		t.Fatalf("Parameter p2: %+v", err)
	}
	outVal, err := f.Concatenate(1, p0, p1, p2)
	if err != nil {
		t.Fatalf("Concatenate: %+v", err)
	}
	if err := f.Return([]compute.Value{outVal}, nil); err != nil {
		t.Fatalf("Return: %+v", err)
	}
	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	defer exec.Finalize()

	for _, batch := range []int{1, 7, 33} {
		shs := []shapes.Shape{
			shapes.Make(dtypes.Float32, batch, 3),
			shapes.Make(dtypes.Float32, batch, 5),
			shapes.Make(dtypes.Float32, batch, 2),
		}
		raws := make([][]byte, 3)
		bufs := make([]compute.Buffer, 3)
		for i, sh := range shs {
			raws[i] = fillPatternBytes(sh, byte(batch+i))
			buf := uploadRawBytes(t, b, sh, raws[i])
			defer buf.Finalize()
			bufs[i] = buf
		}
		outs, err := exec.Execute(bufs, nil, 0)
		if err != nil {
			t.Fatalf("Execute(B=%d): %+v", batch, err)
		}
		got := downloadRawBytes(t, b, outs[0])
		_ = outs[0].Finalize()
		want := refConcatBytes(raws, shs, 1)
		if !bytes.Equal(got, want) {
			t.Fatalf("Dynamic Concatenate(B=%d) mismatch", batch)
		}
	}
}

func TestFuseSiblingSlicesAllDTypesAndPatterns(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	type sliceRange struct {
		start, limit int
	}
	type sliceCase struct {
		name   string
		dims   []int
		axis   int
		ranges []sliceRange
	}
	cases := []sliceCase{
		{
			name:   "partition_unaligned",
			dims:   []int{5, 11},
			axis:   1,
			ranges: []sliceRange{{0, 1}, {1, 4}, {4, 7}, {7, 11}},
		},
		{
			name:   "partition_vec16_aligned",
			dims:   []int{4, 48},
			axis:   1,
			ranges: []sliceRange{{0, 16}, {16, 32}, {32, 48}},
		},
		{
			name:   "gapped",
			dims:   []int{6, 10},
			axis:   1,
			ranges: []sliceRange{{0, 2}, {5, 6}, {8, 10}},
		},
		{
			name:   "overlapping_kan_bspline",
			dims:   []int{6, 23},
			axis:   1,
			ranges: []sliceRange{{0, 22}, {1, 23}},
		},
		{
			name:   "middle_axis",
			dims:   []int{3, 7, 5},
			axis:   1,
			ranges: []sliceRange{{0, 2}, {2, 5}, {5, 7}},
		},
	}

	for _, dt := range all15DTypes {
		for _, tc := range cases {
			t.Run(fmt.Sprintf("%s/%s", dt, tc.name), func(t *testing.T) {
				builder := b.Builder("split_" + dt.String() + "_" + tc.name)
				f := builder.Main()

				srcShape := shapes.Make(dt, tc.dims...)
				srcParam, err := f.Parameter("src", srcShape, nil)
				if err != nil {
					t.Fatalf("Parameter: %+v", err)
				}
				rank := len(tc.dims)
				outVals := make([]compute.Value, len(tc.ranges))
				for i, r := range tc.ranges {
					starts := make([]int, rank)
					limits := make([]int, rank)
					strides := make([]int, rank)
					for d := range rank {
						limits[d] = tc.dims[d]
						strides[d] = 1
					}
					starts[tc.axis] = r.start
					limits[tc.axis] = r.limit
					sv, err := f.Slice(srcParam, starts, limits, strides)
					if err != nil {
						t.Fatalf("Slice[%d]: %+v", i, err)
					}
					outVals[i] = sv
				}
				if err := f.Return(outVals, nil); err != nil {
					t.Fatalf("Return: %+v", err)
				}
				execRaw, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				exec := execRaw.(*Executable)
				defer exec.Finalize()

				if len(exec.mainFn.fusedMultiSlice) != 1 {
					t.Fatalf("expected 1 fusedMultiSlice, got %d", len(exec.mainFn.fusedMultiSlice))
				}
				if len(exec.mainFn.multiSliceSkipped) != len(tc.ranges)-1 {
					t.Fatalf("expected %d multiSliceSkipped, got %d", len(tc.ranges)-1, len(exec.mainFn.multiSliceSkipped))
				}

				rawSrc := fillPatternBytes(srcShape, 7)
				srcBuf := uploadRawBytes(t, b, srcShape, rawSrc)
				defer srcBuf.Finalize()

				outs, err := exec.Execute([]compute.Buffer{srcBuf}, nil, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				for i, r := range tc.ranges {
					got := downloadRawBytes(t, b, outs[i])
					_ = outs[i].Finalize()
					want := refSliceBytes(rawSrc, srcShape, tc.axis, r.start, r.limit)
					if !bytes.Equal(got, want) {
						t.Fatalf("Slice[%d] (%s/%s) mismatch", i, dt, tc.name)
					}
				}
			})
		}
	}
}

func TestFuseSiblingSlicesMultiChunkInterleavedAndZeroCopyGuard(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	t.Run("multi_chunk_28_slices_interleaved_consumers", func(t *testing.T) {
		builder := b.Builder("split_28")
		f := builder.Main()

		const nSlices = 28
		srcShape := shapes.Make(dtypes.Float32, 4, nSlices*2)
		srcParam, _ := f.Parameter("src", srcShape, nil)
		oneConst, _ := f.Constant([]float32{1.0})

		// Interleave each Slice with a consumer (Add) to verify anchoring at earliest sibling
		// is unconditionally cycle-free.
		outs := make([]compute.Value, nSlices)
		for i := range nSlices {
			sv, err := f.Slice(srcParam, []int{0, i * 2}, []int{4, (i + 1) * 2}, []int{1, 1})
			if err != nil {
				t.Fatalf("Slice[%d]: %+v", i, err)
			}
			bOne, _ := f.BroadcastInDim(oneConst, shapes.Make(dtypes.Float32, 4, 2), nil)
			added, err := f.Add(sv, bOne)
			if err != nil {
				t.Fatalf("Add[%d]: %+v", i, err)
			}
			outs[i] = added
		}
		if err := f.Return(outs, nil); err != nil {
			t.Fatalf("Return: %+v", err)
		}
		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()

		if len(exec.mainFn.fusedMultiSlice) != 1 {
			t.Fatalf("expected 1 fusedMultiSlice, got %d", len(exec.mainFn.fusedMultiSlice))
		}
		if len(exec.mainFn.multiSliceSkipped) != nSlices-1 {
			t.Fatalf("expected %d multiSliceSkipped, got %d", nSlices-1, len(exec.mainFn.multiSliceSkipped))
		}

		srcData := make([]float32, 4*nSlices*2)
		for i := range srcData {
			srcData[i] = float32(i) * 0.25
		}
		srcBuf, err := b.BufferFromFlatData(0, srcData, srcShape)
		if err != nil {
			t.Fatalf("BufferFromFlatData: %+v", err)
		}
		defer srcBuf.Finalize()

		res, err := exec.Execute([]compute.Buffer{srcBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		for s := range nSlices {
			got := make([]float32, 8)
			if err := res[s].ToFlatData(got); err != nil {
				t.Fatalf("ToFlatData[%d]: %+v", s, err)
			}
			_ = res[s].Finalize()
			for r := range 4 {
				for c := range 2 {
					want := srcData[r*(nSlices*2)+s*2+c] + 1.0
					if got[r*2+c] != want {
						t.Fatalf("slice %d [%d,%d]: got %v, want %v", s, r, c, got[r*2+c], want)
					}
				}
			}
		}
	})

	t.Run("zero_copy_axis0_not_fused", func(t *testing.T) {
		builder := b.Builder("slice_axis0_zerocopy")
		f := builder.Main()

		srcShape := shapes.Make(dtypes.Float32, 10, 8)
		srcParam, _ := f.Parameter("src", srcShape, nil)
		s0, _ := f.Slice(srcParam, []int{0, 0}, []int{3, 8}, []int{1, 1})
		s1, _ := f.Slice(srcParam, []int{3, 0}, []int{7, 8}, []int{1, 1})
		s2, _ := f.Slice(srcParam, []int{7, 0}, []int{10, 8}, []int{1, 1})
		_ = f.Return([]compute.Value{s0, s1, s2}, nil)
		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()

		if len(exec.mainFn.fusedMultiSlice) != 0 {
			t.Fatalf("expected 0 fusedMultiSlice for zero-copy axis=0 slices, got %d", len(exec.mainFn.fusedMultiSlice))
		}
	})
}

func TestFuseSiblingSlicesAndConcatMultiCUDAGraph(t *testing.T) {
	bGraph := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer bGraph.Finalize()
	bEager := newInternalBackendOrSkip(t, "streams=1,graph=false")
	defer bEager.Finalize()

	build := func(bk *Backend) *Executable {
		builder := bk.Builder("split_transform_concat")
		f := builder.Main()

		srcShape := shapes.Make(dtypes.Float32, 16, 15)
		src, _ := f.Parameter("src", srcShape, nil)
		scale, _ := f.Parameter("scale", shapes.Make(dtypes.Float32), nil)

		// Split into 5 uneven columns, scale/negate each, then concatenate back in reversed order.
		ranges := [][2]int{{0, 2}, {2, 5}, {5, 6}, {6, 10}, {10, 15}}
		parts := make([]compute.Value, len(ranges))
		for i, r := range ranges {
			sv, _ := f.Slice(src, []int{0, r[0]}, []int{16, r[1]}, []int{1, 1})
			sb, _ := f.BroadcastInDim(scale, shapes.Make(dtypes.Float32, 16, r[1]-r[0]), nil)
			prod, _ := f.Mul(sv, sb)
			if i%2 == 1 {
				prod, _ = f.Neg(prod)
			}
			parts[len(ranges)-1-i] = prod
		}
		cat, _ := f.Concatenate(1, parts...)
		_ = f.Return([]compute.Value{cat}, nil)
		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		return execRaw.(*Executable)
	}

	execGraph := build(bGraph)
	defer execGraph.Finalize()
	execEager := build(bEager)
	defer execEager.Finalize()

	if len(execGraph.mainFn.fusedMultiSlice) != 1 {
		t.Fatalf("expected 1 fusedMultiSlice, got %d", len(execGraph.mainFn.fusedMultiSlice))
	}

	srcShape := shapes.Make(dtypes.Float32, 16, 15)
	scaleShape := shapes.Make(dtypes.Float32)

	// Run 5 iterations to exercise capture + replay with changing input buffers.
	for iter := range 5 {
		srcData := make([]float32, 16*15)
		for i := range srcData {
			srcData[i] = float32(i+iter*13) * 0.125
		}
		scaleData := []float32{float32(iter + 2)}

		gSrc, _ := bGraph.BufferFromFlatData(0, srcData, srcShape)
		gScale, _ := bGraph.BufferFromFlatData(0, scaleData, scaleShape)
		eSrc, _ := bEager.BufferFromFlatData(0, srcData, srcShape)
		eScale, _ := bEager.BufferFromFlatData(0, scaleData, scaleShape)

		gOuts, err := execGraph.Execute([]compute.Buffer{gSrc, gScale}, []bool{true, true}, 0)
		_ = gSrc.Finalize()
		_ = gScale.Finalize()
		if err != nil {
			t.Fatalf("graph Execute iter %d: %+v", iter, err)
		}
		eOuts, err := execEager.Execute([]compute.Buffer{eSrc, eScale}, nil, 0)
		_ = eSrc.Finalize()
		_ = eScale.Finalize()
		if err != nil {
			t.Fatalf("eager Execute iter %d: %+v", iter, err)
		}

		got := make([]float32, 16*15)
		want := make([]float32, 16*15)
		_ = gOuts[0].ToFlatData(got)
		_ = eOuts[0].ToFlatData(want)
		_ = gOuts[0].Finalize()
		_ = eOuts[0].Finalize()

		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("iter %d elem %d: graph=%v eager=%v", iter, i, got[i], want[i])
			}
		}
	}
}
