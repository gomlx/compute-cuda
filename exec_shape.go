// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"math"
	"runtime"
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/passes"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

func stridedCopyKernelName(elemBytes int) string {
	switch elemBytes {
	case 1:
		return "strided_copy_b1"
	case 2:
		return "strided_copy_b2"
	case 4:
		return "strided_copy_b4"
	case 8:
		return "strided_copy_b8"
	case 16:
		return "strided_copy_b16"
	default:
		return fmt.Sprintf("strided_copy_b%d", elemBytes)
	}
}

func stridedWriteKernelName(elemBytes int) string {
	switch elemBytes {
	case 1:
		return "strided_write_b1"
	case 2:
		return "strided_write_b2"
	case 4:
		return "strided_write_b4"
	case 8:
		return "strided_write_b8"
	case 16:
		return "strided_write_b16"
	default:
		return fmt.Sprintf("strided_write_b%d", elemBytes)
	}
}

func padKernelName(elemBytes int) string {
	switch elemBytes {
	case 1:
		return "pad_b1"
	case 2:
		return "pad_b2"
	case 4:
		return "pad_b4"
	case 8:
		return "pad_b8"
	case 16:
		return "pad_b16"
	default:
		return fmt.Sprintf("pad_b%d", elemBytes)
	}
}

// isZeroCopyBroadcast reports whether broadcasting inShape into outShape via axes preserves
// exact flat memory layout (no element replication and no non-trivial axis permutation).
func isZeroCopyBroadcast(inShape, outShape shapes.Shape, axes []int) bool {
	if inShape.IsZeroSize() || outShape.IsZeroSize() {
		return false
	}
	if inShape.Size() != outShape.Size() {
		return false
	}
	prevOutAxis := -1
	for inAxis, outAxis := range axes {
		if inShape.Dimensions[inAxis] <= 1 {
			continue
		}
		if outAxis < prevOutAxis {
			return false
		}
		prevOutAxis = outAxis
	}
	return true
}

// contiguousSliceByteOffset delegates to passes.ContiguousSliceByteOffset.
func contiguousSliceByteOffset(inShape, outShape shapes.Shape, starts, limits, strides []int) (uintptr, bool) {
	return passes.ContiguousSliceByteOffset(inShape, outShape, starts, limits, strides)
}

func splitMultiKernelName(elemBytes int) (string, error) {
	switch elemBytes {
	case 1:
		return "split_multi_b1", nil
	case 2:
		return "split_multi_b2", nil
	case 4:
		return "split_multi_b4", nil
	case 8:
		return "split_multi_b8", nil
	case 16:
		return "split_multi_b16", nil
	default:
		return "", errors.Errorf("backend %q: unsupported split_multi element byte width %d", BackendName, elemBytes)
	}
}

func concatMultiKernelName(elemBytes int) (string, error) {
	switch elemBytes {
	case 1:
		return "concat_multi_b1", nil
	case 2:
		return "concat_multi_b2", nil
	case 4:
		return "concat_multi_b4", nil
	case 8:
		return "concat_multi_b8", nil
	case 16:
		return "concat_multi_b16", nil
	default:
		return "", errors.Errorf("backend %q: unsupported concat_multi element byte width %d", BackendName, elemBytes)
	}
}

// execFusedMultiSliceInContext executes a fusedMultiSliceSpec in chunks of up to
// ptx.SliceMultiMaxOutputs using `split_multi_b<1|2|4|8|16>` with automatic alignment-safe
// 16/8/4-byte vectorization.
func (e *Executable) execFusedMultiSliceInContext(
	spec fusedMultiSliceSpec,
	src *Buffer,
	outBufs []*Buffer,
	stream driver.Stream,
) error {
	srcPtr, err := src.devicePtrLocked()
	if err != nil {
		return err
	}
	dims := src.shape.Dimensions
	outer := uint64(1)
	for d := range spec.Axis {
		outer *= uint64(dims[d])
	}
	inner := uint64(1)
	for d := spec.Axis + 1; d < len(dims); d++ {
		inner *= uint64(dims[d])
	}
	srcRowElems := uint64(dims[spec.Axis]) * inner
	elemBytes := src.shape.DType.Size()

	for startIdx := 0; startIdx < len(outBufs); startIdx += ptx.SliceMultiMaxOutputs {
		endIdx := min(startIdx+ptx.SliceMultiMaxOutputs, len(outBufs))
		chunkLen := endIdx - startIdx

		var ptrs [ptx.SliceMultiMaxOutputs]driver.DevicePtr
		var colStarts [ptx.SliceMultiMaxOutputs]uint64
		var colWidths [ptx.SliceMultiMaxOutputs]uint64
		for k := range chunkLen {
			idx := startIdx + k
			p, pErr := outBufs[idx].devicePtrLocked()
			if pErr != nil {
				return pErr
			}
			ptrs[k] = p
			colStarts[k] = uint64(spec.Starts[idx]) * inner
			colWidths[k] = uint64(spec.Limits[idx]-spec.Starts[idx]) * inner
		}

		vecBytes := elemBytes
		for _, targetBytes := range [4]int{16, 8, 4, 2} {
			if targetBytes <= elemBytes || targetBytes%elemBytes != 0 {
				continue
			}
			vec := uint64(targetBytes / elemBytes)
			if uint64(srcPtr)%uint64(targetBytes) != 0 || srcRowElems%vec != 0 {
				continue
			}
			ok := true
			for k := range chunkLen {
				if uint64(ptrs[k])%uint64(targetBytes) != 0 || colStarts[k]%vec != 0 || colWidths[k]%vec != 0 {
					ok = false
					break
				}
			}
			if ok {
				vecBytes = targetBytes
				break
			}
		}
		vec := uint64(vecBytes / elemBytes)

		var kSpec ptx.SliceMultiSpec
		kSpec.SrcRowElems = srcRowElems / vec
		kSpec.Outer = outer
		kSpec.NumOutputs = uint32(chunkLen)
		var acc uint64
		for k := range chunkLen {
			kSpec.OutPtrs[k] = uint64(ptrs[k])
			kSpec.SrcColStarts[k] = colStarts[k] / vec
			acc += colWidths[k] / vec
			kSpec.OutColEnds[k] = acc
		}
		kSpec.TotalOutRowElems = acc
		totalElems := outer * acc
		if totalElems == 0 {
			continue
		}

		kname, kErr := splitMultiKernelName(vecBytes)
		if kErr != nil {
			return kErr
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, kname)
		if err != nil {
			return fmt.Errorf("split_multi lookup %s: %w", kname, err)
		}
		ka := arena.GetKernelArgs()
		ka.PushUint64(uint64(srcPtr))
		ka.PushUint64(totalElems)
		arena.PushValue(ka, kSpec)
		grid := ptx.Grid1D(totalElems, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		arena.PutKernelArgs(ka)
		if err != nil {
			return err
		}
	}
	return nil
}

// collapseAndVectorizeStridedSpec simplifies spec by removing size-1 axes, merging adjacent
// contiguous axes, and widening the innermost contiguous unit-stride dimension to 16/8/4-byte
// vectorized transfers whenever alignment and stride divisibility allow.
func collapseAndVectorizeStridedSpec(
	spec ptx.StridedCopySpec,
	n uint64,
	elemBytes int,
	inPtr, outPtr driver.DevicePtr,
) (ptx.StridedCopySpec, uint64, int) {
	var out ptx.StridedCopySpec
	out.BaseOffset = spec.BaseOffset

	// Step 1: drop dim==1 axes and merge adjacent axes with stride[prev] == dim[cur] * stride[cur].
	rank := 0
	for d := range int(spec.Rank) {
		dim := spec.Dims[d]
		stride := spec.Strides[d]
		if dim <= 1 {
			continue
		}
		if rank > 0 && out.Strides[rank-1] == int64(dim)*stride {
			out.Dims[rank-1] *= dim
			out.Strides[rank-1] = stride
		} else {
			out.Dims[rank] = dim
			out.Strides[rank] = stride
			rank++
		}
	}
	if rank == 0 {
		out.Rank = 1
		out.Dims[0] = 1
		out.Strides[0] = 0
		return out, n, elemBytes
	}
	out.Rank = uint32(rank)

	// Step 2: widen contiguous innermost axis (stride == 1) to 16, 8, or 4 bytes.
	last := rank - 1
	if out.Strides[last] == 1 && elemBytes < 16 {
		for _, targetBytes := range [3]int{16, 8, 4} {
			if targetBytes <= elemBytes || targetBytes%elemBytes != 0 {
				continue
			}
			vec := uint64(targetBytes / elemBytes)
			if uint64(inPtr)%uint64(targetBytes) != 0 || uint64(outPtr)%uint64(targetBytes) != 0 {
				continue
			}
			if out.Dims[last]%vec != 0 || out.BaseOffset%int64(vec) != 0 {
				continue
			}
			divisible := true
			for d := range last {
				if out.Strides[d]%int64(vec) != 0 {
					divisible = false
					break
				}
			}
			if !divisible {
				continue
			}
			out.Dims[last] /= vec
			out.BaseOffset /= int64(vec)
			for d := range last {
				out.Strides[d] /= int64(vec)
			}
			// Drop the innermost axis if it collapsed to 1 and there are outer axes.
			if out.Dims[last] == 1 && rank > 1 {
				out.Rank = uint32(rank - 1)
			}
			return out, n / vec, targetBytes
		}
	}
	return out, n, elemBytes
}

func broadcastScalarVecKernelName(elemBytes int) (string, bool) {
	switch elemBytes {
	case 1:
		return "broadcast_scalar_vec16_b1", true
	case 2:
		return "broadcast_scalar_vec16_b2", true
	case 4:
		return "broadcast_scalar_vec16_b4", true
	case 8:
		return "broadcast_scalar_vec16_b8", true
	default:
		return "", false
	}
}

func (e *Executable) launchStridedKernelInContext(kernelPrefix string, in, out *Buffer, n uint64, spec ptx.StridedCopySpec, stream driver.Stream) error {
	if n == 0 {
		return nil
	}
	inPtr, err := in.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	spec, n, elemBytes := collapseAndVectorizeStridedSpec(spec, n, out.shape.DType.Size(), inPtr, outPtr)
	if kernelPrefix == "strided_copy" && spec.Rank == 1 && spec.Strides[0] == 0 && uint64(outPtr)%16 == 0 {
		totalBytes := n * uint64(elemBytes)
		if totalBytes >= 16 && totalBytes%16 == 0 {
			if vecKName, ok := broadcastScalarVecKernelName(elemBytes); ok {
				fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, vecKName)
				if err != nil {
					return err
				}
				nVecs := totalBytes / 16
				ka := arena.GetKernelArgs()
				defer arena.PutKernelArgs(ka)
				ka.PushUint64(uint64(inPtr))
				ka.PushInt64(spec.BaseOffset)
				ka.PushUint64(uint64(outPtr))
				ka.PushUint64(nVecs)
				grid := ptx.Grid1D(nVecs, ptx.DefaultBlockSize)
				err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				return err
			}
		}
	}
	var kname string
	if kernelPrefix == "strided_copy" {
		kname = stridedCopyKernelName(elemBytes)
	} else {
		kname = stridedWriteKernelName(elemBytes)
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, kname)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(n)
	arena.PushValue(ka, spec)

	grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

// buildCollapsedStridedSpec collapses size-1 axes and merges adjacent contiguous/repeated axes
// from arbitrary-rank dims/strides into a StridedCopySpec, failing only if the collapsed rank
// still exceeds ptx.MaxBroadcastRank.
func buildCollapsedStridedSpec(opName string, dims []int, strides []int64, baseOffset int64) (ptx.StridedCopySpec, error) {
	var spec ptx.StridedCopySpec
	spec.BaseOffset = baseOffset
	cRank := 0
	for d, dimInt := range dims {
		dim := uint64(dimInt)
		if dim <= 1 {
			continue
		}
		stride := strides[d]
		if cRank > 0 && spec.Strides[cRank-1] == int64(dim)*stride {
			spec.Dims[cRank-1] *= dim
			spec.Strides[cRank-1] = stride
		} else {
			if cRank >= ptx.MaxBroadcastRank {
				return ptx.StridedCopySpec{}, errors.Errorf("backend %q: %s collapsed rank exceeds max %d (rank %d)",
					BackendName, opName, ptx.MaxBroadcastRank, len(dims))
			}
			spec.Dims[cRank] = dim
			spec.Strides[cRank] = stride
			cRank++
		}
	}
	if cRank == 0 {
		spec.Rank = 1
		spec.Dims[0] = 1
		spec.Strides[0] = 0
		return spec, nil
	}
	spec.Rank = uint32(cRank)
	return spec, nil
}

func buildTransposeStridedSpec(opName string, inDims, outDims, perm []int) (ptx.StridedCopySpec, error) {
	var inStridesBuf [ptx.MaxBroadcastRank]uint64
	inStrides := ptx.RowMajorStridesSlice(inDims, &inStridesBuf)
	rank := len(perm)
	var stridesBuf [ptx.MaxBroadcastRank]int64
	var strides []int64
	if rank <= ptx.MaxBroadcastRank {
		strides = stridesBuf[:rank]
	} else {
		strides = make([]int64, rank)
	}
	for i, p := range perm {
		strides[i] = int64(inStrides[p])
	}
	return buildCollapsedStridedSpec(opName, outDims, strides, 0)
}

// matchBatched2DTranspose detects whether transposing inDims by perm collapses (ignoring
// size-1 axes) into a batched 2D transpose [batch, rows, cols] -> [batch, cols, rows]
// (covering NCHW<->NHWC, NCL<->NLC, NCDHW<->NDHWC, 2D and batched matrix transposes).
func matchBatched2DTranspose(inDims, perm []int) (batch, rows, cols int, ok bool) {
	var nonUnitDims [ptx.MaxBroadcastRank]int
	var origToCompact [ptx.MaxBroadcastRank]int
	r := 0
	for a, d := range inDims {
		if d > 1 {
			if r >= ptx.MaxBroadcastRank {
				return 0, 0, 0, false
			}
			origToCompact[a] = r
			nonUnitDims[r] = d
			r++
		} else {
			origToCompact[a] = -1
		}
	}
	if r < 2 {
		return 0, 0, 0, false
	}
	var cp [ptx.MaxBroadcastRank]int
	ci := 0
	for _, p := range perm {
		if origToCompact[p] >= 0 {
			cp[ci] = origToCompact[p]
			ci++
		}
	}
	// Match leading identity prefix 0..p-1.
	p := 0
	batch = 1
	for p < r && cp[p] == p {
		batch *= nonUnitDims[p]
		p++
	}
	if p >= r-1 {
		return 0, 0, 0, false
	}
	// Next contiguous run must be [q, q+1, ..., r-1] (cols).
	q := cp[p]
	if q <= p || q >= r {
		return 0, 0, 0, false
	}
	colsLen := r - q
	cols = 1
	for i := range colsLen {
		if cp[p+i] != q+i {
			return 0, 0, 0, false
		}
		cols *= nonUnitDims[q+i]
	}
	// Remaining run must be [p, p+1, ..., q-1] (rows).
	rowsLen := q - p
	rows = 1
	for i := range rowsLen {
		if cp[p+colsLen+i] != p+i {
			return 0, 0, 0, false
		}
		rows *= nonUnitDims[p+i]
	}
	return batch, rows, cols, true
}

func (e *Executable) execTransposeWithPermInContext(opName string, in, out *Buffer, perm []int, stream driver.Stream) error {
	rank := out.shape.Rank()
	if rank == 0 || out.shape.IsZeroSize() {
		return e.execCopyBytesInContext(in, out, stream)
	}
	if isIdentityPermIgnoringOnes(in.shape.Dimensions, perm) {
		return e.execCopyBytesInContext(in, out, stream)
	}
	if batch, rows, cols, ok := matchBatched2DTranspose(in.shape.Dimensions, perm); ok &&
		uint64(batch) <= 0xFFFFFFFF && uint64(rows) <= 0xFFFFFFFF && uint64(cols) <= 0xFFFFFFFF {
		elemBytes := out.shape.DType.Size()
		if elemBytes == 1 || elemBytes == 2 || elemBytes == 4 || elemBytes == 8 || elemBytes == 16 {
			inPtr, err := in.devicePtrLocked()
			if err != nil {
				return err
			}
			outPtr, err := out.devicePtrLocked()
			if err != nil {
				return err
			}
			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, fmt.Sprintf("transpose_tiled_b%d", elemBytes))
			if err != nil {
				return err
			}
			gridX := uint32((cols + 31) / 32)
			gridY := uint32((rows + 31) / 32)
			gridZ := uint32(batch)
			if gridZ > 65535 {
				gridZ = 65535
			}
			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			ka.PushUint64(uint64(inPtr))
			ka.PushUint64(uint64(outPtr))
			ka.PushUint32(uint32(batch))
			ka.PushUint32(uint32(rows))
			ka.PushUint32(uint32(cols))
			err = e.backend.api.LaunchKernel(fn, gridX, gridY, gridZ, 32, 8, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return err
		}
	}
	spec, err := buildTransposeStridedSpec(opName, in.shape.Dimensions, out.shape.Dimensions, perm)
	if err != nil {
		return err
	}
	return e.launchStridedKernelInContext("strided_copy", in, out, uint64(out.shape.Size()), spec, stream)
}

func (e *Executable) execTransposeInContext(node *irNode, inBufs []*Buffer, out *Buffer, stream driver.Stream) error {
	tp := node.data.(transposeParams)
	if tp.scaleIdx == 0 && tp.resIdx == 0 {
		return e.execTransposeWithPermInContext("Transpose", inBufs[0], out, tp.permutation, stream)
	}
	if out.shape.IsZeroSize() {
		return nil
	}
	in := inBufs[0]
	var scaleBuf, resBuf *Buffer
	if tp.scaleIdx > 0 {
		scaleBuf = inBufs[tp.scaleIdx]
	}
	if tp.resIdx > 0 {
		resBuf = inBufs[tp.resIdx]
	}

	p, q, permOK := passes.MatchStructuralBatched2DTranspose(tp.permutation)
	suffix, dtOK := ptx.DTypeSuffix(out.shape.DType)
	if permOK && dtOK && (resBuf == nil || resBuf.shape.Equal(out.shape)) {
		dims := in.shape.Dimensions
		batch := 1
		for i := range p {
			batch *= dims[i]
		}
		rows := 1
		for i := p; i < q; i++ {
			rows *= dims[i]
		}
		cols := 1
		for i := q; i < len(dims); i++ {
			cols *= dims[i]
		}
		if batch > 0 && rows > 0 && cols > 0 &&
			uint64(batch) <= math.MaxUint32 && uint64(rows) <= math.MaxUint32 && uint64(cols) <= math.MaxUint32 {
			inPtr, err := in.devicePtrLocked()
			if err != nil {
				return err
			}
			outPtr, err := out.devicePtrLocked()
			if err != nil {
				return err
			}
			var scalePtr, resPtr driver.DevicePtr
			if scaleBuf != nil {
				scalePtr, err = scaleBuf.devicePtrLocked()
				if err != nil {
					return err
				}
			}
			if resBuf != nil {
				resPtr, err = resBuf.devicePtrLocked()
				if err != nil {
					return err
				}
			}
			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, "transpose_tiled_ep_"+suffix)
			if err != nil {
				return err
			}
			gridX := uint32((cols + 31) / 32)
			gridY := uint32((rows + 31) / 32)
			gridZ := uint32(batch)
			if gridZ > 65535 {
				gridZ = 65535
			}
			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			ka.PushUint64(uint64(inPtr))
			ka.PushUint64(uint64(scalePtr))
			ka.PushUint64(uint64(resPtr))
			ka.PushUint64(uint64(outPtr))
			ka.PushUint32(uint32(batch))
			ka.PushUint32(uint32(rows))
			ka.PushUint32(uint32(cols))
			err = e.backend.api.LaunchKernel(fn, gridX, gridY, gridZ, 32, 8, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return err
		}
	}
	return errors.Errorf("backend %q: fused Transpose epilogue unsupported for shape %s perm %v", BackendName, in.shape, tp.permutation)
}

func (e *Executable) execBroadcastInDimInContext(node *irNode, in, out *Buffer, stream driver.Stream) error {
	return e.execBroadcastWithAxesInContext(in, out, node.data.(broadcastInDimParams).BroadcastAxes, stream)
}

func (e *Executable) execBroadcastWithAxesInContext(in, out *Buffer, axes []int, stream driver.Stream) error {
	if out.shape.IsZeroSize() {
		return nil
	}
	rank := out.shape.Rank()
	if rank == 0 {
		return e.execCopyBytesInContext(in, out, stream)
	}
	var inStridesBuf [ptx.MaxBroadcastRank]uint64
	inStrides := ptx.RowMajorStridesSlice(in.shape.Dimensions, &inStridesBuf)
	var stridesBuf [ptx.MaxBroadcastRank]int64
	var strides []int64
	if rank <= ptx.MaxBroadcastRank {
		strides = stridesBuf[:rank]
	} else {
		strides = make([]int64, rank)
	}
	for i, outAxis := range axes {
		if in.shape.Dimensions[i] == 1 {
			strides[outAxis] = 0
		} else {
			strides[outAxis] = int64(inStrides[i])
		}
	}
	spec, err := buildCollapsedStridedSpec("BroadcastInDim", out.shape.Dimensions, strides, 0)
	if err != nil {
		return err
	}
	return e.launchStridedKernelInContext("strided_copy", in, out, uint64(out.shape.Size()), spec, stream)
}

func (e *Executable) execSliceInContext(node *irNode, in, out *Buffer, stream driver.Stream) error {
	if out.shape.IsZeroSize() {
		return nil
	}
	rank := out.shape.Rank()
	if rank == 0 {
		return e.execCopyBytesInContext(in, out, stream)
	}
	p := node.data.(sliceParams)
	var inStridesBuf [ptx.MaxBroadcastRank]uint64
	inStrides := ptx.RowMajorStridesSlice(in.shape.Dimensions, &inStridesBuf)
	var stridesBuf [ptx.MaxBroadcastRank]int64
	var strides []int64
	if rank <= ptx.MaxBroadcastRank {
		strides = stridesBuf[:rank]
	} else {
		strides = make([]int64, rank)
	}
	var baseOffset int64
	for i := range rank {
		strides[i] = int64(inStrides[i]) * int64(p.Strides[i])
		baseOffset += int64(p.Starts[i]) * int64(inStrides[i])
	}
	spec, err := buildCollapsedStridedSpec("Slice", out.shape.Dimensions, strides, baseOffset)
	if err != nil {
		return err
	}
	return e.launchStridedKernelInContext("strided_copy", in, out, uint64(out.shape.Size()), spec, stream)
}

func (e *Executable) execReverseInContext(node *irNode, in, out *Buffer, stream driver.Stream) error {
	rank := out.shape.Rank()
	axes := node.data.(reverseParams).axes
	if len(axes) == 0 || out.shape.IsZeroSize() || rank == 0 {
		return e.execCopyBytesInContext(in, out, stream)
	}
	var inStridesBuf [ptx.MaxBroadcastRank]uint64
	inStrides := ptx.RowMajorStridesSlice(in.shape.Dimensions, &inStridesBuf)
	var stridesBuf [ptx.MaxBroadcastRank]int64
	var strides []int64
	if rank <= ptx.MaxBroadcastRank {
		strides = stridesBuf[:rank]
	} else {
		strides = make([]int64, rank)
	}
	for i := range rank {
		strides[i] = int64(inStrides[i])
	}
	var baseOffset int64
	for _, a := range axes {
		baseOffset += int64(out.shape.Dimensions[a]-1) * int64(inStrides[a])
		strides[a] = -int64(inStrides[a])
	}
	spec, err := buildCollapsedStridedSpec("Reverse", out.shape.Dimensions, strides, baseOffset)
	if err != nil {
		return err
	}
	return e.launchStridedKernelInContext("strided_copy", in, out, uint64(out.shape.Size()), spec, stream)
}

func (e *Executable) execConcatenateInContext(node *irNode, inBufs []*Buffer, out *Buffer, stream driver.Stream) error {
	if out.shape.IsZeroSize() {
		return nil
	}
	rank := out.shape.Rank()
	axis := node.data.(concatParams).axis
	dims := out.shape.Dimensions
	outer := uint64(1)
	for d := range axis {
		outer *= uint64(dims[d])
	}
	inner := uint64(1)
	for d := axis + 1; d < rank; d++ {
		inner *= uint64(dims[d])
	}
	outRowElems := uint64(dims[axis]) * inner

	// Collect non-empty operands.
	nonEmpty := make([]*Buffer, 0, len(inBufs))
	for _, ib := range inBufs {
		if ib.shape.Size() > 0 {
			nonEmpty = append(nonEmpty, ib)
		}
	}
	if len(nonEmpty) == 0 {
		return nil
	}
	if len(nonEmpty) == 1 {
		return e.execCopyBytesInContext(nonEmpty[0], out, stream)
	}

	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	elemBytes := out.shape.DType.Size()

	// Dispatch in chunks of up to ptx.ConcatMultiMaxInputs (24) inputs per kernel launch,
	// with automatic alignment-safe 16/8/4-byte vectorization across all 15 GoMLX dtypes.
	var chunkBaseCol uint64
	for startIdx := 0; startIdx < len(nonEmpty); startIdx += ptx.ConcatMultiMaxInputs {
		endIdx := min(startIdx+ptx.ConcatMultiMaxInputs, len(nonEmpty))
		chunkLen := endIdx - startIdx

		var ptrs [ptx.ConcatMultiMaxInputs]driver.DevicePtr
		var colWidths [ptx.ConcatMultiMaxInputs]uint64
		var chunkRowElems uint64
		for k := range chunkLen {
			ib := nonEmpty[startIdx+k]
			p, pErr := ib.devicePtrLocked()
			if pErr != nil {
				return pErr
			}
			ptrs[k] = p
			w := uint64(ib.shape.Dimensions[axis]) * inner
			colWidths[k] = w
			chunkRowElems += w
		}

		vecBytes := elemBytes
		for _, targetBytes := range [4]int{16, 8, 4, 2} {
			if targetBytes <= elemBytes || targetBytes%elemBytes != 0 {
				continue
			}
			vec := uint64(targetBytes / elemBytes)
			if uint64(outPtr)%uint64(targetBytes) != 0 || outRowElems%vec != 0 || chunkBaseCol%vec != 0 {
				continue
			}
			ok := true
			for k := range chunkLen {
				if uint64(ptrs[k])%uint64(targetBytes) != 0 || colWidths[k]%vec != 0 {
					ok = false
					break
				}
			}
			if ok {
				vecBytes = targetBytes
				break
			}
		}
		vec := uint64(vecBytes / elemBytes)

		var kSpec ptx.ConcatMultiSpec
		kSpec.ChunkBaseCol = chunkBaseCol / vec
		kSpec.OutRowElems = outRowElems / vec
		kSpec.ChunkRowElems = chunkRowElems / vec
		kSpec.NumInputs = uint32(chunkLen)
		var acc uint64
		for k := range chunkLen {
			kSpec.InPtrs[k] = uint64(ptrs[k])
			acc += colWidths[k] / vec
			kSpec.ColEnds[k] = acc
		}
		totalElems := outer * kSpec.ChunkRowElems

		kname, kErr := concatMultiKernelName(vecBytes)
		if kErr != nil {
			return kErr
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, kname)
		if err != nil {
			return err
		}
		ka := arena.GetKernelArgs()
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(totalElems)
		ka.PushUint64(outer)
		arena.PushValue(ka, kSpec)
		grid := ptx.Grid1D(totalElems, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		arena.PutKernelArgs(ka)
		if err != nil {
			return err
		}
		chunkBaseCol += chunkRowElems
	}
	return nil
}

func (e *Executable) execPadInContext(node *irNode, in, fill, out *Buffer, stream driver.Stream) error {
	return e.execPadWithConfigInContext(in, fill, out, node.data.(padParams).axesConfig, stream)
}

func padVec16KernelName(elemBytes int) (string, bool) {
	switch elemBytes {
	case 1:
		return "pad_vec16_b1", true
	case 2:
		return "pad_vec16_b2", true
	case 4:
		return "pad_vec16_b4", true
	case 8:
		return "pad_vec16_b8", true
	default:
		return "", false
	}
}

// collapseAndVectorizePadSpec merges adjacent unpadded contiguous axes, drops trivial unpadded
// size-1 axes, and widens the innermost unpadded contiguous axis to 16-byte uint4 transfers
// whenever pointer alignment and stride divisibility allow.
func collapseAndVectorizePadSpec(
	spec ptx.PadSpec,
	n uint64,
	elemBytes int,
	inPtr, outPtr driver.DevicePtr,
	inZeroSize bool,
) (ptx.PadSpec, uint64, bool) {
	var out ptx.PadSpec
	isUnpadded := func(s ptx.PadSpec, d int) bool {
		return s.Start[d] == 0 && s.InteriorStep[d] == 1 && s.InDims[d] == s.OutDims[d]
	}

	rank := 0
	for d := range int(spec.Rank) {
		unp := isUnpadded(spec, d)
		if unp && spec.OutDims[d] == 1 {
			continue
		}
		if rank > 0 && unp && isUnpadded(out, rank-1) && out.InStrides[rank-1] == spec.OutDims[d]*spec.InStrides[d] {
			out.OutDims[rank-1] *= spec.OutDims[d]
			out.InDims[rank-1] *= spec.InDims[d]
			out.InStrides[rank-1] = spec.InStrides[d]
			continue
		}
		out.OutDims[rank] = spec.OutDims[d]
		out.InDims[rank] = spec.InDims[d]
		out.InStrides[rank] = spec.InStrides[d]
		out.Start[rank] = spec.Start[d]
		out.InteriorStep[rank] = spec.InteriorStep[d]
		rank++
	}
	if rank == 0 {
		out.Rank = 1
		out.OutDims[0] = 1
		out.InDims[0] = 1
		out.InStrides[0] = 1
		out.Start[0] = 0
		out.InteriorStep[0] = 1
		return out, n, false
	}
	out.Rank = uint32(rank)

	// Widen innermost unpadded contiguous axis to 16 bytes (uint4) for 1/2/4/8-byte dtypes.
	last := rank - 1
	if !inZeroSize && elemBytes < 16 && 16%elemBytes == 0 &&
		isUnpadded(out, last) && out.InStrides[last] == 1 &&
		uint64(inPtr)%16 == 0 && uint64(outPtr)%16 == 0 {
		vec := uint64(16 / elemBytes)
		if out.OutDims[last]%vec == 0 && n%vec == 0 {
			divisible := true
			for d := range last {
				if out.InStrides[d]%vec != 0 {
					divisible = false
					break
				}
			}
			if divisible {
				out.OutDims[last] /= vec
				out.InDims[last] /= vec
				for d := range last {
					out.InStrides[d] /= vec
				}
				if out.OutDims[last] == 1 && rank > 1 {
					out.Rank = uint32(rank - 1)
				}
				return out, n / vec, true
			}
		}
	}
	return out, n, false
}

func (e *Executable) execPadWithConfigInContext(in, fill, out *Buffer, axesCfg []compute.PadAxis, stream driver.Stream) error {
	n := uint64(out.shape.Size())
	if n == 0 {
		return nil
	}
	rank := out.shape.Rank()
	if rank > ptx.MaxBroadcastRank {
		return errors.Errorf("backend %q: Pad rank %d exceeds max %d", BackendName, rank, ptx.MaxBroadcastRank)
	}
	if rank == 0 {
		return e.execCopyBytesInContext(in, out, stream)
	}
	inPtr, err := in.devicePtrLocked()
	if err != nil {
		return err
	}
	fillPtr, err := fill.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}

	inStrides := ptx.RowMajorStrides(in.shape.Dimensions)
	var spec ptx.PadSpec
	spec.Rank = uint32(rank)
	for i := range rank {
		spec.OutDims[i] = uint64(out.shape.Dimensions[i])
		spec.InDims[i] = uint64(in.shape.Dimensions[i])
		spec.InStrides[i] = inStrides[i]
		spec.Start[i] = 0
		spec.InteriorStep[i] = 1
		if i < len(axesCfg) {
			spec.Start[i] = int64(axesCfg[i].Start)
			spec.InteriorStep[i] = uint64(axesCfg[i].Interior + 1)
		}
	}

	elemBytes := out.shape.DType.Size()
	spec, n, useVec16 := collapseAndVectorizePadSpec(spec, n, elemBytes, inPtr, outPtr, in.shape.IsZeroSize())
	kname := padKernelName(elemBytes)
	if useVec16 {
		if vk, ok := padVec16KernelName(elemBytes); ok {
			kname = vk
		}
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, kname)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(fillPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(n)
	arena.PushValue(ka, spec)

	grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execIotaInContext(node *irNode, out *Buffer, stream driver.Stream) error {
	return e.execIotaAxisInContext(node.data.(iotaParams).iotaAxis, out, stream)
}

func (e *Executable) execIotaAxisInContext(axis int, out *Buffer, stream driver.Stream) error {
	n := uint64(out.shape.Size())
	if n == 0 {
		return nil
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	suffix, ok := ptx.DTypeSuffix(out.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: Iota unsupported dtype %s", BackendName, out.shape.DType)
	}
	axisDim := uint64(out.shape.Dimensions[axis])
	innerStride := ptx.InnerStride(out.shape.Dimensions, axis)

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, "iota_"+suffix)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(n)
	ka.PushUint64(axisDim)
	ka.PushUint64(innerStride)

	grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

// isContiguousAxis0Gather reports whether a Gather op extracts a single contiguous slice along
// operand axis 0 using a single scalar (or 1-element) index, returning the inner element stride
// per axis-0 step, the maximum clamped start index (dim0 - sliceSizes[0]), and ok=true.
func isContiguousAxis0Gather(p gatherParams, opShape, idxShape, outShape shapes.Shape) (sliceStride uint64, maxStart int64, ok bool) {
	opRank := opShape.Rank()
	if opRank < 1 || idxShape.Size() != 1 || outShape.IsZeroSize() {
		return 0, 0, false
	}
	if len(p.startIndexMap) != 1 || p.startIndexMap[0] != 0 {
		return 0, 0, false
	}
	var collapsedAxis0 bool
	switch len(p.collapsedSliceAxes) {
	case 0:
		collapsedAxis0 = false
	case 1:
		if p.collapsedSliceAxes[0] != 0 {
			return 0, 0, false
		}
		collapsedAxis0 = true
	default:
		return 0, 0, false
	}
	if len(p.sliceSizes) != opRank {
		return 0, 0, false
	}
	ss0 := p.sliceSizes[0]
	if ss0 == shapes.DynamicDim {
		ss0 = opShape.Dimensions[0]
	}
	if ss0 <= 0 || ss0 > opShape.Dimensions[0] {
		return 0, 0, false
	}
	if collapsedAxis0 && ss0 != 1 {
		return 0, 0, false
	}
	innerElems := uint64(1)
	for d := 1; d < opRank; d++ {
		ss := p.sliceSizes[d]
		if ss == shapes.DynamicDim {
			ss = opShape.Dimensions[d]
		}
		if ss != opShape.Dimensions[d] {
			return 0, 0, false
		}
		innerElems *= uint64(opShape.Dimensions[d])
	}
	expectedOffsetAxes := opRank
	if collapsedAxis0 {
		expectedOffsetAxes = opRank - 1
	}
	if len(p.offsetOutputAxes) != expectedOffsetAxes {
		return 0, 0, false
	}
	for k := 1; k < len(p.offsetOutputAxes); k++ {
		if p.offsetOutputAxes[k] <= p.offsetOutputAxes[k-1] {
			return 0, 0, false
		}
	}
	if uint64(outShape.Size()) != uint64(ss0)*innerElems {
		return 0, 0, false
	}
	return innerElems, int64(opShape.Dimensions[0] - ss0), true
}

// matchSingleAxisGather recognizes single-axis gathers of the form
// operand[Outer, OpAxisDim, Inner], indices[NumIdx] -> out[Outer, NumIdx, Inner]
// (covering GatherAxis along any axis such as ONNX Resize H/W gathers, token/embedding
// lookups along axis 0, and KV-cache indexing).
func matchSingleAxisGather(
	p gatherParams,
	opShape, idxShape, outShape shapes.Shape,
) (outer, opAxisDim, numIdx, inner uint64, ok bool) {
	opRank := opShape.Rank()
	idxRank := idxShape.Rank()
	outRank := outShape.Rank()
	if opRank == 0 || len(p.startIndexMap) != 1 || len(p.collapsedSliceAxes) != 1 || len(p.sliceSizes) != opRank {
		return 0, 0, 0, 0, false
	}
	axis := p.startIndexMap[0]
	if axis < 0 || axis >= opRank || p.collapsedSliceAxes[0] != axis {
		return 0, 0, 0, 0, false
	}
	if p.indexVectorAxis < 0 || p.indexVectorAxis > idxRank {
		return 0, 0, 0, 0, false
	}
	if p.indexVectorAxis < idxRank && idxShape.Dimensions[p.indexVectorAxis] != 1 {
		return 0, 0, 0, 0, false
	}
	if len(p.offsetOutputAxes) != opRank-1 {
		return 0, 0, 0, 0, false
	}
	for d := range opRank {
		ss := p.sliceSizes[d]
		if ss == shapes.DynamicDim {
			ss = opShape.Dimensions[d]
		}
		if d == axis {
			if ss != 1 {
				return 0, 0, 0, 0, false
			}
		} else if ss != opShape.Dimensions[d] {
			return 0, 0, 0, 0, false
		}
	}

	// Verify that non-trivial outer axes appear in ascending order before all non-trivial
	// index batch axes, and non-trivial inner axes appear in ascending order after them.
	var isOffsetOut [ptx.MaxBroadcastRank]bool
	for _, oa := range p.offsetOutputAxes {
		if oa < 0 || oa >= outRank {
			return 0, 0, 0, 0, false
		}
		isOffsetOut[oa] = true
	}
	firstBatchOut := outRank
	lastBatchOut := -1
	for d := range outRank {
		if !isOffsetOut[d] && outShape.Dimensions[d] > 1 {
			if d < firstBatchOut {
				firstBatchOut = d
			}
			if d > lastBatchOut {
				lastBatchOut = d
			}
		}
	}
	prevOuterOut := -1
	firstInnerOut := outRank
	prevInnerOut := -1
	k := 0
	for d := range opRank {
		if d == axis {
			continue
		}
		outAxis := p.offsetOutputAxes[k]
		k++
		if opShape.Dimensions[d] <= 1 {
			continue
		}
		if d < axis {
			if outAxis <= prevOuterOut || outAxis >= firstBatchOut {
				return 0, 0, 0, 0, false
			}
			prevOuterOut = outAxis
		} else {
			if outAxis <= prevInnerOut || outAxis <= lastBatchOut {
				return 0, 0, 0, 0, false
			}
			if firstInnerOut == outRank {
				firstInnerOut = outAxis
			}
			prevInnerOut = outAxis
		}
	}
	if prevOuterOut >= firstInnerOut {
		return 0, 0, 0, 0, false
	}

	outer = 1
	for d := range axis {
		outer *= uint64(opShape.Dimensions[d])
	}
	opAxisDim = uint64(opShape.Dimensions[axis])
	numIdx = uint64(idxShape.Size())
	inner = 1
	for d := axis + 1; d < opRank; d++ {
		inner *= uint64(opShape.Dimensions[d])
	}
	if opAxisDim == 0 || numIdx == 0 || outer*numIdx*inner != uint64(outShape.Size()) {
		return 0, 0, 0, 0, false
	}
	return outer, opAxisDim, numIdx, inner, true
}

func (e *Executable) execGather2DInContext(p gatherParams, operand, idx1, idx2, out *Buffer, stream driver.Stream) error {
	if out.shape.IsZeroSize() {
		return nil
	}
	idx1DT, ok := ptx.DTypeCode(idx1.shape.DType)
	if !ok {
		return errors.Errorf("backend %q: Gather2D unsupported index1 dtype %s", BackendName, idx1.shape.DType)
	}
	idx2DT, ok := ptx.DTypeCode(idx2.shape.DType)
	if !ok {
		return errors.Errorf("backend %q: Gather2D unsupported index2 dtype %s", BackendName, idx2.shape.DType)
	}
	opPtr, err := operand.devicePtrLocked()
	if err != nil {
		return err
	}
	idx1Ptr, err := idx1.devicePtrLocked()
	if err != nil {
		return err
	}
	idx2Ptr, err := idx2.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}

	opDims := operand.shape.Dimensions
	outer := uint64(1)
	for d := range p.axis1 {
		outer *= uint64(opDims[d])
	}
	d1 := uint64(opDims[p.axis1])
	d2 := uint64(opDims[p.axis2])
	k1 := uint64(idx1.shape.Size())
	k2 := uint64(idx2.shape.Size())
	inner := uint64(1)
	for d := p.axis2 + 1; d < len(opDims); d++ {
		inner *= uint64(opDims[d])
	}

	elemBytes := out.shape.DType.Size()
	vecBytes := elemBytes
	for _, targetBytes := range [4]int{16, 8, 4, 2} {
		if targetBytes <= elemBytes || targetBytes%elemBytes != 0 {
			continue
		}
		vec := uint64(targetBytes / elemBytes)
		if uint64(opPtr)%uint64(targetBytes) == 0 && uint64(outPtr)%uint64(targetBytes) == 0 &&
			inner%vec == 0 {
			vecBytes = targetBytes
			break
		}
	}
	vec := uint64(vecBytes / elemBytes)
	innerVec := inner / vec
	total := outer * k1 * k2 * innerVec
	if total > math.MaxUint32 || d1 > math.MaxUint32 || d2 > math.MaxUint32 ||
		k1 > math.MaxUint32 || k2 > math.MaxUint32 || innerVec > math.MaxUint32 {
		return errors.Errorf("backend %q: Gather2D dimensions exceed uint32 indexing", BackendName)
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, fmt.Sprintf("gather_2d_b%d", vecBytes))
	if err != nil {
		return err
	}
	mulInner, shiftInner := ptx.MagicDivU32(uint32(innerVec))
	mulK2, shiftK2 := ptx.MagicDivU32(uint32(k2))
	mulK1, shiftK1 := ptx.MagicDivU32(uint32(k1))
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(opPtr))
	ka.PushUint64(uint64(idx1Ptr))
	ka.PushUint64(uint64(idx2Ptr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint32(uint32(total))
	ka.PushUint32(uint32(d1))
	ka.PushUint32(uint32(d2))
	ka.PushUint32(uint32(k1))
	ka.PushUint32(uint32(k2))
	ka.PushUint32(uint32(innerVec))
	ka.PushUint32(mulInner)
	ka.PushUint32(uint32(shiftInner))
	ka.PushUint32(mulK2)
	ka.PushUint32(uint32(shiftK2))
	ka.PushUint32(mulK1)
	ka.PushUint32(uint32(shiftK1))
	ka.PushUint32(idx1DT)
	ka.PushUint32(idx2DT)
	grid := ptx.Grid1D(total, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execGatherInContext(node *irNode, operand, startIndices, out *Buffer, stream driver.Stream) error {
	n := uint64(out.shape.Size())
	if n == 0 {
		return nil
	}
	p := node.data.(gatherParams)
	outRank := out.shape.Rank()
	opRank := operand.shape.Rank()
	idxRank := startIndices.shape.Rank()
	if outRank > ptx.MaxBroadcastRank || opRank > ptx.MaxBroadcastRank || idxRank > ptx.MaxBroadcastRank {
		return errors.Errorf("backend %q: Gather rank exceeds max %d", BackendName, ptx.MaxBroadcastRank)
	}
	idxDT, ok := ptx.DTypeCode(startIndices.shape.DType)
	if !ok {
		return errors.Errorf("backend %q: Gather unsupported index dtype %s", BackendName, startIndices.shape.DType)
	}

	opPtr, err := operand.devicePtrLocked()
	if err != nil {
		return err
	}
	idxPtr, err := startIndices.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}

	// Fast vectorized contiguous axis-0 Gather for GPU-resident scalar indices (all 15 dtypes).
	if sliceStride, maxStart, fastOK := isContiguousAxis0Gather(p, operand.shape, startIndices.shape, out.shape); fastOK {
		elemBytes := out.shape.DType.Size()
		vecBytes := elemBytes
		for _, targetBytes := range [4]int{16, 8, 4, 2} {
			if targetBytes <= elemBytes || targetBytes%elemBytes != 0 {
				continue
			}
			vec := uint64(targetBytes / elemBytes)
			if uint64(opPtr)%uint64(targetBytes) == 0 && uint64(outPtr)%uint64(targetBytes) == 0 &&
				sliceStride%vec == 0 && n%vec == 0 {
				vecBytes = targetBytes
				break
			}
		}
		vec := uint64(vecBytes / elemBytes)
		nVec := n / vec
		strideVec := sliceStride / vec
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, fmt.Sprintf("gather_axis0_b%d", vecBytes))
		if err != nil {
			return err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(opPtr))
		ka.PushUint64(uint64(idxPtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(nVec)
		ka.PushUint64(strideVec)
		ka.PushInt64(maxStart)
		ka.PushUint32(idxDT)
		grid := ptx.Grid1D(nVec, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	// Fast single-axis Gather (GatherAxis along any axis, embedding lookups, ONNX Resize H/W gathers)
	// with 32-bit magic division and up to 128-bit coalesced vectorization along Inner.
	if outer, opAxisDim, numIdx, inner, fastOK := matchSingleAxisGather(p, operand.shape, startIndices.shape, out.shape); fastOK {
		elemBytes := out.shape.DType.Size()
		vecBytes := elemBytes
		for _, targetBytes := range [4]int{16, 8, 4, 2} {
			if targetBytes <= elemBytes || targetBytes%elemBytes != 0 {
				continue
			}
			vec := uint64(targetBytes / elemBytes)
			if uint64(opPtr)%uint64(targetBytes) == 0 && uint64(outPtr)%uint64(targetBytes) == 0 &&
				inner%vec == 0 {
				vecBytes = targetBytes
				break
			}
		}
		vec := uint64(vecBytes / elemBytes)
		innerVec := inner / vec
		total := outer * numIdx * innerVec
		if total <= math.MaxUint32 && opAxisDim <= math.MaxUint32 && numIdx <= math.MaxUint32 && innerVec <= math.MaxUint32 {
			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, fmt.Sprintf("gather_axis_b%d", vecBytes))
			if err != nil {
				return err
			}
			mulInner, shiftInner := ptx.MagicDivU32(uint32(innerVec))
			mulNumIdx, shiftNumIdx := ptx.MagicDivU32(uint32(numIdx))
			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			ka.PushUint64(uint64(opPtr))
			ka.PushUint64(uint64(idxPtr))
			ka.PushUint64(uint64(outPtr))
			ka.PushUint32(uint32(total))
			ka.PushUint32(uint32(opAxisDim))
			ka.PushUint32(uint32(numIdx))
			ka.PushUint32(uint32(innerVec))
			ka.PushUint32(mulInner)
			ka.PushUint32(uint32(shiftInner))
			ka.PushUint32(mulNumIdx)
			ka.PushUint32(uint32(shiftNumIdx))
			ka.PushUint32(idxDT)
			grid := ptx.Grid1D(total, ptx.DefaultBlockSize)
			err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return err
		}
	}

	opStrides := ptx.RowMajorStrides(operand.shape.Dimensions)
	idxStrides := ptx.RowMajorStrides(startIndices.shape.Dimensions)

	var spec ptx.GatherSpec
	spec.OutRank = uint32(outRank)
	spec.OpRank = uint32(opRank)
	spec.IdxDT = idxDT
	for d := range outRank {
		spec.OutDims[d] = uint64(out.shape.Dimensions[d])
		spec.OutToOpOffsetAxis[d] = -1
	}
	for d := range opRank {
		spec.OpDims[d] = uint64(operand.shape.Dimensions[d])
		spec.OpStrides[d] = opStrides[d]
		ss := p.sliceSizes[d]
		if ss == shapes.DynamicDim {
			ss = operand.shape.Dimensions[d]
		}
		spec.SliceSizes[d] = uint64(ss)
	}

	// Non-collapsed operand axes map in order to offsetOutputAxes.
	nonCollapsed := make([]int, 0, opRank-len(p.collapsedSliceAxes))
	for d := range opRank {
		if !slices.Contains(p.collapsedSliceAxes, d) {
			nonCollapsed = append(nonCollapsed, d)
		}
	}
	for k, outAxis := range p.offsetOutputAxes {
		spec.OutToOpOffsetAxis[outAxis] = int32(nonCollapsed[k])
	}

	// Remaining output axes map in order to batch axes of startIndices (excluding indexVectorAxis).
	var batchIdxStrides []uint64
	for d := range idxRank {
		if d == p.indexVectorAxis {
			continue
		}
		batchIdxStrides = append(batchIdxStrides, idxStrides[d])
	}
	bPos := 0
	for d := range outRank {
		if spec.OutToOpOffsetAxis[d] < 0 {
			spec.IdxBatchStrides[d] = batchIdxStrides[bPos]
			bPos++
		}
	}

	if p.indexVectorAxis < idxRank {
		spec.IdxVecLen = uint32(startIndices.shape.Dimensions[p.indexVectorAxis])
		spec.IdxVecStride = idxStrides[p.indexVectorAxis]
	} else {
		spec.IdxVecLen = 1
		spec.IdxVecStride = 0
	}
	for j, target := range p.startIndexMap {
		spec.StartIndexMap[j] = int32(target)
	}

	elemBytes := out.shape.DType.Size()
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, fmt.Sprintf("gather_b%d", elemBytes))
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(opPtr))
	ka.PushUint64(uint64(idxPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(n)
	arena.PushValue(ka, spec)

	grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execScatterInContext(node *irNode, operand, scatterIndices, updates, out *Buffer, stream driver.Stream) error {
	// Always initialize output with operand first (no-op if out reused operand in-place).
	if err := e.execCopyBytesInContext(operand, out, stream); err != nil {
		return err
	}
	n := uint64(updates.shape.Size())
	if n == 0 {
		return nil
	}
	p := node.data.(scatterParams)
	updRank := updates.shape.Rank()
	opRank := operand.shape.Rank()
	idxRank := scatterIndices.shape.Rank()
	if updRank > ptx.MaxBroadcastRank || opRank > ptx.MaxBroadcastRank || idxRank > ptx.MaxBroadcastRank {
		return errors.Errorf("backend %q: Scatter rank exceeds max %d", BackendName, ptx.MaxBroadcastRank)
	}
	idxDT, ok := ptx.DTypeCode(scatterIndices.shape.DType)
	if !ok {
		return errors.Errorf("backend %q: Scatter unsupported index dtype %s", BackendName, scatterIndices.shape.DType)
	}
	suffix, ok := ptx.DTypeSuffix(out.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: Scatter unsupported dtype %s", BackendName, out.shape.DType)
	}

	var scatterOp uint32
	switch node.opType {
	case compute.OpTypeScatterSum:
		scatterOp = ptx.ScatterOpSum
	case compute.OpTypeScatterMax:
		scatterOp = ptx.ScatterOpMax
	case compute.OpTypeScatterMin:
		scatterOp = ptx.ScatterOpMin
	default:
		return errors.Errorf("backend %q: unexpected scatter op %s", BackendName, node.opType)
	}

	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	idxPtr, err := scatterIndices.devicePtrLocked()
	if err != nil {
		return err
	}
	updPtr, err := updates.devicePtrLocked()
	if err != nil {
		return err
	}

	opStrides := ptx.RowMajorStrides(operand.shape.Dimensions)
	idxStrides := ptx.RowMajorStrides(scatterIndices.shape.Dimensions)

	var spec ptx.ScatterSpec
	spec.UpdRank = uint32(updRank)
	spec.OpRank = uint32(opRank)
	spec.IdxDT = idxDT
	for d := range updRank {
		spec.UpdDims[d] = uint64(updates.shape.Dimensions[d])
		spec.UpdToOpWindowAxis[d] = -1
	}
	for d := range opRank {
		spec.OpDims[d] = uint64(operand.shape.Dimensions[d])
		spec.OpStrides[d] = opStrides[d]
	}

	nonInserted := make([]int, 0, opRank-len(p.insertedWindowAxes))
	for d := range opRank {
		if !slices.Contains(p.insertedWindowAxes, d) {
			nonInserted = append(nonInserted, d)
		}
	}
	for k, updAxis := range p.updateWindowAxes {
		spec.UpdToOpWindowAxis[updAxis] = int32(nonInserted[k])
	}

	var batchIdxStrides []uint64
	for d := range idxRank {
		if d == p.indexVectorAxis {
			continue
		}
		batchIdxStrides = append(batchIdxStrides, idxStrides[d])
	}
	bPos := 0
	for d := range updRank {
		if spec.UpdToOpWindowAxis[d] < 0 {
			spec.IdxBatchStrides[d] = batchIdxStrides[bPos]
			bPos++
		}
	}

	if p.indexVectorAxis < idxRank {
		spec.IdxVecLen = uint32(scatterIndices.shape.Dimensions[p.indexVectorAxis])
		spec.IdxVecStride = idxStrides[p.indexVectorAxis]
	} else {
		spec.IdxVecLen = 1
		spec.IdxVecStride = 0
	}
	for j, target := range p.scatterAxesToOperandAxes {
		spec.ScatterToOpAxis[j] = int32(target)
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, "scatter_"+suffix)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(uint64(idxPtr))
	ka.PushUint64(uint64(updPtr))
	ka.PushUint64(n)
	ka.PushUint32(scatterOp)
	arena.PushValue(ka, spec)

	grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func buildDynamicSliceSpec(operand *Buffer, sliceDims []int, startBufs []*Buffer) (ptx.DynamicSliceSpec, error) {
	var spec ptx.DynamicSliceSpec
	rank := operand.shape.Rank()
	if rank > ptx.MaxBroadcastRank {
		return spec, errors.Errorf("backend %q: DynamicSlice rank %d exceeds max %d", BackendName, rank, ptx.MaxBroadcastRank)
	}
	spec.Rank = uint32(rank)
	opStrides := ptx.RowMajorStrides(operand.shape.Dimensions)
	for d := range rank {
		spec.OpDims[d] = uint64(operand.shape.Dimensions[d])
		spec.OpStrides[d] = opStrides[d]
		spec.SliceDims[d] = uint64(sliceDims[d])
	}

	if len(startBufs) == 0 {
		return spec, nil
	}
	idxDT, ok := ptx.DTypeCode(startBufs[0].shape.DType)
	if !ok {
		return spec, errors.Errorf("backend %q: DynamicSlice unsupported index dtype %s", BackendName, startBufs[0].shape.DType)
	}
	spec.IdxDT = idxDT

	if len(startBufs) == 1 && startBufs[0].shape.Rank() == 1 && startBufs[0].shape.Dimensions[0] == rank {
		basePtr, err := startBufs[0].devicePtrLocked()
		if err != nil {
			return spec, err
		}
		elemSize := uint64(startBufs[0].shape.DType.Size())
		for d := range rank {
			spec.IdxPtrs[d] = uint64(basePtr) + uint64(d)*elemSize
		}
		return spec, nil
	}
	if len(startBufs) != rank {
		return spec, errors.Errorf("backend %q: DynamicSlice expected %d scalar start indices (or 1 vector of length %d), got %d",
			BackendName, rank, rank, len(startBufs))
	}
	for d := range rank {
		ptr, err := startBufs[d].devicePtrLocked()
		if err != nil {
			return spec, err
		}
		spec.IdxPtrs[d] = uint64(ptr)
	}
	return spec, nil
}

func (e *Executable) execDynamicSliceInContext(node *irNode, operand *Buffer, startBufs []*Buffer, out *Buffer, stream driver.Stream) error {
	n := uint64(out.shape.Size())
	if n == 0 {
		return nil
	}
	if operand.shape.Rank() == 0 {
		return e.execCopyBytesInContext(operand, out, stream)
	}
	spec, err := buildDynamicSliceSpec(operand, node.data.(dynamicSliceParams).sliceDims, startBufs)
	if err != nil {
		return err
	}
	opPtr, err := operand.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	elemBytes := out.shape.DType.Size()
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, fmt.Sprintf("dynamic_slice_b%d", elemBytes))
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(opPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(n)
	arena.PushValue(ka, spec)

	grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execDynamicUpdateSliceInContext(operand, update *Buffer, startBufs []*Buffer, out *Buffer, stream driver.Stream) error {
	if err := e.execCopyBytesInContext(operand, out, stream); err != nil {
		return err
	}
	n := uint64(update.shape.Size())
	if n == 0 {
		return nil
	}
	rank := operand.shape.Rank()
	if rank == 0 {
		return e.execCopyBytesInContext(update, out, stream)
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	updPtr, err := update.devicePtrLocked()
	if err != nil {
		return err
	}

	// Fast contiguous axis-0 DynamicUpdateSlice: whenever update matches operand on all axes >= 1,
	// clamping forces all trailing starts to 0 and the update is a single contiguous region.
	validStarts := len(startBufs) == rank ||
		(len(startBufs) == 1 && startBufs[0].shape.Rank() == 1 && startBufs[0].shape.Dimensions[0] == rank)
	isAxis0Contig := validStarts && update.shape.Rank() == rank
	innerElems := uint64(1)
	if isAxis0Contig {
		for d := 1; d < rank; d++ {
			if update.shape.Dimensions[d] != operand.shape.Dimensions[d] {
				isAxis0Contig = false
				break
			}
			innerElems *= uint64(operand.shape.Dimensions[d])
		}
	}
	if isAxis0Contig {
		elemBytes := out.shape.DType.Size()
		maxStart0 := int64(operand.shape.Dimensions[0] - update.shape.Dimensions[0])
		if maxStart0 < 0 {
			maxStart0 = 0
		}
		lane := e.backend.laneForStream(stream)
		isCapturing := lane != nil && lane.activeArena != nil
		if !isCapturing && len(startBufs) == rank && startBufs[0].hasHostScalarInt {
			idx0 := startBufs[0].hostScalarInt
			if idx0 < 0 {
				idx0 = 0
			}
			if idx0 > maxStart0 {
				idx0 = maxStart0
			}
			dstPtr := outPtr + driver.DevicePtr(uintptr(uint64(idx0)*innerElems*uint64(elemBytes)))
			if dstPtr == updPtr {
				return nil
			}
			return e.backend.api.MemcpyDtoDAsync(dstPtr, updPtr, uintptr(update.shape.ByteSize()), stream)
		}
		idxDT, ok := ptx.DTypeCode(startBufs[0].shape.DType)
		if !ok {
			return errors.Errorf("backend %q: DynamicUpdateSlice unsupported index dtype %s", BackendName, startBufs[0].shape.DType)
		}
		idx0Ptr, err := startBufs[0].devicePtrLocked()
		if err != nil {
			return err
		}
		vecBytes := elemBytes
		for _, targetBytes := range [4]int{16, 8, 4, 2} {
			if targetBytes <= elemBytes || targetBytes%elemBytes != 0 {
				continue
			}
			vec := uint64(targetBytes / elemBytes)
			if uint64(outPtr)%uint64(targetBytes) == 0 && uint64(updPtr)%uint64(targetBytes) == 0 &&
				innerElems%vec == 0 && n%vec == 0 {
				vecBytes = targetBytes
				break
			}
		}
		vec := uint64(vecBytes / elemBytes)
		nVec := n / vec
		strideVec := innerElems / vec
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, fmt.Sprintf("dynamic_update_slice_axis0_b%d", vecBytes))
		if err != nil {
			return err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(uint64(updPtr))
		ka.PushUint64(uint64(idx0Ptr))
		ka.PushUint64(nVec)
		ka.PushUint64(strideVec)
		ka.PushInt64(maxStart0)
		ka.PushUint32(idxDT)
		grid := ptx.Grid1D(nVec, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	spec, err := buildDynamicSliceSpec(operand, update.shape.Dimensions, startBufs)
	if err != nil {
		return err
	}
	elemBytes := out.shape.DType.Size()
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, fmt.Sprintf("dynamic_update_slice_b%d", elemBytes))
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(uint64(updPtr))
	ka.PushUint64(n)
	arena.PushValue(ka, spec)

	grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execFusedDUSChainInContext(
	dusSpec fusedDUSChainSpec,
	operand, src *Buffer,
	idxBufs []*Buffer,
	out *Buffer,
	stream driver.Stream,
) error {
	if err := e.execCopyBytesInContext(operand, out, stream); err != nil {
		return err
	}
	if dusSpec.ChainLen <= 0 || src.shape.IsZeroSize() || out.shape.IsZeroSize() {
		return nil
	}
	if len(idxBufs) != dusSpec.ChainLen || dusSpec.ChainLen > ptx.DUSChainMaxLen {
		return errors.Errorf("backend %q: FusedDUSChain invalid chain length %d (idxBufs=%d)", BackendName, dusSpec.ChainLen, len(idxBufs))
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	srcPtr, err := src.devicePtrLocked()
	if err != nil {
		return err
	}

	idxDT, ok := ptx.DTypeCode(idxBufs[0].shape.DType)
	if !ok {
		return errors.Errorf("backend %q: FusedDUSChain unsupported index dtype %s", BackendName, idxBufs[0].shape.DType)
	}

	dims := out.shape.Dimensions
	outer := uint64(1)
	for d := range dusSpec.Axis {
		outer *= uint64(dims[d])
	}
	capDim := uint64(dims[dusSpec.Axis])
	innerElems := uint64(1)
	for d := dusSpec.Axis + 1; d < len(dims); d++ {
		innerElems *= uint64(dims[d])
	}
	elemBytes := out.shape.DType.Size()

	vecBytes := elemBytes
	for _, targetBytes := range [4]int{16, 8, 4, 2} {
		if targetBytes <= elemBytes || targetBytes%elemBytes != 0 {
			continue
		}
		vec := uint64(targetBytes / elemBytes)
		if uint64(outPtr)%uint64(targetBytes) == 0 && uint64(srcPtr)%uint64(targetBytes) == 0 &&
			innerElems%vec == 0 {
			vecBytes = targetBytes
			break
		}
	}
	vec := uint64(vecBytes / elemBytes)
	innerVec := innerElems / vec
	totalVec := outer * uint64(dusSpec.ChainLen) * innerVec

	spec := ptx.DynamicUpdateSliceChainSpec{
		Outer:      outer,
		Cap:        capDim,
		SrcAxisDim: uint64(src.shape.Dimensions[dusSpec.Axis]),
		SrcOffset:  uint64(dusSpec.SrcOffset),
		InnerVec:   innerVec,
		ChainLen:   uint32(dusSpec.ChainLen),
		IdxDT:      idxDT,
	}
	for i, ib := range idxBufs {
		p, err := ib.devicePtrLocked()
		if err != nil {
			return err
		}
		spec.IdxPtrs[i] = uint64(p)
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, fmt.Sprintf("dynamic_update_slice_chain_b%d", vecBytes))
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(uint64(srcPtr))
	ka.PushUint64(totalVec)
	arena.PushValue(ka, spec)

	grid := ptx.Grid1D(totalVec, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}
