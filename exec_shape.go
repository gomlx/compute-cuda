// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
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

func (e *Executable) execTransposeInContext(node *irNode, in, out *Buffer, stream driver.Stream) error {
	rank := out.shape.Rank()
	if rank > ptx.MaxBroadcastRank {
		return errors.Errorf("backend %q: Transpose rank %d exceeds max %d", BackendName, rank, ptx.MaxBroadcastRank)
	}
	if rank == 0 || out.shape.IsZeroSize() {
		return e.execCopyBytesInContext(in, out, stream)
	}
	perm := node.data.(transposeParams).permutation
	inStrides := ptx.RowMajorStrides(in.shape.Dimensions)
	var spec ptx.StridedCopySpec
	spec.Rank = uint32(rank)
	for i := range rank {
		spec.Dims[i] = uint64(out.shape.Dimensions[i])
		spec.Strides[i] = int64(inStrides[perm[i]])
	}
	return e.launchStridedKernelInContext("strided_copy", in, out, uint64(out.shape.Size()), spec, stream)
}

func (e *Executable) execBroadcastInDimInContext(node *irNode, in, out *Buffer, stream driver.Stream) error {
	return e.execBroadcastWithAxesInContext(in, out, node.data.(broadcastInDimParams).BroadcastAxes, stream)
}

func (e *Executable) execBroadcastWithAxesInContext(in, out *Buffer, axes []int, stream driver.Stream) error {
	rank := out.shape.Rank()
	if rank > ptx.MaxBroadcastRank {
		return errors.Errorf("backend %q: BroadcastInDim rank %d exceeds max %d", BackendName, rank, ptx.MaxBroadcastRank)
	}
	if out.shape.IsZeroSize() {
		return nil
	}
	if rank == 0 {
		return e.execCopyBytesInContext(in, out, stream)
	}
	inStrides := ptx.RowMajorStrides(in.shape.Dimensions)
	var spec ptx.StridedCopySpec
	spec.Rank = uint32(rank)
	for i := range rank {
		spec.Dims[i] = uint64(out.shape.Dimensions[i])
	}
	for i, outAxis := range axes {
		if in.shape.Dimensions[i] == 1 {
			spec.Strides[outAxis] = 0
		} else {
			spec.Strides[outAxis] = int64(inStrides[i])
		}
	}
	return e.launchStridedKernelInContext("strided_copy", in, out, uint64(out.shape.Size()), spec, stream)
}

func (e *Executable) execSliceInContext(node *irNode, in, out *Buffer, stream driver.Stream) error {
	rank := out.shape.Rank()
	if rank > ptx.MaxBroadcastRank {
		return errors.Errorf("backend %q: Slice rank %d exceeds max %d", BackendName, rank, ptx.MaxBroadcastRank)
	}
	if out.shape.IsZeroSize() {
		return nil
	}
	if rank == 0 {
		return e.execCopyBytesInContext(in, out, stream)
	}
	p := node.data.(sliceParams)
	inStrides := ptx.RowMajorStrides(in.shape.Dimensions)
	var spec ptx.StridedCopySpec
	spec.Rank = uint32(rank)
	for i := range rank {
		spec.Dims[i] = uint64(out.shape.Dimensions[i])
		spec.Strides[i] = int64(inStrides[i]) * int64(p.Strides[i])
		spec.BaseOffset += int64(p.Starts[i]) * int64(inStrides[i])
	}
	return e.launchStridedKernelInContext("strided_copy", in, out, uint64(out.shape.Size()), spec, stream)
}

func (e *Executable) execReverseInContext(node *irNode, in, out *Buffer, stream driver.Stream) error {
	rank := out.shape.Rank()
	if rank > ptx.MaxBroadcastRank {
		return errors.Errorf("backend %q: Reverse rank %d exceeds max %d", BackendName, rank, ptx.MaxBroadcastRank)
	}
	axes := node.data.(reverseParams).axes
	if len(axes) == 0 || out.shape.IsZeroSize() || rank == 0 {
		return e.execCopyBytesInContext(in, out, stream)
	}
	inStrides := ptx.RowMajorStrides(in.shape.Dimensions)
	var spec ptx.StridedCopySpec
	spec.Rank = uint32(rank)
	for i := range rank {
		spec.Dims[i] = uint64(out.shape.Dimensions[i])
		spec.Strides[i] = int64(inStrides[i])
	}
	for _, a := range axes {
		spec.BaseOffset += int64(out.shape.Dimensions[a]-1) * int64(inStrides[a])
		spec.Strides[a] = -int64(inStrides[a])
	}
	return e.launchStridedKernelInContext("strided_copy", in, out, uint64(out.shape.Size()), spec, stream)
}

func (e *Executable) execConcatenateInContext(node *irNode, inBufs []*Buffer, out *Buffer, stream driver.Stream) error {
	rank := out.shape.Rank()
	if rank > ptx.MaxBroadcastRank {
		return errors.Errorf("backend %q: Concatenate rank %d exceeds max %d", BackendName, rank, ptx.MaxBroadcastRank)
	}
	if out.shape.IsZeroSize() {
		return nil
	}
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
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, padKernelName(elemBytes))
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
	strides := ptx.RowMajorStrides(out.shape.Dimensions)
	axisDim := uint64(out.shape.Dimensions[axis])
	innerStride := strides[axis]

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
	if operand.shape.Rank() == 0 {
		return e.execCopyBytesInContext(update, out, stream)
	}
	spec, err := buildDynamicSliceSpec(operand, update.shape.Dimensions, startBufs)
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	updPtr, err := update.devicePtrLocked()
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
