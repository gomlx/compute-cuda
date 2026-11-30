// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"runtime"
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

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
	elemBytes := out.shape.DType.Size()
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, fmt.Sprintf("%s_b%d", kernelPrefix, elemBytes))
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
	return e.execBroadcastWithAxesInContext(in, out, node.data.(broadcastInDimParams).broadcastAxes, stream)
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
		spec.Strides[i] = int64(inStrides[i]) * int64(p.strides[i])
		spec.BaseOffset += int64(p.starts[i]) * int64(inStrides[i])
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
	outStrides := ptx.RowMajorStrides(out.shape.Dimensions)

	axisOffset := int64(0)
	for _, inBuf := range inBufs {
		n := uint64(inBuf.shape.Size())
		if n > 0 {
			var spec ptx.StridedCopySpec
			spec.Rank = uint32(rank)
			spec.BaseOffset = axisOffset * int64(outStrides[axis])
			for i := range rank {
				spec.Dims[i] = uint64(inBuf.shape.Dimensions[i])
				spec.Strides[i] = int64(outStrides[i])
			}
			if err := e.launchStridedKernelInContext("strided_write", inBuf, out, n, spec, stream); err != nil {
				return err
			}
		}
		axisOffset += int64(inBuf.shape.Dimensions[axis])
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
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, fmt.Sprintf("pad_b%d", elemBytes))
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
