// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"runtime"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/shapes"
)

// execFusedElemVMInContext launches the generic single-tensor point-wise register-VM kernel
// `fused_elem_vm` (kernels/gomlx/elem_vm.cu) for spec.
//
// Input device pointers are captured BEFORE allocating/adopting output buffers in-place so
// that adopting a donated or dead mode-0 input buffer never invalidates its device pointer.
// Because the VM emits all STORE_OUTPUT instructions strictly after all LOAD_INPUT and
// arithmetic instructions, multi-output in-place aliasing on mode-0 inputs is race-free.
func (e *Executable) execFusedElemVMInContext(
	spec fusedElemVMSpec,
	inPtrs []uint64,
	outBufs []*Buffer,
	stream driver.Stream,
) error {
	n := uint64(spec.shape.Size())
	if n == 0 {
		return nil
	}

	var ptrs ptx.ElemVMPtrs
	for i := range spec.numInputs {
		ptrs.InPtrs[i] = inPtrs[i]
	}
	for i := range outBufs {
		p, err := outBufs[i].devicePtrLocked()
		if err != nil {
			return err
		}
		ptrs.OutPtrs[i] = uint64(p)
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleElemVM, ptx.ElemVMSingleKernelName(spec.prog.Domain))
	if err != nil {
		return err
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	arena.PushValue(ka, spec.prog)
	arena.PushValue(ka, ptrs)
	ka.PushUint64(n)

	grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

// execFusedMultiElemVMInContext launches the horizontally batched multi-tensor VM kernel
// `fused_multi_tensor_vm` (kernels/gomlx/elem_vm.cu), executing up to 24 independent tensors
// sharing spec.prog in ONE single GPU kernel launch with zero H2D descriptor upload.
func (e *Executable) execFusedMultiElemVMInContext(
	spec fusedMultiElemVMSpec,
	inPtrs []uint64,
	itemOutBufs [][]*Buffer,
	stream driver.Stream,
) error {
	var batch ptx.ElemVMMultiBatch
	batch.VarSlotMap = spec.varSlotMap
	batch.NumItems = uint32(len(spec.items))

	for slot := range spec.numProgIn {
		if spec.varSlotMap[slot] == ptx.ElemVMSharedSlotMark {
			batch.SharedInPtrs[slot] = inPtrs[spec.sharedInSlot[slot]]
		}
	}

	var totalBlocks uint32
	for itemI, item := range spec.items {
		var mi ptx.ElemVMMultiItem
		mi.N = item.n
		blocks := uint32((uint64(item.n) + uint64(ptx.DefaultBlockSize) - 1) / uint64(ptx.DefaultBlockSize))
		if blocks == 0 {
			blocks = 1
		}
		totalBlocks += blocks
		mi.BlockEnd = totalBlocks

		for vSlot, leadInIdx := range item.varInSlots {
			mi.InPtrs[vSlot] = inPtrs[leadInIdx]
		}
		for outSlot, ob := range itemOutBufs[itemI] {
			p, err := ob.devicePtrLocked()
			if err != nil {
				return err
			}
			mi.OutPtrs[outSlot] = uint64(p)
		}
		batch.Items[itemI] = mi
	}
	if totalBlocks == 0 {
		return nil
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleElemVM, ptx.ElemVMMultiKernelName(spec.prog.Domain))
	if err != nil {
		return err
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	arena.PushValue(ka, spec.prog)
	arena.PushValue(ka, batch)

	err = e.backend.api.LaunchKernel(fn, totalBlocks, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

// allocElemVMOutputLocked tries to reuse one of the preferred dead/donated mode-0 input buffers
// in-place (preserving exact CUdeviceptr across steps for CUDA Graph cache hits), falling back
// to allocating a fresh execution buffer on stream.
func (e *Executable) allocElemVMOutputLocked(
	step int,
	outShape shapes.Shape,
	prefNodes []*irNode,
	tryReuse func(step int, outShape shapes.Shape, candidates ...*irNode) *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (*Buffer, error) {
	if len(prefNodes) > 0 {
		if reused := tryReuse(step, outShape, prefNodes...); reused != nil {
			return reused, nil
		}
	}
	return e.backend.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
}
