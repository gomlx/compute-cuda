// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"runtime"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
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
	n := uint64(spec.Shape.Size())
	if n == 0 {
		return nil
	}

	var ptrs ptx.ElemVMPtrs
	for i := range spec.NumInputs {
		ptrs.InPtrs[i] = inPtrs[i]
	}
	for i := range outBufs {
		p, err := outBufs[i].devicePtrLocked()
		if err != nil {
			return err
		}
		ptrs.OutPtrs[i] = uint64(p)
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleElemVM, ptx.ElemVMSingleKernelName(spec.Prog.Domain))
	if err != nil {
		return err
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	arena.PushValue(ka, spec.Prog)
	arena.PushValue(ka, ptrs)
	ka.PushUint64(n)

	grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

// execFusedMultiElemVMInContext launches the horizontally batched multi-tensor VM kernel
// `fused_multi_tensor_vm` (kernels/gomlx/elem_vm.cu), executing up to 24 independent tensors
// sharing spec.Prog in ONE single GPU kernel launch with zero H2D descriptor upload.
func (e *Executable) execFusedMultiElemVMInContext(
	spec fusedMultiElemVMSpec,
	inPtrs []uint64,
	itemOutBufs [][]*Buffer,
	stream driver.Stream,
) error {
	var batch ptx.ElemVMMultiBatch
	batch.VarSlotMap = spec.VarSlotMap
	batch.NumItems = uint32(len(spec.Items))

	for slot := range spec.NumProgIn {
		if spec.VarSlotMap[slot] == ptx.ElemVMSharedSlotMark {
			batch.SharedInPtrs[slot] = inPtrs[spec.SharedInSlot[slot]]
		}
	}

	var totalBlocks uint32
	for itemI, item := range spec.Items {
		var mi ptx.ElemVMMultiItem
		mi.N = item.N
		blocks := uint32((uint64(item.N) + uint64(ptx.DefaultBlockSize) - 1) / uint64(ptx.DefaultBlockSize))
		if blocks == 0 {
			blocks = 1
		}
		totalBlocks += blocks
		mi.BlockEnd = totalBlocks

		for vSlot, leadInIdx := range item.VarInSlots {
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

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleElemVM, ptx.ElemVMMultiKernelName(spec.Prog.Domain))
	if err != nil {
		return err
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	arena.PushValue(ka, spec.Prog)
	arena.PushValue(ka, batch)

	err = e.backend.api.LaunchKernel(fn, totalBlocks, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

// execFusedElemVMReduceInContext launches `fused_elem_vm_reduce_{small,warp,block}_<domain>`
// (kernels/gomlx/elem_vm_reduce.cu), evaluating spec.Prog on the fly across spec.Axes and
// storing any side outputs while writing the reduced result directly to reduceOutBuf.
func (e *Executable) execFusedElemVMReduceInContext(
	spec fusedElemVMReduceSpec,
	inPtrs []uint64,
	sideOutBufs []*Buffer,
	reduceOutBuf *Buffer,
	stream driver.Stream,
) error {
	outSize := uint64(spec.ReduceOutShape.Size())
	if outSize == 0 {
		return nil
	}

	var ptrs ptx.ElemVMPtrs
	for i := range spec.NumInputs {
		ptrs.InPtrs[i] = inPtrs[i]
	}
	for i, ob := range sideOutBufs {
		p, err := ob.devicePtrLocked()
		if err != nil {
			return err
		}
		ptrs.OutPtrs[i] = uint64(p)
	}
	reduceOutPtr, err := reduceOutBuf.devicePtrLocked()
	if err != nil {
		return err
	}

	redMeta := uint32(spec.ReduceReg) | (uint32(spec.ReduceOutDType) << 8)

	// Fast path: multi-block full RED_SUM via atomicAdd for large scalar reductions
	// (saturating all SMs instead of serializing on a single block).
	inSize := uint64(spec.InShape.Size())
	if outSize == 1 && inSize > 512 && spec.ReduceOp == ptx.ReduceOpSum {
		var atomicBytes uintptr
		switch spec.ReduceOutShape.DType {
		case dtypes.Float32, dtypes.Int32, dtypes.Uint32:
			atomicBytes = 4
		case dtypes.Float64, dtypes.Int64, dtypes.Uint64:
			atomicBytes = 8
		}
		if atomicBytes > 0 {
			if err := e.backend.api.MemsetD8Async(reduceOutPtr, 0, atomicBytes, stream); err != nil {
				return err
			}
			kname := ptx.ElemVMReduceKernelName("all", spec.Prog.Domain)
			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleElemVMReduce, kname)
			if err != nil {
				return err
			}
			gridX := uint32(min(uint64(256), (inSize+255)/256))
			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			arena.PushValue(ka, spec.Prog)
			arena.PushValue(ka, ptrs)
			ka.PushUint64(uint64(reduceOutPtr))
			ka.PushUint64(inSize)
			ka.PushUint32(redMeta)
			err = e.backend.api.LaunchKernel(fn, gridX, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return err
		}
	}

	redSpec := buildCollapsedReduceSpec(spec.InShape, spec.Axes)

	var variant string
	var gridX, blockX uint32 = 1, ptx.DefaultBlockSize
	if redSpec.RedSize <= 4 && outSize >= 32 && spec.Prog.NumInsts <= 6 {
		variant = "small"
		gridX = ptx.Grid1D(outSize, ptx.DefaultBlockSize)
	} else if redSpec.RedSize <= 32 && outSize >= 8 {
		variant = "warp"
		gridX = ptx.Grid1D(outSize, 8)
	} else {
		variant = "block"
		gridX = uint32(min(outSize, uint64(65535)))
		switch {
		case redSpec.RedSize <= 64:
			blockX = 64
		case redSpec.RedSize <= 128:
			blockX = 128
		default:
			blockX = ptx.DefaultBlockSize
		}
	}

	kname := ptx.ElemVMReduceKernelName(variant, spec.Prog.Domain)
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleElemVMReduce, kname)
	if err != nil {
		return err
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	arena.PushValue(ka, spec.Prog)
	arena.PushValue(ka, ptrs)
	ka.PushUint64(uint64(reduceOutPtr))
	ka.PushUint64(outSize)
	ka.PushUint32(spec.ReduceOp)
	ka.PushUint32(redMeta)
	arena.PushValue(ka, redSpec)

	err = e.backend.api.LaunchKernel(fn, gridX, 1, 1, blockX, 1, 1, 0, stream, ka.ParamsPtr())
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
