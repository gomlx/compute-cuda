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
	if len(outBufs) == 0 {
		return nil
	}
	n := uint64(outBufs[0].shape.Size())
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

	kname := ptx.ElemVMSingleKernelName(spec.Prog.Domain)
	launchCount := n
	if vec := ptx.ElemVMVecWidth(spec.Prog.Domain); canUseElemVMVec(spec, ptrs, n, vec) {
		kname = ptx.ElemVMVecKernelName(spec.Prog.Domain)
		if spec.Prog.Domain == ptx.ElemVMDomainF32 && spec.NumRegs > 0 && spec.NumRegs <= 8 {
			kname = "fused_elem_vm_vec_reg8_f32"
		}
		launchCount = n / vec
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleElemVM, kname)
	if err != nil {
		return err
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	arena.PushValue(ka, spec.Prog)
	arena.PushValue(ka, ptrs)
	ka.PushUint64(launchCount)

	blockSize := uint32(ptx.DefaultBlockSize)
	if launchCount <= 32 {
		blockSize = 32
	}
	grid := ptx.Grid1D(launchCount, blockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, blockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

// canUseElemVMVec returns true if fused_elem_vm_vec_<domain> (VEC elements/thread) can safely
// execute spec without out-of-bounds, unaligned vector accesses, or non-uniform broadcast indexing.
func canUseElemVMVec(spec fusedElemVMSpec, ptrs ptx.ElemVMPtrs, n, vec uint64) bool {
	if n < 1024 || n%vec != 0 {
		return false
	}
	for i := range spec.NumInputs {
		mode := spec.Prog.InModes[i]
		switch mode {
		case ptx.ElemVMModeFull:
			eb := ptx.ElemVMDTypeBytes(spec.Prog.InDTypes[i])
			if eb == 0 || ptrs.InPtrs[i]%(vec*eb) != 0 {
				return false
			}
		case ptx.ElemVMModeMod, ptx.ElemVMModeOuterInner:
			if uint64(spec.Prog.InParam1[i])%vec != 0 {
				return false
			}
			eb := ptx.ElemVMDTypeBytes(spec.Prog.InDTypes[i])
			if eb == 0 || ptrs.InPtrs[i]%(vec*eb) != 0 {
				return false
			}
		case ptx.ElemVMModeDiv, ptx.ElemVMModeDivMod:
			if uint64(spec.Prog.InParam1[i])%vec != 0 {
				return false
			}
		case ptx.ElemVMModeScalar:
			// Scalar splat: no vector alignment needed.
		default:
			return false
		}
	}
	for i := range len(spec.OutIDs) {
		eb := ptx.ElemVMDTypeBytes(spec.Prog.OutDTypes[i])
		if eb == 0 || ptrs.OutPtrs[i]%(vec*eb) != 0 {
			return false
		}
	}
	return true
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
		// Specialized zero-spill vectorized fast path for LogSumExp / softmax denominator:
		//   ReduceSum(Exp(Sub(x, scalar))) where x is contiguous F32/BF16/F16.
		if spec.Prog.Domain == ptx.ElemVMDomainF32 && spec.ReduceOutShape.DType == dtypes.Float32 && len(spec.SideOutIDs) == 0 {
			if xSlot, maxSlot, kname, ok := matchReduceSumExpSub(spec); ok {
				if err := e.backend.api.MemsetD8Async(reduceOutPtr, 0, 4, stream); err != nil {
					return err
				}
				fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleElemVMReduce, kname)
				if err != nil {
					return err
				}
				vecElems := uint64(4)
				if spec.Prog.InDTypes[xSlot] != ptx.ElemVMDTypeF32 {
					vecElems = 8
				}
				vecCount := (inSize + vecElems - 1) / vecElems
				gridX := uint32(min(uint64(256), (vecCount+255)/256))
				if gridX == 0 {
					gridX = 1
				}
				ka := arena.GetKernelArgs()
				defer arena.PutKernelArgs(ka)
				ka.PushUint64(ptrs.InPtrs[xSlot])
				ka.PushUint64(ptrs.InPtrs[maxSlot])
				ka.PushUint64(uint64(reduceOutPtr))
				ka.PushUint64(inSize)
				ka.PushUint32(uint32(spec.Prog.InDTypes[maxSlot]))
				err = e.backend.api.LaunchKernel(fn, gridX, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				return err
			}
		}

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

	redSpec, err := buildCollapsedReduceSpec(spec.InShape, spec.Axes)
	if err != nil {
		return err
	}

	var variant string
	var gridX, blockX uint32 = 1, ptx.DefaultBlockSize
	vec := ptx.ElemVMVecWidth(spec.Prog.Domain)
	if redSpec.RedSize <= 4 && outSize >= 32 && spec.Prog.NumInsts <= 6 {
		variant = "small"
		gridX = ptx.Grid1D(outSize, ptx.DefaultBlockSize)
	} else if canUseElemVMReduceWarpVec(spec, ptrs, redSpec, outSize, vec) {
		variant = "warp_vec"
		gridX = ptx.Grid1D(outSize, 8)
	} else if redSpec.RedSize <= 256 && outSize >= 8 {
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

// canUseElemVMReduceWarpVec reports whether fused_elem_vm_reduce_warp_vec_<domain> can safely
// execute spec: requires a contiguous trailing reduction whose length & outer strides are
// multiples of vec, up to 256 vectors per row, and vector-aligned ElemVM inputs/side-outputs.
func canUseElemVMReduceWarpVec(
	spec fusedElemVMReduceSpec,
	ptrs ptx.ElemVMPtrs,
	redSpec ptx.ReduceSpec,
	outSize, vec uint64,
) bool {
	if outSize < 8 || redSpec.RedRank != 1 || redSpec.RedInStrides[0] != 1 {
		return false
	}
	if redSpec.RedSize < vec || redSpec.RedSize%vec != 0 || redSpec.RedSize/vec > 256 {
		return false
	}
	for d := uint32(0); d < redSpec.OutRank; d++ {
		if redSpec.OutInStrides[d]%vec != 0 {
			return false
		}
	}
	for i := range spec.NumInputs {
		mode := spec.Prog.InModes[i]
		switch mode {
		case ptx.ElemVMModeFull:
			eb := ptx.ElemVMDTypeBytes(spec.Prog.InDTypes[i])
			if eb == 0 || ptrs.InPtrs[i]%(vec*eb) != 0 {
				return false
			}
		case ptx.ElemVMModeMod, ptx.ElemVMModeOuterInner:
			if uint64(spec.Prog.InParam1[i])%vec != 0 {
				return false
			}
			eb := ptx.ElemVMDTypeBytes(spec.Prog.InDTypes[i])
			if eb == 0 || ptrs.InPtrs[i]%(vec*eb) != 0 {
				return false
			}
		case ptx.ElemVMModeDiv, ptx.ElemVMModeDivMod:
			if uint64(spec.Prog.InParam1[i])%vec != 0 {
				return false
			}
		case ptx.ElemVMModeScalar:
		default:
			return false
		}
	}
	for i := range len(spec.SideOutIDs) {
		eb := ptx.ElemVMDTypeBytes(spec.Prog.OutDTypes[i])
		if eb == 0 || ptrs.OutPtrs[i]%(vec*eb) != 0 {
			return false
		}
	}
	return true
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

// matchReduceSumExpSub recognizes full-tensor `ReduceSum(Exp(Sub(x, scalar)))` programs
// (with optional VMOpCopy register moves) where x is a contiguous F32/BF16/F16 input and
// scalar is a mode-1 scalar F32/BF16/F16 input, returning (xSlot, maxSlot, kernelName, true).
func matchReduceSumExpSub(spec fusedElemVMReduceSpec) (xSlot, maxSlot int, kname string, ok bool) {
	prog := spec.Prog
	if spec.NumInputs != 2 || prog.NumInsts < 4 || prog.NumInsts > 8 {
		return 0, 0, "", false
	}
	const (
		tagUnknown = 0
		tagInput   = 1
		tagSub     = 2
		tagExp     = 3
	)
	var tag [ptx.ElemVMMaxRegs]uint8
	var slotOf [ptx.ElemVMMaxRegs]int
	xSlot, maxSlot = -1, -1

	for pc := range int(prog.NumInsts) {
		inst := prog.Insts[pc]
		op := uint8(inst & 0xFF)
		dst := uint8((inst >> 8) & 0xFF)
		src0 := uint8((inst >> 16) & 0xFF)
		src1 := uint8((inst >> 24) & 0xFF)
		if int(dst) >= ptx.ElemVMMaxRegs {
			return 0, 0, "", false
		}
		switch op {
		case ptx.VMOpLoadInput:
			if int(src0) >= spec.NumInputs {
				return 0, 0, "", false
			}
			tag[dst] = tagInput
			slotOf[dst] = int(src0)
		case ptx.VMOpCopy:
			if int(src0) >= ptx.ElemVMMaxRegs {
				return 0, 0, "", false
			}
			tag[dst] = tag[src0]
			slotOf[dst] = slotOf[src0]
		case ptx.VMOpSub:
			if int(src0) >= ptx.ElemVMMaxRegs || int(src1) >= ptx.ElemVMMaxRegs {
				return 0, 0, "", false
			}
			if tag[src0] != tagInput || tag[src1] != tagInput || xSlot >= 0 {
				return 0, 0, "", false
			}
			xs, ms := slotOf[src0], slotOf[src1]
			if prog.InModes[xs] != ptx.ElemVMModeFull || prog.InModes[ms] != ptx.ElemVMModeScalar {
				return 0, 0, "", false
			}
			xSlot, maxSlot = xs, ms
			tag[dst] = tagSub
		case ptx.VMOpExp:
			if int(src0) >= ptx.ElemVMMaxRegs || tag[src0] != tagSub {
				return 0, 0, "", false
			}
			tag[dst] = tagExp
		default:
			return 0, 0, "", false
		}
	}
	if xSlot < 0 || maxSlot < 0 || int(spec.ReduceReg) >= ptx.ElemVMMaxRegs || tag[spec.ReduceReg] != tagExp {
		return 0, 0, "", false
	}
	switch prog.InDTypes[maxSlot] {
	case ptx.ElemVMDTypeF32, ptx.ElemVMDTypeBF16, ptx.ElemVMDTypeF16:
	default:
		return 0, 0, "", false
	}
	switch prog.InDTypes[xSlot] {
	case ptx.ElemVMDTypeF32:
		return xSlot, maxSlot, "fused_reduce_sum_exp_sub_f32", true
	case ptx.ElemVMDTypeBF16:
		return xSlot, maxSlot, "fused_reduce_sum_exp_sub_bf16", true
	case ptx.ElemVMDTypeF16:
		return xSlot, maxSlot, "fused_reduce_sum_exp_sub_f16", true
	default:
		return 0, 0, "", false
	}
}
