// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"runtime"

	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
)

// tryExecConv2DDepthwiseInContext accelerates 2D depthwise convolutions (ChannelGroupCount == C_in,
// KernelInputChannels == 1, BatchGroupCount == 1, unit input dilation) in both NCHW ([B, C, H, W])
// and NHWC ([B, H, W, C]) layouts across Float32, Float64, Float16, BFloat16, and Int32 with zero
// im2col scratch and zero kernel/output transposes.
func (e *Executable) tryExecConv2DDepthwiseInContext(
	p convGeneralParams,
	input, kernel *Buffer,
	epBufs convEpilogueBufs,
	out *Buffer,
	stream driver.Stream,
) (bool, error) {
	if out.shape.Rank() != 4 || input.shape.Rank() != 4 || kernel.shape.Rank() != 4 {
		return false, nil
	}
	if p.BatchGroupCount != 1 {
		return false, nil
	}
	dt := out.shape.DType
	if input.shape.DType != dt || kernel.shape.DType != dt {
		return false, nil
	}
	var suffix string
	accBytes := 4
	switch dt {
	case dtypes.Float32:
		suffix = "f32"
	case dtypes.Float64:
		suffix = "f64"
		accBytes = 8
	case dtypes.Float16:
		suffix = "f16"
	case dtypes.BFloat16:
		suffix = "bf16"
	case dtypes.Int32:
		suffix = "i32"
	default:
		return false, nil
	}

	a := p.Axes
	if len(a.InputSpatial) != 2 || len(a.OutputSpatial) != 2 || len(a.KernelSpatial) != 2 {
		return false, nil
	}
	isNCHW := a.InputBatch == 0 && a.InputChannels == 1 && a.InputSpatial[0] == 2 && a.InputSpatial[1] == 3 &&
		a.OutputBatch == 0 && a.OutputChannels == 1 && a.OutputSpatial[0] == 2 && a.OutputSpatial[1] == 3
	isNHWC := a.InputBatch == 0 && a.InputChannels == 3 && a.InputSpatial[0] == 1 && a.InputSpatial[1] == 2 &&
		a.OutputBatch == 0 && a.OutputChannels == 3 && a.OutputSpatial[0] == 1 && a.OutputSpatial[1] == 2
	if !isNCHW && !isNHWC {
		return false, nil
	}
	if dt == dtypes.Int32 && hasConvEpilogue(p, epBufs) {
		return false, nil
	}

	cIn := input.shape.Dimensions[a.InputChannels]
	cOut := out.shape.Dimensions[a.OutputChannels]
	kIn := kernel.shape.Dimensions[a.KernelInputChannels]
	if cIn <= 0 || cOut <= 0 || kIn != 1 || p.ChannelGroupCount != cIn || cOut%cIn != 0 {
		return false, nil
	}

	// Require unit input dilation for the direct 2D depthwise kernels.
	for _, d := range p.InputDilations {
		if d > 1 {
			return false, nil
		}
	}

	sH, sW := 1, 1
	if len(p.Strides) >= 2 {
		if p.Strides[0] > 0 {
			sH = p.Strides[0]
		}
		if p.Strides[1] > 0 {
			sW = p.Strides[1]
		}
	}
	var padH, padW int
	if len(p.Paddings) >= 2 {
		padH = p.Paddings[0][0]
		padW = p.Paddings[1][0]
	}
	kDilH, kDilW := 1, 1
	if len(p.KernelDilations) >= 2 {
		if p.KernelDilations[0] > 0 {
			kDilH = p.KernelDilations[0]
		}
		if p.KernelDilations[1] > 0 {
			kDilW = p.KernelDilations[1]
		}
	}

	B := out.shape.Dimensions[0]
	iH := input.shape.Dimensions[a.InputSpatial[0]]
	iW := input.shape.Dimensions[a.InputSpatial[1]]
	oH := out.shape.Dimensions[a.OutputSpatial[0]]
	oW := out.shape.Dimensions[a.OutputSpatial[1]]
	kH := kernel.shape.Dimensions[a.KernelSpatial[0]]
	kW := kernel.shape.Dimensions[a.KernelSpatial[1]]
	mult := cOut / cIn

	kStrides := ptx.RowMajorStrides(kernel.shape.Dimensions)
	spec := ptx.Conv2DDepthwiseSpec{
		KSpHStride:  kStrides[a.KernelSpatial[0]],
		KSpWStride:  kStrides[a.KernelSpatial[1]],
		KChanStride: kStrides[a.KernelOutputChannels],
		Batch:       uint32(B),
		InH:         uint32(iH),
		InW:         uint32(iW),
		OutH:        uint32(oH),
		OutW:        uint32(oW),
		CIn:         uint32(cIn),
		COut:        uint32(cOut),
		Mult:        uint32(mult),
		KH:          uint32(kH),
		KW:          uint32(kW),
		StrideH:     uint32(sH),
		StrideW:     uint32(sW),
		PadH:        int32(padH),
		PadW:        int32(padW),
		KDilH:       uint32(kDilH),
		KDilW:       uint32(kDilW),
	}

	inPtr, err := input.devicePtrLocked()
	if err != nil {
		return true, err
	}
	kPtr, err := kernel.devicePtrLocked()
	if err != nil {
		return true, err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return true, err
	}

	if isNCHW {
		biasPtr, resPtr, clampMinPtr, clampMaxPtr, err := epBufs.devicePtrsLocked()
		if err != nil {
			return true, err
		}
		ep := buildConvEpilogueSpec(p, epBufs)

		blockX := 32
		if oW <= 16 {
			blockX = 16
		}
		blockY := min(8, max(2, (oH+3)/4))
		calcSmem := func(bx, by int) int {
			smemW := (bx-1)*sW + (kW-1)*kDilW + 1
			smemH := (by*4-1)*sH + (kH-1)*kDilH + 1
			return (smemH*smemW + kH*kW) * accBytes
		}
		const maxDW2DSmemBytes = 24576
		smemBytes := calcSmem(blockX, blockY)
		for smemBytes > maxDW2DSmemBytes && blockY > 2 {
			blockY--
			smemBytes = calcSmem(blockX, blockY)
		}
		if (oW >= 5 || oH >= 5) && smemBytes <= maxDW2DSmemBytes && uint64(B)*uint64(cOut) <= 0xFFFFFFFF {
			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, "conv2d_depthwise_nchw_smem_"+suffix)
			if err != nil {
				return true, err
			}
			tileW := blockX
			tileH := blockY * 4
			gridX := uint32((oW + tileW - 1) / tileW)
			gridY := uint32((oH + tileH - 1) / tileH)
			gridZ := uint32(B * cOut)
			if gridZ > 65535 {
				gridZ = 65535
			}
			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			ka.PushUint64(uint64(inPtr))
			ka.PushUint64(uint64(kPtr))
			ka.PushUint64(uint64(biasPtr))
			ka.PushUint64(uint64(resPtr))
			ka.PushUint64(uint64(clampMinPtr))
			ka.PushUint64(uint64(clampMaxPtr))
			ka.PushUint64(uint64(outPtr))
			arena.PushValue(ka, spec)
			arena.PushValue(ka, ep)
			err = e.backend.api.LaunchKernel(fn, gridX, gridY, gridZ, uint32(blockX), uint32(blockY), 1, uint32(smemBytes), stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return true, err
		}

		total := uint64(out.shape.Size())
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, "conv2d_depthwise_nchw_"+suffix)
		if err != nil {
			return true, err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(inPtr))
		ka.PushUint64(uint64(kPtr))
		ka.PushUint64(uint64(biasPtr))
		ka.PushUint64(uint64(resPtr))
		ka.PushUint64(uint64(clampMinPtr))
		ka.PushUint64(uint64(clampMaxPtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(total)
		arena.PushValue(ka, spec)
		arena.PushValue(ka, ep)
		err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return true, err
	}

	// NHWC path (all kernels apply fused bias/residual/activation/clamp in-register).
	biasPtr, resPtr, clampMinPtr, clampMaxPtr, err := epBufs.devicePtrsLocked()
	if err != nil {
		return true, err
	}
	ep := buildConvEpilogueSpec(p, epBufs)
	aligned16 := uint64(inPtr)%16 == 0 && uint64(kPtr)%16 == 0 && uint64(outPtr)%16 == 0 &&
		(biasPtr == 0 || uint64(biasPtr)%16 == 0) && (resPtr == 0 || uint64(resPtr)%16 == 0)

	if mult == 1 && spec.KChanStride == 1 && aligned16 {
		if dt == dtypes.Float32 && cOut%4 == 0 && spec.KSpHStride%4 == 0 && spec.KSpWStride%4 == 0 && oH <= 65535 {
			cVec := uint64(cOut / 4)
			wTiles := uint64((oW + 3) / 4)
			if work := wTiles * cVec; work <= 0xFFFFFFFF {
				fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, "conv2d_depthwise_nhwc_vec4_f32")
				if err != nil {
					return true, err
				}
				gridZ := uint32(B)
				if gridZ > 65535 {
					gridZ = 65535
				}
				ka := arena.GetKernelArgs()
				defer arena.PutKernelArgs(ka)
				ka.PushUint64(uint64(inPtr))
				ka.PushUint64(uint64(kPtr))
				ka.PushUint64(uint64(biasPtr))
				ka.PushUint64(uint64(resPtr))
				ka.PushUint64(uint64(clampMinPtr))
				ka.PushUint64(uint64(clampMaxPtr))
				ka.PushUint64(uint64(outPtr))
				arena.PushValue(ka, spec)
				arena.PushValue(ka, ep)
				err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(work, ptx.DefaultBlockSize), uint32(oH), gridZ, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				return true, err
			}
		}
		if (dt == dtypes.Float16 || dt == dtypes.BFloat16) && cOut%8 == 0 && spec.KSpHStride%8 == 0 && spec.KSpWStride%8 == 0 && oH <= 65535 {
			cVec := uint64(cOut / 8)
			wTiles := uint64((oW + 1) / 2)
			if work := wTiles * cVec; work <= 0xFFFFFFFF {
				kname := "conv2d_depthwise_nhwc_vec8_f16"
				if dt == dtypes.BFloat16 {
					kname = "conv2d_depthwise_nhwc_vec8_bf16"
				}
				fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, kname)
				if err != nil {
					return true, err
				}
				gridZ := uint32(B)
				if gridZ > 65535 {
					gridZ = 65535
				}
				ka := arena.GetKernelArgs()
				defer arena.PutKernelArgs(ka)
				ka.PushUint64(uint64(inPtr))
				ka.PushUint64(uint64(kPtr))
				ka.PushUint64(uint64(biasPtr))
				ka.PushUint64(uint64(resPtr))
				ka.PushUint64(uint64(clampMinPtr))
				ka.PushUint64(uint64(clampMaxPtr))
				ka.PushUint64(uint64(outPtr))
				arena.PushValue(ka, spec)
				arena.PushValue(ka, ep)
				err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(work, ptx.DefaultBlockSize), uint32(oH), gridZ, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				return true, err
			}
		}
		if dt == dtypes.Float64 && cOut%2 == 0 && spec.KSpHStride%2 == 0 && spec.KSpWStride%2 == 0 {
			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, "conv2d_depthwise_nhwc_vec2_f64")
			if err != nil {
				return true, err
			}
			totalVec := uint64(out.shape.Size() / 2)
			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			ka.PushUint64(uint64(inPtr))
			ka.PushUint64(uint64(kPtr))
			ka.PushUint64(uint64(biasPtr))
			ka.PushUint64(uint64(resPtr))
			ka.PushUint64(uint64(clampMinPtr))
			ka.PushUint64(uint64(clampMaxPtr))
			ka.PushUint64(uint64(outPtr))
			ka.PushUint64(totalVec)
			arena.PushValue(ka, spec)
			arena.PushValue(ka, ep)
			err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(totalVec, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return true, err
		}
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, "conv2d_depthwise_nhwc_"+suffix)
	if err != nil {
		return true, err
	}
	total := uint64(out.shape.Size())
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(kPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(resPtr))
	ka.PushUint64(uint64(clampMinPtr))
	ka.PushUint64(uint64(clampMaxPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(total)
	arena.PushValue(ka, spec)
	arena.PushValue(ka, ep)
	err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return true, err
}
