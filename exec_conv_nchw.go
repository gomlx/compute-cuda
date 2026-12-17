// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"runtime"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

// tryExecConv2DNCHWInContext accelerates 2D NCHW ([B, C, H, W]) forward convolutions with
// OIHW ([C_out, C_in/g, kH, kW]) kernels across Float32, Float64, Float16, and native BFloat16:
//  1. Zero-copy 1x1 pointwise (single GEMM for 1x1 spatial, strided-batched GEMM with strideA=0 otherwise).
//  2. Transposed 2D NCHW (InputDilation > 1, Stride == 1, KDilation == 1) via GEMM + zero-atomic col2im_2d_nchw.
//  3. Optional cuDNN TensorNCHW (zero filter transpose, zero im2col, supports grouped convs).
//  4. Coalesced im2col_2d_nchw + zero-transpose strided-batched GEMM (asymmetric pad / Float64 / nocudnn).
func (e *Executable) tryExecConv2DNCHWInContext(
	p convGeneralParams,
	input, kernel *Buffer,
	epBufs convEpilogueBufs,
	out *Buffer,
	deviceNum compute.DeviceNum,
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
	if dt == dtypes.Int32 && hasConvEpilogue(p, epBufs) {
		return false, nil
	}
	a := p.Axes
	isNCHW := a.InputBatch == 0 && a.InputChannels == 1 && len(a.InputSpatial) == 2 && a.InputSpatial[0] == 2 && a.InputSpatial[1] == 3 &&
		a.OutputBatch == 0 && a.OutputChannels == 1 && len(a.OutputSpatial) == 2 && a.OutputSpatial[0] == 2 && a.OutputSpatial[1] == 3
	isOIHW := a.KernelOutputChannels == 0 && a.KernelInputChannels == 1 && len(a.KernelSpatial) == 2 && a.KernelSpatial[0] == 2 && a.KernelSpatial[1] == 3
	if !isNCHW || !isOIHW {
		return false, nil
	}

	B := input.shape.Dimensions[0]
	cIn, iH, iW := input.shape.Dimensions[1], input.shape.Dimensions[2], input.shape.Dimensions[3]
	cOut, oH, oW := out.shape.Dimensions[1], out.shape.Dimensions[2], out.shape.Dimensions[3]
	kH, kW := kernel.shape.Dimensions[2], kernel.shape.Dimensions[3]
	gc := p.ChannelGroupCount
	if gc < 1 {
		gc = 1
	}

	sH, sW := uint32(1), uint32(1)
	if len(p.Strides) >= 2 {
		if p.Strides[0] > 0 {
			sH = uint32(p.Strides[0])
		}
		if p.Strides[1] > 0 {
			sW = uint32(p.Strides[1])
		}
	}
	var padH, padW, padHHigh, padWHigh int32
	if len(p.Paddings) >= 2 {
		padH = int32(p.Paddings[0][0])
		padHHigh = int32(p.Paddings[0][1])
		padW = int32(p.Paddings[1][0])
		padWHigh = int32(p.Paddings[1][1])
	}
	inDilH, inDilW := uint32(1), uint32(1)
	if len(p.InputDilations) >= 2 {
		if p.InputDilations[0] > 0 {
			inDilH = uint32(p.InputDilations[0])
		}
		if p.InputDilations[1] > 0 {
			inDilW = uint32(p.InputDilations[1])
		}
	}
	kDilH, kDilW := uint32(1), uint32(1)
	if len(p.KernelDilations) >= 2 {
		if p.KernelDilations[0] > 0 {
			kDilH = uint32(p.KernelDilations[0])
		}
		if p.KernelDilations[1] > 0 {
			kDilW = uint32(p.KernelDilations[1])
		}
	}

	accDT := dt
	if accDT == dtypes.Float16 || accDT == dtypes.BFloat16 {
		accDT = dtypes.Float32
	}

	// 1. Zero-copy 1x1 pointwise convolution (no im2col, no scratch, no transpose).
	if gc == 1 && kH == 1 && kW == 1 && sH == 1 && sW == 1 &&
		padH == 0 && padHHigh == 0 && padW == 0 && padWHigh == 0 &&
		inDilH == 1 && inDilW == 1 && kDilH == 1 && kDilW == 1 {
		outHW := oH * oW
		if dt == dtypes.Int32 {
			return true, e.execGemmStridedI32InContext(
				kernel, input, out,
				B, cOut, outHW, cIn,
				0, uint64(cIn)*uint64(outHW),
				stream,
			)
		}
		if outHW == 1 {
			// [B, cIn] @ [cOut, cIn]^T -> [B, cOut]
			if !epBufs.hasClamp() && (epBufs.bias != nil || epBufs.res != nil || p.Activation != compute.ActivationNone) {
				if ok, err := e.tryExecCuBLASLtGemmEpilogueInContext(input, kernel, out, epBufs.bias, epBufs.res, B, cOut, cIn, false, true, accDT, p.Activation, stream); err != nil {
					return true, err
				} else if ok {
					return true, nil
				}
			}
			if err := e.execCuBLASGemmInContext(input, kernel, out, 1, B, cOut, cIn, false, true, accDT, stream); err != nil {
				return true, err
			}
			return true, e.launchConvEpilogueInContext(p, out, epBufs, stream)
		}
		// Batched across B: out[b, cOut, outHW] = kernel[cOut, cIn] @ input[b, cIn, outHW] (strideA=0 broadcasts kernel).
		if err := e.execCuBLASGemmStridedInContext(
			kernel, input, out,
			B, cOut, outHW, cIn,
			false, false,
			int32(cIn), 0,
			int32(outHW), int64(cIn)*int64(outHW),
			accDT, stream,
		); err != nil {
			return true, err
		}
		return true, e.launchConvEpilogueInContext(p, out, epBufs, stream)
	}

	// 2. Transposed 2D NCHW convolution (InputDilation > 1, Stride == 1, KDilation == 1, gc == 1):
	//    Avoids (inDilH*inDilW)x zero-filled im2col and GEMM FLOPs.
	if dt != dtypes.Int32 && gc == 1 && (inDilH > 1 || inDilW > 1) && sH == 1 && sW == 1 && kDilH == 1 && kDilW == 1 {
		suffix, ok := ptx.DTypeSuffix(dt)
		if ok {
			// Transpose kernel [cOut, cIn, kH, kW] -> [cOut, kH, kW, cIn] == [cOut*kH*kW, cIn].
			wPerm := []int{0, 2, 3, 1}
			wBuf := kernel
			var wTemp *Buffer
			if !isIdentityPermIgnoringOnes(kernel.shape.Dimensions, wPerm) {
				var err error
				wTemp, err = e.transposeTempInContext(kernel, wPerm, deviceNum, stream)
				if err != nil {
					return true, err
				}
				defer func() { _ = wTemp.finalizeOnStreamInContextLocked(stream) }()
				wBuf = wTemp
			}
			inHW := iH * iW
			M := cOut * kH * kW
			colBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, B, M, inHW), stream)
			if err != nil {
				return true, err
			}
			defer func() { _ = colBuf.finalizeOnStreamInContextLocked(stream) }()

			// cols[b, cOut*kH*kW, inHW] = W_t[cOut*kH*kW, cIn] @ input[b, cIn, inHW]
			if err := e.execCuBLASGemmStridedInContext(
				wBuf, input, colBuf,
				B, M, inHW, cIn,
				false, false,
				int32(cIn), 0,
				int32(inHW), int64(cIn)*int64(inHW),
				accDT, stream,
			); err != nil {
				return true, err
			}

			colPtr, err := colBuf.devicePtrLocked()
			if err != nil {
				return true, err
			}
			outPtr, err := out.devicePtrLocked()
			if err != nil {
				return true, err
			}
			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, "col2im_2d_nchw_"+suffix)
			if err != nil {
				return true, err
			}
			spec := ptx.Col2Im2DNCHWSpec{
				Batch: uint32(B), InH: uint32(iH), InW: uint32(iW),
				OutH: uint32(oH), OutW: uint32(oW), COut: uint32(cOut),
				KH: uint32(kH), KW: uint32(kW),
				InDilH: inDilH, InDilW: inDilW,
				PadH: padH, PadW: padW,
			}
			total := uint64(out.shape.Size())
			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			ka.PushUint64(uint64(colPtr))
			ka.PushUint64(uint64(outPtr))
			ka.PushUint64(total)
			arena.PushValue(ka, spec)
			err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			if err != nil {
				return true, err
			}
			return true, e.launchConvEpilogueInContext(p, out, epBufs, stream)
		}
	}

	// 3. Optional cuDNN TensorNCHW (zero filter transpose, zero im2col, supports grouped convs).
	if handled, err := e.tryExecCuDNNConv2DNCHWInContext(p, input, kernel, out, stream); err != nil {
		return true, err
	} else if handled {
		return true, e.launchConvEpilogueInContext(p, out, epBufs, stream)
	}

	// 4. Coalesced im2col_2d_nchw + zero-transpose batched GEMM (handles asymmetric padding,
	//    Float64, and cuda:nocudnn for standard gc == 1 convs).
	if gc != 1 {
		return false, nil
	}
	K := cIn * kH * kW
	outHW := oH * oW
	colShape := shapes.Make(dt, B, K, outHW)
	colBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, colShape, stream)
	if err != nil {
		return true, err
	}
	defer func() { _ = colBuf.finalizeOnStreamInContextLocked(stream) }()

	inPtr, err := input.devicePtrLocked()
	if err != nil {
		return true, err
	}
	colPtr, err := colBuf.devicePtrLocked()
	if err != nil {
		return true, err
	}
	im2colFn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, fmt.Sprintf("im2col_2d_nchw_b%d", dt.Size()))
	if err != nil {
		return true, err
	}
	spec := ptx.Im2Col2DNHWCSpec{
		Batch: uint32(B), InH: uint32(iH), InW: uint32(iW), CIn: uint32(cIn),
		OutH: uint32(oH), OutW: uint32(oW), KH: uint32(kH), KW: uint32(kW),
		StrideH: sH, StrideW: sW, PadH: padH, PadW: padW,
		InDilH: inDilH, InDilW: inDilW, KDilH: kDilH, KDilW: kDilW,
	}
	total := uint64(colShape.Size())
	ka := arena.GetKernelArgs()
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(colPtr))
	ka.PushUint64(total)
	arena.PushValue(ka, spec)
	err = e.backend.api.LaunchKernel(im2colFn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	arena.PutKernelArgs(ka)
	if err != nil {
		return true, err
	}

	// out[b, cOut, outHW] = kernel[cOut, K] @ colBuf[b, K, outHW] (zero kernel & output transpose).
	if dt == dtypes.Int32 {
		return true, e.execGemmStridedI32InContext(
			kernel, colBuf, out,
			B, cOut, outHW, K,
			0, uint64(K)*uint64(outHW),
			stream,
		)
	}
	if err := e.execCuBLASGemmStridedInContext(
		kernel, colBuf, out,
		B, cOut, outHW, K,
		false, false,
		int32(K), 0,
		int32(outHW), int64(K)*int64(outHW),
		accDT, stream,
	); err != nil {
		return true, err
	}
	return true, e.launchConvEpilogueInContext(p, out, epBufs, stream)
}
