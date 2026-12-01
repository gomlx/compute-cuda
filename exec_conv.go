// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"math"
	"runtime"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

func (e *Executable) execConvGeneralInContext(node *irNode, input, kernel, out *Buffer, deviceNum compute.DeviceNum, stream driver.Stream) error {
	if out.shape.IsZeroSize() {
		return nil
	}
	p := node.data.(convGeneralParams)
	rank := out.shape.Rank()
	spatialRank := rank - 2
	if rank > ptx.MaxBroadcastRank || spatialRank > ptx.MaxSpatialRank {
		return errors.Errorf("backend %q: ConvGeneral rank %d (spatial %d) exceeds limits", BackendName, rank, spatialRank)
	}
	if input.shape.IsZeroSize() || kernel.shape.IsZeroSize() {
		outPtr, err := out.devicePtrLocked()
		if err != nil {
			return err
		}
		return e.backend.api.MemsetD8Async(outPtr, 0, uintptr(out.shape.ByteSize()), stream)
	}

	dt := out.shape.DType
	nativeBF16 := e.backend.devCtx.Info().SupportsNativeBF16()
	canUseIm2ColGEMM := p.batchGroupCount == 1 &&
		(dt == dtypes.Float32 || dt == dtypes.Float64 || dt == dtypes.Float16 || (dt == dtypes.BFloat16 && nativeBF16)) &&
		(p.channelGroupCount == 1 || rank < ptx.MaxBroadcastRank)

	if canUseIm2ColGEMM {
		if handled, err := e.tryExecConv2DNHWCInContext(p, input, kernel, out, deviceNum, stream); err != nil || handled {
			return err
		}
		return e.execConvIm2ColGEMMInContext(p, input, kernel, out, deviceNum, stream)
	}
	return e.execConvDirectInContext(p, input, kernel, out, stream)
}

func (e *Executable) launchIm2Col2DNHWCInContext(
	inBuf, colBuf *Buffer,
	spec ptx.Im2Col2DNHWCSpec,
	stream driver.Stream,
) error {
	inPtr, err := inBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	colPtr, err := colBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	elemBytes := inBuf.shape.DType.Size()
	total := uint64(colBuf.shape.Size())
	kname := fmt.Sprintf("im2col_2d_nhwc_b%d", elemBytes)
	if elemBytes == 4 && spec.CIn%4 == 0 && uint64(inPtr)%16 == 0 && uint64(colPtr)%16 == 0 {
		kname = "im2col_2d_nhwc_vec4_f32"
		total /= 4
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, kname)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(colPtr))
	ka.PushUint64(total)
	arena.PushValue(ka, spec)
	err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

// tryExecConv2DNHWCInContext accelerates the two dominant 2D NHWC/HWIO convolution patterns:
//  1. Forward & dInput: input[B,iH,iW,C_in] * kernel[kH,kW,C_in,C_out] (or HWOI) -> out[B,oH,oW,C_out]
//     using 100% coalesced 32-bit/float4 im2col_2d_nhwc into [B*oH*oW, kH*kW*C_in] and zero-transpose
//     cuBLAS GEMM when kernel is HWIO (or tiny kernel transpose when HWOI for dInput).
//  2. Weight gradient (dKernel): input[B,iH,iW,C_in] * dOut[B,oH,oW,C_out] -> dK[kH,kW,C_in,C_out]
//     using im2col_2d_nhwc into col[B*oH*oW, kH*kW*C_in] + single cuBLAS col^T @ dOut GEMM with
//     ZERO transpose of dOut and ZERO transpose of dK.
func (e *Executable) tryExecConv2DNHWCInContext(
	p convGeneralParams,
	input, kernel, out *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (bool, error) {
	if out.shape.Rank() != 4 || p.channelGroupCount != 1 || p.batchGroupCount != 1 {
		return false, nil
	}
	dt := out.shape.DType
	elemBytes := dt.Size()
	if elemBytes != 2 && elemBytes != 4 {
		return false, nil
	}
	axes := p.axes
	accDT := dt
	if accDT == dtypes.Float16 || accDT == dtypes.BFloat16 {
		accDT = dtypes.Float32
	}

	getU32 := func(s []int, idx int, def uint32) uint32 {
		if idx < len(s) && s[idx] > 0 {
			return uint32(s[idx])
		}
		return def
	}
	var padH, padW int32
	if len(p.paddings) >= 2 {
		padH = int32(p.paddings[0][0])
		padW = int32(p.paddings[1][0])
	}
	sH, sW := getU32(p.strides, 0, 1), getU32(p.strides, 1, 1)
	inDilH, inDilW := getU32(p.inputDilations, 0, 1), getU32(p.inputDilations, 1, 1)
	kDilH, kDilW := getU32(p.kernelDilations, 0, 1), getU32(p.kernelDilations, 1, 1)

	// Pattern 1: NHWC input -> NHWC output with spatial-first kernel [kH, kW, C_in/C_out, C_out/C_in].
	isNHWCIn := axes.InputBatch == 0 && axes.InputSpatial[0] == 1 && axes.InputSpatial[1] == 2 && axes.InputChannels == 3
	isNHWCOut := axes.OutputBatch == 0 && axes.OutputSpatial[0] == 1 && axes.OutputSpatial[1] == 2 && axes.OutputChannels == 3
	isHWIO := axes.KernelSpatial[0] == 0 && axes.KernelSpatial[1] == 1 && axes.KernelInputChannels == 2 && axes.KernelOutputChannels == 3
	isHWOI := axes.KernelSpatial[0] == 0 && axes.KernelSpatial[1] == 1 && axes.KernelOutputChannels == 2 && axes.KernelInputChannels == 3
	if isNHWCIn && isNHWCOut && (isHWIO || isHWOI) {
		B := input.shape.Dimensions[0]
		iH, iW, cIn := input.shape.Dimensions[1], input.shape.Dimensions[2], input.shape.Dimensions[3]
		oH, oW, cOut := out.shape.Dimensions[1], out.shape.Dimensions[2], out.shape.Dimensions[3]
		kH, kW := kernel.shape.Dimensions[0], kernel.shape.Dimensions[1]
		M := B * oH * oW
		K := kH * kW * cIn
		N := cOut

		var temps []*Buffer
		defer func() { e.freeTempsInContext(temps, stream) }()

		colBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, M, K), stream)
		if err != nil {
			return true, err
		}
		temps = append(temps, colBuf)

		spec := ptx.Im2Col2DNHWCSpec{
			Batch: uint32(B), InH: uint32(iH), InW: uint32(iW), CIn: uint32(cIn),
			OutH: uint32(oH), OutW: uint32(oW), KH: uint32(kH), KW: uint32(kW),
			StrideH: sH, StrideW: sW, PadH: padH, PadW: padW,
			InDilH: inDilH, InDilW: inDilW, KDilH: kDilH, KDilW: kDilW,
		}
		if err := e.launchIm2Col2DNHWCInContext(input, colBuf, spec, stream); err != nil {
			return true, err
		}

		wBuf := kernel
		rhsTrans := false
		if isHWOI {
			// dInput: kernel is [kH, kW, C_out, C_in] -> transpose tiny kernel to [kH, kW, C_in, C_out] = [K, N].
			kPerm := []int{0, 1, 3, 2}
			if !isIdentityPermIgnoringOnes(kernel.shape.Dimensions, kPerm) {
				tmp, err := e.transposeTempInContext(kernel, kPerm, deviceNum, stream)
				if err != nil {
					return true, err
				}
				temps = append(temps, tmp)
				wBuf = tmp
			}
		}
		return true, e.execCuBLASGemmInContext(colBuf, wBuf, out, 1, M, N, K, false, rhsTrans, accDT, stream)
	}

	// Pattern 2: 2D NHWC weight gradient (dKernel):
	//   input (x):  [B, iH, iW, C_in] with InputBatch=3, InputSpatial=[1,2], InputChannels=0
	//   kernel (v): [B, oH, oW, C_out] with KernelInputChannels=0, KernelSpatial=[1,2], KernelOutputChannels=3
	//   out (dK):   [kH, kW, C_in, C_out] with OutputSpatial=[0,1], OutputBatch=2, OutputChannels=3
	isDKernel := axes.InputChannels == 0 && axes.InputSpatial[0] == 1 && axes.InputSpatial[1] == 2 && axes.InputBatch == 3 &&
		axes.KernelInputChannels == 0 && axes.KernelSpatial[0] == 1 && axes.KernelSpatial[1] == 2 && axes.KernelOutputChannels == 3 &&
		axes.OutputSpatial[0] == 0 && axes.OutputSpatial[1] == 1 && axes.OutputBatch == 2 && axes.OutputChannels == 3
	if isDKernel {
		B := input.shape.Dimensions[0]
		iH, iW, cIn := input.shape.Dimensions[1], input.shape.Dimensions[2], input.shape.Dimensions[3]
		vH, vW, cOut := kernel.shape.Dimensions[1], kernel.shape.Dimensions[2], kernel.shape.Dimensions[3]
		kH, kW := out.shape.Dimensions[0], out.shape.Dimensions[1]
		Mv := B * vH * vW
		Kdk := kH * kW * cIn
		N := cOut

		colBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, Mv, Kdk), stream)
		if err != nil {
			return true, err
		}
		defer func() { _ = colBuf.finalizeOnStreamInContextLocked(stream) }()

		// In dKernel: pos = kh * stride + oh * kDil - padLow, so swap (stride <-> kDil) for im2col_2d_nhwc.
		spec := ptx.Im2Col2DNHWCSpec{
			Batch: uint32(B), InH: uint32(iH), InW: uint32(iW), CIn: uint32(cIn),
			OutH: uint32(vH), OutW: uint32(vW), KH: uint32(kH), KW: uint32(kW),
			StrideH: kDilH, StrideW: kDilW, PadH: padH, PadW: padW,
			InDilH: inDilH, InDilW: inDilW, KDilH: sH, KDilW: sW,
		}
		if err := e.launchIm2Col2DNHWCInContext(input, colBuf, spec, stream); err != nil {
			return true, err
		}
		// out[Kdk, N] = colBuf[Mv, Kdk]^T @ kernel[Mv, N] (zero transpose of kernel or out!).
		return true, e.execCuBLASGemmInContext(colBuf, kernel, out, 1, Kdk, N, Mv, true, false, accDT, stream)
	}

	return false, nil
}

func (e *Executable) execConvIm2ColGEMMInContext(p convGeneralParams, input, kernel, out *Buffer, deviceNum compute.DeviceNum, stream driver.Stream) error {
	rank := out.shape.Rank()
	spatialRank := rank - 2
	axes := p.axes
	inStrides := ptx.RowMajorStrides(input.shape.Dimensions)

	gc := p.channelGroupCount
	bOut := out.shape.Dimensions[axes.OutputBatch]
	cOut := out.shape.Dimensions[axes.OutputChannels]
	cOutPerGroup := cOut / gc
	cInPerGroup := kernel.shape.Dimensions[axes.KernelInputChannels]

	outSpSize := 1
	kSpSize := 1
	var spec ptx.Im2ColSpec
	spec.SpatialRank = uint32(spatialRank)
	spec.ChanGroups = uint32(gc)
	spec.InBatchStride = inStrides[axes.InputBatch]
	spec.InChanStride = inStrides[axes.InputChannels]
	spec.BatchOut = uint64(bOut)
	spec.CInPerGroup = uint64(cInPerGroup)

	for s := range spatialRank {
		oDim := out.shape.Dimensions[axes.OutputSpatial[s]]
		kDim := kernel.shape.Dimensions[axes.KernelSpatial[s]]
		iDim := input.shape.Dimensions[axes.InputSpatial[s]]
		outSpSize *= oDim
		kSpSize *= kDim
		spec.OutSpatialDims[s] = uint64(oDim)
		spec.KSpatialDims[s] = uint64(kDim)
		spec.InSpatialDims[s] = uint64(iDim)
		spec.InSpatialStrides[s] = inStrides[axes.InputSpatial[s]]
		if len(p.strides) > 0 {
			spec.Strides[s] = uint64(p.strides[s])
		} else {
			spec.Strides[s] = 1
		}
		if len(p.paddings) > 0 {
			spec.PadLow[s] = int64(p.paddings[s][0])
		}
		if len(p.inputDilations) > 0 {
			spec.InDilations[s] = uint64(p.inputDilations[s])
		} else {
			spec.InDilations[s] = 1
		}
		if len(p.kernelDilations) > 0 {
			spec.KDilations[s] = uint64(p.kernelDilations[s])
		} else {
			spec.KDilations[s] = 1
		}
	}
	spec.OutSpSize = uint64(outSpSize)
	spec.KSpSize = uint64(kSpSize)

	M := bOut * outSpSize
	K := cInPerGroup * kSpSize
	N := cOutPerGroup

	var temps []*Buffer
	defer func() { e.freeTempsInContext(temps, stream) }()

	// 1. Run im2col into col[gc, M, K].
	colShape := shapes.Make(input.shape.DType, gc, M, K)
	colBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, colShape, stream)
	if err != nil {
		return err
	}
	temps = append(temps, colBuf)

	inPtr, err := input.devicePtrLocked()
	if err != nil {
		return err
	}
	colPtr, err := colBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	elemBytes := input.shape.DType.Size()
	im2colFn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, fmt.Sprintf("im2col_b%d", elemBytes))
	if err != nil {
		return err
	}
	colTotal := uint64(colShape.Size())
	ka := arena.GetKernelArgs()
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(colPtr))
	ka.PushUint64(colTotal)
	arena.PushValue(ka, spec)
	err = e.backend.api.LaunchKernel(im2colFn, ptx.Grid1D(colTotal, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	arena.PutKernelArgs(ka)
	if err != nil {
		return err
	}

	// 2. Canonicalize kernel to [C_out, C_in_g, K_sp...] == [gc, N, K] (zero-copy when already matching).
	kPerm := make([]int, 0, rank)
	kPerm = append(kPerm, axes.KernelOutputChannels, axes.KernelInputChannels)
	kPerm = append(kPerm, axes.KernelSpatial...)
	wBuf := kernel
	if !isIdentityPermIgnoringOnes(kernel.shape.Dimensions, kPerm) {
		tmp, err := e.transposeTempInContext(kernel, kPerm, deviceNum, stream)
		if err != nil {
			return err
		}
		temps = append(temps, tmp)
		wBuf = tmp
	}

	// 3. Determine whether GEMM output [gc, B_out, O_sp..., C_out_g] already matches output layout directly.
	directOut := gc == 1 && axes.OutputBatch == 0 && axes.OutputChannels == rank-1
	if directOut {
		for s := range spatialRank {
			if axes.OutputSpatial[s] != s+1 {
				directOut = false
				break
			}
		}
	}

	gemmOut := out
	if !directOut {
		tmp, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(out.shape.DType, gc, M, N), stream)
		if err != nil {
			return err
		}
		temps = append(temps, tmp)
		gemmOut = tmp
	}

	accDT := out.shape.DType
	if accDT == dtypes.Float16 || accDT == dtypes.BFloat16 {
		accDT = dtypes.Float32
	}
	if err := e.execCuBLASGemmInContext(colBuf, wBuf, gemmOut, gc, M, N, K, false, true, accDT, stream); err != nil {
		return err
	}
	if directOut {
		return nil
	}

	// 4. Permute gemmOut [gc, B_out, O_sp..., C_out_g] into out with arbitrary axes.Output*.
	tmpDims := make([]int, 0, spatialRank+3)
	tmpDims = append(tmpDims, gc, bOut)
	for s := range spatialRank {
		tmpDims = append(tmpDims, out.shape.Dimensions[axes.OutputSpatial[s]])
	}
	tmpDims = append(tmpDims, cOutPerGroup)
	tmpStrides := ptx.RowMajorStrides(tmpDims)
	// tmpStrides indices: 0=gc, 1=bOut, 2..2+spatialRank-1=O_sp, 2+spatialRank=cOutPerGroup.

	var copySpec ptx.StridedCopySpec
	outIdx := 0
	for d := range rank {
		switch {
		case d == axes.OutputBatch:
			copySpec.Dims[outIdx] = uint64(bOut)
			copySpec.Strides[outIdx] = int64(tmpStrides[1])
			outIdx++
		case d == axes.OutputChannels:
			if gc > 1 {
				copySpec.Dims[outIdx] = uint64(gc)
				copySpec.Strides[outIdx] = int64(tmpStrides[0])
				outIdx++
			}
			copySpec.Dims[outIdx] = uint64(cOutPerGroup)
			copySpec.Strides[outIdx] = int64(tmpStrides[2+spatialRank])
			outIdx++
		default:
			// Find which spatial axis s has axes.OutputSpatial[s] == d.
			for s := range spatialRank {
				if axes.OutputSpatial[s] == d {
					copySpec.Dims[outIdx] = uint64(out.shape.Dimensions[d])
					copySpec.Strides[outIdx] = int64(tmpStrides[2+s])
					outIdx++
					break
				}
			}
		}
	}
	copySpec.Rank = uint32(outIdx)
	return e.launchStridedKernelInContext("strided_copy", gemmOut, out, uint64(out.shape.Size()), copySpec, stream)
}

func (e *Executable) execConvDirectInContext(p convGeneralParams, input, kernel, out *Buffer, stream driver.Stream) error {
	rank := out.shape.Rank()
	spatialRank := rank - 2
	axes := p.axes
	inStrides := ptx.RowMajorStrides(input.shape.Dimensions)
	kStrides := ptx.RowMajorStrides(kernel.shape.Dimensions)

	suffix, ok := ptx.DTypeSuffix(out.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: ConvGeneral unsupported dtype %s", BackendName, out.shape.DType)
	}
	inPtr, err := input.devicePtrLocked()
	if err != nil {
		return err
	}
	kPtr, err := kernel.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}

	cOut := out.shape.Dimensions[axes.OutputChannels]
	var spec ptx.ConvDirectSpec
	spec.Rank = uint32(rank)
	spec.SpatialRank = uint32(spatialRank)
	spec.InBatchAxis = uint32(axes.InputBatch)
	spec.InChanAxis = uint32(axes.InputChannels)
	spec.KInChanAxis = uint32(axes.KernelInputChannels)
	spec.KOutChanAxis = uint32(axes.KernelOutputChannels)
	spec.OutBatchAxis = uint32(axes.OutputBatch)
	spec.OutChanAxis = uint32(axes.OutputChannels)
	spec.ChanGroups = uint32(p.channelGroupCount)
	spec.BatchGroups = uint32(p.batchGroupCount)
	spec.KInChans = uint64(kernel.shape.Dimensions[axes.KernelInputChannels])
	spec.OutBatchSize = uint64(out.shape.Dimensions[axes.OutputBatch])
	spec.OutChansPerCGroup = uint64(cOut / p.channelGroupCount)
	spec.OutChansPerBGroup = uint64(cOut / p.batchGroupCount)

	for d := range rank {
		spec.OutDims[d] = uint64(out.shape.Dimensions[d])
		spec.InStrides[d] = inStrides[d]
		spec.KStrides[d] = kStrides[d]
	}
	kSpSize := uint64(1)
	for s := range spatialRank {
		spec.InSpAxes[s] = uint32(axes.InputSpatial[s])
		spec.KSpAxes[s] = uint32(axes.KernelSpatial[s])
		spec.OutSpAxes[s] = uint32(axes.OutputSpatial[s])
		spec.InSpDims[s] = uint64(input.shape.Dimensions[axes.InputSpatial[s]])
		kDim := uint64(kernel.shape.Dimensions[axes.KernelSpatial[s]])
		spec.KSpDims[s] = kDim
		kSpSize *= kDim
		if len(p.strides) > 0 {
			spec.Strides[s] = uint64(p.strides[s])
		} else {
			spec.Strides[s] = 1
		}
		if len(p.paddings) > 0 {
			spec.PadLow[s] = int64(p.paddings[s][0])
		}
		if len(p.inputDilations) > 0 {
			spec.InDilations[s] = uint64(p.inputDilations[s])
		} else {
			spec.InDilations[s] = 1
		}
		if len(p.kernelDilations) > 0 {
			spec.KDilations[s] = uint64(p.kernelDilations[s])
		} else {
			spec.KDilations[s] = 1
		}
	}
	spec.KSpSize = kSpSize

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, "conv_direct_"+suffix)
	if err != nil {
		return err
	}
	total := uint64(out.shape.Size())
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(kPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(total)
	arena.PushValue(ka, spec)

	err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execReduceWindowInContext(node *irNode, in, out *Buffer, stream driver.Stream) error {
	total := uint64(out.shape.Size())
	if total == 0 {
		return nil
	}
	rank := out.shape.Rank()
	if rank == 0 {
		return e.execCopyBytesInContext(in, out, stream)
	}
	if rank > ptx.MaxBroadcastRank {
		return errors.Errorf("backend %q: ReduceWindow rank %d exceeds max %d", BackendName, rank, ptx.MaxBroadcastRank)
	}
	p := node.data.(reduceWindowParams)
	var op uint32
	switch p.reductionType {
	case compute.ReduceOpSum:
		op = 0
	case compute.ReduceOpProduct:
		op = 1
	case compute.ReduceOpMax:
		op = 2
	case compute.ReduceOpMin:
		op = 3
	default:
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: ReduceWindow unsupported reduction type %v", BackendName, p.reductionType)
	}

	suffix, ok := ptx.DTypeSuffix(out.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: ReduceWindow unsupported dtype %s", BackendName, out.shape.DType)
	}
	inPtr, err := in.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}

	inStrides := ptx.RowMajorStrides(in.shape.Dimensions)
	var spec ptx.ReduceWindowSpec
	spec.Rank = uint32(rank)
	spec.Op = op
	winSize := uint64(1)
	for d := range rank {
		spec.OutDims[d] = uint64(out.shape.Dimensions[d])
		spec.InDims[d] = uint64(in.shape.Dimensions[d])
		spec.InStrides[d] = inStrides[d]
		wDim := uint64(1)
		if len(p.windowDimensions) > 0 {
			wDim = uint64(p.windowDimensions[d])
		}
		spec.WinDims[d] = wDim
		winSize *= wDim
		if len(p.strides) > 0 {
			spec.Strides[d] = uint64(p.strides[d])
		} else {
			spec.Strides[d] = wDim
		}
		if len(p.inputDilations) > 0 {
			spec.BaseDilations[d] = uint64(p.inputDilations[d])
		} else {
			spec.BaseDilations[d] = 1
		}
		if len(p.windowDilations) > 0 {
			spec.WinDilations[d] = uint64(p.windowDilations[d])
		} else {
			spec.WinDilations[d] = 1
		}
		if len(p.paddings) > 0 {
			spec.PadLow[d] = int64(p.paddings[d][0])
		}
	}
	spec.WinSize = winSize

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, "reduce_window_"+suffix)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(total)
	arena.PushValue(ka, spec)

	err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execSelectAndScatterInContext(node *irNode, operand, source, out *Buffer, stream driver.Stream) error {
	if out.shape.IsZeroSize() {
		return nil
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	if err := e.backend.api.MemsetD8Async(outPtr, 0, uintptr(out.shape.ByteSize()), stream); err != nil {
		return err
	}
	srcTotal := uint64(source.shape.Size())
	if srcTotal == 0 {
		return nil
	}
	rank := operand.shape.Rank()
	if rank == 0 {
		return e.execCopyBytesInContext(source, out, stream)
	}
	if rank > ptx.MaxBroadcastRank {
		return errors.Errorf("backend %q: SelectAndScatter rank %d exceeds max %d", BackendName, rank, ptx.MaxBroadcastRank)
	}

	p := node.data.(selectAndScatterParams)
	suffix, ok := ptx.DTypeSuffix(out.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: SelectAndScatter unsupported dtype %s", BackendName, out.shape.DType)
	}
	opPtr, err := operand.devicePtrLocked()
	if err != nil {
		return err
	}
	srcPtr, err := source.devicePtrLocked()
	if err != nil {
		return err
	}

	opStrides := ptx.RowMajorStrides(operand.shape.Dimensions)
	var spec ptx.SelectAndScatterSpec
	spec.Rank = uint32(rank)
	if p.isMin {
		spec.IsMin = 1
	}
	winSize := uint64(1)
	for d := range rank {
		spec.SrcDims[d] = uint64(source.shape.Dimensions[d])
		spec.OpDims[d] = uint64(operand.shape.Dimensions[d])
		spec.OpStrides[d] = opStrides[d]
		wDim := uint64(1)
		if len(p.windowDimensions) > 0 {
			wDim = uint64(p.windowDimensions[d])
		}
		spec.WinDims[d] = wDim
		winSize *= wDim
		if len(p.windowStrides) > 0 {
			spec.Strides[d] = uint64(p.windowStrides[d])
		} else {
			spec.Strides[d] = wDim
		}
		if len(p.paddings) > 0 {
			spec.PadLow[d] = int64(p.paddings[d][0])
		}
	}
	spec.WinSize = winSize

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, "select_and_scatter_"+suffix)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(opPtr))
	ka.PushUint64(uint64(srcPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(srcTotal)
	arena.PushValue(ka, spec)

	err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(srcTotal, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func batchNormLayout(s shapes.Shape, featureAxis int) (outerSize, C, innerStride uint64) {
	outerSize = 1
	for d := range featureAxis {
		outerSize *= uint64(s.Dimensions[d])
	}
	C = uint64(s.Dimensions[featureAxis])
	innerStride = 1
	for d := featureAxis + 1; d < s.Rank(); d++ {
		innerStride *= uint64(s.Dimensions[d])
	}
	return outerSize, C, innerStride
}

func (e *Executable) execBatchNormInferInContext(node *irNode, x, scale, offset, mean, variance, out *Buffer, stream driver.Stream) error {
	total := uint64(out.shape.Size())
	if total == 0 {
		return nil
	}
	p := node.data.(batchNormParams)
	_, C, innerStride := batchNormLayout(x.shape, p.featureAxis)
	suffix, ok := ptx.DTypeSuffix(x.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: BatchNorm unsupported dtype %s", BackendName, x.shape.DType)
	}
	xPtr, err := x.devicePtrLocked()
	if err != nil {
		return err
	}
	scPtr, err := scale.devicePtrLocked()
	if err != nil {
		return err
	}
	offPtr, err := offset.devicePtrLocked()
	if err != nil {
		return err
	}
	meanPtr, err := mean.devicePtrLocked()
	if err != nil {
		return err
	}
	varPtr, err := variance.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, "batchnorm_infer_"+suffix)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(xPtr))
	ka.PushUint64(uint64(scPtr))
	ka.PushUint64(uint64(offPtr))
	ka.PushUint64(uint64(meanPtr))
	ka.PushUint64(uint64(varPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(total)
	ka.PushUint64(C)
	ka.PushUint64(innerStride)
	ka.PushUint32(math.Float32bits(p.epsilon))

	err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execBatchNormTrainInContext(node *irNode, x, scale, offset, outNorm, outMean, outVar *Buffer, stream driver.Stream) error {
	if outNorm.shape.IsZeroSize() {
		return nil
	}
	p := node.data.(batchNormParams)
	outerSize, C, innerStride := batchNormLayout(x.shape, p.featureAxis)
	suffix, ok := ptx.DTypeSuffix(x.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: BatchNormForTraining unsupported dtype %s", BackendName, x.shape.DType)
	}
	xPtr, err := x.devicePtrLocked()
	if err != nil {
		return err
	}
	meanPtr, err := outMean.devicePtrLocked()
	if err != nil {
		return err
	}
	varPtr, err := outVar.devicePtrLocked()
	if err != nil {
		return err
	}

	statsFn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, "batchnorm_train_stats_"+suffix)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	ka.PushUint64(uint64(xPtr))
	ka.PushUint64(uint64(meanPtr))
	ka.PushUint64(uint64(varPtr))
	ka.PushUint64(outerSize)
	ka.PushUint64(C)
	ka.PushUint64(innerStride)
	err = e.backend.api.LaunchKernel(statsFn, uint32(C), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	arena.PutKernelArgs(ka)
	if err != nil {
		return err
	}

	return e.execBatchNormInferInContext(node, x, scale, offset, outMean, outVar, outNorm, stream)
}

func (e *Executable) execBatchNormGradInContext(node *irNode, x, scale, mean, variance, gradOut, gradX, gradScale, gradOffset *Buffer, stream driver.Stream) error {
	total := uint64(x.shape.Size())
	if total == 0 {
		return nil
	}
	p := node.data.(batchNormParams)
	outerSize, C, innerStride := batchNormLayout(x.shape, p.featureAxis)
	suffix, ok := ptx.DTypeSuffix(x.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: BatchNormGradient unsupported dtype %s", BackendName, x.shape.DType)
	}

	xPtr, err := x.devicePtrLocked()
	if err != nil {
		return err
	}
	scPtr, err := scale.devicePtrLocked()
	if err != nil {
		return err
	}
	meanPtr, err := mean.devicePtrLocked()
	if err != nil {
		return err
	}
	varPtr, err := variance.devicePtrLocked()
	if err != nil {
		return err
	}
	dyPtr, err := gradOut.devicePtrLocked()
	if err != nil {
		return err
	}
	dxPtr, err := gradX.devicePtrLocked()
	if err != nil {
		return err
	}
	gsPtr, err := gradScale.devicePtrLocked()
	if err != nil {
		return err
	}
	goPtr, err := gradOffset.devicePtrLocked()
	if err != nil {
		return err
	}

	statsFn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, "batchnorm_grad_stats_"+suffix)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	ka.PushUint64(uint64(xPtr))
	ka.PushUint64(uint64(meanPtr))
	ka.PushUint64(uint64(varPtr))
	ka.PushUint64(uint64(dyPtr))
	ka.PushUint64(uint64(gsPtr))
	ka.PushUint64(uint64(goPtr))
	ka.PushUint64(outerSize)
	ka.PushUint64(C)
	ka.PushUint64(innerStride)
	ka.PushUint32(math.Float32bits(p.epsilon))
	err = e.backend.api.LaunchKernel(statsFn, uint32(C), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	arena.PutKernelArgs(ka)
	if err != nil {
		return err
	}

	inFn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, "batchnorm_grad_input_"+suffix)
	if err != nil {
		return err
	}
	ka2 := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka2)
	ka2.PushUint64(uint64(xPtr))
	ka2.PushUint64(uint64(scPtr))
	ka2.PushUint64(uint64(meanPtr))
	ka2.PushUint64(uint64(varPtr))
	ka2.PushUint64(uint64(dyPtr))
	ka2.PushUint64(uint64(gsPtr))
	ka2.PushUint64(uint64(goPtr))
	ka2.PushUint64(uint64(dxPtr))
	ka2.PushUint64(total)
	ka2.PushUint64(C)
	ka2.PushUint64(innerStride)
	ka2.PushUint32(math.Float32bits(p.epsilon))

	err = e.backend.api.LaunchKernel(inFn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka2.ParamsPtr())
	runtime.KeepAlive(ka2)
	return err
}
