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

func (e *Executable) execConvGeneralInContext(node *irNode, input, kernel *Buffer, epBufs convEpilogueBufs, out *Buffer, deviceNum compute.DeviceNum, stream driver.Stream) error {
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
		if err := e.backend.api.MemsetD8Async(outPtr, 0, uintptr(out.shape.ByteSize()), stream); err != nil {
			return err
		}
		if hasConvEpilogue(p, epBufs) {
			return e.launchConvEpilogueInContext(p, out, epBufs, stream)
		}
		return nil
	}

	dt := out.shape.DType
	if handled, epDone, err := e.tryExecConv1DDepthwiseInContext(p, input, kernel, epBufs, out, stream); err != nil {
		return err
	} else if handled {
		if !epDone && hasConvEpilogue(p, epBufs) {
			return e.launchConvEpilogueInContext(p, out, epBufs, stream)
		}
		return nil
	}
	if handled, err := e.tryExecConv2DDepthwiseInContext(p, input, kernel, epBufs, out, stream); err != nil || handled {
		return err
	}

	nativeBF16 := e.backend.devCtx.Info().SupportsNativeBF16()
	canUseIm2ColGEMM := p.BatchGroupCount == 1 &&
		(dt == dtypes.Float32 || dt == dtypes.Float64 || dt == dtypes.Float16 || (dt == dtypes.BFloat16 && nativeBF16)) &&
		(p.ChannelGroupCount == 1 || rank < ptx.MaxBroadcastRank)

	if canUseIm2ColGEMM {
		if handled, err := e.tryExecConv1DNLCInContext(p, input, kernel, epBufs, out, deviceNum, stream); err != nil || handled {
			return err
		}
		if handled, err := e.tryExecConv2DNHWCInContext(p, input, kernel, epBufs, out, deviceNum, stream); err != nil || handled {
			return err
		}
		if handled, err := e.tryExecConv2DNCHWInContext(p, input, kernel, epBufs, out, deviceNum, stream); err != nil || handled {
			return err
		}
		if err := e.execConvIm2ColGEMMInContext(p, input, kernel, out, deviceNum, stream); err != nil {
			return err
		}
	} else {
		if dt == dtypes.Int32 && p.BatchGroupCount == 1 {
			if handled, err := e.tryExecConv2DNCHWInContext(p, input, kernel, epBufs, out, deviceNum, stream); err != nil || handled {
				return err
			}
		}
		if err := e.execConvDirectInContext(p, input, kernel, out, stream); err != nil {
			return err
		}
	}
	if hasConvEpilogue(p, epBufs) {
		return e.launchConvEpilogueInContext(p, out, epBufs, stream)
	}
	return nil
}

func (e *Executable) launchConvBiasActInContext(out, bias, res *Buffer, M, N int, act compute.ActivationType, actParam float64, stream driver.Stream) error {
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	var biasPtr, resPtr driver.DevicePtr
	var hasBias uint32
	if bias != nil {
		biasPtr, err = bias.devicePtrLocked()
		if err != nil {
			return err
		}
		hasBias = 1
	}
	if res != nil {
		resPtr, err = res.devicePtrLocked()
		if err != nil {
			return err
		}
	}
	total := uint64(M) * uint64(N)
	if res != nil {
		if out.shape.DType == dtypes.Float32 && N%4 == 0 && total/4 <= 0xFFFFFFFF &&
			uint64(outPtr)%16 == 0 && uint64(resPtr)%16 == 0 && (hasBias == 0 || uint64(biasPtr)%16 == 0) {
			fnVec, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_bias_act_res_vec4_f32")
			if err != nil {
				return err
			}
			totalVec4 := uint32(total / 4)
			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			ka.PushUint64(uint64(outPtr))
			ka.PushUint64(uint64(biasPtr))
			ka.PushUint64(uint64(resPtr))
			ka.PushUint32(totalVec4)
			ka.PushUint32(uint32(N / 4))
			ka.PushUint32(hasBias)
			ka.PushUint32(uint32(act))
			ka.PushFloat32(float32(actParam))
			grid := ptx.Grid1D(uint64(totalVec4), ptx.DefaultBlockSize)
			err = e.backend.api.LaunchKernel(fnVec, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return err
		}
		if (out.shape.DType == dtypes.Float16 || out.shape.DType == dtypes.BFloat16) && N%8 == 0 && total/8 <= 0xFFFFFFFF &&
			uint64(outPtr)%16 == 0 && uint64(resPtr)%16 == 0 && (hasBias == 0 || uint64(biasPtr)%16 == 0) {
			kname := "fused_bias_act_res_vec8_f16"
			if out.shape.DType == dtypes.BFloat16 {
				kname = "fused_bias_act_res_vec8_bf16"
			}
			fnVec, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
			if err != nil {
				return err
			}
			totalVec8 := uint32(total / 8)
			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			ka.PushUint64(uint64(outPtr))
			ka.PushUint64(uint64(biasPtr))
			ka.PushUint64(uint64(resPtr))
			ka.PushUint32(totalVec8)
			ka.PushUint32(uint32(N / 8))
			ka.PushUint32(hasBias)
			ka.PushUint32(uint32(act))
			ka.PushFloat32(float32(actParam))
			grid := ptx.Grid1D(uint64(totalVec8), ptx.DefaultBlockSize)
			err = e.backend.api.LaunchKernel(fnVec, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return err
		}
		suffix, ok := ptx.DTypeSuffix(out.shape.DType)
		if !ok {
			return errors.Wrapf(compute.ErrNotImplemented, "backend %q: ConvGeneral bias/act/res dtype %s", BackendName, out.shape.DType)
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_bias_act_res_"+suffix)
		if err != nil {
			return err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(uint64(biasPtr))
		ka.PushUint64(uint64(resPtr))
		ka.PushUint64(uint64(M))
		ka.PushUint64(uint64(N))
		ka.PushUint32(hasBias)
		ka.PushUint32(uint32(act))
		if out.shape.DType == dtypes.Float64 {
			ka.PushFloat64(actParam)
		} else {
			ka.PushFloat32(float32(actParam))
		}
		grid := ptx.Grid1D(total, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}
	if out.shape.DType == dtypes.Float32 && N%4 == 0 && total/4 <= 0xFFFFFFFF &&
		uint64(outPtr)%16 == 0 && (hasBias == 0 || uint64(biasPtr)%16 == 0) {
		fnVec, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_bias_act_vec4_f32")
		if err != nil {
			return err
		}
		totalVec4 := uint32(total / 4)
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(uint64(biasPtr))
		ka.PushUint32(totalVec4)
		ka.PushUint32(uint32(N / 4))
		ka.PushUint32(hasBias)
		ka.PushUint32(uint32(act))
		ka.PushFloat32(float32(actParam))
		grid := ptx.Grid1D(uint64(totalVec4), ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fnVec, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}
	if (out.shape.DType == dtypes.Float16 || out.shape.DType == dtypes.BFloat16) && N%8 == 0 && total/8 <= 0xFFFFFFFF &&
		uint64(outPtr)%16 == 0 && (hasBias == 0 || uint64(biasPtr)%16 == 0) {
		kname := "fused_bias_act_vec8_f16"
		if out.shape.DType == dtypes.BFloat16 {
			kname = "fused_bias_act_vec8_bf16"
		}
		fnVec, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
		if err != nil {
			return err
		}
		totalVec8 := uint32(total / 8)
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(uint64(biasPtr))
		ka.PushUint32(totalVec8)
		ka.PushUint32(uint32(N / 8))
		ka.PushUint32(hasBias)
		ka.PushUint32(uint32(act))
		ka.PushFloat32(float32(actParam))
		grid := ptx.Grid1D(uint64(totalVec8), ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fnVec, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}
	suffix, ok := ptx.DTypeSuffix(out.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: ConvGeneral bias/act dtype %s", BackendName, out.shape.DType)
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_bias_act_"+suffix)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(M))
	ka.PushUint64(uint64(N))
	ka.PushUint32(hasBias)
	ka.PushUint32(uint32(act))
	if out.shape.DType == dtypes.Float64 {
		ka.PushFloat64(actParam)
	} else {
		ka.PushFloat32(float32(actParam))
	}
	grid := ptx.Grid1D(uint64(M)*uint64(N), ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) tryExecConv2D3x3SmallCInInContext(
	input, kernel, bias, out *Buffer,
	B, iH, iW, cIn, cOut int,
	act compute.ActivationType,
	stream driver.Stream,
) (bool, error) {
	if input.shape.DType != dtypes.Float32 || cIn < 1 || cIn > 4 || cOut < 1 || cOut > 64 {
		return false, nil
	}
	var actCode uint32
	switch act {
	case compute.ActivationNone:
		actCode = 0
	case compute.ActivationRelu:
		actCode = 1
	case compute.ActivationGeluApproximate:
		actCode = 2
	default:
		return false, nil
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
	var biasPtr driver.DevicePtr
	var hasBias uint32
	if bias != nil {
		biasPtr, err = bias.devicePtrLocked()
		if err != nil {
			return true, err
		}
		hasBias = 1
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, "conv2d_3x3_s1_p1_small_cin_f32")
	if err != nil {
		return true, err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(kPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint32(uint32(iH))
	ka.PushUint32(uint32(iW))
	ka.PushUint32(uint32(cIn))
	ka.PushUint32(uint32(cOut))
	ka.PushUint32(hasBias)
	ka.PushUint32(actCode)
	gridX := uint32((iW + 7) / 8)
	gridY := uint32((iH + 7) / 8)
	gridZ := uint32(B)
	err = e.backend.api.LaunchKernel(fn, gridX, gridY, gridZ, 32, 8, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return true, err
}

// tryExecConv1DDepthwiseInContext accelerates 1D depthwise channels-last convolutions
// (input [B, inS, C], output [B, outS, C], ChannelGroupCount == C, BatchGroupCount == 1)
// across Float32, Float16, BFloat16, and Float64 with zero im2col scratch and 128-bit
// vectorized coalesced channel reads/writes when aligned.
func (e *Executable) tryExecConv1DDepthwiseInContext(
	p convGeneralParams,
	input, kernel *Buffer,
	epBufs convEpilogueBufs,
	out *Buffer,
	stream driver.Stream,
) (handled bool, epDone bool, err error) {
	if out.shape.Rank() != 3 || input.shape.Rank() != 3 || kernel.shape.Rank() != 3 {
		return false, false, nil
	}
	if p.BatchGroupCount != 1 {
		return false, false, nil
	}
	dt := out.shape.DType
	if input.shape.DType != dt || kernel.shape.DType != dt {
		return false, false, nil
	}
	var suffix string
	var vecKName string
	var vecElems int
	switch dt {
	case dtypes.Float32:
		suffix = "f32"
		vecKName = "conv1d_depthwise_vec4_f32"
		vecElems = 4
	case dtypes.Float64:
		suffix = "f64"
		vecKName = "conv1d_depthwise_vec2_f64"
		vecElems = 2
	case dtypes.Float16:
		suffix = "f16"
		vecKName = "conv1d_depthwise_vec8_f16"
		vecElems = 8
	case dtypes.BFloat16:
		suffix = "bf16"
		vecKName = "conv1d_depthwise_vec8_bf16"
		vecElems = 8
	default:
		return false, false, nil
	}

	axes := p.Axes
	if len(axes.InputSpatial) != 1 || len(axes.OutputSpatial) != 1 || len(axes.KernelSpatial) != 1 {
		return false, false, nil
	}
	if axes.InputBatch != 0 || axes.InputSpatial[0] != 1 || axes.InputChannels != 2 {
		return false, false, nil
	}
	if axes.OutputBatch != 0 || axes.OutputSpatial[0] != 1 || axes.OutputChannels != 2 {
		return false, false, nil
	}

	B := out.shape.Dimensions[0]
	outS := out.shape.Dimensions[1]
	C := out.shape.Dimensions[2]
	inS := input.shape.Dimensions[1]
	inC := input.shape.Dimensions[2]
	if C <= 0 || p.ChannelGroupCount != C || inC != C {
		return false, false, nil
	}
	if kernel.shape.Dimensions[axes.KernelInputChannels] != 1 || kernel.shape.Dimensions[axes.KernelOutputChannels] != C {
		return false, false, nil
	}
	kSize := kernel.shape.Dimensions[axes.KernelSpatial[0]]

	stride := 1
	if len(p.Strides) > 0 && p.Strides[0] > 0 {
		stride = p.Strides[0]
	}
	padLow := 0
	if len(p.Paddings) > 0 {
		padLow = p.Paddings[0][0]
	}
	inDil := 1
	if len(p.InputDilations) > 0 && p.InputDilations[0] > 0 {
		inDil = p.InputDilations[0]
	}
	kDil := 1
	if len(p.KernelDilations) > 0 && p.KernelDilations[0] > 0 {
		kDil = p.KernelDilations[0]
	}

	// Ensure all dimensions and dilated bounds fit safely in 32-bit signed/unsigned indices.
	if int64(inS)*int64(inDil) >= math.MaxInt32 || int64(outS)*int64(stride)+int64(kSize)*int64(kDil) >= math.MaxInt32 ||
		padLow < math.MinInt32/2 || padLow > math.MaxInt32/2 ||
		B > math.MaxInt32 || C > math.MaxInt32 {
		return false, false, nil
	}

	inPtr, err := input.devicePtrLocked()
	if err != nil {
		return true, false, err
	}
	kPtr, err := kernel.devicePtrLocked()
	if err != nil {
		return true, false, err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return true, false, err
	}

	kStrides := ptx.RowMajorStrides(kernel.shape.Dimensions)
	kSpStride := kStrides[axes.KernelSpatial[0]]
	kChanStride := kStrides[axes.KernelOutputChannels]

	var fuseAct uint32
	if p.Activation != compute.ActivationNone &&
		epBufs.bias == nil && epBufs.res == nil && !p.HasClamp && p.ActivationParam == 0 {
		fuseAct = uint32(p.Activation)
		epDone = true
	}

	spec := ptx.Conv1DDepthwiseSpec{
		KSpStride:   kSpStride,
		KChanStride: kChanStride,
		Batch:       uint32(B),
		InS:         uint32(inS),
		OutS:        uint32(outS),
		Channels:    uint32(C),
		KSize:       uint32(kSize),
		Stride:      uint32(stride),
		PadLow:      int32(padLow),
		InDil:       uint32(inDil),
		KDil:        uint32(kDil),
		Act:         fuseAct,
	}

	kname := "conv1d_depthwise_" + suffix
	totalWork := uint64(out.shape.Size())
	if inDil == 1 && kChanStride == 1 && C%vecElems == 0 && kSpStride%uint64(vecElems) == 0 &&
		uint64(inPtr)%16 == 0 && uint64(kPtr)%16 == 0 && uint64(outPtr)%16 == 0 {
		kname = vecKName
		totalWork /= uint64(vecElems)
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, kname)
	if err != nil {
		return true, false, err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(kPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(totalWork)
	arena.PushValue(ka, spec)
	err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(totalWork, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return true, epDone, err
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
	} else if elemBytes == 2 && spec.CIn%8 == 0 && uint64(inPtr)%16 == 0 && uint64(colPtr)%16 == 0 {
		kname = "im2col_2d_nhwc_vec8_b2"
		total /= 8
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

func (e *Executable) launchCol2Im1DNLCInContext(
	colsBuf, bias, res, outBuf *Buffer,
	spec ptx.Col2Im1DNLCSpec,
	stream driver.Stream,
) error {
	colsPtr, err := colsBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := outBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	var biasPtr, resPtr driver.DevicePtr
	if bias != nil {
		biasPtr, err = bias.devicePtrLocked()
		if err != nil {
			return err
		}
		spec.HasBias = 1
	}
	if res != nil {
		resPtr, err = res.devicePtrLocked()
		if err != nil {
			return err
		}
		spec.HasRes = 1
	}
	dt := outBuf.shape.DType
	total := uint64(outBuf.shape.Size())
	var kname string
	if dt == dtypes.Float32 && spec.COut%4 == 0 &&
		uint64(colsPtr)%16 == 0 && uint64(outPtr)%16 == 0 &&
		(bias == nil || uint64(biasPtr)%16 == 0) &&
		(res == nil || uint64(resPtr)%16 == 0) {
		kname = "col2im_1d_nlc_vec4_f32"
		total /= 4
	} else {
		suffix, ok := ptx.DTypeSuffix(dt)
		if !ok {
			return errors.Wrapf(compute.ErrNotImplemented, "backend %q: col2im_1d_nlc dtype %s", BackendName, dt)
		}
		kname = "col2im_1d_nlc_" + suffix
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, kname)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(colsPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(resPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(total)
	arena.PushValue(ka, spec)
	err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) tryExecConv1DImplicitGemmTCInContext(
	p convGeneralParams,
	input, kernel, bias, res, out *Buffer,
	isKOI bool,
	B, inS, cIn, outS, cOut, kSize int,
	stride, kDil uint32,
	padLow int32,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (bool, error) {
	if !e.backend.devCtx.Info().SupportsInt8TensorCore() {
		return false, nil
	}
	if outS < 4096 || cIn > 128 || B <= 0 || B > 65535 ||
		int64(inS) >= math.MaxInt32 || int64(outS) >= math.MaxInt32 ||
		int64(kSize) >= math.MaxInt32 || int64(cIn) >= math.MaxInt32 || int64(cOut) >= math.MaxInt32 {
		return false, nil
	}
	// Only dispatch when im2col traffic is large enough to beat cuBLAS's large-tile/split-K GEMM.
	im2colBytes := int64(B) * int64(outS) * int64(kSize) * int64(cIn) * int64(out.shape.DType.Size())
	if im2colBytes < (8 << 20) {
		return false, nil
	}
	if p.HasClamp {
		return false, nil
	}
	switch p.Activation {
	case compute.ActivationNone, compute.ActivationRelu, compute.ActivationLeakyRelu, compute.ActivationGeluApproximate:
	default:
		return false, nil
	}

	dt := out.shape.DType
	var prefix string
	switch dt {
	case dtypes.Float32:
		if !e.backend.cfg.tf32 {
			return false, nil
		}
		prefix = "conv1d_implicit_gemm_tf32_"
	case dtypes.Float16:
		prefix = "conv1d_implicit_gemm_f16_"
	case dtypes.BFloat16:
		prefix = "conv1d_implicit_gemm_bf16_"
	default:
		return false, nil
	}

	bm := 64
	bn := 64
	blockThreads := uint32(128)
	kname := prefix + "n64"
	if cOut <= 32 {
		bn = 32
		kname = prefix + "n32"
	} else if dt == dtypes.Float32 {
		bm = 128
		bn = 64
		blockThreads = 256
		kname = prefix + "n64"
	}

	wBuf := kernel
	if isKOI {
		kPerm := []int{0, 2, 1}
		if !isIdentityPermIgnoringOnes(kernel.shape.Dimensions, kPerm) {
			tmp, err := e.transposeTempInContext(kernel, kPerm, deviceNum, stream)
			if err != nil {
				return true, err
			}
			defer func() { _ = tmp.finalizeOnStreamInContextLocked(stream) }()
			wBuf = tmp
		}
	}

	inPtr, err := input.devicePtrLocked()
	if err != nil {
		return true, err
	}
	kPtr, err := wBuf.devicePtrLocked()
	if err != nil {
		return true, err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return true, err
	}
	var biasPtr, resPtr driver.DevicePtr
	var hasBias, hasRes uint32
	if bias != nil {
		biasPtr, err = bias.devicePtrLocked()
		if err != nil {
			return true, err
		}
		hasBias = 1
	}
	if res != nil {
		resPtr, err = res.devicePtrLocked()
		if err != nil {
			return true, err
		}
		hasRes = 1
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConv1DTC, kname)
	if err != nil {
		return true, err
	}
	spec := ptx.Conv1DImplicitGemmSpec{
		Batch:    uint32(B),
		InS:      uint32(inS),
		OutS:     uint32(outS),
		CIn:      uint32(cIn),
		COut:     uint32(cOut),
		KSize:    uint32(kSize),
		Stride:   stride,
		PadLow:   padLow,
		KDil:     kDil,
		HasBias:  hasBias,
		HasRes:   hasRes,
		Act:      uint32(p.Activation),
		ActParam: float32(p.ActivationParam),
	}
	gridX := uint32((outS + bm - 1) / bm)
	gridY := uint32((cOut + bn - 1) / bn)
	gridZ := uint32(B)

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(kPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(resPtr))
	ka.PushUint64(uint64(outPtr))
	arena.PushValue(ka, spec)
	err = e.backend.api.LaunchKernel(fn, gridX, gridY, gridZ, blockThreads, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return true, err
}

// tryExecConv1DNLCInContext accelerates 1D ChannelsLast [B, T, C] convolutions with
// spatial-first [K, C_in, C_out] (KIO) or [K, C_out, C_in] (KOI) kernels:
//  1. Zero-copy 1x1 pointwise: direct cuBLASLt/cuBLAS GEMM.
//  2. Transposed 1D conv (InputDilation > 1, Stride == 1, KDilation == 1):
//     input[B*T_in, C_in] @ W[C_in, K*C_out] + zero-atomic vectorized col2im_1d_nlc
//     with fused bias/residual/activation (inDil× fewer FLOPs & memory than im2col!).
//  3. Standard & dilated 1D conv (InputDilation == 1):
//     cuDNN implicit-GEMM Tensor Core [B, 1, T, C] when >= 20 MiB, else vectorized
//     im2col_2d_nhwc (H=1) + zero-transpose cuBLASLt/cuBLAS GEMM.
//  4. 1D weight gradient (dKernel): im2col_2d_nhwc (H=1) + zero-transpose col^T @ dOut GEMM.
func (e *Executable) tryExecConv1DNLCInContext(
	p convGeneralParams,
	input, kernel *Buffer,
	epBufs convEpilogueBufs,
	out *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (bool, error) {
	if out.shape.Rank() != 3 || p.ChannelGroupCount != 1 || p.BatchGroupCount != 1 {
		return false, nil
	}
	dt := out.shape.DType
	elemBytes := dt.Size()
	if elemBytes != 2 && elemBytes != 4 && elemBytes != 8 {
		return false, nil
	}
	axes := p.Axes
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
	var padLow int32
	if len(p.Paddings) >= 1 {
		padLow = int32(p.Paddings[0][0])
	}
	stride := getU32(p.Strides, 0, 1)
	inDil := getU32(p.InputDilations, 0, 1)
	kDil := getU32(p.KernelDilations, 0, 1)

	isNLCIn := axes.InputBatch == 0 && len(axes.InputSpatial) == 1 && axes.InputSpatial[0] == 1 && axes.InputChannels == 2
	isNLCOut := axes.OutputBatch == 0 && len(axes.OutputSpatial) == 1 && axes.OutputSpatial[0] == 1 && axes.OutputChannels == 2
	isKIO := len(axes.KernelSpatial) == 1 && axes.KernelSpatial[0] == 0 && axes.KernelInputChannels == 1 && axes.KernelOutputChannels == 2
	isKOI := len(axes.KernelSpatial) == 1 && axes.KernelSpatial[0] == 0 && axes.KernelOutputChannels == 1 && axes.KernelInputChannels == 2

	if isNLCIn && isNLCOut && (isKIO || isKOI) {
		B := input.shape.Dimensions[0]
		inS, cIn := input.shape.Dimensions[1], input.shape.Dimensions[2]
		outS, cOut := out.shape.Dimensions[1], out.shape.Dimensions[2]
		kSize := kernel.shape.Dimensions[0]

		// 1. Zero-copy 1x1 stride-1 pad-0 pointwise 1D conv.
		if kSize == 1 && stride == 1 && padLow == 0 && inDil == 1 && kDil == 1 && inS == outS {
			M := B * outS
			K := cIn
			N := cOut
			rhsTrans := isKOI
			if !epBufs.hasClamp() && (epBufs.bias != nil || epBufs.res != nil || p.Activation != compute.ActivationNone) {
				if ok, err := e.tryExecCuBLASLtGemmEpilogueInContext(input, kernel, out, epBufs.bias, epBufs.res, M, N, K, false, rhsTrans, accDT, p.Activation, stream); err != nil {
					return true, err
				} else if ok {
					return true, nil
				}
			}
			if err := e.execCuBLASGemmInContext(input, kernel, out, 1, M, N, K, false, rhsTrans, accDT, stream); err != nil {
				return true, err
			}
			return true, e.launchConvEpilogueInContext(p, out, epBufs, stream)
		}

		// 2. Transposed 1D conv (InputDilation > 1, Stride == 1, KDilation == 1):
		//    input[B*inS, cIn] @ W[cIn, K*cOut] -> cols[B, inS, K, cOut] -> col2im_1d_nlc -> out[B, outS, cOut].
		if inDil > 1 && stride == 1 && kDil == 1 && !epBufs.hasClamp() &&
			int64(outS) < math.MaxInt32 && int64(inS) < math.MaxInt32 &&
			int64(kSize) < math.MaxInt32 && int64(cOut) < math.MaxInt32 &&
			(p.Activation == compute.ActivationNone || p.Activation == compute.ActivationRelu ||
				p.Activation == compute.ActivationLeakyRelu || p.Activation == compute.ActivationGeluApproximate) {
			var temps []*Buffer
			defer func() { e.freeTempsInContext(temps, stream) }()

			// Permute kernel to [C_in, K, C_out] = [cIn, kSize * cOut].
			wPerm := []int{1, 0, 2}
			if isKOI {
				wPerm = []int{2, 0, 1}
			}
			wBuf := kernel
			if !isIdentityPermIgnoringOnes(kernel.shape.Dimensions, wPerm) {
				tmp, err := e.transposeTempInContext(kernel, wPerm, deviceNum, stream)
				if err != nil {
					return true, err
				}
				temps = append(temps, tmp)
				wBuf = tmp
			}

			M := B * inS
			K := cIn
			N := kSize * cOut
			colsBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, M, N), stream)
			if err != nil {
				return true, err
			}
			temps = append(temps, colsBuf)

			if err := e.execCuBLASGemmInContext(input, wBuf, colsBuf, 1, M, N, K, false, false, accDT, stream); err != nil {
				return true, err
			}
			spec := ptx.Col2Im1DNLCSpec{
				Batch:    uint32(B),
				InS:      uint32(inS),
				OutS:     uint32(outS),
				COut:     uint32(cOut),
				KSize:    uint32(kSize),
				InDil:    inDil,
				PadLow:   padLow,
				Act:      uint32(p.Activation),
				ActParam: p.ActivationParam,
			}
			return true, e.launchCol2Im1DNLCInContext(colsBuf, epBufs.bias, epBufs.res, out, spec, stream)
		}

		// 3. Standard & dilated 1D conv:
		//    First try zero-im2col Ampere+ Tensor Core implicit-GEMM with fused bias/residual/activation.
		if inDil == 1 && !epBufs.hasClamp() {
			if handled, err := e.tryExecConv1DImplicitGemmTCInContext(
				p, input, kernel, epBufs.bias, epBufs.res, out, isKOI,
				B, inS, cIn, outS, cOut, kSize, stride, kDil, padLow, deviceNum, stream,
			); err != nil || handled {
				return true, err
			}
		}

		// Fallback: vectorized im2col_2d_nhwc (with H=1) + zero-transpose cuBLASLt/cuBLAS GEMM.
		// Note: legacy cuDNN 2D conv on [B, 1, T, C] (H=1, huge W) selects non-optimal algorithms and incurs
		// heavy per-shape JIT overhead (~3x slower than vectorized im2col + cuBLAS on 1D audio waveforms).
		M := B * outS
		K := kSize * cIn
		N := cOut
		if int64(inS) < math.MaxInt32 && int64(outS) < math.MaxInt32 && int64(kSize) < math.MaxInt32 && int64(cIn) < math.MaxInt32 {
			var temps []*Buffer
			defer func() { e.freeTempsInContext(temps, stream) }()

			colBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, M, K), stream)
			if err != nil {
				return true, err
			}
			temps = append(temps, colBuf)

			spec := ptx.Im2Col2DNHWCSpec{
				Batch: uint32(B), InH: 1, InW: uint32(inS), CIn: uint32(cIn),
				OutH: 1, OutW: uint32(outS), KH: 1, KW: uint32(kSize),
				StrideH: 1, StrideW: stride, PadH: 0, PadW: padLow,
				InDilH: 1, InDilW: inDil, KDilH: 1, KDilW: kDil,
			}
			if err := e.launchIm2Col2DNHWCInContext(input, colBuf, spec, stream); err != nil {
				return true, err
			}

			wBuf := kernel
			if isKOI {
				kPerm := []int{0, 2, 1}
				if !isIdentityPermIgnoringOnes(kernel.shape.Dimensions, kPerm) {
					tmp, err := e.transposeTempInContext(kernel, kPerm, deviceNum, stream)
					if err != nil {
						return true, err
					}
					temps = append(temps, tmp)
					wBuf = tmp
				}
			}
			if !epBufs.hasClamp() && (epBufs.bias != nil || epBufs.res != nil || p.Activation != compute.ActivationNone) {
				if ok, err := e.tryExecCuBLASLtGemmEpilogueInContext(colBuf, wBuf, out, epBufs.bias, epBufs.res, M, N, K, false, false, accDT, p.Activation, stream); err != nil {
					return true, err
				} else if ok {
					return true, nil
				}
			}
			if err := e.execCuBLASGemmInContext(colBuf, wBuf, out, 1, M, N, K, false, false, accDT, stream); err != nil {
				return true, err
			}
			return true, e.launchConvEpilogueInContext(p, out, epBufs, stream)
		}
	}

	// 4. 1D NLC weight gradient (dKernel):
	//    input (x):  [B, inS, C_in]  with InputChannels=0, InputSpatial=[1], InputBatch=2
	//    kernel (v): [B, outS, C_out] with KernelInputChannels=0, KernelSpatial=[1], KernelOutputChannels=2
	//    out (dK):   [K, C_in, C_out] with OutputSpatial=[0], OutputBatch=1, OutputChannels=2
	isDKernel := axes.InputChannels == 0 && len(axes.InputSpatial) == 1 && axes.InputSpatial[0] == 1 && axes.InputBatch == 2 &&
		axes.KernelInputChannels == 0 && len(axes.KernelSpatial) == 1 && axes.KernelSpatial[0] == 1 && axes.KernelOutputChannels == 2 &&
		len(axes.OutputSpatial) == 1 && axes.OutputSpatial[0] == 0 && axes.OutputBatch == 1 && axes.OutputChannels == 2
	if isDKernel {
		B := input.shape.Dimensions[0]
		inS, cIn := input.shape.Dimensions[1], input.shape.Dimensions[2]
		vS, cOut := kernel.shape.Dimensions[1], kernel.shape.Dimensions[2]
		kSize := out.shape.Dimensions[0]

		if kSize == 1 && stride == 1 && kDil == 1 && padLow == 0 && inDil == 1 && inS == vS {
			Mv := B * vS
			return true, e.execCuBLASGemmInContext(input, kernel, out, 1, cIn, cOut, Mv, true, false, accDT, stream)
		}
		if int64(inS) < math.MaxInt32 && int64(vS) < math.MaxInt32 && int64(kSize) < math.MaxInt32 && int64(cIn) < math.MaxInt32 {
			Mv := B * vS
			Kdk := kSize * cIn
			N := cOut
			colBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, Mv, Kdk), stream)
			if err != nil {
				return true, err
			}
			defer func() { _ = colBuf.finalizeOnStreamInContextLocked(stream) }()

			spec := ptx.Im2Col2DNHWCSpec{
				Batch: uint32(B), InH: 1, InW: uint32(inS), CIn: uint32(cIn),
				OutH: 1, OutW: uint32(vS), KH: 1, KW: uint32(kSize),
				StrideH: 1, StrideW: kDil, PadH: 0, PadW: padLow,
				InDilH: 1, InDilW: inDil, KDilH: 1, KDilW: stride,
			}
			if err := e.launchIm2Col2DNHWCInContext(input, colBuf, spec, stream); err != nil {
				return true, err
			}
			return true, e.execCuBLASGemmInContext(colBuf, kernel, out, 1, Kdk, N, Mv, true, false, accDT, stream)
		}
	}

	return false, nil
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
	input, kernel *Buffer,
	epBufs convEpilogueBufs,
	out *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (bool, error) {
	if out.shape.Rank() != 4 || p.BatchGroupCount != 1 {
		return false, nil
	}
	gc := p.ChannelGroupCount
	if gc < 1 {
		gc = 1
	}
	dt := out.shape.DType
	elemBytes := dt.Size()
	if elemBytes != 2 && elemBytes != 4 && elemBytes != 8 {
		return false, nil
	}
	axes := p.Axes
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
	if len(p.Paddings) >= 2 {
		padH = int32(p.Paddings[0][0])
		padW = int32(p.Paddings[1][0])
	}
	sH, sW := getU32(p.Strides, 0, 1), getU32(p.Strides, 1, 1)
	inDilH, inDilW := getU32(p.InputDilations, 0, 1), getU32(p.InputDilations, 1, 1)
	kDilH, kDilW := getU32(p.KernelDilations, 0, 1), getU32(p.KernelDilations, 1, 1)

	// Pattern 1: NHWC input -> NHWC output with HWIO, HWOI, or cuDNN-native OHWI kernel.
	isNHWCIn := axes.InputBatch == 0 && axes.InputSpatial[0] == 1 && axes.InputSpatial[1] == 2 && axes.InputChannels == 3
	isNHWCOut := axes.OutputBatch == 0 && axes.OutputSpatial[0] == 1 && axes.OutputSpatial[1] == 2 && axes.OutputChannels == 3
	isHWIO := axes.KernelSpatial[0] == 0 && axes.KernelSpatial[1] == 1 && axes.KernelInputChannels == 2 && axes.KernelOutputChannels == 3
	isHWOI := axes.KernelSpatial[0] == 0 && axes.KernelSpatial[1] == 1 && axes.KernelOutputChannels == 2 && axes.KernelInputChannels == 3
	isOHWI := axes.KernelOutputChannels == 0 && axes.KernelSpatial[0] == 1 && axes.KernelSpatial[1] == 2 && axes.KernelInputChannels == 3
	if isNHWCIn && isNHWCOut && (isHWIO || isHWOI || isOHWI) {
		B := input.shape.Dimensions[0]
		iH, iW, cIn := input.shape.Dimensions[1], input.shape.Dimensions[2], input.shape.Dimensions[3]
		oH, oW, cOut := out.shape.Dimensions[1], out.shape.Dimensions[2], out.shape.Dimensions[3]
		var kH, kW int
		if isOHWI {
			kH, kW = kernel.shape.Dimensions[1], kernel.shape.Dimensions[2]
		} else {
			kH, kW = kernel.shape.Dimensions[0], kernel.shape.Dimensions[1]
		}

		// Zero-copy 1x1 stride-1 pad-0 NHWC pointwise convolution: direct cuBLASLt/cuBLAS GEMM
		// on input[B*H*W, C_in] @ op(kernel) with zero im2col!
		if gc == 1 && kH == 1 && kW == 1 && sH == 1 && sW == 1 && padH == 0 && padW == 0 &&
			inDilH == 1 && inDilW == 1 && kDilH == 1 && kDilW == 1 && iH == oH && iW == oW {
			M := B * oH * oW
			K := cIn
			N := cOut
			rhsTrans := isHWOI || isOHWI
			if !epBufs.hasClamp() && (epBufs.bias != nil || epBufs.res != nil || p.Activation != compute.ActivationNone) {
				if ok, err := e.tryExecCuBLASLtGemmEpilogueInContext(input, kernel, out, epBufs.bias, epBufs.res, M, N, K, false, rhsTrans, accDT, p.Activation, stream); err != nil {
					return true, err
				} else if ok {
					return true, nil
				}
			}
			if err := e.execCuBLASGemmInContext(input, kernel, out, 1, M, N, K, false, rhsTrans, accDT, stream); err != nil {
				return true, err
			}
			return true, e.launchConvEpilogueInContext(p, out, epBufs, stream)
		}

		// Fast 2D NHWC transposed convolution (InputDilation > 1, Stride == 1, KDilation == 1, gc == 1):
		// Single GEMM input[B*iH*iW, cIn] @ W_hwoi[kH*kW*cOut, cIn]^T -> cols[B, iH, iW, kH, kW, cOut]
		// followed by zero-atomic coalesced col2im_2d_nhwc with in-register fused bias/res/act/clamp.
		// Eliminates (inDilH*inDilW)x wasted im2col scratch & GEMM FLOPs for ConvTranspose and dInput.
		if gc == 1 && (inDilH > 1 || inDilW > 1) && sH == 1 && sW == 1 && kDilH == 1 && kDilW == 1 {
			if suffix, ok := ptx.DTypeSuffix(dt); ok {
				wBuf := kernel
				var wTemp *Buffer
				if !isHWOI {
					var wPerm []int
					if isHWIO {
						wPerm = []int{0, 1, 3, 2}
					} else { // isOHWI: [cOut, kH, kW, cIn] -> [kH, kW, cOut, cIn]
						wPerm = []int{1, 2, 0, 3}
					}
					if !isIdentityPermIgnoringOnes(kernel.shape.Dimensions, wPerm) {
						var err error
						wTemp, err = e.transposeTempInContext(kernel, wPerm, deviceNum, stream)
						if err != nil {
							return true, err
						}
						defer func() { _ = wTemp.finalizeOnStreamInContextLocked(stream) }()
						wBuf = wTemp
					}
				}
				M := B * iH * iW
				N := kH * kW * cOut
				colBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, M, N), stream)
				if err != nil {
					return true, err
				}
				defer func() { _ = colBuf.finalizeOnStreamInContextLocked(stream) }()

				if err := e.execCuBLASGemmInContext(input, wBuf, colBuf, 1, M, N, cIn, false, true, accDT, stream); err != nil {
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
				biasPtr, resPtr, clampMinPtr, clampMaxPtr, err := epBufs.devicePtrsLocked()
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
				epSpec := buildConvEpilogueSpec(p, epBufs)

				var vecElems int
				var vecName string
				switch dt {
				case dtypes.Float32:
					vecElems, vecName = 4, "col2im_2d_nhwc_vec4_f32"
				case dtypes.Float64:
					vecElems, vecName = 2, "col2im_2d_nhwc_vec2_f64"
				case dtypes.Float16:
					vecElems, vecName = 8, "col2im_2d_nhwc_vec8_f16"
				case dtypes.BFloat16:
					vecElems, vecName = 8, "col2im_2d_nhwc_vec8_bf16"
				}
				aligned16 := (uint64(colPtr)&15) == 0 && (uint64(outPtr)&15) == 0 &&
					(biasPtr == 0 || (uint64(biasPtr)&15) == 0) &&
					(resPtr == 0 || (uint64(resPtr)&15) == 0)
				kName := "col2im_2d_nhwc_" + suffix
				total := uint64(out.shape.Size())
				if vecElems > 0 && cOut%vecElems == 0 && aligned16 {
					kName = vecName
					total /= uint64(vecElems)
				}
				fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, kName)
				if err != nil {
					return true, err
				}
				ka := arena.GetKernelArgs()
				defer arena.PutKernelArgs(ka)
				ka.PushUint64(uint64(colPtr))
				ka.PushUint64(uint64(biasPtr))
				ka.PushUint64(uint64(resPtr))
				ka.PushUint64(uint64(clampMinPtr))
				ka.PushUint64(uint64(clampMaxPtr))
				ka.PushUint64(uint64(outPtr))
				ka.PushUint64(total)
				arena.PushValue(ka, spec)
				arena.PushValue(ka, epSpec)
				err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				return true, err
			}
		}

		// Direct shared-memory 3x3 stride-1 pad-1 kernel for small C_in (zero im2col!).
		if gc == 1 && epBufs.res == nil && !epBufs.hasClamp() && isHWIO && kH == 3 && kW == 3 && sH == 1 && sW == 1 &&
			inDilH == 1 && inDilW == 1 && kDilH == 1 && kDilW == 1 &&
			iH == oH && iW == oW && padH == 1 && padW == 1 &&
			len(p.Paddings) >= 2 && p.Paddings[0][1] == 1 && p.Paddings[1][1] == 1 {
			if handled, err := e.tryExecConv2D3x3SmallCInInContext(input, kernel, epBufs.bias, out, B, iH, iW, cIn, cOut, p.Activation, stream); err != nil || handled {
				return true, err
			}
		}

		// Optional cuDNN implicit-GEMM / Tensor Core 2D NHWC convolution (zero im2col!).
		if gc == 1 || isOHWI {
			if handled, err := e.tryExecCuDNNConv2DFwdInContext(p, input, kernel, epBufs, out, isHWOI, isOHWI, deviceNum, stream); err != nil || handled {
				return true, err
			}
		}
		if gc != 1 || (elemBytes != 2 && elemBytes != 4) {
			return false, nil
		}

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
		rhsTrans := isOHWI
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
		if !epBufs.hasClamp() && (epBufs.bias != nil || epBufs.res != nil || p.Activation != compute.ActivationNone) {
			if ok, err := e.tryExecCuBLASLtGemmEpilogueInContext(colBuf, wBuf, out, epBufs.bias, epBufs.res, M, N, K, false, rhsTrans, accDT, p.Activation, stream); err != nil {
				return true, err
			} else if ok {
				return true, nil
			}
		}
		if err := e.execCuBLASGemmInContext(colBuf, wBuf, out, 1, M, N, K, false, rhsTrans, accDT, stream); err != nil {
			return true, err
		}
		return true, e.launchConvEpilogueInContext(p, out, epBufs, stream)
	}
	if gc != 1 || (elemBytes != 2 && elemBytes != 4) {
		return false, nil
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

		// Zero-copy 1x1 stride-1 pad-0 dKernel: direct input^T @ dOut GEMM!
		if kH == 1 && kW == 1 && sH == 1 && sW == 1 && kDilH == 1 && kDilW == 1 &&
			padH == 0 && padW == 0 && inDilH == 1 && inDilW == 1 && iH == vH && iW == vW {
			Mv := B * vH * vW
			return true, e.execCuBLASGemmInContext(input, kernel, out, 1, cIn, cOut, Mv, true, false, accDT, stream)
		}

		// Optional cuDNN implicit-GEMM / Tensor Core backward filter (zero im2col!).
		if handled, err := e.tryExecCuDNNConv2DBwdFilterInContext(p, input, kernel, out, deviceNum, stream); err != nil || handled {
			return true, err
		}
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
	axes := p.Axes
	inStrides := ptx.RowMajorStrides(input.shape.Dimensions)

	gc := p.ChannelGroupCount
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
		if len(p.Strides) > 0 {
			spec.Strides[s] = uint64(p.Strides[s])
		} else {
			spec.Strides[s] = 1
		}
		if len(p.Paddings) > 0 {
			spec.PadLow[s] = int64(p.Paddings[s][0])
		}
		if len(p.InputDilations) > 0 {
			spec.InDilations[s] = uint64(p.InputDilations[s])
		} else {
			spec.InDilations[s] = 1
		}
		if len(p.KernelDilations) > 0 {
			spec.KDilations[s] = uint64(p.KernelDilations[s])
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
	axes := p.Axes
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
	spec.ChanGroups = uint32(p.ChannelGroupCount)
	spec.BatchGroups = uint32(p.BatchGroupCount)
	spec.KInChans = uint64(kernel.shape.Dimensions[axes.KernelInputChannels])
	spec.OutBatchSize = uint64(out.shape.Dimensions[axes.OutputBatch])
	spec.OutChansPerCGroup = uint64(cOut / p.ChannelGroupCount)
	spec.OutChansPerBGroup = uint64(cOut / p.BatchGroupCount)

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
		if len(p.Strides) > 0 {
			spec.Strides[s] = uint64(p.Strides[s])
		} else {
			spec.Strides[s] = 1
		}
		if len(p.Paddings) > 0 {
			spec.PadLow[s] = int64(p.Paddings[s][0])
		}
		if len(p.InputDilations) > 0 {
			spec.InDilations[s] = uint64(p.InputDilations[s])
		} else {
			spec.InDilations[s] = 1
		}
		if len(p.KernelDilations) > 0 {
			spec.KDilations[s] = uint64(p.KernelDilations[s])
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

	// Fast 128-bit vectorized 2x2 stride-2 NHWC MaxPool / SumPool (MeanPool) for Float32.
	if rank == 4 && out.shape.DType == dtypes.Float32 && (op == 0 || op == 2) &&
		in.shape.Dimensions[3]%4 == 0 && total/4 <= 0xFFFFFFFF &&
		uint64(inPtr)%16 == 0 && uint64(outPtr)%16 == 0 {
		w0, w1, w2, w3 := 1, 1, 1, 1
		if len(p.windowDimensions) == 4 {
			w0, w1, w2, w3 = p.windowDimensions[0], p.windowDimensions[1], p.windowDimensions[2], p.windowDimensions[3]
		}
		s0, s1, s2, s3 := w0, w1, w2, w3
		if len(p.strides) == 4 {
			s0, s1, s2, s3 = p.strides[0], p.strides[1], p.strides[2], p.strides[3]
		}
		dilOK := true
		for _, d := range p.inputDilations {
			if d != 1 {
				dilOK = false
			}
		}
		for _, d := range p.windowDilations {
			if d != 1 {
				dilOK = false
			}
		}
		padZero := true
		for _, pd := range p.paddings {
			if pd[0] != 0 || pd[1] != 0 {
				padZero = false
			}
		}
		if !p.hasPostScale && w0 == 1 && w1 == 2 && w2 == 2 && w3 == 1 &&
			s0 == 1 && s1 == 2 && s2 == 2 && s3 == 1 &&
			dilOK && padZero &&
			in.shape.Dimensions[1] >= out.shape.Dimensions[1]*2 &&
			in.shape.Dimensions[2] >= out.shape.Dimensions[2]*2 {
			kname := "reduce_window_max_2x2_s2_nhwc_vec4_f32"
			if op == 0 {
				kname = "reduce_window_sum_2x2_s2_nhwc_vec4_f32"
			}
			fnFast, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, kname)
			if err != nil {
				return err
			}
			totalVec4 := uint32(total / 4)
			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			ka.PushUint64(uint64(inPtr))
			ka.PushUint64(uint64(outPtr))
			ka.PushUint32(totalVec4)
			ka.PushUint32(uint32(in.shape.Dimensions[1]))
			ka.PushUint32(uint32(in.shape.Dimensions[2]))
			ka.PushUint32(uint32(out.shape.Dimensions[1]))
			ka.PushUint32(uint32(out.shape.Dimensions[2]))
			ka.PushUint32(uint32(in.shape.Dimensions[3] / 4))
			err = e.backend.api.LaunchKernel(fnFast, ptx.Grid1D(uint64(totalVec4), ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return err
		}
	}

	// Fast 2D NHWC spatial ReduceWindow (Max / Min / Sum / Product) with 128-bit coalesced channel vectorization.
	if rank == 4 && (out.shape.DType == dtypes.Float32 || out.shape.DType == dtypes.Float64 ||
		out.shape.DType == dtypes.Float16 || out.shape.DType == dtypes.BFloat16) &&
		in.shape.Dimensions[0] == out.shape.Dimensions[0] &&
		in.shape.Dimensions[3] == out.shape.Dimensions[3] {
		w0, w1, w2, w3 := 1, 1, 1, 1
		if len(p.windowDimensions) == 4 {
			w0, w1, w2, w3 = p.windowDimensions[0], p.windowDimensions[1], p.windowDimensions[2], p.windowDimensions[3]
		}
		s0, s1, s2, s3 := w0, w1, w2, w3
		if len(p.strides) == 4 {
			s0, s1, s2, s3 = p.strides[0], p.strides[1], p.strides[2], p.strides[3]
		}
		baseDilOK := true
		for _, d := range p.inputDilations {
			if d > 1 {
				baseDilOK = false
			}
		}
		padBCZero := true
		var padH, padW int32
		if len(p.paddings) == 4 {
			if p.paddings[0][0] != 0 || p.paddings[0][1] != 0 || p.paddings[3][0] != 0 || p.paddings[3][1] != 0 {
				padBCZero = false
			}
			padH = int32(p.paddings[1][0])
			padW = int32(p.paddings[2][0])
		}
		wdH, wdW := 1, 1
		if len(p.windowDilations) == 4 {
			if p.windowDilations[1] > 0 {
				wdH = p.windowDilations[1]
			}
			if p.windowDilations[2] > 0 {
				wdW = p.windowDilations[2]
			}
		}
		if w0 == 1 && w3 == 1 && s0 == 1 && s3 == 1 && (w1 > 1 || w2 > 1 || s1 > 1 || s2 > 1 || padH != 0 || padW != 0) && baseDilOK && padBCZero {
			C := out.shape.Dimensions[3]
			oH, oW := out.shape.Dimensions[1], out.shape.Dimensions[2]
			postScale := 1.0
			if p.hasPostScale {
				postScale = p.postScale
			}
			spec2D := ptx.ReduceWindow2DNHWCSpec{
				Batch:     uint32(out.shape.Dimensions[0]),
				Channels:  uint32(C),
				InH:       uint32(in.shape.Dimensions[1]),
				InW:       uint32(in.shape.Dimensions[2]),
				OutH:      uint32(oH),
				OutW:      uint32(oW),
				WinH:      uint32(w1),
				WinW:      uint32(w2),
				StrideH:   uint32(s1),
				StrideW:   uint32(s2),
				PadH:      padH,
				PadW:      padW,
				WinDilH:   uint32(wdH),
				WinDilW:   uint32(wdW),
				Op:        op,
				PostScale: postScale,
			}
			// 2D block-collaborative global spatial pool (oH==1 && oW==1 && window >= 32):
			// splits H*W across 32 threads per channel vector for high SM occupancy.
			if oH == 1 && oW == 1 && wdH == 1 && wdW == 1 && w1*w2 >= 32 {
				kname := "reduce_window_2d_nhwc_global_" + suffix
				cCount := uint64(C)
				if uint64(inPtr)%16 == 0 && uint64(outPtr)%16 == 0 {
					if out.shape.DType == dtypes.Float32 && C%4 == 0 {
						kname = "reduce_window_2d_nhwc_global_vec4_f32"
						cCount = uint64(C / 4)
					} else if out.shape.DType == dtypes.Float16 && C%8 == 0 {
						kname = "reduce_window_2d_nhwc_global_vec8_f16"
						cCount = uint64(C / 8)
					} else if out.shape.DType == dtypes.BFloat16 && C%8 == 0 {
						kname = "reduce_window_2d_nhwc_global_vec8_bf16"
						cCount = uint64(C / 8)
					}
				}
				fnGlob, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, kname)
				if err != nil {
					return err
				}
				gridX := uint32((cCount + 7) / 8)
				gridY := uint32(out.shape.Dimensions[0])
				if gridY > 65535 {
					gridY = 65535
				}
				ka := arena.GetKernelArgs()
				defer arena.PutKernelArgs(ka)
				ka.PushUint64(uint64(inPtr))
				ka.PushUint64(uint64(outPtr))
				arena.PushValue(ka, spec2D)
				err = e.backend.api.LaunchKernel(fnGlob, gridX, gridY, 1, 8, 32, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				return err
			}
			kname := "reduce_window_2d_nhwc_" + suffix
			launchTotal := total
			if uint64(inPtr)%16 == 0 && uint64(outPtr)%16 == 0 {
				if out.shape.DType == dtypes.Float32 && C%4 == 0 {
					kname = "reduce_window_2d_nhwc_vec4_f32"
					launchTotal = total / 4
				} else if out.shape.DType == dtypes.Float16 && C%8 == 0 {
					kname = "reduce_window_2d_nhwc_vec8_f16"
					launchTotal = total / 8
				} else if out.shape.DType == dtypes.BFloat16 && C%8 == 0 {
					kname = "reduce_window_2d_nhwc_vec8_bf16"
					launchTotal = total / 8
				}
			}
			fn2D, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, kname)
			if err != nil {
				return err
			}
			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			ka.PushUint64(uint64(inPtr))
			ka.PushUint64(uint64(outPtr))
			ka.PushUint64(launchTotal)
			arena.PushValue(ka, spec2D)
			err = e.backend.api.LaunchKernel(fn2D, ptx.Grid1D(launchTotal, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return err
		}
	}

	// Fast 2D NCHW spatial ReduceWindow (Max / Min / Sum / Product) & warp-collaborative global pooling.
	if rank == 4 && (out.shape.DType == dtypes.Float32 || out.shape.DType == dtypes.Float64 ||
		out.shape.DType == dtypes.Float16 || out.shape.DType == dtypes.BFloat16) &&
		in.shape.Dimensions[0] == out.shape.Dimensions[0] &&
		in.shape.Dimensions[1] == out.shape.Dimensions[1] {
		w0, w1, w2, w3 := 1, 1, 1, 1
		if len(p.windowDimensions) == 4 {
			w0, w1, w2, w3 = p.windowDimensions[0], p.windowDimensions[1], p.windowDimensions[2], p.windowDimensions[3]
		}
		s0, s1, s2, s3 := w0, w1, w2, w3
		if len(p.strides) == 4 {
			s0, s1, s2, s3 = p.strides[0], p.strides[1], p.strides[2], p.strides[3]
		}
		baseDilOK := true
		for _, d := range p.inputDilations {
			if d > 1 {
				baseDilOK = false
			}
		}
		padBCZero := true
		var padH, padW int32
		if len(p.paddings) == 4 {
			if p.paddings[0][0] != 0 || p.paddings[0][1] != 0 || p.paddings[1][0] != 0 || p.paddings[1][1] != 0 {
				padBCZero = false
			}
			padH = int32(p.paddings[2][0])
			padW = int32(p.paddings[3][0])
		}
		wdH, wdW := 1, 1
		if len(p.windowDilations) == 4 {
			if p.windowDilations[2] > 0 {
				wdH = p.windowDilations[2]
			}
			if p.windowDilations[3] > 0 {
				wdW = p.windowDilations[3]
			}
		}
		if w0 == 1 && w1 == 1 && s0 == 1 && s1 == 1 && baseDilOK && padBCZero {
			batchC := uint64(out.shape.Dimensions[0]) * uint64(out.shape.Dimensions[1])
			if batchC <= 0xFFFFFFFF {
				outH, outW := out.shape.Dimensions[2], out.shape.Dimensions[3]
				postScale := 1.0
				if p.hasPostScale {
					postScale = p.postScale
				}
				spec2D := ptx.ReduceWindow2DNCHWSpec{
					BatchC:    uint32(batchC),
					InH:       uint32(in.shape.Dimensions[2]),
					InW:       uint32(in.shape.Dimensions[3]),
					OutH:      uint32(outH),
					OutW:      uint32(outW),
					WinH:      uint32(w2),
					WinW:      uint32(w3),
					StrideH:   uint32(s2),
					StrideW:   uint32(s3),
					PadH:      padH,
					PadW:      padW,
					WinDilH:   uint32(wdH),
					WinDilW:   uint32(wdW),
					Op:        op,
					PostScale: postScale,
				}
				if w2*w3 >= 32 && wdH == 1 && wdW == 1 && outH*outW <= 16 {
					fnGlob, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, "reduce_window_2d_nchw_global_"+suffix)
					if err != nil {
						return err
					}
					const warpsPerBlock = 4
					const blockSize = warpsPerBlock * 32
					ka := arena.GetKernelArgs()
					defer arena.PutKernelArgs(ka)
					ka.PushUint64(uint64(inPtr))
					ka.PushUint64(uint64(outPtr))
					ka.PushUint64(total)
					arena.PushValue(ka, spec2D)
					err = e.backend.api.LaunchKernel(fnGlob, ptx.Grid1D(total, warpsPerBlock), 1, 1, blockSize, 1, 1, 0, stream, ka.ParamsPtr())
					runtime.KeepAlive(ka)
					return err
				}
				fn2D, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, "reduce_window_2d_nchw_"+suffix)
				if err != nil {
					return err
				}
				ka := arena.GetKernelArgs()
				defer arena.PutKernelArgs(ka)
				ka.PushUint64(uint64(inPtr))
				ka.PushUint64(uint64(outPtr))
				ka.PushUint64(total)
				arena.PushValue(ka, spec2D)
				err = e.backend.api.LaunchKernel(fn2D, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				return err
			}
		}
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
	srcTotal := uint64(source.shape.Size())
	rank := operand.shape.Rank()
	p := node.data.(selectAndScatterParams)

	// Fast 128-bit vectorized non-overlapping 2x2 stride-2 NHWC SelectAndScatterMax for Float32:
	// writes all 4 slots directly, eliminating both MemsetD8Async and atomicAdd.
	if srcTotal > 0 && rank == 4 && out.shape.DType == dtypes.Float32 && !p.isMin &&
		operand.shape.Dimensions[3]%4 == 0 && srcTotal/4 <= 0xFFFFFFFF {
		w0, w1, w2, w3 := 1, 1, 1, 1
		if len(p.windowDimensions) == 4 {
			w0, w1, w2, w3 = p.windowDimensions[0], p.windowDimensions[1], p.windowDimensions[2], p.windowDimensions[3]
		}
		s0, s1, s2, s3 := w0, w1, w2, w3
		if len(p.windowStrides) == 4 {
			s0, s1, s2, s3 = p.windowStrides[0], p.windowStrides[1], p.windowStrides[2], p.windowStrides[3]
		}
		padZero := true
		for _, pd := range p.paddings {
			if pd[0] != 0 || pd[1] != 0 {
				padZero = false
			}
		}
		if w0 == 1 && w1 == 2 && w2 == 2 && w3 == 1 &&
			s0 == 1 && s1 == 2 && s2 == 2 && s3 == 1 &&
			padZero &&
			operand.shape.Dimensions[0] == source.shape.Dimensions[0] &&
			operand.shape.Dimensions[1] == source.shape.Dimensions[1]*2 &&
			operand.shape.Dimensions[2] == source.shape.Dimensions[2]*2 &&
			operand.shape.Dimensions[3] == source.shape.Dimensions[3] {
			opPtr, err := operand.devicePtrLocked()
			if err != nil {
				return err
			}
			srcPtr, err := source.devicePtrLocked()
			if err != nil {
				return err
			}
			if uint64(opPtr)%16 == 0 && uint64(srcPtr)%16 == 0 && uint64(outPtr)%16 == 0 {
				fnFast, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, "select_and_scatter_max_2x2_s2_nhwc_vec4_f32")
				if err != nil {
					return err
				}
				srcTotalVec4 := uint32(srcTotal / 4)
				ka := arena.GetKernelArgs()
				defer arena.PutKernelArgs(ka)
				ka.PushUint64(uint64(opPtr))
				ka.PushUint64(uint64(srcPtr))
				ka.PushUint64(uint64(outPtr))
				ka.PushUint32(srcTotalVec4)
				ka.PushUint32(uint32(operand.shape.Dimensions[1]))
				ka.PushUint32(uint32(operand.shape.Dimensions[2]))
				ka.PushUint32(uint32(source.shape.Dimensions[1]))
				ka.PushUint32(uint32(source.shape.Dimensions[2]))
				ka.PushUint32(uint32(operand.shape.Dimensions[3] / 4))
				err = e.backend.api.LaunchKernel(fnFast, ptx.Grid1D(uint64(srcTotalVec4), ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				return err
			}
		}
	}

	if err := e.backend.api.MemsetD8Async(outPtr, 0, uintptr(out.shape.ByteSize()), stream); err != nil {
		return err
	}
	if srcTotal == 0 {
		return nil
	}
	if rank == 0 {
		return e.execCopyBytesInContext(source, out, stream)
	}
	if rank > ptx.MaxBroadcastRank {
		return errors.Errorf("backend %q: SelectAndScatter rank %d exceeds max %d", BackendName, rank, ptx.MaxBroadcastRank)
	}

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
