// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"runtime"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/pkg/errors"
)

type convEpilogueBufs struct {
	bias     *Buffer
	res      *Buffer
	clampMin *Buffer
	clampMax *Buffer
}

func (ep convEpilogueBufs) hasClamp() bool {
	return ep.clampMin != nil && ep.clampMax != nil
}

func hasConvEpilogue(p convGeneralParams, bufs convEpilogueBufs) bool {
	return bufs.bias != nil || bufs.res != nil || p.Activation != compute.ActivationNone || bufs.hasClamp()
}

func buildConvEpilogueSpec(p convGeneralParams, bufs convEpilogueBufs) ptx.ConvEpilogueSpec {
	var flags uint32
	if bufs.bias != nil {
		flags |= ptx.ConvEpilogueBias
	}
	if bufs.res != nil {
		flags |= ptx.ConvEpilogueRes
	}
	if bufs.hasClamp() {
		flags |= ptx.ConvEpilogueClamp
	}
	return ptx.ConvEpilogueSpec{
		ActParam: p.ActivationParam,
		Flags:    flags,
		Act:      uint32(p.Activation),
	}
}

func (ep convEpilogueBufs) devicePtrsLocked() (biasPtr, resPtr, clampMinPtr, clampMaxPtr driver.DevicePtr, err error) {
	if ep.bias != nil {
		biasPtr, err = ep.bias.devicePtrLocked()
		if err != nil {
			return 0, 0, 0, 0, err
		}
	}
	if ep.res != nil {
		resPtr, err = ep.res.devicePtrLocked()
		if err != nil {
			return 0, 0, 0, 0, err
		}
	}
	if ep.clampMin != nil {
		clampMinPtr, err = ep.clampMin.devicePtrLocked()
		if err != nil {
			return 0, 0, 0, 0, err
		}
	}
	if ep.clampMax != nil {
		clampMaxPtr, err = ep.clampMax.devicePtrLocked()
		if err != nil {
			return 0, 0, 0, 0, err
		}
	}
	return biasPtr, resPtr, clampMinPtr, clampMaxPtr, nil
}

func convEpilogueBlockDim(n uint32) uint32 {
	if n <= 32 {
		return 32
	}
	if n <= 64 {
		return 64
	}
	if n <= 128 {
		return 128
	}
	return 256
}

// launchConvEpilogueInContext applies a fused bias + residual + activation + clamp epilogue
// to out in-place, dispatching to the 128-bit vectorized NCHW epilogue for 4D NCHW outputs
// or the channels-last epilogue for 1D NLC / 2D NHWC outputs.
func (e *Executable) launchConvEpilogueInContext(
	p convGeneralParams,
	out *Buffer,
	bufs convEpilogueBufs,
	stream driver.Stream,
) error {
	if !hasConvEpilogue(p, bufs) {
		return nil
	}
	if out.shape.Rank() == 4 && p.Axes.OutputChannels == 1 {
		B := out.shape.Dimensions[0]
		C := out.shape.Dimensions[1]
		HW := out.shape.Dimensions[2] * out.shape.Dimensions[3]
		return e.launchConvNCHWEpilogueInContext(out, bufs, B, C, HW, buildConvEpilogueSpec(p, bufs), stream)
	}
	N := out.shape.Dimensions[p.Axes.OutputChannels]
	M := out.shape.Size() / N
	if !bufs.hasClamp() {
		return e.launchConvBiasActInContext(out, bufs.bias, bufs.res, M, N, p.Activation, p.ActivationParam, stream)
	}
	return e.launchConvChannelsLastClampEpilogueInContext(out, bufs, M, N, buildConvEpilogueSpec(p, bufs), stream)
}

func (e *Executable) launchConvNCHWEpilogueInContext(
	out *Buffer,
	bufs convEpilogueBufs,
	B, C, HW int,
	ep ptx.ConvEpilogueSpec,
	stream driver.Stream,
) error {
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	biasPtr, resPtr, clampMinPtr, clampMaxPtr, err := bufs.devicePtrsLocked()
	if err != nil {
		return err
	}

	dt := out.shape.DType
	if B > 0 && B <= 65535 && C > 0 && C <= 65535 && HW > 0 {
		if dt == dtypes.Float32 && HW%4 == 0 && uint64(outPtr)%16 == 0 && (bufs.res == nil || uint64(resPtr)%16 == 0) {
			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_bias_act_nchw_vec4_f32")
			if err != nil {
				return err
			}
			hwVec := uint32(HW / 4)
			blockX := convEpilogueBlockDim(hwVec)
			gridX := (hwVec + blockX - 1) / blockX
			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			ka.PushUint64(uint64(outPtr))
			ka.PushUint64(uint64(biasPtr))
			ka.PushUint64(uint64(resPtr))
			ka.PushUint64(uint64(clampMinPtr))
			ka.PushUint64(uint64(clampMaxPtr))
			ka.PushUint32(hwVec)
			ka.PushUint32(uint32(C))
			arena.PushValue(ka, ep)
			err = e.backend.api.LaunchKernel(fn, gridX, uint32(C), uint32(B), blockX, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return err
		}
		if (dt == dtypes.Float16 || dt == dtypes.BFloat16) && HW%8 == 0 && uint64(outPtr)%16 == 0 && (bufs.res == nil || uint64(resPtr)%16 == 0) {
			kname := "fused_bias_act_nchw_vec8_f16"
			if dt == dtypes.BFloat16 {
				kname = "fused_bias_act_nchw_vec8_bf16"
			}
			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
			if err != nil {
				return err
			}
			hwVec := uint32(HW / 8)
			blockX := convEpilogueBlockDim(hwVec)
			gridX := (hwVec + blockX - 1) / blockX
			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			ka.PushUint64(uint64(outPtr))
			ka.PushUint64(uint64(biasPtr))
			ka.PushUint64(uint64(resPtr))
			ka.PushUint64(uint64(clampMinPtr))
			ka.PushUint64(uint64(clampMaxPtr))
			ka.PushUint32(hwVec)
			ka.PushUint32(uint32(C))
			arena.PushValue(ka, ep)
			err = e.backend.api.LaunchKernel(fn, gridX, uint32(C), uint32(B), blockX, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return err
		}
		if (dt == dtypes.Float16 || dt == dtypes.BFloat16) && HW%4 == 0 && uint64(outPtr)%8 == 0 && (bufs.res == nil || uint64(resPtr)%8 == 0) {
			kname := "fused_bias_act_nchw_vec4_f16"
			if dt == dtypes.BFloat16 {
				kname = "fused_bias_act_nchw_vec4_bf16"
			}
			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
			if err != nil {
				return err
			}
			hwVec := uint32(HW / 4)
			blockX := convEpilogueBlockDim(hwVec)
			gridX := (hwVec + blockX - 1) / blockX
			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			ka.PushUint64(uint64(outPtr))
			ka.PushUint64(uint64(biasPtr))
			ka.PushUint64(uint64(resPtr))
			ka.PushUint64(uint64(clampMinPtr))
			ka.PushUint64(uint64(clampMaxPtr))
			ka.PushUint32(hwVec)
			ka.PushUint32(uint32(C))
			arena.PushValue(ka, ep)
			err = e.backend.api.LaunchKernel(fn, gridX, uint32(C), uint32(B), blockX, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return err
		}
	}

	suffix, ok := ptx.DTypeSuffix(dt)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: ConvGeneral NCHW epilogue dtype %s", BackendName, dt)
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_bias_act_nchw_"+suffix)
	if err != nil {
		return err
	}
	total := uint64(B) * uint64(C) * uint64(HW)
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(resPtr))
	ka.PushUint64(uint64(clampMinPtr))
	ka.PushUint64(uint64(clampMaxPtr))
	ka.PushUint64(total)
	ka.PushUint64(uint64(C))
	ka.PushUint64(uint64(HW))
	arena.PushValue(ka, ep)
	err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) launchConvChannelsLastClampEpilogueInContext(
	out *Buffer,
	bufs convEpilogueBufs,
	M, N int,
	ep ptx.ConvEpilogueSpec,
	stream driver.Stream,
) error {
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	biasPtr, resPtr, clampMinPtr, clampMaxPtr, err := bufs.devicePtrsLocked()
	if err != nil {
		return err
	}
	suffix, ok := ptx.DTypeSuffix(out.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: ConvGeneral epilogue dtype %s", BackendName, out.shape.DType)
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_bias_act_cl_ep_"+suffix)
	if err != nil {
		return err
	}
	total := uint64(M) * uint64(N)
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(resPtr))
	ka.PushUint64(uint64(clampMinPtr))
	ka.PushUint64(uint64(clampMaxPtr))
	ka.PushUint64(total)
	ka.PushUint64(uint64(N))
	arena.PushValue(ka, ep)
	err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}
