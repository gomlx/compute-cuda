// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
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

func (e *Executable) execFusedLinearAttentionInContext(
	node *irNode,
	inBufs []*Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) ([]*Buffer, error) {
	p := node.data.(fusedLinearAttentionParams)
	qBuf, kBuf, vBuf := inBufs[0], inBufs[1], inBufs[2]
	dt := qBuf.shape.DType
	qkvDT, ok := ptx.LinearAttnDTypeCode(dt)
	if !ok {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLinearAttention unsupported dtype %s", BackendName, dt)
	}

	seqAxis := p.axesLayout.SeqAxis()
	headsAxis := p.axesLayout.HeadsAxis()

	B := uint64(qBuf.shape.Dimensions[0])
	S := uint64(qBuf.shape.Dimensions[seqAxis])
	numKHeads := uint64(qBuf.shape.Dimensions[headsAxis])
	headKDim := uint64(qBuf.shape.Dimensions[3])
	numVHeads := uint64(vBuf.shape.Dimensions[headsAxis])
	headVDim := uint64(vBuf.shape.Dimensions[3])

	outShape := vBuf.shape.Clone()
	outBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
	if err != nil {
		return nil, err
	}

	var stateBuf *Buffer
	stateDType := dtypes.Float32
	if dt == dtypes.Float64 {
		stateDType = dtypes.Float64
	}
	if p.returnFinalState {
		stateBuf, err = e.backend.newExecBufferOnStreamInContextLocked(
			deviceNum, shapes.Make(stateDType, int(B), int(numVHeads), int(headKDim), int(headVDim)), stream,
		)
		if err != nil {
			_ = outBuf.finalizeOnStreamInContextLocked(stream)
			return nil, err
		}
	}

	if outShape.IsZeroSize() {
		if stateBuf != nil {
			if p.initStateIdx >= 0 {
				if !stateBuf.shape.IsZeroSize() && inBufs[p.initStateIdx].shape.DType == stateDType {
					srcPtr, err := inBufs[p.initStateIdx].devicePtrLocked()
					if err != nil {
						_ = outBuf.finalizeOnStreamInContextLocked(stream)
						_ = stateBuf.finalizeOnStreamInContextLocked(stream)
						return nil, err
					}
					dstPtr, err := stateBuf.devicePtrLocked()
					if err != nil {
						_ = outBuf.finalizeOnStreamInContextLocked(stream)
						_ = stateBuf.finalizeOnStreamInContextLocked(stream)
						return nil, err
					}
					if err := e.backend.api.MemcpyDtoDAsync(dstPtr, srcPtr, uintptr(stateBuf.shape.ByteSize()), stream); err != nil {
						_ = outBuf.finalizeOnStreamInContextLocked(stream)
						_ = stateBuf.finalizeOnStreamInContextLocked(stream)
						return nil, err
					}
				} else if !stateBuf.shape.IsZeroSize() {
					if err := e.execConvertDTypeInContext(inBufs[p.initStateIdx], stateBuf, stream); err != nil {
						_ = outBuf.finalizeOnStreamInContextLocked(stream)
						_ = stateBuf.finalizeOnStreamInContextLocked(stream)
						return nil, err
					}
				}
			} else if !stateBuf.shape.IsZeroSize() {
				dstPtr, err := stateBuf.devicePtrLocked()
				if err != nil {
					_ = outBuf.finalizeOnStreamInContextLocked(stream)
					_ = stateBuf.finalizeOnStreamInContextLocked(stream)
					return nil, err
				}
				if err := e.backend.api.MemsetD8Async(dstPtr, 0, uintptr(stateBuf.shape.ByteSize()), stream); err != nil {
					_ = outBuf.finalizeOnStreamInContextLocked(stream)
					_ = stateBuf.finalizeOnStreamInContextLocked(stream)
					return nil, err
				}
			}
			return []*Buffer{outBuf, stateBuf}, nil
		}
		return []*Buffer{outBuf}, nil
	}

	cleanup := func() {
		_ = outBuf.finalizeOnStreamInContextLocked(stream)
		if stateBuf != nil {
			_ = stateBuf.finalizeOnStreamInContextLocked(stream)
		}
	}

	qPtr, err := qBuf.devicePtrLocked()
	if err != nil {
		cleanup()
		return nil, err
	}
	kPtr, err := kBuf.devicePtrLocked()
	if err != nil {
		cleanup()
		return nil, err
	}
	vPtr, err := vBuf.devicePtrLocked()
	if err != nil {
		cleanup()
		return nil, err
	}
	outPtr, err := outBuf.devicePtrLocked()
	if err != nil {
		cleanup()
		return nil, err
	}

	var gPtr, betaPtr, initStatePtr, finalStatePtr driver.DevicePtr
	var gDT, betaDT, stateDT, decayMode, hasBeta, hasInitState uint32
	if p.logDecayIdx >= 0 {
		gb := inBufs[p.logDecayIdx]
		gPtr, err = gb.devicePtrLocked()
		if err != nil {
			cleanup()
			return nil, err
		}
		gDT, ok = ptx.LinearAttnDTypeCode(gb.shape.DType)
		if !ok {
			cleanup()
			return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLinearAttention unsupported LogDecay dtype %s", BackendName, gb.shape.DType)
		}
		if p.channelDecay {
			decayMode = 2
		} else {
			decayMode = 1
		}
	}
	if p.betaIdx >= 0 {
		bb := inBufs[p.betaIdx]
		betaPtr, err = bb.devicePtrLocked()
		if err != nil {
			cleanup()
			return nil, err
		}
		betaDT, ok = ptx.LinearAttnDTypeCode(bb.shape.DType)
		if !ok {
			cleanup()
			return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLinearAttention unsupported Beta dtype %s", BackendName, bb.shape.DType)
		}
		hasBeta = 1
	}
	if p.initStateIdx >= 0 {
		sb := inBufs[p.initStateIdx]
		initStatePtr, err = sb.devicePtrLocked()
		if err != nil {
			cleanup()
			return nil, err
		}
		stateDT, ok = ptx.LinearAttnDTypeCode(sb.shape.DType)
		if !ok {
			cleanup()
			return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLinearAttention unsupported InitialState dtype %s", BackendName, sb.shape.DType)
		}
		hasInitState = 1
	}

	var wsStateBuf *Buffer
	if stateBuf != nil {
		finalStatePtr, err = stateBuf.devicePtrLocked()
		if err != nil {
			cleanup()
			return nil, err
		}
	} else if headKDim > 256 {
		// General fallback needs a temporary state buffer when Dk > 256 and ReturnFinalState == false.
		wsStateBuf, err = e.backend.newExecBufferOnStreamInContextLocked(
			deviceNum, shapes.Make(stateDType, int(B), int(numVHeads), int(headKDim), int(headVDim)), stream,
		)
		if err != nil {
			cleanup()
			return nil, err
		}
		defer func() { _ = wsStateBuf.finalizeOnStreamInContextLocked(stream) }()
		finalStatePtr, err = wsStateBuf.devicePtrLocked()
		if err != nil {
			cleanup()
			return nil, err
		}
	}

	scale := p.queryScale
	if scale == 0 {
		scale = 1.0 / math.Sqrt(float64(headKDim))
	} else if scale < 0 {
		scale = 1.0
	}

	var isBSHD, useNorm, tiledKV, retFinal uint32
	if p.axesLayout == compute.AttentionAxesLayoutBSHD {
		isBSHD = 1
	}
	if p.useQKL2Norm {
		useNorm = 1
	}
	if p.tiledKVHeads {
		tiledKV = 1
	}
	if p.returnFinalState {
		retFinal = 1
	}

	spec := ptx.LinearAttnSpec{
		B:                B,
		S:                S,
		NumKHeads:        numKHeads,
		NumVHeads:        numVHeads,
		HeadKDim:         headKDim,
		HeadVDim:         headVDim,
		QueryScaleF32:    float32(scale),
		IsBSHD:           isBSHD,
		QKVDType:         qkvDT,
		GDType:           gDT,
		BetaDType:        betaDT,
		StateDType:       stateDT,
		DecayMode:        decayMode,
		HasBeta:          hasBeta,
		HasInitState:     hasInitState,
		UseQKL2Norm:      useNorm,
		TiledKVHeads:     tiledKV,
		ReturnFinalState: retFinal,
		QueryScaleF64:    scale,
	}

	var kname string
	var colsPerBlock uint64 = 4
	var blockY uint32 = 4
	if dt == dtypes.Float64 {
		kname = "fused_linear_attn_general_f64"
	} else {
		switch headKDim {
		case 32:
			kname = "fused_linear_attn_reg_d32"
			colsPerBlock = 8
			blockY = 2
		case 64:
			kname = "fused_linear_attn_reg_d64"
			colsPerBlock = 8
			blockY = 2
		case 128:
			kname = "fused_linear_attn_reg_d128"
			colsPerBlock = 8
			blockY = 2
		case 256:
			kname = "fused_linear_attn_reg_d256"
			colsPerBlock = 8
			blockY = 2
		default:
			kname = "fused_linear_attn_general_f32"
		}
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleLinearAttn, kname)
	if err != nil {
		cleanup()
		return nil, err
	}

	gridX := uint32(numVHeads)
	gridY := uint32(B)
	gridZ := uint32((headVDim + colsPerBlock - 1) / colsPerBlock)

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(qPtr))
	ka.PushUint64(uint64(kPtr))
	ka.PushUint64(uint64(vPtr))
	ka.PushUint64(uint64(gPtr))
	ka.PushUint64(uint64(betaPtr))
	ka.PushUint64(uint64(initStatePtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(uint64(finalStatePtr))
	arena.PushValue(ka, spec)

	err = e.backend.api.LaunchKernel(fn, gridX, gridY, gridZ, 32, blockY, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	if err != nil {
		cleanup()
		return nil, err
	}
	if stateBuf != nil {
		return []*Buffer{outBuf, stateBuf}, nil
	}
	return []*Buffer{outBuf}, nil
}
