// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"runtime"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/cublas"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

func (e *Executable) execFusedLinearAttentionInContext(
	node *irNode,
	inBufs []*Buffer,
	reusedStateBuf *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) ([]*Buffer, error) {
	p := node.data.(fusedLinearAttentionParams)
	qBuf, kBuf, vBuf := inBufs[0], inBufs[1], inBufs[2]
	dt := qBuf.shape.DType
	qkvDT, ok := ptx.LinearAttnDTypeCode(dt)
	if !ok {
		if reusedStateBuf != nil {
			_ = reusedStateBuf.finalizeOnStreamInContextLocked(stream)
		}
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLinearAttention unsupported dtype %s", BackendName, dt)
	}

	seqAxis := p.AxesLayout.SeqAxis()
	headsAxis := p.AxesLayout.HeadsAxis()

	B := uint64(kBuf.shape.Dimensions[0])
	S := uint64(kBuf.shape.Dimensions[seqAxis])
	numKHeads := uint64(kBuf.shape.Dimensions[headsAxis])
	headKDim := uint64(kBuf.shape.Dimensions[3])
	numVHeads := uint64(vBuf.shape.Dimensions[headsAxis])
	headVDim := uint64(vBuf.shape.Dimensions[3])

	outShape := vBuf.shape.Clone()
	outBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
	if err != nil {
		if reusedStateBuf != nil {
			_ = reusedStateBuf.finalizeOnStreamInContextLocked(stream)
		}
		return nil, err
	}

	var stateBuf *Buffer
	stateDType := dtypes.Float32
	if dt == dtypes.Float64 {
		stateDType = dtypes.Float64
	}
	if p.ReturnFinalState {
		if reusedStateBuf != nil {
			stateBuf = reusedStateBuf
		} else if p.HasOutHistWrite && p.InitStateIdx >= 0 {
			histShape := inBufs[p.InitStateIdx].shape
			stateBuf, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, histShape, stream)
			if err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				return nil, err
			}
			// Preserve all untouched history slots when non-donated.
			srcPtr, pErr1 := inBufs[p.InitStateIdx].devicePtrLocked()
			dstPtr, pErr2 := stateBuf.devicePtrLocked()
			if pErr1 != nil || pErr2 != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				_ = stateBuf.finalizeOnStreamInContextLocked(stream)
				if pErr1 != nil {
					return nil, pErr1
				}
				return nil, pErr2
			}
			if cErr := e.backend.api.MemcpyDtoDAsync(dstPtr, srcPtr, uintptr(histShape.ByteSize()), stream); cErr != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				_ = stateBuf.finalizeOnStreamInContextLocked(stream)
				return nil, cErr
			}
		} else {
			stateBuf, err = e.backend.newExecBufferOnStreamInContextLocked(
				deviceNum, shapes.Make(stateDType, int(B), int(numVHeads), int(headKDim), int(headVDim)), stream,
			)
			if err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				return nil, err
			}
		}
	} else if reusedStateBuf != nil {
		_ = reusedStateBuf.finalizeOnStreamInContextLocked(stream)
	}

	if outShape.IsZeroSize() {
		if stateBuf != nil {
			if p.InitStateIdx >= 0 {
				if !stateBuf.shape.IsZeroSize() && inBufs[p.InitStateIdx].shape.DType == stateDType {
					srcPtr, err := inBufs[p.InitStateIdx].devicePtrLocked()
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
					if dstPtr != srcPtr {
						if err := e.backend.api.MemcpyDtoDAsync(dstPtr, srcPtr, uintptr(stateBuf.shape.ByteSize()), stream); err != nil {
							_ = outBuf.finalizeOnStreamInContextLocked(stream)
							_ = stateBuf.finalizeOnStreamInContextLocked(stream)
							return nil, err
						}
					}
				} else if !stateBuf.shape.IsZeroSize() {
					if err := e.execConvertDTypeInContext(inBufs[p.InitStateIdx], stateBuf, stream); err != nil {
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
	if p.LogDecayIdx >= 0 {
		gb := inBufs[p.LogDecayIdx]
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
		if p.ChannelDecay {
			decayMode = 2
		} else {
			decayMode = 1
		}
	}
	if p.BetaIdx >= 0 {
		bb := inBufs[p.BetaIdx]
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
	if p.InitStateIdx >= 0 {
		sb := inBufs[p.InitStateIdx]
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

	scale := p.QueryScale
	if scale == 0 {
		scale = 1.0 / math.Sqrt(float64(headKDim))
	} else if scale < 0 {
		scale = 1.0
	}

	var isBSHD, useNorm, tiledKV, retFinal uint32
	if p.AxesLayout == compute.AttentionAxesLayoutBSHD {
		isBSHD = 1
	}
	if p.UseQKL2Norm {
		useNorm = 1
	}
	if p.TiledKVHeads {
		tiledKV = 1
	}
	if p.ReturnFinalState {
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

	// Chunkwise parallel WY-representation Gated DeltaNet prefill (C = 64) using cuBLAS
	// Tensor-Core strided-batched GEMMs for medium/long sequences (S >= 256).
	// Shorter sequences (S < 256) remain faster on the zero-scratch register-resident kernel.
	if dt != dtypes.Float64 && S >= 256 && decayMode == 1 && hasBeta == 1 &&
		headKDim <= 256 && headVDim <= 256 {
		if err := e.execFusedLinearAttentionChunkwiseInContext(
			qPtr, kPtr, vPtr, gPtr, betaPtr, initStatePtr, outPtr, finalStatePtr,
			stateBuf, inBufs, p, spec, deviceNum, stream,
		); err != nil {
			cleanup()
			return nil, err
		}
		if stateBuf != nil {
			return []*Buffer{outBuf, stateBuf}, nil
		}
		return []*Buffer{outBuf}, nil
	}

	var kname string
	var colsPerBlock uint64 = 4
	var blockY uint32 = 4
	useCoalescedDecode := false
	canCoalescedDecode := dt != dtypes.Float64 &&
		S <= 32 &&
		decayMode == 1 && hasBeta == 1 &&
		headVDim%4 == 0 &&
		(hasInitState == 0 || stateDT == 0) && // Float32 state for 128-bit float4 loads/stores
		(uint64(initStatePtr)|uint64(finalStatePtr))%16 == 0
	if dt == dtypes.Float64 {
		kname = "fused_linear_attn_general_f64"
	} else if canCoalescedDecode && (headKDim == 32 || headKDim == 64 || headKDim == 128 || headKDim == 256) {
		useCoalescedDecode = true
		colsPerBlock = 16
		blockY = 4
		switch headKDim {
		case 32:
			kname = "fused_linear_attn_decode_d32"
		case 64:
			kname = "fused_linear_attn_decode_d64"
		case 128:
			kname = "fused_linear_attn_decode_d128"
		case 256:
			kname = "fused_linear_attn_decode_d256"
		}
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
	if useCoalescedDecode {
		var commitIdxPtr, gBiasPtr, gScalePtr, writeSlotPtr driver.DevicePtr
		var commitIdxIsI64, gateFlags uint32
		if p.InitHistSlots > 0 {
			idxBuf := inBufs[p.InitStateCommitIdx]
			commitIdxPtr, err = idxBuf.devicePtrLocked()
			if err != nil {
				cleanup()
				return nil, err
			}
			if idxBuf.shape.DType == dtypes.Int64 {
				commitIdxIsI64 = 1
			}
		}
		if p.HasOutHistWrite {
			gateFlags |= 64
			wsBuf := inBufs[p.OutHistWriteIdx]
			writeSlotPtr, err = wsBuf.devicePtrLocked()
			if err != nil {
				cleanup()
				return nil, err
			}
			if wsBuf.shape.DType == dtypes.Int64 {
				gateFlags |= 128
			}
		}
		if p.BetaApplySigmoid {
			gateFlags |= 1
		}
		if p.GModeSoftplus {
			gateFlags |= 2
			biasBuf := inBufs[p.GBiasIdx]
			scaleBuf := inBufs[p.GScaleIdx]
			gBiasPtr, err = biasBuf.devicePtrLocked()
			if err != nil {
				cleanup()
				return nil, err
			}
			gScalePtr, err = scaleBuf.devicePtrLocked()
			if err != nil {
				cleanup()
				return nil, err
			}
			bDT, okB := ptx.LinearAttnDTypeCode(biasBuf.shape.DType)
			sDT, okS := ptx.LinearAttnDTypeCode(scaleBuf.shape.DType)
			if !okB || !okS {
				cleanup()
				return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLinearAttention unsupported gate bias/scale dtype", BackendName)
			}
			gateFlags |= (bDT << 2) | (sDT << 4)
		}
		ka.PushUint64(uint64(commitIdxPtr))
		ka.PushUint64(uint64(gBiasPtr))
		ka.PushUint64(uint64(gScalePtr))
		ka.PushUint64(uint64(writeSlotPtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(uint64(finalStatePtr))
		ka.PushUint32(uint32(p.CompactQSteps))
		ka.PushUint32(uint32(p.CompactGSteps))
		ka.PushUint32(uint32(p.InitHistSlots))
		ka.PushUint32(commitIdxIsI64)
		ka.PushUint32(gateFlags)
	} else {
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(uint64(finalStatePtr))
	}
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

// execFusedLinearAttentionChunkwiseInContext runs chunkwise parallel Gated DeltaNet (C = 64)
// in mega-segments of up to 16 chunks (1024 tokens) using cuBLAS Tensor-Core batched GEMMs.
func (e *Executable) execFusedLinearAttentionChunkwiseInContext(
	qPtr, kPtr, vPtr, gPtr, betaPtr, initStatePtr, outPtr, finalStatePtr driver.DevicePtr,
	stateBuf *Buffer,
	inBufs []*Buffer,
	p fusedLinearAttentionParams,
	spec ptx.LinearAttnSpec,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	const (
		chunkSize uint64 = 64
	)
	B := spec.B
	S := spec.S
	Hk := spec.NumKHeads
	Hv := spec.NumVHeads
	Dk := spec.HeadKDim
	Dv := spec.HeadVDim
	BH := B * Hv
	BHk := B * Hk
	useFusedRecurTC := e.backend.cfg.tf32 && e.backend.devCtx.Info().SupportsNativeBF16() &&
		Dk == 64 && Dv%8 == 0 && Dv > 0
	useBF16TC := useFusedRecurTC && Dv%16 == 0 && spec.QKVDType == 3 // LA_DT_BF16
	maxSegChunks := uint64(16)
	if useBF16TC {
		// BF16 V-head intermediates halve scratch VRAM (~64 MiB for 48 chunks, Hv=96 -> 1 segment for S=3072!).
		maxSegChunks = 48
	} else if useFusedRecurTC {
		// Tighter scratch layout (no 2x wqMat, no kDec, no oMat, K-head-shared qCh/kCh/kk/qk)
		// fits 24 chunks (~78 MiB for Hv=96) in 2 segments instead of 3 for S=3072.
		maxSegChunks = 24
	}
	stateElemsPerHead := Dk * Dv
	stateBytes := uintptr(BH * stateElemsPerHead * 4)

	// Working state buffer [BH, Dk, Dv] in Float32: reuse stateBuf directly when ReturnFinalState is true.
	var workStateBuf *Buffer
	var workStatePtr driver.DevicePtr
	if stateBuf != nil {
		workStatePtr = finalStatePtr
	} else {
		var err error
		workStateBuf, err = e.backend.newExecBufferOnStreamInContextLocked(
			deviceNum, shapes.Make(dtypes.Float32, int(B), int(Hv), int(Dk), int(Dv)), stream,
		)
		if err != nil {
			return err
		}
		defer func() { _ = workStateBuf.finalizeOnStreamInContextLocked(stream) }()
		workStatePtr, err = workStateBuf.devicePtrLocked()
		if err != nil {
			return err
		}
	}

	// Initialize working state from InitialState (when HasInitState == 0, chunk 0 overwrites S with beta=0).
	if spec.HasInitState != 0 {
		initBuf := inBufs[p.InitStateIdx]
		if initBuf.shape.DType == dtypes.Float32 {
			if workStatePtr != initStatePtr {
				if err := e.backend.api.MemcpyDtoDAsync(workStatePtr, initStatePtr, stateBytes, stream); err != nil {
					return err
				}
			}
		} else {
			dstBuf := stateBuf
			if dstBuf == nil {
				dstBuf = workStateBuf
			}
			if err := e.execConvertDTypeInContext(initBuf, dstBuf, stream); err != nil {
				return err
			}
		}
	}

	totalChunksAll := (S + chunkSize - 1) / chunkSize
	allocChunks := min(totalChunksAll, maxSegChunks)
	nMatK := BHk * allocChunks
	nMatV := BH * allocChunks

	// Pack all chunkwise scratch buffers into a single 256B-aligned allocation.
	// K-head-shared buffers (qChK, kChK, kkK, qkK) are sized for B*Hk*allocChunks (12x smaller on Dory2.0!).
	elemBytesV := uint64(4)
	if useBF16TC {
		elemBytesV = 2
	}
	szKShared := alignUp256(uintptr(nMatK * chunkSize * Dk * 4))
	szCCShared := alignUp256(uintptr(nMatK * chunkSize * chunkSize * 4))
	szKV := alignUp256(uintptr(nMatV * chunkSize * Dk * elemBytesV))
	szVV := alignUp256(uintptr(nMatV * chunkSize * Dv * elemBytesV))
	szCCV := alignUp256(uintptr(nMatV * chunkSize * chunkSize * elemBytesV))
	szG := alignUp256(uintptr(nMatV * chunkSize * 4))

	var totalScratch uintptr
	if useFusedRecurTC {
		// qChK, kChK, kkK, qkK, wRaw, wNeg, vBeta, uMat, tMat, qkAttn, gCum, betaCh (no oMat!)
		totalScratch = 2*szKShared + 2*szCCShared + 2*szKV + 2*szVV + 2*szCCV + 2*szG
	} else {
		// qChK, kChK, kkK, qkK, wRaw, kDec, vBeta, wqMat(2C), uoMat(2C), tMat, qkAttn, gCum, betaCh
		totalScratch = 2*szKShared + 2*szCCShared + 2*szKV + szVV + 2*szKV + 2*szVV + 2*szCCV + 2*szG
	}

	scratchBuf, err := e.backend.newExecBufferOnStreamInContextLocked(
		deviceNum, shapes.Make(dtypes.Uint8, int(totalScratch)), stream,
	)
	if err != nil {
		return err
	}
	defer func() { _ = scratchBuf.finalizeOnStreamInContextLocked(stream) }()
	base, err := scratchBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	off := uintptr(0)
	allocPtr := func(sz uintptr) driver.DevicePtr {
		ptr := base + driver.DevicePtr(off)
		off += sz
		return ptr
	}
	qChKPtr := allocPtr(szKShared)
	kChKPtr := allocPtr(szKShared)
	kkKPtr := allocPtr(szCCShared)
	qkKPtr := allocPtr(szCCShared)
	wRawPtr := allocPtr(szKV)
	vBetaPtr := allocPtr(szVV)
	tMatPtr := allocPtr(szCCV)
	qkAttnPtr := allocPtr(szCCV)
	gCumPtr := allocPtr(szG)
	betaChPtr := allocPtr(szG)

	var wNegPtr, uMatPtr driver.DevicePtr
	var kDecPtr, wqMatPtr, uoMatPtr driver.DevicePtr
	if useFusedRecurTC {
		wNegPtr = allocPtr(szKV)
		uMatPtr = allocPtr(szVV)
	} else {
		kDecPtr = allocPtr(szKV)
		wqMatPtr = allocPtr(2 * szKV)
		uoMatPtr = allocPtr(2 * szVV)
	}

	fnPrepK, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleLinearAttn, "linear_attn_chunk_prep_k")
	if err != nil {
		return err
	}
	prepVName := "linear_attn_chunk_prep_v"
	solveName := "linear_attn_chunk_solve_t_mask_shared"
	if useBF16TC {
		prepVName = "linear_attn_chunk_prep_v_bf16"
		solveName = "linear_attn_chunk_solve_t_mask_shared_bf16"
	}
	fnPrepV, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleLinearAttn, prepVName)
	if err != nil {
		return err
	}
	fnSolveShared, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleLinearAttn, solveName)
	if err != nil {
		return err
	}
	var fnRecurTC, fnScaleState, fnStoreOut driver.Function
	var recurGridY uint32 = 1
	if useBF16TC {
		recurGridY = uint32(Dv / 16)
		fnRecurTC, err = e.backend.ptxReg.GetFunctionInContext(ptx.ModuleLinearAttnTC, "linear_attn_chunk_recur_out_tc_bf16_d64_vt16")
		if err != nil {
			return err
		}
	} else if useFusedRecurTC {
		kname := "linear_attn_chunk_recur_out_tc_d64_vt8"
		recurGridY = uint32(Dv / 8)
		if Dv%16 == 0 && BH*(Dv/16) >= 512 {
			kname = "linear_attn_chunk_recur_out_tc_d64_vt16"
			recurGridY = uint32(Dv / 16)
		}
		fnRecurTC, err = e.backend.ptxReg.GetFunctionInContext(ptx.ModuleLinearAttnTC, kname)
		if err != nil {
			return err
		}
	} else {
		fnScaleState, err = e.backend.ptxReg.GetFunctionInContext(ptx.ModuleLinearAttn, "linear_attn_scale_state_f32")
		if err != nil {
			return err
		}
		fnStoreOut, err = e.backend.ptxReg.GetFunctionInContext(ptx.ModuleLinearAttn, "linear_attn_chunk_store_out")
		if err != nil {
			return err
		}
	}

	computeType := cublas.Compute32F
	if e.backend.cfg.tf32 && e.backend.devCtx.Info().SupportsNativeBF16() {
		computeType = cublas.Compute32FFastTF32
	}
	var alphaOne float32 = 1.0
	var alphaNegOne float32 = -1.0
	var betaZero float32 = 0.0
	var betaOne float32 = 1.0
	alphaOnePtr := unsafe.Pointer(&alphaOne)
	alphaNegOnePtr := unsafe.Pointer(&alphaNegOne)
	betaZeroPtr := unsafe.Pointer(&betaZero)
	betaOnePtr := unsafe.Pointer(&betaOne)

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)

	stateGridX := uint32(min(uint64(64), max(uint64(1), ((stateElemsPerHead/4)+255)/256)))

	// Hold cuBLAS handle once across all segments/chunks to avoid repeated mutex + cublasSetStream_v2 calls.
	err = e.backend.withCuBLASInContext(stream, func(api *cublas.API, h cublas.Handle) error {
		for segChunkStart := uint64(0); segChunkStart < totalChunksAll; segChunkStart += maxSegChunks {
			segChunks := min(maxSegChunks, totalChunksAll-segChunkStart)
			segStart := segChunkStart * chunkSize
			batchK := int32(BHk * segChunks)
			batchV := int32(BH * segChunks)

			// 1a. Pack & L2-normalize Q/K ONCE per K-head (Hk instead of Hv).
			ka.Reset()
			ka.PushUint64(uint64(qPtr))
			ka.PushUint64(uint64(kPtr))
			ka.PushUint64(uint64(qChKPtr))
			ka.PushUint64(uint64(kChKPtr))
			ka.PushUint64(segStart)
			ka.PushUint64(segChunks)
			arena.PushValue(ka, spec)
			if err := e.backend.api.LaunchKernel(fnPrepK, uint32(segChunks), uint32(Hk), uint32(B), 32, 4, 1, 0, stream, ka.ParamsPtr()); err != nil {
				return err
			}

			// 1b. Per-V-head g_cum, beta_ch, w_raw, v_beta (and Q_g/K_decay/zero-O when !useFusedRecurTC).
			ka.Reset()
			ka.PushUint64(uint64(vPtr))
			ka.PushUint64(uint64(gPtr))
			ka.PushUint64(uint64(betaPtr))
			if !useBF16TC {
				ka.PushUint64(uint64(qChKPtr))
			}
			ka.PushUint64(uint64(kChKPtr))
			ka.PushUint64(uint64(wRawPtr))
			ka.PushUint64(uint64(vBetaPtr))
			ka.PushUint64(uint64(gCumPtr))
			ka.PushUint64(uint64(betaChPtr))
			if !useBF16TC {
				ka.PushUint64(uint64(wqMatPtr))
				ka.PushUint64(uint64(kDecPtr))
				ka.PushUint64(uint64(uoMatPtr))
			}
			ka.PushUint64(segStart)
			ka.PushUint64(segChunks)
			arena.PushValue(ka, spec)
			if err := e.backend.api.LaunchKernel(fnPrepV, uint32(segChunks), uint32(Hv), uint32(B), 32, 4, 1, 0, stream, ka.ParamsPtr()); err != nil {
				return err
			}

			// 2 & 3. K-head-shared Batched GEMMs: KK = K @ K^T and QK = Q @ K^T (B*Hk*segChunks!).
			if err := api.GemmStridedBatchedEx(
				h, cublas.OpT, cublas.OpN,
				int32(chunkSize), int32(chunkSize), int32(Dk),
				alphaOnePtr,
				kChKPtr, cublas.DataR32F, int32(Dk), int64(chunkSize*Dk),
				kChKPtr, cublas.DataR32F, int32(Dk), int64(chunkSize*Dk),
				betaZeroPtr,
				kkKPtr, cublas.DataR32F, int32(chunkSize), int64(chunkSize*chunkSize),
				batchK, computeType, cublas.GemmDefault,
			); err != nil {
				return err
			}
			if err := api.GemmStridedBatchedEx(
				h, cublas.OpT, cublas.OpN,
				int32(chunkSize), int32(chunkSize), int32(Dk),
				alphaOnePtr,
				kChKPtr, cublas.DataR32F, int32(Dk), int64(chunkSize*Dk),
				qChKPtr, cublas.DataR32F, int32(Dk), int64(chunkSize*Dk),
				betaZeroPtr,
				qkKPtr, cublas.DataR32F, int32(chunkSize), int64(chunkSize*chunkSize),
				batchK, computeType, cublas.GemmDefault,
			); err != nil {
				return err
			}

			// 4. Parallel 4x(16x16) block unit lower-triangular inversion + causal G-mask
			//    reading L2-cached kkK and qkK.
			ka.Reset()
			ka.PushUint64(uint64(kkKPtr))
			ka.PushUint64(uint64(qkKPtr))
			ka.PushUint64(uint64(tMatPtr))
			ka.PushUint64(uint64(qkAttnPtr))
			ka.PushUint64(uint64(gCumPtr))
			ka.PushUint64(uint64(betaChPtr))
			ka.PushUint64(segChunks)
			ka.PushUint64(Hk)
			ka.PushUint64(Hv)
			ka.PushUint32(spec.TiledKVHeads)
			if err := e.backend.api.LaunchKernel(fnSolveShared, uint32(segChunks), uint32(Hv), uint32(B), 256, 1, 1, 0, stream, ka.ParamsPtr()); err != nil {
				return err
			}

			if useFusedRecurTC {
				// 6. Batched GEMMs into tight contiguous buffers: W_neg = -T @ W_raw, U = T @ V_beta.
				wuDataType := cublas.DataR32F
				wuCompute := computeType
				if useBF16TC {
					wuDataType = cublas.DataR16BF
					wuCompute = cublas.Compute32F
				}
				if err := api.GemmStridedBatchedEx(
					h, cublas.OpN, cublas.OpN,
					int32(Dk), int32(chunkSize), int32(chunkSize),
					alphaNegOnePtr,
					wRawPtr, wuDataType, int32(Dk), int64(chunkSize*Dk),
					tMatPtr, wuDataType, int32(chunkSize), int64(chunkSize*chunkSize),
					betaZeroPtr,
					wNegPtr, wuDataType, int32(Dk), int64(chunkSize*Dk),
					batchV, wuCompute, cublas.GemmDefault,
				); err != nil {
					return err
				}
				if err := api.GemmStridedBatchedEx(
					h, cublas.OpN, cublas.OpN,
					int32(Dv), int32(chunkSize), int32(chunkSize),
					alphaOnePtr,
					vBetaPtr, wuDataType, int32(Dv), int64(chunkSize*Dv),
					tMatPtr, wuDataType, int32(chunkSize), int64(chunkSize*chunkSize),
					betaZeroPtr,
					uMatPtr, wuDataType, int32(Dv), int64(chunkSize*Dv),
					batchV, wuCompute, cublas.GemmDefault,
				); err != nil {
					return err
				}

				// 7+8+9. Single-launch Tensor-Core fused inter-chunk recurrence
				//        + intra-chunk O += Attn @ D + native out_ptr store across all segChunks!
				segHasInit := uint32(1)
				if segChunkStart == 0 && spec.HasInitState == 0 {
					segHasInit = 0
				}
				ka.Reset()
				ka.PushUint64(uint64(wNegPtr))
				ka.PushUint64(uint64(uMatPtr))
				ka.PushUint64(uint64(qkAttnPtr))
				ka.PushUint64(uint64(qChKPtr))
				ka.PushUint64(uint64(kChKPtr))
				ka.PushUint64(uint64(gCumPtr))
				ka.PushUint64(uint64(workStatePtr))
				ka.PushUint64(uint64(outPtr))
				ka.PushUint64(segStart)
				ka.PushUint64(segChunks)
				ka.PushUint32(segHasInit)
				arena.PushValue(ka, spec)
				if err := e.backend.api.LaunchKernel(fnRecurTC, uint32(BH), recurGridY, 1, 128, 1, 1, 0, stream, ka.ParamsPtr()); err != nil {
					return err
				}
			} else {
				// 6. Batched GEMMs: W_neg = -T @ W_raw -> wqMat[0..63], U = T @ V_beta -> uoMat[0..63].
				if err := api.GemmStridedBatchedEx(
					h, cublas.OpN, cublas.OpN,
					int32(Dk), int32(chunkSize), int32(chunkSize),
					alphaNegOnePtr,
					wRawPtr, cublas.DataR32F, int32(Dk), int64(chunkSize*Dk),
					tMatPtr, cublas.DataR32F, int32(chunkSize), int64(chunkSize*chunkSize),
					betaZeroPtr,
					wqMatPtr, cublas.DataR32F, int32(Dk), int64(2*chunkSize*Dk),
					batchV, computeType, cublas.GemmDefault,
				); err != nil {
					return err
				}
				if err := api.GemmStridedBatchedEx(
					h, cublas.OpN, cublas.OpN,
					int32(Dv), int32(chunkSize), int32(chunkSize),
					alphaOnePtr,
					vBetaPtr, cublas.DataR32F, int32(Dv), int64(chunkSize*Dv),
					tMatPtr, cublas.DataR32F, int32(chunkSize), int64(chunkSize*chunkSize),
					betaZeroPtr,
					uoMatPtr, cublas.DataR32F, int32(Dv), int64(2*chunkSize*Dv),
					batchV, computeType, cublas.GemmDefault,
				); err != nil {
					return err
				}

				// 7. Inter-chunk state recurrence (cuBLAS batched GEMM fallback for Dk != 64 or !tf32).
				strideHeadK := int64(segChunks * chunkSize * Dk)
				strideHeadWQ := int64(segChunks * 2 * chunkSize * Dk)
				strideHeadUO := int64(segChunks * 2 * chunkSize * Dv)
				strideState := int64(stateElemsPerHead)
				for c := uint64(0); c < segChunks; c++ {
					wqCPtr := wqMatPtr + driver.DevicePtr(c*2*chunkSize*Dk*4)
					uoCPtr := uoMatPtr + driver.DevicePtr(c*2*chunkSize*Dv*4)
					kDecCPtr := kDecPtr + driver.DevicePtr(c*chunkSize*Dk*4)

					isZeroInit := (segChunkStart == 0 && c == 0 && spec.HasInitState == 0)
					if !isZeroInit {
						if err := api.GemmStridedBatchedEx(
							h, cublas.OpN, cublas.OpN,
							int32(Dv), int32(2*chunkSize), int32(Dk),
							alphaOnePtr,
							workStatePtr, cublas.DataR32F, int32(Dv), strideState,
							wqCPtr, cublas.DataR32F, int32(Dk), strideHeadWQ,
							betaOnePtr,
							uoCPtr, cublas.DataR32F, int32(Dv), strideHeadUO,
							int32(BH), computeType, cublas.GemmDefault,
						); err != nil {
							return err
						}
						ka.Reset()
						ka.PushUint64(uint64(workStatePtr))
						ka.PushUint64(uint64(gCumPtr))
						ka.PushUint64(BH)
						ka.PushUint64(segChunks)
						ka.PushUint64(c)
						ka.PushUint64(stateElemsPerHead)
						if err := e.backend.api.LaunchKernel(fnScaleState, stateGridX, uint32(BH), 1, 256, 1, 1, 0, stream, ka.ParamsPtr()); err != nil {
							return err
						}
					}
					stateBetaPtr := betaOnePtr
					if isZeroInit {
						stateBetaPtr = betaZeroPtr
					}
					if err := api.GemmStridedBatchedEx(
						h, cublas.OpN, cublas.OpT,
						int32(Dv), int32(Dk), int32(chunkSize),
						alphaOnePtr,
						uoCPtr, cublas.DataR32F, int32(Dv), strideHeadUO,
						kDecCPtr, cublas.DataR32F, int32(Dk), strideHeadK,
						stateBetaPtr,
						workStatePtr, cublas.DataR32F, int32(Dv), strideState,
						int32(BH), computeType, cublas.GemmDefault,
					); err != nil {
						return err
					}
				}

				// 8. Intra-chunk output contribution: O += Attn @ D (D at uoMat[0..63], O at uoMat[64..127]).
				oBasePtr := uoMatPtr + driver.DevicePtr(chunkSize*Dv*4)
				if err := api.GemmStridedBatchedEx(
					h, cublas.OpN, cublas.OpN,
					int32(Dv), int32(chunkSize), int32(chunkSize),
					alphaOnePtr,
					uoMatPtr, cublas.DataR32F, int32(Dv), int64(2*chunkSize*Dv),
					qkAttnPtr, cublas.DataR32F, int32(chunkSize), int64(chunkSize*chunkSize),
					betaOnePtr,
					oBasePtr, cublas.DataR32F, int32(Dv), int64(2*chunkSize*Dv),
					batchV, computeType, cublas.GemmDefault,
				); err != nil {
					return err
				}

				// 9. Store O (uoMat[64..127]) -> native out_ptr (BSHD/BHSD, native dtype, t < S).
				ka.Reset()
				ka.PushUint64(uint64(uoMatPtr))
				ka.PushUint64(uint64(outPtr))
				ka.PushUint64(segStart)
				ka.PushUint64(segChunks)
				ka.PushUint64(2 * chunkSize)
				ka.PushUint64(chunkSize)
				arena.PushValue(ka, spec)
				if err := e.backend.api.LaunchKernel(fnStoreOut, uint32(segChunks), uint32(Hv), uint32(B), 32, 4, 1, 0, stream, ka.ParamsPtr()); err != nil {
					return err
				}
			}
		}
		return nil
	})
	if err != nil {
		return err
	}

	runtime.KeepAlive(alphaOne)
	runtime.KeepAlive(alphaNegOne)
	runtime.KeepAlive(betaZero)
	runtime.KeepAlive(betaOne)
	return nil
}

// execFusedLinearAttnHistInContext runs a fused speculative-verification linear-attention
// snapshot chain (H tokens x m sub-steps) in a single register-resident kernel launch,
// loading the starting state once from historyState[commitIdx] (or direct initState) and
// writing all H post-token state snapshots directly to newStateBuf (safe when init == new).
func (e *Executable) execFusedLinearAttnHistInContext(
	lahSpec fusedLinearAttnHistSpec,
	inBufs []*Buffer,
	outBuf, newStateBuf *Buffer,
	stream driver.Stream,
) error {
	qBuf, kBuf, vBuf, gBuf, bBuf, initBuf := inBufs[0], inBufs[1], inBufs[2], inBufs[3], inBufs[4], inBufs[5]
	qkvDT, ok := ptx.LinearAttnDTypeCode(qBuf.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLinearAttnHist unsupported QKV dtype %s", BackendName, qBuf.shape.DType)
	}
	gDT, ok := ptx.LinearAttnDTypeCode(gBuf.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLinearAttnHist unsupported LogDecay dtype %s", BackendName, gBuf.shape.DType)
	}
	betaDT, ok := ptx.LinearAttnDTypeCode(bBuf.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLinearAttnHist unsupported Beta dtype %s", BackendName, bBuf.shape.DType)
	}

	B := uint64(kBuf.shape.Dimensions[0])
	S := uint64(kBuf.shape.Dimensions[1])
	numKHeads := uint64(kBuf.shape.Dimensions[2])
	headKDim := uint64(kBuf.shape.Dimensions[3])
	numVHeads := uint64(vBuf.shape.Dimensions[2])
	headVDim := uint64(vBuf.shape.Dimensions[3])

	qPtr, err := qBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	kPtr, err := kBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	vPtr, err := vBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	gPtr, err := gBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	betaPtr, err := bBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	initStatePtr, err := initBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := outBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	finalStatePtr, err := newStateBuf.devicePtrLocked()
	if err != nil {
		return err
	}

	var commitIdxPtr, gBiasPtr, gScalePtr driver.DevicePtr
	var hasCommitIdx, commitIdxIsI64 uint32
	if lahSpec.HasCommitIdx {
		hasCommitIdx = 1
		idxBuf := inBufs[lahSpec.CommitIdxInputIdx]
		commitIdxPtr, err = idxBuf.devicePtrLocked()
		if err != nil {
			return err
		}
		if idxBuf.shape.DType == dtypes.Int64 {
			commitIdxIsI64 = 1
		}
	}
	var gBiasDT, gScaleDT uint32
	if lahSpec.GModeSoftplus {
		biasBuf := inBufs[lahSpec.GBiasInputIdx]
		scaleBuf := inBufs[lahSpec.GScaleInputIdx]
		gBiasPtr, err = biasBuf.devicePtrLocked()
		if err != nil {
			return err
		}
		gScalePtr, err = scaleBuf.devicePtrLocked()
		if err != nil {
			return err
		}
		var okB, okS bool
		gBiasDT, okB = ptx.LinearAttnDTypeCode(biasBuf.shape.DType)
		gScaleDT, okS = ptx.LinearAttnDTypeCode(scaleBuf.shape.DType)
		if !okB || !okS {
			return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLinearAttnHist unsupported gate bias/scale dtype", BackendName)
		}
	}

	scale := lahSpec.QueryScale
	if scale == 0 {
		scale = 1.0 / math.Sqrt(float64(headKDim))
	} else if scale < 0 {
		scale = 1.0
	}

	var useNorm, tiledKV uint32
	if lahSpec.UseQKL2Norm {
		useNorm = 1
	}
	if lahSpec.TiledKVHeads {
		tiledKV = 1
	}
	var flags uint32
	if hasCommitIdx != 0 {
		flags |= 1
		if initBuf.shape.Rank() == 5 && initBuf.shape.Dimensions[0] > 0 {
			flags |= (uint32(initBuf.shape.Dimensions[0]) & 0xFFFF) << 16
		}
	}
	if commitIdxIsI64 != 0 {
		flags |= 2
	}
	if lahSpec.KeepLastSubStep {
		flags |= 4
	}
	if lahSpec.CompactQ {
		flags |= 8
	}
	if lahSpec.CompactG {
		flags |= 16
	}
	if lahSpec.BetaApplySigmoid {
		flags |= 32
	}
	if lahSpec.GModeSoftplus {
		flags |= 64 | (gBiasDT << 8) | (gScaleDT << 10)
	}

	spec := ptx.LinearAttnSpec{
		B:                B,
		S:                S,
		NumKHeads:        numKHeads,
		NumVHeads:        numVHeads,
		HeadKDim:         headKDim,
		HeadVDim:         headVDim,
		QueryScaleF32:    float32(scale),
		IsBSHD:           1,
		QKVDType:         qkvDT,
		GDType:           gDT,
		BetaDType:        betaDT,
		StateDType:       0, // Float32
		DecayMode:        1,
		HasBeta:          1,
		HasInitState:     1,
		UseQKL2Norm:      useNorm,
		TiledKVHeads:     tiledKV,
		ReturnFinalState: 1,
		QueryScaleF64:    scale,
	}

	var kname string
	switch headKDim {
	case 32:
		kname = "fused_linear_attn_decode_snapshots_d32"
	case 64:
		kname = "fused_linear_attn_decode_snapshots_d64"
	case 128:
		kname = "fused_linear_attn_decode_snapshots_d128"
	case 256:
		kname = "fused_linear_attn_decode_snapshots_d256"
	default:
		return errors.Errorf("backend %q: FusedLinearAttnHist unsupported headKDim %d", BackendName, headKDim)
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleLinearAttn, kname)
	if err != nil {
		return err
	}

	gridX := uint32(numVHeads)
	gridY := uint32(B)
	gridZ := uint32((headVDim + 15) / 16)

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(qPtr))
	ka.PushUint64(uint64(kPtr))
	ka.PushUint64(uint64(vPtr))
	ka.PushUint64(uint64(gPtr))
	ka.PushUint64(uint64(betaPtr))
	ka.PushUint64(uint64(initStatePtr))
	ka.PushUint64(uint64(commitIdxPtr))
	ka.PushUint64(uint64(gBiasPtr))
	ka.PushUint64(uint64(gScalePtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(uint64(finalStatePtr))
	ka.PushUint32(uint32(lahSpec.NumTokens))
	ka.PushUint32(uint32(lahSpec.StepsPerToken))
	ka.PushUint32(flags)
	arena.PushValue(ka, spec)

	err = e.backend.api.LaunchKernel(fn, gridX, gridY, gridZ, 32, 4, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}
