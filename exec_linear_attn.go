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
	if p.returnFinalState {
		if reusedStateBuf != nil {
			stateBuf = reusedStateBuf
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
					if dstPtr != srcPtr {
						if err := e.backend.api.MemcpyDtoDAsync(dstPtr, srcPtr, uintptr(stateBuf.shape.ByteSize()), stream); err != nil {
							_ = outBuf.finalizeOnStreamInContextLocked(stream)
							_ = stateBuf.finalizeOnStreamInContextLocked(stream)
							return nil, err
						}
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
	canCoalescedDecode := dt != dtypes.Float64 &&
		S <= 4 &&
		decayMode == 1 && hasBeta == 1 &&
		headVDim%4 == 0 &&
		(hasInitState == 0 || stateDT == 0) && // Float32 state for 128-bit float4 loads/stores
		(uint64(initStatePtr)|uint64(finalStatePtr))%16 == 0
	if dt == dtypes.Float64 {
		kname = "fused_linear_attn_general_f64"
	} else if canCoalescedDecode && (headKDim == 32 || headKDim == 64 || headKDim == 128 || headKDim == 256) {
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
		chunkSize    uint64 = 64
		maxSegChunks uint64 = 16 // 1024 tokens/segment caps scratch workspace <= ~112 MiB
	)
	B := spec.B
	S := spec.S
	Hv := spec.NumVHeads
	Dk := spec.HeadKDim
	Dv := spec.HeadVDim
	BH := B * Hv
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
		initBuf := inBufs[p.initStateIdx]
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
	nMat := BH * allocChunks

	// Pack all chunkwise scratch buffers into a single 256B-aligned allocation:
	//   qCh     [nMat, 64, Dk]   (unscaled Q; Q_g written to wqMat[64..127])
	//   kCh     [nMat, 64, Dk]   (becomes K_decay in-place after KK & QK)
	//   wRaw    [nMat, 64, Dk]
	//   vBeta   [nMat, 64, Dv]
	//   wqMat   [nMat, 128, Dk]  (rows 0..63 = -W = -T@wRaw, rows 64..127 = Q_g -> fused [2C,Dk]@S GEMM!)
	//   uoMat   [nMat, 128, Dv]  (rows 0..63 = U -> D, rows 64..127 = 0 -> O)
	//   kkT     [nMat, 64, 64]   (becomes T = L^-1 in-place!)
	//   qkAttn  [nMat, 64, 64]   (becomes causal G*QK in-place!)
	//   gCum    [nMat, 64]
	//   betaCh  [nMat, 64]
	szK := alignUp256(uintptr(nMat * chunkSize * Dk * 4))
	szV := alignUp256(uintptr(nMat * chunkSize * Dv * 4))
	szWQ := alignUp256(uintptr(nMat * 2 * chunkSize * Dk * 4))
	szUO := alignUp256(uintptr(nMat * 2 * chunkSize * Dv * 4))
	szCC := alignUp256(uintptr(nMat * chunkSize * chunkSize * 4))
	szG := alignUp256(uintptr(nMat * chunkSize * 4))
	totalScratch := 3*szK + szV + szWQ + szUO + 2*szCC + 2*szG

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
	qChPtr := allocPtr(szK)
	kChPtr := allocPtr(szK)
	wRawPtr := allocPtr(szK)
	vBetaPtr := allocPtr(szV)
	wqMatPtr := allocPtr(szWQ)
	uoMatPtr := allocPtr(szUO)
	kkTPtr := allocPtr(szCC)
	qkAttnPtr := allocPtr(szCC)
	gCumPtr := allocPtr(szG)
	betaChPtr := allocPtr(szG)

	fnPrep, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleLinearAttn, "linear_attn_chunk_prep")
	if err != nil {
		return err
	}
	fnSolve, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleLinearAttn, "linear_attn_chunk_solve_t_mask")
	if err != nil {
		return err
	}
	fnScaleQK, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleLinearAttn, "linear_attn_chunk_scale_qk_zero_o")
	if err != nil {
		return err
	}
	fnScaleState, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleLinearAttn, "linear_attn_scale_state_f32")
	if err != nil {
		return err
	}
	fnStoreOut, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleLinearAttn, "linear_attn_chunk_store_out")
	if err != nil {
		return err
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
			batchAll := int32(BH * segChunks)

			// 1. Pack & L2-normalize Q/K (register-cached), compute inclusive g_cum, w_raw, v_beta.
			ka.Reset()
			ka.PushUint64(uint64(qPtr))
			ka.PushUint64(uint64(kPtr))
			ka.PushUint64(uint64(vPtr))
			ka.PushUint64(uint64(gPtr))
			ka.PushUint64(uint64(betaPtr))
			ka.PushUint64(uint64(qChPtr))
			ka.PushUint64(uint64(kChPtr))
			ka.PushUint64(uint64(wRawPtr))
			ka.PushUint64(uint64(vBetaPtr))
			ka.PushUint64(uint64(gCumPtr))
			ka.PushUint64(uint64(betaChPtr))
			ka.PushUint64(segStart)
			ka.PushUint64(segChunks)
			arena.PushValue(ka, spec)
			if err := e.backend.api.LaunchKernel(fnPrep, uint32(segChunks), uint32(Hv), uint32(B), 32, 4, 1, 0, stream, ka.ParamsPtr()); err != nil {
				return err
			}

			// 2 & 3. Batched GEMMs: KK = K @ K^T and QK = Q @ K^T ([64, Dk] @ [Dk, 64] -> [64, 64]).
			if err := api.GemmStridedBatchedEx(
				h, cublas.OpT, cublas.OpN,
				int32(chunkSize), int32(chunkSize), int32(Dk),
				alphaOnePtr,
				kChPtr, cublas.DataR32F, int32(Dk), int64(chunkSize*Dk),
				kChPtr, cublas.DataR32F, int32(Dk), int64(chunkSize*Dk),
				betaZeroPtr,
				kkTPtr, cublas.DataR32F, int32(chunkSize), int64(chunkSize*chunkSize),
				batchAll, computeType, cublas.GemmDefault,
			); err != nil {
				return err
			}
			if err := api.GemmStridedBatchedEx(
				h, cublas.OpT, cublas.OpN,
				int32(chunkSize), int32(chunkSize), int32(Dk),
				alphaOnePtr,
				kChPtr, cublas.DataR32F, int32(Dk), int64(chunkSize*Dk),
				qChPtr, cublas.DataR32F, int32(Dk), int64(chunkSize*Dk),
				betaZeroPtr,
				qkAttnPtr, cublas.DataR32F, int32(chunkSize), int64(chunkSize*chunkSize),
				batchAll, computeType, cublas.GemmDefault,
			); err != nil {
				return err
			}

			// 4. Solve unit lower-triangular T = (I + strictLower(beta * G * KK))^-1 (single 16.6 KiB SMEM matrix)
			//    and apply causal G = exp(g_i - g_j) mask to QK in-place.
			ka.Reset()
			ka.PushUint64(uint64(kkTPtr))
			ka.PushUint64(uint64(qkAttnPtr))
			ka.PushUint64(uint64(gCumPtr))
			ka.PushUint64(uint64(betaChPtr))
			ka.PushUint64(BH * segChunks)
			if err := e.backend.api.LaunchKernel(fnSolve, uint32(BH*segChunks), 1, 1, 64, 1, 1, 0, stream, ka.ParamsPtr()); err != nil {
				return err
			}

			// 5. Write Q_g -> wqMat[64..127], scale kCh -> K_decay in-place, and zero uoMat[64..127] (O).
			ka.Reset()
			ka.PushUint64(uint64(qChPtr))
			ka.PushUint64(uint64(kChPtr))
			ka.PushUint64(uint64(wqMatPtr))
			ka.PushUint64(uint64(uoMatPtr))
			ka.PushUint64(uint64(gCumPtr))
			ka.PushUint64(BH * segChunks)
			ka.PushUint64(Dk)
			ka.PushUint64(Dv)
			if err := e.backend.api.LaunchKernel(fnScaleQK, uint32(BH*segChunks), 1, 1, 32, 4, 1, 0, stream, ka.ParamsPtr()); err != nil {
				return err
			}

			// 6. Batched GEMMs: W_neg = -T @ W_raw -> wqMat[0..63], U = T @ V_beta -> uoMat[0..63].
			if err := api.GemmStridedBatchedEx(
				h, cublas.OpN, cublas.OpN,
				int32(Dk), int32(chunkSize), int32(chunkSize),
				alphaNegOnePtr,
				wRawPtr, cublas.DataR32F, int32(Dk), int64(chunkSize*Dk),
				kkTPtr, cublas.DataR32F, int32(chunkSize), int64(chunkSize*chunkSize),
				betaZeroPtr,
				wqMatPtr, cublas.DataR32F, int32(Dk), int64(2*chunkSize*Dk),
				batchAll, computeType, cublas.GemmDefault,
			); err != nil {
				return err
			}
			if err := api.GemmStridedBatchedEx(
				h, cublas.OpN, cublas.OpN,
				int32(Dv), int32(chunkSize), int32(chunkSize),
				alphaOnePtr,
				vBetaPtr, cublas.DataR32F, int32(Dv), int64(chunkSize*Dv),
				kkTPtr, cublas.DataR32F, int32(chunkSize), int64(chunkSize*chunkSize),
				betaZeroPtr,
				uoMatPtr, cublas.DataR32F, int32(Dv), int64(2*chunkSize*Dv),
				batchAll, computeType, cublas.GemmDefault,
			); err != nil {
				return err
			}

			// 7. Inter-chunk state recurrence: fused [D_c; O_c] += [-W_c; Q_g_c] @ S (reads S ONCE per chunk!)
			//    followed by S = exp(g_last) * S + K_decay_c^T @ D_c.
			strideHeadK := int64(segChunks * chunkSize * Dk)
			strideHeadWQ := int64(segChunks * 2 * chunkSize * Dk)
			strideHeadUO := int64(segChunks * 2 * chunkSize * Dv)
			strideState := int64(stateElemsPerHead)
			for c := uint64(0); c < segChunks; c++ {
				wqCPtr := wqMatPtr + driver.DevicePtr(c*2*chunkSize*Dk*4)
				uoCPtr := uoMatPtr + driver.DevicePtr(c*2*chunkSize*Dv*4)
				kDecCPtr := kChPtr + driver.DevicePtr(c*chunkSize*Dk*4)

				isZeroInit := (segChunkStart == 0 && c == 0 && spec.HasInitState == 0)
				if !isZeroInit {
					// 7a. Single fused [128, Dv] += [128, Dk] @ S [Dk, Dv]:
					//     rows 0..63: D_c = U_c - W_c @ S; rows 64..127: O_c = 0 + Q_g_c @ S.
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
					// 7b. Scale S *= exp(g_cum[bh, c, 63]).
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
				// 7c. S = (0 or exp(g_last)*S) + K_decay_c^T @ D_c (D_c sits at uoCPtr[0..63]).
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
				batchAll, computeType, cublas.GemmDefault,
			); err != nil {
				return err
			}

			// 9. Store O (uoMat[64..127]) -> native out_ptr (BSHD/BHSD, native dtype, t < S).
			ka.Reset()
			ka.PushUint64(uint64(uoMatPtr))
			ka.PushUint64(uint64(outPtr))
			ka.PushUint64(segStart)
			ka.PushUint64(segChunks)
			arena.PushValue(ka, spec)
			if err := e.backend.api.LaunchKernel(fnStoreOut, uint32(segChunks), uint32(Hv), uint32(B), 32, 4, 1, 0, stream, ka.ParamsPtr()); err != nil {
				return err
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
