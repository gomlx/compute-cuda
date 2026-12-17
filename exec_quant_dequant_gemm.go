// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math/bits"
	"runtime"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func quantBlockColShift(rowBlk, colBlk, cols uint64) uint32 {
	if rowBlk != 1 {
		return 0xFF
	}
	if colBlk >= cols {
		return 32
	}
	if colBlk > 0 && (colBlk&(colBlk-1)) == 0 && colBlk < (1<<31) {
		return uint32(bits.TrailingZeros64(colBlk))
	}
	return 0xFF
}

// execLinearNF4DequantGemmInContext accelerates large-M (M >= 8) QuantLinear (both float X and
// pre-quantized Int8/Uint8 X) and QuantNF4 FusedQuantizedDense calls by dequantizing W (and X when
// pre-quantized) into temporary stream-ordered float buffers and multiplying via cuBLASLt/cuBLAS
// Tensor Core GEMM with fused bias/colScale/residual/activation epilogues.
func (e *Executable) execLinearNF4DequantGemmInContext(
	p fusedQuantizedDenseParams,
	xBuf *Buffer,
	inBufs []*Buffer,
	scaledBias *Buffer,
	colScaleFoldSafe bool,
	out *Buffer,
	spec ptx.QuantDenseSpec,
	xPtr, wPtr, wScalePtr, wZPPtr, xScalePtr, xZPPtr driver.DevicePtr,
	M, K, N uint64,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	var temps []*Buffer
	defer func() { e.freeTempsInContext(temps, stream) }()

	outDT := out.shape.DType
	workDT := outDT
	if !p.xHasQuant && xBuf.shape.DType != outDT {
		// If x and out differ (e.g., F16 x -> F32 out), run GEMM in x's dtype if supported.
		workDT = xBuf.shape.DType
	}
	nativeBF16 := e.backend.devCtx.Info().SupportsNativeBF16()
	if workDT == dtypes.BFloat16 && !nativeBF16 {
		workDT = dtypes.Float32
	}
	if p.xHasQuant {
		// Pre-quantized Int8/Uint8 X: dequantize in Float32 (TF32 on Ampere+ has 10-bit mantissa,
		// preserving full 8-bit integer precision without FP16 dynamic-range overflow).
		workDT = dtypes.Float32
	}
	workDTCode, err := mustQuantDTypeCode("FusedQuantizedDense(linear-dequant)", workDT)
	if err != nil {
		return err
	}

	var colScaleBuf *Buffer
	var foldColScale bool
	var colScalePtr driver.DevicePtr
	var colScaleDT uint32
	if p.colScaleIdx >= 0 {
		colScaleBuf = inBufs[p.colScaleIdx]
		// Folding colScale directly into dequantized weights is safe for F32/BF16, and for FP16
		// when compile-time inspection verified bounded magnitude with a residual add.
		foldColScale = workDT != dtypes.Float16 || colScaleFoldSafe
		if foldColScale {
			colScalePtr, err = colScaleBuf.devicePtrLocked()
			if err != nil {
				return err
			}
			colScaleDT, err = mustQuantDTypeCode("FusedQuantizedDense(colScale)", colScaleBuf.shape.DType)
			if err != nil {
				return err
			}
		}
	}

	// 1. Dequantize W into workDT preserving WeightLayout (zero transpose), with optional colScale folding.
	rhsTrans := spec.WeightLayout != 0
	wDeqShape := shapes.Make(workDT, int(K), int(N))
	if rhsTrans {
		wDeqShape = shapes.Make(workDT, int(N), int(K))
	}
	wDeq, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, wDeqShape, stream)
	if err != nil {
		return err
	}
	temps = append(temps, wDeq)
	wDeqPtr, err := wDeq.devicePtrLocked()
	if err != nil {
		return err
	}

	wTotal := K * N
	cols := N
	if rhsTrans {
		cols = K
	}
	vecEligible := wTotal > 0 && cols%8 == 0 && wTotal/8 <= 0xFFFFFFFF &&
		(spec.WSColBlk%8 == 0 || spec.WSColBlk >= cols) &&
		(spec.HasWZP == 0 || spec.WZColBlk%8 == 0 || spec.WZColBlk >= cols) &&
		uint64(wDeqPtr)%16 == 0
	logicalWDType := inBufs[1].shape.DType
	if p.wPackedDType != dtypes.InvalidDType {
		logicalWDType = p.wPackedDType
	}
	is4Bit := p.wScheme == compute.QuantNF4 || logicalWDType == dtypes.Uint4 || logicalWDType == dtypes.Int4
	is8Bit := p.wScheme == compute.QuantLinear && (logicalWDType == dtypes.Int8 || logicalWDType == dtypes.Uint8)

	if vecEligible && ((is4Bit && uint64(wPtr)%4 == 0) || (is8Bit && uint64(wPtr)%8 == 0)) {
		kname := "quant_dequant_4bit_vec_to_float"
		if is8Bit {
			kname = "quant_dequant_8bit_vec_to_float"
		}
		fnDeqW, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, kname)
		if err != nil {
			return err
		}
		totalVec8 := uint32(wTotal / 8)
		cols8 := uint32(cols / 8)
		cols8Magic, cols8Shift := ptx.MagicDivU32(cols8)
		wsColShift := quantBlockColShift(spec.WSRowBlk, spec.WSColBlk, cols)
		wzColShift := quantBlockColShift(spec.WZRowBlk, spec.WZColBlk, cols)
		kaW := arena.GetKernelArgs()
		kaW.PushUint64(uint64(wPtr))
		kaW.PushUint64(uint64(wScalePtr))
		kaW.PushUint64(uint64(wZPPtr))
		kaW.PushUint64(uint64(colScalePtr))
		kaW.PushUint64(uint64(wDeqPtr))
		arena.PushValue(kaW, spec)
		kaW.PushUint32(workDTCode)
		kaW.PushUint32(colScaleDT)
		kaW.PushUint32(totalVec8)
		kaW.PushUint32(cols8)
		kaW.PushUint32(cols8Magic)
		kaW.PushUint32(uint32(cols8Shift))
		kaW.PushUint32(wsColShift)
		kaW.PushUint32(wzColShift)
		err = e.backend.api.LaunchKernel(fnDeqW, ptx.Grid1D(uint64(totalVec8), ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, kaW.ParamsPtr())
		runtime.KeepAlive(kaW)
		arena.PutKernelArgs(kaW)
		if err != nil {
			return err
		}
	} else {
		fnDeqW, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, "quant_dequant_linear_nf4_to_float")
		if err != nil {
			return err
		}
		kaW := arena.GetKernelArgs()
		kaW.PushUint64(uint64(wPtr))
		kaW.PushUint64(uint64(wScalePtr))
		kaW.PushUint64(uint64(wZPPtr))
		kaW.PushUint64(uint64(colScalePtr))
		kaW.PushUint64(uint64(wDeqPtr))
		arena.PushValue(kaW, spec)
		kaW.PushUint32(workDTCode)
		kaW.PushUint32(colScaleDT)
		err = e.backend.api.LaunchKernel(fnDeqW, ptx.Grid1D(wTotal, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, kaW.ParamsPtr())
		runtime.KeepAlive(kaW)
		arena.PutKernelArgs(kaW)
		if err != nil {
			return err
		}
	}

	// 2. Prepare A buffer: dequantize pre-quantized X, or cast float X if needed.
	aBuf := xBuf
	if p.xHasQuant {
		xDeq, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(workDT, int(M), int(K)), stream)
		if err != nil {
			return err
		}
		temps = append(temps, xDeq)
		xDeqPtr, err := xDeq.devicePtrLocked()
		if err != nil {
			return err
		}
		fnDeqX, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, "quant_dequant_x_to_float")
		if err != nil {
			return err
		}
		xTotal := M * K
		kaX := arena.GetKernelArgs()
		kaX.PushUint64(uint64(xPtr))
		kaX.PushUint64(uint64(xScalePtr))
		kaX.PushUint64(uint64(xZPPtr))
		kaX.PushUint64(uint64(xDeqPtr))
		arena.PushValue(kaX, spec)
		kaX.PushUint32(workDTCode)
		err = e.backend.api.LaunchKernel(fnDeqX, ptx.Grid1D(xTotal, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, kaX.ParamsPtr())
		runtime.KeepAlive(kaX)
		arena.PutKernelArgs(kaX)
		if err != nil {
			return err
		}
		aBuf = xDeq
	} else if xBuf.shape.DType != workDT {
		aBuf, err = e.convertTempInContext(xBuf, workDT, deviceNum, stream)
		if err != nil {
			return err
		}
		temps = append(temps, aBuf)
	}

	cBuf := out
	if outDT != workDT {
		cShape := out.shape.Clone()
		cShape.DType = workDT
		cBuf, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, cShape, stream)
		if err != nil {
			return err
		}
		temps = append(temps, cBuf)
	}

	var biasBuf *Buffer
	if p.biasIdx >= 0 {
		if foldColScale && scaledBias != nil && scaledBias.shape.DType == cBuf.shape.DType {
			biasBuf = scaledBias
		} else {
			biasBuf = inBufs[p.biasIdx]
			if biasBuf.shape.DType != cBuf.shape.DType {
				biasBuf, err = e.convertTempInContext(biasBuf, cBuf.shape.DType, deviceNum, stream)
				if err != nil {
					return err
				}
				temps = append(temps, biasBuf)
			}
			if foldColScale {
				scaleForBias := colScaleBuf
				if scaleForBias.shape.DType != cBuf.shape.DType {
					scaleForBias, err = e.convertTempInContext(scaleForBias, cBuf.shape.DType, deviceNum, stream)
					if err != nil {
						return err
					}
					temps = append(temps, scaleForBias)
				}
				bTmp, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, biasBuf.shape, stream)
				if err != nil {
					return err
				}
				temps = append(temps, bTmp)
				if err := e.launchScaleColsInContext(biasBuf, scaleForBias, bTmp, 1, int(N), false, stream); err != nil {
					return err
				}
				biasBuf = bTmp
			}
		}
	}

	var resBuf *Buffer
	if p.residualIdx >= 0 {
		resBuf = inBufs[p.residualIdx]
	}
	pendingColScale := colScaleBuf
	if foldColScale {
		pendingColScale = nil
	}
	gemmResBuf := resBuf
	var postOutResBuf *Buffer
	if pendingColScale != nil {
		// Apply residual after colScale on the final out buffer.
		gemmResBuf = nil
	} else if gemmResBuf != nil && gemmResBuf.shape.DType != cBuf.shape.DType {
		// Mixed-precision path (cBuf != out): add residual on out after converting cBuf -> out.
		postOutResBuf = gemmResBuf
		gemmResBuf = nil
	}

	finishPost := func() error {
		if cBuf != out {
			if err := e.execConvertDTypeInContext(cBuf, out, stream); err != nil {
				return err
			}
		}
		if pendingColScale != nil {
			return e.launchScaleResInContext(out, pendingColScale, resBuf, int(M), int(N), stream)
		}
		if postOutResBuf != nil {
			return e.launchConvBiasActInContext(out, nil, postOutResBuf, int(M), int(N), compute.ActivationNone, 0.3, stream)
		}
		return nil
	}

	// 3. Run cuBLASLt Tensor Core GEMM + fused Bias/Residual/ReLU/GELU epilogue when supported.
	if biasBuf != nil || gemmResBuf != nil || p.activation.Type != compute.ActivationNone {
		handled, err := e.tryExecCuBLASLtGemmEpilogueInContext(
			aBuf, wDeq, cBuf, biasBuf, gemmResBuf,
			int(M), int(N), int(K),
			false, rhsTrans,
			dtypes.Float32, p.activation.Type,
			stream,
		)
		if err != nil {
			return err
		}
		if handled {
			return finishPost()
		}
		if (biasBuf != nil || gemmResBuf != nil) && p.activation.Type != compute.ActivationNone {
			handledBias, err := e.tryExecCuBLASLtGemmEpilogueInContext(
				aBuf, wDeq, cBuf, biasBuf, gemmResBuf,
				int(M), int(N), int(K),
				false, rhsTrans,
				dtypes.Float32, compute.ActivationNone,
				stream,
			)
			if err != nil {
				return err
			}
			if handledBias {
				if err := e.execFusedActivationCfgInContext(p.activation, cBuf, cBuf, stream); err != nil {
					return err
				}
				return finishPost()
			}
		}
	}

	// Fallback: cuBLAS GEMM + fused_bias_act[_res].
	if err := e.execCuBLASGemmInContext(aBuf, wDeq, cBuf, 1, int(M), int(N), int(K), false, rhsTrans, dtypes.Float32, stream); err != nil {
		return err
	}
	if biasBuf != nil || gemmResBuf != nil || p.activation.Type != compute.ActivationNone {
		if err := e.launchConvBiasActInContext(cBuf, biasBuf, gemmResBuf, int(M), int(N), p.activation.Type, 0.3, stream); err != nil {
			return err
		}
	}
	return finishPost()
}
