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

// execLinearNF4DequantGemmInContext accelerates large-M (M >= 8) QuantLinear (both float X and
// pre-quantized Int8/Uint8 X) and QuantNF4 FusedQuantizedDense calls by dequantizing W (and X when
// pre-quantized) into temporary stream-ordered float buffers and multiplying via cuBLASLt/cuBLAS
// Tensor Core GEMM with fused bias+activation epilogue.
func (e *Executable) execLinearNF4DequantGemmInContext(
	p fusedQuantizedDenseParams,
	xBuf *Buffer,
	inBufs []*Buffer,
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

	// 1. Dequantize W into workDT preserving WeightLayout (zero transpose).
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
	fnDeqW, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, "quant_dequant_linear_nf4_to_float")
	if err != nil {
		return err
	}
	wTotal := K * N
	kaW := arena.GetKernelArgs()
	kaW.PushUint64(uint64(wPtr))
	kaW.PushUint64(uint64(wScalePtr))
	kaW.PushUint64(uint64(wZPPtr))
	kaW.PushUint64(uint64(wDeqPtr))
	arena.PushValue(kaW, spec)
	kaW.PushUint32(workDTCode)
	err = e.backend.api.LaunchKernel(fnDeqW, ptx.Grid1D(wTotal, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, kaW.ParamsPtr())
	runtime.KeepAlive(kaW)
	arena.PutKernelArgs(kaW)
	if err != nil {
		return err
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
		biasBuf = inBufs[p.biasIdx]
		if biasBuf.shape.DType != cBuf.shape.DType {
			biasBuf, err = e.convertTempInContext(biasBuf, cBuf.shape.DType, deviceNum, stream)
			if err != nil {
				return err
			}
			temps = append(temps, biasBuf)
		}
	}

	// 3. Run cuBLASLt Tensor Core GEMM + fused Bias/ReLU/GELU epilogue when supported.
	if biasBuf != nil || p.activation.Type != compute.ActivationNone {
		handled, err := e.tryExecCuBLASLtGemmEpilogueInContext(
			aBuf, wDeq, cBuf, biasBuf,
			int(M), int(N), int(K),
			false, rhsTrans,
			dtypes.Float32, p.activation.Type,
			stream,
		)
		if err != nil {
			return err
		}
		if handled {
			if cBuf != out {
				return e.execConvertDTypeInContext(cBuf, out, stream)
			}
			return nil
		}
		if biasBuf != nil && p.activation.Type != compute.ActivationNone {
			handledBias, err := e.tryExecCuBLASLtGemmEpilogueInContext(
				aBuf, wDeq, cBuf, biasBuf,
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
				if cBuf != out {
					return e.execConvertDTypeInContext(cBuf, out, stream)
				}
				return nil
			}
		}
	}

	// Fallback: cuBLAS GEMM + fused_bias_act.
	if err := e.execCuBLASGemmInContext(aBuf, wDeq, cBuf, 1, int(M), int(N), int(K), false, rhsTrans, dtypes.Float32, stream); err != nil {
		return err
	}
	if biasBuf != nil || p.activation.Type != compute.ActivationNone {
		if err := e.launchConvBiasActInContext(cBuf, biasBuf, nil, int(M), int(N), p.activation.Type, 0.3, stream); err != nil {
			return err
		}
	}
	if cBuf != out {
		return e.execConvertDTypeInContext(cBuf, out, stream)
	}
	return nil
}
