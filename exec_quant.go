// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math/bits"
	"runtime"
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

func mustQuantDTypeCode(opName string, dt dtypes.DType) (uint32, error) {
	c, ok := ptx.QuantDTypeCode(dt)
	if !ok {
		return 0, errors.Wrapf(compute.ErrNotImplemented, "backend %q: %s unsupported dtype %s", BackendName, opName, dt)
	}
	return c, nil
}

func warpGridForOutputs(numOutputs uint64) uint32 {
	const warpsPerBlock = uint64(ptx.QuantWarpBlockSize / 32)
	blocks := (numOutputs + warpsPerBlock - 1) / warpsPerBlock
	return cappedGrid(blocks)
}

func (e *Executable) execQuantizedGatherInContext(node *irNode, inBufs []*Buffer, out *Buffer, stream driver.Stream) error {
	if out.shape.IsZeroSize() {
		return nil
	}
	p := node.data.(quantGatherParams)
	tableBuf := inBufs[0]
	idxBuf := inBufs[1]

	tablePtr, err := tableBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	idxPtr, err := idxBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}

	idxDT, err := mustQuantDTypeCode("QuantizedGather(indices)", idxBuf.shape.DType)
	if err != nil {
		return err
	}

	K := uint64(p.info.K)
	numRowsOut := uint64(out.shape.Size()) / K
	vocabSize := uint64(tableBuf.shape.Dimensions[0])
	total := uint64(out.shape.Size())

	if p.scheme == compute.QuantGGML {
		if tableBuf.storage.repackFmt != repackNone {
			unpacked, uErr := e.unpackRepackedGGMLTempInContext(tableBuf, vocabSize, K, uint64(tableBuf.shape.Dimensions[1]), tableBuf.deviceNum, stream)
			if uErr != nil {
				return uErr
			}
			defer func() { _ = unpacked.finalizeOnStreamInContextLocked(stream) }()
			tablePtr, err = unpacked.devicePtrLocked()
			if err != nil {
				return err
			}
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, "quant_gather_ggml")
		if err != nil {
			return err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(tablePtr))
		ka.PushUint64(uint64(idxPtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(numRowsOut)
		ka.PushUint64(vocabSize)
		ka.PushUint64(K)
		ka.PushUint64(uint64(tableBuf.shape.Dimensions[1]))
		ka.PushUint32(uint32(p.ggmlType))
		ka.PushUint32(uint32(p.ggmlType.ValuesPerBlock()))
		ka.PushUint32(uint32(p.ggmlType.BytesPerBlock()))
		ka.PushUint32(idxDT)
		err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	logicalXDT := tableBuf.shape.DType
	if p.packedDType != dtypes.InvalidDType {
		logicalXDT = p.packedDType
	}
	xDT, err := mustQuantDTypeCode("QuantizedGather(x)", logicalXDT)
	if err != nil {
		return err
	}
	outDT, err := mustQuantDTypeCode("QuantizedGather(out)", out.shape.DType)
	if err != nil {
		return err
	}

	spec := ptx.QuantGatherSpec{
		NumRowsOut:      numRowsOut,
		VocabSize:       vocabSize,
		K:               K,
		ScaleRowBlk:     uint64(max(1, p.info.ScaleLayout.RowBlockSize)),
		ScaleColBlk:     uint64(max(1, p.info.ScaleLayout.ColBlockSize)),
		ScaleNumColBlks: uint64(max(1, p.info.ScaleLayout.NumColBlocks)),
		ZPRowBlk:        uint64(max(1, p.info.ZeroPointLayout.RowBlockSize)),
		ZPColBlk:        uint64(max(1, p.info.ZeroPointLayout.ColBlockSize)),
		ZPNumColBlks:    uint64(max(1, p.info.ZeroPointLayout.NumColBlocks)),
		Scheme:          uint32(p.scheme),
		XDT:             xDT,
		IdxDT:           idxDT,
		OutDT:           outDT,
	}

	var scalePtr, zpPtr driver.DevicePtr
	if p.scaleIdx >= 0 {
		scaleBuf := inBufs[p.scaleIdx]
		scalePtr, err = scaleBuf.devicePtrLocked()
		if err != nil {
			return err
		}
		spec.ScaleDT, err = mustQuantDTypeCode("QuantizedGather(scale)", scaleBuf.shape.DType)
		if err != nil {
			return err
		}
	}
	if p.zpIdx >= 0 {
		zpBuf := inBufs[p.zpIdx]
		zpPtr, err = zpBuf.devicePtrLocked()
		if err != nil {
			return err
		}
		spec.ZPDT, err = mustQuantDTypeCode("QuantizedGather(zp)", zpBuf.shape.DType)
		if err != nil {
			return err
		}
		spec.HasZP = 1
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, "quant_gather_linear_nf4")
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(tablePtr))
	ka.PushUint64(uint64(idxPtr))
	ka.PushUint64(uint64(scalePtr))
	ka.PushUint64(uint64(zpPtr))
	ka.PushUint64(uint64(outPtr))
	arena.PushValue(ka, spec)
	err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execFusedQuantizedDenseInContext(
	node *irNode,
	inBufs []*Buffer,
	scaledBias *Buffer,
	colScaleFoldSafe bool,
	out *Buffer,
	xBF16Cached *Buffer,
	xQ8Cached *Buffer,
	keepXAux bool,
	xBF16Produced **Buffer,
	xQ8Produced **Buffer,
	prefetcher *quantDequantPrefetcher,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	if out.shape.IsZeroSize() {
		return nil
	}
	p := node.data.(fusedQuantizedDenseParams)
	if p.activation.Type == compute.ActivationSoftplus && p.activation.EffectiveBeta() != 1.0 {
		if p.outHasQuant {
			return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedQuantizedDense with quantized output and ActivationSoftplus beta != 1.0", BackendName)
		}
		beta := p.activation.EffectiveBeta()
		p.activation = compute.ActivationConfig{Type: compute.ActivationNone}
		if err := e.execFusedQuantizedDenseCoreInContext(p, inBufs, scaledBias, colScaleFoldSafe, out, xBF16Cached, xQ8Cached, keepXAux, xBF16Produced, xQ8Produced, prefetcher, deviceNum, stream); err != nil {
			return err
		}
		return e.execFusedSoftplusInContext(out, out, beta, stream)
	}
	return e.execFusedQuantizedDenseCoreInContext(p, inBufs, scaledBias, colScaleFoldSafe, out, xBF16Cached, xQ8Cached, keepXAux, xBF16Produced, xQ8Produced, prefetcher, deviceNum, stream)
}

func (e *Executable) execFusedQuantizedDenseCoreInContext(
	p fusedQuantizedDenseParams,
	inBufs []*Buffer,
	scaledBias *Buffer,
	colScaleFoldSafe bool,
	out *Buffer,
	xBF16Cached *Buffer,
	xQ8Cached *Buffer,
	keepXAux bool,
	xBF16Produced **Buffer,
	xQ8Produced **Buffer,
	prefetcher *quantDequantPrefetcher,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	xBuf := inBufs[0]
	wBuf := inBufs[1]

	xPtr, err := xBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	wPtr, err := wBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}

	K := uint64(p.info.K)
	N := uint64(p.info.N)
	M := uint64(out.shape.Size()) / N

	xDT, err := mustQuantDTypeCode("FusedQuantizedDense(x)", xBuf.shape.DType)
	if err != nil {
		return err
	}
	logicalWDType := wBuf.shape.DType
	if p.wPackedDType != dtypes.InvalidDType {
		logicalWDType = p.wPackedDType
	}
	wDT, err := mustQuantDTypeCode("FusedQuantizedDense(w)", logicalWDType)
	if err != nil {
		return err
	}
	outDT, err := mustQuantDTypeCode("FusedQuantizedDense(out)", out.shape.DType)
	if err != nil {
		return err
	}

	spec := ptx.QuantDenseSpec{
		M:            M,
		K:            K,
		N:            N,
		WSRowBlk:     uint64(max(1, p.info.WeightScaleLayout.RowBlockSize)),
		WSColBlk:     uint64(max(1, p.info.WeightScaleLayout.ColBlockSize)),
		WSNumColBlks: uint64(max(1, p.info.WeightScaleLayout.NumColBlocks)),
		WZRowBlk:     uint64(max(1, p.info.WeightZeroPointLayout.RowBlockSize)),
		WZColBlk:     uint64(max(1, p.info.WeightZeroPointLayout.ColBlockSize)),
		WZNumColBlks: uint64(max(1, p.info.WeightZeroPointLayout.NumColBlocks)),
		XSColBlk:     uint64(max(1, p.info.XScaleLayout.ColBlockSize)),
		XSNumColBlks: uint64(max(1, p.info.XScaleLayout.NumColBlocks)),
		XZColBlk:     uint64(max(1, p.info.XZeroPointLayout.ColBlockSize)),
		XZNumColBlks: uint64(max(1, p.info.XZeroPointLayout.NumColBlocks)),
		OSColBlk:     uint64(max(1, p.info.OutputScaleLayout.ColBlockSize)),
		OSNumColBlks: uint64(max(1, p.info.OutputScaleLayout.NumColBlocks)),
		OZColBlk:     uint64(max(1, p.info.OutputZeroPointLayout.ColBlockSize)),
		OZNumColBlks: uint64(max(1, p.info.OutputZeroPointLayout.NumColBlocks)),
		Scheme:       uint32(p.wScheme),
		WeightLayout: uint32(p.weightLayout),
		XDT:          xDT,
		WDT:          wDT,
		OutDT:        outDT,
		ActType:      uint32(p.activation.Type),
		XSKind:       uint32(p.info.XScaleLayout.Kind),
		XZKind:       uint32(p.info.XZeroPointLayout.Kind),
		OSKind:       uint32(p.info.OutputScaleLayout.Kind),
		OZKind:       uint32(p.info.OutputZeroPointLayout.Kind),
	}

	var wScalePtr, wZPPtr, xScalePtr, xZPPtr, biasPtr, outScalePtr, outZPPtr driver.DevicePtr
	if p.wScaleIdx >= 0 {
		buf := inBufs[p.wScaleIdx]
		wScalePtr, err = buf.devicePtrLocked()
		if err != nil {
			return err
		}
		spec.WSDT, err = mustQuantDTypeCode("FusedQuantizedDense(wScale)", buf.shape.DType)
		if err != nil {
			return err
		}
	}
	if p.wZPIdx >= 0 {
		buf := inBufs[p.wZPIdx]
		wZPPtr, err = buf.devicePtrLocked()
		if err != nil {
			return err
		}
		spec.WZDT, err = mustQuantDTypeCode("FusedQuantizedDense(wZP)", buf.shape.DType)
		if err != nil {
			return err
		}
		spec.HasWZP = 1
	}
	if p.xScaleIdx >= 0 {
		buf := inBufs[p.xScaleIdx]
		xScalePtr, err = buf.devicePtrLocked()
		if err != nil {
			return err
		}
		spec.XSDT, err = mustQuantDTypeCode("FusedQuantizedDense(xScale)", buf.shape.DType)
		if err != nil {
			return err
		}
	}
	if p.xZPIdx >= 0 {
		buf := inBufs[p.xZPIdx]
		xZPPtr, err = buf.devicePtrLocked()
		if err != nil {
			return err
		}
		spec.XZDT, err = mustQuantDTypeCode("FusedQuantizedDense(xZP)", buf.shape.DType)
		if err != nil {
			return err
		}
	}
	if p.biasIdx >= 0 {
		buf := inBufs[p.biasIdx]
		biasPtr, err = buf.devicePtrLocked()
		if err != nil {
			return err
		}
		spec.BiasDT, err = mustQuantDTypeCode("FusedQuantizedDense(bias)", buf.shape.DType)
		if err != nil {
			return err
		}
		spec.HasBias = 1
		if buf.shape.DType == dtypes.Int32 {
			spec.BiasIsI32 = 1
		}
	}
	if p.outHasQuant {
		spec.HasOutQuant = 1
		if p.outScaleIdx >= 0 {
			buf := inBufs[p.outScaleIdx]
			outScalePtr, err = buf.devicePtrLocked()
			if err != nil {
				return err
			}
			spec.OSDT, err = mustQuantDTypeCode("FusedQuantizedDense(outScale)", buf.shape.DType)
			if err != nil {
				return err
			}
		}
		if p.outZPIdx >= 0 {
			buf := inBufs[p.outZPIdx]
			outZPPtr, err = buf.devicePtrLocked()
			if err != nil {
				return err
			}
			spec.OZDT, err = mustQuantDTypeCode("FusedQuantizedDense(outZP)", buf.shape.DType)
			if err != nil {
				return err
			}
		}
	}

	grid := warpGridForOutputs(M * N)

	// Path 1: QuantGGML
	if p.wScheme == compute.QuantGGML {
		spec.GGMLWType = uint32(p.wGGMLType)
		spec.VPB = uint32(p.wGGMLType.ValuesPerBlock())
		spec.BPBW = uint32(p.wGGMLType.BytesPerBlock())
		spec.WBytesPerRow = uint64(wBuf.shape.Dimensions[1])

		xDTVal := xBuf.shape.DType
		outDTVal := out.shape.DType
		isFloatX := xDTVal == dtypes.Float32 || xDTVal == dtypes.Float16 || xDTVal == dtypes.BFloat16
		isFloatOut := outDTVal == dtypes.Float32 || outDTVal == dtypes.Float16 || outDTVal == dtypes.BFloat16
		isFloatBias := p.biasIdx < 0 ||
			inBufs[p.biasIdx].shape.DType == dtypes.Float32 ||
			inBufs[p.biasIdx].shape.DType == dtypes.Float16 ||
			inBufs[p.biasIdx].shape.DType == dtypes.BFloat16

		// 16x256 Tensor-Core repacked weight fast paths (when donated constant or merged weight was repacked):
		// handles M == 1 high-bandwidth MMVQ, M == 2..8 multi-row DP4A MMVQ (zero BM=16 padding,
		// zero Split-K partial buffers), and M >= 9 zero-smem_B Tensor-Core MMQ.
		if wBuf.storage.repackFmt != repackNone {
			if !p.xHasQuant && !p.outHasQuant && p.quantizedMatmul &&
				p.activation.Type != compute.ActivationSwiGLU &&
				isFloatX && isFloatOut && isFloatBias {
				if M == 1 {
					return e.execGGMLRepackedMMVQM1InContext(wBuf.storage.repackFmt, xPtr, wPtr, biasPtr, outPtr, K, N, spec.XDT, spec.OutDT, spec.BiasDT, spec.HasBias, spec.ActType, xQ8Cached, keepXAux, xQ8Produced, deviceNum, stream)
				}
				if M <= 8 {
					return e.execGGMLRepackedNanoMMQInContext(wBuf.storage.repackFmt, xBuf, wPtr, biasPtr, outPtr, M, K, N, spec.XDT, spec.OutDT, spec.BiasDT, spec.HasBias, spec.ActType, xQ8Cached, keepXAux, xQ8Produced, deviceNum, stream)
				}
				return e.execGGMLRepackedMMQInContext(p, xBuf, wBuf, wPtr, biasPtr, outPtr, spec, xQ8Cached, keepXAux, xQ8Produced, M, K, N, deviceNum, stream)
			}
			// Defensive lossless unpack if a previously repacked SharedConstant is ever read by a
			// native-only mode (e.g., QuantizedMatmul=false or pre-quantized X) in another graph.
			unpacked, uErr := e.unpackRepackedGGMLTempInContext(wBuf, N, K, spec.WBytesPerRow, deviceNum, stream)
			if uErr != nil {
				return uErr
			}
			defer func() { _ = unpacked.finalizeOnStreamInContextLocked(stream) }()
			wBuf = unpacked
			wPtr, err = unpacked.devicePtrLocked()
			if err != nil {
				return err
			}
		}

		// Ampere+ INT8 Tensor Core MMQ fast path for prefill / batching (M >= 2) when
		// QuantizedMatmul is enabled: quantizes x[M, K] once into SoA Q8_1 and computes
		// Y = x @ dequant(W)^T directly via mma.sync.m16n8k32 / m16n8k16 without writing
		// dequantized [N, K] float weights to VRAM. Covers all 12 GGML formats with
		// adaptive tile sizing (16x64 / 64x64 / 128x128) and Split-K for small-M SM saturation.
		if !p.xHasQuant && !p.outHasQuant && p.quantizedMatmul &&
			M >= 2 && K >= 32 && K%32 == 0 && K%uint64(spec.VPB) == 0 &&
			p.activation.Type != compute.ActivationSwiGLU &&
			isFloatX && isFloatOut && isFloatBias &&
			e.backend.devCtx.Info().SupportsInt8TensorCore() {
			return e.execGGMLMMQInContext(p, xBuf, wPtr, biasPtr, outPtr, spec, xQ8Cached, keepXAux, xQ8Produced, M, K, N, deviceNum, stream)
		}

		// Prefill / batching float fallback (M >= 16): dequantize W once into a temporary stream-ordered
		// [N, K] buffer and run cuBLAS Tensor Core GEMM + fused bias/activation epilogue instead of
		// reading and dequantizing W M separate times.
		biasMatchesOut := p.biasIdx < 0 || inBufs[p.biasIdx].shape.DType == outDTVal
		if !p.xHasQuant && !p.outHasQuant && M >= 16 && biasMatchesOut &&
			p.activation.Type != compute.ActivationSwiGLU &&
			isFloatX &&
			(xDTVal == outDTVal || (xDTVal == dtypes.Float32 && outDTVal == dtypes.BFloat16 && e.backend.devCtx.Info().SupportsNativeBF16())) {
			return e.execGGMLDequantGemmInContext(p, xBuf, wBuf, inBufs, out, xBF16Cached, keepXAux, xBF16Produced, M, K, N, spec.VPB, spec.BPBW, spec.WBytesPerRow, deviceNum, stream)
		}

		// Specialized high-bandwidth M=1 DP4A MMVQ fast path (Q4_K, Q8_0, Q4_0, Q4_1):
		// uses aligned 64-bit uint2/int2 and funnel-shifted 32-bit loads, and quantizes x -> BlockQ8_1
		// directly inside CTA shared memory when K <= 12288 && N <= 24576 (eliminating the separate
		// quant_x_to_q8_1 launch and q8 scratch buffer on every layer projection).
		if !p.xHasQuant && !p.outHasQuant && p.quantizedMatmul && M == 1 &&
			p.activation.Type != compute.ActivationSwiGLU &&
			isFloatX && isFloatOut && isFloatBias &&
			e.backend.devCtx.Info().SupportsDP4A() {
			if mmvqSuffix, ok := ggmlMMVQM1Suffix(p.wGGMLType, wPtr, K); ok {
				return e.execGGMLMMVQM1InContext(mmvqSuffix, xPtr, wPtr, biasPtr, outPtr, K, N, spec.WBytesPerRow, spec.XDT, spec.OutDT, spec.BiasDT, spec.HasBias, spec.ActType, xQ8Cached, keepXAux, xQ8Produced, deviceNum, stream)
			}
		}

		// DP4A MMVQ fast path for M = 1..15 decode when QuantizedMatmul hint is enabled:
		// quantizes x[M, K] once into L1-resident Q8_1 blocks (40 bytes / 32 floats) and runs
		// hardware __dp4a dot products across 4–8 GGML blocks in parallel per warp without
		// materializing [N, K] dequantized weights in VRAM.
		dp4aType := p.wGGMLType == compute.GGMLQ4_0 || p.wGGMLType == compute.GGMLQ4_1 ||
			p.wGGMLType == compute.GGMLQ8_0 || p.wGGMLType == compute.GGMLQ4_K
		if !p.xHasQuant && !p.outHasQuant && p.quantizedMatmul && dp4aType &&
			K%32 == 0 && e.backend.devCtx.Info().SupportsDP4A() {
			return e.execGGMLDP4AMMVQInContext(xPtr, wPtr, biasPtr, outScalePtr, outZPPtr, outPtr, M, K, grid, spec, deviceNum, stream)
		}

		kernelName := "quant_dense_ggml_float"
		if p.xHasQuant {
			spec.GGMLXType = uint32(p.xGGMLType)
			spec.BPBX = uint32(p.xGGMLType.BytesPerBlock())
			spec.XBytesPerRow = uint64(xBuf.shape.Dimensions[xBuf.shape.Rank()-1])
			kernelName = "quant_dense_ggml_q8"
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, kernelName)
		if err != nil {
			return err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(xPtr))
		ka.PushUint64(uint64(wPtr))
		ka.PushUint64(uint64(biasPtr))
		ka.PushUint64(uint64(outScalePtr))
		ka.PushUint64(uint64(outZPPtr))
		ka.PushUint64(uint64(outPtr))
		arena.PushValue(ka, spec)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	// Path 2: QuantLinear Pre-Quantized X
	if p.xHasQuant {
		outDTVal := out.shape.DType
		isFloatOut := outDTVal == dtypes.Float32 || outDTVal == dtypes.Float16 || outDTVal == dtypes.BFloat16
		if !p.outHasQuant && spec.BiasIsI32 == 0 && (M >= 8 || p.colScaleIdx >= 0 || p.residualIdx >= 0) && isFloatOut &&
			p.activation.Type != compute.ActivationSwiGLU {
			return e.execLinearNF4DequantGemmInContext(p, xBuf, inBufs, scaledBias, colScaleFoldSafe, out, spec, xPtr, wPtr, wScalePtr, wZPPtr, xScalePtr, xZPPtr, M, K, N, prefetcher, deviceNum, stream)
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, "quant_dense_linear_prequant")
		if err != nil {
			return err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(xPtr))
		ka.PushUint64(uint64(wPtr))
		ka.PushUint64(uint64(wScalePtr))
		ka.PushUint64(uint64(wZPPtr))
		ka.PushUint64(uint64(xScalePtr))
		ka.PushUint64(uint64(xZPPtr))
		ka.PushUint64(uint64(biasPtr))
		ka.PushUint64(uint64(outScalePtr))
		ka.PushUint64(uint64(outZPPtr))
		ka.PushUint64(uint64(outPtr))
		arena.PushValue(ka, spec)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	// Path 3: QuantLinear, QuantNF4 & QuantFP4 with floating-point X
	hasScaleOrRes := p.colScaleIdx >= 0 || p.residualIdx >= 0
	if p.wScheme == compute.QuantFP4 && !p.outHasQuant && M == 1 &&
		K >= 16 && K%16 == 0 && spec.WeightLayout == 1 &&
		(logicalWDType == dtypes.Uint4 || logicalWDType == dtypes.Int4) &&
		p.activation.Type != compute.ActivationSwiGLU {
		if handled, err := e.tryExecFP4M1InContext(xBuf, inBufs, p, spec, xPtr, wPtr, wScalePtr, biasPtr, outPtr, out, K, N, stream); handled || err != nil {
			return err
		}
	}
	if p.wScheme == compute.QuantFP4 && !p.outHasQuant && spec.BiasIsI32 == 0 && M >= 2 &&
		K >= 64 && K%64 == 0 && spec.WeightLayout == 1 &&
		(logicalWDType == dtypes.Uint4 || logicalWDType == dtypes.Int4) &&
		p.activation.Type != compute.ActivationSwiGLU {
		var colScaleBuf, resBuf *Buffer
		epilogueOK := true
		if p.colScaleIdx >= 0 {
			colScaleBuf = inBufs[p.colScaleIdx]
			if colScaleBuf.shape.DType != out.shape.DType {
				epilogueOK = false
			}
		}
		if p.residualIdx >= 0 {
			resBuf = inBufs[p.residualIdx]
			if resBuf.shape.DType != out.shape.DType {
				epilogueOK = false
			}
		}
		if epilogueOK {
			tcOut := out
			tcOutPtr := outPtr
			var tmpOut *Buffer
			// If out aliases residual (in-place donation), write TC output into a tiny [M, N] scratch
			// instead of dequantizing the entire FP4 weight matrix into BF16 VRAM.
			if resBuf != nil && resBuf.storage == out.storage {
				var aErr error
				tmpOut, aErr = e.backend.newDeviceBufferOnStreamInContextLocked(deviceNum, out.shape, stream)
				if aErr != nil {
					return aErr
				}
				defer func() { _ = tmpOut.finalizeOnStreamInContextLocked(stream) }()
				tcOut = tmpOut
				var pErr error
				tcOutPtr, pErr = tmpOut.devicePtrLocked()
				if pErr != nil {
					return pErr
				}
			}
			handled, err := e.tryExecFP4FP8TensorCoreInContext(xBuf, inBufs, p, spec, xPtr, wPtr, wScalePtr, biasPtr, tcOutPtr, tcOut, M, K, N, deviceNum, stream)
			if err != nil {
				return err
			}
			if !handled {
				handled, err = e.tryExecFP4TensorCoreInContext(xBuf, inBufs, p, spec, xPtr, wPtr, wScalePtr, biasPtr, tcOutPtr, tcOut, M, K, N, deviceNum, stream)
				if err != nil {
					return err
				}
			}
			if handled {
				if colScaleBuf != nil {
					if err := e.launchScaleResInContext(tcOut, colScaleBuf, resBuf, int(M), int(N), stream); err != nil {
						return err
					}
					if tmpOut != nil {
						if err := e.backend.api.MemcpyDtoDAsync(outPtr, tcOutPtr, uintptr(out.shape.ByteSize()), stream); err != nil {
							return err
						}
					}
				} else if resBuf != nil {
					if err := e.execBinaryInContext(compute.OpTypeAdd, tcOut, resBuf, out, stream); err != nil {
						return err
					}
				}
				return nil
			}
		}
	}
	if !hasScaleOrRes && p.wScheme == compute.QuantLinear && !p.outHasQuant && M == 1 &&
		K >= 32 && K%32 == 0 && spec.WeightLayout == 1 &&
		(logicalWDType == dtypes.Uint4 || logicalWDType == dtypes.Int4) &&
		p.activation.Type != compute.ActivationSwiGLU {
		if handled, err := e.tryExecLinear4BitM1InContext(xBuf, wBuf, inBufs, p, spec, xPtr, wPtr, wScalePtr, wZPPtr, biasPtr, outPtr, out, xQ8Cached, keepXAux, xQ8Produced, K, N, deviceNum, stream); handled || err != nil {
			return err
		}
	}
	if !hasScaleOrRes && p.wScheme == compute.QuantLinear && !p.outHasQuant && p.quantizedMatmul &&
		M >= 2 && K >= 32 && K%32 == 0 &&
		p.activation.Type != compute.ActivationSwiGLU &&
		e.backend.devCtx.Info().SupportsInt8TensorCore() {
		xDTVal := xBuf.shape.DType
		outDTVal := out.shape.DType
		wDTVal := logicalWDType
		isFloatX := xDTVal == dtypes.Float32 || xDTVal == dtypes.Float16 || xDTVal == dtypes.BFloat16
		isFloatOut := outDTVal == dtypes.Float32 || outDTVal == dtypes.Float16 || outDTVal == dtypes.BFloat16
		isLinearIntW := wDTVal == dtypes.Int8 || wDTVal == dtypes.Uint8 ||
			wDTVal == dtypes.Int4 || wDTVal == dtypes.Uint4 ||
			wDTVal == dtypes.Int2 || wDTVal == dtypes.Uint2
		isFloatWS := p.wScaleIdx >= 0 && (inBufs[p.wScaleIdx].shape.DType == dtypes.Float32 ||
			inBufs[p.wScaleIdx].shape.DType == dtypes.Float16 ||
			inBufs[p.wScaleIdx].shape.DType == dtypes.BFloat16)
		isFloatBias := p.biasIdx < 0 ||
			inBufs[p.biasIdx].shape.DType == dtypes.Float32 ||
			inBufs[p.biasIdx].shape.DType == dtypes.Float16 ||
			inBufs[p.biasIdx].shape.DType == dtypes.BFloat16
		isValidWZP := p.wZPIdx < 0 ||
			inBufs[p.wZPIdx].shape.DType == dtypes.Float32 ||
			inBufs[p.wZPIdx].shape.DType == dtypes.Float16 ||
			inBufs[p.wZPIdx].shape.DType == dtypes.BFloat16 ||
			inBufs[p.wZPIdx].shape.DType == dtypes.Int8 ||
			inBufs[p.wZPIdx].shape.DType == dtypes.Uint8 ||
			inBufs[p.wZPIdx].shape.DType == dtypes.Int4 ||
			inBufs[p.wZPIdx].shape.DType == dtypes.Uint4 ||
			inBufs[p.wZPIdx].shape.DType == dtypes.Int2 ||
			inBufs[p.wZPIdx].shape.DType == dtypes.Uint2
		wsKBlk := spec.WSRowBlk
		wzKBlk := spec.WZRowBlk
		if spec.WeightLayout != 0 {
			wsKBlk = spec.WSColBlk
			wzKBlk = spec.WZColBlk
		}
		kBlkAligned := (wsKBlk >= K || wsKBlk%32 == 0) && (spec.HasWZP == 0 || wzKBlk >= K || wzKBlk%32 == 0)
		if isFloatX && isFloatOut && isLinearIntW && isFloatWS && isFloatBias && isValidWZP && kBlkAligned {
			return e.execLinearMMQInContext(xBuf, wPtr, wScalePtr, wZPPtr, biasPtr, outPtr, spec, xQ8Cached, keepXAux, xQ8Produced, M, K, N, deviceNum, stream)
		}
	}

	// Large-M dequant + cuBLASLt Tensor Core GEMM fast path for QuantLinear (when MMQ does not apply,
	// e.g. QuantizedMatmul=false or non-multiple-of-32 K), QuantNF4 (bnb4), and QuantFP4 (NVFP4/MXFP4).
	{
		xDTVal := xBuf.shape.DType
		outDTVal := out.shape.DType
		isFloatX := xDTVal == dtypes.Float32 || xDTVal == dtypes.Float16 || xDTVal == dtypes.BFloat16
		isFloatOut := outDTVal == dtypes.Float32 || outDTVal == dtypes.Float16 || outDTVal == dtypes.BFloat16
		if !p.outHasQuant && spec.BiasIsI32 == 0 && (M >= 8 || hasScaleOrRes) && isFloatX && isFloatOut &&
			p.activation.Type != compute.ActivationSwiGLU {
			return e.execLinearNF4DequantGemmInContext(p, xBuf, inBufs, scaledBias, colScaleFoldSafe, out, spec, xPtr, wPtr, wScalePtr, wZPPtr, xScalePtr, xZPPtr, M, K, N, prefetcher, deviceNum, stream)
		}
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, "quant_dense_linear_nf4_float")
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(xPtr))
	ka.PushUint64(uint64(wPtr))
	ka.PushUint64(uint64(wScalePtr))
	ka.PushUint64(uint64(wZPPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(outScalePtr))
	ka.PushUint64(uint64(outZPPtr))
	ka.PushUint64(uint64(outPtr))
	arena.PushValue(ka, spec)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) tryExecFP4M1InContext(
	xBuf *Buffer,
	inBufs []*Buffer,
	p fusedQuantizedDenseParams,
	spec ptx.QuantDenseSpec,
	xPtr, wPtr, wScalePtr, biasPtr, outPtr driver.DevicePtr,
	out *Buffer,
	K, N uint64,
	stream driver.Stream,
) (bool, error) {
	if uint64(wPtr)%4 != 0 || uint64(xPtr)%16 != 0 {
		return false, nil
	}
	var suffix string
	switch xBuf.shape.DType {
	case dtypes.Float16:
		suffix = "f16"
	case dtypes.BFloat16:
		suffix = "bf16"
	case dtypes.Float32:
		suffix = "f32"
	default:
		return false, nil
	}
	switch out.shape.DType {
	case dtypes.Float16, dtypes.BFloat16, dtypes.Float32:
	default:
		return false, nil
	}
	if p.wScaleIdx < 0 {
		return false, nil
	}
	switch inBufs[p.wScaleIdx].shape.DType {
	case dtypes.Float16, dtypes.BFloat16, dtypes.Float32:
	default:
		return false, nil
	}

	var wsMode, wsBlkShift uint32
	switch {
	case spec.WSRowBlk >= N && spec.WSColBlk >= K:
		wsMode = 0
		wsBlkShift = 63
	case spec.WSRowBlk == 1 && spec.WSColBlk >= K:
		wsMode = 1
		wsBlkShift = 63
	case spec.WSRowBlk == 1 && spec.WSColBlk >= 16 && (spec.WSColBlk&(spec.WSColBlk-1)) == 0:
		wsMode = 2
		wsBlkShift = uint32(bits.TrailingZeros64(spec.WSColBlk >> 4))
	default:
		return false, nil
	}

	m1Spec := ptx.QuantLinear4BitM1Spec{
		K:            K,
		N:            N,
		WSNumColBlks: spec.WSNumColBlks,
		WSBlkShift:   wsBlkShift,
		WSMode:       wsMode,
		WSDT:         spec.WSDT,
		OutDT:        spec.OutDT,
		BiasDT:       spec.BiasDT,
		HasBias:      spec.HasBias,
		ActType:      spec.ActType,
	}

	var colScalePtr, resPtr driver.DevicePtr
	if p.colScaleIdx >= 0 {
		csBuf := inBufs[p.colScaleIdx]
		if csBuf.shape.DType != out.shape.DType {
			return false, nil
		}
		var err error
		colScalePtr, err = csBuf.devicePtrLocked()
		if err != nil {
			return true, err
		}
	}
	if p.residualIdx >= 0 {
		rBuf := inBufs[p.residualIdx]
		if rBuf.shape.DType != out.shape.DType {
			return false, nil
		}
		var err error
		resPtr, err = rBuf.devicePtrLocked()
		if err != nil {
			return true, err
		}
	}

	var kname string
	var grid uint32
	blockDim := uint32(ptx.QuantWarpBlockSize)
	if K >= 32 && K%32 == 0 && uint64(wPtr)%16 == 0 && uint64(wScalePtr)%8 == 0 {
		if N <= 1024 && K >= 1024 {
			kname = "quant_fp4_m1_vec16_row4_" + suffix
			grid = cappedGrid(N)
		} else {
			kname = "quant_fp4_m1_vec16_r2_" + suffix
			grid = warpGridForOutputs((N + 1) / 2)
		}
	} else {
		kname = "quant_fp4_m1_" + suffix
		grid = warpGridForOutputs(N)
		if N <= 4096 && K >= 1024 {
			kname = "quant_fp4_m1_row4_" + suffix
			grid = cappedGrid(N)
		}
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, kname)
	if err != nil {
		return false, err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(xPtr))
	ka.PushUint64(uint64(wPtr))
	ka.PushUint64(uint64(wScalePtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(colScalePtr))
	ka.PushUint64(uint64(resPtr))
	ka.PushUint64(uint64(outPtr))
	arena.PushValue(ka, m1Spec)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, blockDim, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return true, err
}
func (e *Executable) tryExecLinear4BitM1InContext(
	xBuf, wBuf *Buffer,
	inBufs []*Buffer,
	p fusedQuantizedDenseParams,
	spec ptx.QuantDenseSpec,
	xPtr, wPtr, wScalePtr, wZPPtr, biasPtr, outPtr driver.DevicePtr,
	out *Buffer,
	xQ8Cached *Buffer,
	keepXAux bool,
	xQ8Produced **Buffer,
	K, N uint64,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (bool, error) {
	if uint64(wPtr)%4 != 0 {
		return false, nil
	}
	var suffix string
	switch xBuf.shape.DType {
	case dtypes.Float16:
		suffix = "f16"
	case dtypes.BFloat16:
		suffix = "bf16"
	case dtypes.Float32:
		suffix = "f32"
	default:
		return false, nil
	}
	switch out.shape.DType {
	case dtypes.Float16, dtypes.BFloat16, dtypes.Float32:
	default:
		return false, nil
	}
	if p.wScaleIdx < 0 {
		return false, nil
	}
	switch inBufs[p.wScaleIdx].shape.DType {
	case dtypes.Float16, dtypes.BFloat16, dtypes.Float32:
	default:
		return false, nil
	}

	var wsMode, wsBlkShift uint32
	switch {
	case spec.WSRowBlk >= N && spec.WSColBlk >= K:
		wsMode = 0
	case spec.WSRowBlk == 1 && spec.WSColBlk >= K:
		wsMode = 1
	case spec.WSRowBlk == 1 && spec.WSColBlk >= 32 && (spec.WSColBlk&(spec.WSColBlk-1)) == 0:
		wsMode = 2
		wsBlkShift = uint32(bits.TrailingZeros64(spec.WSColBlk >> 5))
	default:
		return false, nil
	}

	var wzMode, wzBlkShift uint32
	if spec.HasWZP != 0 {
		switch {
		case spec.WZRowBlk >= N && spec.WZColBlk >= K:
			wzMode = 1
		case spec.WZRowBlk == 1 && spec.WZColBlk >= K:
			wzMode = 2
		case spec.WZRowBlk == 1 && spec.WZColBlk >= 32 && (spec.WZColBlk&(spec.WZColBlk-1)) == 0:
			wzMode = 3
			wzBlkShift = uint32(bits.TrailingZeros64(spec.WZColBlk >> 5))
		default:
			return false, nil
		}
	}

	logicalWDType := wBuf.shape.DType
	if p.wPackedDType != dtypes.InvalidDType {
		logicalWDType = p.wPackedDType
	}
	var isSigned uint32
	if logicalWDType == dtypes.Int4 {
		isSigned = 1
	}

	m1Spec := ptx.QuantLinear4BitM1Spec{
		K:            K,
		N:            N,
		WSNumColBlks: spec.WSNumColBlks,
		WZNumColBlks: spec.WZNumColBlks,
		WSBlkShift:   wsBlkShift,
		WZBlkShift:   wzBlkShift,
		WSMode:       wsMode,
		WZMode:       wzMode,
		IsSigned:     isSigned,
		WSDT:         spec.WSDT,
		WZDT:         spec.WZDT,
		OutDT:        spec.OutDT,
		BiasDT:       spec.BiasDT,
		HasBias:      spec.HasBias,
		ActType:      spec.ActType,
	}

	// Direct L1-cached vectorized FP32-accumulate kernel on packed 4-bit weights (N x K/2 bytes,
	// zero weight expansion, zero x quantization launch/error): achieves ~1,390-1,540 GB/s on
	// Blackwell/Ampere with lower launch latency than 2-step Q8_1+DP4A.
	if uint64(xPtr)%16 != 0 {
		return false, nil
	}
	fastG32F16S := wsMode == 2 && wsBlkShift == 0 && spec.WSDT == 1 &&
		(wzMode == 0 || (wzMode == 1 && (spec.WZDT == 3 || spec.WZDT == 4))) &&
		uint64(wPtr)%8 == 0
	var kname string
	var grid uint32
	if fastG32F16S {
		kname = "quant_linear_4bit_m1_g32_f16s_" + suffix
		grid = warpGridForOutputs(N)
		if N <= 4096 && K >= 1024 {
			kname = "quant_linear_4bit_m1_row2_g32_f16s_" + suffix
			grid = cappedGrid((N + 1) / 2)
		}
	} else {
		kname = "quant_linear_4bit_m1_" + suffix
		grid = warpGridForOutputs(N)
		if N <= 4096 && K >= 1024 {
			kname = "quant_linear_4bit_m1_row4_" + suffix
			grid = cappedGrid(N)
		}
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, kname)
	if err != nil {
		return false, err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(xPtr))
	ka.PushUint64(uint64(wPtr))
	ka.PushUint64(uint64(wScalePtr))
	ka.PushUint64(uint64(wZPPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(outPtr))
	arena.PushValue(ka, m1Spec)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return true, err
}

// execFusedMultiLinear4BitInContext executes 2..4 sibling packed 4-bit QuantLinear projections
// sharing input x without copying or expanding weights in VRAM.
// For M == 1 decode, launches a single multi-pointer quant_linear_4bit_m1_multi_<dtype> kernel
// writing each sibling directly to its output buffer.
// For M >= 2 prefill, delegates to execFusedQuantizedDenseInContext per member while sharing
// a single SoA Q8_1 quantization of x across all siblings.
func (e *Executable) execFusedMultiLinear4BitInContext(
	cf *compiledFunc,
	leadNode *irNode,
	mdSpec fusedMultiDenseSpec,
	inBufs []*Buffer,
	outBufs []*Buffer,
	xBF16Cached, xQ8Cached *Buffer,
	keepXAux bool,
	xBF16Produced, xQ8Produced **Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	xBuf := inBufs[0]
	K := uint64(mdSpec.InDim)
	if xBuf.shape.IsZeroSize() || K == 0 {
		return nil
	}
	M := uint64(xBuf.shape.Size()) / K
	count := len(mdSpec.MemberIDs)
	perMember := mdSpec.Linear4BitPerMemberArgs

	if M == 1 && count >= 2 && count <= 4 && K >= 32 && K%32 == 0 {
		xPtr, err := xBuf.devicePtrLocked()
		if err != nil {
			return err
		}
		var suffix string
		switch xBuf.shape.DType {
		case dtypes.Float16:
			suffix = "f16"
		case dtypes.BFloat16:
			suffix = "bf16"
		case dtypes.Float32:
			suffix = "f32"
		}
		if suffix != "" && uint64(xPtr)%16 == 0 {
			p0 := leadNode.data.(fusedQuantizedDenseParams)
			ms := ptx.QuantLinear4BitM1MultiSpec{
				K:            K,
				TotalOut:     uint64(mdSpec.TotalOut),
				WSNumColBlks: uint64(max(1, p0.info.WeightScaleLayout.NumColBlocks)),
				WZNumColBlks: uint64(max(1, p0.info.WeightZeroPointLayout.NumColBlocks)),
				Count:        uint32(count),
				ActType:      uint32(p0.activation.Type),
			}
			firstW := inBufs[1]
			if firstW.shape.DType == dtypes.Int4 {
				ms.IsSigned = 1
			}
			outDT, err := mustQuantDTypeCode("FusedMultiLinear4Bit(out)", outBufs[0].shape.DType)
			if err != nil {
				return err
			}
			ms.OutDT = outDT
			wsBuf0 := inBufs[p0.wScaleIdx]
			wsDT, err := mustQuantDTypeCode("FusedMultiLinear4Bit(wScale)", wsBuf0.shape.DType)
			if err != nil {
				return err
			}
			ms.WSDT = wsDT
			n0 := uint64(mdSpec.MemberDims[0])
			wsRowBlk := uint64(max(1, p0.info.WeightScaleLayout.RowBlockSize))
			wsColBlk := uint64(max(1, p0.info.WeightScaleLayout.ColBlockSize))
			okLayout := true
			switch {
			case wsRowBlk >= n0 && wsColBlk >= K:
				ms.WSMode = 0
			case wsRowBlk == 1 && wsColBlk >= K:
				ms.WSMode = 1
			case wsRowBlk == 1 && wsColBlk >= 32 && (wsColBlk&(wsColBlk-1)) == 0:
				ms.WSMode = 2
				ms.WSBlkShift = uint32(bits.TrailingZeros64(wsColBlk >> 5))
			default:
				okLayout = false
			}
			if p0.wZPIdx >= 0 {
				wzDT, err := mustQuantDTypeCode("FusedMultiLinear4Bit(wZP)", inBufs[p0.wZPIdx].shape.DType)
				if err != nil {
					return err
				}
				ms.WZDT = wzDT
				wzRowBlk := uint64(max(1, p0.info.WeightZeroPointLayout.RowBlockSize))
				wzColBlk := uint64(max(1, p0.info.WeightZeroPointLayout.ColBlockSize))
				switch {
				case wzRowBlk >= n0 && wzColBlk >= K:
					ms.WZMode = 1
				case wzRowBlk == 1 && wzColBlk >= K:
					ms.WZMode = 2
				case wzRowBlk == 1 && wzColBlk >= 32 && (wzColBlk&(wzColBlk-1)) == 0:
					ms.WZMode = 3
					ms.WZBlkShift = uint32(bits.TrailingZeros64(wzColBlk >> 5))
				default:
					okLayout = false
				}
			}
			if p0.biasIdx >= 0 {
				biasDT, err := mustQuantDTypeCode("FusedMultiLinear4Bit(bias)", inBufs[p0.biasIdx].shape.DType)
				if err != nil {
					return err
				}
				ms.BiasDT = biasDT
				ms.HasBias = 1
			}
			var off uint64
			for i := range count {
				base := 1 + i*perMember
				wPtr, err := inBufs[base].devicePtrLocked()
				if err != nil {
					return err
				}
				if uint64(wPtr)%4 != 0 {
					okLayout = false
					break
				}
				wsPtr, err := inBufs[base+p0.wScaleIdx-1].devicePtrLocked()
				if err != nil {
					return err
				}
				var wzPtr, biasPtr driver.DevicePtr
				if p0.wZPIdx >= 0 {
					wzPtr, err = inBufs[base+p0.wZPIdx-1].devicePtrLocked()
					if err != nil {
						return err
					}
				}
				if p0.biasIdx >= 0 {
					biasPtr, err = inBufs[base+p0.biasIdx-1].devicePtrLocked()
					if err != nil {
						return err
					}
				}
				outPtr, err := outBufs[i].devicePtrLocked()
				if err != nil {
					return err
				}
				dim := uint64(mdSpec.MemberDims[i])
				ms.WPtrs[i] = uint64(wPtr)
				ms.WSPtrs[i] = uint64(wsPtr)
				ms.WZPtrs[i] = uint64(wzPtr)
				ms.BiasPtrs[i] = uint64(biasPtr)
				ms.OutPtrs[i] = uint64(outPtr)
				ms.Offsets[i] = off
				ms.Dims[i] = dim
				off += dim
			}
			if okLayout {
				fastG32F16S := ms.WSMode == 2 && ms.WSBlkShift == 0 && ms.WSDT == 1 &&
					(ms.WZMode == 0 || (ms.WZMode == 1 && (ms.WZDT == 3 || ms.WZDT == 4)))
				if fastG32F16S {
					for i := range count {
						if ms.WPtrs[i]%8 != 0 {
							fastG32F16S = false
							break
						}
					}
				}
				kname := "quant_linear_4bit_m1_multi_" + suffix
				if fastG32F16S {
					kname = "quant_linear_4bit_m1_multi_g32_f16s_" + suffix
				}
				fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, kname)
				if err != nil {
					return err
				}
				ka := arena.GetKernelArgs()
				defer arena.PutKernelArgs(ka)
				ka.PushUint64(uint64(xPtr))
				arena.PushValue(ka, ms)
				err = e.backend.api.LaunchKernel(fn, warpGridForOutputs(ms.TotalOut), 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				return err
			}
		}
	}

	// M >= 2 prefill (or unaligned fallback): execute each member while sharing one Q8_1 quantization of x.
	curBF16, curQ8 := xBF16Cached, xQ8Cached
	var ownedBF16, ownedQ8 *Buffer
	defer func() {
		if ownedBF16 != nil {
			_ = ownedBF16.finalizeOnStreamInContextLocked(stream)
		}
		if ownedQ8 != nil {
			_ = ownedQ8.finalizeOnStreamInContextLocked(stream)
		}
	}()

	memInBufs := make([]*Buffer, 1+perMember)
	memInBufs[0] = xBuf
	for i, memID := range mdSpec.MemberIDs {
		copy(memInBufs[1:], inBufs[1+i*perMember:1+(i+1)*perMember])
		var prodBF16, prodQ8 *Buffer
		wantKeep := keepXAux || i+1 < count
		if err := e.execFusedQuantizedDenseInContext(cf.nodes[memID], memInBufs, nil, false, outBufs[i], curBF16, curQ8, wantKeep, &prodBF16, &prodQ8, nil, deviceNum, stream); err != nil {
			if prodBF16 != nil {
				_ = prodBF16.finalizeOnStreamInContextLocked(stream)
			}
			if prodQ8 != nil {
				_ = prodQ8.finalizeOnStreamInContextLocked(stream)
			}
			return err
		}
		if prodBF16 != nil {
			curBF16 = prodBF16
			if keepXAux && xBF16Produced != nil && *xBF16Produced == nil {
				*xBF16Produced = prodBF16
			} else {
				ownedBF16 = prodBF16
			}
		}
		if prodQ8 != nil {
			curQ8 = prodQ8
			if keepXAux && xQ8Produced != nil && *xQ8Produced == nil {
				*xQ8Produced = prodQ8
			} else {
				ownedQ8 = prodQ8
			}
		}
	}
	return nil
}

// execFusedGatedFP4InContext executes a zero-copy gated QuantFP4 MLP projection:
// out = act(x @ W_gate^T) * (x @ W_up^T).
// For M == 1 decode with K % 32 == 0 and aligned weights/scales, launches a single
// quant_fp4_m1_gated[_row4]_<dtype> kernel sharing x in registers across gate & up.
// For M >= 2 prefill (or unaligned fallback), runs gate and up via execFusedQuantizedDenseInContext
// and fuses the gated activation via execFusedActMulInContext.
func (e *Executable) execFusedGatedFP4InContext(
	gdSpec fusedGatedDenseSpec,
	inBufs []*Buffer,
	outBuf *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	if outBuf.shape.IsZeroSize() {
		return nil
	}
	// inBufs = [x, wGate, wsGate, wUp, wsUp]
	xBuf, wGateBuf, wsGateBuf, wUpBuf, wsUpBuf := inBufs[0], inBufs[1], inBufs[2], inBufs[3], inBufs[4]
	K := uint64(gdSpec.InDim)
	halfDim := uint64(gdSpec.HalfDim)
	M := uint64(xBuf.shape.Size()) / K

	if M == 1 && K >= 32 && K%32 == 0 && gdSpec.ActType != compute.ActivationSwiGLU {
		var suffix string
		switch xBuf.shape.DType {
		case dtypes.Float16:
			suffix = "f16"
		case dtypes.BFloat16:
			suffix = "bf16"
		case dtypes.Float32:
			suffix = "f32"
		}
		if suffix != "" {
			xPtr, err := xBuf.devicePtrLocked()
			if err != nil {
				return err
			}
			wgPtr, err := wGateBuf.devicePtrLocked()
			if err != nil {
				return err
			}
			wsgPtr, err := wsGateBuf.devicePtrLocked()
			if err != nil {
				return err
			}
			wuPtr, err := wUpBuf.devicePtrLocked()
			if err != nil {
				return err
			}
			wsuPtr, err := wsUpBuf.devicePtrLocked()
			if err != nil {
				return err
			}
			outPtr, err := outBuf.devicePtrLocked()
			if err != nil {
				return err
			}
			if uint64(xPtr)%16 == 0 && uint64(wgPtr)%16 == 0 && uint64(wuPtr)%16 == 0 &&
				uint64(wsgPtr)%8 == 0 && uint64(wsuPtr)%8 == 0 {
				wsRowBlk := uint64(max(1, gdSpec.FP4WSRowBlk))
				wsColBlk := uint64(max(1, gdSpec.FP4WSColBlk))
				var wsMode, wsBlkShift uint32
				okLayout := true
				switch {
				case wsRowBlk >= halfDim && wsColBlk >= K:
					wsMode = 0
					wsBlkShift = 63
				case wsRowBlk == 1 && wsColBlk >= K:
					wsMode = 1
					wsBlkShift = 63
				case wsRowBlk == 1 && wsColBlk >= 16 && (wsColBlk&(wsColBlk-1)) == 0:
					wsMode = 2
					wsBlkShift = uint32(bits.TrailingZeros64(wsColBlk >> 4))
				default:
					okLayout = false
				}
				if okLayout {
					wsDT, err := mustQuantDTypeCode("FusedGatedFP4(wScale)", wsGateBuf.shape.DType)
					if err != nil {
						return err
					}
					outDT, err := mustQuantDTypeCode("FusedGatedFP4(out)", outBuf.shape.DType)
					if err != nil {
						return err
					}
					m1Spec := ptx.QuantLinear4BitM1Spec{
						K:            K,
						N:            halfDim,
						WSNumColBlks: uint64(max(1, gdSpec.FP4WSNumColBlks)),
						WSBlkShift:   wsBlkShift,
						WSMode:       wsMode,
						WSDT:         wsDT,
						OutDT:        outDT,
						ActType:      uint32(gdSpec.ActType),
					}
					kname := "quant_fp4_m1_gated_" + suffix
					grid := warpGridForOutputs(halfDim)
					if halfDim <= 1024 && K >= 1024 {
						kname = "quant_fp4_m1_gated_row4_" + suffix
						grid = cappedGrid(halfDim)
					}
					fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, kname)
					if err != nil {
						return err
					}
					ka := arena.GetKernelArgs()
					defer arena.PutKernelArgs(ka)
					ka.PushUint64(uint64(xPtr))
					ka.PushUint64(uint64(wgPtr))
					ka.PushUint64(uint64(wsgPtr))
					ka.PushUint64(uint64(wuPtr))
					ka.PushUint64(uint64(wsuPtr))
					ka.PushUint64(uint64(outPtr))
					arena.PushValue(ka, m1Spec)
					err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
					runtime.KeepAlive(ka)
					return err
				}
			}
		}
	}

	// Single-kernel M >= 2 fused Gated FP4 Tensor-Core GEMM fast path (sm_89+ FP8 / sm_80+ BF16/F16).
	if M >= 2 {
		if handled, err := e.tryExecFP4FP8TensorCoreGatedInContext(gdSpec, xBuf, wGateBuf, wsGateBuf, wUpBuf, wsUpBuf, outBuf, M, K, halfDim, deviceNum, stream); handled || err != nil {
			return err
		}
		if handled, err := e.tryExecFP4TensorCoreGatedInContext(gdSpec, xBuf, wGateBuf, wsGateBuf, wUpBuf, wsUpBuf, outBuf, M, K, halfDim, stream); handled || err != nil {
			return err
		}
	}

	// M >= 2 prefill (or unaligned / non-multiple-of-32 K fallback).
	gateBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, outBuf.shape, stream)
	if err != nil {
		return err
	}
	defer func() { _ = gateBuf.finalizeOnStreamInContextLocked(stream) }()
	upBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, outBuf.shape, stream)
	if err != nil {
		return err
	}
	defer func() { _ = upBuf.finalizeOnStreamInContextLocked(stream) }()

	synthParams := fusedQuantizedDenseParams{
		info: shapeinference.QuantizedDenseInfo{
			K: gdSpec.InDim,
			N: gdSpec.HalfDim,
			WeightScaleLayout: shapeinference.BlockParamLayout{
				RowBlockSize: gdSpec.FP4WSRowBlk,
				ColBlockSize: gdSpec.FP4WSColBlk,
				NumColBlocks: gdSpec.FP4WSNumColBlks,
			},
		},
		wScheme:      compute.QuantFP4,
		wPackedDType: gdSpec.FP4PackedDType,
		weightLayout: compute.DenseLayoutOutputsInput,
		wScaleIdx:    2,
		wZPIdx:       -1,
		xScaleIdx:    -1,
		xZPIdx:       -1,
		biasIdx:      -1,
		colScaleIdx:  -1,
		residualIdx:  -1,
		outScaleIdx:  -1,
		outZPIdx:     -1,
	}
	synthNode := &irNode{
		opType: compute.OpTypeFusedQuantizedDense,
		shape:  outBuf.shape,
		data:   synthParams,
	}
	if err := e.execFusedQuantizedDenseInContext(synthNode, []*Buffer{xBuf, wGateBuf, wsGateBuf}, nil, false, gateBuf, nil, nil, false, nil, nil, nil, deviceNum, stream); err != nil {
		return err
	}
	if err := e.execFusedQuantizedDenseInContext(synthNode, []*Buffer{xBuf, wUpBuf, wsUpBuf}, nil, false, upBuf, nil, nil, false, nil, nil, nil, deviceNum, stream); err != nil {
		return err
	}
	_, err = e.execFusedActMulInContext(gdSpec.ActType, gateBuf, upBuf, outBuf, nil, q8EmitNone, stream)
	return err
}

// execFusedMultiFP4InContext executes 2..4 sibling packed QuantFP4 projections sharing input x
// without copying or expanding weights in VRAM.
// For M == 1 decode with K % 32 == 0 and aligned weights/scales, launches a single multi-pointer
// quant_fp4_m1_multi_<dtype> kernel writing each sibling directly to its output buffer.
// For M >= 2 prefill (or unaligned fallback), delegates to execFusedQuantizedDenseInContext per member.
func (e *Executable) execFusedMultiFP4InContext(
	cf *compiledFunc,
	leadNode *irNode,
	mdSpec fusedMultiDenseSpec,
	inBufs []*Buffer,
	outBufs []*Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	xBuf := inBufs[0]
	K := uint64(mdSpec.InDim)
	if xBuf.shape.IsZeroSize() || K == 0 {
		return nil
	}
	M := uint64(xBuf.shape.Size()) / K
	count := len(mdSpec.MemberIDs)
	perMember := mdSpec.FP4PerMemberArgs

	if M == 1 && count >= 2 && count <= 4 && K >= 32 && K%32 == 0 {
		xPtr, err := xBuf.devicePtrLocked()
		if err != nil {
			return err
		}
		var suffix string
		switch xBuf.shape.DType {
		case dtypes.Float16:
			suffix = "f16"
		case dtypes.BFloat16:
			suffix = "bf16"
		case dtypes.Float32:
			suffix = "f32"
		}
		if suffix != "" && uint64(xPtr)%16 == 0 {
			p0 := leadNode.data.(fusedQuantizedDenseParams)
			ms := ptx.QuantLinear4BitM1MultiSpec{
				K:            K,
				TotalOut:     uint64(mdSpec.TotalOut),
				WSNumColBlks: uint64(max(1, p0.info.WeightScaleLayout.NumColBlocks)),
				Count:        uint32(count),
				ActType:      uint32(p0.activation.Type),
			}
			outDT, err := mustQuantDTypeCode("FusedMultiFP4(out)", outBufs[0].shape.DType)
			if err != nil {
				return err
			}
			ms.OutDT = outDT
			wsDT, err := mustQuantDTypeCode("FusedMultiFP4(wScale)", inBufs[p0.wScaleIdx].shape.DType)
			if err != nil {
				return err
			}
			ms.WSDT = wsDT
			n0 := uint64(mdSpec.MemberDims[0])
			wsRowBlk := uint64(max(1, p0.info.WeightScaleLayout.RowBlockSize))
			wsColBlk := uint64(max(1, p0.info.WeightScaleLayout.ColBlockSize))
			okLayout := true
			switch {
			case wsRowBlk >= n0 && wsColBlk >= K:
				ms.WSMode = 0
				ms.WSBlkShift = 63
			case wsRowBlk == 1 && wsColBlk >= K:
				ms.WSMode = 1
				ms.WSBlkShift = 63
			case wsRowBlk == 1 && wsColBlk >= 16 && (wsColBlk&(wsColBlk-1)) == 0:
				ms.WSMode = 2
				ms.WSBlkShift = uint32(bits.TrailingZeros64(wsColBlk >> 4))
			default:
				okLayout = false
			}
			if p0.biasIdx >= 0 {
				biasDT, err := mustQuantDTypeCode("FusedMultiFP4(bias)", inBufs[p0.biasIdx].shape.DType)
				if err != nil {
					return err
				}
				ms.BiasDT = biasDT
				ms.HasBias = 1
			}
			var off uint64
			for i := range count {
				base := 1 + i*perMember
				wPtr, err := inBufs[base].devicePtrLocked()
				if err != nil {
					return err
				}
				wsPtr, err := inBufs[base+p0.wScaleIdx-1].devicePtrLocked()
				if err != nil {
					return err
				}
				if uint64(wPtr)%16 != 0 || uint64(wsPtr)%8 != 0 {
					okLayout = false
					break
				}
				var biasPtr driver.DevicePtr
				if p0.biasIdx >= 0 {
					biasPtr, err = inBufs[base+p0.biasIdx-1].devicePtrLocked()
					if err != nil {
						return err
					}
				}
				outPtr, err := outBufs[i].devicePtrLocked()
				if err != nil {
					return err
				}
				dim := uint64(mdSpec.MemberDims[i])
				ms.WPtrs[i] = uint64(wPtr)
				ms.WSPtrs[i] = uint64(wsPtr)
				ms.BiasPtrs[i] = uint64(biasPtr)
				ms.OutPtrs[i] = uint64(outPtr)
				ms.Offsets[i] = off
				ms.Dims[i] = dim
				off += dim
			}
			if okLayout {
				kname := "quant_fp4_m1_multi_" + suffix
				fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, kname)
				if err != nil {
					return err
				}
				ka := arena.GetKernelArgs()
				defer arena.PutKernelArgs(ka)
				ka.PushUint64(uint64(xPtr))
				arena.PushValue(ka, ms)
				err = e.backend.api.LaunchKernel(fn, warpGridForOutputs((ms.TotalOut+1)/2), 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				return err
			}
		}
	}

	if M >= 2 {
		if handled, err := e.tryExecFP4FP8TensorCoreMultiInContext(leadNode, mdSpec, inBufs, outBufs, M, K, deviceNum, stream); handled || err != nil {
			return err
		}
	}

	memInBufs := make([]*Buffer, 1+perMember)
	memInBufs[0] = xBuf
	for i, memID := range mdSpec.MemberIDs {
		copy(memInBufs[1:], inBufs[1+i*perMember:1+(i+1)*perMember])
		if err := e.execFusedQuantizedDenseInContext(cf.nodes[memID], memInBufs, nil, false, outBufs[i], nil, nil, false, nil, nil, nil, deviceNum, stream); err != nil {
			return err
		}
	}
	return nil
}

// getOrQuantizeXQ8InContext returns an SoA Q8_1 quantized view of xBuf[M, K] (K % 32 == 0):
//
//	[0 .. metaOff)        : int8_t x_qs[M, K] (16-byte aligned)
//	[metaOff .. totalSz)  : XQ8BlockMeta x_meta[M, K/32] (8 bytes per 32-element block)
//
// Reuses xQ8Cached if non-nil, and exports the newly allocated buffer via xQ8Produced when
// keepXAux is true so sibling FusedQuantizedDense calls share one activation quantization.
func (e *Executable) getOrQuantizeXQ8InContext(
	xBuf *Buffer,
	xDTCode uint32,
	q2kMode bool,
	M, K uint64,
	xQ8Cached *Buffer,
	keepXAux bool,
	xQ8Produced **Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (xQ8Buf *Buffer, owned bool, xQsPtr, xMetaPtr driver.DevicePtr, err error) {
	qsBytes := M * K
	metaOff := (qsBytes + 15) &^ 15
	totalBlocks := M * (K / 32)
	totalBytes := metaOff + totalBlocks*ptx.XQ8BlockMetaBytes

	if !q2kMode && xQ8Cached != nil && uint64(xQ8Cached.shape.ByteSize()) == totalBytes {
		basePtr, ptrErr := xQ8Cached.devicePtrLocked()
		if ptrErr != nil {
			return nil, false, 0, 0, ptrErr
		}
		return xQ8Cached, false, basePtr, basePtr + driver.DevicePtr(metaOff), nil
	}

	xPtr, err := xBuf.devicePtrLocked()
	if err != nil {
		return nil, false, 0, 0, err
	}
	qBuf, err := e.backend.newExecBufferOnStreamInContextLocked(
		deviceNum, shapes.Make(dtypes.Uint8, int(totalBytes)), stream,
	)
	if err != nil {
		return nil, false, 0, 0, err
	}
	basePtr, err := qBuf.devicePtrLocked()
	if err != nil {
		_ = qBuf.finalizeOnStreamInContextLocked(stream)
		return nil, false, 0, 0, err
	}
	metaPtr := basePtr + driver.DevicePtr(metaOff)

	fnQuant, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantMMQ, "quant_x_to_q8_1_soa")
	if err != nil {
		_ = qBuf.finalizeOnStreamInContextLocked(stream)
		return nil, false, 0, 0, err
	}
	var q2kFlag uint32
	if q2kMode {
		q2kFlag = 1
	}
	ka := arena.GetKernelArgs()
	ka.PushUint64(uint64(xPtr))
	ka.PushUint64(uint64(basePtr))
	ka.PushUint64(uint64(metaPtr))
	ka.PushUint64(totalBlocks)
	ka.PushUint32(xDTCode)
	ka.PushUint32(q2kFlag)
	err = e.backend.api.LaunchKernel(fnQuant, warpGridForOutputs(totalBlocks), 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	arena.PutKernelArgs(ka)
	if err != nil {
		_ = qBuf.finalizeOnStreamInContextLocked(stream)
		return nil, false, 0, 0, err
	}

	if !q2kMode && keepXAux && xQ8Produced != nil {
		*xQ8Produced = qBuf
		return qBuf, false, basePtr, metaPtr, nil
	}
	return qBuf, true, basePtr, metaPtr, nil
}

// chooseMMQTileAndSplitK selects the MMQ tile variant (16x64 / 64x64 / 128x128) and
// Split-K factor so small-M prefill saturates all GPU SMs without adding overhead on
// large-M batches that already fill the GPU.
// chooseMMQSplitK selects the Split-K factor for INT8 Tensor-Core MMQ kernels.
// For tiny (M <= 16, 128-thread, 4+ CTAs/SM) tiles, targets 4*sms CTAs using floor
// rounding (bumping only if floor*baseCTAs < 3*sms) so small-N projections like
// attn_o / ffn_down / qkvg saturate all SMs in a single full wave without wave-tail
// stalls. For larger tiles, targets 1 full wave when baseCTAs < 75% of SMs.
func chooseMMQSplitK(M, N uint64, baseCTAs, totalChunks, minChunksPerSplit, sms uint32, isTiny bool) uint32 {
	if baseCTAs == 0 || totalChunks < 2*minChunksPerSplit {
		return 1
	}
	const (
		maxSplitK             uint32 = 12
		maxSplitKScratchBytes uint64 = 16 << 20
	)
	var want uint32
	if isTiny {
		targetCTAs := sms * 4
		if baseCTAs >= targetCTAs {
			return 1
		}
		want = targetCTAs / baseCTAs
		if want*baseCTAs < sms*3 {
			want++
		}
		if want < 2 {
			return 1
		}
	} else {
		if baseCTAs*4 >= sms*3 {
			return 1
		}
		want = (sms + baseCTAs - 1) / baseCTAs
	}
	maxByK := totalChunks / minChunksPerSplit
	elemBytes := M * N * 4
	maxByMem := maxSplitK
	if elemBytes > 0 {
		maxByMem = uint32(min(uint64(maxSplitK), maxSplitKScratchBytes/elemBytes))
	}
	if sk := min(want, min(maxSplitK, min(maxByK, maxByMem))); sk >= 2 {
		return sk
	}
	return 1
}

func chooseMMQTileAndSplitK(M, K, N uint64, numSMs int) (tile ptx.MMQTileVariant, bm, bn, blockThreads, gridM, gridN, splitK uint32) {
	switch {
	case M <= 16:
		tile, bm, bn, blockThreads = ptx.MMQTileTiny, 16, 64, 128
	case M <= 64 || N <= 64:
		tile, bm, bn, blockThreads = ptx.MMQTileSmall, 64, 64, 128
	default:
		tile, bm, bn, blockThreads = ptx.MMQTileLarge, 128, 128, 256
	}
	gridM = uint32((M + uint64(bm) - 1) / uint64(bm))
	gridN = uint32((N + uint64(bn) - 1) / uint64(bn))

	sms := uint32(max(numSMs, 32))
	baseCTAs := gridM * gridN
	totalK64 := uint32((K + 63) / 64)
	splitK = chooseMMQSplitK(M, N, baseCTAs, totalK64, 4, sms, tile == ptx.MMQTileTiny)
	return tile, bm, bn, blockThreads, gridM, gridN, splitK
}

func (e *Executable) launchMMQSplitKReduceInContext(
	partialsPtr, biasPtr, outPtr driver.DevicePtr,
	M, N uint64,
	splitK, outDT, biasDT, hasBias, actType uint32,
	stream driver.Stream,
) error {
	fnReduce, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantMMQ, "quant_mmq_splitk_reduce")
	if err != nil {
		return err
	}
	total := M * N
	workItems := total
	if N&3 == 0 {
		workItems = total >> 2
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(partialsPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(M)
	ka.PushUint64(N)
	ka.PushUint32(splitK)
	ka.PushUint32(outDT)
	ka.PushUint32(biasDT)
	ka.PushUint32(hasBias)
	ka.PushUint32(actType)
	err = e.backend.api.LaunchKernel(fnReduce, ptx.Grid1D(workItems, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

// getOrQuantizeXQ8KInContext returns an SoA Q8_K quantized view of xBuf[M, K] (K % 256 == 0):
//
//	[0 .. dOff)              : int8_t x_qs[M, K] (16-byte aligned)
//	[dOff .. bsumsOff)       : float  x_d[M, K/256] (16-byte aligned)
//	[bsumsOff .. totalBytes) : uint4  x_bsums[M, K/256] (8x int16 sums per 256-elem superblock)
//
// Reuses xQ8Cached if non-nil with matching byte size, and exports via xQ8Produced when keepXAux is true.
func (e *Executable) getOrQuantizeXQ8KInContext(
	xBuf *Buffer,
	xDTCode uint32,
	M, K uint64,
	xQ8Cached *Buffer,
	keepXAux bool,
	xQ8Produced **Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (xQ8Buf *Buffer, owned bool, xQsPtr, xDPtr, xBsumsPtr driver.DevicePtr, err error) {
	qsBytes := M * K
	dOff := (qsBytes + 15) &^ 15
	totalSuperblocks := M * (K / 256)
	dBytes := totalSuperblocks * 4
	bsumsOff := (dOff + dBytes + 15) &^ 15
	totalBytes := bsumsOff + totalSuperblocks*16

	if xQ8Cached != nil && uint64(xQ8Cached.shape.ByteSize()) == totalBytes {
		basePtr, ptrErr := xQ8Cached.devicePtrLocked()
		if ptrErr != nil {
			return nil, false, 0, 0, 0, ptrErr
		}
		return xQ8Cached, false, basePtr, basePtr + driver.DevicePtr(dOff), basePtr + driver.DevicePtr(bsumsOff), nil
	}

	xPtr, err := xBuf.devicePtrLocked()
	if err != nil {
		return nil, false, 0, 0, 0, err
	}
	qBuf, err := e.backend.newExecBufferOnStreamInContextLocked(
		deviceNum, shapes.Make(dtypes.Uint8, int(totalBytes)), stream,
	)
	if err != nil {
		return nil, false, 0, 0, 0, err
	}
	basePtr, err := qBuf.devicePtrLocked()
	if err != nil {
		_ = qBuf.finalizeOnStreamInContextLocked(stream)
		return nil, false, 0, 0, 0, err
	}
	dPtr := basePtr + driver.DevicePtr(dOff)
	bsumsPtr := basePtr + driver.DevicePtr(bsumsOff)

	fnQuant, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantMMQ, "quant_x_to_q8_k_soa")
	if err != nil {
		_ = qBuf.finalizeOnStreamInContextLocked(stream)
		return nil, false, 0, 0, 0, err
	}
	ka := arena.GetKernelArgs()
	ka.PushUint64(uint64(xPtr))
	ka.PushUint64(uint64(basePtr))
	ka.PushUint64(uint64(dPtr))
	ka.PushUint64(uint64(bsumsPtr))
	ka.PushUint64(totalSuperblocks)
	ka.PushUint32(xDTCode)
	err = e.backend.api.LaunchKernel(fnQuant, warpGridForOutputs(totalSuperblocks), 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	arena.PutKernelArgs(ka)
	if err != nil {
		_ = qBuf.finalizeOnStreamInContextLocked(stream)
		return nil, false, 0, 0, 0, err
	}

	if keepXAux && xQ8Produced != nil {
		*xQ8Produced = qBuf
		return qBuf, false, basePtr, dPtr, bsumsPtr, nil
	}
	return qBuf, true, basePtr, dPtr, bsumsPtr, nil
}

// execGGMLQ8KMMQInContext runs the Q8_K superblock-accumulating INT8 Tensor Core MMQ kernels
// for Q4_K and Q5_K (K % 256 == 0), accumulating 8 consecutive k=32 MMAs in INT32 before a
// single FP32 dequantize/min fold per 256 K-elements.
func (e *Executable) execGGMLQ8KMMQInContext(
	p fusedQuantizedDenseParams,
	xBuf *Buffer,
	wPtr, biasPtr, outPtr driver.DevicePtr,
	qSpec ptx.QuantDenseSpec,
	xQ8Cached *Buffer,
	keepXAux bool,
	xQ8Produced **Buffer,
	M, K, N uint64,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	baseName := "quant_mmq_q4_k_q8k_"
	if p.wGGMLType == compute.GGMLQ5_K {
		baseName = "quant_mmq_q5_k_q8k_"
	}
	sms := uint32(max(e.backend.devCtx.Info().MultiprocessorCount, 32))

	var suffix string
	var bm, bn, blockThreads uint32
	switch {
	case M <= 16:
		suffix, bm, bn, blockThreads = "tiny", 16, 64, 128
	case N <= 64:
		suffix, bm, bn, blockThreads = "small", 64, 64, 128
	default:
		medCTAs := uint32((M+63)/64) * uint32((N+127)/128)
		if medCTAs >= sms*2 {
			suffix, bm, bn, blockThreads = "med", 64, 128, 256
		} else {
			suffix, bm, bn, blockThreads = "small", 64, 64, 128
		}
	}

	gridM := uint32((M + uint64(bm) - 1) / uint64(bm))
	gridN := uint32((N + uint64(bn) - 1) / uint64(bn))
	baseCTAs := gridM * gridN
	totalSB := uint32(K >> 8)
	splitK := chooseMMQSplitK(M, N, baseCTAs, totalSB, 2, sms, suffix == "tiny")

	qBuf, qOwned, xQsPtr, xDPtr, xBsumsPtr, err := e.getOrQuantizeXQ8KInContext(
		xBuf, qSpec.XDT, M, K, xQ8Cached, keepXAux, xQ8Produced, deviceNum, stream,
	)
	if err != nil {
		return err
	}
	if qOwned {
		defer func() { _ = qBuf.finalizeOnStreamInContextLocked(stream) }()
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantMMQ, baseName+suffix)
	if err != nil {
		return err
	}

	kernelOutPtr := outPtr
	var partialBuf *Buffer
	if splitK > 1 {
		partialBuf, err = e.backend.newExecBufferOnStreamInContextLocked(
			deviceNum, shapes.Make(dtypes.Float32, int(splitK), int(M), int(N)), stream,
		)
		if err != nil {
			return err
		}
		defer func() { _ = partialBuf.finalizeOnStreamInContextLocked(stream) }()
		kernelOutPtr, err = partialBuf.devicePtrLocked()
		if err != nil {
			return err
		}
	}

	mmqSpec := ptx.QuantMMQSpec{
		M:            M,
		K:            K,
		N:            N,
		WBytesPerRow: qSpec.WBytesPerRow,
		OutDT:        qSpec.OutDT,
		BiasDT:       qSpec.BiasDT,
		HasBias:      qSpec.HasBias,
		ActType:      qSpec.ActType,
		GridM:        gridM,
		GridN:        gridN,
		GGMLType:     uint32(p.wGGMLType),
	}

	ka := arena.GetKernelArgs()
	ka.PushUint64(uint64(xQsPtr))
	ka.PushUint64(uint64(xDPtr))
	ka.PushUint64(uint64(xBsumsPtr))
	ka.PushUint64(uint64(wPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(kernelOutPtr))
	arena.PushValue(ka, mmqSpec)
	err = e.backend.api.LaunchKernel(fn, gridM*gridN, splitK, 1, blockThreads, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	arena.PutKernelArgs(ka)
	if err != nil {
		return err
	}
	if splitK > 1 {
		return e.launchMMQSplitKReduceInContext(kernelOutPtr, biasPtr, outPtr, M, N, splitK, qSpec.OutDT, qSpec.BiasDT, qSpec.HasBias, qSpec.ActType, stream)
	}
	return nil
}

// execGGMLMMQInContext runs Ampere+ INT8 Tensor Core MMQ (mma.sync.m16n8k32 / m16n8k16)
// across all 12 GGML quantized formats without materializing dequantized [N, K] weights in VRAM.
func (e *Executable) execGGMLMMQInContext(
	p fusedQuantizedDenseParams,
	xBuf *Buffer,
	wPtr, biasPtr, outPtr driver.DevicePtr,
	qSpec ptx.QuantDenseSpec,
	xQ8Cached *Buffer,
	keepXAux bool,
	xQ8Produced **Buffer,
	M, K, N uint64,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	if (p.wGGMLType == compute.GGMLQ4_K || p.wGGMLType == compute.GGMLQ5_K) && K >= 256 && K%256 == 0 {
		return e.execGGMLQ8KMMQInContext(p, xBuf, wPtr, biasPtr, outPtr, qSpec, xQ8Cached, keepXAux, xQ8Produced, M, K, N, deviceNum, stream)
	}
	tile, _, _, blockThreads, gridM, gridN, splitK := chooseMMQTileAndSplitK(M, K, N, e.backend.devCtx.Info().MultiprocessorCount)
	kname, ok := ptx.QuantMMQGGMLKernelName(p.wGGMLType, tile)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: unsupported MMQ GGML type %v", BackendName, p.wGGMLType)
	}

	qBuf, qOwned, xQsPtr, xMetaPtr, err := e.getOrQuantizeXQ8InContext(
		xBuf, qSpec.XDT, p.wGGMLType == compute.GGMLQ2_K, M, K, xQ8Cached, keepXAux, xQ8Produced, deviceNum, stream,
	)
	if err != nil {
		return err
	}
	if qOwned {
		defer func() { _ = qBuf.finalizeOnStreamInContextLocked(stream) }()
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantMMQ, kname)
	if err != nil {
		return err
	}

	kernelOutPtr := outPtr
	var partialBuf *Buffer
	if splitK > 1 {
		partialBuf, err = e.backend.newExecBufferOnStreamInContextLocked(
			deviceNum, shapes.Make(dtypes.Float32, int(splitK), int(M), int(N)), stream,
		)
		if err != nil {
			return err
		}
		defer func() { _ = partialBuf.finalizeOnStreamInContextLocked(stream) }()
		kernelOutPtr, err = partialBuf.devicePtrLocked()
		if err != nil {
			return err
		}
	}

	mmqSpec := ptx.QuantMMQSpec{
		M:            M,
		K:            K,
		N:            N,
		WBytesPerRow: qSpec.WBytesPerRow,
		OutDT:        qSpec.OutDT,
		BiasDT:       qSpec.BiasDT,
		HasBias:      qSpec.HasBias,
		ActType:      qSpec.ActType,
		GridM:        gridM,
		GridN:        gridN,
		GGMLType:     uint32(p.wGGMLType),
	}

	ka := arena.GetKernelArgs()
	ka.PushUint64(uint64(xQsPtr))
	ka.PushUint64(uint64(xMetaPtr))
	ka.PushUint64(uint64(wPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(kernelOutPtr))
	arena.PushValue(ka, mmqSpec)
	err = e.backend.api.LaunchKernel(fn, gridM*gridN, splitK, 1, blockThreads, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	arena.PutKernelArgs(ka)
	if err != nil {
		return err
	}
	if splitK > 1 {
		return e.launchMMQSplitKReduceInContext(kernelOutPtr, biasPtr, outPtr, M, N, splitK, qSpec.OutDT, qSpec.BiasDT, qSpec.HasBias, qSpec.ActType, stream)
	}
	return nil
}

// execLinearMMQInContext runs Ampere+ INT8 Tensor Core MMQ (mma.sync.m16n8k32) for QuantLinear
// weights (Int8/Uint8/Int4/Uint4/Int2/Uint2) with dynamic SoA Q8_1 activation quantization.
func (e *Executable) execLinearMMQInContext(
	xBuf *Buffer,
	wPtr, wScalePtr, wZPPtr, biasPtr, outPtr driver.DevicePtr,
	qSpec ptx.QuantDenseSpec,
	xQ8Cached *Buffer,
	keepXAux bool,
	xQ8Produced **Buffer,
	M, K, N uint64,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	qBuf, qOwned, xQsPtr, xMetaPtr, err := e.getOrQuantizeXQ8InContext(
		xBuf, qSpec.XDT, false, M, K, xQ8Cached, keepXAux, xQ8Produced, deviceNum, stream,
	)
	if err != nil {
		return err
	}
	if qOwned {
		defer func() { _ = qBuf.finalizeOnStreamInContextLocked(stream) }()
	}

	tile, _, _, blockThreads, gridM, gridN, splitK := chooseMMQTileAndSplitK(M, K, N, e.backend.devCtx.Info().MultiprocessorCount)
	kname := "quant_mmq_linear_small"
	switch tile {
	case ptx.MMQTileLarge:
		kname = "quant_mmq_linear_large"
	case ptx.MMQTileTiny:
		kname = "quant_mmq_linear_tiny"
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantMMQ, kname)
	if err != nil {
		return err
	}

	kernelOutPtr := outPtr
	var partialBuf *Buffer
	if splitK > 1 {
		partialBuf, err = e.backend.newExecBufferOnStreamInContextLocked(
			deviceNum, shapes.Make(dtypes.Float32, int(splitK), int(M), int(N)), stream,
		)
		if err != nil {
			return err
		}
		defer func() { _ = partialBuf.finalizeOnStreamInContextLocked(stream) }()
		kernelOutPtr, err = partialBuf.devicePtrLocked()
		if err != nil {
			return err
		}
	}

	linSpec := ptx.QuantMMQLinearSpec{
		M:            M,
		K:            K,
		N:            N,
		WSRowBlk:     qSpec.WSRowBlk,
		WSColBlk:     qSpec.WSColBlk,
		WSNumColBlks: qSpec.WSNumColBlks,
		WZRowBlk:     qSpec.WZRowBlk,
		WZColBlk:     qSpec.WZColBlk,
		WZNumColBlks: qSpec.WZNumColBlks,
		WeightLayout: qSpec.WeightLayout,
		WDT:          qSpec.WDT,
		WSDT:         qSpec.WSDT,
		WZDT:         qSpec.WZDT,
		HasWZP:       qSpec.HasWZP,
		OutDT:        qSpec.OutDT,
		BiasDT:       qSpec.BiasDT,
		HasBias:      qSpec.HasBias,
		ActType:      qSpec.ActType,
		GridM:        gridM,
		GridN:        gridN,
	}

	ka := arena.GetKernelArgs()
	ka.PushUint64(uint64(xQsPtr))
	ka.PushUint64(uint64(xMetaPtr))
	ka.PushUint64(uint64(wPtr))
	ka.PushUint64(uint64(wScalePtr))
	ka.PushUint64(uint64(wZPPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(kernelOutPtr))
	arena.PushValue(ka, linSpec)
	err = e.backend.api.LaunchKernel(fn, gridM*gridN, splitK, 1, blockThreads, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	arena.PutKernelArgs(ka)
	if err != nil {
		return err
	}
	if splitK > 1 {
		return e.launchMMQSplitKReduceInContext(kernelOutPtr, biasPtr, outPtr, M, N, splitK, qSpec.OutDT, qSpec.BiasDT, qSpec.HasBias, qSpec.ActType, stream)
	}
	return nil
}

// execGGMLDP4AMMVQInContext quantizes float activations x[M, K] into Q8_1 blocks (40 bytes / 32 elems)
// and computes Y = x @ dequant(W)^T via hardware __dp4a without materializing [N, K] float weights.
func (e *Executable) execGGMLDP4AMMVQInContext(
	xPtr, wPtr, biasPtr, outScalePtr, outZPPtr, outPtr driver.DevicePtr,
	M, K uint64,
	outGrid uint32,
	spec ptx.QuantDenseSpec,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	const blockQ8_1Bytes = 40
	totalQ8Blocks := M * (K / 32)
	q8Buf, err := e.backend.newExecBufferOnStreamInContextLocked(
		deviceNum, shapes.Make(dtypes.Uint8, int(totalQ8Blocks*blockQ8_1Bytes)), stream,
	)
	if err != nil {
		return err
	}
	defer func() { _ = q8Buf.finalizeOnStreamInContextLocked(stream) }()

	q8Ptr, err := q8Buf.devicePtrLocked()
	if err != nil {
		return err
	}
	fnQuant, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, "quant_x_to_q8_1")
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(xPtr))
	ka.PushUint64(uint64(q8Ptr))
	ka.PushUint64(totalQ8Blocks)
	ka.PushUint32(spec.XDT)
	if err := e.backend.api.LaunchKernel(fnQuant, warpGridForOutputs(totalQ8Blocks), 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr()); err != nil {
		runtime.KeepAlive(ka)
		return err
	}
	runtime.KeepAlive(ka)

	fnMMVQ, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, "quant_dense_ggml_dp4a_q8_1")
	if err != nil {
		return err
	}
	ka.Reset()
	ka.PushUint64(uint64(q8Ptr))
	ka.PushUint64(uint64(wPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(outScalePtr))
	ka.PushUint64(uint64(outZPPtr))
	ka.PushUint64(uint64(outPtr))
	arena.PushValue(ka, spec)
	err = e.backend.api.LaunchKernel(fnMMVQ, outGrid, 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func ggmlMMVQM1Suffix(qt compute.GGMLQuantType, wPtr driver.DevicePtr, K uint64) (string, bool) {
	switch qt {
	case compute.GGMLQ4_K:
		if K%256 == 0 && uint64(wPtr)%16 == 0 {
			return "q4_k", true
		}
	case compute.GGMLQ6_K:
		if K%256 == 0 && uint64(wPtr)%2 == 0 {
			return "q6_k", true
		}
	case compute.GGMLQ8_0:
		if K%32 == 0 && uint64(wPtr)%2 == 0 {
			return "q8_0", true
		}
	case compute.GGMLQ4_0:
		if K%32 == 0 && uint64(wPtr)%2 == 0 {
			return "q4_0", true
		}
	case compute.GGMLQ4_1:
		if K%32 == 0 && uint64(wPtr)%4 == 0 {
			return "q4_1", true
		}
	}
	return "", false
}

// quantizeXToQ8_1M1 quantizes a single-row activation x[1, K] into a stream-ordered BlockQ8_1 buffer.
func (e *Executable) quantizeXToQ8_1M1(
	xPtr driver.DevicePtr,
	K uint64,
	xDT uint32,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (q8Ptr driver.DevicePtr, q8Buf *Buffer, err error) {
	const blockQ8_1Bytes = 40
	totalQ8Blocks := K / 32
	q8Buf, err = e.backend.newExecBufferOnStreamInContextLocked(
		deviceNum, shapes.Make(dtypes.Uint8, int(totalQ8Blocks*blockQ8_1Bytes)), stream,
	)
	if err != nil {
		return 0, nil, err
	}
	q8Ptr, err = q8Buf.devicePtrLocked()
	if err != nil {
		_ = q8Buf.finalizeOnStreamInContextLocked(stream)
		return 0, nil, err
	}
	fnQuant, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, "quant_x_to_q8_1")
	if err != nil {
		_ = q8Buf.finalizeOnStreamInContextLocked(stream)
		return 0, nil, err
	}
	ka := arena.GetKernelArgs()
	ka.PushUint64(uint64(xPtr))
	ka.PushUint64(uint64(q8Ptr))
	ka.PushUint64(totalQ8Blocks)
	ka.PushUint32(xDT)
	err = e.backend.api.LaunchKernel(fnQuant, warpGridForOutputs(totalQ8Blocks), 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	arena.PutKernelArgs(ka)
	if err != nil {
		_ = q8Buf.finalizeOnStreamInContextLocked(stream)
		return 0, nil, err
	}
	return q8Ptr, q8Buf, nil
}

// getOrQuantizeXQ8M1InContext returns an AoS BlockQ8_1 view of x[1, K] (K % 32 == 0, 40 bytes / 32 elems),
// reusing xQ8Cached when present and exporting newly quantized blocks via xQ8Produced when keepXAux is true
// so sibling M=1 projections (Q/K/V, gate/up) share a single quant_x_to_q8_1 launch.
func (e *Executable) getOrQuantizeXQ8M1InContext(
	xPtr driver.DevicePtr,
	K uint64,
	xDT uint32,
	xQ8Cached *Buffer,
	keepXAux bool,
	xQ8Produced **Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (q8Ptr driver.DevicePtr, q8Buf *Buffer, owned bool, err error) {
	const blockQ8_1Bytes uint64 = 40
	totalBytes := (K / 32) * blockQ8_1Bytes
	if xQ8Cached != nil && uint64(xQ8Cached.shape.ByteSize()) == totalBytes {
		ptr, ptrErr := xQ8Cached.devicePtrLocked()
		if ptrErr != nil {
			return 0, nil, false, ptrErr
		}
		return ptr, xQ8Cached, false, nil
	}
	q8Ptr, q8Buf, err = e.quantizeXToQ8_1M1(xPtr, K, xDT, deviceNum, stream)
	if err != nil {
		return 0, nil, false, err
	}
	if keepXAux && xQ8Produced != nil {
		*xQ8Produced = q8Buf
		return q8Ptr, q8Buf, false, nil
	}
	return q8Ptr, q8Buf, true, nil
}

func (e *Executable) quantizeXToQ8_1SoARows(
	xPtr driver.DevicePtr,
	M, K uint64,
	xDT uint32,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (qsPtr, dsPtr driver.DevicePtr, q8Buf *Buffer, err error) {
	totalElems := M * K
	totalQ8Blocks := totalElems / 32
	dsOff := (totalElems + 15) &^ 15
	totalBytes := dsOff + totalQ8Blocks*8
	q8Buf, err = e.backend.newExecBufferOnStreamInContextLocked(
		deviceNum, shapes.Make(dtypes.Uint8, int(totalBytes)), stream,
	)
	if err != nil {
		return 0, 0, nil, err
	}
	qsPtr, err = q8Buf.devicePtrLocked()
	if err != nil {
		_ = q8Buf.finalizeOnStreamInContextLocked(stream)
		return 0, 0, nil, err
	}
	dsPtr = qsPtr + driver.DevicePtr(dsOff)
	fnQuant, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, "quant_x_to_q8_1_soa_m1")
	if err != nil {
		_ = q8Buf.finalizeOnStreamInContextLocked(stream)
		return 0, 0, nil, err
	}
	ka := arena.GetKernelArgs()
	ka.PushUint64(uint64(xPtr))
	ka.PushUint64(uint64(qsPtr))
	ka.PushUint64(uint64(dsPtr))
	ka.PushUint64(totalQ8Blocks)
	ka.PushUint32(xDT)
	err = e.backend.api.LaunchKernel(fnQuant, warpGridForOutputs(totalQ8Blocks), 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	arena.PutKernelArgs(ka)
	if err != nil {
		_ = q8Buf.finalizeOnStreamInContextLocked(stream)
		return 0, 0, nil, err
	}
	return qsPtr, dsPtr, q8Buf, nil
}

func (e *Executable) getOrQuantizeXQ8_1SoARowsInContext(
	xPtr driver.DevicePtr,
	M, K uint64,
	xDT uint32,
	xQ8Cached *Buffer,
	keepXAux bool,
	xQ8Produced **Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (qsPtr, dsPtr driver.DevicePtr, q8Buf *Buffer, owned bool, err error) {
	totalElems := M * K
	totalQ8Blocks := totalElems / 32
	dsOff := (totalElems + 15) &^ 15
	totalBytes := dsOff + totalQ8Blocks*8
	if xQ8Cached != nil && uint64(xQ8Cached.shape.ByteSize()) == totalBytes {
		qsPtr, err = xQ8Cached.devicePtrLocked()
		if err != nil {
			return 0, 0, nil, false, err
		}
		return qsPtr, qsPtr + driver.DevicePtr(dsOff), xQ8Cached, false, nil
	}
	qsPtr, dsPtr, q8Buf, err = e.quantizeXToQ8_1SoARows(xPtr, M, K, xDT, deviceNum, stream)
	if err != nil {
		return 0, 0, nil, false, err
	}
	if keepXAux && xQ8Produced != nil {
		*xQ8Produced = q8Buf
		return qsPtr, dsPtr, q8Buf, false, nil
	}
	return qsPtr, dsPtr, q8Buf, true, nil
}

func (e *Executable) getOrQuantizeXQ8_1SoAM1InContext(
	xPtr driver.DevicePtr,
	K uint64,
	xDT uint32,
	xQ8Cached *Buffer,
	keepXAux bool,
	xQ8Produced **Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (qsPtr, dsPtr driver.DevicePtr, q8Buf *Buffer, owned bool, err error) {
	return e.getOrQuantizeXQ8_1SoARowsInContext(xPtr, 1, K, xDT, xQ8Cached, keepXAux, xQ8Produced, deviceNum, stream)
}

func (e *Executable) execGGMLMMVQM1InContext(
	suffix string,
	xPtr, wPtr, biasPtr, outPtr driver.DevicePtr,
	K, N, wBytesPerRow uint64,
	xDT, outDT, biasDT, hasBias, actType uint32,
	xQ8Cached *Buffer,
	keepXAux bool,
	xQ8Produced **Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	// High-bandwidth 128-bit SoA Q4_K path: quantize x once into 16-byte aligned global
	// SoA (x_qs[K], x_ds[K/32]) (or reuse fused LayerNorm->Q8_1 buffer) and use
	// single-instruction uint4 hdr / uint4 qs / uint4 x_qs / float4 x_ds loads.
	if suffix == "q4_k" && !(N <= 4096 && K >= 2048) {
		qsPtr, dsPtr, q8Buf, qOwned, err := e.getOrQuantizeXQ8_1SoAM1InContext(xPtr, K, xDT, xQ8Cached, keepXAux, xQ8Produced, deviceNum, stream)
		if err != nil {
			return err
		}
		if qOwned {
			defer func() { _ = q8Buf.finalizeOnStreamInContextLocked(stream) }()
		}
		sms := uint64(max(e.backend.devCtx.Info().MultiprocessorCount, 32))
		kname := "quant_mmvq_m1_soa_q4_k"
		grid := warpGridForOutputs((N + 1) / 2)
		if N <= sms*64 && K <= 8192 {
			kname = "quant_mmvq_m1_soa_1row_q4_k"
			grid = warpGridForOutputs(N)
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, kname)
		if err != nil {
			return err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(qsPtr))
		ka.PushUint64(uint64(dsPtr))
		ka.PushUint64(uint64(wPtr))
		ka.PushUint64(uint64(biasPtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(K)
		ka.PushUint64(N)
		ka.PushUint64(wBytesPerRow)
		ka.PushUint32(outDT)
		ka.PushUint32(biasDT)
		ka.PushUint32(hasBias)
		ka.PushUint32(actType)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	q8Ptr, q8Buf, qOwned, err := e.getOrQuantizeXQ8M1InContext(xPtr, K, xDT, xQ8Cached, keepXAux, xQ8Produced, deviceNum, stream)
	if err != nil {
		return err
	}
	if qOwned {
		defer func() { _ = q8Buf.finalizeOnStreamInContextLocked(stream) }()
	}

	kname := "quant_mmvq_m1_" + suffix
	grid := warpGridForOutputs(N)
	if suffix == "q4_k" {
		grid = warpGridForOutputs((N + 1) / 2)
	}
	// For moderate-N, large-K projections (e.g. ffn_down N=2560 K=9216, attn_o/deltanet_out N=2560 K=4096),
	// 1 warp/row under-populates high-SM GPUs; 4 warps/row (1 CTA/row) raises occupancy 4x with zero scratch.
	if N <= 4096 && K >= 2048 {
		kname = "quant_mmvq_m1_row4_" + suffix
		grid = cappedGrid(N)
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, kname)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(q8Ptr))
	ka.PushUint64(uint64(wPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(K)
	ka.PushUint64(N)
	ka.PushUint64(wBytesPerRow)
	ka.PushUint32(outDT)
	ka.PushUint32(biasDT)
	ka.PushUint32(hasBias)
	ka.PushUint32(actType)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execGGMLMMVQM1GatedInContext(
	suffix string,
	xPtr, wPtr, outPtr driver.DevicePtr,
	K, halfDim, wBytesPerRow uint64,
	xDT, outDT, actType uint32,
	xQ8Cached *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	if suffix == "q4_k" {
		qsPtr, dsPtr, q8Buf, qOwned, err := e.getOrQuantizeXQ8_1SoAM1InContext(xPtr, K, xDT, xQ8Cached, false, nil, deviceNum, stream)
		if err != nil {
			return err
		}
		if qOwned {
			defer func() { _ = q8Buf.finalizeOnStreamInContextLocked(stream) }()
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, "quant_mmvq_m1_soa_gated_q4_k")
		if err != nil {
			return err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(qsPtr))
		ka.PushUint64(uint64(dsPtr))
		ka.PushUint64(uint64(wPtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(K)
		ka.PushUint64(halfDim)
		ka.PushUint64(wBytesPerRow)
		ka.PushUint32(outDT)
		ka.PushUint32(actType)
		err = e.backend.api.LaunchKernel(fn, warpGridForOutputs(halfDim), 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	q8Ptr, q8Buf, err := e.quantizeXToQ8_1M1(xPtr, K, xDT, deviceNum, stream)
	if err != nil {
		return err
	}
	defer func() { _ = q8Buf.finalizeOnStreamInContextLocked(stream) }()

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, "quant_mmvq_m1_gated_"+suffix)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(q8Ptr))
	ka.PushUint64(uint64(wPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(K)
	ka.PushUint64(halfDim)
	ka.PushUint64(wBytesPerRow)
	ka.PushUint32(outDT)
	ka.PushUint32(actType)
	err = e.backend.api.LaunchKernel(fn, warpGridForOutputs(halfDim), 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execGGMLMMVQM1MultiInContext(
	suffix string,
	xPtr, wPtr driver.DevicePtr,
	mo ptx.QuantMMVQMultiOut,
	K, totalOut, wBytesPerRow uint64,
	xDT, outDT uint32,
	xQ8Cached *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	if suffix == "q4_k" {
		qsPtr, dsPtr, q8Buf, qOwned, err := e.getOrQuantizeXQ8_1SoAM1InContext(xPtr, K, xDT, xQ8Cached, false, nil, deviceNum, stream)
		if err != nil {
			return err
		}
		if qOwned {
			defer func() { _ = q8Buf.finalizeOnStreamInContextLocked(stream) }()
		}
		sms := uint64(max(e.backend.devCtx.Info().MultiprocessorCount, 32))
		kname := "quant_mmvq_m1_soa_multi_q4_k"
		grid := warpGridForOutputs((totalOut + 1) / 2)
		if totalOut <= sms*64 && K <= 8192 {
			kname = "quant_mmvq_m1_soa_multi_1row_q4_k"
			grid = warpGridForOutputs(totalOut)
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, kname)
		if err != nil {
			return err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(qsPtr))
		ka.PushUint64(uint64(dsPtr))
		ka.PushUint64(uint64(wPtr))
		arena.PushValue(ka, mo)
		ka.PushUint64(K)
		ka.PushUint64(totalOut)
		ka.PushUint64(wBytesPerRow)
		ka.PushUint32(outDT)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	q8Ptr, q8Buf, err := e.quantizeXToQ8_1M1(xPtr, K, xDT, deviceNum, stream)
	if err != nil {
		return err
	}
	defer func() { _ = q8Buf.finalizeOnStreamInContextLocked(stream) }()

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, "quant_mmvq_m1_multi_"+suffix)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(q8Ptr))
	ka.PushUint64(uint64(wPtr))
	arena.PushValue(ka, mo)
	ka.PushUint64(K)
	ka.PushUint64(totalOut)
	ka.PushUint64(wBytesPerRow)
	ka.PushUint32(outDT)
	grid := warpGridForOutputs(totalOut)
	if suffix == "q4_k" {
		grid = warpGridForOutputs((totalOut + 1) / 2)
	}
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

// execGGMLDequantGemmInContext dequantizes a GGML weight matrix W[N, K] into a stream-ordered
// temporary float buffer and multiplies X[M, K] @ W^T via cuBLAS Tensor Cores, followed by the
// fused bias+activation epilogue when needed.
func (e *Executable) execGGMLDequantGemmInContext(
	p fusedQuantizedDenseParams,
	xBuf, wBuf *Buffer,
	inBufs []*Buffer,
	out *Buffer,
	xBF16Cached *Buffer,
	keepXBF16 bool,
	xBF16Produced **Buffer,
	M, K, N uint64,
	vpb, bpb uint32,
	wBytesPerRow uint64,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	var temps []*Buffer
	defer func() { e.freeTempsInContext(temps, stream) }()

	dt := xBuf.shape.DType
	workDT := dt
	nativeBF16 := e.backend.devCtx.Info().SupportsNativeBF16()
	if workDT == dtypes.BFloat16 && !nativeBF16 {
		workDT = dtypes.Float32
	}
	// On Ampere+ GPUs (cc >= 80) when tf32 fast math is enabled, run large-batch (M >= 32)
	// GGML matmuls with Float32 activations via BF16 Tensor Cores accumulating directly into
	// Float32 (or BFloat16 for fused merged intermediates) output.
	useBF16TensorCore := dt == dtypes.Float32 &&
		(out.shape.DType == dtypes.Float32 || out.shape.DType == dtypes.BFloat16) &&
		M >= 32 && e.backend.cfg.tf32 && nativeBF16
	if useBF16TensorCore {
		workDT = dtypes.BFloat16
	}
	workDTCode, err := mustQuantDTypeCode("FusedQuantizedDense(ggml-dequant)", workDT)
	if err != nil {
		return err
	}

	wDeq, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(workDT, int(N), int(K)), stream)
	if err != nil {
		return err
	}
	temps = append(temps, wDeq)

	wPtr, err := wBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	wDeqPtr, err := wDeq.devicePtrLocked()
	if err != nil {
		return err
	}
	var vecDeqKernel string
	if K%8 == 0 && K%uint64(vpb) == 0 && (vpb == 32 || vpb == 256) && uint64(wDeqPtr)%16 == 0 {
		switch workDT {
		case dtypes.BFloat16:
			vecDeqKernel = "quant_dequant_ggml_vec_bf16"
		case dtypes.Float16:
			vecDeqKernel = "quant_dequant_ggml_vec_f16"
		case dtypes.Float32:
			vecDeqKernel = "quant_dequant_ggml_vec_f32"
		}
	}
	if vecDeqKernel != "" {
		fnDeq, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, vecDeqKernel)
		if err != nil {
			return err
		}
		totalVecs := (N * K) / 8
		ka := arena.GetKernelArgs()
		ka.PushUint64(uint64(wPtr))
		ka.PushUint64(uint64(wDeqPtr))
		ka.PushUint64(N)
		ka.PushUint64(K)
		ka.PushUint64(wBytesPerRow)
		ka.PushUint32(uint32(p.wGGMLType))
		ka.PushUint32(vpb)
		ka.PushUint32(bpb)
		err = e.backend.api.LaunchKernel(fnDeq, ptx.Grid1D(totalVecs, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		arena.PutKernelArgs(ka)
		if err != nil {
			return err
		}
	} else {
		fnDeq, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, "quant_dequant_ggml_to_float")
		if err != nil {
			return err
		}
		totalBlocks := N * (K / uint64(vpb))
		ka := arena.GetKernelArgs()
		ka.PushUint64(uint64(wPtr))
		ka.PushUint64(uint64(wDeqPtr))
		ka.PushUint64(N)
		ka.PushUint64(K)
		ka.PushUint64(wBytesPerRow)
		ka.PushUint32(uint32(p.wGGMLType))
		ka.PushUint32(vpb)
		ka.PushUint32(bpb)
		ka.PushUint32(workDTCode)
		err = e.backend.api.LaunchKernel(fnDeq, warpGridForOutputs(totalBlocks), 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		arena.PutKernelArgs(ka)
		if err != nil {
			return err
		}
	}

	aBuf := xBuf
	cBuf := out
	if workDT != dt {
		if workDT == dtypes.BFloat16 && xBF16Cached != nil {
			aBuf = xBF16Cached
		} else {
			aBuf, err = e.convertTempInContext(xBuf, workDT, deviceNum, stream)
			if err != nil {
				return err
			}
			if workDT == dtypes.BFloat16 && keepXBF16 && xBF16Produced != nil {
				*xBF16Produced = aBuf
			} else {
				temps = append(temps, aBuf)
			}
		}
		if !useBF16TensorCore {
			cShape := out.shape.Clone()
			cShape.DType = workDT
			cBuf, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, cShape, stream)
			if err != nil {
				return err
			}
			temps = append(temps, cBuf)
		}
	}

	var biasBuf *Buffer
	if p.biasIdx >= 0 {
		biasBuf = inBufs[p.biasIdx]
	}

	// Fast path: fuse GEMM + bias + ReLU/GELU(approx) in a single cuBLASLt Tensor Core call.
	if cBuf == out && (biasBuf != nil || p.activation.Type != compute.ActivationNone) {
		handled, err := e.tryExecCuBLASLtGemmEpilogueInContext(
			aBuf, wDeq, out, biasBuf, nil,
			int(M), int(N), int(K),
			false, true,
			dtypes.Float32, p.activation.Type,
			stream,
		)
		if err != nil {
			return err
		}
		if handled {
			return nil
		}
	}

	if err := e.execCuBLASGemmInContext(aBuf, wDeq, cBuf, 1, int(M), int(N), int(K), false, true, dtypes.Float32, stream); err != nil {
		return err
	}
	if cBuf != out {
		if err := e.execConvertDTypeInContext(cBuf, out, stream); err != nil {
			return err
		}
	}

	if biasBuf != nil || p.activation.Type != compute.ActivationNone {
		return e.launchConvBiasActInContext(out, biasBuf, nil, int(M), int(N), p.activation.Type, 0.3, stream)
	}
	return nil
}

func (e *Executable) execFusedQuantizedDenseVJPInContext(
	node *irNode,
	inBufs []*Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) ([]*Buffer, error) {
	p := node.data.(fusedQuantizedDenseVJPParams)
	wBuf := inBufs[0]
	dOutBuf := inBufs[p.dOutIdx]

	batchDims := dOutBuf.shape.Dimensions[:dOutBuf.shape.Rank()-1]
	dxDims := append(slices.Clone(batchDims), p.info.K)
	dxShape := shapes.Make(dOutBuf.shape.DType, dxDims...)

	dxBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, dxShape, stream)
	if err != nil {
		return nil, err
	}
	outBufs := []*Buffer{dxBuf}
	cleanupOuts := func() {
		for _, ob := range outBufs {
			_ = ob.finalizeOnStreamInContextLocked(stream)
		}
	}
	var dBiasBuf *Buffer
	if p.biasIdx >= 0 {
		dBiasBuf, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, inBufs[p.biasIdx].shape, stream)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		outBufs = append(outBufs, dBiasBuf)
	}

	var temps []*Buffer
	defer func() { e.freeTempsInContext(temps, stream) }()

	K := uint64(p.info.K)
	N := uint64(p.info.N)
	M := uint64(dOutBuf.shape.Size()) / N

	// Step 1: dZ = dOutput * act'(y) (reusing fused_act_vjp_<dtype> from ModuleFused).
	dZBuf := dOutBuf
	if p.activation.Type != compute.ActivationNone && !dOutBuf.shape.IsZeroSize() {
		yBuf := inBufs[p.yIdx]
		dZBuf, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, dOutBuf.shape, stream)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		temps = append(temps, dZBuf)
		yPtr, err := yBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		dOutPtr, err := dOutBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		dZPtr, err := dZBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		suffix, ok := ptx.DTypeSuffix(dOutBuf.shape.DType)
		if !ok {
			cleanupOuts()
			return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedQuantizedDenseVJP dtype %s", BackendName, dOutBuf.shape.DType)
		}
		fnAct, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_act_vjp_"+suffix)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		ka := arena.GetKernelArgs()
		total := uint64(dOutBuf.shape.Size())
		ka.PushUint64(uint64(yPtr))
		ka.PushUint64(uint64(dOutPtr))
		ka.PushUint64(uint64(dZPtr))
		ka.PushUint64(total)
		ka.PushUint32(uint32(p.activation.Type))
		ka.PushUint32(1) // use_y = 1
		err = e.backend.api.LaunchKernel(fnAct, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		arena.PutKernelArgs(ka)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
	}

	// Step 2: dx[M, K] = dZ[M, N] @ dequant(W)^T without materializing float weights.
	if !dxBuf.shape.IsZeroSize() {
		dZPtr, err := dZBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		wPtr, err := wBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		dxPtr, err := dxBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		logicalWDType := wBuf.shape.DType
		if p.wPackedDType != dtypes.InvalidDType {
			logicalWDType = p.wPackedDType
		}
		wDT, err := mustQuantDTypeCode("FusedQuantizedDenseVJP(w)", logicalWDType)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		outDT, err := mustQuantDTypeCode("FusedQuantizedDenseVJP(dx)", dxBuf.shape.DType)
		if err != nil {
			cleanupOuts()
			return nil, err
		}

		spec := ptx.QuantDenseSpec{
			M:            M,
			K:            K,
			N:            N,
			WSRowBlk:     uint64(max(1, p.info.WeightScaleLayout.RowBlockSize)),
			WSColBlk:     uint64(max(1, p.info.WeightScaleLayout.ColBlockSize)),
			WSNumColBlks: uint64(max(1, p.info.WeightScaleLayout.NumColBlocks)),
			WZRowBlk:     uint64(max(1, p.info.WeightZeroPointLayout.RowBlockSize)),
			WZColBlk:     uint64(max(1, p.info.WeightZeroPointLayout.ColBlockSize)),
			WZNumColBlks: uint64(max(1, p.info.WeightZeroPointLayout.NumColBlocks)),
			Scheme:       uint32(p.wScheme),
			WeightLayout: uint32(p.weightLayout),
			WDT:          wDT,
			OutDT:        outDT,
		}
		grid := warpGridForOutputs(M * K)

		if p.wScheme == compute.QuantGGML {
			spec.GGMLWType = uint32(p.wGGMLType)
			spec.VPB = uint32(p.wGGMLType.ValuesPerBlock())
			spec.BPBW = uint32(p.wGGMLType.BytesPerBlock())
			spec.WBytesPerRow = uint64(wBuf.shape.Dimensions[1])
			if wBuf.storage.repackFmt != repackNone {
				unpacked, uErr := e.unpackRepackedGGMLTempInContext(wBuf, N, K, spec.WBytesPerRow, deviceNum, stream)
				if uErr != nil {
					cleanupOuts()
					return nil, uErr
				}
				temps = append(temps, unpacked)
				wPtr, err = unpacked.devicePtrLocked()
				if err != nil {
					cleanupOuts()
					return nil, err
				}
			}

			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, "quant_dense_vjp_ggml")
			if err != nil {
				cleanupOuts()
				return nil, err
			}
			ka := arena.GetKernelArgs()
			ka.PushUint64(uint64(dZPtr))
			ka.PushUint64(uint64(wPtr))
			ka.PushUint64(uint64(dxPtr))
			arena.PushValue(ka, spec)
			err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			arena.PutKernelArgs(ka)
			if err != nil {
				cleanupOuts()
				return nil, err
			}
		} else {
			var wScalePtr, wZPPtr driver.DevicePtr
			if p.wScaleIdx >= 0 {
				buf := inBufs[p.wScaleIdx]
				wScalePtr, err = buf.devicePtrLocked()
				if err != nil {
					cleanupOuts()
					return nil, err
				}
				spec.WSDT, err = mustQuantDTypeCode("FusedQuantizedDenseVJP(wScale)", buf.shape.DType)
				if err != nil {
					cleanupOuts()
					return nil, err
				}
			}
			if p.wZPIdx >= 0 {
				buf := inBufs[p.wZPIdx]
				wZPPtr, err = buf.devicePtrLocked()
				if err != nil {
					cleanupOuts()
					return nil, err
				}
				spec.WZDT, err = mustQuantDTypeCode("FusedQuantizedDenseVJP(wZP)", buf.shape.DType)
				if err != nil {
					cleanupOuts()
					return nil, err
				}
				spec.HasWZP = 1
			}
			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuant, "quant_dense_vjp_linear_nf4")
			if err != nil {
				cleanupOuts()
				return nil, err
			}
			ka := arena.GetKernelArgs()
			ka.PushUint64(uint64(dZPtr))
			ka.PushUint64(uint64(wPtr))
			ka.PushUint64(uint64(wScalePtr))
			ka.PushUint64(uint64(wZPPtr))
			ka.PushUint64(uint64(dxPtr))
			arena.PushValue(ka, spec)
			err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			arena.PutKernelArgs(ka)
			if err != nil {
				cleanupOuts()
				return nil, err
			}
		}
	}

	// Step 3: dBias[N] = sum_{m=0..M-1} dZ[m, n] (reusing fused_sum_rows_<dtype> from ModuleFused).
	if dBiasBuf != nil && !dBiasBuf.shape.IsZeroSize() {
		dZPtr, err := dZBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		dBiasPtr, err := dBiasBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		suffix, ok := ptx.DTypeSuffix(dBiasBuf.shape.DType)
		if !ok {
			cleanupOuts()
			return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedQuantizedDenseVJP bias dtype %s", BackendName, dBiasBuf.shape.DType)
		}
		fnSum, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_sum_rows_"+suffix)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		ka := arena.GetKernelArgs()
		ka.PushUint64(uint64(dZPtr))
		ka.PushUint64(uint64(dBiasPtr))
		ka.PushUint64(M)
		ka.PushUint64(N)
		err = e.backend.api.LaunchKernel(fnSum, cappedGrid(N), 1, 1, 256, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		arena.PutKernelArgs(ka)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
	}
	return outBufs, nil
}
