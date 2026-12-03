// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"runtime"
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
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
	out *Buffer,
	xBF16Cached *Buffer,
	keepXBF16 bool,
	xBF16Produced **Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	if out.shape.IsZeroSize() {
		return nil
	}
	p := node.data.(fusedQuantizedDenseParams)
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
	wDT, err := mustQuantDTypeCode("FusedQuantizedDense(w)", wBuf.shape.DType)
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

		// Prefill / batching fast path (M >= 16): dequantize W once into a temporary stream-ordered
		// [N, K] buffer and run cuBLAS Tensor Core GEMM + fused bias/activation epilogue instead of
		// reading and dequantizing W M separate times.
		xDTVal := xBuf.shape.DType
		outDTVal := out.shape.DType
		biasMatchesOut := p.biasIdx < 0 || inBufs[p.biasIdx].shape.DType == outDTVal
		if !p.xHasQuant && !p.outHasQuant && M >= 16 && biasMatchesOut &&
			p.activation.Type != compute.ActivationSwiGLU &&
			(xDTVal == dtypes.Float32 || xDTVal == dtypes.Float16 || xDTVal == dtypes.BFloat16) &&
			(xDTVal == outDTVal || (xDTVal == dtypes.Float32 && outDTVal == dtypes.BFloat16 && e.backend.devCtx.Info().SupportsNativeBF16())) {
			return e.execGGMLDequantGemmInContext(p, xBuf, wBuf, inBufs, out, xBF16Cached, keepXBF16, xBF16Produced, M, K, N, spec.VPB, spec.BPBW, spec.WBytesPerRow, deviceNum, stream)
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

	// Path 3: QuantLinear & QuantNF4 with floating-point X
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
			aBuf, wDeq, out, biasBuf,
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

	if p.biasIdx >= 0 || p.activation.Type != compute.ActivationNone {
		suffix, ok := ptx.DTypeSuffix(out.shape.DType)
		if !ok {
			return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedQuantizedDense epilogue dtype %s", BackendName, out.shape.DType)
		}
		outPtr, err := out.devicePtrLocked()
		if err != nil {
			return err
		}
		var biasPtr driver.DevicePtr
		var hasBias uint32
		if p.biasIdx >= 0 {
			biasPtr, err = inBufs[p.biasIdx].devicePtrLocked()
			if err != nil {
				return err
			}
			hasBias = 1
		}
		fnEpi, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_bias_act_"+suffix)
		if err != nil {
			return err
		}
		kaEpi := arena.GetKernelArgs()
		defer arena.PutKernelArgs(kaEpi)
		kaEpi.PushUint64(uint64(outPtr))
		kaEpi.PushUint64(uint64(biasPtr))
		kaEpi.PushUint64(M)
		kaEpi.PushUint64(N)
		kaEpi.PushUint32(hasBias)
		kaEpi.PushUint32(uint32(p.activation.Type))
		err = e.backend.api.LaunchKernel(fnEpi, ptx.Grid1D(M*N, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, kaEpi.ParamsPtr())
		runtime.KeepAlive(kaEpi)
		return err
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
		wDT, err := mustQuantDTypeCode("FusedQuantizedDenseVJP(w)", wBuf.shape.DType)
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
