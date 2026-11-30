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

func (e *Executable) execFusedQuantizedDenseInContext(node *irNode, inBufs []*Buffer, out *Buffer, stream driver.Stream) error {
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

	dxBuf, err := e.backend.newDeviceBufferLocked(deviceNum, dxShape)
	if err != nil {
		return nil, err
	}
	outBufs := []*Buffer{dxBuf}
	cleanupOuts := func() {
		for _, ob := range outBufs {
			_ = ob.finalizeLocked()
		}
	}
	var dBiasBuf *Buffer
	if p.biasIdx >= 0 {
		dBiasBuf, err = e.backend.newDeviceBufferLocked(deviceNum, inBufs[p.biasIdx].shape)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		outBufs = append(outBufs, dBiasBuf)
	}

	var temps []*Buffer
	defer func() {
		if len(temps) > 0 {
			_ = e.backend.api.StreamSynchronize(stream)
			for _, t := range temps {
				_ = t.finalizeLocked()
			}
		}
	}()

	K := uint64(p.info.K)
	N := uint64(p.info.N)
	M := uint64(dOutBuf.shape.Size()) / N

	// Step 1: dZ = dOutput * act'(y) (reusing fused_act_vjp_<dtype> from ModuleFused).
	dZBuf := dOutBuf
	if p.activation.Type != compute.ActivationNone && !dOutBuf.shape.IsZeroSize() {
		yBuf := inBufs[p.yIdx]
		dZBuf, err = e.backend.newDeviceBufferLocked(deviceNum, dOutBuf.shape)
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
