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
	"github.com/pkg/errors"
)

// ggmlRepackFormat identifies the Ampere+ (sm_80+) 16x256 macro-tile Tensor-Core repacked
// layout stored in a bufferStorage. Repacked buffers have the exact same byte size as native
// GGML row-major buffers (zero extra VRAM) and are shared by both prefill MMQ and M=1 MMVQ.
type ggmlRepackFormat uint8

const (
	repackNone ggmlRepackFormat = iota
	repackQ4K
	repackQ5K
	repackQ8_0
	repackQ4_0
)

func ggmlTypeToRepackFormat(qt compute.GGMLQuantType) (ggmlRepackFormat, string, bool) {
	switch qt {
	case compute.GGMLQ4_K:
		return repackQ4K, "q4_k", true
	case compute.GGMLQ5_K:
		return repackQ5K, "q5_k", true
	case compute.GGMLQ8_0:
		return repackQ8_0, "q8_0", true
	case compute.GGMLQ4_0:
		return repackQ4_0, "q4_0", true
	default:
		return repackNone, "", false
	}
}

func repackFormatSuffix(f ggmlRepackFormat) (string, bool) {
	switch f {
	case repackQ4K:
		return "q4_k", true
	case repackQ5K:
		return "q5_k", true
	case repackQ8_0:
		return "q8_0", true
	case repackQ4_0:
		return "q4_0", true
	default:
		return "", false
	}
}

func canRepackGGML(qt compute.GGMLQuantType, N, K int) bool {
	if _, _, ok := ggmlTypeToRepackFormat(qt); !ok {
		return false
	}
	return N >= 16 && N%16 == 0 && K >= 256 && K%256 == 0
}

func (b *Backend) launchRepackGGMLInContext(
	rfmt ggmlRepackFormat,
	srcPtr, dstPtr driver.DevicePtr,
	N, K, wBytesPerRow uint64,
	stream driver.Stream,
) error {
	suffix, ok := repackFormatSuffix(rfmt)
	if !ok {
		return errors.Errorf("backend %q: unsupported repack format %d", BackendName, rfmt)
	}
	fn, err := b.ptxReg.GetFunctionInContext(ptx.ModuleQuantRepack, "quant_repack_ggml_"+suffix)
	if err != nil {
		return err
	}
	totalTiles := (N >> 4) * (K >> 8)
	const warpsPerBlock uint64 = 4
	grid := cappedGrid((totalTiles + warpsPerBlock - 1) / warpsPerBlock)
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(srcPtr))
	ka.PushUint64(uint64(dstPtr))
	ka.PushUint64(N)
	ka.PushUint64(K)
	ka.PushUint64(wBytesPerRow)
	err = b.api.LaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (b *Backend) launchUnpackGGMLInContext(
	rfmt ggmlRepackFormat,
	srcPtr, dstPtr driver.DevicePtr,
	N, K, wBytesPerRow uint64,
	stream driver.Stream,
) error {
	suffix, ok := repackFormatSuffix(rfmt)
	if !ok {
		return errors.Errorf("backend %q: unsupported unpack format %d", BackendName, rfmt)
	}
	fn, err := b.ptxReg.GetFunctionInContext(ptx.ModuleQuantRepack, "quant_unpack_ggml_"+suffix)
	if err != nil {
		return err
	}
	totalTiles := (N >> 4) * (K >> 8)
	const warpsPerBlock uint64 = 4
	grid := cappedGrid((totalTiles + warpsPerBlock - 1) / warpsPerBlock)
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(srcPtr))
	ka.PushUint64(uint64(dstPtr))
	ka.PushUint64(N)
	ka.PushUint64(K)
	ka.PushUint64(wBytesPerRow)
	err = b.api.LaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

// unpackRepackedGGMLTempInContext materializes a temporary native-layout GGML buffer from a
// repacked buffer. Only hit as a defensive fallback if a previously repacked SharedConstant is
// later consumed by a native-only op (e.g., QuantizedGather, QuantizedMatmul=false, or VJP).
func (e *Executable) unpackRepackedGGMLTempInContext(
	wBuf *Buffer,
	N, K, wBytesPerRow uint64,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (*Buffer, error) {
	rfmt := wBuf.storage.repackFmt
	srcPtr, err := wBuf.devicePtrLocked()
	if err != nil {
		return nil, err
	}
	nativeBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, wBuf.shape, stream)
	if err != nil {
		return nil, err
	}
	dstPtr, err := nativeBuf.devicePtrLocked()
	if err != nil {
		_ = nativeBuf.finalizeOnStreamInContextLocked(stream)
		return nil, err
	}
	if err := e.backend.launchUnpackGGMLInContext(rfmt, srcPtr, dstPtr, N, K, wBytesPerRow, stream); err != nil {
		_ = nativeBuf.finalizeOnStreamInContextLocked(stream)
		return nil, err
	}
	return nativeBuf, nil
}

// prepareRepackedGGMLWeightsLocked repacks eligible donated standalone GGML constant weights
// in-place into the 16x256 Tensor-Core layout (zero net extra VRAM). Non-donated constants
// (donate=false), Parameter weights, and constants also consumed by QuantizedGather,
// FusedQuantizedDenseVJP, or QuantizedMatmul=false remain in native layout untouched.
func (b *Backend) prepareRepackedGGMLWeightsLocked(cf *compiledFunc, deviceNum compute.DeviceNum) error {
	if !b.devCtx.Info().SupportsInt8TensorCore() {
		return nil
	}
	// Step 1: Identify shared constants that have any non-repackable consumer in this function
	// (e.g. tied token_embd used by QuantizedGather, or QuantizedMatmul=false, or VJP, or other ops).
	ineligible := make(map[*sharedConstData]bool)
	type repackCandidate struct {
		nodeID       int
		sc           *sharedConstData
		rfmt         ggmlRepackFormat
		N, K         int
		wBytesPerRow int
	}
	var candidates []repackCandidate

	for id, node := range cf.nodes {
		if !cf.live[id] {
			continue
		}
		if _, skipped := cf.multiDenseSkipped[id]; skipped {
			continue
		}
		if _, isGD := cf.fusedGatedDense[id]; isGD {
			// Merged weights are built directly in repacked layout by prepareMergedWeightsLocked;
			// leave source constants untouched in case another op references them.
			continue
		}
		if _, isMD := cf.fusedMultiDense[id]; isMD {
			continue
		}
		if node.opType == compute.OpTypeFusedQuantizedDense && len(node.inputs) >= 2 {
			p, ok := node.data.(fusedQuantizedDenseParams)
			wNode := node.inputs[1]
			if ok && wNode.sharedConst != nil &&
				p.wScheme == compute.QuantGGML && p.quantizedMatmul &&
				!p.xHasQuant && !p.outHasQuant &&
				p.activation.Type != compute.ActivationSwiGLU &&
				canRepackGGML(p.wGGMLType, p.info.N, p.info.K) {
				// Mark any non-weight inputs (e.g. bias) as ineligible if they are sharedConsts.
				for i, in := range node.inputs {
					if i != 1 && in != nil && in.sharedConst != nil {
						ineligible[in.sharedConst] = true
					}
				}
				if wNode.sharedConst.donated {
					rfmt, _, _ := ggmlTypeToRepackFormat(p.wGGMLType)
					wBytesPerRow := p.info.K / p.wGGMLType.ValuesPerBlock() * p.wGGMLType.BytesPerBlock()
					if wNode.shape.Rank() >= 2 {
						wBytesPerRow = wNode.shape.Dimensions[1]
					}
					candidates = append(candidates, repackCandidate{
						nodeID:       wNode.id,
						sc:           wNode.sharedConst,
						rfmt:         rfmt,
						N:            p.info.N,
						K:            p.info.K,
						wBytesPerRow: wBytesPerRow,
					})
				}
				continue
			}
		}
		// Any other live op referencing a sharedConst marks it ineligible for in-place repacking.
		for _, in := range node.inputs {
			if in != nil && in.sharedConst != nil {
				ineligible[in.sharedConst] = true
			}
		}
	}

	if len(candidates) == 0 {
		return nil
	}

	// Track which sharedConstDatas were already repacked in this pass (one sc may have multiple
	// irNode aliases in the same function).
	for _, c := range candidates {
		if ineligible[c.sc] {
			continue
		}
		if err := c.sc.repackGGMLInPlaceLocked(c.rfmt, c.N, c.K, c.wBytesPerRow, deviceNum); err != nil {
			return err
		}
		// Refresh cf.constBufs[c.nodeID] to alias the newly repacked sc.buf.
		newAlias, err := c.sc.aliasBufferLocked(deviceNum)
		if err != nil {
			return err
		}
		if old := cf.constBufs[c.nodeID]; old != nil {
			_ = old.finalizeLocked()
		}
		cf.constBufs[c.nodeID] = newAlias
	}
	return nil
}

// execGGMLRepackedMMQInContext executes zero-smem_B Ampere+ Tensor Core MMQ on 16x256 repacked
// GGML weights (Q4_K, Q5_K, Q8_0, Q4_0) for M >= 2.
func (e *Executable) execGGMLRepackedMMQInContext(
	p fusedQuantizedDenseParams,
	xBuf *Buffer,
	wBuf *Buffer,
	wPtr, biasPtr, outPtr driver.DevicePtr,
	qSpec ptx.QuantDenseSpec,
	xQ8Cached *Buffer,
	keepXAux bool,
	xQ8Produced **Buffer,
	M, K, N uint64,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	rfmt := wBuf.storage.repackFmt
	fmtSuffix, ok := repackFormatSuffix(rfmt)
	if !ok {
		return errors.Errorf("backend %q: unexpected repack format %d", BackendName, rfmt)
	}
	sms := uint32(max(e.backend.devCtx.Info().MultiprocessorCount, 32))

	var tileSuffix string
	var bm, bn, blockThreads uint32
	switch {
	case M <= 16:
		tileSuffix, bm, bn, blockThreads = "tiny", 16, 64, 128
	case M <= 64 || N <= 64:
		tileSuffix, bm, bn, blockThreads = "small", 64, 64, 128
	default:
		// Prefer 128x128 ("xl", 16 warps, 4x X & 4x W reuse) when grid saturates SMs;
		// otherwise 64x128 ("med", 8 warps) or 64x64 ("small", 4 warps).
		xlCTAs := uint32((M+127)/128) * uint32((N+127)/128)
		medCTAs := uint32((M+63)/64) * uint32((N+127)/128)
		xlPadWasteOK := M >= 512 || M%128 == 0 || M%128 > 64
		switch {
		case M >= 128 && N >= 128 && xlCTAs >= sms && xlPadWasteOK:
			tileSuffix, bm, bn, blockThreads = "xl", 128, 128, 512
		case medCTAs >= sms*2:
			tileSuffix, bm, bn, blockThreads = "med", 64, 128, 256
		default:
			tileSuffix, bm, bn, blockThreads = "small", 64, 64, 128
		}
	}

	gridM := uint32((M + uint64(bm) - 1) / uint64(bm))
	gridN := uint32((N + uint64(bn) - 1) / uint64(bn))
	baseCTAs := gridM * gridN
	totalSB := uint32(K >> 8)
	splitK := chooseMMQSplitK(M, N, baseCTAs, totalSB, 2, sms, tileSuffix == "tiny")

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantRepack, "quant_mmq_repacked_"+fmtSuffix+"_"+tileSuffix)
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

	if rfmt == repackQ4K || rfmt == repackQ5K {
		qBuf, qOwned, xQsPtr, xDPtr, xBsumsPtr, err := e.getOrQuantizeXQ8KInContext(
			xBuf, qSpec.XDT, M, K, xQ8Cached, keepXAux, xQ8Produced, deviceNum, stream,
		)
		if err != nil {
			return err
		}
		if qOwned {
			defer func() { _ = qBuf.finalizeOnStreamInContextLocked(stream) }()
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
	} else {
		qBuf, qOwned, xQsPtr, xMetaPtr, err := e.getOrQuantizeXQ8InContext(
			xBuf, qSpec.XDT, false, M, K, xQ8Cached, keepXAux, xQ8Produced, deviceNum, stream,
		)
		if err != nil {
			return err
		}
		if qOwned {
			defer func() { _ = qBuf.finalizeOnStreamInContextLocked(stream) }()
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
	}

	if splitK > 1 {
		return e.launchMMQSplitKReduceInContext(kernelOutPtr, biasPtr, outPtr, M, N, splitK, qSpec.OutDT, qSpec.BiasDT, qSpec.HasBias, qSpec.ActType, stream)
	}
	return nil
}

// tryExecGGMLRepackedMultiSplitKInContext executes M >= 2 Split-K repacked GGML FusedMultiDense
// directly into outBufs[0..count-1] via quant_mmq_splitk_reduce_multi, eliminating the
// intermediate [M, totalOut] mergedBuf and separate fused_split_multi launch whenever splitK >= 2.
// Returns (true, nil) if handled, (false, nil) if splitK == 1 or ineligible.
func (e *Executable) tryExecGGMLRepackedMultiSplitKInContext(
	ggmlType compute.GGMLQuantType,
	rfmt ggmlRepackFormat,
	xBuf, mergedW *Buffer,
	mo ptx.QuantMMVQMultiOut,
	M, K, totalOut, wBytesPerRow uint64,
	outDT uint32,
	xQ8Cached *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (bool, error) {
	fmtSuffix, ok := repackFormatSuffix(rfmt)
	if !ok {
		return false, nil
	}
	sms := uint32(max(e.backend.devCtx.Info().MultiprocessorCount, 32))
	var tileSuffix string
	var bm, bn, blockThreads uint32
	switch {
	case M <= 16:
		tileSuffix, bm, bn, blockThreads = "tiny", 16, 64, 128
	case M <= 64 || totalOut <= 64:
		tileSuffix, bm, bn, blockThreads = "small", 64, 64, 128
	default:
		return false, nil
	}
	gridM := uint32((M + uint64(bm) - 1) / uint64(bm))
	gridN := uint32((totalOut + uint64(bn) - 1) / uint64(bn))
	splitK := chooseMMQSplitK(M, totalOut, gridM*gridN, uint32(K>>8), 2, sms, tileSuffix == "tiny")
	if splitK < 2 {
		return false, nil
	}

	xDT, err := mustQuantDTypeCode("FusedMultiDense(x)", xBuf.shape.DType)
	if err != nil {
		return false, err
	}
	wPtr, err := mergedW.devicePtrLocked()
	if err != nil {
		return false, err
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantRepack, "quant_mmq_repacked_"+fmtSuffix+"_"+tileSuffix)
	if err != nil {
		return false, err
	}
	fnRed, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantMMQ, "quant_mmq_splitk_reduce_multi")
	if err != nil {
		return false, err
	}

	partialBuf, err := e.backend.newExecBufferOnStreamInContextLocked(
		deviceNum, shapes.Make(dtypes.Float32, int(splitK), int(M), int(totalOut)), stream,
	)
	if err != nil {
		return false, err
	}
	defer func() { _ = partialBuf.finalizeOnStreamInContextLocked(stream) }()
	partialPtr, err := partialBuf.devicePtrLocked()
	if err != nil {
		return false, err
	}

	mmqSpec := ptx.QuantMMQSpec{
		M:            M,
		K:            K,
		N:            totalOut,
		WBytesPerRow: wBytesPerRow,
		OutDT:        outDT,
		GridM:        gridM,
		GridN:        gridN,
		GGMLType:     uint32(ggmlType),
	}

	if rfmt == repackQ4K || rfmt == repackQ5K {
		qBuf, qOwned, xQsPtr, xDPtr, xBsumsPtr, err := e.getOrQuantizeXQ8KInContext(
			xBuf, xDT, M, K, xQ8Cached, false, nil, deviceNum, stream,
		)
		if err != nil {
			return false, err
		}
		if qOwned {
			defer func() { _ = qBuf.finalizeOnStreamInContextLocked(stream) }()
		}
		ka := arena.GetKernelArgs()
		ka.PushUint64(uint64(xQsPtr))
		ka.PushUint64(uint64(xDPtr))
		ka.PushUint64(uint64(xBsumsPtr))
		ka.PushUint64(uint64(wPtr))
		ka.PushUint64(0)
		ka.PushUint64(uint64(partialPtr))
		arena.PushValue(ka, mmqSpec)
		err = e.backend.api.LaunchKernel(fn, gridM*gridN, splitK, 1, blockThreads, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		arena.PutKernelArgs(ka)
		if err != nil {
			return false, err
		}
	} else {
		qBuf, qOwned, xQsPtr, xMetaPtr, err := e.getOrQuantizeXQ8InContext(
			xBuf, xDT, false, M, K, xQ8Cached, false, nil, deviceNum, stream,
		)
		if err != nil {
			return false, err
		}
		if qOwned {
			defer func() { _ = qBuf.finalizeOnStreamInContextLocked(stream) }()
		}
		ka := arena.GetKernelArgs()
		ka.PushUint64(uint64(xQsPtr))
		ka.PushUint64(uint64(xMetaPtr))
		ka.PushUint64(uint64(wPtr))
		ka.PushUint64(0)
		ka.PushUint64(uint64(partialPtr))
		arena.PushValue(ka, mmqSpec)
		err = e.backend.api.LaunchKernel(fn, gridM*gridN, splitK, 1, blockThreads, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		arena.PutKernelArgs(ka)
		if err != nil {
			return false, err
		}
	}

	vec4OK := uint32(1)
	if totalOut%4 != 0 {
		vec4OK = 0
	} else {
		for i := range int(mo.Count) {
			if mo.Dims[i]%4 != 0 {
				vec4OK = 0
				break
			}
		}
	}
	work := M * totalOut
	if vec4OK == 1 {
		work >>= 2
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(partialPtr))
	arena.PushValue(ka, mo)
	ka.PushUint64(M)
	ka.PushUint64(totalOut)
	ka.PushUint32(splitK)
	ka.PushUint32(outDT)
	ka.PushUint32(vec4OK)
	err = e.backend.api.LaunchKernel(fnRed, ptx.Grid1D(work, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return true, err
}

// execGGMLRepackedGatedMMQInContext computes Y[M, halfDim] = act(X @ W_gate^T) * (X @ W_up^T)
// in a single fused Tensor-Core MMQ pass over repacked [2*halfDim, K] weights: both gate and up
// warps share smem_A (cutting X loads in half), compute act(gate)*up in full FP32 precision via
// SMEM staging, and write directly to outBuf (zero mergedBuf allocation, zero fused_glu_act launch).
func (e *Executable) execGGMLRepackedGatedMMQInContext(
	ggmlType compute.GGMLQuantType,
	rfmt ggmlRepackFormat,
	xBuf, mergedW, outBuf *Buffer,
	M, K, halfDim, wBytesPerRow uint64,
	actType uint32,
	xQ8Cached *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	fmtSuffix, ok := repackFormatSuffix(rfmt)
	if !ok {
		return errors.Errorf("backend %q: unexpected repacked gated format %d", BackendName, rfmt)
	}
	xDT, err := mustQuantDTypeCode("FusedGatedDense(x)", xBuf.shape.DType)
	if err != nil {
		return err
	}
	outDT, err := mustQuantDTypeCode("FusedGatedDense(out)", outBuf.shape.DType)
	if err != nil {
		return err
	}
	wPtr, err := mergedW.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := outBuf.devicePtrLocked()
	if err != nil {
		return err
	}

	sms := uint32(max(e.backend.devCtx.Info().MultiprocessorCount, 32))
	var tileSuffix string
	var bm, bnOut, blockThreads uint32
	switch {
	case M <= 16:
		tileSuffix, bm, bnOut, blockThreads = "tiny", 16, 32, 128
	case M <= 64 || halfDim <= 32:
		tileSuffix, bm, bnOut, blockThreads = "small", 64, 32, 128
	default:
		xlCTAs := uint32((M+127)/128) * uint32((halfDim+63)/64)
		medCTAs := uint32((M+63)/64) * uint32((halfDim+63)/64)
		xlPadWasteOK := M >= 512 || M%128 == 0 || M%128 > 64
		switch {
		case M >= 128 && halfDim >= 64 && xlCTAs >= sms && xlPadWasteOK:
			tileSuffix, bm, bnOut, blockThreads = "xl", 128, 64, 512
		case medCTAs >= sms*2:
			tileSuffix, bm, bnOut, blockThreads = "med", 64, 64, 256
		default:
			tileSuffix, bm, bnOut, blockThreads = "small", 64, 32, 128
		}
	}

	gridM := uint32((M + uint64(bm) - 1) / uint64(bm))
	gridN := uint32((halfDim + uint64(bnOut) - 1) / uint64(bnOut))

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantRepack, "quant_mmq_repacked_gated_"+fmtSuffix+"_"+tileSuffix)
	if err != nil {
		return err
	}

	mmqSpec := ptx.QuantMMQSpec{
		M:            M,
		K:            K,
		N:            halfDim,
		WBytesPerRow: wBytesPerRow,
		OutDT:        outDT,
		ActType:      actType,
		GridM:        gridM,
		GridN:        gridN,
		GGMLType:     uint32(ggmlType),
	}

	if rfmt == repackQ4K || rfmt == repackQ5K {
		qBuf, qOwned, xQsPtr, xDPtr, xBsumsPtr, err := e.getOrQuantizeXQ8KInContext(
			xBuf, xDT, M, K, xQ8Cached, false, nil, deviceNum, stream,
		)
		if err != nil {
			return err
		}
		if qOwned {
			defer func() { _ = qBuf.finalizeOnStreamInContextLocked(stream) }()
		}
		ka := arena.GetKernelArgs()
		ka.PushUint64(uint64(xQsPtr))
		ka.PushUint64(uint64(xDPtr))
		ka.PushUint64(uint64(xBsumsPtr))
		ka.PushUint64(uint64(wPtr))
		ka.PushUint64(uint64(outPtr))
		arena.PushValue(ka, mmqSpec)
		err = e.backend.api.LaunchKernel(fn, gridM*gridN, 1, 1, blockThreads, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		arena.PutKernelArgs(ka)
		return err
	}

	qBuf, qOwned, xQsPtr, xMetaPtr, err := e.getOrQuantizeXQ8InContext(
		xBuf, xDT, false, M, K, nil, false, nil, deviceNum, stream,
	)
	if err != nil {
		return err
	}
	if qOwned {
		defer func() { _ = qBuf.finalizeOnStreamInContextLocked(stream) }()
	}
	ka := arena.GetKernelArgs()
	ka.PushUint64(uint64(xQsPtr))
	ka.PushUint64(uint64(xMetaPtr))
	ka.PushUint64(uint64(wPtr))
	ka.PushUint64(uint64(outPtr))
	arena.PushValue(ka, mmqSpec)
	err = e.backend.api.LaunchKernel(fn, gridM*gridN, 1, 1, blockThreads, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	arena.PutKernelArgs(ka)
	return err
}

// selectRepackedMMVQWarps chooses 4, 8, or 16 warps per 16-row macro-tile for standalone
// and multi-output M=1 MMVQ so each warp processes at least 1 superblock while maximizing
// concurrent superblock LDG.128 streams per SM (2 CTAs/SM x 512 threads = 32 warps/SM).
func (e *Executable) selectRepackedMMVQWarps(numSB uint64) (suffixTag string, blockThreads uint32) {
	if numSB >= 16 {
		return "_w16", 512
	}
	if numSB >= 8 {
		return "_w8", 256
	}
	return "", 128
}

// selectRepackedMMVQGatedWarps chooses 2+2, 4+4, or 8+8 lockstep gate+up warps per 16-row
// macro-tile so each half gets at least 1 superblock per warp.
func (e *Executable) selectRepackedMMVQGatedWarps(numSB uint64) (suffixTag string, blockThreads uint32) {
	if numSB >= 8 {
		return "_w16", 512
	}
	if numSB >= 4 {
		return "_w8", 256
	}
	return "", 128
}

// execGGMLRepackedMMVQM1InContext executes M=1 decode MMVQ directly on 16x256 repacked GGML weights,
// reusing fused LayerNorm/ActMul -> SoA Q8_1 activations when available.
func (e *Executable) execGGMLRepackedMMVQM1InContext(
	rfmt ggmlRepackFormat,
	xPtr, wPtr, biasPtr, outPtr driver.DevicePtr,
	K, N uint64,
	xDT, outDT, biasDT, hasBias, actType uint32,
	xQ8Cached *Buffer,
	keepXAux bool,
	xQ8Produced **Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	suffix, ok := repackFormatSuffix(rfmt)
	if !ok {
		return errors.Errorf("backend %q: unsupported repacked M=1 format %d", BackendName, rfmt)
	}
	qsPtr, dsPtr, q8Buf, qOwned, err := e.getOrQuantizeXQ8_1SoAM1InContext(xPtr, K, xDT, xQ8Cached, keepXAux, xQ8Produced, deviceNum, stream)
	if err != nil {
		return err
	}
	if qOwned {
		defer func() { _ = q8Buf.finalizeOnStreamInContextLocked(stream) }()
	}
	numNT := N >> 4
	numSB := K >> 8
	wTag, blockThreads := e.selectRepackedMMVQWarps(numSB)
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantRepack, "quant_mmvq_m1_repacked"+wTag+"_"+suffix)
	if err != nil {
		return err
	}
	grid := cappedGrid(numNT)
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(qsPtr))
	ka.PushUint64(uint64(dsPtr))
	ka.PushUint64(uint64(wPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(K)
	ka.PushUint64(N)
	ka.PushUint32(outDT)
	ka.PushUint32(biasDT)
	ka.PushUint32(hasBias)
	ka.PushUint32(actType)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, blockThreads, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execGGMLRepackedMMVQM1GatedInContext(
	rfmt ggmlRepackFormat,
	xPtr, wPtr, outPtr driver.DevicePtr,
	K, halfDim uint64,
	xDT, outDT, actType uint32,
	xQ8Cached *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	suffix, ok := repackFormatSuffix(rfmt)
	if !ok {
		return errors.Errorf("backend %q: unsupported repacked gated M=1 format %d", BackendName, rfmt)
	}
	qsPtr, dsPtr, q8Buf, qOwned, err := e.getOrQuantizeXQ8_1SoAM1InContext(xPtr, K, xDT, xQ8Cached, false, nil, deviceNum, stream)
	if err != nil {
		return err
	}
	if qOwned {
		defer func() { _ = q8Buf.finalizeOnStreamInContextLocked(stream) }()
	}
	wTag, blockThreads := e.selectRepackedMMVQGatedWarps(K >> 8)
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantRepack, "quant_mmvq_m1_repacked_gated"+wTag+"_"+suffix)
	if err != nil {
		return err
	}
	grid := cappedGrid(halfDim >> 4)
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(qsPtr))
	ka.PushUint64(uint64(dsPtr))
	ka.PushUint64(uint64(wPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(K)
	ka.PushUint64(halfDim)
	ka.PushUint32(outDT)
	ka.PushUint32(actType)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, blockThreads, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execGGMLRepackedMMVQM1GatedQ8InContext(
	rfmt ggmlRepackFormat,
	xPtr, wPtr, outPtr, outQ8Ptr driver.DevicePtr,
	K, halfDim uint64,
	xDT, outDT, actType uint32,
	xQ8Cached *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	suffix, ok := repackFormatSuffix(rfmt)
	if !ok {
		return errors.Errorf("backend %q: unsupported repacked gated q8 M=1 format %d", BackendName, rfmt)
	}
	qsPtr, dsPtr, q8Buf, qOwned, err := e.getOrQuantizeXQ8_1SoAM1InContext(xPtr, K, xDT, xQ8Cached, false, nil, deviceNum, stream)
	if err != nil {
		return err
	}
	if qOwned {
		defer func() { _ = q8Buf.finalizeOnStreamInContextLocked(stream) }()
	}
	outQ8QsPtr := outQ8Ptr
	outQ8DsPtr := outQ8Ptr + driver.DevicePtr((halfDim+15)&^15)
	// Each CTA splits warps across 4 quarters (tile0 gate/up + tile1 gate/up in parallel).
	numSB := K >> 8
	wTag, blockThreads := "", uint32(128)
	if numSB >= 4 {
		wTag, blockThreads = "_w16", 512
	} else if numSB >= 2 {
		wTag, blockThreads = "_w8", 256
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantRepack, "quant_mmvq_m1_repacked_gated_q8"+wTag+"_"+suffix)
	if err != nil {
		return err
	}
	grid := cappedGrid(halfDim >> 5)
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(qsPtr))
	ka.PushUint64(uint64(dsPtr))
	ka.PushUint64(uint64(wPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(uint64(outQ8QsPtr))
	ka.PushUint64(uint64(outQ8DsPtr))
	ka.PushUint64(K)
	ka.PushUint64(halfDim)
	ka.PushUint32(outDT)
	ka.PushUint32(actType)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, blockThreads, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execGGMLRepackedMMVQM1MultiInContext(
	rfmt ggmlRepackFormat,
	xPtr, wPtr driver.DevicePtr,
	mo ptx.QuantMMVQMultiOut,
	K, totalOut uint64,
	xDT, outDT uint32,
	xQ8Cached *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	suffix, ok := repackFormatSuffix(rfmt)
	if !ok {
		return errors.Errorf("backend %q: unsupported repacked multi M=1 format %d", BackendName, rfmt)
	}
	qsPtr, dsPtr, q8Buf, qOwned, err := e.getOrQuantizeXQ8_1SoAM1InContext(xPtr, K, xDT, xQ8Cached, false, nil, deviceNum, stream)
	if err != nil {
		return err
	}
	if qOwned {
		defer func() { _ = q8Buf.finalizeOnStreamInContextLocked(stream) }()
	}
	numNT := totalOut >> 4
	wTag, blockThreads := e.selectRepackedMMVQWarps(K >> 8)
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantRepack, "quant_mmvq_m1_repacked_multi"+wTag+"_"+suffix)
	if err != nil {
		return err
	}
	grid := cappedGrid(numNT)
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(qsPtr))
	ka.PushUint64(uint64(dsPtr))
	ka.PushUint64(uint64(wPtr))
	arena.PushValue(ka, mo)
	ka.PushUint64(K)
	ka.PushUint64(totalOut)
	ka.PushUint32(outDT)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, blockThreads, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

// execGGMLRepackedNanoMMQInContext executes M=2..8 decode/verification MMQ directly on
// 16x256 repacked GGML weights via zero-smem-K-loop superblock-parallel mma.sync.m16n8k32
// (BN=16 macro-tile/CTA -> natural SM saturation with zero Split-K partial buffers).
func (e *Executable) execGGMLRepackedNanoMMQInContext(
	rfmt ggmlRepackFormat,
	xBuf *Buffer,
	wPtr, biasPtr, outPtr driver.DevicePtr,
	M, K, N uint64,
	xDT, outDT, biasDT, hasBias, actType uint32,
	xQ8Cached *Buffer,
	keepXAux bool,
	xQ8Produced **Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	suffix, ok := repackFormatSuffix(rfmt)
	if !ok {
		return errors.Errorf("backend %q: unsupported repacked nano format %d", BackendName, rfmt)
	}
	var xQsPtr, xM0Ptr, xM1Ptr driver.DevicePtr
	if rfmt == repackQ4K || rfmt == repackQ5K {
		qBuf, qOwned, qs, xd, xbs, err := e.getOrQuantizeXQ8KInContext(
			xBuf, xDT, M, K, xQ8Cached, keepXAux, xQ8Produced, deviceNum, stream,
		)
		if err != nil {
			return err
		}
		if qOwned {
			defer func() { _ = qBuf.finalizeOnStreamInContextLocked(stream) }()
		}
		xQsPtr, xM0Ptr, xM1Ptr = qs, xd, xbs
	} else {
		qBuf, qOwned, qs, xm, err := e.getOrQuantizeXQ8InContext(
			xBuf, xDT, false, M, K, xQ8Cached, keepXAux, xQ8Produced, deviceNum, stream,
		)
		if err != nil {
			return err
		}
		if qOwned {
			defer func() { _ = qBuf.finalizeOnStreamInContextLocked(stream) }()
		}
		xQsPtr, xM0Ptr = qs, xm
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantRepack, "quant_mmq_repacked_nano_m8_"+suffix)
	if err != nil {
		return err
	}
	grid := cappedGrid(N >> 4)
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(xQsPtr))
	ka.PushUint64(uint64(xM0Ptr))
	ka.PushUint64(uint64(xM1Ptr))
	ka.PushUint64(uint64(wPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(M)
	ka.PushUint64(K)
	ka.PushUint64(N)
	ka.PushUint32(outDT)
	ka.PushUint32(biasDT)
	ka.PushUint32(hasBias)
	ka.PushUint32(actType)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execGGMLRepackedNanoGatedMMQInContext(
	rfmt ggmlRepackFormat,
	xBuf *Buffer,
	wPtr, outPtr driver.DevicePtr,
	M, K, halfDim uint64,
	xDT, outDT, actType uint32,
	xQ8Cached *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	suffix, ok := repackFormatSuffix(rfmt)
	if !ok {
		return errors.Errorf("backend %q: unsupported repacked nano gated format %d", BackendName, rfmt)
	}
	var xQsPtr, xM0Ptr, xM1Ptr driver.DevicePtr
	if rfmt == repackQ4K || rfmt == repackQ5K {
		qBuf, qOwned, qs, xd, xbs, err := e.getOrQuantizeXQ8KInContext(
			xBuf, xDT, M, K, xQ8Cached, false, nil, deviceNum, stream,
		)
		if err != nil {
			return err
		}
		if qOwned {
			defer func() { _ = qBuf.finalizeOnStreamInContextLocked(stream) }()
		}
		xQsPtr, xM0Ptr, xM1Ptr = qs, xd, xbs
	} else {
		qBuf, qOwned, qs, xm, err := e.getOrQuantizeXQ8InContext(
			xBuf, xDT, false, M, K, xQ8Cached, false, nil, deviceNum, stream,
		)
		if err != nil {
			return err
		}
		if qOwned {
			defer func() { _ = qBuf.finalizeOnStreamInContextLocked(stream) }()
		}
		xQsPtr, xM0Ptr = qs, xm
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantRepack, "quant_mmq_repacked_nano_m8_gated_"+suffix)
	if err != nil {
		return err
	}
	grid := cappedGrid(halfDim >> 4)
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(xQsPtr))
	ka.PushUint64(uint64(xM0Ptr))
	ka.PushUint64(uint64(xM1Ptr))
	ka.PushUint64(uint64(wPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(M)
	ka.PushUint64(K)
	ka.PushUint64(halfDim)
	ka.PushUint32(outDT)
	ka.PushUint32(actType)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execGGMLRepackedNanoMultiMMQInContext(
	rfmt ggmlRepackFormat,
	xBuf *Buffer,
	wPtr driver.DevicePtr,
	mo ptx.QuantMMVQMultiOut,
	M, K, totalOut uint64,
	xDT, outDT uint32,
	xQ8Cached *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	suffix, ok := repackFormatSuffix(rfmt)
	if !ok {
		return errors.Errorf("backend %q: unsupported repacked nano multi format %d", BackendName, rfmt)
	}
	var xQsPtr, xM0Ptr, xM1Ptr driver.DevicePtr
	if rfmt == repackQ4K || rfmt == repackQ5K {
		qBuf, qOwned, qs, xd, xbs, err := e.getOrQuantizeXQ8KInContext(
			xBuf, xDT, M, K, xQ8Cached, false, nil, deviceNum, stream,
		)
		if err != nil {
			return err
		}
		if qOwned {
			defer func() { _ = qBuf.finalizeOnStreamInContextLocked(stream) }()
		}
		xQsPtr, xM0Ptr, xM1Ptr = qs, xd, xbs
	} else {
		qBuf, qOwned, qs, xm, err := e.getOrQuantizeXQ8InContext(
			xBuf, xDT, false, M, K, xQ8Cached, false, nil, deviceNum, stream,
		)
		if err != nil {
			return err
		}
		if qOwned {
			defer func() { _ = qBuf.finalizeOnStreamInContextLocked(stream) }()
		}
		xQsPtr, xM0Ptr = qs, xm
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantRepack, "quant_mmq_repacked_nano_m8_multi_"+suffix)
	if err != nil {
		return err
	}
	grid := cappedGrid(totalOut >> 4)
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(xQsPtr))
	ka.PushUint64(uint64(xM0Ptr))
	ka.PushUint64(uint64(xM1Ptr))
	ka.PushUint64(uint64(wPtr))
	arena.PushValue(ka, mo)
	ka.PushUint64(M)
	ka.PushUint64(K)
	ka.PushUint64(totalOut)
	ka.PushUint32(outDT)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}
