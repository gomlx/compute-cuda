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

func (e *Executable) quantizeXToFP8SoAInContext(
	xBuf *Buffer,
	M, K uint64,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (*Buffer, driver.DevicePtr, driver.DevicePtr, error) {
	var kname string
	switch xBuf.shape.DType {
	case dtypes.BFloat16:
		kname = "quant_x_to_fp8_soa_bf16"
	case dtypes.Float16:
		kname = "quant_x_to_fp8_soa_f16"
	case dtypes.Float32:
		kname = "quant_x_to_fp8_soa_f32"
	default:
		return nil, 0, 0, nil
	}
	xPtr, err := xBuf.devicePtrLocked()
	if err != nil {
		return nil, 0, 0, err
	}
	fp8Bytes := (M*K + 15) &^ 15
	scaleBytes := M * (K / 128) * 4
	totalBytes := fp8Bytes + scaleBytes
	buf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dtypes.Uint8, int(totalBytes)), stream)
	if err != nil {
		return nil, 0, 0, err
	}
	basePtr, err := buf.devicePtrLocked()
	if err != nil {
		_ = buf.finalizeOnStreamInContextLocked(stream)
		return nil, 0, 0, err
	}
	scalePtr := basePtr + driver.DevicePtr(fp8Bytes)

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantFP4FP8, kname)
	if err != nil {
		_ = buf.finalizeOnStreamInContextLocked(stream)
		return nil, 0, 0, err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(xPtr))
	ka.PushUint64(uint64(basePtr))
	ka.PushUint64(uint64(scalePtr))
	ka.PushUint64(M)
	ka.PushUint64(K)
	totalBlks := M * (K / 128)
	err = e.backend.api.LaunchKernel(fn, warpGridForOutputs(totalBlks), 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	if err != nil {
		_ = buf.finalizeOnStreamInContextLocked(stream)
		return nil, 0, 0, err
	}
	return buf, basePtr, scalePtr, nil
}

func selectFP4FP8Tile(M, K, N uint64, isGated bool, numSMs int) (tile string, bm, bn, threads uint32, splitK uint32) {
	switch {
	case M <= 16:
		tile, bm, bn, threads = "tiny", 16, 64, 128
	case M <= 48:
		tile, bm, bn, threads = "small", 32, 128, 128
	case M <= 320:
		tile, bm, bn, threads = "med", 64, 64, 128
	default:
		if isGated {
			tile, bm, bn, threads = "xl", 128, 64, 256
		} else {
			tile, bm, bn, threads = "xl", 128, 64, 128
		}
	}
	if isGated {
		bn /= 2
		return tile, bm, bn, threads, 1
	}
	gridM := uint32((M + uint64(bm) - 1) / uint64(bm))
	gridN := uint32((N + uint64(bn) - 1) / uint64(bn))
	totalCTAs := uint64(gridM) * uint64(gridN)
	waveCap := uint64(max(numSMs, 1)) * 2
	splitK = 1
	if M <= 320 && totalCTAs < waveCap && K >= 512 {
		numKTiles := K / 128
		want := (waveCap + totalCTAs - 1) / totalCTAs
		if want > 8 {
			want = 8
		}
		if want > numKTiles/2 {
			want = numKTiles / 2
		}
		if want >= 2 {
			splitK = uint32(want)
		}
	} else if M > 320 && K >= 8192 && M*N <= 16*1024*1024 {
		// Wave-tail mitigation: when a multi-wave grid ends with a sparse tail wave (<65% of SMs),
		// Split-K=2 doubles CTAs to fill the final wave when partials fit in <= 64 MiB.
		rem := totalCTAs % waveCap
		if rem > 0 && rem*100 < waveCap*65 && totalCTAs < waveCap*4 {
			splitK = 2
		}
	}
	return tile, bm, bn, threads, splitK
}

func (e *Executable) launchFP4FP8TensorCoreWithXInContext(
	xFP8Ptr, xScalePtr, wPtr, wScalePtr, biasPtr, outPtr driver.DevicePtr,
	M, K, N uint64,
	wsNumColBlks uint64,
	wsMode, wsBlkShift, wsDT, outDT, biasDT, hasBias, actType uint32,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	tile, bm, bn, threads, splitK := selectFP4FP8Tile(M, K, N, false, e.backend.devCtx.Info().MultiprocessorCount)
	gridM := uint32((M + uint64(bm) - 1) / uint64(bm))
	gridN := uint32((N + uint64(bn) - 1) / uint64(bn))

	tcSpec := ptx.QuantFP4TCSpec{
		M:            M,
		K:            K,
		N:            N,
		WSNumColBlks: wsNumColBlks,
		WSMode:       wsMode,
		WSBlkShift:   wsBlkShift,
		WSDT:         wsDT,
		OutDT:        outDT,
		BiasDT:       biasDT,
		HasBias:      hasBias,
		ActType:      actType,
		GridM:        gridM,
		GridN:        gridN,
		SplitK:       splitK,
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantFP4FP8, "quant_fp4_fp8_"+tile)
	if err != nil {
		return err
	}

	if splitK > 1 {
		partShape := shapes.Make(dtypes.Float32, int(splitK), int(M), int(N))
		partBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, partShape, stream)
		if err != nil {
			return err
		}
		defer func() { _ = partBuf.finalizeOnStreamInContextLocked(stream) }()
		partPtr, err := partBuf.devicePtrLocked()
		if err != nil {
			return err
		}

		ka := arena.GetKernelArgs()
		ka.PushUint64(uint64(xFP8Ptr))
		ka.PushUint64(uint64(xScalePtr))
		ka.PushUint64(uint64(wPtr))
		ka.PushUint64(uint64(wScalePtr))
		ka.PushUint64(uint64(biasPtr))
		ka.PushUint64(uint64(partPtr))
		arena.PushValue(ka, tcSpec)
		err = e.backend.api.LaunchKernel(fn, gridM*gridN, splitK, 1, threads, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		arena.PutKernelArgs(ka)
		if err != nil {
			return err
		}

		redFn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantFP4TC, "quant_fp4_tc_splitk_reduce")
		if err != nil {
			return err
		}
		ka2 := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka2)
		ka2.PushUint64(uint64(partPtr))
		ka2.PushUint64(uint64(biasPtr))
		ka2.PushUint64(uint64(outPtr))
		ka2.PushUint64(M)
		ka2.PushUint64(N)
		ka2.PushUint32(splitK)
		ka2.PushUint32(outDT)
		ka2.PushUint32(biasDT)
		ka2.PushUint32(hasBias)
		ka2.PushUint32(actType)
		err = e.backend.api.LaunchKernel(redFn, ptx.Grid1D(M*N, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka2.ParamsPtr())
		runtime.KeepAlive(ka2)
		return err
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(xFP8Ptr))
	ka.PushUint64(uint64(xScalePtr))
	ka.PushUint64(uint64(wPtr))
	ka.PushUint64(uint64(wScalePtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(outPtr))
	arena.PushValue(ka, tcSpec)
	err = e.backend.api.LaunchKernel(fn, gridM*gridN, 1, 1, threads, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) tryExecFP4FP8TensorCoreInContext(
	xBuf *Buffer,
	inBufs []*Buffer,
	p fusedQuantizedDenseParams,
	spec ptx.QuantDenseSpec,
	xPtr, wPtr, wScalePtr, biasPtr, outPtr driver.DevicePtr,
	out *Buffer,
	M, K, N uint64,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (bool, error) {
	if !e.backend.devCtx.Info().SupportsFP8TensorCore() || !e.backend.cfg.tf32 {
		return false, nil
	}
	if K < 128 || K%128 != 0 || uint64(xPtr)%16 != 0 || uint64(wPtr)%16 != 0 || uint64(wScalePtr)%16 != 0 {
		return false, nil
	}
	switch xBuf.shape.DType {
	case dtypes.BFloat16, dtypes.Float16, dtypes.Float32:
	default:
		return false, nil
	}
	switch out.shape.DType {
	case dtypes.BFloat16, dtypes.Float16, dtypes.Float32:
	default:
		return false, nil
	}
	if p.wScaleIdx < 0 {
		return false, nil
	}
	switch inBufs[p.wScaleIdx].shape.DType {
	case dtypes.BFloat16, dtypes.Float16, dtypes.Float32:
	default:
		return false, nil
	}
	if p.biasIdx >= 0 {
		switch inBufs[p.biasIdx].shape.DType {
		case dtypes.BFloat16, dtypes.Float16, dtypes.Float32:
		default:
			return false, nil
		}
	}
	wsMode, wsBlkShift, ok := fp4TCScaleMode(spec.WSRowBlk, spec.WSColBlk, K, N)
	if !ok {
		return false, nil
	}

	xFP8Buf, xFP8Ptr, xScalePtr, err := e.quantizeXToFP8SoAInContext(xBuf, M, K, deviceNum, stream)
	if err != nil {
		return false, err
	}
	defer func() { _ = xFP8Buf.finalizeOnStreamInContextLocked(stream) }()

	err = e.launchFP4FP8TensorCoreWithXInContext(
		xFP8Ptr, xScalePtr, wPtr, wScalePtr, biasPtr, outPtr,
		M, K, N, spec.WSNumColBlks, wsMode, wsBlkShift,
		spec.WSDT, spec.OutDT, spec.BiasDT, spec.HasBias, spec.ActType,
		deviceNum, stream,
	)
	return true, err
}

// tryExecFP4FP8TensorCoreMultiInContext executes 2..4 sibling packed QuantFP4 projections
// sharing input X[M, K] (M >= 2) by quantizing X to SoA FP8 E4M3 ONCE and reusing it
// across all siblings (eliminating redundant Q/K/V/Gate activation quantization passes).
func (e *Executable) tryExecFP4FP8TensorCoreMultiInContext(
	leadNode *irNode,
	mdSpec fusedMultiDenseSpec,
	inBufs []*Buffer,
	outBufs []*Buffer,
	M, K uint64,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (bool, error) {
	if !e.backend.devCtx.Info().SupportsFP8TensorCore() || !e.backend.cfg.tf32 {
		return false, nil
	}
	if M < 2 || K < 128 || K%128 != 0 {
		return false, nil
	}
	xBuf := inBufs[0]
	switch xBuf.shape.DType {
	case dtypes.BFloat16, dtypes.Float16, dtypes.Float32:
	default:
		return false, nil
	}
	xPtr, err := xBuf.devicePtrLocked()
	if err != nil {
		return false, err
	}
	if uint64(xPtr)%16 != 0 {
		return false, nil
	}

	p0 := leadNode.data.(fusedQuantizedDenseParams)
	if p0.wScaleIdx < 0 {
		return false, nil
	}
	switch inBufs[p0.wScaleIdx].shape.DType {
	case dtypes.BFloat16, dtypes.Float16, dtypes.Float32:
	default:
		return false, nil
	}
	switch outBufs[0].shape.DType {
	case dtypes.BFloat16, dtypes.Float16, dtypes.Float32:
	default:
		return false, nil
	}
	var biasDT, hasBias uint32
	if p0.biasIdx >= 0 {
		switch inBufs[p0.biasIdx].shape.DType {
		case dtypes.BFloat16, dtypes.Float16, dtypes.Float32:
		default:
			return false, nil
		}
		biasDT, err = mustQuantDTypeCode("FusedMultiFP4FP8(bias)", inBufs[p0.biasIdx].shape.DType)
		if err != nil {
			return false, err
		}
		hasBias = 1
	}
	wsDT, err := mustQuantDTypeCode("FusedMultiFP4FP8(wScale)", inBufs[p0.wScaleIdx].shape.DType)
	if err != nil {
		return false, err
	}
	outDT, err := mustQuantDTypeCode("FusedMultiFP4FP8(out)", outBufs[0].shape.DType)
	if err != nil {
		return false, err
	}

	count := len(mdSpec.MemberIDs)
	perMember := mdSpec.FP4PerMemberArgs
	wsNumColBlks := uint64(max(1, p0.info.WeightScaleLayout.NumColBlocks))
	wsRowBlk := uint64(max(1, p0.info.WeightScaleLayout.RowBlockSize))
	wsColBlk := uint64(max(1, p0.info.WeightScaleLayout.ColBlockSize))

	// Validate all siblings up front before allocating x_fp8 so any fallback is clean.
	type siblingArgs struct {
		wPtr, wsPtr, biasPtr, outPtr driver.DevicePtr
		dim                          uint64
		wsMode, wsBlkShift           uint32
	}
	var sibs [4]siblingArgs
	if count > len(sibs) {
		return false, nil
	}
	for i := range count {
		dim := uint64(mdSpec.MemberDims[i])
		wsMode, wsBlkShift, ok := fp4TCScaleMode(wsRowBlk, wsColBlk, K, dim)
		if !ok {
			return false, nil
		}
		base := 1 + i*perMember
		wPtr, err := inBufs[base].devicePtrLocked()
		if err != nil {
			return false, err
		}
		wsPtr, err := inBufs[base+p0.wScaleIdx-1].devicePtrLocked()
		if err != nil {
			return false, err
		}
		if uint64(wPtr)%16 != 0 || uint64(wsPtr)%16 != 0 {
			return false, nil
		}
		var biasPtr driver.DevicePtr
		if p0.biasIdx >= 0 {
			biasPtr, err = inBufs[base+p0.biasIdx-1].devicePtrLocked()
			if err != nil {
				return false, err
			}
		}
		outPtr, err := outBufs[i].devicePtrLocked()
		if err != nil {
			return false, err
		}
		sibs[i] = siblingArgs{
			wPtr: wPtr, wsPtr: wsPtr, biasPtr: biasPtr, outPtr: outPtr,
			dim: dim, wsMode: wsMode, wsBlkShift: wsBlkShift,
		}
	}

	xFP8Buf, xFP8Ptr, xScalePtr, err := e.quantizeXToFP8SoAInContext(xBuf, M, K, deviceNum, stream)
	if err != nil {
		return false, err
	}
	defer func() { _ = xFP8Buf.finalizeOnStreamInContextLocked(stream) }()

	actType := uint32(p0.activation.Type)
	for i := range count {
		s := sibs[i]
		if err := e.launchFP4FP8TensorCoreWithXInContext(
			xFP8Ptr, xScalePtr, s.wPtr, s.wsPtr, s.biasPtr, s.outPtr,
			M, K, s.dim, wsNumColBlks, s.wsMode, s.wsBlkShift,
			wsDT, outDT, biasDT, hasBias, actType,
			deviceNum, stream,
		); err != nil {
			return true, err
		}
	}
	return true, nil
}

func (e *Executable) tryExecFP4FP8TensorCoreGatedInContext(
	gdSpec fusedGatedDenseSpec,
	xBuf, wGateBuf, wsGateBuf, wUpBuf, wsUpBuf, outBuf *Buffer,
	M, K, halfDim uint64,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (bool, error) {
	if !e.backend.devCtx.Info().SupportsFP8TensorCore() || !e.backend.cfg.tf32 {
		return false, nil
	}
	if M < 2 || K < 128 || K%128 != 0 || gdSpec.ActType == compute.ActivationSwiGLU {
		return false, nil
	}
	switch xBuf.shape.DType {
	case dtypes.BFloat16, dtypes.Float16, dtypes.Float32:
	default:
		return false, nil
	}
	switch outBuf.shape.DType {
	case dtypes.BFloat16, dtypes.Float16, dtypes.Float32:
	default:
		return false, nil
	}
	switch wsGateBuf.shape.DType {
	case dtypes.BFloat16, dtypes.Float16, dtypes.Float32:
	default:
		return false, nil
	}

	xPtr, err := xBuf.devicePtrLocked()
	if err != nil {
		return false, err
	}
	wgPtr, err := wGateBuf.devicePtrLocked()
	if err != nil {
		return false, err
	}
	wsgPtr, err := wsGateBuf.devicePtrLocked()
	if err != nil {
		return false, err
	}
	wuPtr, err := wUpBuf.devicePtrLocked()
	if err != nil {
		return false, err
	}
	wsuPtr, err := wsUpBuf.devicePtrLocked()
	if err != nil {
		return false, err
	}
	outPtr, err := outBuf.devicePtrLocked()
	if err != nil {
		return false, err
	}
	if uint64(xPtr)%16 != 0 || uint64(wgPtr)%16 != 0 || uint64(wuPtr)%16 != 0 ||
		uint64(wsgPtr)%16 != 0 || uint64(wsuPtr)%16 != 0 {
		return false, nil
	}

	wsMode, wsBlkShift, ok := fp4TCScaleMode(
		uint64(max(1, gdSpec.FP4WSRowBlk)),
		uint64(max(1, gdSpec.FP4WSColBlk)),
		K, halfDim,
	)
	if !ok {
		return false, nil
	}

	wsDT, err := mustQuantDTypeCode("FusedGatedFP4FP8(wScale)", wsGateBuf.shape.DType)
	if err != nil {
		return false, err
	}
	outDT, err := mustQuantDTypeCode("FusedGatedFP4FP8(out)", outBuf.shape.DType)
	if err != nil {
		return false, err
	}

	xFP8Buf, xFP8Ptr, xScalePtr, err := e.quantizeXToFP8SoAInContext(xBuf, M, K, deviceNum, stream)
	if err != nil {
		return false, err
	}
	defer func() { _ = xFP8Buf.finalizeOnStreamInContextLocked(stream) }()

	tile, bm, bnHalf, threads, _ := selectFP4FP8Tile(M, K, halfDim, true, e.backend.devCtx.Info().MultiprocessorCount)
	gridM := uint32((M + uint64(bm) - 1) / uint64(bm))
	gridN := uint32((halfDim + uint64(bnHalf) - 1) / uint64(bnHalf))

	tcSpec := ptx.QuantFP4TCSpec{
		M:            M,
		K:            K,
		N:            halfDim,
		WSNumColBlks: uint64(max(1, gdSpec.FP4WSNumColBlks)),
		WSMode:       wsMode,
		WSBlkShift:   wsBlkShift,
		WSDT:         wsDT,
		OutDT:        outDT,
		ActType:      uint32(gdSpec.ActType),
		GridM:        gridM,
		GridN:        gridN,
		SplitK:       1,
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantFP4FP8, "quant_fp4_fp8_gated_"+tile)
	if err != nil {
		return false, err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(xFP8Ptr))
	ka.PushUint64(uint64(xScalePtr))
	ka.PushUint64(uint64(wgPtr))
	ka.PushUint64(uint64(wsgPtr))
	ka.PushUint64(uint64(wuPtr))
	ka.PushUint64(uint64(wsuPtr))
	ka.PushUint64(uint64(outPtr))
	arena.PushValue(ka, tcSpec)
	err = e.backend.api.LaunchKernel(fn, gridM*gridN, 1, 1, threads, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return true, err
}

func selectFP4TCTile(M, K, N uint64, isGated bool, numSMs int) (tile string, bm, bn, threads uint32, splitK uint32) {
	switch {
	case M <= 16:
		tile, bm, bn, threads = "tiny", 16, 64, 128
	case M <= 48:
		tile, bm, bn, threads = "small", 32, 128, 128
	case M <= 320:
		tile, bm, bn, threads = "med", 64, 64, 128
	default:
		tile, bm, bn, threads = "xl", 128, 64, 256
	}
	if isGated {
		bn /= 2
		return tile, bm, bn, threads, 1
	}
	// Enable Split-K when the 2D CTA grid under-utilizes the GPU.
	gridM := uint32((M + uint64(bm) - 1) / uint64(bm))
	gridN := uint32((N + uint64(bn) - 1) / uint64(bn))
	totalCTAs := uint64(gridM) * uint64(gridN)
	targetCTAs := uint64(max(numSMs, 1)) * 2
	splitK = 1
	if M <= 320 && totalCTAs < targetCTAs && K >= 512 {
		numKTiles := K / 64
		want := (targetCTAs + totalCTAs - 1) / totalCTAs
		if want > 8 {
			want = 8
		}
		if want > numKTiles/2 {
			want = numKTiles / 2
		}
		if want >= 2 {
			splitK = uint32(want)
		}
	}
	return tile, bm, bn, threads, splitK
}

func fp4TCScaleMode(wsRowBlk, wsColBlk, K, N uint64) (wsMode, wsBlkShift uint32, ok bool) {
	switch {
	case wsRowBlk >= N && wsColBlk >= K:
		return 0, 63, true
	case wsRowBlk == 1 && wsColBlk >= K:
		return 1, 63, true
	case wsRowBlk == 1 && wsColBlk >= 16 && (wsColBlk&(wsColBlk-1)) == 0:
		return 2, uint32(bits.TrailingZeros64(wsColBlk >> 4)), true
	default:
		return 0, 0, false
	}
}

// tryExecFP4TensorCoreInContext runs direct in-register QuantFP4 -> BF16/FP16 Tensor-Core GEMM
// for M >= 2 prefill on Ampere+ (sm_80+), eliminating temporary wDeq VRAM allocation and DRAM traffic.
func (e *Executable) tryExecFP4TensorCoreInContext(
	xBuf *Buffer,
	inBufs []*Buffer,
	p fusedQuantizedDenseParams,
	spec ptx.QuantDenseSpec,
	xPtr, wPtr, wScalePtr, biasPtr, outPtr driver.DevicePtr,
	out *Buffer,
	M, K, N uint64,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (bool, error) {
	if !e.backend.devCtx.Info().SupportsInt8TensorCore() {
		return false, nil
	}
	if M > 512 || K < 64 || K%64 != 0 || uint64(xPtr)%16 != 0 || uint64(wPtr)%16 != 0 || uint64(wScalePtr)%8 != 0 {
		return false, nil
	}
	var suffix string
	switch xBuf.shape.DType {
	case dtypes.BFloat16:
		suffix = "bf16"
	case dtypes.Float16:
		suffix = "f16"
	default:
		return false, nil
	}
	switch out.shape.DType {
	case dtypes.BFloat16, dtypes.Float16, dtypes.Float32:
	default:
		return false, nil
	}
	if p.wScaleIdx < 0 {
		return false, nil
	}
	switch inBufs[p.wScaleIdx].shape.DType {
	case dtypes.BFloat16, dtypes.Float16, dtypes.Float32:
	default:
		return false, nil
	}
	if p.biasIdx >= 0 {
		switch inBufs[p.biasIdx].shape.DType {
		case dtypes.BFloat16, dtypes.Float16, dtypes.Float32:
		default:
			return false, nil
		}
	}

	wsMode, wsBlkShift, ok := fp4TCScaleMode(spec.WSRowBlk, spec.WSColBlk, K, N)
	if !ok {
		return false, nil
	}

	tile, bm, bn, threads, splitK := selectFP4TCTile(M, K, N, false, e.backend.devCtx.Info().MultiprocessorCount)
	gridM := uint32((M + uint64(bm) - 1) / uint64(bm))
	gridN := uint32((N + uint64(bn) - 1) / uint64(bn))

	tcSpec := ptx.QuantFP4TCSpec{
		M:            M,
		K:            K,
		N:            N,
		WSNumColBlks: spec.WSNumColBlks,
		WSMode:       wsMode,
		WSBlkShift:   wsBlkShift,
		WSDT:         spec.WSDT,
		OutDT:        spec.OutDT,
		BiasDT:       spec.BiasDT,
		HasBias:      spec.HasBias,
		ActType:      spec.ActType,
		GridM:        gridM,
		GridN:        gridN,
		SplitK:       splitK,
	}

	kname := "quant_fp4_tc_" + suffix + "_" + tile
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantFP4TC, kname)
	if err != nil {
		return false, err
	}

	if splitK > 1 {
		partShape := shapes.Make(dtypes.Float32, int(splitK), int(M), int(N))
		partBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, partShape, stream)
		if err != nil {
			return false, err
		}
		defer func() { _ = partBuf.finalizeOnStreamInContextLocked(stream) }()
		partPtr, err := partBuf.devicePtrLocked()
		if err != nil {
			return false, err
		}

		ka := arena.GetKernelArgs()
		ka.PushUint64(uint64(xPtr))
		ka.PushUint64(uint64(wPtr))
		ka.PushUint64(uint64(wScalePtr))
		ka.PushUint64(uint64(biasPtr))
		ka.PushUint64(uint64(partPtr))
		arena.PushValue(ka, tcSpec)
		err = e.backend.api.LaunchKernel(fn, gridM*gridN, splitK, 1, threads, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		arena.PutKernelArgs(ka)
		if err != nil {
			return false, err
		}

		redFn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantFP4TC, "quant_fp4_tc_splitk_reduce")
		if err != nil {
			return false, err
		}
		ka2 := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka2)
		ka2.PushUint64(uint64(partPtr))
		ka2.PushUint64(uint64(biasPtr))
		ka2.PushUint64(uint64(outPtr))
		ka2.PushUint64(M)
		ka2.PushUint64(N)
		ka2.PushUint32(splitK)
		ka2.PushUint32(spec.OutDT)
		ka2.PushUint32(spec.BiasDT)
		ka2.PushUint32(spec.HasBias)
		ka2.PushUint32(spec.ActType)
		err = e.backend.api.LaunchKernel(redFn, ptx.Grid1D(M*N, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka2.ParamsPtr())
		runtime.KeepAlive(ka2)
		return true, err
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(xPtr))
	ka.PushUint64(uint64(wPtr))
	ka.PushUint64(uint64(wScalePtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(outPtr))
	arena.PushValue(ka, tcSpec)
	err = e.backend.api.LaunchKernel(fn, gridM*gridN, 1, 1, threads, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return true, err
}

// tryExecFP4TensorCoreGatedInContext runs single-kernel fused gated prefill
// out[M, halfDim] = act(X @ W_gate^T) * (X @ W_up^T) on Ampere+ (sm_80+),
// sharing smem_A between gate and up warps with zero gate/up/wDeq VRAM allocations.
func (e *Executable) tryExecFP4TensorCoreGatedInContext(
	gdSpec fusedGatedDenseSpec,
	xBuf, wGateBuf, wsGateBuf, wUpBuf, wsUpBuf, outBuf *Buffer,
	M, K, halfDim uint64,
	stream driver.Stream,
) (bool, error) {
	if !e.backend.devCtx.Info().SupportsInt8TensorCore() {
		return false, nil
	}
	if M < 2 || M > 512 || K < 64 || K%64 != 0 || gdSpec.ActType == compute.ActivationSwiGLU {
		return false, nil
	}
	var suffix string
	switch xBuf.shape.DType {
	case dtypes.BFloat16:
		suffix = "bf16"
	case dtypes.Float16:
		suffix = "f16"
	default:
		return false, nil
	}
	switch outBuf.shape.DType {
	case dtypes.BFloat16, dtypes.Float16, dtypes.Float32:
	default:
		return false, nil
	}
	switch wsGateBuf.shape.DType {
	case dtypes.BFloat16, dtypes.Float16, dtypes.Float32:
	default:
		return false, nil
	}

	xPtr, err := xBuf.devicePtrLocked()
	if err != nil {
		return false, err
	}
	wgPtr, err := wGateBuf.devicePtrLocked()
	if err != nil {
		return false, err
	}
	wsgPtr, err := wsGateBuf.devicePtrLocked()
	if err != nil {
		return false, err
	}
	wuPtr, err := wUpBuf.devicePtrLocked()
	if err != nil {
		return false, err
	}
	wsuPtr, err := wsUpBuf.devicePtrLocked()
	if err != nil {
		return false, err
	}
	outPtr, err := outBuf.devicePtrLocked()
	if err != nil {
		return false, err
	}
	if uint64(xPtr)%16 != 0 || uint64(wgPtr)%16 != 0 || uint64(wuPtr)%16 != 0 ||
		uint64(wsgPtr)%8 != 0 || uint64(wsuPtr)%8 != 0 {
		return false, nil
	}

	wsMode, wsBlkShift, ok := fp4TCScaleMode(
		uint64(max(1, gdSpec.FP4WSRowBlk)),
		uint64(max(1, gdSpec.FP4WSColBlk)),
		K, halfDim,
	)
	if !ok {
		return false, nil
	}

	wsDT, err := mustQuantDTypeCode("FusedGatedFP4TC(wScale)", wsGateBuf.shape.DType)
	if err != nil {
		return false, err
	}
	outDT, err := mustQuantDTypeCode("FusedGatedFP4TC(out)", outBuf.shape.DType)
	if err != nil {
		return false, err
	}

	tile, bm, bnHalf, threads, _ := selectFP4TCTile(M, K, halfDim, true, e.backend.devCtx.Info().MultiprocessorCount)
	gridM := uint32((M + uint64(bm) - 1) / uint64(bm))
	gridN := uint32((halfDim + uint64(bnHalf) - 1) / uint64(bnHalf))

	tcSpec := ptx.QuantFP4TCSpec{
		M:            M,
		K:            K,
		N:            halfDim,
		WSNumColBlks: uint64(max(1, gdSpec.FP4WSNumColBlks)),
		WSMode:       wsMode,
		WSBlkShift:   wsBlkShift,
		WSDT:         wsDT,
		OutDT:        outDT,
		ActType:      uint32(gdSpec.ActType),
		GridM:        gridM,
		GridN:        gridN,
		SplitK:       1,
	}

	kname := "quant_fp4_tc_gated_" + suffix + "_" + tile
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleQuantFP4TC, kname)
	if err != nil {
		return false, err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(xPtr))
	ka.PushUint64(uint64(wgPtr))
	ka.PushUint64(uint64(wsgPtr))
	ka.PushUint64(uint64(wuPtr))
	ka.PushUint64(uint64(wsuPtr))
	ka.PushUint64(uint64(outPtr))
	arena.PushValue(ka, tcSpec)
	err = e.backend.api.LaunchKernel(fn, gridM*gridN, 1, 1, threads, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return true, err
}
