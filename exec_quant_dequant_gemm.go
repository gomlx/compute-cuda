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

const maxQuantPrefetchSlotBytes = 32 << 20

// quantDequantPrefetcher pipelines static-weight QuantLinear / QuantNF4 / QuantFP4 weight
// dequantization onto an auxiliary CUDA stream (lane.forkStreams[0]) during CUDA Graph capture using a
// double-buffered 2-slot arena ring (slots[0..1]). Because quantized weights, scales,
// zero-points, and column scales are graph-entry constants/parameters independent of
// activations, dequantizing W_{k+1} overlaps with cuBLASLt GEMM_k / DWConv / LayerNorm on
// stream 0 inside the captured CUgraph DAG.
//
// Synchronization invariants:
//   - slots[0..1] are allocated from the capture arena at t=0 (before step 0) and kept live
//     until finish(), guaranteeing zero address overlap with stream-0 intermediates.
//   - deqStream joins capture via startEvt recorded at t=0 on baseStream and rejoins
//     baseStream via endEvt in finish() before StreamEndCapture.
//   - RAW: stream 0 waits on deqReadyEvt[slot] before launching the GEMM reading slots[slot].
//   - WAR: deqStream waits on gemmDoneEvt[slot] before overwriting slots[slot] for layer k+2.
type quantDequantPrefetcher struct {
	api         *driver.API
	deqStream   driver.Stream
	startEvt    driver.Event
	deqReadyEvt [2]driver.Event
	gemmDoneEvt [2]driver.Event
	endEvt      driver.Event

	slots        [2]*Buffer
	slotBytes    uintptr
	slotUsed     [2]bool
	count        int
	eligible     []bool
	finished     bool
}

func isStaticWeightInputAtEntry(cf *compiledFunc, node *irNode, donate []bool) bool {
	cur := node
	for range 4 {
		if cur == nil {
			return false
		}
		if cur.opType == compute.OpTypeConstant || (len(cf.constHoisted) > cur.id && cf.constHoisted[cur.id]) {
			return true
		}
		if cur.opType == compute.OpTypeParameter {
			if cur.paramIdx >= 0 && cur.paramIdx < len(donate) && donate[cur.paramIdx] {
				return false
			}
			return true
		}
		if isZeroCopyViewOp(cur.opType) && len(cur.inputs) == 1 {
			cur = cur.inputs[0]
			continue
		}
		return false
	}
	return false
}

func quantDequantWorkDT(b *Backend, node *irNode, p fusedQuantizedDenseParams) dtypes.DType {
	outDT := node.shape.DType
	workDT := outDT
	if !p.xHasQuant && len(node.inputs) > 0 && node.inputs[0].shape.DType != outDT {
		workDT = node.inputs[0].shape.DType
	}
	if workDT == dtypes.BFloat16 && !b.devCtx.Info().SupportsNativeBF16() {
		workDT = dtypes.Float32
	}
	if p.xHasQuant {
		workDT = dtypes.Float32
	}
	return workDT
}

func hasQuantDequantPrefetchCandidate(cf *compiledFunc) bool {
	for id, node := range cf.nodes {
		if !cf.live[id] || node.opType != compute.OpTypeFusedQuantizedDense {
			continue
		}
		if _, isMD := cf.fusedMultiDense[id]; isMD {
			continue
		}
		if _, skipped := cf.multiDenseSkipped[id]; skipped {
			continue
		}
		p, ok := node.data.(fusedQuantizedDenseParams)
		if !ok || (p.wScheme != compute.QuantLinear && p.wScheme != compute.QuantNF4 && p.wScheme != compute.QuantFP4) {
			continue
		}
		return true
	}
	return false
}

func newQuantDequantPrefetcher(
	b *Backend,
	lane *execLane,
	cf *compiledFunc,
	donate []bool,
	deviceNum compute.DeviceNum,
	baseStream driver.Stream,
) *quantDequantPrefetcher {
	if lane == nil || lane.activeArena == nil || len(lane.forkStreams) < 1 || len(lane.forkEvents) < 6 {
		return nil
	}
	var eligible []bool
	var maxSlotBytes uintptr
	eligibleCount := 0

	for id, node := range cf.nodes {
		if !cf.live[id] || node.opType != compute.OpTypeFusedQuantizedDense || len(node.inputs) < 2 {
			continue
		}
		if _, isMD := cf.fusedMultiDense[id]; isMD {
			continue
		}
		if _, skipped := cf.multiDenseSkipped[id]; skipped {
			continue
		}
		p, ok := node.data.(fusedQuantizedDenseParams)
		if !ok || (p.wScheme != compute.QuantLinear && p.wScheme != compute.QuantNF4 && p.wScheme != compute.QuantFP4) {
			continue
		}
		if p.info.K <= 0 || p.info.N <= 0 {
			continue
		}
		// Skip static M < 8 nodes (e.g. M=1 LLM decode, which uses specialized MMVQ kernels).
		xShape := node.inputs[0].shape
		if !xShape.IsDynamic() && xShape.Size()/p.info.K < 8 {
			continue
		}
		if !isStaticWeightInputAtEntry(cf, node.inputs[1], donate) {
			continue
		}
		if p.wScaleIdx >= 0 && !isStaticWeightInputAtEntry(cf, node.inputs[p.wScaleIdx], donate) {
			continue
		}
		if p.wZPIdx >= 0 && !isStaticWeightInputAtEntry(cf, node.inputs[p.wZPIdx], donate) {
			continue
		}
		if p.colScaleIdx >= 0 && !isStaticWeightInputAtEntry(cf, node.inputs[p.colScaleIdx], donate) {
			continue
		}
		workDT := quantDequantWorkDT(b, node, p)
		wBytes := uintptr(p.info.K) * uintptr(p.info.N) * uintptr(workDT.Size())
		if wBytes == 0 || wBytes > maxQuantPrefetchSlotBytes {
			continue
		}
		if eligible == nil {
			eligible = make([]bool, len(cf.nodes))
		}
		eligible[id] = true
		eligibleCount++
		if wBytes > maxSlotBytes {
			maxSlotBytes = wBytes
		}
	}
	if eligibleCount == 0 || maxSlotBytes == 0 {
		return nil
	}

	slotShape := shapes.Make(dtypes.Uint8, int(maxSlotBytes))
	slot0, err := b.newExecBufferOnStreamInContextLocked(deviceNum, slotShape, baseStream)
	if err != nil {
		return nil
	}
	slot1, err := b.newExecBufferOnStreamInContextLocked(deviceNum, slotShape, baseStream)
	if err != nil {
		_ = slot0.finalizeOnStreamInContextLocked(baseStream)
		return nil
	}
	deqStream := lane.forkStreams[0]
	startEvt := lane.forkEvents[0]
	if err := b.api.EventRecord(startEvt, baseStream); err != nil {
		_ = slot0.finalizeOnStreamInContextLocked(baseStream)
		_ = slot1.finalizeOnStreamInContextLocked(baseStream)
		return nil
	}
	if err := b.api.StreamWaitEvent(deqStream, startEvt); err != nil {
		_ = slot0.finalizeOnStreamInContextLocked(baseStream)
		_ = slot1.finalizeOnStreamInContextLocked(baseStream)
		return nil
	}
	return &quantDequantPrefetcher{
		api:         b.api,
		deqStream:   deqStream,
		startEvt:    startEvt,
		deqReadyEvt: [2]driver.Event{lane.forkEvents[1], lane.forkEvents[2]},
		gemmDoneEvt: [2]driver.Event{lane.forkEvents[3], lane.forkEvents[4]},
		endEvt:      lane.forkEvents[5],
		slots:       [2]*Buffer{slot0, slot1},
		slotBytes:   maxSlotBytes,
		eligible:    eligible,
	}
}

func (qp *quantDequantPrefetcher) isNodeEligible(nodeID int) bool {
	return qp != nil && nodeID >= 0 && nodeID < len(qp.eligible) && qp.eligible[nodeID]
}

func (qp *quantDequantPrefetcher) beginDequant(wDeqShape shapes.Shape) (wDeq *Buffer, slotIdx int, deqStream driver.Stream, ok bool, err error) {
	if qp == nil || qp.finished || uintptr(wDeqShape.ByteSize()) > qp.slotBytes {
		return nil, 0, 0, false, nil
	}
	slotIdx = qp.count & 1
	if qp.slotUsed[slotIdx] {
		if err := qp.api.StreamWaitEvent(qp.deqStream, qp.gemmDoneEvt[slotIdx]); err != nil {
			return nil, 0, 0, false, err
		}
	}
	view, err := qp.slots[slotIdx].aliasWithShapeOffsetLocked(wDeqShape, 0, false)
	if err != nil {
		return nil, 0, 0, false, err
	}
	return view, slotIdx, qp.deqStream, true, nil
}

func (qp *quantDequantPrefetcher) afterDequant(slotIdx int) error {
	return qp.api.EventRecord(qp.deqReadyEvt[slotIdx], qp.deqStream)
}

func (qp *quantDequantPrefetcher) waitDequantOnMain(slotIdx int, mainStream driver.Stream) error {
	return qp.api.StreamWaitEvent(mainStream, qp.deqReadyEvt[slotIdx])
}

func (qp *quantDequantPrefetcher) afterGemm(slotIdx int, mainStream driver.Stream) error {
	if err := qp.api.EventRecord(qp.gemmDoneEvt[slotIdx], mainStream); err != nil {
		return err
	}
	qp.slotUsed[slotIdx] = true
	qp.count++
	return nil
}

func (qp *quantDequantPrefetcher) finish(mainStream driver.Stream) error {
	if qp == nil || qp.finished {
		return nil
	}
	qp.finished = true
	var firstErr error
	if err := qp.api.EventRecord(qp.endEvt, qp.deqStream); err != nil && firstErr == nil {
		firstErr = err
	}
	if err := qp.api.StreamWaitEvent(mainStream, qp.endEvt); err != nil && firstErr == nil {
		firstErr = err
	}
	for i := range qp.slots {
		if qp.slots[i] != nil {
			if err := qp.slots[i].finalizeOnStreamInContextLocked(mainStream); err != nil && firstErr == nil {
				firstErr = err
			}
			qp.slots[i] = nil
		}
	}
	return firstErr
}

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
// pre-quantized Int8/Uint8 X), QuantNF4, and QuantFP4 FusedQuantizedDense calls by dequantizing W
// (and X when pre-quantized) into temporary stream-ordered float buffers and multiplying via
// cuBLASLt/cuBLAS Tensor Core GEMM with fused bias/colScale/residual/activation epilogues.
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
	prefetcher *quantDequantPrefetcher,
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
	//    When capturing a CUDA Graph with static weights, run dequantization on prefetcher.deqStream
	//    into a double-buffered arena slot so W_{k+1} overlaps with GEMM_k / preceding ops on stream 0.
	rhsTrans := spec.WeightLayout != 0
	wDeqShape := shapes.Make(workDT, int(K), int(N))
	if rhsTrans {
		wDeqShape = shapes.Make(workDT, int(N), int(K))
	}
	var wDeq *Buffer
	deqStream := stream
	prefetched := false
	prefetchSlot := 0
	if prefetcher != nil {
		var ok bool
		wDeq, prefetchSlot, deqStream, ok, err = prefetcher.beginDequant(wDeqShape)
		if err != nil {
			return err
		}
		if ok {
			prefetched = true
		}
	}
	if !prefetched {
		deqStream = stream
		wDeq, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, wDeqShape, stream)
		if err != nil {
			return err
		}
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
<<<<<<< muse-glimmer-1.5
	is4Bit := p.wScheme == compute.QuantNF4 || p.wScheme == compute.QuantFP4 || logicalWDType == dtypes.Uint4 || logicalWDType == dtypes.Int4
=======
<<<<<<< main
	is4Bit := p.wScheme == compute.QuantNF4 || logicalWDType == dtypes.Uint4 || logicalWDType == dtypes.Int4
=======
	is4Bit := logicalWDType == dtypes.Uint4 || logicalWDType == dtypes.Int4
>>>>>>> local
>>>>>>> local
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
		err = e.backend.api.LaunchKernel(fnDeqW, ptx.Grid1D(uint64(totalVec8), ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, deqStream, kaW.ParamsPtr())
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
		err = e.backend.api.LaunchKernel(fnDeqW, ptx.Grid1D(wTotal, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, deqStream, kaW.ParamsPtr())
		runtime.KeepAlive(kaW)
		arena.PutKernelArgs(kaW)
		if err != nil {
			return err
		}
	}
	if prefetched {
		if err := prefetcher.afterDequant(prefetchSlot); err != nil {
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

	// 3. Wait for async weight dequantization (if prefetched) right before GEMM, then run
	//    cuBLASLt Tensor Core GEMM + fused Bias/Residual/ReLU/GELU epilogue when supported.
	if prefetched {
		if err := prefetcher.waitDequantOnMain(prefetchSlot, stream); err != nil {
			return err
		}
	}
	markGemmDone := func() error {
		if prefetched {
			return prefetcher.afterGemm(prefetchSlot, stream)
		}
		return nil
	}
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
			if err := markGemmDone(); err != nil {
				return err
			}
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
				if err := markGemmDone(); err != nil {
					return err
				}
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
	if err := markGemmDone(); err != nil {
		return err
	}
	if biasBuf != nil || gemmResBuf != nil || p.activation.Type != compute.ActivationNone {
		if err := e.launchConvBiasActInContext(cBuf, biasBuf, gemmResBuf, int(M), int(N), p.activation.Type, 0.3, stream); err != nil {
			return err
		}
	}
	return finishPost()
}
