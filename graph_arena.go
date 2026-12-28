// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

const graphArenaAlignment uintptr = 256

func alignUp256(n uintptr) uintptr {
	if n == 0 {
		return 0
	}
	return (n + graphArenaAlignment - 1) &^ (graphArenaAlignment - 1)
}

type arenaFreeBlock struct {
	offset uintptr
	size   uintptr
	stream driver.Stream
}

// graphCaptureArena sub-allocates 256-byte aligned slices out of a lane's pre-allocated
// VRAM arena during CUDA Graph stream capture. Every intermediate and op-internal scratch
// buffer uses this free-list allocator instead of calling cuMemAllocAsync/cuMemFreeAsync,
// yielding deterministic fixed addresses, optimal peak VRAM reuse, and zero memory-pool
// nodes inside the captured CUgraph.
type graphCaptureArena struct {
	basePtr       driver.DevicePtr
	cap           uintptr
	highWater     uintptr
	peakHighWater uintptr
	overflowed    bool
	multiStream   bool
	freeList      []arenaFreeBlock
}

func newGraphCaptureArena(basePtr driver.DevicePtr, capacity, reservedPrefix uintptr) *graphCaptureArena {
	start := alignUp256(reservedPrefix)
	return &graphCaptureArena{
		basePtr:       basePtr,
		cap:           capacity,
		highWater:     start,
		peakHighWater: start,
	}
}

// allocRaw allocates an aligned [offset, offset+alignedSize) slice inside the arena.
// In multi-stream capture mode, only free blocks last released on the exact same stream
// are eligible for reuse (guaranteeing FIFO ordering with zero cross-stream VRAM races).
// Returns ok=false (and marks overflowed=true while updating highWater for sizing) if
// the allocation exceeds capacity.
func (a *graphCaptureArena) allocRaw(byteSize uintptr, stream driver.Stream) (offset, alignedSize uintptr, ok bool) {
	if byteSize == 0 {
		return 0, 0, true
	}
	alignedSize = alignUp256(byteSize)

	// Best-fit search over coalesced free blocks compatible with stream.
	bestIdx := -1
	bestSize := ^uintptr(0)
	for i, blk := range a.freeList {
		if a.multiStream && blk.stream != stream {
			continue
		}
		if blk.size >= alignedSize && blk.size < bestSize {
			bestIdx = i
			bestSize = blk.size
			if blk.size == alignedSize {
				break
			}
		}
	}
	if bestIdx >= 0 {
		blk := a.freeList[bestIdx]
		offset = blk.offset
		if blk.size == alignedSize {
			a.freeList = slices.Delete(a.freeList, bestIdx, bestIdx+1)
		} else {
			a.freeList[bestIdx].offset += alignedSize
			a.freeList[bestIdx].size -= alignedSize
		}
		return offset, alignedSize, true
	}

	offset = a.highWater
	next := offset + alignedSize
	a.highWater = next
	if next > a.peakHighWater {
		a.peakHighWater = next
	}
	if next > a.cap {
		a.overflowed = true
		return 0, 0, false
	}
	return offset, alignedSize, true
}

// free returns [offset, offset+size) to the free-list tagged with stream and coalesces
// adjacent blocks owned by the same stream.
func (a *graphCaptureArena) free(offset, size uintptr, stream driver.Stream) {
	if size == 0 {
		return
	}
	// Find sorted insertion point by offset.
	idx := 0
	for idx < len(a.freeList) && a.freeList[idx].offset < offset {
		idx++
	}
	// Try merging with previous block (only if same stream in multi-stream mode).
	mergedPrev := false
	if idx > 0 && a.freeList[idx-1].offset+a.freeList[idx-1].size == offset &&
		(!a.multiStream || a.freeList[idx-1].stream == stream) {
		a.freeList[idx-1].size += size
		mergedPrev = true
		idx--
	}
	if !mergedPrev {
		a.freeList = slices.Insert(a.freeList, idx, arenaFreeBlock{offset: offset, size: size, stream: stream})
	}
	// Try merging with next block (only if same stream in multi-stream mode).
	if idx+1 < len(a.freeList) && a.freeList[idx].offset+a.freeList[idx].size == a.freeList[idx+1].offset &&
		(!a.multiStream || a.freeList[idx].stream == a.freeList[idx+1].stream) {
		a.freeList[idx].size += a.freeList[idx+1].size
		a.freeList = slices.Delete(a.freeList, idx+1, idx+2)
	}
	// Reclaim trailing free block back to highWater only in single-stream mode (shrinking
	// highWater in multi-stream mode would allow another concurrent stream to bump-allocate it).
	if !a.multiStream {
		if last := len(a.freeList) - 1; last >= 0 && a.freeList[last].offset+a.freeList[last].size == a.highWater {
			a.highWater = a.freeList[last].offset
			a.freeList = a.freeList[:last]
		}
	}
}

// tryAllocBuffer allocates a Buffer backed by this arena (zero CUDA API calls).
// Returns ok=false if the arena is full (caller falls back to stream-ordered alloc and
// later grows the arena).
func (a *graphCaptureArena) tryAllocBuffer(b *Backend, deviceNum compute.DeviceNum, shape shapes.Shape, stream driver.Stream) (*Buffer, bool) {
	byteSize := uintptr(shape.ByteSize())
	if byteSize == 0 {
		storage := &bufferStorage{
			backend:    b,
			deviceNum:  deviceNum,
			byteSize:   0,
			ptr:        0,
			arenaOwned: true,
		}
		storage.refs.Store(1)
		return &Buffer{
			backend:   b,
			shape:     shape.Clone(),
			deviceNum: deviceNum,
			storage:   storage,
		}, true
	}
	off, aligned, ok := a.allocRaw(byteSize, stream)
	if !ok {
		return nil, false
	}
	storage := &bufferStorage{
		backend:     b,
		deviceNum:   deviceNum,
		byteSize:    byteSize,
		ptr:         a.basePtr + driver.DevicePtr(off),
		arenaOwned:  true,
		arena:       a,
		arenaOffset: off,
		arenaSize:   aligned,
	}
	storage.refs.Store(1)
	return &Buffer{
		backend:   b,
		shape:     shape.Clone(),
		deviceNum: deviceNum,
		storage:   storage,
	}, true
}

// estimateGraphArenaBytes computes an upfront peak VRAM estimate for capturing cf with concrete
// paramShapes, using compile-time static shapes or dynamic axis-name propagation plus liveness
// linear scan and op-internal scratch headroom (merged GEMM outputs, SDPA scores, GGML dequant).
func estimateGraphArenaBytes(cf *compiledFunc, paramShapes []shapes.Shape, stagedPrefix uintptr) uintptr {
	// Resolve dynamic axis-name -> concrete dimension bindings from parameter shapes.
	var axisBindings map[string]int
	for i, ps := range cf.inputShapes {
		if !ps.IsDynamic() || i >= len(paramShapes) {
			continue
		}
		cs := paramShapes[i]
		for d, dim := range ps.Dimensions {
			if dim == shapes.DynamicDim && d < len(ps.AxisNames) && ps.AxisNames[d] != "" && d < cs.Rank() {
				if axisBindings == nil {
					axisBindings = make(map[string]int)
				}
				axisBindings[ps.AxisNames[d]] = cs.Dimensions[d]
			}
		}
	}

	resolveElems := func(s shapes.Shape) uint64 {
		if s.IsZeroSize() {
			return 0
		}
		if !s.IsDynamic() {
			return uint64(s.Size())
		}
		elems := uint64(1)
		for d, dim := range s.Dimensions {
			if dim >= 0 {
				elems *= uint64(dim)
				continue
			}
			if d < len(s.AxisNames) && axisBindings != nil {
				if v, ok := axisBindings[s.AxisNames[d]]; ok && v >= 0 {
					elems *= uint64(v)
					continue
				}
			}
			// Unknown dynamic axis: conservative fallback estimate (16 elements).
			elems *= 16
		}
		return elems
	}

	resolveBytes := func(s shapes.Shape) uintptr {
		if s.IsZeroSize() {
			return 0
		}
		if !s.IsDynamic() {
			return alignUp256(uintptr(s.ByteSize()))
		}
		return alignUp256(uintptr(resolveElems(s)) * uintptr(s.DType.Size()))
	}

	nodeBytes := make([]uintptr, len(cf.nodes))
	var live, peak uintptr
	var maxScratch uintptr

	for step, node := range cf.nodes {
		if !cf.live[step] {
			continue
		}
		if _, skipped := cf.multiDenseSkipped[step]; skipped {
			continue
		}
		if _, skipped := cf.elemVMSkipped[step]; skipped {
			continue
		}
		if _, skipped := cf.multiSliceSkipped[step]; skipped {
			continue
		}
		if _, skipped := cf.qkvPrepSkipped[step]; skipped {
			continue
		}
		if _, skipped := cf.conv1DStepSkipped[step]; skipped {
			continue
		}
		if _, skipped := cf.linearAttnHistSkipped[step]; skipped {
			continue
		}
		if _, skipped := cf.layerNormSumSkipped[step]; skipped {
			continue
		}
		switch node.opType {
		case compute.OpTypeParameter, compute.OpTypeConstant, compute.OpTypeBitcast,
			compute.OpTypeIdentity, compute.OpTypeReshape, compute.OpTypeDynamicReshape,
			compute.OpTypeOptimizationBarrier:
			// Zero-copy or external storage; doesn't add new arena bytes.
		default:
			if cf.hostOnly != nil && cf.hostOnly[step] {
				continue
			}
			if len(node.multiOutputs) > 0 {
				var sum uintptr
				for _, proj := range node.multiOutputs {
					if !cf.live[proj.id] {
						continue
					}
					sum += resolveBytes(proj.shape)
				}
				nodeBytes[step] = sum
				live += sum
			} else {
				nb := resolveBytes(node.shape)
				nodeBytes[step] = nb
				live += nb
			}
		}

		// Estimate op-internal scratch peaks for ops that allocate temporary buffers.
		var scratch uintptr
		if spec, ok := cf.fusedGatedDense[step]; ok {
			// Double-width [M, 2*halfDim] merged GEMM output (+ GGML/FP4 scratch).
			if spec.IsFP4 {
				k := uint64(max(spec.InDim, 1))
				var m uint64
				if len(node.inputs) > 0 {
					m = resolveElems(node.inputs[0].shape) / k
				}
				dt := node.shape.DType
				if m > 1 {
					if k >= 128 && k%128 == 0 && (dt == dtypes.BFloat16 || dt == dtypes.Float16 || dt == dtypes.Float32) {
						scratch = alignUp256(uintptr(m*k + m*(k/128)*4))
					} else if !(m <= 512 && k >= 64 && k%64 == 0 && (dt == dtypes.BFloat16 || dt == dtypes.Float16)) {
						scratch = nodeBytes[step]*2 + alignUp256(uintptr(uint64(spec.HalfDim)*k)*uintptr(max(dt.Size(), 2)))
					}
				}
			} else {
				scratch = nodeBytes[step] * 2
				if spec.IsGGML {
					k := uint64(max(spec.InDim, 1))
					var m uint64
					if len(node.inputs) > 0 {
						m = resolveElems(node.inputs[0].shape) / k
					}
					if spec.QuantizedMatmul {
						if m <= 1 {
							scratch += alignUp256(uintptr((k / 32) * 40))
						} else {
							scratch += alignUp256(uintptr(m*k + (m*k/32)*8))
							scratch += min(alignUp256(nodeBytes[step]*2*8), uintptr(16<<20))
						}
					} else if m >= 16 {
						scratch += alignUp256(uintptr(2*uint64(spec.HalfDim)*k) * uintptr(max(node.shape.DType.Size(), 2)))
						if len(node.inputs) > 0 {
							scratch += alignUp256(resolveBytes(node.inputs[0].shape))
						}
					}
				}
			}
		} else if spec, ok := cf.fusedMultiDense[step]; ok {
			// Merged [M, totalOut] GEMM output + split outputs (+ GGML/FP4 scratch).
			var sumOut uintptr
			var maxDim int
			for i, id := range spec.MemberIDs {
				b := resolveBytes(cf.nodes[id].shape)
				nodeBytes[id] = b
				sumOut += b
				if spec.MemberDims[i] > maxDim {
					maxDim = spec.MemberDims[i]
				}
			}
			live += sumOut - nodeBytes[step]
			if spec.IsFP4 {
				k := uint64(max(spec.InDim, 1))
				var m uint64
				if len(node.inputs) > 0 {
					m = resolveElems(node.inputs[0].shape) / k
				}
				dt := node.shape.DType
				if m >= 2 && k >= 128 && k%128 == 0 && (dt == dtypes.BFloat16 || dt == dtypes.Float16 || dt == dtypes.Float32) {
					scratch = alignUp256(uintptr(m*k+m*(k/128)*4)) + min(alignUp256(uintptr(m*uint64(maxDim)*4*8)), uintptr(64<<20))
				} else if m >= 8 && !(m <= 512 && k >= 64 && k%64 == 0 && (dt == dtypes.BFloat16 || dt == dtypes.Float16)) {
					scratch = alignUp256(uintptr(uint64(maxDim)*k) * uintptr(max(dt.Size(), 2)))
				}
			} else {
				scratch = sumOut
				if spec.IsGGML {
					k := uint64(max(spec.InDim, 1))
					var m uint64
					if len(node.inputs) > 0 {
						m = resolveElems(node.inputs[0].shape) / k
					}
					if spec.QuantizedMatmul {
						if m <= 1 {
							scratch = alignUp256(uintptr((k / 32) * 40))
						} else {
							scratch += alignUp256(uintptr(m*k + (m*k/32)*8))
							scratch += min(alignUp256(sumOut*12), uintptr(16<<20))
						}
					} else if m >= 16 {
						scratch += alignUp256(uintptr(uint64(spec.TotalOut)*k) * uintptr(max(node.shape.DType.Size(), 2)))
						if len(node.inputs) > 0 {
							scratch += alignUp256(resolveBytes(node.inputs[0].shape))
						}
					}
				} else if spec.IsLinear4Bit && len(node.inputs) > 0 {
					scratch += alignUp256(resolveBytes(node.inputs[0].shape) * 2)
				}
			}
		} else if spec, ok := cf.fusedElemVM[step]; ok {
			var sumOut uintptr
			for _, id := range spec.OutIDs {
				b := resolveBytes(cf.nodes[id].shape)
				nodeBytes[id] = b
				sumOut += b
			}
			live += sumOut - nodeBytes[step]
		} else if mspec, ok := cf.fusedMultiElemVM[step]; ok {
			var sumOut uintptr
			for _, item := range mspec.Items {
				for _, id := range item.OutIDs {
					b := resolveBytes(cf.nodes[id].shape)
					nodeBytes[id] = b
					sumOut += b
				}
			}
			live += sumOut - nodeBytes[step]
		} else if rspec, ok := cf.fusedElemVMReduce[step]; ok {
			origStepBytes := nodeBytes[step]
			var sumOut uintptr
			stepKept := false
			for _, id := range rspec.SideOutIDs {
				b := resolveBytes(cf.nodes[id].shape)
				nodeBytes[id] = b
				sumOut += b
				if id == step {
					stepKept = true
				}
			}
			rb := resolveBytes(rspec.ReduceOutShape)
			nodeBytes[rspec.ReduceOutID] = rb
			sumOut += rb
			if !stepKept {
				nodeBytes[step] = 0
			}
			live += sumOut - origStepBytes
		} else if msSpec, ok := cf.fusedMultiSlice[step]; ok {
			var sumOut uintptr
			for _, id := range msSpec.OutIDs {
				b := resolveBytes(cf.nodes[id].shape)
				nodeBytes[id] = b
				sumOut += b
			}
			live += sumOut - nodeBytes[step]
		} else if qpSpec, ok := cf.fusedQKVPrep[step]; ok {
			var sumOut uintptr
			for _, id := range qpSpec.OutIDs() {
				b := resolveBytes(cf.nodes[id].shape)
				nodeBytes[id] = b
				sumOut += b
			}
			live += sumOut - nodeBytes[step]
		} else if c1dSpec, ok := cf.fusedConv1DStep[step]; ok {
			var sumOut uintptr
			for _, id := range c1dSpec.OutIDs() {
				b := resolveBytes(cf.nodes[id].shape)
				nodeBytes[id] = b
				sumOut += b
			}
			live += sumOut - nodeBytes[step]
		} else if lahSpec, ok := cf.fusedLinearAttnHist[step]; ok {
			var sumOut uintptr
			for _, id := range lahSpec.OutIDs() {
				b := resolveBytes(cf.nodes[id].shape)
				nodeBytes[id] = b
				sumOut += b
			}
			live += sumOut - nodeBytes[step]
		} else if node.opType == compute.OpTypeFusedLayerNorm {
			if p, ok := node.data.(fusedLayerNormParams); ok && isLayerNormWriteSum(p.ResidualMode) {
				sb := resolveBytes(cf.nodes[p.ResidualSumOutID].shape)
				nodeBytes[p.ResidualSumOutID] = sb
				live += sb
			}
		} else if node.opType == compute.OpTypeFusedDense && len(node.inputs) >= 2 {
			if p, ok := node.data.(fusedDenseParams); ok && p.HasColScale && cf.scaledDenseWeights[step] == nil {
				// Runtime parameter weight scaling scratch (W' + optional bias') is only used when K*4 < M.
				xShape := node.inputs[0].shape
				k := uint64(max(xShape.Dimensions[xShape.Rank()-1], 1))
				m := resolveElems(xShape) / k
				if k*4 < m {
					scratch = alignUp256(resolveBytes(node.inputs[1].shape)) + alignUp256(4096)
				}
			}
		} else if node.opType == compute.OpTypeFusedQuantizedDense && len(node.inputs) >= 2 {
			// Estimate actual scratch based on scheme and resolved M so M=1 decode / MMQ
			// don't reserve multi-GiB dequantization scratch for huge vocab/FFN weights.
			if qp, ok := node.data.(fusedQuantizedDenseParams); ok {
				k := uint64(max(qp.info.K, 1))
				n := uint64(max(qp.info.N, 1))
				m := resolveElems(node.inputs[0].shape) / k
				if qp.wScheme == compute.QuantGGML {
					if qp.quantizedMatmul {
						if m <= 1 {
							scratch = alignUp256(uintptr((k / 32) * 40))
						} else {
							scratch = alignUp256(uintptr(m*k+(m*k/32)*8)) + min(alignUp256(nodeBytes[step]*12), uintptr(16<<20))
						}
					} else if m >= 16 {
						scratch = alignUp256(uintptr(n*k)*uintptr(max(node.shape.DType.Size(), 2))) + alignUp256(resolveBytes(node.inputs[0].shape))
					}
				} else {
					needsDequant := m >= 8 || qp.colScaleIdx >= 0 || qp.residualIdx >= 0
					if qp.wScheme == compute.QuantLinear && qp.quantizedMatmul && !qp.xHasQuant && qp.colScaleIdx < 0 && qp.residualIdx < 0 && m >= 2 {
						// Ampere+ Linear MMQ path: SoA Q8_1 + Split-K partial.
						needsDequant = false
						scratch = alignUp256(uintptr(m*k+(m*k/32)*8)) + min(alignUp256(nodeBytes[step]*8), uintptr(16<<20))
					} else if qp.wScheme == compute.QuantFP4 && !qp.xHasQuant && qp.colScaleIdx < 0 && qp.residualIdx < 0 && m >= 2 && ((k >= 128 && k%128 == 0) || (m <= 512 && k >= 64 && k%64 == 0)) {
						// Direct FP4 Tensor-Core path (FP8 sm_89+ / BF16 sm_80+): SoA FP8 X + optional Split-K partial, zero wDeq.
						needsDequant = false
						scratch = alignUp256(uintptr(m*k+m*(k/128)*4)) + min(alignUp256(uintptr(m*n*4*8)), uintptr(64<<20))
					}
					if needsDequant {
						workElemBytes := uintptr(max(node.shape.DType.Size(), 2))
						if qp.xHasQuant {
							workElemBytes = 4
						}
						wDeqBytes := alignUp256(uintptr(n*k) * workElemBytes)
						scratch = wDeqBytes
						// Account for double-buffered CUDA Graph dequantization prefetch ring (capped at 32 MiB/slot).
						if wDeqBytes <= maxQuantPrefetchSlotBytes {
							scratch += 2 * wDeqBytes
						}
					}
					if qp.xHasQuant {
						// Pre-quantized Int8/Uint8 X dequantized to Float32 (4x expansion).
						scratch += alignUp256(resolveBytes(node.inputs[0].shape) * 4)
					}
				}
			}
		} else if node.opType == compute.OpTypeConvGeneral && len(node.inputs) >= 2 {
			if p, ok := node.data.(convGeneralParams); ok && node.shape.Rank() == 3 && p.ChannelGroupCount == 1 {
				// 1D NLC conv scratch: col2im (inDil > 1) allocates [B*inS, K*cOut]; im2col allocates [B*outS, K*cIn].
				kShape := node.inputs[1].shape
				if kShape.Rank() == 3 && !kShape.IsDynamic() {
					kSize := uintptr(kShape.Dimensions[p.Axes.KernelSpatial[0]])
					inBytes := resolveBytes(node.inputs[0].shape)
					outBytes := nodeBytes[step]
					if len(p.InputDilations) > 0 && p.InputDilations[0] > 1 {
						cIn := uintptr(max(kShape.Dimensions[p.Axes.KernelInputChannels], 1))
						cOut := uintptr(max(kShape.Dimensions[p.Axes.KernelOutputChannels], 1))
						scratch = alignUp256((inBytes / cIn) * kSize * cOut)
					} else if outBytes > 0 && kSize > 1 {
						cIn := uintptr(max(kShape.Dimensions[p.Axes.KernelInputChannels], 1))
						cOut := uintptr(max(kShape.Dimensions[p.Axes.KernelOutputChannels], 1))
						im2colEst := alignUp256((outBytes / cOut) * kSize * cIn)
						if cIn > 128 || im2colEst < (8<<20) {
							scratch = im2colEst
						}
					}
				}
			} else if p, ok := node.data.(convGeneralParams); ok && node.shape.Rank() == 4 && p.ChannelGroupCount <= 1 {
				// 2D transposed conv col2im scratch: [B*inH*inW, kH*kW*cOut].
				hasInDil := false
				for _, d := range p.InputDilations {
					if d > 1 {
						hasInDil = true
						break
					}
				}
				kShape := node.inputs[1].shape
				if hasInDil && kShape.Rank() == 4 && !kShape.IsDynamic() && len(p.Axes.KernelSpatial) == 2 {
					kSp := uintptr(kShape.Dimensions[p.Axes.KernelSpatial[0]]) * uintptr(kShape.Dimensions[p.Axes.KernelSpatial[1]])
					inBytes := resolveBytes(node.inputs[0].shape)
					cIn := uintptr(max(kShape.Dimensions[p.Axes.KernelInputChannels], 1))
					cOut := uintptr(max(kShape.Dimensions[p.Axes.KernelOutputChannels], 1))
					scratch = alignUp256((inBytes / cIn) * kSp * cOut)
				}
			}
		} else if node.opType == compute.OpTypeFusedTopK {
			if p, ok := node.data.(fusedTopKParams); ok && p.k <= ptx.TopKMaxKernelK && len(node.inputs) > 0 {
				inShape := node.inputs[0].shape
				if p.axis >= 0 && p.axis < inShape.Rank() {
					axisDim := inShape.Dimensions[p.axis]
					if axisDim < 0 && p.axis < len(inShape.AxisNames) && axisBindings != nil {
						axisDim = axisBindings[inShape.AxisNames[p.axis]]
					}
					if axisDim >= 2048 {
						totalElems := resolveElems(inShape)
						totalSlices := totalElems / uint64(axisDim)
						if totalSlices > 0 && totalSlices <= 65535 {
							// Upper bound on Stage-1 partial candidates (numSplits <= 64):
							// partVals + partIdxs.
							maxSplits := min(uint64(axisDim)/1024, uint64(64))
							cands := totalSlices * maxSplits * uint64(p.k)
							scratch = alignUp256(uintptr(cands)*uintptr(inShape.DType.Size())) +
								alignUp256(uintptr(cands)*4)
						}
					}
				}
			}
		} else if node.opType == compute.OpTypeFusedScaledDotProductAttention {
			// BHSD transposes / attention scores OR Split-KV partial scratch (up to 32 MiB).
			scratch = nodeBytes[step]*4 + (4 << 20)
			if p, ok := node.data.(fusedSDPAParams); ok && len(node.inputs) >= 2 {
				qSh := node.inputs[0].shape
				kSh := node.inputs[1].shape
				if qSh.Rank() == 4 && kSh.Rank() == 4 {
					seqAxis := p.AxesLayout.SeqAxis()
					headsAxis := p.AxesLayout.HeadsAxis()
					qSeq := qSh.Dimensions[seqAxis]
					kvSeq := kSh.Dimensions[seqAxis]
					if qSeq < 0 && seqAxis < len(qSh.AxisNames) && axisBindings != nil {
						qSeq = axisBindings[qSh.AxisNames[seqAxis]]
					}
					if kvSeq < 0 && seqAxis < len(kSh.AxisNames) && axisBindings != nil {
						kvSeq = axisBindings[kSh.AxisNames[seqAxis]]
					}
					if qSeq >= 2 && qSeq < 64 && kvSeq >= 64 {
						headDim := max(qSh.Dimensions[3], 1)
						bDim := max(qSh.Dimensions[0], 1)
						nHeads := max(qSh.Dimensions[headsAxis], 1)
						totalRows := uint64(bDim) * uint64(nHeads) * uint64(qSeq)
						maxSplits := min(uint64((kvSeq+31)/32), uint64(128))
						partOut := alignUp256(uintptr(min(totalRows*maxSplits*uint64(headDim)*4, uint64(32<<20))))
						partStat := alignUp256(uintptr(totalRows * maxSplits * 4))
						splitScratch := partOut + 2*partStat
						if splitScratch > scratch {
							scratch = splitScratch
						}
					}
				}
			}
		} else if node.opType == compute.OpTypeFusedLinearAttention {
			// Optional Dk > 256 temporary state workspace when ReturnFinalState == false.
			if p, ok := node.data.(fusedLinearAttentionParams); ok && !p.ReturnFinalState && len(node.inputs) >= 3 {
				vShape := node.inputs[2].shape
				kShape := node.inputs[1].shape
				if kShape.Rank() == 4 && vShape.Rank() == 4 && kShape.Dimensions[3] > 256 {
					stateDT := dtypes.Float32
					if kShape.DType == dtypes.Float64 {
						stateDT = dtypes.Float64
					}
					headsAxis := p.AxesLayout.HeadsAxis()
					bDim := vShape.Dimensions[0]
					if bDim == shapes.DynamicDim {
						bDim = 1
					}
					scratch = alignUp256(uintptr(bDim*vShape.Dimensions[headsAxis]*kShape.Dimensions[3]*vShape.Dimensions[3]) * uintptr(stateDT.Size()))
				}
			}
		}
		if scratch > maxScratch {
			maxScratch = scratch
		}
		if live+scratch > peak {
			peak = live + scratch
		}

		// Release operands whose lastUse is this step.
		for _, in := range node.inputs {
			if cf.lastUse[in.id] == step && !cf.isOutput[in.id] && nodeBytes[in.id] > 0 {
				live -= nodeBytes[in.id]
				nodeBytes[in.id] = 0
			}
		}
	}

	// Add 25% fragmentation headroom + staged input prefix.
	total := alignUp256(stagedPrefix) + peak + peak/4 + maxScratch/4 + (64 << 10)
	return alignUp256(total)
}
