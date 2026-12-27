// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"os"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/driver"
)

const minForkEligibleNodes = 32

// graphForkScheduler forks independent pure-PTX elementwise tail chains (such as per-parameter
// AdamW / SGD / EMA optimizer updates) across a lane's auxiliary CUDA streams during CUDA Graph
// capture. This allows independent parameter updates to execute concurrently across SMs and
// overlap with remaining backward-pass convolutions/GEMMs on stream 0 inside the captured CUgraph.
//
// Memory safety invariants:
//  1. Only pure-PTX elementwise chains that do NOT feed any stream-0 heavy op (!feedsHeavyOp)
//     are forked, avoiding needless round-trip syncs on the forward/backward critical path.
//  2. graphCaptureArena.multiStream tags every free block with the stream that freed it so
//     each stream only recycles its own FIFO-ordered arena blocks.
//  3. Intermediates read on multiple streams are never recycled into the arena free-list.
//  4. Before overwriting a donated Parameter in-place on stream dstS, dstS explicitly waits
//     on every other stream that read that Parameter (eliminating WAR races).
type graphForkScheduler struct {
	api        *driver.API
	streams    [numGraphForkStreams + 1]driver.Stream
	events     [numGraphForkStreams + 1]driver.Event
	streamUsed [numGraphForkStreams + 1]bool
	streamStep [numGraphForkStreams + 1]int
	syncedStep [numGraphForkStreams + 1][numGraphForkStreams + 1]int

	nodeStream     []int // stream index [0..numGraphForkStreams] where node was produced
	nodeStep       []int // streamStep on nodeStream[id] when node was produced
	nodeReadStream []int // -1=unread, s>=0=only read on s, -2=read on multiple streams
	paramLastRead  [][numGraphForkStreams + 1]int
	feedsHeavy     []bool
	canFork        []bool
	isBwdConvFork  []bool
	hasBwdConvFork bool
	nextFork       int
}

func isForkBwdConvDKernel(node *irNode) bool {
	if node.opType != compute.OpTypeConvGeneral || node.shape.Rank() != 4 {
		return false
	}
	p := node.data.(convGeneralParams)
	if p.ChannelGroupCount != 1 || p.BatchGroupCount != 1 {
		return false
	}
	a := p.Axes
	return a.InputChannels == 0 && len(a.InputSpatial) == 2 && a.InputSpatial[0] == 1 && a.InputSpatial[1] == 2 && a.InputBatch == 3 &&
		a.KernelInputChannels == 0 && len(a.KernelSpatial) == 2 && a.KernelSpatial[0] == 1 && a.KernelSpatial[1] == 2 && a.KernelOutputChannels == 3 &&
		len(a.OutputSpatial) == 2 && a.OutputSpatial[0] == 0 && a.OutputSpatial[1] == 1 && a.OutputBatch == 2 && a.OutputChannels == 3
}

func isForkPurePTXOp(cf *compiledFunc, node *irNode) bool {
	if node.isMultiOutput || len(node.closureCaptures) > 0 {
		return false
	}
	if _, ok := cf.fusedGatedDense[node.id]; ok {
		return false
	}
	if _, ok := cf.fusedMultiDense[node.id]; ok {
		return false
	}
	if _, ok := cf.fusedMultiSlice[node.id]; ok {
		return false
	}
	if _, ok := cf.fusedQKVPrep[node.id]; ok {
		return false
	}
	if _, ok := cf.fusedConv1DStep[node.id]; ok {
		return false
	}
	if _, ok := cf.fusedLinearAttnHist[node.id]; ok {
		return false
	}
	if spec, ok := cf.fusedElemVMReduce[node.id]; ok {
		return !spec.InShape.IsDynamic() && spec.InShape.Size() > 1
	}
	if _, ok := cf.fusedElemVM[node.id]; ok {
		return !node.shape.IsDynamic() && node.shape.Size() > 1
	}
	if _, ok := cf.fusedMultiElemVM[node.id]; ok {
		return true
	}
	// Keep tiny shared scalar computations (e.g., Adam lr_t, bias-correction 1-beta^t,
	// global step counters) on stream 0 so independent per-parameter chains don't
	// collapse onto one fork stream by inheriting a shared scalar's stream.
	if !node.shape.IsDynamic() && node.shape.Size() <= 1 {
		return false
	}
	op := node.opType
	if isUnaryElementwiseOp(op) || isBinaryElementwiseOp(op) {
		return true
	}
	switch op {
	case compute.OpTypeConvertDType, compute.OpTypeWhere, compute.OpTypeClamp,
		compute.OpTypeFusedActivation, compute.OpTypeFusedActivationVJP,
		compute.OpTypeReduceSum:
		return true
	}
	return false
}

func isZeroCopyViewOp(op compute.OpType) bool {
	return op == compute.OpTypeReshape || op == compute.OpTypeBitcast || op == compute.OpTypeIdentity
}

// newGraphForkScheduler returns a multi-stream capture scheduler if lane is currently capturing
// a CUDA Graph and cf contains enough forkable pure-PTX tail ops (e.g., optimizer/EMA chains).
// Returns nil when single-stream capture should be used.
func newGraphForkScheduler(b *Backend, lane *execLane, cf *compiledFunc, baseStream driver.Stream, numParams int) *graphForkScheduler {
	if lane == nil || lane.activeArena == nil || len(lane.forkStreams) < numGraphForkStreams || len(lane.forkEvents) < numGraphForkStreams+1 {
		return nil
	}
	n := len(cf.nodes)
	if n < minForkEligibleNodes {
		return nil
	}

	// Backward reachability: mark every node that feeds any non-pure-PTX (stream-0) op.
	// ConvGeneral dKernel ops that have no stream-0 consumers (only feeding optimizer/outputs)
	// can run concurrently on dedicated stream 1 (forkStreams[0]) with its own cuBLAS/cuDNN handle.
	hasBwdHandles := lane.bwdCuBLASHandle != 0 || lane.bwdCuDNNHandle != 0
	feedsHeavy := make([]bool, n)
	eligible := make([]bool, n)
	bwdConvFork := make([]bool, n)
	hasBwdConv := false
	for step := n - 1; step >= 0; step-- {
		node := cf.nodes[step]
		if !cf.live[step] || node.parentNode != nil {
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
		isConst := node.opType == compute.OpTypeConstant || (len(cf.constHoisted) > step && cf.constHoisted[step])
		if node.opType == compute.OpTypeParameter || isConst || node.isCaptured {
			continue
		}
		// Propagate feedsHeavy from any additional outputs of multi-output fused ops back to lead step.
		if spec, ok := cf.fusedElemVM[step]; ok {
			for _, outID := range spec.OutIDs {
				if feedsHeavy[outID] {
					feedsHeavy[step] = true
					break
				}
			}
		} else if node.opType == compute.OpTypeFusedLayerNorm {
			if p, ok := node.data.(fusedLayerNormParams); ok && isLayerNormWriteSum(p.ResidualMode) && feedsHeavy[p.ResidualSumOutID] {
				feedsHeavy[step] = true
			}
		} else if mspec, ok := cf.fusedMultiElemVM[step]; ok {
			for _, item := range mspec.Items {
				for _, outID := range item.OutIDs {
					if feedsHeavy[outID] {
						feedsHeavy[step] = true
						break
					}
				}
				if feedsHeavy[step] {
					break
				}
			}
		} else if rspec, ok := cf.fusedElemVMReduce[step]; ok {
			if feedsHeavy[rspec.ReduceOutID] {
				feedsHeavy[step] = true
			} else {
				for _, outID := range rspec.SideOutIDs {
					if feedsHeavy[outID] {
						feedsHeavy[step] = true
						break
					}
				}
			}
		} else if mdSpec, ok := cf.fusedMultiDense[step]; ok {
			for _, memID := range mdSpec.MemberIDs {
				if feedsHeavy[memID] {
					feedsHeavy[step] = true
					break
				}
			}
		} else if msSpec, ok := cf.fusedMultiSlice[step]; ok {
			for _, outID := range msSpec.OutIDs {
				if feedsHeavy[outID] {
					feedsHeavy[step] = true
					break
				}
			}
		} else if qpSpec, ok := cf.fusedQKVPrep[step]; ok {
			for _, outID := range qpSpec.OutIDs() {
				if feedsHeavy[outID] {
					feedsHeavy[step] = true
					break
				}
			}
		} else if c1dSpec, ok := cf.fusedConv1DStep[step]; ok {
			for _, outID := range c1dSpec.OutIDs() {
				if feedsHeavy[outID] {
					feedsHeavy[step] = true
					break
				}
			}
		} else if lahSpec, ok := cf.fusedLinearAttnHist[step]; ok {
			for _, outID := range lahSpec.OutIDs() {
				if feedsHeavy[outID] {
					feedsHeavy[step] = true
					break
				}
			}
		}
		pure := isForkPurePTXOp(cf, node)
		view := isZeroCopyViewOp(node.opType)
		bwdConv := hasBwdHandles && !feedsHeavy[step] && isForkBwdConvDKernel(node)
		if !pure && !view && !bwdConv {
			feedsHeavy[step] = true
		}
		if feedsHeavy[step] || bwdConv {
			// Inputs to bwdConv (activations x and gradients dOut) are produced on stream 0,
			// so mark them feedsHeavy so they stay on stream 0.
			for _, in := range node.inputs {
				feedsHeavy[in.id] = true
			}
			for _, capList := range node.closureCaptures {
				for _, cn := range capList {
					feedsHeavy[cn.id] = true
				}
			}
		}
		if bwdConv {
			bwdConvFork[step] = true
			hasBwdConv = true
		} else if !feedsHeavy[step] && pure {
			eligible[step] = true
		}
	}

	eligibleCount := 0
	for _, ok := range eligible {
		if ok {
			eligibleCount++
		}
	}
	if eligibleCount < minForkEligibleNodes && !hasBwdConv {
		return nil
	}

	s := &graphForkScheduler{
		api:            b.api,
		nodeStream:     make([]int, n),
		nodeStep:       make([]int, n),
		nodeReadStream: make([]int, n),
		paramLastRead:  make([][numGraphForkStreams + 1]int, numParams),
		feedsHeavy:     feedsHeavy,
		canFork:        eligible,
		isBwdConvFork:  bwdConvFork,
		hasBwdConvFork: hasBwdConv,
	}
	for i := range s.nodeReadStream {
		s.nodeReadStream[i] = -1
	}
	s.streams[0] = baseStream
	s.streamUsed[0] = true
	for i := range numGraphForkStreams {
		s.streams[i+1] = lane.forkStreams[i]
	}
	for i := range numGraphForkStreams + 1 {
		s.events[i] = lane.forkEvents[i]
	}
	lane.activeArena.multiStream = true
	return s
}

func (s *graphForkScheduler) syncStreamFrom(dstIdx, srcIdx int) error {
	if dstIdx == srcIdx {
		return nil
	}
	if err := s.api.EventRecord(s.events[srcIdx], s.streams[srcIdx]); err != nil {
		return err
	}
	if err := s.api.StreamWaitEvent(s.streams[dstIdx], s.events[srcIdx]); err != nil {
		return err
	}
	s.syncedStep[dstIdx][srcIdx] = s.streamStep[srcIdx]
	s.streamUsed[dstIdx] = true
	return nil
}

// prepareStep selects the execution stream for node, inserts minimal cross-stream
// EventRecord/StreamWaitEvent edges for its inputs, and records read provenance.
func (s *graphForkScheduler) prepareStep(cf *compiledFunc, node *irNode) (driver.Stream, int, error) {
	isConst := node.opType == compute.OpTypeConstant || (len(cf.constHoisted) > node.id && cf.constHoisted[node.id])
	if node.opType == compute.OpTypeParameter || isConst || node.isCaptured {
		s.nodeStream[node.id] = 0
		s.nodeStep[node.id] = 0
		return s.streams[0], 0, nil
	}

	dstIdx := 0
	if isZeroCopyViewOp(node.opType) && len(node.inputs) == 1 {
		dstIdx = s.nodeStream[node.inputs[0].id]
	} else if s.isBwdConvFork[node.id] {
		// Dedicated backward-filter ConvGeneral stream (forkStreams[0] = index 1).
		dstIdx = 1
	} else if s.canFork[node.id] {
		// Stay on the same pure-PTX fork stream as an upstream non-scalar forked producer
		// (skipping stream 1 when stream 1 is reserved for bwdConv so optimizer ops don't
		// serialize behind dKernel convolutions).
		minPTXStream := 1
		if s.hasBwdConvFork && numGraphForkStreams >= 2 {
			minPTXStream = 2
		}
		inherited := 0
		for _, in := range node.inputs {
			if !in.shape.IsDynamic() && in.shape.Size() <= 1 {
				continue
			}
			if st := s.nodeStream[in.id]; st >= minPTXStream {
				inherited = st
				break
			}
		}
		if inherited >= minPTXStream {
			dstIdx = inherited
		} else {
			span := numGraphForkStreams - minPTXStream + 1
			dstIdx = minPTXStream + (s.nextFork % span)
			s.nextFork++
		}
	}

	// Ensure auxiliary stream joins the CUDA Graph capture via an edge from stream 0.
	if dstIdx > 0 && !s.streamUsed[dstIdx] {
		if err := s.syncStreamFrom(dstIdx, 0); err != nil {
			return 0, 0, err
		}
	}

	// Wait for any inputs produced on a different stream.
	for _, in := range node.inputs {
		srcIdx := s.nodeStream[in.id]
		reqStep := s.nodeStep[in.id]
		if srcIdx != dstIdx && reqStep > s.syncedStep[dstIdx][srcIdx] {
			if err := s.syncStreamFrom(dstIdx, srcIdx); err != nil {
				return 0, 0, err
			}
		}
		// Record which streams read this node (for safe arena recycling & donated-param WAR sync).
		if prev := s.nodeReadStream[in.id]; prev == -1 {
			s.nodeReadStream[in.id] = dstIdx
		} else if prev != dstIdx {
			s.nodeReadStream[in.id] = -2
		}
		if in.opType == compute.OpTypeParameter && in.paramIdx < len(s.paramLastRead) {
			s.paramLastRead[in.paramIdx][dstIdx] = s.streamStep[dstIdx] + 1
		}
	}

	s.nodeStream[node.id] = dstIdx
	return s.streams[dstIdx], dstIdx, nil
}

func (s *graphForkScheduler) feedsHeavyNode(id int) bool {
	return id >= 0 && id < len(s.feedsHeavy) && s.feedsHeavy[id]
}

func (s *graphForkScheduler) markNodeReadOnStream(in *irNode, streamIdx int) {
	if in == nil || in.id < 0 || in.id >= len(s.nodeReadStream) {
		return
	}
	if prev := s.nodeReadStream[in.id]; prev == -1 {
		s.nodeReadStream[in.id] = streamIdx
	} else if prev != streamIdx {
		s.nodeReadStream[in.id] = -2
	}
	if in.opType == compute.OpTypeParameter && in.paramIdx < len(s.paramLastRead) {
		if step := s.streamStep[streamIdx] + 2; step > s.paramLastRead[in.paramIdx][streamIdx] {
			s.paramLastRead[in.paramIdx][streamIdx] = step
		}
	}
}

func (s *graphForkScheduler) markProjectionOnStream(projID, streamIdx int) {
	if projID < 0 || projID >= len(s.nodeStream) {
		return
	}
	s.streamStep[streamIdx]++
	s.nodeStream[projID] = streamIdx
	s.nodeStep[projID] = s.streamStep[streamIdx]
}

// finishStep advances the execution step counter on dstIdx and records node's completion step.
func (s *graphForkScheduler) finishStep(cf *compiledFunc, node *irNode, dstIdx int) {
	if isZeroCopyViewOp(node.opType) && len(node.inputs) == 1 {
		s.nodeStep[node.id] = s.nodeStep[node.inputs[0].id]
		return
	}
	s.streamStep[dstIdx]++
	cur := s.streamStep[dstIdx]
	s.nodeStep[node.id] = cur
	for _, proj := range node.multiOutputs {
		// Preserve any projection explicitly placed on an auxiliary stream (e.g., FusedDenseVJP dW/dBias on stream 1).
		if s.nodeStream[proj.id] != 0 && s.nodeStep[proj.id] > 0 {
			continue
		}
		s.nodeStream[proj.id] = dstIdx
		s.nodeStep[proj.id] = cur
	}
	if spec, ok := cf.fusedElemVM[node.id]; ok {
		for _, outID := range spec.OutIDs {
			s.nodeStream[outID] = dstIdx
			s.nodeStep[outID] = cur
		}
	} else if mspec, ok := cf.fusedMultiElemVM[node.id]; ok {
		for _, item := range mspec.Items {
			for _, outID := range item.OutIDs {
				s.nodeStream[outID] = dstIdx
				s.nodeStep[outID] = cur
			}
		}
	} else if rspec, ok := cf.fusedElemVMReduce[node.id]; ok {
		for _, outID := range rspec.SideOutIDs {
			s.nodeStream[outID] = dstIdx
			s.nodeStep[outID] = cur
		}
		s.nodeStream[rspec.ReduceOutID] = dstIdx
		s.nodeStep[rspec.ReduceOutID] = cur
	} else if mdSpec, ok := cf.fusedMultiDense[node.id]; ok {
		for _, memID := range mdSpec.MemberIDs {
			s.nodeStream[memID] = dstIdx
			s.nodeStep[memID] = cur
		}
	} else if msSpec, ok := cf.fusedMultiSlice[node.id]; ok {
		for _, outID := range msSpec.OutIDs {
			s.nodeStream[outID] = dstIdx
			s.nodeStep[outID] = cur
		}
	} else if qpSpec, ok := cf.fusedQKVPrep[node.id]; ok {
		for _, outID := range qpSpec.OutIDs() {
			s.nodeStream[outID] = dstIdx
			s.nodeStep[outID] = cur
		}
	} else if c1dSpec, ok := cf.fusedConv1DStep[node.id]; ok {
		for _, outID := range c1dSpec.OutIDs() {
			s.nodeStream[outID] = dstIdx
			s.nodeStep[outID] = cur
		}
	} else if lahSpec, ok := cf.fusedLinearAttnHist[node.id]; ok {
		for _, outID := range lahSpec.OutIDs() {
			s.nodeStream[outID] = dstIdx
			s.nodeStep[outID] = cur
		}
	} else if node.opType == compute.OpTypeFusedLayerNorm {
		if p, ok := node.data.(fusedLayerNormParams); ok && isLayerNormWriteSum(p.ResidualMode) {
			s.nodeStream[p.ResidualSumOutID] = dstIdx
			s.nodeStep[p.ResidualSumOutID] = cur
		}
	}
}

// allowInPlaceReuse checks whether in can be safely overwritten in-place by an op running on dstIdx.
// For donated Parameters, inserts WAR sync edges from any other stream that previously read it.
func (s *graphForkScheduler) allowInPlaceReuse(in *irNode, dstIdx int) (bool, error) {
	if in.opType == compute.OpTypeParameter {
		if in.paramIdx < len(s.paramLastRead) {
			for srcIdx := range numGraphForkStreams + 1 {
				if srcIdx == dstIdx {
					continue
				}
				if readStep := s.paramLastRead[in.paramIdx][srcIdx]; readStep > s.syncedStep[dstIdx][srcIdx] {
					if err := s.syncStreamFrom(dstIdx, srcIdx); err != nil {
						return false, err
					}
				}
			}
		}
		return true, nil
	}
	// For intermediates, only allow in-place reuse when produced and read solely on dstIdx.
	return s.nodeStream[in.id] == dstIdx && (s.nodeReadStream[in.id] == dstIdx || s.nodeReadStream[in.id] == -1), nil
}

// canRecycleArenaBlock reports whether dead intermediate inID can be safely returned to dstIdx's
// arena free-list (true iff it was produced and consumed exclusively on dstIdx).
func (s *graphForkScheduler) canRecycleArenaBlock(inID, dstIdx int) bool {
	return s.nodeStream[inID] == dstIdx && (s.nodeReadStream[inID] == dstIdx || s.nodeReadStream[inID] == -1)
}

// joinAll synchronizes all auxiliary fork streams back onto stream 0 before StreamEndCapture.
func (s *graphForkScheduler) joinAll() error {
	if debugCUDAGraph {
		fmt.Fprintf(os.Stderr, "[cudagraph-fork] streamSteps=%v\n", s.streamStep)
	}
	for i := 1; i <= numGraphForkStreams; i++ {
		if s.streamUsed[i] {
			if err := s.syncStreamFrom(0, i); err != nil {
				return err
			}
		}
	}
	return nil
}
