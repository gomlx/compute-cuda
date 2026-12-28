// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"time"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/profile"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/xsync"
	"github.com/pkg/errors"
)

// Executable represents a compiled CUDA computation ready to run.
type Executable struct {
	backend            *Backend
	name               string
	mainFn             *compiledFunc
	compiledMap        map[*Function]*compiledFunc
	allCompiled        []*compiledFunc
	graphCaches        []*laneGraphCache                  // indexed by execLane.index (exclusively owned while lane is acquired)
	closureGraphCaches []map[*compiledFunc]*laneGraphCache // indexed by execLane.index, per captured closure (e.g. While body)

	lifecycle   xsync.Lifecycle
	trackHandle *xsync.WeakHandle[Executable]
}

var _ compute.Executable = (*Executable)(nil)

// Finalize releases resources associated with this executable.
// Finalize is goroutine-safe, idempotent, and safe to call after Backend.Finalize().
func (e *Executable) Finalize() {
	if e == nil {
		return
	}
	e.lifecycle.Finalize(func() {
		if e.trackHandle != nil {
			e.trackHandle.Untrack()
			e.trackHandle = nil
		}
		if e.backend != nil && e.backend.lifecycle.Enter() {
			e.destroyGraphsInContextLocked()
			e.backend.lifecycle.Leave()
		}
		for _, cf := range e.allCompiled {
			for id, cb := range cf.constBufs {
				_ = cb.Finalize()
				delete(cf.constBufs, id)
			}
			cf.constBufs = nil
			for id, mb := range cf.mergedWeights {
				_ = mb.Finalize()
				delete(cf.mergedWeights, id)
			}
			cf.mergedWeights = nil
			for id, sb := range cf.scaledDenseWeights {
				_ = sb.Finalize()
				delete(cf.scaledDenseWeights, id)
			}
			cf.scaledDenseWeights = nil
			for id, sb := range cf.scaledDenseBias {
				_ = sb.Finalize()
				delete(cf.scaledDenseBias, id)
			}
			cf.scaledDenseBias = nil
			for id, sb := range cf.scaledNormGamma {
				_ = sb.Finalize()
				delete(cf.scaledNormGamma, id)
			}
			cf.scaledNormGamma = nil
		}
		e.allCompiled = nil
		e.compiledMap = nil
	})
}

// finalizeFromBackend is called exclusively from Backend.Finalize() while the CUDA primary
// context is still alive (after all Execute() calls have exited) so cached CUgraphExec handles
// are destroyed before devCtx.Release().
func (e *Executable) finalizeFromBackend() {
	if e == nil {
		return
	}
	e.lifecycle.Finalize(func() {
		if e.trackHandle != nil {
			e.trackHandle.Untrack()
			e.trackHandle = nil
		}
		e.destroyGraphsInContextLocked()
		for _, cf := range e.allCompiled {
			for id, cb := range cf.constBufs {
				_ = cb.Finalize()
				delete(cf.constBufs, id)
			}
			cf.constBufs = nil
			for id, mb := range cf.mergedWeights {
				_ = mb.Finalize()
				delete(cf.mergedWeights, id)
			}
			cf.mergedWeights = nil
			for id, sb := range cf.scaledDenseWeights {
				_ = sb.Finalize()
				delete(cf.scaledDenseWeights, id)
			}
			cf.scaledDenseWeights = nil
			for id, sb := range cf.scaledDenseBias {
				_ = sb.Finalize()
				delete(cf.scaledDenseBias, id)
			}
			cf.scaledDenseBias = nil
			for id, sb := range cf.scaledNormGamma {
				_ = sb.Finalize()
				delete(cf.scaledNormGamma, id)
			}
			cf.scaledNormGamma = nil
		}
		e.allCompiled = nil
		e.compiledMap = nil
	})
}

// Inputs returns the parameter names and shapes in order of creation.
func (e *Executable) Inputs() ([]string, []shapes.Shape) {
	return e.mainFn.inputNames, e.mainFn.inputShapes
}

// Outputs returns the output shapes in order passed to Function.Return.
func (e *Executable) Outputs() []shapes.Shape {
	return e.mainFn.outputShapes
}

// Execute runs the compiled computation on the GPU.
func (e *Executable) Execute(inputs []compute.Buffer, donate []bool, defaultDevice compute.DeviceNum) ([]compute.Buffer, error) {
	if !e.backend.lifecycle.Enter() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Executable.Execute(%q)", BackendName, e.name)
	}
	defer e.backend.lifecycle.Leave()
	if !e.lifecycle.Enter() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Executable %q is finalized", BackendName, e.name)
	}
	defer e.lifecycle.Leave()

	// Helper to finalize all donated input buffers even if validation or execution fails
	// (required by compute.Executable contract).
	finalizeDonated := func(consumed []bool) {
		for i, in := range inputs {
			if i < len(donate) && donate[i] && (consumed == nil || !consumed[i]) {
				if buf, ok := in.(*Buffer); ok && buf != nil {
					_ = buf.finalizeLocked()
				}
			}
		}
	}

	if len(inputs) != len(e.mainFn.inputShapes) {
		finalizeDonated(nil)
		return nil, errors.Errorf("backend %q: Executable %q expected %d inputs, got %d",
			BackendName, e.name, len(e.mainFn.inputShapes), len(inputs))
	}

	cudaInputs := make([]*Buffer, len(inputs))
	for i, in := range inputs {
		buf, ok := in.(*Buffer)
		if !ok || buf == nil {
			finalizeDonated(nil)
			return nil, errors.Errorf("backend %q: Executable %q input %d is not a CUDA buffer (%T)", BackendName, e.name, i, in)
		}
		if buf.backend != e.backend {
			finalizeDonated(nil)
			return nil, errors.Errorf("backend %q: Executable %q input %d belongs to a different backend", BackendName, e.name, i)
		}
		if _, err := buf.devicePtrLocked(); err != nil {
			finalizeDonated(nil)
			return nil, errors.Wrapf(err, "backend %q: Executable %q input %d", BackendName, e.name, i)
		}
		cudaInputs[i] = buf
	}
	if err := validateDynamicInputs(e.name, e.mainFn.inputNames, e.mainFn.inputShapes, cudaInputs); err != nil {
		finalizeDonated(nil)
		return nil, err
	}

	b := e.backend
	deviceNum := compute.DeviceNum(b.cfg.deviceOrdinal)
	consumedDonate := make([]bool, len(inputs))

	var outBufs []*Buffer
	var profSteps []profStep
	var profStepsPtr *[]profStep
	profSess := b.profileSession.Load()
	var (
		profTok       profile.ExecToken
		profRecording bool
		profStartNs   int64
		profStartWall time.Time
		profBaseEv    driver.Event
	)
	if profSess != nil {
		profTok, profRecording = profSess.BeginExecution(e.name)
		if profRecording {
			profStartNs = profSess.NowNs()
			profStartWall = time.Now()
		}
	}
	if b.profiler != nil || profRecording {
		profStepsPtr = &profSteps
	}
	lane := b.acquireExecLane()
	defer b.releaseExecLane(lane)
	execErr := b.devCtx.WithContext(func() error {
		stream := lane.stream
		cachedWeights, cwErr := e.resolveCachedWeightsInContext(e.mainFn, cudaInputs, donate, deviceNum, stream)
		if cwErr != nil {
			return cwErr
		}
		if len(cachedWeights) > 0 {
			defer func() {
				for _, cw := range cachedWeights {
					_ = cw.finalizeOnStreamInContextLocked(stream)
				}
			}()
		}
		var err error
		if b.cfg.useCUDAGraph && b.api.HasGraphAPI() && e.mainFn.graphCapturable && b.profiler == nil && !profRecording {
			var handled bool
			outBufs, handled, err = e.execWithCUDAGraphInContext(lane, cudaInputs, donate, cachedWeights, deviceNum, consumedDonate)
			if err != nil {
				return err
			}
			if handled {
				return b.api.StreamSynchronize(stream)
			}
		}
		if profRecording && profSess.Config().TimelineLevel >= profile.TimelineOps {
			if ev, evErr := b.api.EventCreate(driver.EventDefault); evErr == nil {
				if b.api.EventRecord(ev, stream) == nil {
					profBaseEv = ev
				} else {
					_ = b.api.EventDestroy(ev)
				}
			}
		}
		outBufs, err = e.execFuncInContextWithProf(e.mainFn, cudaInputs, donate, nil, cachedWeights, deviceNum, stream, consumedDonate, profStepsPtr)
		if err != nil {
			if profBaseEv != 0 {
				_ = b.api.EventDestroy(profBaseEv)
			}
			for _, st := range profSteps {
				_ = b.api.EventDestroy(st.start)
				_ = b.api.EventDestroy(st.end)
			}
			return err
		}
		if err := b.api.StreamSynchronize(stream); err != nil {
			if profBaseEv != 0 {
				_ = b.api.EventDestroy(profBaseEv)
			}
			for _, st := range profSteps {
				_ = b.api.EventDestroy(st.start)
				_ = b.api.EventDestroy(st.end)
			}
			return err
		}
		if profRecording {
			execWall := time.Since(profStartWall)
			// If b.profiler is also active, let b.profiler destroy the events after reading them.
			recordCUDAProfStepsToSession(b.api, profSess, e.name, profStartNs, profBaseEv, profSteps, b.profiler == nil)
			if profBaseEv != 0 {
				_ = b.api.EventDestroy(profBaseEv)
			}
			profSess.EndExecution(profTok, execWall.Nanoseconds(), 0)
		}
		if b.profiler != nil && len(profSteps) > 0 {
			b.profiler.record(b.api, profSteps)
		}
		return nil
	})
	if execErr != nil {
		finalizeDonated(consumedDonate)
		return nil, execErr
	}
	finalizeDonated(consumedDonate)

	outputs := make([]compute.Buffer, len(outBufs))
	for i, ob := range outBufs {
		ob.promoteToTrackedLocked()
		outputs[i] = ob
	}
	return outputs, nil
}

// execFuncInContext executes a compiled function or closure inside an active CUDA context on stream.
// Returned output buffers are always independently owned by the caller.
func (e *Executable) execFuncInContext(
	cf *compiledFunc,
	paramBufs []*Buffer,
	donate []bool,
	capturedBufs []*Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
	consumedDonateOpt ...[]bool,
) ([]*Buffer, error) {
	var consumedDonate []bool
	if len(consumedDonateOpt) > 0 {
		consumedDonate = consumedDonateOpt[0]
	}
	return e.execFuncInContextWithProf(cf, paramBufs, donate, capturedBufs, nil, deviceNum, stream, consumedDonate, nil)
}

func (e *Executable) execFuncInContextWithProf(
	cf *compiledFunc,
	paramBufs []*Buffer,
	donate []bool,
	capturedBufs []*Buffer,
	cachedWeights map[int]*Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
	consumedDonate []bool,
	profSteps *[]profStep,
) ([]*Buffer, error) {
	b := e.backend
	baseStream := stream
	if consumedDonate == nil {
		consumedDonate = make([]bool, len(paramBufs))
	}
	var forkSched *graphForkScheduler
	var quantPrefetch *quantDequantPrefetcher
	if profSteps == nil {
		if lane := b.laneForStream(baseStream); lane != nil && lane.activeArena != nil {
			forkSched = newGraphForkScheduler(b, lane, cf, baseStream, len(paramBufs))
			if forkSched == nil {
				quantPrefetch = newQuantDequantPrefetcher(b, lane, cf, donate, deviceNum, baseStream)
			}
		}
	}
	curStreamIdx := 0

	nodeBufs := make([]*Buffer, len(cf.nodes))
	owned := make([]bool, len(cf.nodes))
	var bf16CastCache map[int]*Buffer // ephemeral F32->BF16 casts shared across sibling FusedQuantizedDense calls
	var q8QuantCache map[int]*Buffer  // ephemeral SoA Q8_1 activations shared across sibling MMQ calls

	freeCastCache := func() {
		for id, cb := range bf16CastCache {
			_ = cb.finalizeOnStreamInContextLocked(baseStream)
			delete(bf16CastCache, id)
		}
		for id, qb := range q8QuantCache {
			_ = qb.finalizeOnStreamInContextLocked(baseStream)
			delete(q8QuantCache, id)
		}
	}

	cleanupOnErr := func() {
		if quantPrefetch != nil {
			_ = quantPrefetch.finish(baseStream)
		}
		freeCastCache()
		for id, buf := range nodeBufs {
			if buf != nil && owned[id] {
				_ = buf.finalizeOnStreamInContextLocked(baseStream)
				nodeBufs[id] = nil
			}
		}
	}

	// tryReuseInputLocked checks if any operand of node is a dead owned intermediate or a
	// donated input buffer with identical concrete shape and unique storage ownership (refs == 1)
	// that can be overwritten in-place.
	tryReuseInputLocked := func(step int, outShape shapes.Shape, candidates ...*irNode) *Buffer {
		for _, in := range candidates {
			if cf.lastUse[in.id] != step {
				continue
			}
			inBuf := nodeBufs[in.id]
			if inBuf == nil || !inBuf.shape.Equal(outShape) || !inBuf.isUniquelyOwnedLocked() {
				continue
			}
			if forkSched != nil {
				ok, rErr := forkSched.allowInPlaceReuse(in, curStreamIdx)
				if rErr != nil || !ok {
					continue
				}
			}
			if owned[in.id] && !cf.isOutput[in.id] {
				nodeBufs[in.id] = nil
				owned[in.id] = false
				inBuf.hasHostScalarInt = false
				inBuf.hasHostScalarBool = false
				inBuf.hostIntVec = nil
				return inBuf
			}
			if in.opType == compute.OpTypeParameter && !cf.isOutput[in.id] {
				pIdx := in.paramIdx
				if pIdx < len(donate) && donate[pIdx] && !consumedDonate[pIdx] && paramBufs[pIdx].isUniquelyOwnedLocked() {
					adopted, err := paramBufs[pIdx].adoptStorageLocked()
					if err == nil {
						if adopted.storage != nil {
							adopted.storage.version.Add(1)
						}
						consumedDonate[pIdx] = true
						adopted.hasHostScalarInt = false
						adopted.hasHostScalarBool = false
						adopted.hostIntVec = nil
						nodeBufs[in.id] = adopted
						return adopted
					}
				}
			}
		}
		return nil
	}

	// gatherInputs returns concrete input buffers for node using a stack array for <= 8 inputs.
	var inBufsStack [8]*Buffer
	gatherInputs := func(node *irNode) []*Buffer {
		n := len(node.inputs)
		if n == 0 {
			return nil
		}
		var res []*Buffer
		if n <= len(inBufsStack) {
			res = inBufsStack[:n]
		} else {
			res = make([]*Buffer, n)
		}
		for i, in := range node.inputs {
			res[i] = nodeBufs[in.id]
		}
		return res
	}

	// nodeOutShape computes the concrete runtime output shape for single-output nodes.
	nodeOutShape := func(step int, node *irNode, inBufs []*Buffer) (shapes.Shape, error) {
		if !cf.nodeHasDynamic[step] {
			return node.shape, nil
		}
		return resolveConcreteShape(node, inBufs)
	}

	// If cf has a capturable pre-control-flow prefix (e.g. an encoder before a While loop),
	// execute steps 0..prefixSplitStep-1 via a single CUDA Graph Launch and resume eagerly at prefixSplitStep.
	startStep := 0
	if cf.prefixCF != nil && profSteps == nil && b.cfg.useCUDAGraph && b.api.HasGraphAPI() {
		if lane := b.laneForStream(baseStream); lane != nil && lane.activeArena == nil {
			prefixOuts, prefixHostBufs, handled, pErr := e.execPrefixWithCUDAGraphInContext(cf.prefixCF, lane, paramBufs, donate, cachedWeights, deviceNum, consumedDonate)
			if pErr != nil {
				cleanupOnErr()
				return nil, pErr
			}
			if handled {
				splitStep := cf.prefixSplitStep
				for id := range splitStep {
					if !cf.live[id] || (cf.lastUse[id] < splitStep && !cf.isOutput[id]) {
						continue
					}
					n := cf.nodes[id]
					if n.opType == compute.OpTypeParameter {
						if !consumedDonate[n.paramIdx] {
							nodeBufs[id] = paramBufs[n.paramIdx]
							owned[id] = false
						}
					} else if cw, ok := cachedWeights[id]; ok {
						nodeBufs[id] = cw
						owned[id] = false
					} else if n.opType == compute.OpTypeConstant || (len(cf.constHoisted) > id && cf.constHoisted[id]) {
						nodeBufs[id] = cf.constBufs[id]
						owned[id] = false
					}
				}
				for j, outID := range cf.prefixCF.outputIDs {
					nodeBufs[outID] = prefixOuts[j]
					owned[outID] = true
				}
				for j, hID := range cf.prefixCF.prefixHostOutIDs {
					nodeBufs[hID] = prefixHostBufs[j]
					owned[hID] = false
				}
				startStep = splitStep
			}
		}
	}

	for step := startStep; step < len(cf.nodes); step++ {
		node := cf.nodes[step]
		if node.parentNode != nil || !cf.live[node.id] {
			continue
		}
		if _, skipped := cf.multiDenseSkipped[node.id]; skipped {
			continue
		}
		if _, skipped := cf.elemVMSkipped[node.id]; skipped {
			continue
		}
		if _, skipped := cf.multiSliceSkipped[node.id]; skipped {
			continue
		}
		if _, skipped := cf.qkvPrepSkipped[node.id]; skipped {
			continue
		}
		if _, skipped := cf.conv1DStepSkipped[node.id]; skipped {
			continue
		}
		if _, skipped := cf.linearAttnHistSkipped[node.id]; skipped {
			continue
		}
		if _, skipped := cf.layerNormSumSkipped[node.id]; skipped {
			continue
		}
		if node.isCaptured {
			nodeBufs[node.id] = capturedBufs[node.captureIdx]
			owned[node.id] = false
			continue
		}
		if cw, ok := cachedWeights[node.id]; ok {
			nodeBufs[node.id] = cw
			owned[node.id] = false
			continue
		}

		if forkSched != nil {
			var fErr error
			stream, curStreamIdx, fErr = forkSched.prepareStep(cf, node)
			if fErr != nil {
				cleanupOnErr()
				return nil, fErr
			}
		}

		var evStart driver.Event
		isConst := node.opType == compute.OpTypeConstant || (len(cf.constHoisted) > node.id && cf.constHoisted[node.id])
		isControlFlowContainer := node.opType == compute.OpTypeCall || node.opType == compute.OpTypeIf || node.opType == compute.OpTypeWhile
		if profSteps != nil && node.opType != compute.OpTypeParameter && !isConst && !isControlFlowContainer {
			if ev, evErr := b.api.EventCreate(driver.EventDefault); evErr == nil {
				if b.api.EventRecord(ev, stream) == nil {
					evStart = ev
				} else {
					_ = b.api.EventDestroy(ev)
				}
			}
		}

		var err error
		switch {
		case node.opType == compute.OpTypeParameter:
			nodeBufs[node.id] = paramBufs[node.paramIdx]
			owned[node.id] = false

		case isConst:
			nodeBufs[node.id] = cf.constBufs[node.id]
			owned[node.id] = false

		case cf.fusedLinearAttnHist != nil && cf.fusedLinearAttnHist[node.id].NumTokens >= 2:
			lahSpec := cf.fusedLinearAttnHist[node.id]
			inBufs := gatherInputs(node)
			newStateShape := cf.nodes[lahSpec.NewStateOutID].shape
			newStateBuf := tryReuseInputLocked(step, newStateShape, node.inputs[5])
			reusedState := newStateBuf != nil
			if reusedState {
				inBufs[5] = newStateBuf
			} else {
				var aErr error
				newStateBuf, aErr = b.newExecBufferOnStreamInContextLocked(deviceNum, newStateShape, stream)
				if aErr != nil {
					cleanupOnErr()
					return nil, aErr
				}
			}
			outShape := cf.nodes[lahSpec.OutID].shape
			outBuf, aErr := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if aErr != nil {
				_ = newStateBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, aErr
			}
			if err := e.execFusedLinearAttnHistInContext(lahSpec, inBufs, outBuf, newStateBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				_ = newStateBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			if !reusedState && newStateShape.Rank() == 5 && newStateShape.Dimensions[0] > lahSpec.NumTokens {
				// Preserve untouched tail history slots [NumTokens..histSlots-1] for non-donated DUS semantics.
				slotBytes := uintptr(newStateShape.ByteSize()) / uintptr(newStateShape.Dimensions[0])
				writtenBytes := uintptr(lahSpec.NumTokens) * slotBytes
				tailBytes := uintptr(newStateShape.ByteSize()) - writtenBytes
				srcPtr, pErr1 := inBufs[5].devicePtrLocked()
				dstPtr, pErr2 := newStateBuf.devicePtrLocked()
				if pErr1 != nil || pErr2 != nil {
					_ = outBuf.finalizeOnStreamInContextLocked(stream)
					_ = newStateBuf.finalizeOnStreamInContextLocked(stream)
					cleanupOnErr()
					if pErr1 != nil {
						return nil, pErr1
					}
					return nil, pErr2
				}
				if cErr := b.api.MemcpyDtoDAsync(dstPtr+driver.DevicePtr(writtenBytes), srcPtr+driver.DevicePtr(writtenBytes), tailBytes, stream); cErr != nil {
					_ = outBuf.finalizeOnStreamInContextLocked(stream)
					_ = newStateBuf.finalizeOnStreamInContextLocked(stream)
					cleanupOnErr()
					return nil, cErr
				}
			}
			nodeBufs[lahSpec.OutID] = outBuf
			owned[lahSpec.OutID] = true
			nodeBufs[lahSpec.NewStateOutID] = newStateBuf
			owned[lahSpec.NewStateOutID] = true

		case cf.fusedConv1DStep != nil && cf.fusedConv1DStep[node.id].K >= 2:
			c1dSpec := cf.fusedConv1DStep[node.id]
			convStateBuf := nodeBufs[node.inputs[0].id]
			x0Buf := nodeBufs[node.inputs[1].id]
			wBuf := nodeBufs[node.inputs[2].id]
			xBufs := [3]*Buffer{x0Buf, x0Buf, x0Buf}
			xNodes := [3]*irNode{node.inputs[1], node.inputs[1], node.inputs[1]}
			if c1dSpec.XConcatCount == 2 {
				xBufs[1] = nodeBufs[node.inputs[3].id]
				xBufs[2] = xBufs[1]
				xNodes[1] = node.inputs[3]
				xNodes[2] = node.inputs[3]
			} else if c1dSpec.XConcatCount == 3 {
				xBufs[1] = nodeBufs[node.inputs[3].id]
				xBufs[2] = nodeBufs[node.inputs[4].id]
				xNodes[1] = node.inputs[3]
				xNodes[2] = node.inputs[4]
			}
			var commitIdxBuf, writeOffBuf *Buffer
			if c1dSpec.HasCommitIdx {
				commitIdxBuf = nodeBufs[node.inputs[c1dSpec.CommitIdxInputIdx].id]
			}
			if c1dSpec.HasWriteOff {
				writeOffBuf = nodeBufs[node.inputs[c1dSpec.WriteOffInputIdx].id]
			}
			var newStateBuf *Buffer
			reusedConvState := false
			if c1dSpec.NewStateOutID >= 0 {
				newStateShape := cf.nodes[c1dSpec.NewStateOutID].shape
				newStateBuf = tryReuseInputLocked(step, newStateShape, node.inputs[0])
				if newStateBuf != nil {
					convStateBuf = newStateBuf
					reusedConvState = true
				} else {
					var aErr error
					newStateBuf, aErr = b.newExecBufferOnStreamInContextLocked(deviceNum, newStateShape, stream)
					if aErr != nil {
						cleanupOnErr()
						return nil, aErr
					}
				}
			}
			var outBufs [3]*Buffer
			nOuts := 1
			if c1dSpec.OutSplitCount >= 2 {
				nOuts = c1dSpec.OutSplitCount
			}
			allocConvOutErr := func(upto int) {
				for k := range upto {
					_ = outBufs[k].finalizeOnStreamInContextLocked(stream)
				}
				if newStateBuf != nil {
					_ = newStateBuf.finalizeOnStreamInContextLocked(stream)
				}
			}
			if c1dSpec.OutSplitCount >= 2 {
				for i := range c1dSpec.OutSplitCount {
					oShape := cf.nodes[c1dSpec.OutSplitIDs[i]].shape
					var ob *Buffer
					if c1dSpec.XConcatCount == c1dSpec.OutSplitCount && c1dSpec.XConcatDims[i] == c1dSpec.OutSplitDims[i] {
						ob = tryReuseInputLocked(step, oShape, xNodes[i])
						if ob != nil {
							xBufs[i] = ob
						}
					}
					if ob == nil {
						var aErr error
						ob, aErr = b.newExecBufferOnStreamInContextLocked(deviceNum, oShape, stream)
						if aErr != nil {
							allocConvOutErr(i)
							cleanupOnErr()
							return nil, aErr
						}
					}
					outBufs[i] = ob
				}
				for i := c1dSpec.OutSplitCount; i < 3; i++ {
					outBufs[i] = outBufs[c1dSpec.OutSplitCount-1]
				}
			} else {
				outShape := cf.nodes[c1dSpec.OutID].shape
				var ob *Buffer
				if c1dSpec.XConcatCount == 0 {
					ob = tryReuseInputLocked(step, outShape, node.inputs[1])
					if ob != nil {
						xBufs = [3]*Buffer{ob, ob, ob}
					}
				}
				if ob == nil {
					var aErr error
					ob, aErr = b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
					if aErr != nil {
						allocConvOutErr(0)
						cleanupOnErr()
						return nil, aErr
					}
				}
				outBufs = [3]*Buffer{ob, ob, ob}
			}
			if newStateBuf != nil && !reusedConvState && c1dSpec.HasWriteOff && c1dSpec.B == 1 && newStateBuf.shape.Rank() == 3 && newStateBuf.shape.Dimensions[1] > c1dSpec.NewStateLen {
				// Preserve all untouched frames on both sides of dynamic writeOff before kernel overwrites [writeOff..writeOff+NewStateLen-1].
				srcPtr, pErr1 := convStateBuf.devicePtrLocked()
				dstPtr, pErr2 := newStateBuf.devicePtrLocked()
				if pErr1 != nil || pErr2 != nil {
					allocConvOutErr(nOuts)
					cleanupOnErr()
					if pErr1 != nil {
						return nil, pErr1
					}
					return nil, pErr2
				}
				if cErr := b.api.MemcpyDtoDAsync(dstPtr, srcPtr, uintptr(newStateBuf.shape.ByteSize()), stream); cErr != nil {
					allocConvOutErr(nOuts)
					cleanupOnErr()
					return nil, cErr
				}
			}
			if err := e.execFusedConv1DStepInContext(c1dSpec, convStateBuf, xBufs, wBuf, commitIdxBuf, writeOffBuf, outBufs, newStateBuf, stream); err != nil {
				allocConvOutErr(nOuts)
				cleanupOnErr()
				return nil, err
			}
			if newStateBuf != nil && !reusedConvState && !c1dSpec.HasWriteOff && c1dSpec.B == 1 && newStateBuf.shape.Rank() == 3 && newStateBuf.shape.Dimensions[1] > c1dSpec.NewStateLen {
				// Preserve untouched tail frames [NewStateLen..StateLen-1] for non-donated DUS semantics.
				frameBytes := uintptr(newStateBuf.shape.ByteSize()) / uintptr(newStateBuf.shape.Dimensions[1])
				writtenBytes := uintptr(c1dSpec.NewStateLen) * frameBytes
				tailBytes := uintptr(newStateBuf.shape.ByteSize()) - writtenBytes
				srcPtr, pErr1 := convStateBuf.devicePtrLocked()
				dstPtr, pErr2 := newStateBuf.devicePtrLocked()
				if pErr1 != nil || pErr2 != nil {
					allocConvOutErr(nOuts)
					cleanupOnErr()
					if pErr1 != nil {
						return nil, pErr1
					}
					return nil, pErr2
				}
				if cErr := b.api.MemcpyDtoDAsync(dstPtr+driver.DevicePtr(writtenBytes), srcPtr+driver.DevicePtr(writtenBytes), tailBytes, stream); cErr != nil {
					allocConvOutErr(nOuts)
					cleanupOnErr()
					return nil, cErr
				}
			}
			if c1dSpec.OutSplitCount >= 2 {
				for i := range c1dSpec.OutSplitCount {
					oid := c1dSpec.OutSplitIDs[i]
					nodeBufs[oid] = outBufs[i]
					owned[oid] = true
				}
			} else {
				nodeBufs[c1dSpec.OutID] = outBufs[0]
				owned[c1dSpec.OutID] = true
			}
			if c1dSpec.NewStateOutID >= 0 {
				nodeBufs[c1dSpec.NewStateOutID] = newStateBuf
				owned[c1dSpec.NewStateOutID] = true
			}

		case cf.fusedElemVM != nil && cf.fusedElemVM[node.id].Prog.NumInsts > 0:
			spec := cf.fusedElemVM[node.id]
			inPtrs := make([]uint64, len(node.inputs))
			for i, in := range node.inputs {
				p, pErr := nodeBufs[in.id].devicePtrLocked()
				if pErr != nil {
					cleanupOnErr()
					return nil, pErr
				}
				inPtrs[i] = uint64(p)
			}
			var dynDims []int
			if spec.Shape.IsDynamic() {
				dynDims = nodeBufs[node.inputs[spec.FullShapeInputSlot].id].shape.Dimensions
			}
			outBufs := make([]*Buffer, len(spec.OutIDs))
			for outSlot := range spec.OutIDs {
				prefs := spec.ReusePrefs[outSlot]
				var prefNodes []*irNode
				if len(prefs) > 0 {
					prefNodes = make([]*irNode, len(prefs))
					for k, inSlot := range prefs {
						prefNodes[k] = node.inputs[inSlot]
					}
				}
				outShape := spec.OutShapes[outSlot]
				if dynDims != nil {
					outShape = shapes.Make(outShape.DType, dynDims...)
				}
				ob, aErr := e.allocElemVMOutputLocked(step, outShape, prefNodes, tryReuseInputLocked, deviceNum, stream)
				if aErr != nil {
					for j := range outSlot {
						_ = outBufs[j].finalizeOnStreamInContextLocked(stream)
					}
					cleanupOnErr()
					return nil, aErr
				}
				outBufs[outSlot] = ob
			}
			if err = e.execFusedElemVMInContext(spec, inPtrs, outBufs, stream); err != nil {
				for _, ob := range outBufs {
					_ = ob.finalizeOnStreamInContextLocked(stream)
				}
				cleanupOnErr()
				return nil, err
			}
			for outSlot, outID := range spec.OutIDs {
				nodeBufs[outID] = outBufs[outSlot]
				owned[outID] = true
			}

		case cf.fusedMultiElemVM != nil && len(cf.fusedMultiElemVM[node.id].Items) > 0:
			mspec := cf.fusedMultiElemVM[node.id]
			inPtrs := make([]uint64, len(node.inputs))
			for i, in := range node.inputs {
				p, pErr := nodeBufs[in.id].devicePtrLocked()
				if pErr != nil {
					cleanupOnErr()
					return nil, pErr
				}
				inPtrs[i] = uint64(p)
			}
			itemOutBufs := make([][]*Buffer, len(mspec.Items))
			var allocCleanup []*Buffer
			for itemI, item := range mspec.Items {
				obs := make([]*Buffer, len(item.OutIDs))
				for outSlot := range item.OutIDs {
					prefIDs := item.ReusePrefs[outSlot]
					var prefNodes []*irNode
					if len(prefIDs) > 0 {
						prefNodes = make([]*irNode, len(prefIDs))
						for k, id := range prefIDs {
							prefNodes[k] = cf.nodes[id]
						}
					}
					ob, aErr := e.allocElemVMOutputLocked(step, item.OutShapes[outSlot], prefNodes, tryReuseInputLocked, deviceNum, stream)
					if aErr != nil {
						for _, prev := range allocCleanup {
							_ = prev.finalizeOnStreamInContextLocked(stream)
						}
						cleanupOnErr()
						return nil, aErr
					}
					obs[outSlot] = ob
					allocCleanup = append(allocCleanup, ob)
				}
				itemOutBufs[itemI] = obs
			}
			if err = e.execFusedMultiElemVMInContext(mspec, inPtrs, itemOutBufs, stream); err != nil {
				for _, prev := range allocCleanup {
					_ = prev.finalizeOnStreamInContextLocked(stream)
				}
				cleanupOnErr()
				return nil, err
			}
			for itemI, item := range mspec.Items {
				for outSlot, outID := range item.OutIDs {
					nodeBufs[outID] = itemOutBufs[itemI][outSlot]
					owned[outID] = true
				}
			}

		case cf.fusedElemVMReduce != nil && cf.fusedElemVMReduce[node.id].Prog.NumInsts > 0:
			rspec := cf.fusedElemVMReduce[node.id]
			inPtrs := make([]uint64, len(node.inputs))
			for i, in := range node.inputs {
				p, pErr := nodeBufs[in.id].devicePtrLocked()
				if pErr != nil {
					cleanupOnErr()
					return nil, pErr
				}
				inPtrs[i] = uint64(p)
			}
			var sideOutBufs []*Buffer
			if len(rspec.SideOutIDs) > 0 {
				sideOutBufs = make([]*Buffer, len(rspec.SideOutIDs))
				for outSlot := range rspec.SideOutIDs {
					prefs := rspec.SideReusePrefs[outSlot]
					var prefNodes []*irNode
					if len(prefs) > 0 {
						prefNodes = make([]*irNode, len(prefs))
						for k, inSlot := range prefs {
							prefNodes[k] = node.inputs[inSlot]
						}
					}
					ob, aErr := e.allocElemVMOutputLocked(step, rspec.SideOutShapes[outSlot], prefNodes, tryReuseInputLocked, deviceNum, stream)
					if aErr != nil {
						for j := range outSlot {
							_ = sideOutBufs[j].finalizeOnStreamInContextLocked(stream)
						}
						cleanupOnErr()
						return nil, aErr
					}
					sideOutBufs[outSlot] = ob
				}
			}
			reduceOutBuf, aErr := b.newExecBufferOnStreamInContextLocked(deviceNum, rspec.ReduceOutShape, stream)
			if aErr != nil {
				for _, ob := range sideOutBufs {
					_ = ob.finalizeOnStreamInContextLocked(stream)
				}
				cleanupOnErr()
				return nil, aErr
			}
			if err = e.execFusedElemVMReduceInContext(rspec, inPtrs, sideOutBufs, reduceOutBuf, stream); err != nil {
				_ = reduceOutBuf.finalizeOnStreamInContextLocked(stream)
				for _, ob := range sideOutBufs {
					_ = ob.finalizeOnStreamInContextLocked(stream)
				}
				cleanupOnErr()
				return nil, err
			}
			for outSlot, outID := range rspec.SideOutIDs {
				nodeBufs[outID] = sideOutBufs[outSlot]
				owned[outID] = true
			}
			nodeBufs[rspec.ReduceOutID] = reduceOutBuf
			owned[rspec.ReduceOutID] = true

		case isUnaryElementwiseOp(node.opType):
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			var hostScalarBoolVal bool
			var hasHostScalarBool bool
			var hostScalarFloatVal float64
			var hasHostScalarFloat bool
			if node.opType == compute.OpTypeLogicalNot && outShape.Size() == 1 && outShape.DType == dtypes.Bool && inBufs[0].hasHostScalarBool {
				hostScalarBoolVal = !inBufs[0].hostScalarBool
				hasHostScalarBool = true
			} else if outShape.Size() == 1 && (outShape.DType == dtypes.Float32 || outShape.DType == dtypes.Float64) && inBufs[0].hasHostScalarFloat {
				hostScalarFloatVal, hasHostScalarFloat = evalHostScalarFloatUnary(node.opType, outShape.DType, inBufs[0].hostScalarFloat)
			}
			if hasHostScalarBool && cf.hostOnly != nil && cf.hostOnly[node.id] {
				nodeBufs[node.id] = &Buffer{
					backend:           b,
					shape:             outShape,
					deviceNum:         deviceNum,
					hasHostScalarBool: true,
					hostScalarBool:    hostScalarBoolVal,
				}
				owned[node.id] = true
				break
			}
			if hasHostScalarFloat && cf.hostOnly != nil && cf.hostOnly[node.id] {
				nodeBufs[node.id] = &Buffer{
					backend:            b,
					shape:              outShape,
					deviceNum:          deviceNum,
					hasHostScalarFloat: true,
					hostScalarFloat:    hostScalarFloatVal,
				}
				owned[node.id] = true
				break
			}
			var outBuf *Buffer
			if inBufs[0].shape.DType == outShape.DType {
				outBuf = tryReuseInputLocked(step, outShape, node.inputs[0])
			}
			inBuf := nodeBufs[node.inputs[0].id]
			if outBuf == nil {
				outBuf, err = b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
				if err != nil {
					cleanupOnErr()
					return nil, err
				}
			}
			if inBuf == nil {
				inBuf = outBuf
			}
			if err = e.execUnaryInContext(node.opType, inBuf, outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			if hasHostScalarBool {
				outBuf.hasHostScalarBool = true
				outBuf.hostScalarBool = hostScalarBoolVal
			}
			if hasHostScalarFloat {
				outBuf.hasHostScalarFloat = true
				outBuf.hostScalarFloat = hostScalarFloatVal
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case isBinaryElementwiseOp(node.opType):
			if gdSpec, isGD := cf.fusedGatedDense[node.id]; isGD {
				xNodeID := node.inputs[0].id
				xBuf := nodeBufs[xNodeID]
				outShape := makeDenseOutShape(xBuf.shape, gdSpec.HalfDim)
				outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
				if err != nil {
					cleanupOnErr()
					return nil, err
				}
				if gdSpec.IsFP4 {
					inBufs := make([]*Buffer, len(node.inputs))
					for i, in := range node.inputs {
						if buf := nodeBufs[in.id]; buf != nil {
							inBufs[i] = buf
						} else if cb, ok := cf.constBufs[in.id]; ok && cb != nil {
							inBufs[i] = cb
						} else if in.opType == compute.OpTypeParameter {
							inBufs[i] = paramBufs[in.paramIdx]
						}
					}
					if err = e.execFusedGatedFP4InContext(gdSpec, inBufs, outBuf, deviceNum, stream); err != nil {
						_ = outBuf.finalizeOnStreamInContextLocked(stream)
						cleanupOnErr()
						return nil, err
					}
				} else {
					var xQ8Cached *Buffer
					if q8QuantCache != nil {
						q8Key := xNodeID
						if cf.q8RootID != nil {
							q8Key = cf.q8RootID[xNodeID]
						}
						xQ8Cached = q8QuantCache[q8Key]
					}
					var gdQ8Buf *Buffer
					var gdQ8Mode uint8
					if cf.lnEmitQ8SoA != nil {
						gdQ8Mode = cf.lnEmitQ8SoA[node.id]
					}
					if gdQ8Mode == q8EmitQ8_1 && !outBuf.shape.IsZeroSize() {
						totalBytes := q8BufferBytes(gdQ8Mode, uint64(outBuf.shape.Size()))
						var qErr error
						gdQ8Buf, qErr = b.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dtypes.Uint8, int(totalBytes)), stream)
						if qErr != nil {
							_ = outBuf.finalizeOnStreamInContextLocked(stream)
							cleanupOnErr()
							return nil, qErr
						}
					}
					var gdQ8Written bool
					mergedW := cf.mergedWeights[node.id]
					var wGateBuf, wUpBuf *Buffer
					if mergedW == nil {
						wGateBuf = cf.constBufs[node.inputs[1].id]
						if wGateBuf == nil {
							wGateBuf = nodeBufs[node.inputs[1].id]
						}
						wUpBuf = cf.constBufs[node.inputs[2].id]
						if wUpBuf == nil {
							wUpBuf = nodeBufs[node.inputs[2].id]
						}
					}
					if gdQ8Written, err = e.execFusedGatedDenseInContext(gdSpec, xBuf, mergedW, wGateBuf, wUpBuf, outBuf, xQ8Cached, gdQ8Buf, deviceNum, stream); err != nil {
						if gdQ8Buf != nil {
							_ = gdQ8Buf.finalizeOnStreamInContextLocked(stream)
						}
						_ = outBuf.finalizeOnStreamInContextLocked(stream)
						cleanupOnErr()
						return nil, err
					}
					if gdQ8Buf != nil {
						if gdQ8Written {
							if q8QuantCache == nil {
								q8QuantCache = make(map[int]*Buffer)
							}
							q8QuantCache[node.id] = gdQ8Buf
						} else {
							_ = gdQ8Buf.finalizeOnStreamInContextLocked(stream)
						}
					}
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true
				break
			}
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			var hostScalarVal int64
			var hasHostScalar bool
			var hostVecVal []int64
			var hostScalarBoolVal bool
			var hasHostScalarBool bool
			var hostScalarFloatVal float64
			var hasHostScalarFloat bool
			if outShape.Size() == 1 && outShape.DType.IsInt() && inBufs[0].hasHostScalarInt && inBufs[1].hasHostScalarInt {
				hostScalarVal, hasHostScalar = evalHostScalarIntBinary(node.opType, outShape.DType, inBufs[0].hostScalarInt, inBufs[1].hostScalarInt)
			} else if outShape.Rank() == 1 && outShape.Size() > 1 && outShape.Size() <= maxHostIntVecLen && outShape.DType.IsInt() {
				if v, ok := evalHostIntVecBinary(node.opType, outShape.DType, inBufs[0], inBufs[1], outShape.Size()); ok {
					hostVecVal = v
				}
			} else if outShape.Size() == 1 && (outShape.DType == dtypes.Float32 || outShape.DType == dtypes.Float64) &&
				inBufs[0].hasHostScalarFloat && inBufs[1].hasHostScalarFloat {
				hostScalarFloatVal, hasHostScalarFloat = evalHostScalarFloatBinary(node.opType, outShape.DType, inBufs[0].hostScalarFloat, inBufs[1].hostScalarFloat)
			} else if outShape.Size() == 1 && outShape.DType == dtypes.Bool {
				if inBufs[0].hasHostScalarInt && inBufs[1].hasHostScalarInt && inBufs[0].shape.DType == inBufs[1].shape.DType {
					hostScalarBoolVal, hasHostScalarBool = evalHostScalarIntCompare(node.opType, inBufs[0].hostScalarInt, inBufs[1].hostScalarInt)
				} else if inBufs[0].hasHostScalarBool && inBufs[1].hasHostScalarBool {
					hostScalarBoolVal, hasHostScalarBool = evalHostScalarBoolBinary(node.opType, inBufs[0].hostScalarBool, inBufs[1].hostScalarBool)
				}
			}
			if hasHostScalar && cf.hostOnly != nil && cf.hostOnly[node.id] {
				hb := &Buffer{
					backend:   b,
					shape:     outShape,
					deviceNum: deviceNum,
				}
				setBufferHostScalarInt(hb, hostScalarVal)
				nodeBufs[node.id] = hb
				owned[node.id] = true
				break
			}
			if hostVecVal != nil && cf.hostOnly != nil && cf.hostOnly[node.id] {
				hb := &Buffer{
					backend:   b,
					shape:     outShape,
					deviceNum: deviceNum,
				}
				setBufferHostIntVec(hb, hostVecVal)
				nodeBufs[node.id] = hb
				owned[node.id] = true
				break
			}
			if hasHostScalarFloat && cf.hostOnly != nil && cf.hostOnly[node.id] {
				nodeBufs[node.id] = &Buffer{
					backend:            b,
					shape:              outShape,
					deviceNum:          deviceNum,
					hasHostScalarFloat: true,
					hostScalarFloat:    hostScalarFloatVal,
				}
				owned[node.id] = true
				break
			}
			if hasHostScalarBool && cf.hostOnly != nil && cf.hostOnly[node.id] {
				nodeBufs[node.id] = &Buffer{
					backend:           b,
					shape:             outShape,
					deviceNum:         deviceNum,
					hasHostScalarBool: true,
					hostScalarBool:    hostScalarBoolVal,
				}
				owned[node.id] = true
				break
			}
			outBuf := tryReuseInputLocked(step, outShape, node.inputs[0], node.inputs[1])
			lhsBuf := nodeBufs[node.inputs[0].id]
			rhsBuf := nodeBufs[node.inputs[1].id]
			if outBuf == nil {
				outBuf, err = b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
				if err != nil {
					cleanupOnErr()
					return nil, err
				}
			}
			if lhsBuf == nil {
				lhsBuf = outBuf
			}
			if rhsBuf == nil {
				rhsBuf = outBuf
			}
			var actQ8Buf *Buffer
			var actQ8Written bool
			if actType, isFusedActMul := cf.fusedActMul[node.id]; isFusedActMul {
				if lhsBuf.shape.EqualDimensions(rhsBuf.shape) {
					var actQ8Mode uint8
					if cf.lnEmitQ8SoA != nil {
						actQ8Mode = cf.lnEmitQ8SoA[node.id]
					}
					if actQ8Mode != q8EmitNone {
						totalBytes := q8BufferBytes(actQ8Mode, uint64(outShape.Size()))
						actQ8Buf, err = b.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dtypes.Uint8, int(totalBytes)), stream)
					}
					if err == nil {
						actQ8Written, err = e.execFusedActMulInContext(actType, lhsBuf, rhsBuf, outBuf, actQ8Buf, actQ8Mode, stream)
					}
				} else {
					// Defensive fallback if unnamed dynamic axes broadcast at runtime: never drop activation.
					actBuf, aErr := b.newExecBufferOnStreamInContextLocked(deviceNum, lhsBuf.shape, stream)
					if aErr != nil {
						err = aErr
					} else {
						actNode := &irNode{
							opType: compute.OpTypeFusedActivation,
							shape:  lhsBuf.shape,
							data:   fusedActivationParams{Cfg: compute.ActivationConfig{Type: actType}},
						}
						if err = e.execFusedActivationInContext(actNode, lhsBuf, actBuf, stream); err == nil {
							err = e.execBinaryInContext(node.opType, actBuf, rhsBuf, outBuf, stream)
						}
						_ = actBuf.finalizeOnStreamInContextLocked(stream)
					}
				}
			} else {
				err = e.execBinaryInContext(node.opType, lhsBuf, rhsBuf, outBuf, stream)
			}
			if err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				if actQ8Buf != nil {
					_ = actQ8Buf.finalizeOnStreamInContextLocked(stream)
				}
				cleanupOnErr()
				return nil, err
			}
			if actQ8Buf != nil {
				if actQ8Written {
					if q8QuantCache == nil {
						q8QuantCache = make(map[int]*Buffer)
					}
					q8QuantCache[node.id] = actQ8Buf
				} else {
					_ = actQ8Buf.finalizeOnStreamInContextLocked(stream)
				}
			}
			if hasHostScalar {
				setBufferHostScalarInt(outBuf, hostScalarVal)
			} else if hostVecVal != nil {
				setBufferHostIntVec(outBuf, hostVecVal)
			}
			if hasHostScalarBool {
				outBuf.hasHostScalarBool = true
				outBuf.hostScalarBool = hostScalarBoolVal
			}
			if hasHostScalarFloat {
				outBuf.hasHostScalarFloat = true
				outBuf.hostScalarFloat = hostScalarFloatVal
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeWhere:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			var hasHostScalar bool
			var hostScalarVal int64
			if outShape.Size() == 1 && outShape.DType.IsInt() &&
				inBufs[0].hasHostScalarBool && inBufs[1].hasHostScalarInt && inBufs[2].hasHostScalarInt {
				hasHostScalar = true
				if inBufs[0].hostScalarBool {
					hostScalarVal = inBufs[1].hostScalarInt
				} else {
					hostScalarVal = inBufs[2].hostScalarInt
				}
			}
			if hasHostScalar && cf.hostOnly != nil && cf.hostOnly[node.id] {
				hb := &Buffer{
					backend:   b,
					shape:     outShape,
					deviceNum: deviceNum,
				}
				setBufferHostScalarInt(hb, hostScalarVal)
				nodeBufs[node.id] = hb
				owned[node.id] = true
				break
			}
			outBuf := tryReuseInputLocked(step, outShape, node.inputs[1], node.inputs[2])
			cBuf := nodeBufs[node.inputs[0].id]
			tBuf := nodeBufs[node.inputs[1].id]
			fBuf := nodeBufs[node.inputs[2].id]
			if outBuf == nil {
				outBuf, err = b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
				if err != nil {
					cleanupOnErr()
					return nil, err
				}
			}
			if tBuf == nil {
				tBuf = outBuf
			}
			if fBuf == nil {
				fBuf = outBuf
			}
			if err = e.execWhereInContext(cBuf, tBuf, fBuf, outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			if hasHostScalar {
				setBufferHostScalarInt(outBuf, hostScalarVal)
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeClamp:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf := tryReuseInputLocked(step, outShape, node.inputs[1], node.inputs[0], node.inputs[2])
			minBuf := nodeBufs[node.inputs[0].id]
			xBuf := nodeBufs[node.inputs[1].id]
			maxBuf := nodeBufs[node.inputs[2].id]
			if outBuf == nil {
				outBuf, err = b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
				if err != nil {
					cleanupOnErr()
					return nil, err
				}
			}
			if minBuf == nil {
				minBuf = outBuf
			}
			if xBuf == nil {
				xBuf = outBuf
			}
			if maxBuf == nil {
				maxBuf = outBuf
			}
			if err = e.execClampInContext(minBuf, xBuf, maxBuf, outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeConvertDType:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			var convHostScalar int64
			var hasConvHostScalar bool
			var convHostFloat float64
			var hasConvHostFloat bool
			var convHostVec []int64
			if outShape.Size() == 1 && outShape.DType.IsInt() {
				if inBufs[0].hasHostScalarInt {
					convHostScalar, hasConvHostScalar = convertHostScalarInt(outShape.DType, inBufs[0].hostScalarInt)
				} else if inBufs[0].hasHostScalarFloat {
					convHostScalar, hasConvHostScalar = convertHostFloatToScalarInt(outShape.DType, inBufs[0].hostScalarFloat)
				}
			} else if outShape.Size() == 1 && (outShape.DType == dtypes.Float32 || outShape.DType == dtypes.Float64) {
				if inBufs[0].hasHostScalarInt {
					convHostFloat = float64(inBufs[0].hostScalarInt)
					if outShape.DType == dtypes.Float32 {
						convHostFloat = float64(float32(convHostFloat))
					}
					hasConvHostFloat = true
				} else if inBufs[0].hasHostScalarFloat {
					convHostFloat = inBufs[0].hostScalarFloat
					if outShape.DType == dtypes.Float32 {
						convHostFloat = float64(float32(convHostFloat))
					}
					hasConvHostFloat = true
				}
			} else if outShape.Rank() == 1 && outShape.Size() > 1 && outShape.Size() <= maxHostIntVecLen &&
				outShape.DType.IsInt() && len(inBufs[0].hostIntVec) == outShape.Size() {
				vec := make([]int64, outShape.Size())
				okAll := true
				for i, v := range inBufs[0].hostIntVec {
					cv, ok := convertHostScalarInt(outShape.DType, v)
					if !ok {
						okAll = false
						break
					}
					vec[i] = cv
				}
				if okAll {
					convHostVec = vec
				}
			}
			if (hasConvHostScalar || hasConvHostFloat || convHostVec != nil) && cf.hostOnly != nil && cf.hostOnly[node.id] {
				hb := &Buffer{
					backend:   b,
					shape:     outShape,
					deviceNum: deviceNum,
				}
				if hasConvHostScalar {
					setBufferHostScalarInt(hb, convHostScalar)
				} else if hasConvHostFloat {
					hb.hasHostScalarFloat = true
					hb.hostScalarFloat = convHostFloat
				} else {
					setBufferHostIntVec(hb, convHostVec)
				}
				nodeBufs[node.id] = hb
				owned[node.id] = true
				break
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execConvertDTypeInContext(inBufs[0], outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			if hasConvHostScalar {
				setBufferHostScalarInt(outBuf, convHostScalar)
			} else if hasConvHostFloat {
				outBuf.hasHostScalarFloat = true
				outBuf.hostScalarFloat = convHostFloat
			} else if convHostVec != nil {
				setBufferHostIntVec(outBuf, convHostVec)
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeBitcast || node.opType == compute.OpTypeReshape ||
			node.opType == compute.OpTypeIdentity ||
			node.opType == compute.OpTypeOptimizationBarrier || node.opType == compute.OpTypeSchedulingBarrier:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			if node.opType == compute.OpTypeReshape && cf.hostOnly != nil && cf.hostOnly[node.id] {
				hostBuf := &Buffer{
					backend:   b,
					shape:     outShape,
					deviceNum: deviceNum,
				}
				propagateHostShapeMeta(hostBuf, inBufs[0])
				nodeBufs[node.id] = hostBuf
				owned[node.id] = true
				break
			}
			outBuf, err := inBufs[0].aliasWithShapeOffsetLocked(outShape, 0, false)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if node.opType != compute.OpTypeBitcast {
				propagateHostShapeMeta(outBuf, inBufs[0])
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeTranspose:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			tp := node.data.(transposeParams)
			if tp.scaleIdx == 0 && tp.resIdx == 0 && !outShape.IsZeroSize() && isIdentityPermIgnoringOnes(inBufs[0].shape.Dimensions, tp.permutation) {
				outBuf, err := inBufs[0].aliasWithShapeOffsetLocked(outShape, 0, false)
				if err != nil {
					cleanupOnErr()
					return nil, err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true
				break
			}
			var outBuf *Buffer
			if tp.resIdx > 0 && node.inputs[tp.resIdx].id != node.inputs[0].id {
				outBuf = tryReuseInputLocked(step, outShape, node.inputs[tp.resIdx])
				if outBuf != nil {
					// tryReuseInputLocked finalized the old donated/intermediate wrapper; point
					// inBufs[tp.resIdx] at the new wrapper owning the same backing storage.
					inBufs[tp.resIdx] = outBuf
				}
			}
			if outBuf == nil {
				var aErr error
				outBuf, aErr = b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
				if aErr != nil {
					cleanupOnErr()
					return nil, aErr
				}
			}
			if err = e.execTransposeInContext(node, inBufs, outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeBroadcastInDim:
			inBuf := nodeBufs[node.inputs[0].id]
			axes := node.data.(broadcastInDimParams).BroadcastAxes
			if isZeroCopyBroadcast(inBuf.shape, node.shape, axes) {
				outBuf, err := inBuf.aliasWithShapeOffsetLocked(node.shape, 0, false)
				if err != nil {
					cleanupOnErr()
					return nil, err
				}
				propagateHostShapeMeta(outBuf, inBuf)
				nodeBufs[node.id] = outBuf
				owned[node.id] = true
				break
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, node.shape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execBroadcastInDimInContext(node, inBuf, outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			if node.shape.Rank() == 1 && node.shape.Size() > 0 && node.shape.Size() <= maxHostIntVecLen &&
				inBuf.hasHostScalarInt && node.shape.DType == inBuf.shape.DType {
				vec := make([]int64, node.shape.Size())
				for i := range vec {
					vec[i] = inBuf.hostScalarInt
				}
				setBufferHostIntVec(outBuf, vec)
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case cf.fusedQKVPrep != nil && cf.fusedQKVPrep[node.id].SeqAxis != 0:
			qpSpec := cf.fusedQKVPrep[node.id]
			lookupBuf := func(id int) *Buffer {
				if id < 0 {
					return nil
				}
				if buf := nodeBufs[id]; buf != nil {
					return buf
				}
				if cb, ok := cf.constBufs[id]; ok {
					return cb
				}
				if n := cf.nodes[id]; n.opType == compute.OpTypeParameter {
					return paramBufs[n.paramIdx]
				}
				return nil
			}
			qInBuf := lookupBuf(qpSpec.QInID)
			kInBuf := lookupBuf(qpSpec.KInID)
			vInBuf := lookupBuf(qpSpec.VInID)
			qGammaBuf := lookupBuf(qpSpec.QGammaID)
			kGammaBuf := lookupBuf(qpSpec.KGammaID)
			cosBuf := lookupBuf(qpSpec.CosID)
			sinBuf := lookupBuf(qpSpec.SinID)
			posBuf := lookupBuf(qpSpec.PosID)
			var posBufs []*Buffer
			if len(qpSpec.PosIDs) > 0 {
				posBufs = make([]*Buffer, len(qpSpec.PosIDs))
				for i, pid := range qpSpec.PosIDs {
					posBufs[i] = lookupBuf(pid)
				}
			}

			resolveQKVOutShape := func(tmpl shapes.Shape, inBuf *Buffer) shapes.Shape {
				if !tmpl.IsDynamic() {
					return tmpl
				}
				sh := tmpl.Clone()
				dims := sh.Dimensions
				headAxis := 3 - qpSpec.SeqAxis
				if dims[0] < 0 {
					dims[0] = inBuf.shape.Dimensions[0]
				}
				if dims[qpSpec.SeqAxis] < 0 {
					denom := dims[0] * dims[headAxis] * dims[3]
					if denom > 0 {
						dims[qpSpec.SeqAxis] = inBuf.shape.Size() / denom
					}
				}
				return sh
			}
			var qOutBuf, kOutBuf, vOutBuf, kCacheCopySrc, vCacheCopySrc *Buffer
			cleanupQKV := func() {
				if qOutBuf != nil {
					_ = qOutBuf.finalizeOnStreamInContextLocked(stream)
				}
				if kOutBuf != nil {
					_ = kOutBuf.finalizeOnStreamInContextLocked(stream)
				}
				if vOutBuf != nil {
					_ = vOutBuf.finalizeOnStreamInContextLocked(stream)
				}
			}
			var aErr error
			if qpSpec.QOutID >= 0 {
				qOutShape := resolveQKVOutShape(cf.nodes[qpSpec.QOutID].shape, qInBuf)
				qOutBuf, aErr = b.newExecBufferOnStreamInContextLocked(deviceNum, qOutShape, stream)
				if aErr != nil {
					cleanupOnErr()
					return nil, aErr
				}
			}
			if qpSpec.HasKCache {
				kCacheOrig := lookupBuf(qpSpec.KCacheID)
				kOutShape := kCacheOrig.shape
				kOutBuf = tryReuseInputLocked(step, kOutShape, cf.nodes[qpSpec.KCacheID])
				if kOutBuf == nil {
					kOutBuf, aErr = b.newExecBufferOnStreamInContextLocked(deviceNum, kOutShape, stream)
					if aErr != nil {
						cleanupQKV()
						cleanupOnErr()
						return nil, aErr
					}
					kCacheCopySrc = kCacheOrig
				}
			} else if qpSpec.KOutID >= 0 {
				kOutShape := resolveQKVOutShape(cf.nodes[qpSpec.KOutID].shape, kInBuf)
				kOutBuf, aErr = b.newExecBufferOnStreamInContextLocked(deviceNum, kOutShape, stream)
				if aErr != nil {
					cleanupQKV()
					cleanupOnErr()
					return nil, aErr
				}
			}
			if qpSpec.HasVCache {
				vCacheOrig := lookupBuf(qpSpec.VCacheID)
				vOutShape := vCacheOrig.shape
				vOutBuf = tryReuseInputLocked(step, vOutShape, cf.nodes[qpSpec.VCacheID])
				if vOutBuf == nil {
					vOutBuf, aErr = b.newExecBufferOnStreamInContextLocked(deviceNum, vOutShape, stream)
					if aErr != nil {
						cleanupQKV()
						cleanupOnErr()
						return nil, aErr
					}
					vCacheCopySrc = vCacheOrig
				}
			}
			if err = e.execFusedQKVPrepInContext(
				qpSpec,
				qInBuf, kInBuf, vInBuf, qGammaBuf, kGammaBuf, cosBuf, sinBuf, posBuf, posBufs,
				qOutBuf, kOutBuf, vOutBuf,
				kCacheCopySrc, vCacheCopySrc,
				stream,
			); err != nil {
				cleanupQKV()
				cleanupOnErr()
				return nil, err
			}
			if qpSpec.QOutID >= 0 {
				nodeBufs[qpSpec.QOutID] = qOutBuf
				owned[qpSpec.QOutID] = true
			}
			if qpSpec.KOutID >= 0 {
				nodeBufs[qpSpec.KOutID] = kOutBuf
				owned[qpSpec.KOutID] = true
			}
			if qpSpec.HasVCache {
				nodeBufs[qpSpec.VOutID] = vOutBuf
				owned[qpSpec.VOutID] = true
			}

		case cf.fusedMultiSlice != nil && len(cf.fusedMultiSlice[node.id].OutIDs) > 0:
			msSpec := cf.fusedMultiSlice[node.id]
			srcBuf := nodeBufs[node.inputs[0].id]
			outBufs := make([]*Buffer, len(msSpec.OutIDs))
			for i, outShape := range msSpec.OutShapes {
				ob, aErr := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
				if aErr != nil {
					for j := range i {
						_ = outBufs[j].finalizeOnStreamInContextLocked(stream)
					}
					cleanupOnErr()
					return nil, aErr
				}
				outBufs[i] = ob
			}
			if err = e.execFusedMultiSliceInContext(msSpec, srcBuf, outBufs, stream); err != nil {
				for _, ob := range outBufs {
					_ = ob.finalizeOnStreamInContextLocked(stream)
				}
				cleanupOnErr()
				return nil, err
			}
			for i, outID := range msSpec.OutIDs {
				nodeBufs[outID] = outBufs[i]
				owned[outID] = true
			}

		case node.opType == compute.OpTypeSlice:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			sp := node.data.(sliceParams)
			var hostSliced []int64
			if outShape.Rank() == 1 && len(inBufs[0].hostIntVec) > 0 && outShape.DType == inBufs[0].shape.DType &&
				outShape.Size() <= maxHostIntVecLen && len(sp.Starts) == 1 && len(sp.Strides) == 1 {
				st := sp.Starts[0]
				lim := sp.Limits[0]
				if lim == shapes.DynamicDim {
					lim = len(inBufs[0].hostIntVec)
				}
				stride := sp.Strides[0]
				if stride > 0 && st >= 0 && lim <= len(inBufs[0].hostIntVec) {
					hostSliced = make([]int64, 0, outShape.Dimensions[0])
					for idx := st; idx < lim; idx += stride {
						hostSliced = append(hostSliced, inBufs[0].hostIntVec[idx])
					}
				}
			}
			if hostSliced != nil && cf.hostOnly != nil && cf.hostOnly[node.id] {
				hostBuf := &Buffer{
					backend:    b,
					shape:      outShape,
					deviceNum:  deviceNum,
					hostIntVec: hostSliced,
				}
				if len(hostSliced) == 1 {
					hostBuf.hasHostScalarInt = true
					hostBuf.hostScalarInt = hostSliced[0]
				}
				nodeBufs[node.id] = hostBuf
				owned[node.id] = true
				break
			}
			if byteOff, ok := contiguousSliceByteOffset(inBufs[0].shape, outShape, sp.Starts, sp.Limits, sp.Strides); ok {
				outBuf, err := inBufs[0].aliasWithShapeOffsetLocked(outShape, byteOff, false)
				if err != nil {
					cleanupOnErr()
					return nil, err
				}
				if hostSliced != nil {
					setBufferHostIntVec(outBuf, hostSliced)
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true
				break
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execSliceInContext(node, inBufs[0], outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			if hostSliced != nil {
				outBuf.hostIntVec = hostSliced
				if len(hostSliced) == 1 {
					outBuf.hasHostScalarInt = true
					outBuf.hostScalarInt = hostSliced[0]
				}
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeReverse:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execReverseInContext(node, inBufs[0], outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeConcatenate:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			var hostCat []int64
			if outShape.Rank() == 1 && outShape.DType.IsInt() && outShape.Size() <= maxHostIntVecLen {
				allHost := true
				for _, ib := range inBufs {
					if len(ib.hostIntVec) != ib.shape.Size() {
						allHost = false
						break
					}
				}
				if allHost {
					hostCat = make([]int64, 0, outShape.Size())
					for _, ib := range inBufs {
						hostCat = append(hostCat, ib.hostIntVec...)
					}
				}
			}
			if hostCat != nil && cf.hostOnly != nil && cf.hostOnly[node.id] {
				hostBuf := &Buffer{
					backend:    b,
					shape:      outShape,
					deviceNum:  deviceNum,
					hostIntVec: hostCat,
				}
				if len(hostCat) == 1 {
					hostBuf.hasHostScalarInt = true
					hostBuf.hostScalarInt = hostCat[0]
				}
				nodeBufs[node.id] = hostBuf
				owned[node.id] = true
				break
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execConcatenateInContext(node, inBufs, outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			if hostCat != nil {
				outBuf.hostIntVec = hostCat
				if len(hostCat) == 1 {
					outBuf.hasHostScalarInt = true
					outBuf.hostScalarInt = hostCat[0]
				}
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypePad:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execPadInContext(node, inBufs[0], inBufs[1], outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeIota:
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, node.shape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execIotaInContext(node, outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeGather:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			gp := node.data.(gatherParams)
			if gp.fused2D {
				outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
				if err != nil {
					cleanupOnErr()
					return nil, err
				}
				if err = e.execGather2DInContext(gp, inBufs[0], inBufs[1], inBufs[2], outBuf, stream); err != nil {
					_ = outBuf.finalizeOnStreamInContextLocked(stream)
					cleanupOnErr()
					return nil, err
				}
				nodeBufs[node.id] = outBuf
				owned[node.id] = true
				break
			}
			hostGathered, hasHostGathered := evalHostGather1D(gp, inBufs[0], inBufs[1], outShape)
			if hasHostGathered && cf.hostOnly != nil && cf.hostOnly[node.id] {
				hb := &Buffer{
					backend:   b,
					shape:     outShape,
					deviceNum: deviceNum,
				}
				if outShape.Rank() == 1 {
					setBufferHostIntVec(hb, hostGathered)
				} else {
					setBufferHostScalarInt(hb, hostGathered[0])
				}
				nodeBufs[node.id] = hb
				owned[node.id] = true
				break
			}
			// Zero-copy sub-buffer view for contiguous axis-0 Gather when the scalar index is
			// known on host (e.g., While loop chunk indexing). Disabled during CUDA Graph capture
			// unless the index is a compile-time constant so dynamic loop indices are never baked.
			laneForGather := b.laneForStream(stream)
			allowHostGatherAlias := laneForGather == nil || laneForGather.activeArena == nil || node.inputs[1].opType == compute.OpTypeConstant
			if allowHostGatherAlias && inBufs[1].hasHostScalarInt {
				if sliceStride, maxStart, ok := isContiguousAxis0Gather(gp, inBufs[0].shape, inBufs[1].shape, outShape); ok {
					idx := inBufs[1].hostScalarInt
					if idx < 0 {
						idx = 0
					}
					if idx > maxStart {
						idx = maxStart
					}
					byteOff := uintptr(uint64(idx) * sliceStride * uint64(outShape.DType.Size()))
					outBuf, aErr := inBufs[0].aliasWithShapeOffsetLocked(outShape, byteOff, false)
					if aErr != nil {
						cleanupOnErr()
						return nil, aErr
					}
					if hasHostGathered {
						if outShape.Rank() == 1 {
							setBufferHostIntVec(outBuf, hostGathered)
						} else {
							setBufferHostScalarInt(outBuf, hostGathered[0])
						}
					}
					nodeBufs[node.id] = outBuf
					owned[node.id] = true
					break
				}
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execGatherInContext(node, inBufs[0], inBufs[1], outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			if hasHostGathered {
				if outShape.Rank() == 1 {
					setBufferHostIntVec(outBuf, hostGathered)
				} else {
					setBufferHostScalarInt(outBuf, hostGathered[0])
				}
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeScatterSum || node.opType == compute.OpTypeScatterMax || node.opType == compute.OpTypeScatterMin:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf := tryReuseInputLocked(step, outShape, node.inputs[0])
			opBuf := nodeBufs[node.inputs[0].id]
			idxBuf := nodeBufs[node.inputs[1].id]
			updBuf := nodeBufs[node.inputs[2].id]
			if outBuf == nil {
				outBuf, err = b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
				if err != nil {
					cleanupOnErr()
					return nil, err
				}
			}
			if opBuf == nil {
				opBuf = outBuf
			}
			if err = e.execScatterInContext(node, opBuf, idxBuf, updBuf, outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeDynamicSlice:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execDynamicSliceInContext(node, inBufs[0], inBufs[1:], outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeDynamicUpdateSlice:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf := tryReuseInputLocked(step, outShape, node.inputs[0])
			opBuf := nodeBufs[node.inputs[0].id]
			updBuf := nodeBufs[node.inputs[1].id]
			startBufs := inBufs[2:]
			if outBuf == nil {
				outBuf, err = b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
				if err != nil {
					cleanupOnErr()
					return nil, err
				}
			}
			if opBuf == nil {
				opBuf = outBuf
			}
			if dusSpec, isChain := cf.fusedDUSChain[step]; isChain {
				if err = e.execFusedDUSChainInContext(dusSpec, opBuf, updBuf, startBufs, outBuf, stream); err != nil {
					_ = outBuf.finalizeOnStreamInContextLocked(stream)
					cleanupOnErr()
					return nil, err
				}
			} else if err = e.execDynamicUpdateSliceInContext(opBuf, updBuf, startBufs, outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case isReduceOp(node.opType):
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			var hostRedVal int64
			var hasHostRed bool
			if outShape.Size() == 1 && outShape.DType.IsInt() && inBufs[0].shape.Rank() == 1 && len(inBufs[0].hostIntVec) == inBufs[0].shape.Size() {
				hostRedVal, hasHostRed = evalHostReduceIntVec(node.opType, outShape.DType, inBufs[0].hostIntVec)
			}
			if hasHostRed && cf.hostOnly != nil && cf.hostOnly[node.id] {
				hb := &Buffer{
					backend:   b,
					shape:     outShape,
					deviceNum: deviceNum,
				}
				setBufferHostScalarInt(hb, hostRedVal)
				nodeBufs[node.id] = hb
				owned[node.id] = true
				break
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execReduceInContext(node, inBufs[0], outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			if hasHostRed {
				setBufferHostScalarInt(outBuf, hostRedVal)
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeArgMinMax:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execArgMinMaxInContext(node, inBufs[0], outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeCumSum || node.opType == compute.OpTypeCumMax:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execScanInContext(node, inBufs[0], outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeRNGBitGenerator:
			inBufs := gatherInputs(node)
			inStateBuf := inBufs[0]
			outStateProj := node.multiOutputs[0]
			valuesProj := node.multiOutputs[1]
			valShape := valuesProj.shape
			if valShape.IsDynamic() {
				p := node.data.(rngParams)
				dims := make([]int, valShape.Rank())
				for d, dim := range valShape.Dimensions {
					if dim != shapes.DynamicDim {
						dims[d] = dim
						continue
					}
					idx := p.axisInputIndices[d]
					if idx < 0 || idx >= len(inBufs) {
						cleanupOnErr()
						return nil, errors.Errorf("backend %q: RNGBitGenerator unresolved dynamic axis %d", BackendName, d)
					}
					sz, rErr := e.readScalarIntInContext(inBufs[idx], stream)
					if rErr != nil {
						cleanupOnErr()
						return nil, rErr
					}
					dims[d] = sz
				}
				valShape = shapes.Make(valShape.DType, dims...)
			}
			outStateBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outStateProj.shape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			valuesBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, valShape, stream)
			if err != nil {
				_ = outStateBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			if err = e.execRNGBitGeneratorInContext(node, inStateBuf, outStateBuf, valuesBuf, stream); err != nil {
				_ = outStateBuf.finalizeOnStreamInContextLocked(stream)
				_ = valuesBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			e.assignMultiOutputs(cf, node, []*Buffer{outStateBuf, valuesBuf}, nodeBufs, owned, stream)

		case node.opType == compute.OpTypeDotGeneral:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execDotGeneralInContext(node, inBufs[0], inBufs[1], outBuf, deviceNum, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeConvGeneral:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			var epBufs convEpilogueBufs
			cp := node.data.(convGeneralParams)
			inIdx := 2
			if cp.HasBias && inIdx < len(inBufs) {
				epBufs.bias = inBufs[inIdx]
				inIdx++
			}
			if cp.HasResidual && inIdx < len(inBufs) {
				epBufs.res = inBufs[inIdx]
				inIdx++
			}
			if cp.HasClamp && inIdx+1 < len(inBufs) {
				epBufs.clampMin = inBufs[inIdx]
				epBufs.clampMax = inBufs[inIdx+1]
			}
			if err = e.execConvGeneralInContext(node, inBufs[0], inBufs[1], epBufs, outBuf, deviceNum, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeReduceWindow:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execReduceWindowInContext(node, inBufs[0], outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeSelectAndScatterMax || node.opType == compute.OpTypeSelectAndScatterMin:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execSelectAndScatterInContext(node, inBufs[0], inBufs[1], outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeBatchNormForInference:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execBatchNormInferInContext(node, inBufs[0], inBufs[1], inBufs[2], inBufs[3], inBufs[4], outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeBatchNormForTraining:
			inBufs := gatherInputs(node)
			p := node.data.(batchNormParams)
			statShape := shapes.Make(inBufs[0].shape.DType, inBufs[0].shape.Dimensions[p.featureAxis])
			outNorm, err := b.newExecBufferOnStreamInContextLocked(deviceNum, inBufs[0].shape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			outMean, err := b.newExecBufferOnStreamInContextLocked(deviceNum, statShape, stream)
			if err != nil {
				_ = outNorm.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			outVar, err := b.newExecBufferOnStreamInContextLocked(deviceNum, statShape, stream)
			if err != nil {
				_ = outNorm.finalizeOnStreamInContextLocked(stream)
				_ = outMean.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			if err = e.execBatchNormTrainInContext(node, inBufs[0], inBufs[1], inBufs[2], outNorm, outMean, outVar, stream); err != nil {
				_ = outNorm.finalizeOnStreamInContextLocked(stream)
				_ = outMean.finalizeOnStreamInContextLocked(stream)
				_ = outVar.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			e.assignMultiOutputs(cf, node, []*Buffer{outNorm, outMean, outVar}, nodeBufs, owned, stream)

		case node.opType == compute.OpTypeBatchNormGradient:
			inBufs := gatherInputs(node)
			p := node.data.(batchNormParams)
			statShape := shapes.Make(inBufs[0].shape.DType, inBufs[0].shape.Dimensions[p.featureAxis])
			gradX, err := b.newExecBufferOnStreamInContextLocked(deviceNum, inBufs[0].shape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			gradScale, err := b.newExecBufferOnStreamInContextLocked(deviceNum, statShape, stream)
			if err != nil {
				_ = gradX.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			gradOffset, err := b.newExecBufferOnStreamInContextLocked(deviceNum, statShape, stream)
			if err != nil {
				_ = gradX.finalizeOnStreamInContextLocked(stream)
				_ = gradScale.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			if err = e.execBatchNormGradInContext(node, inBufs[0], inBufs[1], inBufs[2], inBufs[3], inBufs[4], gradX, gradScale, gradOffset, stream); err != nil {
				_ = gradX.finalizeOnStreamInContextLocked(stream)
				_ = gradScale.finalizeOnStreamInContextLocked(stream)
				_ = gradOffset.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			e.assignMultiOutputs(cf, node, []*Buffer{gradX, gradScale, gradOffset}, nodeBufs, owned, stream)

		// --- Dynamic shape ops ---
		case node.opType == compute.OpTypeDynamicShape:
			outBuf, err := e.execDynamicShapeInContext(cf, node, nodeBufs[node.inputs[0].id], deviceNum, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeDynamicDimensionSize:
			outBuf, err := e.execDynamicDimSizeInContext(cf, node, nodeBufs[node.inputs[0].id], deviceNum, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeDynamicReshape:
			outBuf, err := e.execDynamicReshapeInContext(node, gatherInputs(node), deviceNum, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeDynamicBroadcastInDim:
			outBuf, err := e.execDynamicBroadcastInDimInContext(node, gatherInputs(node), deviceNum, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeDynamicIota:
			outBuf, err := e.execDynamicIotaInContext(node, gatherInputs(node), deviceNum, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeDynamicPad:
			outBuf, err := e.execDynamicPadInContext(node, gatherInputs(node), deviceNum, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeNonZero:
			outBuf, err := e.execNonZeroInContext(node, nodeBufs[node.inputs[0].id], deviceNum, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		// --- Functions & Control Flow ---
		case node.opType == compute.OpTypeCall:
			outs, err := e.execCallInContext(node, gatherInputs(node), deviceNum, stream, profSteps)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			e.assignMultiOutputs(cf, node, outs, nodeBufs, owned, stream)

		case node.opType == compute.OpTypeIf:
			capBufs := e.gatherClosureCaptures(node, nodeBufs)
			outs, err := e.execIfInContext(node, nodeBufs[node.inputs[0].id], capBufs, deviceNum, stream, profSteps)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			e.assignMultiOutputs(cf, node, outs, nodeBufs, owned, stream)

		case node.opType == compute.OpTypeWhile:
			capBufs := e.gatherClosureCaptures(node, nodeBufs)
			initBufs := make([]*Buffer, len(node.inputs))
			initOwned := make([]bool, len(node.inputs))
			for i, in := range node.inputs {
				initBufs[i] = nodeBufs[in.id]
			}
			// Transfer ownership of uniquely-owned dead input buffers (e.g., While loop state
			// and output accumulators) directly into execWhileInContext so DynamicUpdateSlice
			// and in-place state updates avoid full-tensor copies even on iteration 0.
			for i, in := range node.inputs {
				inBuf := initBufs[i]
				if inBuf == nil || cf.lastUse[in.id] != step || !owned[in.id] || cf.isOutput[in.id] || !inBuf.isUniquelyOwnedLocked() {
					continue
				}
				aliased := false
				for j, other := range node.inputs {
					if j != i && other.id == in.id {
						aliased = true
						break
					}
				}
				if !aliased {
					for _, capList := range node.closureCaptures {
						for _, capNode := range capList {
							if capNode.id == in.id {
								aliased = true
								break
							}
						}
						if aliased {
							break
						}
					}
				}
				if !aliased {
					initOwned[i] = true
					owned[in.id] = false
					nodeBufs[in.id] = nil
				}
			}
			outs, err := e.execWhileInContext(cf, node, initBufs, initOwned, capBufs, deviceNum, stream, profSteps)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			e.assignMultiOutputs(cf, node, outs, nodeBufs, owned, stream)

		case node.opType == compute.OpTypeSort:
			capBufs := e.gatherClosureCaptures(node, nodeBufs)
			outs, err := e.execSortInContext(node, gatherInputs(node), capBufs, deviceNum, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			e.assignMultiOutputs(cf, node, outs, nodeBufs, owned, stream)

		// --- Fused Transformer Ops ---
		case node.opType == compute.OpTypeFusedActivation:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			var outBuf *Buffer
			if node.data.(fusedActivationParams).Cfg.Type != compute.ActivationSwiGLU {
				outBuf = tryReuseInputLocked(step, outShape, node.inputs[0])
			}
			inBuf := nodeBufs[node.inputs[0].id]
			if outBuf == nil {
				outBuf, err = b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
				if err != nil {
					cleanupOnErr()
					return nil, err
				}
			}
			if inBuf == nil {
				inBuf = outBuf
			}
			if err = e.execFusedActivationInContext(node, inBuf, outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeFusedActivationVJP:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execFusedActivationVJPInContext(node, inBufs, outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeFusedSoftmax:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf := tryReuseInputLocked(step, outShape, node.inputs[0])
			inBuf := nodeBufs[node.inputs[0].id]
			if outBuf == nil {
				outBuf, err = b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
				if err != nil {
					cleanupOnErr()
					return nil, err
				}
			}
			if inBuf == nil {
				inBuf = outBuf
			}
			if err = e.execFusedSoftmaxInContext(node, inBuf, outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeFusedLayerNorm:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			lnParams := node.data.(fusedLayerNormParams)
			var outBuf, sumBuf *Buffer
			if lnParams.ResidualMode != layerNormResidualNone {
				resIdx := len(node.inputs) - 1
				if lnParams.HasResScale {
					resIdx = len(node.inputs) - 2
				}
				had0 := nodeBufs[node.inputs[0].id] != nil
				hadRes := nodeBufs[node.inputs[resIdx].id] != nil
				outBuf = tryReuseInputLocked(step, outShape, node.inputs[0], node.inputs[resIdx])
				if nb := nodeBufs[node.inputs[0].id]; nb != nil {
					inBufs[0] = nb
				} else if had0 {
					inBufs[0] = outBuf
				}
				if nb := nodeBufs[node.inputs[resIdx].id]; nb != nil {
					inBufs[resIdx] = nb
				} else if hadRes {
					inBufs[resIdx] = outBuf
				}
				if isLayerNormWriteSum(lnParams.ResidualMode) {
					had0After := nodeBufs[node.inputs[0].id] != nil
					hadResAfter := nodeBufs[node.inputs[resIdx].id] != nil
					sumBuf = tryReuseInputLocked(step, outShape, node.inputs[0], node.inputs[resIdx])
					if sumBuf != nil {
						if nb := nodeBufs[node.inputs[0].id]; nb != nil {
							inBufs[0] = nb
						} else if had0After {
							inBufs[0] = sumBuf
						}
						if nb := nodeBufs[node.inputs[resIdx].id]; nb != nil {
							inBufs[resIdx] = nb
						} else if hadResAfter {
							inBufs[resIdx] = sumBuf
						}
					}
				}
			} else {
				outBuf = tryReuseInputLocked(step, outShape, node.inputs[0])
				inBufs[0] = nodeBufs[node.inputs[0].id]
				if outBuf != nil && inBufs[0] == nil {
					inBufs[0] = outBuf
				}
			}
			if outBuf == nil {
				outBuf, err = b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
				if err != nil {
					if sumBuf != nil {
						_ = sumBuf.finalizeOnStreamInContextLocked(stream)
					}
					cleanupOnErr()
					return nil, err
				}
			}
			if isLayerNormWriteSum(lnParams.ResidualMode) && sumBuf == nil {
				sumBuf, err = b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
				if err != nil {
					_ = outBuf.finalizeOnStreamInContextLocked(stream)
					cleanupOnErr()
					return nil, err
				}
			}
			var q8Buf *Buffer
			var lnQ8Mode uint8
			if cf.lnEmitQ8SoA != nil {
				lnQ8Mode = cf.lnEmitQ8SoA[node.id]
			}
			if lnQ8Mode != q8EmitNone {
				totalBytes := q8BufferBytes(lnQ8Mode, uint64(outShape.Size()))
				q8Buf, err = b.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dtypes.Uint8, int(totalBytes)), stream)
				if err != nil {
					_ = outBuf.finalizeOnStreamInContextLocked(stream)
					if sumBuf != nil {
						_ = sumBuf.finalizeOnStreamInContextLocked(stream)
					}
					cleanupOnErr()
					return nil, err
				}
			}
			var q8Written bool
			if q8Written, err = e.execFusedLayerNormInContext(node, inBufs, cf.scaledNormGamma[node.id], outBuf, sumBuf, q8Buf, lnQ8Mode, deviceNum, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				if sumBuf != nil {
					_ = sumBuf.finalizeOnStreamInContextLocked(stream)
				}
				if q8Buf != nil {
					_ = q8Buf.finalizeOnStreamInContextLocked(stream)
				}
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true
			if q8Buf != nil {
				if q8Written {
					if q8QuantCache == nil {
						q8QuantCache = make(map[int]*Buffer)
					}
					q8QuantCache[node.id] = q8Buf
				} else {
					_ = q8Buf.finalizeOnStreamInContextLocked(stream)
				}
			}
			if isLayerNormWriteSum(lnParams.ResidualMode) {
				nodeBufs[lnParams.ResidualSumOutID] = sumBuf
				owned[lnParams.ResidualSumOutID] = true
			}

		case node.opType == compute.OpTypeFusedLayerNormVJP:
			outs, err := e.execFusedLayerNormVJPInContext(node, gatherInputs(node), deviceNum, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			e.assignMultiOutputs(cf, node, outs, nodeBufs, owned, stream)

		case node.opType == compute.OpTypeFusedRoPE:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf := tryReuseInputLocked(step, outShape, node.inputs[0])
			inBufs[0] = nodeBufs[node.inputs[0].id]
			if outBuf != nil && inBufs[0] == nil {
				inBufs[0] = outBuf
			}
			if outBuf == nil {
				outBuf, err = b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
				if err != nil {
					cleanupOnErr()
					return nil, err
				}
			}
			if err = e.execFusedRoPEInContext(node, inBufs[0], inBufs[1], inBufs[2], outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeFusedDense:
			if mdSpec, isMD := cf.fusedMultiDense[node.id]; isMD {
				xBuf := nodeBufs[node.inputs[0].id]
				count := len(mdSpec.MemberIDs)
				var biasBufs []*Buffer
				if mdSpec.HasBias {
					biasBufs = make([]*Buffer, count)
					for i := range count {
						bID := node.inputs[1+count+i].id
						biasBufs[i] = nodeBufs[bID]
						if biasBufs[i] == nil {
							biasBufs[i] = cf.constBufs[bID]
						}
					}
				}
				outBufs := make([]*Buffer, count)
				for i, nOut := range mdSpec.MemberDims {
					outShape := makeDenseOutShape(xBuf.shape, nOut)
					ob, aErr := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
					if aErr != nil {
						for j := range i {
							_ = outBufs[j].finalizeOnStreamInContextLocked(stream)
						}
						cleanupOnErr()
						return nil, aErr
					}
					outBufs[i] = ob
				}
				mergedW := cf.mergedWeights[node.id]
				var wBufs []*Buffer
				if mergedW == nil {
					wBufs = make([]*Buffer, count)
					for i := range count {
						wID := node.inputs[1+i].id
						wBufs[i] = cf.constBufs[wID]
						if wBufs[i] == nil {
							wBufs[i] = nodeBufs[wID]
						}
					}
				}
				if err = e.execFusedMultiDenseInContext(mdSpec, xBuf, mergedW, wBufs, biasBufs, outBufs, nil, deviceNum, stream); err != nil {
					for _, ob := range outBufs {
						_ = ob.finalizeOnStreamInContextLocked(stream)
					}
					cleanupOnErr()
					return nil, err
				}
				for i, memID := range mdSpec.MemberIDs {
					nodeBufs[memID] = outBufs[i]
					owned[memID] = true
				}
				break
			}
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execFusedDenseInContext(node, inBufs, cf.scaledDenseWeights[node.id], cf.scaledDenseBias[node.id], outBuf, deviceNum, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeFusedDenseVJP:
			outs, err := e.execFusedDenseVJPInContext(node, gatherInputs(node), deviceNum, stream, forkSched)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			e.assignMultiOutputs(cf, node, outs, nodeBufs, owned, stream)

		case node.opType == compute.OpTypeFusedScaledDotProductAttention:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execFusedSDPAInContext(node, inBufs, outBuf, deviceNum, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeFusedAttentionQKVProjection:
			outs, err := e.execFusedQKVInContext(node, gatherInputs(node), deviceNum, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			e.assignMultiOutputs(cf, node, outs, nodeBufs, owned, stream)

		case node.opType == compute.OpTypeFusedLinearAttention:
			inBufs := gatherInputs(node)
			var reusedStateBuf *Buffer
			pLA, hasPLA := node.data.(fusedLinearAttentionParams)
			if hasPLA && pLA.ReturnFinalState && pLA.InitStateIdx >= 0 && pLA.InitStateIdx < len(node.inputs) {
				if pLA.HasOutHistWrite {
					histShape := cf.nodes[pLA.OutHistNodeID].shape
					reusedStateBuf = tryReuseInputLocked(step, histShape, node.inputs[pLA.InitStateIdx])
					if reusedStateBuf != nil {
						inBufs[pLA.InitStateIdx] = reusedStateBuf
					}
				} else if pLA.InitHistSlots == 0 {
					kBuf, vBuf := inBufs[1], inBufs[2]
					stateDType := dtypes.Float32
					if kBuf.shape.DType == dtypes.Float64 {
						stateDType = dtypes.Float64
					}
					stateShape := shapes.Make(
						stateDType,
						kBuf.shape.Dimensions[0],
						vBuf.shape.Dimensions[pLA.AxesLayout.HeadsAxis()],
						kBuf.shape.Dimensions[3],
						vBuf.shape.Dimensions[3],
					)
					reusedStateBuf = tryReuseInputLocked(step, stateShape, node.inputs[pLA.InitStateIdx])
					if reusedStateBuf != nil {
						inBufs[pLA.InitStateIdx] = reusedStateBuf
					}
				}
			}
			outs, err := e.execFusedLinearAttentionInContext(node, inBufs, reusedStateBuf, deviceNum, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if hasPLA && pLA.HasOutHistWrite {
				proj0 := node.multiOutputs[0]
				if !cf.isOutput[proj0.id] && cf.lastUse[proj0.id] < 0 {
					_ = outs[0].finalizeOnStreamInContextLocked(stream)
				} else {
					nodeBufs[proj0.id] = outs[0]
					owned[proj0.id] = true
				}
				nodeBufs[pLA.OutHistNodeID] = outs[1]
				owned[pLA.OutHistNodeID] = true
			} else if len(node.multiOutputs) > 0 {
				e.assignMultiOutputs(cf, node, outs, nodeBufs, owned, stream)
			} else {
				nodeBufs[node.id] = outs[0]
				owned[node.id] = true
			}

		case node.opType == compute.OpTypeFusedTopK:
			outs, err := e.execFusedTopKInContext(node, nodeBufs[node.inputs[0].id], deviceNum, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			e.assignMultiOutputs(cf, node, outs, nodeBufs, owned, stream)

		case node.opType == compute.OpTypeQuantizedGather:
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			if err = e.execQuantizedGatherInContext(node, inBufs, outBuf, stream); err != nil {
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeFusedQuantizedDense:
			if mdSpec, isMD := cf.fusedMultiDense[node.id]; isMD {
				xBuf := nodeBufs[node.inputs[0].id]
				count := len(mdSpec.MemberIDs)
				outBufs := make([]*Buffer, count)
				for i, nOut := range mdSpec.MemberDims {
					outShape := makeDenseOutShape(xBuf.shape, nOut)
					ob, aErr := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
					if aErr != nil {
						for j := range i {
							_ = outBufs[j].finalizeOnStreamInContextLocked(stream)
						}
						cleanupOnErr()
						return nil, aErr
					}
					outBufs[i] = ob
				}
				if mdSpec.IsLinear4Bit {
					inBufs := make([]*Buffer, len(node.inputs))
					for i, in := range node.inputs {
						if buf := nodeBufs[in.id]; buf != nil {
							inBufs[i] = buf
						} else if cb, ok := cf.constBufs[in.id]; ok && cb != nil {
							inBufs[i] = cb
						} else if in.opType == compute.OpTypeParameter {
							inBufs[i] = paramBufs[in.paramIdx]
						}
					}
					xNodeID := node.inputs[0].id
					var xBF16Cached, xQ8Cached *Buffer
					if bf16CastCache != nil {
						xBF16Cached = bf16CastCache[xNodeID]
					}
					if q8QuantCache != nil {
						xQ8Cached = q8QuantCache[xNodeID]
					}
					var xBF16Produced, xQ8Produced *Buffer
					if err = e.execFusedMultiLinear4BitInContext(cf, node, mdSpec, inBufs, outBufs, xBF16Cached, xQ8Cached, cf.lastUse[xNodeID] > step, &xBF16Produced, &xQ8Produced, deviceNum, stream); err != nil {
						if xBF16Produced != nil {
							_ = xBF16Produced.finalizeOnStreamInContextLocked(stream)
						}
						if xQ8Produced != nil {
							_ = xQ8Produced.finalizeOnStreamInContextLocked(stream)
						}
						for _, ob := range outBufs {
							_ = ob.finalizeOnStreamInContextLocked(stream)
						}
						cleanupOnErr()
						return nil, err
					}
					if xBF16Produced != nil {
						if bf16CastCache == nil {
							bf16CastCache = make(map[int]*Buffer)
						}
						bf16CastCache[xNodeID] = xBF16Produced
					}
					if xQ8Produced != nil {
						if q8QuantCache == nil {
							q8QuantCache = make(map[int]*Buffer)
						}
						q8QuantCache[xNodeID] = xQ8Produced
					}
				} else if mdSpec.IsFP4 {
					inBufs := make([]*Buffer, len(node.inputs))
					for i, in := range node.inputs {
						if buf := nodeBufs[in.id]; buf != nil {
							inBufs[i] = buf
						} else if cb, ok := cf.constBufs[in.id]; ok && cb != nil {
							inBufs[i] = cb
						} else if in.opType == compute.OpTypeParameter {
							inBufs[i] = paramBufs[in.paramIdx]
						}
					}
					if err = e.execFusedMultiFP4InContext(cf, node, mdSpec, inBufs, outBufs, deviceNum, stream); err != nil {
						for _, ob := range outBufs {
							_ = ob.finalizeOnStreamInContextLocked(stream)
						}
						cleanupOnErr()
						return nil, err
					}
				} else {
					var xQ8Cached *Buffer
					if q8QuantCache != nil {
						q8Key := node.inputs[0].id
						if cf.q8RootID != nil {
							q8Key = cf.q8RootID[q8Key]
						}
						xQ8Cached = q8QuantCache[q8Key]
					}
					if err = e.execFusedMultiDenseInContext(mdSpec, xBuf, cf.mergedWeights[node.id], nil, nil, outBufs, xQ8Cached, deviceNum, stream); err != nil {
						for _, ob := range outBufs {
							_ = ob.finalizeOnStreamInContextLocked(stream)
						}
						cleanupOnErr()
						return nil, err
					}
				}
				for i, memID := range mdSpec.MemberIDs {
					nodeBufs[memID] = outBufs[i]
					owned[memID] = true
				}
				break
			}
			inBufs := gatherInputs(node)
			outShape, sErr := nodeOutShape(step, node, inBufs)
			if sErr != nil {
				cleanupOnErr()
				return nil, sErr
			}
			outBuf, err := b.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			xNodeID := node.inputs[0].id
			var xBF16Cached, xQ8Cached *Buffer
			if bf16CastCache != nil {
				xBF16Cached = bf16CastCache[xNodeID]
			}
			if q8QuantCache != nil {
				q8Key := xNodeID
				if cf.q8RootID != nil {
					q8Key = cf.q8RootID[xNodeID]
				}
				xQ8Cached = q8QuantCache[q8Key]
			}
			var xBF16Produced, xQ8Produced *Buffer
			var qp *quantDequantPrefetcher
			if quantPrefetch != nil && quantPrefetch.isNodeEligible(node.id) {
				qp = quantPrefetch
			}
			if err = e.execFusedQuantizedDenseInContext(node, inBufs, cf.scaledDenseBias[node.id], cf.quantColScaleSafe[node.id], outBuf, xBF16Cached, xQ8Cached, cf.lastUse[xNodeID] > step, &xBF16Produced, &xQ8Produced, qp, deviceNum, stream); err != nil {
				if xBF16Produced != nil {
					_ = xBF16Produced.finalizeOnStreamInContextLocked(stream)
				}
				if xQ8Produced != nil {
					_ = xQ8Produced.finalizeOnStreamInContextLocked(stream)
				}
				_ = outBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOnErr()
				return nil, err
			}
			if xBF16Produced != nil {
				if bf16CastCache == nil {
					bf16CastCache = make(map[int]*Buffer)
				}
				bf16CastCache[xNodeID] = xBF16Produced
			}
			if xQ8Produced != nil {
				if q8QuantCache == nil {
					q8QuantCache = make(map[int]*Buffer)
				}
				q8QuantCache[xNodeID] = xQ8Produced
			}
			nodeBufs[node.id] = outBuf
			owned[node.id] = true

		case node.opType == compute.OpTypeFusedQuantizedDenseVJP:
			outs, err := e.execFusedQuantizedDenseVJPInContext(node, gatherInputs(node), deviceNum, stream)
			if err != nil {
				cleanupOnErr()
				return nil, err
			}
			e.assignMultiOutputs(cf, node, outs, nodeBufs, owned, stream)

		default:
			if evStart != 0 {
				_ = b.api.EventDestroy(evStart)
			}
			cleanupOnErr()
			return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: Executable.Execute op %s", BackendName, node.opType)
		}

		if evStart != 0 {
			if evEnd, evErr := b.api.EventCreate(driver.EventDefault); evErr == nil {
				if b.api.EventRecord(evEnd, stream) == nil {
					var outBytes int64
					if node.isMultiOutput {
						for _, proj := range node.multiOutputs {
							if pb := nodeBufs[proj.id]; pb != nil {
								outBytes += pb.shape.ByteSize()
							}
						}
					} else if ob := nodeBufs[node.id]; ob != nil {
						outBytes = ob.shape.ByteSize()
					}
					*profSteps = append(*profSteps, profStep{
						cf:       cf,
						nodeID:   node.id,
						op:       node.opType,
						outBytes: outBytes,
						start:    evStart,
						end:      evEnd,
					})
				} else {
					_ = b.api.EventDestroy(evStart)
					_ = b.api.EventDestroy(evEnd)
				}
			} else {
				_ = b.api.EventDestroy(evStart)
			}
		}

		if forkSched != nil {
			forkSched.finishStep(cf, node, curStreamIdx)
		}

		// Eagerly release intermediate buffers whose last consumer was this step.
		for _, in := range node.inputs {
			if cf.q8RootID != nil && cf.lnQ8LastUse != nil {
				rid := cf.q8RootID[in.id]
				if cf.lnQ8LastUse[rid] == step {
					if qb, ok := q8QuantCache[rid]; ok {
						_ = qb.finalizeOnStreamInContextLocked(stream)
						delete(q8QuantCache, rid)
					}
				}
			}
			if cf.lastUse[in.id] == step {
				if cb, ok := bf16CastCache[in.id]; ok {
					_ = cb.finalizeOnStreamInContextLocked(stream)
					delete(bf16CastCache, in.id)
				}
				if qb, ok := q8QuantCache[in.id]; ok && (cf.lnQ8LastUse == nil || cf.lnQ8LastUse[in.id] <= step) {
					_ = qb.finalizeOnStreamInContextLocked(stream)
					delete(q8QuantCache, in.id)
				}
				if owned[in.id] && !cf.isOutput[in.id] && nodeBufs[in.id] != nil {
					if forkSched == nil || forkSched.canRecycleArenaBlock(in.id, curStreamIdx) {
						_ = nodeBufs[in.id].finalizeOnStreamInContextLocked(stream)
					}
					nodeBufs[in.id] = nil
				}
			}
		}
		for _, capList := range node.closureCaptures {
			for _, cn := range capList {
				if owned[cn.id] && !cf.isOutput[cn.id] && cf.lastUse[cn.id] == step && nodeBufs[cn.id] != nil {
					if forkSched == nil || forkSched.canRecycleArenaBlock(cn.id, curStreamIdx) {
						_ = nodeBufs[cn.id].finalizeOnStreamInContextLocked(stream)
					}
					nodeBufs[cn.id] = nil
				}
			}
		}
	}
	stream = baseStream
	if forkSched != nil {
		if err := forkSched.joinAll(); err != nil {
			cleanupOnErr()
			return nil, err
		}
	}
	if quantPrefetch != nil {
		if err := quantPrefetch.finish(baseStream); err != nil {
			cleanupOnErr()
			return nil, err
		}
	}
	freeCastCache()

	// Assemble independently-owned output buffers (zero-copy ref-counted aliases when shared).
	outputs := make([]*Buffer, len(cf.outputIDs))
	usedAsOutput := make(map[int]bool, len(cf.outputIDs))
	for i, outID := range cf.outputIDs {
		buf := nodeBufs[outID]
		needsAlias := !owned[outID] || usedAsOutput[outID]
		if !owned[outID] && cf.nodes[outID].opType == compute.OpTypeParameter {
			pIdx := cf.nodes[outID].paramIdx
			if pIdx < len(donate) && donate[pIdx] && !consumedDonate[pIdx] && !usedAsOutput[outID] {
				adopted, err := paramBufs[pIdx].adoptStorageLocked()
				if err != nil {
					for j := range i {
						_ = outputs[j].finalizeOnStreamInContextLocked(stream)
					}
					cleanupOnErr()
					return nil, err
				}
				consumedDonate[pIdx] = true
				outputs[i] = adopted
				usedAsOutput[outID] = true
				continue
			}
		}
		if needsAlias {
			aliasBuf, err := buf.aliasWithShapeLocked(buf.shape)
			if err != nil {
				for j := range i {
					_ = outputs[j].finalizeOnStreamInContextLocked(stream)
				}
				cleanupOnErr()
				return nil, err
			}
			outputs[i] = aliasBuf
		} else {
			outputs[i] = buf
			owned[outID] = false
		}
		usedAsOutput[outID] = true
	}

	// Free any remaining owned intermediates.
	for id, buf := range nodeBufs {
		if buf != nil && owned[id] {
			_ = buf.finalizeOnStreamInContextLocked(stream)
		}
	}
	return outputs, nil
}

func (e *Executable) assignMultiOutputs(cf *compiledFunc, node *irNode, outBufs []*Buffer, nodeBufs []*Buffer, owned []bool, stream driver.Stream) {
	for i, proj := range node.multiOutputs {
		if !cf.isOutput[proj.id] && cf.lastUse[proj.id] < 0 {
			_ = outBufs[i].finalizeOnStreamInContextLocked(stream)
			continue
		}
		nodeBufs[proj.id] = outBufs[i]
		owned[proj.id] = true
	}
}

func (e *Executable) freeTempsInContext(temps []*Buffer, stream driver.Stream) {
	if len(temps) == 0 {
		return
	}
	if !e.backend.useMemPool {
		_ = e.backend.api.StreamSynchronize(stream)
	}
	for _, t := range temps {
		_ = t.finalizeOnStreamInContextLocked(stream)
	}
}

func (e *Executable) gatherClosureCaptures(node *irNode, nodeBufs []*Buffer) [][]*Buffer {
	res := make([][]*Buffer, len(node.closureCaptures))
	for i, capList := range node.closureCaptures {
		bufs := make([]*Buffer, len(capList))
		for j, cn := range capList {
			bufs[j] = nodeBufs[cn.id]
		}
		res[i] = bufs
	}
	return res
}

func (b *Backend) copyBufferOnStreamInContextLocked(src *Buffer, deviceNum compute.DeviceNum, stream driver.Stream) (*Buffer, error) {
	srcPtr, err := src.devicePtrLocked()
	if err != nil {
		return nil, err
	}
	dst, err := b.newDeviceBufferOnStreamInContextLocked(deviceNum, src.shape, stream)
	if err != nil {
		return nil, err
	}
	byteSize := uintptr(src.shape.ByteSize())
	if byteSize > 0 {
		dstPtr, err := dst.devicePtrLocked()
		if err != nil {
			_ = dst.finalizeOnStreamInContextLocked(stream)
			return nil, err
		}
		if err := b.api.MemcpyDtoDAsync(dstPtr, srcPtr, byteSize, stream); err != nil {
			_ = dst.finalizeOnStreamInContextLocked(stream)
			return nil, err
		}
	}
	return dst, nil
}

func (b *Backend) copyBufferInContextLocked(src *Buffer, deviceNum compute.DeviceNum) (*Buffer, error) {
	var dst *Buffer
	err := b.devCtx.WithContext(func() error {
		var err error
		dst, err = b.copyBufferOnStreamInContextLocked(src, deviceNum, b.devCtx.ComputeStream())
		if err != nil {
			return err
		}
		return b.api.StreamSynchronize(b.devCtx.ComputeStream())
	})
	if err != nil {
		return nil, err
	}
	return dst, nil
}
