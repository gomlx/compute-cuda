// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"os"
	"strings"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

var debugCUDAGraph = os.Getenv("GOMLX_CUDA_GRAPH_DEBUG") != ""

const (
	// Maximum size of a single non-donated (or read-only donated) input that may be promoted
	// to a fixed arena staging slot when its device pointer changes across calls (e.g., vision
	// image batches of 9–32 MiB, audio waveforms, or changing activations). On modern GPUs a
	// 16 MiB D2D copy takes ~10 µs, whereas re-capturing + cuGraphExecUpdate_v2 on every batch
	// costs 400–800 µs. Model weights, biases, and gammas keep stable pointers across calls and
	// stay bound directly with zero copies; in-place donated outputs (KV caches, optimizer state)
	// are excluded from promotion.
	maxGraphStageInputBytes  uintptr = 64 << 20
	maxGraphTotalStagedBytes uintptr = 128 << 20

	// Small integer/boolean inputs up to 64 KiB (token IDs, positions, attention masks) are
	// pre-staged on the very first capture so call #2 is immediately a zero-update replay.
	preStageIntBoolMaxBytes uintptr = 64 << 10

	// Maximum number of cached (shapeKey, donateMask) CUDA Graphs per (Executable, lane).
	// Dynamic-shape workloads (e.g. unpadded single-sequence inference across 100–256 lengths)
	// share the lane's single VRAM arena across all cached graphs, so each entry costs only
	// host/driver metadata (~tens of KB) and zero extra VRAM.
	maxCachedGraphsPerLane = 256

	// Stop attempting capture for a specific key after this many capture failures.
	maxGraphCaptureFailures = 2
)

type laneGraphCache struct {
	entries       map[string]*capturedGraphEntry
	hostMetaCache map[string]*cachedHostMeta
	accessSeq     uint64
}

func (c *laneGraphCache) nextSeq() uint64 {
	c.accessSeq++
	return c.accessSeq
}

type stagedInputSlot struct {
	paramIdx int
	offset   uintptr
	byteSize uintptr
}

type directInputSlot struct {
	paramIdx int
	ptr      driver.DevicePtr
}

type cachedWeightSlot struct {
	nodeID int
	ptr    driver.DevicePtr
}

type graphOutSourceKind uint8

const (
	outSourceZero graphOutSourceKind = iota
	outSourceConst
	outSourceDonatedInput
	outSourceAliasInput
	outSourceAliasCap
	outSourceArena
)

type graphOutSource struct {
	kind       graphOutSourceKind
	shape      shapes.Shape
	byteSize   uintptr
	byteOffset uintptr
	offset     uintptr // arena byte offset for outSourceArena
	paramIdx   int     // parameter index for outSourceDonatedInput / outSourceAliasInput, or capture index for outSourceAliasCap
	constBuf   *Buffer // constant buffer for outSourceConst
}

type capturedGraphEntry struct {
	graphExec         driver.GraphExec
	arenaGen          uint64
	neededArenaBytes  uintptr
	stagedPrefix      uintptr
	capPrefix         uintptr // byte offset right after stagedCaps (start of stagedInputs)
	nextStagedInBytes uintptr // total aligned byte size of packed outputs at [capPrefix .. capPrefix+nextStagedInBytes)
	inArenaNextReady  bool    // true if GraphExec packs all outputs directly at [capPrefix .. capPrefix+nextStagedInBytes)
	stagedParams      map[int]bool // parameter indices promoted to fixed arena staging slots
	stagedInputs      []stagedInputSlot
	directInputs      []directInputSlot
	stagedCapSet      map[int]bool // captured buffer indices promoted to fixed arena staging slots
	stagedCaps        []stagedInputSlot
	directCaps        []directInputSlot
	cachedWeightSlots []cachedWeightSlot
	outputSources     []graphOutSource
	captureFailures   int
	seenCount         int
	disabled          bool
	lastUsed          uint64
}

func isPreStagedInput(buf *Buffer, byteSize uintptr) bool {
	if byteSize == 0 || byteSize > preStageIntBoolMaxBytes {
		return false
	}
	dt := buf.shape.DType
	return dt == dtypes.Bool || dt.IsInt()
}

func (e *capturedGraphEntry) directPtrsMatch(paramBufs []*Buffer, cachedWeights map[int]*Buffer) bool {
	for _, di := range e.directInputs {
		ptr, err := paramBufs[di.paramIdx].devicePtrLocked()
		if err != nil || ptr != di.ptr {
			return false
		}
	}
	if len(e.cachedWeightSlots) != len(cachedWeights) {
		return false
	}
	for _, cw := range e.cachedWeightSlots {
		buf, ok := cachedWeights[cw.nodeID]
		if !ok {
			return false
		}
		ptr, err := buf.devicePtrLocked()
		if err != nil || ptr != cw.ptr {
			return false
		}
	}
	return true
}

// analyzeCUDAGraphEligibility checks at Compile() time whether cf is eligible for CUDA Graph
// capture/replay and collects the set of PTX modules and cuBLAS warmup requirements needed
// before cuStreamBeginCapture.
func analyzeCUDAGraphEligibility(cf *compiledFunc) {
	if cf == nil {
		return
	}
	cf.graphCapturable = false
	cf.hasDynamicShapes = false
	cf.usesCuBLAS = false
	cf.usesCuDNN = false
	cf.neededPTXModules = nil
	for _, s := range cf.inputShapes {
		if s.IsDynamic() {
			cf.hasDynamicShapes = true
			break
		}
	}

	modSet := make(map[string]struct{}, 8)
	addMod := func(m string) { modSet[m] = struct{}{} }
	liveGPUOps := 0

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
		if cf.hostOnly != nil && cf.hostOnly[step] {
			continue
		}
		switch node.opType {
		case compute.OpTypeParameter, compute.OpTypeConstant, compute.OpTypeIdentity,
			compute.OpTypeBitcast, compute.OpTypeReshape, compute.OpTypeDynamicReshape,
			compute.OpTypeOptimizationBarrier:
			continue
		case compute.OpTypeNonZero, compute.OpTypeSort, compute.OpTypeCall,
			compute.OpTypeIf, compute.OpTypeWhile:
			// Host-synchronizing or dynamic control-flow ops cannot be captured in a CUDA Graph.
			if debugCUDAGraph {
				fmt.Fprintf(os.Stderr, "[cudagraph] %q not capturable: op %s (step %d)\n", cf.name, node.opType, step)
			}
			// If this is the top-level main function and a substantial capturable prefix
			// precedes the first control-flow op (e.g. an encoder before a decoder While loop),
			// build a lightweight prefix compiledFunc so steps 0..step-1 capture as a CUDA Graph.
			if cf.fn != nil && cf.fn.parent == nil && liveGPUOps >= 16 {
				buildPrefixCompiledFunc(cf, step, cf.usesCuBLAS, cf.usesCuDNN, modSet)
			}
			return
		case compute.OpTypeFusedTopK:
			// FusedTopK with k <= TopKMaxKernelK (64) runs 100% on GPU with zero host sync;
			// only k > 64 uses the host fallback and cannot be captured.
			if p, ok := node.data.(fusedTopKParams); !ok || p.k > ptx.TopKMaxKernelK {
				if debugCUDAGraph {
					fmt.Fprintf(os.Stderr, "[cudagraph] %q not capturable: op %s (k=%d, step %d)\n", cf.name, node.opType, p.k, step)
				}
				if cf.fn != nil && cf.fn.parent == nil && liveGPUOps >= 16 {
					buildPrefixCompiledFunc(cf, step, cf.usesCuBLAS, cf.usesCuDNN, modSet)
				}
				return
			}
			liveGPUOps++
			addMod(ptx.ModuleFused)
			continue
		}

		liveGPUOps++
		if gdSpec, isGated := cf.fusedGatedDense[step]; isGated {
			cf.usesCuBLAS = true
			addMod(ptx.ModuleFused)
			if gdSpec.IsGGML || gdSpec.IsFP4 {
				addMod(ptx.ModuleQuant)
				addMod(ptx.ModuleConvert)
				if gdSpec.IsGGML && gdSpec.QuantizedMatmul {
					addMod(ptx.ModuleQuantMMQ)
				}
				if gdSpec.IsFP4 {
					addMod(ptx.ModuleQuantFP4TC)
					addMod(ptx.ModuleQuantFP4FP8)
				}
			}
			continue
		}
		if mdSpec, isMulti := cf.fusedMultiDense[step]; isMulti {
			if !mdSpec.IsLinear4Bit {
				cf.usesCuBLAS = true
			}
			addMod(ptx.ModuleFused)
			if mdSpec.IsGGML || mdSpec.IsLinear4Bit || mdSpec.IsFP4 {
				addMod(ptx.ModuleQuant)
				addMod(ptx.ModuleConvert)
				if !mdSpec.IsFP4 && mdSpec.QuantizedMatmul {
					addMod(ptx.ModuleQuantMMQ)
				}
				if mdSpec.IsFP4 {
					addMod(ptx.ModuleQuantFP4TC)
					addMod(ptx.ModuleQuantFP4FP8)
				}
			}
			continue
		}
		if _, isActMul := cf.fusedActMul[step]; isActMul {
			addMod(ptx.ModuleFused)
			continue
		}
		if _, isVM := cf.fusedElemVM[step]; isVM {
			addMod(ptx.ModuleElemVM)
			continue
		}
		if mspec, isMVM := cf.fusedMultiElemVM[step]; isMVM {
			if len(mspec.Items) > 1 {
				liveGPUOps += len(mspec.Items) - 1
			}
			addMod(ptx.ModuleElemVM)
			continue
		}
		if _, isVMR := cf.fusedElemVMReduce[step]; isVMR {
			addMod(ptx.ModuleElemVMReduce)
			continue
		}
		if _, isMS := cf.fusedMultiSlice[step]; isMS {
			addMod(ptx.ModuleShape)
			continue
		}
		if _, isQP := cf.fusedQKVPrep[step]; isQP {
			addMod(ptx.ModuleFused)
			continue
		}
		if _, isC1D := cf.fusedConv1DStep[step]; isC1D {
			addMod(ptx.ModuleFused)
			continue
		}
		if _, isLAH := cf.fusedLinearAttnHist[step]; isLAH {
			addMod(ptx.ModuleLinearAttn)
			continue
		}

		switch node.opType {
		case compute.OpTypeDotGeneral:
			cf.usesCuBLAS = true
			addMod(ptx.ModuleDot)
			addMod(ptx.ModuleShape)
			addMod(ptx.ModuleConvert)
		case compute.OpTypeConvGeneral:
			cf.usesCuBLAS = true
			if node.shape.Rank() == 4 {
				cf.usesCuDNN = true
			}
			addMod(ptx.ModuleConvPoolBN)
			addMod(ptx.ModuleConv1DTC)
			addMod(ptx.ModuleDot)
			addMod(ptx.ModuleShape)
			addMod(ptx.ModuleConvert)
			addMod(ptx.ModuleFused)
		case compute.OpTypeFusedDense, compute.OpTypeFusedDenseVJP,
			compute.OpTypeFusedAttentionQKVProjection, compute.OpTypeFusedScaledDotProductAttention:
			cf.usesCuBLAS = true
			addMod(ptx.ModuleFused)
			addMod(ptx.ModuleShape)
			addMod(ptx.ModuleConvert)
			if node.opType == compute.OpTypeFusedScaledDotProductAttention {
				addMod(ptx.ModuleSDPAFA2)
			}
			if node.opType == compute.OpTypeFusedDenseVJP {
				addMod(ptx.ModuleReduce)
			}
		case compute.OpTypeFusedQuantizedDense, compute.OpTypeFusedQuantizedDenseVJP, compute.OpTypeQuantizedGather:
			cf.usesCuBLAS = true
			addMod(ptx.ModuleQuant)
			addMod(ptx.ModuleFused)
			addMod(ptx.ModuleConvert)
			if node.opType == compute.OpTypeFusedQuantizedDense {
				if p, ok := node.data.(fusedQuantizedDenseParams); ok {
					if p.quantizedMatmul {
						addMod(ptx.ModuleQuantMMQ)
					}
					if p.wScheme == compute.QuantFP4 {
						addMod(ptx.ModuleQuantFP4TC)
						addMod(ptx.ModuleQuantFP4FP8)
					}
				}
			}
		case compute.OpTypeFusedActivation, compute.OpTypeFusedActivationVJP,
			compute.OpTypeFusedSoftmax, compute.OpTypeFusedLayerNorm, compute.OpTypeFusedLayerNormVJP,
			compute.OpTypeFusedRoPE:
			addMod(ptx.ModuleFused)
			addMod(ptx.ModuleShape)
		case compute.OpTypeFusedLinearAttention:
			cf.usesCuBLAS = true
			addMod(ptx.ModuleLinearAttn)
			addMod(ptx.ModuleLinearAttnTC)
			addMod(ptx.ModuleConvert)
		case compute.OpTypeConvertDType:
			addMod(ptx.ModuleConvert)
		case compute.OpTypeTranspose, compute.OpTypeBroadcastInDim, compute.OpTypeDynamicBroadcastInDim,
			compute.OpTypeSlice, compute.OpTypeConcatenate, compute.OpTypePad, compute.OpTypeDynamicPad,
			compute.OpTypeReverse, compute.OpTypeIota, compute.OpTypeDynamicIota, compute.OpTypeGather,
			compute.OpTypeScatterSum, compute.OpTypeScatterMax, compute.OpTypeScatterMin,
			compute.OpTypeDynamicSlice, compute.OpTypeDynamicUpdateSlice,
			compute.OpTypeDynamicShape, compute.OpTypeDynamicDimensionSize:
			addMod(ptx.ModuleShape)
		case compute.OpTypeReduceSum, compute.OpTypeReduceProduct, compute.OpTypeReduceMax, compute.OpTypeReduceMin:
			addMod(ptx.ModuleReduce)
			addMod(ptx.ModuleConvPoolBN)
		case compute.OpTypeReduceBitwiseAnd, compute.OpTypeReduceBitwiseOr, compute.OpTypeReduceBitwiseXor,
			compute.OpTypeReduceLogicalAnd, compute.OpTypeReduceLogicalOr, compute.OpTypeReduceLogicalXor,
			compute.OpTypeArgMinMax, compute.OpTypeCumSum, compute.OpTypeCumMax, compute.OpTypeRNGBitGenerator:
			addMod(ptx.ModuleReduce)
		case compute.OpTypeReduceWindow, compute.OpTypeSelectAndScatterMax, compute.OpTypeSelectAndScatterMin,
			compute.OpTypeBatchNormForInference, compute.OpTypeBatchNormForTraining, compute.OpTypeBatchNormGradient:
			addMod(ptx.ModuleConvPoolBN)
		case compute.OpTypeWhere, compute.OpTypeClamp, compute.OpTypeAdd, compute.OpTypeSub,
			compute.OpTypeMul, compute.OpTypeDiv, compute.OpTypeRem, compute.OpTypePow,
			compute.OpTypeMax, compute.OpTypeMin, compute.OpTypeAtan2,
			compute.OpTypeEqual, compute.OpTypeNotEqual, compute.OpTypeGreaterOrEqual,
			compute.OpTypeGreaterThan, compute.OpTypeLessOrEqual, compute.OpTypeLessThan,
			compute.OpTypeEqualTotalOrder, compute.OpTypeNotEqualTotalOrder,
			compute.OpTypeGreaterOrEqualTotalOrder, compute.OpTypeGreaterThanTotalOrder,
			compute.OpTypeLessOrEqualTotalOrder, compute.OpTypeLessThanTotalOrder,
			compute.OpTypeLogicalAnd, compute.OpTypeLogicalOr, compute.OpTypeLogicalXor,
			compute.OpTypeBitwiseAnd, compute.OpTypeBitwiseOr, compute.OpTypeBitwiseXor,
			compute.OpTypeShiftLeft, compute.OpTypeShiftRightArithmetic, compute.OpTypeShiftRightLogical,
			compute.OpTypeComplex:
			addMod(ptx.ModuleBinary)
		default:
			addMod(ptx.ModuleUnary)
		}
	}

	// Skip CUDA Graph capture for trivial 0-op or 1-op computations where capture/D2D overhead
	// exceeds eager launch latency.
	if liveGPUOps < 2 {
		return
	}

	mods := make([]string, 0, len(modSet))
	for m := range modSet {
		mods = append(mods, m)
	}
	cf.neededPTXModules = mods
	cf.graphCapturable = true
}

// buildPrefixCompiledFunc constructs cf.prefixCF for steps 0..splitStep-1 of a top-level
// function whose full-graph capture was blocked by a trailing control-flow op (e.g., While).
func buildPrefixCompiledFunc(cf *compiledFunc, splitStep int, usesCuBLAS, usesCuDNN bool, modSet map[string]struct{}) {
	if splitStep <= 0 || splitStep >= len(cf.nodes) {
		return
	}
	// Ensure no fusion cluster spans across splitStep.
	checkSkippedMap := func(m map[int]int) bool {
		for skippedID, leaderID := range m {
			if (skippedID < splitStep) != (leaderID < splitStep) {
				return false
			}
		}
		return true
	}
	if !checkSkippedMap(cf.multiDenseSkipped) ||
		!checkSkippedMap(cf.elemVMSkipped) ||
		!checkSkippedMap(cf.multiSliceSkipped) ||
		!checkSkippedMap(cf.qkvPrepSkipped) ||
		!checkSkippedMap(cf.conv1DStepSkipped) ||
		!checkSkippedMap(cf.linearAttnHistSkipped) ||
		!checkSkippedMap(cf.layerNormSumSkipped) {
		return
	}
	// Ensure no multi-output op before splitStep has projections at or after splitStep.
	for id := range splitStep {
		for _, proj := range cf.nodes[id].multiOutputs {
			if proj.id >= splitStep {
				return
			}
		}
	}

	cachedWeightSet := make(map[int]bool, len(cf.cachedWeightNodes))
	for _, cwID := range cf.cachedWeightNodes {
		cachedWeightSet[cwID] = true
	}

	var frontierIDs []int
	var hostOutIDs []int
	for id := range splitStep {
		if !cf.live[id] {
			continue
		}
		if cf.lastUse[id] < splitStep && !cf.isOutput[id] {
			continue
		}
		node := cf.nodes[id]
		if node.opType == compute.OpTypeParameter || node.opType == compute.OpTypeConstant ||
			(len(cf.constHoisted) > id && cf.constHoisted[id]) || cachedWeightSet[id] {
			continue
		}
		if len(cf.hostOnly) > id && cf.hostOnly[id] {
			hostOutIDs = append(hostOutIDs, id)
			continue
		}
		frontierIDs = append(frontierIDs, id)
	}
	if len(frontierIDs) == 0 {
		return
	}

	prefixIsOutput := make([]bool, splitStep)
	for _, id := range frontierIDs {
		prefixIsOutput[id] = true
	}
	var prefixHostOnly []bool
	if len(cf.hostOnly) >= splitStep {
		prefixHostOnly = cf.hostOnly[:splitStep]
	}
	var prefixConstHoisted []bool
	if len(cf.constHoisted) >= splitStep {
		prefixConstHoisted = cf.constHoisted[:splitStep]
	}
	mods := make([]string, 0, len(modSet))
	for m := range modSet {
		mods = append(mods, m)
	}

	prefixCF := &compiledFunc{
		name:                cf.name + ":prefix",
		nodes:               cf.nodes[:splitStep],
		constBufs:           cf.constBufs,
		inputNames:          cf.inputNames,
		inputShapes:         cf.inputShapes,
		outputIDs:           frontierIDs,
		lastUse:             cf.lastUse[:splitStep],
		isOutput:            prefixIsOutput,
		nodeHasDynamic:      cf.nodeHasDynamic[:splitStep],
		live:                cf.live[:splitStep],
		hostOnly:            prefixHostOnly,
		fusedActMul:         cf.fusedActMul,
		fusedGatedDense:     cf.fusedGatedDense,
		fusedMultiDense:     cf.fusedMultiDense,
		multiDenseSkipped:   cf.multiDenseSkipped,
		fusedElemVM:         cf.fusedElemVM,
		fusedMultiElemVM:    cf.fusedMultiElemVM,
		fusedElemVMReduce:   cf.fusedElemVMReduce,
		elemVMSkipped:       cf.elemVMSkipped,
		fusedMultiSlice:     cf.fusedMultiSlice,
		multiSliceSkipped:   cf.multiSliceSkipped,
		fusedQKVPrep:        cf.fusedQKVPrep,
		qkvPrepSkipped:      cf.qkvPrepSkipped,
		fusedConv1DStep:       cf.fusedConv1DStep,
		conv1DStepSkipped:     cf.conv1DStepSkipped,
		fusedLinearAttnHist:   cf.fusedLinearAttnHist,
		linearAttnHistSkipped: cf.linearAttnHistSkipped,
		layerNormSumSkipped:   cf.layerNormSumSkipped,
		mergedWeights:       cf.mergedWeights,
		scaledDenseWeights:  cf.scaledDenseWeights,
		scaledDenseBias:     cf.scaledDenseBias,
		scaledNormGamma:     cf.scaledNormGamma,
		quantColScaleSafe:   cf.quantColScaleSafe,
		constHoisted:        prefixConstHoisted,
		graphCapturable:     true,
		hasDynamicShapes:    cf.hasDynamicShapes,
		usesCuBLAS:          usesCuBLAS,
		usesCuDNN:           usesCuDNN,
		neededPTXModules:    mods,
		prefixHostOutIDs:    hostOutIDs,
	}
	analyzeClosureHostEval(prefixCF)
	if prefixCF.prefixHostEvalFailed {
		return
	}
	cf.prefixSplitStep = splitStep
	cf.prefixCF = prefixCF
	if debugCUDAGraph {
		fmt.Fprintf(os.Stderr, "[cudagraph] %q enabled prefix capture: steps=0..%d frontier=%d hostFrontier=%d\n",
			cf.name, splitStep-1, len(frontierIDs), len(hostOutIDs))
	}
}

func buildGraphCacheKey(paramBufs []*Buffer, donate []bool) string {
	var sb strings.Builder
	sb.Grow(len(paramBufs) * 20)
	for i, buf := range paramBufs {
		if i > 0 {
			sb.WriteByte(';')
		}
		sb.WriteString(buf.shape.String())
		if i < len(donate) && donate[i] && buf.isUniquelyOwnedLocked() {
			sb.WriteString(":d")
		}
	}
	return sb.String()
}

// destroyGraphsInContextLocked destroys all cached CUgraphExec handles owned by e.
// Caller must ensure no Execute() calls are active (called from Finalize).
func (e *Executable) destroyGraphsInContextLocked() {
	if e == nil || e.backend == nil || e.backend.devCtx == nil || len(e.graphCaches) == 0 {
		return
	}
	var toDestroy []driver.GraphExec
	for i, c := range e.graphCaches {
		if c == nil {
			continue
		}
		for _, entry := range c.entries {
			if entry != nil && entry.graphExec != 0 {
				toDestroy = append(toDestroy, entry.graphExec)
				entry.graphExec = 0
			}
		}
		e.graphCaches[i] = nil
	}
	for i, cmap := range e.closureGraphCaches {
		for _, c := range cmap {
			if c == nil {
				continue
			}
			for _, entry := range c.entries {
				if entry != nil && entry.graphExec != 0 {
					toDestroy = append(toDestroy, entry.graphExec)
					entry.graphExec = 0
				}
			}
		}
		e.closureGraphCaches[i] = nil
	}
	if len(toDestroy) == 0 {
		return
	}
	_ = e.backend.devCtx.WithContext(func() error {
		for _, ge := range toDestroy {
			_ = e.backend.api.GraphExecDestroy(ge)
		}
		return nil
	})
}

// execWithCUDAGraphInContext attempts to execute e.mainFn on lane via a captured CUDA Graph
// backed by lane's shared VRAM arena. Returns handled=false (with nil error) if this call
// should fall back to eager execution.
// Caller must already own lane and be inside b.devCtx.WithContext.
func (e *Executable) execWithCUDAGraphInContext(
	lane *execLane,
	paramBufs []*Buffer,
	donate []bool,
	cachedWeights map[int]*Buffer,
	deviceNum compute.DeviceNum,
	consumedDonate []bool,
) (outBufs []*Buffer, handled bool, err error) {
	cache := e.graphCaches[lane.index]
	if cache == nil {
		cache = &laneGraphCache{entries: make(map[string]*capturedGraphEntry)}
		e.graphCaches[lane.index] = cache
	}
	outs, _, handled, err := e.execCompiledFuncWithCUDAGraphInContext(e.mainFn, cache, lane, paramBufs, donate, cachedWeights, deviceNum, consumedDonate)
	return outs, handled, err
}

// execPrefixWithCUDAGraphInContext executes cf.prefixCF (the capturable pre-control-flow
// prefix of a top-level function, e.g. an encoder before a While loop) via a captured CUDA Graph.
func (e *Executable) execPrefixWithCUDAGraphInContext(
	prefixCF *compiledFunc,
	lane *execLane,
	paramBufs []*Buffer,
	donate []bool,
	cachedWeights map[int]*Buffer,
	deviceNum compute.DeviceNum,
	consumedDonate []bool,
) (outBufs []*Buffer, hostBufs []*Buffer, handled bool, err error) {
	cmap := e.closureGraphCaches[lane.index]
	if cmap == nil {
		cmap = make(map[*compiledFunc]*laneGraphCache, 2)
		e.closureGraphCaches[lane.index] = cmap
	}
	cache := cmap[prefixCF]
	if cache == nil {
		cache = &laneGraphCache{entries: make(map[string]*capturedGraphEntry)}
		cmap[prefixCF] = cache
	}
	return e.execCompiledFuncWithCUDAGraphInContext(prefixCF, cache, lane, paramBufs, donate, cachedWeights, deviceNum, consumedDonate)
}

func (e *Executable) execCompiledFuncWithCUDAGraphInContext(
	cf *compiledFunc,
	cache *laneGraphCache,
	lane *execLane,
	paramBufs []*Buffer,
	donate []bool,
	cachedWeights map[int]*Buffer,
	deviceNum compute.DeviceNum,
	consumedDonate []bool,
) (outBufs []*Buffer, hostBufs []*Buffer, handled bool, err error) {
	b := e.backend
	api := b.api
	stream := lane.stream

	var dimSpecKey string
	var outHostMeta []hostMetaVal
	if len(cf.hostEvalSteps) > 0 || cf.hasDynDimSpecOps {
		var hostOk bool
		dimSpecKey, outHostMeta, hostOk = evalClosureHostMetaCached(cache, cf, paramBufs, nil, nil)
		if !hostOk {
			if debugCUDAGraph {
				fmt.Fprintf(os.Stderr, "[cudagraph] %q skip: hostMeta eval failed\n", cf.name)
			}
			return nil, nil, false, nil
		}
	}

	buildHostOutBufs := func() []*Buffer {
		if len(cf.prefixHostOutIDs) == 0 {
			return nil
		}
		base := len(cf.outputIDs)
		hBufs := make([]*Buffer, len(cf.prefixHostOutIDs))
		for j := range cf.prefixHostOutIDs {
			hm := outHostMeta[base+j]
			hb := &Buffer{
				backend:            b,
				shape:              hm.shape,
				deviceNum:          deviceNum,
				hasHostScalarInt:   hm.hasScalarInt,
				hostScalarInt:      hm.scalarInt,
				hasHostScalarBool:  hm.hasScalarBool,
				hostScalarBool:     hm.scalarBool,
				hasHostScalarFloat: hm.hasScalarFloat,
				hostScalarFloat:    hm.scalarFloat,
				hostIntVec:         hm.intVec,
			}
			hBufs[j] = hb
		}
		return hBufs
	}

	key := buildGraphCacheKey(paramBufs, donate)
	if dimSpecKey != "" {
		key += "|d:" + dimSpecKey
	}
	entry := cache.entries[key]
	if entry != nil && entry.disabled {
		return nil, nil, false, nil
	}

	// Fast path: cache hit with valid arena generation and matching direct input pointers!
	if entry != nil && entry.graphExec != 0 && entry.arenaGen == lane.graphArenaGen && entry.directPtrsMatch(paramBufs, cachedWeights) {
		entry.lastUsed = cache.nextSeq()
		outs, rErr := e.replayCUDAGraphInContext(lane, entry, paramBufs, nil, donate, deviceNum, consumedDonate)
		if rErr == nil && len(outHostMeta) > 0 {
			applyHostOutMeta(outs, outHostMeta[:len(cf.outputIDs)])
		}
		return outs, buildHostOutBufs(), true, rErr
	}

	// For dynamic-shape executables, defer CUDA Graph capture until a concrete shape key has
	// been observed at least once before. One-off variable-length inputs (e.g. unpadded TTS
	// sentences or varying sequence lengths) execute eagerly with zero capture overhead, while
	// repeated shapes (warmed-up inference, bucketed batches) capture on call #2 and replay on #3+.
	if cf.hasDynamicShapes && (entry == nil || entry.seenCount == 0) {
		if entry == nil {
			if len(cache.entries) >= maxCachedGraphsPerLane {
				var lruKey string
				var lruEntry *capturedGraphEntry
				for k, old := range cache.entries {
					if lruEntry == nil || old.lastUsed < lruEntry.lastUsed {
						lruKey = k
						lruEntry = old
					}
				}
				if lruEntry != nil {
					if lruEntry.graphExec != 0 {
						_ = api.GraphExecDestroy(lruEntry.graphExec)
						lruEntry.graphExec = 0
					}
					delete(cache.entries, lruKey)
				}
			}
			entry = &capturedGraphEntry{}
			cache.entries[key] = entry
		}
		entry.seenCount++
		entry.lastUsed = cache.nextSeq()
		return nil, nil, false, nil
	}

	// Capture or update path:
	// 1. Classify inputs into staged small slots vs direct pointers.
	//    - Read-only weights, biases, and gammas keep identical pointers across calls, so we
	//      never pre-stage float inputs (avoiding hundreds of MiB of redundant D2D weight copies!).
	//    - Small integer/bool inputs (<= 64 KiB: tokens, positions, masks) are pre-staged on
	//      capture #1.
	//    - Any direct non-in-place-output input <= 64 MiB (up to 128 MiB total staged) whose
	//      pointer changed since the previous capture is adaptively promoted to stagedParams so
	//      future calls hit the fast zero-update replay path.
	var stagedParams map[int]bool
	var currentStagedBytes uintptr
	if entry != nil && len(entry.stagedParams) > 0 {
		stagedParams = make(map[int]bool, len(entry.stagedParams)+4)
		for k := range entry.stagedParams {
			stagedParams[k] = true
			if k < len(paramBufs) {
				currentStagedBytes += alignUp256(uintptr(paramBufs[k].shape.ByteSize()))
			}
		}
	}
	if entry != nil && entry.graphExec != 0 {
		donatedOutParams := make(map[int]bool, len(entry.outputSources))
		for _, os := range entry.outputSources {
			if os.kind == outSourceDonatedInput {
				donatedOutParams[os.paramIdx] = true
			}
		}
		for _, di := range entry.directInputs {
			if donatedOutParams[di.paramIdx] {
				// Never promote donated buffers that are returned in-place as graph outputs
				// (e.g. model weights, optimizer state, KV caches): keep them direct so
				// in-place updates avoid D2D copies, and let cuGraphExecUpdate handle pointer changes.
				// Conversely, read-only batch inputs marked donate=true (not returned in-place)
				// whose pointers vary every step ARE promoted to stagedParams so replay never
				// re-captures on every batch!
				continue
			}
			ptr, pErr := paramBufs[di.paramIdx].devicePtrLocked()
			if pErr == nil && ptr != di.ptr {
				byteSize := uintptr(paramBufs[di.paramIdx].shape.ByteSize())
				aligned := alignUp256(byteSize)
				if byteSize > 0 && byteSize <= maxGraphStageInputBytes && currentStagedBytes+aligned <= maxGraphTotalStagedBytes {
					if stagedParams == nil {
						stagedParams = make(map[int]bool, 4)
					}
					stagedParams[di.paramIdx] = true
					currentStagedBytes += aligned
				}
			}
		}
	}

	var stagedInputs []stagedInputSlot
	var directInputs []directInputSlot
	var stagedPrefix uintptr
	paramShapes := make([]shapes.Shape, len(paramBufs))
	for i, buf := range paramBufs {
		paramShapes[i] = buf.shape
		byteSize := uintptr(buf.shape.ByteSize())
		if byteSize == 0 {
			continue
		}
		shouldStage := (stagedParams != nil && stagedParams[i]) || isPreStagedInput(buf, byteSize)
		if shouldStage {
			if stagedParams == nil {
				stagedParams = make(map[int]bool, 4)
			}
			stagedParams[i] = true
			off := stagedPrefix
			stagedPrefix += alignUp256(byteSize)
			stagedInputs = append(stagedInputs, stagedInputSlot{
				paramIdx: i,
				offset:   off,
				byteSize: byteSize,
			})
		} else {
			ptr, pErr := buf.devicePtrLocked()
			if pErr != nil {
				return nil, nil, false, pErr
			}
			directInputs = append(directInputs, directInputSlot{
				paramIdx: i,
				ptr:      ptr,
			})
		}
	}

	// 2. Preload PTX modules and warm up cuBLAS/cuBLASLt BEFORE stream capture so no lazy
	//    driver module load or cuBLAS context init happens inside cuStreamBeginCapture.
	if err := b.ptxReg.PreloadModulesInContext(cf.neededPTXModules); err != nil {
		if debugCUDAGraph {
			fmt.Fprintf(os.Stderr, "[cudagraph] %q skip: PreloadModules failed: %v\n", cf.name, err)
		}
		return nil, nil, false, nil
	}
	if cf.usesCuBLAS {
		if err := lane.warmupCuBLASForCaptureInContext(); err != nil {
			if debugCUDAGraph {
				fmt.Fprintf(os.Stderr, "[cudagraph] %q skip: warmupCuBLAS failed: %v\n", cf.name, err)
			}
			return nil, nil, false, nil
		}
	}
	if cf.usesCuDNN && b.cfg.useCuDNN {
		_, _, _, _ = lane.initCuDNNInContext()
	}
	// Pre-create auxiliary fork streams/events outside capture so multi-stream DAG capture
	// can fork independent pure-PTX tail chains (e.g. AdamW + EMA updates), ConvGeneral
	// dKernel ops, and double-buffered quantized weight dequantization across SMs.
	if len(cf.nodes) >= minForkEligibleNodes || hasQuantDequantPrefetchCandidate(cf) {
		if err := lane.initGraphForkStreamsInContext(); err == nil && cf.usesCuDNN {
			lane.initBwdHandlesForCaptureInContext(b.cfg.useCuDNN)
		}
	}

	// 3. Ensure lane's shared VRAM arena is large enough using upfront shape/liveness estimation.
	neededBytes := estimateGraphArenaBytes(cf, paramShapes, stagedPrefix)
	if entry != nil && entry.neededArenaBytes > neededBytes {
		neededBytes = entry.neededArenaBytes
	}

	var capturedGraph driver.Graph
	var outSources []graphOutSource
	var capturedCWSlots []cachedWeightSlot
	var arenaGen uint64
	var finalHighWater uintptr

	// At most 2 attempts: attempt 0 uses upfront estimate; attempt 1 runs only if an op's
	// internal scratch overflowed the upfront estimate and we grew the arena to fit.
	for attempt := range 2 {
		arenaPtr, gen, aErr := lane.ensureGraphArenaInContext(neededBytes)
		if aErr != nil {
			if debugCUDAGraph {
				fmt.Fprintf(os.Stderr, "[cudagraph] %q skip: ensureGraphArena(%d MiB) failed: %v\n", cf.name, neededBytes>>20, aErr)
			}
			return nil, nil, false, nil
		}
		arenaGen = gen

		// Build capture parameter proxies:
		// - Staged small inputs point to fixed arena slots (never freed to dynamic free-list).
		// - Direct large inputs use non-freeing proxy storage with the exact same CUdeviceptr,
		//   guaranteeing atomic rollback (userInput is untouched) if capture fails.
		captureParams := make([]*Buffer, len(paramBufs))
		captureDonate := make([]bool, len(paramBufs))
		proxyStorages := make(map[*bufferStorage]int, len(directInputs))
		stagedIdx := 0
		for i, buf := range paramBufs {
			byteSize := uintptr(buf.shape.ByteSize())
			var st *bufferStorage
			if byteSize == 0 {
				st = &bufferStorage{backend: b, deviceNum: deviceNum, arenaOwned: true}
			} else if stagedIdx < len(stagedInputs) && stagedInputs[stagedIdx].paramIdx == i {
				si := stagedInputs[stagedIdx]
				stagedIdx++
				st = &bufferStorage{
					backend:    b,
					deviceNum:  deviceNum,
					byteSize:   si.byteSize,
					ptr:        arenaPtr + driver.DevicePtr(si.offset),
					arenaOwned: true, // arena == nil so never returned to dynamic free-list
				}
				captureDonate[i] = false
			} else {
				ptr, _ := buf.devicePtrLocked()
				st = &bufferStorage{
					backend:    b,
					deviceNum:  deviceNum,
					byteSize:   byteSize,
					ptr:        ptr,
					arenaOwned: true, // NEVER calls cuMemFree on user's buffer
				}
				proxyStorages[st] = i
				if i < len(donate) && donate[i] && buf.isUniquelyOwnedLocked() {
					captureDonate[i] = true
				}
			}
			st.refs.Store(1)
			captureParams[i] = &Buffer{
				backend:            b,
				shape:              buf.shape.Clone(),
				deviceNum:          deviceNum,
				storage:            st,
				hasHostScalarInt:   buf.hasHostScalarInt,
				hostScalarInt:      buf.hostScalarInt,
				hasHostScalarBool:  buf.hasHostScalarBool,
				hostScalarBool:     buf.hostScalarBool,
				hasHostScalarFloat: buf.hasHostScalarFloat,
				hostScalarFloat:    buf.hostScalarFloat,
				hostIntVec:         buf.hostIntVec,
			}
		}

		// Record which constant storages belong to cf.constBufs for zero-copy const outputs.
		constStorageMap := make(map[*bufferStorage]*Buffer, len(cf.constBufs))
		for _, cb := range cf.constBufs {
			if cb != nil && cb.storage != nil {
				constStorageMap[cb.storage] = cb
			}
		}

		var captureCachedWeights map[int]*Buffer
		var cwSlots []cachedWeightSlot
		if len(cachedWeights) > 0 {
			captureCachedWeights = make(map[int]*Buffer, len(cachedWeights))
			cwSlots = make([]cachedWeightSlot, 0, len(cachedWeights))
			for nodeID, cw := range cachedWeights {
				ptr, pErr := cw.devicePtrLocked()
				if pErr != nil {
					continue
				}
				cwSlots = append(cwSlots, cachedWeightSlot{nodeID: nodeID, ptr: ptr})
				st := &bufferStorage{
					backend:    b,
					deviceNum:  deviceNum,
					byteSize:   uintptr(cw.shape.ByteSize()),
					ptr:        ptr,
					arenaOwned: true, // NEVER calls cuMemFree on backend-cached weight
				}
				st.refs.Store(1)
				captureCachedWeights[nodeID] = &Buffer{backend: b, shape: cw.shape.Clone(), deviceNum: deviceNum, storage: st}
			}
		}

		capArena := newGraphCaptureArena(arenaPtr, lane.graphArenaCap, stagedPrefix)
		capConsumed := make([]bool, len(paramBufs))

		if bErr := api.StreamBeginCapture(stream, driver.StreamCaptureModeThreadLocal); bErr != nil {
			e.recordCaptureFailure(cache, key)
			return nil, nil, false, nil
		}
		lane.activeArena = capArena
		capOuts, capErr := e.execFuncInContextWithProf(cf, captureParams, captureDonate, nil, captureCachedWeights, deviceNum, stream, capConsumed, nil)
		lane.activeArena = nil

		g, endErr := api.StreamEndCapture(stream)
		if capErr != nil || endErr != nil || g == 0 {
			if debugCUDAGraph {
				fmt.Fprintf(os.Stderr, "[cudagraph] %q capture failed (attempt %d): capErr=%v endErr=%v g=%v\n", cf.name, attempt, capErr, endErr, g)
			}
			if g != 0 {
				_ = api.GraphDestroy(g)
			}
			for _, ob := range capOuts {
				_ = ob.finalizeOnStreamInContextLocked(stream)
			}
			e.recordCaptureFailure(cache, key)
			return nil, nil, false, nil
		}

		// If the upfront arena estimate overflowed, grow the arena to exact highWater + headroom
		// and recapture once so the final graph has zero cuMemAllocAsync nodes.
		if capArena.overflowed && attempt == 0 {
			_ = api.GraphDestroy(g)
			for _, ob := range capOuts {
				_ = ob.finalizeOnStreamInContextLocked(stream)
			}
			peak := max(capArena.peakHighWater, capArena.highWater)
			neededBytes = alignUp256(peak + peak/4 + (64 << 10))
			continue
		}

		// Classify every captured output buffer's backing memory before releasing temporary wrappers.
		sources := make([]graphOutSource, len(capOuts))
		allClassified := true
		arenaEnd := arenaPtr + driver.DevicePtr(lane.graphArenaCap)
		for j, ob := range capOuts {
			outShape := ob.shape.Clone()
			byteSize := uintptr(outShape.ByteSize())
			if byteSize == 0 {
				sources[j] = graphOutSource{kind: outSourceZero, shape: outShape}
				continue
			}
			if pIdx, isProxy := proxyStorages[ob.storage]; isProxy {
				kind := outSourceAliasInput
				if capConsumed[pIdx] {
					kind = outSourceDonatedInput
				}
				sources[j] = graphOutSource{
					kind:       kind,
					shape:      outShape,
					byteSize:   byteSize,
					byteOffset: ob.byteOffset,
					paramIdx:   pIdx,
				}
				continue
			}
			if cb, isConst := constStorageMap[ob.storage]; isConst {
				sources[j] = graphOutSource{
					kind:       outSourceConst,
					shape:      outShape,
					byteSize:   byteSize,
					byteOffset: ob.byteOffset,
					constBuf:   cb,
				}
				continue
			}
			obPtr, pErr := ob.devicePtrLocked()
			if pErr == nil && obPtr >= arenaPtr && obPtr+driver.DevicePtr(byteSize) <= arenaEnd {
				sources[j] = graphOutSource{
					kind:     outSourceArena,
					shape:    outShape,
					byteSize: byteSize,
					offset:   uintptr(obPtr - arenaPtr),
				}
				continue
			}
			// Output came from an unmanaged/pool allocation outside the arena: abort capture cleanly.
			allClassified = false
			break
		}
		for _, ob := range capOuts {
			_ = ob.finalizeOnStreamInContextLocked(stream)
		}

		if !allClassified {
			if debugCUDAGraph {
				fmt.Fprintf(os.Stderr, "[cudagraph] %q capture failed: unclassified output\n", cf.name)
			}
			_ = api.GraphDestroy(g)
			e.recordCaptureFailure(cache, key)
			return nil, nil, false, nil
		}

		capturedGraph = g
		outSources = sources
		capturedCWSlots = cwSlots
		finalHighWater = max(capArena.peakHighWater, capArena.highWater)
		break
	}

	if capturedGraph == 0 {
		e.recordCaptureFailure(cache, key)
		return nil, nil, false, nil
	}

	// 4. Update existing GraphExec in-place (fast ~0.2ms path when only direct pointers changed)
	//    or instantiate a fresh GraphExec.
	if entry == nil {
		if len(cache.entries) >= maxCachedGraphsPerLane {
			// Evict the single least-recently-used entry instead of wiping the whole cache.
			var lruKey string
			var lruEntry *capturedGraphEntry
			for k, old := range cache.entries {
				if lruEntry == nil || old.lastUsed < lruEntry.lastUsed {
					lruKey = k
					lruEntry = old
				}
			}
			if lruEntry != nil {
				if lruEntry.graphExec != 0 {
					_ = api.GraphExecDestroy(lruEntry.graphExec)
					lruEntry.graphExec = 0
				}
				delete(cache.entries, lruKey)
			}
		}
		entry = &capturedGraphEntry{}
		cache.entries[key] = entry
	}
	entry.lastUsed = cache.nextSeq()

	if entry.graphExec != 0 {
		updated, _ := api.GraphExecUpdate(entry.graphExec, capturedGraph)
		if !updated {
			_ = api.GraphExecDestroy(entry.graphExec)
			entry.graphExec = 0
		}
	}
	if entry.graphExec == 0 {
		ge, iErr := api.GraphInstantiate(capturedGraph, 0)
		_ = api.GraphDestroy(capturedGraph)
		if iErr != nil {
			if debugCUDAGraph {
				fmt.Fprintf(os.Stderr, "[cudagraph] %q skip: GraphInstantiate failed: %v\n", cf.name, iErr)
			}
			e.recordCaptureFailure(cache, key)
			return nil, nil, false, nil
		}
		entry.graphExec = ge
	} else {
		_ = api.GraphDestroy(capturedGraph)
	}

	entry.arenaGen = arenaGen
	if finalHighWater > entry.neededArenaBytes {
		entry.neededArenaBytes = finalHighWater
	}
	entry.stagedPrefix = stagedPrefix
	entry.stagedParams = stagedParams
	entry.stagedInputs = stagedInputs
	entry.directInputs = directInputs
	entry.cachedWeightSlots = capturedCWSlots
	entry.outputSources = outSources
	entry.captureFailures = 0

	if debugCUDAGraph {
		fmt.Fprintf(os.Stderr, "[cudagraph] %q lane=%d captured/updated: staged=%d direct=%d highWater=%d MiB\n",
			cf.name, lane.index, len(stagedInputs), len(directInputs), finalHighWater>>20)
	}
	// 5. Launch the newly captured/updated graph now!
	outs, rErr := e.replayCUDAGraphInContext(lane, entry, paramBufs, nil, donate, deviceNum, consumedDonate)
	if rErr == nil && len(outHostMeta) > 0 {
		applyHostOutMeta(outs, outHostMeta[:len(cf.outputIDs)])
	}
	return outs, buildHostOutBufs(), true, rErr
}

func (e *Executable) recordCaptureFailure(cache *laneGraphCache, key string) {
	entry := cache.entries[key]
	if entry == nil {
		entry = &capturedGraphEntry{}
		cache.entries[key] = entry
	}
	entry.captureFailures++
	if entry.captureFailures >= maxGraphCaptureFailures {
		entry.disabled = true
	}
}

func (e *Executable) replayCUDAGraphInContext(
	lane *execLane,
	entry *capturedGraphEntry,
	paramBufs []*Buffer,
	capBufs []*Buffer,
	donate []bool,
	deviceNum compute.DeviceNum,
	consumedDonate []bool,
) ([]*Buffer, error) {
	b := e.backend
	api := b.api
	stream := lane.stream
	arenaPtr := lane.graphArenaPtr

	// 1. Copy small staged inputs into their fixed arena slots (async on stream).
	for _, si := range entry.stagedInputs {
		srcPtr, err := paramBufs[si.paramIdx].devicePtrLocked()
		if err != nil {
			return nil, err
		}
		if err := api.MemcpyDtoDAsync(arenaPtr+driver.DevicePtr(si.offset), srcPtr, si.byteSize, stream); err != nil {
			return nil, err
		}
	}

	// 2. Replay the entire computation graph in a single driver call!
	if err := api.GraphLaunch(entry.graphExec, stream); err != nil {
		return nil, err
	}

	// 3. Materialize independently owned output buffers (async D2D on stream).
	outs := make([]*Buffer, len(entry.outputSources))
	var adoptedDirect map[int]*Buffer

	cleanupOuts := func(upTo int) {
		for k := range upTo {
			if outs[k] != nil {
				_ = outs[k].finalizeOnStreamInContextLocked(stream)
				outs[k] = nil
			}
		}
	}

	// First pass: handle direct donated inputs and mark aliased inputs so they aren't
	// mistakenly claimed as reusable destination buffers by outSourceArena below.
	var aliasedInput map[int]bool
	for j, src := range entry.outputSources {
		if src.kind == outSourceAliasInput {
			if aliasedInput == nil {
				aliasedInput = make(map[int]bool, 4)
			}
			aliasedInput[src.paramIdx] = true
			continue
		}
		if src.kind != outSourceDonatedInput {
			continue
		}
		if adoptedDirect != nil {
			if prev, ok := adoptedDirect[src.paramIdx]; ok {
				alias, err := prev.aliasWithShapeOffsetLocked(src.shape, src.byteOffset, false)
				if err != nil {
					cleanupOuts(len(outs))
					return nil, err
				}
				outs[j] = alias
				continue
			}
		}
		adopted, err := paramBufs[src.paramIdx].adoptStorageLocked()
		if err != nil {
			cleanupOuts(len(outs))
			return nil, err
		}
		consumedDonate[src.paramIdx] = true
		adopted.shape = src.shape.Clone()
		adopted.byteOffset = src.byteOffset
		adopted.hasHostScalarInt = false
		adopted.hasHostScalarBool = false
		if adoptedDirect == nil {
			adoptedDirect = make(map[int]*Buffer, 4)
		}
		adoptedDirect[src.paramIdx] = adopted
		outs[j] = adopted
	}

	// Second pass: materialize zero, const, aliased, and arena outputs.
	for j, src := range entry.outputSources {
		if src.kind == outSourceDonatedInput {
			continue
		}
		switch src.kind {
		case outSourceZero:
			ob, err := b.allocBufferOnStreamInContextLocked(deviceNum, src.shape, stream, false)
			if err != nil {
				cleanupOuts(len(outs))
				return nil, err
			}
			outs[j] = ob
		case outSourceConst:
			alias, err := src.constBuf.aliasWithShapeOffsetLocked(src.shape, src.byteOffset, false)
			if err != nil {
				cleanupOuts(len(outs))
				return nil, err
			}
			outs[j] = alias
		case outSourceAliasInput:
			alias, err := paramBufs[src.paramIdx].aliasWithShapeOffsetLocked(src.shape, src.byteOffset, false)
			if err != nil {
				cleanupOuts(len(outs))
				return nil, err
			}
			outs[j] = alias
		case outSourceAliasCap:
			alias, err := capBufs[src.paramIdx].aliasWithShapeOffsetLocked(src.shape, src.byteOffset, false)
			if err != nil {
				cleanupOuts(len(outs))
				return nil, err
			}
			outs[j] = alias
		case outSourceArena:
			// Reuse a matching unconsumed donated input buffer if available (preferring slot j==k
			// so While loop state buffers keep stable VRAM pointers across iterations), otherwise
			// allocate a fresh buffer.
			var dstBuf *Buffer
			tryAdoptParam := func(k int) bool {
				if k < 0 || k >= len(paramBufs) || k >= len(donate) || !donate[k] || consumedDonate[k] || aliasedInput[k] {
					return false
				}
				if !paramBufs[k].isUniquelyOwnedLocked() || !paramBufs[k].shape.Equal(src.shape) {
					return false
				}
				adopted, err := paramBufs[k].adoptStorageLocked()
				if err != nil {
					return false
				}
				consumedDonate[k] = true
				adopted.hasHostScalarInt = false
				adopted.hasHostScalarBool = false
				adopted.hostIntVec = nil
				dstBuf = adopted
				return true
			}
			if !tryAdoptParam(j) {
				for k := range paramBufs {
					if k != j && tryAdoptParam(k) {
						break
					}
				}
			}
			if dstBuf == nil {
				var err error
				dstBuf, err = b.allocBufferOnStreamInContextLocked(deviceNum, src.shape, stream, false)
				if err != nil {
					cleanupOuts(len(outs))
					return nil, err
				}
			}
			dstPtr, err := dstBuf.devicePtrLocked()
			if err != nil {
				_ = dstBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOuts(len(outs))
				return nil, err
			}
			if err := api.MemcpyDtoDAsync(dstPtr, arenaPtr+driver.DevicePtr(src.offset), src.byteSize, stream); err != nil {
				_ = dstBuf.finalizeOnStreamInContextLocked(stream)
				cleanupOuts(len(outs))
				return nil, err
			}
			outs[j] = dstBuf
		default:
			cleanupOuts(len(outs))
			return nil, errors.Errorf("backend %q: unknown CUDA graph output source kind %d", BackendName, src.kind)
		}
	}

	return outs, nil
}
