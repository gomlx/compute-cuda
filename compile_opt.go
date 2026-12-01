// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

const (
	maxHoistSingleTensorBytes = 1 << 20  // 1 MiB max per hoisted constant-expression tensor (avoids caching giant broadcasts)
	maxHoistTotalBytes        = 32 << 20 // 32 MiB max total hoisted VRAM per compiled executable
)

// compileOptState holds mutable compilation state shared across registered graphPasses.
type compileOptState struct {
	live              []bool
	isOutput          []bool
	fusedActMul       map[int]compute.ActivationType
	fusedGatedDense   map[int]fusedGatedDenseSpec
	fusedMultiDense   map[int]fusedMultiDenseSpec
	multiDenseSkipped map[int]int // skipped member node ID -> lead node ID
}

// countUses counts live consumers of each node (including closure captures and function outputs).
func (s *compileOptState) countUses(fn *Function) []int {
	useCount := make([]int, len(fn.nodes))
	for step, node := range fn.nodes {
		if !s.live[step] {
			continue
		}
		for _, in := range node.inputs {
			useCount[in.id]++
		}
		for _, capList := range node.closureCaptures {
			for _, capNode := range capList {
				useCount[capNode.id]++
			}
		}
	}
	for id, out := range s.isOutput {
		if out {
			useCount[id]++
		}
	}
	return useCount
}

// pruneDead recalculates reachability from outputs and parameters so any nodes orphaned
// by an optimization pass are marked dead before subsequent passes run.
func (s *compileOptState) pruneDead(fn *Function) {
	newLive := make([]bool, len(fn.nodes))
	queue := make([]int, 0, len(fn.outputs)+len(fn.params))
	mark := func(id int) {
		if id >= 0 && id < len(newLive) && !newLive[id] {
			newLive[id] = true
			queue = append(queue, id)
		}
	}
	for _, out := range fn.outputs {
		mark(out.id)
	}
	for _, p := range fn.params {
		mark(p.id)
	}
	for len(queue) > 0 {
		id := queue[len(queue)-1]
		queue = queue[:len(queue)-1]
		node := fn.nodes[id]
		if node.parentNode != nil {
			mark(node.parentNode.id)
		}
		if leadID, ok := s.multiDenseSkipped[id]; ok {
			mark(leadID)
		}
		for _, in := range node.inputs {
			mark(in.id)
		}
		for _, capList := range node.closureCaptures {
			for _, capNode := range capList {
				mark(capNode.id)
			}
		}
	}
	s.live = newLive
}

// graphPass is a compile-time IR pattern-matching / optimization pass registered via
// registerGraphPass and executed in descending priority order during Builder.Compile().
type graphPass interface {
	Name() string
	Apply(fn *Function, state *compileOptState) (modified bool)
}

type priorityGraphPass struct {
	priority int
	pass     graphPass
}

var registeredGraphPasses []priorityGraphPass

// registerGraphPass registers a compile-time IR optimization pass. Higher priority runs first.
// Must only be called from init().
func registerGraphPass(priority int, pass graphPass) {
	registeredGraphPasses = append(registeredGraphPasses, priorityGraphPass{priority: priority, pass: pass})
	slices.SortFunc(registeredGraphPasses, func(a, b priorityGraphPass) int {
		if a.priority > b.priority {
			return -1
		}
		if a.priority < b.priority {
			return 1
		}
		return 0
	})
}

func runGraphPasses(fn *Function, state *compileOptState) {
	for _, entry := range registeredGraphPasses {
		if entry.pass.Apply(fn, state) {
			state.pruneDead(fn)
		}
	}
}

func init() {
	registerGraphPass(100, &scalarBroadcastFoldPass{})
	registerGraphPass(90, &fuseActMulPass{})
	registerGraphPass(85, &fuseSiblingDensePass{})
	registerGraphPass(80, &fuseLayerNormResidualPass{})
}

// shapesMatchForBinaryFusion reports whether two operands of an already-validated elementwise
// binary op (Add/Mul) have compatible shapes for fusion (i.e. neither was scalar-folded by
// ScalarBroadcastFold, and all known dimensions match). Unnamed dynamic dimensions are allowed
// because compute.StandardOps Add/Mul require identical runtime shapes (and the fused executors
// also validate runtime shape equality).
func shapesMatchForBinaryFusion(a, b shapes.Shape) bool {
	if a.DType != b.DType || a.Rank() != b.Rank() {
		return false
	}
	for i, da := range a.Dimensions {
		db := b.Dimensions[i]
		if da >= 0 && db >= 0 && da != db {
			return false
		}
	}
	return true
}

// scalarBroadcastFoldPass bypasses BroadcastInDim nodes whose source is a size-1 scalar
// when feeding a standard float binary op, allowing binary_scalar[_vec] to execute directly
// without materializing the broadcasted tensor.
type scalarBroadcastFoldPass struct{}

func (*scalarBroadcastFoldPass) Name() string { return "ScalarBroadcastFold" }

func (*scalarBroadcastFoldPass) Apply(fn *Function, state *compileOptState) bool {
	modified := false
	for step, node := range fn.nodes {
		if !state.live[step] || len(node.inputs) != 2 {
			continue
		}
		switch node.opType {
		case compute.OpTypeAdd, compute.OpTypeSub, compute.OpTypeMul, compute.OpTypeDiv,
			compute.OpTypeMax, compute.OpTypeMin:
		default:
			continue
		}
		dt := node.shape.DType
		if dt != dtypes.Float32 && dt != dtypes.Float16 && dt != dtypes.BFloat16 {
			continue
		}
		for i, in := range node.inputs {
			if in.opType != compute.OpTypeBroadcastInDim || len(in.inputs) != 1 {
				continue
			}
			src := in.inputs[0]
			if !src.shape.IsDynamic() && src.shape.Size() == 1 && src.shape.DType == dt {
				// Avoid folding both inputs to scalars (would shrink output shape).
				other := node.inputs[1-i]
				if other.shape.Equal(node.shape) {
					node.inputs[i] = src
					modified = true
				}
			}
		}
	}
	return modified
}

// fuseActMulPass performs compile-time peephole fusion of gated activations:
//
//	Mul(FusedActivation(gate, act), up)  or  Mul(up, FusedActivation(gate, act))
//
// (e.g., GeGLU / SiGLU in Gemma / Llama / Qwen) when the FusedActivation node has a single
// live consumer, is not a function output, is a single-input float activation (!= SwiGLU),
// and gate and up have identical shapes.
type fuseActMulPass struct{}

func (*fuseActMulPass) Name() string { return "FuseActMul" }

func (*fuseActMulPass) Apply(fn *Function, state *compileOptState) bool {
	useCount := state.countUses(fn)
	modified := false

	canFuseAct := func(cand, other *irNode) (compute.ActivationType, bool) {
		if !state.live[cand.id] || cand.opType != compute.OpTypeFusedActivation {
			return compute.ActivationNone, false
		}
		if useCount[cand.id] != 1 || state.isOutput[cand.id] {
			return compute.ActivationNone, false
		}
		p := cand.data.(fusedActivationParams)
		if p.cfg.Type == compute.ActivationSwiGLU {
			return compute.ActivationNone, false
		}
		gate := cand.inputs[0]
		if !shapesMatchForBinaryFusion(gate.shape, other.shape) {
			return compute.ActivationNone, false
		}
		return p.cfg.Type, true
	}

	for step, node := range fn.nodes {
		if !state.live[step] || node.opType != compute.OpTypeMul || len(node.inputs) != 2 {
			continue
		}
		if !isFusedFloatDType(node.shape.DType) {
			continue
		}
		a, b := node.inputs[0], node.inputs[1]
		if actType, ok := canFuseAct(a, b); ok {
			if state.fusedActMul == nil {
				state.fusedActMul = make(map[int]compute.ActivationType)
			}
			state.fusedActMul[node.id] = actType
			state.live[a.id] = false
			node.inputs = []*irNode{a.inputs[0], b}
			modified = true
			continue
		}
		if actType, ok := canFuseAct(b, a); ok {
			if state.fusedActMul == nil {
				state.fusedActMul = make(map[int]compute.ActivationType)
			}
			state.fusedActMul[node.id] = actType
			state.live[b.id] = false
			node.inputs = []*irNode{b.inputs[0], a}
			modified = true
		}
	}
	return modified
}

// fuseLayerNormResidualPass performs compile-time residual-add fusion with FusedLayerNorm / RMSNorm:
//  1. Pre-norm residual fusion: FusedLayerNorm(Add(a, b), gamma?, beta?) -> FusedLayerNorm(a, gamma?, beta?, b)
//     with residualMode = layerNormResidualPre (common in BERT/BGE and post-add transformers).
//  2. Post-norm residual fusion: Add(residual, FusedLayerNorm(x, gamma?, beta?)) -> FusedLayerNorm(x, gamma?, beta?, residual)
//     with residualMode = layerNormResidualPost (common in Gemma-2/3/4 post-attention/post-FFN/PLE blocks).
type fuseLayerNormResidualPass struct{}

func (*fuseLayerNormResidualPass) Name() string { return "FuseLayerNormResidual" }

func (*fuseLayerNormResidualPass) Apply(fn *Function, state *compileOptState) bool {
	useCount := state.countUses(fn)
	modified := false

	// 1. Pre-norm: single-consumer equal-shaped Add(a, b) feeding FusedLayerNorm.
	for step, node := range fn.nodes {
		if !state.live[step] || node.opType != compute.OpTypeFusedLayerNorm || len(node.inputs) < 1 {
			continue
		}
		p := node.data.(fusedLayerNormParams)
		if p.residualMode != layerNormResidualNone {
			continue
		}
		addNode := node.inputs[0]
		if !state.live[addNode.id] || addNode.opType != compute.OpTypeAdd || len(addNode.inputs) != 2 {
			continue
		}
		if useCount[addNode.id] != 1 || state.isOutput[addNode.id] {
			continue
		}
		in0, in1 := addNode.inputs[0], addNode.inputs[1]
		if in0 == in1 || !shapesMatchForBinaryFusion(in0.shape, in1.shape) || in0.shape.DType != node.shape.DType {
			continue
		}
		newInputs := make([]*irNode, len(node.inputs)+1)
		newInputs[0] = in0
		copy(newInputs[1:len(node.inputs)], node.inputs[1:])
		newInputs[len(node.inputs)] = in1
		node.inputs = newInputs
		p.residualMode = layerNormResidualPre
		node.data = p
		state.live[addNode.id] = false
		modified = true
	}

	if modified {
		// Refresh use counts before post-norm pass so nodes pruned above aren't reconsidered.
		useCount = state.countUses(fn)
	}

	// 2. Post-norm: single-consumer FusedLayerNorm feeding equal-shaped Add(ln, res) or Add(res, ln).
	canFusePostLN := func(cand, res *irNode) bool {
		if !state.live[cand.id] || cand.opType != compute.OpTypeFusedLayerNorm {
			return false
		}
		if useCount[cand.id] != 1 || state.isOutput[cand.id] {
			return false
		}
		p := cand.data.(fusedLayerNormParams)
		if p.residualMode != layerNormResidualNone {
			return false
		}
		if !shapesMatchForBinaryFusion(cand.shape, res.shape) {
			return false
		}
		return true
	}

	for step, node := range fn.nodes {
		if !state.live[step] || node.opType != compute.OpTypeAdd || len(node.inputs) != 2 {
			continue
		}
		if !isFusedFloatDType(node.shape.DType) {
			continue
		}
		a, b := node.inputs[0], node.inputs[1]
		var lnNode, resNode *irNode
		if canFusePostLN(a, b) {
			lnNode, resNode = a, b
		} else if canFusePostLN(b, a) {
			lnNode, resNode = b, a
		} else {
			continue
		}
		p := lnNode.data.(fusedLayerNormParams)
		p.residualMode = layerNormResidualPost
		newInputs := make([]*irNode, len(lnNode.inputs)+1)
		copy(newInputs, lnNode.inputs)
		newInputs[len(lnNode.inputs)] = resNode
		node.opType = compute.OpTypeFusedLayerNorm
		node.inputs = newInputs
		node.data = p
		state.live[lnNode.id] = false
		modified = true
	}

	return modified
}

// isPureConstExprOp reports whether opType is a deterministic, side-effect-free,
// single-output operation eligible for compile-time constant-expression hoisting.
func isPureConstExprOp(op compute.OpType) bool {
	if isUnaryElementwiseOp(op) || isBinaryElementwiseOp(op) {
		return true
	}
	switch op {
	case compute.OpTypeConstant,
		compute.OpTypeIota,
		compute.OpTypeConvertDType,
		compute.OpTypeBitcast,
		compute.OpTypeReshape,
		compute.OpTypeIdentity,
		compute.OpTypeTranspose,
		compute.OpTypeBroadcastInDim,
		compute.OpTypeSlice,
		compute.OpTypeConcatenate,
		compute.OpTypePad,
		compute.OpTypeReverse,
		compute.OpTypeWhere,
		compute.OpTypeClamp,
		compute.OpTypeGather,
		compute.OpTypeReduceSum,
		compute.OpTypeReduceProduct,
		compute.OpTypeReduceMax,
		compute.OpTypeReduceMin,
		compute.OpTypeReduceBitwiseAnd,
		compute.OpTypeReduceBitwiseOr,
		compute.OpTypeReduceBitwiseXor,
		compute.OpTypeReduceLogicalAnd,
		compute.OpTypeReduceLogicalOr,
		compute.OpTypeReduceLogicalXor,
		compute.OpTypeArgMinMax,
		compute.OpTypeCumSum,
		compute.OpTypeCumMax,
		compute.OpTypeFusedActivation,
		compute.OpTypeFusedSoftmax,
		compute.OpTypeFusedLayerNorm,
		compute.OpTypeFusedRoPE:
		return true
	}
	return false
}

// hoistConstExprsLocked evaluates pure parameter-independent subgraphs (such as static
// RoPE cos/sin tables and causal/sliding-window masks built from Iota + Constant) once
// at Compile() time and caches their boundary outputs in cf.constBufs.
// Any failure during hoisting is non-fatal and leaves cf unchanged so runtime execution
// preserves exact error behavior.
func (e *Executable) hoistConstExprsLocked(cf *compiledFunc, deviceNum compute.DeviceNum) {
	nNodes := len(cf.nodes)
	if nNodes == 0 {
		return
	}

	isConstExpr := make([]bool, nNodes)
	for step, node := range cf.nodes {
		if !cf.live[step] || node.parentNode != nil || node.isCaptured || node.isMultiOutput {
			continue
		}
		if node.opType == compute.OpTypeConstant {
			isConstExpr[step] = true
			continue
		}
		if cf.nodeHasDynamic[step] || node.shape.IsDynamic() || !isPureConstExprOp(node.opType) {
			continue
		}
		if _, isGD := cf.fusedGatedDense[step]; isGD {
			continue
		}
		if _, isMD := cf.fusedMultiDense[step]; isMD {
			continue
		}
		if _, isSkipped := cf.multiDenseSkipped[step]; isSkipped {
			continue
		}
		if node.shape.ByteSize() > maxHoistSingleTensorBytes {
			continue
		}
		allConst := true
		for _, in := range node.inputs {
			if !isConstExpr[in.id] {
				allConst = false
				break
			}
		}
		if allConst {
			isConstExpr[step] = true
		}
	}

	// Identify boundary const-expr nodes consumed by runtime (non-const-expr) ops, closures, or outputs.
	isBoundary := make([]bool, nNodes)
	for step, node := range cf.nodes {
		if !cf.live[step] {
			continue
		}
		if isConstExpr[step] {
			if cf.isOutput[step] && node.opType != compute.OpTypeConstant {
				isBoundary[step] = true
			}
			continue
		}
		for _, in := range node.inputs {
			if isConstExpr[in.id] && in.opType != compute.OpTypeConstant {
				isBoundary[in.id] = true
			}
		}
		for _, capList := range node.closureCaptures {
			for _, capNode := range capList {
				if isConstExpr[capNode.id] && capNode.opType != compute.OpTypeConstant {
					isBoundary[capNode.id] = true
				}
			}
		}
	}

	var boundaryIDs []int
	var totalBytes int64
	for id, b := range isBoundary {
		if !b {
			continue
		}
		sz := cf.nodes[id].shape.ByteSize()
		if totalBytes+sz > maxHoistTotalBytes {
			continue
		}
		totalBytes += sz
		boundaryIDs = append(boundaryIDs, id)
	}
	if len(boundaryIDs) == 0 {
		return
	}

	// Build a minimal compiledFunc containing only the const-expr subgraph feeding boundaryIDs.
	hoistLive := make([]bool, nNodes)
	queue := make([]int, 0, len(boundaryIDs))
	for _, id := range boundaryIDs {
		if !hoistLive[id] {
			hoistLive[id] = true
			queue = append(queue, id)
		}
	}
	for len(queue) > 0 {
		id := queue[len(queue)-1]
		queue = queue[:len(queue)-1]
		for _, in := range cf.nodes[id].inputs {
			if !hoistLive[in.id] {
				hoistLive[in.id] = true
				queue = append(queue, in.id)
			}
		}
	}

	hoistLastUse := make([]int, nNodes)
	for i := range hoistLastUse {
		hoistLastUse[i] = -1
	}
	for step, node := range cf.nodes {
		if !hoistLive[step] {
			continue
		}
		for _, in := range node.inputs {
			if step > hoistLastUse[in.id] {
				hoistLastUse[in.id] = step
			}
		}
	}
	hoistIsOutput := make([]bool, nNodes)
	for _, id := range boundaryIDs {
		hoistIsOutput[id] = true
		hoistLastUse[id] = nNodes
	}

	hoistCF := &compiledFunc{
		fn:             cf.fn,
		name:           cf.name + "_hoist",
		nodes:          cf.nodes,
		constBufs:      cf.constBufs,
		outputIDs:      boundaryIDs,
		lastUse:        hoistLastUse,
		isOutput:       hoistIsOutput,
		nodeHasDynamic: cf.nodeHasDynamic,
		live:           hoistLive,
		hostOnly:       make([]bool, nNodes),
		fusedActMul:    cf.fusedActMul,
		constHoisted:   make([]bool, nNodes),
	}

	var hoistedBufs []*Buffer
	lane := e.backend.acquireExecLane()
	defer e.backend.releaseExecLane(lane)
	err := e.backend.devCtx.WithContext(func() error {
		stream := lane.stream
		var execErr error
		hoistedBufs, execErr = e.execFuncInContext(hoistCF, nil, nil, nil, deviceNum, stream)
		if execErr != nil {
			return execErr
		}
		if syncErr := e.backend.api.StreamSynchronize(stream); syncErr != nil {
			for _, hb := range hoistedBufs {
				_ = hb.finalizeOnStreamInContextLocked(stream)
			}
			return syncErr
		}
		return nil
	})
	if err != nil {
		// Non-fatal: leave cf unchanged so Execute() runs normally.
		return
	}

	// Commit hoisted boundary buffers into cf.constBufs and mark them hoisted.
	for i, id := range boundaryIDs {
		hb := hoistedBufs[i]
		hb.promoteToTrackedLocked()
		cf.constBufs[id] = hb
		cf.constHoisted[id] = true
	}

	// Re-run DCE stopping at hoisted nodes (their inputs are no longer needed at runtime).
	newLive := make([]bool, nNodes)
	dq := make([]int, 0, len(cf.outputIDs)+len(cf.inputNames))
	mark := func(id int) {
		if id >= 0 && id < nNodes && !newLive[id] {
			newLive[id] = true
			dq = append(dq, id)
		}
	}
	for _, outID := range cf.outputIDs {
		mark(outID)
	}
	for _, p := range cf.fn.params {
		mark(p.id)
	}
	for len(dq) > 0 {
		id := dq[len(dq)-1]
		dq = dq[:len(dq)-1]
		if cf.constHoisted[id] {
			continue
		}
		node := cf.nodes[id]
		if node.parentNode != nil {
			mark(node.parentNode.id)
		}
		if leadID, ok := cf.multiDenseSkipped[id]; ok {
			mark(leadID)
		}
		for _, in := range node.inputs {
			mark(in.id)
		}
		for _, capList := range node.closureCaptures {
			for _, capNode := range capList {
				mark(capNode.id)
			}
		}
	}
	cf.live = newLive

	// Release any original OpTypeConstant buffers that are now dead after hoisting.
	for id, cb := range cf.constBufs {
		if !cf.live[id] {
			_ = cb.finalizeLocked()
			delete(cf.constBufs, id)
		}
	}

	// Recompute lastUse for the pruned live graph.
	for i := range cf.lastUse {
		cf.lastUse[i] = -1
	}
	for step, node := range cf.nodes {
		if !cf.live[step] || cf.constHoisted[step] {
			continue
		}
		for _, in := range node.inputs {
			if step > cf.lastUse[in.id] {
				cf.lastUse[in.id] = step
			}
		}
		for _, capList := range node.closureCaptures {
			for _, capNode := range capList {
				if step > cf.lastUse[capNode.id] {
					cf.lastUse[capNode.id] = step
				}
			}
		}
	}
	for _, outID := range cf.outputIDs {
		cf.lastUse[outID] = nNodes
	}
}
