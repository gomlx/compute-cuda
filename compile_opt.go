// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
)

const (
	maxHoistSingleTensorBytes = 1 << 20  // 1 MiB max per hoisted constant-expression tensor (avoids caching giant broadcasts)
	maxHoistTotalBytes        = 32 << 20 // 32 MiB max total hoisted VRAM per compiled executable
)

// fuseActMulPass performs compile-time peephole fusion of gated activations:
//
//	Mul(FusedActivation(gate, act), up)  or  Mul(up, FusedActivation(gate, act))
//
// (e.g., GeGLU / SiGLU in Gemma / Llama / Qwen) when the FusedActivation node has a single
// live consumer, is not a function output, is a single-input float activation (!= SwiGLU),
// and gate and up have identical shapes. The Mul node's inputs are rewritten to [gate, up],
// the FusedActivation node is marked dead (live=false), and fusedActMul[mul.id] records act.
func fuseActMulPass(fn *Function, live, isOutput []bool) map[int]compute.ActivationType {
	useCount := make([]int, len(fn.nodes))
	for step, node := range fn.nodes {
		if !live[step] {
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
	for id, out := range isOutput {
		if out {
			useCount[id]++
		}
	}

	var fused map[int]compute.ActivationType
	canFuseAct := func(cand, other *irNode) (compute.ActivationType, bool) {
		if !live[cand.id] || cand.opType != compute.OpTypeFusedActivation {
			return compute.ActivationNone, false
		}
		if useCount[cand.id] != 1 || isOutput[cand.id] {
			return compute.ActivationNone, false
		}
		p := cand.data.(fusedActivationParams)
		if p.cfg.Type == compute.ActivationSwiGLU {
			return compute.ActivationNone, false
		}
		gate := cand.inputs[0]
		if !gate.shape.Equal(other.shape) {
			return compute.ActivationNone, false
		}
		// Require concrete matching dimensions (or identically named dynamic dims without anonymous axes).
		if gate.shape.IsDynamic() {
			for _, ax := range gate.shape.AxisNames {
				if ax == "" {
					return compute.ActivationNone, false
				}
			}
		}
		return p.cfg.Type, true
	}

	for step, node := range fn.nodes {
		if !live[step] || node.opType != compute.OpTypeMul || len(node.inputs) != 2 {
			continue
		}
		dt := node.shape.DType
		if dt != dtypes.Float32 && dt != dtypes.Float64 && dt != dtypes.Float16 && dt != dtypes.BFloat16 {
			continue
		}
		a, b := node.inputs[0], node.inputs[1]
		if actType, ok := canFuseAct(a, b); ok {
			if fused == nil {
				fused = make(map[int]compute.ActivationType)
			}
			fused[node.id] = actType
			live[a.id] = false
			node.inputs = []*irNode{a.inputs[0], b}
			continue
		}
		if actType, ok := canFuseAct(b, a); ok {
			if fused == nil {
				fused = make(map[int]compute.ActivationType)
			}
			fused[node.id] = actType
			live[b.id] = false
			node.inputs = []*irNode{b.inputs[0], a}
		}
	}
	return fused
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
		compute.OpTypeFusedLayerNorm:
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
	err := e.backend.devCtx.WithContext(func() error {
		stream := e.backend.devCtx.ComputeStream()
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
