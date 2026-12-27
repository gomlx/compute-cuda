// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/passes"
	"github.com/gomlx/compute/dtypes"
)

// Type aliases for pass-shared IR parameter structs and fusion metadata specs.
type (
	broadcastInDimParams     = passes.BroadcastInDimParams
	sliceParams              = passes.SliceParams
	reduceParams             = passes.ReduceParams
	convGeneralParams        = passes.ConvGeneralParams
	fusedActivationParams    = passes.FusedActivationParams
	fusedActivationVJPParams = passes.FusedActivationVJPParams
	fusedDenseParams         = passes.FusedDenseParams
	fusedLayerNormParams     = passes.FusedLayerNormParams
	fusedSDPAParams            = passes.FusedSDPAParams
	fusedLinearAttentionParams = passes.FusedLinearAttentionParams

	fusedGatedDenseSpec     = passes.FusedGatedDenseSpec
	fusedMultiDenseSpec     = passes.FusedMultiDenseSpec
	fusedElemVMSpec         = passes.FusedElemVMSpec
	fusedMultiElemVMItem    = passes.FusedMultiElemVMItem
	fusedMultiElemVMSpec    = passes.FusedMultiElemVMSpec
	fusedElemVMReduceSpec   = passes.FusedElemVMReduceSpec
	fusedMultiSliceSpec     = passes.FusedMultiSliceSpec
	fusedDUSChainSpec       = passes.FusedDUSChainSpec
	fusedQKVPrepSpec        = passes.FusedQKVPrepSpec
	fusedConv1DStepSpec     = passes.FusedConv1DStepSpec
	fusedLinearAttnHistSpec = passes.FusedLinearAttnHistSpec
)

const (
	layerNormResidualNone             = passes.LayerNormResidualNone
	layerNormResidualPre              = passes.LayerNormResidualPre
	layerNormResidualPost             = passes.LayerNormResidualPost
	layerNormResidualPreWriteSum      = passes.LayerNormResidualPreWriteSum
	layerNormResidualPostSiLUGate     = passes.LayerNormResidualPostSiLUGate
	layerNormResidualPostNorm         = passes.LayerNormResidualPostNorm
	layerNormResidualPostNormWriteSum = passes.LayerNormResidualPostNormWriteSum
	layerNormResidualPreSiLUGateGroup = passes.LayerNormResidualPreSiLUGateGroup
	maxMergedDenseSiblings            = passes.MaxMergedDenseSiblings
	maxHalfMultiDenseSiblings         = passes.MaxHalfMultiDenseSiblings
)

func isLayerNormWriteSum(mode uint32) bool { return passes.IsLayerNormWriteSum(mode) }
func isLayerNormPostNorm(mode uint32) bool {
	return mode == layerNormResidualPostNorm || mode == layerNormResidualPostNormWriteSum
}

func isFusedFloatDType(dt dtypes.DType) bool { return passes.IsFusedFloatDType(dt) }

// runGraphPasses converts fn into a driver-free passes.Graph, runs all registered
// compile-time IR passes in priority order, and writes mutated opTypes, inputs, and
// node data back to fn.
func runGraphPasses(fn *Function, state *passes.State) {
	n := len(fn.nodes)
	pNodes := make([]*passes.Node, n)
	for i, node := range fn.nodes {
		var hostConst []byte
		if node.opType == compute.OpTypeConstant {
			if node.constBuf == nil && node.sharedConst == nil {
				hostConst = node.constBytes
			} else if node.sharedConst != nil {
				hostConst = node.sharedConst.hostScalarBytes()
			}
		}
		hoistAsWt := node.hoistAsWeight
		if !hoistAsWt && node.opType == compute.OpTypeTranspose {
			if tp, ok := node.data.(transposeParams); ok && tp.cacheWeight {
				hoistAsWt = true
			}
		}
		pNodes[i] = &passes.Node{
			ID:            node.id,
			OpType:        node.opType,
			Shape:         node.shape,
			OutputIdx:     node.outputIdx,
			IsCaptured:    node.isCaptured,
			IsMultiOutput: node.isMultiOutput,
			HoistAsWeight: hoistAsWt,
			ConstBytes:    hostConst,
			Data:          node.data,
		}
	}
	for i, node := range fn.nodes {
		pn := pNodes[i]
		if node.parentNode != nil {
			pn.ParentNode = pNodes[node.parentNode.id]
		}
		if len(node.inputs) > 0 {
			pn.Inputs = make([]*passes.Node, len(node.inputs))
			for j, in := range node.inputs {
				pn.Inputs[j] = pNodes[in.id]
			}
		}
		if len(node.closureCaptures) > 0 {
			pn.ClosureCaptures = make([][]*passes.Node, len(node.closureCaptures))
			for j, capList := range node.closureCaptures {
				if len(capList) == 0 {
					continue
				}
				dst := make([]*passes.Node, len(capList))
				for k, cn := range capList {
					dst[k] = pNodes[cn.id]
				}
				pn.ClosureCaptures[j] = dst
			}
		}
	}
	pParams := make([]*passes.Node, len(fn.params))
	for i, p := range fn.params {
		pParams[i] = pNodes[p.id]
	}
	pOutputs := make([]*passes.Node, len(fn.outputs))
	for i, out := range fn.outputs {
		pOutputs[i] = pNodes[out.id]
	}

	g := &passes.Graph{
		Nodes:   pNodes,
		Params:  pParams,
		Outputs: pOutputs,
	}
	passes.Run(g, state)

	// Sync pass mutations back to fn.nodes.
	for i, pn := range g.Nodes {
		node := fn.nodes[i]
		node.opType = pn.OpType
		node.shape = pn.Shape
		node.data = pn.Data
		if len(pn.Inputs) == 0 {
			node.inputs = nil
		} else {
			if cap(node.inputs) < len(pn.Inputs) {
				node.inputs = make([]*irNode, len(pn.Inputs))
			} else {
				node.inputs = node.inputs[:len(pn.Inputs)]
			}
			for j, in := range pn.Inputs {
				node.inputs[j] = fn.nodes[in.ID]
			}
		}
	}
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
		if cf.nodeHasDynamic[step] || node.shape.IsDynamic() || !passes.IsPureConstExprOp(node.opType) {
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
		if _, isVM := cf.fusedElemVM[step]; isVM {
			continue
		}
		if _, isMVM := cf.fusedMultiElemVM[step]; isMVM {
			continue
		}
		if _, isVMR := cf.fusedElemVMReduce[step]; isVMR {
			continue
		}
		if _, isSkipped := cf.elemVMSkipped[step]; isSkipped {
			continue
		}
		if _, isMS := cf.fusedMultiSlice[step]; isMS {
			continue
		}
		if _, isSkipped := cf.multiSliceSkipped[step]; isSkipped {
			continue
		}
		if _, isDUS := cf.fusedDUSChain[step]; isDUS {
			continue
		}
		if _, isQP := cf.fusedQKVPrep[step]; isQP {
			continue
		}
		if _, isSkipped := cf.qkvPrepSkipped[step]; isSkipped {
			continue
		}
		if _, isC1D := cf.fusedConv1DStep[step]; isC1D {
			continue
		}
		if _, isSkipped := cf.conv1DStepSkipped[step]; isSkipped {
			continue
		}
		if _, isLAH := cf.fusedLinearAttnHist[step]; isLAH {
			continue
		}
		if _, isSkipped := cf.linearAttnHistSkipped[step]; isSkipped {
			continue
		}
		if _, isSkipped := cf.layerNormSumSkipped[step]; isSkipped {
			continue
		}
		if node.opType == compute.OpTypeFusedLayerNorm && isLayerNormWriteSum(node.data.(fusedLayerNormParams).ResidualMode) {
			continue
		}
		maxSingle := int64(passes.MaxHoistSingleTensorBytes)
		if node.hoistAsWeight {
			maxSingle = passes.MaxHoistWeightSingleTensorBytes
		} else if node.opType == compute.OpTypeTranspose {
			if tp, ok := node.data.(transposeParams); ok && tp.cacheWeight {
				// Pre-transposed conv filter weights (e.g. OIHW -> OHWI/HWIO) are compact,
				// immutable model weights rather than expanded broadcasts; allow up to 16 MiB.
				maxSingle = passes.MaxHoistWeightSingleTensorBytes
			}
		} else if passes.IsCompactWeightPreprocOp(node.opType, node.shape.DType) {
			maxSingle = passes.MaxHoistWeightSingleTensorBytes
		}
		if node.shape.ByteSize() > maxSingle {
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
	var weightBytes int64
	const maxHoistWeightTotalBytes int64 = 128 << 20
	for id, b := range isBoundary {
		if !b {
			continue
		}
		node := cf.nodes[id]
		sz := node.shape.ByteSize()
		isWt := node.hoistAsWeight ||
			(node.opType == compute.OpTypeTranspose && node.data.(transposeParams).cacheWeight) ||
			passes.IsCompactWeightPreprocOp(node.opType, node.shape.DType)
		if isWt {
			if weightBytes+sz > maxHoistWeightTotalBytes {
				continue
			}
			weightBytes += sz
		} else {
			if totalBytes+sz > passes.MaxHoistTotalBytes {
				continue
			}
			totalBytes += sz
		}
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
		if leadID, ok := cf.elemVMSkipped[id]; ok {
			mark(leadID)
		}
		if leadID, ok := cf.multiSliceSkipped[id]; ok {
			mark(leadID)
		}
		if leadID, ok := cf.qkvPrepSkipped[id]; ok {
			mark(leadID)
		}
		if leadID, ok := cf.conv1DStepSkipped[id]; ok {
			mark(leadID)
		}
		if leadID, ok := cf.linearAttnHistSkipped[id]; ok {
			mark(leadID)
		}
		if leadID, ok := cf.layerNormSumSkipped[id]; ok {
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
