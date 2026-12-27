// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
)

func init() {
	Register(80, &FuseLayerNormResidual{})
}

// FuseLayerNormResidual performs compile-time residual-add & SiLU-gate fusion with FusedLayerNorm / RMSNorm:
//  1. Pre-norm residual fusion:
//     - Single-consumer Add(a, b) -> FusedLayerNorm(a, gamma?, beta?, b) with ResidualMode = LayerNormResidualPre.
//     - Multi-consumer / output Add(a, b) immediately consumed by trailing-axis FusedLayerNorm (standard
//     Pre-Norm transformer pattern: sum = x + sublayer; norm = RMSNorm(sum); ...; next = sum + ffn) ->
//     FusedLayerNorm(a, gamma?, beta?, b) writing both norm and sum (ResidualMode = LayerNormResidualPreWriteSum),
//     eliminating the standalone Add kernel launch and global read.
//  2. Post-norm residual fusion: Add(residual, FusedLayerNorm(x, gamma?, beta?)) -> FusedLayerNorm(x, gamma?, beta?, residual)
//     with ResidualMode = LayerNormResidualPost (common in Gemma-2/3/4 post-attention/post-FFN/PLE blocks).
//  3. Post-norm SiLU-gate fusion (RMSNormGated): FusedActMul(Silu, gate=z, up=FusedLayerNorm(x, gamma?, beta?)) ->
//     FusedLayerNorm(x, gamma?, beta?, z) with ResidualMode = LayerNormResidualPostSiLUGate (Qwen3.5 DeltaNet).
type FuseLayerNormResidual struct{}

func (*FuseLayerNormResidual) Name() string { return "FuseLayerNormResidual" }

func (*FuseLayerNormResidual) Apply(g *Graph, state *State) bool {
	isConstExpr := ComputeConstExprMask(g, state)
	useCount := state.CountUses(g)
	modified := false

	// 0. Fold decomposed trailing affine Mul(scale) [+ Add(bias)] into single-axis
	//    FusedLayerNorm that was lowered without gamma/beta (e.g. ONNX ConvNeXt NCHW LayerNorm).
	//    Moves the FusedLayerNorm op onto the downstream Mul/Add node so topological order is
	//    always preserved even when scale/bias constants were emitted after the LayerNorm node.
	consumers := make([][]*Node, len(g.Nodes))
	for step, node := range g.Nodes {
		if !state.Live[step] {
			continue
		}
		for _, in := range node.Inputs {
			consumers[in.ID] = append(consumers[in.ID], node)
		}
	}
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeFusedLayerNorm {
			continue
		}
		p := node.Data.(FusedLayerNormParams)
		if p.HasBeta || p.HasGammaScale || p.HasOutputScale || p.GammaOffset != 0 ||
			p.ResidualMode != LayerNormResidualNone || len(p.Axes) != 1 {
			continue
		}
		if p.HasGamma {
			if len(node.Inputs) != 2 || !isConstExpr[node.Inputs[1].ID] {
				continue
			}
		} else if len(node.Inputs) != 1 {
			continue
		}
		if useCount[step] != 1 || state.IsOutput[step] || len(consumers[step]) != 1 {
			continue
		}
		mulNode := consumers[step][0]
		if !state.Live[mulNode.ID] || mulNode.OpType != compute.OpTypeMul || len(mulNode.Inputs) != 2 ||
			!mulNode.Shape.Equal(node.Shape) {
			continue
		}
		var scaleCand *Node
		if mulNode.Inputs[0].ID == step {
			scaleCand = mulNode.Inputs[1]
		} else if mulNode.Inputs[1].ID == step {
			scaleCand = mulNode.Inputs[0]
		} else {
			continue
		}
		gammaNode, okG := extractChannelBias(scaleCand, node.Shape, p.Axes[0])
		if !okG {
			continue
		}
		if p.HasGamma && !isConstExpr[gammaNode.ID] {
			continue
		}
		// Check for optional trailing Add(mulNode, bias).
		var addNode, betaNode *Node
		if useCount[mulNode.ID] == 1 && !state.IsOutput[mulNode.ID] && len(consumers[mulNode.ID]) == 1 {
			candAdd := consumers[mulNode.ID][0]
			if state.Live[candAdd.ID] && candAdd.OpType == compute.OpTypeAdd && len(candAdd.Inputs) == 2 &&
				candAdd.Shape.Equal(node.Shape) {
				var biasCand *Node
				if candAdd.Inputs[0].ID == mulNode.ID {
					biasCand = candAdd.Inputs[1]
				} else if candAdd.Inputs[1].ID == mulNode.ID {
					biasCand = candAdd.Inputs[0]
				}
				if biasCand != nil {
					if bn, okB := extractChannelBias(biasCand, node.Shape, p.Axes[0]); okB {
						addNode = candAdd
						betaNode = bn
					}
				}
			}
		}
		var newInputs []*Node
		if p.HasGamma {
			// Fold constant AdaLN scale (gamma * gammaScale) and optional shift (beta).
			p.HasGammaScale = true
			newInputs = []*Node{node.Inputs[0], node.Inputs[1], gammaNode}
		} else {
			p.HasGamma = true
			newInputs = []*Node{node.Inputs[0], gammaNode}
		}
		targetNode := mulNode
		if addNode != nil {
			p.HasBeta = true
			newInputs = append(newInputs, betaNode)
			targetNode = addNode
		}
		targetNode.OpType = compute.OpTypeFusedLayerNorm
		targetNode.Inputs = newInputs
		targetNode.Data = p
		state.Live[step] = false
		if addNode != nil {
			state.Live[mulNode.ID] = false
		}
		modified = true
	}
	if modified {
		useCount = state.CountUses(g)
	}

	// Helper: verifies no live node in (addID, lnID) reads addID (or captures it in a closure),
	// so producing addID's buffer inside lnID preserves all SSA dependencies.
	hasInterveningUse := func(addID, lnID int) bool {
		for s := addID + 1; s < lnID; s++ {
			if !state.Live[s] {
				continue
			}
			n := g.Nodes[s]
			for _, in := range n.Inputs {
				if in.ID == addID {
					return true
				}
			}
			for _, capList := range n.ClosureCaptures {
				for _, cn := range capList {
					if cn.ID == addID {
						return true
					}
				}
			}
		}
		return false
	}

	// 1. Pre-norm: equal-shaped Add(a, b) feeding FusedLayerNorm.
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeFusedLayerNorm || len(node.Inputs) < 1 {
			continue
		}
		p := node.Data.(FusedLayerNormParams)
		if p.ResidualMode != LayerNormResidualNone {
			continue
		}
		addNode := node.Inputs[0]
		if !state.Live[addNode.ID] || addNode.OpType != compute.OpTypeAdd || len(addNode.Inputs) != 2 {
			continue
		}
		if _, alreadySkipped := state.LayerNormSumSkipped[addNode.ID]; alreadySkipped {
			continue
		}
		in0, in1 := addNode.Inputs[0], addNode.Inputs[1]
		if in0 == in1 || !ShapesMatchForBinaryFusion(in0.Shape, in1.Shape) || in0.Shape.DType != node.Shape.DType {
			continue
		}
		if useCount[addNode.ID] == 1 && !state.IsOutput[addNode.ID] {
			newInputs := make([]*Node, len(node.Inputs)+1)
			newInputs[0] = in0
			copy(newInputs[1:len(node.Inputs)], node.Inputs[1:])
			newInputs[len(node.Inputs)] = in1
			node.Inputs = newInputs
			p.ResidualMode = LayerNormResidualPre
			node.Data = p
			state.Live[addNode.ID] = false
			modified = true
			continue
		}
		// Multi-consumer / output Pre-Norm residual Add: fuse into trailing-axis FusedLayerNorm
		// with dual output (normalized output + residual sum written back to addNode's slot).
		if len(p.Axes) == 1 && p.Axes[0] == node.Shape.Rank()-1 && !hasInterveningUse(addNode.ID, step) {
			newInputs := make([]*Node, len(node.Inputs)+1)
			newInputs[0] = in0
			copy(newInputs[1:len(node.Inputs)], node.Inputs[1:])
			newInputs[len(node.Inputs)] = in1
			node.Inputs = newInputs
			p.ResidualMode = LayerNormResidualPreWriteSum
			p.ResidualSumOutID = addNode.ID
			node.Data = p
			if state.LayerNormSumSkipped == nil {
				state.LayerNormSumSkipped = make(map[int]int)
			}
			state.LayerNormSumSkipped[addNode.ID] = step
			addNode.Inputs = nil
			modified = true
		}
	}

	if modified {
		// Refresh use counts before post-norm passes so nodes pruned above aren't reconsidered.
		useCount = state.CountUses(g)
	}

	// 2. Post-norm: single-consumer FusedLayerNorm feeding equal-shaped Add(ln, res) or Add(res, ln).
	canFusePostLN := func(cand, res *Node) bool {
		if !state.Live[cand.ID] || cand.OpType != compute.OpTypeFusedLayerNorm {
			return false
		}
		if useCount[cand.ID] != 1 || state.IsOutput[cand.ID] {
			return false
		}
		p := cand.Data.(FusedLayerNormParams)
		if p.ResidualMode != LayerNormResidualNone {
			return false
		}
		if !ShapesMatchForBinaryFusion(cand.Shape, res.Shape) {
			return false
		}
		// Do not force a single-use BroadcastInDim/DynamicBroadcastInDim to materialize
		// a full tensor in DRAM just to feed LayerNormResidualPost; leaving it for
		// FuseElementwiseSubgraphs avoids materializing the broadcast.
		if (res.OpType == compute.OpTypeBroadcastInDim || res.OpType == compute.OpTypeDynamicBroadcastInDim) &&
			useCount[res.ID] == 1 && !state.IsOutput[res.ID] {
			return false
		}
		return true
	}

	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeAdd || len(node.Inputs) != 2 {
			continue
		}
		if !IsFusedFloatDType(node.Shape.DType) {
			continue
		}
		a, b := node.Inputs[0], node.Inputs[1]
		var lnNode, resNode *Node
		if canFusePostLN(a, b) {
			lnNode, resNode = a, b
		} else if canFusePostLN(b, a) {
			lnNode, resNode = b, a
		} else {
			continue
		}
		p := lnNode.Data.(FusedLayerNormParams)
		p.ResidualMode = LayerNormResidualPost
		newInputs := make([]*Node, len(lnNode.Inputs)+1)
		copy(newInputs, lnNode.Inputs)
		newInputs[len(lnNode.Inputs)] = resNode
		node.OpType = compute.OpTypeFusedLayerNorm
		node.Inputs = newInputs
		node.Data = p
		state.Live[lnNode.ID] = false
		modified = true
	}

	if modified {
		useCount = state.CountUses(g)
	}

	// 3. Post-norm SiLU gate (RMSNormGated): FusedActMul(Silu, gate=z, up=FusedLayerNorm(x, gamma?)).
	// In FuseActMul, Inputs[0] is the activated gate (z) and Inputs[1] is the unactivated up (lnNode).
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeMul || len(node.Inputs) != 2 {
			continue
		}
		if state.FusedActMul == nil || state.FusedActMul[step] != compute.ActivationSilu {
			continue
		}
		zNode, lnNode := node.Inputs[0], node.Inputs[1]
		if !canFusePostLN(lnNode, zNode) {
			continue
		}
		p := lnNode.Data.(FusedLayerNormParams)
		p.ResidualMode = LayerNormResidualPostSiLUGate
		newInputs := make([]*Node, len(lnNode.Inputs)+1)
		copy(newInputs, lnNode.Inputs)
		newInputs[len(lnNode.Inputs)] = zNode
		node.OpType = compute.OpTypeFusedLayerNorm
		node.Inputs = newInputs
		node.Data = p
		state.Live[lnNode.ID] = false
		delete(state.FusedActMul, step)
		modified = true
	}

	if modified {
		useCount = state.CountUses(g)
	}

	// 3b. Pre-gate grouped RMSNorm (Dory2.0 GDP RMSNormGatedGroup, norm_before_gate=false):
	//     x_f32 * SiLU(z_f32) -> [Dynamic]Reshape(..., numGroups, groupSize) -> RMSNorm(nil, -1, eps)
	//     -> [Dynamic]Reshape(..., D) -> Mul(w_f32) [-> ConvertDType(origDT)]
	//     Fuses all 7-8 ops into a single zero-barrier warp-per-group FusedLayerNorm kernel!
	{
		groupConsumers := make([][]*Node, len(g.Nodes))
		for step, node := range g.Nodes {
			if !state.Live[step] {
				continue
			}
			for _, in := range node.Inputs {
				groupConsumers[in.ID] = append(groupConsumers[in.ID], node)
			}
		}
		groupModified := false
		for step, lnNode := range g.Nodes {
			if !state.Live[step] || lnNode.OpType != compute.OpTypeFusedLayerNorm || len(lnNode.Inputs) != 1 {
				continue
			}
			if useCount[step] != 1 || state.IsOutput[step] || lnNode.IsCaptured || len(groupConsumers[step]) != 1 {
				continue
			}
			p := lnNode.Data.(FusedLayerNormParams)
			if !p.IsRMSNorm || p.IsL2Norm || p.HasGamma || p.HasBeta || p.HasGammaScale ||
				p.HasOutputScale || p.GammaOffset != 0 || p.ResidualMode != LayerNormResidualNone {
				continue
			}
			rank := lnNode.Shape.Rank()
			if rank < 2 || len(p.Axes) != 1 || p.Axes[0] != rank-1 || lnNode.Shape.DType != dtypes.Float32 {
				continue
			}
			numGroups := lnNode.Shape.Dimensions[rank-2]
			groupSize := lnNode.Shape.Dimensions[rank-1]
			if numGroups <= 1 || groupSize <= 0 {
				continue
			}
			totalD := numGroups * groupSize

			// Walk UP: grouped = [Dynamic]Reshape(gated) -> gated = FusedActMul(Silu, zW, xW).
			// Allow extra DynamicDimensionSize consumers on gatedNode (common in dynamic-shape
			// prefill where DynamicReshape reads seq_len from gatedNode); they are rewired to xSrc.
			groupedNode := lnNode.Inputs[0]
			if !state.Live[groupedNode.ID] || useCount[groupedNode.ID] != 1 || state.IsOutput[groupedNode.ID] || groupedNode.IsCaptured {
				continue
			}
			if (groupedNode.OpType != compute.OpTypeReshape && groupedNode.OpType != compute.OpTypeDynamicReshape) || len(groupedNode.Inputs) < 1 {
				continue
			}
			gatedNode := groupedNode.Inputs[0]
			if !state.Live[gatedNode.ID] || state.IsOutput[gatedNode.ID] || gatedNode.IsCaptured {
				continue
			}
			var ddsToRewire []*Node
			gatedOK := true
			for _, cons := range groupConsumers[gatedNode.ID] {
				if cons.ID == groupedNode.ID {
					continue
				}
				if cons.OpType == compute.OpTypeDynamicDimensionSize && len(cons.Inputs) == 1 {
					ddsToRewire = append(ddsToRewire, cons)
					continue
				}
				gatedOK = false
				break
			}
			if !gatedOK {
				continue
			}
			if gatedNode.OpType != compute.OpTypeMul || len(gatedNode.Inputs) != 2 || state.FusedActMul[gatedNode.ID] != compute.ActivationSilu {
				continue
			}
			if gatedNode.Shape.Rank() != rank-1 || gatedNode.Shape.DType != dtypes.Float32 || gatedNode.Shape.Dimensions[rank-2] != totalD {
				continue
			}
			zW, xW := gatedNode.Inputs[0], gatedNode.Inputs[1]

			// Walk DOWN: unGrouped = [Dynamic]Reshape(lnNode) -> wMul = Mul(unGrouped, w) [-> ConvertDType(srcDT)].
			unGrouped := groupConsumers[step][0]
			if !state.Live[unGrouped.ID] || state.IsOutput[unGrouped.ID] || unGrouped.IsCaptured {
				continue
			}
			if (unGrouped.OpType != compute.OpTypeReshape && unGrouped.OpType != compute.OpTypeDynamicReshape) ||
				unGrouped.Shape.DType != gatedNode.Shape.DType || !ShapesMatchForBinaryFusion(unGrouped.Shape, gatedNode.Shape) {
				continue
			}
			var wMul *Node
			unGroupedOK := true
			for _, cons := range groupConsumers[unGrouped.ID] {
				if cons.OpType == compute.OpTypeDynamicDimensionSize && len(cons.Inputs) == 1 {
					ddsToRewire = append(ddsToRewire, cons)
					continue
				}
				if wMul != nil {
					unGroupedOK = false
					break
				}
				wMul = cons
			}
			if !unGroupedOK || wMul == nil {
				continue
			}
			if !state.Live[wMul.ID] || wMul.OpType != compute.OpTypeMul || len(wMul.Inputs) != 2 || wMul.IsCaptured ||
				wMul.Shape.DType != gatedNode.Shape.DType || !ShapesMatchForBinaryFusion(wMul.Shape, gatedNode.Shape) {
				continue
			}
			var wCand *Node
			if wMul.Inputs[0].ID == unGrouped.ID {
				wCand = wMul.Inputs[1]
			} else if wMul.Inputs[1].ID == unGrouped.ID {
				wCand = wMul.Inputs[0]
			} else {
				continue
			}
			wNode, okW := extractChannelBias(wCand, gatedNode.Shape, gatedNode.Shape.Rank()-1)
			if !okW {
				continue
			}

			// Optional half-precision sandwich unwrap: BF16/F16 x, z -> F32 ... -> BF16/F16 out.
			xSrc, zSrc := xW, zW
			targetNode := wMul
			if xW.OpType == compute.OpTypeConvertDType && len(xW.Inputs) == 1 &&
				zW.OpType == compute.OpTypeConvertDType && len(zW.Inputs) == 1 &&
				!state.IsOutput[wMul.ID] {
				var castOut *Node
				var wMulDDS []*Node
				wMulOK := true
				for _, cons := range groupConsumers[wMul.ID] {
					if cons.OpType == compute.OpTypeDynamicDimensionSize && len(cons.Inputs) == 1 {
						wMulDDS = append(wMulDDS, cons)
						continue
					}
					if castOut != nil {
						wMulOK = false
						break
					}
					castOut = cons
				}
				if wMulOK && castOut != nil {
					xOrig, zOrig := xW.Inputs[0], zW.Inputs[0]
					srcDT := xOrig.Shape.DType
					if (srcDT == dtypes.BFloat16 || srcDT == dtypes.Float16) && zOrig.Shape.DType == srcDT &&
						state.Live[castOut.ID] && castOut.OpType == compute.OpTypeConvertDType && !castOut.IsCaptured &&
						castOut.Shape.DType == srcDT && ShapesMatchForBinaryFusion(xOrig.Shape, zOrig.Shape) {
						xSrc = xOrig
						zSrc = zOrig
						targetNode = castOut
						ddsToRewire = append(ddsToRewire, wMulDDS...)
					}
				}
			}

			if xSrc.ID >= targetNode.ID || zSrc.ID >= targetNode.ID || wNode.ID >= targetNode.ID {
				continue
			}
			ddsValid := true
			for _, dds := range ddsToRewire {
				if xSrc.ID >= dds.ID {
					ddsValid = false
					break
				}
			}
			if !ddsValid {
				continue
			}
			for _, dds := range ddsToRewire {
				dds.Inputs[0] = xSrc
			}

			p.Axes = []int{targetNode.Shape.Rank() - 1}
			p.HasGamma = true
			p.ResidualMode = LayerNormResidualPreSiLUGateGroup
			p.NumGroups = numGroups
			targetNode.OpType = compute.OpTypeFusedLayerNorm
			targetNode.Inputs = []*Node{xSrc, wNode, zSrc}
			targetNode.Data = p
			state.Live[step] = false
			state.Live[groupedNode.ID] = false
			state.Live[gatedNode.ID] = false
			state.Live[unGrouped.ID] = false
			if targetNode.ID != wMul.ID {
				state.Live[wMul.ID] = false
			}
			delete(state.FusedActMul, gatedNode.ID)
			groupModified = true
			modified = true
		}
		if groupModified {
			state.PruneDead(g)
			useCount = state.CountUses(g)
		}
	}

	// 4. Sandwich-norm fusion (Gemma-2/3/4, Muse-Glimmer):
	//    When a single-consumer trailing-axis RMSNorm ln1 feeds one addend of a downstream
	//    trailing-axis Pre-Norm RMSNorm ln2 (ResidualPre or ResidualPreWriteSum), fuse both
	//    RMSNorms + residual add into a single register-resident kernel:
	//      sum = RMSNorm(x, g1, eps1, off1) + residual  [optionally written to sum_out]
	//      out = RMSNorm(sum, g2, eps2, off2)
	//    Input order: [x, (gamma2 if HasGamma), (gamma1 if HasPostNormGamma), residual].
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeFusedLayerNorm {
			continue
		}
		p2 := node.Data.(FusedLayerNormParams)
		if !p2.IsRMSNorm || p2.IsL2Norm || p2.HasBeta || p2.HasGammaScale || p2.HasOutputScale {
			continue
		}
		if p2.ResidualMode != LayerNormResidualPre && p2.ResidualMode != LayerNormResidualPreWriteSum {
			continue
		}
		if len(p2.Axes) != 1 || p2.Axes[0] != node.Shape.Rank()-1 {
			continue
		}
		var vecElems, maxVecs int
		switch node.Shape.DType {
		case dtypes.Float32:
			vecElems = 4
			maxVecs = 4096
		case dtypes.Float16, dtypes.BFloat16:
			vecElems = 8
			maxVecs = 2048
		default:
			continue
		}
		normSize := node.Shape.Dimensions[p2.Axes[0]]
		if normSize <= 0 || normSize%vecElems != 0 || normSize/vecElems > maxVecs {
			continue
		}
		resIdx := len(node.Inputs) - 1
		a, b := node.Inputs[0], node.Inputs[resIdx]
		canFuseInnerRMS := func(cand *Node) bool {
			if !state.Live[cand.ID] || cand.OpType != compute.OpTypeFusedLayerNorm {
				return false
			}
			if useCount[cand.ID] != 1 || state.IsOutput[cand.ID] || cand.IsCaptured {
				return false
			}
			p1 := cand.Data.(FusedLayerNormParams)
			if !p1.IsRMSNorm || p1.IsL2Norm || p1.HasBeta || p1.HasGammaScale || p1.HasOutputScale || p1.ResidualMode != LayerNormResidualNone {
				return false
			}
			if len(p1.Axes) != 1 || p1.Axes[0] != p2.Axes[0] {
				return false
			}
			if !ShapesMatchForBinaryFusion(cand.Shape, node.Shape) || cand.Shape.DType != node.Shape.DType {
				return false
			}
			return true
		}
		var ln1, resNode *Node
		if canFuseInnerRMS(a) {
			ln1, resNode = a, b
		} else if canFuseInnerRMS(b) {
			ln1, resNode = b, a
		} else {
			continue
		}
		p1 := ln1.Data.(FusedLayerNormParams)
		newInputs := make([]*Node, 0, 4)
		newInputs = append(newInputs, ln1.Inputs[0])
		if p2.HasGamma {
			newInputs = append(newInputs, node.Inputs[1])
		}
		if p1.HasGamma {
			newInputs = append(newInputs, ln1.Inputs[1])
		}
		newInputs = append(newInputs, resNode)

		if p2.ResidualMode == LayerNormResidualPreWriteSum {
			p2.ResidualMode = LayerNormResidualPostNormWriteSum
		} else {
			p2.ResidualMode = LayerNormResidualPostNorm
		}
		p2.PostNormEpsilon = p1.Epsilon
		p2.PostNormGammaOffset = p1.GammaOffset
		p2.HasPostNormGamma = p1.HasGamma
		node.Inputs = newInputs
		node.Data = p2
		state.Live[ln1.ID] = false
		modified = true
	}

	if modified {
		useCount = state.CountUses(g)
	}

	// 4b. Scaled sandwich-norm fusion (Gemma 4 layer boundary: post_per_layer_input_norm +
	//     residual + Mul(layer_scalar) -> next layer input_norm / final_norm):
	//     ln1 (LayerNormResidualPost, single-use) -> mulNode = Mul(ln1, scalar_or_broadcast_scalar)
	//     -> ln2 (trailing-axis RMSNorm, ResidualNone) becomes:
	//       sum = (RMSNorm(x, g1, eps1, off1) + residual) * resScale  [written to mulNode if multi-use]
	//       out = RMSNorm(sum, g2, eps2, off2)
	//     Input order: [x, (gamma2 if HasGamma), (gamma1 if HasPostNormGamma), residual, resScale].
	unwrapScalarOfDType := func(cand *Node, dt dtypes.DType) *Node {
		cur := cand
		for range 4 {
			if cur == nil || cur.Shape.DType != dt {
				return nil
			}
			if !cur.Shape.IsDynamic() && cur.Shape.Size() == 1 {
				return cur
			}
			switch cur.OpType {
			case compute.OpTypeBroadcastInDim, compute.OpTypeDynamicBroadcastInDim, compute.OpTypeReshape:
				if len(cur.Inputs) >= 1 {
					cur = cur.Inputs[0]
					continue
				}
			}
			return nil
		}
		return nil
	}

	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeFusedLayerNorm || len(node.Inputs) < 1 {
			continue
		}
		p2 := node.Data.(FusedLayerNormParams)
		if !p2.IsRMSNorm || p2.IsL2Norm || p2.HasBeta || p2.HasGammaScale || p2.HasOutputScale || p2.HasResScale ||
			p2.ResidualMode != LayerNormResidualNone {
			continue
		}
		if len(p2.Axes) != 1 || p2.Axes[0] != node.Shape.Rank()-1 {
			continue
		}
		var vecElems, maxVecs int
		switch node.Shape.DType {
		case dtypes.Float32:
			vecElems = 4
			maxVecs = 4096
		case dtypes.Float16, dtypes.BFloat16:
			vecElems = 8
			maxVecs = 2048
		default:
			continue
		}
		normSize := node.Shape.Dimensions[p2.Axes[0]]
		if normSize <= 0 || normSize%vecElems != 0 || normSize/vecElems > maxVecs {
			continue
		}
		mulNode := node.Inputs[0]
		if !state.Live[mulNode.ID] || mulNode.OpType != compute.OpTypeMul || len(mulNode.Inputs) != 2 {
			continue
		}
		if _, alreadySkipped := state.LayerNormSumSkipped[mulNode.ID]; alreadySkipped {
			continue
		}
		if !ShapesMatchForBinaryFusion(mulNode.Shape, node.Shape) || mulNode.Shape.DType != node.Shape.DType {
			continue
		}
		a, b := mulNode.Inputs[0], mulNode.Inputs[1]
		var ln1, resScaleNode *Node
		if s := unwrapScalarOfDType(b, node.Shape.DType); s != nil {
			ln1, resScaleNode = a, s
		} else if s := unwrapScalarOfDType(a, node.Shape.DType); s != nil {
			ln1, resScaleNode = b, s
		} else {
			continue
		}
		if !state.Live[ln1.ID] || ln1.OpType != compute.OpTypeFusedLayerNorm {
			continue
		}
		if useCount[ln1.ID] != 1 || state.IsOutput[ln1.ID] || ln1.IsCaptured {
			continue
		}
		p1 := ln1.Data.(FusedLayerNormParams)
		if !p1.IsRMSNorm || p1.IsL2Norm || p1.HasBeta || p1.HasGammaScale || p1.HasOutputScale || p1.HasResScale ||
			p1.ResidualMode != LayerNormResidualPost {
			continue
		}
		if len(p1.Axes) != 1 || p1.Axes[0] != p2.Axes[0] {
			continue
		}
		if !ShapesMatchForBinaryFusion(ln1.Shape, node.Shape) || ln1.Shape.DType != node.Shape.DType {
			continue
		}
		needWriteSum := useCount[mulNode.ID] > 1 || state.IsOutput[mulNode.ID] || mulNode.IsCaptured
		if needWriteSum && hasInterveningUse(mulNode.ID, step) {
			continue
		}

		resNode := ln1.Inputs[len(ln1.Inputs)-1]
		newInputs := make([]*Node, 0, 5)
		newInputs = append(newInputs, ln1.Inputs[0])
		if p2.HasGamma {
			newInputs = append(newInputs, node.Inputs[1])
		}
		if p1.HasGamma {
			newInputs = append(newInputs, ln1.Inputs[1])
		}
		newInputs = append(newInputs, resNode, resScaleNode)

		if needWriteSum {
			p2.ResidualMode = LayerNormResidualPostNormWriteSum
			p2.ResidualSumOutID = mulNode.ID
			if state.LayerNormSumSkipped == nil {
				state.LayerNormSumSkipped = make(map[int]int)
			}
			state.LayerNormSumSkipped[mulNode.ID] = step
			mulNode.Inputs = nil
		} else {
			p2.ResidualMode = LayerNormResidualPostNorm
			state.Live[mulNode.ID] = false
		}
		p2.PostNormEpsilon = p1.Epsilon
		p2.PostNormGammaOffset = p1.GammaOffset
		p2.HasPostNormGamma = p1.HasGamma
		p2.HasResScale = true
		node.Inputs = newInputs
		node.Data = p2
		state.Live[ln1.ID] = false
		modified = true
	}

	return modified
}
