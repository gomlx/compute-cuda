// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import "github.com/gomlx/compute"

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
	useCount := state.CountUses(g)
	modified := false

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

	return modified
}
