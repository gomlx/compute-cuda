// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import "github.com/gomlx/compute"

func init() {
	Register(80, &FuseLayerNormResidual{})
}

// FuseLayerNormResidual performs compile-time residual-add fusion with FusedLayerNorm / RMSNorm:
//  1. Pre-norm residual fusion: FusedLayerNorm(Add(a, b), gamma?, beta?) -> FusedLayerNorm(a, gamma?, beta?, b)
//     with ResidualMode = LayerNormResidualPre (common in BERT/BGE and post-add transformers).
//  2. Post-norm residual fusion: Add(residual, FusedLayerNorm(x, gamma?, beta?)) -> FusedLayerNorm(x, gamma?, beta?, residual)
//     with ResidualMode = LayerNormResidualPost (common in Gemma-2/3/4 post-attention/post-FFN/PLE blocks).
type FuseLayerNormResidual struct{}

func (*FuseLayerNormResidual) Name() string { return "FuseLayerNormResidual" }

func (*FuseLayerNormResidual) Apply(g *Graph, state *State) bool {
	useCount := state.CountUses(g)
	modified := false

	// 1. Pre-norm: single-consumer equal-shaped Add(a, b) feeding FusedLayerNorm.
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
		if useCount[addNode.ID] != 1 || state.IsOutput[addNode.ID] {
			continue
		}
		in0, in1 := addNode.Inputs[0], addNode.Inputs[1]
		if in0 == in1 || !ShapesMatchForBinaryFusion(in0.Shape, in1.Shape) || in0.Shape.DType != node.Shape.DType {
			continue
		}
		newInputs := make([]*Node, len(node.Inputs)+1)
		newInputs[0] = in0
		copy(newInputs[1:len(node.Inputs)], node.Inputs[1:])
		newInputs[len(node.Inputs)] = in1
		node.Inputs = newInputs
		p.ResidualMode = LayerNormResidualPre
		node.Data = p
		state.Live[addNode.ID] = false
		modified = true
	}

	if modified {
		// Refresh use counts before post-norm pass so nodes pruned above aren't reconsidered.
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

	return modified
}
