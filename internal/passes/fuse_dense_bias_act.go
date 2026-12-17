// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"github.com/gomlx/compute"
)

func init() {
	// Runs after FuseSiblingDense (85) so sibling Q+K+V / gate+up projections merge first,
	// and before FuseLayerNormResidual (80) & FuseElementwiseSubgraphs (60).
	Register(82, &FuseDenseBiasAct{})
}

// FuseDenseBiasAct fuses trailing channel-broadcast bias Add and pointwise FusedActivation
// ops directly into FusedDense and FusedQuantizedDense nodes (e.g. ONNX MatMulNBits + Add +
// GELU or MatMul + Bias + GELU/ReLU), enabling single-call cuBLASLt Tensor Core epilogues
// and 128-bit vectorized fused_bias_act_vec* kernels.
type FuseDenseBiasAct struct{}

func (*FuseDenseBiasAct) Name() string { return "FuseDenseBiasAct" }

func isExcludedBySiblingFusion(state *State, id int) bool {
	if _, ok := state.FusedMultiDense[id]; ok {
		return true
	}
	if _, ok := state.FusedGatedDense[id]; ok {
		return true
	}
	if _, ok := state.MultiDenseSkipped[id]; ok {
		return true
	}
	return false
}

func canFuseDenseBiasNode(node *Node, state *State) bool {
	if !IsFusedFloatDType(node.Shape.DType) || node.Shape.Rank() < 1 || node.IsCaptured {
		return false
	}
	if isExcludedBySiblingFusion(state, node.ID) {
		return false
	}
	switch node.OpType {
	case compute.OpTypeFusedDense:
		p, ok := node.Data.(FusedDenseParams)
		return ok && !p.HasBias && p.Options.Activation.Type == compute.ActivationNone
	case compute.OpTypeFusedQuantizedDense:
		m, ok := node.Data.(QuantizedDenseBiasActMutator)
		return ok && m.CanFuseQuantizedDenseBias()
	default:
		return false
	}
}

func canFuseDenseActNode(node *Node, state *State) bool {
	if !IsFusedFloatDType(node.Shape.DType) || node.Shape.Rank() < 1 || node.IsCaptured {
		return false
	}
	if isExcludedBySiblingFusion(state, node.ID) {
		return false
	}
	switch node.OpType {
	case compute.OpTypeFusedDense:
		p, ok := node.Data.(FusedDenseParams)
		return ok && p.Options.Activation.Type == compute.ActivationNone
	case compute.OpTypeFusedQuantizedDense:
		m, ok := node.Data.(QuantizedDenseBiasActMutator)
		return ok && m.CanFuseQuantizedDenseActivation()
	default:
		return false
	}
}

func (*FuseDenseBiasAct) Apply(g *Graph, state *State) bool {
	useCount := state.CountUses(g)
	modified := false

	// 1. Fuse FusedDense / FusedQuantizedDense + trailing-axis bias Add.
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeAdd || len(node.Inputs) != 2 {
			continue
		}
		if !IsFusedFloatDType(node.Shape.DType) || node.Shape.Rank() < 1 {
			continue
		}
		a, b := node.Inputs[0], node.Inputs[1]
		var denseNode, biasNode *Node
		if state.Live[a.ID] && useCount[a.ID] == 1 && !state.IsOutput[a.ID] && canFuseDenseBiasNode(a, state) {
			if src, ok := extractChannelBias(b, a.Shape, a.Shape.Rank()-1); ok {
				denseNode, biasNode = a, src
			}
		}
		if denseNode == nil && state.Live[b.ID] && useCount[b.ID] == 1 && !state.IsOutput[b.ID] && canFuseDenseBiasNode(b, state) {
			if src, ok := extractChannelBias(a, b.Shape, b.Shape.Rank()-1); ok {
				denseNode, biasNode = b, src
			}
		}
		if denseNode == nil || biasNode == denseNode {
			continue
		}

		newInputs := make([]*Node, len(denseNode.Inputs)+1)
		copy(newInputs, denseNode.Inputs)
		newInputs[len(denseNode.Inputs)] = biasNode

		switch denseNode.OpType {
		case compute.OpTypeFusedDense:
			p := denseNode.Data.(FusedDenseParams)
			p.HasBias = true
			node.OpType = compute.OpTypeFusedDense
			node.Inputs = newInputs
			node.Data = p
		case compute.OpTypeFusedQuantizedDense:
			m := denseNode.Data.(QuantizedDenseBiasActMutator)
			node.OpType = compute.OpTypeFusedQuantizedDense
			node.Inputs = newInputs
			node.Data = m.WithFusedQuantizedDenseBias(len(denseNode.Inputs))
		}
		state.Live[denseNode.ID] = false
		modified = true
	}

	if modified {
		state.PruneDead(g)
		useCount = state.CountUses(g)
	}

	// 2. Fuse FusedDense / FusedQuantizedDense + pointwise FusedActivation.
	actModified := false
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeFusedActivation || len(node.Inputs) != 1 {
			continue
		}
		actCfg := node.Data.(FusedActivationParams).Cfg
		if !isFusibleConvActivation(actCfg) {
			continue
		}
		denseNode := node.Inputs[0]
		if !state.Live[denseNode.ID] || state.IsOutput[denseNode.ID] || useCount[denseNode.ID] != 1 {
			continue
		}
		if !canFuseDenseActNode(denseNode, state) {
			continue
		}
		switch denseNode.OpType {
		case compute.OpTypeFusedDense:
			p := denseNode.Data.(FusedDenseParams)
			p.Options.Activation = actCfg
			node.OpType = compute.OpTypeFusedDense
			node.Inputs = denseNode.Inputs
			node.Data = p
		case compute.OpTypeFusedQuantizedDense:
			m := denseNode.Data.(QuantizedDenseBiasActMutator)
			node.OpType = compute.OpTypeFusedQuantizedDense
			node.Inputs = denseNode.Inputs
			node.Data = m.WithFusedQuantizedDenseActivation(actCfg)
		}
		state.Live[denseNode.ID] = false
		actModified = true
		modified = true
	}

	if actModified {
		state.PruneDead(g)
	}
	return modified
}
