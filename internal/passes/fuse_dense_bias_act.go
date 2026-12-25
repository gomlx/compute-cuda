// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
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

func dotGeneralAsFusedDense(node *Node) (FusedDenseParams, bool) {
	if node.OpType != compute.OpTypeDotGeneral || len(node.Inputs) != 2 {
		return FusedDenseParams{}, false
	}
	info, ok := node.Data.(DotGeneralDenseInfo)
	if !ok {
		return FusedDenseParams{}, false
	}
	layout, ok := info.DenseEquivalentLayout(
		node.Inputs[0].Shape.Rank(), node.Inputs[1].Shape.Rank(),
		node.Inputs[0].Shape.DType, node.Inputs[1].Shape.DType, node.Shape.DType,
	)
	if !ok {
		return FusedDenseParams{}, false
	}
	return FusedDenseParams{
		Options: compute.DenseConfig{WeightLayout: layout},
	}, true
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
		return ok && !p.HasBias && !p.HasColScale && !p.HasResidual && p.Options.Activation.Type == compute.ActivationNone
	case compute.OpTypeDotGeneral:
		_, ok := dotGeneralAsFusedDense(node)
		return ok
	case compute.OpTypeFusedQuantizedDense:
		m, ok := node.Data.(QuantizedDenseBiasActMutator)
		return ok && m.CanFuseQuantizedDenseBias()
	default:
		return false
	}
}

func canFuseDenseColScaleNode(node *Node, state *State) bool {
	if !IsFusedFloatDType(node.Shape.DType) || node.Shape.Rank() < 1 || node.IsCaptured {
		return false
	}
	if isExcludedBySiblingFusion(state, node.ID) {
		return false
	}
	switch node.OpType {
	case compute.OpTypeFusedDense:
		p, ok := node.Data.(FusedDenseParams)
		return ok && !p.HasColScale && !p.HasResidual && p.Options.Activation.Type == compute.ActivationNone
	case compute.OpTypeDotGeneral:
		_, ok := dotGeneralAsFusedDense(node)
		return ok
	case compute.OpTypeFusedQuantizedDense:
		m, ok := node.Data.(QuantizedDenseBiasActMutator)
		return ok && m.CanFuseQuantizedDenseColScale()
	default:
		return false
	}
}

func canFuseDenseResidualNode(node *Node, state *State) bool {
	if !IsFusedFloatDType(node.Shape.DType) || node.Shape.Rank() < 1 || node.IsCaptured {
		return false
	}
	if isExcludedBySiblingFusion(state, node.ID) {
		return false
	}
	switch node.OpType {
	case compute.OpTypeFusedDense:
		p, ok := node.Data.(FusedDenseParams)
		return ok && !p.HasResidual && p.Options.Activation.Type == compute.ActivationNone
	case compute.OpTypeDotGeneral:
		_, ok := dotGeneralAsFusedDense(node)
		return ok
	case compute.OpTypeFusedQuantizedDense:
		m, ok := node.Data.(QuantizedDenseBiasActMutator)
		return ok && m.CanFuseQuantizedDenseResidual()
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
		return ok && !p.HasColScale && !p.HasResidual && p.Options.Activation.Type == compute.ActivationNone
	case compute.OpTypeDotGeneral:
		_, ok := dotGeneralAsFusedDense(node)
		return ok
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
		case compute.OpTypeDotGeneral:
			p, _ := dotGeneralAsFusedDense(denseNode)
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

	// 2. Fuse FusedDense / FusedQuantizedDense + trailing-axis channel-scale Mul (e.g. ConvNeXt LayerScale).
	scaleModified := false
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeMul || len(node.Inputs) != 2 {
			continue
		}
		if state.FusedActMul[node.ID] != compute.ActivationNone {
			continue
		}
		if _, isGD := state.FusedGatedDense[node.ID]; isGD {
			continue
		}
		if !IsFusedFloatDType(node.Shape.DType) || node.Shape.Rank() < 1 {
			continue
		}
		a, b := node.Inputs[0], node.Inputs[1]
		var denseNode, scaleNode *Node
		if state.Live[a.ID] && useCount[a.ID] == 1 && !state.IsOutput[a.ID] && canFuseDenseColScaleNode(a, state) {
			if src, ok := extractChannelBias(b, a.Shape, a.Shape.Rank()-1); ok {
				denseNode, scaleNode = a, src
			}
		}
		if denseNode == nil && state.Live[b.ID] && useCount[b.ID] == 1 && !state.IsOutput[b.ID] && canFuseDenseColScaleNode(b, state) {
			if src, ok := extractChannelBias(a, b.Shape, b.Shape.Rank()-1); ok {
				denseNode, scaleNode = b, src
			}
		}
		if denseNode == nil || scaleNode == denseNode {
			continue
		}

		newInputs := make([]*Node, len(denseNode.Inputs)+1)
		copy(newInputs, denseNode.Inputs)
		newInputs[len(denseNode.Inputs)] = scaleNode

		switch denseNode.OpType {
		case compute.OpTypeFusedDense:
			p := denseNode.Data.(FusedDenseParams)
			p.HasColScale = true
			node.OpType = compute.OpTypeFusedDense
			node.Inputs = newInputs
			node.Data = p
		case compute.OpTypeDotGeneral:
			p, _ := dotGeneralAsFusedDense(denseNode)
			p.HasColScale = true
			node.OpType = compute.OpTypeFusedDense
			node.Inputs = newInputs
			node.Data = p
		case compute.OpTypeFusedQuantizedDense:
			m := denseNode.Data.(QuantizedDenseBiasActMutator)
			node.OpType = compute.OpTypeFusedQuantizedDense
			node.Inputs = newInputs
			node.Data = m.WithFusedQuantizedDenseColScale(len(denseNode.Inputs))
		}
		state.Live[denseNode.ID] = false
		scaleModified = true
		modified = true
	}

	if scaleModified {
		state.PruneDead(g)
		useCount = state.CountUses(g)
	}

	// 3. Fuse FusedDense / FusedQuantizedDense [+Bias] [+ColScale] + equal-shaped residual Add
	//    into cuBLASLt beta=1.0 (e.g. ConvNeXt pwconv2 + LayerScale + residual, ViT/Transformer FFN + residual).
	resModified := false
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeAdd || len(node.Inputs) != 2 {
			continue
		}
		if !IsFusedFloatDType(node.Shape.DType) || node.Shape.Rank() < 1 {
			continue
		}
		a, b := node.Inputs[0], node.Inputs[1]
		var denseNode, resNode *Node
		if a != b && ShapesMatchForBinaryFusion(a.Shape, b.Shape) {
			if state.Live[a.ID] && useCount[a.ID] == 1 && !state.IsOutput[a.ID] && canFuseDenseResidualNode(a, state) {
				denseNode, resNode = a, b
			} else if state.Live[b.ID] && useCount[b.ID] == 1 && !state.IsOutput[b.ID] && canFuseDenseResidualNode(b, state) {
				denseNode, resNode = b, a
			}
		}
		if denseNode == nil {
			continue
		}

		newInputs := make([]*Node, len(denseNode.Inputs)+1)
		copy(newInputs, denseNode.Inputs)
		newInputs[len(denseNode.Inputs)] = resNode

		switch denseNode.OpType {
		case compute.OpTypeFusedDense:
			p := denseNode.Data.(FusedDenseParams)
			p.HasResidual = true
			node.OpType = compute.OpTypeFusedDense
			node.Inputs = newInputs
			node.Data = p
		case compute.OpTypeDotGeneral:
			p, _ := dotGeneralAsFusedDense(denseNode)
			p.HasResidual = true
			node.OpType = compute.OpTypeFusedDense
			node.Inputs = newInputs
			node.Data = p
		case compute.OpTypeFusedQuantizedDense:
			m := denseNode.Data.(QuantizedDenseBiasActMutator)
			node.OpType = compute.OpTypeFusedQuantizedDense
			node.Inputs = newInputs
			node.Data = m.WithFusedQuantizedDenseResidual(len(denseNode.Inputs))
		}
		state.Live[denseNode.ID] = false
		resModified = true
		modified = true
	}

	if resModified {
		state.PruneDead(g)
		useCount = state.CountUses(g)
	}

	// 4. Fuse FusedDense / FusedQuantizedDense + pointwise FusedActivation.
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
		case compute.OpTypeDotGeneral:
			p, _ := dotGeneralAsFusedDense(denseNode)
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
		useCount = state.CountUses(g)
	}

	// 5. Fuse equal-shaped post-activation elementwise Mul(FusedDense(...), gate) — including
	//    FusedActMul(act, FusedDense(act=None), gate) produced by FuseActMul (priority 90) —
	//    into FusedDense (e.g. Gemma 4 PLE gate: Mul(GELU(FusedDense(x, W_ple_gate)), perLayerInput)),
	//    executed in-register inside fused_half_gemv_m1 for M=1 decode (zero extra Mul kernel).
	mulGateModified := false
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeMul || len(node.Inputs) != 2 {
			continue
		}
		if _, isGD := state.FusedGatedDense[node.ID]; isGD {
			continue
		}
		dt := node.Shape.DType
		if dt != dtypes.Float16 && dt != dtypes.BFloat16 {
			continue
		}
		if node.Shape.Rank() < 1 {
			continue
		}
		actMulType := state.FusedActMul[node.ID]
		if actMulType != compute.ActivationNone &&
			!isFusibleConvActivation(compute.ActivationConfig{Type: actMulType}) {
			continue
		}
		a, b := node.Inputs[0], node.Inputs[1]
		if a == b || !ShapesMatchForBinaryFusion(a.Shape, b.Shape) {
			continue
		}
		canFuseMulGate := func(cand, gate *Node, requireNoAct bool) bool {
			if !state.Live[cand.ID] || cand.OpType != compute.OpTypeFusedDense || cand.IsCaptured {
				return false
			}
			if useCount[cand.ID] != 1 || state.IsOutput[cand.ID] || isExcludedBySiblingFusion(state, cand.ID) {
				return false
			}
			// Avoid materializing a single-use broadcast into DRAM just to feed mulGate.
			if (gate.OpType == compute.OpTypeBroadcastInDim || gate.OpType == compute.OpTypeDynamicBroadcastInDim) &&
				useCount[gate.ID] == 1 && !state.IsOutput[gate.ID] {
				return false
			}
			p, ok := cand.Data.(FusedDenseParams)
			if !ok || p.HasMulGate || p.HasColScale ||
				p.Options.WeightLayout != compute.DenseLayoutOutputsInput ||
				p.Options.Activation.Type == compute.ActivationSwiGLU {
				return false
			}
			if requireNoAct && p.Options.Activation.Type != compute.ActivationNone {
				return false
			}
			return true
		}
		var denseNode, gateNode *Node
		if actMulType != compute.ActivationNone {
			// In FusedActMul, Inputs[0] is the activated gate and Inputs[1] is the unactivated up.
			if canFuseMulGate(a, b, true) {
				denseNode, gateNode = a, b
			}
		} else {
			if canFuseMulGate(a, b, false) {
				denseNode, gateNode = a, b
			} else if canFuseMulGate(b, a, false) {
				denseNode, gateNode = b, a
			}
		}
		if denseNode == nil {
			continue
		}
		p := denseNode.Data.(FusedDenseParams)
		if actMulType != compute.ActivationNone {
			p.Options.Activation = compute.ActivationConfig{Type: actMulType}
			delete(state.FusedActMul, node.ID)
		}
		p.HasMulGate = true
		newInputs := make([]*Node, len(denseNode.Inputs)+1)
		copy(newInputs, denseNode.Inputs)
		newInputs[len(denseNode.Inputs)] = gateNode
		node.OpType = compute.OpTypeFusedDense
		node.Inputs = newInputs
		node.Data = p
		state.Live[denseNode.ID] = false
		mulGateModified = true
		modified = true
	}
	if mulGateModified {
		state.PruneDead(g)
	}
	return modified
}
