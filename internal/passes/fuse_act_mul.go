// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import "github.com/gomlx/compute"

func init() {
	Register(90, &FuseActMul{})
}

// FuseActMul performs compile-time peephole fusion of gated activations:
//
//	Mul(FusedActivation(gate, act), up)  or  Mul(up, FusedActivation(gate, act))
//
// (e.g., GeGLU / SiGLU in Gemma / Llama / Qwen) when the FusedActivation node has a single
// live consumer, is not a function output, is a single-input float activation (!= SwiGLU),
// and gate and up have identical shapes.
type FuseActMul struct{}

func (*FuseActMul) Name() string { return "FuseActMul" }

func (*FuseActMul) Apply(g *Graph, state *State) bool {
	useCount := state.CountUses(g)
	modified := false

	canFuseAct := func(cand, other *Node) (compute.ActivationType, bool) {
		if !state.Live[cand.ID] || len(cand.Inputs) < 1 {
			return compute.ActivationNone, false
		}
		if useCount[cand.ID] != 1 || state.IsOutput[cand.ID] {
			return compute.ActivationNone, false
		}
		var actType compute.ActivationType
		switch cand.OpType {
		case compute.OpTypeFusedActivation:
			p := cand.Data.(FusedActivationParams)
			if p.Cfg.Type == compute.ActivationSwiGLU ||
				(p.Cfg.Type == compute.ActivationSoftplus && p.Cfg.EffectiveBeta() != 1.0) {
				return compute.ActivationNone, false
			}
			actType = p.Cfg.Type
		case compute.OpTypeLogistic:
			actType = compute.ActivationSigmoid
		case compute.OpTypeTanh:
			actType = compute.ActivationTanh
		default:
			return compute.ActivationNone, false
		}
		gate := cand.Inputs[0]
		if !ShapesMatchForBinaryFusion(gate.Shape, other.Shape) {
			return compute.ActivationNone, false
		}
		// Leave Softplus(ElemwiseOp(...)) * other for FuseElementwiseSubgraphs so the entire
		// chain (e.g. Gated DeltaNet's negExpA * softplus(a + dt_bias)) fuses into one ElemVM.
		if actType == compute.ActivationSoftplus && useCount[gate.ID] == 1 && !state.IsOutput[gate.ID] &&
			(IsBinaryElementwiseOp(gate.OpType) || IsUnaryElementwiseOp(gate.OpType)) &&
			ShapesMatchForBinaryFusion(gate.Shape, cand.Shape) {
			return compute.ActivationNone, false
		}
		return actType, true
	}

	// Recognize self-gated SiLU (Mul(g, Sigmoid(g)) already rewritten to FusedActMul(g, g, Sigmoid))
	// feeding a single-consumer Mul(silu, other), and collapse both into FusedActMul(g, other, SiLU).
	canFuseSelfSilu := func(cand, other *Node) (*Node, bool) {
		if !state.Live[cand.ID] || cand.OpType != compute.OpTypeMul || len(cand.Inputs) != 2 {
			return nil, false
		}
		if useCount[cand.ID] != 1 || state.IsOutput[cand.ID] {
			return nil, false
		}
		if state.FusedActMul[cand.ID] != compute.ActivationSigmoid {
			return nil, false
		}
		if cand.Inputs[0].ID != cand.Inputs[1].ID {
			return nil, false
		}
		gate := cand.Inputs[0]
		if !ShapesMatchForBinaryFusion(gate.Shape, other.Shape) {
			return nil, false
		}
		return gate, true
	}

	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeMul || len(node.Inputs) != 2 {
			continue
		}
		if !IsFusedFloatDType(node.Shape.DType) {
			continue
		}
		a, b := node.Inputs[0], node.Inputs[1]
		if actType, ok := canFuseAct(a, b); ok {
			if state.FusedActMul == nil {
				state.FusedActMul = make(map[int]compute.ActivationType)
			}
			state.FusedActMul[node.ID] = actType
			state.Live[a.ID] = false
			node.Inputs = []*Node{a.Inputs[0], b}
			modified = true
			continue
		}
		if actType, ok := canFuseAct(b, a); ok {
			if state.FusedActMul == nil {
				state.FusedActMul = make(map[int]compute.ActivationType)
			}
			state.FusedActMul[node.ID] = actType
			state.Live[b.ID] = false
			node.Inputs = []*Node{b.Inputs[0], a}
			modified = true
			continue
		}
		if gate, ok := canFuseSelfSilu(a, b); ok {
			state.FusedActMul[node.ID] = compute.ActivationSilu
			delete(state.FusedActMul, a.ID)
			state.Live[a.ID] = false
			node.Inputs = []*Node{gate, b}
			modified = true
			continue
		}
		if gate, ok := canFuseSelfSilu(b, a); ok {
			state.FusedActMul[node.ID] = compute.ActivationSilu
			delete(state.FusedActMul, b.ID)
			state.Live[b.ID] = false
			node.Inputs = []*Node{gate, a}
			modified = true
		}
	}
	return modified
}
