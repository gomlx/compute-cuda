// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"math"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/shapes"
)

func init() {
	Register(88, &FuseConvBiasAct{})
}

// isChannelsLastForwardConvNode reports whether node is a 1D NLC/KIO (standard, transposed,
// or depthwise) or 2D NHWC/HWIO float ConvGeneral with static output channel count eligible
// for bias/residual/activation epilogue fusion.
func isChannelsLastForwardConvNode(node *Node) bool {
	if node.OpType != compute.OpTypeConvGeneral || !IsFusedFloatDType(node.Shape.DType) {
		return false
	}
	rank := node.Shape.Rank()
	if rank != 3 && rank != 4 {
		return false
	}
	cOut := node.Shape.Dimensions[rank-1]
	if cOut <= 0 {
		return false
	}
	p := node.Data.(ConvGeneralParams)
	if p.BatchGroupCount != 1 {
		return false
	}
	a := p.Axes
	if rank == 4 {
		if p.ChannelGroupCount != 1 {
			return false
		}
		return a.InputBatch == 0 && len(a.InputSpatial) == 2 && a.InputSpatial[0] == 1 && a.InputSpatial[1] == 2 && a.InputChannels == 3 &&
			a.OutputBatch == 0 && len(a.OutputSpatial) == 2 && a.OutputSpatial[0] == 1 && a.OutputSpatial[1] == 2 && a.OutputChannels == 3 &&
			len(a.KernelSpatial) == 2 && a.KernelSpatial[0] == 0 && a.KernelSpatial[1] == 1 && a.KernelInputChannels == 2 && a.KernelOutputChannels == 3
	}
	// Rank == 3: 1D NLC [B, T, C] with [K, C_in/groups, C_out] kernel (standard, transposed, or depthwise).
	if p.ChannelGroupCount != 1 && p.ChannelGroupCount != cOut {
		return false
	}
	return a.InputBatch == 0 && len(a.InputSpatial) == 1 && a.InputSpatial[0] == 1 && a.InputChannels == 2 &&
		a.OutputBatch == 0 && len(a.OutputSpatial) == 1 && a.OutputSpatial[0] == 1 && a.OutputChannels == 2 &&
		len(a.KernelSpatial) == 1 && a.KernelSpatial[0] == 0 && a.KernelInputChannels == 1 && a.KernelOutputChannels == 2
}

// extractChannelsLastBias recognizes a channel bias feeding Add(conv, biasOperand)
// for a 3D NLC [B, T, C_out] or 4D NHWC [B, H, W, C_out] tensor — either via implicit
// NumPy broadcasting (e.g. [C_out], [1, 1, C_out], [1, 1, 1, C_out]) or via explicit
// BroadcastInDim / DynamicBroadcastInDim — and returns the underlying contiguous size-C_out
// bias tensor node (unwrapping zero-copy Reshapes).
func extractChannelsLastBias(cand *Node, convShape shapes.Shape) (*Node, bool) {
	rank := convShape.Rank()
	chanAxis := rank - 1
	cOut := convShape.Dimensions[chanAxis]
	if cOut <= 0 || cand.Shape.DType != convShape.DType {
		return nil, false
	}

	var src *Node
	if (cand.OpType == compute.OpTypeBroadcastInDim || cand.OpType == compute.OpTypeDynamicBroadcastInDim) && len(cand.Inputs) >= 1 {
		if cand.Shape.Rank() != rank || cand.Shape.Dimensions[chanAxis] != cOut {
			return nil, false
		}
		bp := cand.Data.(BroadcastInDimParams)
		bSrc := cand.Inputs[0]
		if bSrc.Shape.DType != convShape.DType || bSrc.Shape.IsDynamic() || bSrc.Shape.Size() != cOut {
			return nil, false
		}
		mappedToChan := false
		for srcAxis, dim := range bSrc.Shape.Dimensions {
			if dim == 1 {
				continue
			}
			if dim != cOut || srcAxis >= len(bp.BroadcastAxes) || bp.BroadcastAxes[srcAxis] != chanAxis {
				return nil, false
			}
			mappedToChan = true
		}
		if !mappedToChan && cOut != 1 {
			return nil, false
		}
		src = bSrc
	} else {
		// Implicit NumPy broadcast in Add: rank 1..rank with last dim == cOut and all leading dims == 1.
		if cand.Shape.IsDynamic() || cand.Shape.Rank() < 1 || cand.Shape.Rank() > rank || cand.Shape.Size() != cOut {
			return nil, false
		}
		if cand.Shape.Dimensions[cand.Shape.Rank()-1] != cOut {
			return nil, false
		}
		src = cand
	}

	// Unwrap zero-copy Reshapes (e.g. [C_out] -> [1, 1, C_out]) so bias is a direct 1D buffer.
	for src.OpType == compute.OpTypeReshape && len(src.Inputs) == 1 {
		prev := src.Inputs[0]
		if prev.Shape.DType != convShape.DType || prev.Shape.IsDynamic() || prev.Shape.Size() != cOut {
			break
		}
		src = prev
	}
	return src, true
}

// matchDecomposedLeakyRelu checks if whereNode computes LeakyReLU(x, alpha):
//
//	Where(GreaterOrEqual(x, 0) | GreaterThan(x, 0), x, Mul(x, alpha))
//
// where x is a live eligible ConvGeneral node whose only consumers are this LeakyReLU pattern.
func matchDecomposedLeakyRelu(whereNode *Node, state *State, useCount []int) (convNode, condNode, mulNode *Node, alpha float64, ok bool) {
	if whereNode.OpType != compute.OpTypeWhere || len(whereNode.Inputs) != 3 {
		return nil, nil, nil, 0, false
	}
	cond := whereNode.Inputs[0]
	x := whereNode.Inputs[1]
	negBranch := whereNode.Inputs[2]
	if !state.Live[x.ID] || state.IsOutput[x.ID] || x.IsCaptured || !isChannelsLastForwardConvNode(x) {
		return nil, nil, nil, 0, false
	}
	if !state.Live[cond.ID] || state.IsOutput[cond.ID] || cond.IsCaptured || useCount[cond.ID] != 1 {
		return nil, nil, nil, 0, false
	}
	if !state.Live[negBranch.ID] || state.IsOutput[negBranch.ID] || negBranch.IsCaptured || useCount[negBranch.ID] != 1 {
		return nil, nil, nil, 0, false
	}
	// x must be consumed exclusively by cond, negBranch, and whereNode (3 uses total).
	if useCount[x.ID] != 3 {
		return nil, nil, nil, 0, false
	}

	// Check cond: GreaterOrEqual(x, 0) or GreaterThan(x, 0).
	if (cond.OpType != compute.OpTypeGreaterOrEqual && cond.OpType != compute.OpTypeGreaterThan) || len(cond.Inputs) != 2 {
		return nil, nil, nil, 0, false
	}
	if cond.Inputs[0] != x {
		return nil, nil, nil, 0, false
	}
	zeroVal, zOK := extractHostFloatScalar(cond.Inputs[1])
	if !zOK || zeroVal != 0.0 {
		return nil, nil, nil, 0, false
	}

	// Check negBranch: Mul(x, alpha) or Mul(alpha, x) with finite scalar float alpha.
	if negBranch.OpType != compute.OpTypeMul || len(negBranch.Inputs) != 2 {
		return nil, nil, nil, 0, false
	}
	var alphaNode *Node
	if negBranch.Inputs[0] == x {
		alphaNode = negBranch.Inputs[1]
	} else if negBranch.Inputs[1] == x {
		alphaNode = negBranch.Inputs[0]
	} else {
		return nil, nil, nil, 0, false
	}
	alphaF64, aOK := extractHostFloatScalar(alphaNode)
	if !aOK || math.IsNaN(alphaF64) || math.IsInf(alphaF64, 0) {
		return nil, nil, nil, 0, false
	}
	return x, cond, negBranch, alphaF64, true
}

// FuseConvBiasAct performs compile-time fusion of 1D NLC/KIO and 2D NHWC/HWIO ConvGeneral with:
//  1. Channel-broadcast bias Add (Conv + Broadcast(bias)), executed via cuBLASLt Bias epilogue,
//     fused col2im_1d_nlc, fused direct 3x3 kernel, or vectorized fused_bias_act.
//  2. Equal-shaped residual Add (Conv[+Bias] + residual).
//  3. Trailing activation: FusedActivation (ReLU, GELUApprox, LeakyReLU) or decomposed LeakyReLU
//     (Where(x >= 0, x, x * alpha)), including ReLU training graphs where FusedActivationVJP
//     reading pre-ReLU x is safely rewired to read post-ReLU y = node.
type FuseConvBiasAct struct{}

func (*FuseConvBiasAct) Name() string { return "FuseConvBiasAct" }

func (*FuseConvBiasAct) Apply(g *Graph, state *State) bool {
	useCount := state.CountUses(g)
	modified := false

	// 1. Fuse ConvGeneral + Add(channel-broadcast bias).
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeAdd || len(node.Inputs) != 2 {
			continue
		}
		if !IsFusedFloatDType(node.Shape.DType) || (node.Shape.Rank() != 3 && node.Shape.Rank() != 4) {
			continue
		}
		a, b := node.Inputs[0], node.Inputs[1]
		var convNode, biasNode *Node
		if state.Live[a.ID] && useCount[a.ID] == 1 && !state.IsOutput[a.ID] && isChannelsLastForwardConvNode(a) {
			p := a.Data.(ConvGeneralParams)
			if !p.HasBias && !p.HasResidual && p.Activation == compute.ActivationNone {
				if src, ok := extractChannelsLastBias(b, a.Shape); ok {
					convNode, biasNode = a, src
				}
			}
		}
		if convNode == nil && state.Live[b.ID] && useCount[b.ID] == 1 && !state.IsOutput[b.ID] && isChannelsLastForwardConvNode(b) {
			p := b.Data.(ConvGeneralParams)
			if !p.HasBias && !p.HasResidual && p.Activation == compute.ActivationNone {
				if src, ok := extractChannelsLastBias(a, b.Shape); ok {
					convNode, biasNode = b, src
				}
			}
		}
		if convNode == nil {
			continue
		}
		p := convNode.Data.(ConvGeneralParams)
		p.HasBias = true
		node.OpType = compute.OpTypeConvGeneral
		node.Inputs = []*Node{convNode.Inputs[0], convNode.Inputs[1], biasNode}
		node.Data = p
		state.Live[convNode.ID] = false
		modified = true
	}

	if modified {
		state.PruneDead(g)
		useCount = state.CountUses(g)
	}

	// 2. Fuse ConvGeneral[+Bias] + equal-shaped residual Add (e.g., HiFi-GAN / U-Net / ResNet blocks).
	resModified := false
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeAdd || len(node.Inputs) != 2 {
			continue
		}
		if !IsFusedFloatDType(node.Shape.DType) || (node.Shape.Rank() != 3 && node.Shape.Rank() != 4) {
			continue
		}
		a, b := node.Inputs[0], node.Inputs[1]
		var convNode, resNode *Node
		if state.Live[a.ID] && useCount[a.ID] == 1 && !state.IsOutput[a.ID] && isChannelsLastForwardConvNode(a) {
			p := a.Data.(ConvGeneralParams)
			if !p.HasResidual && p.Activation == compute.ActivationNone && a != b && ShapesMatchForBinaryFusion(a.Shape, b.Shape) {
				convNode, resNode = a, b
			}
		}
		if convNode == nil && state.Live[b.ID] && useCount[b.ID] == 1 && !state.IsOutput[b.ID] && isChannelsLastForwardConvNode(b) {
			p := b.Data.(ConvGeneralParams)
			if !p.HasResidual && p.Activation == compute.ActivationNone && a != b && ShapesMatchForBinaryFusion(b.Shape, a.Shape) {
				convNode, resNode = b, a
			}
		}
		if convNode == nil {
			continue
		}
		p := convNode.Data.(ConvGeneralParams)
		p.HasResidual = true
		newInputs := make([]*Node, len(convNode.Inputs)+1)
		copy(newInputs, convNode.Inputs)
		newInputs[len(convNode.Inputs)] = resNode
		node.OpType = compute.OpTypeConvGeneral
		node.Inputs = newInputs
		node.Data = p
		state.Live[convNode.ID] = false
		resModified = true
		modified = true
	}

	if resModified {
		state.PruneDead(g)
		useCount = state.CountUses(g)
	}

	// 3. Fuse ConvGeneral[+Bias][+Residual] + Activation (ReLU | GELUApprox | LeakyReLU).
	actModified := false
	for step, node := range g.Nodes {
		if !state.Live[step] {
			continue
		}
		// 3a. Decomposed LeakyReLU: Where(x >= 0, x, x * alpha).
		if node.OpType == compute.OpTypeWhere {
			convNode, condNode, mulNode, alpha, ok := matchDecomposedLeakyRelu(node, state, useCount)
			if !ok {
				continue
			}
			p := convNode.Data.(ConvGeneralParams)
			if p.Activation != compute.ActivationNone {
				continue
			}
			p.Activation = compute.ActivationLeakyRelu
			p.ActivationParam = alpha
			node.OpType = compute.OpTypeConvGeneral
			node.Inputs = convNode.Inputs
			node.Data = p
			state.Live[convNode.ID] = false
			state.Live[condNode.ID] = false
			state.Live[mulNode.ID] = false
			actModified = true
			modified = true
			continue
		}

		// 3b. FusedActivation(ReLU | GELUApprox | LeakyReLU).
		if node.OpType != compute.OpTypeFusedActivation || len(node.Inputs) != 1 {
			continue
		}
		act := node.Data.(FusedActivationParams).Cfg.Type
		if act != compute.ActivationRelu && act != compute.ActivationGeluApproximate && act != compute.ActivationLeakyRelu {
			continue
		}
		convNode := node.Inputs[0]
		if !state.Live[convNode.ID] || state.IsOutput[convNode.ID] || !isChannelsLastForwardConvNode(convNode) {
			continue
		}
		p := convNode.Data.(ConvGeneralParams)
		if p.Activation != compute.ActivationNone {
			continue
		}

		var reluVJPRewires []*Node
		if useCount[convNode.ID] != 1 {
			// For ReLU, relu(x) > 0 iff x > 0 (including -0.0 and NaN), so FusedActivationVJP
			// reading pre-ReLU x can be safely rewired to read post-ReLU y = node.
			if act != compute.ActivationRelu {
				continue
			}
			canRewireAll := true
			for cid, consumer := range g.Nodes {
				if !state.Live[cid] || cid == step {
					continue
				}
				for _, capList := range consumer.ClosureCaptures {
					for _, capNode := range capList {
						if capNode == convNode {
							canRewireAll = false
						}
					}
				}
				if !canRewireAll {
					break
				}
				usesConv := false
				for _, in := range consumer.Inputs {
					if in == convNode {
						usesConv = true
						break
					}
				}
				if !usesConv {
					continue
				}
				if consumer.OpType != compute.OpTypeFusedActivationVJP {
					canRewireAll = false
					break
				}
				vp := consumer.Data.(FusedActivationVJPParams)
				if vp.Cfg.Type != compute.ActivationRelu || !vp.HasX {
					canRewireAll = false
					break
				}
				xIdx := 0
				if vp.HasY {
					xIdx = 1
				}
				dOutIdx := len(consumer.Inputs) - 1
				if consumer.Inputs[xIdx] != convNode || consumer.Inputs[dOutIdx] == convNode {
					canRewireAll = false
					break
				}
				if vp.HasY && consumer.Inputs[0] == convNode {
					canRewireAll = false
					break
				}
				reluVJPRewires = append(reluVJPRewires, consumer)
			}
			if !canRewireAll {
				continue
			}
		}

		for _, vjp := range reluVJPRewires {
			vp := vjp.Data.(FusedActivationVJPParams)
			xIdx := 0
			if vp.HasY {
				xIdx = 1
			}
			vjp.Inputs[xIdx] = node
		}
		p.Activation = act
		if act == compute.ActivationLeakyRelu {
			p.ActivationParam = 0.3
		}
		node.OpType = compute.OpTypeConvGeneral
		node.Inputs = convNode.Inputs
		node.Data = p
		state.Live[convNode.ID] = false
		actModified = true
		modified = true
	}

	if actModified {
		state.PruneDead(g)
	}

	return modified
}
