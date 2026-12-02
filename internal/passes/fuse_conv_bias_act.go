// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/shapes"
)

func init() {
	Register(88, &FuseConvBiasAct{})
}

// is2DNHWCForwardConvNode reports whether node is a 2D NHWC/HWIO float ConvGeneral
// with static output channel count eligible for bias/activation epilogue fusion.
func is2DNHWCForwardConvNode(node *Node) bool {
	if node.OpType != compute.OpTypeConvGeneral || node.Shape.Rank() != 4 || !IsFusedFloatDType(node.Shape.DType) {
		return false
	}
	if node.Shape.Dimensions[3] <= 0 {
		return false
	}
	p := node.Data.(ConvGeneralParams)
	if p.ChannelGroupCount != 1 || p.BatchGroupCount != 1 {
		return false
	}
	a := p.Axes
	return a.InputBatch == 0 && len(a.InputSpatial) == 2 && a.InputSpatial[0] == 1 && a.InputSpatial[1] == 2 && a.InputChannels == 3 &&
		a.OutputBatch == 0 && len(a.OutputSpatial) == 2 && a.OutputSpatial[0] == 1 && a.OutputSpatial[1] == 2 && a.OutputChannels == 3 &&
		len(a.KernelSpatial) == 2 && a.KernelSpatial[0] == 0 && a.KernelSpatial[1] == 1 && a.KernelInputChannels == 2 && a.KernelOutputChannels == 3
}

// extractNHWCChannelBias recognizes a channel bias feeding Add(conv, biasOperand)
// for a 4D NHWC tensor of shape [B, H, W, C_out] — either via implicit NumPy broadcasting
// (e.g. [C_out] or [1, 1, 1, C_out]) or via explicit BroadcastInDim — and returns the
// underlying contiguous size-C_out bias tensor node (unwrapping zero-copy Reshapes).
func extractNHWCChannelBias(cand *Node, convShape shapes.Shape) (*Node, bool) {
	cOut := convShape.Dimensions[3]
	if cOut <= 0 || cand.Shape.DType != convShape.DType {
		return nil, false
	}

	var src *Node
	if cand.OpType == compute.OpTypeBroadcastInDim && len(cand.Inputs) == 1 {
		if cand.Shape.Rank() != 4 || cand.Shape.Dimensions[3] != cOut {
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
			if dim != cOut || srcAxis >= len(bp.BroadcastAxes) || bp.BroadcastAxes[srcAxis] != 3 {
				return nil, false
			}
			mappedToChan = true
		}
		if !mappedToChan && cOut != 1 {
			return nil, false
		}
		src = bSrc
	} else {
		// Implicit NumPy broadcast in Add: rank 1..4 with last dim == cOut and all leading dims == 1.
		if cand.Shape.IsDynamic() || cand.Shape.Rank() < 1 || cand.Shape.Rank() > 4 || cand.Shape.Size() != cOut {
			return nil, false
		}
		if cand.Shape.Dimensions[cand.Shape.Rank()-1] != cOut {
			return nil, false
		}
		src = cand
	}

	// Unwrap zero-copy Reshapes (e.g. [C_out] -> [1, 1, 1, C_out]) so bias is a direct 1D buffer.
	for src.OpType == compute.OpTypeReshape && len(src.Inputs) == 1 {
		prev := src.Inputs[0]
		if prev.Shape.DType != convShape.DType || prev.Shape.IsDynamic() || prev.Shape.Size() != cOut {
			break
		}
		src = prev
	}
	return src, true
}

// FuseConvBiasAct performs compile-time fusion of 2D NHWC/HWIO ConvGeneral with:
//  1. Channel-broadcast bias Add (Conv + Broadcast(bias)), executed via cuBLASLt Bias epilogue
//     or fused direct 3x3 kernel.
//  2. Trailing FusedActivation (ReLU or GELUApprox), including ReLU training graphs where
//     FusedActivationVJP(x, dy, Relu) is safely rewired to read post-ReLU y = node.
//  3. Equal-shaped residual Add (Conv[+Bias] + residual).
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
		if !IsFusedFloatDType(node.Shape.DType) || node.Shape.Rank() != 4 {
			continue
		}
		a, b := node.Inputs[0], node.Inputs[1]
		var convNode, biasNode *Node
		if state.Live[a.ID] && useCount[a.ID] == 1 && !state.IsOutput[a.ID] && is2DNHWCForwardConvNode(a) {
			p := a.Data.(ConvGeneralParams)
			if !p.HasBias && p.Activation == compute.ActivationNone {
				if src, ok := extractNHWCChannelBias(b, a.Shape); ok {
					convNode, biasNode = a, src
				}
			}
		}
		if convNode == nil && state.Live[b.ID] && useCount[b.ID] == 1 && !state.IsOutput[b.ID] && is2DNHWCForwardConvNode(b) {
			p := b.Data.(ConvGeneralParams)
			if !p.HasBias && p.Activation == compute.ActivationNone {
				if src, ok := extractNHWCChannelBias(a, b.Shape); ok {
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

	// 2. Fuse ConvGeneral[+Bias] + FusedActivation(ReLU | GELUApprox).
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeFusedActivation || len(node.Inputs) != 1 {
			continue
		}
		act := node.Data.(FusedActivationParams).Cfg.Type
		if act != compute.ActivationRelu && act != compute.ActivationGeluApproximate {
			continue
		}
		convNode := node.Inputs[0]
		if !state.Live[convNode.ID] || state.IsOutput[convNode.ID] || !is2DNHWCForwardConvNode(convNode) {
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
		node.OpType = compute.OpTypeConvGeneral
		node.Inputs = convNode.Inputs
		node.Data = p
		state.Live[convNode.ID] = false
		modified = true
	}

	if modified {
		state.PruneDead(g)
		useCount = state.CountUses(g)
	}

	// 3. Fuse ConvGeneral[+Bias] + equal-shaped residual Add (e.g., U-Net / ResNet residual blocks).
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeAdd || len(node.Inputs) != 2 {
			continue
		}
		if !IsFusedFloatDType(node.Shape.DType) || node.Shape.Rank() != 4 {
			continue
		}
		a, b := node.Inputs[0], node.Inputs[1]
		var convNode, resNode *Node
		if state.Live[a.ID] && useCount[a.ID] == 1 && !state.IsOutput[a.ID] && is2DNHWCForwardConvNode(a) {
			p := a.Data.(ConvGeneralParams)
			if !p.HasResidual && p.Activation == compute.ActivationNone && a != b && ShapesMatchForBinaryFusion(a.Shape, b.Shape) {
				convNode, resNode = a, b
			}
		}
		if convNode == nil && state.Live[b.ID] && useCount[b.ID] == 1 && !state.IsOutput[b.ID] && is2DNHWCForwardConvNode(b) {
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
		modified = true
	}

	return modified
}
