// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"math"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func init() {
	Register(88, &FuseConvBiasAct{})
}

// isFusibleForwardConvNode reports whether node is a 1D NLC/KIO, 2D NHWC/HWIO, or
// 2D NCHW/OIHW float ConvGeneral with static output channel count eligible for
// bias/residual/activation/clamp epilogue fusion, returning its output channel axis.
func isFusibleForwardConvNode(node *Node) (chanAxis int, ok bool) {
	if node.OpType != compute.OpTypeConvGeneral || !IsFusedFloatDType(node.Shape.DType) {
		return 0, false
	}
	rank := node.Shape.Rank()
	if rank != 3 && rank != 4 {
		return 0, false
	}
	p := node.Data.(ConvGeneralParams)
	if p.BatchGroupCount != 1 {
		return 0, false
	}
	a := p.Axes
	if rank == 4 {
		// 2D NHWC [B, H, W, C] with HWIO, HWOI, or OHWI kernel (standard, depthwise, grouped, or transposed).
		if a.InputBatch == 0 && len(a.InputSpatial) == 2 && a.InputSpatial[0] == 1 && a.InputSpatial[1] == 2 && a.InputChannels == 3 &&
			a.OutputBatch == 0 && len(a.OutputSpatial) == 2 && a.OutputSpatial[0] == 1 && a.OutputSpatial[1] == 2 && a.OutputChannels == 3 &&
			((len(a.KernelSpatial) == 2 && a.KernelSpatial[0] == 0 && a.KernelSpatial[1] == 1 && a.KernelInputChannels == 2 && a.KernelOutputChannels == 3) ||
				(len(a.KernelSpatial) == 2 && a.KernelSpatial[0] == 0 && a.KernelSpatial[1] == 1 && a.KernelOutputChannels == 2 && a.KernelInputChannels == 3) ||
				(a.KernelOutputChannels == 0 && len(a.KernelSpatial) == 2 && a.KernelSpatial[0] == 1 && a.KernelSpatial[1] == 2 && a.KernelInputChannels == 3)) {
			if node.Shape.Dimensions[3] <= 0 {
				return 0, false
			}
			return 3, true
		}
		// 2D NCHW [B, C, H, W] with OIHW kernel (standard, 1x1, depthwise, grouped, or transposed).
		if a.InputBatch == 0 && a.InputChannels == 1 && len(a.InputSpatial) == 2 && a.InputSpatial[0] == 2 && a.InputSpatial[1] == 3 &&
			a.OutputBatch == 0 && a.OutputChannels == 1 && len(a.OutputSpatial) == 2 && a.OutputSpatial[0] == 2 && a.OutputSpatial[1] == 3 &&
			a.KernelOutputChannels == 0 && a.KernelInputChannels == 1 && len(a.KernelSpatial) == 2 && a.KernelSpatial[0] == 2 && a.KernelSpatial[1] == 3 {
			if node.Shape.Dimensions[1] <= 0 {
				return 0, false
			}
			return 1, true
		}
		return 0, false
	}
	// Rank == 3: 1D NLC [B, T, C] with [K, C_in/groups, C_out] kernel (standard, transposed, or depthwise).
	cOut := node.Shape.Dimensions[2]
	if cOut <= 0 || (p.ChannelGroupCount != 1 && p.ChannelGroupCount != cOut) {
		return 0, false
	}
	if a.InputBatch == 0 && len(a.InputSpatial) == 1 && a.InputSpatial[0] == 1 && a.InputChannels == 2 &&
		a.OutputBatch == 0 && len(a.OutputSpatial) == 1 && a.OutputSpatial[0] == 1 && a.OutputChannels == 2 &&
		len(a.KernelSpatial) == 1 && a.KernelSpatial[0] == 0 && a.KernelInputChannels == 1 && a.KernelOutputChannels == 2 {
		return 2, true
	}
	return 0, false
}

// extractChannelBias recognizes a channel bias feeding Add(conv, biasOperand) for a
// 3D NLC (chanAxis=2), 4D NHWC (chanAxis=3), or 4D NCHW (chanAxis=1) tensor — either
// via implicit NumPy broadcasting (e.g. [C_out], [1, C_out, 1, 1], [C_out, 1, 1]) or
// via explicit BroadcastInDim / DynamicBroadcastInDim — and returns the underlying
// contiguous size-C_out bias tensor node (unwrapping zero-copy Reshapes).
func extractChannelBias(cand *Node, convShape shapes.Shape, chanAxis int) (*Node, bool) {
	rank := convShape.Rank()
	cOut := convShape.Dimensions[chanAxis]
	if cOut <= 0 || cand.Shape.DType != convShape.DType {
		return nil, false
	}

	var src *Node
	if (cand.OpType == compute.OpTypeBroadcastInDim || cand.OpType == compute.OpTypeDynamicBroadcastInDim) && len(cand.Inputs) >= 1 {
		if cand.Shape.Rank() != rank || cand.Shape.Dimensions[chanAxis] != cOut {
			return nil, false
		}
		bp, okBP := cand.Data.(BroadcastAxesProvider)
		if !okBP {
			return nil, false
		}
		bAxes := bp.GetBroadcastAxes()
		bSrc := cand.Inputs[0]
		if bSrc.Shape.DType != convShape.DType || bSrc.Shape.IsDynamic() || bSrc.Shape.Size() != cOut {
			return nil, false
		}
		mappedToChan := false
		for srcAxis, dim := range bSrc.Shape.Dimensions {
			if dim == 1 {
				continue
			}
			if dim != cOut || srcAxis >= len(bAxes) || bAxes[srcAxis] != chanAxis {
				return nil, false
			}
			mappedToChan = true
		}
		if !mappedToChan && cOut != 1 {
			return nil, false
		}
		src = bSrc
	} else {
		// Implicit NumPy broadcast in Add: cand is right-aligned with convShape.
		candRank := cand.Shape.Rank()
		if cand.Shape.IsDynamic() || candRank < 1 || candRank > rank || cand.Shape.Size() != cOut {
			return nil, false
		}
		candChanAxis := chanAxis - (rank - candRank)
		if candChanAxis < 0 || cand.Shape.Dimensions[candChanAxis] != cOut {
			return nil, false
		}
		src = cand
	}

	// Unwrap zero-copy Reshapes (e.g. [C_out] -> [1, C_out, 1, 1]) so bias is a direct 1D buffer.
	for src.OpType == compute.OpTypeReshape && len(src.Inputs) == 1 {
		prev := src.Inputs[0]
		if prev.Shape.DType != convShape.DType || prev.Shape.IsDynamic() || prev.Shape.Size() != cOut {
			break
		}
		src = prev
	}
	return src, true
}

// extractScalarOperand unwraps zero-copy Reshapes / Broadcasts on a Clamp bound
// operand and returns the underlying 1-element device node of dtype dt (supporting
// both compile-time Constants and runtime Parameters such as ONNX opset 11+ Clip).
func extractScalarOperand(cand *Node, dt dtypes.DType) (*Node, bool) {
	n := cand
	for range 4 {
		if n == nil || n.Shape.DType != dt {
			return nil, false
		}
		if !n.Shape.IsDynamic() && n.Shape.Size() == 1 {
			for (n.OpType == compute.OpTypeReshape || n.OpType == compute.OpTypeIdentity) && len(n.Inputs) == 1 {
				prev := n.Inputs[0]
				if prev.Shape.DType != dt || prev.Shape.IsDynamic() || prev.Shape.Size() != 1 {
					break
				}
				n = prev
			}
			return n, true
		}
		switch n.OpType {
		case compute.OpTypeBroadcastInDim, compute.OpTypeDynamicBroadcastInDim,
			compute.OpTypeReshape, compute.OpTypeDynamicReshape, compute.OpTypeIdentity:
			if len(n.Inputs) < 1 {
				return nil, false
			}
			n = n.Inputs[0]
		default:
			return nil, false
		}
	}
	return nil, false
}

func isFusibleConvActivation(cfg compute.ActivationConfig) bool {
	switch cfg.Type {
	case compute.ActivationRelu,
		compute.ActivationSigmoid,
		compute.ActivationHardSigmoid,
		compute.ActivationLeakyRelu,
		compute.ActivationSelu,
		compute.ActivationSilu,
		compute.ActivationHardSwish,
		compute.ActivationTanh,
		compute.ActivationGelu,
		compute.ActivationGeluApproximate,
		compute.ActivationRelu2:
		return true
	case compute.ActivationSoftplus:
		return cfg.EffectiveBeta() == 1.0
	default:
		return false
	}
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
	if !state.Live[x.ID] || state.IsOutput[x.ID] || x.IsCaptured {
		return nil, nil, nil, 0, false
	}
	if _, ok := isFusibleForwardConvNode(x); !ok {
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

// matchDecomposedHardSigmoid checks if clampNode computes HardSigmoid(x, alpha, beta=0.5):
//
//	Clamp(0, Add(Mul(x, alpha), 0.5), 1)
//
// (as emitted by GoMLX activation.HardSigmoidWith for custom alpha such as PyTorch/Paddle 1/6)
// where x is a live eligible ConvGeneral node whose only consumer is this pattern.
func matchDecomposedHardSigmoid(clampNode *Node, state *State, useCount []int) (convNode, mulNode, addNode *Node, alpha float64, ok bool) {
	if clampNode.OpType != compute.OpTypeClamp || len(clampNode.Inputs) != 3 {
		return nil, nil, nil, 0, false
	}
	loVal, okLo := extractHostFloatScalar(clampNode.Inputs[0])
	hiVal, okHi := extractHostFloatScalar(clampNode.Inputs[2])
	if !okLo || !okHi || loVal != 0.0 || hiVal != 1.0 {
		return nil, nil, nil, 0, false
	}
	add := clampNode.Inputs[1]
	if !state.Live[add.ID] || state.IsOutput[add.ID] || add.IsCaptured || useCount[add.ID] != 1 {
		return nil, nil, nil, 0, false
	}
	if add.OpType != compute.OpTypeAdd || len(add.Inputs) != 2 || !ShapesMatchForBinaryFusion(clampNode.Shape, add.Shape) {
		return nil, nil, nil, 0, false
	}
	var mul *Node
	var betaVal float64
	if b, okB := extractHostFloatScalar(add.Inputs[1]); okB && b == 0.5 {
		mul, betaVal = add.Inputs[0], b
	} else if b, okB := extractHostFloatScalar(add.Inputs[0]); okB && b == 0.5 {
		mul, betaVal = add.Inputs[1], b
	} else {
		return nil, nil, nil, 0, false
	}
	_ = betaVal
	if !state.Live[mul.ID] || state.IsOutput[mul.ID] || mul.IsCaptured || useCount[mul.ID] != 1 {
		return nil, nil, nil, 0, false
	}
	if mul.OpType != compute.OpTypeMul || len(mul.Inputs) != 2 || !ShapesMatchForBinaryFusion(add.Shape, mul.Shape) {
		return nil, nil, nil, 0, false
	}
	var conv *Node
	var alphaVal float64
	if a, okA := extractHostFloatScalar(mul.Inputs[1]); okA {
		conv, alphaVal = mul.Inputs[0], a
	} else if a, okA := extractHostFloatScalar(mul.Inputs[0]); okA {
		conv, alphaVal = mul.Inputs[1], a
	} else {
		return nil, nil, nil, 0, false
	}
	if alphaVal == 0.0 || math.IsNaN(alphaVal) || math.IsInf(alphaVal, 0) {
		return nil, nil, nil, 0, false
	}
	if !state.Live[conv.ID] || state.IsOutput[conv.ID] || conv.IsCaptured || useCount[conv.ID] != 1 {
		return nil, nil, nil, 0, false
	}
	if _, okConv := isFusibleForwardConvNode(conv); !okConv || !ShapesMatchForBinaryFusion(mul.Shape, conv.Shape) {
		return nil, nil, nil, 0, false
	}
	p := conv.Data.(ConvGeneralParams)
	if p.Activation != compute.ActivationNone || p.HasClamp {
		return nil, nil, nil, 0, false
	}
	return conv, mul, add, alphaVal, true
}

// FuseConvBiasAct performs compile-time fusion of 1D NLC/KIO, 2D NHWC/HWIO, and
// 2D NCHW/OIHW ConvGeneral with:
//  1. Channel-broadcast bias Add (Conv + Broadcast(bias)).
//  2. Equal-shaped residual Add (Conv[+Bias] + residual).
//  3. Trailing activation (FusedActivation, decomposed LeakyReLU Where(x>=0, x, x*alpha))
//     and/or constant-bound Clamp (e.g. ReLU6 = Clamp(0, x, 6)), including ReLU training
//     graphs where FusedActivationVJP reading pre-ReLU x is safely rewired to post-ReLU y.
type FuseConvBiasAct struct{}

func (*FuseConvBiasAct) Name() string { return "FuseConvBiasAct" }

func (*FuseConvBiasAct) Apply(g *Graph, state *State) bool {
	useCount := state.CountUses(g)
	modified := false

	// 0. Fold half-precision 1D depthwise ConvGeneral sandwiches:
	//    ConvertDType(half->F32) -> Conv1DDepthwise(F32) -> [Reshape/DynamicReshape] -> ConvertDType(F32->half)
	//    into native half-precision 1D depthwise ConvGeneral (which accumulates in FP32 internally),
	//    eliminating 2 ConvertDType launches + halving conv DRAM traffic and letting Step 3 fuse SiLU!
	{
		convConsumers := make([][]*Node, len(g.Nodes))
		for step, node := range g.Nodes {
			if !state.Live[step] {
				continue
			}
			for _, in := range node.Inputs {
				convConsumers[in.ID] = append(convConsumers[in.ID], node)
			}
		}
		halfModified := false
		for step, convNode := range g.Nodes {
			if !state.Live[step] || convNode.OpType != compute.OpTypeConvGeneral || len(convNode.Inputs) != 2 {
				continue
			}
			if useCount[step] != 1 || state.IsOutput[step] || convNode.IsCaptured || len(convConsumers[step]) != 1 {
				continue
			}
			if convNode.Shape.Rank() != 3 || convNode.Shape.DType != dtypes.Float32 {
				continue
			}
			p := convNode.Data.(ConvGeneralParams)
			cOut := convNode.Shape.Dimensions[2]
			if cOut <= 0 || p.BatchGroupCount != 1 || p.ChannelGroupCount != cOut ||
				p.HasBias || p.HasResidual || p.HasClamp || p.Activation != compute.ActivationNone {
				continue
			}
			a := p.Axes
			if a.InputBatch != 0 || len(a.InputSpatial) != 1 || a.InputSpatial[0] != 1 || a.InputChannels != 2 ||
				a.OutputBatch != 0 || len(a.OutputSpatial) != 1 || a.OutputSpatial[0] != 1 || a.OutputChannels != 2 ||
				len(a.KernelSpatial) != 1 || a.KernelSpatial[0] != 0 || a.KernelInputChannels != 1 || a.KernelOutputChannels != 2 {
				continue
			}

			// Input must come from ConvertDType(half -> F32).
			inCast := convNode.Inputs[0]
			if !state.Live[inCast.ID] || inCast.OpType != compute.OpTypeConvertDType || len(inCast.Inputs) != 1 {
				continue
			}
			inSrc := inCast.Inputs[0]
			halfDT := inSrc.Shape.DType
			if halfDT != dtypes.BFloat16 && halfDT != dtypes.Float16 {
				continue
			}

			// Kernel must come from ConvertDType(half -> F32) or single-use Reshape(ConvertDType(half -> F32)).
			kNode := convNode.Inputs[1]
			var kSrc *Node
			var kReshapeToRetype *Node
			var kRawHalf *Node
			if kNode.OpType == compute.OpTypeConvertDType && len(kNode.Inputs) == 1 && kNode.Inputs[0].Shape.DType == halfDT {
				kSrc = kNode.Inputs[0]
			} else if kNode.OpType == compute.OpTypeReshape && len(kNode.Inputs) == 1 &&
				useCount[kNode.ID] == 1 && !state.IsOutput[kNode.ID] && !kNode.IsCaptured &&
				kNode.Inputs[0].OpType == compute.OpTypeConvertDType && len(kNode.Inputs[0].Inputs) == 1 &&
				kNode.Inputs[0].Inputs[0].Shape.DType == halfDT {
				kReshapeToRetype = kNode
				kRawHalf = kNode.Inputs[0].Inputs[0]
				kSrc = kNode
			} else {
				continue
			}

			// Downstream: optional DynamicReshape/Reshape (same dims) -> ConvertDType(F32 -> halfDT).
			cur := convConsumers[step][0]
			var reshapeNode *Node
			if state.Live[cur.ID] && (cur.OpType == compute.OpTypeDynamicReshape || cur.OpType == compute.OpTypeReshape) &&
				useCount[cur.ID] == 1 && !state.IsOutput[cur.ID] && !cur.IsCaptured && len(convConsumers[cur.ID]) == 1 &&
				cur.Shape.Rank() == 3 && cur.Shape.Dimensions[2] == cOut {
				reshapeNode = cur
				cur = convConsumers[cur.ID][0]
			}
			if !state.Live[cur.ID] || cur.OpType != compute.OpTypeConvertDType || len(cur.Inputs) != 1 || cur.IsCaptured {
				continue
			}
			if cur.Shape.DType != halfDT || cur.Shape.Rank() != 3 || cur.Shape.Dimensions[2] != cOut {
				continue
			}
			if inSrc.ID >= cur.ID || kSrc.ID >= cur.ID {
				continue
			}

			if kReshapeToRetype != nil {
				kReshapeToRetype.Shape.DType = halfDT
				kReshapeToRetype.Inputs = []*Node{kRawHalf}
			}
			cur.OpType = compute.OpTypeConvGeneral
			cur.Inputs = []*Node{inSrc, kSrc}
			cur.Data = p
			state.Live[step] = false
			if reshapeNode != nil {
				state.Live[reshapeNode.ID] = false
			}
			halfModified = true
			modified = true
		}
		if halfModified {
			state.PruneDead(g)
			useCount = state.CountUses(g)
		}
	}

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
		if state.Live[a.ID] && useCount[a.ID] == 1 && !state.IsOutput[a.ID] {
			if chanAxis, ok := isFusibleForwardConvNode(a); ok {
				p := a.Data.(ConvGeneralParams)
				if !p.HasBias && !p.HasResidual && p.Activation == compute.ActivationNone && !p.HasClamp {
					if src, ok := extractChannelBias(b, a.Shape, chanAxis); ok {
						convNode, biasNode = a, src
					}
				}
			}
		}
		if convNode == nil && state.Live[b.ID] && useCount[b.ID] == 1 && !state.IsOutput[b.ID] {
			if chanAxis, ok := isFusibleForwardConvNode(b); ok {
				p := b.Data.(ConvGeneralParams)
				if !p.HasBias && !p.HasResidual && p.Activation == compute.ActivationNone && !p.HasClamp {
					if src, ok := extractChannelBias(a, b.Shape, chanAxis); ok {
						convNode, biasNode = b, src
					}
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

	// 2. Fuse ConvGeneral[+Bias] + equal-shaped residual Add (e.g., MobileNet / ResNet / HiFi-GAN / U-Net blocks).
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
		if state.Live[a.ID] && useCount[a.ID] == 1 && !state.IsOutput[a.ID] {
			if _, ok := isFusibleForwardConvNode(a); ok {
				p := a.Data.(ConvGeneralParams)
				if !p.HasResidual && p.Activation == compute.ActivationNone && !p.HasClamp && a != b && ShapesMatchForBinaryFusion(a.Shape, b.Shape) {
					convNode, resNode = a, b
				}
			}
		}
		if convNode == nil && state.Live[b.ID] && useCount[b.ID] == 1 && !state.IsOutput[b.ID] {
			if _, ok := isFusibleForwardConvNode(b); ok {
				p := b.Data.(ConvGeneralParams)
				if !p.HasResidual && p.Activation == compute.ActivationNone && !p.HasClamp && a != b && ShapesMatchForBinaryFusion(b.Shape, a.Shape) {
					convNode, resNode = b, a
				}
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

	// 3. Fuse ConvGeneral[+Bias][+Residual] + Activation and/or constant-bound Clamp (e.g. ReLU6).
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
			if p.Activation != compute.ActivationNone || p.HasClamp {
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

		// 3b. Decomposed HardSigmoid(alpha, beta=0.5): Clamp(0, Add(Mul(conv, alpha), 0.5), 1)
		//     or plain Clamp(scalarMin, conv, scalarMax) (e.g. ReLU6 = Clamp(0, x, 6)).
		if node.OpType == compute.OpTypeClamp && len(node.Inputs) == 3 {
			if convNode, mulNode, addNode, alpha, ok := matchDecomposedHardSigmoid(node, state, useCount); ok {
				p := convNode.Data.(ConvGeneralParams)
				p.Activation = compute.ActivationHardSigmoid
				p.ActivationParam = alpha
				node.OpType = compute.OpTypeConvGeneral
				node.Inputs = convNode.Inputs
				node.Data = p
				state.Live[convNode.ID] = false
				state.Live[mulNode.ID] = false
				state.Live[addNode.ID] = false
				actModified = true
				modified = true
				continue
			}
			convNode := node.Inputs[1]
			if !state.Live[convNode.ID] || state.IsOutput[convNode.ID] || useCount[convNode.ID] != 1 {
				continue
			}
			if _, ok := isFusibleForwardConvNode(convNode); !ok {
				continue
			}
			p := convNode.Data.(ConvGeneralParams)
			if p.HasClamp || !ShapesMatchForBinaryFusion(node.Shape, convNode.Shape) {
				continue
			}
			minSrc, okMin := extractScalarOperand(node.Inputs[0], convNode.Shape.DType)
			maxSrc, okMax := extractScalarOperand(node.Inputs[2], convNode.Shape.DType)
			if !okMin || !okMax || minSrc == convNode || maxSrc == convNode {
				continue
			}
			p.HasClamp = true
			newInputs := make([]*Node, len(convNode.Inputs)+2)
			copy(newInputs, convNode.Inputs)
			newInputs[len(convNode.Inputs)] = minSrc
			newInputs[len(convNode.Inputs)+1] = maxSrc
			node.OpType = compute.OpTypeConvGeneral
			node.Inputs = newInputs
			node.Data = p
			state.Live[convNode.ID] = false
			actModified = true
			modified = true
			continue
		}

		// 3c. FusedActivation (all pointwise activations except SwiGLU / non-unit Softplus).
		if node.OpType != compute.OpTypeFusedActivation || len(node.Inputs) != 1 {
			continue
		}
		actCfg := node.Data.(FusedActivationParams).Cfg
		if !isFusibleConvActivation(actCfg) {
			continue
		}
		act := actCfg.Type
		convNode := node.Inputs[0]
		if !state.Live[convNode.ID] || state.IsOutput[convNode.ID] {
			continue
		}
		if _, ok := isFusibleForwardConvNode(convNode); !ok {
			continue
		}
		p := convNode.Data.(ConvGeneralParams)
		if p.Activation != compute.ActivationNone || p.HasClamp {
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
		} else if act == compute.ActivationHardSigmoid {
			p.ActivationParam = 0.2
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
