// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
)

func init() {
	Register(100, &ScalarBroadcastFold{})
}

// ScalarBroadcastFold bypasses BroadcastInDim nodes whose source is a size-1 scalar
// when feeding a standard float binary op, allowing binary_scalar[_vec] to execute directly
// without materializing the broadcasted tensor.
type ScalarBroadcastFold struct{}

func (*ScalarBroadcastFold) Name() string { return "ScalarBroadcastFold" }

func (*ScalarBroadcastFold) Apply(g *Graph, state *State) bool {
	modified := false
	for step, node := range g.Nodes {
		if !state.Live[step] || len(node.Inputs) != 2 {
			continue
		}
		switch node.OpType {
		case compute.OpTypeAdd, compute.OpTypeSub, compute.OpTypeMul, compute.OpTypeDiv,
			compute.OpTypeMax, compute.OpTypeMin:
		default:
			continue
		}
		dt := node.Shape.DType
		if dt != dtypes.Float32 && dt != dtypes.Float16 && dt != dtypes.BFloat16 {
			continue
		}
		for i, in := range node.Inputs {
			if (in.OpType != compute.OpTypeBroadcastInDim && in.OpType != compute.OpTypeDynamicBroadcastInDim) || len(in.Inputs) < 1 {
				continue
			}
			src := in.Inputs[0]
			if !src.Shape.IsDynamic() && src.Shape.Size() == 1 && src.Shape.DType == dt {
				// Avoid folding both inputs to scalars (would shrink output shape).
				other := node.Inputs[1-i]
				if ShapesMatchForBinaryFusion(other.Shape, node.Shape) {
					node.Inputs[i] = src
					modified = true
				}
			}
		}
	}
	return modified
}
