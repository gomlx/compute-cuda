// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"encoding/binary"
	"math"
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
)

func init() {
	// Runs after FuseGather2D (78) and before FuseElementwiseSubgraphs (60).
	Register(76, &FuseReducePostScale{})
}

// FuseReducePostScale folds trailing host-constant scalar Mul/Div into 2D NHWC/NCHW
// ReduceWindow(Sum) and middle-axis [B, Red, C] ReduceSum ops (e.g. Global AveragePool
// Sum * (1/(H*W)) or ReduceSum / (H*W)), eliminating extra scalar Mul/Div launches.
type FuseReducePostScale struct{}

func (*FuseReducePostScale) Name() string { return "FuseReducePostScale" }

func evalHostScalarAsFloat64(n *Node, depth int) (float64, bool) {
	if n == nil || depth > 8 {
		return 0, false
	}
	switch n.OpType {
	case compute.OpTypeConstant:
		if n.Shape.IsDynamic() || n.Shape.Size() != 1 {
			return 0, false
		}
		if v, ok := decodeHostScalarAsFloat64(n.Shape.DType, n.ConstBytes); ok {
			return v, !math.IsNaN(v) && !math.IsInf(v, 0)
		}
		switch n.Shape.DType {
		case dtypes.Int32:
			if len(n.ConstBytes) == 4 {
				return float64(int32(binary.LittleEndian.Uint32(n.ConstBytes))), true
			}
		case dtypes.Int64:
			if len(n.ConstBytes) == 8 {
				return float64(int64(binary.LittleEndian.Uint64(n.ConstBytes))), true
			}
		}
		return 0, false
	case compute.OpTypeReshape, compute.OpTypeIdentity, compute.OpTypeConvertDType,
		compute.OpTypeBroadcastInDim, compute.OpTypeDynamicBroadcastInDim:
		if len(n.Inputs) >= 1 {
			return evalHostScalarAsFloat64(n.Inputs[0], depth+1)
		}
	case compute.OpTypeNeg:
		if len(n.Inputs) == 1 {
			if v, ok := evalHostScalarAsFloat64(n.Inputs[0], depth+1); ok {
				return -v, true
			}
		}
	case compute.OpTypeAdd, compute.OpTypeSub, compute.OpTypeMul, compute.OpTypeDiv:
		if len(n.Inputs) == 2 {
			a, okA := evalHostScalarAsFloat64(n.Inputs[0], depth+1)
			b, okB := evalHostScalarAsFloat64(n.Inputs[1], depth+1)
			if !okA || !okB {
				return 0, false
			}
			var r float64
			switch n.OpType {
			case compute.OpTypeAdd:
				r = a + b
			case compute.OpTypeSub:
				r = a - b
			case compute.OpTypeMul:
				r = a * b
			case compute.OpTypeDiv:
				if b == 0 {
					return 0, false
				}
				r = a / b
			}
			return r, !math.IsNaN(r) && !math.IsInf(r, 0)
		}
	}
	return 0, false
}

func extractHostScalarConstFloat(n *Node) (float64, bool) {
	return evalHostScalarAsFloat64(n, 0)
}

// isMiddleAxisReduceSum reports whether node is a float ReduceSum reducing all middle axes
// [1..rank-2] of a rank >= 3 tensor (static middle product >= 16) leaving [B, C], which
// unconditionally executes via reduce_window_2d_nhwc_global_* in exec_reduce.go.
func isMiddleAxisReduceSum(node *Node) bool {
	if node.OpType != compute.OpTypeReduceSum || len(node.Inputs) != 1 || !IsFusedFloatDType(node.Shape.DType) {
		return false
	}
	inShape := node.Inputs[0].Shape
	inRank := inShape.Rank()
	if inRank < 3 || node.Shape.Rank() != 2 {
		return false
	}
	p, ok := node.Data.(ReduceParams)
	if !ok || p.HasPostScale || len(p.Axes) != inRank-2 {
		return false
	}
	axes := slices.Clone(p.Axes)
	slices.Sort(axes)
	redProd := int64(1)
	for i, ax := range axes {
		if ax != i+1 {
			return false
		}
		dim := inShape.Dimensions[ax]
		if dim <= 0 {
			return false // dynamic middle axis
		}
		redProd *= int64(dim)
	}
	cDim := inShape.Dimensions[inRank-1]
	return redProd >= 16 && redProd <= math.MaxUint32 && cDim > 0 && cDim <= math.MaxUint32
}

func (*FuseReducePostScale) Apply(g *Graph, state *State) bool {
	useCount := state.CountUses(g)
	modified := false

	for step, node := range g.Nodes {
		if !state.Live[step] || (node.OpType != compute.OpTypeMul && node.OpType != compute.OpTypeDiv) ||
			len(node.Inputs) != 2 || !IsFusedFloatDType(node.Shape.DType) {
			continue
		}
		a, b := node.Inputs[0], node.Inputs[1]
		var redNode *Node
		var scale float64
		if node.OpType == compute.OpTypeMul {
			if sc, ok := extractHostScalarConstFloat(b); ok && a != b && a.Shape.Equal(node.Shape) {
				redNode, scale = a, sc
			} else if sc, ok := extractHostScalarConstFloat(a); ok && a != b && b.Shape.Equal(node.Shape) {
				redNode, scale = b, sc
			}
		} else { // Div: redNode / scalar
			if sc, ok := extractHostScalarConstFloat(b); ok && sc != 0 && a != b && a.Shape.Equal(node.Shape) {
				redNode, scale = a, 1.0/sc
			}
		}
		if redNode == nil || math.IsNaN(scale) || math.IsInf(scale, 0) {
			continue
		}
		if !state.Live[redNode.ID] || state.IsOutput[redNode.ID] || redNode.IsCaptured || useCount[redNode.ID] != 1 {
			continue
		}
		if redNode.OpType == compute.OpTypeReduceWindow && len(redNode.Inputs) == 1 {
			m, ok := redNode.Data.(ReduceWindowPostScaleMutator)
			if !ok || !m.CanFuseReduceWindowPostScale(redNode.Inputs[0].Shape, redNode.Shape) {
				continue
			}
			node.OpType = compute.OpTypeReduceWindow
			node.Inputs = redNode.Inputs
			node.Data = m.WithReduceWindowPostScale(scale)
			state.Live[redNode.ID] = false
			modified = true
		} else if isMiddleAxisReduceSum(redNode) {
			p := redNode.Data.(ReduceParams)
			p.HasPostScale = true
			p.PostScale = scale
			node.OpType = compute.OpTypeReduceSum
			node.Inputs = redNode.Inputs
			node.Data = p
			state.Live[redNode.ID] = false
			modified = true
		}
	}

	if modified {
		state.PruneDead(g)
	}
	return modified
}
