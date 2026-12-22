// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
)

func init() {
	Register(105, &ScalarCSE{})
}

// ScalarCSE deduplicates identical pure scalar / size-1 constant and arithmetic
// expressions across a compiled function (e.g., per-layer KV-cache index calculations
// such as `pos + 1`, `min(pos + 1, cacheLen)`, `pos % windowSize`, and `BroadcastInDim`
// repeated across all transformer layers). Eliminating duplicate scalar ops both removes
// redundant GPU kernel launches and exposes shared `posID`s to downstream passes such as
// FuseAttentionQKVPrep.
type ScalarCSE struct{}

func (*ScalarCSE) Name() string { return "ScalarCSE" }

type scalarCSEKey struct {
	op       compute.OpType
	dtype    dtypes.DType
	rank     uint8
	constLen uint8
	in0      int
	in1      int
	in2      int
	axesPack uint32
	cbytes   [16]byte
}

func isCommutativeScalarOp(op compute.OpType) bool {
	switch op {
	case compute.OpTypeAdd, compute.OpTypeMul, compute.OpTypeMin, compute.OpTypeMax,
		compute.OpTypeEqual, compute.OpTypeNotEqual,
		compute.OpTypeLogicalAnd, compute.OpTypeLogicalOr, compute.OpTypeLogicalXor,
		compute.OpTypeBitwiseAnd, compute.OpTypeBitwiseOr, compute.OpTypeBitwiseXor:
		return true
	default:
		return false
	}
}

func (*ScalarCSE) Apply(g *Graph, state *State) bool {
	n := len(g.Nodes)
	if n < 2 {
		return false
	}

	captured := make([]bool, n)
	for id, node := range g.Nodes {
		if !state.Live[id] {
			continue
		}
		if node.IsCaptured {
			captured[id] = true
		}
		for _, capList := range node.ClosureCaptures {
			for _, cn := range capList {
				captured[cn.ID] = true
			}
		}
	}

	alias := make([]*Node, n)
	for i, node := range g.Nodes {
		alias[i] = node
	}

	seen := make(map[scalarCSEKey]*Node, 64)
	modified := false

	for id, node := range g.Nodes {
		if !state.Live[id] {
			continue
		}
		for j, in := range node.Inputs {
			if target := alias[in.ID]; target != in {
				node.Inputs[j] = target
				modified = true
			}
		}
		if node.ParentNode != nil || node.IsMultiOutput || !node.Shape.Ok() || node.Shape.IsDynamic() || node.Shape.Size() != 1 {
			continue
		}
		rank := node.Shape.Rank()
		if rank > 255 {
			continue
		}

		var key scalarCSEKey
		key.op = node.OpType
		key.dtype = node.Shape.DType
		key.rank = uint8(rank)
		key.in0, key.in1, key.in2 = -1, -1, -1
		eligible := false

		switch node.OpType {
		case compute.OpTypeConstant:
			if len(node.ConstBytes) > 0 && len(node.ConstBytes) <= len(key.cbytes) {
				key.constLen = uint8(len(node.ConstBytes))
				copy(key.cbytes[:], node.ConstBytes)
				eligible = true
			}
		case compute.OpTypeNeg, compute.OpTypeAbs, compute.OpTypeLogicalNot, compute.OpTypeBitwiseNot,
			compute.OpTypeSign, compute.OpTypeFloor, compute.OpTypeCeil, compute.OpTypeRound,
			compute.OpTypeConvertDType, compute.OpTypeReshape:
			if len(node.Inputs) == 1 {
				key.in0 = node.Inputs[0].ID
				eligible = true
			}
		case compute.OpTypeBroadcastInDim:
			if len(node.Inputs) == 1 {
				if bp, ok := node.Data.(BroadcastAxesProvider); ok {
					axes := bp.GetBroadcastAxes()
					if len(axes) <= 4 {
						var pack uint32
						for i, ax := range axes {
							pack |= (uint32(ax) & 0xFF) << (uint(i) * 8)
						}
						key.in0 = node.Inputs[0].ID
						key.axesPack = pack
						eligible = true
					}
				}
			}
		case compute.OpTypeAdd, compute.OpTypeSub, compute.OpTypeMul, compute.OpTypeDiv, compute.OpTypeRem,
			compute.OpTypeMin, compute.OpTypeMax,
			compute.OpTypeEqual, compute.OpTypeNotEqual,
			compute.OpTypeGreaterThan, compute.OpTypeGreaterOrEqual,
			compute.OpTypeLessThan, compute.OpTypeLessOrEqual,
			compute.OpTypeLogicalAnd, compute.OpTypeLogicalOr, compute.OpTypeLogicalXor,
			compute.OpTypeBitwiseAnd, compute.OpTypeBitwiseOr, compute.OpTypeBitwiseXor,
			compute.OpTypeShiftLeft, compute.OpTypeShiftRightArithmetic, compute.OpTypeShiftRightLogical:
			if len(node.Inputs) == 2 {
				a, b := node.Inputs[0].ID, node.Inputs[1].ID
				if isCommutativeScalarOp(node.OpType) && a > b {
					a, b = b, a
				}
				key.in0 = a
				key.in1 = b
				eligible = true
			}
		case compute.OpTypeWhere, compute.OpTypeClamp:
			if len(node.Inputs) == 3 {
				key.in0 = node.Inputs[0].ID
				key.in1 = node.Inputs[1].ID
				key.in2 = node.Inputs[2].ID
				eligible = true
			}
		}

		if !eligible {
			continue
		}
		if canon, ok := seen[key]; ok {
			if !captured[id] {
				alias[id] = canon
				if !state.IsOutput[id] {
					state.Live[id] = false
					modified = true
				}
			}
		} else {
			seen[key] = node
		}
	}

	return modified
}
