// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"github.com/gomlx/compute"
)

func init() {
	// Runs after FuseDenseBiasAct (82) and FuseLayerNormResidual (80), and before
	// FuseElementwiseSubgraphs (60) so Mul(scale) + Transpose + Add(residual) collapses into
	// a single 32x32 shared-memory tiled kernel instead of 3 separate launches.
	Register(70, &FuseTransposeEpilogue{})
}

// FuseTransposeEpilogue fuses optional pre-transpose trailing-axis scale multiplication
// (Mul(x, gamma)) and/or post-transpose residual addition (Add(Transpose(...), residual))
// into structurally batched 2D Transpose ops (e.g. NHWC->NCHW, NCHW->NHWC, NLC->NCL, 2D)
// across Float32, Float64, Float16, and BFloat16.
type FuseTransposeEpilogue struct{}

func (*FuseTransposeEpilogue) Name() string { return "FuseTransposeEpilogue" }

// MatchStructuralBatched2DTranspose checks whether perm has the exact block-swap form
// [0..p-1, q..r-1, p..q-1] (0 <= p < q < r), collapsing any shape (static or dynamic)
// into [batch=prod(0..p-1), rows=prod(p..q-1), cols=prod(q..r-1)] -> [batch, cols, rows].
func MatchStructuralBatched2DTranspose(perm []int) (p, q int, ok bool) {
	r := len(perm)
	if r < 2 {
		return 0, 0, false
	}
	p = 0
	for p < r && perm[p] == p {
		p++
	}
	if p >= r-1 {
		return 0, 0, false
	}
	q = perm[p]
	if q <= p || q >= r {
		return 0, 0, false
	}
	colsLen := r - q
	for i := range colsLen {
		if perm[p+i] != q+i {
			return 0, 0, false
		}
	}
	rowsLen := q - p
	for j := range rowsLen {
		if perm[p+colsLen+j] != p+j {
			return 0, 0, false
		}
	}
	return p, q, true
}

func (*FuseTransposeEpilogue) Apply(g *Graph, state *State) bool {
	useCount := state.CountUses(g)
	modified := false

	// 1. Fuse Mul(x, scale[cols]) -> Transpose into Transpose(x, scale) when cols is the
	//    single trailing axis (q == r-1, e.g. NHWC->NCHW, NLC->NCL, NDHWC->NCDHW, 2D [1,0]).
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeTranspose || len(node.Inputs) != 1 || node.IsCaptured {
			continue
		}
		if !IsFusedFloatDType(node.Shape.DType) || node.Shape.IsZeroSize() {
			continue
		}
		tm, ok := node.Data.(TransposeEpilogueMutator)
		if !ok || tm.HasTransposeScale() {
			continue
		}
		perm := tm.GetPermutation()
		_, q, permOK := MatchStructuralBatched2DTranspose(perm)
		if !permOK || q != len(perm)-1 {
			continue
		}
		mulNode := node.Inputs[0]
		if !state.Live[mulNode.ID] || mulNode.OpType != compute.OpTypeMul || len(mulNode.Inputs) != 2 ||
			useCount[mulNode.ID] != 1 || state.IsOutput[mulNode.ID] || mulNode.IsCaptured {
			continue
		}
		if !mulNode.Shape.Equal(node.Inputs[0].Shape) || mulNode.Shape.Rank() != len(perm) {
			continue
		}
		a, b := mulNode.Inputs[0], mulNode.Inputs[1]
		var xNode, scaleNode *Node
		if a.Shape.Equal(mulNode.Shape) {
			if src, sOK := extractChannelBias(b, mulNode.Shape, q); sOK {
				xNode, scaleNode = a, src
			}
		}
		if xNode == nil && b.Shape.Equal(mulNode.Shape) {
			if src, sOK := extractChannelBias(a, mulNode.Shape, q); sOK {
				xNode, scaleNode = b, src
			}
		}
		if xNode == nil || scaleNode == nil || scaleNode == xNode {
			continue
		}
		node.Inputs = []*Node{xNode, scaleNode}
		node.Data = tm.WithTransposeScale(1)
		state.Live[mulNode.ID] = false
		modified = true
	}

	if modified {
		useCount = state.CountUses(g)
	}

	// 2. Fuse Add(Transpose(...), residual) into Transpose(..., residual).
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeAdd || len(node.Inputs) != 2 {
			continue
		}
		if !IsFusedFloatDType(node.Shape.DType) || node.Shape.IsZeroSize() {
			continue
		}
		a, b := node.Inputs[0], node.Inputs[1]
		var tNode, resNode *Node
		var tm TransposeEpilogueMutator

		trySide := func(cand, other *Node) bool {
			if !state.Live[cand.ID] || cand.OpType != compute.OpTypeTranspose ||
				useCount[cand.ID] != 1 || state.IsOutput[cand.ID] || cand.IsCaptured {
				return false
			}
			m, ok := cand.Data.(TransposeEpilogueMutator)
			if !ok || m.HasTransposeResidual() {
				return false
			}
			if _, _, permOK := MatchStructuralBatched2DTranspose(m.GetPermutation()); !permOK {
				return false
			}
			if !cand.Shape.Equal(node.Shape) || !other.Shape.Equal(node.Shape) {
				return false
			}
			// Require matching dimensions on every axis (including named dynamic axes when dynamic).
			if other.Shape.IsDynamic() && !cand.Shape.EqualDimensions(other.Shape) {
				return false
			}
			tNode, resNode, tm = cand, other, m
			return true
		}

		if !trySide(a, b) && !trySide(b, a) {
			continue
		}
		if resNode == tNode {
			continue
		}

		newInputs := make([]*Node, len(tNode.Inputs)+1)
		copy(newInputs, tNode.Inputs)
		newInputs[len(tNode.Inputs)] = resNode
		node.OpType = compute.OpTypeTranspose
		node.Inputs = newInputs
		node.Data = tm.WithTransposeResidual(len(tNode.Inputs))
		state.Live[tNode.ID] = false
		modified = true
	}

	return modified
}
