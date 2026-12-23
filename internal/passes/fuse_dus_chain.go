// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
)

func init() {
	// Run just before FuseAttentionQKVPrep (70) so ring-wrapped KV cache scatter chains
	// (sliding-window multi-token updates) can be absorbed directly into FusedQKVPrep.
	Register(71, &FuseDynamicUpdateSliceChain{})
}

// FusedDUSChainSpec describes a chain of ChainLen consecutive single-slice
// DynamicUpdateSlice operations fused onto the chain's tail DynamicUpdateSlice node.
// The tail node's Inputs are rewritten to [baseOperand, src, idx_0, ..., idx_{ChainLen-1}].
type FusedDUSChainSpec struct {
	Axis      int
	SrcOffset int
	ChainLen  int
}

// FuseDynamicUpdateSliceChain collapses chains of L >= 2 DynamicUpdateSlice ops that
// sequentially scatter consecutive 1-element slices of the same source tensor along the
// same axis into a destination tensor (e.g., multi-token sliding-window / ring-buffer
// KV cache updates in speculative verification or chunked decode).
//
// Each fused chunk of up to ptx.DUSChainMaxLen (32) steps runs as a single 128-bit
// vectorized GPU kernel (`dynamic_update_slice_chain_b<1|2|4|8|16>`), eliminating
// L-1 intermediate DynamicUpdateSlice launches and L Slice nodes while preserving
// donated in-place buffer reuse and exact last-write-wins semantics.
type FuseDynamicUpdateSliceChain struct{}

func (*FuseDynamicUpdateSliceChain) Name() string { return "FuseDynamicUpdateSliceChain" }

type dusChainLink struct {
	node    *Node
	src     *Node
	axis    int
	srcPos  int
	idxNode *Node
	idxDT   dtypes.DType
}

func matchDUSChainLink(n *Node, state *State) (dusChainLink, bool) {
	if n == nil || !state.Live[n.ID] || n.OpType != compute.OpTypeDynamicUpdateSlice {
		return dusChainLink{}, false
	}
	if n.ParentNode != nil || n.IsCaptured || n.IsMultiOutput {
		return dusChainLink{}, false
	}
	if _, already := state.FusedDUSChain[n.ID]; already {
		return dusChainLink{}, false
	}
	if !n.Shape.Ok() || n.Shape.IsDynamic() || n.Shape.IsZeroSize() || n.Shape.Rank() < 1 {
		return dusChainLink{}, false
	}
	elemBytes := n.Shape.DType.Size()
	if elemBytes != 1 && elemBytes != 2 && elemBytes != 4 && elemBytes != 8 && elemBytes != 16 {
		return dusChainLink{}, false
	}
	rank := n.Shape.Rank()
	if len(n.Inputs) != 2+rank {
		return dusChainLink{}, false
	}
	op := n.Inputs[0]
	upd := n.Inputs[1]
	if op == nil || upd == nil || op.Shape.IsDynamic() || upd.Shape.IsDynamic() {
		return dusChainLink{}, false
	}
	if upd.OpType != compute.OpTypeSlice || len(upd.Inputs) != 1 || upd.ParentNode != nil {
		return dusChainLink{}, false
	}
	src := upd.Inputs[0]
	if src == nil || !src.Shape.Ok() || src.Shape.IsDynamic() || src.Shape.IsZeroSize() {
		return dusChainLink{}, false
	}
	if src.Shape.Rank() != rank || src.Shape.DType != n.Shape.DType {
		return dusChainLink{}, false
	}
	sp, ok := upd.Data.(SliceParams)
	if !ok || len(sp.Starts) != rank || len(sp.Limits) != rank || len(sp.Strides) != rank {
		return dusChainLink{}, false
	}
	axis := -1
	for d := range rank {
		if sp.Strides[d] != 1 {
			return dusChainLink{}, false
		}
		if sp.Starts[d] == 0 && sp.Limits[d] == src.Shape.Dimensions[d] {
			if src.Shape.Dimensions[d] != n.Shape.Dimensions[d] {
				return dusChainLink{}, false
			}
		} else {
			if axis >= 0 {
				return dusChainLink{}, false
			}
			if sp.Limits[d]-sp.Starts[d] != 1 {
				return dusChainLink{}, false
			}
			axis = d
		}
	}
	if axis < 0 || n.Shape.Dimensions[axis] <= 0 {
		return dusChainLink{}, false
	}
	idxNode := n.Inputs[2+axis]
	if idxNode == nil || !idxNode.Shape.Ok() || idxNode.Shape.Rank() != 0 || !idxNode.Shape.DType.IsInt() {
		return dusChainLink{}, false
	}
	return dusChainLink{
		node:    n,
		src:     src,
		axis:    axis,
		srcPos:  sp.Starts[axis],
		idxNode: idxNode,
		idxDT:   idxNode.Shape.DType,
	}, true
}

func (*FuseDynamicUpdateSliceChain) Apply(g *Graph, state *State) bool {
	if len(g.Nodes) < 2 {
		return false
	}

	// Count live consumers of each node so we only absorb intermediate DUS nodes that
	// have exactly one consumer (the next DUS in the chain) and are not graph outputs.
	useCount := make([]int, len(g.Nodes))
	for step, node := range g.Nodes {
		if !state.Live[step] || node == nil {
			continue
		}
		for _, in := range node.Inputs {
			if in != nil {
				useCount[in.ID]++
			}
		}
	}

	// Identify every valid single-slice DUS link and track which links are strictly
	// interior (consumed as Inputs[0] of a compatible successor link).
	links := make([]dusChainLink, len(g.Nodes))
	isLink := make([]bool, len(g.Nodes))
	hasCompatibleNext := make([]bool, len(g.Nodes))

	for step, node := range g.Nodes {
		if lk, ok := matchDUSChainLink(node, state); ok {
			links[step] = lk
			isLink[step] = true
		}
	}
	for step := range g.Nodes {
		if !isLink[step] {
			continue
		}
		cur := links[step]
		prev := cur.node.Inputs[0]
		if prev != nil && isLink[prev.ID] &&
			useCount[prev.ID] == 1 && !state.IsOutput[prev.ID] && !prev.IsCaptured {
			plk := links[prev.ID]
			if plk.src.ID == cur.src.ID && plk.axis == cur.axis &&
				plk.idxDT == cur.idxDT && plk.srcPos+1 == cur.srcPos {
				hasCompatibleNext[prev.ID] = true
			}
		}
	}

	changed := false
	for step := range g.Nodes {
		if !isLink[step] || hasCompatibleNext[step] {
			continue
		}
		// Walk backwards from chain tail to head.
		var rev []dusChainLink
		cur := links[step]
		rev = append(rev, cur)
		for {
			prev := cur.node.Inputs[0]
			if prev == nil || !isLink[prev.ID] || !hasCompatibleNext[prev.ID] {
				break
			}
			plk := links[prev.ID]
			if plk.src.ID != cur.src.ID || plk.axis != cur.axis ||
				plk.idxDT != cur.idxDT || plk.srcPos+1 != cur.srcPos {
				break
			}
			rev = append(rev, plk)
			cur = plk
		}
		if len(rev) < 2 {
			continue
		}

		// Reverse to forward execution order: chain[0] .. chain[L-1].
		L := len(rev)
		chain := make([]dusChainLink, L)
		for i := range L {
			chain[i] = rev[L-1-i]
		}

		// Chunk into fused segments of up to ptx.DUSChainMaxLen (32).
		for lo := 0; lo < L; {
			hi := lo + ptx.DUSChainMaxLen
			if hi > L {
				hi = L
			}
			// Avoid leaving a trailing length-1 chunk when we can split evenly (e.g. 33 -> 31 + 2).
			if L-hi == 1 && hi-lo > 2 {
				hi--
			}
			seg := chain[lo:hi]
			k := len(seg)
			if k >= 2 {
				baseOperand := seg[0].node.Inputs[0]
				tail := seg[k-1].node
				newInputs := make([]*Node, 2+k)
				newInputs[0] = baseOperand
				newInputs[1] = seg[0].src
				for j := range k {
					newInputs[2+j] = seg[j].idxNode
				}
				tail.Inputs = newInputs
				for j := 0; j < k-1; j++ {
					seg[j].node.Inputs = nil
				}
				if state.FusedDUSChain == nil {
					state.FusedDUSChain = make(map[int]FusedDUSChainSpec)
				}
				state.FusedDUSChain[tail.ID] = FusedDUSChainSpec{
					Axis:      seg[0].axis,
					SrcOffset: seg[0].srcPos,
					ChainLen:  k,
				}
				changed = true
			}
			lo = hi
		}
	}
	return changed
}
