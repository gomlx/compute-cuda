// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/shapes"
)

func init() {
	Register(55, &FuseSiblingSlices{})
}

// FusedMultiSliceSpec describes 2+ sibling Slice nodes reading the same static-shape input
// tensor along the same single slice axis (with unit strides and non-contiguous memory layout),
// executed together in chunks of up to ptx.SliceMultiMaxOutputs via `split_multi_b<1|2|4|8|16>`.
//
// Anchored at leadID = OutIDs[0] (the earliest sibling Slice): because src.ID < leadID and
// every consumer/capture of any sibling s_k has ID > s_k >= leadID, executing at OutIDs[0]
// is unconditionally cycle-free and supports partitioned, gapped, or overlapping slices across
// all 15 GoMLX dtypes (1, 2, 4, 8, and 16 byte widths).
type FusedMultiSliceSpec struct {
	SrcID     int
	Axis      int
	OutIDs    []int
	OutShapes []shapes.Shape
	Starts    []int // Starts[Axis] per output
	Limits    []int // Limits[Axis] per output
}

// FuseSiblingSlices merges 2+ non-contiguous sibling Slice nodes sharing (SrcID, sliceAxis)
// into a single FusedMultiSliceSpec (priority 55, after FuseElementwiseSubgraphs).
type FuseSiblingSlices struct{}

func (*FuseSiblingSlices) Name() string { return "FuseSiblingSlices" }

func (*FuseSiblingSlices) Apply(g *Graph, state *State) bool {
	if len(g.Nodes) < 2 {
		return false
	}

	// Skip pure constant-expression Slices so hoistConstExprsLocked evaluates them at Compile() time.
	isConstExpr := ComputeConstExprMask(g, state)

	type sliceGroupKey struct {
		srcID int
		axis  int
	}
	type sliceMember struct {
		id    int
		start int
		limit int
	}
	groups := make(map[sliceGroupKey][]sliceMember)
	var groupOrder []sliceGroupKey

	for step, node := range g.Nodes {
		if !state.Live[step] || node.ParentNode != nil || node.IsCaptured || node.IsMultiOutput {
			continue
		}
		if isConstExpr[step] || node.OpType != compute.OpTypeSlice || len(node.Inputs) != 1 {
			continue
		}
		if _, ok := state.MultiDenseSkipped[step]; ok {
			continue
		}
		if _, ok := state.ElemVMSkipped[step]; ok {
			continue
		}
		if _, ok := state.Conv1DStepSkipped[step]; ok {
			continue
		}
		if _, ok := state.LinearAttnHistSkipped[step]; ok {
			continue
		}
		src := node.Inputs[0]
		if !src.Shape.Ok() || !node.Shape.Ok() || src.Shape.IsDynamic() || node.Shape.IsDynamic() {
			continue
		}
		if src.Shape.IsZeroSize() || node.Shape.IsZeroSize() || src.Shape.Rank() == 0 {
			continue
		}
		elemBytes := node.Shape.DType.Size()
		if elemBytes != 1 && elemBytes != 2 && elemBytes != 4 && elemBytes != 8 && elemBytes != 16 {
			continue
		}
		p := node.Data.(SliceParams)
		// Require unit strides across all axes and a single non-full sliced axis.
		rank := src.Shape.Rank()
		unitStride := true
		sliceAxis := -1
		multiAxis := false
		for d := range rank {
			if p.Strides[d] != 1 {
				unitStride = false
				break
			}
			if p.Starts[d] != 0 || p.Limits[d] != src.Shape.Dimensions[d] {
				if sliceAxis >= 0 {
					multiAxis = true
					break
				}
				sliceAxis = d
			}
		}
		if !unitStride || multiAxis || sliceAxis < 0 {
			continue
		}
		// Never fuse slices that already execute as zero-copy views (0 GPU kernels!).
		if _, isContig := ContiguousSliceByteOffset(src.Shape, node.Shape, p.Starts, p.Limits, p.Strides); isContig {
			continue
		}
		key := sliceGroupKey{srcID: src.ID, axis: sliceAxis}
		if _, exists := groups[key]; !exists {
			groupOrder = append(groupOrder, key)
		}
		groups[key] = append(groups[key], sliceMember{
			id:    step,
			start: p.Starts[sliceAxis],
			limit: p.Limits[sliceAxis],
		})
	}

	changed := false
	for _, key := range groupOrder {
		members := groups[key]
		if len(members) < 2 {
			continue
		}
		leadID := members[0].id
		outIDs := make([]int, len(members))
		outShapes := make([]shapes.Shape, len(members))
		starts := make([]int, len(members))
		limits := make([]int, len(members))
		for i, m := range members {
			outIDs[i] = m.id
			outShapes[i] = g.Nodes[m.id].Shape.Clone()
			starts[i] = m.start
			limits[i] = m.limit
			if i > 0 {
				g.Nodes[m.id].Inputs = nil
				if state.MultiSliceSkipped == nil {
					state.MultiSliceSkipped = make(map[int]int)
				}
				state.MultiSliceSkipped[m.id] = leadID
			}
		}
		if state.FusedMultiSlice == nil {
			state.FusedMultiSlice = make(map[int]FusedMultiSliceSpec)
		}
		state.FusedMultiSlice[leadID] = FusedMultiSliceSpec{
			SrcID:     key.srcID,
			Axis:      key.axis,
			OutIDs:    outIDs,
			OutShapes: outShapes,
			Starts:    starts,
			Limits:    limits,
		}
		changed = true
	}
	return changed
}
