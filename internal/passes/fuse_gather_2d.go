// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"github.com/gomlx/compute"
)

func init() {
	// Runs after FuseLayerNormResidual (80) and before FuseElementwiseSubgraphs (60).
	Register(78, &FuseGather2D{})
}

// FuseGather2D fuses consecutive rank-preserving single-axis Gather operations on adjacent
// axes (e.g. ONNX Resize nearest-neighbor H-gather followed by W-gather) into a single
// 2D gather launch, eliminating intermediate tensor materialization and halving bandwidth.
type FuseGather2D struct{}

func (*FuseGather2D) Name() string { return "FuseGather2D" }

func (*FuseGather2D) Apply(g *Graph, state *State) bool {
	useCount := state.CountUses(g)
	modified := false

	for step, g2 := range g.Nodes {
		if !state.Live[step] || g2.OpType != compute.OpTypeGather || len(g2.Inputs) != 2 || g2.IsCaptured {
			continue
		}
		m2, ok2 := g2.Data.(Gather2DMutator)
		if !ok2 {
			continue
		}
		g1 := g2.Inputs[0]
		if g1.OpType != compute.OpTypeGather || !state.Live[g1.ID] || state.IsOutput[g1.ID] || g1.IsCaptured ||
			useCount[g1.ID] != 1 || len(g1.Inputs) != 2 {
			continue
		}
		m1, ok1 := g1.Data.(Gather2DMutator)
		if !ok1 {
			continue
		}
		opNode := g1.Inputs[0]
		idx1Node := g1.Inputs[1]
		idx2Node := g2.Inputs[1]
		if opNode == g1 || idx2Node == g1 {
			continue
		}
		axis1, ok := m1.SingleAxisGatherAxis(opNode.Shape, idx1Node.Shape, g1.Shape)
		if !ok {
			continue
		}
		axis2, ok := m2.SingleAxisGatherAxis(g1.Shape, idx2Node.Shape, g2.Shape)
		if !ok || axis2 != axis1+1 {
			continue
		}
		g2.Inputs = []*Node{opNode, idx1Node, idx2Node}
		g2.Data = m2.WithFusedGather2D(axis1, axis2)
		state.Live[g1.ID] = false
		modified = true
	}

	if modified {
		state.PruneDead(g)
	}
	return modified
}
