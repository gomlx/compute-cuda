// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import "github.com/gomlx/compute"

func init() {
	Register(110, &ElimIdentity{})
}

// ElimIdentity rewires consumers of no-op OpTypeIdentity nodes directly to their
// underlying operands so stray Identity ops (common in exported ONNX models) never
// block downstream epilogue or algebraic fusion passes.
type ElimIdentity struct{}

func (*ElimIdentity) Name() string { return "ElimIdentity" }

func (*ElimIdentity) Apply(g *Graph, state *State) bool {
	n := len(g.Nodes)
	if n == 0 {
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
		if node.OpType == compute.OpTypeIdentity && len(node.Inputs) == 1 &&
			!captured[id] && node.ParentNode == nil && !node.IsMultiOutput {
			alias[id] = node.Inputs[0]
			if !state.IsOutput[id] {
				state.Live[id] = false
				modified = true
			}
		}
	}
	return modified
}
