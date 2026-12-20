// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

// optimizeControlFlow runs compile-time control-flow optimizations across all functions
// in b (innermost closures first) before per-function lowering:
//  1. Pure small static-shape If -> branchless Where (eliminating mid-loop host syncs
//     and enabling CUDA Graph capture of loop bodies).
//  2. While pass-through state elimination (body.outputs[i] == body.params[i]).
//  3. While loop-invariant code motion (hoisting pure invariant subgraphs out of body
//     into the parent function so they run once and can be constant-hoisted at compile time).
func optimizeControlFlow(b *Builder) {
	if b == nil || len(b.functions) <= 1 {
		return
	}

	// Count references to each function/closure so we never mutate a shared closure.
	closureRefs := make(map[*Function]int, len(b.functions))
	for _, fn := range b.functions {
		if fn == nil || !fn.returned {
			continue
		}
		for _, node := range fn.nodes {
			if node == nil || node.parentNode != nil {
				continue
			}
			switch node.opType {
			case compute.OpTypeIf:
				p := node.data.(ifParams)
				closureRefs[p.trueBranch]++
				closureRefs[p.falseBranch]++
			case compute.OpTypeWhile:
				p := node.data.(whileParams)
				closureRefs[p.cond]++
				closureRefs[p.body]++
			case compute.OpTypeSort:
				p := node.data.(sortParams)
				closureRefs[p.comparator]++
			case compute.OpTypeCall:
				p := node.data.(callParams)
				closureRefs[p.target]++
			}
		}
	}

	// Process innermost closures first so hoisted ops from nested loops propagate outward.
	for fi := len(b.functions) - 1; fi >= 0; fi-- {
		fn := b.functions[fi]
		if fn == nil || !fn.returned {
			continue
		}
		lowerSimpleIfsInFunction(b, fn, closureRefs)
		optimizeWhileLoopsInFunction(b, fn, closureRefs)
	}
}

func renumberNodes(fn *Function) {
	for i, n := range fn.nodes {
		n.id = i
		n.fn = fn
	}
}

func replaceNodesInFunction(b *Builder, fn *Function, repl map[*irNode]*irNode) {
	if len(repl) == 0 {
		return
	}
	resolve := func(n *irNode) *irNode {
		for {
			next, ok := repl[n]
			if !ok || next == n {
				return n
			}
			n = next
		}
	}
	for _, node := range fn.nodes {
		for j, in := range node.inputs {
			if r := resolve(in); r != in {
				node.inputs[j] = r
			}
		}
		for c, capList := range node.closureCaptures {
			for k, cn := range capList {
				if r := resolve(cn); r != cn {
					node.closureCaptures[c][k] = r
				}
			}
		}
	}
	for i, out := range fn.outputs {
		if r := resolve(out); r != out {
			fn.outputs[i] = r
		}
	}
	for _, child := range b.functions {
		if child == nil || child.parent != fn {
			continue
		}
		for k, cp := range child.capturedParents {
			if r := resolve(cp); r != cp {
				child.capturedParents[k] = r
			}
		}
	}
}

func removeNodesFromFunction(fn *Function, remove map[*irNode]bool) {
	if len(remove) == 0 {
		return
	}
	kept := make([]*irNode, 0, len(fn.nodes)-len(remove))
	for _, n := range fn.nodes {
		if !remove[n] {
			kept = append(kept, n)
		}
	}
	fn.nodes = kept
	renumberNodes(fn)
}

func isNodeReferencedInFn(b *Builder, fn *Function, target *irNode, skipOutputIdx int) bool {
	for _, node := range fn.nodes {
		if node == target {
			continue
		}
		if slices.Contains(node.inputs, target) {
			return true
		}
		for _, capList := range node.closureCaptures {
			if slices.Contains(capList, target) {
				return true
			}
		}
	}
	for i, out := range fn.outputs {
		if i != skipOutputIdx && out == target {
			return true
		}
	}
	for _, child := range b.functions {
		if child != nil && child.parent == fn && slices.Contains(child.capturedParents, target) {
			return true
		}
	}
	return false
}

// getOrPrependCapture returns the local capture proxy in childFn for parentNode,
// prepending a new proxy node at the start of childFn.nodes so topological order is preserved.
func getOrPrependCapture(childFn *Function, parentNode *irNode) *irNode {
	for i, existing := range childFn.capturedParents {
		if existing == parentNode {
			return childFn.capturedLocals[i]
		}
	}
	capIdx := len(childFn.capturedParents)
	proxy := &irNode{
		fn:         childFn,
		opType:     compute.OpTypeInvalid,
		shape:      parentNode.shape.Clone(),
		isCaptured: true,
		captureIdx: capIdx,
	}
	childFn.capturedParents = append(childFn.capturedParents, parentNode)
	childFn.capturedLocals = append(childFn.capturedLocals, proxy)
	// Prepend so captureIdx proxies always precede all consumers in childFn.nodes.
	childFn.nodes = append([]*irNode{proxy}, childFn.nodes...)
	renumberNodes(childFn)
	return proxy
}

// compactUnusedCaptures removes capture proxies in childFn that are no longer referenced,
// re-indexing captureIdx and returning the updated capturedParents slice.
func compactUnusedCaptures(b *Builder, childFn *Function) []*irNode {
	if len(childFn.capturedLocals) == 0 {
		return nil
	}
	used := make([]bool, len(childFn.capturedLocals))
	anyUnused := false
	for i, local := range childFn.capturedLocals {
		if isNodeReferencedInFn(b, childFn, local, -1) {
			used[i] = true
		} else {
			anyUnused = true
		}
	}
	if !anyUnused {
		return childFn.capturedParents
	}
	newParents := make([]*irNode, 0, len(childFn.capturedParents))
	newLocals := make([]*irNode, 0, len(childFn.capturedLocals))
	removed := make(map[*irNode]bool)
	for i, local := range childFn.capturedLocals {
		if !used[i] {
			removed[local] = true
			continue
		}
		local.captureIdx = len(newLocals)
		newParents = append(newParents, childFn.capturedParents[i])
		newLocals = append(newLocals, local)
	}
	childFn.capturedParents = newParents
	childFn.capturedLocals = newLocals
	removeNodesFromFunction(childFn, removed)
	return childFn.capturedParents
}

func cloneIRNodeIntoFn(orig *irNode, targetFn *Function, newInputs []*irNode) *irNode {
	cp := *orig
	cp.id = -1
	cp.fn = targetFn
	cp.shape = orig.shape.Clone()
	cp.inputs = newInputs
	cp.closureCaptures = nil
	cp.isCaptured = false
	cp.captureIdx = 0
	cp.paramIdx = 0
	cp.isMultiOutput = false
	cp.multiOutputs = nil
	cp.parentNode = nil
	cp.outputIdx = 0
	cp.annotations = slices.Clone(orig.annotations)
	if orig.opType == compute.OpTypeConstant {
		if orig.constBytes != nil {
			cp.constBytes = slices.Clone(orig.constBytes)
		}
		if orig.constBuf != nil {
			if aliased, err := orig.constBuf.aliasWithShapeLocked(orig.shape); err == nil {
				cp.constBuf = aliased
			}
		}
	}
	return &cp
}

func insertNodesBefore(fn *Function, target *irNode, toInsert []*irNode) {
	if len(toInsert) == 0 {
		return
	}
	pos := slices.Index(fn.nodes, target)
	if pos < 0 {
		fn.nodes = append(fn.nodes, toInsert...)
	} else {
		newNodes := make([]*irNode, 0, len(fn.nodes)+len(toInsert))
		newNodes = append(newNodes, fn.nodes[:pos]...)
		newNodes = append(newNodes, toInsert...)
		newNodes = append(newNodes, fn.nodes[pos:]...)
		fn.nodes = newNodes
	}
	renumberNodes(fn)
}

func isNonZeroScalarIntConst(n *irNode) bool {
	if n == nil || n.opType != compute.OpTypeConstant || !n.shape.IsScalar() || !n.shape.DType.IsInt() {
		return false
	}
	if len(n.constBytes) >= n.shape.DType.Size() {
		if v, ok := decodeScalarIntBytes(n.shape, n.constBytes); ok && v != 0 {
			return true
		}
	}
	if n.sharedConst != nil && n.sharedConst.hasScalarInt && n.sharedConst.scalarIntVal != 0 {
		return true
	}
	if n.constBuf != nil && n.constBuf.hasHostScalarInt && n.constBuf.hostScalarInt != 0 {
		return true
	}
	return false
}

// isPureNonTrappingOp reports whether node is safe to execute speculatively or hoist
// out of a loop without side effects, traps, or dynamic-shape host-sync dependencies.
func isPureNonTrappingOp(node *irNode) bool {
	if node == nil || node.isMultiOutput || node.parentNode != nil {
		return false
	}
	switch node.opType {
	case compute.OpTypeParameter,
		compute.OpTypeInvalid,
		compute.OpTypeCall,
		compute.OpTypeIf,
		compute.OpTypeWhile,
		compute.OpTypeSort,
		compute.OpTypeNonZero,
		compute.OpTypeRNGBitGenerator,
		compute.OpTypeScatterSum,
		compute.OpTypeScatterMax,
		compute.OpTypeScatterMin,
		compute.OpTypeDynamicReshape,
		compute.OpTypeDynamicBroadcastInDim,
		compute.OpTypeDynamicIota,
		compute.OpTypeDynamicPad,
		compute.OpTypeOptimizationBarrier,
		compute.OpTypeSchedulingBarrier:
		return false
	case compute.OpTypeDiv, compute.OpTypeRem:
		if node.shape.DType.IsInt() {
			return len(node.inputs) == 2 && isNonZeroScalarIntConst(node.inputs[1])
		}
		return true
	default:
		return true
	}
}

func computeLiveMaskInFn(fn *Function) []bool {
	live := make([]bool, len(fn.nodes))
	queue := make([]int, 0, len(fn.outputs))
	mark := func(n *irNode) {
		if n != nil && n.id >= 0 && n.id < len(live) && !live[n.id] {
			live[n.id] = true
			queue = append(queue, n.id)
		}
	}
	for _, out := range fn.outputs {
		mark(out)
	}
	for len(queue) > 0 {
		id := queue[len(queue)-1]
		queue = queue[:len(queue)-1]
		node := fn.nodes[id]
		if node.parentNode != nil {
			mark(node.parentNode)
		}
		for _, in := range node.inputs {
			mark(in)
		}
		for _, capList := range node.closureCaptures {
			for _, cn := range capList {
				mark(cn)
			}
		}
	}
	return live
}

const (
	maxSimpleIfBranchOps  = 16
	maxSimpleIfOutputSize = 256
)

func canInlineSimpleIfBranch(branch *Function) ([]bool, bool) {
	if branch == nil || !branch.returned || len(branch.params) != 0 || len(branch.outputs) == 0 {
		return nil, false
	}
	renumberNodes(branch)
	live := computeLiveMaskInFn(branch)
	computeOps := 0
	for id, node := range branch.nodes {
		if !live[id] {
			continue
		}
		if node.isCaptured || node.opType == compute.OpTypeConstant {
			continue
		}
		if node.shape.IsDynamic() || !isPureNonTrappingOp(node) {
			return nil, false
		}
		if node.shape.Size() > maxSimpleIfOutputSize {
			return nil, false
		}
		switch node.opType {
		case compute.OpTypeReshape, compute.OpTypeBitcast, compute.OpTypeIdentity:
		default:
			computeOps++
			if computeOps > maxSimpleIfBranchOps {
				return nil, false
			}
		}
	}
	for _, out := range branch.outputs {
		if out.shape.IsDynamic() || out.shape.Size() > maxSimpleIfOutputSize {
			return nil, false
		}
	}
	return live, true
}

// lowerSimpleIfsInFunction converts pure, small, static-shape OpTypeIf nodes into
// inline branchless Where ops so mid-loop scalar branches (e.g. Paddle Loop early-exit
// flags) avoid host synchronization and allow CUDA Graph capture of loop bodies.
func lowerSimpleIfsInFunction(b *Builder, fn *Function, closureRefs map[*Function]int) {
	origNodes := slices.Clone(fn.nodes)
	for _, ifNode := range origNodes {
		if ifNode == nil || ifNode.opType != compute.OpTypeIf || ifNode.parentNode != nil || len(ifNode.inputs) != 1 {
			continue
		}
		p := ifNode.data.(ifParams)
		trueFn, falseFn := p.trueBranch, p.falseBranch
		if closureRefs[trueFn] != 1 || closureRefs[falseFn] != 1 {
			continue
		}
		if trueFn.parent != fn || falseFn.parent != fn {
			continue
		}
		if len(ifNode.closureCaptures) < 2 || len(ifNode.multiOutputs) != len(trueFn.outputs) {
			continue
		}
		trueLive, okT := canInlineSimpleIfBranch(trueFn)
		if !okT {
			continue
		}
		falseLive, okF := canInlineSimpleIfBranch(falseFn)
		if !okF {
			continue
		}

		var inserted []*irNode
		inlineBranch := func(branch *Function, live []bool, caps []*irNode) []*irNode {
			mapped := make([]*irNode, len(branch.nodes))
			for id, nd := range branch.nodes {
				if !live[id] {
					continue
				}
				if nd.isCaptured {
					mapped[id] = caps[nd.captureIdx]
					continue
				}
				var newIns []*irNode
				if len(nd.inputs) > 0 {
					newIns = make([]*irNode, len(nd.inputs))
					for j, in := range nd.inputs {
						newIns[j] = mapped[in.id]
					}
				}
				cloned := cloneIRNodeIntoFn(nd, fn, newIns)
				mapped[id] = cloned
				inserted = append(inserted, cloned)
			}
			outs := make([]*irNode, len(branch.outputs))
			for i, out := range branch.outputs {
				outs[i] = mapped[out.id]
			}
			return outs
		}

		trueOuts := inlineBranch(trueFn, trueLive, ifNode.closureCaptures[0])
		falseOuts := inlineBranch(falseFn, falseLive, ifNode.closureCaptures[1])
		predNode := ifNode.inputs[0]

		repl := make(map[*irNode]*irNode, len(ifNode.multiOutputs))
		for i, proj := range ifNode.multiOutputs {
			outShape := proj.shape
			cond := predNode
			if outShape.Rank() > 0 {
				cond = &irNode{
					fn:     fn,
					opType: compute.OpTypeBroadcastInDim,
					shape:  shapes.Make(dtypes.Bool, outShape.Dimensions...),
					inputs: []*irNode{predNode},
					data:   broadcastInDimParams{BroadcastAxes: nil},
				}
				inserted = append(inserted, cond)
			}
			sel := &irNode{
				fn:          fn,
				opType:      compute.OpTypeWhere,
				shape:       outShape.Clone(),
				inputs:      []*irNode{cond, trueOuts[i], falseOuts[i]},
				annotations: slices.Clone(ifNode.annotations),
			}
			inserted = append(inserted, sel)
			repl[proj] = sel
		}

		insertNodesBefore(fn, ifNode, inserted)
		replaceNodesInFunction(b, fn, repl)

		toRemove := make(map[*irNode]bool, 1+len(ifNode.multiOutputs))
		toRemove[ifNode] = true
		for _, proj := range ifNode.multiOutputs {
			toRemove[proj] = true
		}
		removeNodesFromFunction(fn, toRemove)

		// Disable now-dead branch closures so Builder.Compile skips them.
		trueFn.returned = false
		falseFn.returned = false
	}
}

func optimizeWhileLoopsInFunction(b *Builder, parentFn *Function, closureRefs map[*Function]int) {
	origNodes := slices.Clone(parentFn.nodes)
	for _, whileNode := range origNodes {
		if whileNode == nil || whileNode.opType != compute.OpTypeWhile || whileNode.parentNode != nil {
			continue
		}
		p := whileNode.data.(whileParams)
		condFn, bodyFn := p.cond, p.body
		if condFn == nil || bodyFn == nil || !condFn.returned || !bodyFn.returned {
			continue
		}
		if closureRefs[condFn] != 1 || closureRefs[bodyFn] != 1 {
			continue
		}
		if condFn.parent != parentFn || bodyFn.parent != parentFn {
			continue
		}
		if len(whileNode.closureCaptures) < 2 {
			continue
		}

		changed := eliminateWhilePassThroughState(b, parentFn, whileNode, condFn, bodyFn)
		if eliminateDeadWhileStates(b, parentFn, whileNode, condFn, bodyFn) {
			changed = true
		}
		if hoistWhileBodyInvariants(b, parentFn, whileNode, bodyFn) {
			changed = true
		}
		if changed {
			whileNode.closureCaptures[0] = compactUnusedCaptures(b, condFn)
			whileNode.closureCaptures[1] = compactUnusedCaptures(b, bodyFn)
			renumberNodes(condFn)
			renumberNodes(bodyFn)
			renumberNodes(parentFn)
		}
	}
}

// eliminateWhilePassThroughState removes loop-carried state slots where
// bodyFn.outputs[i] == bodyFn.params[i], rewiring inner uses to captured initial
// values and outer uses directly to whileNode.inputs[i].
func eliminateWhilePassThroughState(b *Builder, parentFn *Function, whileNode *irNode, condFn, bodyFn *Function) bool {
	stateCount := len(whileNode.inputs)
	if stateCount <= 1 ||
		len(whileNode.multiOutputs) != stateCount ||
		len(condFn.params) != stateCount ||
		len(bodyFn.params) != stateCount ||
		len(bodyFn.outputs) != stateCount {
		return false
	}

	isPassThrough := make([]bool, stateCount)
	passThroughCount := 0
	for i := range stateCount {
		if bodyFn.outputs[i] == bodyFn.params[i] &&
			bodyFn.params[i].shape.Equal(whileNode.inputs[i].shape) {
			isPassThrough[i] = true
			passThroughCount++
		}
	}
	if passThroughCount == 0 {
		return false
	}
	// Keep at least one state slot.
	if passThroughCount == stateCount {
		isPassThrough[0] = false
		passThroughCount--
		if passThroughCount == 0 {
			return false
		}
	}

	parentRepl := make(map[*irNode]*irNode, passThroughCount)
	condRepl := make(map[*irNode]*irNode, passThroughCount)
	bodyRepl := make(map[*irNode]*irNode, passThroughCount)
	removedProjs := make(map[*irNode]bool, passThroughCount)
	removedCondParams := make(map[*irNode]bool, passThroughCount)
	removedBodyParams := make(map[*irNode]bool, passThroughCount)

	for i := range stateCount {
		if !isPassThrough[i] {
			continue
		}
		initNode := whileNode.inputs[i]
		proj := whileNode.multiOutputs[i]
		parentRepl[proj] = initNode
		removedProjs[proj] = true

		cp := condFn.params[i]
		removedCondParams[cp] = true
		if isNodeReferencedInFn(b, condFn, cp, -1) {
			condRepl[cp] = getOrPrependCapture(condFn, initNode)
		}

		bp := bodyFn.params[i]
		removedBodyParams[bp] = true
		if isNodeReferencedInFn(b, bodyFn, bp, i) {
			bodyRepl[bp] = getOrPrependCapture(bodyFn, initNode)
		}
	}

	replaceNodesInFunction(b, parentFn, parentRepl)
	replaceNodesInFunction(b, condFn, condRepl)
	replaceNodesInFunction(b, bodyFn, bodyRepl)

	newCount := stateCount - passThroughCount
	newInputs := make([]*irNode, 0, newCount)
	newProjs := make([]*irNode, 0, newCount)
	newCondParams := make([]*irNode, 0, newCount)
	newBodyParams := make([]*irNode, 0, newCount)
	newBodyOutputs := make([]*irNode, 0, newCount)

	for i := range stateCount {
		if isPassThrough[i] {
			continue
		}
		newIdx := len(newInputs)
		newInputs = append(newInputs, whileNode.inputs[i])

		proj := whileNode.multiOutputs[i]
		proj.outputIdx = newIdx
		newProjs = append(newProjs, proj)

		cp := condFn.params[i]
		cp.paramIdx = newIdx
		newCondParams = append(newCondParams, cp)

		bp := bodyFn.params[i]
		bp.paramIdx = newIdx
		newBodyParams = append(newBodyParams, bp)
		newBodyOutputs = append(newBodyOutputs, bodyFn.outputs[i])
	}

	whileNode.inputs = newInputs
	whileNode.multiOutputs = newProjs
	condFn.params = newCondParams
	bodyFn.params = newBodyParams
	bodyFn.outputs = newBodyOutputs

	removeNodesFromFunction(parentFn, removedProjs)
	removeNodesFromFunction(condFn, removedCondParams)
	removeNodesFromFunction(bodyFn, removedBodyParams)
	return true
}

// eliminateDeadWhileStates performs inter-iteration backward liveness analysis across
// parentFn, condFn, and bodyFn to drop loop-carried state slots whose values never
// reach any live While output in parentFn or condFn's condition (e.g. write-only
// Paddle set_value / undefined_var slots, unused loop counters, and dead state cycles).
func eliminateDeadWhileStates(b *Builder, parentFn *Function, whileNode *irNode, condFn, bodyFn *Function) bool {
	stateCount := len(whileNode.inputs)
	if stateCount <= 1 ||
		len(whileNode.multiOutputs) != stateCount ||
		len(condFn.params) != stateCount ||
		len(bodyFn.params) != stateCount ||
		len(bodyFn.outputs) != stateCount {
		return false
	}

	renumberNodes(parentFn)
	renumberNodes(condFn)
	renumberNodes(bodyFn)

	parentLive := computeLiveMaskInFn(parentFn)
	condLive := computeLiveMaskInFn(condFn)

	liveState := make([]bool, stateCount)
	bodyReach := make([]bool, len(bodyFn.nodes))
	var queue []int
	markBody := func(n *irNode) {
		if n != nil && n.id >= 0 && n.id < len(bodyReach) && !bodyReach[n.id] {
			bodyReach[n.id] = true
			queue = append(queue, n.id)
		}
	}

	for i := range stateCount {
		if parentLive[whileNode.multiOutputs[i].id] || condLive[condFn.params[i].id] {
			liveState[i] = true
			markBody(bodyFn.outputs[i])
		}
	}

	// Fixed-point backward reachability inside bodyFn: if a live state output depends on
	// bodyFn.params[i], then state i is also live across iterations.
	for len(queue) > 0 {
		id := queue[len(queue)-1]
		queue = queue[:len(queue)-1]
		node := bodyFn.nodes[id]
		if node.opType == compute.OpTypeParameter && node.paramIdx >= 0 && node.paramIdx < stateCount {
			if !liveState[node.paramIdx] {
				liveState[node.paramIdx] = true
				markBody(bodyFn.outputs[node.paramIdx])
			}
		}
		if node.parentNode != nil {
			markBody(node.parentNode)
		}
		for _, in := range node.inputs {
			markBody(in)
		}
		for _, capList := range node.closureCaptures {
			for _, cn := range capList {
				markBody(cn)
			}
		}
	}

	liveCount := 0
	for _, ls := range liveState {
		if ls {
			liveCount++
		}
	}
	if liveCount == stateCount || liveCount == 0 {
		return false
	}

	// Prune unreachable nodes in condFn and bodyFn before removing dead params so no
	// dead op retains a dangling pointer to a removed parameter node.
	pruneUnreachable := func(fn *Function, reach []bool, keepParams []*irNode) {
		keep := make(map[*irNode]bool, len(fn.nodes))
		for id, r := range reach {
			if r {
				keep[fn.nodes[id]] = true
				if fn.nodes[id].isMultiOutput {
					for _, proj := range fn.nodes[id].multiOutputs {
						keep[proj] = true
					}
				}
			}
		}
		for _, p := range keepParams {
			keep[p] = true
		}
		for _, c := range fn.capturedLocals {
			keep[c] = true
		}
		kept := make([]*irNode, 0, len(keep))
		for _, n := range fn.nodes {
			if keep[n] {
				kept = append(kept, n)
			}
		}
		fn.nodes = kept
		renumberNodes(fn)
	}

	removedProjs := make(map[*irNode]bool, stateCount-liveCount)
	newInputs := make([]*irNode, 0, liveCount)
	newProjs := make([]*irNode, 0, liveCount)
	newCondParams := make([]*irNode, 0, liveCount)
	newBodyParams := make([]*irNode, 0, liveCount)
	newBodyOutputs := make([]*irNode, 0, liveCount)

	for i := range stateCount {
		if !liveState[i] {
			removedProjs[whileNode.multiOutputs[i]] = true
			continue
		}
		newIdx := len(newInputs)
		newInputs = append(newInputs, whileNode.inputs[i])

		proj := whileNode.multiOutputs[i]
		proj.outputIdx = newIdx
		newProjs = append(newProjs, proj)

		cp := condFn.params[i]
		cp.paramIdx = newIdx
		newCondParams = append(newCondParams, cp)

		bp := bodyFn.params[i]
		bp.paramIdx = newIdx
		newBodyParams = append(newBodyParams, bp)
		newBodyOutputs = append(newBodyOutputs, bodyFn.outputs[i])
	}

	whileNode.inputs = newInputs
	whileNode.multiOutputs = newProjs
	condFn.params = newCondParams
	bodyFn.params = newBodyParams
	bodyFn.outputs = newBodyOutputs

	removeNodesFromFunction(parentFn, removedProjs)
	pruneUnreachable(condFn, condLive, newCondParams)
	pruneUnreachable(bodyFn, bodyReach, newBodyParams)
	return true
}

func isTrivialZeroCostOp(op compute.OpType) bool {
	switch op {
	case compute.OpTypeConstant, compute.OpTypeReshape, compute.OpTypeBitcast, compute.OpTypeIdentity:
		return true
	default:
		return false
	}
}

// hoistWhileBodyInvariants hoists pure, non-trapping loop-invariant subgraphs out of
// bodyFn into parentFn immediately before whileNode, rewiring bodyFn to capture the
// hoisted values.
func hoistWhileBodyInvariants(b *Builder, parentFn *Function, whileNode *irNode, bodyFn *Function) bool {
	renumberNodes(bodyFn)
	n := len(bodyFn.nodes)
	if n == 0 {
		return false
	}
	live := computeLiveMaskInFn(bodyFn)

	// Avoid hoisting a last-two-axis Transpose(K) that feeds a decomposed SDPA
	// (DotGeneral(Q, Transpose(K)) -> FusedSoftmax -> DotGeneral(P, V)) inside bodyFn,
	// so FuseDecomposedSDPA can fuse the full attention block and eliminate the Transpose completely.
	skipForSDPA := make([]bool, n)
	consumers := make([][]*irNode, n)
	for id, node := range bodyFn.nodes {
		if !live[id] {
			continue
		}
		for _, in := range node.inputs {
			consumers[in.id] = append(consumers[in.id], node)
		}
	}
	for id, node := range bodyFn.nodes {
		if !live[id] || node.opType != compute.OpTypeTranspose || len(consumers[id]) != 1 {
			continue
		}
		rank := node.shape.Rank()
		if rank != 3 && rank != 4 {
			continue
		}
		perm := node.data.(transposeParams).permutation
		if len(perm) != rank || perm[rank-2] != rank-1 || perm[rank-1] != rank-2 {
			continue
		}
		leadOK := true
		for i := range rank - 2 {
			if perm[i] != i {
				leadOK = false
				break
			}
		}
		if !leadOK {
			continue
		}
		c := consumers[id][0]
		if c.opType == compute.OpTypeDotGeneral && len(c.inputs) == 2 && c.inputs[1].id == id && len(consumers[c.id]) == 1 {
			sc := consumers[c.id][0]
			if (sc.opType == compute.OpTypeMul || sc.opType == compute.OpTypeDiv) && len(consumers[sc.id]) == 1 {
				sc = consumers[sc.id][0]
			}
			if sc.opType == compute.OpTypeFusedSoftmax && len(consumers[sc.id]) == 1 && consumers[sc.id][0].opType == compute.OpTypeDotGeneral {
				skipForSDPA[id] = true
			}
		}
	}

	isInv := make([]bool, n)
	hasCompute := make([]bool, n)
	for id, node := range bodyFn.nodes {
		if !live[id] || skipForSDPA[id] {
			continue
		}
		if node.isCaptured || node.opType == compute.OpTypeConstant {
			isInv[id] = true
			continue
		}
		if !isPureNonTrappingOp(node) {
			continue
		}
		allInInv := true
		anyCompute := !isTrivialZeroCostOp(node.opType)
		for _, in := range node.inputs {
			if !isInv[in.id] {
				allInInv = false
				break
			}
			if hasCompute[in.id] {
				anyCompute = true
			}
		}
		if allInInv {
			isInv[id] = true
			hasCompute[id] = anyCompute
		}
	}

	// Mark frontier invariant nodes: invariant nodes with real compute work that are
	// consumed by a non-invariant op, a nested closure capture, or a body output.
	isFrontier := make([]bool, n)
	markFrontier := func(nd *irNode) {
		if nd != nil && nd.id >= 0 && nd.id < n && isInv[nd.id] && hasCompute[nd.id] &&
			!nd.isCaptured && nd.opType != compute.OpTypeConstant {
			isFrontier[nd.id] = true
		}
	}
	for id, node := range bodyFn.nodes {
		if !live[id] || isInv[id] {
			continue
		}
		for _, in := range node.inputs {
			markFrontier(in)
		}
		for _, capList := range node.closureCaptures {
			for _, cn := range capList {
				markFrontier(cn)
			}
		}
	}
	for _, out := range bodyFn.outputs {
		markFrontier(out)
	}

	var frontierIDs []int
	for id, f := range isFrontier {
		if f {
			frontierIDs = append(frontierIDs, id)
		}
	}
	if len(frontierIDs) == 0 {
		return false
	}

	// Collect transitive closure of invariant nodes needed by frontier nodes.
	needed := make([]bool, n)
	queue := append([]int(nil), frontierIDs...)
	for _, id := range queue {
		needed[id] = true
	}
	for len(queue) > 0 {
		id := queue[len(queue)-1]
		queue = queue[:len(queue)-1]
		node := bodyFn.nodes[id]
		if node.isCaptured {
			continue
		}
		for _, in := range node.inputs {
			if !needed[in.id] {
				needed[in.id] = true
				queue = append(queue, in.id)
			}
		}
	}

	// Clone needed invariant nodes into parentFn in topological order before whileNode.
	hoistedMap := make([]*irNode, n)
	var inserted []*irNode
	for id, node := range bodyFn.nodes {
		if !needed[id] {
			continue
		}
		if node.isCaptured {
			hoistedMap[id] = bodyFn.capturedParents[node.captureIdx]
			continue
		}
		var newIns []*irNode
		if len(node.inputs) > 0 {
			newIns = make([]*irNode, len(node.inputs))
			for j, in := range node.inputs {
				newIns[j] = hoistedMap[in.id]
			}
		}
		cloned := cloneIRNodeIntoFn(node, parentFn, newIns)
		hoistedMap[id] = cloned
		inserted = append(inserted, cloned)
	}
	insertNodesBefore(parentFn, whileNode, inserted)

	// Rewire non-invariant consumers and bodyFn.outputs to capture the hoisted frontier nodes.
	// Snapshot origNodes and invSet by pointer before getOrPrependCapture prepends nodes and renumbers IDs.
	origNodes := slices.Clone(bodyFn.nodes)
	invSet := make(map[*irNode]bool, n)
	for id, inv := range isInv {
		if inv {
			invSet[origNodes[id]] = true
		}
	}
	frontierRepl := make(map[*irNode]*irNode, len(frontierIDs))
	for _, id := range frontierIDs {
		orig := origNodes[id]
		frontierRepl[orig] = getOrPrependCapture(bodyFn, hoistedMap[id])
	}
	for _, node := range bodyFn.nodes {
		if invSet[node] && !node.isCaptured {
			continue
		}
		for j, in := range node.inputs {
			if r, ok := frontierRepl[in]; ok {
				node.inputs[j] = r
			}
		}
		for c, capList := range node.closureCaptures {
			for k, cn := range capList {
				if r, ok := frontierRepl[cn]; ok {
					node.closureCaptures[c][k] = r
				}
			}
		}
	}
	for i, out := range bodyFn.outputs {
		if r, ok := frontierRepl[out]; ok {
			bodyFn.outputs[i] = r
		}
	}
	for _, child := range b.functions {
		if child != nil && child.parent == bodyFn {
			for k, cp := range child.capturedParents {
				if r, ok := frontierRepl[cp]; ok {
					child.capturedParents[k] = r
				}
			}
		}
	}
	return true
}
