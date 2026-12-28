// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"slices"
	"strconv"
	"strings"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func init() {
	Register(60, &FuseElementwiseSubgraphs{})
}

// FuseElementwiseSubgraphs performs two coordinated compile-time optimizations:
//
//  1. Vertical + Diamond + Multi-Output Point-Wise DAG Fusion:
//     Partitions eligible static-shape elementwise graphs across all non-complex dtypes
//     (Float32/Float16/BFloat16, Float64, Int8/16/32/64, Uint8/16/32/64, and Bool) — folding
//     BroadcastInDim operands into 5 compact index modes plus inline scalar constants — into
//     cycle-free `FusedElemVMSpec` clusters executed by `fused_elem_vm_<domain>`.
//
//  2. Horizontal Multi-Tensor Batching (foreach / multi_tensor_apply):
//     Groups independent small clusters (N <= 65536) sharing the exact same `ElemVMProgram`
//     (e.g., all Adam/AdamW variable updates across a model) into a single
//     `FusedMultiElemVMSpec` executed by `fused_multi_tensor_vm_<domain>`.
//
// Runs at priority 60 — after all domain-specific passes (ScalarBroadcastFold, FuseActMul,
// FuseConvBiasAct, FuseSiblingDense, FuseLayerNormResidual) so specialized cuBLASLt/cuDNN/
// LayerNorm fusions take precedence.
type FuseElementwiseSubgraphs struct{}

func (*FuseElementwiseSubgraphs) Name() string { return "FuseElementwiseSubgraphs" }

type elemVMInputKey struct {
	nodeID int
	mode   uint8
	p1     uint32
	p2     uint32
}

// isHalfPrecisionRoundingConsumer reports whether an internal consumer of a Float16/BFloat16
// intermediate node requires the intermediate value to be rounded to its nominal half-precision
// representation before execution (e.g. equality/ordering comparisons, IsFinite/IsNaN overflow
// detection, or explicit ConvertDType).
func isHalfPrecisionRoundingConsumer(op compute.OpType) bool {
	switch op {
	case compute.OpTypeEqual, compute.OpTypeNotEqual,
		compute.OpTypeGreaterThan, compute.OpTypeGreaterOrEqual,
		compute.OpTypeLessThan, compute.OpTypeLessOrEqual,
		compute.OpTypeIsFinite, compute.OpTypeIsNaN,
		compute.OpTypeConvertDType:
		return true
	default:
		return false
	}
}

// compileClusterToElemVM compiles a sorted list of member node IDs into an ElemVMProgram
// using linear-scan register allocation over the 16-register thread-local register file.
// All VMOpStoreOutput instructions are strictly placed at the end of the bytecode stream
// so in-place reuse of mode-0 inputs is always race-free.
func compileClusterToElemVM(
	g *Graph,
	state *State,
	consumers [][]int,
	capturedBy [][]int,
	members []int,
	targetShape shapes.Shape,
	domain uint8,
) (spec FusedElemVMSpec, foldedAnyBcast bool, ok bool) {
	concreteDomain := concreteElemVMDomain(domain)
	memberSet := make(map[int]int, len(members)) // nodeID -> local index 0..len(members)-1
	for idx, id := range members {
		memberSet[id] = idx
	}

	// 1. Identify escaping outputs (function outputs or consumed outside members)
	//    and check whether any internal F16/BF16 member needs exact rounding for a comparison/cast.
	var outIDs []int
	var outShapes []shapes.Shape
	isEscaping := make([]bool, len(members))
	needsHalfRound := make([]uint8, len(members)) // 0=none, VMOpRoundF16, or VMOpRoundBF16
	for idx, id := range members {
		nodeDT := g.Nodes[id].Shape.DType
		escapes := state.IsOutput[id] || len(capturedBy[id]) > 0
		for _, cid := range consumers[id] {
			if _, inCluster := memberSet[cid]; !inCluster {
				escapes = true
			} else if concreteDomain == ptx.ElemVMDomainF32 &&
				(nodeDT == dtypes.Float16 || nodeDT == dtypes.BFloat16) &&
				isHalfPrecisionRoundingConsumer(g.Nodes[cid].OpType) {
				if nodeDT == dtypes.Float16 {
					needsHalfRound[idx] = ptx.VMOpRoundF16
				} else {
					needsHalfRound[idx] = ptx.VMOpRoundBF16
				}
			}
		}
		if escapes {
			isEscaping[idx] = true
			outIDs = append(outIDs, id)
			outShapes = append(outShapes, g.Nodes[id].Shape.Clone())
		}
	}
	if len(outIDs) == 0 || len(outIDs) > ptx.ElemVMMaxOutputs {
		return FusedElemVMSpec{}, false, false
	}
	if targetShape.IsScalar() {
		// Float-scalar clusters (e.g. DynamicQuantizeLinear scale/zero-point math) must never
		// emit escaping Bool or Int scalars so host-cached scalar bool/int propagation stays intact.
		if !isElemVMFloatDomain(concreteDomain) {
			return FusedElemVMSpec{}, false, false
		}
		for _, os := range outShapes {
			if !os.DType.IsFloat() {
				return FusedElemVMSpec{}, false, false
			}
		}
	}

	// 2. Resolve operands of every member node into internal refs, inline constants, or external inputs.
	type operandRef struct {
		kind uint8 // 0=internal member idx, 1=external input slot, 2=inline const slot
		idx  int
	}
	nodeOperands := make([][]operandRef, len(members))
	var prog ptx.ElemVMProgram
	prog.Domain = concreteDomain
	var inputIDs []int
	inputKeyToSlot := make(map[elemVMInputKey]int, 8)
	var constCount int
	constBitsToSlot := make(map[uint64]int, 8)

	for mIdx, id := range members {
		node := g.Nodes[id]
		refs := make([]operandRef, len(node.Inputs))
		for argI, inNode := range node.Inputs {
			if internalIdx, isInt := memberSet[inNode.ID]; isInt {
				refs[argI] = operandRef{kind: 0, idx: internalIdx}
				continue
			}
			src, mode, p1, p2, folded, rOK := resolveElemVMExternalInput(inNode, targetShape, concreteDomain)
			if !rOK {
				return FusedElemVMSpec{}, false, false
			}
			if folded {
				foldedAnyBcast = true
			}
			if mode == ptx.ElemVMModeScalar {
				if cbits, isConst := extractInlineScalarConst(src, concreteDomain); isConst {
					if cSlot, exists := constBitsToSlot[cbits]; exists {
						refs[argI] = operandRef{kind: 2, idx: cSlot}
						continue
					}
					if constCount < ptx.ElemVMMaxConsts {
						cSlot := constCount
						constCount++
						prog.Consts[cSlot] = cbits
						constBitsToSlot[cbits] = cSlot
						refs[argI] = operandRef{kind: 2, idx: cSlot}
						continue
					}
				}
			}
			key := elemVMInputKey{nodeID: src.ID, mode: mode, p1: p1, p2: p2}
			slot, exists := inputKeyToSlot[key]
			if !exists {
				if len(inputIDs) >= ptx.ElemVMMaxInputs {
					return FusedElemVMSpec{}, false, false
				}
				dtCode, dtOK := ptx.ElemVMDTypeCode(src.Shape.DType)
				if !dtOK {
					return FusedElemVMSpec{}, false, false
				}
				slot = len(inputIDs)
				inputKeyToSlot[key] = slot
				inputIDs = append(inputIDs, src.ID)
				prog.InDTypes[slot] = dtCode
				prog.InModes[slot] = mode
				prog.InParam1[slot] = p1
				prog.InParam2[slot] = p2
				if mode == ptx.ElemVMModeDiv || mode == ptx.ElemVMModeMod || mode == ptx.ElemVMModeDivMod || mode == ptx.ElemVMModeOuterInner {
					prog.InMul1[slot], prog.InShift1[slot] = ptx.MagicDivU32(p1)
				}
				if mode == ptx.ElemVMModeDivMod || mode == ptx.ElemVMModeOuterInner {
					prog.InMul2[slot], prog.InShift2[slot] = ptx.MagicDivU32(p2)
				}
			}
			refs[argI] = operandRef{kind: 1, idx: slot}
		}
		nodeOperands[mIdx] = refs
	}

	// 3. Compute last-use step within `members` for linear-scan register freeing.
	intLastUse := make([]int, len(members))
	for i := range intLastUse {
		if isEscaping[i] {
			intLastUse[i] = len(members)
		} else {
			intLastUse[i] = -1
		}
	}
	extLastUse := make([]int, len(inputIDs))
	for i := range extLastUse {
		extLastUse[i] = -1
	}
	constLastUse := make([]int, constCount)
	for i := range constLastUse {
		constLastUse[i] = -1
	}
	for mIdx, refs := range nodeOperands {
		for _, r := range refs {
			switch r.kind {
			case 0:
				if mIdx > intLastUse[r.idx] {
					intLastUse[r.idx] = mIdx
				}
			case 1:
				if mIdx > extLastUse[r.idx] {
					extLastUse[r.idx] = mIdx
				}
			case 2:
				if mIdx > constLastUse[r.idx] {
					constLastUse[r.idx] = mIdx
				}
			}
		}
	}

	// 4. Emit bytecode instructions with deterministic linear-scan register allocation.
	var regInUse [ptx.ElemVMMaxRegs]bool
	numRegs := 0
	allocReg := func() (uint8, bool) {
		for r := range ptx.ElemVMMaxRegs {
			if !regInUse[r] {
				regInUse[r] = true
				if r+1 > numRegs {
					numRegs = r + 1
				}
				return uint8(r), true
			}
		}
		return 0, false
	}
	freeReg := func(r uint8) {
		regInUse[r] = false
	}

	instCount := 0
	emit := func(op, dst, src0, src1 uint8) bool {
		if instCount >= ptx.ElemVMMaxInsts {
			return false
		}
		prog.Insts[instCount] = ptx.EncodeElemVMInst(op, dst, src0, src1)
		instCount++
		return true
	}

	intReg := make([]int, len(members))
	for i := range intReg {
		intReg[i] = -1
	}
	extReg := make([]int, len(inputIDs))
	for i := range extReg {
		extReg[i] = -1
	}
	constReg := make([]int, constCount)
	for i := range constReg {
		constReg[i] = -1
	}

	for mIdx, id := range members {
		node := g.Nodes[id]
		vmOp, nodeDom, opOK := elemVMNodeOp(node)
		if !opOK {
			return FusedElemVMSpec{}, false, false
		}
		if _, domOK := mergeElemVMDomains(nodeDom, concreteDomain); !domOK {
			return FusedElemVMSpec{}, false, false
		}
		refs := nodeOperands[mIdx]
		var argRegs [3]uint8
		for argI, r := range refs {
			switch r.kind {
			case 0:
				argRegs[argI] = uint8(intReg[r.idx])
			case 1:
				if extReg[r.idx] < 0 {
					reg, rOK := allocReg()
					if !rOK {
						return FusedElemVMSpec{}, false, false
					}
					if !emit(ptx.VMOpLoadInput, reg, uint8(r.idx), 0) {
						return FusedElemVMSpec{}, false, false
					}
					extReg[r.idx] = int(reg)
				}
				argRegs[argI] = uint8(extReg[r.idx])
			case 2:
				if constReg[r.idx] < 0 {
					reg, rOK := allocReg()
					if !rOK {
						return FusedElemVMSpec{}, false, false
					}
					if !emit(ptx.VMOpLoadConst, reg, uint8(r.idx), 0) {
						return FusedElemVMSpec{}, false, false
					}
					constReg[r.idx] = int(reg)
				}
				argRegs[argI] = uint8(constReg[r.idx])
			}
		}

		for _, r := range refs {
			switch r.kind {
			case 0:
				if intLastUse[r.idx] == mIdx && intReg[r.idx] >= 0 {
					freeReg(uint8(intReg[r.idx]))
					intReg[r.idx] = -1
				}
			case 1:
				if extLastUse[r.idx] == mIdx && extReg[r.idx] >= 0 {
					freeReg(uint8(extReg[r.idx]))
					extReg[r.idx] = -1
				}
			case 2:
				if constLastUse[r.idx] == mIdx && constReg[r.idx] >= 0 {
					freeReg(uint8(constReg[r.idx]))
					constReg[r.idx] = -1
				}
			}
		}

		dst, rOK := allocReg()
		if !rOK {
			return FusedElemVMSpec{}, false, false
		}
		intReg[mIdx] = int(dst)

		switch len(refs) {
		case 1:
			if !emit(vmOp, dst, argRegs[0], 0) {
				return FusedElemVMSpec{}, false, false
			}
		case 2:
			if !emit(vmOp, dst, argRegs[0], argRegs[1]) {
				return FusedElemVMSpec{}, false, false
			}
		case 3:
			packed := (argRegs[1] & 0xF) | ((argRegs[2] & 0xF) << 4)
			if !emit(vmOp, dst, argRegs[0], packed) {
				return FusedElemVMSpec{}, false, false
			}
		default:
			return FusedElemVMSpec{}, false, false
		}

		if roundOp := needsHalfRound[mIdx]; roundOp != 0 && vmOp != roundOp {
			if !emit(roundOp, dst, dst, 0) {
				return FusedElemVMSpec{}, false, false
			}
		}
	}

	// Emit all STORE_OUTPUT instructions strictly after all loads and arithmetic.
	for outSlot, outID := range outIDs {
		dtCode, dtOK := ptx.ElemVMDTypeCode(g.Nodes[outID].Shape.DType)
		if !dtOK {
			return FusedElemVMSpec{}, false, false
		}
		prog.OutDTypes[outSlot] = dtCode
		mIdx := memberSet[outID]
		if !emit(ptx.VMOpStoreOutput, uint8(outSlot), uint8(intReg[mIdx]), 0) {
			return FusedElemVMSpec{}, false, false
		}
	}
	prog.NumInsts = uint8(instCount)

	// 5. Compute preferred mode-0 input slots for in-place reuse per output.
	nonFullNodeID := make(map[int]bool)
	for slot, id := range inputIDs {
		if prog.InModes[slot] != ptx.ElemVMModeFull {
			nonFullNodeID[id] = true
		}
	}
	reusePrefs := make([][]int, len(outIDs))
	for outSlot, outID := range outIDs {
		outDT := g.Nodes[outID].Shape.DType
		var paramPrefs, otherPrefs []int
		seenSlot := make([]bool, len(inputIDs))
		visitedMem := make([]bool, len(members))
		queue := []int{memberSet[outID]}
		visitedMem[memberSet[outID]] = true
		for len(queue) > 0 {
			cur := queue[0]
			queue = queue[1:]
			for _, ref := range nodeOperands[cur] {
				if ref.kind == 0 {
					if !visitedMem[ref.idx] {
						visitedMem[ref.idx] = true
						queue = append(queue, ref.idx)
					}
				} else if ref.kind == 1 && !seenSlot[ref.idx] {
					seenSlot[ref.idx] = true
					if prog.InModes[ref.idx] == ptx.ElemVMModeFull && !nonFullNodeID[inputIDs[ref.idx]] && g.Nodes[inputIDs[ref.idx]].Shape.DType == outDT {
						if g.Nodes[inputIDs[ref.idx]].OpType == compute.OpTypeParameter {
							paramPrefs = append(paramPrefs, ref.idx)
						} else {
							otherPrefs = append(otherPrefs, ref.idx)
						}
					}
				}
			}
		}
		for slot := range inputIDs {
			if !seenSlot[slot] && prog.InModes[slot] == ptx.ElemVMModeFull && !nonFullNodeID[inputIDs[slot]] && g.Nodes[inputIDs[slot]].Shape.DType == outDT {
				otherPrefs = append(otherPrefs, slot)
			}
		}
		reusePrefs[outSlot] = append(paramPrefs, otherPrefs...)
	}

	fullShapeSlot := -1
	if targetShape.IsDynamic() {
		for slot := range inputIDs {
			if prog.InModes[slot] == ptx.ElemVMModeFull &&
				slices.Equal(g.Nodes[inputIDs[slot]].Shape.Dimensions, targetShape.Dimensions) {
				fullShapeSlot = slot
				break
			}
		}
		if fullShapeSlot < 0 {
			return FusedElemVMSpec{}, false, false
		}
	}

	return FusedElemVMSpec{
		Prog:               prog,
		Shape:              targetShape.Clone(),
		FullShapeInputSlot: fullShapeSlot,
		NumInputs:          len(inputIDs),
		InputIDs:           inputIDs,
		OutIDs:             outIDs,
		OutShapes:          outShapes,
		MemberIDs:          members,
		ReusePrefs:         reusePrefs,
		NumRegs:            numRegs,
	}, foldedAnyBcast, true
}

func shapeDimsKey(s shapes.Shape) string {
	if !s.IsDynamic() {
		return shapes.Make(dtypes.Float32, s.Dimensions...).String()
	}
	var sb strings.Builder
	sb.WriteByte('[')
	for i, d := range s.Dimensions {
		if i > 0 {
			sb.WriteByte(',')
		}
		if d == shapes.DynamicDim {
			name := s.AxisName(i)
			if name == "" {
				// Unnamed dynamic axis: disallow non-direct sibling merges.
				return ""
			}
			sb.WriteByte('?')
			sb.WriteString(name)
		} else {
			sb.WriteString(strconv.Itoa(d))
		}
	}
	sb.WriteByte(']')
	return sb.String()
}

func (*FuseElementwiseSubgraphs) Apply(g *Graph, state *State) bool {
	nNodes := len(g.Nodes)
	if nNodes < 2 {
		return false
	}

	// 1. Identify pure constant-expression nodes so hoistConstExprsLocked can pre-evaluate them.
	isConstExpr := ComputeConstExprMask(g, state)

	// 2. Build live consumer and closure-capture adjacency lists.
	consumers := make([][]int, nNodes)
	capturedBy := make([][]int, nNodes)
	for step, node := range g.Nodes {
		if !state.Live[step] {
			continue
		}
		if _, skipped := state.MultiDenseSkipped[step]; skipped {
			continue
		}
		if _, skipped := state.LayerNormSumSkipped[step]; skipped {
			continue
		}
		for _, in := range node.Inputs {
			consumers[in.ID] = append(consumers[in.ID], step)
		}
		for _, capList := range node.ClosureCaptures {
			for _, cn := range capList {
				capturedBy[cn.ID] = append(capturedBy[cn.ID], step)
			}
		}
	}

	// 2b. Mark size-1 nodes feeding dynamic dimension spec arguments (e.g. runtimeRange
	//     Float64 Ceil(Div(limit-start, delta)) -> Int64 -> DynamicIota) so they stay
	//     host-evaluatable and hostOnly instead of fusing into GPU FusedElemVM clusters.
	feedsDynDimSpec := make([]bool, nNodes)
	var dynSpecQueue []int
	markDynSpec := func(id int) {
		if id < 0 || id >= nNodes || feedsDynDimSpec[id] {
			return
		}
		nd := g.Nodes[id]
		if nd.Shape.IsDynamic() || nd.Shape.Size() != 1 || nd.Shape.Rank() > 1 {
			return
		}
		feedsDynDimSpec[id] = true
		dynSpecQueue = append(dynSpecQueue, id)
	}
	for step, node := range g.Nodes {
		if !state.Live[step] {
			continue
		}
		minSpecArg := len(node.Inputs)
		switch node.OpType {
		case compute.OpTypeDynamicReshape, compute.OpTypeDynamicBroadcastInDim, compute.OpTypeRNGBitGenerator:
			minSpecArg = 1
		case compute.OpTypeDynamicIota:
			minSpecArg = 0
		case compute.OpTypeDynamicPad:
			minSpecArg = 2
		}
		for argIdx := minSpecArg; argIdx < len(node.Inputs); argIdx++ {
			markDynSpec(node.Inputs[argIdx].ID)
		}
	}
	for len(dynSpecQueue) > 0 {
		id := dynSpecQueue[len(dynSpecQueue)-1]
		dynSpecQueue = dynSpecQueue[:len(dynSpecQueue)-1]
		for _, in := range g.Nodes[id].Inputs {
			markDynSpec(in.ID)
		}
	}

	// 3. Collect eligible nodes as initial singleton clusters.
	type vmCluster struct {
		id       int
		dimKey   string
		domain   uint8
		shape    shapes.Shape
		members  []int // sorted ascending
		execStep int   // members[len-1]
		dead     bool
	}
	nodeToCluster := make([]*vmCluster, nNodes)
	var clusters []*vmCluster
	for step, node := range g.Nodes {
		if !state.Live[step] || node.ParentNode != nil || node.IsCaptured || node.IsMultiOutput {
			continue
		}
		if isConstExpr[step] || feedsDynDimSpec[step] {
			continue
		}
		if _, ok := state.FusedActMul[step]; ok {
			continue
		}
		if _, ok := state.FusedGatedDense[step]; ok {
			continue
		}
		if _, ok := state.FusedMultiDense[step]; ok {
			continue
		}
		if _, ok := state.MultiDenseSkipped[step]; ok {
			continue
		}
		if _, ok := state.QKVPrepSkipped[step]; ok {
			continue
		}
		if _, ok := state.FusedConv1DStep[step]; ok {
			continue
		}
		if _, ok := state.Conv1DStepSkipped[step]; ok {
			continue
		}
		if _, ok := state.FusedLinearAttnHist[step]; ok {
			continue
		}
		if _, ok := state.LinearAttnHistSkipped[step]; ok {
			continue
		}
		if _, ok := state.LayerNormSumSkipped[step]; ok {
			continue
		}
		_, nodeDom, opOK := elemVMNodeOp(node)
		if !opOK {
			continue
		}
		operandsOK := true
		for _, in := range node.Inputs {
			if _, _, _, _, _, rOK := resolveElemVMExternalInput(in, node.Shape, nodeDom); !rOK {
				operandsOK = false
				break
			}
		}
		if !operandsOK {
			continue
		}
		c := &vmCluster{
			id:       len(clusters),
			dimKey:   shapeDimsKey(node.Shape),
			domain:   nodeDom,
			shape:    node.Shape.Clone(),
			members:  []int{step},
			execStep: step,
		}
		nodeToCluster[step] = c
		clusters = append(clusters, c)
	}
	if len(clusters) == 0 {
		return false
	}

	tryMerge := func(a, b *vmCluster, directEdge bool) bool {
		if a == nil || b == nil || a == b || a.dead || b.dead {
			return false
		}
		sameShape := (a.dimKey != "" && a.dimKey == b.dimKey) || (directEdge && a.shape.EqualDimensions(b.shape))
		if !sameShape {
			return false
		}
		mergedDom, domOK := mergeElemVMDomains(a.domain, b.domain)
		if !domOK {
			return false
		}
		merged := make([]int, 0, len(a.members)+len(b.members))
		i, j := 0, 0
		for i < len(a.members) && j < len(b.members) {
			if a.members[i] < b.members[j] {
				merged = append(merged, a.members[i])
				i++
			} else {
				merged = append(merged, b.members[j])
				j++
			}
		}
		merged = append(merged, a.members[i:]...)
		merged = append(merged, b.members[j:]...)
		if len(merged) > ptx.ElemVMMaxInsts {
			return false
		}
		newExecStep := merged[len(merged)-1]

		memSet := make(map[int]struct{}, len(merged))
		for _, id := range merged {
			memSet[id] = struct{}{}
		}
		for _, id := range merged {
			for _, cid := range consumers[id] {
				if _, inM := memSet[cid]; !inM && cid <= newExecStep {
					return false
				}
			}
			for _, capID := range capturedBy[id] {
				if capID <= newExecStep {
					return false
				}
			}
		}

		if _, _, ok := compileClusterToElemVM(g, state, consumers, capturedBy, merged, a.shape, mergedDom); !ok {
			return false
		}
		a.members = merged
		a.domain = mergedDom
		a.execStep = newExecStep
		for _, id := range b.members {
			nodeToCluster[id] = a
		}
		b.dead = true
		return true
	}

	// 4. Greedy iterative merging: vertical + sibling merges.
	for pass := range 4 {
		changed := false
		for _, c := range clusters {
			if c.dead {
				continue
			}
			for _, mID := range slices.Clone(c.members) {
				for _, in := range g.Nodes[mID].Inputs {
					prod := nodeToCluster[in.ID]
					if prod != nil && prod != c && !prod.dead {
						if tryMerge(c, prod, true) {
							changed = true
						}
					}
				}
			}
		}
		type sibKey struct {
			dimKey string
			srcID  int
		}
		byInput := make(map[sibKey][]*vmCluster)
		var sibOrder []sibKey
		for _, c := range clusters {
			if c.dead || c.dimKey == "" {
				continue
			}
			seenIn := make(map[int]bool)
			for _, mID := range c.members {
				for _, in := range g.Nodes[mID].Inputs {
					if nodeToCluster[in.ID] == c {
						continue
					}
					src, mode, _, _, _, rOK := resolveElemVMExternalInput(in, c.shape, c.domain)
					if !rOK || mode == ptx.ElemVMModeScalar || isConstExpr[src.ID] {
						continue
					}
					if seenIn[src.ID] {
						continue
					}
					seenIn[src.ID] = true
					sk := sibKey{dimKey: c.dimKey, srcID: src.ID}
					if _, exists := byInput[sk]; !exists {
						sibOrder = append(sibOrder, sk)
					}
					byInput[sk] = append(byInput[sk], c)
				}
			}
		}
		for _, sk := range sibOrder {
			list := byInput[sk]
			if len(list) < 2 {
				continue
			}
			lead := list[0]
			for _, other := range list[1:] {
				if lead.dead {
					lead = other
					continue
				}
				if tryMerge(lead, other, false) {
					changed = true
				}
			}
		}
		// Also merge small same-shape sibling clusters feeding the exact same downstream consumer
		// (e.g. Gated DeltaNet's beta=Sigmoid(b) and logDecay=negExpA*Softplus(a+dt_bias) feeding
		// FusedLinearAttention) into one multi-output ElemVM kernel launch.
		type consKey struct {
			dimKey string
			consID int
		}
		byConsumer := make(map[consKey][]*vmCluster)
		var consOrder []consKey
		for _, c := range clusters {
			if c.dead {
				continue
			}
			// Allow static tiny/small tensors (<= 4096 elems) or dynamic tensors with tiny trailing dim (<= 256).
			dk := c.dimKey
			if c.shape.IsDynamic() {
				if c.shape.Rank() < 2 || c.shape.Dimensions[c.shape.Rank()-1] <= 0 || c.shape.Dimensions[c.shape.Rank()-1] > 256 {
					continue
				}
				if dk == "" {
					dk = c.shape.String()
				}
			} else if dk == "" || c.shape.Size() > 4096 {
				continue
			}
			seenCons := make(map[int]bool)
			for _, mID := range c.members {
				for _, cid := range consumers[mID] {
					if nodeToCluster[cid] == c || seenCons[cid] {
						continue
					}
					seenCons[cid] = true
					ck := consKey{dimKey: dk, consID: cid}
					if _, exists := byConsumer[ck]; !exists {
						consOrder = append(consOrder, ck)
					}
					byConsumer[ck] = append(byConsumer[ck], c)
				}
			}
		}
		for _, ck := range consOrder {
			list := byConsumer[ck]
			if len(list) < 2 {
				continue
			}
			lead := list[0]
			for _, other := range list[1:] {
				if lead.dead {
					lead = other
					continue
				}
				if tryMerge(lead, other, lead.dimKey == "") {
					changed = true
				}
			}
		}
		if !changed && pass >= 0 {
			break
		}
	}

	// 5. Finalize valid clusters (keep clusters with >= 2 ops or that fold a BroadcastInDim).
	var compiledSpecs []FusedElemVMSpec
	for _, c := range clusters {
		if c.dead {
			continue
		}
		spec, foldedBcast, ok := compileClusterToElemVM(g, state, consumers, capturedBy, c.members, c.shape, c.domain)
		if !ok {
			continue
		}
		if len(spec.MemberIDs) < 2 && !foldedBcast {
			continue
		}
		compiledSpecs = append(compiledSpecs, spec)
	}
	if len(compiledSpecs) == 0 {
		return false
	}

	slices.SortFunc(compiledSpecs, func(a, b FusedElemVMSpec) int {
		return a.MemberIDs[len(a.MemberIDs)-1] - b.MemberIDs[len(b.MemberIDs)-1]
	})

	// 6. Horizontal Multi-Tensor Batching.
	batchedIdx := make([]bool, len(compiledSpecs))
	type multiGroupKey struct {
		prog       ptx.ElemVMProgram
		numInputs  int
		numOutputs int
	}
	multiGroups := make(map[multiGroupKey][]int)
	var multiGroupOrder []multiGroupKey

	for idx, spec := range compiledSpecs {
		if spec.Shape.IsDynamic() {
			continue
		}
		n := spec.Shape.Size()
		if n <= 0 || n > maxMultiElemVMElements || len(spec.OutIDs) > ptx.ElemVMMultiMaxOut {
			continue
		}
		modesOK := true
		for i := range spec.NumInputs {
			m := spec.Prog.InModes[i]
			if m != ptx.ElemVMModeFull && m != ptx.ElemVMModeScalar {
				modesOK = false
				break
			}
		}
		if !modesOK {
			continue
		}
		gk := multiGroupKey{
			prog:       spec.Prog,
			numInputs:  spec.NumInputs,
			numOutputs: len(spec.OutIDs),
		}
		if _, exists := multiGroups[gk]; !exists {
			multiGroupOrder = append(multiGroupOrder, gk)
		}
		multiGroups[gk] = append(multiGroups[gk], idx)
	}

	commitSingle := func(spec FusedElemVMSpec) {
		leadID := spec.MemberIDs[len(spec.MemberIDs)-1]
		lead := g.Nodes[leadID]
		leadInputs := make([]*Node, len(spec.InputIDs))
		for i, id := range spec.InputIDs {
			leadInputs[i] = g.Nodes[id]
		}
		lead.Inputs = leadInputs
		if state.FusedElemVM == nil {
			state.FusedElemVM = make(map[int]FusedElemVMSpec)
		}
		state.FusedElemVM[leadID] = spec
		for _, mID := range spec.MemberIDs {
			if mID == leadID {
				continue
			}
			g.Nodes[mID].Inputs = nil
			if state.ElemVMSkipped == nil {
				state.ElemVMSkipped = make(map[int]int)
			}
			state.ElemVMSkipped[mID] = leadID
		}
	}

	for _, gk := range multiGroupOrder {
		idxs := multiGroups[gk]
		if len(idxs) < 2 {
			continue
		}
		usedInGroup := make([]bool, len(idxs))
		for start := 0; start < len(idxs); start++ {
			if usedInGroup[start] {
				continue
			}
			chunk := []int{idxs[start]}
			chunkPos := []int{start}
			for j := start + 1; j < len(idxs) && len(chunk) < ptx.ElemVMMultiMaxItems; j++ {
				if usedInGroup[j] {
					continue
				}
				cand := append(slices.Clone(chunk), idxs[j])
				if _, ok := tryBuildMultiElemVM(consumers, capturedBy, compiledSpecs, cand); ok {
					chunk = cand
					chunkPos = append(chunkPos, j)
				}
			}
			if len(chunk) < 2 {
				continue
			}
			mspec, ok := tryBuildMultiElemVM(consumers, capturedBy, compiledSpecs, chunk)
			if !ok {
				continue
			}
			for _, p := range chunkPos {
				usedInGroup[p] = true
				batchedIdx[idxs[p]] = true
			}
			leadID := mspec.AllMemberIDs[len(mspec.AllMemberIDs)-1]
			nodeToLeadIn := make(map[int]int, 32)
			var leadInputs []*Node
			addLeadIn := func(nodeID int) int {
				if pos, exists := nodeToLeadIn[nodeID]; exists {
					return pos
				}
				pos := len(leadInputs)
				nodeToLeadIn[nodeID] = pos
				leadInputs = append(leadInputs, g.Nodes[nodeID])
				return pos
			}
			for slot := range mspec.NumProgIn {
				if mspec.VarSlotMap[slot] == ptx.ElemVMSharedSlotMark {
					sharedNodeID := compiledSpecs[chunk[0]].InputIDs[slot]
					mspec.SharedInSlot[slot] = addLeadIn(sharedNodeID)
				} else {
					mspec.SharedInSlot[slot] = -1
				}
			}
			for itemI, specIdx := range chunk {
				sp := compiledSpecs[specIdx]
				varSlots := make([]int, 0, ptx.ElemVMMultiMaxIn)
				for slot := range sp.NumInputs {
					if mspec.VarSlotMap[slot] != ptx.ElemVMSharedSlotMark {
						varSlots = append(varSlots, addLeadIn(sp.InputIDs[slot]))
					}
				}
				mspec.Items[itemI].VarInSlots = varSlots
			}

			g.Nodes[leadID].Inputs = leadInputs
			if state.FusedMultiElemVM == nil {
				state.FusedMultiElemVM = make(map[int]FusedMultiElemVMSpec)
			}
			state.FusedMultiElemVM[leadID] = mspec
			for _, mID := range mspec.AllMemberIDs {
				if mID == leadID {
					continue
				}
				g.Nodes[mID].Inputs = nil
				if state.ElemVMSkipped == nil {
					state.ElemVMSkipped = make(map[int]int)
				}
				state.ElemVMSkipped[mID] = leadID
			}
		}
	}

	for idx, spec := range compiledSpecs {
		if !batchedIdx[idx] {
			commitSingle(spec)
		}
	}
	return true
}

func tryBuildMultiElemVM(
	consumers [][]int,
	capturedBy [][]int,
	allSpecs []FusedElemVMSpec,
	chunk []int,
) (FusedMultiElemVMSpec, bool) {
	first := allSpecs[chunk[0]]
	numProgIn := first.NumInputs

	var varSlotMap [ptx.ElemVMMaxInputs]uint8
	for i := range varSlotMap {
		varSlotMap[i] = ptx.ElemVMSharedSlotMark
	}
	numVar := 0
	for slot := range numProgIn {
		sharedID := first.InputIDs[slot]
		allSame := true
		for _, idx := range chunk[1:] {
			if allSpecs[idx].InputIDs[slot] != sharedID {
				allSame = false
				break
			}
		}
		if !allSame {
			if numVar >= ptx.ElemVMMultiMaxIn {
				return FusedMultiElemVMSpec{}, false
			}
			varSlotMap[slot] = uint8(numVar)
			numVar++
		}
	}

	var allMembers []int
	for _, idx := range chunk {
		allMembers = append(allMembers, allSpecs[idx].MemberIDs...)
	}
	slices.Sort(allMembers)
	batchExecStep := allMembers[len(allMembers)-1]
	memSet := make(map[int]struct{}, len(allMembers))
	for _, id := range allMembers {
		memSet[id] = struct{}{}
	}

	for _, idx := range chunk {
		sp := allSpecs[idx]
		for _, inID := range sp.InputIDs {
			if _, inChunk := memSet[inID]; inChunk {
				return FusedMultiElemVMSpec{}, false
			}
		}
		for _, id := range sp.MemberIDs {
			for _, cid := range consumers[id] {
				if _, inChunk := memSet[cid]; !inChunk && cid <= batchExecStep {
					return FusedMultiElemVMSpec{}, false
				}
			}
			for _, capID := range capturedBy[id] {
				if capID <= batchExecStep {
					return FusedMultiElemVMSpec{}, false
				}
			}
		}
	}

	items := make([]FusedMultiElemVMItem, len(chunk))
	for i, idx := range chunk {
		sp := allSpecs[idx]
		prefs := make([][]int, len(sp.OutIDs))
		for outSlot, slots := range sp.ReusePrefs {
			ids := make([]int, len(slots))
			for k, s := range slots {
				ids[k] = sp.InputIDs[s]
			}
			prefs[outSlot] = ids
		}
		var fullIDs []int
		for slot, inID := range sp.InputIDs {
			if sp.Prog.InModes[slot] == ptx.ElemVMModeFull {
				fullIDs = append(fullIDs, inID)
			}
		}
		items[i] = FusedMultiElemVMItem{
			Shape:      sp.Shape.Clone(),
			N:          uint32(sp.Shape.Size()),
			InFullIDs:  fullIDs,
			OutIDs:     slices.Clone(sp.OutIDs),
			OutShapes:  slices.Clone(sp.OutShapes),
			ReusePrefs: prefs,
		}
	}

	return FusedMultiElemVMSpec{
		Prog:         first.Prog,
		NumProgIn:    numProgIn,
		VarSlotMap:   varSlotMap,
		Items:        items,
		AllMemberIDs: allMembers,
	}, true
}
