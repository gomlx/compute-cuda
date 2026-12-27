// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

const (
	// maxFusedElemVMReduceSingleBlockElems caps non-atomic full / low-outSize (< 8) fused
	// reductions so huge reductions never serialize onto a few blocks on a single SM.
	// Full RED_SUM on atomic-add dtypes (Float32/Float64/Int32/Uint32/Int64/Uint64) uses the
	// multi-block `fused_elem_vm_reduce_all_<dom>` kernel and is uncapped.
	maxFusedElemVMReduceSingleBlockElems = 512
)

func init() {
	Register(58, &FuseElemVMReduce{})
}

// FusedElemVMReduceSpec describes a fused point-wise register-VM DAG directly feeding a
// parallel reduction (`fused_elem_vm_reduce_{small,warp,block}_<domain>` in elem_vm_reduce.cu).
//
// Anchored at leadID (the ElemVM's anchor or standalone elementwise producer ID):
//   - All external inputs are aligned 1:1 with lead.Inputs (all with ID < leadID).
//   - Any escaping side outputs (0..ElemVMMaxOutputs) are written via VM_OP_STORE_OUTPUT in Prog
//     at full element coordinates, while ReduceReg is reduced across Axes into ReduceOutID
//     without materializing the reduced intermediate tensor in VRAM.
//   - ReduceOutID is placed in state.ElemVMSkipped[ReduceOutID] = leadID so its original Reduce
//     node is skipped at execution time.
type FusedElemVMReduceSpec struct {
	Prog           ptx.ElemVMProgram
	InShape        shapes.Shape // unreduced elementwise shape
	NumInputs      int
	InputIDs       []int
	SideOutIDs     []int
	SideOutShapes  []shapes.Shape
	SideReusePrefs [][]int // per side-output slot: preferred mode-0 input slot indices
	ReduceOutID    int
	ReduceOutShape shapes.Shape
	ReduceOp       uint32 // ptx.ReduceOp* (normalized to Log* for Bool)
	ReduceReg      uint8  // VM register index holding the reduced value
	ReduceOutDType uint8  // ptx.ElemVMDType* code for ReduceOutShape.DType
	Axes           []int  // reduced axes on InShape
}

// FuseElemVMReduce fuses either:
//  1. An existing FusedElemVM cluster whose output feeds a downstream Reduce* node, or
//  2. A standalone (single-op) eligible elementwise node feeding a Reduce* node
//     (e.g., Abs(w) -> ReduceSum, Mul(w, w) -> ReduceSum, GreaterThan(a, b) -> ReduceLogicalOr)
//
// across all 10 ElemVM domains (all 13 non-complex GoMLX dtypes) and all 10 Reduce* ops.
// Runs at priority 58 (immediately after FuseElementwiseSubgraphs at 60).
type FuseElemVMReduce struct{}

func (*FuseElemVMReduce) Name() string { return "FuseElemVMReduce" }

// elemVMReduceOpCode normalizes op + dtype to the ptx.ReduceOp* code supported by domain.
func elemVMReduceOpCode(op compute.OpType, dt dtypes.DType, domain uint8) (uint32, bool) {
	if dt == dtypes.Bool {
		switch op {
		case compute.OpTypeReduceLogicalAnd, compute.OpTypeReduceBitwiseAnd, compute.OpTypeReduceMin:
			return ptx.ReduceOpLogAnd, true
		case compute.OpTypeReduceLogicalOr, compute.OpTypeReduceBitwiseOr, compute.OpTypeReduceMax:
			return ptx.ReduceOpLogOr, true
		case compute.OpTypeReduceLogicalXor, compute.OpTypeReduceBitwiseXor:
			return ptx.ReduceOpLogXor, true
		default:
			return 0, false
		}
	}
	code, ok := ReduceOpCode(op)
	if !ok {
		return 0, false
	}
	if isElemVMFloatDomain(domain) {
		switch code {
		case ptx.ReduceOpSum, ptx.ReduceOpProd, ptx.ReduceOpMax, ptx.ReduceOpMin:
			return code, true
		default:
			return 0, false
		}
	}
	if isElemVMIntDomain(domain) {
		switch code {
		case ptx.ReduceOpSum, ptx.ReduceOpProd, ptx.ReduceOpMax, ptx.ReduceOpMin,
			ptx.ReduceOpBitAnd, ptx.ReduceOpBitOr, ptx.ReduceOpBitXor:
			return code, true
		default:
			return 0, false
		}
	}
	return 0, false
}

// buildElemVMReduceSpec converts a compiled FusedElemVMSpec and a consuming Reduce node
// into a FusedElemVMReduceSpec by locating the VM register holding reduceSrcID and
// optionally stripping its VM_OP_STORE_OUTPUT instruction when !keepSrcAsSideOut.
func buildElemVMReduceSpec(
	vmSpec FusedElemVMSpec,
	reduceSrcID int,
	redNode *Node,
	axes []int,
	keepSrcAsSideOut bool,
) (FusedElemVMReduceSpec, bool) {
	outDT := redNode.Shape.DType
	outDTCode, dtOK := ptx.ElemVMDTypeCode(outDT)
	if !dtOK {
		return FusedElemVMReduceSpec{}, false
	}
	redOpCode, opOK := elemVMReduceOpCode(redNode.OpType, outDT, vmSpec.Prog.Domain)
	if !opOK {
		return FusedElemVMReduceSpec{}, false
	}

	// Locate reduceSrcID in vmSpec.OutIDs.
	targetSlot := -1
	for s, id := range vmSpec.OutIDs {
		if id == reduceSrcID {
			targetSlot = s
			break
		}
	}
	if targetSlot < 0 {
		return FusedElemVMReduceSpec{}, false
	}

	// Scan trailing VM_OP_STORE_OUTPUT instructions to find reduceReg and rewrite side outputs.
	prog := vmSpec.Prog
	reduceReg := uint8(0xFF)
	var newInsts [ptx.ElemVMMaxInsts]uint32
	newCount := 0
	for pc := range int(prog.NumInsts) {
		inst := prog.Insts[pc]
		op := uint8(inst & 0xFF)
		dst := uint8((inst >> 8) & 0xFF)
		src0 := uint8((inst >> 16) & 0xFF)
		if op == ptx.VMOpStoreOutput {
			if int(dst) == targetSlot {
				reduceReg = src0
				if !keepSrcAsSideOut {
					continue // drop VRAM store for the reduced intermediate
				}
			} else if !keepSrcAsSideOut && int(dst) > targetSlot {
				inst = ptx.EncodeElemVMInst(ptx.VMOpStoreOutput, dst-1, src0, 0)
			}
		}
		newInsts[newCount] = inst
		newCount++
	}
	if reduceReg == 0xFF {
		return FusedElemVMReduceSpec{}, false
	}
	prog.Insts = newInsts
	prog.NumInsts = uint8(newCount)

	var sideOutIDs []int
	var sideOutShapes []shapes.Shape
	var sideReusePrefs [][]int
	var newOutDTypes [ptx.ElemVMMaxOutputs]uint8
	sideIdx := 0
	for s := range vmSpec.OutIDs {
		if s == targetSlot && !keepSrcAsSideOut {
			continue
		}
		sideOutIDs = append(sideOutIDs, vmSpec.OutIDs[s])
		sideOutShapes = append(sideOutShapes, vmSpec.OutShapes[s].Clone())
		sideReusePrefs = append(sideReusePrefs, slices.Clone(vmSpec.ReusePrefs[s]))
		newOutDTypes[sideIdx] = vmSpec.Prog.OutDTypes[s]
		sideIdx++
	}
	prog.OutDTypes = newOutDTypes

	return FusedElemVMReduceSpec{
		Prog:           prog,
		InShape:        vmSpec.Shape.Clone(),
		NumInputs:      vmSpec.NumInputs,
		InputIDs:       slices.Clone(vmSpec.InputIDs),
		SideOutIDs:     sideOutIDs,
		SideOutShapes:  sideOutShapes,
		SideReusePrefs: sideReusePrefs,
		ReduceOutID:    redNode.ID,
		ReduceOutShape: redNode.Shape.Clone(),
		ReduceOp:       redOpCode,
		ReduceReg:      reduceReg,
		ReduceOutDType: outDTCode,
		Axes:           slices.Clone(axes),
	}, true
}

func (*FuseElemVMReduce) Apply(g *Graph, state *State) bool {
	nNodes := len(g.Nodes)
	if nNodes < 2 {
		return false
	}

	isConstExpr := ComputeConstExprMask(g, state)

	// Build live consumer and closure-capture adjacency lists after FuseElementwiseSubgraphs.
	consumers := make([][]int, nNodes)
	capturedBy := make([][]int, nNodes)
	for step, node := range g.Nodes {
		if !state.Live[step] {
			continue
		}
		if _, skipped := state.MultiDenseSkipped[step]; skipped {
			continue
		}
		if _, skipped := state.ElemVMSkipped[step]; skipped {
			continue
		}
		if _, skipped := state.Conv1DStepSkipped[step]; skipped {
			continue
		}
		if _, isC1D := state.FusedConv1DStep[step]; isC1D {
			continue
		}
		if _, skipped := state.LinearAttnHistSkipped[step]; skipped {
			continue
		}
		if _, isLAH := state.FusedLinearAttnHist[step]; isLAH {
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

	// Map each escaping ElemVM output ID -> its FusedElemVM leadID.
	outToElemVMLead := make(map[int]int, len(state.FusedElemVM)*2)
	for leadID, spec := range state.FusedElemVM {
		for _, outID := range spec.OutIDs {
			outToElemVMLead[outID] = leadID
		}
	}
	usedLead := make(map[int]bool)

	modified := false
	for step, redNode := range g.Nodes {
		if !state.Live[step] || redNode.ParentNode != nil || redNode.IsCaptured || redNode.IsMultiOutput {
			continue
		}
		if isConstExpr[step] || !IsReduceOp(redNode.OpType) || len(redNode.Inputs) != 1 {
			continue
		}
		if _, skipped := state.ElemVMSkipped[step]; skipped {
			continue
		}
		if _, skipped := state.Conv1DStepSkipped[step]; skipped {
			continue
		}
		if _, isC1D := state.FusedConv1DStep[step]; isC1D {
			continue
		}
		if _, skipped := state.LinearAttnHistSkipped[step]; skipped {
			continue
		}
		if _, isLAH := state.FusedLinearAttnHist[step]; isLAH {
			continue
		}
		inNode := redNode.Inputs[0]
		if !inNode.Shape.Ok() || !redNode.Shape.Ok() || inNode.Shape.IsDynamic() || redNode.Shape.IsDynamic() {
			continue
		}
		if inNode.Shape.IsZeroSize() || redNode.Shape.IsZeroSize() || inNode.Shape.IsScalar() {
			continue
		}
		if inNode.Shape.Rank() > ptx.MaxBroadcastRank {
			continue
		}
		axes := redNode.Data.(ReduceParams).Axes
		if len(axes) == 0 {
			continue
		}
		outSize := redNode.Shape.Size()
		redSize := inNode.Shape.Size() / outSize
		if redSize <= 1 {
			continue
		}
		canUseAllAtomic := outSize == 1 && redNode.OpType == compute.OpTypeReduceSum &&
			(redNode.Shape.DType == dtypes.Float32 || redNode.Shape.DType == dtypes.Float64 ||
				redNode.Shape.DType == dtypes.Int32 || redNode.Shape.DType == dtypes.Uint32 ||
				redNode.Shape.DType == dtypes.Int64 || redNode.Shape.DType == dtypes.Uint64)
		if !canUseAllAtomic && outSize < 8 && redSize > maxFusedElemVMReduceSingleBlockElems {
			continue
		}

		inID := inNode.ID
		keepSrcAsSideOut := state.IsOutput[inID] || len(capturedBy[inID]) > 0 || len(consumers[inID]) > 1

		// Case A: Producer is an existing FusedElemVM cluster.
		if leadID, isVMOut := outToElemVMLead[inID]; isVMOut {
			if usedLead[leadID] {
				continue
			}
			vmSpec, exists := state.FusedElemVM[leadID]
			if !exists {
				continue
			}
			redSpec, ok := buildElemVMReduceSpec(vmSpec, inID, redNode, axes, keepSrcAsSideOut)
			if !ok {
				continue
			}
			delete(state.FusedElemVM, leadID)
			if state.FusedElemVMReduce == nil {
				state.FusedElemVMReduce = make(map[int]FusedElemVMReduceSpec)
			}
			state.FusedElemVMReduce[leadID] = redSpec
			redNode.Inputs = nil
			if state.ElemVMSkipped == nil {
				state.ElemVMSkipped = make(map[int]int)
			}
			state.ElemVMSkipped[step] = leadID
			usedLead[leadID] = true
			modified = true
			continue
		}

		// Case B: Producer is a standalone single eligible elementwise op (e.g., Abs(w) -> ReduceSum,
		// Mul(w, w) -> ReduceSum, GreaterThan(a, b) -> ReduceLogicalOr).
		if !state.Live[inID] || inNode.ParentNode != nil || inNode.IsCaptured || inNode.IsMultiOutput {
			continue
		}
		if isConstExpr[inID] || usedLead[inID] {
			continue
		}
		if _, ok := state.FusedActMul[inID]; ok {
			continue
		}
		if _, ok := state.FusedGatedDense[inID]; ok {
			continue
		}
		if _, ok := state.FusedMultiDense[inID]; ok {
			continue
		}
		if _, ok := state.MultiDenseSkipped[inID]; ok {
			continue
		}
		if _, ok := state.LayerNormSumSkipped[inID]; ok {
			continue
		}
		if _, ok := state.FusedMultiElemVM[inID]; ok {
			continue
		}
		if _, ok := state.ElemVMSkipped[inID]; ok {
			continue
		}
		if _, ok := state.Conv1DStepSkipped[inID]; ok {
			continue
		}
		if _, ok := state.FusedConv1DStep[inID]; ok {
			continue
		}
		if _, ok := state.LinearAttnHistSkipped[inID]; ok {
			continue
		}
		if _, ok := state.FusedLinearAttnHist[inID]; ok {
			continue
		}
		if _, ok := state.FusedElemVMReduce[inID]; ok {
			continue
		}
		_, nodeDom, opOK := elemVMNodeOp(inNode)
		if !opOK {
			continue
		}
		operandsOK := true
		for _, opIn := range inNode.Inputs {
			if _, _, _, _, _, rOK := resolveElemVMExternalInput(opIn, inNode.Shape, nodeDom); !rOK {
				operandsOK = false
				break
			}
		}
		if !operandsOK {
			continue
		}
		vmSpec, _, ok := compileClusterToElemVM(g, state, consumers, capturedBy, []int{inID}, inNode.Shape, nodeDom)
		if !ok {
			continue
		}
		redSpec, ok := buildElemVMReduceSpec(vmSpec, inID, redNode, axes, keepSrcAsSideOut)
		if !ok {
			continue
		}
		// Wire inNode.Inputs to the compiled VM's external inputs (folding any BroadcastInDim / inline consts).
		leadInputs := make([]*Node, len(redSpec.InputIDs))
		for i, id := range redSpec.InputIDs {
			leadInputs[i] = g.Nodes[id]
		}
		inNode.Inputs = leadInputs
		if state.FusedElemVMReduce == nil {
			state.FusedElemVMReduce = make(map[int]FusedElemVMReduceSpec)
		}
		state.FusedElemVMReduce[inID] = redSpec
		redNode.Inputs = nil
		if state.ElemVMSkipped == nil {
			state.ElemVMSkipped = make(map[int]int)
		}
		state.ElemVMSkipped[step] = inID
		usedLead[inID] = true
		modified = true
	}

	return modified
}
