// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"math/bits"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
)

// MaxMergedDenseSiblings is the maximum number of sibling FusedDense projections merged into
// a single cuBLAS GEMM + fused_split_multi launch (matches ptx.SplitMultiSpec arrays of size 4).
const MaxMergedDenseSiblings = 4

// MaxHalfMultiDenseSiblings is the maximum number of sibling zero-copy FP16/BF16 FusedDense
// projections merged into a single M=1 GEMV (matches ptx.HalfMultiDenseArgs arrays of size 6,
// e.g. Dory2.0 GDP's 6 projections v_proj, k_proj, q_proj, z_proj, b_proj, a_proj).
const MaxHalfMultiDenseSiblings = 6

func init() {
	Register(85, &FuseSiblingDense{})
}

// FusedGatedDenseSpec describes a fused gated MLP projection:
//
//	merged = x @ [W_gate; W_up]^T   ([M, 2*HalfDim])
//	out    = act(merged[:, :HalfDim]) * merged[:, HalfDim:]
//
// Supports floating-point FusedDense, GGML-quantized, and zero-copy packed QuantFP4 weights.
type FusedGatedDenseSpec struct {
	ActType         compute.ActivationType
	Layout          compute.DenseLayout
	InDim           int
	HalfDim         int
	IsGGML          bool
	IsFP4           bool
	GGMLType        compute.GGMLQuantType
	WBytesPerRow    int
	QuantizedMatmul bool
	FP4PackedDType  dtypes.DType
	FP4WSRowBlk     int
	FP4WSColBlk     int
	FP4WSNumColBlks int
}

// FusedMultiDenseSpec describes 2..4 sibling FusedDense, GGML FusedQuantizedDense,
// zero-copy packed 4-bit QuantLinear, or zero-copy packed QuantFP4 projections sharing input x.
type FusedMultiDenseSpec struct {
	MemberIDs               []int
	MemberDims              []int
	Layout                  compute.DenseLayout
	InDim                   int
	TotalOut                int
	HasBias                 bool
	IsGGML                  bool
	IsLinear4Bit            bool
	IsFP4                   bool
	Linear4BitPerMemberArgs int
	FP4PerMemberArgs        int
	GGMLType                compute.GGMLQuantType
	WBytesPerRow            int
	QuantizedMatmul         bool
}

// FuseSiblingDense merges sibling FusedDense projections sharing the same input x and
// compile-time constant weights into:
//  1. Fused gated MLP (gate + up -> FusedActMul): 1 double-width GEMM + 1 vectorized GLU kernel.
//  2. General multi-RHS sibling dense (e.g., Q + K + V): 1 merged GEMM + 1 vectorized split kernel.
//
// Runs at priority 85 (after FuseActMul at 90 so gated MLPs are already identified, and
// before FuseLayerNormResidual at 80).
type FuseSiblingDense struct{}

func (*FuseSiblingDense) Name() string { return "FuseSiblingDense" }

func (*FuseSiblingDense) Apply(g *Graph, state *State) bool {
	isConstExpr := ComputeConstExprMask(g, state)
	useCount := state.CountUses(g)
	modified := false

	type groupKey struct {
		xID             int
		dtype           dtypes.DType
		xDType          dtypes.DType
		wDType          dtypes.DType
		wsDType         dtypes.DType
		wzDType         dtypes.DType
		biasDType       dtypes.DType
		layout          compute.DenseLayout
		hasBias         bool
		isGGML          bool
		isLinear4Bit    bool
		isFP4           bool
		ggmlType        compute.GGMLQuantType
		quantizedMatmul bool
		wsMode          uint32
		wsBlkShift      uint32
		wzMode          uint32
		wzBlkShift      uint32
		wsRowBlk        int
		wsColBlk        int
		wsNumColBlks    int
		actType         compute.ActivationType
		perMemberArgs   int
		wScaleIdx       int
	}

	var groupOrder []groupKey
	groups := make(map[groupKey][]*Node)

	for step, node := range g.Nodes {
		if !state.Live[step] || len(node.Inputs) < 2 || isConstExpr[step] {
			continue
		}
		var k groupKey
		switch node.OpType {
		case compute.OpTypeFusedDense:
			p := node.Data.(FusedDenseParams)
			if p.Options.Activation.Type != compute.ActivationNone {
				continue
			}
			if !IsFusedFloatDType(node.Shape.DType) {
				continue
			}
			xNode := node.Inputs[0]
			wNode := node.Inputs[1]
			if wNode.OpType != compute.OpTypeConstant || wNode.Shape.Rank() != 2 || wNode.Shape.IsDynamic() {
				continue
			}
			if p.HasBias {
				if len(node.Inputs) < 3 || node.Inputs[2].OpType != compute.OpTypeConstant {
					continue
				}
			}
			if xNode.Shape.Rank() < 2 || xNode.Shape.Dimensions[xNode.Shape.Rank()-1] <= 0 {
				continue
			}
			k = groupKey{
				xID:     xNode.ID,
				dtype:   node.Shape.DType,
				layout:  p.Options.WeightLayout,
				hasBias: p.HasBias,
			}
		case compute.OpTypeFusedQuantizedDense:
			if qInfo, ok := node.Data.(QuantizedDenseGGMLInfo); ok {
				if ggmlType, layout, quantMatmul, ok := qInfo.GGMLSiblingMergeInfo(); ok {
					dt := node.Shape.DType
					if dt != dtypes.Float32 && dt != dtypes.Float16 && dt != dtypes.BFloat16 {
						continue
					}
					xNode := node.Inputs[0]
					wNode := node.Inputs[1]
					if xNode.Shape.DType != dt || xNode.Shape.Rank() < 2 || xNode.Shape.Dimensions[xNode.Shape.Rank()-1] <= 0 {
						continue
					}
					if wNode.OpType != compute.OpTypeConstant || wNode.Shape.Rank() != 2 || wNode.Shape.IsDynamic() || wNode.Shape.DType != dtypes.Uint8 {
						continue
					}
					k = groupKey{
						xID:             xNode.ID,
						dtype:           dt,
						layout:          layout,
						isGGML:          true,
						ggmlType:        ggmlType,
						quantizedMatmul: quantMatmul,
					}
					break
				}
			}
			if fp4Info, ok := node.Data.(QuantizedDenseFP4Info); ok {
				if packedDT, wsRowBlk, wsColBlk, wsNumColBlks, wScaleIdx, biasIdx, actType, ok := fp4Info.FP4SiblingMergeInfo(); ok {
					xNode := node.Inputs[0]
					wNode := node.Inputs[1]
					outDT := node.Shape.DType
					xDT := xNode.Shape.DType
					logicalWDT := wNode.Shape.DType
					if packedDT != dtypes.InvalidDType {
						logicalWDT = packedDT
					}
					if (xDT != dtypes.Float16 && xDT != dtypes.BFloat16 && xDT != dtypes.Float32) ||
						outDT != xDT ||
						(logicalWDT != dtypes.Uint4 && logicalWDT != dtypes.Int4) {
						continue
					}
					if xNode.Shape.Rank() < 2 || wNode.Shape.Rank() != 2 || wNode.Shape.IsDynamic() {
						continue
					}
					inDim := xNode.Shape.Dimensions[xNode.Shape.Rank()-1]
					nOut := node.Shape.Dimensions[node.Shape.Rank()-1]
					if inDim < 16 || inDim%16 != 0 || nOut <= 0 {
						continue
					}
					allReady := true
					for _, inp := range node.Inputs[1:] {
						if inp.OpType != compute.OpTypeConstant && inp.OpType != compute.OpTypeParameter {
							allReady = false
							break
						}
					}
					if !allReady || wScaleIdx >= len(node.Inputs) {
						continue
					}
					wsDT := node.Inputs[wScaleIdx].Shape.DType
					if wsDT != dtypes.Float16 && wsDT != dtypes.BFloat16 && wsDT != dtypes.Float32 {
						continue
					}
					var wsMode, wsBlkShift uint32
					switch {
					case wsRowBlk >= nOut && wsColBlk >= inDim:
						wsMode = 0
					case wsRowBlk == 1 && wsColBlk >= inDim:
						wsMode = 1
					case wsRowBlk == 1 && wsColBlk >= 16 && (wsColBlk&(wsColBlk-1)) == 0:
						wsMode = 2
						wsBlkShift = uint32(bits.TrailingZeros(uint(wsColBlk >> 4)))
					default:
						continue
					}
					var biasDT dtypes.DType
					if biasIdx >= 0 {
						if biasIdx >= len(node.Inputs) {
							continue
						}
						biasDT = node.Inputs[biasIdx].Shape.DType
					}
					k = groupKey{
						xID:           xNode.ID,
						dtype:         outDT,
						xDType:        xDT,
						wDType:        logicalWDT,
						wsDType:       wsDT,
						biasDType:     biasDT,
						layout:        compute.DenseLayoutOutputsInput,
						hasBias:       biasIdx >= 0,
						isFP4:         true,
						wsMode:        wsMode,
						wsBlkShift:    wsBlkShift,
						wsRowBlk:      wsRowBlk,
						wsColBlk:      wsColBlk,
						wsNumColBlks:  wsNumColBlks,
						actType:       actType,
						perMemberArgs: len(node.Inputs) - 1,
						wScaleIdx:     wScaleIdx,
					}
					break
				}
			}
			lInfo, ok := node.Data.(QuantizedDenseLinear4BitInfo)
			if !ok {
				continue
			}
			wsRowBlk, wsColBlk, _, wzRowBlk, wzColBlk, _, wScaleIdx, wZPIdx, biasIdx, actType, quantMatmul, ok := lInfo.Linear4BitSiblingMergeInfo()
			if !ok {
				continue
			}
			xNode := node.Inputs[0]
			wNode := node.Inputs[1]
			outDT := node.Shape.DType
			xDT := xNode.Shape.DType
			wDT := wNode.Shape.DType
			if (xDT != dtypes.Float16 && xDT != dtypes.BFloat16 && xDT != dtypes.Float32) ||
				(outDT != dtypes.Float16 && outDT != dtypes.BFloat16 && outDT != dtypes.Float32) ||
				(wDT != dtypes.Uint4 && wDT != dtypes.Int4) {
				continue
			}
			if xNode.Shape.Rank() < 2 || wNode.Shape.Rank() != 2 || wNode.Shape.IsDynamic() {
				continue
			}
			inDim := xNode.Shape.Dimensions[xNode.Shape.Rank()-1]
			nOut := node.Shape.Dimensions[node.Shape.Rank()-1]
			if inDim < 32 || inDim%32 != 0 || nOut <= 0 {
				continue
			}
			// Require all non-x inputs (w, wScale, wZP, bias) to be Constants or Parameters so
			// moving siblings to the lead node's step preserves topological ordering with zero copying.
			allReady := true
			for _, inp := range node.Inputs[1:] {
				if inp.OpType != compute.OpTypeConstant && inp.OpType != compute.OpTypeParameter {
					allReady = false
					break
				}
			}
			if !allReady || wScaleIdx >= len(node.Inputs) {
				continue
			}
			wsDT := node.Inputs[wScaleIdx].Shape.DType
			if wsDT != dtypes.Float16 && wsDT != dtypes.BFloat16 && wsDT != dtypes.Float32 {
				continue
			}
			var wsMode, wsBlkShift uint32
			switch {
			case wsRowBlk >= nOut && wsColBlk >= inDim:
				wsMode = 0
			case wsRowBlk == 1 && wsColBlk >= inDim:
				wsMode = 1
			case wsRowBlk == 1 && wsColBlk >= 32 && (wsColBlk&(wsColBlk-1)) == 0:
				wsMode = 2
				wsBlkShift = uint32(bits.TrailingZeros(uint(wsColBlk >> 5)))
			default:
				continue
			}
			var wzMode, wzBlkShift uint32
			var wzDT dtypes.DType
			if wZPIdx >= 0 {
				if wZPIdx >= len(node.Inputs) {
					continue
				}
				wzDT = node.Inputs[wZPIdx].Shape.DType
				switch {
				case wzRowBlk >= nOut && wzColBlk >= inDim:
					wzMode = 1
				case wzRowBlk == 1 && wzColBlk >= inDim:
					wzMode = 2
				case wzRowBlk == 1 && wzColBlk >= 32 && (wzColBlk&(wzColBlk-1)) == 0:
					wzMode = 3
					wzBlkShift = uint32(bits.TrailingZeros(uint(wzColBlk >> 5)))
				default:
					continue
				}
			}
			var biasDT dtypes.DType
			if biasIdx >= 0 {
				if biasIdx >= len(node.Inputs) {
					continue
				}
				biasDT = node.Inputs[biasIdx].Shape.DType
			}
			k = groupKey{
				xID:             xNode.ID,
				dtype:           outDT,
				xDType:          xDT,
				wDType:          wDT,
				wsDType:         wsDT,
				wzDType:         wzDT,
				biasDType:       biasDT,
				layout:          compute.DenseLayoutOutputsInput,
				hasBias:         biasIdx >= 0,
				isLinear4Bit:    true,
				quantizedMatmul: quantMatmul,
				wsMode:          wsMode,
				wsBlkShift:      wsBlkShift,
				wzMode:          wzMode,
				wzBlkShift:      wzBlkShift,
				actType:         actType,
				perMemberArgs:   len(node.Inputs) - 1,
			}
		default:
			continue
		}
		if _, exists := groups[k]; !exists {
			groupOrder = append(groupOrder, k)
		}
		groups[k] = append(groups[k], node)
	}

	// Build map from (gateID, upID) -> FusedActMul node for O(1) gated-MLP detection.
	type pairKey struct{ a, b int }
	actMulByInputs := make(map[pairKey]*Node, len(state.FusedActMul))
	for mulID := range state.FusedActMul {
		if !state.Live[mulID] {
			continue
		}
		m := g.Nodes[mulID]
		if len(m.Inputs) == 2 {
			actMulByInputs[pairKey{m.Inputs[0].ID, m.Inputs[1].ID}] = m
		}
	}

	for _, key := range groupOrder {
		sibs := groups[key]
		if len(sibs) < 2 {
			continue
		}

		// 1. Detect gated MLP pairs (gate, up) feeding a single FusedActMul node.
		// Skip for IsLinear4Bit so weights stay zero-copy in place (grouped via FusedMultiDense below).
		// For IsFP4, weights + scales are kept zero-copy in mulNode.Inputs: [x, wGate, wsGate, wUp, wsUp].
		used := make([]bool, len(sibs))
		if !key.hasBias && !key.isLinear4Bit && key.actType == compute.ActivationNone {
			for i := range sibs {
				if used[i] || useCount[sibs[i].ID] != 1 || state.IsOutput[sibs[i].ID] {
					continue
				}
				di := sibs[i]
				ni := di.Shape.Dimensions[di.Shape.Rank()-1]
				for j := range sibs {
					if i == j || used[j] || useCount[sibs[j].ID] != 1 || state.IsOutput[sibs[j].ID] {
						continue
					}
					dj := sibs[j]
					nj := dj.Shape.Dimensions[dj.Shape.Rank()-1]
					if ni != nj || ni <= 0 {
						continue
					}
					mulNode, ok := actMulByInputs[pairKey{di.ID, dj.ID}]
					if !ok {
						continue
					}
					actType, stillActMul := state.FusedActMul[mulNode.ID]
					if !stillActMul {
						continue
					}
					inDim := di.Inputs[0].Shape.Dimensions[di.Inputs[0].Shape.Rank()-1]
					wBytesPerRow := 0
					if key.isGGML {
						wBytesPerRow = di.Inputs[1].Shape.Dimensions[1]
					}
					if state.FusedGatedDense == nil {
						state.FusedGatedDense = make(map[int]FusedGatedDenseSpec)
					}
					spec := FusedGatedDenseSpec{
						ActType:         actType,
						Layout:          key.layout,
						InDim:           inDim,
						HalfDim:         ni,
						IsGGML:          key.isGGML,
						IsFP4:           key.isFP4,
						GGMLType:        key.ggmlType,
						WBytesPerRow:    wBytesPerRow,
						QuantizedMatmul: key.quantizedMatmul,
					}
					if key.isFP4 {
						spec.FP4PackedDType = key.wDType
						spec.FP4WSRowBlk = key.wsRowBlk
						spec.FP4WSColBlk = key.wsColBlk
						spec.FP4WSNumColBlks = key.wsNumColBlks
						mulNode.Inputs = []*Node{
							di.Inputs[0],
							di.Inputs[1], di.Inputs[key.wScaleIdx],
							dj.Inputs[1], dj.Inputs[key.wScaleIdx],
						}
					} else {
						mulNode.Inputs = []*Node{di.Inputs[0], di.Inputs[1], dj.Inputs[1]}
					}
					state.FusedGatedDense[mulNode.ID] = spec
					delete(state.FusedActMul, mulNode.ID)
					state.Live[di.ID] = false
					state.Live[dj.ID] = false
					used[i] = true
					used[j] = true
					modified = true
					break
				}
			}
		}

		// 2. Group remaining siblings (2..4 at a time, e.g. Q + K + V) into FusedMultiDense.
		remaining := make([]*Node, 0, len(sibs))
		for i, s := range sibs {
			if !used[i] {
				remaining = append(remaining, s)
			}
		}
		maxGroup := MaxMergedDenseSiblings
		if !key.isGGML && !key.isLinear4Bit && !key.isFP4 &&
			key.layout == compute.DenseLayoutOutputsInput &&
			(key.dtype == dtypes.Float16 || key.dtype == dtypes.BFloat16) {
			maxGroup = MaxHalfMultiDenseSiblings
		}
		for start := 0; start+1 < len(remaining); start += maxGroup {
			end := min(start+maxGroup, len(remaining))
			chunk := remaining[start:end]
			if len(chunk) < 2 {
				break
			}
			// chunk is already in ascending node.ID order (because we iterated g.Nodes sequentially).
			lead := chunk[0]
			xNode := lead.Inputs[0]
			inDim := xNode.Shape.Dimensions[xNode.Shape.Rank()-1]
			memberIDs := make([]int, len(chunk))
			memberDims := make([]int, len(chunk))
			totalOut := 0
			var newInputs []*Node
			if key.isLinear4Bit || key.isFP4 {
				newInputs = make([]*Node, 0, 1+len(chunk)*key.perMemberArgs)
				newInputs = append(newInputs, xNode)
				for i, s := range chunk {
					nOut := s.Shape.Dimensions[s.Shape.Rank()-1]
					memberIDs[i] = s.ID
					memberDims[i] = nOut
					totalOut += nOut
					newInputs = append(newInputs, s.Inputs[1:]...)
				}
			} else {
				newInputs = make([]*Node, 0, 1+len(chunk)*2)
				newInputs = append(newInputs, xNode)
				for i, s := range chunk {
					nOut := s.Shape.Dimensions[s.Shape.Rank()-1]
					memberIDs[i] = s.ID
					memberDims[i] = nOut
					totalOut += nOut
					newInputs = append(newInputs, s.Inputs[1]) // weight_i
				}
				if key.hasBias {
					for _, s := range chunk {
						newInputs = append(newInputs, s.Inputs[2]) // bias_i
					}
				}
			}
			lead.Inputs = newInputs
			for _, s := range chunk[1:] {
				s.Inputs = nil
				if state.MultiDenseSkipped == nil {
					state.MultiDenseSkipped = make(map[int]int)
				}
				state.MultiDenseSkipped[s.ID] = lead.ID
			}
			if state.FusedMultiDense == nil {
				state.FusedMultiDense = make(map[int]FusedMultiDenseSpec)
			}
			wBytesPerRow := 0
			if key.isGGML {
				wBytesPerRow = lead.Inputs[1].Shape.Dimensions[1]
			}
			mdSpec := FusedMultiDenseSpec{
				MemberIDs:       memberIDs,
				MemberDims:      memberDims,
				Layout:          key.layout,
				InDim:           inDim,
				TotalOut:        totalOut,
				HasBias:         key.hasBias,
				IsGGML:          key.isGGML,
				IsLinear4Bit:    key.isLinear4Bit,
				IsFP4:           key.isFP4,
				GGMLType:        key.ggmlType,
				WBytesPerRow:    wBytesPerRow,
				QuantizedMatmul: key.quantizedMatmul,
			}
			if key.isLinear4Bit {
				mdSpec.Linear4BitPerMemberArgs = key.perMemberArgs
			} else if key.isFP4 {
				mdSpec.FP4PerMemberArgs = key.perMemberArgs
			}
			state.FusedMultiDense[lead.ID] = mdSpec
			modified = true
		}
	}

	return modified
}
