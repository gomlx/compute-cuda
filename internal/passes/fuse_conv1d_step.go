// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func init() {
	Register(65, &FuseConv1DStep{})
}

// FusedConv1DStepSpec describes a single-step (S == 1) causal depthwise Conv1D state update +
// K-tap weighted reduction + optional pointwise activation:
//
//	padded       = Concatenate([convState [B, K-1, C], x [B, 1, C]], axis=1)
//	newConvState = Slice(padded, [:, 1:K, :])                  (optional, NewStateOutID >= 0)
//	out          = Act(Reshape(ReduceSum(Mul(padded, w), 1)))  (leadID = OutID)
//
// Anchored at leadID = OutID with Inputs = [convState, x, weight]. All 3 inputs precede OutID,
// and every consumer of NewStateOutID (if present) is verified to appear after OutID.
// When convState is uniquely owned / donated, the kernel updates convState in-place.
type FusedConv1DStepSpec struct {
	B             int
	K             int // kernel size (2..8)
	C             int
	ConvStateID   int
	XID           int
	WeightID      int
	OutID         int // == leadID
	NewStateOutID int // -1 if convState output is not requested
	ActType       compute.ActivationType
	XConcatCount  int    // 0 = single x input; 2 or 3 = absorbed Concatenate([x0, x1(, x2)], axis=2)
	XConcatDims   [3]int // channel widths of absorbed concat slices
}

// OutIDs returns all live output node IDs written by this fused op.
func (s FusedConv1DStepSpec) OutIDs() []int {
	if s.NewStateOutID >= 0 {
		return []int{s.OutID, s.NewStateOutID}
	}
	return []int{s.OutID}
}

// FuseConv1DStep fuses S == 1 causal depthwise 1D convolution (state shift + K-tap dot +
// optional activation) into a single vectorized CUDA kernel with in-place convState reuse.
type FuseConv1DStep struct{}

func (*FuseConv1DStep) Name() string { return "FuseConv1DStep" }

func (*FuseConv1DStep) Apply(g *Graph, state *State) bool {
	nNodes := len(g.Nodes)
	if nNodes < 3 {
		return false
	}

	isConstExpr := ComputeConstExprMask(g, state)
	useCount := state.CountUses(g)
	consumers := make([][]int, nNodes)
	capturedBy := make([][]int, nNodes)
	for step, node := range g.Nodes {
		if !state.Live[step] {
			continue
		}
		for _, in := range node.Inputs {
			consumers[in.ID] = append(consumers[in.ID], step)
		}
		for _, capList := range node.ClosureCaptures {
			for _, capNode := range capList {
				capturedBy[capNode.ID] = append(capturedBy[capNode.ID], step)
			}
		}
	}

	// unwrapWeight extracts a contiguous [1, K, C] or [K, C] weight tensor (possibly broadcast
	// from [1, K, C] or [K, C] to [B, K, C]) with matching float dtype.
	unwrapWeight := func(w *Node, B, K, C int, workDT dtypes.DType) (*Node, bool) {
		if w == nil || !w.Shape.Ok() || w.Shape.IsDynamic() || w.Shape.DType != workDT {
			return nil, false
		}
		if w.OpType == compute.OpTypeBroadcastInDim && len(w.Inputs) == 1 {
			bp, ok := w.Data.(BroadcastAxesProvider)
			if !ok {
				return nil, false
			}
			src := w.Inputs[0]
			axes := bp.GetBroadcastAxes()
			if src.Shape.DType == workDT && !src.Shape.IsDynamic() {
				if src.Shape.Rank() == 3 && src.Shape.Dimensions[0] == 1 && src.Shape.Dimensions[1] == K && src.Shape.Dimensions[2] == C &&
					len(axes) == 3 && axes[0] == 0 && axes[1] == 1 && axes[2] == 2 {
					return src, true
				}
				if src.Shape.Rank() == 2 && src.Shape.Dimensions[0] == K && src.Shape.Dimensions[1] == C &&
					len(axes) == 2 && axes[0] == 1 && axes[1] == 2 {
					return src, true
				}
			}
			return nil, false
		}
		if w.Shape.Rank() == 3 && w.Shape.Dimensions[0] == 1 && w.Shape.Dimensions[1] == K && w.Shape.Dimensions[2] == C {
			return w, true
		}
		if B == 1 && w.Shape.Rank() == 3 && w.Shape.Dimensions[0] == 1 && w.Shape.Dimensions[1] == K && w.Shape.Dimensions[2] == C {
			return w, true
		}
		return nil, false
	}

	modified := false
	for step, concatNode := range g.Nodes {
		if !state.Live[step] || concatNode.ParentNode != nil || concatNode.IsCaptured || concatNode.IsMultiOutput {
			continue
		}
		if isConstExpr[step] || state.IsOutput[step] || len(capturedBy[step]) > 0 {
			continue
		}
		if concatNode.OpType != compute.OpTypeConcatenate || len(concatNode.Inputs) != 2 {
			continue
		}
		ap, okAP := concatNode.Data.(AxisProvider)
		if !okAP || ap.GetAxis() != 1 {
			continue
		}
		if !concatNode.Shape.Ok() || concatNode.Shape.IsDynamic() || concatNode.Shape.Rank() != 3 {
			continue
		}
		dt := concatNode.Shape.DType
		if dt != dtypes.Float32 && dt != dtypes.Float16 && dt != dtypes.BFloat16 {
			continue
		}
		B, K, C := concatNode.Shape.Dimensions[0], concatNode.Shape.Dimensions[1], concatNode.Shape.Dimensions[2]
		if B <= 0 || K < 2 || K > 8 || C <= 0 {
			continue
		}
		convState := concatNode.Inputs[0]
		xNode := concatNode.Inputs[1]
		if !convState.Shape.Ok() || !xNode.Shape.Ok() || convState.Shape.IsDynamic() || xNode.Shape.IsDynamic() {
			continue
		}
		if convState.Shape.DType != dt || xNode.Shape.DType != dt {
			continue
		}
		if convState.Shape.Rank() != 3 || xNode.Shape.Rank() != 3 {
			continue
		}
		if convState.Shape.Dimensions[0] != B || convState.Shape.Dimensions[1] != K-1 || convState.Shape.Dimensions[2] != C {
			continue
		}
		if xNode.Shape.Dimensions[0] != B || xNode.Shape.Dimensions[1] != 1 || xNode.Shape.Dimensions[2] != C {
			continue
		}

		// Inspect all consumers of concatNode: expect optional Slice([:, 1:K, :]) and exactly one Mul/Convert path.
		var sliceNode, convConsumer *Node
		validConsumers := true
		for _, cid := range consumers[step] {
			cn := g.Nodes[cid]
			if !state.Live[cid] {
				continue
			}
			if cn.OpType == compute.OpTypeSlice && len(cn.Inputs) == 1 && sliceNode == nil &&
				cn.ParentNode == nil && !cn.IsCaptured && !cn.IsMultiOutput {
				sp, okSP := cn.Data.(SliceParams)
				if okSP && len(sp.Starts) == 3 && len(sp.Limits) == 3 && len(sp.Strides) == 3 &&
					sp.Starts[0] == 0 && sp.Starts[1] == 1 && sp.Starts[2] == 0 &&
					sp.Limits[0] == B && sp.Limits[1] == K && sp.Limits[2] == C &&
					sp.Strides[0] == 1 && sp.Strides[1] == 1 && sp.Strides[2] == 1 {
					sliceNode = cn
					continue
				}
			}
			if convConsumer == nil {
				convConsumer = cn
				continue
			}
			validConsumers = false
			break
		}
		if !validConsumers || convConsumer == nil {
			continue
		}

		// Optional ConvertDType(padded, Float32) for half-precision inputs.
		workDT := dt
		mulCand := convConsumer
		paddedW := concatNode
		if convConsumer.OpType == compute.OpTypeConvertDType && len(convConsumer.Inputs) == 1 &&
			convConsumer.Shape.DType == dtypes.Float32 && dt != dtypes.Float32 &&
			useCount[convConsumer.ID] == 1 && !state.IsOutput[convConsumer.ID] && len(capturedBy[convConsumer.ID]) == 0 &&
			len(consumers[convConsumer.ID]) == 1 {
			workDT = dtypes.Float32
			paddedW = convConsumer
			mulCand = g.Nodes[consumers[convConsumer.ID][0]]
		}

		// Expect Mul(paddedW, wRow) -> ReduceSum(axis=1).
		if !state.Live[mulCand.ID] || mulCand.OpType != compute.OpTypeMul || len(mulCand.Inputs) != 2 ||
			useCount[mulCand.ID] != 1 || state.IsOutput[mulCand.ID] || len(capturedBy[mulCand.ID]) > 0 ||
			len(consumers[mulCand.ID]) != 1 {
			continue
		}
		if _, isAM := state.FusedActMul[mulCand.ID]; isAM {
			continue
		}
		var wRaw *Node
		if mulCand.Inputs[0].ID == paddedW.ID {
			wRaw = mulCand.Inputs[1]
		} else if mulCand.Inputs[1].ID == paddedW.ID {
			wRaw = mulCand.Inputs[0]
		} else {
			continue
		}
		wNode, okW := unwrapWeight(wRaw, B, K, C, workDT)
		if !okW {
			continue
		}

		redNode := g.Nodes[consumers[mulCand.ID][0]]
		if !state.Live[redNode.ID] || redNode.OpType != compute.OpTypeReduceSum || len(redNode.Inputs) != 1 ||
			redNode.ParentNode != nil || redNode.IsCaptured || redNode.IsMultiOutput {
			continue
		}
		rp, okRP := redNode.Data.(ReduceParams)
		if !okRP || rp.HasPostScale || len(rp.Axes) != 1 || rp.Axes[0] != 1 {
			continue
		}
		if !redNode.Shape.Equal(shapes.Make(workDT, B, C)) {
			continue
		}

		// Optional ConvertDType(redNode, dt) when workDT != dt.
		cur := redNode
		if workDT != dt {
			if useCount[cur.ID] != 1 || state.IsOutput[cur.ID] || len(capturedBy[cur.ID]) > 0 || len(consumers[cur.ID]) != 1 {
				continue
			}
			castNode := g.Nodes[consumers[cur.ID][0]]
			if !state.Live[castNode.ID] || castNode.OpType != compute.OpTypeConvertDType || len(castNode.Inputs) != 1 ||
				castNode.Shape.DType != dt {
				continue
			}
			cur = castNode
		}

		// Optional Reshape([B, C] -> [B, 1, C]).
		if useCount[cur.ID] == 1 && !state.IsOutput[cur.ID] && len(capturedBy[cur.ID]) == 0 && len(consumers[cur.ID]) == 1 {
			rCand := g.Nodes[consumers[cur.ID][0]]
			if state.Live[rCand.ID] && rCand.OpType == compute.OpTypeReshape && len(rCand.Inputs) == 1 &&
				rCand.ParentNode == nil && !rCand.IsCaptured && !rCand.IsMultiOutput &&
				rCand.Shape.Equal(shapes.Make(dt, B, 1, C)) {
				cur = rCand
			}
		}

		// Optional trailing pointwise FusedActivation (e.g. SiLU).
		actType := compute.ActivationNone
		if useCount[cur.ID] == 1 && !state.IsOutput[cur.ID] && len(capturedBy[cur.ID]) == 0 && len(consumers[cur.ID]) == 1 {
			aCand := g.Nodes[consumers[cur.ID][0]]
			if state.Live[aCand.ID] && aCand.OpType == compute.OpTypeFusedActivation && len(aCand.Inputs) == 1 &&
				aCand.ParentNode == nil && !aCand.IsCaptured && !aCand.IsMultiOutput &&
				aCand.Shape.Equal(cur.Shape) {
				apCfg := aCand.Data.(FusedActivationParams).Cfg
				if apCfg.Type != compute.ActivationSwiGLU &&
					!(apCfg.Type == compute.ActivationSoftplus && apCfg.EffectiveBeta() != 1.0) &&
					apCfg.Type >= compute.ActivationNone && apCfg.Type <= compute.ActivationRelu2 {
					actType = apCfg.Type
					cur = aCand
				}
			}
		}

		leadID := cur.ID
		// Verify topological order: all inputs precede leadID, and all consumers/captures of sliceNode follow leadID.
		if convState.ID >= leadID || xNode.ID >= leadID || wNode.ID >= leadID {
			continue
		}
		newStateOutID := -1
		if sliceNode != nil {
			sliceOK := true
			for _, cid := range consumers[sliceNode.ID] {
				if cid <= leadID {
					sliceOK = false
					break
				}
			}
			for _, capID := range capturedBy[sliceNode.ID] {
				if capID <= leadID {
					sliceOK = false
					break
				}
			}
			if !sliceOK {
				continue
			}
			newStateOutID = sliceNode.ID
		}

		// Optional absorption of a single-consumer channel Concatenate([x0, x1(, x2)], axis=2)
		// feeding xNode (e.g. Gated DeltaNet / Dory2.0 Concatenate([v, k, q], axis=2)).
		var xConcatCount int
		var xConcatDims [3]int
		leadInputs := []*Node{convState, xNode, wNode}
		if state.Live[xNode.ID] && xNode.OpType == compute.OpTypeConcatenate &&
			(len(xNode.Inputs) == 2 || len(xNode.Inputs) == 3) &&
			useCount[xNode.ID] == 1 && !state.IsOutput[xNode.ID] && len(capturedBy[xNode.ID]) == 0 &&
			xNode.ParentNode == nil && !xNode.IsCaptured && !xNode.IsMultiOutput && !isConstExpr[xNode.ID] {
			if xAP, okXAP := xNode.Data.(AxisProvider); okXAP && xAP.GetAxis() == 2 {
				allSlicesOK := true
				sumC := 0
				for i, sx := range xNode.Inputs {
					if !sx.Shape.Ok() || sx.Shape.IsDynamic() || sx.Shape.DType != dt ||
						sx.Shape.Rank() != 3 || sx.Shape.Dimensions[0] != B || sx.Shape.Dimensions[1] != 1 ||
						sx.Shape.Dimensions[2] <= 0 || sx.ID >= leadID {
						allSlicesOK = false
						break
					}
					xConcatDims[i] = sx.Shape.Dimensions[2]
					sumC += sx.Shape.Dimensions[2]
				}
				if allSlicesOK && sumC == C {
					xConcatCount = len(xNode.Inputs)
					leadInputs = []*Node{convState, xNode.Inputs[0], wNode}
					for i := 1; i < xConcatCount; i++ {
						leadInputs = append(leadInputs, xNode.Inputs[i])
					}
					xNode.Inputs = nil
					state.Live[xNode.ID] = false
				}
			}
		}

		// Commit fusion anchored at leadID.
		g.Nodes[leadID].Inputs = leadInputs
		if sliceNode != nil {
			g.Nodes[sliceNode.ID].Inputs = nil
			if state.Conv1DStepSkipped == nil {
				state.Conv1DStepSkipped = make(map[int]int)
			}
			state.Conv1DStepSkipped[sliceNode.ID] = leadID
		}
		if state.FusedConv1DStep == nil {
			state.FusedConv1DStep = make(map[int]FusedConv1DStepSpec)
		}
		state.FusedConv1DStep[leadID] = FusedConv1DStepSpec{
			B:             B,
			K:             K,
			C:             C,
			ConvStateID:   convState.ID,
			XID:           leadInputs[1].ID,
			WeightID:      wNode.ID,
			OutID:         leadID,
			NewStateOutID: newStateOutID,
			ActType:       actType,
			XConcatCount:  xConcatCount,
			XConcatDims:   xConcatDims,
		}
		modified = true
	}
	return modified
}
