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

// FusedConv1DStepSpec describes a fused causal depthwise Conv1D state update +
// K-tap convolution + optional pointwise activation for small decode/verify windows (S = 1..8):
//
//	activeState  = convState (or GatherAxis(convHist, iota(K-1)+commitIdx, 1) if HasCommitIdx)
//	x            = x0 (or Concatenate([x0, x1(, x2)], axis=2) if XConcatCount > 0)
//	padded       = Concatenate([activeState [B, K-1, C], x [B, S, C]], axis=1)
//	newConvState = Slice(padded, [:, NewStateStart:NewStateStart+NewStateLen, :]) (optional)
//	out          = Act(Conv1D(padded, w)) -> optional 2/3-way axis-2 channel split (OutSplitCount > 0)
//
// Anchored at leadID with Inputs = [convStateOrHist, x0, weight, (x1..x_{XConcatCount-1}), (commitIdx)].
// When convStateOrHist has the same shape as newConvState and is donated/uniquely owned,
// the kernel updates it in-place (loading all K-1 state taps into registers before writing).
type FusedConv1DStepSpec struct {
	B                 int
	S                 int // sequence length (1..8)
	K                 int // kernel size (2..8)
	C                 int
	StateLen          int // axis-1 length of convState input (>= K-1; > K-1 when history-buffered)
	NewStateStart     int // start offset in padded [0..K-1+S) for newConvState slice
	NewStateLen       int // axis-1 length of newConvState (0 if NewStateOutID < 0)
	ConvStateID       int
	XID               int
	WeightID          int
	OutID             int // single output ID when OutSplitCount == 0 (== leadID)
	NewStateOutID     int // -1 if convState output is not requested
	ActType           compute.ActivationType
	XConcatCount      int    // 0 = single x input; 2 or 3 = absorbed Concatenate([x0, x1(, x2)], axis=2)
	XConcatDims       [3]int // channel widths of absorbed input concat slices
	HasCommitIdx      bool   // true if upstream GatherAxis(convHist, iota(K-1)+commitIdx, 1) was absorbed
	CommitIdxInputIdx int    // index in lead node's Inputs holding scalar commitIdx
	HasWriteOff       bool   // true if downstream DynamicUpdateSlice writes at dynamic axis-1 offset
	WriteOffInputIdx  int    // index in lead node's Inputs holding scalar writeOff (-1 if none)
	OutSplitCount     int    // 0 = single output; 2 or 3 = absorbed axis-2 channel Slices partitioning [0, C)
	OutSplitDims      [3]int // channel widths of absorbed output slices
	OutSplitIDs       [3]int // output node IDs of absorbed output slices (in channel order)
}

// OutIDs returns all live output node IDs written by this fused op.
func (s FusedConv1DStepSpec) OutIDs() []int {
	var ids []int
	if s.OutSplitCount >= 2 {
		ids = append(ids, s.OutSplitIDs[:s.OutSplitCount]...)
	} else {
		ids = append(ids, s.OutID)
	}
	if s.NewStateOutID >= 0 {
		ids = append(ids, s.NewStateOutID)
	}
	return ids
}

// FuseConv1DStep fuses causal depthwise 1D convolution (S = 1..8, state shift + optional history
// GatherAxis + optional 2/3-way input channel Concatenate + K-tap conv + optional activation +
// optional 2/3-way output channel Slice split) into a single vectorized CUDA kernel with in-place
// convState/convHist reuse.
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

	// isIotaRange checks whether n is [0, 1, ..., length-1] (OpTypeIota or OpTypeConstant).
	isIotaRange := func(n *Node, length int) bool {
		if n == nil || !n.Shape.Ok() || n.Shape.IsDynamic() || n.Shape.Rank() != 1 || n.Shape.Dimensions[0] != length {
			return false
		}
		if n.Shape.DType != dtypes.Int32 && n.Shape.DType != dtypes.Int64 {
			return false
		}
		if n.OpType == compute.OpTypeIota {
			return true
		}
		if n.OpType == compute.OpTypeConstant && len(n.ConstBytes) == int(n.Shape.ByteSize()) {
			if n.Shape.DType == dtypes.Int32 {
				for i := range length {
					v := int32(uint32(n.ConstBytes[4*i]) | uint32(n.ConstBytes[4*i+1])<<8 |
						uint32(n.ConstBytes[4*i+2])<<16 | uint32(n.ConstBytes[4*i+3])<<24)
					if int(v) != i {
						return false
					}
				}
				return true
			}
			for i := range length {
				var v uint64
				for b := range 8 {
					v |= uint64(n.ConstBytes[8*i+b]) << (8 * b)
				}
				if int64(v) != int64(i) {
					return false
				}
			}
			return true
		}
		return false
	}

	// peelScalarIdx unwraps BroadcastInDim / Reshape / Identity around a 1-element Int32/Int64 index.
	peelScalarIdx := func(n *Node) (*Node, bool) {
		cur := n
		for range 6 {
			if cur == nil || !cur.Shape.Ok() || cur.Shape.IsDynamic() {
				return nil, false
			}
			if cur.Shape.Size() == 1 && (cur.Shape.DType == dtypes.Int32 || cur.Shape.DType == dtypes.Int64) {
				return cur, true
			}
			if (cur.OpType == compute.OpTypeBroadcastInDim || cur.OpType == compute.OpTypeReshape ||
				cur.OpType == compute.OpTypeIdentity) && len(cur.Inputs) == 1 {
				cur = cur.Inputs[0]
				continue
			}
			return nil, false
		}
		return nil, false
	}

	// matchHistoryGather matches GatherAxis(convHist [B, stLen, C], Add(Iota(padLen), commitIdx), 1).
	matchHistoryGather := func(n *Node, B, padLen, C int, dt dtypes.DType) (histNode, commitIdx *Node, ok bool) {
		if n == nil || !state.Live[n.ID] || n.OpType != compute.OpTypeGather || len(n.Inputs) != 2 ||
			n.ParentNode != nil || n.IsCaptured || n.IsMultiOutput {
			return nil, nil, false
		}
		gm, okGM := n.Data.(Gather2DMutator)
		if !okGM {
			return nil, nil, false
		}
		hist, idx := n.Inputs[0], n.Inputs[1]
		axis, okAxis := gm.SingleAxisGatherAxis(hist.Shape, idx.Shape, n.Shape)
		if !okAxis || axis != 1 {
			return nil, nil, false
		}
		if !hist.Shape.Ok() || hist.Shape.IsDynamic() || hist.Shape.Rank() != 3 ||
			hist.Shape.DType != dt || hist.Shape.Dimensions[0] != B ||
			hist.Shape.Dimensions[1] < padLen || hist.Shape.Dimensions[2] != C {
			return nil, nil, false
		}
		if idx.OpType == compute.OpTypeReshape && len(idx.Inputs) == 1 && idx.Inputs[0].Shape.Rank() == 1 {
			idx = idx.Inputs[0]
		}
		if idx.OpType != compute.OpTypeAdd || len(idx.Inputs) != 2 {
			return nil, nil, false
		}
		a, b := idx.Inputs[0], idx.Inputs[1]
		if isIotaRange(a, padLen) {
			if sc, okSc := peelScalarIdx(b); okSc {
				return hist, sc, true
			}
		} else if isIotaRange(b, padLen) {
			if sc, okSc := peelScalarIdx(a); okSc {
				return hist, sc, true
			}
		}
		return nil, nil, false
	}

	// isConstZeroScalar checks whether n is a constant scalar zero integer.
	isConstZeroScalar := func(n *Node) bool {
		if n == nil || !n.Shape.Ok() || n.Shape.IsDynamic() || n.Shape.Size() != 1 || !n.Shape.DType.IsInt() {
			return false
		}
		if n.OpType != compute.OpTypeConstant || len(n.ConstBytes) == 0 {
			return false
		}
		for _, b := range n.ConstBytes {
			if b != 0 {
				return false
			}
		}
		return true
	}

	// checkActSupported verifies actType is supported by apply_act_f32 in fused.cu.
	checkActSupported := func(cfg compute.ActivationConfig) bool {
		return cfg.Type != compute.ActivationSwiGLU &&
			!(cfg.Type == compute.ActivationSoftplus && cfg.EffectiveBeta() != 1.0) &&
			cfg.Type >= compute.ActivationNone && cfg.Type <= compute.ActivationRelu2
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
		B, padPlusS, C := concatNode.Shape.Dimensions[0], concatNode.Shape.Dimensions[1], concatNode.Shape.Dimensions[2]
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
		if convState.Shape.Dimensions[0] != B || convState.Shape.Dimensions[2] != C ||
			xNode.Shape.Dimensions[0] != B || xNode.Shape.Dimensions[2] != C {
			continue
		}
		km1 := convState.Shape.Dimensions[1]
		S := xNode.Shape.Dimensions[1]
		K := km1 + 1
		if B <= 0 || K < 2 || K > 8 || S < 1 || S > 8 || C <= 0 || km1+S != padPlusS {
			continue
		}

		// Inspect all consumers of concatNode: expect optional Slice([:, start:limit, :]) and exactly one conv consumer.
		var sliceNode, convConsumer *Node
		var newStStart, newStLen int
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
					sp.Starts[0] == 0 && sp.Limits[0] == B &&
					sp.Starts[2] == 0 && sp.Limits[2] == C &&
					sp.Strides[0] == 1 && sp.Strides[1] == 1 && sp.Strides[2] == 1 &&
					sp.Starts[1] >= 0 && sp.Limits[1] > sp.Starts[1] && sp.Limits[1] <= padPlusS {
					sliceNode = cn
					newStStart = sp.Starts[1]
					newStLen = sp.Limits[1] - sp.Starts[1]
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
		opCand := convConsumer
		paddedW := concatNode
		if convConsumer.OpType == compute.OpTypeConvertDType && len(convConsumer.Inputs) == 1 &&
			convConsumer.Shape.DType == dtypes.Float32 && dt != dtypes.Float32 &&
			useCount[convConsumer.ID] == 1 && !state.IsOutput[convConsumer.ID] && len(capturedBy[convConsumer.ID]) == 0 &&
			len(consumers[convConsumer.ID]) == 1 {
			workDT = dtypes.Float32
			paddedW = convConsumer
			opCand = g.Nodes[consumers[convConsumer.ID][0]]
		}

		var wNode *Node
		var cur *Node
		actType := compute.ActivationNone

		if S == 1 && opCand.OpType == compute.OpTypeMul {
			// S == 1 path: Mul(paddedW, wRow) -> ReduceSum(axis=1) [-> ConvertDType] [-> Reshape] [-> FusedActivation].
			if !state.Live[opCand.ID] || len(opCand.Inputs) != 2 ||
				useCount[opCand.ID] != 1 || state.IsOutput[opCand.ID] || len(capturedBy[opCand.ID]) > 0 ||
				len(consumers[opCand.ID]) != 1 {
				continue
			}
			if _, isAM := state.FusedActMul[opCand.ID]; isAM {
				continue
			}
			var wRaw *Node
			if opCand.Inputs[0].ID == paddedW.ID {
				wRaw = opCand.Inputs[1]
			} else if opCand.Inputs[1].ID == paddedW.ID {
				wRaw = opCand.Inputs[0]
			} else {
				continue
			}
			var okW bool
			wNode, okW = unwrapWeight(wRaw, B, K, C, workDT)
			if !okW {
				continue
			}

			redNode := g.Nodes[consumers[opCand.ID][0]]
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

			cur = redNode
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
			if useCount[cur.ID] == 1 && !state.IsOutput[cur.ID] && len(capturedBy[cur.ID]) == 0 && len(consumers[cur.ID]) == 1 {
				rCand := g.Nodes[consumers[cur.ID][0]]
				if state.Live[rCand.ID] && rCand.OpType == compute.OpTypeReshape && len(rCand.Inputs) == 1 &&
					rCand.ParentNode == nil && !rCand.IsCaptured && !rCand.IsMultiOutput &&
					rCand.Shape.Equal(shapes.Make(dt, B, 1, C)) {
					cur = rCand
				}
			}
		} else if opCand.OpType == compute.OpTypeConvGeneral {
			// S = 1..8 ConvGeneral path: 1D NLC depthwise ConvGeneral(paddedW, kernel [K, 1, C]).
			if !state.Live[opCand.ID] || len(opCand.Inputs) != 2 || opCand.Inputs[0].ID != paddedW.ID ||
				opCand.ParentNode != nil || opCand.IsCaptured || opCand.IsMultiOutput {
				continue
			}
			cp, okCP := opCand.Data.(ConvGeneralParams)
			if !okCP || cp.HasBias || cp.HasResidual || cp.HasClamp ||
				cp.ChannelGroupCount != C || cp.BatchGroupCount != 1 {
				continue
			}
			if cp.Axes.InputBatch != 0 || len(cp.Axes.InputSpatial) != 1 || cp.Axes.InputSpatial[0] != 1 || cp.Axes.InputChannels != 2 ||
				cp.Axes.OutputBatch != 0 || len(cp.Axes.OutputSpatial) != 1 || cp.Axes.OutputSpatial[0] != 1 || cp.Axes.OutputChannels != 2 ||
				len(cp.Axes.KernelSpatial) != 1 || cp.Axes.KernelSpatial[0] != 0 || cp.Axes.KernelInputChannels != 1 || cp.Axes.KernelOutputChannels != 2 {
				continue
			}
			if (len(cp.Strides) > 0 && cp.Strides[0] != 1) ||
				(len(cp.Paddings) > 0 && (cp.Paddings[0][0] != 0 || cp.Paddings[0][1] != 0)) ||
				(len(cp.InputDilations) > 0 && cp.InputDilations[0] != 1) ||
				(len(cp.KernelDilations) > 0 && cp.KernelDilations[0] != 1) {
				continue
			}
			if cp.Activation != compute.ActivationNone {
				if cp.Activation == compute.ActivationSwiGLU ||
					(cp.Activation == compute.ActivationSoftplus && cp.ActivationParam != 0 && cp.ActivationParam != 1.0) ||
					cp.Activation < compute.ActivationNone || cp.Activation > compute.ActivationRelu2 {
					continue
				}
				actType = cp.Activation
			}
			kIn := opCand.Inputs[1]
			if !kIn.Shape.Ok() || kIn.Shape.IsDynamic() || kIn.Shape.Rank() != 3 ||
				kIn.Shape.Dimensions[0] != K || kIn.Shape.Dimensions[1] != 1 || kIn.Shape.Dimensions[2] != C ||
				(kIn.Shape.DType != dtypes.Float32 && kIn.Shape.DType != dtypes.Float16 && kIn.Shape.DType != dtypes.BFloat16) {
				continue
			}
			if !opCand.Shape.Equal(shapes.Make(workDT, B, S, C)) {
				continue
			}
			wNode = kIn
			cur = opCand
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
		} else {
			continue
		}

		// Optional trailing pointwise FusedActivation (e.g. SiLU) when not already fused on ConvGeneral.
		if actType == compute.ActivationNone && useCount[cur.ID] == 1 && !state.IsOutput[cur.ID] &&
			len(capturedBy[cur.ID]) == 0 && len(consumers[cur.ID]) == 1 {
			aCand := g.Nodes[consumers[cur.ID][0]]
			if state.Live[aCand.ID] && aCand.OpType == compute.OpTypeFusedActivation && len(aCand.Inputs) == 1 &&
				aCand.ParentNode == nil && !aCand.IsCaptured && !aCand.IsMultiOutput &&
				aCand.Shape.Equal(cur.Shape) {
				apCfg := aCand.Data.(FusedActivationParams).Cfg
				if checkActSupported(apCfg) {
					actType = apCfg.Type
					cur = aCand
				}
			}
		}

		// Optional output channel Slice absorption (2 or 3 contiguous axis-2 slices partitioning [0, C)).
		// Only absorbed when S >= 2 (for S == 1, axis-2 slices are zero-copy views).
		var outSplitCount int
		var outSplitDims [3]int
		var outSplitIDs [3]int
		leadID := cur.ID
		if S >= 2 && cur.Shape.Rank() == 3 && !state.IsOutput[cur.ID] && len(capturedBy[cur.ID]) == 0 {
			var liveCons []*Node
			for _, cid := range consumers[cur.ID] {
				if state.Live[cid] {
					liveCons = append(liveCons, g.Nodes[cid])
				}
			}
			if (len(liveCons) == 2 || len(liveCons) == 3) && len(liveCons) == useCount[cur.ID] {
				type sliceItem struct {
					node  *Node
					start int
					dim   int
				}
				var items []sliceItem
				allOutSlicesOK := true
				for _, cn := range liveCons {
					if cn.OpType != compute.OpTypeSlice || len(cn.Inputs) != 1 ||
						cn.ParentNode != nil || cn.IsCaptured || cn.IsMultiOutput {
						allOutSlicesOK = false
						break
					}
					sp, okSP := cn.Data.(SliceParams)
					if !okSP || len(sp.Starts) != 3 || len(sp.Limits) != 3 || len(sp.Strides) != 3 ||
						sp.Starts[0] != 0 || sp.Limits[0] != B ||
						sp.Starts[1] != 0 || sp.Limits[1] != S ||
						sp.Strides[0] != 1 || sp.Strides[1] != 1 || sp.Strides[2] != 1 ||
						sp.Starts[2] < 0 || sp.Limits[2] <= sp.Starts[2] || sp.Limits[2] > C {
						allOutSlicesOK = false
						break
					}
					items = append(items, sliceItem{node: cn, start: sp.Starts[2], dim: sp.Limits[2] - sp.Starts[2]})
				}
				if allOutSlicesOK {
					// Sort by start offset (insertion sort for 2-3 items).
					for i := 1; i < len(items); i++ {
						for j := i; j > 0 && items[j].start < items[j-1].start; j-- {
							items[j], items[j-1] = items[j-1], items[j]
						}
					}
					pos := 0
					maxID := -1
					for _, it := range items {
						if it.start != pos {
							allOutSlicesOK = false
							break
						}
						pos += it.dim
						if it.node.ID > maxID {
							maxID = it.node.ID
						}
					}
					if allOutSlicesOK && pos == C {
						// Verify all consumers/captures of non-lead output slices follow maxID.
						for _, it := range items {
							if it.node.ID == maxID {
								continue
							}
							for _, cid := range consumers[it.node.ID] {
								if cid <= maxID {
									allOutSlicesOK = false
									break
								}
							}
							for _, capID := range capturedBy[it.node.ID] {
								if capID <= maxID {
									allOutSlicesOK = false
									break
								}
							}
							if !allOutSlicesOK {
								break
							}
						}
						if allOutSlicesOK {
							outSplitCount = len(items)
							for i, it := range items {
								outSplitDims[i] = it.dim
								outSplitIDs[i] = it.node.ID
							}
							leadID = maxID
						}
					}
				}
			}
		}

		// Optional upstream GatherAxis(convHist [B, stLen, C], Add(Iota(K-1), commitIdx), 1) absorption.
		effectiveState := convState
		var commitIdxNode *Node
		hasCommitIdx := false
		if histNode, scNode, okH := matchHistoryGather(convState, B, km1, C, dt); okH {
			effectiveState = histNode
			commitIdxNode = scNode
			hasCommitIdx = true
		}

		// Optional downstream DynamicUpdateSlice(effectiveState, sliceNode [or subSlice], [0, writeOff, 0])
		// absorption for B == 1 history-buffered Conv1D (both bucketed verify zero-offset updates and
		// single-step dynamic-offset updates in LoopDrafter).
		outID := cur.ID
		stateOutNode := sliceNode
		var absorbedStateSlice *Node
		var absorbedSubSlice *Node
		var writeOffNode *Node
		hasWriteOff := false
		if B == 1 && sliceNode != nil &&
			useCount[sliceNode.ID] == 1 && !state.IsOutput[sliceNode.ID] &&
			len(capturedBy[sliceNode.ID]) == 0 && len(consumers[sliceNode.ID]) == 1 {
			updCand := sliceNode
			candStart := newStStart
			candLen := newStLen
			var subCand *Node
			cons0 := g.Nodes[consumers[sliceNode.ID][0]]
			if state.Live[cons0.ID] && cons0.OpType == compute.OpTypeSlice && len(cons0.Inputs) == 1 &&
				cons0.ParentNode == nil && !cons0.IsCaptured && !cons0.IsMultiOutput &&
				useCount[cons0.ID] == 1 && !state.IsOutput[cons0.ID] &&
				len(capturedBy[cons0.ID]) == 0 && len(consumers[cons0.ID]) == 1 {
				if sp, okSP := cons0.Data.(SliceParams); okSP &&
					len(sp.Starts) == 3 && len(sp.Limits) == 3 && len(sp.Strides) == 3 &&
					sp.Starts[0] == 0 && sp.Limits[0] == B &&
					sp.Starts[2] == 0 && sp.Limits[2] == C &&
					sp.Strides[0] == 1 && sp.Strides[1] == 1 && sp.Strides[2] == 1 &&
					sp.Starts[1] >= 0 && sp.Limits[1] > sp.Starts[1] && sp.Limits[1] <= newStLen {
					subCand = cons0
					updCand = cons0
					candStart = newStStart + sp.Starts[1]
					candLen = sp.Limits[1] - sp.Starts[1]
					cons0 = g.Nodes[consumers[cons0.ID][0]]
				}
			}
			dusCand := cons0
			if state.Live[dusCand.ID] && dusCand.OpType == compute.OpTypeDynamicUpdateSlice &&
				len(dusCand.Inputs) == 5 && dusCand.ParentNode == nil &&
				!dusCand.IsCaptured && !dusCand.IsMultiOutput &&
				dusCand.Inputs[0].ID == effectiveState.ID && dusCand.Inputs[1].ID == updCand.ID &&
				dusCand.Shape.Equal(effectiveState.Shape) &&
				isConstZeroScalar(dusCand.Inputs[2]) &&
				isConstZeroScalar(dusCand.Inputs[4]) {
				wOff := dusCand.Inputs[3]
				if isConstZeroScalar(wOff) {
					absorbedStateSlice = sliceNode
					absorbedSubSlice = subCand
					stateOutNode = dusCand
					newStStart = candStart
					newStLen = candLen
				} else if wOff != nil && wOff.Shape.Ok() && !wOff.Shape.IsDynamic() &&
					wOff.Shape.Size() == 1 &&
					(wOff.Shape.DType == dtypes.Int32 || wOff.Shape.DType == dtypes.Int64) &&
					wOff.ID < leadID {
					absorbedStateSlice = sliceNode
					absorbedSubSlice = subCand
					stateOutNode = dusCand
					newStStart = candStart
					newStLen = candLen
					writeOffNode = wOff
					hasWriteOff = true
				}
			}
		}

		newStateOutID := -1
		if stateOutNode != nil {
			newStateOutID = stateOutNode.ID
		}

		// Verify topological order: all inputs precede leadID, and all consumers/captures of
		// non-lead outputs strictly follow leadID (note: if stateOutNode.ID > leadID, all its
		// consumers strictly follow stateOutNode.ID > leadID automatically).
		if effectiveState.ID >= leadID || xNode.ID >= leadID || wNode.ID >= leadID ||
			(hasCommitIdx && commitIdxNode.ID >= leadID) ||
			(hasWriteOff && writeOffNode.ID >= leadID) {
			continue
		}
		topoOK := true
		checkOutConsumersAfterLead := func(oid int) {
			if oid < 0 || oid == leadID {
				return
			}
			for _, cid := range consumers[oid] {
				if cid <= leadID {
					topoOK = false
					return
				}
			}
			for _, capID := range capturedBy[oid] {
				if capID <= leadID {
					topoOK = false
					return
				}
			}
		}
		checkOutConsumersAfterLead(newStateOutID)
		if outSplitCount >= 2 {
			for i := range outSplitCount {
				checkOutConsumersAfterLead(outSplitIDs[i])
			}
		} else {
			checkOutConsumersAfterLead(outID)
		}
		if !topoOK {
			continue
		}

		// Optional absorption of a single-consumer channel Concatenate([x0, x1(, x2)], axis=2)
		// feeding xNode (e.g. Gated DeltaNet / Dory2.0 Concatenate([v, k, q], axis=2)).
		var xConcatCount int
		var xConcatDims [3]int
		leadInputs := []*Node{effectiveState, xNode, wNode}
		if state.Live[xNode.ID] && xNode.OpType == compute.OpTypeConcatenate &&
			(len(xNode.Inputs) == 2 || len(xNode.Inputs) == 3) &&
			useCount[xNode.ID] == 1 && !state.IsOutput[xNode.ID] && len(capturedBy[xNode.ID]) == 0 &&
			xNode.ParentNode == nil && !xNode.IsCaptured && !xNode.IsMultiOutput && !isConstExpr[xNode.ID] {
			if xAP, okXAP := xNode.Data.(AxisProvider); okXAP && xAP.GetAxis() == 2 {
				allSlicesOK := true
				sumC := 0
				for i, sx := range xNode.Inputs {
					if !sx.Shape.Ok() || sx.Shape.IsDynamic() || sx.Shape.DType != dt ||
						sx.Shape.Rank() != 3 || sx.Shape.Dimensions[0] != B || sx.Shape.Dimensions[1] != S ||
						sx.Shape.Dimensions[2] <= 0 || sx.ID >= leadID {
						allSlicesOK = false
						break
					}
					xConcatDims[i] = sx.Shape.Dimensions[2]
					sumC += sx.Shape.Dimensions[2]
				}
				if allSlicesOK && sumC == C {
					xConcatCount = len(xNode.Inputs)
					leadInputs = []*Node{effectiveState, xNode.Inputs[0], wNode}
					for i := 1; i < xConcatCount; i++ {
						leadInputs = append(leadInputs, xNode.Inputs[i])
					}
					xNode.Inputs = nil
					state.Live[xNode.ID] = false
				}
			}
		}

		commitIdxInputIdx := -1
		if hasCommitIdx {
			commitIdxInputIdx = len(leadInputs)
			leadInputs = append(leadInputs, commitIdxNode)
		}
		writeOffInputIdx := -1
		if hasWriteOff {
			writeOffInputIdx = len(leadInputs)
			leadInputs = append(leadInputs, writeOffNode)
		}

		// Commit fusion anchored at leadID.
		g.Nodes[leadID].Inputs = leadInputs
		if absorbedStateSlice != nil {
			g.Nodes[absorbedStateSlice.ID].Inputs = nil
		}
		if absorbedSubSlice != nil {
			g.Nodes[absorbedSubSlice.ID].Inputs = nil
		}
		if stateOutNode != nil && stateOutNode.ID != leadID {
			g.Nodes[stateOutNode.ID].Inputs = nil
			if state.Conv1DStepSkipped == nil {
				state.Conv1DStepSkipped = make(map[int]int)
			}
			state.Conv1DStepSkipped[stateOutNode.ID] = leadID
		}
		if outSplitCount >= 2 {
			if state.Conv1DStepSkipped == nil {
				state.Conv1DStepSkipped = make(map[int]int)
			}
			for i := range outSplitCount {
				oid := outSplitIDs[i]
				if oid != leadID {
					g.Nodes[oid].Inputs = nil
					state.Conv1DStepSkipped[oid] = leadID
				}
			}
			// Disconnect absorbed pre-split output chain so PruneDead removes it.
			g.Nodes[cur.ID].Inputs = nil
		} else if outID != leadID {
			if state.Conv1DStepSkipped == nil {
				state.Conv1DStepSkipped = make(map[int]int)
			}
			g.Nodes[outID].Inputs = nil
			state.Conv1DStepSkipped[outID] = leadID
		}
		if state.FusedConv1DStep == nil {
			state.FusedConv1DStep = make(map[int]FusedConv1DStepSpec)
		}
		state.FusedConv1DStep[leadID] = FusedConv1DStepSpec{
			B:                 B,
			S:                 S,
			K:                 K,
			C:                 C,
			StateLen:          effectiveState.Shape.Dimensions[1],
			NewStateStart:     newStStart,
			NewStateLen:       newStLen,
			ConvStateID:       effectiveState.ID,
			XID:               leadInputs[1].ID,
			WeightID:          wNode.ID,
			OutID:             outID,
			NewStateOutID:     newStateOutID,
			ActType:           actType,
			XConcatCount:      xConcatCount,
			XConcatDims:       xConcatDims,
			HasCommitIdx:      hasCommitIdx,
			CommitIdxInputIdx: commitIdxInputIdx,
			HasWriteOff:       hasWriteOff,
			WriteOffInputIdx:  writeOffInputIdx,
			OutSplitCount:     outSplitCount,
			OutSplitDims:      outSplitDims,
			OutSplitIDs:       outSplitIDs,
		}
		modified = true
	}
	return modified
}
