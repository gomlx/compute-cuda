// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
)

func init() {
	Register(64, &FuseLinearAttnHistory{})
}

// FusedLinearAttnHistSpec describes a fused speculative-verification linear-attention snapshot
// chain: extracts starting state from historyState[commitIdx] (or uses direct initState),
// runs H*M virtual delta-rule steps keeping state S in registers, writes each token's post-update
// state directly into historyOut[tok] (supporting safe in-place donation of historyState), and
// writes token outputs directly to coreOut.
//
// Anchored at leadID = max(OutID, NewStateOutID) with Inputs:
//
//	[qVirt, kVirt, vVirt, gVirt, bVirt, initOrHistState (, commitIdx if HasCommitIdx)]
type FusedLinearAttnHistSpec struct {
	NumTokens         int // H >= 2
	StepsPerToken     int // m >= 1 (e.g. 3 for Dory2.0 GDP)
	KeepLastSubStep   bool
	HasCommitIdx      bool
	CompactQ          bool // q input is compact [B, H, 1, Hk, Dk], active only on sub-step m-1
	CompactG          bool // g input is compact [B, H, 1, Hv], active only on sub-step 0
	BetaApplySigmoid  bool // beta input holds raw pre-sigmoid logits
	GModeSoftplus     bool // g input holds raw a_proj; computes scale[h] * softplus(a + bias[h])
	CommitIdxInputIdx int  // index in lead node's Inputs when HasCommitIdx (-1 if none)
	GBiasInputIdx     int  // index in lead node's Inputs when GModeSoftplus (-1 if none)
	GScaleInputIdx    int  // index in lead node's Inputs when GModeSoftplus (-1 if none)
	UseQKL2Norm       bool
	TiledKVHeads      bool
	QueryScale        float64
	OutID             int
	NewStateOutID     int
}

// OutIDs returns both live output node IDs written by this fused op.
func (s FusedLinearAttnHistSpec) OutIDs() []int {
	return []int{s.OutID, s.NewStateOutID}
}

// FuseLinearAttnHistory collapses H >= 2 chained FusedLinearAttention calls emitted by
// speculative verification with linear-state rollback (Gather(histState, commitIdx) ->
// H x FusedLinearAttention(S=m) -> Stack(states, 0) + Concatenate(outs, 1)) into a single
// register-resident kernel launch with in-place history buffer donation.
type FuseLinearAttnHistory struct{}

func (*FuseLinearAttnHistory) Name() string { return "FuseLinearAttnHistory" }

func (*FuseLinearAttnHistory) Apply(g *Graph, state *State) bool {
	nNodes := len(g.Nodes)
	if nNodes < 8 {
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

	// Build parent -> [proj0, proj1] map for multi-output FusedLinearAttention nodes.
	laProjs := make(map[int][2]*Node)
	for _, node := range g.Nodes {
		if node.ParentNode != nil && node.ParentNode.OpType == compute.OpTypeFusedLinearAttention {
			if node.OutputIdx == 0 || node.OutputIdx == 1 {
				pair := laProjs[node.ParentNode.ID]
				pair[node.OutputIdx] = node
				laProjs[node.ParentNode.ID] = pair
			}
		}
	}

	// isConstZeroTensor checks whether n is a constant all-zero tensor (peeling broadcasts/reshapes).
	var isConstZeroTensor func(n *Node, depth int) bool
	isConstZeroTensor = func(n *Node, depth int) bool {
		if n == nil || depth > 8 {
			return false
		}
		switch n.OpType {
		case compute.OpTypeConstant:
			if len(n.ConstBytes) == 0 {
				return false
			}
			for _, b := range n.ConstBytes {
				if b != 0 {
					return false
				}
			}
			return true
		case compute.OpTypeBroadcastInDim, compute.OpTypeReshape, compute.OpTypeIdentity, compute.OpTypeConvertDType:
			if len(n.Inputs) == 1 {
				return isConstZeroTensor(n.Inputs[0], depth+1)
			}
		}
		return false
	}

	// matchCompactZeroPadLast matches Reshape(Concatenate([zeros(m-1), real(1)], axis=2)) -> [B, S*m, Hk, Dk].
	matchCompactZeroPadLast := func(n *Node, B, S int) (*Node, int, bool) {
		if n == nil || n.OpType != compute.OpTypeReshape || len(n.Inputs) != 1 {
			return nil, 0, false
		}
		cat := n.Inputs[0]
		if cat.OpType != compute.OpTypeConcatenate || len(cat.Inputs) != 2 ||
			!cat.Shape.Ok() || cat.Shape.IsDynamic() || cat.Shape.Rank() != 5 {
			return nil, 0, false
		}
		ap, okAP := cat.Data.(AxisProvider)
		if !okAP || ap.GetAxis() != 2 {
			return nil, 0, false
		}
		m := cat.Shape.Dimensions[2]
		if m < 2 || cat.Shape.Dimensions[0] != B || cat.Shape.Dimensions[1]*m != S {
			return nil, 0, false
		}
		zIn, rIn := cat.Inputs[0], cat.Inputs[1]
		if zIn.Shape.Dimensions[2] != m-1 || rIn.Shape.Dimensions[2] != 1 || rIn.Shape.DType != n.Shape.DType {
			return nil, 0, false
		}
		if !isConstZeroTensor(zIn, 0) {
			return nil, 0, false
		}
		return rIn, m, true
	}

	// matchCompactZeroPadFirst matches Reshape(Concatenate([real(1), zeros(m-1)], axis=2)) -> [B, S*m, Hv].
	matchCompactZeroPadFirst := func(n *Node, B, S int) (*Node, int, bool) {
		if n == nil || n.OpType != compute.OpTypeReshape || len(n.Inputs) != 1 {
			return nil, 0, false
		}
		cat := n.Inputs[0]
		if cat.OpType != compute.OpTypeConcatenate || len(cat.Inputs) != 2 ||
			!cat.Shape.Ok() || cat.Shape.IsDynamic() || cat.Shape.Rank() != 4 {
			return nil, 0, false
		}
		ap, okAP := cat.Data.(AxisProvider)
		if !okAP || ap.GetAxis() != 2 {
			return nil, 0, false
		}
		m := cat.Shape.Dimensions[2]
		if m < 2 || cat.Shape.Dimensions[0] != B || cat.Shape.Dimensions[1]*m != S {
			return nil, 0, false
		}
		rIn, zIn := cat.Inputs[0], cat.Inputs[1]
		if rIn.Shape.Dimensions[2] != 1 || zIn.Shape.Dimensions[2] != m-1 || rIn.Shape.DType != n.Shape.DType {
			return nil, 0, false
		}
		if !isConstZeroTensor(zIn, 0) {
			return nil, 0, false
		}
		return rIn, m, true
	}

	isSupportedFloatDT := func(dt dtypes.DType) bool {
		return dt == dtypes.Float32 || dt == dtypes.Float16 || dt == dtypes.BFloat16
	}

	// matchBetaSigmoid matches [Reshape ->] (Logistic | FusedActivation(Sigmoid)) [-> ConvertDType(F32)]
	// around a contiguous [B*S*Hv] float tensor of raw beta logits.
	matchBetaSigmoid := func(n *Node, totalElems int) (*Node, bool) {
		cur := n
		for range 3 {
			if cur != nil && cur.OpType == compute.OpTypeReshape && len(cur.Inputs) == 1 {
				cur = cur.Inputs[0]
				continue
			}
			break
		}
		if cur == nil || len(cur.Inputs) != 1 {
			return nil, false
		}
		isSig := cur.OpType == compute.OpTypeLogistic
		if !isSig && cur.OpType == compute.OpTypeFusedActivation {
			if ap, ok := cur.Data.(FusedActivationParams); ok && ap.Cfg.Type == compute.ActivationSigmoid {
				isSig = true
			}
		}
		if !isSig {
			return nil, false
		}
		src := cur.Inputs[0]
		if src.OpType == compute.OpTypeConvertDType && len(src.Inputs) == 1 && isSupportedFloatDT(src.Inputs[0].Shape.DType) {
			src = src.Inputs[0]
		}
		if !src.Shape.Ok() || src.Shape.IsDynamic() || !isSupportedFloatDT(src.Shape.DType) || src.Shape.Size() != totalElems {
			return nil, false
		}
		return src, true
	}

	// peelPerHeadVec unwraps a trailing-axis broadcast [..., Hv] -> Hv vector (with Size() == Hv).
	peelPerHeadVec := func(n *Node, Hv int) (*Node, bool) {
		if n == nil || !n.Shape.Ok() || n.Shape.IsDynamic() {
			return nil, false
		}
		if n.OpType == compute.OpTypeBroadcastInDim && len(n.Inputs) == 1 {
			bp, ok := n.Data.(BroadcastAxesProvider)
			if !ok {
				return nil, false
			}
			src := n.Inputs[0]
			axes := bp.GetBroadcastAxes()
			if !src.Shape.Ok() || src.Shape.IsDynamic() || src.Shape.Size() != Hv || !isSupportedFloatDT(src.Shape.DType) {
				return nil, false
			}
			// Verify the Hv dimension of src maps to the last axis of n.
			lastAxis := n.Shape.Rank() - 1
			mappedLast := false
			for i, a := range axes {
				if a == lastAxis && src.Shape.Dimensions[i] == Hv {
					mappedLast = true
					break
				}
			}
			if mappedLast {
				return src, true
			}
			return nil, false
		}
		if n.Shape.Size() == Hv && isSupportedFloatDT(n.Shape.DType) && n.Shape.Dimensions[n.Shape.Rank()-1] == Hv {
			return n, true
		}
		return nil, false
	}

	// matchGSoftplus matches [Reshape ->] Mul(scale[Hv], Softplus(Add(aRaw, bias[Hv]))) for Gated DeltaNet/GDP logDecay.
	matchGSoftplus := func(n *Node, totalElems, Hv int) (rawA, biasVec, scaleVec *Node, ok bool) {
		cur := n
		for range 3 {
			if cur != nil && cur.OpType == compute.OpTypeReshape && len(cur.Inputs) == 1 {
				cur = cur.Inputs[0]
				continue
			}
			break
		}
		if cur == nil || cur.OpType != compute.OpTypeMul || len(cur.Inputs) != 2 {
			return nil, nil, nil, false
		}
		tryPair := func(spCand, scCand *Node) (*Node, *Node, *Node, bool) {
			sc, okSc := peelPerHeadVec(scCand, Hv)
			if !okSc {
				return nil, nil, nil, false
			}
			if spCand == nil || spCand.OpType != compute.OpTypeFusedActivation || len(spCand.Inputs) != 1 {
				return nil, nil, nil, false
			}
			ap, okAP := spCand.Data.(FusedActivationParams)
			if !okAP || ap.Cfg.Type != compute.ActivationSoftplus || ap.Cfg.EffectiveBeta() != 1.0 {
				return nil, nil, nil, false
			}
			addNode := spCand.Inputs[0]
			if addNode == nil || addNode.OpType != compute.OpTypeAdd || len(addNode.Inputs) != 2 {
				return nil, nil, nil, false
			}
			tryAdd := func(aCand, bCand *Node) (*Node, *Node, bool) {
				bv, okB := peelPerHeadVec(bCand, Hv)
				if !okB {
					return nil, nil, false
				}
				src := aCand
				if src.OpType == compute.OpTypeConvertDType && len(src.Inputs) == 1 && isSupportedFloatDT(src.Inputs[0].Shape.DType) {
					src = src.Inputs[0]
				}
				if !src.Shape.Ok() || src.Shape.IsDynamic() || !isSupportedFloatDT(src.Shape.DType) || src.Shape.Size() != totalElems {
					return nil, nil, false
				}
				return src, bv, true
			}
			if ra, bv, okA := tryAdd(addNode.Inputs[0], addNode.Inputs[1]); okA {
				return ra, bv, sc, true
			}
			if ra, bv, okA := tryAdd(addNode.Inputs[1], addNode.Inputs[0]); okA {
				return ra, bv, sc, true
			}
			return nil, nil, nil, false
		}
		if ra, bv, sc, okP := tryPair(cur.Inputs[0], cur.Inputs[1]); okP {
			return ra, bv, sc, true
		}
		return tryPair(cur.Inputs[1], cur.Inputs[0])
	}

	// checkContigSlice verifies that n is a stride-1 axis-1 Slice [start:start+length] of src.
	checkContigSlice := func(n *Node, axis, start, length int) (*Node, bool) {
		if n == nil || !state.Live[n.ID] || n.OpType != compute.OpTypeSlice || len(n.Inputs) != 1 ||
			n.ParentNode != nil || n.IsCaptured || n.IsMultiOutput {
			return nil, false
		}
		sp, ok := n.Data.(SliceParams)
		if !ok {
			return nil, false
		}
		src := n.Inputs[0]
		rank := src.Shape.Rank()
		if len(sp.Starts) != rank || len(sp.Limits) != rank || len(sp.Strides) != rank {
			return nil, false
		}
		for a := range rank {
			if sp.Strides[a] != 1 {
				return nil, false
			}
			if a == axis {
				if sp.Starts[a] != start || sp.Limits[a] != start+length {
					return nil, false
				}
			} else {
				if sp.Starts[a] != 0 || sp.Limits[a] != src.Shape.Dimensions[a] {
					return nil, false
				}
			}
		}
		return src, true
	}

	modified := false
	for step, newRecCat := range g.Nodes {
		if !state.Live[step] || newRecCat.ParentNode != nil || newRecCat.IsCaptured || newRecCat.IsMultiOutput {
			continue
		}
		if isConstExpr[step] || newRecCat.OpType != compute.OpTypeConcatenate || len(newRecCat.Inputs) < 2 {
			continue
		}
		ap, okAP := newRecCat.Data.(AxisProvider)
		if !okAP || ap.GetAxis() != 0 {
			continue
		}
		if !newRecCat.Shape.Ok() || newRecCat.Shape.IsDynamic() || newRecCat.Shape.Rank() != 5 ||
			newRecCat.Shape.DType != dtypes.Float32 {
			continue
		}
		H := len(newRecCat.Inputs)
		if newRecCat.Shape.Dimensions[0] != H || H > 16 {
			continue
		}
		Dk := newRecCat.Shape.Dimensions[3]
		Dv := newRecCat.Shape.Dimensions[4]
		if (Dk != 32 && Dk != 64 && Dk != 128 && Dk != 256) || Dv <= 0 || Dv%4 != 0 {
			continue
		}

		// Trace each slot tok=0..H-1: Reshape([B, Hv, Dk, Dv] -> [1, B, Hv, Dk, Dv]) <- proj1 of FusedLinearAttention.
		laNodes := make([]*Node, H)
		recReshapes := make([]*Node, H)
		chainOK := true
		var refParams FusedLinearAttentionParams
		var stepsPerTok int
		for tok := range H {
			rNode := newRecCat.Inputs[tok]
			if !state.Live[rNode.ID] || rNode.OpType != compute.OpTypeReshape || len(rNode.Inputs) != 1 ||
				useCount[rNode.ID] != 1 || state.IsOutput[rNode.ID] || len(capturedBy[rNode.ID]) > 0 {
				chainOK = false
				break
			}
			stProj := rNode.Inputs[0]
			if stProj.ParentNode == nil || stProj.OutputIdx != 1 ||
				stProj.ParentNode.OpType != compute.OpTypeFusedLinearAttention {
				chainOK = false
				break
			}
			la := stProj.ParentNode
			if !state.Live[la.ID] || state.IsOutput[la.ID] || len(capturedBy[la.ID]) > 0 ||
				state.IsOutput[stProj.ID] || len(capturedBy[stProj.ID]) > 0 {
				chainOK = false
				break
			}
			p, okP := la.Data.(FusedLinearAttentionParams)
			if !okP || !p.ReturnFinalState || p.ChannelDecay ||
				p.LogDecayIdx < 0 || p.BetaIdx < 0 || p.InitStateIdx < 0 ||
				p.AxesLayout != compute.AttentionAxesLayoutBSHD {
				chainOK = false
				break
			}
			qIn := la.Inputs[0]
			if !qIn.Shape.Ok() || qIn.Shape.IsDynamic() || qIn.Shape.Rank() != 4 || qIn.Shape.DType == dtypes.Float64 {
				chainOK = false
				break
			}
			m := qIn.Shape.Dimensions[1]
			if m <= 0 || H*m > 24 {
				chainOK = false
				break
			}
			if tok == 0 {
				refParams = p
				stepsPerTok = m
			} else {
				if m != stepsPerTok || p.UseQKL2Norm != refParams.UseQKL2Norm ||
					p.TiledKVHeads != refParams.TiledKVHeads || p.QueryScale != refParams.QueryScale ||
					p.LogDecayIdx != refParams.LogDecayIdx || p.BetaIdx != refParams.BetaIdx ||
					p.InitStateIdx != refParams.InitStateIdx {
					chainOK = false
					break
				}
				// Verify sequential state hand-off: la[tok].initState == proj1(la[tok-1]).
				prevStProj := laProjs[laNodes[tok-1].ID][1]
				if la.Inputs[p.InitStateIdx].ID != prevStProj.ID {
					chainOK = false
					break
				}
			}
			// Verify proj1 has no unexpected external consumers.
			expectedStUses := 2 // rNode + la[tok+1]
			if tok == H-1 {
				expectedStUses = 1 // rNode only
			}
			if useCount[stProj.ID] != expectedStUses {
				chainOK = false
				break
			}
			laNodes[tok] = la
			recReshapes[tok] = rNode
		}
		if !chainOK {
			continue
		}

		// Verify all 5 per-token inputs (q, k, v, g, b) are contiguous axis-1 slices of 5 shared tensors.
		var sharedIn [5]*Node
		inIdxs := [5]int{0, 1, 2, refParams.LogDecayIdx, refParams.BetaIdx}
		slicesOK := true
		for tok := range H {
			for k, idx := range inIdxs {
				src, ok := checkContigSlice(laNodes[tok].Inputs[idx], 1, tok*stepsPerTok, stepsPerTok)
				if !ok {
					slicesOK = false
					break
				}
				if tok == 0 {
					if src.Shape.IsDynamic() || src.Shape.Dimensions[1] != H*stepsPerTok {
						slicesOK = false
						break
					}
					sharedIn[k] = src
				} else if src.ID != sharedIn[k].ID {
					slicesOK = false
					break
				}
			}
			if !slicesOK {
				break
			}
		}
		if !slicesOK {
			continue
		}

		// Trace outputs: each laNodes[tok] proj0 -> optional Slice(:, m-1:m, :, :) -> shared coreOutCat (axis 1).
		var coreOutCat *Node
		outSlices := make([]*Node, H)
		keepLastSubStep := false
		outsOK := true
		for tok := range H {
			outProj := laProjs[laNodes[tok].ID][0]
			if outProj == nil || !state.Live[outProj.ID] || useCount[outProj.ID] != 1 ||
				state.IsOutput[outProj.ID] || len(capturedBy[outProj.ID]) > 0 || len(consumers[outProj.ID]) != 1 {
				outsOK = false
				break
			}
			cons := g.Nodes[consumers[outProj.ID][0]]
			catIn := outProj
			if stepsPerTok > 1 && cons.OpType == compute.OpTypeSlice {
				if _, ok := checkContigSlice(cons, 1, stepsPerTok-1, 1); !ok ||
					useCount[cons.ID] != 1 || state.IsOutput[cons.ID] || len(capturedBy[cons.ID]) > 0 || len(consumers[cons.ID]) != 1 {
					outsOK = false
					break
				}
				outSlices[tok] = cons
				catIn = cons
				cons = g.Nodes[consumers[cons.ID][0]]
				if tok == 0 {
					keepLastSubStep = true
				} else if !keepLastSubStep {
					outsOK = false
					break
				}
			} else if tok > 0 && keepLastSubStep {
				outsOK = false
				break
			}
			if !state.Live[cons.ID] || cons.OpType != compute.OpTypeConcatenate || len(cons.Inputs) != H ||
				cons.ParentNode != nil || cons.IsCaptured || cons.IsMultiOutput {
				outsOK = false
				break
			}
			capAP, okCap := cons.Data.(AxisProvider)
			if !okCap || capAP.GetAxis() != 1 || cons.Inputs[tok].ID != catIn.ID {
				outsOK = false
				break
			}
			if tok == 0 {
				coreOutCat = cons
			} else if cons.ID != coreOutCat.ID {
				outsOK = false
				break
			}
		}
		if !outsOK || coreOutCat == nil || coreOutCat.ID == newRecCat.ID {
			continue
		}

		// Check optional downstream DynamicUpdateSlice(histRecState [histSlots, B, Hv, Dk, Dv], newRecCat, [0,0,0,0,0])
		// for bucketed speculative verification where H < histSlots.
		newStateOutNode := newRecCat
		var absorbedRecCat *Node
		if useCount[newRecCat.ID] == 1 && !state.IsOutput[newRecCat.ID] &&
			len(capturedBy[newRecCat.ID]) == 0 && len(consumers[newRecCat.ID]) == 1 {
			dusCand := g.Nodes[consumers[newRecCat.ID][0]]
			if state.Live[dusCand.ID] && dusCand.OpType == compute.OpTypeDynamicUpdateSlice &&
				len(dusCand.Inputs) == 7 && dusCand.ParentNode == nil &&
				!dusCand.IsCaptured && !dusCand.IsMultiOutput &&
				dusCand.Inputs[1].ID == newRecCat.ID &&
				dusCand.Shape.Equal(dusCand.Inputs[0].Shape) &&
				dusCand.Shape.Rank() == 5 && dusCand.Shape.DType == dtypes.Float32 &&
				dusCand.Shape.Dimensions[0] >= H &&
				dusCand.Shape.Dimensions[1] == newRecCat.Shape.Dimensions[1] &&
				dusCand.Shape.Dimensions[2] == newRecCat.Shape.Dimensions[2] &&
				dusCand.Shape.Dimensions[3] == newRecCat.Shape.Dimensions[3] &&
				dusCand.Shape.Dimensions[4] == newRecCat.Shape.Dimensions[4] {
				allZero := true
				for i := range 5 {
					idx := dusCand.Inputs[2+i]
					if !idx.Shape.Ok() || idx.Shape.Rank() != 0 || !idx.Shape.DType.IsInt() || !isConstZeroTensor(idx, 0) {
						allZero = false
						break
					}
				}
				if allZero {
					newStateOutNode = dusCand
					absorbedRecCat = newRecCat
				}
			}
		}

		// Check optional upstream Gather(histRecState [histSlots, B, Hv, Dk, Dv], commitIdx).
		initStateNode := laNodes[0].Inputs[refParams.InitStateIdx]
		var commitIdxNode *Node
		var absorbedGather *Node
		if state.Live[initStateNode.ID] && initStateNode.OpType == compute.OpTypeGather &&
			len(initStateNode.Inputs) == 2 && !initStateNode.IsCaptured && !state.IsOutput[initStateNode.ID] {
			if gp, okGP := initStateNode.Data.(Axis0ScalarGatherProvider); okGP &&
				gp.IsAxis0ScalarGather(initStateNode.Inputs[0].Shape, initStateNode.Inputs[1].Shape, initStateNode.Shape) {
				histSrc := initStateNode.Inputs[0]
				idxSrc := initStateNode.Inputs[1]
				shapeMatches := histSrc.Shape.Equal(newStateOutNode.Shape)
				if absorbedRecCat != nil {
					shapeMatches = histSrc.ID == newStateOutNode.Inputs[0].ID
				}
				if shapeMatches && (idxSrc.Shape.DType == dtypes.Int32 || idxSrc.Shape.DType == dtypes.Int64) {
					absorbedGather = initStateNode
					initStateNode = histSrc
					commitIdxNode = idxSrc
				}
			}
		}
		// Only absorb downstream DUS when initStateNode is the exact history operand being updated.
		if absorbedRecCat != nil && initStateNode.ID != newStateOutNode.Inputs[0].ID {
			newStateOutNode = newRecCat
			absorbedRecCat = nil
		}
		if initStateNode.Shape.DType != dtypes.Float32 {
			continue
		}

		// Peek through zero-padded GDP Q/g virtual expansions to skip Concatenate kernels and expf(0),
		// and fold beta=sigmoid(b_raw) + g=scale*softplus(a_raw+bias) into warp 2 lane 0.
		compactQ := false
		compactG := false
		betaSigmoid := false
		gSoftplus := false
		var gBiasNode, gScaleNode *Node
		B := newRecCat.Shape.Dimensions[1]
		Hv := newRecCat.Shape.Dimensions[2]
		if stepsPerTok >= 2 {
			if qReal, m, ok := matchCompactZeroPadLast(sharedIn[0], B, H*stepsPerTok); ok && m == stepsPerTok {
				sharedIn[0] = qReal
				compactQ = true
			}
			if gReal, m, ok := matchCompactZeroPadFirst(sharedIn[3], B, H*stepsPerTok); ok && m == stepsPerTok {
				sharedIn[3] = gReal
				compactG = true
			}
		}
		if bRaw, okB := matchBetaSigmoid(sharedIn[4], B*H*stepsPerTok*Hv); okB {
			sharedIn[4] = bRaw
			betaSigmoid = true
		}
		gElems := B * H * stepsPerTok * Hv
		if compactG {
			gElems = B * H * Hv
		}
		if aRaw, bv, sc, okG := matchGSoftplus(sharedIn[3], gElems, Hv); okG {
			sharedIn[3] = aRaw
			gBiasNode = bv
			gScaleNode = sc
			gSoftplus = true
		}

		// Determine lead anchor and check topological order for all inputs and consumers of secondary output.
		leadID := newStateOutNode.ID
		otherOutID := coreOutCat.ID
		if coreOutCat.ID > newStateOutNode.ID {
			leadID = coreOutCat.ID
			otherOutID = newStateOutNode.ID
		}
		leadInputs := []*Node{sharedIn[0], sharedIn[1], sharedIn[2], sharedIn[3], sharedIn[4], initStateNode}
		commitIdxInputIdx := -1
		if commitIdxNode != nil {
			commitIdxInputIdx = len(leadInputs)
			leadInputs = append(leadInputs, commitIdxNode)
		}
		gBiasInputIdx := -1
		gScaleInputIdx := -1
		if gSoftplus {
			gBiasInputIdx = len(leadInputs)
			leadInputs = append(leadInputs, gBiasNode)
			gScaleInputIdx = len(leadInputs)
			leadInputs = append(leadInputs, gScaleNode)
		}
		topoOK := true
		for _, in := range leadInputs {
			if in.ID >= leadID {
				topoOK = false
				break
			}
		}
		if !topoOK {
			continue
		}
		for _, cid := range consumers[otherOutID] {
			if cid <= leadID {
				topoOK = false
				break
			}
		}
		for _, capID := range capturedBy[otherOutID] {
			if capID <= leadID {
				topoOK = false
				break
			}
		}
		if !topoOK {
			continue
		}

		// Commit fusion anchored at leadID!
		g.Nodes[leadID].Inputs = leadInputs
		g.Nodes[otherOutID].Inputs = nil
		if state.LinearAttnHistSkipped == nil {
			state.LinearAttnHistSkipped = make(map[int]int)
		}
		state.LinearAttnHistSkipped[otherOutID] = leadID
		if state.FusedLinearAttnHist == nil {
			state.FusedLinearAttnHist = make(map[int]FusedLinearAttnHistSpec)
		}
		state.FusedLinearAttnHist[leadID] = FusedLinearAttnHistSpec{
			NumTokens:         H,
			StepsPerToken:     stepsPerTok,
			KeepLastSubStep:   keepLastSubStep,
			HasCommitIdx:      commitIdxNode != nil,
			CompactQ:          compactQ,
			CompactG:          compactG,
			BetaApplySigmoid:  betaSigmoid,
			GModeSoftplus:     gSoftplus,
			CommitIdxInputIdx: commitIdxInputIdx,
			GBiasInputIdx:     gBiasInputIdx,
			GScaleInputIdx:    gScaleInputIdx,
			UseQKL2Norm:       refParams.UseQKL2Norm,
			TiledKVHeads:      refParams.TiledKVHeads,
			QueryScale:        refParams.QueryScale,
			OutID:             coreOutCat.ID,
			NewStateOutID:     newStateOutNode.ID,
		}

		// Disconnect absorbed intermediate nodes so PruneDead removes them cleanly.
		if absorbedRecCat != nil {
			g.Nodes[absorbedRecCat.ID].Inputs = nil
		}
		for tok := range H {
			g.Nodes[recReshapes[tok].ID].Inputs = nil
			if outSlices[tok] != nil {
				g.Nodes[outSlices[tok].ID].Inputs = nil
			}
			g.Nodes[laNodes[tok].ID].Inputs = nil
		}
		if absorbedGather != nil && useCount[absorbedGather.ID] == 1 {
			g.Nodes[absorbedGather.ID].Inputs = nil
		}
		modified = true
	}

	// Phase 2: For standalone coalesced-decode FusedLinearAttention ops (S <= 32, BSHD, F32 state),
	// absorb zero-padded Q/g expansions (GDP Householder sub-steps) and upstream axis-0 scalar
	// Gather(historyState, commitIdx) directly into the decode kernel.
	for step, la := range g.Nodes {
		if !state.Live[step] || la.OpType != compute.OpTypeFusedLinearAttention ||
			la.ParentNode != nil || la.IsCaptured || len(la.Inputs) < 3 {
			continue
		}
		p, okP := la.Data.(FusedLinearAttentionParams)
		if !okP || p.AxesLayout != compute.AttentionAxesLayoutBSHD || p.ChannelDecay ||
			p.LogDecayIdx < 0 || p.BetaIdx < 0 {
			continue
		}
		kIn, vIn := la.Inputs[1], la.Inputs[2]
		if !kIn.Shape.Ok() || kIn.Shape.IsDynamic() || kIn.Shape.Rank() != 4 ||
			!vIn.Shape.Ok() || vIn.Shape.IsDynamic() || vIn.Shape.Rank() != 4 ||
			kIn.Shape.DType == dtypes.Float64 {
			continue
		}
		B := kIn.Shape.Dimensions[0]
		S := kIn.Shape.Dimensions[1]
		Dk := kIn.Shape.Dimensions[3]
		Dv := vIn.Shape.Dimensions[3]
		if S < 1 || S > 32 || (Dk != 32 && Dk != 64 && Dk != 128 && Dk != 256) || Dv <= 0 || Dv%4 != 0 {
			continue
		}
		if p.InitStateIdx >= 0 && la.Inputs[p.InitStateIdx].Shape.DType != dtypes.Float32 {
			continue
		}

		changed := false
		if p.CompactQSteps == 0 && S >= 2 {
			if qReal, m, ok := matchCompactZeroPadLast(la.Inputs[0], B, S); ok && qReal.ID < step {
				la.Inputs[0] = qReal
				p.CompactQSteps = m
				changed = true
			}
		}
		if p.CompactGSteps == 0 && S >= 2 {
			if gReal, m, ok := matchCompactZeroPadFirst(la.Inputs[p.LogDecayIdx], B, S); ok && gReal.ID < step {
				la.Inputs[p.LogDecayIdx] = gReal
				p.CompactGSteps = m
				changed = true
			}
		}
		Hv := vIn.Shape.Dimensions[2]
		if !p.BetaApplySigmoid {
			if bRaw, okB := matchBetaSigmoid(la.Inputs[p.BetaIdx], B*S*Hv); okB && bRaw.ID < step {
				la.Inputs[p.BetaIdx] = bRaw
				p.BetaApplySigmoid = true
				changed = true
			}
		}
		if !p.GModeSoftplus {
			gS := S
			if p.CompactGSteps > 1 {
				gS = S / p.CompactGSteps
			}
			if aRaw, bv, sc, okG := matchGSoftplus(la.Inputs[p.LogDecayIdx], B*gS*Hv, Hv); okG &&
				aRaw.ID < step && bv.ID < step && sc.ID < step {
				la.Inputs[p.LogDecayIdx] = aRaw
				p.GBiasIdx = len(la.Inputs)
				la.Inputs = append(la.Inputs, bv)
				p.GScaleIdx = len(la.Inputs)
				la.Inputs = append(la.Inputs, sc)
				p.GModeSoftplus = true
				changed = true
			}
		}
		if p.InitStateIdx >= 0 && p.InitHistSlots == 0 {
			initNode := la.Inputs[p.InitStateIdx]
			if state.Live[initNode.ID] && initNode.OpType == compute.OpTypeGather &&
				len(initNode.Inputs) == 2 && !initNode.IsCaptured {
				if gp, okGP := initNode.Data.(Axis0ScalarGatherProvider); okGP &&
					gp.IsAxis0ScalarGather(initNode.Inputs[0].Shape, initNode.Inputs[1].Shape, initNode.Shape) {
					histSrc, idxSrc := initNode.Inputs[0], initNode.Inputs[1]
					if histSrc.Shape.Rank() == 5 && histSrc.Shape.DType == dtypes.Float32 &&
						histSrc.Shape.Dimensions[0] >= 2 &&
						(idxSrc.Shape.DType == dtypes.Int32 || idxSrc.Shape.DType == dtypes.Int64) &&
						histSrc.ID < step && idxSrc.ID < step {
						la.Inputs[p.InitStateIdx] = histSrc
						la.Inputs = append(la.Inputs, idxSrc)
						p.InitStateCommitIdx = len(la.Inputs) - 1
						p.InitHistSlots = histSrc.Shape.Dimensions[0]
						changed = true
					}
				}
			}
		}
		// Absorb downstream ExpandDims(proj1, 0) -> DynamicUpdateSlice(histRecState, ..., [writeSlot,0,0,0,0])
		// so single-step history updates write finalState directly into histRecState[writeSlot] in-place.
		if !p.HasOutHistWrite && p.ReturnFinalState && p.InitHistSlots > 0 && p.InitStateIdx >= 0 {
			stProj := laProjs[la.ID][1]
			if stProj != nil && state.Live[stProj.ID] && useCount[stProj.ID] == 1 &&
				!state.IsOutput[stProj.ID] && len(capturedBy[stProj.ID]) == 0 && len(consumers[stProj.ID]) == 1 {
				rNode := g.Nodes[consumers[stProj.ID][0]]
				if state.Live[rNode.ID] && rNode.OpType == compute.OpTypeReshape && len(rNode.Inputs) == 1 &&
					useCount[rNode.ID] == 1 && !state.IsOutput[rNode.ID] &&
					len(capturedBy[rNode.ID]) == 0 && len(consumers[rNode.ID]) == 1 &&
					rNode.Shape.Rank() == 5 && rNode.Shape.Dimensions[0] == 1 {
					dusCand := g.Nodes[consumers[rNode.ID][0]]
					histNode := la.Inputs[p.InitStateIdx]
					if state.Live[dusCand.ID] && dusCand.OpType == compute.OpTypeDynamicUpdateSlice &&
						len(dusCand.Inputs) == 7 && dusCand.ParentNode == nil &&
						!dusCand.IsCaptured && !dusCand.IsMultiOutput &&
						dusCand.Inputs[0].ID == histNode.ID && dusCand.Inputs[1].ID == rNode.ID &&
						dusCand.Shape.Equal(histNode.Shape) {
						writeSlot := dusCand.Inputs[2]
						writeOK := writeSlot != nil && writeSlot.Shape.Ok() && !writeSlot.Shape.IsDynamic() &&
							writeSlot.Shape.Size() == 1 &&
							(writeSlot.Shape.DType == dtypes.Int32 || writeSlot.Shape.DType == dtypes.Int64) &&
							writeSlot.ID < step
						if writeOK {
							for i := 1; i < 5; i++ {
								idx := dusCand.Inputs[2+i]
								if !idx.Shape.Ok() || idx.Shape.Rank() != 0 || !idx.Shape.DType.IsInt() || !isConstZeroTensor(idx, 0) {
									writeOK = false
									break
								}
							}
						}
						if writeOK {
							la.Inputs = append(la.Inputs, writeSlot)
							p.HasOutHistWrite = true
							p.OutHistNodeID = dusCand.ID
							p.OutHistWriteIdx = len(la.Inputs) - 1
							rNode.Inputs = nil
							dusCand.Inputs = nil
							if state.LinearAttnHistSkipped == nil {
								state.LinearAttnHistSkipped = make(map[int]int)
							}
							state.LinearAttnHistSkipped[dusCand.ID] = la.ID
							changed = true
						}
					}
				}
			}
		}
		if changed {
			la.Data = p
			modified = true
		}
	}

	return modified
}
