// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
)

func init() {
	Register(70, &FuseAttentionQKVPrep{})
}

// FusedQKVPrepSpec describes a fused attention Q/K/V preparation step anchored at LeadID:
// optional Q/K RMSNorm + shared-cos/sin split-half (full or partial) RoPE + optional
// BSHD<->BHSD layout transposition + optional in-place K and V cache DynamicUpdateSlice.
//
// Executed as a single `fused_qkv_prep_{f32,f16,bf16}` kernel launch, collapsing up to 6
// sequential per-layer kernels (q_norm, k_norm, q_rope, k_rope, k_dus, v_dus) into 1 while
// preserving zero-copy in-place KV cache buffer donation.
type FusedQKVPrepSpec struct {
	QInID     int
	KInID     int
	VInID     int // -1 when !HasVCache
	QGammaID  int // -1 when !HasQGamma
	KGammaID  int // -1 when !HasKGamma
	CosID     int
	SinID     int
	KCacheID  int // -1 when !HasKCache
	VCacheID  int // -1 when !HasVCache
	PosID     int // -1 when !HasKCache
	QOutID    int
	KOutID    int // kRope.ID when !HasKCache, else kDUS.ID
	VOutID    int // -1 when !HasVCache, else vDUS.ID
	SeqAxis   int // 1 (BSHD) or 2 (BHSD)
	QInIsBHSD bool
	KInIsBHSD bool
	VInIsBHSD bool
	HasQNorm  bool
	HasQGamma bool
	HasKNorm  bool
	HasKGamma bool
	HasKCache bool
	HasVCache bool
	QEps      float32
	QGammaOff float32
	KEps      float32
	KGammaOff float32
}

// OutIDs returns all live output node IDs produced by this fused step.
func (s FusedQKVPrepSpec) OutIDs() []int {
	if s.HasVCache && s.VOutID >= 0 {
		return []int{s.QOutID, s.KOutID, s.VOutID}
	}
	return []int{s.QOutID, s.KOutID}
}

// FuseAttentionQKVPrep merges paired Q/K RoPE nodes sharing (cos, sin) together with their
// optional upstream Q/K RMSNorms, single-use Reshape/Transpose layout views, and optional
// downstream K/V cache DynamicUpdateSlice ops into a single FusedQKVPrepSpec.
type FuseAttentionQKVPrep struct{}

func (*FuseAttentionQKVPrep) Name() string { return "FuseAttentionQKVPrep" }

func (*FuseAttentionQKVPrep) Apply(g *Graph, state *State) bool {
	n := len(g.Nodes)
	if n < 2 {
		return false
	}

	useCount := state.CountUses(g)
	isConstExpr := ComputeConstExprMask(g, state)

	// Build earliest external consumer step per node (including closure captures).
	// A value of n means no consumer (or function output only).
	minConsumer := make([]int, n)
	soleConsumer := make([]int, n)
	for i := range n {
		minConsumer[i] = n
		soleConsumer[i] = -1
	}
	for step, node := range g.Nodes {
		if !state.Live[step] {
			continue
		}
		for _, in := range node.Inputs {
			if step < minConsumer[in.ID] {
				minConsumer[in.ID] = step
			}
			if soleConsumer[in.ID] == -1 {
				soleConsumer[in.ID] = step
			} else if soleConsumer[in.ID] != step {
				soleConsumer[in.ID] = -2
			}
		}
		for _, capList := range node.ClosureCaptures {
			for _, cn := range capList {
				if step < minConsumer[cn.ID] {
					minConsumer[cn.ID] = step
				}
				soleConsumer[cn.ID] = -2
			}
		}
	}

	isScalarConstZero := func(node *Node) bool {
		if node == nil || node.OpType != compute.OpTypeConstant || !node.Shape.IsScalar() || !node.Shape.DType.IsInt() {
			return false
		}
		if len(node.ConstBytes) < node.Shape.DType.Size() {
			return false
		}
		for _, b := range node.ConstBytes[:node.Shape.DType.Size()] {
			if b != 0 {
				return false
			}
		}
		return true
	}

	isAlreadyFusedOrSkipped := func(id int) bool {
		if _, ok := state.MultiDenseSkipped[id]; ok {
			return true
		}
		if _, ok := state.ElemVMSkipped[id]; ok {
			return true
		}
		if _, ok := state.MultiSliceSkipped[id]; ok {
			return true
		}
		if _, ok := state.QKVPrepSkipped[id]; ok {
			return true
		}
		if _, ok := state.LayerNormSumSkipped[id]; ok {
			return true
		}
		if _, ok := state.FusedQKVPrep[id]; ok {
			return true
		}
		return false
	}

	// Index eligible 4D KV-cache DynamicUpdateSlice nodes by (seqAxis, posID) so a sibling V DUS
	// sharing identical start indices with a K DUS can be found quickly.
	type dusKey struct {
		seqAxis int
		posID   int
	}
	dusValidPos := func(dus *Node, seqAxis int) (posID int, ok bool) {
		if dus == nil || !state.Live[dus.ID] || dus.OpType != compute.OpTypeDynamicUpdateSlice ||
			dus.ParentNode != nil || dus.IsCaptured || dus.IsMultiOutput || isAlreadyFusedOrSkipped(dus.ID) {
			return -1, false
		}
		if len(dus.Inputs) != 6 { // operand, update, 4 scalar start indices
			return -1, false
		}
		opShape := dus.Inputs[0].Shape
		updShape := dus.Inputs[1].Shape
		if !opShape.Ok() || !updShape.Ok() || opShape.Rank() != 4 || updShape.Rank() != 4 || opShape.DType != updShape.DType {
			return -1, false
		}
		if opShape.IsDynamic() || updShape.IsDynamic() || opShape.IsZeroSize() || updShape.IsZeroSize() {
			return -1, false
		}
		for ax := range 4 {
			if ax == seqAxis {
				if opShape.Dimensions[ax] < updShape.Dimensions[ax] {
					return -1, false
				}
				p := dus.Inputs[2+ax]
				if !p.Shape.IsScalar() || !p.Shape.DType.IsInt() {
					return -1, false
				}
				posID = p.ID
			} else {
				if opShape.Dimensions[ax] != updShape.Dimensions[ax] {
					return -1, false
				}
				if !isScalarConstZero(dus.Inputs[2+ax]) {
					return -1, false
				}
			}
		}
		return posID, true
	}

	dusByKey := make(map[dusKey][]*Node)
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeDynamicUpdateSlice || len(node.Inputs) != 6 {
			continue
		}
		for _, seqAx := range [2]int{1, 2} {
			if posID, ok := dusValidPos(node, seqAx); ok {
				k := dusKey{seqAxis: seqAx, posID: posID}
				dusByKey[k] = append(dusByKey[k], node)
			}
		}
	}

	// peelViews walks backwards through single-use Reshape/Transpose view chains matching
	// logical 4D geometry (B, H, S, D), returning the upstream source node and whether its
	// flat memory layout is BHSD ([B, H, S, D]) or BSHD ([B, S, H, D] / [B, S, H*D]).
	peelViews := func(start *Node, isBHSD bool, B, H, S, D int) (src *Node, srcIsBHSD bool, absorbed []int) {
		cur := start
		curBHSD := isBHSD
		for {
			if cur == nil || !state.Live[cur.ID] || useCount[cur.ID] != 1 || state.IsOutput[cur.ID] ||
				cur.IsCaptured || cur.ParentNode != nil || isAlreadyFusedOrSkipped(cur.ID) || len(cur.Inputs) != 1 {
				break
			}
			in := cur.Inputs[0]
			if in == nil || !in.Shape.Ok() || in.Shape.IsDynamic() || in.Shape.DType != cur.Shape.DType {
				break
			}
			inDims := in.Shape.Dimensions
			switch cur.OpType {
			case compute.OpTypeTranspose:
				tp, ok := cur.Data.(TransposePermInfo)
				if !ok || len(inDims) != 4 {
					return cur, curBHSD, absorbed
				}
				perm := tp.GetPermutation()
				if len(perm) != 4 {
					return cur, curBHSD, absorbed
				}
				if perm[0] == 0 && perm[1] == 2 && perm[2] == 1 && perm[3] == 3 {
					if curBHSD && inDims[0] == B && inDims[1] == S && inDims[2] == H && inDims[3] == D {
						absorbed = append(absorbed, cur.ID)
						cur = in
						curBHSD = false
						continue
					}
					if !curBHSD && inDims[0] == B && inDims[1] == H && inDims[2] == S && inDims[3] == D {
						absorbed = append(absorbed, cur.ID)
						cur = in
						curBHSD = true
						continue
					}
				} else if perm[0] == 0 && perm[1] == 1 && perm[2] == 2 && perm[3] == 3 {
					absorbed = append(absorbed, cur.ID)
					cur = in
					continue
				}
				return cur, curBHSD, absorbed

			case compute.OpTypeReshape:
				// Reshape never reorders elements in flat memory, so it preserves the
				// physical layout (BHSD vs BSHD) of the B*H*S contiguous D-element head vectors
				// (e.g., [B, S, H*D], [B, S*H, D], [B*S*H, D], [B, S, H, D]).
				if in.Shape.Size() == B*H*S*D {
					absorbed = append(absorbed, cur.ID)
					cur = in
					continue
				}
				return cur, curBHSD, absorbed

			default:
				return cur, curBHSD, absorbed
			}
		}
		return cur, curBHSD, absorbed
	}

	type normChain struct {
		srcID     int
		srcIsBHSD bool
		hasNorm   bool
		hasGamma  bool
		gammaID   int
		eps       float32
		gammaOff  float32
		absorbed  []int
	}
	traceNormAndViews := func(ropeInput *Node, isBHSD bool, B, H, S, D int) normChain {
		src, srcBHSD, abs1 := peelViews(ropeInput, isBHSD, B, H, S, D)
		res := normChain{
			srcID:     src.ID,
			srcIsBHSD: srcBHSD,
			gammaID:   -1,
			absorbed:  abs1,
		}
		if src == nil || src.OpType != compute.OpTypeFusedLayerNorm ||
			!state.Live[src.ID] || useCount[src.ID] != 1 || state.IsOutput[src.ID] ||
			src.IsCaptured || src.ParentNode != nil || isAlreadyFusedOrSkipped(src.ID) {
			return res
		}
		p, ok := src.Data.(FusedLayerNormParams)
		if !ok || !p.IsRMSNorm || p.IsL2Norm || p.HasBeta || p.HasOutputScale || p.ResidualMode != LayerNormResidualNone {
			return res
		}
		if len(p.Axes) != 1 || p.Axes[0] != src.Shape.Rank()-1 || src.Shape.Dimensions[src.Shape.Rank()-1] != D {
			return res
		}
		if len(src.Inputs) < 1 || (p.HasGamma && len(src.Inputs) < 2) {
			return res
		}
		res.hasNorm = true
		res.hasGamma = p.HasGamma
		if p.HasGamma {
			res.gammaID = src.Inputs[1].ID
		}
		res.eps = float32(p.Epsilon)
		res.gammaOff = float32(p.GammaOffset)
		res.absorbed = append(res.absorbed, src.ID)
		src2, srcBHSD2, abs2 := peelViews(src.Inputs[0], srcBHSD, B, H, S, D)
		res.srcID = src2.ID
		res.srcIsBHSD = srcBHSD2
		res.absorbed = append(res.absorbed, abs2...)
		return res
	}

	// Collect eligible FusedRoPE nodes grouped by (cosID, sinID, dtype, seqAxis, batch, seqLen, headDim, rotaryHalfDim).
	type ropeKey struct {
		cosID         int
		sinID         int
		dtype         dtypes.DType
		seqAxis       int
		batch         int
		seqLen        int
		headDim       int
		rotaryHalfDim int
	}
	ropeGroups := make(map[ropeKey][]*Node)
	var ropeGroupOrder []ropeKey

	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeFusedRoPE ||
			node.ParentNode != nil || node.IsCaptured || node.IsMultiOutput ||
			isConstExpr[step] || isAlreadyFusedOrSkipped(step) || len(node.Inputs) != 3 {
			continue
		}
		dt := node.Shape.DType
		if dt != dtypes.Float32 && dt != dtypes.Float16 && dt != dtypes.BFloat16 {
			continue
		}
		if !node.Shape.Ok() || node.Shape.IsDynamic() || node.Shape.IsZeroSize() || node.Shape.Rank() != 4 {
			continue
		}
		rp, ok := node.Data.(RoPEParamsInfo)
		if !ok {
			continue
		}
		seqAxis, dimStart, interleaved, inverse := rp.RoPEParams()
		if interleaved || inverse || dimStart != 0 || (seqAxis != 1 && seqAxis != 2) {
			continue
		}
		headDim := node.Shape.Dimensions[3]
		if headDim <= 0 || headDim > 256 || headDim%2 != 0 {
			continue
		}
		cosNode, sinNode := node.Inputs[1], node.Inputs[2]
		if !cosNode.Shape.Ok() || !sinNode.Shape.Ok() || cosNode.Shape.IsDynamic() || !cosNode.Shape.Equal(sinNode.Shape) {
			continue
		}
		cosRank := cosNode.Shape.Rank()
		if cosRank < 2 || cosRank > 4 {
			continue
		}
		rotaryHalfDim := cosNode.Shape.Dimensions[cosRank-1]
		if rotaryHalfDim <= 0 || 2*rotaryHalfDim > headDim || rotaryHalfDim > 128 {
			continue
		}
		// Require cos/sin to be head-broadcast when rank == 4.
		headAxis := 3 - seqAxis
		if cosRank == 4 && cosNode.Shape.Dimensions[headAxis] != 1 {
			continue
		}
		if cosNode.Shape.DType != dt && cosNode.Shape.DType != dtypes.Float32 {
			continue
		}
		k := ropeKey{
			cosID:         cosNode.ID,
			sinID:         sinNode.ID,
			dtype:         dt,
			seqAxis:       seqAxis,
			batch:         node.Shape.Dimensions[0],
			seqLen:        node.Shape.Dimensions[seqAxis],
			headDim:       headDim,
			rotaryHalfDim: rotaryHalfDim,
		}
		if _, exists := ropeGroups[k]; !exists {
			ropeGroupOrder = append(ropeGroupOrder, k)
		}
		ropeGroups[k] = append(ropeGroups[k], node)
	}

	usedNode := make(map[int]bool)
	changed := false

	for _, rk := range ropeGroupOrder {
		ropes := ropeGroups[rk]
		if len(ropes) < 2 {
			continue
		}
		isBHSD := rk.seqAxis == 2
		headAxis := 3 - rk.seqAxis

		for i := 0; i < len(ropes); i++ {
			rA := ropes[i]
			if usedNode[rA.ID] {
				continue
			}
			// Find the earliest compatible partner rB after rA whose consumer window does not
			// overlap with rA's consumers (prevents cross-layer pairing when cos/sin are shared).
			var partner *Node
			for j := i + 1; j < len(ropes); j++ {
				rB := ropes[j]
				if usedNode[rB.ID] {
					continue
				}
				if rB.ID >= minConsumer[rA.ID] {
					// rA is already consumed before rB is produced; no later rB can pair with rA.
					break
				}
				partner = rB
				break
			}
			if partner == nil {
				continue
			}

			// Determine which of (rA, rB) is Q and which is K (prefer the one feeding a KV-cache DUS as K).
			findKDUS := func(r *Node) (*Node, int) {
				if useCount[r.ID] != 1 || state.IsOutput[r.ID] || r.IsCaptured {
					return nil, -1
				}
				consID := soleConsumer[r.ID]
				if consID < 0 || usedNode[consID] {
					return nil, -1
				}
				dus := g.Nodes[consID]
				if dus.OpType != compute.OpTypeDynamicUpdateSlice || len(dus.Inputs) != 6 || dus.Inputs[1].ID != r.ID {
					return nil, -1
				}
				posID, ok := dusValidPos(dus, rk.seqAxis)
				if !ok {
					return nil, -1
				}
				return dus, posID
			}

			qRope, kRope := rA, partner
			kDUS, posID := findKDUS(kRope)
			if kDUS == nil {
				if altDUS, altPos := findKDUS(qRope); altDUS != nil {
					qRope, kRope = partner, rA
					kDUS, posID = altDUS, altPos
				}
			}

			numQHeads := qRope.Shape.Dimensions[headAxis]
			numKVHeads := kRope.Shape.Dimensions[headAxis]

			// Trace optional upstream Q/K RMSNorm and single-use view chains.
			qChain := traceNormAndViews(qRope.Inputs[0], isBHSD, rk.batch, numQHeads, rk.seqLen, rk.headDim)
			kChain := traceNormAndViews(kRope.Inputs[0], isBHSD, rk.batch, numKVHeads, rk.seqLen, rk.headDim)

			// Check for a sibling V cache DUS sharing (seqAxis, posID) and cache/update shape with kDUS.
			var vDUS *Node
			var vSrcID = -1
			var vSrcIsBHSD = isBHSD
			var vAbsorbed []int
			if kDUS != nil {
				kCacheShape := kDUS.Inputs[0].Shape
				kUpdShape := kDUS.Inputs[1].Shape
				candidates := dusByKey[dusKey{seqAxis: rk.seqAxis, posID: posID}]
				for _, cand := range candidates {
					if cand.ID == kDUS.ID || usedNode[cand.ID] {
						continue
					}
					if !cand.Inputs[0].Shape.Equal(kCacheShape) || !cand.Inputs[1].Shape.Equal(kUpdShape) {
						continue
					}
					// Must not cross any consumer of qRope or kDUS.
					if cand.ID >= minConsumer[qRope.ID] || cand.ID >= minConsumer[kDUS.ID] {
						continue
					}
					// Must not alias kCache or read an output of this group.
					if cand.Inputs[0].ID == kDUS.Inputs[0].ID || cand.Inputs[1].ID == qRope.ID || cand.Inputs[1].ID == kDUS.ID {
						continue
					}
					vSrc, vBHSD, vAbs := peelViews(cand.Inputs[1], isBHSD, rk.batch, numKVHeads, rk.seqLen, rk.headDim)
					// Ensure peeled V source is available before cand and not an internal node of Q/K.
					if vSrc.ID == qRope.ID || vSrc.ID == kRope.ID || vSrc.ID == kDUS.ID {
						continue
					}
					vDUS = cand
					vSrcID = vSrc.ID
					vSrcIsBHSD = vBHSD
					vAbsorbed = vAbs
					break
				}
			}

			qOutID := qRope.ID
			kOutID := kRope.ID
			vOutID := -1
			if kDUS != nil {
				kOutID = kDUS.ID
			}
			if vDUS != nil {
				vOutID = vDUS.ID
			}

			leadID := qOutID
			if kOutID > leadID {
				leadID = kOutID
			}
			if vOutID > leadID {
				leadID = vOutID
			}

			// Collect all external inputs and verify strict topological ordering (all inputs < leadID)
			// and non-overlapping consumer windows (all consumers of every output > leadID).
			inputIDs := []int{qChain.srcID, kChain.srcID, rk.cosID, rk.sinID}
			if qChain.hasGamma {
				inputIDs = append(inputIDs, qChain.gammaID)
			}
			if kChain.hasGamma {
				inputIDs = append(inputIDs, kChain.gammaID)
			}
			kCacheID := -1
			vCacheID := -1
			if kDUS != nil {
				kCacheID = kDUS.Inputs[0].ID
				inputIDs = append(inputIDs, kCacheID, posID)
			}
			if vDUS != nil {
				vCacheID = vDUS.Inputs[0].ID
				inputIDs = append(inputIDs, vSrcID, vCacheID)
			}

			valid := true
			for _, inID := range inputIDs {
				if inID >= leadID {
					valid = false
					break
				}
			}
			if !valid {
				continue
			}
			// Guard against cache aliasing with any other input or between K and V caches.
			if kCacheID >= 0 {
				for _, other := range []int{qChain.srcID, kChain.srcID, rk.cosID, rk.sinID, qChain.gammaID, kChain.gammaID, posID, vSrcID, vCacheID} {
					if other >= 0 && other == kCacheID {
						valid = false
						break
					}
				}
			}
			if valid && vCacheID >= 0 {
				for _, other := range []int{qChain.srcID, kChain.srcID, rk.cosID, rk.sinID, qChain.gammaID, kChain.gammaID, posID, vSrcID, kCacheID} {
					if other >= 0 && other == vCacheID {
						valid = false
						break
					}
				}
			}
			if !valid {
				continue
			}
			// Ensure no output is consumed at or before leadID.
			if minConsumer[qOutID] <= leadID || minConsumer[kOutID] <= leadID || (vOutID >= 0 && minConsumer[vOutID] <= leadID) {
				continue
			}
			// Ensure no absorbed node is shared between Q, K, and V chains (e.g., shared source/norm).
			absorbedSet := make(map[int]bool, len(qChain.absorbed)+len(kChain.absorbed)+len(vAbsorbed)+2)
			overlap := false
			for _, id := range qChain.absorbed {
				if usedNode[id] || absorbedSet[id] {
					overlap = true
					break
				}
				absorbedSet[id] = true
			}
			if !overlap {
				for _, id := range kChain.absorbed {
					if usedNode[id] || absorbedSet[id] {
						overlap = true
						break
					}
					absorbedSet[id] = true
				}
			}
			if !overlap {
				for _, id := range vAbsorbed {
					if usedNode[id] || absorbedSet[id] {
						overlap = true
						break
					}
					absorbedSet[id] = true
				}
			}
			if overlap {
				continue
			}

			// Commit the fusion!
			// Attach deduplicated external inputs to g.Nodes[leadID].Inputs so DCE, lastUse,
			// hostOnly, and tryReuseInputLocked (for donated kCache/vCache) stay exact.
			seenIn := make(map[int]bool, len(inputIDs))
			leadInputs := make([]*Node, 0, len(inputIDs))
			for _, inID := range inputIDs {
				if !seenIn[inID] {
					seenIn[inID] = true
					leadInputs = append(leadInputs, g.Nodes[inID])
				}
			}
			g.Nodes[leadID].Inputs = leadInputs

			if state.FusedQKVPrep == nil {
				state.FusedQKVPrep = make(map[int]FusedQKVPrepSpec)
			}
			if state.QKVPrepSkipped == nil {
				state.QKVPrepSkipped = make(map[int]int)
			}
			spec := FusedQKVPrepSpec{
				QInID:     qChain.srcID,
				KInID:     kChain.srcID,
				VInID:     vSrcID,
				QGammaID:  qChain.gammaID,
				KGammaID:  kChain.gammaID,
				CosID:     rk.cosID,
				SinID:     rk.sinID,
				KCacheID:  kCacheID,
				VCacheID:  vCacheID,
				PosID:     posID,
				QOutID:    qOutID,
				KOutID:    kOutID,
				VOutID:    vOutID,
				SeqAxis:   rk.seqAxis,
				QInIsBHSD: qChain.srcIsBHSD,
				KInIsBHSD: kChain.srcIsBHSD,
				VInIsBHSD: vSrcIsBHSD,
				HasQNorm:  qChain.hasNorm,
				HasQGamma: qChain.hasGamma,
				HasKNorm:  kChain.hasNorm,
				HasKGamma: kChain.hasGamma,
				HasKCache: kDUS != nil,
				HasVCache: vDUS != nil,
				QEps:      qChain.eps,
				QGammaOff: qChain.gammaOff,
				KEps:      kChain.eps,
				KGammaOff: kChain.gammaOff,
			}
			state.FusedQKVPrep[leadID] = spec

			// Mark non-lead output members as skipped (their buffers are produced by leadID).
			for _, outID := range spec.OutIDs() {
				usedNode[outID] = true
				if outID != leadID {
					g.Nodes[outID].Inputs = nil
					state.QKVPrepSkipped[outID] = leadID
				}
			}
			// Disconnect absorbed internal nodes (qNorm, kNorm, kRope when kDUS absorbed, views)
			// so PruneDead automatically drops them cleanly.
			if kDUS != nil {
				usedNode[kRope.ID] = true
				g.Nodes[kRope.ID].Inputs = nil
			}
			for id := range absorbedSet {
				usedNode[id] = true
				g.Nodes[id].Inputs = nil
			}
			changed = true
		}
	}

	return changed
}
