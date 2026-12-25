// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/ptx"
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
	KCacheID  int   // -1 when !HasKCache
	VCacheID  int   // -1 when !HasVCache
	PosID     int   // -1 when !HasKCache or len(PosIDs) > 0
	PosIDs    []int // non-empty (len == seqLen <= 32) when scattering via absorbed FusedDUSChain
	QOutID    int   // -1 for K-only (context KV update) prep
	KOutID    int   // kRope.ID when !HasKCache, else kDUS.ID
	VOutID    int   // -1 when !HasVCache, else vDUS.ID
	SeqAxis     int // 1 (BSHD) or 2 (BHSD)
	QInIsBHSD   bool
	KInIsBHSD   bool
	VInIsBHSD   bool
	Interleaved bool
	HasQNorm    bool
	HasQGamma   bool
	HasKNorm    bool
	HasKGamma   bool
	HasVNorm    bool
	HasKCache   bool
	HasVCache   bool
	QEps        float32
	QGammaOff   float32
	KEps        float32
	KGammaOff   float32
	VEps        float32
}

// OutIDs returns all live output node IDs produced by this fused step.
func (s FusedQKVPrepSpec) OutIDs() []int {
	out := make([]int, 0, 3)
	if s.QOutID >= 0 {
		out = append(out, s.QOutID)
	}
	if s.KOutID >= 0 {
		out = append(out, s.KOutID)
	}
	if s.HasVCache && s.VOutID >= 0 {
		out = append(out, s.VOutID)
	}
	return out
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

	// Index eligible 4D KV-cache DynamicUpdateSlice and FusedDUSChain nodes by
	// (seqAxis, isChain, posIDs) so a sibling V DUS sharing identical start indices
	// with a K DUS can be found quickly.
	type dusKey struct {
		seqAxis int
		isChain bool
		numPos  int
		posIDs  [ptx.DUSChainMaxLen]int
	}
	dusKeyPosSlice := func(dk dusKey) (posID int, posIDs []int) {
		if dk.isChain {
			out := make([]int, dk.numPos)
			copy(out, dk.posIDs[:dk.numPos])
			return -1, out
		}
		return dk.posIDs[0], nil
	}
	dusValidKey := func(dus *Node, seqAxis int) (dk dusKey, ok bool) {
		if dus == nil || !state.Live[dus.ID] || dus.OpType != compute.OpTypeDynamicUpdateSlice ||
			dus.ParentNode != nil || dus.IsCaptured || dus.IsMultiOutput || isAlreadyFusedOrSkipped(dus.ID) {
			return dusKey{}, false
		}
		// Case A: Absorbed FusedDUSChain (e.g., ring-wrapped sliding-window KV cache scatter).
		if chainSpec, isChain := state.FusedDUSChain[dus.ID]; isChain {
			if chainSpec.Axis != seqAxis || chainSpec.SrcOffset != 0 ||
				chainSpec.ChainLen < 2 || chainSpec.ChainLen > ptx.DUSChainMaxLen ||
				len(dus.Inputs) != 2+chainSpec.ChainLen {
				return dusKey{}, false
			}
			opShape := dus.Inputs[0].Shape
			updShape := dus.Inputs[1].Shape
			if !opShape.Ok() || !updShape.Ok() || opShape.Rank() != 4 || updShape.Rank() != 4 || opShape.DType != updShape.DType {
				return dusKey{}, false
			}
			if opShape.IsZeroSize() || updShape.IsZeroSize() || updShape.Dimensions[seqAxis] != chainSpec.ChainLen {
				return dusKey{}, false
			}
			headAxis := 3 - seqAxis
			if opShape.Dimensions[headAxis] <= 0 || opShape.Dimensions[3] <= 0 ||
				updShape.Dimensions[headAxis] <= 0 || updShape.Dimensions[3] <= 0 {
				return dusKey{}, false
			}
			for ax := range 4 {
				if ax != seqAxis && opShape.Dimensions[ax] != updShape.Dimensions[ax] {
					return dusKey{}, false
				}
			}
			dk = dusKey{seqAxis: seqAxis, isChain: true, numPos: chainSpec.ChainLen}
			var idxDT dtypes.DType
			for i := range chainSpec.ChainLen {
				p := dus.Inputs[2+i]
				if p == nil || !p.Shape.IsScalar() || !p.Shape.DType.IsInt() {
					return dusKey{}, false
				}
				if i == 0 {
					idxDT = p.Shape.DType
				} else if p.Shape.DType != idxDT {
					return dusKey{}, false
				}
				dk.posIDs[i] = p.ID
			}
			return dk, true
		}

		// Case B: Single contiguous DynamicUpdateSlice (4 scalar start indices).
		if len(dus.Inputs) != 6 {
			return dusKey{}, false
		}
		opShape := dus.Inputs[0].Shape
		updShape := dus.Inputs[1].Shape
		if !opShape.Ok() || !updShape.Ok() || opShape.Rank() != 4 || updShape.Rank() != 4 || opShape.DType != updShape.DType {
			return dusKey{}, false
		}
		if opShape.IsZeroSize() || updShape.IsZeroSize() {
			return dusKey{}, false
		}
		headAxis := 3 - seqAxis
		if opShape.Dimensions[headAxis] <= 0 || opShape.Dimensions[3] <= 0 ||
			updShape.Dimensions[headAxis] <= 0 || updShape.Dimensions[3] <= 0 {
			return dusKey{}, false
		}
		var posID int
		for ax := range 4 {
			if ax == seqAxis {
				if opShape.Dimensions[ax] > 0 && updShape.Dimensions[ax] > 0 &&
					opShape.Dimensions[ax] < updShape.Dimensions[ax] {
					return dusKey{}, false
				}
				p := dus.Inputs[2+ax]
				if !p.Shape.IsScalar() || !p.Shape.DType.IsInt() {
					return dusKey{}, false
				}
				posID = p.ID
			} else {
				if opShape.Dimensions[ax] != updShape.Dimensions[ax] {
					return dusKey{}, false
				}
				if !isScalarConstZero(dus.Inputs[2+ax]) {
					return dusKey{}, false
				}
			}
		}
		dk = dusKey{seqAxis: seqAxis, isChain: false, numPos: 1}
		dk.posIDs[0] = posID
		return dk, true
	}

	dusByKey := make(map[dusKey][]*Node)
	var dusKeyOrder []dusKey
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeDynamicUpdateSlice {
			continue
		}
		for _, seqAx := range [2]int{1, 2} {
			if dk, ok := dusValidKey(node, seqAx); ok {
				if _, exists := dusByKey[dk]; !exists {
					dusKeyOrder = append(dusKeyOrder, dk)
				}
				dusByKey[dk] = append(dusByKey[dk], node)
			}
		}
	}

	// peelViews walks backwards through single-use Reshape/DynamicReshape/Transpose view chains
	// matching logical 4D geometry (B, H, S, D), returning the upstream source node and whether its
	// flat memory layout is BHSD ([B, H, S, D]) or BSHD ([B, S, H, D] / [B, S, H*D]).
	peelViews := func(start *Node, isBHSD bool, B, H, S, D int) (src *Node, srcIsBHSD bool, absorbed []int) {
		cur := start
		curBHSD := isBHSD
		isStaticGeom := B > 0 && S > 0
		for {
			if cur == nil || !state.Live[cur.ID] || useCount[cur.ID] != 1 || state.IsOutput[cur.ID] ||
				cur.IsCaptured || cur.ParentNode != nil || isAlreadyFusedOrSkipped(cur.ID) || len(cur.Inputs) < 1 {
				break
			}
			in := cur.Inputs[0]
			if in == nil || !in.Shape.Ok() || in.Shape.DType != cur.Shape.DType {
				break
			}
			inDims := in.Shape.Dimensions
			switch cur.OpType {
			case compute.OpTypeTranspose:
				if len(cur.Inputs) != 1 {
					return cur, curBHSD, absorbed
				}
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

			case compute.OpTypeReshape, compute.OpTypeDynamicReshape:
				// Reshape / DynamicReshape never reorder elements in flat memory, so they preserve the
				// physical layout (BHSD vs BSHD) of the B*H*S contiguous D-element head vectors
				// (e.g., [B, S, H*D], [B, S*H, D], [B*S*H, D], [B, S, H, D]).
				if cur.OpType == compute.OpTypeReshape && len(cur.Inputs) != 1 {
					return cur, curBHSD, absorbed
				}
				// When batch B is dynamic (< 0), preserve axis-0 == B so runtime shape resolution
				// can recover B directly from qInBuf.shape.Dimensions[0].
				if B < 0 && (in.Shape.Rank() < 1 || inDims[0] != B) {
					return cur, curBHSD, absorbed
				}
				if isStaticGeom {
					if !in.Shape.IsDynamic() && in.Shape.Size() == B*H*S*D {
						absorbed = append(absorbed, cur.ID)
						cur = in
						continue
					}
					return cur, curBHSD, absorbed
				}
				absorbed = append(absorbed, cur.ID)
				cur = in
				continue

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

	// Collect eligible FusedRoPE nodes grouped by (cosID, sinID, dtype, seqAxis, interleaved, batch, seqLen, headDim, rotaryHalfDim).
	type ropeKey struct {
		cosID         int
		sinID         int
		dtype         dtypes.DType
		seqAxis       int
		interleaved   bool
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
		if !node.Shape.Ok() || node.Shape.IsZeroSize() || node.Shape.Rank() != 4 {
			continue
		}
		rp, ok := node.Data.(RoPEParamsInfo)
		if !ok {
			continue
		}
		seqAxis, dimStart, interleaved, inverse := rp.RoPEParams()
		if inverse || dimStart != 0 || (seqAxis != 1 && seqAxis != 2) {
			continue
		}
		headAxis := 3 - seqAxis
		headDim := node.Shape.Dimensions[3]
		if node.Shape.Dimensions[headAxis] <= 0 || headDim <= 0 || headDim > 512 || headDim%2 != 0 {
			continue
		}
		cosNode, sinNode := node.Inputs[1], node.Inputs[2]
		if !cosNode.Shape.Ok() || !sinNode.Shape.Ok() || !cosNode.Shape.Equal(sinNode.Shape) {
			continue
		}
		cosRank := cosNode.Shape.Rank()
		if cosRank < 2 || cosRank > 4 {
			continue
		}
		rotaryHalfDim := cosNode.Shape.Dimensions[cosRank-1]
		if rotaryHalfDim <= 0 || 2*rotaryHalfDim > headDim || rotaryHalfDim > 256 {
			continue
		}
		// Require cos/sin to be head-broadcast when rank == 4.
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
			interleaved:   interleaved,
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

			// Determine which of (rA, rB) is Q and which is K (prefer the one feeding a KV-cache DUS/DUSChain as K).
			findKDUS := func(r *Node) (*Node, dusKey) {
				if useCount[r.ID] != 1 || state.IsOutput[r.ID] || r.IsCaptured {
					return nil, dusKey{}
				}
				consID := soleConsumer[r.ID]
				if consID < 0 || usedNode[consID] {
					return nil, dusKey{}
				}
				dus := g.Nodes[consID]
				if dus.OpType != compute.OpTypeDynamicUpdateSlice || len(dus.Inputs) < 2 || dus.Inputs[1].ID != r.ID {
					return nil, dusKey{}
				}
				dk, ok := dusValidKey(dus, rk.seqAxis)
				if !ok {
					return nil, dusKey{}
				}
				return dus, dk
			}

			qRope, kRope := rA, partner
			kDUS, kDK := findKDUS(kRope)
			if kDUS == nil {
				if altDUS, altDK := findKDUS(qRope); altDUS != nil {
					qRope, kRope = partner, rA
					kDUS, kDK = altDUS, altDK
				}
			}

			numQHeads := qRope.Shape.Dimensions[headAxis]
			numKVHeads := kRope.Shape.Dimensions[headAxis]

			// Trace optional upstream Q/K RMSNorm and single-use view chains.
			qChain := traceNormAndViews(qRope.Inputs[0], isBHSD, rk.batch, numQHeads, rk.seqLen, rk.headDim)
			kChain := traceNormAndViews(kRope.Inputs[0], isBHSD, rk.batch, numKVHeads, rk.seqLen, rk.headDim)

			// Check for a sibling V cache DUS/DUSChain sharing identical key and shapes with kDUS.
			var vDUS *Node
			var vSrcID = -1
			var vSrcIsBHSD = isBHSD
			var vHasNorm = false
			var vEps float32
			var vAbsorbed []int
			if kDUS != nil {
				kCacheShape := kDUS.Inputs[0].Shape
				kUpdShape := kDUS.Inputs[1].Shape
				candidates := dusByKey[kDK]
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
					vChain := traceNormAndViews(cand.Inputs[1], isBHSD, rk.batch, numKVHeads, rk.seqLen, rk.headDim)
					if vChain.hasNorm && !vChain.hasGamma {
						// Absorb scaleless V RMSNorm (e.g. Gemma 4 value/rms_norm) directly into V branch.
						if vChain.srcID == qRope.ID || vChain.srcID == kRope.ID || vChain.srcID == kDUS.ID {
							continue
						}
						vDUS = cand
						vSrcID = vChain.srcID
						vSrcIsBHSD = vChain.srcIsBHSD
						vHasNorm = true
						vEps = vChain.eps
						vAbsorbed = vChain.absorbed
						break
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
			posID := -1
			var posIDs []int
			if kDUS != nil {
				kCacheID = kDUS.Inputs[0].ID
				inputIDs = append(inputIDs, kCacheID)
				posID, posIDs = dusKeyPosSlice(kDK)
				if posID >= 0 {
					inputIDs = append(inputIDs, posID)
				} else {
					inputIDs = append(inputIDs, posIDs...)
				}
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
				for _, other := range inputIDs {
					if other >= 0 && other == kCacheID {
						continue
					}
				}
				for _, other := range []int{qChain.srcID, kChain.srcID, rk.cosID, rk.sinID, qChain.gammaID, kChain.gammaID, posID, vSrcID, vCacheID} {
					if other >= 0 && other == kCacheID {
						valid = false
						break
					}
				}
				for _, pid := range posIDs {
					if pid == kCacheID {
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
				for _, pid := range posIDs {
					if pid == vCacheID {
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
				QInID:       qChain.srcID,
				KInID:       kChain.srcID,
				VInID:       vSrcID,
				QGammaID:    qChain.gammaID,
				KGammaID:    kChain.gammaID,
				CosID:       rk.cosID,
				SinID:       rk.sinID,
				KCacheID:    kCacheID,
				VCacheID:    vCacheID,
				PosID:       posID,
				PosIDs:      posIDs,
				QOutID:      qOutID,
				KOutID:      kOutID,
				VOutID:      vOutID,
				SeqAxis:     rk.seqAxis,
				QInIsBHSD:   qChain.srcIsBHSD,
				KInIsBHSD:   kChain.srcIsBHSD,
				VInIsBHSD:   vSrcIsBHSD,
				Interleaved: rk.interleaved,
				HasQNorm:    qChain.hasNorm,
				HasQGamma:   qChain.hasGamma,
				HasKNorm:    kChain.hasNorm,
				HasKGamma:   kChain.hasGamma,
				HasVNorm:    vHasNorm,
				HasKCache:   kDUS != nil,
				HasVCache:   vDUS != nil,
				QEps:        qChain.eps,
				QGammaOff:   qChain.gammaOff,
				KEps:        kChain.eps,
				KGammaOff:   kChain.gammaOff,
				VEps:        vEps,
			}
			state.FusedQKVPrep[leadID] = spec
			if kDUS != nil {
				delete(state.FusedDUSChain, kDUS.ID)
			}
			if vDUS != nil {
				delete(state.FusedDUSChain, vDUS.ID)
			}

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

	// Second pass: fuse NoPE attention layers (Q/K RMSNorm + K/V cache DynamicUpdateSlice
	// without RoPE, such as global attention layers in hybrid RoPE/NoPE architectures).
	for _, dk := range dusKeyOrder {
		duses := dusByKey[dk]
		if len(duses) < 2 {
			continue
		}
		isBHSD := dk.seqAxis == 2
		headAxis := 3 - dk.seqAxis

		for i := 0; i < len(duses); i++ {
			dA := duses[i]
			if usedNode[dA.ID] || isAlreadyFusedOrSkipped(dA.ID) {
				continue
			}
			cacheShape := dA.Inputs[0].Shape
			updShape := dA.Inputs[1].Shape
			dt := cacheShape.DType
			if dt != dtypes.Float32 && dt != dtypes.Float16 && dt != dtypes.BFloat16 {
				continue
			}
			headDim := updShape.Dimensions[3]
			if headDim <= 0 || headDim > 256 || headDim%2 != 0 {
				continue
			}
			B := updShape.Dimensions[0]
			S := updShape.Dimensions[dk.seqAxis]
			numKVHeads := updShape.Dimensions[headAxis]

			var dB *Node
			for j := i + 1; j < len(duses); j++ {
				cand := duses[j]
				if usedNode[cand.ID] || isAlreadyFusedOrSkipped(cand.ID) {
					continue
				}
				if cand.ID >= minConsumer[dA.ID] {
					break
				}
				if !cand.Inputs[0].Shape.Equal(cacheShape) || !cand.Inputs[1].Shape.Equal(updShape) {
					continue
				}
				if cand.Inputs[0].ID == dA.Inputs[0].ID {
					continue
				}
				dB = cand
				break
			}
			if dB == nil {
				continue
			}

			cA := traceNormAndViews(dA.Inputs[1], isBHSD, B, numKVHeads, S, headDim)
			cB := traceNormAndViews(dB.Inputs[1], isBHSD, B, numKVHeads, S, headDim)
			var kDUS, vDUS *Node
			var kChain normChain
			if cA.hasNorm && !cB.hasNorm {
				kDUS, vDUS, kChain = dA, dB, cA
			} else if cB.hasNorm && !cA.hasNorm {
				kDUS, vDUS, kChain = dB, dA, cB
			} else {
				continue
			}
			vSrc, vSrcIsBHSD, vAbsorbed := peelViews(vDUS.Inputs[1], isBHSD, B, numKVHeads, S, headDim)

			// Find a matching Q RMSNorm output in the same layer window (before SDPA consumes kDUS/vDUS).
			maxKV := max(kDUS.ID, vDUS.ID)
			minKV := min(kDUS.ID, vDUS.ID)
			searchLo := max(0, minKV-64)
			searchHi := min(n-1, min(minConsumer[kDUS.ID], minConsumer[vDUS.ID])-1)
			var qOutNode *Node
			var qNormNode *Node
			var qOutAbsorbed []int
			var qOutIsBHSD bool
			for candID := searchHi; candID >= searchLo; candID-- {
				cand := g.Nodes[candID]
				if !state.Live[candID] || usedNode[candID] || isAlreadyFusedOrSkipped(candID) ||
					cand.OpType != compute.OpTypeFusedLayerNorm || cand.ParentNode != nil ||
					cand.IsCaptured || cand.IsMultiOutput || isConstExpr[candID] {
					continue
				}
				p, ok := cand.Data.(FusedLayerNormParams)
				if !ok || !p.IsRMSNorm || p.IsL2Norm || p.HasBeta || p.HasOutputScale || p.ResidualMode != LayerNormResidualNone {
					continue
				}
				if len(p.Axes) != 1 || p.Axes[0] != cand.Shape.Rank()-1 || cand.Shape.Dimensions[cand.Shape.Rank()-1] != headDim {
					continue
				}
				if cand.Shape.DType != dt || cand.Shape.Rank() < 2 || cand.Shape.Rank() > 4 {
					continue
				}
				// Skip if cand is already absorbed into kChain.
				inK := false
				for _, kid := range kChain.absorbed {
					if kid == candID {
						inK = true
						break
					}
				}
				if inK {
					continue
				}
				// Walk forward through up to 4 single-use Reshape/DynamicReshape/Transpose view ops
				// to find the 4D Q output matching (B, S, D) on dk.seqAxis.
				cur := cand
				curBHSD := isBHSD
				var abs []int
				var outN *Node
				var normBHSD bool
				for depth := 0; depth <= 4; depth++ {
					if cur.Shape.Rank() == 4 && cur.Shape.Dimensions[0] == B &&
						cur.Shape.Dimensions[dk.seqAxis] == S && cur.Shape.Dimensions[headAxis] > 0 &&
						cur.Shape.Dimensions[3] == headDim {
						leadCand := max(cur.ID, maxKV)
						if minConsumer[cur.ID] > leadCand {
							outN = cur
							normBHSD = curBHSD
							break
						}
					}
					if useCount[cur.ID] != 1 || state.IsOutput[cur.ID] || cur.IsCaptured || soleConsumer[cur.ID] < 0 {
						break
					}
					next := g.Nodes[soleConsumer[cur.ID]]
					if next == nil || !state.Live[next.ID] || usedNode[next.ID] || isAlreadyFusedOrSkipped(next.ID) ||
						next.ParentNode != nil || next.IsMultiOutput || len(next.Inputs) < 1 || next.Inputs[0].ID != cur.ID {
						break
					}
					if next.OpType == compute.OpTypeReshape && len(next.Inputs) == 1 && !next.Shape.IsDynamic() && !cur.Shape.IsDynamic() && next.Shape.Size() == cur.Shape.Size() {
						abs = append(abs, cur.ID)
						cur = next
						continue
					}
					if next.OpType == compute.OpTypeDynamicReshape {
						abs = append(abs, cur.ID)
						cur = next
						continue
					}
					if next.OpType == compute.OpTypeTranspose && len(next.Inputs) == 1 && cur.Shape.Rank() == 4 && next.Shape.Rank() == 4 {
						if tp, ok := next.Data.(TransposePermInfo); ok {
							perm := tp.GetPermutation()
							if len(perm) == 4 && perm[0] == 0 && perm[1] == 2 && perm[2] == 1 && perm[3] == 3 {
								abs = append(abs, cur.ID)
								cur = next
								curBHSD = !curBHSD
								continue
							}
						}
					}
					break
				}
				if outN == nil {
					continue
				}
				qOutNode = outN
				qNormNode = cand
				qOutAbsorbed = abs
				// If an odd number of BSHD<->BHSD transposes were traversed, cand's layout is flipped relative to outN (isBHSD).
				qOutIsBHSD = normBHSD
				break
			}
			if qOutNode == nil || qNormNode == nil {
				continue
			}

			qp := qNormNode.Data.(FusedLayerNormParams)
			numQHeads := qOutNode.Shape.Dimensions[headAxis]
			qSrc, qSrcIsBHSD, qPreAbs := peelViews(qNormNode.Inputs[0], qOutIsBHSD, B, numQHeads, S, headDim)
			qAbsorbed := append(qOutAbsorbed, qPreAbs...)
			qGammaID := -1
			if qp.HasGamma && len(qNormNode.Inputs) >= 2 {
				qGammaID = qNormNode.Inputs[1].ID
			}

			qOutID := qOutNode.ID
			kOutID := kDUS.ID
			vOutID := vDUS.ID
			leadID := max(qOutID, max(kOutID, vOutID))

			kCacheID := kDUS.Inputs[0].ID
			vCacheID := vDUS.Inputs[0].ID
			posID, posIDs := dusKeyPosSlice(dk)
			inputIDs := []int{qSrc.ID, kChain.srcID, vSrc.ID, kCacheID, vCacheID}
			if posID >= 0 {
				inputIDs = append(inputIDs, posID)
			} else {
				inputIDs = append(inputIDs, posIDs...)
			}
			if qGammaID >= 0 {
				inputIDs = append(inputIDs, qGammaID)
			}
			if kChain.hasGamma {
				inputIDs = append(inputIDs, kChain.gammaID)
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
			for _, other := range []int{qSrc.ID, kChain.srcID, vSrc.ID, qGammaID, kChain.gammaID, posID, vCacheID} {
				if other >= 0 && other == kCacheID {
					valid = false
					break
				}
			}
			for _, pid := range posIDs {
				if pid == kCacheID {
					valid = false
					break
				}
			}
			if valid {
				for _, other := range []int{qSrc.ID, kChain.srcID, vSrc.ID, qGammaID, kChain.gammaID, posID, kCacheID} {
					if other >= 0 && other == vCacheID {
						valid = false
						break
					}
				}
				for _, pid := range posIDs {
					if pid == vCacheID {
						valid = false
						break
					}
				}
			}
			if !valid || minConsumer[qOutID] <= leadID || minConsumer[kOutID] <= leadID || minConsumer[vOutID] <= leadID {
				continue
			}

			absorbedSet := make(map[int]bool, len(qAbsorbed)+len(kChain.absorbed)+len(vAbsorbed))
			overlap := false
			for _, list := range [][]int{qAbsorbed, kChain.absorbed, vAbsorbed} {
				for _, id := range list {
					if usedNode[id] || absorbedSet[id] {
						overlap = true
						break
					}
					absorbedSet[id] = true
				}
				if overlap {
					break
				}
			}
			if overlap {
				continue
			}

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
				QInID:     qSrc.ID,
				KInID:     kChain.srcID,
				VInID:     vSrc.ID,
				QGammaID:  qGammaID,
				KGammaID:  kChain.gammaID,
				CosID:     -1,
				SinID:     -1,
				KCacheID:  kCacheID,
				VCacheID:  vCacheID,
				PosID:     posID,
				PosIDs:    posIDs,
				QOutID:    qOutID,
				KOutID:    kOutID,
				VOutID:    vOutID,
				SeqAxis:   dk.seqAxis,
				QInIsBHSD: qSrcIsBHSD,
				KInIsBHSD: kChain.srcIsBHSD,
				VInIsBHSD: vSrcIsBHSD,
				HasQNorm:  true,
				HasQGamma: qp.HasGamma,
				HasKNorm:  true,
				HasKGamma: kChain.hasGamma,
				HasKCache: true,
				HasVCache: true,
				QEps:      float32(qp.Epsilon),
				QGammaOff: float32(qp.GammaOffset),
				KEps:      kChain.eps,
				KGammaOff: kChain.gammaOff,
			}
			state.FusedQKVPrep[leadID] = spec
			delete(state.FusedDUSChain, kDUS.ID)
			delete(state.FusedDUSChain, vDUS.ID)

			for _, outID := range spec.OutIDs() {
				usedNode[outID] = true
				if outID != leadID {
					g.Nodes[outID].Inputs = nil
					state.QKVPrepSkipped[outID] = leadID
				}
			}
			for id := range absorbedSet {
				usedNode[id] = true
				g.Nodes[id].Inputs = nil
			}
			changed = true
		}
	}

	// Third pass: fuse standalone K-only RoPE + K/V cache DynamicUpdateSlice / FusedDUSChain
	// (e.g., cross-attention / DFlash2 context KV cache append where no Q shares the same RoPE).
	for _, rk := range ropeGroupOrder {
		ropes := ropeGroups[rk]
		isBHSD := rk.seqAxis == 2
		headAxis := 3 - rk.seqAxis
		for _, kRope := range ropes {
			if usedNode[kRope.ID] || isAlreadyFusedOrSkipped(kRope.ID) {
				continue
			}
			if useCount[kRope.ID] != 1 || state.IsOutput[kRope.ID] || kRope.IsCaptured {
				continue
			}
			consID := soleConsumer[kRope.ID]
			if consID < 0 || usedNode[consID] {
				continue
			}
			kDUS := g.Nodes[consID]
			if kDUS.OpType != compute.OpTypeDynamicUpdateSlice || len(kDUS.Inputs) < 2 || kDUS.Inputs[1].ID != kRope.ID {
				continue
			}
			kDK, ok := dusValidKey(kDUS, rk.seqAxis)
			if !ok {
				continue
			}
			numKVHeads := kRope.Shape.Dimensions[headAxis]
			kChain := traceNormAndViews(kRope.Inputs[0], isBHSD, rk.batch, numKVHeads, rk.seqLen, rk.headDim)

			// Find matching sibling V DUS/DUSChain.
			var vDUS *Node
			var vSrcID = -1
			var vSrcIsBHSD = isBHSD
			var vAbsorbed []int
			kCacheShape := kDUS.Inputs[0].Shape
			kUpdShape := kDUS.Inputs[1].Shape
			for _, cand := range dusByKey[kDK] {
				if cand.ID == kDUS.ID || usedNode[cand.ID] || isAlreadyFusedOrSkipped(cand.ID) {
					continue
				}
				if !cand.Inputs[0].Shape.Equal(kCacheShape) || !cand.Inputs[1].Shape.Equal(kUpdShape) {
					continue
				}
				if cand.ID >= minConsumer[kDUS.ID] {
					continue
				}
				if cand.Inputs[0].ID == kDUS.Inputs[0].ID || cand.Inputs[1].ID == kRope.ID || cand.Inputs[1].ID == kDUS.ID {
					continue
				}
				vSrc, vBHSD, vAbs := peelViews(cand.Inputs[1], isBHSD, rk.batch, numKVHeads, rk.seqLen, rk.headDim)
				if vSrc.ID == kRope.ID || vSrc.ID == kDUS.ID {
					continue
				}
				vDUS = cand
				vSrcID = vSrc.ID
				vSrcIsBHSD = vBHSD
				vAbsorbed = vAbs
				break
			}
			if vDUS == nil {
				continue
			}

			kOutID := kDUS.ID
			vOutID := vDUS.ID
			leadID := max(kOutID, vOutID)
			kCacheID := kDUS.Inputs[0].ID
			vCacheID := vDUS.Inputs[0].ID
			posID, posIDs := dusKeyPosSlice(kDK)
			inputIDs := []int{kChain.srcID, vSrcID, rk.cosID, rk.sinID, kCacheID, vCacheID}
			if posID >= 0 {
				inputIDs = append(inputIDs, posID)
			} else {
				inputIDs = append(inputIDs, posIDs...)
			}
			if kChain.hasGamma {
				inputIDs = append(inputIDs, kChain.gammaID)
			}

			valid := true
			for _, inID := range inputIDs {
				if inID >= leadID {
					valid = false
					break
				}
			}
			if valid {
				for _, other := range []int{kChain.srcID, vSrcID, rk.cosID, rk.sinID, kChain.gammaID, posID, vCacheID} {
					if other >= 0 && other == kCacheID {
						valid = false
						break
					}
				}
				for _, pid := range posIDs {
					if pid == kCacheID {
						valid = false
						break
					}
				}
			}
			if valid {
				for _, other := range []int{kChain.srcID, vSrcID, rk.cosID, rk.sinID, kChain.gammaID, posID, kCacheID} {
					if other >= 0 && other == vCacheID {
						valid = false
						break
					}
				}
				for _, pid := range posIDs {
					if pid == vCacheID {
						valid = false
						break
					}
				}
			}
			if !valid || minConsumer[kOutID] <= leadID || minConsumer[vOutID] <= leadID {
				continue
			}

			absorbedSet := make(map[int]bool, len(kChain.absorbed)+len(vAbsorbed))
			overlap := false
			for _, list := range [][]int{kChain.absorbed, vAbsorbed} {
				for _, id := range list {
					if usedNode[id] || absorbedSet[id] {
						overlap = true
						break
					}
					absorbedSet[id] = true
				}
				if overlap {
					break
				}
			}
			if overlap {
				continue
			}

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
				QInID:       -1,
				KInID:       kChain.srcID,
				VInID:       vSrcID,
				QGammaID:    -1,
				KGammaID:    kChain.gammaID,
				CosID:       rk.cosID,
				SinID:       rk.sinID,
				KCacheID:    kCacheID,
				VCacheID:    vCacheID,
				PosID:       posID,
				PosIDs:      posIDs,
				QOutID:      -1,
				KOutID:      kOutID,
				VOutID:      vOutID,
				SeqAxis:     rk.seqAxis,
				KInIsBHSD:   kChain.srcIsBHSD,
				VInIsBHSD:   vSrcIsBHSD,
				Interleaved: rk.interleaved,
				HasKNorm:    kChain.hasNorm,
				HasKGamma:   kChain.hasGamma,
				HasKCache:   true,
				HasVCache:   true,
				KEps:        kChain.eps,
				KGammaOff:   kChain.gammaOff,
			}
			state.FusedQKVPrep[leadID] = spec
			delete(state.FusedDUSChain, kDUS.ID)
			delete(state.FusedDUSChain, vDUS.ID)

			for _, outID := range spec.OutIDs() {
				usedNode[outID] = true
				if outID != leadID {
					g.Nodes[outID].Inputs = nil
					state.QKVPrepSkipped[outID] = leadID
				}
			}
			usedNode[kRope.ID] = true
			g.Nodes[kRope.ID].Inputs = nil
			for id := range absorbedSet {
				usedNode[id] = true
				g.Nodes[id].Inputs = nil
			}
			changed = true
		}
	}

	// Fourth pass: fuse remaining unpaired Q-only RMSNorm + RoPE (e.g. KV-shared attention layers
	// in Gemma 4 layers 15..34 which only project Q and reuse K/V from an earlier layer).
	for _, rk := range ropeGroupOrder {
		isBHSD := rk.seqAxis == 2
		headAxis := 3 - rk.seqAxis
		for _, r := range ropeGroups[rk] {
			if usedNode[r.ID] || isAlreadyFusedOrSkipped(r.ID) {
				continue
			}
			numQHeads := r.Shape.Dimensions[headAxis]
			qChain := traceNormAndViews(r.Inputs[0], isBHSD, rk.batch, numQHeads, rk.seqLen, rk.headDim)
			if !qChain.hasNorm {
				continue
			}
			leadID := r.ID
			inputIDs := []int{qChain.srcID, rk.cosID, rk.sinID}
			if qChain.hasGamma {
				inputIDs = append(inputIDs, qChain.gammaID)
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
			overlap := false
			for _, id := range qChain.absorbed {
				if usedNode[id] {
					overlap = true
					break
				}
			}
			if overlap {
				continue
			}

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
			state.FusedQKVPrep[leadID] = FusedQKVPrepSpec{
				QInID:       qChain.srcID,
				KInID:       -1,
				VInID:       -1,
				QGammaID:    qChain.gammaID,
				KGammaID:    -1,
				CosID:       rk.cosID,
				SinID:       rk.sinID,
				KCacheID:    -1,
				VCacheID:    -1,
				PosID:       -1,
				QOutID:      leadID,
				KOutID:      -1,
				VOutID:      -1,
				SeqAxis:     rk.seqAxis,
				QInIsBHSD:   qChain.srcIsBHSD,
				Interleaved: rk.interleaved,
				HasQNorm:    true,
				HasQGamma:   qChain.hasGamma,
				QEps:        qChain.eps,
				QGammaOff:   qChain.gammaOff,
			}
			usedNode[leadID] = true
			for _, id := range qChain.absorbed {
				usedNode[id] = true
				g.Nodes[id].Inputs = nil
			}
			changed = true
		}
	}

	return changed
}
