// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"math"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func init() {
	Register(79, &FuseDecomposedSDPA{})
}

// FuseDecomposedSDPA recognizes decomposed 3D ([BH, S, D]) and 4D ([B, H, S, D])
// scaled dot-product attention subgraphs:
//
//	k_t    = Transpose(K, [..., rank-1, rank-2])       // optional when Q@K contracts last axes
//	scores = DotGeneral(Q [* scale], k_t)              // optional scalar Mul/Div on Q or scores
//	probs  = FusedSoftmax(scores, axis=rank-1)
//	out    = DotGeneral(probs, V)
//
// and replaces them with a single OpTypeFusedScaledDotProductAttention node (BHSD layout).
// At seqLen == 1 this collapses up to 5 serial GPU kernels (Mul + Transpose + DotGeneral +
// FusedSoftmax + DotGeneral) into a single FlashAttention launch; at seqLen > 1 it uses
// the zero-transpose hybrid batched-GEMM + fused scale/softmax SDPA path.
type FuseDecomposedSDPA struct{}

func (*FuseDecomposedSDPA) Name() string { return "FuseDecomposedSDPA" }

func isSDPAFloatDType(dt dtypes.DType) bool {
	return dt == dtypes.Float32 || dt == dtypes.Float64 || dt == dtypes.Float16 || dt == dtypes.BFloat16
}

func isValidSDPAAccOut(dt, accDT, outDT dtypes.DType) bool {
	if outDT != dtypes.InvalidDType && outDT != dt {
		return false
	}
	if accDT == dtypes.InvalidDType || accDT == dt {
		return true
	}
	return (dt == dtypes.Float16 || dt == dtypes.BFloat16) && accDT == dtypes.Float32
}

func isLeadingBatchAxes(axes []int, rank int) bool {
	want := rank - 2
	if len(axes) != want {
		return false
	}
	for i := range want {
		if axes[i] != i {
			return false
		}
	}
	return true
}

func isSwapLastTwoPerm(perm []int, rank int) bool {
	if len(perm) != rank {
		return false
	}
	for i := range rank - 2 {
		if perm[i] != i {
			return false
		}
	}
	return perm[rank-2] == rank-1 && perm[rank-1] == rank-2
}

func sdpaDimsCompatible(a, b int) bool {
	if a >= 0 && b >= 0 {
		return a == b
	}
	return true
}

func extractSDPAScalarMulDiv(n *Node, isDiv bool) (operand *Node, val float64, ok bool) {
	if n == nil || len(n.Inputs) != 2 {
		return nil, 0, false
	}
	if c, isC := extractHostFloatScalar(n.Inputs[1]); isC && !math.IsNaN(c) && !math.IsInf(c, 0) && c != 0 {
		if n.Inputs[0].Shape.Equal(n.Shape) {
			return n.Inputs[0], c, true
		}
	}
	if !isDiv {
		if c, isC := extractHostFloatScalar(n.Inputs[0]); isC && !math.IsNaN(c) && !math.IsInf(c, 0) && c != 0 {
			if n.Inputs[1].Shape.Equal(n.Shape) {
				return n.Inputs[1], c, true
			}
		}
	}
	return nil, 0, false
}

func (*FuseDecomposedSDPA) Apply(g *Graph, state *State) bool {
	nNodes := len(g.Nodes)
	if nNodes == 0 {
		return false
	}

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
			for _, cn := range capList {
				capturedBy[cn.ID] = append(capturedBy[cn.ID], step)
			}
		}
	}

	isSingleConsumer := func(node *Node, consumerID int) bool {
		if node == nil || state.IsOutput[node.ID] || len(capturedBy[node.ID]) > 0 {
			return false
		}
		cs := consumers[node.ID]
		return len(cs) == 1 && cs[0] == consumerID
	}

	// Returns true if node is only consumed by consumerID plus zero or more OpTypeDynamicDimensionSize nodes.
	isSingleNonDDSConsumer := func(node *Node, consumerID int) bool {
		if node == nil || state.IsOutput[node.ID] || len(capturedBy[node.ID]) > 0 {
			return false
		}
		found := false
		for _, cid := range consumers[node.ID] {
			if cid == consumerID {
				found = true
				continue
			}
			cn := g.Nodes[cid]
			if cn.OpType == compute.OpTypeDynamicDimensionSize && len(cn.Inputs) == 1 && cn.Inputs[0].ID == node.ID {
				continue
			}
			return false
		}
		return found
	}

	rewireDDS := func(fromNode, toNode *Node) {
		for _, cid := range consumers[fromNode.ID] {
			cn := g.Nodes[cid]
			if cn.OpType == compute.OpTypeDynamicDimensionSize && len(cn.Inputs) == 1 && cn.Inputs[0].ID == fromNode.ID {
				cn.Inputs[0] = toNode
			}
		}
	}

	changed := false
	for _, outNode := range g.Nodes {
		if !state.Live[outNode.ID] || outNode.OpType != compute.OpTypeDotGeneral || len(outNode.Inputs) != 2 {
			continue
		}
		dt := outNode.Shape.DType
		rank := outNode.Shape.Rank()
		if !isSDPAFloatDType(dt) || (rank != 3 && rank != 4) {
			continue
		}
		headDim := outNode.Shape.Dimensions[rank-1]
		if headDim <= 0 || headDim > ptx.SDPAMaxHeadDim {
			continue
		}

		// 1. Match P @ V: DotGeneral(probs, V, batch=[0..rank-3], lhsContract=[rank-1], rhsContract=[rank-2]).
		dPV, ok := outNode.Data.(DotGeneralAxesInfo)
		if !ok {
			continue
		}
		pvLC, pvLB, pvRC, pvRB, pvAcc, pvOut := dPV.DotGeneralAxes()
		if !isValidSDPAAccOut(dt, pvAcc, pvOut) ||
			!isLeadingBatchAxes(pvLB, rank) || !isLeadingBatchAxes(pvRB, rank) ||
			len(pvLC) != 1 || pvLC[0] != rank-1 ||
			len(pvRC) != 1 || pvRC[0] != rank-2 {
			continue
		}

		probsNode := outNode.Inputs[0]
		vNode := outNode.Inputs[1]
		if probsNode.Shape.DType != dt || vNode.Shape.DType != dt ||
			probsNode.Shape.Rank() != rank || vNode.Shape.Rank() != rank ||
			vNode.Shape.Dimensions[rank-1] != headDim {
			continue
		}

		// 2. Match FusedSoftmax(scores, axis=rank-1).
		if probsNode.OpType != compute.OpTypeFusedSoftmax || len(probsNode.Inputs) != 1 ||
			!isSingleConsumer(probsNode, outNode.ID) {
			continue
		}
		smInfo, ok := probsNode.Data.(SoftmaxAxisInfo)
		if !ok {
			continue
		}
		smAxis := smInfo.GetSoftmaxAxis()
		if smAxis < 0 {
			smAxis += rank
		}
		if smAxis != rank-1 {
			continue
		}

		// 3. Optionally absorb a single-consumer scalar Mul/Div on scores before Softmax.
		scale := 1.0
		scoresNode := probsNode.Inputs[0]
		scoresConsumerID := probsNode.ID
		if scoresNode.OpType == compute.OpTypeMul && isSingleConsumer(scoresNode, scoresConsumerID) {
			if rawScores, c, okMul := extractSDPAScalarMulDiv(scoresNode, false); okMul {
				scale *= c
				scoresConsumerID = scoresNode.ID
				scoresNode = rawScores
			}
		} else if scoresNode.OpType == compute.OpTypeDiv && isSingleConsumer(scoresNode, scoresConsumerID) {
			if rawScores, c, okDiv := extractSDPAScalarMulDiv(scoresNode, true); okDiv {
				scale /= c
				scoresConsumerID = scoresNode.ID
				scoresNode = rawScores
			}
		}

		// 4. Match Q @ K^T: DotGeneral(Q, K_or_Kt).
		if scoresNode.OpType != compute.OpTypeDotGeneral || len(scoresNode.Inputs) != 2 ||
			!isSingleConsumer(scoresNode, scoresConsumerID) {
			continue
		}
		dQK, ok := scoresNode.Data.(DotGeneralAxesInfo)
		if !ok {
			continue
		}
		qkLC, qkLB, qkRC, qkRB, qkAcc, qkOut := dQK.DotGeneralAxes()
		if !isValidSDPAAccOut(dt, qkAcc, qkOut) ||
			!isLeadingBatchAxes(qkLB, rank) || !isLeadingBatchAxes(qkRB, rank) ||
			len(qkLC) != 1 || qkLC[0] != rank-1 || len(qkRC) != 1 {
			continue
		}

		qNode := scoresNode.Inputs[0]
		rhsNode := scoresNode.Inputs[1]
		var kNode *Node
		if qkRC[0] == rank-1 {
			// Direct contraction on last axis D: rhsNode is already K[... , KV, D].
			kNode = rhsNode
		} else if qkRC[0] == rank-2 && rhsNode.OpType == compute.OpTypeTranspose && len(rhsNode.Inputs) >= 1 {
			tpInfo, okTP := rhsNode.Data.(TransposePermInfo)
			if !okTP || !isSwapLastTwoPerm(tpInfo.GetPermutation(), rank) {
				continue
			}
			if epMut, okEp := rhsNode.Data.(TransposeEpilogueMutator); okEp && (epMut.HasTransposeScale() || epMut.HasTransposeResidual()) {
				continue
			}
			kNode = rhsNode.Inputs[0]
		} else {
			continue
		}

		if qNode.Shape.DType != dt || kNode.Shape.DType != dt ||
			qNode.Shape.Rank() != rank || kNode.Shape.Rank() != rank ||
			qNode.Shape.Dimensions[rank-1] != headDim || kNode.Shape.Dimensions[rank-1] != headDim {
			continue
		}
		// Verify static batch/head/KV dimensions match.
		dimsOK := true
		for ax := range rank - 2 {
			if !sdpaDimsCompatible(qNode.Shape.Dimensions[ax], kNode.Shape.Dimensions[ax]) ||
				!sdpaDimsCompatible(qNode.Shape.Dimensions[ax], vNode.Shape.Dimensions[ax]) {
				dimsOK = false
				break
			}
		}
		if !dimsOK || !sdpaDimsCompatible(kNode.Shape.Dimensions[rank-2], vNode.Shape.Dimensions[rank-2]) {
			continue
		}
		// Verify output shape matches Q shape (including dynamic dims).
		if !sdpaDimsCompatible(outNode.Shape.Dimensions[rank-2], qNode.Shape.Dimensions[rank-2]) {
			continue
		}
		if math.IsNaN(scale) || math.IsInf(scale, 0) || scale == 0 {
			continue
		}

		// 5. Optionally absorb a single-consumer scalar pre-scale Mul on Q (either directly
		//    or behind a zero-copy Reshape/DynamicReshape/Transpose/Identity chain, as emitted
		//    by PyTorch/ONNX multi-head attention).
		var mulToBypass *Node
		var mulConsumer *Node
		var mulRawQ *Node
		var mulScale float64
		cur := qNode
		curConsumerID := scoresNode.ID
		for depth := 0; depth < 5; depth++ {
			if cur.OpType == compute.OpTypeMul && isSingleNonDDSConsumer(cur, curConsumerID) {
				if rawQ, c, okMul := extractSDPAScalarMulDiv(cur, false); okMul {
					candScale := scale * c
					if !math.IsNaN(candScale) && !math.IsInf(candScale, 0) && candScale != 0 {
						mulToBypass = cur
						if depth > 0 {
							mulConsumer = g.Nodes[curConsumerID]
						}
						mulRawQ = rawQ
						mulScale = candScale
					}
				}
				break
			}
			switch cur.OpType {
			case compute.OpTypeReshape, compute.OpTypeDynamicReshape, compute.OpTypeTranspose, compute.OpTypeIdentity:
				if len(cur.Inputs) >= 1 && isSingleNonDDSConsumer(cur, curConsumerID) {
					if cur.OpType == compute.OpTypeTranspose {
						if epMut, okEp := cur.Data.(TransposeEpilogueMutator); okEp && (epMut.HasTransposeScale() || epMut.HasTransposeResidual()) {
							depth = 5
							continue
						}
					}
					curConsumerID = cur.ID
					cur = cur.Inputs[0]
					continue
				}
			}
			break
		}
		if mulToBypass != nil {
			rewireDDS(mulToBypass, mulRawQ)
			if mulConsumer == nil {
				qNode = mulRawQ
			} else {
				mulConsumer.Inputs[0] = mulRawQ
			}
			scale = mulScale
		}

		numHeads := 0
		numKVHeads := 0
		if rank == 4 {
			if qNode.Shape.Dimensions[1] != shapes.DynamicDim {
				numHeads = qNode.Shape.Dimensions[1]
			}
			if kNode.Shape.Dimensions[1] != shapes.DynamicDim {
				numKVHeads = kNode.Shape.Dimensions[1]
			}
		} else {
			if qNode.Shape.Dimensions[0] != shapes.DynamicDim {
				numHeads = qNode.Shape.Dimensions[0]
			}
			if kNode.Shape.Dimensions[0] != shapes.DynamicDim {
				numKVHeads = kNode.Shape.Dimensions[0]
			}
		}

		outNode.OpType = compute.OpTypeFusedScaledDotProductAttention
		outNode.Inputs = []*Node{qNode, kNode, vNode}
		outNode.Data = FusedSDPAParams{
			NumHeads:   numHeads,
			NumKVHeads: numKVHeads,
			AxesLayout: compute.AttentionAxesLayoutBHSD,
			Scale:      scale,
		}
		changed = true
	}
	return changed
}
