// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"encoding/binary"
	"math"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
)

func init() {
	// Run just before FuseLayerNormResidual (80) and FuseAttentionQKVPrep (70) so
	// fused decomposed RMSNorms (including F16/BF16 -> F32 -> F16/BF16 patterns)
	// immediately unlock residual-add, sandwich-norm, and QKV-prep fusion.
	Register(81, &FuseDecomposedNorm{})
}

// FuseDecomposedNorm recognizes decomposed trailing-axis L2Norm and RMSNorm subgraphs
// across all 4 fused float dtypes (Float32, Float64, Float16, BFloat16) and rewrites
// them into a single OpTypeFusedLayerNorm node (executed by the 128-bit vectorized
// single-pass register-cached warp/block kernels for F32/F16/BF16 and fused_layernorm_f64
// for F64).
//
// Recognized patterns (both static and dynamic shapes):
//   - L2Norm:  x * rsqrt(sum(x^2, axis=-1) + eps) [* scalarScale]
//   - RMSNorm: x * rsqrt(mean(x^2, axis=-1) + eps) [* (gamma[D] + off) | * scalarScale]
//   - RMSNorm: x / sqrt(mean(x^2, axis=-1) + eps) [* (gamma[D] + off) | * scalarScale]
//   - Mixed-precision F16/BF16 RMSNorm:
//     ConvertDType(FusedLayerNorm(ConvertDType(x[F16/BF16], F32), gamma[F32]?), F16/BF16)
//     -> FusedLayerNorm(x[F16/BF16], gamma[F32]?) (all internal stats run in FP32).
type FuseDecomposedNorm struct{}

func (*FuseDecomposedNorm) Name() string { return "FuseDecomposedNorm" }

func (*FuseDecomposedNorm) Apply(g *Graph, state *State) bool {
	useCount := state.CountUses(g)
	consumers := make([][]*Node, len(g.Nodes))
	for step, node := range g.Nodes {
		if !state.Live[step] {
			continue
		}
		for _, in := range node.Inputs {
			consumers[in.ID] = append(consumers[in.ID], node)
		}
	}
	modified := false

	// Stage 1: Fuse x * rsqrt(reduce_sum(x^2, -1) [* 1/D] + eps) or
	// x / sqrt(reduce_sum(x^2, -1) [* 1/D] + eps) -> FusedLayerNorm.
	for step, node := range g.Nodes {
		if !state.Live[step] || len(node.Inputs) != 2 {
			continue
		}
		if !IsFusedFloatDType(node.Shape.DType) || node.Shape.Rank() < 1 || node.Shape.IsZeroSize() {
			continue
		}
		switch node.OpType {
		case compute.OpTypeMul:
			if tryFuseNormOp(node, node.Inputs[0], node.Inputs[1], false, state, useCount, consumers) ||
				tryFuseNormOp(node, node.Inputs[1], node.Inputs[0], false, state, useCount, consumers) {
				modified = true
			}
		case compute.OpTypeDiv:
			if tryFuseNormOp(node, node.Inputs[0], node.Inputs[1], true, state, useCount, consumers) {
				modified = true
			}
		}
	}

	if modified {
		state.PruneDead(g)
		useCount = state.CountUses(g)
	}

	// Stage 2: Fold a trailing scalar scale or 1D per-channel (gamma [+ offset]) multiply into a
	// single-consumer trailing-axis FusedLayerNorm that has no gamma/beta/residual yet.
	stage2Mod := false
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeMul || len(node.Inputs) != 2 {
			continue
		}
		if !IsFusedFloatDType(node.Shape.DType) || node.Shape.Rank() < 1 || node.Shape.IsZeroSize() {
			continue
		}
		if tryFoldTrailingScaleOrGamma(node, node.Inputs[0], node.Inputs[1], state, useCount) ||
			tryFoldTrailingScaleOrGamma(node, node.Inputs[1], node.Inputs[0], state, useCount) {
			stage2Mod = true
			modified = true
		}
	}

	if stage2Mod {
		state.PruneDead(g)
		useCount = state.CountUses(g)
	}

	// Stage 3: Collapse mixed-precision F16/BF16 -> F32 -> FusedLayerNorm(F32) -> F16/BF16
	// directly into native F16/BF16 FusedLayerNorm (keeping Float32 gamma/beta as-is since
	// compute-cuda executes all F16/BF16 LayerNorm/RMSNorm math in FP32 and supports F32 params).
	for step, node := range g.Nodes {
		if !state.Live[step] || node.OpType != compute.OpTypeConvertDType || len(node.Inputs) != 1 {
			continue
		}
		origDT := node.Shape.DType
		if origDT != dtypes.Float16 && origDT != dtypes.BFloat16 {
			continue
		}
		lnNode := node.Inputs[0]
		if !state.Live[lnNode.ID] || lnNode.OpType != compute.OpTypeFusedLayerNorm || lnNode.Shape.DType != dtypes.Float32 {
			continue
		}
		if useCount[lnNode.ID] != 1 || state.IsOutput[lnNode.ID] || lnNode.IsCaptured || len(lnNode.Inputs) < 1 {
			continue
		}
		p, ok := lnNode.Data.(FusedLayerNormParams)
		if !ok || p.ResidualMode != LayerNormResidualNone {
			continue
		}
		castIn := lnNode.Inputs[0]
		if !state.Live[castIn.ID] || castIn.OpType != compute.OpTypeConvertDType || len(castIn.Inputs) != 1 {
			continue
		}
		origX := castIn.Inputs[0]
		if origX.Shape.DType != origDT || !ShapesMatchForBinaryFusion(origX.Shape, node.Shape) {
			continue
		}
		newInputs := make([]*Node, len(lnNode.Inputs))
		newInputs[0] = origX
		copy(newInputs[1:], lnNode.Inputs[1:])
		node.OpType = compute.OpTypeFusedLayerNorm
		node.Inputs = newInputs
		node.Data = p
		state.Live[lnNode.ID] = false
		if useCount[castIn.ID] == 1 && !state.IsOutput[castIn.ID] && !castIn.IsCaptured {
			state.Live[castIn.ID] = false
		}
		modified = true
	}

	return modified
}

func tryFuseNormOp(outNode, x, denomOrInvStd *Node, isDiv bool, state *State, useCount []int, consumers [][]*Node) bool {
	if x == denomOrInvStd || !ShapesMatchForBinaryFusion(x.Shape, outNode.Shape) {
		return false
	}
	rank := x.Shape.Rank()
	lastAxis := rank - 1
	normDim := x.Shape.Dimensions[lastAxis]

	absorbed := make([]*Node, 0, 8)
	var dimSizeRewires []*Node
	// canAbsorb accepts nodes with 1 real data consumer plus any number of
	// OpTypeDynamicDimensionSize consumers on axes whose size matches x.
	canAbsorb := func(n *Node) bool {
		if n == nil || !state.Live[n.ID] || state.IsOutput[n.ID] || n.IsCaptured {
			return false
		}
		if useCount[n.ID] == 1 {
			return true
		}
		realUses := 0
		var localRewires []*Node
		for _, c := range consumers[n.ID] {
			if !state.Live[c.ID] {
				continue
			}
			if c.OpType == compute.OpTypeDynamicDimensionSize && len(c.Inputs) == 1 && c.Inputs[0] == n {
				ap, ok := c.Data.(AxisProvider)
				if !ok {
					return false
				}
				ax := ap.GetAxis()
				if ax < 0 || ax >= rank {
					return false
				}
				if ax == lastAxis && (n.Shape.Rank() != rank || n.Shape.Dimensions[lastAxis] != x.Shape.Dimensions[lastAxis]) {
					return false
				}
				localRewires = append(localRewires, c)
				continue
			}
			realUses++
		}
		if realUses != 1 {
			return false
		}
		dimSizeRewires = append(dimSizeRewires, localRewires...)
		return true
	}

	// 1. Unwrap explicit BroadcastInDim or accept implicit NumPy-broadcasted [outer..., 1] input.
	cur, ok := unwrapTrailingAxisBroadcast(denomOrInvStd, x.Shape)
	if ok {
		if !canAbsorb(denomOrInvStd) {
			return false
		}
		absorbed = append(absorbed, denomOrInvStd)
	} else if isImplicitTrailingBroadcastShape(denomOrInvStd.Shape, x.Shape) || normDim == 1 {
		cur = denomOrInvStd
	} else {
		return false
	}

	// 2. For Div: match Sqrt(v); for Mul: match Rsqrt(v) or Div(1.0, Sqrt(v)).
	if isDiv {
		if cur.OpType != compute.OpTypeSqrt || len(cur.Inputs) != 1 || !canAbsorb(cur) {
			return false
		}
		absorbed = append(absorbed, cur)
		cur = cur.Inputs[0]
	} else {
		switch cur.OpType {
		case compute.OpTypeRsqrt:
			if len(cur.Inputs) != 1 || !canAbsorb(cur) {
				return false
			}
			absorbed = append(absorbed, cur)
			cur = cur.Inputs[0]
		case compute.OpTypeDiv:
			if len(cur.Inputs) != 2 || !canAbsorb(cur) {
				return false
			}
			one, okOne := extractHostFloatScalar(cur.Inputs[0])
			sqrtNode := cur.Inputs[1]
			if !okOne || one != 1.0 || sqrtNode.OpType != compute.OpTypeSqrt || len(sqrtNode.Inputs) != 1 || !canAbsorb(sqrtNode) {
				return false
			}
			absorbed = append(absorbed, cur, sqrtNode)
			cur = sqrtNode.Inputs[0]
		default:
			return false
		}
	}

	// 3. Optional Add(stat, eps) or Add(eps, stat) with finite eps >= 0.
	eps := 0.0
	if cur.OpType == compute.OpTypeAdd && len(cur.Inputs) == 2 && canAbsorb(cur) {
		if c, okC := extractHostFloatScalar(cur.Inputs[1]); okC && !math.IsNaN(c) && !math.IsInf(c, 0) && c >= 0 {
			eps = c
			absorbed = append(absorbed, cur)
			cur = cur.Inputs[0]
		} else if c, okC := extractHostFloatScalar(cur.Inputs[0]); okC && !math.IsNaN(c) && !math.IsInf(c, 0) && c >= 0 {
			eps = c
			absorbed = append(absorbed, cur)
			cur = cur.Inputs[1]
		}
	}

	// Helper to peel trailing size-1 Reshape / DynamicReshape / Identity wrappers.
	peelReshapes := func(n *Node) (*Node, bool) {
		for range 2 {
			if n.OpType == compute.OpTypeIdentity && len(n.Inputs) == 1 {
				if !canAbsorb(n) {
					return nil, false
				}
				absorbed = append(absorbed, n)
				n = n.Inputs[0]
				continue
			}
			if (n.OpType == compute.OpTypeReshape || n.OpType == compute.OpTypeDynamicReshape) && len(n.Inputs) >= 1 {
				src := n.Inputs[0]
				if isTrailingKeepDimReshape(src.Shape, n.Shape, x.Shape) {
					if !canAbsorb(n) {
						return nil, false
					}
					absorbed = append(absorbed, n)
					n = src
					continue
				}
			}
			break
		}
		return n, true
	}

	cur, ok = peelReshapes(cur)
	if !ok {
		return false
	}

	// 4. Optional RMS mean divisor: Mul(sum, 1/D) or Div(sum, D).
	isRMS := false
	if cur.OpType == compute.OpTypeMul && len(cur.Inputs) == 2 {
		if normDim <= 0 || !canAbsorb(cur) {
			return false
		}
		invD := 1.0 / float64(normDim)
		if c, okC := extractHostFloatScalar(cur.Inputs[1]); okC && floatScalarMatchesInDType(x.Shape.DType, c, invD) {
			isRMS = true
			absorbed = append(absorbed, cur)
			cur = cur.Inputs[0]
		} else if c, okC := extractHostFloatScalar(cur.Inputs[0]); okC && floatScalarMatchesInDType(x.Shape.DType, c, invD) {
			isRMS = true
			absorbed = append(absorbed, cur)
			cur = cur.Inputs[1]
		} else {
			return false
		}
	} else if cur.OpType == compute.OpTypeDiv && len(cur.Inputs) == 2 {
		if normDim <= 0 || !canAbsorb(cur) {
			return false
		}
		c, okC := extractHostFloatScalar(cur.Inputs[1])
		if !okC || !floatScalarMatchesInDType(x.Shape.DType, c, float64(normDim)) {
			return false
		}
		isRMS = true
		absorbed = append(absorbed, cur)
		cur = cur.Inputs[0]
	}

	cur, ok = peelReshapes(cur)
	if !ok {
		return false
	}

	// 5. Match ReduceSum(sq, [lastAxis]).
	if cur.OpType != compute.OpTypeReduceSum || len(cur.Inputs) != 1 || !canAbsorb(cur) {
		return false
	}
	rp, ok := cur.Data.(ReduceParams)
	if !ok || len(rp.Axes) != 1 || rp.Axes[0] != lastAxis {
		return false
	}
	absorbed = append(absorbed, cur)
	sqNode := cur.Inputs[0]

	// 6. Match sqNode = Mul(x, x) or Pow(x, 2).
	if !canAbsorb(sqNode) {
		return false
	}
	switch sqNode.OpType {
	case compute.OpTypeMul:
		if len(sqNode.Inputs) != 2 || sqNode.Inputs[0] != x || sqNode.Inputs[1] != x {
			return false
		}
	case compute.OpTypePow:
		if len(sqNode.Inputs) != 2 || sqNode.Inputs[0] != x {
			return false
		}
		expVal, okExp := extractHostFloatScalar(sqNode.Inputs[1])
		if !okExp || expVal != 2.0 {
			return false
		}
	default:
		return false
	}
	absorbed = append(absorbed, sqNode)

	// Rewrite outNode in-place into OpTypeFusedLayerNorm.
	outNode.OpType = compute.OpTypeFusedLayerNorm
	outNode.Inputs = []*Node{x}
	outNode.Data = FusedLayerNormParams{
		Axes:      []int{lastAxis},
		Epsilon:   eps,
		IsRMSNorm: true,
		IsL2Norm:  !isRMS,
	}
	// Rewire any DynamicDimensionSize consumers of absorbed intermediates onto x
	// (which has identical dimensions on the queried axes).
	for _, ds := range dimSizeRewires {
		ds.Inputs[0] = x
		consumers[x.ID] = append(consumers[x.ID], ds)
	}
	for _, dead := range absorbed {
		state.Live[dead.ID] = false
	}
	return true
}

func tryFoldTrailingScaleOrGamma(postMul, normCand, other *Node, state *State, useCount []int) bool {
	if normCand == other || !state.Live[normCand.ID] || normCand.OpType != compute.OpTypeFusedLayerNorm {
		return false
	}
	if useCount[normCand.ID] != 1 || state.IsOutput[normCand.ID] || normCand.IsCaptured {
		return false
	}
	p, ok := normCand.Data.(FusedLayerNormParams)
	if !ok || p.HasGamma || p.HasBeta || p.HasOutputScale || p.ResidualMode != LayerNormResidualNone {
		return false
	}
	rank := normCand.Shape.Rank()
	lastAxis := rank - 1
	if len(p.Axes) != 1 || p.Axes[0] != lastAxis || !ShapesMatchForBinaryFusion(normCand.Shape, postMul.Shape) {
		return false
	}

	// Option A: Fold trailing scalar constant multiplier (e.g. L2Norm(q) * queryScale).
	if scale, okScale := extractHostFloatScalar(other); okScale && !math.IsNaN(scale) && !math.IsInf(scale, 0) {
		p.HasOutputScale = true
		p.OutputScale = scale
		postMul.OpType = compute.OpTypeFusedLayerNorm
		postMul.Inputs = append([]*Node(nil), normCand.Inputs...)
		postMul.Data = p
		state.Live[normCand.ID] = false
		return true
	}

	// Option B: Fold trailing 1D per-channel gamma (explicit BroadcastInDim or implicit
	// NumPy broadcast of [D] / [1,...,1,D], optionally preceded by Reshape and/or Add(gamma, scalarOffset)).
	normDim := normCand.Shape.Dimensions[lastAxis]
	if normDim <= 0 || rank < 2 || !state.Live[other.ID] {
		return false
	}
	var gammaSrc *Node
	var deadGammaNodes []*Node
	if useCount[other.ID] == 1 && !state.IsOutput[other.ID] && !other.IsCaptured {
		if src, okGamma := unwrapLastAxisGammaBroadcast(other, normCand.Shape); okGamma {
			gammaSrc = src
			deadGammaNodes = append(deadGammaNodes, other)
		}
	}
	if gammaSrc == nil && isImplicitLastAxisGammaShape(other.Shape, normCand.Shape) {
		gammaSrc = other
	}
	if gammaSrc != nil {
		gammaOffset := 0.0
		// Unwrap optional single-use Reshape([D] -> [1,...,1,D]) and Add(gamma, scalarOffset).
		for range 3 {
			if useCount[gammaSrc.ID] != 1 || state.IsOutput[gammaSrc.ID] || gammaSrc.IsCaptured {
				break
			}
			if gammaSrc.OpType == compute.OpTypeReshape && len(gammaSrc.Inputs) == 1 &&
				!gammaSrc.Inputs[0].Shape.IsDynamic() && gammaSrc.Inputs[0].Shape.Size() == normDim &&
				gammaSrc.Inputs[0].Shape.DType == gammaSrc.Shape.DType {
				deadGammaNodes = append(deadGammaNodes, gammaSrc)
				gammaSrc = gammaSrc.Inputs[0]
				continue
			}
			if gammaOffset == 0 && gammaSrc.OpType == compute.OpTypeAdd && len(gammaSrc.Inputs) == 2 {
				if c, okC := extractHostFloatScalar(gammaSrc.Inputs[1]); okC && !math.IsNaN(c) && !math.IsInf(c, 0) &&
					gammaSrc.Inputs[0].Shape.DType == gammaSrc.Shape.DType && gammaSrc.Inputs[0].Shape.Size() == normDim {
					gammaOffset = c
					deadGammaNodes = append(deadGammaNodes, gammaSrc)
					gammaSrc = gammaSrc.Inputs[0]
					continue
				}
				if c, okC := extractHostFloatScalar(gammaSrc.Inputs[0]); okC && !math.IsNaN(c) && !math.IsInf(c, 0) &&
					gammaSrc.Inputs[1].Shape.DType == gammaSrc.Shape.DType && gammaSrc.Inputs[1].Shape.Size() == normDim {
					gammaOffset = c
					deadGammaNodes = append(deadGammaNodes, gammaSrc)
					gammaSrc = gammaSrc.Inputs[1]
					continue
				}
			}
			break
		}
		p.HasGamma = true
		p.GammaOffset = gammaOffset
		postMul.OpType = compute.OpTypeFusedLayerNorm
		postMul.Inputs = []*Node{normCand.Inputs[0], gammaSrc}
		postMul.Data = p
		state.Live[normCand.ID] = false
		for _, dn := range deadGammaNodes {
			state.Live[dn.ID] = false
		}
		return true
	}
	return false
}

// unwrapTrailingAxisBroadcast checks whether node broadcasts a per-row tensor
// shaped [outer..., 1] or [outer...] along the last axis to match xShape [outer..., D].
func unwrapTrailingAxisBroadcast(node *Node, xShape shapes.Shape) (*Node, bool) {
	if (node.OpType != compute.OpTypeBroadcastInDim && node.OpType != compute.OpTypeDynamicBroadcastInDim) || len(node.Inputs) < 1 {
		return nil, false
	}
	bp, ok := node.Data.(BroadcastAxesProvider)
	if !ok {
		return nil, false
	}
	bAxes := bp.GetBroadcastAxes()
	src := node.Inputs[0]
	if src.Shape.DType != xShape.DType {
		return nil, false
	}
	rank := xShape.Rank()
	switch src.Shape.Rank() {
	case rank:
		if len(bAxes) != rank || src.Shape.Dimensions[rank-1] != 1 {
			return nil, false
		}
		for i := range rank {
			if bAxes[i] != i {
				return nil, false
			}
		}
		for i := range rank - 1 {
			if !normDimsCompatible(src.Shape.Dimensions[i], xShape.Dimensions[i]) {
				return nil, false
			}
		}
		return src, true
	case rank - 1:
		if len(bAxes) != rank-1 {
			return nil, false
		}
		for i := range rank - 1 {
			if bAxes[i] != i || !normDimsCompatible(src.Shape.Dimensions[i], xShape.Dimensions[i]) {
				return nil, false
			}
		}
		return src, true
	default:
		return nil, false
	}
}

// unwrapLastAxisGammaBroadcast checks whether node broadcasts a 1D per-channel vector
// of length normDim (either [D] or [1,...,1,D]) onto the last axis of targetShape.
func unwrapLastAxisGammaBroadcast(node *Node, targetShape shapes.Shape) (*Node, bool) {
	if (node.OpType != compute.OpTypeBroadcastInDim && node.OpType != compute.OpTypeDynamicBroadcastInDim) || len(node.Inputs) < 1 {
		return nil, false
	}
	bp, ok := node.Data.(BroadcastAxesProvider)
	if !ok {
		return nil, false
	}
	bAxes := bp.GetBroadcastAxes()
	src := node.Inputs[0]
	rank := targetShape.Rank()
	lastAxis := rank - 1
	normDim := targetShape.Dimensions[lastAxis]
	if src.Shape.DType != targetShape.DType || src.Shape.IsDynamic() || src.Shape.Size() != normDim {
		return nil, false
	}
	if len(bAxes) != src.Shape.Rank() {
		return nil, false
	}
	foundLast := false
	for i, dim := range src.Shape.Dimensions {
		if bAxes[i] == lastAxis {
			if dim != normDim {
				return nil, false
			}
			foundLast = true
		} else if dim != 1 {
			return nil, false
		}
	}
	if !foundLast {
		return nil, false
	}
	return src, true
}

func isTrailingKeepDimReshape(srcShape, dstShape, xShape shapes.Shape) bool {
	if srcShape.DType != xShape.DType || dstShape.DType != xShape.DType {
		return false
	}
	rank := xShape.Rank()
	checkOuter := func(s shapes.Shape) bool {
		for i := range rank - 1 {
			if !normDimsCompatible(s.Dimensions[i], xShape.Dimensions[i]) {
				return false
			}
		}
		return true
	}
	if srcShape.Rank() == rank-1 && dstShape.Rank() == rank && dstShape.Dimensions[rank-1] == 1 {
		return checkOuter(srcShape) && checkOuter(dstShape)
	}
	if srcShape.Rank() == rank && dstShape.Rank() == rank-1 && srcShape.Dimensions[rank-1] == 1 {
		return checkOuter(srcShape) && checkOuter(dstShape)
	}
	return false
}

func normDimsCompatible(a, b int) bool {
	return a < 0 || b < 0 || a == b
}

// isImplicitTrailingBroadcastShape reports whether srcShape is [outer..., 1] matching
// xShape [outer..., D] for implicit NumPy-style broadcasting in Mul(x, invStd).
func isImplicitTrailingBroadcastShape(srcShape, xShape shapes.Shape) bool {
	rank := xShape.Rank()
	if srcShape.DType != xShape.DType || srcShape.Rank() != rank || srcShape.Dimensions[rank-1] != 1 {
		return false
	}
	for i := range rank - 1 {
		if !normDimsCompatible(srcShape.Dimensions[i], xShape.Dimensions[i]) {
			return false
		}
	}
	return true
}

// isImplicitLastAxisGammaShape reports whether gammaShape is [D] or [1,...,1,D] matching
// the last axis of targetShape (rank >= 2) for implicit NumPy-style broadcasting in Mul.
func isImplicitLastAxisGammaShape(gammaShape, targetShape shapes.Shape) bool {
	rank := targetShape.Rank()
	normDim := targetShape.Dimensions[rank-1]
	if rank < 2 || normDim <= 0 || gammaShape.DType != targetShape.DType || gammaShape.IsDynamic() {
		return false
	}
	if gammaShape.Size() != normDim {
		return false
	}
	gRank := gammaShape.Rank()
	if gRank == 1 {
		return gammaShape.Dimensions[0] == normDim
	}
	if gRank != rank {
		return false
	}
	for i := range rank - 1 {
		if gammaShape.Dimensions[i] != 1 {
			return false
		}
	}
	return gammaShape.Dimensions[rank-1] == normDim
}

// floatScalarMatchesInDType reports whether got equals want after rounding want to dt
// (accounting for Float16/BFloat16/Float32 quantization of non-power-of-two 1/D reciprocals).
func floatScalarMatchesInDType(dt dtypes.DType, got, want float64) bool {
	var target float64
	var relTol float64
	switch dt {
	case dtypes.Float64:
		target = want
		relTol = 1e-12
	case dtypes.Float32:
		target = float64(float32(want))
		relTol = 1e-6
	case dtypes.Float16:
		target = float64(float16.FromFloat32(float32(want)).Float32())
		relTol = 1e-3
	case dtypes.BFloat16:
		target = float64(bfloat16.FromFloat32(float32(want)).Float32())
		relTol = 1e-2
	default:
		return false
	}
	return math.Abs(got-target) <= relTol*math.Abs(target)+1e-12
}

// extractHostFloatScalar unwraps scalar BroadcastInDim/Reshape/Identity/ConvertDType
// chains over a host-backed size-1 Constant and returns its float64 value.
func extractHostFloatScalar(n *Node) (float64, bool) {
	for range 4 {
		if n == nil {
			return 0, false
		}
		switch n.OpType {
		case compute.OpTypeConstant:
			if n.Shape.IsDynamic() || n.Shape.Size() != 1 || len(n.ConstBytes) == 0 {
				return 0, false
			}
			return decodeHostScalarAsFloat64(n.Shape.DType, n.ConstBytes)
		case compute.OpTypeBroadcastInDim, compute.OpTypeDynamicBroadcastInDim,
			compute.OpTypeReshape, compute.OpTypeDynamicReshape,
			compute.OpTypeIdentity, compute.OpTypeConvertDType:
			if len(n.Inputs) < 1 {
				return 0, false
			}
			n = n.Inputs[0]
		default:
			return 0, false
		}
	}
	return 0, false
}

func decodeHostScalarAsFloat64(dt dtypes.DType, b []byte) (float64, bool) {
	switch dt {
	case dtypes.Float32:
		if len(b) < 4 {
			return 0, false
		}
		return float64(math.Float32frombits(binary.LittleEndian.Uint32(b[:4]))), true
	case dtypes.Float64:
		if len(b) < 8 {
			return 0, false
		}
		return math.Float64frombits(binary.LittleEndian.Uint64(b[:8])), true
	case dtypes.Float16:
		if len(b) < 2 {
			return 0, false
		}
		return float64(float16.FromBits(binary.LittleEndian.Uint16(b[:2])).Float32()), true
	case dtypes.BFloat16:
		if len(b) < 2 {
			return 0, false
		}
		return float64(bfloat16.FromBits(binary.LittleEndian.Uint16(b[:2])).Float32()), true
	case dtypes.Int32:
		if len(b) < 4 {
			return 0, false
		}
		return float64(int32(binary.LittleEndian.Uint32(b[:4]))), true
	case dtypes.Int64:
		if len(b) < 8 {
			return 0, false
		}
		return float64(int64(binary.LittleEndian.Uint64(b[:8]))), true
	case dtypes.Uint32:
		if len(b) < 4 {
			return 0, false
		}
		return float64(binary.LittleEndian.Uint32(b[:4])), true
	case dtypes.Uint64:
		if len(b) < 8 {
			return 0, false
		}
		return float64(binary.LittleEndian.Uint64(b[:8])), true
	default:
		return 0, false
	}
}
