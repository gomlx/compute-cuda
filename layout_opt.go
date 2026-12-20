// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
)

// minNCHWConvsForLayoutOpt is the minimum number of eligible float 2D NCHW/OIHW ConvGeneral
// nodes required before converting a function's 4D vision trunk from NCHW to NHWC.
// Avoids unnecessary layout transforms on tiny graphs or single-conv models (e.g. ViT patch stem).
var minNCHWConvsForLayoutOpt = 4

var (
	permNCHWToNHWC    = [4]int{0, 2, 3, 1}
	permNHWCToNCHW    = [4]int{0, 3, 1, 2}
	mapAxisNCHWToNHWC = [4]int{0, 3, 1, 2}
)

func permuteShape4D(s shapes.Shape, perm [4]int) (shapes.Shape, bool) {
	if s.Rank() != 4 {
		return shapes.Shape{}, false
	}
	out, err := shapeinference.Transpose(s, perm[:])
	if err != nil {
		return shapes.Shape{}, false
	}
	return out, true
}

func isFloatConvDType(dt dtypes.DType) bool {
	return dt == dtypes.Float32 || dt == dtypes.Float16 || dt == dtypes.BFloat16 || dt == dtypes.Float64
}

func isNCHWConvSeed(node *irNode) bool {
	if node.opType != compute.OpTypeConvGeneral || len(node.inputs) != 2 || node.shape.Rank() != 4 {
		return false
	}
	dt := node.shape.DType
	if !isFloatConvDType(dt) || node.inputs[0].shape.DType != dt || node.inputs[1].shape.DType != dt {
		return false
	}
	if node.inputs[0].shape.Rank() != 4 || node.inputs[1].shape.Rank() != 4 {
		return false
	}
	p, ok := node.data.(convGeneralParams)
	if !ok || p.BatchGroupCount != 1 {
		return false
	}
	hasInDil := false
	for _, d := range p.InputDilations {
		if d > 1 {
			hasInDil = true
			break
		}
	}
	if hasInDil {
		// Transposed 2D NHWC convs use our fast zero-atomic col2im_2d_nhwc path when
		// ChannelGroupCount == 1, Stride == 1, and KernelDilation == 1.
		gc := p.ChannelGroupCount
		if gc < 1 {
			gc = 1
		}
		if gc != 1 {
			return false
		}
		for _, s := range p.Strides {
			if s > 1 {
				return false
			}
		}
		for _, d := range p.KernelDilations {
			if d > 1 {
				return false
			}
		}
	}
	a := p.Axes
	isNCHW := a.InputBatch == 0 && a.InputChannels == 1 && len(a.InputSpatial) == 2 && a.InputSpatial[0] == 2 && a.InputSpatial[1] == 3 &&
		a.OutputBatch == 0 && a.OutputChannels == 1 && len(a.OutputSpatial) == 2 && a.OutputSpatial[0] == 2 && a.OutputSpatial[1] == 3
	isOIHW := a.KernelOutputChannels == 0 && a.KernelInputChannels == 1 && len(a.KernelSpatial) == 2 && a.KernelSpatial[0] == 2 && a.KernelSpatial[1] == 3
	return isNCHW && isOIHW
}

func isLayoutTransparentUnary(op compute.OpType) bool {
	switch op {
	case compute.OpTypeAbs, compute.OpTypeNeg, compute.OpTypeSign,
		compute.OpTypeExp, compute.OpTypeExpm1, compute.OpTypeLog, compute.OpTypeLog1p,
		compute.OpTypeSqrt, compute.OpTypeRsqrt,
		compute.OpTypeSin, compute.OpTypeCos, compute.OpTypeTanh,
		compute.OpTypeLogistic, compute.OpTypeErf,
		compute.OpTypeFloor, compute.OpTypeCeil, compute.OpTypeRound,
		compute.OpTypeIsFinite, compute.OpTypeIsNaN, compute.OpTypeLogicalNot,
		compute.OpTypeConvertDType, compute.OpTypeFusedActivation, compute.OpTypeIdentity:
		return true
	default:
		return false
	}
}

func isLayoutTransparentMultiary(op compute.OpType) bool {
	switch op {
	case compute.OpTypeAdd, compute.OpTypeSub, compute.OpTypeMul, compute.OpTypeDiv,
		compute.OpTypeRem, compute.OpTypePow, compute.OpTypeMax, compute.OpTypeMin,
		compute.OpTypeClamp, compute.OpTypeWhere,
		compute.OpTypeEqual, compute.OpTypeNotEqual,
		compute.OpTypeGreaterThan, compute.OpTypeGreaterOrEqual,
		compute.OpTypeLessThan, compute.OpTypeLessOrEqual,
		compute.OpTypeLogicalAnd, compute.OpTypeLogicalOr, compute.OpTypeLogicalXor:
		return true
	default:
		return false
	}
}

func isPerm4(perm []int, target [4]int) bool {
	return len(perm) == 4 && perm[0] == target[0] && perm[1] == target[1] && perm[2] == target[2] && perm[3] == target[3]
}

// isChannelOnlyShape3D reports whether s is a 3D [C, 1, 1] shape that right-aligns to
// NCHW axis 1 (channel) and is memory-identical to [1, 1, 1, C] in NHWC.
func isChannelOnlyShape3D(s shapes.Shape) bool {
	return s.Rank() == 3 && !s.IsDynamic() && s.Dimensions[1] == 1 && s.Dimensions[2] == 1
}

// isSingleAxisSpatialGather reports whether node is a 4D single-axis Gather preserving the
// other 3 axes in ascending order (e.g. nearest-neighbor spatial Resize along H or W).
func isSingleAxis4DGather(node *irNode) (axis int, ok bool) {
	if node.opType != compute.OpTypeGather || len(node.inputs) != 2 || node.shape.Rank() != 4 || node.inputs[0].shape.Rank() != 4 {
		return 0, false
	}
	p, okP := node.data.(gatherParams)
	if !okP || len(p.startIndexMap) != 1 || len(p.collapsedSliceAxes) != 1 || len(p.offsetOutputAxes) != 3 || len(p.sliceSizes) != 4 {
		return 0, false
	}
	axis = p.startIndexMap[0]
	if axis < 0 || axis >= 4 || p.collapsedSliceAxes[0] != axis || p.sliceSizes[axis] != 1 {
		return 0, false
	}
	expectedIdx := 0
	for a := range 4 {
		if a == axis {
			continue
		}
		if p.offsetOutputAxes[expectedIdx] != a {
			return 0, false
		}
		expectedIdx++
	}
	return axis, true
}

// canRemapReduceFromNHWC reports whether reducing axes on a 4D NHWC tensor produces
// the exact same output axis order as reducing them on NCHW (e.g., spatial [2,3] -> [B,C],
// channel [1] -> [B,H,W], batch+spatial [0,2,3] -> [C], or all axes [0,1,2,3] -> scalar).
func canRemapReduceFromNHWC(axes []int) bool {
	var reduced [4]bool
	for _, a := range axes {
		if a < 0 || a >= 4 {
			return false
		}
		reduced[a] = true
	}
	prev := -1
	for a := range 4 {
		if reduced[a] {
			continue
		}
		mapped := mapAxisNCHWToNHWC[a]
		if mapped < prev {
			return false
		}
		prev = mapped
	}
	return true
}

func isSpatialNCHWReduceWindow(node *irNode) bool {
	if node.opType != compute.OpTypeReduceWindow || len(node.inputs) != 1 || node.shape.Rank() != 4 || node.inputs[0].shape.Rank() != 4 {
		return false
	}
	if !isFloatConvDType(node.shape.DType) {
		return false
	}
	p, ok := node.data.(reduceWindowParams)
	if !ok {
		return false
	}
	w0, w1 := 1, 1
	if len(p.windowDimensions) == 4 {
		w0, w1 = p.windowDimensions[0], p.windowDimensions[1]
	}
	s0, s1 := w0, w1
	if len(p.strides) == 4 {
		s0, s1 = p.strides[0], p.strides[1]
	}
	if w0 != 1 || w1 != 1 || s0 != 1 || s1 != 1 {
		return false
	}
	for _, d := range p.inputDilations {
		if d > 1 {
			return false
		}
	}
	if len(p.paddings) == 4 {
		if p.paddings[0][0] != 0 || p.paddings[0][1] != 0 || p.paddings[1][0] != 0 || p.paddings[1][1] != 0 {
			return false
		}
	}
	return true
}

// convertNCHWToNHWCPass rewrites float 2D NCHW vision graphs into NHWC layout before
// downstream fusion passes run. This unlocks:
//   - Zero-copy single cuBLASLt GEMMs with fused Bias+ReLU/GELU for 1x1 pointwise convs (OHWI).
//   - Zero-filter-transpose cuDNN TensorNHWC implicit-GEMM for 3x3/5x5/grouped convs (OHWI).
//   - 128-bit coalesced sliding-window 2D NHWC depthwise convs with fused epilogue (HWIO).
//   - Cancellation of NCHW<->NHWC Transpose pairs (e.g., all 36 transposes in ConvNeXt-Tiny)
//     and conversion of middle-axis NCHW LayerNorm into trailing-axis NHWC LayerNorm.
//   - Runtime backend caching of transposed Parameter weights (zero steady-state transpose cost).
func convertNCHWToNHWCPass(fn *Function, livePtr *[]bool, isOutputPtr *[]bool, outputIDs []int) bool {
	live := *livePtr
	isOutput := *isOutputPtr
	n := len(fn.nodes)
	if n == 0 {
		return false
	}

	// Phase 1: Count eligible float 2D NCHW/OIHW ConvGeneral seeds and mark conv kernel nodes.
	seedCount := 0
	isSeed := make([]bool, n)
	isConvKernel := make([]bool, n)
	hasClosureCapture := make([]bool, n)
	for id, node := range fn.nodes {
		if !live[id] {
			continue
		}
		if node.isCaptured {
			hasClosureCapture[id] = true
		}
		for _, capList := range node.closureCaptures {
			for _, cn := range capList {
				hasClosureCapture[cn.id] = true
			}
		}
		if node.parentNode != nil || node.isMultiOutput {
			continue
		}
		if isNCHWConvSeed(node) {
			isSeed[id] = true
			isConvKernel[node.inputs[1].id] = true
			seedCount++
		}
	}
	if seedCount < minNCHWConvsForLayoutOpt {
		return false
	}

	// Phase 2: Forward propagation of isNHWC across 4D vision ops.
	isNHWC := make([]bool, n)
	for id, node := range fn.nodes {
		if !live[id] || node.parentNode != nil || node.isMultiOutput || node.isCaptured || hasClosureCapture[id] || isConvKernel[id] {
			continue
		}
		if node.shape.Rank() != 4 {
			continue
		}
		if isSeed[id] {
			isNHWC[id] = true
			continue
		}
		switch {
		case node.opType == compute.OpTypeTranspose && len(node.inputs) == 1:
			// Transpose(NHWC -> NCHW) whose output is non-escaping can be represented directly
			// as NHWC (= its input y with zero work!). If consumed by NHWC ops (e.g. ConvNeXt
			// residual Add), the transpose cancels out completely; if consumed by a non-NHWC op,
			// the boundary transpose emits the same single transpose as before.
			if tp, ok := node.data.(transposeParams); ok && isPerm4(tp.permutation, permNHWCToNCHW) &&
				!isOutput[id] && !isNHWC[node.inputs[0].id] && node.inputs[0].shape.Rank() == 4 {
				isNHWC[id] = true
			}

		case isLayoutTransparentUnary(node.opType) && len(node.inputs) == 1:
			if isNHWC[node.inputs[0].id] {
				isNHWC[id] = true
			}

		case isLayoutTransparentMultiary(node.opType) && len(node.inputs) >= 2:
			hasNHWCIn := false
			allOK := true
			for _, in := range node.inputs {
				if isNHWC[in.id] {
					hasNHWCIn = true
					continue
				}
				if in.shape.Rank() == 4 {
					continue
				}
				if in.shape.Rank() == 0 || (!in.shape.IsDynamic() && in.shape.Size() == 1) || isChannelOnlyShape3D(in.shape) {
					continue
				}
				allOK = false
				break
			}
			if hasNHWCIn && allOK {
				isNHWC[id] = true
			}

		case node.opType == compute.OpTypeConcatenate && len(node.inputs) >= 1:
			hasNHWCIn := false
			allRank4 := true
			for _, in := range node.inputs {
				if in.shape.Rank() != 4 {
					allRank4 = false
					break
				}
				if isNHWC[in.id] {
					hasNHWCIn = true
				}
			}
			if hasNHWCIn && allRank4 {
				isNHWC[id] = true
			}

		case (node.opType == compute.OpTypePad || node.opType == compute.OpTypeDynamicPad) && len(node.inputs) >= 2:
			if isNHWC[node.inputs[0].id] {
				isNHWC[id] = true
			}

		case node.opType == compute.OpTypeReduceWindow:
			if isNHWC[node.inputs[0].id] && isSpatialNCHWReduceWindow(node) {
				isNHWC[id] = true
			}

		case node.opType == compute.OpTypeFusedLayerNorm && len(node.inputs) >= 1:
			if isNHWC[node.inputs[0].id] && isFloatConvDType(node.shape.DType) {
				if p, ok := node.data.(fusedLayerNormParams); ok && len(p.Axes) == 1 && p.ResidualMode == layerNormResidualNone {
					isNHWC[id] = true
				}
			}

		case node.opType == compute.OpTypeBatchNormForInference && len(node.inputs) == 5:
			if isNHWC[node.inputs[0].id] && isFloatConvDType(node.shape.DType) {
				if p, ok := node.data.(batchNormParams); ok && p.featureAxis >= 0 && p.featureAxis < 4 {
					isNHWC[id] = true
				}
			}

		case node.opType == compute.OpTypeSlice && len(node.inputs) == 1:
			if isNHWC[node.inputs[0].id] {
				isNHWC[id] = true
			}

		case node.opType == compute.OpTypeGather && len(node.inputs) == 2:
			if isNHWC[node.inputs[0].id] {
				if _, ok := isSingleAxis4DGather(node); ok {
					isNHWC[id] = true
				}
			}

		case (node.opType == compute.OpTypeBroadcastInDim || node.opType == compute.OpTypeDynamicBroadcastInDim) && len(node.inputs) >= 1:
			if isNHWC[node.inputs[0].id] && node.inputs[0].shape.Rank() == 4 {
				isNHWC[id] = true
			}
		}
	}

	// Phase 3: Backward pull-in for 4D BroadcastInDim / DynamicBroadcastInDim and
	// spatial-1x1 Reshapes ([B,C]->[B,C,1,1]) whose consumers all live in NHWC.
	consumers := make([][]*irNode, n)
	for id, node := range fn.nodes {
		if !live[id] {
			continue
		}
		for _, in := range node.inputs {
			consumers[in.id] = append(consumers[in.id], node)
		}
	}
	for id := n - 1; id >= 0; id-- {
		node := fn.nodes[id]
		if !live[id] || isNHWC[id] || isOutput[id] || hasClosureCapture[id] || isConvKernel[id] || node.shape.Rank() != 4 {
			continue
		}
		if len(consumers[id]) == 0 {
			continue
		}
		allConsNHWC := true
		for _, c := range consumers[id] {
			if isNHWC[c.id] || c.opType == compute.OpTypeDynamicDimensionSize {
				continue
			}
			allConsNHWC = false
			break
		}
		if !allConsNHWC {
			continue
		}
		switch node.opType {
		case compute.OpTypeBroadcastInDim, compute.OpTypeDynamicBroadcastInDim:
			if len(node.inputs) >= 1 && (node.inputs[0].shape.Rank() < 4 || isNHWC[node.inputs[0].id]) {
				isNHWC[id] = true
			}
		case compute.OpTypeReshape, compute.OpTypeDynamicReshape:
			if len(node.inputs) >= 1 && !isNHWC[node.inputs[0].id] &&
				node.shape.Dimensions[2] == 1 && node.shape.Dimensions[3] == 1 {
				isNHWC[id] = true
			}
		}
	}

	// Phase 4: Emit the rewritten SSA graph in strict topological order.
	newNodes := make([]*irNode, 0, n+seedCount+16)
	emit := func(node *irNode) *irNode {
		node.id = len(newNodes)
		newNodes = append(newNodes, node)
		return node
	}

	mapped := make([]*irNode, n)      // origID -> emitted node (NHWC if isNHWC[origID], else original layout)
	nchwToNHWC := make([]*irNode, n)  // cached NCHW->NHWC conversion for origID (!isNHWC[origID])
	nhwcToNCHW := make([]*irNode, n)  // cached NHWC->NCHW conversion for origID (isNHWC[origID])
	type wtCacheKey struct {
		origID int
		perm   [4]int
	}
	weightTransCache := make(map[wtCacheKey]*irNode)

	getNHWC := func(orig *irNode) *irNode {
		if isNHWC[orig.id] {
			return mapped[orig.id]
		}
		if cached := nchwToNHWC[orig.id]; cached != nil {
			return cached
		}
		src := mapped[orig.id]
		outShape, ok := permuteShape4D(orig.shape, permNCHWToNHWC)
		if !ok {
			return src
		}
		var conv *irNode
		if !orig.shape.IsDynamic() && isIdentityPermIgnoringOnes(orig.shape.Dimensions, permNCHWToNHWC[:]) {
			conv = emit(&irNode{
				opType:      compute.OpTypeReshape,
				shape:       outShape,
				inputs:      []*irNode{src},
				annotations: orig.annotations,
			})
		} else {
			conv = emit(&irNode{
				opType:      compute.OpTypeTranspose,
				shape:       outShape,
				inputs:      []*irNode{src},
				data:        transposeParams{permutation: slices.Clone(permNCHWToNHWC[:])},
				annotations: orig.annotations,
			})
		}
		nchwToNHWC[orig.id] = conv
		return conv
	}

	getNCHW := func(orig *irNode) *irNode {
		if !isNHWC[orig.id] {
			return mapped[orig.id]
		}
		if cached := nhwcToNCHW[orig.id]; cached != nil {
			return cached
		}
		src := mapped[orig.id]
		var conv *irNode
		if !orig.shape.IsDynamic() && isIdentityPermIgnoringOnes(src.shape.Dimensions, permNHWCToNCHW[:]) {
			conv = emit(&irNode{
				opType:      compute.OpTypeReshape,
				shape:       orig.shape.Clone(),
				inputs:      []*irNode{src},
				annotations: orig.annotations,
			})
		} else {
			conv = emit(&irNode{
				opType:      compute.OpTypeTranspose,
				shape:       orig.shape.Clone(),
				inputs:      []*irNode{src},
				data:        transposeParams{permutation: slices.Clone(permNHWCToNCHW[:])},
				annotations: orig.annotations,
			})
		}
		nhwcToNCHW[orig.id] = conv
		return conv
	}

	getWeightTransposed := func(origKernel *irNode, perm [4]int) *irNode {
		key := wtCacheKey{origID: origKernel.id, perm: perm}
		if cached, ok := weightTransCache[key]; ok {
			return cached
		}
		src := mapped[origKernel.id]
		outShape, _ := permuteShape4D(origKernel.shape, perm)
		var wt *irNode
		if !origKernel.shape.IsDynamic() && isIdentityPermIgnoringOnes(origKernel.shape.Dimensions, perm[:]) {
			wt = emit(&irNode{
				opType:      compute.OpTypeReshape,
				shape:       outShape,
				inputs:      []*irNode{src},
				annotations: origKernel.annotations,
			})
		} else {
			wt = emit(&irNode{
				opType: compute.OpTypeTranspose,
				shape:  outShape,
				inputs: []*irNode{src},
				data: transposeParams{
					permutation: slices.Clone(perm[:]),
					cacheWeight: origKernel.opType == compute.OpTypeParameter || origKernel.opType == compute.OpTypeConstant,
				},
				annotations: origKernel.annotations,
			})
		}
		weightTransCache[key] = wt
		return wt
	}

	cloneNode := func(orig *irNode) *irNode {
		cp := *orig
		cp.inputs = nil
		cp.multiOutputs = nil
		cp.closureCaptures = nil
		return &cp
	}

	deadProj := make(map[int]bool)
	for id, orig := range fn.nodes {
		keepDeadProj := !live[id] && orig.parentNode != nil && live[orig.parentNode.id]
		if !live[id] && !keepDeadProj {
			continue
		}

		// Case A: Node stays in original layout (!isNHWC[id]).
		if !isNHWC[id] {
			// Cancel Transpose(NCHW -> NHWC) when its input is already physically NHWC!
			if orig.opType == compute.OpTypeTranspose && len(orig.inputs) == 1 && isNHWC[orig.inputs[0].id] {
				if tp, ok := orig.data.(transposeParams); ok && isPerm4(tp.permutation, permNCHWToNHWC) {
					mapped[id] = mapped[orig.inputs[0].id]
					continue
				}
			}

			cp := cloneNode(orig)
			if orig.parentNode != nil {
				cp.parentNode = mapped[orig.parentNode.id]
			}

			switch {
			case orig.opType == compute.OpTypeDynamicDimensionSize && len(orig.inputs) == 1 && isNHWC[orig.inputs[0].id]:
				dp := orig.data.(dynamicDimSizeParams)
				dp.axis = mapAxisNCHWToNHWC[dp.axis]
				cp.data = dp
				cp.inputs = []*irNode{mapped[orig.inputs[0].id]}

			case (orig.opType == compute.OpTypeReshape || orig.opType == compute.OpTypeDynamicReshape) &&
				len(orig.inputs) >= 1 && isNHWC[orig.inputs[0].id] &&
				orig.inputs[0].shape.Dimensions[2] == 1 && orig.inputs[0].shape.Dimensions[3] == 1:
				// [B, 1, 1, C] has identical element order to [B, C, 1, 1]: zero-copy reshape directly.
				cp.inputs = make([]*irNode, len(orig.inputs))
				cp.inputs[0] = mapped[orig.inputs[0].id]
				for j := 1; j < len(orig.inputs); j++ {
					cp.inputs[j] = getNCHW(orig.inputs[j])
				}

			case (orig.opType == compute.OpTypeReduceSum || orig.opType == compute.OpTypeReduceMax ||
				orig.opType == compute.OpTypeReduceMin || orig.opType == compute.OpTypeReduceProduct) &&
				len(orig.inputs) == 1 && isNHWC[orig.inputs[0].id] &&
				canRemapReduceFromNHWC(orig.data.(reduceParams).Axes):
				rp := orig.data.(reduceParams)
				newAxes := make([]int, len(rp.Axes))
				for j, a := range rp.Axes {
					newAxes[j] = mapAxisNCHWToNHWC[a]
				}
				rp.Axes = newAxes
				cp.data = rp
				cp.inputs = []*irNode{mapped[orig.inputs[0].id]}

			default:
				if len(orig.inputs) > 0 {
					cp.inputs = make([]*irNode, len(orig.inputs))
					for j, in := range orig.inputs {
						cp.inputs[j] = getNCHW(in)
					}
				}
			}

			if len(orig.closureCaptures) > 0 {
				cp.closureCaptures = make([][]*irNode, len(orig.closureCaptures))
				for j, capList := range orig.closureCaptures {
					if len(capList) == 0 {
						continue
					}
					dst := make([]*irNode, len(capList))
					for k, cn := range capList {
						dst[k] = getNCHW(cn)
					}
					cp.closureCaptures[j] = dst
				}
			}
			emitted := emit(cp)
			mapped[id] = emitted
			if keepDeadProj {
				deadProj[emitted.id] = true
			}
			continue
		}

		// Case B: Node is rewritten to physical NHWC layout (isNHWC[id] == true).

		// Cancel Transpose(NHWC -> NCHW) directly to its already-NHWC input!
		if orig.opType == compute.OpTypeTranspose && len(orig.inputs) == 1 {
			if tp, ok := orig.data.(transposeParams); ok && isPerm4(tp.permutation, permNHWCToNCHW) {
				mapped[id] = mapped[orig.inputs[0].id]
				continue
			}
		}

		nhwcShape, _ := permuteShape4D(orig.shape, permNCHWToNHWC)
		cp := cloneNode(orig)
		cp.shape = nhwcShape

		switch {
		case isSeed[id]:
			p := orig.data.(convGeneralParams)
			inNode := getNHWC(orig.inputs[0])
			kOrig := orig.inputs[1]
			cIn := orig.inputs[0].shape.Dimensions[1]
			kIn := kOrig.shape.Dimensions[1]
			gc := p.ChannelGroupCount
			if gc < 1 {
				gc = 1
			}
			isDW := gc == cIn && kIn == 1 && cIn > 0
			isTransposed := false
			for _, d := range p.InputDilations {
				if d > 1 {
					isTransposed = true
					break
				}
			}
			var kNode *irNode
			if isTransposed {
				// Transposed 2D NHWC conv: HWOI ([kH, kW, C_out, C_in]) — zero runtime kernel
				// transpose for single-GEMM input[B*iH*iW, C_in] @ W[kH*kW*C_out, C_in]^T + col2im_2d_nhwc.
				kNode = getWeightTransposed(kOrig, [4]int{2, 3, 0, 1})
				p.Axes = compute.ConvolveAxesConfig{
					InputBatch:           0,
					InputSpatial:         []int{1, 2},
					InputChannels:        3,
					KernelSpatial:        []int{0, 1},
					KernelOutputChannels: 2,
					KernelInputChannels:  3,
					OutputBatch:          0,
					OutputSpatial:        []int{1, 2},
					OutputChannels:       3,
				}
			} else if isDW {
				// Depthwise: HWIO ([kH, kW, 1, C_out]) so KChanStride == 1 for 128-bit coalesced loads.
				kNode = getWeightTransposed(kOrig, [4]int{2, 3, 1, 0})
				p.Axes = compute.ConvolveAxesConfig{
					InputBatch:           0,
					InputSpatial:         []int{1, 2},
					InputChannels:        3,
					KernelSpatial:        []int{0, 1},
					KernelInputChannels:  2,
					KernelOutputChannels: 3,
					OutputBatch:          0,
					OutputSpatial:        []int{1, 2},
					OutputChannels:       3,
				}
			} else {
				// Standard / grouped: OHWI ([C_out, kH, kW, C_in/g]) — native to cuDNN TensorNHWC,
				// zero-copy 1x1 cuBLASLt TN GEMM, and zero-transpose im2col_2d_nhwc TN GEMM.
				kNode = getWeightTransposed(kOrig, [4]int{0, 2, 3, 1})
				p.Axes = compute.ConvolveAxesConfig{
					InputBatch:           0,
					InputSpatial:         []int{1, 2},
					InputChannels:        3,
					KernelOutputChannels: 0,
					KernelSpatial:        []int{1, 2},
					KernelInputChannels:  3,
					OutputBatch:          0,
					OutputSpatial:        []int{1, 2},
					OutputChannels:       3,
				}
			}
			cp.data = p
			cp.inputs = []*irNode{inNode, kNode}

		case isLayoutTransparentUnary(orig.opType):
			cp.inputs = []*irNode{getNHWC(orig.inputs[0])}

		case isLayoutTransparentMultiary(orig.opType):
			cp.inputs = make([]*irNode, len(orig.inputs))
			for j, in := range orig.inputs {
				switch {
				case isNHWC[in.id]:
					cp.inputs[j] = mapped[in.id]
				case in.shape.Rank() == 4:
					cp.inputs[j] = getNHWC(in)
				case in.shape.Rank() == 0 || (!in.shape.IsDynamic() && in.shape.Size() == 1):
					cp.inputs[j] = mapped[in.id]
				case isChannelOnlyShape3D(in.shape):
					// [C, 1, 1] -> zero-copy reshape to [1, 1, 1, C] for NHWC channel broadcast.
					c := in.shape.Dimensions[0]
					cp.inputs[j] = emit(&irNode{
						opType:      compute.OpTypeReshape,
						shape:       shapes.Make(in.shape.DType, 1, 1, 1, c),
						inputs:      []*irNode{mapped[in.id]},
						annotations: in.annotations,
					})
				default:
					cp.inputs[j] = mapped[in.id]
				}
			}

		case orig.opType == compute.OpTypeConcatenate:
			p := orig.data.(concatParams)
			p.axis = mapAxisNCHWToNHWC[p.axis]
			cp.data = p
			cp.inputs = make([]*irNode, len(orig.inputs))
			for j, in := range orig.inputs {
				cp.inputs[j] = getNHWC(in)
			}

		case orig.opType == compute.OpTypePad:
			p := orig.data.(padParams)
			newCfg := make([]compute.PadAxis, 4)
			for i := range 4 {
				if permNCHWToNHWC[i] < len(p.axesConfig) {
					newCfg[i] = p.axesConfig[permNCHWToNHWC[i]]
				}
			}
			p.axesConfig = newCfg
			cp.data = p
			cp.inputs = []*irNode{getNHWC(orig.inputs[0]), mapped[orig.inputs[1].id]}

		case orig.opType == compute.OpTypeDynamicPad:
			p := orig.data.(dynamicPadParams)
			// Map each axis's dynamic scalar inputs before permuting axesConfig.
			type dynPadAxisNodes struct {
				start, end, interior *irNode
			}
			axisNodes := make([]dynPadAxisNodes, len(p.axesConfig))
			inIdx := 2
			for i, cfg := range p.axesConfig {
				if cfg.StartValue != nil {
					axisNodes[i].start = mapped[orig.inputs[inIdx].id]
					inIdx++
				}
				if cfg.EndValue != nil {
					axisNodes[i].end = mapped[orig.inputs[inIdx].id]
					inIdx++
				}
				if cfg.InteriorValue != nil {
					axisNodes[i].interior = mapped[orig.inputs[inIdx].id]
					inIdx++
				}
			}
			newCfg := make([]compute.DynamicPadAxis, 4)
			newInputs := []*irNode{getNHWC(orig.inputs[0]), mapped[orig.inputs[1].id]}
			for i := range 4 {
				srcAxis := permNCHWToNHWC[i]
				if srcAxis < len(p.axesConfig) {
					cfg := p.axesConfig[srcAxis]
					an := axisNodes[srcAxis]
					if an.start != nil {
						cfg.StartValue = an.start
						newInputs = append(newInputs, an.start)
					}
					if an.end != nil {
						cfg.EndValue = an.end
						newInputs = append(newInputs, an.end)
					}
					if an.interior != nil {
						cfg.InteriorValue = an.interior
						newInputs = append(newInputs, an.interior)
					}
					newCfg[i] = cfg
				}
			}
			p.axesConfig = newCfg
			cp.data = p
			cp.inputs = newInputs

		case orig.opType == compute.OpTypeReduceWindow:
			p := orig.data.(reduceWindowParams)
			permInts := func(s []int) []int {
				if len(s) != 4 {
					return slices.Clone(s)
				}
				return []int{s[0], s[2], s[3], s[1]}
			}
			p.windowDimensions = permInts(p.windowDimensions)
			p.strides = permInts(p.strides)
			p.inputDilations = permInts(p.inputDilations)
			p.windowDilations = permInts(p.windowDilations)
			if len(p.paddings) == 4 {
				p.paddings = [][2]int{p.paddings[0], p.paddings[2], p.paddings[3], p.paddings[1]}
			}
			cp.data = p
			cp.inputs = []*irNode{getNHWC(orig.inputs[0])}

		case orig.opType == compute.OpTypeFusedLayerNorm:
			p := orig.data.(fusedLayerNormParams)
			newAxes := make([]int, len(p.Axes))
			for j, a := range p.Axes {
				newAxes[j] = mapAxisNCHWToNHWC[a]
			}
			p.Axes = newAxes
			cp.data = p
			cp.inputs = make([]*irNode, len(orig.inputs))
			cp.inputs[0] = getNHWC(orig.inputs[0])
			for j := 1; j < len(orig.inputs); j++ {
				cp.inputs[j] = mapped[orig.inputs[j].id]
			}

		case orig.opType == compute.OpTypeBatchNormForInference:
			p := orig.data.(batchNormParams)
			p.featureAxis = mapAxisNCHWToNHWC[p.featureAxis]
			cp.data = p
			cp.inputs = make([]*irNode, len(orig.inputs))
			cp.inputs[0] = getNHWC(orig.inputs[0])
			for j := 1; j < len(orig.inputs); j++ {
				cp.inputs[j] = mapped[orig.inputs[j].id]
			}

		case orig.opType == compute.OpTypeSlice:
			p := orig.data.(sliceParams)
			p.Starts = []int{p.Starts[0], p.Starts[2], p.Starts[3], p.Starts[1]}
			p.Limits = []int{p.Limits[0], p.Limits[2], p.Limits[3], p.Limits[1]}
			if len(p.Strides) == 4 {
				p.Strides = []int{p.Strides[0], p.Strides[2], p.Strides[3], p.Strides[1]}
			}
			cp.data = p
			cp.inputs = []*irNode{getNHWC(orig.inputs[0])}

		case orig.opType == compute.OpTypeGather:
			p := orig.data.(gatherParams)
			oldAxis := p.startIndexMap[0]
			newAxis := mapAxisNCHWToNHWC[oldAxis]
			newOffset := make([]int, 0, 3)
			for a := range 4 {
				if a != newAxis {
					newOffset = append(newOffset, a)
				}
			}
			p.startIndexMap = []int{newAxis}
			p.collapsedSliceAxes = []int{newAxis}
			p.offsetOutputAxes = newOffset
			p.sliceSizes = []int{p.sliceSizes[0], p.sliceSizes[2], p.sliceSizes[3], p.sliceSizes[1]}
			cp.data = p
			cp.inputs = []*irNode{getNHWC(orig.inputs[0]), mapped[orig.inputs[1].id]}

		case orig.opType == compute.OpTypeBroadcastInDim:
			p := orig.data.(broadcastInDimParams)
			newAxes := make([]int, len(p.BroadcastAxes))
			if isNHWC[orig.inputs[0].id] && len(p.BroadcastAxes) == 4 {
				for sa, dstA := range p.BroadcastAxes {
					newAxes[mapAxisNCHWToNHWC[sa]] = mapAxisNCHWToNHWC[dstA]
				}
			} else {
				for sa, dstA := range p.BroadcastAxes {
					newAxes[sa] = mapAxisNCHWToNHWC[dstA]
				}
			}
			p.BroadcastAxes = newAxes
			cp.data = p
			cp.inputs = []*irNode{mapped[orig.inputs[0].id]}

		case orig.opType == compute.OpTypeDynamicBroadcastInDim:
			p := orig.data.(dynamicBroadcastInDimParams)
			newAxes := make([]int, len(p.broadcastAxes))
			if isNHWC[orig.inputs[0].id] && len(p.broadcastAxes) == 4 {
				for sa, dstA := range p.broadcastAxes {
					newAxes[mapAxisNCHWToNHWC[sa]] = mapAxisNCHWToNHWC[dstA]
				}
			} else {
				for sa, dstA := range p.broadcastAxes {
					newAxes[sa] = mapAxisNCHWToNHWC[dstA]
				}
			}
			specNodes := make([]*irNode, len(p.specs))
			inIdx := 1
			for i, sp := range p.specs {
				if sp.Value != nil {
					specNodes[i] = mapped[orig.inputs[inIdx].id]
					inIdx++
				}
			}
			newSpecs := make([]compute.DynamicDimensionSpec, 4)
			newInputs := []*irNode{mapped[orig.inputs[0].id]}
			for i := range 4 {
				srcAxis := permNCHWToNHWC[i]
				sp := p.specs[srcAxis]
				if specNodes[srcAxis] != nil {
					sp.Value = specNodes[srcAxis]
					newInputs = append(newInputs, specNodes[srcAxis])
				}
				newSpecs[i] = sp
			}
			p.broadcastAxes = newAxes
			p.specs = newSpecs
			cp.data = p
			cp.inputs = newInputs

		case orig.opType == compute.OpTypeReshape:
			// [B, C] -> [B, C, 1, 1] becomes [B, 1, 1, C] (zero-copy identical layout).
			cp.inputs = []*irNode{mapped[orig.inputs[0].id]}

		case orig.opType == compute.OpTypeDynamicReshape:
			// [B, C] -> [B, C, 1, 1] becomes [B, 1, 1, C].
			p := orig.data.(dynamicReshapeParams)
			specNodes := make([]*irNode, len(p.specs))
			inIdx := 1
			for i, sp := range p.specs {
				if sp.Value != nil {
					specNodes[i] = mapped[orig.inputs[inIdx].id]
					inIdx++
				}
			}
			newSpecs := make([]compute.DynamicDimensionSpec, 4)
			newInputs := []*irNode{mapped[orig.inputs[0].id]}
			for i := range 4 {
				srcAxis := permNCHWToNHWC[i]
				sp := p.specs[srcAxis]
				if specNodes[srcAxis] != nil {
					sp.Value = specNodes[srcAxis]
					newInputs = append(newInputs, specNodes[srcAxis])
				}
				newSpecs[i] = sp
			}
			p.specs = newSpecs
			cp.data = p
			cp.inputs = newInputs
		}

		mapped[id] = emit(cp)
	}

	// Repair multiOutputs pointers for any copied multi-output nodes, preserving exact slot order.
	for id, orig := range fn.nodes {
		if orig.isMultiOutput && mapped[id] != nil && len(orig.multiOutputs) > 0 {
			outs := make([]*irNode, len(orig.multiOutputs))
			for j, mo := range orig.multiOutputs {
				outs[j] = mapped[mo.id]
			}
			mapped[id].multiOutputs = outs
		}
	}

	// Ensure every function output is in its original logical (NCHW) layout.
	newOutputs := make([]*irNode, len(fn.outputs))
	for i, origOut := range fn.outputs {
		outNode := getNCHW(origOut)
		newOutputs[i] = outNode
		outputIDs[i] = outNode.id
	}
	newParams := make([]*irNode, len(fn.params))
	for i, origParam := range fn.params {
		newParams[i] = mapped[origParam.id]
	}

	newLive := make([]bool, len(newNodes))
	for i := range newLive {
		newLive[i] = !deadProj[i]
	}
	newIsOutput := make([]bool, len(newNodes))
	for _, outID := range outputIDs {
		newIsOutput[outID] = true
	}

	fn.nodes = newNodes
	fn.params = newParams
	fn.outputs = newOutputs
	*livePtr = newLive
	*isOutputPtr = newIsOutput
	return true
}
