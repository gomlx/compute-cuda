// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"encoding/binary"
	"math"
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/passes"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/shapes"
)

type convAffineStepKind uint8

const (
	convAffineAdd convAffineStepKind = iota
	convAffineSub
	convAffineMul
	convAffineDiv
	convAffineBN
)

type convAffineStep struct {
	kind     convAffineStepKind
	node     *irNode
	vec      *irNode // 1D or scalar const-expr operand for Add/Sub/Mul/Div
	bnScale  *irNode // for convAffineBN
	bnOffset *irNode
	bnMean   *irNode
	bnVar    *irNode
	bnEps    float32
}

type convAffineChain struct {
	conv     *irNode
	tail     *irNode
	chanAxis int
	kOutAxis int
	cOut     int
	steps    []convAffineStep
	hasScale bool
}

func isFoldableConvAffineDType(dt dtypes.DType) bool {
	// Restrict to 8+ exponent-bit float types (Float32, Float64, BFloat16) so folding
	// high-gain BatchNorm scales (gamma / sqrt(var + eps)) into conv weights cannot
	// overflow or underflow Float16's narrow exponent range.
	return dt == dtypes.Float32 || dt == dtypes.Float64 || dt == dtypes.BFloat16
}

func encodeHostFloatScalar(dt dtypes.DType, v float64) []byte {
	switch dt {
	case dtypes.Float32:
		b := make([]byte, 4)
		binary.LittleEndian.PutUint32(b, math.Float32bits(float32(v)))
		return b
	case dtypes.Float64:
		b := make([]byte, 8)
		binary.LittleEndian.PutUint64(b, math.Float64bits(v))
		return b
	case dtypes.BFloat16:
		b := make([]byte, 2)
		binary.LittleEndian.PutUint16(b, uint16(bfloat16.FromFloat32(float32(v))))
		return b
	default:
		return nil
	}
}

// extractConstChannelOperand checks whether cand is a pure constant expression whose
// shape broadcasts as either a scalar (size 1) or a channel vector (size cOut along
// chanAxis) against convShape, returning the underlying const-expr operand node
// (unwrapping explicit BroadcastInDim / DynamicBroadcastInDim).
func extractConstChannelOperand(cand *irNode, convShape shapes.Shape, chanAxis int, isConstExpr []bool) (*irNode, bool) {
	if cand == nil || cand.shape.DType != convShape.DType {
		return nil, false
	}
	rank := convShape.Rank()
	cOut := convShape.Dimensions[chanAxis]
	if cOut <= 0 {
		return nil, false
	}

	var src *irNode
	if (cand.opType == compute.OpTypeBroadcastInDim || cand.opType == compute.OpTypeDynamicBroadcastInDim) && len(cand.inputs) >= 1 {
		if cand.shape.Rank() != rank || cand.shape.Dimensions[chanAxis] != cOut {
			return nil, false
		}
		bp, okBP := cand.data.(passes.BroadcastAxesProvider)
		if !okBP {
			return nil, false
		}
		bAxes := bp.GetBroadcastAxes()
		bSrc := cand.inputs[0]
		if bSrc.shape.DType != convShape.DType || bSrc.shape.IsDynamic() || !isConstExpr[bSrc.id] {
			return nil, false
		}
		sz := bSrc.shape.Size()
		if sz == 1 {
			src = bSrc
		} else if sz == cOut {
			mappedToChan := false
			for srcAxis, dim := range bSrc.shape.Dimensions {
				if dim == 1 {
					continue
				}
				if dim != cOut || srcAxis >= len(bAxes) || bAxes[srcAxis] != chanAxis {
					return nil, false
				}
				mappedToChan = true
			}
			if !mappedToChan {
				return nil, false
			}
			src = bSrc
		} else {
			return nil, false
		}
	} else {
		if cand.shape.IsDynamic() || !isConstExpr[cand.id] {
			return nil, false
		}
		sz := cand.shape.Size()
		if sz == 1 {
			src = cand
		} else if sz == cOut {
			candRank := cand.shape.Rank()
			if candRank < 1 || candRank > rank {
				return nil, false
			}
			candChanAxis := chanAxis - (rank - candRank)
			if candChanAxis < 0 || cand.shape.Dimensions[candChanAxis] != cOut {
				return nil, false
			}
			src = cand
		} else {
			return nil, false
		}
	}

	// Unwrap zero-copy Reshapes over static const-exprs.
	for src.opType == compute.OpTypeReshape && len(src.inputs) == 1 {
		prev := src.inputs[0]
		if prev.shape.DType != convShape.DType || prev.shape.IsDynamic() ||
			prev.shape.Size() != src.shape.Size() || !isConstExpr[prev.id] {
			break
		}
		src = prev
	}
	return src, true
}

func isFoldableConvAffineSeed(node *irNode) (chanAxis, kOutAxis, cOut int, ok bool) {
	if node.opType != compute.OpTypeConvGeneral || len(node.inputs) != 2 {
		return 0, 0, 0, false
	}
	rank := node.shape.Rank()
	if rank != 3 && rank != 4 {
		return 0, 0, 0, false
	}
	dt := node.shape.DType
	if !isFoldableConvAffineDType(dt) || node.inputs[0].shape.DType != dt || node.inputs[1].shape.DType != dt {
		return 0, 0, 0, false
	}
	p, okP := node.data.(convGeneralParams)
	if !okP || p.BatchGroupCount != 1 {
		return 0, 0, 0, false
	}
	if p.HasBias || p.HasResidual || p.Activation != compute.ActivationNone || p.HasClamp {
		return 0, 0, 0, false
	}
	chanAxis = p.Axes.OutputChannels
	kOutAxis = p.Axes.KernelOutputChannels
	if chanAxis < 0 || chanAxis >= rank || kOutAxis < 0 || kOutAxis >= node.inputs[1].shape.Rank() {
		return 0, 0, 0, false
	}
	cOut = node.shape.Dimensions[chanAxis]
	if cOut <= 0 || node.inputs[1].shape.IsDynamic() || node.inputs[1].shape.Dimensions[kOutAxis] != cOut {
		return 0, 0, 0, false
	}
	return chanAxis, kOutAxis, cOut, true
}

// foldConvAffinePass folds constant-parameter channel-affine chains (such as decomposed
// ONNX BatchNormalization Sub->Div->Mul->Add, BatchNormForInference, or Mul(scale)+Add(bias))
// following a ConvGeneral into the ConvGeneral's constant kernel W' = W * scale and
// trailing channel bias Add(Conv(x, W'), bias').
//
// Because it runs right before runGraphPasses and hoistConstExprsLocked:
//   - FuseConvBiasAct immediately fuses the resulting Conv + Bias [+ Residual] + Activation
//     (e.g. HardSwish, ReLU, HardSigmoid) into a single ConvGeneral op.
//   - hoistConstExprsLocked evaluates scale, bias', and W' = W * scale once at Compile() time
//     on GPU and frees the original un-folded weights and BN constants.
func foldConvAffinePass(fn *Function, livePtr *[]bool, isOutputPtr *[]bool, outputIDs []int) bool {
	live := *livePtr
	isOutput := *isOutputPtr
	n := len(fn.nodes)
	if n == 0 {
		return false
	}

	// Phase 1: Identify pure constant-expression nodes (including cached weight transposes)
	// and count live consumers / closure captures.
	isConstExpr := make([]bool, n)
	captured := make([]bool, n)
	useCount := make([]int, n)
	singleConsumer := make([]*irNode, n)

	for id, node := range fn.nodes {
		if !live[id] {
			continue
		}
		if node.isCaptured {
			captured[id] = true
		}
		for _, capList := range node.closureCaptures {
			for _, cn := range capList {
				captured[cn.id] = true
				useCount[cn.id]++
			}
		}
		for _, in := range node.inputs {
			useCount[in.id]++
			if useCount[in.id] == 1 {
				singleConsumer[in.id] = node
			} else {
				singleConsumer[in.id] = nil
			}
		}
		if isOutput[id] {
			useCount[id]++
			singleConsumer[id] = nil
		}

		if node.parentNode != nil || node.isCaptured || node.isMultiOutput {
			continue
		}
		if node.opType == compute.OpTypeConstant {
			isConstExpr[id] = true
			continue
		}
		if node.shape.IsDynamic() || !passes.IsPureConstExprOp(node.opType) {
			continue
		}
		maxSingle := int64(passes.MaxHoistSingleTensorBytes)
		if node.hoistAsWeight {
			maxSingle = passes.MaxHoistWeightSingleTensorBytes
		} else if node.opType == compute.OpTypeTranspose {
			if tp, ok := node.data.(transposeParams); ok && tp.cacheWeight {
				maxSingle = passes.MaxHoistWeightSingleTensorBytes
			}
		} else if passes.IsCompactWeightPreprocOp(node.opType, node.shape.DType) {
			maxSingle = passes.MaxHoistWeightSingleTensorBytes
		}
		if node.shape.ByteSize() > maxSingle {
			continue
		}
		allConst := true
		for _, in := range node.inputs {
			if !isConstExpr[in.id] {
				allConst = false
				break
			}
		}
		if allConst {
			isConstExpr[id] = true
		}
	}

	// Phase 2: Find single-consumer channel-affine chains rooted at eligible ConvGeneral ops.
	const maxFoldWeightTotalBytes int64 = 96 << 20
	var foldWeightBytes int64
	tailChains := make(map[int]*convAffineChain)
	absorbed := make([]bool, n)

	for id, node := range fn.nodes {
		if !live[id] || captured[id] || node.parentNode != nil || node.isMultiOutput {
			continue
		}
		chanAxis, kOutAxis, cOut, ok := isFoldableConvAffineSeed(node)
		if !ok {
			continue
		}
		kernel := node.inputs[1]
		if !isConstExpr[kernel.id] || kernel.shape.ByteSize() > passes.MaxHoistWeightSingleTensorBytes {
			continue
		}

		var steps []convAffineStep
		hasScale := false
		cur := node
		for useCount[cur.id] == 1 && !isOutput[cur.id] && !captured[cur.id] {
			next := singleConsumer[cur.id]
			if next == nil || captured[next.id] || next.parentNode != nil || next.isMultiOutput {
				break
			}
			if !passes.ShapesMatchForBinaryFusion(cur.shape, next.shape) {
				break
			}
			var step convAffineStep
			matched := false
			switch next.opType {
			case compute.OpTypeAdd:
				if len(next.inputs) == 2 {
					var other *irNode
					if next.inputs[0] == cur && next.inputs[1] != cur {
						other = next.inputs[1]
					} else if next.inputs[1] == cur && next.inputs[0] != cur {
						other = next.inputs[0]
					}
					if vec, okV := extractConstChannelOperand(other, node.shape, chanAxis, isConstExpr); okV {
						step = convAffineStep{kind: convAffineAdd, node: next, vec: vec}
						matched = true
					}
				}
			case compute.OpTypeSub:
				if len(next.inputs) == 2 && next.inputs[0] == cur && next.inputs[1] != cur {
					if vec, okV := extractConstChannelOperand(next.inputs[1], node.shape, chanAxis, isConstExpr); okV {
						step = convAffineStep{kind: convAffineSub, node: next, vec: vec}
						matched = true
					}
				}
			case compute.OpTypeMul:
				if len(next.inputs) == 2 {
					var other *irNode
					if next.inputs[0] == cur && next.inputs[1] != cur {
						other = next.inputs[1]
					} else if next.inputs[1] == cur && next.inputs[0] != cur {
						other = next.inputs[0]
					}
					if vec, okV := extractConstChannelOperand(other, node.shape, chanAxis, isConstExpr); okV {
						step = convAffineStep{kind: convAffineMul, node: next, vec: vec}
						hasScale = true
						matched = true
					}
				}
			case compute.OpTypeDiv:
				if len(next.inputs) == 2 && next.inputs[0] == cur && next.inputs[1] != cur {
					if vec, okV := extractConstChannelOperand(next.inputs[1], node.shape, chanAxis, isConstExpr); okV {
						step = convAffineStep{kind: convAffineDiv, node: next, vec: vec}
						hasScale = true
						matched = true
					}
				}
			case compute.OpTypeBatchNormForInference:
				if len(next.inputs) == 5 && next.inputs[0] == cur {
					bp, okBP := next.data.(batchNormParams)
					if okBP && bp.featureAxis == chanAxis &&
						isConstExpr[next.inputs[1].id] && isConstExpr[next.inputs[2].id] &&
						isConstExpr[next.inputs[3].id] && isConstExpr[next.inputs[4].id] {
						step = convAffineStep{
							kind:     convAffineBN,
							node:     next,
							bnScale:  next.inputs[1],
							bnOffset: next.inputs[2],
							bnMean:   next.inputs[3],
							bnVar:    next.inputs[4],
							bnEps:    bp.epsilon,
						}
						hasScale = true
						matched = true
					}
				}
			}
			if !matched {
				break
			}
			steps = append(steps, step)
			cur = next
		}

		// Skip plain Conv + single Add(bias): FuseConvBiasAct already fuses it with zero extra work.
		if len(steps) == 0 || (!hasScale && len(steps) == 1 && steps[0].kind == convAffineAdd) {
			continue
		}
		if hasScale {
			kBytes := kernel.shape.ByteSize()
			if foldWeightBytes+kBytes > maxFoldWeightTotalBytes {
				continue
			}
			foldWeightBytes += kBytes
		}

		ch := &convAffineChain{
			conv:     node,
			tail:     cur,
			chanAxis: chanAxis,
			kOutAxis: kOutAxis,
			cOut:     cOut,
			steps:    steps,
			hasScale: hasScale,
		}
		tailChains[cur.id] = ch
		absorbed[node.id] = true
		for _, st := range steps {
			absorbed[st.node.id] = true
		}
	}

	if len(tailChains) == 0 {
		return false
	}

	// Phase 3: Rebuild fn.nodes in topological order, replacing each folded chain's tail with
	// constant-hoisted W' = W * scale, ConvGeneral(x, W'), and optional Add(..., bias').
	newNodes := make([]*irNode, 0, n+len(tailChains)*8)
	mapped := make([]*irNode, n)
	appendNode := func(nd *irNode) *irNode {
		nd.id = len(newNodes)
		nd.fn = fn
		newNodes = append(newNodes, nd)
		return nd
	}

	ensureVec1D := func(src *irNode) *irNode {
		sz := src.shape.Size()
		if src.shape.Rank() == 1 && src.shape.Dimensions[0] == sz {
			return src
		}
		return appendNode(&irNode{
			opType: compute.OpTypeReshape,
			shape:  shapes.Make(src.shape.DType, sz),
			inputs: []*irNode{src},
		})
	}
	emitConstScalar := func(dt dtypes.DType, v float64) *irNode {
		return appendNode(&irNode{
			opType:     compute.OpTypeConstant,
			shape:      shapes.Make(dt),
			constBytes: encodeHostFloatScalar(dt, v),
		})
	}
	emitBinary1D := func(op compute.OpType, a, b *irNode) *irNode {
		outSz := max(a.shape.Size(), b.shape.Size())
		return appendNode(&irNode{
			opType: op,
			shape:  shapes.Make(a.shape.DType, outSz),
			inputs: []*irNode{a, b},
		})
	}
	emitUnary1D := func(op compute.OpType, a *irNode) *irNode {
		return appendNode(&irNode{
			opType: op,
			shape:  a.shape.Clone(),
			inputs: []*irNode{a},
		})
	}

	for id, orig := range fn.nodes {
		keepDeadProj := !live[id] && orig.parentNode != nil && live[orig.parentNode.id]
		if !live[id] && !keepDeadProj {
			if orig.constBuf != nil {
				_ = orig.constBuf.finalizeLocked()
				orig.constBuf = nil
			}
			continue
		}
		if ch, isTail := tailChains[id]; isTail {
			dt := ch.conv.shape.DType
			var scale, bias *irNode
			for i := 0; i < len(ch.steps); i++ {
				st := ch.steps[i]
				switch st.kind {
				case convAffineAdd:
					v := ensureVec1D(mapped[st.vec.id])
					if bias == nil {
						bias = v
					} else {
						bias = emitBinary1D(compute.OpTypeAdd, bias, v)
					}
				case convAffineSub:
					v := ensureVec1D(mapped[st.vec.id])
					if bias == nil {
						bias = emitUnary1D(compute.OpTypeNeg, v)
					} else {
						bias = emitBinary1D(compute.OpTypeSub, bias, v)
					}
				case convAffineMul:
					v := ensureVec1D(mapped[st.vec.id])
					if scale == nil {
						scale = v
					} else {
						scale = emitBinary1D(compute.OpTypeMul, scale, v)
					}
					if bias != nil {
						bias = emitBinary1D(compute.OpTypeMul, bias, v)
					}
				case convAffineDiv:
					denom := ensureVec1D(mapped[st.vec.id])
					// Combine adjacent Div(denom) + Mul(gamma) (standard ONNX BatchNorm) into
					// a single ratio = Div(gamma, denom) for better precision and fewer ops.
					if i+1 < len(ch.steps) && ch.steps[i+1].kind == convAffineMul {
						gamma := ensureVec1D(mapped[ch.steps[i+1].vec.id])
						ratio := emitBinary1D(compute.OpTypeDiv, gamma, denom)
						if scale == nil {
							scale = ratio
						} else {
							scale = emitBinary1D(compute.OpTypeMul, scale, ratio)
						}
						if bias != nil {
							bias = emitBinary1D(compute.OpTypeMul, bias, ratio)
						}
						i++
					} else {
						if scale == nil {
							one := emitConstScalar(dt, 1.0)
							scale = emitBinary1D(compute.OpTypeDiv, one, denom)
						} else {
							scale = emitBinary1D(compute.OpTypeDiv, scale, denom)
						}
						if bias != nil {
							bias = emitBinary1D(compute.OpTypeDiv, bias, denom)
						}
					}
				case convAffineBN:
					bnScale := ensureVec1D(mapped[st.bnScale.id])
					bnOffset := ensureVec1D(mapped[st.bnOffset.id])
					bnMean := ensureVec1D(mapped[st.bnMean.id])
					bnVar := ensureVec1D(mapped[st.bnVar.id])
					epsNode := emitConstScalar(dt, float64(st.bnEps))
					varEps := emitBinary1D(compute.OpTypeAdd, bnVar, epsNode)
					denom := emitUnary1D(compute.OpTypeSqrt, varEps)
					ratio := emitBinary1D(compute.OpTypeDiv, bnScale, denom)
					if bias == nil {
						bias = emitUnary1D(compute.OpTypeNeg, bnMean)
					} else {
						bias = emitBinary1D(compute.OpTypeSub, bias, bnMean)
					}
					if scale == nil {
						scale = ratio
					} else {
						scale = emitBinary1D(compute.OpTypeMul, scale, ratio)
					}
					bias = emitBinary1D(compute.OpTypeMul, bias, ratio)
					bias = emitBinary1D(compute.OpTypeAdd, bias, bnOffset)
				}
			}

			kNode := mapped[ch.conv.inputs[1].id]
			if scale != nil {
				kRank := kNode.shape.Rank()
				scaleDims := make([]int, kRank)
				for d := range kRank {
					scaleDims[d] = 1
				}
				scaleDims[ch.kOutAxis] = scale.shape.Size()
				scaleBroad := appendNode(&irNode{
					opType: compute.OpTypeReshape,
					shape:  shapes.Make(dt, scaleDims...),
					inputs: []*irNode{scale},
				})
				kNode = appendNode(&irNode{
					opType:        compute.OpTypeMul,
					shape:         kNode.shape.Clone(),
					inputs:        []*irNode{kNode, scaleBroad},
					hoistAsWeight: true,
				})
			}

			convNew := appendNode(&irNode{
				opType:      compute.OpTypeConvGeneral,
				shape:       ch.conv.shape.Clone(),
				inputs:      []*irNode{mapped[ch.conv.inputs[0].id], kNode},
				data:        ch.conv.data,
				annotations: slices.Clone(ch.conv.annotations),
			})

			outNode := convNew
			if bias != nil {
				// Ensure bias has length cOut (broadcast scalar [1] -> [cOut] if needed) so
				// FuseConvBiasAct matches it cleanly as a channel bias.
				if bias.shape.Size() == 1 && ch.cOut > 1 {
					bias = appendNode(&irNode{
						opType: compute.OpTypeBroadcastInDim,
						shape:  shapes.Make(dt, ch.cOut),
						inputs: []*irNode{bias},
						data:   broadcastInDimParams{BroadcastAxes: []int{0}},
					})
				}
				bRank := ch.conv.shape.Rank()
				biasDims := make([]int, bRank)
				for d := range bRank {
					biasDims[d] = 1
				}
				biasDims[ch.chanAxis] = ch.cOut
				biasReshaped := appendNode(&irNode{
					opType:        compute.OpTypeReshape,
					shape:         shapes.Make(dt, biasDims...),
					inputs:        []*irNode{bias},
					hoistAsWeight: true,
				})
				outNode = appendNode(&irNode{
					opType:      compute.OpTypeAdd,
					shape:       ch.tail.shape.Clone(),
					inputs:      []*irNode{convNew, biasReshaped},
					annotations: slices.Clone(ch.tail.annotations),
				})
			}
			mapped[id] = outNode
			continue
		}

		if absorbed[id] {
			continue
		}

		// Copy node preserving original metadata and rewiring inputs/captures.
		cp := *orig
		if len(orig.inputs) > 0 {
			cp.inputs = make([]*irNode, len(orig.inputs))
			for j, in := range orig.inputs {
				cp.inputs[j] = mapped[in.id]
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
					dst[k] = mapped[cn.id]
				}
				cp.closureCaptures[j] = dst
			}
		}
		if orig.parentNode != nil {
			cp.parentNode = mapped[orig.parentNode.id]
		}
		cp.multiOutputs = nil
		newNd := appendNode(&cp)
		mapped[id] = newNd
	}

	// Repair multiOutputs pointers for any copied multi-output nodes.
	for id, orig := range fn.nodes {
		if orig.isMultiOutput && mapped[id] != nil && len(orig.multiOutputs) > 0 {
			outs := make([]*irNode, len(orig.multiOutputs))
			for j, mo := range orig.multiOutputs {
				outs[j] = mapped[mo.id]
			}
			mapped[id].multiOutputs = outs
		}
	}

	// Update fn.nodes, fn.params, fn.outputs, outputIDs, live, isOutput.
	fn.nodes = newNodes
	for i, p := range fn.params {
		fn.params[i] = mapped[p.id]
	}
	for i, out := range fn.outputs {
		fn.outputs[i] = mapped[out.id]
		outputIDs[i] = fn.outputs[i].id
	}

	newLive := make([]bool, len(newNodes))
	queue := make([]int, 0, len(outputIDs)+len(fn.params))
	mark := func(id int) {
		if id >= 0 && id < len(newLive) && !newLive[id] {
			newLive[id] = true
			queue = append(queue, id)
		}
	}
	for _, outID := range outputIDs {
		mark(outID)
	}
	for _, p := range fn.params {
		mark(p.id)
	}
	for len(queue) > 0 {
		id := queue[len(queue)-1]
		queue = queue[:len(queue)-1]
		node := newNodes[id]
		if node.parentNode != nil {
			mark(node.parentNode.id)
		}
		for _, in := range node.inputs {
			mark(in.id)
		}
		for _, capList := range node.closureCaptures {
			for _, capNode := range capList {
				mark(capNode.id)
			}
		}
	}
	newIsOutput := make([]bool, len(newNodes))
	for _, outID := range outputIDs {
		newIsOutput[outID] = true
	}
	*livePtr = newLive
	*isOutputPtr = newIsOutput
	return true
}
