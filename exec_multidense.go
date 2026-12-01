// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"runtime"
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

// fusedGatedDenseSpec describes a fused gated MLP projection:
//
//	merged = x @ [W_gate; W_up]^T   ([M, 2*halfDim])
//	out    = act(merged[:, :halfDim]) * merged[:, halfDim:]
type fusedGatedDenseSpec struct {
	actType compute.ActivationType
	layout  compute.DenseLayout
	inDim   int
	halfDim int
}

// fusedMultiDenseSpec describes 2..4 sibling FusedDense projections sharing input x
// with compile-time constant weights (and optional constant biases), merged into a
// single cuBLAS GEMM + fused column split (+ bias) kernel.
type fusedMultiDenseSpec struct {
	memberIDs  []int
	memberDims []int
	layout     compute.DenseLayout
	inDim      int
	totalOut   int
	hasBias    bool
}

// fuseSiblingDensePass merges sibling FusedDense projections sharing the same input x and
// compile-time constant weights into:
//  1. Fused gated MLP (gate + up -> fusedActMul): 1 double-width GEMM + 1 vectorized GLU kernel.
//  2. General multi-RHS sibling dense (e.g., Q + K + V): 1 merged GEMM + 1 vectorized split kernel.
//
// Runs at priority 85 (after FuseActMul at 90 so gated MLPs are already identified, and
// before FuseLayerNormResidual at 80).
type fuseSiblingDensePass struct{}

func (*fuseSiblingDensePass) Name() string { return "FuseSiblingDense" }

func (*fuseSiblingDensePass) Apply(fn *Function, state *compileOptState) bool {
	useCount := state.countUses(fn)
	modified := false

	type groupKey struct {
		xID     int
		dtype   dtypes.DType
		layout  compute.DenseLayout
		hasBias bool
	}

	var groupOrder []groupKey
	groups := make(map[groupKey][]*irNode)

	for step, node := range fn.nodes {
		if !state.live[step] || node.opType != compute.OpTypeFusedDense || len(node.inputs) < 2 {
			continue
		}
		p := node.data.(fusedDenseParams)
		if p.options.Activation.Type != compute.ActivationNone {
			continue
		}
		if !isFusedFloatDType(node.shape.DType) {
			continue
		}
		xNode := node.inputs[0]
		wNode := node.inputs[1]
		if wNode.opType != compute.OpTypeConstant || wNode.shape.Rank() != 2 || wNode.shape.IsDynamic() {
			continue
		}
		if p.hasBias {
			if len(node.inputs) < 3 || node.inputs[2].opType != compute.OpTypeConstant {
				continue
			}
		}
		if xNode.shape.Rank() < 2 || xNode.shape.Dimensions[xNode.shape.Rank()-1] <= 0 {
			continue
		}
		k := groupKey{
			xID:     xNode.id,
			dtype:   node.shape.DType,
			layout:  p.options.WeightLayout,
			hasBias: p.hasBias,
		}
		if _, exists := groups[k]; !exists {
			groupOrder = append(groupOrder, k)
		}
		groups[k] = append(groups[k], node)
	}

	// Build map from (gateID, upID) -> fusedActMul node for O(1) gated-MLP detection.
	type pairKey struct{ a, b int }
	actMulByInputs := make(map[pairKey]*irNode, len(state.fusedActMul))
	for mulID := range state.fusedActMul {
		if !state.live[mulID] {
			continue
		}
		m := fn.nodes[mulID]
		if len(m.inputs) == 2 {
			actMulByInputs[pairKey{m.inputs[0].id, m.inputs[1].id}] = m
		}
	}

	for _, key := range groupOrder {
		sibs := groups[key]
		if len(sibs) < 2 {
			continue
		}

		// 1. Detect gated MLP pairs (gate, up) feeding a single fusedActMul node.
		used := make([]bool, len(sibs))
		if !key.hasBias {
			for i := range sibs {
				if used[i] || useCount[sibs[i].id] != 1 || state.isOutput[sibs[i].id] {
					continue
				}
				di := sibs[i]
				ni := di.shape.Dimensions[di.shape.Rank()-1]
				for j := range sibs {
					if i == j || used[j] || useCount[sibs[j].id] != 1 || state.isOutput[sibs[j].id] {
						continue
					}
					dj := sibs[j]
					nj := dj.shape.Dimensions[dj.shape.Rank()-1]
					if ni != nj || ni <= 0 {
						continue
					}
					mulNode, ok := actMulByInputs[pairKey{di.id, dj.id}]
					if !ok {
						continue
					}
					actType, stillActMul := state.fusedActMul[mulNode.id]
					if !stillActMul {
						continue
					}
					inDim := di.inputs[0].shape.Dimensions[di.inputs[0].shape.Rank()-1]
					if state.fusedGatedDense == nil {
						state.fusedGatedDense = make(map[int]fusedGatedDenseSpec)
					}
					state.fusedGatedDense[mulNode.id] = fusedGatedDenseSpec{
						actType: actType,
						layout:  key.layout,
						inDim:   inDim,
						halfDim: ni,
					}
					delete(state.fusedActMul, mulNode.id)
					mulNode.inputs = []*irNode{di.inputs[0], di.inputs[1], dj.inputs[1]}
					state.live[di.id] = false
					state.live[dj.id] = false
					used[i] = true
					used[j] = true
					modified = true
					break
				}
			}
		}

		// 2. Group remaining siblings (2..4 at a time, e.g. Q + K + V) into FusedMultiDense.
		remaining := make([]*irNode, 0, len(sibs))
		for i, s := range sibs {
			if !used[i] {
				remaining = append(remaining, s)
			}
		}
		for start := 0; start+1 < len(remaining); start += maxMergedDenseSiblings {
			end := min(start+maxMergedDenseSiblings, len(remaining))
			chunk := remaining[start:end]
			if len(chunk) < 2 {
				break
			}
			// chunk is already in ascending node.id order (because we iterated fn.nodes sequentially).
			lead := chunk[0]
			xNode := lead.inputs[0]
			inDim := xNode.shape.Dimensions[xNode.shape.Rank()-1]
			memberIDs := make([]int, len(chunk))
			memberDims := make([]int, len(chunk))
			totalOut := 0
			newInputs := make([]*irNode, 0, 1+len(chunk)*2)
			newInputs = append(newInputs, xNode)
			for i, s := range chunk {
				nOut := s.shape.Dimensions[s.shape.Rank()-1]
				memberIDs[i] = s.id
				memberDims[i] = nOut
				totalOut += nOut
				newInputs = append(newInputs, s.inputs[1]) // weight_i
			}
			if key.hasBias {
				for _, s := range chunk {
					newInputs = append(newInputs, s.inputs[2]) // bias_i
				}
			}
			lead.inputs = newInputs
			for _, s := range chunk[1:] {
				s.inputs = nil
				if state.multiDenseSkipped == nil {
					state.multiDenseSkipped = make(map[int]int)
				}
				state.multiDenseSkipped[s.id] = lead.id
			}
			if state.fusedMultiDense == nil {
				state.fusedMultiDense = make(map[int]fusedMultiDenseSpec)
			}
			state.fusedMultiDense[lead.id] = fusedMultiDenseSpec{
				memberIDs:  memberIDs,
				memberDims: memberDims,
				layout:     key.layout,
				inDim:      inDim,
				totalOut:   totalOut,
				hasBias:    key.hasBias,
			}
			modified = true
		}
	}

	return modified
}

// getOrBuildMergedWeightLocked returns a cached (or newly built) merged weight buffer
// of shape [totalOut, inDim] (DenseLayoutOutputsInput — cuBLAS's fastest TN layout).
// Caller must hold backend.lifecycle.Enter().
func (b *Backend) getOrBuildMergedWeightLocked(
	weightBufs []*Buffer,
	layout compute.DenseLayout,
	inDim, totalOut int,
	deviceNum compute.DeviceNum,
) (*Buffer, error) {
	if len(weightBufs) < 2 || len(weightBufs) > maxMergedDenseSiblings {
		return nil, errors.Errorf("backend %q: invalid merged weight count %d", BackendName, len(weightBufs))
	}
	dt := weightBufs[0].shape.DType
	mergedShape := shapes.Make(dt, totalOut, inDim)

	var key mergedWeightKey
	key.count = len(weightBufs)
	key.layout = layout
	for i, wb := range weightBufs {
		key.storages[i] = wb.storage
		key.offsets[i] = wb.byteOffset
	}

	b.mergedWeightMu.Lock()
	if cached, ok := b.mergedWeights[key]; ok {
		alias, err := cached.aliasWithShapeLocked(mergedShape)
		b.mergedWeightMu.Unlock()
		if err == nil {
			return alias, nil
		}
	} else {
		b.mergedWeightMu.Unlock()
	}

	// Build [totalOut, inDim] merged weight matrix in VRAM.
	var merged *Buffer
	lane := b.acquireExecLane()
	defer b.releaseExecLane(lane)
	err := b.devCtx.WithContext(func() error {
		stream := lane.stream
		var allocErr error
		merged, allocErr = b.newDeviceBufferOnStreamInContextLocked(deviceNum, mergedShape, stream)
		if allocErr != nil {
			return allocErr
		}
		dstBase, ptrErr := merged.devicePtrLocked()
		if ptrErr != nil {
			_ = merged.finalizeOnStreamInContextLocked(stream)
			return ptrErr
		}
		elemBytes := uintptr(dt.Size())
		rowOffset := 0
		for _, wb := range weightBufs {
			srcPtr, err := wb.devicePtrLocked()
			if err != nil {
				_ = merged.finalizeOnStreamInContextLocked(stream)
				return err
			}
			if layout == compute.DenseLayoutOutputsInput {
				// Row-major [N_i, K]: direct contiguous D2D copy into [rowOffset : rowOffset+N_i, :].
				nOut := wb.shape.Dimensions[0]
				nBytes := uintptr(nOut*inDim) * elemBytes
				dstPtr := dstBase + driver.DevicePtr(uintptr(rowOffset*inDim)*elemBytes)
				if err := b.api.MemcpyDtoDAsync(dstPtr, srcPtr, nBytes, stream); err != nil {
					_ = merged.finalizeOnStreamInContextLocked(stream)
					return err
				}
				rowOffset += nOut
			} else {
				// Row-major [K, N_i]: transpose into [N_i, K] slice of merged [totalOut, K].
				nOut := wb.shape.Dimensions[1]
				dstSlice := &Buffer{
					backend:    b,
					storage:    merged.storage,
					shape:      shapes.Make(dt, nOut, inDim),
					byteOffset: uintptr(rowOffset*inDim) * elemBytes,
				}
				var spec ptx.StridedCopySpec
				spec.Rank = 2
				spec.Dims[0] = uint64(nOut)
				spec.Dims[1] = uint64(inDim)
				spec.Strides[0] = 1
				spec.Strides[1] = int64(nOut)
				if err := b.launchTransposeCopyInContext(wb, dstSlice, uint64(nOut*inDim), spec, stream); err != nil {
					_ = merged.finalizeOnStreamInContextLocked(stream)
					return err
				}
				rowOffset += nOut
			}
		}
		return b.api.StreamSynchronize(stream)
	})
	if err != nil {
		return nil, err
	}

	b.mergedWeightMu.Lock()
	if b.mergedWeights == nil {
		b.mergedWeights = make(map[mergedWeightKey]*Buffer)
	}
	if existing, ok := b.mergedWeights[key]; ok {
		// Another goroutine raced and built it first; discard ours and alias existing.
		alias, aliasErr := existing.aliasWithShapeLocked(mergedShape)
		b.mergedWeightMu.Unlock()
		_ = merged.finalizeLocked()
		return alias, aliasErr
	}
	b.mergedWeights[key] = merged
	alias, err := merged.aliasWithShapeLocked(mergedShape)
	b.mergedWeightMu.Unlock()
	return alias, err
}

func (b *Backend) launchTransposeCopyInContext(src, dst *Buffer, total uint64, spec ptx.StridedCopySpec, stream driver.Stream) error {
	srcPtr, err := src.devicePtrLocked()
	if err != nil {
		return err
	}
	dstPtr, err := dst.devicePtrLocked()
	if err != nil {
		return err
	}
	kname := stridedCopyKernelName(src.shape.DType.Size())
	fn, err := b.ptxReg.GetFunctionInContext(ptx.ModuleShape, kname)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(srcPtr))
	ka.PushUint64(uint64(dstPtr))
	ka.PushUint64(total)
	arena.PushValue(ka, spec)
	grid := ptx.Grid1D(total, ptx.DefaultBlockSize)
	err = b.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

// prepareMergedWeightsLocked builds (or retrieves from backend cache) merged weight buffers
// for all fusedGatedDense and fusedMultiDense nodes in cf.
func (b *Backend) prepareMergedWeightsLocked(cf *compiledFunc, deviceNum compute.DeviceNum) error {
	if len(cf.fusedGatedDense) == 0 && len(cf.fusedMultiDense) == 0 {
		return nil
	}
	mergedMap := make(map[int]*Buffer, len(cf.fusedGatedDense)+len(cf.fusedMultiDense))
	cleanup := func() {
		for _, mb := range mergedMap {
			_ = mb.finalizeLocked()
		}
	}

	for nodeID, spec := range cf.fusedGatedDense {
		if !cf.live[nodeID] {
			continue
		}
		node := cf.nodes[nodeID]
		wGate := cf.constBufs[node.inputs[1].id]
		wUp := cf.constBufs[node.inputs[2].id]
		if wGate == nil || wUp == nil {
			cleanup()
			return errors.Errorf("backend %q: missing constant weight for fusedGatedDense node %d", BackendName, nodeID)
		}
		mb, err := b.getOrBuildMergedWeightLocked([]*Buffer{wGate, wUp}, spec.layout, spec.inDim, 2*spec.halfDim, deviceNum)
		if err != nil {
			cleanup()
			return err
		}
		mergedMap[nodeID] = mb
	}

	for nodeID, spec := range cf.fusedMultiDense {
		if !cf.live[nodeID] {
			continue
		}
		node := cf.nodes[nodeID]
		count := len(spec.memberIDs)
		wBufs := make([]*Buffer, count)
		for i := range count {
			wb := cf.constBufs[node.inputs[1+i].id]
			if wb == nil {
				cleanup()
				return errors.Errorf("backend %q: missing constant weight %d for fusedMultiDense node %d", BackendName, i, nodeID)
			}
			wBufs[i] = wb
		}
		mb, err := b.getOrBuildMergedWeightLocked(wBufs, spec.layout, spec.inDim, spec.totalOut, deviceNum)
		if err != nil {
			cleanup()
			return err
		}
		mergedMap[nodeID] = mb
	}

	cf.mergedWeights = mergedMap
	return nil
}

func (e *Executable) execFusedGatedDenseInContext(
	spec fusedGatedDenseSpec,
	xBuf, mergedW, outBuf *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	if outBuf.shape.IsZeroSize() {
		return nil
	}
	K := spec.inDim
	halfDim := spec.halfDim
	M := xBuf.shape.Size() / K

	mergedShape := shapes.Make(outBuf.shape.DType, M, 2*halfDim)
	mergedBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, mergedShape, stream)
	if err != nil {
		return err
	}
	defer func() { _ = mergedBuf.finalizeOnStreamInContextLocked(stream) }()

	// mergedW is always DenseLayoutOutputsInput ([2*halfDim, K]), so rhsTrans=true (cuBLAS TN layout).
	if err := e.execFloatGemmInContext(xBuf, mergedW, mergedBuf, M, 2*halfDim, K, false, true, deviceNum, stream); err != nil {
		return err
	}

	inPtr, err := mergedBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := outBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	dt := outBuf.shape.DType
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)

	aligned16 := uint64(inPtr)%16 == 0 && uint64(outPtr)%16 == 0
	var kname string
	var totalWork uint64
	if aligned16 {
		switch dt {
		case dtypes.Float32:
			if halfDim%4 == 0 {
				kname = "fused_glu_act_vec4_f32"
				totalWork = uint64(M) * uint64(halfDim/4)
			}
		case dtypes.Float16:
			if halfDim%8 == 0 {
				kname = "fused_glu_act_vec8_f16"
				totalWork = uint64(M) * uint64(halfDim/8)
			}
		case dtypes.BFloat16:
			if halfDim%8 == 0 {
				kname = "fused_glu_act_vec8_bf16"
				totalWork = uint64(M) * uint64(halfDim/8)
			}
		}
	}
	if kname == "" {
		suffix, ok := ptx.DTypeSuffix(dt)
		if !ok {
			return errors.Wrapf(compute.ErrNotImplemented, "backend %q: fused_glu_act dtype %s", BackendName, dt)
		}
		kname = "fused_glu_act_" + suffix
		totalWork = uint64(M) * uint64(halfDim)
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
	if err != nil {
		return err
	}
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(uint64(M))
	ka.PushUint64(uint64(halfDim))
	ka.PushUint32(uint32(spec.actType))
	grid := ptx.Grid1D(totalWork, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execFusedMultiDenseInContext(
	spec fusedMultiDenseSpec,
	xBuf, mergedW *Buffer,
	biasBufs []*Buffer,
	outBufs []*Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	count := len(spec.memberIDs)
	K := spec.inDim
	M := xBuf.shape.Size() / K
	if M == 0 || spec.totalOut == 0 {
		return nil
	}

	dt := xBuf.shape.DType
	mergedShape := shapes.Make(dt, M, spec.totalOut)
	mergedBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, mergedShape, stream)
	if err != nil {
		return err
	}
	defer func() { _ = mergedBuf.finalizeOnStreamInContextLocked(stream) }()

	// mergedW is always DenseLayoutOutputsInput ([totalOut, K]), so rhsTrans=true (cuBLAS TN layout).
	if err := e.execFloatGemmInContext(xBuf, mergedW, mergedBuf, M, spec.totalOut, K, false, true, deviceNum, stream); err != nil {
		return err
	}

	mergedPtr, err := mergedBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	var splitSpec ptx.SplitMultiSpec
	splitSpec.NumRows = uint64(M)
	splitSpec.TotalOut = uint64(spec.totalOut)
	splitSpec.Count = uint32(count)

	elemBytes := dt.Size()
	canVec16 := !spec.hasBias && uint64(mergedPtr)%16 == 0 && (spec.totalOut*elemBytes)%16 == 0
	offset := 0
	for i := range count {
		outPtr, err := outBufs[i].devicePtrLocked()
		if err != nil {
			return err
		}
		splitSpec.OutPtrs[i] = uint64(outPtr)
		splitSpec.Offsets[i] = uint64(offset)
		splitSpec.Dims[i] = uint64(spec.memberDims[i])
		if spec.hasBias && biasBufs[i] != nil {
			bPtr, err := biasBufs[i].devicePtrLocked()
			if err != nil {
				return err
			}
			splitSpec.BiasPtrs[i] = uint64(bPtr)
		}
		if uint64(outPtr)%16 != 0 || (spec.memberDims[i]*elemBytes)%16 != 0 {
			canVec16 = false
		}
		offset += spec.memberDims[i]
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)

	var kname string
	var totalWork uint64
	if canVec16 {
		elemsPerVec := uint64(16 / elemBytes)
		splitSpec.TotalOut /= elemsPerVec
		for i := range count {
			splitSpec.Offsets[i] /= elemsPerVec
			splitSpec.Dims[i] /= elemsPerVec
		}
		kname = "fused_split_multi_nobias_b16"
		totalWork = uint64(M) * splitSpec.TotalOut
	} else {
		suffix, ok := ptx.DTypeSuffix(dt)
		if !ok {
			return errors.Wrapf(compute.ErrNotImplemented, "backend %q: fused_split_multi dtype %s", BackendName, dt)
		}
		kname = "fused_split_multi_bias_" + suffix
		totalWork = uint64(M) * uint64(spec.totalOut)
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
	if err != nil {
		return err
	}
	ka.PushUint64(uint64(mergedPtr))
	arena.PushValue(ka, splitSpec)
	grid := ptx.Grid1D(totalWork, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func makeDenseOutShape(xShape shapes.Shape, outDim int) shapes.Shape {
	dims := slices.Clone(xShape.Dimensions)
	dims[len(dims)-1] = outDim
	return shapes.Make(xShape.DType, dims...)
}
