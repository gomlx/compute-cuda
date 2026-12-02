// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"runtime"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

// fusedMultiSliceSpec describes 2+ sibling Slice nodes reading the same static-shape input
// tensor along the same single slice axis (with unit strides and non-contiguous memory layout),
// executed together in chunks of up to ptx.SliceMultiMaxOutputs via `split_multi_b<1|2|4|8|16>`.
//
// Anchored at leadID = outIDs[0] (the earliest sibling Slice): because src.id < leadID and
// every consumer/capture of any sibling s_k has id > s_k >= leadID, executing at outIDs[0]
// is unconditionally cycle-free and supports partitioned, gapped, or overlapping slices across
// all 15 GoMLX dtypes (1, 2, 4, 8, and 16 byte widths).
type fusedMultiSliceSpec struct {
	srcID     int
	axis      int
	outIDs    []int
	outShapes []shapes.Shape
	starts    []int // starts[axis] per output
	limits    []int // limits[axis] per output
}

// fuseSiblingSlicesPass merges 2+ non-contiguous sibling Slice nodes sharing (srcID, sliceAxis)
// into a single fusedMultiSliceSpec (priority 55, after FuseElementwiseSubgraphs).
type fuseSiblingSlicesPass struct{}

func (*fuseSiblingSlicesPass) Name() string { return "FuseSiblingSlices" }

func init() {
	registerGraphPass(55, &fuseSiblingSlicesPass{})
}

func (*fuseSiblingSlicesPass) Apply(fn *Function, state *compileOptState) bool {
	nNodes := len(fn.nodes)
	if nNodes < 2 {
		return false
	}

	// Skip pure constant-expression Slices so hoistConstExprsLocked evaluates them at Compile() time.
	isConstExpr := make([]bool, nNodes)
	for step, node := range fn.nodes {
		if !state.live[step] || node.parentNode != nil || node.isCaptured || node.isMultiOutput {
			continue
		}
		if node.opType == compute.OpTypeConstant {
			isConstExpr[step] = true
			continue
		}
		if node.shape.IsDynamic() || !isPureConstExprOp(node.opType) {
			continue
		}
		if _, ok := state.fusedGatedDense[step]; ok {
			continue
		}
		if _, ok := state.fusedMultiDense[step]; ok {
			continue
		}
		if _, ok := state.multiDenseSkipped[step]; ok {
			continue
		}
		if _, ok := state.fusedElemVM[step]; ok {
			continue
		}
		if _, ok := state.fusedMultiElemVM[step]; ok {
			continue
		}
		if _, ok := state.elemVMSkipped[step]; ok {
			continue
		}
		if node.shape.ByteSize() > maxHoistSingleTensorBytes {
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
			isConstExpr[step] = true
		}
	}

	type sliceGroupKey struct {
		srcID int
		axis  int
	}
	type sliceMember struct {
		id    int
		start int
		limit int
	}
	groups := make(map[sliceGroupKey][]sliceMember)
	var groupOrder []sliceGroupKey

	for step, node := range fn.nodes {
		if !state.live[step] || node.parentNode != nil || node.isCaptured || node.isMultiOutput {
			continue
		}
		if isConstExpr[step] || node.opType != compute.OpTypeSlice || len(node.inputs) != 1 {
			continue
		}
		if _, ok := state.multiDenseSkipped[step]; ok {
			continue
		}
		if _, ok := state.elemVMSkipped[step]; ok {
			continue
		}
		src := node.inputs[0]
		if !src.shape.Ok() || !node.shape.Ok() || src.shape.IsDynamic() || node.shape.IsDynamic() {
			continue
		}
		if src.shape.IsZeroSize() || node.shape.IsZeroSize() || src.shape.Rank() == 0 {
			continue
		}
		elemBytes := node.shape.DType.Size()
		if elemBytes != 1 && elemBytes != 2 && elemBytes != 4 && elemBytes != 8 && elemBytes != 16 {
			continue
		}
		p := node.data.(sliceParams)
		// Require unit strides across all axes and a single non-full sliced axis.
		rank := src.shape.Rank()
		unitStride := true
		sliceAxis := -1
		multiAxis := false
		for d := range rank {
			if p.strides[d] != 1 {
				unitStride = false
				break
			}
			if p.starts[d] != 0 || p.limits[d] != src.shape.Dimensions[d] {
				if sliceAxis >= 0 {
					multiAxis = true
					break
				}
				sliceAxis = d
			}
		}
		if !unitStride || multiAxis || sliceAxis < 0 {
			continue
		}
		// Never fuse slices that already execute as zero-copy views (0 GPU kernels!).
		if _, isContig := contiguousSliceByteOffset(src.shape, node.shape, p.starts, p.limits, p.strides); isContig {
			continue
		}
		key := sliceGroupKey{srcID: src.id, axis: sliceAxis}
		if _, exists := groups[key]; !exists {
			groupOrder = append(groupOrder, key)
		}
		groups[key] = append(groups[key], sliceMember{
			id:    step,
			start: p.starts[sliceAxis],
			limit: p.limits[sliceAxis],
		})
	}

	changed := false
	for _, key := range groupOrder {
		members := groups[key]
		if len(members) < 2 {
			continue
		}
		leadID := members[0].id
		outIDs := make([]int, len(members))
		outShapes := make([]shapes.Shape, len(members))
		starts := make([]int, len(members))
		limits := make([]int, len(members))
		for i, m := range members {
			outIDs[i] = m.id
			outShapes[i] = fn.nodes[m.id].shape.Clone()
			starts[i] = m.start
			limits[i] = m.limit
			if i > 0 {
				fn.nodes[m.id].inputs = nil
				if state.multiSliceSkipped == nil {
					state.multiSliceSkipped = make(map[int]int)
				}
				state.multiSliceSkipped[m.id] = leadID
			}
		}
		if state.fusedMultiSlice == nil {
			state.fusedMultiSlice = make(map[int]fusedMultiSliceSpec)
		}
		state.fusedMultiSlice[leadID] = fusedMultiSliceSpec{
			srcID:     key.srcID,
			axis:      key.axis,
			outIDs:    outIDs,
			outShapes: outShapes,
			starts:    starts,
			limits:    limits,
		}
		changed = true
	}
	return changed
}

func splitMultiKernelName(elemBytes int) (string, error) {
	switch elemBytes {
	case 1:
		return "split_multi_b1", nil
	case 2:
		return "split_multi_b2", nil
	case 4:
		return "split_multi_b4", nil
	case 8:
		return "split_multi_b8", nil
	case 16:
		return "split_multi_b16", nil
	default:
		return "", errors.Errorf("backend %q: unsupported split_multi element byte width %d", BackendName, elemBytes)
	}
}

func concatMultiKernelName(elemBytes int) (string, error) {
	switch elemBytes {
	case 1:
		return "concat_multi_b1", nil
	case 2:
		return "concat_multi_b2", nil
	case 4:
		return "concat_multi_b4", nil
	case 8:
		return "concat_multi_b8", nil
	case 16:
		return "concat_multi_b16", nil
	default:
		return "", errors.Errorf("backend %q: unsupported concat_multi element byte width %d", BackendName, elemBytes)
	}
}

// execFusedMultiSliceInContext executes a fusedMultiSliceSpec in chunks of up to
// ptx.SliceMultiMaxOutputs using `split_multi_b<1|2|4|8|16>` with automatic alignment-safe
// 16/8/4-byte vectorization.
func (e *Executable) execFusedMultiSliceInContext(
	spec fusedMultiSliceSpec,
	src *Buffer,
	outBufs []*Buffer,
	stream driver.Stream,
) error {
	srcPtr, err := src.devicePtrLocked()
	if err != nil {
		return err
	}
	dims := src.shape.Dimensions
	outer := uint64(1)
	for d := range spec.axis {
		outer *= uint64(dims[d])
	}
	inner := uint64(1)
	for d := spec.axis + 1; d < len(dims); d++ {
		inner *= uint64(dims[d])
	}
	srcRowElems := uint64(dims[spec.axis]) * inner
	elemBytes := src.shape.DType.Size()

	for startIdx := 0; startIdx < len(outBufs); startIdx += ptx.SliceMultiMaxOutputs {
		endIdx := min(startIdx+ptx.SliceMultiMaxOutputs, len(outBufs))
		chunkLen := endIdx - startIdx

		var ptrs [ptx.SliceMultiMaxOutputs]driver.DevicePtr
		var colStarts [ptx.SliceMultiMaxOutputs]uint64
		var colWidths [ptx.SliceMultiMaxOutputs]uint64
		for k := range chunkLen {
			idx := startIdx + k
			p, pErr := outBufs[idx].devicePtrLocked()
			if pErr != nil {
				return pErr
			}
			ptrs[k] = p
			colStarts[k] = uint64(spec.starts[idx]) * inner
			colWidths[k] = uint64(spec.limits[idx]-spec.starts[idx]) * inner
		}

		// Pick the widest aligned vector width (up to 16 bytes) dividing all pointers & row widths.
		vecBytes := elemBytes
		for _, targetBytes := range [4]int{16, 8, 4, 2} {
			if targetBytes <= elemBytes || targetBytes%elemBytes != 0 {
				continue
			}
			vec := uint64(targetBytes / elemBytes)
			if uint64(srcPtr)%uint64(targetBytes) != 0 || srcRowElems%vec != 0 {
				continue
			}
			ok := true
			for k := range chunkLen {
				if uint64(ptrs[k])%uint64(targetBytes) != 0 || colStarts[k]%vec != 0 || colWidths[k]%vec != 0 {
					ok = false
					break
				}
			}
			if ok {
				vecBytes = targetBytes
				break
			}
		}
		vec := uint64(vecBytes / elemBytes)

		var kSpec ptx.SliceMultiSpec
		kSpec.SrcRowElems = srcRowElems / vec
		kSpec.Outer = outer
		kSpec.NumOutputs = uint32(chunkLen)
		var acc uint64
		for k := range chunkLen {
			kSpec.OutPtrs[k] = uint64(ptrs[k])
			kSpec.SrcColStarts[k] = colStarts[k] / vec
			acc += colWidths[k] / vec
			kSpec.OutColEnds[k] = acc
		}
		kSpec.TotalOutRowElems = acc
		totalElems := outer * acc
		if totalElems == 0 {
			continue
		}

		kname, kErr := splitMultiKernelName(vecBytes)
		if kErr != nil {
			return kErr
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleShape, kname)
		if err != nil {
			return fmt.Errorf("split_multi lookup %s: %w", kname, err)
		}
		ka := arena.GetKernelArgs()
		ka.PushUint64(uint64(srcPtr))
		ka.PushUint64(totalElems)
		arena.PushValue(ka, kSpec)
		grid := ptx.Grid1D(totalElems, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		arena.PutKernelArgs(ka)
		if err != nil {
			return err
		}
	}
	return nil
}
