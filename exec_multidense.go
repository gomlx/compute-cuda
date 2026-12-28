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
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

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

// getOrBuildRepackedMergedGGMLWeightLocked returns a cached (or newly built) merged GGML weight
// buffer in the Ampere+ 16x256 Tensor-Core repacked layout (exact same byte size as native).
func (b *Backend) getOrBuildRepackedMergedGGMLWeightLocked(
	weightBufs []*Buffer,
	rfmt ggmlRepackFormat,
	inDim, totalOut, wBytesPerRow int,
	deviceNum compute.DeviceNum,
) (*Buffer, error) {
	if len(weightBufs) < 2 || len(weightBufs) > maxMergedDenseSiblings {
		return nil, errors.Errorf("backend %q: invalid merged weight count %d", BackendName, len(weightBufs))
	}
	dt := weightBufs[0].shape.DType
	mergedShape := shapes.Make(dt, totalOut, wBytesPerRow)

	var key mergedWeightKey
	key.count = len(weightBufs)
	key.layout = compute.DenseLayoutOutputsInput
	key.repackFmt = rfmt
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

	allMembersAligned16 := true
	for _, wb := range weightBufs {
		if wb.shape.Dimensions[0]%16 != 0 {
			allMembersAligned16 = false
			break
		}
	}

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

		if allMembersAligned16 {
			// Direct zero-copy-temp repack of each member directly into its macro-tile slice!
			rowOffset := 0
			for _, wb := range weightBufs {
				srcPtr, err := wb.devicePtrLocked()
				if err != nil {
					_ = merged.finalizeOnStreamInContextLocked(stream)
					return err
				}
				nOut := wb.shape.Dimensions[0]
				dstPtr := dstBase + driver.DevicePtr(uintptr(rowOffset*wBytesPerRow))
				if wb.storage.repackFmt == rfmt {
					if err := b.api.MemcpyDtoDAsync(dstPtr, srcPtr, uintptr(nOut*wBytesPerRow), stream); err != nil {
						_ = merged.finalizeOnStreamInContextLocked(stream)
						return err
					}
				} else {
					if err := b.launchRepackGGMLInContext(rfmt, srcPtr, dstPtr, uint64(nOut), uint64(inDim), uint64(wBytesPerRow), stream); err != nil {
						_ = merged.finalizeOnStreamInContextLocked(stream)
						return err
					}
				}
				rowOffset += nOut
			}
		} else {
			// Fallback when individual members aren't multiples of 16 rows (while totalOut is):
			// concat native rows into a temporary buffer, then repack the full matrix once.
			tmpNative, tmpErr := b.newDeviceBufferOnStreamInContextLocked(deviceNum, mergedShape, stream)
			if tmpErr != nil {
				_ = merged.finalizeOnStreamInContextLocked(stream)
				return tmpErr
			}
			defer func() { _ = tmpNative.finalizeOnStreamInContextLocked(stream) }()
			tmpBase, tmpPtrErr := tmpNative.devicePtrLocked()
			if tmpPtrErr != nil {
				_ = merged.finalizeOnStreamInContextLocked(stream)
				return tmpPtrErr
			}
			rowOffset := 0
			for _, wb := range weightBufs {
				srcPtr, err := wb.devicePtrLocked()
				if err != nil {
					_ = merged.finalizeOnStreamInContextLocked(stream)
					return err
				}
				nOut := wb.shape.Dimensions[0]
				dstPtr := tmpBase + driver.DevicePtr(uintptr(rowOffset*wBytesPerRow))
				if wb.storage.repackFmt != repackNone {
					if err := b.launchUnpackGGMLInContext(wb.storage.repackFmt, srcPtr, dstPtr, uint64(nOut), uint64(inDim), uint64(wBytesPerRow), stream); err != nil {
						_ = merged.finalizeOnStreamInContextLocked(stream)
						return err
					}
				} else {
					if err := b.api.MemcpyDtoDAsync(dstPtr, srcPtr, uintptr(nOut*wBytesPerRow), stream); err != nil {
						_ = merged.finalizeOnStreamInContextLocked(stream)
						return err
					}
				}
				rowOffset += nOut
			}
			if err := b.launchRepackGGMLInContext(rfmt, tmpBase, dstBase, uint64(totalOut), uint64(inDim), uint64(wBytesPerRow), stream); err != nil {
				_ = merged.finalizeOnStreamInContextLocked(stream)
				return err
			}
		}
		return b.api.StreamSynchronize(stream)
	})
	if err != nil {
		return nil, err
	}
	merged.storage.repackFmt = rfmt

	b.mergedWeightMu.Lock()
	if b.mergedWeights == nil {
		b.mergedWeights = make(map[mergedWeightKey]*Buffer)
	}
	if existing, ok := b.mergedWeights[key]; ok {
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
	supportsTC := b.devCtx.Info().SupportsInt8TensorCore()

	for nodeID, spec := range cf.fusedGatedDense {
		if !cf.live[nodeID] || spec.IsFP4 {
			continue
		}
		node := cf.nodes[nodeID]
		wGateNode := node.inputs[1]
		wUpNode := node.inputs[2]
		wGate := cf.constBufs[wGateNode.id]
		wUp := cf.constBufs[wUpNode.id]
		if wGate == nil || wUp == nil {
			cleanup()
			return errors.Errorf("backend %q: missing constant weight for fusedGatedDense node %d", BackendName, nodeID)
		}
		if !spec.IsGGML && spec.Layout == compute.DenseLayoutOutputsInput &&
			(wGate.shape.DType == dtypes.Float16 || wGate.shape.DType == dtypes.BFloat16) &&
			wUp.shape.DType == wGate.shape.DType {
			// Zero-copy FP16/BF16 gated dense: M=1 GEMV reads wGate and wUp directly and
			// M>1 runs two separate cuBLAS GEMMs + FusedActMul, avoiding duplicating multi-GiB
			// gate+up weight matrices in VRAM.
			continue
		}
		var mb *Buffer
		var err error
		donatedBoth := wGateNode.sharedConst != nil && wGateNode.sharedConst.donated &&
			wUpNode.sharedConst != nil && wUpNode.sharedConst.donated
		if spec.IsGGML && spec.QuantizedMatmul && supportsTC && donatedBoth &&
			spec.ActType != compute.ActivationSwiGLU &&
			canRepackGGML(spec.GGMLType, 2*spec.HalfDim, spec.InDim) && spec.HalfDim%16 == 0 {
			rfmt, _, _ := ggmlTypeToRepackFormat(spec.GGMLType)
			mb, err = b.getOrBuildRepackedMergedGGMLWeightLocked([]*Buffer{wGate, wUp}, rfmt, spec.InDim, 2*spec.HalfDim, spec.WBytesPerRow, deviceNum)
		} else {
			rowWidth := spec.InDim
			if spec.IsGGML {
				rowWidth = spec.WBytesPerRow
			}
			mb, err = b.getOrBuildMergedWeightLocked([]*Buffer{wGate, wUp}, spec.Layout, rowWidth, 2*spec.HalfDim, deviceNum)
		}
		if err != nil {
			cleanup()
			return err
		}
		mergedMap[nodeID] = mb
	}

	for nodeID, spec := range cf.fusedMultiDense {
		if !cf.live[nodeID] || spec.IsLinear4Bit || spec.IsFP4 {
			continue
		}
		node := cf.nodes[nodeID]
		count := len(spec.MemberIDs)
		wBufs := make([]*Buffer, count)
		allDonated := true
		for i := range count {
			wn := node.inputs[1+i]
			wb := cf.constBufs[wn.id]
			if wb == nil {
				cleanup()
				return errors.Errorf("backend %q: missing constant weight %d for fusedMultiDense node %d", BackendName, i, nodeID)
			}
			if wn.sharedConst == nil || !wn.sharedConst.donated {
				allDonated = false
			}
			wBufs[i] = wb
		}
		if !spec.IsGGML && spec.Layout == compute.DenseLayoutOutputsInput && count <= maxHalfMultiDenseSiblings &&
			(wBufs[0].shape.DType == dtypes.Float16 || wBufs[0].shape.DType == dtypes.BFloat16) {
			sameDT := true
			for i := 1; i < count; i++ {
				if wBufs[i].shape.DType != wBufs[0].shape.DType {
					sameDT = false
					break
				}
			}
			if sameDT {
				// Zero-copy FP16/BF16 multi-dense: M=1 GEMV reads per-member weights directly
				// via HalfMultiDenseArgs.WPtrs and M>1 runs per-member cuBLAS GEMMs directly into
				// outBufs[i] (zero merged weight copy, zero mergedBuf/split_multi launch).
				continue
			}
		}
		var mb *Buffer
		var err error
		if spec.IsGGML && spec.QuantizedMatmul && supportsTC && allDonated &&
			canRepackGGML(spec.GGMLType, spec.TotalOut, spec.InDim) {
			rfmt, _, _ := ggmlTypeToRepackFormat(spec.GGMLType)
			mb, err = b.getOrBuildRepackedMergedGGMLWeightLocked(wBufs, rfmt, spec.InDim, spec.TotalOut, spec.WBytesPerRow, deviceNum)
		} else {
			rowWidth := spec.InDim
			if spec.IsGGML {
				rowWidth = spec.WBytesPerRow
			}
			mb, err = b.getOrBuildMergedWeightLocked(wBufs, spec.Layout, rowWidth, spec.TotalOut, deviceNum)
		}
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
	xBuf, mergedW, wGate, wUp, outBuf, xQ8Cached, outQ8Buf *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (bool, error) {
	if outBuf.shape.IsZeroSize() {
		return false, nil
	}
	K := spec.InDim
	halfDim := spec.HalfDim
	M := xBuf.shape.Size() / K

	outPtr, err := outBuf.devicePtrLocked()
	if err != nil {
		return false, err
	}
	dt := outBuf.shape.DType

	// Single-kernel M=1 fused Gated Half/BF16 GEMV fast path: computes gate and up simultaneously
	// sharing x_vec loads and writes act(gate)*up directly to outBuf (zero mergedBuf allocation,
	// zero fused_glu_act kernel launch, and zero merged weight copy when wGate/wUp are separate).
	if !spec.IsGGML && !spec.IsFP4 && M == 1 &&
		spec.ActType != compute.ActivationSwiGLU &&
		(dt == dtypes.Float16 || dt == dtypes.BFloat16) &&
		xBuf.shape.DType == dt && K%8 == 0 && halfDim > 0 {
		var wgPtr, wuPtr driver.DevicePtr
		var wOK bool
		if mergedW != nil && mergedW.shape.DType == dt {
			if wp, wErr := mergedW.devicePtrLocked(); wErr == nil {
				wgPtr = wp
				wuPtr = wp + driver.DevicePtr(uintptr(halfDim*K*dt.Size()))
				wOK = true
			}
		} else if wGate != nil && wUp != nil && wGate.shape.DType == dt && wUp.shape.DType == dt {
			gp, gErr := wGate.devicePtrLocked()
			up, uErr := wUp.devicePtrLocked()
			if gErr == nil && uErr == nil {
				wgPtr = gp
				wuPtr = up
				wOK = true
			}
		}
		xPtr, xErr := xBuf.devicePtrLocked()
		if wOK && xErr == nil && (uint64(xPtr)|uint64(wgPtr)|uint64(wuPtr))%16 == 0 {
			suffix := "bf16"
			if dt == dtypes.Float16 {
				suffix = "f16"
			}
			var kname string
			var warpsNeeded uint64
			if halfDim <= 8192 {
				kname = "fused_half_gemv_m1_gated_r1_" + suffix
				warpsNeeded = uint64(halfDim)
			} else {
				kname = "fused_half_gemv_m1_gated_" + suffix
				warpsNeeded = (uint64(halfDim) + 1) / 2
			}
			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
			if err != nil {
				return false, err
			}
			warpsPerBlock := uint32(4)
			if warpsNeeded < 512 {
				warpsPerBlock = 2
			}
			gridX := uint32((warpsNeeded + uint64(warpsPerBlock) - 1) / uint64(warpsPerBlock))
			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			ka.PushUint64(uint64(xPtr))
			ka.PushUint64(uint64(wgPtr))
			ka.PushUint64(uint64(wuPtr))
			ka.PushUint64(uint64(outPtr))
			ka.PushUint64(uint64(halfDim))
			ka.PushUint64(uint64(K / 8))
			ka.PushUint32(uint32(spec.ActType))
			err = e.backend.api.LaunchKernel(fn, gridX, 1, 1, warpsPerBlock*32, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return false, err
		}
	}

	// Zero-copy M > 1 (or fallback) FP16/BF16 gated dense: two separate cuBLAS GEMMs + FusedActMul.
	if mergedW == nil {
		if wGate == nil || wUp == nil {
			return false, errors.Errorf("backend %q: FusedGatedDense missing weights", BackendName)
		}
		gateShape := shapes.Make(dt, M, halfDim)
		gateBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, gateShape, stream)
		if err != nil {
			return false, err
		}
		defer func() { _ = gateBuf.finalizeOnStreamInContextLocked(stream) }()
		upBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, gateShape, stream)
		if err != nil {
			return false, err
		}
		defer func() { _ = upBuf.finalizeOnStreamInContextLocked(stream) }()
		if err := e.execFloatGemmInContext(xBuf, wGate, gateBuf, M, halfDim, K, false, true, deviceNum, stream); err != nil {
			return false, err
		}
		if err := e.execFloatGemmInContext(xBuf, wUp, upBuf, M, halfDim, K, false, true, deviceNum, stream); err != nil {
			return false, err
		}
		_, err = e.execFusedActMulInContext(spec.ActType, gateBuf, upBuf, outBuf, nil, q8EmitNone, stream)
		return false, err
	}

	// Single-kernel M=1 fused Gated GGML MMVQ fast path: computes gate and up simultaneously
	// sharing x_row in registers and writes act(gate)*up directly to outBuf (zero mergedBuf,
	// zero fused_glu_act launch), optionally also emitting SoA Q8_1 directly from warp 0 registers.
	if spec.IsGGML && spec.QuantizedMatmul && M == 1 &&
		spec.ActType != compute.ActivationSwiGLU &&
		(dt == dtypes.Float32 || dt == dtypes.Float16 || dt == dtypes.BFloat16) &&
		xBuf.shape.DType == dt &&
		e.backend.devCtx.Info().SupportsDP4A() {
		wPtr, wErr := mergedW.devicePtrLocked()
		xPtr, xErr := xBuf.devicePtrLocked()
		if wErr == nil && xErr == nil {
			if mergedW.storage.repackFmt != repackNone && halfDim%16 == 0 {
				if xDT, okX := ptx.QuantDTypeCode(dt); okX {
					if outQ8Buf != nil && halfDim%32 == 0 {
						outQ8Ptr, qErr := outQ8Buf.devicePtrLocked()
						if qErr == nil && uint64(outQ8Ptr)%16 == 0 {
							err := e.execGGMLRepackedMMVQM1GatedQ8InContext(
								mergedW.storage.repackFmt, xPtr, wPtr, outPtr, outQ8Ptr,
								uint64(K), uint64(halfDim),
								xDT, xDT, uint32(spec.ActType), xQ8Cached, deviceNum, stream,
							)
							return err == nil, err
						}
					}
					return false, e.execGGMLRepackedMMVQM1GatedInContext(
						mergedW.storage.repackFmt, xPtr, wPtr, outPtr,
						uint64(K), uint64(halfDim),
						xDT, xDT, uint32(spec.ActType), xQ8Cached, deviceNum, stream,
					)
				}
			}
			if mmvqSuffix, ok := ggmlMMVQM1Suffix(spec.GGMLType, wPtr, uint64(K)); ok {
				if xDT, okX := ptx.QuantDTypeCode(dt); okX {
					return false, e.execGGMLMMVQM1GatedInContext(
						mmvqSuffix, xPtr, wPtr, outPtr,
						uint64(K), uint64(halfDim), uint64(spec.WBytesPerRow),
						xDT, xDT, uint32(spec.ActType), xQ8Cached, deviceNum, stream,
					)
				}
			}
		}
	}

	// Single-kernel M = 2..8 fused Gated Repacked GGML superblock-parallel Tensor-Core "nano" MMQ:
	// streams each 16x256 weight macro-tile once via LDG.128 with zero smem_A/smem_B, zero Split-K,
	// and zero mergedBuf.
	if spec.IsGGML && spec.QuantizedMatmul && M >= 2 && M <= 8 &&
		mergedW.storage.repackFmt != repackNone && halfDim%16 == 0 &&
		spec.ActType != compute.ActivationSwiGLU &&
		(dt == dtypes.Float32 || dt == dtypes.Float16 || dt == dtypes.BFloat16) &&
		(xBuf.shape.DType == dtypes.Float32 || xBuf.shape.DType == dtypes.Float16 || xBuf.shape.DType == dtypes.BFloat16) &&
		e.backend.devCtx.Info().SupportsInt8TensorCore() {
		wPtr, wErr := mergedW.devicePtrLocked()
		if wErr == nil {
			xDT, okX := ptx.QuantDTypeCode(xBuf.shape.DType)
			outDT, okOut := ptx.QuantDTypeCode(dt)
			if okX && okOut {
				return false, e.execGGMLRepackedNanoGatedMMQInContext(
					mergedW.storage.repackFmt, xBuf, wPtr, outPtr,
					uint64(M), uint64(K), uint64(halfDim),
					xDT, outDT, uint32(spec.ActType), xQ8Cached, deviceNum, stream,
				)
			}
		}
	}

	// Single-kernel M >= 2 fused Gated Repacked GGML Tensor-Core MMQ fast path:
	// shares smem_A between gate and up warps, computes act(gate)*up in full FP32 precision
	// via SMEM staging, and writes directly to outBuf (zero mergedBuf allocation, zero fused_glu_act launch).
	if spec.IsGGML && spec.QuantizedMatmul && M >= 2 &&
		mergedW.storage.repackFmt != repackNone && halfDim%16 == 0 &&
		spec.ActType != compute.ActivationSwiGLU &&
		(dt == dtypes.Float32 || dt == dtypes.Float16 || dt == dtypes.BFloat16) &&
		(xBuf.shape.DType == dtypes.Float32 || xBuf.shape.DType == dtypes.Float16 || xBuf.shape.DType == dtypes.BFloat16) {
		return false, e.execGGMLRepackedGatedMMQInContext(
			spec.GGMLType, mergedW.storage.repackFmt,
			xBuf, mergedW, outBuf,
			uint64(M), uint64(K), uint64(halfDim), uint64(spec.WBytesPerRow),
			uint32(spec.ActType), xQ8Cached, deviceNum, stream,
		)
	}

	useBF16Merged := spec.IsGGML && dt == dtypes.Float32 && xBuf.shape.DType == dtypes.Float32 &&
		M >= 32 && halfDim%8 == 0 && uint64(outPtr)%16 == 0 &&
		e.backend.cfg.tf32 && e.backend.devCtx.Info().SupportsNativeBF16()
	mergedDT := dt
	if useBF16Merged {
		mergedDT = dtypes.BFloat16
	}
	mergedShape := shapes.Make(mergedDT, M, 2*halfDim)
	mergedBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, mergedShape, stream)
	if err != nil {
		return false, err
	}
	defer func() { _ = mergedBuf.finalizeOnStreamInContextLocked(stream) }()

	// mergedW is always DenseLayoutOutputsInput ([2*halfDim, K] or GGML [2*halfDim, wBytesPerRow]).
	if spec.IsGGML {
		if err := e.execMergedGGMLGemmInContext(spec.GGMLType, spec.QuantizedMatmul, xBuf, mergedW, mergedBuf, K, 2*halfDim, deviceNum, stream); err != nil {
			return false, err
		}
	} else {
		if err := e.execFloatGemmInContext(xBuf, mergedW, mergedBuf, M, 2*halfDim, K, false, true, deviceNum, stream); err != nil {
			return false, err
		}
	}

	inPtr, err := mergedBuf.devicePtrLocked()
	if err != nil {
		return false, err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)

	aligned16 := uint64(inPtr)%16 == 0 && uint64(outPtr)%16 == 0
	var kname string
	var totalWork uint64
	if useBF16Merged && aligned16 {
		kname = "fused_glu_act_bf16_to_f32_vec8"
		totalWork = uint64(M) * uint64(halfDim/8)
	} else if aligned16 {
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
			return false, errors.Wrapf(compute.ErrNotImplemented, "backend %q: fused_glu_act dtype %s", BackendName, dt)
		}
		kname = "fused_glu_act_" + suffix
		totalWork = uint64(M) * uint64(halfDim)
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
	if err != nil {
		return false, err
	}
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(uint64(M))
	ka.PushUint64(uint64(halfDim))
	ka.PushUint32(uint32(spec.ActType))
	grid := ptx.Grid1D(totalWork, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return false, err
}

func (e *Executable) execFusedMultiDenseInContext(
	spec fusedMultiDenseSpec,
	xBuf, mergedW *Buffer,
	wBufs []*Buffer,
	biasBufs []*Buffer,
	outBufs []*Buffer,
	xQ8Cached *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	count := len(spec.MemberIDs)
	K := spec.InDim
	M := xBuf.shape.Size() / K
	if M == 0 || spec.TotalOut == 0 {
		return nil
	}

	dt := xBuf.shape.DType

	// Single-kernel M=1..8 fused Multi-Output Half/BF16 GEMV/Small-M GEMM fast path: writes
	// directly into outBufs[0..count-1] with zero mergedBuf allocation, zero fused_split_multi
	// launch, and zero merged weight copy when per-member weights are passed directly.
	if !spec.IsGGML && !spec.IsFP4 && !spec.IsLinear4Bit && M >= 1 && M <= 8 && count <= maxHalfMultiDenseSiblings &&
		(dt == dtypes.Float16 || dt == dtypes.BFloat16) &&
		K%8 == 0 && spec.TotalOut > 0 {
		xPtr, xErr := xBuf.devicePtrLocked()
		if xErr == nil && uint64(xPtr)%16 == 0 {
			var mo ptx.HalfMultiDenseArgs
			mo.Count = uint32(count)
			if spec.HasBias {
				mo.HasBias = 1
			}
			offset := 0
			allOK := true
			var mergedBase driver.DevicePtr
			if mergedW != nil {
				if mergedW.shape.DType != dt {
					allOK = false
				} else if mp, err := mergedW.devicePtrLocked(); err == nil && uint64(mp)%16 == 0 {
					mergedBase = mp
				} else {
					allOK = false
				}
			} else if len(wBufs) != count {
				allOK = false
			}
			for i := 0; i < count && allOK; i++ {
				if mergedW != nil {
					mo.WPtrs[i] = uint64(mergedBase) + uint64(offset*K*dt.Size())
				} else {
					if wBufs[i] == nil || wBufs[i].shape.DType != dt {
						allOK = false
						break
					}
					wp, wErr := wBufs[i].devicePtrLocked()
					if wErr != nil || uint64(wp)%16 != 0 {
						allOK = false
						break
					}
					mo.WPtrs[i] = uint64(wp)
				}
				op, err := outBufs[i].devicePtrLocked()
				if err != nil || outBufs[i].shape.DType != dt {
					allOK = false
					break
				}
				mo.OutPtrs[i] = uint64(op)
				mo.Offsets[i] = uint64(offset)
				mo.Dims[i] = uint64(spec.MemberDims[i])
				if spec.HasBias && biasBufs[i] != nil {
					bp, bErr := biasBufs[i].devicePtrLocked()
					if bErr != nil || biasBufs[i].shape.DType != dt {
						allOK = false
						break
					}
					mo.BiasPtrs[i] = uint64(bp)
				}
				offset += spec.MemberDims[i]
			}
			if allOK {
				suffix := "bf16"
				if dt == dtypes.Float16 {
					suffix = "f16"
				}
				kVec := uint64(K / 8)
				if M == 1 {
					var kname string
					var gridX, blockDim uint32
					if kVec >= 128 && spec.TotalOut <= 32768 {
						kname = "fused_half_gemv_m1_multi_k2_" + suffix
						gridX = uint32(spec.TotalOut)
						blockDim = 64
					} else {
						kname = "fused_half_gemv_m1_multi_" + suffix
						warpsNeeded := (uint64(spec.TotalOut) + 1) / 2
						warpsPerBlock := uint32(4)
						if warpsNeeded < 512 {
							warpsPerBlock = 2
						}
						gridX = uint32((warpsNeeded + uint64(warpsPerBlock) - 1) / uint64(warpsPerBlock))
						blockDim = warpsPerBlock * 32
					}
					fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
					if err != nil {
						return err
					}
					ka := arena.GetKernelArgs()
					defer arena.PutKernelArgs(ka)
					ka.PushUint64(uint64(xPtr))
					arena.PushValue(ka, mo)
					ka.PushUint64(uint64(spec.TotalOut))
					ka.PushUint64(kVec)
					err = e.backend.api.LaunchKernel(fn, gridX, 1, 1, blockDim, 1, 1, 0, stream, ka.ParamsPtr())
					runtime.KeepAlive(ka)
					return err
				}

				// M in [2, 8] small-batch zero-copy Multi-Output Half/BF16 GEMM.
				fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_half_gemm_small_m_multi_k2_"+suffix)
				if err != nil {
					return err
				}
				ka := arena.GetKernelArgs()
				defer arena.PutKernelArgs(ka)
				ka.PushUint64(uint64(xPtr))
				arena.PushValue(ka, mo)
				ka.PushUint64(uint64(M))
				ka.PushUint64(uint64(spec.TotalOut))
				ka.PushUint64(kVec)
				err = e.backend.api.LaunchKernel(fn, uint32(spec.TotalOut), 1, 1, 64, 1, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				return err
			}
		}
	}

	// Zero-copy M > 1 (or fallback) FP16/BF16 multi-dense: run per-member cuBLAS/cuBLASLt GEMMs
	// directly into outBufs[i] without allocating mergedW or mergedBuf/fused_split_multi.
	if mergedW == nil {
		if len(wBufs) != count {
			return errors.Errorf("backend %q: FusedMultiDense missing weights", BackendName)
		}
		for i := range count {
			nOut := spec.MemberDims[i]
			var biasBuf *Buffer
			if spec.HasBias && i < len(biasBufs) {
				biasBuf = biasBufs[i]
			}
			if biasBuf != nil {
				accDT := xBuf.shape.DType
				if accDT == dtypes.Float16 || accDT == dtypes.BFloat16 {
					accDT = dtypes.Float32
				}
				handled, err := e.tryExecCuBLASLtGemmEpilogueInContext(
					xBuf, wBufs[i], outBufs[i], biasBuf, nil,
					M, nOut, K, false, true, accDT, compute.ActivationNone, stream,
				)
				if err != nil {
					return err
				}
				if handled {
					continue
				}
			}
			if err := e.execFloatGemmInContext(xBuf, wBufs[i], outBufs[i], M, nOut, K, false, true, deviceNum, stream); err != nil {
				return err
			}
			if biasBuf != nil {
				if err := e.launchConvBiasActInContext(outBufs[i], biasBuf, nil, M, nOut, compute.ActivationNone, 0.3, stream); err != nil {
					return err
				}
			}
		}
		return nil
	}

	// Single-kernel M=1 fused Multi-Output GGML MMVQ fast path: writes directly into outBufs[0..count-1]
	// with zero mergedBuf allocation and zero separate quant_x / fused_split_multi launches.
	if spec.IsGGML && spec.QuantizedMatmul && M == 1 && count <= 4 &&
		(dt == dtypes.Float32 || dt == dtypes.Float16 || dt == dtypes.BFloat16) &&
		e.backend.devCtx.Info().SupportsDP4A() {
		wPtr, wErr := mergedW.devicePtrLocked()
		xPtr, xErr := xBuf.devicePtrLocked()
		if wErr == nil && xErr == nil {
			repackFmt := mergedW.storage.repackFmt
			mmvqSuffix, okNative := ggmlMMVQM1Suffix(spec.GGMLType, wPtr, uint64(K))
			if repackFmt != repackNone || okNative {
				xDT, okX := ptx.QuantDTypeCode(dt)
				if okX {
					var mo ptx.QuantMMVQMultiOut
					mo.Count = uint32(count)
					if spec.HasBias {
						mo.HasBias = 1
					}
					offset := 0
					allOK := true
					for i := range count {
						op, err := outBufs[i].devicePtrLocked()
						if err != nil || outBufs[i].shape.DType != dt {
							allOK = false
							break
						}
						mo.OutPtrs[i] = uint64(op)
						mo.Offsets[i] = uint64(offset)
						mo.Dims[i] = uint64(spec.MemberDims[i])
						if spec.HasBias && biasBufs[i] != nil {
							bp, err := biasBufs[i].devicePtrLocked()
							if err != nil || biasBufs[i].shape.DType != dt {
								allOK = false
								break
							}
							mo.BiasPtrs[i] = uint64(bp)
						}
						offset += spec.MemberDims[i]
					}
					if allOK {
						if repackFmt != repackNone {
							return e.execGGMLRepackedMMVQM1MultiInContext(
								repackFmt, xPtr, wPtr, mo,
								uint64(K), uint64(spec.TotalOut),
								xDT, xDT, xQ8Cached, deviceNum, stream,
							)
						}
						return e.execGGMLMMVQM1MultiInContext(
							mmvqSuffix, xPtr, wPtr, mo,
							uint64(K), uint64(spec.TotalOut), uint64(spec.WBytesPerRow),
							xDT, xDT, xQ8Cached, deviceNum, stream,
						)
					}
				}
			}
		}
	}

	// Single-kernel M = 2..8 fused Multi-Output Repacked GGML superblock-parallel Tensor-Core "nano" MMQ:
	// writes directly into outBufs[0..count-1] with zero mergedBuf and zero Split-K partial buffers.
	if spec.IsGGML && spec.QuantizedMatmul && M >= 2 && M <= 8 && count <= 4 &&
		mergedW.storage.repackFmt != repackNone &&
		(dt == dtypes.Float32 || dt == dtypes.Float16 || dt == dtypes.BFloat16) &&
		e.backend.devCtx.Info().SupportsInt8TensorCore() {
		wPtr, wErr := mergedW.devicePtrLocked()
		if wErr == nil {
			if xDT, okX := ptx.QuantDTypeCode(dt); okX {
				var mo ptx.QuantMMVQMultiOut
				mo.Count = uint32(count)
				if spec.HasBias {
					mo.HasBias = 1
				}
				offset := 0
				allOK := true
				for i := range count {
					op, err := outBufs[i].devicePtrLocked()
					if err != nil || outBufs[i].shape.DType != dt {
						allOK = false
						break
					}
					mo.OutPtrs[i] = uint64(op)
					mo.Offsets[i] = uint64(offset)
					mo.Dims[i] = uint64(spec.MemberDims[i])
					if spec.HasBias && biasBufs[i] != nil {
						bp, err := biasBufs[i].devicePtrLocked()
						if err != nil || biasBufs[i].shape.DType != dt {
							allOK = false
							break
						}
						mo.BiasPtrs[i] = uint64(bp)
					}
					offset += spec.MemberDims[i]
				}
				if allOK {
					return e.execGGMLRepackedNanoMultiMMQInContext(
						mergedW.storage.repackFmt, xBuf, wPtr, mo,
						uint64(M), uint64(K), uint64(spec.TotalOut),
						xDT, xDT, xQ8Cached, deviceNum, stream,
					)
				}
			}
		}
	}

	// Fused M >= 2 Split-K repacked Multi-Output GGML fast path: writes Split-K reduction
	// directly into outBufs[0..count-1] (zero mergedBuf, zero fused_split_multi launch).
	if spec.IsGGML && spec.QuantizedMatmul && M >= 2 && count <= 4 &&
		mergedW.storage.repackFmt != repackNone &&
		(dt == dtypes.Float32 || dt == dtypes.Float16 || dt == dtypes.BFloat16) &&
		e.backend.devCtx.Info().SupportsInt8TensorCore() {
		if outDT, okDT := ptx.QuantDTypeCode(dt); okDT {
			var mo ptx.QuantMMVQMultiOut
			mo.Count = uint32(count)
			if spec.HasBias {
				mo.HasBias = 1
			}
			offset := 0
			allOK := true
			for i := range count {
				op, err := outBufs[i].devicePtrLocked()
				if err != nil || outBufs[i].shape.DType != dt {
					allOK = false
					break
				}
				mo.OutPtrs[i] = uint64(op)
				mo.Offsets[i] = uint64(offset)
				mo.Dims[i] = uint64(spec.MemberDims[i])
				if spec.HasBias && biasBufs[i] != nil {
					bp, err := biasBufs[i].devicePtrLocked()
					if err != nil || biasBufs[i].shape.DType != dt {
						allOK = false
						break
					}
					mo.BiasPtrs[i] = uint64(bp)
				}
				offset += spec.MemberDims[i]
			}
			if allOK {
				handled, err := e.tryExecGGMLRepackedMultiSplitKInContext(
					spec.GGMLType, mergedW.storage.repackFmt, xBuf, mergedW, mo,
					uint64(M), uint64(K), uint64(spec.TotalOut), uint64(spec.WBytesPerRow),
					outDT, xQ8Cached, deviceNum, stream,
				)
				if err != nil {
					return err
				}
				if handled {
					return nil
				}
			}
		}
	}

	useBF16Merged := spec.IsGGML && !spec.HasBias && dt == dtypes.Float32 && M >= 32 &&
		spec.TotalOut%8 == 0 && e.backend.cfg.tf32 && e.backend.devCtx.Info().SupportsNativeBF16()
	if useBF16Merged {
		for _, d := range spec.MemberDims {
			if d%8 != 0 {
				useBF16Merged = false
				break
			}
		}
	}
	if useBF16Merged {
		for i := range count {
			outPtr, err := outBufs[i].devicePtrLocked()
			if err != nil {
				return err
			}
			if uint64(outPtr)%16 != 0 {
				useBF16Merged = false
				break
			}
		}
	}
	mergedDT := dt
	if useBF16Merged {
		mergedDT = dtypes.BFloat16
	}
	mergedShape := shapes.Make(mergedDT, M, spec.TotalOut)
	mergedBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, mergedShape, stream)
	if err != nil {
		return err
	}
	defer func() { _ = mergedBuf.finalizeOnStreamInContextLocked(stream) }()

	// mergedW is always DenseLayoutOutputsInput ([totalOut, K] or GGML [totalOut, wBytesPerRow]).
	if spec.IsGGML {
		if err := e.execMergedGGMLGemmInContext(spec.GGMLType, spec.QuantizedMatmul, xBuf, mergedW, mergedBuf, K, spec.TotalOut, deviceNum, stream); err != nil {
			return err
		}
	} else {
		if err := e.execFloatGemmInContext(xBuf, mergedW, mergedBuf, M, spec.TotalOut, K, false, true, deviceNum, stream); err != nil {
			return err
		}
	}

	mergedPtr, err := mergedBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	var splitSpec ptx.SplitMultiSpec
	splitSpec.NumRows = uint64(M)
	splitSpec.TotalOut = uint64(spec.TotalOut)
	splitSpec.Count = uint32(count)

	elemBytes := dt.Size()
	canVec16 := !spec.HasBias && uint64(mergedPtr)%16 == 0 && (spec.TotalOut*elemBytes)%16 == 0
	offset := 0
	for i := range count {
		outPtr, err := outBufs[i].devicePtrLocked()
		if err != nil {
			return err
		}
		splitSpec.OutPtrs[i] = uint64(outPtr)
		splitSpec.Offsets[i] = uint64(offset)
		splitSpec.Dims[i] = uint64(spec.MemberDims[i])
		if spec.HasBias && biasBufs[i] != nil {
			bPtr, err := biasBufs[i].devicePtrLocked()
			if err != nil {
				return err
			}
			splitSpec.BiasPtrs[i] = uint64(bPtr)
		}
		if uint64(outPtr)%16 != 0 || (spec.MemberDims[i]*elemBytes)%16 != 0 {
			canVec16 = false
		}
		offset += spec.MemberDims[i]
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)

	var kname string
	var totalWork uint64
	if useBF16Merged && uint64(mergedPtr)%16 == 0 {
		splitSpec.TotalOut /= 8
		for i := range count {
			splitSpec.Offsets[i] /= 8
			splitSpec.Dims[i] /= 8
		}
		kname = "fused_split_multi_bf16_to_f32_vec8"
		totalWork = uint64(M) * splitSpec.TotalOut
	} else if canVec16 {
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
		totalWork = uint64(M) * uint64(spec.TotalOut)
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

func (e *Executable) execMergedGGMLGemmInContext(
	ggmlType compute.GGMLQuantType,
	quantizedMatmul bool,
	xBuf, mergedW, mergedOut *Buffer,
	K, totalOut int,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	synthNode := &irNode{
		opType: compute.OpTypeFusedQuantizedDense,
		shape:  mergedOut.shape,
		data: fusedQuantizedDenseParams{
			info: shapeinference.QuantizedDenseInfo{
				K: K,
				N: totalOut,
			},
			wScheme:         compute.QuantGGML,
			wGGMLType:       ggmlType,
			quantizedMatmul: quantizedMatmul,
			weightLayout:    compute.DenseLayoutOutputsInput,
			wScaleIdx:       -1,
			wZPIdx:          -1,
			xScaleIdx:       -1,
			xZPIdx:          -1,
			biasIdx:         -1,
			colScaleIdx:     -1,
			residualIdx:     -1,
			outScaleIdx:     -1,
			outZPIdx:        -1,
		},
	}
	return e.execFusedQuantizedDenseInContext(synthNode, []*Buffer{xBuf, mergedW}, nil, false, mergedOut, nil, nil, false, nil, nil, nil, deviceNum, stream)
}

func makeDenseOutShape(xShape shapes.Shape, outDim int) shapes.Shape {
	dims := slices.Clone(xShape.Dimensions)
	dims[len(dims)-1] = outDim
	return shapes.Make(xShape.DType, dims...)
}
