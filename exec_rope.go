// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"runtime"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

// buildRoPESpec constructs a collapsed, leading-broadcast-stripped RoPESpec for the
// concrete runtime shapes of x and cos/sin.
func buildRoPESpec(xShape, cosShape shapes.Shape, p fusedRoPEParams) (ptx.RoPESpec, error) {
	var spec ptx.RoPESpec
	xRank := xShape.Rank()
	outerRank := xRank - 1
	if outerRank > ptx.MaxBroadcastRank {
		return spec, errors.Errorf("backend %q: FusedRoPE outer rank %d exceeds max %d", BackendName, outerRank, ptx.MaxBroadcastRank)
	}

	headDim := xShape.Dimensions[xRank-1]
	cosRank := cosShape.Rank()
	rotaryHalfDim := cosShape.Dimensions[cosRank-1]

	// Validate concrete runtime dimensions (especially important for dynamic shapes).
	if p.dimStart+2*rotaryHalfDim > headDim {
		return spec, errors.Errorf("backend %q: FusedRoPE dimStart(%d)+2*rotaryHalfDim(%d) exceeds headDim(%d)",
			BackendName, p.dimStart, rotaryHalfDim, headDim)
	}

	// Build expanded cos outer dimensions aligned to x's outer axes [0..outerRank-1].
	var cosOuter [ptx.MaxBroadcastRank]int
	for i := range outerRank {
		cosOuter[i] = 1
	}
	switch cosRank {
	case 2:
		if cosShape.Dimensions[0] != 1 && cosShape.Dimensions[0] != xShape.Dimensions[p.seqAxis] {
			return spec, errors.Errorf("backend %q: FusedRoPE cos seqLen=%d does not match x seqLen=%d",
				BackendName, cosShape.Dimensions[0], xShape.Dimensions[p.seqAxis])
		}
		cosOuter[p.seqAxis] = cosShape.Dimensions[0]
	case xRank:
		for i := range outerRank {
			cd := cosShape.Dimensions[i]
			if cd != 1 && cd != xShape.Dimensions[i] {
				return spec, errors.Errorf("backend %q: FusedRoPE cos dim[%d]=%d does not match x dim[%d]=%d",
					BackendName, i, cd, i, xShape.Dimensions[i])
			}
			cosOuter[i] = cd
		}
	default:
		// (seqAxis+2)D: [b_0, ..., b_{seqAxis-1}, seqLen, rotaryHalfDim]
		for i := 0; i <= p.seqAxis; i++ {
			cd := cosShape.Dimensions[i]
			if cd != 1 && cd != xShape.Dimensions[i] {
				return spec, errors.Errorf("backend %q: FusedRoPE cos dim[%d]=%d does not match x dim[%d]=%d",
					BackendName, i, cd, i, xShape.Dimensions[i])
			}
			cosOuter[i] = cd
		}
	}

	// Compute cos row strides (in units of rotaryHalfDim) and totalRows.
	var dims [ptx.MaxBroadcastRank]uint64
	var strides [ptx.MaxBroadcastRank]uint64
	totalRows := uint64(1)
	cosStride := uint64(1)
	for i := outerRank - 1; i >= 0; i-- {
		d := uint64(xShape.Dimensions[i])
		dims[i] = d
		totalRows *= d
		if cosOuter[i] > 1 {
			strides[i] = cosStride
		}
		cosStride *= uint64(cosOuter[i])
	}

	// Collapse adjacent outer axes and drop size-1 axes to minimize integer divs in the kernel.
	n := 0
	for i := range outerRank {
		if dims[i] == 1 {
			continue
		}
		if n > 0 {
			prevStride := strides[n-1]
			curStride := strides[i]
			if (prevStride == 0 && curStride == 0) || (prevStride == curStride*dims[i]) {
				dims[n-1] *= dims[i]
				strides[n-1] = curStride
				continue
			}
		}
		dims[n] = dims[i]
		strides[n] = strides[i]
		n++
	}

	// Strip leading broadcast axes (stride == 0): their coordinate is multiplied by 0
	// and never affects the inner modulo/div decomposition of remaining axes.
	start := 0
	for start < n && strides[start] == 0 {
		start++
	}
	collapsedRank := n - start
	for i := range collapsedRank {
		spec.OuterDims[i] = dims[start+i]
		spec.CosRowStrides[i] = strides[start+i]
	}

	spec.TotalRows = totalRows
	spec.HeadDim = uint64(headDim)
	spec.DimStart = uint64(p.dimStart)
	spec.RotaryHalfDim = uint64(rotaryHalfDim)
	spec.OuterRank = uint32(collapsedRank)
	if p.interleaved {
		spec.Interleaved = 1
	}
	if p.inverse {
		spec.Inverse = 1
	}
	if cosShape.DType == dtypes.Float32 && (xShape.DType == dtypes.Float16 || xShape.DType == dtypes.BFloat16) {
		spec.CosIsF32 = 1
	}
	return spec, nil
}

func (e *Executable) execFusedRoPEInContext(
	node *irNode,
	xBuf, cosBuf, sinBuf, outBuf *Buffer,
	stream driver.Stream,
) error {
	if outBuf.shape.IsZeroSize() {
		return nil
	}
	if !cosBuf.shape.Equal(sinBuf.shape) {
		return errors.Errorf("backend %q: FusedRoPE runtime cos shape %s != sin shape %s", BackendName, cosBuf.shape, sinBuf.shape)
	}
	p := node.data.(fusedRoPEParams)
	spec, err := buildRoPESpec(xBuf.shape, cosBuf.shape, p)
	if err != nil {
		return err
	}

	xPtr, err := xBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	cosPtr, err := cosBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	sinPtr, err := sinBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := outBuf.devicePtrLocked()
	if err != nil {
		return err
	}

	dt := xBuf.shape.DType
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)

	// Fast 128-bit vectorized path for full split-half RoPE (Gemma, Llama, Qwen, Mistral, etc.).
	aligned16 := uint64(xPtr)%16 == 0 && uint64(outPtr)%16 == 0 && uint64(cosPtr)%16 == 0 && uint64(sinPtr)%16 == 0
	if !p.interleaved && spec.DimStart == 0 && 2*spec.RotaryHalfDim == spec.HeadDim && aligned16 {
		var kname string
		var vecElems uint64
		switch dt {
		case dtypes.Float32:
			if spec.RotaryHalfDim%4 == 0 {
				kname = "fused_rope_vec4_f32"
				vecElems = 4
			}
		case dtypes.Float16:
			if spec.RotaryHalfDim%8 == 0 {
				kname = "fused_rope_vec8_f16"
				vecElems = 8
			}
		case dtypes.BFloat16:
			if spec.RotaryHalfDim%8 == 0 {
				kname = "fused_rope_vec8_bf16"
				vecElems = 8
			}
		}
		if kname != "" {
			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
			if err != nil {
				return err
			}
			totalWork := spec.TotalRows * (spec.RotaryHalfDim / vecElems)
			ka.PushUint64(uint64(xPtr))
			ka.PushUint64(uint64(cosPtr))
			ka.PushUint64(uint64(sinPtr))
			ka.PushUint64(uint64(outPtr))
			arena.PushValue(ka, spec)
			grid := ptx.Grid1D(totalWork, ptx.DefaultBlockSize)
			err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return err
		}
	}

	// General fallback kernel (interleaved, partial RoPE / dimStart, Float64, unaligned or odd halfDim).
	suffix, ok := ptx.DTypeSuffix(dt)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedRoPE unsupported dtype %s", BackendName, dt)
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_rope_"+suffix)
	if err != nil {
		return err
	}
	workPerRow := spec.HeadDim - spec.RotaryHalfDim
	totalWork := spec.TotalRows * workPerRow
	ka.PushUint64(uint64(xPtr))
	ka.PushUint64(uint64(cosPtr))
	ka.PushUint64(uint64(sinPtr))
	ka.PushUint64(uint64(outPtr))
	arena.PushValue(ka, spec)
	grid := ptx.Grid1D(totalWork, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func qkvLayoutStrides(h, s, d uint64, isBHSD bool) (batchStride, headStride, seqStride uint64) {
	if isBHSD {
		return h * s * d, s * d, d
	}
	return s * h * d, d, h * d
}

func (e *Executable) execFusedQKVPrepInContext(
	spec fusedQKVPrepSpec,
	qInBuf, kInBuf, vInBuf, qGammaBuf, kGammaBuf, cosBuf, sinBuf, posBuf *Buffer,
	posBufs []*Buffer,
	qOutBuf, kOutBuf, vOutBuf *Buffer,
	kCacheCopySrc, vCacheCopySrc *Buffer,
	stream driver.Stream,
) error {
	if kCacheCopySrc != nil {
		if err := e.execCopyBytesInContext(kCacheCopySrc, kOutBuf, stream); err != nil {
			return err
		}
	}
	if vCacheCopySrc != nil {
		if err := e.execCopyBytesInContext(vCacheCopySrc, vOutBuf, stream); err != nil {
			return err
		}
	}
	hasQ := qOutBuf != nil && qInBuf != nil
	hasK := kOutBuf != nil && kInBuf != nil
	if !hasQ && !hasK {
		return nil
	}
	if hasQ && qOutBuf.shape.IsZeroSize() {
		return nil
	}
	if hasK && kInBuf.shape.IsZeroSize() {
		return nil
	}

	outIsBHSD := spec.SeqAxis == 2
	headAxis := 3 - spec.SeqAxis
	var batchSize, seqLen, numQHeads, headDim, numKVHeads, kvCap uint64
	var dt dtypes.DType
	if hasQ {
		dt = qOutBuf.shape.DType
		batchSize = uint64(qOutBuf.shape.Dimensions[0])
		seqLen = uint64(qOutBuf.shape.Dimensions[spec.SeqAxis])
		numQHeads = uint64(qOutBuf.shape.Dimensions[headAxis])
		headDim = uint64(qOutBuf.shape.Dimensions[3])
		if hasK {
			numKVHeads = uint64(kOutBuf.shape.Dimensions[headAxis])
		}
	} else {
		dt = kOutBuf.shape.DType
		batchSize = uint64(kOutBuf.shape.Dimensions[0])
		numKVHeads = uint64(kOutBuf.shape.Dimensions[headAxis])
		headDim = uint64(kOutBuf.shape.Dimensions[3])
		if spec.HasKCache {
			denom := batchSize * numKVHeads * headDim
			if denom > 0 {
				seqLen = uint64(kInBuf.shape.Size()) / denom
			}
		} else {
			seqLen = uint64(kOutBuf.shape.Dimensions[spec.SeqAxis])
		}
	}
	if spec.HasKCache {
		kvCap = uint64(kOutBuf.shape.Dimensions[spec.SeqAxis])
		if len(posBufs) == 0 && seqLen > kvCap {
			return errors.Errorf("backend %q: FusedQKVPrep runtime seqLen %d exceeds KV cache capacity %d", BackendName, seqLen, kvCap)
		}
		if len(posBufs) > 0 && uint64(len(posBufs)) != seqLen {
			return errors.Errorf("backend %q: FusedQKVPrep scatter pos count %d != seqLen %d", BackendName, len(posBufs), seqLen)
		}
	}

	var halfDim, cosBatchStride, cosSeqStride uint64
	if cosBuf != nil {
		cosRank := cosBuf.shape.Rank()
		halfDim = uint64(cosBuf.shape.Dimensions[cosRank-1])
		switch cosRank {
		case 2:
			if cosBuf.shape.Dimensions[0] > 1 {
				cosSeqStride = 1
			}
		case 3:
			sDim := cosBuf.shape.Dimensions[1]
			if sDim > 1 {
				cosSeqStride = 1
			}
			if cosBuf.shape.Dimensions[0] > 1 {
				cosBatchStride = uint64(sDim)
			}
		case 4:
			sDim := cosBuf.shape.Dimensions[spec.SeqAxis]
			if sDim > 1 {
				cosSeqStride = 1
			}
			if cosBuf.shape.Dimensions[0] > 1 {
				cosBatchStride = uint64(sDim)
			}
		default:
			return errors.Errorf("backend %q: FusedQKVPrep unsupported cos rank %d", BackendName, cosRank)
		}
	}

	var flags uint32
	if spec.HasQNorm {
		flags |= ptx.QKVPrepFlagHasQNorm
	}
	if spec.HasQGamma {
		flags |= ptx.QKVPrepFlagHasQGamma
	}
	if spec.HasKNorm {
		flags |= ptx.QKVPrepFlagHasKNorm
	}
	if spec.HasKGamma {
		flags |= ptx.QKVPrepFlagHasKGamma
	}
	if spec.HasVNorm {
		flags |= ptx.QKVPrepFlagHasVNorm
	}
	if spec.HasKCache {
		flags |= ptx.QKVPrepFlagHasKCache
	}
	if spec.HasVCache {
		flags |= ptx.QKVPrepFlagHasVCache
	}
	if cosBuf != nil && cosBuf.shape.DType == dtypes.Float32 && (dt == dtypes.Float16 || dt == dtypes.BFloat16) {
		flags |= ptx.QKVPrepFlagCosIsF32
	}
	if qGammaBuf != nil && qGammaBuf.shape.DType == dtypes.Float32 && (dt == dtypes.Float16 || dt == dtypes.BFloat16) {
		flags |= ptx.QKVPrepFlagQGammaIsF32
	}
	if kGammaBuf != nil && kGammaBuf.shape.DType == dtypes.Float32 && (dt == dtypes.Float16 || dt == dtypes.BFloat16) {
		flags |= ptx.QKVPrepFlagKGammaIsF32
	}
	if spec.Interleaved {
		flags |= ptx.QKVPrepFlagInterleaved
	}

	var posDType uint32
	isScatter := len(posBufs) > 0
	if spec.HasKCache {
		var pDT dtypes.DType
		if isScatter {
			pDT = posBufs[0].shape.DType
		} else {
			pDT = posBuf.shape.DType
		}
		var ok bool
		posDType, ok = ptx.DTypeCode(pDT)
		if !ok {
			return errors.Errorf("backend %q: FusedQKVPrep unsupported pos dtype %s", BackendName, pDT)
		}
	}

	qInBS, qInHS, qInSS := qkvLayoutStrides(numQHeads, seqLen, headDim, spec.QInIsBHSD)
	qOutBS, qOutHS, qOutSS := qkvLayoutStrides(numQHeads, seqLen, headDim, outIsBHSD)
	kInBS, kInHS, kInSS := qkvLayoutStrides(numKVHeads, seqLen, headDim, spec.KInIsBHSD)
	kOutSeq := seqLen
	if spec.HasKCache {
		kOutSeq = kvCap
	}
	kOutBS, kOutHS, kOutSS := qkvLayoutStrides(numKVHeads, kOutSeq, headDim, outIsBHSD)
	var vInBS, vInHS, vInSS uint64
	if spec.HasVCache {
		vInBS, vInHS, vInSS = qkvLayoutStrides(numKVHeads, seqLen, headDim, spec.VInIsBHSD)
	}

	kSpec := ptx.QKVPrepSpec{
		BatchSize:       batchSize,
		SeqLen:          seqLen,
		NumQHeads:       numQHeads,
		NumKVHeads:      numKVHeads,
		HeadDim:         headDim,
		RotaryHalfDim:   halfDim,
		KVCap:           kvCap,
		QInBatchStride:  qInBS,
		QInHeadStride:   qInHS,
		QInSeqStride:    qInSS,
		QOutBatchStride: qOutBS,
		QOutHeadStride:  qOutHS,
		QOutSeqStride:   qOutSS,
		KInBatchStride:  kInBS,
		KInHeadStride:   kInHS,
		KInSeqStride:    kInSS,
		KOutBatchStride: kOutBS,
		KOutHeadStride:  kOutHS,
		KOutSeqStride:   kOutSS,
		VInBatchStride:  vInBS,
		VInHeadStride:   vInHS,
		VInSeqStride:    vInSS,
		CosBatchStride:  cosBatchStride,
		CosSeqStride:    cosSeqStride,
		QEps:            spec.QEps,
		QGammaOffset:    spec.QGammaOff,
		KEps:            spec.KEps,
		KGammaOffset:    spec.KGammaOff,
		Flags:           flags,
		PosDType:        posDType,
		VEps:            spec.VEps,
	}

	optPtr := func(b *Buffer) (driver.DevicePtr, error) {
		if b == nil {
			return 0, nil
		}
		return b.devicePtrLocked()
	}
	qInPtr, err := optPtr(qInBuf)
	if err != nil {
		return err
	}
	kInPtr, err := optPtr(kInBuf)
	if err != nil {
		return err
	}
	vInPtr, err := optPtr(vInBuf)
	if err != nil {
		return err
	}
	qGammaPtr, err := optPtr(qGammaBuf)
	if err != nil {
		return err
	}
	kGammaPtr, err := optPtr(kGammaBuf)
	if err != nil {
		return err
	}
	cosPtr, err := optPtr(cosBuf)
	if err != nil {
		return err
	}
	sinPtr, err := optPtr(sinBuf)
	if err != nil {
		return err
	}
	posPtr, err := optPtr(posBuf)
	if err != nil {
		return err
	}
	var scatterPos ptx.QKVPrepScatterPos
	if isScatter {
		for i, pb := range posBufs {
			pp, pErr := pb.devicePtrLocked()
			if pErr != nil {
				return pErr
			}
			scatterPos.Ptrs[i] = uint64(pp)
		}
	}
	qOutPtr, err := optPtr(qOutBuf)
	if err != nil {
		return err
	}
	kOutPtr, err := optPtr(kOutBuf)
	if err != nil {
		return err
	}
	vOutPtr, err := optPtr(vOutBuf)
	if err != nil {
		return err
	}

	suffix, ok := ptx.DTypeSuffix(dt)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedQKVPrep unsupported dtype %s", BackendName, dt)
	}
	useD512 := headDim > 256 || halfDim > 128
	kname := "fused_qkv_prep_" + suffix
	if isScatter && useD512 {
		kname = "fused_qkv_prep_scatter_d512_" + suffix
	} else if isScatter {
		kname = "fused_qkv_prep_scatter_" + suffix
	} else if useD512 {
		kname = "fused_qkv_prep_d512_" + suffix
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
	if err != nil {
		return err
	}

	rowsQ := batchSize * numQHeads * seqLen
	rowsK := batchSize * numKVHeads * seqLen
	rowsV := uint64(0)
	if spec.HasVCache {
		rowsV = rowsK
	}
	totalWarps := rowsQ + rowsK + rowsV
	if totalWarps == 0 {
		return nil
	}
	grid := uint32((totalWarps + 3) / 4)

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(qInPtr))
	ka.PushUint64(uint64(kInPtr))
	ka.PushUint64(uint64(vInPtr))
	ka.PushUint64(uint64(qGammaPtr))
	ka.PushUint64(uint64(kGammaPtr))
	ka.PushUint64(uint64(cosPtr))
	ka.PushUint64(uint64(sinPtr))
	if isScatter {
		arena.PushValue(ka, scatterPos)
	} else {
		ka.PushUint64(uint64(posPtr))
	}
	ka.PushUint64(uint64(qOutPtr))
	ka.PushUint64(uint64(kOutPtr))
	ka.PushUint64(uint64(vOutPtr))
	arena.PushValue(ka, kSpec)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}
