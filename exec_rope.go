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
