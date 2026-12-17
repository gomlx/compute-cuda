// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"runtime"
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/passes"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

func isReduceOp(op compute.OpType) bool {
	return passes.IsReduceOp(op)
}

func reduceOpCode(op compute.OpType) (uint32, bool) {
	return passes.ReduceOpCode(op)
}

// buildCollapsedReduceSpec builds a collapsed ptx.ReduceSpec (skipping size-1 axes and merging
// adjacent contiguous kept/reduced axes so OutRank/RedRank collapse to 1 whenever possible).
// Supports arbitrary input ranks as long as the collapsed kept/reduced ranks fit in ptx.MaxBroadcastRank.
func buildCollapsedReduceSpec(inShape shapes.Shape, axes []int) (ptx.ReduceSpec, error) {
	var inStridesBuf [ptx.MaxBroadcastRank]uint64
	inStrides := ptx.RowMajorStridesSlice(inShape.Dimensions, &inStridesBuf)
	var spec ptx.ReduceSpec
	spec.RedSize = 1
	outPos := 0
	redPos := 0
	for d := range inShape.Rank() {
		dim := uint64(inShape.Dimensions[d])
		if slices.Contains(axes, d) {
			spec.RedSize *= dim
			if dim == 1 {
				continue
			}
			st := inStrides[d]
			if redPos > 0 && spec.RedInStrides[redPos-1] == dim*st {
				spec.RedDims[redPos-1] *= dim
				spec.RedInStrides[redPos-1] = st
			} else {
				if redPos >= ptx.MaxBroadcastRank {
					return ptx.ReduceSpec{}, errors.Errorf("backend %q: Reduce collapsed reduced rank exceeds max %d (input rank %d)",
						BackendName, ptx.MaxBroadcastRank, inShape.Rank())
				}
				spec.RedDims[redPos] = dim
				spec.RedInStrides[redPos] = st
				redPos++
			}
		} else {
			if dim == 1 {
				continue
			}
			st := inStrides[d]
			if outPos > 0 && spec.OutInStrides[outPos-1] == dim*st {
				spec.OutDims[outPos-1] *= dim
				spec.OutInStrides[outPos-1] = st
			} else {
				if outPos >= ptx.MaxBroadcastRank {
					return ptx.ReduceSpec{}, errors.Errorf("backend %q: Reduce collapsed output rank exceeds max %d (input rank %d)",
						BackendName, ptx.MaxBroadcastRank, inShape.Rank())
				}
				spec.OutDims[outPos] = dim
				spec.OutInStrides[outPos] = st
				outPos++
			}
		}
	}
	spec.OutRank = uint32(outPos)
	spec.RedRank = uint32(redPos)
	return spec, nil
}

func (e *Executable) execReduceInContext(node *irNode, in, out *Buffer, stream driver.Stream) error {
	outSize := uint64(out.shape.Size())
	if outSize == 0 {
		return nil
	}
	if in.shape.IsScalar() {
		return e.execCopyBytesInContext(in, out, stream)
	}
	opCode, ok := reduceOpCode(node.opType)
	if !ok {
		return errors.Errorf("backend %q: unexpected reduce op %s", BackendName, node.opType)
	}
	suffix, ok := ptx.DTypeSuffix(out.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: %s unsupported dtype %s", BackendName, node.opType, out.shape.DType)
	}

	inPtr, err := in.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}

	p := node.data.(reduceParams)
	axes := p.Axes

	// Direct 2D block-collaborative middle-axis float ReduceSum with fused PostScale
	// (e.g. Global AveragePool ReduceSum(in[B, H, W, C], axes=[1, 2]) / (H*W)),
	// handling all batch sizes B >= 1 and channel counts C >= 1 identically.
	if p.HasPostScale {
		dt := out.shape.DType
		inDims := in.shape.Dimensions
		B := uint32(inDims[0])
		C := uint32(inDims[len(inDims)-1])
		redN := uint32(in.shape.Size() / (inDims[0] * inDims[len(inDims)-1]))
		rwSpec := ptx.ReduceWindow2DNHWCSpec{
			Batch:     B,
			Channels:  C,
			InH:       1,
			InW:       redN,
			OutH:      1,
			OutW:      1,
			WinH:      1,
			WinW:      redN,
			StrideH:   1,
			StrideW:   1,
			WinDilH:   1,
			WinDilW:   1,
			Op:        opCode,
			PostScale: p.PostScale,
		}
		kname := "reduce_window_2d_nhwc_global_" + suffix
		cCount := uint64(C)
		if uint64(inPtr)%16 == 0 && uint64(outPtr)%16 == 0 {
			if dt == dtypes.Float32 && C%4 == 0 {
				kname = "reduce_window_2d_nhwc_global_vec4_f32"
				cCount = uint64(C / 4)
			} else if dt == dtypes.Float16 && C%8 == 0 {
				kname = "reduce_window_2d_nhwc_global_vec8_f16"
				cCount = uint64(C / 8)
			} else if dt == dtypes.BFloat16 && C%8 == 0 {
				kname = "reduce_window_2d_nhwc_global_vec8_bf16"
				cCount = uint64(C / 8)
			}
		}
		fnGlob, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, kname)
		if err != nil {
			return err
		}
		gridX := uint32((cCount + 7) / 8)
		gridY := B
		if gridY > 65535 {
			gridY = 65535
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(inPtr))
		ka.PushUint64(uint64(outPtr))
		arena.PushValue(ka, rwSpec)
		err = e.backend.api.LaunchKernel(fnGlob, gridX, gridY, 1, 8, 32, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	// Fast paths for Float32 ReduceSum:
	//  1. Full reduction (outSize == 1, redSize >= 1024): multi-block float4 + atomicAdd.
	//  2. Contiguous leading-axis reduction (in[R, C] -> out[C], R >= 64, e.g., Conv/Dense dBias):
	//     coalesced 2D tiled multi-block reduction across all SMs.
	if node.opType == compute.OpTypeReduceSum && out.shape.DType == dtypes.Float32 {
		inSize := uint64(in.shape.Size())
		if outSize == 1 && inSize >= 1024 {
			if err := e.backend.api.MemsetD8Async(outPtr, 0, 4, stream); err != nil {
				return err
			}
			fnAll, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleReduce, "reduce_sum_all_f32")
			if err != nil {
				return err
			}
			gridX := uint32(min(uint64(256), (inSize+1023)/1024))
			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			ka.PushUint64(uint64(inPtr))
			ka.PushUint64(uint64(outPtr))
			ka.PushUint64(inSize)
			err = e.backend.api.LaunchKernel(fnAll, gridX, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return err
		}
		// Check if reduced axes are contiguous leading axes 0..k-1 (ignoring size-1 axes).
		isLeading := len(axes) > 0 && len(axes) < in.shape.Rank()
		if isLeading {
			seenKept := false
			for d := range in.shape.Rank() {
				if in.shape.Dimensions[d] == 1 {
					continue
				}
				if slices.Contains(axes, d) {
					if seenKept {
						isLeading = false
						break
					}
				} else {
					seenKept = true
				}
			}
		}
		if isLeading {
			R := inSize / outSize
			C := outSize
			if R >= 64 || (R >= 16 && C >= 32) {
				gridX := uint32((C + 31) / 32)
				gridY := uint32(1)
				if R >= 512 {
					gridY = uint32(min(uint64(256), max(uint64(1), (R+127)/128)))
				}
				if gridY > 1 {
					if err := e.backend.api.MemsetD8Async(outPtr, 0, uintptr(C*4), stream); err != nil {
						return err
					}
				}
				fnLead, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleReduce, "reduce_sum_leading_f32")
				if err != nil {
					return err
				}
				ka := arena.GetKernelArgs()
				defer arena.PutKernelArgs(ka)
				ka.PushUint64(uint64(inPtr))
				ka.PushUint64(uint64(outPtr))
				ka.PushUint64(R)
				ka.PushUint64(C)
				err = e.backend.api.LaunchKernel(fnLead, gridX, gridY, 1, 32, 8, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				return err
			}
		}
	}

	// Two-stage deterministic 128-bit vectorized multi-block full-tensor reduction for
	// ReduceMax, ReduceMin, ReduceProduct (all floats) and ReduceSum (F64/F16/BF16).
	// Saturates all SMs instead of scanning millions of elements with a single block.
	if outSize == 1 && opCode <= 3 {
		inSize := uint64(in.shape.Size())
		dt := out.shape.DType
		if inSize >= 2048 && (dt == dtypes.Float32 || dt == dtypes.Float64 || dt == dtypes.Float16 || dt == dtypes.BFloat16) {
			numBlocks := min(uint64(256), (inSize+1023)/1024)
			partDT := dtypes.Float32
			if dt == dtypes.Float64 {
				partDT = dtypes.Float64
			}
			partBuf, err := e.backend.newExecBufferOnStreamInContextLocked(out.deviceNum, shapes.Make(partDT, int(numBlocks)), stream)
			if err != nil {
				return err
			}
			defer func() { _ = partBuf.finalizeOnStreamInContextLocked(stream) }()
			partPtr, err := partBuf.devicePtrLocked()
			if err != nil {
				return err
			}
			fn1, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleReduce, "reduce_all_stage1_"+suffix)
			if err != nil {
				return err
			}
			fn2, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleReduce, "reduce_all_stage2_"+suffix)
			if err != nil {
				return err
			}
			ka1 := arena.GetKernelArgs()
			ka1.PushUint64(uint64(inPtr))
			ka1.PushUint64(uint64(partPtr))
			ka1.PushUint64(inSize)
			ka1.PushUint32(opCode)
			err = e.backend.api.LaunchKernel(fn1, uint32(numBlocks), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka1.ParamsPtr())
			runtime.KeepAlive(ka1)
			arena.PutKernelArgs(ka1)
			if err != nil {
				return err
			}
			ka2 := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka2)
			ka2.PushUint64(uint64(partPtr))
			ka2.PushUint64(uint64(outPtr))
			ka2.PushUint32(uint32(numBlocks))
			ka2.PushUint32(opCode)
			err = e.backend.api.LaunchKernel(fn2, 1, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka2.ParamsPtr())
			runtime.KeepAlive(ka2)
			return err
		}
	}

	spec, err := buildCollapsedReduceSpec(in.shape, axes)
	if err != nil {
		return err
	}

	isTrailingContig := spec.RedRank == 1 && spec.RedInStrides[0] == 1
	dt := out.shape.DType

	// Fast 2D block-collaborative middle-axis float reduction [B, Red, C] -> [B, C]
	// (e.g. NHWC GlobalAvgPool ReduceSum/Max over spatial axes [1, 2]): reuses the 128-bit
	// coalesced reduce_window_2d_nhwc_global_* kernels (32 spatial workers per channel vector).
	if opCode <= 3 && spec.RedRank == 1 && spec.OutRank == 2 &&
		spec.OutInStrides[1] == 1 && spec.RedInStrides[0] == spec.OutDims[1] &&
		spec.OutInStrides[0] == spec.RedDims[0]*spec.OutDims[1] &&
		spec.RedDims[0] >= 16 && spec.RedDims[0] <= 0xFFFFFFFF &&
		spec.OutDims[0] <= 0xFFFFFFFF && spec.OutDims[1] <= 0xFFFFFFFF &&
		(dt == dtypes.Float32 || dt == dtypes.Float64 || dt == dtypes.Float16 || dt == dtypes.BFloat16) {
		B := uint32(spec.OutDims[0])
		C := uint32(spec.OutDims[1])
		redN := uint32(spec.RedDims[0])
		rwSpec := ptx.ReduceWindow2DNHWCSpec{
			Batch:     B,
			Channels:  C,
			InH:       1,
			InW:       redN,
			OutH:      1,
			OutW:      1,
			WinH:      1,
			WinW:      redN,
			StrideH:   1,
			StrideW:   1,
			WinDilH:   1,
			WinDilW:   1,
			Op:        opCode,
			PostScale: 1.0,
		}
		kname := "reduce_window_2d_nhwc_global_" + suffix
		cCount := uint64(C)
		if uint64(inPtr)%16 == 0 && uint64(outPtr)%16 == 0 {
			if dt == dtypes.Float32 && C%4 == 0 {
				kname = "reduce_window_2d_nhwc_global_vec4_f32"
				cCount = uint64(C / 4)
			} else if dt == dtypes.Float16 && C%8 == 0 {
				kname = "reduce_window_2d_nhwc_global_vec8_f16"
				cCount = uint64(C / 8)
			} else if dt == dtypes.BFloat16 && C%8 == 0 {
				kname = "reduce_window_2d_nhwc_global_vec8_bf16"
				cCount = uint64(C / 8)
			}
		}
		fnGlob, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvPoolBN, kname)
		if err != nil {
			return err
		}
		gridX := uint32((cCount + 7) / 8)
		gridY := B
		if gridY > 65535 {
			gridY = 65535
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(inPtr))
		ka.PushUint64(uint64(outPtr))
		arena.PushValue(ka, rwSpec)
		err = e.backend.api.LaunchKernel(fnGlob, gridX, gridY, 1, 8, 32, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}
	hasSmall := dt == dtypes.Float32 || dt == dtypes.Float64 || dt == dtypes.Float16 || dt == dtypes.BFloat16
	hasWarp := dt == dtypes.Float32 || dt == dtypes.Float16 || dt == dtypes.BFloat16

	kernelName := "reduce_" + suffix
	gridX := uint32(outSize)
	if hasSmall && ((isTrailingContig && spec.RedSize <= 8 && outSize >= 32) || (!isTrailingContig && spec.RedSize <= 64 && outSize >= 32)) {
		kernelName = "reduce_small_" + suffix
		gridX = ptx.Grid1D(outSize, ptx.DefaultBlockSize)
	} else if hasWarp && isTrailingContig && spec.RedSize > 8 && spec.RedSize <= 512 && outSize >= 8 {
		kernelName = "reduce_warp_" + suffix
		gridX = ptx.Grid1D(outSize, 8)
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleReduce, kernelName)
	if err != nil {
		return err
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(outSize)
	ka.PushUint32(opCode)
	arena.PushValue(ka, spec)

	err = e.backend.api.LaunchKernel(fn, gridX, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execArgMinMaxInContext(node *irNode, in, out *Buffer, stream driver.Stream) error {
	numSlices := uint64(out.shape.Size())
	if numSlices == 0 {
		return nil
	}
	p := node.data.(argMinMaxParams)
	axisDim := uint64(in.shape.Dimensions[p.axis])
	if axisDim == 0 {
		return nil
	}
	innerStride := ptx.InnerStride(in.shape.Dimensions, p.axis)

	suffix, ok := ptx.DTypeSuffix(in.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: ArgMinMax unsupported input dtype %s", BackendName, in.shape.DType)
	}
	outDT, ok := ptx.DTypeCode(out.shape.DType)
	if !ok {
		return errors.Errorf("backend %q: ArgMinMax unsupported output dtype %s", BackendName, out.shape.DType)
	}

	inPtr, err := in.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}

	var isMin uint32
	if p.isMin {
		isMin = 1
	}

	// Two-stage multi-block vectorized ArgMinMax for large contiguous trailing-axis float
	// reductions (e.g., LLM greedy sampling over vocab_size = 32K–256K), saturating all SMs
	// instead of scanning the entire vocabulary with a single 256-thread block.
	inDT := in.shape.DType
	if innerStride == 1 && axisDim >= 8192 && numSlices <= 64 &&
		(inDT == dtypes.Float32 || inDT == dtypes.Float16 || inDT == dtypes.BFloat16 || inDT == dtypes.Float64) {
		numSplits := min(uint64(128), (axisDim+2047)/2048)
		partDT := dtypes.Float32
		stage2Suffix := "f32"
		if inDT == dtypes.Float64 {
			partDT = dtypes.Float64
			stage2Suffix = "f64"
		}
		partCount := int(numSlices * numSplits)
		partValBuf, err := e.backend.newExecBufferOnStreamInContextLocked(out.deviceNum, shapes.Make(partDT, partCount), stream)
		if err != nil {
			return err
		}
		defer func() { _ = partValBuf.finalizeOnStreamInContextLocked(stream) }()
		partIdxBuf, err := e.backend.newExecBufferOnStreamInContextLocked(out.deviceNum, shapes.Make(dtypes.Uint64, partCount), stream)
		if err != nil {
			return err
		}
		defer func() { _ = partIdxBuf.finalizeOnStreamInContextLocked(stream) }()

		partValPtr, err := partValBuf.devicePtrLocked()
		if err != nil {
			return err
		}
		partIdxPtr, err := partIdxBuf.devicePtrLocked()
		if err != nil {
			return err
		}
		fn1, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleReduce, "argminmax_split_stage1_"+suffix)
		if err != nil {
			return err
		}
		fn2, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleReduce, "argminmax_split_stage2_"+stage2Suffix)
		if err != nil {
			return err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(inPtr))
		ka.PushUint64(uint64(partValPtr))
		ka.PushUint64(uint64(partIdxPtr))
		ka.PushUint64(axisDim)
		ka.PushUint64(numSplits)
		ka.PushUint32(isMin)
		if err = e.backend.api.LaunchKernel(fn1, uint32(numSplits), uint32(numSlices), 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr()); err != nil {
			runtime.KeepAlive(ka)
			return err
		}
		runtime.KeepAlive(ka)

		ka.Reset()
		ka.PushUint64(uint64(partValPtr))
		ka.PushUint64(uint64(partIdxPtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(numSplits)
		ka.PushUint64(axisDim)
		ka.PushUint32(isMin)
		ka.PushUint32(outDT)
		err = e.backend.api.LaunchKernel(fn2, uint32(numSlices), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleReduce, "argminmax_"+suffix)
	if err != nil {
		return err
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(numSlices)
	ka.PushUint64(axisDim)
	ka.PushUint64(innerStride)
	ka.PushUint32(isMin)
	ka.PushUint32(outDT)

	// Launch one 256-thread block per output slice for parallel ArgMinMax reduction.
	grid := cappedGrid(numSlices)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execScanInContext(node *irNode, in, out *Buffer, stream driver.Stream) error {
	total := uint64(out.shape.Size())
	if total == 0 {
		return nil
	}
	p := node.data.(scanParams)
	axisDim := uint64(in.shape.Dimensions[p.axis])
	if axisDim == 0 {
		return nil
	}
	numSlices := total / axisDim
	innerStride := ptx.InnerStride(in.shape.Dimensions, p.axis)

	suffix, ok := ptx.DTypeSuffix(in.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: %s unsupported dtype %s", BackendName, node.opType, in.shape.DType)
	}
	inPtr, err := in.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}

	scanOp := ptx.ScanOpCumSum
	if node.opType == compute.OpTypeCumMax {
		scanOp = ptx.ScanOpCumMax
	}
	var exclusive, reverse uint32
	if p.exclusive {
		exclusive = 1
	}
	if p.reverse {
		reverse = 1
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleReduce, "scan_"+suffix)
	if err != nil {
		return err
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(numSlices)
	ka.PushUint64(axisDim)
	ka.PushUint64(innerStride)
	ka.PushUint32(scanOp)
	ka.PushUint32(exclusive)
	ka.PushUint32(reverse)

	grid := ptx.Grid1D(numSlices, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execRNGBitGeneratorInContext(node *irNode, inState, outState, values *Buffer, stream driver.Stream) error {
	numElems := uint64(values.shape.Size())
	if numElems == 0 {
		return e.execCopyBytesInContext(inState, outState, stream)
	}

	inStatePtr, err := inState.devicePtrLocked()
	if err != nil {
		return err
	}
	outStatePtr, err := outState.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := values.devicePtrLocked()
	if err != nil {
		return err
	}

	elemBytes := uint32(values.shape.DType.Size())
	wordsPerElem := uint64(1)
	if values.shape.DType == dtypes.Uint64 {
		wordsPerElem = 2
	}
	numWords := numElems * wordsPerElem

	algo := node.data.(rngParams).algorithm
	switch algo {
	case compute.RNGPhilox:
		numBlocks := (numWords + 3) / 4
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleReduce, "rng_philox")
		if err != nil {
			return err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(inStatePtr))
		ka.PushUint64(uint64(outStatePtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(numElems)
		ka.PushUint64(numBlocks)
		ka.PushUint32(elemBytes)
		grid := ptx.Grid1D(numBlocks, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err

	case compute.RNGThreeFry:
		numBlocks := (numWords + 1) / 2
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleReduce, "rng_threefry")
		if err != nil {
			return err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(inStatePtr))
		ka.PushUint64(uint64(outStatePtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(numElems)
		ka.PushUint64(numBlocks)
		ka.PushUint32(elemBytes)
		grid := ptx.Grid1D(numBlocks, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err

	case compute.RNGSplitMix64:
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleReduce, "rng_splitmix64")
		if err != nil {
			return err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(inStatePtr))
		ka.PushUint64(uint64(outStatePtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(numElems)
		ka.PushUint32(elemBytes)
		grid := ptx.Grid1D(numElems, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err

	default:
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: RNGBitGenerator unsupported algorithm %s", BackendName, algo)
	}
}
