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
	"github.com/pkg/errors"
)

func isReduceOp(op compute.OpType) bool {
	switch op {
	case compute.OpTypeReduceSum,
		compute.OpTypeReduceProduct,
		compute.OpTypeReduceMax,
		compute.OpTypeReduceMin,
		compute.OpTypeReduceBitwiseAnd,
		compute.OpTypeReduceBitwiseOr,
		compute.OpTypeReduceBitwiseXor,
		compute.OpTypeReduceLogicalAnd,
		compute.OpTypeReduceLogicalOr,
		compute.OpTypeReduceLogicalXor:
		return true
	default:
		return false
	}
}

func reduceOpCode(op compute.OpType) (uint32, bool) {
	switch op {
	case compute.OpTypeReduceSum:
		return ptx.ReduceOpSum, true
	case compute.OpTypeReduceProduct:
		return ptx.ReduceOpProd, true
	case compute.OpTypeReduceMax:
		return ptx.ReduceOpMax, true
	case compute.OpTypeReduceMin:
		return ptx.ReduceOpMin, true
	case compute.OpTypeReduceBitwiseAnd:
		return ptx.ReduceOpBitAnd, true
	case compute.OpTypeReduceBitwiseOr:
		return ptx.ReduceOpBitOr, true
	case compute.OpTypeReduceBitwiseXor:
		return ptx.ReduceOpBitXor, true
	case compute.OpTypeReduceLogicalAnd:
		return ptx.ReduceOpLogAnd, true
	case compute.OpTypeReduceLogicalOr:
		return ptx.ReduceOpLogOr, true
	case compute.OpTypeReduceLogicalXor:
		return ptx.ReduceOpLogXor, true
	default:
		return 0, false
	}
}

func (e *Executable) execReduceInContext(node *irNode, in, out *Buffer, stream driver.Stream) error {
	outSize := uint64(out.shape.Size())
	if outSize == 0 {
		return nil
	}
	if in.shape.IsScalar() {
		return e.execCopyBytesInContext(in, out, stream)
	}
	if in.shape.Rank() > ptx.MaxBroadcastRank {
		return errors.Errorf("backend %q: %s rank %d exceeds max %d", BackendName, node.opType, in.shape.Rank(), ptx.MaxBroadcastRank)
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

	axes := node.data.(reduceParams).axes
	inStrides := ptx.RowMajorStrides(in.shape.Dimensions)

	var spec ptx.ReduceSpec
	spec.RedSize = 1
	outPos := 0
	redPos := 0
	for d := range in.shape.Rank() {
		if slices.Contains(axes, d) {
			spec.RedDims[redPos] = uint64(in.shape.Dimensions[d])
			spec.RedInStrides[redPos] = inStrides[d]
			spec.RedSize *= uint64(in.shape.Dimensions[d])
			redPos++
		} else {
			spec.OutDims[outPos] = uint64(in.shape.Dimensions[d])
			spec.OutInStrides[outPos] = inStrides[d]
			outPos++
		}
	}
	spec.OutRank = uint32(outPos)
	spec.RedRank = uint32(redPos)

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleReduce, "reduce_"+suffix)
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

	// One 256-thread block per output element.
	err = e.backend.api.LaunchKernel(fn, uint32(outSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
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
	inStrides := ptx.RowMajorStrides(in.shape.Dimensions)
	innerStride := inStrides[p.axis]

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

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleReduce, "argminmax_"+suffix)
	if err != nil {
		return err
	}
	var isMin uint32
	if p.isMin {
		isMin = 1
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
	inStrides := ptx.RowMajorStrides(in.shape.Dimensions)
	innerStride := inStrides[p.axis]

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
