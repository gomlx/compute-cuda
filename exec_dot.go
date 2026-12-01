// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"runtime"
	"slices"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/cublas"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

// withCuBLASInContext lazily initializes the backend's cuBLAS handle on computeStream and invokes fn
// while holding b.cublasMu (a cuBLAS handle is not safe for concurrent CPU submission).
// Caller MUST already be inside b.devCtx.WithContext.
func (b *Backend) withCuBLASInContext(stream driver.Stream, fn func(api *cublas.API, h cublas.Handle) error) error {
	b.cublasMu.Lock()
	defer b.cublasMu.Unlock()

	if b.cublasAPI == nil {
		api, err := cublas.Load()
		if err != nil {
			return errors.Wrapf(err, "backend %q: loading cuBLAS", BackendName)
		}
		h, err := api.Create()
		if err != nil {
			return errors.Wrapf(err, "backend %q: creating cuBLAS handle", BackendName)
		}
		if err := api.SetStream(h, stream); err != nil {
			_ = api.Destroy(h)
			return errors.Wrapf(err, "backend %q: binding cuBLAS stream", BackendName)
		}
		b.cublasAPI = api
		b.cublasHandle = h
	}
	return fn(b.cublasAPI, b.cublasHandle)
}

// isIdentityPermIgnoringOnes reports whether permutation perm is equivalent to an identity layout
// on dims (i.e., all axes with dim > 1 appear in strictly ascending order).
func isIdentityPermIgnoringOnes(dims, perm []int) bool {
	prev := -1
	for _, axis := range perm {
		if dims[axis] <= 1 {
			continue
		}
		if axis < prev {
			return false
		}
		prev = axis
	}
	return true
}

func (e *Executable) transposeTempInContext(in *Buffer, perm []int, deviceNum compute.DeviceNum, stream driver.Stream) (*Buffer, error) {
	outDims := make([]int, len(perm))
	for i, p := range perm {
		outDims[i] = in.shape.Dimensions[p]
	}
	outShape := shapes.Make(in.shape.DType, outDims...)
	tmp, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
	if err != nil {
		return nil, err
	}
	inStrides := ptx.RowMajorStrides(in.shape.Dimensions)
	var spec ptx.StridedCopySpec
	spec.Rank = uint32(len(perm))
	for i, p := range perm {
		spec.Dims[i] = uint64(outDims[i])
		spec.Strides[i] = int64(inStrides[p])
	}
	if err := e.launchStridedKernelInContext("strided_copy", in, tmp, uint64(outShape.Size()), spec, stream); err != nil {
		_ = tmp.finalizeOnStreamInContextLocked(stream)
		return nil, err
	}
	return tmp, nil
}

func (e *Executable) convertTempInContext(in *Buffer, targetDT dtypes.DType, deviceNum compute.DeviceNum, stream driver.Stream) (*Buffer, error) {
	outShape := in.shape.Clone()
	outShape.DType = targetDT
	tmp, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, outShape, stream)
	if err != nil {
		return nil, err
	}
	if err := e.execConvertDTypeInContext(in, tmp, stream); err != nil {
		_ = tmp.finalizeOnStreamInContextLocked(stream)
		return nil, err
	}
	return tmp, nil
}

func (e *Executable) execDotGeneralInContext(node *irNode, lhs, rhs, out *Buffer, deviceNum compute.DeviceNum, stream driver.Stream) error {
	if out.shape.IsZeroSize() {
		return nil
	}

	p := node.data.(dotGeneralParams)

	// Partition lhs and rhs axes into batch, cross, and contracting groups.
	lhsCross := make([]int, 0, lhs.shape.Rank()-len(p.lhsBatchAxes)-len(p.lhsContractingAxes))
	for d := range lhs.shape.Rank() {
		if !slices.Contains(p.lhsBatchAxes, d) && !slices.Contains(p.lhsContractingAxes, d) {
			lhsCross = append(lhsCross, d)
		}
	}
	rhsCross := make([]int, 0, rhs.shape.Rank()-len(p.rhsBatchAxes)-len(p.rhsContractingAxes))
	for d := range rhs.shape.Rank() {
		if !slices.Contains(p.rhsBatchAxes, d) && !slices.Contains(p.rhsContractingAxes, d) {
			rhsCross = append(rhsCross, d)
		}
	}

	batchSize := 1
	for _, a := range p.lhsBatchAxes {
		batchSize *= lhs.shape.Dimensions[a]
	}
	M := 1
	for _, a := range lhsCross {
		M *= lhs.shape.Dimensions[a]
	}
	K := 1
	for _, a := range p.lhsContractingAxes {
		K *= lhs.shape.Dimensions[a]
	}
	N := 1
	for _, a := range rhsCross {
		N *= rhs.shape.Dimensions[a]
	}

	// Zero-length contracting dimension produces an all-zero output tensor.
	if K == 0 {
		outPtr, err := out.devicePtrLocked()
		if err != nil {
			return err
		}
		return e.backend.api.MemsetD8Async(outPtr, 0, uintptr(out.shape.ByteSize()), stream)
	}

	// Track temporary GPU buffers to free on return (stream-ordered async when mempool is active).
	var temps []*Buffer
	defer func() { e.freeTempsInContext(temps, stream) }()

	// Canonicalize lhs into either [B, M, K] (lhsTrans=false) or [B, K, M] (lhsTrans=true).
	lhsPermN := make([]int, 0, lhs.shape.Rank())
	lhsPermN = append(lhsPermN, p.lhsBatchAxes...)
	lhsPermN = append(lhsPermN, lhsCross...)
	lhsPermN = append(lhsPermN, p.lhsContractingAxes...)

	lhsPermT := make([]int, 0, lhs.shape.Rank())
	lhsPermT = append(lhsPermT, p.lhsBatchAxes...)
	lhsPermT = append(lhsPermT, p.lhsContractingAxes...)
	lhsPermT = append(lhsPermT, lhsCross...)

	lhsBuf := lhs
	lhsTrans := false
	switch {
	case isIdentityPermIgnoringOnes(lhs.shape.Dimensions, lhsPermN):
		lhsTrans = false
	case isIdentityPermIgnoringOnes(lhs.shape.Dimensions, lhsPermT):
		lhsTrans = true
	default:
		tmp, err := e.transposeTempInContext(lhs, lhsPermN, deviceNum, stream)
		if err != nil {
			return err
		}
		temps = append(temps, tmp)
		lhsBuf = tmp
		lhsTrans = false
	}

	// Canonicalize rhs into either [B, K, N] (rhsTrans=false) or [B, N, K] (rhsTrans=true).
	rhsPermN := make([]int, 0, rhs.shape.Rank())
	rhsPermN = append(rhsPermN, p.rhsBatchAxes...)
	rhsPermN = append(rhsPermN, p.rhsContractingAxes...)
	rhsPermN = append(rhsPermN, rhsCross...)

	rhsPermT := make([]int, 0, rhs.shape.Rank())
	rhsPermT = append(rhsPermT, p.rhsBatchAxes...)
	rhsPermT = append(rhsPermT, rhsCross...)
	rhsPermT = append(rhsPermT, p.rhsContractingAxes...)

	rhsBuf := rhs
	rhsTrans := false
	switch {
	case isIdentityPermIgnoringOnes(rhs.shape.Dimensions, rhsPermN):
		rhsTrans = false
	case isIdentityPermIgnoringOnes(rhs.shape.Dimensions, rhsPermT):
		rhsTrans = true
	default:
		tmp, err := e.transposeTempInContext(rhs, rhsPermN, deviceNum, stream)
		if err != nil {
			return err
		}
		temps = append(temps, tmp)
		rhsBuf = tmp
		rhsTrans = false
	}

	inDT := lhs.shape.DType
	outDT := out.shape.DType
	accDT := p.config.AccumulatorDType
	if accDT == dtypes.InvalidDType {
		if inDT == dtypes.Float16 || inDT == dtypes.BFloat16 {
			accDT = dtypes.Float32
		} else {
			accDT = inDT
		}
	}

	// Integer DotGeneral: dispatch to GPU integer matmul kernel.
	if inDT.IsInt() {
		workDT := accDT
		if !workDT.IsInt() {
			workDT = inDT
		}
		aBuf, bBuf := lhsBuf, rhsBuf
		if aBuf.shape.DType != workDT {
			var err error
			if aBuf, err = e.convertTempInContext(aBuf, workDT, deviceNum, stream); err != nil {
				return err
			}
			temps = append(temps, aBuf)
		}
		if bBuf.shape.DType != workDT {
			var err error
			if bBuf, err = e.convertTempInContext(bBuf, workDT, deviceNum, stream); err != nil {
				return err
			}
			temps = append(temps, bBuf)
		}
		cBuf := out
		if outDT != workDT {
			cShape := out.shape.Clone()
			cShape.DType = workDT
			var err error
			if cBuf, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, cShape, stream); err != nil {
				return err
			}
			temps = append(temps, cBuf)
		}
		if err := e.execIntMatmulInContext(aBuf, bBuf, cBuf, batchSize, M, N, K, lhsTrans, rhsTrans, stream); err != nil {
			return err
		}
		if cBuf != out {
			return e.execConvertDTypeInContext(cBuf, out, stream)
		}
		return nil
	}

	// Floating-point / complex DotGeneral via cuBLAS.
	if !inDT.IsFloat() && !inDT.IsComplex() {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: DotGeneral unsupported dtype %s", BackendName, inDT)
	}

	nativeBF16 := e.backend.devCtx.Info().SupportsNativeBF16()
	aBuf, bBuf, cBuf := lhsBuf, rhsBuf, out

	// Check if cuBLAS supports this (inDT, accDT, outDT) combination directly without casting.
	canDirect := false
	switch {
	case inDT == dtypes.Float32 && accDT == dtypes.Float32 && outDT == dtypes.Float32:
		canDirect = true
	case inDT == dtypes.Float64 && accDT == dtypes.Float64 && outDT == dtypes.Float64:
		canDirect = true
	case inDT == dtypes.Float16 && accDT == dtypes.Float32 && (outDT == dtypes.Float16 || outDT == dtypes.Float32):
		canDirect = true
	case inDT == dtypes.Float16 && accDT == dtypes.Float16 && outDT == dtypes.Float16:
		canDirect = true
	case inDT == dtypes.BFloat16 && accDT == dtypes.Float32 && (outDT == dtypes.BFloat16 || outDT == dtypes.Float32) && nativeBF16:
		canDirect = true
	case inDT == dtypes.Complex64 && accDT == dtypes.Complex64 && outDT == dtypes.Complex64:
		canDirect = true
	case inDT == dtypes.Complex128 && accDT == dtypes.Complex128 && outDT == dtypes.Complex128:
		canDirect = true
	}

	if canDirect {
		return e.execCuBLASGemmInContext(aBuf, bBuf, cBuf, batchSize, M, N, K, lhsTrans, rhsTrans, accDT, stream)
	}

	// Mixed dtype or pre-Ampere BF16 adaptation: cast inputs to effective compute dtype, run GEMM, cast output.
	workDT := accDT
	if workDT == dtypes.BFloat16 {
		workDT = dtypes.Float32 // cuBLAS has no BF16 accumulator; also handles sm_75 BF16 adaptation
	}
	if aBuf.shape.DType != workDT {
		var err error
		if aBuf, err = e.convertTempInContext(aBuf, workDT, deviceNum, stream); err != nil {
			return err
		}
		temps = append(temps, aBuf)
	}
	if bBuf.shape.DType != workDT {
		var err error
		if bBuf, err = e.convertTempInContext(bBuf, workDT, deviceNum, stream); err != nil {
			return err
		}
		temps = append(temps, bBuf)
	}
	if outDT != workDT {
		cShape := out.shape.Clone()
		cShape.DType = workDT
		var err error
		if cBuf, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, cShape, stream); err != nil {
			return err
		}
		temps = append(temps, cBuf)
	}
	if err := e.execCuBLASGemmInContext(aBuf, bBuf, cBuf, batchSize, M, N, K, lhsTrans, rhsTrans, workDT, stream); err != nil {
		return err
	}
	if cBuf != out {
		return e.execConvertDTypeInContext(cBuf, out, stream)
	}
	return nil
}

func dtypeToCuBLAS(dt dtypes.DType) (cublas.DataType, bool) {
	switch dt {
	case dtypes.Float32:
		return cublas.DataR32F, true
	case dtypes.Float64:
		return cublas.DataR64F, true
	case dtypes.Float16:
		return cublas.DataR16F, true
	case dtypes.BFloat16:
		return cublas.DataR16BF, true
	case dtypes.Complex64:
		return cublas.DataC32F, true
	case dtypes.Complex128:
		return cublas.DataC64F, true
	default:
		return 0, false
	}
}

// execCuBLASGemmInContext computes row-major C[B, M, N] = A[B, M, K] * B[B, K, N] via cuBLAS
// using the column-major identity C^T = B^T * A^T.
func (e *Executable) execCuBLASGemmInContext(
	lhs, rhs, out *Buffer,
	batchSize, M, N, K int,
	lhsTrans, rhsTrans bool,
	accDT dtypes.DType,
	stream driver.Stream,
) error {
	aPtr, err := lhs.devicePtrLocked()
	if err != nil {
		return err
	}
	bPtr, err := rhs.devicePtrLocked()
	if err != nil {
		return err
	}
	cPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}

	aType, ok := dtypeToCuBLAS(lhs.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: cuBLAS unsupported lhs dtype %s", BackendName, lhs.shape.DType)
	}
	bType, ok := dtypeToCuBLAS(rhs.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: cuBLAS unsupported rhs dtype %s", BackendName, rhs.shape.DType)
	}
	cType, ok := dtypeToCuBLAS(out.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: cuBLAS unsupported out dtype %s", BackendName, out.shape.DType)
	}

	// Row-major C[M, N] = A[M, K] * B[K, N]  <=>  Col-major C^T[N, M] = B^T[N, K] * A^T[K, M].
	opA := cublas.OpN
	ldA := int32(K)
	if lhsTrans {
		opA = cublas.OpT
		ldA = int32(M)
	}
	opB := cublas.OpN
	ldB := int32(N)
	if rhsTrans {
		opB = cublas.OpT
		ldB = int32(K)
	}
	ldC := int32(N)

	// Prepare scalar alpha=1, beta=0 matching computeType & real/complex domain.
	var computeType cublas.ComputeType
	var alphaF32, betaF32 float32 = 1, 0
	var alphaF64, betaF64 float64 = 1, 0
	var alphaF16, betaF16 uint16 = float16.FromFloat32(1).Bits(), 0
	var alphaC64, betaC64 complex64 = 1, 0
	var alphaC128, betaC128 complex128 = 1, 0
	var alphaPtr, betaPtr unsafe.Pointer

	switch accDT {
	case dtypes.Float32:
		computeType = cublas.Compute32F
		if lhs.shape.DType == dtypes.Float32 && rhs.shape.DType == dtypes.Float32 &&
			e.backend.cfg.tf32 && e.backend.devCtx.Info().SupportsNativeBF16() {
			computeType = cublas.Compute32FFastTF32
		}
		alphaPtr = unsafe.Pointer(&alphaF32)
		betaPtr = unsafe.Pointer(&betaF32)
	case dtypes.Float64:
		computeType = cublas.Compute64F
		alphaPtr = unsafe.Pointer(&alphaF64)
		betaPtr = unsafe.Pointer(&betaF64)
	case dtypes.Float16:
		computeType = cublas.Compute16F
		alphaPtr = unsafe.Pointer(&alphaF16)
		betaPtr = unsafe.Pointer(&betaF16)
	case dtypes.Complex64:
		computeType = cublas.Compute32F
		alphaPtr = unsafe.Pointer(&alphaC64)
		betaPtr = unsafe.Pointer(&betaC64)
	case dtypes.Complex128:
		computeType = cublas.Compute64F
		alphaPtr = unsafe.Pointer(&alphaC128)
		betaPtr = unsafe.Pointer(&betaC128)
	default:
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: cuBLAS unsupported accumulator dtype %s", BackendName, accDT)
	}

	err = e.backend.withCuBLASInContext(stream, func(api *cublas.API, h cublas.Handle) error {
		if batchSize == 1 {
			return api.GemmEx(
				h, opB, opA,
				int32(N), int32(M), int32(K),
				alphaPtr,
				bPtr, bType, ldB,
				aPtr, aType, ldA,
				betaPtr,
				cPtr, cType, ldC,
				computeType, cublas.GemmDefault,
			)
		}
		return api.GemmStridedBatchedEx(
			h, opB, opA,
			int32(N), int32(M), int32(K),
			alphaPtr,
			bPtr, bType, ldB, int64(K)*int64(N),
			aPtr, aType, ldA, int64(M)*int64(K),
			betaPtr,
			cPtr, cType, ldC, int64(M)*int64(N),
			int32(batchSize),
			computeType, cublas.GemmDefault,
		)
	})
	runtime.KeepAlive(alphaF32)
	runtime.KeepAlive(betaF32)
	runtime.KeepAlive(alphaF64)
	runtime.KeepAlive(betaF64)
	runtime.KeepAlive(alphaF16)
	runtime.KeepAlive(betaF16)
	runtime.KeepAlive(alphaC64)
	runtime.KeepAlive(betaC64)
	runtime.KeepAlive(alphaC128)
	runtime.KeepAlive(betaC128)
	return err
}

func (e *Executable) execIntMatmulInContext(
	lhs, rhs, out *Buffer,
	batchSize, M, N, K int,
	lhsTrans, rhsTrans bool,
	stream driver.Stream,
) error {
	aPtr, err := lhs.devicePtrLocked()
	if err != nil {
		return err
	}
	bPtr, err := rhs.devicePtrLocked()
	if err != nil {
		return err
	}
	cPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	suffix, ok := ptx.DTypeSuffix(out.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: integer DotGeneral unsupported dtype %s", BackendName, out.shape.DType)
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleDot, "matmul_"+suffix)
	if err != nil {
		return err
	}
	var lt, rt uint32
	if lhsTrans {
		lt = 1
	}
	if rhsTrans {
		rt = 1
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(aPtr))
	ka.PushUint64(uint64(bPtr))
	ka.PushUint64(uint64(cPtr))
	ka.PushUint64(uint64(batchSize))
	ka.PushUint64(uint64(M))
	ka.PushUint64(uint64(N))
	ka.PushUint64(uint64(K))
	ka.PushUint32(lt)
	ka.PushUint32(rt)

	total := uint64(batchSize) * uint64(M) * uint64(N)
	grid := ptx.Grid1D(total, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}
