// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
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

// cublasWorkspaceBytes is the per-handle cuBLAS/cuBLASLt/cuDNN device workspace size (64 MiB,
// unlocking Hopper/Blackwell split-K Tensor Core GEMM heuristics and cuDNN IMPLICIT_PRECOMP_GEMM
// on large spatial convolutions like 64x64x64 that need >32 MiB precomputed index tables).
const cublasWorkspaceBytes uintptr = 64 << 20

// withCuBLASInContext invokes fn on the cuBLAS handle bound to stream's execution lane.
// Because each execution lane is exclusively owned by one goroutine via b.execLanes, no
// global cuBLAS mutex is needed. Caller MUST already be inside b.devCtx.WithContext.
func (b *Backend) withCuBLASInContext(stream driver.Stream, fn func(api *cublas.API, h cublas.Handle) error) error {
	return b.laneForStream(stream).withCuBLASOnStreamInContext(stream, fn)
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
	if err := e.execTransposeWithPermInContext("DotGeneral transpose", in, tmp, perm, stream); err != nil {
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

	// Determine dtype & whether direct cuBLAS execution is supported before canonicalizing
	// inputs so non-leading middle-batch layouts ([M, B, K], [K, B, M], [K, B, N], [N, B, K])
	// can be fed directly to cublasGemmStridedBatchedEx via custom ldA/strideA with zero transpose.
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

	nativeBF16 := e.backend.devCtx.Info().SupportsNativeBF16()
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
	allowStridedBatch := canDirect && batchSize > 1

	// Track temporary GPU buffers to free on return (stream-ordered async when mempool is active).
	var temps []*Buffer
	defer func() { e.freeTempsInContext(temps, stream) }()

	// Canonicalize lhs into either [B, M, K] (lhsTrans=false), [B, K, M] (lhsTrans=true),
	// or (for direct strided-batched cuBLAS) zero-copy middle-batch [M, B, K] / [K, B, M].
	lhsPermN := make([]int, 0, lhs.shape.Rank())
	lhsPermN = append(lhsPermN, p.lhsBatchAxes...)
	lhsPermN = append(lhsPermN, lhsCross...)
	lhsPermN = append(lhsPermN, p.lhsContractingAxes...)

	lhsPermT := make([]int, 0, lhs.shape.Rank())
	lhsPermT = append(lhsPermT, p.lhsBatchAxes...)
	lhsPermT = append(lhsPermT, p.lhsContractingAxes...)
	lhsPermT = append(lhsPermT, lhsCross...)

	lhsPermMidN := make([]int, 0, lhs.shape.Rank())
	lhsPermMidN = append(lhsPermMidN, lhsCross...)
	lhsPermMidN = append(lhsPermMidN, p.lhsBatchAxes...)
	lhsPermMidN = append(lhsPermMidN, p.lhsContractingAxes...)

	lhsPermMidT := make([]int, 0, lhs.shape.Rank())
	lhsPermMidT = append(lhsPermMidT, p.lhsContractingAxes...)
	lhsPermMidT = append(lhsPermMidT, p.lhsBatchAxes...)
	lhsPermMidT = append(lhsPermMidT, lhsCross...)

	lhsBuf := lhs
	lhsTrans := false
	ldA := int32(K)
	strideA := int64(M) * int64(K)
	switch {
	case isIdentityPermIgnoringOnes(lhs.shape.Dimensions, lhsPermN):
		lhsTrans = false
	case isIdentityPermIgnoringOnes(lhs.shape.Dimensions, lhsPermT):
		lhsTrans = true
		ldA = int32(M)
		strideA = int64(K) * int64(M)
	case allowStridedBatch && int64(batchSize)*int64(K) <= math.MaxInt32 &&
		isIdentityPermIgnoringOnes(lhs.shape.Dimensions, lhsPermMidN):
		// Row-major [M, B, K]: addr(b,m,k) = b*K + m*(B*K) + k  =>  col-major A^T[K,M] OpN, ldA=B*K, strideA=K.
		lhsTrans = false
		ldA = int32(batchSize * K)
		strideA = int64(K)
	case allowStridedBatch && int64(batchSize)*int64(M) <= math.MaxInt32 &&
		isIdentityPermIgnoringOnes(lhs.shape.Dimensions, lhsPermMidT):
		// Row-major [K, B, M]: addr(b,m,k) = b*M + k*(B*M) + m  =>  col-major A[M,K] OpT, ldA=B*M, strideA=M.
		lhsTrans = true
		ldA = int32(batchSize * M)
		strideA = int64(M)
	default:
		tmp, err := e.transposeTempInContext(lhs, lhsPermN, deviceNum, stream)
		if err != nil {
			return err
		}
		temps = append(temps, tmp)
		lhsBuf = tmp
		lhsTrans = false
	}

	// Canonicalize rhs into either [B, K, N] (rhsTrans=false), [B, N, K] (rhsTrans=true),
	// or (for direct strided-batched cuBLAS) zero-copy middle-batch [K, B, N] / [N, B, K].
	rhsPermN := make([]int, 0, rhs.shape.Rank())
	rhsPermN = append(rhsPermN, p.rhsBatchAxes...)
	rhsPermN = append(rhsPermN, p.rhsContractingAxes...)
	rhsPermN = append(rhsPermN, rhsCross...)

	rhsPermT := make([]int, 0, rhs.shape.Rank())
	rhsPermT = append(rhsPermT, p.rhsBatchAxes...)
	rhsPermT = append(rhsPermT, rhsCross...)
	rhsPermT = append(rhsPermT, p.rhsContractingAxes...)

	rhsPermMidN := make([]int, 0, rhs.shape.Rank())
	rhsPermMidN = append(rhsPermMidN, p.rhsContractingAxes...)
	rhsPermMidN = append(rhsPermMidN, p.rhsBatchAxes...)
	rhsPermMidN = append(rhsPermMidN, rhsCross...)

	rhsPermMidT := make([]int, 0, rhs.shape.Rank())
	rhsPermMidT = append(rhsPermMidT, rhsCross...)
	rhsPermMidT = append(rhsPermMidT, p.rhsBatchAxes...)
	rhsPermMidT = append(rhsPermMidT, p.rhsContractingAxes...)

	rhsBuf := rhs
	rhsTrans := false
	ldB := int32(N)
	strideB := int64(K) * int64(N)
	switch {
	case isIdentityPermIgnoringOnes(rhs.shape.Dimensions, rhsPermN):
		rhsTrans = false
	case isIdentityPermIgnoringOnes(rhs.shape.Dimensions, rhsPermT):
		rhsTrans = true
		ldB = int32(K)
		strideB = int64(N) * int64(K)
	case allowStridedBatch && int64(batchSize)*int64(N) <= math.MaxInt32 &&
		isIdentityPermIgnoringOnes(rhs.shape.Dimensions, rhsPermMidN):
		// Row-major [K, B, N]: addr(b,k,n) = b*N + k*(B*N) + n  =>  col-major B^T[N,K] OpN, ldB=B*N, strideB=N.
		rhsTrans = false
		ldB = int32(batchSize * N)
		strideB = int64(N)
	case allowStridedBatch && int64(batchSize)*int64(K) <= math.MaxInt32 &&
		isIdentityPermIgnoringOnes(rhs.shape.Dimensions, rhsPermMidT):
		// Row-major [N, B, K]: addr(b,k,n) = b*K + n*(B*K) + k  =>  col-major B[K,N] OpT, ldB=B*K, strideB=K.
		rhsTrans = true
		ldB = int32(batchSize * K)
		strideB = int64(K)
	default:
		tmp, err := e.transposeTempInContext(rhs, rhsPermN, deviceNum, stream)
		if err != nil {
			return err
		}
		temps = append(temps, tmp)
		rhsBuf = tmp
		rhsTrans = false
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

	aBuf, bBuf, cBuf := lhsBuf, rhsBuf, out
	if canDirect {
		return e.execCuBLASGemmStridedInContext(aBuf, bBuf, cBuf, batchSize, M, N, K, lhsTrans, rhsTrans, ldA, strideA, ldB, strideB, accDT, stream)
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
// using the column-major identity C^T = B^T * A^T with contiguous batch layout.
func (e *Executable) execCuBLASGemmInContext(
	lhs, rhs, out *Buffer,
	batchSize, M, N, K int,
	lhsTrans, rhsTrans bool,
	accDT dtypes.DType,
	stream driver.Stream,
) error {
	ldA := int32(K)
	if lhsTrans {
		ldA = int32(M)
	}
	ldB := int32(N)
	if rhsTrans {
		ldB = int32(K)
	}
	return e.execCuBLASGemmStridedInContext(
		lhs, rhs, out,
		batchSize, M, N, K,
		lhsTrans, rhsTrans,
		ldA, int64(M)*int64(K),
		ldB, int64(K)*int64(N),
		accDT, stream,
	)
}

// execCuBLASGemmStridedInContext computes row-major C[B, M, N] = A * B via cuBLAS with explicit
// column-major leading dimensions (ldA, ldB) and batch strides (strideA, strideB), enabling
// zero-copy execution on non-leading middle-batch layouts like [M, B, K] and [K, B, N].
func (e *Executable) execCuBLASGemmStridedInContext(
	lhs, rhs, out *Buffer,
	batchSize, M, N, K int,
	lhsTrans, rhsTrans bool,
	ldA int32, strideA int64,
	ldB int32, strideB int64,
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
	if lhsTrans {
		opA = cublas.OpT
	}
	opB := cublas.OpN
	if rhsTrans {
		opB = cublas.OpT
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
			bPtr, bType, ldB, strideB,
			aPtr, aType, ldA, strideA,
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

func (e *Executable) execGemmStridedI32InContext(
	lhs, rhs, out *Buffer,
	batchSize, M, N, K int,
	strideA, strideB uint64,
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
	kname := "gemm_strided_i32_64x64"
	tileM, tileN := 64, 64
	if M <= 48 || N <= 48 {
		kname = "gemm_strided_i32_32x32"
		tileM, tileN = 32, 32
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleDot, kname)
	if err != nil {
		return err
	}
	gridX := uint32((N + tileN - 1) / tileN)
	gridY := uint32((M + tileM - 1) / tileM)
	gridZ := uint32(batchSize)
	if gridZ > 65535 {
		gridZ = 65535
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(aPtr))
	ka.PushUint64(uint64(bPtr))
	ka.PushUint64(uint64(cPtr))
	ka.PushUint32(uint32(batchSize))
	ka.PushUint32(uint32(M))
	ka.PushUint32(uint32(N))
	ka.PushUint32(uint32(K))
	ka.PushUint64(strideA)
	ka.PushUint64(strideB)
	err = e.backend.api.LaunchKernel(fn, gridX, gridY, gridZ, 16, 16, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execIntMatmulInContext(
	lhs, rhs, out *Buffer,
	batchSize, M, N, K int,
	lhsTrans, rhsTrans bool,
	stream driver.Stream,
) error {
	if out.shape.DType == dtypes.Int32 && !lhsTrans && !rhsTrans &&
		batchSize > 0 && M > 0 && N > 0 && K > 0 &&
		uint64(batchSize) <= math.MaxUint32 && uint64(M) <= math.MaxUint32 &&
		uint64(N) <= math.MaxUint32 && uint64(K) <= math.MaxUint32 {
		return e.execGemmStridedI32InContext(
			lhs, rhs, out,
			batchSize, M, N, K,
			uint64(M)*uint64(K), uint64(K)*uint64(N),
			stream,
		)
	}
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
