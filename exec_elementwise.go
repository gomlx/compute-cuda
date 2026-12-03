// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"runtime"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/passes"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/pkg/errors"
)

func (e *Executable) execUnaryInContext(op compute.OpType, in, out *Buffer, stream driver.Stream) error {
	n := uint64(out.shape.Size())
	if n == 0 {
		return nil
	}
	inPtr, err := in.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}

	// Complex -> real extractors: Real (0), Imag (1), Abs (2).
	if op == compute.OpTypeReal || op == compute.OpTypeImag || (op == compute.OpTypeAbs && in.shape.DType.IsComplex()) {
		var part uint32
		switch op {
		case compute.OpTypeReal:
			part = 0
		case compute.OpTypeImag:
			part = 1
		case compute.OpTypeAbs:
			part = 2
		}
		suffix, ok := ptx.DTypeSuffix(in.shape.DType)
		if !ok {
			return errors.Wrapf(compute.ErrNotImplemented, "backend %q: %s unsupported dtype %s", BackendName, op, in.shape.DType)
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleUnary, "complex_to_real_"+suffix)
		if err != nil {
			return err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(inPtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(n)
		ka.PushUint32(part)
		grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	// Float/complex predicates -> bool (IsFinite, IsNaN).
	if predCode, ok := ptx.PredOpCode(op); ok {
		suffix, ok := ptx.DTypeSuffix(in.shape.DType)
		if !ok {
			return errors.Wrapf(compute.ErrNotImplemented, "backend %q: %s unsupported dtype %s", BackendName, op, in.shape.DType)
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleUnary, "pred_"+suffix)
		if err != nil {
			return err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(inPtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(n)
		ka.PushUint32(predCode)
		grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	// Standard same-dtype unary op.
	unaryCode, ok := ptx.UnaryOpCode(op)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: unary op %s", BackendName, op)
	}
	suffix, ok := ptx.DTypeSuffix(in.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: %s unsupported dtype %s", BackendName, op, in.shape.DType)
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleUnary, "unary_"+suffix)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(n)
	ka.PushUint32(unaryCode)
	grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execBinaryInContext(op compute.OpType, lhs, rhs, out *Buffer, stream driver.Stream) error {
	n := uint64(out.shape.Size())
	if n == 0 {
		return nil
	}
	lhsPtr, err := lhs.devicePtrLocked()
	if err != nil {
		return err
	}
	rhsPtr, err := rhs.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}

	spec, needsBcast, err := ptx.BuildBroadcastSpec(lhs.shape, rhs.shape, out.shape)
	if err != nil {
		return err
	}

	// Complex(real, imag) construction.
	if op == compute.OpTypeComplex {
		suffix, ok := ptx.DTypeSuffix(lhs.shape.DType)
		if !ok {
			return errors.Wrapf(compute.ErrNotImplemented, "backend %q: Complex unsupported dtype %s", BackendName, lhs.shape.DType)
		}
		kname := "complex_make_" + suffix
		if needsBcast {
			kname = "complex_make_bcast_" + suffix
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleBinary, kname)
		if err != nil {
			return err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(lhsPtr))
		ka.PushUint64(uint64(rhsPtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(n)
		if needsBcast {
			arena.PushValue(ka, spec)
		}
		grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	// Comparison ops -> Bool output.
	if cmpCode, ok := ptx.CmpOpCode(op); ok {
		suffix, ok := ptx.DTypeSuffix(lhs.shape.DType)
		if !ok {
			return errors.Wrapf(compute.ErrNotImplemented, "backend %q: %s unsupported dtype %s", BackendName, op, lhs.shape.DType)
		}
		kname := "cmp_" + suffix
		if needsBcast {
			kname = "cmp_bcast_" + suffix
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleBinary, kname)
		if err != nil {
			return err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(lhsPtr))
		ka.PushUint64(uint64(rhsPtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(n)
		ka.PushUint32(cmpCode)
		if needsBcast {
			arena.PushValue(ka, spec)
		}
		grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	// Standard binary arithmetic/logical/bitwise op.
	binCode, ok := ptx.BinaryOpCode(op)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: binary op %s", BackendName, op)
	}
	dt := out.shape.DType
	suffix, ok := ptx.DTypeSuffix(dt)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: %s unsupported dtype %s", BackendName, op, dt)
	}

	var vecElems uint64
	switch dt {
	case dtypes.Float32:
		vecElems = 4
	case dtypes.Float16, dtypes.BFloat16:
		vecElems = 8
	}

	// Fast 128-bit vectorized same-shape float path.
	if !needsBcast && vecElems > 0 && n%vecElems == 0 &&
		uint64(lhsPtr)%16 == 0 && uint64(rhsPtr)%16 == 0 && uint64(outPtr)%16 == 0 {
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleBinary, "binary_vec_"+suffix)
		if err != nil {
			return err
		}
		nVecs := n / vecElems
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(lhsPtr))
		ka.PushUint64(uint64(rhsPtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(nVecs)
		ka.PushUint32(binCode)
		grid := ptx.Grid1D(nVecs, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	// Fast scalar-operand broadcast path for F32/F16/BF16 (avoids per-element broadcast div/mod).
	if needsBcast && vecElems > 0 && (rhs.shape.Size() == 1 || lhs.shape.Size() == 1) {
		tensorPtr, scalarPtr := lhsPtr, rhsPtr
		var rhsScalar uint32 = 1
		if rhs.shape.Size() != 1 {
			tensorPtr, scalarPtr = rhsPtr, lhsPtr
			rhsScalar = 0
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		if n%vecElems == 0 && uint64(tensorPtr)%16 == 0 && uint64(outPtr)%16 == 0 {
			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleBinary, "binary_scalar_vec_"+suffix)
			if err != nil {
				return err
			}
			nVecs := n / vecElems
			ka.PushUint64(uint64(tensorPtr))
			ka.PushUint64(uint64(scalarPtr))
			ka.PushUint64(uint64(outPtr))
			ka.PushUint64(nVecs)
			ka.PushUint32(binCode)
			ka.PushUint32(rhsScalar)
			grid := ptx.Grid1D(nVecs, ptx.DefaultBlockSize)
			err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return err
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleBinary, "binary_scalar_"+suffix)
		if err != nil {
			return err
		}
		ka.PushUint64(uint64(tensorPtr))
		ka.PushUint64(uint64(scalarPtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(n)
		ka.PushUint32(binCode)
		ka.PushUint32(rhsScalar)
		grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	kname := "binary_" + suffix
	if needsBcast {
		kname = "binary_bcast_" + suffix
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleBinary, kname)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(lhsPtr))
	ka.PushUint64(uint64(rhsPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(n)
	ka.PushUint32(binCode)
	if needsBcast {
		arena.PushValue(ka, spec)
	}
	grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execWhereInContext(cond, onTrue, onFalse, out *Buffer, stream driver.Stream) error {
	n := uint64(out.shape.Size())
	if n == 0 {
		return nil
	}
	cPtr, err := cond.devicePtrLocked()
	if err != nil {
		return err
	}
	tPtr, err := onTrue.devicePtrLocked()
	if err != nil {
		return err
	}
	fPtr, err := onFalse.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}

	elemBytes := out.shape.DType.Size()
	spec, needsBcast, err := ptx.BuildTernaryBroadcastSpec(cond.shape, onTrue.shape, onFalse.shape, out.shape)
	if err != nil {
		return err
	}
	kname := fmt.Sprintf("where_b%d", elemBytes)
	if needsBcast {
		kname = fmt.Sprintf("where_bcast_b%d", elemBytes)
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleBinary, kname)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(cPtr))
	ka.PushUint64(uint64(tPtr))
	ka.PushUint64(uint64(fPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(n)
	if needsBcast {
		arena.PushValue(ka, spec)
	}
	grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execClampInContext(minBuf, xBuf, maxBuf, out *Buffer, stream driver.Stream) error {
	n := uint64(out.shape.Size())
	if n == 0 {
		return nil
	}
	minPtr, err := minBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	xPtr, err := xBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	maxPtr, err := maxBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	suffix, ok := ptx.DTypeSuffix(out.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: Clamp unsupported dtype %s", BackendName, out.shape.DType)
	}
	spec, needsBcast, err := ptx.BuildTernaryBroadcastSpec(minBuf.shape, xBuf.shape, maxBuf.shape, out.shape)
	if err != nil {
		return err
	}
	kname := "clamp_" + suffix
	if needsBcast {
		kname = "clamp_bcast_" + suffix
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleBinary, kname)
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(minPtr))
	ka.PushUint64(uint64(xPtr))
	ka.PushUint64(uint64(maxPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(n)
	if needsBcast {
		arena.PushValue(ka, spec)
	}
	grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execConvertDTypeInContext(in, out *Buffer, stream driver.Stream) error {
	n := uint64(out.shape.Size())
	if n == 0 {
		return nil
	}
	inPtr, err := in.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	if in.shape.DType == out.shape.DType {
		if inPtr == outPtr {
			return nil
		}
		return e.backend.api.MemcpyDtoDAsync(outPtr, inPtr, uintptr(out.shape.ByteSize()), stream)
	}

	// Dedicated 128-bit vectorized half/float conversion kernels (zero FP64 instructions).
	if n%8 == 0 && uint64(inPtr)%16 == 0 && uint64(outPtr)%16 == 0 {
		var vecName string
		switch {
		case in.shape.DType == dtypes.BFloat16 && out.shape.DType == dtypes.Float32:
			vecName = "convert_bf16_to_f32_vec8"
		case in.shape.DType == dtypes.Float32 && out.shape.DType == dtypes.BFloat16:
			vecName = "convert_f32_to_bf16_vec8"
		case in.shape.DType == dtypes.Float16 && out.shape.DType == dtypes.Float32:
			vecName = "convert_f16_to_f32_vec8"
		case in.shape.DType == dtypes.Float32 && out.shape.DType == dtypes.Float16:
			vecName = "convert_f32_to_f16_vec8"
		case in.shape.DType == dtypes.BFloat16 && out.shape.DType == dtypes.Float16:
			vecName = "convert_bf16_to_f16_vec8"
		case in.shape.DType == dtypes.Float16 && out.shape.DType == dtypes.BFloat16:
			vecName = "convert_f16_to_bf16_vec8"
		}
		if vecName != "" {
			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvert, vecName)
			if err != nil {
				return err
			}
			nVec := n / 8
			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			ka.PushUint64(uint64(inPtr))
			ka.PushUint64(uint64(outPtr))
			ka.PushUint64(nVec)
			grid := ptx.Grid1D(nVec, ptx.DefaultBlockSize)
			err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return err
		}
	}

	srcCode, ok := ptx.DTypeCode(in.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: ConvertDType unsupported src %s", BackendName, in.shape.DType)
	}
	dstCode, ok := ptx.DTypeCode(out.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: ConvertDType unsupported dst %s", BackendName, out.shape.DType)
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleConvert, "convert_dtype")
	if err != nil {
		return err
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(n)
	ka.PushUint32(srcCode)
	ka.PushUint32(dstCode)
	grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execCopyBytesInContext(in, out *Buffer, stream driver.Stream) error {
	byteSize := uintptr(out.shape.ByteSize())
	if byteSize == 0 {
		return nil
	}
	inPtr, err := in.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	if inPtr == outPtr {
		return nil
	}
	return e.backend.api.MemcpyDtoDAsync(outPtr, inPtr, byteSize, stream)
}

func isUnaryElementwiseOp(op compute.OpType) bool {
	return passes.IsUnaryElementwiseOp(op)
}

func isBinaryElementwiseOp(op compute.OpType) bool {
	return passes.IsBinaryElementwiseOp(op)
}

var _ = dtypes.Float32
