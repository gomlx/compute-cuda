// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"cmp"
	"math"
	"runtime"
	"slices"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

const maxGridBlocks uint64 = 65535

func cappedGrid(blocks uint64) uint32 {
	if blocks == 0 {
		return 0
	}
	if blocks > maxGridBlocks {
		return uint32(maxGridBlocks)
	}
	return uint32(blocks)
}

// execFloatGemmInContext computes row-major C[M, N] = A[M, K] * B[K, N] (with optional transposes)
// for same-dtype Float32/Float64/Float16/BFloat16 buffers, automatically handling pre-Ampere BF16 adaptation.
func (e *Executable) execFloatGemmInContext(
	lhs, rhs, out *Buffer,
	M, N, K int,
	lhsTrans, rhsTrans bool,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	if out.shape.IsZeroSize() {
		return nil
	}
	if K == 0 {
		outPtr, err := out.devicePtrLocked()
		if err != nil {
			return err
		}
		return e.backend.api.MemsetD8Async(outPtr, 0, uintptr(out.shape.ByteSize()), stream)
	}

	dt := lhs.shape.DType
	accDT := dt
	if dt == dtypes.Float16 || dt == dtypes.BFloat16 {
		accDT = dtypes.Float32
	}

	if dt != dtypes.BFloat16 || e.backend.devCtx.Info().SupportsNativeBF16() {
		return e.execCuBLASGemmInContext(lhs, rhs, out, 1, M, N, K, lhsTrans, rhsTrans, accDT, stream)
	}

	// Pre-Ampere (sm_75) BF16 software fallback: convert to FP32, run cuBLAS SGEMM, convert back.
	var temps []*Buffer
	defer func() { e.freeTempsInContext(temps, stream) }()
	aF32, err := e.convertTempInContext(lhs, dtypes.Float32, deviceNum, stream)
	if err != nil {
		return err
	}
	temps = append(temps, aF32)
	bF32, err := e.convertTempInContext(rhs, dtypes.Float32, deviceNum, stream)
	if err != nil {
		return err
	}
	temps = append(temps, bF32)
	cShape := out.shape.Clone()
	cShape.DType = dtypes.Float32
	cF32, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, cShape, stream)
	if err != nil {
		return err
	}
	temps = append(temps, cF32)
	if err := e.execCuBLASGemmInContext(aF32, bF32, cF32, 1, M, N, K, lhsTrans, rhsTrans, dtypes.Float32, stream); err != nil {
		return err
	}
	return e.execConvertDTypeInContext(cF32, out, stream)
}

func (e *Executable) execFusedActivationInContext(node *irNode, in, out *Buffer, stream driver.Stream) error {
	return e.execFusedActivationCfgInContext(node.data.(fusedActivationParams).Cfg, in, out, stream)
}

func (e *Executable) execFusedActivationCfgInContext(cfg compute.ActivationConfig, in, out *Buffer, stream driver.Stream) error {
	if out.shape.IsZeroSize() {
		return nil
	}
	p := fusedActivationParams{Cfg: cfg}
	inPtr, err := in.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	suffix, ok := ptx.DTypeSuffix(out.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedActivation dtype %s", BackendName, out.shape.DType)
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)

	if p.Cfg.Type == compute.ActivationSwiGLU {
		halfDim := uint64(out.shape.Dimensions[out.shape.Rank()-1])
		numRows := uint64(out.shape.Size()) / halfDim
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_swiglu_"+suffix)
		if err != nil {
			return err
		}
		ka.PushUint64(uint64(inPtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(numRows)
		ka.PushUint64(halfDim)
		grid := ptx.Grid1D(uint64(out.shape.Size()), ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	if p.Cfg.Type == compute.ActivationSoftplus && p.Cfg.EffectiveBeta() != 1.0 {
		return e.execFusedSoftplusInContext(in, out, p.Cfg.EffectiveBeta(), stream)
	}

	n := uint64(out.shape.Size())
	var vecElems uint64
	switch out.shape.DType {
	case dtypes.Float32:
		vecElems = 4
	case dtypes.Float16, dtypes.BFloat16:
		vecElems = 8
	}
	if vecElems > 0 && n%vecElems == 0 && uint64(inPtr)%16 == 0 && uint64(outPtr)%16 == 0 {
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_act_vec_"+suffix)
		if err != nil {
			return err
		}
		nVecs := n / vecElems
		ka.PushUint64(uint64(inPtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(nVecs)
		ka.PushUint32(uint32(p.Cfg.Type))
		grid := ptx.Grid1D(nVecs, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_act_"+suffix)
	if err != nil {
		return err
	}
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(n)
	ka.PushUint32(uint32(p.Cfg.Type))
	grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execFusedSoftplusInContext(in, out *Buffer, beta float64, stream driver.Stream) error {
	if out.shape.IsZeroSize() {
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
	suffix, ok := ptx.DTypeSuffix(out.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedActivation(Softplus) dtype %s", BackendName, out.shape.DType)
	}
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)

	n := uint64(out.shape.Size())
	var vecElems uint64
	switch out.shape.DType {
	case dtypes.Float32:
		vecElems = 4
	case dtypes.Float16, dtypes.BFloat16:
		vecElems = 8
	}
	if vecElems > 0 && n%vecElems == 0 && uint64(inPtr)%16 == 0 && uint64(outPtr)%16 == 0 {
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_softplus_vec_"+suffix)
		if err != nil {
			return err
		}
		nVecs := n / vecElems
		ka.PushUint64(uint64(inPtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(nVecs)
		ka.PushFloat32(float32(beta))
		ka.PushFloat32(float32(1.0 / beta))
		grid := ptx.Grid1D(nVecs, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_softplus_"+suffix)
	if err != nil {
		return err
	}
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(n)
	if out.shape.DType == dtypes.Float64 {
		ka.PushFloat64(beta)
		ka.PushFloat64(1.0 / beta)
	} else {
		ka.PushFloat32(float32(beta))
		ka.PushFloat32(float32(1.0 / beta))
	}
	grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execFusedActMulInContext(actType compute.ActivationType, gate, up, out, q8Out *Buffer, q8Mode uint8, stream driver.Stream) (bool, error) {
	if !gate.shape.Equal(up.shape) {
		return false, errors.Errorf("backend %q: FusedActMul input shape mismatch: %s vs %s", BackendName, gate.shape, up.shape)
	}
	n := uint64(out.shape.Size())
	if n == 0 {
		return false, nil
	}
	gatePtr, err := gate.devicePtrLocked()
	if err != nil {
		return false, err
	}
	upPtr, err := up.devicePtrLocked()
	if err != nil {
		return false, err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return false, err
	}
	suffix, ok := ptx.DTypeSuffix(out.shape.DType)
	if !ok {
		return false, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedActMul dtype %s", BackendName, out.shape.DType)
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)

	var vecElems uint64
	switch out.shape.DType {
	case dtypes.Float32:
		vecElems = 4
	case dtypes.Float16, dtypes.BFloat16:
		vecElems = 8
	}
	if vecElems > 0 && n%vecElems == 0 && uint64(gatePtr)%16 == 0 && uint64(upPtr)%16 == 0 && uint64(outPtr)%16 == 0 {
		var q8QsPtr, q8DsPtr, q8BsumsPtr driver.DevicePtr
		kname := "fused_act_mul_vec_" + suffix
		nVecs := n / vecElems
		if q8Out != nil && q8Mode == q8EmitQ8_1 && n%32 == 0 {
			ptr, ptrErr := q8Out.devicePtrLocked()
			if ptrErr != nil {
				return false, ptrErr
			}
			if uint64(ptr)%16 == 0 {
				q8QsPtr = ptr
				q8DsPtr = q8QsPtr + driver.DevicePtr((n+15)&^15)
				kname = "fused_act_mul_vec_q8_" + suffix
			}
		} else if q8Out != nil && q8Mode == q8EmitQ8_K && n%256 == 0 {
			ptr, ptrErr := q8Out.devicePtrLocked()
			if ptrErr != nil {
				return false, ptrErr
			}
			if uint64(ptr)%16 == 0 {
				dOff := (n + 15) &^ 15
				totalSB := n / 256
				bsumsOff := (dOff + totalSB*4 + 15) &^ 15
				q8QsPtr = ptr
				q8DsPtr = ptr + driver.DevicePtr(dOff)
				q8BsumsPtr = ptr + driver.DevicePtr(bsumsOff)
				kname = "fused_act_mul_vec_q8k_" + suffix
				nVecs = n / 8
			}
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
		if err != nil {
			return false, err
		}
		ka.PushUint64(uint64(gatePtr))
		ka.PushUint64(uint64(upPtr))
		ka.PushUint64(uint64(outPtr))
		if q8QsPtr != 0 {
			ka.PushUint64(uint64(q8QsPtr))
			ka.PushUint64(uint64(q8DsPtr))
			if q8BsumsPtr != 0 {
				ka.PushUint64(uint64(q8BsumsPtr))
			}
		}
		ka.PushUint64(nVecs)
		ka.PushUint32(uint32(actType))
		grid := ptx.Grid1D(nVecs, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return q8QsPtr != 0 && err == nil, err
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_act_mul_"+suffix)
	if err != nil {
		return false, err
	}
	ka.PushUint64(uint64(gatePtr))
	ka.PushUint64(uint64(upPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(n)
	ka.PushUint32(uint32(actType))
	grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return false, err
}

func (e *Executable) execFusedActivationVJPInContext(node *irNode, inBufs []*Buffer, out *Buffer, stream driver.Stream) error {
	if out.shape.IsZeroSize() {
		return nil
	}
	p := node.data.(fusedActivationVJPParams)
	var yBuf, xBuf, dOutBuf *Buffer
	idx := 0
	if p.HasY {
		yBuf = inBufs[idx]
		idx++
	}
	if p.HasX {
		xBuf = inBufs[idx]
		idx++
	}
	dOutBuf = inBufs[idx]

	dOutPtr, err := dOutBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	dxPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	suffix, ok := ptx.DTypeSuffix(out.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedActivationVJP dtype %s", BackendName, out.shape.DType)
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)

	if p.Cfg.Type == compute.ActivationSwiGLU {
		xPtr, err := xBuf.devicePtrLocked()
		if err != nil {
			return err
		}
		halfDim := uint64(dOutBuf.shape.Dimensions[dOutBuf.shape.Rank()-1])
		numRows := uint64(dOutBuf.shape.Size()) / halfDim
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_swiglu_vjp_"+suffix)
		if err != nil {
			return err
		}
		ka.PushUint64(uint64(xPtr))
		ka.PushUint64(uint64(dOutPtr))
		ka.PushUint64(uint64(dxPtr))
		ka.PushUint64(numRows)
		ka.PushUint64(halfDim)
		grid := ptx.Grid1D(uint64(dOutBuf.shape.Size()), ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	if p.Cfg.Type == compute.ActivationSoftplus && p.Cfg.EffectiveBeta() != 1.0 {
		xPtr, err := xBuf.devicePtrLocked()
		if err != nil {
			return err
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_softplus_vjp_"+suffix)
		if err != nil {
			return err
		}
		n := uint64(out.shape.Size())
		beta := p.Cfg.EffectiveBeta()
		ka.PushUint64(uint64(xPtr))
		ka.PushUint64(uint64(dOutPtr))
		ka.PushUint64(uint64(dxPtr))
		ka.PushUint64(n)
		if out.shape.DType == dtypes.Float64 {
			ka.PushFloat64(beta)
		} else {
			ka.PushFloat32(float32(beta))
		}
		grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	var srcBuf *Buffer
	var useY uint32
	if !p.Cfg.Type.VJPRequiresInput() && yBuf != nil {
		srcBuf = yBuf
		useY = 1
	} else {
		srcBuf = xBuf
		useY = 0
	}
	srcPtr, err := srcBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_act_vjp_"+suffix)
	if err != nil {
		return err
	}
	n := uint64(out.shape.Size())
	ka.PushUint64(uint64(srcPtr))
	ka.PushUint64(uint64(dOutPtr))
	ka.PushUint64(uint64(dxPtr))
	ka.PushUint64(n)
	ka.PushUint32(uint32(p.Cfg.Type))
	ka.PushUint32(useY)
	grid := ptx.Grid1D(n, ptx.DefaultBlockSize)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execFusedSoftmaxInContext(node *irNode, in, out *Buffer, stream driver.Stream) error {
	if out.shape.IsZeroSize() {
		return nil
	}
	axis := node.data.(fusedSoftmaxParams).axis
	dims := in.shape.Dimensions
	outer := uint64(1)
	for i := range axis {
		outer *= uint64(dims[i])
	}
	axisDim := uint64(dims[axis])
	inner := uint64(1)
	for i := axis + 1; i < len(dims); i++ {
		inner *= uint64(dims[i])
	}

	inPtr, err := in.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}
	suffix, ok := ptx.DTypeSuffix(out.shape.DType)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedSoftmax dtype %s", BackendName, out.shape.DType)
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_softmax_"+suffix)
	if err != nil {
		return err
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(outer)
	ka.PushUint64(axisDim)
	ka.PushUint64(inner)

	grid := cappedGrid(outer * inner)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

// layerNormAxisPlan checks whether axes form a contiguous trailing suffix [rank-len(axes)..rank-1].
// If not, it returns the permutation moving non-norm axes first and norm axes last (in order of axes)
// along with its inverse permutation.
func layerNormAxisPlan(rank int, axes []int) (isTrailing bool, perm, invPerm []int) {
	isTrailing = true
	start := rank - len(axes)
	for i, a := range axes {
		if a != start+i {
			isTrailing = false
			break
		}
	}
	if isTrailing {
		return true, nil, nil
	}
	isNorm := make([]bool, rank)
	for _, a := range axes {
		isNorm[a] = true
	}
	perm = make([]int, 0, rank)
	for d := range rank {
		if !isNorm[d] {
			perm = append(perm, d)
		}
	}
	perm = append(perm, axes...)
	invPerm = make([]int, rank)
	for i, p := range perm {
		invPerm[p] = i
	}
	return false, perm, invPerm
}

// layerNormMidAxes checks whether non-trailing axes form a strictly ascending contiguous middle block
// [a0 .. a1] with a1 < rank-1 (e.g., axes=[1,2] for NHWC spatial LayerNorm [B, H, W, C]).
func layerNormMidAxes(dims []int, axes []int) (outer, normSize, inner uint64, ok bool) {
	if len(axes) == 0 {
		return 0, 0, 0, false
	}
	a0 := axes[0]
	for i, a := range axes {
		if a != a0+i {
			return 0, 0, 0, false
		}
	}
	a1 := axes[len(axes)-1]
	if a1 >= len(dims)-1 {
		return 0, 0, 0, false
	}
	outer, normSize, inner = 1, 1, 1
	for d := range a0 {
		outer *= uint64(dims[d])
	}
	for d := a0; d <= a1; d++ {
		normSize *= uint64(dims[d])
	}
	for d := a1 + 1; d < len(dims); d++ {
		inner *= uint64(dims[d])
	}
	return outer, normSize, inner, inner > 1 && normSize > 0 && outer > 0
}

func (e *Executable) execFusedLayerNormInContext(node *irNode, inBufs []*Buffer, scaledGamma, out, sumOut, q8Out *Buffer, q8Mode uint8, deviceNum compute.DeviceNum, stream driver.Stream) (bool, error) {
	if out.shape.IsZeroSize() {
		return false, nil
	}
	p := node.data.(fusedLayerNormParams)
	if isLayerNormWriteSum(p.ResidualMode) && sumOut == nil {
		return false, errors.Errorf("backend %q: FusedLayerNorm WriteSum requires non-nil sumOut", BackendName)
	}
	xBuf := inBufs[0]
	var gammaBuf, gammaScaleBuf, betaBuf, postGammaBuf, resBuf, resScaleBuf *Buffer
	idx := 1
	if p.HasGamma {
		gammaBuf = inBufs[idx]
		idx++
	}
	if p.HasGammaScale {
		gammaScaleBuf = inBufs[idx]
		idx++
	}
	if p.HasBeta {
		betaBuf = inBufs[idx]
		idx++
	}
	if p.HasPostNormGamma {
		postGammaBuf = inBufs[idx]
		idx++
	}
	if p.ResidualMode != layerNormResidualNone {
		resBuf = inBufs[idx]
		idx++
		if !xBuf.shape.Equal(resBuf.shape) {
			return false, errors.Errorf("backend %q: FusedLayerNorm residual shape mismatch: %s vs %s", BackendName, xBuf.shape, resBuf.shape)
		}
	}
	if p.HasResScale {
		resScaleBuf = inBufs[idx]
		idx++
	}

	// Fast zero-barrier warp-per-group path for pre-gate grouped RMSNorm (Dory2.0 GDP):
	//   y = x * SiLU(z); out = RMSNorm_per_group(y, NumGroups, eps) * gamma.
	if p.ResidualMode == layerNormResidualPreSiLUGateGroup {
		if gammaBuf == nil || resBuf == nil || p.NumGroups <= 0 {
			return false, errors.Errorf("backend %q: FusedLayerNorm PreSiLUGateGroup missing inputs/groups", BackendName)
		}
		totalD := uint64(xBuf.shape.Dimensions[xBuf.shape.Rank()-1])
		numGroups := uint64(p.NumGroups)
		if totalD == 0 || totalD%numGroups != 0 {
			return false, errors.Errorf("backend %q: FusedLayerNorm PreSiLUGateGroup D=%d not divisible by groups=%d", BackendName, totalD, numGroups)
		}
		groupSize := totalD / numGroups
		outer := uint64(xBuf.shape.Size()) / totalD
		totalGroups := outer * numGroups
		if totalGroups == 0 {
			return false, nil
		}
		inPtr, err := xBuf.devicePtrLocked()
		if err != nil {
			return false, err
		}
		gPtr, err := gammaBuf.devicePtrLocked()
		if err != nil {
			return false, err
		}
		zPtr, err := resBuf.devicePtrLocked()
		if err != nil {
			return false, err
		}
		outPtr, err := out.devicePtrLocked()
		if err != nil {
			return false, err
		}
		var gammaIsF32 uint32
		if gammaBuf.shape.DType == dtypes.Float32 && out.shape.DType != dtypes.Float32 {
			gammaIsF32 = 1
		}
		suffix, ok := ptx.DTypeSuffix(out.shape.DType)
		if !ok || out.shape.DType == dtypes.Float64 {
			return false, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLayerNorm PreSiLUGateGroup dtype %s", BackendName, out.shape.DType)
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_layernorm_pre_silu_gate_group_"+suffix)
		if err != nil {
			return false, err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(inPtr))
		ka.PushUint64(uint64(gPtr))
		ka.PushUint64(uint64(zPtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(outer)
		ka.PushUint64(numGroups)
		ka.PushUint64(groupSize)
		ka.PushFloat32(float32(p.Epsilon))
		ka.PushUint32(gammaIsF32)
		const warpsPerBlock = 4
		grid := cappedGrid((totalGroups + warpsPerBlock - 1) / warpsPerBlock)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, warpsPerBlock*32, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return false, err
	}

	// Fast path for fused sandwich-norm: sum = RMSNorm(x, postGamma, eps1, off1) + residual;
	// out = RMSNorm(sum, gamma, eps2, off2).
	if isLayerNormPostNorm(p.ResidualMode) {
		normSize := uint64(xBuf.shape.Dimensions[p.Axes[0]])
		outer := uint64(xBuf.shape.Size()) / normSize
		var vecElems uint64 = 4
		if out.shape.DType != dtypes.Float32 {
			vecElems = 8
		}
		nVecs := normSize / vecElems
		inPtr, err := xBuf.devicePtrLocked()
		if err != nil {
			return false, err
		}
		outPtr, err := out.devicePtrLocked()
		if err != nil {
			return false, err
		}
		resPtr, err := resBuf.devicePtrLocked()
		if err != nil {
			return false, err
		}
		var g1Ptr, g2Ptr, resScalePtr, sumOutPtr driver.DevicePtr
		var hasG1, hasG2 uint32
		if postGammaBuf != nil {
			g1Ptr, err = postGammaBuf.devicePtrLocked()
			if err != nil {
				return false, err
			}
			hasG1 = 1
			if postGammaBuf.shape.DType == dtypes.Float32 && out.shape.DType != dtypes.Float32 {
				hasG1 |= 4
			}
		}
		if gammaBuf != nil {
			g2Ptr, err = gammaBuf.devicePtrLocked()
			if err != nil {
				return false, err
			}
			hasG2 = 1
			if gammaBuf.shape.DType == dtypes.Float32 && out.shape.DType != dtypes.Float32 {
				hasG2 |= 4
			}
		}
		if resScaleBuf != nil {
			resScalePtr, err = resScaleBuf.devicePtrLocked()
			if err != nil {
				return false, err
			}
		}
		if sumOut != nil {
			sumOutPtr, err = sumOut.devicePtrLocked()
			if err != nil {
				return false, err
			}
		}
		suffix, ok := ptx.DTypeSuffix(out.shape.DType)
		if !ok {
			return false, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLayerNorm sandwich dtype %s", BackendName, out.shape.DType)
		}
		kname := "fused_layernorm_sandwich_" + suffix
		var q8QsPtr, q8DsPtr, q8BsumsPtr driver.DevicePtr
		if q8Out != nil && q8Mode == q8EmitQ8_1 && outer == 1 && normSize%32 == 0 {
			ptr, ptrErr := q8Out.devicePtrLocked()
			if ptrErr != nil {
				return false, ptrErr
			}
			if uint64(ptr)%16 == 0 {
				q8QsPtr = ptr
				q8DsPtr = q8QsPtr + driver.DevicePtr((normSize+15)&^15)
				kname = "fused_layernorm_sandwich_q8_" + suffix
			}
		} else if q8Out != nil && q8Mode == q8EmitQ8_K && normSize%256 == 0 {
			ptr, ptrErr := q8Out.devicePtrLocked()
			if ptrErr != nil {
				return false, ptrErr
			}
			if uint64(ptr)%16 == 0 {
				totalElems := outer * normSize
				dOff := (totalElems + 15) &^ 15
				totalSB := totalElems / 256
				bsumsOff := (dOff + totalSB*4 + 15) &^ 15
				q8QsPtr = ptr
				q8DsPtr = ptr + driver.DevicePtr(dOff)
				q8BsumsPtr = ptr + driver.DevicePtr(bsumsOff)
				kname = "fused_layernorm_sandwich_q8k_" + suffix
			}
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
		if err != nil {
			return false, err
		}
		hardMax := uint64(1024)
		if out.shape.DType != dtypes.Float32 {
			hardMax = 512
		}
		alignT := uint64(32)
		if q8BsumsPtr != 0 && out.shape.DType == dtypes.Float32 {
			alignT = 64
		}
		minThreads := (((nVecs + 3) / 4) + alignT - 1) / alignT * alignT
		bt := ((nVecs + alignT - 1) / alignT) * alignT
		maxCap := uint64(256)
		if outer <= 64 {
			maxCap = hardMax
		}
		if maxCap < minThreads {
			maxCap = minThreads
		}
		if bt > maxCap {
			bt = maxCap
		}
		if bt > hardMax {
			bt = hardMax
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(inPtr))
		ka.PushUint64(uint64(g1Ptr))
		ka.PushUint64(uint64(g2Ptr))
		ka.PushUint64(uint64(resPtr))
		ka.PushUint64(uint64(resScalePtr))
		ka.PushUint64(uint64(outPtr))
		ka.PushUint64(uint64(sumOutPtr))
		if q8QsPtr != 0 {
			ka.PushUint64(uint64(q8QsPtr))
			ka.PushUint64(uint64(q8DsPtr))
			if q8BsumsPtr != 0 {
				ka.PushUint64(uint64(q8BsumsPtr))
			}
		}
		ka.PushUint64(outer)
		ka.PushUint64(nVecs)
		ka.PushFloat32(float32(p.PostNormEpsilon))
		ka.PushFloat32(float32(p.PostNormGammaOffset))
		ka.PushFloat32(float32(p.Epsilon))
		ka.PushFloat32(float32(p.GammaOffset))
		ka.PushUint32(hasG1)
		ka.PushUint32(hasG2)
		err = e.backend.api.LaunchKernel(fn, cappedGrid(outer), 1, 1, uint32(bt), 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return q8QsPtr != 0 && err == nil, err
	}

	var temps []*Buffer
	defer func() { e.freeTempsInContext(temps, stream) }()

	if p.HasGammaScale && gammaBuf != nil && gammaScaleBuf != nil {
		if scaledGamma != nil {
			gammaBuf = scaledGamma
		} else {
			normSz := gammaBuf.shape.Size()
			gDT := gammaBuf.shape.DType
			gShape := shapes.Make(gDT, normSz)
			g1D, err := gammaBuf.aliasWithShapeLocked(gShape)
			if err != nil {
				return false, err
			}
			temps = append(temps, g1D)
			s1D, err := gammaScaleBuf.aliasWithShapeLocked(shapes.Make(gammaScaleBuf.shape.DType, normSz))
			if err != nil {
				return false, err
			}
			temps = append(temps, s1D)
			sWork := s1D
			if gammaScaleBuf.shape.DType != gDT {
				sConv, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, gShape, stream)
				if err != nil {
					return false, err
				}
				temps = append(temps, sConv)
				if err := e.execConvertDTypeInContext(s1D, sConv, stream); err != nil {
					return false, err
				}
				sWork = sConv
			}
			gEff, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, gShape, stream)
			if err != nil {
				return false, err
			}
			temps = append(temps, gEff)
			if err := e.execBinaryInContext(compute.OpTypeMul, g1D, sWork, gEff, stream); err != nil {
				return false, err
			}
			gammaBuf = gEff
		}
	}

	isTrailing, perm, invPerm := layerNormAxisPlan(xBuf.shape.Rank(), p.Axes)
	if !isTrailing && sumOut != nil {
		return false, errors.Errorf("backend %q: FusedLayerNorm ResidualPreWriteSum requires trailing normalization axis", BackendName)
	}
	// Fast zero-transpose direct split-S FP32 kernel for contiguous middle axes (e.g., NHWC spatial axes=[1,2]).
	if !isTrailing && !p.IsL2Norm && !p.HasOutputScale && p.ResidualMode <= layerNormResidualPost && (out.shape.DType == dtypes.Float32 || out.shape.DType == dtypes.Float16 || out.shape.DType == dtypes.BFloat16) {
		if midOuter, midNorm, midInner, ok := layerNormMidAxes(xBuf.shape.Dimensions, p.Axes); ok {
			inPtr, err := xBuf.devicePtrLocked()
			if err != nil {
				return false, err
			}
			outPtr, err := out.devicePtrLocked()
			if err != nil {
				return false, err
			}
			var gammaPtr, betaPtr, resPtr driver.DevicePtr
			var hasGamma, hasBeta, isRMS uint32
			if gammaBuf != nil {
				gammaPtr, err = gammaBuf.devicePtrLocked()
				if err != nil {
					return false, err
				}
				hasGamma = 1
				if gammaBuf.shape.DType == dtypes.Float32 && out.shape.DType != dtypes.Float32 {
					hasGamma |= 4
				}
			}
			if betaBuf != nil {
				betaPtr, err = betaBuf.devicePtrLocked()
				if err != nil {
					return false, err
				}
				hasBeta = 1
				if betaBuf.shape.DType == dtypes.Float32 && out.shape.DType != dtypes.Float32 {
					hasBeta |= 4
				}
			}
			if resBuf != nil {
				resPtr, err = resBuf.devicePtrLocked()
				if err != nil {
					return false, err
				}
			}
			if p.IsRMSNorm {
				isRMS = 1
			}
			gridX := uint32((midInner + 31) / 32)
			gridY := uint32(min(midOuter, uint64(65535)))
			// Single-pass register-cached kernel for Float32 when midNorm <= 256 (zero stats alloc/memset).
			if out.shape.DType == dtypes.Float32 && midNorm <= 256 {
				fnReg, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_layernorm_mid_reg_f32")
				if err != nil {
					return false, err
				}
				ka := arena.GetKernelArgs()
				defer arena.PutKernelArgs(ka)
				ka.PushUint64(uint64(inPtr))
				ka.PushUint64(uint64(gammaPtr))
				ka.PushUint64(uint64(betaPtr))
				ka.PushUint64(uint64(resPtr))
				ka.PushUint64(uint64(outPtr))
				ka.PushUint64(midOuter)
				ka.PushUint64(midNorm)
				ka.PushUint64(midInner)
				ka.PushFloat32(float32(p.Epsilon))
				ka.PushFloat32(float32(p.GammaOffset))
				ka.PushUint32(hasGamma)
				ka.PushUint32(hasBeta)
				ka.PushUint32(isRMS)
				ka.PushUint32(p.ResidualMode)
				err = e.backend.api.LaunchKernel(fnReg, gridX, gridY, 1, 32, 16, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				return false, err
			}
			// Split Norm across gridZ so high-SM GPUs saturate even when Outer*gridX is small (e.g. B=32, C=32).
			baseBlocks := uint64(gridX) * uint64(gridY)
			splitS := uint32(1)
			if midNorm >= 128 && baseBlocks < 512 {
				want := (512 + baseBlocks - 1) / baseBlocks
				maxSplits := midNorm / 64
				if want > maxSplits {
					want = maxSplits
				}
				if want > 32 {
					want = 32
				}
				if want > 1 {
					splitS = uint32(want)
				}
			}
			statsBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dtypes.Float32, int(midOuter*midInner*3)), stream)
			if err != nil {
				return false, err
			}
			temps = append(temps, statsBuf)
			statsPtr, err := statsBuf.devicePtrLocked()
			if err != nil {
				return false, err
			}
			if splitS > 1 {
				if err := e.backend.api.MemsetD8Async(statsPtr, 0, uintptr(statsBuf.shape.ByteSize()), stream); err != nil {
					return false, err
				}
			}
			suffix, _ := ptx.DTypeSuffix(out.shape.DType)
			fnStats, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_layernorm_mid_stats_"+suffix)
			if err != nil {
				return false, err
			}
			ka := arena.GetKernelArgs()
			ka.PushUint64(uint64(inPtr))
			ka.PushUint64(uint64(resPtr))
			ka.PushUint64(uint64(statsPtr))
			ka.PushUint64(midOuter)
			ka.PushUint64(midNorm)
			ka.PushUint64(midInner)
			ka.PushUint32(isRMS)
			ka.PushUint32(p.ResidualMode)
			err = e.backend.api.LaunchKernel(fnStats, gridX, gridY, splitS, 32, 8, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			arena.PutKernelArgs(ka)
			if err != nil {
				return false, err
			}

			fnApply, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_layernorm_mid_apply_"+suffix)
			if err != nil {
				return false, err
			}
			ka2 := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka2)
			ka2.PushUint64(uint64(inPtr))
			ka2.PushUint64(uint64(gammaPtr))
			ka2.PushUint64(uint64(betaPtr))
			ka2.PushUint64(uint64(resPtr))
			ka2.PushUint64(uint64(statsPtr))
			ka2.PushUint64(uint64(outPtr))
			ka2.PushUint64(midOuter)
			ka2.PushUint64(midNorm)
			ka2.PushUint64(midInner)
			ka2.PushFloat32(float32(p.Epsilon))
			ka2.PushFloat32(float32(p.GammaOffset))
			ka2.PushUint32(hasGamma)
			ka2.PushUint32(hasBeta)
			ka2.PushUint32(isRMS)
			ka2.PushUint32(p.ResidualMode)
			err = e.backend.api.LaunchKernel(fnApply, gridX, gridY, splitS, 32, 8, 1, 0, stream, ka2.ParamsPtr())
			runtime.KeepAlive(ka2)
			return false, err
		}
	}

	workIn := xBuf
	workRes := resBuf
	workOut := out
	if !isTrailing {
		var err error
		workIn, err = e.transposeTempInContext(xBuf, perm, deviceNum, stream)
		if err != nil {
			return false, err
		}
		temps = append(temps, workIn)
		if resBuf != nil {
			workRes, err = e.transposeTempInContext(resBuf, perm, deviceNum, stream)
			if err != nil {
				return false, err
			}
			temps = append(temps, workRes)
		}
		workOut, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, workIn.shape, stream)
		if err != nil {
			return false, err
		}
		temps = append(temps, workOut)
	}

	normSize := uint64(1)
	for _, a := range p.Axes {
		normSize *= uint64(xBuf.shape.Dimensions[a])
	}
	outer := uint64(xBuf.shape.Size()) / normSize

	inPtr, err := workIn.devicePtrLocked()
	if err != nil {
		return false, err
	}
	outPtr, err := workOut.devicePtrLocked()
	if err != nil {
		return false, err
	}
	var gammaPtr, betaPtr, resPtr, sumOutPtr driver.DevicePtr
	var hasGamma, hasBeta uint32
	if gammaBuf != nil {
		gammaPtr, err = gammaBuf.devicePtrLocked()
		if err != nil {
			return false, err
		}
		hasGamma = 1
		if gammaBuf.shape.DType == dtypes.Float32 && out.shape.DType != dtypes.Float32 {
			hasGamma |= 4
		}
	}
	if betaBuf != nil {
		betaPtr, err = betaBuf.devicePtrLocked()
		if err != nil {
			return false, err
		}
		hasBeta = 1
		if betaBuf.shape.DType == dtypes.Float32 && out.shape.DType != dtypes.Float32 {
			hasBeta |= 4
		}
	}
	if workRes != nil {
		resPtr, err = workRes.devicePtrLocked()
		if err != nil {
			return false, err
		}
	}
	if sumOut != nil {
		sumOutPtr, err = sumOut.devicePtrLocked()
		if err != nil {
			return false, err
		}
	}

	suffix, ok := ptx.DTypeSuffix(out.shape.DType)
	if !ok {
		return false, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLayerNorm dtype %s", BackendName, out.shape.DType)
	}

	var isRMS uint32
	if p.IsL2Norm {
		isRMS = 2
	} else if p.IsRMSNorm {
		isRMS = 1
	}
	gammaOffset := p.GammaOffset
	if p.HasOutputScale && hasGamma == 0 {
		hasGamma = 2
		gammaOffset = p.OutputScale
	}

	// Fast 128-bit vectorized register-cached paths for F32 (4 elems/vec) and F16/BF16 (8 elems/vec).
	var vecElems uint64
	switch out.shape.DType {
	case dtypes.Float32:
		vecElems = 4
	case dtypes.Float16, dtypes.BFloat16:
		vecElems = 8
	}
	aligned := uint64(inPtr)%16 == 0 && uint64(outPtr)%16 == 0 &&
		((hasGamma&3) != 1 || uint64(gammaPtr)%16 == 0) &&
		((hasBeta&1) == 0 || uint64(betaPtr)%16 == 0) &&
		(p.ResidualMode == layerNormResidualNone || uint64(resPtr)%16 == 0) &&
		(sumOut == nil || uint64(sumOutPtr)%16 == 0)
	if vecElems > 0 && aligned && normSize > 0 && normSize%vecElems == 0 {
		nVecs := normSize / vecElems
		maxVecs := uint64(4096)
		hardMax := uint64(1024)
		if out.shape.DType != dtypes.Float32 {
			maxVecs = 2048
			hardMax = 512
		}
		if nVecs <= maxVecs {
			var kname string
			var grid, block uint32
			var q8QsPtr, q8DsPtr, q8BsumsPtr driver.DevicePtr
			if nVecs <= 64 && q8Out == nil {
				kname = "fused_layernorm_warp_" + suffix
				grid = warpGridForOutputs(outer)
				block = ptx.QuantWarpBlockSize
			} else {
				kname = "fused_layernorm_block_" + suffix
				if q8Out != nil && isTrailing && q8Mode == q8EmitQ8_1 && normSize%32 == 0 {
					ptr, ptrErr := q8Out.devicePtrLocked()
					if ptrErr != nil {
						return false, ptrErr
					}
					if uint64(ptr)%16 == 0 {
						totalElems := outer * normSize
						q8QsPtr = ptr
						q8DsPtr = q8QsPtr + driver.DevicePtr((totalElems+15)&^15)
						kname = "fused_layernorm_block_q8_" + suffix
					}
				} else if q8Out != nil && isTrailing && q8Mode == q8EmitQ8_K && normSize%256 == 0 {
					ptr, ptrErr := q8Out.devicePtrLocked()
					if ptrErr != nil {
						return false, ptrErr
					}
					if uint64(ptr)%16 == 0 {
						totalElems := outer * normSize
						dOff := (totalElems + 15) &^ 15
						totalSB := totalElems / 256
						bsumsOff := (dOff + totalSB*4 + 15) &^ 15
						q8QsPtr = ptr
						q8DsPtr = ptr + driver.DevicePtr(dOff)
						q8BsumsPtr = ptr + driver.DevicePtr(bsumsOff)
						kname = "fused_layernorm_block_q8k_" + suffix
					}
				}
				grid = cappedGrid(outer)
				alignT := uint64(32)
				if q8BsumsPtr != 0 && out.shape.DType == dtypes.Float32 {
					alignT = 64
				}
				// Minimum multiple of alignT threads keeping <= 4 vecs/thread (reg[4][VEC]).
				minThreads := (((nVecs + 3) / 4) + alignT - 1) / alignT * alignT
				bt := ((nVecs + alignT - 1) / alignT) * alignT
				maxCap := uint64(256)
				if outer <= 64 {
					maxCap = hardMax
				}
				if maxCap < minThreads {
					maxCap = minThreads
				}
				if bt > maxCap {
					bt = maxCap
				}
				if bt > hardMax {
					bt = hardMax
				}
				block = uint32(bt)
			}
			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
			if err != nil {
				return false, err
			}
			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			ka.PushUint64(uint64(inPtr))
			ka.PushUint64(uint64(gammaPtr))
			ka.PushUint64(uint64(betaPtr))
			ka.PushUint64(uint64(resPtr))
			ka.PushUint64(uint64(outPtr))
			ka.PushUint64(uint64(sumOutPtr))
			if q8QsPtr != 0 {
				ka.PushUint64(uint64(q8QsPtr))
				ka.PushUint64(uint64(q8DsPtr))
				if q8BsumsPtr != 0 {
					ka.PushUint64(uint64(q8BsumsPtr))
				}
			}
			ka.PushUint64(outer)
			ka.PushUint64(nVecs)
			ka.PushFloat64(p.Epsilon)
			ka.PushFloat64(gammaOffset)
			ka.PushUint32(hasGamma)
			ka.PushUint32(hasBeta)
			ka.PushUint32(isRMS)
			ka.PushUint32(p.ResidualMode)
			err = e.backend.api.LaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			if err != nil {
				return false, err
			}
			if !isTrailing {
				spec, err := buildTransposeStridedSpec("FusedLayerNorm transpose", workOut.shape.Dimensions, out.shape.Dimensions, invPerm)
				if err != nil {
					return false, err
				}
				return false, e.launchStridedKernelInContext("strided_copy", workOut, out, uint64(out.shape.Size()), spec, stream)
			}
			return q8QsPtr != 0, nil
		}
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_layernorm_"+suffix)
	if err != nil {
		return false, err
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(gammaPtr))
	ka.PushUint64(uint64(betaPtr))
	ka.PushUint64(uint64(resPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(uint64(sumOutPtr))
	ka.PushUint64(outer)
	ka.PushUint64(normSize)
	ka.PushFloat64(p.Epsilon)
	ka.PushFloat64(gammaOffset)
	ka.PushUint32(hasGamma)
	ka.PushUint32(hasBeta)
	ka.PushUint32(isRMS)
	ka.PushUint32(p.ResidualMode)

	grid := cappedGrid(outer)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	if err != nil {
		return false, err
	}

	if !isTrailing {
		spec, err := buildTransposeStridedSpec("FusedLayerNorm transpose", workOut.shape.Dimensions, out.shape.Dimensions, invPerm)
		if err != nil {
			return false, err
		}
		return false, e.launchStridedKernelInContext("strided_copy", workOut, out, uint64(out.shape.Size()), spec, stream)
	}
	return false, nil
}

func (e *Executable) execFusedLayerNormVJPInContext(node *irNode, inBufs []*Buffer, deviceNum compute.DeviceNum, stream driver.Stream) ([]*Buffer, error) {
	p := node.data.(fusedLayerNormVJPParams)
	xBuf := inBufs[0]
	dyBuf := inBufs[1]
	var gammaBuf, betaBuf *Buffer
	idx := 2
	if p.hasGamma {
		gammaBuf = inBufs[idx]
		idx++
	}
	if p.hasBeta {
		betaBuf = inBufs[idx]
	}

	dxBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, xBuf.shape, stream)
	if err != nil {
		return nil, err
	}
	outBufs := []*Buffer{dxBuf}
	cleanupOuts := func() {
		for _, ob := range outBufs {
			_ = ob.finalizeOnStreamInContextLocked(stream)
		}
	}

	var dGammaBuf, dBetaBuf *Buffer
	if p.hasGamma {
		dGammaBuf, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, gammaBuf.shape, stream)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		outBufs = append(outBufs, dGammaBuf)
	}
	if p.hasBeta {
		dBetaBuf, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, betaBuf.shape, stream)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		outBufs = append(outBufs, dBetaBuf)
	}

	if xBuf.shape.IsZeroSize() {
		for _, ob := range outBufs {
			if ob.shape.ByteSize() > 0 {
				ptr, err := ob.devicePtrLocked()
				if err != nil {
					cleanupOuts()
					return nil, err
				}
				if err := e.backend.api.MemsetD8Async(ptr, 0, uintptr(ob.shape.ByteSize()), stream); err != nil {
					cleanupOuts()
					return nil, err
				}
			}
		}
		return outBufs, nil
	}

	var temps []*Buffer
	defer func() { e.freeTempsInContext(temps, stream) }()

	isTrailing, perm, invPerm := layerNormAxisPlan(xBuf.shape.Rank(), p.axes)
	// Fast zero-transpose split-S FP32 VJP for Float32 contiguous middle axes (e.g., NHWC spatial axes=[1,2]).
	if !isTrailing && xBuf.shape.DType == dtypes.Float32 {
		if midOuter, midNorm, midInner, ok := layerNormMidAxes(xBuf.shape.Dimensions, p.axes); ok {
			xPtr, err := xBuf.devicePtrLocked()
			if err != nil {
				cleanupOuts()
				return nil, err
			}
			dyPtr, err := dyBuf.devicePtrLocked()
			if err != nil {
				cleanupOuts()
				return nil, err
			}
			dxPtr, err := dxBuf.devicePtrLocked()
			if err != nil {
				cleanupOuts()
				return nil, err
			}
			var gammaPtr, dGammaPtr, dBetaPtr driver.DevicePtr
			var hasGamma, hasDGamma, hasDBeta, isRMS uint32
			if gammaBuf != nil {
				gammaPtr, err = gammaBuf.devicePtrLocked()
				if err != nil {
					cleanupOuts()
					return nil, err
				}
				hasGamma = 1
			}
			if dGammaBuf != nil {
				dGammaPtr, err = dGammaBuf.devicePtrLocked()
				if err != nil {
					cleanupOuts()
					return nil, err
				}
				if err := e.backend.api.MemsetD8Async(dGammaPtr, 0, uintptr(dGammaBuf.shape.ByteSize()), stream); err != nil {
					cleanupOuts()
					return nil, err
				}
				hasDGamma = 1
			}
			if dBetaBuf != nil {
				dBetaPtr, err = dBetaBuf.devicePtrLocked()
				if err != nil {
					cleanupOuts()
					return nil, err
				}
				if err := e.backend.api.MemsetD8Async(dBetaPtr, 0, uintptr(dBetaBuf.shape.ByteSize()), stream); err != nil {
					cleanupOuts()
					return nil, err
				}
				hasDBeta = 1
			}
			if p.isRMSNorm {
				isRMS = 1
			}
			gridX := uint32((midInner + 31) / 32)
			gridY := uint32(min(midOuter, uint64(65535)))
			if midNorm <= 256 {
				fnReg, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_layernorm_vjp_mid_reg_f32")
				if err != nil {
					cleanupOuts()
					return nil, err
				}
				ka := arena.GetKernelArgs()
				ka.PushUint64(uint64(xPtr))
				ka.PushUint64(uint64(dyPtr))
				ka.PushUint64(uint64(gammaPtr))
				ka.PushUint64(uint64(dxPtr))
				ka.PushUint64(uint64(dGammaPtr))
				ka.PushUint64(uint64(dBetaPtr))
				ka.PushUint64(midOuter)
				ka.PushUint64(midNorm)
				ka.PushUint64(midInner)
				ka.PushFloat32(float32(p.epsilon))
				ka.PushFloat32(float32(p.gammaOffset))
				ka.PushUint32(hasGamma)
				ka.PushUint32(hasDGamma)
				ka.PushUint32(hasDBeta)
				ka.PushUint32(isRMS)
				err = e.backend.api.LaunchKernel(fnReg, gridX, gridY, 1, 32, 16, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				arena.PutKernelArgs(ka)
				if err != nil {
					cleanupOuts()
					return nil, err
				}
				return outBufs, nil
			}
			baseBlocks := uint64(gridX) * uint64(gridY)
			splitS := uint32(1)
			if midNorm >= 128 && baseBlocks < 512 {
				want := (512 + baseBlocks - 1) / baseBlocks
				maxSplits := midNorm / 64
				if want > maxSplits {
					want = maxSplits
				}
				if want > 32 {
					want = 32
				}
				if want > 1 {
					splitS = uint32(want)
				}
			}
			statsBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dtypes.Float32, int(midOuter*midInner*5)), stream)
			if err != nil {
				cleanupOuts()
				return nil, err
			}
			temps = append(temps, statsBuf)
			statsPtr, err := statsBuf.devicePtrLocked()
			if err != nil {
				cleanupOuts()
				return nil, err
			}
			if splitS > 1 {
				if err := e.backend.api.MemsetD8Async(statsPtr, 0, uintptr(statsBuf.shape.ByteSize()), stream); err != nil {
					cleanupOuts()
					return nil, err
				}
			}
			fnStats, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_layernorm_vjp_mid_stats_f32")
			if err != nil {
				cleanupOuts()
				return nil, err
			}
			ka := arena.GetKernelArgs()
			ka.PushUint64(uint64(xPtr))
			ka.PushUint64(uint64(dyPtr))
			ka.PushUint64(uint64(gammaPtr))
			ka.PushUint64(uint64(statsPtr))
			ka.PushUint64(midOuter)
			ka.PushUint64(midNorm)
			ka.PushUint64(midInner)
			ka.PushFloat32(float32(p.gammaOffset))
			ka.PushUint32(hasGamma)
			ka.PushUint32(isRMS)
			err = e.backend.api.LaunchKernel(fnStats, gridX, gridY, splitS, 32, 8, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			arena.PutKernelArgs(ka)
			if err != nil {
				cleanupOuts()
				return nil, err
			}

			fnApply, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_layernorm_vjp_mid_apply_f32")
			if err != nil {
				cleanupOuts()
				return nil, err
			}
			ka2 := arena.GetKernelArgs()
			ka2.PushUint64(uint64(xPtr))
			ka2.PushUint64(uint64(dyPtr))
			ka2.PushUint64(uint64(gammaPtr))
			ka2.PushUint64(uint64(statsPtr))
			ka2.PushUint64(uint64(dxPtr))
			ka2.PushUint64(uint64(dGammaPtr))
			ka2.PushUint64(uint64(dBetaPtr))
			ka2.PushUint64(midOuter)
			ka2.PushUint64(midNorm)
			ka2.PushUint64(midInner)
			ka2.PushFloat32(float32(p.epsilon))
			ka2.PushFloat32(float32(p.gammaOffset))
			ka2.PushUint32(hasGamma)
			ka2.PushUint32(hasDGamma)
			ka2.PushUint32(hasDBeta)
			ka2.PushUint32(isRMS)
			err = e.backend.api.LaunchKernel(fnApply, gridX, gridY, splitS, 32, 8, 1, 0, stream, ka2.ParamsPtr())
			runtime.KeepAlive(ka2)
			arena.PutKernelArgs(ka2)
			if err != nil {
				cleanupOuts()
				return nil, err
			}
			return outBufs, nil
		}
	}

	workX := xBuf
	workDY := dyBuf
	workDX := dxBuf
	if !isTrailing {
		workX, err = e.transposeTempInContext(xBuf, perm, deviceNum, stream)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		temps = append(temps, workX)
		workDY, err = e.transposeTempInContext(dyBuf, perm, deviceNum, stream)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		temps = append(temps, workDY)
		workDX, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, workX.shape, stream)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		temps = append(temps, workDX)
	}

	normSize := uint64(1)
	for _, a := range p.axes {
		normSize *= uint64(xBuf.shape.Dimensions[a])
	}
	outer := uint64(xBuf.shape.Size()) / normSize

	xPtr, err := workX.devicePtrLocked()
	if err != nil {
		cleanupOuts()
		return nil, err
	}
	dyPtr, err := workDY.devicePtrLocked()
	if err != nil {
		cleanupOuts()
		return nil, err
	}
	dxPtr, err := workDX.devicePtrLocked()
	if err != nil {
		cleanupOuts()
		return nil, err
	}
	var gammaPtr driver.DevicePtr
	var hasGamma uint32
	if gammaBuf != nil {
		gammaPtr, err = gammaBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		hasGamma = 1
	}

	suffix, ok := ptx.DTypeSuffix(xBuf.shape.DType)
	if !ok {
		cleanupOuts()
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedLayerNormVJP dtype %s", BackendName, xBuf.shape.DType)
	}
	fnDX, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_layernorm_vjp_dx_"+suffix)
	if err != nil {
		cleanupOuts()
		return nil, err
	}

	var isRMS uint32
	if p.isRMSNorm {
		isRMS = 1
	}

	// Fast vectorized Float32 LayerNorm/RMSNorm VJP path: register-cached float4 dx + coalesced
	// 2D multi-block dGamma/dBeta (eliminates double-precision smem and uncoalesced stride-C reads).
	useFastF32VJP := xBuf.shape.DType == dtypes.Float32 &&
		normSize > 0 && normSize <= 4096 && normSize%4 == 0 &&
		uint64(xPtr)%16 == 0 && uint64(dyPtr)%16 == 0 && uint64(dxPtr)%16 == 0 &&
		(gammaBuf == nil || uint64(gammaPtr)%16 == 0)
	if useFastF32VJP {
		var f32MeanPtr, f32InvStdPtr driver.DevicePtr
		if p.hasGamma || p.hasBeta {
			mBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dtypes.Float32, int(outer)), stream)
			if err != nil {
				cleanupOuts()
				return nil, err
			}
			temps = append(temps, mBuf)
			sBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dtypes.Float32, int(outer)), stream)
			if err != nil {
				cleanupOuts()
				return nil, err
			}
			temps = append(temps, sBuf)
			f32MeanPtr, _ = mBuf.devicePtrLocked()
			f32InvStdPtr, _ = sBuf.devicePtrLocked()
		}
		fnFastDX, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_layernorm_vjp_dx_block_f32")
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		ka := arena.GetKernelArgs()
		ka.PushUint64(uint64(xPtr))
		ka.PushUint64(uint64(dyPtr))
		ka.PushUint64(uint64(gammaPtr))
		ka.PushUint64(uint64(dxPtr))
		ka.PushUint64(uint64(f32MeanPtr))
		ka.PushUint64(uint64(f32InvStdPtr))
		ka.PushUint64(outer)
		ka.PushUint64(normSize)
		ka.PushFloat32(float32(p.epsilon))
		ka.PushFloat32(float32(p.gammaOffset))
		ka.PushUint32(hasGamma)
		ka.PushUint32(isRMS)
		err = e.backend.api.LaunchKernel(fnFastDX, cappedGrid(outer), 1, 1, 256, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		arena.PutKernelArgs(ka)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		if p.hasGamma || p.hasBeta {
			var dGammaPtr, dBetaPtr driver.DevicePtr
			var hasBeta uint32
			gridX := uint32((normSize + 31) / 32)
			gridY := uint32(min(uint64(256), max(uint64(1), (outer+31)/32)))
			if dGammaBuf != nil {
				dGammaPtr, err = dGammaBuf.devicePtrLocked()
				if err != nil {
					cleanupOuts()
					return nil, err
				}
				if gridY > 1 {
					if err := e.backend.api.MemsetD8Async(dGammaPtr, 0, uintptr(normSize*4), stream); err != nil {
						cleanupOuts()
						return nil, err
					}
				}
			}
			if dBetaBuf != nil {
				dBetaPtr, err = dBetaBuf.devicePtrLocked()
				if err != nil {
					cleanupOuts()
					return nil, err
				}
				hasBeta = 1
				if gridY > 1 {
					if err := e.backend.api.MemsetD8Async(dBetaPtr, 0, uintptr(normSize*4), stream); err != nil {
						cleanupOuts()
						return nil, err
					}
				}
			}
			fnFastGB, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_layernorm_vjp_gb_tiled_f32")
			if err != nil {
				cleanupOuts()
				return nil, err
			}
			ka2 := arena.GetKernelArgs()
			ka2.PushUint64(uint64(xPtr))
			ka2.PushUint64(uint64(dyPtr))
			ka2.PushUint64(uint64(f32MeanPtr))
			ka2.PushUint64(uint64(f32InvStdPtr))
			ka2.PushUint64(uint64(dGammaPtr))
			ka2.PushUint64(uint64(dBetaPtr))
			ka2.PushUint64(outer)
			ka2.PushUint64(normSize)
			ka2.PushUint32(hasGamma)
			ka2.PushUint32(hasBeta)
			err = e.backend.api.LaunchKernel(fnFastGB, gridX, gridY, 1, 32, 8, 1, 0, stream, ka2.ParamsPtr())
			runtime.KeepAlive(ka2)
			arena.PutKernelArgs(ka2)
			if err != nil {
				cleanupOuts()
				return nil, err
			}
		}
		if !isTrailing {
			spec, err := buildTransposeStridedSpec("FusedLayerNormVJP transpose", workDX.shape.Dimensions, dxBuf.shape.Dimensions, invPerm)
			if err != nil {
				cleanupOuts()
				return nil, err
			}
			if err := e.launchStridedKernelInContext("strided_copy", workDX, dxBuf, uint64(dxBuf.shape.Size()), spec, stream); err != nil {
				cleanupOuts()
				return nil, err
			}
		}
		return outBufs, nil
	}

	var rowMeanBuf, rowInvStdBuf *Buffer
	var rowMeanPtr, rowInvStdPtr driver.DevicePtr
	if p.hasGamma || p.hasBeta {
		rowMeanBuf, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dtypes.Float64, int(outer)), stream)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		temps = append(temps, rowMeanBuf)
		rowInvStdBuf, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dtypes.Float64, int(outer)), stream)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		temps = append(temps, rowInvStdBuf)
		rowMeanPtr, err = rowMeanBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		rowInvStdPtr, err = rowInvStdBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
	}

	ka := arena.GetKernelArgs()
	ka.PushUint64(uint64(xPtr))
	ka.PushUint64(uint64(dyPtr))
	ka.PushUint64(uint64(gammaPtr))
	ka.PushUint64(uint64(dxPtr))
	ka.PushUint64(uint64(rowMeanPtr))
	ka.PushUint64(uint64(rowInvStdPtr))
	ka.PushUint64(outer)
	ka.PushUint64(normSize)
	ka.PushFloat64(p.epsilon)
	ka.PushFloat64(p.gammaOffset)
	ka.PushUint32(hasGamma)
	ka.PushUint32(isRMS)
	err = e.backend.api.LaunchKernel(fnDX, cappedGrid(outer), 1, 1, 256, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	arena.PutKernelArgs(ka)
	if err != nil {
		cleanupOuts()
		return nil, err
	}

	if p.hasGamma || p.hasBeta {
		var dGammaPtr, dBetaPtr driver.DevicePtr
		var hasBeta uint32
		if dGammaBuf != nil {
			dGammaPtr, err = dGammaBuf.devicePtrLocked()
			if err != nil {
				cleanupOuts()
				return nil, err
			}
		}
		if dBetaBuf != nil {
			dBetaPtr, err = dBetaBuf.devicePtrLocked()
			if err != nil {
				cleanupOuts()
				return nil, err
			}
			hasBeta = 1
		}
		fnGB, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_layernorm_vjp_gb_"+suffix)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		ka2 := arena.GetKernelArgs()
		ka2.PushUint64(uint64(xPtr))
		ka2.PushUint64(uint64(dyPtr))
		ka2.PushUint64(uint64(rowMeanPtr))
		ka2.PushUint64(uint64(rowInvStdPtr))
		ka2.PushUint64(uint64(dGammaPtr))
		ka2.PushUint64(uint64(dBetaPtr))
		ka2.PushUint64(outer)
		ka2.PushUint64(normSize)
		ka2.PushUint32(hasGamma)
		ka2.PushUint32(hasBeta)
		err = e.backend.api.LaunchKernel(fnGB, cappedGrid(normSize), 1, 1, 256, 1, 1, 0, stream, ka2.ParamsPtr())
		runtime.KeepAlive(ka2)
		arena.PutKernelArgs(ka2)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
	}

	if !isTrailing {
		spec, err := buildTransposeStridedSpec("FusedLayerNormVJP transpose", workDX.shape.Dimensions, dxBuf.shape.Dimensions, invPerm)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		if err := e.launchStridedKernelInContext("strided_copy", workDX, dxBuf, uint64(dxBuf.shape.Size()), spec, stream); err != nil {
			cleanupOuts()
			return nil, err
		}
	}
	return outBufs, nil
}

func (e *Executable) execFusedDenseInContext(node *irNode, inBufs []*Buffer, scaledW, scaledBias, out *Buffer, deviceNum compute.DeviceNum, stream driver.Stream) error {
	if out.shape.IsZeroSize() {
		return nil
	}
	p := node.data.(fusedDenseParams)
	xBuf := inBufs[0]
	wBuf := inBufs[1]
	inIdx := 2
	var biasBuf, colScaleBuf, resBuf, mulGateBuf *Buffer
	if p.HasBias {
		biasBuf = inBufs[inIdx]
		inIdx++
	}
	if p.HasColScale {
		colScaleBuf = inBufs[inIdx]
		inIdx++
	}
	if p.HasResidual {
		resBuf = inBufs[inIdx]
		inIdx++
	}
	if p.HasMulGate {
		mulGateBuf = inBufs[inIdx]
		inIdx++
	}

	K := xBuf.shape.Dimensions[xBuf.shape.Rank()-1]
	M := xBuf.shape.Size() / K
	N := wBuf.shape.Size() / K
	rhsTrans := p.Options.WeightLayout == compute.DenseLayoutOutputsInput

	var temps []*Buffer
	defer func() { e.freeTempsInContext(temps, stream) }()

	// If a trailing channel-scale Mul was fused, prefer compile-time pre-folded W'/bias',
	// or fold into W/bias at runtime when M >> K (and non-FP16 to avoid FP16 overflow).
	// Otherwise keep colScaleBuf for the fused post-GEMM scale+residual epilogue.
	pendingColScale := colScaleBuf
	if colScaleBuf != nil {
		if scaledW != nil && (!p.HasBias || scaledBias != nil) {
			wBuf = scaledW
			biasBuf = scaledBias
			pendingColScale = nil
		} else if xBuf.shape.DType != dtypes.Float16 && K*4 < M {
			wTmp, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, wBuf.shape, stream)
			if err != nil {
				return err
			}
			temps = append(temps, wTmp)
			rows, cols := wBuf.shape.Dimensions[0], wBuf.shape.Dimensions[1]
			if err := e.launchScaleColsInContext(wBuf, colScaleBuf, wTmp, rows, cols, rhsTrans, stream); err != nil {
				return err
			}
			wBuf = wTmp
			if biasBuf != nil {
				bTmp, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, biasBuf.shape, stream)
				if err != nil {
					return err
				}
				temps = append(temps, bTmp)
				if err := e.launchScaleColsInContext(biasBuf, colScaleBuf, bTmp, 1, N, false, stream); err != nil {
					return err
				}
				biasBuf = bTmp
			}
			pendingColScale = nil
		}
	}

	gemmResBuf := resBuf
	if pendingColScale != nil {
		// Apply residual after scaling in launchScaleResInContext.
		gemmResBuf = nil
	}

	// Fast Pure-PTX 128-bit M=1..8 GEMV/Small-M GEMM path for half-precision (FP16/BF16)
	// row-major [N, K] weights: streams W once at peak HBM bandwidth (~1.6 TB/s on RTX 5090),
	// eliminates cuBLASLt small-M launch overhead (e.g. speculative verification M=2..8), and
	// fuses bias, colScale, residual, activation, and mulGate in registers with zero extra kernels.
	dt := xBuf.shape.DType
	customSoftplus := p.Options.Activation.Type == compute.ActivationSoftplus && p.Options.Activation.EffectiveBeta() != 1.0
	if M >= 1 && M <= 8 && rhsTrans && (dt == dtypes.Float16 || dt == dtypes.BFloat16) &&
		wBuf.shape.DType == dt && out.shape.DType == dt &&
		K%8 == 0 && N > 0 &&
		p.Options.Activation.Type != compute.ActivationSwiGLU && !customSoftplus {
		xPtr, xErr := xBuf.devicePtrLocked()
		wPtr, wErr := wBuf.devicePtrLocked()
		outPtr, oErr := out.devicePtrLocked()
		if xErr == nil && wErr == nil && oErr == nil && (uint64(xPtr)|uint64(wPtr))%16 == 0 {
			var biasPtr, scalePtr, resPtr, mulGatePtr driver.DevicePtr
			epOK := true
			if biasBuf != nil {
				if biasBuf.shape.DType != dt {
					epOK = false
				} else if bp, err := biasBuf.devicePtrLocked(); err == nil {
					biasPtr = bp
				} else {
					epOK = false
				}
			}
			if pendingColScale != nil {
				if pendingColScale.shape.DType != dt {
					epOK = false
				} else if sp, err := pendingColScale.devicePtrLocked(); err == nil {
					scalePtr = sp
				} else {
					epOK = false
				}
			}
			if resBuf != nil {
				if resBuf.shape.DType != dt || resBuf.shape.Size() != M*N {
					epOK = false
				} else if rp, err := resBuf.devicePtrLocked(); err == nil {
					resPtr = rp
				} else {
					epOK = false
				}
			}
			if mulGateBuf != nil {
				if mulGateBuf.shape.DType != dt || mulGateBuf.shape.Size() != M*N {
					epOK = false
				} else if mp, err := mulGateBuf.devicePtrLocked(); err == nil {
					mulGatePtr = mp
				} else {
					epOK = false
				}
			}
			if epOK {
				suffix := "bf16"
				if dt == dtypes.Float16 {
					suffix = "f16"
				}
				kVec := uint64(K / 8)
				var kname string
				var gridX, blockDim uint32
				if M == 1 {
					if (kVec >= 512 && N <= 4096) || (kVec >= 256 && N <= 512) {
						// 8-warp (256-thread) cooperative K-split, 1 row/CTA: hits peak HBM bandwidth
						// on wide-K projections (down_proj K=6144..12288, N<=4096) and small-N adapters
						// (N=256, K=3072).
						blockDim = 256
						kname = "fused_half_gemv_m1_k8_r1_" + suffix
						gridX = uint32(N)
					} else if kVec >= 256 || (kVec >= 128 && N <= 512) {
						// 4-warp (128-thread) cooperative K-split, 1 row/CTA: maximizes SM occupancy
						// on K>=2048 projections (up_proj, out_proj, lm_head) and small-N medium-K.
						blockDim = 128
						kname = "fused_half_gemv_m1_k4_r1_" + suffix
						gridX = uint32(N)
					} else if kVec >= 128 && N <= 4096 {
						// 2-warp (64-thread) cooperative K-split, 1 row/CTA: matches K=1536 (kVec=192=3*64)
						// with zero tail waste and 4096..8192 active warps (q_proj).
						blockDim = 64
						kname = "fused_half_gemv_m1_k2_r1_" + suffix
						gridX = uint32(N)
					} else {
						rowsPerWarp := uint64(2)
						kname = "fused_half_gemv_m1_r2_" + suffix
						if N < 1024 {
							rowsPerWarp = 1
							kname = "fused_half_gemv_m1_r1_" + suffix
						}
						warpsNeeded := (uint64(N) + rowsPerWarp - 1) / rowsPerWarp
						warpsPerBlock := uint32(2)
						if warpsNeeded >= 1024 {
							warpsPerBlock = 4
						}
						blockDim = warpsPerBlock * 32
						gridX = uint32((warpsNeeded + uint64(warpsPerBlock) - 1) / uint64(warpsPerBlock))
					}
					fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
					if err != nil {
						return err
					}
					ka := arena.GetKernelArgs()
					defer arena.PutKernelArgs(ka)
					ka.PushUint64(uint64(xPtr))
					ka.PushUint64(uint64(wPtr))
					ka.PushUint64(uint64(biasPtr))
					ka.PushUint64(uint64(scalePtr))
					ka.PushUint64(uint64(resPtr))
					ka.PushUint64(uint64(mulGatePtr))
					ka.PushUint64(uint64(outPtr))
					ka.PushUint64(uint64(N))
					ka.PushUint64(kVec)
					ka.PushUint32(uint32(p.Options.Activation.Type))
					err = e.backend.api.LaunchKernel(fn, gridX, 1, 1, blockDim, 1, 1, 0, stream, ka.ParamsPtr())
					runtime.KeepAlive(ka)
					return err
				}

				// M in [2, 8] small-batch bandwidth-bound half GEMM with fused in-register epilogue.
				if (kVec >= 512 && N <= 4096) || (kVec >= 256 && N <= 512) {
					blockDim = 256
					kname = "fused_half_gemm_small_m_k8_" + suffix
					gridX = uint32(N)
				} else if kVec >= 256 || (kVec >= 128 && N <= 512) {
					blockDim = 128
					kname = "fused_half_gemm_small_m_k4_" + suffix
					gridX = uint32(N)
				} else if kVec >= 128 && N <= 4096 {
					blockDim = 64
					kname = "fused_half_gemm_small_m_k2_" + suffix
					gridX = uint32(N)
				} else {
					kname = "fused_half_gemm_small_m_r1_" + suffix
					warpsPerBlock := uint32(4)
					if N < 512 {
						warpsPerBlock = 2
					}
					blockDim = warpsPerBlock * 32
					gridX = uint32((uint64(N) + uint64(warpsPerBlock) - 1) / uint64(warpsPerBlock))
				}
				fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
				if err != nil {
					return err
				}
				ka := arena.GetKernelArgs()
				defer arena.PutKernelArgs(ka)
				ka.PushUint64(uint64(xPtr))
				ka.PushUint64(uint64(wPtr))
				ka.PushUint64(uint64(biasPtr))
				ka.PushUint64(uint64(scalePtr))
				ka.PushUint64(uint64(resPtr))
				ka.PushUint64(uint64(mulGatePtr))
				ka.PushUint64(uint64(outPtr))
				ka.PushUint64(uint64(M))
				ka.PushUint64(uint64(N))
				ka.PushUint64(kVec)
				ka.PushUint32(uint32(p.Options.Activation.Type))
				err = e.backend.api.LaunchKernel(fn, gridX, 1, 1, blockDim, 1, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				return err
			}
		}
	}

	applyMulGate := func() error {
		if mulGateBuf == nil {
			return nil
		}
		return e.execBinaryInContext(compute.OpTypeMul, out, mulGateBuf, out, stream)
	}

	// Fast path: fuse GEMM + bias + residual (beta=1.0) + ReLU/GELU in a single cuBLASLt Tensor Core call.
	if biasBuf != nil || gemmResBuf != nil || p.Options.Activation.Type != compute.ActivationNone {
		accDT := xBuf.shape.DType
		if accDT == dtypes.Float16 || accDT == dtypes.BFloat16 {
			accDT = dtypes.Float32
		}
		handled, err := e.tryExecCuBLASLtGemmEpilogueInContext(
			xBuf, wBuf, out, biasBuf, gemmResBuf,
			M, N, K,
			false, rhsTrans,
			accDT, p.Options.Activation.Type,
			stream,
		)
		if err != nil {
			return err
		}
		if handled {
			if pendingColScale != nil {
				if err := e.launchScaleResInContext(out, pendingColScale, resBuf, M, N, stream); err != nil {
					return err
				}
			}
			return applyMulGate()
		}
		// When bias (or residual) is present and the activation is not natively supported by cuBLASLt
		// (e.g., exact FP32 GELU, SiLU), prefer cuBLASLt GEMM+Bias[+Res] followed by zero-modulo 128-bit
		// FusedActivation over legacy cublasGemmEx + fused_bias_act.
		if (biasBuf != nil || gemmResBuf != nil) && p.Options.Activation.Type != compute.ActivationNone {
			handledBias, err := e.tryExecCuBLASLtGemmEpilogueInContext(
				xBuf, wBuf, out, biasBuf, gemmResBuf,
				M, N, K,
				false, rhsTrans,
				accDT, compute.ActivationNone,
				stream,
			)
			if err != nil {
				return err
			}
			if handledBias {
				if err := e.execFusedActivationCfgInContext(p.Options.Activation, out, out, stream); err != nil {
					return err
				}
				return applyMulGate()
			}
		}
	}

	if err := e.execFloatGemmInContext(xBuf, wBuf, out, M, N, K, false, rhsTrans, deviceNum, stream); err != nil {
		return err
	}

	if pendingColScale != nil {
		if biasBuf != nil {
			if err := e.launchConvBiasActInContext(out, biasBuf, nil, M, N, compute.ActivationNone, 0.3, stream); err != nil {
				return err
			}
		}
		if err := e.launchScaleResInContext(out, pendingColScale, resBuf, M, N, stream); err != nil {
			return err
		}
		return applyMulGate()
	}

	if biasBuf == nil && resBuf == nil && p.Options.Activation.Type == compute.ActivationNone {
		return applyMulGate()
	}

	if biasBuf == nil && resBuf == nil && customSoftplus {
		if err := e.execFusedSoftplusInContext(out, out, p.Options.Activation.EffectiveBeta(), stream); err != nil {
			return err
		}
		return applyMulGate()
	}
	epilogueAct := p.Options.Activation.Type
	if customSoftplus {
		epilogueAct = compute.ActivationNone
	}

	if err := e.launchConvBiasActInContext(out, biasBuf, resBuf, M, N, epilogueAct, 0.3, stream); err != nil {
		return err
	}
	if customSoftplus {
		if err := e.execFusedSoftplusInContext(out, out, p.Options.Activation.EffectiveBeta(), stream); err != nil {
			return err
		}
	}
	return applyMulGate()
}

func (e *Executable) execFusedDenseVJPInContext(node *irNode, inBufs []*Buffer, deviceNum compute.DeviceNum, stream driver.Stream, forkSched *graphForkScheduler) ([]*Buffer, error) {
	p := node.data.(fusedDenseVJPParams)
	xBuf := inBufs[0]
	wBuf := inBufs[1]
	yBuf := inBufs[2]
	dOutBuf := inBufs[3]
	var biasBuf *Buffer
	if p.hasBias {
		biasBuf = inBufs[4]
	}

	// When capturing a multi-stream CUDA Graph with ActivationNone and dedicated bwdCuBLASHandle
	// on forkStreams[0] (stream 1), run dW and dBias on stream 1 concurrently with stream 0's
	// backward pass (dx stays on stream 0).
	dwStream := stream
	forkDW := false
	if forkSched != nil && p.options.Activation.Type == compute.ActivationNone &&
		len(node.multiOutputs) >= 2 {
		lane := e.backend.laneForStream(stream)
		if lane != nil && lane.bwdCuBLASHandle != 0 && len(lane.forkStreams) > 0 &&
			!forkSched.feedsHeavyNode(node.multiOutputs[1].id) &&
			(!p.hasBias || (len(node.multiOutputs) >= 3 && !forkSched.feedsHeavyNode(node.multiOutputs[2].id))) {
			if err := forkSched.syncStreamFrom(1, 0); err == nil {
				dwStream = lane.forkStreams[0]
				forkDW = true
				forkSched.markNodeReadOnStream(node.inputs[0], 1)
				forkSched.markNodeReadOnStream(node.inputs[3], 1)
			}
		}
	}

	dxBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, xBuf.shape, stream)
	if err != nil {
		return nil, err
	}
	dWBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, wBuf.shape, dwStream)
	if err != nil {
		_ = dxBuf.finalizeOnStreamInContextLocked(stream)
		return nil, err
	}
	outBufs := []*Buffer{dxBuf, dWBuf}
	cleanupOuts := func() {
		_ = dxBuf.finalizeOnStreamInContextLocked(stream)
		_ = dWBuf.finalizeOnStreamInContextLocked(dwStream)
		if len(outBufs) >= 3 {
			_ = outBufs[2].finalizeOnStreamInContextLocked(dwStream)
		}
	}
	var dBiasBuf *Buffer
	if p.hasBias {
		dBiasBuf, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, biasBuf.shape, dwStream)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		outBufs = append(outBufs, dBiasBuf)
	}

	var temps []*Buffer
	defer func() { e.freeTempsInContext(temps, stream) }()

	K := xBuf.shape.Dimensions[xBuf.shape.Rank()-1]
	M := 0
	if K > 0 {
		M = xBuf.shape.Size() / K
	}
	N := 0
	if K > 0 {
		N = wBuf.shape.Size() / K
	}

	// Step 1: dZ = dOutput * act'(y).
	dZBuf := dOutBuf
	if p.options.Activation.Type != compute.ActivationNone && !dOutBuf.shape.IsZeroSize() {
		dZBuf, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, dOutBuf.shape, stream)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		temps = append(temps, dZBuf)
		yPtr, err := yBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		dOutPtr, err := dOutBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		dZPtr, err := dZBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		suffix, ok := ptx.DTypeSuffix(dOutBuf.shape.DType)
		if !ok {
			cleanupOuts()
			return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedDenseVJP dtype %s", BackendName, dOutBuf.shape.DType)
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_act_vjp_"+suffix)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		ka := arena.GetKernelArgs()
		total := uint64(dOutBuf.shape.Size())
		ka.PushUint64(uint64(yPtr))
		ka.PushUint64(uint64(dOutPtr))
		ka.PushUint64(uint64(dZPtr))
		ka.PushUint64(total)
		ka.PushUint32(uint32(p.options.Activation.Type))
		ka.PushUint32(1) // use_y = 1
		err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		arena.PutKernelArgs(ka)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
	}

	// Step 2: dx and dWeight via cuBLAS GEMM.
	if p.options.WeightLayout == compute.DenseLayoutInputOutputs {
		// W is [K, N]: dx[M, K] = dZ[M, N] @ W^T[N, K]; dW[K, N] = x^T[K, M] @ dZ[M, N].
		if err := e.execFloatGemmInContext(dZBuf, wBuf, dxBuf, M, K, N, false, true, deviceNum, stream); err != nil {
			cleanupOuts()
			return nil, err
		}
		if err := e.execFloatGemmInContext(xBuf, dZBuf, dWBuf, K, N, M, true, false, deviceNum, dwStream); err != nil {
			cleanupOuts()
			return nil, err
		}
	} else {
		// W is [N, K]: dx[M, K] = dZ[M, N] @ W[N, K]; dW[N, K] = dZ^T[N, M] @ x[M, K].
		if err := e.execFloatGemmInContext(dZBuf, wBuf, dxBuf, M, K, N, false, false, deviceNum, stream); err != nil {
			cleanupOuts()
			return nil, err
		}
		if err := e.execFloatGemmInContext(dZBuf, xBuf, dWBuf, N, K, M, true, false, deviceNum, dwStream); err != nil {
			cleanupOuts()
			return nil, err
		}
	}

	// Step 3: dBias[N] = sum_{m=0..M-1} dZ[m, n].
	if p.hasBias && !dBiasBuf.shape.IsZeroSize() {
		dZPtr, err := dZBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		dBiasPtr, err := dBiasBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		// Fast 2D coalesced multi-block leading-axis reduction for Float32 with large M
		// (avoids uncoalesced stride-N reads and low SM occupancy in fused_sum_rows_f32).
		if dBiasBuf.shape.DType == dtypes.Float32 && M >= 64 {
			fnLead, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleReduce, "reduce_sum_leading_f32")
			if err != nil {
				cleanupOuts()
				return nil, err
			}
			gridX := uint32((uint64(N) + 31) / 32)
			gridY := uint32(min(uint64(256), max(uint64(1), (uint64(M)+31)/32)))
			if gridY > 1 {
				if err := e.backend.api.MemsetD8Async(dBiasPtr, 0, uintptr(dBiasBuf.shape.ByteSize()), dwStream); err != nil {
					cleanupOuts()
					return nil, err
				}
			}
			ka := arena.GetKernelArgs()
			ka.PushUint64(uint64(dZPtr))
			ka.PushUint64(uint64(dBiasPtr))
			ka.PushUint64(uint64(M))
			ka.PushUint64(uint64(N))
			err = e.backend.api.LaunchKernel(fnLead, gridX, gridY, 1, 32, 8, 1, 0, dwStream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			arena.PutKernelArgs(ka)
			if err != nil {
				cleanupOuts()
				return nil, err
			}
			if forkDW {
				forkSched.markProjectionOnStream(node.multiOutputs[1].id, 1)
				forkSched.markProjectionOnStream(node.multiOutputs[2].id, 1)
			}
			return outBufs, nil
		}
		suffix, ok := ptx.DTypeSuffix(dBiasBuf.shape.DType)
		if !ok {
			cleanupOuts()
			return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedDenseVJP bias dtype %s", BackendName, dBiasBuf.shape.DType)
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_sum_rows_"+suffix)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		ka := arena.GetKernelArgs()
		ka.PushUint64(uint64(dZPtr))
		ka.PushUint64(uint64(dBiasPtr))
		ka.PushUint64(uint64(M))
		ka.PushUint64(uint64(N))
		err = e.backend.api.LaunchKernel(fn, cappedGrid(uint64(N)), 1, 1, 256, 1, 1, 0, dwStream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		arena.PutKernelArgs(ka)
		if err != nil {
			cleanupOuts()
			return nil, err
		}
	}
	if forkDW {
		forkSched.markProjectionOnStream(node.multiOutputs[1].id, 1)
		if p.hasBias && len(node.multiOutputs) >= 3 {
			forkSched.markProjectionOnStream(node.multiOutputs[2].id, 1)
		}
	}
	return outBufs, nil
}

func computeSDPAExtraStrides(s shapes.Shape, axesLayout compute.AttentionAxesLayout) (bStride, hStride, sStride, kvStride uint64) {
	dims := s.Dimensions
	strides := ptx.RowMajorStrides(dims)
	switch s.Rank() {
	case 4:
		if axesLayout == compute.AttentionAxesLayoutBSHD {
			if dims[0] > 1 {
				bStride = uint64(strides[0])
			}
			if dims[1] > 1 {
				sStride = uint64(strides[1])
			}
			if dims[2] > 1 {
				hStride = uint64(strides[2])
			}
			if dims[3] > 1 {
				kvStride = uint64(strides[3])
			}
		} else {
			if dims[0] > 1 {
				bStride = uint64(strides[0])
			}
			if dims[1] > 1 {
				hStride = uint64(strides[1])
			}
			if dims[2] > 1 {
				sStride = uint64(strides[2])
			}
			if dims[3] > 1 {
				kvStride = uint64(strides[3])
			}
		}
	case 3:
		if dims[0] > 1 {
			bStride = uint64(strides[0])
		}
		if dims[1] > 1 {
			sStride = uint64(strides[1])
		}
		if dims[2] > 1 {
			kvStride = uint64(strides[2])
		}
	case 2:
		if dims[0] > 1 {
			sStride = uint64(strides[0])
		}
		if dims[1] > 1 {
			kvStride = uint64(strides[1])
		}
	}
	return
}

func (e *Executable) execFusedSDPAInContext(node *irNode, inBufs []*Buffer, out *Buffer, deviceNum compute.DeviceNum, stream driver.Stream) error {
	if out.shape.IsZeroSize() {
		return nil
	}
	p := node.data.(fusedSDPAParams)
	qBuf, kBuf, vBuf := inBufs[0], inBufs[1], inBufs[2]
	next := 3
	var maskBuf, qLenBuf, kvLenBuf, biasBuf *Buffer
	if p.HasMask {
		maskBuf = inBufs[next]
		next++
	}
	if p.HasSeqLens {
		qLenBuf = inBufs[next]
		kvLenBuf = inBufs[next+1]
		next += 2
	}
	if p.HasBias {
		biasBuf = inBufs[next]
	}

	qDims := qBuf.shape.Dimensions
	kDims := kBuf.shape.Dimensions
	var batchSize, headDim, seqLen, kvLen, numHeads, numKVHeads uint64
	var qBatchStride, qHeadStride, qSeqStride uint64
	var kvBatchStride, kvHeadStride, kvSeqStride uint64
	if qBuf.shape.Rank() == 3 {
		// 3D BHSD view: [B*H, S, D] x [B*KVH, KV, D] -> treated as [1, B*H, S, D].
		batchSize = 1
		numHeads = uint64(qDims[0])
		seqLen = uint64(qDims[1])
		headDim = uint64(qDims[2])
		numKVHeads = uint64(kDims[0])
		kvLen = uint64(kDims[1])
		qSeqStride = headDim
		qHeadStride = seqLen * headDim
		qBatchStride = numHeads * qHeadStride
		kvSeqStride = headDim
		kvHeadStride = kvLen * headDim
		kvBatchStride = numKVHeads * kvHeadStride
	} else {
		batchSize = uint64(qDims[0])
		headDim = uint64(qDims[3])
		if p.AxesLayout == compute.AttentionAxesLayoutBSHD {
			seqLen = uint64(qDims[1])
			numHeads = uint64(qDims[2])
			kvLen = uint64(kDims[1])
			numKVHeads = uint64(kDims[2])
			qHeadStride = headDim
			qSeqStride = numHeads * headDim
			qBatchStride = seqLen * qSeqStride
			kvHeadStride = headDim
			kvSeqStride = numKVHeads * headDim
			kvBatchStride = kvLen * kvSeqStride
		} else {
			numHeads = uint64(qDims[1])
			seqLen = uint64(qDims[2])
			numKVHeads = uint64(kDims[1])
			kvLen = uint64(kDims[2])
			qSeqStride = headDim
			qHeadStride = seqLen * headDim
			qBatchStride = numHeads * qHeadStride
			kvSeqStride = headDim
			kvHeadStride = kvLen * headDim
			kvBatchStride = numKVHeads * kvHeadStride
		}
	}
	if headDim > ptx.SDPAMaxHeadDim {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedScaledDotProductAttention headDim %d exceeds max %d", BackendName, headDim, ptx.SDPAMaxHeadDim)
	}

	scale := p.Scale
	if scale == 0 {
		scale = 1.0 / math.Sqrt(float64(headDim))
	}

	spec := ptx.SDPASpec{
		BatchSize:     batchSize,
		NumHeads:      numHeads,
		NumKVHeads:    numKVHeads,
		SeqLen:        seqLen,
		KVLen:         kvLen,
		HeadDim:       headDim,
		QBatchStride:  qBatchStride,
		QHeadStride:   qHeadStride,
		QSeqStride:    qSeqStride,
		KVBatchStride: kvBatchStride,
		KVHeadStride:  kvHeadStride,
		KVSeqStride:   kvSeqStride,
		Scale:         scale,
	}
	if p.Causal {
		spec.Causal = 1
	}

	var maskPtr, biasPtr, qLenPtr, kvLenPtr driver.DevicePtr
	var err error
	if maskBuf != nil {
		maskPtr, err = maskBuf.devicePtrLocked()
		if err != nil {
			return err
		}
		if maskBuf.shape.DType == dtypes.Bool {
			spec.MaskMode = 1
		} else {
			spec.MaskMode = 2
		}
		spec.MaskBatchStride, spec.MaskHeadStride, spec.MaskSeqStride, spec.MaskKVStride = computeSDPAExtraStrides(maskBuf.shape, p.AxesLayout)
	}
	if biasBuf != nil {
		biasPtr, err = biasBuf.devicePtrLocked()
		if err != nil {
			return err
		}
		spec.HasBias = 1
		spec.BiasBatchStride, spec.BiasHeadStride, spec.BiasSeqStride, spec.BiasKVStride = computeSDPAExtraStrides(biasBuf.shape, p.AxesLayout)
	}
	if qLenBuf != nil {
		qLenPtr, err = qLenBuf.devicePtrLocked()
		if err != nil {
			return err
		}
		kvLenPtr, err = kvLenBuf.devicePtrLocked()
		if err != nil {
			return err
		}
		spec.HasSeqLens = 1
	}

	qPtr, err := qBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	kPtr, err := kBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	vPtr, err := vBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}

	outDT := out.shape.DType
	// Fast Ampere+ (sm_80+) Tensor-Core FlashAttention-2 kernels:
	// - Direct BSHD/BHSD/3D-BHSD loads & stores (zero layout transposes), zero score VRAM traffic,
	//   exact causal upper-triangle skip, and cooperative Bool-mask tile skip (sliding window / padded KV).
	// - For small seqLen (speculative verification, DFlash2 drafting, chunked decode) or low-CTA
	//   long-KV shapes where standard BM=64 per-head FA2 wastes tile rows / KV bandwidth or
	//   under-utilizes SMs, uses GQA-packed Split-KV FA2 (packing G*seqLen into BR=64 tiles per
	//   KV head and splitting kvLen across up to 128 CTAs with Stage-2 fused_sdpa_splitkv_reduce_*).
	if seqLen >= 2 && kvLen > 0 && headDim > 0 && numKVHeads > 0 && numHeads%numKVHeads == 0 &&
		numHeads <= 65535 && batchSize <= 65535 &&
		e.backend.devCtx.Info().SupportsInt8TensorCore() {
		var fa2Tag, reduceSuffix string
		var fa2BC uint64
		switch outDT {
		case dtypes.Float32:
			if e.backend.cfg.tf32 {
				reduceSuffix = "f32"
				if headDim <= 64 {
					fa2Tag, fa2BC = "d64_f32", 64
				} else if headDim <= 128 {
					fa2Tag, fa2BC = "d128_f32", 32
				}
			}
		case dtypes.Float16:
			reduceSuffix = "f16"
			if headDim <= 64 {
				fa2Tag, fa2BC = "d64_f16", 64
			} else if headDim <= 128 {
				fa2Tag, fa2BC = "d128_f16", 64
			} else if headDim <= 256 {
				fa2Tag, fa2BC = "d256_f16", 32
			}
		case dtypes.BFloat16:
			reduceSuffix = "bf16"
			if headDim <= 64 {
				fa2Tag, fa2BC = "d64_bf16", 64
			} else if headDim <= 128 {
				fa2Tag, fa2BC = "d128_bf16", 64
			} else if headDim <= 256 {
				fa2Tag, fa2BC = "d256_bf16", 32
			}
		}
		if fa2Tag != "" {
			numSMs := uint64(max(1, e.backend.devCtx.Info().MultiprocessorCount))
			groupSize := numHeads / numKVHeads
			stdCTAs := ((seqLen + 63) / 64) * numHeads * batchSize
			qTilesGQA := (seqLen*groupSize + 63) / 64
			totalGroupsGQA := batchSize * numKVHeads * qTilesGQA
			totalRows := batchSize * numHeads * seqLen

			// Keep seqLen == 1 on the specialized FlashDecoding GQA vec path; use GQA-packed
			// Split-KV FA2 for half-precision seqLen >= 2 (speculative verify blockSize=2..16,
			// draft catchup S=2, chunked decode) and Float32 seqLen >= 2 when totalRows > 64
			// (exceeding FlashDecoding SplitKV's 64-row cap) so K/V are read once per KV head
			// across all seqLen*groupSize queries and kvLen splits saturate SMs.
			minSeqGQA := uint64(5)
			if outDT != dtypes.Float32 || totalRows > 64 {
				minSeqGQA = 2
			}
			useGQASplitKV := seqLen >= minSeqGQA && totalGroupsGQA <= 65535 &&
				((seqLen < 64 && (groupSize > 1 || stdCTAs < numSMs)) || (stdCTAs < numSMs && kvLen >= 256))
			if useGQASplitKV {
				gqaTag := fa2Tag
				gqaBC := fa2BC
				// For half-precision D=128, BC=64 can under-saturate SMs on small-block GQA
				// (e.g. S=5, GQA=16, KV=2048 -> 4*32=128 CTAs < 170 SMs). Switch to BC=32
				// when BC=64 produces fewer than numSMs total CTAs.
				if seqLen <= 6 && (fa2Tag == "d128_f16" || fa2Tag == "d128_bf16") &&
					totalGroupsGQA*((kvLen+63)/64) < numSMs {
					gqaBC = 32
					if fa2Tag == "d128_f16" {
						gqaTag = "d128_bc32_f16"
					} else {
						gqaTag = "d128_bc32_bf16"
					}
				}
				numKVTiles := (kvLen + gqaBC - 1) / gqaBC
				numSplits := uint64(1)
				if totalGroupsGQA < numSMs*2 && numKVTiles >= 2 {
					want := (numSMs*2 + totalGroupsGQA - 1) / totalGroupsGQA
					const maxSplitKVScratchBytes uint64 = 32 << 20
					rowBytes := totalRows * headDim * 4
					maxByMem := uint64(128)
					if rowBytes > 0 {
						maxByMem = min(uint64(128), maxSplitKVScratchBytes/rowBytes)
					}
					if sk := min(want, min(numKVTiles, maxByMem)); sk >= 2 {
						tilesPerSplit := (numKVTiles + sk - 1) / sk
						numSplits = (numKVTiles + tilesPerSplit - 1) / tilesPerSplit
					}
				}
				fnFA2GQA, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleSDPAFA2, "sdpa_fa2_gqa_splitkv_"+gqaTag)
				if err != nil {
					return err
				}
				if numSplits >= 2 {
					scratchBuf, partOutPtr, partMaxPtr, partSumPtr, err := e.allocSDPASplitKVScratchInContext(totalRows, numSplits, headDim, deviceNum, stream)
					if err != nil {
						return err
					}
					defer func() { _ = scratchBuf.finalizeOnStreamInContextLocked(stream) }()

					fn2, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_sdpa_splitkv_reduce_"+reduceSuffix)
					if err != nil {
						return err
					}

					ka := arena.GetKernelArgs()
					defer arena.PutKernelArgs(ka)
					ka.PushUint64(uint64(qPtr))
					ka.PushUint64(uint64(kPtr))
					ka.PushUint64(uint64(vPtr))
					ka.PushUint64(uint64(maskPtr))
					ka.PushUint64(uint64(biasPtr))
					ka.PushUint64(uint64(qLenPtr))
					ka.PushUint64(uint64(kvLenPtr))
					ka.PushUint64(uint64(partOutPtr))
					ka.PushUint64(uint64(partMaxPtr))
					ka.PushUint64(uint64(partSumPtr))
					ka.PushUint64(uint64(outPtr))
					ka.PushUint32(uint32(numSplits))
					arena.PushValue(ka, spec)
					if err = e.backend.api.LaunchKernel(fnFA2GQA, uint32(numSplits), uint32(totalGroupsGQA), 1, 128, 1, 1, 0, stream, ka.ParamsPtr()); err != nil {
						runtime.KeepAlive(ka)
						return err
					}
					runtime.KeepAlive(ka)

					ka.Reset()
					ka.PushUint64(uint64(partOutPtr))
					ka.PushUint64(uint64(partMaxPtr))
					ka.PushUint64(uint64(partSumPtr))
					ka.PushUint64(uint64(outPtr))
					ka.PushUint32(uint32(numSplits))
					arena.PushValue(ka, spec)
					err = e.backend.api.LaunchKernel(fn2, uint32(totalRows), 1, 1, ptx.SDPABlockSize, 1, 1, 0, stream, ka.ParamsPtr())
					runtime.KeepAlive(ka)
					return err
				}
				// Single-split GQA-packed FA2 (writes directly to out, zero scratch).
				ka := arena.GetKernelArgs()
				defer arena.PutKernelArgs(ka)
				ka.PushUint64(uint64(qPtr))
				ka.PushUint64(uint64(kPtr))
				ka.PushUint64(uint64(vPtr))
				ka.PushUint64(uint64(maskPtr))
				ka.PushUint64(uint64(biasPtr))
				ka.PushUint64(uint64(qLenPtr))
				ka.PushUint64(uint64(kvLenPtr))
				ka.PushUint64(0)
				ka.PushUint64(0)
				ka.PushUint64(0)
				ka.PushUint64(uint64(outPtr))
				ka.PushUint32(1)
				arena.PushValue(ka, spec)
				err = e.backend.api.LaunchKernel(fnFA2GQA, 1, uint32(totalGroupsGQA), 1, 128, 1, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				return err
			}

			if seqLen >= 16 {
				fnFA2, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleSDPAFA2, "sdpa_fa2_"+fa2Tag)
				if err != nil {
					return err
				}
				ka := arena.GetKernelArgs()
				defer arena.PutKernelArgs(ka)
				ka.PushUint64(uint64(qPtr))
				ka.PushUint64(uint64(kPtr))
				ka.PushUint64(uint64(vPtr))
				ka.PushUint64(uint64(maskPtr))
				ka.PushUint64(uint64(biasPtr))
				ka.PushUint64(uint64(qLenPtr))
				ka.PushUint64(uint64(kvLenPtr))
				ka.PushUint64(uint64(outPtr))
				arena.PushValue(ka, spec)
				gridX := uint32((seqLen + 63) / 64)
				err = e.backend.api.LaunchKernel(fnFA2, gridX, uint32(numHeads), uint32(batchSize), 128, 1, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				return err
			}
		}
	}

	// Fast hybrid path for multi-token MHA and GQA/MQA (seqLen > 1):
	// Batched cuBLAS Tensor Core GEMM (Q @ K^T) -> single-pass warp-shuffle mask+softmax -> cuBLAS (P @ V).
	// For causal prefill with padded KV caches (kvLen > seqLen), k >= seqLen is always masked out so
	// effKV = min(kvLen, seqLen). When full scores exceed 64 MiB in BSHD layout, execFusedSDPABatchedGemmInContext
	// tiles over query chunks (chunkS) keeping peak scratch <= 32 MiB and exploiting the causal triangle.
	nativeBF16 := e.backend.devCtx.Info().SupportsNativeBF16()
	effKV := kvLen
	if spec.Causal == 1 && seqLen < effKV {
		effKV = seqLen
	}
	scoresBytes := batchSize * numHeads * seqLen * effKV * uint64(outDT.Size())
	const maxBatchedScoresBytes = 64 << 20
	singleRowBytes := numHeads * effKV * uint64(outDT.Size())
	canTileBSHD := p.AxesLayout == compute.AttentionAxesLayoutBSHD && singleRowBytes <= maxBatchedScoresBytes
	canBatchedGemm := seqLen > 1 && effKV > 0 && numKVHeads > 0 && numHeads%numKVHeads == 0 &&
		(scoresBytes <= maxBatchedScoresBytes || canTileBSHD) &&
		(outDT == dtypes.Float32 || outDT == dtypes.Float16 || (outDT == dtypes.BFloat16 && nativeBF16))
	if canBatchedGemm {
		return e.execFusedSDPABatchedGemmInContext(
			p.AxesLayout, qBuf, kBuf, vBuf, out,
			maskPtr, biasPtr, qLenPtr, kvLenPtr, spec,
			deviceNum, stream,
		)
	}

	suffix, ok := ptx.DTypeSuffix(outDT)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedScaledDotProductAttention dtype %s", BackendName, outDT)
	}

	totalRows := batchSize * numHeads * seqLen

	// Fast vectorized FlashDecoding path for low-row autoregressive decode (seqLen <= 4, headDim <= 256 for F32 / <= 512 for F16/BF16):
	// - Uses 128-bit float4/uint4 loads with register-resident Q & O and zero inner-loop barriers.
	// - For short KV (< 256) or high-batch decode (totalRows > 64), launches a single-pass
	//   direct-out kernel (fused_sdpa_decode_gqa_vec*) with zero scratch and zero stage-2 reduce.
	// - For long KV (>= 256) and low-row decode (totalRows <= 64), splits kvLen across up to 128
	//   CTAs per head/GQA-group to saturate SMs.
	maxDecodeHeadDim := uint64(512)
	if outDT == dtypes.Float32 {
		maxDecodeHeadDim = 256
	}
	if seqLen <= 4 && kvLen > 0 && headDim > 0 && headDim <= maxDecodeHeadDim &&
		(outDT == dtypes.Float32 || outDT == dtypes.Float16 || outDT == dtypes.BFloat16) {
		numSMs := uint64(max(1, e.backend.devCtx.Info().MultiprocessorCount))
		vecElems := uint64(8)
		maxVecs := uint64(64)
		if outDT == dtypes.Float32 {
			vecElems = 4
		}
		canGQAVec := numKVHeads > 0 && numHeads%numKVHeads == 0 &&
			headDim%vecElems == 0 && headDim/vecElems <= maxVecs &&
			spec.HasBias == 0 &&
			(spec.MaskMode == 0 || (spec.MaskMode == 1 && spec.MaskHeadStride == 0)) &&
			(uint64(qPtr)|uint64(kPtr)|uint64(vPtr))%16 == 0
		if canGQAVec {
			groupSize := numHeads / numKVHeads
			gTiles := (groupSize + 3) / 4
			totalGroups := batchSize * numKVHeads * gTiles * seqLen
			nVecs := headDim / vecElems
			subTag := "vec32_"
			if nVecs <= 16 {
				subTag = "vec16_"
			} else if nVecs > 32 {
				subTag = "vec64_"
			}
			if totalRows <= 64 && kvLen >= 256 {
				// Target up to 4 CTAs/SM for vec16/vec32 (2 CTAs/SM for higher-register vec64_f32
				// so chunks remain large enough to amortize warp-reduction and Stage-2 overhead),
				// rounding chunk up to a multiple of 16 for 128-bit uint4 Bool-mask scans.
				targetWaves := uint64(4)
				maxByKV := kvLen / 16
				if subTag == "vec64_" {
					targetWaves = 1
					maxByKV = kvLen / 32
				}
				numSplits := (numSMs*targetWaves + totalGroups - 1) / totalGroups
				if numSplits > maxByKV {
					numSplits = maxByKV
				}
				if numSplits > 128 {
					numSplits = 128
				}
				if numSplits >= 2 {
					chunk := (kvLen + numSplits - 1) / numSplits
					if chunk >= 16 {
						chunk = (chunk + 15) &^ 15
						numSplits = (kvLen + chunk - 1) / chunk
					}
				}
				if numSplits >= 2 {
					return e.execFusedSDPASplitKVGQAVecInContext(
						"fused_sdpa_splitkv_gqa_"+subTag+suffix, suffix,
						qPtr, kPtr, vPtr, maskPtr, qLenPtr, kvLenPtr, outPtr,
						totalRows, totalGroups, numSplits, headDim, spec, deviceNum, stream,
					)
				}
			}
			if totalGroups <= 65535 {
				fnDecode, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_sdpa_decode_gqa_"+subTag+suffix)
				if err != nil {
					return err
				}
				ka := arena.GetKernelArgs()
				defer arena.PutKernelArgs(ka)
				ka.PushUint64(uint64(qPtr))
				ka.PushUint64(uint64(kPtr))
				ka.PushUint64(uint64(vPtr))
				ka.PushUint64(uint64(maskPtr))
				ka.PushUint64(uint64(qLenPtr))
				ka.PushUint64(uint64(kvLenPtr))
				ka.PushUint64(uint64(outPtr))
				arena.PushValue(ka, spec)
				err = e.backend.api.LaunchKernel(fnDecode, 1, uint32(totalGroups), 1, 256, 1, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				return err
			}
		}

		if totalRows <= 64 && kvLen >= 64 {
			numSplits := (numSMs*2 + totalRows - 1) / totalRows
			maxByKV := kvLen / 32
			if numSplits > maxByKV {
				numSplits = maxByKV
			}
			if numSplits > 32 {
				numSplits = 32
			}
			if numSplits >= 2 {
				return e.execFusedSDPASplitKVInContext(
					suffix, qPtr, kPtr, vPtr, maskPtr, biasPtr, qLenPtr, kvLenPtr, outPtr,
					totalRows, numSplits, headDim, spec, deviceNum, stream,
				)
			}
		}
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_sdpa_"+suffix)
	if err != nil {
		return err
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(qPtr))
	ka.PushUint64(uint64(kPtr))
	ka.PushUint64(uint64(vPtr))
	ka.PushUint64(uint64(maskPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(qLenPtr))
	ka.PushUint64(uint64(kvLenPtr))
	ka.PushUint64(uint64(outPtr))
	arena.PushValue(ka, spec)

	err = e.backend.api.LaunchKernel(fn, cappedGrid(totalRows), 1, 1, ptx.SDPABlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execFusedConv1DStepInContext(
	spec fusedConv1DStepSpec,
	convStateBuf *Buffer,
	xBufs [3]*Buffer,
	wBuf *Buffer,
	commitIdxBuf *Buffer,
	writeOffBuf *Buffer,
	outBufs [3]*Buffer,
	newStateBuf *Buffer,
	stream driver.Stream,
) error {
	if outBufs[0].shape.IsZeroSize() {
		return nil
	}
	stPtr, err := convStateBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	x0Ptr, err := xBufs[0].devicePtrLocked()
	if err != nil {
		return err
	}
	x1Ptr, err := xBufs[1].devicePtrLocked()
	if err != nil {
		return err
	}
	x2Ptr, err := xBufs[2].devicePtrLocked()
	if err != nil {
		return err
	}
	wPtr, err := wBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	out0Ptr, err := outBufs[0].devicePtrLocked()
	if err != nil {
		return err
	}
	out1Ptr, err := outBufs[1].devicePtrLocked()
	if err != nil {
		return err
	}
	out2Ptr, err := outBufs[2].devicePtrLocked()
	if err != nil {
		return err
	}
	var newStPtr driver.DevicePtr
	if newStateBuf != nil {
		newStPtr, err = newStateBuf.devicePtrLocked()
		if err != nil {
			return err
		}
	}
	var commitIdxPtr, writeOffPtr driver.DevicePtr
	var flags uint32
	if spec.HasCommitIdx && commitIdxBuf != nil {
		commitIdxPtr, err = commitIdxBuf.devicePtrLocked()
		if err != nil {
			return err
		}
		flags |= 1
		if commitIdxBuf.shape.DType == dtypes.Int64 {
			flags |= 2
		}
	}
	if spec.HasWriteOff && writeOffBuf != nil {
		writeOffPtr, err = writeOffBuf.devicePtrLocked()
		if err != nil {
			return err
		}
		flags |= 4
		if writeOffBuf.shape.DType == dtypes.Int64 {
			flags |= 8
		}
	}

	dt := xBufs[0].shape.DType
	B := uint64(spec.B)
	S := uint32(max(spec.S, 1))
	K := uint32(spec.K)
	C := uint64(spec.C)
	c0 := C
	c01 := C
	if spec.XConcatCount == 2 {
		c0 = uint64(spec.XConcatDims[0])
		c01 = C
	} else if spec.XConcatCount == 3 {
		c0 = uint64(spec.XConcatDims[0])
		c01 = c0 + uint64(spec.XConcatDims[1])
	}
	oc0 := C
	oc01 := C
	if spec.OutSplitCount == 2 {
		oc0 = uint64(spec.OutSplitDims[0])
		oc01 = C
	} else if spec.OutSplitCount == 3 {
		oc0 = uint64(spec.OutSplitDims[0])
		oc01 = oc0 + uint64(spec.OutSplitDims[1])
	}
	actCode := uint32(spec.ActType)

	var wDT uint32
	switch wBuf.shape.DType {
	case dtypes.Float32:
		wDT = 0
	case dtypes.Float16:
		wDT = 1
	case dtypes.BFloat16:
		wDT = 2
	default:
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedConv1DStep weight dtype %s", BackendName, wBuf.shape.DType)
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)

	allAligned16 := (uint64(stPtr)|uint64(x0Ptr)|uint64(x1Ptr)|uint64(x2Ptr)|uint64(wPtr)|uint64(out0Ptr)|uint64(out1Ptr)|uint64(out2Ptr)|uint64(newStPtr))%16 == 0

	// Multi-step (S > 1), history-indexed, dynamic write offset, or split-output path.
	if S > 1 || spec.HasCommitIdx || spec.HasWriteOff || spec.OutSplitCount >= 2 || (newStateBuf != nil && (spec.NewStateStart != 1 || spec.NewStateLen != spec.K-1)) {
		stLen := uint32(spec.StateLen)
		if stLen == 0 {
			stLen = K - 1
		}
		newStStart := uint32(spec.NewStateStart)
		newStLen := uint32(spec.NewStateLen)

		if dt == dtypes.Float32 && wDT == 0 && C%4 == 0 && c0%4 == 0 && c01%4 == 0 && oc0%4 == 0 && oc01%4 == 0 && allAligned16 {
			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_conv1d_step_multi_vec4_f32")
			if err != nil {
				return err
			}
			c4 := C / 4
			ka.PushUint64(uint64(stPtr))
			ka.PushUint64(uint64(x0Ptr))
			ka.PushUint64(uint64(x1Ptr))
			ka.PushUint64(uint64(x2Ptr))
			ka.PushUint64(uint64(wPtr))
			ka.PushUint64(uint64(commitIdxPtr))
			ka.PushUint64(uint64(writeOffPtr))
			ka.PushUint64(uint64(out0Ptr))
			ka.PushUint64(uint64(out1Ptr))
			ka.PushUint64(uint64(out2Ptr))
			ka.PushUint64(uint64(newStPtr))
			ka.PushUint64(B)
			ka.PushUint32(S)
			ka.PushUint32(K)
			ka.PushUint32(stLen)
			ka.PushUint32(newStStart)
			ka.PushUint32(newStLen)
			ka.PushUint64(c4)
			ka.PushUint64(c0 / 4)
			ka.PushUint64(c01 / 4)
			ka.PushUint64(oc0 / 4)
			ka.PushUint64(oc01 / 4)
			ka.PushUint32(actCode)
			ka.PushUint32(flags)
			grid := ptx.Grid1D(B*c4, 128)
			err = e.backend.api.LaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return err
		}

		if (dt == dtypes.Float16 || dt == dtypes.BFloat16) && C%8 == 0 && c0%8 == 0 && c01%8 == 0 && oc0%8 == 0 && oc01%8 == 0 && allAligned16 {
			c8 := C / 8
			if K == 4 {
				kname := "fused_conv1d_step_multi_vec8_k4_bf16"
				if dt == dtypes.Float16 {
					kname = "fused_conv1d_step_multi_vec8_k4_f16"
				}
				fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
				if err != nil {
					return err
				}
				ka.PushUint64(uint64(stPtr))
				ka.PushUint64(uint64(x0Ptr))
				ka.PushUint64(uint64(x1Ptr))
				ka.PushUint64(uint64(x2Ptr))
				ka.PushUint64(uint64(wPtr))
				ka.PushUint64(uint64(commitIdxPtr))
				ka.PushUint64(uint64(writeOffPtr))
				ka.PushUint64(uint64(out0Ptr))
				ka.PushUint64(uint64(out1Ptr))
				ka.PushUint64(uint64(out2Ptr))
				ka.PushUint64(uint64(newStPtr))
				ka.PushUint64(B)
				ka.PushUint32(S)
				ka.PushUint32(stLen)
				ka.PushUint32(newStStart)
				ka.PushUint32(newStLen)
				ka.PushUint64(c8)
				ka.PushUint64(c0 / 8)
				ka.PushUint64(c01 / 8)
				ka.PushUint64(oc0 / 8)
				ka.PushUint64(oc01 / 8)
				ka.PushUint32(wDT)
				ka.PushUint32(actCode)
				ka.PushUint32(flags)
				grid := ptx.Grid1D(B*c8, 64)
				err = e.backend.api.LaunchKernel(fn, grid, 1, 1, 64, 1, 1, 0, stream, ka.ParamsPtr())
				runtime.KeepAlive(ka)
				return err
			}
			kname := "fused_conv1d_step_multi_vec8_bf16"
			if dt == dtypes.Float16 {
				kname = "fused_conv1d_step_multi_vec8_f16"
			}
			fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
			if err != nil {
				return err
			}
			ka.PushUint64(uint64(stPtr))
			ka.PushUint64(uint64(x0Ptr))
			ka.PushUint64(uint64(x1Ptr))
			ka.PushUint64(uint64(x2Ptr))
			ka.PushUint64(uint64(wPtr))
			ka.PushUint64(uint64(commitIdxPtr))
			ka.PushUint64(uint64(writeOffPtr))
			ka.PushUint64(uint64(out0Ptr))
			ka.PushUint64(uint64(out1Ptr))
			ka.PushUint64(uint64(out2Ptr))
			ka.PushUint64(uint64(newStPtr))
			ka.PushUint64(B)
			ka.PushUint32(S)
			ka.PushUint32(K)
			ka.PushUint32(stLen)
			ka.PushUint32(newStStart)
			ka.PushUint32(newStLen)
			ka.PushUint64(c8)
			ka.PushUint64(c0 / 8)
			ka.PushUint64(c01 / 8)
			ka.PushUint64(oc0 / 8)
			ka.PushUint64(oc01 / 8)
			ka.PushUint32(wDT)
			ka.PushUint32(actCode)
			ka.PushUint32(flags)
			grid := ptx.Grid1D(B*c8, 128)
			err = e.backend.api.LaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, stream, ka.ParamsPtr())
			runtime.KeepAlive(ka)
			return err
		}

		suffix, ok := ptx.DTypeSuffix(dt)
		if !ok {
			return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedConv1DStep dtype %s", BackendName, dt)
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_conv1d_step_multi_"+suffix)
		if err != nil {
			return err
		}
		ka.PushUint64(uint64(stPtr))
		ka.PushUint64(uint64(x0Ptr))
		ka.PushUint64(uint64(x1Ptr))
		ka.PushUint64(uint64(x2Ptr))
		ka.PushUint64(uint64(wPtr))
		ka.PushUint64(uint64(commitIdxPtr))
		ka.PushUint64(uint64(writeOffPtr))
		ka.PushUint64(uint64(out0Ptr))
		ka.PushUint64(uint64(out1Ptr))
		ka.PushUint64(uint64(out2Ptr))
		ka.PushUint64(uint64(newStPtr))
		ka.PushUint64(B)
		ka.PushUint32(S)
		ka.PushUint32(K)
		ka.PushUint32(stLen)
		ka.PushUint32(newStStart)
		ka.PushUint32(newStLen)
		ka.PushUint64(C)
		ka.PushUint64(c0)
		ka.PushUint64(c01)
		ka.PushUint64(oc0)
		ka.PushUint64(oc01)
		ka.PushUint32(wDT)
		ka.PushUint32(actCode)
		ka.PushUint32(flags)
		grid := ptx.Grid1D(B*C, 128)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	// Fast 128-bit float4 path for S == 1 Float32 when C, c0, c01 are multiples of 4 and pointers are 16B aligned.
	if dt == dtypes.Float32 && wDT == 0 && C%4 == 0 && c0%4 == 0 && c01%4 == 0 && allAligned16 {
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_conv1d_step_vec4_f32")
		if err != nil {
			return err
		}
		c4 := C / 4
		ka.PushUint64(uint64(stPtr))
		ka.PushUint64(uint64(x0Ptr))
		ka.PushUint64(uint64(x1Ptr))
		ka.PushUint64(uint64(x2Ptr))
		ka.PushUint64(uint64(wPtr))
		ka.PushUint64(uint64(out0Ptr))
		ka.PushUint64(uint64(newStPtr))
		ka.PushUint64(B)
		ka.PushUint32(K)
		ka.PushUint64(c4)
		ka.PushUint64(c0 / 4)
		ka.PushUint64(c01 / 4)
		ka.PushUint32(actCode)
		grid := ptx.Grid1D(B*c4, 128)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	// Fast 128-bit uint4 (8 elements/thread) path for S == 1 Float16/BFloat16.
	if (dt == dtypes.Float16 || dt == dtypes.BFloat16) && C%8 == 0 && c0%8 == 0 && c01%8 == 0 && allAligned16 {
		kname := "fused_conv1d_step_vec8_bf16"
		if dt == dtypes.Float16 {
			kname = "fused_conv1d_step_vec8_f16"
		}
		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
		if err != nil {
			return err
		}
		c8 := C / 8
		ka.PushUint64(uint64(stPtr))
		ka.PushUint64(uint64(x0Ptr))
		ka.PushUint64(uint64(x1Ptr))
		ka.PushUint64(uint64(x2Ptr))
		ka.PushUint64(uint64(wPtr))
		ka.PushUint64(uint64(out0Ptr))
		ka.PushUint64(uint64(newStPtr))
		ka.PushUint64(B)
		ka.PushUint32(K)
		ka.PushUint64(c8)
		ka.PushUint64(c0 / 8)
		ka.PushUint64(c01 / 8)
		ka.PushUint32(wDT)
		ka.PushUint32(actCode)
		grid := ptx.Grid1D(B*c8, 128)
		err = e.backend.api.LaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return err
	}

	suffix, ok := ptx.DTypeSuffix(dt)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedConv1DStep dtype %s", BackendName, dt)
	}

	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_conv1d_step_"+suffix)
	if err != nil {
		return err
	}
	ka.PushUint64(uint64(stPtr))
	ka.PushUint64(uint64(x0Ptr))
	ka.PushUint64(uint64(x1Ptr))
	ka.PushUint64(uint64(x2Ptr))
	ka.PushUint64(uint64(wPtr))
	ka.PushUint64(uint64(out0Ptr))
	ka.PushUint64(uint64(newStPtr))
	ka.PushUint64(B)
	ka.PushUint32(K)
	ka.PushUint64(C)
	ka.PushUint64(c0)
	ka.PushUint64(c01)
	ka.PushUint32(wDT)
	ka.PushUint32(actCode)
	grid := ptx.Grid1D(B*C, 128)
	err = e.backend.api.LaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) allocSDPASplitKVScratchInContext(
	totalRows, numSplits, headDim uint64,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (scratchBuf *Buffer, partOutPtr, partMaxPtr, partSumPtr driver.DevicePtr, err error) {
	partOutBytes := alignUp256(uintptr(totalRows * numSplits * headDim * 4))
	partStatBytes := alignUp256(uintptr(totalRows * numSplits * 4))
	totalBytes := partOutBytes + 2*partStatBytes
	scratchBuf, err = e.backend.newExecBufferOnStreamInContextLocked(
		deviceNum, shapes.Make(dtypes.Uint8, int(totalBytes)), stream,
	)
	if err != nil {
		return nil, 0, 0, 0, err
	}
	basePtr, err := scratchBuf.devicePtrLocked()
	if err != nil {
		_ = scratchBuf.finalizeOnStreamInContextLocked(stream)
		return nil, 0, 0, 0, err
	}
	return scratchBuf, basePtr, basePtr + driver.DevicePtr(partOutBytes), basePtr + driver.DevicePtr(partOutBytes+partStatBytes), nil
}

func (e *Executable) execFusedSDPASplitKVGQAVecInContext(
	stage1Kernel, suffix string,
	qPtr, kPtr, vPtr, maskPtr, qLenPtr, kvLenPtr, outPtr driver.DevicePtr,
	totalRows, totalGroups, numSplits, headDim uint64,
	spec ptx.SDPASpec,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	scratchBuf, partOutPtr, partMaxPtr, partSumPtr, err := e.allocSDPASplitKVScratchInContext(totalRows, numSplits, headDim, deviceNum, stream)
	if err != nil {
		return err
	}
	defer func() { _ = scratchBuf.finalizeOnStreamInContextLocked(stream) }()

	fn1, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, stage1Kernel)
	if err != nil {
		return err
	}
	fn2, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_sdpa_splitkv_reduce_"+suffix)
	if err != nil {
		return err
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(qPtr))
	ka.PushUint64(uint64(kPtr))
	ka.PushUint64(uint64(vPtr))
	ka.PushUint64(uint64(maskPtr))
	ka.PushUint64(uint64(qLenPtr))
	ka.PushUint64(uint64(kvLenPtr))
	ka.PushUint64(uint64(partOutPtr))
	ka.PushUint64(uint64(partMaxPtr))
	ka.PushUint64(uint64(partSumPtr))
	ka.PushUint32(uint32(numSplits))
	arena.PushValue(ka, spec)
	if err = e.backend.api.LaunchKernel(fn1, uint32(numSplits), uint32(totalGroups), 1, 256, 1, 1, 0, stream, ka.ParamsPtr()); err != nil {
		runtime.KeepAlive(ka)
		return err
	}
	runtime.KeepAlive(ka)

	ka.Reset()
	ka.PushUint64(uint64(partOutPtr))
	ka.PushUint64(uint64(partMaxPtr))
	ka.PushUint64(uint64(partSumPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint32(uint32(numSplits))
	arena.PushValue(ka, spec)
	err = e.backend.api.LaunchKernel(fn2, uint32(totalRows), 1, 1, ptx.SDPABlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execFusedSDPASplitKVInContext(
	suffix string,
	qPtr, kPtr, vPtr, maskPtr, biasPtr, qLenPtr, kvLenPtr, outPtr driver.DevicePtr,
	totalRows, numSplits, headDim uint64,
	spec ptx.SDPASpec,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	scratchBuf, partOutPtr, partMaxPtr, partSumPtr, err := e.allocSDPASplitKVScratchInContext(totalRows, numSplits, headDim, deviceNum, stream)
	if err != nil {
		return err
	}
	defer func() { _ = scratchBuf.finalizeOnStreamInContextLocked(stream) }()

	fn1, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_sdpa_splitkv_stage1_"+suffix)
	if err != nil {
		return err
	}
	fn2, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_sdpa_splitkv_reduce_"+suffix)
	if err != nil {
		return err
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(qPtr))
	ka.PushUint64(uint64(kPtr))
	ka.PushUint64(uint64(vPtr))
	ka.PushUint64(uint64(maskPtr))
	ka.PushUint64(uint64(biasPtr))
	ka.PushUint64(uint64(qLenPtr))
	ka.PushUint64(uint64(kvLenPtr))
	ka.PushUint64(uint64(partOutPtr))
	ka.PushUint64(uint64(partMaxPtr))
	ka.PushUint64(uint64(partSumPtr))
	ka.PushUint32(uint32(numSplits))
	arena.PushValue(ka, spec)
	if err = e.backend.api.LaunchKernel(fn1, uint32(numSplits), uint32(totalRows), 1, ptx.SDPABlockSize, 1, 1, 0, stream, ka.ParamsPtr()); err != nil {
		runtime.KeepAlive(ka)
		return err
	}
	runtime.KeepAlive(ka)

	ka.Reset()
	ka.PushUint64(uint64(partOutPtr))
	ka.PushUint64(uint64(partMaxPtr))
	ka.PushUint64(uint64(partSumPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint32(uint32(numSplits))
	arena.PushValue(ka, spec)
	err = e.backend.api.LaunchKernel(fn2, uint32(totalRows), 1, 1, ptx.SDPABlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) launchBSHDBHSDInContext(in, out *Buffer, B, S, H, D uint64, dir uint32, stream driver.Stream) error {
	elemBytes := uint64(in.shape.DType.Size())
	inPtr, err := in.devicePtrLocked()
	if err != nil {
		return err
	}
	outPtr, err := out.devicePtrLocked()
	if err != nil {
		return err
	}

	var kname string
	dArg := D
	if (D*elemBytes)%16 == 0 && uint64(inPtr)%16 == 0 && uint64(outPtr)%16 == 0 {
		kname = "fused_bshd_bhsd_b16"
		dArg = (D * elemBytes) / 16
	} else {
		switch elemBytes {
		case 2:
			kname = "fused_bshd_bhsd_b2"
		case 4:
			kname = "fused_bshd_bhsd_b4"
		default:
			return errors.Wrapf(compute.ErrNotImplemented, "backend %q: fused_bshd_bhsd unsupported elem size %d", BackendName, elemBytes)
		}
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, kname)
	if err != nil {
		return err
	}
	total := B * S * H * dArg
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(inPtr))
	ka.PushUint64(uint64(outPtr))
	ka.PushUint64(B)
	ka.PushUint64(S)
	ka.PushUint64(H)
	ka.PushUint64(dArg)
	ka.PushUint32(dir)
	err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	return err
}

func (e *Executable) execFusedSDPABatchedGemmInContext(
	layout compute.AttentionAxesLayout,
	qBuf, kBuf, vBuf, outBuf *Buffer,
	maskPtr, biasPtr, qLenPtr, kvLenPtr driver.DevicePtr,
	spec ptx.SDPASpec,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) error {
	var temps []*Buffer
	defer func() { e.freeTempsInContext(temps, stream) }()

	dt := outBuf.shape.DType
	elemBytes := uint64(dt.Size())
	B, H, KVH, S, KV, D := spec.BatchSize, spec.NumHeads, spec.NumKVHeads, spec.SeqLen, spec.KVLen, spec.HeadDim
	groupSize := H / KVH

	effTotalKV := KV
	if spec.Causal == 1 && S < effTotalKV {
		effTotalKV = S
	}

	suffix, ok := ptx.DTypeSuffix(dt)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedScaledDotProductAttention dtype %s", BackendName, dt)
	}
	fnSM, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_sdpa_mask_softmax_"+suffix)
	if err != nil {
		return err
	}

	launchMaskSoftmax := func(scoresBuf *Buffer, chunkB, chunkS, chunkKV, qOffset, bOffset uint64) error {
		scoresPtr, ptrErr := scoresBuf.devicePtrLocked()
		if ptrErr != nil {
			return ptrErr
		}
		chunkSpec := spec
		chunkSpec.BatchSize = chunkB
		chunkSpec.SeqLen = chunkS
		chunkSpec.KVLen = chunkKV
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(scoresPtr))
		ka.PushUint64(uint64(maskPtr))
		ka.PushUint64(uint64(biasPtr))
		ka.PushUint64(uint64(qLenPtr))
		ka.PushUint64(uint64(kvLenPtr))
		arena.PushValue(ka, chunkSpec)
		ka.PushUint64(qOffset)
		ka.PushUint64(bOffset)
		totalRows := chunkB * H * chunkS
		lErr := e.backend.api.LaunchKernel(fnSM, warpGridForOutputs(totalRows), 1, 1, ptx.QuantWarpBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		return lErr
	}

	// Query-tiled BSHD path when full scores exceed 32 MiB (e.g. 32-head 1024-tok F32 prefill):
	// Processes one batch item at a time in chunks of chunkS queries so peak scratch stays <= 32 MiB
	// and causal chunks exploit the lower triangle (chunkKV = min(effTotalKV, s0+cs)).
	const targetTiledScoresBytes = 32 << 20
	fullScoresBytes := B * H * S * effTotalKV * elemBytes
	if layout == compute.AttentionAxesLayoutBSHD && fullScoresBytes > targetTiledScoresBytes {
		rowBytes := H * effTotalKV * elemBytes
		chunkS := uint64(targetTiledScoresBytes) / max(rowBytes, 1)
		if chunkS > S {
			chunkS = S
		}
		if chunkS >= 64 {
			chunkS &^= 63
		}
		if chunkS < 1 {
			chunkS = 1
		}

		var qChunkWork, oChunkWork, kWork, vWork *Buffer
		if H > 1 {
			qChunkWork, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, 1, int(H), int(chunkS), int(D)), stream)
			if err != nil {
				return err
			}
			temps = append(temps, qChunkWork)
			oChunkWork, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, 1, int(H), int(chunkS), int(D)), stream)
			if err != nil {
				return err
			}
			temps = append(temps, oChunkWork)
		}
		if KVH > 1 && effTotalKV > 1 {
			kWork, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, 1, int(KVH), int(effTotalKV), int(D)), stream)
			if err != nil {
				return err
			}
			temps = append(temps, kWork)
			vWork, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, 1, int(KVH), int(effTotalKV), int(D)), stream)
			if err != nil {
				return err
			}
			temps = append(temps, vWork)
		}
		scoresBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, 1, int(H), int(chunkS), int(effTotalKV)), stream)
		if err != nil {
			return err
		}
		temps = append(temps, scoresBuf)

		kStride := int64(effTotalKV * D)
		for b := range B {
			kvOffBytes := uintptr(b * KV * KVH * D * elemBytes)
			kBatch, err := kBuf.aliasWithShapeOffsetLocked(shapes.Make(dt, 1, int(effTotalKV), int(KVH), int(D)), kvOffBytes, false)
			if err != nil {
				return err
			}
			temps = append(temps, kBatch)
			vBatch, err := vBuf.aliasWithShapeOffsetLocked(shapes.Make(dt, 1, int(effTotalKV), int(KVH), int(D)), kvOffBytes, false)
			if err != nil {
				return err
			}
			temps = append(temps, vBatch)
			kSrc, vSrc := kBatch, vBatch
			if KVH > 1 && effTotalKV > 1 {
				if err := e.launchBSHDBHSDInContext(kBatch, kWork, 1, effTotalKV, KVH, D, 0, stream); err != nil {
					return err
				}
				if err := e.launchBSHDBHSDInContext(vBatch, vWork, 1, effTotalKV, KVH, D, 0, stream); err != nil {
					return err
				}
				kSrc, vSrc = kWork, vWork
			}

			for s0 := uint64(0); s0 < S; s0 += chunkS {
				cs := min(chunkS, S-s0)
				chunkKV := effTotalKV
				if spec.Causal == 1 && s0+cs < chunkKV {
					chunkKV = s0 + cs
				}
				qOffBytes := uintptr((b*S + s0) * H * D * elemBytes)
				qSlice, err := qBuf.aliasWithShapeOffsetLocked(shapes.Make(dt, 1, int(cs), int(H), int(D)), qOffBytes, false)
				if err != nil {
					return err
				}
				temps = append(temps, qSlice)
				oSlice, err := outBuf.aliasWithShapeOffsetLocked(shapes.Make(dt, 1, int(cs), int(H), int(D)), qOffBytes, false)
				if err != nil {
					return err
				}
				temps = append(temps, oSlice)
				qCur, oCur := qSlice, oSlice
				if H > 1 && cs > 1 {
					qCur, err = qChunkWork.aliasWithShapeOffsetLocked(shapes.Make(dt, 1, int(H), int(cs), int(D)), 0, false)
					if err != nil {
						return err
					}
					temps = append(temps, qCur)
					oCur, err = oChunkWork.aliasWithShapeOffsetLocked(shapes.Make(dt, 1, int(H), int(cs), int(D)), 0, false)
					if err != nil {
						return err
					}
					temps = append(temps, oCur)
					if err := e.launchBSHDBHSDInContext(qSlice, qCur, 1, cs, H, D, 0, stream); err != nil {
						return err
					}
				}
				scCur, err := scoresBuf.aliasWithShapeOffsetLocked(shapes.Make(dt, 1, int(H), int(cs), int(chunkKV)), 0, false)
				if err != nil {
					return err
				}
				temps = append(temps, scCur)
				gs := int(groupSize * cs)
				// Step 1: scores[KVH, groupSize*cs, chunkKV] = Q @ K[:, :chunkKV, :]^T
				if err := e.execCuBLASGemmStridedInContext(
					qCur, kSrc, scCur,
					int(KVH), gs, int(chunkKV), int(D),
					false, true,
					int32(D), int64(gs)*int64(D),
					int32(D), kStride,
					dtypes.Float32, stream,
				); err != nil {
					return err
				}
				// Step 2: fused scale + mask + causal(qOffset=s0) + warp-shuffle softmax
				if err := launchMaskSoftmax(scCur, 1, cs, chunkKV, s0, b); err != nil {
					return err
				}
				// Step 3: O[KVH, groupSize*cs, D] = scores @ V[:, :chunkKV, :]
				if err := e.execCuBLASGemmStridedInContext(
					scCur, vSrc, oCur,
					int(KVH), gs, int(D), int(chunkKV),
					false, false,
					int32(chunkKV), int64(gs)*int64(chunkKV),
					int32(D), kStride,
					dtypes.Float32, stream,
				); err != nil {
					return err
				}
				if H > 1 && cs > 1 {
					if err := e.launchBSHDBHSDInContext(oCur, oSlice, 1, cs, H, D, 1, stream); err != nil {
						return err
					}
				}
			}
		}
		return nil
	}

	bkv := int(B * KVH)
	gs := int(groupSize * S)

	qWork, kWork, vWork, oWork := qBuf, kBuf, vBuf, outBuf
	kWorkKV := KV
	needOutTranspose := false
	if layout == compute.AttentionAxesLayoutBSHD {
		if H > 1 && S > 1 {
			qWork, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, int(B), int(H), int(S), int(D)), stream)
			if err != nil {
				return err
			}
			temps = append(temps, qWork)
			if err := e.launchBSHDBHSDInContext(qBuf, qWork, B, S, H, D, 0, stream); err != nil {
				return err
			}

			oWork, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, int(B), int(H), int(S), int(D)), stream)
			if err != nil {
				return err
			}
			temps = append(temps, oWork)
			needOutTranspose = true
		}

		// When KVH == 1 (MQA) or effKV == 1, BSHD and BHSD have identical layouts for B == 1.
		// For B == 1 and causal effTotalKV < KV, only transpose the active [0..effTotalKV) prefix!
		if B == 1 && effTotalKV < KV {
			kPrefix, err := kBuf.aliasWithShapeOffsetLocked(shapes.Make(dt, 1, int(effTotalKV), int(KVH), int(D)), 0, false)
			if err != nil {
				return err
			}
			temps = append(temps, kPrefix)
			vPrefix, err := vBuf.aliasWithShapeOffsetLocked(shapes.Make(dt, 1, int(effTotalKV), int(KVH), int(D)), 0, false)
			if err != nil {
				return err
			}
			temps = append(temps, vPrefix)
			kWork, vWork = kPrefix, vPrefix
			kWorkKV = effTotalKV
			if KVH > 1 && effTotalKV > 1 {
				kWork, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, 1, int(KVH), int(effTotalKV), int(D)), stream)
				if err != nil {
					return err
				}
				temps = append(temps, kWork)
				if err := e.launchBSHDBHSDInContext(kPrefix, kWork, 1, effTotalKV, KVH, D, 0, stream); err != nil {
					return err
				}
				vWork, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, 1, int(KVH), int(effTotalKV), int(D)), stream)
				if err != nil {
					return err
				}
				temps = append(temps, vWork)
				if err := e.launchBSHDBHSDInContext(vPrefix, vWork, 1, effTotalKV, KVH, D, 0, stream); err != nil {
					return err
				}
			}
		} else if KVH > 1 && KV > 1 {
			kWork, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, int(B), int(KVH), int(KV), int(D)), stream)
			if err != nil {
				return err
			}
			temps = append(temps, kWork)
			if err := e.launchBSHDBHSDInContext(kBuf, kWork, B, KV, KVH, D, 0, stream); err != nil {
				return err
			}

			vWork, err = e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, int(B), int(KVH), int(KV), int(D)), stream)
			if err != nil {
				return err
			}
			temps = append(temps, vWork)
			if err := e.launchBSHDBHSDInContext(vBuf, vWork, B, KV, KVH, D, 0, stream); err != nil {
				return err
			}
		}
	}

	scoresBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(dt, int(B), int(H), int(S), int(effTotalKV)), stream)
	if err != nil {
		return err
	}
	temps = append(temps, scoresBuf)

	kStride := int64(kWorkKV * D)
	// Step 1: scores[B*KVH, groupSize*S, effTotalKV] = Q @ K[:, :effTotalKV, :]^T via batched cuBLAS Tensor Core GEMM.
	if err := e.execCuBLASGemmStridedInContext(
		qWork, kWork, scoresBuf,
		bkv, gs, int(effTotalKV), int(D),
		false, true,
		int32(D), int64(gs)*int64(D),
		int32(D), kStride,
		dtypes.Float32, stream,
	); err != nil {
		return err
	}

	// Step 2: In-place fused scale + causal/seqlen/bool/additive mask + bias + warp-shuffle softmax.
	if err := launchMaskSoftmax(scoresBuf, B, S, effTotalKV, 0, 0); err != nil {
		return err
	}

	// Step 3: oWork[B*KVH, groupSize*S, D] = scores @ V[:, :effTotalKV, :] via batched cuBLAS Tensor Core GEMM.
	if err := e.execCuBLASGemmStridedInContext(
		scoresBuf, vWork, oWork,
		bkv, gs, int(D), int(effTotalKV),
		false, false,
		int32(effTotalKV), int64(gs)*int64(effTotalKV),
		int32(D), kStride,
		dtypes.Float32, stream,
	); err != nil {
		return err
	}

	// Step 4: Transpose BHSD -> BSHD if needed.
	if needOutTranspose {
		return e.launchBSHDBHSDInContext(oWork, outBuf, B, S, H, D, 1, stream)
	}
	return nil
}

func (e *Executable) execFusedQKVInContext(node *irNode, inBufs []*Buffer, deviceNum compute.DeviceNum, stream driver.Stream) ([]*Buffer, error) {
	p := node.data.(fusedQKVParams)
	xBuf := inBufs[0]
	wBuf := inBufs[1]
	next := 2
	var bqBuf, bkBuf, bvBuf *Buffer
	if p.hasBiasQ {
		bqBuf = inBufs[next]
		next++
	}
	if p.hasBiasK {
		bkBuf = inBufs[next]
		next++
	}
	if p.hasBiasV {
		bvBuf = inBufs[next]
	}

	batchDims := xBuf.shape.Dimensions[:xBuf.shape.Rank()-1]
	qShape := shapes.Make(xBuf.shape.DType, append(slices.Clone(batchDims), p.qDim)...)
	kvShape := shapes.Make(xBuf.shape.DType, append(slices.Clone(batchDims), p.kvDim)...)

	qBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, qShape, stream)
	if err != nil {
		return nil, err
	}
	kBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, kvShape, stream)
	if err != nil {
		_ = qBuf.finalizeOnStreamInContextLocked(stream)
		return nil, err
	}
	vBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, kvShape, stream)
	if err != nil {
		_ = qBuf.finalizeOnStreamInContextLocked(stream)
		_ = kBuf.finalizeOnStreamInContextLocked(stream)
		return nil, err
	}
	outBufs := []*Buffer{qBuf, kBuf, vBuf}
	cleanupOuts := func() {
		for _, ob := range outBufs {
			_ = ob.finalizeOnStreamInContextLocked(stream)
		}
	}

	M := 1
	for _, d := range batchDims {
		M *= d
	}
	if M == 0 {
		return outBufs, nil
	}

	totalOut := p.qDim + 2*p.kvDim
	combBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, shapes.Make(xBuf.shape.DType, M, totalOut), stream)
	if err != nil {
		cleanupOuts()
		return nil, err
	}
	defer func() { e.freeTempsInContext([]*Buffer{combBuf}, stream) }()

	if err := e.execFloatGemmInContext(xBuf, wBuf, combBuf, M, totalOut, p.inFeatures, false, false, deviceNum, stream); err != nil {
		cleanupOuts()
		return nil, err
	}

	combPtr, err := combBuf.devicePtrLocked()
	if err != nil {
		cleanupOuts()
		return nil, err
	}
	qPtr, err := qBuf.devicePtrLocked()
	if err != nil {
		cleanupOuts()
		return nil, err
	}
	kPtr, err := kBuf.devicePtrLocked()
	if err != nil {
		cleanupOuts()
		return nil, err
	}
	vPtr, err := vBuf.devicePtrLocked()
	if err != nil {
		cleanupOuts()
		return nil, err
	}
	var bqPtr, bkPtr, bvPtr driver.DevicePtr
	var hasBQ, hasBK, hasBV uint32
	if bqBuf != nil {
		bqPtr, err = bqBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		hasBQ = 1
	}
	if bkBuf != nil {
		bkPtr, err = bkBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		hasBK = 1
	}
	if bvBuf != nil {
		bvPtr, err = bvBuf.devicePtrLocked()
		if err != nil {
			cleanupOuts()
			return nil, err
		}
		hasBV = 1
	}

	suffix, ok := ptx.DTypeSuffix(xBuf.shape.DType)
	if !ok {
		cleanupOuts()
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedAttentionQKVProjection dtype %s", BackendName, xBuf.shape.DType)
	}
	fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_qkv_split_"+suffix)
	if err != nil {
		cleanupOuts()
		return nil, err
	}

	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)
	ka.PushUint64(uint64(combPtr))
	ka.PushUint64(uint64(bqPtr))
	ka.PushUint64(uint64(bkPtr))
	ka.PushUint64(uint64(bvPtr))
	ka.PushUint64(uint64(qPtr))
	ka.PushUint64(uint64(kPtr))
	ka.PushUint64(uint64(vPtr))
	ka.PushUint64(uint64(M))
	ka.PushUint64(uint64(p.qDim))
	ka.PushUint64(uint64(p.kvDim))
	ka.PushUint32(hasBQ)
	ka.PushUint32(hasBK)
	ka.PushUint32(hasBV)

	total := uint64(M) * uint64(totalOut)
	err = e.backend.api.LaunchKernel(fn, ptx.Grid1D(total, ptx.DefaultBlockSize), 1, 1, ptx.DefaultBlockSize, 1, 1, 0, stream, ka.ParamsPtr())
	runtime.KeepAlive(ka)
	if err != nil {
		cleanupOuts()
		return nil, err
	}
	return outBufs, nil
}

// topKSplitCount chooses the number of axis splits for 2-stage FusedTopK when axisDim is large
// and totalSlices alone would under-utilize GPU SMs (e.g., vocab-sized [1, 15, 202048] logits).
func topKSplitCount(totalSlices, axisDim uint64, numSMs int) uint64 {
	if axisDim < 2048 || totalSlices == 0 || totalSlices > 65535 {
		return 1
	}
	sms := uint64(max(numSMs, 1))
	if totalSlices >= sms*2 {
		return 1
	}
	want := (sms*4 + totalSlices - 1) / totalSlices
	maxByAxis := axisDim / 1024
	splits := min(want, min(maxByAxis, uint64(64)))
	if splits < 2 {
		return 1
	}
	return splits
}

func (e *Executable) execFusedTopKInContext(node *irNode, inBuf *Buffer, deviceNum compute.DeviceNum, stream driver.Stream) ([]*Buffer, error) {
	p := node.data.(fusedTopKParams)
	dims := inBuf.shape.Dimensions
	axisDim := dims[p.axis]
	if p.k > axisDim {
		return nil, errors.Errorf("backend %q: FusedTopK runtime k=%d exceeds operand dimension %d at axis %d", BackendName, p.k, axisDim, p.axis)
	}

	outDims := slices.Clone(dims)
	outDims[p.axis] = p.k
	valShape := shapes.Make(inBuf.shape.DType, outDims...)
	idxShape := shapes.Make(dtypes.Int32, outDims...)

	valBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, valShape, stream)
	if err != nil {
		return nil, err
	}
	idxBuf, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, idxShape, stream)
	if err != nil {
		_ = valBuf.finalizeOnStreamInContextLocked(stream)
		return nil, err
	}
	if valShape.IsZeroSize() {
		return []*Buffer{valBuf, idxBuf}, nil
	}

	outer := uint64(1)
	for i := range p.axis {
		outer *= uint64(dims[i])
	}
	inner := uint64(1)
	for i := p.axis + 1; i < len(dims); i++ {
		inner *= uint64(dims[i])
	}

	// Fast GPU path for k <= TopKMaxKernelK (64), covering top-k sampling, MoE routing,
	// DFlash2 candidate selection, and common workloads.
	if p.k <= ptx.TopKMaxKernelK {
		inPtr, err := inBuf.devicePtrLocked()
		if err != nil {
			_ = valBuf.finalizeOnStreamInContextLocked(stream)
			_ = idxBuf.finalizeOnStreamInContextLocked(stream)
			return nil, err
		}
		valPtr, err := valBuf.devicePtrLocked()
		if err != nil {
			_ = valBuf.finalizeOnStreamInContextLocked(stream)
			_ = idxBuf.finalizeOnStreamInContextLocked(stream)
			return nil, err
		}
		idxPtr, err := idxBuf.devicePtrLocked()
		if err != nil {
			_ = valBuf.finalizeOnStreamInContextLocked(stream)
			_ = idxBuf.finalizeOnStreamInContextLocked(stream)
			return nil, err
		}
		suffix, ok := ptx.DTypeSuffix(inBuf.shape.DType)
		if !ok {
			_ = valBuf.finalizeOnStreamInContextLocked(stream)
			_ = idxBuf.finalizeOnStreamInContextLocked(stream)
			return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: FusedTopK dtype %s", BackendName, inBuf.shape.DType)
		}
		var smallest uint32
		if p.smallest {
			smallest = 1
		}

		totalSlices := outer * inner
		numSplits := topKSplitCount(totalSlices, uint64(axisDim), e.backend.devCtx.Info().MultiprocessorCount)
		if numSplits >= 2 {
			fn1, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_topk_split_stage1_"+suffix)
			if err != nil {
				_ = valBuf.finalizeOnStreamInContextLocked(stream)
				_ = idxBuf.finalizeOnStreamInContextLocked(stream)
				return nil, err
			}
			fn2, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_topk_split_stage2_"+suffix)
			if err != nil {
				_ = valBuf.finalizeOnStreamInContextLocked(stream)
				_ = idxBuf.finalizeOnStreamInContextLocked(stream)
				return nil, err
			}
			partValsBuf, err := e.backend.newExecBufferOnStreamInContextLocked(
				deviceNum, shapes.Make(inBuf.shape.DType, int(totalSlices), int(numSplits), p.k), stream,
			)
			if err != nil {
				_ = valBuf.finalizeOnStreamInContextLocked(stream)
				_ = idxBuf.finalizeOnStreamInContextLocked(stream)
				return nil, err
			}
			defer func() { _ = partValsBuf.finalizeOnStreamInContextLocked(stream) }()
			partIdxsBuf, err := e.backend.newExecBufferOnStreamInContextLocked(
				deviceNum, shapes.Make(dtypes.Int32, int(totalSlices), int(numSplits), p.k), stream,
			)
			if err != nil {
				_ = valBuf.finalizeOnStreamInContextLocked(stream)
				_ = idxBuf.finalizeOnStreamInContextLocked(stream)
				return nil, err
			}
			defer func() { _ = partIdxsBuf.finalizeOnStreamInContextLocked(stream) }()

			partValsPtr, err := partValsBuf.devicePtrLocked()
			if err != nil {
				_ = valBuf.finalizeOnStreamInContextLocked(stream)
				_ = idxBuf.finalizeOnStreamInContextLocked(stream)
				return nil, err
			}
			partIdxsPtr, err := partIdxsBuf.devicePtrLocked()
			if err != nil {
				_ = valBuf.finalizeOnStreamInContextLocked(stream)
				_ = idxBuf.finalizeOnStreamInContextLocked(stream)
				return nil, err
			}

			ka1 := arena.GetKernelArgs()
			ka1.PushUint64(uint64(inPtr))
			ka1.PushUint64(uint64(partValsPtr))
			ka1.PushUint64(uint64(partIdxsPtr))
			ka1.PushUint64(outer)
			ka1.PushUint64(uint64(axisDim))
			ka1.PushUint64(inner)
			ka1.PushUint32(uint32(p.k))
			ka1.PushUint32(smallest)
			ka1.PushUint32(uint32(numSplits))
			err = e.backend.api.LaunchKernel(fn1, uint32(numSplits), uint32(totalSlices), 1, 256, 1, 1, 0, stream, ka1.ParamsPtr())
			runtime.KeepAlive(ka1)
			arena.PutKernelArgs(ka1)
			if err != nil {
				_ = valBuf.finalizeOnStreamInContextLocked(stream)
				_ = idxBuf.finalizeOnStreamInContextLocked(stream)
				return nil, err
			}

			ka2 := arena.GetKernelArgs()
			ka2.PushUint64(uint64(partValsPtr))
			ka2.PushUint64(uint64(partIdxsPtr))
			ka2.PushUint64(uint64(valPtr))
			ka2.PushUint64(uint64(idxPtr))
			ka2.PushUint64(outer)
			ka2.PushUint64(inner)
			ka2.PushUint32(uint32(p.k))
			ka2.PushUint32(smallest)
			ka2.PushUint32(uint32(numSplits))
			err = e.backend.api.LaunchKernel(fn2, cappedGrid(totalSlices), 1, 1, 256, 1, 1, 0, stream, ka2.ParamsPtr())
			runtime.KeepAlive(ka2)
			arena.PutKernelArgs(ka2)
			if err != nil {
				_ = valBuf.finalizeOnStreamInContextLocked(stream)
				_ = idxBuf.finalizeOnStreamInContextLocked(stream)
				return nil, err
			}
			return []*Buffer{valBuf, idxBuf}, nil
		}

		fn, err := e.backend.ptxReg.GetFunctionInContext(ptx.ModuleFused, "fused_topk_"+suffix)
		if err != nil {
			_ = valBuf.finalizeOnStreamInContextLocked(stream)
			_ = idxBuf.finalizeOnStreamInContextLocked(stream)
			return nil, err
		}
		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(inPtr))
		ka.PushUint64(uint64(valPtr))
		ka.PushUint64(uint64(idxPtr))
		ka.PushUint64(outer)
		ka.PushUint64(uint64(axisDim))
		ka.PushUint64(inner)
		ka.PushUint32(uint32(p.k))
		ka.PushUint32(smallest)
		err = e.backend.api.LaunchKernel(fn, cappedGrid(totalSlices), 1, 1, 256, 1, 1, 0, stream, ka.ParamsPtr())
		runtime.KeepAlive(ka)
		if err != nil {
			_ = valBuf.finalizeOnStreamInContextLocked(stream)
			_ = idxBuf.finalizeOnStreamInContextLocked(stream)
			return nil, err
		}
		return []*Buffer{valBuf, idxBuf}, nil
	}

	// Host fallback for large k > 64.
	if err := e.execFusedTopKHostFallbackInContext(inBuf, valBuf, idxBuf, int(outer), axisDim, int(inner), p.k, p.smallest, stream); err != nil {
		_ = valBuf.finalizeOnStreamInContextLocked(stream)
		_ = idxBuf.finalizeOnStreamInContextLocked(stream)
		return nil, err
	}
	return []*Buffer{valBuf, idxBuf}, nil
}

func (e *Executable) execFusedTopKHostFallbackInContext(
	inBuf, valBuf, idxBuf *Buffer,
	outer, axisDim, inner, k int,
	smallest bool,
	stream driver.Stream,
) error {
	inBytes := make([]byte, inBuf.shape.ByteSize())
	inPtr, err := inBuf.devicePtrLocked()
	if err != nil {
		return err
	}
	if err := e.backend.api.MemcpyDtoHAsync(unsafe.Pointer(&inBytes[0]), inPtr, uintptr(len(inBytes)), stream); err != nil {
		return err
	}
	if err := e.backend.api.StreamSynchronize(stream); err != nil {
		return err
	}

	elemSize := inBuf.shape.DType.Size()
	outValBytes := make([]byte, valBuf.shape.ByteSize())
	outIdxs := make([]int32, idxBuf.shape.Size())
	order := make([]int32, axisDim)

	for o := range outer {
		for i := range inner {
			inBase := o*axisDim*inner + i
			outBase := o*k*inner + i
			for j := range axisDim {
				order[j] = int32(j)
			}
			slices.SortFunc(order, func(a, b int32) int {
				c := compareHostElem(inBuf.shape.DType, inBytes, inBase+int(a)*inner, inBase+int(b)*inner)
				if c != 0 {
					if smallest {
						return c
					}
					return -c
				}
				return cmp.Compare(a, b)
			})
			for p := range k {
				srcIdx := int(order[p])
				srcOff := (inBase + srcIdx*inner) * elemSize
				dstOff := (outBase + p*inner) * elemSize
				copy(outValBytes[dstOff:dstOff+elemSize], inBytes[srcOff:srcOff+elemSize])
				outIdxs[outBase+p*inner] = order[p]
			}
		}
	}
	if err := e.uploadHostBytesInContext(outValBytes, valBuf, stream); err != nil {
		return err
	}
	idxBytes := unsafe.Slice((*byte)(unsafe.Pointer(&outIdxs[0])), len(outIdxs)*4)
	err = e.uploadHostBytesInContext(idxBytes, idxBuf, stream)
	runtime.KeepAlive(outIdxs)
	runtime.KeepAlive(inBytes)
	return err
}

func compareHostElem(dt dtypes.DType, raw []byte, ia, ib int) int {
	base := unsafe.Pointer(unsafe.SliceData(raw))
	switch dt {
	case dtypes.Float32:
		s := unsafe.Slice((*float32)(base), len(raw)/4)
		return cmp.Compare(totalOrderF32Host(s[ia]), totalOrderF32Host(s[ib]))
	case dtypes.Float64:
		s := unsafe.Slice((*float64)(base), len(raw)/8)
		return cmp.Compare(totalOrderF64Host(s[ia]), totalOrderF64Host(s[ib]))
	case dtypes.Float16:
		s := unsafe.Slice((*float16.Float16)(base), len(raw)/2)
		return cmp.Compare(totalOrderU16Host(s[ia].Bits()), totalOrderU16Host(s[ib].Bits()))
	case dtypes.BFloat16:
		s := unsafe.Slice((*bfloat16.BFloat16)(base), len(raw)/2)
		return cmp.Compare(totalOrderU16Host(uint16(s[ia])), totalOrderU16Host(uint16(s[ib])))
	case dtypes.Int8:
		s := unsafe.Slice((*int8)(base), len(raw))
		return cmp.Compare(s[ia], s[ib])
	case dtypes.Int16:
		s := unsafe.Slice((*int16)(base), len(raw)/2)
		return cmp.Compare(s[ia], s[ib])
	case dtypes.Int32:
		s := unsafe.Slice((*int32)(base), len(raw)/4)
		return cmp.Compare(s[ia], s[ib])
	case dtypes.Int64:
		s := unsafe.Slice((*int64)(base), len(raw)/8)
		return cmp.Compare(s[ia], s[ib])
	case dtypes.Uint8:
		return cmp.Compare(raw[ia], raw[ib])
	case dtypes.Uint16:
		s := unsafe.Slice((*uint16)(base), len(raw)/2)
		return cmp.Compare(s[ia], s[ib])
	case dtypes.Uint32:
		s := unsafe.Slice((*uint32)(base), len(raw)/4)
		return cmp.Compare(s[ia], s[ib])
	case dtypes.Uint64:
		s := unsafe.Slice((*uint64)(base), len(raw)/8)
		return cmp.Compare(s[ia], s[ib])
	default:
		return 0
	}
}

func totalOrderF32Host(x float32) int32 {
	s := int32(math.Float32bits(x))
	if s < 0 {
		return s ^ 0x7fffffff
	}
	return s
}

func totalOrderF64Host(x float64) int64 {
	s := int64(math.Float64bits(x))
	if s < 0 {
		return s ^ 0x7fffffffffffffff
	}
	return s
}

func totalOrderU16Host(bits uint16) int16 {
	s := int16(bits)
	if s < 0 {
		return s ^ 0x7fff
	}
	return s
}
