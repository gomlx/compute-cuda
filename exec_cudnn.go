// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/cudnn"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

const (
	maxCachedCuDNNPlans = 512
	// Below ~20 MiB of materialized im2col scratch, our vectorized im2col_2d_nhwc + cuBLASLt
	// (with fused bias+activation epilogue and zero filter transpose) fits in GPU L2 cache and
	// outperforms cuDNN's filter-transpose + separate bias/act pass. Above 20 MiB, cuDNN's
	// implicit-GEMM Tensor Core kernels eliminate huge im2col VRAM traffic and win decisively.
	cudnnMinIm2ColBytes = 20 << 20
)

func dtypeToCuDNN(dt dtypes.DType) (dataType, computeType cudnn.DataType, ok bool) {
	switch dt {
	case dtypes.Float32:
		return cudnn.DataFloat, cudnn.DataFloat, true
	case dtypes.Float16:
		return cudnn.DataHalf, cudnn.DataFloat, true
	case dtypes.BFloat16:
		return cudnn.DataBFloat16, cudnn.DataFloat, true
	default:
		return 0, 0, false
	}
}

func (e *Executable) cudnnMathType(dt dtypes.DType) cudnn.MathType {
	if dt == dtypes.Float32 {
		if e.backend.cfg.tf32 && e.backend.devCtx.Info().SupportsNativeBF16() {
			return cudnn.MathTensorOp
		}
		return cudnn.MathFMA
	}
	return cudnn.MathTensorOp
}

func getOrCreateCuDNNPlan(lane *execLane, stream driver.Stream, api *cudnn.API, h cudnn.Handle, key cudnn.Conv2DPlanKey, wsSize uintptr) *cudnn.Conv2DPlan {
	plans := lane.cudnnPlansForStream(stream)
	if plan, ok := plans[key]; ok {
		return plan
	}
	plan, err := api.CreateConv2DPlan(h, key, wsSize)
	if err != nil {
		plan = nil
	}
	if len(plans) >= maxCachedCuDNNPlans {
		for k, old := range plans {
			if old != nil {
				api.DestroyConv2DPlan(old)
			}
			delete(plans, k)
			break
		}
	}
	plans[key] = plan
	return plan
}

// tryExecCuDNNConv2DFwdInContext attempts to execute a 2D NHWC forward or dInput convolution
// (with optional fused bias and activation) via optional cuDNN implicit-GEMM/Tensor Core
// kernels, eliminating global-memory im2col materialization.
// Returns (true, nil) if executed, (false, nil) to fall back to im2col + cuBLAS, or (true, err).
func (e *Executable) tryExecCuDNNConv2DFwdInContext(
	p convGeneralParams,
	input, kernel *Buffer,
	epBufs convEpilogueBufs,
	out *Buffer,
	isHWOI, isOHWI bool,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (bool, error) {
	// cuDNN 2D conv requires symmetric padding and unit input dilation.
	var padH, padW int
	if len(p.Paddings) >= 2 {
		if p.Paddings[0][0] != p.Paddings[0][1] || p.Paddings[1][0] != p.Paddings[1][1] ||
			p.Paddings[0][0] < 0 || p.Paddings[1][0] < 0 {
			return false, nil
		}
		padH, padW = p.Paddings[0][0], p.Paddings[1][0]
	}
	for _, d := range p.InputDilations {
		if d != 1 {
			return false, nil
		}
	}
	sH, sW := 1, 1
	if len(p.Strides) >= 2 {
		sH, sW = p.Strides[0], p.Strides[1]
	}
	dH, dW := 1, 1
	if len(p.KernelDilations) >= 2 {
		dH, dW = p.KernelDilations[0], p.KernelDilations[1]
	}

	B := input.shape.Dimensions[0]
	iH, iW, cIn := input.shape.Dimensions[1], input.shape.Dimensions[2], input.shape.Dimensions[3]
	oH, oW, cOut := out.shape.Dimensions[1], out.shape.Dimensions[2], out.shape.Dimensions[3]
	var kH, kW int
	var kPerm []int
	if isOHWI {
		kH, kW = kernel.shape.Dimensions[1], kernel.shape.Dimensions[2]
		kPerm = []int{0, 1, 2, 3}
	} else {
		kH, kW = kernel.shape.Dimensions[0], kernel.shape.Dimensions[1]
		kPerm = []int{3, 0, 1, 2}
		if isHWOI {
			kPerm = []int{2, 0, 1, 3}
		}
	}
	return e.tryExecCuDNNConvFwdNHWCInContext(
		p, input, kernel, epBufs, out,
		B, iH, iW, cIn, oH, oW, cOut, kH, kW, padH, padW, sH, sW, dH, dW,
		kPerm, deviceNum, stream,
	)
}

// tryExecCuDNNConv1DFwdInContext executes a 1D ChannelsLast [B, T, C] convolution as an
// equivalent 2D NHWC [B, 1, T, C] cuDNN implicit-GEMM Tensor Core convolution (zero im2col!).
func (e *Executable) tryExecCuDNNConv1DFwdInContext(
	p convGeneralParams,
	input, kernel, bias, res, out *Buffer,
	isKOI bool,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (bool, error) {
	var padW int
	if len(p.Paddings) >= 1 {
		if p.Paddings[0][0] != p.Paddings[0][1] || p.Paddings[0][0] < 0 {
			return false, nil
		}
		padW = p.Paddings[0][0]
	}
	for _, d := range p.InputDilations {
		if d != 1 {
			return false, nil
		}
	}
	sW := 1
	if len(p.Strides) >= 1 && p.Strides[0] > 0 {
		sW = p.Strides[0]
	}
	dW := 1
	if len(p.KernelDilations) >= 1 && p.KernelDilations[0] > 0 {
		dW = p.KernelDilations[0]
	}

	B := input.shape.Dimensions[0]
	iW, cIn := input.shape.Dimensions[1], input.shape.Dimensions[2]
	oW, cOut := out.shape.Dimensions[1], out.shape.Dimensions[2]
	kW := kernel.shape.Dimensions[0]

	// cuDNN NHWC filter layout for [C_out, 1, K, C_in] is memory-identical to [C_out, K, C_in].
	kPerm := []int{2, 0, 1}
	if isKOI {
		kPerm = []int{1, 0, 2}
	}
	return e.tryExecCuDNNConvFwdNHWCInContext(
		p, input, kernel, convEpilogueBufs{bias: bias, res: res}, out,
		B, 1, iW, cIn, 1, oW, cOut, 1, kW, 0, padW, 1, sW, 1, dW,
		kPerm, deviceNum, stream,
	)
}

func (e *Executable) tryExecCuDNNConvFwdNHWCInContext(
	p convGeneralParams,
	input, kernel *Buffer,
	epBufs convEpilogueBufs,
	out *Buffer,
	B, iH, iW, cIn, oH, oW, cOut, kH, kW, padH, padW, sH, sW, dH, dW int,
	kPerm []int,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (bool, error) {
	if !e.backend.cfg.useCuDNN {
		return false, nil
	}
	dt := out.shape.DType
	cudnnDT, computeDT, ok := dtypeToCuDNN(dt)
	if !ok {
		return false, nil
	}
	if dt == dtypes.BFloat16 && !e.backend.devCtx.Info().SupportsNativeBF16() {
		return false, nil
	}

	zeroFilterTranspose := isIdentityPermIgnoringOnes(kernel.shape.Dimensions, kPerm)
	gc := p.ChannelGroupCount
	if gc < 1 {
		gc = 1
	}
	im2colBytes := int64(B) * int64(oH) * int64(oW) * int64(kH) * int64(kW) * int64(cIn/gc) * int64(dt.Size())
	if !zeroFilterTranspose && im2colBytes < cudnnMinIm2ColBytes {
		return false, nil
	}

	// Verify exact cuDNN output spatial formula.
	effKH := dH*(kH-1) + 1
	effKW := dW*(kW-1) + 1
	if (iH+2*padH-effKH)/sH+1 != oH || (iW+2*padW-effKW)/sW+1 != oW {
		return false, nil
	}

	lane := e.backend.laneForStream(stream)
	api, h, ws, wsSize := lane.initCuDNNOnStreamInContext(stream)
	if api == nil {
		return false, nil
	}

	// Always use plain cudnnConvolutionForward (which dispatches full Tensor Core kernels on
	// Ampere/Hopper/Blackwell) + vectorized fused_bias_act rather than cuDNN's deprecated
	// cudnnConvolutionBiasActivationForward (which falls back to slower non-Tensor-Core kernels
	// on newer GPUs — e.g. 59.8us vs 23.3us + 4us on RTX 5090).
	postBiasAct := hasConvEpilogue(p, epBufs)
	key := cudnn.Conv2DPlanKey{
		Kind:        cudnn.Conv2DFwd,
		DataType:    cudnnDT,
		ComputeType: computeDT,
		MathType:    e.cudnnMathType(dt),
		Groups:      int32(gc),
		B:           int32(B),
		InH:         int32(iH),
		InW:         int32(iW),
		CIn:         int32(cIn),
		OutH:        int32(oH),
		OutW:        int32(oW),
		COut:        int32(cOut),
		KH:          int32(kH),
		KW:          int32(kW),
		PadH:        int32(padH),
		PadW:        int32(padW),
		StrideH:     int32(sH),
		StrideW:     int32(sW),
		DilH:        int32(dH),
		DilW:        int32(dW),
	}
	plan := getOrCreateCuDNNPlan(lane, stream, api, h, key, wsSize)
	if plan == nil {
		return false, nil
	}

	wBuf := kernel
	var wTemp *Buffer
	if !isIdentityPermIgnoringOnes(kernel.shape.Dimensions, kPerm) {
		var err error
		wTemp, err = e.transposeTempInContext(kernel, kPerm, deviceNum, stream)
		if err != nil {
			return true, err
		}
		defer func() { _ = wTemp.finalizeOnStreamInContextLocked(stream) }()
		wBuf = wTemp
	}

	xPtr, err := input.devicePtrLocked()
	if err != nil {
		return true, err
	}
	wPtr, err := wBuf.devicePtrLocked()
	if err != nil {
		return true, err
	}
	yPtr, err := out.devicePtrLocked()
	if err != nil {
		return true, err
	}

	if err := api.ExecuteConv2DPlan(h, plan, xPtr, wPtr, 0, yPtr, ws, wsSize); err != nil {
		return true, err
	}
	if postBiasAct {
		return true, e.launchConvEpilogueInContext(p, out, epBufs, stream)
	}
	return true, nil
}

// tryExecCuDNNConv2DBwdFilterInContext attempts to execute a 2D NHWC weight gradient (dKernel)
// convolution via cuDNN cudnnConvolutionBackwardFilter, eliminating im2col global memory traffic.
func (e *Executable) tryExecCuDNNConv2DBwdFilterInContext(
	p convGeneralParams,
	input, dOut, out *Buffer,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (bool, error) {
	if !e.backend.cfg.useCuDNN {
		return false, nil
	}
	dt := out.shape.DType
	cudnnDT, computeDT, ok := dtypeToCuDNN(dt)
	if !ok {
		return false, nil
	}
	if dt == dtypes.BFloat16 && !e.backend.devCtx.Info().SupportsNativeBF16() {
		return false, nil
	}
	var padH, padW int
	if len(p.Paddings) >= 2 {
		if p.Paddings[0][0] != p.Paddings[0][1] || p.Paddings[1][0] != p.Paddings[1][1] ||
			p.Paddings[0][0] < 0 || p.Paddings[1][0] < 0 {
			return false, nil
		}
		padH, padW = p.Paddings[0][0], p.Paddings[1][0]
	}
	for _, d := range p.InputDilations {
		if d != 1 {
			return false, nil
		}
	}
	// In GoMLX's convVJPWrtKernel: forward stride == p.KernelDilations, forward dilation == p.Strides.
	fwdStrideH, fwdStrideW := 1, 1
	if len(p.KernelDilations) >= 2 {
		fwdStrideH, fwdStrideW = p.KernelDilations[0], p.KernelDilations[1]
	}
	fwdDilH, fwdDilW := 1, 1
	if len(p.Strides) >= 2 {
		fwdDilH, fwdDilW = p.Strides[0], p.Strides[1]
	}

	B := input.shape.Dimensions[0]
	iH, iW, cIn := input.shape.Dimensions[1], input.shape.Dimensions[2], input.shape.Dimensions[3]
	vH, vW, cOut := dOut.shape.Dimensions[1], dOut.shape.Dimensions[2], dOut.shape.Dimensions[3]
	kH, kW := out.shape.Dimensions[0], out.shape.Dimensions[1]

	im2colBytes := int64(B) * int64(vH) * int64(vW) * int64(kH) * int64(kW) * int64(cIn) * int64(dt.Size())
	if im2colBytes < cudnnMinIm2ColBytes {
		return false, nil
	}

	effKH := fwdDilH*(kH-1) + 1
	effKW := fwdDilW*(kW-1) + 1
	if (iH+2*padH-effKH)/fwdStrideH+1 != vH || (iW+2*padW-effKW)/fwdStrideW+1 != vW {
		return false, nil
	}

	lane := e.backend.laneForStream(stream)
	api, h, ws, wsSize := lane.initCuDNNOnStreamInContext(stream)
	if api == nil {
		return false, nil
	}

	key := cudnn.Conv2DPlanKey{
		Kind:        cudnn.Conv2DBwdFilter,
		DataType:    cudnnDT,
		ComputeType: computeDT,
		MathType:    e.cudnnMathType(dt),
		B:           int32(B),
		InH:         int32(iH),
		InW:         int32(iW),
		CIn:         int32(cIn),
		OutH:        int32(vH),
		OutW:        int32(vW),
		COut:        int32(cOut),
		KH:          int32(kH),
		KW:          int32(kW),
		PadH:        int32(padH),
		PadW:        int32(padW),
		StrideH:     int32(fwdStrideH),
		StrideW:     int32(fwdStrideW),
		DilH:        int32(fwdDilH),
		DilW:        int32(fwdDilW),
	}
	// Cap BwdFilter workspace at 32 MiB: on large spatial convs (e.g. 64x64x64->32),
	// cuDNN's heuristic picks ALGO_1 (>35 MiB ws) which can be slower than zero-workspace
	// ALGO_0 on Ampere/Hopper/Blackwell (e.g. 209us vs 123us on RTX 5090).
	bwdWSLimit := min(wsSize, uintptr(32<<20))
	plan := getOrCreateCuDNNPlan(lane, stream, api, h, key, bwdWSLimit)
	if plan == nil {
		return false, nil
	}

	xPtr, err := input.devicePtrLocked()
	if err != nil {
		return true, err
	}
	dyPtr, err := dOut.devicePtrLocked()
	if err != nil {
		return true, err
	}

	// cuDNN writes dw in OHWI layout [C_out, kH, kW, C_in]. If transpose is identity (e.g. C_out==1),
	// write directly into out; otherwise write to tiny OHWI temp and transpose [1, 2, 3, 0] -> HWIO.
	dwPerm := []int{1, 2, 3, 0}
	ohwiShape := shapes.Make(dt, cOut, kH, kW, cIn)
	if isIdentityPermIgnoringOnes(ohwiShape.Dimensions, dwPerm) {
		outPtr, err := out.devicePtrLocked()
		if err != nil {
			return true, err
		}
		return true, api.ExecuteConv2DPlan(h, plan, xPtr, outPtr, 0, dyPtr, ws, wsSize)
	}

	dwTemp, err := e.backend.newExecBufferOnStreamInContextLocked(deviceNum, ohwiShape, stream)
	if err != nil {
		return true, err
	}
	defer func() { _ = dwTemp.finalizeOnStreamInContextLocked(stream) }()

	dwPtr, err := dwTemp.devicePtrLocked()
	if err != nil {
		return true, err
	}
	if err := api.ExecuteConv2DPlan(h, plan, xPtr, dwPtr, 0, dyPtr, ws, wsSize); err != nil {
		return true, err
	}
	inStrides := ptx.RowMajorStrides(dwTemp.shape.Dimensions)
	var spec ptx.StridedCopySpec
	spec.Rank = uint32(len(dwPerm))
	for i, pAxis := range dwPerm {
		spec.Dims[i] = uint64(out.shape.Dimensions[i])
		spec.Strides[i] = int64(inStrides[pAxis])
	}
	return true, e.launchStridedKernelInContext("strided_copy", dwTemp, out, uint64(out.shape.Size()), spec, stream)
}

// tryExecCuDNNConv2DNCHWInContext executes a 2D NCHW forward convolution with OIHW filter
// via optional cuDNN TensorNCHW implicit-GEMM/Winograd Tensor Core kernels. Unlike NHWC,
// NCHW + OIHW matches cuDNN's native layout with zero filter transpose and zero im2col.
func (e *Executable) tryExecCuDNNConv2DNCHWInContext(
	p convGeneralParams,
	input, kernel, out *Buffer,
	stream driver.Stream,
) (bool, error) {
	if !e.backend.cfg.useCuDNN {
		return false, nil
	}
	dt := out.shape.DType
	cudnnDT, computeDT, ok := dtypeToCuDNN(dt)
	if !ok {
		return false, nil
	}
	if dt == dtypes.BFloat16 && !e.backend.devCtx.Info().SupportsNativeBF16() {
		return false, nil
	}
	var padH, padW int
	if len(p.Paddings) >= 2 {
		if p.Paddings[0][0] != p.Paddings[0][1] || p.Paddings[1][0] != p.Paddings[1][1] ||
			p.Paddings[0][0] < 0 || p.Paddings[1][0] < 0 {
			return false, nil
		}
		padH, padW = p.Paddings[0][0], p.Paddings[1][0]
	}
	for _, d := range p.InputDilations {
		if d > 1 {
			return false, nil
		}
	}
	sH, sW := 1, 1
	if len(p.Strides) >= 2 {
		if p.Strides[0] > 0 {
			sH = p.Strides[0]
		}
		if p.Strides[1] > 0 {
			sW = p.Strides[1]
		}
	}
	dH, dW := 1, 1
	if len(p.KernelDilations) >= 2 {
		if p.KernelDilations[0] > 0 {
			dH = p.KernelDilations[0]
		}
		if p.KernelDilations[1] > 0 {
			dW = p.KernelDilations[1]
		}
	}

	B := input.shape.Dimensions[0]
	cIn, iH, iW := input.shape.Dimensions[1], input.shape.Dimensions[2], input.shape.Dimensions[3]
	cOut, oH, oW := out.shape.Dimensions[1], out.shape.Dimensions[2], out.shape.Dimensions[3]
	kH, kW := kernel.shape.Dimensions[2], kernel.shape.Dimensions[3]
	gc := p.ChannelGroupCount
	if gc < 1 {
		gc = 1
	}

	effKH := dH*(kH-1) + 1
	effKW := dW*(kW-1) + 1
	if (iH+2*padH-effKH)/sH+1 != oH || (iW+2*padW-effKW)/sW+1 != oW {
		return false, nil
	}

	lane := e.backend.laneForStream(stream)
	api, h, ws, wsSize := lane.initCuDNNOnStreamInContext(stream)
	if api == nil {
		return false, nil
	}

	key := cudnn.Conv2DPlanKey{
		Kind:        cudnn.Conv2DFwd,
		IsNCHW:      true,
		DataType:    cudnnDT,
		ComputeType: computeDT,
		MathType:    e.cudnnMathType(dt),
		Groups:      int32(gc),
		B:           int32(B),
		InH:         int32(iH),
		InW:         int32(iW),
		CIn:         int32(cIn),
		OutH:        int32(oH),
		OutW:        int32(oW),
		COut:        int32(cOut),
		KH:          int32(kH),
		KW:          int32(kW),
		PadH:        int32(padH),
		PadW:        int32(padW),
		StrideH:     int32(sH),
		StrideW:     int32(sW),
		DilH:        int32(dH),
		DilW:        int32(dW),
	}
	plan := getOrCreateCuDNNPlan(lane, stream, api, h, key, wsSize)
	if plan == nil {
		return false, nil
	}

	xPtr, err := input.devicePtrLocked()
	if err != nil {
		return true, err
	}
	wPtr, err := kernel.devicePtrLocked()
	if err != nil {
		return true, err
	}
	yPtr, err := out.devicePtrLocked()
	if err != nil {
		return true, err
	}
	return true, api.ExecuteConv2DPlan(h, plan, xPtr, wPtr, 0, yPtr, ws, wsSize)
}
