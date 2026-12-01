// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudnn

import (
	"math"
	"testing"
	"unsafe"

	"github.com/gomlx/compute-cuda/internal/driver"
)

func TestCuDNNConv2DFwdBiasReluAndBwdFilter(t *testing.T) {
	capi, err := Load()
	if err != nil {
		t.Skipf("cuDNN unavailable: %v", err)
	}
	dapi, err := driver.Load()
	if err != nil {
		t.Skipf("CUDA driver unavailable: %v", err)
	}
	devCtx, err := driver.RetainDeviceContext(dapi, 0)
	if err != nil {
		t.Skipf("CUDA device 0 unavailable: %v", err)
	}
	defer func() { _ = devCtx.Release() }()

	err = devCtx.WithContext(func() error {
		h, err := capi.Create()
		if err != nil {
			return err
		}
		defer func() { _ = capi.Destroy(h) }()
		if err := capi.SetStream(h, devCtx.ComputeStream()); err != nil {
			return err
		}

		// Simple 1x2x2x1 input, 1x1x1x2 filter (OHWI: [2,1,1,1]), bias [2], ReLU.
		xHost := []float32{1, -2, 3, -4}
		wHost := []float32{2, -1}    // ch0: 2*x, ch1: -1*x
		bHost := []float32{0.5, 0.5} // ch0: relu(2*x+0.5), ch1: relu(-x+0.5)
		yHost := make([]float32, 8)  // [1, 2, 2, 2]

		wsSize := uintptr(4 << 20)
		wsPtr, err := dapi.MemAlloc(wsSize)
		if err != nil {
			return err
		}
		defer func() { _ = dapi.MemFree(wsPtr) }()

		allocCopy := func(vals []float32) (driver.DevicePtr, error) {
			p, err := dapi.MemAlloc(uintptr(len(vals) * 4))
			if err != nil {
				return 0, err
			}
			if err := dapi.MemcpyHtoDAsync(p, unsafe.Pointer(&vals[0]), uintptr(len(vals)*4), devCtx.ComputeStream()); err != nil {
				_ = dapi.MemFree(p)
				return 0, err
			}
			return p, nil
		}
		xPtr, err := allocCopy(xHost)
		if err != nil {
			return err
		}
		defer func() { _ = dapi.MemFree(xPtr) }()
		wPtr, err := allocCopy(wHost)
		if err != nil {
			return err
		}
		defer func() { _ = dapi.MemFree(wPtr) }()
		bPtr, err := allocCopy(bHost)
		if err != nil {
			return err
		}
		defer func() { _ = dapi.MemFree(bPtr) }()
		yPtr, err := dapi.MemAlloc(uintptr(len(yHost) * 4))
		if err != nil {
			return err
		}
		defer func() { _ = dapi.MemFree(yPtr) }()

		key := Conv2DPlanKey{
			Kind: Conv2DFwdBiasAct, DataType: DataFloat, ComputeType: DataFloat,
			MathType: MathFMA, ActMode: ActivationRelu,
			B: 1, InH: 2, InW: 2, CIn: 1, OutH: 2, OutW: 2, COut: 2,
			KH: 1, KW: 1, PadH: 0, PadW: 0, StrideH: 1, StrideW: 1, DilH: 1, DilW: 1,
		}
		plan, err := capi.CreateConv2DPlan(h, key, wsSize)
		if err != nil {
			return err
		}
		defer capi.DestroyConv2DPlan(plan)

		if err := capi.ExecuteConv2DPlan(h, plan, xPtr, wPtr, bPtr, yPtr, wsPtr, wsSize); err != nil {
			return err
		}
		if err := dapi.MemcpyDtoHAsync(unsafe.Pointer(&yHost[0]), yPtr, uintptr(len(yHost)*4), devCtx.ComputeStream()); err != nil {
			return err
		}
		if err := dapi.StreamSynchronize(devCtx.ComputeStream()); err != nil {
			return err
		}

		wantY := []float32{2.5, 0, 0, 2.5, 6.5, 0, 0, 4.5}
		for i, want := range wantY {
			if math.Abs(float64(yHost[i]-want)) > 1e-4 {
				t.Errorf("fwd y[%d] = %v, want %v", i, yHost[i], want)
			}
		}

		// BwdFilter with dy = ones([1, 2, 2, 2]): dw[k] = sum(x) = 1 - 2 + 3 - 4 = -2.
		dyHost := []float32{1, 2, 1, 2, 1, 2, 1, 2}
		dyPtr, err := allocCopy(dyHost)
		if err != nil {
			return err
		}
		defer func() { _ = dapi.MemFree(dyPtr) }()
		dwPtr, err := dapi.MemAlloc(8)
		if err != nil {
			return err
		}
		defer func() { _ = dapi.MemFree(dwPtr) }()

		bwdKey := Conv2DPlanKey{
			Kind: Conv2DBwdFilter, DataType: DataFloat, ComputeType: DataFloat,
			MathType: MathFMA,
			B: 1, InH: 2, InW: 2, CIn: 1, OutH: 2, OutW: 2, COut: 2,
			KH: 1, KW: 1, PadH: 0, PadW: 0, StrideH: 1, StrideW: 1, DilH: 1, DilW: 1,
		}
		bwdPlan, err := capi.CreateConv2DPlan(h, bwdKey, wsSize)
		if err != nil {
			return err
		}
		defer capi.DestroyConv2DPlan(bwdPlan)

		if err := capi.ExecuteConv2DPlan(h, bwdPlan, xPtr, dwPtr, 0, dyPtr, wsPtr, wsSize); err != nil {
			return err
		}
		dwHost := make([]float32, 2)
		if err := dapi.MemcpyDtoHAsync(unsafe.Pointer(&dwHost[0]), dwPtr, 8, devCtx.ComputeStream()); err != nil {
			return err
		}
		if err := dapi.StreamSynchronize(devCtx.ComputeStream()); err != nil {
			return err
		}
		wantDW := []float32{-2.0, -4.0}
		for i, want := range wantDW {
			if math.Abs(float64(dwHost[i]-want)) > 1e-4 {
				t.Errorf("bwd dw[%d] = %v, want %v", i, dwHost[i], want)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("cuDNN test failed: %+v", err)
	}
}
