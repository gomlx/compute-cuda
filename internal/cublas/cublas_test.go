// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cublas

import (
	"errors"
	"math"
	"runtime"
	"testing"
	"unsafe"

	"github.com/gomlx/compute-cuda/internal/driver"
)

func TestCuBLASGemmAndBatched(t *testing.T) {
	drv, err := driver.Load()
	if err != nil {
		if errors.Is(err, driver.ErrDriverUnavailable) {
			t.Skipf("CUDA driver unavailable: %v", err)
		}
		t.Fatalf("driver.Load() failed: %+v", err)
	}
	blas, err := Load()
	if err != nil {
		if errors.Is(err, ErrUnavailable) {
			t.Skipf("cuBLAS unavailable: %v", err)
		}
		t.Fatalf("cublas.Load() failed: %+v", err)
	}
	devCtx, err := driver.RetainDeviceContext(drv, 0)
	if err != nil {
		t.Fatalf("RetainDeviceContext failed: %+v", err)
	}
	defer func() { _ = devCtx.Release() }()

	err = devCtx.WithContext(func() error {
		h, err := blas.Create()
		if err != nil {
			return err
		}
		defer func() { _ = blas.Destroy(h) }()

		ver, err := blas.Version(h)
		if err != nil {
			return err
		}
		t.Logf("Loaded %s (version %d)", blas.LibraryPath(), ver)

		stream := devCtx.ComputeStream()
		if err := blas.SetStream(h, stream); err != nil {
			return err
		}

		// Row-major A[2, 3] * B[3, 2] = C[2, 2]:
		// A = [[1, 2, 3], [4, 5, 6]], B = [[7, 8], [9, 10], [11, 12]]
		// C = [[58, 64], [139, 154]]
		hostA := []float32{1, 2, 3, 4, 5, 6}
		hostB := []float32{7, 8, 9, 10, 11, 12}
		hostC := make([]float32, 4)

		dA, err := drv.MemAlloc(uintptr(len(hostA) * 4))
		if err != nil {
			return err
		}
		defer func() { _ = drv.MemFree(dA) }()
		dB, err := drv.MemAlloc(uintptr(len(hostB) * 4))
		if err != nil {
			return err
		}
		defer func() { _ = drv.MemFree(dB) }()
		dC, err := drv.MemAlloc(uintptr(len(hostC) * 4))
		if err != nil {
			return err
		}
		defer func() { _ = drv.MemFree(dC) }()

		if err := drv.MemcpyHtoDAsync(dA, unsafe.Pointer(&hostA[0]), uintptr(len(hostA)*4), stream); err != nil {
			return err
		}
		if err := drv.MemcpyHtoDAsync(dB, unsafe.Pointer(&hostB[0]), uintptr(len(hostB)*4), stream); err != nil {
			return err
		}

		alpha := float32(1)
		beta := float32(0)
		// C^T = B^T * A^T -> m=N=2, n=M=2, k=3
		if err := blas.GemmEx(
			h, OpN, OpN,
			2, 2, 3,
			unsafe.Pointer(&alpha),
			dB, DataR32F, 2,
			dA, DataR32F, 3,
			unsafe.Pointer(&beta),
			dC, DataR32F, 2,
			Compute32F, GemmDefault,
		); err != nil {
			return err
		}
		if err := drv.MemcpyDtoHAsync(unsafe.Pointer(&hostC[0]), dC, uintptr(len(hostC)*4), stream); err != nil {
			return err
		}
		if err := drv.StreamSynchronize(stream); err != nil {
			return err
		}
		runtime.KeepAlive(hostA)
		runtime.KeepAlive(hostB)
		want := []float32{58, 64, 139, 154}
		for i, w := range want {
			if math.Abs(float64(hostC[i]-w)) > 1e-4 {
				t.Errorf("GemmEx[%d] = %v, want %v", i, hostC[i], w)
			}
		}

		// Batched GEMM (batch=2, M=2, K=2, N=2)
		bA := []float32{1, 2, 3, 4, 2, 0, 0, 2}
		bB := []float32{10, 11, 12, 13, 5, 6, 7, 8}
		bC := make([]float32, 8)
		dBA, err := drv.MemAlloc(uintptr(len(bA) * 4))
		if err != nil {
			return err
		}
		defer func() { _ = drv.MemFree(dBA) }()
		dBB, err := drv.MemAlloc(uintptr(len(bB) * 4))
		if err != nil {
			return err
		}
		defer func() { _ = drv.MemFree(dBB) }()
		dBC, err := drv.MemAlloc(uintptr(len(bC) * 4))
		if err != nil {
			return err
		}
		defer func() { _ = drv.MemFree(dBC) }()

		if err := drv.MemcpyHtoDAsync(dBA, unsafe.Pointer(&bA[0]), uintptr(len(bA)*4), stream); err != nil {
			return err
		}
		if err := drv.MemcpyHtoDAsync(dBB, unsafe.Pointer(&bB[0]), uintptr(len(bB)*4), stream); err != nil {
			return err
		}
		if err := blas.GemmStridedBatchedEx(
			h, OpN, OpN,
			2, 2, 2,
			unsafe.Pointer(&alpha),
			dBB, DataR32F, 2, 4,
			dBA, DataR32F, 2, 4,
			unsafe.Pointer(&beta),
			dBC, DataR32F, 2, 4,
			2, Compute32F, GemmDefault,
		); err != nil {
			return err
		}
		if err := drv.MemcpyDtoHAsync(unsafe.Pointer(&bC[0]), dBC, uintptr(len(bC)*4), stream); err != nil {
			return err
		}
		if err := drv.StreamSynchronize(stream); err != nil {
			return err
		}
		runtime.KeepAlive(bA)
		runtime.KeepAlive(bB)
		wantB := []float32{34, 37, 78, 85, 10, 12, 14, 16}
		for i, w := range wantB {
			if math.Abs(float64(bC[i]-w)) > 1e-4 {
				t.Errorf("GemmStridedBatchedEx[%d] = %v, want %v", i, bC[i], w)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("cuBLAS test failed: %+v", err)
	}
}
