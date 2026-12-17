// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cublas

import (
	"math"
	"testing"
	"unsafe"

	"github.com/gomlx/compute-cuda/internal/driver"
)

func TestCuBLASLtBiasAndActivationEpilogue(t *testing.T) {
	drv, err := driver.Load()
	if err != nil {
		t.Skipf("CUDA driver unavailable: %v", err)
	}
	devCtx, err := driver.RetainDeviceContext(drv, 0)
	if err != nil {
		t.Skipf("CUDA device unavailable: %v", err)
	}
	defer func() { _ = devCtx.Release() }()

	lt, err := LoadLt()
	if err != nil {
		t.Skipf("cuBLASLt unavailable: %v", err)
	}

	const M, N, K = 8, 16, 16 // row-major: X[M,K] @ W[K,N] + bias[N] -> Y[M,N]
	xHost := make([]float32, M*K)
	wHost := make([]float32, K*N)
	bHost := make([]float32, N)
	for i := range xHost {
		xHost[i] = float32((i%9)-4) * 0.25
	}
	for i := range wHost {
		wHost[i] = float32((i%7)-3) * 0.2
	}
	for i := range bHost {
		bHost[i] = float32((i%5)-2) * 0.3
	}

	for _, tc := range []struct {
		name     string
		epilogue LtEpilogue
		act      func(float64) float64
	}{
		{"Bias", LtEpilogueBias, func(v float64) float64 { return v }},
		{"ReluBias", LtEpilogueReluBias, func(v float64) float64 {
			if v < 0 {
				return 0
			}
			return v
		}},
		{"GeluBias", LtEpilogueGeluBias, func(v float64) float64 {
			const c = 0.7978845608028654
			return 0.5 * v * (1.0 + math.Tanh(c*(v+0.044715*v*v*v)))
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			yHost := make([]float32, M*N)
			err := devCtx.WithContext(func() error {
				h, err := lt.Create()
				if err != nil {
					return err
				}
				defer func() { _ = lt.Destroy(h) }()

				ws, err := drv.MemAlloc(4 << 20)
				if err != nil {
					return err
				}
				defer func() { _ = drv.MemFree(ws) }()

				xDev, _ := drv.MemAlloc(uintptr(len(xHost) * 4))
				wDev, _ := drv.MemAlloc(uintptr(len(wHost) * 4))
				bDev, _ := drv.MemAlloc(uintptr(len(bHost) * 4))
				yDev, _ := drv.MemAlloc(uintptr(len(yHost) * 4))
				defer func() {
					_ = drv.MemFree(xDev)
					_ = drv.MemFree(wDev)
					_ = drv.MemFree(bDev)
					_ = drv.MemFree(yDev)
				}()

				stream := devCtx.ComputeStream()
				_ = drv.MemcpyHtoDAsync(xDev, unsafe.Pointer(&xHost[0]), uintptr(len(xHost)*4), stream)
				_ = drv.MemcpyHtoDAsync(wDev, unsafe.Pointer(&wHost[0]), uintptr(len(wHost)*4), stream)
				_ = drv.MemcpyHtoDAsync(bDev, unsafe.Pointer(&bHost[0]), uintptr(len(bHost)*4), stream)

				// Row-major Y[M,N] = X[M,K] @ W[K,N] => col-major Y^T[N,M] = W^T[N,K] @ X^T[K,M]
				// with OpN on W^T[N,K] and OpN on X^T[K,M].
				key := LtPlanKey{
					M:           N,
					N:           M,
					K:           K,
					TransA:      OpN,
					TransB:      OpN,
					AType:       DataR32F,
					BType:       DataR32F,
					DType:       DataR32F,
					BiasType:    DataR32F,
					ComputeType: Compute32F,
					Epilogue:    tc.epilogue,
				}
				plan, err := lt.CreatePlan(h, key, 4<<20)
				if err != nil {
					return err
				}
				if plan == nil {
					t.Skipf("cuBLASLt heuristic returned no plan for %s", tc.name)
				}
				defer lt.DestroyPlan(plan)

				alpha, beta := float32(1.0), float32(0.0)
				if err := lt.ExecutePlan(h, plan, unsafe.Pointer(&alpha), unsafe.Pointer(&beta), wDev, xDev, 0, yDev, bDev, ws, 4<<20, stream); err != nil {
					return err
				}
				if err := drv.MemcpyDtoHAsync(unsafe.Pointer(&yHost[0]), yDev, uintptr(len(yHost)*4), stream); err != nil {
					return err
				}
				return drv.StreamSynchronize(stream)
			})
			if err != nil {
				t.Fatalf("cuBLASLt %s failed: %+v", tc.name, err)
			}

			for r := range M {
				for c := range N {
					sum := float64(bHost[c])
					for k := range K {
						sum += float64(xHost[r*K+k]) * float64(wHost[k*N+c])
					}
					want := tc.act(sum)
					got := float64(yHost[r*N+c])
					if diff := math.Abs(got - want); diff > 1e-4 {
						t.Fatalf("%s(%d,%d): got=%v want=%v diff=%v", tc.name, r, c, got, want, diff)
					}
				}
			}
		})
	}
}

func TestCuBLASLtResidualBetaOne(t *testing.T) {
	drv, err := driver.Load()
	if err != nil {
		t.Skipf("CUDA driver unavailable: %v", err)
	}
	devCtx, err := driver.RetainDeviceContext(drv, 0)
	if err != nil {
		t.Skipf("CUDA device unavailable: %v", err)
	}
	defer func() { _ = devCtx.Release() }()

	lt, err := LoadLt()
	if err != nil {
		t.Skipf("cuBLASLt unavailable: %v", err)
	}

	const M, N, K = 8, 16, 16
	xHost := make([]float32, M*K)
	wHost := make([]float32, K*N)
	bHost := make([]float32, N)
	cHost := make([]float32, M*N)
	for i := range xHost {
		xHost[i] = float32((i%9)-4) * 0.25
	}
	for i := range wHost {
		wHost[i] = float32((i%7)-3) * 0.2
	}
	for i := range bHost {
		bHost[i] = float32((i%5)-2) * 0.3
	}
	for i := range cHost {
		cHost[i] = float32((i%11)-5) * 0.15
	}

	for _, tc := range []struct {
		name     string
		epilogue LtEpilogue
		hasBias  bool
		inPlace  bool
		relu     bool
	}{
		{"DefaultOutOfPlace", LtEpilogueDefault, false, false, false},
		{"BiasOutOfPlace", LtEpilogueBias, true, false, false},
		{"BiasInPlace", LtEpilogueBias, true, true, false},
		{"ReluBiasOutOfPlace", LtEpilogueReluBias, true, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			yHost := make([]float32, M*N)
			err := devCtx.WithContext(func() error {
				h, err := lt.Create()
				if err != nil {
					return err
				}
				defer func() { _ = lt.Destroy(h) }()
				ws, err := drv.MemAlloc(4 << 20)
				if err != nil {
					return err
				}
				defer func() { _ = drv.MemFree(ws) }()
				xDev, _ := drv.MemAlloc(uintptr(len(xHost) * 4))
				wDev, _ := drv.MemAlloc(uintptr(len(wHost) * 4))
				bDev, _ := drv.MemAlloc(uintptr(len(bHost) * 4))
				cDev, _ := drv.MemAlloc(uintptr(len(cHost) * 4))
				yDev, _ := drv.MemAlloc(uintptr(len(yHost) * 4))
				defer func() {
					_ = drv.MemFree(xDev)
					_ = drv.MemFree(wDev)
					_ = drv.MemFree(bDev)
					_ = drv.MemFree(cDev)
					_ = drv.MemFree(yDev)
				}()
				stream := devCtx.ComputeStream()
				_ = drv.MemcpyHtoDAsync(xDev, unsafe.Pointer(&xHost[0]), uintptr(len(xHost)*4), stream)
				_ = drv.MemcpyHtoDAsync(wDev, unsafe.Pointer(&wHost[0]), uintptr(len(wHost)*4), stream)
				_ = drv.MemcpyHtoDAsync(bDev, unsafe.Pointer(&bHost[0]), uintptr(len(bHost)*4), stream)
				_ = drv.MemcpyHtoDAsync(cDev, unsafe.Pointer(&cHost[0]), uintptr(len(cHost)*4), stream)
				key := LtPlanKey{
					M:           N,
					N:           M,
					K:           K,
					TransA:      OpN,
					TransB:      OpN,
					AType:       DataR32F,
					BType:       DataR32F,
					DType:       DataR32F,
					BiasType:    DataR32F,
					ComputeType: Compute32F,
					Epilogue:    tc.epilogue,
				}
				plan, err := lt.CreatePlan(h, key, 4<<20)
				if err != nil {
					return err
				}
				if plan == nil {
					t.Skipf("cuBLASLt heuristic returned no plan for %s", tc.name)
				}
				defer lt.DestroyPlan(plan)

				alpha, beta := float32(1.0), float32(1.0)
				dPtr := yDev
				if tc.inPlace {
					dPtr = cDev
				}
				biasPtr := driver.DevicePtr(0)
				if tc.hasBias {
					biasPtr = bDev
				}
				if err := lt.ExecutePlan(h, plan, unsafe.Pointer(&alpha), unsafe.Pointer(&beta), wDev, xDev, cDev, dPtr, biasPtr, ws, 4<<20, stream); err != nil {
					return err
				}
				if err := drv.MemcpyDtoHAsync(unsafe.Pointer(&yHost[0]), dPtr, uintptr(len(yHost)*4), stream); err != nil {
					return err
				}
				return drv.StreamSynchronize(stream)
			})
			if err != nil {
				t.Fatalf("cuBLASLt %s failed: %+v", tc.name, err)
			}
			for r := range M {
				for c := range N {
					sum := float64(cHost[r*N+c])
					if tc.hasBias {
						sum += float64(bHost[c])
					}
					for k := range K {
						sum += float64(xHost[r*K+k]) * float64(wHost[k*N+c])
					}
					if tc.relu && sum < 0 {
						sum = 0
					}
					got := float64(yHost[r*N+c])
					if diff := math.Abs(got - sum); diff > 1e-4 {
						t.Fatalf("%s(%d,%d): got=%v want=%v diff=%v", tc.name, r, c, got, sum, diff)
					}
				}
			}
		})
	}
}
