// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ptx_test

import (
	"errors"
	"runtime"
	"testing"
	"unsafe"

	"github.com/gomlx/compute-cuda/internal/arena"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/shapes"
)

func setupPTXOrSkip(t *testing.T) (*driver.API, *driver.DeviceContext, *ptx.Registry) {
	t.Helper()
	api, err := driver.Load()
	if err != nil {
		if errors.Is(err, driver.ErrDriverUnavailable) {
			t.Skipf("skipping PTX kernel test: %v", err)
		}
		t.Fatalf("driver.Load() failed: %+v", err)
	}
	dc, err := driver.RetainDeviceContext(api, 0)
	if err != nil {
		t.Fatalf("RetainDeviceContext(0) failed: %+v", err)
	}
	reg := ptx.NewRegistry(dc)
	t.Cleanup(func() {
		reg.UnloadAll()
		_ = dc.Release()
	})
	return api, dc, reg
}

func TestBootstrapAddFloat32Sizes(t *testing.T) {
	api, dc, reg := setupPTXOrSkip(t)

	for _, n := range []int{1, 7, 255, 256, 257, 100_000} {
		a := make([]float32, n)
		b := make([]float32, n)
		got := make([]float32, n)
		for i := range n {
			a[i] = float32(i%101) * 0.5
			b[i] = float32((i*3)%97) - 20.0
		}

		byteSize := uintptr(n * 4)
		err := dc.WithContext(func() error {
			fn, err := reg.GetFunctionInContext(ptx.ModuleBootstrap, "add_f32")
			if err != nil {
				return err
			}
			da, err := api.MemAlloc(byteSize)
			if err != nil {
				return err
			}
			defer func() { _ = api.MemFree(da) }()

			db, err := api.MemAlloc(byteSize)
			if err != nil {
				return err
			}
			defer func() { _ = api.MemFree(db) }()

			dout, err := api.MemAlloc(byteSize)
			if err != nil {
				return err
			}
			defer func() { _ = api.MemFree(dout) }()

			if err := api.MemcpyHtoDAsync(da, unsafe.Pointer(unsafe.SliceData(a)), byteSize, dc.ComputeStream()); err != nil {
				return err
			}
			if err := api.MemcpyHtoDAsync(db, unsafe.Pointer(unsafe.SliceData(b)), byteSize, dc.ComputeStream()); err != nil {
				return err
			}

			ka := arena.GetKernelArgs()
			defer arena.PutKernelArgs(ka)
			ka.PushUint64(uint64(da))
			ka.PushUint64(uint64(db))
			ka.PushUint64(uint64(dout))
			ka.PushUint64(uint64(n))

			grid := ptx.Grid1D(uint64(n), ptx.DefaultBlockSize)
			if err := api.LaunchKernel(fn, grid, 1, 1, ptx.DefaultBlockSize, 1, 1, 0, dc.ComputeStream(), ka.ParamsPtr()); err != nil {
				return err
			}
			runtime.KeepAlive(ka)

			if err := api.MemcpyDtoHAsync(unsafe.Pointer(unsafe.SliceData(got)), dout, byteSize, dc.ComputeStream()); err != nil {
				return err
			}
			return api.StreamSynchronize(dc.ComputeStream())
		})
		runtime.KeepAlive(a)
		runtime.KeepAlive(b)
		runtime.KeepAlive(got)
		if err != nil {
			t.Fatalf("n=%d kernel failed: %+v", n, err)
		}

		for i := range n {
			want := a[i] + b[i]
			if got[i] != want {
				t.Fatalf("n=%d mismatch at %d: got %v, want %v", n, i, got[i], want)
			}
		}
	}
}

func TestBootstrapAddBFloat16AndBroadcast(t *testing.T) {
	api, dc, reg := setupPTXOrSkip(t)

	// Verify software BF16 add on compute_75 PTX.
	lhs := []bfloat16.BFloat16{bfloat16.FromFloat32(7), bfloat16.FromFloat32(-2.5)}
	rhs := []bfloat16.BFloat16{bfloat16.FromFloat32(11)}
	got := make([]bfloat16.BFloat16, 2)

	spec, needsBcast, err := ptx.BuildBroadcastSpec(
		shapes.Make(dtypes.BFloat16, 2),
		shapes.Make(dtypes.BFloat16, 1),
		shapes.Make(dtypes.BFloat16, 2),
	)
	if err != nil || !needsBcast {
		t.Fatalf("BuildBroadcastSpec failed: needsBcast=%v, err=%v", needsBcast, err)
	}

	err = dc.WithContext(func() error {
		fn, err := reg.GetFunctionInContext(ptx.ModuleBootstrap, "add_bcast_bf16")
		if err != nil {
			return err
		}
		da, _ := api.MemAlloc(4)
		defer func() { _ = api.MemFree(da) }()
		db, _ := api.MemAlloc(2)
		defer func() { _ = api.MemFree(db) }()
		dout, _ := api.MemAlloc(4)
		defer func() { _ = api.MemFree(dout) }()

		_ = api.MemcpyHtoDAsync(da, unsafe.Pointer(unsafe.SliceData(lhs)), 4, dc.ComputeStream())
		_ = api.MemcpyHtoDAsync(db, unsafe.Pointer(unsafe.SliceData(rhs)), 2, dc.ComputeStream())

		ka := arena.GetKernelArgs()
		defer arena.PutKernelArgs(ka)
		ka.PushUint64(uint64(da))
		ka.PushUint64(uint64(db))
		ka.PushUint64(uint64(dout))
		ka.PushUint64(2)
		arena.PushValue(ka, spec)

		if err := api.LaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, dc.ComputeStream(), ka.ParamsPtr()); err != nil {
			return err
		}
		runtime.KeepAlive(ka)

		_ = api.MemcpyDtoHAsync(unsafe.Pointer(unsafe.SliceData(got)), dout, 4, dc.ComputeStream())
		return api.StreamSynchronize(dc.ComputeStream())
	})
	runtime.KeepAlive(lhs)
	runtime.KeepAlive(rhs)
	runtime.KeepAlive(got)
	if err != nil {
		t.Fatalf("add_bcast_bf16 failed: %+v", err)
	}
	want := []bfloat16.BFloat16{bfloat16.FromFloat32(18), bfloat16.FromFloat32(8.5)}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("bf16[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestElemVMSpecSizes(t *testing.T) {
	if sz := unsafe.Sizeof(ptx.ElemVMProgram{}); sz != 416 {
		t.Fatalf("sizeof(ElemVMProgram) = %d, want 416", sz)
	}
	if sz := unsafe.Sizeof(ptx.ElemVMPtrs{}); sz != 144 {
		t.Fatalf("sizeof(ElemVMPtrs) = %d, want 144", sz)
	}
	if sz := unsafe.Sizeof(ptx.ElemVMMultiItem{}); sz != 88 {
		t.Fatalf("sizeof(ElemVMMultiItem) = %d, want 88", sz)
	}
	if sz := unsafe.Sizeof(ptx.ElemVMMultiBatch{}); sz != 2224 {
		t.Fatalf("sizeof(ElemVMMultiBatch) = %d, want 2224", sz)
	}
}
