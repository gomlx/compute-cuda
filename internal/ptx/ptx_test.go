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
	if sz := unsafe.Sizeof(ptx.ElemVMProgram{}); sz != 536 {
		t.Fatalf("sizeof(ElemVMProgram) = %d, want 536", sz)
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

func TestShapeMultiSpecSizes(t *testing.T) {
	if sz := unsafe.Sizeof(ptx.ConcatMultiSpec{}); sz != 416 {
		t.Fatalf("sizeof(ConcatMultiSpec) = %d, want 416", sz)
	}
	if sz := unsafe.Sizeof(ptx.SliceMultiSpec{}); sz != 608 {
		t.Fatalf("sizeof(SliceMultiSpec) = %d, want 608", sz)
	}
	if sz := unsafe.Sizeof(ptx.Conv1DDepthwiseSpec{}); sz != 56 {
		t.Fatalf("sizeof(Conv1DDepthwiseSpec) = %d, want 56", sz)
	}
	if sz := unsafe.Sizeof(ptx.Conv2DDepthwiseSpec{}); sz != 88 {
		t.Fatalf("sizeof(Conv2DDepthwiseSpec) = %d, want 88", sz)
	}
	if sz := unsafe.Sizeof(ptx.Col2Im1DNLCSpec{}); sz != 48 {
		t.Fatalf("sizeof(Col2Im1DNLCSpec) = %d, want 48", sz)
	}
	if sz := unsafe.Sizeof(ptx.Col2Im2DNCHWSpec{}); sz != 48 {
		t.Fatalf("sizeof(Col2Im2DNCHWSpec) = %d, want 48", sz)
	}
	if sz := unsafe.Sizeof(ptx.ReduceWindow2DNCHWSpec{}); sz != 64 {
		t.Fatalf("sizeof(ReduceWindow2DNCHWSpec) = %d, want 64", sz)
	}
	if sz := unsafe.Sizeof(ptx.ReduceWindow2DNHWCSpec{}); sz != 72 {
		t.Fatalf("sizeof(ReduceWindow2DNHWCSpec) = %d, want 72", sz)
	}
	if sz := unsafe.Sizeof(ptx.Conv1DImplicitGemmSpec{}); sz != 56 {
		t.Fatalf("sizeof(Conv1DImplicitGemmSpec) = %d, want 56", sz)
	}
	if sz := unsafe.Sizeof(ptx.QuantMMQSpec{}); sz != 64 {
		t.Fatalf("sizeof(QuantMMQSpec) = %d, want 64", sz)
	}
	if sz := unsafe.Sizeof(ptx.QuantFP4TCSpec{}); sz != 80 {
		t.Fatalf("sizeof(QuantFP4TCSpec) = %d, want 80", sz)
	}
	if sz := unsafe.Sizeof(ptx.QuantMMQLinearSpec{}); sz != 120 {
		t.Fatalf("sizeof(QuantMMQLinearSpec) = %d, want 120", sz)
	}
	if sz := unsafe.Sizeof(ptx.QuantLinear4BitM1Spec{}); sz != 80 {
		t.Fatalf("sizeof(QuantLinear4BitM1Spec) = %d, want 80", sz)
	}
	if sz := unsafe.Sizeof(ptx.QuantLinear4BitM1MultiSpec{}); sz != 304 {
		t.Fatalf("sizeof(QuantLinear4BitM1MultiSpec) = %d, want 304", sz)
	}
	if sz := unsafe.Sizeof(ptx.QuantGatherSpec{}); sz != 104 {
		t.Fatalf("sizeof(QuantGatherSpec) = %d, want 104", sz)
	}
	if sz := unsafe.Sizeof(ptx.QuantDenseSpec{}); sz != 264 {
		t.Fatalf("sizeof(QuantDenseSpec) = %d, want 264", sz)
	}
	if sz := unsafe.Sizeof(ptx.LinearAttnSpec{}); sz != 104 {
		t.Fatalf("sizeof(LinearAttnSpec) = %d, want 104", sz)
	}
	if sz := unsafe.Sizeof(ptx.QKVPrepSpec{}); sz != 224 {
		t.Fatalf("sizeof(QKVPrepSpec) = %d, want 224", sz)
	}
	if sz := unsafe.Sizeof(ptx.HalfMultiDenseArgs{}); sz != 168 {
		t.Fatalf("sizeof(HalfMultiDenseArgs) = %d, want 168", sz)
	}
	if sz := unsafe.Sizeof(ptx.BroadcastSpec{}); sz != 392 {
		t.Fatalf("sizeof(BroadcastSpec) = %d, want 392", sz)
	}
	if sz := unsafe.Sizeof(ptx.TernaryBroadcastSpec{}); sz != 520 {
		t.Fatalf("sizeof(TernaryBroadcastSpec) = %d, want 520", sz)
	}
	if sz := unsafe.Sizeof(ptx.StridedCopySpec{}); sz != 272 {
		t.Fatalf("sizeof(StridedCopySpec) = %d, want 272", sz)
	}
	if sz := unsafe.Sizeof(ptx.ConvEpilogueSpec{}); sz != 16 {
		t.Fatalf("sizeof(ConvEpilogueSpec) = %d, want 16", sz)
	}
}

func TestMagicDivU32(t *testing.T) {
	fastDiv := func(n, mul uint32, shift uint8) uint32 {
		if shift == 0 {
			return n
		}
		hi := uint32((uint64(mul) * uint64(n)) >> 32)
		return (hi + ((n - hi) >> 1)) >> (shift - 1)
	}
	divisors := []uint32{
		1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 64, 69, 100, 127, 128, 255, 256,
		1000, 4096, 65535, 65536, 1<<31 - 1, 1 << 31, 1<<31 + 1, 0xFFFFFFFE, 0xFFFFFFFF,
	}
	dividends := []uint32{
		0, 1, 2, 3, 7, 22, 23, 24, 45, 46, 68, 69, 70, 255, 256, 1023, 1024, 70655, 70656,
		1<<31 - 1, 1 << 31, 1<<31 + 1, 0xFFFFFFFE, 0xFFFFFFFF,
	}
	for _, d := range divisors {
		mul, shift := ptx.MagicDivU32(d)
		for _, n := range dividends {
			gotQ := fastDiv(n, mul, shift)
			wantQ := n / d
			if gotQ != wantQ {
				t.Fatalf("MagicDivU32(%d): n=%d got q=%d, want %d (mul=%d shift=%d)", d, n, gotQ, wantQ, mul, shift)
			}
			gotR := n - gotQ*d
			wantR := n % d
			if gotR != wantR {
				t.Fatalf("MagicDivU32(%d): n=%d got r=%d, want %d", d, n, gotR, wantR)
			}
		}
	}
}
