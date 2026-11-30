// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend_test

import (
	"math"
	"runtime"
	"slices"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

func TestBufferRoundTripAllDTypes(t *testing.T) {
	b := newBackendOrSkip(t, "")
	defer b.Finalize()

	cases := []struct {
		name  string
		shape shapes.Shape
		data  any
	}{
		{"Bool", shapes.Make(dtypes.Bool, 4), []bool{true, false, true, false}},
		{"Int8", shapes.Make(dtypes.Int8, 4), []int8{-128, -1, 0, 127}},
		{"Int16", shapes.Make(dtypes.Int16, 4), []int16{-32768, -1, 0, 32767}},
		{"Int32", shapes.Make(dtypes.Int32, 4), []int32{-100000, -1, 0, 100000}},
		{"Int64", shapes.Make(dtypes.Int64, 4), []int64{-1 << 50, -1, 0, 1 << 50}},
		{"Uint8", shapes.Make(dtypes.Uint8, 4), []uint8{0, 1, 128, 255}},
		{"Uint16", shapes.Make(dtypes.Uint16, 4), []uint16{0, 1, 1000, 65535}},
		{"Uint32", shapes.Make(dtypes.Uint32, 4), []uint32{0, 1, 1 << 20, math.MaxUint32}},
		{"Uint64", shapes.Make(dtypes.Uint64, 4), []uint64{0, 1, 1 << 50, math.MaxUint64}},
		{"Float16", shapes.Make(dtypes.Float16, 4), []float16.Float16{
			float16.FromFloat32(-1.5), float16.FromFloat32(0), float16.FromFloat32(0.25), float16.FromFloat32(42.5),
		}},
		{"BFloat16", shapes.Make(dtypes.BFloat16, 4), []bfloat16.BFloat16{
			bfloat16.FromFloat32(-3.5), bfloat16.FromFloat32(0), bfloat16.FromFloat32(1.25), bfloat16.FromFloat32(1024),
		}},
		{"Float32_2D", shapes.Make(dtypes.Float32, 2, 3), []float32{1.5, -2.25, 0, 3.14159, -1e-6, 1e10}},
		{"Float64_3D", shapes.Make(dtypes.Float64, 2, 1, 2), []float64{-1.234567890123, 0, math.Pi, math.E}},
		{"Complex64", shapes.Make(dtypes.Complex64, 2), []complex64{complex(1.5, -2.5), complex(3.0, 4.0)}},
		{"Complex128", shapes.Make(dtypes.Complex128, 2), []complex128{complex(1.25, -2.75), complex(math.Pi, -math.E)}},
		{"Scalar_Float32", shapes.Make(dtypes.Float32), []float32{42.5}},
		{"ZeroSize_1D", shapes.Make(dtypes.Float32, 0), []float32{}},
		{"ZeroSize_3D", shapes.Make(dtypes.Int32, 2, 0, 3), []int32{}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			buf, err := b.BufferFromFlatData(0, tc.data, tc.shape)
			if err != nil {
				t.Fatalf("BufferFromFlatData(%s) failed: %+v", tc.shape, err)
			}
			defer func() {
				if err := buf.Finalize(); err != nil {
					t.Errorf("buf.Finalize() failed: %+v", err)
				}
			}()

			if buf.Backend() != b {
				t.Errorf("buf.Backend() mismatch")
			}
			gotShape, err := buf.Shape()
			if err != nil {
				t.Fatalf("buf.Shape() failed: %+v", err)
			}
			if !gotShape.Equal(tc.shape) {
				t.Errorf("buf.Shape() = %s, want %s", gotShape, tc.shape)
			}
			dev, err := buf.DeviceNum()
			if err != nil {
				t.Fatalf("buf.DeviceNum() failed: %+v", err)
			}
			if dev != 0 {
				t.Errorf("buf.DeviceNum() = %d, want 0", dev)
			}

			got := dtypes.MakeAnySlice(tc.shape.DType, tc.shape.Size())
			if err := buf.ToFlatData(got); err != nil {
				t.Fatalf("buf.ToFlatData(%s) failed: %+v", tc.shape, err)
			}
			if ok, diff := testutil.IsEqual(tc.data, got); !ok {
				t.Errorf("round-trip mismatch for %s:\n%s", tc.name, diff)
			}
		})
	}
}

func TestBufferLargeAndCopyToDevice(t *testing.T) {
	b := newBackendOrSkip(t, "")
	defer b.Finalize()

	const n = 1 << 20 // 4 MiB of float32
	src := make([]float32, n)
	for i := range src {
		src[i] = float32(i%997) * 0.125
	}
	shape := shapes.Make(dtypes.Float32, n)

	buf, err := b.BufferFromFlatData(0, src, shape)
	if err != nil {
		t.Fatalf("BufferFromFlatData(4MiB) failed: %+v", err)
	}

	copied, err := buf.CopyToDevice(0)
	if err != nil {
		_ = buf.Finalize()
		t.Fatalf("CopyToDevice(0) failed: %+v", err)
	}
	defer func() { _ = copied.Finalize() }()

	// Free original immediately to verify CopyToDevice is a true deep copy.
	if err := buf.Finalize(); err != nil {
		t.Fatalf("original buf.Finalize() failed: %+v", err)
	}
	// Second Finalize must be idempotent.
	if err := buf.Finalize(); err != nil {
		t.Fatalf("second buf.Finalize() failed: %+v", err)
	}

	dst := make([]float32, n)
	if err := copied.ToFlatData(dst); err != nil {
		t.Fatalf("copied.ToFlatData failed: %+v", err)
	}
	if !slices.Equal(src, dst) {
		t.Fatalf("large CopyToDevice round-trip mismatch")
	}
}

func TestBufferValidationAndFinalization(t *testing.T) {
	b := newBackendOrSkip(t, "")

	shape := shapes.Make(dtypes.Float32, 4)

	// Mismatched length.
	if _, err := b.BufferFromFlatData(0, []float32{1, 2, 3}, shape); err == nil {
		t.Errorf("expected error for mismatched slice length")
	}
	// Mismatched dtype.
	if _, err := b.BufferFromFlatData(0, []int32{1, 2, 3, 4}, shape); err == nil {
		t.Errorf("expected error for mismatched slice dtype")
	}
	// Out-of-range device.
	if _, err := b.BufferFromFlatData(99, []float32{1, 2, 3, 4}, shape); err == nil {
		t.Errorf("expected error for invalid device ordinal")
	}

	buf, err := b.BufferFromFlatData(0, []float32{1, 2, 3, 4}, shape)
	if err != nil {
		t.Fatalf("BufferFromFlatData failed: %+v", err)
	}

	// Mismatched ToFlatData destination.
	if err := buf.ToFlatData(make([]float32, 3)); err == nil {
		t.Errorf("expected error for mismatched ToFlatData length")
	}
	if err := buf.ToFlatData(make([]int32, 4)); err == nil {
		t.Errorf("expected error for mismatched ToFlatData dtype")
	}
	if _, err := buf.Data(); !compute.IsNotImplemented(err) {
		t.Errorf("expected ErrNotImplemented from Data(), got %v", err)
	}

	// Leave buf live when finalizing backend; Backend.Finalize() must drain & free it cleanly.
	b.Finalize()

	if err := buf.ToFlatData(make([]float32, 4)); !compute.IsBackendFinalized(err) {
		t.Errorf("ToFlatData after Backend.Finalize(): expected ErrBackendFinalized, got %v", err)
	}
	if _, err := buf.CopyToDevice(0); !compute.IsBackendFinalized(err) {
		t.Errorf("CopyToDevice after Backend.Finalize(): expected ErrBackendFinalized, got %v", err)
	}
	if err := buf.Finalize(); err != nil {
		t.Errorf("Buffer.Finalize() after Backend.Finalize() must be a safe no-op, got: %+v", err)
	}
}

func TestBufferNoVRAMLeakAndGCCleanup(t *testing.T) {
	b := newBackendOrSkip(t, "")
	defer b.Finalize()

	api, err := driver.Load()
	if err != nil {
		t.Skipf("driver unavailable: %v", err)
	}
	dc, err := driver.RetainDeviceContext(api, 0)
	if err != nil {
		t.Fatalf("RetainDeviceContext failed: %+v", err)
	}
	defer func() { _ = dc.Release() }()

	const elems = 1 << 16 // 256 KiB per buffer
	data := make([]float32, elems)
	shape := shapes.Make(dtypes.Float32, elems)

	// Warm up CUDA allocator pools first.
	warm, err := b.BufferFromFlatData(0, data, shape)
	if err != nil {
		t.Fatalf("warmup BufferFromFlatData failed: %+v", err)
	}
	_ = warm.Finalize()

	var freeBefore uint64
	if err := dc.WithContext(func() error {
		var err error
		freeBefore, _, err = api.MemGetInfo()
		return err
	}); err != nil {
		t.Fatalf("MemGetInfo failed: %+v", err)
	}

	// 1,000 explicit alloc/finalize cycles (256 MiB total churn).
	for range 1000 {
		buf, err := b.BufferFromFlatData(0, data, shape)
		if err != nil {
			t.Fatalf("BufferFromFlatData failed: %+v", err)
		}
		if err := buf.Finalize(); err != nil {
			t.Fatalf("Finalize failed: %+v", err)
		}
	}

	// Also verify GC cleanup releases unfinalized buffers.
	for range 64 {
		if _, err := b.BufferFromFlatData(0, data, shape); err != nil {
			t.Fatalf("unfinalized BufferFromFlatData failed: %+v", err)
		}
	}
	for range 3 {
		runtime.GC()
	}

	var freeAfter uint64
	if err := dc.WithContext(func() error {
		var err error
		freeAfter, _, err = api.MemGetInfo()
		return err
	}); err != nil {
		t.Fatalf("MemGetInfo failed: %+v", err)
	}

	// Allow small driver caching variance (up to 16 MiB), well below the 272 MiB total churn.
	const maxAllowedDrop = 16 << 20
	if freeBefore > freeAfter && (freeBefore-freeAfter) > maxAllowedDrop {
		t.Errorf("possible VRAM leak: freeBefore=%d, freeAfter=%d (dropped %d bytes)",
			freeBefore, freeAfter, freeBefore-freeAfter)
	}
}
