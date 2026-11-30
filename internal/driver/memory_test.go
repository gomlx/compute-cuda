// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package driver_test

import (
	"bytes"
	"runtime"
	"testing"
	"unsafe"

	"github.com/gomlx/compute-cuda/internal/driver"
)

func TestDriverMemoryTransfersAndPinnedHost(t *testing.T) {
	api := loadOrSkip(t)
	dc, err := driver.RetainDeviceContext(api, 0)
	if err != nil {
		t.Fatalf("RetainDeviceContext(0) failed: %+v", err)
	}
	defer func() { _ = dc.Release() }()

	err = dc.WithContext(func() error {
		freeBefore, total, err := api.MemGetInfo()
		if err != nil {
			return err
		}
		if total == 0 || freeBefore == 0 {
			t.Fatalf("unexpected MemGetInfo: free=%d, total=%d", freeBefore, total)
		}

		// Sync H2D -> D2D -> D2H round-trip.
		const n = 4096
		src := make([]byte, n)
		for i := range src {
			src[i] = byte((i*31 + 7) & 0xff)
		}

		d1, err := api.MemAlloc(uintptr(n))
		if err != nil {
			return err
		}
		defer func() { _ = api.MemFree(d1) }()

		d2, err := api.MemAlloc(uintptr(n))
		if err != nil {
			return err
		}
		defer func() { _ = api.MemFree(d2) }()

		if err := api.MemcpyHtoDAsync(d1, unsafe.Pointer(unsafe.SliceData(src)), uintptr(n), dc.CopyStream()); err != nil {
			return err
		}
		if err := api.MemcpyDtoDAsync(d2, d1, uintptr(n), dc.CopyStream()); err != nil {
			return err
		}
		dst := make([]byte, n)
		if err := api.MemcpyDtoHAsync(unsafe.Pointer(unsafe.SliceData(dst)), d2, uintptr(n), dc.CopyStream()); err != nil {
			return err
		}
		if err := api.StreamSynchronize(dc.CopyStream()); err != nil {
			return err
		}
		runtime.KeepAlive(src)
		runtime.KeepAlive(dst)

		if !bytes.Equal(src, dst) {
			t.Fatalf("async H2D->D2D->D2H round-trip mismatch")
		}

		// MemsetD8Async test.
		if err := api.MemsetD8Async(d2, 0xA5, uintptr(n), dc.CopyStream()); err != nil {
			return err
		}
		if err := api.MemcpyDtoHAsync(unsafe.Pointer(unsafe.SliceData(dst)), d2, uintptr(n), dc.CopyStream()); err != nil {
			return err
		}
		if err := api.StreamSynchronize(dc.CopyStream()); err != nil {
			return err
		}
		runtime.KeepAlive(dst)
		for i, b := range dst {
			if b != 0xA5 {
				t.Fatalf("MemsetD8Async mismatch at %d: got 0x%02x, want 0xA5", i, b)
			}
		}

		// Pinned host memory round-trip.
		hostPtr, err := api.MemHostAlloc(uintptr(n), driver.MemHostAllocPortable)
		if err != nil {
			return err
		}
		defer func() { _ = api.MemFreeHost(hostPtr) }()

		pinned := unsafe.Slice((*byte)(hostPtr), n)
		copy(pinned, src)
		if err := api.MemcpyHtoDAsync(d1, hostPtr, uintptr(n), dc.CopyStream()); err != nil {
			return err
		}
		clear(pinned)
		if err := api.MemcpyDtoHAsync(hostPtr, d1, uintptr(n), dc.CopyStream()); err != nil {
			return err
		}
		if err := api.StreamSynchronize(dc.CopyStream()); err != nil {
			return err
		}
		if !bytes.Equal(src, pinned) {
			t.Fatalf("pinned host H2D->D2H round-trip mismatch")
		}
		return nil
	})
	if err != nil {
		t.Fatalf("driver memory test failed: %+v", err)
	}
}
