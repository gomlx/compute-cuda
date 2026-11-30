// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package driver_test

import (
	"errors"
	"sync"
	"testing"

	"github.com/gomlx/compute-cuda/internal/driver"
)

func loadOrSkip(t *testing.T) *driver.API {
	t.Helper()
	api, err := driver.Load()
	if err != nil {
		if errors.Is(err, driver.ErrDriverUnavailable) {
			t.Skipf("skipping CUDA driver test: %v", err)
		}
		t.Fatalf("driver.Load() failed: %+v", err)
	}
	return api
}

func TestDriverLoadAndDeviceQuery(t *testing.T) {
	api := loadOrSkip(t)

	t.Logf("Loaded CUDA library %q, driver version %s (%d)",
		api.LibraryPath(), api.DriverVersionString(), api.DriverVersion())

	count, err := api.DeviceCount()
	if err != nil {
		t.Fatalf("DeviceCount failed: %+v", err)
	}
	if count < 1 {
		t.Skip("no CUDA devices present")
	}

	for i := range count {
		info, err := api.QueryDeviceInfo(i)
		if err != nil {
			t.Fatalf("QueryDeviceInfo(%d) failed: %+v", i, err)
		}
		if info.Name == "" {
			t.Errorf("device %d reported empty name", i)
		}
		if info.TotalMemBytes == 0 {
			t.Errorf("device %d reported 0 total memory", i)
		}
		if info.ComputeMajor <= 0 {
			t.Errorf("device %d reported invalid compute capability %d.%d", i, info.ComputeMajor, info.ComputeMinor)
		}
		t.Logf("Device %d: %s | maxThreads/block=%d, sharedMem=%dB, warp=%d, memPools=%v, nativeBF16=%v, nativeFP16=%v, dp4a=%v",
			i, info.String(), info.MaxThreadsPerBlock, info.MaxSharedMemPerBlock, info.WarpSize,
			info.MemoryPoolsSupported, info.SupportsNativeBF16(), info.SupportsNativeFP16(), info.SupportsDP4A())
	}

	if _, err := driver.RetainDeviceContext(api, count+10); err == nil {
		t.Errorf("expected out-of-range error for invalid device ordinal %d", count+10)
	}
}

func TestDeviceContextStreamsAndEvents(t *testing.T) {
	api := loadOrSkip(t)
	dc, err := driver.RetainDeviceContext(api, 0)
	if err != nil {
		t.Fatalf("RetainDeviceContext(0) failed: %+v", err)
	}
	defer func() {
		if err := dc.Release(); err != nil {
			t.Errorf("dc.Release() failed: %+v", err)
		}
		// Release must be idempotent.
		if err := dc.Release(); err != nil {
			t.Errorf("second dc.Release() failed: %+v", err)
		}
	}()

	err = dc.WithContext(func() error {
		cur, err := api.CtxGetCurrent()
		if err != nil {
			return err
		}
		if cur != dc.Context() {
			t.Errorf("CtxGetCurrent() = 0x%x, want 0x%x", cur, dc.Context())
		}

		startEv, err := api.EventCreate(driver.EventDefault)
		if err != nil {
			return err
		}
		defer func() { _ = api.EventDestroy(startEv) }()

		endEv, err := api.EventCreate(driver.EventDefault)
		if err != nil {
			return err
		}
		defer func() { _ = api.EventDestroy(endEv) }()

		// Record event on copyStream, have computeStream wait on it, then synchronize.
		if err := api.EventRecord(startEv, dc.CopyStream()); err != nil {
			return err
		}
		if err := api.StreamWaitEvent(dc.ComputeStream(), startEv); err != nil {
			return err
		}
		if err := api.EventRecord(endEv, dc.ComputeStream()); err != nil {
			return err
		}
		if err := api.EventSynchronize(endEv); err != nil {
			return err
		}
		ms, err := api.EventElapsedTime(startEv, endEv)
		if err != nil {
			return err
		}
		if ms < 0 {
			t.Errorf("EventElapsedTime returned negative duration: %v ms", ms)
		}
		t.Logf("Cross-stream event roundtrip elapsed: %.4f ms", ms)
		return nil
	})
	if err != nil {
		t.Fatalf("WithContext stream/event test failed: %+v", err)
	}
}

func TestConcurrentWithContext(t *testing.T) {
	api := loadOrSkip(t)
	dc, err := driver.RetainDeviceContext(api, 0)
	if err != nil {
		t.Fatalf("RetainDeviceContext(0) failed: %+v", err)
	}
	defer func() {
		if err := dc.Release(); err != nil {
			t.Errorf("dc.Release() failed: %+v", err)
		}
	}()

	const numGoroutines = 8
	const iters = 25
	var wg sync.WaitGroup
	wg.Add(numGoroutines)

	for g := range numGoroutines {
		go func(id int) {
			defer wg.Done()
			for range iters {
				err := dc.WithContext(func() error {
					s, err := api.StreamCreate(driver.StreamNonBlocking)
					if err != nil {
						return err
					}
					defer func() { _ = api.StreamDestroy(s) }()

					ev, err := api.EventCreate(driver.EventDisableTiming)
					if err != nil {
						return err
					}
					defer func() { _ = api.EventDestroy(ev) }()

					if err := api.EventRecord(ev, s); err != nil {
						return err
					}
					return api.StreamSynchronize(s)
				})
				if err != nil {
					t.Errorf("goroutine %d failed: %+v", id, err)
					return
				}
			}
		}(g)
	}
	wg.Wait()
}
