// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package driver

import (
	"errors"
	"testing"
	"unsafe"
)

func TestGraphCaptureReplayAndUpdate(t *testing.T) {
	api, err := Load()
	if err != nil {
		if errors.Is(err, ErrDriverUnavailable) {
			t.Skipf("CUDA unavailable: %v", err)
		}
		t.Fatalf("Load: %+v", err)
	}
	if !api.HasGraphAPI() {
		t.Skip("CUDA Graph API unavailable on this driver")
	}

	devCtx, err := RetainDeviceContext(api, 0)
	if err != nil {
		t.Fatalf("RetainDeviceContext: %+v", err)
	}
	defer func() { _ = devCtx.Release() }()

	err = devCtx.WithContext(func() error {
		stream := devCtx.ComputeStream()
		const nBytes = 16 * 4

		srcA, err := api.MemAlloc(nBytes)
		if err != nil {
			return err
		}
		defer func() { _ = api.MemFree(srcA) }()
		srcB, err := api.MemAlloc(nBytes)
		if err != nil {
			return err
		}
		defer func() { _ = api.MemFree(srcB) }()
		dst, err := api.MemAlloc(nBytes)
		if err != nil {
			return err
		}
		defer func() { _ = api.MemFree(dst) }()

		hostA := make([]uint32, 16)
		hostB := make([]uint32, 16)
		for i := range 16 {
			hostA[i] = uint32(100 + i)
			hostB[i] = uint32(500 + i)
		}
		if err := api.MemcpyHtoDAsync(srcA, unsafe.Pointer(&hostA[0]), nBytes, stream); err != nil {
			return err
		}
		if err := api.MemcpyHtoDAsync(srcB, unsafe.Pointer(&hostB[0]), nBytes, stream); err != nil {
			return err
		}
		if err := api.StreamSynchronize(stream); err != nil {
			return err
		}

		// Capture a graph copying srcA -> tmp (async pool alloc) -> dst -> free tmp.
		captureCopy := func(src DevicePtr) (Graph, error) {
			if err := api.StreamBeginCapture(stream, StreamCaptureModeThreadLocal); err != nil {
				return 0, err
			}
			tmp, allocErr := api.MemAllocAsync(nBytes, stream)
			if allocErr != nil {
				_, _ = api.StreamEndCapture(stream)
				return 0, allocErr
			}
			if err := api.MemcpyDtoDAsync(tmp, src, nBytes, stream); err != nil {
				_, _ = api.StreamEndCapture(stream)
				return 0, err
			}
			if err := api.MemcpyDtoDAsync(dst, tmp, nBytes, stream); err != nil {
				_, _ = api.StreamEndCapture(stream)
				return 0, err
			}
			if err := api.MemFreeAsync(tmp, stream); err != nil {
				_, _ = api.StreamEndCapture(stream)
				return 0, err
			}
			return api.StreamEndCapture(stream)
		}

		gA, err := captureCopy(srcA)
		if err != nil {
			return err
		}
		exec, err := api.GraphInstantiate(gA, 0)
		_ = api.GraphDestroy(gA)
		if err != nil {
			return err
		}
		defer func() { _ = api.GraphExecDestroy(exec) }()

		// Replay twice and check dst == hostA.
		got := make([]uint32, 16)
		for range 2 {
			if err := api.GraphLaunch(exec, stream); err != nil {
				return err
			}
			if err := api.MemcpyDtoHAsync(unsafe.Pointer(&got[0]), dst, nBytes, stream); err != nil {
				return err
			}
			if err := api.StreamSynchronize(stream); err != nil {
				return err
			}
			for i := range 16 {
				if got[i] != hostA[i] {
					t.Errorf("replay mismatch at %d: got %d, want %d", i, got[i], hostA[i])
				}
			}
		}

		// Update the captured graph to read from srcB instead of srcA via GraphExecUpdate.
		gB, err := captureCopy(srcB)
		if err != nil {
			return err
		}
		updated, err := api.GraphExecUpdate(exec, gB)
		if err != nil {
			_ = api.GraphDestroy(gB)
			return err
		}
		if !updated {
			// Fallback to re-instantiate if driver doesn't support updating memory-alloc graph.
			_ = api.GraphExecDestroy(exec)
			exec, err = api.GraphInstantiate(gB, 0)
			if err != nil {
				_ = api.GraphDestroy(gB)
				return err
			}
		}
		_ = api.GraphDestroy(gB)
		t.Logf("GraphExecUpdate(with async mem alloc nodes) updated=%v", updated)

		if err := api.GraphLaunch(exec, stream); err != nil {
			return err
		}
		if err := api.MemcpyDtoHAsync(unsafe.Pointer(&got[0]), dst, nBytes, stream); err != nil {
			return err
		}
		if err := api.StreamSynchronize(stream); err != nil {
			return err
		}
		for i := range 16 {
			if got[i] != hostB[i] {
				t.Errorf("after update mismatch at %d: got %d, want %d", i, got[i], hostB[i])
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("TestGraphCaptureReplayAndUpdate: %+v", err)
	}
}
