// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package driver

import (
	"runtime"
	"sync"

	"github.com/pkg/errors"
)

// DeviceContext owns a retained CUDA primary context and its default compute/copy streams
// for a single GPU ordinal.
//
// Because CUDA Driver API contexts are OS-thread-local while Go goroutines migrate freely
// across OS threads, all context-bound driver operations must execute inside WithContext.
type DeviceContext struct {
	api           *API
	info          DeviceInfo
	ctx           Context
	computeStream Stream
	copyStream    Stream

	releaseMu sync.Mutex
	released  bool
}

// RetainDeviceContext retains the primary CUDA context for ordinal and creates non-blocking
// compute and copy streams on it.
func RetainDeviceContext(api *API, ordinal int) (*DeviceContext, error) {
	if api == nil {
		return nil, errors.New("driver.RetainDeviceContext: nil API")
	}
	count, err := api.DeviceCount()
	if err != nil {
		return nil, err
	}
	if ordinal < 0 || ordinal >= count {
		return nil, errors.Errorf("CUDA device ordinal %d out of range [0, %d)", ordinal, count)
	}

	info, err := api.QueryDeviceInfo(ordinal)
	if err != nil {
		return nil, err
	}

	ctx, err := api.PrimaryCtxRetain(info.Handle)
	if err != nil {
		return nil, err
	}

	dc := &DeviceContext{
		api:  api,
		info: info,
		ctx:  ctx,
	}

	err = dc.WithContext(func() error {
		var sErr error
		dc.computeStream, sErr = api.StreamCreate(StreamNonBlocking)
		if sErr != nil {
			return sErr
		}
		dc.copyStream, sErr = api.StreamCreate(StreamNonBlocking)
		if sErr != nil {
			_ = api.StreamDestroy(dc.computeStream)
			dc.computeStream = 0
			return sErr
		}
		return nil
	})
	if err != nil {
		_ = api.PrimaryCtxRelease(info.Handle)
		return nil, err
	}

	return dc, nil
}

// API returns the underlying CUDA Driver API bindings.
func (dc *DeviceContext) API() *API {
	return dc.api
}

// Info returns the queried hardware properties of this device.
func (dc *DeviceContext) Info() DeviceInfo {
	return dc.info
}

// Context returns the retained primary CUcontext handle.
func (dc *DeviceContext) Context() Context {
	return dc.ctx
}

// ComputeStream returns the default non-blocking compute stream for this device.
func (dc *DeviceContext) ComputeStream() Stream {
	return dc.computeStream
}

// CopyStream returns the default non-blocking async copy stream for this device.
func (dc *DeviceContext) CopyStream() Stream {
	return dc.copyStream
}

// WithContext locks the calling goroutine to its OS thread, binds the primary CUDA context
// as current on that thread, invokes fn, and unlocks the OS thread on return.
//
// Callers should group a sequence of driver calls (such as a full graph execution) inside a
// single WithContext call to amortize the OS-thread lock and cuCtxSetCurrent cost.
func (dc *DeviceContext) WithContext(fn func() error) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	if err := dc.api.CtxSetCurrent(dc.ctx); err != nil {
		return err
	}
	return fn()
}

// Release destroys the device's streams and releases its retained primary context.
// Release is goroutine-safe and idempotent. Callers must ensure all in-flight work
// using this DeviceContext has finished before calling Release.
func (dc *DeviceContext) Release() error {
	if dc == nil {
		return nil
	}
	dc.releaseMu.Lock()
	if dc.released {
		dc.releaseMu.Unlock()
		return nil
	}
	dc.released = true
	dc.releaseMu.Unlock()

	var firstErr error
	_ = dc.WithContext(func() error {
		if dc.computeStream != 0 {
			if err := dc.api.StreamSynchronize(dc.computeStream); err != nil && firstErr == nil {
				firstErr = err
			}
			if err := dc.api.StreamDestroy(dc.computeStream); err != nil && firstErr == nil {
				firstErr = err
			}
			dc.computeStream = 0
		}
		if dc.copyStream != 0 {
			if err := dc.api.StreamSynchronize(dc.copyStream); err != nil && firstErr == nil {
				firstErr = err
			}
			if err := dc.api.StreamDestroy(dc.copyStream); err != nil && firstErr == nil {
				firstErr = err
			}
			dc.copyStream = 0
		}
		return nil
	})

	if err := dc.api.PrimaryCtxRelease(dc.info.Handle); err != nil && firstErr == nil {
		firstErr = err
	}
	dc.ctx = 0
	return firstErr
}
