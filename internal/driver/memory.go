// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package driver

import "unsafe"

// MemHostAllocFlags corresponds to CU_MEMHOSTALLOC_* flags.
const (
	MemHostAllocPortable      uint32 = 0x01
	MemHostAllocDeviceMap     uint32 = 0x02
	MemHostAllocWriteCombined uint32 = 0x04
)

func (a *API) bindMemorySymbols() error {
	required := []struct {
		fnPtr any
		names []string
	}{
		{&a.cuMemAlloc, []string{"cuMemAlloc_v2"}},
		{&a.cuMemFree, []string{"cuMemFree_v2"}},
		{&a.cuMemGetInfo, []string{"cuMemGetInfo_v2"}},
		{&a.cuMemcpyHtoD, []string{"cuMemcpyHtoD_v2"}},
		{&a.cuMemcpyDtoH, []string{"cuMemcpyDtoH_v2"}},
		{&a.cuMemcpyDtoD, []string{"cuMemcpyDtoD_v2"}},
		{&a.cuMemcpyHtoDAsync, []string{"cuMemcpyHtoDAsync_v2"}},
		{&a.cuMemcpyDtoHAsync, []string{"cuMemcpyDtoHAsync_v2"}},
		{&a.cuMemcpyDtoDAsync, []string{"cuMemcpyDtoDAsync_v2"}},
		{&a.cuMemsetD8, []string{"cuMemsetD8_v2"}},
		{&a.cuMemsetD8Async, []string{"cuMemsetD8Async"}},
		{&a.cuMemHostAlloc, []string{"cuMemHostAlloc"}},
		{&a.cuMemFreeHost, []string{"cuMemFreeHost"}},
	}

	for _, sym := range required {
		if _, err := a.lib.RegisterFuncFallback(sym.fnPtr, sym.names...); err != nil {
			return err
		}
	}

	// Optional CUDA 11.2+ stream-ordered memory pool symbols.
	_, _ = a.lib.RegisterFuncFallback(&a.cuMemAllocAsync, "cuMemAllocAsync")
	_, _ = a.lib.RegisterFuncFallback(&a.cuMemFreeAsync, "cuMemFreeAsync")
	_, _ = a.lib.RegisterFuncFallback(&a.cuDeviceGetDefaultMemPool, "cuDeviceGetDefaultMemPool")
	_, _ = a.lib.RegisterFuncFallback(&a.cuMemPoolSetAttribute, "cuMemPoolSetAttribute")
	_, _ = a.lib.RegisterFuncFallback(&a.cuMemPoolTrimTo, "cuMemPoolTrimTo")
	return nil
}

// MemAlloc allocates byteSize bytes of linear device memory in the current context.
func (a *API) MemAlloc(byteSize uintptr) (DevicePtr, error) {
	if byteSize == 0 {
		return 0, nil
	}
	var ptr DevicePtr
	if res := a.cuMemAlloc(&ptr, byteSize); res != Success {
		return 0, a.resultErr("cuMemAlloc_v2", res)
	}
	return ptr, nil
}

// MemFree frees device memory previously allocated by MemAlloc.
func (a *API) MemFree(ptr DevicePtr) error {
	if ptr == 0 {
		return nil
	}
	return a.resultErr("cuMemFree_v2", a.cuMemFree(ptr))
}

// MemGetInfo returns free and total VRAM in bytes for the current context.
func (a *API) MemGetInfo() (freeBytes, totalBytes uint64, err error) {
	var free, total uintptr
	if res := a.cuMemGetInfo(&free, &total); res != Success {
		return 0, 0, a.resultErr("cuMemGetInfo_v2", res)
	}
	return uint64(free), uint64(total), nil
}

// MemcpyHtoD synchronously copies byteSize bytes from host src to device dst.
func (a *API) MemcpyHtoD(dst DevicePtr, src unsafe.Pointer, byteSize uintptr) error {
	if byteSize == 0 {
		return nil
	}
	return a.resultErr("cuMemcpyHtoD_v2", a.cuMemcpyHtoD(dst, src, byteSize))
}

// MemcpyDtoH synchronously copies byteSize bytes from device src to host dst.
func (a *API) MemcpyDtoH(dst unsafe.Pointer, src DevicePtr, byteSize uintptr) error {
	if byteSize == 0 {
		return nil
	}
	return a.resultErr("cuMemcpyDtoH_v2", a.cuMemcpyDtoH(dst, src, byteSize))
}

// MemcpyDtoD synchronously copies byteSize bytes between device allocations.
func (a *API) MemcpyDtoD(dst, src DevicePtr, byteSize uintptr) error {
	if byteSize == 0 {
		return nil
	}
	return a.resultErr("cuMemcpyDtoD_v2", a.cuMemcpyDtoD(dst, src, byteSize))
}

// MemcpyHtoDAsync asynchronously copies byteSize bytes from host src to device dst on stream s.
func (a *API) MemcpyHtoDAsync(dst DevicePtr, src unsafe.Pointer, byteSize uintptr, s Stream) error {
	if byteSize == 0 {
		return nil
	}
	return a.resultErr("cuMemcpyHtoDAsync_v2", a.cuMemcpyHtoDAsync(dst, src, byteSize, s))
}

// MemcpyDtoHAsync asynchronously copies byteSize bytes from device src to host dst on stream s.
func (a *API) MemcpyDtoHAsync(dst unsafe.Pointer, src DevicePtr, byteSize uintptr, s Stream) error {
	if byteSize == 0 {
		return nil
	}
	return a.resultErr("cuMemcpyDtoHAsync_v2", a.cuMemcpyDtoHAsync(dst, src, byteSize, s))
}

// MemcpyDtoDAsync asynchronously copies byteSize bytes from device src to device dst on stream s.
func (a *API) MemcpyDtoDAsync(dst, src DevicePtr, byteSize uintptr, s Stream) error {
	if byteSize == 0 {
		return nil
	}
	return a.resultErr("cuMemcpyDtoDAsync_v2", a.cuMemcpyDtoDAsync(dst, src, byteSize, s))
}

// MemsetD8Async asynchronously fills count bytes at device dst with value on stream s.
func (a *API) MemsetD8Async(dst DevicePtr, value byte, count uintptr, s Stream) error {
	if count == 0 {
		return nil
	}
	return a.resultErr("cuMemsetD8Async", a.cuMemsetD8Async(dst, value, count, s))
}

// MemHostAlloc allocates page-locked (pinned) host memory.
func (a *API) MemHostAlloc(byteSize uintptr, flags uint32) (unsafe.Pointer, error) {
	if byteSize == 0 {
		return nil, nil
	}
	var ptr unsafe.Pointer
	if res := a.cuMemHostAlloc(&ptr, byteSize, flags); res != Success {
		return nil, a.resultErr("cuMemHostAlloc", res)
	}
	return ptr, nil
}

// MemFreeHost frees page-locked host memory allocated by MemHostAlloc.
func (a *API) MemFreeHost(ptr unsafe.Pointer) error {
	if ptr == nil {
		return nil
	}
	return a.resultErr("cuMemFreeHost", a.cuMemFreeHost(ptr))
}

// HasStreamOrderedAlloc reports whether cuMemAllocAsync / cuMemFreeAsync symbols were bound.
func (a *API) HasStreamOrderedAlloc() bool {
	return a.cuMemAllocAsync != nil && a.cuMemFreeAsync != nil &&
		a.cuDeviceGetDefaultMemPool != nil && a.cuMemPoolSetAttribute != nil && a.cuMemPoolTrimTo != nil
}

// DeviceGetDefaultMemPool returns the default CUDA memory pool for dev.
func (a *API) DeviceGetDefaultMemPool(dev Device) (MemPool, error) {
	var pool MemPool
	if res := a.cuDeviceGetDefaultMemPool(&pool, dev); res != Success {
		return 0, a.resultErr("cuDeviceGetDefaultMemPool", res)
	}
	return pool, nil
}

// MemPoolSetReleaseThreshold configures CU_MEMPOOL_ATTR_RELEASE_THRESHOLD on pool.
func (a *API) MemPoolSetReleaseThreshold(pool MemPool, thresholdBytes uint64) error {
	val := thresholdBytes
	return a.resultErr("cuMemPoolSetAttribute", a.cuMemPoolSetAttribute(pool, MemPoolAttrReleaseThreshold, unsafe.Pointer(&val)))
}

// MemPoolTrimTo releases unused memory from pool back to the OS down to minBytesToKeep.
func (a *API) MemPoolTrimTo(pool MemPool, minBytesToKeep uintptr) error {
	if pool == 0 || a.cuMemPoolTrimTo == nil {
		return nil
	}
	return a.resultErr("cuMemPoolTrimTo", a.cuMemPoolTrimTo(pool, minBytesToKeep))
}

// MemAllocAsync allocates byteSize bytes of stream-ordered VRAM on stream s.
func (a *API) MemAllocAsync(byteSize uintptr, s Stream) (DevicePtr, error) {
	if byteSize == 0 {
		return 0, nil
	}
	var ptr DevicePtr
	if res := a.cuMemAllocAsync(&ptr, byteSize, s); res != Success {
		return 0, a.resultErr("cuMemAllocAsync", res)
	}
	return ptr, nil
}

// MemFreeAsync asynchronously frees stream-ordered VRAM ptr on stream s.
func (a *API) MemFreeAsync(ptr DevicePtr, s Stream) error {
	if ptr == 0 {
		return nil
	}
	return a.resultErr("cuMemFreeAsync", a.cuMemFreeAsync(ptr, s))
}
