// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

const numBufferShards = 32

type bufferShard struct {
	mu   sync.Mutex
	head *bufferStorage
}

// bufferTracker maintains a sharded intrusive doubly-linked list of live GPU allocations
// without holding any pointer back to the user-facing *Buffer, so Go GC can still collect
// unfinalized buffers while Backend.Finalize() can deterministically free all VRAM before
// releasing the CUDA primary context.
type bufferTracker struct {
	shards [numBufferShards]bufferShard
	nextID atomic.Uint32
}

func (t *bufferTracker) add(s *bufferStorage) {
	idx := t.nextID.Add(1) % numBufferShards
	s.shardIdx = idx
	sh := &t.shards[idx]
	sh.mu.Lock()
	s.prev = nil
	s.next = sh.head
	if sh.head != nil {
		sh.head.prev = s
	}
	sh.head = s
	s.tracked = true
	sh.mu.Unlock()
}

func (t *bufferTracker) remove(s *bufferStorage) {
	sh := &t.shards[s.shardIdx]
	sh.mu.Lock()
	if !s.tracked {
		sh.mu.Unlock()
		return
	}
	if s.prev != nil {
		s.prev.next = s.next
	} else {
		sh.head = s.next
	}
	if s.next != nil {
		s.next.prev = s.prev
	}
	s.prev = nil
	s.next = nil
	s.tracked = false
	sh.mu.Unlock()
}

// drainAll detaches and returns all currently tracked bufferStorage nodes.
// Called exclusively during Backend.Finalize().
func (t *bufferTracker) drainAll() []*bufferStorage {
	var all []*bufferStorage
	for i := range t.shards {
		sh := &t.shards[i]
		sh.mu.Lock()
		for cur := sh.head; cur != nil; {
			next := cur.next
			cur.prev = nil
			cur.next = nil
			cur.tracked = false
			all = append(all, cur)
			cur = next
		}
		sh.head = nil
		sh.mu.Unlock()
	}
	return all
}

// bufferStorage owns the underlying CUDA VRAM allocation independently of the Go *Buffer wrapper
// so runtime.AddCleanup never retains the outer *Buffer.
type bufferStorage struct {
	backend   *Backend
	deviceNum compute.DeviceNum
	byteSize  uintptr

	mu      sync.Mutex
	ptr     driver.DevicePtr
	freed   bool
	tracked bool

	// Intrusive doubly-linked list fields guarded by backend.buffers.shards[shardIdx].mu.
	shardIdx uint32
	prev     *bufferStorage
	next     *bufferStorage
}

// freeLocked frees the VRAM pointer while the caller already holds backend.lifecycle (Enter or Finalize).
func (s *bufferStorage) freeLocked() error {
	s.mu.Lock()
	if s.freed {
		s.mu.Unlock()
		return nil
	}
	s.freed = true
	ptr := s.ptr
	s.ptr = 0
	s.mu.Unlock()

	if ptr == 0 || s.backend == nil || s.backend.devCtx == nil {
		return nil
	}
	return s.backend.devCtx.WithContext(func() error {
		return s.backend.api.MemFree(ptr)
	})
}

// freeInsideContext frees the VRAM pointer assuming the CUDA primary context is already bound
// to the current OS thread (used during Backend.Finalize bulk drain).
func (s *bufferStorage) freeInsideContext(api *driver.API) {
	s.mu.Lock()
	if s.freed {
		s.mu.Unlock()
		return
	}
	s.freed = true
	ptr := s.ptr
	s.ptr = 0
	s.mu.Unlock()

	if ptr != 0 && api != nil {
		_ = api.MemFree(ptr)
	}
}

func cleanupBufferStorage(s *bufferStorage) {
	if s == nil || s.backend == nil {
		return
	}
	if !s.backend.lifecycle.Enter() {
		// Backend is already finalized (and already drained/freed all live VRAM).
		return
	}
	defer s.backend.lifecycle.Leave()
	s.backend.buffers.remove(s)
	_ = s.freeLocked()
}

// Buffer implements compute.Buffer backed by CUDA device VRAM.
type Buffer struct {
	backend   *Backend
	shape     shapes.Shape
	deviceNum compute.DeviceNum
	storage   *bufferStorage
	cleanup   runtime.Cleanup

	finMu     sync.Mutex
	finalized bool
}

var _ compute.Buffer = (*Buffer)(nil)

// newDeviceBufferLocked allocates a new GPU buffer for shape on deviceNum.
// Caller MUST already hold b.lifecycle.Enter().
func (b *Backend) newDeviceBufferLocked(deviceNum compute.DeviceNum, shape shapes.Shape) (*Buffer, error) {
	if !shape.Ok() {
		return nil, errors.Errorf("backend %q: invalid shape %s", BackendName, shape)
	}
	if shape.IsDynamic() {
		return nil, errors.Errorf("backend %q: cannot allocate buffer for dynamic shape %s", BackendName, shape)
	}
	if !b.capabilities.DTypes[shape.DType] {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: unsupported dtype %s", BackendName, shape.DType)
	}
	if int(deviceNum) != b.cfg.deviceOrdinal {
		return nil, errors.Errorf("backend %q: buffer device %d does not match active device %d", BackendName, deviceNum, b.cfg.deviceOrdinal)
	}

	byteSize := uintptr(shape.ByteSize())
	var ptr driver.DevicePtr
	if byteSize > 0 {
		err := b.devCtx.WithContext(func() error {
			var allocErr error
			ptr, allocErr = b.api.MemAlloc(byteSize)
			return allocErr
		})
		if err != nil {
			return nil, errors.Wrapf(err, "backend %q: allocating %d bytes for %s", BackendName, byteSize, shape)
		}
	}

	storage := &bufferStorage{
		backend:   b,
		deviceNum: deviceNum,
		byteSize:  byteSize,
		ptr:       ptr,
	}
	if ptr != 0 {
		b.buffers.add(storage)
	}

	buf := &Buffer{
		backend:   b,
		shape:     shape.Clone(),
		deviceNum: deviceNum,
		storage:   storage,
	}
	if ptr != 0 {
		buf.cleanup = runtime.AddCleanup(buf, cleanupBufferStorage, storage)
	}
	return buf, nil
}

// devicePtrLocked returns the underlying CUdeviceptr if the buffer is live.
func (buf *Buffer) devicePtrLocked() (driver.DevicePtr, error) {
	if buf == nil {
		return 0, errors.Errorf("backend %q: nil buffer", BackendName)
	}
	buf.finMu.Lock()
	if buf.finalized || buf.storage == nil {
		buf.finMu.Unlock()
		return 0, errors.Errorf("backend %q: buffer has already been finalized", BackendName)
	}
	s := buf.storage
	buf.finMu.Unlock()

	s.mu.Lock()
	defer s.mu.Unlock()
	if s.freed {
		return 0, errors.Errorf("backend %q: buffer storage has been freed", BackendName)
	}
	return s.ptr, nil
}

// Backend returns the owning compute.Backend.
func (buf *Buffer) Backend() compute.Backend {
	if buf == nil {
		return nil
	}
	return buf.backend
}

// Shape returns the buffer's shape.
func (buf *Buffer) Shape() (shapes.Shape, error) {
	if buf == nil || buf.backend == nil {
		return shapes.Invalid(), errors.Errorf("backend %q: nil buffer", BackendName)
	}
	if buf.backend.IsFinalized() {
		return shapes.Invalid(), errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Buffer.Shape", BackendName)
	}
	buf.finMu.Lock()
	fin := buf.finalized
	buf.finMu.Unlock()
	if fin {
		return shapes.Invalid(), errors.Errorf("backend %q: Buffer.Shape on finalized buffer", BackendName)
	}
	return buf.shape.Clone(), nil
}

// DeviceNum returns the device holding this buffer.
func (buf *Buffer) DeviceNum() (compute.DeviceNum, error) {
	if buf == nil || buf.backend == nil {
		return 0, errors.Errorf("backend %q: nil buffer", BackendName)
	}
	if buf.backend.IsFinalized() {
		return 0, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Buffer.DeviceNum", BackendName)
	}
	buf.finMu.Lock()
	fin := buf.finalized
	buf.finMu.Unlock()
	if fin {
		return 0, errors.Errorf("backend %q: Buffer.DeviceNum on finalized buffer", BackendName)
	}
	return buf.deviceNum, nil
}

// Finalize releases the GPU memory owned by this buffer.
// Finalize is goroutine-safe, idempotent, and a safe no-op after Backend.Finalize().
func (buf *Buffer) Finalize() error {
	if buf == nil || buf.backend == nil {
		return nil
	}
	buf.finMu.Lock()
	if buf.finalized {
		buf.finMu.Unlock()
		return nil
	}
	buf.finalized = true
	storage := buf.storage
	buf.storage = nil
	buf.cleanup.Stop()
	buf.finMu.Unlock()

	if storage == nil {
		return nil
	}
	if !buf.backend.lifecycle.Enter() {
		// Backend is already finalized; its teardown already freed all tracked VRAM.
		return nil
	}
	defer buf.backend.lifecycle.Leave()
	buf.backend.buffers.remove(storage)
	return storage.freeLocked()
}

// finalizeLocked releases the buffer when the caller already holds backend.lifecycle.Enter().
func (buf *Buffer) finalizeLocked() error {
	if buf == nil {
		return nil
	}
	buf.finMu.Lock()
	if buf.finalized {
		buf.finMu.Unlock()
		return nil
	}
	buf.finalized = true
	storage := buf.storage
	buf.storage = nil
	buf.cleanup.Stop()
	buf.finMu.Unlock()

	if storage == nil {
		return nil
	}
	buf.backend.buffers.remove(storage)
	return storage.freeLocked()
}

// adoptStorageLocked transfers ownership of buf's underlying GPU storage into a brand-new *Buffer
// wrapper and marks the original buf handle as finalized (without freeing the VRAM).
// Used for zero-copy ConstantFromBuffer(buf, donate=true) and donated-buffer reuse in Execute().
// Caller MUST already hold backend.lifecycle.Enter().
func (buf *Buffer) adoptStorageLocked() (*Buffer, error) {
	if buf == nil {
		return nil, errors.Errorf("backend %q: nil buffer", BackendName)
	}
	buf.finMu.Lock()
	if buf.finalized || buf.storage == nil {
		buf.finMu.Unlock()
		return nil, errors.Errorf("backend %q: buffer has already been finalized", BackendName)
	}
	storage := buf.storage
	shape := buf.shape.Clone()
	deviceNum := buf.deviceNum
	b := buf.backend
	buf.finalized = true
	buf.storage = nil
	buf.cleanup.Stop()
	buf.finMu.Unlock()

	adopted := &Buffer{
		backend:   b,
		shape:     shape,
		deviceNum: deviceNum,
		storage:   storage,
	}
	if storage.byteSize > 0 {
		adopted.cleanup = runtime.AddCleanup(adopted, cleanupBufferStorage, storage)
	}
	return adopted, nil
}

// ToFlatData transfers the GPU buffer contents into a Go flat slice matching the buffer's dtype and size.
func (buf *Buffer) ToFlatData(flat any) error {
	if buf == nil || buf.backend == nil {
		return errors.Errorf("backend %q: nil buffer", BackendName)
	}
	b := buf.backend
	if !b.lifecycle.Enter() {
		return errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Buffer.ToFlatData", BackendName)
	}
	defer b.lifecycle.Leave()

	dstBytes, err := dtypes.CheckAnySlice(flat, buf.shape.DType, buf.shape.Size())
	if err != nil {
		return errors.Wrapf(err, "backend %q: Buffer.ToFlatData(%s)", BackendName, buf.shape)
	}

	ptr, err := buf.devicePtrLocked()
	if err != nil {
		return err
	}
	if len(dstBytes) == 0 {
		return nil
	}

	err = b.devCtx.WithContext(func() error {
		if err := b.api.MemcpyDtoHAsync(unsafe.Pointer(unsafe.SliceData(dstBytes)), ptr, uintptr(len(dstBytes)), b.devCtx.CopyStream()); err != nil {
			return err
		}
		return b.api.StreamSynchronize(b.devCtx.CopyStream())
	})
	runtime.KeepAlive(dstBytes)
	runtime.KeepAlive(flat)
	if err != nil {
		return errors.Wrapf(err, "backend %q: Buffer.ToFlatData(%s)", BackendName, buf.shape)
	}
	return nil
}

// Data returns ErrNotImplemented because HasSharedBuffers is false.
func (buf *Buffer) Data() (any, error) {
	if buf == nil || buf.backend == nil {
		return nil, errors.Errorf("backend %q: nil buffer", BackendName)
	}
	if !buf.backend.lifecycle.Enter() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Buffer.Data", BackendName)
	}
	defer buf.backend.lifecycle.Leave()
	return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: shared buffers are not supported", BackendName)
}

// CopyToDevice returns an independent deep copy of this buffer on deviceNum.
func (buf *Buffer) CopyToDevice(deviceNum compute.DeviceNum) (compute.Buffer, error) {
	if buf == nil || buf.backend == nil {
		return nil, errors.Errorf("backend %q: nil buffer", BackendName)
	}
	b := buf.backend
	if !b.lifecycle.Enter() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Buffer.CopyToDevice", BackendName)
	}
	defer b.lifecycle.Leave()

	srcPtr, err := buf.devicePtrLocked()
	if err != nil {
		return nil, err
	}
	dstBuf, err := b.newDeviceBufferLocked(deviceNum, buf.shape)
	if err != nil {
		return nil, err
	}

	byteSize := uintptr(buf.shape.ByteSize())
	if byteSize > 0 {
		dstPtr, err := dstBuf.devicePtrLocked()
		if err != nil {
			_ = dstBuf.finalizeLocked()
			return nil, err
		}
		err = b.devCtx.WithContext(func() error {
			if err := b.api.MemcpyDtoDAsync(dstPtr, srcPtr, byteSize, b.devCtx.CopyStream()); err != nil {
				return err
			}
			return b.api.StreamSynchronize(b.devCtx.CopyStream())
		})
		if err != nil {
			_ = dstBuf.finalizeLocked()
			return nil, errors.Wrapf(err, "backend %q: Buffer.CopyToDevice(%d)", BackendName, deviceNum)
		}
	}
	return dstBuf, nil
}
