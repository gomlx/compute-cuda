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
// so runtime.AddCleanup never retains the outer *Buffer. Multiple zero-copy *Buffer views
// (Reshape, Bitcast, Identity, DynamicReshape) may share one bufferStorage via atomic refs.
type bufferStorage struct {
	backend   *Backend
	deviceNum compute.DeviceNum
	byteSize  uintptr
	refs               atomic.Int32
	promoted           atomic.Bool
	version            atomic.Uint64
	hasTransposedCache atomic.Bool
	// repackFmt is immutable once published: non-zero when VRAM holds 16x256 Tensor-Core repacked GGML weights.
	repackFmt ggmlRepackFormat

	mu      sync.Mutex
	ptr     driver.DevicePtr
	freed   bool
	tracked bool

	// Arena-owned storage (used during CUDA Graph capture): never calls cuMemFree / cuMemFreeAsync.
	// When arena != nil, releasing this storage returns [arenaOffset, arenaOffset+arenaSize) to the arena free-list.
	arenaOwned  bool
	arena       *graphCaptureArena
	arenaOffset uintptr
	arenaSize   uintptr

	// Intrusive doubly-linked list fields guarded by backend.buffers.shards[shardIdx].mu.
	shardIdx uint32
	prev     *bufferStorage
	next     *bufferStorage
}

// freeLocked decrements the reference count and frees the VRAM pointer when it hits 0,
// while the caller already holds backend.lifecycle (Enter or Finalize).
func (s *bufferStorage) freeLocked() error {
	if s.refs.Add(-1) > 0 {
		return nil
	}
	if s.backend != nil && s.hasTransposedCache.Load() {
		s.backend.evictTransposedWeightsForStorageLocked(s, false, 0)
	}
	if s.backend != nil && s.promoted.Load() {
		s.backend.buffers.remove(s)
	}
	s.mu.Lock()
	if s.freed {
		s.mu.Unlock()
		return nil
	}
	s.freed = true
	ptr := s.ptr
	s.ptr = 0
	arenaOwned := s.arenaOwned
	arena := s.arena
	arenaOff := s.arenaOffset
	arenaSize := s.arenaSize
	s.arena = nil
	s.mu.Unlock()

	if arenaOwned {
		if arena != nil && arenaSize > 0 {
			arena.free(arenaOff, arenaSize, 0)
		}
		return nil
	}
	if ptr == 0 || s.backend == nil || s.backend.devCtx == nil {
		return nil
	}
	return s.backend.devCtx.WithContext(func() error {
		if s.backend.useMemPool {
			return s.backend.api.MemFreeAsync(ptr, s.backend.devCtx.ComputeStream())
		}
		return s.backend.api.MemFree(ptr)
	})
}

// releaseOnStreamInContextLocked decrements the reference count and frees the VRAM pointer
// on stream without re-entering WithContext (caller MUST already be inside devCtx.WithContext).
func (s *bufferStorage) releaseOnStreamInContextLocked(stream driver.Stream) error {
	if s.refs.Add(-1) > 0 {
		return nil
	}
	if s.backend != nil && s.hasTransposedCache.Load() {
		s.backend.evictTransposedWeightsForStorageLocked(s, true, stream)
	}
	if s.backend != nil && s.promoted.Load() {
		s.backend.buffers.remove(s)
	}
	s.mu.Lock()
	if s.freed {
		s.mu.Unlock()
		return nil
	}
	s.freed = true
	ptr := s.ptr
	s.ptr = 0
	arenaOwned := s.arenaOwned
	arena := s.arena
	arenaOff := s.arenaOffset
	arenaSize := s.arenaSize
	s.arena = nil
	s.mu.Unlock()

	if arenaOwned {
		if arena != nil && arenaSize > 0 {
			arena.free(arenaOff, arenaSize, stream)
		}
		return nil
	}
	if ptr == 0 || s.backend == nil || s.backend.api == nil {
		return nil
	}
	if s.backend.useMemPool {
		return s.backend.api.MemFreeAsync(ptr, stream)
	}
	return s.backend.api.MemFree(ptr)
}

// freeInsideContext unconditionally frees the VRAM pointer assuming the CUDA primary context is
// already bound to the current OS thread (used exclusively during Backend.Finalize bulk drain).
func (s *bufferStorage) freeInsideContext(api *driver.API, stream driver.Stream, useMemPool bool) {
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
		if useMemPool {
			_ = api.MemFreeAsync(ptr, stream)
		} else {
			_ = api.MemFree(ptr)
		}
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
	_ = s.freeLocked()
}

// Buffer implements compute.Buffer backed by CUDA device VRAM.
type Buffer struct {
	backend    *Backend
	shape      shapes.Shape
	deviceNum  compute.DeviceNum
	byteOffset uintptr
	storage    *bufferStorage
	cleanup    runtime.Cleanup
	hasCleanup bool

	// Optional host-cached scalar int64/bool values and small 1D integer vectors (<= 16 elems)
	// for shape-query intermediates, constants, arithmetic/comparisons, and While loop counters
	// so dynamic shape ops, While conditions, and contiguous axis-0 Gather/DynamicUpdateSlice
	// avoid GPU-CPU sync stalls and stay CUDA-Graph capturable.
	hasHostScalarInt   bool
	hostScalarInt      int64
	hasHostScalarBool  bool
	hostScalarBool     bool
	hasHostScalarFloat bool
	hostScalarFloat    float64
	hostIntVec         []int64

	finMu     sync.Mutex
	finalized bool
}

var _ compute.Buffer = (*Buffer)(nil)

func (b *Backend) allocBufferOnStreamInContextLocked(deviceNum compute.DeviceNum, shape shapes.Shape, stream driver.Stream, track bool) (*Buffer, error) {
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
		var allocErr error
		if b.useMemPool {
			ptr, allocErr = b.api.MemAllocAsync(byteSize, stream)
		} else {
			ptr, allocErr = b.api.MemAlloc(byteSize)
		}
		if allocErr != nil {
			return nil, errors.Wrapf(allocErr, "backend %q: allocating %d bytes for %s", BackendName, byteSize, shape)
		}
	}

	storage := &bufferStorage{
		backend:   b,
		deviceNum: deviceNum,
		byteSize:  byteSize,
		ptr:       ptr,
	}
	storage.refs.Store(1)

	buf := &Buffer{
		backend:   b,
		shape:     shape.Clone(),
		deviceNum: deviceNum,
		storage:   storage,
	}
	if track && ptr != 0 {
		storage.promoted.Store(true)
		b.buffers.add(storage)
		buf.cleanup = runtime.AddCleanup(buf, cleanupBufferStorage, storage)
		buf.hasCleanup = true
	}
	return buf, nil
}

// newDeviceBufferOnStreamInContextLocked allocates a new tracked GPU buffer with GC cleanup
// on stream while already inside b.devCtx.WithContext and holding b.lifecycle.Enter().
func (b *Backend) newDeviceBufferOnStreamInContextLocked(deviceNum compute.DeviceNum, shape shapes.Shape, stream driver.Stream) (*Buffer, error) {
	return b.allocBufferOnStreamInContextLocked(deviceNum, shape, stream, true)
}

// newExecBufferOnStreamInContextLocked allocates a short-lived execution intermediate GPU buffer
// without bufferTracker or runtime.AddCleanup overhead (deterministically freed by execFuncInContext,
// or promoted via promoteToTrackedLocked if returned to the user).
// During CUDA Graph capture on a lane, allocations are satisfied from the lane's pre-allocated
// graph VRAM arena with zero CUDA API calls.
func (b *Backend) newExecBufferOnStreamInContextLocked(deviceNum compute.DeviceNum, shape shapes.Shape, stream driver.Stream) (*Buffer, error) {
	if lane := b.laneForStream(stream); lane != nil && lane.activeArena != nil {
		if buf, ok := lane.activeArena.tryAllocBuffer(b, deviceNum, shape, stream); ok {
			return buf, nil
		}
	}
	return b.allocBufferOnStreamInContextLocked(deviceNum, shape, stream, false)
}

// promoteToTrackedLocked registers an execution buffer and its underlying storage with
// bufferTracker and runtime.AddCleanup before it escapes to user code.
func (buf *Buffer) promoteToTrackedLocked() {
	if buf == nil {
		return
	}
	buf.finMu.Lock()
	defer buf.finMu.Unlock()
	if buf.finalized || buf.storage == nil {
		return
	}
	s := buf.storage
	if s.byteSize == 0 {
		return
	}
	if s.promoted.CompareAndSwap(false, true) {
		buf.backend.buffers.add(s)
	}
	if !buf.hasCleanup {
		buf.cleanup = runtime.AddCleanup(buf, cleanupBufferStorage, s)
		buf.hasCleanup = true
	}
}

// newDeviceBufferLocked allocates a new GPU buffer for shape on deviceNum.
// Caller MUST already hold b.lifecycle.Enter().
func (b *Backend) newDeviceBufferLocked(deviceNum compute.DeviceNum, shape shapes.Shape) (*Buffer, error) {
	var buf *Buffer
	err := b.devCtx.WithContext(func() error {
		var allocErr error
		buf, allocErr = b.newDeviceBufferOnStreamInContextLocked(deviceNum, shape, b.devCtx.ComputeStream())
		return allocErr
	})
	return buf, err
}

// devicePtrLocked returns the underlying CUdeviceptr (including any view byteOffset) if the buffer is live.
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
	off := buf.byteOffset
	buf.finMu.Unlock()

	s.mu.Lock()
	defer s.mu.Unlock()
	if s.freed {
		return 0, errors.Errorf("backend %q: buffer storage has been freed", BackendName)
	}
	if s.ptr == 0 {
		return 0, nil
	}
	return s.ptr + driver.DevicePtr(off), nil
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
	if buf.hasCleanup {
		buf.cleanup.Stop()
		buf.hasCleanup = false
	}
	buf.finMu.Unlock()

	if storage == nil {
		return nil
	}
	if !buf.backend.lifecycle.Enter() {
		// Backend is already finalized; its teardown already freed all tracked VRAM.
		return nil
	}
	defer buf.backend.lifecycle.Leave()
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
	if buf.hasCleanup {
		buf.cleanup.Stop()
		buf.hasCleanup = false
	}
	buf.finMu.Unlock()

	if storage == nil {
		return nil
	}
	return storage.freeLocked()
}

// finalizeOnStreamInContextLocked releases the buffer on stream when the caller is ALREADY
// inside devCtx.WithContext and holds backend.lifecycle.Enter().
func (buf *Buffer) finalizeOnStreamInContextLocked(stream driver.Stream) error {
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
	if buf.hasCleanup {
		buf.cleanup.Stop()
		buf.hasCleanup = false
	}
	buf.finMu.Unlock()

	if storage == nil {
		return nil
	}
	return storage.releaseOnStreamInContextLocked(stream)
}

// aliasWithShapeOffsetLocked returns a new *Buffer sharing buf's underlying VRAM storage with
// newShape and an additional byte offset (zero allocation, zero D2D copy) by incrementing the
// atomic storage reference count. When trackCleanup is false (internal execution views), it
// skips runtime.AddCleanup until promoted to a user-visible output.
func (buf *Buffer) aliasWithShapeOffsetLocked(newShape shapes.Shape, addByteOffset uintptr, trackCleanup bool) (*Buffer, error) {
	if buf == nil {
		return nil, errors.Errorf("backend %q: nil buffer", BackendName)
	}
	buf.finMu.Lock()
	if buf.finalized || buf.storage == nil {
		buf.finMu.Unlock()
		return nil, errors.Errorf("backend %q: buffer has already been finalized", BackendName)
	}
	storage := buf.storage
	deviceNum := buf.deviceNum
	byteOffset := buf.byteOffset + addByteOffset
	b := buf.backend
	storage.refs.Add(1)
	buf.finMu.Unlock()

	alias := &Buffer{
		backend:    b,
		shape:      newShape.Clone(),
		deviceNum:  deviceNum,
		byteOffset: byteOffset,
		storage:    storage,
	}
	if buf.hasHostScalarInt && addByteOffset == 0 && newShape.Size() == 1 && newShape.DType == buf.shape.DType {
		alias.hasHostScalarInt = true
		alias.hostScalarInt = buf.hostScalarInt
		if newShape.Rank() == 1 {
			alias.hostIntVec = []int64{buf.hostScalarInt}
		}
	} else if len(buf.hostIntVec) > 0 && newShape.DType == buf.shape.DType {
		elemBytes := uintptr(buf.shape.DType.Size())
		if elemBytes > 0 && addByteOffset%elemBytes == 0 {
			start := int(addByteOffset / elemBytes)
			sz := newShape.Size()
			if start >= 0 && start+sz <= len(buf.hostIntVec) {
				if newShape.Rank() == 1 && sz <= maxHostIntVecLen {
					alias.hostIntVec = buf.hostIntVec[start : start+sz]
				}
				if sz == 1 {
					alias.hasHostScalarInt = true
					alias.hostScalarInt = buf.hostIntVec[start]
				}
			}
		}
	}
	if buf.hasHostScalarBool && addByteOffset == 0 && newShape.Size() == 1 && newShape.DType == dtypes.Bool {
		alias.hasHostScalarBool = true
		alias.hostScalarBool = buf.hostScalarBool
	}
	if trackCleanup && storage.byteSize > 0 {
		alias.cleanup = runtime.AddCleanup(alias, cleanupBufferStorage, storage)
		alias.hasCleanup = true
	}
	return alias, nil
}

// aliasWithShapeLocked returns a tracked zero-copy alias of buf with newShape.
func (buf *Buffer) aliasWithShapeLocked(newShape shapes.Shape) (*Buffer, error) {
	return buf.aliasWithShapeOffsetLocked(newShape, 0, true)
}

// isUniquelyOwnedLocked reports whether buf is the sole live handle referencing its entire storage
// (no active aliases and no sub-offset view) and is therefore safe to overwrite in-place.
func (buf *Buffer) isUniquelyOwnedLocked() bool {
	if buf == nil {
		return false
	}
	buf.finMu.Lock()
	s := buf.storage
	fin := buf.finalized
	off := buf.byteOffset
	buf.finMu.Unlock()
	return !fin && s != nil && s.refs.Load() == 1 && off == 0 && s.byteSize == uintptr(buf.shape.ByteSize())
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
	byteOffset := buf.byteOffset
	hadCleanup := buf.hasCleanup
	b := buf.backend
	buf.finalized = true
	buf.storage = nil
	if buf.hasCleanup {
		buf.cleanup.Stop()
		buf.hasCleanup = false
	}
	buf.finMu.Unlock()

	adopted := &Buffer{
		backend:    b,
		shape:      shape,
		deviceNum:  deviceNum,
		byteOffset: byteOffset,
		storage:    storage,
	}
	if hadCleanup && storage.byteSize > 0 {
		adopted.cleanup = runtime.AddCleanup(adopted, cleanupBufferStorage, storage)
		adopted.hasCleanup = true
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
	var dstBuf *Buffer
	byteSize := uintptr(buf.shape.ByteSize())
	err = b.devCtx.WithContext(func() error {
		copyStream := b.devCtx.CopyStream()
		var allocErr error
		dstBuf, allocErr = b.newDeviceBufferOnStreamInContextLocked(deviceNum, buf.shape, copyStream)
		if allocErr != nil {
			return allocErr
		}
		if byteSize == 0 {
			return nil
		}
		dstPtr, ptrErr := dstBuf.devicePtrLocked()
		if ptrErr != nil {
			_ = dstBuf.finalizeOnStreamInContextLocked(copyStream)
			return ptrErr
		}
		if err := b.api.MemcpyDtoDAsync(dstPtr, srcPtr, byteSize, copyStream); err != nil {
			_ = dstBuf.finalizeOnStreamInContextLocked(copyStream)
			return err
		}
		if err := b.api.StreamSynchronize(copyStream); err != nil {
			_ = dstBuf.finalizeOnStreamInContextLocked(copyStream)
			return err
		}
		return nil
	})
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: Buffer.CopyToDevice(%d)", BackendName, deviceNum)
	}
	return dstBuf, nil
}
