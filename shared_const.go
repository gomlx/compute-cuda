// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"runtime"
	"sync"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

// sharedConstData holds constant storage that may be shared across multiple Builders
// and Executables on the same Backend when Capabilities.SharedConstants is true.
type sharedConstData struct {
	mu             sync.Mutex
	backend        *Backend
	shape          shapes.Shape
	buf            *Buffer
	bytes          []byte
	scalarBytes    [16]byte // immutable copy for size-1 constants (retained after VRAM upload for IR passes)
	scalarBytesLen uint8
	hasScalarInt   bool
	scalarIntVal   int64
	hasScalarBool  bool
	scalarBoolVal  bool
	hasScalarFloat bool
	scalarFloatVal float64
	hostIntVec     []int64
	donated        bool // true when backend owns this constant's VRAM exclusively (safe for in-place weight repacking)
	finalized      bool
}

// hostScalarBytes returns an immutable slice of the raw little-endian bytes for a
// size-1 host-created constant (or nil if the constant is non-scalar or buffer-backed).
func (sc *sharedConstData) hostScalarBytes() []byte {
	if sc == nil || sc.scalarBytesLen == 0 {
		return nil
	}
	return sc.scalarBytes[:sc.scalarBytesLen]
}

// aliasBufferLocked returns a zero-copy aliased *Buffer referencing this constant's GPU memory,
// uploading host bytes to VRAM lazily on first use. Caller must hold backend.lifecycle.Enter().
func (sc *sharedConstData) aliasBufferLocked(deviceNum compute.DeviceNum) (*Buffer, error) {
	sc.mu.Lock()
	defer sc.mu.Unlock()

	if sc.finalized {
		return nil, errors.Errorf("backend %q: shared constant %s has been finalized", BackendName, sc.shape)
	}
	if sc.buf == nil {
		b := sc.backend
		var cb *Buffer
		err := b.devCtx.WithContext(func() error {
			copyStream := b.devCtx.CopyStream()
			var allocErr error
			cb, allocErr = b.newDeviceBufferOnStreamInContextLocked(deviceNum, sc.shape, copyStream)
			if allocErr != nil {
				return allocErr
			}
			if len(sc.bytes) == 0 {
				return nil
			}
			dstPtr, ptrErr := cb.devicePtrLocked()
			if ptrErr != nil {
				_ = cb.finalizeOnStreamInContextLocked(copyStream)
				return ptrErr
			}
			if err := b.api.MemcpyHtoDAsync(dstPtr, unsafe.Pointer(unsafe.SliceData(sc.bytes)), uintptr(len(sc.bytes)), copyStream); err != nil {
				_ = cb.finalizeOnStreamInContextLocked(copyStream)
				return err
			}
			if err := b.api.StreamSynchronize(copyStream); err != nil {
				_ = cb.finalizeOnStreamInContextLocked(copyStream)
				return err
			}
			return nil
		})
		runtime.KeepAlive(sc.bytes)
		if err != nil {
			return nil, err
		}
		if sc.hasScalarInt {
			cb.hasHostScalarInt = true
			cb.hostScalarInt = sc.scalarIntVal
		}
		if sc.hasScalarBool {
			cb.hasHostScalarBool = true
			cb.hostScalarBool = sc.scalarBoolVal
		}
		if sc.hasScalarFloat {
			cb.hasHostScalarFloat = true
			cb.hostScalarFloat = sc.scalarFloatVal
		}
		if len(sc.hostIntVec) > 0 {
			cb.hostIntVec = sc.hostIntVec
			if len(sc.hostIntVec) == 1 {
				cb.hasHostScalarInt = true
				cb.hostScalarInt = sc.hostIntVec[0]
			}
		}
		sc.buf = cb
		sc.bytes = nil
	}
	alias, err := sc.buf.aliasWithShapeLocked(sc.shape)
	if err != nil {
		return nil, err
	}
	if sc.hasScalarInt {
		alias.hasHostScalarInt = true
		alias.hostScalarInt = sc.scalarIntVal
	}
	if sc.hasScalarBool {
		alias.hasHostScalarBool = true
		alias.hostScalarBool = sc.scalarBoolVal
	}
	if sc.hasScalarFloat {
		alias.hasHostScalarFloat = true
		alias.hostScalarFloat = sc.scalarFloatVal
	}
	if len(sc.hostIntVec) > 0 {
		alias.hostIntVec = sc.hostIntVec
		if len(sc.hostIntVec) == 1 {
			alias.hasHostScalarInt = true
			alias.hostScalarInt = sc.hostIntVec[0]
		}
	}
	return alias, nil
}

// finalize releases the shared constant's own reference to its GPU buffer and evicts any
// cached merged weights derived from it. Already-compiled Executables retain their own
// buffer aliases until Executive.Finalize().
func (sc *sharedConstData) finalize() {
	if sc == nil {
		return
	}
	sc.mu.Lock()
	if sc.finalized {
		sc.mu.Unlock()
		return
	}
	sc.finalized = true
	buf := sc.buf
	sc.buf = nil
	sc.bytes = nil
	b := sc.backend
	sc.mu.Unlock()

	if buf != nil {
		if buf.storage != nil && b != nil {
			b.evictMergedWeightsForStorage(buf.storage)
		}
		_ = buf.Finalize()
	}
}

// Finalize implements the SharedConstants finalizer contract (graphimpl.FinalizeConstantValue).
func (n *irNode) Finalize() {
	if n != nil && n.sharedConst != nil {
		n.sharedConst.finalize()
	}
}

// repackGGMLInPlaceLocked converts sc.buf from native row-major GGML layout into the
// 16x256 Ampere+ Tensor-Core repacked layout (exact same byte size, zero net extra VRAM).
// Safe to call concurrently across Builders sharing this constant; becomes a no-op if already repacked.
func (sc *sharedConstData) repackGGMLInPlaceLocked(
	rfmt ggmlRepackFormat,
	N, K, wBytesPerRow int,
	deviceNum compute.DeviceNum,
) error {
	if sc == nil || !sc.donated || rfmt == repackNone {
		return nil
	}
	// Ensure sc.buf is uploaded to VRAM first if it was created from host bytes.
	if initAlias, err := sc.aliasBufferLocked(deviceNum); err != nil {
		return err
	} else {
		_ = initAlias.finalizeLocked()
	}
	sc.mu.Lock()
	if sc.finalized || sc.buf == nil {
		sc.mu.Unlock()
		return nil
	}
	if sc.buf.storage.repackFmt == rfmt {
		sc.mu.Unlock()
		return nil
	}
	if sc.buf.storage.repackFmt != repackNone {
		sc.mu.Unlock()
		return nil
	}
	b := sc.backend
	oldBuf := sc.buf
	shape := sc.shape.Clone()

	var repacked *Buffer
	lane := b.acquireExecLane()
	err := b.devCtx.WithContext(func() error {
		stream := lane.stream
		var allocErr error
		repacked, allocErr = b.newDeviceBufferOnStreamInContextLocked(deviceNum, shape, stream)
		if allocErr != nil {
			return allocErr
		}
		srcPtr, err := oldBuf.devicePtrLocked()
		if err != nil {
			_ = repacked.finalizeOnStreamInContextLocked(stream)
			return err
		}
		dstPtr, err := repacked.devicePtrLocked()
		if err != nil {
			_ = repacked.finalizeOnStreamInContextLocked(stream)
			return err
		}
		if err := b.launchRepackGGMLInContext(rfmt, srcPtr, dstPtr, uint64(N), uint64(K), uint64(wBytesPerRow), stream); err != nil {
			_ = repacked.finalizeOnStreamInContextLocked(stream)
			return err
		}
		return b.api.StreamSynchronize(stream)
	})
	b.releaseExecLane(lane)
	if err != nil {
		sc.mu.Unlock()
		return err
	}
	repacked.storage.repackFmt = rfmt
	sc.buf = repacked
	sc.mu.Unlock()

	// Release old native buffer immediately so net VRAM delta is zero.
	_ = oldBuf.finalizeLocked()
	return nil
}

// mergedWeightKey uniquely identifies a merged sibling FusedDense weight matrix in VRAM.
type mergedWeightKey struct {
	count     int
	storages  [maxMergedDenseSiblings]*bufferStorage
	offsets   [maxMergedDenseSiblings]uintptr
	layout    compute.DenseLayout
	repackFmt ggmlRepackFormat
}

func (b *Backend) evictMergedWeightsForStorage(s *bufferStorage) {
	if s == nil {
		return
	}
	var toFree []*Buffer
	b.mergedWeightMu.Lock()
	for k, buf := range b.mergedWeights {
		matched := false
		for i := range k.count {
			if k.storages[i] == s {
				matched = true
				break
			}
		}
		if matched {
			toFree = append(toFree, buf)
			delete(b.mergedWeights, k)
		}
	}
	b.mergedWeightMu.Unlock()
	for _, buf := range toFree {
		_ = buf.Finalize()
	}
}

func (b *Backend) drainMergedWeightsLocked() {
	b.mergedWeightMu.Lock()
	toFree := make([]*Buffer, 0, len(b.mergedWeights))
	for k, buf := range b.mergedWeights {
		toFree = append(toFree, buf)
		delete(b.mergedWeights, k)
	}
	b.mergedWeightMu.Unlock()
	for _, buf := range toFree {
		_ = buf.finalizeLocked()
	}
}
