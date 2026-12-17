// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

type transposedWeightKey struct {
	storage    *bufferStorage
	byteOffset uintptr
	version    uint64
	perm       [4]uint8
}

// getOrBuildTransposedWeightInContextLocked returns an aliased *Buffer containing the
// 4D transposed layout of src according to perm, caching the transposed GPU allocation on
// the backend keyed by (src.storage, src.byteOffset, src.storage.version, perm).
// Caller MUST hold backend.lifecycle.Enter() and be inside devCtx.WithContext.
// The returned *Buffer holds an independent refcount and must be finalized by the caller.
func (e *Executable) getOrBuildTransposedWeightInContextLocked(
	src *Buffer,
	perm []int,
	outShape shapes.Shape,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (*Buffer, error) {
	if len(perm) != 4 || src == nil || src.storage == nil {
		return nil, errors.Errorf("backend %q: invalid transposed weight cache request", BackendName)
	}
	b := e.backend
	key := transposedWeightKey{
		storage:    src.storage,
		byteOffset: src.byteOffset,
		version:    src.storage.version.Load(),
		perm:       [4]uint8{uint8(perm[0]), uint8(perm[1]), uint8(perm[2]), uint8(perm[3])},
	}

	b.transposedWeightMu.Lock()
	if cached, ok := b.transposedWeights[key]; ok {
		alias, err := cached.aliasWithShapeLocked(outShape)
		b.transposedWeightMu.Unlock()
		if err == nil {
			return alias, nil
		}
	} else {
		b.transposedWeightMu.Unlock()
	}

	// Cache miss: materialize the transposed weight on stream, synchronize so concurrent lanes
	// observe the completed data, and publish into b.transposedWeights.
	dst, err := b.newDeviceBufferOnStreamInContextLocked(deviceNum, outShape, stream)
	if err != nil {
		return nil, err
	}
	if err := e.execTransposeWithPermInContext("Transpose", src, dst, perm, stream); err != nil {
		_ = dst.finalizeOnStreamInContextLocked(stream)
		return nil, err
	}
	if err := b.api.StreamSynchronize(stream); err != nil {
		_ = dst.finalizeOnStreamInContextLocked(stream)
		return nil, err
	}

	b.transposedWeightMu.Lock()
	if b.transposedWeights == nil {
		b.transposedWeights = make(map[transposedWeightKey]*Buffer)
		b.transposedWeightByStorage = make(map[*bufferStorage][]transposedWeightKey)
	}
	if existing, ok := b.transposedWeights[key]; ok {
		alias, aliasErr := existing.aliasWithShapeLocked(outShape)
		b.transposedWeightMu.Unlock()
		_ = dst.finalizeOnStreamInContextLocked(stream)
		return alias, aliasErr
	}
	b.transposedWeights[key] = dst
	b.transposedWeightByStorage[src.storage] = append(b.transposedWeightByStorage[src.storage], key)
	src.storage.hasTransposedCache.Store(true)
	alias, err := dst.aliasWithShapeLocked(outShape)
	b.transposedWeightMu.Unlock()
	return alias, err
}

// resolveCachedWeightsInContext looks up (or lazily builds once) transposed weight buffers
// for all non-donated static weight transpose nodes in cf before execution / CUDA Graph capture.
func (e *Executable) resolveCachedWeightsInContext(
	cf *compiledFunc,
	paramBufs []*Buffer,
	donate []bool,
	deviceNum compute.DeviceNum,
	stream driver.Stream,
) (map[int]*Buffer, error) {
	if len(cf.cachedWeightNodes) == 0 {
		return nil, nil
	}
	res := make(map[int]*Buffer, len(cf.cachedWeightNodes))
	releaseAll := func() {
		for _, buf := range res {
			_ = buf.finalizeOnStreamInContextLocked(stream)
		}
	}
	for _, nodeID := range cf.cachedWeightNodes {
		node := cf.nodes[nodeID]
		pIdx := node.inputs[0].paramIdx
		if pIdx < 0 || pIdx >= len(paramBufs) {
			continue
		}
		if pIdx < len(donate) && donate[pIdx] {
			continue
		}
		tp, ok := node.data.(transposeParams)
		if !ok || !tp.cacheWeight || len(tp.permutation) != 4 {
			continue
		}
		srcBuf := paramBufs[pIdx]
		if srcBuf == nil || srcBuf.shape.Rank() != 4 || srcBuf.shape.IsDynamic() {
			continue
		}
		outShape := node.shape
		if cf.nodeHasDynamic[nodeID] {
			var err error
			outShape, err = resolveConcreteShape(node, []*Buffer{srcBuf})
			if err != nil {
				releaseAll()
				return nil, err
			}
		}
		cw, err := e.getOrBuildTransposedWeightInContextLocked(srcBuf, tp.permutation, outShape, deviceNum, stream)
		if err != nil {
			releaseAll()
			return nil, err
		}
		res[nodeID] = cw
	}
	return res, nil
}

// evictTransposedWeightsForStorageLocked removes and frees all cached transposed weights
// derived from storage s. Called when s's refcount drops to 0.
func (b *Backend) evictTransposedWeightsForStorageLocked(s *bufferStorage, inContext bool, stream driver.Stream) {
	if b == nil || s == nil {
		return
	}
	b.transposedWeightMu.Lock()
	keys := b.transposedWeightByStorage[s]
	if len(keys) == 0 {
		b.transposedWeightMu.Unlock()
		return
	}
	delete(b.transposedWeightByStorage, s)
	toFree := make([]*Buffer, 0, len(keys))
	for _, k := range keys {
		if buf, ok := b.transposedWeights[k]; ok {
			toFree = append(toFree, buf)
			delete(b.transposedWeights, k)
		}
	}
	b.transposedWeightMu.Unlock()

	for _, buf := range toFree {
		if inContext {
			_ = buf.finalizeOnStreamInContextLocked(stream)
		} else {
			_ = buf.finalizeLocked()
		}
	}
}

// drainTransposedWeightsLocked frees all cached transposed weights during Backend.Finalize.
func (b *Backend) drainTransposedWeightsLocked() {
	b.transposedWeightMu.Lock()
	toFree := make([]*Buffer, 0, len(b.transposedWeights))
	for _, buf := range b.transposedWeights {
		toFree = append(toFree, buf)
	}
	b.transposedWeights = nil
	b.transposedWeightByStorage = nil
	b.transposedWeightMu.Unlock()

	for _, buf := range toFree {
		_ = buf.finalizeLocked()
	}
}
