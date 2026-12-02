// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package arena provides pooled, zero-allocation scratch storage for low-latency
// CUDA Driver API and cuBLAS calls (such as cuLaunchKernel kernelParams arrays and
// scalar argument buffers).
package arena

import (
	"fmt"
	"math"
	"math/bits"
	"unsafe"

	"github.com/gomlx/compute-cuda/internal/pool"
)

const (
	// MaxKernelArgs is the maximum number of arguments supported in a single KernelArgs container.
	MaxKernelArgs = 24
	// kernelArgSlabBytes holds aligned inline storage for all scalar and by-value struct arguments
	// (matches CUDA's 4096-byte kernel parameter space limit).
	kernelArgSlabBytes = 4096
	argAlignBytes      = 8
)

// KernelArgs packs cuLaunchKernel's void** kernelParams array and backing parameter bytes
// into a single pooled Go struct with zero heap allocations on the hot path.
//
// Because ptrs holds Go-typed unsafe.Pointers into slab (within the same struct) and
// cuLaunchKernel synchronously copies parameter bytes before returning, passing ParamsPtr()
// followed by runtime.KeepAlive(args) is safe under Go's GC and -race/checkptr.
type KernelArgs struct {
	next *KernelArgs

	ptrs  [MaxKernelArgs]unsafe.Pointer
	slab  [kernelArgSlabBytes]byte
	count int
	off   int
}

func (k *KernelArgs) Next() *KernelArgs     { return k.next }
func (k *KernelArgs) SetNext(n *KernelArgs) { k.next = n }

var kernelArgsPool = pool.New[KernelArgs, *KernelArgs](func() *KernelArgs {
	return &KernelArgs{}
})

// GetKernelArgs acquires a reset KernelArgs container from the per-P pool.
func GetKernelArgs() *KernelArgs {
	ka := kernelArgsPool.Get()
	ka.Reset()
	return ka
}

// PutKernelArgs returns a KernelArgs container to the per-P pool.
func PutKernelArgs(ka *KernelArgs) {
	if ka == nil {
		return
	}
	ka.Reset()
	kernelArgsPool.Put(ka)
}

// Reset clears the argument list without freeing memory.
func (k *KernelArgs) Reset() {
	for i := range k.count {
		k.ptrs[i] = nil
	}
	k.count = 0
	k.off = 0
}

// Count returns the number of pushed arguments.
func (k *KernelArgs) Count() int {
	return k.count
}

// ParamsPtr returns the void** pointer suitable for cuLaunchKernel's kernelParams argument.
// Returns nil if no arguments have been pushed.
func (k *KernelArgs) ParamsPtr() unsafe.Pointer {
	if k.count == 0 {
		return nil
	}
	return unsafe.Pointer(&k.ptrs[0])
}

func (k *KernelArgs) allocSlot(size int) unsafe.Pointer {
	if k.count >= MaxKernelArgs {
		panic(fmt.Sprintf("arena.KernelArgs: exceeded MaxKernelArgs (%d)", MaxKernelArgs))
	}
	aligned := (k.off + argAlignBytes - 1) &^ (argAlignBytes - 1)
	if aligned+size > len(k.slab) {
		panic(fmt.Sprintf("arena.KernelArgs: slab overflow (%d + %d > %d)", aligned, size, len(k.slab)))
	}
	ptr := unsafe.Pointer(&k.slab[aligned])
	k.ptrs[k.count] = ptr
	k.count++
	k.off = aligned + size
	return ptr
}

// PushUint64 appends a uint64 (or 64-bit CUdeviceptr) argument.
func (k *KernelArgs) PushUint64(v uint64) {
	p := (*uint64)(k.allocSlot(8))
	*p = v
}

// PushInt64 appends an int64 argument.
func (k *KernelArgs) PushInt64(v int64) {
	p := (*int64)(k.allocSlot(8))
	*p = v
}

// PushUint32 appends a uint32 argument.
func (k *KernelArgs) PushUint32(v uint32) {
	p := (*uint32)(k.allocSlot(4))
	*p = v
}

// PushInt32 appends an int32 argument.
func (k *KernelArgs) PushInt32(v int32) {
	p := (*int32)(k.allocSlot(4))
	*p = v
}

// PushFloat32 appends a float32 argument.
func (k *KernelArgs) PushFloat32(v float32) {
	p := (*uint32)(k.allocSlot(4))
	*p = math.Float32bits(v)
}

// PushFloat64 appends a float64 argument.
func (k *KernelArgs) PushFloat64(v float64) {
	p := (*uint64)(k.allocSlot(8))
	*p = math.Float64bits(v)
}

// PushBytes appends an arbitrary by-value byte struct/array argument.
func (k *KernelArgs) PushBytes(b []byte) {
	if len(b) == 0 {
		panic("arena.KernelArgs.PushBytes: empty byte slice")
	}
	ptr := k.allocSlot(len(b))
	dst := unsafe.Slice((*byte)(ptr), len(b))
	copy(dst, b)
}

// PushValue appends any plain-old-data value T (such as a fixed-size struct) by value.
func PushValue[T any](k *KernelArgs, v T) {
	size := int(unsafe.Sizeof(v))
	ptr := (*T)(k.allocSlot(size))
	*ptr = v
}

// Scratch is a pooled power-of-2 byte bump-allocator for transient host metadata buffers
// (modeled after go-xla/pjrt/arena.go).
type Scratch struct {
	next      *Scratch
	buf       []byte
	off       int
	poolIndex int
}

func (s *Scratch) Next() *Scratch     { return s.next }
func (s *Scratch) SetNext(n *Scratch) { s.next = n }

// Reset rewinds the bump pointer to 0 for reuse.
func (s *Scratch) Reset() {
	s.off = 0
}

// Alloc returns an 8-byte aligned sub-slice of n zeroed bytes from the scratch arena.
func (s *Scratch) Alloc(n int) []byte {
	aligned := (s.off + argAlignBytes - 1) &^ (argAlignBytes - 1)
	if aligned+n > len(s.buf) {
		panic(fmt.Sprintf("arena.Scratch: out of memory (%d + %d > %d)", aligned, n, len(s.buf)))
	}
	out := s.buf[aligned : aligned+n]
	clear(out)
	s.off = aligned + n
	return out
}

const (
	minScratchSize = 512
	maxScratchSize = 4 * 1024 * 1024 // 4 MiB
)

// ScratchPools manages power-of-2 pools of Scratch arenas.
type ScratchPools struct {
	pools    []*pool.Pool[Scratch, *Scratch]
	minShift int
	maxShift int
}

var defaultScratchPools = newScratchPools()

func newScratchPools() *ScratchPools {
	minShift := bits.TrailingZeros(uint(minScratchSize))
	maxShift := bits.TrailingZeros(uint(maxScratchSize))
	numPools := maxShift - minShift + 1

	sp := &ScratchPools{
		pools:    make([]*pool.Pool[Scratch, *Scratch], numPools),
		minShift: minShift,
		maxShift: maxShift,
	}
	for i := range numPools {
		size := 1 << (i + minShift)
		idx := i
		sp.pools[i] = pool.New[Scratch, *Scratch](func() *Scratch {
			return &Scratch{
				buf:       make([]byte, size),
				poolIndex: idx,
			}
		})
	}
	return sp
}

// GetScratch acquires a Scratch arena of at least minBytes bytes.
func GetScratch(minBytes int) *Scratch {
	if minBytes <= minScratchSize {
		minBytes = minScratchSize
	}
	shift := bits.Len(uint(minBytes - 1))
	if shift < defaultScratchPools.minShift {
		shift = defaultScratchPools.minShift
	}
	if shift > defaultScratchPools.maxShift {
		return &Scratch{buf: make([]byte, minBytes), poolIndex: -1}
	}
	s := defaultScratchPools.pools[shift-defaultScratchPools.minShift].Get()
	s.Reset()
	return s
}

// PutScratch returns a Scratch arena to the pool.
func PutScratch(s *Scratch) {
	if s == nil || s.poolIndex < 0 || s.poolIndex >= len(defaultScratchPools.pools) {
		return
	}
	s.Reset()
	defaultScratchPools.pools[s.poolIndex].Put(s)
}
