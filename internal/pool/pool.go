// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package pool implements a lock-free per-P object pool modeled after go-xla/internal/pool,
// providing very low-latency object reuse for hot-path CUDA Driver API / cuBLAS calls.
package pool

import "unsafe"

const (
	cacheLineSize = 64
	maxProcs      = 4096
)

// Linkable defines the intrusive singly-linked list interface for pooled objects.
type Linkable[T any] interface {
	Next() T
	SetNext(T)
}

type poolHead[E any, P interface {
	*E
	Linkable[P]
}] struct {
	head P
	raceMutex
	_ [48]byte
}

// Pool is a lock-free per-P object pool whose items persist across GC cycles (unlike sync.Pool).
type Pool[E any, P interface {
	*E
	Linkable[P]
}] struct {
	heads []poolHead[E, P]
	New   func() P
}

// New creates a new per-P Pool with the given constructor function.
func New[E any, P interface {
	*E
	Linkable[P]
}](newFunc func() P) *Pool[E, P] {
	var h poolHead[E, P]
	if unsafe.Sizeof(h) != cacheLineSize {
		panic("internal/pool: poolHead size is not 64 bytes")
	}
	return &Pool[E, P]{
		heads: make([]poolHead[E, P], maxProcs),
		New:   newFunc,
	}
}

// Get retrieves an object from the current P's free list or allocates one via New.
func (p *Pool[E, P]) Get() P {
	pid := runtime_procPin()
	if pid >= len(p.heads) {
		runtime_procUnpin()
		panic("internal/pool: GOMAXPROCS exceeds supported limit")
	}

	h := &p.heads[pid]
	h.lock()
	node := h.head
	if node != nil {
		h.head = node.Next()
		var zero P
		node.SetNext(zero)
	}
	h.unlock()
	runtime_procUnpin()

	if node == nil && p.New != nil {
		node = p.New()
	}
	return node
}

// Put returns an object to the current P's free list.
func (p *Pool[E, P]) Put(node P) {
	if node == nil {
		return
	}
	pid := runtime_procPin()
	if pid >= len(p.heads) {
		runtime_procUnpin()
		panic("internal/pool: GOMAXPROCS exceeds supported limit")
	}

	h := &p.heads[pid]
	h.lock()
	node.SetNext(h.head)
	h.head = node
	h.unlock()
	runtime_procUnpin()
}
