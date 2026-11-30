// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package arena_test

import (
	"testing"
	"unsafe"

	"github.com/gomlx/compute-cuda/internal/arena"
)

func TestKernelArgsLayoutAndReuse(t *testing.T) {
	ka := arena.GetKernelArgs()
	defer arena.PutKernelArgs(ka)

	ka.PushUint64(0x1122334455667788)
	ka.PushUint32(42)
	ka.PushFloat32(3.5)
	ka.PushInt64(-99)

	type sampleStruct struct {
		A uint32
		B uint32
	}
	arena.PushValue(ka, sampleStruct{A: 7, B: 13})

	if ka.Count() != 5 {
		t.Fatalf("Count() = %d, want 5", ka.Count())
	}

	ptrs := unsafe.Slice((*unsafe.Pointer)(ka.ParamsPtr()), ka.Count())
	if got := *(*uint64)(ptrs[0]); got != 0x1122334455667788 {
		t.Errorf("arg[0] = 0x%x, want 0x1122334455667788", got)
	}
	if got := *(*uint32)(ptrs[1]); got != 42 {
		t.Errorf("arg[1] = %d, want 42", got)
	}
	if got := *(*float32)(ptrs[2]); got != 3.5 {
		t.Errorf("arg[2] = %v, want 3.5", got)
	}
	if got := *(*int64)(ptrs[3]); got != -99 {
		t.Errorf("arg[3] = %d, want -99", got)
	}
	if got := *(*sampleStruct)(ptrs[4]); got != (sampleStruct{A: 7, B: 13}) {
		t.Errorf("arg[4] = %+v, want {A:7 B:13}", got)
	}
}

func TestScratchArena(t *testing.T) {
	s := arena.GetScratch(1024)
	defer arena.PutScratch(s)

	b1 := s.Alloc(10)
	b2 := s.Alloc(24)
	if len(b1) != 10 || len(b2) != 24 {
		t.Fatalf("unexpected slice lengths %d, %d", len(b1), len(b2))
	}
	if uintptr(unsafe.Pointer(&b2[0]))%8 != 0 {
		t.Errorf("expected 8-byte alignment for b2")
	}
}

func BenchmarkKernelArgsZeroAlloc(b *testing.B) {
	b.ReportAllocs()
	for b.Loop() {
		ka := arena.GetKernelArgs()
		ka.PushUint64(0x1000)
		ka.PushUint64(0x2000)
		ka.PushUint64(0x3000)
		ka.PushUint64(1024)
		_ = ka.ParamsPtr()
		arena.PutKernelArgs(ka)
	}
}
