// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package dynlib_test

import (
	"errors"
	"runtime"
	"testing"

	"github.com/gomlx/compute-cuda/internal/dynlib"
)

func TestOpenMissingLibrary(t *testing.T) {
	_, err := dynlib.Open([]string{"libnonexistent_gomlx_cuda_test_12345.so"})
	if err == nil {
		t.Fatalf("expected error opening nonexistent library, got nil")
	}
	if !errors.Is(err, dynlib.ErrLibraryNotFound) {
		t.Errorf("expected ErrLibraryNotFound, got: %v", err)
	}
}

func TestOpenAndCallSystemSymbol(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skipf("system libc smoke test targets linux, got %s", runtime.GOOS)
	}

	lib, err := dynlib.Open([]string{"libc.so.6"})
	if err != nil {
		t.Fatalf("dynlib.Open(libc.so.6) failed: %+v", err)
	}
	defer func() {
		if err := lib.Close(); err != nil {
			t.Errorf("lib.Close() failed: %+v", err)
		}
	}()

	var getpid func() int32
	if err := lib.RegisterFunc(&getpid, "getpid"); err != nil {
		t.Fatalf("RegisterFunc(getpid) failed: %+v", err)
	}
	if pid := getpid(); pid <= 0 {
		t.Errorf("getpid() = %d, want > 0", pid)
	}

	var dummy func() int32
	if err := lib.RegisterFunc(&dummy, "gomlx_definitely_missing_symbol_xyz"); err == nil {
		t.Errorf("expected error for missing symbol, got nil")
	}

	name, err := lib.RegisterFuncFallback(&getpid, "gomlx_missing_sym", "getpid")
	if err != nil {
		t.Fatalf("RegisterFuncFallback failed: %+v", err)
	}
	if name != "getpid" {
		t.Errorf("RegisterFuncFallback matched %q, want %q", name, "getpid")
	}
}
