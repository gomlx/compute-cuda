// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package dynlib_test

import (
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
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

func TestOpenWithSearchDiagnostics(t *testing.T) {
	t.Setenv("GOMLX_TEST_CUDA_DIR", "/tmp/nonexistent_gomlx_override_dir")
	t.Setenv("GOMLX_TEST_CUDA_ROOT", "/tmp/nonexistent_gomlx_cuda_root")
	t.Setenv("GOMLX_TEST_UNSET_ENV", "")

	_, err := dynlib.OpenWithSearch(dynlib.SearchConfig{
		DisplayName:     "test CUDA library",
		LibNames:        []string{"libnonexistent_gomlx_1.so", "libnonexistent_gomlx_2.so"},
		OverrideEnvVars: []string{"GOMLX_TEST_CUDA_DIR"},
		LinkerEnvVars:   []string{"LD_LIBRARY_PATH"},
		RootEnvVars:     []string{"GOMLX_TEST_CUDA_ROOT", "GOMLX_TEST_UNSET_ENV"},
		RootSubdirs:     []string{"lib64"},
		StandardDirs:    []string{"/usr/local/nonexistent_gomlx_cuda/lib64"},
		Hint:            "Install the test CUDA package.",
	})
	if err == nil {
		t.Fatalf("expected error, got nil")
	}
	if !errors.Is(err, dynlib.ErrLibraryNotFound) {
		t.Errorf("expected ErrLibraryNotFound, got: %v", err)
	}
	msg := err.Error()
	for _, want := range []string{
		"could not find test CUDA library",
		"libnonexistent_gomlx_1.so, libnonexistent_gomlx_2.so",
		`GOMLX_TEST_CUDA_DIR="/tmp/nonexistent_gomlx_override_dir"`,
		`GOMLX_TEST_CUDA_ROOT="/tmp/nonexistent_gomlx_cuda_root"`,
		"GOMLX_TEST_UNSET_ENV: (not set)",
		"LD_LIBRARY_PATH",
		"/tmp/nonexistent_gomlx_cuda_root/lib64",
		"/usr/local/nonexistent_gomlx_cuda/lib64",
		"Hint: Install the test CUDA package.",
	} {
		if !strings.Contains(msg, want) {
			t.Errorf("error message missing %q:\n%s", want, msg)
		}
	}
	t.Logf("Formatted missing-library error:\n%s", msg)
}

func TestOpenWithSearchFindsInRootEnv(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skipf("symlink libc search test targets linux, got %s", runtime.GOOS)
	}
	// Locate system libc.so.6 so we can symlink it under a custom name inside a temp CUDA_ROOT/lib64.
	var libcPath string
	for _, p := range []string{"/lib/x86_64-linux-gnu/libc.so.6", "/usr/lib/x86_64-linux-gnu/libc.so.6", "/lib64/libc.so.6", "/usr/lib64/libc.so.6", "/lib/aarch64-linux-gnu/libc.so.6"} {
		if _, err := os.Stat(p); err == nil {
			libcPath = p
			break
		}
	}
	if libcPath == "" {
		t.Skip("could not locate libc.so.6 for search test")
	}

	tmpRoot := t.TempDir()
	libDir := filepath.Join(tmpRoot, "lib64")
	if err := os.MkdirAll(libDir, 0o755); err != nil {
		t.Fatalf("MkdirAll failed: %v", err)
	}
	const fakeName = "libgomlx_search_test_alias.so.1"
	linkPath := filepath.Join(libDir, fakeName)
	if err := os.Symlink(libcPath, linkPath); err != nil {
		t.Fatalf("Symlink failed: %v", err)
	}

	t.Setenv("GOMLX_TEST_CUDA_ROOT", tmpRoot)
	lib, err := dynlib.OpenWithSearch(dynlib.SearchConfig{
		DisplayName: "test alias library",
		LibNames:    []string{fakeName},
		RootEnvVars: []string{"GOMLX_TEST_CUDA_ROOT"},
		RootSubdirs: []string{"lib64"},
	})
	if err != nil {
		t.Fatalf("OpenWithSearch failed: %+v", err)
	}
	defer func() { _ = lib.Close() }()
	if lib.Path() != linkPath {
		t.Errorf("lib.Path() = %q, want %q", lib.Path(), linkPath)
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
