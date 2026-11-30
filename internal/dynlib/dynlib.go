// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package dynlib isolates all Pure-Go dynamic shared library loading (currently backed by
// github.com/ebitengine/purego) behind a minimal internal API.
//
// Keeping purego confined to this package allows compute-cuda to migrate to a future Go
// standard library FFI / dynamic-loading mechanism by replacing only internal/dynlib.
package dynlib

import (
	stderrors "errors"
	"strings"

	"github.com/pkg/errors"
)

// ErrLibraryNotFound is returned when none of the candidate shared libraries could be opened.
var ErrLibraryNotFound = stderrors.New("shared library not found")

// Library represents a dynamically opened shared library (.so / .dll).
type Library struct {
	path   string
	handle uintptr
}

// Open attempts to open the first available shared library from candidates.
// If none can be opened, it returns an error wrapping ErrLibraryNotFound with details from each attempt.
func Open(candidates []string) (*Library, error) {
	if len(candidates) == 0 {
		return nil, errors.Wrap(ErrLibraryNotFound, "dynlib.Open: no library candidates provided")
	}
	var errs []string
	for _, candidate := range candidates {
		handle, err := openLibrary(candidate)
		if err == nil {
			return &Library{
				path:   candidate,
				handle: handle,
			}, nil
		}
		errs = append(errs, candidate+": "+err.Error())
	}
	return nil, errors.Wrapf(ErrLibraryNotFound, "dynlib.Open failed for [%s]", strings.Join(errs, "; "))
}

// Path returns the library name or path that succeeded in Open.
func (l *Library) Path() string {
	if l == nil {
		return ""
	}
	return l.path
}

// Handle returns the underlying OS library handle.
func (l *Library) Handle() uintptr {
	if l == nil {
		return 0
	}
	return l.handle
}

// Sym resolves a symbol address by name in the loaded library.
func (l *Library) Sym(name string) (uintptr, error) {
	if l == nil || l.handle == 0 {
		return 0, errors.Errorf("dynlib.Sym(%q): library is not open", name)
	}
	addr, err := lookupSymbol(l.handle, name)
	if err != nil {
		return 0, errors.Wrapf(err, "dynlib.Sym(%q) in %q", name, l.path)
	}
	return addr, nil
}

// RegisterFunc resolves symbol name and binds it to the Go function variable pointed to by fnPtr.
// Unlike purego.RegisterLibFunc, missing symbols return an error rather than panicking.
func (l *Library) RegisterFunc(fnPtr any, name string) error {
	addr, err := l.Sym(name)
	if err != nil {
		return err
	}
	registerFunc(fnPtr, addr)
	return nil
}

// RegisterFuncFallback tries each symbol name in order and binds the first one found to fnPtr.
// This is useful for versioned ABI symbols such as CUDA's *_v2 suffixes across driver versions.
func (l *Library) RegisterFuncFallback(fnPtr any, names ...string) (string, error) {
	var lastErr error
	for _, name := range names {
		addr, err := l.Sym(name)
		if err == nil {
			registerFunc(fnPtr, addr)
			return name, nil
		}
		lastErr = err
	}
	return "", errors.Wrapf(lastErr, "dynlib.RegisterFuncFallback(%v) in %q", names, l.path)
}

// Close closes the underlying shared library handle. Safe to call multiple times.
func (l *Library) Close() error {
	if l == nil || l.handle == 0 {
		return nil
	}
	handle := l.handle
	l.handle = 0
	return closeLibrary(handle)
}
