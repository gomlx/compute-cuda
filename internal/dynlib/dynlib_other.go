// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build !unix && !windows

package dynlib

import "github.com/pkg/errors"

func openLibrary(path string) (uintptr, error) {
	return 0, errors.Errorf("dynamic library loading is not supported on this platform")
}

func lookupSymbol(handle uintptr, name string) (uintptr, error) {
	return 0, errors.Errorf("dynamic symbol lookup is not supported on this platform")
}

func registerFunc(fnPtr any, addr uintptr) {
	panic("dynamic function registration is not supported on this platform")
}

func closeLibrary(handle uintptr) error {
	return nil
}
