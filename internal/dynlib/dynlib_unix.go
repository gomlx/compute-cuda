// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build unix

package dynlib

import "github.com/ebitengine/purego"

func openLibrary(path string) (uintptr, error) {
	return purego.Dlopen(path, purego.RTLD_NOW|purego.RTLD_LOCAL)
}

func lookupSymbol(handle uintptr, name string) (uintptr, error) {
	return purego.Dlsym(handle, name)
}

func registerFunc(fnPtr any, addr uintptr) {
	purego.RegisterFunc(fnPtr, addr)
}

func closeLibrary(handle uintptr) error {
	return purego.Dlclose(handle)
}
