// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package driver

import (
	"runtime"
	"unsafe"

	"github.com/pkg/errors"
)

const (
	jitInfoLogBuffer          uint32 = 3
	jitInfoLogBufferSizeBytes uint32 = 4
	jitErrorLogBuffer         uint32 = 5
	jitErrorLogBufferSize     uint32 = 6
)

func (a *API) bindModuleSymbols() error {
	required := []struct {
		fnPtr any
		names []string
	}{
		{&a.cuModuleLoadData, []string{"cuModuleLoadData"}},
		{&a.cuModuleLoadDataEx, []string{"cuModuleLoadDataEx"}},
		{&a.cuModuleUnload, []string{"cuModuleUnload"}},
		{&a.cuModuleGetFunction, []string{"cuModuleGetFunction"}},
		{&a.cuLaunchKernel, []string{"cuLaunchKernel"}},
	}
	for _, sym := range required {
		if _, err := a.lib.RegisterFuncFallback(sym.fnPtr, sym.names...); err != nil {
			return err
		}
	}
	return nil
}

// ModuleLoadData loads a PTX string or cubin/fatbin binary into the current CUDA context.
// If loading fails, it retries with cuModuleLoadDataEx to capture detailed NVIDIA JIT error logs.
func (a *API) ModuleLoadData(image []byte) (Module, error) {
	if len(image) == 0 {
		return 0, errors.New("driver.ModuleLoadData: empty image")
	}
	// Ensure trailing NUL byte so PTX text images are safely NUL-terminated.
	if image[len(image)-1] != 0 {
		padded := make([]byte, len(image)+1)
		copy(padded, image)
		image = padded
	}

	var mod Module
	res := a.cuModuleLoadData(&mod, unsafe.Pointer(unsafe.SliceData(image)))
	runtime.KeepAlive(image)
	if res == Success {
		return mod, nil
	}

	// Retry via cuModuleLoadDataEx using pinned host memory for the JIT error log buffer
	// (avoids integer-to-unsafe.Pointer checkptr violations on Go heap memory).
	jitLog := a.captureJITErrorLog(image)
	baseErr := a.resultErr("cuModuleLoadData", res)
	if jitLog != "" {
		return 0, errors.Wrapf(baseErr, "PTX JIT error log:\n%s", jitLog)
	}
	return 0, baseErr
}

func (a *API) captureJITErrorLog(image []byte) string {
	const logCap = 8192
	hostMem, err := a.MemHostAlloc(logCap+64, MemHostAllocPortable)
	if err != nil || hostMem == nil {
		return ""
	}
	defer func() { _ = a.MemFreeHost(hostMem) }()

	// Layout in pinned C memory:
	//   [0..7]:    options [2]uint32
	//   [16..31]:  optionValues [2]uintptr
	//   [64..]:    errBuf [logCap]byte
	optsPtr := (*[2]uint32)(hostMem)
	valsPtr := (*[2]uintptr)(unsafe.Add(hostMem, 16))
	errBufPtr := unsafe.Add(hostMem, 64)
	errBuf := unsafe.Slice((*byte)(errBufPtr), logCap)
	clear(errBuf)

	optsPtr[0] = jitErrorLogBuffer
	optsPtr[1] = jitErrorLogBufferSize
	valsPtr[0] = uintptr(errBufPtr)
	valsPtr[1] = uintptr(logCap)

	var mod Module
	res := a.cuModuleLoadDataEx(&mod, unsafe.Pointer(unsafe.SliceData(image)), 2, unsafe.Pointer(optsPtr), unsafe.Pointer(valsPtr))
	runtime.KeepAlive(image)
	if res == Success && mod != 0 {
		_ = a.cuModuleUnload(mod)
	}
	return cStringToGo((*byte)(errBufPtr))
}

// ModuleUnload unloads a previously loaded CUDA module.
func (a *API) ModuleUnload(mod Module) error {
	if mod == 0 {
		return nil
	}
	return a.resultErr("cuModuleUnload", a.cuModuleUnload(mod))
}

// ModuleGetFunction retrieves a kernel function handle by symbol name from mod.
func (a *API) ModuleGetFunction(mod Module, name string) (Function, error) {
	if mod == 0 {
		return 0, errors.Errorf("driver.ModuleGetFunction(%q): nil module", name)
	}
	cname := make([]byte, len(name)+1)
	copy(cname, name)

	var fn Function
	res := a.cuModuleGetFunction(&fn, mod, &cname[0])
	runtime.KeepAlive(cname)
	if res != Success {
		return 0, errors.Wrapf(a.resultErr("cuModuleGetFunction", res), "kernel %q", name)
	}
	return fn, nil
}

// LaunchKernel launches a CUDA kernel function on stream with the given grid/block dimensions
// and kernelParams (void** pointer array, e.g., from arena.KernelArgs.ParamsPtr()).
func (a *API) LaunchKernel(
	fn Function,
	gridX, gridY, gridZ uint32,
	blockX, blockY, blockZ uint32,
	sharedMemBytes uint32,
	stream Stream,
	kernelParams unsafe.Pointer,
) error {
	if fn == 0 {
		return errors.New("driver.LaunchKernel: nil function")
	}
	res := a.cuLaunchKernel(
		fn,
		gridX, gridY, gridZ,
		blockX, blockY, blockZ,
		sharedMemBytes,
		stream,
		kernelParams,
		nil,
	)
	return a.resultErr("cuLaunchKernel", res)
}
