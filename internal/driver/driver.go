// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package driver

import (
	"fmt"
	"os"
	"runtime"
	"sync"
	"unsafe"

	"github.com/gomlx/compute-cuda/internal/dynlib"
	"github.com/pkg/errors"
)

// API holds dynamically bound CUDA Driver API function pointers.
type API struct {
	lib           *dynlib.Library
	driverVersion int

	cuInit                  func(flags uint32) Result
	cuDriverGetVersion      func(version *int32) Result
	cuGetErrorName          func(code Result, pStr **byte) Result
	cuGetErrorString        func(code Result, pStr **byte) Result
	cuDeviceGetCount        func(count *int32) Result
	cuDeviceGet             func(device *Device, ordinal int32) Result
	cuDeviceGetName         func(name *byte, length int32, dev Device) Result
	cuDeviceTotalMem        func(bytes *uintptr, dev Device) Result
	cuDeviceGetAttribute    func(pi *int32, attrib DeviceAttribute, dev Device) Result
	cuDevicePrimaryCtxRetain  func(pctx *Context, dev Device) Result
	cuDevicePrimaryCtxRelease func(dev Device) Result
	cuCtxSetCurrent         func(ctx Context) Result
	cuCtxGetCurrent         func(pctx *Context) Result
	cuCtxSynchronize        func() Result
	cuStreamCreate          func(phStream *Stream, flags StreamFlags) Result
	cuStreamSynchronize     func(hStream Stream) Result
	cuStreamDestroy         func(hStream Stream) Result
	cuEventCreate           func(phEvent *Event, flags EventFlags) Result
	cuEventRecord           func(hEvent Event, hStream Stream) Result
	cuStreamWaitEvent       func(hStream Stream, hEvent Event, flags uint32) Result
	cuEventSynchronize      func(hEvent Event) Result
	cuEventDestroy          func(hEvent Event) Result
	cuEventElapsedTime      func(pMilliseconds *float32, hStart, hEnd Event) Result

	// Memory API symbols (bound in bindMemorySymbols).
	cuMemAlloc        func(dptr *DevicePtr, byteSize uintptr) Result
	cuMemFree         func(dptr DevicePtr) Result
	cuMemGetInfo      func(free, total *uintptr) Result
	cuMemcpyHtoD      func(dst DevicePtr, src unsafe.Pointer, byteSize uintptr) Result
	cuMemcpyDtoH      func(dst unsafe.Pointer, src DevicePtr, byteSize uintptr) Result
	cuMemcpyDtoD      func(dst, src DevicePtr, byteSize uintptr) Result
	cuMemcpyHtoDAsync func(dst DevicePtr, src unsafe.Pointer, byteSize uintptr, s Stream) Result
	cuMemcpyDtoHAsync func(dst unsafe.Pointer, src DevicePtr, byteSize uintptr, s Stream) Result
	cuMemcpyDtoDAsync func(dst, src DevicePtr, byteSize uintptr, s Stream) Result
	cuMemsetD8        func(dst DevicePtr, uc byte, count uintptr) Result
	cuMemsetD8Async   func(dst DevicePtr, uc byte, count uintptr, s Stream) Result
	cuMemHostAlloc    func(pp *unsafe.Pointer, byteSize uintptr, flags uint32) Result
	cuMemFreeHost     func(p unsafe.Pointer) Result
	cuMemAllocAsync           func(dptr *DevicePtr, byteSize uintptr, s Stream) Result
	cuMemFreeAsync            func(dptr DevicePtr, s Stream) Result
	cuDeviceGetDefaultMemPool func(pool *MemPool, dev Device) Result
	cuMemPoolSetAttribute     func(pool MemPool, attr MemPoolAttr, value unsafe.Pointer) Result
	cuMemPoolTrimTo           func(pool MemPool, minBytesToKeep uintptr) Result

	// Module and kernel launch symbols (bound in bindModuleSymbols).
	cuModuleLoadData    func(mod *Module, image unsafe.Pointer) Result
	cuModuleLoadDataEx  func(mod *Module, image unsafe.Pointer, numOptions uint32, options, optionValues unsafe.Pointer) Result
	cuModuleUnload      func(mod Module) Result
	cuModuleGetFunction func(fn *Function, mod Module, name *byte) Result
	cuLaunchKernel      func(
		fn Function,
		gridX, gridY, gridZ uint32,
		blockX, blockY, blockZ uint32,
		sharedMemBytes uint32,
		stream Stream,
		kernelParams unsafe.Pointer,
		extra unsafe.Pointer,
	) Result

	// CUDA Graph symbols (bound optionally in bindGraphSymbols).
	hasGraphAPI                 bool
	cuStreamBeginCapture        func(stream Stream, mode StreamCaptureMode) Result
	cuStreamEndCapture          func(stream Stream, graph *Graph) Result
	cuStreamIsCapturing         func(stream Stream, status *StreamCaptureStatus) Result
	cuGraphInstantiateWithFlags func(graphExec *GraphExec, graph Graph, flags uint64) Result
	cuGraphExecUpdate           func(graphExec GraphExec, graph Graph, resultInfo *GraphExecUpdateResultInfo) Result
	cuGraphLaunch               func(graphExec GraphExec, stream Stream) Result
	cuGraphDestroy              func(graph Graph) Result
	cuGraphExecDestroy          func(graphExec GraphExec) Result
}

var (
	loadOnce  sync.Once
	loadedAPI *API
	loadErr   error
)

func driverSearchConfig() dynlib.SearchConfig {
	if runtime.GOOS == "windows" {
		return dynlib.SearchConfig{
			DisplayName:     "CUDA driver library",
			LibNames:        []string{"nvcuda.dll"},
			OverrideEnvVars: []string{"GOMLX_CUDA_LIB_DIR"},
			LinkerEnvVars:   []string{"PATH"},
			RootEnvVars:     []string{"CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"},
			RootSubdirs:     []string{"bin", `lib\x64`},
			Hint:            "Ensure an NVIDIA GPU and compatible NVIDIA driver are installed (verify with `nvidia-smi`), or set GOMLX_CUDA_LIB_DIR / PATH to the directory containing nvcuda.dll.",
		}
	}
	return dynlib.SearchConfig{
		DisplayName:     "CUDA driver library",
		LibNames:        []string{"libcuda.so.1", "libcuda.so"},
		OverrideEnvVars: []string{"GOMLX_CUDA_LIB_DIR"},
		LinkerEnvVars:   []string{"LD_LIBRARY_PATH"},
		RootEnvVars:     []string{"CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"},
		RootSubdirs:     []string{"lib64", "lib"},
		StandardDirs: []string{
			"/usr/lib/x86_64-linux-gnu",
			"/usr/lib/aarch64-linux-gnu",
			"/usr/lib/wsl/lib",
			"/usr/lib64",
			"/usr/lib",
			"/usr/local/nvidia/lib64",
			"/usr/local/nvidia/lib",
		},
		Hint: "Ensure an NVIDIA GPU and compatible NVIDIA driver are installed (verify with `nvidia-smi`), or set GOMLX_CUDA_LIB_DIR or LD_LIBRARY_PATH to the directory containing libcuda.so.1.",
	}
}

func formatCUDAVisibleDevices() string {
	if val, ok := os.LookupEnv("CUDA_VISIBLE_DEVICES"); ok {
		return fmt.Sprintf("%q", val)
	}
	return "(not set)"
}

// Load lazily opens the CUDA Driver library, binds core Driver API symbols, and calls cuInit(0).
// Subsequent calls return the cached *API instance.
func Load() (*API, error) {
	loadOnce.Do(func() {
		loadedAPI, loadErr = loadInternal()
	})
	return loadedAPI, loadErr
}

func loadInternal() (*API, error) {
	lib, err := dynlib.OpenWithSearch(driverSearchConfig())
	if err != nil {
		return nil, errors.Wrapf(ErrDriverUnavailable, "%v", err)
	}

	api := &API{lib: lib}
	if err := api.bindCoreSymbols(); err != nil {
		_ = lib.Close()
		return nil, errors.Wrap(err, "binding CUDA driver symbols")
	}
	if err := api.bindMemorySymbols(); err != nil {
		_ = lib.Close()
		return nil, errors.Wrap(err, "binding CUDA memory symbols")
	}
	if err := api.bindModuleSymbols(); err != nil {
		_ = lib.Close()
		return nil, errors.Wrap(err, "binding CUDA module/launch symbols")
	}
	api.bindGraphSymbols()

	if res := api.cuInit(0); res != Success {
		resErr := api.resultErr("cuInit", res)
		switch res {
		case ErrorNoDevice:
			return nil, errors.Wrapf(ErrDriverUnavailable,
				"no CUDA-capable GPU detected during cuInit (loaded %q; CUDA_VISIBLE_DEVICES=%s): %v. "+
					"Verify that an NVIDIA GPU is present and accessible with `nvidia-smi`, and check CUDA_VISIBLE_DEVICES",
				lib.Path(), formatCUDAVisibleDevices(), resErr)
		case ErrorInsufficientDriver:
			return nil, errors.Wrapf(ErrDriverUnavailable,
				"installed NVIDIA driver is insufficient for this CUDA runtime (loaded %q): %v. "+
					"Update the NVIDIA GPU driver and verify with `nvidia-smi`",
				lib.Path(), resErr)
		default:
			return nil, resErr
		}
	}

	var ver int32
	if res := api.cuDriverGetVersion(&ver); res != Success {
		return nil, api.resultErr("cuDriverGetVersion", res)
	}
	api.driverVersion = int(ver)
	return api, nil
}

func (a *API) bindCoreSymbols() error {
	// Always bind explicit _v2 symbols where NVIDIA maintains legacy 32-bit v1 exports.
	required := []struct {
		fnPtr any
		names []string
	}{
		{&a.cuInit, []string{"cuInit"}},
		{&a.cuDriverGetVersion, []string{"cuDriverGetVersion"}},
		{&a.cuGetErrorName, []string{"cuGetErrorName"}},
		{&a.cuGetErrorString, []string{"cuGetErrorString"}},
		{&a.cuDeviceGetCount, []string{"cuDeviceGetCount"}},
		{&a.cuDeviceGet, []string{"cuDeviceGet"}},
		{&a.cuDeviceGetName, []string{"cuDeviceGetName"}},
		{&a.cuDeviceTotalMem, []string{"cuDeviceTotalMem_v2"}},
		{&a.cuDeviceGetAttribute, []string{"cuDeviceGetAttribute"}},
		{&a.cuDevicePrimaryCtxRetain, []string{"cuDevicePrimaryCtxRetain"}},
		{&a.cuDevicePrimaryCtxRelease, []string{"cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease"}},
		{&a.cuCtxSetCurrent, []string{"cuCtxSetCurrent"}},
		{&a.cuCtxGetCurrent, []string{"cuCtxGetCurrent"}},
		{&a.cuCtxSynchronize, []string{"cuCtxSynchronize"}},
		{&a.cuStreamCreate, []string{"cuStreamCreate"}},
		{&a.cuStreamSynchronize, []string{"cuStreamSynchronize"}},
		{&a.cuStreamDestroy, []string{"cuStreamDestroy_v2"}},
		{&a.cuEventCreate, []string{"cuEventCreate"}},
		{&a.cuEventRecord, []string{"cuEventRecord"}},
		{&a.cuStreamWaitEvent, []string{"cuStreamWaitEvent"}},
		{&a.cuEventSynchronize, []string{"cuEventSynchronize"}},
		{&a.cuEventDestroy, []string{"cuEventDestroy_v2"}},
		{&a.cuEventElapsedTime, []string{"cuEventElapsedTime_v2", "cuEventElapsedTime"}},
	}

	for _, sym := range required {
		if _, err := a.lib.RegisterFuncFallback(sym.fnPtr, sym.names...); err != nil {
			return err
		}
	}
	return nil
}

func (a *API) resultErr(op string, code Result) error {
	if code == Success {
		return nil
	}
	var namePtr, descPtr *byte
	var name, desc string
	if a.cuGetErrorName != nil && a.cuGetErrorName(code, &namePtr) == Success {
		name = cStringToGo(namePtr)
	}
	if a.cuGetErrorString != nil && a.cuGetErrorString(code, &descPtr) == Success {
		desc = cStringToGo(descPtr)
	}
	return errors.WithStack(&CUDAError{
		Op:          op,
		Code:        code,
		Name:        name,
		Description: desc,
	})
}

func cStringToGo(ptr *byte) string {
	if ptr == nil {
		return ""
	}
	base := unsafe.Pointer(ptr)
	var n uintptr
	const maxLen = 4096
	for n < maxLen {
		if *(*byte)(unsafe.Add(base, n)) == 0 {
			break
		}
		n++
	}
	return string(unsafe.Slice(ptr, n))
}

// LibraryPath returns the dynamic library name/path that was opened (e.g., "libcuda.so.1").
func (a *API) LibraryPath() string {
	return a.lib.Path()
}

// DriverVersion returns the raw CUDA driver version integer (e.g., 13030 for CUDA 13.3).
func (a *API) DriverVersion() int {
	return a.driverVersion
}

// DriverVersionString returns the formatted CUDA driver version (e.g., "13.3").
func (a *API) DriverVersionString() string {
	major := a.driverVersion / 1000
	minor := (a.driverVersion % 1000) / 10
	return fmt.Sprintf("%d.%d", major, minor)
}

// DeviceCount returns the number of CUDA-capable devices.
func (a *API) DeviceCount() (int, error) {
	var count int32
	if res := a.cuDeviceGetCount(&count); res != Success {
		return 0, a.resultErr("cuDeviceGetCount", res)
	}
	return int(count), nil
}

// DeviceGet returns the CUdevice handle for the given ordinal.
func (a *API) DeviceGet(ordinal int) (Device, error) {
	var dev Device
	if res := a.cuDeviceGet(&dev, int32(ordinal)); res != Success {
		return 0, a.resultErr("cuDeviceGet", res)
	}
	return dev, nil
}

// DeviceAttribute queries a single CUdevice_attribute integer value.
func (a *API) DeviceAttribute(dev Device, attr DeviceAttribute) (int, error) {
	var val int32
	if res := a.cuDeviceGetAttribute(&val, attr, dev); res != Success {
		return 0, a.resultErr("cuDeviceGetAttribute", res)
	}
	return int(val), nil
}

// QueryDeviceInfo returns hardware properties for the specified device ordinal.
func (a *API) QueryDeviceInfo(ordinal int) (DeviceInfo, error) {
	dev, err := a.DeviceGet(ordinal)
	if err != nil {
		return DeviceInfo{}, err
	}

	nameBuf := make([]byte, 256)
	if res := a.cuDeviceGetName(&nameBuf[0], int32(len(nameBuf)), dev); res != Success {
		return DeviceInfo{}, a.resultErr("cuDeviceGetName", res)
	}
	name := cStringToGo(&nameBuf[0])

	var totalMem uintptr
	if res := a.cuDeviceTotalMem(&totalMem, dev); res != Success {
		return DeviceInfo{}, a.resultErr("cuDeviceTotalMem_v2", res)
	}

	info := DeviceInfo{
		Ordinal:       ordinal,
		Handle:        dev,
		Name:          name,
		TotalMemBytes: uint64(totalMem),
	}

	readAttr := func(attr DeviceAttribute) (int, error) {
		return a.DeviceAttribute(dev, attr)
	}
	if info.ComputeMajor, err = readAttr(AttrComputeCapabilityMajor); err != nil {
		return DeviceInfo{}, err
	}
	if info.ComputeMinor, err = readAttr(AttrComputeCapabilityMinor); err != nil {
		return DeviceInfo{}, err
	}
	if info.MultiprocessorCount, err = readAttr(AttrMultiprocessorCount); err != nil {
		return DeviceInfo{}, err
	}
	if info.MaxThreadsPerBlock, err = readAttr(AttrMaxThreadsPerBlock); err != nil {
		return DeviceInfo{}, err
	}
	if info.MaxSharedMemPerBlock, err = readAttr(AttrMaxSharedMemoryPerBlock); err != nil {
		return DeviceInfo{}, err
	}
	if info.WarpSize, err = readAttr(AttrWarpSize); err != nil {
		return DeviceInfo{}, err
	}
	if v, err := readAttr(AttrUnifiedAddressing); err == nil {
		info.UnifiedAddressing = v != 0
	}
	if v, err := readAttr(AttrMemoryPoolsSupported); err == nil {
		info.MemoryPoolsSupported = v != 0
	}

	return info, nil
}

// PrimaryCtxRetain retains the primary context on dev.
func (a *API) PrimaryCtxRetain(dev Device) (Context, error) {
	var ctx Context
	if res := a.cuDevicePrimaryCtxRetain(&ctx, dev); res != Success {
		return 0, a.resultErr("cuDevicePrimaryCtxRetain", res)
	}
	return ctx, nil
}

// PrimaryCtxRelease releases the primary context on dev.
func (a *API) PrimaryCtxRelease(dev Device) error {
	return a.resultErr("cuDevicePrimaryCtxRelease_v2", a.cuDevicePrimaryCtxRelease(dev))
}

// CtxSetCurrent binds ctx to the calling OS thread.
func (a *API) CtxSetCurrent(ctx Context) error {
	return a.resultErr("cuCtxSetCurrent", a.cuCtxSetCurrent(ctx))
}

// CtxGetCurrent returns the CUDA context currently bound to the calling OS thread.
func (a *API) CtxGetCurrent() (Context, error) {
	var ctx Context
	if res := a.cuCtxGetCurrent(&ctx); res != Success {
		return 0, a.resultErr("cuCtxGetCurrent", res)
	}
	return ctx, nil
}

// CtxSynchronize blocks until all work on the current context completes.
func (a *API) CtxSynchronize() error {
	return a.resultErr("cuCtxSynchronize", a.cuCtxSynchronize())
}

// StreamCreate creates a CUDA stream in the current context.
func (a *API) StreamCreate(flags StreamFlags) (Stream, error) {
	var s Stream
	if res := a.cuStreamCreate(&s, flags); res != Success {
		return 0, a.resultErr("cuStreamCreate", res)
	}
	return s, nil
}

// StreamSynchronize waits until all queued operations in stream have completed.
func (a *API) StreamSynchronize(s Stream) error {
	return a.resultErr("cuStreamSynchronize", a.cuStreamSynchronize(s))
}

// StreamDestroy destroys a CUDA stream.
func (a *API) StreamDestroy(s Stream) error {
	return a.resultErr("cuStreamDestroy_v2", a.cuStreamDestroy(s))
}

// EventCreate creates a CUDA event in the current context.
func (a *API) EventCreate(flags EventFlags) (Event, error) {
	var e Event
	if res := a.cuEventCreate(&e, flags); res != Success {
		return 0, a.resultErr("cuEventCreate", res)
	}
	return e, nil
}

// EventRecord records event in stream.
func (a *API) EventRecord(e Event, s Stream) error {
	return a.resultErr("cuEventRecord", a.cuEventRecord(e, s))
}

// StreamWaitEvent makes all future work submitted to s wait for e to complete.
func (a *API) StreamWaitEvent(s Stream, e Event) error {
	return a.resultErr("cuStreamWaitEvent", a.cuStreamWaitEvent(s, e, 0))
}

// EventSynchronize blocks until event completes.
func (a *API) EventSynchronize(e Event) error {
	return a.resultErr("cuEventSynchronize", a.cuEventSynchronize(e))
}

// EventDestroy destroys a CUDA event.
func (a *API) EventDestroy(e Event) error {
	return a.resultErr("cuEventDestroy_v2", a.cuEventDestroy(e))
}

// EventElapsedTime returns the elapsed time in milliseconds between start and end events.
func (a *API) EventElapsedTime(start, end Event) (float32, error) {
	var ms float32
	if res := a.cuEventElapsedTime(&ms, start, end); res != Success {
		return 0, a.resultErr("cuEventElapsedTime", res)
	}
	return ms, nil
}
