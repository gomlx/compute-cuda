// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cublas

import (
	"runtime"
	"sync"
	"unsafe"

	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/dynlib"
	"github.com/pkg/errors"
)

// API holds dynamically bound cuBLAS library function pointers.
type API struct {
	lib *dynlib.Library

	cublasCreate               func(handle *Handle) Status
	cublasDestroy              func(handle Handle) Status
	cublasGetVersion           func(handle Handle, version *int32) Status
	cublasSetStream            func(handle Handle, stream driver.Stream) Status
	cublasSetMathMode          func(handle Handle, mode MathMode) Status
	cublasGetStatusName        func(status Status) *byte
	cublasGetStatusString      func(status Status) *byte
	cublasGemmEx               func(handle Handle, transa, transb Operation, m, n, k int32, alpha unsafe.Pointer, A driver.DevicePtr, Atype DataType, lda int32, B driver.DevicePtr, Btype DataType, ldb int32, beta unsafe.Pointer, C driver.DevicePtr, Ctype DataType, ldc int32, computeType ComputeType, algo GemmAlgo) Status
	cublasGemmStridedBatchedEx func(handle Handle, transa, transb Operation, m, n, k int32, alpha unsafe.Pointer, A driver.DevicePtr, Atype DataType, lda int32, strideA int64, B driver.DevicePtr, Btype DataType, ldb int32, strideB int64, beta unsafe.Pointer, C driver.DevicePtr, Ctype DataType, ldc int32, strideC int64, batchCount int32, computeType ComputeType, algo GemmAlgo) Status
}

var (
	loadOnce  sync.Once
	loadedAPI *API
	loadErr   error
)

func libraryCandidates() []string {
	switch runtime.GOOS {
	case "windows":
		return []string{"cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll"}
	default:
		return []string{"libcublas.so.13", "libcublas.so.12", "libcublas.so.11", "libcublas.so"}
	}
}

// Load lazily opens libcublas and binds required cuBLAS symbols.
func Load() (*API, error) {
	loadOnce.Do(func() {
		loadedAPI, loadErr = loadInternal()
	})
	return loadedAPI, loadErr
}

func loadInternal() (*API, error) {
	lib, err := dynlib.Open(libraryCandidates())
	if err != nil {
		return nil, errors.Wrapf(ErrUnavailable, "loading cuBLAS library: %v", err)
	}
	api := &API{lib: lib}
	required := []struct {
		fnPtr any
		names []string
	}{
		{&api.cublasCreate, []string{"cublasCreate_v2"}},
		{&api.cublasDestroy, []string{"cublasDestroy_v2"}},
		{&api.cublasGetVersion, []string{"cublasGetVersion_v2"}},
		{&api.cublasSetStream, []string{"cublasSetStream_v2"}},
		{&api.cublasSetMathMode, []string{"cublasSetMathMode"}},
		{&api.cublasGemmEx, []string{"cublasGemmEx"}},
		{&api.cublasGemmStridedBatchedEx, []string{"cublasGemmStridedBatchedEx"}},
	}
	for _, sym := range required {
		if _, err := lib.RegisterFuncFallback(sym.fnPtr, sym.names...); err != nil {
			_ = lib.Close()
			return nil, errors.Wrap(err, "binding cuBLAS symbols")
		}
	}
	// Optional diagnostic helpers (CUDA 11.4+).
	_, _ = lib.RegisterFuncFallback(&api.cublasGetStatusName, "cublasGetStatusName")
	_, _ = lib.RegisterFuncFallback(&api.cublasGetStatusString, "cublasGetStatusString")
	return api, nil
}

func (a *API) statusErr(op string, st Status) error {
	if st == StatusSuccess {
		return nil
	}
	var name, desc string
	if a.cublasGetStatusName != nil {
		name = cStringToGo(a.cublasGetStatusName(st))
	}
	if a.cublasGetStatusString != nil {
		desc = cStringToGo(a.cublasGetStatusString(st))
	}
	return errors.WithStack(&Error{
		Op:     op,
		Status: st,
		Name:   name,
		Desc:   desc,
	})
}

func cStringToGo(ptr *byte) string {
	if ptr == nil {
		return ""
	}
	base := unsafe.Pointer(ptr)
	var n uintptr
	const maxLen = 1024
	for n < maxLen {
		if *(*byte)(unsafe.Add(base, n)) == 0 {
			break
		}
		n++
	}
	return string(unsafe.Slice(ptr, n))
}

// LibraryPath returns the dynamic library path that was loaded.
func (a *API) LibraryPath() string {
	return a.lib.Path()
}

// Create creates a new cuBLAS handle bound to the current CUDA context.
func (a *API) Create() (Handle, error) {
	var h Handle
	if st := a.cublasCreate(&h); st != StatusSuccess {
		return 0, a.statusErr("cublasCreate_v2", st)
	}
	return h, nil
}

// Destroy destroys a cuBLAS handle.
func (a *API) Destroy(h Handle) error {
	if h == 0 {
		return nil
	}
	return a.statusErr("cublasDestroy_v2", a.cublasDestroy(h))
}

// Version returns the cuBLAS version integer (e.g., 130600 for 13.6.0).
func (a *API) Version(h Handle) (int, error) {
	var ver int32
	if st := a.cublasGetVersion(h, &ver); st != StatusSuccess {
		return 0, a.statusErr("cublasGetVersion_v2", st)
	}
	return int(ver), nil
}

// SetStream binds the cuBLAS handle to the given CUDA stream.
func (a *API) SetStream(h Handle, s driver.Stream) error {
	return a.statusErr("cublasSetStream_v2", a.cublasSetStream(h, s))
}

// SetMathMode sets the cuBLAS math mode on the handle.
func (a *API) SetMathMode(h Handle, mode MathMode) error {
	return a.statusErr("cublasSetMathMode", a.cublasSetMathMode(h, mode))
}

// GemmEx executes C = alpha * op(A) * op(B) + beta * C in column-major layout.
func (a *API) GemmEx(
	h Handle,
	transa, transb Operation,
	m, n, k int32,
	alpha unsafe.Pointer,
	A driver.DevicePtr, Atype DataType, lda int32,
	B driver.DevicePtr, Btype DataType, ldb int32,
	beta unsafe.Pointer,
	C driver.DevicePtr, Ctype DataType, ldc int32,
	computeType ComputeType,
	algo GemmAlgo,
) error {
	st := a.cublasGemmEx(
		h, transa, transb,
		m, n, k,
		alpha,
		A, Atype, lda,
		B, Btype, ldb,
		beta,
		C, Ctype, ldc,
		computeType, algo,
	)
	return a.statusErr("cublasGemmEx", st)
}

// GemmStridedBatchedEx executes a strided batch of GEMMs in column-major layout.
func (a *API) GemmStridedBatchedEx(
	h Handle,
	transa, transb Operation,
	m, n, k int32,
	alpha unsafe.Pointer,
	A driver.DevicePtr, Atype DataType, lda int32, strideA int64,
	B driver.DevicePtr, Btype DataType, ldb int32, strideB int64,
	beta unsafe.Pointer,
	C driver.DevicePtr, Ctype DataType, ldc int32, strideC int64,
	batchCount int32,
	computeType ComputeType,
	algo GemmAlgo,
) error {
	st := a.cublasGemmStridedBatchedEx(
		h, transa, transb,
		m, n, k,
		alpha,
		A, Atype, lda, strideA,
		B, Btype, ldb, strideB,
		beta,
		C, Ctype, ldc, strideC,
		batchCount,
		computeType, algo,
	)
	return a.statusErr("cublasGemmStridedBatchedEx", st)
}
