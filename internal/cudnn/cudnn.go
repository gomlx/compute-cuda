// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package cudnn provides an optional Pure-Go (CGO_ENABLED=0) binding to NVIDIA's
// cuDNN shared library (libcudnn.so.9 / libcudnn.so.8 / cudnn64_9.dll) loaded
// dynamically via internal/dynlib.
//
// If cuDNN is not installed on the system, Load returns ErrUnavailable and the
// CUDA backend seamlessly falls back to its built-in im2col + cuBLASLt / PTX
// convolution kernels.
package cudnn

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"unsafe"

	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/dynlib"
	"github.com/pkg/errors"
)

// ErrUnavailable is returned when libcudnn cannot be located or loaded.
var ErrUnavailable = errors.New("cuDNN library unavailable")

// Opaque cuDNN handles and descriptors.
type (
	Handle         uintptr
	TensorDesc     uintptr
	FilterDesc     uintptr
	ConvDesc       uintptr
	ActivationDesc uintptr
)

// Status represents cudnnStatus_t.
type Status int32

const StatusSuccess Status = 0

// DataType represents cudnnDataType_t.
type DataType int32

const (
	DataFloat    DataType = 0
	DataDouble   DataType = 1
	DataHalf     DataType = 2
	DataBFloat16 DataType = 9
)

// TensorFormat represents cudnnTensorFormat_t.
type TensorFormat int32

const (
	TensorNCHW TensorFormat = 0
	TensorNHWC TensorFormat = 1
)

// MathType represents cudnnMathType_t.
type MathType int32

const (
	MathDefault                 MathType = 0
	MathTensorOp                MathType = 1
	MathTensorOpAllowConversion MathType = 2
	MathFMA                     MathType = 3
)

// ConvMode represents cudnnConvolutionMode_t.
type ConvMode int32

const (
	ConvConvolution      ConvMode = 0
	ConvCrossCorrelation ConvMode = 1
)

// ActivationMode represents cudnnActivationMode_t.
type ActivationMode int32

const (
	ActivationRelu     ActivationMode = 1
	ActivationIdentity ActivationMode = 5
)

// NanPropagation represents cudnnNanPropagation_t.
type NanPropagation int32

const (
	NotPropagateNan NanPropagation = 0
	PropagateNan    NanPropagation = 1
)

// ConvFwdAlgo represents cudnnConvolutionFwdAlgo_t.
type ConvFwdAlgo int32

const (
	ConvFwdAlgoImplicitGemm        ConvFwdAlgo = 0
	ConvFwdAlgoImplicitPrecompGemm ConvFwdAlgo = 1
)

// ConvBwdFilterAlgo represents cudnnConvolutionBwdFilterAlgo_t.
type ConvBwdFilterAlgo int32

// ConvAlgoPerf matches cudnnConvolutionFwdAlgoPerf_t and cudnnConvolutionBwdFilterAlgoPerf_t
// (identical C ABI layout on 64-bit platforms: 48 bytes).
type ConvAlgoPerf struct {
	Algo        int32
	Status      Status
	Time        float32
	Memory      uintptr
	Determinism int32
	MathType    MathType
	Reserved    [3]int32
}

// Conv2DKind selects the cuDNN convolution operation for a cached Conv2DPlan.
type Conv2DKind uint8

const (
	Conv2DFwd Conv2DKind = iota
	Conv2DFwdBiasAct
	Conv2DBwdFilter
)

// Conv2DPlanKey uniquely identifies a cached cuDNN 2D NHWC or NCHW convolution plan.
type Conv2DPlanKey struct {
	Kind        Conv2DKind
	IsNCHW      bool
	DataType    DataType
	ComputeType DataType
	MathType    MathType
	ActMode     ActivationMode
	Groups      int32
	B           int32
	InH, InW    int32
	CIn         int32
	OutH, OutW  int32
	COut        int32
	KH, KW      int32
	PadH, PadW  int32
	StrideH     int32
	StrideW     int32
	DilH, DilW  int32
}

// Conv2DPlan caches pre-created cuDNN descriptors and the selected algorithm
// for zero-allocation steady-state execution and CUDA Graph capture.
type Conv2DPlan struct {
	Key            Conv2DPlanKey
	xDesc          TensorDesc
	wDesc          FilterDesc
	yDesc          TensorDesc
	convDesc       ConvDesc
	biasDesc       TensorDesc
	actDesc        ActivationDesc
	algo           int32
	workspaceBytes uintptr
}

// API holds dynamically bound cuDNN function pointers.
type API struct {
	lib *dynlib.Library

	cudnnCreate                                   func(handle *Handle) Status
	cudnnDestroy                                  func(handle Handle) Status
	cudnnSetStream                                func(handle Handle, stream driver.Stream) Status
	cudnnGetErrorString                           func(status Status) *byte
	cudnnCreateTensorDescriptor                   func(desc *TensorDesc) Status
	cudnnDestroyTensorDescriptor                  func(desc TensorDesc) Status
	cudnnSetTensor4dDescriptor                    func(desc TensorDesc, format TensorFormat, dt DataType, n, c, h, w int32) Status
	cudnnCreateFilterDescriptor                   func(desc *FilterDesc) Status
	cudnnDestroyFilterDescriptor                  func(desc FilterDesc) Status
	cudnnSetFilter4dDescriptor                    func(desc FilterDesc, dt DataType, format TensorFormat, k, c, h, w int32) Status
	cudnnCreateConvolutionDescriptor              func(desc *ConvDesc) Status
	cudnnDestroyConvolutionDescriptor             func(desc ConvDesc) Status
	cudnnSetConvolution2dDescriptor               func(desc ConvDesc, padH, padW, u, v, dilH, dilW int32, mode ConvMode, computeType DataType) Status
	cudnnSetConvolutionMathType                   func(desc ConvDesc, mathType MathType) Status
	cudnnSetConvolutionGroupCount                 func(desc ConvDesc, groupCount int32) Status
	cudnnCreateActivationDescriptor               func(desc *ActivationDesc) Status
	cudnnDestroyActivationDescriptor              func(desc ActivationDesc) Status
	cudnnSetActivationDescriptor                  func(desc ActivationDesc, mode ActivationMode, nanOpt NanPropagation, coef float64) Status
	cudnnGetConvolutionForwardAlgorithmV7        func(handle Handle, xDesc TensorDesc, wDesc FilterDesc, convDesc ConvDesc, yDesc TensorDesc, reqCount int32, retCount *int32, perf *ConvAlgoPerf) Status
	cudnnGetConvolutionBackwardFilterAlgorithmV7 func(handle Handle, xDesc TensorDesc, dyDesc TensorDesc, convDesc ConvDesc, dwDesc FilterDesc, reqCount int32, retCount *int32, perf *ConvAlgoPerf) Status
	cudnnConvolutionForward                      func(handle Handle, alpha unsafe.Pointer, xDesc TensorDesc, x driver.DevicePtr, wDesc FilterDesc, w driver.DevicePtr, convDesc ConvDesc, algo ConvFwdAlgo, ws driver.DevicePtr, wsBytes uintptr, beta unsafe.Pointer, yDesc TensorDesc, y driver.DevicePtr) Status
	cudnnConvolutionBiasActivationForward         func(handle Handle, alpha1 unsafe.Pointer, xDesc TensorDesc, x driver.DevicePtr, wDesc FilterDesc, w driver.DevicePtr, convDesc ConvDesc, algo ConvFwdAlgo, ws driver.DevicePtr, wsBytes uintptr, alpha2 unsafe.Pointer, zDesc TensorDesc, z driver.DevicePtr, biasDesc TensorDesc, bias driver.DevicePtr, actDesc ActivationDesc, yDesc TensorDesc, y driver.DevicePtr) Status
	cudnnConvolutionBackwardFilter                func(handle Handle, alpha unsafe.Pointer, xDesc TensorDesc, x driver.DevicePtr, dyDesc TensorDesc, dy driver.DevicePtr, convDesc ConvDesc, algo ConvBwdFilterAlgo, ws driver.DevicePtr, wsBytes uintptr, beta unsafe.Pointer, dwDesc FilterDesc, dw driver.DevicePtr) Status
}

var (
	loadOnce  sync.Once
	loadedAPI *API
	loadErr   error
)

func cudnnSearchConfig() dynlib.SearchConfig {
	if runtime.GOOS == "windows" {
		stdDirs := []string{}
		if pf := os.Getenv("ProgramFiles"); pf != "" {
			stdDirs = append(stdDirs,
				filepath.Join(pf, "NVIDIA", "CUDNN", "v*", "bin", "*"),
				filepath.Join(pf, "NVIDIA GPU Computing Toolkit", "CUDA", "v*", "bin"),
			)
		}
		return dynlib.SearchConfig{
			DisplayName:     "cuDNN library",
			LibNames:        []string{"cudnn64_9.dll", "cudnn64_8.dll"},
			OverrideEnvVars: []string{"GOMLX_CUDA_LIB_DIR"},
			LinkerEnvVars:   []string{"PATH"},
			RootEnvVars:     []string{"CUDNN_PATH", "CUDA_PATH", "CUDA_HOME", "CUDA_ROOT", "CONDA_PREFIX", "VIRTUAL_ENV"},
			RootSubdirs:     []string{"bin", `lib\x64`, `Library\bin`},
			StandardDirs:    stdDirs,
		}
	}
	targetArch := dynlib.LinuxTargetArch()
	return dynlib.SearchConfig{
		DisplayName:     "cuDNN library",
		LibNames:        []string{"libcudnn.so.9", "libcudnn.so.8", "libcudnn.so"},
		OverrideEnvVars: []string{"GOMLX_CUDA_LIB_DIR"},
		LinkerEnvVars:   []string{"LD_LIBRARY_PATH"},
		RootEnvVars:     []string{"CUDNN_PATH", "CUDA_PATH", "CUDA_HOME", "CUDA_ROOT", "CONDA_PREFIX", "VIRTUAL_ENV"},
		RootSubdirs: []string{
			"lib64",
			"lib",
			filepath.Join("targets", targetArch, "lib"),
			filepath.Join("lib", "python*", "site-packages", "nvidia", "cudnn", "lib"),
		},
		StandardDirs: []string{
			"/usr/lib/x86_64-linux-gnu",
			"/usr/lib/aarch64-linux-gnu",
			"/usr/local/cuda/lib64",
			"/usr/local/cuda/lib",
			filepath.Join("/usr/local/cuda/targets", targetArch, "lib"),
			"/usr/local/cuda-*/lib64",
			"/usr/lib64",
			"/usr/lib",
		},
	}
}

// Load lazily opens libcudnn and binds the 2D convolution symbols.
func Load() (*API, error) {
	loadOnce.Do(func() {
		loadedAPI, loadErr = loadInternal()
	})
	return loadedAPI, loadErr
}

func loadInternal() (*API, error) {
	lib, err := dynlib.OpenWithSearch(cudnnSearchConfig())
	if err != nil {
		return nil, errors.Wrapf(ErrUnavailable, "%v", err)
	}
	api := &API{lib: lib}
	required := []struct {
		fnPtr any
		name  string
	}{
		{&api.cudnnCreate, "cudnnCreate"},
		{&api.cudnnDestroy, "cudnnDestroy"},
		{&api.cudnnSetStream, "cudnnSetStream"},
		{&api.cudnnCreateTensorDescriptor, "cudnnCreateTensorDescriptor"},
		{&api.cudnnDestroyTensorDescriptor, "cudnnDestroyTensorDescriptor"},
		{&api.cudnnSetTensor4dDescriptor, "cudnnSetTensor4dDescriptor"},
		{&api.cudnnCreateFilterDescriptor, "cudnnCreateFilterDescriptor"},
		{&api.cudnnDestroyFilterDescriptor, "cudnnDestroyFilterDescriptor"},
		{&api.cudnnSetFilter4dDescriptor, "cudnnSetFilter4dDescriptor"},
		{&api.cudnnCreateConvolutionDescriptor, "cudnnCreateConvolutionDescriptor"},
		{&api.cudnnDestroyConvolutionDescriptor, "cudnnDestroyConvolutionDescriptor"},
		{&api.cudnnSetConvolution2dDescriptor, "cudnnSetConvolution2dDescriptor"},
		{&api.cudnnSetConvolutionMathType, "cudnnSetConvolutionMathType"},
		{&api.cudnnSetConvolutionGroupCount, "cudnnSetConvolutionGroupCount"},
		{&api.cudnnCreateActivationDescriptor, "cudnnCreateActivationDescriptor"},
		{&api.cudnnDestroyActivationDescriptor, "cudnnDestroyActivationDescriptor"},
		{&api.cudnnSetActivationDescriptor, "cudnnSetActivationDescriptor"},
		{&api.cudnnGetConvolutionForwardAlgorithmV7, "cudnnGetConvolutionForwardAlgorithm_v7"},
		{&api.cudnnGetConvolutionBackwardFilterAlgorithmV7, "cudnnGetConvolutionBackwardFilterAlgorithm_v7"},
		{&api.cudnnConvolutionForward, "cudnnConvolutionForward"},
		{&api.cudnnConvolutionBiasActivationForward, "cudnnConvolutionBiasActivationForward"},
		{&api.cudnnConvolutionBackwardFilter, "cudnnConvolutionBackwardFilter"},
	}
	for _, sym := range required {
		if _, err := lib.RegisterFuncFallback(sym.fnPtr, sym.name); err != nil {
			_ = lib.Close()
			return nil, errors.Wrapf(ErrUnavailable, "binding cuDNN symbol %s: %v", sym.name, err)
		}
	}
	_, _ = lib.RegisterFuncFallback(&api.cudnnGetErrorString, "cudnnGetErrorString")
	return api, nil
}

func (a *API) statusErr(op string, st Status) error {
	if st == StatusSuccess {
		return nil
	}
	if a.cudnnGetErrorString != nil {
		if p := a.cudnnGetErrorString(st); p != nil {
			return errors.Errorf("%s failed: %s (status=%d)", op, cString(p), st)
		}
	}
	return errors.Errorf("%s failed: status=%d", op, st)
}

func cString(p *byte) string {
	if p == nil {
		return ""
	}
	n := 0
	for n < 256 {
		if *(*byte)(unsafe.Add(unsafe.Pointer(p), n)) == 0 {
			break
		}
		n++
	}
	return string(unsafe.Slice(p, n))
}

func (a *API) Create() (Handle, error) {
	var h Handle
	if st := a.cudnnCreate(&h); st != StatusSuccess {
		return 0, a.statusErr("cudnnCreate", st)
	}
	return h, nil
}

func (a *API) Destroy(h Handle) error {
	if h == 0 {
		return nil
	}
	return a.statusErr("cudnnDestroy", a.cudnnDestroy(h))
}

func (a *API) SetStream(h Handle, stream driver.Stream) error {
	return a.statusErr("cudnnSetStream", a.cudnnSetStream(h, stream))
}

// CreateConv2DPlan constructs descriptors and selects the fastest heuristic algorithm
// fitting within maxWorkspaceBytes.
func (a *API) CreateConv2DPlan(h Handle, key Conv2DPlanKey, maxWorkspaceBytes uintptr) (*Conv2DPlan, error) {
	p := &Conv2DPlan{Key: key}
	cleanup := func() {
		a.DestroyConv2DPlan(p)
	}

	format := TensorNHWC
	if key.IsNCHW {
		format = TensorNCHW
	}
	groups := key.Groups
	if groups < 1 {
		groups = 1
	}
	if key.CIn%groups != 0 || key.COut%groups != 0 {
		cleanup()
		return nil, errors.Errorf("cuDNN invalid group count %d for CIn=%d COut=%d", groups, key.CIn, key.COut)
	}

	if st := a.cudnnCreateTensorDescriptor(&p.xDesc); st != StatusSuccess {
		cleanup()
		return nil, a.statusErr("cudnnCreateTensorDescriptor(x)", st)
	}
	if st := a.cudnnSetTensor4dDescriptor(p.xDesc, format, key.DataType, key.B, key.CIn, key.InH, key.InW); st != StatusSuccess {
		cleanup()
		return nil, a.statusErr("cudnnSetTensor4dDescriptor(x)", st)
	}

	if st := a.cudnnCreateFilterDescriptor(&p.wDesc); st != StatusSuccess {
		cleanup()
		return nil, a.statusErr("cudnnCreateFilterDescriptor(w)", st)
	}
	if st := a.cudnnSetFilter4dDescriptor(p.wDesc, key.DataType, format, key.COut, key.CIn/groups, key.KH, key.KW); st != StatusSuccess {
		cleanup()
		return nil, a.statusErr("cudnnSetFilter4dDescriptor(w)", st)
	}

	if st := a.cudnnCreateTensorDescriptor(&p.yDesc); st != StatusSuccess {
		cleanup()
		return nil, a.statusErr("cudnnCreateTensorDescriptor(y)", st)
	}
	if st := a.cudnnSetTensor4dDescriptor(p.yDesc, format, key.DataType, key.B, key.COut, key.OutH, key.OutW); st != StatusSuccess {
		cleanup()
		return nil, a.statusErr("cudnnSetTensor4dDescriptor(y)", st)
	}

	if st := a.cudnnCreateConvolutionDescriptor(&p.convDesc); st != StatusSuccess {
		cleanup()
		return nil, a.statusErr("cudnnCreateConvolutionDescriptor", st)
	}
	if st := a.cudnnSetConvolution2dDescriptor(
		p.convDesc,
		key.PadH, key.PadW, key.StrideH, key.StrideW, key.DilH, key.DilW,
		ConvCrossCorrelation, key.ComputeType,
	); st != StatusSuccess {
		cleanup()
		return nil, a.statusErr("cudnnSetConvolution2dDescriptor", st)
	}
	if groups > 1 {
		if st := a.cudnnSetConvolutionGroupCount(p.convDesc, groups); st != StatusSuccess {
			cleanup()
			return nil, a.statusErr("cudnnSetConvolutionGroupCount", st)
		}
	}
	if st := a.cudnnSetConvolutionMathType(p.convDesc, key.MathType); st != StatusSuccess {
		cleanup()
		return nil, a.statusErr("cudnnSetConvolutionMathType", st)
	}

	if key.Kind == Conv2DFwdBiasAct {
		if st := a.cudnnCreateTensorDescriptor(&p.biasDesc); st != StatusSuccess {
			cleanup()
			return nil, a.statusErr("cudnnCreateTensorDescriptor(bias)", st)
		}
		if st := a.cudnnSetTensor4dDescriptor(p.biasDesc, format, key.DataType, 1, key.COut, 1, 1); st != StatusSuccess {
			cleanup()
			return nil, a.statusErr("cudnnSetTensor4dDescriptor(bias)", st)
		}
		if st := a.cudnnCreateActivationDescriptor(&p.actDesc); st != StatusSuccess {
			cleanup()
			return nil, a.statusErr("cudnnCreateActivationDescriptor", st)
		}
		if st := a.cudnnSetActivationDescriptor(p.actDesc, key.ActMode, NotPropagateNan, 0.0); st != StatusSuccess {
			cleanup()
			return nil, a.statusErr("cudnnSetActivationDescriptor", st)
		}
	}

	var perfs [8]ConvAlgoPerf
	var retCount int32
	switch key.Kind {
	case Conv2DFwd, Conv2DFwdBiasAct:
		st := a.cudnnGetConvolutionForwardAlgorithmV7(h, p.xDesc, p.wDesc, p.convDesc, p.yDesc, int32(len(perfs)), &retCount, &perfs[0])
		if st != StatusSuccess {
			cleanup()
			return nil, a.statusErr("cudnnGetConvolutionForwardAlgorithm_v7", st)
		}
	case Conv2DBwdFilter:
		st := a.cudnnGetConvolutionBackwardFilterAlgorithmV7(h, p.xDesc, p.yDesc, p.convDesc, p.wDesc, int32(len(perfs)), &retCount, &perfs[0])
		if st != StatusSuccess {
			cleanup()
			return nil, a.statusErr("cudnnGetConvolutionBackwardFilterAlgorithm_v7", st)
		}
	default:
		cleanup()
		return nil, errors.Errorf("unsupported cuDNN conv kind %d", key.Kind)
	}

	found := false
	for i := range int(retCount) {
		pr := perfs[i]
		if pr.Status != StatusSuccess || pr.Memory > maxWorkspaceBytes {
			continue
		}
		// cudnnConvolutionBiasActivationForward only supports IMPLICIT_PRECOMP_GEMM (and IMPLICIT_GEMM).
		if key.Kind == Conv2DFwdBiasAct &&
			ConvFwdAlgo(pr.Algo) != ConvFwdAlgoImplicitPrecompGemm &&
			ConvFwdAlgo(pr.Algo) != ConvFwdAlgoImplicitGemm {
			continue
		}
		p.algo = pr.Algo
		p.workspaceBytes = pr.Memory
		// Honor the heuristic's math type when allowed (e.g., TensorOp vs Default), while
		// never overriding explicit MathFMA (notf32).
		if key.MathType != MathFMA {
			_ = a.cudnnSetConvolutionMathType(p.convDesc, pr.MathType)
		}
		found = true
		break
	}
	if !found {
		cleanup()
		return nil, errors.Errorf("cuDNN found no supported algorithm fitting within %d bytes workspace for %+v", maxWorkspaceBytes, key)
	}
	return p, nil
}

// DestroyConv2DPlan frees all descriptors owned by plan.
func (a *API) DestroyConv2DPlan(p *Conv2DPlan) {
	if p == nil {
		return
	}
	if p.actDesc != 0 {
		_ = a.cudnnDestroyActivationDescriptor(p.actDesc)
		p.actDesc = 0
	}
	if p.biasDesc != 0 {
		_ = a.cudnnDestroyTensorDescriptor(p.biasDesc)
		p.biasDesc = 0
	}
	if p.convDesc != 0 {
		_ = a.cudnnDestroyConvolutionDescriptor(p.convDesc)
		p.convDesc = 0
	}
	if p.yDesc != 0 {
		_ = a.cudnnDestroyTensorDescriptor(p.yDesc)
		p.yDesc = 0
	}
	if p.wDesc != 0 {
		_ = a.cudnnDestroyFilterDescriptor(p.wDesc)
		p.wDesc = 0
	}
	if p.xDesc != 0 {
		_ = a.cudnnDestroyTensorDescriptor(p.xDesc)
		p.xDesc = 0
	}
}

// ExecuteConv2DPlan launches the cached convolution plan on the handle's bound stream.
// For Conv2DBwdFilter, yPtr is dy and wPtr is the output dw buffer (in OHWI layout).
func (a *API) ExecuteConv2DPlan(
	h Handle,
	p *Conv2DPlan,
	xPtr, wPtr, biasPtr, yPtr driver.DevicePtr,
	ws driver.DevicePtr,
	wsBytes uintptr,
) error {
	if wsBytes < p.workspaceBytes {
		return fmt.Errorf("cuDNN workspace too small: have %d, need %d", wsBytes, p.workspaceBytes)
	}
	alpha := float32(1.0)
	beta := float32(0.0)
	var st Status
	switch p.Key.Kind {
	case Conv2DFwd:
		st = a.cudnnConvolutionForward(
			h, unsafe.Pointer(&alpha),
			p.xDesc, xPtr,
			p.wDesc, wPtr,
			p.convDesc, ConvFwdAlgo(p.algo),
			ws, wsBytes,
			unsafe.Pointer(&beta),
			p.yDesc, yPtr,
		)
	case Conv2DFwdBiasAct:
		st = a.cudnnConvolutionBiasActivationForward(
			h, unsafe.Pointer(&alpha),
			p.xDesc, xPtr,
			p.wDesc, wPtr,
			p.convDesc, ConvFwdAlgo(p.algo),
			ws, wsBytes,
			unsafe.Pointer(&beta),
			p.yDesc, yPtr,
			p.biasDesc, biasPtr,
			p.actDesc,
			p.yDesc, yPtr,
		)
	case Conv2DBwdFilter:
		st = a.cudnnConvolutionBackwardFilter(
			h, unsafe.Pointer(&alpha),
			p.xDesc, xPtr,
			p.yDesc, yPtr,
			p.convDesc, ConvBwdFilterAlgo(p.algo),
			ws, wsBytes,
			unsafe.Pointer(&beta),
			p.wDesc, wPtr,
		)
	default:
		return errors.Errorf("unsupported cuDNN conv kind %d", p.Key.Kind)
	}
	runtime.KeepAlive(&alpha)
	runtime.KeepAlive(&beta)
	if st != StatusSuccess {
		return a.statusErr("cudnnConvolution", st)
	}
	return nil
}
