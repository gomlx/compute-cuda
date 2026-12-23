// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package driver provides Pure-Go bindings to NVIDIA's CUDA Driver API (libcuda.so.1 / nvcuda.dll)
// loaded dynamically via internal/dynlib.
package driver

import (
	stderrors "errors"
	"fmt"

	"github.com/gomlx/compute/support/humanize"
)

// ErrDriverUnavailable indicates that no usable CUDA driver library or CUDA-capable GPU is present.
var ErrDriverUnavailable = stderrors.New("CUDA driver unavailable")

// Result corresponds to CUDA's CUresult status code.
type Result int32

const (
	Success                   Result = 0
	ErrorInvalidValue         Result = 1
	ErrorOutOfMemory          Result = 2
	ErrorNotInitialized       Result = 3
	ErrorDeinitialized        Result = 4
	ErrorNoDevice             Result = 100
	ErrorInvalidDevice        Result = 101
	ErrorInvalidImage         Result = 200
	ErrorInvalidContext       Result = 201
	ErrorInvalidPTX           Result = 218
	ErrorUnsupportedPTX       Result = 222
	ErrorNotFound             Result = 500
	ErrorNotReady             Result = 600
	ErrorIllegalAddress       Result = 700
	ErrorLaunchFailed         Result = 719
	ErrorInsufficientDriver   Result = 35
)

// CUDAError wraps a non-zero CUresult with human-readable name and description.
type CUDAError struct {
	Op          string
	Code        Result
	Name        string
	Description string
}

func (e *CUDAError) Error() string {
	if e.Name != "" && e.Description != "" {
		return fmt.Sprintf("cuda %s failed: %s (%d): %s", e.Op, e.Name, e.Code, e.Description)
	}
	if e.Name != "" {
		return fmt.Sprintf("cuda %s failed: %s (%d)", e.Op, e.Name, e.Code)
	}
	return fmt.Sprintf("cuda %s failed: CUresult(%d)", e.Op, e.Code)
}

// Device corresponds to CUdevice (an int32 handle).
type Device int32

// Context corresponds to CUcontext (opaque pointer).
type Context uintptr

// Stream corresponds to CUstream (opaque pointer).
type Stream uintptr

// Event corresponds to CUevent (opaque pointer).
type Event uintptr

// DevicePtr corresponds to 64-bit CUdeviceptr.
type DevicePtr uint64

// Module corresponds to CUmodule (opaque pointer).
type Module uintptr

// Function corresponds to CUfunction (opaque pointer).
type Function uintptr

// MemPool corresponds to CUmemoryPool (opaque pointer).
type MemPool uintptr

// Graph corresponds to CUgraph (opaque pointer).
type Graph uintptr

// GraphExec corresponds to CUgraphExec (opaque pointer).
type GraphExec uintptr

// StreamCaptureMode corresponds to CUstreamCaptureMode.
type StreamCaptureMode uint32

const (
	StreamCaptureModeGlobal      StreamCaptureMode = 0
	StreamCaptureModeThreadLocal StreamCaptureMode = 1
	StreamCaptureModeRelaxed     StreamCaptureMode = 2
)

// StreamCaptureStatus corresponds to CUstreamCaptureStatus.
type StreamCaptureStatus uint32

const (
	StreamCaptureStatusNone        StreamCaptureStatus = 0
	StreamCaptureStatusActive      StreamCaptureStatus = 1
	StreamCaptureStatusInvalidated StreamCaptureStatus = 2
)

// GraphExecUpdateResult corresponds to CUgraphExecUpdateResult.
type GraphExecUpdateResult uint32

const (
	GraphExecUpdateSuccess GraphExecUpdateResult = 0
)

// GraphExecUpdateResultInfo matches CUDA's CUgraphExecUpdateResultInfo (24 bytes on 64-bit).
type GraphExecUpdateResultInfo struct {
	Result        GraphExecUpdateResult
	_             uint32
	ErrorNode     uintptr
	ErrorFromNode uintptr
}

// MemPoolAttr corresponds to CUmemPool_attribute.
type MemPoolAttr uint32

const (
	// MemPoolAttrReleaseThreshold (CU_MEMPOOL_ATTR_RELEASE_THRESHOLD) controls the amount of
	// reserved memory in bytes that a pool holds onto before trying to release memory back to the OS.
	MemPoolAttrReleaseThreshold MemPoolAttr = 4
)

// DeviceAttribute corresponds to CUdevice_attribute.
type DeviceAttribute int32

const (
	AttrMaxThreadsPerBlock       DeviceAttribute = 1
	AttrMaxSharedMemoryPerBlock  DeviceAttribute = 8
	AttrWarpSize                 DeviceAttribute = 10
	AttrMultiprocessorCount      DeviceAttribute = 16
	AttrUnifiedAddressing        DeviceAttribute = 41
	AttrComputeCapabilityMajor   DeviceAttribute = 75
	AttrComputeCapabilityMinor   DeviceAttribute = 76
	AttrMemoryPoolsSupported     DeviceAttribute = 115
)

// StreamFlags corresponds to CUstream_flags.
type StreamFlags uint32

const (
	StreamDefault     StreamFlags = 0x0
	StreamNonBlocking StreamFlags = 0x1
)

// EventFlags corresponds to CUevent_flags.
type EventFlags uint32

const (
	EventDefault       EventFlags = 0x0
	EventBlockingSync  EventFlags = 0x1
	EventDisableTiming EventFlags = 0x2
)

// DeviceInfo holds queried hardware properties of a CUDA GPU.
type DeviceInfo struct {
	Ordinal              int
	Handle               Device
	Name                 string
	TotalMemBytes        uint64
	ComputeMajor         int
	ComputeMinor         int
	MultiprocessorCount  int
	MaxThreadsPerBlock   int
	MaxSharedMemPerBlock int
	WarpSize             int
	UnifiedAddressing    bool
	MemoryPoolsSupported bool
}

// ComputeCapability returns the combined SM capability integer (e.g., 75 for sm_75, 120 for sm_120).
func (d DeviceInfo) ComputeCapability() int {
	return d.ComputeMajor*10 + d.ComputeMinor
}

// SupportsNativeBF16 reports whether the GPU has native BFloat16 hardware instructions (Ampere sm_80+).
func (d DeviceInfo) SupportsNativeBF16() bool {
	return d.ComputeCapability() >= 80
}

// SupportsNativeFP16 reports whether the GPU has native Float16 compute units (Volta sm_70+ / Turing sm_75+).
func (d DeviceInfo) SupportsNativeFP16() bool {
	return d.ComputeCapability() >= 70
}

// SupportsDP4A reports whether the GPU supports native Int8 DP4A dot-product instructions (Pascal sm_61+).
func (d DeviceInfo) SupportsDP4A() bool {
	return d.ComputeCapability() >= 61
}

// SupportsInt8TensorCore reports whether the GPU supports Ampere+ mma.sync.m16n8k32/m16n8k16 Int8 Tensor Core instructions (sm_80+).
func (d DeviceInfo) SupportsInt8TensorCore() bool {
	return d.ComputeCapability() >= 80
}

// SupportsFP8TensorCore reports whether the GPU supports Ada/Hopper/Blackwell mma.sync.m16n8k32 FP8 E4M3 Tensor Core instructions (sm_89+).
func (d DeviceInfo) SupportsFP8TensorCore() bool {
	return d.ComputeCapability() >= 89
}

// String returns a concise human-readable description of the device.
func (d DeviceInfo) String() string {
	return fmt.Sprintf("%s (sm_%d%d, %s, %d SMs)",
		d.Name, d.ComputeMajor, d.ComputeMinor, humanize.Bytes(int64(d.TotalMemBytes)), d.MultiprocessorCount)
}
