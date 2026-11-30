// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package cublas provides Pure-Go (CGO_ENABLED=0) dynamic bindings to NVIDIA's cuBLAS library
// (libcublas.so.13 / libcublas.so.12 / libcublas.so) built on top of internal/dynlib.
package cublas

import (
	"fmt"

	"github.com/pkg/errors"
)

// ErrUnavailable is returned when libcublas cannot be loaded on the current host.
var ErrUnavailable = errors.New("cuBLAS library unavailable")

// Handle represents an opaque cublasHandle_t.
type Handle uintptr

// Status represents cublasStatus_t.
type Status int32

const (
	StatusSuccess        Status = 0
	StatusNotInitialized Status = 1
	StatusAllocFailed    Status = 3
	StatusInvalidValue   Status = 7
	StatusArchMismatch   Status = 8
	StatusMappingError   Status = 11
	StatusExecutionFail  Status = 13
	StatusInternalError  Status = 14
	StatusNotSupported   Status = 15
	StatusLicenseError   Status = 16
)

// Operation represents cublasOperation_t.
type Operation int32

const (
	OpN Operation = 0 // non-transpose
	OpT Operation = 1 // transpose
	OpC Operation = 2 // conjugate transpose
)

// DataType represents cudaDataType_t (from library_types.h).
type DataType int32

const (
	DataR32F  DataType = 0
	DataR64F  DataType = 1
	DataR16F  DataType = 2
	DataR8I   DataType = 3
	DataC32F  DataType = 4
	DataC64F  DataType = 5
	DataR8U   DataType = 8
	DataR32I  DataType = 10
	DataR16BF DataType = 14
)

// ComputeType represents cublasComputeType_t (from cublas_api.h).
type ComputeType int32

const (
	Compute16F         ComputeType = 64
	Compute16FPedantic ComputeType = 65
	Compute32F         ComputeType = 68
	Compute32FPedantic ComputeType = 69
	Compute64F         ComputeType = 70
	Compute64FPedantic ComputeType = 71
	Compute32I         ComputeType = 72
	Compute32FFast16F  ComputeType = 74
	Compute32FFast16BF ComputeType = 75
	Compute32FFastTF32 ComputeType = 77
)

// GemmAlgo represents cublasGemmAlgo_t.
type GemmAlgo int32

const (
	GemmDefault         GemmAlgo = -1
	GemmDefaultTensorOp GemmAlgo = 99
)

// MathMode represents cublasMath_t.
type MathMode int32

const (
	DefaultMath  MathMode = 0
	TensorOpMath MathMode = 1
)

// Error represents a non-zero cublasStatus_t returned by a cuBLAS call.
type Error struct {
	Op     string
	Status Status
	Name   string
	Desc   string
}

func (e *Error) Error() string {
	if e.Name != "" && e.Desc != "" {
		return fmt.Sprintf("cuBLAS %s failed: %s (%d): %s", e.Op, e.Name, e.Status, e.Desc)
	}
	if e.Name != "" {
		return fmt.Sprintf("cuBLAS %s failed: %s (%d)", e.Op, e.Name, e.Status)
	}
	return fmt.Sprintf("cuBLAS %s failed: status %d", e.Op, e.Status)
}
