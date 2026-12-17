// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package cudabackend implements a Pure-Go (CGO_ENABLED=0) direct CUDA compute backend
// for GoMLX (github.com/gomlx/compute).
//
// Importing this package registers the "cuda" backend with github.com/gomlx/compute:
//
//	import _ "github.com/gomlx/compute-cuda"
//
// Configuration options can be passed via GOMLX_BACKEND="cuda:<opt1>,<opt2>=<val>" or
// compute.NewWithConfig("cuda:..."). Supported options:
//   - device=<N>: default CUDA device ordinal to target (default: 0).
//   - tf32 / tf32=true|false / notf32: enable TF32 / BF16 Tensor Core fast-math on Ampere+ (default: true).
//   - streams=<1..8>: number of bounded concurrent execution lanes / CUDA streams (default: 2).
//   - graph / graph=true|false / nograph: enable CUDA Graph capture/replay with per-lane VRAM arena (default: true).
//   - cudnn / cudnn=true|false / nocudnn: enable optional cuDNN acceleration for large 2D NHWC convolutions when libcudnn is installed (default: true).
package cudabackend

import (
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute-cuda/internal/ptx"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/profile"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/xsync"
	"github.com/pkg/errors"
)

// BackendName is the name registered with github.com/gomlx/compute.
const BackendName = "cuda"

func init() {
	compute.Register(BackendName, New)
}

type backendConfig struct {
	deviceOrdinal int
	tf32          bool
	numStreams    int
	useCUDAGraph  bool
	useCuDNN      bool
}

func parseConfig(raw string) (backendConfig, error) {
	cfg := backendConfig{
		deviceOrdinal: 0,
		tf32:          true,
		numStreams:    defaultNumExecStreams,
		useCUDAGraph:  true,
		useCuDNN:      true,
	}
	trimmed := strings.TrimSpace(raw)
	trimmed = strings.TrimPrefix(trimmed, BackendName+":")
	if trimmed == "" || trimmed == BackendName {
		return cfg, nil
	}

	fields := strings.FieldsFunc(trimmed, func(r rune) bool {
		return r == ',' || r == ';'
	})
	for _, field := range fields {
		opt := strings.TrimSpace(field)
		if opt == "" {
			continue
		}
		key, val, hasVal := strings.Cut(opt, "=")
		key = strings.ToLower(strings.TrimSpace(key))
		val = strings.TrimSpace(val)

		switch key {
		case "device":
			if !hasVal || val == "" {
				return cfg, errors.Errorf("cuda backend: option %q requires a non-negative integer value (e.g., device=0)", opt)
			}
			ord, err := strconv.Atoi(val)
			if err != nil || ord < 0 {
				return cfg, errors.Errorf("cuda backend: invalid device ordinal %q (must be a non-negative integer)", val)
			}
			cfg.deviceOrdinal = ord
		case "tf32":
			if !hasVal || val == "" {
				cfg.tf32 = true
			} else {
				b, err := strconv.ParseBool(val)
				if err != nil {
					return cfg, errors.Errorf("cuda backend: invalid tf32 value %q (expected true/false)", val)
				}
				cfg.tf32 = b
			}
		case "notf32":
			cfg.tf32 = false
		case "streams":
			if !hasVal || val == "" {
				return cfg, errors.Errorf("cuda backend: option %q requires an integer value in 1..%d (e.g., streams=2)", opt, maxNumExecStreams)
			}
			n, err := strconv.Atoi(val)
			if err != nil || n < 1 || n > maxNumExecStreams {
				return cfg, errors.Errorf("cuda backend: invalid streams value %q (must be 1..%d)", val, maxNumExecStreams)
			}
			cfg.numStreams = n
		case "graph":
			if !hasVal || val == "" {
				cfg.useCUDAGraph = true
			} else {
				b, err := strconv.ParseBool(val)
				if err != nil {
					return cfg, errors.Errorf("cuda backend: invalid graph value %q (expected true/false)", val)
				}
				cfg.useCUDAGraph = b
			}
		case "nograph":
			cfg.useCUDAGraph = false
		case "cudnn":
			if !hasVal || val == "" {
				cfg.useCuDNN = true
			} else {
				b, err := strconv.ParseBool(val)
				if err != nil {
					return cfg, errors.Errorf("cuda backend: invalid cudnn value %q (expected true/false)", val)
				}
				cfg.useCuDNN = b
			}
		case "nocudnn":
			cfg.useCuDNN = false
		default:
			return cfg, errors.Errorf("cuda backend: unknown config option %q (supported: device=<N>, tf32[=<bool>], notf32, streams=<1..%d>, graph[=<bool>], nograph, cudnn[=<bool>], nocudnn)", opt, maxNumExecStreams)
		}
	}
	return cfg, nil
}

// Backend implements compute.Backend using NVIDIA's CUDA Driver API and cuBLAS in Pure Go.
type Backend struct {
	config       string
	cfg          backendConfig
	api          *driver.API
	devCtx       *driver.DeviceContext
	ptxReg         *ptx.Registry
	allLanes       []*execLane
	laneMu         sync.Mutex
	laneCond       *sync.Cond
	laneBusy       []bool
	mergedWeightMu            sync.Mutex
	mergedWeights             map[mergedWeightKey]*Buffer
	transposedWeightMu        sync.Mutex
	transposedWeights         map[transposedWeightKey]*Buffer
	transposedWeightByStorage map[*bufferStorage][]transposedWeightKey
	deviceInfos     []driver.DeviceInfo
	capabilities compute.Capabilities
	useMemPool   bool
	memPool      driver.MemPool
	profiler     *opProfiler

	profileSession     atomic.Pointer[profile.Session]
	compiledExecCount  atomic.Int64
	annotatedExecCount atomic.Int64

	lifecycle   xsync.Lifecycle
	execTracker xsync.WeakTracker[Executable]
	buffers     bufferTracker
}

var _ compute.Backend = (*Backend)(nil)

// New constructs a new CUDA compute.Backend using the given configuration string.
func New(config string) (compute.Backend, error) {
	cfg, err := parseConfig(config)
	if err != nil {
		return nil, err
	}

	api, err := driver.Load()
	if err != nil {
		return nil, err
	}

	devCount, err := api.DeviceCount()
	if err != nil {
		return nil, err
	}
	cudaVisible := "(not set)"
	if v, ok := os.LookupEnv("CUDA_VISIBLE_DEVICES"); ok {
		cudaVisible = fmt.Sprintf("%q", v)
	}
	if devCount == 0 {
		return nil, errors.Wrapf(driver.ErrDriverUnavailable,
			"no CUDA-capable GPU devices found (driver %s loaded from %q; CUDA_VISIBLE_DEVICES=%s). "+
				"Verify that an NVIDIA GPU is present and visible with `nvidia-smi`, and check CUDA_VISIBLE_DEVICES",
			api.DriverVersionString(), api.LibraryPath(), cudaVisible)
	}

	deviceInfos := make([]driver.DeviceInfo, devCount)
	for i := range devCount {
		info, err := api.QueryDeviceInfo(i)
		if err != nil {
			return nil, errors.Wrapf(err, "querying CUDA device %d", i)
		}
		deviceInfos[i] = info
	}

	if cfg.deviceOrdinal >= devCount {
		var sb strings.Builder
		fmt.Fprintf(&sb, "cuda backend: requested device=%d, but only %d CUDA device(s) available (valid range: 0..%d; CUDA_VISIBLE_DEVICES=%s):",
			cfg.deviceOrdinal, devCount, devCount-1, cudaVisible)
		for i, info := range deviceInfos {
			fmt.Fprintf(&sb, "\n  - device %d: %s", i, info.String())
		}
		return nil, errors.New(sb.String())
	}

	devCtx, err := driver.RetainDeviceContext(api, cfg.deviceOrdinal)
	if err != nil {
		return nil, errors.Wrapf(err, "retaining CUDA primary context for device %d", cfg.deviceOrdinal)
	}

	caps := compute.Capabilities{
		Operations: map[compute.OpType]bool{
			compute.OpTypeParameter: true,
			compute.OpTypeConstant:  true,
			// Unary
			compute.OpTypeAbs:        true,
			compute.OpTypeCeil:       true,
			compute.OpTypeClz:        true,
			compute.OpTypeCos:        true,
			compute.OpTypeErf:        true,
			compute.OpTypeExp:        true,
			compute.OpTypeExpm1:      true,
			compute.OpTypeFloor:      true,
			compute.OpTypeLog:        true,
			compute.OpTypeLog1p:      true,
			compute.OpTypeLogistic:   true,
			compute.OpTypeNeg:        true,
			compute.OpTypeRound:      true,
			compute.OpTypeRsqrt:      true,
			compute.OpTypeSign:       true,
			compute.OpTypeSin:        true,
			compute.OpTypeSqrt:       true,
			compute.OpTypeTanh:       true,
			compute.OpTypeLogicalNot: true,
			compute.OpTypeBitwiseNot: true,
			compute.OpTypeBitCount:   true,
			compute.OpTypeIsFinite:   true,
			compute.OpTypeIsNaN:      true,
			compute.OpTypeConj:       true,
			compute.OpTypeReal:       true,
			compute.OpTypeImag:       true,
			// Binary
			compute.OpTypeAdd:                  true,
			compute.OpTypeSub:                  true,
			compute.OpTypeMul:                  true,
			compute.OpTypeDiv:                  true,
			compute.OpTypeRem:                  true,
			compute.OpTypePow:                  true,
			compute.OpTypeMax:                  true,
			compute.OpTypeMin:                  true,
			compute.OpTypeAtan2:                true,
			compute.OpTypeLogicalAnd:           true,
			compute.OpTypeLogicalOr:            true,
			compute.OpTypeLogicalXor:           true,
			compute.OpTypeBitwiseAnd:           true,
			compute.OpTypeBitwiseOr:            true,
			compute.OpTypeBitwiseXor:           true,
			compute.OpTypeShiftLeft:            true,
			compute.OpTypeShiftRightArithmetic: true,
			compute.OpTypeShiftRightLogical:    true,
			compute.OpTypeComplex:              true,
			// Comparisons
			compute.OpTypeEqual:                    true,
			compute.OpTypeNotEqual:                 true,
			compute.OpTypeGreaterThan:              true,
			compute.OpTypeGreaterOrEqual:           true,
			compute.OpTypeLessThan:                 true,
			compute.OpTypeLessOrEqual:              true,
			compute.OpTypeEqualTotalOrder:          true,
			compute.OpTypeNotEqualTotalOrder:       true,
			compute.OpTypeGreaterThanTotalOrder:    true,
			compute.OpTypeGreaterOrEqualTotalOrder: true,
			compute.OpTypeLessThanTotalOrder:       true,
			compute.OpTypeLessOrEqualTotalOrder:    true,
			// Type, ternary & barriers
			compute.OpTypeConvertDType:        true,
			compute.OpTypeBitcast:             true,
			compute.OpTypeIdentity:            true,
			compute.OpTypeWhere:               true,
			compute.OpTypeClamp:               true,
			compute.OpTypeOptimizationBarrier: true,
			compute.OpTypeSchedulingBarrier:   true,
			// Shape, slicing & indexing
			compute.OpTypeReshape:            true,
			compute.OpTypeTranspose:          true,
			compute.OpTypeBroadcastInDim:     true,
			compute.OpTypeSlice:              true,
			compute.OpTypeConcatenate:        true,
			compute.OpTypePad:                true,
			compute.OpTypeReverse:            true,
			compute.OpTypeIota:               true,
			compute.OpTypeGather:             true,
			compute.OpTypeScatterSum:         true,
			compute.OpTypeScatterMax:         true,
			compute.OpTypeScatterMin:         true,
			compute.OpTypeDynamicSlice:       true,
			compute.OpTypeDynamicUpdateSlice: true,
			// Reductions, scans & RNG
			compute.OpTypeReduceSum:        true,
			compute.OpTypeReduceProduct:    true,
			compute.OpTypeReduceMax:        true,
			compute.OpTypeReduceMin:        true,
			compute.OpTypeReduceBitwiseAnd: true,
			compute.OpTypeReduceBitwiseOr:  true,
			compute.OpTypeReduceBitwiseXor: true,
			compute.OpTypeReduceLogicalAnd: true,
			compute.OpTypeReduceLogicalOr:  true,
			compute.OpTypeReduceLogicalXor: true,
			compute.OpTypeArgMinMax:        true,
			compute.OpTypeCumSum:           true,
			compute.OpTypeCumMax:           true,
			compute.OpTypeRNGBitGenerator:  true,
			// Linear algebra
			compute.OpTypeDotGeneral: true,
			// Convolutions, windowing & batch normalization
			compute.OpTypeConvGeneral:           true,
			compute.OpTypeReduceWindow:          true,
			compute.OpTypeSelectAndScatterMax:   true,
			compute.OpTypeSelectAndScatterMin:   true,
			compute.OpTypeBatchNormForInference: true,
			compute.OpTypeBatchNormForTraining:  true,
			compute.OpTypeBatchNormGradient:     true,
			// Dynamic shapes & data-dependent ops
			compute.OpTypeDynamicShape:          true,
			compute.OpTypeDynamicDimensionSize:  true,
			compute.OpTypeDynamicReshape:        true,
			compute.OpTypeDynamicBroadcastInDim: true,
			compute.OpTypeDynamicIota:           true,
			compute.OpTypeDynamicPad:            true,
			compute.OpTypeNonZero:               true,
			// Functions & control flow
			compute.OpTypeCall:  true,
			compute.OpTypeIf:    true,
			compute.OpTypeWhile: true,
			compute.OpTypeSort:  true,
			// Fused transformer ops
			compute.OpTypeFusedActivation:                true,
			compute.OpTypeFusedActivationVJP:             true,
			compute.OpTypeFusedSoftmax:                   true,
			compute.OpTypeFusedLayerNorm:                 true,
			compute.OpTypeFusedLayerNormVJP:              true,
			compute.OpTypeFusedDense:                     true,
			compute.OpTypeFusedDenseVJP:                  true,
			compute.OpTypeFusedScaledDotProductAttention: true,
			compute.OpTypeFusedLinearAttention:           true,
			compute.OpTypeFusedAttentionQKVProjection:    true,
			compute.OpTypeFusedRoPE:                      true,
			compute.OpTypeFusedTopK:                      true,
			compute.OpTypeQuantizedGather:                true,
			compute.OpTypeFusedQuantizedDense:            true,
			compute.OpTypeFusedQuantizedDenseVJP:         true,
		},
		Functions:       true,
		SharedConstants: true,
		DynamicAxes:     true,
		DynamicShapes:   compute.DynamicShapesNative,
		DynamicDimDType: dtypes.Int64,
		RNGAlgorithms: map[compute.RNGAlgorithm]bool{
			compute.RNGDefault:    true,
			compute.RNGPhilox:     true,
			compute.RNGThreeFry:   true,
			compute.RNGSplitMix64: true,
		},
		DefaultRNGAlgorithm: compute.RNGPhilox,
		DTypes: map[dtypes.DType]bool{
			dtypes.Bool:       true,
			dtypes.Int8:       true,
			dtypes.Int16:      true,
			dtypes.Int32:      true,
			dtypes.Int64:      true,
			dtypes.Uint8:      true,
			dtypes.Uint16:     true,
			dtypes.Uint32:     true,
			dtypes.Uint64:     true,
			dtypes.Float16:    true,
			dtypes.BFloat16:   true,
			dtypes.Float32:    true,
			dtypes.Float64:    true,
			dtypes.Complex64:  true,
			dtypes.Complex128: true,
		},
		Profiling: compute.ProfilingCapabilities{
			Annotations:   true,
			RuntimeToggle: true,
			OpTimers:      true,
			Timeline:      true,
		},
	}

	var useMemPool bool
	var memPool driver.MemPool
	if devCtx.Info().MemoryPoolsSupported && api.HasStreamOrderedAlloc() {
		if pool, poolErr := api.DeviceGetDefaultMemPool(devCtx.Info().Handle); poolErr == nil && pool != 0 {
			// Keep freed VRAM cached in CUDA's stream-ordered pool across Execute calls to eliminate
			// per-op driver synchronization stalls; Finalize() trims the pool back to 0.
			if setErr := api.MemPoolSetReleaseThreshold(pool, ^uint64(0)); setErr == nil {
				useMemPool = true
				memPool = pool
			}
		}
	}

	b := &Backend{
		config:       config,
		cfg:          cfg,
		api:          api,
		devCtx:       devCtx,
		ptxReg:       ptx.NewRegistry(devCtx),
		deviceInfos:  deviceInfos,
		capabilities: caps,
		useMemPool:   useMemPool,
		memPool:      memPool,
		profiler:     newOpProfilerFromEnv(),
	}
	if err := b.initExecLanes(cfg.numStreams); err != nil {
		_ = devCtx.Release()
		return nil, errors.Wrapf(err, "backend %q: initializing execution stream lanes", BackendName)
	}
	return b, nil
}

// Name returns the short name of the backend ("cuda").
func (b *Backend) Name() string {
	return BackendName
}

// String returns the same as Name.
func (b *Backend) String() string {
	return b.Name()
}

// Description returns a human-readable description of the backend.
func (b *Backend) Description() string {
	return fmt.Sprintf("Pure-Go CUDA backend (CUDA %s, %s)",
		b.api.DriverVersionString(), b.devCtx.Info().String())
}

// NumDevices returns the number of CUDA devices exposed by this backend.
func (b *Backend) NumDevices() int {
	return len(b.deviceInfos)
}

// DeviceDescription returns a description of the given device ordinal.
func (b *Backend) DeviceDescription(deviceNum compute.DeviceNum) string {
	idx := int(deviceNum)
	if idx < 0 || idx >= len(b.deviceInfos) {
		return fmt.Sprintf("CUDA Device %d (out of range)", deviceNum)
	}
	return b.deviceInfos[idx].String()
}

// Capabilities returns the operations, data types, and features supported by this backend.
func (b *Backend) Capabilities() compute.Capabilities {
	return b.capabilities.Clone()
}

// Builder creates a new computation builder.
func (b *Backend) Builder(name string) compute.Builder {
	return newBuilder(b, name)
}

// BufferFromFlatData transfers host flat data into a GPU VRAM buffer.
func (b *Backend) BufferFromFlatData(deviceNum compute.DeviceNum, flat any, shape shapes.Shape) (compute.Buffer, error) {
	if !b.lifecycle.Enter() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: BufferFromFlatData", BackendName)
	}
	defer b.lifecycle.Leave()

	if !shape.Ok() {
		return nil, errors.Errorf("backend %q: BufferFromFlatData: invalid shape %s", BackendName, shape)
	}
	srcBytes, err := dtypes.CheckAnySlice(flat, shape.DType, shape.Size())
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: BufferFromFlatData(%s)", BackendName, shape)
	}

	var buf *Buffer
	err = b.devCtx.WithContext(func() error {
		copyStream := b.devCtx.CopyStream()
		var allocErr error
		buf, allocErr = b.newDeviceBufferOnStreamInContextLocked(deviceNum, shape, copyStream)
		if allocErr != nil {
			return allocErr
		}
		if len(srcBytes) == 0 {
			return nil
		}
		dstPtr, ptrErr := buf.devicePtrLocked()
		if ptrErr != nil {
			_ = buf.finalizeOnStreamInContextLocked(copyStream)
			return ptrErr
		}
		if err := b.api.MemcpyHtoDAsync(dstPtr, unsafe.Pointer(unsafe.SliceData(srcBytes)), uintptr(len(srcBytes)), copyStream); err != nil {
			_ = buf.finalizeOnStreamInContextLocked(copyStream)
			return err
		}
		if err := b.api.StreamSynchronize(copyStream); err != nil {
			_ = buf.finalizeOnStreamInContextLocked(copyStream)
			return err
		}
		return nil
	})
	runtime.KeepAlive(srcBytes)
	runtime.KeepAlive(flat)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: BufferFromFlatData(%s)", BackendName, shape)
	}
	return buf, nil
}

// HasSharedBuffers returns false because discrete GPU VRAM is not directly CPU-addressable
// without Unified Memory page-fault overhead.
func (b *Backend) HasSharedBuffers() bool {
	return false
}

// NewSharedBuffer is not supported by the CUDA backend.
func (b *Backend) NewSharedBuffer(deviceNum compute.DeviceNum, shape shapes.Shape) (compute.Buffer, any, error) {
	if !b.lifecycle.Enter() {
		return nil, nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: NewSharedBuffer", BackendName)
	}
	defer b.lifecycle.Leave()
	return nil, nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: shared buffers are not supported", BackendName)
}

// Finalize releases all backend resources immediately and waits for in-flight operations to finish.
// Finalize is goroutine-safe and idempotent.
func (b *Backend) Finalize() {
	if b == nil {
		return
	}
	b.lifecycle.Finalize(func() {
		for _, exec := range b.execTracker.Drain() {
			exec.finalizeFromBackend()
		}
		b.drainMergedWeightsLocked()
		b.drainTransposedWeightsLocked()
		// Destroy per-lane cuBLAS/cuBLASLt handles, workspaces, and streams, unload PTX modules,
		// and free all live GPU buffers BEFORE releasing the primary context.
		if b.devCtx != nil {
			_ = b.devCtx.WithContext(func() error {
				for _, l := range b.allLanes {
					l.destroyInContext(b.api)
				}
				return nil
			})
		}
		b.allLanes = nil
		b.laneBusy = nil
		if b.ptxReg != nil {
			b.ptxReg.UnloadAll()
			b.ptxReg = nil
		}
		liveBufs := b.buffers.drainAll()
		if b.devCtx != nil {
			_ = b.devCtx.WithContext(func() error {
				compStream := b.devCtx.ComputeStream()
				copyStream := b.devCtx.CopyStream()
				_ = b.api.StreamSynchronize(compStream)
				_ = b.api.StreamSynchronize(copyStream)
				for _, s := range liveBufs {
					s.freeInsideContext(b.api, compStream, b.useMemPool)
				}
				if b.useMemPool && b.memPool != 0 {
					_ = b.api.StreamSynchronize(compStream)
					_ = b.api.MemPoolTrimTo(b.memPool, 0)
				}
				return nil
			})
		}
		if b.devCtx != nil {
			_ = b.devCtx.Release()
			b.devCtx = nil
		}
	})
}

// IsFinalized reports whether Finalize has been called on this backend.
func (b *Backend) IsFinalized() bool {
	if b == nil {
		return true
	}
	return b.lifecycle.IsFinalized()
}
