// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package ptx manages embedded precompiled CUDA PTX/fatbin modules and caches loaded
// CUmodule / CUfunction handles per CUDA DeviceContext.
package ptx

//go:generate ../../scripts/build_kernels.sh

import (
	_ "embed"
	"sync"

	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

// Module names registered in embeddedModules.
const (
	ModuleBootstrap  = "bootstrap"
	ModuleUnary      = "unary"
	ModuleBinary     = "binary"
	ModuleConvert    = "convert"
	ModuleShape      = "shape"
	ModuleReduce     = "reduce"
	ModuleDot        = "dot"
	ModuleConvPoolBN = "conv_pool_bn"
	ModuleConv1DTC   = "conv1d_tc"
	ModuleFused        = "fused"
	ModuleSDPAFA2      = "sdpa_fa2"
	ModuleLinearAttn   = "linear_attn"
	ModuleLinearAttnTC = "linear_attn_tc"
	ModuleQuant        = "quant"
	ModuleQuantMMQ     = "quant_mmq"
	ModuleQuantRepack  = "quant_repack"
	ModuleQuantFP4TC   = "quant_fp4_tc"
	ModuleQuantFP4FP8  = "quant_fp4_fp8"
	ModuleElemVM       = "elem_vm"
	ModuleElemVMReduce = "elem_vm_reduce"
)

//go:embed gen_bootstrap.ptx
var bootstrapPTX []byte

//go:embed gen_unary.ptx
var unaryPTX []byte

//go:embed gen_binary.ptx
var binaryPTX []byte

//go:embed gen_convert.ptx
var convertPTX []byte

//go:embed gen_shape.ptx
var shapePTX []byte

//go:embed gen_reduce.ptx
var reducePTX []byte

//go:embed gen_dot.ptx
var dotPTX []byte

//go:embed gen_conv_pool_bn.ptx
var convPoolBNPTX []byte

//go:embed gen_conv1d_tc.ptx
var conv1DTCPTX []byte

//go:embed gen_fused.ptx
var fusedPTX []byte

//go:embed gen_sdpa_fa2.ptx
var sdpaFA2PTX []byte

//go:embed gen_linear_attn.ptx
var linearAttnPTX []byte

//go:embed gen_linear_attn_tc.ptx
var linearAttnTCPTX []byte

//go:embed gen_quant.ptx
var quantPTX []byte

//go:embed gen_quant_mmq.ptx
var quantMMQPTX []byte

//go:embed gen_quant_repack.ptx
var quantRepackPTX []byte

//go:embed gen_quant_fp4_tc.ptx
var quantFP4TCPTX []byte

//go:embed gen_quant_fp4_fp8.ptx
var quantFP4FP8PTX []byte

//go:embed gen_elem_vm.ptx
var elemVMPTX []byte

//go:embed gen_elem_vm_reduce.ptx
var elemVMReducePTX []byte

var embeddedModules = map[string][]byte{
	ModuleBootstrap:    bootstrapPTX,
	ModuleUnary:        unaryPTX,
	ModuleBinary:       binaryPTX,
	ModuleConvert:      convertPTX,
	ModuleShape:        shapePTX,
	ModuleReduce:       reducePTX,
	ModuleDot:          dotPTX,
	ModuleConvPoolBN:   convPoolBNPTX,
	ModuleConv1DTC:     conv1DTCPTX,
	ModuleFused:        fusedPTX,
	ModuleSDPAFA2:      sdpaFA2PTX,
	ModuleLinearAttn:   linearAttnPTX,
	ModuleLinearAttnTC: linearAttnTCPTX,
	ModuleQuant:        quantPTX,
	ModuleQuantMMQ:     quantMMQPTX,
	ModuleQuantRepack:  quantRepackPTX,
	ModuleQuantFP4TC:   quantFP4TCPTX,
	ModuleQuantFP4FP8:  quantFP4FP8PTX,
	ModuleElemVM:       elemVMPTX,
	ModuleElemVMReduce: elemVMReducePTX,
}

// MaxBroadcastRank is the maximum tensor rank supported by inline value-passed BroadcastSpec.
// Must stay synchronized with MAX_BCAST_RANK in kernels/gomlx/*.cu.
const MaxBroadcastRank = 16

// BroadcastSpec matches struct BroadcastSpec in kernels/gomlx/bootstrap.cu (392 bytes, 8-byte aligned).
type BroadcastSpec struct {
	Dims       [MaxBroadcastRank]uint64
	LHSStrides [MaxBroadcastRank]uint64
	RHSStrides [MaxBroadcastRank]uint64
	Rank       uint32
	_          uint32
}

// BuildBroadcastSpec builds a collapsed BroadcastSpec for binary broadcasting between lhs and rhs into out.
// Drops size-1 axes and merges adjacent contiguous/repeated axes before checking MaxBroadcastRank.
// Returns needsBcast=false when lhs, rhs, and out have identical dimensions (contiguous fast path).
func BuildBroadcastSpec(lhs, rhs, out shapes.Shape) (BroadcastSpec, bool, error) {
	var spec BroadcastSpec
	if lhs.EqualDimensions(rhs) && lhs.EqualDimensions(out) {
		return spec, false, nil
	}
	rank := out.Rank()

	var lhsBuf, rhsBuf [MaxBroadcastRank]uint64
	var lhsStrides, rhsStrides []uint64
	if rank <= MaxBroadcastRank {
		lhsStrides = lhsBuf[:rank]
		rhsStrides = rhsBuf[:rank]
	} else {
		lhsStrides = make([]uint64, rank)
		rhsStrides = make([]uint64, rank)
	}

	fillStrides := func(s shapes.Shape, dst []uint64) {
		sRank := s.Rank()
		if sRank == 0 {
			return // scalar broadcasts with all-zero strides
		}
		offset := rank - sRank
		stride := uint64(1)
		for i := sRank - 1; i >= 0; i-- {
			if s.Dimensions[i] == 1 {
				dst[offset+i] = 0
			} else {
				dst[offset+i] = stride
			}
			stride *= uint64(s.Dimensions[i])
		}
	}

	fillStrides(lhs, lhsStrides)
	fillStrides(rhs, rhsStrides)

	// Collapse size-1 axes and merge adjacent axes where prevStride == curDim * curStride for both operands.
	cRank := 0
	for i := range rank {
		dim := uint64(out.Dimensions[i])
		if dim <= 1 {
			continue
		}
		ls := lhsStrides[i]
		rs := rhsStrides[i]
		if cRank > 0 && spec.LHSStrides[cRank-1] == dim*ls && spec.RHSStrides[cRank-1] == dim*rs {
			spec.Dims[cRank-1] *= dim
			spec.LHSStrides[cRank-1] = ls
			spec.RHSStrides[cRank-1] = rs
		} else {
			if cRank >= MaxBroadcastRank {
				return BroadcastSpec{}, false, errors.Errorf("broadcast rank %d (collapsed >%d) exceeds maximum supported rank %d", rank, MaxBroadcastRank, MaxBroadcastRank)
			}
			spec.Dims[cRank] = dim
			spec.LHSStrides[cRank] = ls
			spec.RHSStrides[cRank] = rs
			cRank++
		}
	}
	spec.Rank = uint32(cRank)
	return spec, true, nil
}

// DTypeSuffix returns the kernel symbol suffix for a compute dtype (e.g., Float32 -> "f32").
func DTypeSuffix(dt dtypes.DType) (string, bool) {
	switch dt {
	case dtypes.Bool:
		return "bool", true
	case dtypes.Int8:
		return "i8", true
	case dtypes.Int16:
		return "i16", true
	case dtypes.Int32:
		return "i32", true
	case dtypes.Int64:
		return "i64", true
	case dtypes.Uint8:
		return "u8", true
	case dtypes.Uint16:
		return "u16", true
	case dtypes.Uint32:
		return "u32", true
	case dtypes.Uint64:
		return "u64", true
	case dtypes.Float16:
		return "f16", true
	case dtypes.BFloat16:
		return "bf16", true
	case dtypes.Float32:
		return "f32", true
	case dtypes.Float64:
		return "f64", true
	case dtypes.Complex64:
		return "c64", true
	case dtypes.Complex128:
		return "c128", true
	default:
		return "", false
	}
}

// DefaultBlockSize is the default 1D CUDA thread block size for element-wise kernels.
const DefaultBlockSize uint32 = 256

// Grid1D computes ceil(n / blockSize) as a uint32 grid dimension.
func Grid1D(n uint64, blockSize uint32) uint32 {
	if n == 0 {
		return 0
	}
	bs := uint64(blockSize)
	return uint32((n + bs - 1) / bs)
}

type funcKey struct {
	module string
	kernel string
}

// Registry lazily loads embedded PTX modules into a single CUDA DeviceContext and caches
// CUmodule and CUfunction handles for fast, lock-free lookup on the hot path.
type Registry struct {
	devCtx *driver.DeviceContext

	funcs   sync.Map // funcKey -> driver.Function
	mu      sync.Mutex
	modules map[string]driver.Module
}

// NewRegistry creates a new PTX module/function cache bound to devCtx.
func NewRegistry(devCtx *driver.DeviceContext) *Registry {
	return &Registry{
		devCtx:  devCtx,
		modules: make(map[string]driver.Module),
	}
}

// GetFunctionInContext returns the cached CUfunction for (moduleName, kernelName), lazily loading
// the module if needed. Caller MUST already be executing inside devCtx.WithContext.
func (r *Registry) GetFunctionInContext(moduleName, kernelName string) (driver.Function, error) {
	key := funcKey{module: moduleName, kernel: kernelName}
	if v, ok := r.funcs.Load(key); ok {
		return v.(driver.Function), nil
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	if v, ok := r.funcs.Load(key); ok {
		return v.(driver.Function), nil
	}

	mod, ok := r.modules[moduleName]
	if !ok {
		img, exists := embeddedModules[moduleName]
		if !exists {
			return 0, errors.Errorf("ptx: unknown embedded module %q", moduleName)
		}
		var err error
		mod, err = r.devCtx.API().ModuleLoadData(img)
		if err != nil {
			return 0, errors.Wrapf(err, "ptx: loading module %q", moduleName)
		}
		r.modules[moduleName] = mod
	}

	fn, err := r.devCtx.API().ModuleGetFunction(mod, kernelName)
	if err != nil {
		return 0, errors.Wrapf(err, "ptx: resolving %s in module %q", kernelName, moduleName)
	}
	r.funcs.Store(key, fn)
	return fn, nil
}

// PreloadModulesInContext ensures all specified embedded PTX modules are loaded into the
// CUDA context (no-op for already-loaded modules). Called before cuStreamBeginCapture so
// cuModuleLoadDataEx never runs during stream capture.
func (r *Registry) PreloadModulesInContext(moduleNames []string) error {
	if len(moduleNames) == 0 {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, moduleName := range moduleNames {
		if (moduleName == ModuleQuantMMQ || moduleName == ModuleQuantRepack || moduleName == ModuleQuantFP4TC || moduleName == ModuleConv1DTC || moduleName == ModuleSDPAFA2 || moduleName == ModuleLinearAttnTC) && !r.devCtx.Info().SupportsInt8TensorCore() {
			continue
		}
		if moduleName == ModuleQuantFP4FP8 && !r.devCtx.Info().SupportsFP8TensorCore() {
			continue
		}
		if _, ok := r.modules[moduleName]; ok {
			continue
		}
		img, exists := embeddedModules[moduleName]
		if !exists {
			return errors.Errorf("ptx: unknown embedded module %q", moduleName)
		}
		mod, err := r.devCtx.API().ModuleLoadData(img)
		if err != nil {
			return errors.Wrapf(err, "ptx: preloading module %q", moduleName)
		}
		r.modules[moduleName] = mod
	}
	return nil
}

// UnloadAll unloads every loaded CUmodule from the CUDA context.
// Must be called before DeviceContext.Release().
func (r *Registry) UnloadAll() {
	if r == nil || r.devCtx == nil {
		return
	}
	r.mu.Lock()
	mods := make([]driver.Module, 0, len(r.modules))
	for _, m := range r.modules {
		mods = append(mods, m)
	}
	clear(r.modules)
	r.funcs.Clear()
	r.mu.Unlock()

	if len(mods) == 0 {
		return
	}
	_ = r.devCtx.WithContext(func() error {
		for _, m := range mods {
			_ = r.devCtx.API().ModuleUnload(m)
		}
		return nil
	})
}
