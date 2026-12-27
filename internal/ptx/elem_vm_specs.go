// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ptx

import (
	"math/bits"

	"github.com/gomlx/compute/dtypes"
)

// Limits synchronized with kernels/gomlx/elem_vm.cu.
const (
	ElemVMMaxInputs      = 12
	ElemVMMaxOutputs     = 6
	ElemVMMaxRegs        = 16
	ElemVMMaxInsts       = 48
	ElemVMMaxConsts      = 12
	ElemVMMultiMaxItems  = 24
	ElemVMMultiMaxIn     = 6
	ElemVMMultiMaxOut    = 4
	ElemVMSharedSlotMark = 0xFF
)

// Register-file compute domains for ElemVM (must match kernels/gomlx/elem_vm.cu).
// Every cluster executes in one concrete domain:
//   - ElemVMDomainF32: float32 registers (Float32, Float16, BFloat16, Bool)
//   - ElemVMDomainF64: float64 registers (Float64, Bool)
//   - ElemVMDomainI8..I64 / U8..U64: exact-width integer registers (matching int/uint + Bool)
//   - ElemVMDomainAny: compile-time wildcard for pure-Bool nodes before merging with a typed cluster.
const (
	ElemVMDomainF32 uint8 = 0
	ElemVMDomainF64 uint8 = 1
	ElemVMDomainI8  uint8 = 2
	ElemVMDomainI16 uint8 = 3
	ElemVMDomainI32 uint8 = 4
	ElemVMDomainI64 uint8 = 5
	ElemVMDomainU8  uint8 = 6
	ElemVMDomainU16 uint8 = 7
	ElemVMDomainU32 uint8 = 8
	ElemVMDomainU64 uint8 = 9

	ElemVMDomainAny uint8 = 0xFF
)

// ElemVMDomainSuffix returns the CUDA kernel suffix ("f32", "f64", "i8".."u64") for domain.
func ElemVMDomainSuffix(domain uint8) string {
	switch domain {
	case ElemVMDomainF32:
		return "f32"
	case ElemVMDomainF64:
		return "f64"
	case ElemVMDomainI8:
		return "i8"
	case ElemVMDomainI16:
		return "i16"
	case ElemVMDomainI32:
		return "i32"
	case ElemVMDomainI64:
		return "i64"
	case ElemVMDomainU8:
		return "u8"
	case ElemVMDomainU16:
		return "u16"
	case ElemVMDomainU32:
		return "u32"
	case ElemVMDomainU64:
		return "u64"
	default:
		return "f32"
	}
}

// ElemVMSingleKernelName returns the CUDA kernel entry point in ModuleElemVM
// for a single-tensor fusedElemVM in the given compute domain.
func ElemVMSingleKernelName(domain uint8) string {
	return "fused_elem_vm_" + ElemVMDomainSuffix(domain)
}

// ElemVMVecKernelName returns the vectorized CUDA kernel entry point in ModuleElemVM
// for a single-tensor fusedElemVM in the given compute domain.
func ElemVMVecKernelName(domain uint8) string {
	return "fused_elem_vm_vec_" + ElemVMDomainSuffix(domain)
}

// ElemVMVecWidth returns the vector width (elements per thread) of fused_elem_vm_vec_<domain>.
// Domains with 1/2/4-byte elements use 4; 8-byte domains (f64, i64, u64) use 2.
func ElemVMVecWidth(domain uint8) uint64 {
	switch domain {
	case ElemVMDomainF64, ElemVMDomainI64, ElemVMDomainU64:
		return 2
	default:
		return 4
	}
}

// ElemVMDTypeBytes returns the storage byte width for an ElemVMDType code.
func ElemVMDTypeBytes(dt uint8) uint64 {
	switch dt {
	case ElemVMDTypeBool, ElemVMDTypeI8, ElemVMDTypeU8:
		return 1
	case ElemVMDTypeF16, ElemVMDTypeBF16, ElemVMDTypeI16, ElemVMDTypeU16:
		return 2
	case ElemVMDTypeF32, ElemVMDTypeI32, ElemVMDTypeU32:
		return 4
	case ElemVMDTypeF64, ElemVMDTypeI64, ElemVMDTypeU64:
		return 8
	default:
		return 0
	}
}

// ElemVMMultiKernelName returns the CUDA kernel entry point in ModuleElemVM
// for a horizontally batched fusedMultiElemVM in the given compute domain.
func ElemVMMultiKernelName(domain uint8) string {
	return "fused_multi_tensor_vm_" + ElemVMDomainSuffix(domain)
}

// ElemVMReduceKernelName returns the CUDA kernel entry point in ModuleElemVMReduce
// for variant ("small", "warp", or "block") and the given compute domain.
func ElemVMReduceKernelName(variant string, domain uint8) string {
	return "fused_elem_vm_reduce_" + variant + "_" + ElemVMDomainSuffix(domain)
}

// Storage dtype codes for ElemVM inputs and outputs (must match enum ElemVMDType in elem_vm.cu).
const (
	ElemVMDTypeF32  uint8 = 0
	ElemVMDTypeBool uint8 = 1
	ElemVMDTypeF16  uint8 = 2
	ElemVMDTypeBF16 uint8 = 3
	ElemVMDTypeF64  uint8 = 4
	ElemVMDTypeI8   uint8 = 5
	ElemVMDTypeI16  uint8 = 6
	ElemVMDTypeI32  uint8 = 7
	ElemVMDTypeI64  uint8 = 8
	ElemVMDTypeU8   uint8 = 9
	ElemVMDTypeU16  uint8 = 10
	ElemVMDTypeU32  uint8 = 11
	ElemVMDTypeU64  uint8 = 12
)

// ElemVMDTypeCode maps supported compute dtypes to ElemVMDType codes.
func ElemVMDTypeCode(dt dtypes.DType) (uint8, bool) {
	switch dt {
	case dtypes.Float32:
		return ElemVMDTypeF32, true
	case dtypes.Bool:
		return ElemVMDTypeBool, true
	case dtypes.Float16:
		return ElemVMDTypeF16, true
	case dtypes.BFloat16:
		return ElemVMDTypeBF16, true
	case dtypes.Float64:
		return ElemVMDTypeF64, true
	case dtypes.Int8:
		return ElemVMDTypeI8, true
	case dtypes.Int16:
		return ElemVMDTypeI16, true
	case dtypes.Int32:
		return ElemVMDTypeI32, true
	case dtypes.Int64:
		return ElemVMDTypeI64, true
	case dtypes.Uint8:
		return ElemVMDTypeU8, true
	case dtypes.Uint16:
		return ElemVMDTypeU16, true
	case dtypes.Uint32:
		return ElemVMDTypeU32, true
	case dtypes.Uint64:
		return ElemVMDTypeU64, true
	default:
		return 0, false
	}
}

// Input broadcast modes (must match enum ElemVMInMode in elem_vm.cu).
const (
	ElemVMModeFull   uint8 = 0 // in_idx = i
	ElemVMModeScalar uint8 = 1 // in_idx = 0
	ElemVMModeDiv        uint8 = 2 // in_idx = i / param1
	ElemVMModeMod        uint8 = 3 // in_idx = i % param1
	ElemVMModeDivMod     uint8 = 4 // in_idx = (i / param1) % param2
	ElemVMModeOuterInner uint8 = 5 // in_idx = (i / param2) * param1 + (i % param1) (e.g. [B,1,1,C]->[B,H,W,C])
)

// Bytecode opcodes (must match enum ElemVMOp in elem_vm.cu).
const (
	VMOpLoadInput   uint8 = 0
	VMOpLoadConst   uint8 = 1
	VMOpStoreOutput uint8 = 2
	VMOpCopy        uint8 = 3
	VMOpRoundF16    uint8 = 4
	VMOpRoundBF16   uint8 = 5

	VMOpNeg        uint8 = 10
	VMOpAbs        uint8 = 11
	VMOpSign       uint8 = 12
	VMOpSqrt       uint8 = 13
	VMOpRsqrt      uint8 = 14
	VMOpExp        uint8 = 15
	VMOpExpm1      uint8 = 16
	VMOpLog        uint8 = 17
	VMOpLog1p      uint8 = 18
	VMOpSin        uint8 = 19
	VMOpCos        uint8 = 20
	VMOpTanh       uint8 = 21
	VMOpSigmoid    uint8 = 22
	VMOpRelu       uint8 = 23
	VMOpSilu       uint8 = 24
	VMOpFloor      uint8 = 25
	VMOpCeil       uint8 = 26
	VMOpRound      uint8 = 27
	VMOpErf        uint8 = 28
	VMOpLogicalNot uint8 = 29
	VMOpToBool     uint8 = 30
	VMOpIsFinite   uint8 = 31
	VMOpIsNaN      uint8 = 32
	VMOpBitNot     uint8 = 33
	VMOpBitCount   uint8 = 34
	VMOpClz        uint8 = 35
	VMOpSoftplus   uint8 = 36
	VMOpRelu2      uint8 = 37

	VMOpAdd   uint8 = 40
	VMOpSub   uint8 = 41
	VMOpMul   uint8 = 42
	VMOpDiv   uint8 = 43
	VMOpMax   uint8 = 44
	VMOpMin   uint8 = 45
	VMOpPow   uint8 = 46
	VMOpRem   uint8 = 47
	VMOpAtan2 uint8 = 48

	VMOpEq     uint8 = 50
	VMOpNe     uint8 = 51
	VMOpGt     uint8 = 52
	VMOpGe     uint8 = 53
	VMOpLt     uint8 = 54
	VMOpLe     uint8 = 55
	VMOpLogAnd uint8 = 56
	VMOpLogOr  uint8 = 57
	VMOpLogXor uint8 = 58

	VMOpWhere uint8 = 60
	VMOpClamp uint8 = 61

	VMOpBitAnd   uint8 = 65
	VMOpBitOr    uint8 = 66
	VMOpBitXor   uint8 = 67
	VMOpShl      uint8 = 68
	VMOpShrArith uint8 = 69
	VMOpShrLog   uint8 = 70
)

// EncodeElemVMInst packs a single 32-bit ElemVM bytecode instruction.
// For ternary ops (VMOpWhere, VMOpClamp), pass src1 = (regB & 0xF) | ((regC & 0xF) << 4).
func EncodeElemVMInst(op, dst, src0, src1 uint8) uint32 {
	return uint32(op) | (uint32(dst) << 8) | (uint32(src0) << 16) | (uint32(src1) << 24)
}

// MagicDivU32 computes (mul, shift) for exact unsigned 32-bit division by any d >= 1:
//   - If d <= 1: returns (0, 0); device fast_div_u32 returns n.
//   - If d >= 2: for all n in [0, 0xFFFFFFFF],
//     t = umulhi(mul, n); q = (t + ((n - t) >> 1)) >> (shift - 1) == n / d,
//     r = n - q * d == n % d.
func MagicDivU32(d uint32) (mul uint32, shift uint8) {
	if d <= 1 {
		return 0, 0
	}
	p := uint32(bits.Len32(d - 1))
	rem := (uint64(1) << p) - uint64(d)
	m := ((rem << 32) / uint64(d)) + 1
	return uint32(m), uint8(p)
}

// ElemVMProgram matches struct ElemVMProgram in kernels/gomlx/elem_vm.cu (536 bytes).
// Consts stores raw bit-encoded inline scalar constants for the program's Domain:
//   - F32 domain: uint64(math.Float32bits(f))
//   - F64 domain: math.Float64bits(d)
//   - Signed int domain: uint64(int64(v)) (sign-extended)
//   - Unsigned int domain: uint64(v) (zero-extended)
//
// InMul1/InShift1 and InMul2/InShift2 hold precomputed MagicDivU32 reciprocals for
// InParam1 and InParam2 so GPU div/mod indexing executes in ~4 cycles via __umulhi.
type ElemVMProgram struct {
	Consts    [ElemVMMaxConsts]uint64
	Insts     [ElemVMMaxInsts]uint32
	InParam1  [ElemVMMaxInputs]uint32
	InParam2  [ElemVMMaxInputs]uint32
	InMul1    [ElemVMMaxInputs]uint32
	InMul2    [ElemVMMaxInputs]uint32
	InShift1  [ElemVMMaxInputs]uint8
	InShift2  [ElemVMMaxInputs]uint8
	InDTypes  [ElemVMMaxInputs]uint8
	InModes   [ElemVMMaxInputs]uint8
	OutDTypes [ElemVMMaxOutputs]uint8
	NumInsts  uint8
	Domain    uint8
}

// ElemVMPtrs matches struct ElemVMPtrs in kernels/gomlx/elem_vm.cu (144 bytes).
type ElemVMPtrs struct {
	InPtrs  [ElemVMMaxInputs]uint64
	OutPtrs [ElemVMMaxOutputs]uint64
}

// ElemVMMultiItem matches struct ElemVMMultiItem in kernels/gomlx/elem_vm.cu (88 bytes).
type ElemVMMultiItem struct {
	InPtrs   [ElemVMMultiMaxIn]uint64
	OutPtrs  [ElemVMMultiMaxOut]uint64
	N        uint32
	BlockEnd uint32
}

// ElemVMMultiBatch matches struct ElemVMMultiBatch in kernels/gomlx/elem_vm.cu (2224 bytes).
type ElemVMMultiBatch struct {
	SharedInPtrs [ElemVMMaxInputs]uint64
	VarSlotMap   [ElemVMMaxInputs]uint8
	NumItems     uint32
	Items        [ElemVMMultiMaxItems]ElemVMMultiItem
}
