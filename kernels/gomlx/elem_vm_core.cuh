// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Shared bytecode definitions, indexing helpers, and templated per-domain register-VM
// interpreters used by both `elem_vm.cu` (pointwise / multi-tensor) and `elem_vm_reduce.cu`
// (fused ElemVM -> Reduce across all non-complex GoMLX dtypes and all reduction ops).

#pragma once

#include "common.cuh"

static constexpr uint32_t ELEM_VM_MAX_INPUTS      = 12;
static constexpr uint32_t ELEM_VM_MAX_OUTPUTS     = 6;
static constexpr uint32_t ELEM_VM_MAX_REGS        = 16;
static constexpr uint32_t ELEM_VM_MAX_INSTS       = 48;
static constexpr uint32_t ELEM_VM_MAX_CONSTS      = 12;
static constexpr uint32_t ELEM_VM_MULTI_MAX_ITEMS = 24;
static constexpr uint32_t ELEM_VM_MULTI_MAX_IN    = 6;
static constexpr uint32_t ELEM_VM_MULTI_MAX_OUT   = 4;

// Input/output storage dtypes (must stay synchronized with internal/ptx/elem_vm_specs.go).
enum ElemVMDType : uint8_t {
    ELEM_VM_DT_F32  = 0,
    ELEM_VM_DT_BOOL = 1,
    ELEM_VM_DT_F16  = 2,
    ELEM_VM_DT_BF16 = 3,
    ELEM_VM_DT_F64  = 4,
    ELEM_VM_DT_I8   = 5,
    ELEM_VM_DT_I16  = 6,
    ELEM_VM_DT_I32  = 7,
    ELEM_VM_DT_I64  = 8,
    ELEM_VM_DT_U8   = 9,
    ELEM_VM_DT_U16  = 10,
    ELEM_VM_DT_U32  = 11,
    ELEM_VM_DT_U64  = 12,
};

// Input indexing / broadcast modes (must stay synchronized with internal/ptx/elem_vm_specs.go).
enum ElemVMInMode : uint8_t {
    ELEM_VM_MODE_FULL    = 0, // in_idx = i
    ELEM_VM_MODE_SCALAR  = 1, // in_idx = 0
    ELEM_VM_MODE_DIV         = 2, // in_idx = i / param1
    ELEM_VM_MODE_MOD         = 3, // in_idx = i % param1
    ELEM_VM_MODE_DIV_MOD     = 4, // in_idx = (i / param1) % param2
    ELEM_VM_MODE_OUTER_INNER = 5, // in_idx = (i / param2) * param1 + (i % param1)
};

// Bytecode opcodes (must stay synchronized with internal/ptx/elem_vm_specs.go).
enum ElemVMOp : uint8_t {
    // Memory, constants, and register conversions
    VM_OP_LOAD_INPUT   = 0,  // r[dst] = load(input[src0], idx)
    VM_OP_LOAD_CONST   = 1,  // r[dst] = decode_const(prog.consts[src0])
    VM_OP_STORE_OUTPUT = 2,  // store(output[dst], idx, r[src0])
    VM_OP_COPY         = 3,  // r[dst] = r[src0]
    VM_OP_ROUND_F16    = 4,  // r[dst] = f16_to_f32(f32_to_f16(r[src0]))  (f32 domain)
    VM_OP_ROUND_BF16   = 5,  // r[dst] = bf16_to_f32(f32_to_bf16(r[src0])) (f32 domain)

    // Unary ops: r[dst] = f(r[src0])
    VM_OP_NEG          = 10,
    VM_OP_ABS          = 11,
    VM_OP_SIGN         = 12,
    VM_OP_SQRT         = 13,
    VM_OP_RSQRT        = 14,
    VM_OP_EXP          = 15,
    VM_OP_EXPM1        = 16,
    VM_OP_LOG          = 17,
    VM_OP_LOG1P        = 18,
    VM_OP_SIN          = 19,
    VM_OP_COS          = 20,
    VM_OP_TANH         = 21,
    VM_OP_SIGMOID      = 22, // 1 / (1 + exp(-x))
    VM_OP_RELU         = 23, // x > 0 ? x : 0 (NaN-propagating)
    VM_OP_SILU         = 24, // x / (1 + exp(-x))
    VM_OP_FLOOR        = 25,
    VM_OP_CEIL         = 26,
    VM_OP_ROUND        = 27,
    VM_OP_ERF          = 28,
    VM_OP_LOGICAL_NOT  = 29, // (x == 0) ? 1 : 0
    VM_OP_TO_BOOL      = 30, // (x != 0) ? 1 : 0
    VM_OP_IS_FINITE    = 31, // isfinite(x) ? 1 : 0 (float domains)
    VM_OP_IS_NAN       = 32, // isnan(x) ? 1 : 0    (float domains)
    VM_OP_BIT_NOT      = 33, // ~x                  (int/uint domains)
    VM_OP_BIT_COUNT    = 34, // popcount(x)         (int/uint domains)
    VM_OP_CLZ          = 35, // clz(x)              (int/uint domains)
    VM_OP_SOFTPLUS     = 36, // log(1 + exp(x))     (float domains, beta=1)
    VM_OP_RELU2        = 37, // max(x, 0)^2         (float domains, NaN-propagating)

    // Binary arithmetic ops: r[dst] = f(r[src0], r[src1])
    VM_OP_ADD          = 40,
    VM_OP_SUB          = 41,
    VM_OP_MUL          = 42,
    VM_OP_DIV          = 43,
    VM_OP_MAX          = 44, // NaN-propagating for floats
    VM_OP_MIN          = 45, // NaN-propagating for floats
    VM_OP_POW          = 46,
    VM_OP_REM          = 47,
    VM_OP_ATAN2        = 48, // float domains

    // Comparisons & logical ops: r[dst] = cond ? 1 : 0
    VM_OP_EQ           = 50,
    VM_OP_NE           = 51,
    VM_OP_GT           = 52,
    VM_OP_GE           = 53,
    VM_OP_LT           = 54,
    VM_OP_LE           = 55,
    VM_OP_LOG_AND      = 56,
    VM_OP_LOG_OR       = 57,
    VM_OP_LOG_XOR      = 58,

    // Ternary ops: arg0 = r[src0], arg1 = r[src1 & 0xF], arg2 = r[(src1 >> 4) & 0xF]
    VM_OP_WHERE        = 60, // (arg0 != 0) ? arg1 : arg2
    VM_OP_CLAMP        = 61, // clamp(lo=arg0, x=arg1, hi=arg2)

    // Integer bitwise & shift ops
    VM_OP_BIT_AND      = 65,
    VM_OP_BIT_OR       = 66,
    VM_OP_BIT_XOR      = 67,
    VM_OP_SHL          = 68,
    VM_OP_SHR_ARITH    = 69,
    VM_OP_SHR_LOG      = 70,
};

// Fixed-size bytecode program passed by value in kernel parameter space (536 bytes).
struct ElemVMProgram {
    uint64_t consts[ELEM_VM_MAX_CONSTS];      //  96 B
    uint32_t insts[ELEM_VM_MAX_INSTS];        // 192 B
    uint32_t in_param1[ELEM_VM_MAX_INPUTS];   //  48 B
    uint32_t in_param2[ELEM_VM_MAX_INPUTS];   //  48 B
    uint32_t in_mul1[ELEM_VM_MAX_INPUTS];     //  48 B (MagicDivU32 multiplier for in_param1)
    uint32_t in_mul2[ELEM_VM_MAX_INPUTS];     //  48 B (MagicDivU32 multiplier for in_param2)
    uint8_t  in_shift1[ELEM_VM_MAX_INPUTS];   //  12 B (MagicDivU32 shift for in_param1)
    uint8_t  in_shift2[ELEM_VM_MAX_INPUTS];   //  12 B (MagicDivU32 shift for in_param2)
    uint8_t  in_dtypes[ELEM_VM_MAX_INPUTS];   //  12 B
    uint8_t  in_modes[ELEM_VM_MAX_INPUTS];    //  12 B
    uint8_t  out_dtypes[ELEM_VM_MAX_OUTPUTS]; //   6 B
    uint8_t  num_insts;                       //   1 B
    uint8_t  domain;                          //   1 B
};
static_assert(sizeof(ElemVMProgram) == 536, "ElemVMProgram size must match Go ptx.ElemVMProgram");

// Single-tensor pointer table passed by value (144 bytes).
struct ElemVMPtrs {
    uint64_t in_ptrs[ELEM_VM_MAX_INPUTS];     // 96 B
    uint64_t out_ptrs[ELEM_VM_MAX_OUTPUTS];   // 48 B
};
static_assert(sizeof(ElemVMPtrs) == 144, "ElemVMPtrs size must match Go ptx.ElemVMPtrs");

// Per-tensor descriptor inside a horizontal multi-tensor batch (88 bytes).
struct ElemVMMultiItem {
    uint64_t in_ptrs[ELEM_VM_MULTI_MAX_IN];   // 48 B
    uint64_t out_ptrs[ELEM_VM_MULTI_MAX_OUT]; // 32 B
    uint32_t n;                               //  4 B
    uint32_t block_end;                       //  4 B (exclusive prefix sum of 256-thread blocks)
};
static_assert(sizeof(ElemVMMultiItem) == 88, "ElemVMMultiItem size must match Go ptx.ElemVMMultiItem");

// Multi-tensor batch descriptor passed by value (2,224 bytes).
struct ElemVMMultiBatch {
    uint64_t        shared_in_ptrs[ELEM_VM_MAX_INPUTS]; //   96 B
    uint8_t         var_slot_map[ELEM_VM_MAX_INPUTS];   //   12 B (0xFF => shared, else index in item.in_ptrs)
    uint32_t        num_items;                          //    4 B
    ElemVMMultiItem items[ELEM_VM_MULTI_MAX_ITEMS];     // 2112 B
};
static_assert(sizeof(ElemVMMultiBatch) == 2224, "ElemVMMultiBatch size must match Go ptx.ElemVMMultiBatch");

__device__ __forceinline__ uint32_t fast_div_u32(uint32_t n, uint32_t mul, uint8_t shift) {
    if (shift == 0U) return n;
    uint32_t t = __umulhi(mul, n);
    return (t + ((n - t) >> 1)) >> (shift - 1U);
}

__device__ __forceinline__ uint64_t elem_vm_input_index(uint64_t i, const ElemVMProgram& prog, uint8_t slot) {
    const uint8_t mode = prog.in_modes[slot];
    switch (mode) {
        case ELEM_VM_MODE_FULL:    return i;
        case ELEM_VM_MODE_SCALAR:  return 0;
        case ELEM_VM_MODE_DIV: {
            if (i <= 0xFFFFFFFFULL) {
                return static_cast<uint64_t>(fast_div_u32(static_cast<uint32_t>(i), prog.in_mul1[slot], prog.in_shift1[slot]));
            }
            return i / prog.in_param1[slot];
        }
        case ELEM_VM_MODE_MOD: {
            const uint32_t p1 = prog.in_param1[slot];
            if (i <= 0xFFFFFFFFULL) {
                uint32_t u = static_cast<uint32_t>(i);
                uint32_t q = fast_div_u32(u, prog.in_mul1[slot], prog.in_shift1[slot]);
                return static_cast<uint64_t>(u - q * p1);
            }
            return i % p1;
        }
        case ELEM_VM_MODE_DIV_MOD: {
            const uint32_t p1 = prog.in_param1[slot];
            const uint32_t p2 = prog.in_param2[slot];
            if (i <= 0xFFFFFFFFULL) {
                uint32_t q1 = fast_div_u32(static_cast<uint32_t>(i), prog.in_mul1[slot], prog.in_shift1[slot]);
                uint32_t q2 = fast_div_u32(q1, prog.in_mul2[slot], prog.in_shift2[slot]);
                return static_cast<uint64_t>(q1 - q2 * p2);
            }
            return (i / p1) % p2;
        }
        case ELEM_VM_MODE_OUTER_INNER: {
            const uint32_t p1 = prog.in_param1[slot];
            const uint32_t p2 = prog.in_param2[slot];
            if (i <= 0xFFFFFFFFULL) {
                uint32_t u = static_cast<uint32_t>(i);
                uint32_t outer = fast_div_u32(u, prog.in_mul2[slot], prog.in_shift2[slot]);
                uint32_t q1 = fast_div_u32(u, prog.in_mul1[slot], prog.in_shift1[slot]);
                uint32_t inner = u - q1 * p1;
                return static_cast<uint64_t>(outer) * p1 + inner;
            }
            return (i / p2) * p1 + (i % p1);
        }
        default:
            return i;
    }
}

struct SinglePtrResolver {
    const ElemVMPtrs& ptrs;
    __device__ __forceinline__ uint64_t in_ptr(uint8_t slot) const { return ptrs.in_ptrs[slot]; }
    __device__ __forceinline__ uint64_t out_ptr(uint8_t slot) const { return ptrs.out_ptrs[slot]; }
};

struct MultiPtrResolver {
    const ElemVMMultiBatch& batch;
    const ElemVMMultiItem& item;
    __device__ __forceinline__ uint64_t in_ptr(uint8_t slot) const {
        uint8_t m = batch.var_slot_map[slot];
        return (m == 0xFFU) ? batch.shared_in_ptrs[slot] : item.in_ptrs[m];
    }
    __device__ __forceinline__ uint64_t out_ptr(uint8_t slot) const { return item.out_ptrs[slot]; }
};

// ============================================================================
// Domain 0: Float32 / Float16 / BFloat16 / Bool (float32 register file)
// ============================================================================

__device__ __forceinline__ float elem_vm_load_f32(uint64_t ptr, uint64_t idx, uint8_t dtype) {
    switch (dtype) {
        case ELEM_VM_DT_F32:  return reinterpret_cast<const float*>(ptr)[idx];
        case ELEM_VM_DT_BOOL: return reinterpret_cast<const uint8_t*>(ptr)[idx] != 0 ? 1.0f : 0.0f;
        case ELEM_VM_DT_F16:  return f16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
        case ELEM_VM_DT_BF16: return bf16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
        default:              return 0.0f;
    }
}

__device__ __forceinline__ void elem_vm_store_f32(uint64_t ptr, uint64_t idx, float val, uint8_t dtype) {
    switch (dtype) {
        case ELEM_VM_DT_F32:
            reinterpret_cast<float*>(ptr)[idx] = val;
            return;
        case ELEM_VM_DT_BOOL:
            reinterpret_cast<uint8_t*>(ptr)[idx] = (val != 0.0f) ? 1 : 0;
            return;
        case ELEM_VM_DT_F16:
            reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_f16(val);
            return;
        case ELEM_VM_DT_BF16:
            reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16(val);
            return;
        default:
            return;
    }
}

template <typename Resolver, bool RET_REG = false>
__device__ __forceinline__ float elem_vm_exec_f32(
    const ElemVMProgram& prog,
    uint64_t i,
    const Resolver& res,
    uint8_t ret_reg = 0
) {
    float r[ELEM_VM_MAX_REGS];
    const uint32_t num_insts = prog.num_insts;
    for (uint32_t pc = 0; pc < num_insts; ++pc) {
        const uint32_t inst = prog.insts[pc];
        const uint8_t op   = static_cast<uint8_t>(inst & 0xFFU);
        const uint8_t dst  = static_cast<uint8_t>((inst >> 8) & 0xFFU);
        const uint8_t src0 = static_cast<uint8_t>((inst >> 16) & 0xFFU);
        const uint8_t src1 = static_cast<uint8_t>((inst >> 24) & 0xFFU);

        switch (op) {
            case VM_OP_LOAD_INPUT: {
                uint64_t idx = elem_vm_input_index(i, prog, src0);
                r[dst] = elem_vm_load_f32(res.in_ptr(src0), idx, prog.in_dtypes[src0]);
                break;
            }
            case VM_OP_LOAD_CONST:
                r[dst] = __uint_as_float(static_cast<uint32_t>(prog.consts[src0]));
                break;
            case VM_OP_STORE_OUTPUT:
                elem_vm_store_f32(res.out_ptr(dst), i, r[src0], prog.out_dtypes[dst]);
                break;
            case VM_OP_COPY:       r[dst] = r[src0]; break;
            case VM_OP_ROUND_F16:  r[dst] = f16_to_f32(f32_to_f16(r[src0])); break;
            case VM_OP_ROUND_BF16: r[dst] = bf16_to_f32(f32_to_bf16(r[src0])); break;

            // --- Unary ops ---
            case VM_OP_NEG:         r[dst] = -r[src0]; break;
            case VM_OP_ABS:         r[dst] = fabsf(r[src0]); break;
            case VM_OP_SIGN: {
                float x = r[src0];
                r[dst] = isnan(x) ? x : (x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f));
                break;
            }
            case VM_OP_SQRT:        r[dst] = sqrtf(r[src0]); break;
            case VM_OP_RSQRT:       r[dst] = rsqrtf(r[src0]); break;
            case VM_OP_EXP:         r[dst] = expf(r[src0]); break;
            case VM_OP_EXPM1:       r[dst] = expm1f(r[src0]); break;
            case VM_OP_LOG:         r[dst] = logf(r[src0]); break;
            case VM_OP_LOG1P:       r[dst] = log1pf(r[src0]); break;
            case VM_OP_SIN:         r[dst] = sinf(r[src0]); break;
            case VM_OP_COS:         r[dst] = cosf(r[src0]); break;
            case VM_OP_TANH:        r[dst] = tanhf(r[src0]); break;
            case VM_OP_SIGMOID:     r[dst] = 1.0f / (1.0f + expf(-r[src0])); break;
            case VM_OP_RELU: {
                float x = r[src0];
                r[dst] = isnan(x) ? x : (x > 0.0f ? x : 0.0f);
                break;
            }
            case VM_OP_SILU: {
                float x = r[src0];
                r[dst] = x / (1.0f + expf(-x));
                break;
            }
            case VM_OP_SOFTPLUS: {
                float x = r[src0];
                r[dst] = (x > 0.0f) ? (x + log1pf(expf(-x))) : log1pf(expf(x));
                break;
            }
            case VM_OP_RELU2: {
                float x = r[src0];
                float a = isnan(x) ? x : (x > 0.0f ? x : 0.0f);
                r[dst] = a * a;
                break;
            }
            case VM_OP_FLOOR:       r[dst] = floorf(r[src0]); break;
            case VM_OP_CEIL:        r[dst] = ceilf(r[src0]); break;
            case VM_OP_ROUND:       r[dst] = rintf(r[src0]); break;
            case VM_OP_ERF:         r[dst] = erff(r[src0]); break;
            case VM_OP_LOGICAL_NOT: r[dst] = (r[src0] == 0.0f) ? 1.0f : 0.0f; break;
            case VM_OP_TO_BOOL:     r[dst] = (r[src0] != 0.0f) ? 1.0f : 0.0f; break;
            case VM_OP_IS_FINITE:   r[dst] = isfinite(r[src0]) ? 1.0f : 0.0f; break;
            case VM_OP_IS_NAN:      r[dst] = isnan(r[src0]) ? 1.0f : 0.0f; break;

            // --- Binary arithmetic ops ---
            case VM_OP_ADD: r[dst] = r[src0] + r[src1]; break;
            case VM_OP_SUB: r[dst] = r[src0] - r[src1]; break;
            case VM_OP_MUL: r[dst] = r[src0] * r[src1]; break;
            case VM_OP_DIV: r[dst] = r[src0] / r[src1]; break;
            case VM_OP_MAX: {
                float a = r[src0], b = r[src1];
                r[dst] = (isnan(a) || isnan(b)) ? NAN : (a > b ? a : b);
                break;
            }
            case VM_OP_MIN: {
                float a = r[src0], b = r[src1];
                r[dst] = (isnan(a) || isnan(b)) ? NAN : (a < b ? a : b);
                break;
            }
            case VM_OP_POW:   r[dst] = powf(r[src0], r[src1]); break;
            case VM_OP_REM:   r[dst] = fmodf(r[src0], r[src1]); break;
            case VM_OP_ATAN2: r[dst] = atan2f(r[src0], r[src1]); break;

            // --- Comparisons & logical ops ---
            case VM_OP_EQ:      r[dst] = (r[src0] == r[src1]) ? 1.0f : 0.0f; break;
            case VM_OP_NE:      r[dst] = (r[src0] != r[src1]) ? 1.0f : 0.0f; break;
            case VM_OP_GT:      r[dst] = (r[src0] >  r[src1]) ? 1.0f : 0.0f; break;
            case VM_OP_GE:      r[dst] = (r[src0] >= r[src1]) ? 1.0f : 0.0f; break;
            case VM_OP_LT:      r[dst] = (r[src0] <  r[src1]) ? 1.0f : 0.0f; break;
            case VM_OP_LE:      r[dst] = (r[src0] <= r[src1]) ? 1.0f : 0.0f; break;
            case VM_OP_LOG_AND: r[dst] = ((r[src0] != 0.0f) && (r[src1] != 0.0f)) ? 1.0f : 0.0f; break;
            case VM_OP_LOG_OR:  r[dst] = ((r[src0] != 0.0f) || (r[src1] != 0.0f)) ? 1.0f : 0.0f; break;
            case VM_OP_LOG_XOR: r[dst] = ((r[src0] != 0.0f) != (r[src1] != 0.0f)) ? 1.0f : 0.0f; break;

            // --- Ternary ops ---
            case VM_OP_WHERE: {
                const uint8_t rb = src1 & 0xFU;
                const uint8_t rc = (src1 >> 4) & 0xFU;
                r[dst] = (r[src0] != 0.0f) ? r[rb] : r[rc];
                break;
            }
            case VM_OP_CLAMP: {
                const uint8_t rx = src1 & 0xFU;
                const uint8_t rh = (src1 >> 4) & 0xFU;
                float lo = r[src0], x = r[rx], hi = r[rh];
                r[dst] = (isnan(lo) || isnan(x) || isnan(hi)) ? NAN : (x < lo ? lo : (x > hi ? hi : x));
                break;
            }
            default:
                break;
        }
    }
    if constexpr (RET_REG) {
        return r[ret_reg];
    }
    return 0.0f;
}

// ============================================================================
// Domain 1: Float64 / Bool (float64 register file)
// ============================================================================

__device__ __forceinline__ double elem_vm_load_f64(uint64_t ptr, uint64_t idx, uint8_t dtype) {
    if (dtype == ELEM_VM_DT_BOOL) {
        return reinterpret_cast<const uint8_t*>(ptr)[idx] != 0 ? 1.0 : 0.0;
    }
    return reinterpret_cast<const double*>(ptr)[idx];
}

__device__ __forceinline__ void elem_vm_store_f64(uint64_t ptr, uint64_t idx, double val, uint8_t dtype) {
    if (dtype == ELEM_VM_DT_BOOL) {
        reinterpret_cast<uint8_t*>(ptr)[idx] = (val != 0.0) ? 1 : 0;
        return;
    }
    reinterpret_cast<double*>(ptr)[idx] = val;
}

template <typename Resolver, bool RET_REG = false>
__device__ __forceinline__ double elem_vm_exec_f64(
    const ElemVMProgram& prog,
    uint64_t i,
    const Resolver& res,
    uint8_t ret_reg = 0
) {
    double r[ELEM_VM_MAX_REGS];
    const uint32_t num_insts = prog.num_insts;
    for (uint32_t pc = 0; pc < num_insts; ++pc) {
        const uint32_t inst = prog.insts[pc];
        const uint8_t op   = static_cast<uint8_t>(inst & 0xFFU);
        const uint8_t dst  = static_cast<uint8_t>((inst >> 8) & 0xFFU);
        const uint8_t src0 = static_cast<uint8_t>((inst >> 16) & 0xFFU);
        const uint8_t src1 = static_cast<uint8_t>((inst >> 24) & 0xFFU);

        switch (op) {
            case VM_OP_LOAD_INPUT: {
                uint64_t idx = elem_vm_input_index(i, prog, src0);
                r[dst] = elem_vm_load_f64(res.in_ptr(src0), idx, prog.in_dtypes[src0]);
                break;
            }
            case VM_OP_LOAD_CONST:
                r[dst] = __longlong_as_double(static_cast<long long>(prog.consts[src0]));
                break;
            case VM_OP_STORE_OUTPUT:
                elem_vm_store_f64(res.out_ptr(dst), i, r[src0], prog.out_dtypes[dst]);
                break;
            case VM_OP_COPY: r[dst] = r[src0]; break;

            // --- Unary ops ---
            case VM_OP_NEG:         r[dst] = -r[src0]; break;
            case VM_OP_ABS:         r[dst] = fabs(r[src0]); break;
            case VM_OP_SIGN: {
                double x = r[src0];
                r[dst] = isnan(x) ? x : (x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0));
                break;
            }
            case VM_OP_SQRT:        r[dst] = sqrt(r[src0]); break;
            case VM_OP_RSQRT:       r[dst] = rsqrt(r[src0]); break;
            case VM_OP_EXP:         r[dst] = exp(r[src0]); break;
            case VM_OP_EXPM1:       r[dst] = expm1(r[src0]); break;
            case VM_OP_LOG:         r[dst] = log(r[src0]); break;
            case VM_OP_LOG1P:       r[dst] = log1p(r[src0]); break;
            case VM_OP_SIN:         r[dst] = sin(r[src0]); break;
            case VM_OP_COS:         r[dst] = cos(r[src0]); break;
            case VM_OP_TANH:        r[dst] = tanh(r[src0]); break;
            case VM_OP_SIGMOID:     r[dst] = 1.0 / (1.0 + exp(-r[src0])); break;
            case VM_OP_RELU: {
                double x = r[src0];
                r[dst] = isnan(x) ? x : (x > 0.0 ? x : 0.0);
                break;
            }
            case VM_OP_SILU: {
                double x = r[src0];
                r[dst] = x / (1.0 + exp(-x));
                break;
            }
            case VM_OP_SOFTPLUS: {
                double x = r[src0];
                r[dst] = (x > 0.0) ? (x + log1p(exp(-x))) : log1p(exp(x));
                break;
            }
            case VM_OP_RELU2: {
                double x = r[src0];
                double a = isnan(x) ? x : (x > 0.0 ? x : 0.0);
                r[dst] = a * a;
                break;
            }
            case VM_OP_FLOOR:       r[dst] = floor(r[src0]); break;
            case VM_OP_CEIL:        r[dst] = ceil(r[src0]); break;
            case VM_OP_ROUND:       r[dst] = rint(r[src0]); break;
            case VM_OP_ERF:         r[dst] = erf(r[src0]); break;
            case VM_OP_LOGICAL_NOT: r[dst] = (r[src0] == 0.0) ? 1.0 : 0.0; break;
            case VM_OP_TO_BOOL:     r[dst] = (r[src0] != 0.0) ? 1.0 : 0.0; break;
            case VM_OP_IS_FINITE:   r[dst] = isfinite(r[src0]) ? 1.0 : 0.0; break;
            case VM_OP_IS_NAN:      r[dst] = isnan(r[src0]) ? 1.0 : 0.0; break;

            // --- Binary arithmetic ops ---
            case VM_OP_ADD: r[dst] = r[src0] + r[src1]; break;
            case VM_OP_SUB: r[dst] = r[src0] - r[src1]; break;
            case VM_OP_MUL: r[dst] = r[src0] * r[src1]; break;
            case VM_OP_DIV: r[dst] = r[src0] / r[src1]; break;
            case VM_OP_MAX: {
                double a = r[src0], b = r[src1];
                r[dst] = (isnan(a) || isnan(b)) ? static_cast<double>(NAN) : (a > b ? a : b);
                break;
            }
            case VM_OP_MIN: {
                double a = r[src0], b = r[src1];
                r[dst] = (isnan(a) || isnan(b)) ? static_cast<double>(NAN) : (a < b ? a : b);
                break;
            }
            case VM_OP_POW:   r[dst] = pow(r[src0], r[src1]); break;
            case VM_OP_REM:   r[dst] = fmod(r[src0], r[src1]); break;
            case VM_OP_ATAN2: r[dst] = atan2(r[src0], r[src1]); break;

            // --- Comparisons & logical ops ---
            case VM_OP_EQ:      r[dst] = (r[src0] == r[src1]) ? 1.0 : 0.0; break;
            case VM_OP_NE:      r[dst] = (r[src0] != r[src1]) ? 1.0 : 0.0; break;
            case VM_OP_GT:      r[dst] = (r[src0] >  r[src1]) ? 1.0 : 0.0; break;
            case VM_OP_GE:      r[dst] = (r[src0] >= r[src1]) ? 1.0 : 0.0; break;
            case VM_OP_LT:      r[dst] = (r[src0] <  r[src1]) ? 1.0 : 0.0; break;
            case VM_OP_LE:      r[dst] = (r[src0] <= r[src1]) ? 1.0 : 0.0; break;
            case VM_OP_LOG_AND: r[dst] = ((r[src0] != 0.0) && (r[src1] != 0.0)) ? 1.0 : 0.0; break;
            case VM_OP_LOG_OR:  r[dst] = ((r[src0] != 0.0) || (r[src1] != 0.0)) ? 1.0 : 0.0; break;
            case VM_OP_LOG_XOR: r[dst] = ((r[src0] != 0.0) != (r[src1] != 0.0)) ? 1.0 : 0.0; break;

            // --- Ternary ops ---
            case VM_OP_WHERE: {
                const uint8_t rb = src1 & 0xFU;
                const uint8_t rc = (src1 >> 4) & 0xFU;
                r[dst] = (r[src0] != 0.0) ? r[rb] : r[rc];
                break;
            }
            case VM_OP_CLAMP: {
                const uint8_t rx = src1 & 0xFU;
                const uint8_t rh = (src1 >> 4) & 0xFU;
                double lo = r[src0], x = r[rx], hi = r[rh];
                r[dst] = (isnan(lo) || isnan(x) || isnan(hi)) ? static_cast<double>(NAN) : (x < lo ? lo : (x > hi ? hi : x));
                break;
            }
            default:
                break;
        }
    }
    if constexpr (RET_REG) {
        return r[ret_reg];
    }
    return 0.0;
}

// ============================================================================
// Domains 2..9: Exact-Width Signed & Unsigned Integer Register Files (+ Bool)
// ============================================================================

template <typename T>
__device__ __forceinline__ T elem_vm_load_int(uint64_t ptr, uint64_t idx, uint8_t dtype) {
    if (dtype == ELEM_VM_DT_BOOL) {
        return reinterpret_cast<const uint8_t*>(ptr)[idx] != 0 ? static_cast<T>(1) : static_cast<T>(0);
    }
    return reinterpret_cast<const T*>(ptr)[idx];
}

template <typename T>
__device__ __forceinline__ void elem_vm_store_int(uint64_t ptr, uint64_t idx, T val, uint8_t dtype) {
    if (dtype == ELEM_VM_DT_BOOL) {
        reinterpret_cast<uint8_t*>(ptr)[idx] = (val != static_cast<T>(0)) ? 1 : 0;
        return;
    }
    reinterpret_cast<T*>(ptr)[idx] = val;
}

template <typename T, typename U, int BITS, bool SIGNED, typename Resolver, bool RET_REG = false>
__device__ __forceinline__ T elem_vm_exec_int(
    const ElemVMProgram& prog,
    uint64_t i,
    const Resolver& res,
    uint8_t ret_reg = 0
) {
    T r[ELEM_VM_MAX_REGS];
    const uint32_t num_insts = prog.num_insts;
    for (uint32_t pc = 0; pc < num_insts; ++pc) {
        const uint32_t inst = prog.insts[pc];
        const uint8_t op   = static_cast<uint8_t>(inst & 0xFFU);
        const uint8_t dst  = static_cast<uint8_t>((inst >> 8) & 0xFFU);
        const uint8_t src0 = static_cast<uint8_t>((inst >> 16) & 0xFFU);
        const uint8_t src1 = static_cast<uint8_t>((inst >> 24) & 0xFFU);

        switch (op) {
            case VM_OP_LOAD_INPUT: {
                uint64_t idx = elem_vm_input_index(i, prog, src0);
                r[dst] = elem_vm_load_int<T>(res.in_ptr(src0), idx, prog.in_dtypes[src0]);
                break;
            }
            case VM_OP_LOAD_CONST:
                r[dst] = static_cast<T>(prog.consts[src0]);
                break;
            case VM_OP_STORE_OUTPUT:
                elem_vm_store_int<T>(res.out_ptr(dst), i, r[src0], prog.out_dtypes[dst]);
                break;
            case VM_OP_COPY: r[dst] = r[src0]; break;

            // --- Unary integer & bool ops ---
            case VM_OP_NEG:
                r[dst] = static_cast<T>(-static_cast<U>(r[src0]));
                break;
            case VM_OP_ABS:
                if constexpr (SIGNED) {
                    r[dst] = (r[src0] < static_cast<T>(0)) ? static_cast<T>(-static_cast<U>(r[src0])) : r[src0];
                } else {
                    r[dst] = r[src0];
                }
                break;
            case VM_OP_SIGN:
                if constexpr (SIGNED) {
                    T x = r[src0];
                    r[dst] = (x > static_cast<T>(0)) ? static_cast<T>(1)
                           : ((x < static_cast<T>(0)) ? static_cast<T>(-1) : static_cast<T>(0));
                } else {
                    r[dst] = (r[src0] > static_cast<T>(0)) ? static_cast<T>(1) : static_cast<T>(0);
                }
                break;
            case VM_OP_BIT_NOT:
                r[dst] = static_cast<T>(~static_cast<U>(r[src0]));
                break;
            case VM_OP_BIT_COUNT: {
                U u = static_cast<U>(r[src0]);
                if constexpr (BITS <= 32) {
                    r[dst] = static_cast<T>(__popc(static_cast<uint32_t>(u)));
                } else {
                    r[dst] = static_cast<T>(__popcll(static_cast<unsigned long long>(u)));
                }
                break;
            }
            case VM_OP_CLZ: {
                U u = static_cast<U>(r[src0]);
                if (u == static_cast<U>(0)) {
                    r[dst] = static_cast<T>(BITS);
                } else if constexpr (BITS < 32) {
                    r[dst] = static_cast<T>(__clz(static_cast<uint32_t>(u)) - (32 - BITS));
                } else if constexpr (BITS == 32) {
                    r[dst] = static_cast<T>(__clz(static_cast<uint32_t>(u)));
                } else {
                    r[dst] = static_cast<T>(__clzll(static_cast<unsigned long long>(u)));
                }
                break;
            }
            case VM_OP_LOGICAL_NOT: r[dst] = (r[src0] == static_cast<T>(0)) ? static_cast<T>(1) : static_cast<T>(0); break;
            case VM_OP_TO_BOOL:     r[dst] = (r[src0] != static_cast<T>(0)) ? static_cast<T>(1) : static_cast<T>(0); break;

            // --- Binary arithmetic ops (exact 2's-complement wraparound via U) ---
            case VM_OP_ADD: r[dst] = static_cast<T>(static_cast<U>(r[src0]) + static_cast<U>(r[src1])); break;
            case VM_OP_SUB: r[dst] = static_cast<T>(static_cast<U>(r[src0]) - static_cast<U>(r[src1])); break;
            case VM_OP_MUL: r[dst] = static_cast<T>(static_cast<U>(r[src0]) * static_cast<U>(r[src1])); break;
            case VM_OP_DIV: r[dst] = static_cast<T>(r[src0] / r[src1]); break;
            case VM_OP_REM: r[dst] = static_cast<T>(r[src0] % r[src1]); break;
            case VM_OP_MAX: r[dst] = (r[src0] > r[src1]) ? r[src0] : r[src1]; break;
            case VM_OP_MIN: r[dst] = (r[src0] < r[src1]) ? r[src0] : r[src1]; break;
            case VM_OP_POW:
                if constexpr (SIGNED) {
                    r[dst] = ipow_signed<T>(r[src0], r[src1]);
                } else {
                    r[dst] = ipow_unsigned<T>(r[src0], r[src1]);
                }
                break;

            // --- Bitwise & shift ops ---
            case VM_OP_BIT_AND: r[dst] = static_cast<T>(static_cast<U>(r[src0]) & static_cast<U>(r[src1])); break;
            case VM_OP_BIT_OR:  r[dst] = static_cast<T>(static_cast<U>(r[src0]) | static_cast<U>(r[src1])); break;
            case VM_OP_BIT_XOR: r[dst] = static_cast<T>(static_cast<U>(r[src0]) ^ static_cast<U>(r[src1])); break;
            case VM_OP_SHL: {
                U sh = static_cast<U>(r[src1]);
                r[dst] = (sh >= static_cast<U>(BITS)) ? static_cast<T>(0) : static_cast<T>(static_cast<U>(r[src0]) << sh);
                break;
            }
            case VM_OP_SHR_ARITH: {
                U sh = static_cast<U>(r[src1]);
                if constexpr (SIGNED) {
                    if (sh >= static_cast<U>(BITS)) {
                        r[dst] = (r[src0] < static_cast<T>(0)) ? static_cast<T>(-1) : static_cast<T>(0);
                    } else {
                        r[dst] = static_cast<T>(r[src0] >> sh);
                    }
                } else {
                    r[dst] = (sh >= static_cast<U>(BITS)) ? static_cast<T>(0) : static_cast<T>(static_cast<U>(r[src0]) >> sh);
                }
                break;
            }
            case VM_OP_SHR_LOG: {
                U sh = static_cast<U>(r[src1]);
                r[dst] = (sh >= static_cast<U>(BITS)) ? static_cast<T>(0) : static_cast<T>(static_cast<U>(r[src0]) >> sh);
                break;
            }

            // --- Comparisons & logical ops ---
            case VM_OP_EQ:      r[dst] = (r[src0] == r[src1]) ? static_cast<T>(1) : static_cast<T>(0); break;
            case VM_OP_NE:      r[dst] = (r[src0] != r[src1]) ? static_cast<T>(1) : static_cast<T>(0); break;
            case VM_OP_GT:      r[dst] = (r[src0] >  r[src1]) ? static_cast<T>(1) : static_cast<T>(0); break;
            case VM_OP_GE:      r[dst] = (r[src0] >= r[src1]) ? static_cast<T>(1) : static_cast<T>(0); break;
            case VM_OP_LT:      r[dst] = (r[src0] <  r[src1]) ? static_cast<T>(1) : static_cast<T>(0); break;
            case VM_OP_LE:      r[dst] = (r[src0] <= r[src1]) ? static_cast<T>(1) : static_cast<T>(0); break;
            case VM_OP_LOG_AND: r[dst] = ((r[src0] != static_cast<T>(0)) && (r[src1] != static_cast<T>(0))) ? static_cast<T>(1) : static_cast<T>(0); break;
            case VM_OP_LOG_OR:  r[dst] = ((r[src0] != static_cast<T>(0)) || (r[src1] != static_cast<T>(0))) ? static_cast<T>(1) : static_cast<T>(0); break;
            case VM_OP_LOG_XOR: r[dst] = ((r[src0] != static_cast<T>(0)) != (r[src1] != static_cast<T>(0))) ? static_cast<T>(1) : static_cast<T>(0); break;

            // --- Ternary ops ---
            case VM_OP_WHERE: {
                const uint8_t rb = src1 & 0xFU;
                const uint8_t rc = (src1 >> 4) & 0xFU;
                r[dst] = (r[src0] != static_cast<T>(0)) ? r[rb] : r[rc];
                break;
            }
            case VM_OP_CLAMP: {
                const uint8_t rx = src1 & 0xFU;
                const uint8_t rh = (src1 >> 4) & 0xFU;
                T lo = r[src0], x = r[rx], hi = r[rh];
                r[dst] = (x < lo) ? lo : ((x > hi) ? hi : x);
                break;
            }
            default:
                break;
        }
    }
    if constexpr (RET_REG) {
        return r[ret_reg];
    }
    return static_cast<T>(0);
}

// ============================================================================
// Vectorized Register-VM Evaluators (All 10 Domains)
// ============================================================================
//
// Each thread evaluates VEC contiguous elements (i0, i0+1, ..., i0+VEC-1) per
// bytecode loop iteration (VEC=4 for 1/2/4-byte domains, VEC=2 for 8-byte domains).
// Preconditions guaranteed by the host launcher:
//   - i0 % VEC == 0 and i0 + VEC <= n
//   - Every FULL or MOD input pointer is aligned to VEC * elemBytes(in_dtype)
//   - Every output pointer is aligned to VEC * elemBytes(out_dtype)
//   - Every DIV, MOD, or DIV_MOD input satisfies in_param1 % VEC == 0
//     (so DIV/DIV_MOD are uniform across the VEC lanes and MOD stays VEC-aligned).

template <typename T, int VEC>
struct alignas(VEC * sizeof(T)) ElemVMVec {
    T v[VEC];
};

template <typename T, int VEC>
__device__ __forceinline__ ElemVMVec<T, VEC> elem_vm_splat(T s) {
    ElemVMVec<T, VEC> out;
    #pragma unroll
    for (int k = 0; k < VEC; ++k) {
        out.v[k] = s;
    }
    return out;
}

// --- Vectorized Domain 0: Float32 / Float16 / BFloat16 / Bool (VEC = 4) ---

__device__ __forceinline__ ElemVMVec<float, 4> elem_vm_load_f32_vec4(uint64_t ptr, uint64_t idx, uint8_t dtype) {
    ElemVMVec<float, 4> out;
    const uint64_t vidx = idx >> 2;
    switch (dtype) {
        case ELEM_VM_DT_F32: {
            const float4 f = reinterpret_cast<const float4*>(ptr)[vidx];
            out.v[0] = f.x; out.v[1] = f.y; out.v[2] = f.z; out.v[3] = f.w;
            return out;
        }
        case ELEM_VM_DT_BOOL: {
            const uint32_t raw = reinterpret_cast<const uint32_t*>(ptr)[vidx];
            out.v[0] = ((raw & 0xFFU) != 0U) ? 1.0f : 0.0f;
            out.v[1] = (((raw >> 8) & 0xFFU) != 0U) ? 1.0f : 0.0f;
            out.v[2] = (((raw >> 16) & 0xFFU) != 0U) ? 1.0f : 0.0f;
            out.v[3] = (((raw >> 24) & 0xFFU) != 0U) ? 1.0f : 0.0f;
            return out;
        }
        case ELEM_VM_DT_F16: {
            const uint2 raw = reinterpret_cast<const uint2*>(ptr)[vidx];
            out.v[0] = f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFU));
            out.v[1] = f16_to_f32(static_cast<uint16_t>(raw.x >> 16));
            out.v[2] = f16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFU));
            out.v[3] = f16_to_f32(static_cast<uint16_t>(raw.y >> 16));
            return out;
        }
        case ELEM_VM_DT_BF16: {
            const uint2 raw = reinterpret_cast<const uint2*>(ptr)[vidx];
            out.v[0] = bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFU));
            out.v[1] = bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
            out.v[2] = bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFU));
            out.v[3] = bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
            return out;
        }
        default:
            return elem_vm_splat<float, 4>(0.0f);
    }
}

__device__ __forceinline__ void elem_vm_store_f32_vec4(uint64_t ptr, uint64_t idx, const ElemVMVec<float, 4>& val, uint8_t dtype) {
    const uint64_t vidx = idx >> 2;
    switch (dtype) {
        case ELEM_VM_DT_F32:
            reinterpret_cast<float4*>(ptr)[vidx] = make_float4(val.v[0], val.v[1], val.v[2], val.v[3]);
            return;
        case ELEM_VM_DT_BOOL: {
            uint32_t raw = ((val.v[0] != 0.0f) ? 1U : 0U)
                         | (((val.v[1] != 0.0f) ? 1U : 0U) << 8)
                         | (((val.v[2] != 0.0f) ? 1U : 0U) << 16)
                         | (((val.v[3] != 0.0f) ? 1U : 0U) << 24);
            reinterpret_cast<uint32_t*>(ptr)[vidx] = raw;
            return;
        }
        case ELEM_VM_DT_F16: {
            uint2 raw;
            raw.x = static_cast<uint32_t>(f32_to_f16(val.v[0])) | (static_cast<uint32_t>(f32_to_f16(val.v[1])) << 16);
            raw.y = static_cast<uint32_t>(f32_to_f16(val.v[2])) | (static_cast<uint32_t>(f32_to_f16(val.v[3])) << 16);
            reinterpret_cast<uint2*>(ptr)[vidx] = raw;
            return;
        }
        case ELEM_VM_DT_BF16: {
            uint2 raw;
            raw.x = static_cast<uint32_t>(f32_to_bf16(val.v[0])) | (static_cast<uint32_t>(f32_to_bf16(val.v[1])) << 16);
            raw.y = static_cast<uint32_t>(f32_to_bf16(val.v[2])) | (static_cast<uint32_t>(f32_to_bf16(val.v[3])) << 16);
            reinterpret_cast<uint2*>(ptr)[vidx] = raw;
            return;
        }
        default:
            return;
    }
}

template <typename T>
struct ElemVMRegFile16 {
    T r[ELEM_VM_MAX_REGS];
    __device__ __forceinline__ T get(uint8_t idx) const { return r[idx]; }
    __device__ __forceinline__ void set(uint8_t idx, T v) { r[idx] = v; }
};

// Register-resident 8-slot register file (zero .local memory spilling on GPU!).
template <typename T>
struct ElemVMRegFile8 {
    T r0, r1, r2, r3, r4, r5, r6, r7;
    __device__ __forceinline__ T get(uint8_t idx) const {
        switch (idx & 7U) {
            case 0: return r0;
            case 1: return r1;
            case 2: return r2;
            case 3: return r3;
            case 4: return r4;
            case 5: return r5;
            case 6: return r6;
            default: return r7;
        }
    }
    __device__ __forceinline__ void set(uint8_t idx, T v) {
        switch (idx & 7U) {
            case 0: r0 = v; break;
            case 1: r1 = v; break;
            case 2: r2 = v; break;
            case 3: r3 = v; break;
            case 4: r4 = v; break;
            case 5: r5 = v; break;
            case 6: r6 = v; break;
            default: r7 = v; break;
        }
    }
};

template <typename Resolver, typename RegFile, bool RET_REG = false>
__device__ __forceinline__ ElemVMVec<float, 4> elem_vm_exec_f32_vec4_rf(
    const ElemVMProgram& prog,
    uint64_t i0,
    const Resolver& res,
    uint8_t ret_reg = 0
) {
    RegFile rf;
    const uint32_t num_insts = prog.num_insts;
    for (uint32_t pc = 0; pc < num_insts; ++pc) {
        const uint32_t inst = prog.insts[pc];
        const uint8_t op   = static_cast<uint8_t>(inst & 0xFFU);
        const uint8_t dst  = static_cast<uint8_t>((inst >> 8) & 0xFFU);
        const uint8_t src0 = static_cast<uint8_t>((inst >> 16) & 0xFFU);
        const uint8_t src1 = static_cast<uint8_t>((inst >> 24) & 0xFFU);

        switch (op) {
            case VM_OP_LOAD_INPUT: {
                const uint8_t mode = prog.in_modes[src0];
                if (mode == ELEM_VM_MODE_FULL) {
                    rf.set(dst, elem_vm_load_f32_vec4(res.in_ptr(src0), i0, prog.in_dtypes[src0]));
                } else if (mode == ELEM_VM_MODE_MOD || mode == ELEM_VM_MODE_OUTER_INNER) {
                    uint64_t idx = elem_vm_input_index(i0, prog, src0);
                    rf.set(dst, elem_vm_load_f32_vec4(res.in_ptr(src0), idx, prog.in_dtypes[src0]));
                } else {
                    uint64_t idx = elem_vm_input_index(i0, prog, src0);
                    rf.set(dst, elem_vm_splat<float, 4>(elem_vm_load_f32(res.in_ptr(src0), idx, prog.in_dtypes[src0])));
                }
                break;
            }
            case VM_OP_LOAD_CONST:
                rf.set(dst, elem_vm_splat<float, 4>(__uint_as_float(static_cast<uint32_t>(prog.consts[src0]))));
                break;
            case VM_OP_STORE_OUTPUT:
                elem_vm_store_f32_vec4(res.out_ptr(dst), i0, rf.get(src0), prog.out_dtypes[dst]);
                break;
            case VM_OP_COPY: rf.set(dst, rf.get(src0)); break;
            case VM_OP_ROUND_F16: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = f16_to_f32(f32_to_f16(a.v[k]));
                rf.set(dst, o);
                break;
            }
            case VM_OP_ROUND_BF16: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = bf16_to_f32(f32_to_bf16(a.v[k]));
                rf.set(dst, o);
                break;
            }

            // --- Unary ops ---
            case VM_OP_NEG: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = -a.v[k];
                rf.set(dst, o);
                break;
            }
            case VM_OP_ABS: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = fabsf(a.v[k]);
                rf.set(dst, o);
                break;
            }
            case VM_OP_SIGN: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float x = a.v[k];
                    o.v[k] = isnan(x) ? x : (x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f));
                }
                rf.set(dst, o);
                break;
            }
            case VM_OP_SQRT: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = sqrtf(a.v[k]);
                rf.set(dst, o);
                break;
            }
            case VM_OP_RSQRT: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = rsqrtf(a.v[k]);
                rf.set(dst, o);
                break;
            }
            case VM_OP_EXP: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = expf(a.v[k]);
                rf.set(dst, o);
                break;
            }
            case VM_OP_EXPM1: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = expm1f(a.v[k]);
                rf.set(dst, o);
                break;
            }
            case VM_OP_LOG: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = logf(a.v[k]);
                rf.set(dst, o);
                break;
            }
            case VM_OP_LOG1P: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = log1pf(a.v[k]);
                rf.set(dst, o);
                break;
            }
            case VM_OP_SIN: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = sinf(a.v[k]);
                rf.set(dst, o);
                break;
            }
            case VM_OP_COS: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = cosf(a.v[k]);
                rf.set(dst, o);
                break;
            }
            case VM_OP_TANH: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = tanhf(a.v[k]);
                rf.set(dst, o);
                break;
            }
            case VM_OP_SIGMOID: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = 1.0f / (1.0f + expf(-a.v[k]));
                rf.set(dst, o);
                break;
            }
            case VM_OP_RELU: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float x = a.v[k];
                    o.v[k] = isnan(x) ? x : (x > 0.0f ? x : 0.0f);
                }
                rf.set(dst, o);
                break;
            }
            case VM_OP_SILU: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float x = a.v[k];
                    o.v[k] = x / (1.0f + expf(-x));
                }
                rf.set(dst, o);
                break;
            }
            case VM_OP_SOFTPLUS: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float x = a.v[k];
                    o.v[k] = (x > 0.0f) ? (x + log1pf(expf(-x))) : log1pf(expf(x));
                }
                rf.set(dst, o);
                break;
            }
            case VM_OP_RELU2: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float x = a.v[k];
                    float r = isnan(x) ? x : (x > 0.0f ? x : 0.0f);
                    o.v[k] = r * r;
                }
                rf.set(dst, o);
                break;
            }
            case VM_OP_FLOOR: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = floorf(a.v[k]);
                rf.set(dst, o);
                break;
            }
            case VM_OP_CEIL: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = ceilf(a.v[k]);
                rf.set(dst, o);
                break;
            }
            case VM_OP_ROUND: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = rintf(a.v[k]);
                rf.set(dst, o);
                break;
            }
            case VM_OP_ERF: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = erff(a.v[k]);
                rf.set(dst, o);
                break;
            }
            case VM_OP_LOGICAL_NOT: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = (a.v[k] == 0.0f) ? 1.0f : 0.0f;
                rf.set(dst, o);
                break;
            }
            case VM_OP_TO_BOOL: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = (a.v[k] != 0.0f) ? 1.0f : 0.0f;
                rf.set(dst, o);
                break;
            }
            case VM_OP_IS_FINITE: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = isfinite(a.v[k]) ? 1.0f : 0.0f;
                rf.set(dst, o);
                break;
            }
            case VM_OP_IS_NAN: {
                ElemVMVec<float, 4> a = rf.get(src0), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = isnan(a.v[k]) ? 1.0f : 0.0f;
                rf.set(dst, o);
                break;
            }

            // --- Binary arithmetic ops ---
            case VM_OP_ADD: {
                ElemVMVec<float, 4> a = rf.get(src0), b = rf.get(src1), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = a.v[k] + b.v[k];
                rf.set(dst, o);
                break;
            }
            case VM_OP_SUB: {
                ElemVMVec<float, 4> a = rf.get(src0), b = rf.get(src1), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = a.v[k] - b.v[k];
                rf.set(dst, o);
                break;
            }
            case VM_OP_MUL: {
                ElemVMVec<float, 4> a = rf.get(src0), b = rf.get(src1), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = a.v[k] * b.v[k];
                rf.set(dst, o);
                break;
            }
            case VM_OP_DIV: {
                ElemVMVec<float, 4> a = rf.get(src0), b = rf.get(src1), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = a.v[k] / b.v[k];
                rf.set(dst, o);
                break;
            }
            case VM_OP_MAX: {
                ElemVMVec<float, 4> a = rf.get(src0), b = rf.get(src1), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float av = a.v[k], bv = b.v[k];
                    o.v[k] = (isnan(av) || isnan(bv)) ? NAN : (av > bv ? av : bv);
                }
                rf.set(dst, o);
                break;
            }
            case VM_OP_MIN: {
                ElemVMVec<float, 4> a = rf.get(src0), b = rf.get(src1), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float av = a.v[k], bv = b.v[k];
                    o.v[k] = (isnan(av) || isnan(bv)) ? NAN : (av < bv ? av : bv);
                }
                rf.set(dst, o);
                break;
            }
            case VM_OP_POW: {
                ElemVMVec<float, 4> a = rf.get(src0), b = rf.get(src1), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = powf(a.v[k], b.v[k]);
                rf.set(dst, o);
                break;
            }
            case VM_OP_REM: {
                ElemVMVec<float, 4> a = rf.get(src0), b = rf.get(src1), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = fmodf(a.v[k], b.v[k]);
                rf.set(dst, o);
                break;
            }
            case VM_OP_ATAN2: {
                ElemVMVec<float, 4> a = rf.get(src0), b = rf.get(src1), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = atan2f(a.v[k], b.v[k]);
                rf.set(dst, o);
                break;
            }

            // --- Comparisons & logical ops ---
            case VM_OP_EQ: {
                ElemVMVec<float, 4> a = rf.get(src0), b = rf.get(src1), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = (a.v[k] == b.v[k]) ? 1.0f : 0.0f;
                rf.set(dst, o);
                break;
            }
            case VM_OP_NE: {
                ElemVMVec<float, 4> a = rf.get(src0), b = rf.get(src1), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = (a.v[k] != b.v[k]) ? 1.0f : 0.0f;
                rf.set(dst, o);
                break;
            }
            case VM_OP_GT: {
                ElemVMVec<float, 4> a = rf.get(src0), b = rf.get(src1), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = (a.v[k] > b.v[k]) ? 1.0f : 0.0f;
                rf.set(dst, o);
                break;
            }
            case VM_OP_GE: {
                ElemVMVec<float, 4> a = rf.get(src0), b = rf.get(src1), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = (a.v[k] >= b.v[k]) ? 1.0f : 0.0f;
                rf.set(dst, o);
                break;
            }
            case VM_OP_LT: {
                ElemVMVec<float, 4> a = rf.get(src0), b = rf.get(src1), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = (a.v[k] < b.v[k]) ? 1.0f : 0.0f;
                rf.set(dst, o);
                break;
            }
            case VM_OP_LE: {
                ElemVMVec<float, 4> a = rf.get(src0), b = rf.get(src1), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = (a.v[k] <= b.v[k]) ? 1.0f : 0.0f;
                rf.set(dst, o);
                break;
            }
            case VM_OP_LOG_AND: {
                ElemVMVec<float, 4> a = rf.get(src0), b = rf.get(src1), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = ((a.v[k] != 0.0f) && (b.v[k] != 0.0f)) ? 1.0f : 0.0f;
                rf.set(dst, o);
                break;
            }
            case VM_OP_LOG_OR: {
                ElemVMVec<float, 4> a = rf.get(src0), b = rf.get(src1), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = ((a.v[k] != 0.0f) || (b.v[k] != 0.0f)) ? 1.0f : 0.0f;
                rf.set(dst, o);
                break;
            }
            case VM_OP_LOG_XOR: {
                ElemVMVec<float, 4> a = rf.get(src0), b = rf.get(src1), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = ((a.v[k] != 0.0f) != (b.v[k] != 0.0f)) ? 1.0f : 0.0f;
                rf.set(dst, o);
                break;
            }

            // --- Ternary ops ---
            case VM_OP_WHERE: {
                const uint8_t rb = src1 & 0xFU;
                const uint8_t rc = (src1 >> 4) & 0xFU;
                ElemVMVec<float, 4> c = rf.get(src0), tb = rf.get(rb), fc = rf.get(rc), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) o.v[k] = (c.v[k] != 0.0f) ? tb.v[k] : fc.v[k];
                rf.set(dst, o);
                break;
            }
            case VM_OP_CLAMP: {
                const uint8_t rx = src1 & 0xFU;
                const uint8_t rh = (src1 >> 4) & 0xFU;
                ElemVMVec<float, 4> lv = rf.get(src0), xv = rf.get(rx), hv = rf.get(rh), o;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float lo = lv.v[k], x = xv.v[k], hi = hv.v[k];
                    o.v[k] = (isnan(lo) || isnan(x) || isnan(hi)) ? NAN : (x < lo ? lo : (x > hi ? hi : x));
                }
                rf.set(dst, o);
                break;
            }
            default:
                break;
        }
    }
    if constexpr (RET_REG) {
        return rf.get(ret_reg);
    }
    return elem_vm_splat<float, 4>(0.0f);
}

template <typename Resolver, bool RET_REG = false>
__device__ __forceinline__ ElemVMVec<float, 4> elem_vm_exec_f32_vec4(
    const ElemVMProgram& prog,
    uint64_t i0,
    const Resolver& res,
    uint8_t ret_reg = 0
) {
    return elem_vm_exec_f32_vec4_rf<Resolver, ElemVMRegFile16<ElemVMVec<float, 4>>, RET_REG>(prog, i0, res, ret_reg);
}

template <typename Resolver, bool RET_REG = false>
__device__ __forceinline__ ElemVMVec<float, 4> elem_vm_exec_f32_vec4_reg8(
    const ElemVMProgram& prog,
    uint64_t i0,
    const Resolver& res,
    uint8_t ret_reg = 0
) {
    return elem_vm_exec_f32_vec4_rf<Resolver, ElemVMRegFile8<ElemVMVec<float, 4>>, RET_REG>(prog, i0, res, ret_reg);
}

// --- Vectorized Domain 1: Float64 / Bool (VEC = 2) ---

__device__ __forceinline__ ElemVMVec<double, 2> elem_vm_load_f64_vec2(uint64_t ptr, uint64_t idx, uint8_t dtype) {
    ElemVMVec<double, 2> out;
    const uint64_t vidx = idx >> 1;
    if (dtype == ELEM_VM_DT_BOOL) {
        const uint16_t raw = reinterpret_cast<const uint16_t*>(ptr)[vidx];
        out.v[0] = ((raw & 0xFFU) != 0U) ? 1.0 : 0.0;
        out.v[1] = (((raw >> 8) & 0xFFU) != 0U) ? 1.0 : 0.0;
        return out;
    }
    const double2 d = reinterpret_cast<const double2*>(ptr)[vidx];
    out.v[0] = d.x; out.v[1] = d.y;
    return out;
}

__device__ __forceinline__ void elem_vm_store_f64_vec2(uint64_t ptr, uint64_t idx, const ElemVMVec<double, 2>& val, uint8_t dtype) {
    const uint64_t vidx = idx >> 1;
    if (dtype == ELEM_VM_DT_BOOL) {
        uint16_t raw = static_cast<uint16_t>(((val.v[0] != 0.0) ? 1U : 0U) | (((val.v[1] != 0.0) ? 1U : 0U) << 8));
        reinterpret_cast<uint16_t*>(ptr)[vidx] = raw;
        return;
    }
    reinterpret_cast<double2*>(ptr)[vidx] = make_double2(val.v[0], val.v[1]);
}

template <typename Resolver, bool RET_REG = false>
__device__ __forceinline__ ElemVMVec<double, 2> elem_vm_exec_f64_vec2(
    const ElemVMProgram& prog,
    uint64_t i0,
    const Resolver& res,
    uint8_t ret_reg = 0
) {
    ElemVMVec<double, 2> r[ELEM_VM_MAX_REGS];
    const uint32_t num_insts = prog.num_insts;
    for (uint32_t pc = 0; pc < num_insts; ++pc) {
        const uint32_t inst = prog.insts[pc];
        const uint8_t op   = static_cast<uint8_t>(inst & 0xFFU);
        const uint8_t dst  = static_cast<uint8_t>((inst >> 8) & 0xFFU);
        const uint8_t src0 = static_cast<uint8_t>((inst >> 16) & 0xFFU);
        const uint8_t src1 = static_cast<uint8_t>((inst >> 24) & 0xFFU);

        switch (op) {
            case VM_OP_LOAD_INPUT: {
                const uint8_t mode = prog.in_modes[src0];
                if (mode == ELEM_VM_MODE_FULL) {
                    r[dst] = elem_vm_load_f64_vec2(res.in_ptr(src0), i0, prog.in_dtypes[src0]);
                } else if (mode == ELEM_VM_MODE_MOD || mode == ELEM_VM_MODE_OUTER_INNER) {
                    uint64_t idx = elem_vm_input_index(i0, prog, src0);
                    r[dst] = elem_vm_load_f64_vec2(res.in_ptr(src0), idx, prog.in_dtypes[src0]);
                } else {
                    uint64_t idx = elem_vm_input_index(i0, prog, src0);
                    r[dst] = elem_vm_splat<double, 2>(elem_vm_load_f64(res.in_ptr(src0), idx, prog.in_dtypes[src0]));
                }
                break;
            }
            case VM_OP_LOAD_CONST:
                r[dst] = elem_vm_splat<double, 2>(__longlong_as_double(static_cast<long long>(prog.consts[src0])));
                break;
            case VM_OP_STORE_OUTPUT:
                elem_vm_store_f64_vec2(res.out_ptr(dst), i0, r[src0], prog.out_dtypes[dst]);
                break;
            case VM_OP_COPY: r[dst] = r[src0]; break;

            // --- Unary ops ---
            case VM_OP_NEG: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = -a.v[k];
                r[dst] = o;
                break;
            }
            case VM_OP_ABS: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = fabs(a.v[k]);
                r[dst] = o;
                break;
            }
            case VM_OP_SIGN: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    double x = a.v[k];
                    o.v[k] = isnan(x) ? x : (x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0));
                }
                r[dst] = o;
                break;
            }
            case VM_OP_SQRT: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = sqrt(a.v[k]);
                r[dst] = o;
                break;
            }
            case VM_OP_RSQRT: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = rsqrt(a.v[k]);
                r[dst] = o;
                break;
            }
            case VM_OP_EXP: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = exp(a.v[k]);
                r[dst] = o;
                break;
            }
            case VM_OP_EXPM1: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = expm1(a.v[k]);
                r[dst] = o;
                break;
            }
            case VM_OP_LOG: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = log(a.v[k]);
                r[dst] = o;
                break;
            }
            case VM_OP_LOG1P: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = log1p(a.v[k]);
                r[dst] = o;
                break;
            }
            case VM_OP_SIN: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = sin(a.v[k]);
                r[dst] = o;
                break;
            }
            case VM_OP_COS: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = cos(a.v[k]);
                r[dst] = o;
                break;
            }
            case VM_OP_TANH: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = tanh(a.v[k]);
                r[dst] = o;
                break;
            }
            case VM_OP_SIGMOID: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = 1.0 / (1.0 + exp(-a.v[k]));
                r[dst] = o;
                break;
            }
            case VM_OP_RELU: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    double x = a.v[k];
                    o.v[k] = isnan(x) ? x : (x > 0.0 ? x : 0.0);
                }
                r[dst] = o;
                break;
            }
            case VM_OP_SILU: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    double x = a.v[k];
                    o.v[k] = x / (1.0 + exp(-x));
                }
                r[dst] = o;
                break;
            }
            case VM_OP_SOFTPLUS: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    double x = a.v[k];
                    o.v[k] = (x > 0.0) ? (x + log1p(exp(-x))) : log1p(exp(x));
                }
                r[dst] = o;
                break;
            }
            case VM_OP_RELU2: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    double x = a.v[k];
                    double v = isnan(x) ? x : (x > 0.0 ? x : 0.0);
                    o.v[k] = v * v;
                }
                r[dst] = o;
                break;
            }
            case VM_OP_FLOOR: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = floor(a.v[k]);
                r[dst] = o;
                break;
            }
            case VM_OP_CEIL: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = ceil(a.v[k]);
                r[dst] = o;
                break;
            }
            case VM_OP_ROUND: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = rint(a.v[k]);
                r[dst] = o;
                break;
            }
            case VM_OP_ERF: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = erf(a.v[k]);
                r[dst] = o;
                break;
            }
            case VM_OP_LOGICAL_NOT: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = (a.v[k] == 0.0) ? 1.0 : 0.0;
                r[dst] = o;
                break;
            }
            case VM_OP_TO_BOOL: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = (a.v[k] != 0.0) ? 1.0 : 0.0;
                r[dst] = o;
                break;
            }
            case VM_OP_IS_FINITE: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = isfinite(a.v[k]) ? 1.0 : 0.0;
                r[dst] = o;
                break;
            }
            case VM_OP_IS_NAN: {
                ElemVMVec<double, 2> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = isnan(a.v[k]) ? 1.0 : 0.0;
                r[dst] = o;
                break;
            }

            // --- Binary arithmetic ops ---
            case VM_OP_ADD: {
                ElemVMVec<double, 2> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = a.v[k] + b.v[k];
                r[dst] = o;
                break;
            }
            case VM_OP_SUB: {
                ElemVMVec<double, 2> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = a.v[k] - b.v[k];
                r[dst] = o;
                break;
            }
            case VM_OP_MUL: {
                ElemVMVec<double, 2> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = a.v[k] * b.v[k];
                r[dst] = o;
                break;
            }
            case VM_OP_DIV: {
                ElemVMVec<double, 2> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = a.v[k] / b.v[k];
                r[dst] = o;
                break;
            }
            case VM_OP_MAX: {
                ElemVMVec<double, 2> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    double av = a.v[k], bv = b.v[k];
                    o.v[k] = (isnan(av) || isnan(bv)) ? static_cast<double>(NAN) : (av > bv ? av : bv);
                }
                r[dst] = o;
                break;
            }
            case VM_OP_MIN: {
                ElemVMVec<double, 2> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    double av = a.v[k], bv = b.v[k];
                    o.v[k] = (isnan(av) || isnan(bv)) ? static_cast<double>(NAN) : (av < bv ? av : bv);
                }
                r[dst] = o;
                break;
            }
            case VM_OP_POW: {
                ElemVMVec<double, 2> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = pow(a.v[k], b.v[k]);
                r[dst] = o;
                break;
            }
            case VM_OP_REM: {
                ElemVMVec<double, 2> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = fmod(a.v[k], b.v[k]);
                r[dst] = o;
                break;
            }
            case VM_OP_ATAN2: {
                ElemVMVec<double, 2> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = atan2(a.v[k], b.v[k]);
                r[dst] = o;
                break;
            }

            // --- Comparisons & logical ops ---
            case VM_OP_EQ: {
                ElemVMVec<double, 2> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = (a.v[k] == b.v[k]) ? 1.0 : 0.0;
                r[dst] = o;
                break;
            }
            case VM_OP_NE: {
                ElemVMVec<double, 2> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = (a.v[k] != b.v[k]) ? 1.0 : 0.0;
                r[dst] = o;
                break;
            }
            case VM_OP_GT: {
                ElemVMVec<double, 2> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = (a.v[k] > b.v[k]) ? 1.0 : 0.0;
                r[dst] = o;
                break;
            }
            case VM_OP_GE: {
                ElemVMVec<double, 2> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = (a.v[k] >= b.v[k]) ? 1.0 : 0.0;
                r[dst] = o;
                break;
            }
            case VM_OP_LT: {
                ElemVMVec<double, 2> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = (a.v[k] < b.v[k]) ? 1.0 : 0.0;
                r[dst] = o;
                break;
            }
            case VM_OP_LE: {
                ElemVMVec<double, 2> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = (a.v[k] <= b.v[k]) ? 1.0 : 0.0;
                r[dst] = o;
                break;
            }
            case VM_OP_LOG_AND: {
                ElemVMVec<double, 2> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = ((a.v[k] != 0.0) && (b.v[k] != 0.0)) ? 1.0 : 0.0;
                r[dst] = o;
                break;
            }
            case VM_OP_LOG_OR: {
                ElemVMVec<double, 2> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = ((a.v[k] != 0.0) || (b.v[k] != 0.0)) ? 1.0 : 0.0;
                r[dst] = o;
                break;
            }
            case VM_OP_LOG_XOR: {
                ElemVMVec<double, 2> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = ((a.v[k] != 0.0) != (b.v[k] != 0.0)) ? 1.0 : 0.0;
                r[dst] = o;
                break;
            }

            // --- Ternary ops ---
            case VM_OP_WHERE: {
                const uint8_t rb = src1 & 0xFU;
                const uint8_t rc = (src1 >> 4) & 0xFU;
                ElemVMVec<double, 2> c = r[src0], tb = r[rb], fc = r[rc], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) o.v[k] = (c.v[k] != 0.0) ? tb.v[k] : fc.v[k];
                r[dst] = o;
                break;
            }
            case VM_OP_CLAMP: {
                const uint8_t rx = src1 & 0xFU;
                const uint8_t rh = (src1 >> 4) & 0xFU;
                ElemVMVec<double, 2> lv = r[src0], xv = r[rx], hv = r[rh], o;
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    double lo = lv.v[k], x = xv.v[k], hi = hv.v[k];
                    o.v[k] = (isnan(lo) || isnan(x) || isnan(hi)) ? static_cast<double>(NAN) : (x < lo ? lo : (x > hi ? hi : x));
                }
                r[dst] = o;
                break;
            }
            default:
                break;
        }
    }
    if constexpr (RET_REG) {
        return r[ret_reg];
    }
    return elem_vm_splat<double, 2>(0.0);
}

// --- Vectorized Domains 2..9: Exact-Width Signed & Unsigned Integers (+ Bool) ---

template <typename T, int VEC>
__device__ __forceinline__ ElemVMVec<T, VEC> elem_vm_load_int_vec(uint64_t ptr, uint64_t idx, uint8_t dtype) {
    ElemVMVec<T, VEC> out;
    if (dtype == ELEM_VM_DT_BOOL) {
        if constexpr (VEC == 4) {
            const uint32_t raw = reinterpret_cast<const uint32_t*>(ptr)[idx >> 2];
            out.v[0] = ((raw & 0xFFU) != 0U) ? static_cast<T>(1) : static_cast<T>(0);
            out.v[1] = (((raw >> 8) & 0xFFU) != 0U) ? static_cast<T>(1) : static_cast<T>(0);
            out.v[2] = (((raw >> 16) & 0xFFU) != 0U) ? static_cast<T>(1) : static_cast<T>(0);
            out.v[3] = (((raw >> 24) & 0xFFU) != 0U) ? static_cast<T>(1) : static_cast<T>(0);
        } else {
            const uint16_t raw = reinterpret_cast<const uint16_t*>(ptr)[idx >> 1];
            out.v[0] = ((raw & 0xFFU) != 0U) ? static_cast<T>(1) : static_cast<T>(0);
            out.v[1] = (((raw >> 8) & 0xFFU) != 0U) ? static_cast<T>(1) : static_cast<T>(0);
        }
        return out;
    }
    return reinterpret_cast<const ElemVMVec<T, VEC>*>(ptr)[idx / static_cast<uint64_t>(VEC)];
}

template <typename T, int VEC>
__device__ __forceinline__ void elem_vm_store_int_vec(uint64_t ptr, uint64_t idx, const ElemVMVec<T, VEC>& val, uint8_t dtype) {
    if (dtype == ELEM_VM_DT_BOOL) {
        if constexpr (VEC == 4) {
            uint32_t raw = ((val.v[0] != static_cast<T>(0)) ? 1U : 0U)
                         | (((val.v[1] != static_cast<T>(0)) ? 1U : 0U) << 8)
                         | (((val.v[2] != static_cast<T>(0)) ? 1U : 0U) << 16)
                         | (((val.v[3] != static_cast<T>(0)) ? 1U : 0U) << 24);
            reinterpret_cast<uint32_t*>(ptr)[idx >> 2] = raw;
        } else {
            uint16_t raw = static_cast<uint16_t>(
                ((val.v[0] != static_cast<T>(0)) ? 1U : 0U)
                | (((val.v[1] != static_cast<T>(0)) ? 1U : 0U) << 8)
            );
            reinterpret_cast<uint16_t*>(ptr)[idx >> 1] = raw;
        }
        return;
    }
    reinterpret_cast<ElemVMVec<T, VEC>*>(ptr)[idx / static_cast<uint64_t>(VEC)] = val;
}

template <typename T, typename U, int BITS, bool SIGNED, int VEC, typename Resolver, bool RET_REG = false>
__device__ __forceinline__ ElemVMVec<T, VEC> elem_vm_exec_int_vec(
    const ElemVMProgram& prog,
    uint64_t i0,
    const Resolver& res,
    uint8_t ret_reg = 0
) {
    ElemVMVec<T, VEC> r[ELEM_VM_MAX_REGS];
    const uint32_t num_insts = prog.num_insts;
    for (uint32_t pc = 0; pc < num_insts; ++pc) {
        const uint32_t inst = prog.insts[pc];
        const uint8_t op   = static_cast<uint8_t>(inst & 0xFFU);
        const uint8_t dst  = static_cast<uint8_t>((inst >> 8) & 0xFFU);
        const uint8_t src0 = static_cast<uint8_t>((inst >> 16) & 0xFFU);
        const uint8_t src1 = static_cast<uint8_t>((inst >> 24) & 0xFFU);

        switch (op) {
            case VM_OP_LOAD_INPUT: {
                const uint8_t mode = prog.in_modes[src0];
                if (mode == ELEM_VM_MODE_FULL) {
                    r[dst] = elem_vm_load_int_vec<T, VEC>(res.in_ptr(src0), i0, prog.in_dtypes[src0]);
                } else if (mode == ELEM_VM_MODE_MOD || mode == ELEM_VM_MODE_OUTER_INNER) {
                    uint64_t idx = elem_vm_input_index(i0, prog, src0);
                    r[dst] = elem_vm_load_int_vec<T, VEC>(res.in_ptr(src0), idx, prog.in_dtypes[src0]);
                } else {
                    uint64_t idx = elem_vm_input_index(i0, prog, src0);
                    r[dst] = elem_vm_splat<T, VEC>(elem_vm_load_int<T>(res.in_ptr(src0), idx, prog.in_dtypes[src0]));
                }
                break;
            }
            case VM_OP_LOAD_CONST:
                r[dst] = elem_vm_splat<T, VEC>(static_cast<T>(prog.consts[src0]));
                break;
            case VM_OP_STORE_OUTPUT:
                elem_vm_store_int_vec<T, VEC>(res.out_ptr(dst), i0, r[src0], prog.out_dtypes[dst]);
                break;
            case VM_OP_COPY: r[dst] = r[src0]; break;

            // --- Unary integer & bool ops ---
            case VM_OP_NEG: {
                ElemVMVec<T, VEC> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = static_cast<T>(-static_cast<U>(a.v[k]));
                r[dst] = o;
                break;
            }
            case VM_OP_ABS: {
                ElemVMVec<T, VEC> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    if constexpr (SIGNED) {
                        o.v[k] = (a.v[k] < static_cast<T>(0)) ? static_cast<T>(-static_cast<U>(a.v[k])) : a.v[k];
                    } else {
                        o.v[k] = a.v[k];
                    }
                }
                r[dst] = o;
                break;
            }
            case VM_OP_SIGN: {
                ElemVMVec<T, VEC> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    T x = a.v[k];
                    if constexpr (SIGNED) {
                        o.v[k] = (x > static_cast<T>(0)) ? static_cast<T>(1)
                               : ((x < static_cast<T>(0)) ? static_cast<T>(-1) : static_cast<T>(0));
                    } else {
                        o.v[k] = (x > static_cast<T>(0)) ? static_cast<T>(1) : static_cast<T>(0);
                    }
                }
                r[dst] = o;
                break;
            }
            case VM_OP_BIT_NOT: {
                ElemVMVec<T, VEC> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = static_cast<T>(~static_cast<U>(a.v[k]));
                r[dst] = o;
                break;
            }
            case VM_OP_BIT_COUNT: {
                ElemVMVec<T, VEC> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    U u = static_cast<U>(a.v[k]);
                    if constexpr (BITS <= 32) {
                        o.v[k] = static_cast<T>(__popc(static_cast<uint32_t>(u)));
                    } else {
                        o.v[k] = static_cast<T>(__popcll(static_cast<unsigned long long>(u)));
                    }
                }
                r[dst] = o;
                break;
            }
            case VM_OP_CLZ: {
                ElemVMVec<T, VEC> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    U u = static_cast<U>(a.v[k]);
                    if (u == static_cast<U>(0)) {
                        o.v[k] = static_cast<T>(BITS);
                    } else if constexpr (BITS < 32) {
                        o.v[k] = static_cast<T>(__clz(static_cast<uint32_t>(u)) - (32 - BITS));
                    } else if constexpr (BITS == 32) {
                        o.v[k] = static_cast<T>(__clz(static_cast<uint32_t>(u)));
                    } else {
                        o.v[k] = static_cast<T>(__clzll(static_cast<unsigned long long>(u)));
                    }
                }
                r[dst] = o;
                break;
            }
            case VM_OP_LOGICAL_NOT: {
                ElemVMVec<T, VEC> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = (a.v[k] == static_cast<T>(0)) ? static_cast<T>(1) : static_cast<T>(0);
                r[dst] = o;
                break;
            }
            case VM_OP_TO_BOOL: {
                ElemVMVec<T, VEC> a = r[src0], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = (a.v[k] != static_cast<T>(0)) ? static_cast<T>(1) : static_cast<T>(0);
                r[dst] = o;
                break;
            }

            // --- Binary arithmetic ops ---
            case VM_OP_ADD: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = static_cast<T>(static_cast<U>(a.v[k]) + static_cast<U>(b.v[k]));
                r[dst] = o;
                break;
            }
            case VM_OP_SUB: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = static_cast<T>(static_cast<U>(a.v[k]) - static_cast<U>(b.v[k]));
                r[dst] = o;
                break;
            }
            case VM_OP_MUL: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = static_cast<T>(static_cast<U>(a.v[k]) * static_cast<U>(b.v[k]));
                r[dst] = o;
                break;
            }
            case VM_OP_DIV: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = static_cast<T>(a.v[k] / b.v[k]);
                r[dst] = o;
                break;
            }
            case VM_OP_REM: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = static_cast<T>(a.v[k] % b.v[k]);
                r[dst] = o;
                break;
            }
            case VM_OP_MAX: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = (a.v[k] > b.v[k]) ? a.v[k] : b.v[k];
                r[dst] = o;
                break;
            }
            case VM_OP_MIN: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = (a.v[k] < b.v[k]) ? a.v[k] : b.v[k];
                r[dst] = o;
                break;
            }
            case VM_OP_POW: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    if constexpr (SIGNED) {
                        o.v[k] = ipow_signed<T>(a.v[k], b.v[k]);
                    } else {
                        o.v[k] = ipow_unsigned<T>(a.v[k], b.v[k]);
                    }
                }
                r[dst] = o;
                break;
            }

            // --- Bitwise & shift ops ---
            case VM_OP_BIT_AND: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = static_cast<T>(static_cast<U>(a.v[k]) & static_cast<U>(b.v[k]));
                r[dst] = o;
                break;
            }
            case VM_OP_BIT_OR: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = static_cast<T>(static_cast<U>(a.v[k]) | static_cast<U>(b.v[k]));
                r[dst] = o;
                break;
            }
            case VM_OP_BIT_XOR: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = static_cast<T>(static_cast<U>(a.v[k]) ^ static_cast<U>(b.v[k]));
                r[dst] = o;
                break;
            }
            case VM_OP_SHL: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    U sh = static_cast<U>(b.v[k]);
                    o.v[k] = (sh >= static_cast<U>(BITS)) ? static_cast<T>(0) : static_cast<T>(static_cast<U>(a.v[k]) << sh);
                }
                r[dst] = o;
                break;
            }
            case VM_OP_SHR_ARITH: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    U sh = static_cast<U>(b.v[k]);
                    if constexpr (SIGNED) {
                        if (sh >= static_cast<U>(BITS)) {
                            o.v[k] = (a.v[k] < static_cast<T>(0)) ? static_cast<T>(-1) : static_cast<T>(0);
                        } else {
                            o.v[k] = static_cast<T>(a.v[k] >> sh);
                        }
                    } else {
                        o.v[k] = (sh >= static_cast<U>(BITS)) ? static_cast<T>(0) : static_cast<T>(static_cast<U>(a.v[k]) >> sh);
                    }
                }
                r[dst] = o;
                break;
            }
            case VM_OP_SHR_LOG: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    U sh = static_cast<U>(b.v[k]);
                    o.v[k] = (sh >= static_cast<U>(BITS)) ? static_cast<T>(0) : static_cast<T>(static_cast<U>(a.v[k]) >> sh);
                }
                r[dst] = o;
                break;
            }

            // --- Comparisons & logical ops ---
            case VM_OP_EQ: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = (a.v[k] == b.v[k]) ? static_cast<T>(1) : static_cast<T>(0);
                r[dst] = o;
                break;
            }
            case VM_OP_NE: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = (a.v[k] != b.v[k]) ? static_cast<T>(1) : static_cast<T>(0);
                r[dst] = o;
                break;
            }
            case VM_OP_GT: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = (a.v[k] > b.v[k]) ? static_cast<T>(1) : static_cast<T>(0);
                r[dst] = o;
                break;
            }
            case VM_OP_GE: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = (a.v[k] >= b.v[k]) ? static_cast<T>(1) : static_cast<T>(0);
                r[dst] = o;
                break;
            }
            case VM_OP_LT: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = (a.v[k] < b.v[k]) ? static_cast<T>(1) : static_cast<T>(0);
                r[dst] = o;
                break;
            }
            case VM_OP_LE: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = (a.v[k] <= b.v[k]) ? static_cast<T>(1) : static_cast<T>(0);
                r[dst] = o;
                break;
            }
            case VM_OP_LOG_AND: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = ((a.v[k] != static_cast<T>(0)) && (b.v[k] != static_cast<T>(0))) ? static_cast<T>(1) : static_cast<T>(0);
                r[dst] = o;
                break;
            }
            case VM_OP_LOG_OR: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = ((a.v[k] != static_cast<T>(0)) || (b.v[k] != static_cast<T>(0))) ? static_cast<T>(1) : static_cast<T>(0);
                r[dst] = o;
                break;
            }
            case VM_OP_LOG_XOR: {
                ElemVMVec<T, VEC> a = r[src0], b = r[src1], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = ((a.v[k] != static_cast<T>(0)) != (b.v[k] != static_cast<T>(0))) ? static_cast<T>(1) : static_cast<T>(0);
                r[dst] = o;
                break;
            }

            // --- Ternary ops ---
            case VM_OP_WHERE: {
                const uint8_t rb = src1 & 0xFU;
                const uint8_t rc = (src1 >> 4) & 0xFU;
                ElemVMVec<T, VEC> c = r[src0], tb = r[rb], fc = r[rc], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) o.v[k] = (c.v[k] != static_cast<T>(0)) ? tb.v[k] : fc.v[k];
                r[dst] = o;
                break;
            }
            case VM_OP_CLAMP: {
                const uint8_t rx = src1 & 0xFU;
                const uint8_t rh = (src1 >> 4) & 0xFU;
                ElemVMVec<T, VEC> lv = r[src0], xv = r[rx], hv = r[rh], o;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    T lo = lv.v[k], x = xv.v[k], hi = hv.v[k];
                    o.v[k] = (x < lo) ? lo : ((x > hi) ? hi : x);
                }
                r[dst] = o;
                break;
            }
            default:
                break;
        }
    }
    if constexpr (RET_REG) {
        return r[ret_reg];
    }
    return elem_vm_splat<T, VEC>(static_cast<T>(0));
}
