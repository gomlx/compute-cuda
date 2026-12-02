// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// ============================================================================
// Generic Fused Point-Wise Multi-Input / Multi-Output Register-VM CUDA Kernels
// ============================================================================
//
// Motivation
// ----------
// Small-tensor graphs (tabular models, Adam/AdamW/EMA optimizer tails, piecewise-linear
// calibration, KAN B-splines, custom losses/metrics, index/mask preprocessing) often emit
// hundreds of tiny elementwise operations (16 B – 64 KiB each). Even inside a captured
// CUDA Graph, launching 500+ tiny kernels sequentially pays ~0.5–0.7 us of hardware
// dispatch and dependency-barrier latency per kernel node, whereas the actual GPU
// arithmetic takes only a few nanoseconds.
//
// Instead of invoking an external runtime compiler (libnvrtc) — which would add
// 15–40 ms of JIT latency per unique cluster and require CUDA Toolkit libraries at
// deployment time — this module provides a family of precompiled, zero-JIT register-VM
// kernel pairs sharing one unified bytecode format (`ElemVMProgram`, 416 bytes):
//
//   1. `fused_elem_vm_<domain>`: executes an arbitrary fused point-wise DAG with up to
//      12 external inputs, 6 external outputs, 12 inline 64-bit bit-encoded constants,
//      and 48 bytecode instructions over a 16-register thread-local register file.
//
//   2. `fused_multi_tensor_vm_<domain>`: horizontally batches up to 24 independent
//      tensors of heterogeneous lengths (e.g., all 19 Adam variable updates in a model)
//      that share the exact same bytecode program into ONE single GPU kernel launch,
//      packing all per-item pointers and prefix-summed block ranges by value in kernel
//      arguments (zero H2D descriptor upload, 100% CUDA Graph capture compatible).
//
// Supported Compute Domains (All Non-Complex GoMLX Data Types)
// ------------------------------------------------------------
//   - `f32`: float32 register file — fuses Float32, Float16, BFloat16, and Bool
//            (including mixed-precision F32 <-> F16 <-> BF16 <-> Bool clusters).
//   - `f64`: float64 register file — fuses Float64 and Bool with full IEEE double precision.
//   - `i8`, `i16`, `i32`, `i64`: exact-width signed integer register files (+ Bool),
//            preserving exact 2's-complement wraparound, width-clamped shifts, BitCount, Clz.
//   - `u8`, `u16`, `u32`, `u64`: exact-width unsigned integer register files (+ Bool),
//            preserving exact unsigned wraparound, shifts, BitCount, Clz, and comparisons.
//
// Execution Model (Warp-Uniform Switch Dispatch)
// ----------------------------------------------
// Every thread handles one output element `i` (0 <= i < n). The bytecode program
// (`ElemVMProgram`) is passed by value in CUDA kernel parameter memory (cached in the
// GPU's constant cache with 1-cycle warp-wide broadcast). Each thread iterates:
//
//   for (uint32_t pc = 0; pc < prog.num_insts; ++pc) {
//       uint32_t inst = prog.insts[pc];
//       switch (op) { ... }
//   }
//
// Because `pc` and `op` depend only on `prog` (never on per-thread data), every lane
// in a 32-thread warp takes the exact same branch at every instruction — ZERO warp
// divergence. All intermediate values remain in the thread-local register file `r[16]`,
// eliminating intermediate VRAM allocations and global memory round-trips.
//
// Bytecode Instruction Format (32-bit packed `uint32_t`)
// ------------------------------------------------------
//   bits [ 7: 0] : op    (ElemVMOp opcode)
//   bits [15: 8] : dst   (destination register 0..15, or output slot 0..5 for OP_STORE_OUTPUT)
//   bits [23:16] : src0  (source register 0..15, or input/const slot 0..11 for LOAD ops)
//   bits [31:24] : src1  (second source register 0..15 for binary ops; for ternary ops
//                         OP_WHERE and OP_CLAMP, packed as `(regB & 0xF) | ((regC & 0xF) << 4)`)
//
// Input Broadcast Modes (Zero Intermediate Broadcast Materialization)
// -------------------------------------------------------------------
// Each external input slot `s` carries an `in_modes[s]` tag so BroadcastInDim nodes
// feeding a fused cluster can be folded directly into input indexing:
//   0 = Full contiguous : in_idx = i
//   1 = Scalar          : in_idx = 0
//   2 = Inner broadcast : in_idx = i / in_param1[s]                       (e.g. [B, 1] -> [B, K])
//   3 = Outer broadcast : in_idx = i % in_param1[s]                       (e.g. [1, K] -> [B, K])
//   4 = Middle axis     : in_idx = (i / in_param1[s]) % in_param2[s]      (e.g. [1, M, 1] -> [B, M, K])
//
// In-Place / Donated Buffer Safety Invariant
// ------------------------------------------
// The host compiler guarantees that:
//   1. All `OP_LOAD_INPUT` and compute instructions precede ALL `OP_STORE_OUTPUT`
//      instructions in `prog.insts`.
//   2. An output buffer may alias an input buffer in-place ONLY when that input uses
//      mode 0 (Full contiguous, `in_idx == i`), has matching dtype/shape, and is uniquely
//      owned / dead after this step.
// Under these two invariants, thread `i` finishes reading all inputs at offset `i` into
// `r[0..15]` before writing any output at offset `i`, making multi-output in-place
// updates (e.g., Adam updating `param`, `m1`, and `m2` simultaneously) 100% race-free.
//
// Compiled to compute_75 PTX for Turing (RTX 2080 Ti) through Blackwell (RTX 5090)+.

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
    ELEM_VM_MODE_DIV     = 2, // in_idx = i / param1
    ELEM_VM_MODE_MOD     = 3, // in_idx = i % param1
    ELEM_VM_MODE_DIV_MOD = 4, // in_idx = (i / param1) % param2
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

template <typename Resolver>
__device__ __forceinline__ void elem_vm_exec_f32(
    const ElemVMProgram& prog,
    uint64_t i,
    const Resolver& res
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
            case VM_OP_FLOOR:       r[dst] = floorf(r[src0]); break;
            case VM_OP_CEIL:        r[dst] = ceilf(r[src0]); break;
            case VM_OP_ROUND:       r[dst] = roundf(r[src0]); break;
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

template <typename Resolver>
__device__ __forceinline__ void elem_vm_exec_f64(
    const ElemVMProgram& prog,
    uint64_t i,
    const Resolver& res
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
            case VM_OP_FLOOR:       r[dst] = floor(r[src0]); break;
            case VM_OP_CEIL:        r[dst] = ceil(r[src0]); break;
            case VM_OP_ROUND:       r[dst] = round(r[src0]); break;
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

template <typename T, typename U, int BITS, bool SIGNED, typename Resolver>
__device__ __forceinline__ void elem_vm_exec_int(
    const ElemVMProgram& prog,
    uint64_t i,
    const Resolver& res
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
}

// ============================================================================
// Entry-Point Instantiations (Single-Tensor + Multi-Tensor Batch per Domain)
// ============================================================================

__device__ __forceinline__ bool locate_multi_item(
    const ElemVMMultiBatch& batch,
    uint32_t bid,
    uint32_t& out_item_idx,
    uint64_t& out_elem_idx
) {
    const uint32_t num_items = batch.num_items;
    uint32_t lo = 0;
    uint32_t hi = num_items;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (bid < batch.items[mid].block_end) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    if (lo >= num_items) return false;
    const uint32_t prev_end = (lo == 0) ? 0U : batch.items[lo - 1].block_end;
    const uint64_t i = static_cast<uint64_t>(bid - prev_end) * blockDim.x + threadIdx.x;
    if (i >= static_cast<uint64_t>(batch.items[lo].n)) return false;
    out_item_idx = lo;
    out_elem_idx = i;
    return true;
}

#define DEFINE_ELEM_VM_ENTRYPOINTS(SUFFIX, EXEC_CALL)                                                   \
    extern "C" __global__ void fused_elem_vm_##SUFFIX(                                                  \
        ElemVMProgram prog, ElemVMPtrs ptrs, uint64_t n                                                 \
    ) {                                                                                                 \
        const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;              \
        if (i >= n) return;                                                                             \
        SinglePtrResolver res{ptrs};                                                                    \
        EXEC_CALL(prog, i, res);                                                                        \
    }                                                                                                   \
    extern "C" __global__ void fused_multi_tensor_vm_##SUFFIX(                                          \
        ElemVMProgram prog, ElemVMMultiBatch batch                                                      \
    ) {                                                                                                 \
        uint32_t item_idx;                                                                              \
        uint64_t i;                                                                                     \
        if (!locate_multi_item(batch, blockIdx.x, item_idx, i)) return;                                 \
        MultiPtrResolver res{batch, batch.items[item_idx]};                                             \
        EXEC_CALL(prog, i, res);                                                                        \
    }

#define DEFINE_ELEM_VM_SIGNED_INT(SUFFIX, T, U, BITS)                                                   \
    template <typename Resolver>                                                                        \
    __device__ __forceinline__ void elem_vm_exec_##SUFFIX(                                              \
        const ElemVMProgram& prog, uint64_t i, const Resolver& res                                      \
    ) {                                                                                                 \
        elem_vm_exec_int<T, U, BITS, true>(prog, i, res);                                               \
    }                                                                                                   \
    DEFINE_ELEM_VM_ENTRYPOINTS(SUFFIX, elem_vm_exec_##SUFFIX)

#define DEFINE_ELEM_VM_UNSIGNED_INT(SUFFIX, U, BITS)                                                    \
    template <typename Resolver>                                                                        \
    __device__ __forceinline__ void elem_vm_exec_##SUFFIX(                                              \
        const ElemVMProgram& prog, uint64_t i, const Resolver& res                                      \
    ) {                                                                                                 \
        elem_vm_exec_int<U, U, BITS, false>(prog, i, res);                                              \
    }                                                                                                   \
    DEFINE_ELEM_VM_ENTRYPOINTS(SUFFIX, elem_vm_exec_##SUFFIX)

DEFINE_ELEM_VM_ENTRYPOINTS(f32, elem_vm_exec_f32)
DEFINE_ELEM_VM_ENTRYPOINTS(f64, elem_vm_exec_f64)

DEFINE_ELEM_VM_SIGNED_INT(i8,  int8_t,  uint8_t,  8)
DEFINE_ELEM_VM_SIGNED_INT(i16, int16_t, uint16_t, 16)
DEFINE_ELEM_VM_SIGNED_INT(i32, int32_t, uint32_t, 32)
DEFINE_ELEM_VM_SIGNED_INT(i64, int64_t, uint64_t, 64)

DEFINE_ELEM_VM_UNSIGNED_INT(u8,  uint8_t,  8)
DEFINE_ELEM_VM_UNSIGNED_INT(u16, uint16_t, 16)
DEFINE_ELEM_VM_UNSIGNED_INT(u32, uint32_t, 32)
DEFINE_ELEM_VM_UNSIGNED_INT(u64, uint64_t, 64)
