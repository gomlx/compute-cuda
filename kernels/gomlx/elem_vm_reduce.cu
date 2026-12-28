// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// ============================================================================
// Fused ElemVM -> Reduce CUDA Kernels (All 13 Non-Complex DTypes & All 10 Reduce Ops)
// ============================================================================
//
// Evaluates an arbitrary fused point-wise register-VM DAG (`ElemVMProgram`) on the fly
// inside a parallel reduction across arbitrary reduction axes (`ReduceSpec`), writing
// any escaping side outputs (via `VM_OP_STORE_OUTPUT` in `prog`) and reducing register
// `ret_reg` directly to `reduce_out_ptr` without materializing the reduced intermediate
// tensor in VRAM.
//
// Four specialized execution geometries per compute domain (10 domains total):
//   - `fused_elem_vm_reduce_small_<dom>`: thread-per-output (256 threads/block, ZERO shared
//     memory, ZERO `__syncthreads()`, 100% coalesced across `out_idx` for tiny low-instruction
//     reductions `red_size <= 4`).
//   - `fused_elem_vm_reduce_warp_<dom>`: loop-free warp-per-output (8 warps/block, ZERO shared
//     memory, ZERO `__syncthreads()`, single VM eval per lane + 5-step warp butterfly shuffle
//     for `red_size <= 32` and `out_size >= 8`).
//   - `fused_elem_vm_reduce_block_<dom>`: block-per-output (`blockDim.x` in `{64, 128, 256}`,
//     warp shuffle + 8-element shared-memory reduction = single `__syncthreads()`, for general
//     reductions with `red_size > 32` or small `out_size < 8`).
//   - `fused_elem_vm_reduce_all_<dom>` (for atomic-add sum types `f32`, `f64`, `i32`, `u32`,
//     `i64`, `u64`): multi-block full `RED_SUM` reduction saturating all SMs via `atomicAdd`
//     (zero-initialized scalar output), eliminating single-SM serialization for large scalar
//     reductions (e.g., L1/L2 regularizers and full loss reductions).
//
// Compiled to compute_75 PTX as a standalone lazy-loaded module (`ModuleElemVMReduce`).

#include "elem_vm_core.cuh"
#include <limits.h>

enum ReduceOp : uint32_t {
    RED_SUM     = 0,
    RED_PROD    = 1,
    RED_MAX     = 2,
    RED_MIN     = 3,
    RED_BIT_AND = 4,
    RED_BIT_OR  = 5,
    RED_BIT_XOR = 6,
    RED_LOG_AND = 7,
    RED_LOG_OR  = 8,
    RED_LOG_XOR = 9,
};

struct ReduceSpec {
    uint64_t out_dims[MAX_BCAST_RANK];
    uint64_t out_in_strides[MAX_BCAST_RANK];
    uint64_t red_dims[MAX_BCAST_RANK];
    uint64_t red_in_strides[MAX_BCAST_RANK];
    uint64_t red_size;
    uint32_t out_rank;
    uint32_t red_rank;
};

__device__ __forceinline__ uint64_t vmred_decode_off(
    uint64_t idx, const uint64_t* dims, const uint64_t* strides, uint32_t rank
) {
    if (rank == 0U) return 0ULL;
    if (rank == 1U) return idx * strides[0];
    uint64_t off = 0ULL;
    if (idx <= 0xFFFFFFFFULL) {
        uint32_t rem = static_cast<uint32_t>(idx);
        for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
            uint32_t dim = static_cast<uint32_t>(dims[d]);
            uint32_t coord = rem % dim;
            rem /= dim;
            off += static_cast<uint64_t>(coord) * strides[d];
        }
        return off;
    }
    uint64_t rem = idx;
    for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
        uint64_t dim = dims[d];
        uint64_t coord = rem % dim;
        rem /= dim;
        off += coord * strides[d];
    }
    return off;
}

template <typename T>
__device__ __forceinline__ T vmred_shfl_down(T v, int offset) {
    if constexpr (sizeof(T) < 4) {
        uint32_t tmp = static_cast<uint32_t>(v);
        tmp = __shfl_down_sync(0xFFFFFFFFU, tmp, offset);
        return static_cast<T>(tmp);
    } else {
        return __shfl_down_sync(0xFFFFFFFFU, v, offset);
    }
}

// --- Domain-typed identity & associative reduction combiners (all 10 ReduceOps) ---

__device__ __forceinline__ float vmred_init_f32(uint32_t op) {
    switch (op) {
        case RED_SUM:     return 0.0f;
        case RED_PROD:    return 1.0f;
        case RED_MAX:     return -INFINITY;
        case RED_MIN:     return INFINITY;
        case RED_LOG_AND: return 1.0f;
        case RED_LOG_OR:  return 0.0f;
        case RED_LOG_XOR: return 0.0f;
        default:          return 0.0f;
    }
}

__device__ __forceinline__ float vmred_combine_f32(float a, float b, uint32_t op) {
    switch (op) {
        case RED_SUM:     return a + b;
        case RED_PROD:    return a * b;
        case RED_MAX:     return (isnan(a) || isnan(b)) ? NAN : (a > b ? a : b);
        case RED_MIN:     return (isnan(a) || isnan(b)) ? NAN : (a < b ? a : b);
        case RED_LOG_AND: return ((a != 0.0f) && (b != 0.0f)) ? 1.0f : 0.0f;
        case RED_LOG_OR:  return ((a != 0.0f) || (b != 0.0f)) ? 1.0f : 0.0f;
        case RED_LOG_XOR: return ((a != 0.0f) != (b != 0.0f)) ? 1.0f : 0.0f;
        default:          return a;
    }
}

__device__ __forceinline__ double vmred_init_f64(uint32_t op) {
    switch (op) {
        case RED_SUM:     return 0.0;
        case RED_PROD:    return 1.0;
        case RED_MAX:     return -static_cast<double>(INFINITY);
        case RED_MIN:     return static_cast<double>(INFINITY);
        case RED_LOG_AND: return 1.0;
        case RED_LOG_OR:  return 0.0;
        case RED_LOG_XOR: return 0.0;
        default:          return 0.0;
    }
}

__device__ __forceinline__ double vmred_combine_f64(double a, double b, uint32_t op) {
    switch (op) {
        case RED_SUM:     return a + b;
        case RED_PROD:    return a * b;
        case RED_MAX:     return (isnan(a) || isnan(b)) ? static_cast<double>(NAN) : (a > b ? a : b);
        case RED_MIN:     return (isnan(a) || isnan(b)) ? static_cast<double>(NAN) : (a < b ? a : b);
        case RED_LOG_AND: return ((a != 0.0) && (b != 0.0)) ? 1.0 : 0.0;
        case RED_LOG_OR:  return ((a != 0.0) || (b != 0.0)) ? 1.0 : 0.0;
        case RED_LOG_XOR: return ((a != 0.0) != (b != 0.0)) ? 1.0 : 0.0;
        default:          return a;
    }
}

template <typename T, typename U, T MIN_V, T MAX_V>
__device__ __forceinline__ T vmred_init_int(uint32_t op) {
    switch (op) {
        case RED_SUM:     return static_cast<T>(0);
        case RED_PROD:    return static_cast<T>(1);
        case RED_MAX:     return MIN_V;
        case RED_MIN:     return MAX_V;
        case RED_BIT_AND: return static_cast<T>(~static_cast<U>(0));
        case RED_BIT_OR:  return static_cast<T>(0);
        case RED_BIT_XOR: return static_cast<T>(0);
        case RED_LOG_AND: return static_cast<T>(1);
        case RED_LOG_OR:  return static_cast<T>(0);
        case RED_LOG_XOR: return static_cast<T>(0);
        default:          return static_cast<T>(0);
    }
}

template <typename T, typename U>
__device__ __forceinline__ T vmred_combine_int(T a, T b, uint32_t op) {
    switch (op) {
        case RED_SUM:     return static_cast<T>(static_cast<U>(a) + static_cast<U>(b));
        case RED_PROD:    return static_cast<T>(static_cast<U>(a) * static_cast<U>(b));
        case RED_MAX:     return (a > b) ? a : b;
        case RED_MIN:     return (a < b) ? a : b;
        case RED_BIT_AND: return static_cast<T>(static_cast<U>(a) & static_cast<U>(b));
        case RED_BIT_OR:  return static_cast<T>(static_cast<U>(a) | static_cast<U>(b));
        case RED_BIT_XOR: return static_cast<T>(static_cast<U>(a) ^ static_cast<U>(b));
        case RED_LOG_AND: return ((a != static_cast<T>(0)) && (b != static_cast<T>(0))) ? static_cast<T>(1) : static_cast<T>(0);
        case RED_LOG_OR:  return ((a != static_cast<T>(0)) || (b != static_cast<T>(0))) ? static_cast<T>(1) : static_cast<T>(0);
        case RED_LOG_XOR: return ((a != static_cast<T>(0)) != (b != static_cast<T>(0))) ? static_cast<T>(1) : static_cast<T>(0);
        default:          return a;
    }
}

// ============================================================================
// Four General Kernel Geometries per Domain: small, warp (red_size <= 256),
// warp_vec (vectorized trailing reduction), block (64/128/256)
// ============================================================================

template <typename ACC_T, int VEC, typename CombineFn>
__device__ __forceinline__ ACC_T vmred_combine_vec(ACC_T acc, const ElemVMVec<ACC_T, VEC>& v, uint32_t red_op, CombineFn comb) {
    #pragma unroll
    for (int k = 0; k < VEC; ++k) {
        acc = comb(acc, v.v[k], red_op);
    }
    return acc;
}

#define DEFINE_ELEM_VM_REDUCE_KERNELS(SUFFIX, ACC_T, VEC, EVAL_FN, EVAL_VEC_FN, STORE_FN, INIT_FN, COMBINE_FN)   \
    extern "C" __global__ void fused_elem_vm_reduce_small_##SUFFIX(                                              \
        ElemVMProgram prog, ElemVMPtrs ptrs, uint64_t reduce_out_ptr, uint64_t out_size,                         \
        uint32_t red_op, uint32_t red_meta, ReduceSpec spec                                                      \
    ) {                                                                                                          \
        const uint64_t out_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                   \
        if (out_idx >= out_size) return;                                                                         \
        const uint8_t ret_reg = static_cast<uint8_t>(red_meta & 0xFFU);                                          \
        const uint8_t out_dt  = static_cast<uint8_t>((red_meta >> 8) & 0xFFU);                                   \
        const uint64_t out_base = vmred_decode_off(out_idx, spec.out_dims, spec.out_in_strides, spec.out_rank);  \
        const bool fast1 = (spec.red_rank == 1U);                                                                \
        const uint64_t rstride = fast1 ? spec.red_in_strides[0] : 0ULL;                                          \
        SinglePtrResolver res{ptrs};                                                                             \
        ACC_T acc = INIT_FN(red_op);                                                                             \
        for (uint64_t r = 0; r < spec.red_size; ++r) {                                                           \
            uint64_t red_off = fast1 ? (r * rstride)                                                             \
                                     : vmred_decode_off(r, spec.red_dims, spec.red_in_strides, spec.red_rank);   \
            ACC_T v = EVAL_FN(prog, out_base + red_off, res, ret_reg);                                           \
            acc = COMBINE_FN(acc, v, red_op);                                                                    \
        }                                                                                                        \
        STORE_FN(reduce_out_ptr, out_idx, acc, out_dt);                                                          \
    }                                                                                                            \
    extern "C" __global__ void fused_elem_vm_reduce_warp_##SUFFIX(                                               \
        ElemVMProgram prog, ElemVMPtrs ptrs, uint64_t reduce_out_ptr, uint64_t out_size,                         \
        uint32_t red_op, uint32_t red_meta, ReduceSpec spec                                                      \
    ) {                                                                                                          \
        const uint32_t lane = threadIdx.x & 31U;                                                                 \
        const uint64_t out_idx = static_cast<uint64_t>(blockIdx.x) * 8ULL + static_cast<uint64_t>(threadIdx.x >> 5); \
        if (out_idx >= out_size) return;                                                                         \
        const uint8_t ret_reg = static_cast<uint8_t>(red_meta & 0xFFU);                                          \
        const uint8_t out_dt  = static_cast<uint8_t>((red_meta >> 8) & 0xFFU);                                   \
        const uint64_t out_base = vmred_decode_off(out_idx, spec.out_dims, spec.out_in_strides, spec.out_rank);  \
        const bool fast1 = (spec.red_rank == 1U);                                                                \
        const uint64_t rstride = fast1 ? spec.red_in_strides[0] : 0ULL;                                          \
        SinglePtrResolver res{ptrs};                                                                             \
        ACC_T acc = INIT_FN(red_op);                                                                             \
        for (uint64_t r = static_cast<uint64_t>(lane); r < spec.red_size; r += 32ULL) {                          \
            uint64_t red_off = fast1 ? (r * rstride)                                                             \
                                     : vmred_decode_off(r, spec.red_dims, spec.red_in_strides, spec.red_rank);   \
            ACC_T v = EVAL_FN(prog, out_base + red_off, res, ret_reg);                                           \
            acc = COMBINE_FN(acc, v, red_op);                                                                    \
        }                                                                                                        \
        if (red_op == RED_SUM) {                                                                                 \
            for (int offset = 16; offset > 0; offset >>= 1) {                                                    \
                acc = COMBINE_FN(acc, vmred_shfl_down<ACC_T>(acc, offset), RED_SUM);                             \
            }                                                                                                    \
        } else {                                                                                                 \
            for (int offset = 16; offset > 0; offset >>= 1) {                                                    \
                acc = COMBINE_FN(acc, vmred_shfl_down<ACC_T>(acc, offset), red_op);                              \
            }                                                                                                    \
        }                                                                                                        \
        if (lane == 0U) {                                                                                        \
            STORE_FN(reduce_out_ptr, out_idx, acc, out_dt);                                                      \
        }                                                                                                        \
    }                                                                                                            \
    extern "C" __global__ void fused_elem_vm_reduce_warp_vec_##SUFFIX(                                           \
        ElemVMProgram prog, ElemVMPtrs ptrs, uint64_t reduce_out_ptr, uint64_t out_size,                         \
        uint32_t red_op, uint32_t red_meta, ReduceSpec spec                                                      \
    ) {                                                                                                          \
        const uint32_t lane = threadIdx.x & 31U;                                                                 \
        const uint64_t out_idx = static_cast<uint64_t>(blockIdx.x) * 8ULL + static_cast<uint64_t>(threadIdx.x >> 5); \
        if (out_idx >= out_size) return;                                                                         \
        const uint8_t ret_reg = static_cast<uint8_t>(red_meta & 0xFFU);                                          \
        const uint8_t out_dt  = static_cast<uint8_t>((red_meta >> 8) & 0xFFU);                                   \
        const uint64_t out_base = vmred_decode_off(out_idx, spec.out_dims, spec.out_in_strides, spec.out_rank);  \
        const uint64_t red_vecs = spec.red_size / static_cast<uint64_t>(VEC);                                    \
        SinglePtrResolver res{ptrs};                                                                             \
        ACC_T acc = INIT_FN(red_op);                                                                             \
        for (uint64_t rv = static_cast<uint64_t>(lane); rv < red_vecs; rv += 32ULL) {                            \
            ElemVMVec<ACC_T, VEC> v = EVAL_VEC_FN(prog, out_base + rv * static_cast<uint64_t>(VEC), res, ret_reg); \
            acc = vmred_combine_vec<ACC_T, VEC>(acc, v, red_op, COMBINE_FN);                                     \
        }                                                                                                        \
        if (red_op == RED_SUM) {                                                                                 \
            for (int offset = 16; offset > 0; offset >>= 1) {                                                    \
                acc = COMBINE_FN(acc, vmred_shfl_down<ACC_T>(acc, offset), RED_SUM);                             \
            }                                                                                                    \
        } else {                                                                                                 \
            for (int offset = 16; offset > 0; offset >>= 1) {                                                    \
                acc = COMBINE_FN(acc, vmred_shfl_down<ACC_T>(acc, offset), red_op);                              \
            }                                                                                                    \
        }                                                                                                        \
        if (lane == 0U) {                                                                                        \
            STORE_FN(reduce_out_ptr, out_idx, acc, out_dt);                                                      \
        }                                                                                                        \
    }                                                                                                            \
    extern "C" __global__ void fused_elem_vm_reduce_block_##SUFFIX(                                              \
        ElemVMProgram prog, ElemVMPtrs ptrs, uint64_t reduce_out_ptr, uint64_t out_size,                         \
        uint32_t red_op, uint32_t red_meta, ReduceSpec spec                                                      \
    ) {                                                                                                          \
        __shared__ ACC_T smem[8];                                                                                \
        const uint8_t ret_reg = static_cast<uint8_t>(red_meta & 0xFFU);                                          \
        const uint8_t out_dt  = static_cast<uint8_t>((red_meta >> 8) & 0xFFU);                                   \
        const uint32_t lane = threadIdx.x & 31U;                                                                 \
        const uint32_t warp = threadIdx.x >> 5;                                                                  \
        const uint32_t num_warps = blockDim.x >> 5;                                                              \
        const bool fast1 = (spec.red_rank == 1U);                                                                \
        const uint64_t rstride = fast1 ? spec.red_in_strides[0] : 0ULL;                                          \
        SinglePtrResolver res{ptrs};                                                                             \
        for (uint64_t out_idx = blockIdx.x; out_idx < out_size; out_idx += gridDim.x) {                          \
            const uint64_t out_base = vmred_decode_off(out_idx, spec.out_dims, spec.out_in_strides, spec.out_rank); \
            ACC_T acc = INIT_FN(red_op);                                                                         \
            for (uint64_t r = threadIdx.x; r < spec.red_size; r += blockDim.x) {                                 \
                uint64_t red_off = fast1 ? (r * rstride)                                                         \
                                         : vmred_decode_off(r, spec.red_dims, spec.red_in_strides, spec.red_rank); \
                ACC_T v = EVAL_FN(prog, out_base + red_off, res, ret_reg);                                       \
                acc = COMBINE_FN(acc, v, red_op);                                                                \
            }                                                                                                    \
            for (int offset = 16; offset > 0; offset >>= 1) {                                                    \
                acc = COMBINE_FN(acc, vmred_shfl_down<ACC_T>(acc, offset), red_op);                              \
            }                                                                                                    \
            if (lane == 0U) smem[warp] = acc;                                                                    \
            __syncthreads();                                                                                     \
            if (warp == 0U) {                                                                                    \
                ACC_T v = (lane < num_warps) ? smem[lane] : INIT_FN(red_op);                                     \
                for (int offset = 4; offset > 0; offset >>= 1) {                                                 \
                    v = COMBINE_FN(v, vmred_shfl_down<ACC_T>(v, offset), red_op);                                \
                }                                                                                                \
                if (lane == 0U) {                                                                                \
                    STORE_FN(reduce_out_ptr, out_idx, v, out_dt);                                                \
                }                                                                                                \
            }                                                                                                    \
            if (out_idx + gridDim.x < out_size) {                                                                \
                __syncthreads();                                                                                 \
            }                                                                                                    \
        }                                                                                                        \
    }

// Multi-block full RED_SUM kernel saturating all SMs via atomicAdd (zero-initialized scalar output).
template <typename T>
__device__ __forceinline__ void vmred_atomic_add(uint64_t out_ptr, T v);

template <>
__device__ __forceinline__ void vmred_atomic_add<float>(uint64_t out_ptr, float v) {
    atomicAdd(reinterpret_cast<float*>(static_cast<uintptr_t>(out_ptr)), v);
}
template <>
__device__ __forceinline__ void vmred_atomic_add<double>(uint64_t out_ptr, double v) {
    atomicAdd(reinterpret_cast<double*>(static_cast<uintptr_t>(out_ptr)), v);
}
template <>
__device__ __forceinline__ void vmred_atomic_add<int32_t>(uint64_t out_ptr, int32_t v) {
    atomicAdd(reinterpret_cast<int*>(static_cast<uintptr_t>(out_ptr)), static_cast<int>(v));
}
template <>
__device__ __forceinline__ void vmred_atomic_add<uint32_t>(uint64_t out_ptr, uint32_t v) {
    atomicAdd(reinterpret_cast<unsigned int*>(static_cast<uintptr_t>(out_ptr)), static_cast<unsigned int>(v));
}
template <>
__device__ __forceinline__ void vmred_atomic_add<int64_t>(uint64_t out_ptr, int64_t v) {
    atomicAdd(reinterpret_cast<unsigned long long*>(static_cast<uintptr_t>(out_ptr)), static_cast<unsigned long long>(v));
}
template <>
__device__ __forceinline__ void vmred_atomic_add<uint64_t>(uint64_t out_ptr, uint64_t v) {
    atomicAdd(reinterpret_cast<unsigned long long*>(static_cast<uintptr_t>(out_ptr)), static_cast<unsigned long long>(v));
}

#define DEFINE_ELEM_VM_REDUCE_ALL_SUM(SUFFIX, ACC_T, EVAL_FN)                                                    \
    extern "C" __global__ void fused_elem_vm_reduce_all_##SUFFIX(                                                \
        ElemVMProgram prog, ElemVMPtrs ptrs, uint64_t reduce_out_ptr, uint64_t n, uint32_t red_meta              \
    ) {                                                                                                          \
        __shared__ ACC_T smem[8];                                                                                \
        const uint8_t ret_reg = static_cast<uint8_t>(red_meta & 0xFFU);                                          \
        const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                       \
        const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;                                   \
        SinglePtrResolver res{ptrs};                                                                             \
        ACC_T acc = static_cast<ACC_T>(0);                                                                       \
        for (uint64_t i = tid; i < n; i += stride) {                                                             \
            acc += EVAL_FN(prog, i, res, ret_reg);                                                               \
        }                                                                                                        \
        for (int offset = 16; offset > 0; offset >>= 1) {                                                        \
            acc += vmred_shfl_down<ACC_T>(acc, offset);                                                          \
        }                                                                                                        \
        const uint32_t lane = threadIdx.x & 31U;                                                                 \
        const uint32_t warp = threadIdx.x >> 5;                                                                  \
        if (lane == 0U) smem[warp] = acc;                                                                        \
        __syncthreads();                                                                                         \
        if (warp == 0U) {                                                                                        \
            ACC_T v = (lane < 8U) ? smem[lane] : static_cast<ACC_T>(0);                                          \
            for (int offset = 4; offset > 0; offset >>= 1) {                                                     \
                v += vmred_shfl_down<ACC_T>(v, offset);                                                          \
            }                                                                                                    \
            if (lane == 0U) {                                                                                    \
                vmred_atomic_add<ACC_T>(reduce_out_ptr, v);                                                      \
            }                                                                                                    \
        }                                                                                                        \
    }

// --- Domain instantiations ---

__device__ __forceinline__ float vmred_eval_f32(const ElemVMProgram& prog, uint64_t i, const SinglePtrResolver& res, uint8_t ret_reg) {
    return elem_vm_exec_f32<SinglePtrResolver, true>(prog, i, res, ret_reg);
}
__device__ __forceinline__ ElemVMVec<float, 4> vmred_eval_vec_f32(const ElemVMProgram& prog, uint64_t i0, const SinglePtrResolver& res, uint8_t ret_reg) {
    return elem_vm_exec_f32_vec4<SinglePtrResolver, true>(prog, i0, res, ret_reg);
}
__device__ __forceinline__ double vmred_eval_f64(const ElemVMProgram& prog, uint64_t i, const SinglePtrResolver& res, uint8_t ret_reg) {
    return elem_vm_exec_f64<SinglePtrResolver, true>(prog, i, res, ret_reg);
}
__device__ __forceinline__ ElemVMVec<double, 2> vmred_eval_vec_f64(const ElemVMProgram& prog, uint64_t i0, const SinglePtrResolver& res, uint8_t ret_reg) {
    return elem_vm_exec_f64_vec2<SinglePtrResolver, true>(prog, i0, res, ret_reg);
}

DEFINE_ELEM_VM_REDUCE_KERNELS(f32, float,  4, vmred_eval_f32, vmred_eval_vec_f32, elem_vm_store_f32, vmred_init_f32, vmred_combine_f32)
DEFINE_ELEM_VM_REDUCE_KERNELS(f64, double, 2, vmred_eval_f64, vmred_eval_vec_f64, elem_vm_store_f64, vmred_init_f64, vmred_combine_f64)
DEFINE_ELEM_VM_REDUCE_ALL_SUM(f32, float,  vmred_eval_f32)
DEFINE_ELEM_VM_REDUCE_ALL_SUM(f64, double, vmred_eval_f64)

// Zero-spill vectorized fast paths for full-tensor LogSumExp / softmax denominator:
//   out = sum_{i=0..n-1} expf(float(x[i]) - float(*max_ptr))
// Avoids ElemVM register-file .local spills on large vocab reductions (e.g. 131K logits).
__device__ __forceinline__ void vmred_finish_block_sum_f32(float acc, float* __restrict__ out) {
    __shared__ float smem[8];
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += vmred_shfl_down<float>(acc, offset);
    }
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0U) smem[warp] = acc;
    __syncthreads();
    if (warp == 0U) {
        float v = (lane < 8U) ? smem[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            v += vmred_shfl_down<float>(v, offset);
        }
        if (lane == 0U) {
            atomicAdd(out, v);
        }
    }
}

extern "C" __global__ void fused_reduce_sum_exp_sub_f32(
    const float* __restrict__ x,
    const uint8_t* __restrict__ max_ptr,
    float* __restrict__ out,
    uint64_t n,
    uint32_t max_dt
) {
    const float max_v = elem_vm_load_f32(reinterpret_cast<uint64_t>(max_ptr), 0ULL, static_cast<uint8_t>(max_dt));
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    float acc = 0.0f;
    if ((reinterpret_cast<uintptr_t>(x) & 15ULL) == 0ULL) {
        const uint64_t vec_n = n >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (uint64_t v = tid; v < vec_n; v += stride) {
            float4 f = x4[v];
            acc += expf(f.x - max_v) + expf(f.y - max_v) + expf(f.z - max_v) + expf(f.w - max_v);
        }
        for (uint64_t i = (vec_n << 2) + tid; i < n; i += stride) {
            acc += expf(x[i] - max_v);
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            acc += expf(x[i] - max_v);
        }
    }
    vmred_finish_block_sum_f32(acc, out);
}

extern "C" __global__ void fused_reduce_sum_exp_sub_bf16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ max_ptr,
    float* __restrict__ out,
    uint64_t n,
    uint32_t max_dt
) {
    const float max_v = elem_vm_load_f32(reinterpret_cast<uint64_t>(max_ptr), 0ULL, static_cast<uint8_t>(max_dt));
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    float acc = 0.0f;
    if ((reinterpret_cast<uintptr_t>(x) & 15ULL) == 0ULL) {
        const uint64_t vec_n = n >> 3;
        const uint4* x8 = reinterpret_cast<const uint4*>(x);
        for (uint64_t v = tid; v < vec_n; v += stride) {
            uint4 q = x8[v];
            acc += expf(bf16_to_f32(static_cast<uint16_t>(q.x & 0xFFFFU)) - max_v);
            acc += expf(bf16_to_f32(static_cast<uint16_t>(q.x >> 16))     - max_v);
            acc += expf(bf16_to_f32(static_cast<uint16_t>(q.y & 0xFFFFU)) - max_v);
            acc += expf(bf16_to_f32(static_cast<uint16_t>(q.y >> 16))     - max_v);
            acc += expf(bf16_to_f32(static_cast<uint16_t>(q.z & 0xFFFFU)) - max_v);
            acc += expf(bf16_to_f32(static_cast<uint16_t>(q.z >> 16))     - max_v);
            acc += expf(bf16_to_f32(static_cast<uint16_t>(q.w & 0xFFFFU)) - max_v);
            acc += expf(bf16_to_f32(static_cast<uint16_t>(q.w >> 16))     - max_v);
        }
        for (uint64_t i = (vec_n << 3) + tid; i < n; i += stride) {
            acc += expf(bf16_to_f32(x[i]) - max_v);
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            acc += expf(bf16_to_f32(x[i]) - max_v);
        }
    }
    vmred_finish_block_sum_f32(acc, out);
}

extern "C" __global__ void fused_reduce_sum_exp_sub_f16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ max_ptr,
    float* __restrict__ out,
    uint64_t n,
    uint32_t max_dt
) {
    const float max_v = elem_vm_load_f32(reinterpret_cast<uint64_t>(max_ptr), 0ULL, static_cast<uint8_t>(max_dt));
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    float acc = 0.0f;
    if ((reinterpret_cast<uintptr_t>(x) & 15ULL) == 0ULL) {
        const uint64_t vec_n = n >> 3;
        const uint4* x8 = reinterpret_cast<const uint4*>(x);
        for (uint64_t v = tid; v < vec_n; v += stride) {
            uint4 q = x8[v];
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&q.x));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&q.y));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&q.z));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&q.w));
            acc += expf(f0.x - max_v) + expf(f0.y - max_v);
            acc += expf(f1.x - max_v) + expf(f1.y - max_v);
            acc += expf(f2.x - max_v) + expf(f2.y - max_v);
            acc += expf(f3.x - max_v) + expf(f3.y - max_v);
        }
        for (uint64_t i = (vec_n << 3) + tid; i < n; i += stride) {
            acc += expf(f16_to_f32(x[i]) - max_v);
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            acc += expf(f16_to_f32(x[i]) - max_v);
        }
    }
    vmred_finish_block_sum_f32(acc, out);
}

#define DEFINE_ELEM_VM_REDUCE_SIGNED_INT(SUFFIX, T, U, BITS, VEC, MIN_V, MAX_V)                                  \
    __device__ __forceinline__ T vmred_eval_##SUFFIX(const ElemVMProgram& prog, uint64_t i, const SinglePtrResolver& res, uint8_t ret_reg) { \
        return elem_vm_exec_int<T, U, BITS, true, SinglePtrResolver, true>(prog, i, res, ret_reg);               \
    }                                                                                                            \
    __device__ __forceinline__ ElemVMVec<T, VEC> vmred_eval_vec_##SUFFIX(const ElemVMProgram& prog, uint64_t i0, const SinglePtrResolver& res, uint8_t ret_reg) { \
        return elem_vm_exec_int_vec<T, U, BITS, true, VEC, SinglePtrResolver, true>(prog, i0, res, ret_reg);     \
    }                                                                                                            \
    __device__ __forceinline__ T vmred_init_##SUFFIX(uint32_t op) { return vmred_init_int<T, U, MIN_V, MAX_V>(op); } \
    __device__ __forceinline__ T vmred_comb_##SUFFIX(T a, T b, uint32_t op) { return vmred_combine_int<T, U>(a, b, op); } \
    DEFINE_ELEM_VM_REDUCE_KERNELS(SUFFIX, T, VEC, vmred_eval_##SUFFIX, vmred_eval_vec_##SUFFIX, elem_vm_store_int<T>, vmred_init_##SUFFIX, vmred_comb_##SUFFIX)

#define DEFINE_ELEM_VM_REDUCE_UNSIGNED_INT(SUFFIX, U, BITS, VEC, MAX_V)                                          \
    __device__ __forceinline__ U vmred_eval_##SUFFIX(const ElemVMProgram& prog, uint64_t i, const SinglePtrResolver& res, uint8_t ret_reg) { \
        return elem_vm_exec_int<U, U, BITS, false, SinglePtrResolver, true>(prog, i, res, ret_reg);              \
    }                                                                                                            \
    __device__ __forceinline__ ElemVMVec<U, VEC> vmred_eval_vec_##SUFFIX(const ElemVMProgram& prog, uint64_t i0, const SinglePtrResolver& res, uint8_t ret_reg) { \
        return elem_vm_exec_int_vec<U, U, BITS, false, VEC, SinglePtrResolver, true>(prog, i0, res, ret_reg);    \
    }                                                                                                            \
    __device__ __forceinline__ U vmred_init_##SUFFIX(uint32_t op) { return vmred_init_int<U, U, 0, MAX_V>(op); } \
    __device__ __forceinline__ U vmred_comb_##SUFFIX(U a, U b, uint32_t op) { return vmred_combine_int<U, U>(a, b, op); } \
    DEFINE_ELEM_VM_REDUCE_KERNELS(SUFFIX, U, VEC, vmred_eval_##SUFFIX, vmred_eval_vec_##SUFFIX, elem_vm_store_int<U>, vmred_init_##SUFFIX, vmred_comb_##SUFFIX)

DEFINE_ELEM_VM_REDUCE_SIGNED_INT(i8,  int8_t,  uint8_t,  8,  4, SCHAR_MIN, SCHAR_MAX)
DEFINE_ELEM_VM_REDUCE_SIGNED_INT(i16, int16_t, uint16_t, 16, 4, SHRT_MIN,  SHRT_MAX)
DEFINE_ELEM_VM_REDUCE_SIGNED_INT(i32, int32_t, uint32_t, 32, 4, INT_MIN,   INT_MAX)
DEFINE_ELEM_VM_REDUCE_SIGNED_INT(i64, int64_t, uint64_t, 64, 2, LLONG_MIN, LLONG_MAX)

DEFINE_ELEM_VM_REDUCE_UNSIGNED_INT(u8,  uint8_t,  8,  4, UCHAR_MAX)
DEFINE_ELEM_VM_REDUCE_UNSIGNED_INT(u16, uint16_t, 16, 4, USHRT_MAX)
DEFINE_ELEM_VM_REDUCE_UNSIGNED_INT(u32, uint32_t, 32, 4, UINT_MAX)
DEFINE_ELEM_VM_REDUCE_UNSIGNED_INT(u64, uint64_t, 64, 2, ULLONG_MAX)

DEFINE_ELEM_VM_REDUCE_ALL_SUM(i32, int32_t,  vmred_eval_i32)
DEFINE_ELEM_VM_REDUCE_ALL_SUM(i64, int64_t,  vmred_eval_i64)
DEFINE_ELEM_VM_REDUCE_ALL_SUM(u32, uint32_t, vmred_eval_u32)
DEFINE_ELEM_VM_REDUCE_ALL_SUM(u64, uint64_t, vmred_eval_u64)
