// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Reductions, ArgMinMax, CumSum/CumMax scans, and counter-based RNG (Philox, ThreeFry, SplitMix64)
// CUDA kernels for GoMLX. Compiled to compute_75 PTX.

#include "common.cuh"
#include <limits.h>

// ============================================================================
// 1. Multi-axis Reductions (Sum, Product, Max, Min, Bitwise*, Logical*)
// ============================================================================

enum ReduceOp : uint32_t {
    RED_SUM      = 0,
    RED_PROD     = 1,
    RED_MAX      = 2,
    RED_MIN      = 3,
    RED_BIT_AND  = 4,
    RED_BIT_OR   = 5,
    RED_BIT_XOR  = 6,
    RED_LOG_AND  = 7,
    RED_LOG_OR   = 8,
    RED_LOG_XOR  = 9,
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

__device__ __forceinline__ uint64_t decode_base_off(uint64_t idx, const uint64_t* dims, const uint64_t* strides, uint32_t rank) {
    if (rank == 0U) return 0ULL;
    if (rank == 1U) return idx * strides[0];
    uint64_t off = 0;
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

__device__ __forceinline__ float red_init_f32(uint32_t op) {
    switch (op) {
        case RED_SUM:  return 0.0f;
        case RED_PROD: return 1.0f;
        case RED_MAX:  return -INFINITY;
        case RED_MIN:  return INFINITY;
        default:       return 0.0f;
    }
}

__device__ __forceinline__ float red_combine_f32(float a, float b, uint32_t op) {
    switch (op) {
        case RED_SUM:  return a + b;
        case RED_PROD: return a * b;
        case RED_MAX:  return (isnan(a) || isnan(b)) ? NAN : (a > b ? a : b);
        case RED_MIN:  return (isnan(a) || isnan(b)) ? NAN : (a < b ? a : b);
        default:       return a;
    }
}

__device__ __forceinline__ double red_init_f64(uint32_t op) {
    switch (op) {
        case RED_SUM:  return 0.0;
        case RED_PROD: return 1.0;
        case RED_MAX:  return -static_cast<double>(INFINITY);
        case RED_MIN:  return static_cast<double>(INFINITY);
        default:       return 0.0;
    }
}

__device__ __forceinline__ double red_combine_f64(double a, double b, uint32_t op) {
    switch (op) {
        case RED_SUM:  return a + b;
        case RED_PROD: return a * b;
        case RED_MAX:  return (isnan(a) || isnan(b)) ? static_cast<double>(NAN) : (a > b ? a : b);
        case RED_MIN:  return (isnan(a) || isnan(b)) ? static_cast<double>(NAN) : (a < b ? a : b);
        default:       return a;
    }
}

template <typename T, typename U, T MIN_V, T MAX_V>
__device__ __forceinline__ T red_init_int(uint32_t op) {
    switch (op) {
        case RED_SUM:     return static_cast<T>(0);
        case RED_PROD:    return static_cast<T>(1);
        case RED_MAX:     return MIN_V;
        case RED_MIN:     return MAX_V;
        case RED_BIT_AND: return static_cast<T>(~static_cast<U>(0));
        case RED_BIT_OR:  return static_cast<T>(0);
        case RED_BIT_XOR: return static_cast<T>(0);
        default:          return static_cast<T>(0);
    }
}

template <typename T, typename U>
__device__ __forceinline__ T red_combine_int(T a, T b, uint32_t op) {
    switch (op) {
        case RED_SUM:     return static_cast<T>(a + b);
        case RED_PROD:    return static_cast<T>(a * b);
        case RED_MAX:     return a > b ? a : b;
        case RED_MIN:     return a < b ? a : b;
        case RED_BIT_AND: return static_cast<T>(static_cast<U>(a) & static_cast<U>(b));
        case RED_BIT_OR:  return static_cast<T>(static_cast<U>(a) | static_cast<U>(b));
        case RED_BIT_XOR: return static_cast<T>(static_cast<U>(a) ^ static_cast<U>(b));
        default:          return a;
    }
}

// Block-per-output-element parallel reduction (blockDim.x == 256, power of 2).
// Fast-paths contiguous trailing-axis reductions (e.g., RMSNorm/LayerNorm/mean/var) without div/mod.
#define DEFINE_REDUCE_BLOCK(SUFFIX, IN_T, ACC_T, LOAD_EXPR, STORE_EXPR, INIT_FN, COMBINE_FN)                     \
    extern "C" __global__ void reduce_##SUFFIX(                                                                  \
        const IN_T* in, IN_T* out, uint64_t out_size, uint32_t op, ReduceSpec spec) {                            \
        uint64_t out_idx = static_cast<uint64_t>(blockIdx.x);                                                    \
        if (out_idx >= out_size) return;                                                                         \
        __shared__ ACC_T smem[256];                                                                              \
        uint64_t out_base = decode_base_off(out_idx, spec.out_dims, spec.out_in_strides, spec.out_rank);         \
        ACC_T acc = INIT_FN(op);                                                                                 \
        if (spec.red_rank == 1U && spec.red_in_strides[0] == 1ULL) {                                             \
            const IN_T* row = in + out_base;                                                                     \
            for (uint64_t r = threadIdx.x; r < spec.red_size; r += blockDim.x) {                                 \
                acc = COMBINE_FN(acc, LOAD_EXPR(row[r]), op);                                                    \
            }                                                                                                    \
        } else {                                                                                                 \
            for (uint64_t r = threadIdx.x; r < spec.red_size; r += blockDim.x) {                                 \
                uint64_t red_off = decode_base_off(r, spec.red_dims, spec.red_in_strides, spec.red_rank);        \
                ACC_T v = LOAD_EXPR(in[out_base + red_off]);                                                     \
                acc = COMBINE_FN(acc, v, op);                                                                    \
            }                                                                                                    \
        }                                                                                                        \
        smem[threadIdx.x] = acc;                                                                                 \
        __syncthreads();                                                                                         \
        for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {                                                      \
            if (threadIdx.x < s) {                                                                               \
                smem[threadIdx.x] = COMBINE_FN(smem[threadIdx.x], smem[threadIdx.x + s], op);                    \
            }                                                                                                    \
            __syncthreads();                                                                                     \
        }                                                                                                        \
        if (threadIdx.x == 0) {                                                                                  \
            out[out_idx] = STORE_EXPR(smem[0]);                                                                  \
        }                                                                                                        \
    }

// Coalesced 2D multi-block leading-axis Float32 sum reduction: in[R, C] -> out[C] (zero-initialized).
// blockDim = (32, 8), gridDim = (ceil(C/32), numRowTiles).
extern "C" __global__ void reduce_sum_leading_f32(
    const float* __restrict__ in, float* __restrict__ out, uint64_t R, uint64_t C
) {
    __shared__ float smem[8][32];
    uint64_t c = static_cast<uint64_t>(blockIdx.x) * 32ULL + threadIdx.x;
    uint64_t row_start = static_cast<uint64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    uint64_t row_stride = static_cast<uint64_t>(gridDim.y) * blockDim.y;
    float acc = 0.0f;
    if (c < C) {
        for (uint64_t r = row_start; r < R; r += row_stride) {
            acc += in[r * C + c];
        }
    }
    smem[threadIdx.y][threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.y == 0U && c < C) {
        float tot = smem[0][threadIdx.x] + smem[1][threadIdx.x] +
                    smem[2][threadIdx.x] + smem[3][threadIdx.x] +
                    smem[4][threadIdx.x] + smem[5][threadIdx.x] +
                    smem[6][threadIdx.x] + smem[7][threadIdx.x];
        if (gridDim.y == 1U) {
            out[c] = tot;
        } else {
            atomicAdd(&out[c], tot);
        }
    }
}

// Multi-block 128-bit vectorized full Float32 sum reduction: in[N] -> out[0] (zero-initialized).
extern "C" __global__ void reduce_sum_all_f32(
    const float* __restrict__ in, float* __restrict__ out, uint64_t N
) {
    __shared__ float warp_sums[8];
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    float acc = 0.0f;
    if ((reinterpret_cast<uintptr_t>(in) & 15U) == 0U) {
        uint64_t n4 = N >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(in);
        for (uint64_t i = tid; i < n4; i += stride) {
            float4 v = in4[i];
            acc += (v.x + v.y) + (v.z + v.w);
        }
        uint64_t tail_start = n4 << 2;
        for (uint64_t i = tail_start + tid; i < N; i += stride) {
            acc += in[i];
        }
    } else {
        for (uint64_t i = tid; i < N; i += stride) {
            acc += in[i];
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, off);
    }
    uint32_t lane = threadIdx.x & 31U;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0U) {
        warp_sums[wid] = acc;
    }
    __syncthreads();
    if (wid == 0U) {
        float v = (lane < 8U) ? warp_sums[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFU, v, off);
        }
        if (lane == 0U) {
            atomicAdd(out, v);
        }
    }
}

// Two-stage deterministic 128-bit vectorized multi-block full-tensor reduction
// (Sum=0, Product=1, Max=2, Min=3) across Float32, Float64, Float16, and BFloat16.
__device__ __forceinline__ float red_max_f32(float a, float b) {
    return (isnan(a) || isnan(b)) ? NAN : (a > b ? a : b);
}
__device__ __forceinline__ float red_min_f32(float a, float b) {
    return (isnan(a) || isnan(b)) ? NAN : (a < b ? a : b);
}
__device__ __forceinline__ double red_max_f64(double a, double b) {
    return (isnan(a) || isnan(b)) ? static_cast<double>(NAN) : (a > b ? a : b);
}
__device__ __forceinline__ double red_min_f64(double a, double b) {
    return (isnan(a) || isnan(b)) ? static_cast<double>(NAN) : (a < b ? a : b);
}

template <typename AccT>
__device__ __forceinline__ AccT red_all_block_reduce(AccT acc, uint32_t op);

template <>
__device__ __forceinline__ float red_all_block_reduce<float>(float acc, uint32_t op) {
    __shared__ float smem[8];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc = red_combine_f32(acc, __shfl_down_sync(0xFFFFFFFFU, acc, off), op);
    }
    uint32_t lane = threadIdx.x & 31U;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0U) smem[wid] = acc;
    __syncthreads();
    if (wid == 0U) {
        float v = (lane < 8U) ? smem[lane] : red_init_f32(op);
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v = red_combine_f32(v, __shfl_down_sync(0xFFFFFFFFU, v, off), op);
        }
        return v;
    }
    return acc;
}

template <>
__device__ __forceinline__ double red_all_block_reduce<double>(double acc, uint32_t op) {
    __shared__ double smem[8];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc = red_combine_f64(acc, __shfl_down_sync(0xFFFFFFFFU, acc, off), op);
    }
    uint32_t lane = threadIdx.x & 31U;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0U) smem[wid] = acc;
    __syncthreads();
    if (wid == 0U) {
        double v = (lane < 8U) ? smem[lane] : red_init_f64(op);
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v = red_combine_f64(v, __shfl_down_sync(0xFFFFFFFFU, v, off), op);
        }
        return v;
    }
    return acc;
}

extern "C" __global__ void reduce_all_stage1_f32(
    const float* __restrict__ in, float* __restrict__ partials, uint64_t N, uint32_t op
) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    float acc = red_init_f32(op);
    if ((reinterpret_cast<uintptr_t>(in) & 15U) == 0U) {
        uint64_t n4 = N >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(in);
        if (op == RED_MAX) {
            for (uint64_t i = tid; i < n4; i += stride) {
                float4 v = in4[i];
                acc = red_max_f32(acc, red_max_f32(red_max_f32(v.x, v.y), red_max_f32(v.z, v.w)));
            }
        } else if (op == RED_MIN) {
            for (uint64_t i = tid; i < n4; i += stride) {
                float4 v = in4[i];
                acc = red_min_f32(acc, red_min_f32(red_min_f32(v.x, v.y), red_min_f32(v.z, v.w)));
            }
        } else if (op == RED_SUM) {
            for (uint64_t i = tid; i < n4; i += stride) {
                float4 v = in4[i];
                acc += (v.x + v.y) + (v.z + v.w);
            }
        } else {
            for (uint64_t i = tid; i < n4; i += stride) {
                float4 v = in4[i];
                acc *= (v.x * v.y) * (v.z * v.w);
            }
        }
        for (uint64_t i = (n4 << 2) + tid; i < N; i += stride) {
            acc = red_combine_f32(acc, in[i], op);
        }
    } else {
        for (uint64_t i = tid; i < N; i += stride) {
            acc = red_combine_f32(acc, in[i], op);
        }
    }
    float res = red_all_block_reduce<float>(acc, op);
    if (threadIdx.x == 0U) {
        partials[blockIdx.x] = res;
    }
}

extern "C" __global__ void reduce_all_stage2_f32(
    const float* __restrict__ partials, float* __restrict__ out, uint32_t count, uint32_t op
) {
    float acc = red_init_f32(op);
    for (uint32_t i = threadIdx.x; i < count; i += 256U) {
        acc = red_combine_f32(acc, partials[i], op);
    }
    float res = red_all_block_reduce<float>(acc, op);
    if (threadIdx.x == 0U) {
        out[0] = res;
    }
}

extern "C" __global__ void reduce_all_stage1_f64(
    const double* __restrict__ in, double* __restrict__ partials, uint64_t N, uint32_t op
) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    double acc = red_init_f64(op);
    if ((reinterpret_cast<uintptr_t>(in) & 15U) == 0U) {
        uint64_t n2 = N >> 1;
        const double2* in2 = reinterpret_cast<const double2*>(in);
        if (op == RED_MAX) {
            for (uint64_t i = tid; i < n2; i += stride) {
                double2 v = in2[i];
                acc = red_max_f64(acc, red_max_f64(v.x, v.y));
            }
        } else if (op == RED_MIN) {
            for (uint64_t i = tid; i < n2; i += stride) {
                double2 v = in2[i];
                acc = red_min_f64(acc, red_min_f64(v.x, v.y));
            }
        } else if (op == RED_SUM) {
            for (uint64_t i = tid; i < n2; i += stride) {
                double2 v = in2[i];
                acc += v.x + v.y;
            }
        } else {
            for (uint64_t i = tid; i < n2; i += stride) {
                double2 v = in2[i];
                acc *= v.x * v.y;
            }
        }
        for (uint64_t i = (n2 << 1) + tid; i < N; i += stride) {
            acc = red_combine_f64(acc, in[i], op);
        }
    } else {
        for (uint64_t i = tid; i < N; i += stride) {
            acc = red_combine_f64(acc, in[i], op);
        }
    }
    double res = red_all_block_reduce<double>(acc, op);
    if (threadIdx.x == 0U) {
        partials[blockIdx.x] = res;
    }
}

extern "C" __global__ void reduce_all_stage2_f64(
    const double* __restrict__ partials, double* __restrict__ out, uint32_t count, uint32_t op
) {
    double acc = red_init_f64(op);
    for (uint32_t i = threadIdx.x; i < count; i += 256U) {
        acc = red_combine_f64(acc, partials[i], op);
    }
    double res = red_all_block_reduce<double>(acc, op);
    if (threadIdx.x == 0U) {
        out[0] = res;
    }
}

template <bool IS_BF16>
__device__ __forceinline__ void reduce_all_stage1_half_impl(
    const uint16_t* __restrict__ in, float* __restrict__ partials, uint64_t N, uint32_t op
) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    float acc = red_init_f32(op);
    if ((reinterpret_cast<uintptr_t>(in) & 15U) == 0U) {
        uint64_t n8 = N >> 3;
        const uint4* in8 = reinterpret_cast<const uint4*>(in);
        for (uint64_t i = tid; i < n8; i += stride) {
            uint4 raw = in8[i];
            const uint16_t* p = reinterpret_cast<const uint16_t*>(&raw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = IS_BF16 ? bf16_to_f32(p[j]) : f16_to_f32(p[j]);
                acc = red_combine_f32(acc, v, op);
            }
        }
        for (uint64_t i = (n8 << 3) + tid; i < N; i += stride) {
            float v = IS_BF16 ? bf16_to_f32(in[i]) : f16_to_f32(in[i]);
            acc = red_combine_f32(acc, v, op);
        }
    } else {
        for (uint64_t i = tid; i < N; i += stride) {
            float v = IS_BF16 ? bf16_to_f32(in[i]) : f16_to_f32(in[i]);
            acc = red_combine_f32(acc, v, op);
        }
    }
    float res = red_all_block_reduce<float>(acc, op);
    if (threadIdx.x == 0U) {
        partials[blockIdx.x] = res;
    }
}

template <bool IS_BF16>
__device__ __forceinline__ void reduce_all_stage2_half_impl(
    const float* __restrict__ partials, uint16_t* __restrict__ out, uint32_t count, uint32_t op
) {
    float acc = red_init_f32(op);
    for (uint32_t i = threadIdx.x; i < count; i += 256U) {
        acc = red_combine_f32(acc, partials[i], op);
    }
    float res = red_all_block_reduce<float>(acc, op);
    if (threadIdx.x == 0U) {
        out[0] = IS_BF16 ? f32_to_bf16(res) : f32_to_f16(res);
    }
}

extern "C" __global__ void reduce_all_stage1_f16(
    const uint16_t* __restrict__ in, float* __restrict__ partials, uint64_t N, uint32_t op
) {
    reduce_all_stage1_half_impl<false>(in, partials, N, op);
}

extern "C" __global__ void reduce_all_stage2_f16(
    const float* __restrict__ partials, uint16_t* __restrict__ out, uint32_t count, uint32_t op
) {
    reduce_all_stage2_half_impl<false>(partials, out, count, op);
}

extern "C" __global__ void reduce_all_stage1_bf16(
    const uint16_t* __restrict__ in, float* __restrict__ partials, uint64_t N, uint32_t op
) {
    reduce_all_stage1_half_impl<true>(in, partials, N, op);
}

extern "C" __global__ void reduce_all_stage2_bf16(
    const float* __restrict__ partials, uint16_t* __restrict__ out, uint32_t count, uint32_t op
) {
    reduce_all_stage2_half_impl<true>(partials, out, count, op);
}

// Specialized float32-accumulator block reduction using warp shuffles (1 __syncthreads() instead of 8).
#define DEFINE_REDUCE_BLOCK_F32(SUFFIX, IN_T, LOAD_EXPR, STORE_EXPR)                                             \
    extern "C" __global__ void reduce_##SUFFIX(                                                                  \
        const IN_T* in, IN_T* out, uint64_t out_size, uint32_t op, ReduceSpec spec) {                            \
        uint64_t out_idx = static_cast<uint64_t>(blockIdx.x);                                                    \
        if (out_idx >= out_size) return;                                                                         \
        __shared__ float smem[8];                                                                                \
        uint64_t out_base = decode_base_off(out_idx, spec.out_dims, spec.out_in_strides, spec.out_rank);         \
        float acc = red_init_f32(op);                                                                            \
        if (spec.red_rank == 1U && spec.red_in_strides[0] == 1ULL) {                                             \
            const IN_T* row = in + out_base;                                                                     \
            for (uint64_t r = threadIdx.x; r < spec.red_size; r += 256ULL) {                                     \
                acc = red_combine_f32(acc, LOAD_EXPR(row[r]), op);                                               \
            }                                                                                                    \
        } else {                                                                                                 \
            for (uint64_t r = threadIdx.x; r < spec.red_size; r += 256ULL) {                                     \
                uint64_t red_off = decode_base_off(r, spec.red_dims, spec.red_in_strides, spec.red_rank);        \
                acc = red_combine_f32(acc, LOAD_EXPR(in[out_base + red_off]), op);                               \
            }                                                                                                    \
        }                                                                                                        \
        for (int offset = 16; offset > 0; offset >>= 1) {                                                        \
            acc = red_combine_f32(acc, __shfl_down_sync(0xFFFFFFFFU, acc, offset), op);                          \
        }                                                                                                        \
        int lane = threadIdx.x & 31;                                                                             \
        int warp = threadIdx.x >> 5;                                                                             \
        if (lane == 0) smem[warp] = acc;                                                                         \
        __syncthreads();                                                                                         \
        if (warp == 0) {                                                                                         \
            float v = (lane < 8) ? smem[lane] : red_init_f32(op);                                                \
            for (int offset = 4; offset > 0; offset >>= 1) {                                                     \
                v = red_combine_f32(v, __shfl_down_sync(0xFFFFFFFFU, v, offset), op);                            \
            }                                                                                                    \
            if (lane == 0) {                                                                                     \
                out[out_idx] = STORE_EXPR(v);                                                                    \
            }                                                                                                    \
        }                                                                                                        \
    }

// Warp-per-output-element contiguous trailing reduction (8 warps per 256-thread block,
// ZERO shared memory, ZERO __syncthreads()). Ideal for red_size in [9..512] across many rows
// (e.g., KAN B-spline [N, 23] -> [N], PWL [B, 52] -> [B], small-channel reductions).
#define DEFINE_REDUCE_WARP_F32(SUFFIX, IN_T, LOAD_EXPR, STORE_EXPR)                                              \
    extern "C" __global__ void reduce_warp_##SUFFIX(                                                             \
        const IN_T* __restrict__ in, IN_T* __restrict__ out, uint64_t out_size, uint32_t op, ReduceSpec spec) {  \
        uint32_t lane = threadIdx.x & 31U;                                                                       \
        uint64_t out_idx = static_cast<uint64_t>(blockIdx.x) * 8ULL + static_cast<uint64_t>(threadIdx.x >> 5);   \
        if (out_idx >= out_size) return;                                                                         \
        uint64_t out_base = decode_base_off(out_idx, spec.out_dims, spec.out_in_strides, spec.out_rank);         \
        const IN_T* row = in + out_base;                                                                         \
        float acc = red_init_f32(op);                                                                            \
        for (uint64_t r = lane; r < spec.red_size; r += 32ULL) {                                                 \
            acc = red_combine_f32(acc, LOAD_EXPR(row[r]), op);                                                   \
        }                                                                                                        \
        for (int offset = 16; offset > 0; offset >>= 1) {                                                        \
            acc = red_combine_f32(acc, __shfl_down_sync(0xFFFFFFFFU, acc, offset), op);                          \
        }                                                                                                        \
        if (lane == 0U) {                                                                                        \
            out[out_idx] = STORE_EXPR(acc);                                                                      \
        }                                                                                                        \
    }

// Thread-per-output-element small reduction (256 threads/block, ZERO shared memory, ZERO __syncthreads()).
// Ideal for tiny contiguous reductions (red_size <= 8) and small non-contiguous / middle-axis reductions
// (e.g., [B, 4, 69] -> [B, 69], where adjacent threads coalesce across the inner kept axis).
#define DEFINE_REDUCE_SMALL(SUFFIX, IN_T, ACC_T, LOAD_EXPR, STORE_EXPR, INIT_FN, COMBINE_FN)                     \
    extern "C" __global__ void reduce_small_##SUFFIX(                                                            \
        const IN_T* __restrict__ in, IN_T* __restrict__ out, uint64_t out_size, uint32_t op, ReduceSpec spec) {  \
        uint64_t out_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                         \
        if (out_idx >= out_size) return;                                                                         \
        uint64_t out_base = decode_base_off(out_idx, spec.out_dims, spec.out_in_strides, spec.out_rank);         \
        ACC_T acc = INIT_FN(op);                                                                                 \
        if (spec.red_rank == 1U) {                                                                               \
            uint64_t rstride = spec.red_in_strides[0];                                                           \
            const IN_T* base = in + out_base;                                                                    \
            for (uint64_t r = 0; r < spec.red_size; ++r) {                                                       \
                acc = COMBINE_FN(acc, LOAD_EXPR(base[r * rstride]), op);                                         \
            }                                                                                                    \
        } else {                                                                                                 \
            for (uint64_t r = 0; r < spec.red_size; ++r) {                                                       \
                uint64_t red_off = decode_base_off(r, spec.red_dims, spec.red_in_strides, spec.red_rank);        \
                acc = COMBINE_FN(acc, LOAD_EXPR(in[out_base + red_off]), op);                                    \
            }                                                                                                    \
        }                                                                                                        \
        out[out_idx] = STORE_EXPR(acc);                                                                          \
    }

#define IDENTITY_CAST(x) (x)

DEFINE_REDUCE_BLOCK_F32(f32,  float,    IDENTITY_CAST, IDENTITY_CAST)
DEFINE_REDUCE_BLOCK(f64,      double,   double, IDENTITY_CAST, IDENTITY_CAST, red_init_f64, red_combine_f64)
DEFINE_REDUCE_BLOCK_F32(f16,  uint16_t, f16_to_f32,    f32_to_f16)
DEFINE_REDUCE_BLOCK_F32(bf16, uint16_t, bf16_to_f32,   f32_to_bf16)

DEFINE_REDUCE_WARP_F32(f32,   float,    IDENTITY_CAST, IDENTITY_CAST)
DEFINE_REDUCE_WARP_F32(f16,   uint16_t, f16_to_f32,    f32_to_f16)
DEFINE_REDUCE_WARP_F32(bf16,  uint16_t, bf16_to_f32,   f32_to_bf16)

DEFINE_REDUCE_SMALL(f32,  float,    float,  IDENTITY_CAST, IDENTITY_CAST, red_init_f32, red_combine_f32)
DEFINE_REDUCE_SMALL(f64,  double,   double, IDENTITY_CAST, IDENTITY_CAST, red_init_f64, red_combine_f64)
DEFINE_REDUCE_SMALL(f16,  uint16_t, float,  f16_to_f32,    f32_to_f16,    red_init_f32, red_combine_f32)
DEFINE_REDUCE_SMALL(bf16, uint16_t, float,  bf16_to_f32,   f32_to_bf16,   red_init_f32, red_combine_f32)

__device__ __forceinline__ int8_t   init_i8(uint32_t op)  { return red_init_int<int8_t,   uint8_t,  SCHAR_MIN, SCHAR_MAX>(op); }
__device__ __forceinline__ int16_t  init_i16(uint32_t op) { return red_init_int<int16_t,  uint16_t, SHRT_MIN,  SHRT_MAX>(op); }
__device__ __forceinline__ int32_t  init_i32(uint32_t op) { return red_init_int<int32_t,  uint32_t, INT_MIN,   INT_MAX>(op); }
__device__ __forceinline__ int64_t  init_i64(uint32_t op) { return red_init_int<int64_t,  uint64_t, LLONG_MIN, LLONG_MAX>(op); }
__device__ __forceinline__ uint8_t  init_u8(uint32_t op)  { return red_init_int<uint8_t,  uint8_t,  0,         UCHAR_MAX>(op); }
__device__ __forceinline__ uint16_t init_u16(uint32_t op) { return red_init_int<uint16_t, uint16_t, 0,         USHRT_MAX>(op); }
__device__ __forceinline__ uint32_t init_u32(uint32_t op) { return red_init_int<uint32_t, uint32_t, 0,         UINT_MAX>(op); }
__device__ __forceinline__ uint64_t init_u64(uint32_t op) { return red_init_int<uint64_t, uint64_t, 0,         ULLONG_MAX>(op); }

__device__ __forceinline__ int8_t   comb_i8(int8_t a, int8_t b, uint32_t op)     { return red_combine_int<int8_t, uint8_t>(a, b, op); }
__device__ __forceinline__ int16_t  comb_i16(int16_t a, int16_t b, uint32_t op)  { return red_combine_int<int16_t, uint16_t>(a, b, op); }
__device__ __forceinline__ int32_t  comb_i32(int32_t a, int32_t b, uint32_t op)  { return red_combine_int<int32_t, uint32_t>(a, b, op); }
__device__ __forceinline__ int64_t  comb_i64(int64_t a, int64_t b, uint32_t op)  { return red_combine_int<int64_t, uint64_t>(a, b, op); }
__device__ __forceinline__ uint8_t  comb_u8(uint8_t a, uint8_t b, uint32_t op)   { return red_combine_int<uint8_t, uint8_t>(a, b, op); }
__device__ __forceinline__ uint16_t comb_u16(uint16_t a, uint16_t b, uint32_t op){ return red_combine_int<uint16_t, uint16_t>(a, b, op); }
__device__ __forceinline__ uint32_t comb_u32(uint32_t a, uint32_t b, uint32_t op){ return red_combine_int<uint32_t, uint32_t>(a, b, op); }
__device__ __forceinline__ uint64_t comb_u64(uint64_t a, uint64_t b, uint32_t op){ return red_combine_int<uint64_t, uint64_t>(a, b, op); }

DEFINE_REDUCE_BLOCK(i8,  int8_t,   int8_t,   IDENTITY_CAST, IDENTITY_CAST, init_i8,  comb_i8)
DEFINE_REDUCE_BLOCK(i16, int16_t,  int16_t,  IDENTITY_CAST, IDENTITY_CAST, init_i16, comb_i16)
DEFINE_REDUCE_BLOCK(i32, int32_t,  int32_t,  IDENTITY_CAST, IDENTITY_CAST, init_i32, comb_i32)
DEFINE_REDUCE_BLOCK(i64, int64_t,  int64_t,  IDENTITY_CAST, IDENTITY_CAST, init_i64, comb_i64)
DEFINE_REDUCE_BLOCK(u8,  uint8_t,  uint8_t,  IDENTITY_CAST, IDENTITY_CAST, init_u8,  comb_u8)
DEFINE_REDUCE_BLOCK(u16, uint16_t, uint16_t, IDENTITY_CAST, IDENTITY_CAST, init_u16, comb_u16)
DEFINE_REDUCE_BLOCK(u32, uint32_t, uint32_t, IDENTITY_CAST, IDENTITY_CAST, init_u32, comb_u32)
DEFINE_REDUCE_BLOCK(u64, uint64_t, uint64_t, IDENTITY_CAST, IDENTITY_CAST, init_u64, comb_u64)

__device__ __forceinline__ uint8_t init_bool(uint32_t op) {
    return (op == RED_LOG_AND || op == RED_BIT_AND || op == RED_MIN) ? 1 : 0;
}
__device__ __forceinline__ uint8_t comb_bool(uint8_t a, uint8_t b, uint32_t op) {
    bool ba = a != 0, bb = b != 0;
    switch (op) {
        case RED_LOG_AND: case RED_BIT_AND: case RED_MIN: return (ba && bb) ? 1 : 0;
        case RED_LOG_OR:  case RED_BIT_OR:  case RED_MAX: return (ba || bb) ? 1 : 0;
        case RED_LOG_XOR: case RED_BIT_XOR:               return (ba != bb) ? 1 : 0;
        default: return a;
    }
}
DEFINE_REDUCE_BLOCK(bool, uint8_t, uint8_t, IDENTITY_CAST, IDENTITY_CAST, init_bool, comb_bool)

__device__ __forceinline__ float2 init_c64(uint32_t op) {
    return (op == RED_PROD) ? make_float2(1.0f, 0.0f) : make_float2(0.0f, 0.0f);
}
__device__ __forceinline__ float2 comb_c64(float2 a, float2 b, uint32_t op) {
    if (op == RED_PROD) return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
    return make_float2(a.x + b.x, a.y + b.y);
}
DEFINE_REDUCE_BLOCK(c64, float2, float2, IDENTITY_CAST, IDENTITY_CAST, init_c64, comb_c64)

__device__ __forceinline__ double2 init_c128(uint32_t op) {
    return (op == RED_PROD) ? make_double2(1.0, 0.0) : make_double2(0.0, 0.0);
}
__device__ __forceinline__ double2 comb_c128(double2 a, double2 b, uint32_t op) {
    if (op == RED_PROD) return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
    return make_double2(a.x + b.x, a.y + b.y);
}
DEFINE_REDUCE_BLOCK(c128, double2, double2, IDENTITY_CAST, IDENTITY_CAST, init_c128, comb_c128)

// ============================================================================
// 2. ArgMinMax (NaN wins; ties break to smallest index)
// ============================================================================

__device__ __forceinline__ void store_index_at(void* dst, uint64_t idx, uint64_t val, uint32_t out_dt) {
    switch (out_dt) {
        case 1: reinterpret_cast<int8_t*>(dst)[idx]   = static_cast<int8_t>(val); break;
        case 2: reinterpret_cast<int16_t*>(dst)[idx]  = static_cast<int16_t>(val); break;
        case 3: reinterpret_cast<int32_t*>(dst)[idx]  = static_cast<int32_t>(val); break;
        case 4: reinterpret_cast<int64_t*>(dst)[idx]  = static_cast<int64_t>(val); break;
        case 5: reinterpret_cast<uint8_t*>(dst)[idx]  = static_cast<uint8_t>(val); break;
        case 6: reinterpret_cast<uint16_t*>(dst)[idx] = static_cast<uint16_t>(val); break;
        case 7: reinterpret_cast<uint32_t*>(dst)[idx] = static_cast<uint32_t>(val); break;
        case 8: reinterpret_cast<uint64_t*>(dst)[idx] = val; break;
    }
}

// Block-per-slice parallel ArgMinMax (256 threads/block): NaN wins (smallest index among NaNs); ties break to smallest index.
template <typename F_T>
__device__ __forceinline__ bool argminmax_float_better(F_T cand_v, uint64_t cand_i, F_T best_v, uint64_t best_i, uint32_t is_min) {
    bool cand_nan = isnan(cand_v);
    bool best_nan = isnan(best_v);
    if (cand_nan && best_nan) return cand_i < best_i;
    if (cand_nan) return true;
    if (best_nan) return false;
    if (is_min ? (cand_v < best_v) : (cand_v > best_v)) return true;
    if (cand_v == best_v) return cand_i < best_i;
    return false;
}

#define DEFINE_ARGMINMAX_FLOAT(SUFFIX, IN_T, F_T, LOAD_EXPR)                                                     \
    extern "C" __global__ void argminmax_##SUFFIX(                                                               \
        const IN_T* in, void* out, uint64_t num_slices, uint64_t axis_dim, uint64_t inner_stride,                \
        uint32_t is_min, uint32_t out_dt) {                                                                      \
        if (axis_dim == 0) return;                                                                               \
        __shared__ F_T s_val[256];                                                                               \
        __shared__ uint64_t s_idx[256];                                                                          \
        int tid = threadIdx.x;                                                                                   \
        for (uint64_t s = blockIdx.x; s < num_slices; s += gridDim.x) {                                          \
            uint64_t outer = s / inner_stride;                                                                   \
            uint64_t inner = s % inner_stride;                                                                   \
            uint64_t base = outer * axis_dim * inner_stride + inner;                                             \
            uint64_t best_i = axis_dim;                                                                          \
            F_T best_v = static_cast<F_T>(0);                                                                    \
            for (uint64_t k = tid; k < axis_dim; k += 256ULL) {                                                  \
                F_T v = LOAD_EXPR(in[base + k * inner_stride]);                                                  \
                if (best_i == axis_dim || argminmax_float_better(v, k, best_v, best_i, is_min)) {                \
                    best_v = v;                                                                                  \
                    best_i = k;                                                                                  \
                }                                                                                                \
            }                                                                                                    \
            s_val[tid] = best_v;                                                                                 \
            s_idx[tid] = best_i;                                                                                 \
            __syncthreads();                                                                                     \
            for (int stride = 128; stride > 0; stride >>= 1) {                                                   \
                if (tid < stride) {                                                                              \
                    uint64_t oi = s_idx[tid + stride];                                                           \
                    if (oi < axis_dim) {                                                                         \
                        if (s_idx[tid] == axis_dim ||                                                            \
                            argminmax_float_better(s_val[tid + stride], oi, s_val[tid], s_idx[tid], is_min)) {   \
                            s_val[tid] = s_val[tid + stride];                                                    \
                            s_idx[tid] = oi;                                                                     \
                        }                                                                                        \
                    }                                                                                            \
                }                                                                                                \
                __syncthreads();                                                                                 \
            }                                                                                                    \
            if (tid == 0) {                                                                                      \
                store_index_at(out, s, s_idx[0], out_dt);                                                        \
            }                                                                                                    \
            __syncthreads();                                                                                     \
        }                                                                                                        \
    }

#define DEFINE_ARGMINMAX_INT(SUFFIX, T)                                                                          \
    extern "C" __global__ void argminmax_##SUFFIX(                                                               \
        const T* in, void* out, uint64_t num_slices, uint64_t axis_dim, uint64_t inner_stride,                   \
        uint32_t is_min, uint32_t out_dt) {                                                                      \
        if (axis_dim == 0) return;                                                                               \
        __shared__ T s_val[256];                                                                                 \
        __shared__ uint64_t s_idx[256];                                                                          \
        int tid = threadIdx.x;                                                                                   \
        for (uint64_t s = blockIdx.x; s < num_slices; s += gridDim.x) {                                          \
            uint64_t outer = s / inner_stride;                                                                   \
            uint64_t inner = s % inner_stride;                                                                   \
            uint64_t base = outer * axis_dim * inner_stride + inner;                                             \
            uint64_t best_i = axis_dim;                                                                          \
            T best_v = static_cast<T>(0);                                                                        \
            for (uint64_t k = tid; k < axis_dim; k += 256ULL) {                                                  \
                T v = in[base + k * inner_stride];                                                               \
                if (best_i == axis_dim ||                                                                        \
                    (is_min ? (v < best_v) : (v > best_v)) ||                                                    \
                    (v == best_v && k < best_i)) {                                                               \
                    best_v = v;                                                                                  \
                    best_i = k;                                                                                  \
                }                                                                                                \
            }                                                                                                    \
            s_val[tid] = best_v;                                                                                 \
            s_idx[tid] = best_i;                                                                                 \
            __syncthreads();                                                                                     \
            for (int stride = 128; stride > 0; stride >>= 1) {                                                   \
                if (tid < stride) {                                                                              \
                    uint64_t oi = s_idx[tid + stride];                                                           \
                    if (oi < axis_dim) {                                                                         \
                        T ov = s_val[tid + stride];                                                              \
                        if (s_idx[tid] == axis_dim ||                                                            \
                            (is_min ? (ov < s_val[tid]) : (ov > s_val[tid])) ||                                  \
                            (ov == s_val[tid] && oi < s_idx[tid])) {                                             \
                            s_val[tid] = ov;                                                                     \
                            s_idx[tid] = oi;                                                                     \
                        }                                                                                        \
                    }                                                                                            \
                }                                                                                                \
                __syncthreads();                                                                                 \
            }                                                                                                    \
            if (tid == 0) {                                                                                      \
                store_index_at(out, s, s_idx[0], out_dt);                                                        \
            }                                                                                                    \
            __syncthreads();                                                                                     \
        }                                                                                                        \
    }

DEFINE_ARGMINMAX_FLOAT(f32,  float,    float,  IDENTITY_CAST)
DEFINE_ARGMINMAX_FLOAT(f64,  double,   double, IDENTITY_CAST)
DEFINE_ARGMINMAX_FLOAT(f16,  uint16_t, float,  f16_to_f32)
DEFINE_ARGMINMAX_FLOAT(bf16, uint16_t, float,  bf16_to_f32)

// Warp + 8-warp block reduction for (F_T val, uint64_t idx) pairs with exact NaN-wins & smallest-index tie-breaking.
template <typename F_T>
__device__ __forceinline__ void argminmax_block_reduce_256(
    F_T best_v, uint64_t best_i, uint64_t axis_dim, uint32_t is_min,
    F_T* out_v, uint64_t* out_i) {
    __shared__ F_T s_val[8];
    __shared__ uint64_t s_idx[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        F_T ov = __shfl_down_sync(0xFFFFFFFFU, best_v, off);
        uint64_t oi = __shfl_down_sync(0xFFFFFFFFU, best_i, off);
        if (oi < axis_dim && (best_i == axis_dim || argminmax_float_better(ov, oi, best_v, best_i, is_min))) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        best_v = (lane < 8) ? s_val[lane] : static_cast<F_T>(0);
        best_i = (lane < 8) ? s_idx[lane] : axis_dim;
        for (int off = 4; off > 0; off >>= 1) {
            F_T ov = __shfl_down_sync(0xFFFFFFFFU, best_v, off);
            uint64_t oi = __shfl_down_sync(0xFFFFFFFFU, best_i, off);
            if (oi < axis_dim && (best_i == axis_dim || argminmax_float_better(ov, oi, best_v, best_i, is_min))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            *out_v = best_v;
            *out_i = best_i;
        }
    }
}

extern "C" __global__ void argminmax_split_stage1_f32(
    const float* __restrict__ in, float* __restrict__ part_val, uint64_t* __restrict__ part_idx,
    uint64_t axis_dim, uint64_t num_splits, uint32_t is_min) {
    uint64_t s = blockIdx.y;
    uint64_t split = blockIdx.x;
    if (split >= num_splits || axis_dim == 0) return;
    const float* row = in + s * axis_dim;
    uint64_t chunk = (axis_dim + num_splits - 1ULL) / num_splits;
    // Align chunk to 4 elements for coalesced float4 loads.
    chunk = (chunk + 3ULL) & ~3ULL;
    uint64_t start = split * chunk;
    uint64_t end = start + chunk;
    if (end > axis_dim) end = axis_dim;

    uint64_t best_i = axis_dim;
    float best_v = 0.0f;
    if (start < end) {
        if ((reinterpret_cast<uintptr_t>(row) & 15ULL) == 0ULL) {
            uint64_t vec_start = start >> 2;
            uint64_t vec_end = end >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row);
            for (uint64_t v = vec_start + threadIdx.x; v < vec_end; v += 256ULL) {
                float4 vals = row4[v];
                uint64_t base = v << 2;
                if (best_i == axis_dim || argminmax_float_better(vals.x, base, best_v, best_i, is_min)) {
                    best_v = vals.x; best_i = base;
                }
                if (argminmax_float_better(vals.y, base + 1ULL, best_v, best_i, is_min)) {
                    best_v = vals.y; best_i = base + 1ULL;
                }
                if (argminmax_float_better(vals.z, base + 2ULL, best_v, best_i, is_min)) {
                    best_v = vals.z; best_i = base + 2ULL;
                }
                if (argminmax_float_better(vals.w, base + 3ULL, best_v, best_i, is_min)) {
                    best_v = vals.w; best_i = base + 3ULL;
                }
            }
            uint64_t tail_start = vec_end << 2;
            for (uint64_t k = tail_start + threadIdx.x; k < end; k += 256ULL) {
                float val = row[k];
                if (best_i == axis_dim || argminmax_float_better(val, k, best_v, best_i, is_min)) {
                    best_v = val; best_i = k;
                }
            }
        } else {
            for (uint64_t k = start + threadIdx.x; k < end; k += 256ULL) {
                float val = row[k];
                if (best_i == axis_dim || argminmax_float_better(val, k, best_v, best_i, is_min)) {
                    best_v = val; best_i = k;
                }
            }
        }
    }
    uint64_t out_off = s * num_splits + split;
    argminmax_block_reduce_256<float>(best_v, best_i, axis_dim, is_min, &part_val[out_off], &part_idx[out_off]);
}

#define DEFINE_ARGMINMAX_SPLIT_STAGE1_HALF(SUFFIX, LOAD_EXPR)                                                    \
    extern "C" __global__ void argminmax_split_stage1_##SUFFIX(                                                  \
        const uint16_t* __restrict__ in, float* __restrict__ part_val, uint64_t* __restrict__ part_idx,          \
        uint64_t axis_dim, uint64_t num_splits, uint32_t is_min) {                                               \
        uint64_t s = blockIdx.y;                                                                                 \
        uint64_t split = blockIdx.x;                                                                             \
        if (split >= num_splits || axis_dim == 0) return;                                                        \
        const uint16_t* row = in + s * axis_dim;                                                                 \
        uint64_t chunk = (axis_dim + num_splits - 1ULL) / num_splits;                                            \
        chunk = (chunk + 7ULL) & ~7ULL;                                                                          \
        uint64_t start = split * chunk;                                                                          \
        uint64_t end = start + chunk;                                                                            \
        if (end > axis_dim) end = axis_dim;                                                                      \
        uint64_t best_i = axis_dim;                                                                              \
        float best_v = 0.0f;                                                                                     \
        if (start < end) {                                                                                       \
            if ((reinterpret_cast<uintptr_t>(row) & 15ULL) == 0ULL) {                                            \
                uint64_t vec_start = start >> 3;                                                                 \
                uint64_t vec_end = end >> 3;                                                                     \
                const uint4* row8 = reinterpret_cast<const uint4*>(row);                                         \
                for (uint64_t v = vec_start + threadIdx.x; v < vec_end; v += 256ULL) {                           \
                    uint4 raw = row8[v];                                                                         \
                    uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};                                            \
                    uint64_t base = v << 3;                                                                      \
                    _Pragma("unroll")                                                                            \
                    for (int w = 0; w < 4; ++w) {                                                                \
                        float v0 = LOAD_EXPR(static_cast<uint16_t>(words[w] & 0xFFFFU));                         \
                        float v1 = LOAD_EXPR(static_cast<uint16_t>(words[w] >> 16));                             \
                        uint64_t i0 = base + static_cast<uint64_t>(w * 2);                                       \
                        if (best_i == axis_dim || argminmax_float_better(v0, i0, best_v, best_i, is_min)) {      \
                            best_v = v0; best_i = i0;                                                            \
                        }                                                                                        \
                        if (argminmax_float_better(v1, i0 + 1ULL, best_v, best_i, is_min)) {                     \
                            best_v = v1; best_i = i0 + 1ULL;                                                     \
                        }                                                                                        \
                    }                                                                                            \
                }                                                                                                \
                uint64_t tail_start = vec_end << 3;                                                              \
                for (uint64_t k = tail_start + threadIdx.x; k < end; k += 256ULL) {                              \
                    float val = LOAD_EXPR(row[k]);                                                               \
                    if (best_i == axis_dim || argminmax_float_better(val, k, best_v, best_i, is_min)) {          \
                        best_v = val; best_i = k;                                                                \
                    }                                                                                            \
                }                                                                                                \
            } else {                                                                                             \
                for (uint64_t k = start + threadIdx.x; k < end; k += 256ULL) {                                   \
                    float val = LOAD_EXPR(row[k]);                                                               \
                    if (best_i == axis_dim || argminmax_float_better(val, k, best_v, best_i, is_min)) {          \
                        best_v = val; best_i = k;                                                                \
                    }                                                                                            \
                }                                                                                                \
            }                                                                                                    \
        }                                                                                                        \
        uint64_t out_off = s * num_splits + split;                                                               \
        argminmax_block_reduce_256<float>(best_v, best_i, axis_dim, is_min, &part_val[out_off], &part_idx[out_off]); \
    }

DEFINE_ARGMINMAX_SPLIT_STAGE1_HALF(f16,  f16_to_f32)
DEFINE_ARGMINMAX_SPLIT_STAGE1_HALF(bf16, bf16_to_f32)

extern "C" __global__ void argminmax_split_stage1_f64(
    const double* __restrict__ in, double* __restrict__ part_val, uint64_t* __restrict__ part_idx,
    uint64_t axis_dim, uint64_t num_splits, uint32_t is_min) {
    uint64_t s = blockIdx.y;
    uint64_t split = blockIdx.x;
    if (split >= num_splits || axis_dim == 0) return;
    const double* row = in + s * axis_dim;
    uint64_t chunk = (axis_dim + num_splits - 1ULL) / num_splits;
    uint64_t start = split * chunk;
    uint64_t end = start + chunk;
    if (end > axis_dim) end = axis_dim;
    uint64_t best_i = axis_dim;
    double best_v = 0.0;
    for (uint64_t k = start + threadIdx.x; k < end; k += 256ULL) {
        double val = row[k];
        if (best_i == axis_dim || argminmax_float_better(val, k, best_v, best_i, is_min)) {
            best_v = val; best_i = k;
        }
    }
    uint64_t out_off = s * num_splits + split;
    argminmax_block_reduce_256<double>(best_v, best_i, axis_dim, is_min, &part_val[out_off], &part_idx[out_off]);
}

#define DEFINE_ARGMINMAX_SPLIT_STAGE2(SUFFIX, F_T)                                                               \
    extern "C" __global__ void argminmax_split_stage2_##SUFFIX(                                                  \
        const F_T* __restrict__ part_val, const uint64_t* __restrict__ part_idx, void* out,                      \
        uint64_t num_splits, uint64_t axis_dim, uint32_t is_min, uint32_t out_dt) {                              \
        uint64_t s = blockIdx.x;                                                                                 \
        uint64_t best_i = axis_dim;                                                                              \
        F_T best_v = static_cast<F_T>(0);                                                                        \
        const F_T* pv = part_val + s * num_splits;                                                               \
        const uint64_t* pi = part_idx + s * num_splits;                                                          \
        for (uint64_t k = threadIdx.x; k < num_splits; k += 256ULL) {                                            \
            uint64_t idx = pi[k];                                                                                \
            if (idx < axis_dim) {                                                                                \
                F_T val = pv[k];                                                                                 \
                if (best_i == axis_dim || argminmax_float_better(val, idx, best_v, best_i, is_min)) {            \
                    best_v = val; best_i = idx;                                                                  \
                }                                                                                                \
            }                                                                                                    \
        }                                                                                                        \
        F_T final_v = static_cast<F_T>(0);                                                                       \
        uint64_t final_i = axis_dim;                                                                             \
        argminmax_block_reduce_256<F_T>(best_v, best_i, axis_dim, is_min, &final_v, &final_i);                   \
        if (threadIdx.x == 0) {                                                                                  \
            store_index_at(out, s, final_i, out_dt);                                                             \
        }                                                                                                        \
    }

DEFINE_ARGMINMAX_SPLIT_STAGE2(f32, float)
DEFINE_ARGMINMAX_SPLIT_STAGE2(f64, double)

DEFINE_ARGMINMAX_INT(bool, uint8_t)
DEFINE_ARGMINMAX_INT(i8,   int8_t)
DEFINE_ARGMINMAX_INT(i16,  int16_t)
DEFINE_ARGMINMAX_INT(i32,  int32_t)
DEFINE_ARGMINMAX_INT(i64,  int64_t)
DEFINE_ARGMINMAX_INT(u8,   uint8_t)
DEFINE_ARGMINMAX_INT(u16,  uint16_t)
DEFINE_ARGMINMAX_INT(u32,  uint32_t)
DEFINE_ARGMINMAX_INT(u64,  uint64_t)

// ============================================================================
// 3. CumSum & CumMax Scans (exclusive / reverse options)
// ============================================================================

// scan_op: 0 = CumSum, 1 = CumMax
#define DEFINE_SCAN_KERNEL(SUFFIX, IN_T, ACC_T, LOAD_EXPR, STORE_EXPR, INIT_FN, COMB_FN)                         \
    extern "C" __global__ void scan_##SUFFIX(                                                                    \
        const IN_T* in, IN_T* out, uint64_t num_slices, uint64_t axis_dim, uint64_t inner_stride,                \
        uint32_t scan_op, uint32_t exclusive, uint32_t reverse) {                                                \
        uint64_t s = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        if (s >= num_slices || axis_dim == 0) return;                                                            \
        uint64_t outer = s / inner_stride;                                                                       \
        uint64_t inner = s % inner_stride;                                                                       \
        uint64_t base = outer * axis_dim * inner_stride + inner;                                                 \
        uint32_t red_op = (scan_op == 0) ? RED_SUM : RED_MAX;                                                    \
        ACC_T acc = INIT_FN(red_op);                                                                             \
        for (uint64_t step = 0; step < axis_dim; ++step) {                                                       \
            uint64_t k = reverse ? (axis_dim - 1 - step) : step;                                                 \
            uint64_t pos = base + k * inner_stride;                                                              \
            ACC_T v = LOAD_EXPR(in[pos]);                                                                        \
            if (exclusive) {                                                                                     \
                out[pos] = STORE_EXPR(acc);                                                                      \
                acc = COMB_FN(acc, v, red_op);                                                                   \
            } else {                                                                                             \
                acc = (step == 0) ? v : COMB_FN(acc, v, red_op);                                                 \
                out[pos] = STORE_EXPR(acc);                                                                      \
            }                                                                                                    \
        }                                                                                                        \
    }

DEFINE_SCAN_KERNEL(f32,  float,    float,  IDENTITY_CAST, IDENTITY_CAST, red_init_f32, red_combine_f32)
DEFINE_SCAN_KERNEL(f64,  double,   double, IDENTITY_CAST, IDENTITY_CAST, red_init_f64, red_combine_f64)
DEFINE_SCAN_KERNEL(f16,  uint16_t, float,  f16_to_f32,    f32_to_f16,    red_init_f32, red_combine_f32)
DEFINE_SCAN_KERNEL(bf16, uint16_t, float,  bf16_to_f32,   f32_to_bf16,   red_init_f32, red_combine_f32)
DEFINE_SCAN_KERNEL(i8,   int8_t,   int8_t,   IDENTITY_CAST, IDENTITY_CAST, init_i8,  comb_i8)
DEFINE_SCAN_KERNEL(i16,  int16_t,  int16_t,  IDENTITY_CAST, IDENTITY_CAST, init_i16, comb_i16)
DEFINE_SCAN_KERNEL(i32,  int32_t,  int32_t,  IDENTITY_CAST, IDENTITY_CAST, init_i32, comb_i32)
DEFINE_SCAN_KERNEL(i64,  int64_t,  int64_t,  IDENTITY_CAST, IDENTITY_CAST, init_i64, comb_i64)
DEFINE_SCAN_KERNEL(u8,   uint8_t,  uint8_t,  IDENTITY_CAST, IDENTITY_CAST, init_u8,  comb_u8)
DEFINE_SCAN_KERNEL(u16,  uint16_t, uint16_t, IDENTITY_CAST, IDENTITY_CAST, init_u16, comb_u16)
DEFINE_SCAN_KERNEL(u32,  uint32_t, uint32_t, IDENTITY_CAST, IDENTITY_CAST, init_u32, comb_u32)
DEFINE_SCAN_KERNEL(u64,  uint64_t, uint64_t, IDENTITY_CAST, IDENTITY_CAST, init_u64, comb_u64)

// ============================================================================
// 4. Counter-Based RNG (Philox-4x32-10, ThreeFry-2x32-20, SplitMix64)
//    Matches compute/internal/gobackend/ops/rngbitgenerator_kernels.go bit-for-bit.
// ============================================================================

__device__ __forceinline__ void write_u32_block(void* out, uint64_t block_idx, uint32_t block_words, const uint32_t* words, uint64_t num_elems, uint32_t elem_bytes) {
    if (elem_bytes == 8) {
        uint64_t* dst = reinterpret_cast<uint64_t*>(out);
        uint32_t elems_per_block = block_words / 2;
        uint64_t start = block_idx * elems_per_block;
        for (uint32_t j = 0; j < elems_per_block && start + j < num_elems; ++j) {
            dst[start + j] = static_cast<uint64_t>(words[2 * j]) | (static_cast<uint64_t>(words[2 * j + 1]) << 32);
        }
    } else if (elem_bytes == 4) {
        uint32_t* dst = reinterpret_cast<uint32_t*>(out);
        uint64_t start = block_idx * block_words;
        for (uint32_t j = 0; j < block_words && start + j < num_elems; ++j) {
            dst[start + j] = words[j];
        }
    } else if (elem_bytes == 2) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(out);
        uint64_t start = block_idx * block_words;
        for (uint32_t j = 0; j < block_words && start + j < num_elems; ++j) {
            dst[start + j] = static_cast<uint16_t>(words[j]);
        }
    } else if (elem_bytes == 1) {
        uint8_t* dst = reinterpret_cast<uint8_t*>(out);
        uint64_t start = block_idx * block_words;
        for (uint32_t j = 0; j < block_words && start + j < num_elems; ++j) {
            dst[start + j] = static_cast<uint8_t>(words[j]);
        }
    }
}

__device__ __forceinline__ void add_u128(uint64_t lo, uint64_t hi, uint64_t delta, uint64_t& new_lo, uint64_t& new_hi) {
    new_lo = lo + delta;
    new_hi = hi + (new_lo < lo ? 1ULL : 0ULL);
}

extern "C" __global__ void rng_philox(
    const uint64_t* in_state,
    uint64_t* out_state,
    void* out,
    uint64_t num_elems,
    uint64_t num_blocks,
    uint32_t elem_bytes
) {
    uint64_t b = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t key = in_state[0];
    uint64_t base_lo = in_state[1];
    uint64_t base_hi = in_state[2];

    if (b == 0) {
        uint64_t next_lo, next_hi;
        add_u128(base_lo, base_hi, num_blocks, next_lo, next_hi);
        out_state[0] = key;
        out_state[1] = next_lo;
        out_state[2] = next_hi;
    }
    if (b >= num_blocks) return;

    uint64_t ctr_lo, ctr_hi;
    add_u128(base_lo, base_hi, b, ctr_lo, ctr_hi);
    uint32_t c0 = static_cast<uint32_t>(ctr_lo);
    uint32_t c1 = static_cast<uint32_t>(ctr_lo >> 32);
    uint32_t c2 = static_cast<uint32_t>(ctr_hi);
    uint32_t c3 = static_cast<uint32_t>(ctr_hi >> 32);
    uint32_t k0 = static_cast<uint32_t>(key);
    uint32_t k1 = static_cast<uint32_t>(key >> 32);

    const uint32_t w0 = 0x9E3779B9U;
    const uint32_t w1 = 0xBB67AE85U;
    const uint64_t m0 = 0xD2511F53ULL;
    const uint64_t m1 = 0xCD9E8D57ULL;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = m0 * static_cast<uint64_t>(c0);
        uint64_t p1 = m1 * static_cast<uint64_t>(c2);
        uint32_t lo0 = static_cast<uint32_t>(p0), hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1), hi1 = static_cast<uint32_t>(p1 >> 32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += w0;
        k1 += w1;
    }

    uint32_t words[4] = {c0, c1, c2, c3};
    write_u32_block(out, b, 4, words, num_elems, elem_bytes);
}

__device__ __forceinline__ uint32_t rotl32(uint32_t x, int s) {
    return (x << s) | (x >> (32 - s));
}

extern "C" __global__ void rng_threefry(
    const uint64_t* in_state,
    uint64_t* out_state,
    void* out,
    uint64_t num_elems,
    uint64_t num_blocks,
    uint32_t elem_bytes
) {
    uint64_t b = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t key = in_state[0];
    uint64_t base_ctr = in_state[1];

    if (b == 0) {
        out_state[0] = key;
        out_state[1] = base_ctr + num_blocks;
    }
    if (b >= num_blocks) return;

    const int rots[8] = {13, 15, 26, 6, 17, 29, 16, 24};
    uint32_t k0 = static_cast<uint32_t>(key);
    uint32_t k1 = static_cast<uint32_t>(key >> 32);
    uint32_t k2 = k0 ^ k1 ^ 0x1BD11BDAU;
    uint32_t ks[3] = {k0, k1, k2};

    uint64_t ctr = base_ctr + b;
    uint32_t x0 = static_cast<uint32_t>(ctr) + ks[0];
    uint32_t x1 = static_cast<uint32_t>(ctr >> 32) + ks[1];

    #pragma unroll
    for (int r = 0; r < 20; ++r) {
        x0 += x1;
        x1 = rotl32(x1, rots[r & 7]);
        x1 ^= x0;
        if (((r + 1) & 3) == 0) {
            int inj = (r + 1) / 4;
            x0 += ks[inj % 3];
            x1 += ks[(inj + 1) % 3] + static_cast<uint32_t>(inj);
        }
    }

    uint32_t words[2] = {x0, x1};
    write_u32_block(out, b, 2, words, num_elems, elem_bytes);
}

extern "C" __global__ void rng_splitmix64(
    const uint64_t* in_state,
    uint64_t* out_state,
    void* out,
    uint64_t num_elems,
    uint32_t elem_bytes
) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t key = in_state[0];
    uint64_t base_ctr = in_state[1];

    if (i == 0) {
        out_state[0] = key;
        out_state[1] = base_ctr + num_elems;
    }
    if (i >= num_elems) return;

    const uint64_t gamma = 0x9e3779b97f4a7c15ULL;
    const uint64_t c1    = 0xbf58476d1ce4e5b9ULL;
    const uint64_t c2    = 0x94d049bb133111ebULL;

    uint64_t z = key + (base_ctr + i + 1ULL) * gamma;
    z = (z ^ (z >> 30)) * c1;
    z = (z ^ (z >> 27)) * c2;
    z = z ^ (z >> 31);

    if (elem_bytes == 8) reinterpret_cast<uint64_t*>(out)[i] = z;
    else if (elem_bytes == 4) reinterpret_cast<uint32_t*>(out)[i] = static_cast<uint32_t>(z);
    else if (elem_bytes == 2) reinterpret_cast<uint16_t*>(out)[i] = static_cast<uint16_t>(z);
    else if (elem_bytes == 1) reinterpret_cast<uint8_t*>(out)[i] = static_cast<uint8_t>(z);
}
