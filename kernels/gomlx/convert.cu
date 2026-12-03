// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Universal ConvertDType CUDA kernel covering all 15x15 standard dtype pairs losslessly
// (including full 64-bit integer precision, Bool, Float16, BFloat16, Complex64/128).

#include "common.cuh"

// Must stay synchronized with internal/ptx/opcodes.go (DTypeCode).
enum DTypeCode : uint32_t {
    DT_BOOL = 0,
    DT_I8   = 1,
    DT_I16  = 2,
    DT_I32  = 3,
    DT_I64  = 4,
    DT_U8   = 5,
    DT_U16  = 6,
    DT_U32  = 7,
    DT_U64  = 8,
    DT_F16  = 9,
    DT_BF16 = 10,
    DT_F32  = 11,
    DT_F64  = 12,
    DT_C64  = 13,
    DT_C128 = 14,
};

__device__ __forceinline__ bool is_int_or_bool(uint32_t dt) {
    return dt <= DT_U64;
}

__device__ __forceinline__ bool is_unsigned_int(uint32_t dt) {
    return dt == DT_BOOL || (dt >= DT_U8 && dt <= DT_U64);
}

// Returns true when converting src_dt -> dst_dt through FP32 is lossless (no FP64 needed).
// Consumer RTX GPUs have 1/64x FP64 throughput, so avoiding double for all non-64-bit float/int
// conversions gives a large speedup even on unaligned/odd-sized tensors.
__device__ __forceinline__ bool can_use_f32_path(uint32_t src_dt, uint32_t dst_dt) {
    auto is_small_exact_in_f32 = [](uint32_t dt) {
        return dt == DT_BOOL || dt == DT_I8 || dt == DT_I16 ||
               dt == DT_U8 || dt == DT_U16 ||
               dt == DT_F16 || dt == DT_BF16 || dt == DT_F32;
    };
    if (is_small_exact_in_f32(src_dt) && is_small_exact_in_f32(dst_dt)) {
        return true;
    }
    // Direct single-rounding casts between F32 and 32-bit integers.
    if (src_dt == DT_F32 && (dst_dt == DT_I32 || dst_dt == DT_U32)) {
        return true;
    }
    if ((src_dt == DT_I32 || src_dt == DT_U32) && dst_dt == DT_F32) {
        return true;
    }
    return false;
}

// ============================================================================
// Dedicated 128-bit vectorized half <-> float32 / half <-> half kernels
// ============================================================================

extern "C" __global__ void convert_bf16_to_f32_vec8(const uint4* __restrict__ src, float4* __restrict__ dst, uint64_t n_vec8) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vec8) return;
    uint4 v = src[i];
    const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
    dst[2 * i + 0] = make_float4(bf16_to_f32(p[0]), bf16_to_f32(p[1]), bf16_to_f32(p[2]), bf16_to_f32(p[3]));
    dst[2 * i + 1] = make_float4(bf16_to_f32(p[4]), bf16_to_f32(p[5]), bf16_to_f32(p[6]), bf16_to_f32(p[7]));
}

extern "C" __global__ void convert_f32_to_bf16_vec8(const float4* __restrict__ src, uint4* __restrict__ dst, uint64_t n_vec8) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vec8) return;
    float4 a = src[2 * i + 0];
    float4 b = src[2 * i + 1];
    uint4 out;
    uint16_t* p = reinterpret_cast<uint16_t*>(&out);
    p[0] = f32_to_bf16(a.x);
    p[1] = f32_to_bf16(a.y);
    p[2] = f32_to_bf16(a.z);
    p[3] = f32_to_bf16(a.w);
    p[4] = f32_to_bf16(b.x);
    p[5] = f32_to_bf16(b.y);
    p[6] = f32_to_bf16(b.z);
    p[7] = f32_to_bf16(b.w);
    dst[i] = out;
}

extern "C" __global__ void convert_f16_to_f32_vec8(const uint4* __restrict__ src, float4* __restrict__ dst, uint64_t n_vec8) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vec8) return;
    uint4 v = src[i];
    const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
    dst[2 * i + 0] = make_float4(f16_to_f32(p[0]), f16_to_f32(p[1]), f16_to_f32(p[2]), f16_to_f32(p[3]));
    dst[2 * i + 1] = make_float4(f16_to_f32(p[4]), f16_to_f32(p[5]), f16_to_f32(p[6]), f16_to_f32(p[7]));
}

extern "C" __global__ void convert_f32_to_f16_vec8(const float4* __restrict__ src, uint4* __restrict__ dst, uint64_t n_vec8) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vec8) return;
    float4 a = src[2 * i + 0];
    float4 b = src[2 * i + 1];
    uint4 out;
    uint16_t* p = reinterpret_cast<uint16_t*>(&out);
    p[0] = f32_to_f16(a.x);
    p[1] = f32_to_f16(a.y);
    p[2] = f32_to_f16(a.z);
    p[3] = f32_to_f16(a.w);
    p[4] = f32_to_f16(b.x);
    p[5] = f32_to_f16(b.y);
    p[6] = f32_to_f16(b.z);
    p[7] = f32_to_f16(b.w);
    dst[i] = out;
}

extern "C" __global__ void convert_bf16_to_f16_vec8(const uint4* __restrict__ src, uint4* __restrict__ dst, uint64_t n_vec8) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vec8) return;
    uint4 v = src[i];
    const uint16_t* sp = reinterpret_cast<const uint16_t*>(&v);
    uint4 out;
    uint16_t* dp = reinterpret_cast<uint16_t*>(&out);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        dp[j] = f32_to_f16(bf16_to_f32(sp[j]));
    }
    dst[i] = out;
}

extern "C" __global__ void convert_f16_to_bf16_vec8(const uint4* __restrict__ src, uint4* __restrict__ dst, uint64_t n_vec8) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vec8) return;
    uint4 v = src[i];
    const uint16_t* sp = reinterpret_cast<const uint16_t*>(&v);
    uint4 out;
    uint16_t* dp = reinterpret_cast<uint16_t*>(&out);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        dp[j] = f32_to_bf16(f16_to_f32(sp[j]));
    }
    dst[i] = out;
}

extern "C" __global__ void convert_dtype(
    const void* src,
    void* dst,
    uint64_t n,
    uint32_t src_dt,
    uint32_t dst_dt
) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // Fast lossless 64-bit integer/bool -> integer/bool path.
    if (is_int_or_bool(src_dt) && is_int_or_bool(dst_dt)) {
        if (is_unsigned_int(src_dt)) {
            uint64_t v = 0;
            switch (src_dt) {
                case DT_BOOL: v = reinterpret_cast<const uint8_t*>(src)[i] != 0 ? 1 : 0; break;
                case DT_U8:   v = reinterpret_cast<const uint8_t*>(src)[i]; break;
                case DT_U16:  v = reinterpret_cast<const uint16_t*>(src)[i]; break;
                case DT_U32:  v = reinterpret_cast<const uint32_t*>(src)[i]; break;
                case DT_U64:  v = reinterpret_cast<const uint64_t*>(src)[i]; break;
            }
            switch (dst_dt) {
                case DT_BOOL: reinterpret_cast<uint8_t*>(dst)[i] = v != 0 ? 1 : 0; break;
                case DT_I8:   reinterpret_cast<int8_t*>(dst)[i] = static_cast<int8_t>(v); break;
                case DT_I16:  reinterpret_cast<int16_t*>(dst)[i] = static_cast<int16_t>(v); break;
                case DT_I32:  reinterpret_cast<int32_t*>(dst)[i] = static_cast<int32_t>(v); break;
                case DT_I64:  reinterpret_cast<int64_t*>(dst)[i] = static_cast<int64_t>(v); break;
                case DT_U8:   reinterpret_cast<uint8_t*>(dst)[i] = static_cast<uint8_t>(v); break;
                case DT_U16:  reinterpret_cast<uint16_t*>(dst)[i] = static_cast<uint16_t>(v); break;
                case DT_U32:  reinterpret_cast<uint32_t*>(dst)[i] = static_cast<uint32_t>(v); break;
                case DT_U64:  reinterpret_cast<uint64_t*>(dst)[i] = v; break;
            }
        } else {
            int64_t v = 0;
            switch (src_dt) {
                case DT_I8:  v = reinterpret_cast<const int8_t*>(src)[i]; break;
                case DT_I16: v = reinterpret_cast<const int16_t*>(src)[i]; break;
                case DT_I32: v = reinterpret_cast<const int32_t*>(src)[i]; break;
                case DT_I64: v = reinterpret_cast<const int64_t*>(src)[i]; break;
            }
            switch (dst_dt) {
                case DT_BOOL: reinterpret_cast<uint8_t*>(dst)[i] = v != 0 ? 1 : 0; break;
                case DT_I8:   reinterpret_cast<int8_t*>(dst)[i] = static_cast<int8_t>(v); break;
                case DT_I16:  reinterpret_cast<int16_t*>(dst)[i] = static_cast<int16_t>(v); break;
                case DT_I32:  reinterpret_cast<int32_t*>(dst)[i] = static_cast<int32_t>(v); break;
                case DT_I64:  reinterpret_cast<int64_t*>(dst)[i] = v; break;
                case DT_U8:   reinterpret_cast<uint8_t*>(dst)[i] = static_cast<uint8_t>(v); break;
                case DT_U16:  reinterpret_cast<uint16_t*>(dst)[i] = static_cast<uint16_t>(v); break;
                case DT_U32:  reinterpret_cast<uint32_t*>(dst)[i] = static_cast<uint32_t>(v); break;
                case DT_U64:  reinterpret_cast<uint64_t*>(dst)[i] = static_cast<uint64_t>(v); break;
            }
        }
        return;
    }

    // Fast FP32 path avoiding 1/64x FP64 throughput on consumer GPUs.
    if (can_use_f32_path(src_dt, dst_dt)) {
        float v = 0.0f;
        switch (src_dt) {
            case DT_BOOL: v = reinterpret_cast<const uint8_t*>(src)[i] != 0 ? 1.0f : 0.0f; break;
            case DT_I8:   v = static_cast<float>(reinterpret_cast<const int8_t*>(src)[i]); break;
            case DT_I16:  v = static_cast<float>(reinterpret_cast<const int16_t*>(src)[i]); break;
            case DT_I32:  v = static_cast<float>(reinterpret_cast<const int32_t*>(src)[i]); break;
            case DT_U8:   v = static_cast<float>(reinterpret_cast<const uint8_t*>(src)[i]); break;
            case DT_U16:  v = static_cast<float>(reinterpret_cast<const uint16_t*>(src)[i]); break;
            case DT_U32:  v = static_cast<float>(reinterpret_cast<const uint32_t*>(src)[i]); break;
            case DT_F16:  v = f16_to_f32(reinterpret_cast<const uint16_t*>(src)[i]); break;
            case DT_BF16: v = bf16_to_f32(reinterpret_cast<const uint16_t*>(src)[i]); break;
            case DT_F32:  v = reinterpret_cast<const float*>(src)[i]; break;
        }
        switch (dst_dt) {
            case DT_BOOL: reinterpret_cast<uint8_t*>(dst)[i] = (v != 0.0f) ? 1 : 0; break;
            case DT_I8:   reinterpret_cast<int8_t*>(dst)[i] = static_cast<int8_t>(v); break;
            case DT_I16:  reinterpret_cast<int16_t*>(dst)[i] = static_cast<int16_t>(v); break;
            case DT_I32:  reinterpret_cast<int32_t*>(dst)[i] = static_cast<int32_t>(v); break;
            case DT_U8:   reinterpret_cast<uint8_t*>(dst)[i] = static_cast<uint8_t>(v); break;
            case DT_U16:  reinterpret_cast<uint16_t*>(dst)[i] = static_cast<uint16_t>(v); break;
            case DT_U32:  reinterpret_cast<uint32_t*>(dst)[i] = static_cast<uint32_t>(v); break;
            case DT_F16:  reinterpret_cast<uint16_t*>(dst)[i] = f32_to_f16(v); break;
            case DT_BF16: reinterpret_cast<uint16_t*>(dst)[i] = f32_to_bf16(v); break;
            case DT_F32:  reinterpret_cast<float*>(dst)[i] = v; break;
        }
        return;
    }

    // General path through double (re, im).
    double re = 0.0, im = 0.0;
    switch (src_dt) {
        case DT_BOOL: re = reinterpret_cast<const uint8_t*>(src)[i] != 0 ? 1.0 : 0.0; break;
        case DT_I8:   re = static_cast<double>(reinterpret_cast<const int8_t*>(src)[i]); break;
        case DT_I16:  re = static_cast<double>(reinterpret_cast<const int16_t*>(src)[i]); break;
        case DT_I32:  re = static_cast<double>(reinterpret_cast<const int32_t*>(src)[i]); break;
        case DT_I64:  re = static_cast<double>(reinterpret_cast<const int64_t*>(src)[i]); break;
        case DT_U8:   re = static_cast<double>(reinterpret_cast<const uint8_t*>(src)[i]); break;
        case DT_U16:  re = static_cast<double>(reinterpret_cast<const uint16_t*>(src)[i]); break;
        case DT_U32:  re = static_cast<double>(reinterpret_cast<const uint32_t*>(src)[i]); break;
        case DT_U64:  re = static_cast<double>(reinterpret_cast<const uint64_t*>(src)[i]); break;
        case DT_F16:  re = static_cast<double>(f16_to_f32(reinterpret_cast<const uint16_t*>(src)[i])); break;
        case DT_BF16: re = static_cast<double>(bf16_to_f32(reinterpret_cast<const uint16_t*>(src)[i])); break;
        case DT_F32:  re = static_cast<double>(reinterpret_cast<const float*>(src)[i]); break;
        case DT_F64:  re = reinterpret_cast<const double*>(src)[i]; break;
        case DT_C64: {
            float2 z = reinterpret_cast<const float2*>(src)[i];
            re = static_cast<double>(z.x);
            im = static_cast<double>(z.y);
            break;
        }
        case DT_C128: {
            double2 z = reinterpret_cast<const double2*>(src)[i];
            re = z.x;
            im = z.y;
            break;
        }
    }

    switch (dst_dt) {
        case DT_BOOL: reinterpret_cast<uint8_t*>(dst)[i] = (re != 0.0 || im != 0.0) ? 1 : 0; break;
        case DT_I8:   reinterpret_cast<int8_t*>(dst)[i] = static_cast<int8_t>(re); break;
        case DT_I16:  reinterpret_cast<int16_t*>(dst)[i] = static_cast<int16_t>(re); break;
        case DT_I32:  reinterpret_cast<int32_t*>(dst)[i] = static_cast<int32_t>(re); break;
        case DT_I64:  reinterpret_cast<int64_t*>(dst)[i] = static_cast<int64_t>(re); break;
        case DT_U8:   reinterpret_cast<uint8_t*>(dst)[i] = static_cast<uint8_t>(re); break;
        case DT_U16:  reinterpret_cast<uint16_t*>(dst)[i] = static_cast<uint16_t>(re); break;
        case DT_U32:  reinterpret_cast<uint32_t*>(dst)[i] = static_cast<uint32_t>(re); break;
        case DT_U64:  reinterpret_cast<uint64_t*>(dst)[i] = static_cast<uint64_t>(re); break;
        case DT_F16:  reinterpret_cast<uint16_t*>(dst)[i] = f32_to_f16(static_cast<float>(re)); break;
        case DT_BF16: reinterpret_cast<uint16_t*>(dst)[i] = f32_to_bf16(static_cast<float>(re)); break;
        case DT_F32:  reinterpret_cast<float*>(dst)[i] = static_cast<float>(re); break;
        case DT_F64:  reinterpret_cast<double*>(dst)[i] = re; break;
        case DT_C64:  reinterpret_cast<float2*>(dst)[i] = make_float2(static_cast<float>(re), static_cast<float>(im)); break;
        case DT_C128: reinterpret_cast<double2*>(dst)[i] = make_double2(re, im); break;
    }
}
