// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Shared device helpers and broadcast descriptors for GoMLX CUDA kernels.
// Designed for compute_75 PTX compatibility (Turing RTX 2080 Ti through Blackwell RTX 5090+).

#pragma once

#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#define MAX_BCAST_RANK 16

// 2-operand broadcast descriptor passed by value (392 bytes, 8-byte aligned).
struct BroadcastSpec {
    uint64_t dims[MAX_BCAST_RANK];
    uint64_t lhs_strides[MAX_BCAST_RANK];
    uint64_t rhs_strides[MAX_BCAST_RANK];
    uint32_t rank;
    uint32_t _pad;
};

// 3-operand broadcast descriptor passed by value (520 bytes, 8-byte aligned), used by Where & Clamp.
struct TernaryBroadcastSpec {
    uint64_t dims[MAX_BCAST_RANK];
    uint64_t s0[MAX_BCAST_RANK];
    uint64_t s1[MAX_BCAST_RANK];
    uint64_t s2[MAX_BCAST_RANK];
    uint32_t rank;
    uint32_t _pad;
};

__device__ __forceinline__ void decode_bcast2(
    uint64_t idx,
    const BroadcastSpec& spec,
    uint64_t& off0,
    uint64_t& off1
) {
    off0 = 0;
    off1 = 0;
    if (idx <= 0xFFFFFFFFULL) {
        uint32_t rem = static_cast<uint32_t>(idx);
        for (int d = static_cast<int>(spec.rank) - 1; d >= 0; --d) {
            uint32_t dim = static_cast<uint32_t>(spec.dims[d]);
            uint32_t coord = rem % dim;
            rem /= dim;
            off0 += static_cast<uint64_t>(coord) * spec.lhs_strides[d];
            off1 += static_cast<uint64_t>(coord) * spec.rhs_strides[d];
        }
        return;
    }
    uint64_t rem = idx;
    for (int d = static_cast<int>(spec.rank) - 1; d >= 0; --d) {
        uint64_t dim = spec.dims[d];
        uint64_t coord = rem % dim;
        rem /= dim;
        off0 += coord * spec.lhs_strides[d];
        off1 += coord * spec.rhs_strides[d];
    }
}

__device__ __forceinline__ void decode_bcast3(
    uint64_t idx,
    const TernaryBroadcastSpec& spec,
    uint64_t& off0,
    uint64_t& off1,
    uint64_t& off2
) {
    off0 = 0;
    off1 = 0;
    off2 = 0;
    if (idx <= 0xFFFFFFFFULL) {
        uint32_t rem = static_cast<uint32_t>(idx);
        for (int d = static_cast<int>(spec.rank) - 1; d >= 0; --d) {
            uint32_t dim = static_cast<uint32_t>(spec.dims[d]);
            uint32_t coord = rem % dim;
            rem /= dim;
            off0 += static_cast<uint64_t>(coord) * spec.s0[d];
            off1 += static_cast<uint64_t>(coord) * spec.s1[d];
            off2 += static_cast<uint64_t>(coord) * spec.s2[d];
        }
        return;
    }
    uint64_t rem = idx;
    for (int d = static_cast<int>(spec.rank) - 1; d >= 0; --d) {
        uint64_t dim = spec.dims[d];
        uint64_t coord = rem % dim;
        rem /= dim;
        off0 += coord * spec.s0[d];
        off1 += coord * spec.s1[d];
        off2 += coord * spec.s2[d];
    }
}

// Pure-software BFloat16 <-> Float32 conversion (IEEE round-to-nearest-even).
// Works identically on Turing sm_75 (no hardware BF16) through Blackwell sm_120+.
__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t bits = __float_as_uint(f);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040U);
    }
    uint32_t lsb = (bits >> 16) & 1U;
    uint32_t rounding_bias = 0x7fffU + lsb;
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    __half hh = *reinterpret_cast<const __half*>(&h);
    return __half2float(hh);
}

__device__ __forceinline__ uint16_t f32_to_f16(float f) {
    __half hh = __float2half(f);
    return *reinterpret_cast<const uint16_t*>(&hh);
}

// 128-bit vectorized pack/unpack helpers for 8xBF16 and 8xF16 (uint4).
__device__ __forceinline__ void unpack_bf16x8(uint4 v, float out[8]) {
    out[0] = bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFU));
    out[1] = bf16_to_f32(static_cast<uint16_t>(v.x >> 16));
    out[2] = bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFU));
    out[3] = bf16_to_f32(static_cast<uint16_t>(v.y >> 16));
    out[4] = bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFU));
    out[5] = bf16_to_f32(static_cast<uint16_t>(v.z >> 16));
    out[6] = bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFU));
    out[7] = bf16_to_f32(static_cast<uint16_t>(v.w >> 16));
}

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
    uint4 v;
    v.x = static_cast<uint32_t>(f32_to_bf16(in[0])) | (static_cast<uint32_t>(f32_to_bf16(in[1])) << 16);
    v.y = static_cast<uint32_t>(f32_to_bf16(in[2])) | (static_cast<uint32_t>(f32_to_bf16(in[3])) << 16);
    v.z = static_cast<uint32_t>(f32_to_bf16(in[4])) | (static_cast<uint32_t>(f32_to_bf16(in[5])) << 16);
    v.w = static_cast<uint32_t>(f32_to_bf16(in[6])) | (static_cast<uint32_t>(f32_to_bf16(in[7])) << 16);
    return v;
}

__device__ __forceinline__ void unpack_f16x8(uint4 v, float out[8]) {
    out[0] = f16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFU));
    out[1] = f16_to_f32(static_cast<uint16_t>(v.x >> 16));
    out[2] = f16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFU));
    out[3] = f16_to_f32(static_cast<uint16_t>(v.y >> 16));
    out[4] = f16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFU));
    out[5] = f16_to_f32(static_cast<uint16_t>(v.z >> 16));
    out[6] = f16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFU));
    out[7] = f16_to_f32(static_cast<uint16_t>(v.w >> 16));
}

__device__ __forceinline__ uint4 pack_f16x8(const float in[8]) {
    uint4 v;
    v.x = static_cast<uint32_t>(f32_to_f16(in[0])) | (static_cast<uint32_t>(f32_to_f16(in[1])) << 16);
    v.y = static_cast<uint32_t>(f32_to_f16(in[2])) | (static_cast<uint32_t>(f32_to_f16(in[3])) << 16);
    v.z = static_cast<uint32_t>(f32_to_f16(in[4])) | (static_cast<uint32_t>(f32_to_f16(in[5])) << 16);
    v.w = static_cast<uint32_t>(f32_to_f16(in[6])) | (static_cast<uint32_t>(f32_to_f16(in[7])) << 16);
    return v;
}

// IEEE 754 totalOrder bit keys: -NaN < -Inf < ... < -0.0 < +0.0 < ... < +Inf < +NaN.
__device__ __forceinline__ int32_t total_order_f32(float x) {
    int32_t s = static_cast<int32_t>(__float_as_uint(x));
    return (s < 0) ? (s ^ 0x7fffffff) : s;
}

__device__ __forceinline__ int64_t total_order_f64(double x) {
    int64_t s = static_cast<int64_t>(__double_as_longlong(x));
    return (s < 0) ? (s ^ 0x7fffffffffffffffLL) : s;
}

__device__ __forceinline__ int16_t total_order_u16_float(uint16_t bits) {
    int16_t s = static_cast<int16_t>(bits);
    return (s < 0) ? static_cast<int16_t>(s ^ 0x7fff) : s;
}

// Integer binary exponentiation.
template <typename T>
__device__ __forceinline__ T ipow_signed(T base, T exp) {
    if (exp < 0) {
        if (base == 1) return 1;
        if (base == -1) return (exp & 1) ? -1 : 1;
        return 0;
    }
    T res = 1;
    T b = base;
    T e = exp;
    while (e > 0) {
        if (e & 1) res *= b;
        b *= b;
        e >>= 1;
    }
    return res;
}

template <typename T>
__device__ __forceinline__ T ipow_unsigned(T base, T exp) {
    T res = 1;
    T b = base;
    T e = exp;
    while (e > 0) {
        if (e & 1) res *= b;
        b *= b;
        e >>= 1;
    }
    return res;
}
