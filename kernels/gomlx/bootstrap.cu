// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Bootstrap CUDA kernels (Add & Neg across standard dtypes, contiguous and N-D broadcast).
// Compiled to compute_75 PTX for Turing (RTX 2080 Ti) through Blackwell (RTX 5090)+ compatibility.

#include <cuda_fp16.h>
#include <stdint.h>

// Maximum rank supported inline via value-passed BroadcastSpec (covers 99.9% of ML tensors).
#define MAX_BCAST_RANK 8

struct BroadcastSpec {
    uint64_t dims[MAX_BCAST_RANK];
    uint64_t lhs_strides[MAX_BCAST_RANK];
    uint64_t rhs_strides[MAX_BCAST_RANK];
    uint32_t rank;
    uint32_t _pad;
};

// Pure-software BFloat16 <-> Float32 conversion (IEEE round-to-nearest-even).
// Works identically on Turing sm_75 (no hardware BF16) through Blackwell sm_120+.
__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t bits = __float_as_uint(f);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        // Preserve quiet NaN.
        return static_cast<uint16_t>((bits >> 16) | 0x0040U);
    }
    uint32_t lsb = (bits >> 16) & 1U;
    uint32_t rounding_bias = 0x7fffU + lsb;
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

__device__ __forceinline__ void decode_bcast_offsets(
    uint64_t idx,
    const BroadcastSpec& spec,
    uint64_t& lhs_off,
    uint64_t& rhs_off
) {
    lhs_off = 0;
    rhs_off = 0;
    uint64_t rem = idx;
    for (int d = static_cast<int>(spec.rank) - 1; d >= 0; --d) {
        uint64_t dim = spec.dims[d];
        uint64_t coord = rem % dim;
        rem /= dim;
        lhs_off += coord * spec.lhs_strides[d];
        rhs_off += coord * spec.rhs_strides[d];
    }
}

// --- Contiguous Add ---
template <typename T>
__device__ __forceinline__ void add_contig_impl(const T* a, const T* b, T* out, uint64_t n) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

// --- Broadcast Add ---
template <typename T>
__device__ __forceinline__ void add_bcast_impl(const T* a, const T* b, T* out, uint64_t n, BroadcastSpec spec) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        uint64_t lo, ro;
        decode_bcast_offsets(i, spec, lo, ro);
        out[i] = a[lo] + b[ro];
    }
}

// --- Contiguous Neg ---
template <typename T>
__device__ __forceinline__ void neg_impl(const T* x, T* out, uint64_t n) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = -x[i];
    }
}

#define DEFINE_ADD_KERNELS(SUFFIX, T)                                                                           \
    extern "C" __global__ void add_##SUFFIX(const T* a, const T* b, T* out, uint64_t n) {                       \
        add_contig_impl<T>(a, b, out, n);                                                                       \
    }                                                                                                           \
    extern "C" __global__ void add_bcast_##SUFFIX(                                                              \
        const T* a, const T* b, T* out, uint64_t n, BroadcastSpec spec) {                                       \
        add_bcast_impl<T>(a, b, out, n, spec);                                                                  \
    }

#define DEFINE_NEG_KERNEL(SUFFIX, T)                                                                            \
    extern "C" __global__ void neg_##SUFFIX(const T* x, T* out, uint64_t n) {                                   \
        neg_impl<T>(x, out, n);                                                                                 \
    }

DEFINE_ADD_KERNELS(f32, float)
DEFINE_ADD_KERNELS(f64, double)
DEFINE_ADD_KERNELS(i8, int8_t)
DEFINE_ADD_KERNELS(i16, int16_t)
DEFINE_ADD_KERNELS(i32, int32_t)
DEFINE_ADD_KERNELS(i64, int64_t)
DEFINE_ADD_KERNELS(u8, uint8_t)
DEFINE_ADD_KERNELS(u16, uint16_t)
DEFINE_ADD_KERNELS(u32, uint32_t)
DEFINE_ADD_KERNELS(u64, uint64_t)

DEFINE_NEG_KERNEL(f32, float)
DEFINE_NEG_KERNEL(f64, double)
DEFINE_NEG_KERNEL(i8, int8_t)
DEFINE_NEG_KERNEL(i16, int16_t)
DEFINE_NEG_KERNEL(i32, int32_t)
DEFINE_NEG_KERNEL(i64, int64_t)

// Float16 (FP32 accumulation for numerical accuracy and uniform behavior across GPUs).
extern "C" __global__ void add_f16(const __half* a, const __half* b, __half* out, uint64_t n) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = __float2half(__half2float(a[i]) + __half2float(b[i]));
    }
}

extern "C" __global__ void add_bcast_f16(const __half* a, const __half* b, __half* out, uint64_t n, BroadcastSpec spec) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        uint64_t lo, ro;
        decode_bcast_offsets(i, spec, lo, ro);
        out[i] = __float2half(__half2float(a[lo]) + __half2float(b[ro]));
    }
}

extern "C" __global__ void neg_f16(const __half* x, __half* out, uint64_t n) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = __float2half(-__half2float(x[i]));
    }
}

// BFloat16 (software FP32 conversion — works on Turing sm_75 through Blackwell sm_120+).
extern "C" __global__ void add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, uint64_t n) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = f32_to_bf16(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
    }
}

extern "C" __global__ void add_bcast_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, uint64_t n, BroadcastSpec spec) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        uint64_t lo, ro;
        decode_bcast_offsets(i, spec, lo, ro);
        out[i] = f32_to_bf16(bf16_to_f32(a[lo]) + bf16_to_f32(b[ro]));
    }
}

extern "C" __global__ void neg_bf16(const uint16_t* x, uint16_t* out, uint64_t n) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = f32_to_bf16(-bf16_to_f32(x[i]));
    }
}

// Complex64 (float2) and Complex128 (double2).
extern "C" __global__ void add_c64(const float2* a, const float2* b, float2* out, uint64_t n) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = make_float2(a[i].x + b[i].x, a[i].y + b[i].y);
    }
}

extern "C" __global__ void add_bcast_c64(const float2* a, const float2* b, float2* out, uint64_t n, BroadcastSpec spec) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        uint64_t lo, ro;
        decode_bcast_offsets(i, spec, lo, ro);
        out[i] = make_float2(a[lo].x + b[ro].x, a[lo].y + b[ro].y);
    }
}

extern "C" __global__ void neg_c64(const float2* x, float2* out, uint64_t n) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = make_float2(-x[i].x, -x[i].y);
    }
}

extern "C" __global__ void add_c128(const double2* a, const double2* b, double2* out, uint64_t n) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = make_double2(a[i].x + b[i].x, a[i].y + b[i].y);
    }
}

extern "C" __global__ void add_bcast_c128(const double2* a, const double2* b, double2* out, uint64_t n, BroadcastSpec spec) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        uint64_t lo, ro;
        decode_bcast_offsets(i, spec, lo, ro);
        out[i] = make_double2(a[lo].x + b[ro].x, a[lo].y + b[ro].y);
    }
}

extern "C" __global__ void neg_c128(const double2* x, double2* out, uint64_t n) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = make_double2(-x[i].x, -x[i].y);
    }
}
