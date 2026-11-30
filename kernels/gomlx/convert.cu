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
