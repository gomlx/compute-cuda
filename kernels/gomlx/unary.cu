// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Parameterized element-wise unary CUDA kernels for GoMLX.
// Each dtype exposes a single uniform-branched kernel so PTX stays compact and fast to JIT.

#include "common.cuh"

// Unary opcodes (must stay synchronized with internal/ptx/opcodes.go).
enum UnaryOp : uint32_t {
    UNARY_NEG         = 0,
    UNARY_ABS         = 1,
    UNARY_SIGN        = 2,
    UNARY_EXP         = 3,
    UNARY_EXPM1       = 4,
    UNARY_LOG         = 5,
    UNARY_LOG1P       = 6,
    UNARY_CEIL        = 7,
    UNARY_FLOOR       = 8,
    UNARY_ROUND       = 9,
    UNARY_SQRT        = 10,
    UNARY_RSQRT       = 11,
    UNARY_COS         = 12,
    UNARY_SIN         = 13,
    UNARY_TANH        = 14,
    UNARY_LOGISTIC    = 15,
    UNARY_ERF         = 16,
    UNARY_BITWISE_NOT = 17,
    UNARY_BIT_COUNT   = 18,
    UNARY_CLZ         = 19,
    UNARY_LOGICAL_NOT = 20,
    UNARY_CONJ        = 21,
};

enum PredOp : uint32_t {
    PRED_IS_FINITE = 0,
    PRED_IS_NAN    = 1,
};

__device__ __forceinline__ float apply_unary_f32(float x, uint32_t op) {
    switch (op) {
        case UNARY_NEG:      return -x;
        case UNARY_ABS:      return fabsf(x);
        case UNARY_SIGN:     return isnan(x) ? x : (x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f));
        case UNARY_EXP:      return expf(x);
        case UNARY_EXPM1:    return expm1f(x);
        case UNARY_LOG:      return logf(x);
        case UNARY_LOG1P:    return log1pf(x);
        case UNARY_CEIL:     return ceilf(x);
        case UNARY_FLOOR:    return floorf(x);
        case UNARY_ROUND:    return roundf(x);
        case UNARY_SQRT:     return sqrtf(x);
        case UNARY_RSQRT:    return rsqrtf(x);
        case UNARY_COS:      return cosf(x);
        case UNARY_SIN:      return sinf(x);
        case UNARY_TANH:     return tanhf(x);
        case UNARY_LOGISTIC: return 1.0f / (1.0f + expf(-x));
        case UNARY_ERF:      return erff(x);
        default:             return x;
    }
}

__device__ __forceinline__ double apply_unary_f64(double x, uint32_t op) {
    switch (op) {
        case UNARY_NEG:      return -x;
        case UNARY_ABS:      return fabs(x);
        case UNARY_SIGN:     return isnan(x) ? x : (x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0));
        case UNARY_EXP:      return exp(x);
        case UNARY_EXPM1:    return expm1(x);
        case UNARY_LOG:      return log(x);
        case UNARY_LOG1P:    return log1p(x);
        case UNARY_CEIL:     return ceil(x);
        case UNARY_FLOOR:    return floor(x);
        case UNARY_ROUND:    return round(x);
        case UNARY_SQRT:     return sqrt(x);
        case UNARY_RSQRT:    return rsqrt(x);
        case UNARY_COS:      return cos(x);
        case UNARY_SIN:      return sin(x);
        case UNARY_TANH:     return tanh(x);
        case UNARY_LOGISTIC: return 1.0 / (1.0 + exp(-x));
        case UNARY_ERF:      return erf(x);
        default:             return x;
    }
}

extern "C" __global__ void unary_f32(const float* x, float* out, uint64_t n, uint32_t op) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = apply_unary_f32(x[i], op);
}

extern "C" __global__ void unary_f64(const double* x, double* out, uint64_t n, uint32_t op) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = apply_unary_f64(x[i], op);
}

extern "C" __global__ void unary_f16(const uint16_t* x, uint16_t* out, uint64_t n, uint32_t op) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32_to_f16(apply_unary_f32(f16_to_f32(x[i]), op));
}

extern "C" __global__ void unary_bf16(const uint16_t* x, uint16_t* out, uint64_t n, uint32_t op) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32_to_bf16(apply_unary_f32(bf16_to_f32(x[i]), op));
}

extern "C" __global__ void unary_bool(const uint8_t* x, uint8_t* out, uint64_t n, uint32_t op) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        if (op == UNARY_LOGICAL_NOT) {
            out[i] = x[i] == 0 ? 1 : 0;
        } else {
            out[i] = x[i];
        }
    }
}

template <typename T, typename U, int BITS>
__device__ __forceinline__ T apply_unary_signed(T x, uint32_t op) {
    switch (op) {
        case UNARY_NEG:         return static_cast<T>(-x);
        case UNARY_ABS:         return x < 0 ? static_cast<T>(-x) : x;
        case UNARY_SIGN:        return x > 0 ? static_cast<T>(1) : (x < 0 ? static_cast<T>(-1) : static_cast<T>(0));
        case UNARY_BITWISE_NOT: return static_cast<T>(~static_cast<U>(x));
        case UNARY_BIT_COUNT: {
            if (BITS <= 32) {
                return static_cast<T>(__popc(static_cast<uint32_t>(static_cast<U>(x))));
            } else {
                return static_cast<T>(__popcll(static_cast<unsigned long long>(static_cast<U>(x))));
            }
        }
        case UNARY_CLZ: {
            U u = static_cast<U>(x);
            if (u == 0) return static_cast<T>(BITS);
            if (BITS < 32) {
                return static_cast<T>(__clz(static_cast<uint32_t>(u)) - (32 - BITS));
            } else if (BITS == 32) {
                return static_cast<T>(__clz(static_cast<uint32_t>(u)));
            } else {
                return static_cast<T>(__clzll(static_cast<unsigned long long>(u)));
            }
        }
        default: return x;
    }
}

template <typename U, int BITS>
__device__ __forceinline__ U apply_unary_unsigned(U x, uint32_t op) {
    switch (op) {
        case UNARY_ABS:         return x;
        case UNARY_SIGN:        return x > 0 ? static_cast<U>(1) : static_cast<U>(0);
        case UNARY_BITWISE_NOT: return static_cast<U>(~x);
        case UNARY_BIT_COUNT: {
            if (BITS <= 32) {
                return static_cast<U>(__popc(static_cast<uint32_t>(x)));
            } else {
                return static_cast<U>(__popcll(static_cast<unsigned long long>(x)));
            }
        }
        case UNARY_CLZ: {
            if (x == 0) return static_cast<U>(BITS);
            if (BITS < 32) {
                return static_cast<U>(__clz(static_cast<uint32_t>(x)) - (32 - BITS));
            } else if (BITS == 32) {
                return static_cast<U>(__clz(static_cast<uint32_t>(x)));
            } else {
                return static_cast<U>(__clzll(static_cast<unsigned long long>(x)));
            }
        }
        default: return x;
    }
}

#define DEFINE_SIGNED_UNARY(SUFFIX, T, U, BITS)                                                      \
    extern "C" __global__ void unary_##SUFFIX(const T* x, T* out, uint64_t n, uint32_t op) {         \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                   \
        if (i < n) out[i] = apply_unary_signed<T, U, BITS>(x[i], op);                                \
    }

#define DEFINE_UNSIGNED_UNARY(SUFFIX, U, BITS)                                                       \
    extern "C" __global__ void unary_##SUFFIX(const U* x, U* out, uint64_t n, uint32_t op) {         \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                   \
        if (i < n) out[i] = apply_unary_unsigned<U, BITS>(x[i], op);                                 \
    }

DEFINE_SIGNED_UNARY(i8, int8_t, uint8_t, 8)
DEFINE_SIGNED_UNARY(i16, int16_t, uint16_t, 16)
DEFINE_SIGNED_UNARY(i32, int32_t, uint32_t, 32)
DEFINE_SIGNED_UNARY(i64, int64_t, uint64_t, 64)

DEFINE_UNSIGNED_UNARY(u8, uint8_t, 8)
DEFINE_UNSIGNED_UNARY(u16, uint16_t, 16)
DEFINE_UNSIGNED_UNARY(u32, uint32_t, 32)
DEFINE_UNSIGNED_UNARY(u64, uint64_t, 64)

// Complex unary ops (c64 -> c64, c128 -> c128).
extern "C" __global__ void unary_c64(const float2* x, float2* out, uint64_t n, uint32_t op) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float2 z = x[i];
    switch (op) {
        case UNARY_NEG:  out[i] = make_float2(-z.x, -z.y); break;
        case UNARY_CONJ: out[i] = make_float2(z.x, -z.y); break;
        case UNARY_SIGN: {
            float m = hypotf(z.x, z.y);
            out[i] = (m == 0.0f) ? make_float2(0.0f, 0.0f) : make_float2(z.x / m, z.y / m);
            break;
        }
        case UNARY_EXP: {
            float e = expf(z.x);
            out[i] = make_float2(e * cosf(z.y), e * sinf(z.y));
            break;
        }
        case UNARY_EXPM1: {
            float e = expf(z.x);
            out[i] = make_float2(e * cosf(z.y) - 1.0f, e * sinf(z.y));
            break;
        }
        case UNARY_LOG: {
            out[i] = make_float2(logf(hypotf(z.x, z.y)), atan2f(z.y, z.x));
            break;
        }
        case UNARY_SQRT: {
            float r = hypotf(z.x, z.y);
            float re = sqrtf(0.5f * (r + z.x));
            float im = sqrtf(0.5f * (r - z.x));
            if (z.y < 0.0f) im = -im;
            out[i] = make_float2(re, im);
            break;
        }
        default: out[i] = z; break;
    }
}

extern "C" __global__ void unary_c128(const double2* x, double2* out, uint64_t n, uint32_t op) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double2 z = x[i];
    switch (op) {
        case UNARY_NEG:  out[i] = make_double2(-z.x, -z.y); break;
        case UNARY_CONJ: out[i] = make_double2(z.x, -z.y); break;
        case UNARY_SIGN: {
            double m = hypot(z.x, z.y);
            out[i] = (m == 0.0) ? make_double2(0.0, 0.0) : make_double2(z.x / m, z.y / m);
            break;
        }
        case UNARY_EXP: {
            double e = exp(z.x);
            out[i] = make_double2(e * cos(z.y), e * sin(z.y));
            break;
        }
        case UNARY_EXPM1: {
            double e = exp(z.x);
            out[i] = make_double2(e * cos(z.y) - 1.0, e * sin(z.y));
            break;
        }
        case UNARY_LOG: {
            out[i] = make_double2(log(hypot(z.x, z.y)), atan2(z.y, z.x));
            break;
        }
        case UNARY_SQRT: {
            double r = hypot(z.x, z.y);
            double re = sqrt(0.5 * (r + z.x));
            double im = sqrt(0.5 * (r - z.x));
            if (z.y < 0.0) im = -im;
            out[i] = make_double2(re, im);
            break;
        }
        default: out[i] = z; break;
    }
}

// Complex -> real extractors: part = 0 (Real), 1 (Imag), 2 (Abs).
extern "C" __global__ void complex_to_real_c64(const float2* x, float* out, uint64_t n, uint32_t part) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (part == 0) out[i] = x[i].x;
    else if (part == 1) out[i] = x[i].y;
    else out[i] = hypotf(x[i].x, x[i].y);
}

extern "C" __global__ void complex_to_real_c128(const double2* x, double* out, uint64_t n, uint32_t part) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (part == 0) out[i] = x[i].x;
    else if (part == 1) out[i] = x[i].y;
    else out[i] = hypot(x[i].x, x[i].y);
}

// Unary float predicates -> uint8_t bool (IsFinite, IsNaN).
extern "C" __global__ void pred_f32(const float* x, uint8_t* out, uint64_t n, uint32_t op) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (op == PRED_IS_FINITE) ? (isfinite(x[i]) ? 1 : 0) : (isnan(x[i]) ? 1 : 0);
}

extern "C" __global__ void pred_f64(const double* x, uint8_t* out, uint64_t n, uint32_t op) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (op == PRED_IS_FINITE) ? (isfinite(x[i]) ? 1 : 0) : (isnan(x[i]) ? 1 : 0);
}

extern "C" __global__ void pred_f16(const uint16_t* x, uint8_t* out, uint64_t n, uint32_t op) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = f16_to_f32(x[i]);
        out[i] = (op == PRED_IS_FINITE) ? (isfinite(v) ? 1 : 0) : (isnan(v) ? 1 : 0);
    }
}

extern "C" __global__ void pred_bf16(const uint16_t* x, uint8_t* out, uint64_t n, uint32_t op) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = bf16_to_f32(x[i]);
        out[i] = (op == PRED_IS_FINITE) ? (isfinite(v) ? 1 : 0) : (isnan(v) ? 1 : 0);
    }
}

extern "C" __global__ void pred_c64(const float2* x, uint8_t* out, uint64_t n, uint32_t op) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        if (op == PRED_IS_FINITE) out[i] = (isfinite(x[i].x) && isfinite(x[i].y)) ? 1 : 0;
        else out[i] = (isnan(x[i].x) || isnan(x[i].y)) ? 1 : 0;
    }
}

extern "C" __global__ void pred_c128(const double2* x, uint8_t* out, uint64_t n, uint32_t op) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        if (op == PRED_IS_FINITE) out[i] = (isfinite(x[i].x) && isfinite(x[i].y)) ? 1 : 0;
        else out[i] = (isnan(x[i].x) || isnan(x[i].y)) ? 1 : 0;
    }
}
