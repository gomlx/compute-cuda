// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Parameterized element-wise binary, comparison, complex-construct, Where, and Clamp CUDA kernels.

#include "common.cuh"

enum BinaryOp : uint32_t {
    BIN_ADD   = 0,
    BIN_SUB   = 1,
    BIN_MUL   = 2,
    BIN_DIV   = 3,
    BIN_REM   = 4,
    BIN_POW   = 5,
    BIN_MAX   = 6,
    BIN_MIN   = 7,
    BIN_ATAN2 = 8,
    BIN_BIT_AND = 9,
    BIN_BIT_OR  = 10,
    BIN_BIT_XOR = 11,
    BIN_SHL     = 12,
    BIN_SHR_ARITH = 13,
    BIN_SHR_LOG   = 14,
    BIN_LOG_AND = 15,
    BIN_LOG_OR  = 16,
    BIN_LOG_XOR = 17,
};

enum CmpOp : uint32_t {
    CMP_EQ     = 0,
    CMP_NE     = 1,
    CMP_GT     = 2,
    CMP_GE     = 3,
    CMP_LT     = 4,
    CMP_LE     = 5,
    CMP_EQ_TOT = 6,
    CMP_NE_TOT = 7,
    CMP_GT_TOT = 8,
    CMP_GE_TOT = 9,
    CMP_LT_TOT = 10,
    CMP_LE_TOT = 11,
};

// --- Float binary ops ---
__device__ __forceinline__ float apply_bin_f32(float a, float b, uint32_t op) {
    switch (op) {
        case BIN_ADD:   return a + b;
        case BIN_SUB:   return a - b;
        case BIN_MUL:   return a * b;
        case BIN_DIV:   return a / b;
        case BIN_REM:   return fmodf(a, b);
        case BIN_POW:   return powf(a, b);
        case BIN_MAX:   return (isnan(a) || isnan(b)) ? NAN : (a > b ? a : b);
        case BIN_MIN:   return (isnan(a) || isnan(b)) ? NAN : (a < b ? a : b);
        case BIN_ATAN2: return atan2f(a, b);
        default:        return a;
    }
}

__device__ __forceinline__ double apply_bin_f64(double a, double b, uint32_t op) {
    switch (op) {
        case BIN_ADD:   return a + b;
        case BIN_SUB:   return a - b;
        case BIN_MUL:   return a * b;
        case BIN_DIV:   return a / b;
        case BIN_REM:   return fmod(a, b);
        case BIN_POW:   return pow(a, b);
        case BIN_MAX:   return (isnan(a) || isnan(b)) ? static_cast<double>(NAN) : (a > b ? a : b);
        case BIN_MIN:   return (isnan(a) || isnan(b)) ? static_cast<double>(NAN) : (a < b ? a : b);
        case BIN_ATAN2: return atan2(a, b);
        default:        return a;
    }
}

// --- Integer binary ops ---
template <typename T, typename U, int BITS>
__device__ __forceinline__ T apply_bin_signed(T a, T b, uint32_t op) {
    switch (op) {
        case BIN_ADD:     return static_cast<T>(a + b);
        case BIN_SUB:     return static_cast<T>(a - b);
        case BIN_MUL:     return static_cast<T>(a * b);
        case BIN_DIV:     return static_cast<T>(a / b);
        case BIN_REM:     return static_cast<T>(a % b);
        case BIN_POW:     return ipow_signed<T>(a, b);
        case BIN_MAX:     return a > b ? a : b;
        case BIN_MIN:     return a < b ? a : b;
        case BIN_BIT_AND: return static_cast<T>(static_cast<U>(a) & static_cast<U>(b));
        case BIN_BIT_OR:  return static_cast<T>(static_cast<U>(a) | static_cast<U>(b));
        case BIN_BIT_XOR: return static_cast<T>(static_cast<U>(a) ^ static_cast<U>(b));
        case BIN_SHL: {
            U sh = static_cast<U>(b);
            return (sh >= static_cast<U>(BITS)) ? static_cast<T>(0) : static_cast<T>(static_cast<U>(a) << sh);
        }
        case BIN_SHR_ARITH: {
            U sh = static_cast<U>(b);
            if (sh >= static_cast<U>(BITS)) return a < 0 ? static_cast<T>(-1) : static_cast<T>(0);
            return static_cast<T>(a >> sh);
        }
        case BIN_SHR_LOG: {
            U sh = static_cast<U>(b);
            return (sh >= static_cast<U>(BITS)) ? static_cast<T>(0) : static_cast<T>(static_cast<U>(a) >> sh);
        }
        default: return a;
    }
}

template <typename U, int BITS>
__device__ __forceinline__ U apply_bin_unsigned(U a, U b, uint32_t op) {
    switch (op) {
        case BIN_ADD:     return static_cast<U>(a + b);
        case BIN_SUB:     return static_cast<U>(a - b);
        case BIN_MUL:     return static_cast<U>(a * b);
        case BIN_DIV:     return static_cast<U>(a / b);
        case BIN_REM:     return static_cast<U>(a % b);
        case BIN_POW:     return ipow_unsigned<U>(a, b);
        case BIN_MAX:     return a > b ? a : b;
        case BIN_MIN:     return a < b ? a : b;
        case BIN_BIT_AND: return static_cast<U>(a & b);
        case BIN_BIT_OR:  return static_cast<U>(a | b);
        case BIN_BIT_XOR: return static_cast<U>(a ^ b);
        case BIN_SHL:     return (b >= static_cast<U>(BITS)) ? static_cast<U>(0) : static_cast<U>(a << b);
        case BIN_SHR_ARITH:
        case BIN_SHR_LOG: return (b >= static_cast<U>(BITS)) ? static_cast<U>(0) : static_cast<U>(a >> b);
        default: return a;
    }
}

__device__ __forceinline__ uint8_t apply_bin_bool(uint8_t a, uint8_t b, uint32_t op) {
    bool ba = a != 0, bb = b != 0;
    switch (op) {
        case BIN_LOG_AND: case BIN_BIT_AND: case BIN_MIN: return (ba && bb) ? 1 : 0;
        case BIN_LOG_OR:  case BIN_BIT_OR:  case BIN_MAX: return (ba || bb) ? 1 : 0;
        case BIN_LOG_XOR: case BIN_BIT_XOR:               return (ba != bb) ? 1 : 0;
        default: return a;
    }
}

__device__ __forceinline__ float2 apply_bin_c64(float2 a, float2 b, uint32_t op) {
    switch (op) {
        case BIN_ADD: return make_float2(a.x + b.x, a.y + b.y);
        case BIN_SUB: return make_float2(a.x - b.x, a.y - b.y);
        case BIN_MUL: return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
        case BIN_DIV: {
            float denom = b.x * b.x + b.y * b.y;
            return make_float2((a.x * b.x + a.y * b.y) / denom, (a.y * b.x - a.x * b.y) / denom);
        }
        case BIN_POW: {
            if (a.x == 0.0f && a.y == 0.0f) {
                return (b.x == 0.0f && b.y == 0.0f) ? make_float2(1.0f, 0.0f) : make_float2(0.0f, 0.0f);
            }
            float lr = logf(hypotf(a.x, a.y));
            float li = atan2f(a.y, a.x);
            float er = b.x * lr - b.y * li;
            float ei = b.x * li + b.y * lr;
            float e = expf(er);
            return make_float2(e * cosf(ei), e * sinf(ei));
        }
        default: return a;
    }
}

__device__ __forceinline__ double2 apply_bin_c128(double2 a, double2 b, uint32_t op) {
    switch (op) {
        case BIN_ADD: return make_double2(a.x + b.x, a.y + b.y);
        case BIN_SUB: return make_double2(a.x - b.x, a.y - b.y);
        case BIN_MUL: return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
        case BIN_DIV: {
            double denom = b.x * b.x + b.y * b.y;
            return make_double2((a.x * b.x + a.y * b.y) / denom, (a.y * b.x - a.x * b.y) / denom);
        }
        case BIN_POW: {
            if (a.x == 0.0 && a.y == 0.0) {
                return (b.x == 0.0 && b.y == 0.0) ? make_double2(1.0, 0.0) : make_double2(0.0, 0.0);
            }
            double lr = log(hypot(a.x, a.y));
            double li = atan2(a.y, a.x);
            double er = b.x * lr - b.y * li;
            double ei = b.x * li + b.y * lr;
            double e = exp(er);
            return make_double2(e * cos(ei), e * sin(ei));
        }
        default: return a;
    }
}

// --- Comparison helpers ---
template <typename T>
__device__ __forceinline__ uint8_t apply_cmp_ordered(T a, T b, uint32_t op) {
    switch (op) {
        case CMP_EQ: case CMP_EQ_TOT: return a == b ? 1 : 0;
        case CMP_NE: case CMP_NE_TOT: return a != b ? 1 : 0;
        case CMP_GT: case CMP_GT_TOT: return a > b ? 1 : 0;
        case CMP_GE: case CMP_GE_TOT: return a >= b ? 1 : 0;
        case CMP_LT: case CMP_LT_TOT: return a < b ? 1 : 0;
        case CMP_LE: case CMP_LE_TOT: return a <= b ? 1 : 0;
        default: return 0;
    }
}

__device__ __forceinline__ uint8_t apply_cmp_f32(float a, float b, uint32_t op) {
    if (op >= CMP_EQ_TOT) {
        return apply_cmp_ordered<int32_t>(total_order_f32(a), total_order_f32(b), op - CMP_EQ_TOT);
    }
    return apply_cmp_ordered<float>(a, b, op);
}

__device__ __forceinline__ uint8_t apply_cmp_f64(double a, double b, uint32_t op) {
    if (op >= CMP_EQ_TOT) {
        return apply_cmp_ordered<int64_t>(total_order_f64(a), total_order_f64(b), op - CMP_EQ_TOT);
    }
    return apply_cmp_ordered<double>(a, b, op);
}

__device__ __forceinline__ uint8_t apply_cmp_f16(uint16_t a, uint16_t b, uint32_t op) {
    if (op >= CMP_EQ_TOT) {
        return apply_cmp_ordered<int16_t>(total_order_u16_float(a), total_order_u16_float(b), op - CMP_EQ_TOT);
    }
    return apply_cmp_ordered<float>(f16_to_f32(a), f16_to_f32(b), op);
}

__device__ __forceinline__ uint8_t apply_cmp_bf16(uint16_t a, uint16_t b, uint32_t op) {
    if (op >= CMP_EQ_TOT) {
        return apply_cmp_ordered<int16_t>(total_order_u16_float(a), total_order_u16_float(b), op - CMP_EQ_TOT);
    }
    return apply_cmp_ordered<float>(bf16_to_f32(a), bf16_to_f32(b), op);
}

// --- Emit binary + broadcast kernels ---
#define DEFINE_BIN_KERNELS(SUFFIX, T, FN)                                                                        \
    extern "C" __global__ void binary_##SUFFIX(const T* a, const T* b, T* out, uint64_t n, uint32_t op) {        \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        if (i < n) out[i] = FN(a[i], b[i], op);                                                                  \
    }                                                                                                            \
    extern "C" __global__ void binary_bcast_##SUFFIX(                                                            \
        const T* a, const T* b, T* out, uint64_t n, uint32_t op, BroadcastSpec spec) {                           \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        if (i < n) {                                                                                             \
            uint64_t lo, ro;                                                                                     \
            decode_bcast2(i, spec, lo, ro);                                                                      \
            out[i] = FN(a[lo], b[ro], op);                                                                       \
        }                                                                                                        \
    }

#define DEFINE_CMP_KERNELS(SUFFIX, T, FN)                                                                        \
    extern "C" __global__ void cmp_##SUFFIX(const T* a, const T* b, uint8_t* out, uint64_t n, uint32_t op) {     \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        if (i < n) out[i] = FN(a[i], b[i], op);                                                                  \
    }                                                                                                            \
    extern "C" __global__ void cmp_bcast_##SUFFIX(                                                               \
        const T* a, const T* b, uint8_t* out, uint64_t n, uint32_t op, BroadcastSpec spec) {                     \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        if (i < n) {                                                                                             \
            uint64_t lo, ro;                                                                                     \
            decode_bcast2(i, spec, lo, ro);                                                                      \
            out[i] = FN(a[lo], b[ro], op);                                                                       \
        }                                                                                                        \
    }

__device__ __forceinline__ uint16_t apply_bin_f16(uint16_t a, uint16_t b, uint32_t op) {
    return f32_to_f16(apply_bin_f32(f16_to_f32(a), f16_to_f32(b), op));
}

__device__ __forceinline__ uint16_t apply_bin_bf16(uint16_t a, uint16_t b, uint32_t op) {
    return f32_to_bf16(apply_bin_f32(bf16_to_f32(a), bf16_to_f32(b), op));
}

__device__ __forceinline__ int8_t  bin_i8(int8_t a, int8_t b, uint32_t op)     { return apply_bin_signed<int8_t, uint8_t, 8>(a, b, op); }
__device__ __forceinline__ int16_t bin_i16(int16_t a, int16_t b, uint32_t op)  { return apply_bin_signed<int16_t, uint16_t, 16>(a, b, op); }
__device__ __forceinline__ int32_t bin_i32(int32_t a, int32_t b, uint32_t op)  { return apply_bin_signed<int32_t, uint32_t, 32>(a, b, op); }
__device__ __forceinline__ int64_t bin_i64(int64_t a, int64_t b, uint32_t op)  { return apply_bin_signed<int64_t, uint64_t, 64>(a, b, op); }
__device__ __forceinline__ uint8_t  bin_u8(uint8_t a, uint8_t b, uint32_t op)   { return apply_bin_unsigned<uint8_t, 8>(a, b, op); }
__device__ __forceinline__ uint16_t bin_u16(uint16_t a, uint16_t b, uint32_t op){ return apply_bin_unsigned<uint16_t, 16>(a, b, op); }
__device__ __forceinline__ uint32_t bin_u32(uint32_t a, uint32_t b, uint32_t op){ return apply_bin_unsigned<uint32_t, 32>(a, b, op); }
__device__ __forceinline__ uint64_t bin_u64(uint64_t a, uint64_t b, uint32_t op){ return apply_bin_unsigned<uint64_t, 64>(a, b, op); }

DEFINE_BIN_KERNELS(f32, float, apply_bin_f32)
DEFINE_BIN_KERNELS(f64, double, apply_bin_f64)
DEFINE_BIN_KERNELS(f16, uint16_t, apply_bin_f16)
DEFINE_BIN_KERNELS(bf16, uint16_t, apply_bin_bf16)
DEFINE_BIN_KERNELS(bool, uint8_t, apply_bin_bool)
DEFINE_BIN_KERNELS(i8, int8_t, bin_i8)
DEFINE_BIN_KERNELS(i16, int16_t, bin_i16)
DEFINE_BIN_KERNELS(i32, int32_t, bin_i32)
DEFINE_BIN_KERNELS(i64, int64_t, bin_i64)
DEFINE_BIN_KERNELS(u8, uint8_t, bin_u8)
DEFINE_BIN_KERNELS(u16, uint16_t, bin_u16)
DEFINE_BIN_KERNELS(u32, uint32_t, bin_u32)
DEFINE_BIN_KERNELS(u64, uint64_t, bin_u64)
DEFINE_BIN_KERNELS(c64, float2, apply_bin_c64)
DEFINE_BIN_KERNELS(c128, double2, apply_bin_c128)

// --- 128-bit vectorized float binary kernels & scalar-broadcast fast paths ---
template <int N>
__device__ __forceinline__ void apply_bin_vec_f32(float a[N], const float b[N], uint32_t op) {
    switch (op) {
        case BIN_ADD:
            #pragma unroll
            for (int k = 0; k < N; ++k) a[k] = a[k] + b[k];
            return;
        case BIN_SUB:
            #pragma unroll
            for (int k = 0; k < N; ++k) a[k] = a[k] - b[k];
            return;
        case BIN_MUL:
            #pragma unroll
            for (int k = 0; k < N; ++k) a[k] = a[k] * b[k];
            return;
        case BIN_DIV:
            #pragma unroll
            for (int k = 0; k < N; ++k) a[k] = a[k] / b[k];
            return;
        default:
            for (int k = 0; k < N; ++k) a[k] = apply_bin_f32(a[k], b[k], op);
            return;
    }
}

template <int N>
__device__ __forceinline__ void apply_bin_scalar_vec_f32(float t[N], float s, uint32_t op, uint32_t rhs_scalar) {
    switch (op) {
        case BIN_ADD:
            #pragma unroll
            for (int k = 0; k < N; ++k) t[k] = t[k] + s;
            return;
        case BIN_MUL:
            #pragma unroll
            for (int k = 0; k < N; ++k) t[k] = t[k] * s;
            return;
        case BIN_SUB:
            if (rhs_scalar) {
                #pragma unroll
                for (int k = 0; k < N; ++k) t[k] = t[k] - s;
            } else {
                #pragma unroll
                for (int k = 0; k < N; ++k) t[k] = s - t[k];
            }
            return;
        case BIN_DIV:
            if (rhs_scalar) {
                #pragma unroll
                for (int k = 0; k < N; ++k) t[k] = t[k] / s;
            } else {
                #pragma unroll
                for (int k = 0; k < N; ++k) t[k] = s / t[k];
            }
            return;
        default:
            if (rhs_scalar) {
                for (int k = 0; k < N; ++k) t[k] = apply_bin_f32(t[k], s, op);
            } else {
                for (int k = 0; k < N; ++k) t[k] = apply_bin_f32(s, t[k], op);
            }
            return;
    }
}

extern "C" __global__ void binary_vec_f32(const float4* a, const float4* b, float4* out, uint64_t n_vecs, uint32_t op) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vecs) return;
    float4 av4 = a[i];
    float4 bv4 = b[i];
    float av[4] = {av4.x, av4.y, av4.z, av4.w};
    float bv[4] = {bv4.x, bv4.y, bv4.z, bv4.w};
    apply_bin_vec_f32<4>(av, bv, op);
    out[i] = make_float4(av[0], av[1], av[2], av[3]);
}

extern "C" __global__ void binary_vec_f16(const uint4* a, const uint4* b, uint4* out, uint64_t n_vecs, uint32_t op) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vecs) return;
    float av[8], bv[8];
    unpack_f16x8(a[i], av);
    unpack_f16x8(b[i], bv);
    apply_bin_vec_f32<8>(av, bv, op);
    out[i] = pack_f16x8(av);
}

extern "C" __global__ void binary_vec_bf16(const uint4* a, const uint4* b, uint4* out, uint64_t n_vecs, uint32_t op) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vecs) return;
    float av[8], bv[8];
    unpack_bf16x8(a[i], av);
    unpack_bf16x8(b[i], bv);
    apply_bin_vec_f32<8>(av, bv, op);
    out[i] = pack_bf16x8(av);
}

// Scalar broadcast: tensor op scalar (rhs_scalar=1) or scalar op tensor (rhs_scalar=0).
extern "C" __global__ void binary_scalar_f32(const float* tensor, const float* scalar, float* out, uint64_t n, uint32_t op, uint32_t rhs_scalar) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = scalar[0];
    float t = tensor[i];
    out[i] = rhs_scalar ? apply_bin_f32(t, s, op) : apply_bin_f32(s, t, op);
}

extern "C" __global__ void binary_scalar_f16(const uint16_t* tensor, const uint16_t* scalar, uint16_t* out, uint64_t n, uint32_t op, uint32_t rhs_scalar) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = f16_to_f32(scalar[0]);
    float t = f16_to_f32(tensor[i]);
    out[i] = f32_to_f16(rhs_scalar ? apply_bin_f32(t, s, op) : apply_bin_f32(s, t, op));
}

extern "C" __global__ void binary_scalar_bf16(const uint16_t* tensor, const uint16_t* scalar, uint16_t* out, uint64_t n, uint32_t op, uint32_t rhs_scalar) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = bf16_to_f32(scalar[0]);
    float t = bf16_to_f32(tensor[i]);
    out[i] = f32_to_bf16(rhs_scalar ? apply_bin_f32(t, s, op) : apply_bin_f32(s, t, op));
}

extern "C" __global__ void binary_scalar_vec_f32(const float4* tensor, const float* scalar, float4* out, uint64_t n_vecs, uint32_t op, uint32_t rhs_scalar) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vecs) return;
    float s = scalar[0];
    float4 t4 = tensor[i];
    float tv[4] = {t4.x, t4.y, t4.z, t4.w};
    apply_bin_scalar_vec_f32<4>(tv, s, op, rhs_scalar);
    out[i] = make_float4(tv[0], tv[1], tv[2], tv[3]);
}

extern "C" __global__ void binary_scalar_vec_f16(const uint4* tensor, const uint16_t* scalar, uint4* out, uint64_t n_vecs, uint32_t op, uint32_t rhs_scalar) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vecs) return;
    float s = f16_to_f32(scalar[0]);
    float tv[8];
    unpack_f16x8(tensor[i], tv);
    apply_bin_scalar_vec_f32<8>(tv, s, op, rhs_scalar);
    out[i] = pack_f16x8(tv);
}

extern "C" __global__ void binary_scalar_vec_bf16(const uint4* tensor, const uint16_t* scalar, uint4* out, uint64_t n_vecs, uint32_t op, uint32_t rhs_scalar) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vecs) return;
    float s = bf16_to_f32(scalar[0]);
    float tv[8];
    unpack_bf16x8(tensor[i], tv);
    apply_bin_scalar_vec_f32<8>(tv, s, op, rhs_scalar);
    out[i] = pack_bf16x8(tv);
}

__device__ __forceinline__ uint8_t cmp_c64_fn(float2 a, float2 b, uint32_t op) {
    bool eq = (a.x == b.x) && (a.y == b.y);
    return (op == CMP_EQ || op == CMP_EQ_TOT) ? (eq ? 1 : 0) : (!eq ? 1 : 0);
}
__device__ __forceinline__ uint8_t cmp_c128_fn(double2 a, double2 b, uint32_t op) {
    bool eq = (a.x == b.x) && (a.y == b.y);
    return (op == CMP_EQ || op == CMP_EQ_TOT) ? (eq ? 1 : 0) : (!eq ? 1 : 0);
}

DEFINE_CMP_KERNELS(f32, float, apply_cmp_f32)
DEFINE_CMP_KERNELS(f64, double, apply_cmp_f64)
DEFINE_CMP_KERNELS(f16, uint16_t, apply_cmp_f16)
DEFINE_CMP_KERNELS(bf16, uint16_t, apply_cmp_bf16)
DEFINE_CMP_KERNELS(bool, uint8_t, apply_cmp_ordered<uint8_t>)
DEFINE_CMP_KERNELS(i8, int8_t, apply_cmp_ordered<int8_t>)
DEFINE_CMP_KERNELS(i16, int16_t, apply_cmp_ordered<int16_t>)
DEFINE_CMP_KERNELS(i32, int32_t, apply_cmp_ordered<int32_t>)
DEFINE_CMP_KERNELS(i64, int64_t, apply_cmp_ordered<int64_t>)
DEFINE_CMP_KERNELS(u8, uint8_t, apply_cmp_ordered<uint8_t>)
DEFINE_CMP_KERNELS(u16, uint16_t, apply_cmp_ordered<uint16_t>)
DEFINE_CMP_KERNELS(u32, uint32_t, apply_cmp_ordered<uint32_t>)
DEFINE_CMP_KERNELS(u64, uint64_t, apply_cmp_ordered<uint64_t>)
DEFINE_CMP_KERNELS(c64, float2, cmp_c64_fn)
DEFINE_CMP_KERNELS(c128, double2, cmp_c128_fn)

// Complex(real, imag) construction.
extern "C" __global__ void complex_make_f32(const float* re, const float* im, float2* out, uint64_t n) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = make_float2(re[i], im[i]);
}
extern "C" __global__ void complex_make_bcast_f32(const float* re, const float* im, float2* out, uint64_t n, BroadcastSpec spec) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        uint64_t lo, ro;
        decode_bcast2(i, spec, lo, ro);
        out[i] = make_float2(re[lo], im[ro]);
    }
}
extern "C" __global__ void complex_make_f64(const double* re, const double* im, double2* out, uint64_t n) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = make_double2(re[i], im[i]);
}
extern "C" __global__ void complex_make_bcast_f64(const double* re, const double* im, double2* out, uint64_t n, BroadcastSpec spec) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        uint64_t lo, ro;
        decode_bcast2(i, spec, lo, ro);
        out[i] = make_double2(re[lo], im[ro]);
    }
}

// --- Where (cond, onTrue, onFalse) -> byte-size generic (1, 2, 4, 8, 16 bytes)! ---
#define DEFINE_WHERE_KERNELS(BYTES, T)                                                                           \
    extern "C" __global__ void where_b##BYTES(                                                                   \
        const uint8_t* cond, const T* on_true, const T* on_false, T* out, uint64_t n) {                          \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        if (i < n) out[i] = (cond[i] != 0) ? on_true[i] : on_false[i];                                           \
    }                                                                                                            \
    extern "C" __global__ void where_bcast_b##BYTES(                                                             \
        const uint8_t* cond, const T* on_true, const T* on_false, T* out, uint64_t n, TernaryBroadcastSpec s) {  \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        if (i < n) {                                                                                             \
            uint64_t o0, o1, o2;                                                                                 \
            decode_bcast3(i, s, o0, o1, o2);                                                                     \
            out[i] = (cond[o0] != 0) ? on_true[o1] : on_false[o2];                                               \
        }                                                                                                        \
    }

DEFINE_WHERE_KERNELS(1, uint8_t)
DEFINE_WHERE_KERNELS(2, uint16_t)
DEFINE_WHERE_KERNELS(4, uint32_t)
DEFINE_WHERE_KERNELS(8, uint64_t)
DEFINE_WHERE_KERNELS(16, double2)

// --- Clamp(minVal, x, maxVal) ---
template <typename T>
__device__ __forceinline__ T clamp_ordered(T lo, T x, T hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}
__device__ __forceinline__ float clamp_f32(float lo, float x, float hi) {
    if (isnan(lo) || isnan(x) || isnan(hi)) return NAN;
    return x < lo ? lo : (x > hi ? hi : x);
}
__device__ __forceinline__ double clamp_f64(double lo, double x, double hi) {
    if (isnan(lo) || isnan(x) || isnan(hi)) return static_cast<double>(NAN);
    return x < lo ? lo : (x > hi ? hi : x);
}
__device__ __forceinline__ uint16_t clamp_f16(uint16_t lo, uint16_t x, uint16_t hi) {
    return f32_to_f16(clamp_f32(f16_to_f32(lo), f16_to_f32(x), f16_to_f32(hi)));
}
__device__ __forceinline__ uint16_t clamp_bf16(uint16_t lo, uint16_t x, uint16_t hi) {
    return f32_to_bf16(clamp_f32(bf16_to_f32(lo), bf16_to_f32(x), bf16_to_f32(hi)));
}

#define DEFINE_CLAMP_KERNELS(SUFFIX, T, FN)                                                                      \
    extern "C" __global__ void clamp_##SUFFIX(                                                                   \
        const T* lo, const T* x, const T* hi, T* out, uint64_t n) {                                              \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        if (i < n) out[i] = FN(lo[i], x[i], hi[i]);                                                              \
    }                                                                                                            \
    extern "C" __global__ void clamp_bcast_##SUFFIX(                                                             \
        const T* lo, const T* x, const T* hi, T* out, uint64_t n, TernaryBroadcastSpec s) {                      \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        if (i < n) {                                                                                             \
            uint64_t o0, o1, o2;                                                                                 \
            decode_bcast3(i, s, o0, o1, o2);                                                                     \
            out[i] = FN(lo[o0], x[o1], hi[o2]);                                                                  \
        }                                                                                                        \
    }

DEFINE_CLAMP_KERNELS(f32, float, clamp_f32)
DEFINE_CLAMP_KERNELS(f64, double, clamp_f64)
DEFINE_CLAMP_KERNELS(f16, uint16_t, clamp_f16)
DEFINE_CLAMP_KERNELS(bf16, uint16_t, clamp_bf16)
DEFINE_CLAMP_KERNELS(i8, int8_t, clamp_ordered<int8_t>)
DEFINE_CLAMP_KERNELS(i16, int16_t, clamp_ordered<int16_t>)
DEFINE_CLAMP_KERNELS(i32, int32_t, clamp_ordered<int32_t>)
DEFINE_CLAMP_KERNELS(i64, int64_t, clamp_ordered<int64_t>)
DEFINE_CLAMP_KERNELS(u8, uint8_t, clamp_ordered<uint8_t>)
DEFINE_CLAMP_KERNELS(u16, uint16_t, clamp_ordered<uint16_t>)
DEFINE_CLAMP_KERNELS(u32, uint32_t, clamp_ordered<uint32_t>)
DEFINE_CLAMP_KERNELS(u64, uint64_t, clamp_ordered<uint64_t>)
