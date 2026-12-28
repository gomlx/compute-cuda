// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Core transformer fused kernels for GoMLX CUDA backend:
// - FusedActivation / FusedActivationVJP (including SwiGLU)
// - FusedDense bias+activation epilogue and dBias row-reduction
// - FusedAttentionQKVProjection split+bias epilogue
// - FusedSoftmax (arbitrary axis, FP32/FP64 accumulation)
// - FusedLayerNorm / FusedLayerNormVJP (trailing contiguous rows, FP32/FP64 accumulation)
// - FusedScaledDotProductAttention (FlashAttention-style online-softmax, BHSD/BSHD, GQA, masks, bias, seqlens)
// - FusedTopK (all 12 sortable dtypes, lower-index tie-breaking)

#include "common.cuh"
#include "conv_epilogue.cuh"

// ActivationType enum values matching compute.ActivationType in github.com/gomlx/compute/ops_fused.go.
#define ACT_NONE             0U
#define ACT_RELU             1U
#define ACT_SIGMOID          2U
#define ACT_HARD_SIGMOID     3U
#define ACT_LEAKY_RELU       4U
#define ACT_SELU             5U
#define ACT_SILU             6U
#define ACT_HARD_SWISH       7U
#define ACT_TANH             8U
#define ACT_GELU             9U
#define ACT_GELU_APPROX      10U
#define ACT_SWIGLU           11U
#define ACT_SOFTPLUS         12U
#define ACT_RELU2            13U

#define SELU_ALPHA_F32       1.6732632423543772848170429916717f
#define SELU_SCALE_F32       1.0507009873554804934193349852946f
#define SELU_ALPHA_F64       1.6732632423543772848170429916717
#define SELU_SCALE_F64       1.0507009873554804934193349852946

#define SQRT_2_OVER_PI_F32   0.79788456080286535587989211986876f
#define SQRT_2_OVER_PI_F64   0.79788456080286535587989211986876
#define INV_SQRT_2_F32       0.70710678118654752440084436210485f
#define INV_SQRT_2_F64       0.70710678118654752440084436210485
#define INV_SQRT_2PI_F32     0.39894228040143267793994605993438f
#define INV_SQRT_2PI_F64     0.39894228040143267793994605993438

// ============================================================================
// Activation scalar math helpers
// ============================================================================

__device__ __forceinline__ float fast_tanhf(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float apply_act_f32(float x, uint32_t act) {
    switch (act) {
        case ACT_NONE:
            return x;
        case ACT_RELU:
            return x > 0.0f ? x : 0.0f;
        case ACT_SIGMOID:
            return 1.0f / (1.0f + expf(-x));
        case ACT_HARD_SIGMOID: {
            float v = 0.2f * x + 0.5f;
            return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        }
        case ACT_LEAKY_RELU:
            return x >= 0.0f ? x : 0.3f * x;
        case ACT_SELU:
            return x > 0.0f ? SELU_SCALE_F32 * x : SELU_SCALE_F32 * SELU_ALPHA_F32 * expm1f(x);
        case ACT_SILU:
            return x / (1.0f + expf(-x));
        case ACT_HARD_SWISH: {
            float v = (x + 3.0f) * (1.0f / 6.0f);
            float c = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
            return x * c;
        }
        case ACT_TANH:
            return fast_tanhf(x);
        case ACT_GELU:
            return 0.5f * x * (1.0f + erff(x * INV_SQRT_2_F32));
        case ACT_GELU_APPROX: {
            float inner = SQRT_2_OVER_PI_F32 * (x + 0.044715f * x * x * x);
            return 0.5f * x * (1.0f + fast_tanhf(inner));
        }
        case ACT_SOFTPLUS:
            return (x > 0.0f ? x : 0.0f) + log1pf(expf(-fabsf(x)));
        case ACT_RELU2: {
            float r = x > 0.0f ? x : 0.0f;
            return r * r;
        }
        default:
            return x;
    }
}

__device__ __forceinline__ double apply_act_f64(double x, uint32_t act) {
    switch (act) {
        case ACT_NONE:
            return x;
        case ACT_RELU:
            return x > 0.0 ? x : 0.0;
        case ACT_SIGMOID:
            return 1.0 / (1.0 + exp(-x));
        case ACT_HARD_SIGMOID: {
            double v = 0.2 * x + 0.5;
            return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
        }
        case ACT_LEAKY_RELU:
            return x >= 0.0 ? x : 0.3 * x;
        case ACT_SELU:
            return x > 0.0 ? SELU_SCALE_F64 * x : SELU_SCALE_F64 * SELU_ALPHA_F64 * expm1(x);
        case ACT_SILU:
            return x / (1.0 + exp(-x));
        case ACT_HARD_SWISH: {
            double v = (x + 3.0) / 6.0;
            double c = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
            return x * c;
        }
        case ACT_TANH:
            return tanh(x);
        case ACT_GELU:
            return 0.5 * x * (1.0 + erf(x * INV_SQRT_2_F64));
        case ACT_GELU_APPROX: {
            double inner = SQRT_2_OVER_PI_F64 * (x + 0.044715 * x * x * x);
            return 0.5 * x * (1.0 + tanh(inner));
        }
        case ACT_SOFTPLUS:
            return (x > 0.0 ? x : 0.0) + log1p(exp(-fabs(x)));
        case ACT_RELU2: {
            double r = x > 0.0 ? x : 0.0;
            return r * r;
        }
        default:
            return x;
    }
}

__device__ __forceinline__ float apply_act_vjp_f32(float v, float dy, uint32_t act, uint32_t use_y) {
    if (use_y) {
        switch (act) {
            case ACT_NONE:
                return dy;
            case ACT_RELU:
                return v > 0.0f ? dy : 0.0f;
            case ACT_SIGMOID:
                return dy * v * (1.0f - v);
            case ACT_HARD_SIGMOID:
                return (v > 0.0f && v < 1.0f) ? (dy * 0.2f) : 0.0f;
            case ACT_LEAKY_RELU:
                return v >= 0.0f ? dy : (dy * 0.3f);
            case ACT_SELU:
                return v > 0.0f ? (dy * SELU_SCALE_F32) : (dy * (v + SELU_SCALE_F32 * SELU_ALPHA_F32));
            case ACT_TANH:
                return dy * (1.0f - v * v);
            case ACT_RELU2:
                return v > 0.0f ? (dy * 2.0f * sqrtf(v)) : 0.0f;
            default:
                return dy;
        }
    }
    switch (act) {
        case ACT_NONE:
            return dy;
        case ACT_RELU:
            return v > 0.0f ? dy : 0.0f;
        case ACT_SIGMOID: {
            float s = 1.0f / (1.0f + expf(-v));
            return dy * s * (1.0f - s);
        }
        case ACT_HARD_SIGMOID:
            return (v > -2.5f && v < 2.5f) ? (dy * 0.2f) : 0.0f;
        case ACT_LEAKY_RELU:
            return v >= 0.0f ? dy : (dy * 0.3f);
        case ACT_SELU:
            return v > 0.0f ? (dy * SELU_SCALE_F32) : (dy * SELU_SCALE_F32 * SELU_ALPHA_F32 * expf(v));
        case ACT_SILU: {
            float s = 1.0f / (1.0f + expf(-v));
            return dy * (s + v * s * (1.0f - s));
        }
        case ACT_HARD_SWISH:
            if (v <= -3.0f) return 0.0f;
            if (v >= 3.0f) return dy;
            return dy * (v * (1.0f / 3.0f) + 0.5f);
        case ACT_TANH: {
            float t = tanhf(v);
            return dy * (1.0f - t * t);
        }
        case ACT_GELU: {
            float cdf = 0.5f * (1.0f + erff(v * INV_SQRT_2_F32));
            float pdf = expf(-0.5f * v * v) * INV_SQRT_2PI_F32;
            return dy * (cdf + v * pdf);
        }
        case ACT_GELU_APPROX: {
            float u = SQRT_2_OVER_PI_F32 * (v + 0.044715f * v * v * v);
            float th = tanhf(u);
            float du = SQRT_2_OVER_PI_F32 * (1.0f + 3.0f * 0.044715f * v * v);
            return dy * (0.5f * (1.0f + th) + 0.5f * v * (1.0f - th * th) * du);
        }
        case ACT_SOFTPLUS:
            return dy / (1.0f + expf(-v));
        case ACT_RELU2:
            return v > 0.0f ? (dy * 2.0f * v) : 0.0f;
        default:
            return dy;
    }
}

__device__ __forceinline__ double apply_act_vjp_f64(double v, double dy, uint32_t act, uint32_t use_y) {
    if (use_y) {
        switch (act) {
            case ACT_NONE:
                return dy;
            case ACT_RELU:
                return v > 0.0 ? dy : 0.0;
            case ACT_SIGMOID:
                return dy * v * (1.0 - v);
            case ACT_HARD_SIGMOID:
                return (v > 0.0 && v < 1.0) ? (dy * 0.2) : 0.0;
            case ACT_LEAKY_RELU:
                return v >= 0.0 ? dy : (dy * 0.3);
            case ACT_SELU:
                return v > 0.0 ? (dy * SELU_SCALE_F64) : (dy * (v + SELU_SCALE_F64 * SELU_ALPHA_F64));
            case ACT_TANH:
                return dy * (1.0 - v * v);
            case ACT_RELU2:
                return v > 0.0 ? (dy * 2.0 * sqrt(v)) : 0.0;
            default:
                return dy;
        }
    }
    switch (act) {
        case ACT_NONE:
            return dy;
        case ACT_RELU:
            return v > 0.0 ? dy : 0.0;
        case ACT_SIGMOID: {
            double s = 1.0 / (1.0 + exp(-v));
            return dy * s * (1.0 - s);
        }
        case ACT_HARD_SIGMOID:
            return (v > -2.5 && v < 2.5) ? (dy * 0.2) : 0.0;
        case ACT_LEAKY_RELU:
            return v >= 0.0 ? dy : (dy * 0.3);
        case ACT_SELU:
            return v > 0.0 ? (dy * SELU_SCALE_F64) : (dy * SELU_SCALE_F64 * SELU_ALPHA_F64 * exp(v));
        case ACT_SILU: {
            double s = 1.0 / (1.0 + exp(-v));
            return dy * (s + v * s * (1.0 - s));
        }
        case ACT_HARD_SWISH:
            if (v <= -3.0) return 0.0;
            if (v >= 3.0) return dy;
            return dy * (v / 3.0 + 0.5);
        case ACT_TANH: {
            double t = tanh(v);
            return dy * (1.0 - t * t);
        }
        case ACT_GELU: {
            double cdf = 0.5 * (1.0 + erf(v * INV_SQRT_2_F64));
            double pdf = exp(-0.5 * v * v) * INV_SQRT_2PI_F64;
            return dy * (cdf + v * pdf);
        }
        case ACT_GELU_APPROX: {
            double u = SQRT_2_OVER_PI_F64 * (v + 0.044715 * v * v * v);
            double th = tanh(u);
            double du = SQRT_2_OVER_PI_F64 * (1.0 + 3.0 * 0.044715 * v * v);
            return dy * (0.5 * (1.0 + th) + 0.5 * v * (1.0 - th * th) * du);
        }
        case ACT_SOFTPLUS:
            return dy / (1.0 + exp(-v));
        case ACT_RELU2:
            return v > 0.0 ? (dy * 2.0 * v) : 0.0;
        default:
            return dy;
    }
}

// Typed load/store helpers for float types.
template <typename T>
__device__ __forceinline__ float load_as_f32(const T* p, uint64_t i);
template <>
__device__ __forceinline__ float load_as_f32<float>(const float* p, uint64_t i) { return p[i]; }
template <>
__device__ __forceinline__ float load_as_f32<double>(const double* p, uint64_t i) { return static_cast<float>(p[i]); }

// Tag types for Float16 and BFloat16 storage (both uint16_t in memory).
struct F16Tag {};
struct BF16Tag {};

template <typename Tag>
struct HalfIO;

template <>
struct HalfIO<F16Tag> {
    __device__ __forceinline__ static float load(const uint16_t* p, uint64_t i) { return f16_to_f32(p[i]); }
    __device__ __forceinline__ static void store(uint16_t* p, uint64_t i, float v) { p[i] = f32_to_f16(v); }
};

template <>
struct HalfIO<BF16Tag> {
    __device__ __forceinline__ static float load(const uint16_t* p, uint64_t i) { return bf16_to_f32(p[i]); }
    __device__ __forceinline__ static void store(uint16_t* p, uint64_t i, float v) { p[i] = f32_to_bf16(v); }
};

// ============================================================================
// 1. FusedActivation, FusedActivationVJP, SwiGLU, SwiGLUVJP
// ============================================================================

extern "C" __global__ void fused_act_f32(const float* x, float* out, uint64_t n, uint32_t act) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = apply_act_f32(x[idx], act);
}

extern "C" __global__ void fused_act_f64(const double* x, double* out, uint64_t n, uint32_t act) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = apply_act_f64(x[idx], act);
}

extern "C" __global__ void fused_act_f16(const uint16_t* x, uint16_t* out, uint64_t n, uint32_t act) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = f32_to_f16(apply_act_f32(f16_to_f32(x[idx]), act));
}

extern "C" __global__ void fused_act_bf16(const uint16_t* x, uint16_t* out, uint64_t n, uint32_t act) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = f32_to_bf16(apply_act_f32(bf16_to_f32(x[idx]), act));
}

// Helper to apply activation (and optional * up) across N floats with the switch hoisted outside the loop.
template <int N, bool WithUp>
__device__ __forceinline__ void apply_act_vec_f32(float v[N], const float u[N], uint32_t act) {
    switch (act) {
        case ACT_GELU_APPROX:
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                float x = v[k];
                float inner = SQRT_2_OVER_PI_F32 * (x + 0.044715f * x * x * x);
                float a = 0.5f * x * (1.0f + fast_tanhf(inner));
                v[k] = WithUp ? (a * u[k]) : a;
            }
            return;
        case ACT_SILU:
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                float x = v[k];
                float a = x / (1.0f + expf(-x));
                v[k] = WithUp ? (a * u[k]) : a;
            }
            return;
        case ACT_GELU:
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                float x = v[k];
                float a = 0.5f * x * (1.0f + erff(x * INV_SQRT_2_F32));
                v[k] = WithUp ? (a * u[k]) : a;
            }
            return;
        case ACT_RELU:
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                float a = v[k] > 0.0f ? v[k] : 0.0f;
                v[k] = WithUp ? (a * u[k]) : a;
            }
            return;
        case ACT_SOFTPLUS:
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                float x = v[k];
                float a = (x > 0.0f ? x : 0.0f) + log1pf(expf(-fabsf(x)));
                v[k] = WithUp ? (a * u[k]) : a;
            }
            return;
        case ACT_RELU2:
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                float r = v[k] > 0.0f ? v[k] : 0.0f;
                float a = r * r;
                v[k] = WithUp ? (a * u[k]) : a;
            }
            return;
        default:
            for (int k = 0; k < N; ++k) {
                float a = apply_act_f32(v[k], act);
                v[k] = WithUp ? (a * u[k]) : a;
            }
            return;
    }
}

// 128-bit vectorized FusedActivation (4xF32, 8xF16, 8xBF16 per thread).
extern "C" __global__ void fused_act_vec_f32(const float4* x, float4* out, uint64_t n_vecs, uint32_t act) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vecs) return;
    float4 v = x[idx];
    float vals[4] = {v.x, v.y, v.z, v.w};
    float dummy[4] = {};
    apply_act_vec_f32<4, false>(vals, dummy, act);
    out[idx] = make_float4(vals[0], vals[1], vals[2], vals[3]);
}

extern "C" __global__ void fused_act_vec_f16(const uint4* x, uint4* out, uint64_t n_vecs, uint32_t act) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vecs) return;
    float vals[8];
    float dummy[8] = {};
    unpack_f16x8(x[idx], vals);
    apply_act_vec_f32<8, false>(vals, dummy, act);
    out[idx] = pack_f16x8(vals);
}

extern "C" __global__ void fused_act_vec_bf16(const uint4* x, uint4* out, uint64_t n_vecs, uint32_t act) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vecs) return;
    float vals[8];
    float dummy[8] = {};
    unpack_bf16x8(x[idx], vals);
    apply_act_vec_f32<8, false>(vals, dummy, act);
    out[idx] = pack_bf16x8(vals);
}

// Fused gated activation: out = apply_act(gate, act) * up (e.g., GeGLU / SiGLU).
extern "C" __global__ void fused_act_mul_f32(const float* gate, const float* up, float* out, uint64_t n, uint32_t act) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = apply_act_f32(gate[idx], act) * up[idx];
}

extern "C" __global__ void fused_act_mul_f64(const double* gate, const double* up, double* out, uint64_t n, uint32_t act) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = apply_act_f64(gate[idx], act) * up[idx];
}

extern "C" __global__ void fused_act_mul_f16(const uint16_t* gate, const uint16_t* up, uint16_t* out, uint64_t n, uint32_t act) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = f32_to_f16(apply_act_f32(f16_to_f32(gate[idx]), act) * f16_to_f32(up[idx]));
}

extern "C" __global__ void fused_act_mul_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out, uint64_t n, uint32_t act) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = f32_to_bf16(apply_act_f32(bf16_to_f32(gate[idx]), act) * bf16_to_f32(up[idx]));
}

// Write a 128-bit vector ov[0..VEC-1] directly into 16-byte aligned SoA Q8_1
// (q8_qs[K], q8_ds[K/32]) using sub-warp shuffles (8 lanes for F32 VEC=4, 4 lanes for F16/BF16 VEC=8).
// Requires normSize % 32 == 0 and outer == 1.
template <int Mode>
__device__ __forceinline__ void ln_store_q8_soa_vec(
    const float* ov, uint64_t c, int lane,
    uint32_t* q8_qs, float2* q8_ds
) {
    constexpr int VEC = (Mode == 0) ? 4 : 8;
    const uint32_t mask = __activemask();
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < VEC; ++k) {
        float av = fabsf(ov[k]);
        if (av > amax) amax = av;
    }
    if constexpr (Mode == 0) {
        float o4 = __shfl_xor_sync(mask, amax, 4);
        if (o4 > amax) amax = o4;
    }
    float o2 = __shfl_xor_sync(mask, amax, 2);
    if (o2 > amax) amax = o2;
    float o1 = __shfl_xor_sync(mask, amax, 1);
    if (o1 > amax) amax = o1;

    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int32_t qv[VEC];
    int32_t sum_q = 0;
    #pragma unroll
    for (int k = 0; k < VEC; ++k) {
        int32_t q = __float2int_rn(ov[k] * inv_d);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        qv[k] = q;
        sum_q += q;
    }
    uint32_t p0 = (static_cast<uint32_t>(qv[0]) & 0xFFU) |
                  ((static_cast<uint32_t>(qv[1]) & 0xFFU) << 8) |
                  ((static_cast<uint32_t>(qv[2]) & 0xFFU) << 16) |
                  ((static_cast<uint32_t>(qv[3]) & 0xFFU) << 24);
    if constexpr (Mode == 0) {
        q8_qs[c] = p0;
        sum_q += __shfl_xor_sync(mask, sum_q, 4);
        sum_q += __shfl_xor_sync(mask, sum_q, 2);
        sum_q += __shfl_xor_sync(mask, sum_q, 1);
        if ((lane & 7) == 0) {
            q8_ds[c >> 3] = make_float2(d, d * static_cast<float>(sum_q));
        }
    } else {
        uint32_t p1 = (static_cast<uint32_t>(qv[4]) & 0xFFU) |
                      ((static_cast<uint32_t>(qv[5]) & 0xFFU) << 8) |
                      ((static_cast<uint32_t>(qv[6]) & 0xFFU) << 16) |
                      ((static_cast<uint32_t>(qv[7]) & 0xFFU) << 24);
        reinterpret_cast<uint2*>(q8_qs)[c] = make_uint2(p0, p1);
        sum_q += __shfl_xor_sync(mask, sum_q, 2);
        sum_q += __shfl_xor_sync(mask, sum_q, 1);
        if ((lane & 3) == 0) {
            q8_ds[c >> 2] = make_float2(d, d * static_cast<float>(sum_q));
        }
    }
}

// Warp-local SoA Q8_K superblock store (256 elements = 32 lanes x 8 elems/lane).
// Produces the exact same layout as quant_x_to_q8_k_soa:
//   q8_qs:    [M * K] int8 (written as uint2 = 8 bytes per lane)
//   q8_d:     [M * (K/256)] float
//   q8_bsums: [M * (K/256)] uint4 (8 x int16 sub-block sums of 32 consecutive int8s)
__device__ __forceinline__ void ln_store_q8k_soa_vec8(
    const float* ov, uint64_t fc8, int lane,
    uint32_t* q8_qs, float* q8_d, uint32_t* q8_bsums
) {
    const uint32_t mask = 0xFFFFFFFFU;
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float av = fabsf(ov[k]);
        if (av > amax) amax = av;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_xor_sync(mask, amax, off);
        if (other > amax) amax = other;
    }
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int32_t qv[8];
    int32_t s = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int32_t q = __float2int_rn(ov[k] * inv_d);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        qv[k] = q;
        s += q;
    }
    uint32_t p0 = (static_cast<uint32_t>(qv[0]) & 0xFFU) |
                  ((static_cast<uint32_t>(qv[1]) & 0xFFU) << 8) |
                  ((static_cast<uint32_t>(qv[2]) & 0xFFU) << 16) |
                  ((static_cast<uint32_t>(qv[3]) & 0xFFU) << 24);
    uint32_t p1 = (static_cast<uint32_t>(qv[4]) & 0xFFU) |
                  ((static_cast<uint32_t>(qv[5]) & 0xFFU) << 8) |
                  ((static_cast<uint32_t>(qv[6]) & 0xFFU) << 16) |
                  ((static_cast<uint32_t>(qv[7]) & 0xFFU) << 24);
    reinterpret_cast<uint2*>(q8_qs)[fc8] = make_uint2(p0, p1);

    // 4 consecutive lanes (32 elements) form one Q8_K sub-block sum.
    s += __shfl_xor_sync(mask, s, 2);
    s += __shfl_xor_sync(mask, s, 1);
    int32_t s_pair = __shfl_down_sync(mask, s, 4);
    uint64_t sb = fc8 >> 5;
    if ((lane & 7) == 0) {
        uint32_t packed16 = (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(s)))) |
                            (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(s_pair))) << 16);
        q8_bsums[sb * 4ULL + static_cast<uint64_t>(lane >> 3)] = packed16;
    }
    if (lane == 0) {
        q8_d[sb] = d;
    }
}

extern "C" __global__ void fused_act_mul_vec_f32(const float4* gate, const float4* up, float4* out, uint64_t n_vecs, uint32_t act) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vecs) return;
    float4 g = gate[idx];
    float4 u = up[idx];
    float gv[4] = {g.x, g.y, g.z, g.w};
    float uv[4] = {u.x, u.y, u.z, u.w};
    apply_act_vec_f32<4, true>(gv, uv, act);
    out[idx] = make_float4(gv[0], gv[1], gv[2], gv[3]);
}

extern "C" __global__ void fused_act_mul_vec_f16(const uint4* gate, const uint4* up, uint4* out, uint64_t n_vecs, uint32_t act) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vecs) return;
    float gv[8], uv[8];
    unpack_f16x8(gate[idx], gv);
    unpack_f16x8(up[idx], uv);
    apply_act_vec_f32<8, true>(gv, uv, act);
    out[idx] = pack_f16x8(gv);
}

extern "C" __global__ void fused_act_mul_vec_bf16(const uint4* gate, const uint4* up, uint4* out, uint64_t n_vecs, uint32_t act) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vecs) return;
    float gv[8], uv[8];
    unpack_bf16x8(gate[idx], gv);
    unpack_bf16x8(up[idx], uv);
    apply_act_vec_f32<8, true>(gv, uv, act);
    out[idx] = pack_bf16x8(gv);
}

extern "C" __global__ void fused_act_mul_vec_q8_f32(
    const float4* gate, const float4* up, float4* out,
    uint32_t* q8_qs, float2* q8_ds, uint64_t n_vecs, uint32_t act
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vecs) return;
    float4 g = gate[idx];
    float4 u = up[idx];
    float gv[4] = {g.x, g.y, g.z, g.w};
    float uv[4] = {u.x, u.y, u.z, u.w};
    apply_act_vec_f32<4, true>(gv, uv, act);
    out[idx] = make_float4(gv[0], gv[1], gv[2], gv[3]);
    ln_store_q8_soa_vec<0>(gv, idx, threadIdx.x & 31, q8_qs, q8_ds);
}

extern "C" __global__ void fused_act_mul_vec_q8_f16(
    const uint4* gate, const uint4* up, uint4* out,
    uint32_t* q8_qs, float2* q8_ds, uint64_t n_vecs, uint32_t act
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vecs) return;
    float gv[8], uv[8];
    unpack_f16x8(gate[idx], gv);
    unpack_f16x8(up[idx], uv);
    apply_act_vec_f32<8, true>(gv, uv, act);
    out[idx] = pack_f16x8(gv);
    ln_store_q8_soa_vec<1>(gv, idx, threadIdx.x & 31, q8_qs, q8_ds);
}

extern "C" __global__ void fused_act_mul_vec_q8_bf16(
    const uint4* gate, const uint4* up, uint4* out,
    uint32_t* q8_qs, float2* q8_ds, uint64_t n_vecs, uint32_t act
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vecs) return;
    float gv[8], uv[8];
    unpack_bf16x8(gate[idx], gv);
    unpack_bf16x8(up[idx], uv);
    apply_act_vec_f32<8, true>(gv, uv, act);
    out[idx] = pack_bf16x8(gv);
    ln_store_q8_soa_vec<2>(gv, idx, threadIdx.x & 31, q8_qs, q8_ds);
}

extern "C" __global__ void fused_act_mul_vec_q8k_f32(
    const float4* gate, const float4* up, float4* out,
    uint32_t* q8_qs, float* q8_d, uint32_t* q8_bsums, uint64_t n_vecs8, uint32_t act
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vecs8) return;
    uint64_t idx0 = idx * 2ULL;
    float4 g0 = gate[idx0], g1 = gate[idx0 + 1ULL];
    float4 u0 = up[idx0],   u1 = up[idx0 + 1ULL];
    float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    float uv[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    apply_act_vec_f32<8, true>(gv, uv, act);
    out[idx0]        = make_float4(gv[0], gv[1], gv[2], gv[3]);
    out[idx0 + 1ULL] = make_float4(gv[4], gv[5], gv[6], gv[7]);
    ln_store_q8k_soa_vec8(gv, idx, threadIdx.x & 31, q8_qs, q8_d, q8_bsums);
}

extern "C" __global__ void fused_act_mul_vec_q8k_f16(
    const uint4* gate, const uint4* up, uint4* out,
    uint32_t* q8_qs, float* q8_d, uint32_t* q8_bsums, uint64_t n_vecs8, uint32_t act
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vecs8) return;
    float gv[8], uv[8];
    unpack_f16x8(gate[idx], gv);
    unpack_f16x8(up[idx], uv);
    apply_act_vec_f32<8, true>(gv, uv, act);
    out[idx] = pack_f16x8(gv);
    ln_store_q8k_soa_vec8(gv, idx, threadIdx.x & 31, q8_qs, q8_d, q8_bsums);
}

extern "C" __global__ void fused_act_mul_vec_q8k_bf16(
    const uint4* gate, const uint4* up, uint4* out,
    uint32_t* q8_qs, float* q8_d, uint32_t* q8_bsums, uint64_t n_vecs8, uint32_t act
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vecs8) return;
    float gv[8], uv[8];
    unpack_bf16x8(gate[idx], gv);
    unpack_bf16x8(up[idx], uv);
    apply_act_vec_f32<8, true>(gv, uv, act);
    out[idx] = pack_bf16x8(gv);
    ln_store_q8k_soa_vec8(gv, idx, threadIdx.x & 31, q8_qs, q8_d, q8_bsums);
}

extern "C" __global__ void fused_swiglu_f32(const float* x, float* out, uint64_t num_rows, uint64_t half_dim) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = num_rows * half_dim;
    if (idx >= total) return;
    uint64_t row = idx / half_dim;
    uint64_t col = idx % half_dim;
    uint64_t base = row * (half_dim * 2ULL);
    float g = x[base + col];
    float v = x[base + half_dim + col];
    out[idx] = (g / (1.0f + expf(-g))) * v;
}

extern "C" __global__ void fused_swiglu_f64(const double* x, double* out, uint64_t num_rows, uint64_t half_dim) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = num_rows * half_dim;
    if (idx >= total) return;
    uint64_t row = idx / half_dim;
    uint64_t col = idx % half_dim;
    uint64_t base = row * (half_dim * 2ULL);
    double g = x[base + col];
    double v = x[base + half_dim + col];
    out[idx] = (g / (1.0 + exp(-g))) * v;
}

extern "C" __global__ void fused_swiglu_f16(const uint16_t* x, uint16_t* out, uint64_t num_rows, uint64_t half_dim) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = num_rows * half_dim;
    if (idx >= total) return;
    uint64_t row = idx / half_dim;
    uint64_t col = idx % half_dim;
    uint64_t base = row * (half_dim * 2ULL);
    float g = f16_to_f32(x[base + col]);
    float v = f16_to_f32(x[base + half_dim + col]);
    out[idx] = f32_to_f16((g / (1.0f + expf(-g))) * v);
}

extern "C" __global__ void fused_swiglu_bf16(const uint16_t* x, uint16_t* out, uint64_t num_rows, uint64_t half_dim) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = num_rows * half_dim;
    if (idx >= total) return;
    uint64_t row = idx / half_dim;
    uint64_t col = idx % half_dim;
    uint64_t base = row * (half_dim * 2ULL);
    float g = bf16_to_f32(x[base + col]);
    float v = bf16_to_f32(x[base + half_dim + col]);
    out[idx] = f32_to_bf16((g / (1.0f + expf(-g))) * v);
}

extern "C" __global__ void fused_act_vjp_f32(const float* v, const float* dy, float* dx, uint64_t n, uint32_t act, uint32_t use_y) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dx[idx] = apply_act_vjp_f32(v[idx], dy[idx], act, use_y);
}

extern "C" __global__ void fused_act_vjp_f64(const double* v, const double* dy, double* dx, uint64_t n, uint32_t act, uint32_t use_y) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dx[idx] = apply_act_vjp_f64(v[idx], dy[idx], act, use_y);
}

extern "C" __global__ void fused_act_vjp_f16(const uint16_t* v, const uint16_t* dy, uint16_t* dx, uint64_t n, uint32_t act, uint32_t use_y) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dx[idx] = f32_to_f16(apply_act_vjp_f32(f16_to_f32(v[idx]), f16_to_f32(dy[idx]), act, use_y));
}

extern "C" __global__ void fused_act_vjp_bf16(const uint16_t* v, const uint16_t* dy, uint16_t* dx, uint64_t n, uint32_t act, uint32_t use_y) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dx[idx] = f32_to_bf16(apply_act_vjp_f32(bf16_to_f32(v[idx]), bf16_to_f32(dy[idx]), act, use_y));
}

// Parameterized Softplus (beta != 1.0): y = max(x, 0) + (1/beta) * log1p(exp(-|beta*x|)), VJP: dy / (1 + exp(-beta*x)).
__device__ __forceinline__ float softplus_beta_f32(float x, float beta, float inv_beta) {
    return (x > 0.0f ? x : 0.0f) + inv_beta * log1pf(expf(-fabsf(beta * x)));
}

extern "C" __global__ void fused_softplus_f32(const float* x, float* out, uint64_t n, float beta, float inv_beta) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = softplus_beta_f32(x[idx], beta, inv_beta);
}

extern "C" __global__ void fused_softplus_f64(const double* x, double* out, uint64_t n, double beta, double inv_beta) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        double v = x[idx];
        out[idx] = (v > 0.0 ? v : 0.0) + inv_beta * log1p(exp(-fabs(beta * v)));
    }
}

extern "C" __global__ void fused_softplus_f16(const uint16_t* x, uint16_t* out, uint64_t n, float beta, float inv_beta) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = f32_to_f16(softplus_beta_f32(f16_to_f32(x[idx]), beta, inv_beta));
}

extern "C" __global__ void fused_softplus_bf16(const uint16_t* x, uint16_t* out, uint64_t n, float beta, float inv_beta) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = f32_to_bf16(softplus_beta_f32(bf16_to_f32(x[idx]), beta, inv_beta));
}

extern "C" __global__ void fused_softplus_vec_f32(const float4* x, float4* out, uint64_t n_vecs, float beta, float inv_beta) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vecs) return;
    float4 v = x[idx];
    out[idx] = make_float4(
        softplus_beta_f32(v.x, beta, inv_beta),
        softplus_beta_f32(v.y, beta, inv_beta),
        softplus_beta_f32(v.z, beta, inv_beta),
        softplus_beta_f32(v.w, beta, inv_beta));
}

extern "C" __global__ void fused_softplus_vec_f16(const uint4* x, uint4* out, uint64_t n_vecs, float beta, float inv_beta) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vecs) return;
    float vals[8];
    unpack_f16x8(x[idx], vals);
    #pragma unroll
    for (int k = 0; k < 8; ++k) vals[k] = softplus_beta_f32(vals[k], beta, inv_beta);
    out[idx] = pack_f16x8(vals);
}

extern "C" __global__ void fused_softplus_vec_bf16(const uint4* x, uint4* out, uint64_t n_vecs, float beta, float inv_beta) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vecs) return;
    float vals[8];
    unpack_bf16x8(x[idx], vals);
    #pragma unroll
    for (int k = 0; k < 8; ++k) vals[k] = softplus_beta_f32(vals[k], beta, inv_beta);
    out[idx] = pack_bf16x8(vals);
}

extern "C" __global__ void fused_softplus_vjp_f32(const float* x, const float* dy, float* dx, uint64_t n, float beta) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dx[idx] = dy[idx] / (1.0f + expf(-(beta * x[idx])));
}

extern "C" __global__ void fused_softplus_vjp_f64(const double* x, const double* dy, double* dx, uint64_t n, double beta) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dx[idx] = dy[idx] / (1.0 + exp(-(beta * x[idx])));
}

extern "C" __global__ void fused_softplus_vjp_f16(const uint16_t* x, const uint16_t* dy, uint16_t* dx, uint64_t n, float beta) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dx[idx] = f32_to_f16(f16_to_f32(dy[idx]) / (1.0f + expf(-(beta * f16_to_f32(x[idx])))));
}

extern "C" __global__ void fused_softplus_vjp_bf16(const uint16_t* x, const uint16_t* dy, uint16_t* dx, uint64_t n, float beta) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dx[idx] = f32_to_bf16(bf16_to_f32(dy[idx]) / (1.0f + expf(-(beta * bf16_to_f32(x[idx])))));
}

extern "C" __global__ void fused_swiglu_vjp_f32(const float* x, const float* dy, float* dx, uint64_t num_rows, uint64_t half_dim) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = num_rows * half_dim;
    if (idx >= total) return;
    uint64_t row = idx / half_dim;
    uint64_t col = idx % half_dim;
    uint64_t base = row * (half_dim * 2ULL);
    float g = x[base + col];
    float v = x[base + half_dim + col];
    float dout = dy[idx];
    float s = 1.0f / (1.0f + expf(-g));
    float sw = g * s;
    float dsw = s + sw * (1.0f - s);
    dx[base + col] = dout * v * dsw;
    dx[base + half_dim + col] = dout * sw;
}

extern "C" __global__ void fused_swiglu_vjp_f64(const double* x, const double* dy, double* dx, uint64_t num_rows, uint64_t half_dim) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = num_rows * half_dim;
    if (idx >= total) return;
    uint64_t row = idx / half_dim;
    uint64_t col = idx % half_dim;
    uint64_t base = row * (half_dim * 2ULL);
    double g = x[base + col];
    double v = x[base + half_dim + col];
    double dout = dy[idx];
    double s = 1.0 / (1.0 + exp(-g));
    double sw = g * s;
    double dsw = s + sw * (1.0 - s);
    dx[base + col] = dout * v * dsw;
    dx[base + half_dim + col] = dout * sw;
}

extern "C" __global__ void fused_swiglu_vjp_f16(const uint16_t* x, const uint16_t* dy, uint16_t* dx, uint64_t num_rows, uint64_t half_dim) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = num_rows * half_dim;
    if (idx >= total) return;
    uint64_t row = idx / half_dim;
    uint64_t col = idx % half_dim;
    uint64_t base = row * (half_dim * 2ULL);
    float g = f16_to_f32(x[base + col]);
    float v = f16_to_f32(x[base + half_dim + col]);
    float dout = f16_to_f32(dy[idx]);
    float s = 1.0f / (1.0f + expf(-g));
    float sw = g * s;
    float dsw = s + sw * (1.0f - s);
    dx[base + col] = f32_to_f16(dout * v * dsw);
    dx[base + half_dim + col] = f32_to_f16(dout * sw);
}

extern "C" __global__ void fused_swiglu_vjp_bf16(const uint16_t* x, const uint16_t* dy, uint16_t* dx, uint64_t num_rows, uint64_t half_dim) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = num_rows * half_dim;
    if (idx >= total) return;
    uint64_t row = idx / half_dim;
    uint64_t col = idx % half_dim;
    uint64_t base = row * (half_dim * 2ULL);
    float g = bf16_to_f32(x[base + col]);
    float v = bf16_to_f32(x[base + half_dim + col]);
    float dout = bf16_to_f32(dy[idx]);
    float s = 1.0f / (1.0f + expf(-g));
    float sw = g * s;
    float dsw = s + sw * (1.0f - s);
    dx[base + col] = f32_to_bf16(dout * v * dsw);
    dx[base + half_dim + col] = f32_to_bf16(dout * sw);
}

// ============================================================================
// 2. FusedDense Bias+Activation Epilogue, dBias Reduction, QKV Split+Bias
// ============================================================================

__device__ __forceinline__ float apply_act_f32_param(float x, uint32_t act, float param) {
    if (act == ACT_LEAKY_RELU) {
        return x >= 0.0f ? x : param * x;
    }
    if (act == ACT_HARD_SIGMOID) {
        float alpha = (param != 0.0f) ? param : 0.2f;
        float v = alpha * x + 0.5f;
        return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    }
    return apply_act_f32(x, act);
}

__device__ __forceinline__ double apply_act_f64_param(double x, uint32_t act, double param) {
    if (act == ACT_LEAKY_RELU) {
        return x >= 0.0 ? x : param * x;
    }
    if (act == ACT_HARD_SIGMOID) {
        double alpha = (param != 0.0) ? param : 0.2;
        double v = alpha * x + 0.5;
        return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
    }
    return apply_act_f64(x, act);
}

extern "C" __global__ void fused_bias_act_f32(float* out, const float* bias, uint64_t M, uint64_t N, uint32_t has_bias, uint32_t act, float act_param) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = M * N;
    if (idx >= total) return;
    float v = out[idx];
    if (has_bias) v += bias[idx % N];
    out[idx] = apply_act_f32_param(v, act, act_param);
}

extern "C" __global__ void fused_bias_act_vec4_f32(float4* __restrict__ out, const float4* __restrict__ bias, uint32_t total_vec4, uint32_t n_vec4, uint32_t has_bias, uint32_t act, float act_param) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec4) return;
    float4 v = out[idx];
    if (has_bias) {
        float4 b = bias[idx % n_vec4];
        v.x += b.x;
        v.y += b.y;
        v.z += b.z;
        v.w += b.w;
    }
    if (act == 1U) { // ReLU fast path
        v.x = v.x > 0.0f ? v.x : 0.0f;
        v.y = v.y > 0.0f ? v.y : 0.0f;
        v.z = v.z > 0.0f ? v.z : 0.0f;
        v.w = v.w > 0.0f ? v.w : 0.0f;
    } else if (act == 4U) { // LeakyReLU fast path
        v.x = v.x >= 0.0f ? v.x : v.x * act_param;
        v.y = v.y >= 0.0f ? v.y : v.y * act_param;
        v.z = v.z >= 0.0f ? v.z : v.z * act_param;
        v.w = v.w >= 0.0f ? v.w : v.w * act_param;
    } else if (act != 0U) {
        v.x = apply_act_f32_param(v.x, act, act_param);
        v.y = apply_act_f32_param(v.y, act, act_param);
        v.z = apply_act_f32_param(v.z, act, act_param);
        v.w = apply_act_f32_param(v.w, act, act_param);
    }
    out[idx] = v;
}

extern "C" __global__ void fused_bias_act_res_vec4_f32(
    float4* __restrict__ out,
    const float4* __restrict__ bias,
    const float4* __restrict__ res,
    uint32_t total_vec4,
    uint32_t n_vec4,
    uint32_t has_bias,
    uint32_t act,
    float act_param) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec4) return;
    float4 v = out[idx];
    if (has_bias) {
        float4 b = bias[idx % n_vec4];
        v.x += b.x;
        v.y += b.y;
        v.z += b.z;
        v.w += b.w;
    }
    float4 r = res[idx];
    v.x += r.x;
    v.y += r.y;
    v.z += r.z;
    v.w += r.w;
    if (act == 1U) {
        v.x = v.x > 0.0f ? v.x : 0.0f;
        v.y = v.y > 0.0f ? v.y : 0.0f;
        v.z = v.z > 0.0f ? v.z : 0.0f;
        v.w = v.w > 0.0f ? v.w : 0.0f;
    } else if (act == 4U) {
        v.x = v.x >= 0.0f ? v.x : v.x * act_param;
        v.y = v.y >= 0.0f ? v.y : v.y * act_param;
        v.z = v.z >= 0.0f ? v.z : v.z * act_param;
        v.w = v.w >= 0.0f ? v.w : v.w * act_param;
    } else if (act != 0U) {
        v.x = apply_act_f32_param(v.x, act, act_param);
        v.y = apply_act_f32_param(v.y, act, act_param);
        v.z = apply_act_f32_param(v.z, act, act_param);
        v.w = apply_act_f32_param(v.w, act, act_param);
    }
    out[idx] = v;
}

#define DEFINE_FUSED_BIAS_ACT_RES(SUFFIX, T, ACC_T, PARAM_T, LOAD_EXPR, STORE_EXPR, ACT_FN) \
extern "C" __global__ void fused_bias_act_res_##SUFFIX( \
    T* __restrict__ out, const T* __restrict__ bias, const T* __restrict__ res, \
    uint64_t M, uint64_t N, uint32_t has_bias, uint32_t act, PARAM_T act_param) { \
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; \
    uint64_t total = M * N; \
    if (idx >= total) return; \
    ACC_T v = LOAD_EXPR(out[idx]); \
    if (has_bias) v += LOAD_EXPR(bias[idx % N]); \
    v += LOAD_EXPR(res[idx]); \
    out[idx] = STORE_EXPR(ACT_FN(v, act, static_cast<ACC_T>(act_param))); \
}

#define FBAR_ID(v) (v)
DEFINE_FUSED_BIAS_ACT_RES(f32,  float,    float,  float,  FBAR_ID,     FBAR_ID,     apply_act_f32_param)
DEFINE_FUSED_BIAS_ACT_RES(f64,  double,   double, double, FBAR_ID,     FBAR_ID,     apply_act_f64_param)
DEFINE_FUSED_BIAS_ACT_RES(f16,  uint16_t, float,  float,  f16_to_f32,  f32_to_f16,  apply_act_f32_param)
DEFINE_FUSED_BIAS_ACT_RES(bf16, uint16_t, float,  float,  bf16_to_f32, f32_to_bf16, apply_act_f32_param)

extern "C" __global__ void fused_bias_act_f64(double* out, const double* bias, uint64_t M, uint64_t N, uint32_t has_bias, uint32_t act, double act_param) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = M * N;
    if (idx >= total) return;
    double v = out[idx];
    if (has_bias) v += bias[idx % N];
    out[idx] = apply_act_f64_param(v, act, act_param);
}

extern "C" __global__ void fused_bias_act_f16(uint16_t* out, const uint16_t* bias, uint64_t M, uint64_t N, uint32_t has_bias, uint32_t act, float act_param) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = M * N;
    if (idx >= total) return;
    float v = f16_to_f32(out[idx]);
    if (has_bias) v += f16_to_f32(bias[idx % N]);
    out[idx] = f32_to_f16(apply_act_f32_param(v, act, act_param));
}

extern "C" __global__ void fused_bias_act_bf16(uint16_t* out, const uint16_t* bias, uint64_t M, uint64_t N, uint32_t has_bias, uint32_t act, float act_param) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = M * N;
    if (idx >= total) return;
    float v = bf16_to_f32(out[idx]);
    if (has_bias) v += bf16_to_f32(bias[idx % N]);
    out[idx] = f32_to_bf16(apply_act_f32_param(v, act, act_param));
}

template <bool IS_BF16, bool HAS_RES>
__device__ __forceinline__ uint32_t fba_proc_pair_half(
    uint32_t v_pair, uint32_t b_pair, uint32_t r_pair,
    uint32_t has_bias, uint32_t act, float act_param
) {
    float v0 = IS_BF16 ? bf16_to_f32(static_cast<uint16_t>(v_pair & 0xFFFFU)) : f16_to_f32(static_cast<uint16_t>(v_pair & 0xFFFFU));
    float v1 = IS_BF16 ? bf16_to_f32(static_cast<uint16_t>(v_pair >> 16)) : f16_to_f32(static_cast<uint16_t>(v_pair >> 16));
    if (has_bias) {
        v0 += IS_BF16 ? bf16_to_f32(static_cast<uint16_t>(b_pair & 0xFFFFU)) : f16_to_f32(static_cast<uint16_t>(b_pair & 0xFFFFU));
        v1 += IS_BF16 ? bf16_to_f32(static_cast<uint16_t>(b_pair >> 16)) : f16_to_f32(static_cast<uint16_t>(b_pair >> 16));
    }
    if (HAS_RES) {
        v0 += IS_BF16 ? bf16_to_f32(static_cast<uint16_t>(r_pair & 0xFFFFU)) : f16_to_f32(static_cast<uint16_t>(r_pair & 0xFFFFU));
        v1 += IS_BF16 ? bf16_to_f32(static_cast<uint16_t>(r_pair >> 16)) : f16_to_f32(static_cast<uint16_t>(r_pair >> 16));
    }
    if (act != 0U) {
        v0 = apply_act_f32_param(v0, act, act_param);
        v1 = apply_act_f32_param(v1, act, act_param);
    }
    uint32_t o0 = static_cast<uint32_t>(IS_BF16 ? f32_to_bf16(v0) : f32_to_f16(v0));
    uint32_t o1 = static_cast<uint32_t>(IS_BF16 ? f32_to_bf16(v1) : f32_to_f16(v1));
    return o0 | (o1 << 16);
}

template <bool IS_BF16, bool HAS_RES>
__device__ __forceinline__ void fused_bias_act_vec8_half_impl(
    uint4* __restrict__ out, const uint4* __restrict__ bias, const uint4* __restrict__ res,
    uint32_t total_vec8, uint32_t n_vec8, uint32_t has_bias, uint32_t act, float act_param
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec8) return;
    uint4 v = out[idx];
    uint4 b = has_bias ? bias[idx % n_vec8] : make_uint4(0U, 0U, 0U, 0U);
    uint4 r = HAS_RES ? res[idx] : make_uint4(0U, 0U, 0U, 0U);
    v.x = fba_proc_pair_half<IS_BF16, HAS_RES>(v.x, b.x, r.x, has_bias, act, act_param);
    v.y = fba_proc_pair_half<IS_BF16, HAS_RES>(v.y, b.y, r.y, has_bias, act, act_param);
    v.z = fba_proc_pair_half<IS_BF16, HAS_RES>(v.z, b.z, r.z, has_bias, act, act_param);
    v.w = fba_proc_pair_half<IS_BF16, HAS_RES>(v.w, b.w, r.w, has_bias, act, act_param);
    out[idx] = v;
}

extern "C" __global__ void fused_bias_act_vec8_f16(uint4* __restrict__ out, const uint4* __restrict__ bias, uint32_t total_vec8, uint32_t n_vec8, uint32_t has_bias, uint32_t act, float act_param) {
    fused_bias_act_vec8_half_impl<false, false>(out, bias, nullptr, total_vec8, n_vec8, has_bias, act, act_param);
}
extern "C" __global__ void fused_bias_act_vec8_bf16(uint4* __restrict__ out, const uint4* __restrict__ bias, uint32_t total_vec8, uint32_t n_vec8, uint32_t has_bias, uint32_t act, float act_param) {
    fused_bias_act_vec8_half_impl<true, false>(out, bias, nullptr, total_vec8, n_vec8, has_bias, act, act_param);
}
extern "C" __global__ void fused_bias_act_res_vec8_f16(uint4* __restrict__ out, const uint4* __restrict__ bias, const uint4* __restrict__ res, uint32_t total_vec8, uint32_t n_vec8, uint32_t has_bias, uint32_t act, float act_param) {
    fused_bias_act_vec8_half_impl<false, true>(out, bias, res, total_vec8, n_vec8, has_bias, act, act_param);
}
extern "C" __global__ void fused_bias_act_res_vec8_bf16(uint4* __restrict__ out, const uint4* __restrict__ bias, const uint4* __restrict__ res, uint32_t total_vec8, uint32_t n_vec8, uint32_t has_bias, uint32_t act, float act_param) {
    fused_bias_act_vec8_half_impl<true, true>(out, bias, res, total_vec8, n_vec8, has_bias, act, act_param);
}

// Channel-scale helper for folding LayerScale / per-output-channel Mul into Dense weights/biases:
//   scale_by_row == 0 ([K, N]): dst[r*cols + c] = src[r*cols + c] * scale[c]
//   scale_by_row == 1 ([N, K]): dst[r*cols + c] = src[r*cols + c] * scale[r]
#define DEFINE_FUSED_SCALE_COLS(SUFFIX, T, ACC_T, LOAD_EXPR, STORE_EXPR) \
extern "C" __global__ void fused_scale_cols_##SUFFIX( \
    const T* __restrict__ src, const T* __restrict__ scale, T* __restrict__ dst, \
    uint64_t rows, uint64_t cols, uint32_t scale_by_row) { \
    uint64_t total = rows * cols; \
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; \
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x; \
    for (; idx < total; idx += stride) { \
        uint64_t s_idx = scale_by_row ? (idx / cols) : (idx % cols); \
        ACC_T v = LOAD_EXPR(src[idx]) * LOAD_EXPR(scale[s_idx]); \
        dst[idx] = STORE_EXPR(v); \
    } \
}

DEFINE_FUSED_SCALE_COLS(f32,  float,    float,  FBAR_ID,     FBAR_ID)
DEFINE_FUSED_SCALE_COLS(f64,  double,   double, FBAR_ID,     FBAR_ID)
DEFINE_FUSED_SCALE_COLS(f16,  uint16_t, float,  f16_to_f32,  f32_to_f16)
DEFINE_FUSED_SCALE_COLS(bf16, uint16_t, float,  bf16_to_f32, f32_to_bf16)

// Fused trailing-channel scale + optional residual add epilogue:
//   out[m*N + n] = out[m*N + n] * scale[n] + (has_res ? res[m*N + n] : 0)
#define DEFINE_FUSED_SCALE_RES(SUFFIX, T, ACC_T, LOAD_EXPR, STORE_EXPR) \
extern "C" __global__ void fused_scale_res_##SUFFIX( \
    T* __restrict__ out, const T* __restrict__ scale, const T* __restrict__ res, \
    uint64_t M, uint64_t N, uint32_t has_res) { \
    uint64_t total = M * N; \
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; \
    if (idx >= total) return; \
    ACC_T v = LOAD_EXPR(out[idx]) * LOAD_EXPR(scale[idx % N]); \
    if (has_res) v += LOAD_EXPR(res[idx]); \
    out[idx] = STORE_EXPR(v); \
}

DEFINE_FUSED_SCALE_RES(f32,  float,    float,  FBAR_ID,     FBAR_ID)
DEFINE_FUSED_SCALE_RES(f64,  double,   double, FBAR_ID,     FBAR_ID)
DEFINE_FUSED_SCALE_RES(f16,  uint16_t, float,  f16_to_f32,  f32_to_f16)
DEFINE_FUSED_SCALE_RES(bf16, uint16_t, float,  bf16_to_f32, f32_to_bf16)

extern "C" __global__ void fused_scale_res_vec4_f32(
    float4* __restrict__ out,
    const float4* __restrict__ scale,
    const float4* __restrict__ res,
    uint32_t total_vec4,
    uint32_t n_vec4,
    uint32_t has_res) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec4) return;
    float4 v = out[idx];
    float4 s = scale[idx % n_vec4];
    v.x *= s.x; v.y *= s.y; v.z *= s.z; v.w *= s.w;
    if (has_res) {
        float4 r = res[idx];
        v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
    }
    out[idx] = v;
}

template <bool IS_BF16>
__device__ __forceinline__ uint32_t fsr_proc_pair_half(uint32_t v_pair, uint32_t s_pair, uint32_t r_pair, uint32_t has_res) {
    float v0 = IS_BF16 ? bf16_to_f32(static_cast<uint16_t>(v_pair & 0xFFFFU)) : f16_to_f32(static_cast<uint16_t>(v_pair & 0xFFFFU));
    float v1 = IS_BF16 ? bf16_to_f32(static_cast<uint16_t>(v_pair >> 16)) : f16_to_f32(static_cast<uint16_t>(v_pair >> 16));
    float s0 = IS_BF16 ? bf16_to_f32(static_cast<uint16_t>(s_pair & 0xFFFFU)) : f16_to_f32(static_cast<uint16_t>(s_pair & 0xFFFFU));
    float s1 = IS_BF16 ? bf16_to_f32(static_cast<uint16_t>(s_pair >> 16)) : f16_to_f32(static_cast<uint16_t>(s_pair >> 16));
    v0 *= s0;
    v1 *= s1;
    if (has_res) {
        v0 += IS_BF16 ? bf16_to_f32(static_cast<uint16_t>(r_pair & 0xFFFFU)) : f16_to_f32(static_cast<uint16_t>(r_pair & 0xFFFFU));
        v1 += IS_BF16 ? bf16_to_f32(static_cast<uint16_t>(r_pair >> 16)) : f16_to_f32(static_cast<uint16_t>(r_pair >> 16));
    }
    uint32_t o0 = static_cast<uint32_t>(IS_BF16 ? f32_to_bf16(v0) : f32_to_f16(v0));
    uint32_t o1 = static_cast<uint32_t>(IS_BF16 ? f32_to_bf16(v1) : f32_to_f16(v1));
    return o0 | (o1 << 16);
}

template <bool IS_BF16>
__device__ __forceinline__ void fused_scale_res_vec8_half_impl(
    uint4* __restrict__ out, const uint4* __restrict__ scale, const uint4* __restrict__ res,
    uint32_t total_vec8, uint32_t n_vec8, uint32_t has_res) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec8) return;
    uint4 v = out[idx];
    uint4 s = scale[idx % n_vec8];
    uint4 r = has_res ? res[idx] : make_uint4(0U, 0U, 0U, 0U);
    v.x = fsr_proc_pair_half<IS_BF16>(v.x, s.x, r.x, has_res);
    v.y = fsr_proc_pair_half<IS_BF16>(v.y, s.y, r.y, has_res);
    v.z = fsr_proc_pair_half<IS_BF16>(v.z, s.z, r.z, has_res);
    v.w = fsr_proc_pair_half<IS_BF16>(v.w, s.w, r.w, has_res);
    out[idx] = v;
}

extern "C" __global__ void fused_scale_res_vec8_f16(uint4* __restrict__ out, const uint4* __restrict__ scale, const uint4* __restrict__ res, uint32_t total_vec8, uint32_t n_vec8, uint32_t has_res) {
    fused_scale_res_vec8_half_impl<false>(out, scale, res, total_vec8, n_vec8, has_res);
}
extern "C" __global__ void fused_scale_res_vec8_bf16(uint4* __restrict__ out, const uint4* __restrict__ scale, const uint4* __restrict__ res, uint32_t total_vec8, uint32_t n_vec8, uint32_t has_res) {
    fused_scale_res_vec8_half_impl<true>(out, scale, res, total_vec8, n_vec8, has_res);
}

// ============================================================================
// 2b. NCHW & Clamp-Capable Convolution Epilogue Kernels
//     (Bias + Residual + Activation + Clamp)
// ============================================================================

// 128-bit vectorized NCHW Float32 epilogue: grid = (ceil(hw_vec4/blockDim.x), C, B).
// Zero integer div/mod per thread; bias[blockIdx.y] broadcast in uniform register.
extern "C" __global__ void fused_bias_act_nchw_vec4_f32(
    float4* __restrict__ out,
    const float* __restrict__ bias,
    const float4* __restrict__ res,
    const float* __restrict__ clamp_min,
    const float* __restrict__ clamp_max,
    uint32_t hw_vec4,
    uint32_t C,
    ConvEpilogueSpec ep
) {
    uint32_t x4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (x4 >= hw_vec4) return;
    uint32_t c = blockIdx.y;
    uint32_t b = blockIdx.z;
    uint64_t pos = (static_cast<uint64_t>(b) * C + c) * hw_vec4 + x4;
    float4 v = out[pos];
    if (ep.flags & CONV_EP_BIAS) {
        float bv = bias[c];
        v.x += bv; v.y += bv; v.z += bv; v.w += bv;
    }
    if (ep.flags & CONV_EP_RES) {
        float4 r = res[pos];
        v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
    }
    if (ep.act != 0U || (ep.flags & CONV_EP_CLAMP)) {
        float cmin = (ep.flags & CONV_EP_CLAMP) ? clamp_min[0] : 0.0f;
        float cmax = (ep.flags & CONV_EP_CLAMP) ? clamp_max[0] : 0.0f;
        v.x = conv_ep_act_clamp_f32(v.x, cmin, cmax, ep);
        v.y = conv_ep_act_clamp_f32(v.y, cmin, cmax, ep);
        v.z = conv_ep_act_clamp_f32(v.z, cmin, cmax, ep);
        v.w = conv_ep_act_clamp_f32(v.w, cmin, cmax, ep);
    }
    out[pos] = v;
}

template <bool IS_BF16>
__device__ __forceinline__ float nchw_ep_half_to_f32(uint16_t h) {
    return IS_BF16 ? bf16_to_f32(h) : f16_to_f32(h);
}

template <bool IS_BF16>
__device__ __forceinline__ uint16_t nchw_ep_f32_to_half(float v) {
    return IS_BF16 ? f32_to_bf16(v) : f32_to_f16(v);
}

template <bool IS_BF16>
__device__ __forceinline__ uint32_t nchw_ep_proc_pair(uint32_t packed, uint32_t res_packed, float bv, float cmin, float cmax, const ConvEpilogueSpec& ep) {
    float v0 = nchw_ep_half_to_f32<IS_BF16>(static_cast<uint16_t>(packed & 0xFFFFU));
    float v1 = nchw_ep_half_to_f32<IS_BF16>(static_cast<uint16_t>(packed >> 16));
    if (ep.flags & CONV_EP_BIAS) {
        v0 += bv;
        v1 += bv;
    }
    if (ep.flags & CONV_EP_RES) {
        v0 += nchw_ep_half_to_f32<IS_BF16>(static_cast<uint16_t>(res_packed & 0xFFFFU));
        v1 += nchw_ep_half_to_f32<IS_BF16>(static_cast<uint16_t>(res_packed >> 16));
    }
    if (ep.act != 0U || (ep.flags & CONV_EP_CLAMP)) {
        v0 = conv_ep_act_clamp_f32(v0, cmin, cmax, ep);
        v1 = conv_ep_act_clamp_f32(v1, cmin, cmax, ep);
    }
    uint32_t o0 = static_cast<uint32_t>(nchw_ep_f32_to_half<IS_BF16>(v0));
    uint32_t o1 = static_cast<uint32_t>(nchw_ep_f32_to_half<IS_BF16>(v1));
    return o0 | (o1 << 16);
}

template <bool IS_BF16>
__device__ __forceinline__ void fused_bias_act_nchw_vec8_half_impl(
    uint4* __restrict__ out,
    const uint16_t* __restrict__ bias,
    const uint4* __restrict__ res,
    const uint16_t* __restrict__ clamp_min,
    const uint16_t* __restrict__ clamp_max,
    uint32_t hw_vec8,
    uint32_t C,
    ConvEpilogueSpec ep
) {
    uint32_t x8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (x8 >= hw_vec8) return;
    uint32_t c = blockIdx.y;
    uint32_t b = blockIdx.z;
    uint64_t pos = (static_cast<uint64_t>(b) * C + c) * hw_vec8 + x8;
    float bv = (ep.flags & CONV_EP_BIAS) ? nchw_ep_half_to_f32<IS_BF16>(bias[c]) : 0.0f;
    float cmin = (ep.flags & CONV_EP_CLAMP) ? nchw_ep_half_to_f32<IS_BF16>(clamp_min[0]) : 0.0f;
    float cmax = (ep.flags & CONV_EP_CLAMP) ? nchw_ep_half_to_f32<IS_BF16>(clamp_max[0]) : 0.0f;
    uint4 v = out[pos];
    uint4 r = (ep.flags & CONV_EP_RES) ? res[pos] : make_uint4(0U, 0U, 0U, 0U);
    v.x = nchw_ep_proc_pair<IS_BF16>(v.x, r.x, bv, cmin, cmax, ep);
    v.y = nchw_ep_proc_pair<IS_BF16>(v.y, r.y, bv, cmin, cmax, ep);
    v.z = nchw_ep_proc_pair<IS_BF16>(v.z, r.z, bv, cmin, cmax, ep);
    v.w = nchw_ep_proc_pair<IS_BF16>(v.w, r.w, bv, cmin, cmax, ep);
    out[pos] = v;
}

extern "C" __global__ void fused_bias_act_nchw_vec8_f16(uint4* __restrict__ out, const uint16_t* __restrict__ bias, const uint4* __restrict__ res, const uint16_t* __restrict__ clamp_min, const uint16_t* __restrict__ clamp_max, uint32_t hw_vec8, uint32_t C, ConvEpilogueSpec ep) {
    fused_bias_act_nchw_vec8_half_impl<false>(out, bias, res, clamp_min, clamp_max, hw_vec8, C, ep);
}
extern "C" __global__ void fused_bias_act_nchw_vec8_bf16(uint4* __restrict__ out, const uint16_t* __restrict__ bias, const uint4* __restrict__ res, const uint16_t* __restrict__ clamp_min, const uint16_t* __restrict__ clamp_max, uint32_t hw_vec8, uint32_t C, ConvEpilogueSpec ep) {
    fused_bias_act_nchw_vec8_half_impl<true>(out, bias, res, clamp_min, clamp_max, hw_vec8, C, ep);
}

template <bool IS_BF16>
__device__ __forceinline__ void fused_bias_act_nchw_vec4_half_impl(
    uint2* __restrict__ out,
    const uint16_t* __restrict__ bias,
    const uint2* __restrict__ res,
    const uint16_t* __restrict__ clamp_min,
    const uint16_t* __restrict__ clamp_max,
    uint32_t hw_vec4,
    uint32_t C,
    ConvEpilogueSpec ep
) {
    uint32_t x4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (x4 >= hw_vec4) return;
    uint32_t c = blockIdx.y;
    uint32_t b = blockIdx.z;
    uint64_t pos = (static_cast<uint64_t>(b) * C + c) * hw_vec4 + x4;
    float bv = (ep.flags & CONV_EP_BIAS) ? nchw_ep_half_to_f32<IS_BF16>(bias[c]) : 0.0f;
    float cmin = (ep.flags & CONV_EP_CLAMP) ? nchw_ep_half_to_f32<IS_BF16>(clamp_min[0]) : 0.0f;
    float cmax = (ep.flags & CONV_EP_CLAMP) ? nchw_ep_half_to_f32<IS_BF16>(clamp_max[0]) : 0.0f;
    uint2 v = out[pos];
    uint2 r = (ep.flags & CONV_EP_RES) ? res[pos] : make_uint2(0U, 0U);
    v.x = nchw_ep_proc_pair<IS_BF16>(v.x, r.x, bv, cmin, cmax, ep);
    v.y = nchw_ep_proc_pair<IS_BF16>(v.y, r.y, bv, cmin, cmax, ep);
    out[pos] = v;
}

extern "C" __global__ void fused_bias_act_nchw_vec4_f16(uint2* __restrict__ out, const uint16_t* __restrict__ bias, const uint2* __restrict__ res, const uint16_t* __restrict__ clamp_min, const uint16_t* __restrict__ clamp_max, uint32_t hw_vec4, uint32_t C, ConvEpilogueSpec ep) {
    fused_bias_act_nchw_vec4_half_impl<false>(out, bias, res, clamp_min, clamp_max, hw_vec4, C, ep);
}
extern "C" __global__ void fused_bias_act_nchw_vec4_bf16(uint2* __restrict__ out, const uint16_t* __restrict__ bias, const uint2* __restrict__ res, const uint16_t* __restrict__ clamp_min, const uint16_t* __restrict__ clamp_max, uint32_t hw_vec4, uint32_t C, ConvEpilogueSpec ep) {
    fused_bias_act_nchw_vec4_half_impl<true>(out, bias, res, clamp_min, clamp_max, hw_vec4, C, ep);
}

#define DEFINE_FUSED_BIAS_ACT_NCHW(SUFFIX, T, ACC_T, LOAD_EXPR, STORE_EXPR, EP_FN) \
extern "C" __global__ void fused_bias_act_nchw_##SUFFIX( \
    T* __restrict__ out, const T* __restrict__ bias, const T* __restrict__ res, \
    const T* __restrict__ clamp_min, const T* __restrict__ clamp_max, \
    uint64_t total, uint64_t C, uint64_t HW, ConvEpilogueSpec ep) { \
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; \
    if (idx >= total) return; \
    ACC_T v = LOAD_EXPR(out[idx]); \
    if (ep.flags & CONV_EP_BIAS) { \
        uint64_t c = (HW == 1ULL) ? (idx % C) : ((idx / HW) % C); \
        v += LOAD_EXPR(bias[c]); \
    } \
    if (ep.flags & CONV_EP_RES) v += LOAD_EXPR(res[idx]); \
    ACC_T cmin = (ep.flags & CONV_EP_CLAMP) ? LOAD_EXPR(clamp_min[0]) : static_cast<ACC_T>(0); \
    ACC_T cmax = (ep.flags & CONV_EP_CLAMP) ? LOAD_EXPR(clamp_max[0]) : static_cast<ACC_T>(0); \
    out[idx] = STORE_EXPR(EP_FN(v, cmin, cmax, ep)); \
}

DEFINE_FUSED_BIAS_ACT_NCHW(f32,  float,    float,  FBAR_ID,     FBAR_ID,     conv_ep_act_clamp_f32)
DEFINE_FUSED_BIAS_ACT_NCHW(f64,  double,   double, FBAR_ID,     FBAR_ID,     conv_ep_act_clamp_f64)
DEFINE_FUSED_BIAS_ACT_NCHW(f16,  uint16_t, float,  f16_to_f32,  f32_to_f16,  conv_ep_act_clamp_f32)
DEFINE_FUSED_BIAS_ACT_NCHW(bf16, uint16_t, float,  bf16_to_f32, f32_to_bf16, conv_ep_act_clamp_f32)

#define DEFINE_FUSED_BIAS_ACT_CL_EP(SUFFIX, T, ACC_T, LOAD_EXPR, STORE_EXPR, EP_FN) \
extern "C" __global__ void fused_bias_act_cl_ep_##SUFFIX( \
    T* __restrict__ out, const T* __restrict__ bias, const T* __restrict__ res, \
    const T* __restrict__ clamp_min, const T* __restrict__ clamp_max, \
    uint64_t total, uint64_t N, ConvEpilogueSpec ep) { \
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; \
    if (idx >= total) return; \
    ACC_T v = LOAD_EXPR(out[idx]); \
    if (ep.flags & CONV_EP_BIAS) v += LOAD_EXPR(bias[idx % N]); \
    if (ep.flags & CONV_EP_RES) v += LOAD_EXPR(res[idx]); \
    ACC_T cmin = (ep.flags & CONV_EP_CLAMP) ? LOAD_EXPR(clamp_min[0]) : static_cast<ACC_T>(0); \
    ACC_T cmax = (ep.flags & CONV_EP_CLAMP) ? LOAD_EXPR(clamp_max[0]) : static_cast<ACC_T>(0); \
    out[idx] = STORE_EXPR(EP_FN(v, cmin, cmax, ep)); \
}

DEFINE_FUSED_BIAS_ACT_CL_EP(f32,  float,    float,  FBAR_ID,     FBAR_ID,     conv_ep_act_clamp_f32)
DEFINE_FUSED_BIAS_ACT_CL_EP(f64,  double,   double, FBAR_ID,     FBAR_ID,     conv_ep_act_clamp_f64)
DEFINE_FUSED_BIAS_ACT_CL_EP(f16,  uint16_t, float,  f16_to_f32,  f32_to_f16,  conv_ep_act_clamp_f32)
DEFINE_FUSED_BIAS_ACT_CL_EP(bf16, uint16_t, float,  bf16_to_f32, f32_to_bf16, conv_ep_act_clamp_f32)

// Block-wide sum reduction over 256 threads. Returns the broadcast total to all threads
// and synchronizes before returning so callers can safely reuse sdata without WAR races.
template <typename Acc>
__device__ __forceinline__ Acc block_sum_256(Acc* sdata, int tid, Acc val) {
    sdata[tid] = val;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    Acc total = sdata[0];
    __syncthreads();
    return total;
}

extern "C" __global__ void fused_sum_rows_f32(const float* dz, float* dbias, uint64_t M, uint64_t N) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    for (uint64_t col = blockIdx.x; col < N; col += gridDim.x) {
        float acc = 0.0f;
        for (uint64_t r = tid; r < M; r += 256) acc += dz[r * N + col];
        float total = block_sum_256(sdata, tid, acc);
        if (tid == 0) dbias[col] = total;
    }
}

extern "C" __global__ void fused_sum_rows_f64(const double* dz, double* dbias, uint64_t M, uint64_t N) {
    __shared__ double sdata[256];
    int tid = threadIdx.x;
    for (uint64_t col = blockIdx.x; col < N; col += gridDim.x) {
        double acc = 0.0;
        for (uint64_t r = tid; r < M; r += 256) acc += dz[r * N + col];
        double total = block_sum_256(sdata, tid, acc);
        if (tid == 0) dbias[col] = total;
    }
}

extern "C" __global__ void fused_sum_rows_f16(const uint16_t* dz, uint16_t* dbias, uint64_t M, uint64_t N) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    for (uint64_t col = blockIdx.x; col < N; col += gridDim.x) {
        float acc = 0.0f;
        for (uint64_t r = tid; r < M; r += 256) acc += f16_to_f32(dz[r * N + col]);
        float total = block_sum_256(sdata, tid, acc);
        if (tid == 0) dbias[col] = f32_to_f16(total);
    }
}

extern "C" __global__ void fused_sum_rows_bf16(const uint16_t* dz, uint16_t* dbias, uint64_t M, uint64_t N) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    for (uint64_t col = blockIdx.x; col < N; col += gridDim.x) {
        float acc = 0.0f;
        for (uint64_t r = tid; r < M; r += 256) acc += bf16_to_f32(dz[r * N + col]);
        float total = block_sum_256(sdata, tid, acc);
        if (tid == 0) dbias[col] = f32_to_bf16(total);
    }
}

// QKV split + optional bias addition.
extern "C" __global__ void fused_qkv_split_f32(
    const float* combined, const float* bq, const float* bk, const float* bv,
    float* q, float* k, float* v,
    uint64_t M, uint64_t qDim, uint64_t kvDim,
    uint32_t hasBQ, uint32_t hasBK, uint32_t hasBV
) {
    uint64_t totalN = qDim + 2ULL * kvDim;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M * totalN) return;
    uint64_t m = idx / totalN;
    uint64_t col = idx % totalN;
    float val = combined[idx];
    if (col < qDim) {
        if (hasBQ) val += bq[col];
        q[m * qDim + col] = val;
    } else if (col < qDim + kvDim) {
        uint64_t c = col - qDim;
        if (hasBK) val += bk[c];
        k[m * kvDim + c] = val;
    } else {
        uint64_t c = col - qDim - kvDim;
        if (hasBV) val += bv[c];
        v[m * kvDim + c] = val;
    }
}

extern "C" __global__ void fused_qkv_split_f64(
    const double* combined, const double* bq, const double* bk, const double* bv,
    double* q, double* k, double* v,
    uint64_t M, uint64_t qDim, uint64_t kvDim,
    uint32_t hasBQ, uint32_t hasBK, uint32_t hasBV
) {
    uint64_t totalN = qDim + 2ULL * kvDim;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M * totalN) return;
    uint64_t m = idx / totalN;
    uint64_t col = idx % totalN;
    double val = combined[idx];
    if (col < qDim) {
        if (hasBQ) val += bq[col];
        q[m * qDim + col] = val;
    } else if (col < qDim + kvDim) {
        uint64_t c = col - qDim;
        if (hasBK) val += bk[c];
        k[m * kvDim + c] = val;
    } else {
        uint64_t c = col - qDim - kvDim;
        if (hasBV) val += bv[c];
        v[m * kvDim + c] = val;
    }
}

extern "C" __global__ void fused_qkv_split_f16(
    const uint16_t* combined, const uint16_t* bq, const uint16_t* bk, const uint16_t* bv,
    uint16_t* q, uint16_t* k, uint16_t* v,
    uint64_t M, uint64_t qDim, uint64_t kvDim,
    uint32_t hasBQ, uint32_t hasBK, uint32_t hasBV
) {
    uint64_t totalN = qDim + 2ULL * kvDim;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M * totalN) return;
    uint64_t m = idx / totalN;
    uint64_t col = idx % totalN;
    float val = f16_to_f32(combined[idx]);
    if (col < qDim) {
        if (hasBQ) val += f16_to_f32(bq[col]);
        q[m * qDim + col] = f32_to_f16(val);
    } else if (col < qDim + kvDim) {
        uint64_t c = col - qDim;
        if (hasBK) val += f16_to_f32(bk[c]);
        k[m * kvDim + c] = f32_to_f16(val);
    } else {
        uint64_t c = col - qDim - kvDim;
        if (hasBV) val += f16_to_f32(bv[c]);
        v[m * kvDim + c] = f32_to_f16(val);
    }
}

extern "C" __global__ void fused_qkv_split_bf16(
    const uint16_t* combined, const uint16_t* bq, const uint16_t* bk, const uint16_t* bv,
    uint16_t* q, uint16_t* k, uint16_t* v,
    uint64_t M, uint64_t qDim, uint64_t kvDim,
    uint32_t hasBQ, uint32_t hasBK, uint32_t hasBV
) {
    uint64_t totalN = qDim + 2ULL * kvDim;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M * totalN) return;
    uint64_t m = idx / totalN;
    uint64_t col = idx % totalN;
    float val = bf16_to_f32(combined[idx]);
    if (col < qDim) {
        if (hasBQ) val += bf16_to_f32(bq[col]);
        q[m * qDim + col] = f32_to_bf16(val);
    } else if (col < qDim + kvDim) {
        uint64_t c = col - qDim;
        if (hasBK) val += bf16_to_f32(bk[c]);
        k[m * kvDim + c] = f32_to_bf16(val);
    } else {
        uint64_t c = col - qDim - kvDim;
        if (hasBV) val += bf16_to_f32(bv[c]);
        v[m * kvDim + c] = f32_to_bf16(val);
    }
}

// ============================================================================
// 3. FusedSoftmax (1 block per slice, blockDim.x = 256)
// ============================================================================

template <typename Acc>
__device__ __forceinline__ Acc block_max_256(Acc* sdata, int tid, Acc val) {
    sdata[tid] = val;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            Acc a = sdata[tid];
            Acc b = sdata[tid + s];
            sdata[tid] = (b > a || isnan(b)) ? b : a;
        }
        __syncthreads();
    }
    Acc best = sdata[0];
    __syncthreads();
    return best;
}

template <typename T, typename Acc, bool IsF16, bool IsBF16>
__device__ __forceinline__ Acc load_norm_val(const T* p, uint64_t idx) {
    if constexpr (IsF16) return static_cast<Acc>(f16_to_f32(p[idx]));
    else if constexpr (IsBF16) return static_cast<Acc>(bf16_to_f32(p[idx]));
    else return static_cast<Acc>(p[idx]);
}

template <typename T, typename Acc, bool IsF16, bool IsBF16>
__device__ __forceinline__ void store_norm_val(T* p, uint64_t idx, Acc v) {
    if constexpr (IsF16) p[idx] = f32_to_f16(static_cast<float>(v));
    else if constexpr (IsBF16) p[idx] = f32_to_bf16(static_cast<float>(v));
    else p[idx] = static_cast<T>(v);
}

template <typename T, typename Acc, bool IsF16, bool IsBF16>
__device__ void softmax_impl(const T* x, T* out, uint64_t outer, uint64_t axis_dim, uint64_t inner) {
    __shared__ Acc sdata[256];
    int tid = threadIdx.x;
    uint64_t total_slices = outer * inner;
    for (uint64_t slice = blockIdx.x; slice < total_slices; slice += gridDim.x) {
        uint64_t o = slice / inner;
        uint64_t i = slice % inner;
        uint64_t base = o * axis_dim * inner + i;

        Acc local_max = static_cast<Acc>(-INFINITY);
        for (uint64_t k = tid; k < axis_dim; k += 256) {
            Acc v = load_norm_val<T, Acc, IsF16, IsBF16>(x, base + k * inner);
            if (v > local_max || isnan(v)) local_max = v;
        }
        Acc row_max = block_max_256(sdata, tid, local_max);

        Acc local_sum = static_cast<Acc>(0);
        for (uint64_t k = tid; k < axis_dim; k += 256) {
            Acc v = load_norm_val<T, Acc, IsF16, IsBF16>(x, base + k * inner);
            local_sum += exp(v - row_max);
        }
        Acc row_sum = block_sum_256(sdata, tid, local_sum);
        Acc inv_sum = (row_sum > static_cast<Acc>(0)) ? (static_cast<Acc>(1) / row_sum) : static_cast<Acc>(0);

        for (uint64_t k = tid; k < axis_dim; k += 256) {
            Acc v = load_norm_val<T, Acc, IsF16, IsBF16>(x, base + k * inner);
            store_norm_val<T, Acc, IsF16, IsBF16>(out, base + k * inner, exp(v - row_max) * inv_sum);
        }
    }
}

extern "C" __global__ void fused_softmax_f32(const float* x, float* out, uint64_t outer, uint64_t axis_dim, uint64_t inner) {
    softmax_impl<float, float, false, false>(x, out, outer, axis_dim, inner);
}
extern "C" __global__ void fused_softmax_f64(const double* x, double* out, uint64_t outer, uint64_t axis_dim, uint64_t inner) {
    softmax_impl<double, double, false, false>(x, out, outer, axis_dim, inner);
}
extern "C" __global__ void fused_softmax_f16(const uint16_t* x, uint16_t* out, uint64_t outer, uint64_t axis_dim, uint64_t inner) {
    softmax_impl<uint16_t, float, true, false>(x, out, outer, axis_dim, inner);
}
extern "C" __global__ void fused_softmax_bf16(const uint16_t* x, uint16_t* out, uint64_t outer, uint64_t axis_dim, uint64_t inner) {
    softmax_impl<uint16_t, float, false, true>(x, out, outer, axis_dim, inner);
}

// ============================================================================
// 4. FusedLayerNorm & FusedLayerNormVJP (contiguous trailing rows)
// ============================================================================

template <typename T, typename Acc, bool IsF16, bool IsBF16>
__device__ void layernorm_fwd_impl(
    const T* x, const T* gamma, const T* beta, const T* residual, T* out, T* sum_out,
    uint64_t outer, uint64_t norm_size, double eps,
    double gamma_offset, uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode
) {
    __shared__ Acc sdata[256];
    int tid = threadIdx.x;
    Acc inv_n = static_cast<Acc>(1.0 / static_cast<double>(norm_size));
    Acc eps_acc = static_cast<Acc>(eps);
    Acc g_off = static_cast<Acc>(gamma_offset);
    bool pre_res = (residual_mode == 1U || residual_mode == 3U);

    for (uint64_t row = blockIdx.x; row < outer; row += gridDim.x) {
        uint64_t base = row * norm_size;

        Acc mean = static_cast<Acc>(0);
        if (!is_rms) {
            Acc sum = static_cast<Acc>(0);
            for (uint64_t c = tid; c < norm_size; c += 256) {
                Acc xv = load_norm_val<T, Acc, IsF16, IsBF16>(x, base + c);
                if (pre_res) xv += load_norm_val<T, Acc, IsF16, IsBF16>(residual, base + c);
                sum += xv;
            }
            mean = block_sum_256(sdata, tid, sum) * inv_n;
        }

        Acc var_sum = static_cast<Acc>(0);
        for (uint64_t c = tid; c < norm_size; c += 256) {
            Acc xv = load_norm_val<T, Acc, IsF16, IsBF16>(x, base + c);
            if (pre_res) xv += load_norm_val<T, Acc, IsF16, IsBF16>(residual, base + c);
            Acc d = xv - mean;
            var_sum += d * d;
        }
        Acc total_var = block_sum_256(sdata, tid, var_sum);
        // is_rms: 0 = LayerNorm (mean + var*inv_n), 1 = RMSNorm (sq*inv_n), 2 = L2Norm (sq without inv_n).
        // has_gamma: bits [1:0]: 0 = none, 1 = per-channel gamma[c] + gamma_offset, 2 = scalar scale gamma_offset;
        //            bit 2 (4U): per-channel gamma buffer is Float32 (for F16/BF16 input).
        // has_beta:  bit 0 (1U): present; bit 2 (4U): beta buffer is Float32 (for F16/BF16 input).
        uint32_t gamma_mode = has_gamma & 3U;
        bool gamma_is_f32 = (has_gamma & 4U) != 0U;
        bool beta_present = (has_beta & 1U) != 0U;
        bool beta_is_f32 = (has_beta & 4U) != 0U;
        Acc inv_std = rsqrt(((is_rms == 2U) ? total_var : (total_var * inv_n)) + eps_acc);
        if (gamma_mode == 2U) inv_std *= g_off;

        for (uint64_t c = tid; c < norm_size; c += 256) {
            Acc xv = load_norm_val<T, Acc, IsF16, IsBF16>(x, base + c);
            if (pre_res) {
                xv += load_norm_val<T, Acc, IsF16, IsBF16>(residual, base + c);
                if (residual_mode == 3U && sum_out != nullptr) {
                    store_norm_val<T, Acc, IsF16, IsBF16>(sum_out, base + c, xv);
                }
            }
            Acc v = (xv - mean) * inv_std;
            if (gamma_mode == 1U) {
                Acc gv = ((IsF16 || IsBF16) && gamma_is_f32)
                    ? static_cast<Acc>(reinterpret_cast<const float*>(gamma)[c])
                    : load_norm_val<T, Acc, IsF16, IsBF16>(gamma, c);
                v *= (gv + g_off);
            }
            if (beta_present) {
                Acc bv = ((IsF16 || IsBF16) && beta_is_f32)
                    ? static_cast<Acc>(reinterpret_cast<const float*>(beta)[c])
                    : load_norm_val<T, Acc, IsF16, IsBF16>(beta, c);
                v += bv;
            }
            if (residual_mode == 2U) {
                v += load_norm_val<T, Acc, IsF16, IsBF16>(residual, base + c);
            } else if (residual_mode == 4U) {
                Acc g = load_norm_val<T, Acc, IsF16, IsBF16>(residual, base + c);
                v *= g / (static_cast<Acc>(1) + exp(-g));
            }
            store_norm_val<T, Acc, IsF16, IsBF16>(out, base + c, v);
        }
    }
}

extern "C" __global__ void fused_layernorm_f32(
    const float* x, const float* gamma, const float* beta, const float* residual, float* out, float* sum_out,
    uint64_t outer, uint64_t norm_size, double eps, double gamma_offset, uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode
) {
    layernorm_fwd_impl<float, float, false, false>(x, gamma, beta, residual, out, sum_out, outer, norm_size, eps, gamma_offset, has_gamma, has_beta, is_rms, residual_mode);
}

extern "C" __global__ void fused_layernorm_f64(
    const double* x, const double* gamma, const double* beta, const double* residual, double* out, double* sum_out,
    uint64_t outer, uint64_t norm_size, double eps, double gamma_offset, uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode
) {
    layernorm_fwd_impl<double, double, false, false>(x, gamma, beta, residual, out, sum_out, outer, norm_size, eps, gamma_offset, has_gamma, has_beta, is_rms, residual_mode);
}

extern "C" __global__ void fused_layernorm_f16(
    const uint16_t* x, const uint16_t* gamma, const uint16_t* beta, const uint16_t* residual, uint16_t* out, uint16_t* sum_out,
    uint64_t outer, uint64_t norm_size, double eps, double gamma_offset, uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode
) {
    layernorm_fwd_impl<uint16_t, float, true, false>(x, gamma, beta, residual, out, sum_out, outer, norm_size, eps, gamma_offset, has_gamma, has_beta, is_rms, residual_mode);
}

extern "C" __global__ void fused_layernorm_bf16(
    const uint16_t* x, const uint16_t* gamma, const uint16_t* beta, const uint16_t* residual, uint16_t* out, uint16_t* sum_out,
    uint64_t outer, uint64_t norm_size, double eps, double gamma_offset, uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode
) {
    layernorm_fwd_impl<uint16_t, float, false, true>(x, gamma, beta, residual, out, sum_out, outer, norm_size, eps, gamma_offset, has_gamma, has_beta, is_rms, residual_mode);
}

// Fast 128-bit vectorized register-cached LayerNorm / RMSNorm kernels.
// Mode: 0 = f32 (float4, 4 elems/vec), 1 = f16 (uint4, 8 elems/vec), 2 = bf16 (uint4, 8 elems/vec).
template <int Mode>
__device__ __forceinline__ void ln_unpack_vec(uint4 raw, float vals[8]) {
    if constexpr (Mode == 0) {
        const float4* f = reinterpret_cast<const float4*>(&raw);
        vals[0] = f->x; vals[1] = f->y; vals[2] = f->z; vals[3] = f->w;
    } else if constexpr (Mode == 1) {
        unpack_f16x8(raw, vals);
    } else {
        unpack_bf16x8(raw, vals);
    }
}

template <int Mode>
__device__ __forceinline__ void ln_load_vec(const uint4* ptr, uint64_t idx, float vals[8]) {
    ln_unpack_vec<Mode>(ptr[idx], vals);
}

template <int Mode>
__device__ __forceinline__ void ln_load_param_vec(const uint4* ptr, uint64_t idx, bool is_f32, float vals[8]) {
    if constexpr (Mode != 0) {
        if (is_f32) {
            const float4* f4 = reinterpret_cast<const float4*>(ptr);
            float4 lo = f4[idx * 2ULL];
            float4 hi = f4[idx * 2ULL + 1ULL];
            vals[0] = lo.x; vals[1] = lo.y; vals[2] = lo.z; vals[3] = lo.w;
            vals[4] = hi.x; vals[5] = hi.y; vals[6] = hi.z; vals[7] = hi.w;
            return;
        }
    }
    ln_load_vec<Mode>(ptr, idx, vals);
}

template <int Mode>
__device__ __forceinline__ void ln_store_vec(uint4* ptr, uint64_t idx, const float vals[8]) {
    if constexpr (Mode == 0) {
        float4 f = make_float4(vals[0], vals[1], vals[2], vals[3]);
        ptr[idx] = *reinterpret_cast<const uint4*>(&f);
    } else if constexpr (Mode == 1) {
        ptr[idx] = pack_f16x8(vals);
    } else {
        ptr[idx] = pack_bf16x8(vals);
    }
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, off);
    }
    return v;
}

// Warp-per-row vectorized LayerNorm / RMSNorm: 1 warp per row, 4 warps/block, 0 __syncthreads(),
// 1 global read of x (cached in registers). Requires n_vecs <= 64 (<= 2 vecs per lane).
template <int Mode>
__device__ void layernorm_fwd_warp_vec_impl(
    const uint4* x, const uint4* gamma, const uint4* beta, const uint4* residual, uint4* out, uint4* sum_out,
    uint64_t outer, uint64_t n_vecs, double eps, double gamma_offset,
    uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode
) {
    constexpr int VEC = (Mode == 0) ? 4 : 8;
    uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31U;
    uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    float inv_n = 1.0f / static_cast<float>(n_vecs * static_cast<uint64_t>(VEC));
    float eps_f = static_cast<float>(eps);
    float g_off = static_cast<float>(gamma_offset);
    bool pre_res = (residual_mode == 1U || residual_mode == 3U);

    for (uint64_t row = warp_id; row < outer; row += num_warps) {
        uint64_t base = row * n_vecs;
        float reg[2][8];
        int n_reg = 0;
        float sum = 0.0f;
        float sq_sum = 0.0f;

        for (uint64_t c = lane; c < n_vecs; c += 32ULL) {
            ln_load_vec<Mode>(x, base + c, reg[n_reg]);
            if (pre_res) {
                float rv[8];
                ln_load_vec<Mode>(residual, base + c, rv);
                #pragma unroll
                for (int k = 0; k < VEC; ++k) reg[n_reg][k] += rv[k];
                if (residual_mode == 3U && sum_out != nullptr) {
                    ln_store_vec<Mode>(sum_out, base + c, reg[n_reg]);
                }
            }
            #pragma unroll
            for (int k = 0; k < VEC; ++k) {
                float v = reg[n_reg][k];
                if (!is_rms) sum += v;
                else sq_sum += v * v;
            }
            n_reg++;
        }

        float mean = 0.0f;
        if (!is_rms) {
            mean = warp_reduce_sum_f32(sum) * inv_n;
            sq_sum = 0.0f;
            for (int r = 0; r < n_reg; ++r) {
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    float d = reg[r][k] - mean;
                    reg[r][k] = d;
                    sq_sum += d * d;
                }
            }
        }
        float total_sq = warp_reduce_sum_f32(sq_sum);
        uint32_t gamma_mode = has_gamma & 3U;
        bool gamma_is_f32 = (has_gamma & 4U) != 0U;
        bool beta_present = (has_beta & 1U) != 0U;
        bool beta_is_f32 = (has_beta & 4U) != 0U;
        float inv_std = rsqrtf(((is_rms == 2U) ? total_sq : (total_sq * inv_n)) + eps_f);
        if (gamma_mode == 2U) inv_std *= g_off;

        int r_idx = 0;
        for (uint64_t c = lane; c < n_vecs; c += 32ULL) {
            float gv[8], bv[8], rv[8];
            if (gamma_mode == 1U) ln_load_param_vec<Mode>(gamma, c, gamma_is_f32, gv);
            if (beta_present) ln_load_param_vec<Mode>(beta, c, beta_is_f32, bv);
            if (residual_mode == 2U || residual_mode == 4U) ln_load_vec<Mode>(residual, base + c, rv);
            float ov[8];
            #pragma unroll
            for (int k = 0; k < VEC; ++k) {
                float v = reg[r_idx][k] * inv_std;
                if (gamma_mode == 1U) v *= (gv[k] + g_off);
                if (beta_present) v += bv[k];
                if (residual_mode == 2U) {
                    v += rv[k];
                } else if (residual_mode == 4U) {
                    float g = rv[k];
                    v *= g / (1.0f + expf(-g));
                }
                ov[k] = v;
            }
            ln_store_vec<Mode>(out, base + c, ov);
            r_idx++;
        }
    }
}

// Block-per-row vectorized register-cached LayerNorm / RMSNorm: 1 block per row (blockDim.x multiple of 32, <= 1024),
// warp-shuffle + small shared-memory reduction, 1 global read of x. Requires n_vecs <= 4 * blockDim.x (<= 4096,
// covering normSize <= 16384 in Float32 and <= 32768 in Float16/BFloat16).
// Uses compile-time unrolled r=0..3 so reg[4][VEC] stays 100% in registers (0 bytes stack frame / local memory).
template <int Mode, int Q8Mode = 0>
__device__ void layernorm_fwd_block_vec_impl(
    const uint4* x, const uint4* gamma, const uint4* beta, const uint4* residual, uint4* out, uint4* sum_out,
    uint64_t outer, uint64_t n_vecs, double eps, double gamma_offset,
    uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode,
    uint32_t* q8_qs = nullptr, float2* q8_ds = nullptr, float* q8_d = nullptr, uint32_t* q8_bsums = nullptr
) {
    constexpr int VEC = (Mode == 0) ? 4 : 8;
    __shared__ float s_warp[32];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int num_warps = blockDim.x >> 5;
    float inv_n = 1.0f / static_cast<float>(n_vecs * static_cast<uint64_t>(VEC));
    float eps_f = static_cast<float>(eps);
    float g_off = static_cast<float>(gamma_offset);
    bool pre_res = (residual_mode == 1U || residual_mode == 3U);

    for (uint64_t row = blockIdx.x; row < outer; row += gridDim.x) {
        uint64_t base = row * n_vecs;
        float reg[4][VEC];
        float sum = 0.0f;
        float sq_sum = 0.0f;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint64_t c = static_cast<uint64_t>(tid) + static_cast<uint64_t>(r) * blockDim.x;
            if (c < n_vecs) {
                ln_load_vec<Mode>(x, base + c, reg[r]);
                if (pre_res) {
                    float rv[VEC];
                    ln_load_vec<Mode>(residual, base + c, rv);
                    #pragma unroll
                    for (int k = 0; k < VEC; ++k) reg[r][k] += rv[k];
                    if (residual_mode == 3U && sum_out != nullptr) {
                        ln_store_vec<Mode>(sum_out, base + c, reg[r]);
                    }
                }
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    float v = reg[r][k];
                    if (!is_rms) sum += v;
                    else sq_sum += v * v;
                }
            }
        }

        float mean = 0.0f;
        if (!is_rms) {
            float ws = warp_reduce_sum_f32(sum);
            if (lane == 0) s_warp[warp_id] = ws;
            __syncthreads();
            float total = 0.0f;
            if (warp_id == 0) {
                total = (lane < num_warps) ? s_warp[lane] : 0.0f;
                total = warp_reduce_sum_f32(total);
                if (lane == 0) s_warp[0] = total;
            }
            __syncthreads();
            mean = s_warp[0] * inv_n;
            __syncthreads();

            sq_sum = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint64_t c = static_cast<uint64_t>(tid) + static_cast<uint64_t>(r) * blockDim.x;
                if (c < n_vecs) {
                    #pragma unroll
                    for (int k = 0; k < VEC; ++k) {
                        float d = reg[r][k] - mean;
                        reg[r][k] = d;
                        sq_sum += d * d;
                    }
                }
            }
        }

        float wsq = warp_reduce_sum_f32(sq_sum);
        if (lane == 0) s_warp[warp_id] = wsq;
        __syncthreads();
        uint32_t gamma_mode = has_gamma & 3U;
        bool gamma_is_f32 = (has_gamma & 4U) != 0U;
        bool beta_present = (has_beta & 1U) != 0U;
        bool beta_is_f32 = (has_beta & 4U) != 0U;
        if (warp_id == 0) {
            float total = (lane < num_warps) ? s_warp[lane] : 0.0f;
            total = warp_reduce_sum_f32(total);
            if (lane == 0) {
                float inv_std_v = rsqrtf(((is_rms == 2U) ? total : (total * inv_n)) + eps_f);
                if (gamma_mode == 2U) inv_std_v *= g_off;
                s_warp[0] = inv_std_v;
            }
        }
        __syncthreads();
        float inv_std = s_warp[0];
        if (row + gridDim.x < outer || (Q8Mode == 2 && Mode == 0)) __syncthreads();

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint64_t c = static_cast<uint64_t>(tid) + static_cast<uint64_t>(r) * blockDim.x;
            float ov[VEC];
            float w_amax = 0.0f;
            if (c < n_vecs) {
                float gv[VEC], bv[VEC], rv[VEC];
                if (gamma_mode == 1U) ln_load_param_vec<Mode>(gamma, c, gamma_is_f32, gv);
                if (beta_present) ln_load_param_vec<Mode>(beta, c, beta_is_f32, bv);
                if (residual_mode == 2U || residual_mode == 4U) ln_load_vec<Mode>(residual, base + c, rv);
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    float v = reg[r][k] * inv_std;
                    if (gamma_mode == 1U) v *= (gv[k] + g_off);
                    if (beta_present) v += bv[k];
                    if (residual_mode == 2U) {
                        v += rv[k];
                    } else if (residual_mode == 4U) {
                        float g = rv[k];
                        v *= g / (1.0f + expf(-g));
                    }
                    ov[k] = v;
                }
                ln_store_vec<Mode>(out, base + c, ov);
                if constexpr (Q8Mode == 1) {
                    ln_store_q8_soa_vec<Mode>(ov, base + c, lane, q8_qs, q8_ds);
                } else if constexpr (Q8Mode == 2 && Mode != 0) {
                    ln_store_q8k_soa_vec8(ov, base + c, lane, q8_qs, q8_d, q8_bsums);
                } else if constexpr (Q8Mode == 2 && Mode == 0) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float av = fabsf(ov[k]);
                        if (av > w_amax) w_amax = av;
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        float other = __shfl_xor_sync(0xFFFFFFFFU, w_amax, off);
                        if (other > w_amax) w_amax = other;
                    }
                }
            }
            if constexpr (Q8Mode == 2 && Mode == 0) {
                if (lane == 0) s_warp[warp_id] = w_amax;
                __syncthreads();
                if (c < n_vecs) {
                    float amax = fmaxf(w_amax, s_warp[warp_id ^ 1]);
                    float d = amax * (1.0f / 127.0f);
                    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    int32_t qv[4];
                    int32_t s = 0;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int32_t q = __float2int_rn(ov[k] * inv_d);
                        if (q > 127) q = 127;
                        if (q < -127) q = -127;
                        qv[k] = q;
                        s += q;
                    }
                    uint64_t fc = base + c;
                    q8_qs[fc] = (static_cast<uint32_t>(qv[0]) & 0xFFU) |
                                ((static_cast<uint32_t>(qv[1]) & 0xFFU) << 8) |
                                ((static_cast<uint32_t>(qv[2]) & 0xFFU) << 16) |
                                ((static_cast<uint32_t>(qv[3]) & 0xFFU) << 24);
                    s += __shfl_xor_sync(0xFFFFFFFFU, s, 4);
                    s += __shfl_xor_sync(0xFFFFFFFFU, s, 2);
                    s += __shfl_xor_sync(0xFFFFFFFFU, s, 1);
                    int32_t s_pair = __shfl_down_sync(0xFFFFFFFFU, s, 8);
                    uint64_t sb = fc >> 6;
                    if ((lane & 15) == 0) {
                        uint32_t packed16 = (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(s)))) |
                                            (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(s_pair))) << 16);
                        q8_bsums[sb * 4ULL + static_cast<uint64_t>((warp_id & 1) * 2 + (lane >> 4))] = packed16;
                    }
                    if ((warp_id & 1) == 0 && lane == 0) {
                        q8_d[sb] = d;
                    }
                }
                if (r < 3 || row + gridDim.x < outer) __syncthreads();
            }
        }
    }
}

extern "C" __global__ void fused_layernorm_warp_f32(
    const uint4* x, const uint4* gamma, const uint4* beta, const uint4* residual, uint4* out, uint4* sum_out,
    uint64_t outer, uint64_t n_vecs, double eps, double gamma_offset, uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode
) {
    layernorm_fwd_warp_vec_impl<0>(x, gamma, beta, residual, out, sum_out, outer, n_vecs, eps, gamma_offset, has_gamma, has_beta, is_rms, residual_mode);
}
extern "C" __global__ void fused_layernorm_warp_f16(
    const uint4* x, const uint4* gamma, const uint4* beta, const uint4* residual, uint4* out, uint4* sum_out,
    uint64_t outer, uint64_t n_vecs, double eps, double gamma_offset, uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode
) {
    layernorm_fwd_warp_vec_impl<1>(x, gamma, beta, residual, out, sum_out, outer, n_vecs, eps, gamma_offset, has_gamma, has_beta, is_rms, residual_mode);
}
extern "C" __global__ void fused_layernorm_warp_bf16(
    const uint4* x, const uint4* gamma, const uint4* beta, const uint4* residual, uint4* out, uint4* sum_out,
    uint64_t outer, uint64_t n_vecs, double eps, double gamma_offset, uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode
) {
    layernorm_fwd_warp_vec_impl<2>(x, gamma, beta, residual, out, sum_out, outer, n_vecs, eps, gamma_offset, has_gamma, has_beta, is_rms, residual_mode);
}
extern "C" __global__ __launch_bounds__(1024, 1) void fused_layernorm_block_f32(
    const uint4* x, const uint4* gamma, const uint4* beta, const uint4* residual, uint4* out, uint4* sum_out,
    uint64_t outer, uint64_t n_vecs, double eps, double gamma_offset, uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode
) {
    layernorm_fwd_block_vec_impl<0, 0>(x, gamma, beta, residual, out, sum_out, outer, n_vecs, eps, gamma_offset, has_gamma, has_beta, is_rms, residual_mode);
}
extern "C" __global__ __launch_bounds__(512, 1) void fused_layernorm_block_f16(
    const uint4* x, const uint4* gamma, const uint4* beta, const uint4* residual, uint4* out, uint4* sum_out,
    uint64_t outer, uint64_t n_vecs, double eps, double gamma_offset, uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode
) {
    layernorm_fwd_block_vec_impl<1, 0>(x, gamma, beta, residual, out, sum_out, outer, n_vecs, eps, gamma_offset, has_gamma, has_beta, is_rms, residual_mode);
}
extern "C" __global__ __launch_bounds__(512, 1) void fused_layernorm_block_bf16(
    const uint4* x, const uint4* gamma, const uint4* beta, const uint4* residual, uint4* out, uint4* sum_out,
    uint64_t outer, uint64_t n_vecs, double eps, double gamma_offset, uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode
) {
    layernorm_fwd_block_vec_impl<2, 0>(x, gamma, beta, residual, out, sum_out, outer, n_vecs, eps, gamma_offset, has_gamma, has_beta, is_rms, residual_mode);
}
extern "C" __global__ __launch_bounds__(1024, 1) void fused_layernorm_block_q8_f32(
    const uint4* x, const uint4* gamma, const uint4* beta, const uint4* residual, uint4* out, uint4* sum_out,
    uint32_t* q8_qs, float2* q8_ds,
    uint64_t outer, uint64_t n_vecs, double eps, double gamma_offset, uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode
) {
    layernorm_fwd_block_vec_impl<0, 1>(x, gamma, beta, residual, out, sum_out, outer, n_vecs, eps, gamma_offset, has_gamma, has_beta, is_rms, residual_mode, q8_qs, q8_ds);
}
extern "C" __global__ __launch_bounds__(512, 1) void fused_layernorm_block_q8_f16(
    const uint4* x, const uint4* gamma, const uint4* beta, const uint4* residual, uint4* out, uint4* sum_out,
    uint32_t* q8_qs, float2* q8_ds,
    uint64_t outer, uint64_t n_vecs, double eps, double gamma_offset, uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode
) {
    layernorm_fwd_block_vec_impl<1, 1>(x, gamma, beta, residual, out, sum_out, outer, n_vecs, eps, gamma_offset, has_gamma, has_beta, is_rms, residual_mode, q8_qs, q8_ds);
}
extern "C" __global__ __launch_bounds__(512, 1) void fused_layernorm_block_q8_bf16(
    const uint4* x, const uint4* gamma, const uint4* beta, const uint4* residual, uint4* out, uint4* sum_out,
    uint32_t* q8_qs, float2* q8_ds,
    uint64_t outer, uint64_t n_vecs, double eps, double gamma_offset, uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode
) {
    layernorm_fwd_block_vec_impl<2, 1>(x, gamma, beta, residual, out, sum_out, outer, n_vecs, eps, gamma_offset, has_gamma, has_beta, is_rms, residual_mode, q8_qs, q8_ds);
}
extern "C" __global__ __launch_bounds__(1024, 1) void fused_layernorm_block_q8k_f32(
    const uint4* x, const uint4* gamma, const uint4* beta, const uint4* residual, uint4* out, uint4* sum_out,
    uint32_t* q8_qs, float* q8_d, uint32_t* q8_bsums,
    uint64_t outer, uint64_t n_vecs, double eps, double gamma_offset, uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode
) {
    layernorm_fwd_block_vec_impl<0, 2>(x, gamma, beta, residual, out, sum_out, outer, n_vecs, eps, gamma_offset, has_gamma, has_beta, is_rms, residual_mode, q8_qs, nullptr, q8_d, q8_bsums);
}
extern "C" __global__ __launch_bounds__(512, 1) void fused_layernorm_block_q8k_f16(
    const uint4* x, const uint4* gamma, const uint4* beta, const uint4* residual, uint4* out, uint4* sum_out,
    uint32_t* q8_qs, float* q8_d, uint32_t* q8_bsums,
    uint64_t outer, uint64_t n_vecs, double eps, double gamma_offset, uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode
) {
    layernorm_fwd_block_vec_impl<1, 2>(x, gamma, beta, residual, out, sum_out, outer, n_vecs, eps, gamma_offset, has_gamma, has_beta, is_rms, residual_mode, q8_qs, nullptr, q8_d, q8_bsums);
}
extern "C" __global__ __launch_bounds__(512, 1) void fused_layernorm_block_q8k_bf16(
    const uint4* x, const uint4* gamma, const uint4* beta, const uint4* residual, uint4* out, uint4* sum_out,
    uint32_t* q8_qs, float* q8_d, uint32_t* q8_bsums,
    uint64_t outer, uint64_t n_vecs, double eps, double gamma_offset, uint32_t has_gamma, uint32_t has_beta, uint32_t is_rms, uint32_t residual_mode
) {
    layernorm_fwd_block_vec_impl<2, 2>(x, gamma, beta, residual, out, sum_out, outer, n_vecs, eps, gamma_offset, has_gamma, has_beta, is_rms, residual_mode, q8_qs, nullptr, q8_d, q8_bsums);
}

// Fused sandwich-norm kernel (Gemma-2/3/4, Muse-Glimmer):
//   sum = (RMSNorm(x, gamma1, eps1, g1_off) + residual) [* res_scale]   (written to sum_out when non-null)
//   out = RMSNorm(sum, gamma2, eps2, g2_off)
// Keeps all vectors in registers across both normalizations, eliminating the intermediate
// global read of sum and cutting two back-to-back RMSNorm launches (+ optional layer_scalar Mul) into one.
template <int Mode, int Q8Mode = 0>
__device__ void layernorm_sandwich_block_vec_impl(
    const uint4* x, const uint4* gamma1, const uint4* gamma2, const uint4* residual,
    const void* res_scale,
    uint4* out, uint4* sum_out,
    uint64_t outer, uint64_t n_vecs,
    float eps1, float g1_off, float eps2, float g2_off,
    uint32_t has_g1, uint32_t has_g2,
    uint32_t* q8_qs = nullptr, float2* q8_ds = nullptr, float* q8_d = nullptr, uint32_t* q8_bsums = nullptr
) {
    constexpr int VEC = (Mode == 0) ? 4 : 8;
    __shared__ float s_warp[32];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int num_warps = blockDim.x >> 5;
    float inv_n = 1.0f / static_cast<float>(n_vecs * static_cast<uint64_t>(VEC));

    for (uint64_t row = blockIdx.x; row < outer; row += gridDim.x) {
        uint64_t base = row * n_vecs;
        float reg[4][VEC];
        float sq1 = 0.0f;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint64_t c = static_cast<uint64_t>(tid) + static_cast<uint64_t>(r) * blockDim.x;
            if (c < n_vecs) {
                ln_load_vec<Mode>(x, base + c, reg[r]);
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    float v = reg[r][k];
                    sq1 = __fmaf_rn(v, v, sq1);
                }
            }
        }

        float wsq1 = warp_reduce_sum_f32(sq1);
        if (lane == 0) s_warp[warp_id] = wsq1;
        __syncthreads();
        if (warp_id == 0) {
            float total = (lane < num_warps) ? s_warp[lane] : 0.0f;
            total = warp_reduce_sum_f32(total);
            if (lane == 0) s_warp[0] = rsqrtf(total * inv_n + eps1);
        }
        __syncthreads();
        float inv_rms1 = s_warp[0];
        __syncthreads();

        bool g1_present = (has_g1 & 1U) != 0U;
        bool g1_is_f32 = (has_g1 & 4U) != 0U;
        bool g2_present = (has_g2 & 1U) != 0U;
        bool g2_is_f32 = (has_g2 & 4U) != 0U;
        float rs = 1.0f;
        if (res_scale != nullptr) {
            if constexpr (Mode == 0) rs = *reinterpret_cast<const float*>(res_scale);
            else if constexpr (Mode == 1) rs = f16_to_f32(*reinterpret_cast<const uint16_t*>(res_scale));
            else rs = bf16_to_f32(*reinterpret_cast<const uint16_t*>(res_scale));
        }
        float sq2 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint64_t c = static_cast<uint64_t>(tid) + static_cast<uint64_t>(r) * blockDim.x;
            if (c < n_vecs) {
                float g1v[VEC], rv[VEC];
                if (g1_present) ln_load_param_vec<Mode>(gamma1, c, g1_is_f32, g1v);
                ln_load_vec<Mode>(residual, base + c, rv);
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    float v = reg[r][k] * inv_rms1;
                    if (g1_present) v *= (g1v[k] + g1_off);
                    float s = v + rv[k];
                    if (res_scale != nullptr) s *= rs;
                    reg[r][k] = s;
                    sq2 = __fmaf_rn(s, s, sq2);
                }
                if (sum_out != nullptr) {
                    ln_store_vec<Mode>(sum_out, base + c, reg[r]);
                }
            }
        }

        float wsq2 = warp_reduce_sum_f32(sq2);
        if (lane == 0) s_warp[warp_id] = wsq2;
        __syncthreads();
        if (warp_id == 0) {
            float total = (lane < num_warps) ? s_warp[lane] : 0.0f;
            total = warp_reduce_sum_f32(total);
            if (lane == 0) s_warp[0] = rsqrtf(total * inv_n + eps2);
        }
        __syncthreads();
        float inv_rms2 = s_warp[0];
        if (row + gridDim.x < outer || (Q8Mode == 2 && Mode == 0)) __syncthreads();

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint64_t c = static_cast<uint64_t>(tid) + static_cast<uint64_t>(r) * blockDim.x;
            float ov[VEC];
            float w_amax = 0.0f;
            if (c < n_vecs) {
                float g2v[VEC];
                if (g2_present) ln_load_param_vec<Mode>(gamma2, c, g2_is_f32, g2v);
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    float v = reg[r][k] * inv_rms2;
                    if (g2_present) v *= (g2v[k] + g2_off);
                    ov[k] = v;
                }
                ln_store_vec<Mode>(out, base + c, ov);
                if constexpr (Q8Mode == 1) {
                    ln_store_q8_soa_vec<Mode>(ov, base + c, lane, q8_qs, q8_ds);
                } else if constexpr (Q8Mode == 2 && Mode != 0) {
                    ln_store_q8k_soa_vec8(ov, base + c, lane, q8_qs, q8_d, q8_bsums);
                } else if constexpr (Q8Mode == 2 && Mode == 0) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float av = fabsf(ov[k]);
                        if (av > w_amax) w_amax = av;
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        float other = __shfl_xor_sync(0xFFFFFFFFU, w_amax, off);
                        if (other > w_amax) w_amax = other;
                    }
                }
            }
            if constexpr (Q8Mode == 2 && Mode == 0) {
                if (lane == 0) s_warp[warp_id] = w_amax;
                __syncthreads();
                if (c < n_vecs) {
                    float amax = fmaxf(w_amax, s_warp[warp_id ^ 1]);
                    float d = amax * (1.0f / 127.0f);
                    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    int32_t qv[4];
                    int32_t s = 0;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int32_t q = __float2int_rn(ov[k] * inv_d);
                        if (q > 127) q = 127;
                        if (q < -127) q = -127;
                        qv[k] = q;
                        s += q;
                    }
                    uint64_t fc = base + c;
                    q8_qs[fc] = (static_cast<uint32_t>(qv[0]) & 0xFFU) |
                                ((static_cast<uint32_t>(qv[1]) & 0xFFU) << 8) |
                                ((static_cast<uint32_t>(qv[2]) & 0xFFU) << 16) |
                                ((static_cast<uint32_t>(qv[3]) & 0xFFU) << 24);
                    s += __shfl_xor_sync(0xFFFFFFFFU, s, 4);
                    s += __shfl_xor_sync(0xFFFFFFFFU, s, 2);
                    s += __shfl_xor_sync(0xFFFFFFFFU, s, 1);
                    int32_t s_pair = __shfl_down_sync(0xFFFFFFFFU, s, 8);
                    uint64_t sb = fc >> 6;
                    if ((lane & 15) == 0) {
                        uint32_t packed16 = (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(s)))) |
                                            (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(s_pair))) << 16);
                        q8_bsums[sb * 4ULL + static_cast<uint64_t>((warp_id & 1) * 2 + (lane >> 4))] = packed16;
                    }
                    if ((warp_id & 1) == 0 && lane == 0) {
                        q8_d[sb] = d;
                    }
                }
                if (r < 3 || row + gridDim.x < outer) __syncthreads();
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(1024, 1) void fused_layernorm_sandwich_f32(
    const uint4* x, const uint4* gamma1, const uint4* gamma2, const uint4* residual,
    const void* res_scale, uint4* out, uint4* sum_out,
    uint64_t outer, uint64_t n_vecs,
    float eps1, float g1_off, float eps2, float g2_off,
    uint32_t has_g1, uint32_t has_g2
) {
    layernorm_sandwich_block_vec_impl<0, 0>(x, gamma1, gamma2, residual, res_scale, out, sum_out, outer, n_vecs, eps1, g1_off, eps2, g2_off, has_g1, has_g2);
}
extern "C" __global__ __launch_bounds__(512, 1) void fused_layernorm_sandwich_f16(
    const uint4* x, const uint4* gamma1, const uint4* gamma2, const uint4* residual,
    const void* res_scale, uint4* out, uint4* sum_out,
    uint64_t outer, uint64_t n_vecs,
    float eps1, float g1_off, float eps2, float g2_off,
    uint32_t has_g1, uint32_t has_g2
) {
    layernorm_sandwich_block_vec_impl<1, 0>(x, gamma1, gamma2, residual, res_scale, out, sum_out, outer, n_vecs, eps1, g1_off, eps2, g2_off, has_g1, has_g2);
}
extern "C" __global__ __launch_bounds__(512, 1) void fused_layernorm_sandwich_bf16(
    const uint4* x, const uint4* gamma1, const uint4* gamma2, const uint4* residual,
    const void* res_scale, uint4* out, uint4* sum_out,
    uint64_t outer, uint64_t n_vecs,
    float eps1, float g1_off, float eps2, float g2_off,
    uint32_t has_g1, uint32_t has_g2
) {
    layernorm_sandwich_block_vec_impl<2, 0>(x, gamma1, gamma2, residual, res_scale, out, sum_out, outer, n_vecs, eps1, g1_off, eps2, g2_off, has_g1, has_g2);
}
extern "C" __global__ __launch_bounds__(1024, 1) void fused_layernorm_sandwich_q8_f32(
    const uint4* x, const uint4* gamma1, const uint4* gamma2, const uint4* residual,
    const void* res_scale, uint4* out, uint4* sum_out, uint32_t* q8_qs, float2* q8_ds,
    uint64_t outer, uint64_t n_vecs,
    float eps1, float g1_off, float eps2, float g2_off,
    uint32_t has_g1, uint32_t has_g2
) {
    layernorm_sandwich_block_vec_impl<0, 1>(x, gamma1, gamma2, residual, res_scale, out, sum_out, outer, n_vecs, eps1, g1_off, eps2, g2_off, has_g1, has_g2, q8_qs, q8_ds);
}
extern "C" __global__ __launch_bounds__(512, 1) void fused_layernorm_sandwich_q8_f16(
    const uint4* x, const uint4* gamma1, const uint4* gamma2, const uint4* residual,
    const void* res_scale, uint4* out, uint4* sum_out, uint32_t* q8_qs, float2* q8_ds,
    uint64_t outer, uint64_t n_vecs,
    float eps1, float g1_off, float eps2, float g2_off,
    uint32_t has_g1, uint32_t has_g2
) {
    layernorm_sandwich_block_vec_impl<1, 1>(x, gamma1, gamma2, residual, res_scale, out, sum_out, outer, n_vecs, eps1, g1_off, eps2, g2_off, has_g1, has_g2, q8_qs, q8_ds);
}
extern "C" __global__ __launch_bounds__(512, 1) void fused_layernorm_sandwich_q8_bf16(
    const uint4* x, const uint4* gamma1, const uint4* gamma2, const uint4* residual,
    const void* res_scale, uint4* out, uint4* sum_out, uint32_t* q8_qs, float2* q8_ds,
    uint64_t outer, uint64_t n_vecs,
    float eps1, float g1_off, float eps2, float g2_off,
    uint32_t has_g1, uint32_t has_g2
) {
    layernorm_sandwich_block_vec_impl<2, 1>(x, gamma1, gamma2, residual, res_scale, out, sum_out, outer, n_vecs, eps1, g1_off, eps2, g2_off, has_g1, has_g2, q8_qs, q8_ds);
}
extern "C" __global__ __launch_bounds__(1024, 1) void fused_layernorm_sandwich_q8k_f32(
    const uint4* x, const uint4* gamma1, const uint4* gamma2, const uint4* residual,
    const void* res_scale, uint4* out, uint4* sum_out, uint32_t* q8_qs, float* q8_d, uint32_t* q8_bsums,
    uint64_t outer, uint64_t n_vecs,
    float eps1, float g1_off, float eps2, float g2_off,
    uint32_t has_g1, uint32_t has_g2
) {
    layernorm_sandwich_block_vec_impl<0, 2>(x, gamma1, gamma2, residual, res_scale, out, sum_out, outer, n_vecs, eps1, g1_off, eps2, g2_off, has_g1, has_g2, q8_qs, nullptr, q8_d, q8_bsums);
}
extern "C" __global__ __launch_bounds__(512, 1) void fused_layernorm_sandwich_q8k_f16(
    const uint4* x, const uint4* gamma1, const uint4* gamma2, const uint4* residual,
    const void* res_scale, uint4* out, uint4* sum_out, uint32_t* q8_qs, float* q8_d, uint32_t* q8_bsums,
    uint64_t outer, uint64_t n_vecs,
    float eps1, float g1_off, float eps2, float g2_off,
    uint32_t has_g1, uint32_t has_g2
) {
    layernorm_sandwich_block_vec_impl<1, 2>(x, gamma1, gamma2, residual, res_scale, out, sum_out, outer, n_vecs, eps1, g1_off, eps2, g2_off, has_g1, has_g2, q8_qs, nullptr, q8_d, q8_bsums);
}
extern "C" __global__ __launch_bounds__(512, 1) void fused_layernorm_sandwich_q8k_bf16(
    const uint4* x, const uint4* gamma1, const uint4* gamma2, const uint4* residual,
    const void* res_scale, uint4* out, uint4* sum_out, uint32_t* q8_qs, float* q8_d, uint32_t* q8_bsums,
    uint64_t outer, uint64_t n_vecs,
    float eps1, float g1_off, float eps2, float g2_off,
    uint32_t has_g1, uint32_t has_g2
) {
    layernorm_sandwich_block_vec_impl<2, 2>(x, gamma1, gamma2, residual, res_scale, out, sum_out, outer, n_vecs, eps1, g1_off, eps2, g2_off, has_g1, has_g2, q8_qs, nullptr, q8_d, q8_bsums);
}

// ============================================================================
// 4b. Pre-Gate Grouped RMSNorm (RMSNormGatedGroup, norm_before_gate=false):
//     y = x * SiLU(z); out = RMSNorm_per_group(y, eps) * gamma
//     Zero shared memory, zero __syncthreads(): 1 warp per (outer, group).
//     Supports F32/F16/BF16 I/O and optional F32 gamma on half I/O.
// ============================================================================
template <int Mode>
__device__ __forceinline__ float ln_group_load(const void* ptr, uint64_t idx) {
    if constexpr (Mode == 0) {
        return static_cast<const float*>(ptr)[idx];
    } else if constexpr (Mode == 1) {
        return f16_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    } else {
        return bf16_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    }
}

template <int Mode>
__device__ __forceinline__ void ln_group_store(void* ptr, uint64_t idx, float v) {
    if constexpr (Mode == 0) {
        static_cast<float*>(ptr)[idx] = v;
    } else if constexpr (Mode == 1) {
        static_cast<uint16_t*>(ptr)[idx] = f32_to_f16(v);
    } else {
        static_cast<uint16_t*>(ptr)[idx] = f32_to_bf16(v);
    }
}

template <int Mode>
__device__ void fused_layernorm_pre_silu_gate_group_impl(
    const void* __restrict__ x,
    const void* __restrict__ gamma,
    const void* __restrict__ z,
    void* __restrict__ out,
    uint64_t outer,
    uint64_t num_groups,
    uint64_t group_size,
    float eps,
    uint32_t gamma_is_f32
) {
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp_in_blk = threadIdx.x >> 5;
    const uint32_t warps_per_blk = blockDim.x >> 5;
    const uint64_t total_groups = outer * num_groups;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * warps_per_blk;
    const float inv_gs = 1.0f / static_cast<float>(group_size);

    const bool ptrs_aligned16 =
        ((reinterpret_cast<uintptr_t>(x) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(z) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(out) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(gamma) & 15ULL) == 0ULL);

    if constexpr (Mode == 1 || Mode == 2) {
        if (ptrs_aligned16 && group_size >= 256ULL && group_size <= 512ULL && (group_size & 7ULL) == 0ULL) {
            const uint64_t n_vec = group_size >> 3;
            const uint4* xv_ptr = static_cast<const uint4*>(x);
            const uint4* zv_ptr = static_cast<const uint4*>(z);
            uint4* ov_ptr = static_cast<uint4*>(out);
            const uint4* gv_half = static_cast<const uint4*>(gamma);
            const float4* gv_f32 = static_cast<const float4*>(gamma);
            for (uint64_t gid = static_cast<uint64_t>(blockIdx.x) * warps_per_blk + warp_in_blk;
                 gid < total_groups;
                 gid += stride) {
                const uint64_t g_idx = gid % num_groups;
                const uint64_t base_v = gid * n_vec;
                const uint64_t gbase_v = g_idx * n_vec;
                float y_reg[2][8];
                float sum_sq = 0.0f;
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    uint64_t v = static_cast<uint64_t>(lane) + static_cast<uint64_t>(r) * 32ULL;
                    if (v < n_vec) {
                        uint4 x_raw = xv_ptr[base_v + v];
                        uint4 z_raw = zv_ptr[base_v + v];
                        const uint16_t* xp = reinterpret_cast<const uint16_t*>(&x_raw);
                        const uint16_t* zp = reinterpret_cast<const uint16_t*>(&z_raw);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            float xf = (Mode == 2) ? bf16_to_f32(xp[j]) : f16_to_f32(xp[j]);
                            float zf = (Mode == 2) ? bf16_to_f32(zp[j]) : f16_to_f32(zp[j]);
                            float y = xf * (zf / (1.0f + __expf(-zf)));
                            y_reg[r][j] = y;
                            sum_sq = fmaf(y, y, sum_sq);
                        }
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum_sq += __shfl_xor_sync(0xFFFFFFFFU, sum_sq, off);
                }
                float inv_rms = rsqrtf(sum_sq * inv_gs + eps);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    uint64_t v = static_cast<uint64_t>(lane) + static_cast<uint64_t>(r) * 32ULL;
                    if (v < n_vec) {
                        uint4 out_raw;
                        uint16_t* op = reinterpret_cast<uint16_t*>(&out_raw);
                        if (gamma_is_f32) {
                            float4 g0 = gv_f32[(gbase_v + v) * 2ULL];
                            float4 g1 = gv_f32[(gbase_v + v) * 2ULL + 1ULL];
                            float gf[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                float val = y_reg[r][j] * inv_rms * gf[j];
                                op[j] = (Mode == 2) ? f32_to_bf16(val) : f32_to_f16(val);
                            }
                        } else {
                            uint4 g_raw = gv_half[gbase_v + v];
                            const uint16_t* gp = reinterpret_cast<const uint16_t*>(&g_raw);
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                float gf = (Mode == 2) ? bf16_to_f32(gp[j]) : f16_to_f32(gp[j]);
                                float val = y_reg[r][j] * inv_rms * gf;
                                op[j] = (Mode == 2) ? f32_to_bf16(val) : f32_to_f16(val);
                            }
                        }
                        ov_ptr[base_v + v] = out_raw;
                    }
                }
            }
            return;
        }
    } else {
        if (ptrs_aligned16 && group_size >= 128ULL && group_size <= 512ULL && (group_size & 3ULL) == 0ULL) {
            const uint64_t n_vec = group_size >> 2;
            const float4* xv_ptr = static_cast<const float4*>(x);
            const float4* zv_ptr = static_cast<const float4*>(z);
            const float4* gv_ptr = static_cast<const float4*>(gamma);
            float4* ov_ptr = static_cast<float4*>(out);
            for (uint64_t gid = static_cast<uint64_t>(blockIdx.x) * warps_per_blk + warp_in_blk;
                 gid < total_groups;
                 gid += stride) {
                const uint64_t g_idx = gid % num_groups;
                const uint64_t base_v = gid * n_vec;
                const uint64_t gbase_v = g_idx * n_vec;
                float4 y_reg[4];
                float sum_sq = 0.0f;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint64_t v = static_cast<uint64_t>(lane) + static_cast<uint64_t>(r) * 32ULL;
                    if (v < n_vec) {
                        float4 xf = xv_ptr[base_v + v];
                        float4 zf = zv_ptr[base_v + v];
                        float4 y;
                        y.x = xf.x * (zf.x / (1.0f + __expf(-zf.x)));
                        y.y = xf.y * (zf.y / (1.0f + __expf(-zf.y)));
                        y.z = xf.z * (zf.z / (1.0f + __expf(-zf.z)));
                        y.w = xf.w * (zf.w / (1.0f + __expf(-zf.w)));
                        y_reg[r] = y;
                        sum_sq = fmaf(y.x, y.x, sum_sq);
                        sum_sq = fmaf(y.y, y.y, sum_sq);
                        sum_sq = fmaf(y.z, y.z, sum_sq);
                        sum_sq = fmaf(y.w, y.w, sum_sq);
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum_sq += __shfl_xor_sync(0xFFFFFFFFU, sum_sq, off);
                }
                float inv_rms = rsqrtf(sum_sq * inv_gs + eps);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint64_t v = static_cast<uint64_t>(lane) + static_cast<uint64_t>(r) * 32ULL;
                    if (v < n_vec) {
                        float4 g = gv_ptr[gbase_v + v];
                        float4 y = y_reg[r];
                        ov_ptr[base_v + v] = make_float4(
                            y.x * inv_rms * g.x,
                            y.y * inv_rms * g.y,
                            y.z * inv_rms * g.z,
                            y.w * inv_rms * g.w
                        );
                    }
                }
            }
            return;
        }
    }

    // General coalesced register-cached path for group_size <= 512 (e.g. group_size=32, 64, 128, unaligned).
    if (group_size <= 512ULL) {
        for (uint64_t gid = static_cast<uint64_t>(blockIdx.x) * warps_per_blk + warp_in_blk;
             gid < total_groups;
             gid += stride) {
            const uint64_t g_idx = gid % num_groups;
            const uint64_t base = gid * group_size;
            const uint64_t gbase = g_idx * group_size;
            float y_reg[16];
            float sum_sq = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                uint64_t c = static_cast<uint64_t>(lane) + static_cast<uint64_t>(r) * 32ULL;
                if (c < group_size) {
                    float xf = ln_group_load<Mode>(x, base + c);
                    float zf = ln_group_load<Mode>(z, base + c);
                    float y = xf * (zf / (1.0f + __expf(-zf)));
                    y_reg[r] = y;
                    sum_sq = fmaf(y, y, sum_sq);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum_sq += __shfl_xor_sync(0xFFFFFFFFU, sum_sq, off);
            }
            float inv_rms = rsqrtf(sum_sq * inv_gs + eps);
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                uint64_t c = static_cast<uint64_t>(lane) + static_cast<uint64_t>(r) * 32ULL;
                if (c < group_size) {
                    float gf = gamma_is_f32 ? static_cast<const float*>(gamma)[gbase + c]
                                            : ln_group_load<Mode>(gamma, gbase + c);
                    ln_group_store<Mode>(out, base + c, y_reg[r] * inv_rms * gf);
                }
            }
        }
        return;
    }

    // Two-pass fallback for arbitrarily large group_size > 512.
    for (uint64_t gid = static_cast<uint64_t>(blockIdx.x) * warps_per_blk + warp_in_blk;
         gid < total_groups;
         gid += stride) {
        const uint64_t g_idx = gid % num_groups;
        const uint64_t base = gid * group_size;
        const uint64_t gbase = g_idx * group_size;
        float sum_sq = 0.0f;
        for (uint64_t c = static_cast<uint64_t>(lane); c < group_size; c += 32ULL) {
            float xf = ln_group_load<Mode>(x, base + c);
            float zf = ln_group_load<Mode>(z, base + c);
            float y = xf * (zf / (1.0f + __expf(-zf)));
            sum_sq = fmaf(y, y, sum_sq);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xFFFFFFFFU, sum_sq, off);
        }
        float inv_rms = rsqrtf(sum_sq * inv_gs + eps);
        for (uint64_t c = static_cast<uint64_t>(lane); c < group_size; c += 32ULL) {
            float xf = ln_group_load<Mode>(x, base + c);
            float zf = ln_group_load<Mode>(z, base + c);
            float y = xf * (zf / (1.0f + __expf(-zf)));
            float gf = gamma_is_f32 ? static_cast<const float*>(gamma)[gbase + c]
                                    : ln_group_load<Mode>(gamma, gbase + c);
            ln_group_store<Mode>(out, base + c, y * inv_rms * gf);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_layernorm_pre_silu_gate_group_f32(
    const void* x, const void* gamma, const void* z, void* out,
    uint64_t outer, uint64_t num_groups, uint64_t group_size, float eps, uint32_t gamma_is_f32
) {
    fused_layernorm_pre_silu_gate_group_impl<0>(x, gamma, z, out, outer, num_groups, group_size, eps, gamma_is_f32);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_layernorm_pre_silu_gate_group_f16(
    const void* x, const void* gamma, const void* z, void* out,
    uint64_t outer, uint64_t num_groups, uint64_t group_size, float eps, uint32_t gamma_is_f32
) {
    fused_layernorm_pre_silu_gate_group_impl<1>(x, gamma, z, out, outer, num_groups, group_size, eps, gamma_is_f32);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_layernorm_pre_silu_gate_group_bf16(
    const void* x, const void* gamma, const void* z, void* out,
    uint64_t outer, uint64_t num_groups, uint64_t group_size, float eps, uint32_t gamma_is_f32
) {
    fused_layernorm_pre_silu_gate_group_impl<2>(x, gamma, z, out, outer, num_groups, group_size, eps, gamma_is_f32);
}

// LayerNorm/RMSNorm VJP Stage 1: computes dx and saves per-row (mean, inv_std) for Stage 2 (dGamma/dBeta).
template <typename T, typename Acc, bool IsF16, bool IsBF16>
__device__ void layernorm_vjp_dx_impl(
    const T* x, const T* dy, const T* gamma, T* dx,
    double* row_mean, double* row_inv_std,
    uint64_t outer, uint64_t norm_size, double eps, double gamma_offset, uint32_t has_gamma, uint32_t is_rms
) {
    __shared__ Acc sdata[256];
    int tid = threadIdx.x;
    Acc inv_n = static_cast<Acc>(1.0 / static_cast<double>(norm_size));
    Acc eps_acc = static_cast<Acc>(eps);
    Acc g_off = static_cast<Acc>(gamma_offset);

    for (uint64_t row = blockIdx.x; row < outer; row += gridDim.x) {
        uint64_t base = row * norm_size;

        Acc mean = static_cast<Acc>(0);
        if (!is_rms) {
            Acc sum = static_cast<Acc>(0);
            for (uint64_t c = tid; c < norm_size; c += 256) {
                sum += load_norm_val<T, Acc, IsF16, IsBF16>(x, base + c);
            }
            mean = block_sum_256(sdata, tid, sum) * inv_n;
        }

        Acc var_sum = static_cast<Acc>(0);
        for (uint64_t c = tid; c < norm_size; c += 256) {
            Acc d = load_norm_val<T, Acc, IsF16, IsBF16>(x, base + c) - mean;
            var_sum += d * d;
        }
        Acc inv_std = rsqrt(block_sum_256(sdata, tid, var_sum) * inv_n + eps_acc);

        if (tid == 0 && row_mean != nullptr) {
            row_mean[row] = static_cast<double>(mean);
            row_inv_std[row] = static_cast<double>(inv_std);
        }

        Acc sum_g = static_cast<Acc>(0);
        Acc sum_gd = static_cast<Acc>(0);
        for (uint64_t c = tid; c < norm_size; c += 256) {
            Acc g = load_norm_val<T, Acc, IsF16, IsBF16>(dy, base + c);
            if (has_gamma) g *= (load_norm_val<T, Acc, IsF16, IsBF16>(gamma, c) + g_off);
            Acc d = load_norm_val<T, Acc, IsF16, IsBF16>(x, base + c) - mean;
            sum_g += g;
            sum_gd += g * d;
        }
        Acc mean_g = static_cast<Acc>(0);
        if (!is_rms) {
            mean_g = block_sum_256(sdata, tid, sum_g) * inv_n;
        }

        Acc mean_ghat = (block_sum_256(sdata, tid, sum_gd) * inv_n) * inv_std;

        for (uint64_t c = tid; c < norm_size; c += 256) {
            Acc x_hat = (load_norm_val<T, Acc, IsF16, IsBF16>(x, base + c) - mean) * inv_std;
            Acc g = load_norm_val<T, Acc, IsF16, IsBF16>(dy, base + c);
            if (has_gamma) g *= (load_norm_val<T, Acc, IsF16, IsBF16>(gamma, c) + g_off);
            Acc val = inv_std * (g - mean_g - x_hat * mean_ghat);
            store_norm_val<T, Acc, IsF16, IsBF16>(dx, base + c, val);
        }
    }
}

extern "C" __global__ void fused_layernorm_vjp_dx_f32(
    const float* x, const float* dy, const float* gamma, float* dx,
    double* row_mean, double* row_inv_std,
    uint64_t outer, uint64_t norm_size, double eps, double gamma_offset, uint32_t has_gamma, uint32_t is_rms
) {
    layernorm_vjp_dx_impl<float, float, false, false>(x, dy, gamma, dx, row_mean, row_inv_std, outer, norm_size, eps, gamma_offset, has_gamma, is_rms);
}

extern "C" __global__ void fused_layernorm_vjp_dx_f64(
    const double* x, const double* dy, const double* gamma, double* dx,
    double* row_mean, double* row_inv_std,
    uint64_t outer, uint64_t norm_size, double eps, double gamma_offset, uint32_t has_gamma, uint32_t is_rms
) {
    layernorm_vjp_dx_impl<double, double, false, false>(x, dy, gamma, dx, row_mean, row_inv_std, outer, norm_size, eps, gamma_offset, has_gamma, is_rms);
}

extern "C" __global__ void fused_layernorm_vjp_dx_f16(
    const uint16_t* x, const uint16_t* dy, const uint16_t* gamma, uint16_t* dx,
    double* row_mean, double* row_inv_std,
    uint64_t outer, uint64_t norm_size, double eps, double gamma_offset, uint32_t has_gamma, uint32_t is_rms
) {
    layernorm_vjp_dx_impl<uint16_t, float, true, false>(x, dy, gamma, dx, row_mean, row_inv_std, outer, norm_size, eps, gamma_offset, has_gamma, is_rms);
}

extern "C" __global__ void fused_layernorm_vjp_dx_bf16(
    const uint16_t* x, const uint16_t* dy, const uint16_t* gamma, uint16_t* dx,
    double* row_mean, double* row_inv_std,
    uint64_t outer, uint64_t norm_size, double eps, double gamma_offset, uint32_t has_gamma, uint32_t is_rms
) {
    layernorm_vjp_dx_impl<uint16_t, float, false, true>(x, dy, gamma, dx, row_mean, row_inv_std, outer, norm_size, eps, gamma_offset, has_gamma, is_rms);
}

// LayerNorm VJP Stage 2: computes dGamma and/or dBeta (1 block per feature c in [0, norm_size)).
template <typename T, typename Acc, bool IsF16, bool IsBF16>
__device__ void layernorm_vjp_gb_impl(
    const T* x, const T* dy, const double* row_mean, const double* row_inv_std,
    T* dGamma, T* dBeta, uint64_t outer, uint64_t norm_size,
    uint32_t has_gamma, uint32_t has_beta
) {
    __shared__ Acc sdata_g[256];
    __shared__ Acc sdata_b[256];
    int tid = threadIdx.x;

    for (uint64_t c = blockIdx.x; c < norm_size; c += gridDim.x) {
        Acc acc_g = static_cast<Acc>(0);
        Acc acc_b = static_cast<Acc>(0);
        for (uint64_t r = tid; r < outer; r += 256) {
            Acc dyv = load_norm_val<T, Acc, IsF16, IsBF16>(dy, r * norm_size + c);
            if (has_beta) acc_b += dyv;
            if (has_gamma) {
                Acc xv = load_norm_val<T, Acc, IsF16, IsBF16>(x, r * norm_size + c);
                Acc x_hat = (xv - static_cast<Acc>(row_mean[r])) * static_cast<Acc>(row_inv_std[r]);
                acc_g += dyv * x_hat;
            }
        }
        if (has_gamma) {
            Acc total_g = block_sum_256(sdata_g, tid, acc_g);
            if (tid == 0) store_norm_val<T, Acc, IsF16, IsBF16>(dGamma, c, total_g);
        }
        if (has_beta) {
            Acc total_b = block_sum_256(sdata_b, tid, acc_b);
            if (tid == 0) store_norm_val<T, Acc, IsF16, IsBF16>(dBeta, c, total_b);
        }
    }
}

extern "C" __global__ void fused_layernorm_vjp_gb_f32(
    const float* x, const float* dy, const double* row_mean, const double* row_inv_std,
    float* dGamma, float* dBeta, uint64_t outer, uint64_t norm_size, uint32_t has_gamma, uint32_t has_beta
) {
    layernorm_vjp_gb_impl<float, float, false, false>(x, dy, row_mean, row_inv_std, dGamma, dBeta, outer, norm_size, has_gamma, has_beta);
}

extern "C" __global__ void fused_layernorm_vjp_gb_f64(
    const double* x, const double* dy, const double* row_mean, const double* row_inv_std,
    double* dGamma, double* dBeta, uint64_t outer, uint64_t norm_size, uint32_t has_gamma, uint32_t has_beta
) {
    layernorm_vjp_gb_impl<double, double, false, false>(x, dy, row_mean, row_inv_std, dGamma, dBeta, outer, norm_size, has_gamma, has_beta);
}

extern "C" __global__ void fused_layernorm_vjp_gb_f16(
    const uint16_t* x, const uint16_t* dy, const double* row_mean, const double* row_inv_std,
    uint16_t* dGamma, uint16_t* dBeta, uint64_t outer, uint64_t norm_size, uint32_t has_gamma, uint32_t has_beta
) {
    layernorm_vjp_gb_impl<uint16_t, float, true, false>(x, dy, row_mean, row_inv_std, dGamma, dBeta, outer, norm_size, has_gamma, has_beta);
}

extern "C" __global__ void fused_layernorm_vjp_gb_bf16(
    const uint16_t* x, const uint16_t* dy, const double* row_mean, const double* row_inv_std,
    uint16_t* dGamma, uint16_t* dBeta, uint64_t outer, uint64_t norm_size, uint32_t has_gamma, uint32_t has_beta
) {
    layernorm_vjp_gb_impl<uint16_t, float, false, true>(x, dy, row_mean, row_inv_std, dGamma, dBeta, outer, norm_size, has_gamma, has_beta);
}

// Fast register-cached 128-bit Float32 LayerNorm/RMSNorm VJP dx kernel (norm_size % 4 == 0 && norm_size <= 4096).
// Reads x, dy, gamma once via float4 into registers, reduces via warp-shuffle + 8-float smem,
// writes float row_mean/row_inv_std (when non-null) and 128-bit dx.
extern "C" __global__ void fused_layernorm_vjp_dx_block_f32(
    const float* __restrict__ x, const float* __restrict__ dy, const float* __restrict__ gamma,
    float* __restrict__ dx, float* __restrict__ row_mean, float* __restrict__ row_inv_std,
    uint64_t outer, uint64_t norm_size, float eps, float gamma_offset, uint32_t has_gamma, uint32_t is_rms
) {
    __shared__ float smem0[8];
    __shared__ float smem1[8];
    uint64_t vec_n = norm_size >> 2;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31U;
    uint32_t wid = tid >> 5;
    float inv_n = 1.0f / static_cast<float>(norm_size);

    for (uint64_t row = blockIdx.x; row < outer; row += gridDim.x) {
        const float4* x4 = reinterpret_cast<const float4*>(x + row * norm_size);
        const float4* dy4 = reinterpret_cast<const float4*>(dy + row * norm_size);
        const float4* g4 = reinterpret_cast<const float4*>(gamma);
        float4* dx4 = reinterpret_cast<float4*>(dx + row * norm_size);

        float4 xv[4];
        float4 dyv[4];
        float4 gv[4];
        float sum_x = 0.0f;
        float sum_sq = 0.0f;
        uint32_t count = 0U;
        for (uint64_t vi = tid; vi < vec_n; vi += 256ULL) {
            float4 a = x4[vi];
            float4 b = dy4[vi];
            xv[count] = a;
            dyv[count] = b;
            if (has_gamma) {
                float4 g = g4[vi];
                g.x += gamma_offset; g.y += gamma_offset; g.z += gamma_offset; g.w += gamma_offset;
                gv[count] = g;
            }
            if (!is_rms) sum_x += (a.x + a.y) + (a.z + a.w);
            sum_sq += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
            count++;
        }

        // Reduce sum_x and sum_sq across block via warp shuffle + 8-float smem.
        for (int off = 16; off > 0; off >>= 1) {
            sum_x += __shfl_down_sync(0xFFFFFFFFU, sum_x, off);
            sum_sq += __shfl_down_sync(0xFFFFFFFFU, sum_sq, off);
        }
        if (lane == 0U) {
            smem0[wid] = sum_x;
            smem1[wid] = sum_sq;
        }
        __syncthreads();
        if (wid == 0U) {
            float sx = (lane < 8U) ? smem0[lane] : 0.0f;
            float sq = (lane < 8U) ? smem1[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) {
                sx += __shfl_down_sync(0xFFFFFFFFU, sx, off);
                sq += __shfl_down_sync(0xFFFFFFFFU, sq, off);
            }
            if (lane == 0U) {
                float mean = is_rms ? 0.0f : (sx * inv_n);
                float var = is_rms ? (sq * inv_n) : fmaxf(0.0f, sq * inv_n - mean * mean);
                float inv_std = rsqrtf(var + eps);
                smem0[0] = mean;
                smem1[0] = inv_std;
                if (row_mean != nullptr) row_mean[row] = mean;
                if (row_inv_std != nullptr) row_inv_std[row] = inv_std;
            }
        }
        __syncthreads();
        float mean = smem0[0];
        float inv_std = smem1[0];
        __syncthreads();

        float sum_dyg = 0.0f;
        float sum_dyg_xhat = 0.0f;
        for (uint32_t k = 0U; k < count; ++k) {
            float4 a = xv[k];
            float4 b = dyv[k];
            float d0 = has_gamma ? (b.x * gv[k].x) : b.x;
            float d1 = has_gamma ? (b.y * gv[k].y) : b.y;
            float d2 = has_gamma ? (b.z * gv[k].z) : b.z;
            float d3 = has_gamma ? (b.w * gv[k].w) : b.w;
            if (!is_rms) sum_dyg += (d0 + d1) + (d2 + d3);
            sum_dyg_xhat += d0 * ((a.x - mean) * inv_std) + d1 * ((a.y - mean) * inv_std) +
                            d2 * ((a.z - mean) * inv_std) + d3 * ((a.w - mean) * inv_std);
        }
        for (int off = 16; off > 0; off >>= 1) {
            sum_dyg += __shfl_down_sync(0xFFFFFFFFU, sum_dyg, off);
            sum_dyg_xhat += __shfl_down_sync(0xFFFFFFFFU, sum_dyg_xhat, off);
        }
        if (lane == 0U) {
            smem0[wid] = sum_dyg;
            smem1[wid] = sum_dyg_xhat;
        }
        __syncthreads();
        if (wid == 0U) {
            float s0 = (lane < 8U) ? smem0[lane] : 0.0f;
            float s1 = (lane < 8U) ? smem1[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) {
                s0 += __shfl_down_sync(0xFFFFFFFFU, s0, off);
                s1 += __shfl_down_sync(0xFFFFFFFFU, s1, off);
            }
            if (lane == 0U) {
                smem0[0] = is_rms ? 0.0f : (s0 * inv_n);
                smem1[0] = s1 * inv_n;
            }
        }
        __syncthreads();
        float mean_dyg = smem0[0];
        float mean_dyg_xhat = smem1[0];
        if (row + gridDim.x < outer) __syncthreads();

        uint32_t k = 0U;
        for (uint64_t vi = tid; vi < vec_n; vi += 256ULL) {
            float4 a = xv[k];
            float4 b = dyv[k];
            float d0 = has_gamma ? (b.x * gv[k].x) : b.x;
            float d1 = has_gamma ? (b.y * gv[k].y) : b.y;
            float d2 = has_gamma ? (b.z * gv[k].z) : b.z;
            float d3 = has_gamma ? (b.w * gv[k].w) : b.w;
            float4 res;
            res.x = inv_std * (d0 - mean_dyg - ((a.x - mean) * inv_std) * mean_dyg_xhat);
            res.y = inv_std * (d1 - mean_dyg - ((a.y - mean) * inv_std) * mean_dyg_xhat);
            res.z = inv_std * (d2 - mean_dyg - ((a.z - mean) * inv_std) * mean_dyg_xhat);
            res.w = inv_std * (d3 - mean_dyg - ((a.w - mean) * inv_std) * mean_dyg_xhat);
            dx4[vi] = res;
            k++;
        }
    }
}

// Coalesced 2D multi-block Float32 LayerNorm/RMSNorm VJP dGamma/dBeta kernel.
// blockDim = (32, 8), gridDim = (ceil(norm_size/32), numRowTiles).
extern "C" __global__ void fused_layernorm_vjp_gb_tiled_f32(
    const float* __restrict__ x, const float* __restrict__ dy,
    const float* __restrict__ row_mean, const float* __restrict__ row_inv_std,
    float* __restrict__ dGamma, float* __restrict__ dBeta,
    uint64_t outer, uint64_t norm_size, uint32_t has_gamma, uint32_t has_beta
) {
    __shared__ float smem_g[8][32];
    __shared__ float smem_b[8][32];
    uint64_t c = static_cast<uint64_t>(blockIdx.x) * 32ULL + threadIdx.x;
    uint64_t row_start = static_cast<uint64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    uint64_t row_stride = static_cast<uint64_t>(gridDim.y) * blockDim.y;
    float acc_g = 0.0f;
    float acc_b = 0.0f;
    if (c < norm_size) {
        for (uint64_t r = row_start; r < outer; r += row_stride) {
            float dyv = dy[r * norm_size + c];
            if (has_beta) acc_b += dyv;
            if (has_gamma) {
                float x_hat = (x[r * norm_size + c] - row_mean[r]) * row_inv_std[r];
                acc_g += dyv * x_hat;
            }
        }
    }
    if (has_gamma) smem_g[threadIdx.y][threadIdx.x] = acc_g;
    if (has_beta)  smem_b[threadIdx.y][threadIdx.x] = acc_b;
    __syncthreads();
    if (threadIdx.y == 0U && c < norm_size) {
        if (has_gamma) {
            float tot = smem_g[0][threadIdx.x] + smem_g[1][threadIdx.x] +
                        smem_g[2][threadIdx.x] + smem_g[3][threadIdx.x] +
                        smem_g[4][threadIdx.x] + smem_g[5][threadIdx.x] +
                        smem_g[6][threadIdx.x] + smem_g[7][threadIdx.x];
            if (gridDim.y == 1U) dGamma[c] = tot;
            else atomicAdd(&dGamma[c], tot);
        }
        if (has_beta) {
            float tot = smem_b[0][threadIdx.x] + smem_b[1][threadIdx.x] +
                        smem_b[2][threadIdx.x] + smem_b[3][threadIdx.x] +
                        smem_b[4][threadIdx.x] + smem_b[5][threadIdx.x] +
                        smem_b[6][threadIdx.x] + smem_b[7][threadIdx.x];
            if (gridDim.y == 1U) dBeta[c] = tot;
            else atomicAdd(&dBeta[c], tot);
        }
    }
}

// Direct contiguous-middle-axis LayerNorm/RMSNorm for layout [Outer, Norm, Inner]
// (e.g., NHWC spatial LayerNorm with axes=[1,2] where Outer=B, Norm=H*W, Inner=C).
// Uses pure FP32 shifted-variance two-kernel split-S execution for full SM occupancy on
// high-SM GPUs (zero FP64 instructions, zero transposes, 100% coalesced Inner accesses,
// and 100% race-free in-place out==x support via stats[o, c, 2] = x0).
// Launch both with blockDim = (32, 8, 1), gridDim = ((Inner+31)/32, min(Outer, 65535), splitS).
#define DEFINE_LAYERNORM_MID(SUFFIX, T, LOAD_EXPR, STORE_EXPR)                                            \
extern "C" __global__ void fused_layernorm_mid_stats_##SUFFIX(                                            \
    const T* __restrict__ x,                                                                              \
    const T* __restrict__ res,                                                                            \
    float* __restrict__ stats,                                                                            \
    uint64_t outer,                                                                                       \
    uint64_t norm_size,                                                                                   \
    uint64_t inner,                                                                                       \
    uint32_t is_rms,                                                                                      \
    uint32_t res_mode) {                                                                                  \
    __shared__ float s_sum[8][32];                                                                        \
    __shared__ float s_sum2[8][32];                                                                       \
    uint32_t tx = threadIdx.x;                                                                            \
    uint32_t ty = threadIdx.y;                                                                            \
    uint64_t c = static_cast<uint64_t>(blockIdx.x) * 32ULL + tx;                                          \
    bool valid_c = (c < inner);                                                                           \
    uint64_t chunk = (norm_size + gridDim.z - 1ULL) / gridDim.z;                                          \
    uint64_t s_start = static_cast<uint64_t>(blockIdx.z) * chunk;                                         \
    uint64_t s_end = s_start + chunk;                                                                     \
    if (s_end > norm_size) s_end = norm_size;                                                             \
    for (uint64_t o = blockIdx.y; o < outer; o += gridDim.y) {                                            \
        uint64_t base = o * norm_size * inner + c;                                                        \
        float x0 = 0.0f;                                                                                  \
        if (valid_c && !is_rms) {                                                                         \
            x0 = LOAD_EXPR(x[base]);                                                                      \
            if (res_mode == 1U) x0 += LOAD_EXPR(res[base]);                                               \
        }                                                                                                 \
        float sum = 0.0f;                                                                                 \
        float sum2 = 0.0f;                                                                                \
        if (valid_c) {                                                                                    \
            for (uint64_t s = s_start + ty; s < s_end; s += 8ULL) {                                       \
                uint64_t off = base + s * inner;                                                          \
                float v = LOAD_EXPR(x[off]);                                                              \
                if (res_mode == 1U) v += LOAD_EXPR(res[off]);                                             \
                float d = v - x0;                                                                         \
                sum += d;                                                                                 \
                sum2 = fmaf(d, d, sum2);                                                                  \
            }                                                                                             \
        }                                                                                                 \
        s_sum[ty][tx] = sum;                                                                              \
        s_sum2[ty][tx] = sum2;                                                                            \
        __syncthreads();                                                                                  \
        if (ty == 0U && valid_c) {                                                                        \
            float tot_s = s_sum[0][tx] + s_sum[1][tx] + s_sum[2][tx] + s_sum[3][tx] +                     \
                          s_sum[4][tx] + s_sum[5][tx] + s_sum[6][tx] + s_sum[7][tx];                      \
            float tot_s2 = s_sum2[0][tx] + s_sum2[1][tx] + s_sum2[2][tx] + s_sum2[3][tx] +                \
                           s_sum2[4][tx] + s_sum2[5][tx] + s_sum2[6][tx] + s_sum2[7][tx];                 \
            uint64_t st_off = (o * inner + c) * 3ULL;                                                     \
            if (gridDim.z == 1U) {                                                                        \
                stats[st_off + 0ULL] = tot_s;                                                             \
                stats[st_off + 1ULL] = tot_s2;                                                            \
                stats[st_off + 2ULL] = x0;                                                                \
            } else {                                                                                      \
                atomicAdd(&stats[st_off + 0ULL], tot_s);                                                  \
                atomicAdd(&stats[st_off + 1ULL], tot_s2);                                                 \
                if (blockIdx.z == 0U) stats[st_off + 2ULL] = x0;                                          \
            }                                                                                             \
        }                                                                                                 \
        __syncthreads();                                                                                  \
    }                                                                                                     \
}                                                                                                         \
                                                                                                          \
extern "C" __global__ void fused_layernorm_mid_apply_##SUFFIX(                                            \
    const T* __restrict__ x,                                                                              \
    const T* __restrict__ gamma,                                                                          \
    const T* __restrict__ beta,                                                                           \
    const T* __restrict__ res,                                                                            \
    const float* __restrict__ stats,                                                                      \
    T* __restrict__ out,                                                                                  \
    uint64_t outer,                                                                                       \
    uint64_t norm_size,                                                                                   \
    uint64_t inner,                                                                                       \
    float epsilon,                                                                                        \
    float gamma_offset,                                                                                   \
    uint32_t has_gamma,                                                                                   \
    uint32_t has_beta,                                                                                    \
    uint32_t is_rms,                                                                                      \
    uint32_t res_mode) {                                                                                  \
    uint32_t tx = threadIdx.x;                                                                            \
    uint32_t ty = threadIdx.y;                                                                            \
    uint64_t c = static_cast<uint64_t>(blockIdx.x) * 32ULL + tx;                                          \
    if (c >= inner) return;                                                                               \
    uint64_t chunk = (norm_size + gridDim.z - 1ULL) / gridDim.z;                                          \
    uint64_t s_start = static_cast<uint64_t>(blockIdx.z) * chunk;                                         \
    uint64_t s_end = s_start + chunk;                                                                     \
    if (s_end > norm_size) s_end = norm_size;                                                             \
    float inv_n = 1.0f / static_cast<float>(norm_size);                                                   \
    for (uint64_t o = blockIdx.y; o < outer; o += gridDim.y) {                                            \
        uint64_t st_off = (o * inner + c) * 3ULL;                                                         \
        float mean_d = is_rms ? 0.0f : (stats[st_off + 0ULL] * inv_n);                                    \
        float x0 = is_rms ? 0.0f : stats[st_off + 2ULL];                                                  \
        float mean = is_rms ? 0.0f : (x0 + mean_d);                                                       \
        float var = stats[st_off + 1ULL] * inv_n - mean_d * mean_d;                                       \
        if (var < 0.0f) var = 0.0f;                                                                       \
        float inv_std = rsqrtf(var + epsilon);                                                            \
        uint64_t base = o * norm_size * inner + c;                                                        \
        for (uint64_t s = s_start + ty; s < s_end; s += 8ULL) {                                           \
            uint64_t off = base + s * inner;                                                              \
            float v = LOAD_EXPR(x[off]);                                                                  \
            if (res_mode == 1U) v += LOAD_EXPR(res[off]);                                                 \
            float y = (v - mean) * inv_std;                                                               \
            if (has_gamma & 1U) {                                                                         \
                float gv = (has_gamma & 4U) ? reinterpret_cast<const float*>(gamma)[s] : LOAD_EXPR(gamma[s]); \
                y *= (gv + gamma_offset);                                                                 \
            }                                                                                             \
            if (has_beta & 1U) {                                                                          \
                float bv = (has_beta & 4U) ? reinterpret_cast<const float*>(beta)[s] : LOAD_EXPR(beta[s]); \
                y += bv;                                                                                  \
            }                                                                                             \
            if (res_mode == 2U) y += LOAD_EXPR(res[off]);                                                 \
            out[off] = STORE_EXPR(y);                                                                     \
        }                                                                                                 \
    }                                                                                                     \
}

#define LN_MID_ID(v) (v)
DEFINE_LAYERNORM_MID(f32,  float,    LN_MID_ID,  LN_MID_ID)
DEFINE_LAYERNORM_MID(f16,  uint16_t, f16_to_f32, f32_to_f16)
DEFINE_LAYERNORM_MID(bf16, uint16_t, bf16_to_f32, f32_to_bf16)

// Direct contiguous-middle-axis LayerNorm/RMSNorm VJP for Float32 layout [Outer, Norm, Inner].
// Pure FP32 shifted-variance split-S two-kernel path: zero FP64 instructions, zero transposes,
// full SM occupancy, 100% coalesced Inner accesses, and fused warp-reduced dGamma/dBeta.
// Launch both with blockDim = (32, 8, 1), gridDim = ((Inner+31)/32, min(Outer, 65535), splitS).
extern "C" __global__ void fused_layernorm_vjp_mid_stats_f32(
    const float* __restrict__ x,
    const float* __restrict__ dy,
    const float* __restrict__ gamma,
    float* __restrict__ stats,
    uint64_t outer,
    uint64_t norm_size,
    uint64_t inner,
    float gamma_offset,
    uint32_t has_gamma,
    uint32_t is_rms) {
    __shared__ float s_d[8][32];
    __shared__ float s_d2[8][32];
    __shared__ float s_dyg[8][32];
    __shared__ float s_dygd[8][32];

    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint64_t c = static_cast<uint64_t>(blockIdx.x) * 32ULL + tx;
    bool valid_c = (c < inner);
    uint64_t chunk = (norm_size + gridDim.z - 1ULL) / gridDim.z;
    uint64_t s_start = static_cast<uint64_t>(blockIdx.z) * chunk;
    uint64_t s_end = s_start + chunk;
    if (s_end > norm_size) s_end = norm_size;

    for (uint64_t o = blockIdx.y; o < outer; o += gridDim.y) {
        uint64_t base = o * norm_size * inner + c;
        float x0 = (valid_c && !is_rms) ? x[base] : 0.0f;
        float sum_d = 0.0f;
        float sum_d2 = 0.0f;
        float sum_dyg = 0.0f;
        float sum_dygd = 0.0f;
        if (valid_c) {
            for (uint64_t s = s_start + ty; s < s_end; s += 8ULL) {
                uint64_t off = base + s * inner;
                float d = x[off] - x0;
                float dyv = dy[off];
                float g = has_gamma ? (gamma[s] + gamma_offset) : 1.0f;
                float dyg = dyv * g;
                sum_d += d;
                sum_d2 = fmaf(d, d, sum_d2);
                sum_dyg += dyg;
                sum_dygd = fmaf(dyg, d, sum_dygd);
            }
        }
        s_d[ty][tx] = sum_d;
        s_d2[ty][tx] = sum_d2;
        s_dyg[ty][tx] = sum_dyg;
        s_dygd[ty][tx] = sum_dygd;
        __syncthreads();
        if (ty == 0U && valid_c) {
            float td = s_d[0][tx] + s_d[1][tx] + s_d[2][tx] + s_d[3][tx] +
                       s_d[4][tx] + s_d[5][tx] + s_d[6][tx] + s_d[7][tx];
            float td2 = s_d2[0][tx] + s_d2[1][tx] + s_d2[2][tx] + s_d2[3][tx] +
                        s_d2[4][tx] + s_d2[5][tx] + s_d2[6][tx] + s_d2[7][tx];
            float tdyg = s_dyg[0][tx] + s_dyg[1][tx] + s_dyg[2][tx] + s_dyg[3][tx] +
                         s_dyg[4][tx] + s_dyg[5][tx] + s_dyg[6][tx] + s_dyg[7][tx];
            float tdygd = s_dygd[0][tx] + s_dygd[1][tx] + s_dygd[2][tx] + s_dygd[3][tx] +
                          s_dygd[4][tx] + s_dygd[5][tx] + s_dygd[6][tx] + s_dygd[7][tx];
            uint64_t st_off = (o * inner + c) * 5ULL;
            if (gridDim.z == 1U) {
                stats[st_off + 0ULL] = td;
                stats[st_off + 1ULL] = td2;
                stats[st_off + 2ULL] = tdyg;
                stats[st_off + 3ULL] = tdygd;
                stats[st_off + 4ULL] = x0;
            } else {
                atomicAdd(&stats[st_off + 0ULL], td);
                atomicAdd(&stats[st_off + 1ULL], td2);
                atomicAdd(&stats[st_off + 2ULL], tdyg);
                atomicAdd(&stats[st_off + 3ULL], tdygd);
                if (blockIdx.z == 0U) stats[st_off + 4ULL] = x0;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void fused_layernorm_vjp_mid_apply_f32(
    const float* __restrict__ x,
    const float* __restrict__ dy,
    const float* __restrict__ gamma,
    const float* __restrict__ stats,
    float* __restrict__ dx,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta,
    uint64_t outer,
    uint64_t norm_size,
    uint64_t inner,
    float epsilon,
    float gamma_offset,
    uint32_t has_gamma,
    uint32_t has_dgamma,
    uint32_t has_dbeta,
    uint32_t is_rms) {
    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint64_t c = static_cast<uint64_t>(blockIdx.x) * 32ULL + tx;
    bool valid_c = (c < inner);
    uint64_t chunk = (norm_size + gridDim.z - 1ULL) / gridDim.z;
    uint64_t s_start = static_cast<uint64_t>(blockIdx.z) * chunk;
    uint64_t s_end = s_start + chunk;
    if (s_end > norm_size) s_end = norm_size;
    float inv_n = 1.0f / static_cast<float>(norm_size);

    for (uint64_t o = blockIdx.y; o < outer; o += gridDim.y) {
        float mean = 0.0f;
        float inv_std = 0.0f;
        float c1 = 0.0f;
        float c2 = 0.0f;
        if (valid_c) {
            uint64_t st_off = (o * inner + c) * 5ULL;
            float mean_d = is_rms ? 0.0f : (stats[st_off + 0ULL] * inv_n);
            float x0 = is_rms ? 0.0f : stats[st_off + 4ULL];
            mean = is_rms ? 0.0f : (x0 + mean_d);
            float var = stats[st_off + 1ULL] * inv_n - mean_d * mean_d;
            if (var < 0.0f) var = 0.0f;
            inv_std = rsqrtf(var + epsilon);
            float tot_dyg = stats[st_off + 2ULL];
            float tot_dygd = stats[st_off + 3ULL];
            c1 = is_rms ? 0.0f : (tot_dyg * inv_n);
            c2 = ((tot_dygd - mean_d * tot_dyg) * inv_std) * inv_n;
        }
        uint64_t base = o * norm_size * inner + c;
        for (uint64_t s = s_start + ty; s < s_end; s += 8ULL) {
            float dg_lane = 0.0f;
            float db_lane = 0.0f;
            if (valid_c) {
                uint64_t off = base + s * inner;
                float xv = x[off];
                float dyv = dy[off];
                float g = has_gamma ? (gamma[s] + gamma_offset) : 1.0f;
                float x_hat = (xv - mean) * inv_std;
                dx[off] = inv_std * (dyv * g - c1 - x_hat * c2);
                if (has_dgamma) dg_lane = dyv * x_hat;
                if (has_dbeta)  db_lane = dyv;
            }
            if (has_dgamma || has_dbeta) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    if (has_dgamma) dg_lane += __shfl_down_sync(0xFFFFFFFFu, dg_lane, offset);
                    if (has_dbeta)  db_lane += __shfl_down_sync(0xFFFFFFFFu, db_lane, offset);
                }
                if (tx == 0U) {
                    if (has_dgamma) atomicAdd(&dgamma[s], dg_lane);
                    if (has_dbeta)  atomicAdd(&dbeta[s], db_lane);
                }
            }
        }
    }
}

// Single-pass register-cached middle-axis LayerNorm/RMSNorm for Float32 when norm_size <= 256.
// Eliminates stats scratch buffer, MemsetD8Async, and second read pass over x.
// Launch with blockDim = (32, 16, 1), gridDim = ((Inner+31)/32, min(Outer, 65535), 1).
extern "C" __global__ void fused_layernorm_mid_reg_f32(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ res,
    float* __restrict__ out,
    uint64_t outer,
    uint64_t norm_size,
    uint64_t inner,
    float epsilon,
    float gamma_offset,
    uint32_t has_gamma,
    uint32_t has_beta,
    uint32_t is_rms,
    uint32_t res_mode) {
    __shared__ float s_sum[16][32];
    __shared__ float s_sum2[16][32];
    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint64_t c = static_cast<uint64_t>(blockIdx.x) * 32ULL + tx;
    bool valid_c = (c < inner);
    float inv_n = 1.0f / static_cast<float>(norm_size);

    for (uint64_t o = blockIdx.y; o < outer; o += gridDim.y) {
        uint64_t base = o * norm_size * inner + c;
        float vals[16];
        float x0 = 0.0f;
        if (valid_c && !is_rms) {
            x0 = x[base];
            if (res_mode == 1U) x0 += res[base];
        }
        float sum_d = 0.0f;
        float sum_d2 = 0.0f;
        if (valid_c) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                uint64_t s = static_cast<uint64_t>(k) * 16ULL + ty;
                if (s < norm_size) {
                    uint64_t off = base + s * inner;
                    float v = x[off];
                    if (res_mode == 1U) v += res[off];
                    vals[k] = v;
                    float d = v - x0;
                    sum_d += d;
                    sum_d2 = fmaf(d, d, sum_d2);
                }
            }
        }
        s_sum[ty][tx] = sum_d;
        s_sum2[ty][tx] = sum_d2;
        __syncthreads();
        for (uint32_t stride = 8U; stride > 0U; stride >>= 1) {
            if (ty < stride) {
                s_sum[ty][tx] += s_sum[ty + stride][tx];
                s_sum2[ty][tx] += s_sum2[ty + stride][tx];
            }
            __syncthreads();
        }
        float mean_d = is_rms ? 0.0f : (s_sum[0][tx] * inv_n);
        float mean = is_rms ? 0.0f : (x0 + mean_d);
        float var = s_sum2[0][tx] * inv_n - mean_d * mean_d;
        if (var < 0.0f) var = 0.0f;
        float inv_std = rsqrtf(var + epsilon);
        if (valid_c) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                uint64_t s = static_cast<uint64_t>(k) * 16ULL + ty;
                if (s < norm_size) {
                    float y = (vals[k] - mean) * inv_std;
                    if (has_gamma) y *= (gamma[s] + gamma_offset);
                    if (has_beta)  y += beta[s];
                    uint64_t off = base + s * inner;
                    if (res_mode == 2U) y += res[off];
                    out[off] = y;
                }
            }
        }
        __syncthreads();
    }
}

// Single-pass register-cached middle-axis LayerNorm/RMSNorm VJP for Float32 when norm_size <= 256.
// Eliminates stats scratch buffer, stats MemsetD8Async, and second read pass over x and dy.
// Launch with blockDim = (32, 16, 1), gridDim = ((Inner+31)/32, min(Outer, 65535), 1).
extern "C" __global__ void fused_layernorm_vjp_mid_reg_f32(
    const float* __restrict__ x,
    const float* __restrict__ dy,
    const float* __restrict__ gamma,
    float* __restrict__ dx,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta,
    uint64_t outer,
    uint64_t norm_size,
    uint64_t inner,
    float epsilon,
    float gamma_offset,
    uint32_t has_gamma,
    uint32_t has_dgamma,
    uint32_t has_dbeta,
    uint32_t is_rms) {
    __shared__ float s_d[16][32];
    __shared__ float s_d2[16][32];
    __shared__ float s_dyg[16][32];
    __shared__ float s_dygd[16][32];
    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint64_t c = static_cast<uint64_t>(blockIdx.x) * 32ULL + tx;
    bool valid_c = (c < inner);
    float inv_n = 1.0f / static_cast<float>(norm_size);

    for (uint64_t o = blockIdx.y; o < outer; o += gridDim.y) {
        uint64_t base = o * norm_size * inner + c;
        float x_reg[16];
        float dy_reg[16];
        float x0 = (valid_c && !is_rms) ? x[base] : 0.0f;
        float sum_d = 0.0f;
        float sum_d2 = 0.0f;
        float sum_dyg = 0.0f;
        float sum_dygd = 0.0f;
        if (valid_c) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                uint64_t s = static_cast<uint64_t>(k) * 16ULL + ty;
                if (s < norm_size) {
                    uint64_t off = base + s * inner;
                    float xv = x[off];
                    float dyv = dy[off];
                    float g = has_gamma ? (gamma[s] + gamma_offset) : 1.0f;
                    x_reg[k] = xv;
                    dy_reg[k] = dyv;
                    float d = xv - x0;
                    float dyg = dyv * g;
                    sum_d += d;
                    sum_d2 = fmaf(d, d, sum_d2);
                    sum_dyg += dyg;
                    sum_dygd = fmaf(dyg, d, sum_dygd);
                }
            }
        }
        s_d[ty][tx] = sum_d;
        s_d2[ty][tx] = sum_d2;
        s_dyg[ty][tx] = sum_dyg;
        s_dygd[ty][tx] = sum_dygd;
        __syncthreads();
        for (uint32_t stride = 8U; stride > 0U; stride >>= 1) {
            if (ty < stride) {
                s_d[ty][tx] += s_d[ty + stride][tx];
                s_d2[ty][tx] += s_d2[ty + stride][tx];
                s_dyg[ty][tx] += s_dyg[ty + stride][tx];
                s_dygd[ty][tx] += s_dygd[ty + stride][tx];
            }
            __syncthreads();
        }
        float mean_d = is_rms ? 0.0f : (s_d[0][tx] * inv_n);
        float mean = is_rms ? 0.0f : (x0 + mean_d);
        float var = s_d2[0][tx] * inv_n - mean_d * mean_d;
        if (var < 0.0f) var = 0.0f;
        float inv_std = rsqrtf(var + epsilon);
        float tot_dyg = s_dyg[0][tx];
        float tot_dygd = s_dygd[0][tx];
        float c1 = is_rms ? 0.0f : (tot_dyg * inv_n);
        float c2 = ((tot_dygd - mean_d * tot_dyg) * inv_std) * inv_n;

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            uint64_t s = static_cast<uint64_t>(k) * 16ULL + ty;
            if (s < norm_size) {
                float dg_lane = 0.0f;
                float db_lane = 0.0f;
                if (valid_c) {
                    float x_hat = (x_reg[k] - mean) * inv_std;
                    float dyv = dy_reg[k];
                    float g = has_gamma ? (gamma[s] + gamma_offset) : 1.0f;
                    dx[base + s * inner] = inv_std * (dyv * g - c1 - x_hat * c2);
                    if (has_dgamma) dg_lane = dyv * x_hat;
                    if (has_dbeta)  db_lane = dyv;
                }
                if (has_dgamma || has_dbeta) {
                    #pragma unroll
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        if (has_dgamma) dg_lane += __shfl_down_sync(0xFFFFFFFFu, dg_lane, offset);
                        if (has_dbeta)  db_lane += __shfl_down_sync(0xFFFFFFFFu, db_lane, offset);
                    }
                    if (tx == 0U) {
                        if (has_dgamma) atomicAdd(&dgamma[s], dg_lane);
                        if (has_dbeta)  atomicAdd(&dbeta[s], db_lane);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 5. FusedScaledDotProductAttention (FlashAttention-style online softmax)
// ============================================================================

#define SDPA_BLOCK_SIZE 128
#define SDPA_MAX_HEAD_DIM 1024

// Passed by value (184 bytes, 8-byte aligned). Must match ptx.SDPASpec.
struct SDPASpec {
    uint64_t batch_size;
    uint64_t num_heads;
    uint64_t num_kv_heads;
    uint64_t seq_len;
    uint64_t kv_len;
    uint64_t head_dim;
    uint64_t q_batch_stride;
    uint64_t q_head_stride;
    uint64_t q_seq_stride;
    uint64_t kv_batch_stride;
    uint64_t kv_head_stride;
    uint64_t kv_seq_stride;
    uint64_t mask_batch_stride;
    uint64_t mask_head_stride;
    uint64_t mask_seq_stride;
    uint64_t mask_kv_stride;
    uint64_t bias_batch_stride;
    uint64_t bias_head_stride;
    uint64_t bias_seq_stride;
    uint64_t bias_kv_stride;
    double scale;
    uint32_t causal;
    uint32_t mask_mode;   // 0=none, 1=bool, 2=additive
    uint32_t has_bias;
    uint32_t has_seqlens;
};

template <typename T, typename Acc, bool IsF16, bool IsBF16>
__device__ void sdpa_impl(
    const T* q, const T* k, const T* v,
    const uint8_t* mask_raw, const T* bias,
    const int32_t* q_lens, const int32_t* kv_lens,
    T* out, SDPASpec spec
) {
    __shared__ Acc s_q[SDPA_MAX_HEAD_DIM];
    __shared__ Acc s_out[SDPA_MAX_HEAD_DIM];
    __shared__ Acc s_scores[SDPA_BLOCK_SIZE];
    __shared__ Acc s_red[SDPA_BLOCK_SIZE];

    int tid = threadIdx.x;
    uint64_t total_rows = spec.batch_size * spec.num_heads * spec.seq_len;
    uint64_t group_size = spec.num_heads / spec.num_kv_heads;
    uint64_t head_dim = spec.head_dim;
    Acc scale = static_cast<Acc>(spec.scale);
    const T* mask_typed = reinterpret_cast<const T*>(mask_raw);

    for (uint64_t row = blockIdx.x; row < total_rows; row += gridDim.x) {
        uint64_t q_pos = row % spec.seq_len;
        uint64_t tmp = row / spec.seq_len;
        uint64_t h = tmp % spec.num_heads;
        uint64_t b = tmp / spec.num_heads;
        uint64_t kv_h = h / group_size;

        uint64_t q_base = b * spec.q_batch_stride + h * spec.q_head_stride + q_pos * spec.q_seq_stride;
        uint64_t kv_base = b * spec.kv_batch_stride + kv_h * spec.kv_head_stride;

        // Determine active query/key bounds.
        bool padded_q = false;
        uint64_t kv_limit = spec.kv_len;
        if (spec.has_seqlens) {
            int32_t ql = q_lens[b];
            int32_t kvl = kv_lens[b];
            if (ql <= 0 || q_pos >= static_cast<uint64_t>(ql)) {
                padded_q = true;
            }
            if (kvl <= 0) {
                kv_limit = 0;
            } else if (static_cast<uint64_t>(kvl) < kv_limit) {
                kv_limit = static_cast<uint64_t>(kvl);
            }
        }
        if (spec.causal && (q_pos + 1ULL) < kv_limit) {
            kv_limit = q_pos + 1ULL;
        }

        if (padded_q || kv_limit == 0) {
            for (uint64_t d = tid; d < head_dim; d += SDPA_BLOCK_SIZE) {
                store_norm_val<T, Acc, IsF16, IsBF16>(out, q_base + d, static_cast<Acc>(0));
            }
            continue;
        }

        // Cache Q row and zero O accumulator in shared memory.
        for (uint64_t d = tid; d < head_dim; d += SDPA_BLOCK_SIZE) {
            s_q[d] = load_norm_val<T, Acc, IsF16, IsBF16>(q, q_base + d);
            s_out[d] = static_cast<Acc>(0);
        }
        __syncthreads();

        uint64_t mask_row_base = b * spec.mask_batch_stride + h * spec.mask_head_stride + q_pos * spec.mask_seq_stride;
        uint64_t bias_row_base = b * spec.bias_batch_stride + h * spec.bias_head_stride + q_pos * spec.bias_seq_stride;

        Acc running_max = static_cast<Acc>(-INFINITY);
        Acc running_sum = static_cast<Acc>(0);

        for (uint64_t tile_start = 0; tile_start < kv_limit; tile_start += SDPA_BLOCK_SIZE) {
            uint64_t tile_len = kv_limit - tile_start;
            if (tile_len > SDPA_BLOCK_SIZE) tile_len = SDPA_BLOCK_SIZE;

            // Warp-collaborative coalesced Q.K dot products: 4 warps compute 4 keys in parallel,
            // with all 32 lanes reading consecutive head_dim elements (100% coalesced).
            int warp_id = tid >> 5;
            int lane = tid & 31;
            if (static_cast<uint64_t>(tid) >= tile_len) {
                s_scores[tid] = static_cast<Acc>(-INFINITY);
            }
            for (uint64_t j = static_cast<uint64_t>(warp_id); j < tile_len; j += 4ULL) {
                uint64_t k_pos = tile_start + j;
                Acc score = static_cast<Acc>(-INFINITY);
                bool valid = true;
                if (spec.mask_mode == 1U) {
                    valid = (mask_raw[mask_row_base + k_pos * spec.mask_kv_stride] != 0);
                }
                if (valid) {
                    uint64_t k_off = kv_base + k_pos * spec.kv_seq_stride;
                    Acc dot = static_cast<Acc>(0);
                    for (uint64_t d = static_cast<uint64_t>(lane); d < head_dim; d += 32ULL) {
                        dot += s_q[d] * load_norm_val<T, Acc, IsF16, IsBF16>(k, k_off + d);
                    }
                    for (int off = 16; off > 0; off >>= 1) {
                        dot += __shfl_down_sync(0xFFFFFFFFU, dot, off);
                    }
                    if (lane == 0) {
                        score = dot * scale;
                        if (spec.mask_mode == 2U) {
                            score += load_norm_val<T, Acc, IsF16, IsBF16>(mask_typed, mask_row_base + k_pos * spec.mask_kv_stride);
                        }
                        if (spec.has_bias) {
                            score += load_norm_val<T, Acc, IsF16, IsBF16>(bias, bias_row_base + k_pos * spec.bias_kv_stride);
                        }
                    }
                }
                if (lane == 0) {
                    s_scores[j] = score;
                }
            }
            __syncthreads();

            // Warp-shuffle tile max reduction across 4 warps (1 barrier instead of 7).
            Acc v_max = s_scores[tid];
            for (int off = 16; off > 0; off >>= 1) {
                Acc other = __shfl_down_sync(0xFFFFFFFFU, v_max, off);
                if (other > v_max || isnan(other)) v_max = other;
            }
            if (lane == 0) s_red[warp_id] = v_max;
            __syncthreads();
            Acc tile_max = s_red[0];
            for (int w = 1; w < 4; ++w) {
                Acc other = s_red[w];
                if (other > tile_max || isnan(other)) tile_max = other;
            }

            if (tile_max == static_cast<Acc>(-INFINITY)) {
                __syncthreads();
                continue;
            }

            Acc new_max = (tile_max > running_max || isnan(tile_max)) ? tile_max : running_max;
            Acc alpha = (running_max == static_cast<Acc>(-INFINITY)) ? static_cast<Acc>(0) : exp(running_max - new_max);

            Acc p = (s_scores[tid] == static_cast<Acc>(-INFINITY)) ? static_cast<Acc>(0) : exp(s_scores[tid] - new_max);
            s_scores[tid] = p;

            // Warp-shuffle tile sum reduction across 4 warps (1 barrier instead of 7; also publishes s_scores).
            Acc v_sum = p;
            for (int off = 16; off > 0; off >>= 1) {
                v_sum += __shfl_down_sync(0xFFFFFFFFU, v_sum, off);
            }
            if (lane == 0) s_red[warp_id] = v_sum;
            __syncthreads();
            Acc tile_sum = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            __syncthreads();

            if (head_dim <= 32ULL) {
                // All 4 warps accumulate disjoint key slices in parallel into s_red[warp_id*32 + lane].
                Acc partial = static_cast<Acc>(0);
                if (static_cast<uint64_t>(lane) < head_dim) {
                    for (uint64_t j = static_cast<uint64_t>(warp_id); j < tile_len; j += 4ULL) {
                        Acc w = s_scores[j];
                        if (w != static_cast<Acc>(0)) {
                            uint64_t v_off = kv_base + (tile_start + j) * spec.kv_seq_stride + static_cast<uint64_t>(lane);
                            partial += w * load_norm_val<T, Acc, IsF16, IsBF16>(v, v_off);
                        }
                    }
                }
                s_red[warp_id * 32 + lane] = partial;
                __syncthreads();
                if (static_cast<uint64_t>(tid) < head_dim) {
                    s_out[tid] = s_out[tid] * alpha + s_red[tid] + s_red[32 + tid] + s_red[64 + tid] + s_red[96 + tid];
                }
            } else {
                for (uint64_t d = tid; d < head_dim; d += SDPA_BLOCK_SIZE) {
                    Acc acc = s_out[d] * alpha;
                    for (uint64_t j = 0; j < tile_len; ++j) {
                        Acc w = s_scores[j];
                        if (w != static_cast<Acc>(0)) {
                            uint64_t v_off = kv_base + (tile_start + j) * spec.kv_seq_stride + d;
                            acc += w * load_norm_val<T, Acc, IsF16, IsBF16>(v, v_off);
                        }
                    }
                    s_out[d] = acc;
                }
            }
            running_sum = running_sum * alpha + tile_sum;
            running_max = new_max;
            __syncthreads();
        }

        Acc inv_sum = (running_sum > static_cast<Acc>(0)) ? (static_cast<Acc>(1) / running_sum) : static_cast<Acc>(0);
        for (uint64_t d = tid; d < head_dim; d += SDPA_BLOCK_SIZE) {
            store_norm_val<T, Acc, IsF16, IsBF16>(out, q_base + d, s_out[d] * inv_sum);
        }
        __syncthreads();
    }
}

extern "C" __global__ void fused_sdpa_f32(
    const float* q, const float* k, const float* v,
    const uint8_t* mask_raw, const float* bias,
    const int32_t* q_lens, const int32_t* kv_lens,
    float* out, SDPASpec spec
) {
    sdpa_impl<float, float, false, false>(q, k, v, mask_raw, bias, q_lens, kv_lens, out, spec);
}

extern "C" __global__ void fused_sdpa_f64(
    const double* q, const double* k, const double* v,
    const uint8_t* mask_raw, const double* bias,
    const int32_t* q_lens, const int32_t* kv_lens,
    double* out, SDPASpec spec
) {
    sdpa_impl<double, double, false, false>(q, k, v, mask_raw, bias, q_lens, kv_lens, out, spec);
}

extern "C" __global__ void fused_sdpa_f16(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint8_t* mask_raw, const uint16_t* bias,
    const int32_t* q_lens, const int32_t* kv_lens,
    uint16_t* out, SDPASpec spec
) {
    sdpa_impl<uint16_t, float, true, false>(q, k, v, mask_raw, bias, q_lens, kv_lens, out, spec);
}

extern "C" __global__ void fused_sdpa_bf16(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint8_t* mask_raw, const uint16_t* bias,
    const int32_t* q_lens, const int32_t* kv_lens,
    uint16_t* out, SDPASpec spec
) {
    sdpa_impl<uint16_t, float, false, true>(q, k, v, mask_raw, bias, q_lens, kv_lens, out, spec);
}

// ============================================================================
// Split-KV FlashDecoding for low-row SDPA (seqLen <= 4, headDim <= 256):
//   Stage 1: Grid (numSplits, B*H*S) x 128 threads (4 warps).
//     - Instant early-exit via __syncthreads_or when a bool-masked split has zero valid keys.
//     - 100% register-resident Q and O accumulators (up to 8 floats/lane for D <= 256),
//       coalesced 32-lane K/V loads, zero __syncthreads() inside the KV loop.
//   Stage 2: Grid (B*H*S) x 128 threads merges numSplits <= 32 partial outputs.
// ============================================================================

template <typename T, bool IsF16, bool IsBF16>
__device__ void sdpa_splitkv_stage1_impl(
    const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
    const uint8_t* __restrict__ mask_raw, const T* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    float* __restrict__ part_out, float* __restrict__ part_max, float* __restrict__ part_sum,
    uint32_t num_splits, SDPASpec spec
) {
    const uint32_t split = blockIdx.x;
    const uint64_t row = blockIdx.y;
    const uint64_t total_rows = spec.batch_size * spec.num_heads * spec.seq_len;
    if (split >= num_splits || row >= total_rows) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const uint64_t q_pos = row % spec.seq_len;
    const uint64_t tmp = row / spec.seq_len;
    const uint64_t h = tmp % spec.num_heads;
    const uint64_t b = tmp / spec.num_heads;
    const uint64_t group_size = spec.num_heads / spec.num_kv_heads;
    const uint64_t kv_h = h / group_size;
    const uint64_t head_dim = spec.head_dim;

    bool padded_q = false;
    uint64_t kv_limit = spec.kv_len;
    if (spec.has_seqlens) {
        int32_t ql = q_lens[b];
        int32_t kvl = kv_lens[b];
        if (ql <= 0 || q_pos >= static_cast<uint64_t>(ql)) padded_q = true;
        if (kvl <= 0) kv_limit = 0;
        else if (static_cast<uint64_t>(kvl) < kv_limit) kv_limit = static_cast<uint64_t>(kvl);
    }
    if (spec.causal && (q_pos + 1ULL) < kv_limit) {
        kv_limit = q_pos + 1ULL;
    }

    const uint64_t part_idx = row * static_cast<uint64_t>(num_splits) + static_cast<uint64_t>(split);
    const uint64_t chunk = (kv_limit + static_cast<uint64_t>(num_splits) - 1ULL) / static_cast<uint64_t>(num_splits);
    const uint64_t start = static_cast<uint64_t>(split) * chunk;
    uint64_t end = start + chunk;
    if (end > kv_limit) end = kv_limit;

    if (padded_q || start >= end) {
        if (tid == 0) {
            part_max[part_idx] = -INFINITY;
            part_sum[part_idx] = 0.0f;
        }
        return;
    }

    const uint64_t mask_row_base = b * spec.mask_batch_stride + h * spec.mask_head_stride + q_pos * spec.mask_seq_stride;
    if (spec.mask_mode == 1U) {
        int local_valid = 0;
        for (uint64_t kp = start + static_cast<uint64_t>(tid); kp < end; kp += 128ULL) {
            if (mask_raw[mask_row_base + kp * spec.mask_kv_stride] != 0) {
                local_valid = 1;
                break;
            }
        }
        if (!__syncthreads_or(local_valid)) {
            if (tid == 0) {
                part_max[part_idx] = -INFINITY;
                part_sum[part_idx] = 0.0f;
            }
            return;
        }
    }

    const uint64_t q_base = b * spec.q_batch_stride + h * spec.q_head_stride + q_pos * spec.q_seq_stride;
    const uint64_t kv_base = b * spec.kv_batch_stride + kv_h * spec.kv_head_stride;
    const uint64_t bias_row_base = b * spec.bias_batch_stride + h * spec.bias_head_stride + q_pos * spec.bias_seq_stride;
    const float scale = static_cast<float>(spec.scale);
    const T* mask_typed = reinterpret_cast<const T*>(mask_raw);

    float q_reg[8];
    float o_reg[8];
    const int num_r = static_cast<int>((head_dim + 31ULL) >> 5);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        uint64_t d = static_cast<uint64_t>(lane) + (static_cast<uint64_t>(r) << 5);
        q_reg[r] = (d < head_dim) ? load_norm_val<T, float, IsF16, IsBF16>(q, q_base + d) : 0.0f;
        o_reg[r] = 0.0f;
    }

    float w_max = -INFINITY;
    float w_sum = 0.0f;

    for (uint64_t k_pos = start + static_cast<uint64_t>(warp_id); k_pos < end; k_pos += 4ULL) {
        if (spec.mask_mode == 1U) {
            if (mask_raw[mask_row_base + k_pos * spec.mask_kv_stride] == 0) {
                continue;
            }
        }
        const uint64_t kv_off = kv_base + k_pos * spec.kv_seq_stride;
        float dot = 0.0f;
        for (int r = 0; r < num_r; ++r) {
            uint64_t d = static_cast<uint64_t>(lane) + (static_cast<uint64_t>(r) << 5);
            if (d < head_dim) {
                dot += q_reg[r] * load_norm_val<T, float, IsF16, IsBF16>(k, kv_off + d);
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFU, dot, off);
        }
        float score = dot * scale;
        if (spec.mask_mode == 2U) {
            score += load_norm_val<T, float, IsF16, IsBF16>(mask_typed, mask_row_base + k_pos * spec.mask_kv_stride);
        }
        if (spec.has_bias) {
            score += load_norm_val<T, float, IsF16, IsBF16>(bias, bias_row_base + k_pos * spec.bias_kv_stride);
        }
        if (score == -INFINITY) {
            continue;
        }
        float new_max = (score > w_max || isnan(score)) ? score : w_max;
        float alpha = (w_max == -INFINITY) ? 0.0f : expf(w_max - new_max);
        float p = expf(score - new_max);
        w_sum = w_sum * alpha + p;
        w_max = new_max;
        for (int r = 0; r < num_r; ++r) {
            uint64_t d = static_cast<uint64_t>(lane) + (static_cast<uint64_t>(r) << 5);
            if (d < head_dim) {
                o_reg[r] = o_reg[r] * alpha + p * load_norm_val<T, float, IsF16, IsBF16>(v, kv_off + d);
            }
        }
    }

    __shared__ float s_wmax[4];
    __shared__ float s_wsum[4];
    __shared__ float s_wout[4 * 256];

    if (lane == 0) {
        s_wmax[warp_id] = w_max;
        s_wsum[warp_id] = w_sum;
    }
    for (int r = 0; r < num_r; ++r) {
        uint64_t d = static_cast<uint64_t>(lane) + (static_cast<uint64_t>(r) << 5);
        if (d < head_dim) {
            s_wout[warp_id * 256 + d] = o_reg[r];
        }
    }
    __syncthreads();

    float g_max = s_wmax[0];
    #pragma unroll
    for (int w = 1; w < 4; ++w) {
        float m = s_wmax[w];
        if (m > g_max || isnan(m)) g_max = m;
    }

    if (g_max == -INFINITY) {
        if (tid == 0) {
            part_max[part_idx] = -INFINITY;
            part_sum[part_idx] = 0.0f;
        }
        return;
    }

    float scales[4];
    float g_sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_wmax[w] == -INFINITY) {
            scales[w] = 0.0f;
        } else {
            scales[w] = expf(s_wmax[w] - g_max);
            g_sum += s_wsum[w] * scales[w];
        }
    }

    if (tid == 0) {
        part_max[part_idx] = g_max;
        part_sum[part_idx] = g_sum;
    }
    float* out_dst = part_out + part_idx * head_dim;
    for (uint64_t d = static_cast<uint64_t>(tid); d < head_dim; d += 128ULL) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (scales[w] != 0.0f || isnan(scales[w])) {
                acc += s_wout[w * 256 + d] * scales[w];
            }
        }
        out_dst[d] = acc;
    }
}

template <typename T, bool IsF16, bool IsBF16>
__device__ void sdpa_splitkv_reduce_impl(
    const float* __restrict__ part_out,
    const float* __restrict__ part_max,
    const float* __restrict__ part_sum,
    T* __restrict__ out,
    uint32_t num_splits, SDPASpec spec
) {
    const uint64_t row = blockIdx.x;
    const uint64_t total_rows = spec.batch_size * spec.num_heads * spec.seq_len;
    if (row >= total_rows) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const uint64_t q_pos = row % spec.seq_len;
    const uint64_t tmp = row / spec.seq_len;
    const uint64_t h = tmp % spec.num_heads;
    const uint64_t b = tmp / spec.num_heads;
    const uint64_t q_base = b * spec.q_batch_stride + h * spec.q_head_stride + q_pos * spec.q_seq_stride;
    const uint64_t head_dim = spec.head_dim;

    // Support up to 128 splits (4 splits per lane in warp 0) with active-split compaction.
    __shared__ float s_act_sc[128];
    __shared__ uint16_t s_act_sp[128];
    __shared__ uint32_t s_n_active;
    __shared__ float s_inv_sum;
    __shared__ float s_wpart[4][512];

    const uint64_t p_base = row * static_cast<uint64_t>(num_splits);
    if (warp_id == 0) {
        float m[4], s[4];
        float g_max = -INFINITY;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t sp = static_cast<uint32_t>(lane + k * 32);
            if (sp < num_splits) {
                m[k] = part_max[p_base + sp];
                s[k] = part_sum[p_base + sp];
                if (m[k] > g_max || isnan(m[k])) g_max = m[k];
            } else {
                m[k] = -INFINITY;
                s[k] = 0.0f;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xFFFFFFFFU, g_max, off);
            if (om > g_max || isnan(om)) g_max = om;
        }
        float sc[4];
        float g_sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t sp = static_cast<uint32_t>(lane + k * 32);
            sc[k] = (sp < num_splits && m[k] != -INFINITY && g_max != -INFINITY)
                ? __expf(m[k] - g_max) : 0.0f;
            g_sum += sc[k] * s[k];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g_sum += __shfl_xor_sync(0xFFFFFFFFU, g_sum, off);
        }
        // Compact non-zero active splits via warp ballot prefix sum (0 atomics, 0 branches in inner loop).
        uint32_t base_cnt = 0U;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t sp = static_cast<uint32_t>(lane + k * 32);
            bool active = (sp < num_splits) && (sc[k] != 0.0f || isnan(sc[k]));
            uint32_t mask = __ballot_sync(0xFFFFFFFFU, active);
            if (active) {
                uint32_t pos = base_cnt + __popc(mask & ((1U << lane) - 1U));
                s_act_sp[pos] = static_cast<uint16_t>(sp);
                s_act_sc[pos] = sc[k];
            }
            base_cnt += __popc(mask);
        }
        if (lane == 0) {
            s_n_active = base_cnt;
            s_inv_sum = (g_max != -INFINITY && (g_sum > 0.0f || isnan(g_sum))) ? (1.0f / g_sum) : 0.0f;
        }
    }
    __syncthreads();

    const float inv_sum = s_inv_sum;
    const uint32_t n_act = s_n_active;

    // Fast 128-bit float4 4-warp split-parallel reduction when head_dim <= 512 and head_dim % 4 == 0.
    if (head_dim <= 512ULL && (head_dim & 3ULL) == 0ULL) {
        const uint64_t n_f4 = head_dim >> 2;
        const float4* part_out_f4 = reinterpret_cast<const float4*>(part_out);
        if (n_act == 0U || (inv_sum == 0.0f && !isnan(inv_sum))) {
            for (uint64_t d = static_cast<uint64_t>(tid); d < head_dim; d += 128ULL) {
                store_norm_val<T, float, IsF16, IsBF16>(out, q_base + d, 0.0f);
            }
            return;
        }
        if (n_act <= 4U) {
            // Very few active splits: 1 single pass across all 128 threads, 0 extra barriers!
            if (static_cast<uint64_t>(tid) < n_f4) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t i = 0U; i < n_act; ++i) {
                    float sc = s_act_sc[i];
                    uint32_t sp = s_act_sp[i];
                    float4 po = part_out_f4[(p_base + static_cast<uint64_t>(sp)) * n_f4 + static_cast<uint64_t>(tid)];
                    a0 = __fmaf_rn(po.x, sc, a0);
                    a1 = __fmaf_rn(po.y, sc, a1);
                    a2 = __fmaf_rn(po.z, sc, a2);
                    a3 = __fmaf_rn(po.w, sc, a3);
                }
                const uint64_t d0 = q_base + (static_cast<uint64_t>(tid) << 2);
                store_norm_val<T, float, IsF16, IsBF16>(out, d0,      a0 * inv_sum);
                store_norm_val<T, float, IsF16, IsBF16>(out, d0 + 1U, a1 * inv_sum);
                store_norm_val<T, float, IsF16, IsBF16>(out, d0 + 2U, a2 * inv_sum);
                store_norm_val<T, float, IsF16, IsBF16>(out, d0 + 3U, a3 * inv_sum);
            }
            return;
        }
        // 4 warps partition the active splits in parallel, writing partial float4s to s_wpart[4][head_dim].
        for (uint64_t dv = static_cast<uint64_t>(lane); dv < n_f4; dv += 32ULL) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t i = static_cast<uint32_t>(warp_id); i < n_act; i += 4U) {
                float sc = s_act_sc[i];
                uint32_t sp = s_act_sp[i];
                float4 po = part_out_f4[(p_base + static_cast<uint64_t>(sp)) * n_f4 + dv];
                a0 = __fmaf_rn(po.x, sc, a0);
                a1 = __fmaf_rn(po.y, sc, a1);
                a2 = __fmaf_rn(po.z, sc, a2);
                a3 = __fmaf_rn(po.w, sc, a3);
            }
            const uint64_t d0 = dv << 2;
            s_wpart[warp_id][d0]      = a0;
            s_wpart[warp_id][d0 + 1U] = a1;
            s_wpart[warp_id][d0 + 2U] = a2;
            s_wpart[warp_id][d0 + 3U] = a3;
        }
        __syncthreads();
        for (uint64_t d = static_cast<uint64_t>(tid); d < head_dim; d += 128ULL) {
            float acc = s_wpart[0][d] + s_wpart[1][d] + s_wpart[2][d] + s_wpart[3][d];
            store_norm_val<T, float, IsF16, IsBF16>(out, q_base + d, acc * inv_sum);
        }
        return;
    }

    for (uint64_t d = static_cast<uint64_t>(tid); d < head_dim; d += 128ULL) {
        float acc = 0.0f;
        if (inv_sum != 0.0f || isnan(inv_sum)) {
            for (uint32_t i = 0U; i < n_act; ++i) {
                acc += part_out[(p_base + static_cast<uint64_t>(s_act_sp[i])) * head_dim + d] * s_act_sc[i];
            }
            acc *= inv_sum;
        }
        store_norm_val<T, float, IsF16, IsBF16>(out, q_base + d, acc);
    }
}

extern "C" __global__ void fused_sdpa_splitkv_stage1_f32(
    const float* q, const float* k, const float* v,
    const uint8_t* mask_raw, const float* bias,
    const int32_t* q_lens, const int32_t* kv_lens,
    float* part_out, float* part_max, float* part_sum,
    uint32_t num_splits, SDPASpec spec
) {
    sdpa_splitkv_stage1_impl<float, false, false>(q, k, v, mask_raw, bias, q_lens, kv_lens, part_out, part_max, part_sum, num_splits, spec);
}

extern "C" __global__ void fused_sdpa_splitkv_stage1_f16(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint8_t* mask_raw, const uint16_t* bias,
    const int32_t* q_lens, const int32_t* kv_lens,
    float* part_out, float* part_max, float* part_sum,
    uint32_t num_splits, SDPASpec spec
) {
    sdpa_splitkv_stage1_impl<uint16_t, true, false>(q, k, v, mask_raw, bias, q_lens, kv_lens, part_out, part_max, part_sum, num_splits, spec);
}

extern "C" __global__ void fused_sdpa_splitkv_stage1_bf16(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint8_t* mask_raw, const uint16_t* bias,
    const int32_t* q_lens, const int32_t* kv_lens,
    float* part_out, float* part_max, float* part_sum,
    uint32_t num_splits, SDPASpec spec
) {
    sdpa_splitkv_stage1_impl<uint16_t, false, true>(q, k, v, mask_raw, bias, q_lens, kv_lens, part_out, part_max, part_sum, num_splits, spec);
}

extern "C" __global__ void fused_sdpa_splitkv_reduce_f32(
    const float* part_out, const float* part_max, const float* part_sum,
    float* out, uint32_t num_splits, SDPASpec spec
) {
    sdpa_splitkv_reduce_impl<float, false, false>(part_out, part_max, part_sum, out, num_splits, spec);
}

extern "C" __global__ void fused_sdpa_splitkv_reduce_f16(
    const float* part_out, const float* part_max, const float* part_sum,
    uint16_t* out, uint32_t num_splits, SDPASpec spec
) {
    sdpa_splitkv_reduce_impl<uint16_t, true, false>(part_out, part_max, part_sum, out, num_splits, spec);
}

extern "C" __global__ void fused_sdpa_splitkv_reduce_bf16(
    const float* part_out, const float* part_max, const float* part_sum,
    uint16_t* out, uint32_t num_splits, SDPASpec spec
) {
    sdpa_splitkv_reduce_impl<uint16_t, false, true>(part_out, part_max, part_sum, out, num_splits, spec);
}

// GQA-grouped, 128-bit vectorized Split-KV FlashDecoding stage 1:
// - 1 CTA of 256 threads (8 warps) per (batch, kv_head, g_tile of <= 4 Q heads, seq_pos, kv_split)
//   so K and V are loaded ONCE and shared across up to 4 query heads in registers (4x less KV
//   bandwidth for GQA) with high warp occupancy to hide DRAM latency.
// - 128-bit uint4/float4 loads with concurrent K+V prefetching:
//   - SubLanes=16 (16 sub-warps/CTA -> 16 KV tokens in parallel) for head_dim <= 128 (F16/BF16)
//     or <= 64 (F32); pairs of sub-warps merge in-warp via shuffle, then all 4 heads reduce in
//     parallel in shared memory with a single barrier.
//   - SubLanes=32 (8 warps/CTA -> 8 KV tokens in parallel) for head_dim <= 256 (F16/BF16) or <= 128 (F32).
// - Bank-conflict-free transposed shared Q cache smem.q[4][VEC][SubLanes].
// - Single __expf per KV token and 1-FMA online softmax update.
// Mode: 0 = f32 (VEC=4), 1 = f16 (VEC=8), 2 = bf16 (VEC=8).
template <int Mode>
__device__ __forceinline__ void store_sdpa_out_val(void* out_raw, uint64_t idx, float val) {
    if constexpr (Mode == 0) {
        store_norm_val<float, float, false, false>(static_cast<float*>(out_raw), idx, val);
    } else if constexpr (Mode == 1) {
        store_norm_val<uint16_t, float, true, false>(static_cast<uint16_t*>(out_raw), idx, val);
    } else {
        store_norm_val<uint16_t, float, false, true>(static_cast<uint16_t*>(out_raw), idx, val);
    }
}

template <int Mode, int SubLanes, int GTile, bool DirectOut, int Chunks = 1>
__device__ void sdpa_splitkv_gqa_vec_impl(
    const uint4* __restrict__ q_vec,
    const uint4* __restrict__ k_vec,
    const uint4* __restrict__ v_vec,
    const uint8_t* __restrict__ mask_raw,
    const int32_t* __restrict__ q_lens,
    const int32_t* __restrict__ kv_lens,
    void* __restrict__ out_raw,
    float* __restrict__ part_out,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    uint32_t num_splits,
    SDPASpec spec
) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int VEC = (Mode == 0) ? 4 : 8;
    constexpr int ELEMS = VEC * Chunks;
    constexpr int NUM_SUB = BLOCK_SIZE / SubLanes;
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    constexpr int MAX_D = SubLanes * ELEMS;
    // Reduce up to 4 heads in parallel per barrier (16 KiB SMEM for MAX_D=128; 2 heads = 16 KiB for MAX_D=256; 1 head = 16 KiB for MAX_D=512).
    constexpr int WOUT_HEADS = (MAX_D <= 128) ? 4 : ((MAX_D <= 256) ? 2 : 1);

    const uint32_t split = blockIdx.x;
    const uint64_t grp_idx = blockIdx.y;
    const uint64_t group_size = spec.num_heads / spec.num_kv_heads;
    const uint64_t g_tiles = (group_size + static_cast<uint64_t>(GTile) - 1ULL) / static_cast<uint64_t>(GTile);
    const uint64_t total_groups = spec.batch_size * spec.num_kv_heads * g_tiles * spec.seq_len;
    if (split >= num_splits || grp_idx >= total_groups) return;

    const uint64_t q_pos = grp_idx % spec.seq_len;
    const uint64_t tmp1 = grp_idx / spec.seq_len;
    const uint64_t g_tile = tmp1 % g_tiles;
    const uint64_t tmp2 = tmp1 / g_tiles;
    const uint64_t kv_h = tmp2 % spec.num_kv_heads;
    const uint64_t b = tmp2 / spec.num_kv_heads;
    const uint64_t h_base = kv_h * group_size + g_tile * static_cast<uint64_t>(GTile);
    const uint64_t h_end = (kv_h + 1ULL) * group_size;
    const uint32_t g_cnt = static_cast<uint32_t>((h_base + static_cast<uint64_t>(GTile) <= h_end) ? static_cast<uint64_t>(GTile) : (h_end - h_base));

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int sub_id = tid / SubLanes;
    const int sub_in_warp = (tid >> 4) & 1;
    const int sub_lane = tid & (SubLanes - 1);
    const uint32_t sub_mask = (SubLanes == 32) ? 0xFFFFFFFFU : (sub_in_warp ? 0xFFFF0000U : 0x0000FFFFU);

    bool padded_q = false;
    uint64_t kv_limit = spec.kv_len;
    if (spec.has_seqlens) {
        int32_t ql = q_lens[b];
        int32_t kvl = kv_lens[b];
        if (ql <= 0 || q_pos >= static_cast<uint64_t>(ql)) padded_q = true;
        if (kvl <= 0) kv_limit = 0;
        else if (static_cast<uint64_t>(kvl) < kv_limit) kv_limit = static_cast<uint64_t>(kvl);
    }
    if (spec.causal && (q_pos + 1ULL) < kv_limit) {
        kv_limit = q_pos + 1ULL;
    }

    uint64_t chunk = (kv_limit + static_cast<uint64_t>(num_splits) - 1ULL) / static_cast<uint64_t>(num_splits);
    if (chunk > 0ULL && chunk < static_cast<uint64_t>(NUM_SUB)) {
        chunk = static_cast<uint64_t>(NUM_SUB);
    }
    if (num_splits > 1U && chunk >= 16ULL) {
        chunk = (chunk + 15ULL) & ~15ULL;
    }
    const uint64_t start = static_cast<uint64_t>(split) * chunk;
    uint64_t end = start + chunk;
    if (end > kv_limit) end = kv_limit;

    if (padded_q || start >= end) {
        if constexpr (DirectOut) {
            for (uint32_t g = 0; g < g_cnt; ++g) {
                const uint64_t q_base = b * spec.q_batch_stride + (h_base + static_cast<uint64_t>(g)) * spec.q_head_stride + q_pos * spec.q_seq_stride;
                for (uint64_t d = static_cast<uint64_t>(tid); d < spec.head_dim; d += static_cast<uint64_t>(BLOCK_SIZE)) {
                    store_sdpa_out_val<Mode>(out_raw, q_base + d, 0.0f);
                }
            }
        } else {
            if (static_cast<uint32_t>(tid) < g_cnt) {
                const uint64_t row = (b * spec.num_heads + h_base + static_cast<uint64_t>(tid)) * spec.seq_len + q_pos;
                const uint64_t part_idx = row * static_cast<uint64_t>(num_splits) + static_cast<uint64_t>(split);
                part_max[part_idx] = -INFINITY;
                part_sum[part_idx] = 0.0f;
            }
        }
        return;
    }

    const uint64_t mask_row_base = b * spec.mask_batch_stride + q_pos * spec.mask_seq_stride;
    bool split_all_valid = (spec.mask_mode == 0U);
    if (spec.mask_mode == 1U) {
        int local_valid = 0;
        int local_all = 1;
        if (spec.mask_kv_stride == 1ULL && ((reinterpret_cast<uintptr_t>(mask_raw + mask_row_base + start) & 15ULL) == 0ULL)) {
            const uint8_t* mptr = mask_raw + mask_row_base;
            uint64_t kp = start + static_cast<uint64_t>(tid) * 16ULL;
            for (; kp + 16ULL <= end; kp += static_cast<uint64_t>(BLOCK_SIZE) * 16ULL) {
                uint4 m16 = *reinterpret_cast<const uint4*>(mptr + kp);
                if ((m16.x | m16.y | m16.z | m16.w) != 0U) local_valid = 1;
                if ((m16.x & m16.y & m16.z & m16.w) != 0x01010101U) local_all = 0;
            }
            uint64_t tail_start = end & ~15ULL;
            if (tail_start < start) tail_start = start;
            for (uint64_t tk = tail_start + static_cast<uint64_t>(tid); tk < end; tk += static_cast<uint64_t>(BLOCK_SIZE)) {
                if (mptr[tk] != 0U) local_valid = 1;
                else local_all = 0;
            }
        } else {
            for (uint64_t kp = start + static_cast<uint64_t>(tid); kp < end; kp += static_cast<uint64_t>(BLOCK_SIZE)) {
                if (mask_raw[mask_row_base + kp * spec.mask_kv_stride] != 0) local_valid = 1;
                else local_all = 0;
            }
        }
        if (!__syncthreads_or(local_valid)) {
            if constexpr (DirectOut) {
                for (uint32_t g = 0; g < g_cnt; ++g) {
                    const uint64_t q_base = b * spec.q_batch_stride + (h_base + static_cast<uint64_t>(g)) * spec.q_head_stride + q_pos * spec.q_seq_stride;
                    for (uint64_t d = static_cast<uint64_t>(tid); d < spec.head_dim; d += static_cast<uint64_t>(BLOCK_SIZE)) {
                        store_sdpa_out_val<Mode>(out_raw, q_base + d, 0.0f);
                    }
                }
            } else {
                if (static_cast<uint32_t>(tid) < g_cnt) {
                    const uint64_t row = (b * spec.num_heads + h_base + static_cast<uint64_t>(tid)) * spec.seq_len + q_pos;
                    const uint64_t part_idx = row * static_cast<uint64_t>(num_splits) + static_cast<uint64_t>(split);
                    part_max[part_idx] = -INFINITY;
                    part_sum[part_idx] = 0.0f;
                }
            }
            return;
        }
        split_all_valid = (__syncthreads_and(local_all) != 0);
    }

    const uint64_t head_dim = spec.head_dim;
    const uint64_t n_vecs = head_dim / static_cast<uint64_t>(VEC);
    const float scale = static_cast<float>(spec.scale);

    // Collaboratively load Q[0..g_cnt-1] into bank-conflict-free transposed shared memory.
    // Reuse the same shared memory buffer for the post-loop parallel multi-head warp reduction.
    __shared__ union {
        float q[GTile][ELEMS][SubLanes];
        float wout[WOUT_HEADS * NUM_WARPS * MAX_D];
    } smem;
    if (sub_id < static_cast<int>(g_cnt)) {
        const uint64_t q_base = b * spec.q_batch_stride + (h_base + static_cast<uint64_t>(sub_id)) * spec.q_head_stride + q_pos * spec.q_seq_stride;
        const uint64_t q_base_vec = q_base / static_cast<uint64_t>(VEC);
        #pragma unroll
        for (int ch = 0; ch < Chunks; ++ch) {
            const uint64_t vec_idx = static_cast<uint64_t>(ch * SubLanes + sub_lane);
            if (vec_idx < n_vecs) {
                float qv[8];
                ln_load_vec<Mode>(q_vec, q_base_vec + vec_idx, qv);
                #pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    smem.q[sub_id][ch * VEC + j][sub_lane] = qv[j];
                }
            }
        }
    }
    __syncthreads();

    float o_reg[GTile][ELEMS];
    float w_max[GTile];
    float w_sum[GTile];
    #pragma unroll
    for (int g = 0; g < GTile; ++g) {
        w_max[g] = -INFINITY;
        w_sum[g] = 0.0f;
        #pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
            o_reg[g][j] = 0.0f;
        }
    }

    const uint64_t kv_base_vec = (b * spec.kv_batch_stride + kv_h * spec.kv_head_stride) / static_cast<uint64_t>(VEC);
    const uint64_t kv_seq_stride_vec = spec.kv_seq_stride / static_cast<uint64_t>(VEC);
    const bool lane_active = (static_cast<uint64_t>(sub_lane) < n_vecs);
    const bool lane_active1 = (Chunks > 1) && (static_cast<uint64_t>(SubLanes + sub_lane) < n_vecs);

    for (uint64_t k_pos = start + static_cast<uint64_t>(sub_id); k_pos < end; k_pos += static_cast<uint64_t>(NUM_SUB)) {
        if (!split_all_valid) {
            if (mask_raw[mask_row_base + k_pos * spec.mask_kv_stride] == 0) {
                continue;
            }
        }
        const uint64_t kv_off_vec = kv_base_vec + k_pos * kv_seq_stride_vec;
        uint4 k_raw0 = make_uint4(0, 0, 0, 0);
        uint4 v_raw0 = make_uint4(0, 0, 0, 0);
        if (lane_active) {
            k_raw0 = k_vec[kv_off_vec + static_cast<uint64_t>(sub_lane)];
            v_raw0 = v_vec[kv_off_vec + static_cast<uint64_t>(sub_lane)];
        }
        uint4 k_raw1 = make_uint4(0, 0, 0, 0);
        uint4 v_raw1 = make_uint4(0, 0, 0, 0);
        if constexpr (Chunks == 2) {
            if (lane_active1) {
                k_raw1 = k_vec[kv_off_vec + static_cast<uint64_t>(SubLanes + sub_lane)];
                v_raw1 = v_vec[kv_off_vec + static_cast<uint64_t>(SubLanes + sub_lane)];
            }
        }
        float kv[ELEMS];
        if (lane_active) {
            ln_unpack_vec<Mode>(k_raw0, kv);
        } else {
            #pragma unroll
            for (int j = 0; j < VEC; ++j) kv[j] = 0.0f;
        }
        if constexpr (Chunks == 2) {
            if (lane_active1) {
                ln_unpack_vec<Mode>(k_raw1, kv + VEC);
            } else {
                #pragma unroll
                for (int j = 0; j < VEC; ++j) kv[VEC + j] = 0.0f;
            }
        }

        float dots[GTile];
        #pragma unroll
        for (int g = 0; g < GTile; ++g) {
            if (g >= static_cast<int>(g_cnt)) break;
            float d = 0.0f;
            if (lane_active) {
                #pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    d = __fmaf_rn(smem.q[g][j][sub_lane], kv[j], d);
                }
            }
            if constexpr (Chunks == 2) {
                if (lane_active1) {
                    #pragma unroll
                    for (int j = 0; j < VEC; ++j) {
                        d = __fmaf_rn(smem.q[g][VEC + j][sub_lane], kv[VEC + j], d);
                    }
                }
            }
            #pragma unroll
            for (int off = SubLanes >> 1; off > 0; off >>= 1) {
                d += __shfl_xor_sync(sub_mask, d, off, SubLanes);
            }
            dots[g] = d;
        }

        if (lane_active) {
            ln_unpack_vec<Mode>(v_raw0, kv);
        }
        if constexpr (Chunks == 2) {
            if (lane_active1) {
                ln_unpack_vec<Mode>(v_raw1, kv + VEC);
            }
        }

        #pragma unroll
        for (int g = 0; g < GTile; ++g) {
            if (g >= static_cast<int>(g_cnt)) break;
            float score = dots[g] * scale;
            if (score == -INFINITY) continue;
            if (score > w_max[g] || isnan(score)) {
                float alpha = (w_max[g] == -INFINITY) ? 0.0f : __expf(w_max[g] - score);
                w_sum[g] = w_sum[g] * alpha + 1.0f;
                w_max[g] = score;
                #pragma unroll
                for (int j = 0; j < ELEMS; ++j) {
                    o_reg[g][j] = __fmaf_rn(alpha, o_reg[g][j], kv[j]);
                }
            } else {
                float p = __expf(score - w_max[g]);
                w_sum[g] += p;
                #pragma unroll
                for (int j = 0; j < ELEMS; ++j) {
                    o_reg[g][j] = __fmaf_rn(p, kv[j], o_reg[g][j]);
                }
            }
        }
    }

    __shared__ float s_wmax[WOUT_HEADS][NUM_WARPS];
    __shared__ float s_wsum[WOUT_HEADS][NUM_WARPS];
    __syncthreads();

    // Reduce WOUT_HEADS Q-heads in parallel per pass (1 barrier for GTile==4 & MAX_D<=128,
    // 2 barriers for GTile==8 & MAX_D<=128 — eliminating the old 4-barrier SubLanes==32 loop!).
    // Use compile-time bound GTile + #pragma unroll so o_reg[GTile][VEC] stays 100% in registers (0 stack frame!).
    constexpr int THREADS_PER_HEAD = BLOCK_SIZE / WOUT_HEADS;
    const uint64_t base_d = static_cast<uint64_t>(sub_lane) * static_cast<uint64_t>(VEC);
    #pragma unroll
    for (int g_off = 0; g_off < GTile; g_off += WOUT_HEADS) {
        if (g_off >= static_cast<int>(g_cnt)) break;
        const int batch_g = (g_off + WOUT_HEADS <= static_cast<int>(g_cnt)) ? WOUT_HEADS : (static_cast<int>(g_cnt) - g_off);
        if constexpr (SubLanes == 16) {
            #pragma unroll
            for (int bg = 0; bg < WOUT_HEADS; ++bg) {
                if (bg >= batch_g) break;
                constexpr int g = 0; (void)g;
                float m_other = __shfl_xor_sync(0xFFFFFFFFU, w_max[g_off + bg], 16);
                float s_other = __shfl_xor_sync(0xFFFFFFFFU, w_sum[g_off + bg], 16);
                float m_new = (m_other > w_max[g_off + bg] || isnan(m_other)) ? m_other : w_max[g_off + bg];
                float sc_self  = (w_max[g_off + bg] == -INFINITY || m_new == -INFINITY) ? 0.0f : __expf(w_max[g_off + bg] - m_new);
                float sc_other = (m_other == -INFINITY  || m_new == -INFINITY) ? 0.0f : __expf(m_other - m_new);
                if (sub_in_warp == 0 && sub_lane == 0) {
                    s_wmax[bg][warp_id] = m_new;
                    s_wsum[bg][warp_id] = w_sum[g_off + bg] * sc_self + s_other * sc_other;
                }
                const int wout_off = (bg * NUM_WARPS + warp_id) * MAX_D + static_cast<int>(base_d);
                #pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    float o_other = __shfl_xor_sync(0xFFFFFFFFU, o_reg[g_off + bg][j], 16);
                    if (sub_in_warp == 0 && lane_active) {
                        float o_m = 0.0f;
                        if (sc_self != 0.0f || isnan(sc_self)) o_m = __fmaf_rn(o_reg[g_off + bg][j], sc_self, o_m);
                        if (sc_other != 0.0f || isnan(sc_other)) o_m = __fmaf_rn(o_other, sc_other, o_m);
                        smem.wout[wout_off + j] = o_m;
                    }
                }
            }
        } else {
            #pragma unroll
            for (int bg = 0; bg < WOUT_HEADS; ++bg) {
                if (bg >= batch_g) break;
                if (sub_lane == 0) {
                    s_wmax[bg][warp_id] = w_max[g_off + bg];
                    s_wsum[bg][warp_id] = w_sum[g_off + bg];
                }
                if (lane_active) {
                    const int wout_off = (bg * NUM_WARPS + warp_id) * MAX_D + static_cast<int>(base_d);
                    #pragma unroll
                    for (int j = 0; j < VEC; ++j) {
                        smem.wout[wout_off + j] = o_reg[g_off + bg][j];
                    }
                }
                if constexpr (Chunks == 2) {
                    if (lane_active1) {
                        const int wout_off1 = (bg * NUM_WARPS + warp_id) * MAX_D + static_cast<int>(base_d) + SubLanes * VEC;
                        #pragma unroll
                        for (int j = 0; j < VEC; ++j) {
                            smem.wout[wout_off1 + j] = o_reg[g_off + bg][VEC + j];
                        }
                    }
                }
            }
        }
        __syncthreads();

        const int bg = tid / THREADS_PER_HEAD;
        const int g_tid = tid % THREADS_PER_HEAD;
        if (bg < batch_g) {
            const int g = g_off + bg;
            const uint64_t row = (b * spec.num_heads + h_base + static_cast<uint64_t>(g)) * spec.seq_len + q_pos;
            const uint64_t part_idx = row * static_cast<uint64_t>(num_splits) + static_cast<uint64_t>(split);

            float g_max = s_wmax[bg][0];
            #pragma unroll
            for (int w = 1; w < NUM_WARPS; ++w) {
                float m = s_wmax[bg][w];
                if (m > g_max || isnan(m)) g_max = m;
            }

            if (g_max == -INFINITY) {
                if constexpr (DirectOut) {
                    const uint64_t q_base = b * spec.q_batch_stride + (h_base + static_cast<uint64_t>(g)) * spec.q_head_stride + q_pos * spec.q_seq_stride;
                    for (uint64_t d = static_cast<uint64_t>(g_tid); d < head_dim; d += static_cast<uint64_t>(THREADS_PER_HEAD)) {
                        store_sdpa_out_val<Mode>(out_raw, q_base + d, 0.0f);
                    }
                } else {
                    if (g_tid == 0) {
                        part_max[part_idx] = -INFINITY;
                        part_sum[part_idx] = 0.0f;
                    }
                }
            } else {
                float scales[NUM_WARPS];
                float g_sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) {
                    if (s_wmax[bg][w] == -INFINITY) {
                        scales[w] = 0.0f;
                    } else {
                        scales[w] = __expf(s_wmax[bg][w] - g_max);
                        g_sum += s_wsum[bg][w] * scales[w];
                    }
                }
                const float* wout_g = smem.wout + bg * NUM_WARPS * MAX_D;
                if constexpr (DirectOut) {
                    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
                    const uint64_t q_base = b * spec.q_batch_stride + (h_base + static_cast<uint64_t>(g)) * spec.q_head_stride + q_pos * spec.q_seq_stride;
                    for (uint64_t d = static_cast<uint64_t>(g_tid); d < head_dim; d += static_cast<uint64_t>(THREADS_PER_HEAD)) {
                        float acc = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < NUM_WARPS; ++w) {
                            if (scales[w] != 0.0f || isnan(scales[w])) {
                                acc += wout_g[w * MAX_D + d] * scales[w];
                            }
                        }
                        store_sdpa_out_val<Mode>(out_raw, q_base + d, acc * inv_sum);
                    }
                } else {
                    if (g_tid == 0) {
                        part_max[part_idx] = g_max;
                        part_sum[part_idx] = g_sum;
                    }
                    float* out_dst = part_out + part_idx * head_dim;
                    for (uint64_t d = static_cast<uint64_t>(g_tid); d < head_dim; d += static_cast<uint64_t>(THREADS_PER_HEAD)) {
                        float acc = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < NUM_WARPS; ++w) {
                            if (scales[w] != 0.0f || isnan(scales[w])) {
                                acc += wout_g[w * MAX_D + d] * scales[w];
                            }
                        }
                        out_dst[d] = acc;
                    }
                }
            }
        }
        if (g_off + WOUT_HEADS < GTile && g_off + WOUT_HEADS < static_cast<int>(g_cnt)) __syncthreads();
    }
}

#define DEFINE_SDPA_SPLITKV_GQA_VEC_CHUNKS(NAME, MODE, SUBLANES, CHUNKS, MIN_BLOCKS)                \
extern "C" __global__ __launch_bounds__(256, MIN_BLOCKS) void fused_sdpa_splitkv_gqa_##NAME(        \
    const uint4* q_vec, const uint4* k_vec, const uint4* v_vec,                                     \
    const uint8_t* mask_raw, const int32_t* q_lens, const int32_t* kv_lens,                         \
    float* part_out, float* part_max, float* part_sum,                                              \
    uint32_t num_splits, SDPASpec spec                                                              \
) {                                                                                                 \
    sdpa_splitkv_gqa_vec_impl<MODE, SUBLANES, 4, false, CHUNKS>(                                    \
        q_vec, k_vec, v_vec, mask_raw, q_lens, kv_lens,                                             \
        nullptr, part_out, part_max, part_sum, num_splits, spec);                                   \
}                                                                                                   \
extern "C" __global__ __launch_bounds__(256, MIN_BLOCKS) void fused_sdpa_decode_gqa_##NAME(         \
    const uint4* q_vec, const uint4* k_vec, const uint4* v_vec,                                     \
    const uint8_t* mask_raw, const int32_t* q_lens, const int32_t* kv_lens,                         \
    void* out_raw, SDPASpec spec                                                                    \
) {                                                                                                 \
    sdpa_splitkv_gqa_vec_impl<MODE, SUBLANES, 4, true, CHUNKS>(                                     \
        q_vec, k_vec, v_vec, mask_raw, q_lens, kv_lens,                                             \
        out_raw, nullptr, nullptr, nullptr, 1U, spec);                                              \
}

DEFINE_SDPA_SPLITKV_GQA_VEC_CHUNKS(vec16_f32,  0, 16, 1, 4)
DEFINE_SDPA_SPLITKV_GQA_VEC_CHUNKS(vec16_f16,  1, 16, 1, 2)
DEFINE_SDPA_SPLITKV_GQA_VEC_CHUNKS(vec16_bf16, 2, 16, 1, 2)
DEFINE_SDPA_SPLITKV_GQA_VEC_CHUNKS(vec32_f32,  0, 32, 1, 4)
DEFINE_SDPA_SPLITKV_GQA_VEC_CHUNKS(vec32_f16,  1, 32, 1, 2)
DEFINE_SDPA_SPLITKV_GQA_VEC_CHUNKS(vec32_bf16, 2, 32, 1, 2)
DEFINE_SDPA_SPLITKV_GQA_VEC_CHUNKS(vec64_f32,  0, 32, 2, 2)
DEFINE_SDPA_SPLITKV_GQA_VEC_CHUNKS(vec64_f16,  1, 32, 2, 2)
DEFINE_SDPA_SPLITKV_GQA_VEC_CHUNKS(vec64_bf16, 2, 32, 2, 2)

// Fast coalesced [B, S, H, D] <-> [B, H, S, D] layout transpose (1 thread per element).
// dir == 0: BSHD -> BHSD; dir == 1: BHSD -> BSHD.
template <typename T>
__device__ __forceinline__ void bshd_bhsd_impl(
    const T* in, T* out, uint64_t B, uint64_t S, uint64_t H, uint64_t D, uint32_t dir
) {
    uint64_t total = B * S * H * D;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t d = static_cast<uint32_t>(idx % D);
    uint64_t t0 = idx / D;
    if (dir == 0U) {
        // out is BHSD: [b, h, s, d]
        uint32_t s = static_cast<uint32_t>(t0 % S);
        uint64_t t1 = t0 / S;
        uint32_t h = static_cast<uint32_t>(t1 % H);
        uint64_t b = t1 / H;
        uint64_t in_off = ((b * S + s) * H + h) * D + d;
        out[idx] = in[in_off];
    } else {
        // out is BSHD: [b, s, h, d]
        uint32_t h = static_cast<uint32_t>(t0 % H);
        uint64_t t1 = t0 / H;
        uint32_t s = static_cast<uint32_t>(t1 % S);
        uint64_t b = t1 / S;
        uint64_t in_off = ((b * H + h) * S + s) * D + d;
        out[idx] = in[in_off];
    }
}

extern "C" __global__ void fused_bshd_bhsd_b2(const uint16_t* in, uint16_t* out, uint64_t B, uint64_t S, uint64_t H, uint64_t D, uint32_t dir) {
    bshd_bhsd_impl<uint16_t>(in, out, B, S, H, D, dir);
}

extern "C" __global__ void fused_bshd_bhsd_b4(const uint32_t* in, uint32_t* out, uint64_t B, uint64_t S, uint64_t H, uint64_t D, uint32_t dir) {
    bshd_bhsd_impl<uint32_t>(in, out, B, S, H, D, dir);
}

extern "C" __global__ void fused_bshd_bhsd_b16(const uint4* in, uint4* out, uint64_t B, uint64_t S, uint64_t H, uint64_t D_vec, uint32_t dir) {
    bshd_bhsd_impl<uint4>(in, out, B, S, H, D_vec, dir);
}

// Single-pass in-place scale + causal/seqlen/bool/additive mask + bias + warp-shuffle softmax
// on scores[B, H, S, KV]. Launches 4 warps (128 threads) per block, 1 warp per (b, h, q_pos) row.
// For kv_len <= 256, keeps the entire row in registers (1 global read + 1 global write, 0 __syncthreads).
template <typename T, bool IsF16, bool IsBF16>
__device__ void sdpa_mask_softmax_impl(
    T* scores, const uint8_t* mask_raw, const T* bias,
    const int32_t* q_lens, const int32_t* kv_lens, SDPASpec spec,
    uint64_t q_offset, uint64_t b_offset
) {
    uint64_t total_rows = spec.batch_size * spec.num_heads * spec.seq_len;
    uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31U;
    uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    uint64_t kv_len = spec.kv_len;
    float scale = static_cast<float>(spec.scale);
    const T* mask_typed = reinterpret_cast<const T*>(mask_raw);

    for (uint64_t row = warp_id; row < total_rows; row += num_warps) {
        uint64_t q_pos_local = row % spec.seq_len;
        uint64_t q_pos = q_offset + q_pos_local;
        uint64_t tmp = row / spec.seq_len;
        uint64_t h = tmp % spec.num_heads;
        uint64_t b = b_offset + (tmp / spec.num_heads);

        bool padded_q = false;
        uint64_t kv_limit = kv_len;
        if (spec.has_seqlens) {
            int32_t ql = q_lens[b];
            int32_t kvl = kv_lens[b];
            if (ql <= 0 || q_pos >= static_cast<uint64_t>(ql)) {
                padded_q = true;
            }
            if (kvl <= 0) {
                kv_limit = 0;
            } else if (static_cast<uint64_t>(kvl) < kv_limit) {
                kv_limit = static_cast<uint64_t>(kvl);
            }
        }
        if (spec.causal && (q_pos + 1ULL) < kv_limit) {
            kv_limit = q_pos + 1ULL;
        }

        uint64_t row_base = row * kv_len;
        if (padded_q || kv_limit == 0) {
            for (uint64_t k = lane; k < kv_len; k += 32ULL) {
                store_norm_val<T, float, IsF16, IsBF16>(scores, row_base + k, 0.0f);
            }
            continue;
        }

        uint64_t mask_row_base = b * spec.mask_batch_stride + h * spec.mask_head_stride + q_pos * spec.mask_seq_stride;
        uint64_t bias_row_base = b * spec.bias_batch_stride + h * spec.bias_head_stride + q_pos * spec.bias_seq_stride;

        if (kv_len <= 1024ULL) {
            // Fast register-resident path (up to 32 elements per warp lane, 1 read + 1 write).
            float reg[32];
            float row_max = -INFINITY;
            int n_reg = 0;
            for (uint64_t k = lane; k < kv_len; k += 32ULL) {
                float s = -INFINITY;
                if (k < kv_limit) {
                    bool valid = true;
                    if (spec.mask_mode == 1U) {
                        valid = (mask_raw[mask_row_base + k * spec.mask_kv_stride] != 0);
                    }
                    if (valid) {
                        s = load_norm_val<T, float, IsF16, IsBF16>(scores, row_base + k) * scale;
                        if (spec.mask_mode == 2U) {
                            s += load_norm_val<T, float, IsF16, IsBF16>(mask_typed, mask_row_base + k * spec.mask_kv_stride);
                        }
                        if (spec.has_bias) {
                            s += load_norm_val<T, float, IsF16, IsBF16>(bias, bias_row_base + k * spec.bias_kv_stride);
                        }
                    }
                }
                reg[n_reg++] = s;
                if (s > row_max || isnan(s)) row_max = s;
            }
            for (int off = 16; off > 0; off >>= 1) {
                float other = __shfl_xor_sync(0xFFFFFFFFU, row_max, off);
                if (other > row_max || isnan(other)) row_max = other;
            }
            if (row_max == -INFINITY) {
                for (uint64_t k = lane; k < kv_len; k += 32ULL) {
                    store_norm_val<T, float, IsF16, IsBF16>(scores, row_base + k, 0.0f);
                }
                continue;
            }
            float row_sum = 0.0f;
            for (int r = 0; r < n_reg; ++r) {
                float p = (reg[r] == -INFINITY) ? 0.0f : expf(reg[r] - row_max);
                reg[r] = p;
                row_sum += p;
            }
            for (int off = 16; off > 0; off >>= 1) {
                row_sum += __shfl_xor_sync(0xFFFFFFFFU, row_sum, off);
            }
            float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
            int idx_r = 0;
            for (uint64_t k = lane; k < kv_len; k += 32ULL) {
                store_norm_val<T, float, IsF16, IsBF16>(scores, row_base + k, reg[idx_r++] * inv_sum);
            }
        } else {
            // General 2-pass warp-shuffle path for kv_len > 1024.
            float row_max = -INFINITY;
            for (uint64_t k = lane; k < kv_len; k += 32ULL) {
                float s = -INFINITY;
                if (k < kv_limit) {
                    bool valid = true;
                    if (spec.mask_mode == 1U) {
                        valid = (mask_raw[mask_row_base + k * spec.mask_kv_stride] != 0);
                    }
                    if (valid) {
                        s = load_norm_val<T, float, IsF16, IsBF16>(scores, row_base + k) * scale;
                        if (spec.mask_mode == 2U) {
                            s += load_norm_val<T, float, IsF16, IsBF16>(mask_typed, mask_row_base + k * spec.mask_kv_stride);
                        }
                        if (spec.has_bias) {
                            s += load_norm_val<T, float, IsF16, IsBF16>(bias, bias_row_base + k * spec.bias_kv_stride);
                        }
                    }
                }
                store_norm_val<T, float, IsF16, IsBF16>(scores, row_base + k, s);
                if (s > row_max || isnan(s)) row_max = s;
            }
            for (int off = 16; off > 0; off >>= 1) {
                float other = __shfl_xor_sync(0xFFFFFFFFU, row_max, off);
                if (other > row_max || isnan(other)) row_max = other;
            }
            if (row_max == -INFINITY) {
                for (uint64_t k = lane; k < kv_len; k += 32ULL) {
                    store_norm_val<T, float, IsF16, IsBF16>(scores, row_base + k, 0.0f);
                }
                continue;
            }
            float row_sum = 0.0f;
            for (uint64_t k = lane; k < kv_len; k += 32ULL) {
                float s = load_norm_val<T, float, IsF16, IsBF16>(scores, row_base + k);
                float p = (s == -INFINITY) ? 0.0f : expf(s - row_max);
                store_norm_val<T, float, IsF16, IsBF16>(scores, row_base + k, p);
                row_sum += p;
            }
            for (int off = 16; off > 0; off >>= 1) {
                row_sum += __shfl_xor_sync(0xFFFFFFFFU, row_sum, off);
            }
            float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
            for (uint64_t k = lane; k < kv_len; k += 32ULL) {
                float p = load_norm_val<T, float, IsF16, IsBF16>(scores, row_base + k);
                store_norm_val<T, float, IsF16, IsBF16>(scores, row_base + k, p * inv_sum);
            }
        }
    }
}

extern "C" __global__ void fused_sdpa_mask_softmax_f32(
    float* scores, const uint8_t* mask_raw, const float* bias,
    const int32_t* q_lens, const int32_t* kv_lens, SDPASpec spec,
    uint64_t q_offset, uint64_t b_offset
) {
    sdpa_mask_softmax_impl<float, false, false>(scores, mask_raw, bias, q_lens, kv_lens, spec, q_offset, b_offset);
}

extern "C" __global__ void fused_sdpa_mask_softmax_f16(
    uint16_t* scores, const uint8_t* mask_raw, const uint16_t* bias,
    const int32_t* q_lens, const int32_t* kv_lens, SDPASpec spec,
    uint64_t q_offset, uint64_t b_offset
) {
    sdpa_mask_softmax_impl<uint16_t, true, false>(scores, mask_raw, bias, q_lens, kv_lens, spec, q_offset, b_offset);
}

extern "C" __global__ void fused_sdpa_mask_softmax_bf16(
    uint16_t* scores, const uint8_t* mask_raw, const uint16_t* bias,
    const int32_t* q_lens, const int32_t* kv_lens, SDPASpec spec,
    uint64_t q_offset, uint64_t b_offset
) {
    sdpa_mask_softmax_impl<uint16_t, false, true>(scores, mask_raw, bias, q_lens, kv_lens, spec, q_offset, b_offset);
}

// ============================================================================
// 6. FusedTopK (all 12 sortable dtypes, exact total order + lower-index ties)
// ============================================================================

#define TOPK_MAX_K 64

template <typename T>
__device__ __forceinline__ int cmp_sortable(T a, T b) {
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}

__device__ __forceinline__ int cmp_f32_total(float a, float b) {
    int32_t ka = total_order_f32(a);
    int32_t kb = total_order_f32(b);
    return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
}

__device__ __forceinline__ int cmp_f64_total(double a, double b) {
    int64_t ka = total_order_f64(a);
    int64_t kb = total_order_f64(b);
    return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
}

__device__ __forceinline__ int cmp_u16f_total(uint16_t a, uint16_t b) {
    int16_t ka = total_order_u16_float(a);
    int16_t kb = total_order_u16_float(b);
    return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
}

template <typename T, int Mode>
__device__ __forceinline__ bool topk_better(T va, int32_t ia, T vb, int32_t ib, uint32_t smallest) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    int c;
    if constexpr (Mode == 1) c = cmp_f32_total(va, vb);
    else if constexpr (Mode == 2) c = cmp_f64_total(va, vb);
    else if constexpr (Mode == 3) c = cmp_u16f_total(va, vb);
    else c = cmp_sortable(va, vb);
    if (c != 0) return smallest ? (c < 0) : (c > 0);
    return ia < ib;
}

template <typename T, int Mode>
__device__ __forceinline__ void topk_bitonic_sort(
    T* s_val, int32_t* s_idx, uint32_t count, uint32_t smallest, uint32_t tid
) {
    uint32_t sort_n = 64U;
    if (count > 256U) sort_n = 512U;
    else if (count > 128U) sort_n = 256U;
    else if (count > 64U) sort_n = 128U;

    if (tid < sort_n && tid >= count) {
        s_val[tid] = T(0);
        s_idx[tid] = -1;
    }
    if (tid + 256U < sort_n && tid + 256U >= count) {
        s_val[tid + 256U] = T(0);
        s_idx[tid + 256U] = -1;
    }
    __syncthreads();

    uint32_t half_n = sort_n >> 1;
    for (uint32_t size = 2U; size <= sort_n; size <<= 1) {
        for (uint32_t stride = size >> 1; stride > 0U; stride >>= 1) {
            if (tid < half_n) {
                uint32_t pos = 2U * tid - (tid & (stride - 1U));
                uint32_t partner = pos ^ stride;
                bool ascending = ((pos & size) == 0U);
                T va = s_val[pos];
                T vb = s_val[partner];
                int32_t ia = s_idx[pos];
                int32_t ib = s_idx[partner];
                bool do_swap = ascending
                    ? topk_better<T, Mode>(vb, ib, va, ia, smallest)
                    : topk_better<T, Mode>(va, ia, vb, ib, smallest);
                if (do_swap) {
                    s_val[pos] = vb;
                    s_idx[pos] = ib;
                    s_val[partner] = va;
                    s_idx[partner] = ia;
                }
            }
            __syncthreads();
        }
    }
}

// Single-pass threshold-pruned block TopK over [j_start, j_end) of a slice.
// Uses 4x unrolled coalesced loads (1024 elements/iter/CTA), dynamic register threshold
// pruning, warp-ballot compaction, and parallel SMEM bitonic sort.
template <typename T, int Mode>
__device__ __forceinline__ void topk_scan_range(
    const T* __restrict__ in,
    uint64_t in_base, uint64_t inner,
    uint64_t j_start, uint64_t j_end,
    uint32_t k, uint32_t smallest,
    T* s_val, int32_t* s_idx, uint32_t* s_count_ptr,
    uint32_t tid, uint32_t lane
) {
    if (tid == 0U) *s_count_ptr = 0U;
    __syncthreads();

    T thresh_v = T(0);
    int32_t thresh_i = -1;
    bool has_thresh = false;

    for (uint64_t j_base = j_start; j_base < j_end; j_base += 1024ULL) {
        T vals[4];
        int32_t idxs[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint64_t j = j_base + static_cast<uint64_t>(u * 256) + static_cast<uint64_t>(tid);
            if (j < j_end) {
                vals[u] = in[in_base + j * inner];
                idxs[u] = static_cast<int32_t>(j);
            } else {
                vals[u] = T(0);
                idxs[u] = -1;
            }
        }

        bool p0 = (idxs[0] >= 0) && (!has_thresh || topk_better<T, Mode>(vals[0], idxs[0], thresh_v, thresh_i, smallest));
        bool p1 = (idxs[1] >= 0) && (!has_thresh || topk_better<T, Mode>(vals[1], idxs[1], thresh_v, thresh_i, smallest));
        bool p2 = (idxs[2] >= 0) && (!has_thresh || topk_better<T, Mode>(vals[2], idxs[2], thresh_v, thresh_i, smallest));
        bool p3 = (idxs[3] >= 0) && (!has_thresh || topk_better<T, Mode>(vals[3], idxs[3], thresh_v, thresh_i, smallest));

        if (__syncthreads_or(p0 || p1 || p2 || p3)) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                bool pu = (u == 0) ? p0 : ((u == 1) ? p1 : ((u == 2) ? p2 : p3));
                if (pu && has_thresh) {
                    pu = topk_better<T, Mode>(vals[u], idxs[u], thresh_v, thresh_i, smallest);
                }
                uint32_t mask = __ballot_sync(0xFFFFFFFFU, pu);
                uint32_t w_end = 0U;
                if (mask != 0U) {
                    uint32_t w_cnt = static_cast<uint32_t>(__popc(mask));
                    uint32_t w_base = 0U;
                    if (lane == 0U) w_base = atomicAdd(s_count_ptr, w_cnt);
                    w_base = __shfl_sync(0xFFFFFFFFU, w_base, 0);
                    w_end = w_base + w_cnt;
                    if (pu) {
                        uint32_t pos = w_base + static_cast<uint32_t>(__popc(mask & ((1U << lane) - 1U)));
                        s_val[pos] = vals[u];
                        s_idx[pos] = idxs[u];
                    }
                }
                if (__syncthreads_or(w_end >= 256U)) {
                    topk_bitonic_sort<T, Mode>(s_val, s_idx, *s_count_ptr, smallest, tid);
                    if (tid == 0U) *s_count_ptr = k;
                    __syncthreads();
                    thresh_v = s_val[k - 1U];
                    thresh_i = s_idx[k - 1U];
                    has_thresh = (thresh_i >= 0);
                }
            }
        }
    }

    __syncthreads();
    topk_bitonic_sort<T, Mode>(s_val, s_idx, *s_count_ptr, smallest, tid);
}

template <typename T, int Mode>
__device__ void topk_impl(
    const T* __restrict__ in, T* __restrict__ out_vals, int32_t* __restrict__ out_idxs,
    uint64_t outer, uint64_t axis_dim, uint64_t inner,
    uint32_t k, uint32_t smallest
) {
    __shared__ T s_val[512];
    __shared__ int32_t s_idx[512];
    __shared__ uint32_t s_count;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31U;
    uint64_t total_slices = outer * inner;

    for (uint64_t slice = blockIdx.x; slice < total_slices; slice += gridDim.x) {
        uint64_t o = slice / inner;
        uint64_t i = slice % inner;
        uint64_t in_base = o * axis_dim * inner + i;
        uint64_t out_base = o * static_cast<uint64_t>(k) * inner + i;

        topk_scan_range<T, Mode>(
            in, in_base, inner, 0ULL, axis_dim, k, smallest,
            s_val, s_idx, &s_count, tid, lane
        );

        if (tid < k) {
            out_vals[out_base + static_cast<uint64_t>(tid) * inner] = s_val[tid];
            out_idxs[out_base + static_cast<uint64_t>(tid) * inner] = s_idx[tid];
        }
        __syncthreads();
    }
}

template <typename T, int Mode>
__device__ void topk_split_stage1_impl(
    const T* __restrict__ in,
    T* __restrict__ part_vals, int32_t* __restrict__ part_idxs,
    uint64_t outer, uint64_t axis_dim, uint64_t inner,
    uint32_t k, uint32_t smallest, uint32_t num_splits
) {
    __shared__ T s_val[512];
    __shared__ int32_t s_idx[512];
    __shared__ uint32_t s_count;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31U;
    uint32_t split = blockIdx.x;
    uint64_t slice = blockIdx.y;

    uint64_t o = slice / inner;
    uint64_t i = slice % inner;
    uint64_t in_base = o * axis_dim * inner + i;

    uint64_t chunk = (axis_dim + static_cast<uint64_t>(num_splits) - 1ULL) / static_cast<uint64_t>(num_splits);
    uint64_t j_start = static_cast<uint64_t>(split) * chunk;
    uint64_t j_end = j_start + chunk;
    if (j_end > axis_dim) j_end = axis_dim;

    uint64_t out_base = (slice * static_cast<uint64_t>(num_splits) + static_cast<uint64_t>(split)) * static_cast<uint64_t>(k);

    if (j_start >= j_end) {
        if (tid < k) {
            part_vals[out_base + tid] = T(0);
            part_idxs[out_base + tid] = -1;
        }
        return;
    }

    topk_scan_range<T, Mode>(
        in, in_base, inner, j_start, j_end, k, smallest,
        s_val, s_idx, &s_count, tid, lane
    );

    if (tid < k) {
        part_vals[out_base + tid] = s_val[tid];
        part_idxs[out_base + tid] = s_idx[tid];
    }
}

template <typename T, int Mode>
__device__ void topk_split_stage2_impl(
    const T* __restrict__ part_vals, const int32_t* __restrict__ part_idxs,
    T* __restrict__ out_vals, int32_t* __restrict__ out_idxs,
    uint64_t outer, uint64_t inner,
    uint32_t k, uint32_t smallest, uint32_t num_splits
) {
    __shared__ T s_val[512];
    __shared__ int32_t s_idx[512];
    __shared__ uint32_t s_count;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31U;
    uint64_t total_slices = outer * inner;
    uint64_t num_cands = static_cast<uint64_t>(num_splits) * static_cast<uint64_t>(k);

    for (uint64_t slice = blockIdx.x; slice < total_slices; slice += gridDim.x) {
        if (tid == 0U) s_count = 0U;
        __syncthreads();

        uint64_t cand_base = slice * num_cands;

        if (num_cands <= 512ULL) {
            // Fast single-load path (e.g., 32 splits * k=16 = 512 candidates).
            uint32_t c0 = tid;
            uint32_t c1 = tid + 256U;
            if (c0 < num_cands) {
                s_val[c0] = part_vals[cand_base + c0];
                s_idx[c0] = part_idxs[cand_base + c0];
            }
            if (c1 < num_cands) {
                s_val[c1] = part_vals[cand_base + c1];
                s_idx[c1] = part_idxs[cand_base + c1];
            }
            __syncthreads();
            topk_bitonic_sort<T, Mode>(s_val, s_idx, static_cast<uint32_t>(num_cands), smallest, tid);
        } else {
            T thresh_v = T(0);
            int32_t thresh_i = -1;
            bool has_thresh = false;

            for (uint64_t j_base = 0ULL; j_base < num_cands; j_base += 1024ULL) {
                T vals[4];
                int32_t idxs[4];
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint64_t j = j_base + static_cast<uint64_t>(u * 256) + static_cast<uint64_t>(tid);
                    if (j < num_cands) {
                        vals[u] = part_vals[cand_base + j];
                        idxs[u] = part_idxs[cand_base + j];
                    } else {
                        vals[u] = T(0);
                        idxs[u] = -1;
                    }
                }

                bool p0 = (idxs[0] >= 0) && (!has_thresh || topk_better<T, Mode>(vals[0], idxs[0], thresh_v, thresh_i, smallest));
                bool p1 = (idxs[1] >= 0) && (!has_thresh || topk_better<T, Mode>(vals[1], idxs[1], thresh_v, thresh_i, smallest));
                bool p2 = (idxs[2] >= 0) && (!has_thresh || topk_better<T, Mode>(vals[2], idxs[2], thresh_v, thresh_i, smallest));
                bool p3 = (idxs[3] >= 0) && (!has_thresh || topk_better<T, Mode>(vals[3], idxs[3], thresh_v, thresh_i, smallest));

                if (__syncthreads_or(p0 || p1 || p2 || p3)) {
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        bool pu = (u == 0) ? p0 : ((u == 1) ? p1 : ((u == 2) ? p2 : p3));
                        if (pu && has_thresh) {
                            pu = topk_better<T, Mode>(vals[u], idxs[u], thresh_v, thresh_i, smallest);
                        }
                        uint32_t mask = __ballot_sync(0xFFFFFFFFU, pu);
                        uint32_t w_end = 0U;
                        if (mask != 0U) {
                            uint32_t w_cnt = static_cast<uint32_t>(__popc(mask));
                            uint32_t w_base = 0U;
                            if (lane == 0U) w_base = atomicAdd(&s_count, w_cnt);
                            w_base = __shfl_sync(0xFFFFFFFFU, w_base, 0);
                            w_end = w_base + w_cnt;
                            if (pu) {
                                uint32_t pos = w_base + static_cast<uint32_t>(__popc(mask & ((1U << lane) - 1U)));
                                s_val[pos] = vals[u];
                                s_idx[pos] = idxs[u];
                            }
                        }
                        if (__syncthreads_or(w_end >= 256U)) {
                            topk_bitonic_sort<T, Mode>(s_val, s_idx, s_count, smallest, tid);
                            if (tid == 0U) s_count = k;
                            __syncthreads();
                            thresh_v = s_val[k - 1U];
                            thresh_i = s_idx[k - 1U];
                            has_thresh = (thresh_i >= 0);
                        }
                    }
                }
            }

            __syncthreads();
            topk_bitonic_sort<T, Mode>(s_val, s_idx, s_count, smallest, tid);
        }

        uint64_t o = slice / inner;
        uint64_t i = slice % inner;
        uint64_t out_base = o * static_cast<uint64_t>(k) * inner + i;
        if (tid < k) {
            out_vals[out_base + static_cast<uint64_t>(tid) * inner] = s_val[tid];
            out_idxs[out_base + static_cast<uint64_t>(tid) * inner] = s_idx[tid];
        }
        __syncthreads();
    }
}

#define DEFINE_TOPK(SUFFIX, CTYPE, MODE) \
extern "C" __global__ void fused_topk_##SUFFIX( \
    const CTYPE* in, CTYPE* out_vals, int32_t* out_idxs, \
    uint64_t outer, uint64_t axis_dim, uint64_t inner, \
    uint32_t k, uint32_t smallest \
) { \
    topk_impl<CTYPE, MODE>(in, out_vals, out_idxs, outer, axis_dim, inner, k, smallest); \
} \
extern "C" __global__ void fused_topk_split_stage1_##SUFFIX( \
    const CTYPE* in, CTYPE* part_vals, int32_t* part_idxs, \
    uint64_t outer, uint64_t axis_dim, uint64_t inner, \
    uint32_t k, uint32_t smallest, uint32_t num_splits \
) { \
    topk_split_stage1_impl<CTYPE, MODE>(in, part_vals, part_idxs, outer, axis_dim, inner, k, smallest, num_splits); \
} \
extern "C" __global__ void fused_topk_split_stage2_##SUFFIX( \
    const CTYPE* part_vals, const int32_t* part_idxs, \
    CTYPE* out_vals, int32_t* out_idxs, \
    uint64_t outer, uint64_t inner, \
    uint32_t k, uint32_t smallest, uint32_t num_splits \
) { \
    topk_split_stage2_impl<CTYPE, MODE>(part_vals, part_idxs, out_vals, out_idxs, outer, inner, k, smallest, num_splits); \
}

DEFINE_TOPK(f32, float, 1)
DEFINE_TOPK(f64, double, 2)
DEFINE_TOPK(f16, uint16_t, 3)
DEFINE_TOPK(bf16, uint16_t, 3)
DEFINE_TOPK(i8, int8_t, 0)
DEFINE_TOPK(i16, int16_t, 0)
DEFINE_TOPK(i32, int32_t, 0)
DEFINE_TOPK(i64, int64_t, 0)
DEFINE_TOPK(u8, uint8_t, 0)
DEFINE_TOPK(u16, uint16_t, 0)
DEFINE_TOPK(u32, uint32_t, 0)
DEFINE_TOPK(u64, uint64_t, 0)

// ============================================================================
// 7. FusedRoPE (split-half & interleaved, partial RoPE, inverse, FP32/FP64/FP16/BF16)
// ============================================================================

struct RoPESpec {
    uint64_t outer_dims[MAX_BCAST_RANK];
    uint64_t cos_row_strides[MAX_BCAST_RANK];
    uint64_t total_rows;
    uint64_t head_dim;
    uint64_t dim_start;
    uint64_t rotary_half_dim;
    uint32_t outer_rank;
    uint32_t interleaved;
    uint32_t inverse;
    uint32_t cos_is_f32;
};

__device__ __forceinline__ uint64_t decode_rope_cos_row(uint64_t row, const RoPESpec& spec) {
    uint64_t cos_row = 0;
    if (spec.outer_rank == 0U) {
        return 0;
    }
    if (row <= 0xFFFFFFFFULL) {
        uint32_t rem = static_cast<uint32_t>(row);
        for (int d = static_cast<int>(spec.outer_rank) - 1; d > 0; --d) {
            uint32_t dim = static_cast<uint32_t>(spec.outer_dims[d]);
            uint32_t coord = rem % dim;
            rem /= dim;
            cos_row += static_cast<uint64_t>(coord) * spec.cos_row_strides[d];
        }
        uint32_t dim0 = static_cast<uint32_t>(spec.outer_dims[0]);
        uint32_t coord0 = rem % dim0;
        cos_row += static_cast<uint64_t>(coord0) * spec.cos_row_strides[0];
        return cos_row;
    }
    uint64_t rem = row;
    for (int d = static_cast<int>(spec.outer_rank) - 1; d > 0; --d) {
        uint64_t dim = spec.outer_dims[d];
        uint64_t coord = rem % dim;
        rem /= dim;
        cos_row += coord * spec.cos_row_strides[d];
    }
    uint64_t coord0 = rem % spec.outer_dims[0];
    cos_row += coord0 * spec.cos_row_strides[0];
    return cos_row;
}

template <typename T, typename Acc, bool IsF16, bool IsBF16>
__device__ __forceinline__ void rope_general_impl(
    const T* x, const void* cos_raw, const void* sin_raw, T* out, RoPESpec spec
) {
    const uint64_t head_dim = spec.head_dim;
    const uint64_t half_dim = spec.rotary_half_dim;
    const uint64_t dim_start = spec.dim_start;
    const uint64_t work_per_row = head_dim - half_dim;
    const uint64_t total_work = spec.total_rows * work_per_row;
    const bool in_place = (x == out);

    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (; idx < total_work; idx += stride) {
        uint64_t row = idx / work_per_row;
        uint64_t w = idx % work_per_row;
        uint64_t row_base = row * head_dim;

        if (w < dim_start) {
            if (!in_place) {
                out[row_base + w] = x[row_base + w];
            }
            continue;
        }
        uint64_t j = w - dim_start;
        if (j < half_dim) {
            uint64_t cos_row = decode_rope_cos_row(row, spec);
            uint64_t cs_idx = cos_row * half_dim + j;
            uint64_t idx1, idx2;
            if (spec.interleaved) {
                idx1 = row_base + dim_start + (j << 1);
                idx2 = idx1 + 1ULL;
            } else {
                idx1 = row_base + dim_start + j;
                idx2 = idx1 + half_dim;
            }
            Acc x1 = load_norm_val<T, Acc, IsF16, IsBF16>(x, idx1);
            Acc x2 = load_norm_val<T, Acc, IsF16, IsBF16>(x, idx2);
            Acc c, s;
            if ((IsF16 || IsBF16) && spec.cos_is_f32) {
                c = static_cast<Acc>(reinterpret_cast<const float*>(cos_raw)[cs_idx]);
                s = static_cast<Acc>(reinterpret_cast<const float*>(sin_raw)[cs_idx]);
            } else {
                c = load_norm_val<T, Acc, IsF16, IsBF16>(reinterpret_cast<const T*>(cos_raw), cs_idx);
                s = load_norm_val<T, Acc, IsF16, IsBF16>(reinterpret_cast<const T*>(sin_raw), cs_idx);
            }
            if (spec.inverse) {
                s = -s;
            }
            Acc y1 = x1 * c - x2 * s;
            Acc y2 = x1 * s + x2 * c;
            store_norm_val<T, Acc, IsF16, IsBF16>(out, idx1, y1);
            store_norm_val<T, Acc, IsF16, IsBF16>(out, idx2, y2);
        } else {
            if (!in_place) {
                uint64_t col = w + half_dim;
                out[row_base + col] = x[row_base + col];
            }
        }
    }
}

extern "C" __global__ void fused_rope_f32(
    const float* x, const void* cos_raw, const void* sin_raw, float* out, RoPESpec spec
) {
    rope_general_impl<float, float, false, false>(x, cos_raw, sin_raw, out, spec);
}

extern "C" __global__ void fused_rope_f64(
    const double* x, const void* cos_raw, const void* sin_raw, double* out, RoPESpec spec
) {
    rope_general_impl<double, double, false, false>(x, cos_raw, sin_raw, out, spec);
}

extern "C" __global__ void fused_rope_f16(
    const uint16_t* x, const void* cos_raw, const void* sin_raw, uint16_t* out, RoPESpec spec
) {
    rope_general_impl<uint16_t, float, true, false>(x, cos_raw, sin_raw, out, spec);
}

extern "C" __global__ void fused_rope_bf16(
    const uint16_t* x, const void* cos_raw, const void* sin_raw, uint16_t* out, RoPESpec spec
) {
    rope_general_impl<uint16_t, float, false, true>(x, cos_raw, sin_raw, out, spec);
}

// 128-bit vectorized split-half RoPE for full headDim (dim_start==0, 2*half_dim==head_dim, half_dim%4==0).
extern "C" __global__ void fused_rope_vec4_f32(
    const float* x, const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
    float* out, RoPESpec spec
) {
    const uint64_t half_dim = spec.rotary_half_dim;
    const uint64_t head_dim = spec.head_dim;
    const uint64_t half_vecs = half_dim >> 2;
    const uint64_t total_work = spec.total_rows * half_vecs;
    const float sgn = spec.inverse ? -1.0f : 1.0f;

    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (; idx < total_work; idx += stride) {
        uint64_t row = idx / half_vecs;
        uint64_t v = idx % half_vecs;
        uint64_t cos_row = decode_rope_cos_row(row, spec);
        uint64_t row_base = row * head_dim + (v << 2);
        uint64_t cs_base = cos_row * half_dim + (v << 2);

        float4 x1 = *reinterpret_cast<const float4*>(x + row_base);
        float4 x2 = *reinterpret_cast<const float4*>(x + row_base + half_dim);
        float4 c  = *reinterpret_cast<const float4*>(cos_tbl + cs_base);
        float4 s  = *reinterpret_cast<const float4*>(sin_tbl + cs_base);
        s.x *= sgn; s.y *= sgn; s.z *= sgn; s.w *= sgn;

        float4 y1, y2;
        y1.x = x1.x * c.x - x2.x * s.x;
        y1.y = x1.y * c.y - x2.y * s.y;
        y1.z = x1.z * c.z - x2.z * s.z;
        y1.w = x1.w * c.w - x2.w * s.w;
        y2.x = x1.x * s.x + x2.x * c.x;
        y2.y = x1.y * s.y + x2.y * c.y;
        y2.z = x1.z * s.z + x2.z * c.z;
        y2.w = x1.w * s.w + x2.w * c.w;

        *reinterpret_cast<float4*>(out + row_base) = y1;
        *reinterpret_cast<float4*>(out + row_base + half_dim) = y2;
    }
}

template <bool IsF16>
__device__ __forceinline__ float rope_half_to_f32(uint16_t h) {
    return IsF16 ? f16_to_f32(h) : bf16_to_f32(h);
}

template <bool IsF16>
__device__ __forceinline__ uint16_t rope_f32_to_half(float v) {
    return IsF16 ? f32_to_f16(v) : f32_to_bf16(v);
}

// 128-bit vectorized split-half RoPE for F16/BF16 (8 pairs per thread, half_dim%8==0).
template <bool IsF16>
__device__ __forceinline__ void rope_vec8_half_impl(
    const uint16_t* x, const void* cos_raw, const void* sin_raw, uint16_t* out, RoPESpec spec
) {
    const uint64_t half_dim = spec.rotary_half_dim;
    const uint64_t head_dim = spec.head_dim;
    const uint64_t half_vecs = half_dim >> 3;
    const uint64_t total_work = spec.total_rows * half_vecs;
    const float sgn = spec.inverse ? -1.0f : 1.0f;

    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (; idx < total_work; idx += stride) {
        uint64_t row = idx / half_vecs;
        uint64_t v = idx % half_vecs;
        uint64_t cos_row = decode_rope_cos_row(row, spec);
        uint64_t row_base = row * head_dim + (v << 3);
        uint64_t cs_base = cos_row * half_dim + (v << 3);

        uint4 x1_v = *reinterpret_cast<const uint4*>(x + row_base);
        uint4 x2_v = *reinterpret_cast<const uint4*>(x + row_base + half_dim);
        uint32_t x1_w[4] = {x1_v.x, x1_v.y, x1_v.z, x1_v.w};
        uint32_t x2_w[4] = {x2_v.x, x2_v.y, x2_v.z, x2_v.w};

        float cf[8], sf[8];
        if (spec.cos_is_f32) {
            const float* cp = reinterpret_cast<const float*>(cos_raw) + cs_base;
            const float* sp = reinterpret_cast<const float*>(sin_raw) + cs_base;
            float4 c0 = *reinterpret_cast<const float4*>(cp);
            float4 c1 = *reinterpret_cast<const float4*>(cp + 4);
            float4 s0 = *reinterpret_cast<const float4*>(sp);
            float4 s1 = *reinterpret_cast<const float4*>(sp + 4);
            cf[0] = c0.x; cf[1] = c0.y; cf[2] = c0.z; cf[3] = c0.w;
            cf[4] = c1.x; cf[5] = c1.y; cf[6] = c1.z; cf[7] = c1.w;
            sf[0] = s0.x * sgn; sf[1] = s0.y * sgn; sf[2] = s0.z * sgn; sf[3] = s0.w * sgn;
            sf[4] = s1.x * sgn; sf[5] = s1.y * sgn; sf[6] = s1.z * sgn; sf[7] = s1.w * sgn;
        } else {
            uint4 cv = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(cos_raw) + cs_base);
            uint4 sv = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(sin_raw) + cs_base);
            uint32_t cw[4] = {cv.x, cv.y, cv.z, cv.w};
            uint32_t sw[4] = {sv.x, sv.y, sv.z, sv.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                cf[2*i]     = rope_half_to_f32<IsF16>(static_cast<uint16_t>(cw[i] & 0xFFFFU));
                cf[2*i + 1] = rope_half_to_f32<IsF16>(static_cast<uint16_t>(cw[i] >> 16));
                sf[2*i]     = rope_half_to_f32<IsF16>(static_cast<uint16_t>(sw[i] & 0xFFFFU)) * sgn;
                sf[2*i + 1] = rope_half_to_f32<IsF16>(static_cast<uint16_t>(sw[i] >> 16)) * sgn;
            }
        }

        uint32_t y1_w[4], y2_w[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float a1 = rope_half_to_f32<IsF16>(static_cast<uint16_t>(x1_w[i] & 0xFFFFU));
            float a2 = rope_half_to_f32<IsF16>(static_cast<uint16_t>(x2_w[i] & 0xFFFFU));
            float b1 = rope_half_to_f32<IsF16>(static_cast<uint16_t>(x1_w[i] >> 16));
            float b2 = rope_half_to_f32<IsF16>(static_cast<uint16_t>(x2_w[i] >> 16));

            uint16_t o1_lo = rope_f32_to_half<IsF16>(a1 * cf[2*i] - a2 * sf[2*i]);
            uint16_t o2_lo = rope_f32_to_half<IsF16>(a1 * sf[2*i] + a2 * cf[2*i]);
            uint16_t o1_hi = rope_f32_to_half<IsF16>(b1 * cf[2*i + 1] - b2 * sf[2*i + 1]);
            uint16_t o2_hi = rope_f32_to_half<IsF16>(b1 * sf[2*i + 1] + b2 * cf[2*i + 1]);

            y1_w[i] = static_cast<uint32_t>(o1_lo) | (static_cast<uint32_t>(o1_hi) << 16);
            y2_w[i] = static_cast<uint32_t>(o2_lo) | (static_cast<uint32_t>(o2_hi) << 16);
        }

        uint4 y1_v = make_uint4(y1_w[0], y1_w[1], y1_w[2], y1_w[3]);
        uint4 y2_v = make_uint4(y2_w[0], y2_w[1], y2_w[2], y2_w[3]);
        *reinterpret_cast<uint4*>(out + row_base) = y1_v;
        *reinterpret_cast<uint4*>(out + row_base + half_dim) = y2_v;
    }
}

extern "C" __global__ void fused_rope_vec8_f16(
    const uint16_t* x, const void* cos_raw, const void* sin_raw, uint16_t* out, RoPESpec spec
) {
    rope_vec8_half_impl<true>(x, cos_raw, sin_raw, out, spec);
}

extern "C" __global__ void fused_rope_vec8_bf16(
    const uint16_t* x, const void* cos_raw, const void* sin_raw, uint16_t* out, RoPESpec spec
) {
    rope_vec8_half_impl<false>(x, cos_raw, sin_raw, out, spec);
}

// ============================================================================
// 8. Fused GLU Activation (merged [num_rows, 2*half_dim] -> [num_rows, half_dim])
//    and Multi-Output Column Split (+ optional bias) for Sibling FusedDense Fusion
// ============================================================================

template <typename T, bool IsF16, bool IsBF16>
__device__ __forceinline__ void glu_act_scalar_impl(
    const T* __restrict__ in, T* __restrict__ out, uint64_t num_rows, uint64_t half_dim, uint32_t act
) {
    const uint64_t total = num_rows * half_dim;
    const uint64_t row_stride = half_dim << 1;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (; idx < total; idx += stride) {
        uint64_t row = idx / half_dim;
        uint64_t col = idx % half_dim;
        uint64_t base = row * row_stride + col;
        float g = load_norm_val<T, float, IsF16, IsBF16>(in, base);
        float u = load_norm_val<T, float, IsF16, IsBF16>(in, base + half_dim);
        store_norm_val<T, float, IsF16, IsBF16>(out, idx, apply_act_f32(g, act) * u);
    }
}

extern "C" __global__ void fused_glu_act_f32(const float* in, float* out, uint64_t num_rows, uint64_t half_dim, uint32_t act) {
    glu_act_scalar_impl<float, false, false>(in, out, num_rows, half_dim, act);
}

extern "C" __global__ void fused_glu_act_f16(const uint16_t* in, uint16_t* out, uint64_t num_rows, uint64_t half_dim, uint32_t act) {
    glu_act_scalar_impl<uint16_t, true, false>(in, out, num_rows, half_dim, act);
}

extern "C" __global__ void fused_glu_act_bf16(const uint16_t* in, uint16_t* out, uint64_t num_rows, uint64_t half_dim, uint32_t act) {
    glu_act_scalar_impl<uint16_t, false, true>(in, out, num_rows, half_dim, act);
}

extern "C" __global__ void fused_glu_act_f64(const double* in, double* out, uint64_t num_rows, uint64_t half_dim, uint32_t act) {
    const uint64_t total = num_rows * half_dim;
    const uint64_t row_stride = half_dim << 1;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (; idx < total; idx += stride) {
        uint64_t row = idx / half_dim;
        uint64_t col = idx % half_dim;
        uint64_t base = row * row_stride + col;
        out[idx] = apply_act_f64(in[base], act) * in[base + half_dim];
    }
}

// 128-bit vectorized GLU activation (half_dim % 4 == 0 for F32, half_dim % 8 == 0 for F16/BF16).
extern "C" __global__ void fused_glu_act_vec4_f32(
    const float* __restrict__ in, float* __restrict__ out, uint64_t num_rows, uint64_t half_dim, uint32_t act
) {
    const uint64_t half_vecs = half_dim >> 2;
    const uint64_t total_vecs = num_rows * half_vecs;
    const uint64_t row_stride = half_dim << 1;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (; idx < total_vecs; idx += stride) {
        uint64_t row = idx / half_vecs;
        uint64_t v = idx % half_vecs;
        uint64_t base = row * row_stride + (v << 2);
        float4 g = *reinterpret_cast<const float4*>(in + base);
        float4 u = *reinterpret_cast<const float4*>(in + base + half_dim);
        float4 y;
        y.x = apply_act_f32(g.x, act) * u.x;
        y.y = apply_act_f32(g.y, act) * u.y;
        y.z = apply_act_f32(g.z, act) * u.z;
        y.w = apply_act_f32(g.w, act) * u.w;
        *reinterpret_cast<float4*>(out + (idx << 2)) = y;
    }
}

template <bool IsF16>
__device__ __forceinline__ void glu_act_vec8_half_impl(
    const uint16_t* __restrict__ in, uint16_t* __restrict__ out, uint64_t num_rows, uint64_t half_dim, uint32_t act
) {
    const uint64_t half_vecs = half_dim >> 3;
    const uint64_t total_vecs = num_rows * half_vecs;
    const uint64_t row_stride = half_dim << 1;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    auto process_elem = [&](float g, float u) -> uint16_t {
        float y;
        switch (act) {
            case ACT_GELU_APPROX: {
                float inner = SQRT_2_OVER_PI_F32 * (g + 0.044715f * g * g * g);
                y = 0.5f * g * (1.0f + fast_tanhf(inner)) * u;
                break;
            }
            case ACT_SILU:
                y = (g / (1.0f + expf(-g))) * u;
                break;
            case ACT_GELU:
                y = (0.5f * g * (1.0f + erff(g * INV_SQRT_2_F32))) * u;
                break;
            case ACT_RELU:
                y = (g > 0.0f ? g : 0.0f) * u;
                break;
            case ACT_RELU2: {
                float r = g > 0.0f ? g : 0.0f;
                y = (r * r) * u;
                break;
            }
            default:
                y = apply_act_f32(g, act) * u;
                break;
        }
        return rope_f32_to_half<IsF16>(y);
    };

    for (; idx < total_vecs; idx += stride) {
        uint64_t row = idx / half_vecs;
        uint64_t v = idx % half_vecs;
        uint64_t base = row * row_stride + (v << 3);
        uint4 gv = *reinterpret_cast<const uint4*>(in + base);
        uint4 uv = *reinterpret_cast<const uint4*>(in + base + half_dim);
        uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
        uint32_t uw[4] = {uv.x, uv.y, uv.z, uv.w};
        uint32_t ow[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float g0 = rope_half_to_f32<IsF16>(static_cast<uint16_t>(gw[i] & 0xFFFFU));
            float u0 = rope_half_to_f32<IsF16>(static_cast<uint16_t>(uw[i] & 0xFFFFU));
            float g1 = rope_half_to_f32<IsF16>(static_cast<uint16_t>(gw[i] >> 16));
            float u1 = rope_half_to_f32<IsF16>(static_cast<uint16_t>(uw[i] >> 16));
            uint16_t y0 = process_elem(g0, u0);
            uint16_t y1 = process_elem(g1, u1);
            ow[i] = static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
        }
        *reinterpret_cast<uint4*>(out + (idx << 3)) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

extern "C" __global__ void fused_glu_act_vec8_f16(
    const uint16_t* in, uint16_t* out, uint64_t num_rows, uint64_t half_dim, uint32_t act
) {
    glu_act_vec8_half_impl<true>(in, out, num_rows, half_dim, act);
}

extern "C" __global__ void fused_glu_act_vec8_bf16(
    const uint16_t* in, uint16_t* out, uint64_t num_rows, uint64_t half_dim, uint32_t act
) {
    glu_act_vec8_half_impl<false>(in, out, num_rows, half_dim, act);
}

// Vectorized 128-bit BF16-in -> Float32-out GLU activation (halves merged GEMM intermediate VRAM traffic).
extern "C" __global__ void fused_glu_act_bf16_to_f32_vec8(
    const uint16_t* __restrict__ in, float* __restrict__ out,
    uint64_t num_rows, uint64_t half_dim, uint32_t act
) {
    const uint64_t half_vecs = half_dim >> 3;
    const uint64_t total_vecs = num_rows * half_vecs;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t row_stride = half_dim * 2ULL;

    for (; idx < total_vecs; idx += stride) {
        const uint64_t row = idx / half_vecs;
        const uint64_t v = idx % half_vecs;
        const uint64_t base = row * row_stride + (v << 3);
        const uint4 gv = *reinterpret_cast<const uint4*>(in + base);
        const uint4 uv = *reinterpret_cast<const uint4*>(in + base + half_dim);
        float gf[8], uf[8], of[8];
        unpack_bf16x8(gv, gf);
        unpack_bf16x8(uv, uf);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float g = gf[k];
            float a;
            if (act == ACT_SILU) {
                a = g / (1.0f + expf(-g));
            } else if (act == ACT_GELU) {
                a = 0.5f * g * (1.0f + erff(g * INV_SQRT_2_F32));
            } else if (act == ACT_RELU) {
                a = (g > 0.0f) ? g : 0.0f;
            } else {
                a = apply_act_f32(g, act);
            }
            of[k] = a * uf[k];
        }
        float4* out4 = reinterpret_cast<float4*>(out);
        out4[idx * 2ULL]     = make_float4(of[0], of[1], of[2], of[3]);
        out4[idx * 2ULL + 1] = make_float4(of[4], of[5], of[6], of[7]);
    }
}

struct SplitMultiSpec {
    uint64_t out_ptrs[4];
    uint64_t bias_ptrs[4];
    uint64_t offsets[4];
    uint64_t dims[4];
    uint64_t num_rows;
    uint64_t total_out;
    uint32_t count;
    uint32_t _pad;
};

// 128-bit dtype-agnostic column split for bias-free sibling projections (offsets/dims/total_out in uint4 units).
extern "C" __global__ void fused_split_multi_nobias_b16(const uint4* __restrict__ merged, SplitMultiSpec spec) {
    const uint64_t total = spec.num_rows * spec.total_out;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (; idx < total; idx += stride) {
        uint64_t row = idx / spec.total_out;
        uint64_t col = idx % spec.total_out;
        uint4 v = merged[idx];
        for (uint32_t k = 0; k < spec.count; ++k) {
            if (col < spec.offsets[k] + spec.dims[k]) {
                uint64_t local_col = col - spec.offsets[k];
                reinterpret_cast<uint4*>(spec.out_ptrs[k])[row * spec.dims[k] + local_col] = v;
                break;
            }
        }
    }
}

// 128-bit BF16-in -> Float32-out column split for bias-free GGML sibling projections
// (offsets/dims/total_out are in 8-element uint4 BF16 vector units).
extern "C" __global__ void fused_split_multi_bf16_to_f32_vec8(const uint4* __restrict__ merged, SplitMultiSpec spec) {
    const uint64_t total = spec.num_rows * spec.total_out;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (; idx < total; idx += stride) {
        const uint64_t row = idx / spec.total_out;
        const uint64_t col = idx % spec.total_out;
        float vals[8];
        unpack_bf16x8(merged[idx], vals);
        const float4 f0 = make_float4(vals[0], vals[1], vals[2], vals[3]);
        const float4 f1 = make_float4(vals[4], vals[5], vals[6], vals[7]);
        for (uint32_t k = 0; k < spec.count; ++k) {
            if (col < spec.offsets[k] + spec.dims[k]) {
                const uint64_t local_col = col - spec.offsets[k];
                const uint64_t dst_vec = (row * spec.dims[k] + local_col) * 2ULL;
                float4* dst4 = reinterpret_cast<float4*>(spec.out_ptrs[k]);
                dst4[dst_vec]     = f0;
                dst4[dst_vec + 1] = f1;
                break;
            }
        }
    }
}

template <typename T, typename Acc, bool IsF16, bool IsBF16>
__device__ __forceinline__ void split_multi_bias_impl(const T* __restrict__ merged, SplitMultiSpec spec) {
    const uint64_t total = spec.num_rows * spec.total_out;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (; idx < total; idx += stride) {
        uint64_t row = idx / spec.total_out;
        uint64_t col = idx % spec.total_out;
        for (uint32_t k = 0; k < spec.count; ++k) {
            if (col < spec.offsets[k] + spec.dims[k]) {
                uint64_t local_col = col - spec.offsets[k];
                uint64_t dst_idx = row * spec.dims[k] + local_col;
                T* out_p = reinterpret_cast<T*>(spec.out_ptrs[k]);
                const T* bias_p = reinterpret_cast<const T*>(spec.bias_ptrs[k]);
                if (bias_p != nullptr) {
                    Acc v = load_norm_val<T, Acc, IsF16, IsBF16>(merged, idx) +
                            load_norm_val<T, Acc, IsF16, IsBF16>(bias_p, local_col);
                    store_norm_val<T, Acc, IsF16, IsBF16>(out_p, dst_idx, v);
                } else {
                    out_p[dst_idx] = merged[idx];
                }
                break;
            }
        }
    }
}

extern "C" __global__ void fused_split_multi_bias_f32(const float* merged, SplitMultiSpec spec) {
    split_multi_bias_impl<float, float, false, false>(merged, spec);
}

extern "C" __global__ void fused_split_multi_bias_f64(const double* merged, SplitMultiSpec spec) {
    split_multi_bias_impl<double, double, false, false>(merged, spec);
}

extern "C" __global__ void fused_split_multi_bias_f16(const uint16_t* merged, SplitMultiSpec spec) {
    split_multi_bias_impl<uint16_t, float, true, false>(merged, spec);
}

extern "C" __global__ void fused_split_multi_bias_bf16(const uint16_t* merged, SplitMultiSpec spec) {
    split_multi_bias_impl<uint16_t, float, false, true>(merged, spec);
}

// ============================================================================
// Fused Attention Q/K/V Prep (Optional Q/K RMSNorm + Split-Half RoPE + Layout
// Transpose + Optional In-Place K/V Cache DynamicUpdateSlice)
// ============================================================================

struct QKVPrepSpec {
    uint64_t batch_size;
    uint64_t seq_len;
    uint64_t num_q_heads;
    uint64_t num_kv_heads;
    uint64_t head_dim;
    uint64_t rotary_half_dim;
    uint64_t kv_cap;
    uint64_t q_in_batch_stride;
    uint64_t q_in_head_stride;
    uint64_t q_in_seq_stride;
    uint64_t q_out_batch_stride;
    uint64_t q_out_head_stride;
    uint64_t q_out_seq_stride;
    uint64_t k_in_batch_stride;
    uint64_t k_in_head_stride;
    uint64_t k_in_seq_stride;
    uint64_t k_out_batch_stride;
    uint64_t k_out_head_stride;
    uint64_t k_out_seq_stride;
    uint64_t v_in_batch_stride;
    uint64_t v_in_head_stride;
    uint64_t v_in_seq_stride;
    uint64_t cos_batch_stride;
    uint64_t cos_seq_stride;
    float q_eps;
    float q_gamma_offset;
    float k_eps;
    float k_gamma_offset;
    uint32_t flags;
    uint32_t pos_dtype;
    float v_eps;
    uint32_t _pad;
};

static_assert(sizeof(QKVPrepSpec) == 224, "QKVPrepSpec size mismatch");

__device__ __forceinline__ int64_t qkv_read_pos_scalar(const void* base, uint32_t idx_dt) {
    switch (idx_dt) {
        case 1U: return static_cast<int64_t>(*reinterpret_cast<const int8_t*>(base));
        case 2U: return static_cast<int64_t>(*reinterpret_cast<const int16_t*>(base));
        case 3U: return static_cast<int64_t>(*reinterpret_cast<const int32_t*>(base));
        case 4U: return *reinterpret_cast<const int64_t*>(base);
        case 5U: return static_cast<int64_t>(*reinterpret_cast<const uint8_t*>(base));
        case 6U: return static_cast<int64_t>(*reinterpret_cast<const uint16_t*>(base));
        case 7U: return static_cast<int64_t>(*reinterpret_cast<const uint32_t*>(base));
        case 8U: return static_cast<int64_t>(*reinterpret_cast<const uint64_t*>(base));
        default: return 0;
    }
}

struct QKVPrepScatterPos {
    uint64_t ptrs[32];
};

template <typename T, bool IsF16, bool IsBF16, bool ScatterPos = false, int MaxHalfK = 4>
__device__ void qkv_prep_impl(
    const T* __restrict__ q_in,
    const T* __restrict__ k_in,
    const T* __restrict__ v_in,
    const T* __restrict__ q_gamma,
    const T* __restrict__ k_gamma,
    const void* __restrict__ cos_raw,
    const void* __restrict__ sin_raw,
    const void* __restrict__ pos_raw,
    T* __restrict__ q_out,
    T* __restrict__ k_out,
    T* __restrict__ v_out,
    QKVPrepSpec spec,
    const QKVPrepScatterPos* scatter_pos = nullptr
) {
    constexpr int MAX_FULL_K = MaxHalfK * 2;
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) << 2) + static_cast<uint64_t>(threadIdx.x >> 5);
    const uint64_t lane = static_cast<uint64_t>(threadIdx.x & 31);

    const uint64_t rows_q = spec.batch_size * spec.num_q_heads * spec.seq_len;
    const uint64_t rows_k = spec.batch_size * spec.num_kv_heads * spec.seq_len;
    const bool has_k_cache = (spec.flags & (1U << 4)) != 0U;
    const bool has_v_cache = (spec.flags & (1U << 5)) != 0U;
    const uint64_t rows_v = has_v_cache ? rows_k : 0ULL;

    if (warp_id >= rows_q + rows_k + rows_v) return;

    const uint64_t head_dim = spec.head_dim;

    // V cache copy / scaleless RMSNorm branch (handles optional BSHD -> BHSD layout transposition on the fly).
    if (warp_id >= rows_q + rows_k) {
        const uint64_t idx = warp_id - (rows_q + rows_k);
        const uint64_t s = idx % spec.seq_len;
        const uint64_t tmp = idx / spec.seq_len;
        const uint64_t h = tmp % spec.num_kv_heads;
        const uint64_t b = tmp / spec.num_kv_heads;

        uint64_t dst_seq;
        if constexpr (ScatterPos) {
            int64_t p = qkv_read_pos_scalar(reinterpret_cast<const void*>(scatter_pos->ptrs[s]), spec.pos_dtype);
            if (p < 0) p = 0;
            else if (p >= static_cast<int64_t>(spec.kv_cap)) p = static_cast<int64_t>(spec.kv_cap) - 1;
            dst_seq = static_cast<uint64_t>(p);
            for (uint64_t s2 = s + 1; s2 < spec.seq_len; ++s2) {
                int64_t p2 = qkv_read_pos_scalar(reinterpret_cast<const void*>(scatter_pos->ptrs[s2]), spec.pos_dtype);
                if (p2 < 0) p2 = 0;
                else if (p2 >= static_cast<int64_t>(spec.kv_cap)) p2 = static_cast<int64_t>(spec.kv_cap) - 1;
                if (static_cast<uint64_t>(p2) == dst_seq) return;
            }
        } else {
            int64_t pos = qkv_read_pos_scalar(pos_raw, spec.pos_dtype);
            const int64_t max_pos = static_cast<int64_t>(spec.kv_cap - spec.seq_len);
            if (pos < 0) pos = 0;
            else if (pos > max_pos) pos = max_pos;
            dst_seq = static_cast<uint64_t>(pos) + s;
        }

        const uint64_t src_base = b * spec.v_in_batch_stride + h * spec.v_in_head_stride + s * spec.v_in_seq_stride;
        const uint64_t dst_base = b * spec.k_out_batch_stride + h * spec.k_out_head_stride + dst_seq * spec.k_out_seq_stride;
        const bool has_v_norm = (spec.flags & (1U << 10)) != 0U;
        if (!has_v_norm) {
            for (uint64_t d = lane; d < head_dim; d += 32ULL) {
                v_out[dst_base + d] = v_in[src_base + d];
            }
        } else {
            float vv[MAX_FULL_K];
            float sum_sq = 0.0f;
            #pragma unroll
            for (int k = 0; k < MAX_FULL_K; ++k) {
                const uint64_t d = lane + static_cast<uint64_t>(k) * 32ULL;
                if (d < head_dim) {
                    const float v = load_norm_val<T, float, IsF16, IsBF16>(v_in, src_base + d);
                    vv[k] = v;
                    sum_sq = __fmaf_rn(v, v, sum_sq);
                }
            }
            const float inv_rms = rsqrtf(warp_reduce_sum_f32(sum_sq) / static_cast<float>(head_dim) + spec.v_eps);
            #pragma unroll
            for (int k = 0; k < MAX_FULL_K; ++k) {
                const uint64_t d = lane + static_cast<uint64_t>(k) * 32ULL;
                if (d < head_dim) {
                    store_norm_val<T, float, IsF16, IsBF16>(v_out, dst_base + d, vv[k] * inv_rms);
                }
            }
        }
        return;
    }

    // Q or K branch: optional RMSNorm + split-half (full or partial) RoPE + optional KV cache scatter.
    const bool is_k = (warp_id >= rows_q);
    const uint64_t idx = is_k ? (warp_id - rows_q) : warp_id;
    const uint64_t n_heads = is_k ? spec.num_kv_heads : spec.num_q_heads;
    const uint64_t s = idx % spec.seq_len;
    const uint64_t tmp = idx / spec.seq_len;
    const uint64_t h = tmp % n_heads;
    const uint64_t b = tmp / n_heads;

    const T* in_ptr = is_k ? k_in : q_in;
    T* out_ptr = is_k ? k_out : q_out;
    const T* gamma_ptr = is_k ? k_gamma : q_gamma;
    const bool has_norm = is_k ? ((spec.flags & (1U << 2)) != 0U) : ((spec.flags & (1U << 0)) != 0U);
    const bool has_gamma = is_k ? ((spec.flags & (1U << 3)) != 0U) : ((spec.flags & (1U << 1)) != 0U);
    const bool gamma_is_f32 = is_k ? ((spec.flags & (1U << 9)) != 0U) : ((spec.flags & (1U << 8)) != 0U);
    const float* gamma_f32 = reinterpret_cast<const float*>(gamma_ptr);
    const float eps = is_k ? spec.k_eps : spec.q_eps;
    const float gamma_off = is_k ? spec.k_gamma_offset : spec.q_gamma_offset;

    const uint64_t src_base = is_k
        ? (b * spec.k_in_batch_stride + h * spec.k_in_head_stride + s * spec.k_in_seq_stride)
        : (b * spec.q_in_batch_stride + h * spec.q_in_head_stride + s * spec.q_in_seq_stride);

    uint64_t dst_seq = s;
    if (is_k && has_k_cache) {
        if constexpr (ScatterPos) {
            int64_t p = qkv_read_pos_scalar(reinterpret_cast<const void*>(scatter_pos->ptrs[s]), spec.pos_dtype);
            if (p < 0) p = 0;
            else if (p >= static_cast<int64_t>(spec.kv_cap)) p = static_cast<int64_t>(spec.kv_cap) - 1;
            dst_seq = static_cast<uint64_t>(p);
            for (uint64_t s2 = s + 1; s2 < spec.seq_len; ++s2) {
                int64_t p2 = qkv_read_pos_scalar(reinterpret_cast<const void*>(scatter_pos->ptrs[s2]), spec.pos_dtype);
                if (p2 < 0) p2 = 0;
                else if (p2 >= static_cast<int64_t>(spec.kv_cap)) p2 = static_cast<int64_t>(spec.kv_cap) - 1;
                if (static_cast<uint64_t>(p2) == dst_seq) return;
            }
        } else {
            int64_t pos = qkv_read_pos_scalar(pos_raw, spec.pos_dtype);
            const int64_t max_pos = static_cast<int64_t>(spec.kv_cap - spec.seq_len);
            if (pos < 0) pos = 0;
            else if (pos > max_pos) pos = max_pos;
            dst_seq = static_cast<uint64_t>(pos) + s;
        }
    }
    const uint64_t dst_base = is_k
        ? (b * spec.k_out_batch_stride + h * spec.k_out_head_stride + dst_seq * spec.k_out_seq_stride)
        : (b * spec.q_out_batch_stride + h * spec.q_out_head_stride + dst_seq * spec.q_out_seq_stride);

    const uint64_t half_dim = spec.rotary_half_dim;
    const uint64_t rot_end = half_dim << 1;
    const bool is_interleaved = (spec.flags & (1U << 7)) != 0U;

    float lo[MaxHalfK];
    float hi[MaxHalfK];
    float tail[MAX_FULL_K];
    float sum_sq = 0.0f;

    #pragma unroll
    for (int k = 0; k < MaxHalfK; ++k) {
        const uint64_t d = lane + static_cast<uint64_t>(k) * 32ULL;
        if (d < half_dim) {
            const uint64_t idx0 = is_interleaved ? (d << 1) : d;
            const uint64_t idx1 = is_interleaved ? ((d << 1) + 1ULL) : (d + half_dim);
            const float a = load_norm_val<T, float, IsF16, IsBF16>(in_ptr, src_base + idx0);
            const float bv = load_norm_val<T, float, IsF16, IsBF16>(in_ptr, src_base + idx1);
            lo[k] = a;
            hi[k] = bv;
            if (has_norm) {
                sum_sq = __fmaf_rn(a, a, __fmaf_rn(bv, bv, sum_sq));
            }
        }
    }
    if (rot_end < head_dim) {
        #pragma unroll
        for (int k = 0; k < MAX_FULL_K; ++k) {
            const uint64_t d = rot_end + lane + static_cast<uint64_t>(k) * 32ULL;
            if (d < head_dim) {
                const float v = load_norm_val<T, float, IsF16, IsBF16>(in_ptr, src_base + d);
                tail[k] = v;
                if (has_norm) {
                    sum_sq = __fmaf_rn(v, v, sum_sq);
                }
            }
        }
    }

    float inv_rms = 1.0f;
    if (has_norm) {
        sum_sq = warp_reduce_sum_f32(sum_sq);
        inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
    }

    const bool cos_is_f32 = (spec.flags & (1U << 6)) != 0U;
    const float* cos_f32 = reinterpret_cast<const float*>(cos_raw);
    const float* sin_f32 = reinterpret_cast<const float*>(sin_raw);
    const T* cos_t = reinterpret_cast<const T*>(cos_raw);
    const T* sin_t = reinterpret_cast<const T*>(sin_raw);
    const uint64_t cos_base = (b * spec.cos_batch_stride + s * spec.cos_seq_stride) * half_dim;

    #pragma unroll
    for (int k = 0; k < MaxHalfK; ++k) {
        const uint64_t d = lane + static_cast<uint64_t>(k) * 32ULL;
        if (d < half_dim) {
            const uint64_t idx0 = is_interleaved ? (d << 1) : d;
            const uint64_t idx1 = is_interleaved ? ((d << 1) + 1ULL) : (d + half_dim);
            float a = lo[k];
            float bv = hi[k];
            if (has_norm) {
                const float ga = has_gamma
                    ? ((((IsF16 || IsBF16) && gamma_is_f32) ? gamma_f32[idx0] : load_norm_val<T, float, IsF16, IsBF16>(gamma_ptr, idx0)) + gamma_off)
                    : 1.0f;
                const float gb = has_gamma
                    ? ((((IsF16 || IsBF16) && gamma_is_f32) ? gamma_f32[idx1] : load_norm_val<T, float, IsF16, IsBF16>(gamma_ptr, idx1)) + gamma_off)
                    : 1.0f;
                a *= inv_rms * ga;
                bv *= inv_rms * gb;
            }
            const float c = cos_is_f32 ? cos_f32[cos_base + d] : load_norm_val<T, float, IsF16, IsBF16>(cos_t, cos_base + d);
            const float sn = cos_is_f32 ? sin_f32[cos_base + d] : load_norm_val<T, float, IsF16, IsBF16>(sin_t, cos_base + d);
            store_norm_val<T, float, IsF16, IsBF16>(out_ptr, dst_base + idx0, a * c - bv * sn);
            store_norm_val<T, float, IsF16, IsBF16>(out_ptr, dst_base + idx1, bv * c + a * sn);
        }
    }
    if (rot_end < head_dim) {
        #pragma unroll
        for (int k = 0; k < MAX_FULL_K; ++k) {
            const uint64_t d = rot_end + lane + static_cast<uint64_t>(k) * 32ULL;
            if (d < head_dim) {
                float v = tail[k];
                if (has_norm) {
                    const float gv = has_gamma
                        ? ((((IsF16 || IsBF16) && gamma_is_f32) ? gamma_f32[d] : load_norm_val<T, float, IsF16, IsBF16>(gamma_ptr, d)) + gamma_off)
                        : 1.0f;
                    v *= inv_rms * gv;
                }
                store_norm_val<T, float, IsF16, IsBF16>(out_ptr, dst_base + d, v);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_qkv_prep_f32(
    const float* q_in, const float* k_in, const float* v_in,
    const float* q_gamma, const float* k_gamma,
    const void* cos_raw, const void* sin_raw, const void* pos_raw,
    float* q_out, float* k_out, float* v_out,
    QKVPrepSpec spec
) {
    qkv_prep_impl<float, false, false, false, 4>(q_in, k_in, v_in, q_gamma, k_gamma, cos_raw, sin_raw, pos_raw, q_out, k_out, v_out, spec);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_qkv_prep_f16(
    const uint16_t* q_in, const uint16_t* k_in, const uint16_t* v_in,
    const uint16_t* q_gamma, const uint16_t* k_gamma,
    const void* cos_raw, const void* sin_raw, const void* pos_raw,
    uint16_t* q_out, uint16_t* k_out, uint16_t* v_out,
    QKVPrepSpec spec
) {
    qkv_prep_impl<uint16_t, true, false, false, 4>(q_in, k_in, v_in, q_gamma, k_gamma, cos_raw, sin_raw, pos_raw, q_out, k_out, v_out, spec);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_qkv_prep_bf16(
    const uint16_t* q_in, const uint16_t* k_in, const uint16_t* v_in,
    const uint16_t* q_gamma, const uint16_t* k_gamma,
    const void* cos_raw, const void* sin_raw, const void* pos_raw,
    uint16_t* q_out, uint16_t* k_out, uint16_t* v_out,
    QKVPrepSpec spec
) {
    qkv_prep_impl<uint16_t, false, true, false, 4>(q_in, k_in, v_in, q_gamma, k_gamma, cos_raw, sin_raw, pos_raw, q_out, k_out, v_out, spec);
}

extern "C" __global__ __launch_bounds__(128, 2) void fused_qkv_prep_d512_f32(
    const float* q_in, const float* k_in, const float* v_in,
    const float* q_gamma, const float* k_gamma,
    const void* cos_raw, const void* sin_raw, const void* pos_raw,
    float* q_out, float* k_out, float* v_out,
    QKVPrepSpec spec
) {
    qkv_prep_impl<float, false, false, false, 8>(q_in, k_in, v_in, q_gamma, k_gamma, cos_raw, sin_raw, pos_raw, q_out, k_out, v_out, spec);
}

extern "C" __global__ __launch_bounds__(128, 2) void fused_qkv_prep_d512_f16(
    const uint16_t* q_in, const uint16_t* k_in, const uint16_t* v_in,
    const uint16_t* q_gamma, const uint16_t* k_gamma,
    const void* cos_raw, const void* sin_raw, const void* pos_raw,
    uint16_t* q_out, uint16_t* k_out, uint16_t* v_out,
    QKVPrepSpec spec
) {
    qkv_prep_impl<uint16_t, true, false, false, 8>(q_in, k_in, v_in, q_gamma, k_gamma, cos_raw, sin_raw, pos_raw, q_out, k_out, v_out, spec);
}

extern "C" __global__ __launch_bounds__(128, 2) void fused_qkv_prep_d512_bf16(
    const uint16_t* q_in, const uint16_t* k_in, const uint16_t* v_in,
    const uint16_t* q_gamma, const uint16_t* k_gamma,
    const void* cos_raw, const void* sin_raw, const void* pos_raw,
    uint16_t* q_out, uint16_t* k_out, uint16_t* v_out,
    QKVPrepSpec spec
) {
    qkv_prep_impl<uint16_t, false, true, false, 8>(q_in, k_in, v_in, q_gamma, k_gamma, cos_raw, sin_raw, pos_raw, q_out, k_out, v_out, spec);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_qkv_prep_scatter_f32(
    const float* q_in, const float* k_in, const float* v_in,
    const float* q_gamma, const float* k_gamma,
    const void* cos_raw, const void* sin_raw,
    QKVPrepScatterPos scatter_pos,
    float* q_out, float* k_out, float* v_out,
    QKVPrepSpec spec
) {
    qkv_prep_impl<float, false, false, true, 4>(q_in, k_in, v_in, q_gamma, k_gamma, cos_raw, sin_raw, nullptr, q_out, k_out, v_out, spec, &scatter_pos);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_qkv_prep_scatter_f16(
    const uint16_t* q_in, const uint16_t* k_in, const uint16_t* v_in,
    const uint16_t* q_gamma, const uint16_t* k_gamma,
    const void* cos_raw, const void* sin_raw,
    QKVPrepScatterPos scatter_pos,
    uint16_t* q_out, uint16_t* k_out, uint16_t* v_out,
    QKVPrepSpec spec
) {
    qkv_prep_impl<uint16_t, true, false, true, 4>(q_in, k_in, v_in, q_gamma, k_gamma, cos_raw, sin_raw, nullptr, q_out, k_out, v_out, spec, &scatter_pos);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_qkv_prep_scatter_bf16(
    const uint16_t* q_in, const uint16_t* k_in, const uint16_t* v_in,
    const uint16_t* q_gamma, const uint16_t* k_gamma,
    const void* cos_raw, const void* sin_raw,
    QKVPrepScatterPos scatter_pos,
    uint16_t* q_out, uint16_t* k_out, uint16_t* v_out,
    QKVPrepSpec spec
) {
    qkv_prep_impl<uint16_t, false, true, true, 4>(q_in, k_in, v_in, q_gamma, k_gamma, cos_raw, sin_raw, nullptr, q_out, k_out, v_out, spec, &scatter_pos);
}

extern "C" __global__ __launch_bounds__(128, 2) void fused_qkv_prep_scatter_d512_f32(
    const float* q_in, const float* k_in, const float* v_in,
    const float* q_gamma, const float* k_gamma,
    const void* cos_raw, const void* sin_raw,
    QKVPrepScatterPos scatter_pos,
    float* q_out, float* k_out, float* v_out,
    QKVPrepSpec spec
) {
    qkv_prep_impl<float, false, false, true, 8>(q_in, k_in, v_in, q_gamma, k_gamma, cos_raw, sin_raw, nullptr, q_out, k_out, v_out, spec, &scatter_pos);
}

extern "C" __global__ __launch_bounds__(128, 2) void fused_qkv_prep_scatter_d512_f16(
    const uint16_t* q_in, const uint16_t* k_in, const uint16_t* v_in,
    const uint16_t* q_gamma, const uint16_t* k_gamma,
    const void* cos_raw, const void* sin_raw,
    QKVPrepScatterPos scatter_pos,
    uint16_t* q_out, uint16_t* k_out, uint16_t* v_out,
    QKVPrepSpec spec
) {
    qkv_prep_impl<uint16_t, true, false, true, 8>(q_in, k_in, v_in, q_gamma, k_gamma, cos_raw, sin_raw, nullptr, q_out, k_out, v_out, spec, &scatter_pos);
}

extern "C" __global__ __launch_bounds__(128, 2) void fused_qkv_prep_scatter_d512_bf16(
    const uint16_t* q_in, const uint16_t* k_in, const uint16_t* v_in,
    const uint16_t* q_gamma, const uint16_t* k_gamma,
    const void* cos_raw, const void* sin_raw,
    QKVPrepScatterPos scatter_pos,
    uint16_t* q_out, uint16_t* k_out, uint16_t* v_out,
    QKVPrepSpec spec
) {
    qkv_prep_impl<uint16_t, false, true, true, 8>(q_in, k_in, v_in, q_gamma, k_gamma, cos_raw, sin_raw, nullptr, q_out, k_out, v_out, spec, &scatter_pos);
}

// ============================================================================
// Fused S == 1 Causal Depthwise Conv1D State-Update + K-Tap Reduction + Act
// ============================================================================
// Safe for in-place state update (new_conv_state == conv_state): each thread loads
// all K-1 state taps for its disjoint (b, c) channels into registers before writing.

extern "C" __global__ __launch_bounds__(128, 4) void fused_conv1d_step_vec4_f32(
    const float4* __restrict__ conv_state,
    const float4* __restrict__ x0,
    const float4* __restrict__ x1,
    const float4* __restrict__ x2,
    const float4* __restrict__ weight,
    float4* __restrict__ out,
    float4* __restrict__ new_conv_state,
    uint64_t B, uint32_t K, uint64_t C4, uint64_t c0_4, uint64_t c01_4, uint32_t act
) {
    const uint64_t total = B * C4;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint64_t b = idx / C4;
    const uint64_t c4 = idx % C4;
    const uint32_t km1 = K - 1U;
    const uint64_t st_base = b * static_cast<uint64_t>(km1) * C4 + c4;

    float4 taps[7];
    #pragma unroll
    for (uint32_t t = 0U; t < 7U; ++t) {
        if (t < km1) {
            taps[t] = conv_state[st_base + static_cast<uint64_t>(t) * C4];
        }
    }
    float4 xv;
    if (c4 < c0_4) {
        xv = x0[b * c0_4 + c4];
    } else if (c4 < c01_4) {
        xv = x1[b * (c01_4 - c0_4) + (c4 - c0_4)];
    } else {
        xv = x2[b * (C4 - c01_4) + (c4 - c01_4)];
    }

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (uint32_t t = 0U; t < 7U; ++t) {
        if (t < km1) {
            const float4 wt = weight[static_cast<uint64_t>(t) * C4 + c4];
            acc.x = fmaf(taps[t].x, wt.x, acc.x);
            acc.y = fmaf(taps[t].y, wt.y, acc.y);
            acc.z = fmaf(taps[t].z, wt.z, acc.z);
            acc.w = fmaf(taps[t].w, wt.w, acc.w);
        }
    }
    const float4 wk = weight[static_cast<uint64_t>(km1) * C4 + c4];
    acc.x = fmaf(xv.x, wk.x, acc.x);
    acc.y = fmaf(xv.y, wk.y, acc.y);
    acc.z = fmaf(xv.z, wk.z, acc.z);
    acc.w = fmaf(xv.w, wk.w, acc.w);

    if (act != ACT_NONE) {
        acc.x = apply_act_f32(acc.x, act);
        acc.y = apply_act_f32(acc.y, act);
        acc.z = apply_act_f32(acc.z, act);
        acc.w = apply_act_f32(acc.w, act);
    }
    out[idx] = acc;

    if (new_conv_state != nullptr) {
        #pragma unroll
        for (uint32_t t = 0U; t < 6U; ++t) {
            if (t + 1U < km1) {
                new_conv_state[st_base + static_cast<uint64_t>(t) * C4] = taps[t + 1U];
            }
        }
        new_conv_state[st_base + static_cast<uint64_t>(km1 - 1U) * C4] = xv;
    }
}

template <bool IsBF16>
__device__ __forceinline__ void conv1d_step_vec8_half_impl(
    const uint4* __restrict__ conv_state,
    const uint4* __restrict__ x0,
    const uint4* __restrict__ x1,
    const uint4* __restrict__ x2,
    const void* __restrict__ weight_raw,
    uint4* __restrict__ out,
    uint4* __restrict__ new_conv_state,
    uint64_t B, uint32_t K, uint64_t C8, uint64_t c0_8, uint64_t c01_8, uint32_t w_dt, uint32_t act
) {
    const uint64_t total = B * C8;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint64_t b = idx / C8;
    const uint64_t c8 = idx % C8;
    const uint32_t km1 = K - 1U;
    const uint64_t st_base = b * static_cast<uint64_t>(km1) * C8 + c8;

    auto load_w8 = [&](uint64_t w_vec_idx, float w_out[8]) {
        if (w_dt == 0U) {
            const float4* wf4 = static_cast<const float4*>(weight_raw);
            float4 a = wf4[w_vec_idx * 2ULL];
            float4 bv = wf4[w_vec_idx * 2ULL + 1ULL];
            w_out[0] = a.x; w_out[1] = a.y; w_out[2] = a.z; w_out[3] = a.w;
            w_out[4] = bv.x; w_out[5] = bv.y; w_out[6] = bv.z; w_out[7] = bv.w;
        } else {
            uint4 wraw = static_cast<const uint4*>(weight_raw)[w_vec_idx];
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wraw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                w_out[j] = (w_dt == 1U) ? f16_to_f32(wp[j]) : bf16_to_f32(wp[j]);
            }
        }
    };

    uint4 taps[7];
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t t = 0U; t < km1; ++t) {
        uint4 tv = conv_state[st_base + static_cast<uint64_t>(t) * C8];
        taps[t] = tv;
        const uint16_t* tp = reinterpret_cast<const uint16_t*>(&tv);
        float w8[8];
        load_w8(static_cast<uint64_t>(t) * C8 + c8, w8);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float fv = IsBF16 ? bf16_to_f32(tp[j]) : f16_to_f32(tp[j]);
            acc[j] = fmaf(fv, w8[j], acc[j]);
        }
    }

    uint4 raw_x;
    if (c8 < c0_8) {
        raw_x = x0[b * c0_8 + c8];
    } else if (c8 < c01_8) {
        raw_x = x1[b * (c01_8 - c0_8) + (c8 - c0_8)];
    } else {
        raw_x = x2[b * (C8 - c01_8) + (c8 - c01_8)];
    }
    {
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(&raw_x);
        float w8[8];
        load_w8(static_cast<uint64_t>(km1) * C8 + c8, w8);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float fv = IsBF16 ? bf16_to_f32(xp[j]) : f16_to_f32(xp[j]);
            acc[j] = fmaf(fv, w8[j], acc[j]);
        }
    }

    uint4 out_raw;
    uint16_t* op = reinterpret_cast<uint16_t*>(&out_raw);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float v = (act != ACT_NONE) ? apply_act_f32(acc[j], act) : acc[j];
        op[j] = IsBF16 ? f32_to_bf16(v) : f32_to_f16(v);
    }
    out[idx] = out_raw;

    if (new_conv_state != nullptr) {
        for (uint32_t t = 0U; t + 1U < km1; ++t) {
            new_conv_state[st_base + static_cast<uint64_t>(t) * C8] = taps[t + 1U];
        }
        new_conv_state[st_base + static_cast<uint64_t>(km1 - 1U) * C8] = raw_x;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_conv1d_step_vec8_f16(
    const uint4* conv_state, const uint4* x0, const uint4* x1, const uint4* x2,
    const void* weight_raw, uint4* out, uint4* new_conv_state,
    uint64_t B, uint32_t K, uint64_t C8, uint64_t c0_8, uint64_t c01_8, uint32_t w_dt, uint32_t act
) {
    conv1d_step_vec8_half_impl<false>(conv_state, x0, x1, x2, weight_raw, out, new_conv_state, B, K, C8, c0_8, c01_8, w_dt, act);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_conv1d_step_vec8_bf16(
    const uint4* conv_state, const uint4* x0, const uint4* x1, const uint4* x2,
    const void* weight_raw, uint4* out, uint4* new_conv_state,
    uint64_t B, uint32_t K, uint64_t C8, uint64_t c0_8, uint64_t c01_8, uint32_t w_dt, uint32_t act
) {
    conv1d_step_vec8_half_impl<true>(conv_state, x0, x1, x2, weight_raw, out, new_conv_state, B, K, C8, c0_8, c01_8, w_dt, act);
}

template <typename T, bool IsF16, bool IsBF16>
__device__ __forceinline__ void conv1d_step_scalar_impl(
    const T* __restrict__ conv_state,
    const T* __restrict__ x0,
    const T* __restrict__ x1,
    const T* __restrict__ x2,
    const void* __restrict__ weight_raw,
    T* __restrict__ out,
    T* __restrict__ new_conv_state,
    uint64_t B, uint32_t K, uint64_t C, uint64_t c0, uint64_t c01, uint32_t w_dt, uint32_t act
) {
    const uint64_t total = B * C;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint64_t b = idx / C;
    const uint64_t c = idx % C;
    const uint32_t km1 = K - 1U;
    const uint64_t st_base = b * static_cast<uint64_t>(km1) * C + c;

    auto load_w = [&](uint64_t w_idx) -> float {
        if (w_dt == 0U) return static_cast<const float*>(weight_raw)[w_idx];
        if (w_dt == 1U) return f16_to_f32(static_cast<const uint16_t*>(weight_raw)[w_idx]);
        return bf16_to_f32(static_cast<const uint16_t*>(weight_raw)[w_idx]);
    };

    T raw_taps[7];
    float acc = 0.0f;
    for (uint32_t t = 0U; t < km1; ++t) {
        T tv = conv_state[st_base + static_cast<uint64_t>(t) * C];
        raw_taps[t] = tv;
        float fv = load_norm_val<T, float, IsF16, IsBF16>(&tv, 0ULL);
        acc = fmaf(fv, load_w(static_cast<uint64_t>(t) * C + c), acc);
    }
    T raw_x;
    if (c < c0) {
        raw_x = x0[b * c0 + c];
    } else if (c < c01) {
        raw_x = x1[b * (c01 - c0) + (c - c0)];
    } else {
        raw_x = x2[b * (C - c01) + (c - c01)];
    }
    float fx = load_norm_val<T, float, IsF16, IsBF16>(&raw_x, 0ULL);
    acc = fmaf(fx, load_w(static_cast<uint64_t>(km1) * C + c), acc);
    if (act != ACT_NONE) {
        acc = apply_act_f32(acc, act);
    }
    store_norm_val<T, float, IsF16, IsBF16>(out, idx, acc);

    if (new_conv_state != nullptr) {
        for (uint32_t t = 0U; t + 1U < km1; ++t) {
            new_conv_state[st_base + static_cast<uint64_t>(t) * C] = raw_taps[t + 1U];
        }
        new_conv_state[st_base + static_cast<uint64_t>(km1 - 1U) * C] = raw_x;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_conv1d_step_f32(
    const float* conv_state, const float* x0, const float* x1, const float* x2, const void* weight_raw,
    float* out, float* new_conv_state,
    uint64_t B, uint32_t K, uint64_t C, uint64_t c0, uint64_t c01, uint32_t w_dt, uint32_t act
) {
    conv1d_step_scalar_impl<float, false, false>(conv_state, x0, x1, x2, weight_raw, out, new_conv_state, B, K, C, c0, c01, w_dt, act);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_conv1d_step_f16(
    const uint16_t* conv_state, const uint16_t* x0, const uint16_t* x1, const uint16_t* x2, const void* weight_raw,
    uint16_t* out, uint16_t* new_conv_state,
    uint64_t B, uint32_t K, uint64_t C, uint64_t c0, uint64_t c01, uint32_t w_dt, uint32_t act
) {
    conv1d_step_scalar_impl<uint16_t, true, false>(conv_state, x0, x1, x2, weight_raw, out, new_conv_state, B, K, C, c0, c01, w_dt, act);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_conv1d_step_bf16(
    const uint16_t* conv_state, const uint16_t* x0, const uint16_t* x1, const uint16_t* x2, const void* weight_raw,
    uint16_t* out, uint16_t* new_conv_state,
    uint64_t B, uint32_t K, uint64_t C, uint64_t c0, uint64_t c01, uint32_t w_dt, uint32_t act
) {
    conv1d_step_scalar_impl<uint16_t, false, true>(conv_state, x0, x1, x2, weight_raw, out, new_conv_state, B, K, C, c0, c01, w_dt, act);
}

// ============================================================================
// Multi-step (S = 1..8) Causal Depthwise Conv1D with Optional History Indexing,
// Input Channel Concatenation (up to 3), and Output Channel Split (up to 3).
// ============================================================================
__device__ __forceinline__ uint32_t conv1d_resolve_st_off(
    const uint8_t* commit_idx_ptr, uint32_t st_len, uint32_t km1, uint32_t flags
) {
    if ((flags & 1U) == 0U) return 0U;
    int64_t raw = ((flags & 2U) != 0U)
        ? *reinterpret_cast<const int64_t*>(commit_idx_ptr)
        : static_cast<int64_t>(*reinterpret_cast<const int32_t*>(commit_idx_ptr));
    const int64_t max_off = static_cast<int64_t>(st_len) - static_cast<int64_t>(km1);
    if (raw < 0) raw = 0;
    else if (raw > max_off) raw = max_off;
    return static_cast<uint32_t>(raw);
}

__device__ __forceinline__ uint32_t conv1d_resolve_write_off(
    const uint8_t* write_off_ptr, uint32_t st_len, uint32_t new_st_len, uint32_t flags
) {
    if ((flags & 4U) == 0U) return 0U;
    int64_t raw = ((flags & 8U) != 0U)
        ? *reinterpret_cast<const int64_t*>(write_off_ptr)
        : static_cast<int64_t>(*reinterpret_cast<const int32_t*>(write_off_ptr));
    const int64_t max_off = static_cast<int64_t>(st_len) - static_cast<int64_t>(new_st_len);
    if (raw < 0) raw = 0;
    else if (raw > max_off) raw = max_off;
    return static_cast<uint32_t>(raw);
}

template <bool IsBF16>
__device__ __forceinline__ void conv1d_step_multi_vec8_k4_half_impl(
    const uint4* __restrict__ conv_state,
    const uint4* __restrict__ x0,
    const uint4* __restrict__ x1,
    const uint4* __restrict__ x2,
    const void* __restrict__ weight_raw,
    const uint8_t* __restrict__ commit_idx_ptr,
    const uint8_t* __restrict__ write_off_ptr,
    uint4* __restrict__ out0,
    uint4* __restrict__ out1,
    uint4* __restrict__ out2,
    uint4* __restrict__ new_conv_state,
    uint64_t B, uint32_t S, uint32_t st_len, uint32_t new_st_start, uint32_t new_st_len,
    uint64_t C8, uint64_t c0_8, uint64_t c01_8, uint64_t oc0_8, uint64_t oc01_8,
    uint32_t w_dt, uint32_t act, uint32_t flags
) {
    const uint64_t total = B * C8;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint64_t b = idx / C8;
    const uint64_t c8 = idx % C8;
    const uint32_t st_off = conv1d_resolve_st_off(commit_idx_ptr, st_len, 3U, flags);
    const uint32_t wr_off = conv1d_resolve_write_off(write_off_ptr, st_len, new_st_len, flags);

    // Load 3 initial state taps into explicit registers (zero local-memory stack frame,
    // 100% safe for in-place conv_state == new_conv_state).
    const uint64_t st_base = (b * static_cast<uint64_t>(st_len) + static_cast<uint64_t>(st_off)) * C8 + c8;
    uint4 t0 = conv_state[st_base];
    uint4 t1 = conv_state[st_base + C8];
    uint4 t2 = conv_state[st_base + 2ULL * C8];

    // Write any state-sourced slots of new_conv_state now before registers shift.
    const uint64_t nst_base = (b * static_cast<uint64_t>(new_st_len) + static_cast<uint64_t>(wr_off)) * C8 + c8;
    const uint32_t new_st_end = new_st_start + new_st_len;
    if (new_conv_state != nullptr) {
        if (0U >= new_st_start && 0U < new_st_end) {
            new_conv_state[nst_base + static_cast<uint64_t>(0U - new_st_start) * C8] = t0;
        }
        if (1U >= new_st_start && 1U < new_st_end) {
            new_conv_state[nst_base + static_cast<uint64_t>(1U - new_st_start) * C8] = t1;
        }
        if (2U >= new_st_start && 2U < new_st_end) {
            new_conv_state[nst_base + static_cast<uint64_t>(2U - new_st_start) * C8] = t2;
        }
    }

    // Load all 4 kernel taps ONCE into packed registers (avoids Sx redundant weight loads).
    auto load_w8 = [&](uint64_t w_vec_idx, float w_out[8]) {
        if (w_dt == 0U) {
            const float4* wf4 = static_cast<const float4*>(weight_raw);
            float4 a = wf4[w_vec_idx * 2ULL];
            float4 bv = wf4[w_vec_idx * 2ULL + 1ULL];
            w_out[0] = a.x; w_out[1] = a.y; w_out[2] = a.z; w_out[3] = a.w;
            w_out[4] = bv.x; w_out[5] = bv.y; w_out[6] = bv.z; w_out[7] = bv.w;
        } else {
            uint4 wraw = static_cast<const uint4*>(weight_raw)[w_vec_idx];
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wraw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                w_out[j] = (w_dt == 1U) ? f16_to_f32(wp[j]) : bf16_to_f32(wp[j]);
            }
        }
    };
    float w0[8], w1[8], w2[8], w3[8];
    load_w8(c8, w0);
    load_w8(C8 + c8, w1);
    load_w8(2ULL * C8 + c8, w2);
    load_w8(3ULL * C8 + c8, w3);

    const uint4* src_ptr;
    uint64_t src_stride;
    uint64_t src_base;
    if (c8 < c0_8) {
        src_ptr = x0;
        src_stride = c0_8;
        src_base = b * static_cast<uint64_t>(S) * c0_8 + c8;
    } else if (c8 < c01_8) {
        const uint64_t c1_8 = c01_8 - c0_8;
        src_ptr = x1;
        src_stride = c1_8;
        src_base = b * static_cast<uint64_t>(S) * c1_8 + (c8 - c0_8);
    } else {
        const uint64_t c2_8 = C8 - c01_8;
        src_ptr = x2;
        src_stride = c2_8;
        src_base = b * static_cast<uint64_t>(S) * c2_8 + (c8 - c01_8);
    }

    uint4* dst_ptr;
    uint64_t dst_stride;
    uint64_t dst_base;
    if (c8 < oc0_8) {
        dst_ptr = out0;
        dst_stride = oc0_8;
        dst_base = b * static_cast<uint64_t>(S) * oc0_8 + c8;
    } else if (c8 < oc01_8) {
        const uint64_t oc1_8 = oc01_8 - oc0_8;
        dst_ptr = out1;
        dst_stride = oc1_8;
        dst_base = b * static_cast<uint64_t>(S) * oc1_8 + (c8 - oc0_8);
    } else {
        const uint64_t oc2_8 = C8 - oc01_8;
        dst_ptr = out2;
        dst_stride = oc2_8;
        dst_base = b * static_cast<uint64_t>(S) * oc2_8 + (c8 - oc01_8);
    }

    auto unpack8 = [](uint4 rv, float out_f[8]) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&rv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            out_f[j] = IsBF16 ? bf16_to_f32(p[j]) : f16_to_f32(p[j]);
        }
    };

    float f0[8], f1[8], f2[8];
    unpack8(t0, f0);
    unpack8(t1, f1);
    unpack8(t2, f2);

    for (uint32_t s = 0U; s < S; ++s) {
        const uint4 x_s = src_ptr[src_base + static_cast<uint64_t>(s) * src_stride];
        const uint32_t pos = 3U + s;
        if (new_conv_state != nullptr && pos >= new_st_start && pos < new_st_end) {
            new_conv_state[nst_base + static_cast<uint64_t>(pos - new_st_start) * C8] = x_s;
        }
        float f3[8];
        unpack8(x_s, f3);

        uint4 out_raw;
        uint16_t* op = reinterpret_cast<uint16_t*>(&out_raw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float acc = fmaf(f0[j], w0[j], fmaf(f1[j], w1[j], fmaf(f2[j], w2[j], f3[j] * w3[j])));
            float v = (act != ACT_NONE) ? apply_act_f32(acc, act) : acc;
            op[j] = IsBF16 ? f32_to_bf16(v) : f32_to_f16(v);
            f0[j] = f1[j];
            f1[j] = f2[j];
            f2[j] = f3[j];
        }
        dst_ptr[dst_base + static_cast<uint64_t>(s) * dst_stride] = out_raw;
    }
}

extern "C" __global__ __launch_bounds__(64, 4) void fused_conv1d_step_multi_vec8_k4_f16(
    const uint4* conv_state, const uint4* x0, const uint4* x1, const uint4* x2,
    const void* weight_raw, const uint8_t* commit_idx_ptr, const uint8_t* write_off_ptr,
    uint4* out0, uint4* out1, uint4* out2, uint4* new_conv_state,
    uint64_t B, uint32_t S, uint32_t st_len, uint32_t new_st_start, uint32_t new_st_len,
    uint64_t C8, uint64_t c0_8, uint64_t c01_8, uint64_t oc0_8, uint64_t oc01_8,
    uint32_t w_dt, uint32_t act, uint32_t flags
) {
    conv1d_step_multi_vec8_k4_half_impl<false>(
        conv_state, x0, x1, x2, weight_raw, commit_idx_ptr, write_off_ptr, out0, out1, out2, new_conv_state,
        B, S, st_len, new_st_start, new_st_len, C8, c0_8, c01_8, oc0_8, oc01_8, w_dt, act, flags);
}

extern "C" __global__ __launch_bounds__(64, 4) void fused_conv1d_step_multi_vec8_k4_bf16(
    const uint4* conv_state, const uint4* x0, const uint4* x1, const uint4* x2,
    const void* weight_raw, const uint8_t* commit_idx_ptr, const uint8_t* write_off_ptr,
    uint4* out0, uint4* out1, uint4* out2, uint4* new_conv_state,
    uint64_t B, uint32_t S, uint32_t st_len, uint32_t new_st_start, uint32_t new_st_len,
    uint64_t C8, uint64_t c0_8, uint64_t c01_8, uint64_t oc0_8, uint64_t oc01_8,
    uint32_t w_dt, uint32_t act, uint32_t flags
) {
    conv1d_step_multi_vec8_k4_half_impl<true>(
        conv_state, x0, x1, x2, weight_raw, commit_idx_ptr, write_off_ptr, out0, out1, out2, new_conv_state,
        B, S, st_len, new_st_start, new_st_len, C8, c0_8, c01_8, oc0_8, oc01_8, w_dt, act, flags);
}

template <bool IsBF16>
__device__ __forceinline__ void conv1d_step_multi_vec8_half_impl(
    const uint4* __restrict__ conv_state,
    const uint4* __restrict__ x0,
    const uint4* __restrict__ x1,
    const uint4* __restrict__ x2,
    const void* __restrict__ weight_raw,
    const uint8_t* __restrict__ commit_idx_ptr,
    const uint8_t* __restrict__ write_off_ptr,
    uint4* __restrict__ out0,
    uint4* __restrict__ out1,
    uint4* __restrict__ out2,
    uint4* __restrict__ new_conv_state,
    uint64_t B, uint32_t S, uint32_t K, uint32_t st_len, uint32_t new_st_start, uint32_t new_st_len,
    uint64_t C8, uint64_t c0_8, uint64_t c01_8, uint64_t oc0_8, uint64_t oc01_8,
    uint32_t w_dt, uint32_t act, uint32_t flags
) {
    const uint64_t total = B * C8;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint64_t b = idx / C8;
    const uint64_t c8 = idx % C8;
    const uint32_t km1 = K - 1U;
    const uint32_t st_off = conv1d_resolve_st_off(commit_idx_ptr, st_len, km1, flags);
    const uint32_t wr_off = conv1d_resolve_write_off(write_off_ptr, st_len, new_st_len, flags);

    // Load all K-1 state taps and all S input tokens into registers BEFORE any output/state writes
    // (100% safe for in-place conv_state == new_conv_state and out == x).
    uint4 raw_st[7];
    const uint64_t st_base = (b * static_cast<uint64_t>(st_len) + static_cast<uint64_t>(st_off)) * C8 + c8;
    for (uint32_t t = 0U; t < km1; ++t) {
        raw_st[t] = conv_state[st_base + static_cast<uint64_t>(t) * C8];
    }

    uint4 raw_x[8];
    if (c8 < c0_8) {
        const uint64_t x_base = b * static_cast<uint64_t>(S) * c0_8 + c8;
        for (uint32_t s = 0U; s < S; ++s) {
            raw_x[s] = x0[x_base + static_cast<uint64_t>(s) * c0_8];
        }
    } else if (c8 < c01_8) {
        const uint64_t c1_8 = c01_8 - c0_8;
        const uint64_t x_base = b * static_cast<uint64_t>(S) * c1_8 + (c8 - c0_8);
        for (uint32_t s = 0U; s < S; ++s) {
            raw_x[s] = x1[x_base + static_cast<uint64_t>(s) * c1_8];
        }
    } else {
        const uint64_t c2_8 = C8 - c01_8;
        const uint64_t x_base = b * static_cast<uint64_t>(S) * c2_8 + (c8 - c01_8);
        for (uint32_t s = 0U; s < S; ++s) {
            raw_x[s] = x2[x_base + static_cast<uint64_t>(s) * c2_8];
        }
    }

    if (new_conv_state != nullptr) {
        const uint64_t nst_base = (b * static_cast<uint64_t>(new_st_len) + static_cast<uint64_t>(wr_off)) * C8 + c8;
        for (uint32_t t = 0U; t < new_st_len; ++t) {
            const uint32_t pos = new_st_start + t;
            new_conv_state[nst_base + static_cast<uint64_t>(t) * C8] = (pos < km1) ? raw_st[pos] : raw_x[pos - km1];
        }
    }

    auto load_w8 = [&](uint64_t w_vec_idx, float w_out[8]) {
        if (w_dt == 0U) {
            const float4* wf4 = static_cast<const float4*>(weight_raw);
            float4 a = wf4[w_vec_idx * 2ULL];
            float4 bv = wf4[w_vec_idx * 2ULL + 1ULL];
            w_out[0] = a.x; w_out[1] = a.y; w_out[2] = a.z; w_out[3] = a.w;
            w_out[4] = bv.x; w_out[5] = bv.y; w_out[6] = bv.z; w_out[7] = bv.w;
        } else {
            uint4 wraw = static_cast<const uint4*>(weight_raw)[w_vec_idx];
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wraw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                w_out[j] = (w_dt == 1U) ? f16_to_f32(wp[j]) : bf16_to_f32(wp[j]);
            }
        }
    };

    uint4* dst_ptr;
    uint64_t dst_stride;
    uint64_t dst_base;
    if (c8 < oc0_8) {
        dst_ptr = out0;
        dst_stride = oc0_8;
        dst_base = b * static_cast<uint64_t>(S) * oc0_8 + c8;
    } else if (c8 < oc01_8) {
        const uint64_t oc1_8 = oc01_8 - oc0_8;
        dst_ptr = out1;
        dst_stride = oc1_8;
        dst_base = b * static_cast<uint64_t>(S) * oc1_8 + (c8 - oc0_8);
    } else {
        const uint64_t oc2_8 = C8 - oc01_8;
        dst_ptr = out2;
        dst_stride = oc2_8;
        dst_base = b * static_cast<uint64_t>(S) * oc2_8 + (c8 - oc01_8);
    }

    for (uint32_t s = 0U; s < S; ++s) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t k = 0U; k < K; ++k) {
            const uint32_t pos = s + k;
            const uint4 rv = (pos < km1) ? raw_st[pos] : raw_x[pos - km1];
            const uint16_t* tp = reinterpret_cast<const uint16_t*>(&rv);
            float w8[8];
            load_w8(static_cast<uint64_t>(k) * C8 + c8, w8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float fv = IsBF16 ? bf16_to_f32(tp[j]) : f16_to_f32(tp[j]);
                acc[j] = fmaf(fv, w8[j], acc[j]);
            }
        }
        uint4 out_raw;
        uint16_t* op = reinterpret_cast<uint16_t*>(&out_raw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = (act != ACT_NONE) ? apply_act_f32(acc[j], act) : acc[j];
            op[j] = IsBF16 ? f32_to_bf16(v) : f32_to_f16(v);
        }
        dst_ptr[dst_base + static_cast<uint64_t>(s) * dst_stride] = out_raw;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_conv1d_step_multi_vec8_f16(
    const uint4* conv_state, const uint4* x0, const uint4* x1, const uint4* x2,
    const void* weight_raw, const uint8_t* commit_idx_ptr, const uint8_t* write_off_ptr,
    uint4* out0, uint4* out1, uint4* out2, uint4* new_conv_state,
    uint64_t B, uint32_t S, uint32_t K, uint32_t st_len, uint32_t new_st_start, uint32_t new_st_len,
    uint64_t C8, uint64_t c0_8, uint64_t c01_8, uint64_t oc0_8, uint64_t oc01_8,
    uint32_t w_dt, uint32_t act, uint32_t flags
) {
    conv1d_step_multi_vec8_half_impl<false>(
        conv_state, x0, x1, x2, weight_raw, commit_idx_ptr, write_off_ptr, out0, out1, out2, new_conv_state,
        B, S, K, st_len, new_st_start, new_st_len, C8, c0_8, c01_8, oc0_8, oc01_8, w_dt, act, flags);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_conv1d_step_multi_vec8_bf16(
    const uint4* conv_state, const uint4* x0, const uint4* x1, const uint4* x2,
    const void* weight_raw, const uint8_t* commit_idx_ptr, const uint8_t* write_off_ptr,
    uint4* out0, uint4* out1, uint4* out2, uint4* new_conv_state,
    uint64_t B, uint32_t S, uint32_t K, uint32_t st_len, uint32_t new_st_start, uint32_t new_st_len,
    uint64_t C8, uint64_t c0_8, uint64_t c01_8, uint64_t oc0_8, uint64_t oc01_8,
    uint32_t w_dt, uint32_t act, uint32_t flags
) {
    conv1d_step_multi_vec8_half_impl<true>(
        conv_state, x0, x1, x2, weight_raw, commit_idx_ptr, write_off_ptr, out0, out1, out2, new_conv_state,
        B, S, K, st_len, new_st_start, new_st_len, C8, c0_8, c01_8, oc0_8, oc01_8, w_dt, act, flags);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_conv1d_step_multi_vec4_f32(
    const float4* __restrict__ conv_state,
    const float4* __restrict__ x0,
    const float4* __restrict__ x1,
    const float4* __restrict__ x2,
    const float4* __restrict__ weight,
    const uint8_t* __restrict__ commit_idx_ptr,
    const uint8_t* __restrict__ write_off_ptr,
    float4* __restrict__ out0,
    float4* __restrict__ out1,
    float4* __restrict__ out2,
    float4* __restrict__ new_conv_state,
    uint64_t B, uint32_t S, uint32_t K, uint32_t st_len, uint32_t new_st_start, uint32_t new_st_len,
    uint64_t C4, uint64_t c0_4, uint64_t c01_4, uint64_t oc0_4, uint64_t oc01_4,
    uint32_t act, uint32_t flags
) {
    const uint64_t total = B * C4;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint64_t b = idx / C4;
    const uint64_t c4 = idx % C4;
    const uint32_t km1 = K - 1U;
    const uint32_t st_off = conv1d_resolve_st_off(commit_idx_ptr, st_len, km1, flags);
    const uint32_t wr_off = conv1d_resolve_write_off(write_off_ptr, st_len, new_st_len, flags);

    float4 st[7];
    const uint64_t st_base = (b * static_cast<uint64_t>(st_len) + static_cast<uint64_t>(st_off)) * C4 + c4;
    for (uint32_t t = 0U; t < km1; ++t) {
        st[t] = conv_state[st_base + static_cast<uint64_t>(t) * C4];
    }

    float4 xv[8];
    if (c4 < c0_4) {
        const uint64_t x_base = b * static_cast<uint64_t>(S) * c0_4 + c4;
        for (uint32_t s = 0U; s < S; ++s) {
            xv[s] = x0[x_base + static_cast<uint64_t>(s) * c0_4];
        }
    } else if (c4 < c01_4) {
        const uint64_t c1_4 = c01_4 - c0_4;
        const uint64_t x_base = b * static_cast<uint64_t>(S) * c1_4 + (c4 - c0_4);
        for (uint32_t s = 0U; s < S; ++s) {
            xv[s] = x1[x_base + static_cast<uint64_t>(s) * c1_4];
        }
    } else {
        const uint64_t c2_4 = C4 - c01_4;
        const uint64_t x_base = b * static_cast<uint64_t>(S) * c2_4 + (c4 - c01_4);
        for (uint32_t s = 0U; s < S; ++s) {
            xv[s] = x2[x_base + static_cast<uint64_t>(s) * c2_4];
        }
    }

    if (new_conv_state != nullptr) {
        const uint64_t nst_base = (b * static_cast<uint64_t>(new_st_len) + static_cast<uint64_t>(wr_off)) * C4 + c4;
        for (uint32_t t = 0U; t < new_st_len; ++t) {
            const uint32_t pos = new_st_start + t;
            new_conv_state[nst_base + static_cast<uint64_t>(t) * C4] = (pos < km1) ? st[pos] : xv[pos - km1];
        }
    }

    float4* dst_ptr;
    uint64_t dst_stride;
    uint64_t dst_base;
    if (c4 < oc0_4) {
        dst_ptr = out0;
        dst_stride = oc0_4;
        dst_base = b * static_cast<uint64_t>(S) * oc0_4 + c4;
    } else if (c4 < oc01_4) {
        const uint64_t oc1_4 = oc01_4 - oc0_4;
        dst_ptr = out1;
        dst_stride = oc1_4;
        dst_base = b * static_cast<uint64_t>(S) * oc1_4 + (c4 - oc0_4);
    } else {
        const uint64_t oc2_4 = C4 - oc01_4;
        dst_ptr = out2;
        dst_stride = oc2_4;
        dst_base = b * static_cast<uint64_t>(S) * oc2_4 + (c4 - oc01_4);
    }

    for (uint32_t s = 0U; s < S; ++s) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t k = 0U; k < K; ++k) {
            const uint32_t pos = s + k;
            const float4 tv = (pos < km1) ? st[pos] : xv[pos - km1];
            const float4 wv = weight[static_cast<uint64_t>(k) * C4 + c4];
            acc.x = fmaf(tv.x, wv.x, acc.x);
            acc.y = fmaf(tv.y, wv.y, acc.y);
            acc.z = fmaf(tv.z, wv.z, acc.z);
            acc.w = fmaf(tv.w, wv.w, acc.w);
        }
        if (act != ACT_NONE) {
            acc.x = apply_act_f32(acc.x, act);
            acc.y = apply_act_f32(acc.y, act);
            acc.z = apply_act_f32(acc.z, act);
            acc.w = apply_act_f32(acc.w, act);
        }
        dst_ptr[dst_base + static_cast<uint64_t>(s) * dst_stride] = acc;
    }
}

template <typename T, bool IsF16, bool IsBF16>
__device__ __forceinline__ void conv1d_step_multi_scalar_impl(
    const T* __restrict__ conv_state,
    const T* __restrict__ x0,
    const T* __restrict__ x1,
    const T* __restrict__ x2,
    const void* __restrict__ weight_raw,
    const uint8_t* __restrict__ commit_idx_ptr,
    const uint8_t* __restrict__ write_off_ptr,
    T* __restrict__ out0,
    T* __restrict__ out1,
    T* __restrict__ out2,
    T* __restrict__ new_conv_state,
    uint64_t B, uint32_t S, uint32_t K, uint32_t st_len, uint32_t new_st_start, uint32_t new_st_len,
    uint64_t C, uint64_t c0, uint64_t c01, uint64_t oc0, uint64_t oc01,
    uint32_t w_dt, uint32_t act, uint32_t flags
) {
    const uint64_t total = B * C;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint64_t b = idx / C;
    const uint64_t c = idx % C;
    const uint32_t km1 = K - 1U;
    const uint32_t st_off = conv1d_resolve_st_off(commit_idx_ptr, st_len, km1, flags);
    const uint32_t wr_off = conv1d_resolve_write_off(write_off_ptr, st_len, new_st_len, flags);

    T raw_st[7];
    const uint64_t st_base = (b * static_cast<uint64_t>(st_len) + static_cast<uint64_t>(st_off)) * C + c;
    for (uint32_t t = 0U; t < km1; ++t) {
        raw_st[t] = conv_state[st_base + static_cast<uint64_t>(t) * C];
    }

    T raw_x[8];
    if (c < c0) {
        const uint64_t x_base = b * static_cast<uint64_t>(S) * c0 + c;
        for (uint32_t s = 0U; s < S; ++s) {
            raw_x[s] = x0[x_base + static_cast<uint64_t>(s) * c0];
        }
    } else if (c < c01) {
        const uint64_t c1 = c01 - c0;
        const uint64_t x_base = b * static_cast<uint64_t>(S) * c1 + (c - c0);
        for (uint32_t s = 0U; s < S; ++s) {
            raw_x[s] = x1[x_base + static_cast<uint64_t>(s) * c1];
        }
    } else {
        const uint64_t c2 = C - c01;
        const uint64_t x_base = b * static_cast<uint64_t>(S) * c2 + (c - c01);
        for (uint32_t s = 0U; s < S; ++s) {
            raw_x[s] = x2[x_base + static_cast<uint64_t>(s) * c2];
        }
    }

    if (new_conv_state != nullptr) {
        const uint64_t nst_base = (b * static_cast<uint64_t>(new_st_len) + static_cast<uint64_t>(wr_off)) * C + c;
        for (uint32_t t = 0U; t < new_st_len; ++t) {
            const uint32_t pos = new_st_start + t;
            new_conv_state[nst_base + static_cast<uint64_t>(t) * C] = (pos < km1) ? raw_st[pos] : raw_x[pos - km1];
        }
    }

    auto load_w = [&](uint64_t wi) -> float {
        if (w_dt == 0U) return static_cast<const float*>(weight_raw)[wi];
        if (w_dt == 1U) return f16_to_f32(static_cast<const uint16_t*>(weight_raw)[wi]);
        return bf16_to_f32(static_cast<const uint16_t*>(weight_raw)[wi]);
    };
    auto to_f32 = [](T v) -> float {
        if constexpr (IsF16) return f16_to_f32(static_cast<uint16_t>(v));
        else if constexpr (IsBF16) return bf16_to_f32(static_cast<uint16_t>(v));
        else return static_cast<float>(v);
    };

    T* dst_ptr;
    uint64_t dst_stride;
    uint64_t dst_base;
    if (c < oc0) {
        dst_ptr = out0;
        dst_stride = oc0;
        dst_base = b * static_cast<uint64_t>(S) * oc0 + c;
    } else if (c < oc01) {
        const uint64_t oc1 = oc01 - oc0;
        dst_ptr = out1;
        dst_stride = oc1;
        dst_base = b * static_cast<uint64_t>(S) * oc1 + (c - oc0);
    } else {
        const uint64_t oc2 = C - oc01;
        dst_ptr = out2;
        dst_stride = oc2;
        dst_base = b * static_cast<uint64_t>(S) * oc2 + (c - oc01);
    }

    for (uint32_t s = 0U; s < S; ++s) {
        float acc = 0.0f;
        for (uint32_t k = 0U; k < K; ++k) {
            const uint32_t pos = s + k;
            const T tv = (pos < km1) ? raw_st[pos] : raw_x[pos - km1];
            acc = fmaf(to_f32(tv), load_w(static_cast<uint64_t>(k) * C + c), acc);
        }
        if (act != ACT_NONE) {
            acc = apply_act_f32(acc, act);
        }
        store_norm_val<T, float, IsF16, IsBF16>(dst_ptr, dst_base + static_cast<uint64_t>(s) * dst_stride, acc);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_conv1d_step_multi_f32(
    const float* conv_state, const float* x0, const float* x1, const float* x2,
    const void* weight_raw, const uint8_t* commit_idx_ptr, const uint8_t* write_off_ptr,
    float* out0, float* out1, float* out2, float* new_conv_state,
    uint64_t B, uint32_t S, uint32_t K, uint32_t st_len, uint32_t new_st_start, uint32_t new_st_len,
    uint64_t C, uint64_t c0, uint64_t c01, uint64_t oc0, uint64_t oc01,
    uint32_t w_dt, uint32_t act, uint32_t flags
) {
    conv1d_step_multi_scalar_impl<float, false, false>(
        conv_state, x0, x1, x2, weight_raw, commit_idx_ptr, write_off_ptr, out0, out1, out2, new_conv_state,
        B, S, K, st_len, new_st_start, new_st_len, C, c0, c01, oc0, oc01, w_dt, act, flags);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_conv1d_step_multi_f16(
    const uint16_t* conv_state, const uint16_t* x0, const uint16_t* x1, const uint16_t* x2,
    const void* weight_raw, const uint8_t* commit_idx_ptr, const uint8_t* write_off_ptr,
    uint16_t* out0, uint16_t* out1, uint16_t* out2, uint16_t* new_conv_state,
    uint64_t B, uint32_t S, uint32_t K, uint32_t st_len, uint32_t new_st_start, uint32_t new_st_len,
    uint64_t C, uint64_t c0, uint64_t c01, uint64_t oc0, uint64_t oc01,
    uint32_t w_dt, uint32_t act, uint32_t flags
) {
    conv1d_step_multi_scalar_impl<uint16_t, true, false>(
        conv_state, x0, x1, x2, weight_raw, commit_idx_ptr, write_off_ptr, out0, out1, out2, new_conv_state,
        B, S, K, st_len, new_st_start, new_st_len, C, c0, c01, oc0, oc01, w_dt, act, flags);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_conv1d_step_multi_bf16(
    const uint16_t* conv_state, const uint16_t* x0, const uint16_t* x1, const uint16_t* x2,
    const void* weight_raw, const uint8_t* commit_idx_ptr, const uint8_t* write_off_ptr,
    uint16_t* out0, uint16_t* out1, uint16_t* out2, uint16_t* new_conv_state,
    uint64_t B, uint32_t S, uint32_t K, uint32_t st_len, uint32_t new_st_start, uint32_t new_st_len,
    uint64_t C, uint64_t c0, uint64_t c01, uint64_t oc0, uint64_t oc01,
    uint32_t w_dt, uint32_t act, uint32_t flags
) {
    conv1d_step_multi_scalar_impl<uint16_t, false, true>(
        conv_state, x0, x1, x2, weight_raw, commit_idx_ptr, write_off_ptr, out0, out1, out2, new_conv_state,
        B, S, K, st_len, new_st_start, new_st_len, C, c0, c01, oc0, oc01, w_dt, act, flags);
}

// ============================================================================
// Pure-PTX 128-bit (uint4 = 8 elements) Half/BF16 M=1 GEMV Kernels
// ============================================================================
// Matches ptx.HalfMultiDenseArgs (248 bytes, 8-byte aligned).
struct __align__(8) FusedHalfMultiOut {
    uint64_t w_ptrs[6];
    uint64_t out_ptrs[6];
    uint64_t bias_ptrs[6];
    uint64_t offsets[6];
    uint64_t dims[6];
    uint32_t count;
    uint32_t has_bias;
};

template <int Mode>
__device__ __forceinline__ float half_gemv_load(const uint16_t* ptr, uint64_t idx) {
    if constexpr (Mode == 1) {
        return f16_to_f32(ptr[idx]);
    } else {
        return bf16_to_f32(ptr[idx]);
    }
}

template <int Mode>
__device__ __forceinline__ void half_gemv_store(uint16_t* ptr, uint64_t idx, float val) {
    if constexpr (Mode == 1) {
        ptr[idx] = f32_to_f16(val);
    } else {
        ptr[idx] = f32_to_bf16(val);
    }
}

template <int Mode>
__device__ __forceinline__ float half_vec8_dot_acc(uint4 xv, uint4 wv, float acc) {
    if constexpr (Mode == 2) {
        acc = __fmaf_rn(__uint_as_float(xv.x << 16),         __uint_as_float(wv.x << 16),         acc);
        acc = __fmaf_rn(__uint_as_float(xv.x & 0xFFFF0000U), __uint_as_float(wv.x & 0xFFFF0000U), acc);
        acc = __fmaf_rn(__uint_as_float(xv.y << 16),         __uint_as_float(wv.y << 16),         acc);
        acc = __fmaf_rn(__uint_as_float(xv.y & 0xFFFF0000U), __uint_as_float(wv.y & 0xFFFF0000U), acc);
        acc = __fmaf_rn(__uint_as_float(xv.z << 16),         __uint_as_float(wv.z << 16),         acc);
        acc = __fmaf_rn(__uint_as_float(xv.z & 0xFFFF0000U), __uint_as_float(wv.z & 0xFFFF0000U), acc);
        acc = __fmaf_rn(__uint_as_float(xv.w << 16),         __uint_as_float(wv.w << 16),         acc);
        acc = __fmaf_rn(__uint_as_float(xv.w & 0xFFFF0000U), __uint_as_float(wv.w & 0xFFFF0000U), acc);
    } else {
        float2 xf0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        acc = __fmaf_rn(xf0.x, wf0.x, acc);
        acc = __fmaf_rn(xf0.y, wf0.y, acc);
        float2 xf1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
        acc = __fmaf_rn(xf1.x, wf1.x, acc);
        acc = __fmaf_rn(xf1.y, wf1.y, acc);
        float2 xf2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
        float2 wf2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
        acc = __fmaf_rn(xf2.x, wf2.x, acc);
        acc = __fmaf_rn(xf2.y, wf2.y, acc);
        float2 xf3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
        float2 wf3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
        acc = __fmaf_rn(xf3.x, wf3.x, acc);
        acc = __fmaf_rn(xf3.y, wf3.y, acc);
    }
    return acc;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, off);
    }
    return v;
}

template <int Mode, int RowsPerWarp>
__device__ void fused_half_gemv_m1_impl(
    const uint4* __restrict__ x_vec,
    const uint4* __restrict__ w_vec,
    const uint16_t* __restrict__ bias,
    const uint16_t* __restrict__ col_scale,
    const uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ mul_gate,
    uint16_t* __restrict__ out,
    uint64_t N,
    uint64_t K_vec,
    uint32_t act_type
) {
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t warp_global = (static_cast<uint64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const uint64_t row0 = warp_global * static_cast<uint64_t>(RowsPerWarp);
    if (row0 >= N) return;

    if constexpr (RowsPerWarp == 1) {
        const uint4* w0 = w_vec + row0 * K_vec;
        float acc0 = 0.0f;
        uint64_t k = static_cast<uint64_t>(lane);
        for (; k + 32ULL < K_vec; k += 64ULL) {
            uint4 x0 = __ldg(x_vec + k);
            uint4 wv0 = w0[k];
            uint4 x1 = __ldg(x_vec + k + 32ULL);
            uint4 wv1 = w0[k + 32ULL];
            acc0 = half_vec8_dot_acc<Mode>(x0, wv0, acc0);
            acc0 = half_vec8_dot_acc<Mode>(x1, wv1, acc0);
        }
        for (; k < K_vec; k += 32ULL) {
            acc0 = half_vec8_dot_acc<Mode>(__ldg(x_vec + k), w0[k], acc0);
        }
        acc0 = warp_sum_f32(acc0);
        if (lane == 0U) {
            if (bias != nullptr) acc0 += half_gemv_load<Mode>(bias, row0);
            if (col_scale != nullptr) acc0 *= half_gemv_load<Mode>(col_scale, row0);
            if (residual != nullptr) acc0 += half_gemv_load<Mode>(residual, row0);
            if (act_type != ACT_NONE) acc0 = apply_act_f32(acc0, act_type);
            if (mul_gate != nullptr) acc0 *= half_gemv_load<Mode>(mul_gate, row0);
            half_gemv_store<Mode>(out, row0, acc0);
        }
    } else {
        const bool has_r1 = (row0 + 1ULL < N);
        const uint4* w0 = w_vec + row0 * K_vec;
        const uint4* w1 = has_r1 ? (w0 + K_vec) : w0;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        uint64_t k = static_cast<uint64_t>(lane);
        for (; k + 32ULL < K_vec; k += 64ULL) {
            uint4 x0 = __ldg(x_vec + k);
            uint4 w00 = w0[k];
            uint4 w10 = w1[k];
            uint4 x1 = __ldg(x_vec + k + 32ULL);
            uint4 w01 = w0[k + 32ULL];
            uint4 w11 = w1[k + 32ULL];
            acc0 = half_vec8_dot_acc<Mode>(x0, w00, acc0);
            acc1 = half_vec8_dot_acc<Mode>(x0, w10, acc1);
            acc0 = half_vec8_dot_acc<Mode>(x1, w01, acc0);
            acc1 = half_vec8_dot_acc<Mode>(x1, w11, acc1);
        }
        for (; k < K_vec; k += 32ULL) {
            uint4 xv = __ldg(x_vec + k);
            acc0 = half_vec8_dot_acc<Mode>(xv, w0[k], acc0);
            acc1 = half_vec8_dot_acc<Mode>(xv, w1[k], acc1);
        }
        acc0 = warp_sum_f32(acc0);
        acc1 = warp_sum_f32(acc1);
        if (lane == 0U) {
            if (bias != nullptr) acc0 += half_gemv_load<Mode>(bias, row0);
            if (col_scale != nullptr) acc0 *= half_gemv_load<Mode>(col_scale, row0);
            if (residual != nullptr) acc0 += half_gemv_load<Mode>(residual, row0);
            if (act_type != ACT_NONE) acc0 = apply_act_f32(acc0, act_type);
            if (mul_gate != nullptr) acc0 *= half_gemv_load<Mode>(mul_gate, row0);
            half_gemv_store<Mode>(out, row0, acc0);
            if (has_r1) {
                uint64_t row1 = row0 + 1ULL;
                if (bias != nullptr) acc1 += half_gemv_load<Mode>(bias, row1);
                if (col_scale != nullptr) acc1 *= half_gemv_load<Mode>(col_scale, row1);
                if (residual != nullptr) acc1 += half_gemv_load<Mode>(residual, row1);
                if (act_type != ACT_NONE) acc1 = apply_act_f32(acc1, act_type);
                if (mul_gate != nullptr) acc1 *= half_gemv_load<Mode>(mul_gate, row1);
                half_gemv_store<Mode>(out, row1, acc1);
            }
        }
    }
}

extern "C" __global__ void fused_half_gemv_m1_r1_f16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemv_m1_impl<1, 1>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, N, K_vec, act_type);
}

extern "C" __global__ void fused_half_gemv_m1_r1_bf16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemv_m1_impl<2, 1>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, N, K_vec, act_type);
}

extern "C" __global__ void fused_half_gemv_m1_r2_f16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemv_m1_impl<1, 2>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, N, K_vec, act_type);
}

extern "C" __global__ void fused_half_gemv_m1_r2_bf16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemv_m1_impl<2, 2>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, N, K_vec, act_type);
}

// 4-warp (128-thread) cooperative K-split M=1 GEMV for medium/small N with wide K
// (e.g. down_proj N=1536 K=12288, o_proj N=1536 K=2048..4096, ple_gate N=256 K=1536):
// all 4 warps stride across K_vec together (128 threads * 8 elems = 1024 elems/iter),
// multiplying active warp occupancy by 4x on wide-K matrices and saturating HBM bandwidth.
template <int Mode, int RowsPerCTA>
__device__ void fused_half_gemv_m1_k4_impl(
    const uint4* __restrict__ x_vec,
    const uint4* __restrict__ w_vec,
    const uint16_t* __restrict__ bias,
    const uint16_t* __restrict__ col_scale,
    const uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ mul_gate,
    uint16_t* __restrict__ out,
    uint64_t N,
    uint64_t K_vec,
    uint32_t act_type
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31U;
    const uint32_t warp_id = tid >> 5;
    const uint64_t row0 = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(RowsPerCTA);
    if (row0 >= N) return;

    __shared__ float s_part[RowsPerCTA][4];

    if constexpr (RowsPerCTA == 1) {
        const uint4* w0 = w_vec + row0 * K_vec;
        float acc0 = 0.0f;
        uint64_t k = static_cast<uint64_t>(tid);
        for (; k + 128ULL < K_vec; k += 256ULL) {
            uint4 x0 = __ldg(x_vec + k);
            uint4 wv0 = w0[k];
            uint4 x1 = __ldg(x_vec + k + 128ULL);
            uint4 wv1 = w0[k + 128ULL];
            acc0 = half_vec8_dot_acc<Mode>(x0, wv0, acc0);
            acc0 = half_vec8_dot_acc<Mode>(x1, wv1, acc0);
        }
        for (; k < K_vec; k += 128ULL) {
            acc0 = half_vec8_dot_acc<Mode>(__ldg(x_vec + k), w0[k], acc0);
        }
        acc0 = warp_sum_f32(acc0);
        if (lane == 0U) s_part[0][warp_id] = acc0;
        __syncthreads();
        if (tid == 0U) {
            float v = s_part[0][0] + s_part[0][1] + s_part[0][2] + s_part[0][3];
            if (bias != nullptr) v += half_gemv_load<Mode>(bias, row0);
            if (col_scale != nullptr) v *= half_gemv_load<Mode>(col_scale, row0);
            if (residual != nullptr) v += half_gemv_load<Mode>(residual, row0);
            if (act_type != ACT_NONE) v = apply_act_f32(v, act_type);
            if (mul_gate != nullptr) v *= half_gemv_load<Mode>(mul_gate, row0);
            half_gemv_store<Mode>(out, row0, v);
        }
    } else {
        const bool has_r1 = (row0 + 1ULL < N);
        const uint4* w0 = w_vec + row0 * K_vec;
        const uint4* w1 = has_r1 ? (w0 + K_vec) : w0;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint64_t k = static_cast<uint64_t>(tid); k < K_vec; k += 128ULL) {
            uint4 xv = __ldg(x_vec + k);
            uint4 wv0 = w0[k];
            uint4 wv1 = w1[k];
            acc0 = half_vec8_dot_acc<Mode>(xv, wv0, acc0);
            acc1 = half_vec8_dot_acc<Mode>(xv, wv1, acc1);
        }
        acc0 = warp_sum_f32(acc0);
        acc1 = warp_sum_f32(acc1);
        if (lane == 0U) {
            s_part[0][warp_id] = acc0;
            s_part[1][warp_id] = acc1;
        }
        __syncthreads();
        if (tid < 2U) {
            uint64_t r = row0 + static_cast<uint64_t>(tid);
            if (r < N) {
                float v = s_part[tid][0] + s_part[tid][1] + s_part[tid][2] + s_part[tid][3];
                if (bias != nullptr) v += half_gemv_load<Mode>(bias, r);
                if (col_scale != nullptr) v *= half_gemv_load<Mode>(col_scale, r);
                if (residual != nullptr) v += half_gemv_load<Mode>(residual, r);
                if (act_type != ACT_NONE) v = apply_act_f32(v, act_type);
                if (mul_gate != nullptr) v *= half_gemv_load<Mode>(mul_gate, r);
                half_gemv_store<Mode>(out, r, v);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_half_gemv_m1_k4_r1_f16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemv_m1_k4_impl<1, 1>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, N, K_vec, act_type);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_half_gemv_m1_k4_r1_bf16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemv_m1_k4_impl<2, 1>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, N, K_vec, act_type);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_half_gemv_m1_k4_r2_f16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemv_m1_k4_impl<1, 2>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, N, K_vec, act_type);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_half_gemv_m1_k4_r2_bf16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemv_m1_k4_impl<2, 2>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, N, K_vec, act_type);
}

// General NumWarps-per-CTA (NumWarps = 2 or 8) cooperative K-split M=1 GEMV (1 row/CTA),
// 2x K-unrolled: k2 (64 threads) eliminates tail waste on K=1536 (K_vec=192=3*64),
// while k8 (256 threads) hits 100% SM warp occupancy on wide-K down_proj/o_proj.
template <int Mode, int NumWarps>
__device__ void fused_half_gemv_m1_kn_r1_impl(
    const uint4* __restrict__ x_vec,
    const uint4* __restrict__ w_vec,
    const uint16_t* __restrict__ bias,
    const uint16_t* __restrict__ col_scale,
    const uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ mul_gate,
    uint16_t* __restrict__ out,
    uint64_t N,
    uint64_t K_vec,
    uint32_t act_type
) {
    constexpr uint64_t Stride = static_cast<uint64_t>(NumWarps * 32);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31U;
    const uint32_t warp_id = tid >> 5;
    const uint64_t row0 = static_cast<uint64_t>(blockIdx.x);
    if (row0 >= N) return;

    __shared__ float s_part[NumWarps];

    const uint4* w0 = w_vec + row0 * K_vec;
    float acc0 = 0.0f;
    uint64_t k = static_cast<uint64_t>(tid);
    for (; k + Stride < K_vec; k += 2ULL * Stride) {
        uint4 x0 = __ldg(x_vec + k);
        uint4 wv0 = w0[k];
        uint4 x1 = __ldg(x_vec + k + Stride);
        uint4 wv1 = w0[k + Stride];
        acc0 = half_vec8_dot_acc<Mode>(x0, wv0, acc0);
        acc0 = half_vec8_dot_acc<Mode>(x1, wv1, acc0);
    }
    for (; k < K_vec; k += Stride) {
        acc0 = half_vec8_dot_acc<Mode>(__ldg(x_vec + k), w0[k], acc0);
    }
    acc0 = warp_sum_f32(acc0);
    if (lane == 0U) s_part[warp_id] = acc0;
    __syncthreads();
    if (tid == 0U) {
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < NumWarps; ++w) v += s_part[w];
        if (bias != nullptr) v += half_gemv_load<Mode>(bias, row0);
        if (col_scale != nullptr) v *= half_gemv_load<Mode>(col_scale, row0);
        if (residual != nullptr) v += half_gemv_load<Mode>(residual, row0);
        if (act_type != ACT_NONE) v = apply_act_f32(v, act_type);
        if (mul_gate != nullptr) v *= half_gemv_load<Mode>(mul_gate, row0);
        half_gemv_store<Mode>(out, row0, v);
    }
}

extern "C" __global__ __launch_bounds__(64, 8) void fused_half_gemv_m1_k2_r1_f16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemv_m1_kn_r1_impl<1, 2>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, N, K_vec, act_type);
}

extern "C" __global__ __launch_bounds__(64, 8) void fused_half_gemv_m1_k2_r1_bf16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemv_m1_kn_r1_impl<2, 2>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, N, K_vec, act_type);
}

extern "C" __global__ __launch_bounds__(256, 2) void fused_half_gemv_m1_k8_r1_f16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemv_m1_kn_r1_impl<1, 8>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, N, K_vec, act_type);
}

extern "C" __global__ __launch_bounds__(256, 2) void fused_half_gemv_m1_k8_r1_bf16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemv_m1_kn_r1_impl<2, 8>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, N, K_vec, act_type);
}

// Single-kernel M=1 fused Gated GEMV (1 output row/warp = 2 weight rows/warp, 2x K-unrolled):
// accepts separate wg_vec and wu_vec pointers for zero-copy VRAM operation.
template <int Mode>
__device__ void fused_half_gemv_m1_gated_r1_impl(
    const uint4* __restrict__ x_vec,
    const uint4* __restrict__ wg_vec,
    const uint4* __restrict__ wu_vec,
    uint16_t* __restrict__ out,
    uint64_t half_dim,
    uint64_t K_vec,
    uint32_t act_type
) {
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t row0 = (static_cast<uint64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (row0 >= half_dim) return;

    const uint4* wg0 = wg_vec + row0 * K_vec;
    const uint4* wu0 = wu_vec + row0 * K_vec;

    float ag0 = 0.0f, au0 = 0.0f;
    uint64_t k = static_cast<uint64_t>(lane);
    for (; k + 32ULL < K_vec; k += 64ULL) {
        uint4 x0 = __ldg(x_vec + k);
        uint4 g0 = wg0[k];
        uint4 u0 = wu0[k];
        uint4 x1 = __ldg(x_vec + k + 32ULL);
        uint4 g1 = wg0[k + 32ULL];
        uint4 u1 = wu0[k + 32ULL];
        ag0 = half_vec8_dot_acc<Mode>(x0, g0, ag0);
        au0 = half_vec8_dot_acc<Mode>(x0, u0, au0);
        ag0 = half_vec8_dot_acc<Mode>(x1, g1, ag0);
        au0 = half_vec8_dot_acc<Mode>(x1, u1, au0);
    }
    for (; k < K_vec; k += 32ULL) {
        uint4 xv = __ldg(x_vec + k);
        ag0 = half_vec8_dot_acc<Mode>(xv, wg0[k], ag0);
        au0 = half_vec8_dot_acc<Mode>(xv, wu0[k], au0);
    }
    ag0 = warp_sum_f32(ag0);
    au0 = warp_sum_f32(au0);
    if (lane == 0U) {
        half_gemv_store<Mode>(out, row0, apply_act_f32(ag0, act_type) * au0);
    }
}

extern "C" __global__ void fused_half_gemv_m1_gated_r1_f16(
    const uint4* x_vec, const uint4* wg_vec, const uint4* wu_vec, uint16_t* out,
    uint64_t half_dim, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemv_m1_gated_r1_impl<1>(x_vec, wg_vec, wu_vec, out, half_dim, K_vec, act_type);
}

extern "C" __global__ void fused_half_gemv_m1_gated_r1_bf16(
    const uint4* x_vec, const uint4* wg_vec, const uint4* wu_vec, uint16_t* out,
    uint64_t half_dim, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemv_m1_gated_r1_impl<2>(x_vec, wg_vec, wu_vec, out, half_dim, K_vec, act_type);
}

// Single-kernel M=1 fused Gated GEMV: computes act(x @ W_gate[row]) * (x @ W_up[row])
// for 2 output rows per warp (4 weight rows sharing 1 x load) with zero intermediate buffer
// and separate wg_vec/wu_vec pointers for zero-copy VRAM operation.
template <int Mode>
__device__ void fused_half_gemv_m1_gated_impl(
    const uint4* __restrict__ x_vec,
    const uint4* __restrict__ wg_vec,
    const uint4* __restrict__ wu_vec,
    uint16_t* __restrict__ out,
    uint64_t half_dim,
    uint64_t K_vec,
    uint32_t act_type
) {
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t warp_global = (static_cast<uint64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const uint64_t row0 = warp_global * 2ULL;
    if (row0 >= half_dim) return;
    const bool has_r1 = (row0 + 1ULL < half_dim);

    const uint4* wg0 = wg_vec + row0 * K_vec;
    const uint4* wu0 = wu_vec + row0 * K_vec;
    const uint4* wg1 = has_r1 ? (wg0 + K_vec) : wg0;
    const uint4* wu1 = has_r1 ? (wu0 + K_vec) : wu0;

    float ag0 = 0.0f, au0 = 0.0f;
    float ag1 = 0.0f, au1 = 0.0f;
    for (uint64_t k = static_cast<uint64_t>(lane); k < K_vec; k += 32ULL) {
        uint4 xv = __ldg(x_vec + k);
        uint4 g0 = wg0[k];
        uint4 u0 = wu0[k];
        uint4 g1 = wg1[k];
        uint4 u1 = wu1[k];
        ag0 = half_vec8_dot_acc<Mode>(xv, g0, ag0);
        au0 = half_vec8_dot_acc<Mode>(xv, u0, au0);
        ag1 = half_vec8_dot_acc<Mode>(xv, g1, ag1);
        au1 = half_vec8_dot_acc<Mode>(xv, u1, au1);
    }
    ag0 = warp_sum_f32(ag0);
    au0 = warp_sum_f32(au0);
    ag1 = warp_sum_f32(ag1);
    au1 = warp_sum_f32(au1);
    if (lane == 0U) {
        half_gemv_store<Mode>(out, row0, apply_act_f32(ag0, act_type) * au0);
        if (has_r1) {
            half_gemv_store<Mode>(out, row0 + 1ULL, apply_act_f32(ag1, act_type) * au1);
        }
    }
}

extern "C" __global__ void fused_half_gemv_m1_gated_f16(
    const uint4* x_vec, const uint4* wg_vec, const uint4* wu_vec, uint16_t* out,
    uint64_t half_dim, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemv_m1_gated_impl<1>(x_vec, wg_vec, wu_vec, out, half_dim, K_vec, act_type);
}

extern "C" __global__ void fused_half_gemv_m1_gated_bf16(
    const uint4* x_vec, const uint4* wg_vec, const uint4* wu_vec, uint16_t* out,
    uint64_t half_dim, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemv_m1_gated_impl<2>(x_vec, wg_vec, wu_vec, out, half_dim, K_vec, act_type);
}

// Single-kernel M=1 zero-copy Multi-Output GEMV: reads per-member weights from mo.w_ptrs[m]
// and writes directly to up to 6 member outputs (e.g. Q+K+V or GDP v+k+q+z+b+a) with zero merged weight copy.
__device__ __forceinline__ void half_gemv_lookup_member(
    const FusedHalfMultiOut& mo, uint64_t row, uint32_t& m_out, uint64_t& local_row_out
) {
    m_out = 0U;
    local_row_out = 0ULL;
    #pragma unroll
    for (uint32_t m = 0U; m < 6U; ++m) {
        if (m >= mo.count) break;
        if (row >= mo.offsets[m] && row < mo.offsets[m] + mo.dims[m]) {
            m_out = m;
            local_row_out = row - mo.offsets[m];
            return;
        }
    }
}

template <int Mode>
__device__ __forceinline__ void half_gemv_store_member(
    const FusedHalfMultiOut& mo, uint32_t m, uint64_t local_row, float val
) {
    if (mo.has_bias && mo.bias_ptrs[m] != 0ULL) {
        val += half_gemv_load<Mode>(reinterpret_cast<const uint16_t*>(mo.bias_ptrs[m]), local_row);
    }
    half_gemv_store<Mode>(reinterpret_cast<uint16_t*>(mo.out_ptrs[m]), local_row, val);
}

template <int Mode>
__device__ void fused_half_gemv_m1_multi_impl(
    const uint4* __restrict__ x_vec,
    FusedHalfMultiOut mo,
    uint64_t total_out,
    uint64_t K_vec
) {
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t warp_global = (static_cast<uint64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const uint64_t row0 = warp_global * 2ULL;
    if (row0 >= total_out) return;
    const bool has_r1 = (row0 + 1ULL < total_out);

    uint32_t m0 = 0U, m1 = 0U;
    uint64_t lr0 = 0ULL, lr1 = 0ULL;
    half_gemv_lookup_member(mo, row0, m0, lr0);
    const uint4* w0 = reinterpret_cast<const uint4*>(mo.w_ptrs[m0]) + lr0 * K_vec;
    const uint4* w1 = w0;
    if (has_r1) {
        half_gemv_lookup_member(mo, row0 + 1ULL, m1, lr1);
        w1 = reinterpret_cast<const uint4*>(mo.w_ptrs[m1]) + lr1 * K_vec;
    }
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint64_t k = static_cast<uint64_t>(lane); k < K_vec; k += 32ULL) {
        uint4 xv = __ldg(x_vec + k);
        uint4 wv0 = w0[k];
        uint4 wv1 = w1[k];
        acc0 = half_vec8_dot_acc<Mode>(xv, wv0, acc0);
        acc1 = half_vec8_dot_acc<Mode>(xv, wv1, acc1);
    }
    acc0 = warp_sum_f32(acc0);
    acc1 = warp_sum_f32(acc1);
    if (lane == 0U) {
        half_gemv_store_member<Mode>(mo, m0, lr0, acc0);
        if (has_r1) {
            half_gemv_store_member<Mode>(mo, m1, lr1, acc1);
        }
    }
}

extern "C" __global__ void fused_half_gemv_m1_multi_f16(
    const uint4* x_vec, FusedHalfMultiOut mo,
    uint64_t total_out, uint64_t K_vec
) {
    fused_half_gemv_m1_multi_impl<1>(x_vec, mo, total_out, K_vec);
}

extern "C" __global__ void fused_half_gemv_m1_multi_bf16(
    const uint4* x_vec, FusedHalfMultiOut mo,
    uint64_t total_out, uint64_t K_vec
) {
    fused_half_gemv_m1_multi_impl<2>(x_vec, mo, total_out, K_vec);
}

// 2-warp (64-thread) cooperative K-split zero-copy M=1 Multi-Output GEMV (1 row/CTA, 2x K-unrolled):
// quadruples SM warp occupancy on medium QKV total_out (e.g. 2560..5120) with zero tail waste
// on K=1536 (K_vec=192=3*64) and zero merged weight copy.
template <int Mode>
__device__ void fused_half_gemv_m1_multi_k2_impl(
    const uint4* __restrict__ x_vec,
    FusedHalfMultiOut mo,
    uint64_t total_out,
    uint64_t K_vec
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31U;
    const uint32_t warp_id = tid >> 5;
    const uint64_t row0 = static_cast<uint64_t>(blockIdx.x);
    if (row0 >= total_out) return;

    uint32_t m0 = 0U;
    uint64_t lr0 = 0ULL;
    half_gemv_lookup_member(mo, row0, m0, lr0);

    __shared__ float s_part[2];
    const uint4* w0 = reinterpret_cast<const uint4*>(mo.w_ptrs[m0]) + lr0 * K_vec;
    float acc0 = 0.0f;
    uint64_t k = static_cast<uint64_t>(tid);
    for (; k + 64ULL < K_vec; k += 128ULL) {
        uint4 x0 = __ldg(x_vec + k);
        uint4 wv0 = w0[k];
        uint4 x1 = __ldg(x_vec + k + 64ULL);
        uint4 wv1 = w0[k + 64ULL];
        acc0 = half_vec8_dot_acc<Mode>(x0, wv0, acc0);
        acc0 = half_vec8_dot_acc<Mode>(x1, wv1, acc0);
    }
    for (; k < K_vec; k += 64ULL) {
        acc0 = half_vec8_dot_acc<Mode>(__ldg(x_vec + k), w0[k], acc0);
    }
    acc0 = warp_sum_f32(acc0);
    if (lane == 0U) s_part[warp_id] = acc0;
    __syncthreads();
    if (tid == 0U) {
        half_gemv_store_member<Mode>(mo, m0, lr0, s_part[0] + s_part[1]);
    }
}

extern "C" __global__ __launch_bounds__(64, 8) void fused_half_gemv_m1_multi_k2_f16(
    const uint4* x_vec, FusedHalfMultiOut mo,
    uint64_t total_out, uint64_t K_vec
) {
    fused_half_gemv_m1_multi_k2_impl<1>(x_vec, mo, total_out, K_vec);
}

extern "C" __global__ __launch_bounds__(64, 8) void fused_half_gemv_m1_multi_k2_bf16(
    const uint4* x_vec, FusedHalfMultiOut mo,
    uint64_t total_out, uint64_t K_vec
) {
    fused_half_gemv_m1_multi_k2_impl<2>(x_vec, mo, total_out, K_vec);
}

// ============================================================================
// Pure-PTX 128-bit Small-Batch (M = 2..8) Half/BF16 GEMM & Zero-Copy Multi-Dense
// ============================================================================
// Memory-bandwidth-bound speculative verification / catchup (M=2..8) kernels:
// stream weights W[N, K] ONCE via 128-bit uint4 loads while multiplying against all M
// L1-cached input rows in registers, fusing bias + col_scale + residual + activation +
// mul_gate in-register and collapsing up to 6 zero-copy MultiDense siblings into 1 launch.

template <int Mode, int NumWarps>
__device__ void fused_half_gemm_small_m_kn_impl(
    const uint4* __restrict__ x_vec,
    const uint4* __restrict__ w_vec,
    const uint16_t* __restrict__ bias,
    const uint16_t* __restrict__ col_scale,
    const uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ mul_gate,
    uint16_t* __restrict__ out,
    uint64_t M,
    uint64_t N,
    uint64_t K_vec,
    uint32_t act_type
) {
    constexpr uint64_t Stride = static_cast<uint64_t>(NumWarps * 32);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31U;
    const uint32_t warp_id = tid >> 5;
    const uint64_t row0 = static_cast<uint64_t>(blockIdx.x);
    if (row0 >= N) return;

    __shared__ float s_part[NumWarps][8];
    const uint4* w0 = w_vec + row0 * K_vec;

    if (M == 4ULL) {
        const uint4* x0 = x_vec;
        const uint4* x1 = x_vec + K_vec;
        const uint4* x2 = x_vec + 2ULL * K_vec;
        const uint4* x3 = x_vec + 3ULL * K_vec;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint64_t k = static_cast<uint64_t>(tid);
        for (; k + Stride < K_vec; k += 2ULL * Stride) {
            uint4 wv0 = w0[k];
            uint4 wv1 = w0[k + Stride];
            a0 = half_vec8_dot_acc<Mode>(__ldg(x0 + k), wv0, a0);
            a1 = half_vec8_dot_acc<Mode>(__ldg(x1 + k), wv0, a1);
            a2 = half_vec8_dot_acc<Mode>(__ldg(x2 + k), wv0, a2);
            a3 = half_vec8_dot_acc<Mode>(__ldg(x3 + k), wv0, a3);
            a0 = half_vec8_dot_acc<Mode>(__ldg(x0 + k + Stride), wv1, a0);
            a1 = half_vec8_dot_acc<Mode>(__ldg(x1 + k + Stride), wv1, a1);
            a2 = half_vec8_dot_acc<Mode>(__ldg(x2 + k + Stride), wv1, a2);
            a3 = half_vec8_dot_acc<Mode>(__ldg(x3 + k + Stride), wv1, a3);
        }
        for (; k < K_vec; k += Stride) {
            uint4 wv = w0[k];
            a0 = half_vec8_dot_acc<Mode>(__ldg(x0 + k), wv, a0);
            a1 = half_vec8_dot_acc<Mode>(__ldg(x1 + k), wv, a1);
            a2 = half_vec8_dot_acc<Mode>(__ldg(x2 + k), wv, a2);
            a3 = half_vec8_dot_acc<Mode>(__ldg(x3 + k), wv, a3);
        }
        a0 = warp_sum_f32(a0);
        a1 = warp_sum_f32(a1);
        a2 = warp_sum_f32(a2);
        a3 = warp_sum_f32(a3);
        if (lane == 0U) {
            s_part[warp_id][0] = a0;
            s_part[warp_id][1] = a1;
            s_part[warp_id][2] = a2;
            s_part[warp_id][3] = a3;
        }
    } else if (M == 2ULL) {
        const uint4* x0 = x_vec;
        const uint4* x1 = x_vec + K_vec;
        float a0 = 0.0f, a1 = 0.0f;
        uint64_t k = static_cast<uint64_t>(tid);
        for (; k + Stride < K_vec; k += 2ULL * Stride) {
            uint4 wv0 = w0[k];
            uint4 wv1 = w0[k + Stride];
            a0 = half_vec8_dot_acc<Mode>(__ldg(x0 + k), wv0, a0);
            a1 = half_vec8_dot_acc<Mode>(__ldg(x1 + k), wv0, a1);
            a0 = half_vec8_dot_acc<Mode>(__ldg(x0 + k + Stride), wv1, a0);
            a1 = half_vec8_dot_acc<Mode>(__ldg(x1 + k + Stride), wv1, a1);
        }
        for (; k < K_vec; k += Stride) {
            uint4 wv = w0[k];
            a0 = half_vec8_dot_acc<Mode>(__ldg(x0 + k), wv, a0);
            a1 = half_vec8_dot_acc<Mode>(__ldg(x1 + k), wv, a1);
        }
        a0 = warp_sum_f32(a0);
        a1 = warp_sum_f32(a1);
        if (lane == 0U) {
            s_part[warp_id][0] = a0;
            s_part[warp_id][1] = a1;
        }
    } else {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint64_t k = static_cast<uint64_t>(tid); k < K_vec; k += Stride) {
            uint4 wv = w0[k];
            for (uint64_t m = 0ULL; m < M; ++m) {
                acc[m] = half_vec8_dot_acc<Mode>(__ldg(x_vec + m * K_vec + k), wv, acc[m]);
            }
        }
        for (uint64_t m = 0ULL; m < M; ++m) {
            float s = warp_sum_f32(acc[m]);
            if (lane == 0U) s_part[warp_id][m] = s;
        }
    }

    __syncthreads();
    if (tid < static_cast<uint32_t>(M)) {
        const uint64_t m = static_cast<uint64_t>(tid);
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < NumWarps; ++w) v += s_part[w][m];
        const uint64_t out_idx = m * N + row0;
        if (bias != nullptr) v += half_gemv_load<Mode>(bias, row0);
        if (col_scale != nullptr) v *= half_gemv_load<Mode>(col_scale, row0);
        if (residual != nullptr) v += half_gemv_load<Mode>(residual, out_idx);
        if (act_type != ACT_NONE) v = apply_act_f32(v, act_type);
        if (mul_gate != nullptr) v *= half_gemv_load<Mode>(mul_gate, out_idx);
        half_gemv_store<Mode>(out, out_idx, v);
    }
}

extern "C" __global__ __launch_bounds__(64, 8) void fused_half_gemm_small_m_k2_f16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t M, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemm_small_m_kn_impl<1, 2>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, M, N, K_vec, act_type);
}

extern "C" __global__ __launch_bounds__(64, 8) void fused_half_gemm_small_m_k2_bf16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t M, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemm_small_m_kn_impl<2, 2>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, M, N, K_vec, act_type);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_half_gemm_small_m_k4_f16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t M, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemm_small_m_kn_impl<1, 4>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, M, N, K_vec, act_type);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_half_gemm_small_m_k4_bf16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t M, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemm_small_m_kn_impl<2, 4>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, M, N, K_vec, act_type);
}

extern "C" __global__ __launch_bounds__(256, 2) void fused_half_gemm_small_m_k8_f16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t M, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemm_small_m_kn_impl<1, 8>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, M, N, K_vec, act_type);
}

extern "C" __global__ __launch_bounds__(256, 2) void fused_half_gemm_small_m_k8_bf16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t M, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemm_small_m_kn_impl<2, 8>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, M, N, K_vec, act_type);
}

// 1-warp-per-row zero-SMEM small-M GEMM for short-K projections (e.g. Adapter up K=256, K_vec=32).
template <int Mode>
__device__ void fused_half_gemm_small_m_r1_impl(
    const uint4* __restrict__ x_vec,
    const uint4* __restrict__ w_vec,
    const uint16_t* __restrict__ bias,
    const uint16_t* __restrict__ col_scale,
    const uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ mul_gate,
    uint16_t* __restrict__ out,
    uint64_t M,
    uint64_t N,
    uint64_t K_vec,
    uint32_t act_type
) {
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t row0 = (static_cast<uint64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (row0 >= N) return;
    const uint4* w0 = w_vec + row0 * K_vec;

    float v_mine = 0.0f;
    if (M == 4ULL) {
        const uint4* x0 = x_vec;
        const uint4* x1 = x_vec + K_vec;
        const uint4* x2 = x_vec + 2ULL * K_vec;
        const uint4* x3 = x_vec + 3ULL * K_vec;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint64_t k = static_cast<uint64_t>(lane); k < K_vec; k += 32ULL) {
            uint4 wv = w0[k];
            a0 = half_vec8_dot_acc<Mode>(__ldg(x0 + k), wv, a0);
            a1 = half_vec8_dot_acc<Mode>(__ldg(x1 + k), wv, a1);
            a2 = half_vec8_dot_acc<Mode>(__ldg(x2 + k), wv, a2);
            a3 = half_vec8_dot_acc<Mode>(__ldg(x3 + k), wv, a3);
        }
        a0 = warp_sum_f32(a0);
        a1 = warp_sum_f32(a1);
        a2 = warp_sum_f32(a2);
        a3 = warp_sum_f32(a3);
        if (lane == 0U) v_mine = a0;
        else if (lane == 1U) v_mine = a1;
        else if (lane == 2U) v_mine = a2;
        else if (lane == 3U) v_mine = a3;
    } else if (M == 2ULL) {
        const uint4* x0 = x_vec;
        const uint4* x1 = x_vec + K_vec;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint64_t k = static_cast<uint64_t>(lane); k < K_vec; k += 32ULL) {
            uint4 wv = w0[k];
            a0 = half_vec8_dot_acc<Mode>(__ldg(x0 + k), wv, a0);
            a1 = half_vec8_dot_acc<Mode>(__ldg(x1 + k), wv, a1);
        }
        a0 = warp_sum_f32(a0);
        a1 = warp_sum_f32(a1);
        if (lane == 0U) v_mine = a0;
        else if (lane == 1U) v_mine = a1;
    } else {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint64_t k = static_cast<uint64_t>(lane); k < K_vec; k += 32ULL) {
            uint4 wv = w0[k];
            for (uint64_t m = 0ULL; m < M; ++m) {
                acc[m] = half_vec8_dot_acc<Mode>(__ldg(x_vec + m * K_vec + k), wv, acc[m]);
            }
        }
        for (uint64_t m = 0ULL; m < M; ++m) {
            float s = warp_sum_f32(acc[m]);
            if (lane == static_cast<uint32_t>(m)) v_mine = s;
        }
    }

    if (lane < static_cast<uint32_t>(M)) {
        const uint64_t m = static_cast<uint64_t>(lane);
        const uint64_t out_idx = m * N + row0;
        float v = v_mine;
        if (bias != nullptr) v += half_gemv_load<Mode>(bias, row0);
        if (col_scale != nullptr) v *= half_gemv_load<Mode>(col_scale, row0);
        if (residual != nullptr) v += half_gemv_load<Mode>(residual, out_idx);
        if (act_type != ACT_NONE) v = apply_act_f32(v, act_type);
        if (mul_gate != nullptr) v *= half_gemv_load<Mode>(mul_gate, out_idx);
        half_gemv_store<Mode>(out, out_idx, v);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_half_gemm_small_m_r1_f16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t M, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemm_small_m_r1_impl<1>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, M, N, K_vec, act_type);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_half_gemm_small_m_r1_bf16(
    const uint4* x_vec, const uint4* w_vec,
    const uint16_t* bias, const uint16_t* col_scale, const uint16_t* residual, const uint16_t* mul_gate,
    uint16_t* out, uint64_t M, uint64_t N, uint64_t K_vec, uint32_t act_type
) {
    fused_half_gemm_small_m_r1_impl<2>(x_vec, w_vec, bias, col_scale, residual, mul_gate, out, M, N, K_vec, act_type);
}

// Single-kernel zero-copy M=2..8 Multi-Output Half/BF16 GEMM (2 warps = 64 threads, 1 row/CTA):
// collapses up to 6 sibling projections (e.g. GDP v+k+q+z+b+a or Q+K+V) into 1 launch at peak HBM bandwidth.
template <int Mode>
__device__ void fused_half_gemm_small_m_multi_k2_impl(
    const uint4* __restrict__ x_vec,
    FusedHalfMultiOut mo,
    uint64_t M,
    uint64_t total_out,
    uint64_t K_vec
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31U;
    const uint32_t warp_id = tid >> 5;
    const uint64_t row0 = static_cast<uint64_t>(blockIdx.x);
    if (row0 >= total_out) return;

    uint32_t m0 = 0U;
    uint64_t lr0 = 0ULL;
    half_gemv_lookup_member(mo, row0, m0, lr0);

    __shared__ float s_part[2][8];
    const uint4* w0 = reinterpret_cast<const uint4*>(mo.w_ptrs[m0]) + lr0 * K_vec;

    if (M == 4ULL) {
        const uint4* x0 = x_vec;
        const uint4* x1 = x_vec + K_vec;
        const uint4* x2 = x_vec + 2ULL * K_vec;
        const uint4* x3 = x_vec + 3ULL * K_vec;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint64_t k = static_cast<uint64_t>(tid);
        for (; k + 64ULL < K_vec; k += 128ULL) {
            uint4 wv0 = w0[k];
            uint4 wv1 = w0[k + 64ULL];
            a0 = half_vec8_dot_acc<Mode>(__ldg(x0 + k), wv0, a0);
            a1 = half_vec8_dot_acc<Mode>(__ldg(x1 + k), wv0, a1);
            a2 = half_vec8_dot_acc<Mode>(__ldg(x2 + k), wv0, a2);
            a3 = half_vec8_dot_acc<Mode>(__ldg(x3 + k), wv0, a3);
            a0 = half_vec8_dot_acc<Mode>(__ldg(x0 + k + 64ULL), wv1, a0);
            a1 = half_vec8_dot_acc<Mode>(__ldg(x1 + k + 64ULL), wv1, a1);
            a2 = half_vec8_dot_acc<Mode>(__ldg(x2 + k + 64ULL), wv1, a2);
            a3 = half_vec8_dot_acc<Mode>(__ldg(x3 + k + 64ULL), wv1, a3);
        }
        for (; k < K_vec; k += 64ULL) {
            uint4 wv = w0[k];
            a0 = half_vec8_dot_acc<Mode>(__ldg(x0 + k), wv, a0);
            a1 = half_vec8_dot_acc<Mode>(__ldg(x1 + k), wv, a1);
            a2 = half_vec8_dot_acc<Mode>(__ldg(x2 + k), wv, a2);
            a3 = half_vec8_dot_acc<Mode>(__ldg(x3 + k), wv, a3);
        }
        a0 = warp_sum_f32(a0);
        a1 = warp_sum_f32(a1);
        a2 = warp_sum_f32(a2);
        a3 = warp_sum_f32(a3);
        if (lane == 0U) {
            s_part[warp_id][0] = a0;
            s_part[warp_id][1] = a1;
            s_part[warp_id][2] = a2;
            s_part[warp_id][3] = a3;
        }
    } else if (M == 2ULL) {
        const uint4* x0 = x_vec;
        const uint4* x1 = x_vec + K_vec;
        float a0 = 0.0f, a1 = 0.0f;
        uint64_t k = static_cast<uint64_t>(tid);
        for (; k + 64ULL < K_vec; k += 128ULL) {
            uint4 wv0 = w0[k];
            uint4 wv1 = w0[k + 64ULL];
            a0 = half_vec8_dot_acc<Mode>(__ldg(x0 + k), wv0, a0);
            a1 = half_vec8_dot_acc<Mode>(__ldg(x1 + k), wv0, a1);
            a0 = half_vec8_dot_acc<Mode>(__ldg(x0 + k + 64ULL), wv1, a0);
            a1 = half_vec8_dot_acc<Mode>(__ldg(x1 + k + 64ULL), wv1, a1);
        }
        for (; k < K_vec; k += 64ULL) {
            uint4 wv = w0[k];
            a0 = half_vec8_dot_acc<Mode>(__ldg(x0 + k), wv, a0);
            a1 = half_vec8_dot_acc<Mode>(__ldg(x1 + k), wv, a1);
        }
        a0 = warp_sum_f32(a0);
        a1 = warp_sum_f32(a1);
        if (lane == 0U) {
            s_part[warp_id][0] = a0;
            s_part[warp_id][1] = a1;
        }
    } else {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint64_t k = static_cast<uint64_t>(tid); k < K_vec; k += 64ULL) {
            uint4 wv = w0[k];
            for (uint64_t r = 0ULL; r < M; ++r) {
                acc[r] = half_vec8_dot_acc<Mode>(__ldg(x_vec + r * K_vec + k), wv, acc[r]);
            }
        }
        for (uint64_t r = 0ULL; r < M; ++r) {
            float s = warp_sum_f32(acc[r]);
            if (lane == 0U) s_part[warp_id][r] = s;
        }
    }

    __syncthreads();
    if (tid < static_cast<uint32_t>(M)) {
        const uint64_t r = static_cast<uint64_t>(tid);
        float val = s_part[0][r] + s_part[1][r];
        if (mo.has_bias && mo.bias_ptrs[m0] != 0ULL) {
            val += half_gemv_load<Mode>(reinterpret_cast<const uint16_t*>(mo.bias_ptrs[m0]), lr0);
        }
        half_gemv_store<Mode>(reinterpret_cast<uint16_t*>(mo.out_ptrs[m0]), r * mo.dims[m0] + lr0, val);
    }
}

extern "C" __global__ __launch_bounds__(64, 8) void fused_half_gemm_small_m_multi_k2_f16(
    const uint4* x_vec, FusedHalfMultiOut mo,
    uint64_t M, uint64_t total_out, uint64_t K_vec
) {
    fused_half_gemm_small_m_multi_k2_impl<1>(x_vec, mo, M, total_out, K_vec);
}

extern "C" __global__ __launch_bounds__(64, 8) void fused_half_gemm_small_m_multi_k2_bf16(
    const uint4* x_vec, FusedHalfMultiOut mo,
    uint64_t M, uint64_t total_out, uint64_t K_vec
) {
    fused_half_gemm_small_m_multi_k2_impl<2>(x_vec, mo, M, total_out, K_vec);
}
