// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Shared convolution epilogue descriptor and scalar activation/clamp helpers for
// kernels/gomlx/conv_pool_bn.cu and kernels/gomlx/fused.cu.

#pragma once

#include "common.cuh"

#define CONV_EP_BIAS  1U
#define CONV_EP_RES   2U
#define CONV_EP_CLAMP 4U

// Matches ptx.ConvEpilogueSpec in internal/ptx/conv_specs.go (16 bytes, 8-byte aligned).
struct ConvEpilogueSpec {
    double act_param;
    uint32_t flags;
    uint32_t act;
};

__device__ __forceinline__ float conv_ep_fast_tanhf(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float conv_ep_apply_act_f32(float x, uint32_t act, float param) {
    switch (act) {
        case 0U: // None
            return x;
        case 1U: // ReLU
            return x > 0.0f ? x : 0.0f;
        case 2U: // Sigmoid
            return 1.0f / (1.0f + expf(-x));
        case 3U: { // HardSigmoid (default alpha=0.2, beta=0.5; custom alpha via param != 0)
            float alpha = (param != 0.0f) ? param : 0.2f;
            float v = alpha * x + 0.5f;
            return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        }
        case 4U: // LeakyReLU
            return x >= 0.0f ? x : param * x;
        case 5U: // SELU
            return x > 0.0f ? 1.0507009873554804934193349852946f * x
                            : 1.0507009873554804934193349852946f * 1.6732632423543772848170429916717f * expm1f(x);
        case 6U: // SiLU
            return x / (1.0f + expf(-x));
        case 7U: { // HardSwish
            float v = (x + 3.0f) * (1.0f / 6.0f);
            float c = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
            return x * c;
        }
        case 8U: // Tanh
            return conv_ep_fast_tanhf(x);
        case 9U: // GELU
            return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440084436210485f));
        case 10U: { // GELUApproximate
            float inner = 0.79788456080286535587989211986876f * (x + 0.044715f * x * x * x);
            return 0.5f * x * (1.0f + conv_ep_fast_tanhf(inner));
        }
        case 12U: // Softplus (beta=1)
            return (x > 0.0f ? x : 0.0f) + log1pf(expf(-fabsf(x)));
        case 13U: { // ReLU2 (Squared ReLU)
            float r = x > 0.0f ? x : 0.0f;
            return r * r;
        }
        default:
            return x;
    }
}

__device__ __forceinline__ double conv_ep_apply_act_f64(double x, uint32_t act, double param) {
    switch (act) {
        case 0U: // None
            return x;
        case 1U: // ReLU
            return x > 0.0 ? x : 0.0;
        case 2U: // Sigmoid
            return 1.0 / (1.0 + exp(-x));
        case 3U: { // HardSigmoid (default alpha=0.2, beta=0.5; custom alpha via param != 0)
            double alpha = (param != 0.0) ? param : 0.2;
            double v = alpha * x + 0.5;
            return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
        }
        case 4U: // LeakyReLU
            return x >= 0.0 ? x : param * x;
        case 5U: // SELU
            return x > 0.0 ? 1.0507009873554804934193349852946 * x
                           : 1.0507009873554804934193349852946 * 1.6732632423543772848170429916717 * expm1(x);
        case 6U: // SiLU
            return x / (1.0 + exp(-x));
        case 7U: { // HardSwish
            double v = (x + 3.0) * (1.0 / 6.0);
            double c = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
            return x * c;
        }
        case 8U: // Tanh
            return tanh(x);
        case 9U: // GELU
            return 0.5 * x * (1.0 + erf(x * 0.70710678118654752440084436210485));
        case 10U: { // GELUApproximate
            double inner = 0.79788456080286535587989211986876 * (x + 0.044715 * x * x * x);
            return 0.5 * x * (1.0 + tanh(inner));
        }
        case 12U: // Softplus (beta=1)
            return (x > 0.0 ? x : 0.0) + log1p(exp(-fabs(x)));
        case 13U: { // ReLU2 (Squared ReLU)
            double r = x > 0.0 ? x : 0.0;
            return r * r;
        }
        default:
            return x;
    }
}

__device__ __forceinline__ float conv_ep_clamp_f32(float x, float lo, float hi) {
    if (isnan(lo) || isnan(x) || isnan(hi)) return NAN;
    return x < lo ? lo : (x > hi ? hi : x);
}

__device__ __forceinline__ double conv_ep_clamp_f64(double x, double lo, double hi) {
    if (isnan(lo) || isnan(x) || isnan(hi)) return static_cast<double>(NAN);
    return x < lo ? lo : (x > hi ? hi : x);
}

__device__ __forceinline__ float conv_ep_act_clamp_f32(float v, float cmin, float cmax, const ConvEpilogueSpec& ep) {
    if (ep.act == 1U) {
        v = v > 0.0f ? v : 0.0f;
    } else if (ep.act == 4U) {
        v = v >= 0.0f ? v : v * static_cast<float>(ep.act_param);
    } else if (ep.act != 0U) {
        v = conv_ep_apply_act_f32(v, ep.act, static_cast<float>(ep.act_param));
    }
    if (ep.flags & CONV_EP_CLAMP) {
        v = conv_ep_clamp_f32(v, cmin, cmax);
    }
    return v;
}

__device__ __forceinline__ double conv_ep_act_clamp_f64(double v, double cmin, double cmax, const ConvEpilogueSpec& ep) {
    if (ep.act != 0U) {
        v = conv_ep_apply_act_f64(v, ep.act, ep.act_param);
    }
    if (ep.flags & CONV_EP_CLAMP) {
        v = conv_ep_clamp_f64(v, cmin, cmax);
    }
    return v;
}
