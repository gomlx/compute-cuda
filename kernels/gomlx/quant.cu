// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Quantized gather, quantized dense forward, and quantized dense VJP CUDA kernels
// supporting QuantNone, QuantLinear, QuantNF4, QuantFP4, and all 12 QuantGGML block formats
// (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K) plus
// Q8_1 dynamic activation quantization for __dp4a MMVQ.
//
// All kernels in this file are authored natively for GoMLX; the GGML quantization
// block layouts follow the specifications defined by ggml / llama.cpp
// (https://github.com/ggml-org/llama.cpp).

#include "common.cuh"

// DType codes matching ptx.QuantDTypeCode in internal/ptx/quant_specs.go.
#define QDT_FLOAT32  0U
#define QDT_FLOAT16  1U
#define QDT_BFLOAT16 2U
#define QDT_INT8     3U
#define QDT_UINT8    4U
#define QDT_INT16    5U
#define QDT_UINT16   6U
#define QDT_INT32    7U
#define QDT_UINT32   8U
#define QDT_INT64    9U
#define QDT_UINT64   10U
#define QDT_INT4     11U
#define QDT_UINT4    12U
#define QDT_INT2     13U
#define QDT_UINT2    14U

// Quantization scheme codes matching compute.QuantizationScheme.
#define QSCHEME_NONE   0U
#define QSCHEME_LINEAR 1U
#define QSCHEME_NF4    2U
#define QSCHEME_GGML   3U
#define QSCHEME_FP4    4U

// GGMLQuantType codes matching compute.GGMLQuantType in github.com/gomlx/compute/ops_fused.go.
#define GGML_Q4_0   0U
#define GGML_Q8_0   1U
#define GGML_IQ4_NL 2U
#define GGML_Q2_K   3U
#define GGML_Q3_K   4U
#define GGML_Q4_K   5U
#define GGML_Q5_K   6U
#define GGML_Q6_K   7U
#define GGML_Q8_K   8U
#define GGML_Q4_1   9U
#define GGML_Q5_0   10U
#define GGML_Q5_1   11U

// ActivationType codes matching compute.ActivationType.
#define ACT_NONE         0U
#define ACT_RELU         1U
#define ACT_SIGMOID      2U
#define ACT_HARD_SIGMOID 3U
#define ACT_LEAKY_RELU   4U
#define ACT_SELU         5U
#define ACT_SILU         6U
#define ACT_HARD_SWISH   7U
#define ACT_TANH         8U
#define ACT_GELU         9U
#define ACT_GELU_APPROX  10U
#define ACT_SOFTPLUS     12U
#define ACT_RELU2        13U

// ActivationParamKind matching shapeinference.ActivationParamKind.
#define ACT_PARAM_NONE          0U
#define ACT_PARAM_PER_TENSOR    1U
#define ACT_PARAM_PER_COL_BLOCK 2U
#define ACT_PARAM_PER_ROW       3U
#define ACT_PARAM_PER_ROW_COL   4U

#define SELU_ALPHA_F32     1.6732632423543772848170429916717f
#define SELU_SCALE_F32     1.0507009873554804934193349852946f
#define SQRT_2_OVER_PI_F32 0.79788456080286535587989211986876f
#define INV_SQRT_2_F32     0.70710678118654752440084436210485f

__device__ __constant__ float kNF4LUT[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};

__device__ __constant__ float kFP4E2M1LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Branchless, zero-memory FP4 E2M1 decode returning 2.0f * fp4_e2m1(nib).
// Avoids __constant__ cache warp-divergence serialization when 32 lanes decode different nibbles.
// Magnitudes 2*fp4(0..7) = {0, 1, 2, 3, 4, 6, 8, 12} packed 4 bits each in 0xC8643210U.
__device__ __forceinline__ float fp4_e2m1_to_f32_2x(uint32_t nib) {
    uint32_t mag = (0xC8643210U >> ((nib & 7U) << 2)) & 0x0FU;
    uint32_t fbits = __float_as_uint(__uint2float_rn(mag)) | ((nib & 8U) << 28);
    return __uint_as_float(fbits);
}

__device__ __constant__ int8_t kIQ4NLLUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
};

// ============================================================================
// Typed load / store / activation / output-quantization helpers
// ============================================================================

__device__ __forceinline__ uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ float read_f32_le(const uint8_t* p) {
    return __uint_as_float(read_u32_le(p));
}

__device__ __forceinline__ int32_t load_int_elem(const uint8_t* ptr, uint64_t idx, uint32_t dt) {
    switch (dt) {
        case QDT_INT8:
            return static_cast<int32_t>(reinterpret_cast<const int8_t*>(ptr)[idx]);
        case QDT_UINT8:
            return static_cast<int32_t>(ptr[idx]);
        case QDT_INT32:
            return reinterpret_cast<const int32_t*>(ptr)[idx];
        case QDT_INT4: {
            uint8_t b = ptr[idx >> 1];
            uint32_t v = (idx & 1ULL) ? (b >> 4) : (b & 0x0FU);
            return (v >= 8U) ? (static_cast<int32_t>(v) - 16) : static_cast<int32_t>(v);
        }
        case QDT_UINT4: {
            uint8_t b = ptr[idx >> 1];
            return static_cast<int32_t>((idx & 1ULL) ? (b >> 4) : (b & 0x0FU));
        }
        case QDT_INT2: {
            uint8_t b = ptr[idx >> 2];
            uint32_t v = (b >> ((idx & 3ULL) * 2ULL)) & 0x03U;
            return (v >= 2U) ? (static_cast<int32_t>(v) - 4) : static_cast<int32_t>(v);
        }
        case QDT_UINT2: {
            uint8_t b = ptr[idx >> 2];
            return static_cast<int32_t>((b >> ((idx & 3ULL) * 2ULL)) & 0x03U);
        }
        default:
            return 0;
    }
}

__device__ __forceinline__ float load_any_f32(const uint8_t* ptr, uint64_t idx, uint32_t dt) {
    switch (dt) {
        case QDT_FLOAT32:
            return reinterpret_cast<const float*>(ptr)[idx];
        case QDT_FLOAT16:
            return f16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
        case QDT_BFLOAT16:
            return bf16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
        default:
            return static_cast<float>(load_int_elem(ptr, idx, dt));
    }
}

__device__ __forceinline__ int64_t load_index_i64(const uint8_t* ptr, uint64_t idx, uint32_t dt) {
    switch (dt) {
        case QDT_INT8:   return static_cast<int64_t>(reinterpret_cast<const int8_t*>(ptr)[idx]);
        case QDT_UINT8:  return static_cast<int64_t>(ptr[idx]);
        case QDT_INT16:  return static_cast<int64_t>(reinterpret_cast<const int16_t*>(ptr)[idx]);
        case QDT_UINT16: return static_cast<int64_t>(reinterpret_cast<const uint16_t*>(ptr)[idx]);
        case QDT_INT32:  return static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
        case QDT_UINT32: return static_cast<int64_t>(reinterpret_cast<const uint32_t*>(ptr)[idx]);
        case QDT_INT64:  return reinterpret_cast<const int64_t*>(ptr)[idx];
        case QDT_UINT64: return static_cast<int64_t>(reinterpret_cast<const uint64_t*>(ptr)[idx]);
        default:         return 0;
    }
}

__device__ __forceinline__ void store_float_elem(uint8_t* ptr, uint64_t idx, uint32_t dt, float v) {
    switch (dt) {
        case QDT_FLOAT32:
            reinterpret_cast<float*>(ptr)[idx] = v;
            break;
        case QDT_FLOAT16:
            reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_f16(v);
            break;
        case QDT_BFLOAT16:
            reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16(v);
            break;
        default:
            break;
    }
}

__device__ __forceinline__ float q_apply_act(float x, uint32_t act) {
    switch (act) {
        case ACT_NONE:         return x;
        case ACT_RELU:         return x > 0.0f ? x : 0.0f;
        case ACT_SIGMOID:      return 1.0f / (1.0f + expf(-x));
        case ACT_HARD_SIGMOID: {
            float v = 0.2f * x + 0.5f;
            return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        }
        case ACT_LEAKY_RELU:   return x >= 0.0f ? x : 0.3f * x;
        case ACT_SELU:         return x > 0.0f ? SELU_SCALE_F32 * x : SELU_SCALE_F32 * SELU_ALPHA_F32 * expm1f(x);
        case ACT_SILU:         return x / (1.0f + expf(-x));
        case ACT_HARD_SWISH: {
            float v = (x + 3.0f) * (1.0f / 6.0f);
            float c = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
            return x * c;
        }
        case ACT_TANH:         return tanhf(x);
        case ACT_GELU:         return 0.5f * x * (1.0f + erff(x * INV_SQRT_2_F32));
        case ACT_GELU_APPROX: {
            float inner = SQRT_2_OVER_PI_F32 * (x + 0.044715f * x * x * x);
            return 0.5f * x * (1.0f + tanhf(inner));
        }
        case ACT_SOFTPLUS:     return (x > 0.0f ? x : 0.0f) + log1pf(expf(-fabsf(x)));
        case ACT_RELU2:        { float r = x > 0.0f ? x : 0.0f; return r * r; }
        default: return x;
    }
}

__device__ __forceinline__ uint64_t act_param_index(uint32_t kind, uint64_t col_blk, uint64_t num_col_blks, uint64_t m, uint64_t col) {
    switch (kind) {
        case ACT_PARAM_PER_TENSOR:    return 0ULL;
        case ACT_PARAM_PER_COL_BLOCK: return col / col_blk;
        case ACT_PARAM_PER_ROW:       return m;
        case ACT_PARAM_PER_ROW_COL:   return m * num_col_blks + (col / col_blk);
        default:                      return 0ULL;
    }
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffU, v, offset);
    }
    return v;
}

__device__ __forceinline__ int32_t warp_sum_i32(int32_t v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffU, v, offset);
    }
    return v;
}

// ============================================================================
// GGML K-quant scale unpacking & O(1) per-element dequantization (all 12 types)
// ============================================================================

__device__ __forceinline__ void get_scale_min_k4(uint32_t j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4U) {
        d = q[j] & 63U;
        m = q[j + 4U] & 63U;
    } else {
        d = (q[j + 4U] & 0x0FU) | ((q[j - 4U] >> 6) << 4);
        m = (q[j + 4U] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ int32_t get_scale_q3k(uint32_t idx, const uint8_t* scales) {
    // 16 6-bit unsigned scales packed into 12 bytes (see packTestQ3KScales in backendtest).
    uint32_t grp = idx >> 2;  // 0..3
    uint32_t i = idx & 3U;
    uint8_t lo4;
    if (grp == 0U)      lo4 = scales[i] & 0x0FU;
    else if (grp == 1U) lo4 = scales[4U + i] & 0x0FU;
    else if (grp == 2U) lo4 = scales[i] >> 4;
    else                lo4 = scales[4U + i] >> 4;
    uint8_t hi2 = (scales[8U + i] >> (grp * 2U)) & 3U;
    return static_cast<int32_t>(lo4 | (hi2 << 4)) - 32;
}

// Dequantizes element i (0 <= i < valuesPerBlock) from one GGML block.
__device__ __forceinline__ float ggml_dequant_elem(uint32_t ggml_type, const uint8_t* blk, uint32_t i) {
    switch (ggml_type) {
        case GGML_Q4_0: {
            float d = f16_to_f32(read_u16_le(blk));
            uint8_t b = blk[2U + (i & 15U)];
            uint32_t nib = (i < 16U) ? (b & 0x0FU) : (b >> 4);
            return d * static_cast<float>(static_cast<int32_t>(nib) - 8);
        }
        case GGML_Q4_1: {
            float d = f16_to_f32(read_u16_le(blk));
            float m = f16_to_f32(read_u16_le(blk + 2U));
            uint8_t b = blk[4U + (i & 15U)];
            uint32_t nib = (i < 16U) ? (b & 0x0FU) : (b >> 4);
            return d * static_cast<float>(nib) + m;
        }
        case GGML_Q5_0: {
            float d = f16_to_f32(read_u16_le(blk));
            uint32_t qh = read_u32_le(blk + 2U);
            uint32_t idx = i & 15U;
            uint8_t b = blk[6U + idx];
            uint32_t nib = (i < 16U) ? (b & 0x0FU) : (b >> 4);
            uint32_t xh = (i < 16U) ? (((qh >> idx) << 4) & 0x10U) : ((qh >> (idx + 12U)) & 0x10U);
            return d * static_cast<float>(static_cast<int32_t>(nib | xh) - 16);
        }
        case GGML_Q5_1: {
            float d = f16_to_f32(read_u16_le(blk));
            float m = f16_to_f32(read_u16_le(blk + 2U));
            uint32_t qh = read_u32_le(blk + 4U);
            uint32_t idx = i & 15U;
            uint8_t b = blk[8U + idx];
            uint32_t nib = (i < 16U) ? (b & 0x0FU) : (b >> 4);
            uint32_t xh = (i < 16U) ? (((qh >> idx) << 4) & 0x10U) : ((qh >> (idx + 12U)) & 0x10U);
            return d * static_cast<float>(nib | xh) + m;
        }
        case GGML_Q8_0: {
            float d = f16_to_f32(read_u16_le(blk));
            return d * static_cast<float>(static_cast<int8_t>(blk[2U + i]));
        }
        case GGML_IQ4_NL: {
            float d = f16_to_f32(read_u16_le(blk));
            uint8_t b = blk[2U + (i & 15U)];
            uint32_t nib = (i < 16U) ? (b & 0x0FU) : (b >> 4);
            return d * static_cast<float>(kIQ4NLLUT[nib]);
        }
        case GGML_Q2_K: {
            float d = f16_to_f32(read_u16_le(blk + 80U));
            float dmin = f16_to_f32(read_u16_le(blk + 82U));
            uint32_t half = i >> 7;
            uint32_t rem = i & 127U;
            uint32_t j = rem >> 5;
            uint32_t sub = (rem >> 4) & 1U;
            uint32_t l = rem & 15U;
            uint32_t is = half * 8U + j * 2U + sub;
            uint8_t sc = blk[is];
            float dl = d * static_cast<float>(sc & 0x0FU);
            float ml = dmin * static_cast<float>(sc >> 4);
            uint32_t q = (blk[16U + half * 32U + sub * 16U + l] >> (j * 2U)) & 3U;
            return dl * static_cast<float>(q) - ml;
        }
        case GGML_Q3_K: {
            float d_all = f16_to_f32(read_u16_le(blk + 108U));
            uint32_t half = i >> 7;
            uint32_t rem = i & 127U;
            uint32_t j = rem >> 5;
            uint32_t sub = (rem >> 4) & 1U;
            uint32_t l = rem & 15U;
            uint32_t is = half * 8U + j * 2U + sub;
            int32_t sc = get_scale_q3k(is, blk + 96U);
            uint8_t m_bit = static_cast<uint8_t>(1U << (half * 4U + j));
            int32_t q = static_cast<int32_t>((blk[32U + half * 32U + sub * 16U + l] >> (j * 2U)) & 3U);
            if ((blk[sub * 16U + l] & m_bit) == 0U) q -= 4;
            return d_all * static_cast<float>(sc) * static_cast<float>(q);
        }
        case GGML_Q4_K: {
            float d = f16_to_f32(read_u16_le(blk));
            float dmin = f16_to_f32(read_u16_le(blk + 2U));
            uint32_t chunk = i >> 6;
            uint32_t half = (i >> 5) & 1U;
            uint32_t l = i & 31U;
            uint32_t is = chunk * 2U + half;
            uint8_t sc, mn;
            get_scale_min_k4(is, blk + 4U, sc, mn);
            uint8_t b = blk[16U + chunk * 32U + l];
            uint32_t q = half ? (b >> 4) : (b & 0x0FU);
            return d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(mn);
        }
        case GGML_Q5_K: {
            float d = f16_to_f32(read_u16_le(blk));
            float dmin = f16_to_f32(read_u16_le(blk + 2U));
            uint32_t chunk = i >> 6;
            uint32_t half = (i >> 5) & 1U;
            uint32_t l = i & 31U;
            uint32_t is = chunk * 2U + half;
            uint8_t sc, mn;
            get_scale_min_k4(is, blk + 4U, sc, mn);
            uint8_t b = blk[48U + chunk * 32U + l];
            uint32_t q = half ? (b >> 4) : (b & 0x0FU);
            uint8_t hb_mask = static_cast<uint8_t>(1U << (chunk * 2U + half));
            if (blk[16U + l] & hb_mask) q += 16U;
            return d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(mn);
        }
        case GGML_Q6_K: {
            float d = f16_to_f32(read_u16_le(blk + 208U));
            uint32_t half = i >> 7;
            uint32_t rem = i & 127U;
            uint32_t q_grp = rem >> 5;
            uint32_t l = rem & 31U;
            uint32_t is = half * 8U + (l >> 4) + q_grp * 2U;
            uint8_t ql_b = blk[half * 64U + (q_grp & 1U) * 32U + l];
            uint32_t lo4 = (q_grp >= 2U) ? (ql_b >> 4) : (ql_b & 0x0FU);
            uint32_t hi2 = (blk[128U + half * 32U + l] >> (q_grp * 2U)) & 3U;
            int32_t q = static_cast<int32_t>(lo4 | (hi2 << 4)) - 32;
            int8_t sc = static_cast<int8_t>(blk[192U + is]);
            return d * static_cast<float>(sc) * static_cast<float>(q);
        }
        case GGML_Q8_K: {
            float d = read_f32_le(blk);
            return d * static_cast<float>(static_cast<int8_t>(blk[4U + i]));
        }
        default:
            return 0.0f;
    }
}

// ============================================================================
// 1. QuantizedGather Kernels (GGML, QuantNone, QuantLinear, QuantNF4, QuantFP4)
// ============================================================================

extern "C" __global__ void quant_gather_ggml(
    const uint8_t* table, const uint8_t* indices, float* out,
    uint64_t num_rows_out, uint64_t vocab_size, uint64_t K,
    uint64_t bytes_per_row, uint32_t ggml_type,
    uint32_t vpb, uint32_t bpb, uint32_t idx_dt
) {
    uint64_t total = num_rows_out * K;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t out_row = idx / K;
    uint64_t k = idx % K;
    int64_t row = load_index_i64(indices, out_row, idx_dt);
    if (row < 0) row = 0;
    if (static_cast<uint64_t>(row) >= vocab_size) row = static_cast<int64_t>(vocab_size - 1ULL);

    uint64_t blk_idx = k / vpb;
    uint32_t elem_in_blk = static_cast<uint32_t>(k % vpb);
    const uint8_t* blk_ptr = table + static_cast<uint64_t>(row) * bytes_per_row + blk_idx * bpb;
    out[idx] = ggml_dequant_elem(ggml_type, blk_ptr, elem_in_blk);
}

// Descriptor for QuantizedGather (QuantNone / QuantLinear / QuantNF4 / QuantFP4), passed by value.
struct QuantGatherSpec {
    uint64_t num_rows_out;
    uint64_t vocab_size;
    uint64_t K;
    uint64_t scale_row_blk;
    uint64_t scale_col_blk;
    uint64_t scale_num_col_blks;
    uint64_t zp_row_blk;
    uint64_t zp_col_blk;
    uint64_t zp_num_col_blks;
    uint32_t scheme;
    uint32_t x_dt;
    uint32_t idx_dt;
    uint32_t scale_dt;
    uint32_t zp_dt;
    uint32_t out_dt;
    uint32_t has_zp;
    uint32_t _pad;
};

extern "C" __global__ void quant_gather_linear_nf4(
    const uint8_t* table, const uint8_t* indices,
    const uint8_t* scale, const uint8_t* zp,
    uint8_t* out, QuantGatherSpec spec
) {
    uint64_t total = spec.num_rows_out * spec.K;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t out_row = idx / spec.K;
    uint64_t k = idx % spec.K;
    int64_t row = load_index_i64(indices, out_row, spec.idx_dt);
    if (row < 0) row = 0;
    if (static_cast<uint64_t>(row) >= spec.vocab_size) row = static_cast<int64_t>(spec.vocab_size - 1ULL);

    uint64_t table_elem_idx = static_cast<uint64_t>(row) * spec.K + k;
    int32_t q = load_int_elem(table, table_elem_idx, spec.x_dt);

    if (spec.scheme == QSCHEME_NONE) {
        if (spec.out_dt == QDT_INT8) {
            reinterpret_cast<int8_t*>(out)[idx] = static_cast<int8_t>(q);
        } else {
            out[idx] = static_cast<uint8_t>(q);
        }
        return;
    }

    uint64_t s_idx = (static_cast<uint64_t>(row) / spec.scale_row_blk) * spec.scale_num_col_blks + (k / spec.scale_col_blk);
    float s = load_any_f32(scale, s_idx, spec.scale_dt);
    float val;
    if (spec.scheme == QSCHEME_NF4) {
        val = kNF4LUT[q & 0x0F] * s;
    } else if (spec.scheme == QSCHEME_FP4) {
        val = kFP4E2M1LUT[q & 0x0F] * s;
    } else {
        float z = 0.0f;
        if (spec.has_zp) {
            uint64_t z_idx = (static_cast<uint64_t>(row) / spec.zp_row_blk) * spec.zp_num_col_blks + (k / spec.zp_col_blk);
            z = load_any_f32(zp, z_idx, spec.zp_dt);
        }
        val = (static_cast<float>(q) - z) * s;
    }
    store_float_elem(out, idx, spec.out_dt, val);
}

// ============================================================================
// 2. Output Epilogue Helper (Bias + Activation + Optional OutputQuantization)
// ============================================================================

struct QuantDenseSpec {
    uint64_t M;
    uint64_t K;
    uint64_t N;
    // Weight block layouts ([D0, D1] where D0=K,D1=N for IO or D0=N,D1=K for OI)
    uint64_t ws_row_blk;
    uint64_t ws_col_blk;
    uint64_t ws_num_col_blks;
    uint64_t wz_row_blk;
    uint64_t wz_col_blk;
    uint64_t wz_num_col_blks;
    // X quantization layout
    uint64_t xs_col_blk;
    uint64_t xs_num_col_blks;
    uint64_t xz_col_blk;
    uint64_t xz_num_col_blks;
    // Output quantization layout
    uint64_t os_col_blk;
    uint64_t os_num_col_blks;
    uint64_t oz_col_blk;
    uint64_t oz_num_col_blks;
    // GGML specifics
    uint64_t w_bytes_per_row;
    uint64_t x_bytes_per_row;
    uint32_t scheme;
    uint32_t ggml_w_type;
    uint32_t ggml_x_type;
    uint32_t vpb;
    uint32_t bpb_w;
    uint32_t bpb_x;
    uint32_t weight_layout; // 0=InputOutputs [K,N], 1=OutputsInput [N,K]
    uint32_t x_dt;
    uint32_t w_dt;
    uint32_t ws_dt;
    uint32_t wz_dt;
    uint32_t xs_dt;
    uint32_t xz_dt;
    uint32_t bias_dt;
    uint32_t os_dt;
    uint32_t oz_dt;
    uint32_t out_dt;
    uint32_t act_type;
    uint32_t has_w_zp;
    uint32_t xs_kind;
    uint32_t xz_kind;
    uint32_t has_bias;
    uint32_t bias_is_i32;
    uint32_t has_out_quant;
    uint32_t os_kind;
    uint32_t oz_kind;
    uint32_t _pad;
};

__device__ __forceinline__ void store_qd_output(
    uint8_t* out, uint64_t m, uint64_t n, float val,
    const uint8_t* out_scale, const uint8_t* out_zp,
    const QuantDenseSpec& spec
) {
    val = q_apply_act(val, spec.act_type);
    uint64_t out_idx = m * spec.N + n;
    if (!spec.has_out_quant) {
        store_float_elem(out, out_idx, spec.out_dt, val);
        return;
    }
    uint64_t os_idx = act_param_index(spec.os_kind, spec.os_col_blk, spec.os_num_col_blks, m, n);
    float s = load_any_f32(out_scale, os_idx, spec.os_dt);
    float z = 0.0f;
    if (spec.oz_kind != ACT_PARAM_NONE) {
        uint64_t oz_idx = act_param_index(spec.oz_kind, spec.oz_col_blk, spec.oz_num_col_blks, m, n);
        z = load_any_f32(out_zp, oz_idx, spec.oz_dt);
    }
    float q = rintf(val / s) + z;
    if (spec.out_dt == QDT_UINT8) {
        q = fminf(255.0f, fmaxf(0.0f, q));
        out[out_idx] = static_cast<uint8_t>(static_cast<int32_t>(rintf(q)));
    } else {
        q = fminf(127.0f, fmaxf(-128.0f, q));
        reinterpret_cast<int8_t*>(out)[out_idx] = static_cast<int8_t>(static_cast<int32_t>(rintf(q)));
    }
}

// ============================================================================
// 3. FusedQuantizedDense — QuantLinear, QuantNF4 & QuantFP4 (Float X)
//    1 warp (32 threads) per (m, n), 4 warps = 128 threads per block.
// ============================================================================

extern "C" __global__ void quant_dense_linear_nf4_float(
    const uint8_t* x, const uint8_t* w,
    const uint8_t* w_scale, const uint8_t* w_zp,
    const uint8_t* bias,
    const uint8_t* out_scale, const uint8_t* out_zp,
    uint8_t* out, QuantDenseSpec spec
) {
    uint64_t total_out = spec.M * spec.N;
    uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31U;
    uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;

    for (uint64_t mn = warp_id; mn < total_out; mn += num_warps) {
        uint64_t m = mn / spec.N;
        uint64_t n = mn % spec.N;
        float acc = 0.0f;

        for (uint64_t k = lane; k < spec.K; k += 32ULL) {
            float xv = load_any_f32(x, m * spec.K + k, spec.x_dt);
            uint64_t d0 = spec.weight_layout ? n : k;
            uint64_t d1 = spec.weight_layout ? k : n;
            uint64_t w_idx = spec.weight_layout ? (n * spec.K + k) : (k * spec.N + n);
            int32_t q = load_int_elem(w, w_idx, spec.w_dt);
            uint64_t ws_idx = (d0 / spec.ws_row_blk) * spec.ws_num_col_blks + (d1 / spec.ws_col_blk);
            float ws = load_any_f32(w_scale, ws_idx, spec.ws_dt);
            float wv;
            if (spec.scheme == QSCHEME_NF4) {
                wv = kNF4LUT[q & 0x0F] * ws;
            } else if (spec.scheme == QSCHEME_FP4) {
                wv = kFP4E2M1LUT[q & 0x0F] * ws;
            } else {
                float wz = 0.0f;
                if (spec.has_w_zp) {
                    uint64_t wz_idx = (d0 / spec.wz_row_blk) * spec.wz_num_col_blks + (d1 / spec.wz_col_blk);
                    wz = load_any_f32(w_zp, wz_idx, spec.wz_dt);
                }
                wv = (static_cast<float>(q) - wz) * ws;
            }
            acc += xv * wv;
        }

        acc = warp_sum_f32(acc);
        if (lane == 0U) {
            if (spec.has_bias) {
                acc += load_any_f32(bias, n, spec.bias_dt);
            }
            store_qd_output(out, m, n, acc, out_scale, out_zp, spec);
        }
    }
}

// ============================================================================
// 4. FusedQuantizedDense — QuantLinear Pre-Quantized X (Int8/Uint8 x Int8/Uint8)
// ============================================================================

extern "C" __global__ void quant_dense_linear_prequant(
    const uint8_t* x, const uint8_t* w,
    const uint8_t* w_scale, const uint8_t* w_zp,
    const uint8_t* x_scale, const uint8_t* x_zp,
    const uint8_t* bias,
    const uint8_t* out_scale, const uint8_t* out_zp,
    uint8_t* out, QuantDenseSpec spec
) {
    uint64_t total_out = spec.M * spec.N;
    uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31U;
    uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;

    uint64_t w_k_blk = spec.weight_layout ? spec.ws_col_blk : spec.ws_row_blk;
    uint64_t x_k_blk = (spec.xs_col_blk > 0ULL) ? spec.xs_col_blk : spec.K;
    uint64_t step_k = (w_k_blk < x_k_blk) ? w_k_blk : x_k_blk;
    if (step_k == 0ULL || step_k > spec.K) step_k = spec.K;

    for (uint64_t mn = warp_id; mn < total_out; mn += num_warps) {
        uint64_t m = mn / spec.N;
        uint64_t n = mn % spec.N;

        if (step_k >= spec.K) {
            // Single unblocked-K accumulation in exact Int32 (supports Int32 or float bias).
            int32_t acc = 0;
            for (uint64_t k = lane; k < spec.K; k += 32ULL) {
                int32_t xv = load_int_elem(x, m * spec.K + k, spec.x_dt);
                int32_t xzp = 0;
                if (spec.xz_kind != ACT_PARAM_NONE) {
                    uint64_t xz_idx = act_param_index(spec.xz_kind, spec.xz_col_blk, spec.xz_num_col_blks, m, k);
                    xzp = load_int_elem(x_zp, xz_idx, spec.xz_dt);
                }
                uint64_t d0 = spec.weight_layout ? n : k;
                uint64_t d1 = spec.weight_layout ? k : n;
                uint64_t w_idx = spec.weight_layout ? (n * spec.K + k) : (k * spec.N + n);
                int32_t wv = load_int_elem(w, w_idx, spec.w_dt);
                int32_t wzp = 0;
                if (spec.has_w_zp) {
                    uint64_t wz_idx = (d0 / spec.wz_row_blk) * spec.wz_num_col_blks + (d1 / spec.wz_col_blk);
                    wzp = load_int_elem(w_zp, wz_idx, spec.wz_dt);
                }
                acc += (xv - xzp) * (wv - wzp);
            }
            acc = warp_sum_i32(acc);
            if (lane == 0U) {
                if (spec.has_bias && spec.bias_is_i32) {
                    acc += reinterpret_cast<const int32_t*>(bias)[n];
                }
                uint64_t xs_idx = act_param_index(spec.xs_kind, spec.xs_col_blk, spec.xs_num_col_blks, m, 0ULL);
                float xs = load_any_f32(x_scale, xs_idx, spec.xs_dt);
                uint64_t d0 = spec.weight_layout ? n : 0ULL;
                uint64_t d1 = spec.weight_layout ? 0ULL : n;
                uint64_t ws_idx = (d0 / spec.ws_row_blk) * spec.ws_num_col_blks + (d1 / spec.ws_col_blk);
                float ws = load_any_f32(w_scale, ws_idx, spec.ws_dt);
                float val = static_cast<float>(acc) * (xs * ws);
                if (spec.has_bias && !spec.bias_is_i32) {
                    val += load_any_f32(bias, n, spec.bias_dt);
                }
                store_qd_output(out, m, n, val, out_scale, out_zp, spec);
            }
        } else {
            // Sub-blocked K: accumulate Int32 per K-block and scale into Float32.
            float sum = 0.0f;
            for (uint64_t k0 = 0ULL; k0 < spec.K; k0 += step_k) {
                uint64_t k1 = k0 + step_k;
                if (k1 > spec.K) k1 = spec.K;
                int32_t blk_acc = 0;
                for (uint64_t k = k0 + lane; k < k1; k += 32ULL) {
                    int32_t xv = load_int_elem(x, m * spec.K + k, spec.x_dt);
                    int32_t xzp = 0;
                    if (spec.xz_kind != ACT_PARAM_NONE) {
                        uint64_t xz_idx = act_param_index(spec.xz_kind, spec.xz_col_blk, spec.xz_num_col_blks, m, k);
                        xzp = load_int_elem(x_zp, xz_idx, spec.xz_dt);
                    }
                    uint64_t d0 = spec.weight_layout ? n : k;
                    uint64_t d1 = spec.weight_layout ? k : n;
                    uint64_t w_idx = spec.weight_layout ? (n * spec.K + k) : (k * spec.N + n);
                    int32_t wv = load_int_elem(w, w_idx, spec.w_dt);
                    int32_t wzp = 0;
                    if (spec.has_w_zp) {
                        uint64_t wz_idx = (d0 / spec.wz_row_blk) * spec.wz_num_col_blks + (d1 / spec.wz_col_blk);
                        wzp = load_int_elem(w_zp, wz_idx, spec.wz_dt);
                    }
                    blk_acc += (xv - xzp) * (wv - wzp);
                }
                blk_acc = warp_sum_i32(blk_acc);
                if (lane == 0U) {
                    uint64_t xs_idx = act_param_index(spec.xs_kind, spec.xs_col_blk, spec.xs_num_col_blks, m, k0);
                    float xs = load_any_f32(x_scale, xs_idx, spec.xs_dt);
                    uint64_t d0 = spec.weight_layout ? n : k0;
                    uint64_t d1 = spec.weight_layout ? k0 : n;
                    uint64_t ws_idx = (d0 / spec.ws_row_blk) * spec.ws_num_col_blks + (d1 / spec.ws_col_blk);
                    float ws = load_any_f32(w_scale, ws_idx, spec.ws_dt);
                    sum += static_cast<float>(blk_acc) * (xs * ws);
                }
            }
            if (lane == 0U) {
                if (spec.has_bias) {
                    sum += load_any_f32(bias, n, spec.bias_dt);
                }
                store_qd_output(out, m, n, sum, out_scale, out_zp, spec);
            }
        }
    }
}

// ============================================================================
// 4b. Dequantization Kernels for Large-M QuantLinear, QuantNF4 & QuantFP4 cuBLAS GEMM
// ============================================================================

// Element-wise dequantizer for QuantLinear / QuantNF4 / QuantFP4 weights into float32/f16/bf16,
// preserving WeightLayout ([K, N] when weight_layout==0, [N, K] when weight_layout==1),
// with optional per-output-channel col_scale[N] folding.
extern "C" __global__ void quant_dequant_linear_nf4_to_float(
    const uint8_t* w, const uint8_t* w_scale, const uint8_t* w_zp,
    const uint8_t* col_scale,
    uint8_t* out, QuantDenseSpec spec, uint32_t out_dt, uint32_t col_scale_dt
) {
    uint64_t total = spec.K * spec.N;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint64_t cols = spec.weight_layout ? spec.K : spec.N;

    for (; idx < total; idx += stride) {
        uint64_t d0 = idx / cols;
        uint64_t d1 = idx % cols;
        int32_t q = load_int_elem(w, idx, spec.w_dt);
        uint64_t ws_idx = (d0 / spec.ws_row_blk) * spec.ws_num_col_blks + (d1 / spec.ws_col_blk);
        float ws = load_any_f32(w_scale, ws_idx, spec.ws_dt);
        float wv;
        if (spec.scheme == QSCHEME_NF4) {
            wv = kNF4LUT[q & 0x0F] * ws;
        } else if (spec.scheme == QSCHEME_FP4) {
            wv = kFP4E2M1LUT[q & 0x0F] * ws;
        } else {
            float wz = 0.0f;
            if (spec.has_w_zp) {
                uint64_t wz_idx = (d0 / spec.wz_row_blk) * spec.wz_num_col_blks + (d1 / spec.wz_col_blk);
                wz = load_any_f32(w_zp, wz_idx, spec.wz_dt);
            }
            wv = (static_cast<float>(q) - wz) * ws;
        }
        if (col_scale != nullptr) {
            uint64_t n_idx = spec.weight_layout ? d0 : d1;
            wv *= load_any_f32(col_scale, n_idx, col_scale_dt);
        }
        store_float_elem(out, idx, out_dt, wv);
    }
}

__device__ __forceinline__ void store_vec8_float_elems(uint8_t* out, uint32_t vec_idx, uint32_t out_dt, const float v[8]) {
    if (out_dt == QDT_FLOAT32) {
        float4* out4 = reinterpret_cast<float4*>(out);
        uint64_t base = static_cast<uint64_t>(vec_idx) * 2ULL;
        out4[base]     = make_float4(v[0], v[1], v[2], v[3]);
        out4[base + 1] = make_float4(v[4], v[5], v[6], v[7]);
    } else if (out_dt == QDT_FLOAT16) {
        uint4 p;
        p.x = static_cast<uint32_t>(f32_to_f16(v[0])) | (static_cast<uint32_t>(f32_to_f16(v[1])) << 16);
        p.y = static_cast<uint32_t>(f32_to_f16(v[2])) | (static_cast<uint32_t>(f32_to_f16(v[3])) << 16);
        p.z = static_cast<uint32_t>(f32_to_f16(v[4])) | (static_cast<uint32_t>(f32_to_f16(v[5])) << 16);
        p.w = static_cast<uint32_t>(f32_to_f16(v[6])) | (static_cast<uint32_t>(f32_to_f16(v[7])) << 16);
        reinterpret_cast<uint4*>(out)[vec_idx] = p;
    } else {
        uint4 p;
        p.x = static_cast<uint32_t>(f32_to_bf16(v[0])) | (static_cast<uint32_t>(f32_to_bf16(v[1])) << 16);
        p.y = static_cast<uint32_t>(f32_to_bf16(v[2])) | (static_cast<uint32_t>(f32_to_bf16(v[3])) << 16);
        p.z = static_cast<uint32_t>(f32_to_bf16(v[4])) | (static_cast<uint32_t>(f32_to_bf16(v[5])) << 16);
        p.w = static_cast<uint32_t>(f32_to_bf16(v[6])) | (static_cast<uint32_t>(f32_to_bf16(v[7])) << 16);
        reinterpret_cast<uint4*>(out)[vec_idx] = p;
    }
}

__device__ __forceinline__ uint32_t quant_magic_div_u32(uint32_t n, uint32_t magic, uint32_t shift, uint32_t d) {
    if (d <= 1U || shift == 0U) return n;
    uint32_t hi = __umulhi(magic, n);
    return (hi + ((n - hi) >> 1)) >> (shift - 1U);
}

__device__ __forceinline__ uint64_t quant_block_idx_fast(
    uint32_t d0, uint32_t d1,
    uint32_t col_shift, uint32_t row_blk, uint32_t col_blk, uint32_t num_cb
) {
    if (col_shift < 32U) {
        return static_cast<uint64_t>(d0) * num_cb + (d1 >> col_shift);
    }
    if (col_shift == 32U) {
        return static_cast<uint64_t>(d0);
    }
    return static_cast<uint64_t>(d0 / row_blk) * num_cb + (d1 / col_blk);
}

// Vectorized 8-elements/thread dequantizer for packed 4-bit (Uint4/Int4) QuantLinear, QuantNF4 & QuantFP4
// weights into float32/f16/bf16 with optional per-output-channel col_scale[N] folding.
// Uses precomputed MagicDivU32 for cols8 and bit-shift addressing for power-of-two block sizes
// (zero hardware integer divisions in the common case).
extern "C" __global__ void quant_dequant_4bit_vec_to_float(
    const uint32_t* __restrict__ w, const uint8_t* __restrict__ w_scale, const uint8_t* __restrict__ w_zp,
    const uint8_t* __restrict__ col_scale,
    uint8_t* __restrict__ out, QuantDenseSpec spec, uint32_t out_dt, uint32_t col_scale_dt,
    uint32_t total_vec8, uint32_t cols8, uint32_t cols8_magic, uint32_t cols8_shift,
    uint32_t ws_col_shift, uint32_t wz_col_shift
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t ws_row_blk = static_cast<uint32_t>(spec.ws_row_blk);
    uint32_t ws_col_blk = static_cast<uint32_t>(spec.ws_col_blk);
    uint32_t ws_num_cb  = static_cast<uint32_t>(spec.ws_num_col_blks);
    uint32_t wz_row_blk = static_cast<uint32_t>(spec.wz_row_blk);
    uint32_t wz_col_blk = static_cast<uint32_t>(spec.wz_col_blk);
    uint32_t wz_num_cb  = static_cast<uint32_t>(spec.wz_num_col_blks);

    for (; idx < total_vec8; idx += stride) {
        uint32_t d0 = quant_magic_div_u32(idx, cols8_magic, cols8_shift, cols8);
        uint32_t d1 = (idx - d0 * cols8) * 8U;
        uint64_t ws_idx = quant_block_idx_fast(d0, d1, ws_col_shift, ws_row_blk, ws_col_blk, ws_num_cb);
        float ws = load_any_f32(w_scale, ws_idx, spec.ws_dt);
        if (col_scale != nullptr && spec.weight_layout != 0U) {
            ws *= load_any_f32(col_scale, static_cast<uint64_t>(d0), col_scale_dt);
        }
        float wz = 0.0f;
        if (spec.scheme != QSCHEME_NF4 && spec.scheme != QSCHEME_FP4 && spec.has_w_zp) {
            uint64_t wz_idx = quant_block_idx_fast(d0, d1, wz_col_shift, wz_row_blk, wz_col_blk, wz_num_cb);
            wz = load_any_f32(w_zp, wz_idx, spec.wz_dt);
        }

        uint32_t packed = w[idx];
        float v[8];
        if (spec.scheme == QSCHEME_NF4) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = kNF4LUT[(packed >> (i * 4)) & 0x0FU] * ws;
            }
        } else if (spec.scheme == QSCHEME_FP4) {
            float half_ws = ws * 0.5f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = fp4_e2m1_to_f32_2x((packed >> (i * 4)) & 0x0FU) * half_ws;
            }
        } else if (spec.w_dt == QDT_INT4) {
            float bias_off = -wz * ws;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t nib = (packed >> (i * 4)) & 0x0FU;
                float qf = static_cast<float>(static_cast<int32_t>(nib) - ((nib >= 8U) ? 16 : 0));
                v[i] = fmaf(qf, ws, bias_off);
            }
        } else {
            float bias_off = -wz * ws;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float qf = static_cast<float>((packed >> (i * 4)) & 0x0FU);
                v[i] = fmaf(qf, ws, bias_off);
            }
        }
        if (col_scale != nullptr && spec.weight_layout == 0U) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] *= load_any_f32(col_scale, static_cast<uint64_t>(d1 + static_cast<uint32_t>(i)), col_scale_dt);
            }
        }
        store_vec8_float_elems(out, idx, out_dt, v);
    }
}

// Vectorized 8-elements/thread dequantizer for 8-bit (Int8/Uint8) QuantLinear weights.
extern "C" __global__ void quant_dequant_8bit_vec_to_float(
    const uint2* __restrict__ w, const uint8_t* __restrict__ w_scale, const uint8_t* __restrict__ w_zp,
    const uint8_t* __restrict__ col_scale,
    uint8_t* __restrict__ out, QuantDenseSpec spec, uint32_t out_dt, uint32_t col_scale_dt,
    uint32_t total_vec8, uint32_t cols8, uint32_t cols8_magic, uint32_t cols8_shift,
    uint32_t ws_col_shift, uint32_t wz_col_shift
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t ws_row_blk = static_cast<uint32_t>(spec.ws_row_blk);
    uint32_t ws_col_blk = static_cast<uint32_t>(spec.ws_col_blk);
    uint32_t ws_num_cb  = static_cast<uint32_t>(spec.ws_num_col_blks);
    uint32_t wz_row_blk = static_cast<uint32_t>(spec.wz_row_blk);
    uint32_t wz_col_blk = static_cast<uint32_t>(spec.wz_col_blk);
    uint32_t wz_num_cb  = static_cast<uint32_t>(spec.wz_num_col_blks);

    for (; idx < total_vec8; idx += stride) {
        uint32_t d0 = quant_magic_div_u32(idx, cols8_magic, cols8_shift, cols8);
        uint32_t d1 = (idx - d0 * cols8) * 8U;
        uint64_t ws_idx = quant_block_idx_fast(d0, d1, ws_col_shift, ws_row_blk, ws_col_blk, ws_num_cb);
        float ws = load_any_f32(w_scale, ws_idx, spec.ws_dt);
        if (col_scale != nullptr && spec.weight_layout != 0U) {
            ws *= load_any_f32(col_scale, static_cast<uint64_t>(d0), col_scale_dt);
        }
        float wz = 0.0f;
        if (spec.has_w_zp) {
            uint64_t wz_idx = quant_block_idx_fast(d0, d1, wz_col_shift, wz_row_blk, wz_col_blk, wz_num_cb);
            wz = load_any_f32(w_zp, wz_idx, spec.wz_dt);
        }
        float bias_off = -wz * ws;
        uint2 raw = w[idx];
        uint32_t words[2] = {raw.x, raw.y};
        float v[8];
        if (spec.w_dt == QDT_INT8) {
            #pragma unroll
            for (int w_i = 0; w_i < 2; ++w_i) {
                uint32_t wd = words[w_i];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    int8_t q = static_cast<int8_t>((wd >> (b * 8)) & 0xFFU);
                    v[w_i * 4 + b] = fmaf(static_cast<float>(q), ws, bias_off);
                }
            }
        } else {
            #pragma unroll
            for (int w_i = 0; w_i < 2; ++w_i) {
                uint32_t wd = words[w_i];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    uint8_t q = static_cast<uint8_t>((wd >> (b * 8)) & 0xFFU);
                    v[w_i * 4 + b] = fmaf(static_cast<float>(q), ws, bias_off);
                }
            }
        }
        if (col_scale != nullptr && spec.weight_layout == 0U) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] *= load_any_f32(col_scale, static_cast<uint64_t>(d1 + static_cast<uint32_t>(i)), col_scale_dt);
            }
        }
        store_vec8_float_elems(out, idx, out_dt, v);
    }
}

// Element-wise dequantizer for pre-quantized activations x[M, K] into float32/f16/bf16.
extern "C" __global__ void quant_dequant_x_to_float(
    const uint8_t* x, const uint8_t* x_scale, const uint8_t* x_zp,
    uint8_t* out, QuantDenseSpec spec, uint32_t out_dt
) {
    uint64_t total = spec.M * spec.K;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    for (; idx < total; idx += stride) {
        uint64_t m = idx / spec.K;
        uint64_t k = idx % spec.K;
        int32_t xv = load_int_elem(x, idx, spec.x_dt);
        int32_t xzp = 0;
        if (spec.xz_kind != ACT_PARAM_NONE) {
            uint64_t xz_idx = act_param_index(spec.xz_kind, spec.xz_col_blk, spec.xz_num_col_blks, m, k);
            xzp = load_int_elem(x_zp, xz_idx, spec.xz_dt);
        }
        float xs = 1.0f;
        if (spec.xs_kind != ACT_PARAM_NONE) {
            uint64_t xs_idx = act_param_index(spec.xs_kind, spec.xs_col_blk, spec.xs_num_col_blks, m, k);
            xs = load_any_f32(x_scale, xs_idx, spec.xs_dt);
        }
        store_float_elem(out, idx, out_dt, static_cast<float>(xv - xzp) * xs);
    }
}

// ============================================================================
// 5. FusedQuantizedDense — QuantGGML (Float X & Pre-Quantized Q8_0 / Q8_K X)
//    + Fast Warp-Per-Block Dequantization for Prefill / Batch cuBLAS GEMM
// ============================================================================

// Warp-per-GGML-block dequantizer: 32 threads cooperate on one GGML block, hoisting block
// headers (d, dmin, qh) and writing coalesced elements into out[n * K + k].
extern "C" __global__ void quant_dequant_ggml_to_float(
    const uint8_t* w, uint8_t* out,
    uint64_t N, uint64_t K, uint64_t w_bytes_per_row,
    uint32_t ggml_type, uint32_t vpb, uint32_t bpb, uint32_t out_dt
) {
    uint64_t blocks_per_row = K / vpb;
    uint64_t total_blocks = N * blocks_per_row;
    uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31U;
    uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;

    for (uint64_t b = warp_id; b < total_blocks; b += num_warps) {
        uint64_t n = b / blocks_per_row;
        uint64_t blk = b % blocks_per_row;
        const uint8_t* w_blk = w + n * w_bytes_per_row + blk * bpb;
        uint64_t out_base = n * K + blk * vpb;

        switch (ggml_type) {
            case GGML_Q4_0: {
                float d = f16_to_f32(read_u16_le(w_blk));
                uint8_t byte = w_blk[2U + (lane & 15U)];
                uint32_t nib = (lane < 16U) ? (byte & 0x0FU) : (byte >> 4);
                store_float_elem(out, out_base + lane, out_dt, d * static_cast<float>(static_cast<int32_t>(nib) - 8));
                break;
            }
            case GGML_Q4_1: {
                float d = f16_to_f32(read_u16_le(w_blk));
                float m = f16_to_f32(read_u16_le(w_blk + 2U));
                uint8_t byte = w_blk[4U + (lane & 15U)];
                uint32_t nib = (lane < 16U) ? (byte & 0x0FU) : (byte >> 4);
                store_float_elem(out, out_base + lane, out_dt, d * static_cast<float>(nib) + m);
                break;
            }
            case GGML_Q5_0: {
                float d = f16_to_f32(read_u16_le(w_blk));
                uint32_t qh = read_u32_le(w_blk + 2U);
                uint32_t idx = lane & 15U;
                uint8_t byte = w_blk[6U + idx];
                uint32_t nib = (lane < 16U) ? (byte & 0x0FU) : (byte >> 4);
                uint32_t xh = (lane < 16U) ? (((qh >> idx) << 4) & 0x10U) : ((qh >> (idx + 12U)) & 0x10U);
                store_float_elem(out, out_base + lane, out_dt, d * static_cast<float>(static_cast<int32_t>(nib | xh) - 16));
                break;
            }
            case GGML_Q5_1: {
                float d = f16_to_f32(read_u16_le(w_blk));
                float m = f16_to_f32(read_u16_le(w_blk + 2U));
                uint32_t qh = read_u32_le(w_blk + 4U);
                uint32_t idx = lane & 15U;
                uint8_t byte = w_blk[8U + idx];
                uint32_t nib = (lane < 16U) ? (byte & 0x0FU) : (byte >> 4);
                uint32_t xh = (lane < 16U) ? (((qh >> idx) << 4) & 0x10U) : ((qh >> (idx + 12U)) & 0x10U);
                store_float_elem(out, out_base + lane, out_dt, d * static_cast<float>(nib | xh) + m);
                break;
            }
            case GGML_Q8_0: {
                float d = f16_to_f32(read_u16_le(w_blk));
                store_float_elem(out, out_base + lane, out_dt, d * static_cast<float>(static_cast<int8_t>(w_blk[2U + lane])));
                break;
            }
            case GGML_Q4_K: {
                float d = f16_to_f32(read_u16_le(w_blk));
                float dmin = f16_to_f32(read_u16_le(w_blk + 2U));
                for (uint32_t chunk = 0U; chunk < 4U; ++chunk) {
                    uint8_t sc0, mn0, sc1, mn1;
                    get_scale_min_k4(chunk * 2U, w_blk + 4U, sc0, mn0);
                    get_scale_min_k4(chunk * 2U + 1U, w_blk + 4U, sc1, mn1);
                    float d0 = d * static_cast<float>(sc0), m0 = dmin * static_cast<float>(mn0);
                    float d1 = d * static_cast<float>(sc1), m1 = dmin * static_cast<float>(mn1);
                    uint8_t byte = w_blk[16U + chunk * 32U + lane];
                    store_float_elem(out, out_base + chunk * 64U + lane, out_dt, d0 * static_cast<float>(byte & 0x0FU) - m0);
                    store_float_elem(out, out_base + chunk * 64U + 32U + lane, out_dt, d1 * static_cast<float>(byte >> 4) - m1);
                }
                break;
            }
            case GGML_Q6_K: {
                float d = f16_to_f32(read_u16_le(w_blk + 208U));
                for (uint32_t half = 0U; half < 2U; ++half) {
                    uint8_t ql0 = w_blk[half * 64U + lane];
                    uint8_t ql1 = w_blk[half * 64U + 32U + lane];
                    uint8_t qh = w_blk[128U + half * 32U + lane];
                    uint32_t is_base = half * 8U + (lane >> 4);
                    int32_t q0 = static_cast<int32_t>((ql0 & 0x0FU) | ((qh & 3U) << 4)) - 32;
                    int32_t q1 = static_cast<int32_t>((ql1 & 0x0FU) | (((qh >> 2) & 3U) << 4)) - 32;
                    int32_t q2 = static_cast<int32_t>((ql0 >> 4) | (((qh >> 4) & 3U) << 4)) - 32;
                    int32_t q3 = static_cast<int32_t>((ql1 >> 4) | (((qh >> 6) & 3U) << 4)) - 32;
                    float s0 = d * static_cast<float>(static_cast<int8_t>(w_blk[192U + is_base]));
                    float s1 = d * static_cast<float>(static_cast<int8_t>(w_blk[192U + is_base + 2U]));
                    float s2 = d * static_cast<float>(static_cast<int8_t>(w_blk[192U + is_base + 4U]));
                    float s3 = d * static_cast<float>(static_cast<int8_t>(w_blk[192U + is_base + 6U]));
                    store_float_elem(out, out_base + half * 128U + lane, out_dt, s0 * static_cast<float>(q0));
                    store_float_elem(out, out_base + half * 128U + 32U + lane, out_dt, s1 * static_cast<float>(q1));
                    store_float_elem(out, out_base + half * 128U + 64U + lane, out_dt, s2 * static_cast<float>(q2));
                    store_float_elem(out, out_base + half * 128U + 96U + lane, out_dt, s3 * static_cast<float>(q3));
                }
                break;
            }
            default: {
                for (uint32_t i = lane; i < vpb; i += 32U) {
                    store_float_elem(out, out_base + i, out_dt, ggml_dequant_elem(ggml_type, w_blk, i));
                }
                break;
            }
        }
    }
}

// ============================================================================
// Vectorized 128-bit GGML Dequantizer (8 contiguous elements / thread)
//   OutMode: 0 = BFloat16 (uint4), 1 = Float16 (uint4), 2 = Float32 (2x float4)
//   Requires K % vpb == 0, vpb in {32, 256}, and 16-byte aligned out pointer.
// ============================================================================

template <int OutMode>
__device__ __forceinline__ void store_dequant_vec8(uint8_t* __restrict__ out, uint64_t vec_idx, const float vals[8]) {
    if constexpr (OutMode == 0) {
        reinterpret_cast<uint4*>(out)[vec_idx] = pack_bf16x8(vals);
    } else if constexpr (OutMode == 1) {
        reinterpret_cast<uint4*>(out)[vec_idx] = pack_f16x8(vals);
    } else {
        float4* out4 = reinterpret_cast<float4*>(out);
        out4[vec_idx * 2ULL]     = make_float4(vals[0], vals[1], vals[2], vals[3]);
        out4[vec_idx * 2ULL + 1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
    }
}

template <int OutMode>
__device__ void quant_dequant_ggml_vec_impl(
    const uint8_t* __restrict__ w, uint8_t* __restrict__ out,
    uint64_t N, uint64_t K, uint64_t w_bytes_per_row,
    uint32_t ggml_type, uint32_t vpb, uint32_t bpb
) {
    const uint64_t total_vecs = (N * K) >> 3;
    const uint64_t blocks_per_row = K / static_cast<uint64_t>(vpb);
    const bool is_vpb32 = (vpb == 32U);
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    for (uint64_t v = tid; v < total_vecs; v += stride) {
        const uint64_t blk_global = is_vpb32 ? (v >> 2) : (v >> 5);
        const uint32_t sub = is_vpb32 ? (static_cast<uint32_t>(v) & 3U) : (static_cast<uint32_t>(v) & 31U);
        const uint64_t n = blk_global / blocks_per_row;
        const uint64_t blk = blk_global % blocks_per_row;
        const uint8_t* w_blk = w + n * w_bytes_per_row + blk * static_cast<uint64_t>(bpb);

        float vals[8];
        switch (ggml_type) {
            case GGML_Q8_0: {
                const float d = f16_to_f32(read_u16_le(w_blk));
                const uint8_t* qs = w_blk + 2U + sub * 8U;
                if ((reinterpret_cast<uintptr_t>(qs) & 1U) == 0U) {
                    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(qs);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint16_t pair = q16[j];
                        vals[j * 2]     = d * static_cast<float>(static_cast<int8_t>(pair & 0xFFU));
                        vals[j * 2 + 1] = d * static_cast<float>(static_cast<int8_t>(pair >> 8));
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        vals[j] = d * static_cast<float>(static_cast<int8_t>(qs[j]));
                    }
                }
                break;
            }
            case GGML_Q4_0: {
                const float d = f16_to_f32(read_u16_le(w_blk));
                const uint32_t shift = (sub >= 2U) ? 4U : 0U;
                const uint8_t* qs = w_blk + 2U + (sub & 1U) * 8U;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t nib = (qs[j] >> shift) & 0x0FU;
                    vals[j] = d * static_cast<float>(static_cast<int32_t>(nib) - 8);
                }
                break;
            }
            case GGML_Q4_1: {
                const float d = f16_to_f32(read_u16_le(w_blk));
                const float m = f16_to_f32(read_u16_le(w_blk + 2U));
                const uint32_t shift = (sub >= 2U) ? 4U : 0U;
                const uint8_t* qs = w_blk + 4U + (sub & 1U) * 8U;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t nib = (qs[j] >> shift) & 0x0FU;
                    vals[j] = d * static_cast<float>(nib) + m;
                }
                break;
            }
            case GGML_Q5_0: {
                const float d = f16_to_f32(read_u16_le(w_blk));
                const uint32_t qh = read_u32_le(w_blk + 2U);
                const uint32_t is_hi = (sub >= 2U) ? 1U : 0U;
                const uint32_t shift = is_hi * 4U;
                const uint32_t qh_base = sub * 8U;
                const uint8_t* qs = w_blk + 6U + (sub & 1U) * 8U;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t nib = (qs[j] >> shift) & 0x0FU;
                    uint32_t hb = ((qh >> (qh_base + j)) & 1U) << 4;
                    vals[j] = d * static_cast<float>(static_cast<int32_t>(nib | hb) - 16);
                }
                break;
            }
            case GGML_Q5_1: {
                const float d = f16_to_f32(read_u16_le(w_blk));
                const float m = f16_to_f32(read_u16_le(w_blk + 2U));
                const uint32_t qh = read_u32_le(w_blk + 4U);
                const uint32_t is_hi = (sub >= 2U) ? 1U : 0U;
                const uint32_t shift = is_hi * 4U;
                const uint32_t qh_base = sub * 8U;
                const uint8_t* qs = w_blk + 8U + (sub & 1U) * 8U;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t nib = (qs[j] >> shift) & 0x0FU;
                    uint32_t hb = ((qh >> (qh_base + j)) & 1U) << 4;
                    vals[j] = d * static_cast<float>(nib | hb) + m;
                }
                break;
            }
            case GGML_IQ4_NL: {
                const float d = f16_to_f32(read_u16_le(w_blk));
                const uint32_t shift = (sub >= 2U) ? 4U : 0U;
                const uint8_t* qs = w_blk + 2U + (sub & 1U) * 8U;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t nib = (qs[j] >> shift) & 0x0FU;
                    vals[j] = d * static_cast<float>(kIQ4NLLUT[nib]);
                }
                break;
            }
            case GGML_Q4_K: {
                const float d = f16_to_f32(read_u16_le(w_blk));
                const float dmin = f16_to_f32(read_u16_le(w_blk + 2U));
                const uint32_t chunk = sub >> 3;
                const uint32_t is_hi = (sub >> 2) & 1U;
                const uint32_t sv = sub & 3U;
                uint8_t sc, mn;
                get_scale_min_k4(chunk * 2U + is_hi, w_blk + 4U, sc, mn);
                const float d_sc = d * static_cast<float>(sc);
                const float m_mn = dmin * static_cast<float>(mn);
                const uint32_t shift = is_hi * 4U;
                const uint8_t* qs = w_blk + 16U + chunk * 32U + sv * 8U;
                if ((reinterpret_cast<uintptr_t>(qs) & 7U) == 0U) {
                    const uint2 raw = *reinterpret_cast<const uint2*>(qs);
                    const uint32_t w0 = raw.x >> shift;
                    const uint32_t w1 = raw.y >> shift;
                    vals[0] = d_sc * static_cast<float>(w0 & 0x0FU) - m_mn;
                    vals[1] = d_sc * static_cast<float>((w0 >> 8) & 0x0FU) - m_mn;
                    vals[2] = d_sc * static_cast<float>((w0 >> 16) & 0x0FU) - m_mn;
                    vals[3] = d_sc * static_cast<float>((w0 >> 24) & 0x0FU) - m_mn;
                    vals[4] = d_sc * static_cast<float>(w1 & 0x0FU) - m_mn;
                    vals[5] = d_sc * static_cast<float>((w1 >> 8) & 0x0FU) - m_mn;
                    vals[6] = d_sc * static_cast<float>((w1 >> 16) & 0x0FU) - m_mn;
                    vals[7] = d_sc * static_cast<float>((w1 >> 24) & 0x0FU) - m_mn;
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        uint32_t nib = (qs[j] >> shift) & 0x0FU;
                        vals[j] = d_sc * static_cast<float>(nib) - m_mn;
                    }
                }
                break;
            }
            case GGML_Q5_K: {
                const float d = f16_to_f32(read_u16_le(w_blk));
                const float dmin = f16_to_f32(read_u16_le(w_blk + 2U));
                const uint32_t chunk = sub >> 3;
                const uint32_t is_hi = (sub >> 2) & 1U;
                const uint32_t sv = sub & 3U;
                const uint32_t is = chunk * 2U + is_hi;
                uint8_t sc, mn;
                get_scale_min_k4(is, w_blk + 4U, sc, mn);
                const float d_sc = d * static_cast<float>(sc);
                const float m_mn = dmin * static_cast<float>(mn);
                const uint32_t shift = is_hi * 4U;
                const uint8_t hb_mask = static_cast<uint8_t>(1U << is);
                const uint8_t* qh = w_blk + 16U + sv * 8U;
                const uint8_t* qs = w_blk + 48U + chunk * 32U + sv * 8U;
                if ((reinterpret_cast<uintptr_t>(qs) & 7U) == 0U && (reinterpret_cast<uintptr_t>(qh) & 7U) == 0U) {
                    const uint2 raw_s = *reinterpret_cast<const uint2*>(qs);
                    const uint2 raw_h = *reinterpret_cast<const uint2*>(qh);
                    const uint32_t s0 = raw_s.x >> shift, s1 = raw_s.y >> shift;
                    const uint32_t h0 = raw_h.x, h1 = raw_h.y;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t q0 = (s0 >> (j * 8)) & 0x0FU;
                        if (((h0 >> (j * 8)) & hb_mask) != 0U) q0 += 16U;
                        vals[j] = d_sc * static_cast<float>(q0) - m_mn;
                        uint32_t q1 = (s1 >> (j * 8)) & 0x0FU;
                        if (((h1 >> (j * 8)) & hb_mask) != 0U) q1 += 16U;
                        vals[j + 4] = d_sc * static_cast<float>(q1) - m_mn;
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        uint32_t q = (qs[j] >> shift) & 0x0FU;
                        if (qh[j] & hb_mask) q += 16U;
                        vals[j] = d_sc * static_cast<float>(q) - m_mn;
                    }
                }
                break;
            }
            case GGML_Q6_K: {
                const float d = f16_to_f32(read_u16_le(w_blk + 208U));
                const uint32_t half = sub >> 4;
                const uint32_t q_grp = (sub >> 2) & 3U;
                const uint32_t sv = sub & 3U;
                const uint32_t is = half * 8U + q_grp * 2U + (sv >> 1);
                const float sc = d * static_cast<float>(static_cast<int8_t>(w_blk[192U + is]));
                const uint32_t ql_shift = (q_grp >= 2U) ? 4U : 0U;
                const uint32_t qh_shift = q_grp * 2U;
                const uint8_t* ql = w_blk + half * 64U + (q_grp & 1U) * 32U + sv * 8U;
                const uint8_t* qh = w_blk + 128U + half * 32U + sv * 8U;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t lo4 = (ql[j] >> ql_shift) & 0x0FU;
                    uint32_t hi2 = (qh[j] >> qh_shift) & 3U;
                    int32_t q = static_cast<int32_t>(lo4 | (hi2 << 4)) - 32;
                    vals[j] = sc * static_cast<float>(q);
                }
                break;
            }
            case GGML_Q8_K: {
                const float d = read_f32_le(w_blk);
                const uint8_t* qs = w_blk + 4U + sub * 8U;
                if ((reinterpret_cast<uintptr_t>(qs) & 3U) == 0U) {
                    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(qs);
                    const uint32_t w0 = q32[0], w1 = q32[1];
                    vals[0] = d * static_cast<float>(static_cast<int8_t>(w0 & 0xFFU));
                    vals[1] = d * static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFU));
                    vals[2] = d * static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFU));
                    vals[3] = d * static_cast<float>(static_cast<int8_t>(w0 >> 24));
                    vals[4] = d * static_cast<float>(static_cast<int8_t>(w1 & 0xFFU));
                    vals[5] = d * static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFU));
                    vals[6] = d * static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFU));
                    vals[7] = d * static_cast<float>(static_cast<int8_t>(w1 >> 24));
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        vals[j] = d * static_cast<float>(static_cast<int8_t>(qs[j]));
                    }
                }
                break;
            }
            default: {
                const uint32_t base_i = sub * 8U;
                #pragma unroll
                for (uint32_t j = 0; j < 8U; ++j) {
                    vals[j] = ggml_dequant_elem(ggml_type, w_blk, base_i + j);
                }
                break;
            }
        }
        store_dequant_vec8<OutMode>(out, v, vals);
    }
}

extern "C" __global__ void quant_dequant_ggml_vec_bf16(
    const uint8_t* w, uint8_t* out,
    uint64_t N, uint64_t K, uint64_t w_bytes_per_row,
    uint32_t ggml_type, uint32_t vpb, uint32_t bpb
) {
    quant_dequant_ggml_vec_impl<0>(w, out, N, K, w_bytes_per_row, ggml_type, vpb, bpb);
}

extern "C" __global__ void quant_dequant_ggml_vec_f16(
    const uint8_t* w, uint8_t* out,
    uint64_t N, uint64_t K, uint64_t w_bytes_per_row,
    uint32_t ggml_type, uint32_t vpb, uint32_t bpb
) {
    quant_dequant_ggml_vec_impl<1>(w, out, N, K, w_bytes_per_row, ggml_type, vpb, bpb);
}

extern "C" __global__ void quant_dequant_ggml_vec_f32(
    const uint8_t* w, uint8_t* out,
    uint64_t N, uint64_t K, uint64_t w_bytes_per_row,
    uint32_t ggml_type, uint32_t vpb, uint32_t bpb
) {
    quant_dequant_ggml_vec_impl<2>(w, out, N, K, w_bytes_per_row, ggml_type, vpb, bpb);
}

extern "C" __global__ void quant_dense_ggml_float(
    const uint8_t* x, const uint8_t* w,
    const uint8_t* bias,
    const uint8_t* out_scale, const uint8_t* out_zp,
    uint8_t* out, QuantDenseSpec spec
) {
    uint64_t total_out = spec.M * spec.N;
    uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31U;
    uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    uint64_t num_blocks = spec.K / spec.vpb;

    for (uint64_t mn = warp_id; mn < total_out; mn += num_warps) {
        uint64_t m = mn / spec.N;
        uint64_t n = mn % spec.N;
        float acc = 0.0f;
        const uint8_t* w_row = w + n * spec.w_bytes_per_row;
        uint64_t x_row_base = m * spec.K;

        switch (spec.ggml_w_type) {
            case GGML_Q4_0:
                for (uint64_t blk = 0ULL; blk < num_blocks; ++blk) {
                    const uint8_t* w_blk = w_row + blk * 18ULL;
                    float d = f16_to_f32(read_u16_le(w_blk));
                    uint8_t byte = w_blk[2U + (lane & 15U)];
                    uint32_t nib = (lane < 16U) ? (byte & 0x0FU) : (byte >> 4);
                    float xv = load_any_f32(x, x_row_base + blk * 32ULL + lane, spec.x_dt);
                    acc += xv * (d * static_cast<float>(static_cast<int32_t>(nib) - 8));
                }
                break;
            case GGML_Q8_0:
                for (uint64_t blk = 0ULL; blk < num_blocks; ++blk) {
                    const uint8_t* w_blk = w_row + blk * 34ULL;
                    float d = f16_to_f32(read_u16_le(w_blk));
                    float xv = load_any_f32(x, x_row_base + blk * 32ULL + lane, spec.x_dt);
                    acc += xv * (d * static_cast<float>(static_cast<int8_t>(w_blk[2U + lane])));
                }
                break;
            case GGML_Q4_K:
                for (uint64_t blk = 0ULL; blk < num_blocks; ++blk) {
                    const uint8_t* w_blk = w_row + blk * 144ULL;
                    float d = f16_to_f32(read_u16_le(w_blk));
                    float dmin = f16_to_f32(read_u16_le(w_blk + 2U));
                    uint64_t k_base = x_row_base + blk * 256ULL;
                    for (uint32_t chunk = 0U; chunk < 4U; ++chunk) {
                        uint8_t sc0, mn0, sc1, mn1;
                        get_scale_min_k4(chunk * 2U, w_blk + 4U, sc0, mn0);
                        get_scale_min_k4(chunk * 2U + 1U, w_blk + 4U, sc1, mn1);
                        uint8_t byte = w_blk[16U + chunk * 32U + lane];
                        float w0 = d * static_cast<float>(sc0) * static_cast<float>(byte & 0x0FU) - dmin * static_cast<float>(mn0);
                        float w1 = d * static_cast<float>(sc1) * static_cast<float>(byte >> 4) - dmin * static_cast<float>(mn1);
                        acc += load_any_f32(x, k_base + chunk * 64U + lane, spec.x_dt) * w0;
                        acc += load_any_f32(x, k_base + chunk * 64U + 32U + lane, spec.x_dt) * w1;
                    }
                }
                break;
            case GGML_Q6_K:
                for (uint64_t blk = 0ULL; blk < num_blocks; ++blk) {
                    const uint8_t* w_blk = w_row + blk * 210ULL;
                    float d = f16_to_f32(read_u16_le(w_blk + 208U));
                    uint64_t k_base = x_row_base + blk * 256ULL;
                    for (uint32_t half = 0U; half < 2U; ++half) {
                        uint8_t ql0 = w_blk[half * 64U + lane];
                        uint8_t ql1 = w_blk[half * 64U + 32U + lane];
                        uint8_t qh = w_blk[128U + half * 32U + lane];
                        uint32_t is_base = half * 8U + (lane >> 4);
                        int32_t q0 = static_cast<int32_t>((ql0 & 0x0FU) | ((qh & 3U) << 4)) - 32;
                        int32_t q1 = static_cast<int32_t>((ql1 & 0x0FU) | (((qh >> 2) & 3U) << 4)) - 32;
                        int32_t q2 = static_cast<int32_t>((ql0 >> 4) | (((qh >> 4) & 3U) << 4)) - 32;
                        int32_t q3 = static_cast<int32_t>((ql1 >> 4) | (((qh >> 6) & 3U) << 4)) - 32;
                        float s0 = d * static_cast<float>(static_cast<int8_t>(w_blk[192U + is_base]));
                        float s1 = d * static_cast<float>(static_cast<int8_t>(w_blk[192U + is_base + 2U]));
                        float s2 = d * static_cast<float>(static_cast<int8_t>(w_blk[192U + is_base + 4U]));
                        float s3 = d * static_cast<float>(static_cast<int8_t>(w_blk[192U + is_base + 6U]));
                        acc += load_any_f32(x, k_base + half * 128U + lane, spec.x_dt) * (s0 * static_cast<float>(q0));
                        acc += load_any_f32(x, k_base + half * 128U + 32U + lane, spec.x_dt) * (s1 * static_cast<float>(q1));
                        acc += load_any_f32(x, k_base + half * 128U + 64U + lane, spec.x_dt) * (s2 * static_cast<float>(q2));
                        acc += load_any_f32(x, k_base + half * 128U + 96U + lane, spec.x_dt) * (s3 * static_cast<float>(q3));
                    }
                }
                break;
            default:
                for (uint64_t blk = 0ULL; blk < num_blocks; ++blk) {
                    const uint8_t* w_blk = w_row + blk * spec.bpb_w;
                    uint64_t k_base = blk * spec.vpb;
                    for (uint32_t i = lane; i < spec.vpb; i += 32U) {
                        float xv = load_any_f32(x, x_row_base + k_base + i, spec.x_dt);
                        float wv = ggml_dequant_elem(spec.ggml_w_type, w_blk, i);
                        acc += xv * wv;
                    }
                }
                break;
        }

        acc = warp_sum_f32(acc);
        if (lane == 0U) {
            if (spec.has_bias) {
                acc += load_any_f32(bias, n, spec.bias_dt);
            }
            store_qd_output(out, m, n, acc, out_scale, out_zp, spec);
        }
    }
}

// Q8_1 block (40 bytes, 8-byte aligned): dynamic 8-bit activation quantization for DP4A MMVQ.
// Keeping 8-byte alignment ensures qs[0..31] (at offset 8) supports aligned 64-bit int2 loads.
struct __align__(8) BlockQ8_1 {
    float d;
    float s; // d * sum(qs[0..31])
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_1) == 40, "BlockQ8_1 size must match blockQ8_1Bytes in exec_quant.go");

// Quantize x[M, K] (K % 32 == 0) into M * (K/32) Q8_1 blocks (1 warp per 32-element block).
extern "C" __global__ void quant_x_to_q8_1(
    const uint8_t* __restrict__ x,
    BlockQ8_1* __restrict__ out,
    uint64_t total_blocks,
    uint32_t x_dt
) {
    uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31U;
    uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;

    for (uint64_t blk = warp_id; blk < total_blocks; blk += num_warps) {
        float v = load_any_f32(x, blk * 32ULL + lane, x_dt);
        float amax = fabsf(v);
        for (int off = 16; off > 0; off >>= 1) {
            float other = __shfl_xor_sync(0xFFFFFFFFU, amax, off);
            if (other > amax) amax = other;
        }
        float d = amax / 127.0f;
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t q = static_cast<int32_t>(rintf(v * inv_d));
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        out[blk].qs[lane] = static_cast<int8_t>(q);

        int32_t sum_q = q;
        for (int off = 16; off > 0; off >>= 1) {
            sum_q += __shfl_xor_sync(0xFFFFFFFFU, sum_q, off);
        }
        if (lane == 0U) {
            out[blk].d = d;
            out[blk].s = d * static_cast<float>(sum_q);
        }
    }
}

// DP4A MMVQ kernel: Q8_1 activations x GGML weights (Q4_0, Q4_1, Q8_0, Q4_K) for M = 1..15 decode.
extern "C" __global__ void quant_dense_ggml_dp4a_q8_1(
    const BlockQ8_1* __restrict__ x_q8,
    const uint8_t* __restrict__ w,
    const uint8_t* bias,
    const uint8_t* out_scale, const uint8_t* out_zp,
    uint8_t* out, QuantDenseSpec spec
) {
    uint64_t total_out = spec.M * spec.N;
    uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31U;
    uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    uint64_t num_blocks = spec.K / spec.vpb;
    uint64_t q8_blocks_per_row = spec.K >> 5;

    for (uint64_t mn = warp_id; mn < total_out; mn += num_warps) {
        uint64_t m = mn / spec.N;
        uint64_t n = mn % spec.N;
        float acc = 0.0f;
        const BlockQ8_1* x_row = x_q8 + m * q8_blocks_per_row;
        const uint8_t* w_row = w + n * spec.w_bytes_per_row;

        switch (spec.ggml_w_type) {
            case GGML_Q4_0: {
                // 4 lanes per Q4_0 block -> 8 blocks processed in parallel per warp.
                uint32_t sub = lane & 3U;
                uint32_t blk_off = lane >> 2;
                for (uint64_t blk = blk_off; blk < num_blocks; blk += 8ULL) {
                    const uint8_t* w_blk = w_row + blk * 18ULL;
                    float dw = f16_to_f32(read_u16_le(w_blk));
                    uint32_t q4 = read_u32_le(w_blk + 2U + sub * 4U);
                    int32_t v_lo = static_cast<int32_t>(q4 & 0x0F0F0F0FU);
                    int32_t v_hi = static_cast<int32_t>((q4 >> 4) & 0x0F0F0F0FU);
                    const BlockQ8_1& xb = x_row[blk];
                    int32_t x_lo = *reinterpret_cast<const int32_t*>(xb.qs + sub * 4U);
                    int32_t x_hi = *reinterpret_cast<const int32_t*>(xb.qs + 16U + sub * 4U);
                    int32_t dot = __dp4a(v_lo, x_lo, __dp4a(v_hi, x_hi, 0));
                    float contrib = dw * xb.d * static_cast<float>(dot);
                    if (sub == 0U) {
                        contrib -= 8.0f * dw * xb.s;
                    }
                    acc += contrib;
                }
                break;
            }
            case GGML_Q4_1: {
                uint32_t sub = lane & 3U;
                uint32_t blk_off = lane >> 2;
                for (uint64_t blk = blk_off; blk < num_blocks; blk += 8ULL) {
                    const uint8_t* w_blk = w_row + blk * 20ULL;
                    float dw = f16_to_f32(read_u16_le(w_blk));
                    float mw = f16_to_f32(read_u16_le(w_blk + 2U));
                    uint32_t q4 = read_u32_le(w_blk + 4U + sub * 4U);
                    int32_t v_lo = static_cast<int32_t>(q4 & 0x0F0F0F0FU);
                    int32_t v_hi = static_cast<int32_t>((q4 >> 4) & 0x0F0F0F0FU);
                    const BlockQ8_1& xb = x_row[blk];
                    int32_t x_lo = *reinterpret_cast<const int32_t*>(xb.qs + sub * 4U);
                    int32_t x_hi = *reinterpret_cast<const int32_t*>(xb.qs + 16U + sub * 4U);
                    int32_t dot = __dp4a(v_lo, x_lo, __dp4a(v_hi, x_hi, 0));
                    float contrib = dw * xb.d * static_cast<float>(dot);
                    if (sub == 0U) {
                        contrib += mw * xb.s;
                    }
                    acc += contrib;
                }
                break;
            }
            case GGML_Q8_0: {
                // 8 lanes per Q8_0 block -> 4 blocks processed in parallel per warp.
                uint32_t sub = lane & 7U;
                uint32_t blk_off = lane >> 3;
                #pragma unroll 2
    for (uint64_t blk = blk_off; blk < num_blocks; blk += 4ULL) {
                    const uint8_t* w_blk = w_row + blk * 34ULL;
                    float dw = f16_to_f32(read_u16_le(w_blk));
                    int32_t w4 = static_cast<int32_t>(read_u32_le(w_blk + 2U + sub * 4U));
                    const BlockQ8_1& xb = x_row[blk];
                    int32_t x4 = *reinterpret_cast<const int32_t*>(xb.qs + sub * 4U);
                    acc += dw * xb.d * static_cast<float>(__dp4a(w4, x4, 0));
                }
                break;
            }
            case GGML_Q4_K: {
                // 4 chunks x 8 lanes = 32 lanes = 1 warp per 256-element Q4_K superblock.
                uint32_t c = lane >> 3;
                uint32_t l = lane & 7U;
                for (uint64_t blk = 0ULL; blk < num_blocks; ++blk) {
                    const uint8_t* w_blk = w_row + blk * 144ULL;
                    float d = f16_to_f32(read_u16_le(w_blk));
                    float dmin = f16_to_f32(read_u16_le(w_blk + 2U));
                    uint8_t sc0, mn0, sc1, mn1;
                    get_scale_min_k4(c * 2U, w_blk + 4U, sc0, mn0);
                    get_scale_min_k4(c * 2U + 1U, w_blk + 4U, sc1, mn1);
                    uint32_t q4 = read_u32_le(w_blk + 16U + c * 32U + l * 4U);
                    const BlockQ8_1& xb0 = x_row[blk * 8ULL + c * 2U];
                    const BlockQ8_1& xb1 = x_row[blk * 8ULL + c * 2U + 1U];
                    int32_t x0 = *reinterpret_cast<const int32_t*>(xb0.qs + l * 4U);
                    int32_t x1 = *reinterpret_cast<const int32_t*>(xb1.qs + l * 4U);
                    int32_t dot0 = __dp4a(static_cast<int32_t>(q4 & 0x0F0F0F0FU), x0, 0);
                    int32_t dot1 = __dp4a(static_cast<int32_t>((q4 >> 4) & 0x0F0F0F0FU), x1, 0);
                    acc += d * (static_cast<float>(sc0) * xb0.d * static_cast<float>(dot0) +
                                static_cast<float>(sc1) * xb1.d * static_cast<float>(dot1));
                    if (l == 0U) {
                        acc -= dmin * (static_cast<float>(mn0) * xb0.s + static_cast<float>(mn1) * xb1.s);
                    }
                }
                break;
            }
        }

        acc = warp_sum_f32(acc);
        if (lane == 0U) {
            if (spec.has_bias) {
                acc += load_any_f32(bias, n, spec.bias_dt);
            }
            store_qd_output(out, m, n, acc, out_scale, out_zp, spec);
        }
    }
}

// ============================================================================
// 5b. High-Bandwidth M=1 Specialized DP4A MMVQ Kernels (Q4_K, Q8_0, Q4_0, Q4_1)
//     - Aligned 64-bit uint2/int2 (Q4_K) and branch-free 2-byte/4-byte aligned loads
//     - Direct Multi-Output (FusedMultiDense) variant avoiding split kernel launches
// ============================================================================

struct __align__(8) QuantMMVQMultiOut {
    uint64_t out_ptrs[4];
    uint64_t bias_ptrs[4];
    uint64_t offsets[4];
    uint64_t dims[4];
    uint32_t count;
    uint32_t has_bias;
};

__device__ __forceinline__ uint32_t mmvq_load_u32_align2(const uint8_t* p) {
    // Branch-free 2-byte aligned 32-bit load (zero warp divergence on odd/even 34B Q8_0 / 18B Q4_0 blocks).
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16);
}

__device__ __forceinline__ void mmvq_q4k_scales_branchless(
    const uint8_t* w_blk, uint32_t c,
    uint32_t& sc0, uint32_t& mn0, uint32_t& sc1, uint32_t& mn1
) {
    const uint32_t* sc32 = reinterpret_cast<const uint32_t*>(w_blk + 4U);
    uint32_t u0 = sc32[0];
    uint32_t u1 = sc32[1];
    uint32_t u2 = sc32[2];
    uint32_t sh = (c & 1U) * 16U;
    uint32_t is_hi = c >> 1;
    uint32_t u0s = u0 >> sh;
    uint32_t u1s = u1 >> sh;
    uint32_t u2s = u2 >> sh;
    uint32_t s_lo0 = u0s & 63U;
    uint32_t s_lo1 = (u0s >> 8) & 63U;
    uint32_t m_lo0 = u1s & 63U;
    uint32_t m_lo1 = (u1s >> 8) & 63U;
    uint32_t b8 = u2s & 0xFFU;
    uint32_t b9 = (u2s >> 8) & 0xFFU;
    uint32_t s_hi0 = (b8 & 0x0FU) | ((u0s & 0xC0U) >> 2);
    uint32_t m_hi0 = (b8 >> 4)    | ((u1s & 0xC0U) >> 2);
    uint32_t s_hi1 = (b9 & 0x0FU) | (((u0s >> 8) & 0xC0U) >> 2);
    uint32_t m_hi1 = (b9 >> 4)    | (((u1s >> 8) & 0xC0U) >> 2);
    sc0 = is_hi ? s_hi0 : s_lo0;
    sc1 = is_hi ? s_hi1 : s_lo1;
    mn0 = is_hi ? m_hi0 : m_lo0;
    mn1 = is_hi ? m_hi1 : m_lo1;
}

template <uint32_t GGMLType>
__device__ __forceinline__ float mmvq_dot_row(
    const BlockQ8_1* __restrict__ x_row,
    const uint8_t* __restrict__ w_row,
    uint64_t num_blocks,
    uint32_t lane,
    uint32_t wid = 0U,
    uint32_t row_warps = 1U
);

template <>
__device__ __forceinline__ float mmvq_dot_row<GGML_Q4_K>(
    const BlockQ8_1* __restrict__ x_row,
    const uint8_t* __restrict__ w_row,
    uint64_t num_blocks,
    uint32_t lane,
    uint32_t wid,
    uint32_t row_warps
) {
    // 8 lanes per 256-elem Q4_K superblock (4 chunks x 2 halves, 16B uint4 LDG.E.128 loads) -> 4 superblocks/warp.
    const uint32_t blk_off = wid * 4U + (lane >> 3);
    const uint64_t blk_stride = static_cast<uint64_t>(row_warps) * 4ULL;
    const uint32_t c = (lane >> 1) & 3U;
    const uint32_t half = lane & 1U;
    const uint32_t qs_off = 16U + c * 32U + half * 16U;
    float acc = 0.0f;
    #pragma unroll 2
    for (uint64_t blk = blk_off; blk < num_blocks; blk += blk_stride) {
        const uint8_t* w_blk = w_row + blk * 144ULL;
        float2 dm = __half22float2(*reinterpret_cast<const __half2*>(w_blk));
        uint32_t sc0, mn0, sc1, mn1;
        mmvq_q4k_scales_branchless(w_blk, c, sc0, mn0, sc1, mn1);
        uint4 q16 = *reinterpret_cast<const uint4*>(w_blk + qs_off);
        const BlockQ8_1& xb0 = x_row[blk * 8ULL + c * 2U];
        const BlockQ8_1& xb1 = x_row[blk * 8ULL + c * 2U + 1U];
        const int2* xp0 = reinterpret_cast<const int2*>(xb0.qs + half * 16U);
        const int2* xp1 = reinterpret_cast<const int2*>(xb1.qs + half * 16U);
        int2 x0a = xp0[0], x0b = xp0[1];
        int2 x1a = xp1[0], x1b = xp1[1];
        int32_t dot0 = __dp4a(static_cast<int32_t>(q16.x & 0x0F0F0F0FU), x0a.x,
                       __dp4a(static_cast<int32_t>(q16.y & 0x0F0F0F0FU), x0a.y,
                       __dp4a(static_cast<int32_t>(q16.z & 0x0F0F0F0FU), x0b.x,
                       __dp4a(static_cast<int32_t>(q16.w & 0x0F0F0F0FU), x0b.y, 0))));
        int32_t dot1 = __dp4a(static_cast<int32_t>((q16.x >> 4) & 0x0F0F0F0FU), x1a.x,
                       __dp4a(static_cast<int32_t>((q16.y >> 4) & 0x0F0F0F0FU), x1a.y,
                       __dp4a(static_cast<int32_t>((q16.z >> 4) & 0x0F0F0F0FU), x1b.x,
                       __dp4a(static_cast<int32_t>((q16.w >> 4) & 0x0F0F0F0FU), x1b.y, 0))));
        float term = fmaf(static_cast<float>(sc0) * xb0.d, static_cast<float>(dot0),
                          static_cast<float>(sc1) * xb1.d * static_cast<float>(dot1));
        acc = fmaf(dm.x, term, acc);
        if (half == 0U) {
            acc = fmaf(-dm.y, fmaf(static_cast<float>(mn0), xb0.s, static_cast<float>(mn1) * xb1.s), acc);
        }
    }
    return warp_sum_f32(acc);
}

// 2-row-per-warp Q4_K dot product: loads x_row once in registers and accumulates 2 weight rows
// simultaneously (doubling DRAM weight-fetch ILP and halving x_row L1/L2 traffic).
__device__ __forceinline__ void mmvq_q4k_dot_2rows(
    const BlockQ8_1* __restrict__ x_row,
    const uint8_t* __restrict__ w_row0,
    const uint8_t* __restrict__ w_row1,
    uint64_t num_blocks,
    uint32_t lane,
    float& out0,
    float& out1
) {
    const uint32_t blk_off = lane >> 3;
    const uint32_t c = (lane >> 1) & 3U;
    const uint32_t half = lane & 1U;
    const uint32_t qs_off = 16U + c * 32U + half * 16U;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    #pragma unroll 2
    for (uint64_t blk = blk_off; blk < num_blocks; blk += 4ULL) {
        const uint8_t* wb0 = w_row0 + blk * 144ULL;
        const uint8_t* wb1 = w_row1 + blk * 144ULL;
        uint4 q0 = *reinterpret_cast<const uint4*>(wb0 + qs_off);
        uint4 q1 = *reinterpret_cast<const uint4*>(wb1 + qs_off);
        float2 dm0 = __half22float2(*reinterpret_cast<const __half2*>(wb0));
        float2 dm1 = __half22float2(*reinterpret_cast<const __half2*>(wb1));
        uint32_t sc0a, mn0a, sc1a, mn1a;
        uint32_t sc0b, mn0b, sc1b, mn1b;
        mmvq_q4k_scales_branchless(wb0, c, sc0a, mn0a, sc1a, mn1a);
        mmvq_q4k_scales_branchless(wb1, c, sc0b, mn0b, sc1b, mn1b);

        const BlockQ8_1& xb0 = x_row[blk * 8ULL + c * 2U];
        const BlockQ8_1& xb1 = x_row[blk * 8ULL + c * 2U + 1U];
        const int2* xp0 = reinterpret_cast<const int2*>(xb0.qs + half * 16U);
        const int2* xp1 = reinterpret_cast<const int2*>(xb1.qs + half * 16U);
        int2 x0a = xp0[0], x0b = xp0[1];
        int2 x1a = xp1[0], x1b = xp1[1];
        float xd0 = xb0.d, xd1 = xb1.d;

        int32_t d0a = __dp4a(static_cast<int32_t>(q0.x & 0x0F0F0F0FU), x0a.x,
                      __dp4a(static_cast<int32_t>(q0.y & 0x0F0F0F0FU), x0a.y,
                      __dp4a(static_cast<int32_t>(q0.z & 0x0F0F0F0FU), x0b.x,
                      __dp4a(static_cast<int32_t>(q0.w & 0x0F0F0F0FU), x0b.y, 0))));
        int32_t d1a = __dp4a(static_cast<int32_t>((q0.x >> 4) & 0x0F0F0F0FU), x1a.x,
                      __dp4a(static_cast<int32_t>((q0.y >> 4) & 0x0F0F0F0FU), x1a.y,
                      __dp4a(static_cast<int32_t>((q0.z >> 4) & 0x0F0F0F0FU), x1b.x,
                      __dp4a(static_cast<int32_t>((q0.w >> 4) & 0x0F0F0F0FU), x1b.y, 0))));
        float t0 = fmaf(static_cast<float>(sc0a) * xd0, static_cast<float>(d0a),
                        static_cast<float>(sc1a) * xd1 * static_cast<float>(d1a));
        acc0 = fmaf(dm0.x, t0, acc0);

        int32_t d0b = __dp4a(static_cast<int32_t>(q1.x & 0x0F0F0F0FU), x0a.x,
                      __dp4a(static_cast<int32_t>(q1.y & 0x0F0F0F0FU), x0a.y,
                      __dp4a(static_cast<int32_t>(q1.z & 0x0F0F0F0FU), x0b.x,
                      __dp4a(static_cast<int32_t>(q1.w & 0x0F0F0F0FU), x0b.y, 0))));
        int32_t d1b = __dp4a(static_cast<int32_t>((q1.x >> 4) & 0x0F0F0F0FU), x1a.x,
                      __dp4a(static_cast<int32_t>((q1.y >> 4) & 0x0F0F0F0FU), x1a.y,
                      __dp4a(static_cast<int32_t>((q1.z >> 4) & 0x0F0F0F0FU), x1b.x,
                      __dp4a(static_cast<int32_t>((q1.w >> 4) & 0x0F0F0F0FU), x1b.y, 0))));
        float t1 = fmaf(static_cast<float>(sc0b) * xd0, static_cast<float>(d0b),
                        static_cast<float>(sc1b) * xd1 * static_cast<float>(d1b));
        acc1 = fmaf(dm1.x, t1, acc1);

        if (half == 0U) {
            float xs0 = xb0.s, xs1 = xb1.s;
            acc0 = fmaf(-dm0.y, fmaf(static_cast<float>(mn0a), xs0, static_cast<float>(mn1a) * xs1), acc0);
            acc1 = fmaf(-dm1.y, fmaf(static_cast<float>(mn0b), xs0, static_cast<float>(mn1b) * xs1), acc1);
        }
    }
    out0 = warp_sum_f32(acc0);
    out1 = warp_sum_f32(acc1);
}

template <>
__device__ __forceinline__ float mmvq_dot_row<GGML_Q8_0>(
    const BlockQ8_1* __restrict__ x_row,
    const uint8_t* __restrict__ w_row,
    uint64_t num_blocks,
    uint32_t lane,
    uint32_t wid,
    uint32_t row_warps
) {
    // 8 lanes per 32-elem Q8_0 block (branch-free 2x uint16_t loads, 100% coalesced 136B/warp) -> 4 blocks/warp.
    uint32_t sub = lane & 7U;
    uint32_t blk_off = wid * 4U + (lane >> 3);
    uint64_t blk_stride = static_cast<uint64_t>(row_warps) * 4ULL;
    float acc = 0.0f;
    #pragma unroll 2
    for (uint64_t blk = blk_off; blk < num_blocks; blk += blk_stride) {
        const uint8_t* w_blk = w_row + blk * 34ULL;
        float dw = f16_to_f32(*reinterpret_cast<const uint16_t*>(w_blk));
        int32_t w4 = static_cast<int32_t>(mmvq_load_u32_align2(w_blk + 2U + sub * 4U));
        const BlockQ8_1& xb = x_row[blk];
        int32_t x4 = *reinterpret_cast<const int32_t*>(xb.qs + sub * 4U);
        acc += dw * xb.d * static_cast<float>(__dp4a(w4, x4, 0));
    }
    return warp_sum_f32(acc);
}

template <>
__device__ __forceinline__ float mmvq_dot_row<GGML_Q4_0>(
    const BlockQ8_1* __restrict__ x_row,
    const uint8_t* __restrict__ w_row,
    uint64_t num_blocks,
    uint32_t lane,
    uint32_t wid,
    uint32_t row_warps
) {
    // 4 lanes per 32-elem Q4_0 block -> 8 blocks/warp.
    uint32_t sub = lane & 3U;
    uint32_t blk_off = wid * 8U + (lane >> 2);
    uint64_t blk_stride = static_cast<uint64_t>(row_warps) * 8ULL;
    float acc = 0.0f;
    #pragma unroll 2
    for (uint64_t blk = blk_off; blk < num_blocks; blk += blk_stride) {
        const uint8_t* w_blk = w_row + blk * 18ULL;
        float dw = f16_to_f32(*reinterpret_cast<const uint16_t*>(w_blk));
        uint32_t q4 = mmvq_load_u32_align2(w_blk + 2U + sub * 4U);
        int32_t v_lo = static_cast<int32_t>(q4 & 0x0F0F0F0FU);
        int32_t v_hi = static_cast<int32_t>((q4 >> 4) & 0x0F0F0F0FU);
        const BlockQ8_1& xb = x_row[blk];
        int32_t x_lo = *reinterpret_cast<const int32_t*>(xb.qs + sub * 4U);
        int32_t x_hi = *reinterpret_cast<const int32_t*>(xb.qs + 16U + sub * 4U);
        int32_t dot = __dp4a(v_lo, x_lo, __dp4a(v_hi, x_hi, 0));
        float contrib = dw * xb.d * static_cast<float>(dot);
        if (sub == 0U) {
            contrib -= 8.0f * dw * xb.s;
        }
        acc += contrib;
    }
    return warp_sum_f32(acc);
}

template <>
__device__ __forceinline__ float mmvq_dot_row<GGML_Q4_1>(
    const BlockQ8_1* __restrict__ x_row,
    const uint8_t* __restrict__ w_row,
    uint64_t num_blocks,
    uint32_t lane,
    uint32_t wid,
    uint32_t row_warps
) {
    // 4 lanes per 32-elem Q4_1 block (20 bytes, 4-byte aligned) -> 8 blocks/warp.
    uint32_t sub = lane & 3U;
    uint32_t blk_off = wid * 8U + (lane >> 2);
    uint64_t blk_stride = static_cast<uint64_t>(row_warps) * 8ULL;
    float acc = 0.0f;
    #pragma unroll 2
    for (uint64_t blk = blk_off; blk < num_blocks; blk += blk_stride) {
        const uint8_t* w_blk = w_row + blk * 20ULL;
        uint32_t dm = *reinterpret_cast<const uint32_t*>(w_blk);
        float dw = f16_to_f32(static_cast<uint16_t>(dm & 0xFFFFU));
        float mw = f16_to_f32(static_cast<uint16_t>(dm >> 16));
        uint32_t q4 = *reinterpret_cast<const uint32_t*>(w_blk + 4U + sub * 4U);
        int32_t v_lo = static_cast<int32_t>(q4 & 0x0F0F0F0FU);
        int32_t v_hi = static_cast<int32_t>((q4 >> 4) & 0x0F0F0F0FU);
        const BlockQ8_1& xb = x_row[blk];
        int32_t x_lo = *reinterpret_cast<const int32_t*>(xb.qs + sub * 4U);
        int32_t x_hi = *reinterpret_cast<const int32_t*>(xb.qs + 16U + sub * 4U);
        int32_t dot = __dp4a(v_lo, x_lo, __dp4a(v_hi, x_hi, 0));
        float contrib = dw * xb.d * static_cast<float>(dot);
        if (sub == 0U) {
            contrib += mw * xb.s;
        }
        acc += contrib;
    }
    return warp_sum_f32(acc);
}

template <>
__device__ __forceinline__ float mmvq_dot_row<GGML_Q6_K>(
    const BlockQ8_1* __restrict__ x_row,
    const uint8_t* __restrict__ w_row,
    uint64_t num_blocks,
    uint32_t lane,
    uint32_t wid,
    uint32_t row_warps
) {
    // 16 lanes per 256-elem Q6_K superblock (210B, 2-byte aligned):
    // 2 halves x 8 lanes/half, each lane processes 4 consecutive elems across 4 groups = 16 elems -> 2 superblocks/warp.
    uint32_t blk_off = wid * 2U + (lane >> 4);
    uint64_t blk_stride = static_cast<uint64_t>(row_warps) * 2ULL;
    uint32_t half = (lane >> 3) & 1U;
    uint32_t sub = lane & 7U;
    uint32_t is_base = half * 8U + (sub >> 2);
    float acc = 0.0f;
    #pragma unroll 1
    for (uint64_t blk = blk_off; blk < num_blocks; blk += blk_stride) {
        const uint8_t* w_blk = w_row + blk * 210ULL;
        float d = f16_to_f32(*reinterpret_cast<const uint16_t*>(w_blk + 208U));
        uint32_t ql0 = mmvq_load_u32_align2(w_blk + half * 64U + sub * 4U);
        uint32_t ql1 = mmvq_load_u32_align2(w_blk + half * 64U + 32U + sub * 4U);
        uint32_t qh  = mmvq_load_u32_align2(w_blk + 128U + half * 32U + sub * 4U);
        const int8_t* sc = reinterpret_cast<const int8_t*>(w_blk + 192U);
        int32_t q0 = static_cast<int32_t>((ql0 & 0x0F0F0F0FU) | ((qh & 0x03030303U) << 4));
        int32_t q1 = static_cast<int32_t>((ql1 & 0x0F0F0F0FU) | (((qh >> 2) & 0x03030303U) << 4));
        int32_t q2 = static_cast<int32_t>(((ql0 >> 4) & 0x0F0F0F0FU) | (((qh >> 4) & 0x03030303U) << 4));
        int32_t q3 = static_cast<int32_t>(((ql1 >> 4) & 0x0F0F0F0FU) | (((qh >> 6) & 0x03030303U) << 4));
        const BlockQ8_1& xb0 = x_row[blk * 8ULL + half * 4U + 0U];
        const BlockQ8_1& xb1 = x_row[blk * 8ULL + half * 4U + 1U];
        const BlockQ8_1& xb2 = x_row[blk * 8ULL + half * 4U + 2U];
        const BlockQ8_1& xb3 = x_row[blk * 8ULL + half * 4U + 3U];
        int32_t x0 = *reinterpret_cast<const int32_t*>(xb0.qs + sub * 4U);
        int32_t x1 = *reinterpret_cast<const int32_t*>(xb1.qs + sub * 4U);
        int32_t x2 = *reinterpret_cast<const int32_t*>(xb2.qs + sub * 4U);
        int32_t x3 = *reinterpret_cast<const int32_t*>(xb3.qs + sub * 4U);
        int32_t d0 = __dp4a(q0, x0, 0) - 32 * __dp4a(0x01010101, x0, 0);
        int32_t d1 = __dp4a(q1, x1, 0) - 32 * __dp4a(0x01010101, x1, 0);
        int32_t d2 = __dp4a(q2, x2, 0) - 32 * __dp4a(0x01010101, x2, 0);
        int32_t d3 = __dp4a(q3, x3, 0) - 32 * __dp4a(0x01010101, x3, 0);
        acc += d * (
            xb0.d * static_cast<float>(static_cast<int32_t>(sc[is_base]) * d0) +
            xb1.d * static_cast<float>(static_cast<int32_t>(sc[is_base + 2U]) * d1) +
            xb2.d * static_cast<float>(static_cast<int32_t>(sc[is_base + 4U]) * d2) +
            xb3.d * static_cast<float>(static_cast<int32_t>(sc[is_base + 6U]) * d3)
        );
    }
    return warp_sum_f32(acc);
}

template <uint32_t GGMLType>
__device__ __forceinline__ void mmvq_dot_2rows(
    const BlockQ8_1* __restrict__ x_row,
    const uint8_t* __restrict__ w_row0,
    const uint8_t* __restrict__ w_row1,
    uint64_t num_blocks,
    uint32_t lane,
    float& out0,
    float& out1
) {
    if constexpr (GGMLType == GGML_Q4_K) {
        mmvq_q4k_dot_2rows(x_row, w_row0, w_row1, num_blocks, lane, out0, out1);
    } else {
        out0 = mmvq_dot_row<GGMLType>(x_row, w_row0, num_blocks, lane);
        out1 = mmvq_dot_row<GGMLType>(x_row, w_row1, num_blocks, lane);
    }
}

#define DEFINE_QUANT_MMVQ_M1(SUFFIX, GGML_CONST, VPB_VAL)                                                           \
extern "C" __global__ __launch_bounds__(128, 6) void quant_mmvq_m1_##SUFFIX(                                        \
    const BlockQ8_1* __restrict__ x_row,                                                                            \
    const uint8_t* __restrict__ w,                                                                                  \
    const uint8_t* __restrict__ bias,                                                                               \
    uint8_t* __restrict__ out,                                                                                      \
    uint64_t K, uint64_t N, uint64_t w_bytes_per_row,                                                               \
    uint32_t out_dt, uint32_t bias_dt,                                                                              \
    uint32_t has_bias, uint32_t act_type                                                                            \
) {                                                                                                                 \
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;                   \
    const uint32_t lane = threadIdx.x & 31U;                                                                        \
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;                                \
    const uint64_t num_blocks = K / VPB_VAL;                                                                        \
    if constexpr (GGML_CONST == GGML_Q4_K) {                                                                        \
        for (uint64_t n0 = warp_id * 2ULL; n0 < N; n0 += num_warps * 2ULL) {                                        \
            if (n0 + 1ULL < N) {                                                                                    \
                float acc0, acc1;                                                                                   \
                mmvq_q4k_dot_2rows(x_row, w + n0 * w_bytes_per_row, w + (n0 + 1ULL) * w_bytes_per_row, num_blocks, lane, acc0, acc1); \
                if (lane == 0U) {                                                                                   \
                    if (has_bias) {                                                                                 \
                        acc0 += load_any_f32(bias, n0, bias_dt);                                                    \
                        acc1 += load_any_f32(bias, n0 + 1ULL, bias_dt);                                             \
                    }                                                                                               \
                    if (act_type != ACT_NONE) {                                                                     \
                        acc0 = q_apply_act(acc0, act_type);                                                         \
                        acc1 = q_apply_act(acc1, act_type);                                                         \
                    }                                                                                               \
                    store_float_elem(out, n0, out_dt, acc0);                                                        \
                    store_float_elem(out, n0 + 1ULL, out_dt, acc1);                                                 \
                }                                                                                                   \
            } else {                                                                                                \
                float acc = mmvq_dot_row<GGML_CONST>(x_row, w + n0 * w_bytes_per_row, num_blocks, lane);            \
                if (lane == 0U) {                                                                                   \
                    if (has_bias) acc += load_any_f32(bias, n0, bias_dt);                                           \
                    if (act_type != ACT_NONE) acc = q_apply_act(acc, act_type);                                     \
                    store_float_elem(out, n0, out_dt, acc);                                                         \
                }                                                                                                   \
            }                                                                                                       \
        }                                                                                                           \
    } else {                                                                                                        \
        for (uint64_t n = warp_id; n < N; n += num_warps) {                                                         \
            float acc = mmvq_dot_row<GGML_CONST>(x_row, w + n * w_bytes_per_row, num_blocks, lane);                 \
            if (lane == 0U) {                                                                                       \
                if (has_bias) acc += load_any_f32(bias, n, bias_dt);                                                \
                if (act_type != ACT_NONE) acc = q_apply_act(acc, act_type);                                         \
                store_float_elem(out, n, out_dt, acc);                                                              \
            }                                                                                                       \
        }                                                                                                           \
    }                                                                                                               \
}                                                                                                                   \
extern "C" __global__ __launch_bounds__(128, 6) void quant_mmvq_m1_row4_##SUFFIX(                                   \
    const BlockQ8_1* __restrict__ x_row,                                                                            \
    const uint8_t* __restrict__ w,                                                                                  \
    const uint8_t* __restrict__ bias,                                                                               \
    uint8_t* __restrict__ out,                                                                                      \
    uint64_t K, uint64_t N, uint64_t w_bytes_per_row,                                                               \
    uint32_t out_dt, uint32_t bias_dt,                                                                              \
    uint32_t has_bias, uint32_t act_type                                                                            \
) {                                                                                                                 \
    __shared__ float s_warp[4];                                                                                     \
    uint32_t wid = threadIdx.x >> 5;                                                                                \
    uint32_t lane = threadIdx.x & 31U;                                                                              \
    uint64_t num_blocks = K / VPB_VAL;                                                                              \
    for (uint64_t n = blockIdx.x; n < N; n += gridDim.x) {                                                          \
        float acc = mmvq_dot_row<GGML_CONST>(x_row, w + n * w_bytes_per_row, num_blocks, lane, wid, 4U);            \
        if (lane == 0U) s_warp[wid] = acc;                                                                          \
        __syncthreads();                                                                                            \
        if (threadIdx.x == 0U) {                                                                                    \
            float total = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);                                        \
            if (has_bias) total += load_any_f32(bias, n, bias_dt);                                                  \
            if (act_type != ACT_NONE) total = q_apply_act(total, act_type);                                         \
            store_float_elem(out, n, out_dt, total);                                                                \
        }                                                                                                           \
        if (n + gridDim.x < N) __syncthreads();                                                                     \
    }                                                                                                               \
}                                                                                                                   \
extern "C" __global__ __launch_bounds__(128, 6) void quant_mmvq_m1_gated_##SUFFIX(                                  \
    const BlockQ8_1* __restrict__ x_row,                                                                            \
    const uint8_t* __restrict__ w,                                                                                  \
    uint8_t* __restrict__ out,                                                                                      \
    uint64_t K, uint64_t half_dim, uint64_t w_bytes_per_row,                                                        \
    uint32_t out_dt, uint32_t act_type                                                                              \
) {                                                                                                                 \
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;                   \
    const uint32_t lane = threadIdx.x & 31U;                                                                        \
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;                                \
    const uint64_t num_blocks = K / VPB_VAL;                                                                        \
    const uint8_t* w_up_base = w + half_dim * w_bytes_per_row;                                                      \
    for (uint64_t n = warp_id; n < half_dim; n += num_warps) {                                                      \
        float acc_gate, acc_up;                                                                                     \
        mmvq_dot_2rows<GGML_CONST>(x_row, w + n * w_bytes_per_row, w_up_base + n * w_bytes_per_row, num_blocks, lane, acc_gate, acc_up); \
        if (lane == 0U) {                                                                                           \
            float v = q_apply_act(acc_gate, act_type) * acc_up;                                                     \
            store_float_elem(out, n, out_dt, v);                                                                    \
        }                                                                                                           \
    }                                                                                                               \
}                                                                                                                   \
extern "C" __global__ __launch_bounds__(128, 6) void quant_mmvq_m1_multi_##SUFFIX(                                  \
    const BlockQ8_1* __restrict__ x_row,                                                                            \
    const uint8_t* __restrict__ w,                                                                                  \
    QuantMMVQMultiOut mo,                                                                                           \
    uint64_t K, uint64_t total_out, uint64_t w_bytes_per_row,                                                       \
    uint32_t out_dt                                                                                                 \
) {                                                                                                                 \
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;                   \
    const uint32_t lane = threadIdx.x & 31U;                                                                        \
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;                                \
    const uint64_t num_blocks = K / VPB_VAL;                                                                        \
    auto store_multi = [&](uint64_t row_idx, float acc) {                                                           \
        for (uint32_t seg = 0U; seg < mo.count; ++seg) {                                                            \
            uint64_t off = mo.offsets[seg];                                                                         \
            uint64_t dim = mo.dims[seg];                                                                            \
            if (row_idx >= off && row_idx < off + dim) {                                                            \
                uint64_t local_n = row_idx - off;                                                                   \
                if (mo.has_bias && mo.bias_ptrs[seg] != 0ULL) {                                                     \
                    acc += load_any_f32(reinterpret_cast<const uint8_t*>(mo.bias_ptrs[seg]), local_n, out_dt);      \
                }                                                                                                   \
                store_float_elem(reinterpret_cast<uint8_t*>(mo.out_ptrs[seg]), local_n, out_dt, acc);               \
                break;                                                                                              \
            }                                                                                                       \
        }                                                                                                           \
    };                                                                                                              \
    if constexpr (GGML_CONST == GGML_Q4_K) {                                                                        \
        for (uint64_t n0 = warp_id * 2ULL; n0 < total_out; n0 += num_warps * 2ULL) {                                \
            if (n0 + 1ULL < total_out) {                                                                            \
                float acc0, acc1;                                                                                   \
                mmvq_q4k_dot_2rows(x_row, w + n0 * w_bytes_per_row, w + (n0 + 1ULL) * w_bytes_per_row, num_blocks, lane, acc0, acc1); \
                if (lane == 0U) {                                                                                   \
                    store_multi(n0, acc0);                                                                          \
                    store_multi(n0 + 1ULL, acc1);                                                                   \
                }                                                                                                   \
            } else {                                                                                                \
                float acc = mmvq_dot_row<GGML_CONST>(x_row, w + n0 * w_bytes_per_row, num_blocks, lane);            \
                if (lane == 0U) store_multi(n0, acc);                                                               \
            }                                                                                                       \
        }                                                                                                           \
    } else {                                                                                                        \
        for (uint64_t n = warp_id; n < total_out; n += num_warps) {                                                 \
            float acc = mmvq_dot_row<GGML_CONST>(x_row, w + n * w_bytes_per_row, num_blocks, lane);                 \
            if (lane == 0U) store_multi(n, acc);                                                                    \
        }                                                                                                           \
    }                                                                                                               \
}

DEFINE_QUANT_MMVQ_M1(q4_k, GGML_Q4_K, 256ULL)
DEFINE_QUANT_MMVQ_M1(q6_k, GGML_Q6_K, 256ULL)
DEFINE_QUANT_MMVQ_M1(q8_0, GGML_Q8_0, 32ULL)
DEFINE_QUANT_MMVQ_M1(q4_0, GGML_Q4_0, 32ULL)
DEFINE_QUANT_MMVQ_M1(q4_1, GGML_Q4_1, 32ULL)

// ============================================================================
// 5a-soa. High-Bandwidth 128-bit SoA Q4_K M=1 Kernels (Global SoA & In-CTA SMEM)
//         - Single 128-bit uint4 header load + 128-bit uint4 qs load per row
//         - 16-byte aligned SoA x_qs (uint4) + x_ds (float4: d0, s0, d1, s1)
//         - Dynamic-SMEM variant quantizes x in-CTA (eliminating the separate
//           quant_x_to_q8_1 kernel launch & grid barrier on moderate-N layers)
// ============================================================================

__device__ __forceinline__ void mmvq_q4k_scales_from_hdr(
    uint4 hdr, uint32_t c,
    float2& dm, uint32_t& sc0, uint32_t& mn0, uint32_t& sc1, uint32_t& mn1
) {
    dm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
    uint32_t sh = (c & 1U) * 16U;
    uint32_t is_hi = c >> 1;
    uint32_t u0s = hdr.y >> sh;
    uint32_t u1s = hdr.z >> sh;
    uint32_t u2s = hdr.w >> sh;
    uint32_t s_lo0 = u0s & 63U;
    uint32_t s_lo1 = (u0s >> 8) & 63U;
    uint32_t m_lo0 = u1s & 63U;
    uint32_t m_lo1 = (u1s >> 8) & 63U;
    uint32_t b8 = u2s & 0xFFU;
    uint32_t b9 = (u2s >> 8) & 0xFFU;
    uint32_t s_hi0 = (b8 & 0x0FU) | ((u0s & 0xC0U) >> 2);
    uint32_t m_hi0 = (b8 >> 4)    | ((u1s & 0xC0U) >> 2);
    uint32_t s_hi1 = (b9 & 0x0FU) | (((u0s >> 8) & 0xC0U) >> 2);
    uint32_t m_hi1 = (b9 >> 4)    | (((u1s >> 8) & 0xC0U) >> 2);
    sc0 = is_hi ? s_hi0 : s_lo0;
    sc1 = is_hi ? s_hi1 : s_lo1;
    mn0 = is_hi ? m_hi0 : m_lo0;
    mn1 = is_hi ? m_hi1 : m_lo1;
}

// Quantize x[1, K] (K % 32 == 0) into SoA (x_qs[K], x_ds[K/32]) globally (1 warp per 32 elems).
extern "C" __global__ void quant_x_to_q8_1_soa_m1(
    const uint8_t* __restrict__ x,
    int8_t* __restrict__ x_qs,
    float2* __restrict__ x_ds,
    uint64_t total_blocks,
    uint32_t x_dt
) {
    uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31U;
    uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    for (uint64_t blk = warp_id; blk < total_blocks; blk += num_warps) {
        float v = load_any_f32(x, blk * 32ULL + lane, x_dt);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float other = __shfl_xor_sync(0xFFFFFFFFU, amax, off);
            if (other > amax) amax = other;
        }
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t q = __float2int_rn(v * inv_d);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        x_qs[blk * 32ULL + lane] = static_cast<int8_t>(q);
        int32_t sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_q += __shfl_xor_sync(0xFFFFFFFFU, sum_q, off);
        }
        if (lane == 0U) {
            x_ds[blk] = make_float2(d, d * static_cast<float>(sum_q));
        }
    }
}

__device__ __forceinline__ float mmvq_q4k_soa_dot_row(
    const uint4* __restrict__ x_qs4,
    const float4* __restrict__ x_ds4,
    const uint8_t* __restrict__ w_row,
    uint64_t num_blocks,
    uint32_t lane,
    uint32_t wid = 0U,
    uint32_t row_warps = 1U
) {
    const uint32_t blk_off = wid * 4U + (lane >> 3);
    const uint64_t blk_stride = static_cast<uint64_t>(row_warps) * 4ULL;
    const uint32_t c = (lane >> 1) & 3U;
    const uint32_t half = lane & 1U;
    const uint32_t qs_off = 16U + c * 32U + half * 16U;
    const uint32_t xq_off = c * 4U + half;
    float acc = 0.0f;
    #pragma unroll 2
    for (uint64_t blk = blk_off; blk < num_blocks; blk += blk_stride) {
        const uint8_t* wb = w_row + blk * 144ULL;
        uint4 hdr = *reinterpret_cast<const uint4*>(wb);
        uint4 q = *reinterpret_cast<const uint4*>(wb + qs_off);
        float2 dm;
        uint32_t sc0, mn0, sc1, mn1;
        mmvq_q4k_scales_from_hdr(hdr, c, dm, sc0, mn0, sc1, mn1);

        const uint64_t xq_base = blk * 16ULL + xq_off;
        uint4 x0 = x_qs4[xq_base];
        uint4 x1 = x_qs4[xq_base + 2ULL];
        float4 xds = x_ds4[blk * 4ULL + c];

        int32_t dot0 = __dp4a(static_cast<int32_t>(q.x & 0x0F0F0F0FU), static_cast<int32_t>(x0.x),
                       __dp4a(static_cast<int32_t>(q.y & 0x0F0F0F0FU), static_cast<int32_t>(x0.y),
                       __dp4a(static_cast<int32_t>(q.z & 0x0F0F0F0FU), static_cast<int32_t>(x0.z),
                       __dp4a(static_cast<int32_t>(q.w & 0x0F0F0F0FU), static_cast<int32_t>(x0.w), 0))));
        int32_t dot1 = __dp4a(static_cast<int32_t>((q.x >> 4) & 0x0F0F0F0FU), static_cast<int32_t>(x1.x),
                       __dp4a(static_cast<int32_t>((q.y >> 4) & 0x0F0F0F0FU), static_cast<int32_t>(x1.y),
                       __dp4a(static_cast<int32_t>((q.z >> 4) & 0x0F0F0F0FU), static_cast<int32_t>(x1.z),
                       __dp4a(static_cast<int32_t>((q.w >> 4) & 0x0F0F0F0FU), static_cast<int32_t>(x1.w), 0))));
        float term = fmaf(static_cast<float>(sc0) * xds.x, static_cast<float>(dot0),
                          static_cast<float>(sc1) * xds.z * static_cast<float>(dot1));
        acc = fmaf(dm.x, term, acc);
        if (half == 0U) {
            acc = fmaf(-dm.y, fmaf(static_cast<float>(mn0), xds.y, static_cast<float>(mn1) * xds.w), acc);
        }
    }
    return warp_sum_f32(acc);
}

__device__ __forceinline__ void mmvq_q4k_soa_dot_2rows(
    const uint4* __restrict__ x_qs4,
    const float4* __restrict__ x_ds4,
    const uint8_t* __restrict__ w_row0,
    const uint8_t* __restrict__ w_row1,
    uint64_t num_blocks,
    uint32_t lane,
    float& out0,
    float& out1
) {
    const uint32_t blk_off = lane >> 3;
    const uint32_t c = (lane >> 1) & 3U;
    const uint32_t half = lane & 1U;
    const uint32_t qs_off = 16U + c * 32U + half * 16U;
    const uint32_t xq_off = c * 4U + half;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    #pragma unroll 2
    for (uint64_t blk = blk_off; blk < num_blocks; blk += 4ULL) {
        const uint8_t* wb0 = w_row0 + blk * 144ULL;
        const uint8_t* wb1 = w_row1 + blk * 144ULL;
        uint4 hdr0 = *reinterpret_cast<const uint4*>(wb0);
        uint4 hdr1 = *reinterpret_cast<const uint4*>(wb1);
        uint4 q0 = *reinterpret_cast<const uint4*>(wb0 + qs_off);
        uint4 q1 = *reinterpret_cast<const uint4*>(wb1 + qs_off);
        float2 dm0, dm1;
        uint32_t sc0a, mn0a, sc1a, mn1a;
        uint32_t sc0b, mn0b, sc1b, mn1b;
        mmvq_q4k_scales_from_hdr(hdr0, c, dm0, sc0a, mn0a, sc1a, mn1a);
        mmvq_q4k_scales_from_hdr(hdr1, c, dm1, sc0b, mn0b, sc1b, mn1b);

        const uint64_t xq_base = blk * 16ULL + xq_off;
        uint4 x0 = x_qs4[xq_base];
        uint4 x1 = x_qs4[xq_base + 2ULL];
        float4 xds = x_ds4[blk * 4ULL + c];

        int32_t d0a = __dp4a(static_cast<int32_t>(q0.x & 0x0F0F0F0FU), static_cast<int32_t>(x0.x),
                      __dp4a(static_cast<int32_t>(q0.y & 0x0F0F0F0FU), static_cast<int32_t>(x0.y),
                      __dp4a(static_cast<int32_t>(q0.z & 0x0F0F0F0FU), static_cast<int32_t>(x0.z),
                      __dp4a(static_cast<int32_t>(q0.w & 0x0F0F0F0FU), static_cast<int32_t>(x0.w), 0))));
        int32_t d1a = __dp4a(static_cast<int32_t>((q0.x >> 4) & 0x0F0F0F0FU), static_cast<int32_t>(x1.x),
                      __dp4a(static_cast<int32_t>((q0.y >> 4) & 0x0F0F0F0FU), static_cast<int32_t>(x1.y),
                      __dp4a(static_cast<int32_t>((q0.z >> 4) & 0x0F0F0F0FU), static_cast<int32_t>(x1.z),
                      __dp4a(static_cast<int32_t>((q0.w >> 4) & 0x0F0F0F0FU), static_cast<int32_t>(x1.w), 0))));
        float t0 = fmaf(static_cast<float>(sc0a) * xds.x, static_cast<float>(d0a),
                        static_cast<float>(sc1a) * xds.z * static_cast<float>(d1a));
        acc0 = fmaf(dm0.x, t0, acc0);

        int32_t d0b = __dp4a(static_cast<int32_t>(q1.x & 0x0F0F0F0FU), static_cast<int32_t>(x0.x),
                      __dp4a(static_cast<int32_t>(q1.y & 0x0F0F0F0FU), static_cast<int32_t>(x0.y),
                      __dp4a(static_cast<int32_t>(q1.z & 0x0F0F0F0FU), static_cast<int32_t>(x0.z),
                      __dp4a(static_cast<int32_t>(q1.w & 0x0F0F0F0FU), static_cast<int32_t>(x0.w), 0))));
        int32_t d1b = __dp4a(static_cast<int32_t>((q1.x >> 4) & 0x0F0F0F0FU), static_cast<int32_t>(x1.x),
                      __dp4a(static_cast<int32_t>((q1.y >> 4) & 0x0F0F0F0FU), static_cast<int32_t>(x1.y),
                      __dp4a(static_cast<int32_t>((q1.z >> 4) & 0x0F0F0F0FU), static_cast<int32_t>(x1.z),
                      __dp4a(static_cast<int32_t>((q1.w >> 4) & 0x0F0F0F0FU), static_cast<int32_t>(x1.w), 0))));
        float t1 = fmaf(static_cast<float>(sc0b) * xds.x, static_cast<float>(d0b),
                        static_cast<float>(sc1b) * xds.z * static_cast<float>(d1b));
        acc1 = fmaf(dm1.x, t1, acc1);

        if (half == 0U) {
            acc0 = fmaf(-dm0.y, fmaf(static_cast<float>(mn0a), xds.y, static_cast<float>(mn1a) * xds.w), acc0);
            acc1 = fmaf(-dm1.y, fmaf(static_cast<float>(mn0b), xds.y, static_cast<float>(mn1b) * xds.w), acc1);
        }
    }
    out0 = warp_sum_f32(acc0);
    out1 = warp_sum_f32(acc1);
}

extern "C" __global__ __launch_bounds__(128, 6) void quant_mmvq_m1_soa_q4_k(
    const uint4* __restrict__ x_qs4,
    const float4* __restrict__ x_ds4,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ bias,
    uint8_t* __restrict__ out,
    uint64_t K, uint64_t N, uint64_t w_bytes_per_row,
    uint32_t out_dt, uint32_t bias_dt,
    uint32_t has_bias, uint32_t act_type
) {
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    const uint64_t num_blocks = K >> 8;
    for (uint64_t n0 = warp_id * 2ULL; n0 < N; n0 += num_warps * 2ULL) {
        if (n0 + 1ULL < N) {
            float acc0, acc1;
            mmvq_q4k_soa_dot_2rows(x_qs4, x_ds4, w + n0 * w_bytes_per_row, w + (n0 + 1ULL) * w_bytes_per_row, num_blocks, lane, acc0, acc1);
            if (lane == 0U) {
                if (has_bias) {
                    acc0 += load_any_f32(bias, n0, bias_dt);
                    acc1 += load_any_f32(bias, n0 + 1ULL, bias_dt);
                }
                if (act_type != ACT_NONE) {
                    acc0 = q_apply_act(acc0, act_type);
                    acc1 = q_apply_act(acc1, act_type);
                }
                store_float_elem(out, n0, out_dt, acc0);
                store_float_elem(out, n0 + 1ULL, out_dt, acc1);
            }
        } else {
            float acc = mmvq_q4k_soa_dot_row(x_qs4, x_ds4, w + n0 * w_bytes_per_row, num_blocks, lane);
            if (lane == 0U) {
                if (has_bias) acc += load_any_f32(bias, n0, bias_dt);
                if (act_type != ACT_NONE) acc = q_apply_act(acc, act_type);
                store_float_elem(out, n0, out_dt, acc);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void quant_mmvq_m1_soa_gated_q4_k(
    const uint4* __restrict__ x_qs4,
    const float4* __restrict__ x_ds4,
    const uint8_t* __restrict__ w,
    uint8_t* __restrict__ out,
    uint64_t K, uint64_t half_dim, uint64_t w_bytes_per_row,
    uint32_t out_dt, uint32_t act_type
) {
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    const uint64_t num_blocks = K >> 8;
    const uint8_t* w_up_base = w + half_dim * w_bytes_per_row;
    for (uint64_t n = warp_id; n < half_dim; n += num_warps) {
        float acc_gate, acc_up;
        mmvq_q4k_soa_dot_2rows(x_qs4, x_ds4, w + n * w_bytes_per_row, w_up_base + n * w_bytes_per_row, num_blocks, lane, acc_gate, acc_up);
        if (lane == 0U) {
            store_float_elem(out, n, out_dt, q_apply_act(acc_gate, act_type) * acc_up);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void quant_mmvq_m1_soa_multi_q4_k(
    const uint4* __restrict__ x_qs4,
    const float4* __restrict__ x_ds4,
    const uint8_t* __restrict__ w,
    QuantMMVQMultiOut mo,
    uint64_t K, uint64_t total_out, uint64_t w_bytes_per_row,
    uint32_t out_dt
) {
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    const uint64_t num_blocks = K >> 8;
    auto store_multi = [&](uint64_t row_idx, float acc) {
        for (uint32_t seg = 0U; seg < mo.count; ++seg) {
            uint64_t off = mo.offsets[seg];
            uint64_t dim = mo.dims[seg];
            if (row_idx >= off && row_idx < off + dim) {
                uint64_t local_n = row_idx - off;
                if (mo.has_bias && mo.bias_ptrs[seg] != 0ULL) {
                    acc += load_any_f32(reinterpret_cast<const uint8_t*>(mo.bias_ptrs[seg]), local_n, out_dt);
                }
                store_float_elem(reinterpret_cast<uint8_t*>(mo.out_ptrs[seg]), local_n, out_dt, acc);
                break;
            }
        }
    };
    for (uint64_t n0 = warp_id * 2ULL; n0 < total_out; n0 += num_warps * 2ULL) {
        if (n0 + 1ULL < total_out) {
            float acc0, acc1;
            mmvq_q4k_soa_dot_2rows(x_qs4, x_ds4, w + n0 * w_bytes_per_row, w + (n0 + 1ULL) * w_bytes_per_row, num_blocks, lane, acc0, acc1);
            if (lane == 0U) {
                store_multi(n0, acc0);
                store_multi(n0 + 1ULL, acc1);
            }
        } else {
            float acc = mmvq_q4k_soa_dot_row(x_qs4, x_ds4, w + n0 * w_bytes_per_row, num_blocks, lane);
            if (lane == 0U) store_multi(n0, acc);
        }
    }
}

// 1-row-per-warp SoA Q4_K MMVQ for moderate-N projections (N <= 64*SMs, e.g. attn_o/ffn_down/QKV):
// doubles active warps per SM vs 2-rows/warp to hide GDDR7 DRAM latency while x stays L1/L2-resident.
extern "C" __global__ __launch_bounds__(128, 8) void quant_mmvq_m1_soa_1row_q4_k(
    const uint4* __restrict__ x_qs4,
    const float4* __restrict__ x_ds4,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ bias,
    uint8_t* __restrict__ out,
    uint64_t K, uint64_t N, uint64_t w_bytes_per_row,
    uint32_t out_dt, uint32_t bias_dt,
    uint32_t has_bias, uint32_t act_type
) {
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    const uint64_t num_blocks = K >> 8;
    for (uint64_t n = warp_id; n < N; n += num_warps) {
        float acc = mmvq_q4k_soa_dot_row(x_qs4, x_ds4, w + n * w_bytes_per_row, num_blocks, lane);
        if (lane == 0U) {
            if (has_bias) acc += load_any_f32(bias, n, bias_dt);
            if (act_type != ACT_NONE) acc = q_apply_act(acc, act_type);
            store_float_elem(out, n, out_dt, acc);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void quant_mmvq_m1_soa_multi_1row_q4_k(
    const uint4* __restrict__ x_qs4,
    const float4* __restrict__ x_ds4,
    const uint8_t* __restrict__ w,
    QuantMMVQMultiOut mo,
    uint64_t K, uint64_t total_out, uint64_t w_bytes_per_row,
    uint32_t out_dt
) {
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    const uint64_t num_blocks = K >> 8;
    for (uint64_t n = warp_id; n < total_out; n += num_warps) {
        float acc = mmvq_q4k_soa_dot_row(x_qs4, x_ds4, w + n * w_bytes_per_row, num_blocks, lane);
        if (lane == 0U) {
            for (uint32_t seg = 0U; seg < mo.count; ++seg) {
                uint64_t off = mo.offsets[seg];
                uint64_t dim = mo.dims[seg];
                if (n >= off && n < off + dim) {
                    uint64_t local_n = n - off;
                    if (mo.has_bias && mo.bias_ptrs[seg] != 0ULL) {
                        acc += load_any_f32(reinterpret_cast<const uint8_t*>(mo.bias_ptrs[seg]), local_n, out_dt);
                    }
                    store_float_elem(reinterpret_cast<uint8_t*>(mo.out_ptrs[seg]), local_n, out_dt, acc);
                    break;
                }
            }
        }
    }
}

// ============================================================================
// 5b. High-Bandwidth M=1 QuantLinear 4-bit (Uint4 / Int4) Packed Kernels
//     Keeps weights packed in 4 bits in VRAM (N x K/2 bytes, zero expansion).
//     4 lanes per 32-element sub-block (4-byte coalesced uint32_t weight load =
//     8 nibbles/lane, 128B/warp), direct L1-cached vectorized x loads (128-bit
//     uint4 for F16/BF16, 2x float4 for F32), zero integer divisions in loop.
// ============================================================================

struct QuantLinear4BitM1Spec {
    uint64_t K;
    uint64_t N;
    uint64_t ws_num_col_blks;
    uint64_t wz_num_col_blks;
    uint32_t ws_blk_shift;
    uint32_t wz_blk_shift;
    uint32_t ws_mode;   // 0=per-tensor, 1=per-row, 2=per-block
    uint32_t wz_mode;   // 0=none, 1=scalar, 2=per-row, 3=per-block
    uint32_t is_signed; // 1=Int4, 0=Uint4
    uint32_t ws_dt;
    uint32_t wz_dt;
    uint32_t out_dt;
    uint32_t bias_dt;
    uint32_t has_bias;
    uint32_t act_type;
    uint32_t _pad;
};

__device__ __forceinline__ float load_float_scale_fast(const uint8_t* __restrict__ ptr, uint64_t idx, uint32_t dt) {
    if (dt == QDT_FLOAT16) {
        return f16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    }
    if (dt == QDT_FLOAT32) {
        return reinterpret_cast<const float*>(ptr)[idx];
    }
    return bf16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
}

template <uint32_t XDT>
__device__ __forceinline__ void load_x8_f32(const uint8_t* __restrict__ x, uint64_t k_base, float xv[8]);

template <>
__device__ __forceinline__ void load_x8_f32<QDT_FLOAT16>(const uint8_t* __restrict__ x, uint64_t k_base, float xv[8]) {
    uint4 v = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(x) + k_base);
    unpack_f16x8(v, xv);
}

template <>
__device__ __forceinline__ void load_x8_f32<QDT_BFLOAT16>(const uint8_t* __restrict__ x, uint64_t k_base, float xv[8]) {
    uint4 v = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(x) + k_base);
    unpack_bf16x8(v, xv);
}

template <>
__device__ __forceinline__ void load_x8_f32<QDT_FLOAT32>(const uint8_t* __restrict__ x, uint64_t k_base, float xv[8]) {
    const float* xf = reinterpret_cast<const float*>(x) + k_base;
    float4 a = *reinterpret_cast<const float4*>(xf);
    float4 b = *reinterpret_cast<const float4*>(xf + 4);
    xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
    xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
}

template <uint32_t XDT>
__device__ __forceinline__ float linear_4bit_dot_row(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w_row,
    const uint8_t* __restrict__ w_scale,
    const uint8_t* __restrict__ w_zp,
    uint64_t n,
    const QuantLinear4BitM1Spec& spec,
    uint32_t lane,
    uint32_t wid = 0U,
    uint32_t row_warps = 1U
) {
    const uint64_t num_sub = spec.K >> 5; // K / 32
    const uint32_t sub = lane & 3U;       // 0..3 -> 8 elements (4 bytes of packed 4-bit w)
    const uint32_t blk_off = wid * 8U + (lane >> 2);
    const uint64_t blk_stride = static_cast<uint64_t>(row_warps) * 8ULL;

    const float signed_bias = spec.is_signed ? 8.0f : 0.0f;
    const uint32_t xor_mask = spec.is_signed ? 0x88888888U : 0U;

    float row_ws = 1.0f;
    if (spec.ws_mode == 0U) {
        row_ws = load_float_scale_fast(w_scale, 0ULL, spec.ws_dt);
    } else if (spec.ws_mode == 1U) {
        row_ws = load_float_scale_fast(w_scale, n, spec.ws_dt);
    }

    float row_zp = signed_bias;
    if (spec.wz_mode == 1U) {
        row_zp = load_any_f32(w_zp, 0ULL, spec.wz_dt) + signed_bias;
    } else if (spec.wz_mode == 2U) {
        row_zp = load_any_f32(w_zp, n, spec.wz_dt) + signed_bias;
    }

    const uint64_t ws_row_off = n * spec.ws_num_col_blks;
    const uint64_t wz_row_off = n * spec.wz_num_col_blks;
    const bool block_ws = (spec.ws_mode == 2U);
    const bool block_wz = (spec.wz_mode == 3U);

    float acc = 0.0f;
    #pragma unroll 2
    for (uint64_t blk = blk_off; blk < num_sub; blk += blk_stride) {
        uint32_t q4 = *reinterpret_cast<const uint32_t*>(w_row + (blk << 4) + (sub << 2)) ^ xor_mask;
        float xv[8];
        load_x8_f32<XDT>(x, (blk << 5) + (sub << 3), xv);

        float dot =
            static_cast<float>( q4        & 0x0FU) * xv[0] +
            static_cast<float>((q4 >>  4) & 0x0FU) * xv[1] +
            static_cast<float>((q4 >>  8) & 0x0FU) * xv[2] +
            static_cast<float>((q4 >> 12) & 0x0FU) * xv[3] +
            static_cast<float>((q4 >> 16) & 0x0FU) * xv[4] +
            static_cast<float>((q4 >> 20) & 0x0FU) * xv[5] +
            static_cast<float>((q4 >> 24) & 0x0FU) * xv[6] +
            static_cast<float>((q4 >> 28) & 0x0FU) * xv[7];

        float eff_zp = row_zp;
        if (block_wz) {
            eff_zp = load_any_f32(w_zp, wz_row_off + (blk >> spec.wz_blk_shift), spec.wz_dt) + signed_bias;
        }
        if (eff_zp != 0.0f) {
            float sx = ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
            dot = __fmaf_rn(-eff_zp, sx, dot);
        }

        if (block_ws) {
            float ws = load_float_scale_fast(w_scale, ws_row_off + (blk >> spec.ws_blk_shift), spec.ws_dt);
            acc = __fmaf_rn(ws, dot, acc);
        } else {
            acc += dot;
        }
    }
    if (!block_ws) {
        acc *= row_ws;
    }
    return warp_sum_f32(acc);
}

// Fast 4-bit nibble dot product using IEEE FP16 magic exponent (0x6400 -> 1024.0 + u)
// so zero-point subtraction folds into a single __hsub2 (zero I2F, zero sx sum),
// while accumulating in full FP32 (zero FP16 overflow risk).
template <uint32_t XDT>
__device__ __forceinline__ float dot8_q4_h2magic_f32(
    uint32_t q4,
    const uint8_t* __restrict__ x,
    uint64_t k_base,
    __half2 h2_bias
) {
    float xv[8];
    load_x8_f32<XDT>(x, k_base, xv);
    __half2 h04, h15, h26, h37;
    uint32_t u04 = ( q4        & 0x000F000FU) | 0x64006400U;
    uint32_t u15 = ((q4 >>  4) & 0x000F000FU) | 0x64006400U;
    uint32_t u26 = ((q4 >>  8) & 0x000F000FU) | 0x64006400U;
    uint32_t u37 = ((q4 >> 12) & 0x000F000FU) | 0x64006400U;
    *reinterpret_cast<uint32_t*>(&h04) = u04;
    *reinterpret_cast<uint32_t*>(&h15) = u15;
    *reinterpret_cast<uint32_t*>(&h26) = u26;
    *reinterpret_cast<uint32_t*>(&h37) = u37;
    float2 f04 = __half22float2(__hsub2(h04, h2_bias));
    float2 f15 = __half22float2(__hsub2(h15, h2_bias));
    float2 f26 = __half22float2(__hsub2(h26, h2_bias));
    float2 f37 = __half22float2(__hsub2(h37, h2_bias));
    float d0 = __fmaf_rn(f04.x, xv[0], f04.y * xv[4]);
    float d1 = __fmaf_rn(f15.x, xv[1], f15.y * xv[5]);
    float d2 = __fmaf_rn(f26.x, xv[2], f26.y * xv[6]);
    float d3 = __fmaf_rn(f37.x, xv[3], f37.y * xv[7]);
    return (d0 + d1) + (d2 + d3);
}

// Specialized zero-branch inner loop for group_size=32, Float16 per-block scales, and
// constant integer zero-point (wz_mode in {0, 1} with integer wz_dt).
// Uses 64-bit coalesced uint2 weight loads (2 lanes per 32-element block, 512 elements/warp/iter).
template <uint32_t XDT>
__device__ __forceinline__ float linear_4bit_dot_row_g32_f16s(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w_row,
    const uint16_t* __restrict__ ws_row,
    uint64_t num_sub,
    uint32_t xor_mask,
    __half2 h2_bias,
    uint32_t lane,
    uint32_t wid = 0U,
    uint32_t row_warps = 1U
) {
    const uint32_t sub = lane & 1U;
    const uint32_t blk_off = wid * 16U + (lane >> 1);
    const uint64_t blk_stride = static_cast<uint64_t>(row_warps) * 16ULL;

    float acc = 0.0f;
    #pragma unroll 2
    for (uint64_t blk = blk_off; blk < num_sub; blk += blk_stride) {
        uint2 q8 = *reinterpret_cast<const uint2*>(w_row + (blk << 4) + (sub << 3));
        float ws = f16_to_f32(ws_row[blk]);
        uint64_t k_base = (blk << 5) + (sub << 4);
        float d = dot8_q4_h2magic_f32<XDT>(q8.x ^ xor_mask, x, k_base, h2_bias) +
                  dot8_q4_h2magic_f32<XDT>(q8.y ^ xor_mask, x, k_base + 8ULL, h2_bias);
        acc = __fmaf_rn(ws, d, acc);
    }
    return warp_sum_f32(acc);
}

struct __align__(8) QuantLinear4BitM1MultiSpec {
    uint64_t w_ptrs[4];
    uint64_t ws_ptrs[4];
    uint64_t wz_ptrs[4];
    uint64_t bias_ptrs[4];
    uint64_t out_ptrs[4];
    uint64_t offsets[4];
    uint64_t dims[4];
    uint64_t K;
    uint64_t total_out;
    uint64_t ws_num_col_blks;
    uint64_t wz_num_col_blks;
    uint32_t count;
    uint32_t ws_blk_shift;
    uint32_t wz_blk_shift;
    uint32_t ws_mode;
    uint32_t wz_mode;
    uint32_t is_signed;
    uint32_t ws_dt;
    uint32_t wz_dt;
    uint32_t out_dt;
    uint32_t bias_dt;
    uint32_t has_bias;
    uint32_t act_type;
};
static_assert(sizeof(QuantLinear4BitM1MultiSpec) == 304, "QuantLinear4BitM1MultiSpec size mismatch");

template <uint32_t XDT>
__device__ __forceinline__ void quant_linear_4bit_m1_multi_impl(
    const uint8_t* __restrict__ x,
    const QuantLinear4BitM1MultiSpec& ms
) {
    uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31U;
    uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    uint64_t w_row_bytes = ms.K >> 1;
    QuantLinear4BitM1Spec spec;
    spec.K = ms.K;
    spec.N = 0ULL;
    spec.ws_num_col_blks = ms.ws_num_col_blks;
    spec.wz_num_col_blks = ms.wz_num_col_blks;
    spec.ws_blk_shift = ms.ws_blk_shift;
    spec.wz_blk_shift = ms.wz_blk_shift;
    spec.ws_mode = ms.ws_mode;
    spec.wz_mode = ms.wz_mode;
    spec.is_signed = ms.is_signed;
    spec.ws_dt = ms.ws_dt;
    spec.wz_dt = ms.wz_dt;
    spec.out_dt = ms.out_dt;
    spec.bias_dt = ms.bias_dt;
    spec.has_bias = ms.has_bias;
    spec.act_type = ms.act_type;
    spec._pad = 0U;
    for (uint64_t n = warp_id; n < ms.total_out; n += num_warps) {
        uint32_t seg = 0U;
        uint64_t local_n = n;
        #pragma unroll
        for (uint32_t s = 0U; s < 4U; ++s) {
            if (s < ms.count) {
                uint64_t off = ms.offsets[s];
                if (n >= off && n < off + ms.dims[s]) {
                    seg = s;
                    local_n = n - off;
                }
            }
        }
        const uint8_t* w_row = reinterpret_cast<const uint8_t*>(ms.w_ptrs[seg]) + local_n * w_row_bytes;
        const uint8_t* ws = reinterpret_cast<const uint8_t*>(ms.ws_ptrs[seg]);
        const uint8_t* wz = reinterpret_cast<const uint8_t*>(ms.wz_ptrs[seg]);
        float acc = linear_4bit_dot_row<XDT>(x, w_row, ws, wz, local_n, spec, lane);
        if (lane == 0U) {
            if (ms.has_bias && ms.bias_ptrs[seg] != 0ULL) {
                acc += load_any_f32(reinterpret_cast<const uint8_t*>(ms.bias_ptrs[seg]), local_n, ms.bias_dt);
            }
            if (ms.act_type != ACT_NONE) acc = q_apply_act(acc, ms.act_type);
            store_float_elem(reinterpret_cast<uint8_t*>(ms.out_ptrs[seg]), local_n, ms.out_dt, acc);
        }
    }
}

#define DEFINE_QUANT_LINEAR_4BIT_M1(SUFFIX, XDT_CONST)                                                      \
extern "C" __global__ __launch_bounds__(128, 4) void quant_linear_4bit_m1_##SUFFIX(                         \
    const uint8_t* __restrict__ x,                                                                          \
    const uint8_t* __restrict__ w,                                                                          \
    const uint8_t* __restrict__ w_scale,                                                                    \
    const uint8_t* __restrict__ w_zp,                                                                       \
    const uint8_t* __restrict__ bias,                                                                       \
    uint8_t* __restrict__ out,                                                                              \
    QuantLinear4BitM1Spec spec                                                                              \
) {                                                                                                         \
    uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;                 \
    uint32_t lane = threadIdx.x & 31U;                                                                      \
    uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;                              \
    uint64_t w_row_bytes = spec.K >> 1;                                                                     \
    for (uint64_t n = warp_id; n < spec.N; n += num_warps) {                                                \
        float acc = linear_4bit_dot_row<XDT_CONST>(                                                         \
            x, w + n * w_row_bytes, w_scale, w_zp, n, spec, lane);                                          \
        if (lane == 0U) {                                                                                   \
            if (spec.has_bias) acc += load_any_f32(bias, n, spec.bias_dt);                                  \
            if (spec.act_type != ACT_NONE) acc = q_apply_act(acc, spec.act_type);                           \
            store_float_elem(out, n, spec.out_dt, acc);                                                     \
        }                                                                                                   \
    }                                                                                                       \
}                                                                                                           \
extern "C" __global__ __launch_bounds__(128, 4) void quant_linear_4bit_m1_row4_##SUFFIX(                    \
    const uint8_t* __restrict__ x,                                                                          \
    const uint8_t* __restrict__ w,                                                                          \
    const uint8_t* __restrict__ w_scale,                                                                    \
    const uint8_t* __restrict__ w_zp,                                                                       \
    const uint8_t* __restrict__ bias,                                                                       \
    uint8_t* __restrict__ out,                                                                              \
    QuantLinear4BitM1Spec spec                                                                              \
) {                                                                                                         \
    __shared__ float s_warp[4];                                                                             \
    uint32_t wid = threadIdx.x >> 5;                                                                        \
    uint32_t lane = threadIdx.x & 31U;                                                                      \
    uint64_t w_row_bytes = spec.K >> 1;                                                                     \
    for (uint64_t n = blockIdx.x; n < spec.N; n += gridDim.x) {                                             \
        float acc = linear_4bit_dot_row<XDT_CONST>(                                                         \
            x, w + n * w_row_bytes, w_scale, w_zp, n, spec, lane, wid, 4U);                                 \
        if (lane == 0U) s_warp[wid] = acc;                                                                  \
        __syncthreads();                                                                                    \
        if (threadIdx.x == 0U) {                                                                            \
            float total = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];                                    \
            if (spec.has_bias) total += load_any_f32(bias, n, spec.bias_dt);                                \
            if (spec.act_type != ACT_NONE) total = q_apply_act(total, spec.act_type);                       \
            store_float_elem(out, n, spec.out_dt, total);                                                   \
        }                                                                                                   \
        if (n + gridDim.x < spec.N) __syncthreads();                                                        \
    }                                                                                                       \
}                                                                                                           \
extern "C" __global__ __launch_bounds__(128, 4) void quant_linear_4bit_m1_multi_##SUFFIX(                   \
    const uint8_t* __restrict__ x,                                                                          \
    QuantLinear4BitM1MultiSpec ms                                                                           \
) {                                                                                                         \
    quant_linear_4bit_m1_multi_impl<XDT_CONST>(x, ms);                                                      \
}                                                                                                           \
extern "C" __global__ __launch_bounds__(128, 6) void quant_linear_4bit_m1_g32_f16s_##SUFFIX(                \
    const uint8_t* __restrict__ x,                                                                          \
    const uint8_t* __restrict__ w,                                                                          \
    const uint16_t* __restrict__ w_scale,                                                                   \
    const uint8_t* __restrict__ w_zp,                                                                       \
    const uint8_t* __restrict__ bias,                                                                       \
    uint8_t* __restrict__ out,                                                                              \
    QuantLinear4BitM1Spec spec                                                                              \
) {                                                                                                         \
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;           \
    const uint32_t lane = threadIdx.x & 31U;                                                                \
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;                        \
    const uint64_t num_sub = spec.K >> 5;                                                                   \
    const uint64_t w_row_bytes = spec.K >> 1;                                                               \
    const uint32_t xor_mask = spec.is_signed ? 0x88888888U : 0U;                                            \
    float zp = spec.is_signed ? 8.0f : 0.0f;                                                                \
    if (spec.wz_mode == 1U) zp += load_any_f32(w_zp, 0ULL, spec.wz_dt);                                     \
    const __half2 h2_bias = __float2half2_rn(1024.0f + zp);                                                 \
    for (uint64_t n = warp_id; n < spec.N; n += num_warps) {                                                \
        float acc = linear_4bit_dot_row_g32_f16s<XDT_CONST>(                                                \
            x, w + n * w_row_bytes, w_scale + n * num_sub, num_sub, xor_mask, h2_bias, lane);               \
        if (lane == 0U) {                                                                                   \
            if (spec.has_bias) acc += load_any_f32(bias, n, spec.bias_dt);                                  \
            if (spec.act_type != ACT_NONE) acc = q_apply_act(acc, spec.act_type);                           \
            store_float_elem(out, n, spec.out_dt, acc);                                                     \
        }                                                                                                   \
    }                                                                                                       \
}                                                                                                           \
extern "C" __global__ __launch_bounds__(128, 6) void quant_linear_4bit_m1_row2_g32_f16s_##SUFFIX(           \
    const uint8_t* __restrict__ x,                                                                          \
    const uint8_t* __restrict__ w,                                                                          \
    const uint16_t* __restrict__ w_scale,                                                                   \
    const uint8_t* __restrict__ w_zp,                                                                       \
    const uint8_t* __restrict__ bias,                                                                       \
    uint8_t* __restrict__ out,                                                                              \
    QuantLinear4BitM1Spec spec                                                                              \
) {                                                                                                         \
    __shared__ float s_warp[4];                                                                             \
    const uint32_t wid = threadIdx.x >> 5;                                                                  \
    const uint32_t row_in_cta = wid >> 1;                                                                   \
    const uint32_t sub_wid = wid & 1U;                                                                      \
    const uint32_t lane = threadIdx.x & 31U;                                                                \
    const uint64_t num_sub = spec.K >> 5;                                                                   \
    const uint64_t w_row_bytes = spec.K >> 1;                                                               \
    const uint32_t xor_mask = spec.is_signed ? 0x88888888U : 0U;                                            \
    float zp = spec.is_signed ? 8.0f : 0.0f;                                                                \
    if (spec.wz_mode == 1U) zp += load_any_f32(w_zp, 0ULL, spec.wz_dt);                                     \
    const __half2 h2_bias = __float2half2_rn(1024.0f + zp);                                                 \
    const uint64_t n_stride = static_cast<uint64_t>(gridDim.x) << 1;                                        \
    for (uint64_t n_base = static_cast<uint64_t>(blockIdx.x) << 1; n_base < spec.N; n_base += n_stride) {   \
        const uint64_t n = n_base + row_in_cta;                                                             \
        if (n < spec.N) {                                                                                   \
            float acc = linear_4bit_dot_row_g32_f16s<XDT_CONST>(                                            \
                x, w + n * w_row_bytes, w_scale + n * num_sub, num_sub, xor_mask, h2_bias, lane, sub_wid, 2U); \
            if (lane == 0U) s_warp[wid] = acc;                                                              \
        }                                                                                                   \
        __syncthreads();                                                                                    \
        if (n < spec.N && sub_wid == 0U && lane == 0U) {                                                    \
            float total = s_warp[row_in_cta * 2U] + s_warp[row_in_cta * 2U + 1U];                           \
            if (spec.has_bias) total += load_any_f32(bias, n, spec.bias_dt);                                \
            if (spec.act_type != ACT_NONE) total = q_apply_act(total, spec.act_type);                       \
            store_float_elem(out, n, spec.out_dt, total);                                                   \
        }                                                                                                   \
        if (n_base + n_stride < spec.N) __syncthreads();                                                    \
    }                                                                                                       \
}                                                                                                           \
extern "C" __global__ __launch_bounds__(128, 6) void quant_linear_4bit_m1_multi_g32_f16s_##SUFFIX(          \
    const uint8_t* __restrict__ x,                                                                          \
    QuantLinear4BitM1MultiSpec ms                                                                           \
) {                                                                                                         \
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;           \
    const uint32_t lane = threadIdx.x & 31U;                                                                \
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;                        \
    const uint64_t num_sub = ms.K >> 5;                                                                     \
    const uint64_t w_row_bytes = ms.K >> 1;                                                                 \
    const uint32_t xor_mask = ms.is_signed ? 0x88888888U : 0U;                                              \
    const float signed_bias = ms.is_signed ? 8.0f : 0.0f;                                                   \
    for (uint64_t n = warp_id; n < ms.total_out; n += num_warps) {                                          \
        uint32_t seg = 0U;                                                                                  \
        uint64_t local_n = n;                                                                               \
        if (ms.count > 1U && n >= ms.offsets[1]) {                                                          \
            seg = 1U; local_n = n - ms.offsets[1];                                                          \
            if (ms.count > 2U && n >= ms.offsets[2]) {                                                      \
                seg = 2U; local_n = n - ms.offsets[2];                                                      \
                if (ms.count > 3U && n >= ms.offsets[3]) {                                                  \
                    seg = 3U; local_n = n - ms.offsets[3];                                                  \
                }                                                                                           \
            }                                                                                               \
        }                                                                                                   \
        float zp = signed_bias;                                                                             \
        if (ms.wz_mode == 1U) zp += load_any_f32(reinterpret_cast<const uint8_t*>(ms.wz_ptrs[seg]), 0ULL, ms.wz_dt); \
        const __half2 h2_bias = __float2half2_rn(1024.0f + zp);                                             \
        const uint8_t* w_row = reinterpret_cast<const uint8_t*>(ms.w_ptrs[seg]) + local_n * w_row_bytes;    \
        const uint16_t* ws_row = reinterpret_cast<const uint16_t*>(ms.ws_ptrs[seg]) + local_n * num_sub;    \
        float acc = linear_4bit_dot_row_g32_f16s<XDT_CONST>(                                                \
            x, w_row, ws_row, num_sub, xor_mask, h2_bias, lane);                                            \
        if (lane == 0U) {                                                                                   \
            if (ms.has_bias && ms.bias_ptrs[seg] != 0ULL) {                                                 \
                acc += load_any_f32(reinterpret_cast<const uint8_t*>(ms.bias_ptrs[seg]), local_n, ms.bias_dt); \
            }                                                                                               \
            if (ms.act_type != ACT_NONE) acc = q_apply_act(acc, ms.act_type);                               \
            store_float_elem(reinterpret_cast<uint8_t*>(ms.out_ptrs[seg]), local_n, ms.out_dt, acc);        \
        }                                                                                                   \
    }                                                                                                       \
}

DEFINE_QUANT_LINEAR_4BIT_M1(f16, QDT_FLOAT16)
DEFINE_QUANT_LINEAR_4BIT_M1(bf16, QDT_BFLOAT16)
DEFINE_QUANT_LINEAR_4BIT_M1(f32, QDT_FLOAT32)

extern "C" __global__ void quant_dense_ggml_q8(
    const uint8_t* x, const uint8_t* w,
    const uint8_t* bias,
    const uint8_t* out_scale, const uint8_t* out_zp,
    uint8_t* out, QuantDenseSpec spec
) {
    uint64_t total_out = spec.M * spec.N;
    uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31U;
    uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    uint64_t num_blocks = spec.K / spec.vpb;

    for (uint64_t mn = warp_id; mn < total_out; mn += num_warps) {
        uint64_t m = mn / spec.N;
        uint64_t n = mn % spec.N;
        float acc = 0.0f;
        const uint8_t* x_row = x + m * spec.x_bytes_per_row;
        const uint8_t* w_row = w + n * spec.w_bytes_per_row;

        if (spec.ggml_x_type == GGML_Q8_0 && spec.ggml_w_type == GGML_Q4_0) {
            uint32_t sub = lane & 3U;
            uint32_t blk_off = lane >> 2;
            for (uint64_t blk = blk_off; blk < num_blocks; blk += 8ULL) {
                const uint8_t* x_blk = x_row + blk * 34ULL;
                const uint8_t* w_blk = w_row + blk * 18ULL;
                float dx = f16_to_f32(read_u16_le(x_blk));
                if (dx == 0.0f) continue;
                float dw = f16_to_f32(read_u16_le(w_blk));
                uint32_t q4 = read_u32_le(w_blk + 2U + sub * 4U);
                int32_t x_lo = static_cast<int32_t>(read_u32_le(x_blk + 2U + sub * 4U));
                int32_t x_hi = static_cast<int32_t>(read_u32_le(x_blk + 18U + sub * 4U));
                int32_t dot = __dp4a(static_cast<int32_t>(q4 & 0x0F0F0F0FU), x_lo,
                                     __dp4a(static_cast<int32_t>((q4 >> 4) & 0x0F0F0F0FU), x_hi, 0));
                int32_t sx = __dp4a(0x01010101, x_lo, __dp4a(0x01010101, x_hi, 0));
                acc += (dw * dx) * static_cast<float>(dot - 8 * sx);
            }
        } else if (spec.ggml_x_type == GGML_Q8_0 && spec.ggml_w_type == GGML_Q8_0) {
            uint32_t sub = lane & 7U;
            uint32_t blk_off = lane >> 3;
            #pragma unroll 2
    for (uint64_t blk = blk_off; blk < num_blocks; blk += 4ULL) {
                const uint8_t* x_blk = x_row + blk * 34ULL;
                const uint8_t* w_blk = w_row + blk * 34ULL;
                float dx = f16_to_f32(read_u16_le(x_blk));
                if (dx == 0.0f) continue;
                float dw = f16_to_f32(read_u16_le(w_blk));
                int32_t w4 = static_cast<int32_t>(read_u32_le(w_blk + 2U + sub * 4U));
                int32_t x4 = static_cast<int32_t>(read_u32_le(x_blk + 2U + sub * 4U));
                acc += (dw * dx) * static_cast<float>(__dp4a(w4, x4, 0));
            }
        } else {
            for (uint64_t blk = 0ULL; blk < num_blocks; ++blk) {
                const uint8_t* x_blk = x_row + blk * spec.bpb_x;
                const uint8_t* w_blk = w_row + blk * spec.bpb_w;
                float dx = (spec.ggml_x_type == GGML_Q8_0) ? f16_to_f32(read_u16_le(x_blk)) : read_f32_le(x_blk);
                if (dx == 0.0f) continue;
                const int8_t* x_qs = reinterpret_cast<const int8_t*>(x_blk + ((spec.ggml_x_type == GGML_Q8_0) ? 2U : 4U));

                float blk_acc = 0.0f;
                for (uint32_t i = lane; i < spec.vpb; i += 32U) {
                    float xv = dx * static_cast<float>(x_qs[i]);
                    float wv = ggml_dequant_elem(spec.ggml_w_type, w_blk, i);
                    blk_acc += xv * wv;
                }
                acc += blk_acc;
            }
        }

        acc = warp_sum_f32(acc);
        if (lane == 0U) {
            if (spec.has_bias) {
                acc += load_any_f32(bias, n, spec.bias_dt);
            }
            store_qd_output(out, m, n, acc, out_scale, out_zp, spec);
        }
    }
}

// ============================================================================
// 5c. Fast M=1 Vectorized FP4 E2M1 (NVFP4 / MXFP4 / power-of-2 / per-row / per-tensor) GEMV Kernels
//     - Scalar-scale fallback (K % 16 == 0, wPtr % 4 == 0): 2 lanes per 16-element sub-block.
//     - High-bandwidth vec16 path (K % 32 == 0, wPtr % 16 == 0, wScalePtr % 8 == 0):
//       128-bit uint4 (LDG.128, 32 FP4 nibbles = two 16-element blocks) weight loads,
//       coalesced pair scale loads (LDG.32 for BF16/F16, LDG.64 for F32, zero duplicates),
//       1-instruction warp-shuffle 16-entry FP4 LUT decode, and 2-rows-per-warp x reuse
//       for standalone, fused gated (act(gate)*up), and zero-copy multi-output projections.
// ============================================================================

__device__ __forceinline__ float fp4_dot8_shfl(uint32_t q, const float xv[8], float lut) {
    float d0 = __shfl_sync(0xFFFFFFFFU, lut,  q        & 0x0FU) * xv[0];
    float d1 = __shfl_sync(0xFFFFFFFFU, lut, (q >>  4) & 0x0FU) * xv[1];
    d0 = fmaf(__shfl_sync(0xFFFFFFFFU, lut, (q >>  8) & 0x0FU), xv[2], d0);
    d1 = fmaf(__shfl_sync(0xFFFFFFFFU, lut, (q >> 12) & 0x0FU), xv[3], d1);
    d0 = fmaf(__shfl_sync(0xFFFFFFFFU, lut, (q >> 16) & 0x0FU), xv[4], d0);
    d1 = fmaf(__shfl_sync(0xFFFFFFFFU, lut, (q >> 20) & 0x0FU), xv[5], d1);
    d0 = fmaf(__shfl_sync(0xFFFFFFFFU, lut, (q >> 24) & 0x0FU), xv[6], d0);
    d1 = fmaf(__shfl_sync(0xFFFFFFFFU, lut, (q >> 28) & 0x0FU), xv[7], d1);
    return d0 + d1;
}

template <uint32_t WSDT>
__device__ __forceinline__ void load_fp4_scale_pair(
    const uint8_t* __restrict__ ptr, uint64_t idx, float& s_lo, float& s_hi
);

template <>
__device__ __forceinline__ void load_fp4_scale_pair<QDT_BFLOAT16>(
    const uint8_t* __restrict__ ptr, uint64_t idx, float& s_lo, float& s_hi
) {
    uint32_t s2 = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(ptr) + idx);
    s_lo = bf16_to_f32(static_cast<uint16_t>(s2 & 0xFFFFU));
    s_hi = bf16_to_f32(static_cast<uint16_t>(s2 >> 16));
}

template <>
__device__ __forceinline__ void load_fp4_scale_pair<QDT_FLOAT16>(
    const uint8_t* __restrict__ ptr, uint64_t idx, float& s_lo, float& s_hi
) {
    uint32_t s2 = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(ptr) + idx);
    float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&s2));
    s_lo = f2.x;
    s_hi = f2.y;
}

template <>
__device__ __forceinline__ void load_fp4_scale_pair<QDT_FLOAT32>(
    const uint8_t* __restrict__ ptr, uint64_t idx, float& s_lo, float& s_hi
) {
    float2 f2 = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(ptr) + idx);
    s_lo = f2.x;
    s_hi = f2.y;
}

// Fast 1-row 128-bit FP4 dot product for NVFP4 group_size=16 (ws_mode=2, ws_blk_shift=0).
template <uint32_t XDT, uint32_t WSDT>
__device__ __forceinline__ float fp4_dot_1row_vec16_g16(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w_row,
    const uint8_t* __restrict__ w_scale,
    uint64_t ws_row_off,
    uint64_t num_blk32,
    uint32_t lane,
    uint32_t wid,
    uint32_t row_warps,
    float lut
) {
    const uint64_t stride = static_cast<uint64_t>(row_warps) * 32ULL;
    float acc = 0.0f;
    uint64_t base = static_cast<uint64_t>(wid) * 32ULL;
    #pragma unroll 2
    for (; base + 32ULL <= num_blk32; base += stride) {
        const uint64_t blk32 = base + lane;
        const uint4 wq = *reinterpret_cast<const uint4*>(w_row + (blk32 << 4));
        float s_lo, s_hi;
        load_fp4_scale_pair<WSDT>(w_scale, ws_row_off + (blk32 << 1), s_lo, s_hi);
        const uint64_t k_base = blk32 << 5;
        float xv[8];
        load_x8_f32<XDT>(x, k_base, xv);
        float d_lo = fp4_dot8_shfl(wq.x, xv, lut);
        load_x8_f32<XDT>(x, k_base + 8ULL, xv);
        d_lo += fp4_dot8_shfl(wq.y, xv, lut);
        acc = fmaf(d_lo, s_lo, acc);

        load_x8_f32<XDT>(x, k_base + 16ULL, xv);
        float d_hi = fp4_dot8_shfl(wq.z, xv, lut);
        load_x8_f32<XDT>(x, k_base + 24ULL, xv);
        d_hi += fp4_dot8_shfl(wq.w, xv, lut);
        acc = fmaf(d_hi, s_hi, acc);
    }
    if (base < num_blk32) {
        const uint64_t blk32 = base + lane;
        const bool valid = (blk32 < num_blk32);
        const uint4 wq = valid ? *reinterpret_cast<const uint4*>(w_row + (blk32 << 4)) : make_uint4(0U, 0U, 0U, 0U);
        float s_lo = 0.0f, s_hi = 0.0f;
        if (valid) {
            load_fp4_scale_pair<WSDT>(w_scale, ws_row_off + (blk32 << 1), s_lo, s_hi);
        }
        const uint64_t k_base = blk32 << 5;
        float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (valid) load_x8_f32<XDT>(x, k_base, xv);
        float d_lo = fp4_dot8_shfl(wq.x, xv, lut);
        if (valid) load_x8_f32<XDT>(x, k_base + 8ULL, xv);
        d_lo += fp4_dot8_shfl(wq.y, xv, lut);
        if (valid) acc = fmaf(d_lo, s_lo, acc);

        if (valid) load_x8_f32<XDT>(x, k_base + 16ULL, xv);
        float d_hi = fp4_dot8_shfl(wq.z, xv, lut);
        if (valid) load_x8_f32<XDT>(x, k_base + 24ULL, xv);
        d_hi += fp4_dot8_shfl(wq.w, xv, lut);
        if (valid) acc = fmaf(d_hi, s_hi, acc);
    }
    return warp_sum_f32(acc);
}

// Fast 2-row 128-bit FP4 dot product for NVFP4 group_size=16 (ws_mode=2, ws_blk_shift=0).
// Shares x in registers across both rows and issues both LDG.128 weight loads in parallel.
template <uint32_t XDT, uint32_t WSDT, int UNROLL = 2>
__device__ __forceinline__ void fp4_dot_2rows_vec16_g16(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w_row0,
    const uint8_t* __restrict__ w_scale0,
    uint64_t ws_row_off0,
    const uint8_t* __restrict__ w_row1,
    const uint8_t* __restrict__ w_scale1,
    uint64_t ws_row_off1,
    uint64_t num_blk32,
    uint32_t lane,
    uint32_t wid,
    uint32_t row_warps,
    float lut,
    float& out0,
    float& out1
) {
    const uint64_t stride = static_cast<uint64_t>(row_warps) * 32ULL;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint64_t base = static_cast<uint64_t>(wid) * 32ULL;
    #pragma unroll UNROLL
    for (; base + 32ULL <= num_blk32; base += stride) {
        const uint64_t blk32 = base + lane;
        const uint4 wq0 = *reinterpret_cast<const uint4*>(w_row0 + (blk32 << 4));
        const uint4 wq1 = *reinterpret_cast<const uint4*>(w_row1 + (blk32 << 4));
        float s0_lo, s0_hi, s1_lo, s1_hi;
        load_fp4_scale_pair<WSDT>(w_scale0, ws_row_off0 + (blk32 << 1), s0_lo, s0_hi);
        load_fp4_scale_pair<WSDT>(w_scale1, ws_row_off1 + (blk32 << 1), s1_lo, s1_hi);
        const uint64_t k_base = blk32 << 5;
        float xv[8];
        load_x8_f32<XDT>(x, k_base, xv);
        float d0_lo = fp4_dot8_shfl(wq0.x, xv, lut);
        float d1_lo = fp4_dot8_shfl(wq1.x, xv, lut);
        load_x8_f32<XDT>(x, k_base + 8ULL, xv);
        d0_lo += fp4_dot8_shfl(wq0.y, xv, lut);
        d1_lo += fp4_dot8_shfl(wq1.y, xv, lut);
        acc0 = fmaf(d0_lo, s0_lo, acc0);
        acc1 = fmaf(d1_lo, s1_lo, acc1);

        load_x8_f32<XDT>(x, k_base + 16ULL, xv);
        float d0_hi = fp4_dot8_shfl(wq0.z, xv, lut);
        float d1_hi = fp4_dot8_shfl(wq1.z, xv, lut);
        load_x8_f32<XDT>(x, k_base + 24ULL, xv);
        d0_hi += fp4_dot8_shfl(wq0.w, xv, lut);
        d1_hi += fp4_dot8_shfl(wq1.w, xv, lut);
        acc0 = fmaf(d0_hi, s0_hi, acc0);
        acc1 = fmaf(d1_hi, s1_hi, acc1);
    }
    if (base < num_blk32) {
        const uint64_t blk32 = base + lane;
        const bool valid = (blk32 < num_blk32);
        const uint4 wq0 = valid ? *reinterpret_cast<const uint4*>(w_row0 + (blk32 << 4)) : make_uint4(0U, 0U, 0U, 0U);
        const uint4 wq1 = valid ? *reinterpret_cast<const uint4*>(w_row1 + (blk32 << 4)) : make_uint4(0U, 0U, 0U, 0U);
        float s0_lo = 0.0f, s0_hi = 0.0f, s1_lo = 0.0f, s1_hi = 0.0f;
        if (valid) {
            load_fp4_scale_pair<WSDT>(w_scale0, ws_row_off0 + (blk32 << 1), s0_lo, s0_hi);
            load_fp4_scale_pair<WSDT>(w_scale1, ws_row_off1 + (blk32 << 1), s1_lo, s1_hi);
        }
        const uint64_t k_base = blk32 << 5;
        float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (valid) load_x8_f32<XDT>(x, k_base, xv);
        float d0_lo = fp4_dot8_shfl(wq0.x, xv, lut);
        float d1_lo = fp4_dot8_shfl(wq1.x, xv, lut);
        if (valid) load_x8_f32<XDT>(x, k_base + 8ULL, xv);
        d0_lo += fp4_dot8_shfl(wq0.y, xv, lut);
        d1_lo += fp4_dot8_shfl(wq1.y, xv, lut);
        if (valid) {
            acc0 = fmaf(d0_lo, s0_lo, acc0);
            acc1 = fmaf(d1_lo, s1_lo, acc1);
        }
        if (valid) load_x8_f32<XDT>(x, k_base + 16ULL, xv);
        float d0_hi = fp4_dot8_shfl(wq0.z, xv, lut);
        float d1_hi = fp4_dot8_shfl(wq1.z, xv, lut);
        if (valid) load_x8_f32<XDT>(x, k_base + 24ULL, xv);
        d0_hi += fp4_dot8_shfl(wq0.w, xv, lut);
        d1_hi += fp4_dot8_shfl(wq1.w, xv, lut);
        if (valid) {
            acc0 = fmaf(d0_hi, s0_hi, acc0);
            acc1 = fmaf(d1_hi, s1_hi, acc1);
        }
    }
    out0 = warp_sum_f32(acc0);
    out1 = warp_sum_f32(acc1);
}

// General 1-row 128-bit FP4 dot product for group_size >= 32 (ws_mode=2, ws_blk_shift>=1),
// per-row (ws_mode=1), or per-tensor (ws_mode=0).
template <uint32_t XDT>
__device__ __forceinline__ float fp4_dot_1row_vec16_gen(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w_row,
    const uint8_t* __restrict__ w_scale,
    uint64_t ws_row_off,
    uint64_t num_blk32,
    uint32_t ws_mode,
    uint32_t ws_blk_shift,
    uint32_t ws_dt,
    uint32_t lane,
    uint32_t wid,
    uint32_t row_warps,
    float lut
) {
    const bool block_ws = (ws_mode == 2U);
    const uint32_t shift32 = block_ws ? (ws_blk_shift - 1U) : 0U;
    float row_ws = 1.0f;
    if (!block_ws) {
        row_ws = load_float_scale_fast(w_scale, ws_row_off, ws_dt);
    }
    const uint64_t stride = static_cast<uint64_t>(row_warps) * 32ULL;
    float acc = 0.0f;
    uint64_t base = static_cast<uint64_t>(wid) * 32ULL;
    #pragma unroll 2
    for (; base + 32ULL <= num_blk32; base += stride) {
        const uint64_t blk32 = base + lane;
        const uint4 wq = *reinterpret_cast<const uint4*>(w_row + (blk32 << 4));
        const uint64_t k_base = blk32 << 5;
        float xv[8];
        load_x8_f32<XDT>(x, k_base, xv);
        float d = fp4_dot8_shfl(wq.x, xv, lut);
        load_x8_f32<XDT>(x, k_base + 8ULL, xv);
        d += fp4_dot8_shfl(wq.y, xv, lut);
        load_x8_f32<XDT>(x, k_base + 16ULL, xv);
        d += fp4_dot8_shfl(wq.z, xv, lut);
        load_x8_f32<XDT>(x, k_base + 24ULL, xv);
        d += fp4_dot8_shfl(wq.w, xv, lut);
        if (block_ws) {
            float ws = load_float_scale_fast(w_scale, ws_row_off + (blk32 >> shift32), ws_dt);
            acc = fmaf(d, ws, acc);
        } else {
            acc += d;
        }
    }
    if (base < num_blk32) {
        const uint64_t blk32 = base + lane;
        const bool valid = (blk32 < num_blk32);
        const uint4 wq = valid ? *reinterpret_cast<const uint4*>(w_row + (blk32 << 4)) : make_uint4(0U, 0U, 0U, 0U);
        const uint64_t k_base = blk32 << 5;
        float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (valid) load_x8_f32<XDT>(x, k_base, xv);
        float d = fp4_dot8_shfl(wq.x, xv, lut);
        if (valid) load_x8_f32<XDT>(x, k_base + 8ULL, xv);
        d += fp4_dot8_shfl(wq.y, xv, lut);
        if (valid) load_x8_f32<XDT>(x, k_base + 16ULL, xv);
        d += fp4_dot8_shfl(wq.z, xv, lut);
        if (valid) load_x8_f32<XDT>(x, k_base + 24ULL, xv);
        d += fp4_dot8_shfl(wq.w, xv, lut);
        if (valid) {
            if (block_ws) {
                float ws = load_float_scale_fast(w_scale, ws_row_off + (blk32 >> shift32), ws_dt);
                acc = fmaf(d, ws, acc);
            } else {
                acc += d;
            }
        }
    }
    if (!block_ws) acc *= row_ws;
    return warp_sum_f32(acc);
}

// General 2-row 128-bit FP4 dot product for group_size >= 32, per-row, or per-tensor.
template <uint32_t XDT, int UNROLL = 2>
__device__ __forceinline__ void fp4_dot_2rows_vec16_gen(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w_row0,
    const uint8_t* __restrict__ w_scale0,
    uint64_t ws_row_off0,
    const uint8_t* __restrict__ w_row1,
    const uint8_t* __restrict__ w_scale1,
    uint64_t ws_row_off1,
    uint64_t num_blk32,
    uint32_t ws_mode,
    uint32_t ws_blk_shift,
    uint32_t ws_dt,
    uint32_t lane,
    uint32_t wid,
    uint32_t row_warps,
    float lut,
    float& out0,
    float& out1
) {
    const bool block_ws = (ws_mode == 2U);
    const uint32_t shift32 = block_ws ? (ws_blk_shift - 1U) : 0U;
    float row_ws0 = 1.0f, row_ws1 = 1.0f;
    if (!block_ws) {
        row_ws0 = load_float_scale_fast(w_scale0, ws_row_off0, ws_dt);
        row_ws1 = load_float_scale_fast(w_scale1, ws_row_off1, ws_dt);
    }
    const uint64_t stride = static_cast<uint64_t>(row_warps) * 32ULL;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint64_t base = static_cast<uint64_t>(wid) * 32ULL;
    #pragma unroll UNROLL
    for (; base + 32ULL <= num_blk32; base += stride) {
        const uint64_t blk32 = base + lane;
        const uint4 wq0 = *reinterpret_cast<const uint4*>(w_row0 + (blk32 << 4));
        const uint4 wq1 = *reinterpret_cast<const uint4*>(w_row1 + (blk32 << 4));
        const uint64_t k_base = blk32 << 5;
        float xv[8];
        load_x8_f32<XDT>(x, k_base, xv);
        float d0 = fp4_dot8_shfl(wq0.x, xv, lut);
        float d1 = fp4_dot8_shfl(wq1.x, xv, lut);
        load_x8_f32<XDT>(x, k_base + 8ULL, xv);
        d0 += fp4_dot8_shfl(wq0.y, xv, lut);
        d1 += fp4_dot8_shfl(wq1.y, xv, lut);
        load_x8_f32<XDT>(x, k_base + 16ULL, xv);
        d0 += fp4_dot8_shfl(wq0.z, xv, lut);
        d1 += fp4_dot8_shfl(wq1.z, xv, lut);
        load_x8_f32<XDT>(x, k_base + 24ULL, xv);
        d0 += fp4_dot8_shfl(wq0.w, xv, lut);
        d1 += fp4_dot8_shfl(wq1.w, xv, lut);
        if (block_ws) {
            const uint64_t s_off = blk32 >> shift32;
            float ws0 = load_float_scale_fast(w_scale0, ws_row_off0 + s_off, ws_dt);
            float ws1 = load_float_scale_fast(w_scale1, ws_row_off1 + s_off, ws_dt);
            acc0 = fmaf(d0, ws0, acc0);
            acc1 = fmaf(d1, ws1, acc1);
        } else {
            acc0 += d0;
            acc1 += d1;
        }
    }
    if (base < num_blk32) {
        const uint64_t blk32 = base + lane;
        const bool valid = (blk32 < num_blk32);
        const uint4 wq0 = valid ? *reinterpret_cast<const uint4*>(w_row0 + (blk32 << 4)) : make_uint4(0U, 0U, 0U, 0U);
        const uint4 wq1 = valid ? *reinterpret_cast<const uint4*>(w_row1 + (blk32 << 4)) : make_uint4(0U, 0U, 0U, 0U);
        const uint64_t k_base = blk32 << 5;
        float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (valid) load_x8_f32<XDT>(x, k_base, xv);
        float d0 = fp4_dot8_shfl(wq0.x, xv, lut);
        float d1 = fp4_dot8_shfl(wq1.x, xv, lut);
        if (valid) load_x8_f32<XDT>(x, k_base + 8ULL, xv);
        d0 += fp4_dot8_shfl(wq0.y, xv, lut);
        d1 += fp4_dot8_shfl(wq1.y, xv, lut);
        if (valid) load_x8_f32<XDT>(x, k_base + 16ULL, xv);
        d0 += fp4_dot8_shfl(wq0.z, xv, lut);
        d1 += fp4_dot8_shfl(wq1.z, xv, lut);
        if (valid) load_x8_f32<XDT>(x, k_base + 24ULL, xv);
        d0 += fp4_dot8_shfl(wq0.w, xv, lut);
        d1 += fp4_dot8_shfl(wq1.w, xv, lut);
        if (valid) {
            if (block_ws) {
                const uint64_t s_off = blk32 >> shift32;
                float ws0 = load_float_scale_fast(w_scale0, ws_row_off0 + s_off, ws_dt);
                float ws1 = load_float_scale_fast(w_scale1, ws_row_off1 + s_off, ws_dt);
                acc0 = fmaf(d0, ws0, acc0);
                acc1 = fmaf(d1, ws1, acc1);
            } else {
                acc0 += d0;
                acc1 += d1;
            }
        }
    }
    if (!block_ws) {
        acc0 *= row_ws0;
        acc1 *= row_ws1;
    }
    out0 = warp_sum_f32(acc0);
    out1 = warp_sum_f32(acc1);
}

template <uint32_t XDT>
__device__ __forceinline__ float fp4_dot_1row_vec16_dispatch(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w_row,
    const uint8_t* __restrict__ w_scale,
    uint64_t ws_row_off,
    uint64_t num_blk32,
    uint32_t ws_mode,
    uint32_t ws_blk_shift,
    uint32_t ws_dt,
    uint32_t lane,
    uint32_t wid,
    uint32_t row_warps,
    float lut
) {
    if (ws_mode == 2U && ws_blk_shift == 0U) {
        if (ws_dt == QDT_BFLOAT16) {
            return fp4_dot_1row_vec16_g16<XDT, QDT_BFLOAT16>(x, w_row, w_scale, ws_row_off, num_blk32, lane, wid, row_warps, lut);
        }
        if (ws_dt == QDT_FLOAT16) {
            return fp4_dot_1row_vec16_g16<XDT, QDT_FLOAT16>(x, w_row, w_scale, ws_row_off, num_blk32, lane, wid, row_warps, lut);
        }
        return fp4_dot_1row_vec16_g16<XDT, QDT_FLOAT32>(x, w_row, w_scale, ws_row_off, num_blk32, lane, wid, row_warps, lut);
    }
    return fp4_dot_1row_vec16_gen<XDT>(x, w_row, w_scale, ws_row_off, num_blk32, ws_mode, ws_blk_shift, ws_dt, lane, wid, row_warps, lut);
}

template <uint32_t XDT, int UNROLL = 2>
__device__ __forceinline__ void fp4_dot_2rows_vec16_dispatch(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w_row0,
    const uint8_t* __restrict__ w_scale0,
    uint64_t ws_row_off0,
    const uint8_t* __restrict__ w_row1,
    const uint8_t* __restrict__ w_scale1,
    uint64_t ws_row_off1,
    uint64_t num_blk32,
    uint32_t ws_mode,
    uint32_t ws_blk_shift,
    uint32_t ws_dt,
    uint32_t lane,
    uint32_t wid,
    uint32_t row_warps,
    float lut,
    float& out0,
    float& out1
) {
    if (ws_mode == 2U && ws_blk_shift == 0U) {
        if (ws_dt == QDT_BFLOAT16) {
            fp4_dot_2rows_vec16_g16<XDT, QDT_BFLOAT16, UNROLL>(x, w_row0, w_scale0, ws_row_off0, w_row1, w_scale1, ws_row_off1, num_blk32, lane, wid, row_warps, lut, out0, out1);
            return;
        }
        if (ws_dt == QDT_FLOAT16) {
            fp4_dot_2rows_vec16_g16<XDT, QDT_FLOAT16, UNROLL>(x, w_row0, w_scale0, ws_row_off0, w_row1, w_scale1, ws_row_off1, num_blk32, lane, wid, row_warps, lut, out0, out1);
            return;
        }
        fp4_dot_2rows_vec16_g16<XDT, QDT_FLOAT32, UNROLL>(x, w_row0, w_scale0, ws_row_off0, w_row1, w_scale1, ws_row_off1, num_blk32, lane, wid, row_warps, lut, out0, out1);
        return;
    }
    fp4_dot_2rows_vec16_gen<XDT, UNROLL>(x, w_row0, w_scale0, ws_row_off0, w_row1, w_scale1, ws_row_off1, num_blk32, ws_mode, ws_blk_shift, ws_dt, lane, wid, row_warps, lut, out0, out1);
}

template <uint32_t XDT>
__device__ __forceinline__ float fp4_dot_row(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w_row,
    const uint8_t* __restrict__ w_scale,
    uint64_t ws_row_off,
    uint64_t num_blk16,
    uint32_t ws_blk_shift,
    uint32_t ws_dt,
    uint32_t lane,
    uint32_t wid = 0U,
    uint32_t row_warps = 1U
) {
    const uint32_t half = lane & 1U; // 0 = elems 0..7, 1 = elems 8..15
    const uint32_t blk_off = wid * 16U + (lane >> 1);
    const uint64_t blk_stride = static_cast<uint64_t>(row_warps) * 16ULL;

    float acc = 0.0f;
    #pragma unroll 2
    for (uint64_t blk = blk_off; blk < num_blk16; blk += blk_stride) {
        uint32_t q4 = *reinterpret_cast<const uint32_t*>(w_row + (blk << 3) + (half << 2));
        float xv[8];
        load_x8_f32<XDT>(x, (blk << 4) + (half << 3), xv);
        float ws = load_float_scale_fast(w_scale, ws_row_off + (blk >> ws_blk_shift), ws_dt) * 0.5f;

        float dot =
            fp4_e2m1_to_f32_2x( q4        & 0x0FU) * xv[0] +
            fp4_e2m1_to_f32_2x((q4 >>  4) & 0x0FU) * xv[1] +
            fp4_e2m1_to_f32_2x((q4 >>  8) & 0x0FU) * xv[2] +
            fp4_e2m1_to_f32_2x((q4 >> 12) & 0x0FU) * xv[3] +
            fp4_e2m1_to_f32_2x((q4 >> 16) & 0x0FU) * xv[4] +
            fp4_e2m1_to_f32_2x((q4 >> 20) & 0x0FU) * xv[5] +
            fp4_e2m1_to_f32_2x((q4 >> 24) & 0x0FU) * xv[6] +
            fp4_e2m1_to_f32_2x((q4 >> 28) & 0x0FU) * xv[7];
        acc = fmaf(dot, ws, acc);
    }
    return warp_sum_f32(acc);
}

__device__ __forceinline__ void fp4_resolve_multi_w(
    uint64_t n,
    const QuantLinear4BitM1MultiSpec& ms,
    uint64_t& w_base,
    uint64_t& ws_base,
    uint64_t& local_n
) {
    w_base = ms.w_ptrs[0];
    ws_base = ms.ws_ptrs[0];
    local_n = n;
    #pragma unroll
    for (uint32_t s = 1U; s < 4U; ++s) {
        if (s < ms.count) {
            uint64_t off = ms.offsets[s];
            if (n >= off && n < off + ms.dims[s]) {
                w_base = ms.w_ptrs[s];
                ws_base = ms.ws_ptrs[s];
                local_n = n - off;
            }
        }
    }
}

__device__ __forceinline__ void fp4_store_multi_elem(
    uint64_t n, float acc, const QuantLinear4BitM1MultiSpec& ms
) {
    uint64_t bias_base = ms.bias_ptrs[0];
    uint64_t out_base = ms.out_ptrs[0];
    uint64_t ln = n;
    #pragma unroll
    for (uint32_t s = 1U; s < 4U; ++s) {
        if (s < ms.count) {
            uint64_t off = ms.offsets[s];
            if (n >= off && n < off + ms.dims[s]) {
                bias_base = ms.bias_ptrs[s];
                out_base = ms.out_ptrs[s];
                ln = n - off;
            }
        }
    }
    if (ms.has_bias && bias_base != 0ULL) {
        acc += load_any_f32(reinterpret_cast<const uint8_t*>(bias_base), ln, ms.bias_dt);
    }
    if (ms.act_type != ACT_NONE) {
        acc = q_apply_act(acc, ms.act_type);
    }
    store_float_elem(reinterpret_cast<uint8_t*>(out_base), ln, ms.out_dt, acc);
}

#define DEFINE_QUANT_FP4_M1(SUFFIX, XDT_CONST)                                                              \
extern "C" __global__ __launch_bounds__(128, 6) void quant_fp4_m1_##SUFFIX(                                 \
    const uint8_t* __restrict__ x,                                                                          \
    const uint8_t* __restrict__ w,                                                                          \
    const uint8_t* __restrict__ w_scale,                                                                    \
    const uint8_t* __restrict__ bias,                                                                       \
    const uint8_t* __restrict__ col_scale,                                                                  \
    const uint8_t* __restrict__ residual,                                                                   \
    uint8_t* __restrict__ out,                                                                              \
    QuantLinear4BitM1Spec spec                                                                              \
) {                                                                                                         \
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;           \
    const uint32_t lane = threadIdx.x & 31U;                                                                \
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;                        \
    const uint64_t num_blk16 = spec.K >> 4;                                                                 \
    const uint64_t w_row_bytes = spec.K >> 1;                                                               \
    const uint64_t ws_row_stride = (spec.ws_mode == 0U) ? 0ULL : spec.ws_num_col_blks;                      \
    for (uint64_t n = warp_id; n < spec.N; n += num_warps) {                                                \
        float acc = fp4_dot_row<XDT_CONST>(                                                                 \
            x, w + n * w_row_bytes, w_scale, n * ws_row_stride, num_blk16, spec.ws_blk_shift, spec.ws_dt, lane); \
        if (lane == 0U) {                                                                                   \
            if (spec.has_bias) acc += load_any_f32(bias, n, spec.bias_dt);                                  \
            if (col_scale != nullptr) acc *= load_any_f32(col_scale, n, spec.out_dt);                       \
            if (residual != nullptr) acc += load_any_f32(residual, n, spec.out_dt);                         \
            if (spec.act_type != ACT_NONE) acc = q_apply_act(acc, spec.act_type);                           \
            store_float_elem(out, n, spec.out_dt, acc);                                                     \
        }                                                                                                   \
    }                                                                                                       \
}                                                                                                           \
extern "C" __global__ __launch_bounds__(128, 6) void quant_fp4_m1_row4_##SUFFIX(                            \
    const uint8_t* __restrict__ x,                                                                          \
    const uint8_t* __restrict__ w,                                                                          \
    const uint8_t* __restrict__ w_scale,                                                                    \
    const uint8_t* __restrict__ bias,                                                                       \
    const uint8_t* __restrict__ col_scale,                                                                  \
    const uint8_t* __restrict__ residual,                                                                   \
    uint8_t* __restrict__ out,                                                                              \
    QuantLinear4BitM1Spec spec                                                                              \
) {                                                                                                         \
    __shared__ float s_warp[4];                                                                             \
    const uint32_t wid = threadIdx.x >> 5;                                                                  \
    const uint32_t lane = threadIdx.x & 31U;                                                                \
    const uint64_t num_blk16 = spec.K >> 4;                                                                 \
    const uint64_t w_row_bytes = spec.K >> 1;                                                               \
    const uint64_t ws_row_stride = (spec.ws_mode == 0U) ? 0ULL : spec.ws_num_col_blks;                      \
    for (uint64_t n = blockIdx.x; n < spec.N; n += gridDim.x) {                                             \
        float acc = fp4_dot_row<XDT_CONST>(                                                                 \
            x, w + n * w_row_bytes, w_scale, n * ws_row_stride, num_blk16, spec.ws_blk_shift, spec.ws_dt, lane, wid, 4U); \
        if (lane == 0U) s_warp[wid] = acc;                                                                  \
        __syncthreads();                                                                                    \
        if (threadIdx.x == 0U) {                                                                            \
            float total = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);                                \
            if (spec.has_bias) total += load_any_f32(bias, n, spec.bias_dt);                                \
            if (col_scale != nullptr) total *= load_any_f32(col_scale, n, spec.out_dt);                     \
            if (residual != nullptr) total += load_any_f32(residual, n, spec.out_dt);                       \
            if (spec.act_type != ACT_NONE) total = q_apply_act(total, spec.act_type);                       \
            store_float_elem(out, n, spec.out_dt, total);                                                   \
        }                                                                                                   \
        if (n + gridDim.x < spec.N) __syncthreads();                                                        \
    }                                                                                                       \
}                                                                                                           \
extern "C" __global__ __launch_bounds__(128, 6) void quant_fp4_m1_vec16_r2_##SUFFIX(                        \
    const uint8_t* __restrict__ x,                                                                          \
    const uint8_t* __restrict__ w,                                                                          \
    const uint8_t* __restrict__ w_scale,                                                                    \
    const uint8_t* __restrict__ bias,                                                                       \
    const uint8_t* __restrict__ col_scale,                                                                  \
    const uint8_t* __restrict__ residual,                                                                   \
    uint8_t* __restrict__ out,                                                                              \
    QuantLinear4BitM1Spec spec                                                                              \
) {                                                                                                         \
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;           \
    const uint32_t lane = threadIdx.x & 31U;                                                                \
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;                        \
    const uint64_t num_blk32 = spec.K >> 5;                                                                 \
    const uint64_t w_row_bytes = spec.K >> 1;                                                               \
    const uint64_t ws_row_stride = (spec.ws_mode == 0U) ? 0ULL : spec.ws_num_col_blks;                      \
    const float lut = kFP4E2M1LUT[lane & 15U];                                                              \
    for (uint64_t n0 = warp_id << 1; n0 < spec.N; n0 += (num_warps << 1)) {                                 \
        const uint64_t n1 = n0 + 1ULL;                                                                      \
        if (n1 < spec.N) {                                                                                  \
            float acc0, acc1;                                                                               \
            fp4_dot_2rows_vec16_dispatch<XDT_CONST>(                                                        \
                x, w + n0 * w_row_bytes, w_scale, n0 * ws_row_stride,                                       \
                w + n1 * w_row_bytes, w_scale, n1 * ws_row_stride,                                          \
                num_blk32, spec.ws_mode, spec.ws_blk_shift, spec.ws_dt, lane, 0U, 1U, lut, acc0, acc1);     \
            if (lane == 0U) {                                                                               \
                if (spec.has_bias) {                                                                        \
                    acc0 += load_any_f32(bias, n0, spec.bias_dt);                                           \
                    acc1 += load_any_f32(bias, n1, spec.bias_dt);                                           \
                }                                                                                           \
                if (col_scale != nullptr) {                                                                 \
                    acc0 *= load_any_f32(col_scale, n0, spec.out_dt);                                       \
                    acc1 *= load_any_f32(col_scale, n1, spec.out_dt);                                       \
                }                                                                                           \
                if (residual != nullptr) {                                                                  \
                    acc0 += load_any_f32(residual, n0, spec.out_dt);                                        \
                    acc1 += load_any_f32(residual, n1, spec.out_dt);                                        \
                }                                                                                           \
                if (spec.act_type != ACT_NONE) {                                                            \
                    acc0 = q_apply_act(acc0, spec.act_type);                                                \
                    acc1 = q_apply_act(acc1, spec.act_type);                                                \
                }                                                                                           \
                store_float_elem(out, n0, spec.out_dt, acc0);                                               \
                store_float_elem(out, n1, spec.out_dt, acc1);                                               \
            }                                                                                               \
        } else {                                                                                            \
            float acc = fp4_dot_1row_vec16_dispatch<XDT_CONST>(                                             \
                x, w + n0 * w_row_bytes, w_scale, n0 * ws_row_stride,                                       \
                num_blk32, spec.ws_mode, spec.ws_blk_shift, spec.ws_dt, lane, 0U, 1U, lut);                 \
            if (lane == 0U) {                                                                               \
                if (spec.has_bias) acc += load_any_f32(bias, n0, spec.bias_dt);                             \
                if (col_scale != nullptr) acc *= load_any_f32(col_scale, n0, spec.out_dt);                  \
                if (residual != nullptr) acc += load_any_f32(residual, n0, spec.out_dt);                    \
                if (spec.act_type != ACT_NONE) acc = q_apply_act(acc, spec.act_type);                       \
                store_float_elem(out, n0, spec.out_dt, acc);                                                \
            }                                                                                               \
        }                                                                                                   \
    }                                                                                                       \
}                                                                                                           \
extern "C" __global__ __launch_bounds__(128, 6) void quant_fp4_m1_vec16_row4_##SUFFIX(                      \
    const uint8_t* __restrict__ x,                                                                          \
    const uint8_t* __restrict__ w,                                                                          \
    const uint8_t* __restrict__ w_scale,                                                                    \
    const uint8_t* __restrict__ bias,                                                                       \
    const uint8_t* __restrict__ col_scale,                                                                  \
    const uint8_t* __restrict__ residual,                                                                   \
    uint8_t* __restrict__ out,                                                                              \
    QuantLinear4BitM1Spec spec                                                                              \
) {                                                                                                         \
    __shared__ float s_warp[4];                                                                             \
    const uint32_t wid = threadIdx.x >> 5;                                                                  \
    const uint32_t lane = threadIdx.x & 31U;                                                                \
    const uint64_t num_blk32 = spec.K >> 5;                                                                 \
    const uint64_t w_row_bytes = spec.K >> 1;                                                               \
    const uint64_t ws_row_stride = (spec.ws_mode == 0U) ? 0ULL : spec.ws_num_col_blks;                      \
    const float lut = kFP4E2M1LUT[lane & 15U];                                                              \
    for (uint64_t n = blockIdx.x; n < spec.N; n += gridDim.x) {                                             \
        float acc = fp4_dot_1row_vec16_dispatch<XDT_CONST>(                                                 \
            x, w + n * w_row_bytes, w_scale, n * ws_row_stride,                                             \
            num_blk32, spec.ws_mode, spec.ws_blk_shift, spec.ws_dt, lane, wid, 4U, lut);                    \
        if (lane == 0U) s_warp[wid] = acc;                                                                  \
        __syncthreads();                                                                                    \
        if (threadIdx.x == 0U) {                                                                            \
            float total = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);                                \
            if (spec.has_bias) total += load_any_f32(bias, n, spec.bias_dt);                                \
            if (col_scale != nullptr) total *= load_any_f32(col_scale, n, spec.out_dt);                     \
            if (residual != nullptr) total += load_any_f32(residual, n, spec.out_dt);                       \
            if (spec.act_type != ACT_NONE) total = q_apply_act(total, spec.act_type);                       \
            store_float_elem(out, n, spec.out_dt, total);                                                   \
        }                                                                                                   \
        if (n + gridDim.x < spec.N) __syncthreads();                                                        \
    }                                                                                                       \
}                                                                                                           \
extern "C" __global__ __launch_bounds__(128, 6) void quant_fp4_m1_gated_##SUFFIX(                           \
    const uint8_t* __restrict__ x,                                                                          \
    const uint8_t* __restrict__ w_gate,                                                                     \
    const uint8_t* __restrict__ ws_gate,                                                                    \
    const uint8_t* __restrict__ w_up,                                                                       \
    const uint8_t* __restrict__ ws_up,                                                                      \
    uint8_t* __restrict__ out,                                                                              \
    QuantLinear4BitM1Spec spec                                                                              \
) {                                                                                                         \
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;           \
    const uint32_t lane = threadIdx.x & 31U;                                                                \
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;                        \
    const uint64_t num_blk32 = spec.K >> 5;                                                                 \
    const uint64_t w_row_bytes = spec.K >> 1;                                                               \
    const uint64_t ws_row_stride = (spec.ws_mode == 0U) ? 0ULL : spec.ws_num_col_blks;                      \
    const float lut = kFP4E2M1LUT[lane & 15U];                                                              \
    for (uint64_t n = warp_id; n < spec.N; n += num_warps) {                                                \
        float g_acc, u_acc;                                                                                 \
        fp4_dot_2rows_vec16_dispatch<XDT_CONST>(                                                            \
            x, w_gate + n * w_row_bytes, ws_gate, n * ws_row_stride,                                        \
            w_up + n * w_row_bytes, ws_up, n * ws_row_stride,                                               \
            num_blk32, spec.ws_mode, spec.ws_blk_shift, spec.ws_dt, lane, 0U, 1U, lut, g_acc, u_acc);       \
        if (lane == 0U) {                                                                                   \
            float val = q_apply_act(g_acc, spec.act_type) * u_acc;                                          \
            store_float_elem(out, n, spec.out_dt, val);                                                     \
        }                                                                                                   \
    }                                                                                                       \
}                                                                                                           \
extern "C" __global__ __launch_bounds__(128, 6) void quant_fp4_m1_gated_row4_##SUFFIX(                      \
    const uint8_t* __restrict__ x,                                                                          \
    const uint8_t* __restrict__ w_gate,                                                                     \
    const uint8_t* __restrict__ ws_gate,                                                                    \
    const uint8_t* __restrict__ w_up,                                                                       \
    const uint8_t* __restrict__ ws_up,                                                                      \
    uint8_t* __restrict__ out,                                                                              \
    QuantLinear4BitM1Spec spec                                                                              \
) {                                                                                                         \
    __shared__ float s_gate[4];                                                                             \
    __shared__ float s_up[4];                                                                               \
    const uint32_t wid = threadIdx.x >> 5;                                                                  \
    const uint32_t lane = threadIdx.x & 31U;                                                                \
    const uint64_t num_blk32 = spec.K >> 5;                                                                 \
    const uint64_t w_row_bytes = spec.K >> 1;                                                               \
    const uint64_t ws_row_stride = (spec.ws_mode == 0U) ? 0ULL : spec.ws_num_col_blks;                      \
    const float lut = kFP4E2M1LUT[lane & 15U];                                                              \
    for (uint64_t n = blockIdx.x; n < spec.N; n += gridDim.x) {                                             \
        float g_acc, u_acc;                                                                                 \
        fp4_dot_2rows_vec16_dispatch<XDT_CONST>(                                                            \
            x, w_gate + n * w_row_bytes, ws_gate, n * ws_row_stride,                                        \
            w_up + n * w_row_bytes, ws_up, n * ws_row_stride,                                               \
            num_blk32, spec.ws_mode, spec.ws_blk_shift, spec.ws_dt, lane, wid, 4U, lut, g_acc, u_acc);      \
        if (lane == 0U) {                                                                                   \
            s_gate[wid] = g_acc;                                                                            \
            s_up[wid] = u_acc;                                                                              \
        }                                                                                                   \
        __syncthreads();                                                                                    \
        if (threadIdx.x == 0U) {                                                                            \
            float g = (s_gate[0] + s_gate[1]) + (s_gate[2] + s_gate[3]);                                    \
            float u = (s_up[0] + s_up[1]) + (s_up[2] + s_up[3]);                                            \
            float val = q_apply_act(g, spec.act_type) * u;                                                  \
            store_float_elem(out, n, spec.out_dt, val);                                                     \
        }                                                                                                   \
        if (n + gridDim.x < spec.N) __syncthreads();                                                        \
    }                                                                                                       \
}                                                                                                           \
extern "C" __global__ __launch_bounds__(128, 8) void quant_fp4_m1_multi_##SUFFIX(                           \
    const uint8_t* __restrict__ x,                                                                          \
    QuantLinear4BitM1MultiSpec ms                                                                           \
) {                                                                                                         \
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;           \
    const uint32_t lane = threadIdx.x & 31U;                                                                \
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;                        \
    const uint64_t num_blk32 = ms.K >> 5;                                                                   \
    const uint64_t w_row_bytes = ms.K >> 1;                                                                 \
    const uint64_t ws_row_stride = (ms.ws_mode == 0U) ? 0ULL : ms.ws_num_col_blks;                          \
    const float lut = kFP4E2M1LUT[lane & 15U];                                                              \
    for (uint64_t n0 = warp_id << 1; n0 < ms.total_out; n0 += (num_warps << 1)) {                           \
        uint64_t wb0, wsb0, ln0;                                                                            \
        fp4_resolve_multi_w(n0, ms, wb0, wsb0, ln0);                                                        \
        const uint8_t* w0 = reinterpret_cast<const uint8_t*>(wb0) + ln0 * w_row_bytes;                      \
        const uint8_t* ws0 = reinterpret_cast<const uint8_t*>(wsb0);                                        \
        const uint64_t n1 = n0 + 1ULL;                                                                      \
        if (n1 < ms.total_out) {                                                                            \
            uint64_t wb1, wsb1, ln1;                                                                        \
            fp4_resolve_multi_w(n1, ms, wb1, wsb1, ln1);                                                    \
            const uint8_t* w1 = reinterpret_cast<const uint8_t*>(wb1) + ln1 * w_row_bytes;                  \
            const uint8_t* ws1 = reinterpret_cast<const uint8_t*>(wsb1);                                    \
            float acc0, acc1;                                                                               \
            fp4_dot_2rows_vec16_dispatch<XDT_CONST, 1>(                                                     \
                x, w0, ws0, ln0 * ws_row_stride, w1, ws1, ln1 * ws_row_stride,                              \
                num_blk32, ms.ws_mode, ms.ws_blk_shift, ms.ws_dt, lane, 0U, 1U, lut, acc0, acc1);           \
            if (lane == 0U) {                                                                               \
                fp4_store_multi_elem(n0, acc0, ms);                                                         \
                fp4_store_multi_elem(n1, acc1, ms);                                                         \
            }                                                                                               \
        } else {                                                                                            \
            float acc = fp4_dot_1row_vec16_dispatch<XDT_CONST>(                                             \
                x, w0, ws0, ln0 * ws_row_stride,                                                            \
                num_blk32, ms.ws_mode, ms.ws_blk_shift, ms.ws_dt, lane, 0U, 1U, lut);                       \
            if (lane == 0U) {                                                                               \
                fp4_store_multi_elem(n0, acc, ms);                                                          \
            }                                                                                               \
        }                                                                                                   \
    }                                                                                                       \
}

DEFINE_QUANT_FP4_M1(f16,  QDT_FLOAT16)
DEFINE_QUANT_FP4_M1(bf16, QDT_BFLOAT16)
DEFINE_QUANT_FP4_M1(f32,  QDT_FLOAT32)

// ============================================================================
// 6. FusedQuantizedDenseVJP — dx[M, K] = dZ[M, N] @ dequant(W)^T
//    1 warp (32 threads) per (m, k), never materializing [K, N] FP32 weights!
// ============================================================================

extern "C" __global__ void quant_dense_vjp_linear_nf4(
    const uint8_t* dz, const uint8_t* w,
    const uint8_t* w_scale, const uint8_t* w_zp,
    uint8_t* dx, QuantDenseSpec spec
) {
    uint64_t total_dx = spec.M * spec.K;
    uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31U;
    uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;

    for (uint64_t mk = warp_id; mk < total_dx; mk += num_warps) {
        uint64_t m = mk / spec.K;
        uint64_t k = mk % spec.K;
        float acc = 0.0f;

        for (uint64_t n = lane; n < spec.N; n += 32ULL) {
            float dzv = load_any_f32(dz, m * spec.N + n, spec.out_dt);
            uint64_t d0 = spec.weight_layout ? n : k;
            uint64_t d1 = spec.weight_layout ? k : n;
            uint64_t w_idx = spec.weight_layout ? (n * spec.K + k) : (k * spec.N + n);
            int32_t q = load_int_elem(w, w_idx, spec.w_dt);
            uint64_t ws_idx = (d0 / spec.ws_row_blk) * spec.ws_num_col_blks + (d1 / spec.ws_col_blk);
            float ws = load_any_f32(w_scale, ws_idx, spec.ws_dt);
            float wv;
            if (spec.scheme == QSCHEME_NF4) {
                wv = kNF4LUT[q & 0x0F] * ws;
            } else if (spec.scheme == QSCHEME_FP4) {
                wv = kFP4E2M1LUT[q & 0x0F] * ws;
            } else {
                float wz = 0.0f;
                if (spec.has_w_zp) {
                    uint64_t wz_idx = (d0 / spec.wz_row_blk) * spec.wz_num_col_blks + (d1 / spec.wz_col_blk);
                    wz = load_any_f32(w_zp, wz_idx, spec.wz_dt);
                }
                wv = (static_cast<float>(q) - wz) * ws;
            }
            acc += dzv * wv;
        }

        acc = warp_sum_f32(acc);
        if (lane == 0U) {
            store_float_elem(dx, mk, spec.out_dt, acc);
        }
    }
}

extern "C" __global__ void quant_dense_vjp_ggml(
    const uint8_t* dz, const uint8_t* w,
    uint8_t* dx, QuantDenseSpec spec
) {
    uint64_t total_dx = spec.M * spec.K;
    uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31U;
    uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;

    for (uint64_t mk = warp_id; mk < total_dx; mk += num_warps) {
        uint64_t m = mk / spec.K;
        uint64_t k = mk % spec.K;
        uint64_t blk = k / spec.vpb;
        uint32_t elem_in_blk = static_cast<uint32_t>(k % spec.vpb);
        float acc = 0.0f;

        for (uint64_t n = lane; n < spec.N; n += 32ULL) {
            float dzv = load_any_f32(dz, m * spec.N + n, spec.out_dt);
            const uint8_t* w_blk = w + n * spec.w_bytes_per_row + blk * spec.bpb_w;
            float wv = ggml_dequant_elem(spec.ggml_w_type, w_blk, elem_in_blk);
            acc += dzv * wv;
        }

        acc = warp_sum_f32(acc);
        if (lane == 0U) {
            store_float_elem(dx, mk, spec.out_dt, acc);
        }
    }
}
