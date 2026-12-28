// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Ampere+ (compute_80) INT8 Tensor Core MMQ (Matrix-Matrix Quantized) kernels for
// FusedQuantizedDense prefill / batching across all 12 QuantGGML block formats
// (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K)
// and QuantLinear (Int8/Uint8/Int4/Uint4/Int2/Uint2).
//
// Activations X[M, K] (Float32 / Float16 / BFloat16) are dynamically quantized once
// into an SoA Q8_1 representation (16-byte aligned int8_t[M, K] + 8-byte XQ8BlockMeta
// per 32-element block) and multiplied against compressed weights directly in shared
// memory using cp.async, ldmatrix.x4, and hardware mma.sync.aligned.m16n8k32 / m16n8k16
// INT8 Tensor Core ops without materializing dequantized [N, K] float weights in VRAM.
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
#define QDT_INT4     11U
#define QDT_UINT4    12U
#define QDT_INT2     13U
#define QDT_UINT2    14U

// GGMLQuantType codes matching compute.GGMLQuantType.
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

#define SELU_ALPHA_F32     1.6732632423543772848170429916717f
#define SELU_SCALE_F32     1.0507009873554804934193349852946f
#define SQRT_2_OVER_PI_F32 0.79788456080286535587989211986876f
#define INV_SQRT_2_F32     0.70710678118654752440084436210485f

__device__ __constant__ int8_t kMMQIQ4NLLUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
};

// ============================================================================
// Shared SoA Q8_1 Activation Block Metadata & Descriptors
// ============================================================================

// Per-32-element activation metadata (8 bytes, 8-byte aligned).
// Default mode (q2k_mode == 0): d = amax/127, s = d * sum(qs[0..31]).
// Q2_K mode    (q2k_mode == 1): d = amax/127, sum_lo = sum(qs[0..15]), sum_hi = sum(qs[16..31]).
struct __align__(8) XQ8BlockMeta {
    float d;
    union {
        float s;
        struct {
            int16_t sum_lo;
            int16_t sum_hi;
        } sums;
    };
};
static_assert(sizeof(XQ8BlockMeta) == 8, "XQ8BlockMeta must be 8 bytes");

// QuantMMQSpec matches ptx.QuantMMQSpec in internal/ptx/quant_specs.go (64 bytes, 8-byte aligned).
struct QuantMMQSpec {
    uint64_t M;
    uint64_t K;
    uint64_t N;
    uint64_t w_bytes_per_row;
    uint32_t out_dt;
    uint32_t bias_dt;
    uint32_t has_bias;
    uint32_t act_type;
    uint32_t grid_m;
    uint32_t grid_n;
    uint32_t ggml_type;
    uint32_t _pad1;
};
static_assert(sizeof(QuantMMQSpec) == 64, "QuantMMQSpec size mismatch");

// QuantMMQLinearSpec matches ptx.QuantMMQLinearSpec in internal/ptx/quant_specs.go (120 bytes, 8-byte aligned).
struct QuantMMQLinearSpec {
    uint64_t M;
    uint64_t K;
    uint64_t N;
    uint64_t ws_row_blk;
    uint64_t ws_col_blk;
    uint64_t ws_num_col_blks;
    uint64_t wz_row_blk;
    uint64_t wz_col_blk;
    uint64_t wz_num_col_blks;
    uint32_t weight_layout; // 0 = [K, N], 1 = [N, K]
    uint32_t w_dt;
    uint32_t ws_dt;
    uint32_t wz_dt;
    uint32_t has_w_zp;
    uint32_t out_dt;
    uint32_t bias_dt;
    uint32_t has_bias;
    uint32_t act_type;
    uint32_t grid_m;
    uint32_t grid_n;
    uint32_t _pad0;
};
static_assert(sizeof(QuantMMQLinearSpec) == 120, "QuantMMQLinearSpec size mismatch");

// ============================================================================
// Low-level Helpers & PTX INT8 Tensor Core Intrinsics (sm_80+)
// ============================================================================

__device__ __forceinline__ uint16_t mmq_read_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t mmq_read_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ float mmq_read_f32(const uint8_t* p) {
    return __uint_as_float(mmq_read_u32(p));
}

// Fast 16-byte load handling 16-byte, 4-byte, and 2-byte aligned pointers safely (100% in-bounds).
__device__ __forceinline__ uint4 mmq_load_u4_align2(const uint8_t* p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    if ((addr & 15U) == 0U) {
        return *reinterpret_cast<const uint4*>(p);
    }
    if ((addr & 3U) == 0U) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p);
        return make_uint4(p32[0], p32[1], p32[2], p32[3]);
    }
    uint32_t head = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p));
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p + 2U);
    uint32_t m0 = p32[0], m1 = p32[1], m2 = p32[2];
    uint32_t tail = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p + 14U));
    return make_uint4(
        head | (m0 << 16),
        __funnelshift_r(m0, m1, 16),
        __funnelshift_r(m1, m2, 16),
        (m2 >> 16) | (tail << 16));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_ca_8(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    int32_t z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
}

__device__ __forceinline__ void mma_m16n8k16_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1,
    uint32_t b0
) {
    int32_t z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "r"(z), "r"(z), "r"(z), "r"(z));
}

__device__ __forceinline__ uint32_t pack4_i8(int32_t b0, int32_t b1, int32_t b2, int32_t b3) {
    return (static_cast<uint32_t>(b0) & 0xFFU) |
           ((static_cast<uint32_t>(b1) & 0xFFU) << 8) |
           ((static_cast<uint32_t>(b2) & 0xFFU) << 16) |
           ((static_cast<uint32_t>(b3) & 0xFFU) << 24);
}

__device__ __forceinline__ float mmq_load_float(const uint8_t* ptr, uint64_t idx, uint32_t dt) {
    switch (dt) {
        case QDT_FLOAT32:  return reinterpret_cast<const float*>(ptr)[idx];
        case QDT_FLOAT16:  return f16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
        case QDT_BFLOAT16: return bf16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
        default:           return 0.0f;
    }
}

__device__ __forceinline__ int32_t mmq_load_int_elem(const uint8_t* ptr, uint64_t idx, uint32_t dt) {
    switch (dt) {
        case QDT_INT8:
            return static_cast<int32_t>(reinterpret_cast<const int8_t*>(ptr)[idx]);
        case QDT_UINT8:
            return static_cast<int32_t>(ptr[idx]);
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

__device__ __forceinline__ void mmq_store_float(uint8_t* ptr, uint64_t idx, uint32_t dt, float v) {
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

__device__ __forceinline__ float mmq_apply_act(float x, uint32_t act) {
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

__device__ __forceinline__ void mmq_get_scale_min_k4(uint32_t j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4U) {
        d = q[j] & 63U;
        m = q[j + 4U] & 63U;
    } else {
        d = (q[j + 4U] & 0x0FU) | ((q[j - 4U] >> 6) << 4);
        m = (q[j + 4U] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ int32_t mmq_get_scale_q3k(uint32_t idx, const uint8_t* scales) {
    uint32_t grp = idx >> 2;
    uint32_t i = idx & 3U;
    uint8_t lo4;
    if (grp == 0U)      lo4 = scales[i] & 0x0FU;
    else if (grp == 1U) lo4 = scales[4U + i] & 0x0FU;
    else if (grp == 2U) lo4 = scales[i] >> 4;
    else                lo4 = scales[4U + i] >> 4;
    uint8_t hi2 = (scales[8U + i] >> (grp * 2U)) & 3U;
    return static_cast<int32_t>(lo4 | (hi2 << 4)) - 32;
}

// ============================================================================
// 1. Dynamic SoA Q8_1 Activation Quantizer: X[M, K] -> (x_qs[M, K], x_meta[M, K/32])
// ============================================================================

extern "C" __global__ void quant_x_to_q8_1_soa(
    const uint8_t* __restrict__ x,
    int8_t* __restrict__ x_qs,
    XQ8BlockMeta* __restrict__ x_meta,
    uint64_t total_blocks,
    uint32_t x_dt,
    uint32_t q2k_mode
) {
    uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31U;
    uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;

    for (uint64_t blk = warp_id; blk < total_blocks; blk += num_warps) {
        float v = mmq_load_float(x, blk * 32ULL + lane, x_dt);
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

        int32_t sum_half = q;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sum_half += __shfl_xor_sync(0xFFFFFFFFU, sum_half, off);
        }
        int32_t sum_hi = __shfl_sync(0xFFFFFFFFU, sum_half, 16);
        if (lane == 0U) {
            XQ8BlockMeta meta;
            meta.d = d;
            if (q2k_mode) {
                meta.sums.sum_lo = static_cast<int16_t>(sum_half);
                meta.sums.sum_hi = static_cast<int16_t>(sum_hi);
            } else {
                meta.s = d * static_cast<float>(sum_half + sum_hi);
            }
            x_meta[blk] = meta;
        }
    }
}

// ============================================================================
// 2. Shared-Memory XOR Swizzle Helpers (Zero Bank Conflicts, 0 Padding)
//    Row stride = 64 bytes = 4 uint4s.
// ============================================================================

__device__ __forceinline__ uint32_t swiz_q(uint32_t row, uint32_t q) {
    return q ^ ((row >> 1) & 3U);
}

__device__ __forceinline__ void smem_store_u4(uint4* smem, uint32_t row, uint32_t q, uint4 val) {
    smem[row * 4U + swiz_q(row, q)] = val;
}

// ============================================================================
// 3. Family-Dispatched GGML Weight Tile Unpackers (4 families covering all 12 types)
//    Family 0 (Sym): Q8_0, Q4_0, Q5_0, IQ4_NL, Q8_K    (BlockK=32, HasOffset=false)
//    Family 1 (Aff): Q4_K, Q5_K, Q4_1, Q5_1            (BlockK=32, HasOffset=true)
//    Family 2 (Q2K): Q2_K                              (BlockK=32, HasOffset=true, IsQ2K=true)
//    Family 3 (K16): Q6_K, Q3_K                        (BlockK=16, HasOffset=false)
//
//    Transposed scale layout smem_B_scale[2][BN] enables single float4 LDS.128 loads
//    for adjacent (c0, c0+1) columns in the MMA loop.
// ============================================================================

template <int Family, int BN>
__device__ __forceinline__ void load_ggml_w_tile(
    const uint8_t* __restrict__ w,
    uint64_t N, uint64_t K, uint64_t w_bytes_per_row, uint32_t ggml_type,
    uint64_t block_n, uint64_t k_base,
    uint32_t tid,
    uint4* smem_B, float2 smem_B_scale[2][BN], float smem_B_s2[2][Family == 2 ? BN : 1]
) {
    const uint32_t n_local = tid >> 1;
    const uint32_t kb = tid & 1U;
    const uint64_t n_global = block_n + n_local;

    if constexpr (Family == 4) {
        // Dedicated zero-branch 2x-coalesced split loader for Q4_K (fallback when not using cp.async raw path).
        if (n_global >= N || k_base >= K) {
            smem_store_u4(smem_B, n_local, kb, make_uint4(0U, 0U, 0U, 0U));
            smem_store_u4(smem_B, n_local, 2U + kb, make_uint4(0U, 0U, 0U, 0U));
            smem_B_scale[kb][n_local] = make_float2(0.0f, 0.0f);
            return;
        }
        const uint8_t* w_row = w + n_global * w_bytes_per_row;
        const uint32_t chunk = static_cast<uint32_t>((k_base >> 6) & 3ULL);
        const uint32_t sub = chunk * 2U + kb;
        const uint8_t* blk = w_row + (k_base >> 8) * 144ULL;
        uint4 p = reinterpret_cast<const uint4*>(blk + 16U + chunk * 32U)[kb];
        smem_store_u4(smem_B, n_local, kb, make_uint4(
            p.x & 0x0F0F0F0FU, p.y & 0x0F0F0F0FU, p.z & 0x0F0F0F0FU, p.w & 0x0F0F0F0FU));
        smem_store_u4(smem_B, n_local, 2U + kb, make_uint4(
            (p.x >> 4) & 0x0F0F0F0FU, (p.y >> 4) & 0x0F0F0F0FU, (p.z >> 4) & 0x0F0F0F0FU, (p.w >> 4) & 0x0F0F0F0FU));
        uint4 hdr = *reinterpret_cast<const uint4*>(blk);
        float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
        const uint32_t sh = (sub & 3U) * 8U;
        uint32_t sc, mn;
        if (chunk < 2U) {
            sc = (hdr.y >> sh) & 63U;
            mn = (hdr.z >> sh) & 63U;
        } else {
            const uint32_t bw = hdr.w >> sh;
            const uint32_t by = hdr.y >> sh;
            const uint32_t bz = hdr.z >> sh;
            sc = (bw & 0x0FU) | ((by >> 2) & 0x30U);
            mn = ((bw >> 4) & 0x0FU) | ((bz >> 2) & 0x30U);
        }
        smem_B_scale[kb][n_local] = make_float2(dm.x * static_cast<float>(sc), -dm.y * static_cast<float>(mn));
        return;
    }

    if constexpr (Family == 1) {
        if (ggml_type == GGML_Q5_K) {
            if (n_global >= N || k_base >= K) {
                smem_store_u4(smem_B, n_local, kb, make_uint4(0U, 0U, 0U, 0U));
                smem_store_u4(smem_B, n_local, 2U + kb, make_uint4(0U, 0U, 0U, 0U));
                smem_B_scale[kb][n_local] = make_float2(0.0f, 0.0f);
                return;
            }
            const uint8_t* w_row = w + n_global * w_bytes_per_row;
            const uint32_t chunk = static_cast<uint32_t>((k_base >> 6) & 3ULL);
            const uint32_t sub = chunk * 2U + kb;
            const uint8_t* blk = w_row + (k_base >> 8) * 176ULL;
            uint4 hdr = *reinterpret_cast<const uint4*>(blk);
            float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
            const uint32_t sh = (sub & 3U) * 8U;
            uint32_t sc, mn;
            if (chunk < 2U) {
                sc = (hdr.y >> sh) & 63U;
                mn = (hdr.z >> sh) & 63U;
            } else {
                const uint32_t bw = hdr.w >> sh;
                const uint32_t by = hdr.y >> sh;
                const uint32_t bz = hdr.z >> sh;
                sc = (bw & 0x0FU) | ((by >> 2) & 0x30U);
                mn = ((bw >> 4) & 0x0FU) | ((bz >> 2) & 0x30U);
            }
            smem_B_scale[kb][n_local] = make_float2(dm.x * static_cast<float>(sc), -dm.y * static_cast<float>(mn));
            uint4 h = reinterpret_cast<const uint4*>(blk + 16U)[kb];
            uint4 p = reinterpret_cast<const uint4*>(blk + 48U + chunk * 32U)[kb];
            uint32_t sub0 = chunk * 2U;
            uint32_t sub1 = sub0 + 1U;
            auto hi_bit = [](uint32_t h_w, uint32_t s) -> uint32_t {
                return ((s <= 4U) ? (h_w << (4U - s)) : (h_w >> (s - 4U))) & 0x10101010U;
            };
            uint4 ulo = make_uint4(
                (p.x & 0x0F0F0F0FU) | hi_bit(h.x, sub0), (p.y & 0x0F0F0F0FU) | hi_bit(h.y, sub0),
                (p.z & 0x0F0F0F0FU) | hi_bit(h.z, sub0), (p.w & 0x0F0F0F0FU) | hi_bit(h.w, sub0));
            uint4 uhi = make_uint4(
                ((p.x >> 4) & 0x0F0F0F0FU) | hi_bit(h.x, sub1), ((p.y >> 4) & 0x0F0F0F0FU) | hi_bit(h.y, sub1),
                ((p.z >> 4) & 0x0F0F0F0FU) | hi_bit(h.z, sub1), ((p.w >> 4) & 0x0F0F0F0FU) | hi_bit(h.w, sub1));
            smem_store_u4(smem_B, n_local, kb, ulo);
            smem_store_u4(smem_B, n_local, 2U + kb, uhi);
            return;
        }
    }

    const uint64_t k_col = k_base + static_cast<uint64_t>(kb) * 32ULL;
    const uint32_t q0 = kb * 2U;
    if (n_global >= N || k_col >= K) {
        smem_store_u4(smem_B, n_local, q0, make_uint4(0U, 0U, 0U, 0U));
        smem_store_u4(smem_B, n_local, q0 + 1U, make_uint4(0U, 0U, 0U, 0U));
        smem_B_scale[kb][n_local] = make_float2(0.0f, 0.0f);
        if constexpr (Family == 2) {
            smem_B_s2[kb][n_local] = 0.0f;
        }
        return;
    }

    const uint8_t* w_row = w + n_global * w_bytes_per_row;
    uint4 u_lo = make_uint4(0U, 0U, 0U, 0U), u_hi = make_uint4(0U, 0U, 0U, 0U);
    float s0 = 0.0f, s1 = 0.0f;

    if constexpr (Family == 0) {
        switch (ggml_type) {
            case GGML_Q8_0: {
                const uint8_t* blk = w_row + (k_col >> 5) * 34ULL;
                if ((reinterpret_cast<uintptr_t>(blk) & 3U) == 0U) {
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk);
                    uint32_t w0 = p32[0], w1 = p32[1], w2 = p32[2], w3 = p32[3];
                    uint32_t w4 = p32[4], w5 = p32[5], w6 = p32[6], w7 = p32[7];
                    uint32_t tail = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(blk + 32U));
                    s0 = f16_to_f32(static_cast<uint16_t>(w0 & 0xFFFFU));
                    u_lo = make_uint4(
                        __funnelshift_r(w0, w1, 16), __funnelshift_r(w1, w2, 16),
                        __funnelshift_r(w2, w3, 16), __funnelshift_r(w3, w4, 16));
                    u_hi = make_uint4(
                        __funnelshift_r(w4, w5, 16), __funnelshift_r(w5, w6, 16),
                        __funnelshift_r(w6, w7, 16), (w7 >> 16) | (tail << 16));
                } else {
                    s0 = f16_to_f32(*reinterpret_cast<const uint16_t*>(blk));
                    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk + 2U);
                    u_lo = make_uint4(q32[0], q32[1], q32[2], q32[3]);
                    u_hi = make_uint4(q32[4], q32[5], q32[6], q32[7]);
                }
                break;
            }
            case GGML_Q4_0: {
                const uint8_t* blk = w_row + (k_col >> 5) * 18ULL;
                s0 = f16_to_f32(mmq_read_u16(blk));
                uint4 p = mmq_load_u4_align2(blk + 2U);
                u_lo = make_uint4(
                    __vsub4(p.x & 0x0F0F0F0FU, 0x08080808U), __vsub4(p.y & 0x0F0F0F0FU, 0x08080808U),
                    __vsub4(p.z & 0x0F0F0F0FU, 0x08080808U), __vsub4(p.w & 0x0F0F0F0FU, 0x08080808U));
                u_hi = make_uint4(
                    __vsub4((p.x >> 4) & 0x0F0F0F0FU, 0x08080808U), __vsub4((p.y >> 4) & 0x0F0F0F0FU, 0x08080808U),
                    __vsub4((p.z >> 4) & 0x0F0F0F0FU, 0x08080808U), __vsub4((p.w >> 4) & 0x0F0F0F0FU, 0x08080808U));
                break;
            }
            case GGML_Q5_0: {
                const uint8_t* blk = w_row + (k_col >> 5) * 22ULL;
                s0 = f16_to_f32(mmq_read_u16(blk));
                uint32_t qh = mmq_read_u32(blk + 2U);
                uint4 p = mmq_load_u4_align2(blk + 6U);
                auto unpack_q5 = [](uint32_t q_w, uint32_t hb4, uint32_t sh) -> uint32_t {
                    uint32_t lo4 = (q_w >> sh) & 0x0F0F0F0FU;
                    uint32_t hi1 = ((hb4 & 1U) << 4) | ((hb4 & 2U) << 11) | ((hb4 & 4U) << 18) | ((hb4 & 8U) << 25);
                    return __vsub4(lo4 | hi1, 0x10101010U);
                };
                u_lo = make_uint4(unpack_q5(p.x, qh, 0U), unpack_q5(p.y, qh >> 4, 0U),
                                  unpack_q5(p.z, qh >> 8, 0U), unpack_q5(p.w, qh >> 12, 0U));
                u_hi = make_uint4(unpack_q5(p.x, qh >> 16, 4U), unpack_q5(p.y, qh >> 20, 4U),
                                  unpack_q5(p.z, qh >> 24, 4U), unpack_q5(p.w, qh >> 28, 4U));
                break;
            }
            case GGML_IQ4_NL: {
                const uint8_t* blk = w_row + (k_col >> 5) * 18ULL;
                s0 = f16_to_f32(mmq_read_u16(blk));
                uint4 p = mmq_load_u4_align2(blk + 2U);
                auto lut4 = [](uint32_t w4, uint32_t sh) -> uint32_t {
                    return pack4_i8(
                        kMMQIQ4NLLUT[(w4 >> sh) & 0x0FU], kMMQIQ4NLLUT[(w4 >> (sh + 8U)) & 0x0FU],
                        kMMQIQ4NLLUT[(w4 >> (sh + 16U)) & 0x0FU], kMMQIQ4NLLUT[(w4 >> (sh + 24U)) & 0x0FU]);
                };
                u_lo = make_uint4(lut4(p.x, 0U), lut4(p.y, 0U), lut4(p.z, 0U), lut4(p.w, 0U));
                u_hi = make_uint4(lut4(p.x, 4U), lut4(p.y, 4U), lut4(p.z, 4U), lut4(p.w, 4U));
                break;
            }
            case GGML_Q8_K: {
                const uint8_t* blk = w_row + (k_col >> 8) * 292ULL;
                uint32_t sub = static_cast<uint32_t>((k_col >> 5) & 7ULL);
                s0 = mmq_read_f32(blk);
                const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk + 4U + sub * 32U);
                u_lo = make_uint4(q32[0], q32[1], q32[2], q32[3]);
                u_hi = make_uint4(q32[4], q32[5], q32[6], q32[7]);
                break;
            }
        }
    } else if constexpr (Family == 1) {
        if (ggml_type == GGML_Q4_1) {
            const uint8_t* blk = w_row + (k_col >> 5) * 20ULL;
            s0 = f16_to_f32(mmq_read_u16(blk));
            s1 = f16_to_f32(mmq_read_u16(blk + 2U));
            uint4 p = mmq_load_u4_align2(blk + 4U);
            u_lo = make_uint4(p.x & 0x0F0F0F0FU, p.y & 0x0F0F0F0FU, p.z & 0x0F0F0F0FU, p.w & 0x0F0F0F0FU);
            u_hi = make_uint4((p.x >> 4) & 0x0F0F0F0FU, (p.y >> 4) & 0x0F0F0F0FU, (p.z >> 4) & 0x0F0F0F0FU, (p.w >> 4) & 0x0F0F0F0FU);
        } else { // GGML_Q5_1
            const uint8_t* blk = w_row + (k_col >> 5) * 24ULL;
            s0 = f16_to_f32(mmq_read_u16(blk));
            s1 = f16_to_f32(mmq_read_u16(blk + 2U));
            uint32_t qh = mmq_read_u32(blk + 4U);
            uint4 p = mmq_load_u4_align2(blk + 8U);
            auto unpack_q5u = [](uint32_t q_w, uint32_t hb4, uint32_t sh) -> uint32_t {
                uint32_t lo4 = (q_w >> sh) & 0x0F0F0F0FU;
                uint32_t hi1 = ((hb4 & 1U) << 4) | ((hb4 & 2U) << 11) | ((hb4 & 4U) << 18) | ((hb4 & 8U) << 25);
                return lo4 | hi1;
            };
            u_lo = make_uint4(unpack_q5u(p.x, qh, 0U), unpack_q5u(p.y, qh >> 4, 0U),
                              unpack_q5u(p.z, qh >> 8, 0U), unpack_q5u(p.w, qh >> 12, 0U));
            u_hi = make_uint4(unpack_q5u(p.x, qh >> 16, 4U), unpack_q5u(p.y, qh >> 20, 4U),
                              unpack_q5u(p.z, qh >> 24, 4U), unpack_q5u(p.w, qh >> 28, 4U));
        }
    } else if constexpr (Family == 2) {
        // GGML_Q2_K
        const uint8_t* blk = w_row + (k_col >> 8) * 84ULL;
        uint32_t sub = static_cast<uint32_t>((k_col >> 5) & 7ULL);
        uint32_t half = sub >> 2;
        uint32_t j = sub & 3U;
        float d = f16_to_f32(mmq_read_u16(blk + 80U));
        float dmin = f16_to_f32(mmq_read_u16(blk + 82U));
        uint8_t sc_byte0 = blk[sub * 2U];
        uint8_t sc_byte1 = blk[sub * 2U + 1U];
        uint32_t sc0 = sc_byte0 & 0x0FU;
        uint32_t mn0 = sc_byte0 >> 4;
        uint32_t sc1 = sc_byte1 & 0x0FU;
        uint32_t mn1 = sc_byte1 >> 4;
        uint32_t shift = j * 2U;
        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk + 16U + half * 32U);
        u_lo = make_uint4(
            ((q32[0] >> shift) & 0x03030303U) * sc0, ((q32[1] >> shift) & 0x03030303U) * sc0,
            ((q32[2] >> shift) & 0x03030303U) * sc0, ((q32[3] >> shift) & 0x03030303U) * sc0);
        u_hi = make_uint4(
            ((q32[4] >> shift) & 0x03030303U) * sc1, ((q32[5] >> shift) & 0x03030303U) * sc1,
            ((q32[6] >> shift) & 0x03030303U) * sc1, ((q32[7] >> shift) & 0x03030303U) * sc1);
        s0 = d;
        s1 = -dmin * static_cast<float>(mn0);
        smem_B_s2[kb][n_local] = -dmin * static_cast<float>(mn1);
    } else {
        // Family 3: GGML_Q6_K and GGML_Q3_K (BlockK = 16)
        if (ggml_type == GGML_Q6_K) {
            const uint8_t* blk = w_row + (k_col >> 8) * 210ULL;
            uint32_t sub = static_cast<uint32_t>((k_col >> 5) & 7ULL);
            uint32_t half = sub >> 2;
            uint32_t q_grp = sub & 3U;
            float d = f16_to_f32(mmq_read_u16(blk + 208U));
            uint32_t is_base = half * 8U + q_grp * 2U;
            s0 = d * static_cast<float>(static_cast<int8_t>(blk[192U + is_base]));
            s1 = d * static_cast<float>(static_cast<int8_t>(blk[192U + is_base + 1U]));
            const uint8_t* ql = blk + half * 64U + (q_grp & 1U) * 32U;
            const uint8_t* qh = blk + 128U + half * 32U;
            uint4 l0 = mmq_load_u4_align2(ql);
            uint4 l1 = mmq_load_u4_align2(ql + 16U);
            uint4 h0 = mmq_load_u4_align2(qh);
            uint4 h1 = mmq_load_u4_align2(qh + 16U);
            uint32_t ql_sh = (q_grp >= 2U) ? 4U : 0U;
            uint32_t qh_sh = q_grp * 2U;
            auto unpack_q6k = [ql_sh, qh_sh](uint32_t ql_w, uint32_t qh_w) -> uint32_t {
                uint32_t lo4 = (ql_w >> ql_sh) & 0x0F0F0F0FU;
                uint32_t hi2 = ((qh_w >> qh_sh) & 0x03030303U) << 4;
                return __vsub4(lo4 | hi2, 0x20202020U);
            };
            u_lo = make_uint4(unpack_q6k(l0.x, h0.x), unpack_q6k(l0.y, h0.y), unpack_q6k(l0.z, h0.z), unpack_q6k(l0.w, h0.w));
            u_hi = make_uint4(unpack_q6k(l1.x, h1.x), unpack_q6k(l1.y, h1.y), unpack_q6k(l1.z, h1.z), unpack_q6k(l1.w, h1.w));
        } else { // GGML_Q3_K
            const uint8_t* blk = w_row + (k_col >> 8) * 110ULL;
            uint32_t sub = static_cast<uint32_t>((k_col >> 5) & 7ULL);
            uint32_t half = sub >> 2;
            uint32_t j = sub & 3U;
            float d_all = f16_to_f32(mmq_read_u16(blk + 108U));
            int32_t sc0 = mmq_get_scale_q3k(sub * 2U, blk + 96U);
            int32_t sc1 = mmq_get_scale_q3k(sub * 2U + 1U, blk + 96U);
            s0 = d_all * static_cast<float>(sc0);
            s1 = d_all * static_cast<float>(sc1);
            uint4 h0 = mmq_load_u4_align2(blk);
            uint4 h1 = mmq_load_u4_align2(blk + 16U);
            uint4 p0 = mmq_load_u4_align2(blk + 32U + half * 32U);
            uint4 p1 = mmq_load_u4_align2(blk + 48U + half * 32U);
            uint32_t shift = j * 2U;
            auto unpack_q3k = [shift, sub](uint32_t q_w, uint32_t h_w) -> uint32_t {
                uint32_t lo2 = (q_w >> shift) & 0x03030303U;
                uint32_t sub4 = ((~(h_w >> sub)) & 0x01010101U) << 2;
                return __vsub4(lo2, sub4);
            };
            u_lo = make_uint4(unpack_q3k(p0.x, h0.x), unpack_q3k(p0.y, h0.y), unpack_q3k(p0.z, h0.z), unpack_q3k(p0.w, h0.w));
            u_hi = make_uint4(unpack_q3k(p1.x, h1.x), unpack_q3k(p1.y, h1.y), unpack_q3k(p1.z, h1.z), unpack_q3k(p1.w, h1.w));
        }
    }

    smem_store_u4(smem_B, n_local, q0, u_lo);
    smem_store_u4(smem_B, n_local, q0 + 1U, u_hi);
    smem_B_scale[kb][n_local] = make_float2(s0, s1);
}

// ============================================================================
// 4. Shared Tensor Core MMA Compute Stage (ldmatrix.x4 + LDS.128)
// ============================================================================

template <int BM, int BN, int WM, int WN, bool HasOffset, bool IsQ2K, int BlockK>
__device__ __forceinline__ void mmq_mma_stage(
    const uint4* sA,
    const XQ8BlockMeta sA_meta[2][BM],
    const uint4* sB,
    const float2 sB_scale[2][BN],
    const float sB_s2[2][IsQ2K ? BN : 1],
    uint32_t warp_m_base,
    uint32_t warp_n_base,
    uint32_t lane,
    uint32_t gid,
    uint32_t tid_g,
    float acc[WM][WN][4]
) {
    const uint32_t m_idx = (lane >> 3) & 3U;
    const uint32_t r_in = lane & 7U;

    #pragma unroll 1
    for (int kb = 0; kb < 2; ++kb) {
        const uint32_t q_lo = static_cast<uint32_t>(kb * 2);
        const uint32_t q_hi = q_lo + 1U;

        if constexpr (BlockK == 32) {
            // Load ALL WN B tiles via 1 (WN==2) or 2 (WN==4) ldmatrix.x4 instructions.
            uint32_t bf[WN][2];
            {
                uint32_t q_sel = (m_idx & 1U) ? q_hi : q_lo;
                uint32_t r0 = warp_n_base + (m_idx >> 1) * 8U + r_in;
                ldmatrix_x4(bf[0][0], bf[0][1], bf[1][0], bf[1][1], &sB[r0 * 4U + swiz_q(r0, q_sel)]);
                if constexpr (WN >= 4) {
                    uint32_t r1 = warp_n_base + 16U + (m_idx >> 1) * 8U + r_in;
                    ldmatrix_x4(bf[2][0], bf[2][1], bf[3][0], bf[3][1], &sB[r1 * 4U + swiz_q(r1, q_sel)]);
                }
            }

            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                uint32_t a_row = warp_m_base + mi * 16U + ((m_idx & 1U) ? 8U : 0U) + r_in;
                uint32_t a_q = (m_idx >= 2U) ? q_hi : q_lo;
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, &sA[a_row * 4U + swiz_q(a_row, a_q)]);

                uint32_t r0 = warp_m_base + mi * 16U + gid;
                uint32_t r1 = r0 + 8U;
                XQ8BlockMeta m0 = sA_meta[kb][r0];
                XQ8BlockMeta m1 = sA_meta[kb][r1];
                float xd0 = m0.d, xd1 = m1.d;
                float xs0 = 0.0f, xs1 = 0.0f, xs0_hi = 0.0f, xs1_hi = 0.0f;
                if constexpr (IsQ2K) {
                    xs0 = xd0 * static_cast<float>(m0.sums.sum_lo);
                    xs1 = xd1 * static_cast<float>(m1.sums.sum_lo);
                    xs0_hi = xd0 * static_cast<float>(m0.sums.sum_hi);
                    xs1_hi = xd1 * static_cast<float>(m1.sums.sum_hi);
                } else if constexpr (HasOffset) {
                    xs0 = m0.s;
                    xs1 = m1.s;
                }

                #pragma unroll
                for (int ni = 0; ni < WN; ++ni) {
                    int32_t d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, bf[ni][0], bf[ni][1]);

                    uint32_t c0 = warp_n_base + ni * 8U + tid_g * 2U;
                    float4 bsv = *reinterpret_cast<const float4*>(&sB_scale[kb][c0]);
                    if constexpr (IsQ2K) {
                        float2 bs2 = *reinterpret_cast<const float2*>(&sB_s2[kb][c0]);
                        acc[mi][ni][0] = fmaf(xd0 * bsv.x, __int2float_rn(d0), fmaf(xs0, bsv.y, fmaf(xs0_hi, bs2.x, acc[mi][ni][0])));
                        acc[mi][ni][1] = fmaf(xd0 * bsv.z, __int2float_rn(d1), fmaf(xs0, bsv.w, fmaf(xs0_hi, bs2.y, acc[mi][ni][1])));
                        acc[mi][ni][2] = fmaf(xd1 * bsv.x, __int2float_rn(d2), fmaf(xs1, bsv.y, fmaf(xs1_hi, bs2.x, acc[mi][ni][2])));
                        acc[mi][ni][3] = fmaf(xd1 * bsv.z, __int2float_rn(d3), fmaf(xs1, bsv.w, fmaf(xs1_hi, bs2.y, acc[mi][ni][3])));
                    } else if constexpr (HasOffset) {
                        acc[mi][ni][0] = fmaf(xd0 * bsv.x, __int2float_rn(d0), fmaf(xs0, bsv.y, acc[mi][ni][0]));
                        acc[mi][ni][1] = fmaf(xd0 * bsv.z, __int2float_rn(d1), fmaf(xs0, bsv.w, acc[mi][ni][1]));
                        acc[mi][ni][2] = fmaf(xd1 * bsv.x, __int2float_rn(d2), fmaf(xs1, bsv.y, acc[mi][ni][2]));
                        acc[mi][ni][3] = fmaf(xd1 * bsv.z, __int2float_rn(d3), fmaf(xs1, bsv.w, acc[mi][ni][3]));
                    } else {
                        acc[mi][ni][0] = fmaf(xd0 * bsv.x, __int2float_rn(d0), acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(xd0 * bsv.z, __int2float_rn(d1), acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(xd1 * bsv.x, __int2float_rn(d2), acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(xd1 * bsv.z, __int2float_rn(d3), acc[mi][ni][3]);
                    }
                }
            }
        } else {
            // BlockK == 16 (Q6_K, Q3_K): ldmatrix loads B tiles and A tiles cleanly for WM=1/2/4, WN=2/4.
            #pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                uint32_t q_half = (half == 0) ? q_lo : q_hi;
                uint32_t bf[WN];
                if constexpr (WN == 2) {
                    uint32_t b_row = warp_n_base + (m_idx & 1U) * 8U + r_in;
                    ldmatrix_x2(bf[0], bf[1], &sB[b_row * 4U + swiz_q(b_row, q_half)]);
                } else {
                    uint32_t b_row = warp_n_base + m_idx * 8U + r_in;
                    ldmatrix_x4(bf[0], bf[1], bf[2], bf[3], &sB[b_row * 4U + swiz_q(b_row, q_half)]);
                }
                if constexpr (WM == 1) {
                    uint32_t a0, a1;
                    uint32_t a_row = warp_m_base + (m_idx & 1U) * 8U + r_in;
                    ldmatrix_x2(a0, a1, &sA[a_row * 4U + swiz_q(a_row, q_half)]);
                    uint32_t r0 = warp_m_base + gid;
                    float xd0 = sA_meta[kb][r0].d;
                    float xd1 = sA_meta[kb][r0 + 8U].d;
                    #pragma unroll
                    for (int ni = 0; ni < WN; ++ni) {
                        int32_t d0, d1, d2, d3;
                        mma_m16n8k16_s8(d0, d1, d2, d3, a0, a1, bf[ni]);
                        uint32_t c0 = warp_n_base + ni * 8U + tid_g * 2U;
                        float4 bsv = *reinterpret_cast<const float4*>(&sB_scale[kb][c0]);
                        float wd0 = (half == 0) ? bsv.x : bsv.y;
                        float wd1 = (half == 0) ? bsv.z : bsv.w;
                        acc[0][ni][0] = fmaf(xd0 * wd0, __int2float_rn(d0), acc[0][ni][0]);
                        acc[0][ni][1] = fmaf(xd0 * wd1, __int2float_rn(d1), acc[0][ni][1]);
                        acc[0][ni][2] = fmaf(xd1 * wd0, __int2float_rn(d2), acc[0][ni][2]);
                        acc[0][ni][3] = fmaf(xd1 * wd1, __int2float_rn(d3), acc[0][ni][3]);
                    }
                } else {
                    #pragma unroll
                    for (int mi_pair = 0; mi_pair < WM; mi_pair += 2) {
                        uint32_t a0_0, a1_0, a0_1, a1_1;
                        uint32_t a_row = warp_m_base + mi_pair * 16U + m_idx * 8U + r_in;
                        ldmatrix_x4(a0_0, a1_0, a0_1, a1_1, &sA[a_row * 4U + swiz_q(a_row, q_half)]);

                        #pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const int mi = mi_pair + p;
                            const uint32_t a0 = (p == 0) ? a0_0 : a0_1;
                            const uint32_t a1 = (p == 0) ? a1_0 : a1_1;
                            uint32_t r0 = warp_m_base + mi * 16U + gid;
                            float xd0 = sA_meta[kb][r0].d;
                            float xd1 = sA_meta[kb][r0 + 8U].d;
                            #pragma unroll
                            for (int ni = 0; ni < WN; ++ni) {
                                int32_t d0, d1, d2, d3;
                                mma_m16n8k16_s8(d0, d1, d2, d3, a0, a1, bf[ni]);
                                uint32_t c0 = warp_n_base + ni * 8U + tid_g * 2U;
                                float4 bsv = *reinterpret_cast<const float4*>(&sB_scale[kb][c0]);
                                float wd0 = (half == 0) ? bsv.x : bsv.y;
                                float wd1 = (half == 0) ? bsv.z : bsv.w;
                                acc[mi][ni][0] = fmaf(xd0 * wd0, __int2float_rn(d0), acc[mi][ni][0]);
                                acc[mi][ni][1] = fmaf(xd0 * wd1, __int2float_rn(d1), acc[mi][ni][1]);
                                acc[mi][ni][2] = fmaf(xd1 * wd0, __int2float_rn(d2), acc[mi][ni][2]);
                                acc[mi][ni][3] = fmaf(xd1 * wd1, __int2float_rn(d3), acc[mi][ni][3]);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// 5. Cooperative Async X Tile Loader (cp.async for both x_qs and x_meta)
// ============================================================================

template <int BM, int NTHREADS>
__device__ __forceinline__ void load_x_tile_async(
    const int8_t* __restrict__ x_qs,
    const XQ8BlockMeta* __restrict__ x_meta,
    uint64_t M, uint64_t K, uint64_t k_blocks_per_row,
    uint64_t block_m, uint64_t k_base,
    uint32_t tid,
    uint4* smem_A, XQ8BlockMeta smem_A_meta[2][BM]
) {
    constexpr uint32_t rows_per_iter = NTHREADS / 4U;
    const uint32_t q = tid & 3U;
    const uint32_t r_off = tid >> 2;
    const uint64_t k_col = k_base + static_cast<uint64_t>(q) * 16ULL;
    const bool k_in = (k_col < K);

    #pragma unroll
    for (uint32_t r_base = 0U; r_base < BM; r_base += rows_per_iter) {
        uint32_t r = r_base + r_off;
        if (r < BM) {
            uint64_t m_global = block_m + r;
            uint4* dst = &smem_A[r * 4U + swiz_q(r, q)];
            if (m_global < M && k_in) {
                cp_async_cg_16(dst, x_qs + m_global * K + k_col);
            } else {
                *dst = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    }

    const uint32_t m_local = tid >> 1;
    if (m_local < BM) {
        const uint32_t kb = tid & 1U;
        const uint64_t m_global = block_m + m_local;
        const uint64_t kb_global = (k_base >> 5) + kb;
        XQ8BlockMeta* dst_meta = &smem_A_meta[kb][m_local];
        if (m_global < M && kb_global < k_blocks_per_row) {
            cp_async_ca_8(dst_meta, &x_meta[m_global * k_blocks_per_row + kb_global]);
        } else {
            XQ8BlockMeta zero_meta;
            zero_meta.d = 0.0f;
            zero_meta.s = 0.0f;
            *dst_meta = zero_meta;
        }
    }
    cp_async_commit();
}

// ============================================================================
// 6. Epilogue: Vectorized Fast Path + Coalesced Shared-Memory General Path
// ============================================================================

template <int BM, int BN, int WARPS_M, int WARPS_N, int WM, int WN>
__device__ __forceinline__ void mmq_store_epilogue(
    float acc[WM][WN][4],
    float* smem_epilogue,
    const uint8_t* __restrict__ bias,
    uint8_t* __restrict__ out,
    uint64_t M, uint64_t N,
    uint64_t block_m, uint64_t block_n,
    uint32_t warp_m, uint32_t warp_m_base, uint32_t warp_n_base,
    uint32_t tid, uint32_t gid, uint32_t tid_g,
    uint32_t out_dt, uint32_t bias_dt, uint32_t has_bias, uint32_t act_type
) {
    if (has_bias == 0U && act_type == ACT_NONE && (N & 1ULL) == 0ULL) {
        if (out_dt == QDT_FLOAT32) {
            float* out_f = reinterpret_cast<float*>(out);
            #pragma unroll
            for (int ni = 0; ni < WN; ++ni) {
                uint64_t n0 = block_n + warp_n_base + ni * 8U + tid_g * 2U;
                if (n0 >= N) continue;
                #pragma unroll
                for (int mi = 0; mi < WM; ++mi) {
                    uint64_t m0 = block_m + warp_m_base + mi * 16U + gid;
                    uint64_t m1 = m0 + 8ULL;
                    if (m0 < M) *reinterpret_cast<float2*>(out_f + m0 * N + n0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                    if (m1 < M) *reinterpret_cast<float2*>(out_f + m1 * N + n0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
            return;
        }
        if (out_dt == QDT_BFLOAT16) {
            uint16_t* out_b = reinterpret_cast<uint16_t*>(out);
            #pragma unroll
            for (int ni = 0; ni < WN; ++ni) {
                uint64_t n0 = block_n + warp_n_base + ni * 8U + tid_g * 2U;
                if (n0 >= N) continue;
                #pragma unroll
                for (int mi = 0; mi < WM; ++mi) {
                    uint64_t m0 = block_m + warp_m_base + mi * 16U + gid;
                    uint64_t m1 = m0 + 8ULL;
                    if (m0 < M) {
                        uint32_t p = static_cast<uint32_t>(f32_to_bf16(acc[mi][ni][0])) |
                                     (static_cast<uint32_t>(f32_to_bf16(acc[mi][ni][1])) << 16);
                        *reinterpret_cast<uint32_t*>(out_b + m0 * N + n0) = p;
                    }
                    if (m1 < M) {
                        uint32_t p = static_cast<uint32_t>(f32_to_bf16(acc[mi][ni][2])) |
                                     (static_cast<uint32_t>(f32_to_bf16(acc[mi][ni][3])) << 16);
                        *reinterpret_cast<uint32_t*>(out_b + m1 * N + n0) = p;
                    }
                }
            }
            return;
        }
    }

    constexpr uint32_t NTHREADS = WARPS_M * WARPS_N * 32U;
    constexpr uint32_t STAGE_ROWS = WARPS_M * 16U;
    constexpr uint32_t STAGE_ELEMS = STAGE_ROWS * BN;
    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
        __syncthreads();
        uint32_t sm_r0 = warp_m * 16U + gid;
        uint32_t sm_r1 = sm_r0 + 8U;
        #pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
            uint32_t sm_c0 = warp_n_base + ni * 8U + tid_g * 2U;
            smem_epilogue[sm_r0 * BN + sm_c0]      = acc[mi][ni][0];
            smem_epilogue[sm_r0 * BN + sm_c0 + 1U] = acc[mi][ni][1];
            smem_epilogue[sm_r1 * BN + sm_c0]      = acc[mi][ni][2];
            smem_epilogue[sm_r1 * BN + sm_c0 + 1U] = acc[mi][ni][3];
        }
        __syncthreads();
        #pragma unroll 1
        for (uint32_t idx = tid; idx < STAGE_ELEMS; idx += NTHREADS) {
            uint32_t sr = idx / BN;
            uint32_t sc = idx % BN;
            uint32_t wm_idx = sr >> 4;
            uint32_t r_in_tile = sr & 15U;
            uint64_t m_global = block_m + wm_idx * (BM / WARPS_M) + static_cast<uint64_t>(mi) * 16ULL + r_in_tile;
            uint64_t n_global = block_n + sc;
            if (m_global < M && n_global < N) {
                float v = smem_epilogue[idx];
                if (has_bias) v += mmq_load_float(bias, n_global, bias_dt);
                if (act_type != ACT_NONE) v = mmq_apply_act(v, act_type);
                mmq_store_float(out, m_global * N + n_global, out_dt, v);
            }
        }
    }
}

__device__ __forceinline__ void mmq_swizzle_cta(
    uint32_t linear_bid, uint32_t grid_m, uint32_t grid_n,
    uint32_t& tile_m, uint32_t& tile_n
) {
    constexpr uint32_t GROUP_M = 8U;
    uint32_t num_in_group = GROUP_M * grid_n;
    uint32_t group_id = linear_bid / num_in_group;
    uint32_t first_m = group_id * GROUP_M;
    uint32_t group_size_m = grid_m - first_m;
    if (group_size_m > GROUP_M) group_size_m = GROUP_M;
    uint32_t in_group = linear_bid - group_id * num_in_group;
    tile_m = first_m + (in_group % group_size_m);
    tile_n = in_group / group_size_m;
}

// ============================================================================
// 7. Double-Buffered GGML MMQ Kernels (4 Families x 2 Tile Sizes = 8 Kernels)
// ============================================================================

template <int Family, int BM, int BN, int WARPS_M, int WARPS_N>
__device__ void mmq_ggml_family_impl(
    const int8_t* __restrict__ x_qs,
    const XQ8BlockMeta* __restrict__ x_meta,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ bias,
    uint8_t* __restrict__ out,
    QuantMMQSpec spec
) {
    constexpr int NTHREADS = WARPS_M * WARPS_N * 32;
    constexpr int WM = (BM / WARPS_M) / 16;
    constexpr int WN = (BN / WARPS_N) / 8;
    constexpr bool HasOffset = (Family == 1 || Family == 2 || Family == 4);
    constexpr bool IsQ2K = (Family == 2);
    constexpr int BlockK = (Family == 3) ? 16 : 32;

    uint32_t tile_m, tile_n;
    mmq_swizzle_cta(blockIdx.x, spec.grid_m, spec.grid_n, tile_m, tile_n);
    const uint64_t block_m = static_cast<uint64_t>(tile_m) * BM;
    const uint64_t block_n = static_cast<uint64_t>(tile_n) * BN;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint32_t warp_m = warp_id / WARPS_N;
    const uint32_t warp_n = warp_id % WARPS_N;
    const uint32_t warp_m_base = warp_m * (BM / WARPS_M);
    const uint32_t warp_n_base = warp_n * (BN / WARPS_N);

    __shared__ uint4 smem_A[2][BM * 4];
    __shared__ XQ8BlockMeta smem_A_meta[2][2][BM];
    __shared__ uint4 smem_B[2][BN * 4];
    __shared__ float2 smem_B_scale[2][2][BN];
    __shared__ float smem_B_s2[2][2][IsQ2K ? BN : 1];

    float acc[WM][WN][4];
    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const uint64_t k_blocks_per_row = spec.K >> 5;
    uint64_t k_start = 0ULL;
    uint64_t k_end = spec.K;
    if (gridDim.y > 1U) {
        const uint64_t total_k64 = (spec.K + 63ULL) >> 6;
        const uint64_t k64_start = (static_cast<uint64_t>(blockIdx.y) * total_k64) / static_cast<uint64_t>(gridDim.y);
        const uint64_t k64_end = (static_cast<uint64_t>(blockIdx.y + 1U) * total_k64) / static_cast<uint64_t>(gridDim.y);
        k_start = k64_start << 6;
        k_end = k64_end << 6;
        if (k_end > spec.K) k_end = spec.K;
    }

    if (k_start < k_end) {
        load_x_tile_async<BM, NTHREADS>(x_qs, x_meta, spec.M, spec.K, k_blocks_per_row, block_m, k_start, tid, smem_A[0], smem_A_meta[0]);
        load_ggml_w_tile<Family, BN>(w, spec.N, spec.K, spec.w_bytes_per_row, spec.ggml_type, block_n, k_start, tid,
            smem_B[0], smem_B_scale[0], smem_B_s2[0]);
        cp_async_wait_all();
        __syncthreads();

        int stage = 0;
        for (uint64_t k_base = k_start; k_base < k_end; k_base += 64ULL) {
            const int next_stage = stage ^ 1;
            const uint64_t next_k = k_base + 64ULL;

            if (next_k < k_end) {
                load_x_tile_async<BM, NTHREADS>(x_qs, x_meta, spec.M, spec.K, k_blocks_per_row, block_m, next_k, tid, smem_A[next_stage], smem_A_meta[next_stage]);
            }

            mmq_mma_stage<BM, BN, WM, WN, HasOffset, IsQ2K, BlockK>(
                smem_A[stage], smem_A_meta[stage], smem_B[stage], smem_B_scale[stage], smem_B_s2[stage],
                warp_m_base, warp_n_base, lane, gid, tid_g, acc);

            if (next_k < k_end) {
                load_ggml_w_tile<Family, BN>(w, spec.N, spec.K, spec.w_bytes_per_row, spec.ggml_type, block_n, next_k, tid,
                    smem_B[next_stage], smem_B_scale[next_stage], smem_B_s2[next_stage]);
                cp_async_wait_all();
                __syncthreads();
            }
            stage = next_stage;
        }
    }

    if (gridDim.y > 1U) {
        uint8_t* partial_out = out + static_cast<uint64_t>(blockIdx.y) * spec.M * spec.N * sizeof(float);
        mmq_store_epilogue<BM, BN, WARPS_M, WARPS_N, WM, WN>(
            acc, reinterpret_cast<float*>(smem_B), nullptr, partial_out, spec.M, spec.N, block_m, block_n,
            warp_m, warp_m_base, warp_n_base, tid, gid, tid_g, QDT_FLOAT32, QDT_FLOAT32, 0U, ACT_NONE);
    } else {
        mmq_store_epilogue<BM, BN, WARPS_M, WARPS_N, WM, WN>(
            acc, reinterpret_cast<float*>(smem_B), bias, out, spec.M, spec.N, block_m, block_n,
            warp_m, warp_m_base, warp_n_base, tid, gid, tid_g, spec.out_dt, spec.bias_dt, spec.has_bias, spec.act_type);
    }
}

#define DEFINE_MMQ_FAMILY_KERNELS(NAME, FAMILY)                                                        \
extern "C" __global__ __launch_bounds__(256, 2) void quant_mmq_##NAME##_large(                         \
    const int8_t* __restrict__ x_qs, const XQ8BlockMeta* __restrict__ x_meta,                          \
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ bias,                                   \
    uint8_t* __restrict__ out, QuantMMQSpec spec                                                       \
) {                                                                                                    \
    mmq_ggml_family_impl<FAMILY, 128, 128, 2, 4>(x_qs, x_meta, w, bias, out, spec);                    \
}                                                                                                      \
extern "C" __global__ __launch_bounds__(128, 4) void quant_mmq_##NAME##_small(                         \
    const int8_t* __restrict__ x_qs, const XQ8BlockMeta* __restrict__ x_meta,                          \
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ bias,                                   \
    uint8_t* __restrict__ out, QuantMMQSpec spec                                                       \
) {                                                                                                    \
    mmq_ggml_family_impl<FAMILY, 64, 64, 2, 2>(x_qs, x_meta, w, bias, out, spec);                      \
}                                                                                                      \
extern "C" __global__ __launch_bounds__(128, 4) void quant_mmq_##NAME##_tiny(                          \
    const int8_t* __restrict__ x_qs, const XQ8BlockMeta* __restrict__ x_meta,                          \
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ bias,                                   \
    uint8_t* __restrict__ out, QuantMMQSpec spec                                                       \
) {                                                                                                    \
    mmq_ggml_family_impl<FAMILY, 16, 64, 1, 4>(x_qs, x_meta, w, bias, out, spec);                      \
}

DEFINE_MMQ_FAMILY_KERNELS(ggml_sym, 0)
DEFINE_MMQ_FAMILY_KERNELS(ggml_aff, 1)
DEFINE_MMQ_FAMILY_KERNELS(ggml_q2k, 2)
DEFINE_MMQ_FAMILY_KERNELS(ggml_k16, 3)
DEFINE_MMQ_FAMILY_KERNELS(q4_k,     4)

// ============================================================================
// 7b. Q8_K Superblock-Accumulating INT8 Tensor Core MMQ for Q4_K and Q5_K
//     Quantizes activations X[M, K] into SoA Q8_K (1 float d + 8 int16 bsums
//     per 256 elements), enabling 8 consecutive k=32 INT8 Tensor Core MMAs to
//     accumulate purely in INT32 (IMAD by 6-bit integer scale sc) and convert
//     to FP32 only ONCE per 256 K-elements (4x fewer I2F/FMUL and 8x fewer
//     FFMA than per-32 Q8_1 scaling), with hardware __dp2a_lo/__dp2a_hi for
//     the 8-subblock min term.
// ============================================================================

extern "C" __global__ void quant_x_to_q8_k_soa(
    const uint8_t* __restrict__ x,
    int8_t* __restrict__ x_qs,
    float* __restrict__ x_d,
    uint4* __restrict__ x_bsums,
    uint64_t total_superblocks,
    uint32_t x_dt
) {
    uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31U;
    uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;

    for (uint64_t blk = warp_id; blk < total_superblocks; blk += num_warps) {
        const uint64_t base = blk * 256ULL + lane;
        float vals[8];
        float amax = 0.0f;
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            float v = mmq_load_float(x, base + static_cast<uint64_t>(sub) * 32ULL, x_dt);
            vals[sub] = v;
            float av = fabsf(v);
            if (av > amax) amax = av;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float other = __shfl_xor_sync(0xFFFFFFFFU, amax, off);
            if (other > amax) amax = other;
        }
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        int16_t bsums[8];
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            int32_t q = __float2int_rn(vals[sub] * inv_d);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            x_qs[base + static_cast<uint64_t>(sub) * 32ULL] = static_cast<int8_t>(q);
            int32_t s = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_xor_sync(0xFFFFFFFFU, s, off);
            }
            bsums[sub] = static_cast<int16_t>(s);
        }
        if (lane == 0U) {
            x_d[blk] = d;
            uint4 packed;
            packed.x = (static_cast<uint32_t>(static_cast<uint16_t>(bsums[0]))) |
                       (static_cast<uint32_t>(static_cast<uint16_t>(bsums[1])) << 16);
            packed.y = (static_cast<uint32_t>(static_cast<uint16_t>(bsums[2]))) |
                       (static_cast<uint32_t>(static_cast<uint16_t>(bsums[3])) << 16);
            packed.z = (static_cast<uint32_t>(static_cast<uint16_t>(bsums[4]))) |
                       (static_cast<uint32_t>(static_cast<uint16_t>(bsums[5])) << 16);
            packed.w = (static_cast<uint32_t>(static_cast<uint16_t>(bsums[6]))) |
                       (static_cast<uint32_t>(static_cast<uint16_t>(bsums[7])) << 16);
            x_bsums[blk] = packed;
        }
    }
}

template <int BM, int NTHREADS>
__device__ __forceinline__ void load_x_qs_only_async(
    const int8_t* __restrict__ x_qs,
    uint64_t M, uint64_t K,
    uint64_t block_m, uint64_t k_base,
    uint32_t tid,
    uint4* smem_A
) {
    constexpr uint32_t rows_per_iter = NTHREADS / 4U;
    const uint32_t q = tid & 3U;
    const uint32_t r_off = tid >> 2;
    const uint64_t k_col = k_base + static_cast<uint64_t>(q) * 16ULL;
    const bool k_in = (k_col < K);

    #pragma unroll
    for (uint32_t r_base = 0U; r_base < BM; r_base += rows_per_iter) {
        uint32_t r = r_base + r_off;
        if (r < BM) {
            uint64_t m_global = block_m + r;
            uint4* dst = &smem_A[r * 4U + swiz_q(r, q)];
            if (m_global < M && k_in) {
                cp_async_cg_16(dst, x_qs + m_global * K + k_col);
            } else {
                *dst = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    }
    cp_async_commit();
}

template <bool IsQ5K, int BN, int NTHREADS>
__device__ __forceinline__ void load_q4k_q5k_superblock_meta(
    const uint8_t* __restrict__ w,
    uint64_t N, uint64_t w_bytes_per_row,
    uint64_t block_n, uint64_t sb_idx,
    uint32_t tid,
    float2 smem_B_dm[BN],
    uint8_t smem_B_sc[8][BN],
    uint2 smem_B_mn[BN]
) {
    constexpr uint64_t BLK_BYTES = IsQ5K ? 176ULL : 144ULL;
    const uint64_t blk_off = sb_idx * BLK_BYTES;
    #pragma unroll
    for (uint32_t n_local = tid; n_local < static_cast<uint32_t>(BN); n_local += static_cast<uint32_t>(NTHREADS)) {
        const uint64_t n_global = block_n + n_local;
        if (n_global >= N) {
            smem_B_dm[n_local] = make_float2(0.0f, 0.0f);
            smem_B_mn[n_local] = make_uint2(0U, 0U);
            #pragma unroll
            for (int s = 0; s < 8; ++s) smem_B_sc[s][n_local] = 0U;
            continue;
        }
        const uint8_t* blk = w + n_global * w_bytes_per_row + blk_off;
        const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
        smem_B_dm[n_local] = make_float2(dm.x, -dm.y);
        const uint32_t sc03 = hdr.y & 0x3F3F3F3FU;
        const uint32_t mn03 = hdr.z & 0x3F3F3F3FU;
        const uint32_t sc47 = (hdr.w & 0x0F0F0F0FU) | ((hdr.y >> 2) & 0x30303030U);
        const uint32_t mn47 = ((hdr.w >> 4) & 0x0F0F0F0FU) | ((hdr.z >> 2) & 0x30303030U);
        smem_B_mn[n_local] = make_uint2(mn03, mn47);
        smem_B_sc[0][n_local] = static_cast<uint8_t>(sc03);
        smem_B_sc[1][n_local] = static_cast<uint8_t>(sc03 >> 8);
        smem_B_sc[2][n_local] = static_cast<uint8_t>(sc03 >> 16);
        smem_B_sc[3][n_local] = static_cast<uint8_t>(sc03 >> 24);
        smem_B_sc[4][n_local] = static_cast<uint8_t>(sc47);
        smem_B_sc[5][n_local] = static_cast<uint8_t>(sc47 >> 8);
        smem_B_sc[6][n_local] = static_cast<uint8_t>(sc47 >> 16);
        smem_B_sc[7][n_local] = static_cast<uint8_t>(sc47 >> 24);
    }
}

template <bool IsQ5K, int BN>
__device__ __forceinline__ void store_q4k_q5k_qs_chunk(
    uint4 p, uint4 h,
    uint32_t n_local, uint32_t kb, uint32_t chunk,
    uint4* smem_B
) {
    if constexpr (!IsQ5K) {
        smem_store_u4(smem_B, n_local, kb, make_uint4(
            p.x & 0x0F0F0F0FU, p.y & 0x0F0F0F0FU, p.z & 0x0F0F0F0FU, p.w & 0x0F0F0F0FU));
        smem_store_u4(smem_B, n_local, 2U + kb, make_uint4(
            (p.x >> 4) & 0x0F0F0F0FU, (p.y >> 4) & 0x0F0F0F0FU, (p.z >> 4) & 0x0F0F0F0FU, (p.w >> 4) & 0x0F0F0F0FU));
    } else {
        const uint32_t sub0 = chunk * 2U;
        const uint32_t sub1 = sub0 + 1U;
        auto hi_bit = [](uint32_t h_w, uint32_t s) -> uint32_t {
            return ((s <= 4U) ? (h_w << (4U - s)) : (h_w >> (s - 4U))) & 0x10101010U;
        };
        smem_store_u4(smem_B, n_local, kb, make_uint4(
            (p.x & 0x0F0F0F0FU) | hi_bit(h.x, sub0), (p.y & 0x0F0F0F0FU) | hi_bit(h.y, sub0),
            (p.z & 0x0F0F0F0FU) | hi_bit(h.z, sub0), (p.w & 0x0F0F0F0FU) | hi_bit(h.w, sub0)));
        smem_store_u4(smem_B, n_local, 2U + kb, make_uint4(
            ((p.x >> 4) & 0x0F0F0F0FU) | hi_bit(h.x, sub1), ((p.y >> 4) & 0x0F0F0F0FU) | hi_bit(h.y, sub1),
            ((p.z >> 4) & 0x0F0F0F0FU) | hi_bit(h.z, sub1), ((p.w >> 4) & 0x0F0F0F0FU) | hi_bit(h.w, sub1)));
    }
}

template <bool IsQ5K>
__device__ __forceinline__ void fetch_q4k_q5k_qs_reg(
    const uint8_t* __restrict__ w_row, bool w_in,
    uint64_t sb_idx, uint32_t chunk, uint32_t kb,
    uint4& p, uint4& h
) {
    if (!w_in) {
        p = make_uint4(0U, 0U, 0U, 0U);
        h = make_uint4(0U, 0U, 0U, 0U);
        return;
    }
    constexpr uint64_t BLK_BYTES = IsQ5K ? 176ULL : 144ULL;
    const uint8_t* blk = w_row + sb_idx * BLK_BYTES;
    if constexpr (!IsQ5K) {
        p = reinterpret_cast<const uint4*>(blk + 16U + chunk * 32U)[kb];
        h = make_uint4(0U, 0U, 0U, 0U);
    } else {
        h = reinterpret_cast<const uint4*>(blk + 16U)[kb];
        p = reinterpret_cast<const uint4*>(blk + 48U + chunk * 32U)[kb];
    }
}

template <int BM, int BN, int WM, int WN>
__device__ __forceinline__ void mmq_mma_i32_stage(
    const uint4* sA,
    const uint4* sB,
    const uint8_t sB_sc[8][BN],
    uint32_t chunk,
    uint32_t warp_m_base,
    uint32_t warp_n_base,
    uint32_t lane,
    uint32_t tid_g,
    int32_t acc_i32[WM][WN][4]
) {
    const uint32_t m_idx = (lane >> 3) & 3U;
    const uint32_t r_in = lane & 7U;

    #pragma unroll 1
    for (int kb = 0; kb < 2; ++kb) {
        const uint32_t q_lo = static_cast<uint32_t>(kb * 2);
        const uint32_t q_hi = q_lo + 1U;
        const uint32_t sub = chunk * 2U + static_cast<uint32_t>(kb);

        uint32_t bf[WN][2];
        {
            uint32_t q_sel = (m_idx & 1U) ? q_hi : q_lo;
            uint32_t r0 = warp_n_base + (m_idx >> 1) * 8U + r_in;
            ldmatrix_x4(bf[0][0], bf[0][1], bf[1][0], bf[1][1], &sB[r0 * 4U + swiz_q(r0, q_sel)]);
            if constexpr (WN >= 4) {
                uint32_t r1 = warp_n_base + 16U + (m_idx >> 1) * 8U + r_in;
                ldmatrix_x4(bf[2][0], bf[2][1], bf[3][0], bf[3][1], &sB[r1 * 4U + swiz_q(r1, q_sel)]);
            }
        }

        int32_t sc0_arr[WN], sc1_arr[WN];
        #pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
            uint32_t c0 = warp_n_base + ni * 8U + tid_g * 2U;
            uint32_t sc_pair = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sB_sc[sub][c0]));
            sc0_arr[ni] = static_cast<int32_t>(sc_pair & 0xFFU);
            sc1_arr[ni] = static_cast<int32_t>(sc_pair >> 8);
        }

        #pragma unroll
        for (int mi = 0; mi < WM; ++mi) {
            uint32_t a_row = warp_m_base + mi * 16U + ((m_idx & 1U) ? 8U : 0U) + r_in;
            uint32_t a_q = (m_idx >= 2U) ? q_hi : q_lo;
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &sA[a_row * 4U + swiz_q(a_row, a_q)]);

            #pragma unroll
            for (int ni = 0; ni < WN; ++ni) {
                int32_t d0, d1, d2, d3;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, bf[ni][0], bf[ni][1]);
                acc_i32[mi][ni][0] += d0 * sc0_arr[ni];
                acc_i32[mi][ni][1] += d1 * sc1_arr[ni];
                acc_i32[mi][ni][2] += d2 * sc0_arr[ni];
                acc_i32[mi][ni][3] += d3 * sc1_arr[ni];
            }
        }
    }
}

__device__ __forceinline__ int32_t dp2a_8x(uint4 bs, uint32_t mn_lo, uint32_t mn_hi) {
    int32_t m = __dp2a_lo(static_cast<int32_t>(bs.x), static_cast<int32_t>(mn_lo), 0);
    m = __dp2a_hi(static_cast<int32_t>(bs.y), static_cast<int32_t>(mn_lo), m);
    m = __dp2a_lo(static_cast<int32_t>(bs.z), static_cast<int32_t>(mn_hi), m);
    m = __dp2a_hi(static_cast<int32_t>(bs.w), static_cast<int32_t>(mn_hi), m);
    return m;
}

template <bool IsQ5K, int BM, int BN, int WARPS_M, int WARPS_N>
__device__ void mmq_q4k_q8k_impl(
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_d,
    const uint4* __restrict__ x_bsums,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ bias,
    uint8_t* __restrict__ out,
    QuantMMQSpec spec
) {
    constexpr int NTHREADS = WARPS_M * WARPS_N * 32;
    constexpr int WM = (BM / WARPS_M) / 16;
    constexpr int WN = (BN / WARPS_N) / 8;

    uint32_t tile_m, tile_n;
    mmq_swizzle_cta(blockIdx.x, spec.grid_m, spec.grid_n, tile_m, tile_n);
    const uint64_t block_m = static_cast<uint64_t>(tile_m) * BM;
    const uint64_t block_n = static_cast<uint64_t>(tile_n) * BN;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint32_t warp_m = warp_id / WARPS_N;
    const uint32_t warp_n = warp_id % WARPS_N;
    const uint32_t warp_m_base = warp_m * (BM / WARPS_M);
    const uint32_t warp_n_base = warp_n * (BN / WARPS_N);

    __shared__ uint4 smem_A[2][BM * 4];
    __shared__ uint4 smem_B[2][BN * 4];
    __shared__ float smem_A_d[BM];
    __shared__ uint4 smem_A_bsums[BM];
    __shared__ float2 smem_B_dm[BN];
    __shared__ uint8_t smem_B_sc[8][BN];
    __shared__ uint2 smem_B_mn[BN];

    float acc[WM][WN][4];
    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const uint32_t w_n_local = tid >> 1;
    const uint32_t w_kb = tid & 1U;
    const uint64_t w_n_global = block_n + w_n_local;
    const bool w_in = (w_n_global < spec.N);
    const uint8_t* w_row_ptr = w_in ? (w + w_n_global * spec.w_bytes_per_row) : w;

    const uint64_t num_sb_total = spec.K >> 8;
    uint64_t sb_start = 0ULL;
    uint64_t sb_end = num_sb_total;
    if (gridDim.y > 1U) {
        sb_start = (static_cast<uint64_t>(blockIdx.y) * num_sb_total) / static_cast<uint64_t>(gridDim.y);
        sb_end = (static_cast<uint64_t>(blockIdx.y + 1U) * num_sb_total) / static_cast<uint64_t>(gridDim.y);
    }

    if (sb_start < sb_end) {
        int stage = 0;
        // Prologue: load first chunk (chunk=0) of sb_start.
        load_x_qs_only_async<BM, NTHREADS>(x_qs, spec.M, spec.K, block_m, sb_start << 8, tid, smem_A[0]);
        uint4 p0, h0;
        fetch_q4k_q5k_qs_reg<IsQ5K>(w_row_ptr, w_in, sb_start, 0U, w_kb, p0, h0);
        store_q4k_q5k_qs_chunk<IsQ5K, BN>(p0, h0, w_n_local, w_kb, 0U, smem_B[0]);
        load_q4k_q5k_superblock_meta<IsQ5K, BN, NTHREADS>(w, spec.N, spec.w_bytes_per_row, block_n, sb_start, tid, smem_B_dm, smem_B_sc, smem_B_mn);
        if (tid < BM) {
            uint64_t m_g = block_m + tid;
            if (m_g < spec.M) {
                smem_A_d[tid] = x_d[m_g * num_sb_total + sb_start];
                smem_A_bsums[tid] = x_bsums[m_g * num_sb_total + sb_start];
            } else {
                smem_A_d[tid] = 0.0f;
                smem_A_bsums[tid] = make_uint4(0U, 0U, 0U, 0U);
            }
        }
        cp_async_wait_all();
        __syncthreads();

        for (uint64_t sb = sb_start; sb < sb_end; ++sb) {
            int32_t acc_i32[WM][WN][4];
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < WN; ++ni) {
                    acc_i32[mi][ni][0] = 0;
                    acc_i32[mi][ni][1] = 0;
                    acc_i32[mi][ni][2] = 0;
                    acc_i32[mi][ni][3] = 0;
                }
            }

            // Chunks 0, 1, 2: overlap BOTH X[chunk+1] (cp.async) AND W[chunk+1] (LDG.128) with INT32 MMA!
            #pragma unroll 1
            for (uint32_t chunk = 0U; chunk < 3U; ++chunk) {
                const int next_stage = stage ^ 1;
                load_x_qs_only_async<BM, NTHREADS>(x_qs, spec.M, spec.K, block_m, (sb << 8) + static_cast<uint64_t>(chunk + 1U) * 64ULL, tid, smem_A[next_stage]);
                uint4 next_p, next_h;
                fetch_q4k_q5k_qs_reg<IsQ5K>(w_row_ptr, w_in, sb, chunk + 1U, w_kb, next_p, next_h);
                mmq_mma_i32_stage<BM, BN, WM, WN>(smem_A[stage], smem_B[stage], smem_B_sc, chunk, warp_m_base, warp_n_base, lane, tid_g, acc_i32);
                store_q4k_q5k_qs_chunk<IsQ5K, BN>(next_p, next_h, w_n_local, w_kb, chunk + 1U, smem_B[next_stage]);
                cp_async_wait_all();
                __syncthreads();
                stage = next_stage;
            }

            // Chunk 3: overlap next superblock's X[0] + W[0] with chunk 3 MMA + once-per-256 FP32 scaling.
            const int next_stage = stage ^ 1;
            const uint64_t next_sb = sb + 1ULL;
            uint4 next_p = make_uint4(0U, 0U, 0U, 0U), next_h = make_uint4(0U, 0U, 0U, 0U);
            if (next_sb < sb_end) {
                load_x_qs_only_async<BM, NTHREADS>(x_qs, spec.M, spec.K, block_m, next_sb << 8, tid, smem_A[next_stage]);
                fetch_q4k_q5k_qs_reg<IsQ5K>(w_row_ptr, w_in, next_sb, 0U, w_kb, next_p, next_h);
            }
            mmq_mma_i32_stage<BM, BN, WM, WN>(smem_A[stage], smem_B[stage], smem_B_sc, 3U, warp_m_base, warp_n_base, lane, tid_g, acc_i32);

            // Fold 256-element INT32 accumulator + 8-subblock min term into FP32 acc ONCE per superblock.
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                uint32_t r0 = warp_m_base + mi * 16U + gid;
                uint32_t r1 = r0 + 8U;
                float xd0 = smem_A_d[r0];
                float xd1 = smem_A_d[r1];
                uint4 bs0 = smem_A_bsums[r0];
                uint4 bs1 = smem_A_bsums[r1];
                #pragma unroll
                for (int ni = 0; ni < WN; ++ni) {
                    uint32_t c0 = warp_n_base + ni * 8U + tid_g * 2U;
                    float4 dm = *reinterpret_cast<const float4*>(&smem_B_dm[c0]);
                    uint4 mns = *reinterpret_cast<const uint4*>(&smem_B_mn[c0]);
                    int32_t min00 = dp2a_8x(bs0, mns.x, mns.y);
                    int32_t min01 = dp2a_8x(bs0, mns.z, mns.w);
                    int32_t min10 = dp2a_8x(bs1, mns.x, mns.y);
                    int32_t min11 = dp2a_8x(bs1, mns.z, mns.w);
                    acc[mi][ni][0] = fmaf(xd0, fmaf(dm.x, __int2float_rn(acc_i32[mi][ni][0]), dm.y * __int2float_rn(min00)), acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(xd0, fmaf(dm.z, __int2float_rn(acc_i32[mi][ni][1]), dm.w * __int2float_rn(min01)), acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(xd1, fmaf(dm.x, __int2float_rn(acc_i32[mi][ni][2]), dm.y * __int2float_rn(min10)), acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(xd1, fmaf(dm.z, __int2float_rn(acc_i32[mi][ni][3]), dm.w * __int2float_rn(min11)), acc[mi][ni][3]);
                }
            }

            if (next_sb < sb_end) {
                __syncthreads();
                store_q4k_q5k_qs_chunk<IsQ5K, BN>(next_p, next_h, w_n_local, w_kb, 0U, smem_B[next_stage]);
                load_q4k_q5k_superblock_meta<IsQ5K, BN, NTHREADS>(w, spec.N, spec.w_bytes_per_row, block_n, next_sb, tid, smem_B_dm, smem_B_sc, smem_B_mn);
                if (tid < BM) {
                    uint64_t m_g = block_m + tid;
                    if (m_g < spec.M) {
                        smem_A_d[tid] = x_d[m_g * num_sb_total + next_sb];
                        smem_A_bsums[tid] = x_bsums[m_g * num_sb_total + next_sb];
                    } else {
                        smem_A_d[tid] = 0.0f;
                        smem_A_bsums[tid] = make_uint4(0U, 0U, 0U, 0U);
                    }
                }
                cp_async_wait_all();
                __syncthreads();
            }
            stage = next_stage;
        }
    }

    if (gridDim.y > 1U) {
        uint8_t* partial_out = out + static_cast<uint64_t>(blockIdx.y) * spec.M * spec.N * sizeof(float);
        mmq_store_epilogue<BM, BN, WARPS_M, WARPS_N, WM, WN>(
            acc, reinterpret_cast<float*>(smem_B), nullptr, partial_out, spec.M, spec.N, block_m, block_n,
            warp_m, warp_m_base, warp_n_base, tid, gid, tid_g, QDT_FLOAT32, QDT_FLOAT32, 0U, ACT_NONE);
    } else {
        mmq_store_epilogue<BM, BN, WARPS_M, WARPS_N, WM, WN>(
            acc, reinterpret_cast<float*>(smem_B), bias, out, spec.M, spec.N, block_m, block_n,
            warp_m, warp_m_base, warp_n_base, tid, gid, tid_g, spec.out_dt, spec.bias_dt, spec.has_bias, spec.act_type);
    }
}

#define DEFINE_MMQ_Q8K_KERNELS(NAME, IS_Q5K)                                                           \
extern "C" __global__ __launch_bounds__(256, 2) void quant_mmq_##NAME##_q8k_med(                       \
    const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const uint4* __restrict__ x_bsums, \
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ bias,                                   \
    uint8_t* __restrict__ out, QuantMMQSpec spec                                                       \
) {                                                                                                    \
    mmq_q4k_q8k_impl<IS_Q5K, 64, 128, 2, 4>(x_qs, x_d, x_bsums, w, bias, out, spec);                   \
}                                                                                                      \
extern "C" __global__ __launch_bounds__(128, 4) void quant_mmq_##NAME##_q8k_small(                     \
    const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const uint4* __restrict__ x_bsums, \
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ bias,                                   \
    uint8_t* __restrict__ out, QuantMMQSpec spec                                                       \
) {                                                                                                    \
    mmq_q4k_q8k_impl<IS_Q5K, 64, 64, 2, 2>(x_qs, x_d, x_bsums, w, bias, out, spec);                    \
}                                                                                                      \
extern "C" __global__ __launch_bounds__(128, 4) void quant_mmq_##NAME##_q8k_tiny(                      \
    const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const uint4* __restrict__ x_bsums, \
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ bias,                                   \
    uint8_t* __restrict__ out, QuantMMQSpec spec                                                       \
) {                                                                                                    \
    mmq_q4k_q8k_impl<IS_Q5K, 16, 64, 1, 4>(x_qs, x_d, x_bsums, w, bias, out, spec);                    \
}

DEFINE_MMQ_Q8K_KERNELS(q4_k, false)
DEFINE_MMQ_Q8K_KERNELS(q5_k, true)

// ============================================================================
// 8. QuantLinear INT8 Tensor Core MMQ (Int8/Uint8/Int4/Uint4/Int2/Uint2)
// ============================================================================

template <int BN>
__device__ __forceinline__ void load_linear_w_tile(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    const uint8_t* __restrict__ w_zp,
    const QuantMMQLinearSpec& spec,
    uint64_t block_n, uint64_t k_base,
    uint32_t tid,
    uint4* smem_B, float2 smem_B_scale[2][BN]
) {
    const uint32_t n_local = tid >> 1;
    const uint32_t kb = tid & 1U;
    const uint64_t n_global = block_n + n_local;
    const uint64_t k_col = k_base + static_cast<uint64_t>(kb) * 32ULL;
    const uint32_t q0 = kb * 2U;

    if (n_global >= spec.N || k_col >= spec.K) {
        smem_store_u4(smem_B, n_local, q0, make_uint4(0U, 0U, 0U, 0U));
        smem_store_u4(smem_B, n_local, q0 + 1U, make_uint4(0U, 0U, 0U, 0U));
        smem_B_scale[kb][n_local] = make_float2(0.0f, 0.0f);
        return;
    }

    uint64_t d0 = spec.weight_layout ? n_global : k_col;
    uint64_t d1 = spec.weight_layout ? k_col : n_global;
    uint64_t ws_idx = (d0 / spec.ws_row_blk) * spec.ws_num_col_blks + (d1 / spec.ws_col_blk);
    float ws = mmq_load_float(w_scale, ws_idx, spec.ws_dt);
    float wzp = 0.0f;
    if (spec.has_w_zp) {
        uint64_t wz_idx = (d0 / spec.wz_row_blk) * spec.wz_num_col_blks + (d1 / spec.wz_col_blk);
        wzp = (spec.wz_dt <= QDT_BFLOAT16)
            ? mmq_load_float(w_zp, wz_idx, spec.wz_dt)
            : static_cast<float>(mmq_load_int_elem(w_zp, wz_idx, spec.wz_dt));
    }

    const bool is_u8 = (spec.w_dt == QDT_UINT8);
    const float wm = is_u8 ? (ws * (128.0f - wzp)) : (-ws * wzp);
    smem_B_scale[kb][n_local] = make_float2(ws, wm);

    uint4 u_lo, u_hi;
    if (spec.weight_layout == 1U && (spec.w_dt == QDT_INT8 || spec.w_dt == QDT_UINT8)) {
        const uint8_t* ptr = w + n_global * spec.K + k_col;
        u_lo = mmq_load_u4_align2(ptr);
        u_hi = mmq_load_u4_align2(ptr + 16U);
        if (is_u8) {
            u_lo = make_uint4(
                __vsub4(u_lo.x, 0x80808080U), __vsub4(u_lo.y, 0x80808080U),
                __vsub4(u_lo.z, 0x80808080U), __vsub4(u_lo.w, 0x80808080U));
            u_hi = make_uint4(
                __vsub4(u_hi.x, 0x80808080U), __vsub4(u_hi.y, 0x80808080U),
                __vsub4(u_hi.z, 0x80808080U), __vsub4(u_hi.w, 0x80808080U));
        }
    } else {
        auto pack4_lin = [&](uint64_t k_off) -> uint32_t {
            int32_t v[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint64_t kk = k_col + k_off + j;
                uint64_t idx = spec.weight_layout ? (n_global * spec.K + kk) : (kk * spec.N + n_global);
                v[j] = mmq_load_int_elem(w, idx, spec.w_dt) - (is_u8 ? 128 : 0);
            }
            return pack4_i8(v[0], v[1], v[2], v[3]);
        };
        u_lo = make_uint4(pack4_lin(0ULL), pack4_lin(4ULL), pack4_lin(8ULL), pack4_lin(12ULL));
        u_hi = make_uint4(pack4_lin(16ULL), pack4_lin(20ULL), pack4_lin(24ULL), pack4_lin(28ULL));
    }

    smem_store_u4(smem_B, n_local, q0, u_lo);
    smem_store_u4(smem_B, n_local, q0 + 1U, u_hi);
}

template <int BM, int BN, int WARPS_M, int WARPS_N>
__device__ void mmq_linear_impl(
    const int8_t* __restrict__ x_qs,
    const XQ8BlockMeta* __restrict__ x_meta,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    const uint8_t* __restrict__ w_zp,
    const uint8_t* __restrict__ bias,
    uint8_t* __restrict__ out,
    QuantMMQLinearSpec spec
) {
    constexpr int NTHREADS = WARPS_M * WARPS_N * 32;
    constexpr int WM = (BM / WARPS_M) / 16;
    constexpr int WN = (BN / WARPS_N) / 8;

    uint32_t tile_m, tile_n;
    mmq_swizzle_cta(blockIdx.x, spec.grid_m, spec.grid_n, tile_m, tile_n);
    const uint64_t block_m = static_cast<uint64_t>(tile_m) * BM;
    const uint64_t block_n = static_cast<uint64_t>(tile_n) * BN;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint32_t warp_m = warp_id / WARPS_N;
    const uint32_t warp_n = warp_id % WARPS_N;
    const uint32_t warp_m_base = warp_m * (BM / WARPS_M);
    const uint32_t warp_n_base = warp_n * (BN / WARPS_N);

    __shared__ uint4 smem_A[2][BM * 4];
    __shared__ XQ8BlockMeta smem_A_meta[2][2][BM];
    __shared__ uint4 smem_B[2][BN * 4];
    __shared__ float2 smem_B_scale[2][2][BN];
    __shared__ float smem_B_s2_unused[2][2][1];

    float acc[WM][WN][4];
    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const uint64_t k_blocks_per_row = spec.K >> 5;
    uint64_t k_start = 0ULL;
    uint64_t k_end = spec.K;
    if (gridDim.y > 1U) {
        const uint64_t total_k64 = (spec.K + 63ULL) >> 6;
        const uint64_t k64_start = (static_cast<uint64_t>(blockIdx.y) * total_k64) / static_cast<uint64_t>(gridDim.y);
        const uint64_t k64_end = (static_cast<uint64_t>(blockIdx.y + 1U) * total_k64) / static_cast<uint64_t>(gridDim.y);
        k_start = k64_start << 6;
        k_end = k64_end << 6;
        if (k_end > spec.K) k_end = spec.K;
    }

    if (k_start < k_end) {
        load_x_tile_async<BM, NTHREADS>(x_qs, x_meta, spec.M, spec.K, k_blocks_per_row, block_m, k_start, tid, smem_A[0], smem_A_meta[0]);
        load_linear_w_tile<BN>(w, w_scale, w_zp, spec, block_n, k_start, tid, smem_B[0], smem_B_scale[0]);
        cp_async_wait_all();
        __syncthreads();

        int stage = 0;
        for (uint64_t k_base = k_start; k_base < k_end; k_base += 64ULL) {
            const int next_stage = stage ^ 1;
            const uint64_t next_k = k_base + 64ULL;

            if (next_k < k_end) {
                load_x_tile_async<BM, NTHREADS>(x_qs, x_meta, spec.M, spec.K, k_blocks_per_row, block_m, next_k, tid, smem_A[next_stage], smem_A_meta[next_stage]);
            }

            mmq_mma_stage<BM, BN, WM, WN, true, false, 32>(
                smem_A[stage], smem_A_meta[stage], smem_B[stage], smem_B_scale[stage], smem_B_s2_unused[stage],
                warp_m_base, warp_n_base, lane, gid, tid_g, acc);

            if (next_k < k_end) {
                load_linear_w_tile<BN>(w, w_scale, w_zp, spec, block_n, next_k, tid, smem_B[next_stage], smem_B_scale[next_stage]);
                cp_async_wait_all();
                __syncthreads();
            }
            stage = next_stage;
        }
    }

    if (gridDim.y > 1U) {
        uint8_t* partial_out = out + static_cast<uint64_t>(blockIdx.y) * spec.M * spec.N * sizeof(float);
        mmq_store_epilogue<BM, BN, WARPS_M, WARPS_N, WM, WN>(
            acc, reinterpret_cast<float*>(smem_B), nullptr, partial_out, spec.M, spec.N, block_m, block_n,
            warp_m, warp_m_base, warp_n_base, tid, gid, tid_g, QDT_FLOAT32, QDT_FLOAT32, 0U, ACT_NONE);
    } else {
        mmq_store_epilogue<BM, BN, WARPS_M, WARPS_N, WM, WN>(
            acc, reinterpret_cast<float*>(smem_B), bias, out, spec.M, spec.N, block_m, block_n,
            warp_m, warp_m_base, warp_n_base, tid, gid, tid_g, spec.out_dt, spec.bias_dt, spec.has_bias, spec.act_type);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void quant_mmq_linear_large(
    const int8_t* __restrict__ x_qs, const XQ8BlockMeta* __restrict__ x_meta,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ w_scale, const uint8_t* __restrict__ w_zp,
    const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, QuantMMQLinearSpec spec
) {
    mmq_linear_impl<128, 128, 2, 4>(x_qs, x_meta, w, w_scale, w_zp, bias, out, spec);
}

extern "C" __global__ __launch_bounds__(128, 4) void quant_mmq_linear_small(
    const int8_t* __restrict__ x_qs, const XQ8BlockMeta* __restrict__ x_meta,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ w_scale, const uint8_t* __restrict__ w_zp,
    const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, QuantMMQLinearSpec spec
) {
    mmq_linear_impl<64, 64, 2, 2>(x_qs, x_meta, w, w_scale, w_zp, bias, out, spec);
}

extern "C" __global__ __launch_bounds__(128, 4) void quant_mmq_linear_tiny(
    const int8_t* __restrict__ x_qs, const XQ8BlockMeta* __restrict__ x_meta,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ w_scale, const uint8_t* __restrict__ w_zp,
    const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, QuantMMQLinearSpec spec
) {
    mmq_linear_impl<16, 64, 1, 4>(x_qs, x_meta, w, w_scale, w_zp, bias, out, spec);
}

// ============================================================================
// 9. Split-K Partial Reduction & Fused Bias/Activation Epilogue
// ============================================================================

extern "C" __global__ void quant_mmq_splitk_reduce(
    const float* __restrict__ partials,
    const uint8_t* __restrict__ bias,
    uint8_t* __restrict__ out,
    uint64_t M,
    uint64_t N,
    uint32_t split_k,
    uint32_t out_dt,
    uint32_t bias_dt,
    uint32_t has_bias,
    uint32_t act_type
) {
    const uint64_t total = M * N;
    if ((N & 3ULL) == 0ULL) {
        const uint64_t vec_total = total >> 2;
        const uint64_t vec_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (vec_idx >= vec_total) return;

        const float4* p4 = reinterpret_cast<const float4*>(partials);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0U; s < split_k; ++s) {
            float4 v = p4[static_cast<uint64_t>(s) * vec_total + vec_idx];
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        const uint64_t base_elem = vec_idx << 2;
        if (has_bias) {
            const uint64_t col = base_elem % N;
            acc.x += mmq_load_float(bias, col, bias_dt);
            acc.y += mmq_load_float(bias, col + 1ULL, bias_dt);
            acc.z += mmq_load_float(bias, col + 2ULL, bias_dt);
            acc.w += mmq_load_float(bias, col + 3ULL, bias_dt);
        }
        if (act_type != ACT_NONE) {
            acc.x = mmq_apply_act(acc.x, act_type);
            acc.y = mmq_apply_act(acc.y, act_type);
            acc.z = mmq_apply_act(acc.z, act_type);
            acc.w = mmq_apply_act(acc.w, act_type);
        }
        if (out_dt == QDT_FLOAT32 && (reinterpret_cast<uintptr_t>(out) & 15U) == 0U) {
            reinterpret_cast<float4*>(out)[vec_idx] = acc;
        } else if (out_dt == QDT_BFLOAT16 && (reinterpret_cast<uintptr_t>(out) & 7U) == 0U) {
            uint32_t lo = static_cast<uint32_t>(f32_to_bf16(acc.x)) | (static_cast<uint32_t>(f32_to_bf16(acc.y)) << 16);
            uint32_t hi = static_cast<uint32_t>(f32_to_bf16(acc.z)) | (static_cast<uint32_t>(f32_to_bf16(acc.w)) << 16);
            reinterpret_cast<uint2*>(out)[vec_idx] = make_uint2(lo, hi);
        } else if (out_dt == QDT_FLOAT16 && (reinterpret_cast<uintptr_t>(out) & 7U) == 0U) {
            uint32_t lo = static_cast<uint32_t>(f32_to_f16(acc.x)) | (static_cast<uint32_t>(f32_to_f16(acc.y)) << 16);
            uint32_t hi = static_cast<uint32_t>(f32_to_f16(acc.z)) | (static_cast<uint32_t>(f32_to_f16(acc.w)) << 16);
            reinterpret_cast<uint2*>(out)[vec_idx] = make_uint2(lo, hi);
        } else {
            mmq_store_float(out, base_elem, out_dt, acc.x);
            mmq_store_float(out, base_elem + 1ULL, out_dt, acc.y);
            mmq_store_float(out, base_elem + 2ULL, out_dt, acc.z);
            mmq_store_float(out, base_elem + 3ULL, out_dt, acc.w);
        }
        return;
    }

    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float sum = 0.0f;
    for (uint32_t s = 0U; s < split_k; ++s) {
        sum += partials[static_cast<uint64_t>(s) * total + idx];
    }
    if (has_bias) {
        sum += mmq_load_float(bias, idx % N, bias_dt);
    }
    if (act_type != ACT_NONE) {
        sum = mmq_apply_act(sum, act_type);
    }
    mmq_store_float(out, idx, out_dt, sum);
}

// Matches ptx.QuantMMVQMultiOut (136 bytes).
struct MMQMultiOut {
    uint64_t out_ptrs[4];
    uint64_t bias_ptrs[4];
    uint64_t offsets[4];
    uint64_t dims[4];
    uint32_t count;
    uint32_t has_bias;
};
static_assert(sizeof(MMQMultiOut) == 136, "MMQMultiOut size mismatch");

// Fused Split-K reduction + multi-output split: reduces partials[split_k, M, total_out] directly
// into out_ptrs[0..count-1] with optional per-member bias, eliminating mergedBuf + fused_split_multi.
extern "C" __global__ void quant_mmq_splitk_reduce_multi(
    const float* __restrict__ partials,
    MMQMultiOut mo,
    uint64_t M,
    uint64_t total_out,
    uint32_t split_k,
    uint32_t out_dt,
    uint32_t vec4_ok
) {
    const uint64_t total = M * total_out;
    if (vec4_ok) {
        const uint64_t vec_total = total >> 2;
        const uint64_t vec_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (vec_idx >= vec_total) return;

        const float4* p4 = reinterpret_cast<const float4*>(partials);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0U; s < split_k; ++s) {
            float4 v = p4[static_cast<uint64_t>(s) * vec_total + vec_idx];
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        const uint64_t base_elem = vec_idx << 2;
        const uint64_t row = base_elem / total_out;
        const uint64_t col = base_elem - row * total_out;

        uint32_t seg = mo.count - 1U;
        #pragma unroll
        for (uint32_t i = 0U; i < 4U; ++i) {
            if (i < mo.count && col < mo.offsets[i] + mo.dims[i]) {
                seg = i;
                break;
            }
        }
        const uint64_t local_col = col - mo.offsets[seg];
        if (mo.has_bias && mo.bias_ptrs[seg] != 0ULL) {
            const uint8_t* bp = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(mo.bias_ptrs[seg]));
            acc.x += mmq_load_float(bp, local_col, out_dt);
            acc.y += mmq_load_float(bp, local_col + 1ULL, out_dt);
            acc.z += mmq_load_float(bp, local_col + 2ULL, out_dt);
            acc.w += mmq_load_float(bp, local_col + 3ULL, out_dt);
        }
        uint8_t* dst = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(mo.out_ptrs[seg]));
        const uint64_t dst_elem = row * mo.dims[seg] + local_col;
        if (out_dt == QDT_FLOAT32 && (reinterpret_cast<uintptr_t>(dst) & 15U) == 0U) {
            reinterpret_cast<float4*>(dst)[dst_elem >> 2] = acc;
        } else if (out_dt == QDT_BFLOAT16 && (reinterpret_cast<uintptr_t>(dst) & 7U) == 0U) {
            uint32_t lo = static_cast<uint32_t>(f32_to_bf16(acc.x)) | (static_cast<uint32_t>(f32_to_bf16(acc.y)) << 16);
            uint32_t hi = static_cast<uint32_t>(f32_to_bf16(acc.z)) | (static_cast<uint32_t>(f32_to_bf16(acc.w)) << 16);
            reinterpret_cast<uint2*>(dst)[dst_elem >> 2] = make_uint2(lo, hi);
        } else if (out_dt == QDT_FLOAT16 && (reinterpret_cast<uintptr_t>(dst) & 7U) == 0U) {
            uint32_t lo = static_cast<uint32_t>(f32_to_f16(acc.x)) | (static_cast<uint32_t>(f32_to_f16(acc.y)) << 16);
            uint32_t hi = static_cast<uint32_t>(f32_to_f16(acc.z)) | (static_cast<uint32_t>(f32_to_f16(acc.w)) << 16);
            reinterpret_cast<uint2*>(dst)[dst_elem >> 2] = make_uint2(lo, hi);
        } else {
            mmq_store_float(dst, dst_elem, out_dt, acc.x);
            mmq_store_float(dst, dst_elem + 1ULL, out_dt, acc.y);
            mmq_store_float(dst, dst_elem + 2ULL, out_dt, acc.z);
            mmq_store_float(dst, dst_elem + 3ULL, out_dt, acc.w);
        }
        return;
    }

    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float sum = 0.0f;
    for (uint32_t s = 0U; s < split_k; ++s) {
        sum += partials[static_cast<uint64_t>(s) * total + idx];
    }
    const uint64_t row = idx / total_out;
    const uint64_t col = idx - row * total_out;
    uint32_t seg = mo.count - 1U;
    #pragma unroll
    for (uint32_t i = 0U; i < 4U; ++i) {
        if (i < mo.count && col < mo.offsets[i] + mo.dims[i]) {
            seg = i;
            break;
        }
    }
    const uint64_t local_col = col - mo.offsets[seg];
    if (mo.has_bias && mo.bias_ptrs[seg] != 0ULL) {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(mo.bias_ptrs[seg]));
        sum += mmq_load_float(bp, local_col, out_dt);
    }
    uint8_t* dst = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(mo.out_ptrs[seg]));
    mmq_store_float(dst, row * mo.dims[seg] + local_col, out_dt, sum);
}
