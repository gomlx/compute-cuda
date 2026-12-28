// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Ada / Hopper / Blackwell (sm_89+) Direct In-Register QuantFP4 -> FP8 E4M3 Tensor-Core Prefill GEMM
// & Single-Kernel Fused Gated MLP (PTX compute_89):
//   - Dynamically quantizes activations X[M, K] (F32/F16/BF16) to SoA FP8 E4M3 with per-128-element
//     FP32 scales (1 byte/elem, shared across sibling Q+K+V+Gate and gate+up projections).
//   - Streams native packed FP4 E2M1 weights W[N, K/2] and scales (group_size=16 NVFP4, group_size=32
//     MXFP4, arbitrary power-of-2, per-row, per-tensor) directly via 2-stage cp.async into
//     bank-conflict-free XOR-swizzled SMEM (BK=128: 64B/row = 2 full 32B DRAM sectors, zero wDeq VRAM).
//   - Normalizes per-row block scales into [0, 3.96875] * 2^14 per BK=128 tile so IEEE FP16
//     subnormal bit-packed FP4 * s_norm fits in FP8 E4M3 (<= 23.81 <= 448) across arbitrary scale
//     magnitudes, decodes in-register via single mul.rn.f16x2 + cvt.rn.satfinite.e4m3x2.f16x2,
//     and executes double-rate mma.sync.aligned.m16n8k32.f32.e4m3.e4m3.f32 (2x BF16 Tensor Core
//     throughput on RTX 4090 / RTX 5090).

#include "common.cuh"

#define F8QDT_FLOAT32  0U
#define F8QDT_FLOAT16  1U
#define F8QDT_BFLOAT16 2U

#define F8ACT_NONE         0U
#define F8ACT_RELU         1U
#define F8ACT_SIGMOID      2U
#define F8ACT_HARD_SIGMOID 3U
#define F8ACT_LEAKY_RELU   4U
#define F8ACT_SELU         5U
#define F8ACT_SILU         6U
#define F8ACT_HARD_SWISH   7U
#define F8ACT_TANH         8U
#define F8ACT_GELU         9U
#define F8ACT_GELU_APPROX  10U
#define F8ACT_SOFTPLUS     12U
#define F8ACT_RELU2        13U

#define F8SELU_ALPHA_F32     1.6732632423543772848170429916717f
#define F8SELU_SCALE_F32     1.0507009873554804934193349852946f
#define F8SQRT_2_OVER_PI_F32 0.79788456080286535587989211986876f
#define F8INV_SQRT_2_F32     0.70710678118654752440084436210485f

// Matches ptx.QuantFP4TCSpec in internal/ptx/quant_specs.go (80 bytes, 8-byte aligned).
struct QuantFP4FP8Spec {
    uint64_t M;
    uint64_t K;
    uint64_t N;
    uint64_t ws_num_col_blks;
    uint32_t ws_mode;      // 0=per-tensor, 1=per-row, 2=per-block
    uint32_t ws_blk_shift; // log2(block_size / 16) when ws_mode == 2
    uint32_t ws_dt;        // F8QDT_FLOAT32=0, F8QDT_FLOAT16=1, F8QDT_BFLOAT16=2
    uint32_t out_dt;
    uint32_t bias_dt;
    uint32_t has_bias;
    uint32_t act_type;
    uint32_t grid_m;
    uint32_t grid_n;
    uint32_t split_k;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(QuantFP4FP8Spec) == 80, "QuantFP4FP8Spec size mismatch");

// ============================================================================
// Low-level Helpers (PTX compute_89)
// ============================================================================

__device__ __forceinline__ float fp8_load_any_f32(const uint8_t* ptr, uint64_t idx, uint32_t dt) {
    if (dt == F8QDT_FLOAT32) return reinterpret_cast<const float*>(ptr)[idx];
    if (dt == F8QDT_FLOAT16) return f16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    return bf16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
}

__device__ __forceinline__ void fp8_store_f32(uint8_t* ptr, uint64_t idx, uint32_t dt, float v) {
    if (dt == F8QDT_FLOAT32) {
        reinterpret_cast<float*>(ptr)[idx] = v;
    } else if (dt == F8QDT_FLOAT16) {
        reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_f16(v);
    } else {
        reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16(v);
    }
}

__device__ __forceinline__ float fp8_apply_act(float x, uint32_t act) {
    switch (act) {
        case F8ACT_NONE: return x;
        case F8ACT_RELU: return x > 0.0f ? x : 0.0f;
        case F8ACT_SIGMOID: return 1.0f / (1.0f + expf(-x));
        case F8ACT_HARD_SIGMOID: {
            float v = 0.2f * x + 0.5f;
            return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        }
        case F8ACT_LEAKY_RELU: return x >= 0.0f ? x : 0.3f * x;
        case F8ACT_SELU: return x > 0.0f ? F8SELU_SCALE_F32 * x : F8SELU_SCALE_F32 * F8SELU_ALPHA_F32 * expm1f(x);
        case F8ACT_SILU: return x / (1.0f + expf(-x));
        case F8ACT_HARD_SWISH: {
            float v = (x + 3.0f) * (1.0f / 6.0f);
            float c = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
            return x * c;
        }
        case F8ACT_TANH: {
            float r;
            asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
            return r;
        }
        case F8ACT_GELU: return 0.5f * x * (1.0f + erff(x * F8INV_SQRT_2_F32));
        case F8ACT_GELU_APPROX: {
            float inner = F8SQRT_2_OVER_PI_F32 * (x + 0.044715f * x * x * x);
            float t;
            asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(inner));
            return 0.5f * x * (1.0f + t);
        }
        case F8ACT_SOFTPLUS: return (x > 0.0f ? x : 0.0f) + log1pf(expf(-fabsf(x)));
        case F8ACT_RELU2: { float r = x > 0.0f ? x : 0.0f; return r * r; }
        default: return x;
    }
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return out;
}

// Zero-SHFL, pure-ALU + single-HMUL2 FP4 (2 bytes = 4 nibbles) -> FP8 E4M3x4:
// Exploits IEEE FP16 subnormal mapping: ((nib & 8) << 12) | ((nib & 7) << 9) == fp4_e2m1(nib) * 2^-14
// for all 16 values (including 0.5). Pre-scaling s_f16x2 by 2^14 (up to 65024.0 <= 65504.0 FP16 max)
// folds the 2^14 factor into a SINGLE mul.rn.f16x2 per pair, then converts via cvt.rn.satfinite.e4m3x2.f16x2!
__device__ __forceinline__ uint32_t fp4_2bytes_to_e4m3x4_f16(uint32_t two_bytes, uint32_t s_f16x2_pow14) {
    uint32_t x0 = (two_bytes & 0x000FU) | ((two_bytes & 0x00F0U) << 12);
    uint32_t x1 = ((two_bytes >> 8) & 0x000FU) | ((two_bytes & 0xF000U) << 4);
    uint32_t u0 = ((x0 << 12) & 0x80008000U) | ((x0 << 9) & 0x0E000E00U);
    uint32_t u1 = ((x1 << 12) & 0x80008000U) | ((x1 << 9) & 0x0E000E00U);
    uint32_t h0, h1;
    uint16_t e0, e1;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h0) : "r"(u0), "r"(s_f16x2_pow14));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h1) : "r"(u1), "r"(s_f16x2_pow14));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e0) : "r"(h0));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e1) : "r"(h1));
    return static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
}

__device__ __forceinline__ void fp8_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void fp8_cp_async_4(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" : : "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void fp8_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" : : : "memory");
}

__device__ __forceinline__ void fp8_cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" : : : "memory");
}

__device__ __forceinline__ void fp8_cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" : : : "memory");
}

__device__ __forceinline__ void fp8_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)
    );
}

__device__ __forceinline__ void fp8_mma_m16n8k32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Bank-conflict-free XOR swizzle for smem_A: BK=128 x 1B = 128B/row = 8 uint4/row.
__device__ __forceinline__ uint32_t fp8_swz_a(uint32_t row, uint32_t col16) {
    return (row << 3) | (col16 ^ (row & 7U));
}

// Bank-conflict-free XOR swizzle for smem_W: BK/2=64B/row = 4 uint4/row.
// Swizzling by (row >> 1) & 3 puts rows 0..7 across all 32 banks with zero conflicts!
__device__ __forceinline__ uint32_t fp8_swz_w(uint32_t row, uint32_t col16) {
    return (row << 2) | (col16 ^ ((row >> 1) & 3U));
}

// ============================================================================
// 1. SoA Activation Quantizer: X[M, K] -> x_fp8[M, K] + x_scale[M, K/128]
//    1 warp (32 lanes) per 128-element block (4 elements/lane).
// ============================================================================

template <uint32_t XDT>
__device__ __forceinline__ void quant_x_to_fp8_soa_impl(
    const uint8_t* __restrict__ x,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scale,
    uint64_t M,
    uint64_t K
) {
    const uint64_t num_blks_per_row = K >> 7; // K / 128
    const uint64_t total_blks = M * num_blks_per_row;
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;

    for (uint64_t b = warp_id; b < total_blks; b += num_warps) {
        const uint64_t elem_base = (b << 7) + (static_cast<uint64_t>(lane) << 2);
        float v0, v1, v2, v3;
        if constexpr (XDT == F8QDT_FLOAT32) {
            float4 f4 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x) + elem_base);
            v0 = f4.x; v1 = f4.y; v2 = f4.z; v3 = f4.w;
        } else if constexpr (XDT == F8QDT_BFLOAT16) {
            uint2 u2 = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(x) + elem_base);
            v0 = bf16_to_f32(static_cast<uint16_t>(u2.x & 0xFFFFU));
            v1 = bf16_to_f32(static_cast<uint16_t>(u2.x >> 16));
            v2 = bf16_to_f32(static_cast<uint16_t>(u2.y & 0xFFFFU));
            v3 = bf16_to_f32(static_cast<uint16_t>(u2.y >> 16));
        } else {
            uint2 u2 = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(x) + elem_base);
            float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u2.x));
            float2 c = __half22float2(*reinterpret_cast<const __half2*>(&u2.y));
            v0 = a.x; v1 = a.y; v2 = c.x; v3 = c.y;
        }

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off));
        }
        const float xs = amax * (1.0f / 448.0f);
        const float inv_xs = (amax > 0.0f) ? (448.0f / amax) : 0.0f;

        uint16_t p01 = cvt_f32x2_to_e4m3x2(v0 * inv_xs, v1 * inv_xs);
        uint16_t p23 = cvt_f32x2_to_e4m3x2(v2 * inv_xs, v3 * inv_xs);
        reinterpret_cast<uint32_t*>(x_fp8)[elem_base >> 2] =
            static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p23) << 16);
        if (lane == 0U) {
            x_scale[b] = xs;
        }
    }
}

extern "C" __global__ void quant_x_to_fp8_soa_bf16(
    const uint8_t* __restrict__ x, uint8_t* __restrict__ x_fp8, float* __restrict__ x_scale,
    uint64_t M, uint64_t K
) {
    quant_x_to_fp8_soa_impl<F8QDT_BFLOAT16>(x, x_fp8, x_scale, M, K);
}

extern "C" __global__ void quant_x_to_fp8_soa_f16(
    const uint8_t* __restrict__ x, uint8_t* __restrict__ x_fp8, float* __restrict__ x_scale,
    uint64_t M, uint64_t K
) {
    quant_x_to_fp8_soa_impl<F8QDT_FLOAT16>(x, x_fp8, x_scale, M, K);
}

extern "C" __global__ void quant_x_to_fp8_soa_f32(
    const uint8_t* __restrict__ x, uint8_t* __restrict__ x_fp8, float* __restrict__ x_scale,
    uint64_t M, uint64_t K
) {
    quant_x_to_fp8_soa_impl<F8QDT_FLOAT32>(x, x_fp8, x_scale, M, K);
}

// ============================================================================
// 2. Stage Loader (BK = 128: 100% async cp.async A_fp8 + W_fp4 + raw S_bf16/f16 + XS)
// ============================================================================

template <int BM, int BN, int NTHREADS, bool IsGated>
__device__ __forceinline__ void fp8_load_stage(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_scale,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ ws0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ ws1,
    uint64_t block_m,
    uint64_t block_n,
    uint64_t kt, // K-tile index (k_off = kt * 128)
    const QuantFP4FP8Spec& spec,
    uint32_t tid,
    uint4* smem_A,
    uint4* smem_W,
    uint4* smem_Sraw,
    float* smem_XS
) {
    const uint64_t k_off = kt << 7;
    // 1. Load A_fp8[BM, 128B] (8 uint4/row).
    constexpr int A_VECS = BM * 8;
    #pragma unroll
    for (int i = 0; i < A_VECS; i += NTHREADS) {
        int idx = i + static_cast<int>(tid);
        if (idx < A_VECS) {
            uint32_t row = static_cast<uint32_t>(idx) >> 3;
            uint32_t col16 = static_cast<uint32_t>(idx) & 7U;
            uint64_t m_g = block_m + row;
            uint4* dst = smem_A + fp8_swz_a(row, col16);
            if (m_g < spec.M) {
                fp8_cp_async_16(dst, x_fp8 + m_g * spec.K + k_off + (static_cast<uint64_t>(col16) << 4));
            } else {
                *dst = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    }

    // 2. Load X scales[BM] (1 float/row via non-blocking cp.async.ca 4B).
    const uint64_t num_k128 = spec.K >> 7;
    #pragma unroll
    for (int i = 0; i < BM; i += NTHREADS) {
        int row = i + static_cast<int>(tid);
        if (row < BM) {
            uint64_t m_g = block_m + row;
            if (m_g < spec.M) {
                fp8_cp_async_4(&smem_XS[row], &x_scale[m_g * num_k128 + kt]);
            } else {
                smem_XS[row] = 0.0f;
            }
        }
    }

    // 3. Load W_fp4[BN, 64B] (4 uint4/row = 2 full 32B DRAM sectors).
    constexpr int W_VECS = BN * 4;
    constexpr uint32_t HALF_N = static_cast<uint32_t>(BN / 2);
    const uint64_t w_row_bytes = spec.K >> 1;
    const uint64_t w_k_bytes = k_off >> 1;
    #pragma unroll
    for (int i = 0; i < W_VECS; i += NTHREADS) {
        int idx = i + static_cast<int>(tid);
        if (idx < W_VECS) {
            uint32_t row = static_cast<uint32_t>(idx) >> 2;
            uint32_t col16 = static_cast<uint32_t>(idx) & 3U;
            uint32_t n_rel = (IsGated && row >= HALF_N) ? (row - HALF_N) : row;
            const uint8_t* w_src = (IsGated && row >= HALF_N) ? w1 : w0;
            uint64_t n_g = block_n + n_rel;
            uint4* dst = smem_W + fp8_swz_w(row, col16);
            if (n_g < spec.N) {
                fp8_cp_async_16(dst, w_src + n_g * w_row_bytes + w_k_bytes + (static_cast<uint64_t>(col16) << 4));
            } else {
                *dst = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    }

    // 4. Load raw W scales Sraw[BN] (16 bytes/row = 8 BF16/F16 scales via 1 non-blocking cp.async.cg).
    // For MXFP4 (ws_blk_shift == 1, 16-bit), load 4 scales (8B) and duplicate via __byte_perm.
    // For other group sizes or F32 scales, pack 8 BF16 scales into smem_Sraw[row].
    const bool fast_g16_16b = (spec.ws_mode == 2U && spec.ws_blk_shift == 0U &&
                               (spec.ws_dt == F8QDT_BFLOAT16 || spec.ws_dt == F8QDT_FLOAT16));
    const bool fast_g32_16b = (spec.ws_mode == 2U && spec.ws_blk_shift == 1U &&
                               (spec.ws_dt == F8QDT_BFLOAT16 || spec.ws_dt == F8QDT_FLOAT16));
    const uint64_t blk16_base = kt << 3;
    #pragma unroll
    for (int i = 0; i < BN; i += NTHREADS) {
        int row = i + static_cast<int>(tid);
        if (row < BN) {
            uint32_t n_rel = (IsGated && static_cast<uint32_t>(row) >= HALF_N) ? (static_cast<uint32_t>(row) - HALF_N) : static_cast<uint32_t>(row);
            const uint8_t* ws_src = (IsGated && static_cast<uint32_t>(row) >= HALF_N) ? ws1 : ws0;
            uint64_t n_g = block_n + n_rel;
            if (n_g < spec.N) {
                if (fast_g16_16b) {
                    const uint16_t* src_s = reinterpret_cast<const uint16_t*>(ws_src) + n_g * spec.ws_num_col_blks + blk16_base;
                    fp8_cp_async_16(&smem_Sraw[row], src_s);
                } else if (fast_g32_16b) {
                    const uint16_t* src_s = reinterpret_cast<const uint16_t*>(ws_src) + n_g * spec.ws_num_col_blks + (blk16_base >> 1);
                    uint2 s4 = *reinterpret_cast<const uint2*>(src_s);
                    smem_Sraw[row] = make_uint4(
                        __byte_perm(s4.x, s4.x, 0x1010U),
                        __byte_perm(s4.x, s4.x, 0x3232U),
                        __byte_perm(s4.y, s4.y, 0x1010U),
                        __byte_perm(s4.y, s4.y, 0x3232U)
                    );
                } else if (spec.ws_mode == 2U) {
                    uint64_t row_off = n_g * spec.ws_num_col_blks;
                    float sv[8];
                    #pragma unroll
                    for (uint32_t j = 0U; j < 8U; ++j) {
                        sv[j] = fp8_load_any_f32(ws_src, row_off + ((blk16_base + j) >> spec.ws_blk_shift), spec.ws_dt);
                    }
                    smem_Sraw[row] = pack_bf16x8(sv);
                } else {
                    uint64_t s_idx = (spec.ws_mode == 0U) ? 0ULL : n_g;
                    uint16_t s16 = f32_to_bf16(fp8_load_any_f32(ws_src, s_idx, spec.ws_dt));
                    uint32_t s2 = static_cast<uint32_t>(s16) | (static_cast<uint32_t>(s16) << 16);
                    smem_Sraw[row] = make_uint4(s2, s2, s2, s2);
                }
            } else {
                smem_Sraw[row] = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    }
}

// ============================================================================
// 3. Core FP8 E4M3 Tensor-Core FP4 GEMM & Gated MLP Template (BK = 128)
// ============================================================================

template <int BM, int BN, int WX, int WY, int STAGES, bool IsGated>
__device__ __forceinline__ void quant_fp4_fp8_gemm_impl(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_scale,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ ws0,
    const uint8_t* __restrict__ w1,   // bias when !IsGated; w_up when IsGated
    const uint8_t* __restrict__ ws1,  // unused when !IsGated; ws_up when IsGated
    uint8_t* __restrict__ out,
    const QuantFP4FP8Spec& spec
) {
    constexpr int NTHREADS = WX * WY * 32;
    constexpr int WM = BM / WX;
    constexpr int WN = BN / WY;
    constexpr int MTILES = WM / 16;
    constexpr int NTILES = WN / 8;
    constexpr int HALF_N = BN / 2;

    struct PipeSmem {
        uint4 A[STAGES][BM * 8];
        uint4 W[STAGES][BN * 4];
        uint4 Sraw[STAGES][BN];
        float XS[STAGES][BM];
    };
    __shared__ union {
        PipeSmem pipe;
        float gate_stage[BM * HALF_N];
    } smem;

    // L2-friendly 2D CTA swizzle (group of 8 M-tiles along N).
    const uint32_t group_m = 8U;
    const uint32_t tiles_per_group = group_m * spec.grid_n;
    const uint32_t group_id = blockIdx.x / tiles_per_group;
    const uint32_t first_m = group_id * group_m;
    const uint32_t cur_group_m = (spec.grid_m - first_m < group_m) ? (spec.grid_m - first_m) : group_m;
    const uint32_t in_group = blockIdx.x - group_id * tiles_per_group;
    const uint32_t tile_m = first_m + (in_group % cur_group_m);
    const uint32_t tile_n = in_group / cur_group_m;

    const uint64_t block_m = static_cast<uint64_t>(tile_m) * BM;
    const uint64_t block_n = static_cast<uint64_t>(tile_n) * (IsGated ? HALF_N : BN);
    if (block_m >= spec.M || block_n >= spec.N) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t wx = wid / WY;
    const uint32_t wy = wid % WY;
    const uint32_t m_warp = wx * WM;
    const uint32_t n_warp = wy * WN;

    const bool sraw_is_f16 = (spec.ws_mode == 2U && spec.ws_blk_shift <= 1U && spec.ws_dt == F8QDT_FLOAT16);

    const uint64_t num_k_tiles = spec.K >> 7; // K / 128
    const uint32_t split_k = spec.split_k;
    const uint32_t ks = blockIdx.y;
    const uint64_t tiles_per_split = (num_k_tiles + split_k - 1ULL) / split_k;
    const uint64_t kt_start = static_cast<uint64_t>(ks) * tiles_per_split;
    uint64_t kt_end = kt_start + tiles_per_split;
    if (kt_end > num_k_tiles) kt_end = num_k_tiles;

    float c[MTILES][NTILES][4];
    #pragma unroll
    for (int mi = 0; mi < MTILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
            c[mi][ni][0] = 0.0f;
            c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f;
            c[mi][ni][3] = 0.0f;
        }
    }

    const uint32_t r0_off = lane >> 2;
    const uint32_t r1_off = r0_off + 8U;
    const uint32_t c0_off = (lane & 3U) << 1;

    if (kt_start < kt_end) {
        const uint32_t lane_row_b = lane >> 2;  // 0..7
        const uint32_t k_group_b = lane & 3U;   // 0..3
        const uint32_t lane_m_a = lane & 15U;
        const uint32_t lane_c_a = lane >> 4;
        const uint32_t shfl_src0 = (lane & 3U) << 3;
        const uint32_t shfl_src1 = shfl_src0 | 4U;

        auto compute_stage = [&](uint32_t stage) {
            const uint4* cur_A = smem.pipe.A[stage];
            const uint4* cur_W = smem.pipe.W[stage];
            const uint4* cur_Sraw = smem.pipe.Sraw[stage];
            const float* cur_XS = smem.pipe.XS[stage];

            float tmp[MTILES][NTILES][4];
            #pragma unroll
            for (int mi = 0; mi < MTILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < NTILES; ++ni) {
                    tmp[mi][ni][0] = 0.0f;
                    tmp[mi][ni][1] = 0.0f;
                    tmp[mi][ni][2] = 0.0f;
                    tmp[mi][ni][3] = 0.0f;
                }
            }

            // Decode raw 8 scales per row from SMEM (1 LDS.128/ni), normalize by (65024 / rmax)
            // so 2^14 is pre-folded into FP16x2 (single HMUL2 per pair!) and row_scale = rmax / 3.96875f.
            uint4 s8_pow14[NTILES];
            float row_s_mine[NTILES];
            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                const uint32_t n_row = n_warp + static_cast<uint32_t>(ni * 8) + lane_row_b;
                uint4 raw = cur_Sraw[n_row];
                float sv[8];
                if (sraw_is_f16) {
                    unpack_f16x8(raw, sv);
                } else {
                    unpack_bf16x8(raw, sv);
                }
                float rmax = fmaxf(
                    fmaxf(fmaxf(fabsf(sv[0]), fabsf(sv[1])), fmaxf(fabsf(sv[2]), fabsf(sv[3]))),
                    fmaxf(fmaxf(fabsf(sv[4]), fabsf(sv[5])), fmaxf(fabsf(sv[6]), fabsf(sv[7])))
                );
                float inv_s = (rmax > 0.0f) ? (65024.0f / rmax) : 0.0f;
                row_s_mine[ni] = rmax * (1.0f / 3.96875f);
                #pragma unroll
                for (int j = 0; j < 8; ++j) sv[j] *= inv_s;
                s8_pow14[ni] = pack_f16x8(sv);
            }

            #pragma unroll
            for (uint32_t k_sub = 0U; k_sub < 4U; ++k_sub) {
                uint32_t b0_arr[NTILES], b1_arr[NTILES];
                #pragma unroll
                for (int ni = 0; ni < NTILES; ++ni) {
                    const uint32_t n_row = n_warp + static_cast<uint32_t>(ni * 8) + lane_row_b;
                    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(cur_W + fp8_swz_w(n_row, k_sub));
                    uint32_t w_lo16 = static_cast<uint32_t>(w16[k_group_b]);
                    uint32_t w_hi16 = static_cast<uint32_t>(w16[4U + k_group_b]);
                    uint32_t s_pair = (k_sub == 0U) ? s8_pow14[ni].x :
                                      (k_sub == 1U) ? s8_pow14[ni].y :
                                      (k_sub == 2U) ? s8_pow14[ni].z : s8_pow14[ni].w;
                    uint32_t s_lo2 = __byte_perm(s_pair, s_pair, 0x1010U);
                    uint32_t s_hi2 = __byte_perm(s_pair, s_pair, 0x3232U);
                    b0_arr[ni] = fp4_2bytes_to_e4m3x4_f16(w_lo16, s_lo2);
                    b1_arr[ni] = fp4_2bytes_to_e4m3x4_f16(w_hi16, s_hi2);
                }

                const uint32_t c_ld = (k_sub << 1) + lane_c_a;
                #pragma unroll
                for (int mi = 0; mi < MTILES; ++mi) {
                    const uint32_t m_ld = m_warp + static_cast<uint32_t>(mi * 16) + lane_m_a;
                    uint32_t a0, a1, a2, a3;
                    fp8_ldmatrix_x4(a0, a1, a2, a3, cur_A + fp8_swz_a(m_ld, c_ld));
                    #pragma unroll
                    for (int ni = 0; ni < NTILES; ++ni) {
                        fp8_mma_m16n8k32(
                            tmp[mi][ni][0], tmp[mi][ni][1], tmp[mi][ni][2], tmp[mi][ni][3],
                            a0, a1, a2, a3,
                            b0_arr[ni], b1_arr[ni]
                        );
                    }
                }
            }

            // Broadcast row scales via warp shuffle (zero smem_RowS!) and fold once per BK=128.
            float rs0_arr[NTILES], rs1_arr[NTILES];
            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                rs0_arr[ni] = __shfl_sync(0xFFFFFFFFU, row_s_mine[ni], shfl_src0);
                rs1_arr[ni] = __shfl_sync(0xFFFFFFFFU, row_s_mine[ni], shfl_src1);
            }
            #pragma unroll
            for (int mi = 0; mi < MTILES; ++mi) {
                float xs0 = cur_XS[m_warp + static_cast<uint32_t>(mi * 16) + r0_off];
                float xs1 = cur_XS[m_warp + static_cast<uint32_t>(mi * 16) + r1_off];
                #pragma unroll
                for (int ni = 0; ni < NTILES; ++ni) {
                    c[mi][ni][0] = fmaf(tmp[mi][ni][0], xs0 * rs0_arr[ni], c[mi][ni][0]);
                    c[mi][ni][1] = fmaf(tmp[mi][ni][1], xs0 * rs1_arr[ni], c[mi][ni][1]);
                    c[mi][ni][2] = fmaf(tmp[mi][ni][2], xs1 * rs0_arr[ni], c[mi][ni][2]);
                    c[mi][ni][3] = fmaf(tmp[mi][ni][3], xs1 * rs1_arr[ni], c[mi][ni][3]);
                }
            }
        };

        if constexpr (STAGES == 3) {
            fp8_load_stage<BM, BN, NTHREADS, IsGated>(
                x_fp8, x_scale, w0, ws0, w1, ws1, block_m, block_n, kt_start, spec, tid,
                smem.pipe.A[0], smem.pipe.W[0], smem.pipe.Sraw[0], smem.pipe.XS[0]
            );
            fp8_cp_async_commit();
            if (kt_start + 1ULL < kt_end) {
                fp8_load_stage<BM, BN, NTHREADS, IsGated>(
                    x_fp8, x_scale, w0, ws0, w1, ws1, block_m, block_n, kt_start + 1ULL, spec, tid,
                    smem.pipe.A[1], smem.pipe.W[1], smem.pipe.Sraw[1], smem.pipe.XS[1]
                );
                fp8_cp_async_commit();
                fp8_cp_async_wait_1();
            } else {
                fp8_cp_async_wait_all();
            }
            __syncthreads();

            uint32_t cur = 0U;
            for (uint64_t kt = kt_start; kt < kt_end; ++kt) {
                uint32_t load_s = (cur == 0U) ? 2U : (cur - 1U);
                if (kt + 2ULL < kt_end) {
                    fp8_load_stage<BM, BN, NTHREADS, IsGated>(
                        x_fp8, x_scale, w0, ws0, w1, ws1, block_m, block_n, kt + 2ULL, spec, tid,
                        smem.pipe.A[load_s], smem.pipe.W[load_s], smem.pipe.Sraw[load_s], smem.pipe.XS[load_s]
                    );
                    fp8_cp_async_commit();
                }
                compute_stage(cur);
                if (kt + 1ULL < kt_end) {
                    if (kt + 2ULL < kt_end) {
                        fp8_cp_async_wait_1();
                    } else {
                        fp8_cp_async_wait_all();
                    }
                    __syncthreads();
                }
                cur = (cur == 2U) ? 0U : (cur + 1U);
            }
        } else {
            fp8_load_stage<BM, BN, NTHREADS, IsGated>(
                x_fp8, x_scale, w0, ws0, w1, ws1, block_m, block_n, kt_start, spec, tid,
                smem.pipe.A[0], smem.pipe.W[0], smem.pipe.Sraw[0], smem.pipe.XS[0]
            );
            fp8_cp_async_commit();

            for (uint64_t kt = kt_start; kt < kt_end; ++kt) {
                const uint32_t cur = static_cast<uint32_t>(kt - kt_start) & 1U;
                const uint32_t nxt = cur ^ 1U;
                if (kt + 1ULL < kt_end) {
                    fp8_load_stage<BM, BN, NTHREADS, IsGated>(
                        x_fp8, x_scale, w0, ws0, w1, ws1, block_m, block_n, kt + 1ULL, spec, tid,
                        smem.pipe.A[nxt], smem.pipe.W[nxt], smem.pipe.Sraw[nxt], smem.pipe.XS[nxt]
                    );
                    fp8_cp_async_commit();
                    fp8_cp_async_wait_1();
                } else {
                    fp8_cp_async_wait_all();
                }
                __syncthreads();

                compute_stage(cur);

                if (kt + 1ULL < kt_end) {
                    __syncthreads();
                }
            }
        }
    }

    if constexpr (IsGated) {
        __syncthreads();
        constexpr uint32_t HALF_WY = static_cast<uint32_t>(WY / 2);
        if (wy < HALF_WY) {
            #pragma unroll
            for (int mi = 0; mi < MTILES; ++mi) {
                uint32_t rm0 = m_warp + static_cast<uint32_t>(mi * 16) + r0_off;
                uint32_t rm1 = m_warp + static_cast<uint32_t>(mi * 16) + r1_off;
                #pragma unroll
                for (int ni = 0; ni < NTILES; ++ni) {
                    uint32_t cn = n_warp + static_cast<uint32_t>(ni * 8) + c0_off;
                    smem.gate_stage[rm0 * HALF_N + cn]      = c[mi][ni][0];
                    smem.gate_stage[rm0 * HALF_N + cn + 1U] = c[mi][ni][1];
                    smem.gate_stage[rm1 * HALF_N + cn]      = c[mi][ni][2];
                    smem.gate_stage[rm1 * HALF_N + cn + 1U] = c[mi][ni][3];
                }
            }
        }
        __syncthreads();
        if (wy >= HALF_WY) {
            const uint32_t n_local_base = (wy - HALF_WY) * WN;
            #pragma unroll
            for (int mi = 0; mi < MTILES; ++mi) {
                uint32_t rm0 = m_warp + static_cast<uint32_t>(mi * 16) + r0_off;
                uint32_t rm1 = m_warp + static_cast<uint32_t>(mi * 16) + r1_off;
                uint64_t mg0 = block_m + rm0;
                uint64_t mg1 = block_m + rm1;
                #pragma unroll
                for (int ni = 0; ni < NTILES; ++ni) {
                    uint32_t cn = n_local_base + static_cast<uint32_t>(ni * 8) + c0_off;
                    uint64_t ng0 = block_n + cn;
                    uint64_t ng1 = ng0 + 1ULL;
                    if (mg0 < spec.M) {
                        if (ng0 < spec.N) {
                            float g0 = smem.gate_stage[rm0 * HALF_N + cn];
                            fp8_store_f32(out, mg0 * spec.N + ng0, spec.out_dt, fp8_apply_act(g0, spec.act_type) * c[mi][ni][0]);
                        }
                        if (ng1 < spec.N) {
                            float g1 = smem.gate_stage[rm0 * HALF_N + cn + 1U];
                            fp8_store_f32(out, mg0 * spec.N + ng1, spec.out_dt, fp8_apply_act(g1, spec.act_type) * c[mi][ni][1]);
                        }
                    }
                    if (mg1 < spec.M) {
                        if (ng0 < spec.N) {
                            float g2 = smem.gate_stage[rm1 * HALF_N + cn];
                            fp8_store_f32(out, mg1 * spec.N + ng0, spec.out_dt, fp8_apply_act(g2, spec.act_type) * c[mi][ni][2]);
                        }
                        if (ng1 < spec.N) {
                            float g3 = smem.gate_stage[rm1 * HALF_N + cn + 1U];
                            fp8_store_f32(out, mg1 * spec.N + ng1, spec.out_dt, fp8_apply_act(g3, spec.act_type) * c[mi][ni][3]);
                        }
                    }
                }
            }
        }
    } else if (split_k > 1U) {
        float* part_out = reinterpret_cast<float*>(out) + static_cast<uint64_t>(ks) * spec.M * spec.N;
        #pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            uint64_t mg0 = block_m + m_warp + static_cast<uint32_t>(mi * 16) + r0_off;
            uint64_t mg1 = block_m + m_warp + static_cast<uint32_t>(mi * 16) + r1_off;
            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                uint64_t ng0 = block_n + n_warp + static_cast<uint32_t>(ni * 8) + c0_off;
                uint64_t ng1 = ng0 + 1ULL;
                if (mg0 < spec.M) {
                    if (ng0 < spec.N) part_out[mg0 * spec.N + ng0] = c[mi][ni][0];
                    if (ng1 < spec.N) part_out[mg0 * spec.N + ng1] = c[mi][ni][1];
                }
                if (mg1 < spec.M) {
                    if (ng0 < spec.N) part_out[mg1 * spec.N + ng0] = c[mi][ni][2];
                    if (ng1 < spec.N) part_out[mg1 * spec.N + ng1] = c[mi][ni][3];
                }
            }
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            uint64_t mg0 = block_m + m_warp + static_cast<uint32_t>(mi * 16) + r0_off;
            uint64_t mg1 = block_m + m_warp + static_cast<uint32_t>(mi * 16) + r1_off;
            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                uint64_t ng0 = block_n + n_warp + static_cast<uint32_t>(ni * 8) + c0_off;
                uint64_t ng1 = ng0 + 1ULL;
                float b0_val = (spec.has_bias && ng0 < spec.N) ? fp8_load_any_f32(w1, ng0, spec.bias_dt) : 0.0f;
                float b1_val = (spec.has_bias && ng1 < spec.N) ? fp8_load_any_f32(w1, ng1, spec.bias_dt) : 0.0f;
                if (mg0 < spec.M) {
                    if (ng0 < spec.N) {
                        float v = c[mi][ni][0] + b0_val;
                        if (spec.act_type != F8ACT_NONE) v = fp8_apply_act(v, spec.act_type);
                        fp8_store_f32(out, mg0 * spec.N + ng0, spec.out_dt, v);
                    }
                    if (ng1 < spec.N) {
                        float v = c[mi][ni][1] + b1_val;
                        if (spec.act_type != F8ACT_NONE) v = fp8_apply_act(v, spec.act_type);
                        fp8_store_f32(out, mg0 * spec.N + ng1, spec.out_dt, v);
                    }
                }
                if (mg1 < spec.M) {
                    if (ng0 < spec.N) {
                        float v = c[mi][ni][2] + b0_val;
                        if (spec.act_type != F8ACT_NONE) v = fp8_apply_act(v, spec.act_type);
                        fp8_store_f32(out, mg1 * spec.N + ng0, spec.out_dt, v);
                    }
                    if (ng1 < spec.N) {
                        float v = c[mi][ni][3] + b1_val;
                        if (spec.act_type != F8ACT_NONE) v = fp8_apply_act(v, spec.act_type);
                        fp8_store_f32(out, mg1 * spec.N + ng1, spec.out_dt, v);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. Entry Points ({xl, med, small, tiny} x {standard, gated})
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 2) void quant_fp4_fp8_xl(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, QuantFP4FP8Spec spec
) {
    quant_fp4_fp8_gemm_impl<128, 64, 1, 4, 2, false>(x_fp8, x_scale, w, ws, bias, nullptr, out, spec);
}

extern "C" __global__ __launch_bounds__(128, 3) void quant_fp4_fp8_med(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, QuantFP4FP8Spec spec
) {
    quant_fp4_fp8_gemm_impl<64, 64, 1, 4, 2, false>(x_fp8, x_scale, w, ws, bias, nullptr, out, spec);
}

extern "C" __global__ __launch_bounds__(128, 2) void quant_fp4_fp8_small(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, QuantFP4FP8Spec spec
) {
    quant_fp4_fp8_gemm_impl<32, 128, 1, 4, 2, false>(x_fp8, x_scale, w, ws, bias, nullptr, out, spec);
}

extern "C" __global__ __launch_bounds__(128, 3) void quant_fp4_fp8_tiny(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, QuantFP4FP8Spec spec
) {
    quant_fp4_fp8_gemm_impl<16, 64, 1, 4, 3, false>(x_fp8, x_scale, w, ws, bias, nullptr, out, spec);
}

extern "C" __global__ __launch_bounds__(256, 2) void quant_fp4_fp8_gated_xl(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wsg,
    const uint8_t* __restrict__ wu, const uint8_t* __restrict__ wsu,
    uint8_t* __restrict__ out, QuantFP4FP8Spec spec
) {
    quant_fp4_fp8_gemm_impl<128, 64, 2, 4, 2, true>(x_fp8, x_scale, wg, wsg, wu, wsu, out, spec);
}

extern "C" __global__ __launch_bounds__(128, 3) void quant_fp4_fp8_gated_med(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wsg,
    const uint8_t* __restrict__ wu, const uint8_t* __restrict__ wsu,
    uint8_t* __restrict__ out, QuantFP4FP8Spec spec
) {
    quant_fp4_fp8_gemm_impl<64, 64, 1, 4, 2, true>(x_fp8, x_scale, wg, wsg, wu, wsu, out, spec);
}

extern "C" __global__ __launch_bounds__(128, 2) void quant_fp4_fp8_gated_small(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wsg,
    const uint8_t* __restrict__ wu, const uint8_t* __restrict__ wsu,
    uint8_t* __restrict__ out, QuantFP4FP8Spec spec
) {
    quant_fp4_fp8_gemm_impl<32, 128, 1, 4, 2, true>(x_fp8, x_scale, wg, wsg, wu, wsu, out, spec);
}

extern "C" __global__ __launch_bounds__(128, 3) void quant_fp4_fp8_gated_tiny(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wsg,
    const uint8_t* __restrict__ wu, const uint8_t* __restrict__ wsu,
    uint8_t* __restrict__ out, QuantFP4FP8Spec spec
) {
    quant_fp4_fp8_gemm_impl<16, 64, 1, 4, 3, true>(x_fp8, x_scale, wg, wsg, wu, wsu, out, spec);
}
