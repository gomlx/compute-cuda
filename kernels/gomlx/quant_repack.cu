// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Ampere+ (sm_80+) Dual-Friendly Tensor-Core Repacked GGML Weights (PTX compute_80):
//   - Repacks native GGML weights (Q4_K, Q5_K, Q8_0, Q4_0) into 16x256 macro-tiles with
//     EXACT SAME byte footprint (zero extra VRAM when replacing donated constants or merged weights).
//   - Pre-interleaves quants in exact mma.sync.m16n8k32 B-operand register order so every warp
//     loads 16 rows x 64 K (Q4_K/Q5_K/Q4_0) or 16 rows x 32 K (Q8_0) in a single 100%-coalesced
//     LDG.128 (uint4) straight into registers:
//       * ZERO smem_B, ZERO smem_B_dm/sc/mn shared memory
//       * ZERO ldmatrix on B, ZERO LDS on scales inside the MMA loop
//       * Enables BM=128 tiles with only ~18.5 KiB total SMEM (2x weight reuse across M)
//   - Also provides high-bandwidth M=1 MMVQ kernels reading the exact same 16x256 repacked layout
//     so donated weights are repacked once and shared seamlessly by both prefill and decode.

#include "common.cuh"

// DType codes matching ptx.QuantDTypeCode in internal/ptx/quant_specs.go.
#define RQDT_FLOAT32  0U
#define RQDT_FLOAT16  1U
#define RQDT_BFLOAT16 2U

// ActivationType codes matching compute.ActivationType.
#define RACT_NONE         0U
#define RACT_RELU         1U
#define RACT_SIGMOID      2U
#define RACT_HARD_SIGMOID 3U
#define RACT_LEAKY_RELU   4U
#define RACT_SELU         5U
#define RACT_SILU         6U
#define RACT_HARD_SWISH   7U
#define RACT_TANH         8U
#define RACT_GELU         9U
#define RACT_GELU_APPROX  10U
#define RACT_SOFTPLUS     12U
#define RACT_RELU2        13U

#define RSELU_ALPHA_F32     1.6732632423543772848170429916717f
#define RSELU_SCALE_F32     1.0507009873554804934193349852946f
#define RSQRT_2_OVER_PI_F32 0.79788456080286535587989211986876f
#define RINV_SQRT_2_F32     0.70710678118654752440084436210485f

// Matches XQ8BlockMeta in quant_mmq.cu (8 bytes).
struct __align__(8) RepackXQ8Meta {
    float d;
    float s;
};

// Matches ptx.QuantMMQSpec (64 bytes).
struct RepackMMQSpec {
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
static_assert(sizeof(RepackMMQSpec) == 64, "RepackMMQSpec size mismatch");

// Matches ptx.QuantMMVQMultiOut (136 bytes).
struct RepackMMVQMultiOut {
    uint64_t out_ptrs[4];
    uint64_t bias_ptrs[4];
    uint64_t offsets[4];
    uint64_t dims[4];
    uint32_t count;
    uint32_t has_bias;
};
static_assert(sizeof(RepackMMVQMultiOut) == 136, "RepackMMVQMultiOut size mismatch");

// Macro-tile byte sizes (exact same bytes/element as native GGML for 16 rows x 256 K):
static constexpr uint64_t REPACK_TILE_Q4K_BYTES = 16ULL * 144ULL; // 2304 B
static constexpr uint64_t REPACK_TILE_Q5K_BYTES = 16ULL * 176ULL; // 2816 B
static constexpr uint64_t REPACK_TILE_Q80_BYTES = 16ULL * 8ULL * 34ULL; // 4352 B
static constexpr uint64_t REPACK_TILE_Q40_BYTES = 16ULL * 8ULL * 18ULL; // 2304 B

// ============================================================================
// Low-level Helpers
// ============================================================================

__device__ __forceinline__ float r_load_any_f32(const uint8_t* ptr, uint64_t idx, uint32_t dt) {
    if (dt == RQDT_FLOAT32) return reinterpret_cast<const float*>(ptr)[idx];
    if (dt == RQDT_FLOAT16) return f16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    return bf16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
}

__device__ __forceinline__ void r_store_f32(uint8_t* ptr, uint64_t idx, uint32_t dt, float v) {
    if (dt == RQDT_FLOAT32) {
        reinterpret_cast<float*>(ptr)[idx] = v;
    } else if (dt == RQDT_FLOAT16) {
        reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_f16(v);
    } else {
        reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16(v);
    }
}

__device__ __forceinline__ float r_apply_act(float x, uint32_t act) {
    switch (act) {
        case RACT_NONE: return x;
        case RACT_RELU: return x > 0.0f ? x : 0.0f;
        case RACT_SIGMOID: return 1.0f / (1.0f + expf(-x));
        case RACT_HARD_SIGMOID: {
            float v = 0.2f * x + 0.5f;
            return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        }
        case RACT_LEAKY_RELU: return x >= 0.0f ? x : 0.3f * x;
        case RACT_SELU: return x > 0.0f ? RSELU_SCALE_F32 * x : RSELU_SCALE_F32 * RSELU_ALPHA_F32 * expm1f(x);
        case RACT_SILU: return x / (1.0f + expf(-x));
        case RACT_HARD_SWISH: {
            float v = (x + 3.0f) * (1.0f / 6.0f);
            float c = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
            return x * c;
        }
        case RACT_TANH: {
            float r;
            asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
            return r;
        }
        case RACT_GELU: return 0.5f * x * (1.0f + erff(x * RINV_SQRT_2_F32));
        case RACT_GELU_APPROX: {
            float inner = RSQRT_2_OVER_PI_F32 * (x + 0.044715f * x * x * x);
            float t;
            asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(inner));
            return 0.5f * x * (1.0f + t);
        }
        case RACT_SOFTPLUS: return (x > 0.0f ? x : 0.0f) + log1pf(expf(-fabsf(x)));
        case RACT_RELU2: { float r = x > 0.0f ? x : 0.0f; return r * r; }
        default: return x;
    }
}

__device__ __forceinline__ void r_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void r_cp_async_8(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" : : "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void r_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" : : : "memory");
}

__device__ __forceinline__ void r_cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" : : : "memory");
}

__device__ __forceinline__ void r_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)
    );
}

__device__ __forceinline__ void r_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr)
    );
}

__device__ __forceinline__ void r_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(d0), "r"(d1), "r"(d2), "r"(d3)
    );
}

__device__ __forceinline__ int32_t r_dp2a_lo(int32_t a, int32_t b, int32_t c) {
    int32_t d;
    asm("dp2a.lo.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ int32_t r_dp2a_hi(int32_t a, int32_t b, int32_t c) {
    int32_t d;
    asm("dp2a.hi.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ int32_t r_dp2a_8x(uint4 bs, uint32_t mn0123, uint32_t mn4567) {
    int32_t acc = r_dp2a_lo(static_cast<int32_t>(bs.x), static_cast<int32_t>(mn0123), 0);
    acc = r_dp2a_hi(static_cast<int32_t>(bs.y), static_cast<int32_t>(mn0123), acc);
    acc = r_dp2a_lo(static_cast<int32_t>(bs.z), static_cast<int32_t>(mn4567), acc);
    acc = r_dp2a_hi(static_cast<int32_t>(bs.w), static_cast<int32_t>(mn4567), acc);
    return acc;
}

__device__ __forceinline__ uint32_t r_smem_swz(uint32_t row, uint32_t col16) {
    return (row << 2) + (col16 ^ (row & 3U));
}

__device__ __forceinline__ void r_swizzle_cta(uint32_t bid, uint32_t grid_m, uint32_t grid_n, uint32_t& tile_m, uint32_t& tile_n) {
    constexpr uint32_t GROUP_M = 8U;
    uint32_t tiles_per_group = GROUP_M * grid_n;
    uint32_t group_id = bid / tiles_per_group;
    uint32_t first_m = group_id * GROUP_M;
    uint32_t group_size_m = min(grid_m - first_m, GROUP_M);
    uint32_t idx_in_group = bid - group_id * tiles_per_group;
    tile_m = first_m + (idx_in_group % group_size_m);
    tile_n = idx_in_group / group_size_m;
}

// Pre-decode Q4_K/Q5_K 12-byte packed scales (hdr.y, hdr.z, hdr.w) into 3 pre-decoded words:
//   w0: s[0..3] in bits [0..5, 8..13, 16..21, 24..29], top 2 bits of m[0..3] in bits [6..7, 14..15, 22..23, 30..31]
//   w1: s[4..7] in bits [0..5, 8..13, 16..21, 24..29], top 2 bits of m[4..7] in bits [6..7, 14..15, 22..23, 30..31]
//   w2: low 4 bits of m[0..3] in low nibbles of bytes 0..3, low 4 bits of m[4..7] in high nibbles of bytes 0..3
__device__ __forceinline__ void r_encode_predecoded_scales(
    uint32_t raw0, uint32_t raw1, uint32_t raw2,
    uint32_t& out0, uint32_t& out1, uint32_t& out2
) {
    uint32_t s0123 = raw0 & 0x3F3F3F3FU;
    uint32_t m0123 = raw1 & 0x3F3F3F3FU;
    uint32_t s4567 = (raw2 & 0x0F0F0F0FU) | ((raw0 >> 2) & 0x30303030U);
    uint32_t m4567 = ((raw2 >> 4) & 0x0F0F0F0FU) | ((raw1 >> 2) & 0x30303030U);
    out0 = s0123 | ((m0123 & 0x30303030U) << 2);
    out1 = s4567 | ((m4567 & 0x30303030U) << 2);
    out2 = (m0123 & 0x0F0F0F0FU) | ((m4567 & 0x0F0F0F0FU) << 4);
}

// Extract packed 4x uint8 min words mn_lo={m0..m3}, mn_hi={m4..m7} from pre-decoded scale words.
__device__ __forceinline__ void r_decode_predecoded_mins(
    uint32_t w0, uint32_t w1, uint32_t w2,
    uint32_t& mn_lo, uint32_t& mn_hi
) {
    mn_lo = (w2 & 0x0F0F0F0FU) | ((w0 >> 2) & 0x30303030U);
    mn_hi = ((w2 >> 4) & 0x0F0F0F0FU) | ((w1 >> 2) & 0x30303030U);
}

// Expand 4 high-bits h4 (in 0..15) into 0x10-masked bytes: bit j -> bit (8*j + 4).
__device__ __forceinline__ uint32_t r_expand_q5_hi4(uint32_t h4) {
    return ((h4 * 0x00204081U) & 0x01010101U) << 4;
}

__device__ __forceinline__ float r_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFU, v, off);
    return v;
}

__device__ __forceinline__ int32_t r_row4_sum_i32(int32_t v) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 1);
    return v;
}

// ============================================================================
// 1. GPU Repack Kernels: Native GGML [N, wBytesPerRow] -> Repacked [N/16, K/256, tileBytes]
//    Launch: 1 warp (32 threads) per (nt, sb) tile, blockDim.x = 128 (4 warps/CTA).
// ============================================================================

__device__ __forceinline__ uint32_t pack_q4k_lane_word(const uint8_t* qs32, uint32_t is_hi, uint32_t tid_g) {
    uint32_t lo_off = tid_g * 4U;
    uint32_t hi_off = 16U + lo_off;
    uint32_t w_lo = *reinterpret_cast<const uint32_t*>(qs32 + lo_off);
    uint32_t w_hi = *reinterpret_cast<const uint32_t*>(qs32 + hi_off);
    if (is_hi) {
        w_lo = (w_lo >> 4) & 0x0F0F0F0FU;
        w_hi = w_hi & 0xF0F0F0F0U;
    } else {
        w_lo = w_lo & 0x0F0F0F0FU;
        w_hi = (w_hi & 0x0F0F0F0FU) << 4;
    }
    return w_lo | w_hi;
}

extern "C" __global__ void quant_repack_ggml_q4_k(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint64_t N, uint64_t K, uint64_t w_bytes_per_row
) {
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t num_nt = N >> 4;
    const uint64_t num_sb = K >> 8;
    const uint64_t total_tiles = num_nt * num_sb;
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;

    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;

    for (uint64_t t = warp_id; t < total_tiles; t += num_warps) {
        uint64_t nt = t / num_sb;
        uint64_t sb = t - nt * num_sb;
        uint8_t* tile_out = dst + t * REPACK_TILE_Q4K_BYTES;

        // 1. Repack dm[16] (64 B) and pre-decoded SoA sc_words[3][16] (192 B).
        if (lane < 16U) {
            const uint8_t* row_sb = src + (nt * 16ULL + lane) * w_bytes_per_row + sb * 144ULL;
            uint4 hdr = *reinterpret_cast<const uint4*>(row_sb);
            reinterpret_cast<uint32_t*>(tile_out)[lane] = hdr.x;
            uint32_t* sc_out = reinterpret_cast<uint32_t*>(tile_out + 64U);
            uint32_t sw0, sw1, sw2;
            r_encode_predecoded_scales(hdr.y, hdr.z, hdr.w, sw0, sw1, sw2);
            sc_out[0U * 16U + lane] = sw0;
            sc_out[1U * 16U + lane] = sw1;
            sc_out[2U * 16U + lane] = sw2;
        }

        // 2. Repack qs into 4 pairs x 32 lanes uint4 (2048 B) in mma.sync.m16n8k32 B-operand order.
        const uint8_t* sb_r0 = src + (nt * 16ULL + gid) * w_bytes_per_row + sb * 144ULL + 16ULL;
        const uint8_t* sb_r8 = src + (nt * 16ULL + gid + 8ULL) * w_bytes_per_row + sb * 144ULL + 16ULL;
        uint4* qs_out = reinterpret_cast<uint4*>(tile_out + 256U);
        #pragma unroll
        for (uint32_t c = 0U; c < 4U; ++c) {
            const uint8_t* p0 = sb_r0 + c * 32U;
            const uint8_t* p8 = sb_r8 + c * 32U;
            uint4 q;
            q.x = pack_q4k_lane_word(p0, 0U, tid_g);
            q.y = pack_q4k_lane_word(p8, 0U, tid_g);
            q.z = pack_q4k_lane_word(p0, 1U, tid_g);
            q.w = pack_q4k_lane_word(p8, 1U, tid_g);
            qs_out[c * 32U + lane] = q;
        }
    }
}

__device__ __forceinline__ uint32_t extract_q5k_hi8(const uint8_t* qh32, uint32_t bit_idx, uint32_t tid_g) {
    uint32_t lo_off = tid_g * 4U;
    uint32_t hi_off = 16U + lo_off;
    uint32_t bits = 0U;
    #pragma unroll
    for (uint32_t j = 0U; j < 4U; ++j) {
        bits |= ((static_cast<uint32_t>(qh32[lo_off + j]) >> bit_idx) & 1U) << j;
        bits |= ((static_cast<uint32_t>(qh32[hi_off + j]) >> bit_idx) & 1U) << (j + 4U);
    }
    return bits;
}

extern "C" __global__ void quant_repack_ggml_q5_k(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint64_t N, uint64_t K, uint64_t w_bytes_per_row
) {
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t num_nt = N >> 4;
    const uint64_t num_sb = K >> 8;
    const uint64_t total_tiles = num_nt * num_sb;
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;

    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;

    for (uint64_t t = warp_id; t < total_tiles; t += num_warps) {
        uint64_t nt = t / num_sb;
        uint64_t sb = t - nt * num_sb;
        uint8_t* tile_out = dst + t * REPACK_TILE_Q5K_BYTES;

        if (lane < 16U) {
            const uint8_t* row_sb = src + (nt * 16ULL + lane) * w_bytes_per_row + sb * 176ULL;
            uint4 hdr = *reinterpret_cast<const uint4*>(row_sb);
            reinterpret_cast<uint32_t*>(tile_out)[lane] = hdr.x;
            uint32_t* sc_out = reinterpret_cast<uint32_t*>(tile_out + 64U);
            uint32_t sw0, sw1, sw2;
            r_encode_predecoded_scales(hdr.y, hdr.z, hdr.w, sw0, sw1, sw2);
            sc_out[0U * 16U + lane] = sw0;
            sc_out[1U * 16U + lane] = sw1;
            sc_out[2U * 16U + lane] = sw2;
        }

        const uint8_t* sb_r0 = src + (nt * 16ULL + gid) * w_bytes_per_row + sb * 176ULL;
        const uint8_t* sb_r8 = src + (nt * 16ULL + gid + 8ULL) * w_bytes_per_row + sb * 176ULL;
        const uint8_t* qh_r0 = sb_r0 + 16U;
        const uint8_t* qh_r8 = sb_r8 + 16U;
        const uint8_t* qs_r0 = sb_r0 + 48U;
        const uint8_t* qs_r8 = sb_r8 + 48U;
        uint4* qs_out = reinterpret_cast<uint4*>(tile_out + 256U);
        uint32_t* qh_out = reinterpret_cast<uint32_t*>(tile_out + 2304U);
        #pragma unroll
        for (uint32_t c = 0U; c < 4U; ++c) {
            const uint8_t* p0 = qs_r0 + c * 32U;
            const uint8_t* p8 = qs_r8 + c * 32U;
            uint4 q;
            q.x = pack_q4k_lane_word(p0, 0U, tid_g);
            q.y = pack_q4k_lane_word(p8, 0U, tid_g);
            q.z = pack_q4k_lane_word(p0, 1U, tid_g);
            q.w = pack_q4k_lane_word(p8, 1U, tid_g);
            qs_out[c * 32U + lane] = q;

            uint32_t h_x = extract_q5k_hi8(qh_r0, 2U * c, tid_g);
            uint32_t h_y = extract_q5k_hi8(qh_r8, 2U * c, tid_g);
            uint32_t h_z = extract_q5k_hi8(qh_r0, 2U * c + 1U, tid_g);
            uint32_t h_w = extract_q5k_hi8(qh_r8, 2U * c + 1U, tid_g);
            qh_out[c * 32U + lane] = h_x | (h_y << 8) | (h_z << 16) | (h_w << 24);
        }
    }
}

extern "C" __global__ void quant_repack_ggml_q8_0(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint64_t N, uint64_t K, uint64_t w_bytes_per_row
) {
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t num_nt = N >> 4;
    const uint64_t num_sb = K >> 8;
    const uint64_t total_tiles = num_nt * num_sb;
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;

    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;

    for (uint64_t t = warp_id; t < total_tiles; t += num_warps) {
        uint64_t nt = t / num_sb;
        uint64_t sb = t - nt * num_sb;
        uint8_t* tile_out = dst + t * REPACK_TILE_Q80_BYTES;

        uint16_t* d_out = reinterpret_cast<uint16_t*>(tile_out);
        if (lane < 16U) {
            const uint8_t* row_base = src + (nt * 16ULL + lane) * w_bytes_per_row + sb * 8ULL * 34ULL;
            #pragma unroll
            for (uint32_t s = 0U; s < 8U; ++s) {
                d_out[s * 16U + lane] = *reinterpret_cast<const uint16_t*>(row_base + s * 34ULL);
            }
        }

        const uint8_t* r0_base = src + (nt * 16ULL + gid) * w_bytes_per_row + sb * 8ULL * 34ULL;
        const uint8_t* r8_base = src + (nt * 16ULL + gid + 8ULL) * w_bytes_per_row + sb * 8ULL * 34ULL;
        uint4* qs_out = reinterpret_cast<uint4*>(tile_out + 256U);
        #pragma unroll
        for (uint32_t s = 0U; s < 8U; ++s) {
            const uint8_t* p0 = r0_base + s * 34ULL + 2ULL;
            const uint8_t* p8 = r8_base + s * 34ULL + 2ULL;
            auto load_u32_unaligned = [](const uint8_t* p) -> uint32_t {
                return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                       (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
            };
            uint4 q;
            q.x = load_u32_unaligned(p0 + tid_g * 4U);
            q.y = load_u32_unaligned(p0 + 16U + tid_g * 4U);
            q.z = load_u32_unaligned(p8 + tid_g * 4U);
            q.w = load_u32_unaligned(p8 + 16U + tid_g * 4U);
            qs_out[s * 32U + lane] = q;
        }
    }
}

extern "C" __global__ void quant_repack_ggml_q4_0(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint64_t N, uint64_t K, uint64_t w_bytes_per_row
) {
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t num_nt = N >> 4;
    const uint64_t num_sb = K >> 8;
    const uint64_t total_tiles = num_nt * num_sb;
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;

    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;

    for (uint64_t t = warp_id; t < total_tiles; t += num_warps) {
        uint64_t nt = t / num_sb;
        uint64_t sb = t - nt * num_sb;
        uint8_t* tile_out = dst + t * REPACK_TILE_Q40_BYTES;

        uint16_t* d_out = reinterpret_cast<uint16_t*>(tile_out);
        if (lane < 16U) {
            const uint8_t* row_base = src + (nt * 16ULL + lane) * w_bytes_per_row + sb * 8ULL * 18ULL;
            #pragma unroll
            for (uint32_t s = 0U; s < 8U; ++s) {
                d_out[s * 16U + lane] = *reinterpret_cast<const uint16_t*>(row_base + s * 18ULL);
            }
        }

        // In Q4_0, each 18-byte block has 16 bytes qs[0..15]:
        //   elements 0..15  are low nibbles of qs[0..15]
        //   elements 16..31 are high nibbles of qs[0..15]
        // Notice: qs[tid_g*4 .. +3] ALREADY packs {elem[tid_g*4+j] in low nibble, elem[16+tid_g*4+j] in high nibble}!!
        const uint8_t* r0_base = src + (nt * 16ULL + gid) * w_bytes_per_row + sb * 8ULL * 18ULL;
        const uint8_t* r8_base = src + (nt * 16ULL + gid + 8ULL) * w_bytes_per_row + sb * 8ULL * 18ULL;
        uint4* qs_out = reinterpret_cast<uint4*>(tile_out + 256U);
        auto load_u32_unaligned = [](const uint8_t* p) -> uint32_t {
            return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                   (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
        };
        #pragma unroll
        for (uint32_t c = 0U; c < 4U; ++c) {
            uint4 q;
            q.x = load_u32_unaligned(r0_base + (2U * c) * 18ULL + 2ULL + tid_g * 4U);
            q.y = load_u32_unaligned(r8_base + (2U * c) * 18ULL + 2ULL + tid_g * 4U);
            q.z = load_u32_unaligned(r0_base + (2U * c + 1U) * 18ULL + 2ULL + tid_g * 4U);
            q.w = load_u32_unaligned(r8_base + (2U * c + 1U) * 18ULL + 2ULL + tid_g * 4U);
            qs_out[c * 32U + lane] = q;
        }
    }
}

// ============================================================================
// 1b. Inverse GPU Unpack Kernels: Repacked [N/16, K/256, tileBytes] -> Native GGML
//     Guarantees lossless fallback if a repacked shared constant is ever read by a
//     native-only op (e.g., QuantizedGather, QuantizedMatmul=false, or VJP) in another graph.
// ============================================================================

__device__ __forceinline__ void r_reencode_raw_scales(
    uint32_t sw0, uint32_t sw1, uint32_t sw2,
    uint32_t& raw0, uint32_t& raw1, uint32_t& raw2
) {
    uint32_t s0123 = sw0 & 0x3F3F3F3FU;
    uint32_t s4567 = sw1 & 0x3F3F3F3FU;
    uint32_t m0123 = (sw2 & 0x0F0F0F0FU) | ((sw0 >> 2) & 0x30303030U);
    uint32_t m4567 = ((sw2 >> 4) & 0x0F0F0F0FU) | ((sw1 >> 2) & 0x30303030U);
    raw0 = s0123 | ((s4567 & 0x30303030U) << 2);
    raw1 = m0123 | ((m4567 & 0x30303030U) << 2);
    raw2 = (s4567 & 0x0F0F0F0FU) | ((m4567 & 0x0F0F0F0FU) << 4);
}

__device__ __forceinline__ void store_u32_unaligned(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFU);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFU);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFU);
}

extern "C" __global__ void quant_unpack_ggml_q4_k(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint64_t N, uint64_t K, uint64_t w_bytes_per_row
) {
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t num_nt = N >> 4;
    const uint64_t num_sb = K >> 8;
    const uint64_t total_tiles = num_nt * num_sb;
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;

    for (uint64_t t = warp_id; t < total_tiles; t += num_warps) {
        uint64_t nt = t / num_sb;
        uint64_t sb = t - nt * num_sb;
        const uint8_t* tile_in = src + t * REPACK_TILE_Q4K_BYTES;

        if (lane < 16U) {
            uint8_t* row_sb = dst + (nt * 16ULL + lane) * w_bytes_per_row + sb * 144ULL;
            const uint32_t* sc_in = reinterpret_cast<const uint32_t*>(tile_in + 64U);
            uint4 hdr;
            hdr.x = reinterpret_cast<const uint32_t*>(tile_in)[lane];
            r_reencode_raw_scales(sc_in[lane], sc_in[16U + lane], sc_in[32U + lane], hdr.y, hdr.z, hdr.w);
            *reinterpret_cast<uint4*>(row_sb) = hdr;
        }

        uint8_t* sb_r0 = dst + (nt * 16ULL + gid) * w_bytes_per_row + sb * 144ULL + 16ULL;
        uint8_t* sb_r8 = dst + (nt * 16ULL + gid + 8ULL) * w_bytes_per_row + sb * 144ULL + 16ULL;
        const uint4* qs_in = reinterpret_cast<const uint4*>(tile_in + 256U);
        #pragma unroll
        for (uint32_t c = 0U; c < 4U; ++c) {
            uint4 q = qs_in[c * 32U + lane];
            uint32_t lo0 = (q.x & 0x0F0F0F0FU) | ((q.z & 0x0F0F0F0FU) << 4);
            uint32_t hi0 = ((q.x >> 4) & 0x0F0F0F0FU) | (q.z & 0xF0F0F0F0U);
            uint32_t lo8 = (q.y & 0x0F0F0F0FU) | ((q.w & 0x0F0F0F0FU) << 4);
            uint32_t hi8 = ((q.y >> 4) & 0x0F0F0F0FU) | (q.w & 0xF0F0F0F0U);
            *reinterpret_cast<uint32_t*>(sb_r0 + c * 32U + tid_g * 4U) = lo0;
            *reinterpret_cast<uint32_t*>(sb_r0 + c * 32U + 16U + tid_g * 4U) = hi0;
            *reinterpret_cast<uint32_t*>(sb_r8 + c * 32U + tid_g * 4U) = lo8;
            *reinterpret_cast<uint32_t*>(sb_r8 + c * 32U + 16U + tid_g * 4U) = hi8;
        }
    }
}

extern "C" __global__ void quant_unpack_ggml_q5_k(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint64_t N, uint64_t K, uint64_t w_bytes_per_row
) {
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t num_nt = N >> 4;
    const uint64_t num_sb = K >> 8;
    const uint64_t total_tiles = num_nt * num_sb;
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;

    for (uint64_t t = warp_id; t < total_tiles; t += num_warps) {
        uint64_t nt = t / num_sb;
        uint64_t sb = t - nt * num_sb;
        const uint8_t* tile_in = src + t * REPACK_TILE_Q5K_BYTES;

        if (lane < 16U) {
            uint8_t* row_sb = dst + (nt * 16ULL + lane) * w_bytes_per_row + sb * 176ULL;
            const uint32_t* sc_in = reinterpret_cast<const uint32_t*>(tile_in + 64U);
            uint4 hdr;
            hdr.x = reinterpret_cast<const uint32_t*>(tile_in)[lane];
            r_reencode_raw_scales(sc_in[lane], sc_in[16U + lane], sc_in[32U + lane], hdr.y, hdr.z, hdr.w);
            *reinterpret_cast<uint4*>(row_sb) = hdr;
        }

        uint8_t* sb_r0 = dst + (nt * 16ULL + gid) * w_bytes_per_row + sb * 176ULL;
        uint8_t* sb_r8 = dst + (nt * 16ULL + gid + 8ULL) * w_bytes_per_row + sb * 176ULL;
        uint8_t* qh_r0 = sb_r0 + 16U;
        uint8_t* qh_r8 = sb_r8 + 16U;
        uint8_t* qs_r0 = sb_r0 + 48U;
        uint8_t* qs_r8 = sb_r8 + 48U;
        const uint4* qs_in = reinterpret_cast<const uint4*>(tile_in + 256U);
        const uint32_t* qh_in = reinterpret_cast<const uint32_t*>(tile_in + 2304U);

        uint8_t h0_lo[4] = {0, 0, 0, 0}, h0_hi[4] = {0, 0, 0, 0};
        uint8_t h8_lo[4] = {0, 0, 0, 0}, h8_hi[4] = {0, 0, 0, 0};
        #pragma unroll
        for (uint32_t c = 0U; c < 4U; ++c) {
            uint4 q = qs_in[c * 32U + lane];
            uint32_t lo0 = (q.x & 0x0F0F0F0FU) | ((q.z & 0x0F0F0F0FU) << 4);
            uint32_t hi0 = ((q.x >> 4) & 0x0F0F0F0FU) | (q.z & 0xF0F0F0F0U);
            uint32_t lo8 = (q.y & 0x0F0F0F0FU) | ((q.w & 0x0F0F0F0FU) << 4);
            uint32_t hi8 = ((q.y >> 4) & 0x0F0F0F0FU) | (q.w & 0xF0F0F0F0U);
            *reinterpret_cast<uint32_t*>(qs_r0 + c * 32U + tid_g * 4U) = lo0;
            *reinterpret_cast<uint32_t*>(qs_r0 + c * 32U + 16U + tid_g * 4U) = hi0;
            *reinterpret_cast<uint32_t*>(qs_r8 + c * 32U + tid_g * 4U) = lo8;
            *reinterpret_cast<uint32_t*>(qs_r8 + c * 32U + 16U + tid_g * 4U) = hi8;

            uint32_t hw = qh_in[c * 32U + lane];
            uint32_t hx = hw & 0xFFU;
            uint32_t hy = (hw >> 8) & 0xFFU;
            uint32_t hz = (hw >> 16) & 0xFFU;
            uint32_t hww = (hw >> 24) & 0xFFU;
            uint32_t b0 = 2U * c;
            uint32_t b1 = 2U * c + 1U;
            #pragma unroll
            for (uint32_t j = 0U; j < 4U; ++j) {
                h0_lo[j] |= static_cast<uint8_t>((((hx >> j) & 1U) << b0) | (((hz >> j) & 1U) << b1));
                h0_hi[j] |= static_cast<uint8_t>((((hx >> (j + 4U)) & 1U) << b0) | (((hz >> (j + 4U)) & 1U) << b1));
                h8_lo[j] |= static_cast<uint8_t>((((hy >> j) & 1U) << b0) | (((hww >> j) & 1U) << b1));
                h8_hi[j] |= static_cast<uint8_t>((((hy >> (j + 4U)) & 1U) << b0) | (((hww >> (j + 4U)) & 1U) << b1));
            }
        }
        #pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) {
            qh_r0[tid_g * 4U + j] = h0_lo[j];
            qh_r0[16U + tid_g * 4U + j] = h0_hi[j];
            qh_r8[tid_g * 4U + j] = h8_lo[j];
            qh_r8[16U + tid_g * 4U + j] = h8_hi[j];
        }
    }
}

extern "C" __global__ void quant_unpack_ggml_q8_0(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint64_t N, uint64_t K, uint64_t w_bytes_per_row
) {
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t num_nt = N >> 4;
    const uint64_t num_sb = K >> 8;
    const uint64_t total_tiles = num_nt * num_sb;
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;

    for (uint64_t t = warp_id; t < total_tiles; t += num_warps) {
        uint64_t nt = t / num_sb;
        uint64_t sb = t - nt * num_sb;
        const uint8_t* tile_in = src + t * REPACK_TILE_Q80_BYTES;

        const uint16_t* d_in = reinterpret_cast<const uint16_t*>(tile_in);
        if (lane < 16U) {
            uint8_t* row_base = dst + (nt * 16ULL + lane) * w_bytes_per_row + sb * 8ULL * 34ULL;
            #pragma unroll
            for (uint32_t s = 0U; s < 8U; ++s) {
                *reinterpret_cast<uint16_t*>(row_base + s * 34ULL) = d_in[s * 16U + lane];
            }
        }

        uint8_t* r0_base = dst + (nt * 16ULL + gid) * w_bytes_per_row + sb * 8ULL * 34ULL;
        uint8_t* r8_base = dst + (nt * 16ULL + gid + 8ULL) * w_bytes_per_row + sb * 8ULL * 34ULL;
        const uint4* qs_in = reinterpret_cast<const uint4*>(tile_in + 256U);
        #pragma unroll
        for (uint32_t s = 0U; s < 8U; ++s) {
            uint4 q = qs_in[s * 32U + lane];
            uint8_t* p0 = r0_base + s * 34ULL + 2ULL;
            uint8_t* p8 = r8_base + s * 34ULL + 2ULL;
            store_u32_unaligned(p0 + tid_g * 4U, q.x);
            store_u32_unaligned(p0 + 16U + tid_g * 4U, q.y);
            store_u32_unaligned(p8 + tid_g * 4U, q.z);
            store_u32_unaligned(p8 + 16U + tid_g * 4U, q.w);
        }
    }
}

extern "C" __global__ void quant_unpack_ggml_q4_0(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint64_t N, uint64_t K, uint64_t w_bytes_per_row
) {
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t num_nt = N >> 4;
    const uint64_t num_sb = K >> 8;
    const uint64_t total_tiles = num_nt * num_sb;
    const uint64_t num_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;

    for (uint64_t t = warp_id; t < total_tiles; t += num_warps) {
        uint64_t nt = t / num_sb;
        uint64_t sb = t - nt * num_sb;
        const uint8_t* tile_in = src + t * REPACK_TILE_Q40_BYTES;

        const uint16_t* d_in = reinterpret_cast<const uint16_t*>(tile_in);
        if (lane < 16U) {
            uint8_t* row_base = dst + (nt * 16ULL + lane) * w_bytes_per_row + sb * 8ULL * 18ULL;
            #pragma unroll
            for (uint32_t s = 0U; s < 8U; ++s) {
                *reinterpret_cast<uint16_t*>(row_base + s * 18ULL) = d_in[s * 16U + lane];
            }
        }

        uint8_t* r0_base = dst + (nt * 16ULL + gid) * w_bytes_per_row + sb * 8ULL * 18ULL;
        uint8_t* r8_base = dst + (nt * 16ULL + gid + 8ULL) * w_bytes_per_row + sb * 8ULL * 18ULL;
        const uint4* qs_in = reinterpret_cast<const uint4*>(tile_in + 256U);
        #pragma unroll
        for (uint32_t c = 0U; c < 4U; ++c) {
            uint4 q = qs_in[c * 32U + lane];
            store_u32_unaligned(r0_base + (2U * c) * 18ULL + 2ULL + tid_g * 4U, q.x);
            store_u32_unaligned(r8_base + (2U * c) * 18ULL + 2ULL + tid_g * 4U, q.y);
            store_u32_unaligned(r0_base + (2U * c + 1U) * 18ULL + 2ULL + tid_g * 4U, q.z);
            store_u32_unaligned(r8_base + (2U * c + 1U) * 18ULL + 2ULL + tid_g * 4U, q.w);
        }
    }
}

// ============================================================================
// 2. Shared Epilogue & Async Loaders for cp.async-Pipelined Repacked Tensor-Core MMQ
// ============================================================================

template <int BM, int NTHREADS>
__device__ __forceinline__ void r_load_x_qs_async(
    const int8_t* __restrict__ x_qs,
    uint64_t M, uint64_t K,
    uint64_t block_m, uint64_t k_off,
    uint32_t tid,
    uint4* smem_A
) {
    constexpr int TOTAL_VEC = BM * 4; // 64 bytes/row = 4 uint4/row
    #pragma unroll
    for (int i = 0; i < TOTAL_VEC; i += NTHREADS) {
        int idx = i + static_cast<int>(tid);
        if (idx < TOTAL_VEC) {
            uint32_t row = static_cast<uint32_t>(idx >> 2);
            uint32_t col16 = static_cast<uint32_t>(idx & 3);
            uint64_t m_g = block_m + row;
            uint4* dst = smem_A + r_smem_swz(row, col16);
            if (m_g < M) {
                r_cp_async_16(dst, x_qs + m_g * K + k_off + static_cast<uint64_t>(col16) * 16ULL);
            } else {
                *dst = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    }
}

template <uint64_t TILE_BYTES, int BN_TILES, int NTHREADS, bool IsGated = false>
__device__ __forceinline__ void r_load_w_q4_chunk_async(
    const uint8_t* __restrict__ w_repacked,
    uint64_t num_nt, uint64_t num_sb_total,
    uint64_t block_nt, uint64_t sb, uint32_t chunk,
    uint32_t tid,
    uint4* smem_B_q4
) {
    constexpr int TOTAL_VEC = BN_TILES * 32; // 512 bytes/macro-tile = 32 uint4/macro-tile
    constexpr uint32_t HALF_TILES = static_cast<uint32_t>(BN_TILES / 2);
    #pragma unroll
    for (int i = 0; i < TOTAL_VEC; i += NTHREADS) {
        int idx = i + static_cast<int>(tid);
        if (idx < TOTAL_VEC) {
            uint32_t nt_local = static_cast<uint32_t>(idx) >> 5;
            uint32_t lane_local = static_cast<uint32_t>(idx) & 31U;
            uint64_t nt_rel = IsGated ? ((nt_local < HALF_TILES) ? nt_local : (nt_local - HALF_TILES)) : nt_local;
            uint64_t nt_off = (IsGated && nt_local >= HALF_TILES) ? num_nt : 0ULL;
            uint64_t nt_g = block_nt + nt_rel;
            if (nt_g < num_nt) {
                const uint8_t* tb = w_repacked + ((nt_off + nt_g) * num_sb_total + sb) * TILE_BYTES;
                r_cp_async_16(&smem_B_q4[idx], tb + 256ULL + static_cast<uint64_t>(chunk * 32U + lane_local) * 16ULL);
            } else {
                smem_B_q4[idx] = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    }
}

template <int BN_TILES, int NTHREADS, bool IsGated = false>
__device__ __forceinline__ void r_load_w_q5h_chunk_async(
    const uint8_t* __restrict__ w_repacked,
    uint64_t num_nt, uint64_t num_sb_total,
    uint64_t block_nt, uint64_t sb, uint32_t chunk,
    uint32_t tid,
    uint4* smem_B_qh
) {
    constexpr int TOTAL_VEC = BN_TILES * 8; // 128 bytes/macro-tile = 8 uint4/macro-tile
    constexpr uint32_t HALF_TILES = static_cast<uint32_t>(BN_TILES / 2);
    #pragma unroll
    for (int i = 0; i < TOTAL_VEC; i += NTHREADS) {
        int idx = i + static_cast<int>(tid);
        if (idx < TOTAL_VEC) {
            uint32_t nt_local = static_cast<uint32_t>(idx) >> 3;
            uint32_t v_local = static_cast<uint32_t>(idx) & 7U;
            uint64_t nt_rel = IsGated ? ((nt_local < HALF_TILES) ? nt_local : (nt_local - HALF_TILES)) : nt_local;
            uint64_t nt_off = (IsGated && nt_local >= HALF_TILES) ? num_nt : 0ULL;
            uint64_t nt_g = block_nt + nt_rel;
            if (nt_g < num_nt) {
                const uint8_t* tb = w_repacked + ((nt_off + nt_g) * num_sb_total + sb) * REPACK_TILE_Q5K_BYTES;
                r_cp_async_16(&smem_B_qh[idx], tb + 2304ULL + static_cast<uint64_t>(chunk * 8U + v_local) * 16ULL);
            } else {
                smem_B_qh[idx] = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    }
}

template <int BN_TILES, int NTHREADS, bool IsGated = false>
__device__ __forceinline__ void r_load_w_q8_chunk_async(
    const uint8_t* __restrict__ w_repacked,
    uint64_t num_nt, uint64_t num_sb_total,
    uint64_t block_nt, uint64_t sb, uint32_t chunk,
    uint32_t tid,
    uint4* smem_B_q8
) {
    constexpr int TOTAL_VEC = BN_TILES * 64; // 1024 bytes/macro-tile (2 k=32 steps) = 64 uint4/macro-tile
    constexpr uint32_t HALF_TILES = static_cast<uint32_t>(BN_TILES / 2);
    #pragma unroll
    for (int i = 0; i < TOTAL_VEC; i += NTHREADS) {
        int idx = i + static_cast<int>(tid);
        if (idx < TOTAL_VEC) {
            uint32_t nt_local = static_cast<uint32_t>(idx) >> 6;
            uint32_t v_local = static_cast<uint32_t>(idx) & 63U;
            uint64_t nt_rel = IsGated ? ((nt_local < HALF_TILES) ? nt_local : (nt_local - HALF_TILES)) : nt_local;
            uint64_t nt_off = (IsGated && nt_local >= HALF_TILES) ? num_nt : 0ULL;
            uint64_t nt_g = block_nt + nt_rel;
            if (nt_g < num_nt) {
                const uint8_t* tb = w_repacked + ((nt_off + nt_g) * num_sb_total + sb) * REPACK_TILE_Q80_BYTES;
                r_cp_async_16(&smem_B_q8[idx], tb + 256ULL + static_cast<uint64_t>(chunk * 64U + v_local) * 16ULL);
            } else {
                smem_B_q8[idx] = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    }
}

template <uint64_t TILE_BYTES, int BN_TILES, int NTHREADS, bool IsGated = false>
__device__ __forceinline__ void r_load_w_hdr_async(
    const uint8_t* __restrict__ w_repacked,
    uint64_t num_nt, uint64_t num_sb_total,
    uint64_t block_nt, uint64_t sb,
    uint32_t tid,
    uint4* smem_B_hdr
) {
    // All 4 repacked formats place their 256-byte metadata header (16 uint4s) at offset 0 of every tile.
    constexpr int TOTAL_VEC = BN_TILES * 16;
    constexpr uint32_t HALF_TILES = static_cast<uint32_t>(BN_TILES / 2);
    #pragma unroll
    for (int i = 0; i < TOTAL_VEC; i += NTHREADS) {
        int idx = i + static_cast<int>(tid);
        if (idx < TOTAL_VEC) {
            uint32_t nt_local = static_cast<uint32_t>(idx) >> 4;
            uint32_t v_local = static_cast<uint32_t>(idx) & 15U;
            uint64_t nt_rel = IsGated ? ((nt_local < HALF_TILES) ? nt_local : (nt_local - HALF_TILES)) : nt_local;
            uint64_t nt_off = (IsGated && nt_local >= HALF_TILES) ? num_nt : 0ULL;
            uint64_t nt_g = block_nt + nt_rel;
            if (nt_g < num_nt) {
                const uint8_t* tb = w_repacked + ((nt_off + nt_g) * num_sb_total + sb) * TILE_BYTES;
                r_cp_async_16(&smem_B_hdr[idx], tb + static_cast<uint64_t>(v_local) * 16ULL);
            } else {
                smem_B_hdr[idx] = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    }
}

template <int BM, int NTHREADS>
__device__ __forceinline__ void r_load_x_sb_meta_async(
    const float* __restrict__ x_d,
    const uint4* __restrict__ x_bsums,
    uint64_t M, uint64_t num_sb_total,
    uint64_t block_m, uint64_t sb,
    uint32_t tid,
    float* smem_A_d,
    uint4* smem_A_bsums
) {
    #pragma unroll
    for (int i = 0; i < BM; i += NTHREADS) {
        int r = i + static_cast<int>(tid);
        if (r < BM) {
            uint64_t m_g = block_m + static_cast<uint64_t>(r);
            if (m_g < M) {
                smem_A_d[r] = x_d[m_g * num_sb_total + sb];
                r_cp_async_16(&smem_A_bsums[r], &x_bsums[m_g * num_sb_total + sb]);
            } else {
                smem_A_d[r] = 0.0f;
                smem_A_bsums[r] = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    }
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int WM, int WN>
__device__ __forceinline__ void r_store_epilogue(
    float (&acc)[WM][WN][4],
    float* smem_ep, // aliases smem_A: has BM * 32 floats (= 2 * BM * 64 bytes)
    const uint8_t* __restrict__ bias,
    uint8_t* __restrict__ out,
    uint64_t M, uint64_t N,
    uint64_t block_m, uint64_t block_n,
    uint32_t warp_m_base, uint32_t warp_n_base,
    uint32_t gid, uint32_t tid_g,
    uint32_t tid,
    uint32_t out_dt, uint32_t bias_dt, uint32_t has_bias, uint32_t act_type
) {
    // Stage through smem_A in 32-column strips (BM * 32 floats = exact size of smem_A):
    // gives 100%-coalesced global stores AND releases acc registers before bias/activation math.
    constexpr int NTHREADS = WARPS_M * WARPS_N * 32;
    constexpr int NUM_STRIPS = BN / 32;
    #pragma unroll
    for (int strip = 0; strip < NUM_STRIPS; ++strip) {
        const uint32_t strip_c0 = static_cast<uint32_t>(strip * 32);
        __syncthreads();
        if (warp_n_base >= strip_c0 && warp_n_base < strip_c0 + 32U) {
            const uint32_t local_n_base = warp_n_base - strip_c0;
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                uint32_t sm_r0 = warp_m_base + static_cast<uint32_t>(mi * 16U + gid);
                uint32_t sm_r1 = sm_r0 + 8U;
                #pragma unroll
                for (int ni = 0; ni < WN; ++ni) {
                    uint32_t sm_c0 = local_n_base + static_cast<uint32_t>(ni * 8U + tid_g * 2U);
                    if (sm_c0 < 32U) {
                        smem_ep[sm_r0 * 32U + sm_c0]      = acc[mi][ni][0];
                        smem_ep[sm_r0 * 32U + sm_c0 + 1U] = acc[mi][ni][1];
                        smem_ep[sm_r1 * 32U + sm_c0]      = acc[mi][ni][2];
                        smem_ep[sm_r1 * 32U + sm_c0 + 1U] = acc[mi][ni][3];
                    }
                }
            }
        }
        __syncthreads();
        constexpr int STRIP_ELEMS = BM * 32;
        for (int idx = static_cast<int>(tid); idx < STRIP_ELEMS; idx += NTHREADS) {
            uint32_t r = static_cast<uint32_t>(idx) >> 5;
            uint32_t c = static_cast<uint32_t>(idx) & 31U;
            uint64_t m_g = block_m + r;
            uint64_t n_g = block_n + strip_c0 + c;
            if (m_g < M && n_g < N) {
                float v = smem_ep[idx];
                if (has_bias) {
                    v += r_load_any_f32(bias, n_g, bias_dt);
                }
                if (act_type != RACT_NONE) {
                    v = r_apply_act(v, act_type);
                }
                r_store_f32(out, m_g * N + n_g, out_dt, v);
            }
        }
    }
}

// Fused gated epilogue: first half of N-warps hold gate[BM, BN/2], second half hold up[BM, BN/2].
// Stages 16 columns at a time (BM*16 gate + BM*16 up = BM*32 floats = exact size of smem_A),
// computes act(gate) * up in full FP32 precision, and writes directly to out[M, halfDim]
// with zero mergedBuf allocation and zero fused_glu_act kernel launch.
template <int BM, int BN, int WARPS_M, int WARPS_N, int WM, int WN>
__device__ __forceinline__ void r_store_gated_epilogue(
    float (&acc)[WM][WN][4],
    float* smem_ep, // aliases smem_A: BM * 32 floats
    uint8_t* __restrict__ out,
    uint64_t M, uint64_t half_dim,
    uint64_t block_m, uint64_t block_n_out,
    uint32_t warp_m_base, uint32_t warp_n_base,
    uint32_t gid, uint32_t tid_g,
    uint32_t tid,
    uint32_t out_dt, uint32_t act_type
) {
    constexpr int NTHREADS = WARPS_M * WARPS_N * 32;
    constexpr uint32_t BN_OUT = static_cast<uint32_t>(BN / 2);
    constexpr int NUM_STRIPS = (BN / 2) / 16;
    constexpr int STRIP_ELEMS = BM * 16;
    float* smem_gate = smem_ep;
    float* smem_up = smem_ep + STRIP_ELEMS;

    const bool is_up = (warp_n_base >= BN_OUT);
    const uint32_t warp_n_out = is_up ? (warp_n_base - BN_OUT) : warp_n_base;
    float* my_smem = is_up ? smem_up : smem_gate;

    #pragma unroll
    for (int strip = 0; strip < NUM_STRIPS; ++strip) {
        const uint32_t strip_c0 = static_cast<uint32_t>(strip * 16);
        __syncthreads();
        if (warp_n_out <= strip_c0 && warp_n_out + static_cast<uint32_t>(WN * 8) > strip_c0) {
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                uint32_t sm_r0 = warp_m_base + static_cast<uint32_t>(mi * 16U + gid);
                uint32_t sm_r1 = sm_r0 + 8U;
                #pragma unroll
                for (int ni = 0; ni < WN; ++ni) {
                    uint32_t col = warp_n_out + static_cast<uint32_t>(ni * 8U + tid_g * 2U);
                    if (col >= strip_c0 && col < strip_c0 + 16U) {
                        uint32_t lc = col - strip_c0;
                        my_smem[sm_r0 * 16U + lc]      = acc[mi][ni][0];
                        my_smem[sm_r0 * 16U + lc + 1U] = acc[mi][ni][1];
                        my_smem[sm_r1 * 16U + lc]      = acc[mi][ni][2];
                        my_smem[sm_r1 * 16U + lc + 1U] = acc[mi][ni][3];
                    }
                }
            }
        }
        __syncthreads();
        for (int idx = static_cast<int>(tid); idx < STRIP_ELEMS; idx += NTHREADS) {
            uint32_t r = static_cast<uint32_t>(idx) >> 4;
            uint32_t c = static_cast<uint32_t>(idx) & 15U;
            uint64_t m_g = block_m + r;
            uint64_t n_g = block_n_out + strip_c0 + c;
            if (m_g < M && n_g < half_dim) {
                float g = smem_gate[idx];
                float u = smem_up[idx];
                r_store_f32(out, m_g * half_dim + n_g, out_dt, r_apply_act(g, act_type) * u);
            }
        }
    }
}

// ============================================================================
// 3. cp.async-Pipelined Repacked Q4_K / Q5_K Tensor-Core MMQ (Q8_K Accumulation)
//    - Loads compressed repacked 4-bit weights + pre-decoded scale headers via
//      100%-coalesced hardware cp.async.cg.16 directly into compact SMEM (half the
//      size of expanded int8 smem_B, ZERO register unpack on load, ZERO ldmatrix on B).
//    - Enables BM=128 x BN=128 ("xl", 16 warps, 33 KiB SMEM) with 4x X & 4x W reuse.
// ============================================================================

template <bool IsQ5K, int WM, int WN, int NT_PER_WARP>
__device__ __forceinline__ void r_mma_q4k_q5k_chunk(
    const uint4* smem_A_cur,
    const uint4* smem_B_q4_cur,
    const uint4* smem_B_qh_cur,
    const uint4* smem_B_hdr_cur,
    uint32_t chunk,
    uint32_t warp_m_base,
    uint32_t warp_nt_base,
    uint32_t lane,
    uint32_t tid_g,
    int32_t (&acc_i32)[WM][WN][4]
) {
    const uint32_t sc_word_row = (chunk >> 1) * 16U;
    const uint32_t sc_base_shift = (chunk & 1U) * 16U;

    #pragma unroll 1
    for (uint32_t kh = 0U; kh < 2U; ++kh) {
        const uint32_t sc_shift = sc_base_shift + kh * 8U;
        uint32_t a_regs[WM][4];
        #pragma unroll
        for (int mi = 0; mi < WM; ++mi) {
            uint32_t row_a = warp_m_base + mi * 16U + (lane & 15U);
            uint32_t col16_a = kh * 2U + ((lane >> 4) & 1U);
            r_ldmatrix_x4(a_regs[mi][0], a_regs[mi][1], a_regs[mi][2], a_regs[mi][3], &smem_A_cur[r_smem_swz(row_a, col16_a)]);
        }

        #pragma unroll
        for (int nt_i = 0; nt_i < NT_PER_WARP; ++nt_i) {
            uint32_t nt_local = warp_nt_base + static_cast<uint32_t>(nt_i);
            const uint8_t* hdr = reinterpret_cast<const uint8_t*>(&smem_B_hdr_cur[nt_local * 16U]);
            const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(hdr + 64U) + sc_word_row;
            uint2 q2 = reinterpret_cast<const uint2*>(&smem_B_q4_cur[nt_local * 32U + lane])[kh];
            uint32_t qh = 0U;
            if constexpr (IsQ5K) {
                const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(&smem_B_qh_cur[nt_local * 8U]);
                qh = qh16[lane * 2U + kh];
            }
            uint32_t c0 = tid_g * 2U;

            {
                int32_t s0 = static_cast<int32_t>((sc_p[c0] >> sc_shift) & 0x3FU);
                int32_t s1 = static_cast<int32_t>((sc_p[c0 + 1U] >> sc_shift) & 0x3FU);
                uint32_t b0 = q2.x & 0x0F0F0F0FU;
                uint32_t b1 = (q2.x >> 4) & 0x0F0F0F0FU;
                if constexpr (IsQ5K) {
                    b0 |= r_expand_q5_hi4(qh & 0xFU);
                    b1 |= r_expand_q5_hi4((qh >> 4) & 0xFU);
                }
                int ni0 = nt_i * 2;
                #pragma unroll
                for (int mi = 0; mi < WM; ++mi) {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    r_mma_m16n8k32_s8(d0, d1, d2, d3, a_regs[mi][0], a_regs[mi][1], a_regs[mi][2], a_regs[mi][3], b0, b1);
                    acc_i32[mi][ni0][0] += d0 * s0;
                    acc_i32[mi][ni0][1] += d1 * s1;
                    acc_i32[mi][ni0][2] += d2 * s0;
                    acc_i32[mi][ni0][3] += d3 * s1;
                }
            }
            {
                int32_t s0 = static_cast<int32_t>((sc_p[8U + c0] >> sc_shift) & 0x3FU);
                int32_t s1 = static_cast<int32_t>((sc_p[9U + c0] >> sc_shift) & 0x3FU);
                uint32_t b0 = q2.y & 0x0F0F0F0FU;
                uint32_t b1 = (q2.y >> 4) & 0x0F0F0F0FU;
                if constexpr (IsQ5K) {
                    b0 |= r_expand_q5_hi4((qh >> 8) & 0xFU);
                    b1 |= r_expand_q5_hi4((qh >> 12) & 0xFU);
                }
                int ni1 = nt_i * 2 + 1;
                #pragma unroll
                for (int mi = 0; mi < WM; ++mi) {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    r_mma_m16n8k32_s8(d0, d1, d2, d3, a_regs[mi][0], a_regs[mi][1], a_regs[mi][2], a_regs[mi][3], b0, b1);
                    acc_i32[mi][ni1][0] += d0 * s0;
                    acc_i32[mi][ni1][1] += d1 * s1;
                    acc_i32[mi][ni1][2] += d2 * s0;
                    acc_i32[mi][ni1][3] += d3 * s1;
                }
            }
        }
    }
}

template <bool IsQ5K, int BM, int BN, int WARPS_M, int WARPS_N, bool IsGated = false>
__device__ void mmq_repacked_q4k_q5k_impl(
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_d,
    const uint4* __restrict__ x_bsums,
    const uint8_t* __restrict__ w_repacked,
    const uint8_t* __restrict__ bias,
    uint8_t* __restrict__ out,
    RepackMMQSpec spec
) {
    constexpr int NTHREADS = WARPS_M * WARPS_N * 32;
    constexpr int WM = (BM / WARPS_M) / 16;
    constexpr int WN = (BN / WARPS_N) / 8;
    constexpr int BN_TILES = BN / 16;
    constexpr int BN_OUT = IsGated ? (BN / 2) : BN;
    constexpr int NT_PER_WARP = WN / 2;
    constexpr uint64_t TILE_BYTES = IsQ5K ? REPACK_TILE_Q5K_BYTES : REPACK_TILE_Q4K_BYTES;

    uint32_t tile_m, tile_n;
    r_swizzle_cta(blockIdx.x, spec.grid_m, spec.grid_n, tile_m, tile_n);
    const uint64_t block_m = static_cast<uint64_t>(tile_m) * BM;
    const uint64_t block_n = static_cast<uint64_t>(tile_n) * BN_OUT;
    const uint64_t block_nt = block_n >> 4;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint32_t warp_m = warp_id / WARPS_N;
    const uint32_t warp_n = warp_id % WARPS_N;
    const uint32_t warp_m_base = warp_m * (BM / WARPS_M);
    const uint32_t warp_n_base = warp_n * (BN / WARPS_N);
    const uint32_t warp_nt_base = warp_n_base >> 4;

    __shared__ uint4 smem_A[2][BM * 4];
    __shared__ uint4 smem_B_q4[2][BN_TILES * 32];
    __shared__ uint4 smem_B_qh[2][IsQ5K ? (BN_TILES * 8) : 1];
    __shared__ uint4 smem_B_hdr[2][BN_TILES * 16];
    __shared__ float smem_A_d[2][BM];
    __shared__ uint4 smem_A_bsums[2][BM];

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

    const uint64_t num_sb_total = spec.K >> 8;
    const uint64_t num_nt = spec.N >> 4;
    uint64_t sb_start = 0ULL;
    uint64_t sb_end = num_sb_total;
    if (gridDim.y > 1U) {
        sb_start = (static_cast<uint64_t>(blockIdx.y) * num_sb_total) / static_cast<uint64_t>(gridDim.y);
        sb_end = (static_cast<uint64_t>(blockIdx.y + 1U) * num_sb_total) / static_cast<uint64_t>(gridDim.y);
    }

    if (sb_start < sb_end) {
        int stage = 0;
        int sb_stage = 0;
        r_load_x_qs_async<BM, NTHREADS>(x_qs, spec.M, spec.K, block_m, sb_start << 8, tid, smem_A[0]);
        r_load_w_q4_chunk_async<TILE_BYTES, BN_TILES, NTHREADS, IsGated>(w_repacked, num_nt, num_sb_total, block_nt, sb_start, 0U, tid, smem_B_q4[0]);
        if constexpr (IsQ5K) {
            r_load_w_q5h_chunk_async<BN_TILES, NTHREADS, IsGated>(w_repacked, num_nt, num_sb_total, block_nt, sb_start, 0U, tid, smem_B_qh[0]);
        }
        r_load_w_hdr_async<TILE_BYTES, BN_TILES, NTHREADS, IsGated>(w_repacked, num_nt, num_sb_total, block_nt, sb_start, tid, smem_B_hdr[0]);
        r_load_x_sb_meta_async<BM, NTHREADS>(x_d, x_bsums, spec.M, num_sb_total, block_m, sb_start, tid, smem_A_d[0], smem_A_bsums[0]);
        r_cp_async_commit();
        r_cp_async_wait_all();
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

            // Chunks 0, 1, 2: overlap cp.async of X[chunk+1] + W[chunk+1] with SMEM-only INT32 MMA.
            #pragma unroll 1
            for (uint32_t chunk = 0U; chunk < 3U; ++chunk) {
                const int next_stage = stage ^ 1;
                r_load_x_qs_async<BM, NTHREADS>(x_qs, spec.M, spec.K, block_m, (sb << 8) + static_cast<uint64_t>(chunk + 1U) * 64ULL, tid, smem_A[next_stage]);
                r_load_w_q4_chunk_async<TILE_BYTES, BN_TILES, NTHREADS, IsGated>(w_repacked, num_nt, num_sb_total, block_nt, sb, chunk + 1U, tid, smem_B_q4[next_stage]);
                if constexpr (IsQ5K) {
                    r_load_w_q5h_chunk_async<BN_TILES, NTHREADS, IsGated>(w_repacked, num_nt, num_sb_total, block_nt, sb, chunk + 1U, tid, smem_B_qh[next_stage]);
                }
                r_cp_async_commit();
                r_mma_q4k_q5k_chunk<IsQ5K, WM, WN, NT_PER_WARP>(
                    smem_A[stage], smem_B_q4[stage], smem_B_qh[stage], smem_B_hdr[sb_stage],
                    chunk, warp_m_base, warp_nt_base, lane, tid_g, acc_i32);
                r_cp_async_wait_all();
                __syncthreads();
                stage = next_stage;
            }

            // Chunk 3: overlap cp.async of next superblock's X[0] + W[0] + headers with chunk 3 MMA + FP32 fold.
            const int next_stage = stage ^ 1;
            const int next_sb_stage = sb_stage ^ 1;
            const uint64_t next_sb = sb + 1ULL;
            if (next_sb < sb_end) {
                r_load_x_qs_async<BM, NTHREADS>(x_qs, spec.M, spec.K, block_m, next_sb << 8, tid, smem_A[next_stage]);
                r_load_w_q4_chunk_async<TILE_BYTES, BN_TILES, NTHREADS, IsGated>(w_repacked, num_nt, num_sb_total, block_nt, next_sb, 0U, tid, smem_B_q4[next_stage]);
                if constexpr (IsQ5K) {
                    r_load_w_q5h_chunk_async<BN_TILES, NTHREADS, IsGated>(w_repacked, num_nt, num_sb_total, block_nt, next_sb, 0U, tid, smem_B_qh[next_stage]);
                }
                r_load_w_hdr_async<TILE_BYTES, BN_TILES, NTHREADS, IsGated>(w_repacked, num_nt, num_sb_total, block_nt, next_sb, tid, smem_B_hdr[next_sb_stage]);
                r_load_x_sb_meta_async<BM, NTHREADS>(x_d, x_bsums, spec.M, num_sb_total, block_m, next_sb, tid, smem_A_d[next_sb_stage], smem_A_bsums[next_sb_stage]);
                r_cp_async_commit();
            }

            r_mma_q4k_q5k_chunk<IsQ5K, WM, WN, NT_PER_WARP>(
                smem_A[stage], smem_B_q4[stage], smem_B_qh[stage], smem_B_hdr[sb_stage],
                3U, warp_m_base, warp_nt_base, lane, tid_g, acc_i32);

            // Once-per-256 superblock FP32 fold + hardware __dp2a min term (all from SMEM!).
            #pragma unroll
            for (int nt_i = 0; nt_i < NT_PER_WARP; ++nt_i) {
                uint32_t nt_local = warp_nt_base + static_cast<uint32_t>(nt_i);
                const uint8_t* hdr = reinterpret_cast<const uint8_t*>(&smem_B_hdr[sb_stage][nt_local * 16U]);
                const uint32_t* dm_p = reinterpret_cast<const uint32_t*>(hdr);
                const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(hdr + 64U);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int ni = nt_i * 2 + sub;
                    uint32_t c0 = static_cast<uint32_t>(sub * 8U) + tid_g * 2U;
                    uint32_t c1 = c0 + 1U;
                    uint32_t dm0 = dm_p[c0];
                    uint32_t dm1 = dm_p[c1];
                    float d_c0 = f16_to_f32(static_cast<uint16_t>(dm0 & 0xFFFFU));
                    float m_c0 = -f16_to_f32(static_cast<uint16_t>(dm0 >> 16));
                    float d_c1 = f16_to_f32(static_cast<uint16_t>(dm1 & 0xFFFFU));
                    float m_c1 = -f16_to_f32(static_cast<uint16_t>(dm1 >> 16));
                    uint32_t mn0_lo, mn0_hi, mn1_lo, mn1_hi;
                    r_decode_predecoded_mins(sc_p[c0], sc_p[16U + c0], sc_p[32U + c0], mn0_lo, mn0_hi);
                    r_decode_predecoded_mins(sc_p[c1], sc_p[16U + c1], sc_p[32U + c1], mn1_lo, mn1_hi);
                    #pragma unroll
                    for (int mi = 0; mi < WM; ++mi) {
                        uint32_t r0 = warp_m_base + mi * 16U + gid;
                        uint32_t r1 = r0 + 8U;
                        float xd0 = smem_A_d[sb_stage][r0];
                        float xd1 = smem_A_d[sb_stage][r1];
                        uint4 bs0 = smem_A_bsums[sb_stage][r0];
                        uint4 bs1 = smem_A_bsums[sb_stage][r1];
                        int32_t min00 = r_dp2a_8x(bs0, mn0_lo, mn0_hi);
                        int32_t min01 = r_dp2a_8x(bs0, mn1_lo, mn1_hi);
                        int32_t min10 = r_dp2a_8x(bs1, mn0_lo, mn0_hi);
                        int32_t min11 = r_dp2a_8x(bs1, mn1_lo, mn1_hi);
                        acc[mi][ni][0] = fmaf(xd0, fmaf(d_c0, __int2float_rn(acc_i32[mi][ni][0]), m_c0 * __int2float_rn(min00)), acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(xd0, fmaf(d_c1, __int2float_rn(acc_i32[mi][ni][1]), m_c1 * __int2float_rn(min01)), acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(xd1, fmaf(d_c0, __int2float_rn(acc_i32[mi][ni][2]), m_c0 * __int2float_rn(min10)), acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(xd1, fmaf(d_c1, __int2float_rn(acc_i32[mi][ni][3]), m_c1 * __int2float_rn(min11)), acc[mi][ni][3]);
                    }
                }
            }

            if (next_sb < sb_end) {
                r_cp_async_wait_all();
                __syncthreads();
                stage = next_stage;
                sb_stage = next_sb_stage;
            }
        }
    }

    if constexpr (IsGated) {
        r_store_gated_epilogue<BM, BN, WARPS_M, WARPS_N, WM, WN>(
            acc, reinterpret_cast<float*>(&smem_A[0][0]),
            out, spec.M, spec.N, block_m, block_n,
            warp_m_base, warp_n_base, gid, tid_g, tid,
            spec.out_dt, spec.act_type);
    } else {
        const bool is_splitk = (gridDim.y > 1U);
        uint8_t* ep_out = is_splitk ? (out + static_cast<uint64_t>(blockIdx.y) * spec.M * spec.N * sizeof(float)) : out;
        r_store_epilogue<BM, BN, WARPS_M, WARPS_N, WM, WN>(
            acc, reinterpret_cast<float*>(&smem_A[0][0]),
            is_splitk ? nullptr : bias, ep_out, spec.M, spec.N, block_m, block_n,
            warp_m_base, warp_n_base, gid, tid_g, tid,
            is_splitk ? RQDT_FLOAT32 : spec.out_dt,
            is_splitk ? RQDT_FLOAT32 : spec.bias_dt,
            is_splitk ? 0U : spec.has_bias,
            is_splitk ? RACT_NONE : spec.act_type);
    }
}

// ============================================================================
// 4. cp.async-Pipelined Repacked Q8_0 / Q4_0 Tensor-Core MMQ (SoA Q8_1 Activations)
// ============================================================================

template <bool IsQ80, int BM, int BN, int WARPS_M, int WARPS_N, bool IsGated = false>
__device__ void mmq_repacked_q80_q40_impl(
    const int8_t* __restrict__ x_qs,
    const RepackXQ8Meta* __restrict__ x_meta,
    const uint8_t* __restrict__ w_repacked,
    const uint8_t* __restrict__ bias,
    uint8_t* __restrict__ out,
    RepackMMQSpec spec
) {
    constexpr int NTHREADS = WARPS_M * WARPS_N * 32;
    constexpr int WM = (BM / WARPS_M) / 16;
    constexpr int WN = (BN / WARPS_N) / 8;
    constexpr int BN_TILES = BN / 16;
    constexpr int BN_OUT = IsGated ? (BN / 2) : BN;
    constexpr int NT_PER_WARP = WN / 2;
    constexpr uint64_t TILE_BYTES = IsQ80 ? REPACK_TILE_Q80_BYTES : REPACK_TILE_Q40_BYTES;

    uint32_t tile_m, tile_n;
    r_swizzle_cta(blockIdx.x, spec.grid_m, spec.grid_n, tile_m, tile_n);
    const uint64_t block_m = static_cast<uint64_t>(tile_m) * BM;
    const uint64_t block_n = static_cast<uint64_t>(tile_n) * BN_OUT;
    const uint64_t block_nt = block_n >> 4;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint32_t warp_m = warp_id / WARPS_N;
    const uint32_t warp_n = warp_id % WARPS_N;
    const uint32_t warp_m_base = warp_m * (BM / WARPS_M);
    const uint32_t warp_n_base = warp_n * (BN / WARPS_N);
    const uint32_t warp_nt_base = warp_n_base >> 4;

    __shared__ uint4 smem_A[2][BM * 4];
    __shared__ uint4 smem_B_qs[2][IsQ80 ? (BN_TILES * 64) : (BN_TILES * 32)];
    __shared__ uint4 smem_B_hdr[2][BN_TILES * 16]; // d[8][16] = 256 B/macro-tile
    __shared__ float smem_A_d[2][BM * 2];          // 2 k=32 blocks per 64-K chunk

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

    const uint64_t num_sb_total = spec.K >> 8;
    const uint64_t num_k32 = spec.K >> 5;
    const uint64_t num_nt = spec.N >> 4;
    uint64_t sb_start = 0ULL;
    uint64_t sb_end = num_sb_total;
    if (gridDim.y > 1U) {
        sb_start = (static_cast<uint64_t>(blockIdx.y) * num_sb_total) / static_cast<uint64_t>(gridDim.y);
        sb_end = (static_cast<uint64_t>(blockIdx.y + 1U) * num_sb_total) / static_cast<uint64_t>(gridDim.y);
    }

    auto load_chunk_x_d = [&](uint64_t k32_base, int stg) {
        #pragma unroll
        for (int i = 0; i < BM * 2; i += NTHREADS) {
            int idx = i + static_cast<int>(tid);
            if (idx < BM * 2) {
                uint32_t row = static_cast<uint32_t>(idx >> 1);
                uint32_t sub = static_cast<uint32_t>(idx & 1);
                uint64_t m_g = block_m + row;
                smem_A_d[stg][idx] = (m_g < spec.M) ? x_meta[m_g * num_k32 + k32_base + sub].d : 0.0f;
            }
        }
    };

    if (sb_start < sb_end) {
        int stage = 0;
        int sb_stage = 0;
        r_load_x_qs_async<BM, NTHREADS>(x_qs, spec.M, spec.K, block_m, sb_start << 8, tid, smem_A[0]);
        if constexpr (IsQ80) {
            r_load_w_q8_chunk_async<BN_TILES, NTHREADS, IsGated>(w_repacked, num_nt, num_sb_total, block_nt, sb_start, 0U, tid, smem_B_qs[0]);
        } else {
            r_load_w_q4_chunk_async<TILE_BYTES, BN_TILES, NTHREADS, IsGated>(w_repacked, num_nt, num_sb_total, block_nt, sb_start, 0U, tid, smem_B_qs[0]);
        }
        r_load_w_hdr_async<TILE_BYTES, BN_TILES, NTHREADS, IsGated>(w_repacked, num_nt, num_sb_total, block_nt, sb_start, tid, smem_B_hdr[0]);
        r_cp_async_commit();
        load_chunk_x_d(sb_start << 3, 0);
        r_cp_async_wait_all();
        __syncthreads();

        for (uint64_t sb = sb_start; sb < sb_end; ++sb) {
            #pragma unroll 1
            for (uint32_t chunk = 0U; chunk < 4U; ++chunk) {
                const int next_stage = stage ^ 1;
                const int next_sb_stage = sb_stage ^ 1;
                const bool has_next_chunk = (chunk < 3U);
                const bool has_next_sb = (!has_next_chunk && (sb + 1ULL < sb_end));
                if (has_next_chunk) {
                    r_load_x_qs_async<BM, NTHREADS>(x_qs, spec.M, spec.K, block_m, (sb << 8) + static_cast<uint64_t>(chunk + 1U) * 64ULL, tid, smem_A[next_stage]);
                    if constexpr (IsQ80) {
                        r_load_w_q8_chunk_async<BN_TILES, NTHREADS, IsGated>(w_repacked, num_nt, num_sb_total, block_nt, sb, chunk + 1U, tid, smem_B_qs[next_stage]);
                    } else {
                        r_load_w_q4_chunk_async<TILE_BYTES, BN_TILES, NTHREADS, IsGated>(w_repacked, num_nt, num_sb_total, block_nt, sb, chunk + 1U, tid, smem_B_qs[next_stage]);
                    }
                    r_cp_async_commit();
                    load_chunk_x_d((sb << 3) + (chunk + 1U) * 2U, next_stage);
                } else if (has_next_sb) {
                    r_load_x_qs_async<BM, NTHREADS>(x_qs, spec.M, spec.K, block_m, (sb + 1ULL) << 8, tid, smem_A[next_stage]);
                    if constexpr (IsQ80) {
                        r_load_w_q8_chunk_async<BN_TILES, NTHREADS, IsGated>(w_repacked, num_nt, num_sb_total, block_nt, sb + 1ULL, 0U, tid, smem_B_qs[next_stage]);
                    } else {
                        r_load_w_q4_chunk_async<TILE_BYTES, BN_TILES, NTHREADS, IsGated>(w_repacked, num_nt, num_sb_total, block_nt, sb + 1ULL, 0U, tid, smem_B_qs[next_stage]);
                    }
                    r_load_w_hdr_async<TILE_BYTES, BN_TILES, NTHREADS, IsGated>(w_repacked, num_nt, num_sb_total, block_nt, sb + 1ULL, tid, smem_B_hdr[next_sb_stage]);
                    r_cp_async_commit();
                    load_chunk_x_d((sb + 1ULL) << 3, next_stage);
                }

                #pragma unroll 1
                for (uint32_t kh = 0U; kh < 2U; ++kh) {
                    const uint32_t k_sub = chunk * 2U + kh;
                    uint32_t a_regs[WM][4];
                    #pragma unroll
                    for (int mi = 0; mi < WM; ++mi) {
                        uint32_t row_a = warp_m_base + mi * 16U + (lane & 15U);
                        uint32_t col16_a = kh * 2U + ((lane >> 4) & 1U);
                        r_ldmatrix_x4(a_regs[mi][0], a_regs[mi][1], a_regs[mi][2], a_regs[mi][3], &smem_A[stage][r_smem_swz(row_a, col16_a)]);
                    }

                    #pragma unroll
                    for (int nt_i = 0; nt_i < NT_PER_WARP; ++nt_i) {
                        uint32_t nt_local = warp_nt_base + static_cast<uint32_t>(nt_i);
                        const uint16_t* d_row = reinterpret_cast<const uint16_t*>(&smem_B_hdr[sb_stage][nt_local * 16U]) + k_sub * 16U;
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        if constexpr (IsQ80) {
                            // ZERO unpack instructions: LDS.128 straight into mma.sync B operands!
                            uint4 q8 = smem_B_qs[stage][(nt_local * 2U + kh) * 32U + lane];
                            b0_0 = q8.x; b1_0 = q8.y;
                            b0_1 = q8.z; b1_1 = q8.w;
                        } else {
                            uint2 q2 = reinterpret_cast<const uint2*>(&smem_B_qs[stage][nt_local * 32U + lane])[kh];
                            b0_0 = __vsub4(q2.x & 0x0F0F0F0FU, 0x08080808U);
                            b1_0 = __vsub4((q2.x >> 4) & 0x0F0F0F0FU, 0x08080808U);
                            b0_1 = __vsub4(q2.y & 0x0F0F0F0FU, 0x08080808U);
                            b1_1 = __vsub4((q2.y >> 4) & 0x0F0F0F0FU, 0x08080808U);
                        }

                        uint32_t c0 = tid_g * 2U;
                        {
                            float wd0 = f16_to_f32(d_row[c0]);
                            float wd1 = f16_to_f32(d_row[c0 + 1U]);
                            int ni0 = nt_i * 2;
                            #pragma unroll
                            for (int mi = 0; mi < WM; ++mi) {
                                uint32_t r0 = warp_m_base + mi * 16U + gid;
                                uint32_t r1 = r0 + 8U;
                                float xd0 = smem_A_d[stage][r0 * 2U + kh];
                                float xd1 = smem_A_d[stage][r1 * 2U + kh];
                                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                                r_mma_m16n8k32_s8(d0, d1, d2, d3, a_regs[mi][0], a_regs[mi][1], a_regs[mi][2], a_regs[mi][3], b0_0, b1_0);
                                acc[mi][ni0][0] = fmaf(xd0 * wd0, __int2float_rn(d0), acc[mi][ni0][0]);
                                acc[mi][ni0][1] = fmaf(xd0 * wd1, __int2float_rn(d1), acc[mi][ni0][1]);
                                acc[mi][ni0][2] = fmaf(xd1 * wd0, __int2float_rn(d2), acc[mi][ni0][2]);
                                acc[mi][ni0][3] = fmaf(xd1 * wd1, __int2float_rn(d3), acc[mi][ni0][3]);
                            }
                        }
                        {
                            float wd0 = f16_to_f32(d_row[8U + c0]);
                            float wd1 = f16_to_f32(d_row[8U + c0 + 1U]);
                            int ni1 = nt_i * 2 + 1;
                            #pragma unroll
                            for (int mi = 0; mi < WM; ++mi) {
                                uint32_t r0 = warp_m_base + mi * 16U + gid;
                                uint32_t r1 = r0 + 8U;
                                float xd0 = smem_A_d[stage][r0 * 2U + kh];
                                float xd1 = smem_A_d[stage][r1 * 2U + kh];
                                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                                r_mma_m16n8k32_s8(d0, d1, d2, d3, a_regs[mi][0], a_regs[mi][1], a_regs[mi][2], a_regs[mi][3], b0_1, b1_1);
                                acc[mi][ni1][0] = fmaf(xd0 * wd0, __int2float_rn(d0), acc[mi][ni1][0]);
                                acc[mi][ni1][1] = fmaf(xd0 * wd1, __int2float_rn(d1), acc[mi][ni1][1]);
                                acc[mi][ni1][2] = fmaf(xd1 * wd0, __int2float_rn(d2), acc[mi][ni1][2]);
                                acc[mi][ni1][3] = fmaf(xd1 * wd1, __int2float_rn(d3), acc[mi][ni1][3]);
                            }
                        }
                    }
                }

                if (has_next_chunk || has_next_sb) {
                    r_cp_async_wait_all();
                    __syncthreads();
                    stage = next_stage;
                    if (has_next_sb) {
                        sb_stage = next_sb_stage;
                    }
                }
            }
        }
    }

    if constexpr (IsGated) {
        r_store_gated_epilogue<BM, BN, WARPS_M, WARPS_N, WM, WN>(
            acc, reinterpret_cast<float*>(&smem_A[0][0]),
            out, spec.M, spec.N, block_m, block_n,
            warp_m_base, warp_n_base, gid, tid_g, tid,
            spec.out_dt, spec.act_type);
    } else {
        const bool is_splitk = (gridDim.y > 1U);
        uint8_t* ep_out = is_splitk ? (out + static_cast<uint64_t>(blockIdx.y) * spec.M * spec.N * sizeof(float)) : out;
        r_store_epilogue<BM, BN, WARPS_M, WARPS_N, WM, WN>(
            acc, reinterpret_cast<float*>(&smem_A[0][0]),
            is_splitk ? nullptr : bias, ep_out, spec.M, spec.N, block_m, block_n,
            warp_m_base, warp_n_base, gid, tid_g, tid,
            is_splitk ? RQDT_FLOAT32 : spec.out_dt,
            is_splitk ? RQDT_FLOAT32 : spec.bias_dt,
            is_splitk ? 0U : spec.has_bias,
            is_splitk ? RACT_NONE : spec.act_type);
    }
}

#define DEFINE_REPACKED_Q4K_Q5K_KERNELS(NAME, IS_Q5K) \
extern "C" __global__ __launch_bounds__(512, 1) void quant_mmq_repacked_##NAME##_xl( \
    const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const uint4* __restrict__ x_bsums, \
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, RepackMMQSpec spec) { \
    mmq_repacked_q4k_q5k_impl<IS_Q5K, 128, 128, 4, 4, false>(x_qs, x_d, x_bsums, w, bias, out, spec); \
} \
extern "C" __global__ __launch_bounds__(256, 2) void quant_mmq_repacked_##NAME##_large( \
    const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const uint4* __restrict__ x_bsums, \
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, RepackMMQSpec spec) { \
    mmq_repacked_q4k_q5k_impl<IS_Q5K, 128, 64, 4, 2, false>(x_qs, x_d, x_bsums, w, bias, out, spec); \
} \
extern "C" __global__ __launch_bounds__(256, 2) void quant_mmq_repacked_##NAME##_med( \
    const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const uint4* __restrict__ x_bsums, \
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, RepackMMQSpec spec) { \
    mmq_repacked_q4k_q5k_impl<IS_Q5K, 64, 128, 2, 4, false>(x_qs, x_d, x_bsums, w, bias, out, spec); \
} \
extern "C" __global__ __launch_bounds__(128, 4) void quant_mmq_repacked_##NAME##_small( \
    const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const uint4* __restrict__ x_bsums, \
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, RepackMMQSpec spec) { \
    mmq_repacked_q4k_q5k_impl<IS_Q5K, 64, 64, 2, 2, false>(x_qs, x_d, x_bsums, w, bias, out, spec); \
} \
extern "C" __global__ __launch_bounds__(128, 4) void quant_mmq_repacked_##NAME##_tiny( \
    const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const uint4* __restrict__ x_bsums, \
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, RepackMMQSpec spec) { \
    mmq_repacked_q4k_q5k_impl<IS_Q5K, 16, 64, 1, 4, false>(x_qs, x_d, x_bsums, w, bias, out, spec); \
} \
extern "C" __global__ __launch_bounds__(512, 1) void quant_mmq_repacked_gated_##NAME##_xl( \
    const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const uint4* __restrict__ x_bsums, \
    const uint8_t* __restrict__ w, uint8_t* __restrict__ out, RepackMMQSpec spec) { \
    mmq_repacked_q4k_q5k_impl<IS_Q5K, 128, 128, 4, 4, true>(x_qs, x_d, x_bsums, w, nullptr, out, spec); \
} \
extern "C" __global__ __launch_bounds__(256, 2) void quant_mmq_repacked_gated_##NAME##_med( \
    const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const uint4* __restrict__ x_bsums, \
    const uint8_t* __restrict__ w, uint8_t* __restrict__ out, RepackMMQSpec spec) { \
    mmq_repacked_q4k_q5k_impl<IS_Q5K, 64, 128, 2, 4, true>(x_qs, x_d, x_bsums, w, nullptr, out, spec); \
} \
extern "C" __global__ __launch_bounds__(128, 4) void quant_mmq_repacked_gated_##NAME##_small( \
    const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const uint4* __restrict__ x_bsums, \
    const uint8_t* __restrict__ w, uint8_t* __restrict__ out, RepackMMQSpec spec) { \
    mmq_repacked_q4k_q5k_impl<IS_Q5K, 64, 64, 2, 2, true>(x_qs, x_d, x_bsums, w, nullptr, out, spec); \
} \
extern "C" __global__ __launch_bounds__(128, 4) void quant_mmq_repacked_gated_##NAME##_tiny( \
    const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const uint4* __restrict__ x_bsums, \
    const uint8_t* __restrict__ w, uint8_t* __restrict__ out, RepackMMQSpec spec) { \
    mmq_repacked_q4k_q5k_impl<IS_Q5K, 16, 64, 1, 4, true>(x_qs, x_d, x_bsums, w, nullptr, out, spec); \
}

DEFINE_REPACKED_Q4K_Q5K_KERNELS(q4_k, false)
DEFINE_REPACKED_Q4K_Q5K_KERNELS(q5_k, true)

#define DEFINE_REPACKED_Q80_Q40_KERNELS(NAME, IS_Q80) \
extern "C" __global__ __launch_bounds__(512, 1) void quant_mmq_repacked_##NAME##_xl( \
    const int8_t* __restrict__ x_qs, const RepackXQ8Meta* __restrict__ x_meta, \
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, RepackMMQSpec spec) { \
    mmq_repacked_q80_q40_impl<IS_Q80, 128, 128, 4, 4, false>(x_qs, x_meta, w, bias, out, spec); \
} \
extern "C" __global__ __launch_bounds__(256, 2) void quant_mmq_repacked_##NAME##_large( \
    const int8_t* __restrict__ x_qs, const RepackXQ8Meta* __restrict__ x_meta, \
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, RepackMMQSpec spec) { \
    mmq_repacked_q80_q40_impl<IS_Q80, 128, 64, 4, 2, false>(x_qs, x_meta, w, bias, out, spec); \
} \
extern "C" __global__ __launch_bounds__(256, 2) void quant_mmq_repacked_##NAME##_med( \
    const int8_t* __restrict__ x_qs, const RepackXQ8Meta* __restrict__ x_meta, \
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, RepackMMQSpec spec) { \
    mmq_repacked_q80_q40_impl<IS_Q80, 64, 128, 2, 4, false>(x_qs, x_meta, w, bias, out, spec); \
} \
extern "C" __global__ __launch_bounds__(128, 4) void quant_mmq_repacked_##NAME##_small( \
    const int8_t* __restrict__ x_qs, const RepackXQ8Meta* __restrict__ x_meta, \
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, RepackMMQSpec spec) { \
    mmq_repacked_q80_q40_impl<IS_Q80, 64, 64, 2, 2, false>(x_qs, x_meta, w, bias, out, spec); \
} \
extern "C" __global__ __launch_bounds__(128, 4) void quant_mmq_repacked_##NAME##_tiny( \
    const int8_t* __restrict__ x_qs, const RepackXQ8Meta* __restrict__ x_meta, \
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, RepackMMQSpec spec) { \
    mmq_repacked_q80_q40_impl<IS_Q80, 16, 64, 1, 4, false>(x_qs, x_meta, w, bias, out, spec); \
} \
extern "C" __global__ __launch_bounds__(512, 1) void quant_mmq_repacked_gated_##NAME##_xl( \
    const int8_t* __restrict__ x_qs, const RepackXQ8Meta* __restrict__ x_meta, \
    const uint8_t* __restrict__ w, uint8_t* __restrict__ out, RepackMMQSpec spec) { \
    mmq_repacked_q80_q40_impl<IS_Q80, 128, 128, 4, 4, true>(x_qs, x_meta, w, nullptr, out, spec); \
} \
extern "C" __global__ __launch_bounds__(256, 2) void quant_mmq_repacked_gated_##NAME##_med( \
    const int8_t* __restrict__ x_qs, const RepackXQ8Meta* __restrict__ x_meta, \
    const uint8_t* __restrict__ w, uint8_t* __restrict__ out, RepackMMQSpec spec) { \
    mmq_repacked_q80_q40_impl<IS_Q80, 64, 128, 2, 4, true>(x_qs, x_meta, w, nullptr, out, spec); \
} \
extern "C" __global__ __launch_bounds__(128, 4) void quant_mmq_repacked_gated_##NAME##_small( \
    const int8_t* __restrict__ x_qs, const RepackXQ8Meta* __restrict__ x_meta, \
    const uint8_t* __restrict__ w, uint8_t* __restrict__ out, RepackMMQSpec spec) { \
    mmq_repacked_q80_q40_impl<IS_Q80, 64, 64, 2, 2, true>(x_qs, x_meta, w, nullptr, out, spec); \
} \
extern "C" __global__ __launch_bounds__(128, 4) void quant_mmq_repacked_gated_##NAME##_tiny( \
    const int8_t* __restrict__ x_qs, const RepackXQ8Meta* __restrict__ x_meta, \
    const uint8_t* __restrict__ w, uint8_t* __restrict__ out, RepackMMQSpec spec) { \
    mmq_repacked_q80_q40_impl<IS_Q80, 16, 64, 1, 4, true>(x_qs, x_meta, w, nullptr, out, spec); \
}

DEFINE_REPACKED_Q80_Q40_KERNELS(q8_0, true)
DEFINE_REPACKED_Q80_Q40_KERNELS(q4_0, false)

// ============================================================================
// 5. High-Bandwidth M=1 Decode MMVQ Reading the Exact Same 16x256 Repacked Layout
//    Superblock-parallel warp decomposition (1 header load & decode per 256-K
//    superblock, float4 LDG.128 for x_ds, 64 registers / 0 spills):
//    - Standalone / Multi: NWARPS in {2, 4, 8} selected by (num_nt, num_sb) so
//      large-N shapes (e.g. lm_head) avoid 26%4 warp imbalance with 2 warps,
//      while moderate-N shapes (attn_o, ffn_down, qkvg) boost SM warp occupancy.
//    - Gated MLP: 4 warps (128 threads) with warps 0..1 streaming gate and
//      warps 2..3 streaming up in lockstep across superblocks (0% warp imbalance
//      for every even num_sb, 100% L1 sharing of x_qs/x_ds, 64 registers).
// ============================================================================

template <bool IsQ5K>
__device__ __forceinline__ void mmvq_repacked_q4k_q5k_tile(
    const uint32_t* __restrict__ x_qs_u32,
    const float4* __restrict__ x_ds4,
    const uint8_t* __restrict__ w_tile_base,
    uint64_t num_sb,
    uint32_t wid, uint32_t num_warps_per_tile,
    uint32_t lane,
    float& out_r0, float& out_r8
) {
    constexpr uint64_t TILE_BYTES = IsQ5K ? REPACK_TILE_Q5K_BYTES : REPACK_TILE_Q4K_BYTES;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    float acc0 = 0.0f, acc8 = 0.0f;

    for (uint64_t sb = wid; sb < num_sb; sb += num_warps_per_tile) {
        const uint8_t* tb = w_tile_base + sb * TILE_BYTES;
        const uint32_t* dm_p = reinterpret_cast<const uint32_t*>(tb);
        const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(tb + 64U);
        const uint4* qs_p = reinterpret_cast<const uint4*>(tb + 256U);

        uint32_t dm0 = dm_p[gid];
        uint32_t dm8 = dm_p[gid + 8U];
        float d0 = f16_to_f32(static_cast<uint16_t>(dm0 & 0xFFFFU));
        float m0 = f16_to_f32(static_cast<uint16_t>(dm0 >> 16));
        float d8 = f16_to_f32(static_cast<uint16_t>(dm8 & 0xFFFFU));
        float m8 = f16_to_f32(static_cast<uint16_t>(dm8 >> 16));

        uint32_t sw0_0 = sc_p[gid];
        uint32_t sw1_0 = sc_p[16U + gid];
        uint32_t sw2_0 = sc_p[32U + gid];
        uint32_t sw0_8 = sc_p[8U + gid];
        uint32_t sw1_8 = sc_p[24U + gid];
        uint32_t sw2_8 = sc_p[40U + gid];
        uint32_t mn0_lo, mn0_hi, mn8_lo, mn8_hi;
        r_decode_predecoded_mins(sw0_0, sw1_0, sw2_0, mn0_lo, mn0_hi);
        r_decode_predecoded_mins(sw0_8, sw1_8, sw2_8, mn8_lo, mn8_hi);

        float sb_sum0 = 0.0f, sb_sum8 = 0.0f;
        float sb_min0 = 0.0f, sb_min8 = 0.0f;
        const uint32_t* xq_sb = x_qs_u32 + sb * 64ULL;
        const float4* xds4_sb = x_ds4 + sb * 4ULL;

        #pragma unroll
        for (uint32_t c = 0U; c < 4U; ++c) {
            uint4 q = qs_p[c * 32U + lane];
            uint32_t qh = 0U;
            if constexpr (IsQ5K) {
                qh = reinterpret_cast<const uint32_t*>(tb + 2304U)[c * 32U + lane];
            }
            float4 xds = xds4_sb[c];
            uint32_t sw_0 = (c < 2U) ? sw0_0 : sw1_0;
            uint32_t sw_8 = (c < 2U) ? sw0_8 : sw1_8;
            uint32_t sh = (c & 1U) * 16U;
            // Sub-block 2*c (q.x for row gid, q.y for row gid+8)
            {
                uint32_t x0 = xq_sb[c * 16U + tid_g];
                uint32_t x1 = xq_sb[c * 16U + 4U + tid_g];
                uint32_t b0a = q.x & 0x0F0F0F0FU;
                uint32_t b1a = (q.x >> 4) & 0x0F0F0F0FU;
                uint32_t b0b = q.y & 0x0F0F0F0FU;
                uint32_t b1b = (q.y >> 4) & 0x0F0F0F0FU;
                if constexpr (IsQ5K) {
                    b0a |= r_expand_q5_hi4(qh & 0xFU);
                    b1a |= r_expand_q5_hi4((qh >> 4) & 0xFU);
                    b0b |= r_expand_q5_hi4((qh >> 8) & 0xFU);
                    b1b |= r_expand_q5_hi4((qh >> 12) & 0xFU);
                }
                int32_t dp0 = __dp4a(static_cast<int32_t>(b0a), static_cast<int32_t>(x0),
                              __dp4a(static_cast<int32_t>(b1a), static_cast<int32_t>(x1), 0));
                int32_t dp8 = __dp4a(static_cast<int32_t>(b0b), static_cast<int32_t>(x0),
                              __dp4a(static_cast<int32_t>(b1b), static_cast<int32_t>(x1), 0));
                float sc0_v = static_cast<float>((sw_0 >> sh) & 0x3FU);
                float sc8_v = static_cast<float>((sw_8 >> sh) & 0x3FU);
                sb_sum0 = fmaf(sc0_v * xds.x, static_cast<float>(dp0), sb_sum0);
                sb_sum8 = fmaf(sc8_v * xds.x, static_cast<float>(dp8), sb_sum8);
                if (tid_g == 0U) {
                    uint32_t mn0_v = (c < 2U) ? ((mn0_lo >> sh) & 0xFFU) : ((mn0_hi >> sh) & 0xFFU);
                    uint32_t mn8_v = (c < 2U) ? ((mn8_lo >> sh) & 0xFFU) : ((mn8_hi >> sh) & 0xFFU);
                    sb_min0 = fmaf(static_cast<float>(mn0_v), xds.y, sb_min0);
                    sb_min8 = fmaf(static_cast<float>(mn8_v), xds.y, sb_min8);
                }
            }
            // Sub-block 2*c + 1 (q.z for row gid, q.w for row gid+8)
            {
                uint32_t x0 = xq_sb[c * 16U + 8U + tid_g];
                uint32_t x1 = xq_sb[c * 16U + 12U + tid_g];
                uint32_t b0a = q.z & 0x0F0F0F0FU;
                uint32_t b1a = (q.z >> 4) & 0x0F0F0F0FU;
                uint32_t b0b = q.w & 0x0F0F0F0FU;
                uint32_t b1b = (q.w >> 4) & 0x0F0F0F0FU;
                if constexpr (IsQ5K) {
                    b0a |= r_expand_q5_hi4((qh >> 16) & 0xFU);
                    b1a |= r_expand_q5_hi4((qh >> 20) & 0xFU);
                    b0b |= r_expand_q5_hi4((qh >> 24) & 0xFU);
                    b1b |= r_expand_q5_hi4((qh >> 28) & 0xFU);
                }
                int32_t dp0 = __dp4a(static_cast<int32_t>(b0a), static_cast<int32_t>(x0),
                              __dp4a(static_cast<int32_t>(b1a), static_cast<int32_t>(x1), 0));
                int32_t dp8 = __dp4a(static_cast<int32_t>(b0b), static_cast<int32_t>(x0),
                              __dp4a(static_cast<int32_t>(b1b), static_cast<int32_t>(x1), 0));
                float sc0_v = static_cast<float>((sw_0 >> (sh + 8U)) & 0x3FU);
                float sc8_v = static_cast<float>((sw_8 >> (sh + 8U)) & 0x3FU);
                sb_sum0 = fmaf(sc0_v * xds.z, static_cast<float>(dp0), sb_sum0);
                sb_sum8 = fmaf(sc8_v * xds.z, static_cast<float>(dp8), sb_sum8);
                if (tid_g == 0U) {
                    uint32_t mn0_v = (c < 2U) ? ((mn0_lo >> (sh + 8U)) & 0xFFU) : ((mn0_hi >> (sh + 8U)) & 0xFFU);
                    uint32_t mn8_v = (c < 2U) ? ((mn8_lo >> (sh + 8U)) & 0xFFU) : ((mn8_hi >> (sh + 8U)) & 0xFFU);
                    sb_min0 = fmaf(static_cast<float>(mn0_v), xds.w, sb_min0);
                    sb_min8 = fmaf(static_cast<float>(mn8_v), xds.w, sb_min8);
                }
            }
        }
        acc0 = fmaf(d0, sb_sum0, fmaf(-m0, sb_min0, acc0));
        acc8 = fmaf(d8, sb_sum8, fmaf(-m8, sb_min8, acc8));
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFU, acc0, 2);
    acc0 += __shfl_xor_sync(0xFFFFFFFFU, acc0, 1);
    acc8 += __shfl_xor_sync(0xFFFFFFFFU, acc8, 2);
    acc8 += __shfl_xor_sync(0xFFFFFFFFU, acc8, 1);
    out_r0 = acc0;
    out_r8 = acc8;
}

template <bool IsQ80>
__device__ __forceinline__ void mmvq_repacked_q80_q40_tile(
    const uint32_t* __restrict__ x_qs_u32,
    const float4* __restrict__ x_ds4,
    const uint8_t* __restrict__ w_tile_base,
    uint64_t num_sb,
    uint32_t wid, uint32_t num_warps_per_tile,
    uint32_t lane,
    float& out_r0, float& out_r8
) {
    constexpr uint64_t TILE_BYTES = IsQ80 ? REPACK_TILE_Q80_BYTES : REPACK_TILE_Q40_BYTES;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    float acc0 = 0.0f, acc8 = 0.0f;

    for (uint64_t sb = wid; sb < num_sb; sb += num_warps_per_tile) {
        const uint8_t* tb = w_tile_base + sb * TILE_BYTES;
        const uint16_t* d_p = reinterpret_cast<const uint16_t*>(tb);
        const uint4* qs_p = reinterpret_cast<const uint4*>(tb + 256U);
        const uint32_t* xq_sb = x_qs_u32 + sb * 64ULL;
        const float4* xds4_sb = x_ds4 + sb * 4ULL;

        if constexpr (IsQ80) {
            #pragma unroll
            for (uint32_t c = 0U; c < 4U; ++c) {
                float4 xds = xds4_sb[c];
                {
                    uint32_t s = c * 2U;
                    uint4 q = qs_p[s * 32U + lane];
                    uint32_t x0 = xq_sb[s * 8U + tid_g];
                    uint32_t x1 = xq_sb[s * 8U + 4U + tid_g];
                    int32_t dp0 = __dp4a(static_cast<int32_t>(q.x), static_cast<int32_t>(x0),
                                  __dp4a(static_cast<int32_t>(q.y), static_cast<int32_t>(x1), 0));
                    int32_t dp8 = __dp4a(static_cast<int32_t>(q.z), static_cast<int32_t>(x0),
                                  __dp4a(static_cast<int32_t>(q.w), static_cast<int32_t>(x1), 0));
                    acc0 = fmaf(xds.x * f16_to_f32(d_p[s * 16U + gid]), static_cast<float>(dp0), acc0);
                    acc8 = fmaf(xds.x * f16_to_f32(d_p[s * 16U + gid + 8U]), static_cast<float>(dp8), acc8);
                }
                {
                    uint32_t s = c * 2U + 1U;
                    uint4 q = qs_p[s * 32U + lane];
                    uint32_t x0 = xq_sb[s * 8U + tid_g];
                    uint32_t x1 = xq_sb[s * 8U + 4U + tid_g];
                    int32_t dp0 = __dp4a(static_cast<int32_t>(q.x), static_cast<int32_t>(x0),
                                  __dp4a(static_cast<int32_t>(q.y), static_cast<int32_t>(x1), 0));
                    int32_t dp8 = __dp4a(static_cast<int32_t>(q.z), static_cast<int32_t>(x0),
                                  __dp4a(static_cast<int32_t>(q.w), static_cast<int32_t>(x1), 0));
                    acc0 = fmaf(xds.z * f16_to_f32(d_p[s * 16U + gid]), static_cast<float>(dp0), acc0);
                    acc8 = fmaf(xds.z * f16_to_f32(d_p[s * 16U + gid + 8U]), static_cast<float>(dp8), acc8);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t c = 0U; c < 4U; ++c) {
                uint4 q = qs_p[c * 32U + lane];
                float4 xds = xds4_sb[c];
                {
                    uint32_t x0 = xq_sb[c * 16U + tid_g];
                    uint32_t x1 = xq_sb[c * 16U + 4U + tid_g];
                    int32_t dp0 = __dp4a(static_cast<int32_t>(__vsub4(q.x & 0x0F0F0F0FU, 0x08080808U)), static_cast<int32_t>(x0),
                                  __dp4a(static_cast<int32_t>(__vsub4((q.x >> 4) & 0x0F0F0F0FU, 0x08080808U)), static_cast<int32_t>(x1), 0));
                    int32_t dp8 = __dp4a(static_cast<int32_t>(__vsub4(q.y & 0x0F0F0F0FU, 0x08080808U)), static_cast<int32_t>(x0),
                                  __dp4a(static_cast<int32_t>(__vsub4((q.y >> 4) & 0x0F0F0F0FU, 0x08080808U)), static_cast<int32_t>(x1), 0));
                    acc0 = fmaf(xds.x * f16_to_f32(d_p[(c * 2U) * 16U + gid]), static_cast<float>(dp0), acc0);
                    acc8 = fmaf(xds.x * f16_to_f32(d_p[(c * 2U) * 16U + gid + 8U]), static_cast<float>(dp8), acc8);
                }
                {
                    uint32_t x0 = xq_sb[c * 16U + 8U + tid_g];
                    uint32_t x1 = xq_sb[c * 16U + 12U + tid_g];
                    int32_t dp0 = __dp4a(static_cast<int32_t>(__vsub4(q.z & 0x0F0F0F0FU, 0x08080808U)), static_cast<int32_t>(x0),
                                  __dp4a(static_cast<int32_t>(__vsub4((q.z >> 4) & 0x0F0F0F0FU, 0x08080808U)), static_cast<int32_t>(x1), 0));
                    int32_t dp8 = __dp4a(static_cast<int32_t>(__vsub4(q.w & 0x0F0F0F0FU, 0x08080808U)), static_cast<int32_t>(x0),
                                  __dp4a(static_cast<int32_t>(__vsub4((q.w >> 4) & 0x0F0F0F0FU, 0x08080808U)), static_cast<int32_t>(x1), 0));
                    acc0 = fmaf(xds.z * f16_to_f32(d_p[(c * 2U + 1U) * 16U + gid]), static_cast<float>(dp0), acc0);
                    acc8 = fmaf(xds.z * f16_to_f32(d_p[(c * 2U + 1U) * 16U + gid + 8U]), static_cast<float>(dp8), acc8);
                }
            }
        }
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFU, acc0, 2);
    acc0 += __shfl_xor_sync(0xFFFFFFFFU, acc0, 1);
    acc8 += __shfl_xor_sync(0xFFFFFFFFU, acc8, 2);
    acc8 += __shfl_xor_sync(0xFFFFFFFFU, acc8, 1);
    out_r0 = acc0;
    out_r8 = acc8;
}

template <int Fmt>
__device__ __forceinline__ void mmvq_repacked_dispatch_tile(
    const uint32_t* __restrict__ x_qs_u32,
    const float4* __restrict__ x_ds4,
    const uint8_t* __restrict__ tb,
    uint64_t num_sb,
    uint32_t wid, uint32_t nwarps,
    uint32_t lane,
    float& r0, float& r8
) {
    if constexpr (Fmt == 0) {
        mmvq_repacked_q4k_q5k_tile<false>(x_qs_u32, x_ds4, tb, num_sb, wid, nwarps, lane, r0, r8);
    } else if constexpr (Fmt == 1) {
        mmvq_repacked_q4k_q5k_tile<true>(x_qs_u32, x_ds4, tb, num_sb, wid, nwarps, lane, r0, r8);
    } else if constexpr (Fmt == 2) {
        mmvq_repacked_q80_q40_tile<true>(x_qs_u32, x_ds4, tb, num_sb, wid, nwarps, lane, r0, r8);
    } else {
        mmvq_repacked_q80_q40_tile<false>(x_qs_u32, x_ds4, tb, num_sb, wid, nwarps, lane, r0, r8);
    }
}

// Mode: 0=Q4_K, 1=Q5_K, 2=Q8_0, 3=Q4_0.
// NWARPS in {4, 8, 16}: 128, 256, or 512 threads per 16-row macro-tile.
template <int Fmt, int NWARPS>
__device__ void mmvq_m1_repacked_impl(
    const uint32_t* __restrict__ x_qs_u32,
    const float4* __restrict__ x_ds4,
    const uint8_t* __restrict__ w_repacked,
    const uint8_t* __restrict__ bias,
    uint8_t* __restrict__ out,
    uint64_t K, uint64_t N,
    uint32_t out_dt, uint32_t bias_dt, uint32_t has_bias, uint32_t act_type
) {
    constexpr uint64_t TILE_BYTES = (Fmt == 0) ? REPACK_TILE_Q4K_BYTES :
                                    (Fmt == 1) ? REPACK_TILE_Q5K_BYTES :
                                    (Fmt == 2) ? REPACK_TILE_Q80_BYTES : REPACK_TILE_Q40_BYTES;
    __shared__ float s_part[NWARPS][16];
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint64_t num_sb = K >> 8;
    const uint64_t num_nt = N >> 4;

    for (uint64_t nt = blockIdx.x; nt < num_nt; nt += gridDim.x) {
        const uint8_t* tb = w_repacked + nt * num_sb * TILE_BYTES;
        float r0, r8;
        mmvq_repacked_dispatch_tile<Fmt>(x_qs_u32, x_ds4, tb, num_sb, wid, NWARPS, lane, r0, r8);
        if (tid_g == 0U) {
            s_part[wid][gid] = r0;
            s_part[wid][gid + 8U] = r8;
        }
        __syncthreads();
        if (wid == 0U && lane < 16U) {
            float sum = s_part[0][lane] + s_part[1][lane] + s_part[2][lane] + s_part[3][lane];
            if constexpr (NWARPS >= 8) {
                sum += s_part[4][lane] + s_part[5][lane] + s_part[6][lane] + s_part[7][lane];
            }
            if constexpr (NWARPS == 16) {
                sum += s_part[8][lane] + s_part[9][lane] + s_part[10][lane] + s_part[11][lane]
                     + s_part[12][lane] + s_part[13][lane] + s_part[14][lane] + s_part[15][lane];
            }
            uint64_t n = nt * 16ULL + lane;
            if (has_bias) sum += r_load_any_f32(bias, n, bias_dt);
            if (act_type != RACT_NONE) sum = r_apply_act(sum, act_type);
            r_store_f32(out, n, out_dt, sum);
        }
        if (nt + gridDim.x < num_nt) __syncthreads();
    }
}

// Gated MLP: NWARPS in {4, 8, 16} (2+2, 4+4, or 8+8 warps for gate + up in lockstep).
template <int Fmt, int NWARPS>
__device__ void mmvq_m1_repacked_gated_impl(
    const uint32_t* __restrict__ x_qs_u32,
    const float4* __restrict__ x_ds4,
    const uint8_t* __restrict__ w_repacked,
    uint8_t* __restrict__ out,
    uint64_t K, uint64_t half_dim,
    uint32_t out_dt, uint32_t act_type
) {
    constexpr uint64_t TILE_BYTES = (Fmt == 0) ? REPACK_TILE_Q4K_BYTES :
                                    (Fmt == 1) ? REPACK_TILE_Q5K_BYTES :
                                    (Fmt == 2) ? REPACK_TILE_Q80_BYTES : REPACK_TILE_Q40_BYTES;
    constexpr uint32_t HALF_W = NWARPS >> 1;
    __shared__ float s_part[NWARPS][16];
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint32_t local_wid = wid & (HALF_W - 1U);
    const uint32_t is_up = wid / HALF_W;
    const uint64_t num_sb = K >> 8;
    const uint64_t num_nt = half_dim >> 4;
    const uint8_t* w_half_base = is_up ? (w_repacked + num_nt * num_sb * TILE_BYTES) : w_repacked;

    for (uint64_t nt = blockIdx.x; nt < num_nt; nt += gridDim.x) {
        const uint8_t* tb = w_half_base + nt * num_sb * TILE_BYTES;
        float r0, r8;
        mmvq_repacked_dispatch_tile<Fmt>(x_qs_u32, x_ds4, tb, num_sb, local_wid, HALF_W, lane, r0, r8);
        if (tid_g == 0U) {
            s_part[wid][gid] = r0;
            s_part[wid][gid + 8U] = r8;
        }
        __syncthreads();
        if (wid == 0U && lane < 16U) {
            float g = s_part[0][lane] + s_part[1][lane];
            float u = s_part[HALF_W][lane] + s_part[HALF_W + 1][lane];
            if constexpr (HALF_W >= 4) {
                g += s_part[2][lane] + s_part[3][lane];
                u += s_part[HALF_W + 2][lane] + s_part[HALF_W + 3][lane];
            }
            if constexpr (HALF_W == 8) {
                g += s_part[4][lane] + s_part[5][lane] + s_part[6][lane] + s_part[7][lane];
                u += s_part[12][lane] + s_part[13][lane] + s_part[14][lane] + s_part[15][lane];
            }
            r_store_f32(out, nt * 16ULL + lane, out_dt, r_apply_act(g, act_type) * u);
        }
        if (nt + gridDim.x < num_nt) __syncthreads();
    }
}

// Gated MLP + fused SoA Q8_1 epilogue: processes 2 consecutive 16-row macro-tiles (32 outputs =
// 1 exact Q8_1 block) IN PARALLEL across the CTA's warps (first half of warps computes tile 0
// gate+up, second half computes tile 1 gate+up), with ONE __syncthreads() per tile pair and
// direct warp-0 register quantization into SoA Q8_1.
template <int Fmt, int NWARPS>
__device__ void mmvq_m1_repacked_gated_q8_impl(
    const uint32_t* __restrict__ x_qs_u32,
    const float4* __restrict__ x_ds4,
    const uint8_t* __restrict__ w_repacked,
    uint8_t* __restrict__ out,
    uint32_t* __restrict__ out_q8_qs,
    float2* __restrict__ out_q8_ds,
    uint64_t K, uint64_t half_dim,
    uint32_t out_dt, uint32_t act_type
) {
    constexpr uint64_t TILE_BYTES = (Fmt == 0) ? REPACK_TILE_Q4K_BYTES :
                                    (Fmt == 1) ? REPACK_TILE_Q5K_BYTES :
                                    (Fmt == 2) ? REPACK_TILE_Q80_BYTES : REPACK_TILE_Q40_BYTES;
    // Quarter of warps per (tile, gate/up): NWARPS=8 -> 2 warps each; NWARPS=16 -> 4 warps each.
    constexpr uint32_t QW = NWARPS >> 2;
    __shared__ float s_part[NWARPS][16];
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint32_t local_wid = wid & (QW - 1U);
    const uint32_t sub = wid / QW;          // 0=t0_gate, 1=t0_up, 2=t1_gate, 3=t1_up
    const uint32_t is_up = sub & 1U;
    const uint32_t tile_sub = sub >> 1;     // 0 or 1
    const uint64_t num_sb = K >> 8;
    const uint64_t num_nt = half_dim >> 4;
    const uint64_t num_pairs = half_dim >> 5;
    const uint8_t* w_half_base = is_up ? (w_repacked + num_nt * num_sb * TILE_BYTES) : w_repacked;

    for (uint64_t tp = blockIdx.x; tp < num_pairs; tp += gridDim.x) {
        const uint64_t nt = tp * 2ULL + static_cast<uint64_t>(tile_sub);
        const uint8_t* tb = w_half_base + nt * num_sb * TILE_BYTES;
        float r0, r8;
        mmvq_repacked_dispatch_tile<Fmt>(x_qs_u32, x_ds4, tb, num_sb, local_wid, QW, lane, r0, r8);
        if (tid_g == 0U) {
            s_part[wid][gid] = r0;
            s_part[wid][gid + 8U] = r8;
        }
        __syncthreads();
        if (wid == 0U) {
            const uint32_t l_tile = lane >> 4;   // 0 for lanes 0..15, 1 for lanes 16..31
            const uint32_t l_row = lane & 15U;
            const uint32_t g_base = l_tile * (2U * QW);
            const uint32_t u_base = g_base + QW;
            float g = s_part[g_base][l_row];
            float u = s_part[u_base][l_row];
            if constexpr (QW >= 2) {
                g += s_part[g_base + 1U][l_row];
                u += s_part[u_base + 1U][l_row];
            }
            if constexpr (QW >= 4) {
                g += s_part[g_base + 2U][l_row] + s_part[g_base + 3U][l_row];
                u += s_part[u_base + 2U][l_row] + s_part[u_base + 3U][l_row];
            }
            float val = r_apply_act(g, act_type) * u;
            r_store_f32(out, tp * 32ULL + lane, out_dt, val);

            float amax = fabsf(val);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float o = __shfl_xor_sync(0xFFFFFFFFU, amax, off);
                if (o > amax) amax = o;
            }
            float d = amax * (1.0f / 127.0f);
            float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int32_t q = __float2int_rn(val * inv_d);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            int32_t sum_q = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum_q += __shfl_xor_sync(0xFFFFFFFFU, sum_q, off);
            }
            uint32_t b0 = static_cast<uint32_t>(q) & 0xFFU;
            uint32_t b1 = static_cast<uint32_t>(__shfl_xor_sync(0xFFFFFFFFU, q, 1)) & 0xFFU;
            uint32_t b2 = static_cast<uint32_t>(__shfl_xor_sync(0xFFFFFFFFU, q, 2)) & 0xFFU;
            uint32_t b3 = static_cast<uint32_t>(__shfl_xor_sync(0xFFFFFFFFU, q, 3)) & 0xFFU;
            if ((lane & 3U) == 0U) {
                out_q8_qs[tp * 8ULL + static_cast<uint64_t>(lane >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            if (lane == 0U) {
                out_q8_ds[tp] = make_float2(d, d * static_cast<float>(sum_q));
            }
        }
        if (tp + gridDim.x < num_pairs) __syncthreads();
    }
}

template <int Fmt, int NWARPS>
__device__ void mmvq_m1_repacked_multi_impl(
    const uint32_t* __restrict__ x_qs_u32,
    const float4* __restrict__ x_ds4,
    const uint8_t* __restrict__ w_repacked,
    RepackMMVQMultiOut mo,
    uint64_t K, uint64_t total_out,
    uint32_t out_dt
) {
    constexpr uint64_t TILE_BYTES = (Fmt == 0) ? REPACK_TILE_Q4K_BYTES :
                                    (Fmt == 1) ? REPACK_TILE_Q5K_BYTES :
                                    (Fmt == 2) ? REPACK_TILE_Q80_BYTES : REPACK_TILE_Q40_BYTES;
    __shared__ float s_part[NWARPS][16];
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint64_t num_sb = K >> 8;
    const uint64_t num_nt = total_out >> 4;

    for (uint64_t nt = blockIdx.x; nt < num_nt; nt += gridDim.x) {
        const uint8_t* tb = w_repacked + nt * num_sb * TILE_BYTES;
        float r0, r8;
        mmvq_repacked_dispatch_tile<Fmt>(x_qs_u32, x_ds4, tb, num_sb, wid, NWARPS, lane, r0, r8);
        if (tid_g == 0U) {
            s_part[wid][gid] = r0;
            s_part[wid][gid + 8U] = r8;
        }
        __syncthreads();
        if (wid == 0U && lane < 16U) {
            float sum = s_part[0][lane] + s_part[1][lane] + s_part[2][lane] + s_part[3][lane];
            if constexpr (NWARPS >= 8) {
                sum += s_part[4][lane] + s_part[5][lane] + s_part[6][lane] + s_part[7][lane];
            }
            if constexpr (NWARPS == 16) {
                sum += s_part[8][lane] + s_part[9][lane] + s_part[10][lane] + s_part[11][lane]
                     + s_part[12][lane] + s_part[13][lane] + s_part[14][lane] + s_part[15][lane];
            }
            uint64_t n = nt * 16ULL + lane;
            for (uint32_t seg = 0U; seg < mo.count; ++seg) {
                uint64_t off = mo.offsets[seg];
                uint64_t dim = mo.dims[seg];
                if (n >= off && n < off + dim) {
                    uint64_t local_n = n - off;
                    if (mo.has_bias && mo.bias_ptrs[seg] != 0ULL) {
                        sum += r_load_any_f32(reinterpret_cast<const uint8_t*>(mo.bias_ptrs[seg]), local_n, out_dt);
                    }
                    r_store_f32(reinterpret_cast<uint8_t*>(mo.out_ptrs[seg]), local_n, out_dt, sum);
                    break;
                }
            }
        }
        if (nt + gridDim.x < num_nt) __syncthreads();
    }
}

#define DEFINE_MMVQ_REPACKED(NAME, FMT) \
extern "C" __global__ __launch_bounds__(128, 8) void quant_mmvq_m1_repacked_##NAME( \
    const uint32_t* __restrict__ x_qs, const float4* __restrict__ x_ds4, const uint8_t* __restrict__ w, \
    const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, \
    uint64_t K, uint64_t N, uint32_t out_dt, uint32_t bias_dt, uint32_t has_bias, uint32_t act_type) { \
    mmvq_m1_repacked_impl<FMT, 4>(x_qs, x_ds4, w, bias, out, K, N, out_dt, bias_dt, has_bias, act_type); \
} \
extern "C" __global__ __launch_bounds__(256, 4) void quant_mmvq_m1_repacked_w8_##NAME( \
    const uint32_t* __restrict__ x_qs, const float4* __restrict__ x_ds4, const uint8_t* __restrict__ w, \
    const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, \
    uint64_t K, uint64_t N, uint32_t out_dt, uint32_t bias_dt, uint32_t has_bias, uint32_t act_type) { \
    mmvq_m1_repacked_impl<FMT, 8>(x_qs, x_ds4, w, bias, out, K, N, out_dt, bias_dt, has_bias, act_type); \
} \
extern "C" __global__ __launch_bounds__(512, 2) void quant_mmvq_m1_repacked_w16_##NAME( \
    const uint32_t* __restrict__ x_qs, const float4* __restrict__ x_ds4, const uint8_t* __restrict__ w, \
    const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, \
    uint64_t K, uint64_t N, uint32_t out_dt, uint32_t bias_dt, uint32_t has_bias, uint32_t act_type) { \
    mmvq_m1_repacked_impl<FMT, 16>(x_qs, x_ds4, w, bias, out, K, N, out_dt, bias_dt, has_bias, act_type); \
} \
extern "C" __global__ __launch_bounds__(128, 8) void quant_mmvq_m1_repacked_gated_##NAME( \
    const uint32_t* __restrict__ x_qs, const float4* __restrict__ x_ds4, const uint8_t* __restrict__ w, \
    uint8_t* __restrict__ out, uint64_t K, uint64_t half_dim, uint32_t out_dt, uint32_t act_type) { \
    mmvq_m1_repacked_gated_impl<FMT, 4>(x_qs, x_ds4, w, out, K, half_dim, out_dt, act_type); \
} \
extern "C" __global__ __launch_bounds__(256, 4) void quant_mmvq_m1_repacked_gated_w8_##NAME( \
    const uint32_t* __restrict__ x_qs, const float4* __restrict__ x_ds4, const uint8_t* __restrict__ w, \
    uint8_t* __restrict__ out, uint64_t K, uint64_t half_dim, uint32_t out_dt, uint32_t act_type) { \
    mmvq_m1_repacked_gated_impl<FMT, 8>(x_qs, x_ds4, w, out, K, half_dim, out_dt, act_type); \
} \
extern "C" __global__ __launch_bounds__(512, 2) void quant_mmvq_m1_repacked_gated_w16_##NAME( \
    const uint32_t* __restrict__ x_qs, const float4* __restrict__ x_ds4, const uint8_t* __restrict__ w, \
    uint8_t* __restrict__ out, uint64_t K, uint64_t half_dim, uint32_t out_dt, uint32_t act_type) { \
    mmvq_m1_repacked_gated_impl<FMT, 16>(x_qs, x_ds4, w, out, K, half_dim, out_dt, act_type); \
} \
extern "C" __global__ __launch_bounds__(128, 8) void quant_mmvq_m1_repacked_gated_q8_##NAME( \
    const uint32_t* __restrict__ x_qs, const float4* __restrict__ x_ds4, const uint8_t* __restrict__ w, \
    uint8_t* __restrict__ out, uint32_t* __restrict__ out_q8_qs, float2* __restrict__ out_q8_ds, \
    uint64_t K, uint64_t half_dim, uint32_t out_dt, uint32_t act_type) { \
    mmvq_m1_repacked_gated_q8_impl<FMT, 4>(x_qs, x_ds4, w, out, out_q8_qs, out_q8_ds, K, half_dim, out_dt, act_type); \
} \
extern "C" __global__ __launch_bounds__(256, 4) void quant_mmvq_m1_repacked_gated_q8_w8_##NAME( \
    const uint32_t* __restrict__ x_qs, const float4* __restrict__ x_ds4, const uint8_t* __restrict__ w, \
    uint8_t* __restrict__ out, uint32_t* __restrict__ out_q8_qs, float2* __restrict__ out_q8_ds, \
    uint64_t K, uint64_t half_dim, uint32_t out_dt, uint32_t act_type) { \
    mmvq_m1_repacked_gated_q8_impl<FMT, 8>(x_qs, x_ds4, w, out, out_q8_qs, out_q8_ds, K, half_dim, out_dt, act_type); \
} \
extern "C" __global__ __launch_bounds__(512, 2) void quant_mmvq_m1_repacked_gated_q8_w16_##NAME( \
    const uint32_t* __restrict__ x_qs, const float4* __restrict__ x_ds4, const uint8_t* __restrict__ w, \
    uint8_t* __restrict__ out, uint32_t* __restrict__ out_q8_qs, float2* __restrict__ out_q8_ds, \
    uint64_t K, uint64_t half_dim, uint32_t out_dt, uint32_t act_type) { \
    mmvq_m1_repacked_gated_q8_impl<FMT, 16>(x_qs, x_ds4, w, out, out_q8_qs, out_q8_ds, K, half_dim, out_dt, act_type); \
} \
extern "C" __global__ __launch_bounds__(128, 8) void quant_mmvq_m1_repacked_multi_##NAME( \
    const uint32_t* __restrict__ x_qs, const float4* __restrict__ x_ds4, const uint8_t* __restrict__ w, \
    RepackMMVQMultiOut mo, uint64_t K, uint64_t total_out, uint32_t out_dt) { \
    mmvq_m1_repacked_multi_impl<FMT, 4>(x_qs, x_ds4, w, mo, K, total_out, out_dt); \
} \
extern "C" __global__ __launch_bounds__(256, 4) void quant_mmvq_m1_repacked_multi_w8_##NAME( \
    const uint32_t* __restrict__ x_qs, const float4* __restrict__ x_ds4, const uint8_t* __restrict__ w, \
    RepackMMVQMultiOut mo, uint64_t K, uint64_t total_out, uint32_t out_dt) { \
    mmvq_m1_repacked_multi_impl<FMT, 8>(x_qs, x_ds4, w, mo, K, total_out, out_dt); \
} \
extern "C" __global__ __launch_bounds__(512, 2) void quant_mmvq_m1_repacked_multi_w16_##NAME( \
    const uint32_t* __restrict__ x_qs, const float4* __restrict__ x_ds4, const uint8_t* __restrict__ w, \
    RepackMMVQMultiOut mo, uint64_t K, uint64_t total_out, uint32_t out_dt) { \
    mmvq_m1_repacked_multi_impl<FMT, 16>(x_qs, x_ds4, w, mo, K, total_out, out_dt); \
}

DEFINE_MMVQ_REPACKED(q4_k, 0)
DEFINE_MMVQ_REPACKED(q5_k, 1)
DEFINE_MMVQ_REPACKED(q8_0, 2)
DEFINE_MMVQ_REPACKED(q4_0, 3)

// ============================================================================
// 6. Superblock-Parallel Tensor-Core "Nano" MMQ (M = 2..16, BN = 16 Macro-Tile)
//    Streams each 16x256 repacked weight macro-tile ONCE from DRAM via LDG.128
//    directly into registers (ZERO smem_A, ZERO smem_B, ZERO cp.async, ZERO
//    __syncthreads() in the K-loop) and executes mma.sync.m16n8k32 against
//    L1-resident SoA Q8_K (Q4_K/Q5_K) or Q8_1 (Q8_0/Q4_0) activations.
//    - BN = 16 naturally produces 416..544+ CTAs on LLM projections (saturating
//      all SMs with ZERO Split-K partial buffers and ZERO splitk_reduce launches).
//    - M_CAP = 8 skips upper-half A loads & halves SMEM for M = 2..8 (block=5, 8);
//      M_CAP = 16 covers M = 9..16 (block=16) in 16 registers total.
//    - Covers all 4 formats (Q4_K, Q5_K, Q8_0, Q4_0) and all 3 modes
//      (standalone, single-kernel gated MLP, single-kernel multi-output).
// ============================================================================

template <bool IsQ5K, int M_CAP>
__device__ __forceinline__ void mmq_repacked_nano_q4k_q5k_tile(
    const uint32_t* __restrict__ x_qs_u32,
    const float* __restrict__ x_d,
    const uint4* __restrict__ x_bsums,
    const uint8_t* __restrict__ w_tile_base,
    uint64_t K_u32,
    uint64_t num_sb,
    uint32_t M_actual,
    uint32_t wid, uint32_t nwarps,
    uint32_t lane,
    float (&acc)[2][4]
) {
    constexpr uint64_t TILE_BYTES = IsQ5K ? REPACK_TILE_Q5K_BYTES : REPACK_TILE_Q4K_BYTES;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint32_t c0_lo = tid_g * 2U;
    const uint32_t c0_hi = 8U + c0_lo;
    const bool r0_valid = (gid < M_actual);
    const bool r1_valid = (M_CAP > 8) && (gid + 8U < M_actual);

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        acc[ni][0] = 0.0f;
        acc[ni][1] = 0.0f;
        acc[ni][2] = 0.0f;
        acc[ni][3] = 0.0f;
    }

    for (uint64_t sb = wid; sb < num_sb; sb += nwarps) {
        const uint8_t* tb = w_tile_base + sb * TILE_BYTES;
        const uint32_t* dm_p = reinterpret_cast<const uint32_t*>(tb);
        const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(tb + 64U);
        const uint4* qs_p = reinterpret_cast<const uint4*>(tb + 256U);

        int32_t acc_i32[2][4];
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc_i32[ni][0] = 0;
            acc_i32[ni][1] = 0;
            acc_i32[ni][2] = 0;
            acc_i32[ni][3] = 0;
        }

        const uint64_t sb_k_u32 = sb * 64ULL;
        const uint32_t* xq_r0_sb = r0_valid ? (x_qs_u32 + static_cast<uint64_t>(gid) * K_u32 + sb_k_u32) : nullptr;
        const uint32_t* xq_r1_sb = r1_valid ? (x_qs_u32 + static_cast<uint64_t>(gid + 8U) * K_u32 + sb_k_u32) : nullptr;

        #pragma unroll 1
        for (uint32_t c = 0U; c < 4U; ++c) {
            uint4 q = qs_p[c * 32U + lane];
            uint32_t qh = 0U;
            if constexpr (IsQ5K) {
                qh = reinterpret_cast<const uint32_t*>(tb + 2304U)[c * 32U + lane];
            }
            const uint32_t sc_word_row = (c >> 1) * 16U;
            const uint32_t sc_base_shift = (c & 1U) * 16U;
            const uint32_t* sc_row = sc_p + sc_word_row;

            // kh = 0 (sub-block 2*c)
            {
                uint32_t a0 = 0U, a1 = 0U, a2 = 0U, a3 = 0U;
                const uint32_t off = c * 16U;
                if (r0_valid) {
                    a0 = xq_r0_sb[off + tid_g];
                    a2 = xq_r0_sb[off + 4U + tid_g];
                }
                if constexpr (M_CAP > 8) {
                    if (r1_valid) {
                        a1 = xq_r1_sb[off + tid_g];
                        a3 = xq_r1_sb[off + 4U + tid_g];
                    }
                }
                uint32_t b0 = q.x & 0x0F0F0F0FU;
                uint32_t b1 = (q.x >> 4) & 0x0F0F0F0FU;
                if constexpr (IsQ5K) {
                    b0 |= r_expand_q5_hi4(qh & 0xFU);
                    b1 |= r_expand_q5_hi4((qh >> 4) & 0xFU);
                }
                int32_t s0 = static_cast<int32_t>((sc_row[c0_lo] >> sc_base_shift) & 0x3FU);
                int32_t s1 = static_cast<int32_t>((sc_row[c0_lo + 1U] >> sc_base_shift) & 0x3FU);
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                r_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                acc_i32[0][0] += d0 * s0;
                acc_i32[0][1] += d1 * s1;
                if constexpr (M_CAP > 8) {
                    acc_i32[0][2] += d2 * s0;
                    acc_i32[0][3] += d3 * s1;
                }

                uint32_t b0_8 = q.y & 0x0F0F0F0FU;
                uint32_t b1_8 = (q.y >> 4) & 0x0F0F0F0FU;
                if constexpr (IsQ5K) {
                    b0_8 |= r_expand_q5_hi4((qh >> 8) & 0xFU);
                    b1_8 |= r_expand_q5_hi4((qh >> 12) & 0xFU);
                }
                int32_t s0_8 = static_cast<int32_t>((sc_row[c0_hi] >> sc_base_shift) & 0x3FU);
                int32_t s1_8 = static_cast<int32_t>((sc_row[c0_hi + 1U] >> sc_base_shift) & 0x3FU);
                d0 = 0; d1 = 0; d2 = 0; d3 = 0;
                r_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0_8, b1_8);
                acc_i32[1][0] += d0 * s0_8;
                acc_i32[1][1] += d1 * s1_8;
                if constexpr (M_CAP > 8) {
                    acc_i32[1][2] += d2 * s0_8;
                    acc_i32[1][3] += d3 * s1_8;
                }
            }

            // kh = 1 (sub-block 2*c + 1)
            {
                const uint32_t sc_shift = sc_base_shift + 8U;
                uint32_t a0 = 0U, a1 = 0U, a2 = 0U, a3 = 0U;
                const uint32_t off = c * 16U + 8U;
                if (r0_valid) {
                    a0 = xq_r0_sb[off + tid_g];
                    a2 = xq_r0_sb[off + 4U + tid_g];
                }
                if constexpr (M_CAP > 8) {
                    if (r1_valid) {
                        a1 = xq_r1_sb[off + tid_g];
                        a3 = xq_r1_sb[off + 4U + tid_g];
                    }
                }
                uint32_t b0 = q.z & 0x0F0F0F0FU;
                uint32_t b1 = (q.z >> 4) & 0x0F0F0F0FU;
                if constexpr (IsQ5K) {
                    b0 |= r_expand_q5_hi4((qh >> 16) & 0xFU);
                    b1 |= r_expand_q5_hi4((qh >> 20) & 0xFU);
                }
                int32_t s0 = static_cast<int32_t>((sc_row[c0_lo] >> sc_shift) & 0x3FU);
                int32_t s1 = static_cast<int32_t>((sc_row[c0_lo + 1U] >> sc_shift) & 0x3FU);
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                r_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                acc_i32[0][0] += d0 * s0;
                acc_i32[0][1] += d1 * s1;
                if constexpr (M_CAP > 8) {
                    acc_i32[0][2] += d2 * s0;
                    acc_i32[0][3] += d3 * s1;
                }

                uint32_t b0_8 = q.w & 0x0F0F0F0FU;
                uint32_t b1_8 = (q.w >> 4) & 0x0F0F0F0FU;
                if constexpr (IsQ5K) {
                    b0_8 |= r_expand_q5_hi4((qh >> 24) & 0xFU);
                    b1_8 |= r_expand_q5_hi4((qh >> 28) & 0xFU);
                }
                int32_t s0_8 = static_cast<int32_t>((sc_row[c0_hi] >> sc_shift) & 0x3FU);
                int32_t s1_8 = static_cast<int32_t>((sc_row[c0_hi + 1U] >> sc_shift) & 0x3FU);
                d0 = 0; d1 = 0; d2 = 0; d3 = 0;
                r_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0_8, b1_8);
                acc_i32[1][0] += d0 * s0_8;
                acc_i32[1][1] += d1 * s1_8;
                if constexpr (M_CAP > 8) {
                    acc_i32[1][2] += d2 * s0_8;
                    acc_i32[1][3] += d3 * s1_8;
                }
            }
        }

        // Once-per-256 superblock FP32 fold + hardware __dp2a min term.
        float xd0 = r0_valid ? x_d[static_cast<uint64_t>(gid) * num_sb + sb] : 0.0f;
        uint4 bs0 = r0_valid ? x_bsums[static_cast<uint64_t>(gid) * num_sb + sb] : make_uint4(0U, 0U, 0U, 0U);
        float xd1 = 0.0f;
        uint4 bs1 = make_uint4(0U, 0U, 0U, 0U);
        if constexpr (M_CAP > 8) {
            if (r1_valid) {
                xd1 = x_d[static_cast<uint64_t>(gid + 8U) * num_sb + sb];
                bs1 = x_bsums[static_cast<uint64_t>(gid + 8U) * num_sb + sb];
            }
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            uint32_t col0 = static_cast<uint32_t>(sub * 8U) + c0_lo;
            uint32_t col1 = col0 + 1U;
            uint32_t dm0 = dm_p[col0];
            uint32_t dm1 = dm_p[col1];
            float d_c0 = f16_to_f32(static_cast<uint16_t>(dm0 & 0xFFFFU));
            float m_c0 = -f16_to_f32(static_cast<uint16_t>(dm0 >> 16));
            float d_c1 = f16_to_f32(static_cast<uint16_t>(dm1 & 0xFFFFU));
            float m_c1 = -f16_to_f32(static_cast<uint16_t>(dm1 >> 16));
            uint32_t mn0_lo, mn0_hi, mn1_lo, mn1_hi;
            r_decode_predecoded_mins(sc_p[col0], sc_p[16U + col0], sc_p[32U + col0], mn0_lo, mn0_hi);
            r_decode_predecoded_mins(sc_p[col1], sc_p[16U + col1], sc_p[32U + col1], mn1_lo, mn1_hi);

            int32_t min00 = r_dp2a_8x(bs0, mn0_lo, mn0_hi);
            int32_t min01 = r_dp2a_8x(bs0, mn1_lo, mn1_hi);
            acc[sub][0] = fmaf(xd0, fmaf(d_c0, __int2float_rn(acc_i32[sub][0]), m_c0 * __int2float_rn(min00)), acc[sub][0]);
            acc[sub][1] = fmaf(xd0, fmaf(d_c1, __int2float_rn(acc_i32[sub][1]), m_c1 * __int2float_rn(min01)), acc[sub][1]);
            if constexpr (M_CAP > 8) {
                int32_t min10 = r_dp2a_8x(bs1, mn0_lo, mn0_hi);
                int32_t min11 = r_dp2a_8x(bs1, mn1_lo, mn1_hi);
                acc[sub][2] = fmaf(xd1, fmaf(d_c0, __int2float_rn(acc_i32[sub][2]), m_c0 * __int2float_rn(min10)), acc[sub][2]);
                acc[sub][3] = fmaf(xd1, fmaf(d_c1, __int2float_rn(acc_i32[sub][3]), m_c1 * __int2float_rn(min11)), acc[sub][3]);
            }
        }
    }
}

template <bool IsQ80, int M_CAP>
__device__ __forceinline__ void mmq_repacked_nano_q80_q40_tile(
    const uint32_t* __restrict__ x_qs_u32,
    const RepackXQ8Meta* __restrict__ x_meta,
    const uint8_t* __restrict__ w_tile_base,
    uint64_t K_u32,
    uint64_t num_k32,
    uint64_t num_sb,
    uint32_t M_actual,
    uint32_t wid, uint32_t nwarps,
    uint32_t lane,
    float (&acc)[2][4]
) {
    constexpr uint64_t TILE_BYTES = IsQ80 ? REPACK_TILE_Q80_BYTES : REPACK_TILE_Q40_BYTES;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint32_t c0_lo = tid_g * 2U;
    const uint32_t c0_hi = 8U + c0_lo;
    const bool r0_valid = (gid < M_actual);
    const bool r1_valid = (M_CAP > 8) && (gid + 8U < M_actual);

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        acc[ni][0] = 0.0f;
        acc[ni][1] = 0.0f;
        acc[ni][2] = 0.0f;
        acc[ni][3] = 0.0f;
    }

    for (uint64_t sb = wid; sb < num_sb; sb += nwarps) {
        const uint8_t* tb = w_tile_base + sb * TILE_BYTES;
        const uint16_t* d_p = reinterpret_cast<const uint16_t*>(tb);
        const uint4* qs_p = reinterpret_cast<const uint4*>(tb + 256U);
        const uint64_t sb_k_u32 = sb * 64ULL;
        const uint64_t sb_k32 = sb * 8ULL;
        const uint32_t* xq_r0_sb = r0_valid ? (x_qs_u32 + static_cast<uint64_t>(gid) * K_u32 + sb_k_u32) : nullptr;
        const uint32_t* xq_r1_sb = r1_valid ? (x_qs_u32 + static_cast<uint64_t>(gid + 8U) * K_u32 + sb_k_u32) : nullptr;
        const RepackXQ8Meta* xm_r0 = r0_valid ? (x_meta + static_cast<uint64_t>(gid) * num_k32 + sb_k32) : nullptr;
        const RepackXQ8Meta* xm_r1 = r1_valid ? (x_meta + static_cast<uint64_t>(gid + 8U) * num_k32 + sb_k32) : nullptr;

        #pragma unroll 1
        for (uint32_t c = 0U; c < 4U; ++c) {
            uint4 q4_packed;
            if constexpr (!IsQ80) {
                q4_packed = qs_p[c * 32U + lane];
            }
            #pragma unroll
            for (uint32_t kh = 0U; kh < 2U; ++kh) {
                const uint32_t k_sub = c * 2U + kh;
                const uint32_t off = k_sub * 8U;
                uint32_t a0 = 0U, a1 = 0U, a2 = 0U, a3 = 0U;
                float xd0 = 0.0f, xd1 = 0.0f;
                if (r0_valid) {
                    a0 = xq_r0_sb[off + tid_g];
                    a2 = xq_r0_sb[off + 4U + tid_g];
                    xd0 = xm_r0[k_sub].d;
                }
                if constexpr (M_CAP > 8) {
                    if (r1_valid) {
                        a1 = xq_r1_sb[off + tid_g];
                        a3 = xq_r1_sb[off + 4U + tid_g];
                        xd1 = xm_r1[k_sub].d;
                    }
                }
                uint32_t b0_0, b1_0, b0_1, b1_1;
                if constexpr (IsQ80) {
                    uint4 q8 = qs_p[k_sub * 32U + lane];
                    b0_0 = q8.x; b1_0 = q8.y;
                    b0_1 = q8.z; b1_1 = q8.w;
                } else {
                    uint32_t w0 = (kh == 0U) ? q4_packed.x : q4_packed.z;
                    uint32_t w1 = (kh == 0U) ? q4_packed.y : q4_packed.w;
                    b0_0 = __vsub4(w0 & 0x0F0F0F0FU, 0x08080808U);
                    b1_0 = __vsub4((w0 >> 4) & 0x0F0F0F0FU, 0x08080808U);
                    b0_1 = __vsub4(w1 & 0x0F0F0F0FU, 0x08080808U);
                    b1_1 = __vsub4((w1 >> 4) & 0x0F0F0F0FU, 0x08080808U);
                }

                const uint16_t* d_row = d_p + k_sub * 16U;
                {
                    float wd0 = f16_to_f32(d_row[c0_lo]);
                    float wd1 = f16_to_f32(d_row[c0_lo + 1U]);
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    r_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b1_0);
                    acc[0][0] = fmaf(xd0 * wd0, __int2float_rn(d0), acc[0][0]);
                    acc[0][1] = fmaf(xd0 * wd1, __int2float_rn(d1), acc[0][1]);
                    if constexpr (M_CAP > 8) {
                        acc[0][2] = fmaf(xd1 * wd0, __int2float_rn(d2), acc[0][2]);
                        acc[0][3] = fmaf(xd1 * wd1, __int2float_rn(d3), acc[0][3]);
                    }
                }
                {
                    float wd0 = f16_to_f32(d_row[c0_hi]);
                    float wd1 = f16_to_f32(d_row[c0_hi + 1U]);
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    r_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0_1, b1_1);
                    acc[1][0] = fmaf(xd0 * wd0, __int2float_rn(d0), acc[1][0]);
                    acc[1][1] = fmaf(xd0 * wd1, __int2float_rn(d1), acc[1][1]);
                    if constexpr (M_CAP > 8) {
                        acc[1][2] = fmaf(xd1 * wd0, __int2float_rn(d2), acc[1][2]);
                        acc[1][3] = fmaf(xd1 * wd1, __int2float_rn(d3), acc[1][3]);
                    }
                }
            }
        }
    }
}

template <int Fmt, int NWARPS, int M_CAP>
__device__ __forceinline__ void nano_scatter_to_smem(
    float (&s_part)[NWARPS][M_CAP][16],
    const float (&acc)[2][4],
    uint32_t wid, uint32_t gid, uint32_t tid_g
) {
    const uint32_t c0 = tid_g * 2U;
    s_part[wid][gid][c0]      = acc[0][0];
    s_part[wid][gid][c0 + 1U] = acc[0][1];
    s_part[wid][gid][8U + c0] = acc[1][0];
    s_part[wid][gid][9U + c0] = acc[1][1];
    if constexpr (M_CAP > 8) {
        s_part[wid][gid + 8U][c0]      = acc[0][2];
        s_part[wid][gid + 8U][c0 + 1U] = acc[0][3];
        s_part[wid][gid + 8U][8U + c0] = acc[1][2];
        s_part[wid][gid + 8U][9U + c0] = acc[1][3];
    }
}

template <int Fmt, int NWARPS, int M_CAP>
__device__ void mmq_repacked_nano_impl(
    const uint32_t* __restrict__ x_qs_u32,
    const void* __restrict__ x_meta0,
    const void* __restrict__ x_meta1,
    const uint8_t* __restrict__ w_repacked,
    const uint8_t* __restrict__ bias,
    uint8_t* __restrict__ out,
    uint64_t M_actual_64, uint64_t K, uint64_t N,
    uint32_t out_dt, uint32_t bias_dt, uint32_t has_bias, uint32_t act_type
) {
    constexpr uint64_t TILE_BYTES = (Fmt == 0) ? REPACK_TILE_Q4K_BYTES :
                                    (Fmt == 1) ? REPACK_TILE_Q5K_BYTES :
                                    (Fmt == 2) ? REPACK_TILE_Q80_BYTES : REPACK_TILE_Q40_BYTES;
    __shared__ float s_part[NWARPS][M_CAP][16];
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint32_t M_actual = static_cast<uint32_t>(M_actual_64);
    const uint64_t K_u32 = K >> 2;
    const uint64_t num_k32 = K >> 5;
    const uint64_t num_sb = K >> 8;
    const uint64_t num_nt = N >> 4;
    const uint32_t total_out_tile = M_actual * 16U;

    for (uint64_t nt = blockIdx.x; nt < num_nt; nt += gridDim.x) {
        const uint8_t* tb = w_repacked + nt * num_sb * TILE_BYTES;
        float acc[2][4];
        if constexpr (Fmt == 0) {
            mmq_repacked_nano_q4k_q5k_tile<false, M_CAP>(x_qs_u32, static_cast<const float*>(x_meta0), static_cast<const uint4*>(x_meta1), tb, K_u32, num_sb, M_actual, wid, NWARPS, lane, acc);
        } else if constexpr (Fmt == 1) {
            mmq_repacked_nano_q4k_q5k_tile<true, M_CAP>(x_qs_u32, static_cast<const float*>(x_meta0), static_cast<const uint4*>(x_meta1), tb, K_u32, num_sb, M_actual, wid, NWARPS, lane, acc);
        } else if constexpr (Fmt == 2) {
            mmq_repacked_nano_q80_q40_tile<true, M_CAP>(x_qs_u32, static_cast<const RepackXQ8Meta*>(x_meta0), tb, K_u32, num_k32, num_sb, M_actual, wid, NWARPS, lane, acc);
        } else {
            mmq_repacked_nano_q80_q40_tile<false, M_CAP>(x_qs_u32, static_cast<const RepackXQ8Meta*>(x_meta0), tb, K_u32, num_k32, num_sb, M_actual, wid, NWARPS, lane, acc);
        }
        nano_scatter_to_smem<Fmt, NWARPS, M_CAP>(s_part, acc, wid, gid, tid_g);
        __syncthreads();
        for (uint32_t idx = threadIdx.x; idx < total_out_tile; idx += static_cast<uint32_t>(NWARPS * 32)) {
            uint32_t m = idx >> 4;
            uint32_t r = idx & 15U;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0U; w < static_cast<uint32_t>(NWARPS); ++w) {
                sum += s_part[w][m][r];
            }
            uint64_t n = nt * 16ULL + r;
            if (has_bias) sum += r_load_any_f32(bias, n, bias_dt);
            if (act_type != RACT_NONE) sum = r_apply_act(sum, act_type);
            r_store_f32(out, static_cast<uint64_t>(m) * N + n, out_dt, sum);
        }
        if (nt + gridDim.x < num_nt) __syncthreads();
    }
}

template <int Fmt, int NWARPS, int M_CAP>
__device__ void mmq_repacked_nano_gated_impl(
    const uint32_t* __restrict__ x_qs_u32,
    const void* __restrict__ x_meta0,
    const void* __restrict__ x_meta1,
    const uint8_t* __restrict__ w_repacked,
    uint8_t* __restrict__ out,
    uint64_t M_actual_64, uint64_t K, uint64_t half_dim,
    uint32_t out_dt, uint32_t act_type
) {
    constexpr uint64_t TILE_BYTES = (Fmt == 0) ? REPACK_TILE_Q4K_BYTES :
                                    (Fmt == 1) ? REPACK_TILE_Q5K_BYTES :
                                    (Fmt == 2) ? REPACK_TILE_Q80_BYTES : REPACK_TILE_Q40_BYTES;
    constexpr uint32_t HALF_W = NWARPS >> 1;
    __shared__ float s_part[NWARPS][M_CAP][16];
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint32_t local_wid = wid & (HALF_W - 1U);
    const uint32_t is_up = wid / HALF_W;
    const uint32_t M_actual = static_cast<uint32_t>(M_actual_64);
    const uint64_t K_u32 = K >> 2;
    const uint64_t num_k32 = K >> 5;
    const uint64_t num_sb = K >> 8;
    const uint64_t num_nt = half_dim >> 4;
    const uint32_t total_out_tile = M_actual * 16U;
    const uint8_t* w_half_base = is_up ? (w_repacked + num_nt * num_sb * TILE_BYTES) : w_repacked;

    for (uint64_t nt = blockIdx.x; nt < num_nt; nt += gridDim.x) {
        const uint8_t* tb = w_half_base + nt * num_sb * TILE_BYTES;
        float acc[2][4];
        if constexpr (Fmt == 0) {
            mmq_repacked_nano_q4k_q5k_tile<false, M_CAP>(x_qs_u32, static_cast<const float*>(x_meta0), static_cast<const uint4*>(x_meta1), tb, K_u32, num_sb, M_actual, local_wid, HALF_W, lane, acc);
        } else if constexpr (Fmt == 1) {
            mmq_repacked_nano_q4k_q5k_tile<true, M_CAP>(x_qs_u32, static_cast<const float*>(x_meta0), static_cast<const uint4*>(x_meta1), tb, K_u32, num_sb, M_actual, local_wid, HALF_W, lane, acc);
        } else if constexpr (Fmt == 2) {
            mmq_repacked_nano_q80_q40_tile<true, M_CAP>(x_qs_u32, static_cast<const RepackXQ8Meta*>(x_meta0), tb, K_u32, num_k32, num_sb, M_actual, local_wid, HALF_W, lane, acc);
        } else {
            mmq_repacked_nano_q80_q40_tile<false, M_CAP>(x_qs_u32, static_cast<const RepackXQ8Meta*>(x_meta0), tb, K_u32, num_k32, num_sb, M_actual, local_wid, HALF_W, lane, acc);
        }
        nano_scatter_to_smem<Fmt, NWARPS, M_CAP>(s_part, acc, wid, gid, tid_g);
        __syncthreads();
        for (uint32_t idx = threadIdx.x; idx < total_out_tile; idx += static_cast<uint32_t>(NWARPS * 32)) {
            uint32_t m = idx >> 4;
            uint32_t r = idx & 15U;
            float g = 0.0f, u = 0.0f;
            #pragma unroll
            for (uint32_t w = 0U; w < HALF_W; ++w) {
                g += s_part[w][m][r];
                u += s_part[HALF_W + w][m][r];
            }
            r_store_f32(out, static_cast<uint64_t>(m) * half_dim + nt * 16ULL + r, out_dt, r_apply_act(g, act_type) * u);
        }
        if (nt + gridDim.x < num_nt) __syncthreads();
    }
}

template <int Fmt, int NWARPS, int M_CAP>
__device__ void mmq_repacked_nano_multi_impl(
    const uint32_t* __restrict__ x_qs_u32,
    const void* __restrict__ x_meta0,
    const void* __restrict__ x_meta1,
    const uint8_t* __restrict__ w_repacked,
    RepackMMVQMultiOut mo,
    uint64_t M_actual_64, uint64_t K, uint64_t total_out,
    uint32_t out_dt
) {
    constexpr uint64_t TILE_BYTES = (Fmt == 0) ? REPACK_TILE_Q4K_BYTES :
                                    (Fmt == 1) ? REPACK_TILE_Q5K_BYTES :
                                    (Fmt == 2) ? REPACK_TILE_Q80_BYTES : REPACK_TILE_Q40_BYTES;
    __shared__ float s_part[NWARPS][M_CAP][16];
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint32_t M_actual = static_cast<uint32_t>(M_actual_64);
    const uint64_t K_u32 = K >> 2;
    const uint64_t num_k32 = K >> 5;
    const uint64_t num_sb = K >> 8;
    const uint64_t num_nt = total_out >> 4;
    const uint32_t total_out_tile = M_actual * 16U;

    for (uint64_t nt = blockIdx.x; nt < num_nt; nt += gridDim.x) {
        const uint8_t* tb = w_repacked + nt * num_sb * TILE_BYTES;
        float acc[2][4];
        if constexpr (Fmt == 0) {
            mmq_repacked_nano_q4k_q5k_tile<false, M_CAP>(x_qs_u32, static_cast<const float*>(x_meta0), static_cast<const uint4*>(x_meta1), tb, K_u32, num_sb, M_actual, wid, NWARPS, lane, acc);
        } else if constexpr (Fmt == 1) {
            mmq_repacked_nano_q4k_q5k_tile<true, M_CAP>(x_qs_u32, static_cast<const float*>(x_meta0), static_cast<const uint4*>(x_meta1), tb, K_u32, num_sb, M_actual, wid, NWARPS, lane, acc);
        } else if constexpr (Fmt == 2) {
            mmq_repacked_nano_q80_q40_tile<true, M_CAP>(x_qs_u32, static_cast<const RepackXQ8Meta*>(x_meta0), tb, K_u32, num_k32, num_sb, M_actual, wid, NWARPS, lane, acc);
        } else {
            mmq_repacked_nano_q80_q40_tile<false, M_CAP>(x_qs_u32, static_cast<const RepackXQ8Meta*>(x_meta0), tb, K_u32, num_k32, num_sb, M_actual, wid, NWARPS, lane, acc);
        }
        nano_scatter_to_smem<Fmt, NWARPS, M_CAP>(s_part, acc, wid, gid, tid_g);
        __syncthreads();
        for (uint32_t idx = threadIdx.x; idx < total_out_tile; idx += static_cast<uint32_t>(NWARPS * 32)) {
            uint32_t m = idx >> 4;
            uint32_t r = idx & 15U;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0U; w < static_cast<uint32_t>(NWARPS); ++w) {
                sum += s_part[w][m][r];
            }
            uint64_t n = nt * 16ULL + r;
            for (uint32_t seg = 0U; seg < mo.count; ++seg) {
                uint64_t off = mo.offsets[seg];
                uint64_t dim = mo.dims[seg];
                if (n >= off && n < off + dim) {
                    uint64_t local_n = n - off;
                    if (mo.has_bias && mo.bias_ptrs[seg] != 0ULL) {
                        sum += r_load_any_f32(reinterpret_cast<const uint8_t*>(mo.bias_ptrs[seg]), local_n, out_dt);
                    }
                    r_store_f32(reinterpret_cast<uint8_t*>(mo.out_ptrs[seg]), static_cast<uint64_t>(m) * dim + local_n, out_dt, sum);
                    break;
                }
            }
        }
        if (nt + gridDim.x < num_nt) __syncthreads();
    }
}

#define DEFINE_MMQ_NANO_M8(NAME, FMT) \
extern "C" __global__ __launch_bounds__(256, 4) void quant_mmq_repacked_nano_m8_##NAME( \
    const uint32_t* __restrict__ x_qs, const void* __restrict__ x_m0, const void* __restrict__ x_m1, \
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, \
    uint64_t M, uint64_t K, uint64_t N, uint32_t out_dt, uint32_t bias_dt, uint32_t has_bias, uint32_t act_type) { \
    mmq_repacked_nano_impl<FMT, 8, 8>(x_qs, x_m0, x_m1, w, bias, out, M, K, N, out_dt, bias_dt, has_bias, act_type); \
} \
extern "C" __global__ __launch_bounds__(256, 4) void quant_mmq_repacked_nano_m8_gated_##NAME( \
    const uint32_t* __restrict__ x_qs, const void* __restrict__ x_m0, const void* __restrict__ x_m1, \
    const uint8_t* __restrict__ w, uint8_t* __restrict__ out, \
    uint64_t M, uint64_t K, uint64_t half_dim, uint32_t out_dt, uint32_t act_type) { \
    mmq_repacked_nano_gated_impl<FMT, 8, 8>(x_qs, x_m0, x_m1, w, out, M, K, half_dim, out_dt, act_type); \
} \
extern "C" __global__ __launch_bounds__(256, 4) void quant_mmq_repacked_nano_m8_multi_##NAME( \
    const uint32_t* __restrict__ x_qs, const void* __restrict__ x_m0, const void* __restrict__ x_m1, \
    const uint8_t* __restrict__ w, RepackMMVQMultiOut mo, \
    uint64_t M, uint64_t K, uint64_t total_out, uint32_t out_dt) { \
    mmq_repacked_nano_multi_impl<FMT, 8, 8>(x_qs, x_m0, x_m1, w, mo, M, K, total_out, out_dt); \
}

DEFINE_MMQ_NANO_M8(q4_k, 0)
DEFINE_MMQ_NANO_M8(q5_k, 1)
DEFINE_MMQ_NANO_M8(q8_0, 2)
DEFINE_MMQ_NANO_M8(q4_0, 3)
