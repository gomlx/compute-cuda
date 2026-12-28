// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Fused multi-head causal linear attention and gated delta-rule CUDA kernels
// (Simple Linear Attention, Mamba-2/SSD, GLA, DeltaNet, Gated DeltaNet, KDA).
//
// Features:
//   - Specialized zero-barrier, zero-shared-memory register-resident kernels for
//     head_k_dim in {32, 64, 128, 256} (2 warps/block = 8 Dv columns/block,
//     8 lanes/column, 128-bit/64-bit coalesced vector loads of Q/K, warp-broadcast
//     scalar g/beta, and fused on-the-fly Q/K L2 normalization).
//   - General fallback kernels for arbitrary head_k_dim and Float64 precision.
//   - Zero-copy GVA head indexing (both interleaved and tiled KV head layouts),
//     both BSHD and BHSD tensor layouts, optional InitialState, and optional FinalState.

#include "common.cuh"

// DType codes matching ptx.LinearAttnDTypeCode in internal/ptx/linear_attn_specs.go.
#define LA_DT_F32  0U
#define LA_DT_F64  1U
#define LA_DT_F16  2U
#define LA_DT_BF16 3U

// LinearAttnSpec matches ptx.LinearAttnSpec in internal/ptx/linear_attn_specs.go (104 bytes, 8-byte aligned).
struct LinearAttnSpec {
    uint64_t B;
    uint64_t S;
    uint64_t num_k_heads;
    uint64_t num_v_heads;
    uint64_t head_k_dim;
    uint64_t head_v_dim;
    float    query_scale_f32;
    uint32_t is_bshd;            // 1 = BSHD, 0 = BHSD
    uint32_t qkv_dt;             // LA_DT_*
    uint32_t g_dt;               // LA_DT_*
    uint32_t beta_dt;            // LA_DT_*
    uint32_t state_dt;           // LA_DT_*
    uint32_t decay_mode;         // 0=none, 1=scalar [B,S,H], 2=channel [B,S,H,Dk]
    uint32_t has_beta;           // 0 or 1
    uint32_t has_init_state;     // 0 or 1
    uint32_t use_qk_l2_norm;     // 0 or 1
    uint32_t tiled_kv_heads;     // 0=interleaved, 1=tiled
    uint32_t return_final_state; // 0 or 1
    double   query_scale_f64;
};
static_assert(sizeof(LinearAttnSpec) == 104, "LinearAttnSpec size mismatch");

__device__ __forceinline__ float la_load_f32(const uint8_t* __restrict__ ptr, uint64_t idx, uint32_t dt) {
    switch (dt) {
        case LA_DT_F32:
            return reinterpret_cast<const float*>(ptr)[idx];
        case LA_DT_F16:
            return f16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
        case LA_DT_BF16:
            return bf16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
        case LA_DT_F64:
            return static_cast<float>(reinterpret_cast<const double*>(ptr)[idx]);
        default:
            return 0.0f;
    }
}

__device__ __forceinline__ double la_load_f64(const uint8_t* __restrict__ ptr, uint64_t idx, uint32_t dt) {
    switch (dt) {
        case LA_DT_F64:
            return reinterpret_cast<const double*>(ptr)[idx];
        case LA_DT_F32:
            return static_cast<double>(reinterpret_cast<const float*>(ptr)[idx]);
        case LA_DT_F16:
            return static_cast<double>(f16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]));
        case LA_DT_BF16:
            return static_cast<double>(bf16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]));
        default:
            return 0.0;
    }
}

__device__ __forceinline__ void la_store_f32(uint8_t* __restrict__ ptr, uint64_t idx, uint32_t dt, float v) {
    switch (dt) {
        case LA_DT_F32:
            reinterpret_cast<float*>(ptr)[idx] = v;
            break;
        case LA_DT_F16:
            reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_f16(v);
            break;
        case LA_DT_BF16:
            reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16(v);
            break;
        case LA_DT_F64:
            reinterpret_cast<double*>(ptr)[idx] = static_cast<double>(v);
            break;
    }
}

__device__ __forceinline__ float la_reduce_sum_8(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 1);
    return v;
}

__device__ __forceinline__ float la_reduce_sum_32(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 1);
    return v;
}

__device__ __forceinline__ double la_reduce_sum_32_f64(double v) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 1);
    return v;
}

// ============================================================================
// 1. Register-Resident Specialized Recurrent Kernel (DK in {32, 64, 128, 256})
// ============================================================================
// Block: (32, 2, 1) = 64 threads (2 warps, 4 cols/warp = 8 Dv columns/block).
// Grid:  (num_v_heads, B, ceil(Dv / 8)).
// Zero shared memory and zero __syncthreads(): each 8-lane column segment holds
// all DK elements in 4-element contiguous vector chunks (row = g*32 + lane_in_col*4 + c),
// so every 8-lane group issues coalesced 128-bit (F32) or 64-bit (F16/BF16) loads
// hitting L1 broadcast across warps, and computes Q/K L2 norms via 8-lane warp shuffles.

template <uint32_t DT>
__device__ __forceinline__ void la_load_vec4_typed(const uint8_t* __restrict__ ptr, uint64_t base_elem, float out[4]) {
    if constexpr (DT == LA_DT_F32) {
        const float4 v = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(ptr) + base_elem);
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = v.w;
    } else if constexpr (DT == LA_DT_F16) {
        const uint2 v = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(ptr) + base_elem);
        out[0] = f16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFU));
        out[1] = f16_to_f32(static_cast<uint16_t>(v.x >> 16));
        out[2] = f16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFU));
        out[3] = f16_to_f32(static_cast<uint16_t>(v.y >> 16));
    } else if constexpr (DT == LA_DT_BF16) {
        const uint2 v = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(ptr) + base_elem);
        out[0] = bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFU));
        out[1] = bf16_to_f32(static_cast<uint16_t>(v.x >> 16));
        out[2] = bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFU));
        out[3] = bf16_to_f32(static_cast<uint16_t>(v.y >> 16));
    } else {
        const double* dp = reinterpret_cast<const double*>(ptr) + base_elem;
        out[0] = static_cast<float>(dp[0]);
        out[1] = static_cast<float>(dp[1]);
        out[2] = static_cast<float>(dp[2]);
        out[3] = static_cast<float>(dp[3]);
    }
}

__device__ __forceinline__ void la_load_vec4_dyn(const uint8_t* __restrict__ ptr, uint64_t base_elem, uint32_t dt, float out[4]) {
    switch (dt) {
        case LA_DT_F32:
            la_load_vec4_typed<LA_DT_F32>(ptr, base_elem, out);
            break;
        case LA_DT_F16:
            la_load_vec4_typed<LA_DT_F16>(ptr, base_elem, out);
            break;
        case LA_DT_BF16:
            la_load_vec4_typed<LA_DT_BF16>(ptr, base_elem, out);
            break;
        default:
            la_load_vec4_typed<LA_DT_F64>(ptr, base_elem, out);
            break;
    }
}

template <uint32_t DT>
__device__ __forceinline__ float la_load_scalar_typed(const uint8_t* __restrict__ ptr, uint64_t idx) {
    if constexpr (DT == LA_DT_F32) {
        return reinterpret_cast<const float*>(ptr)[idx];
    } else if constexpr (DT == LA_DT_F16) {
        return f16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    } else if constexpr (DT == LA_DT_BF16) {
        return bf16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    } else {
        return static_cast<float>(reinterpret_cast<const double*>(ptr)[idx]);
    }
}

template <uint32_t DT>
__device__ __forceinline__ void la_store_scalar_typed(uint8_t* __restrict__ ptr, uint64_t idx, float v) {
    if constexpr (DT == LA_DT_F32) {
        reinterpret_cast<float*>(ptr)[idx] = v;
    } else if constexpr (DT == LA_DT_F16) {
        reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_f16(v);
    } else if constexpr (DT == LA_DT_BF16) {
        reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16(v);
    } else {
        reinterpret_cast<double*>(ptr)[idx] = static_cast<double>(v);
    }
}

// Fast-path Gated DeltaNet loop (scalar log-decay + beta delta rule), specialized on
// QKV dtype and USE_NORM so there are zero runtime dtype switches or block barriers.
template <int DK, uint32_t QKV_DT, bool USE_NORM>
__device__ __forceinline__ void la_loop_gdn_fast(
    float (&s_shard)[DK / 8],
    const uint8_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_ptr,
    const uint8_t* __restrict__ v_ptr,
    const uint8_t* __restrict__ g_ptr,
    const uint8_t* __restrict__ beta_ptr,
    uint8_t* __restrict__ out_ptr,
    uint64_t S,
    uint64_t qk_base, uint64_t qk_stride_t,
    uint64_t vo_base, uint64_t vo_stride_t,
    uint64_t gb_base, uint64_t gb_stride_t,
    uint64_t col, bool col_valid,
    uint32_t lane, uint32_t lane_in_col, uint32_t seg_leader,
    uint32_t g_dt, uint32_t beta_dt,
    float q_scale
) {
    constexpr int ROWS_PER_LANE = DK / 8;
    constexpr int VGROUPS = ROWS_PER_LANE / 4;

    uint64_t qk_off = qk_base + static_cast<uint64_t>(lane_in_col) * 4ULL;
    uint64_t vo_off = vo_base + col;
    uint64_t gb_off = gb_base;

    for (uint64_t t = 0ULL; t < S; ++t) {
        // Compute exp(g) and load beta once per warp (lane 0) and broadcast.
        float g_val = 0.0f;
        float beta_val = 0.0f;
        if (lane == 0U) {
            g_val = expf(la_load_f32(g_ptr, gb_off, g_dt));
            beta_val = la_load_f32(beta_ptr, gb_off, beta_dt);
        }
        g_val = __shfl_sync(0xFFFFFFFFU, g_val, 0);
        beta_val = __shfl_sync(0xFFFFFFFFU, beta_val, 0);

        float v_col = 0.0f;
        if (lane_in_col == 0U && col_valid) {
            v_col = la_load_scalar_typed<QKV_DT>(v_ptr, vo_off);
        }
        v_col = __shfl_sync(0xFFFFFFFFU, v_col, static_cast<int>(seg_leader));

        float k_reg[ROWS_PER_LANE];
        float k_sq = 0.0f;
        float kv_shard = 0.0f;

        #pragma unroll
        for (int g = 0; g < VGROUPS; ++g) {
            const uint64_t off = qk_off + static_cast<uint64_t>(g) * 32ULL;
            float kv4[4];
            la_load_vec4_typed<QKV_DT>(k_ptr, off, kv4);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int r = g * 4 + c;
                k_reg[r] = kv4[c];
                if constexpr (USE_NORM) {
                    k_sq = fmaf(kv4[c], kv4[c], k_sq);
                }
                kv_shard = fmaf(s_shard[r], kv4[c], kv_shard);
            }
        }

        float inv_k = 1.0f;
        if constexpr (USE_NORM) {
            inv_k = rsqrtf(la_reduce_sum_8(k_sq) + 1e-6f);
        }

        // Using k_norm = inv_k * k_raw avoids multiplying all k_reg[r] by inv_k:
        // kv_col = inv_k * (S^T @ k_raw), S_new = g * S + k_raw * (delta_col * inv_k).
        const float kv_col = la_reduce_sum_8(kv_shard) * inv_k;
        const float delta_scaled = (v_col - g_val * kv_col) * beta_val * inv_k;

        // Stream Q in 4-element chunks while updating S to avoid holding q_reg[ROWS_PER_LANE]
        // live alongside k_reg[ROWS_PER_LANE] (cuts register pressure and raises SM occupancy).
        float q_sq = 0.0f;
        float out_shard = 0.0f;
        #pragma unroll
        for (int g = 0; g < VGROUPS; ++g) {
            const uint64_t off = qk_off + static_cast<uint64_t>(g) * 32ULL;
            float qv4[4];
            la_load_vec4_typed<QKV_DT>(q_ptr, off, qv4);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int r = g * 4 + c;
                const float s_new = fmaf(g_val, s_shard[r], k_reg[r] * delta_scaled);
                s_shard[r] = s_new;
                if constexpr (USE_NORM) {
                    q_sq = fmaf(qv4[c], qv4[c], q_sq);
                }
                out_shard = fmaf(s_new, qv4[c], out_shard);
            }
        }

        float inv_q = q_scale;
        if constexpr (USE_NORM) {
            inv_q = q_scale * rsqrtf(la_reduce_sum_8(q_sq) + 1e-6f);
        }

        const float out_col = la_reduce_sum_8(out_shard) * inv_q;
        if (lane_in_col == 0U && col_valid) {
            la_store_scalar_typed<QKV_DT>(out_ptr, vo_off, out_col);
        }

        qk_off += qk_stride_t;
        vo_off += vo_stride_t;
        gb_off += gb_stride_t;
    }
}

template <int DK>
__device__ void fused_linear_attn_reg_impl(
    const uint8_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_ptr,
    const uint8_t* __restrict__ v_ptr,
    const uint8_t* __restrict__ g_ptr,
    const uint8_t* __restrict__ beta_ptr,
    const uint8_t* __restrict__ init_state_ptr,
    uint8_t* __restrict__ out_ptr,
    float* __restrict__ final_state_ptr,
    LinearAttnSpec spec
) {
    constexpr int COLS_PER_WARP = 4;
    constexpr int LANES_PER_COL = 32 / COLS_PER_WARP;  // 8
    constexpr int ROWS_PER_LANE = DK / LANES_PER_COL;  // 4, 8, 16, or 32
    constexpr int VGROUPS = ROWS_PER_LANE / 4;         // 1, 2, 4, or 8
    constexpr int COLS_PER_BLOCK = 2 * COLS_PER_WARP;  // 8

    const uint64_t h = blockIdx.x;
    const uint64_t b = blockIdx.y;
    const uint64_t col_base = static_cast<uint64_t>(blockIdx.z) * COLS_PER_BLOCK;

    const uint32_t lane = threadIdx.x;
    const uint32_t warp_id = threadIdx.y;
    const uint32_t col_in_warp = lane >> 3;        // 0..3
    const uint32_t lane_in_col = lane & 7U;        // 0..7
    const uint32_t seg_leader = col_in_warp << 3;  // 0, 8, 16, 24
    const uint32_t col_in_block = warp_id * COLS_PER_WARP + col_in_warp;
    const uint64_t col = col_base + col_in_block;
    const bool col_valid = (col < spec.head_v_dim);

    const uint64_t hk = spec.tiled_kv_heads
        ? (h % spec.num_k_heads)
        : (h / (spec.num_v_heads / spec.num_k_heads));

    const uint64_t S = spec.S;
    const uint64_t Dv = spec.head_v_dim;
    const uint64_t Hk = spec.num_k_heads;
    const uint64_t Hv = spec.num_v_heads;

    // Precompute per-head base offsets and per-token strides (in elements).
    uint64_t qk_base, qk_stride_t;
    uint64_t vo_base, vo_stride_t;
    uint64_t gb_base, gb_stride_t;
    if (spec.is_bshd) {
        qk_base = (b * S * Hk + hk) * DK;
        qk_stride_t = Hk * DK;
        vo_base = (b * S * Hv + h) * Dv;
        vo_stride_t = Hv * Dv;
        gb_base = b * S * Hv + h;
        gb_stride_t = Hv;
    } else {
        qk_base = ((b * Hk + hk) * S) * DK;
        qk_stride_t = DK;
        vo_base = ((b * Hv + h) * S) * Dv;
        vo_stride_t = Dv;
        gb_base = (b * Hv + h) * S;
        gb_stride_t = 1ULL;
    }

    // Load or zero-initialize register-resident state shard S[g*32 + lane_in_col*4 + c, col].
    float s_shard[ROWS_PER_LANE];
    const uint64_t state_head_base = (b * Hv + h) * (static_cast<uint64_t>(DK) * Dv);
    if (spec.has_init_state && col_valid) {
        #pragma unroll
        for (int g = 0; g < VGROUPS; ++g) {
            const uint64_t row_base = static_cast<uint64_t>(g) * 32ULL + static_cast<uint64_t>(lane_in_col) * 4ULL;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                s_shard[g * 4 + c] = la_load_f32(init_state_ptr, state_head_base + (row_base + c) * Dv + col, spec.state_dt);
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) {
            s_shard[r] = 0.0f;
        }
    }

    const uint32_t qkv_dt = spec.qkv_dt;
    const uint32_t g_dt = spec.g_dt;
    const uint32_t beta_dt = spec.beta_dt;
    const uint32_t decay_mode = spec.decay_mode;
    const uint32_t has_beta = spec.has_beta;
    const uint32_t use_norm = spec.use_qk_l2_norm;
    const float q_scale = spec.query_scale_f32;

    if (decay_mode == 1U && has_beta) {
        if (qkv_dt == LA_DT_F32) {
            if (use_norm) {
                la_loop_gdn_fast<DK, LA_DT_F32, true>(s_shard, q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, out_ptr, S, qk_base, qk_stride_t, vo_base, vo_stride_t, gb_base, gb_stride_t, col, col_valid, lane, lane_in_col, seg_leader, g_dt, beta_dt, q_scale);
            } else {
                la_loop_gdn_fast<DK, LA_DT_F32, false>(s_shard, q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, out_ptr, S, qk_base, qk_stride_t, vo_base, vo_stride_t, gb_base, gb_stride_t, col, col_valid, lane, lane_in_col, seg_leader, g_dt, beta_dt, q_scale);
            }
        } else if (qkv_dt == LA_DT_BF16) {
            if (use_norm) {
                la_loop_gdn_fast<DK, LA_DT_BF16, true>(s_shard, q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, out_ptr, S, qk_base, qk_stride_t, vo_base, vo_stride_t, gb_base, gb_stride_t, col, col_valid, lane, lane_in_col, seg_leader, g_dt, beta_dt, q_scale);
            } else {
                la_loop_gdn_fast<DK, LA_DT_BF16, false>(s_shard, q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, out_ptr, S, qk_base, qk_stride_t, vo_base, vo_stride_t, gb_base, gb_stride_t, col, col_valid, lane, lane_in_col, seg_leader, g_dt, beta_dt, q_scale);
            }
        } else {
            if (use_norm) {
                la_loop_gdn_fast<DK, LA_DT_F16, true>(s_shard, q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, out_ptr, S, qk_base, qk_stride_t, vo_base, vo_stride_t, gb_base, gb_stride_t, col, col_valid, lane, lane_in_col, seg_leader, g_dt, beta_dt, q_scale);
            } else {
                la_loop_gdn_fast<DK, LA_DT_F16, false>(s_shard, q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, out_ptr, S, qk_base, qk_stride_t, vo_base, vo_stride_t, gb_base, gb_stride_t, col, col_valid, lane, lane_in_col, seg_leader, g_dt, beta_dt, q_scale);
            }
        }
    } else {
        // General zero-barrier path covering Simple, Mamba-2/SSD, GLA, DeltaNet, and KDA.
        uint64_t qk_off = qk_base + static_cast<uint64_t>(lane_in_col) * 4ULL;
        uint64_t vo_off = vo_base + col;
        uint64_t gb_off = gb_base;

        for (uint64_t t = 0ULL; t < S; ++t) {
            float v_col = 0.0f;
            if (lane_in_col == 0U && col_valid) {
                v_col = la_load_f32(v_ptr, vo_off, qkv_dt);
            }
            v_col = __shfl_sync(0xFFFFFFFFU, v_col, static_cast<int>(seg_leader));

            float k_reg[ROWS_PER_LANE];
            float q_reg[ROWS_PER_LANE];
            float q_sq = 0.0f;
            float k_sq = 0.0f;
            #pragma unroll
            for (int g = 0; g < VGROUPS; ++g) {
                const uint64_t off = qk_off + static_cast<uint64_t>(g) * 32ULL;
                float kv4[4];
                float qv4[4];
                la_load_vec4_dyn(k_ptr, off, qkv_dt, kv4);
                la_load_vec4_dyn(q_ptr, off, qkv_dt, qv4);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int r = g * 4 + c;
                    k_reg[r] = kv4[c];
                    q_reg[r] = qv4[c];
                    if (use_norm) {
                        k_sq = fmaf(kv4[c], kv4[c], k_sq);
                        q_sq = fmaf(qv4[c], qv4[c], q_sq);
                    }
                }
            }

            float inv_q = q_scale;
            float inv_k = 1.0f;
            if (use_norm) {
                inv_k = rsqrtf(la_reduce_sum_8(k_sq) + 1e-6f);
                inv_q = q_scale * rsqrtf(la_reduce_sum_8(q_sq) + 1e-6f);
            }

            if (decay_mode == 1U) {
                float g_val = 0.0f;
                if (lane == 0U) {
                    g_val = expf(la_load_f32(g_ptr, gb_off, g_dt));
                }
                g_val = __shfl_sync(0xFFFFFFFFU, g_val, 0);
                #pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    s_shard[r] *= g_val;
                }
            } else if (decay_mode == 2U) {
                const uint64_t g_tok_base = gb_off * DK + static_cast<uint64_t>(lane_in_col) * 4ULL;
                #pragma unroll
                for (int g = 0; g < VGROUPS; ++g) {
                    float gv4[4];
                    la_load_vec4_dyn(g_ptr, g_tok_base + static_cast<uint64_t>(g) * 32ULL, g_dt, gv4);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        s_shard[g * 4 + c] *= expf(gv4[c]);
                    }
                }
            }

            float upd_scaled = v_col * inv_k;
            if (has_beta) {
                float beta_val = 0.0f;
                if (lane == 0U) {
                    beta_val = la_load_f32(beta_ptr, gb_off, beta_dt);
                }
                beta_val = __shfl_sync(0xFFFFFFFFU, beta_val, 0);
                float kv_shard = 0.0f;
                #pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    kv_shard = fmaf(s_shard[r], k_reg[r], kv_shard);
                }
                const float kv_col = la_reduce_sum_8(kv_shard) * inv_k;
                upd_scaled = (v_col - kv_col) * beta_val * inv_k;
            }

            float out_shard = 0.0f;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r) {
                const float s_new = fmaf(k_reg[r], upd_scaled, s_shard[r]);
                s_shard[r] = s_new;
                out_shard = fmaf(s_new, q_reg[r], out_shard);
            }

            const float out_col = la_reduce_sum_8(out_shard) * inv_q;
            if (lane_in_col == 0U && col_valid) {
                la_store_f32(out_ptr, vo_off, qkv_dt, out_col);
            }

            qk_off += qk_stride_t;
            vo_off += vo_stride_t;
            gb_off += gb_stride_t;
        }
    }

    if (spec.return_final_state && col_valid) {
        #pragma unroll
        for (int g = 0; g < VGROUPS; ++g) {
            const uint64_t row_base = static_cast<uint64_t>(g) * 32ULL + static_cast<uint64_t>(lane_in_col) * 4ULL;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                final_state_ptr[state_head_base + (row_base + c) * Dv + col] = s_shard[g * 4 + c];
            }
        }
    }
}

#define DEFINE_LINEAR_ATTN_REG_KERNEL(DK)                                           \
extern "C" __global__ __launch_bounds__(64, 4) void fused_linear_attn_reg_d##DK(    \
    const uint8_t* __restrict__ q_ptr,                                              \
    const uint8_t* __restrict__ k_ptr,                                              \
    const uint8_t* __restrict__ v_ptr,                                              \
    const uint8_t* __restrict__ g_ptr,                                              \
    const uint8_t* __restrict__ beta_ptr,                                           \
    const uint8_t* __restrict__ init_state_ptr,                                     \
    uint8_t* __restrict__ out_ptr,                                                  \
    float* __restrict__ final_state_ptr,                                            \
    LinearAttnSpec spec                                                             \
) {                                                                                 \
    fused_linear_attn_reg_impl<DK>(                                                 \
        q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, init_state_ptr,                       \
        out_ptr, final_state_ptr, spec);                                            \
}

DEFINE_LINEAR_ATTN_REG_KERNEL(32)
DEFINE_LINEAR_ATTN_REG_KERNEL(64)
DEFINE_LINEAR_ATTN_REG_KERNEL(128)
DEFINE_LINEAR_ATTN_REG_KERNEL(256)

// ============================================================================
// 1b. Coalesced 128-bit Decode Kernel for Gated DeltaNet (S <= 4, DK in {32,64,128,256}, Dv % 4 == 0)
// ============================================================================
// Block: (32, 4, 1) = 128 threads (4 warps, 32 row-groups x 4 float4s = 16 contiguous Dv cols/block).
// Grid:  (num_v_heads, B, ceil(Dv / 16)).
// Each warp loads/stores 8 rows x 16 contiguous float32 Dv columns using 100%-coalesced 128-bit
// float4 transactions (64B per row = 2 full 32B sectors, zero wasted bandwidth), supporting safe
// in-place state update (init_state_ptr == final_state_ptr).
__device__ __forceinline__ float la_softplus_f32(float x) {
    return (x > 0.0f) ? (x + log1pf(expf(-x))) : log1pf(expf(x));
}

__device__ __forceinline__ float la_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

template <int DK>
__device__ void fused_linear_attn_decode_impl(
    const uint8_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_ptr,
    const uint8_t* __restrict__ v_ptr,
    const uint8_t* __restrict__ g_ptr,
    const uint8_t* __restrict__ beta_ptr,
    const uint8_t* __restrict__ init_state_ptr,
    const uint8_t* __restrict__ commit_idx_ptr,
    const uint8_t* __restrict__ g_bias_ptr,
    const uint8_t* __restrict__ g_scale_ptr,
    const uint8_t* __restrict__ write_slot_ptr,
    uint8_t* __restrict__ out_ptr,
    float* __restrict__ final_state_ptr,
    uint32_t compact_q_steps,
    uint32_t compact_g_steps,
    uint32_t init_hist_slots,
    uint32_t commit_idx_is_i64,
    uint32_t gate_flags, // bit0=beta_sigmoid, bit1=g_softplus, bits2..3=g_bias_dt, bits4..5=g_scale_dt, bit6=has_out_hist_write, bit7=write_slot_is_i64
    LinearAttnSpec spec
) {
    const bool beta_sigmoid = (gate_flags & 1U) != 0U;
    const bool g_softplus = (gate_flags & 2U) != 0U;
    const uint32_t g_bias_dt = (gate_flags >> 2) & 3U;
    const uint32_t g_scale_dt = (gate_flags >> 4) & 3U;
    constexpr int R_PER_T = DK / 32; // 1, 2, 4, or 8
    const uint64_t h = blockIdx.x;
    const uint64_t b = blockIdx.y;
    const uint64_t col_base = static_cast<uint64_t>(blockIdx.z) * 16ULL;

    const uint32_t lane = threadIdx.x;
    const uint32_t warp_id = threadIdx.y;
    const uint32_t col4 = lane & 3U;                       // 0..3 (which float4 of 16 cols)
    const uint32_t row_in_warp = lane >> 2;                // 0..7
    const uint32_t row_group = warp_id * 8U + row_in_warp; // 0..31
    const uint64_t col_vec = col_base + static_cast<uint64_t>(col4) * 4ULL;

    const uint64_t S = spec.S;
    const uint64_t Dv = spec.head_v_dim;
    const uint64_t Hk = spec.num_k_heads;
    const uint64_t Hv = spec.num_v_heads;
    const bool col_valid = (col_vec < Dv);

    const uint64_t hk = spec.tiled_kv_heads
        ? (h % Hk)
        : (h / (Hv / Hk));

    uint64_t qk_base, qk_stride_t;
    uint64_t vo_base, vo_stride_t;
    uint64_t gb_base, gb_stride_t;
    if (spec.is_bshd) {
        qk_base = (b * S * Hk + hk) * DK;
        qk_stride_t = Hk * DK;
        vo_base = (b * S * Hv + h) * Dv;
        vo_stride_t = Hv * Dv;
        gb_base = b * S * Hv + h;
        gb_stride_t = Hv;
    } else {
        qk_base = ((b * Hk + hk) * S) * DK;
        qk_stride_t = DK;
        vo_base = ((b * Hv + h) * S) * Dv;
        vo_stride_t = Dv;
        gb_base = (b * Hv + h) * S;
        gb_stride_t = 1ULL;
    }

    uint64_t init_slot_off = 0ULL;
    if (init_hist_slots > 0U) {
        int64_t raw = commit_idx_is_i64
            ? *reinterpret_cast<const int64_t*>(commit_idx_ptr)
            : static_cast<int64_t>(*reinterpret_cast<const int32_t*>(commit_idx_ptr));
        if (raw < 0) raw = 0;
        else if (raw >= static_cast<int64_t>(init_hist_slots)) raw = static_cast<int64_t>(init_hist_slots) - 1;
        init_slot_off = static_cast<uint64_t>(raw) * (spec.B * Hv * static_cast<uint64_t>(DK) * Dv);
    }
    uint64_t out_slot_off = 0ULL;
    if ((gate_flags & 64U) != 0U && init_hist_slots > 0U) {
        int64_t raw = ((gate_flags & 128U) != 0U)
            ? *reinterpret_cast<const int64_t*>(write_slot_ptr)
            : static_cast<int64_t>(*reinterpret_cast<const int32_t*>(write_slot_ptr));
        if (raw < 0) raw = 0;
        else if (raw >= static_cast<int64_t>(init_hist_slots)) raw = static_cast<int64_t>(init_hist_slots) - 1;
        out_slot_off = static_cast<uint64_t>(raw) * (spec.B * Hv * static_cast<uint64_t>(DK) * Dv);
    }

    const uint64_t state_head_base = (b * Hv + h) * (static_cast<uint64_t>(DK) * Dv);
    float4 s_reg[R_PER_T];
    if (spec.has_init_state && col_valid) {
        const float* s_in = reinterpret_cast<const float*>(init_state_ptr) + init_slot_off + state_head_base;
        #pragma unroll
        for (int r = 0; r < R_PER_T; ++r) {
            const uint64_t row = static_cast<uint64_t>(r) * 32ULL + static_cast<uint64_t>(row_group);
            s_reg[r] = *reinterpret_cast<const float4*>(s_in + row * Dv + col_vec);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < R_PER_T; ++r) {
            s_reg[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    __shared__ float s_k[DK];
    __shared__ float s_q[DK];
    __shared__ float s_v[16];
    __shared__ float s_g;
    __shared__ float s_beta;
    __shared__ float4 s_kv_red[4][4];
    __shared__ float4 s_out_red[4][4];

    const uint32_t qkv_dt = spec.qkv_dt;
    const uint32_t g_dt = spec.g_dt;
    const uint32_t beta_dt = spec.beta_dt;
    const bool use_norm = (spec.use_qk_l2_norm != 0U);
    const float q_scale = spec.query_scale_f32;

    uint64_t qk_off = qk_base;
    uint64_t q_off = (compact_q_steps > 1U) ? ((b * (S / compact_q_steps) * Hk + hk) * DK) : qk_base;
    uint64_t vo_off = vo_base;
    uint64_t gb_off = gb_base;
    uint64_t g_off = (compact_g_steps > 1U) ? (b * (S / compact_g_steps) * Hv + h) : gb_base;
    uint32_t q_sub = 0U;
    uint32_t g_sub = 0U;
    const float g_bias_h = (g_softplus && warp_id == 2U && lane == 0U) ? la_load_f32(g_bias_ptr, h, g_bias_dt) : 0.0f;
    const float g_scale_h = (g_softplus && warp_id == 2U && lane == 0U) ? la_load_f32(g_scale_ptr, h, g_scale_dt) : 1.0f;

    for (uint64_t t = 0ULL; t < S; ++t) {
        const bool q_is_zero = (compact_q_steps > 1U) && (q_sub + 1U != compact_q_steps);
        const bool g_is_zero = (compact_g_steps > 1U) && (g_sub != 0U);

        // Warp 0 loads & normalizes K; Warp 1 loads & normalizes Q; Warp 2 loads V, g, beta.
        if (warp_id == 0U) {
            float kv[R_PER_T];
            float k_sq = 0.0f;
            #pragma unroll
            for (int r = 0; r < R_PER_T; ++r) {
                const uint32_t idx = static_cast<uint32_t>(r) * 32U + lane;
                float v = la_load_f32(k_ptr, qk_off + idx, qkv_dt);
                kv[r] = v;
                if (use_norm) k_sq = fmaf(v, v, k_sq);
            }
            float inv_k = 1.0f;
            if (use_norm) {
                inv_k = rsqrtf(la_reduce_sum_32(k_sq) + 1e-6f);
            }
            #pragma unroll
            for (int r = 0; r < R_PER_T; ++r) {
                s_k[static_cast<uint32_t>(r) * 32U + lane] = kv[r] * inv_k;
            }
        } else if (warp_id == 1U && !q_is_zero) {
            float qv[R_PER_T];
            float q_sq = 0.0f;
            #pragma unroll
            for (int r = 0; r < R_PER_T; ++r) {
                const uint32_t idx = static_cast<uint32_t>(r) * 32U + lane;
                float v = la_load_f32(q_ptr, q_off + idx, qkv_dt);
                qv[r] = v;
                if (use_norm) q_sq = fmaf(v, v, q_sq);
            }
            float inv_q = q_scale;
            if (use_norm) {
                inv_q = q_scale * rsqrtf(la_reduce_sum_32(q_sq) + 1e-6f);
            }
            #pragma unroll
            for (int r = 0; r < R_PER_T; ++r) {
                s_q[static_cast<uint32_t>(r) * 32U + lane] = qv[r] * inv_q;
            }
        } else if (warp_id == 2U) {
            if (lane == 0U) {
                if (g_is_zero) {
                    s_g = 1.0f;
                } else {
                    float gv = la_load_f32(g_ptr, g_off, g_dt);
                    if (g_softplus) gv = g_scale_h * la_softplus_f32(gv + g_bias_h);
                    s_g = expf(gv);
                }
                float bv = la_load_f32(beta_ptr, gb_off, beta_dt);
                s_beta = beta_sigmoid ? la_sigmoid_f32(bv) : bv;
            }
            if (lane < 16U) {
                const uint64_t c = col_base + lane;
                s_v[lane] = (c < Dv) ? la_load_f32(v_ptr, vo_off + c, qkv_dt) : 0.0f;
            }
        }
        __syncthreads();

        float4 kv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int r = 0; r < R_PER_T; ++r) {
            const float kr = s_k[static_cast<uint32_t>(r) * 32U + row_group];
            kv4.x = fmaf(s_reg[r].x, kr, kv4.x);
            kv4.y = fmaf(s_reg[r].y, kr, kv4.y);
            kv4.z = fmaf(s_reg[r].z, kr, kv4.z);
            kv4.w = fmaf(s_reg[r].w, kr, kv4.w);
        }
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            kv4.x += __shfl_xor_sync(0xFFFFFFFFU, kv4.x, off);
            kv4.y += __shfl_xor_sync(0xFFFFFFFFU, kv4.y, off);
            kv4.z += __shfl_xor_sync(0xFFFFFFFFU, kv4.z, off);
            kv4.w += __shfl_xor_sync(0xFFFFFFFFU, kv4.w, off);
        }
        if (row_in_warp == 0U) {
            s_kv_red[warp_id][col4] = kv4;
        }
        __syncthreads();

        const float4 r0 = s_kv_red[0][col4];
        const float4 r1 = s_kv_red[1][col4];
        const float4 r2 = s_kv_red[2][col4];
        const float4 r3 = s_kv_red[3][col4];
        const float g_val = s_g;
        const float beta_val = s_beta;
        const float4 v4 = *reinterpret_cast<const float4*>(s_v + col4 * 4U);
        const float4 delta4 = make_float4(
            (v4.x - g_val * (r0.x + r1.x + r2.x + r3.x)) * beta_val,
            (v4.y - g_val * (r0.y + r1.y + r2.y + r3.y)) * beta_val,
            (v4.z - g_val * (r0.z + r1.z + r2.z + r3.z)) * beta_val,
            (v4.w - g_val * (r0.w + r1.w + r2.w + r3.w)) * beta_val
        );

        float4 out4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const bool write_state = (t + 1ULL == S) && (spec.return_final_state != 0U) && col_valid;
        float* s_out = final_state_ptr + out_slot_off + state_head_base;
        #pragma unroll
        for (int r = 0; r < R_PER_T; ++r) {
            const uint32_t row = static_cast<uint32_t>(r) * 32U + row_group;
            const float kr = s_k[row];
            float4 sn;
            sn.x = fmaf(g_val, s_reg[r].x, kr * delta4.x);
            sn.y = fmaf(g_val, s_reg[r].y, kr * delta4.y);
            sn.z = fmaf(g_val, s_reg[r].z, kr * delta4.z);
            sn.w = fmaf(g_val, s_reg[r].w, kr * delta4.w);
            s_reg[r] = sn;
            if (write_state) {
                *reinterpret_cast<float4*>(s_out + static_cast<uint64_t>(row) * Dv + col_vec) = sn;
            }
            if (!q_is_zero) {
                const float qr = s_q[row];
                out4.x = fmaf(sn.x, qr, out4.x);
                out4.y = fmaf(sn.y, qr, out4.y);
                out4.z = fmaf(sn.z, qr, out4.z);
                out4.w = fmaf(sn.w, qr, out4.w);
            }
        }
        if (!q_is_zero) {
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                out4.x += __shfl_xor_sync(0xFFFFFFFFU, out4.x, off);
                out4.y += __shfl_xor_sync(0xFFFFFFFFU, out4.y, off);
                out4.z += __shfl_xor_sync(0xFFFFFFFFU, out4.z, off);
                out4.w += __shfl_xor_sync(0xFFFFFFFFU, out4.w, off);
            }
            if (row_in_warp == 0U) {
                s_out_red[warp_id][col4] = out4;
            }
            __syncthreads();
            if (warp_id == 0U && row_in_warp == 0U && col_valid) {
                const float4 o0 = s_out_red[0][col4];
                const float4 o1 = s_out_red[1][col4];
                const float4 o2 = s_out_red[2][col4];
                const float4 o3 = s_out_red[3][col4];
                const uint64_t o_off = vo_off + col_vec;
                la_store_f32(out_ptr, o_off + 0ULL, qkv_dt, o0.x + o1.x + o2.x + o3.x);
                la_store_f32(out_ptr, o_off + 1ULL, qkv_dt, o0.y + o1.y + o2.y + o3.y);
                la_store_f32(out_ptr, o_off + 2ULL, qkv_dt, o0.z + o1.z + o2.z + o3.z);
                la_store_f32(out_ptr, o_off + 3ULL, qkv_dt, o0.w + o1.w + o2.w + o3.w);
            }
        } else if (warp_id == 0U && row_in_warp == 0U && col_valid) {
            const uint64_t o_off = vo_off + col_vec;
            la_store_f32(out_ptr, o_off + 0ULL, qkv_dt, 0.0f);
            la_store_f32(out_ptr, o_off + 1ULL, qkv_dt, 0.0f);
            la_store_f32(out_ptr, o_off + 2ULL, qkv_dt, 0.0f);
            la_store_f32(out_ptr, o_off + 3ULL, qkv_dt, 0.0f);
        }

        qk_off += qk_stride_t;
        vo_off += vo_stride_t;
        gb_off += gb_stride_t;
        if (compact_q_steps > 1U) {
            if (++q_sub == compact_q_steps) {
                q_sub = 0U;
                q_off += qk_stride_t;
            }
        } else {
            q_off += qk_stride_t;
        }
        if (compact_g_steps > 1U) {
            if (++g_sub == compact_g_steps) {
                g_sub = 0U;
                g_off += gb_stride_t;
            }
        } else {
            g_off += gb_stride_t;
        }
        if (t + 1ULL < S) {
            __syncthreads();
        }
    }
}

#define DEFINE_LINEAR_ATTN_DECODE_KERNEL(DK)                                          \
extern "C" __global__ __launch_bounds__(128, 4) void fused_linear_attn_decode_d##DK(  \
    const uint8_t* __restrict__ q_ptr,                                                \
    const uint8_t* __restrict__ k_ptr,                                                \
    const uint8_t* __restrict__ v_ptr,                                                \
    const uint8_t* __restrict__ g_ptr,                                                \
    const uint8_t* __restrict__ beta_ptr,                                             \
    const uint8_t* __restrict__ init_state_ptr,                                       \
    const uint8_t* __restrict__ commit_idx_ptr,                                       \
    const uint8_t* __restrict__ g_bias_ptr,                                           \
    const uint8_t* __restrict__ g_scale_ptr,                                          \
    const uint8_t* __restrict__ write_slot_ptr,                                       \
    uint8_t* __restrict__ out_ptr,                                                    \
    float* __restrict__ final_state_ptr,                                              \
    uint32_t compact_q_steps,                                                         \
    uint32_t compact_g_steps,                                                         \
    uint32_t init_hist_slots,                                                         \
    uint32_t commit_idx_is_i64,                                                       \
    uint32_t gate_flags,                                                              \
    LinearAttnSpec spec                                                               \
) {                                                                                   \
    fused_linear_attn_decode_impl<DK>(                                                \
        q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, init_state_ptr, commit_idx_ptr,         \
        g_bias_ptr, g_scale_ptr, write_slot_ptr, out_ptr, final_state_ptr,            \
        compact_q_steps, compact_g_steps, init_hist_slots, commit_idx_is_i64,         \
        gate_flags, spec);                                                            \
}

DEFINE_LINEAR_ATTN_DECODE_KERNEL(32)
DEFINE_LINEAR_ATTN_DECODE_KERNEL(64)
DEFINE_LINEAR_ATTN_DECODE_KERNEL(128)
DEFINE_LINEAR_ATTN_DECODE_KERNEL(256)

// ============================================================================
// 1c. Speculative Snapshot Coalesced Decode Kernel (H tokens x m sub-steps)
// ============================================================================
// Loads initial state ONCE from historyState[commitIdx] (or direct initState) into registers,
// loops through all H*m virtual delta-rule steps with S kept 100% in registers, writes each
// token's post-update state directly into historyOut[tok] (safe for init == final in-place
// donation!), and writes token outputs directly to out_ptr (skipping Q load & output reduction
// on intermediate sub-steps when keep_last_substep != 0).
template <int DK>
__device__ void fused_linear_attn_decode_snapshots_impl(
    const uint8_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_ptr,
    const uint8_t* __restrict__ v_ptr,
    const uint8_t* __restrict__ g_ptr,
    const uint8_t* __restrict__ beta_ptr,
    const uint8_t* __restrict__ init_state_ptr,
    const uint8_t* __restrict__ commit_idx_ptr,
    const uint8_t* __restrict__ g_bias_ptr,
    const uint8_t* __restrict__ g_scale_ptr,
    uint8_t* __restrict__ out_ptr,
    float* __restrict__ final_state_ptr,
    uint32_t num_tokens,
    uint32_t steps_per_tok,
    uint32_t flags, // bit0=has_commit_idx, bit1=commit_idx_is_i64, bit2=keep_last_substep, bit3=compact_q, bit4=compact_g, bit5=beta_sigmoid, bit6=g_softplus, bits8..9=g_bias_dt, bits10..11=g_scale_dt
    LinearAttnSpec spec
) {
    const bool has_commit_idx = (flags & 1U) != 0U;
    const bool commit_idx_is_i64 = (flags & 2U) != 0U;
    const bool keep_last_substep = (flags & 4U) != 0U;
    const bool compact_q = (flags & 8U) != 0U;
    const bool compact_g = (flags & 16U) != 0U;
    const bool beta_sigmoid = (flags & 32U) != 0U;
    const bool g_softplus = (flags & 64U) != 0U;
    const uint32_t g_bias_dt = (flags >> 8) & 3U;
    const uint32_t g_scale_dt = (flags >> 10) & 3U;
    constexpr int R_PER_T = DK / 32;
    const uint64_t h = blockIdx.x;
    const uint64_t b = blockIdx.y;
    const uint64_t col_base = static_cast<uint64_t>(blockIdx.z) * 16ULL;

    const uint32_t lane = threadIdx.x;
    const uint32_t warp_id = threadIdx.y;
    const uint32_t col4 = lane & 3U;
    const uint32_t row_in_warp = lane >> 2;
    const uint32_t row_group = warp_id * 8U + row_in_warp;
    const uint64_t col_vec = col_base + static_cast<uint64_t>(col4) * 4ULL;

    const uint64_t S = spec.S; // num_tokens * steps_per_tok
    const uint64_t Dv = spec.head_v_dim;
    const uint64_t Hk = spec.num_k_heads;
    const uint64_t Hv = spec.num_v_heads;
    const bool col_valid = (col_vec < Dv);

    const uint64_t hk = spec.tiled_kv_heads
        ? (h % Hk)
        : (h / (Hv / Hk));

    // BSHD input strides.
    const uint64_t qk_base = (b * S * Hk + hk) * DK;
    const uint64_t qk_stride_t = Hk * DK;
    const uint64_t v_base = (b * S * Hv + h) * Dv;
    const uint64_t v_stride_t = Hv * Dv;
    const uint64_t gb_base = b * S * Hv + h;
    const uint64_t gb_stride_t = Hv;
    const uint64_t out_s = keep_last_substep ? static_cast<uint64_t>(num_tokens) : S;
    const uint64_t out_base = (b * out_s * Hv + h) * Dv;
    const uint64_t out_stride_t = Hv * Dv;

    const uint64_t state_slot_stride = spec.B * Hv * static_cast<uint64_t>(DK) * Dv;
    const uint64_t state_head_base = (b * Hv + h) * (static_cast<uint64_t>(DK) * Dv);

    uint64_t init_slot = 0ULL;
    if (has_commit_idx) {
        const uint32_t hist_slots_flag = (flags >> 16) & 0xFFFFU;
        const int64_t max_slots = static_cast<int64_t>(hist_slots_flag != 0U ? hist_slots_flag : num_tokens);
        int64_t raw = commit_idx_is_i64
            ? *reinterpret_cast<const int64_t*>(commit_idx_ptr)
            : static_cast<int64_t>(*reinterpret_cast<const int32_t*>(commit_idx_ptr));
        if (raw < 0) raw = 0;
        else if (raw >= max_slots) raw = max_slots - 1;
        init_slot = static_cast<uint64_t>(raw);
    }

    // Load starting state ONCE into registers before any writes to final_state_ptr
    // (100% safe when init_state_ptr == final_state_ptr for in-place history donation).
    float4 s_reg[R_PER_T];
    if (col_valid) {
        const float* s_in = reinterpret_cast<const float*>(init_state_ptr) + init_slot * state_slot_stride + state_head_base;
        #pragma unroll
        for (int r = 0; r < R_PER_T; ++r) {
            const uint64_t row = static_cast<uint64_t>(r) * 32ULL + static_cast<uint64_t>(row_group);
            s_reg[r] = *reinterpret_cast<const float4*>(s_in + row * Dv + col_vec);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < R_PER_T; ++r) {
            s_reg[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    __shared__ float s_k[DK];
    __shared__ float s_q[DK];
    __shared__ float s_v[16];
    __shared__ float s_g;
    __shared__ float s_beta;
    __shared__ float4 s_kv_red[4][4];
    __shared__ float4 s_out_red[4][4];

    const uint32_t qkv_dt = spec.qkv_dt;
    const uint32_t g_dt = spec.g_dt;
    const uint32_t beta_dt = spec.beta_dt;
    const bool use_norm = (spec.use_qk_l2_norm != 0U);
    const float q_scale = spec.query_scale_f32;

    uint64_t qk_off = qk_base;
    uint64_t q_off = compact_q ? ((b * static_cast<uint64_t>(num_tokens) * Hk + hk) * DK) : qk_base;
    uint64_t v_off = v_base;
    uint64_t gb_off = gb_base;
    uint64_t g_off = compact_g ? (b * static_cast<uint64_t>(num_tokens) * Hv + h) : gb_base;
    uint64_t out_off = out_base;
    const float g_bias_h = (g_softplus && warp_id == 2U && lane == 0U) ? la_load_f32(g_bias_ptr, h, g_bias_dt) : 0.0f;
    const float g_scale_h = (g_softplus && warp_id == 2U && lane == 0U) ? la_load_f32(g_scale_ptr, h, g_scale_dt) : 1.0f;

    for (uint32_t tok = 0U; tok < num_tokens; ++tok) {
        for (uint32_t sub = 0U; sub < steps_per_tok; ++sub) {
            const bool is_tok_end = (sub + 1U == steps_per_tok);
            const bool need_out = (!keep_last_substep) || is_tok_end;
            const bool q_is_zero = compact_q && !is_tok_end;
            const bool compute_out = need_out && !q_is_zero;

            if (warp_id == 0U) {
                float kv[R_PER_T];
                float k_sq = 0.0f;
                #pragma unroll
                for (int r = 0; r < R_PER_T; ++r) {
                    const uint32_t idx = static_cast<uint32_t>(r) * 32U + lane;
                    float v = la_load_f32(k_ptr, qk_off + idx, qkv_dt);
                    kv[r] = v;
                    if (use_norm) k_sq = fmaf(v, v, k_sq);
                }
                float inv_k = use_norm ? rsqrtf(la_reduce_sum_32(k_sq) + 1e-6f) : 1.0f;
                #pragma unroll
                for (int r = 0; r < R_PER_T; ++r) {
                    s_k[static_cast<uint32_t>(r) * 32U + lane] = kv[r] * inv_k;
                }
            } else if (warp_id == 1U && compute_out) {
                float qv[R_PER_T];
                float q_sq = 0.0f;
                #pragma unroll
                for (int r = 0; r < R_PER_T; ++r) {
                    const uint32_t idx = static_cast<uint32_t>(r) * 32U + lane;
                    float v = la_load_f32(q_ptr, q_off + idx, qkv_dt);
                    qv[r] = v;
                    if (use_norm) q_sq = fmaf(v, v, q_sq);
                }
                float inv_q = use_norm ? (q_scale * rsqrtf(la_reduce_sum_32(q_sq) + 1e-6f)) : q_scale;
                #pragma unroll
                for (int r = 0; r < R_PER_T; ++r) {
                    s_q[static_cast<uint32_t>(r) * 32U + lane] = qv[r] * inv_q;
                }
            } else if (warp_id == 2U) {
                if (lane == 0U) {
                    if (compact_g && sub > 0U) {
                        s_g = 1.0f;
                    } else {
                        float gv = la_load_f32(g_ptr, g_off, g_dt);
                        if (g_softplus) gv = g_scale_h * la_softplus_f32(gv + g_bias_h);
                        s_g = expf(gv);
                    }
                    float bv = la_load_f32(beta_ptr, gb_off, beta_dt);
                    s_beta = beta_sigmoid ? la_sigmoid_f32(bv) : bv;
                }
                if (lane < 16U) {
                    const uint64_t c = col_base + lane;
                    s_v[lane] = (c < Dv) ? la_load_f32(v_ptr, v_off + c, qkv_dt) : 0.0f;
                }
            }
            __syncthreads();

            float4 kv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int r = 0; r < R_PER_T; ++r) {
                const float kr = s_k[static_cast<uint32_t>(r) * 32U + row_group];
                kv4.x = fmaf(s_reg[r].x, kr, kv4.x);
                kv4.y = fmaf(s_reg[r].y, kr, kv4.y);
                kv4.z = fmaf(s_reg[r].z, kr, kv4.z);
                kv4.w = fmaf(s_reg[r].w, kr, kv4.w);
            }
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                kv4.x += __shfl_xor_sync(0xFFFFFFFFU, kv4.x, off);
                kv4.y += __shfl_xor_sync(0xFFFFFFFFU, kv4.y, off);
                kv4.z += __shfl_xor_sync(0xFFFFFFFFU, kv4.z, off);
                kv4.w += __shfl_xor_sync(0xFFFFFFFFU, kv4.w, off);
            }
            if (row_in_warp == 0U) {
                s_kv_red[warp_id][col4] = kv4;
            }
            __syncthreads();

            const float4 r0 = s_kv_red[0][col4];
            const float4 r1 = s_kv_red[1][col4];
            const float4 r2 = s_kv_red[2][col4];
            const float4 r3 = s_kv_red[3][col4];
            const float g_val = s_g;
            const float beta_val = s_beta;
            const float4 v4 = *reinterpret_cast<const float4*>(s_v + col4 * 4U);
            const float4 delta4 = make_float4(
                (v4.x - g_val * (r0.x + r1.x + r2.x + r3.x)) * beta_val,
                (v4.y - g_val * (r0.y + r1.y + r2.y + r3.y)) * beta_val,
                (v4.z - g_val * (r0.z + r1.z + r2.z + r3.z)) * beta_val,
                (v4.w - g_val * (r0.w + r1.w + r2.w + r3.w)) * beta_val
            );

            float4 out4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float* s_out = final_state_ptr + static_cast<uint64_t>(tok) * state_slot_stride + state_head_base;
            #pragma unroll
            for (int r = 0; r < R_PER_T; ++r) {
                const uint32_t row = static_cast<uint32_t>(r) * 32U + row_group;
                const float kr = s_k[row];
                float4 sn;
                sn.x = fmaf(g_val, s_reg[r].x, kr * delta4.x);
                sn.y = fmaf(g_val, s_reg[r].y, kr * delta4.y);
                sn.z = fmaf(g_val, s_reg[r].z, kr * delta4.z);
                sn.w = fmaf(g_val, s_reg[r].w, kr * delta4.w);
                s_reg[r] = sn;
                if (is_tok_end && col_valid) {
                    *reinterpret_cast<float4*>(s_out + static_cast<uint64_t>(row) * Dv + col_vec) = sn;
                }
                if (compute_out) {
                    const float qr = s_q[row];
                    out4.x = fmaf(sn.x, qr, out4.x);
                    out4.y = fmaf(sn.y, qr, out4.y);
                    out4.z = fmaf(sn.z, qr, out4.z);
                    out4.w = fmaf(sn.w, qr, out4.w);
                }
            }

            if (compute_out) {
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    out4.x += __shfl_xor_sync(0xFFFFFFFFU, out4.x, off);
                    out4.y += __shfl_xor_sync(0xFFFFFFFFU, out4.y, off);
                    out4.z += __shfl_xor_sync(0xFFFFFFFFU, out4.z, off);
                    out4.w += __shfl_xor_sync(0xFFFFFFFFU, out4.w, off);
                }
                if (row_in_warp == 0U) {
                    s_out_red[warp_id][col4] = out4;
                }
                __syncthreads();
                if (warp_id == 0U && row_in_warp == 0U && col_valid) {
                    const float4 o0 = s_out_red[0][col4];
                    const float4 o1 = s_out_red[1][col4];
                    const float4 o2 = s_out_red[2][col4];
                    const float4 o3 = s_out_red[3][col4];
                    const uint64_t o_off = out_off + col_vec;
                    la_store_f32(out_ptr, o_off + 0ULL, qkv_dt, o0.x + o1.x + o2.x + o3.x);
                    la_store_f32(out_ptr, o_off + 1ULL, qkv_dt, o0.y + o1.y + o2.y + o3.y);
                    la_store_f32(out_ptr, o_off + 2ULL, qkv_dt, o0.z + o1.z + o2.z + o3.z);
                    la_store_f32(out_ptr, o_off + 3ULL, qkv_dt, o0.w + o1.w + o2.w + o3.w);
                }
                out_off += out_stride_t;
            } else if (need_out) {
                if (warp_id == 0U && row_in_warp == 0U && col_valid) {
                    const uint64_t o_off = out_off + col_vec;
                    la_store_f32(out_ptr, o_off + 0ULL, qkv_dt, 0.0f);
                    la_store_f32(out_ptr, o_off + 1ULL, qkv_dt, 0.0f);
                    la_store_f32(out_ptr, o_off + 2ULL, qkv_dt, 0.0f);
                    la_store_f32(out_ptr, o_off + 3ULL, qkv_dt, 0.0f);
                }
                out_off += out_stride_t;
            }

            qk_off += qk_stride_t;
            if (!compact_q) q_off += qk_stride_t;
            v_off += v_stride_t;
            gb_off += gb_stride_t;
            if (!compact_g) g_off += gb_stride_t;
            if (tok + 1U < num_tokens || sub + 1U < steps_per_tok) {
                __syncthreads();
            }
        }
        if (compact_q) q_off += qk_stride_t;
        if (compact_g) g_off += gb_stride_t;
    }
}

#define DEFINE_LINEAR_ATTN_DECODE_SNAPSHOTS_KERNEL(DK)                                          \
extern "C" __global__ __launch_bounds__(128, 4) void fused_linear_attn_decode_snapshots_d##DK(  \
    const uint8_t* __restrict__ q_ptr,                                                          \
    const uint8_t* __restrict__ k_ptr,                                                          \
    const uint8_t* __restrict__ v_ptr,                                                          \
    const uint8_t* __restrict__ g_ptr,                                                          \
    const uint8_t* __restrict__ beta_ptr,                                                       \
    const uint8_t* __restrict__ init_state_ptr,                                                 \
    const uint8_t* __restrict__ commit_idx_ptr,                                                 \
    const uint8_t* __restrict__ g_bias_ptr,                                                     \
    const uint8_t* __restrict__ g_scale_ptr,                                                    \
    uint8_t* __restrict__ out_ptr,                                                              \
    float* __restrict__ final_state_ptr,                                                        \
    uint32_t num_tokens,                                                                        \
    uint32_t steps_per_tok,                                                                     \
    uint32_t flags,                                                                             \
    LinearAttnSpec spec                                                                         \
) {                                                                                             \
    fused_linear_attn_decode_snapshots_impl<DK>(                                                \
        q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, init_state_ptr, commit_idx_ptr,                   \
        g_bias_ptr, g_scale_ptr, out_ptr, final_state_ptr, num_tokens, steps_per_tok,           \
        flags, spec);                                                                           \
}

DEFINE_LINEAR_ATTN_DECODE_SNAPSHOTS_KERNEL(32)
DEFINE_LINEAR_ATTN_DECODE_SNAPSHOTS_KERNEL(64)
DEFINE_LINEAR_ATTN_DECODE_SNAPSHOTS_KERNEL(128)
DEFINE_LINEAR_ATTN_DECODE_SNAPSHOTS_KERNEL(256)

// ============================================================================
// 1c. Chunkwise Parallel Gated DeltaNet Helper Kernels (Chunk Size C = 64)
// ============================================================================
// Paired with cuBLAS Tensor-Core strided-batched GEMMs in exec_linear_attn.go:
//   1. linear_attn_chunk_prep:        L2-norm Q/K, compute chunk inclusive g_cum, pack [BH, NC, 64, D]
//   2. linear_attn_chunk_solve_t_mask: solve unit lower-triangular T = (I + strictLower(beta*G*KK))^-1
//                                      and apply causal G = exp(g_i - g_j) mask to QK in-place
//   3. linear_attn_chunk_scale_qk:    scale Q_ch *= exp(g_cum[i]) and K_ch *= exp(g_last - g_cum[j])
//   4. linear_attn_scale_state_f32:   scale S[bh] *= exp(g_cum[bh, c, 63]) before rank-C state update
//   5. linear_attn_chunk_store_out:   unpack O[BH, NC, 64, Dv] -> BSHD/BHSD out_ptr (t < S)

extern "C" __global__ __launch_bounds__(128, 4) void linear_attn_chunk_prep(
    const uint8_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_ptr,
    const uint8_t* __restrict__ v_ptr,
    const uint8_t* __restrict__ g_ptr,
    const uint8_t* __restrict__ beta_ptr,
    float* __restrict__ q_ch,
    float* __restrict__ k_ch,
    float* __restrict__ w_raw,
    float* __restrict__ v_beta,
    float* __restrict__ g_cum_out,
    float* __restrict__ beta_ch_out,
    uint64_t seg_start,
    uint64_t seg_chunks,
    LinearAttnSpec spec
) {
    constexpr uint32_t CHUNK = 64U;
    const uint64_t c = blockIdx.x;
    const uint64_t h = blockIdx.y;
    const uint64_t b = blockIdx.z;
    const uint32_t lane = threadIdx.x;     // 0..31
    const uint32_t warp_id = threadIdx.y;  // 0..3
    const uint32_t tid = warp_id * 32U + lane;

    const uint64_t S = spec.S;
    const uint64_t Dk = spec.head_k_dim;
    const uint64_t Dv = spec.head_v_dim;
    const uint64_t Hk = spec.num_k_heads;
    const uint64_t Hv = spec.num_v_heads;
    const uint64_t hk = spec.tiled_kv_heads ? (h % Hk) : (h / (Hv / Hk));
    const uint64_t bh = b * Hv + h;
    const uint64_t ch_idx = bh * seg_chunks + c;

    uint64_t qk_base, qk_stride_t;
    uint64_t vo_base, vo_stride_t;
    uint64_t gb_base, gb_stride_t;
    if (spec.is_bshd) {
        qk_base = (b * S * Hk + hk) * Dk;
        qk_stride_t = Hk * Dk;
        vo_base = (b * S * Hv + h) * Dv;
        vo_stride_t = Hv * Dv;
        gb_base = b * S * Hv + h;
        gb_stride_t = Hv;
    } else {
        qk_base = ((b * Hk + hk) * S) * Dk;
        qk_stride_t = Dk;
        vo_base = ((b * Hv + h) * S) * Dv;
        vo_stride_t = Dv;
        gb_base = (b * Hv + h) * S;
        gb_stride_t = 1ULL;
    }

    __shared__ float s_g[CHUNK];
    __shared__ float s_beta[CHUNK];
    __shared__ float s_wscale[CHUNK];

    const uint64_t chunk_t0 = seg_start + c * static_cast<uint64_t>(CHUNK);
    if (tid < CHUNK) {
        const uint64_t t = chunk_t0 + tid;
        if (t < S) {
            s_g[tid] = la_load_f32(g_ptr, gb_base + t * gb_stride_t, spec.g_dt);
            s_beta[tid] = la_load_f32(beta_ptr, gb_base + t * gb_stride_t, spec.beta_dt);
        } else {
            s_g[tid] = 0.0f;
            s_beta[tid] = 0.0f;
        }
    }
    __syncthreads();

    // Inclusive prefix sum of s_g[0..63] in 2 warps (warp 0 computes prefix of 0..31, warp 1 of 32..63).
    if (warp_id < 2U) {
        float val = s_g[tid];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float prev = __shfl_up_sync(0xFFFFFFFFU, val, off);
            if (lane >= static_cast<uint32_t>(off)) val += prev;
        }
        s_g[tid] = val;
    }
    __syncthreads();
    if (tid < CHUNK) {
        float gc = s_g[tid];
        if (tid >= 32U) gc += s_g[31];
        s_g[tid] = gc;
        g_cum_out[ch_idx * static_cast<uint64_t>(CHUNK) + tid] = gc;
        beta_ch_out[ch_idx * static_cast<uint64_t>(CHUNK) + tid] = s_beta[tid];
        s_wscale[tid] = s_beta[tid] * expf(gc);
    }
    __syncthreads();

    const uint32_t qkv_dt = spec.qkv_dt;
    const bool use_norm = (spec.use_qk_l2_norm != 0U);
    const float q_scale = spec.query_scale_f32;
    const uint64_t ch_k_base = ch_idx * static_cast<uint64_t>(CHUNK) * Dk;
    const uint64_t ch_v_base = ch_idx * static_cast<uint64_t>(CHUNK) * Dv;

    // Each of the 4 warps processes 16 tokens, 32 lanes coalesced along Dk / Dv.
    // Register-cache Q and K when Dk <= 256 (<= 8 floats/lane) to avoid loading Q/K twice.
    for (uint32_t i = warp_id; i < CHUNK; i += 4U) {
        const uint64_t t = chunk_t0 + i;
        const uint64_t dst_k = ch_k_base + static_cast<uint64_t>(i) * Dk;
        const uint64_t dst_v = ch_v_base + static_cast<uint64_t>(i) * Dv;
        if (t < S) {
            const uint64_t qk_off = qk_base + t * qk_stride_t;
            const uint64_t vo_off = vo_base + t * vo_stride_t;
            const float b_val = s_beta[i];
            const float ws_val = s_wscale[i];

            float q_reg[8];
            float k_reg[8];
            float q_sq = 0.0f;
            float k_sq = 0.0f;
            const int n_iters = static_cast<int>((Dk + 31ULL) >> 5);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r >= n_iters) break;
                const uint64_t d = static_cast<uint64_t>(r) * 32ULL + lane;
                if (d < Dk) {
                    float qv = la_load_f32(q_ptr, qk_off + d, qkv_dt);
                    float kv = la_load_f32(k_ptr, qk_off + d, qkv_dt);
                    q_reg[r] = qv;
                    k_reg[r] = kv;
                    if (use_norm) {
                        q_sq = fmaf(qv, qv, q_sq);
                        k_sq = fmaf(kv, kv, k_sq);
                    }
                }
            }
            float inv_q = q_scale;
            float inv_k = 1.0f;
            if (use_norm) {
                inv_q = q_scale * rsqrtf(la_reduce_sum_32(q_sq) + 1e-6f);
                inv_k = rsqrtf(la_reduce_sum_32(k_sq) + 1e-6f);
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r >= n_iters) break;
                const uint64_t d = static_cast<uint64_t>(r) * 32ULL + lane;
                if (d < Dk) {
                    float qv = q_reg[r] * inv_q;
                    float kv = k_reg[r] * inv_k;
                    q_ch[dst_k + d] = qv;
                    k_ch[dst_k + d] = kv;
                    w_raw[dst_k + d] = kv * ws_val;
                }
            }
            for (uint64_t d = lane; d < Dv; d += 32ULL) {
                v_beta[dst_v + d] = la_load_f32(v_ptr, vo_off + d, qkv_dt) * b_val;
            }
        } else {
            for (uint64_t d = lane; d < Dk; d += 32ULL) {
                q_ch[dst_k + d] = 0.0f;
                k_ch[dst_k + d] = 0.0f;
                w_raw[dst_k + d] = 0.0f;
            }
            for (uint64_t d = lane; d < Dv; d += 32ULL) {
                v_beta[dst_v + d] = 0.0f;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(64, 4) void linear_attn_chunk_solve_t_mask(
    float* __restrict__ kk_t_ptr,
    float* __restrict__ qk_attn_ptr,
    const float* __restrict__ g_cum,
    const float* __restrict__ beta_ch,
    uint64_t total_chunks
) {
    constexpr int C = 64;
    const uint64_t ch = blockIdx.x;
    if (ch >= total_chunks) return;
    const int tid = threadIdx.x; // 0..63

    // Pack L^T in upper triangle (s_M[col][row] = L[row][col], row > col) and T in lower
    // triangle (s_M[row][col] = T[row][col], row > col) — halves SMEM to 16.6 KiB for 2x occupancy!
    __shared__ float s_g[C];
    __shared__ float s_beta[C];
    __shared__ float s_M[C][C + 1];

    s_g[tid] = g_cum[ch * 64ULL + tid];
    s_beta[tid] = beta_ch[ch * 64ULL + tid];
    __syncthreads();

    float* kk_ch = kk_t_ptr + ch * 4096ULL;
    float* qk_ch = qk_attn_ptr + ch * 4096ULL;
    const float g_col = s_g[tid];

    for (int row = 0; row < C; ++row) {
        const uint32_t idx = static_cast<uint32_t>(row) * 64U + static_cast<uint32_t>(tid);
        if (tid < row) {
            const float decay = expf(s_g[row] - g_col);
            s_M[tid][row] = s_beta[row] * decay * kk_ch[idx]; // upper triangle stores L^T
            qk_ch[idx] = decay * qk_ch[idx];
        } else if (tid == row) {
            s_M[row][tid] = 1.0f;
        } else {
            qk_ch[idx] = 0.0f;
        }
    }
    __syncthreads();

    // Column-parallel unit lower-triangular inversion: thread tid computes column j = tid of T = L^-1
    // into lower triangle s_M[i][j] (i > j), reading L[i][m] from upper triangle s_M[m][i] (m < i).
    const int j = tid;
    for (int i = j + 1; i < C; ++i) {
        float acc = s_M[j][i]; // m == j term: L[i][j] * T[j][j] = L[i][j] * 1
        for (int m = j + 1; m < i; ++m) {
            acc = fmaf(s_M[m][i], s_M[m][j], acc);
        }
        s_M[i][j] = -acc;
    }
    __syncthreads();

    for (int row = 0; row < C; ++row) {
        float out_v = 0.0f;
        if (tid < row) out_v = s_M[row][tid];
        else if (tid == row) out_v = 1.0f;
        kk_ch[static_cast<uint32_t>(row) * 64U + static_cast<uint32_t>(tid)] = out_v;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void linear_attn_chunk_scale_qk_zero_o(
    const float* __restrict__ q_ch,
    float* __restrict__ k_ch,
    float* __restrict__ wq_mat,
    float* __restrict__ uo_mat,
    const float* __restrict__ g_cum,
    uint64_t total_chunks,
    uint64_t Dk,
    uint64_t Dv
) {
    const uint64_t ch = blockIdx.x;
    if (ch >= total_chunks) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t warp_id = threadIdx.y;
    const uint32_t tid = warp_id * 32U + lane;

    __shared__ float s_exp_g[64];
    __shared__ float s_exp_decay[64];
    const float g_last = g_cum[ch * 64ULL + 63ULL];
    if (tid < 64U) {
        const float gi = g_cum[ch * 64ULL + tid];
        s_exp_g[tid] = expf(gi);
        s_exp_decay[tid] = expf(g_last - gi);
    }
    __syncthreads();

    const uint64_t k_base = ch * 64ULL * Dk;
    const uint64_t qg_dst_base = (ch * 128ULL + 64ULL) * Dk;
    const uint64_t o_dst_base = (ch * 128ULL + 64ULL) * Dv;
    for (uint32_t i = warp_id; i < 64U; i += 4U) {
        const float eg = s_exp_g[i];
        const float ed = s_exp_decay[i];
        const uint64_t row_k = k_base + static_cast<uint64_t>(i) * Dk;
        const uint64_t dst_qg = qg_dst_base + static_cast<uint64_t>(i) * Dk;
        const uint64_t dst_o = o_dst_base + static_cast<uint64_t>(i) * Dv;
        for (uint64_t d = lane; d < Dk; d += 32ULL) {
            wq_mat[dst_qg + d] = q_ch[row_k + d] * eg;
            k_ch[row_k + d] *= ed;
        }
        for (uint64_t d = lane; d < Dv; d += 32ULL) {
            uo_mat[dst_o + d] = 0.0f;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void linear_attn_scale_state_f32(
    float* __restrict__ state_ptr,
    const float* __restrict__ g_cum,
    uint64_t BH,
    uint64_t seg_chunks,
    uint64_t c_idx,
    uint64_t state_elems_per_head
) {
    const uint64_t bh = blockIdx.y;
    if (bh >= BH) return;
    const float scale = expf(g_cum[(bh * seg_chunks + c_idx) * 64ULL + 63ULL]);
    float* s_head = state_ptr + bh * state_elems_per_head;
    if ((state_elems_per_head & 3ULL) == 0ULL && ((reinterpret_cast<uintptr_t>(s_head) & 15ULL) == 0ULL)) {
        const uint64_t n4 = state_elems_per_head >> 2;
        float4* s4 = reinterpret_cast<float4*>(s_head);
        for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n4; idx += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
            float4 v = s4[idx];
            v.x *= scale;
            v.y *= scale;
            v.z *= scale;
            v.w *= scale;
            s4[idx] = v;
        }
    } else {
        for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < state_elems_per_head; idx += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
            s_head[idx] *= scale;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void linear_attn_chunk_store_out(
    const float* __restrict__ uo_mat,
    uint8_t* __restrict__ out_ptr,
    uint64_t seg_start,
    uint64_t seg_chunks,
    uint64_t o_row_stride,
    uint64_t o_row_offset,
    LinearAttnSpec spec
) {
    constexpr uint32_t CHUNK = 64U;
    const uint64_t c = blockIdx.x;
    const uint64_t h = blockIdx.y;
    const uint64_t b = blockIdx.z;
    const uint32_t lane = threadIdx.x;
    const uint32_t warp_id = threadIdx.y;

    const uint64_t S = spec.S;
    const uint64_t Dv = spec.head_v_dim;
    const uint64_t Hv = spec.num_v_heads;
    const uint64_t bh = b * Hv + h;
    const uint64_t ch_idx = bh * seg_chunks + c;

    uint64_t vo_base, vo_stride_t;
    if (spec.is_bshd) {
        vo_base = (b * S * Hv + h) * Dv;
        vo_stride_t = Hv * Dv;
    } else {
        vo_base = ((b * Hv + h) * S) * Dv;
        vo_stride_t = Dv;
    }

    const uint64_t chunk_t0 = seg_start + c * static_cast<uint64_t>(CHUNK);
    const uint64_t src_base = (ch_idx * o_row_stride + o_row_offset) * Dv;
    const uint32_t qkv_dt = spec.qkv_dt;

    for (uint32_t i = warp_id; i < CHUNK; i += 4U) {
        const uint64_t t = chunk_t0 + i;
        if (t >= S) continue;
        const uint64_t src_off = src_base + static_cast<uint64_t>(i) * Dv;
        const uint64_t dst_off = vo_base + t * vo_stride_t;
        for (uint64_t d = lane; d < Dv; d += 32ULL) {
            la_store_f32(out_ptr, dst_off + d, qkv_dt, uo_mat[src_off + d]);
        }
    }
}

// ============================================================================
// 1b. K-Head-Shared Chunkwise Prefill Kernels + Fused Dk=64 State Recurrence
// ============================================================================
// Separates K-head work (Q/K normalization, KK, QK -> B*Hk*segChunks) from V-head
// work (B*Hv*segChunks), giving Hv/Hk (12x on Dory2.0) reduction in Q/K prep and
// KK/QK GEMMs + L2-resident shared Q/K/KK/QK buffers.

extern "C" __global__ __launch_bounds__(128, 4) void linear_attn_chunk_prep_k(
    const uint8_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_ptr,
    float* __restrict__ q_ch_k,
    float* __restrict__ k_ch_k,
    uint64_t seg_start,
    uint64_t seg_chunks,
    LinearAttnSpec spec
) {
    constexpr uint32_t CHUNK = 64U;
    const uint64_t c = blockIdx.x;
    const uint64_t hk = blockIdx.y;
    const uint64_t b = blockIdx.z;
    const uint32_t lane = threadIdx.x;
    const uint32_t warp_id = threadIdx.y;

    const uint64_t S = spec.S;
    const uint64_t Dk = spec.head_k_dim;
    const uint64_t Hk = spec.num_k_heads;
    const uint64_t ch_k = (b * Hk + hk) * seg_chunks + c;

    uint64_t qk_base, qk_stride_t;
    if (spec.is_bshd) {
        qk_base = (b * S * Hk + hk) * Dk;
        qk_stride_t = Hk * Dk;
    } else {
        qk_base = ((b * Hk + hk) * S) * Dk;
        qk_stride_t = Dk;
    }

    const uint64_t chunk_t0 = seg_start + c * static_cast<uint64_t>(CHUNK);
    const uint64_t ch_k_base = ch_k * static_cast<uint64_t>(CHUNK) * Dk;
    const uint32_t qkv_dt = spec.qkv_dt;
    const bool use_norm = (spec.use_qk_l2_norm != 0U);
    const float q_scale = spec.query_scale_f32;
    const int n_iters = static_cast<int>((Dk + 31ULL) >> 5);

    for (uint32_t i = warp_id; i < CHUNK; i += 4U) {
        const uint64_t t = chunk_t0 + i;
        const uint64_t dst_k = ch_k_base + static_cast<uint64_t>(i) * Dk;
        if (t < S) {
            const uint64_t qk_off = qk_base + t * qk_stride_t;
            float q_reg[8];
            float k_reg[8];
            float q_sq = 0.0f;
            float k_sq = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r >= n_iters) break;
                const uint64_t d = static_cast<uint64_t>(r) * 32ULL + lane;
                if (d < Dk) {
                    float qv = la_load_f32(q_ptr, qk_off + d, qkv_dt);
                    float kv = la_load_f32(k_ptr, qk_off + d, qkv_dt);
                    q_reg[r] = qv;
                    k_reg[r] = kv;
                    if (use_norm) {
                        q_sq = fmaf(qv, qv, q_sq);
                        k_sq = fmaf(kv, kv, k_sq);
                    }
                }
            }
            float inv_q = q_scale;
            float inv_k = 1.0f;
            if (use_norm) {
                inv_q = q_scale * rsqrtf(la_reduce_sum_32(q_sq) + 1e-6f);
                inv_k = rsqrtf(la_reduce_sum_32(k_sq) + 1e-6f);
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r >= n_iters) break;
                const uint64_t d = static_cast<uint64_t>(r) * 32ULL + lane;
                if (d < Dk) {
                    q_ch_k[dst_k + d] = q_reg[r] * inv_q;
                    k_ch_k[dst_k + d] = k_reg[r] * inv_k;
                }
            }
        } else {
            for (uint64_t d = lane; d < Dk; d += 32ULL) {
                q_ch_k[dst_k + d] = 0.0f;
                k_ch_k[dst_k + d] = 0.0f;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void linear_attn_chunk_prep_v(
    const uint8_t* __restrict__ v_ptr,
    const uint8_t* __restrict__ g_ptr,
    const uint8_t* __restrict__ beta_ptr,
    const float* __restrict__ q_ch_k,
    const float* __restrict__ k_ch_k,
    float* __restrict__ w_raw,
    float* __restrict__ v_beta,
    float* __restrict__ g_cum_out,
    float* __restrict__ beta_ch_out,
    float* __restrict__ wq_mat_opt,   // non-null only for fallback path (writes Q_g to rows 64..127)
    float* __restrict__ k_dec_opt,    // non-null only for fallback path (writes K_decay)
    float* __restrict__ uo_mat_opt,   // non-null only for fallback path (zeros O rows 64..127)
    uint64_t seg_start,
    uint64_t seg_chunks,
    LinearAttnSpec spec
) {
    constexpr uint32_t CHUNK = 64U;
    const uint64_t c = blockIdx.x;
    const uint64_t h = blockIdx.y;
    const uint64_t b = blockIdx.z;
    const uint32_t lane = threadIdx.x;
    const uint32_t warp_id = threadIdx.y;
    const uint32_t tid = warp_id * 32U + lane;

    const uint64_t S = spec.S;
    const uint64_t Dk = spec.head_k_dim;
    const uint64_t Dv = spec.head_v_dim;
    const uint64_t Hk = spec.num_k_heads;
    const uint64_t Hv = spec.num_v_heads;
    const uint64_t hk = spec.tiled_kv_heads ? (h % Hk) : (h / (Hv / Hk));
    const uint64_t ch_k = (b * Hk + hk) * seg_chunks + c;
    const uint64_t ch_v = (b * Hv + h) * seg_chunks + c;

    uint64_t vo_base, vo_stride_t, gb_base, gb_stride_t;
    if (spec.is_bshd) {
        vo_base = (b * S * Hv + h) * Dv;
        vo_stride_t = Hv * Dv;
        gb_base = b * S * Hv + h;
        gb_stride_t = Hv;
    } else {
        vo_base = ((b * Hv + h) * S) * Dv;
        vo_stride_t = Dv;
        gb_base = (b * Hv + h) * S;
        gb_stride_t = 1ULL;
    }

    __shared__ float s_g[CHUNK];
    __shared__ float s_beta[CHUNK];
    __shared__ float s_wscale[CHUNK];
    __shared__ float s_exp_g[CHUNK];
    __shared__ float s_exp_dec[CHUNK];

    const uint64_t chunk_t0 = seg_start + c * static_cast<uint64_t>(CHUNK);
    if (tid < CHUNK) {
        const uint64_t t = chunk_t0 + tid;
        if (t < S) {
            s_g[tid] = la_load_f32(g_ptr, gb_base + t * gb_stride_t, spec.g_dt);
            s_beta[tid] = la_load_f32(beta_ptr, gb_base + t * gb_stride_t, spec.beta_dt);
        } else {
            s_g[tid] = 0.0f;
            s_beta[tid] = 0.0f;
        }
    }
    __syncthreads();

    if (warp_id < 2U) {
        float val = s_g[tid];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float prev = __shfl_up_sync(0xFFFFFFFFU, val, off);
            if (lane >= static_cast<uint32_t>(off)) val += prev;
        }
        s_g[tid] = val;
    }
    __syncthreads();

    const bool write_fallback = (wq_mat_opt != nullptr);
    const float g_last = s_g[63] + s_g[31];
    if (tid < CHUNK) {
        float gc = s_g[tid];
        if (tid >= 32U) gc += s_g[31];
        s_g[tid] = gc;
        g_cum_out[ch_v * static_cast<uint64_t>(CHUNK) + tid] = gc;
        beta_ch_out[ch_v * static_cast<uint64_t>(CHUNK) + tid] = s_beta[tid];
        float eg = __expf(gc);
        s_wscale[tid] = s_beta[tid] * eg;
        if (write_fallback) {
            s_exp_g[tid] = eg;
            s_exp_dec[tid] = __expf(g_last - gc);
        }
    }
    __syncthreads();

    const uint64_t src_k_base = ch_k * static_cast<uint64_t>(CHUNK) * Dk;
    const uint64_t dst_k_base = ch_v * static_cast<uint64_t>(CHUNK) * Dk;
    const uint64_t dst_v_base = ch_v * static_cast<uint64_t>(CHUNK) * Dv;
    const uint64_t qg_dst_base = (ch_v * 128ULL + 64ULL) * Dk;
    const uint64_t o_dst_base = (ch_v * 128ULL + 64ULL) * Dv;
    const uint32_t qkv_dt = spec.qkv_dt;

    for (uint32_t i = warp_id; i < CHUNK; i += 4U) {
        const uint64_t t = chunk_t0 + i;
        const uint64_t src_k = src_k_base + static_cast<uint64_t>(i) * Dk;
        const uint64_t dst_k = dst_k_base + static_cast<uint64_t>(i) * Dk;
        const uint64_t dst_v = dst_v_base + static_cast<uint64_t>(i) * Dv;
        const float b_val = s_beta[i];
        const float ws_val = s_wscale[i];

        if (write_fallback) {
            const float eg = s_exp_g[i];
            const float ed = s_exp_dec[i];
            const uint64_t dst_qg = qg_dst_base + static_cast<uint64_t>(i) * Dk;
            const uint64_t dst_o = o_dst_base + static_cast<uint64_t>(i) * Dv;
            for (uint64_t d = lane; d < Dk; d += 32ULL) {
                float kv = k_ch_k[src_k + d];
                w_raw[dst_k + d] = kv * ws_val;
                k_dec_opt[dst_k + d] = kv * ed;
                wq_mat_opt[dst_qg + d] = q_ch_k[src_k + d] * eg;
            }
            for (uint64_t d = lane; d < Dv; d += 32ULL) {
                uo_mat_opt[dst_o + d] = 0.0f;
            }
        } else if ((Dk & 3ULL) == 0ULL) {
            const uint64_t dk4 = Dk >> 2;
            const float4* k4 = reinterpret_cast<const float4*>(k_ch_k + src_k);
            float4* w4 = reinterpret_cast<float4*>(w_raw + dst_k);
            for (uint64_t d4 = lane; d4 < dk4; d4 += 32ULL) {
                float4 kv = k4[d4];
                kv.x *= ws_val;
                kv.y *= ws_val;
                kv.z *= ws_val;
                kv.w *= ws_val;
                w4[d4] = kv;
            }
        } else {
            for (uint64_t d = lane; d < Dk; d += 32ULL) {
                w_raw[dst_k + d] = k_ch_k[src_k + d] * ws_val;
            }
        }

        if (t < S) {
            const uint64_t vo_off = vo_base + t * vo_stride_t;
            for (uint64_t d = lane; d < Dv; d += 32ULL) {
                v_beta[dst_v + d] = la_load_f32(v_ptr, vo_off + d, qkv_dt) * b_val;
            }
        } else {
            for (uint64_t d = lane; d < Dv; d += 32ULL) {
                v_beta[dst_v + d] = 0.0f;
            }
        }
    }
}

// BF16-output variant of linear_attn_chunk_prep_v for BF16 Tensor Core chunkwise prefill:
// halves DRAM bandwidth of w_raw and v_beta (36 MiB + 18 MiB instead of 72 + 36 MiB on Dory2.0).
extern "C" __global__ __launch_bounds__(128, 4) void linear_attn_chunk_prep_v_bf16(
    const uint8_t* __restrict__ v_ptr,
    const uint8_t* __restrict__ g_ptr,
    const uint8_t* __restrict__ beta_ptr,
    const float* __restrict__ k_ch_k,
    uint16_t* __restrict__ w_raw_bf16,
    uint16_t* __restrict__ v_beta_bf16,
    float* __restrict__ g_cum_out,
    float* __restrict__ beta_ch_out,
    uint64_t seg_start,
    uint64_t seg_chunks,
    LinearAttnSpec spec
) {
    constexpr uint32_t CHUNK = 64U;
    const uint64_t c = blockIdx.x;
    const uint64_t h = blockIdx.y;
    const uint64_t b = blockIdx.z;
    const uint32_t lane = threadIdx.x;
    const uint32_t warp_id = threadIdx.y;
    const uint32_t tid = warp_id * 32U + lane;

    const uint64_t S = spec.S;
    const uint64_t Dk = spec.head_k_dim;
    const uint64_t Dv = spec.head_v_dim;
    const uint64_t Hk = spec.num_k_heads;
    const uint64_t Hv = spec.num_v_heads;
    const uint64_t hk = spec.tiled_kv_heads ? (h % Hk) : (h / (Hv / Hk));
    const uint64_t ch_k = (b * Hk + hk) * seg_chunks + c;
    const uint64_t ch_v = (b * Hv + h) * seg_chunks + c;

    uint64_t vo_base, vo_stride_t, gb_base, gb_stride_t;
    if (spec.is_bshd) {
        vo_base = (b * S * Hv + h) * Dv;
        vo_stride_t = Hv * Dv;
        gb_base = b * S * Hv + h;
        gb_stride_t = Hv;
    } else {
        vo_base = ((b * Hv + h) * S) * Dv;
        vo_stride_t = Dv;
        gb_base = (b * Hv + h) * S;
        gb_stride_t = 1ULL;
    }

    __shared__ float s_g[CHUNK];
    __shared__ float s_beta[CHUNK];
    __shared__ float s_wscale[CHUNK];

    const uint64_t chunk_t0 = seg_start + c * static_cast<uint64_t>(CHUNK);
    if (tid < CHUNK) {
        const uint64_t t = chunk_t0 + tid;
        if (t < S) {
            s_g[tid] = la_load_f32(g_ptr, gb_base + t * gb_stride_t, spec.g_dt);
            s_beta[tid] = la_load_f32(beta_ptr, gb_base + t * gb_stride_t, spec.beta_dt);
        } else {
            s_g[tid] = 0.0f;
            s_beta[tid] = 0.0f;
        }
    }
    __syncthreads();

    if (warp_id < 2U) {
        float val = s_g[tid];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float prev = __shfl_up_sync(0xFFFFFFFFU, val, off);
            if (lane >= static_cast<uint32_t>(off)) val += prev;
        }
        s_g[tid] = val;
    }
    __syncthreads();

    if (tid < CHUNK) {
        float gc = s_g[tid];
        if (tid >= 32U) gc += s_g[31];
        s_g[tid] = gc;
        g_cum_out[ch_v * static_cast<uint64_t>(CHUNK) + tid] = gc;
        beta_ch_out[ch_v * static_cast<uint64_t>(CHUNK) + tid] = s_beta[tid];
        s_wscale[tid] = s_beta[tid] * __expf(gc);
    }
    __syncthreads();

    const uint64_t src_k_base = ch_k * static_cast<uint64_t>(CHUNK) * Dk;
    const uint64_t dst_k_base = ch_v * static_cast<uint64_t>(CHUNK) * Dk;
    const uint64_t dst_v_base = ch_v * static_cast<uint64_t>(CHUNK) * Dv;
    const uint32_t qkv_dt = spec.qkv_dt;

    for (uint32_t i = warp_id; i < CHUNK; i += 4U) {
        const uint64_t t = chunk_t0 + i;
        const uint64_t src_k = src_k_base + static_cast<uint64_t>(i) * Dk;
        const uint64_t dst_k = dst_k_base + static_cast<uint64_t>(i) * Dk;
        const uint64_t dst_v = dst_v_base + static_cast<uint64_t>(i) * Dv;
        const float b_val = s_beta[i];
        const float ws_val = s_wscale[i];

        if ((Dk & 3ULL) == 0ULL) {
            const uint64_t dk4 = Dk >> 2;
            const float4* k4 = reinterpret_cast<const float4*>(k_ch_k + src_k);
            uint2* w2 = reinterpret_cast<uint2*>(w_raw_bf16 + dst_k);
            for (uint64_t d4 = lane; d4 < dk4; d4 += 32ULL) {
                float4 kv = k4[d4];
                uint32_t p0 = static_cast<uint32_t>(f32_to_bf16(kv.x * ws_val)) | (static_cast<uint32_t>(f32_to_bf16(kv.y * ws_val)) << 16);
                uint32_t p1 = static_cast<uint32_t>(f32_to_bf16(kv.z * ws_val)) | (static_cast<uint32_t>(f32_to_bf16(kv.w * ws_val)) << 16);
                w2[d4] = make_uint2(p0, p1);
            }
        } else {
            for (uint64_t d = lane; d < Dk; d += 32ULL) {
                w_raw_bf16[dst_k + d] = f32_to_bf16(k_ch_k[src_k + d] * ws_val);
            }
        }

        if (t < S) {
            const uint64_t vo_off = vo_base + t * vo_stride_t;
            for (uint64_t d = lane; d < Dv; d += 32ULL) {
                v_beta_bf16[dst_v + d] = f32_to_bf16(la_load_f32(v_ptr, vo_off + d, qkv_dt) * b_val);
            }
        } else {
            for (uint64_t d = lane; d < Dv; d += 32ULL) {
                v_beta_bf16[dst_v + d] = 0U;
            }
        }
    }
}

// Parallel 4x(16x16) block unit lower-triangular inversion T = (I + strictLower(beta * G * KK))^-1
// + causal G-masked QK, reading L2-cached K-head-shared kk_k and qk_k.
// Packed single-matrix SMEM (17.2 KiB -> 4-5 CTAs/SM): strictly-lower L stored transposed in upper
// triangle s_M[col][row] (col < row), lower-triangular T stored in lower triangle s_M[row][col] (col <= row).
// Uses shifted factorized exp (128 __expf instead of 2016) and vectorized float4/uint2 global I/O.
// Block: (256, 1, 1), Grid: (seg_chunks, Hv, B).
template <bool OUT_BF16>
__device__ __forceinline__ void linear_attn_chunk_solve_t_mask_shared_impl(
    const float* __restrict__ kk_k,
    const float* __restrict__ qk_k,
    void* __restrict__ t_out_void,
    void* __restrict__ qk_attn_out_void,
    const float* __restrict__ g_cum,
    const float* __restrict__ beta_ch,
    uint64_t seg_chunks,
    uint64_t Hk,
    uint64_t Hv,
    uint32_t tiled_kv
) {
    constexpr int C = 64;
    const uint64_t c_idx = blockIdx.x;
    const uint64_t hv = blockIdx.y;
    const uint64_t b = blockIdx.z;
    const uint64_t hk = tiled_kv ? (hv % Hk) : (hv / (Hv / Hk));
    const uint64_t ch_k = (b * Hk + hk) * seg_chunks + c_idx;
    const uint64_t ch_v = (b * Hv + hv) * seg_chunks + c_idx;
    const int tid = threadIdx.x; // 0..255

    __shared__ float s_g[C];
    __shared__ float s_beta[C];
    __shared__ float s_ep[C];
    __shared__ float s_em[C];
    __shared__ int s_fast_exp;
    // Upper triangle (r < c) stores L[c][r]; lower triangle + diag (r >= c) stores T[r][c].
    __shared__ float s_M[C][C + 1];

    if (tid == 0) s_fast_exp = 1;
    if (tid < C) {
        s_g[tid] = g_cum[ch_v * 64ULL + tid];
        s_beta[tid] = beta_ch[ch_v * 64ULL + tid];
    }
    __syncthreads();

    if (tid < C) {
        const float g_mid = 0.5f * (s_g[0] + s_g[C - 1]);
        const float d = s_g[tid] - g_mid;
        if (fabsf(d) >= 40.0f) {
            s_fast_exp = 0;
        } else {
            s_ep[tid] = __expf(d);
            s_em[tid] = __expf(-d);
        }
    }
    __syncthreads();

    const bool use_fast_exp = (s_fast_exp != 0);
    const float* kk_src = kk_k + ch_k * 4096ULL;
    const float* qk_src = qk_k + ch_k * 4096ULL;
    float4* t_dst_f4 = reinterpret_cast<float4*>(static_cast<float*>(t_out_void) + ch_v * 4096ULL);
    float4* qk_dst_f4 = reinterpret_cast<float4*>(static_cast<float*>(qk_attn_out_void) + ch_v * 4096ULL);
    uint2* t_dst_u2 = reinterpret_cast<uint2*>(static_cast<uint16_t*>(t_out_void) + ch_v * 4096ULL);
    uint2* qk_dst_u2 = reinterpret_cast<uint2*>(static_cast<uint16_t*>(qk_attn_out_void) + ch_v * 4096ULL);

    // 16 threads/row x 16 rows/iter x 4 iters = 64x64 with vectorized 128-bit reads & 64/128-bit writes!
    const int r_blk = tid >> 4;        // 0..15
    const int c4_idx = tid & 15;       // 0..15
    const int c4 = c4_idx << 2;        // 0, 4, ..., 60
    const float em0 = s_em[c4 + 0];
    const float em1 = s_em[c4 + 1];
    const float em2 = s_em[c4 + 2];
    const float em3 = s_em[c4 + 3];
    const float g0 = s_g[c4 + 0];
    const float g1 = s_g[c4 + 1];
    const float g2 = s_g[c4 + 2];
    const float g3 = s_g[c4 + 3];

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int row = r_blk + step * 16;
        const uint32_t v_idx = static_cast<uint32_t>(row) * 16U + static_cast<uint32_t>(c4_idx);
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        if (c4 <= row) {
            const float4 qkv = reinterpret_cast<const float4*>(qk_src)[v_idx];
            const float4 kkv = (c4 < row) ? reinterpret_cast<const float4*>(kk_src)[v_idx]
                                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float b_row = s_beta[row];
            const float ep_row = s_ep[row];
            const float g_row = s_g[row];
            const float q_arr[4] = {qkv.x, qkv.y, qkv.z, qkv.w};
            const float k_arr[4] = {kkv.x, kkv.y, kkv.z, kkv.w};
            const float em_arr[4] = {em0, em1, em2, em3};
            const float gc_arr[4] = {g0, g1, g2, g3};
            float qo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = c4 + j;
                if (col < row) {
                    const float decay = use_fast_exp ? (ep_row * em_arr[j]) : __expf(g_row - gc_arr[j]);
                    s_M[col][row] = b_row * decay * k_arr[j];
                    qo[j] = decay * q_arr[j];
                } else if (col == row) {
                    qo[j] = q_arr[j];
                }
            }
            q0 = qo[0]; q1 = qo[1]; q2 = qo[2]; q3 = qo[3];
        }
        if constexpr (OUT_BF16) {
            uint32_t p0 = static_cast<uint32_t>(f32_to_bf16(q0)) | (static_cast<uint32_t>(f32_to_bf16(q1)) << 16);
            uint32_t p1 = static_cast<uint32_t>(f32_to_bf16(q2)) | (static_cast<uint32_t>(f32_to_bf16(q3)) << 16);
            qk_dst_u2[v_idx] = make_uint2(p0, p1);
        } else {
            qk_dst_f4[v_idx] = make_float4(q0, q1, q2, q3);
        }
    }
    __syncthreads();

    // Phase A: invert the four 16x16 diagonal blocks simultaneously (64 threads, max 105 FMAs).
    if (tid < 64) {
        const int blk = tid >> 4;
        const int j = tid & 15;
        const int base = blk << 4;
        s_M[base + j][base + j] = 1.0f;
        for (int i = j + 1; i < 16; ++i) {
            float acc = s_M[base + j][base + i]; // L[base+i][base+j]
            for (int m = j + 1; m < i; ++m) {
                acc = fmaf(s_M[base + m][base + i], s_M[base + m][base + j], acc);
            }
            s_M[base + i][base + j] = -acc; // T[base+i][base+j]
        }
    }
    __syncthreads();

    // Phase B: compute all 6 off-diagonal 16x16 blocks with all 256 threads (1 element (r, c)/thread).
    const int r = tid >> 4;
    const int c = tid & 15;

    {
        float m10 = 0.0f, m21 = 0.0f, m32 = 0.0f;
        #pragma unroll
        for (int k = c; k < 16; ++k) {
            m10 = fmaf(s_M[k][16 + r],      s_M[k][c],           m10);
            m21 = fmaf(s_M[16 + k][32 + r], s_M[16 + k][16 + c], m21);
            m32 = fmaf(s_M[32 + k][48 + r], s_M[32 + k][32 + c], m32);
        }
        s_M[16 + r][c]      = -m10;
        s_M[32 + r][16 + c] = -m21;
        s_M[48 + r][32 + c] = -m32;
        __syncthreads();
        float t10 = 0.0f, t21 = 0.0f, t32 = 0.0f;
        for (int k = 0; k <= r; ++k) {
            t10 = fmaf(s_M[16 + r][16 + k], s_M[16 + k][c],      t10);
            t21 = fmaf(s_M[32 + r][32 + k], s_M[32 + k][16 + c], t21);
            t32 = fmaf(s_M[48 + r][48 + k], s_M[48 + k][32 + c], t32);
        }
        __syncthreads();
        s_M[16 + r][c]      = t10;
        s_M[32 + r][16 + c] = t21;
        s_M[48 + r][32 + c] = t32;
        __syncthreads();
    }

    {
        float m20 = 0.0f, m31 = 0.0f;
        #pragma unroll
        for (int k = c; k < 16; ++k) {
            m20 = fmaf(s_M[k][32 + r],      s_M[k][c],           m20);
            m31 = fmaf(s_M[16 + k][48 + r], s_M[16 + k][16 + c], m31);
        }
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            m20 = fmaf(s_M[16 + k][32 + r], s_M[16 + k][c],      m20);
            m31 = fmaf(s_M[32 + k][48 + r], s_M[32 + k][16 + c], m31);
        }
        s_M[32 + r][c]      = -m20;
        s_M[48 + r][16 + c] = -m31;
        __syncthreads();
        float t20 = 0.0f, t31 = 0.0f;
        for (int k = 0; k <= r; ++k) {
            t20 = fmaf(s_M[32 + r][32 + k], s_M[32 + k][c],      t20);
            t31 = fmaf(s_M[48 + r][48 + k], s_M[48 + k][16 + c], t31);
        }
        __syncthreads();
        s_M[32 + r][c]      = t20;
        s_M[48 + r][16 + c] = t31;
        __syncthreads();
    }

    {
        float m30 = 0.0f;
        #pragma unroll
        for (int k = c; k < 16; ++k) {
            m30 = fmaf(s_M[k][48 + r], s_M[k][c], m30);
        }
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            m30 = fmaf(s_M[16 + k][48 + r], s_M[16 + k][c], m30);
            m30 = fmaf(s_M[32 + k][48 + r], s_M[32 + k][c], m30);
        }
        s_M[48 + r][c] = -m30;
        __syncthreads();
        float t30 = 0.0f;
        for (int k = 0; k <= r; ++k) {
            t30 = fmaf(s_M[48 + r][48 + k], s_M[48 + k][c], t30);
        }
        __syncthreads();
        s_M[48 + r][c] = t30;
        __syncthreads();
    }

    // Vectorized coalesced store of lower-triangular T.
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int row = r_blk + step * 16;
        const uint32_t v_idx = static_cast<uint32_t>(row) * 16U + static_cast<uint32_t>(c4_idx);
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        if (c4 <= row) {
            t0 = s_M[row][c4 + 0];
            if (c4 + 1 <= row) t1 = s_M[row][c4 + 1];
            if (c4 + 2 <= row) t2 = s_M[row][c4 + 2];
            if (c4 + 3 <= row) t3 = s_M[row][c4 + 3];
        }
        if constexpr (OUT_BF16) {
            uint32_t p0 = static_cast<uint32_t>(f32_to_bf16(t0)) | (static_cast<uint32_t>(f32_to_bf16(t1)) << 16);
            uint32_t p1 = static_cast<uint32_t>(f32_to_bf16(t2)) | (static_cast<uint32_t>(f32_to_bf16(t3)) << 16);
            t_dst_u2[v_idx] = make_uint2(p0, p1);
        } else {
            t_dst_f4[v_idx] = make_float4(t0, t1, t2, t3);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void linear_attn_chunk_solve_t_mask_shared(
    const float* __restrict__ kk_k,
    const float* __restrict__ qk_k,
    float* __restrict__ t_out,
    float* __restrict__ qk_attn_out,
    const float* __restrict__ g_cum,
    const float* __restrict__ beta_ch,
    uint64_t seg_chunks,
    uint64_t Hk,
    uint64_t Hv,
    uint32_t tiled_kv
) {
    linear_attn_chunk_solve_t_mask_shared_impl<false>(
        kk_k, qk_k, t_out, qk_attn_out, g_cum, beta_ch, seg_chunks, Hk, Hv, tiled_kv);
}

extern "C" __global__ __launch_bounds__(256, 4) void linear_attn_chunk_solve_t_mask_shared_bf16(
    const float* __restrict__ kk_k,
    const float* __restrict__ qk_k,
    uint16_t* __restrict__ t_out,
    uint16_t* __restrict__ qk_attn_out,
    const float* __restrict__ g_cum,
    const float* __restrict__ beta_ch,
    uint64_t seg_chunks,
    uint64_t Hk,
    uint64_t Hv,
    uint32_t tiled_kv
) {
    linear_attn_chunk_solve_t_mask_shared_impl<true>(
        kk_k, qk_k, t_out, qk_attn_out, g_cum, beta_ch, seg_chunks, Hk, Hv, tiled_kv);
}

// ============================================================================
// 2. General Fallback Kernels (Arbitrary Dk and Float64)
// ============================================================================
// Block: (32, 4, 1) = 128 threads (4 warps, 1 Dv column per warp = 4 cols/block).
// Grid:  (num_v_heads, B, ceil(Dv / 4)).
// Supports arbitrary Dk: uses register-resident state for Dk <= 256, and
// state_ws_ptr (allocated [B, Hv, Dk, Dv]) for Dk > 256.

extern "C" __global__ __launch_bounds__(128, 2) void fused_linear_attn_general_f32(
    const uint8_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_ptr,
    const uint8_t* __restrict__ v_ptr,
    const uint8_t* __restrict__ g_ptr,
    const uint8_t* __restrict__ beta_ptr,
    const uint8_t* __restrict__ init_state_ptr,
    uint8_t* __restrict__ out_ptr,
    float* __restrict__ state_buf_ptr,
    LinearAttnSpec spec
) {
    const uint64_t h = blockIdx.x;
    const uint64_t b = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t warp_id = threadIdx.y;
    const uint64_t col = static_cast<uint64_t>(blockIdx.z) * 4ULL + warp_id;
    if (col >= spec.head_v_dim) return;

    const uint64_t Dk = spec.head_k_dim;
    const uint64_t Dv = spec.head_v_dim;
    const uint64_t S = spec.S;
    const uint64_t Hk = spec.num_k_heads;
    const uint64_t Hv = spec.num_v_heads;
    const uint64_t hk = spec.tiled_kv_heads ? (h % Hk) : (h / (Hv / Hk));

    uint64_t qk_base, qk_stride_t, vo_base, vo_stride_t, gb_base, gb_stride_t;
    if (spec.is_bshd) {
        qk_base = (b * S * Hk + hk) * Dk;
        qk_stride_t = Hk * Dk;
        vo_base = (b * S * Hv + h) * Dv;
        vo_stride_t = Hv * Dv;
        gb_base = b * S * Hv + h;
        gb_stride_t = Hv;
    } else {
        qk_base = ((b * Hk + hk) * S) * Dk;
        qk_stride_t = Dk;
        vo_base = ((b * Hv + h) * S) * Dv;
        vo_stride_t = Dv;
        gb_base = (b * Hv + h) * S;
        gb_stride_t = 1ULL;
    }

    const uint64_t state_head_base = (b * Hv + h) * (Dk * Dv);
    const bool use_regs = (Dk <= 256ULL);
    float s_reg[8];
    if (use_regs) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            uint64_t row = static_cast<uint64_t>(r) * 32ULL + lane;
            s_reg[r] = (spec.has_init_state && row < Dk)
                ? la_load_f32(init_state_ptr, state_head_base + row * Dv + col, spec.state_dt)
                : 0.0f;
        }
    } else {
        for (uint64_t row = lane; row < Dk; row += 32ULL) {
            state_buf_ptr[state_head_base + row * Dv + col] = spec.has_init_state
                ? la_load_f32(init_state_ptr, state_head_base + row * Dv + col, spec.state_dt)
                : 0.0f;
        }
    }

    for (uint64_t t = 0ULL; t < S; ++t) {
        const uint64_t qk_off = qk_base + t * qk_stride_t;
        const uint64_t vo_off = vo_base + t * vo_stride_t;
        const uint64_t gb_off = gb_base + t * gb_stride_t;

        float inv_q = spec.query_scale_f32;
        float inv_k = 1.0f;
        if (spec.use_qk_l2_norm) {
            float q_sq = 0.0f, k_sq = 0.0f;
            for (uint64_t row = lane; row < Dk; row += 32ULL) {
                float qv = la_load_f32(q_ptr, qk_off + row, spec.qkv_dt);
                float kv = la_load_f32(k_ptr, qk_off + row, spec.qkv_dt);
                q_sq = fmaf(qv, qv, q_sq);
                k_sq = fmaf(kv, kv, k_sq);
            }
            q_sq = la_reduce_sum_32(q_sq);
            k_sq = la_reduce_sum_32(k_sq);
            inv_q = spec.query_scale_f32 * rsqrtf(q_sq + 1e-6f);
            inv_k = rsqrtf(k_sq + 1e-6f);
        }

        const float v_col = la_load_f32(v_ptr, vo_off + col, spec.qkv_dt);
        const float g_scalar = (spec.decay_mode == 1U) ? expf(la_load_f32(g_ptr, gb_off, spec.g_dt)) : 1.0f;
        const float beta_val = spec.has_beta ? la_load_f32(beta_ptr, gb_off, spec.beta_dt) : 1.0f;

        if (use_regs) {
            if (spec.decay_mode == 1U) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    s_reg[r] *= g_scalar;
                }
            } else if (spec.decay_mode == 2U) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    uint64_t row = static_cast<uint64_t>(r) * 32ULL + lane;
                    if (row < Dk) s_reg[r] *= expf(la_load_f32(g_ptr, gb_off * Dk + row, spec.g_dt));
                }
            }
            float upd_col = v_col;
            if (spec.has_beta) {
                float kv_part = 0.0f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    uint64_t row = static_cast<uint64_t>(r) * 32ULL + lane;
                    if (row < Dk) {
                        float kv = la_load_f32(k_ptr, qk_off + row, spec.qkv_dt) * inv_k;
                        kv_part = fmaf(s_reg[r], kv, kv_part);
                    }
                }
                upd_col = (v_col - la_reduce_sum_32(kv_part)) * beta_val;
            }
            float out_part = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                uint64_t row = static_cast<uint64_t>(r) * 32ULL + lane;
                if (row < Dk) {
                    float kv = la_load_f32(k_ptr, qk_off + row, spec.qkv_dt) * inv_k;
                    float qv = la_load_f32(q_ptr, qk_off + row, spec.qkv_dt);
                    s_reg[r] = fmaf(kv, upd_col, s_reg[r]);
                    out_part = fmaf(s_reg[r], qv, out_part);
                }
            }
            float out_col = la_reduce_sum_32(out_part) * inv_q;
            if (lane == 0U) {
                la_store_f32(out_ptr, vo_off + col, spec.qkv_dt, out_col);
            }
        } else {
            float kv_part = 0.0f;
            for (uint64_t row = lane; row < Dk; row += 32ULL) {
                float s_val = state_buf_ptr[state_head_base + row * Dv + col];
                if (spec.decay_mode == 1U) {
                    s_val *= g_scalar;
                } else if (spec.decay_mode == 2U) {
                    s_val *= expf(la_load_f32(g_ptr, gb_off * Dk + row, spec.g_dt));
                }
                state_buf_ptr[state_head_base + row * Dv + col] = s_val;
                if (spec.has_beta) {
                    float kv = la_load_f32(k_ptr, qk_off + row, spec.qkv_dt) * inv_k;
                    kv_part = fmaf(s_val, kv, kv_part);
                }
            }
            float upd_col = spec.has_beta ? ((v_col - la_reduce_sum_32(kv_part)) * beta_val) : v_col;
            float out_part = 0.0f;
            for (uint64_t row = lane; row < Dk; row += 32ULL) {
                float kv = la_load_f32(k_ptr, qk_off + row, spec.qkv_dt) * inv_k;
                float qv = la_load_f32(q_ptr, qk_off + row, spec.qkv_dt);
                float s_val = fmaf(kv, upd_col, state_buf_ptr[state_head_base + row * Dv + col]);
                state_buf_ptr[state_head_base + row * Dv + col] = s_val;
                out_part = fmaf(s_val, qv, out_part);
            }
            float out_col = la_reduce_sum_32(out_part) * inv_q;
            if (lane == 0U) {
                la_store_f32(out_ptr, vo_off + col, spec.qkv_dt, out_col);
            }
        }
    }

    if (use_regs && spec.return_final_state) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            uint64_t row = static_cast<uint64_t>(r) * 32ULL + lane;
            if (row < Dk) {
                state_buf_ptr[state_head_base + row * Dv + col] = s_reg[r];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void fused_linear_attn_general_f64(
    const double* __restrict__ q_ptr,
    const double* __restrict__ k_ptr,
    const double* __restrict__ v_ptr,
    const uint8_t* __restrict__ g_ptr,
    const uint8_t* __restrict__ beta_ptr,
    const uint8_t* __restrict__ init_state_ptr,
    double* __restrict__ out_ptr,
    double* __restrict__ state_buf_ptr,
    LinearAttnSpec spec
) {
    const uint64_t h = blockIdx.x;
    const uint64_t b = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t warp_id = threadIdx.y;
    const uint64_t col = static_cast<uint64_t>(blockIdx.z) * 4ULL + warp_id;
    if (col >= spec.head_v_dim) return;

    const uint64_t Dk = spec.head_k_dim;
    const uint64_t Dv = spec.head_v_dim;
    const uint64_t S = spec.S;
    const uint64_t Hk = spec.num_k_heads;
    const uint64_t Hv = spec.num_v_heads;
    const uint64_t hk = spec.tiled_kv_heads ? (h % Hk) : (h / (Hv / Hk));

    uint64_t qk_base, qk_stride_t, vo_base, vo_stride_t, gb_base, gb_stride_t;
    if (spec.is_bshd) {
        qk_base = (b * S * Hk + hk) * Dk;
        qk_stride_t = Hk * Dk;
        vo_base = (b * S * Hv + h) * Dv;
        vo_stride_t = Hv * Dv;
        gb_base = b * S * Hv + h;
        gb_stride_t = Hv;
    } else {
        qk_base = ((b * Hk + hk) * S) * Dk;
        qk_stride_t = Dk;
        vo_base = ((b * Hv + h) * S) * Dv;
        vo_stride_t = Dv;
        gb_base = (b * Hv + h) * S;
        gb_stride_t = 1ULL;
    }

    const uint64_t state_head_base = (b * Hv + h) * (Dk * Dv);
    const bool use_regs = (Dk <= 256ULL);
    double s_reg[8];
    if (use_regs) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            uint64_t row = static_cast<uint64_t>(r) * 32ULL + lane;
            s_reg[r] = (spec.has_init_state && row < Dk)
                ? la_load_f64(init_state_ptr, state_head_base + row * Dv + col, spec.state_dt)
                : 0.0;
        }
    } else {
        for (uint64_t row = lane; row < Dk; row += 32ULL) {
            state_buf_ptr[state_head_base + row * Dv + col] = spec.has_init_state
                ? la_load_f64(init_state_ptr, state_head_base + row * Dv + col, spec.state_dt)
                : 0.0;
        }
    }

    for (uint64_t t = 0ULL; t < S; ++t) {
        const uint64_t qk_off = qk_base + t * qk_stride_t;
        const uint64_t vo_off = vo_base + t * vo_stride_t;
        const uint64_t gb_off = gb_base + t * gb_stride_t;

        double inv_q = spec.query_scale_f64;
        double inv_k = 1.0;
        if (spec.use_qk_l2_norm) {
            double q_sq = 0.0, k_sq = 0.0;
            for (uint64_t row = lane; row < Dk; row += 32ULL) {
                double qv = q_ptr[qk_off + row];
                double kv = k_ptr[qk_off + row];
                q_sq += qv * qv;
                k_sq += kv * kv;
            }
            q_sq = la_reduce_sum_32_f64(q_sq);
            k_sq = la_reduce_sum_32_f64(k_sq);
            inv_q = spec.query_scale_f64 * rsqrt(q_sq + 1e-6);
            inv_k = rsqrt(k_sq + 1e-6);
        }

        const double v_col = v_ptr[vo_off + col];
        const double g_scalar = (spec.decay_mode == 1U) ? exp(la_load_f64(g_ptr, gb_off, spec.g_dt)) : 1.0;
        const double beta_val = spec.has_beta ? la_load_f64(beta_ptr, gb_off, spec.beta_dt) : 1.0;

        if (use_regs) {
            if (spec.decay_mode == 1U) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    s_reg[r] *= g_scalar;
                }
            } else if (spec.decay_mode == 2U) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    uint64_t row = static_cast<uint64_t>(r) * 32ULL + lane;
                    if (row < Dk) s_reg[r] *= exp(la_load_f64(g_ptr, gb_off * Dk + row, spec.g_dt));
                }
            }
            double upd_col = v_col;
            if (spec.has_beta) {
                double kv_part = 0.0;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    uint64_t row = static_cast<uint64_t>(r) * 32ULL + lane;
                    if (row < Dk) {
                        kv_part += s_reg[r] * (k_ptr[qk_off + row] * inv_k);
                    }
                }
                upd_col = (v_col - la_reduce_sum_32_f64(kv_part)) * beta_val;
            }
            double out_part = 0.0;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                uint64_t row = static_cast<uint64_t>(r) * 32ULL + lane;
                if (row < Dk) {
                    double kv = k_ptr[qk_off + row] * inv_k;
                    s_reg[r] += kv * upd_col;
                    out_part += s_reg[r] * q_ptr[qk_off + row];
                }
            }
            double out_col = la_reduce_sum_32_f64(out_part) * inv_q;
            if (lane == 0U) {
                out_ptr[vo_off + col] = out_col;
            }
        } else {
            double kv_part = 0.0;
            for (uint64_t row = lane; row < Dk; row += 32ULL) {
                double s_val = state_buf_ptr[state_head_base + row * Dv + col];
                if (spec.decay_mode == 1U) {
                    s_val *= g_scalar;
                } else if (spec.decay_mode == 2U) {
                    s_val *= exp(la_load_f64(g_ptr, gb_off * Dk + row, spec.g_dt));
                }
                state_buf_ptr[state_head_base + row * Dv + col] = s_val;
                if (spec.has_beta) {
                    kv_part += s_val * (k_ptr[qk_off + row] * inv_k);
                }
            }
            double upd_col = spec.has_beta ? ((v_col - la_reduce_sum_32_f64(kv_part)) * beta_val) : v_col;
            double out_part = 0.0;
            for (uint64_t row = lane; row < Dk; row += 32ULL) {
                double kv = k_ptr[qk_off + row] * inv_k;
                double s_val = state_buf_ptr[state_head_base + row * Dv + col] + kv * upd_col;
                state_buf_ptr[state_head_base + row * Dv + col] = s_val;
                out_part += s_val * q_ptr[qk_off + row];
            }
            double out_col = la_reduce_sum_32_f64(out_part) * inv_q;
            if (lane == 0U) {
                out_ptr[vo_off + col] = out_col;
            }
        }
    }

    if (use_regs && spec.return_final_state) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            uint64_t row = static_cast<uint64_t>(r) * 32ULL + lane;
            if (row < Dk) {
                state_buf_ptr[state_head_base + row * Dv + col] = s_reg[r];
            }
        }
    }
}
