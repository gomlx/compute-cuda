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
