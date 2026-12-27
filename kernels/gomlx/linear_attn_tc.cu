// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Ampere+ (sm_80+) Tensor-Core (mma.sync.m16n8k8.tf32) fused inter-chunk state recurrence +
// intra-chunk Attn @ D + native output store for chunkwise Gated DeltaNet / GDP prefill.
//
// Eliminates global D write/read, intermediate O buffer/write/read, Q_g/K_decay global
// materialization, and per-chunk serial cuBLAS launches (1 launch per segment).

#include "common.cuh"

#define LATC_DT_F32  0U
#define LATC_DT_F64  1U
#define LATC_DT_F16  2U
#define LATC_DT_BF16 3U

struct LinearAttnSpecTC {
    uint64_t B;
    uint64_t S;
    uint64_t num_k_heads;
    uint64_t num_v_heads;
    uint64_t head_k_dim;
    uint64_t head_v_dim;
    float    query_scale_f32;
    uint32_t is_bshd;
    uint32_t qkv_dt;
    uint32_t g_dt;
    uint32_t beta_dt;
    uint32_t state_dt;
    uint32_t decay_mode;
    uint32_t has_beta;
    uint32_t has_init_state;
    uint32_t use_qk_l2_norm;
    uint32_t tiled_kv_heads;
    uint32_t return_final_state;
    double   query_scale_f64;
};
static_assert(sizeof(LinearAttnSpecTC) == 104, "LinearAttnSpecTC size mismatch");

__device__ __forceinline__ uint32_t latc_f32_to_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void latc_store_f32(uint8_t* __restrict__ ptr, uint64_t idx, uint32_t dt, float v) {
    switch (dt) {
        case LATC_DT_F32:
            reinterpret_cast<float*>(ptr)[idx] = v;
            break;
        case LATC_DT_F16:
            reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_f16(v);
            break;
        case LATC_DT_BF16:
            reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16(v);
            break;
        case LATC_DT_F64:
            reinterpret_cast<double*>(ptr)[idx] = static_cast<double>(v);
            break;
    }
}

// Helper: 1 warp (16 rows x 16 cols = 2 m16n8 tiles) accumulates A[64,64] @ B[64,16]
// from bank-conflict-free SMEM sA[64][68] and sB[64][24] into acc[2][4].
__device__ __forceinline__ void latc_mma_64x64x16(
    const uint32_t sA[64][68],
    const uint32_t sB[64][24],
    float acc[2][4],
    uint32_t warp_m,
    uint32_t group_id,
    uint32_t tid_g
) {
    const uint32_t r0 = warp_m + group_id;
    const uint32_t r1 = r0 + 8U;
    #pragma unroll
    for (uint32_t kk = 0U; kk < 64U; kk += 8U) {
        const uint32_t a0 = sA[r0][kk + tid_g];
        const uint32_t a1 = sA[r1][kk + tid_g];
        const uint32_t a2 = sA[r0][kk + tid_g + 4U];
        const uint32_t a3 = sA[r1][kk + tid_g + 4U];

        const uint32_t col0 = group_id;
        const uint32_t col1 = 8U + group_id;
        const uint32_t b00 = sB[kk + tid_g][col0];
        const uint32_t b01 = sB[kk + tid_g + 4U][col0];
        const uint32_t b10 = sB[kk + tid_g][col1];
        const uint32_t b11 = sB[kk + tid_g + 4U][col1];

        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01)
        );
        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11)
        );
    }
}

// Fused Steps 7 + 8 + 9 for Dk == 64 and Dv % 16 == 0:
//   - 7a: D_c = U_c + W_neg_c @ S  (kept in SMEM s_D, never written back to DRAM!)
//   - 7b: O_c = (Q_k * exp(g_cum)) @ S  (kept in registers!)
//   - 8:  O_c += Attn_c @ D_c  (accumulated directly into register O_c!)
//   - 9:  Store O_c directly to native out_ptr (BF16/F16/F32, BSHD/BHSD)!
//   - 7c: S = exp(g_last) * S + (K_k * exp(g_last - g_cum))^T @ D_c  (kept in registers!)
// Block: (128, 1, 1) = 4 warps, Grid: (BH, Dv/16, 1).
extern "C" __global__ __launch_bounds__(128, 3) void linear_attn_chunk_recur_out_tc_d64_vt16(
    const float* __restrict__ w_neg_mat,  // [BH * seg_chunks, 64, 64]
    const float* __restrict__ u_mat,      // [BH * seg_chunks, 64, Dv]
    const float* __restrict__ qk_attn,    // [BH * seg_chunks, 64, 64]
    const float* __restrict__ q_ch_k,     // [B * Hk * seg_chunks, 64, 64]
    const float* __restrict__ k_ch_k,     // [B * Hk * seg_chunks, 64, 64]
    const float* __restrict__ g_cum,      // [BH * seg_chunks, 64]
    float* __restrict__ state_ptr,        // [BH, 64, Dv]
    uint8_t* __restrict__ out_ptr,        // native [B, S, Hv, Dv] or [B, Hv, S, Dv]
    uint64_t seg_start,
    uint64_t seg_chunks,
    uint32_t seg_has_init_state,
    LinearAttnSpecTC spec
) {
    const uint64_t bh = blockIdx.x;
    const uint64_t B = spec.B;
    const uint64_t S = spec.S;
    const uint64_t Hk = spec.num_k_heads;
    const uint64_t Hv = spec.num_v_heads;
    const uint64_t Dv = spec.head_v_dim;
    const uint64_t BH = B * Hv;
    if (bh >= BH) return;

    const uint64_t col_base = static_cast<uint64_t>(blockIdx.y) * 16ULL;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;     // 0..3
    const uint32_t lane = tid & 31U;       // 0..31
    const uint32_t group_id = lane >> 2;   // 0..7
    const uint32_t tid_g = lane & 3U;      // 0..3
    const uint32_t warp_m = warp_id * 16U; // 0, 16, 32, 48
    const uint32_t r0 = warp_m + group_id;
    const uint32_t r1 = r0 + 8U;

    const uint64_t b = bh / Hv;
    const uint64_t hv = bh % Hv;
    const uint64_t hk = spec.tiled_kv_heads ? (hv % Hk) : (hv / (Hv / Hk));
    const uint64_t bh_k = b * Hk + hk;

    uint64_t vo_base, vo_stride_t;
    if (spec.is_bshd) {
        vo_base = (b * S * Hv + hv) * Dv;
        vo_stride_t = Hv * Dv;
    } else {
        vo_base = ((b * Hv + hv) * S) * Dv;
        vo_stride_t = Dv;
    }

    // Bank-conflict-free TF32 shared memory (~30 KiB total -> 3 CTAs/SM).
    __shared__ uint32_t s_W[64][68];
    __shared__ uint32_t s_S[64][24];
    __shared__ uint32_t s_D[64][24];
    __shared__ float s_g[64];

    const uint64_t state_head_base = bh * 64ULL * Dv;
    float s_acc[2][4];
    #pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
        const uint32_t c0 = wn * 8U + tid_g * 2U;
        if (seg_has_init_state) {
            const uint64_t off0 = state_head_base + static_cast<uint64_t>(r0) * Dv + col_base + c0;
            const uint64_t off1 = state_head_base + static_cast<uint64_t>(r1) * Dv + col_base + c0;
            float2 v0 = *reinterpret_cast<const float2*>(state_ptr + off0);
            float2 v1 = *reinterpret_cast<const float2*>(state_ptr + off1);
            s_acc[wn][0] = v0.x;
            s_acc[wn][1] = v0.y;
            s_acc[wn][2] = v1.x;
            s_acc[wn][3] = v1.y;
        } else {
            s_acc[wn][0] = 0.0f;
            s_acc[wn][1] = 0.0f;
            s_acc[wn][2] = 0.0f;
            s_acc[wn][3] = 0.0f;
        }
        s_S[r0][c0]      = latc_f32_to_tf32(s_acc[wn][0]);
        s_S[r0][c0 + 1U] = latc_f32_to_tf32(s_acc[wn][1]);
        s_S[r1][c0]      = latc_f32_to_tf32(s_acc[wn][2]);
        s_S[r1][c0 + 1U] = latc_f32_to_tf32(s_acc[wn][3]);
    }

    const uint32_t ld_col = (tid & 15U) * 4U; // 0, 4, ..., 60 (16 threads cover 64 floats via float4)
    const uint32_t ld_row0 = tid >> 4;        // 0..7
    const uint32_t qkv_dt = spec.qkv_dt;

    for (uint64_t c = 0ULL; c < seg_chunks; ++c) {
        const uint64_t ch_v = bh * seg_chunks + c;
        const uint64_t ch_k = bh_k * seg_chunks + c;
        const bool is_zero = (c == 0ULL && seg_has_init_state == 0U);

        if (tid < 64U) {
            s_g[tid] = g_cum[ch_v * 64ULL + tid];
        }

        // Load U_c [64, Dv] into d_acc registers.
        const uint64_t u_base = ch_v * 64ULL * Dv;
        float d_acc[2][4];
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            const uint32_t c0 = wn * 8U + tid_g * 2U;
            const uint64_t off0 = u_base + static_cast<uint64_t>(r0) * Dv + col_base + c0;
            const uint64_t off1 = u_base + static_cast<uint64_t>(r1) * Dv + col_base + c0;
            float2 v0 = *reinterpret_cast<const float2*>(u_mat + off0);
            float2 v1 = *reinterpret_cast<const float2*>(u_mat + off1);
            d_acc[wn][0] = v0.x;
            d_acc[wn][1] = v0.y;
            d_acc[wn][2] = v1.x;
            d_acc[wn][3] = v1.y;
        }

        float o_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        if (!is_zero) {
            // 7a. D_c = U_c + W_neg_c @ S.
            const float* w_src = w_neg_mat + ch_v * 4096ULL;
            #pragma unroll
            for (uint32_t r = 0U; r < 8U; ++r) {
                const uint32_t row = ld_row0 + r * 8U;
                const float4 v = *reinterpret_cast<const float4*>(w_src + row * 64U + ld_col);
                *reinterpret_cast<uint4*>(&s_W[row][ld_col]) = make_uint4(
                    latc_f32_to_tf32(v.x), latc_f32_to_tf32(v.y),
                    latc_f32_to_tf32(v.z), latc_f32_to_tf32(v.w));
            }
            __syncthreads();

            latc_mma_64x64x16(s_W, s_S, d_acc, warp_m, group_id, tid_g);

            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                const uint32_t c0 = wn * 8U + tid_g * 2U;
                s_D[r0][c0]      = latc_f32_to_tf32(d_acc[wn][0]);
                s_D[r0][c0 + 1U] = latc_f32_to_tf32(d_acc[wn][1]);
                s_D[r1][c0]      = latc_f32_to_tf32(d_acc[wn][2]);
                s_D[r1][c0 + 1U] = latc_f32_to_tf32(d_acc[wn][3]);
            }
            __syncthreads();

            // 7b. O_c = (Q_k * exp(g_cum)) @ S.
            const float* q_src = q_ch_k + ch_k * 4096ULL;
            #pragma unroll
            for (uint32_t r = 0U; r < 8U; ++r) {
                const uint32_t row = ld_row0 + r * 8U;
                const float eg = __expf(s_g[row]);
                const float4 v = *reinterpret_cast<const float4*>(q_src + row * 64U + ld_col);
                *reinterpret_cast<uint4*>(&s_W[row][ld_col]) = make_uint4(
                    latc_f32_to_tf32(v.x * eg), latc_f32_to_tf32(v.y * eg),
                    latc_f32_to_tf32(v.z * eg), latc_f32_to_tf32(v.w * eg));
            }
            __syncthreads();

            latc_mma_64x64x16(s_W, s_S, o_acc, warp_m, group_id, tid_g);
            __syncthreads();
        } else {
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                const uint32_t c0 = wn * 8U + tid_g * 2U;
                s_D[r0][c0]      = latc_f32_to_tf32(d_acc[wn][0]);
                s_D[r0][c0 + 1U] = latc_f32_to_tf32(d_acc[wn][1]);
                s_D[r1][c0]      = latc_f32_to_tf32(d_acc[wn][2]);
                s_D[r1][c0 + 1U] = latc_f32_to_tf32(d_acc[wn][3]);
            }
            __syncthreads();
        }

        // 8. Fused intra-chunk output: O_c += Attn_c @ D_c (both s_D and o_acc already hot!).
        {
            const float* attn_src = qk_attn + ch_v * 4096ULL;
            #pragma unroll
            for (uint32_t r = 0U; r < 8U; ++r) {
                const uint32_t row = ld_row0 + r * 8U;
                const float4 v = *reinterpret_cast<const float4*>(attn_src + row * 64U + ld_col);
                *reinterpret_cast<uint4*>(&s_W[row][ld_col]) = make_uint4(
                    latc_f32_to_tf32(v.x), latc_f32_to_tf32(v.y),
                    latc_f32_to_tf32(v.z), latc_f32_to_tf32(v.w));
            }
            __syncthreads();

            latc_mma_64x64x16(s_W, s_D, o_acc, warp_m, group_id, tid_g);
        }

        // 9. Fused store O_c directly to native out_ptr!
        {
            const uint64_t t0 = seg_start + c * 64ULL + static_cast<uint64_t>(r0);
            const uint64_t t1 = seg_start + c * 64ULL + static_cast<uint64_t>(r1);
            if (t0 < S) {
                const uint64_t dst0 = vo_base + t0 * vo_stride_t + col_base;
                #pragma unroll
                for (int wn = 0; wn < 2; ++wn) {
                    const uint64_t c0 = static_cast<uint64_t>(wn * 8U + tid_g * 2U);
                    latc_store_f32(out_ptr, dst0 + c0, qkv_dt, o_acc[wn][0]);
                    latc_store_f32(out_ptr, dst0 + c0 + 1ULL, qkv_dt, o_acc[wn][1]);
                }
            }
            if (t1 < S) {
                const uint64_t dst1 = vo_base + t1 * vo_stride_t + col_base;
                #pragma unroll
                for (int wn = 0; wn < 2; ++wn) {
                    const uint64_t c0 = static_cast<uint64_t>(wn * 8U + tid_g * 2U);
                    latc_store_f32(out_ptr, dst1 + c0, qkv_dt, o_acc[wn][2]);
                    latc_store_f32(out_ptr, dst1 + c0 + 1ULL, qkv_dt, o_acc[wn][3]);
                }
            }
        }
        __syncthreads();

        // 7c. S = exp(g_last) * S + (K_k * exp(g_last - g_cum))^T @ D_c.
        // Store K_dec transposed into s_W[k][t] so MMA reads s_W row-major with zero bank conflicts!
        const float g_last = s_g[63];
        const float* k_src = k_ch_k + ch_k * 4096ULL;
        #pragma unroll
        for (uint32_t r = 0U; r < 8U; ++r) {
            const uint32_t t_row = ld_row0 + r * 8U;
            const float ed = __expf(g_last - s_g[t_row]);
            const float4 v = *reinterpret_cast<const float4*>(k_src + t_row * 64U + ld_col);
            s_W[ld_col + 0U][t_row] = latc_f32_to_tf32(v.x * ed);
            s_W[ld_col + 1U][t_row] = latc_f32_to_tf32(v.y * ed);
            s_W[ld_col + 2U][t_row] = latc_f32_to_tf32(v.z * ed);
            s_W[ld_col + 3U][t_row] = latc_f32_to_tf32(v.w * ed);
        }
        __syncthreads();

        const float g_decay = is_zero ? 0.0f : expf(g_last);
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_acc[wn][i] *= g_decay;
            }
        }
        latc_mma_64x64x16(s_W, s_D, s_acc, warp_m, group_id, tid_g);

        if (c + 1ULL < seg_chunks) {
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                const uint32_t c0 = wn * 8U + tid_g * 2U;
                s_S[r0][c0]      = latc_f32_to_tf32(s_acc[wn][0]);
                s_S[r0][c0 + 1U] = latc_f32_to_tf32(s_acc[wn][1]);
                s_S[r1][c0]      = latc_f32_to_tf32(s_acc[wn][2]);
                s_S[r1][c0 + 1U] = latc_f32_to_tf32(s_acc[wn][3]);
            }
            __syncthreads();
        }
    }

    // Store final state S [64, Dv] once per segment.
    #pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
        const uint32_t c0 = wn * 8U + tid_g * 2U;
        const uint64_t off0 = state_head_base + static_cast<uint64_t>(r0) * Dv + col_base + c0;
        const uint64_t off1 = state_head_base + static_cast<uint64_t>(r1) * Dv + col_base + c0;
        *reinterpret_cast<float2*>(state_ptr + off0) = make_float2(s_acc[wn][0], s_acc[wn][1]);
        *reinterpret_cast<float2*>(state_ptr + off1) = make_float2(s_acc[wn][2], s_acc[wn][3]);
    }
}

// Helper: 1 warp (16 rows x 8 cols = 1 m16n8 tile) accumulates A[64,64] @ B[64,8]
// from bank-conflict-free SMEM sA[64][68] and sB[64][8] into acc[4].
// Bank proof for sB[64][8]: ((kk + tid_g) * 8 + group_id) % 32 == tid_g * 8 + group_id (0..31 distinct!).
__device__ __forceinline__ void latc_mma_64x64x8(
    const uint32_t sA[64][68],
    const uint32_t sB[64][8],
    float acc[4],
    uint32_t warp_m,
    uint32_t group_id,
    uint32_t tid_g
) {
    const uint32_t r0 = warp_m + group_id;
    const uint32_t r1 = r0 + 8U;
    #pragma unroll
    for (uint32_t kk = 0U; kk < 64U; kk += 8U) {
        const uint32_t a0 = sA[r0][kk + tid_g];
        const uint32_t a1 = sA[r1][kk + tid_g];
        const uint32_t a2 = sA[r0][kk + tid_g + 4U];
        const uint32_t a3 = sA[r1][kk + tid_g + 4U];
        const uint32_t b0 = sB[kk + tid_g][group_id];
        const uint32_t b1 = sB[kk + tid_g + 4U][group_id];
        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }
}

// High-occupancy 8-column-tile fused Steps 7 + 8 + 9 for Dk == 64, Dv % 8 == 0:
//   - Launches BH * (Dv/8) CTAs (384 on Dory2.0 -> 2-3 CTAs/SM, 21.6 KiB SMEM -> 4 CTAs/SM cap!)
//   - Halves per-CTA serial MMA work and register count (only 1 m16n8 tile/warp = 12 floats!)
// Block: (128, 1, 1) = 4 warps, Grid: (BH, Dv/8, 1).
extern "C" __global__ __launch_bounds__(128, 4) void linear_attn_chunk_recur_out_tc_d64_vt8(
    const float* __restrict__ w_neg_mat,
    const float* __restrict__ u_mat,
    const float* __restrict__ qk_attn,
    const float* __restrict__ q_ch_k,
    const float* __restrict__ k_ch_k,
    const float* __restrict__ g_cum,
    float* __restrict__ state_ptr,
    uint8_t* __restrict__ out_ptr,
    uint64_t seg_start,
    uint64_t seg_chunks,
    uint32_t seg_has_init_state,
    LinearAttnSpecTC spec
) {
    const uint64_t bh = blockIdx.x;
    const uint64_t B = spec.B;
    const uint64_t S = spec.S;
    const uint64_t Hk = spec.num_k_heads;
    const uint64_t Hv = spec.num_v_heads;
    const uint64_t Dv = spec.head_v_dim;
    const uint64_t BH = B * Hv;
    if (bh >= BH) return;

    const uint64_t col_base = static_cast<uint64_t>(blockIdx.y) * 8ULL;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t group_id = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint32_t warp_m = warp_id * 16U;
    const uint32_t r0 = warp_m + group_id;
    const uint32_t r1 = r0 + 8U;
    const uint32_t c0 = tid_g * 2U;

    const uint64_t b = bh / Hv;
    const uint64_t hv = bh % Hv;
    const uint64_t hk = spec.tiled_kv_heads ? (hv % Hk) : (hv / (Hv / Hk));
    const uint64_t bh_k = b * Hk + hk;

    uint64_t vo_base, vo_stride_t;
    if (spec.is_bshd) {
        vo_base = (b * S * Hv + hv) * Dv;
        vo_stride_t = Hv * Dv;
    } else {
        vo_base = ((b * Hv + hv) * S) * Dv;
        vo_stride_t = Dv;
    }

    // Bank-conflict-free TF32 SMEM (21.65 KiB total -> 4 CTAs/SM = 16 warps/SM!).
    __shared__ uint32_t s_W[64][68];
    __shared__ uint32_t s_S[64][8];
    __shared__ uint32_t s_D[64][8];
    __shared__ float s_g[64];

    const uint64_t state_head_base = bh * 64ULL * Dv;
    float s_acc[4];
    if (seg_has_init_state) {
        const uint64_t off0 = state_head_base + static_cast<uint64_t>(r0) * Dv + col_base + c0;
        const uint64_t off1 = state_head_base + static_cast<uint64_t>(r1) * Dv + col_base + c0;
        float2 v0 = *reinterpret_cast<const float2*>(state_ptr + off0);
        float2 v1 = *reinterpret_cast<const float2*>(state_ptr + off1);
        s_acc[0] = v0.x; s_acc[1] = v0.y;
        s_acc[2] = v1.x; s_acc[3] = v1.y;
    } else {
        s_acc[0] = 0.0f; s_acc[1] = 0.0f;
        s_acc[2] = 0.0f; s_acc[3] = 0.0f;
    }
    s_S[r0][c0]      = latc_f32_to_tf32(s_acc[0]);
    s_S[r0][c0 + 1U] = latc_f32_to_tf32(s_acc[1]);
    s_S[r1][c0]      = latc_f32_to_tf32(s_acc[2]);
    s_S[r1][c0 + 1U] = latc_f32_to_tf32(s_acc[3]);

    const uint32_t ld_col = (tid & 15U) * 4U;
    const uint32_t ld_row0 = tid >> 4;
    const uint32_t qkv_dt = spec.qkv_dt;

    for (uint64_t c = 0ULL; c < seg_chunks; ++c) {
        const uint64_t ch_v = bh * seg_chunks + c;
        const uint64_t ch_k = bh_k * seg_chunks + c;
        const bool is_zero = (c == 0ULL && seg_has_init_state == 0U);

        if (tid < 64U) {
            s_g[tid] = g_cum[ch_v * 64ULL + tid];
        }

        const uint64_t u_base = ch_v * 64ULL * Dv;
        float d_acc[4];
        {
            const uint64_t off0 = u_base + static_cast<uint64_t>(r0) * Dv + col_base + c0;
            const uint64_t off1 = u_base + static_cast<uint64_t>(r1) * Dv + col_base + c0;
            float2 v0 = *reinterpret_cast<const float2*>(u_mat + off0);
            float2 v1 = *reinterpret_cast<const float2*>(u_mat + off1);
            d_acc[0] = v0.x; d_acc[1] = v0.y;
            d_acc[2] = v1.x; d_acc[3] = v1.y;
        }

        float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (!is_zero) {
            // 7a. D_c = U_c + W_neg_c @ S.
            const float* w_src = w_neg_mat + ch_v * 4096ULL;
            #pragma unroll
            for (uint32_t r = 0U; r < 8U; ++r) {
                const uint32_t row = ld_row0 + r * 8U;
                const float4 v = *reinterpret_cast<const float4*>(w_src + row * 64U + ld_col);
                *reinterpret_cast<uint4*>(&s_W[row][ld_col]) = make_uint4(
                    latc_f32_to_tf32(v.x), latc_f32_to_tf32(v.y),
                    latc_f32_to_tf32(v.z), latc_f32_to_tf32(v.w));
            }
            __syncthreads();

            latc_mma_64x64x8(s_W, s_S, d_acc, warp_m, group_id, tid_g);

            s_D[r0][c0]      = latc_f32_to_tf32(d_acc[0]);
            s_D[r0][c0 + 1U] = latc_f32_to_tf32(d_acc[1]);
            s_D[r1][c0]      = latc_f32_to_tf32(d_acc[2]);
            s_D[r1][c0 + 1U] = latc_f32_to_tf32(d_acc[3]);
            __syncthreads();

            // 7b. O_c = (Q_k * exp(g_cum)) @ S.
            const float* q_src = q_ch_k + ch_k * 4096ULL;
            #pragma unroll
            for (uint32_t r = 0U; r < 8U; ++r) {
                const uint32_t row = ld_row0 + r * 8U;
                const float eg = __expf(s_g[row]);
                const float4 v = *reinterpret_cast<const float4*>(q_src + row * 64U + ld_col);
                *reinterpret_cast<uint4*>(&s_W[row][ld_col]) = make_uint4(
                    latc_f32_to_tf32(v.x * eg), latc_f32_to_tf32(v.y * eg),
                    latc_f32_to_tf32(v.z * eg), latc_f32_to_tf32(v.w * eg));
            }
            __syncthreads();

            latc_mma_64x64x8(s_W, s_S, o_acc, warp_m, group_id, tid_g);
            __syncthreads();
        } else {
            s_D[r0][c0]      = latc_f32_to_tf32(d_acc[0]);
            s_D[r0][c0 + 1U] = latc_f32_to_tf32(d_acc[1]);
            s_D[r1][c0]      = latc_f32_to_tf32(d_acc[2]);
            s_D[r1][c0 + 1U] = latc_f32_to_tf32(d_acc[3]);
            __syncthreads();
        }

        // 8. Fused intra-chunk output: O_c += Attn_c @ D_c.
        {
            const float* attn_src = qk_attn + ch_v * 4096ULL;
            #pragma unroll
            for (uint32_t r = 0U; r < 8U; ++r) {
                const uint32_t row = ld_row0 + r * 8U;
                const float4 v = *reinterpret_cast<const float4*>(attn_src + row * 64U + ld_col);
                *reinterpret_cast<uint4*>(&s_W[row][ld_col]) = make_uint4(
                    latc_f32_to_tf32(v.x), latc_f32_to_tf32(v.y),
                    latc_f32_to_tf32(v.z), latc_f32_to_tf32(v.w));
            }
            __syncthreads();

            latc_mma_64x64x8(s_W, s_D, o_acc, warp_m, group_id, tid_g);
        }

        // 9. Fused native store O_c directly to out_ptr.
        {
            const uint64_t t0 = seg_start + c * 64ULL + static_cast<uint64_t>(r0);
            const uint64_t t1 = seg_start + c * 64ULL + static_cast<uint64_t>(r1);
            if (t0 < S) {
                const uint64_t dst0 = vo_base + t0 * vo_stride_t + col_base + c0;
                latc_store_f32(out_ptr, dst0, qkv_dt, o_acc[0]);
                latc_store_f32(out_ptr, dst0 + 1ULL, qkv_dt, o_acc[1]);
            }
            if (t1 < S) {
                const uint64_t dst1 = vo_base + t1 * vo_stride_t + col_base + c0;
                latc_store_f32(out_ptr, dst1, qkv_dt, o_acc[2]);
                latc_store_f32(out_ptr, dst1 + 1ULL, qkv_dt, o_acc[3]);
            }
        }
        __syncthreads();

        // 7c. S = exp(g_last) * S + (K_k * exp(g_last - g_cum))^T @ D_c.
        const float g_last = s_g[63];
        const float* k_src = k_ch_k + ch_k * 4096ULL;
        #pragma unroll
        for (uint32_t r = 0U; r < 8U; ++r) {
            const uint32_t t_row = ld_row0 + r * 8U;
            const float ed = __expf(g_last - s_g[t_row]);
            const float4 v = *reinterpret_cast<const float4*>(k_src + t_row * 64U + ld_col);
            s_W[ld_col + 0U][t_row] = latc_f32_to_tf32(v.x * ed);
            s_W[ld_col + 1U][t_row] = latc_f32_to_tf32(v.y * ed);
            s_W[ld_col + 2U][t_row] = latc_f32_to_tf32(v.z * ed);
            s_W[ld_col + 3U][t_row] = latc_f32_to_tf32(v.w * ed);
        }
        __syncthreads();

        const float g_decay = is_zero ? 0.0f : expf(g_last);
        s_acc[0] *= g_decay;
        s_acc[1] *= g_decay;
        s_acc[2] *= g_decay;
        s_acc[3] *= g_decay;
        latc_mma_64x64x8(s_W, s_D, s_acc, warp_m, group_id, tid_g);

        if (c + 1ULL < seg_chunks) {
            s_S[r0][c0]      = latc_f32_to_tf32(s_acc[0]);
            s_S[r0][c0 + 1U] = latc_f32_to_tf32(s_acc[1]);
            s_S[r1][c0]      = latc_f32_to_tf32(s_acc[2]);
            s_S[r1][c0 + 1U] = latc_f32_to_tf32(s_acc[3]);
            __syncthreads();
        }
    }

    const uint64_t off0 = state_head_base + static_cast<uint64_t>(r0) * Dv + col_base + c0;
    const uint64_t off1 = state_head_base + static_cast<uint64_t>(r1) * Dv + col_base + c0;
    *reinterpret_cast<float2*>(state_ptr + off0) = make_float2(s_acc[0], s_acc[1]);
    *reinterpret_cast<float2*>(state_ptr + off1) = make_float2(s_acc[2], s_acc[3]);
}

// ============================================================================
// BF16 Tensor Core (mma.sync.m16n8k16.bf16) Fused Steps 7 + 8 + 9 (Dk=64, Dv%16==0)
//   - Reads BF16 w_neg_mat, u_mat, qk_attn (2x less DRAM traffic!)
//   - Keeps recurrent state S in full Float32 across all chunks!
//   - 4 m16n8k16 steps per 64x64x16 matmul (2x fewer MMAs than TF32!)
//   - 14 KiB SMEM -> 6 CTAs/SM occupancy!
// ============================================================================

__device__ __forceinline__ void latc_mma_64x64x16_bf16(
    const uint16_t sA[64][72],
    const uint16_t sB_col[16][72], // col-major [col][k] for single 32-bit loads!
    float acc[2][4],
    uint32_t warp_m,
    uint32_t group_id,
    uint32_t tid_g
) {
    const uint32_t r0 = warp_m + group_id;
    const uint32_t r1 = r0 + 8U;
    #pragma unroll
    for (uint32_t kk = 0U; kk < 64U; kk += 16U) {
        const uint32_t k0 = kk + tid_g * 2U;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[r0][k0]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[r1][k0]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[r0][k0 + 8U]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[r1][k0 + 8U]);

        const uint32_t col0 = group_id;
        const uint32_t col1 = 8U + group_id;
        const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&sB_col[col0][k0]);
        const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&sB_col[col0][k0 + 8U]);
        const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&sB_col[col1][k0]);
        const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&sB_col[col1][k0 + 8U]);

        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01)
        );
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11)
        );
    }
}

__device__ __forceinline__ void latc_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void latc_store_pair_f32(uint8_t* ptr, uint64_t idx, uint32_t dt, float v0, float v1) {
    if (dt == 3U) { // BF16 packed 32-bit store
        uint32_t p = static_cast<uint32_t>(f32_to_bf16(v0)) | (static_cast<uint32_t>(f32_to_bf16(v1)) << 16);
        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(ptr) + idx) = p;
    } else if (dt == 2U) { // FP16 packed 32-bit store
        uint32_t p = static_cast<uint32_t>(f32_to_f16(v0)) | (static_cast<uint32_t>(f32_to_f16(v1)) << 16);
        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(ptr) + idx) = p;
    } else if (dt == 0U) { // FP32 float2 store
        *reinterpret_cast<float2*>(reinterpret_cast<float*>(ptr) + idx) = make_float2(v0, v1);
    } else {
        latc_store_f32(ptr, idx, dt, v0);
        latc_store_f32(ptr, idx + 1ULL, dt, v1);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void linear_attn_chunk_recur_out_tc_bf16_d64_vt16(
    const uint16_t* __restrict__ w_neg_mat, // [BH * seg_chunks, 64, 64] BF16
    const uint16_t* __restrict__ u_mat,     // [BH * seg_chunks, 64, Dv] BF16
    const uint16_t* __restrict__ qk_attn,   // [BH * seg_chunks, 64, 64] BF16
    const float* __restrict__ q_ch_k,       // [B * Hk * seg_chunks, 64, 64] FP32
    const float* __restrict__ k_ch_k,       // [B * Hk * seg_chunks, 64, 64] FP32
    const float* __restrict__ g_cum,        // [BH * seg_chunks, 64] FP32
    float* __restrict__ state_ptr,          // [BH, 64, Dv] FP32
    uint8_t* __restrict__ out_ptr,          // native [B, S, Hv, Dv] or [B, Hv, S, Dv]
    uint64_t seg_start,
    uint64_t seg_chunks,
    uint32_t seg_has_init_state,
    LinearAttnSpecTC spec
) {
    const uint64_t bh = blockIdx.x;
    const uint64_t B = spec.B;
    const uint64_t S = spec.S;
    const uint64_t Hk = spec.num_k_heads;
    const uint64_t Hv = spec.num_v_heads;
    const uint64_t Dv = spec.head_v_dim;
    const uint64_t BH = B * Hv;
    if (bh >= BH) return;

    const uint64_t col_base = static_cast<uint64_t>(blockIdx.y) * 16ULL;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t group_id = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint32_t warp_m = warp_id * 16U;
    const uint32_t r0 = warp_m + group_id;
    const uint32_t r1 = r0 + 8U;

    const uint64_t b = bh / Hv;
    const uint64_t hv = bh % Hv;
    const uint64_t hk = spec.tiled_kv_heads ? (hv % Hk) : (hv / (Hv / Hk));
    const uint64_t bh_k = b * Hk + hk;

    uint64_t vo_base, vo_stride_t;
    if (spec.is_bshd) {
        vo_base = (b * S * Hv + hv) * Dv;
        vo_stride_t = Hv * Dv;
    } else {
        vo_base = ((b * Hv + hv) * S) * Dv;
        vo_stride_t = Dv;
    }

    // Double-buffered bank-conflict-free BF16 SMEM (23.8 KiB total -> 4 CTAs/SM):
    // overlaps cp.async loads of W_neg[c+1] and Attn[c] with Tensor Core MMAs!
    __shared__ uint16_t s_W[2][64][72];
    __shared__ uint16_t s_S[16][72]; // col-major [col][k]
    __shared__ uint16_t s_D[16][72]; // col-major [col][t]
    __shared__ float s_eg[64];
    __shared__ float s_ed[64];

    const uint64_t state_head_base = bh * 64ULL * Dv;
    float s_acc[2][4];
    #pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
        const uint32_t c0 = wn * 8U + tid_g * 2U;
        if (seg_has_init_state) {
            const uint64_t off0 = state_head_base + static_cast<uint64_t>(r0) * Dv + col_base + c0;
            const uint64_t off1 = state_head_base + static_cast<uint64_t>(r1) * Dv + col_base + c0;
            float2 v0 = *reinterpret_cast<const float2*>(state_ptr + off0);
            float2 v1 = *reinterpret_cast<const float2*>(state_ptr + off1);
            s_acc[wn][0] = v0.x; s_acc[wn][1] = v0.y;
            s_acc[wn][2] = v1.x; s_acc[wn][3] = v1.y;
        } else {
            s_acc[wn][0] = 0.0f; s_acc[wn][1] = 0.0f;
            s_acc[wn][2] = 0.0f; s_acc[wn][3] = 0.0f;
        }
        s_S[c0][r0]      = f32_to_bf16(s_acc[wn][0]);
        s_S[c0 + 1U][r0] = f32_to_bf16(s_acc[wn][1]);
        s_S[c0][r1]      = f32_to_bf16(s_acc[wn][2]);
        s_S[c0 + 1U][r1] = f32_to_bf16(s_acc[wn][3]);
    }

    // BF16 64x64 cp.async coordinates: 8 threads x 8 BF16s (16B) = 64 cols; 16 rows/iter x 4 iters = 64 rows!
    const uint32_t bf_col = (tid & 7U) * 8U;
    const uint32_t bf_row0 = tid >> 3; // 0..15
    // FP32 64x64 load coordinates (for q_ch_k, k_ch_k): 16 threads x 4 floats = 64 cols; 8 rows/iter x 8 iters.
    const uint32_t f_col = (tid & 15U) * 4U;
    const uint32_t f_row0 = tid >> 4; // 0..7
    const uint32_t qkv_dt = spec.qkv_dt;

    // Prefetch W_neg[0] asynchronously into s_W[0] when initial state is non-zero.
    if (seg_chunks > 0ULL && seg_has_init_state != 0U) {
        const uint16_t* w_src0 = w_neg_mat + (bh * seg_chunks) * 4096ULL;
        #pragma unroll
        for (uint32_t r = 0U; r < 4U; ++r) {
            const uint32_t row = bf_row0 + r * 16U;
            latc_cp_async_16(&s_W[0][row][bf_col], w_src0 + row * 64U + bf_col);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    }

    int cur = 0;
    for (uint64_t c = 0ULL; c < seg_chunks; ++c) {
        const uint64_t ch_v = bh * seg_chunks + c;
        const uint64_t ch_k = bh_k * seg_chunks + c;
        const bool is_zero = (c == 0ULL && seg_has_init_state == 0U);
        const int nxt = cur ^ 1;

        // Immediately start async prefetch of Attn[c] into s_W[nxt] (overlaps with 7a + 7b!).
        {
            const uint16_t* attn_src = qk_attn + ch_v * 4096ULL;
            #pragma unroll
            for (uint32_t r = 0U; r < 4U; ++r) {
                const uint32_t row = bf_row0 + r * 16U;
                latc_cp_async_16(&s_W[nxt][row][bf_col], attn_src + row * 64U + bf_col);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        }

        // Precompute s_eg = exp(g) and s_ed = exp(g_last - g) once (128 __expf instead of 2048!).
        if (tid < 64U) {
            const float gc = g_cum[ch_v * 64ULL + tid];
            const float gl = g_cum[ch_v * 64ULL + 63ULL];
            s_eg[tid] = __expf(gc);
            s_ed[tid] = __expf(gl - gc);
        }

        // Load U_c [64, Dv] BF16 into d_acc FP32 registers while cp.async runs.
        const uint64_t u_base = ch_v * 64ULL * Dv;
        float d_acc[2][4];
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            const uint32_t c0 = wn * 8U + tid_g * 2U;
            const uint64_t off0 = u_base + static_cast<uint64_t>(r0) * Dv + col_base + c0;
            const uint64_t off1 = u_base + static_cast<uint64_t>(r1) * Dv + col_base + c0;
            uint32_t p0 = *reinterpret_cast<const uint32_t*>(u_mat + off0);
            uint32_t p1 = *reinterpret_cast<const uint32_t*>(u_mat + off1);
            d_acc[wn][0] = bf16_to_f32(static_cast<uint16_t>(p0 & 0xFFFFU));
            d_acc[wn][1] = bf16_to_f32(static_cast<uint16_t>(p0 >> 16));
            d_acc[wn][2] = bf16_to_f32(static_cast<uint16_t>(p1 & 0xFFFFU));
            d_acc[wn][3] = bf16_to_f32(static_cast<uint16_t>(p1 >> 16));
        }

        float o_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        if (!is_zero) {
            // Wait only for W_neg[c] (in s_W[cur]); Attn[c] (s_W[nxt]) stays in flight!
            asm volatile("cp.async.wait_group 1;\n" ::);
            __syncthreads();

            // 7a. D_c = U_c + W_neg_c @ S.
            latc_mma_64x64x16_bf16(s_W[cur], s_S, d_acc, warp_m, group_id, tid_g);

            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                const uint32_t c0 = wn * 8U + tid_g * 2U;
                s_D[c0][r0]      = f32_to_bf16(d_acc[wn][0]);
                s_D[c0 + 1U][r0] = f32_to_bf16(d_acc[wn][1]);
                s_D[c0][r1]      = f32_to_bf16(d_acc[wn][2]);
                s_D[c0 + 1U][r1] = f32_to_bf16(d_acc[wn][3]);
            }
            __syncthreads();

            // 7b. O_c = (Q_k * exp(g_cum)) @ S (Q_k hits L2 across 12x GVA heads!).
            const float* q_src = q_ch_k + ch_k * 4096ULL;
            #pragma unroll
            for (uint32_t r = 0U; r < 8U; ++r) {
                const uint32_t row = f_row0 + r * 8U;
                const float eg = s_eg[row];
                const float4 v = *reinterpret_cast<const float4*>(q_src + row * 64U + f_col);
                uint32_t p0 = static_cast<uint32_t>(f32_to_bf16(v.x * eg)) | (static_cast<uint32_t>(f32_to_bf16(v.y * eg)) << 16);
                uint32_t p1 = static_cast<uint32_t>(f32_to_bf16(v.z * eg)) | (static_cast<uint32_t>(f32_to_bf16(v.w * eg)) << 16);
                *reinterpret_cast<uint2*>(&s_W[cur][row][f_col]) = make_uint2(p0, p1);
            }
            __syncthreads();

            latc_mma_64x64x16_bf16(s_W[cur], s_S, o_acc, warp_m, group_id, tid_g);
        } else {
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                const uint32_t c0 = wn * 8U + tid_g * 2U;
                s_D[c0][r0]      = f32_to_bf16(d_acc[wn][0]);
                s_D[c0 + 1U][r0] = f32_to_bf16(d_acc[wn][1]);
                s_D[c0][r1]      = f32_to_bf16(d_acc[wn][2]);
                s_D[c0 + 1U][r1] = f32_to_bf16(d_acc[wn][3]);
            }
        }

        // Wait for Attn[c] in s_W[nxt] (also guarantees all warps finished reading s_W[cur] in 7b).
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();

        // 8. Fused intra-chunk output: O_c += Attn_c @ D_c.
        latc_mma_64x64x16_bf16(s_W[nxt], s_D, o_acc, warp_m, group_id, tid_g);

        // 9. Fused native packed store O_c directly to out_ptr.
        {
            const uint64_t t0 = seg_start + c * 64ULL + static_cast<uint64_t>(r0);
            const uint64_t t1 = seg_start + c * 64ULL + static_cast<uint64_t>(r1);
            if (t0 < S) {
                const uint64_t dst0 = vo_base + t0 * vo_stride_t + col_base;
                #pragma unroll
                for (int wn = 0; wn < 2; ++wn) {
                    const uint64_t c0 = static_cast<uint64_t>(wn * 8U + tid_g * 2U);
                    latc_store_pair_f32(out_ptr, dst0 + c0, qkv_dt, o_acc[wn][0], o_acc[wn][1]);
                }
            }
            if (t1 < S) {
                const uint64_t dst1 = vo_base + t1 * vo_stride_t + col_base;
                #pragma unroll
                for (int wn = 0; wn < 2; ++wn) {
                    const uint64_t c0 = static_cast<uint64_t>(wn * 8U + tid_g * 2U);
                    latc_store_pair_f32(out_ptr, dst1 + c0, qkv_dt, o_acc[wn][2], o_acc[wn][3]);
                }
            }
        }

        // Stage K_k^T * exp(g_last - g_cum) into s_W[cur] (already free after step-3 barrier!).
        const float* k_src = k_ch_k + ch_k * 4096ULL;
        #pragma unroll
        for (uint32_t r = 0U; r < 8U; ++r) {
            const uint32_t t_row = f_row0 + r * 8U;
            const float ed = s_ed[t_row];
            const float4 v = *reinterpret_cast<const float4*>(k_src + t_row * 64U + f_col);
            s_W[cur][f_col + 0U][t_row] = f32_to_bf16(v.x * ed);
            s_W[cur][f_col + 1U][t_row] = f32_to_bf16(v.y * ed);
            s_W[cur][f_col + 2U][t_row] = f32_to_bf16(v.z * ed);
            s_W[cur][f_col + 3U][t_row] = f32_to_bf16(v.w * ed);
        }
        __syncthreads();

        // Prefetch W_neg[c+1] asynchronously into s_W[nxt] (overlaps with 7c MMA + s_S update!).
        if (c + 1ULL < seg_chunks) {
            const uint16_t* w_next = w_neg_mat + (ch_v + 1ULL) * 4096ULL;
            #pragma unroll
            for (uint32_t r = 0U; r < 4U; ++r) {
                const uint32_t row = bf_row0 + r * 16U;
                latc_cp_async_16(&s_W[nxt][row][bf_col], w_next + row * 64U + bf_col);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        }

        // 7c. S = exp(g_last) * S + (K_k * exp(g_last - g_cum))^T @ D_c (full FP32 S accumulation!).
        const float g_decay = is_zero ? 0.0f : s_eg[63];
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_acc[wn][i] *= g_decay;
            }
        }
        latc_mma_64x64x16_bf16(s_W[cur], s_D, s_acc, warp_m, group_id, tid_g);

        if (c + 1ULL < seg_chunks) {
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                const uint32_t c0 = wn * 8U + tid_g * 2U;
                s_S[c0][r0]      = f32_to_bf16(s_acc[wn][0]);
                s_S[c0 + 1U][r0] = f32_to_bf16(s_acc[wn][1]);
                s_S[c0][r1]      = f32_to_bf16(s_acc[wn][2]);
                s_S[c0 + 1U][r1] = f32_to_bf16(s_acc[wn][3]);
            }
            __syncthreads();
            cur = nxt;
        }
    }

    #pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
        const uint32_t c0 = wn * 8U + tid_g * 2U;
        const uint64_t off0 = state_head_base + static_cast<uint64_t>(r0) * Dv + col_base + c0;
        const uint64_t off1 = state_head_base + static_cast<uint64_t>(r1) * Dv + col_base + c0;
        *reinterpret_cast<float2*>(state_ptr + off0) = make_float2(s_acc[wn][0], s_acc[wn][1]);
        *reinterpret_cast<float2*>(state_ptr + off1) = make_float2(s_acc[wn][2], s_acc[wn][3]);
    }
}
