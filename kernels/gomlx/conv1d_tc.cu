// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Zero-im2col Ampere+ (sm_80) Tensor Core Implicit-GEMM 1D ChannelsLast [B, T, C]
// Convolution Kernels (TF32 / FP16 / BF16) with Fused Bias, Residual, and Activation.
//
// Eliminates global-memory im2col materialization and separate bias/residual/activation
// passes for standard and dilated 1D convolutions (HiFi-GAN, WaveNet, Conformer, Whisper).
// Uses BK=32 tiles with zero-bank-conflict shared memory strides (sA stride 36, sB stride BN+8)
// and once-per-load TF32 conversion.
// Compiled to compute_80 PTX and lazy-loaded only on Ampere+ (cc >= 80) GPUs.

#include "common.cuh"

struct Conv1DImplicitGemmSpec {
    uint32_t batch;
    uint32_t in_s;
    uint32_t out_s;
    uint32_t c_in;
    uint32_t c_out;
    uint32_t k_size;
    uint32_t stride;
    int32_t  pad_low;
    uint32_t k_dil;
    uint32_t has_bias;
    uint32_t has_res;
    uint32_t act;        // compute.ActivationType: 0=None, 1=ReLU, 4=LeakyReLU, 10=GELUApprox
    float    act_param;  // LeakyReLU negative slope
    uint32_t _pad;
};

__device__ __forceinline__ float conv1d_tc_apply_act(float x, uint32_t act, float param) {
    if (act == 1U) {
        return x > 0.0f ? x : 0.0f;
    }
    if (act == 4U) {
        return x >= 0.0f ? x : x * param;
    }
    if (act == 10U) {
        float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        float t;
        asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(inner));
        return 0.5f * x * (1.0f + t);
    }
    return x;
}

__device__ __forceinline__ uint32_t f32_to_tf32_bits(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

// ============================================================================
// 1. TF32 Tensor Core Implicit-GEMM 1D NLC Convolution (mma.sync.m16n8k8)
//    BM = 64, BN = 32 or 64, BK = 32, 128 threads (4 warps) per block.
//    Zero-bank-conflict shared memory:
//      sA[64][36]: (group_id * 36 + tid_g) % 32 == (group_id * 4 + tid_g) % 32 (32 distinct banks)
//      sB[32][BN+8]: (tid_g * (BN+8) + group_id) % 32 == (tid_g * 8 + group_id) % 32 (32 distinct banks)
// ============================================================================

template <int BM, int BN, int NT>
__device__ __forceinline__ void conv1d_implicit_gemm_tf32_impl(
    const float* __restrict__ in,
    const float* __restrict__ kernel,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ out,
    Conv1DImplicitGemmSpec s
) {
    constexpr int BK = 32;
    constexpr int WARPS_N = (BN >= 64) ? (BN / 32) : 1; // BN=32 -> 1, BN=64 -> 2, BN=128 -> 4
    constexpr int WM_TILES = (BN >= 64) ? 2 : 1;        // 32 rows/warp for BN>=64, 16 rows/warp for BN=32

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t group_id = lane >> 2;
    const uint32_t tid_g = lane & 3U;

    const uint32_t m0 = blockIdx.x * BM;
    const uint32_t n0 = blockIdx.y * BN;
    const uint32_t b = blockIdx.z;

    const uint32_t warp_m = (warp_id / WARPS_N) * (WM_TILES * 16U);
    const uint32_t warp_n = (warp_id % WARPS_N) * 32U;

    __shared__ uint32_t sA[BM][BK + 4];
    __shared__ uint32_t sB[BK][BN + 8];

    float acc[WM_TILES][4][4];
    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn][0] = 0.0f;
            acc[wm][wn][1] = 0.0f;
            acc[wm][wn][2] = 0.0f;
            acc[wm][wn][3] = 0.0f;
        }
    }

    const uint64_t in_batch_base = static_cast<uint64_t>(b) * s.in_s * s.c_in;
    const int32_t in_s_i = static_cast<int32_t>(s.in_s);
    const bool in_vec4 = ((s.c_in & 3U) == 0U) && ((reinterpret_cast<uintptr_t>(in) & 15U) == 0U);
    const bool k_vec4 = ((s.c_out & 3U) == 0U) && ((reinterpret_cast<uintptr_t>(kernel) & 15U) == 0U);

    constexpr int A_ITERS = (BM * (BK / 4)) / NT;
    constexpr int B_ITERS = (BK * (BN / 4)) / NT;
    constexpr uint32_t N_MASK = (BN >> 2) - 1U;
    constexpr uint32_t N_SHIFT = (BN == 128) ? 5U : ((BN == 64) ? 4U : 3U);

    for (uint32_t k_sp = 0U; k_sp < s.k_size; ++k_sp) {
        const int32_t k_off = static_cast<int32_t>(k_sp * s.k_dil) - s.pad_low;
        const uint64_t k_sp_base = static_cast<uint64_t>(k_sp) * s.c_in * s.c_out;

        for (uint32_t c_tile = 0U; c_tile < s.c_in; c_tile += BK) {
            // Load sA[BM][32] cooperatively.
            #pragma unroll
            for (int iter = 0; iter < A_ITERS; ++iter) {
                const uint32_t idx4 = tid + iter * NT;
                const uint32_t row = idx4 >> 3;
                const uint32_t c_local = (idx4 & 7U) << 2;
                const uint32_t m_glob = m0 + row;
                const int32_t in_pos = static_cast<int32_t>(m_glob * s.stride) + k_off;
                const uint32_t c_glob = c_tile + c_local;
                if (m_glob < s.out_s && in_pos >= 0 && in_pos < in_s_i) {
                    const uint64_t base_off = in_batch_base + static_cast<uint64_t>(in_pos) * s.c_in + c_glob;
                    if (in_vec4 && c_glob + 4U <= s.c_in) {
                        float4 v = *reinterpret_cast<const float4*>(in + base_off);
                        uint4 tv = make_uint4(
                            f32_to_tf32_bits(v.x), f32_to_tf32_bits(v.y),
                            f32_to_tf32_bits(v.z), f32_to_tf32_bits(v.w));
                        *reinterpret_cast<uint4*>(&sA[row][c_local]) = tv;
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0U; j < 4U; ++j) {
                            float v = (c_glob + j < s.c_in) ? in[base_off + j] : 0.0f;
                            sA[row][c_local + j] = f32_to_tf32_bits(v);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sA[row][c_local]) = make_uint4(0U, 0U, 0U, 0U);
                }
            }

            // Load sB[32][BN] cooperatively.
            #pragma unroll
            for (int iter = 0; iter < B_ITERS; ++iter) {
                const uint32_t idx4 = tid + iter * NT;
                const uint32_t k_local = idx4 >> N_SHIFT;
                const uint32_t n_local = (idx4 & N_MASK) << 2;
                const uint32_t c_glob = c_tile + k_local;
                const uint32_t n_glob = n0 + n_local;
                if (c_glob < s.c_in) {
                    const uint64_t k_off_elem = k_sp_base + static_cast<uint64_t>(c_glob) * s.c_out + n_glob;
                    if (k_vec4 && n_glob + 4U <= s.c_out) {
                        float4 v = *reinterpret_cast<const float4*>(kernel + k_off_elem);
                        uint4 tv = make_uint4(
                            f32_to_tf32_bits(v.x), f32_to_tf32_bits(v.y),
                            f32_to_tf32_bits(v.z), f32_to_tf32_bits(v.w));
                        *reinterpret_cast<uint4*>(&sB[k_local][n_local]) = tv;
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0U; j < 4U; ++j) {
                            float v = (n_glob + j < s.c_out) ? kernel[k_off_elem + j] : 0.0f;
                            sB[k_local][n_local + j] = f32_to_tf32_bits(v);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sB[k_local][n_local]) = make_uint4(0U, 0U, 0U, 0U);
                }
            }

            __syncthreads();

            // Tensor Core MMA over BK=32 in 4 k=8 steps (zero bank conflicts!).
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 8) {
                uint32_t a_frag[WM_TILES][4];
                #pragma unroll
                for (int wm = 0; wm < WM_TILES; ++wm) {
                    const uint32_t r0 = warp_m + wm * 16U + group_id;
                    const uint32_t r1 = r0 + 8U;
                    a_frag[wm][0] = sA[r0][kk + tid_g];
                    a_frag[wm][1] = sA[r1][kk + tid_g];
                    a_frag[wm][2] = sA[r0][kk + tid_g + 4U];
                    a_frag[wm][3] = sA[r1][kk + tid_g + 4U];
                }
                #pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    const uint32_t col = warp_n + wn * 8U + group_id;
                    const uint32_t b0 = sB[kk + tid_g][col];
                    const uint32_t b1 = sB[kk + tid_g + 4U][col];
                    #pragma unroll
                    for (int wm = 0; wm < WM_TILES; ++wm) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(acc[wm][wn][0]), "+f"(acc[wm][wn][1]),
                              "+f"(acc[wm][wn][2]), "+f"(acc[wm][wn][3])
                            : "r"(a_frag[wm][0]), "r"(a_frag[wm][1]),
                              "r"(a_frag[wm][2]), "r"(a_frag[wm][3]),
                              "r"(b0), "r"(b1)
                        );
                    }
                }
            }

            __syncthreads();
        }
    }

    // Fused bias + residual + activation epilogue and coalesced stores.
    const uint64_t out_batch_base = static_cast<uint64_t>(b) * s.out_s * s.c_out;
    const bool out_vec2 = ((s.c_out & 1U) == 0U) && ((reinterpret_cast<uintptr_t>(out) & 7U) == 0U) &&
                          (!s.has_res || ((reinterpret_cast<uintptr_t>(res) & 7U) == 0U)) &&
                          (!s.has_bias || ((reinterpret_cast<uintptr_t>(bias) & 7U) == 0U));

    #pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
        const uint32_t col0 = n0 + warp_n + wn * 8U + tid_g * 2U;
        const uint32_t col1 = col0 + 1U;
        if (col0 >= s.c_out) continue;

        float b0 = 0.0f, b1 = 0.0f;
        if (s.has_bias) {
            if (out_vec2 && col1 < s.c_out) {
                float2 bv = *reinterpret_cast<const float2*>(bias + col0);
                b0 = bv.x;
                b1 = bv.y;
            } else {
                b0 = bias[col0];
                if (col1 < s.c_out) b1 = bias[col1];
            }
        }

        #pragma unroll
        for (int wm = 0; wm < WM_TILES; ++wm) {
            const uint32_t r0 = m0 + warp_m + wm * 16U + group_id;
            const uint32_t r1 = r0 + 8U;

            if (r0 < s.out_s) {
                const uint64_t off0 = out_batch_base + static_cast<uint64_t>(r0) * s.c_out + col0;
                float v0 = acc[wm][wn][0] + b0;
                float v1 = acc[wm][wn][1] + b1;
                if (out_vec2 && col1 < s.c_out) {
                    if (s.has_res) {
                        float2 rv = *reinterpret_cast<const float2*>(res + off0);
                        v0 += rv.x;
                        v1 += rv.y;
                    }
                    if (s.act != 0U) {
                        v0 = conv1d_tc_apply_act(v0, s.act, s.act_param);
                        v1 = conv1d_tc_apply_act(v1, s.act, s.act_param);
                    }
                    *reinterpret_cast<float2*>(out + off0) = make_float2(v0, v1);
                } else {
                    if (s.has_res) v0 += res[off0];
                    if (s.act != 0U) v0 = conv1d_tc_apply_act(v0, s.act, s.act_param);
                    out[off0] = v0;
                    if (col1 < s.c_out) {
                        if (s.has_res) v1 += res[off0 + 1U];
                        if (s.act != 0U) v1 = conv1d_tc_apply_act(v1, s.act, s.act_param);
                        out[off0 + 1U] = v1;
                    }
                }
            }

            if (r1 < s.out_s) {
                const uint64_t off1 = out_batch_base + static_cast<uint64_t>(r1) * s.c_out + col0;
                float v2 = acc[wm][wn][2] + b0;
                float v3 = acc[wm][wn][3] + b1;
                if (out_vec2 && col1 < s.c_out) {
                    if (s.has_res) {
                        float2 rv = *reinterpret_cast<const float2*>(res + off1);
                        v2 += rv.x;
                        v3 += rv.y;
                    }
                    if (s.act != 0U) {
                        v2 = conv1d_tc_apply_act(v2, s.act, s.act_param);
                        v3 = conv1d_tc_apply_act(v3, s.act, s.act_param);
                    }
                    *reinterpret_cast<float2*>(out + off1) = make_float2(v2, v3);
                } else {
                    if (s.has_res) v2 += res[off1];
                    if (s.act != 0U) v2 = conv1d_tc_apply_act(v2, s.act, s.act_param);
                    out[off1] = v2;
                    if (col1 < s.c_out) {
                        if (s.has_res) v3 += res[off1 + 1U];
                        if (s.act != 0U) v3 = conv1d_tc_apply_act(v3, s.act, s.act_param);
                        out[off1 + 1U] = v3;
                    }
                }
            }
        }
    }
}

extern "C" __global__ void conv1d_implicit_gemm_tf32_n32(
    const float* __restrict__ in, const float* __restrict__ kernel,
    const float* __restrict__ bias, const float* __restrict__ res,
    float* __restrict__ out, Conv1DImplicitGemmSpec s
) {
    conv1d_implicit_gemm_tf32_impl<64, 32, 128>(in, kernel, bias, res, out, s);
}

extern "C" __global__ void conv1d_implicit_gemm_tf32_n64(
    const float* __restrict__ in, const float* __restrict__ kernel,
    const float* __restrict__ bias, const float* __restrict__ res,
    float* __restrict__ out, Conv1DImplicitGemmSpec s
) {
    conv1d_implicit_gemm_tf32_impl<128, 64, 256>(in, kernel, bias, res, out, s);
}

// ============================================================================
// 2. Half-Precision (FP16 / BF16) Tensor Core Implicit-GEMM 1D NLC Convolution
//    (mma.sync.aligned.m16n8k16.row.col.f32.{f16,bf16}.{f16,bf16}.f32, BK = 32)
// ============================================================================

template <bool IS_BF16>
__device__ __forceinline__ float conv1d_load_half(uint16_t v) {
    return IS_BF16 ? bf16_to_f32(v) : f16_to_f32(v);
}

template <bool IS_BF16>
__device__ __forceinline__ uint16_t conv1d_store_half(float v) {
    return IS_BF16 ? f32_to_bf16(v) : f32_to_f16(v);
}

template <int BN, bool IS_BF16>
__device__ __forceinline__ void conv1d_implicit_gemm_half_impl(
    const uint16_t* __restrict__ in,
    const uint16_t* __restrict__ kernel,
    const uint16_t* __restrict__ bias,
    const uint16_t* __restrict__ res,
    uint16_t* __restrict__ out,
    Conv1DImplicitGemmSpec s
) {
    constexpr int BM = 64;
    constexpr int BK = 32;
    constexpr int WM_TILES = (BN == 64) ? 2 : 1;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t group_id = lane >> 2;
    const uint32_t tid_g = lane & 3U;

    const uint32_t m0 = blockIdx.x * BM;
    const uint32_t n0 = blockIdx.y * BN;
    const uint32_t b = blockIdx.z;

    const uint32_t warp_m = (BN == 64) ? ((warp_id >> 1) * 32U) : (warp_id * 16U);
    const uint32_t warp_n = (BN == 64) ? ((warp_id & 1U) * 32U) : 0U;

    __shared__ uint16_t sA[BM][BK + 8];
    __shared__ uint16_t sB[BK][BN + 8];

    float acc[WM_TILES][4][4];
    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn][0] = 0.0f;
            acc[wm][wn][1] = 0.0f;
            acc[wm][wn][2] = 0.0f;
            acc[wm][wn][3] = 0.0f;
        }
    }

    const uint64_t in_batch_base = static_cast<uint64_t>(b) * s.in_s * s.c_in;
    const int32_t in_s_i = static_cast<int32_t>(s.in_s);
    const bool in_vec8 = ((s.c_in & 7U) == 0U) && ((reinterpret_cast<uintptr_t>(in) & 15U) == 0U);
    const bool k_vec8 = ((s.c_out & 7U) == 0U) && ((reinterpret_cast<uintptr_t>(kernel) & 15U) == 0U);

    for (uint32_t k_sp = 0U; k_sp < s.k_size; ++k_sp) {
        const int32_t k_off = static_cast<int32_t>(k_sp * s.k_dil) - s.pad_low;
        const uint64_t k_sp_base = static_cast<uint64_t>(k_sp) * s.c_in * s.c_out;

        for (uint32_t c_tile = 0U; c_tile < s.c_in; c_tile += BK) {
            // Load sA[64][32] cooperatively (256 uint4s -> 2 uint4s per thread).
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const uint32_t idx8 = tid + iter * 128U;
                const uint32_t row = idx8 >> 2;
                const uint32_t c_local = (idx8 & 3U) << 3;
                const uint32_t m_glob = m0 + row;
                const int32_t in_pos = static_cast<int32_t>(m_glob * s.stride) + k_off;
                const uint32_t c_glob = c_tile + c_local;
                if (m_glob < s.out_s && in_pos >= 0 && in_pos < in_s_i) {
                    const uint64_t base_off = in_batch_base + static_cast<uint64_t>(in_pos) * s.c_in + c_glob;
                    if (in_vec8 && c_glob + 8U <= s.c_in) {
                        *reinterpret_cast<uint4*>(&sA[row][c_local]) = *reinterpret_cast<const uint4*>(in + base_off);
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0U; j < 8U; ++j) {
                            sA[row][c_local + j] = (c_glob + j < s.c_in) ? in[base_off + j] : 0U;
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sA[row][c_local]) = make_uint4(0U, 0U, 0U, 0U);
                }
            }

            // Load sB[32][BN] cooperatively.
            if constexpr (BN == 64) {
                #pragma unroll
                for (int iter = 0; iter < 2; ++iter) {
                    const uint32_t idx8 = tid + iter * 128U;
                    const uint32_t k_local = idx8 >> 3;
                    const uint32_t n_local = (idx8 & 7U) << 3;
                    const uint32_t c_glob = c_tile + k_local;
                    const uint32_t n_glob = n0 + n_local;
                    if (c_glob < s.c_in) {
                        const uint64_t k_off_elem = k_sp_base + static_cast<uint64_t>(c_glob) * s.c_out + n_glob;
                        if (k_vec8 && n_glob + 8U <= s.c_out) {
                            *reinterpret_cast<uint4*>(&sB[k_local][n_local]) = *reinterpret_cast<const uint4*>(kernel + k_off_elem);
                        } else {
                            #pragma unroll
                            for (uint32_t j = 0U; j < 8U; ++j) {
                                sB[k_local][n_local + j] = (n_glob + j < s.c_out) ? kernel[k_off_elem + j] : 0U;
                            }
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&sB[k_local][n_local]) = make_uint4(0U, 0U, 0U, 0U);
                    }
                }
            } else {
                const uint32_t k_local = tid >> 2;
                const uint32_t n_local = (tid & 3U) << 3;
                const uint32_t c_glob = c_tile + k_local;
                const uint32_t n_glob = n0 + n_local;
                if (c_glob < s.c_in) {
                    const uint64_t k_off_elem = k_sp_base + static_cast<uint64_t>(c_glob) * s.c_out + n_glob;
                    if (k_vec8 && n_glob + 8U <= s.c_out) {
                        *reinterpret_cast<uint4*>(&sB[k_local][n_local]) = *reinterpret_cast<const uint4*>(kernel + k_off_elem);
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0U; j < 8U; ++j) {
                            sB[k_local][n_local + j] = (n_glob + j < s.c_out) ? kernel[k_off_elem + j] : 0U;
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sB[k_local][n_local]) = make_uint4(0U, 0U, 0U, 0U);
                }
            }

            __syncthreads();

            // Tensor Core MMA over BK=32 in 2 m16n8k16 steps.
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                uint32_t a_frag[WM_TILES][4];
                #pragma unroll
                for (int wm = 0; wm < WM_TILES; ++wm) {
                    const uint32_t r0 = warp_m + wm * 16U + group_id;
                    const uint32_t r1 = r0 + 8U;
                    const uint32_t k0 = kk + tid_g * 2U;
                    a_frag[wm][0] = static_cast<uint32_t>(sA[r0][k0]) | (static_cast<uint32_t>(sA[r0][k0 + 1U]) << 16);
                    a_frag[wm][1] = static_cast<uint32_t>(sA[r1][k0]) | (static_cast<uint32_t>(sA[r1][k0 + 1U]) << 16);
                    a_frag[wm][2] = static_cast<uint32_t>(sA[r0][k0 + 8U]) | (static_cast<uint32_t>(sA[r0][k0 + 9U]) << 16);
                    a_frag[wm][3] = static_cast<uint32_t>(sA[r1][k0 + 8U]) | (static_cast<uint32_t>(sA[r1][k0 + 9U]) << 16);
                }
                #pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    const uint32_t col = warp_n + wn * 8U + group_id;
                    const uint32_t k0 = kk + tid_g * 2U;
                    const uint32_t b0 = static_cast<uint32_t>(sB[k0][col]) | (static_cast<uint32_t>(sB[k0 + 1U][col]) << 16);
                    const uint32_t b1 = static_cast<uint32_t>(sB[k0 + 8U][col]) | (static_cast<uint32_t>(sB[k0 + 9U][col]) << 16);
                    #pragma unroll
                    for (int wm = 0; wm < WM_TILES; ++wm) {
                        if constexpr (IS_BF16) {
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                                : "+f"(acc[wm][wn][0]), "+f"(acc[wm][wn][1]),
                                  "+f"(acc[wm][wn][2]), "+f"(acc[wm][wn][3])
                                : "r"(a_frag[wm][0]), "r"(a_frag[wm][1]),
                                  "r"(a_frag[wm][2]), "r"(a_frag[wm][3]),
                                  "r"(b0), "r"(b1)
                            );
                        } else {
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                                : "+f"(acc[wm][wn][0]), "+f"(acc[wm][wn][1]),
                                  "+f"(acc[wm][wn][2]), "+f"(acc[wm][wn][3])
                                : "r"(a_frag[wm][0]), "r"(a_frag[wm][1]),
                                  "r"(a_frag[wm][2]), "r"(a_frag[wm][3]),
                                  "r"(b0), "r"(b1)
                            );
                        }
                    }
                }
            }

            __syncthreads();
        }
    }

    const uint64_t out_batch_base = static_cast<uint64_t>(b) * s.out_s * s.c_out;
    #pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
        const uint32_t col0 = n0 + warp_n + wn * 8U + tid_g * 2U;
        const uint32_t col1 = col0 + 1U;
        if (col0 >= s.c_out) continue;

        float b0 = s.has_bias ? conv1d_load_half<IS_BF16>(bias[col0]) : 0.0f;
        float b1 = (s.has_bias && col1 < s.c_out) ? conv1d_load_half<IS_BF16>(bias[col1]) : 0.0f;

        #pragma unroll
        for (int wm = 0; wm < WM_TILES; ++wm) {
            const uint32_t r0 = m0 + warp_m + wm * 16U + group_id;
            const uint32_t r1 = r0 + 8U;

            if (r0 < s.out_s) {
                const uint64_t off0 = out_batch_base + static_cast<uint64_t>(r0) * s.c_out + col0;
                float v0 = acc[wm][wn][0] + b0;
                if (s.has_res) v0 += conv1d_load_half<IS_BF16>(res[off0]);
                if (s.act != 0U) v0 = conv1d_tc_apply_act(v0, s.act, s.act_param);
                out[off0] = conv1d_store_half<IS_BF16>(v0);
                if (col1 < s.c_out) {
                    float v1 = acc[wm][wn][1] + b1;
                    if (s.has_res) v1 += conv1d_load_half<IS_BF16>(res[off0 + 1U]);
                    if (s.act != 0U) v1 = conv1d_tc_apply_act(v1, s.act, s.act_param);
                    out[off0 + 1U] = conv1d_store_half<IS_BF16>(v1);
                }
            }
            if (r1 < s.out_s) {
                const uint64_t off1 = out_batch_base + static_cast<uint64_t>(r1) * s.c_out + col0;
                float v2 = acc[wm][wn][2] + b0;
                if (s.has_res) v2 += conv1d_load_half<IS_BF16>(res[off1]);
                if (s.act != 0U) v2 = conv1d_tc_apply_act(v2, s.act, s.act_param);
                out[off1] = conv1d_store_half<IS_BF16>(v2);
                if (col1 < s.c_out) {
                    float v3 = acc[wm][wn][3] + b1;
                    if (s.has_res) v3 += conv1d_load_half<IS_BF16>(res[off1 + 1U]);
                    if (s.act != 0U) v3 = conv1d_tc_apply_act(v3, s.act, s.act_param);
                    out[off1 + 1U] = conv1d_store_half<IS_BF16>(v3);
                }
            }
        }
    }
}

extern "C" __global__ void conv1d_implicit_gemm_f16_n32(
    const uint16_t* __restrict__ in, const uint16_t* __restrict__ kernel,
    const uint16_t* __restrict__ bias, const uint16_t* __restrict__ res,
    uint16_t* __restrict__ out, Conv1DImplicitGemmSpec s
) {
    conv1d_implicit_gemm_half_impl<32, false>(in, kernel, bias, res, out, s);
}

extern "C" __global__ void conv1d_implicit_gemm_f16_n64(
    const uint16_t* __restrict__ in, const uint16_t* __restrict__ kernel,
    const uint16_t* __restrict__ bias, const uint16_t* __restrict__ res,
    uint16_t* __restrict__ out, Conv1DImplicitGemmSpec s
) {
    conv1d_implicit_gemm_half_impl<64, false>(in, kernel, bias, res, out, s);
}

extern "C" __global__ void conv1d_implicit_gemm_bf16_n32(
    const uint16_t* __restrict__ in, const uint16_t* __restrict__ kernel,
    const uint16_t* __restrict__ bias, const uint16_t* __restrict__ res,
    uint16_t* __restrict__ out, Conv1DImplicitGemmSpec s
) {
    conv1d_implicit_gemm_half_impl<32, true>(in, kernel, bias, res, out, s);
}

extern "C" __global__ void conv1d_implicit_gemm_bf16_n64(
    const uint16_t* __restrict__ in, const uint16_t* __restrict__ kernel,
    const uint16_t* __restrict__ bias, const uint16_t* __restrict__ res,
    uint16_t* __restrict__ out, Conv1DImplicitGemmSpec s
) {
    conv1d_implicit_gemm_half_impl<64, true>(in, kernel, bias, res, out, s);
}
