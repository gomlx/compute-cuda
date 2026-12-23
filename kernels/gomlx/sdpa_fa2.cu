// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Ampere+ (sm_80+) Tensor-Core FlashAttention-2 prefill kernels (PTX compute_80):
//   - Direct BSHD / BHSD / 3D-BHSD loads & stores (zero layout transposes)
//   - Exact TF32 (mma.sync.m16n8k8.tf32) for Float32, native FP16/BF16 (mma.sync.m16n8k16)
//   - Zero-bank-conflict XOR-swizzled shared memory (<= 48 KiB static SMEM, 0 bytes padding)
//   - Register-resident online softmax & O accumulation (zero score matrix VRAM traffic)
//   - Exact causal upper-triangle skip + fast cooperative Bool-mask tile skip (sliding window / padded KV)
//   - Full support for MHA/GQA/MQA, Bool & additive masks, attention bias, and per-batch SeqLens

#include <stdint.h>
#include <math.h>

// Must stay synchronized with ptx.SDPASpec in internal/ptx/fused_specs.go (184 bytes).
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
    uint32_t mask_mode;    // 0=none, 1=bool, 2=additive
    uint32_t has_bias;
    uint32_t has_seq_lens;
};

static constexpr float FA2_LOG2E = 1.44269504088896340736f;

__device__ __forceinline__ float fa2_f16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ uint16_t fa2_f32_to_f16(float f) {
    uint16_t out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float fa2_bf16_to_f32(uint16_t h) {
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint16_t fa2_f32_to_bf16(float f) {
    uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ uint32_t fa2_pack_f16x2(float a, float b) {
    uint32_t lo = static_cast<uint32_t>(fa2_f32_to_f16(a));
    uint32_t hi = static_cast<uint32_t>(fa2_f32_to_f16(b));
    return lo | (hi << 16);
}

__device__ __forceinline__ uint32_t fa2_pack_bf16x2(float a, float b) {
    uint32_t lo = static_cast<uint32_t>(fa2_f32_to_bf16(a));
    uint32_t hi = static_cast<uint32_t>(fa2_f32_to_bf16(b));
    return lo | (hi << 16);
}

__device__ __forceinline__ void fa2_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void fa2_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" : : : "memory");
}

__device__ __forceinline__ void fa2_cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" : : : "memory");
}

__device__ __forceinline__ void fa2_mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

template <bool IS_BF16>
__device__ __forceinline__ void fa2_mma_m16n8k16_half(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    if constexpr (IS_BF16) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }
}

// XOR swizzles preserving 16-byte vector alignment while giving 0-way bank conflicts on Q, K, and V.
__device__ __forceinline__ uint32_t fa2_swz_f32(uint32_t r, uint32_t c) {
    return c ^ (((r & 3U) << 3) | (r & 4U));
}

__device__ __forceinline__ uint32_t fa2_swz_f16(uint32_t r, uint32_t c) {
    return c ^ ((r & 7U) << 3);
}

// 4-lane warp reduction (within each group of 4 lanes sharing the same row gid = lane>>2).
__device__ __forceinline__ float fa2_row4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, 1));
    return v;
}

__device__ __forceinline__ float fa2_row4_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 1);
    return v;
}

// SWAR check: returns true if all 4 bytes of w are non-zero (works for any non-zero Bool byte).
__device__ __forceinline__ bool fa2_u32_all_nonzero(uint32_t w) {
    return (((w - 0x01010101U) & ~w & 0x80808080U) == 0U);
}

// Cooperative Bool-mask tile classification:
//   returns 0 if ALL entries in [q_start..q_limit) x [kv_start..kv_limit) within the BRxBC tile are 0 (skip tile!)
//   returns 2 if ALL in-bounds entries in the BRxBC tile are non-zero (skip per-element mask loads in softmax!)
//   returns 1 if mixed (apply per-element mask in softmax).
template <int BR, int BC>
__device__ __forceinline__ int fa2_bool_mask_tile_classify(
    const uint8_t* __restrict__ mask_base,
    uint64_t q_start, uint64_t q_limit,
    uint64_t kv_start, uint64_t kv_limit,
    uint64_t mask_seq_stride, uint64_t mask_kv_stride,
    uint32_t tid
) {
    int any_v = 0;
    int all_v = 1;
    constexpr int TOTAL = BR * BC;
    if (mask_kv_stride == 1ULL) {
        // 128-bit vectorized scan: for BR=64, BC=32 (2048 B), 128 threads do literally 1 LDG.128 each!
        for (int idx = static_cast<int>(tid) * 16; idx < TOTAL; idx += 128 * 16) {
            int qr = idx / BC;
            int kc = idx - qr * BC;
            uint64_t q_pos = q_start + static_cast<uint64_t>(qr);
            uint64_t k_pos = kv_start + static_cast<uint64_t>(kc);
            if (q_pos < q_limit && k_pos < kv_limit) {
                const uint8_t* p = mask_base + q_pos * mask_seq_stride + k_pos;
                if (k_pos + 16ULL <= kv_limit && (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL) {
                    uint4 v = *reinterpret_cast<const uint4*>(p);
                    if ((v.x | v.y | v.z | v.w) != 0U) any_v = 1;
                    if (!(fa2_u32_all_nonzero(v.x) && fa2_u32_all_nonzero(v.y) &&
                          fa2_u32_all_nonzero(v.z) && fa2_u32_all_nonzero(v.w))) {
                        all_v = 0;
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        if (k_pos + static_cast<uint64_t>(j) < kv_limit) {
                            if (p[j] != 0U) any_v = 1;
                            else all_v = 0;
                        }
                    }
                }
            }
        }
    } else {
        for (int idx = static_cast<int>(tid); idx < TOTAL; idx += 128) {
            int qr = idx / BC;
            int kc = idx - qr * BC;
            uint64_t q_pos = q_start + static_cast<uint64_t>(qr);
            uint64_t k_pos = kv_start + static_cast<uint64_t>(kc);
            if (q_pos < q_limit && k_pos < kv_limit) {
                if (mask_base[q_pos * mask_seq_stride + k_pos * mask_kv_stride] != 0U) any_v = 1;
                else all_v = 0;
            }
        }
    }
    if (__syncthreads_or(any_v) == 0) return 0;
    if (__syncthreads_and(all_v) != 0) return 2;
    return 1;
}

// ============================================================================
// 1. Float32 (TF32 Tensor Core mma.sync.m16n8k8) FlashAttention-2 Prefill
//    Supports D_PAD = 64 (BR=64, BC=64, 32 KiB SMEM) and D_PAD = 128 (BR=64, BC=32, 48 KiB SMEM).
// ============================================================================

template <int D_PAD, int BC>
__device__ void fa2_tf32_impl(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const uint8_t* __restrict__ mask,
    const float* __restrict__ bias,
    const int32_t* __restrict__ q_lens,
    const int32_t* __restrict__ kv_lens,
    float* __restrict__ out,
    SDPASpec spec
) {
    constexpr int BR = 64;
    constexpr int NTHREADS = 128;
    constexpr int D_N8 = D_PAD / 8;
    constexpr int BC_N8 = BC / 8;

    const uint64_t q_tile = static_cast<uint64_t>(blockIdx.x);
    const uint64_t h = static_cast<uint64_t>(blockIdx.y);
    const uint64_t b = static_cast<uint64_t>(blockIdx.z);
    const uint64_t q_start = q_tile * BR;

    const uint64_t kv_h = h / (spec.num_heads / spec.num_kv_heads);
    const uint64_t q_limit = spec.has_seq_lens ? static_cast<uint64_t>(q_lens[b]) : spec.seq_len;
    const uint64_t kv_limit = spec.has_seq_lens ? static_cast<uint64_t>(kv_lens[b]) : spec.kv_len;

    const float* q_base = q + b * spec.q_batch_stride + h * spec.q_head_stride;
    const float* k_base = k + b * spec.kv_batch_stride + kv_h * spec.kv_head_stride;
    const float* v_base = v + b * spec.kv_batch_stride + kv_h * spec.kv_head_stride;
    float* o_base = out + b * spec.q_batch_stride + h * spec.q_head_stride;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint32_t warp_q0 = warp_id * 16U;

    // Early zero-out if entire query tile is beyond q_limit.
    if (q_start >= q_limit) {
        for (uint32_t r = tid >> 5; r < BR; r += 4U) {
            uint64_t q_pos = q_start + r;
            if (q_pos < spec.seq_len) {
                float* o_row = o_base + q_pos * spec.q_seq_stride;
                for (uint64_t d = lane; d < spec.head_dim; d += 32ULL) {
                    o_row[d] = 0.0f;
                }
            }
        }
        return;
    }

    __shared__ float sQ[BR][D_PAD];
    __shared__ float sKV[BC][D_PAD];

    const bool head_aligned = (spec.head_dim == D_PAD) &&
        ((reinterpret_cast<uintptr_t>(q_base) & 15ULL) == 0ULL) &&
        ((spec.q_seq_stride & 3ULL) == 0ULL);
    const bool kv_aligned = (spec.head_dim == D_PAD) &&
        ((reinterpret_cast<uintptr_t>(k_base) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(v_base) & 15ULL) == 0ULL) &&
        ((spec.kv_seq_stride & 3ULL) == 0ULL);

    // Load Q[BR, D_PAD] into XOR-swizzled sQ once per CTA.
    constexpr int Q_VEC4 = (BR * D_PAD) / 4;
    constexpr int D_VEC4 = D_PAD / 4;
    for (int idx = static_cast<int>(tid); idx < Q_VEC4; idx += NTHREADS) {
        uint32_t r = static_cast<uint32_t>(idx / D_VEC4);
        uint32_t c = static_cast<uint32_t>((idx - static_cast<int>(r) * D_VEC4) * 4);
        uint32_t sc = fa2_swz_f32(r, c);
        uint64_t q_pos = q_start + r;
        if (q_pos < q_limit) {
            if (head_aligned) {
                fa2_cp_async_16(&sQ[r][sc], q_base + q_pos * spec.q_seq_stride + c);
            } else {
                const float* qr = q_base + q_pos * spec.q_seq_stride;
                float4 fv = make_float4(
                    (c + 0U < spec.head_dim) ? qr[c + 0U] : 0.0f,
                    (c + 1U < spec.head_dim) ? qr[c + 1U] : 0.0f,
                    (c + 2U < spec.head_dim) ? qr[c + 2U] : 0.0f,
                    (c + 3U < spec.head_dim) ? qr[c + 3U] : 0.0f
                );
                *reinterpret_cast<float4*>(&sQ[r][sc]) = fv;
            }
        } else {
            *reinterpret_cast<float4*>(&sQ[r][sc]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    if (head_aligned) {
        fa2_cp_async_commit();
        fa2_cp_async_wait_all();
    }
    __syncthreads();

    float o_acc[D_N8][4];
    #pragma unroll
    for (int di = 0; di < D_N8; ++di) {
        o_acc[di][0] = 0.0f;
        o_acc[di][1] = 0.0f;
        o_acc[di][2] = 0.0f;
        o_acc[di][3] = 0.0f;
    }
    float row_m0 = -INFINITY, row_m1 = -INFINITY;
    float row_l0 = 0.0f, row_l1 = 0.0f;

    const float scale = static_cast<float>(spec.scale);
    uint64_t kv_end = kv_limit;
    if (spec.causal) {
        uint64_t max_q_end = q_start + BR;
        if (max_q_end < kv_end) kv_end = max_q_end;
    }

    const uint8_t* mask_base = nullptr;
    const float* add_mask_base = nullptr;
    if (spec.mask_mode == 1U) {
        mask_base = mask + b * spec.mask_batch_stride + h * spec.mask_head_stride;
    } else if (spec.mask_mode == 2U) {
        add_mask_base = reinterpret_cast<const float*>(mask) + b * spec.mask_batch_stride + h * spec.mask_head_stride;
    }
    const float* bias_base = spec.has_bias ? (bias + b * spec.bias_batch_stride + h * spec.bias_head_stride) : nullptr;

    constexpr int KV_VEC4 = (BC * D_PAD) / 4;
    const uint64_t q_row0 = q_start + warp_q0 + gid;
    const uint64_t q_row1 = q_row0 + 8ULL;

    for (uint64_t kv_start = 0ULL; kv_start < kv_end; kv_start += BC) {
        // Fast cooperative Bool-mask tile classification:
        // 0 => all false (skip tile); 2 => all true (skip per-element mask loads); 1 => mixed.
        int bool_tile_state = 2;
        if (spec.mask_mode == 1U) {
            bool_tile_state = fa2_bool_mask_tile_classify<BR, BC>(
                mask_base, q_start, q_limit, kv_start, kv_limit,
                spec.mask_seq_stride, spec.mask_kv_stride, tid);
            if (bool_tile_state == 0) continue;
        }

        // 1. Load K[BC, D_PAD] into sKV.
        for (int idx = static_cast<int>(tid); idx < KV_VEC4; idx += NTHREADS) {
            uint32_t r = static_cast<uint32_t>(idx / D_VEC4);
            uint32_t c = static_cast<uint32_t>((idx - static_cast<int>(r) * D_VEC4) * 4);
            uint32_t sc = fa2_swz_f32(r, c);
            uint64_t k_pos = kv_start + r;
            if (k_pos < kv_limit) {
                if (kv_aligned) {
                    fa2_cp_async_16(&sKV[r][sc], k_base + k_pos * spec.kv_seq_stride + c);
                } else {
                    const float* kr = k_base + k_pos * spec.kv_seq_stride;
                    float4 fv = make_float4(
                        (c + 0U < spec.head_dim) ? kr[c + 0U] : 0.0f,
                        (c + 1U < spec.head_dim) ? kr[c + 1U] : 0.0f,
                        (c + 2U < spec.head_dim) ? kr[c + 2U] : 0.0f,
                        (c + 3U < spec.head_dim) ? kr[c + 3U] : 0.0f
                    );
                    *reinterpret_cast<float4*>(&sKV[r][sc]) = fv;
                }
            } else {
                *reinterpret_cast<float4*>(&sKV[r][sc]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (kv_aligned) {
            fa2_cp_async_commit();
            fa2_cp_async_wait_all();
        }
        __syncthreads();

        // 2. Compute S[16, BC] = Q[16, D] @ K[BC, D]^T via TF32 mma.sync.m16n8k8.
        float s_acc[BC_N8][4];
        #pragma unroll
        for (int ni = 0; ni < BC_N8; ++ni) {
            s_acc[ni][0] = 0.0f;
            s_acc[ni][1] = 0.0f;
            s_acc[ni][2] = 0.0f;
            s_acc[ni][3] = 0.0f;
        }

        const uint32_t qr0 = warp_q0 + gid;
        const uint32_t qr1 = qr0 + 8U;
        #pragma unroll
        for (int dk = 0; dk < D_PAD; dk += 8) {
            uint32_t c0 = static_cast<uint32_t>(dk) + tid_g;
            uint32_t c1 = c0 + 4U;
            uint32_t a0 = __float_as_uint(sQ[qr0][fa2_swz_f32(qr0, c0)]);
            uint32_t a1 = __float_as_uint(sQ[qr1][fa2_swz_f32(qr1, c0)]);
            uint32_t a2 = __float_as_uint(sQ[qr0][fa2_swz_f32(qr0, c1)]);
            uint32_t a3 = __float_as_uint(sQ[qr1][fa2_swz_f32(qr1, c1)]);
            #pragma unroll
            for (int ni = 0; ni < BC_N8; ++ni) {
                uint32_t kr = static_cast<uint32_t>(ni * 8) + gid;
                uint32_t b0 = __float_as_uint(sKV[kr][fa2_swz_f32(kr, c0)]);
                uint32_t b1 = __float_as_uint(sKV[kr][fa2_swz_f32(kr, c1)]);
                fa2_mma_m16n8k8_tf32(s_acc[ni][0], s_acc[ni][1], s_acc[ni][2], s_acc[ni][3], a0, a1, a2, a3, b0, b1);
            }
        }

        // Wait for all warps to finish reading K from sKV before loading V into sKV.
        __syncthreads();

        // 3. Load V[BC, D_PAD] into sKV (overlaps with registers/softmax if desired; here clean cp.async before softmax).
        for (int idx = static_cast<int>(tid); idx < KV_VEC4; idx += NTHREADS) {
            uint32_t r = static_cast<uint32_t>(idx / D_VEC4);
            uint32_t c = static_cast<uint32_t>((idx - static_cast<int>(r) * D_VEC4) * 4);
            uint32_t sc = fa2_swz_f32(r, c);
            uint64_t k_pos = kv_start + r;
            if (k_pos < kv_limit) {
                if (kv_aligned) {
                    fa2_cp_async_16(&sKV[r][sc], v_base + k_pos * spec.kv_seq_stride + c);
                } else {
                    const float* vr = v_base + k_pos * spec.kv_seq_stride;
                    float4 fv = make_float4(
                        (c + 0U < spec.head_dim) ? vr[c + 0U] : 0.0f,
                        (c + 1U < spec.head_dim) ? vr[c + 1U] : 0.0f,
                        (c + 2U < spec.head_dim) ? vr[c + 2U] : 0.0f,
                        (c + 3U < spec.head_dim) ? vr[c + 3U] : 0.0f
                    );
                    *reinterpret_cast<float4*>(&sKV[r][sc]) = fv;
                }
            } else {
                *reinterpret_cast<float4*>(&sKV[r][sc]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (kv_aligned) fa2_cp_async_commit();

        // 4. Scale, mask/bias, and online FlashAttention-2 softmax in registers (overlaps with V cp.async!).
        float tile_m0 = -INFINITY, tile_m1 = -INFINITY;
        #pragma unroll
        for (int ni = 0; ni < BC_N8; ++ni) {
            uint64_t kc0 = kv_start + static_cast<uint64_t>(ni * 8) + static_cast<uint64_t>(tid_g * 2U);
            uint64_t kc1 = kc0 + 1ULL;

            float v00 = s_acc[ni][0] * scale;
            float v01 = s_acc[ni][1] * scale;
            float v10 = s_acc[ni][2] * scale;
            float v11 = s_acc[ni][3] * scale;

            if (spec.has_bias) {
                if (q_row0 < q_limit) {
                    if (kc0 < kv_limit) v00 += bias_base[q_row0 * spec.bias_seq_stride + kc0 * spec.bias_kv_stride];
                    if (kc1 < kv_limit) v01 += bias_base[q_row0 * spec.bias_seq_stride + kc1 * spec.bias_kv_stride];
                }
                if (q_row1 < q_limit) {
                    if (kc0 < kv_limit) v10 += bias_base[q_row1 * spec.bias_seq_stride + kc0 * spec.bias_kv_stride];
                    if (kc1 < kv_limit) v11 += bias_base[q_row1 * spec.bias_seq_stride + kc1 * spec.bias_kv_stride];
                }
            }
            if (spec.mask_mode == 2U) {
                if (q_row0 < q_limit) {
                    if (kc0 < kv_limit) v00 += add_mask_base[q_row0 * spec.mask_seq_stride + kc0 * spec.mask_kv_stride];
                    if (kc1 < kv_limit) v01 += add_mask_base[q_row0 * spec.mask_seq_stride + kc1 * spec.mask_kv_stride];
                }
                if (q_row1 < q_limit) {
                    if (kc0 < kv_limit) v10 += add_mask_base[q_row1 * spec.mask_seq_stride + kc0 * spec.mask_kv_stride];
                    if (kc1 < kv_limit) v11 += add_mask_base[q_row1 * spec.mask_seq_stride + kc1 * spec.mask_kv_stride];
                }
            }

            bool ok00 = (q_row0 < q_limit) && (kc0 < kv_limit) && (!spec.causal || kc0 <= q_row0);
            bool ok01 = (q_row0 < q_limit) && (kc1 < kv_limit) && (!spec.causal || kc1 <= q_row0);
            bool ok10 = (q_row1 < q_limit) && (kc0 < kv_limit) && (!spec.causal || kc0 <= q_row1);
            bool ok11 = (q_row1 < q_limit) && (kc1 < kv_limit) && (!spec.causal || kc1 <= q_row1);
            if (bool_tile_state == 1) {
                if (ok00 && mask_base[q_row0 * spec.mask_seq_stride + kc0 * spec.mask_kv_stride] == 0U) ok00 = false;
                if (ok01 && mask_base[q_row0 * spec.mask_seq_stride + kc1 * spec.mask_kv_stride] == 0U) ok01 = false;
                if (ok10 && mask_base[q_row1 * spec.mask_seq_stride + kc0 * spec.mask_kv_stride] == 0U) ok10 = false;
                if (ok11 && mask_base[q_row1 * spec.mask_seq_stride + kc1 * spec.mask_kv_stride] == 0U) ok11 = false;
            }
            s_acc[ni][0] = ok00 ? v00 : -INFINITY;
            s_acc[ni][1] = ok01 ? v01 : -INFINITY;
            s_acc[ni][2] = ok10 ? v10 : -INFINITY;
            s_acc[ni][3] = ok11 ? v11 : -INFINITY;

            tile_m0 = fmaxf(tile_m0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            tile_m1 = fmaxf(tile_m1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }

        tile_m0 = fa2_row4_max(tile_m0);
        tile_m1 = fa2_row4_max(tile_m1);

        float new_m0 = fmaxf(row_m0, tile_m0);
        float new_m1 = fmaxf(row_m1, tile_m1);
        float alpha0 = (row_m0 == -INFINITY) ? 0.0f : exp2f((row_m0 - new_m0) * FA2_LOG2E);
        float alpha1 = (row_m1 == -INFINITY) ? 0.0f : exp2f((row_m1 - new_m1) * FA2_LOG2E);

        if (alpha0 != 1.0f || alpha1 != 1.0f) {
            #pragma unroll
            for (int di = 0; di < D_N8; ++di) {
                o_acc[di][0] *= alpha0;
                o_acc[di][1] *= alpha0;
                o_acc[di][2] *= alpha1;
                o_acc[di][3] *= alpha1;
            }
        }
        row_l0 *= alpha0;
        row_l1 *= alpha1;
        row_m0 = new_m0;
        row_m1 = new_m1;

        float sum_p0 = 0.0f, sum_p1 = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < BC_N8; ++ni) {
            float p00 = (s_acc[ni][0] == -INFINITY) ? 0.0f : exp2f((s_acc[ni][0] - new_m0) * FA2_LOG2E);
            float p01 = (s_acc[ni][1] == -INFINITY) ? 0.0f : exp2f((s_acc[ni][1] - new_m0) * FA2_LOG2E);
            float p10 = (s_acc[ni][2] == -INFINITY) ? 0.0f : exp2f((s_acc[ni][2] - new_m1) * FA2_LOG2E);
            float p11 = (s_acc[ni][3] == -INFINITY) ? 0.0f : exp2f((s_acc[ni][3] - new_m1) * FA2_LOG2E);
            s_acc[ni][0] = p00;
            s_acc[ni][1] = p01;
            s_acc[ni][2] = p10;
            s_acc[ni][3] = p11;
            sum_p0 += p00 + p01;
            sum_p1 += p10 + p11;
        }
        row_l0 += fa2_row4_sum(sum_p0);
        row_l1 += fa2_row4_sum(sum_p1);

        if (kv_aligned) fa2_cp_async_wait_all();
        __syncthreads();

        // 5. Compute O[16, D] += P[16, BC] @ V[BC, D] via register-shuffled TF32 mma.sync.m16n8k8.
        const int src0 = static_cast<int>((gid << 2) | (tid_g >> 1));
        const int src1 = src0 | 2;
        const bool pick_odd = (tid_g & 1U) != 0U;
        #pragma unroll
        for (int ni = 0; ni < BC_N8; ++ni) {
            float r0_lo0 = __shfl_sync(0xFFFFFFFFU, s_acc[ni][0], src0);
            float r0_lo1 = __shfl_sync(0xFFFFFFFFU, s_acc[ni][1], src0);
            float r0_hi0 = __shfl_sync(0xFFFFFFFFU, s_acc[ni][0], src1);
            float r0_hi1 = __shfl_sync(0xFFFFFFFFU, s_acc[ni][1], src1);
            float r1_lo0 = __shfl_sync(0xFFFFFFFFU, s_acc[ni][2], src0);
            float r1_lo1 = __shfl_sync(0xFFFFFFFFU, s_acc[ni][3], src0);
            float r1_hi0 = __shfl_sync(0xFFFFFFFFU, s_acc[ni][2], src1);
            float r1_hi1 = __shfl_sync(0xFFFFFFFFU, s_acc[ni][3], src1);

            uint32_t a0 = __float_as_uint(pick_odd ? r0_lo1 : r0_lo0);
            uint32_t a1 = __float_as_uint(pick_odd ? r1_lo1 : r1_lo0);
            uint32_t a2 = __float_as_uint(pick_odd ? r0_hi1 : r0_hi0);
            uint32_t a3 = __float_as_uint(pick_odd ? r1_hi1 : r1_hi0);

            uint32_t vr0 = static_cast<uint32_t>(ni * 8) + tid_g;
            uint32_t vr1 = vr0 + 4U;
            #pragma unroll
            for (int di = 0; di < D_N8; ++di) {
                uint32_t vc = static_cast<uint32_t>(di * 8) + gid;
                uint32_t b0 = __float_as_uint(sKV[vr0][fa2_swz_f32(vr0, vc)]);
                uint32_t b1 = __float_as_uint(sKV[vr1][fa2_swz_f32(vr1, vc)]);
                fa2_mma_m16n8k8_tf32(o_acc[di][0], o_acc[di][1], o_acc[di][2], o_acc[di][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // 6. Final normalize & direct BSHD/BHSD store (0 transposes).
    float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
    float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
    if (q_row0 < spec.seq_len) {
        float* o_r0 = o_base + q_row0 * spec.q_seq_stride;
        #pragma unroll
        for (int di = 0; di < D_N8; ++di) {
            uint64_t d0 = static_cast<uint64_t>(di * 8) + static_cast<uint64_t>(tid_g * 2U);
            if (d0 + 1ULL < spec.head_dim) {
                o_r0[d0] = o_acc[di][0] * inv_l0;
                o_r0[d0 + 1ULL] = o_acc[di][1] * inv_l0;
            } else if (d0 < spec.head_dim) {
                o_r0[d0] = o_acc[di][0] * inv_l0;
            }
        }
    }
    if (q_row1 < spec.seq_len) {
        float* o_r1 = o_base + q_row1 * spec.q_seq_stride;
        #pragma unroll
        for (int di = 0; di < D_N8; ++di) {
            uint64_t d0 = static_cast<uint64_t>(di * 8) + static_cast<uint64_t>(tid_g * 2U);
            if (d0 + 1ULL < spec.head_dim) {
                o_r1[d0] = o_acc[di][2] * inv_l1;
                o_r1[d0 + 1ULL] = o_acc[di][3] * inv_l1;
            } else if (d0 < spec.head_dim) {
                o_r1[d0] = o_acc[di][2] * inv_l1;
            }
        }
    }
}

// ============================================================================
// 2. Float16 / BFloat16 (Native mma.sync.m16n8k16) FlashAttention-2 Prefill
//    Supports D_PAD = 64 (BR=64, BC=64, 16 KiB SMEM), D_PAD = 128 (BR=64, BC=64, 32 KiB SMEM),
//    and D_PAD = 256 (BR=64, BC=32, 48 KiB SMEM). Zero shuffles for P @ V!
// ============================================================================

template <bool IS_BF16, int D_PAD, int BC>
__device__ void fa2_half_impl(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint8_t* __restrict__ mask,
    const uint16_t* __restrict__ bias,
    const int32_t* __restrict__ q_lens,
    const int32_t* __restrict__ kv_lens,
    uint16_t* __restrict__ out,
    SDPASpec spec
) {
    constexpr int BR = 64;
    constexpr int NTHREADS = 128;
    constexpr int D_N8 = D_PAD / 8;
    constexpr int BC_N8 = BC / 8;

    const uint64_t q_tile = static_cast<uint64_t>(blockIdx.x);
    const uint64_t h = static_cast<uint64_t>(blockIdx.y);
    const uint64_t b = static_cast<uint64_t>(blockIdx.z);
    const uint64_t q_start = q_tile * BR;

    const uint64_t kv_h = h / (spec.num_heads / spec.num_kv_heads);
    const uint64_t q_limit = spec.has_seq_lens ? static_cast<uint64_t>(q_lens[b]) : spec.seq_len;
    const uint64_t kv_limit = spec.has_seq_lens ? static_cast<uint64_t>(kv_lens[b]) : spec.kv_len;

    const uint16_t* q_base = q + b * spec.q_batch_stride + h * spec.q_head_stride;
    const uint16_t* k_base = k + b * spec.kv_batch_stride + kv_h * spec.kv_head_stride;
    const uint16_t* v_base = v + b * spec.kv_batch_stride + kv_h * spec.kv_head_stride;
    uint16_t* o_base = out + b * spec.q_batch_stride + h * spec.q_head_stride;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint32_t warp_q0 = warp_id * 16U;

    if (q_start >= q_limit) {
        for (uint32_t r = tid >> 5; r < BR; r += 4U) {
            uint64_t q_pos = q_start + r;
            if (q_pos < spec.seq_len) {
                uint16_t* o_row = o_base + q_pos * spec.q_seq_stride;
                for (uint64_t d = lane; d < spec.head_dim; d += 32ULL) {
                    o_row[d] = 0U;
                }
            }
        }
        return;
    }

    __shared__ uint16_t sQ[BR][D_PAD];
    __shared__ uint16_t sKV[BC][D_PAD];

    const bool head_aligned = (spec.head_dim == D_PAD) &&
        ((reinterpret_cast<uintptr_t>(q_base) & 15ULL) == 0ULL) &&
        ((spec.q_seq_stride & 7ULL) == 0ULL);
    const bool kv_aligned = (spec.head_dim == D_PAD) &&
        ((reinterpret_cast<uintptr_t>(k_base) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(v_base) & 15ULL) == 0ULL) &&
        ((spec.kv_seq_stride & 7ULL) == 0ULL);

    constexpr int Q_VEC8 = (BR * D_PAD) / 8;
    constexpr int D_VEC8 = D_PAD / 8;
    for (int idx = static_cast<int>(tid); idx < Q_VEC8; idx += NTHREADS) {
        uint32_t r = static_cast<uint32_t>(idx / D_VEC8);
        uint32_t c = static_cast<uint32_t>((idx - static_cast<int>(r) * D_VEC8) * 8);
        uint32_t sc = fa2_swz_f16(r, c);
        uint64_t q_pos = q_start + r;
        if (q_pos < q_limit) {
            if (head_aligned) {
                fa2_cp_async_16(&sQ[r][sc], q_base + q_pos * spec.q_seq_stride + c);
            } else {
                const uint16_t* qr = q_base + q_pos * spec.q_seq_stride;
                #pragma unroll
                for (uint32_t j = 0U; j < 8U; ++j) {
                    sQ[r][sc + j] = (c + j < spec.head_dim) ? qr[c + j] : 0U;
                }
            }
        } else {
            *reinterpret_cast<uint4*>(&sQ[r][sc]) = make_uint4(0U, 0U, 0U, 0U);
        }
    }
    if (head_aligned) {
        fa2_cp_async_commit();
        fa2_cp_async_wait_all();
    }
    __syncthreads();

    float o_acc[D_N8][4];
    #pragma unroll
    for (int di = 0; di < D_N8; ++di) {
        o_acc[di][0] = 0.0f;
        o_acc[di][1] = 0.0f;
        o_acc[di][2] = 0.0f;
        o_acc[di][3] = 0.0f;
    }
    float row_m0 = -INFINITY, row_m1 = -INFINITY;
    float row_l0 = 0.0f, row_l1 = 0.0f;

    const float scale = static_cast<float>(spec.scale);
    uint64_t kv_end = kv_limit;
    if (spec.causal) {
        uint64_t max_q_end = q_start + BR;
        if (max_q_end < kv_end) kv_end = max_q_end;
    }

    const uint8_t* mask_base = nullptr;
    const uint16_t* add_mask_base = nullptr;
    if (spec.mask_mode == 1U) {
        mask_base = mask + b * spec.mask_batch_stride + h * spec.mask_head_stride;
    } else if (spec.mask_mode == 2U) {
        add_mask_base = reinterpret_cast<const uint16_t*>(mask) + b * spec.mask_batch_stride + h * spec.mask_head_stride;
    }
    const uint16_t* bias_base = spec.has_bias ? (bias + b * spec.bias_batch_stride + h * spec.bias_head_stride) : nullptr;

    constexpr int KV_VEC8 = (BC * D_PAD) / 8;
    const uint64_t q_row0 = q_start + warp_q0 + gid;
    const uint64_t q_row1 = q_row0 + 8ULL;

    auto load_half_f32 = [](uint16_t hval) -> float {
        return IS_BF16 ? fa2_bf16_to_f32(hval) : fa2_f16_to_f32(hval);
    };
    auto store_f32_half = [](float fv) -> uint16_t {
        return IS_BF16 ? fa2_f32_to_bf16(fv) : fa2_f32_to_f16(fv);
    };
    auto pack_h2 = [](float a, float b) -> uint32_t {
        return IS_BF16 ? fa2_pack_bf16x2(a, b) : fa2_pack_f16x2(a, b);
    };

    for (uint64_t kv_start = 0ULL; kv_start < kv_end; kv_start += BC) {
        int bool_tile_state = 2;
        if (spec.mask_mode == 1U) {
            bool_tile_state = fa2_bool_mask_tile_classify<BR, BC>(
                mask_base, q_start, q_limit, kv_start, kv_limit,
                spec.mask_seq_stride, spec.mask_kv_stride, tid);
            if (bool_tile_state == 0) continue;
        }

        // 1. Load K[BC, D_PAD] into sKV.
        for (int idx = static_cast<int>(tid); idx < KV_VEC8; idx += NTHREADS) {
            uint32_t r = static_cast<uint32_t>(idx / D_VEC8);
            uint32_t c = static_cast<uint32_t>((idx - static_cast<int>(r) * D_VEC8) * 8);
            uint32_t sc = fa2_swz_f16(r, c);
            uint64_t k_pos = kv_start + r;
            if (k_pos < kv_limit) {
                if (kv_aligned) {
                    fa2_cp_async_16(&sKV[r][sc], k_base + k_pos * spec.kv_seq_stride + c);
                } else {
                    const uint16_t* kr = k_base + k_pos * spec.kv_seq_stride;
                    #pragma unroll
                    for (uint32_t j = 0U; j < 8U; ++j) {
                        sKV[r][sc + j] = (c + j < spec.head_dim) ? kr[c + j] : 0U;
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&sKV[r][sc]) = make_uint4(0U, 0U, 0U, 0U);
            }
        }
        if (kv_aligned) {
            fa2_cp_async_commit();
            fa2_cp_async_wait_all();
        }
        __syncthreads();

        // 2. S[16, BC] = Q @ K^T via native mma.sync.m16n8k16.
        float s_acc[BC_N8][4];
        #pragma unroll
        for (int ni = 0; ni < BC_N8; ++ni) {
            s_acc[ni][0] = 0.0f;
            s_acc[ni][1] = 0.0f;
            s_acc[ni][2] = 0.0f;
            s_acc[ni][3] = 0.0f;
        }
        const uint32_t qr0 = warp_q0 + gid;
        const uint32_t qr1 = qr0 + 8U;
        #pragma unroll
        for (int dk = 0; dk < D_PAD; dk += 16) {
            uint32_t c0 = static_cast<uint32_t>(dk) + tid_g * 2U;
            uint32_t c1 = c0 + 8U;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[qr0][fa2_swz_f16(qr0, c0)]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[qr1][fa2_swz_f16(qr1, c0)]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[qr0][fa2_swz_f16(qr0, c1)]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[qr1][fa2_swz_f16(qr1, c1)]);
            #pragma unroll
            for (int ni = 0; ni < BC_N8; ++ni) {
                uint32_t kr = static_cast<uint32_t>(ni * 8) + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sKV[kr][fa2_swz_f16(kr, c0)]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sKV[kr][fa2_swz_f16(kr, c1)]);
                fa2_mma_m16n8k16_half<IS_BF16>(s_acc[ni][0], s_acc[ni][1], s_acc[ni][2], s_acc[ni][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();

        // 3. Load V[BC, D_PAD] into sKV while softmax runs in registers.
        for (int idx = static_cast<int>(tid); idx < KV_VEC8; idx += NTHREADS) {
            uint32_t r = static_cast<uint32_t>(idx / D_VEC8);
            uint32_t c = static_cast<uint32_t>((idx - static_cast<int>(r) * D_VEC8) * 8);
            uint32_t sc = fa2_swz_f16(r, c);
            uint64_t k_pos = kv_start + r;
            if (k_pos < kv_limit) {
                if (kv_aligned) {
                    fa2_cp_async_16(&sKV[r][sc], v_base + k_pos * spec.kv_seq_stride + c);
                } else {
                    const uint16_t* vr = v_base + k_pos * spec.kv_seq_stride;
                    #pragma unroll
                    for (uint32_t j = 0U; j < 8U; ++j) {
                        sKV[r][sc + j] = (c + j < spec.head_dim) ? vr[c + j] : 0U;
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&sKV[r][sc]) = make_uint4(0U, 0U, 0U, 0U);
            }
        }
        if (kv_aligned) fa2_cp_async_commit();

        // 4. Online softmax in registers.
        float tile_m0 = -INFINITY, tile_m1 = -INFINITY;
        #pragma unroll
        for (int ni = 0; ni < BC_N8; ++ni) {
            uint64_t kc0 = kv_start + static_cast<uint64_t>(ni * 8) + static_cast<uint64_t>(tid_g * 2U);
            uint64_t kc1 = kc0 + 1ULL;

            float v00 = s_acc[ni][0] * scale;
            float v01 = s_acc[ni][1] * scale;
            float v10 = s_acc[ni][2] * scale;
            float v11 = s_acc[ni][3] * scale;

            if (spec.has_bias) {
                if (q_row0 < q_limit) {
                    if (kc0 < kv_limit) v00 += load_half_f32(bias_base[q_row0 * spec.bias_seq_stride + kc0 * spec.bias_kv_stride]);
                    if (kc1 < kv_limit) v01 += load_half_f32(bias_base[q_row0 * spec.bias_seq_stride + kc1 * spec.bias_kv_stride]);
                }
                if (q_row1 < q_limit) {
                    if (kc0 < kv_limit) v10 += load_half_f32(bias_base[q_row1 * spec.bias_seq_stride + kc0 * spec.bias_kv_stride]);
                    if (kc1 < kv_limit) v11 += load_half_f32(bias_base[q_row1 * spec.bias_seq_stride + kc1 * spec.bias_kv_stride]);
                }
            }
            if (spec.mask_mode == 2U) {
                if (q_row0 < q_limit) {
                    if (kc0 < kv_limit) v00 += load_half_f32(add_mask_base[q_row0 * spec.mask_seq_stride + kc0 * spec.mask_kv_stride]);
                    if (kc1 < kv_limit) v01 += load_half_f32(add_mask_base[q_row0 * spec.mask_seq_stride + kc1 * spec.mask_kv_stride]);
                }
                if (q_row1 < q_limit) {
                    if (kc0 < kv_limit) v10 += load_half_f32(add_mask_base[q_row1 * spec.mask_seq_stride + kc0 * spec.mask_kv_stride]);
                    if (kc1 < kv_limit) v11 += load_half_f32(add_mask_base[q_row1 * spec.mask_seq_stride + kc1 * spec.mask_kv_stride]);
                }
            }

            bool ok00 = (q_row0 < q_limit) && (kc0 < kv_limit) && (!spec.causal || kc0 <= q_row0);
            bool ok01 = (q_row0 < q_limit) && (kc1 < kv_limit) && (!spec.causal || kc1 <= q_row0);
            bool ok10 = (q_row1 < q_limit) && (kc0 < kv_limit) && (!spec.causal || kc0 <= q_row1);
            bool ok11 = (q_row1 < q_limit) && (kc1 < kv_limit) && (!spec.causal || kc1 <= q_row1);
            if (bool_tile_state == 1) {
                if (ok00 && mask_base[q_row0 * spec.mask_seq_stride + kc0 * spec.mask_kv_stride] == 0U) ok00 = false;
                if (ok01 && mask_base[q_row0 * spec.mask_seq_stride + kc1 * spec.mask_kv_stride] == 0U) ok01 = false;
                if (ok10 && mask_base[q_row1 * spec.mask_seq_stride + kc0 * spec.mask_kv_stride] == 0U) ok10 = false;
                if (ok11 && mask_base[q_row1 * spec.mask_seq_stride + kc1 * spec.mask_kv_stride] == 0U) ok11 = false;
            }
            s_acc[ni][0] = ok00 ? v00 : -INFINITY;
            s_acc[ni][1] = ok01 ? v01 : -INFINITY;
            s_acc[ni][2] = ok10 ? v10 : -INFINITY;
            s_acc[ni][3] = ok11 ? v11 : -INFINITY;

            tile_m0 = fmaxf(tile_m0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            tile_m1 = fmaxf(tile_m1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }

        tile_m0 = fa2_row4_max(tile_m0);
        tile_m1 = fa2_row4_max(tile_m1);

        float new_m0 = fmaxf(row_m0, tile_m0);
        float new_m1 = fmaxf(row_m1, tile_m1);
        float alpha0 = (row_m0 == -INFINITY) ? 0.0f : exp2f((row_m0 - new_m0) * FA2_LOG2E);
        float alpha1 = (row_m1 == -INFINITY) ? 0.0f : exp2f((row_m1 - new_m1) * FA2_LOG2E);

        if (alpha0 != 1.0f || alpha1 != 1.0f) {
            #pragma unroll
            for (int di = 0; di < D_N8; ++di) {
                o_acc[di][0] *= alpha0;
                o_acc[di][1] *= alpha0;
                o_acc[di][2] *= alpha1;
                o_acc[di][3] *= alpha1;
            }
        }
        row_l0 *= alpha0;
        row_l1 *= alpha1;
        row_m0 = new_m0;
        row_m1 = new_m1;

        float sum_p0 = 0.0f, sum_p1 = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < BC_N8; ++ni) {
            float p00 = (s_acc[ni][0] == -INFINITY) ? 0.0f : exp2f((s_acc[ni][0] - new_m0) * FA2_LOG2E);
            float p01 = (s_acc[ni][1] == -INFINITY) ? 0.0f : exp2f((s_acc[ni][1] - new_m0) * FA2_LOG2E);
            float p10 = (s_acc[ni][2] == -INFINITY) ? 0.0f : exp2f((s_acc[ni][2] - new_m1) * FA2_LOG2E);
            float p11 = (s_acc[ni][3] == -INFINITY) ? 0.0f : exp2f((s_acc[ni][3] - new_m1) * FA2_LOG2E);
            s_acc[ni][0] = p00;
            s_acc[ni][1] = p01;
            s_acc[ni][2] = p10;
            s_acc[ni][3] = p11;
            sum_p0 += p00 + p01;
            sum_p1 += p10 + p11;
        }
        row_l0 += fa2_row4_sum(sum_p0);
        row_l1 += fa2_row4_sum(sum_p1);

        if (kv_aligned) fa2_cp_async_wait_all();
        __syncthreads();

        // 5. O += P @ V via native mma.sync.m16n8k16 — zero shuffles, P packs directly!
        #pragma unroll
        for (int ki = 0; ki < BC_N8; ki += 2) {
            uint32_t a0 = pack_h2(s_acc[ki][0], s_acc[ki][1]);
            uint32_t a1 = pack_h2(s_acc[ki][2], s_acc[ki][3]);
            uint32_t a2 = pack_h2(s_acc[ki + 1][0], s_acc[ki + 1][1]);
            uint32_t a3 = pack_h2(s_acc[ki + 1][2], s_acc[ki + 1][3]);

            uint32_t vr0 = static_cast<uint32_t>(ki * 8) + tid_g * 2U;
            uint32_t vr1 = vr0 + 1U;
            uint32_t vr2 = vr0 + 8U;
            uint32_t vr3 = vr0 + 9U;
            #pragma unroll
            for (int di = 0; di < D_N8; ++di) {
                uint32_t vc = static_cast<uint32_t>(di * 8) + gid;
                uint32_t b0 = static_cast<uint32_t>(sKV[vr0][fa2_swz_f16(vr0, vc)]) |
                              (static_cast<uint32_t>(sKV[vr1][fa2_swz_f16(vr1, vc)]) << 16);
                uint32_t b1 = static_cast<uint32_t>(sKV[vr2][fa2_swz_f16(vr2, vc)]) |
                              (static_cast<uint32_t>(sKV[vr3][fa2_swz_f16(vr3, vc)]) << 16);
                fa2_mma_m16n8k16_half<IS_BF16>(o_acc[di][0], o_acc[di][1], o_acc[di][2], o_acc[di][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
    float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
    if (q_row0 < spec.seq_len) {
        uint16_t* o_r0 = o_base + q_row0 * spec.q_seq_stride;
        #pragma unroll
        for (int di = 0; di < D_N8; ++di) {
            uint64_t d0 = static_cast<uint64_t>(di * 8) + static_cast<uint64_t>(tid_g * 2U);
            if (d0 + 1ULL < spec.head_dim) {
                o_r0[d0] = store_f32_half(o_acc[di][0] * inv_l0);
                o_r0[d0 + 1ULL] = store_f32_half(o_acc[di][1] * inv_l0);
            } else if (d0 < spec.head_dim) {
                o_r0[d0] = store_f32_half(o_acc[di][0] * inv_l0);
            }
        }
    }
    if (q_row1 < spec.seq_len) {
        uint16_t* o_r1 = o_base + q_row1 * spec.q_seq_stride;
        #pragma unroll
        for (int di = 0; di < D_N8; ++di) {
            uint64_t d0 = static_cast<uint64_t>(di * 8) + static_cast<uint64_t>(tid_g * 2U);
            if (d0 + 1ULL < spec.head_dim) {
                o_r1[d0] = store_f32_half(o_acc[di][2] * inv_l1);
                o_r1[d0 + 1ULL] = store_f32_half(o_acc[di][3] * inv_l1);
            } else if (d0 < spec.head_dim) {
                o_r1[d0] = store_f32_half(o_acc[di][2] * inv_l1);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void sdpa_fa2_d64_f32(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const uint8_t* __restrict__ mask, const float* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    float* __restrict__ out, SDPASpec spec
) {
    fa2_tf32_impl<64, 64>(q, k, v, mask, bias, q_lens, kv_lens, out, spec);
}

extern "C" __global__ __launch_bounds__(128, 2) void sdpa_fa2_d128_f32(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const uint8_t* __restrict__ mask, const float* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    float* __restrict__ out, SDPASpec spec
) {
    fa2_tf32_impl<128, 32>(q, k, v, mask, bias, q_lens, kv_lens, out, spec);
}

extern "C" __global__ __launch_bounds__(128, 2) void sdpa_fa2_d64_f16(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint8_t* __restrict__ mask, const uint16_t* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    uint16_t* __restrict__ out, SDPASpec spec
) {
    fa2_half_impl<false, 64, 64>(q, k, v, mask, bias, q_lens, kv_lens, out, spec);
}

extern "C" __global__ __launch_bounds__(128, 2) void sdpa_fa2_d128_f16(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint8_t* __restrict__ mask, const uint16_t* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    uint16_t* __restrict__ out, SDPASpec spec
) {
    fa2_half_impl<false, 128, 64>(q, k, v, mask, bias, q_lens, kv_lens, out, spec);
}

extern "C" __global__ __launch_bounds__(128, 1) void sdpa_fa2_d256_f16(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint8_t* __restrict__ mask, const uint16_t* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    uint16_t* __restrict__ out, SDPASpec spec
) {
    fa2_half_impl<false, 256, 32>(q, k, v, mask, bias, q_lens, kv_lens, out, spec);
}

extern "C" __global__ __launch_bounds__(128, 2) void sdpa_fa2_d64_bf16(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint8_t* __restrict__ mask, const uint16_t* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    uint16_t* __restrict__ out, SDPASpec spec
) {
    fa2_half_impl<true, 64, 64>(q, k, v, mask, bias, q_lens, kv_lens, out, spec);
}

extern "C" __global__ __launch_bounds__(128, 2) void sdpa_fa2_d128_bf16(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint8_t* __restrict__ mask, const uint16_t* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    uint16_t* __restrict__ out, SDPASpec spec
) {
    fa2_half_impl<true, 128, 64>(q, k, v, mask, bias, q_lens, kv_lens, out, spec);
}

extern "C" __global__ __launch_bounds__(128, 1) void sdpa_fa2_d256_bf16(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint8_t* __restrict__ mask, const uint16_t* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    uint16_t* __restrict__ out, SDPASpec spec
) {
    fa2_half_impl<true, 256, 32>(q, k, v, mask, bias, q_lens, kv_lens, out, spec);
}

// ============================================================================
// 3. GQA-Packed Split-KV Tensor-Core FlashAttention-2
//    Packs (q_pos, head_in_group) across G = num_heads / num_kv_heads into BR=64
//    tiles per KV head (eliminating Gx redundant KV DRAM reads and BM=64 padding
//    waste for small seqLen like speculative verification / DFlash2 drafting), and
//    splits kv_len across gridDim.x CTAs to saturate SMs (Stage-2 reuses
//    fused_sdpa_splitkv_reduce_{f32,f16,bf16}; num_splits==1 writes directly to out).
// ============================================================================

template <int BC>
__device__ __forceinline__ int fa2_gqa_bool_mask_tile_classify(
    const uint8_t* __restrict__ mask_base,
    uint64_t q_pos_lo, uint64_t q_pos_hi_excl,
    uint64_t kv_start, uint64_t kv_limit,
    uint64_t mask_seq_stride, uint64_t mask_kv_stride,
    uint32_t tid
) {
    int any_v = 0;
    int all_v = 1;
    uint64_t n_q = (q_pos_hi_excl > q_pos_lo) ? (q_pos_hi_excl - q_pos_lo) : 0ULL;
    uint64_t total = n_q * static_cast<uint64_t>(BC);
    if (mask_kv_stride == 1ULL) {
        for (uint64_t idx = static_cast<uint64_t>(tid) * 16ULL; idx < total; idx += 128ULL * 16ULL) {
            uint64_t qr = idx / static_cast<uint64_t>(BC);
            uint64_t kc = idx - qr * static_cast<uint64_t>(BC);
            uint64_t q_pos = q_pos_lo + qr;
            uint64_t k_pos = kv_start + kc;
            if (k_pos < kv_limit) {
                const uint8_t* p = mask_base + q_pos * mask_seq_stride + k_pos;
                if (k_pos + 16ULL <= kv_limit && (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL) {
                    uint4 v = *reinterpret_cast<const uint4*>(p);
                    if ((v.x | v.y | v.z | v.w) != 0U) any_v = 1;
                    if (!(fa2_u32_all_nonzero(v.x) && fa2_u32_all_nonzero(v.y) &&
                          fa2_u32_all_nonzero(v.z) && fa2_u32_all_nonzero(v.w))) {
                        all_v = 0;
                    }
                } else {
                    #pragma unroll
                    for (uint64_t j = 0ULL; j < 16ULL; ++j) {
                        if (k_pos + j < kv_limit) {
                            if (p[j] != 0U) any_v = 1;
                            else all_v = 0;
                        }
                    }
                }
            }
        }
    } else {
        for (uint64_t idx = static_cast<uint64_t>(tid); idx < total; idx += 128ULL) {
            uint64_t qr = idx / static_cast<uint64_t>(BC);
            uint64_t kc = idx - qr * static_cast<uint64_t>(BC);
            uint64_t q_pos = q_pos_lo + qr;
            uint64_t k_pos = kv_start + kc;
            if (k_pos < kv_limit) {
                if (mask_base[q_pos * mask_seq_stride + k_pos * mask_kv_stride] != 0U) any_v = 1;
                else all_v = 0;
            }
        }
    }
    if (__syncthreads_or(any_v) == 0) return 0;
    if (__syncthreads_and(all_v) != 0) return 2;
    return 1;
}

template <int D_PAD, int BC>
__device__ void fa2_gqa_splitkv_tf32_impl(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const uint8_t* __restrict__ mask,
    const float* __restrict__ bias,
    const int32_t* __restrict__ q_lens,
    const int32_t* __restrict__ kv_lens,
    float* __restrict__ part_out,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    float* __restrict__ out,
    uint32_t num_splits,
    SDPASpec spec
) {
    constexpr int BR = 64;
    constexpr int NTHREADS = 128;
    constexpr int D_N8 = D_PAD / 8;
    constexpr int BC_N8 = BC / 8;

    const uint32_t sp = blockIdx.x;
    const uint64_t group_idx = static_cast<uint64_t>(blockIdx.y);
    const uint64_t G = spec.num_heads / spec.num_kv_heads;
    const uint64_t m_eff_total = spec.seq_len * G;
    const uint64_t q_tiles = (m_eff_total + BR - 1ULL) / BR;

    const uint64_t q_tile = group_idx % q_tiles;
    const uint64_t tmp_g = group_idx / q_tiles;
    const uint64_t kv_h = tmp_g % spec.num_kv_heads;
    const uint64_t b = tmp_g / spec.num_kv_heads;
    const uint64_t r_start = q_tile * BR;

    const uint64_t q_limit = spec.has_seq_lens ? static_cast<uint64_t>(q_lens[b]) : spec.seq_len;
    const uint64_t kv_limit = spec.has_seq_lens ? static_cast<uint64_t>(kv_lens[b]) : spec.kv_len;
    const uint64_t m_eff_limit = q_limit * G;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint32_t warp_q0 = warp_id * 16U;

    uint64_t kv_eff_end = kv_limit;
    if (spec.causal) {
        if (q_limit == 0ULL) {
            kv_eff_end = 0ULL;
        } else {
            uint64_t r_hi = r_start + BR - 1ULL;
            if (r_hi >= m_eff_limit) r_hi = m_eff_limit - 1ULL;
            uint64_t max_q_end = (r_hi / G) + 1ULL;
            if (max_q_end < kv_eff_end) kv_eff_end = max_q_end;
        }
    }

    uint64_t tiles_total = (kv_limit + BC - 1ULL) / BC;
    uint64_t tiles_per_split = (tiles_total + num_splits - 1ULL) / num_splits;
    uint64_t kv_sp_start = static_cast<uint64_t>(sp) * tiles_per_split * BC;
    uint64_t kv_sp_end = kv_sp_start + tiles_per_split * BC;
    if (kv_sp_end > kv_eff_end) kv_sp_end = kv_eff_end;

    // Early exit if entire packed query tile is beyond q_limit or split range is empty.
    if (r_start >= m_eff_limit || kv_sp_start >= kv_sp_end) {
        if (num_splits == 1U) {
            for (uint32_t r = tid >> 5; r < BR; r += 4U) {
                uint64_t r_glob = r_start + r;
                if (r_glob < m_eff_total) {
                    uint64_t q_p = r_glob / G;
                    uint64_t h_p = kv_h * G + (r_glob % G);
                    float* o_row = out + b * spec.q_batch_stride + h_p * spec.q_head_stride + q_p * spec.q_seq_stride;
                    for (uint64_t d = lane; d < spec.head_dim; d += 32ULL) {
                        o_row[d] = 0.0f;
                    }
                }
            }
        } else {
            if (tid < BR) {
                uint64_t r_glob = r_start + tid;
                if (r_glob < m_eff_total) {
                    uint64_t q_p = r_glob / G;
                    uint64_t h_p = kv_h * G + (r_glob % G);
                    uint64_t row_id = (b * spec.num_heads + h_p) * spec.seq_len + q_p;
                    uint64_t p_idx = row_id * static_cast<uint64_t>(num_splits) + static_cast<uint64_t>(sp);
                    part_max[p_idx] = -INFINITY;
                    part_sum[p_idx] = 0.0f;
                }
            }
        }
        return;
    }

    const float* q_batch_base = q + b * spec.q_batch_stride;
    const float* k_base = k + b * spec.kv_batch_stride + kv_h * spec.kv_head_stride;
    const float* v_base = v + b * spec.kv_batch_stride + kv_h * spec.kv_head_stride;

    __shared__ float sQ[BR][D_PAD];
    __shared__ float sKV[BC][D_PAD];

    const bool kv_aligned = (spec.head_dim == D_PAD) &&
        ((reinterpret_cast<uintptr_t>(k_base) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(v_base) & 15ULL) == 0ULL) &&
        ((spec.kv_seq_stride & 3ULL) == 0ULL);

    // Load packed Q[BR, D_PAD] into XOR-swizzled sQ once per CTA.
    constexpr int Q_VEC4 = (BR * D_PAD) / 4;
    constexpr int D_VEC4 = D_PAD / 4;
    bool used_q_async = false;
    for (int idx = static_cast<int>(tid); idx < Q_VEC4; idx += NTHREADS) {
        uint32_t r = static_cast<uint32_t>(idx / D_VEC4);
        uint32_t c = static_cast<uint32_t>((idx - static_cast<int>(r) * D_VEC4) * 4);
        uint32_t sc = fa2_swz_f32(r, c);
        uint64_t r_glob = r_start + r;
        if (r_glob < m_eff_limit) {
            uint64_t q_p = r_glob / G;
            uint64_t h_p = kv_h * G + (r_glob % G);
            const float* qr = q_batch_base + h_p * spec.q_head_stride + q_p * spec.q_seq_stride;
            if (spec.head_dim == D_PAD && (reinterpret_cast<uintptr_t>(qr) & 15ULL) == 0ULL) {
                fa2_cp_async_16(&sQ[r][sc], qr + c);
                used_q_async = true;
            } else {
                float4 fv = make_float4(
                    (c + 0U < spec.head_dim) ? qr[c + 0U] : 0.0f,
                    (c + 1U < spec.head_dim) ? qr[c + 1U] : 0.0f,
                    (c + 2U < spec.head_dim) ? qr[c + 2U] : 0.0f,
                    (c + 3U < spec.head_dim) ? qr[c + 3U] : 0.0f
                );
                *reinterpret_cast<float4*>(&sQ[r][sc]) = fv;
            }
        } else {
            *reinterpret_cast<float4*>(&sQ[r][sc]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    if (__syncthreads_or(used_q_async)) {
        fa2_cp_async_commit();
        fa2_cp_async_wait_all();
    }
    __syncthreads();

    float o_acc[D_N8][4];
    #pragma unroll
    for (int di = 0; di < D_N8; ++di) {
        o_acc[di][0] = 0.0f;
        o_acc[di][1] = 0.0f;
        o_acc[di][2] = 0.0f;
        o_acc[di][3] = 0.0f;
    }
    float row_m0 = -INFINITY, row_m1 = -INFINITY;
    float row_l0 = 0.0f, row_l1 = 0.0f;

    const float scale = static_cast<float>(spec.scale);
    const uint64_t r0 = r_start + warp_q0 + gid;
    const uint64_t r1 = r0 + 8ULL;
    const bool valid0 = (r0 < m_eff_limit);
    const bool valid1 = (r1 < m_eff_limit);
    const uint64_t q_row0 = valid0 ? (r0 / G) : spec.seq_len;
    const uint64_t h0 = valid0 ? (kv_h * G + (r0 % G)) : 0ULL;
    const uint64_t q_row1 = valid1 ? (r1 / G) : spec.seq_len;
    const uint64_t h1 = valid1 ? (kv_h * G + (r1 % G)) : 0ULL;

    const uint8_t* mask_b = (spec.mask_mode == 1U) ? (mask + b * spec.mask_batch_stride) : nullptr;
    const uint8_t* mask_r0 = (spec.mask_mode == 1U && valid0) ? (mask_b + h0 * spec.mask_head_stride + q_row0 * spec.mask_seq_stride) : nullptr;
    const uint8_t* mask_r1 = (spec.mask_mode == 1U && valid1) ? (mask_b + h1 * spec.mask_head_stride + q_row1 * spec.mask_seq_stride) : nullptr;

    const float* add_mask_b = (spec.mask_mode == 2U) ? (reinterpret_cast<const float*>(mask) + b * spec.mask_batch_stride) : nullptr;
    const float* add_mask_r0 = (spec.mask_mode == 2U && valid0) ? (add_mask_b + h0 * spec.mask_head_stride + q_row0 * spec.mask_seq_stride) : nullptr;
    const float* add_mask_r1 = (spec.mask_mode == 2U && valid1) ? (add_mask_b + h1 * spec.mask_head_stride + q_row1 * spec.mask_seq_stride) : nullptr;

    const float* bias_b = spec.has_bias ? (bias + b * spec.bias_batch_stride) : nullptr;
    const float* bias_r0 = (spec.has_bias && valid0) ? (bias_b + h0 * spec.bias_head_stride + q_row0 * spec.bias_seq_stride) : nullptr;
    const float* bias_r1 = (spec.has_bias && valid1) ? (bias_b + h1 * spec.bias_head_stride + q_row1 * spec.bias_seq_stride) : nullptr;

    const uint64_t q_pos_lo = r_start / G;
    const uint64_t r_end_clamped = (r_start + BR < m_eff_limit) ? (r_start + BR) : m_eff_limit;
    const uint64_t q_pos_hi_excl = ((r_end_clamped - 1ULL) / G) + 1ULL;

    constexpr int KV_VEC4 = (BC * D_PAD) / 4;

    for (uint64_t kv_start = kv_sp_start; kv_start < kv_sp_end; kv_start += BC) {
        int bool_tile_state = 2;
        if (spec.mask_mode == 1U) {
            if (spec.mask_head_stride == 0ULL) {
                bool_tile_state = fa2_gqa_bool_mask_tile_classify<BC>(
                    mask_b, q_pos_lo, q_pos_hi_excl, kv_start, kv_sp_end,
                    spec.mask_seq_stride, spec.mask_kv_stride, tid);
                if (bool_tile_state == 0) continue;
            } else {
                bool_tile_state = 1;
            }
        }

        // 1. Load K[BC, D_PAD] into sKV.
        for (int idx = static_cast<int>(tid); idx < KV_VEC4; idx += NTHREADS) {
            uint32_t r = static_cast<uint32_t>(idx / D_VEC4);
            uint32_t c = static_cast<uint32_t>((idx - static_cast<int>(r) * D_VEC4) * 4);
            uint32_t sc = fa2_swz_f32(r, c);
            uint64_t k_pos = kv_start + r;
            if (k_pos < kv_sp_end) {
                if (kv_aligned) {
                    fa2_cp_async_16(&sKV[r][sc], k_base + k_pos * spec.kv_seq_stride + c);
                } else {
                    const float* kr = k_base + k_pos * spec.kv_seq_stride;
                    float4 fv = make_float4(
                        (c + 0U < spec.head_dim) ? kr[c + 0U] : 0.0f,
                        (c + 1U < spec.head_dim) ? kr[c + 1U] : 0.0f,
                        (c + 2U < spec.head_dim) ? kr[c + 2U] : 0.0f,
                        (c + 3U < spec.head_dim) ? kr[c + 3U] : 0.0f
                    );
                    *reinterpret_cast<float4*>(&sKV[r][sc]) = fv;
                }
            } else {
                *reinterpret_cast<float4*>(&sKV[r][sc]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (kv_aligned) {
            fa2_cp_async_commit();
            fa2_cp_async_wait_all();
        }
        __syncthreads();

        // 2. S[16, BC] = Q @ K^T via TF32 mma.sync.m16n8k8.
        float s_acc[BC_N8][4];
        #pragma unroll
        for (int ni = 0; ni < BC_N8; ++ni) {
            s_acc[ni][0] = 0.0f;
            s_acc[ni][1] = 0.0f;
            s_acc[ni][2] = 0.0f;
            s_acc[ni][3] = 0.0f;
        }
        const uint32_t qr0 = warp_q0 + gid;
        const uint32_t qr1 = qr0 + 8U;
        #pragma unroll
        for (int dk = 0; dk < D_PAD; dk += 8) {
            uint32_t c0 = static_cast<uint32_t>(dk) + tid_g;
            uint32_t c1 = c0 + 4U;
            uint32_t a0 = __float_as_uint(sQ[qr0][fa2_swz_f32(qr0, c0)]);
            uint32_t a1 = __float_as_uint(sQ[qr1][fa2_swz_f32(qr1, c0)]);
            uint32_t a2 = __float_as_uint(sQ[qr0][fa2_swz_f32(qr0, c1)]);
            uint32_t a3 = __float_as_uint(sQ[qr1][fa2_swz_f32(qr1, c1)]);
            #pragma unroll
            for (int ni = 0; ni < BC_N8; ++ni) {
                uint32_t kr = static_cast<uint32_t>(ni * 8) + gid;
                uint32_t b0 = __float_as_uint(sKV[kr][fa2_swz_f32(kr, c0)]);
                uint32_t b1 = __float_as_uint(sKV[kr][fa2_swz_f32(kr, c1)]);
                fa2_mma_m16n8k8_tf32(s_acc[ni][0], s_acc[ni][1], s_acc[ni][2], s_acc[ni][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();

        // 3. Load V[BC, D_PAD] into sKV while online softmax runs in registers.
        for (int idx = static_cast<int>(tid); idx < KV_VEC4; idx += NTHREADS) {
            uint32_t r = static_cast<uint32_t>(idx / D_VEC4);
            uint32_t c = static_cast<uint32_t>((idx - static_cast<int>(r) * D_VEC4) * 4);
            uint32_t sc = fa2_swz_f32(r, c);
            uint64_t k_pos = kv_start + r;
            if (k_pos < kv_sp_end) {
                if (kv_aligned) {
                    fa2_cp_async_16(&sKV[r][sc], v_base + k_pos * spec.kv_seq_stride + c);
                } else {
                    const float* vr = v_base + k_pos * spec.kv_seq_stride;
                    float4 fv = make_float4(
                        (c + 0U < spec.head_dim) ? vr[c + 0U] : 0.0f,
                        (c + 1U < spec.head_dim) ? vr[c + 1U] : 0.0f,
                        (c + 2U < spec.head_dim) ? vr[c + 2U] : 0.0f,
                        (c + 3U < spec.head_dim) ? vr[c + 3U] : 0.0f
                    );
                    *reinterpret_cast<float4*>(&sKV[r][sc]) = fv;
                }
            } else {
                *reinterpret_cast<float4*>(&sKV[r][sc]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (kv_aligned) fa2_cp_async_commit();

        // 4. Scale, mask/bias, online softmax.
        float tile_m0 = -INFINITY, tile_m1 = -INFINITY;
        #pragma unroll
        for (int ni = 0; ni < BC_N8; ++ni) {
            uint64_t kc0 = kv_start + static_cast<uint64_t>(ni * 8) + static_cast<uint64_t>(tid_g * 2U);
            uint64_t kc1 = kc0 + 1ULL;

            float v00 = s_acc[ni][0] * scale;
            float v01 = s_acc[ni][1] * scale;
            float v10 = s_acc[ni][2] * scale;
            float v11 = s_acc[ni][3] * scale;

            if (spec.has_bias) {
                if (valid0) {
                    if (kc0 < kv_sp_end) v00 += bias_r0[kc0 * spec.bias_kv_stride];
                    if (kc1 < kv_sp_end) v01 += bias_r0[kc1 * spec.bias_kv_stride];
                }
                if (valid1) {
                    if (kc0 < kv_sp_end) v10 += bias_r1[kc0 * spec.bias_kv_stride];
                    if (kc1 < kv_sp_end) v11 += bias_r1[kc1 * spec.bias_kv_stride];
                }
            }
            if (spec.mask_mode == 2U) {
                if (valid0) {
                    if (kc0 < kv_sp_end) v00 += add_mask_r0[kc0 * spec.mask_kv_stride];
                    if (kc1 < kv_sp_end) v01 += add_mask_r0[kc1 * spec.mask_kv_stride];
                }
                if (valid1) {
                    if (kc0 < kv_sp_end) v10 += add_mask_r1[kc0 * spec.mask_kv_stride];
                    if (kc1 < kv_sp_end) v11 += add_mask_r1[kc1 * spec.mask_kv_stride];
                }
            }

            bool ok00 = valid0 && (kc0 < kv_sp_end) && (!spec.causal || kc0 <= q_row0);
            bool ok01 = valid0 && (kc1 < kv_sp_end) && (!spec.causal || kc1 <= q_row0);
            bool ok10 = valid1 && (kc0 < kv_sp_end) && (!spec.causal || kc0 <= q_row1);
            bool ok11 = valid1 && (kc1 < kv_sp_end) && (!spec.causal || kc1 <= q_row1);
            if (bool_tile_state == 1) {
                if (ok00 && mask_r0[kc0 * spec.mask_kv_stride] == 0U) ok00 = false;
                if (ok01 && mask_r0[kc1 * spec.mask_kv_stride] == 0U) ok01 = false;
                if (ok10 && mask_r1[kc0 * spec.mask_kv_stride] == 0U) ok10 = false;
                if (ok11 && mask_r1[kc1 * spec.mask_kv_stride] == 0U) ok11 = false;
            }
            s_acc[ni][0] = ok00 ? v00 : -INFINITY;
            s_acc[ni][1] = ok01 ? v01 : -INFINITY;
            s_acc[ni][2] = ok10 ? v10 : -INFINITY;
            s_acc[ni][3] = ok11 ? v11 : -INFINITY;

            tile_m0 = fmaxf(tile_m0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            tile_m1 = fmaxf(tile_m1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }

        tile_m0 = fa2_row4_max(tile_m0);
        tile_m1 = fa2_row4_max(tile_m1);

        float new_m0 = fmaxf(row_m0, tile_m0);
        float new_m1 = fmaxf(row_m1, tile_m1);
        float alpha0 = (row_m0 == -INFINITY) ? 0.0f : exp2f((row_m0 - new_m0) * FA2_LOG2E);
        float alpha1 = (row_m1 == -INFINITY) ? 0.0f : exp2f((row_m1 - new_m1) * FA2_LOG2E);

        if (alpha0 != 1.0f || alpha1 != 1.0f) {
            #pragma unroll
            for (int di = 0; di < D_N8; ++di) {
                o_acc[di][0] *= alpha0;
                o_acc[di][1] *= alpha0;
                o_acc[di][2] *= alpha1;
                o_acc[di][3] *= alpha1;
            }
        }
        row_l0 *= alpha0;
        row_l1 *= alpha1;
        row_m0 = new_m0;
        row_m1 = new_m1;

        float sum_p0 = 0.0f, sum_p1 = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < BC_N8; ++ni) {
            float p00 = (s_acc[ni][0] == -INFINITY) ? 0.0f : exp2f((s_acc[ni][0] - new_m0) * FA2_LOG2E);
            float p01 = (s_acc[ni][1] == -INFINITY) ? 0.0f : exp2f((s_acc[ni][1] - new_m0) * FA2_LOG2E);
            float p10 = (s_acc[ni][2] == -INFINITY) ? 0.0f : exp2f((s_acc[ni][2] - new_m1) * FA2_LOG2E);
            float p11 = (s_acc[ni][3] == -INFINITY) ? 0.0f : exp2f((s_acc[ni][3] - new_m1) * FA2_LOG2E);
            s_acc[ni][0] = p00;
            s_acc[ni][1] = p01;
            s_acc[ni][2] = p10;
            s_acc[ni][3] = p11;
            sum_p0 += p00 + p01;
            sum_p1 += p10 + p11;
        }
        row_l0 += fa2_row4_sum(sum_p0);
        row_l1 += fa2_row4_sum(sum_p1);

        if (kv_aligned) fa2_cp_async_wait_all();
        __syncthreads();

        // 5. O += P @ V via TF32 mma.sync.m16n8k8.
        const int src0 = static_cast<int>((gid << 2) | (tid_g >> 1));
        const int src1 = src0 | 2;
        const bool pick_odd = (tid_g & 1U) != 0U;
        #pragma unroll
        for (int ni = 0; ni < BC_N8; ++ni) {
            float r0_lo0 = __shfl_sync(0xFFFFFFFFU, s_acc[ni][0], src0);
            float r0_lo1 = __shfl_sync(0xFFFFFFFFU, s_acc[ni][1], src0);
            float r0_hi0 = __shfl_sync(0xFFFFFFFFU, s_acc[ni][0], src1);
            float r0_hi1 = __shfl_sync(0xFFFFFFFFU, s_acc[ni][1], src1);
            float r1_lo0 = __shfl_sync(0xFFFFFFFFU, s_acc[ni][2], src0);
            float r1_lo1 = __shfl_sync(0xFFFFFFFFU, s_acc[ni][3], src0);
            float r1_hi0 = __shfl_sync(0xFFFFFFFFU, s_acc[ni][2], src1);
            float r1_hi1 = __shfl_sync(0xFFFFFFFFU, s_acc[ni][3], src1);

            uint32_t a0 = __float_as_uint(pick_odd ? r0_lo1 : r0_lo0);
            uint32_t a1 = __float_as_uint(pick_odd ? r1_lo1 : r1_lo0);
            uint32_t a2 = __float_as_uint(pick_odd ? r0_hi1 : r0_hi0);
            uint32_t a3 = __float_as_uint(pick_odd ? r1_hi1 : r1_hi0);

            uint32_t vr0 = static_cast<uint32_t>(ni * 8) + tid_g;
            uint32_t vr1 = vr0 + 4U;
            #pragma unroll
            for (int di = 0; di < D_N8; ++di) {
                uint32_t vc = static_cast<uint32_t>(di * 8) + gid;
                uint32_t b0 = __float_as_uint(sKV[vr0][fa2_swz_f32(vr0, vc)]);
                uint32_t b1 = __float_as_uint(sKV[vr1][fa2_swz_f32(vr1, vc)]);
                fa2_mma_m16n8k8_tf32(o_acc[di][0], o_acc[di][1], o_acc[di][2], o_acc[di][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // 6. Epilogue: direct normalized store when num_splits == 1, else unnormalized partial store for Stage 2.
    if (num_splits == 1U) {
        float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
        float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
        if (r0 < m_eff_total) {
            uint64_t q_p = r0 / G;
            uint64_t h_p = kv_h * G + (r0 % G);
            float* o_r0 = out + b * spec.q_batch_stride + h_p * spec.q_head_stride + q_p * spec.q_seq_stride;
            #pragma unroll
            for (int di = 0; di < D_N8; ++di) {
                uint64_t d0 = static_cast<uint64_t>(di * 8) + static_cast<uint64_t>(tid_g * 2U);
                if (d0 + 1ULL < spec.head_dim) {
                    o_r0[d0] = o_acc[di][0] * inv_l0;
                    o_r0[d0 + 1ULL] = o_acc[di][1] * inv_l0;
                } else if (d0 < spec.head_dim) {
                    o_r0[d0] = o_acc[di][0] * inv_l0;
                }
            }
        }
        if (r1 < m_eff_total) {
            uint64_t q_p = r1 / G;
            uint64_t h_p = kv_h * G + (r1 % G);
            float* o_r1 = out + b * spec.q_batch_stride + h_p * spec.q_head_stride + q_p * spec.q_seq_stride;
            #pragma unroll
            for (int di = 0; di < D_N8; ++di) {
                uint64_t d0 = static_cast<uint64_t>(di * 8) + static_cast<uint64_t>(tid_g * 2U);
                if (d0 + 1ULL < spec.head_dim) {
                    o_r1[d0] = o_acc[di][2] * inv_l1;
                    o_r1[d0 + 1ULL] = o_acc[di][3] * inv_l1;
                } else if (d0 < spec.head_dim) {
                    o_r1[d0] = o_acc[di][2] * inv_l1;
                }
            }
        }
    } else {
        if (r0 < m_eff_total) {
            uint64_t q_p = r0 / G;
            uint64_t h_p = kv_h * G + (r0 % G);
            uint64_t row_id = (b * spec.num_heads + h_p) * spec.seq_len + q_p;
            uint64_t p_idx = row_id * static_cast<uint64_t>(num_splits) + static_cast<uint64_t>(sp);
            if (tid_g == 0U) {
                part_max[p_idx] = row_m0;
                part_sum[p_idx] = row_l0;
            }
            if (row_m0 != -INFINITY) {
                float* po_r0 = part_out + p_idx * spec.head_dim;
                #pragma unroll
                for (int di = 0; di < D_N8; ++di) {
                    uint64_t d0 = static_cast<uint64_t>(di * 8) + static_cast<uint64_t>(tid_g * 2U);
                    if (d0 + 1ULL < spec.head_dim) {
                        po_r0[d0] = o_acc[di][0];
                        po_r0[d0 + 1ULL] = o_acc[di][1];
                    } else if (d0 < spec.head_dim) {
                        po_r0[d0] = o_acc[di][0];
                    }
                }
            }
        }
        if (r1 < m_eff_total) {
            uint64_t q_p = r1 / G;
            uint64_t h_p = kv_h * G + (r1 % G);
            uint64_t row_id = (b * spec.num_heads + h_p) * spec.seq_len + q_p;
            uint64_t p_idx = row_id * static_cast<uint64_t>(num_splits) + static_cast<uint64_t>(sp);
            if (tid_g == 0U) {
                part_max[p_idx] = row_m1;
                part_sum[p_idx] = row_l1;
            }
            if (row_m1 != -INFINITY) {
                float* po_r1 = part_out + p_idx * spec.head_dim;
                #pragma unroll
                for (int di = 0; di < D_N8; ++di) {
                    uint64_t d0 = static_cast<uint64_t>(di * 8) + static_cast<uint64_t>(tid_g * 2U);
                    if (d0 + 1ULL < spec.head_dim) {
                        po_r1[d0] = o_acc[di][2];
                        po_r1[d0 + 1ULL] = o_acc[di][3];
                    } else if (d0 < spec.head_dim) {
                        po_r1[d0] = o_acc[di][2];
                    }
                }
            }
        }
    }
}

template <bool IS_BF16, int D_PAD, int BC>
__device__ void fa2_gqa_splitkv_half_impl(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint8_t* __restrict__ mask,
    const uint16_t* __restrict__ bias,
    const int32_t* __restrict__ q_lens,
    const int32_t* __restrict__ kv_lens,
    float* __restrict__ part_out,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    uint16_t* __restrict__ out,
    uint32_t num_splits,
    SDPASpec spec
) {
    constexpr int BR = 64;
    constexpr int NTHREADS = 128;
    constexpr int D_N8 = D_PAD / 8;
    constexpr int BC_N8 = BC / 8;

    const uint32_t sp = blockIdx.x;
    const uint64_t group_idx = static_cast<uint64_t>(blockIdx.y);
    const uint64_t G = spec.num_heads / spec.num_kv_heads;
    const uint64_t m_eff_total = spec.seq_len * G;
    const uint64_t q_tiles = (m_eff_total + BR - 1ULL) / BR;

    const uint64_t q_tile = group_idx % q_tiles;
    const uint64_t tmp_g = group_idx / q_tiles;
    const uint64_t kv_h = tmp_g % spec.num_kv_heads;
    const uint64_t b = tmp_g / spec.num_kv_heads;
    const uint64_t r_start = q_tile * BR;

    const uint64_t q_limit = spec.has_seq_lens ? static_cast<uint64_t>(q_lens[b]) : spec.seq_len;
    const uint64_t kv_limit = spec.has_seq_lens ? static_cast<uint64_t>(kv_lens[b]) : spec.kv_len;
    const uint64_t m_eff_limit = q_limit * G;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31U;
    const uint32_t gid = lane >> 2;
    const uint32_t tid_g = lane & 3U;
    const uint32_t warp_q0 = warp_id * 16U;

    uint64_t kv_eff_end = kv_limit;
    if (spec.causal) {
        if (q_limit == 0ULL) {
            kv_eff_end = 0ULL;
        } else {
            uint64_t r_hi = r_start + BR - 1ULL;
            if (r_hi >= m_eff_limit) r_hi = m_eff_limit - 1ULL;
            uint64_t max_q_end = (r_hi / G) + 1ULL;
            if (max_q_end < kv_eff_end) kv_eff_end = max_q_end;
        }
    }

    uint64_t tiles_total = (kv_limit + BC - 1ULL) / BC;
    uint64_t tiles_per_split = (tiles_total + num_splits - 1ULL) / num_splits;
    uint64_t kv_sp_start = static_cast<uint64_t>(sp) * tiles_per_split * BC;
    uint64_t kv_sp_end = kv_sp_start + tiles_per_split * BC;
    if (kv_sp_end > kv_eff_end) kv_sp_end = kv_eff_end;

    if (r_start >= m_eff_limit || kv_sp_start >= kv_sp_end) {
        if (num_splits == 1U) {
            for (uint32_t r = tid >> 5; r < BR; r += 4U) {
                uint64_t r_glob = r_start + r;
                if (r_glob < m_eff_total) {
                    uint64_t q_p = r_glob / G;
                    uint64_t h_p = kv_h * G + (r_glob % G);
                    uint16_t* o_row = out + b * spec.q_batch_stride + h_p * spec.q_head_stride + q_p * spec.q_seq_stride;
                    for (uint64_t d = lane; d < spec.head_dim; d += 32ULL) {
                        o_row[d] = 0U;
                    }
                }
            }
        } else {
            if (tid < BR) {
                uint64_t r_glob = r_start + tid;
                if (r_glob < m_eff_total) {
                    uint64_t q_p = r_glob / G;
                    uint64_t h_p = kv_h * G + (r_glob % G);
                    uint64_t row_id = (b * spec.num_heads + h_p) * spec.seq_len + q_p;
                    uint64_t p_idx = row_id * static_cast<uint64_t>(num_splits) + static_cast<uint64_t>(sp);
                    part_max[p_idx] = -INFINITY;
                    part_sum[p_idx] = 0.0f;
                }
            }
        }
        return;
    }

    const uint16_t* q_batch_base = q + b * spec.q_batch_stride;
    const uint16_t* k_base = k + b * spec.kv_batch_stride + kv_h * spec.kv_head_stride;
    const uint16_t* v_base = v + b * spec.kv_batch_stride + kv_h * spec.kv_head_stride;

    __shared__ uint16_t sQ[BR][D_PAD];
    __shared__ uint16_t sKV[BC][D_PAD];

    const bool kv_aligned = (spec.head_dim == D_PAD) &&
        ((reinterpret_cast<uintptr_t>(k_base) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(v_base) & 15ULL) == 0ULL) &&
        ((spec.kv_seq_stride & 7ULL) == 0ULL);

    constexpr int Q_VEC8 = (BR * D_PAD) / 8;
    constexpr int D_VEC8 = D_PAD / 8;
    bool used_q_async = false;
    for (int idx = static_cast<int>(tid); idx < Q_VEC8; idx += NTHREADS) {
        uint32_t r = static_cast<uint32_t>(idx / D_VEC8);
        uint32_t c = static_cast<uint32_t>((idx - static_cast<int>(r) * D_VEC8) * 8);
        uint32_t sc = fa2_swz_f16(r, c);
        uint64_t r_glob = r_start + r;
        if (r_glob < m_eff_limit) {
            uint64_t q_p = r_glob / G;
            uint64_t h_p = kv_h * G + (r_glob % G);
            const uint16_t* qr = q_batch_base + h_p * spec.q_head_stride + q_p * spec.q_seq_stride;
            if (spec.head_dim == D_PAD && (reinterpret_cast<uintptr_t>(qr) & 15ULL) == 0ULL) {
                fa2_cp_async_16(&sQ[r][sc], qr + c);
                used_q_async = true;
            } else {
                #pragma unroll
                for (uint32_t j = 0U; j < 8U; ++j) {
                    sQ[r][sc + j] = (c + j < spec.head_dim) ? qr[c + j] : 0U;
                }
            }
        } else {
            *reinterpret_cast<uint4*>(&sQ[r][sc]) = make_uint4(0U, 0U, 0U, 0U);
        }
    }
    if (__syncthreads_or(used_q_async)) {
        fa2_cp_async_commit();
        fa2_cp_async_wait_all();
    }
    __syncthreads();

    float o_acc[D_N8][4];
    #pragma unroll
    for (int di = 0; di < D_N8; ++di) {
        o_acc[di][0] = 0.0f;
        o_acc[di][1] = 0.0f;
        o_acc[di][2] = 0.0f;
        o_acc[di][3] = 0.0f;
    }
    float row_m0 = -INFINITY, row_m1 = -INFINITY;
    float row_l0 = 0.0f, row_l1 = 0.0f;

    const float scale = static_cast<float>(spec.scale);
    const uint64_t r0 = r_start + warp_q0 + gid;
    const uint64_t r1 = r0 + 8ULL;
    const bool valid0 = (r0 < m_eff_limit);
    const bool valid1 = (r1 < m_eff_limit);
    const uint64_t q_row0 = valid0 ? (r0 / G) : spec.seq_len;
    const uint64_t h0 = valid0 ? (kv_h * G + (r0 % G)) : 0ULL;
    const uint64_t q_row1 = valid1 ? (r1 / G) : spec.seq_len;
    const uint64_t h1 = valid1 ? (kv_h * G + (r1 % G)) : 0ULL;

    const uint8_t* mask_b = (spec.mask_mode == 1U) ? (mask + b * spec.mask_batch_stride) : nullptr;
    const uint8_t* mask_r0 = (spec.mask_mode == 1U && valid0) ? (mask_b + h0 * spec.mask_head_stride + q_row0 * spec.mask_seq_stride) : nullptr;
    const uint8_t* mask_r1 = (spec.mask_mode == 1U && valid1) ? (mask_b + h1 * spec.mask_head_stride + q_row1 * spec.mask_seq_stride) : nullptr;

    const uint64_t q_pos_lo = r_start / G;
    const uint64_t r_end_clamped = (r_start + BR < m_eff_limit) ? (r_start + BR) : m_eff_limit;
    const uint64_t q_pos_hi_excl = ((r_end_clamped - 1ULL) / G) + 1ULL;

    constexpr int KV_VEC8 = (BC * D_PAD) / 8;

    auto load_half_f32 = [](uint16_t hval) -> float {
        return IS_BF16 ? fa2_bf16_to_f32(hval) : fa2_f16_to_f32(hval);
    };
    auto store_f32_half = [](float fv) -> uint16_t {
        return IS_BF16 ? fa2_f32_to_bf16(fv) : fa2_f32_to_f16(fv);
    };
    auto pack_h2 = [](float a, float b) -> uint32_t {
        return IS_BF16 ? fa2_pack_bf16x2(a, b) : fa2_pack_f16x2(a, b);
    };

    for (uint64_t kv_start = kv_sp_start; kv_start < kv_sp_end; kv_start += BC) {
        int bool_tile_state = 2;
        if (spec.mask_mode == 1U) {
            if (spec.mask_head_stride == 0ULL) {
                bool_tile_state = fa2_gqa_bool_mask_tile_classify<BC>(
                    mask_b, q_pos_lo, q_pos_hi_excl, kv_start, kv_sp_end,
                    spec.mask_seq_stride, spec.mask_kv_stride, tid);
                if (bool_tile_state == 0) continue;
            } else {
                bool_tile_state = 1;
            }
        }

        // 1. Load K[BC, D_PAD] into sKV.
        for (int idx = static_cast<int>(tid); idx < KV_VEC8; idx += NTHREADS) {
            uint32_t r = static_cast<uint32_t>(idx / D_VEC8);
            uint32_t c = static_cast<uint32_t>((idx - static_cast<int>(r) * D_VEC8) * 8);
            uint32_t sc = fa2_swz_f16(r, c);
            uint64_t k_pos = kv_start + r;
            if (k_pos < kv_sp_end) {
                if (kv_aligned) {
                    fa2_cp_async_16(&sKV[r][sc], k_base + k_pos * spec.kv_seq_stride + c);
                } else {
                    const uint16_t* kr = k_base + k_pos * spec.kv_seq_stride;
                    #pragma unroll
                    for (uint32_t j = 0U; j < 8U; ++j) {
                        sKV[r][sc + j] = (c + j < spec.head_dim) ? kr[c + j] : 0U;
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&sKV[r][sc]) = make_uint4(0U, 0U, 0U, 0U);
            }
        }
        if (kv_aligned) {
            fa2_cp_async_commit();
            fa2_cp_async_wait_all();
        }
        __syncthreads();

        // 2. S[16, BC] = Q @ K^T via native mma.sync.m16n8k16.
        float s_acc[BC_N8][4];
        #pragma unroll
        for (int ni = 0; ni < BC_N8; ++ni) {
            s_acc[ni][0] = 0.0f;
            s_acc[ni][1] = 0.0f;
            s_acc[ni][2] = 0.0f;
            s_acc[ni][3] = 0.0f;
        }
        const uint32_t qr0 = warp_q0 + gid;
        const uint32_t qr1 = qr0 + 8U;
        #pragma unroll
        for (int dk = 0; dk < D_PAD; dk += 16) {
            uint32_t c0 = static_cast<uint32_t>(dk) + tid_g * 2U;
            uint32_t c1 = c0 + 8U;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[qr0][fa2_swz_f16(qr0, c0)]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[qr1][fa2_swz_f16(qr1, c0)]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[qr0][fa2_swz_f16(qr0, c1)]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[qr1][fa2_swz_f16(qr1, c1)]);
            #pragma unroll
            for (int ni = 0; ni < BC_N8; ++ni) {
                uint32_t kr = static_cast<uint32_t>(ni * 8) + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sKV[kr][fa2_swz_f16(kr, c0)]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sKV[kr][fa2_swz_f16(kr, c1)]);
                fa2_mma_m16n8k16_half<IS_BF16>(s_acc[ni][0], s_acc[ni][1], s_acc[ni][2], s_acc[ni][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();

        // 3. Load V[BC, D_PAD] into sKV while softmax runs in registers.
        for (int idx = static_cast<int>(tid); idx < KV_VEC8; idx += NTHREADS) {
            uint32_t r = static_cast<uint32_t>(idx / D_VEC8);
            uint32_t c = static_cast<uint32_t>((idx - static_cast<int>(r) * D_VEC8) * 8);
            uint32_t sc = fa2_swz_f16(r, c);
            uint64_t k_pos = kv_start + r;
            if (k_pos < kv_sp_end) {
                if (kv_aligned) {
                    fa2_cp_async_16(&sKV[r][sc], v_base + k_pos * spec.kv_seq_stride + c);
                } else {
                    const uint16_t* vr = v_base + k_pos * spec.kv_seq_stride;
                    #pragma unroll
                    for (uint32_t j = 0U; j < 8U; ++j) {
                        sKV[r][sc + j] = (c + j < spec.head_dim) ? vr[c + j] : 0U;
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&sKV[r][sc]) = make_uint4(0U, 0U, 0U, 0U);
            }
        }
        if (kv_aligned) fa2_cp_async_commit();

        // 4. Online softmax in registers.
        float tile_m0 = -INFINITY, tile_m1 = -INFINITY;
        #pragma unroll
        for (int ni = 0; ni < BC_N8; ++ni) {
            uint64_t kc0 = kv_start + static_cast<uint64_t>(ni * 8) + static_cast<uint64_t>(tid_g * 2U);
            uint64_t kc1 = kc0 + 1ULL;

            float v00 = s_acc[ni][0] * scale;
            float v01 = s_acc[ni][1] * scale;
            float v10 = s_acc[ni][2] * scale;
            float v11 = s_acc[ni][3] * scale;

            if (spec.has_bias) {
                const uint16_t* bias_b = bias + b * spec.bias_batch_stride;
                if (valid0) {
                    const uint16_t* br0 = bias_b + h0 * spec.bias_head_stride + q_row0 * spec.bias_seq_stride;
                    if (kc0 < kv_sp_end) v00 += load_half_f32(br0[kc0 * spec.bias_kv_stride]);
                    if (kc1 < kv_sp_end) v01 += load_half_f32(br0[kc1 * spec.bias_kv_stride]);
                }
                if (valid1) {
                    const uint16_t* br1 = bias_b + h1 * spec.bias_head_stride + q_row1 * spec.bias_seq_stride;
                    if (kc0 < kv_sp_end) v10 += load_half_f32(br1[kc0 * spec.bias_kv_stride]);
                    if (kc1 < kv_sp_end) v11 += load_half_f32(br1[kc1 * spec.bias_kv_stride]);
                }
            }
            if (spec.mask_mode == 2U) {
                const uint16_t* am_b = reinterpret_cast<const uint16_t*>(mask) + b * spec.mask_batch_stride;
                if (valid0) {
                    const uint16_t* am0 = am_b + h0 * spec.mask_head_stride + q_row0 * spec.mask_seq_stride;
                    if (kc0 < kv_sp_end) v00 += load_half_f32(am0[kc0 * spec.mask_kv_stride]);
                    if (kc1 < kv_sp_end) v01 += load_half_f32(am0[kc1 * spec.mask_kv_stride]);
                }
                if (valid1) {
                    const uint16_t* am1 = am_b + h1 * spec.mask_head_stride + q_row1 * spec.mask_seq_stride;
                    if (kc0 < kv_sp_end) v10 += load_half_f32(am1[kc0 * spec.mask_kv_stride]);
                    if (kc1 < kv_sp_end) v11 += load_half_f32(am1[kc1 * spec.mask_kv_stride]);
                }
            }

            bool ok00 = valid0 && (kc0 < kv_sp_end) && (!spec.causal || kc0 <= q_row0);
            bool ok01 = valid0 && (kc1 < kv_sp_end) && (!spec.causal || kc1 <= q_row0);
            bool ok10 = valid1 && (kc0 < kv_sp_end) && (!spec.causal || kc0 <= q_row1);
            bool ok11 = valid1 && (kc1 < kv_sp_end) && (!spec.causal || kc1 <= q_row1);
            if (bool_tile_state == 1) {
                if (ok00 && mask_r0[kc0 * spec.mask_kv_stride] == 0U) ok00 = false;
                if (ok01 && mask_r0[kc1 * spec.mask_kv_stride] == 0U) ok01 = false;
                if (ok10 && mask_r1[kc0 * spec.mask_kv_stride] == 0U) ok10 = false;
                if (ok11 && mask_r1[kc1 * spec.mask_kv_stride] == 0U) ok11 = false;
            }
            s_acc[ni][0] = ok00 ? v00 : -INFINITY;
            s_acc[ni][1] = ok01 ? v01 : -INFINITY;
            s_acc[ni][2] = ok10 ? v10 : -INFINITY;
            s_acc[ni][3] = ok11 ? v11 : -INFINITY;

            tile_m0 = fmaxf(tile_m0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            tile_m1 = fmaxf(tile_m1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }

        tile_m0 = fa2_row4_max(tile_m0);
        tile_m1 = fa2_row4_max(tile_m1);

        float new_m0 = fmaxf(row_m0, tile_m0);
        float new_m1 = fmaxf(row_m1, tile_m1);
        float alpha0 = (row_m0 == -INFINITY) ? 0.0f : exp2f((row_m0 - new_m0) * FA2_LOG2E);
        float alpha1 = (row_m1 == -INFINITY) ? 0.0f : exp2f((row_m1 - new_m1) * FA2_LOG2E);

        if (alpha0 != 1.0f || alpha1 != 1.0f) {
            #pragma unroll
            for (int di = 0; di < D_N8; ++di) {
                o_acc[di][0] *= alpha0;
                o_acc[di][1] *= alpha0;
                o_acc[di][2] *= alpha1;
                o_acc[di][3] *= alpha1;
            }
        }
        row_l0 *= alpha0;
        row_l1 *= alpha1;
        row_m0 = new_m0;
        row_m1 = new_m1;

        float sum_p0 = 0.0f, sum_p1 = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < BC_N8; ++ni) {
            float p00 = (s_acc[ni][0] == -INFINITY) ? 0.0f : exp2f((s_acc[ni][0] - new_m0) * FA2_LOG2E);
            float p01 = (s_acc[ni][1] == -INFINITY) ? 0.0f : exp2f((s_acc[ni][1] - new_m0) * FA2_LOG2E);
            float p10 = (s_acc[ni][2] == -INFINITY) ? 0.0f : exp2f((s_acc[ni][2] - new_m1) * FA2_LOG2E);
            float p11 = (s_acc[ni][3] == -INFINITY) ? 0.0f : exp2f((s_acc[ni][3] - new_m1) * FA2_LOG2E);
            s_acc[ni][0] = p00;
            s_acc[ni][1] = p01;
            s_acc[ni][2] = p10;
            s_acc[ni][3] = p11;
            sum_p0 += p00 + p01;
            sum_p1 += p10 + p11;
        }
        row_l0 += fa2_row4_sum(sum_p0);
        row_l1 += fa2_row4_sum(sum_p1);

        if (kv_aligned) fa2_cp_async_wait_all();
        __syncthreads();

        // 5. O += P @ V via native mma.sync.m16n8k16.
        #pragma unroll
        for (int ki = 0; ki < BC_N8; ki += 2) {
            uint32_t a0 = pack_h2(s_acc[ki][0], s_acc[ki][1]);
            uint32_t a1 = pack_h2(s_acc[ki][2], s_acc[ki][3]);
            uint32_t a2 = pack_h2(s_acc[ki + 1][0], s_acc[ki + 1][1]);
            uint32_t a3 = pack_h2(s_acc[ki + 1][2], s_acc[ki + 1][3]);

            uint32_t vr0 = static_cast<uint32_t>(ki * 8) + tid_g * 2U;
            uint32_t vr1 = vr0 + 1U;
            uint32_t vr2 = vr0 + 8U;
            uint32_t vr3 = vr0 + 9U;
            #pragma unroll
            for (int di = 0; di < D_N8; ++di) {
                uint32_t vc = static_cast<uint32_t>(di * 8) + gid;
                uint32_t b0 = static_cast<uint32_t>(sKV[vr0][fa2_swz_f16(vr0, vc)]) |
                              (static_cast<uint32_t>(sKV[vr1][fa2_swz_f16(vr1, vc)]) << 16);
                uint32_t b1 = static_cast<uint32_t>(sKV[vr2][fa2_swz_f16(vr2, vc)]) |
                              (static_cast<uint32_t>(sKV[vr3][fa2_swz_f16(vr3, vc)]) << 16);
                fa2_mma_m16n8k16_half<IS_BF16>(o_acc[di][0], o_acc[di][1], o_acc[di][2], o_acc[di][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    if (num_splits == 1U) {
        float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
        float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
        if (r0 < m_eff_total) {
            uint64_t q_p = r0 / G;
            uint64_t h_p = kv_h * G + (r0 % G);
            uint16_t* o_r0 = out + b * spec.q_batch_stride + h_p * spec.q_head_stride + q_p * spec.q_seq_stride;
            #pragma unroll
            for (int di = 0; di < D_N8; ++di) {
                uint64_t d0 = static_cast<uint64_t>(di * 8) + static_cast<uint64_t>(tid_g * 2U);
                if (d0 + 1ULL < spec.head_dim) {
                    o_r0[d0] = store_f32_half(o_acc[di][0] * inv_l0);
                    o_r0[d0 + 1ULL] = store_f32_half(o_acc[di][1] * inv_l0);
                } else if (d0 < spec.head_dim) {
                    o_r0[d0] = store_f32_half(o_acc[di][0] * inv_l0);
                }
            }
        }
        if (r1 < m_eff_total) {
            uint64_t q_p = r1 / G;
            uint64_t h_p = kv_h * G + (r1 % G);
            uint16_t* o_r1 = out + b * spec.q_batch_stride + h_p * spec.q_head_stride + q_p * spec.q_seq_stride;
            #pragma unroll
            for (int di = 0; di < D_N8; ++di) {
                uint64_t d0 = static_cast<uint64_t>(di * 8) + static_cast<uint64_t>(tid_g * 2U);
                if (d0 + 1ULL < spec.head_dim) {
                    o_r1[d0] = store_f32_half(o_acc[di][2] * inv_l1);
                    o_r1[d0 + 1ULL] = store_f32_half(o_acc[di][3] * inv_l1);
                } else if (d0 < spec.head_dim) {
                    o_r1[d0] = store_f32_half(o_acc[di][2] * inv_l1);
                }
            }
        }
    } else {
        if (r0 < m_eff_total) {
            uint64_t q_p = r0 / G;
            uint64_t h_p = kv_h * G + (r0 % G);
            uint64_t row_id = (b * spec.num_heads + h_p) * spec.seq_len + q_p;
            uint64_t p_idx = row_id * static_cast<uint64_t>(num_splits) + static_cast<uint64_t>(sp);
            if (tid_g == 0U) {
                part_max[p_idx] = row_m0;
                part_sum[p_idx] = row_l0;
            }
            if (row_m0 != -INFINITY) {
                float* po_r0 = part_out + p_idx * spec.head_dim;
                #pragma unroll
                for (int di = 0; di < D_N8; ++di) {
                    uint64_t d0 = static_cast<uint64_t>(di * 8) + static_cast<uint64_t>(tid_g * 2U);
                    if (d0 + 1ULL < spec.head_dim) {
                        po_r0[d0] = o_acc[di][0];
                        po_r0[d0 + 1ULL] = o_acc[di][1];
                    } else if (d0 < spec.head_dim) {
                        po_r0[d0] = o_acc[di][0];
                    }
                }
            }
        }
        if (r1 < m_eff_total) {
            uint64_t q_p = r1 / G;
            uint64_t h_p = kv_h * G + (r1 % G);
            uint64_t row_id = (b * spec.num_heads + h_p) * spec.seq_len + q_p;
            uint64_t p_idx = row_id * static_cast<uint64_t>(num_splits) + static_cast<uint64_t>(sp);
            if (tid_g == 0U) {
                part_max[p_idx] = row_m1;
                part_sum[p_idx] = row_l1;
            }
            if (row_m1 != -INFINITY) {
                float* po_r1 = part_out + p_idx * spec.head_dim;
                #pragma unroll
                for (int di = 0; di < D_N8; ++di) {
                    uint64_t d0 = static_cast<uint64_t>(di * 8) + static_cast<uint64_t>(tid_g * 2U);
                    if (d0 + 1ULL < spec.head_dim) {
                        po_r1[d0] = o_acc[di][2];
                        po_r1[d0 + 1ULL] = o_acc[di][3];
                    } else if (d0 < spec.head_dim) {
                        po_r1[d0] = o_acc[di][2];
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void sdpa_fa2_gqa_splitkv_d64_f32(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const uint8_t* __restrict__ mask, const float* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    float* __restrict__ part_out, float* __restrict__ part_max, float* __restrict__ part_sum,
    float* __restrict__ out, uint32_t num_splits, SDPASpec spec
) {
    fa2_gqa_splitkv_tf32_impl<64, 64>(q, k, v, mask, bias, q_lens, kv_lens, part_out, part_max, part_sum, out, num_splits, spec);
}

extern "C" __global__ __launch_bounds__(128, 2) void sdpa_fa2_gqa_splitkv_d128_f32(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const uint8_t* __restrict__ mask, const float* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    float* __restrict__ part_out, float* __restrict__ part_max, float* __restrict__ part_sum,
    float* __restrict__ out, uint32_t num_splits, SDPASpec spec
) {
    fa2_gqa_splitkv_tf32_impl<128, 32>(q, k, v, mask, bias, q_lens, kv_lens, part_out, part_max, part_sum, out, num_splits, spec);
}

extern "C" __global__ __launch_bounds__(128, 2) void sdpa_fa2_gqa_splitkv_d64_f16(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint8_t* __restrict__ mask, const uint16_t* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    float* __restrict__ part_out, float* __restrict__ part_max, float* __restrict__ part_sum,
    uint16_t* __restrict__ out, uint32_t num_splits, SDPASpec spec
) {
    fa2_gqa_splitkv_half_impl<false, 64, 64>(q, k, v, mask, bias, q_lens, kv_lens, part_out, part_max, part_sum, out, num_splits, spec);
}

extern "C" __global__ __launch_bounds__(128, 2) void sdpa_fa2_gqa_splitkv_d128_f16(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint8_t* __restrict__ mask, const uint16_t* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    float* __restrict__ part_out, float* __restrict__ part_max, float* __restrict__ part_sum,
    uint16_t* __restrict__ out, uint32_t num_splits, SDPASpec spec
) {
    fa2_gqa_splitkv_half_impl<false, 128, 64>(q, k, v, mask, bias, q_lens, kv_lens, part_out, part_max, part_sum, out, num_splits, spec);
}

extern "C" __global__ __launch_bounds__(128, 2) void sdpa_fa2_gqa_splitkv_d128_bc32_f16(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint8_t* __restrict__ mask, const uint16_t* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    float* __restrict__ part_out, float* __restrict__ part_max, float* __restrict__ part_sum,
    uint16_t* __restrict__ out, uint32_t num_splits, SDPASpec spec
) {
    fa2_gqa_splitkv_half_impl<false, 128, 32>(q, k, v, mask, bias, q_lens, kv_lens, part_out, part_max, part_sum, out, num_splits, spec);
}

extern "C" __global__ __launch_bounds__(128, 1) void sdpa_fa2_gqa_splitkv_d256_f16(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint8_t* __restrict__ mask, const uint16_t* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    float* __restrict__ part_out, float* __restrict__ part_max, float* __restrict__ part_sum,
    uint16_t* __restrict__ out, uint32_t num_splits, SDPASpec spec
) {
    fa2_gqa_splitkv_half_impl<false, 256, 32>(q, k, v, mask, bias, q_lens, kv_lens, part_out, part_max, part_sum, out, num_splits, spec);
}

extern "C" __global__ __launch_bounds__(128, 2) void sdpa_fa2_gqa_splitkv_d64_bf16(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint8_t* __restrict__ mask, const uint16_t* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    float* __restrict__ part_out, float* __restrict__ part_max, float* __restrict__ part_sum,
    uint16_t* __restrict__ out, uint32_t num_splits, SDPASpec spec
) {
    fa2_gqa_splitkv_half_impl<true, 64, 64>(q, k, v, mask, bias, q_lens, kv_lens, part_out, part_max, part_sum, out, num_splits, spec);
}

extern "C" __global__ __launch_bounds__(128, 2) void sdpa_fa2_gqa_splitkv_d128_bf16(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint8_t* __restrict__ mask, const uint16_t* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    float* __restrict__ part_out, float* __restrict__ part_max, float* __restrict__ part_sum,
    uint16_t* __restrict__ out, uint32_t num_splits, SDPASpec spec
) {
    fa2_gqa_splitkv_half_impl<true, 128, 64>(q, k, v, mask, bias, q_lens, kv_lens, part_out, part_max, part_sum, out, num_splits, spec);
}

extern "C" __global__ __launch_bounds__(128, 2) void sdpa_fa2_gqa_splitkv_d128_bc32_bf16(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint8_t* __restrict__ mask, const uint16_t* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    float* __restrict__ part_out, float* __restrict__ part_max, float* __restrict__ part_sum,
    uint16_t* __restrict__ out, uint32_t num_splits, SDPASpec spec
) {
    fa2_gqa_splitkv_half_impl<true, 128, 32>(q, k, v, mask, bias, q_lens, kv_lens, part_out, part_max, part_sum, out, num_splits, spec);
}

extern "C" __global__ __launch_bounds__(128, 1) void sdpa_fa2_gqa_splitkv_d256_bf16(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint8_t* __restrict__ mask, const uint16_t* __restrict__ bias,
    const int32_t* __restrict__ q_lens, const int32_t* __restrict__ kv_lens,
    float* __restrict__ part_out, float* __restrict__ part_max, float* __restrict__ part_sum,
    uint16_t* __restrict__ out, uint32_t num_splits, SDPASpec spec
) {
    fa2_gqa_splitkv_half_impl<true, 256, 32>(q, k, v, mask, bias, q_lens, kv_lens, part_out, part_max, part_sum, out, num_splits, spec);
}
