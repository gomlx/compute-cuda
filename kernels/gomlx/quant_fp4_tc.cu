// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Ampere+ (sm_80+) Direct In-Register QuantFP4 (NVFP4 / MXFP4 / power-of-2 / per-row / per-tensor)
// Tensor-Core Prefill GEMM & Single-Kernel Fused Gated MLP (PTX compute_80):
//   - Reads native packed Uint4/Int4 weights W[N, K/2] and block/row/tensor scales directly
//     via 2-stage cp.async double-buffering into XOR-swizzled bank-conflict-free SMEM (zero
//     wDeq VRAM allocation, zero wDeq DRAM write+read roundtrip, zero weight repacking needed).
//   - Decodes FP4 E2M1 -> BF16x2 (1-instruction warp-shuffle LUT) or FP16x2 (zero-SHFL pure-ALU
//     subnormal trick) and scales in-register before mma.sync.m16n8k16.row.col.f32.{bf16,f16}.
//   - Single-kernel gated variants (IsGated=true) share smem_A between gate and up warps and
//     compute act(gate)*up in full FP32 via SMEM union staging (zero gate/up/merged buffers).
//   - Supports Split-K for small-M prefill (M = 2..32) to saturate high-SM-count GPUs.

#include "common.cuh"

// DType codes matching ptx.QuantDTypeCode in internal/ptx/quant_specs.go.
#define FQDT_FLOAT32  0U
#define FQDT_FLOAT16  1U
#define FQDT_BFLOAT16 2U

// ActivationType codes matching compute.ActivationType.
#define FACT_NONE         0U
#define FACT_RELU         1U
#define FACT_SIGMOID      2U
#define FACT_HARD_SIGMOID 3U
#define FACT_LEAKY_RELU   4U
#define FACT_SELU         5U
#define FACT_SILU         6U
#define FACT_HARD_SWISH   7U
#define FACT_TANH         8U
#define FACT_GELU         9U
#define FACT_GELU_APPROX  10U
#define FACT_SOFTPLUS     12U
#define FACT_RELU2        13U

#define FSELU_ALPHA_F32     1.6732632423543772848170429916717f
#define FSELU_SCALE_F32     1.0507009873554804934193349852946f
#define FSQRT_2_OVER_PI_F32 0.79788456080286535587989211986876f
#define FINV_SQRT_2_F32     0.70710678118654752440084436210485f

// Matches ptx.QuantFP4TCSpec in internal/ptx/quant_specs.go (80 bytes, 8-byte aligned).
struct QuantFP4TCSpec {
    uint64_t M;
    uint64_t K;
    uint64_t N;
    uint64_t ws_num_col_blks;
    uint32_t ws_mode;      // 0=per-tensor, 1=per-row, 2=per-block
    uint32_t ws_blk_shift; // log2(block_size / 16) when ws_mode == 2
    uint32_t ws_dt;        // FQDT_FLOAT32=0, FQDT_FLOAT16=1, FQDT_BFLOAT16=2
    uint32_t out_dt;
    uint32_t bias_dt;
    uint32_t has_bias;
    uint32_t act_type;
    uint32_t grid_m;
    uint32_t grid_n;
    uint32_t split_k;      // 1 = normal, >1 = split-K writing FP32 partials[split_k, M, N]
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(QuantFP4TCSpec) == 80, "QuantFP4TCSpec size mismatch");

// Exact BF16 bit patterns for FP4 E2M1 nibbles 0..15:
// {+0, +0.5, +1, +1.5, +2, +3, +4, +6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}
__device__ __constant__ uint16_t kFP4BF16LUT[16] = {
    0x0000U, 0x3F00U, 0x3F80U, 0x3FC0U, 0x4000U, 0x4040U, 0x4080U, 0x40C0U,
    0x8000U, 0xBF00U, 0xBF80U, 0xBFC0U, 0xC000U, 0xC040U, 0xC080U, 0xC0C0U
};

// ============================================================================
// Low-level Helpers (PTX compute_80)
// ============================================================================

__device__ __forceinline__ float fp4tc_load_any_f32(const uint8_t* ptr, uint64_t idx, uint32_t dt) {
    if (dt == FQDT_FLOAT32) return reinterpret_cast<const float*>(ptr)[idx];
    if (dt == FQDT_FLOAT16) return f16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    return bf16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
}

template <uint32_t XDT>
__device__ __forceinline__ uint16_t fp4tc_f32_to_xdt(float v);

template <>
__device__ __forceinline__ uint16_t fp4tc_f32_to_xdt<FQDT_BFLOAT16>(float v) {
    return f32_to_bf16(v);
}

template <>
__device__ __forceinline__ uint16_t fp4tc_f32_to_xdt<FQDT_FLOAT16>(float v) {
    return f32_to_f16(v);
}

__device__ __forceinline__ void fp4tc_store_f32(uint8_t* ptr, uint64_t idx, uint32_t dt, float v) {
    if (dt == FQDT_FLOAT32) {
        reinterpret_cast<float*>(ptr)[idx] = v;
    } else if (dt == FQDT_FLOAT16) {
        reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_f16(v);
    } else {
        reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16(v);
    }
}

__device__ __forceinline__ float fp4tc_apply_act(float x, uint32_t act) {
    switch (act) {
        case FACT_NONE: return x;
        case FACT_RELU: return x > 0.0f ? x : 0.0f;
        case FACT_SIGMOID: return 1.0f / (1.0f + expf(-x));
        case FACT_HARD_SIGMOID: {
            float v = 0.2f * x + 0.5f;
            return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        }
        case FACT_LEAKY_RELU: return x >= 0.0f ? x : 0.3f * x;
        case FACT_SELU: return x > 0.0f ? FSELU_SCALE_F32 * x : FSELU_SCALE_F32 * FSELU_ALPHA_F32 * expm1f(x);
        case FACT_SILU: return x / (1.0f + expf(-x));
        case FACT_HARD_SWISH: {
            float v = (x + 3.0f) * (1.0f / 6.0f);
            float c = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
            return x * c;
        }
        case FACT_TANH: {
            float r;
            asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
            return r;
        }
        case FACT_GELU: return 0.5f * x * (1.0f + erff(x * FINV_SQRT_2_F32));
        case FACT_GELU_APPROX: {
            float inner = FSQRT_2_OVER_PI_F32 * (x + 0.044715f * x * x * x);
            float t;
            asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(inner));
            return 0.5f * x * (1.0f + t);
        }
        case FACT_SOFTPLUS: return (x > 0.0f ? x : 0.0f) + log1pf(expf(-fabsf(x)));
        case FACT_RELU2: { float r = x > 0.0f ? x : 0.0f; return r * r; }
        default: return x;
    }
}

__device__ __forceinline__ void fp4tc_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void fp4tc_cp_async_8(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" : : "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void fp4tc_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" : : : "memory");
}

__device__ __forceinline__ void fp4tc_cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" : : : "memory");
}

__device__ __forceinline__ void fp4tc_cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" : : : "memory");
}

__device__ __forceinline__ void fp4tc_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)
    );
}

// Multiply packed bf16x2 or f16x2 using sm_80 native PTX instructions.
template <uint32_t XDT>
__device__ __forceinline__ uint32_t fp4tc_decode_and_scale_byte(uint32_t byte, uint32_t s2, uint32_t lut_bf16);

template <>
__device__ __forceinline__ uint32_t fp4tc_decode_and_scale_byte<FQDT_BFLOAT16>(uint32_t byte, uint32_t s2, uint32_t lut_bf16) {
    uint32_t lo = __shfl_sync(0xFFFFFFFFU, lut_bf16, byte & 0x0FU);
    uint32_t hi = __shfl_sync(0xFFFFFFFFU, lut_bf16, (byte >> 4) & 0x0FU);
    uint32_t b2 = __byte_perm(lo, hi, 0x5410U);
    uint32_t zero = 0U, out;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(out) : "r"(b2), "r"(s2), "r"(zero));
    return out;
}

template <>
__device__ __forceinline__ uint32_t fp4tc_decode_and_scale_byte<FQDT_FLOAT16>(uint32_t byte, uint32_t s2, uint32_t /*lut_bf16*/) {
    // Zero-SHFL pure-ALU exact FP4 E2M1 -> FP16x2 via IEEE subnormal mapping:
    // ((nib & 8) << 12) | ((nib & 7) << 9) == fp4_e2m1(nib) * 2^-14 for ALL 16 values (including 0.5!).
    uint32_t u = ((byte & 0x08U) << 12) | ((byte & 0x07U) << 9) |
                 ((byte & 0x80U) << 24) | ((byte & 0x70U) << 21);
    uint32_t h2, out;
    uint32_t pow2_14 = 0x74007400U; // {16384.0h, 16384.0h}
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h2) : "r"(u), "r"(pow2_14));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(h2), "r"(s2));
    return out;
}

template <uint32_t XDT>
__device__ __forceinline__ void fp4tc_mma_m16n8k16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
);

template <>
__device__ __forceinline__ void fp4tc_mma_m16n8k16<FQDT_BFLOAT16>(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

template <>
__device__ __forceinline__ void fp4tc_mma_m16n8k16<FQDT_FLOAT16>(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Bank-conflict-free XOR swizzle for smem_A: BK=64 x 2B = 128B/row = 8 uint4/row.
__device__ __forceinline__ uint32_t fp4tc_swz_a(uint32_t row, uint32_t col16) {
    return (row << 3) | (col16 ^ (row & 7U));
}

// Bank-conflict-free XOR swizzle for smem_W: BK/2=32B/row = 2 uint4/row.
// Swizzling by (row >> 2) & 1 puts rows 0..3 at col16^0 (banks 0,8,16,24) and rows 4..7 at col16^1 (banks 4,12,20,28).
__device__ __forceinline__ uint32_t fp4tc_swz_w(uint32_t row, uint32_t col16) {
    return (row << 1) | (col16 ^ ((row >> 2) & 1U));
}

// ============================================================================
// Stage Loader (cp.async A, W, and Scales)
// ============================================================================

template <uint32_t XDT, int BM, int BN, int NTHREADS, bool IsGated>
__device__ __forceinline__ void fp4tc_load_stage(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ ws0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ ws1,
    uint64_t block_m,
    uint64_t block_n,
    uint64_t k_off,
    const QuantFP4TCSpec& spec,
    uint32_t tid,
    uint4* smem_A,
    uint4* smem_W,
    uint16_t* smem_S
) {
    // 1. Load A[BM, 64] (16-bit elements = 8 uint4/row).
    constexpr int A_VECS = BM * 8;
    const uint64_t x_row_bytes = spec.K << 1;
    const uint64_t x_k_bytes = k_off << 1;
    #pragma unroll
    for (int i = 0; i < A_VECS; i += NTHREADS) {
        int idx = i + static_cast<int>(tid);
        if (idx < A_VECS) {
            uint32_t row = static_cast<uint32_t>(idx) >> 3;
            uint32_t col16 = static_cast<uint32_t>(idx) & 7U;
            uint64_t m_g = block_m + row;
            uint4* dst = smem_A + fp4tc_swz_a(row, col16);
            if (m_g < spec.M) {
                fp4tc_cp_async_16(dst, x + m_g * x_row_bytes + x_k_bytes + (static_cast<uint64_t>(col16) << 4));
            } else {
                *dst = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    }

    // 2. Load W[BN, 32B] (2 uint4/row). When IsGated, rows 0..BN/2-1 load w0 (gate), BN/2..BN-1 load w1 (up).
    constexpr int W_VECS = BN * 2;
    constexpr uint32_t HALF_N = static_cast<uint32_t>(BN / 2);
    const uint64_t w_row_bytes = spec.K >> 1;
    const uint64_t w_k_bytes = k_off >> 1;
    #pragma unroll
    for (int i = 0; i < W_VECS; i += NTHREADS) {
        int idx = i + static_cast<int>(tid);
        if (idx < W_VECS) {
            uint32_t row = static_cast<uint32_t>(idx) >> 1;
            uint32_t col16 = static_cast<uint32_t>(idx) & 1U;
            uint32_t n_rel = (IsGated && row >= HALF_N) ? (row - HALF_N) : row;
            const uint8_t* w_src = (IsGated && row >= HALF_N) ? w1 : w0;
            uint64_t n_g = block_n + n_rel;
            uint4* dst = smem_W + fp4tc_swz_w(row, col16);
            if (n_g < spec.N) {
                fp4tc_cp_async_16(dst, w_src + n_g * w_row_bytes + w_k_bytes + (static_cast<uint64_t>(col16) << 4));
            } else {
                *dst = make_uint4(0U, 0U, 0U, 0U);
            }
        }
    }

    // 3. Load Scales S[BN, 4] (1 uint16_t per 16-element k_sub in XDT format).
    // Fast path: NVFP4 group_size=16 with matching scale dtype (BF16/F16) -> single 8-byte cp.async/row!
    const bool fast_g16_same_dt = (spec.ws_mode == 2U && spec.ws_blk_shift == 0U && spec.ws_dt == XDT);
    const uint64_t blk16_base = k_off >> 4;
    #pragma unroll
    for (int i = 0; i < BN; i += NTHREADS) {
        int row = i + static_cast<int>(tid);
        if (row < BN) {
            uint32_t n_rel = (IsGated && static_cast<uint32_t>(row) >= HALF_N) ? (static_cast<uint32_t>(row) - HALF_N) : static_cast<uint32_t>(row);
            const uint8_t* ws_src = (IsGated && static_cast<uint32_t>(row) >= HALF_N) ? ws1 : ws0;
            uint64_t n_g = block_n + n_rel;
            uint16_t* dst_s = smem_S + row * 4;
            if (n_g < spec.N) {
                if (fast_g16_same_dt) {
                    const uint16_t* src_s = reinterpret_cast<const uint16_t*>(ws_src) + n_g * spec.ws_num_col_blks + blk16_base;
                    fp4tc_cp_async_8(dst_s, src_s);
                } else if (spec.ws_mode == 2U) {
                    uint64_t row_off = n_g * spec.ws_num_col_blks;
                    #pragma unroll
                    for (uint32_t ks = 0U; ks < 4U; ++ks) {
                        uint64_t s_idx = row_off + ((blk16_base + ks) >> spec.ws_blk_shift);
                        float sv = fp4tc_load_any_f32(ws_src, s_idx, spec.ws_dt);
                        dst_s[ks] = fp4tc_f32_to_xdt<XDT>(sv);
                    }
                } else {
                    uint64_t s_idx = (spec.ws_mode == 0U) ? 0ULL : n_g;
                    uint16_t sv16 = fp4tc_f32_to_xdt<XDT>(fp4tc_load_any_f32(ws_src, s_idx, spec.ws_dt));
                    dst_s[0] = sv16;
                    dst_s[1] = sv16;
                    dst_s[2] = sv16;
                    dst_s[3] = sv16;
                }
            } else {
                dst_s[0] = 0U;
                dst_s[1] = 0U;
                dst_s[2] = 0U;
                dst_s[3] = 0U;
            }
        }
    }
}

// ============================================================================
// Core Tensor-Core FP4 GEMM & Gated MLP Template (2-stage or 1-barrier 3-stage cp.async)
// ============================================================================

template <uint32_t XDT, int BM, int BN, int WX, int WY, int STAGES, bool IsGated>
__device__ __forceinline__ void quant_fp4_tc_gemm_impl(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ ws0,
    const uint8_t* __restrict__ w1,   // bias when !IsGated; w_up when IsGated
    const uint8_t* __restrict__ ws1,  // unused when !IsGated; ws_up when IsGated
    uint8_t* __restrict__ out,
    const QuantFP4TCSpec& spec
) {
    constexpr int NTHREADS = WX * WY * 32;
    constexpr int WM = BM / WX;
    constexpr int WN = BN / WY;
    constexpr int MTILES = WM / 16;
    constexpr int NTILES = WN / 8;
    constexpr int HALF_N = BN / 2;

    // Shared memory union: STAGES cp.async pipeline buffers, reused for FP32 gated epilogue.
    struct PipeSmem {
        uint4 A[STAGES][BM * 8];
        uint4 W[STAGES][BN * 2];
        uint16_t S[STAGES][BN * 4];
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

    const uint32_t lut_bf16 = (XDT == FQDT_BFLOAT16) ? static_cast<uint32_t>(kFP4BF16LUT[lane & 15U]) : 0U;

    const uint64_t num_k_tiles = spec.K >> 6; // K / 64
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

    if (kt_start < kt_end) {
        const uint32_t lane_row_b = lane >> 2;  // 0..7
        const uint32_t k_group_b = lane & 3U;   // 0..3
        const uint32_t byte_shift = k_group_b << 3;
        const uint32_t lane_m_a = lane & 15U;
        const uint32_t lane_c_a = lane >> 4;

        auto compute_stage = [&](uint32_t stage) {
            const uint4* cur_A = smem.pipe.A[stage];
            const uint4* cur_W = smem.pipe.W[stage];
            const uint16_t* cur_S = smem.pipe.S[stage];

            // Preload all 4 scales (1 LDS.64/ni) and W for k_sub=0..1 (1 LDS.128/ni) up front.
            uint2 s4_arr[NTILES];
            uint4 w_lo[NTILES];
            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                const uint32_t n_row = n_warp + static_cast<uint32_t>(ni * 8) + lane_row_b;
                s4_arr[ni] = *reinterpret_cast<const uint2*>(cur_S + (n_row << 2));
                w_lo[ni] = cur_W[fp4tc_swz_w(n_row, 0U)];
            }

            // Helper lambda to run one k_sub=16 step given (w_x, w_y) and packed scale s2.
            auto run_ksub = [&](uint32_t k_sub, uint32_t wx_arr[NTILES], uint32_t wy_arr[NTILES], uint32_t s2_arr[NTILES]) {
                uint32_t a_reg[MTILES][4];
                const uint32_t c_ld = (k_sub << 1) + lane_c_a;
                #pragma unroll
                for (int mi = 0; mi < MTILES; ++mi) {
                    const uint32_t m_ld = m_warp + static_cast<uint32_t>(mi * 16) + lane_m_a;
                    fp4tc_ldmatrix_x4(
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                        cur_A + fp4tc_swz_a(m_ld, c_ld)
                    );
                }
                #pragma unroll
                for (int ni = 0; ni < NTILES; ++ni) {
                    uint32_t byte0 = (wx_arr[ni] >> byte_shift) & 0xFFU;
                    uint32_t byte1 = (wy_arr[ni] >> byte_shift) & 0xFFU;
                    uint32_t b0 = fp4tc_decode_and_scale_byte<XDT>(byte0, s2_arr[ni], lut_bf16);
                    uint32_t b1 = fp4tc_decode_and_scale_byte<XDT>(byte1, s2_arr[ni], lut_bf16);
                    #pragma unroll
                    for (int mi = 0; mi < MTILES; ++mi) {
                        fp4tc_mma_m16n8k16<XDT>(
                            c[mi][ni][0], c[mi][ni][1], c[mi][ni][2], c[mi][ni][3],
                            a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                            b0, b1
                        );
                    }
                }
            };

            uint32_t wx[NTILES], wy_w[NTILES], s2[NTILES];
            // k_sub = 0
            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                wx[ni] = w_lo[ni].x; wy_w[ni] = w_lo[ni].y;
                s2[ni] = __byte_perm(s4_arr[ni].x, s4_arr[ni].x, 0x1010U);
            }
            run_ksub(0U, wx, wy_w, s2);

            // k_sub = 1 (preload w_hi while running k_sub=1)
            uint4 w_hi[NTILES];
            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                const uint32_t n_row = n_warp + static_cast<uint32_t>(ni * 8) + lane_row_b;
                w_hi[ni] = cur_W[fp4tc_swz_w(n_row, 1U)];
                wx[ni] = w_lo[ni].z; wy_w[ni] = w_lo[ni].w;
                s2[ni] = __byte_perm(s4_arr[ni].x, s4_arr[ni].x, 0x3232U);
            }
            run_ksub(1U, wx, wy_w, s2);

            // k_sub = 2
            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                wx[ni] = w_hi[ni].x; wy_w[ni] = w_hi[ni].y;
                s2[ni] = __byte_perm(s4_arr[ni].y, s4_arr[ni].y, 0x1010U);
            }
            run_ksub(2U, wx, wy_w, s2);

            // k_sub = 3
            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                wx[ni] = w_hi[ni].z; wy_w[ni] = w_hi[ni].w;
                s2[ni] = __byte_perm(s4_arr[ni].y, s4_arr[ni].y, 0x3232U);
            }
            run_ksub(3U, wx, wy_w, s2);
        };

        if constexpr (STAGES == 3) {
            // 1-barrier 3-stage cp.async pipeline: 2 stages in flight overlapping compute!
            fp4tc_load_stage<XDT, BM, BN, NTHREADS, IsGated>(
                x, w0, ws0, w1, ws1, block_m, block_n, kt_start << 6, spec, tid,
                smem.pipe.A[0], smem.pipe.W[0], smem.pipe.S[0]
            );
            fp4tc_cp_async_commit();
            if (kt_start + 1ULL < kt_end) {
                fp4tc_load_stage<XDT, BM, BN, NTHREADS, IsGated>(
                    x, w0, ws0, w1, ws1, block_m, block_n, (kt_start + 1ULL) << 6, spec, tid,
                    smem.pipe.A[1], smem.pipe.W[1], smem.pipe.S[1]
                );
                fp4tc_cp_async_commit();
                fp4tc_cp_async_wait_1();
            } else {
                fp4tc_cp_async_wait_all();
            }
            __syncthreads();

            uint32_t cur = 0U;
            for (uint64_t kt = kt_start; kt < kt_end; ++kt) {
                uint32_t load_s = (cur == 0U) ? 2U : (cur - 1U); // (cur + 2) % 3, free after prev __syncthreads()
                if (kt + 2ULL < kt_end) {
                    fp4tc_load_stage<XDT, BM, BN, NTHREADS, IsGated>(
                        x, w0, ws0, w1, ws1, block_m, block_n, (kt + 2ULL) << 6, spec, tid,
                        smem.pipe.A[load_s], smem.pipe.W[load_s], smem.pipe.S[load_s]
                    );
                    fp4tc_cp_async_commit();
                }
                compute_stage(cur);
                if (kt + 1ULL < kt_end) {
                    if (kt + 2ULL < kt_end) {
                        fp4tc_cp_async_wait_1();
                    } else {
                        fp4tc_cp_async_wait_all();
                    }
                    __syncthreads();
                }
                cur = (cur == 2U) ? 0U : (cur + 1U);
            }
        } else {
            // 2-stage cp.async pipeline.
            fp4tc_load_stage<XDT, BM, BN, NTHREADS, IsGated>(
                x, w0, ws0, w1, ws1, block_m, block_n, kt_start << 6, spec, tid,
                smem.pipe.A[0], smem.pipe.W[0], smem.pipe.S[0]
            );
            fp4tc_cp_async_commit();

            for (uint64_t kt = kt_start; kt < kt_end; ++kt) {
                const uint32_t cur = static_cast<uint32_t>(kt - kt_start) & 1U;
                const uint32_t nxt = cur ^ 1U;
                if (kt + 1ULL < kt_end) {
                    fp4tc_load_stage<XDT, BM, BN, NTHREADS, IsGated>(
                        x, w0, ws0, w1, ws1, block_m, block_n, (kt + 1ULL) << 6, spec, tid,
                        smem.pipe.A[nxt], smem.pipe.W[nxt], smem.pipe.S[nxt]
                    );
                    fp4tc_cp_async_commit();
                    fp4tc_cp_async_wait_1();
                } else {
                    fp4tc_cp_async_wait_all();
                }
                __syncthreads();

                compute_stage(cur);

                if (kt + 1ULL < kt_end) {
                    __syncthreads();
                }
            }
        }
    }

    const uint32_t r0_off = lane >> 2;
    const uint32_t r1_off = r0_off + 8U;
    const uint32_t c0_off = (lane & 3U) << 1;

    if constexpr (IsGated) {
        // Epilogue: stage gate FP32 outputs into SMEM union, then up warps compute act(gate)*up -> out.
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
                            fp4tc_store_f32(out, mg0 * spec.N + ng0, spec.out_dt, fp4tc_apply_act(g0, spec.act_type) * c[mi][ni][0]);
                        }
                        if (ng1 < spec.N) {
                            float g1 = smem.gate_stage[rm0 * HALF_N + cn + 1U];
                            fp4tc_store_f32(out, mg0 * spec.N + ng1, spec.out_dt, fp4tc_apply_act(g1, spec.act_type) * c[mi][ni][1]);
                        }
                    }
                    if (mg1 < spec.M) {
                        if (ng0 < spec.N) {
                            float g2 = smem.gate_stage[rm1 * HALF_N + cn];
                            fp4tc_store_f32(out, mg1 * spec.N + ng0, spec.out_dt, fp4tc_apply_act(g2, spec.act_type) * c[mi][ni][2]);
                        }
                        if (ng1 < spec.N) {
                            float g3 = smem.gate_stage[rm1 * HALF_N + cn + 1U];
                            fp4tc_store_f32(out, mg1 * spec.N + ng1, spec.out_dt, fp4tc_apply_act(g3, spec.act_type) * c[mi][ni][3]);
                        }
                    }
                }
            }
        }
    } else if (split_k > 1U) {
        // Split-K mode: write FP32 partial slice out[ks, M, N].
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
        // Normal output epilogue: optional bias + optional activation + store.
        const uint8_t* bias = w1;
        #pragma unroll
        for (int mi = 0; mi < MTILES; ++mi) {
            uint64_t mg0 = block_m + m_warp + static_cast<uint32_t>(mi * 16) + r0_off;
            uint64_t mg1 = block_m + m_warp + static_cast<uint32_t>(mi * 16) + r1_off;
            #pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                uint64_t ng0 = block_n + n_warp + static_cast<uint32_t>(ni * 8) + c0_off;
                uint64_t ng1 = ng0 + 1ULL;
                float b0_val = 0.0f, b1_val = 0.0f;
                if (spec.has_bias) {
                    if (ng0 < spec.N) b0_val = fp4tc_load_any_f32(bias, ng0, spec.bias_dt);
                    if (ng1 < spec.N) b1_val = fp4tc_load_any_f32(bias, ng1, spec.bias_dt);
                }
                if (mg0 < spec.M) {
                    if (ng0 < spec.N) {
                        float v = c[mi][ni][0] + b0_val;
                        if (spec.act_type != FACT_NONE) v = fp4tc_apply_act(v, spec.act_type);
                        fp4tc_store_f32(out, mg0 * spec.N + ng0, spec.out_dt, v);
                    }
                    if (ng1 < spec.N) {
                        float v = c[mi][ni][1] + b1_val;
                        if (spec.act_type != FACT_NONE) v = fp4tc_apply_act(v, spec.act_type);
                        fp4tc_store_f32(out, mg0 * spec.N + ng1, spec.out_dt, v);
                    }
                }
                if (mg1 < spec.M) {
                    if (ng0 < spec.N) {
                        float v = c[mi][ni][2] + b0_val;
                        if (spec.act_type != FACT_NONE) v = fp4tc_apply_act(v, spec.act_type);
                        fp4tc_store_f32(out, mg1 * spec.N + ng0, spec.out_dt, v);
                    }
                    if (ng1 < spec.N) {
                        float v = c[mi][ni][3] + b1_val;
                        if (spec.act_type != FACT_NONE) v = fp4tc_apply_act(v, spec.act_type);
                        fp4tc_store_f32(out, mg1 * spec.N + ng1, spec.out_dt, v);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Split-K Reduction Kernel
// ============================================================================

extern "C" __global__ void quant_fp4_tc_splitk_reduce(
    const float* __restrict__ partials,
    const uint8_t* __restrict__ bias,
    uint8_t* __restrict__ out,
    uint64_t M, uint64_t N,
    uint32_t split_k, uint32_t out_dt, uint32_t bias_dt,
    uint32_t has_bias, uint32_t act_type
) {
    const uint64_t total = M * N;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float sum = 0.0f;
    for (uint32_t s = 0U; s < split_k; ++s) {
        sum += partials[static_cast<uint64_t>(s) * total + idx];
    }
    if (has_bias) {
        sum += fp4tc_load_any_f32(bias, idx % N, bias_dt);
    }
    if (act_type != FACT_NONE) {
        sum = fp4tc_apply_act(sum, act_type);
    }
    fp4tc_store_f32(out, idx, out_dt, sum);
}

// ============================================================================
// Entry Points (BF16 & F16 x {xl, med, small, tiny} x {standard, gated})
// ============================================================================

#define DEFINE_FP4_TC_KERNELS(SUFFIX, XDT_CONST)                                                        \
extern "C" __global__ __launch_bounds__(256, 2) void quant_fp4_tc_##SUFFIX##_xl(                        \
    const uint8_t* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,       \
    const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, QuantFP4TCSpec spec                    \
) {                                                                                                     \
    quant_fp4_tc_gemm_impl<XDT_CONST, 128, 64, 2, 4, 2, false>(x, w, ws, bias, nullptr, out, spec);     \
}                                                                                                       \
extern "C" __global__ __launch_bounds__(128, 4) void quant_fp4_tc_##SUFFIX##_med(                       \
    const uint8_t* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,       \
    const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, QuantFP4TCSpec spec                    \
) {                                                                                                     \
    quant_fp4_tc_gemm_impl<XDT_CONST, 64, 64, 1, 4, 2, false>(x, w, ws, bias, nullptr, out, spec);      \
}                                                                                                       \
extern "C" __global__ __launch_bounds__(128, 4) void quant_fp4_tc_##SUFFIX##_small(                     \
    const uint8_t* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,       \
    const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, QuantFP4TCSpec spec                    \
) {                                                                                                     \
    quant_fp4_tc_gemm_impl<XDT_CONST, 32, 128, 1, 4, 3, false>(x, w, ws, bias, nullptr, out, spec);     \
}                                                                                                       \
extern "C" __global__ __launch_bounds__(128, 4) void quant_fp4_tc_##SUFFIX##_tiny(                      \
    const uint8_t* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,       \
    const uint8_t* __restrict__ bias, uint8_t* __restrict__ out, QuantFP4TCSpec spec                    \
) {                                                                                                     \
    quant_fp4_tc_gemm_impl<XDT_CONST, 16, 64, 1, 4, 3, false>(x, w, ws, bias, nullptr, out, spec);      \
}                                                                                                       \
extern "C" __global__ __launch_bounds__(256, 2) void quant_fp4_tc_gated_##SUFFIX##_xl(                  \
    const uint8_t* __restrict__ x, const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wsg,     \
    const uint8_t* __restrict__ wu, const uint8_t* __restrict__ wsu, uint8_t* __restrict__ out,         \
    QuantFP4TCSpec spec                                                                                 \
) {                                                                                                     \
    quant_fp4_tc_gemm_impl<XDT_CONST, 128, 64, 2, 4, 2, true>(x, wg, wsg, wu, wsu, out, spec);          \
}                                                                                                       \
extern "C" __global__ __launch_bounds__(128, 4) void quant_fp4_tc_gated_##SUFFIX##_med(                 \
    const uint8_t* __restrict__ x, const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wsg,     \
    const uint8_t* __restrict__ wu, const uint8_t* __restrict__ wsu, uint8_t* __restrict__ out,         \
    QuantFP4TCSpec spec                                                                                 \
) {                                                                                                     \
    quant_fp4_tc_gemm_impl<XDT_CONST, 64, 64, 1, 4, 2, true>(x, wg, wsg, wu, wsu, out, spec);           \
}                                                                                                       \
extern "C" __global__ __launch_bounds__(128, 4) void quant_fp4_tc_gated_##SUFFIX##_small(               \
    const uint8_t* __restrict__ x, const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wsg,     \
    const uint8_t* __restrict__ wu, const uint8_t* __restrict__ wsu, uint8_t* __restrict__ out,         \
    QuantFP4TCSpec spec                                                                                 \
) {                                                                                                     \
    quant_fp4_tc_gemm_impl<XDT_CONST, 32, 128, 1, 4, 3, true>(x, wg, wsg, wu, wsu, out, spec);          \
}                                                                                                       \
extern "C" __global__ __launch_bounds__(128, 4) void quant_fp4_tc_gated_##SUFFIX##_tiny(                \
    const uint8_t* __restrict__ x, const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wsg,     \
    const uint8_t* __restrict__ wu, const uint8_t* __restrict__ wsu, uint8_t* __restrict__ out,         \
    QuantFP4TCSpec spec                                                                                 \
) {                                                                                                     \
    quant_fp4_tc_gemm_impl<XDT_CONST, 16, 64, 1, 4, 3, true>(x, wg, wsg, wu, wsu, out, spec);           \
}

DEFINE_FP4_TC_KERNELS(bf16, FQDT_BFLOAT16)
DEFINE_FP4_TC_KERNELS(f16,  FQDT_FLOAT16)
