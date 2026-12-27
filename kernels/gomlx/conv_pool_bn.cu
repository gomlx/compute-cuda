// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Convolution (im2col + general direct), ReduceWindow, SelectAndScatter, and BatchNorm
// CUDA kernels for GoMLX. Compiled to compute_75 PTX.

#include "common.cuh"
#include "conv_epilogue.cuh"
#include <limits.h>

#define MAX_SPATIAL_RANK 6

// ============================================================================
// 1. im2col (arbitrary input axes, 1D-6D spatial, strides, dilations, padding, channel groups)
//    Output layout: [G_c, B_out * O_sp, C_in_g * K_sp]
// ============================================================================

struct Im2ColSpec {
    uint64_t out_spatial_dims[MAX_SPATIAL_RANK];
    uint64_t k_spatial_dims[MAX_SPATIAL_RANK];
    uint64_t in_spatial_dims[MAX_SPATIAL_RANK];
    uint64_t in_spatial_strides[MAX_SPATIAL_RANK];
    uint64_t strides[MAX_SPATIAL_RANK];
    int64_t  pad_low[MAX_SPATIAL_RANK];
    uint64_t in_dilations[MAX_SPATIAL_RANK];
    uint64_t k_dilations[MAX_SPATIAL_RANK];
    uint64_t in_batch_stride;
    uint64_t in_chan_stride;
    uint64_t batch_out;
    uint64_t out_sp_size;
    uint64_t k_sp_size;
    uint64_t c_in_per_group;
    uint32_t spatial_rank;
    uint32_t chan_groups;
};

#define DEFINE_IM2COL(BYTES, T, ZERO_EXPR)                                                               \
    extern "C" __global__ void im2col_b##BYTES(                                                          \
        const T* in, T* col, uint64_t total, Im2ColSpec spec) {                                          \
        uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                     \
        if (idx >= total) return;                                                                        \
        uint64_t k_col = spec.c_in_per_group * spec.k_sp_size;                                           \
        uint64_t m_col = spec.batch_out * spec.out_sp_size;                                              \
        uint64_t col_j = idx % k_col;                                                                    \
        uint64_t tmp = idx / k_col;                                                                      \
        uint64_t col_i = tmp % m_col;                                                                    \
        uint64_t g = tmp / m_col;                                                                        \
        uint64_t b = col_i / spec.out_sp_size;                                                           \
        uint64_t osp = col_i % spec.out_sp_size;                                                         \
        uint64_t c_local = col_j / spec.k_sp_size;                                                       \
        uint64_t ksp = col_j % spec.k_sp_size;                                                           \
        uint64_t c_in = g * spec.c_in_per_group + c_local;                                               \
        uint64_t in_off = b * spec.in_batch_stride + c_in * spec.in_chan_stride;                         \
        bool valid = true;                                                                               \
        uint64_t rem_o = osp;                                                                            \
        uint64_t rem_k = ksp;                                                                            \
        for (int s = static_cast<int>(spec.spatial_rank) - 1; s >= 0; --s) {                             \
            uint64_t o_coord = rem_o % spec.out_spatial_dims[s];                                         \
            rem_o /= spec.out_spatial_dims[s];                                                           \
            uint64_t k_coord = rem_k % spec.k_spatial_dims[s];                                           \
            rem_k /= spec.k_spatial_dims[s];                                                             \
            int64_t dil_in_dim = static_cast<int64_t>((spec.in_spatial_dims[s] - 1) * spec.in_dilations[s] + 1); \
            int64_t pos = static_cast<int64_t>(o_coord * spec.strides[s] + k_coord * spec.k_dilations[s]) - spec.pad_low[s]; \
            if (pos < 0 || pos >= dil_in_dim) {                                                          \
                valid = false;                                                                           \
                break;                                                                                   \
            }                                                                                            \
            uint64_t idil = spec.in_dilations[s];                                                        \
            if (idil > 1) {                                                                              \
                if (static_cast<uint64_t>(pos) % idil != 0) {                                            \
                    valid = false;                                                                       \
                    break;                                                                               \
                }                                                                                        \
                pos /= static_cast<int64_t>(idil);                                                       \
            }                                                                                            \
            in_off += static_cast<uint64_t>(pos) * spec.in_spatial_strides[s];                           \
        }                                                                                                \
        col[idx] = valid ? in[in_off] : ZERO_EXPR;                                                       \
    }

DEFINE_IM2COL(1,  uint8_t,  0)
DEFINE_IM2COL(2,  uint16_t, 0)
DEFINE_IM2COL(4,  uint32_t, 0)
DEFINE_IM2COL(8,  uint64_t, 0)
DEFINE_IM2COL(16, double2,  make_double2(0.0, 0.0))

// Fast 2D NHWC im2col: output layout [B * oH * oW, kH * kW * C_in] (HWIO kernel order).
// Both reads from NHWC in[b, ih, iw, c] and writes to col[row, (kh*kW+kw)*C_in+c] are
// 100% coalesced across channels C_in, using pure 32-bit integer arithmetic.
struct Im2Col2DNHWCSpec {
    uint32_t batch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t c_in;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t kh;
    uint32_t kw;
    uint32_t stride_h;
    uint32_t stride_w;
    int32_t  pad_h;
    int32_t  pad_w;
    uint32_t in_dil_h;
    uint32_t in_dil_w;
    uint32_t k_dil_h;
    uint32_t k_dil_w;
};

#define DEFINE_IM2COL_2D_NHWC(NAME, T, ZERO_EXPR, CH_SHIFT)                                              \
    extern "C" __global__ void NAME(                                                                     \
        const T* __restrict__ in, T* __restrict__ col, uint64_t total, Im2Col2DNHWCSpec s) {             \
        uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                   \
        if (idx64 >= total) return;                                                                      \
        uint32_t c_units = s.c_in >> (CH_SHIFT);                                                         \
        uint32_t kw_c = s.kw * c_units;                                                                  \
        uint32_t k_units = s.kh * kw_c;                                                                  \
        uint32_t col_j, m_row;                                                                           \
        if (idx64 <= 0xFFFFFFFFULL) {                                                                    \
            uint32_t idx = static_cast<uint32_t>(idx64);                                                 \
            m_row = idx / k_units;                                                                       \
            col_j = idx - m_row * k_units;                                                               \
        } else {                                                                                         \
            uint64_t m64 = idx64 / k_units;                                                              \
            m_row = static_cast<uint32_t>(m64);                                                          \
            col_j = static_cast<uint32_t>(idx64 - m64 * k_units);                                        \
        }                                                                                                \
        uint32_t kh_i = col_j / kw_c;                                                                    \
        uint32_t rem_k = col_j - kh_i * kw_c;                                                            \
        uint32_t kw_i = rem_k / c_units;                                                                 \
        uint32_t c_i = rem_k - kw_i * c_units;                                                           \
        uint32_t ow_i = m_row % s.out_w;                                                                 \
        uint32_t bo = m_row / s.out_w;                                                                   \
        uint32_t oh_i = bo % s.out_h;                                                                    \
        uint32_t b_i = bo / s.out_h;                                                                     \
        int32_t ih = static_cast<int32_t>(oh_i * s.stride_h + kh_i * s.k_dil_h) - s.pad_h;               \
        int32_t iw = static_cast<int32_t>(ow_i * s.stride_w + kw_i * s.k_dil_w) - s.pad_w;               \
        bool valid = true;                                                                               \
        if (s.in_dil_h == 1U && s.in_dil_w == 1U) {                                                      \
            valid = (ih >= 0 && ih < static_cast<int32_t>(s.in_h) &&                                     \
                     iw >= 0 && iw < static_cast<int32_t>(s.in_w));                                      \
        } else {                                                                                         \
            int32_t dh = static_cast<int32_t>((s.in_h - 1U) * s.in_dil_h + 1U);                          \
            int32_t dw = static_cast<int32_t>((s.in_w - 1U) * s.in_dil_w + 1U);                          \
            if (ih < 0 || ih >= dh || iw < 0 || iw >= dw ||                                              \
                (static_cast<uint32_t>(ih) % s.in_dil_h) != 0U ||                                        \
                (static_cast<uint32_t>(iw) % s.in_dil_w) != 0U) {                                        \
                valid = false;                                                                           \
            } else {                                                                                     \
                ih = static_cast<int32_t>(static_cast<uint32_t>(ih) / s.in_dil_h);                       \
                iw = static_cast<int32_t>(static_cast<uint32_t>(iw) / s.in_dil_w);                       \
            }                                                                                            \
        }                                                                                                \
        if (valid) {                                                                                     \
            uint64_t in_idx = ((static_cast<uint64_t>(b_i) * s.in_h + static_cast<uint32_t>(ih)) *       \
                               s.in_w + static_cast<uint32_t>(iw)) * c_units + c_i;                      \
            col[idx64] = in[in_idx];                                                                     \
        } else {                                                                                         \
            col[idx64] = ZERO_EXPR;                                                                      \
        }                                                                                                \
    }

DEFINE_IM2COL_2D_NHWC(im2col_2d_nhwc_b2,       uint16_t, 0,                             0)
DEFINE_IM2COL_2D_NHWC(im2col_2d_nhwc_b4,       uint32_t, 0,                             0)
DEFINE_IM2COL_2D_NHWC(im2col_2d_nhwc_b8,       uint64_t, 0,                             0)
DEFINE_IM2COL_2D_NHWC(im2col_2d_nhwc_vec8_b2,  uint4,    make_uint4(0U, 0U, 0U, 0U),    3)
DEFINE_IM2COL_2D_NHWC(im2col_2d_nhwc_vec4_f32, uint4,    make_uint4(0U, 0U, 0U, 0U),    2)

// Fast 2D NCHW im2col: output layout [B, C_in * kH * kW, oH * oW] (matches OIHW kernel directly
// with zero kernel/output transpose). Innermost axis is oW so both reads and writes are coalesced.
#define DEFINE_IM2COL_2D_NCHW(NAME, T, ZERO_EXPR)                                                        \
    extern "C" __global__ void NAME(                                                                     \
        const T* __restrict__ in, T* __restrict__ col, uint64_t total, Im2Col2DNHWCSpec s) {             \
        uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                   \
        if (idx64 >= total) return;                                                                      \
        uint32_t out_hw = s.out_h * s.out_w;                                                             \
        uint32_t kw_kh = s.kh * s.kw;                                                                    \
        uint32_t k_total = s.c_in * kw_kh;                                                               \
        uint32_t ow, oh, kw, kh, c, b;                                                                   \
        if (idx64 <= 0xFFFFFFFFULL) {                                                                    \
            uint32_t idx = static_cast<uint32_t>(idx64);                                                 \
            uint32_t bk = idx / out_hw;                                                                  \
            uint32_t hw = idx - bk * out_hw;                                                             \
            oh = hw / s.out_w;                                                                           \
            ow = hw - oh * s.out_w;                                                                      \
            b = bk / k_total;                                                                            \
            uint32_t k = bk - b * k_total;                                                               \
            c = k / kw_kh;                                                                               \
            uint32_t ksp = k - c * kw_kh;                                                                \
            kh = ksp / s.kw;                                                                             \
            kw = ksp - kh * s.kw;                                                                        \
        } else {                                                                                         \
            uint64_t bk = idx64 / out_hw;                                                                \
            uint32_t hw = static_cast<uint32_t>(idx64 - bk * out_hw);                                    \
            oh = hw / s.out_w;                                                                           \
            ow = hw - oh * s.out_w;                                                                      \
            uint64_t b64 = bk / k_total;                                                                 \
            b = static_cast<uint32_t>(b64);                                                              \
            uint32_t k = static_cast<uint32_t>(bk - b64 * k_total);                                      \
            c = k / kw_kh;                                                                               \
            uint32_t ksp = k - c * kw_kh;                                                                \
            kh = ksp / s.kw;                                                                             \
            kw = ksp - kh * s.kw;                                                                        \
        }                                                                                                \
        int32_t pos_h = static_cast<int32_t>(oh * s.stride_h + kh * s.k_dil_h) - s.pad_h;                \
        int32_t pos_w = static_cast<int32_t>(ow * s.stride_w + kw * s.k_dil_w) - s.pad_w;                \
        int32_t dil_h = static_cast<int32_t>((s.in_h - 1U) * s.in_dil_h + 1U);                           \
        int32_t dil_w = static_cast<int32_t>((s.in_w - 1U) * s.in_dil_w + 1U);                           \
        bool valid = (pos_h >= 0 && pos_h < dil_h && pos_w >= 0 && pos_w < dil_w);                       \
        if (valid && s.in_dil_h > 1U) {                                                                  \
            if (static_cast<uint32_t>(pos_h) % s.in_dil_h != 0U) valid = false;                          \
            else pos_h /= static_cast<int32_t>(s.in_dil_h);                                              \
        }                                                                                                \
        if (valid && s.in_dil_w > 1U) {                                                                  \
            if (static_cast<uint32_t>(pos_w) % s.in_dil_w != 0U) valid = false;                          \
            else pos_w /= static_cast<int32_t>(s.in_dil_w);                                              \
        }                                                                                                \
        if (valid) {                                                                                     \
            uint64_t in_idx = ((static_cast<uint64_t>(b) * s.c_in + c) * s.in_h +                        \
                               static_cast<uint64_t>(pos_h)) * s.in_w + static_cast<uint64_t>(pos_w);    \
            col[idx64] = in[in_idx];                                                                     \
        } else {                                                                                         \
            col[idx64] = ZERO_EXPR;                                                                      \
        }                                                                                                \
    }

DEFINE_IM2COL_2D_NCHW(im2col_2d_nchw_b2, uint16_t, 0)
DEFINE_IM2COL_2D_NCHW(im2col_2d_nchw_b4, uint32_t, 0)
DEFINE_IM2COL_2D_NCHW(im2col_2d_nchw_b8, uint64_t, 0)

// Fast 2D NCHW transposed convolution col2im (InputDilation > 1, Stride == 1, KDilation == 1).
// cols layout: [B, c_out, k_h, k_w, in_h, in_w]; out layout: [B, c_out, out_h, out_w].
struct Col2Im2DNCHWSpec {
    uint32_t batch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t c_out;
    uint32_t k_h;
    uint32_t k_w;
    uint32_t in_dil_h;
    uint32_t in_dil_w;
    int32_t  pad_h;
    int32_t  pad_w;
};

#define DEFINE_COL2IM_2D_NCHW(SUFFIX, T, ACC_T, ZERO_EXPR, LOAD_EXPR, STORE_EXPR)                        \
    extern "C" __global__ void col2im_2d_nchw_##SUFFIX(                                                  \
        const T* __restrict__ cols, T* __restrict__ out, uint64_t total, Col2Im2DNCHWSpec s) {           \
        uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                   \
        if (idx64 >= total) return;                                                                      \
        uint32_t ow, oh, bc;                                                                             \
        if (idx64 <= 0xFFFFFFFFULL) {                                                                    \
            uint32_t idx = static_cast<uint32_t>(idx64);                                                 \
            uint32_t t0 = idx / s.out_w;                                                                 \
            ow = idx - t0 * s.out_w;                                                                     \
            bc = t0 / s.out_h;                                                                           \
            oh = t0 - bc * s.out_h;                                                                      \
        } else {                                                                                         \
            uint64_t t0 = idx64 / s.out_w;                                                               \
            ow = static_cast<uint32_t>(idx64 - t0 * s.out_w);                                            \
            uint64_t bc64 = t0 / s.out_h;                                                                \
            bc = static_cast<uint32_t>(bc64);                                                            \
            oh = static_cast<uint32_t>(t0 - bc64 * s.out_h);                                             \
        }                                                                                                \
        int32_t dh = static_cast<int32_t>(s.in_dil_h);                                                   \
        int32_t dw = static_cast<int32_t>(s.in_dil_w);                                                   \
        int32_t diff_h = static_cast<int32_t>(oh) - s.pad_h;                                             \
        int32_t rem_h = diff_h % dh;                                                                     \
        if (rem_h < 0) rem_h += dh;                                                                      \
        uint32_t kh0 = (rem_h == 0) ? 0U : static_cast<uint32_t>(dh - rem_h);                            \
        int32_t ih0 = (diff_h + static_cast<int32_t>(kh0)) / dh;                                         \
        int32_t diff_w = static_cast<int32_t>(ow) - s.pad_w;                                             \
        int32_t rem_w = diff_w % dw;                                                                     \
        if (rem_w < 0) rem_w += dw;                                                                      \
        uint32_t kw0 = (rem_w == 0) ? 0U : static_cast<uint32_t>(dw - rem_w);                            \
        int32_t iw0_init = (diff_w + static_cast<int32_t>(kw0)) / dw;                                    \
        int32_t in_h_i = static_cast<int32_t>(s.in_h);                                                   \
        int32_t in_w_i = static_cast<int32_t>(s.in_w);                                                   \
        uint64_t in_hw = static_cast<uint64_t>(s.in_h) * s.in_w;                                         \
        uint64_t bc_base = static_cast<uint64_t>(bc) * s.k_h * s.k_w * in_hw;                            \
        ACC_T acc = ZERO_EXPR;                                                                           \
        for (uint32_t kh = kh0; kh < s.k_h; kh += s.in_dil_h, ++ih0) {                                   \
            if (ih0 < 0 || ih0 >= in_h_i) continue;                                                      \
            uint64_t kh_base = bc_base + static_cast<uint64_t>(kh) * s.k_w * in_hw;                      \
            uint64_t ih_off = static_cast<uint64_t>(ih0) * s.in_w;                                       \
            int32_t iw0 = iw0_init;                                                                      \
            for (uint32_t kw = kw0; kw < s.k_w; kw += s.in_dil_w, ++iw0) {                               \
                if (iw0 >= 0 && iw0 < in_w_i) {                                                          \
                    acc += LOAD_EXPR(cols[kh_base + static_cast<uint64_t>(kw) * in_hw +                  \
                                          ih_off + static_cast<uint64_t>(iw0)]);                         \
                }                                                                                        \
            }                                                                                            \
        }                                                                                                \
        out[idx64] = STORE_EXPR(acc);                                                                    \
    }

DEFINE_COL2IM_2D_NCHW(f32,  float,    float,  0.0f, (float),     (float))
DEFINE_COL2IM_2D_NCHW(f64,  double,   double, 0.0,  (double),    (double))
DEFINE_COL2IM_2D_NCHW(f16,  uint16_t, float,  0.0f, f16_to_f32,  f32_to_f16)
DEFINE_COL2IM_2D_NCHW(bf16, uint16_t, float,  0.0f, bf16_to_f32, f32_to_bf16)

// ============================================================================
// 1b. Fast 2D NHWC Transposed Convolution Col2Im (InputDilation > 1, Stride == 1, KDilation == 1)
//     cols layout: [B, in_h, in_w, k_h, k_w, c_out]
//                  (produced by single GEMM input[B*in_h*in_w, c_in] @ W_hwoi[k_h*k_w*c_out, c_in]^T)
//     out  layout: [B, out_h, out_w, c_out]
//     Zero atomics, 100% coalesced channel loads/stores, full in-register ConvEpilogueSpec fusion.
// ============================================================================

#define DEFINE_COL2IM_2D_NHWC_SCALAR(SUFFIX, T, ACC_T, ZERO_EXPR, LOAD_EXPR, STORE_EXPR, EP_FN)           \
    extern "C" __global__ void col2im_2d_nhwc_##SUFFIX(                                                   \
        const T* __restrict__ cols,                                                                       \
        const T* __restrict__ bias,                                                                       \
        const T* __restrict__ res,                                                                        \
        const T* __restrict__ clamp_min,                                                                  \
        const T* __restrict__ clamp_max,                                                                  \
        T* __restrict__ out,                                                                              \
        uint64_t total,                                                                                   \
        Col2Im2DNCHWSpec s,                                                                               \
        ConvEpilogueSpec ep                                                                               \
    ) {                                                                                                   \
        uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                    \
        if (idx64 >= total) return;                                                                       \
        uint32_t c, ow, oh, b;                                                                            \
        if (idx64 <= 0xFFFFFFFFULL) {                                                                     \
            uint32_t idx = static_cast<uint32_t>(idx64);                                                  \
            uint32_t t0;                                                                                  \
            if (s.c_out == 1U) {                                                                          \
                t0 = idx;                                                                                 \
                c = 0U;                                                                                   \
            } else {                                                                                      \
                t0 = idx / s.c_out;                                                                       \
                c = idx - t0 * s.c_out;                                                                   \
            }                                                                                             \
            uint32_t t1 = t0 / s.out_w;                                                                   \
            ow = t0 - t1 * s.out_w;                                                                       \
            b = t1 / s.out_h;                                                                             \
            oh = t1 - b * s.out_h;                                                                        \
        } else {                                                                                          \
            uint64_t t0 = (s.c_out == 1U) ? idx64 : (idx64 / s.c_out);                                    \
            c = (s.c_out == 1U) ? 0U : static_cast<uint32_t>(idx64 - t0 * s.c_out);                       \
            uint64_t t1 = t0 / s.out_w;                                                                   \
            ow = static_cast<uint32_t>(t0 - t1 * s.out_w);                                                \
            uint64_t b64 = t1 / s.out_h;                                                                  \
            b = static_cast<uint32_t>(b64);                                                               \
            oh = static_cast<uint32_t>(t1 - b64 * s.out_h);                                               \
        }                                                                                                 \
        int32_t dh = static_cast<int32_t>(s.in_dil_h);                                                    \
        int32_t dw = static_cast<int32_t>(s.in_dil_w);                                                    \
        int32_t diff_h = static_cast<int32_t>(oh) - s.pad_h;                                              \
        int32_t rem_h = diff_h % dh;                                                                      \
        if (rem_h < 0) rem_h += dh;                                                                       \
        uint32_t kh0 = (rem_h == 0) ? 0U : static_cast<uint32_t>(dh - rem_h);                             \
        int32_t ih0 = (diff_h + static_cast<int32_t>(kh0)) / dh;                                          \
        int32_t diff_w = static_cast<int32_t>(ow) - s.pad_w;                                              \
        int32_t rem_w = diff_w % dw;                                                                      \
        if (rem_w < 0) rem_w += dw;                                                                       \
        uint32_t kw0 = (rem_w == 0) ? 0U : static_cast<uint32_t>(dw - rem_w);                             \
        int32_t iw0_init = (diff_w + static_cast<int32_t>(kw0)) / dw;                                     \
        int32_t in_h_i = static_cast<int32_t>(s.in_h);                                                    \
        int32_t in_w_i = static_cast<int32_t>(s.in_w);                                                    \
        uint64_t kw_stride = static_cast<uint64_t>(s.c_out);                                              \
        uint64_t kh_stride = static_cast<uint64_t>(s.k_w) * kw_stride;                                    \
        uint64_t iw_stride = static_cast<uint64_t>(s.k_h) * kh_stride;                                    \
        uint64_t ih_stride = static_cast<uint64_t>(s.in_w) * iw_stride;                                   \
        uint64_t b_base = static_cast<uint64_t>(b) * s.in_h * ih_stride + c;                              \
        ACC_T acc = ZERO_EXPR;                                                                            \
        for (uint32_t kh = kh0; kh < s.k_h; kh += s.in_dil_h, ++ih0) {                                    \
            if (ih0 < 0 || ih0 >= in_h_i) continue;                                                       \
            uint64_t row_base = b_base + static_cast<uint64_t>(ih0) * ih_stride                           \
                              + static_cast<uint64_t>(kh) * kh_stride;                                    \
            int32_t iw0 = iw0_init;                                                                       \
            for (uint32_t kw = kw0; kw < s.k_w; kw += s.in_dil_w, ++iw0) {                                \
                if (iw0 >= 0 && iw0 < in_w_i) {                                                           \
                    acc += LOAD_EXPR(cols[row_base + static_cast<uint64_t>(iw0) * iw_stride               \
                                          + static_cast<uint64_t>(kw) * kw_stride]);                      \
                }                                                                                         \
            }                                                                                             \
        }                                                                                                 \
        if (ep.flags & CONV_EP_BIAS) acc += LOAD_EXPR(bias[c]);                                           \
        if (ep.flags & CONV_EP_RES)  acc += LOAD_EXPR(res[idx64]);                                        \
        if ((ep.flags & CONV_EP_CLAMP) || ep.act != 0U) {                                                 \
            ACC_T cmin = (ep.flags & CONV_EP_CLAMP) ? LOAD_EXPR(clamp_min[0]) : ZERO_EXPR;                \
            ACC_T cmax = (ep.flags & CONV_EP_CLAMP) ? LOAD_EXPR(clamp_max[0]) : ZERO_EXPR;                \
            acc = EP_FN(acc, cmin, cmax, ep);                                                             \
        }                                                                                                 \
        out[idx64] = STORE_EXPR(acc);                                                                     \
    }

DEFINE_COL2IM_2D_NHWC_SCALAR(f32,  float,    float,  0.0f, (float),     (float),     conv_ep_act_clamp_f32)
DEFINE_COL2IM_2D_NHWC_SCALAR(f64,  double,   double, 0.0,  (double),    (double),    conv_ep_act_clamp_f64)
DEFINE_COL2IM_2D_NHWC_SCALAR(f16,  uint16_t, float,  0.0f, f16_to_f32,  f32_to_f16,  conv_ep_act_clamp_f32)
DEFINE_COL2IM_2D_NHWC_SCALAR(bf16, uint16_t, float,  0.0f, bf16_to_f32, f32_to_bf16, conv_ep_act_clamp_f32)

extern "C" __global__ void col2im_2d_nhwc_vec4_f32(
    const float4* __restrict__ cols,
    const float4* __restrict__ bias,
    const float4* __restrict__ res,
    const float* __restrict__ clamp_min,
    const float* __restrict__ clamp_max,
    float4* __restrict__ out,
    uint64_t total_vec,
    Col2Im2DNCHWSpec s,
    ConvEpilogueSpec ep
) {
    uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx64 >= total_vec) return;
    uint32_t c_vec = s.c_out >> 2;
    uint32_t c, ow, oh, b;
    if (idx64 <= 0xFFFFFFFFULL) {
        uint32_t idx = static_cast<uint32_t>(idx64);
        uint32_t t0 = idx / c_vec;
        c = idx - t0 * c_vec;
        uint32_t t1 = t0 / s.out_w;
        ow = t0 - t1 * s.out_w;
        b = t1 / s.out_h;
        oh = t1 - b * s.out_h;
    } else {
        uint64_t t0 = idx64 / c_vec;
        c = static_cast<uint32_t>(idx64 - t0 * c_vec);
        uint64_t t1 = t0 / s.out_w;
        ow = static_cast<uint32_t>(t0 - t1 * s.out_w);
        uint64_t b64 = t1 / s.out_h;
        b = static_cast<uint32_t>(b64);
        oh = static_cast<uint32_t>(t1 - b64 * s.out_h);
    }
    int32_t dh = static_cast<int32_t>(s.in_dil_h);
    int32_t dw = static_cast<int32_t>(s.in_dil_w);
    int32_t diff_h = static_cast<int32_t>(oh) - s.pad_h;
    int32_t rem_h = diff_h % dh;
    if (rem_h < 0) rem_h += dh;
    uint32_t kh0 = (rem_h == 0) ? 0U : static_cast<uint32_t>(dh - rem_h);
    int32_t ih0 = (diff_h + static_cast<int32_t>(kh0)) / dh;
    int32_t diff_w = static_cast<int32_t>(ow) - s.pad_w;
    int32_t rem_w = diff_w % dw;
    if (rem_w < 0) rem_w += dw;
    uint32_t kw0 = (rem_w == 0) ? 0U : static_cast<uint32_t>(dw - rem_w);
    int32_t iw0_init = (diff_w + static_cast<int32_t>(kw0)) / dw;
    int32_t in_h_i = static_cast<int32_t>(s.in_h);
    int32_t in_w_i = static_cast<int32_t>(s.in_w);
    uint64_t kw_stride = static_cast<uint64_t>(c_vec);
    uint64_t kh_stride = static_cast<uint64_t>(s.k_w) * kw_stride;
    uint64_t iw_stride = static_cast<uint64_t>(s.k_h) * kh_stride;
    uint64_t ih_stride = static_cast<uint64_t>(s.in_w) * iw_stride;
    uint64_t b_base = static_cast<uint64_t>(b) * s.in_h * ih_stride + c;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t kh = kh0; kh < s.k_h; kh += s.in_dil_h, ++ih0) {
        if (ih0 < 0 || ih0 >= in_h_i) continue;
        uint64_t row_base = b_base + static_cast<uint64_t>(ih0) * ih_stride
                          + static_cast<uint64_t>(kh) * kh_stride;
        int32_t iw0 = iw0_init;
        for (uint32_t kw = kw0; kw < s.k_w; kw += s.in_dil_w, ++iw0) {
            if (iw0 >= 0 && iw0 < in_w_i) {
                float4 v = cols[row_base + static_cast<uint64_t>(iw0) * iw_stride
                                + static_cast<uint64_t>(kw) * kw_stride];
                a0 += v.x;
                a1 += v.y;
                a2 += v.z;
                a3 += v.w;
            }
        }
    }
    if (ep.flags & CONV_EP_BIAS) {
        float4 bv = bias[c];
        a0 += bv.x; a1 += bv.y; a2 += bv.z; a3 += bv.w;
    }
    if (ep.flags & CONV_EP_RES) {
        float4 rv = res[idx64];
        a0 += rv.x; a1 += rv.y; a2 += rv.z; a3 += rv.w;
    }
    if ((ep.flags & CONV_EP_CLAMP) || ep.act != 0U) {
        float cmin = (ep.flags & CONV_EP_CLAMP) ? clamp_min[0] : 0.0f;
        float cmax = (ep.flags & CONV_EP_CLAMP) ? clamp_max[0] : 0.0f;
        a0 = conv_ep_act_clamp_f32(a0, cmin, cmax, ep);
        a1 = conv_ep_act_clamp_f32(a1, cmin, cmax, ep);
        a2 = conv_ep_act_clamp_f32(a2, cmin, cmax, ep);
        a3 = conv_ep_act_clamp_f32(a3, cmin, cmax, ep);
    }
    out[idx64] = make_float4(a0, a1, a2, a3);
}

extern "C" __global__ void col2im_2d_nhwc_vec2_f64(
    const double2* __restrict__ cols,
    const double2* __restrict__ bias,
    const double2* __restrict__ res,
    const double* __restrict__ clamp_min,
    const double* __restrict__ clamp_max,
    double2* __restrict__ out,
    uint64_t total_vec,
    Col2Im2DNCHWSpec s,
    ConvEpilogueSpec ep
) {
    uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx64 >= total_vec) return;
    uint32_t c_vec = s.c_out >> 1;
    uint32_t c, ow, oh, b;
    if (idx64 <= 0xFFFFFFFFULL) {
        uint32_t idx = static_cast<uint32_t>(idx64);
        uint32_t t0 = idx / c_vec;
        c = idx - t0 * c_vec;
        uint32_t t1 = t0 / s.out_w;
        ow = t0 - t1 * s.out_w;
        b = t1 / s.out_h;
        oh = t1 - b * s.out_h;
    } else {
        uint64_t t0 = idx64 / c_vec;
        c = static_cast<uint32_t>(idx64 - t0 * c_vec);
        uint64_t t1 = t0 / s.out_w;
        ow = static_cast<uint32_t>(t0 - t1 * s.out_w);
        uint64_t b64 = t1 / s.out_h;
        b = static_cast<uint32_t>(b64);
        oh = static_cast<uint32_t>(t1 - b64 * s.out_h);
    }
    int32_t dh = static_cast<int32_t>(s.in_dil_h);
    int32_t dw = static_cast<int32_t>(s.in_dil_w);
    int32_t diff_h = static_cast<int32_t>(oh) - s.pad_h;
    int32_t rem_h = diff_h % dh;
    if (rem_h < 0) rem_h += dh;
    uint32_t kh0 = (rem_h == 0) ? 0U : static_cast<uint32_t>(dh - rem_h);
    int32_t ih0 = (diff_h + static_cast<int32_t>(kh0)) / dh;
    int32_t diff_w = static_cast<int32_t>(ow) - s.pad_w;
    int32_t rem_w = diff_w % dw;
    if (rem_w < 0) rem_w += dw;
    uint32_t kw0 = (rem_w == 0) ? 0U : static_cast<uint32_t>(dw - rem_w);
    int32_t iw0_init = (diff_w + static_cast<int32_t>(kw0)) / dw;
    int32_t in_h_i = static_cast<int32_t>(s.in_h);
    int32_t in_w_i = static_cast<int32_t>(s.in_w);
    uint64_t kw_stride = static_cast<uint64_t>(c_vec);
    uint64_t kh_stride = static_cast<uint64_t>(s.k_w) * kw_stride;
    uint64_t iw_stride = static_cast<uint64_t>(s.k_h) * kh_stride;
    uint64_t ih_stride = static_cast<uint64_t>(s.in_w) * iw_stride;
    uint64_t b_base = static_cast<uint64_t>(b) * s.in_h * ih_stride + c;
    double a0 = 0.0, a1 = 0.0;
    for (uint32_t kh = kh0; kh < s.k_h; kh += s.in_dil_h, ++ih0) {
        if (ih0 < 0 || ih0 >= in_h_i) continue;
        uint64_t row_base = b_base + static_cast<uint64_t>(ih0) * ih_stride
                          + static_cast<uint64_t>(kh) * kh_stride;
        int32_t iw0 = iw0_init;
        for (uint32_t kw = kw0; kw < s.k_w; kw += s.in_dil_w, ++iw0) {
            if (iw0 >= 0 && iw0 < in_w_i) {
                double2 v = cols[row_base + static_cast<uint64_t>(iw0) * iw_stride
                                 + static_cast<uint64_t>(kw) * kw_stride];
                a0 += v.x;
                a1 += v.y;
            }
        }
    }
    if (ep.flags & CONV_EP_BIAS) {
        double2 bv = bias[c];
        a0 += bv.x; a1 += bv.y;
    }
    if (ep.flags & CONV_EP_RES) {
        double2 rv = res[idx64];
        a0 += rv.x; a1 += rv.y;
    }
    if ((ep.flags & CONV_EP_CLAMP) || ep.act != 0U) {
        double cmin = (ep.flags & CONV_EP_CLAMP) ? clamp_min[0] : 0.0;
        double cmax = (ep.flags & CONV_EP_CLAMP) ? clamp_max[0] : 0.0;
        a0 = conv_ep_act_clamp_f64(a0, cmin, cmax, ep);
        a1 = conv_ep_act_clamp_f64(a1, cmin, cmax, ep);
    }
    out[idx64] = make_double2(a0, a1);
}

template <bool IS_BF16>
__device__ __forceinline__ void col2im_2d_nhwc_vec8_half_impl(
    const uint4* __restrict__ cols,
    const uint4* __restrict__ bias,
    const uint4* __restrict__ res,
    const uint16_t* __restrict__ clamp_min,
    const uint16_t* __restrict__ clamp_max,
    uint4* __restrict__ out,
    uint64_t total_vec,
    Col2Im2DNCHWSpec s,
    ConvEpilogueSpec ep
) {
    uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx64 >= total_vec) return;
    uint32_t c_vec = s.c_out >> 3;
    uint32_t c, ow, oh, b;
    if (idx64 <= 0xFFFFFFFFULL) {
        uint32_t idx = static_cast<uint32_t>(idx64);
        uint32_t t0 = idx / c_vec;
        c = idx - t0 * c_vec;
        uint32_t t1 = t0 / s.out_w;
        ow = t0 - t1 * s.out_w;
        b = t1 / s.out_h;
        oh = t1 - b * s.out_h;
    } else {
        uint64_t t0 = idx64 / c_vec;
        c = static_cast<uint32_t>(idx64 - t0 * c_vec);
        uint64_t t1 = t0 / s.out_w;
        ow = static_cast<uint32_t>(t0 - t1 * s.out_w);
        uint64_t b64 = t1 / s.out_h;
        b = static_cast<uint32_t>(b64);
        oh = static_cast<uint32_t>(t1 - b64 * s.out_h);
    }
    int32_t dh = static_cast<int32_t>(s.in_dil_h);
    int32_t dw = static_cast<int32_t>(s.in_dil_w);
    int32_t diff_h = static_cast<int32_t>(oh) - s.pad_h;
    int32_t rem_h = diff_h % dh;
    if (rem_h < 0) rem_h += dh;
    uint32_t kh0 = (rem_h == 0) ? 0U : static_cast<uint32_t>(dh - rem_h);
    int32_t ih0 = (diff_h + static_cast<int32_t>(kh0)) / dh;
    int32_t diff_w = static_cast<int32_t>(ow) - s.pad_w;
    int32_t rem_w = diff_w % dw;
    if (rem_w < 0) rem_w += dw;
    uint32_t kw0 = (rem_w == 0) ? 0U : static_cast<uint32_t>(dw - rem_w);
    int32_t iw0_init = (diff_w + static_cast<int32_t>(kw0)) / dw;
    int32_t in_h_i = static_cast<int32_t>(s.in_h);
    int32_t in_w_i = static_cast<int32_t>(s.in_w);
    uint64_t kw_stride = static_cast<uint64_t>(c_vec);
    uint64_t kh_stride = static_cast<uint64_t>(s.k_w) * kw_stride;
    uint64_t iw_stride = static_cast<uint64_t>(s.k_h) * kh_stride;
    uint64_t ih_stride = static_cast<uint64_t>(s.in_w) * iw_stride;
    uint64_t b_base = static_cast<uint64_t>(b) * s.in_h * ih_stride + c;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t kh = kh0; kh < s.k_h; kh += s.in_dil_h, ++ih0) {
        if (ih0 < 0 || ih0 >= in_h_i) continue;
        uint64_t row_base = b_base + static_cast<uint64_t>(ih0) * ih_stride
                          + static_cast<uint64_t>(kh) * kh_stride;
        int32_t iw0 = iw0_init;
        for (uint32_t kw = kw0; kw < s.k_w; kw += s.in_dil_w, ++iw0) {
            if (iw0 >= 0 && iw0 < in_w_i) {
                uint4 v_raw = cols[row_base + static_cast<uint64_t>(iw0) * iw_stride
                                   + static_cast<uint64_t>(kw) * kw_stride];
                const uint16_t* vp = reinterpret_cast<const uint16_t*>(&v_raw);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[j] += IS_BF16 ? bf16_to_f32(vp[j]) : f16_to_f32(vp[j]);
                }
            }
        }
    }
    if (ep.flags & CONV_EP_BIAS) {
        uint4 b_raw = bias[c];
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(&b_raw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] += IS_BF16 ? bf16_to_f32(bp[j]) : f16_to_f32(bp[j]);
    }
    if (ep.flags & CONV_EP_RES) {
        uint4 r_raw = res[idx64];
        const uint16_t* rp = reinterpret_cast<const uint16_t*>(&r_raw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] += IS_BF16 ? bf16_to_f32(rp[j]) : f16_to_f32(rp[j]);
    }
    if ((ep.flags & CONV_EP_CLAMP) || ep.act != 0U) {
        float cmin = (ep.flags & CONV_EP_CLAMP) ? (IS_BF16 ? bf16_to_f32(clamp_min[0]) : f16_to_f32(clamp_min[0])) : 0.0f;
        float cmax = (ep.flags & CONV_EP_CLAMP) ? (IS_BF16 ? bf16_to_f32(clamp_max[0]) : f16_to_f32(clamp_max[0])) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = conv_ep_act_clamp_f32(acc[j], cmin, cmax, ep);
    }
    uint4 out_raw;
    uint16_t* op = reinterpret_cast<uint16_t*>(&out_raw);
    #pragma unroll
    for (int j = 0; j < 8; ++j) op[j] = IS_BF16 ? f32_to_bf16(acc[j]) : f32_to_f16(acc[j]);
    out[idx64] = out_raw;
}

extern "C" __global__ void col2im_2d_nhwc_vec8_f16(
    const uint4* __restrict__ cols, const uint4* __restrict__ bias,
    const uint4* __restrict__ res, const uint16_t* __restrict__ clamp_min,
    const uint16_t* __restrict__ clamp_max, uint4* __restrict__ out,
    uint64_t total_vec, Col2Im2DNCHWSpec s, ConvEpilogueSpec ep
) {
    col2im_2d_nhwc_vec8_half_impl<false>(cols, bias, res, clamp_min, clamp_max, out, total_vec, s, ep);
}

extern "C" __global__ void col2im_2d_nhwc_vec8_bf16(
    const uint4* __restrict__ cols, const uint4* __restrict__ bias,
    const uint4* __restrict__ res, const uint16_t* __restrict__ clamp_min,
    const uint16_t* __restrict__ clamp_max, uint4* __restrict__ out,
    uint64_t total_vec, Col2Im2DNCHWSpec s, ConvEpilogueSpec ep
) {
    col2im_2d_nhwc_vec8_half_impl<true>(cols, bias, res, clamp_min, clamp_max, out, total_vec, s, ep);
}

// ============================================================================
// 1a. Fast 1D NLC Transposed Convolution Col2Im (InputDilation > 1, Stride == 1, KDilation == 1)
//     cols layout: [B, in_s, k_size, c_out] (produced by GEMM input[B*in_s, c_in] @ W[c_in, k_size*c_out])
//     out  layout: [B, out_s, c_out]
//     For each output position o, sums only the ceil(k_size / in_dil) non-zero taps with zero atomics
//     and 100% coalesced channel loads/stores, with optional fused bias, residual, and activation.
// ============================================================================

struct Col2Im1DNLCSpec {
    uint32_t batch;
    uint32_t in_s;
    uint32_t out_s;
    uint32_t c_out;
    uint32_t k_size;
    uint32_t in_dil;
    int32_t  pad_low;
    uint32_t has_bias;
    uint32_t has_res;
    uint32_t act;        // compute.ActivationType: 0=None, 1=ReLU, 4=LeakyReLU, 10=GELUApprox
    double   act_param;  // e.g. LeakyReLU negative slope (exact FP64 precision)
};

__device__ __forceinline__ float col2im_apply_act_f32(float x, uint32_t act, float param) {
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

__device__ __forceinline__ double col2im_apply_act_f64(double x, uint32_t act, double param) {
    if (act == 1U) {
        return x > 0.0 ? x : 0.0;
    }
    if (act == 4U) {
        return x >= 0.0 ? x : x * param;
    }
    if (act == 10U) {
        double inner = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        return 0.5 * x * (1.0 + tanh(inner));
    }
    return x;
}

#define DEFINE_COL2IM_1D_NLC_SCALAR(SUFFIX, T, ACC_T, ZERO_EXPR, LOAD_EXPR, STORE_EXPR, ACT_FN)           \
    extern "C" __global__ void col2im_1d_nlc_##SUFFIX(                                                    \
        const T* __restrict__ cols,                                                                       \
        const T* __restrict__ bias,                                                                       \
        const T* __restrict__ res,                                                                        \
        T* __restrict__ out,                                                                              \
        uint64_t total,                                                                                   \
        Col2Im1DNLCSpec s                                                                                 \
    ) {                                                                                                   \
        uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                    \
        if (idx64 >= total) return;                                                                       \
        uint32_t c, o, b;                                                                                 \
        if (idx64 <= 0xFFFFFFFFULL) {                                                                     \
            uint32_t idx = static_cast<uint32_t>(idx64);                                                  \
            uint32_t bo = idx / s.c_out;                                                                  \
            c = idx - bo * s.c_out;                                                                       \
            b = bo / s.out_s;                                                                             \
            o = bo - b * s.out_s;                                                                         \
        } else {                                                                                          \
            uint64_t bo64 = idx64 / s.c_out;                                                              \
            c = static_cast<uint32_t>(idx64 - bo64 * s.c_out);                                            \
            uint64_t b64 = bo64 / s.out_s;                                                                \
            b = static_cast<uint32_t>(b64);                                                               \
            o = static_cast<uint32_t>(bo64 - b64 * s.out_s);                                              \
        }                                                                                                 \
        int32_t in_dil_i = static_cast<int32_t>(s.in_dil);                                                \
        int32_t diff = static_cast<int32_t>(o) - s.pad_low;                                               \
        int32_t rem = diff % in_dil_i;                                                                    \
        if (rem < 0) rem += in_dil_i;                                                                     \
        uint32_t k0 = (rem == 0) ? 0U : static_cast<uint32_t>(in_dil_i - rem);                            \
        int32_t t0 = (diff + static_cast<int32_t>(k0)) / in_dil_i;                                        \
        uint64_t t_stride = static_cast<uint64_t>(s.k_size) * s.c_out;                                    \
        uint64_t batch_base = static_cast<uint64_t>(b) * s.in_s * t_stride + c;                           \
        int32_t in_s_i = static_cast<int32_t>(s.in_s);                                                    \
        ACC_T acc = ZERO_EXPR;                                                                            \
        for (uint32_t k = k0; k < s.k_size; k += s.in_dil, ++t0) {                                        \
            if (t0 >= 0 && t0 < in_s_i) {                                                                 \
                acc += LOAD_EXPR(cols[batch_base + static_cast<uint64_t>(t0) * t_stride +                 \
                                      static_cast<uint64_t>(k) * s.c_out]);                               \
            }                                                                                             \
        }                                                                                                 \
        if (s.has_bias) acc += LOAD_EXPR(bias[c]);                                                        \
        if (s.has_res) acc += LOAD_EXPR(res[idx64]);                                                      \
        if (s.act != 0U) acc = ACT_FN(acc, s.act, static_cast<ACC_T>(s.act_param));                       \
        out[idx64] = STORE_EXPR(acc);                                                                     \
    }

DEFINE_COL2IM_1D_NLC_SCALAR(f32,  float,    float,  0.0f, (float),     (float),     col2im_apply_act_f32)
DEFINE_COL2IM_1D_NLC_SCALAR(f64,  double,   double, 0.0,  (double),    (double),    col2im_apply_act_f64)
DEFINE_COL2IM_1D_NLC_SCALAR(f16,  uint16_t, float,  0.0f, f16_to_f32,  f32_to_f16,  col2im_apply_act_f32)
DEFINE_COL2IM_1D_NLC_SCALAR(bf16, uint16_t, float,  0.0f, bf16_to_f32, f32_to_bf16, col2im_apply_act_f32)

extern "C" __global__ void col2im_1d_nlc_vec4_f32(
    const float4* __restrict__ cols,
    const float4* __restrict__ bias,
    const float4* __restrict__ res,
    float4* __restrict__ out,
    uint64_t total_vec4,
    Col2Im1DNLCSpec s
) {
    uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx64 >= total_vec4) return;
    uint32_t c_vec = s.c_out >> 2;
    uint32_t c, o, b;
    if (idx64 <= 0xFFFFFFFFULL) {
        uint32_t idx = static_cast<uint32_t>(idx64);
        uint32_t bo = idx / c_vec;
        c = idx - bo * c_vec;
        b = bo / s.out_s;
        o = bo - b * s.out_s;
    } else {
        uint64_t bo64 = idx64 / c_vec;
        c = static_cast<uint32_t>(idx64 - bo64 * c_vec);
        uint64_t b64 = bo64 / s.out_s;
        b = static_cast<uint32_t>(b64);
        o = static_cast<uint32_t>(bo64 - b64 * s.out_s);
    }
    int32_t in_dil_i = static_cast<int32_t>(s.in_dil);
    int32_t diff = static_cast<int32_t>(o) - s.pad_low;
    int32_t rem = diff % in_dil_i;
    if (rem < 0) rem += in_dil_i;
    uint32_t k0 = (rem == 0) ? 0U : static_cast<uint32_t>(in_dil_i - rem);
    int32_t t0 = (diff + static_cast<int32_t>(k0)) / in_dil_i;
    uint64_t t_stride = static_cast<uint64_t>(s.k_size) * c_vec;
    uint64_t batch_base = static_cast<uint64_t>(b) * s.in_s * t_stride + c;
    int32_t in_s_i = static_cast<int32_t>(s.in_s);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t k = k0; k < s.k_size; k += s.in_dil, ++t0) {
        if (t0 >= 0 && t0 < in_s_i) {
            float4 v = cols[batch_base + static_cast<uint64_t>(t0) * t_stride + static_cast<uint64_t>(k) * c_vec];
            a0 += v.x;
            a1 += v.y;
            a2 += v.z;
            a3 += v.w;
        }
    }
    if (s.has_bias) {
        float4 bv = bias[c];
        a0 += bv.x;
        a1 += bv.y;
        a2 += bv.z;
        a3 += bv.w;
    }
    if (s.has_res) {
        float4 rv = res[idx64];
        a0 += rv.x;
        a1 += rv.y;
        a2 += rv.z;
        a3 += rv.w;
    }
    if (s.act != 0U) {
        float ap = static_cast<float>(s.act_param);
        a0 = col2im_apply_act_f32(a0, s.act, ap);
        a1 = col2im_apply_act_f32(a1, s.act, ap);
        a2 = col2im_apply_act_f32(a2, s.act, ap);
        a3 = col2im_apply_act_f32(a3, s.act, ap);
    }
    out[idx64] = make_float4(a0, a1, a2, a3);
}

// ============================================================================
// 1b. Direct 1D Depthwise Channels-Last Convolution: [B, in_s, C] * K -> [B, out_s, C]
//     Zero im2col scratch, 100% coalesced across channels C, FP32/FP64 accumulation.
// ============================================================================

struct Conv1DDepthwiseSpec {
    uint64_t k_sp_stride;
    uint64_t k_chan_stride;
    uint32_t batch;
    uint32_t in_s;
    uint32_t out_s;
    uint32_t channels;
    uint32_t k_size;
    uint32_t stride;
    int32_t  pad_low;
    uint32_t in_dil;
    uint32_t k_dil;
    uint32_t act;
};

#define DEFINE_CONV1D_DEPTHWISE_SCALAR(SUFFIX, IN_T, ACC_T, ZERO_EXPR, LOAD_EXPR, STORE_EXPR, FMA_EXPR, ACT_FN)  \
    extern "C" __global__ void conv1d_depthwise_##SUFFIX(                                                \
        const IN_T* __restrict__ in,                                                                     \
        const IN_T* __restrict__ kernel,                                                                 \
        IN_T* __restrict__ out,                                                                          \
        uint64_t total,                                                                                  \
        Conv1DDepthwiseSpec s                                                                            \
    ) {                                                                                                  \
        uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                   \
        if (idx64 >= total) return;                                                                      \
        uint32_t c, os, b;                                                                               \
        if (idx64 <= 0xFFFFFFFFULL) {                                                                    \
            uint32_t idx = static_cast<uint32_t>(idx64);                                                 \
            uint32_t bs = idx / s.channels;                                                              \
            c = idx - bs * s.channels;                                                                   \
            b = bs / s.out_s;                                                                            \
            os = bs - b * s.out_s;                                                                       \
        } else {                                                                                         \
            uint64_t bs64 = idx64 / s.channels;                                                          \
            c = static_cast<uint32_t>(idx64 - bs64 * s.channels);                                        \
            uint64_t b64 = bs64 / s.out_s;                                                               \
            b = static_cast<uint32_t>(b64);                                                              \
            os = static_cast<uint32_t>(bs64 - b64 * s.out_s);                                            \
        }                                                                                                \
        uint64_t in_batch_base = static_cast<uint64_t>(b) * s.in_s * s.channels + c;                     \
        uint64_t k_base = static_cast<uint64_t>(c) * s.k_chan_stride;                                    \
        int32_t base_pos = static_cast<int32_t>(os * s.stride) - s.pad_low;                              \
        ACC_T acc = ZERO_EXPR;                                                                           \
        if (s.in_dil == 1U) {                                                                            \
            int32_t in_s_i = static_cast<int32_t>(s.in_s);                                               \
            for (uint32_t k = 0U; k < s.k_size; ++k) {                                                   \
                int32_t pos = base_pos + static_cast<int32_t>(k * s.k_dil);                              \
                if (pos >= 0 && pos < in_s_i) {                                                          \
                    ACC_T iv = LOAD_EXPR(in[in_batch_base + static_cast<uint64_t>(pos) * s.channels]);   \
                    ACC_T kv = LOAD_EXPR(kernel[k_base + static_cast<uint64_t>(k) * s.k_sp_stride]);     \
                    acc = FMA_EXPR(iv, kv, acc);                                                         \
                }                                                                                        \
            }                                                                                            \
        } else {                                                                                         \
            int32_t dil_in = static_cast<int32_t>((s.in_s - 1U) * s.in_dil + 1U);                        \
            for (uint32_t k = 0U; k < s.k_size; ++k) {                                                   \
                int32_t pos = base_pos + static_cast<int32_t>(k * s.k_dil);                              \
                if (pos >= 0 && pos < dil_in && (static_cast<uint32_t>(pos) % s.in_dil) == 0U) {         \
                    uint32_t ipos = static_cast<uint32_t>(pos) / s.in_dil;                               \
                    ACC_T iv = LOAD_EXPR(in[in_batch_base + static_cast<uint64_t>(ipos) * s.channels]);  \
                    ACC_T kv = LOAD_EXPR(kernel[k_base + static_cast<uint64_t>(k) * s.k_sp_stride]);     \
                    acc = FMA_EXPR(iv, kv, acc);                                                         \
                }                                                                                        \
            }                                                                                            \
        }                                                                                                \
        if (s.act != 0U) acc = ACT_FN(acc, s.act, ZERO_EXPR);                                            \
        out[idx64] = STORE_EXPR(acc);                                                                    \
    }

DEFINE_CONV1D_DEPTHWISE_SCALAR(f32,  float,    float,  0.0f, (float),     (float),     fmaf, conv_ep_apply_act_f32)
DEFINE_CONV1D_DEPTHWISE_SCALAR(f64,  double,   double, 0.0,  (double),    (double),    fma,  conv_ep_apply_act_f64)
DEFINE_CONV1D_DEPTHWISE_SCALAR(f16,  uint16_t, float,  0.0f, f16_to_f32,  f32_to_f16,  fmaf, conv_ep_apply_act_f32)
DEFINE_CONV1D_DEPTHWISE_SCALAR(bf16, uint16_t, float,  0.0f, bf16_to_f32, f32_to_bf16, fmaf, conv_ep_apply_act_f32)

// 128-bit vectorized 1D depthwise channels-last convolution (k_chan_stride == 1, in_dil == 1).
extern "C" __global__ void conv1d_depthwise_vec4_f32(
    const float4* __restrict__ in,
    const float4* __restrict__ kernel,
    float4* __restrict__ out,
    uint64_t total_vec,
    Conv1DDepthwiseSpec s
) {
    uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx64 >= total_vec) return;
    uint32_t c_vec = s.channels >> 2;
    uint64_t k_sp_vec = s.k_sp_stride >> 2;
    uint32_t c, os, b;
    if (idx64 <= 0xFFFFFFFFULL) {
        uint32_t idx = static_cast<uint32_t>(idx64);
        uint32_t bs = idx / c_vec;
        c = idx - bs * c_vec;
        b = bs / s.out_s;
        os = bs - b * s.out_s;
    } else {
        uint64_t bs64 = idx64 / c_vec;
        c = static_cast<uint32_t>(idx64 - bs64 * c_vec);
        uint64_t b64 = bs64 / s.out_s;
        b = static_cast<uint32_t>(b64);
        os = static_cast<uint32_t>(bs64 - b64 * s.out_s);
    }
    uint64_t in_batch_base = static_cast<uint64_t>(b) * s.in_s * c_vec + c;
    int32_t base_pos = static_cast<int32_t>(os * s.stride) - s.pad_low;
    int32_t in_s_i = static_cast<int32_t>(s.in_s);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll 4
    for (uint32_t k = 0U; k < s.k_size; ++k) {
        int32_t pos = base_pos + static_cast<int32_t>(k * s.k_dil);
        if (pos >= 0 && pos < in_s_i) {
            float4 iv = in[in_batch_base + static_cast<uint64_t>(pos) * c_vec];
            float4 kv = kernel[static_cast<uint64_t>(k) * k_sp_vec + c];
            a0 = fmaf(iv.x, kv.x, a0);
            a1 = fmaf(iv.y, kv.y, a1);
            a2 = fmaf(iv.z, kv.z, a2);
            a3 = fmaf(iv.w, kv.w, a3);
        }
    }
    if (s.act != 0U) {
        a0 = conv_ep_apply_act_f32(a0, s.act, 0.0f);
        a1 = conv_ep_apply_act_f32(a1, s.act, 0.0f);
        a2 = conv_ep_apply_act_f32(a2, s.act, 0.0f);
        a3 = conv_ep_apply_act_f32(a3, s.act, 0.0f);
    }
    out[idx64] = make_float4(a0, a1, a2, a3);
}

extern "C" __global__ void conv1d_depthwise_vec2_f64(
    const double2* __restrict__ in,
    const double2* __restrict__ kernel,
    double2* __restrict__ out,
    uint64_t total_vec,
    Conv1DDepthwiseSpec s
) {
    uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx64 >= total_vec) return;
    uint32_t c_vec = s.channels >> 1;
    uint64_t k_sp_vec = s.k_sp_stride >> 1;
    uint32_t c, os, b;
    if (idx64 <= 0xFFFFFFFFULL) {
        uint32_t idx = static_cast<uint32_t>(idx64);
        uint32_t bs = idx / c_vec;
        c = idx - bs * c_vec;
        b = bs / s.out_s;
        os = bs - b * s.out_s;
    } else {
        uint64_t bs64 = idx64 / c_vec;
        c = static_cast<uint32_t>(idx64 - bs64 * c_vec);
        uint64_t b64 = bs64 / s.out_s;
        b = static_cast<uint32_t>(b64);
        os = static_cast<uint32_t>(bs64 - b64 * s.out_s);
    }
    uint64_t in_batch_base = static_cast<uint64_t>(b) * s.in_s * c_vec + c;
    int32_t base_pos = static_cast<int32_t>(os * s.stride) - s.pad_low;
    int32_t in_s_i = static_cast<int32_t>(s.in_s);
    double a0 = 0.0, a1 = 0.0;
    #pragma unroll 4
    for (uint32_t k = 0U; k < s.k_size; ++k) {
        int32_t pos = base_pos + static_cast<int32_t>(k * s.k_dil);
        if (pos >= 0 && pos < in_s_i) {
            double2 iv = in[in_batch_base + static_cast<uint64_t>(pos) * c_vec];
            double2 kv = kernel[static_cast<uint64_t>(k) * k_sp_vec + c];
            a0 = fma(iv.x, kv.x, a0);
            a1 = fma(iv.y, kv.y, a1);
        }
    }
    if (s.act != 0U) {
        a0 = conv_ep_apply_act_f64(a0, s.act, 0.0);
        a1 = conv_ep_apply_act_f64(a1, s.act, 0.0);
    }
    out[idx64] = make_double2(a0, a1);
}

template <bool IS_BF16>
__device__ __forceinline__ void conv1d_depthwise_vec8_half_impl(
    const uint4* __restrict__ in,
    const uint4* __restrict__ kernel,
    uint4* __restrict__ out,
    uint64_t total_vec,
    Conv1DDepthwiseSpec s
) {
    uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx64 >= total_vec) return;
    uint32_t c_vec = s.channels >> 3;
    uint64_t k_sp_vec = s.k_sp_stride >> 3;
    uint32_t c, os, b;
    if (idx64 <= 0xFFFFFFFFULL) {
        uint32_t idx = static_cast<uint32_t>(idx64);
        uint32_t bs = idx / c_vec;
        c = idx - bs * c_vec;
        b = bs / s.out_s;
        os = bs - b * s.out_s;
    } else {
        uint64_t bs64 = idx64 / c_vec;
        c = static_cast<uint32_t>(idx64 - bs64 * c_vec);
        uint64_t b64 = bs64 / s.out_s;
        b = static_cast<uint32_t>(b64);
        os = static_cast<uint32_t>(bs64 - b64 * s.out_s);
    }
    uint64_t in_batch_base = static_cast<uint64_t>(b) * s.in_s * c_vec + c;
    int32_t base_pos = static_cast<int32_t>(os * s.stride) - s.pad_low;
    int32_t in_s_i = static_cast<int32_t>(s.in_s);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 4
    for (uint32_t k = 0U; k < s.k_size; ++k) {
        int32_t pos = base_pos + static_cast<int32_t>(k * s.k_dil);
        if (pos >= 0 && pos < in_s_i) {
            uint4 iv = in[in_batch_base + static_cast<uint64_t>(pos) * c_vec];
            uint4 kv = kernel[static_cast<uint64_t>(k) * k_sp_vec + c];
            const uint16_t* ip = reinterpret_cast<const uint16_t*>(&iv);
            const uint16_t* kp = reinterpret_cast<const uint16_t*>(&kv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float ivf = IS_BF16 ? bf16_to_f32(ip[j]) : f16_to_f32(ip[j]);
                float kvf = IS_BF16 ? bf16_to_f32(kp[j]) : f16_to_f32(kp[j]);
                acc[j] = fmaf(ivf, kvf, acc[j]);
            }
        }
    }
    if (s.act != 0U) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j] = conv_ep_apply_act_f32(acc[j], s.act, 0.0f);
        }
    }
    uint4 ov;
    uint16_t* op = reinterpret_cast<uint16_t*>(&ov);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        op[j] = IS_BF16 ? f32_to_bf16(acc[j]) : f32_to_f16(acc[j]);
    }
    out[idx64] = ov;
}

extern "C" __global__ void conv1d_depthwise_vec8_f16(
    const uint4* __restrict__ in, const uint4* __restrict__ kernel, uint4* __restrict__ out,
    uint64_t total_vec, Conv1DDepthwiseSpec s
) {
    conv1d_depthwise_vec8_half_impl<false>(in, kernel, out, total_vec, s);
}

extern "C" __global__ void conv1d_depthwise_vec8_bf16(
    const uint4* __restrict__ in, const uint4* __restrict__ kernel, uint4* __restrict__ out,
    uint64_t total_vec, Conv1DDepthwiseSpec s
) {
    conv1d_depthwise_vec8_half_impl<true>(in, kernel, out, total_vec, s);
}

// ============================================================================
// 1c. Direct 2D Depthwise Convolution (NCHW & NHWC, zero im2col, zero transpose)
//     Supports Float32, Float64, Float16, BFloat16, and Int32, arbitrary kH x kW,
//     strides, padding, kernel dilations, arbitrary kernel layouts, and depth
//     multipliers (c_out = c_in * mult).
// ============================================================================

struct Conv2DDepthwiseSpec {
    uint64_t k_sp_h_stride;
    uint64_t k_sp_w_stride;
    uint64_t k_chan_stride;
    uint32_t batch;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t c_in;
    uint32_t c_out;
    uint32_t mult;
    uint32_t k_h;
    uint32_t k_w;
    uint32_t stride_h;
    uint32_t stride_w;
    int32_t  pad_h;
    int32_t  pad_w;
    uint32_t k_dil_h;
    uint32_t k_dil_w;
};

template <int MODE> struct DW2DTraits;
template <> struct DW2DTraits<0> { // Float32
    using T = float;
    using AccT = float;
    static __device__ __forceinline__ AccT zero() { return 0.0f; }
    static __device__ __forceinline__ AccT load(T v) { return v; }
    static __device__ __forceinline__ T store(AccT v) { return v; }
    static __device__ __forceinline__ AccT fma_op(AccT a, AccT b, AccT c) { return fmaf(a, b, c); }
};
template <> struct DW2DTraits<1> { // Float64
    using T = double;
    using AccT = double;
    static __device__ __forceinline__ AccT zero() { return 0.0; }
    static __device__ __forceinline__ AccT load(T v) { return v; }
    static __device__ __forceinline__ T store(AccT v) { return v; }
    static __device__ __forceinline__ AccT fma_op(AccT a, AccT b, AccT c) { return fma(a, b, c); }
};
template <> struct DW2DTraits<2> { // Float16
    using T = uint16_t;
    using AccT = float;
    static __device__ __forceinline__ AccT zero() { return 0.0f; }
    static __device__ __forceinline__ AccT load(T v) { return f16_to_f32(v); }
    static __device__ __forceinline__ T store(AccT v) { return f32_to_f16(v); }
    static __device__ __forceinline__ AccT fma_op(AccT a, AccT b, AccT c) { return fmaf(a, b, c); }
};
template <> struct DW2DTraits<3> { // BFloat16
    using T = uint16_t;
    using AccT = float;
    static __device__ __forceinline__ AccT zero() { return 0.0f; }
    static __device__ __forceinline__ AccT load(T v) { return bf16_to_f32(v); }
    static __device__ __forceinline__ T store(AccT v) { return f32_to_bf16(v); }
    static __device__ __forceinline__ AccT fma_op(AccT a, AccT b, AccT c) { return fmaf(a, b, c); }
};
template <> struct DW2DTraits<4> { // Int32
    using T = int32_t;
    using AccT = int32_t;
    static __device__ __forceinline__ AccT zero() { return 0; }
    static __device__ __forceinline__ AccT load(T v) { return v; }
    static __device__ __forceinline__ T store(AccT v) { return v; }
    static __device__ __forceinline__ AccT fma_op(AccT a, AccT b, AccT c) { return a * b + c; }
};

template <int MODE> struct DW2DEpilogue {
    using Tr = DW2DTraits<MODE>;
    using T = typename Tr::T;
    using AccT = typename Tr::AccT;
    static __device__ __forceinline__ AccT apply(AccT v, AccT bval, const T* __restrict__ res, uint64_t pos, AccT cmin, AccT cmax, const ConvEpilogueSpec& ep) {
        if (ep.flags & CONV_EP_BIAS) v += bval;
        if (ep.flags & CONV_EP_RES) v += Tr::load(res[pos]);
        return conv_ep_act_clamp_f32(v, cmin, cmax, ep);
    }
};
template <> struct DW2DEpilogue<1> { // Float64
    using Tr = DW2DTraits<1>;
    using T = double;
    using AccT = double;
    static __device__ __forceinline__ AccT apply(AccT v, AccT bval, const T* __restrict__ res, uint64_t pos, AccT cmin, AccT cmax, const ConvEpilogueSpec& ep) {
        if (ep.flags & CONV_EP_BIAS) v += bval;
        if (ep.flags & CONV_EP_RES) v += res[pos];
        return conv_ep_act_clamp_f64(v, cmin, cmax, ep);
    }
};
template <> struct DW2DEpilogue<4> { // Int32 (no float epilogue)
    using T = int32_t;
    using AccT = int32_t;
    static __device__ __forceinline__ AccT apply(AccT v, AccT, const T*, uint64_t, AccT, AccT, const ConvEpilogueSpec&) {
        return v;
    }
};

template <int MODE, uint32_t K>
__device__ __forceinline__ void dw2d_nchw_smem_fixed_k_r4(
    const typename DW2DTraits<MODE>::AccT* __restrict__ smem_in,
    const typename DW2DTraits<MODE>::AccT* __restrict__ smem_k,
    uint32_t smem_w, uint32_t tx, uint32_t ty,
    typename DW2DTraits<MODE>::AccT& acc0,
    typename DW2DTraits<MODE>::AccT& acc1,
    typename DW2DTraits<MODE>::AccT& acc2,
    typename DW2DTraits<MODE>::AccT& acc3
) {
    using Tr = DW2DTraits<MODE>;
    using AccT = typename Tr::AccT;
    uint32_t y_base = ty * 4U;
    #pragma unroll
    for (uint32_t kw = 0U; kw < K; ++kw) {
        const AccT* col = smem_in + y_base * smem_w + tx + kw;
        AccT x[K + 3U];
        #pragma unroll
        for (uint32_t r = 0U; r < K + 3U; ++r) {
            x[r] = col[r * smem_w];
        }
        #pragma unroll
        for (uint32_t kh = 0U; kh < K; ++kh) {
            AccT w = smem_k[kh * K + kw];
            acc0 = Tr::fma_op(x[kh + 0U], w, acc0);
            acc1 = Tr::fma_op(x[kh + 1U], w, acc1);
            acc2 = Tr::fma_op(x[kh + 2U], w, acc2);
            acc3 = Tr::fma_op(x[kh + 3U], w, acc3);
        }
    }
}

// Shared-memory tiled 2D NCHW depthwise kernel with R=4 consecutive vertical rows/thread:
// blockDim = (TW, TY, 1) where TW in {16, 32} and TY in [2..8], computing a TW x (4*TY) output tile.
// Coalesced zero-division 2D cooperative loader + vertical sliding-window register reuse for
// K=3/5/7 cuts shared-memory loads by 2.0-2.8x and covers 7x7/9x9/14x14/18x18/28x28/56x56+.
// Dynamic shared memory = (smem_h * smem_w + k_h * k_w) * sizeof(AccT).
template <int MODE>
__device__ __forceinline__ void conv2d_depthwise_nchw_smem_impl(
    const typename DW2DTraits<MODE>::T* __restrict__ in,
    const typename DW2DTraits<MODE>::T* __restrict__ kernel,
    const typename DW2DTraits<MODE>::T* __restrict__ bias,
    const typename DW2DTraits<MODE>::T* __restrict__ res,
    const typename DW2DTraits<MODE>::T* __restrict__ clamp_min,
    const typename DW2DTraits<MODE>::T* __restrict__ clamp_max,
    typename DW2DTraits<MODE>::T* __restrict__ out,
    Conv2DDepthwiseSpec s,
    ConvEpilogueSpec ep
) {
    using Tr = DW2DTraits<MODE>;
    using AccT = typename Tr::AccT;
    extern __shared__ uint64_t dw2d_smem_raw[];
    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t tw = blockDim.x;
    uint32_t ty_dim = blockDim.y;
    uint32_t block_threads = tw * ty_dim;
    uint32_t tid = ty * tw + tx;
    uint32_t tile_w = tw;
    uint32_t tile_h = ty_dim * 4U;
    uint32_t tile_ox = blockIdx.x * tile_w;
    uint32_t tile_oy = blockIdx.y * tile_h;
    uint32_t smem_w = (tile_w - 1U) * s.stride_w + (s.k_w - 1U) * s.k_dil_w + 1U;
    uint32_t smem_h = (tile_h - 1U) * s.stride_h + (s.k_h - 1U) * s.k_dil_h + 1U;
    uint32_t smem_in_elems = smem_h * smem_w;
    uint32_t k_elems = s.k_h * s.k_w;
    AccT* smem_in = reinterpret_cast<AccT*>(dw2d_smem_raw);
    AccT* smem_k = smem_in + smem_in_elems;
    int32_t base_ih = static_cast<int32_t>(tile_oy * s.stride_h) - s.pad_h;
    int32_t base_iw = static_cast<int32_t>(tile_ox * s.stride_w) - s.pad_w;
    int32_t in_h_i = static_cast<int32_t>(s.in_h);
    int32_t in_w_i = static_cast<int32_t>(s.in_w);
    uint64_t in_plane_sz = static_cast<uint64_t>(s.in_h) * s.in_w;
    uint64_t out_plane_sz = static_cast<uint64_t>(s.out_h) * s.out_w;
    uint32_t bc_total = s.batch * s.c_out;
    uint32_t ox = tile_ox + tx;
    uint32_t oy0 = tile_oy + ty * 4U;
    for (uint32_t bc = blockIdx.z; bc < bc_total; bc += gridDim.z) {
        uint32_t b = bc / s.c_out;
        uint32_t co = bc - b * s.c_out;
        uint32_t ci = (s.mult == 1U) ? co : (co / s.mult);
        uint64_t in_plane = (static_cast<uint64_t>(b) * s.c_in + ci) * in_plane_sz;
        uint64_t k_base = static_cast<uint64_t>(co) * s.k_chan_stride;
        // Coalesced zero-division 2D cooperative tile load.
        for (uint32_t sh = ty; sh < smem_h; sh += ty_dim) {
            int32_t ih = base_ih + static_cast<int32_t>(sh);
            bool h_ok = (ih >= 0 && ih < in_h_i);
            uint64_t row_off = h_ok ? (in_plane + static_cast<uint64_t>(ih) * s.in_w) : 0ULL;
            AccT* dst_row = smem_in + sh * smem_w;
            for (uint32_t sw = tx; sw < smem_w; sw += tw) {
                int32_t iw = base_iw + static_cast<int32_t>(sw);
                AccT v = Tr::zero();
                if (h_ok && iw >= 0 && iw < in_w_i) {
                    v = Tr::load(in[row_off + static_cast<uint64_t>(iw)]);
                }
                dst_row[sw] = v;
            }
        }
        for (uint32_t i = tid; i < k_elems; i += block_threads) {
            uint32_t kh = i / s.k_w;
            uint32_t kw = i - kh * s.k_w;
            smem_k[i] = Tr::load(kernel[k_base + static_cast<uint64_t>(kh) * s.k_sp_h_stride +
                                        static_cast<uint64_t>(kw) * s.k_sp_w_stride]);
        }
        __syncthreads();
        AccT acc0 = Tr::zero();
        AccT acc1 = Tr::zero();
        AccT acc2 = Tr::zero();
        AccT acc3 = Tr::zero();
        if (s.stride_h == 1U && s.stride_w == 1U && s.k_dil_h == 1U && s.k_dil_w == 1U) {
            if (s.k_h == 3U && s.k_w == 3U) {
                dw2d_nchw_smem_fixed_k_r4<MODE, 3U>(smem_in, smem_k, smem_w, tx, ty, acc0, acc1, acc2, acc3);
            } else if (s.k_h == 5U && s.k_w == 5U) {
                dw2d_nchw_smem_fixed_k_r4<MODE, 5U>(smem_in, smem_k, smem_w, tx, ty, acc0, acc1, acc2, acc3);
            } else if (s.k_h == 7U && s.k_w == 7U) {
                dw2d_nchw_smem_fixed_k_r4<MODE, 7U>(smem_in, smem_k, smem_w, tx, ty, acc0, acc1, acc2, acc3);
            } else {
                uint32_t y_base = ty * 4U;
                for (uint32_t kh = 0U; kh < s.k_h; ++kh) {
                    const AccT* r0 = smem_in + (y_base + 0U + kh) * smem_w + tx;
                    const AccT* r1 = smem_in + (y_base + 1U + kh) * smem_w + tx;
                    const AccT* r2 = smem_in + (y_base + 2U + kh) * smem_w + tx;
                    const AccT* r3 = smem_in + (y_base + 3U + kh) * smem_w + tx;
                    const AccT* wk = smem_k + kh * s.k_w;
                    for (uint32_t kw = 0U; kw < s.k_w; ++kw) {
                        AccT w = wk[kw];
                        acc0 = Tr::fma_op(r0[kw], w, acc0);
                        acc1 = Tr::fma_op(r1[kw], w, acc1);
                        acc2 = Tr::fma_op(r2[kw], w, acc2);
                        acc3 = Tr::fma_op(r3[kw], w, acc3);
                    }
                }
            }
        } else {
            uint32_t by = ty * 4U;
            uint32_t bx = tx * s.stride_w;
            for (uint32_t kh = 0U; kh < s.k_h; ++kh) {
                uint32_t kh_off = kh * s.k_dil_h;
                const AccT* r0 = smem_in + ((by + 0U) * s.stride_h + kh_off) * smem_w + bx;
                const AccT* r1 = smem_in + ((by + 1U) * s.stride_h + kh_off) * smem_w + bx;
                const AccT* r2 = smem_in + ((by + 2U) * s.stride_h + kh_off) * smem_w + bx;
                const AccT* r3 = smem_in + ((by + 3U) * s.stride_h + kh_off) * smem_w + bx;
                const AccT* wk = smem_k + kh * s.k_w;
                for (uint32_t kw = 0U; kw < s.k_w; ++kw) {
                    AccT w = wk[kw];
                    uint32_t xo = kw * s.k_dil_w;
                    acc0 = Tr::fma_op(r0[xo], w, acc0);
                    acc1 = Tr::fma_op(r1[xo], w, acc1);
                    acc2 = Tr::fma_op(r2[xo], w, acc2);
                    acc3 = Tr::fma_op(r3[xo], w, acc3);
                }
            }
        }
        uint64_t out_plane = static_cast<uint64_t>(bc) * out_plane_sz;
        bool has_ep = (ep.flags != 0U) || (ep.act != 0U);
        AccT bval = (ep.flags & CONV_EP_BIAS) ? Tr::load(bias[co]) : Tr::zero();
        AccT cmin = (ep.flags & CONV_EP_CLAMP) ? Tr::load(clamp_min[0]) : Tr::zero();
        AccT cmax = (ep.flags & CONV_EP_CLAMP) ? Tr::load(clamp_max[0]) : Tr::zero();
        if (ox < s.out_w) {
            AccT accs[4] = {acc0, acc1, acc2, acc3};
            #pragma unroll
            for (uint32_t r = 0U; r < 4U; ++r) {
                uint32_t oy = oy0 + r;
                if (oy < s.out_h) {
                    uint64_t pos = out_plane + static_cast<uint64_t>(oy) * s.out_w + ox;
                    AccT v = accs[r];
                    if (has_ep) v = DW2DEpilogue<MODE>::apply(v, bval, res, pos, cmin, cmax, ep);
                    out[pos] = Tr::store(v);
                }
            }
        }
        if (bc + gridDim.z < bc_total) {
            __syncthreads();
        }
    }
}

#define DEFINE_CONV2D_DW_NCHW_SMEM(SUFFIX, MODE)                                                          \
    extern "C" __global__ void conv2d_depthwise_nchw_smem_##SUFFIX(                                       \
        const DW2DTraits<MODE>::T* __restrict__ in,                                                       \
        const DW2DTraits<MODE>::T* __restrict__ kernel,                                                   \
        const DW2DTraits<MODE>::T* __restrict__ bias,                                                     \
        const DW2DTraits<MODE>::T* __restrict__ res,                                                      \
        const DW2DTraits<MODE>::T* __restrict__ clamp_min,                                                \
        const DW2DTraits<MODE>::T* __restrict__ clamp_max,                                                \
        DW2DTraits<MODE>::T* __restrict__ out,                                                            \
        Conv2DDepthwiseSpec s,                                                                            \
        ConvEpilogueSpec ep                                                                               \
    ) {                                                                                                   \
        conv2d_depthwise_nchw_smem_impl<MODE>(in, kernel, bias, res, clamp_min, clamp_max, out, s, ep);   \
    }

DEFINE_CONV2D_DW_NCHW_SMEM(f32,  0)
DEFINE_CONV2D_DW_NCHW_SMEM(f64,  1)
DEFINE_CONV2D_DW_NCHW_SMEM(f16,  2)
DEFINE_CONV2D_DW_NCHW_SMEM(bf16, 3)
DEFINE_CONV2D_DW_NCHW_SMEM(i32,  4)

// General 1-thread-per-output 2D NCHW depthwise kernel (ideal for small spatial maps like 7x7 / 14x14
// where planes fit in L1 cache and 100% of warp lanes stay active, or when smem tile exceeds budget).
template <int MODE>
__device__ __forceinline__ void conv2d_depthwise_nchw_impl(
    const typename DW2DTraits<MODE>::T* __restrict__ in,
    const typename DW2DTraits<MODE>::T* __restrict__ kernel,
    const typename DW2DTraits<MODE>::T* __restrict__ bias,
    const typename DW2DTraits<MODE>::T* __restrict__ res,
    const typename DW2DTraits<MODE>::T* __restrict__ clamp_min,
    const typename DW2DTraits<MODE>::T* __restrict__ clamp_max,
    typename DW2DTraits<MODE>::T* __restrict__ out,
    uint64_t total,
    Conv2DDepthwiseSpec s,
    ConvEpilogueSpec ep
) {
    using Tr = DW2DTraits<MODE>;
    using AccT = typename Tr::AccT;
    uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx64 >= total) return;
    uint32_t ow, oh, co, b;
    if (idx64 <= 0xFFFFFFFFULL) {
        uint32_t idx = static_cast<uint32_t>(idx64);
        uint32_t t0 = idx / s.out_w;
        ow = idx - t0 * s.out_w;
        uint32_t bc = t0 / s.out_h;
        oh = t0 - bc * s.out_h;
        b = bc / s.c_out;
        co = bc - b * s.c_out;
    } else {
        uint64_t t0 = idx64 / s.out_w;
        ow = static_cast<uint32_t>(idx64 - t0 * s.out_w);
        uint64_t bc = t0 / s.out_h;
        oh = static_cast<uint32_t>(t0 - bc * s.out_h);
        uint64_t b64 = bc / s.c_out;
        b = static_cast<uint32_t>(b64);
        co = static_cast<uint32_t>(bc - b64 * s.c_out);
    }
    uint32_t ci = (s.mult == 1U) ? co : (co / s.mult);
    uint64_t in_plane = (static_cast<uint64_t>(b) * s.c_in + ci) *
                        (static_cast<uint64_t>(s.in_h) * s.in_w);
    uint64_t k_base = static_cast<uint64_t>(co) * s.k_chan_stride;
    int32_t base_ih = static_cast<int32_t>(oh * s.stride_h) - s.pad_h;
    int32_t base_iw = static_cast<int32_t>(ow * s.stride_w) - s.pad_w;
    int32_t in_h_i = static_cast<int32_t>(s.in_h);
    int32_t in_w_i = static_cast<int32_t>(s.in_w);
    AccT acc = Tr::zero();
    for (uint32_t kh = 0U; kh < s.k_h; ++kh) {
        int32_t ih = base_ih + static_cast<int32_t>(kh * s.k_dil_h);
        if (ih < 0 || ih >= in_h_i) continue;
        uint64_t in_row = in_plane + static_cast<uint64_t>(ih) * s.in_w;
        uint64_t k_row = k_base + static_cast<uint64_t>(kh) * s.k_sp_h_stride;
        for (uint32_t kw = 0U; kw < s.k_w; ++kw) {
            int32_t iw = base_iw + static_cast<int32_t>(kw * s.k_dil_w);
            if (iw >= 0 && iw < in_w_i) {
                AccT iv = Tr::load(in[in_row + static_cast<uint64_t>(iw)]);
                AccT kv = Tr::load(kernel[k_row + static_cast<uint64_t>(kw) * s.k_sp_w_stride]);
                acc = Tr::fma_op(iv, kv, acc);
            }
        }
    }
    if (ep.flags != 0U || ep.act != 0U) {
        AccT bval = (ep.flags & CONV_EP_BIAS) ? Tr::load(bias[co]) : Tr::zero();
        AccT cmin = (ep.flags & CONV_EP_CLAMP) ? Tr::load(clamp_min[0]) : Tr::zero();
        AccT cmax = (ep.flags & CONV_EP_CLAMP) ? Tr::load(clamp_max[0]) : Tr::zero();
        acc = DW2DEpilogue<MODE>::apply(acc, bval, res, idx64, cmin, cmax, ep);
    }
    out[idx64] = Tr::store(acc);
}

#define DEFINE_CONV2D_DW_NCHW(SUFFIX, MODE)                                                               \
    extern "C" __global__ void conv2d_depthwise_nchw_##SUFFIX(                                            \
        const DW2DTraits<MODE>::T* __restrict__ in,                                                       \
        const DW2DTraits<MODE>::T* __restrict__ kernel,                                                   \
        const DW2DTraits<MODE>::T* __restrict__ bias,                                                     \
        const DW2DTraits<MODE>::T* __restrict__ res,                                                      \
        const DW2DTraits<MODE>::T* __restrict__ clamp_min,                                                \
        const DW2DTraits<MODE>::T* __restrict__ clamp_max,                                                \
        DW2DTraits<MODE>::T* __restrict__ out,                                                            \
        uint64_t total,                                                                                   \
        Conv2DDepthwiseSpec s,                                                                            \
        ConvEpilogueSpec ep                                                                               \
    ) {                                                                                                   \
        conv2d_depthwise_nchw_impl<MODE>(in, kernel, bias, res, clamp_min, clamp_max, out, total, s, ep); \
    }

DEFINE_CONV2D_DW_NCHW(f32,  0)
DEFINE_CONV2D_DW_NCHW(f64,  1)
DEFINE_CONV2D_DW_NCHW(f16,  2)
DEFINE_CONV2D_DW_NCHW(bf16, 3)
DEFINE_CONV2D_DW_NCHW(i32,  4)

// Coalesced 2D NHWC depthwise kernels (adjacent threads process adjacent channels, with fused epilogue).
template <int MODE>
__device__ __forceinline__ void conv2d_depthwise_nhwc_impl(
    const typename DW2DTraits<MODE>::T* __restrict__ in,
    const typename DW2DTraits<MODE>::T* __restrict__ kernel,
    const typename DW2DTraits<MODE>::T* __restrict__ bias,
    const typename DW2DTraits<MODE>::T* __restrict__ res,
    const typename DW2DTraits<MODE>::T* __restrict__ clamp_min,
    const typename DW2DTraits<MODE>::T* __restrict__ clamp_max,
    typename DW2DTraits<MODE>::T* __restrict__ out,
    uint64_t total,
    Conv2DDepthwiseSpec s,
    ConvEpilogueSpec ep
) {
    using Tr = DW2DTraits<MODE>;
    using AccT = typename Tr::AccT;
    uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx64 >= total) return;
    uint32_t co, ow, oh, b;
    if (idx64 <= 0xFFFFFFFFULL) {
        uint32_t idx = static_cast<uint32_t>(idx64);
        uint32_t t0 = idx / s.c_out;
        co = idx - t0 * s.c_out;
        uint32_t t1 = t0 / s.out_w;
        ow = t0 - t1 * s.out_w;
        b = t1 / s.out_h;
        oh = t1 - b * s.out_h;
    } else {
        uint64_t t0 = idx64 / s.c_out;
        co = static_cast<uint32_t>(idx64 - t0 * s.c_out);
        uint64_t t1 = t0 / s.out_w;
        ow = static_cast<uint32_t>(t0 - t1 * s.out_w);
        uint64_t b64 = t1 / s.out_h;
        b = static_cast<uint32_t>(b64);
        oh = static_cast<uint32_t>(t1 - b64 * s.out_h);
    }
    uint32_t ci = (s.mult == 1U) ? co : (co / s.mult);
    uint64_t in_batch_base = static_cast<uint64_t>(b) * s.in_h * s.in_w * s.c_in + ci;
    uint64_t in_row_stride = static_cast<uint64_t>(s.in_w) * s.c_in;
    uint64_t k_base = static_cast<uint64_t>(co) * s.k_chan_stride;
    int32_t base_ih = static_cast<int32_t>(oh * s.stride_h) - s.pad_h;
    int32_t base_iw = static_cast<int32_t>(ow * s.stride_w) - s.pad_w;
    int32_t in_h_i = static_cast<int32_t>(s.in_h);
    int32_t in_w_i = static_cast<int32_t>(s.in_w);
    AccT acc = Tr::zero();
    for (uint32_t kh = 0U; kh < s.k_h; ++kh) {
        int32_t ih = base_ih + static_cast<int32_t>(kh * s.k_dil_h);
        if (ih < 0 || ih >= in_h_i) continue;
        uint64_t in_row = in_batch_base + static_cast<uint64_t>(ih) * in_row_stride;
        uint64_t k_row = k_base + static_cast<uint64_t>(kh) * s.k_sp_h_stride;
        for (uint32_t kw = 0U; kw < s.k_w; ++kw) {
            int32_t iw = base_iw + static_cast<int32_t>(kw * s.k_dil_w);
            if (iw >= 0 && iw < in_w_i) {
                AccT iv = Tr::load(in[in_row + static_cast<uint64_t>(iw) * s.c_in]);
                AccT kv = Tr::load(kernel[k_row + static_cast<uint64_t>(kw) * s.k_sp_w_stride]);
                acc = Tr::fma_op(iv, kv, acc);
            }
        }
    }
    if ((ep.flags != 0U) || (ep.act != 0U)) {
        AccT bval = (ep.flags & CONV_EP_BIAS) ? Tr::load(bias[co]) : Tr::zero();
        AccT cmin = (ep.flags & CONV_EP_CLAMP) ? Tr::load(clamp_min[0]) : Tr::zero();
        AccT cmax = (ep.flags & CONV_EP_CLAMP) ? Tr::load(clamp_max[0]) : Tr::zero();
        acc = DW2DEpilogue<MODE>::apply(acc, bval, res, idx64, cmin, cmax, ep);
    }
    out[idx64] = Tr::store(acc);
}

#define DEFINE_CONV2D_DW_NHWC(SUFFIX, MODE)                                                               \
    extern "C" __global__ void conv2d_depthwise_nhwc_##SUFFIX(                                            \
        const DW2DTraits<MODE>::T* __restrict__ in,                                                       \
        const DW2DTraits<MODE>::T* __restrict__ kernel,                                                   \
        const DW2DTraits<MODE>::T* __restrict__ bias,                                                     \
        const DW2DTraits<MODE>::T* __restrict__ res,                                                      \
        const DW2DTraits<MODE>::T* __restrict__ clamp_min,                                                \
        const DW2DTraits<MODE>::T* __restrict__ clamp_max,                                                \
        DW2DTraits<MODE>::T* __restrict__ out,                                                            \
        uint64_t total,                                                                                   \
        Conv2DDepthwiseSpec s,                                                                            \
        ConvEpilogueSpec ep                                                                               \
    ) {                                                                                                   \
        conv2d_depthwise_nhwc_impl<MODE>(in, kernel, bias, res, clamp_min, clamp_max, out, total, s, ep);  \
    }

DEFINE_CONV2D_DW_NHWC(f32,  0)
DEFINE_CONV2D_DW_NHWC(f64,  1)
DEFINE_CONV2D_DW_NHWC(f16,  2)
DEFINE_CONV2D_DW_NHWC(bf16, 3)
DEFINE_CONV2D_DW_NHWC(i32,  4)

__device__ __forceinline__ float4 dw2d_load_f4_or_zero(const float4* __restrict__ row, int32_t iw, int32_t in_w_i, uint32_t c_vec) {
    if (iw >= 0 && iw < in_w_i) {
        return row[static_cast<uint64_t>(iw) * c_vec];
    }
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

__device__ __forceinline__ uint4 dw2d_load_u4_or_zero(const uint4* __restrict__ row, int32_t iw, int32_t in_w_i, uint32_t c_vec) {
    if (iw >= 0 && iw < in_w_i) {
        return row[static_cast<uint64_t>(iw) * c_vec];
    }
    return make_uint4(0U, 0U, 0U, 0U);
}

// 128-bit vectorized NHWC Float32 2D depthwise with R=4 horizontal sliding-window register reuse
// and fused in-register bias/residual/activation/clamp epilogue.
// Launch with gridDim = (((w_tiles * c_vec) + 255) / 256, out_h, min(batch, 65535)), blockDim = (256, 1, 1).
extern "C" __global__ void conv2d_depthwise_nhwc_vec4_f32(
    const float4* __restrict__ in,
    const float4* __restrict__ kernel,
    const float4* __restrict__ bias,
    const float4* __restrict__ res,
    const float* __restrict__ clamp_min,
    const float* __restrict__ clamp_max,
    float4* __restrict__ out,
    Conv2DDepthwiseSpec s,
    ConvEpilogueSpec ep
) {
    uint32_t c_vec = s.c_out >> 2;
    uint32_t w_tiles = (s.out_w + 3U) >> 2;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= w_tiles * c_vec) return;
    uint32_t ow_tile = tid / c_vec;
    uint32_t c = tid - ow_tile * c_vec;
    uint32_t ow0 = ow_tile << 2;
    uint32_t oh = blockIdx.y;
    uint64_t k_h_vec = s.k_sp_h_stride >> 2;
    uint64_t k_w_vec = s.k_sp_w_stride >> 2;
    uint64_t in_row_stride = static_cast<uint64_t>(s.in_w) * c_vec;
    uint64_t in_batch_stride = static_cast<uint64_t>(s.in_h) * in_row_stride;
    uint64_t out_row_stride = static_cast<uint64_t>(s.out_w) * c_vec;
    uint64_t out_batch_stride = static_cast<uint64_t>(s.out_h) * out_row_stride;
    int32_t base_ih = static_cast<int32_t>(oh * s.stride_h) - s.pad_h;
    int32_t in_h_i = static_cast<int32_t>(s.in_h);
    int32_t in_w_i = static_cast<int32_t>(s.in_w);
    bool has_ep = (ep.flags != 0U) || (ep.act != 0U);
    float4 bv = (ep.flags & CONV_EP_BIAS) ? bias[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float cmin = (ep.flags & CONV_EP_CLAMP) ? clamp_min[0] : 0.0f;
    float cmax = (ep.flags & CONV_EP_CLAMP) ? clamp_max[0] : 0.0f;

    for (uint32_t b = blockIdx.z; b < s.batch; b += gridDim.z) {
        uint64_t in_batch_base = static_cast<uint64_t>(b) * in_batch_stride + c;
        float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (s.stride_w == 1U && s.k_dil_w == 1U && ow0 + 3U < s.out_w) {
            int32_t iw_base = static_cast<int32_t>(ow0) - s.pad_w;
            for (uint32_t kh = 0U; kh < s.k_h; ++kh) {
                int32_t ih = base_ih + static_cast<int32_t>(kh * s.k_dil_h);
                if (ih < 0 || ih >= in_h_i) continue;
                const float4* in_row = in + in_batch_base + static_cast<uint64_t>(ih) * in_row_stride;
                const float4* k_row = kernel + static_cast<uint64_t>(kh) * k_h_vec + c;
                float4 x0 = dw2d_load_f4_or_zero(in_row, iw_base + 0, in_w_i, c_vec);
                float4 x1 = dw2d_load_f4_or_zero(in_row, iw_base + 1, in_w_i, c_vec);
                float4 x2 = dw2d_load_f4_or_zero(in_row, iw_base + 2, in_w_i, c_vec);
                for (uint32_t kw = 0U; kw < s.k_w; ++kw) {
                    float4 x3 = dw2d_load_f4_or_zero(in_row, iw_base + static_cast<int32_t>(kw) + 3, in_w_i, c_vec);
                    float4 kv = k_row[static_cast<uint64_t>(kw) * k_w_vec];
                    acc0.x = fmaf(x0.x, kv.x, acc0.x); acc0.y = fmaf(x0.y, kv.y, acc0.y);
                    acc0.z = fmaf(x0.z, kv.z, acc0.z); acc0.w = fmaf(x0.w, kv.w, acc0.w);
                    acc1.x = fmaf(x1.x, kv.x, acc1.x); acc1.y = fmaf(x1.y, kv.y, acc1.y);
                    acc1.z = fmaf(x1.z, kv.z, acc1.z); acc1.w = fmaf(x1.w, kv.w, acc1.w);
                    acc2.x = fmaf(x2.x, kv.x, acc2.x); acc2.y = fmaf(x2.y, kv.y, acc2.y);
                    acc2.z = fmaf(x2.z, kv.z, acc2.z); acc2.w = fmaf(x2.w, kv.w, acc2.w);
                    acc3.x = fmaf(x3.x, kv.x, acc3.x); acc3.y = fmaf(x3.y, kv.y, acc3.y);
                    acc3.z = fmaf(x3.z, kv.z, acc3.z); acc3.w = fmaf(x3.w, kv.w, acc3.w);
                    x0 = x1; x1 = x2; x2 = x3;
                }
            }
        } else {
            int32_t iw0 = static_cast<int32_t>(ow0 * s.stride_w) - s.pad_w;
            int32_t sw = static_cast<int32_t>(s.stride_w);
            bool ok1 = (ow0 + 1U < s.out_w);
            bool ok2 = (ow0 + 2U < s.out_w);
            bool ok3 = (ow0 + 3U < s.out_w);
            for (uint32_t kh = 0U; kh < s.k_h; ++kh) {
                int32_t ih = base_ih + static_cast<int32_t>(kh * s.k_dil_h);
                if (ih < 0 || ih >= in_h_i) continue;
                const float4* in_row = in + in_batch_base + static_cast<uint64_t>(ih) * in_row_stride;
                const float4* k_row = kernel + static_cast<uint64_t>(kh) * k_h_vec + c;
                for (uint32_t kw = 0U; kw < s.k_w; ++kw) {
                    int32_t kw_off = static_cast<int32_t>(kw * s.k_dil_w);
                    float4 kv = k_row[static_cast<uint64_t>(kw) * k_w_vec];
                    int32_t p0 = iw0 + kw_off;
                    if (p0 >= 0 && p0 < in_w_i) {
                        float4 iv = in_row[static_cast<uint64_t>(p0) * c_vec];
                        acc0.x = fmaf(iv.x, kv.x, acc0.x); acc0.y = fmaf(iv.y, kv.y, acc0.y);
                        acc0.z = fmaf(iv.z, kv.z, acc0.z); acc0.w = fmaf(iv.w, kv.w, acc0.w);
                    }
                    if (ok1) {
                        int32_t p1 = iw0 + sw + kw_off;
                        if (p1 >= 0 && p1 < in_w_i) {
                            float4 iv = in_row[static_cast<uint64_t>(p1) * c_vec];
                            acc1.x = fmaf(iv.x, kv.x, acc1.x); acc1.y = fmaf(iv.y, kv.y, acc1.y);
                            acc1.z = fmaf(iv.z, kv.z, acc1.z); acc1.w = fmaf(iv.w, kv.w, acc1.w);
                        }
                    }
                    if (ok2) {
                        int32_t p2 = iw0 + 2 * sw + kw_off;
                        if (p2 >= 0 && p2 < in_w_i) {
                            float4 iv = in_row[static_cast<uint64_t>(p2) * c_vec];
                            acc2.x = fmaf(iv.x, kv.x, acc2.x); acc2.y = fmaf(iv.y, kv.y, acc2.y);
                            acc2.z = fmaf(iv.z, kv.z, acc2.z); acc2.w = fmaf(iv.w, kv.w, acc2.w);
                        }
                    }
                    if (ok3) {
                        int32_t p3 = iw0 + 3 * sw + kw_off;
                        if (p3 >= 0 && p3 < in_w_i) {
                            float4 iv = in_row[static_cast<uint64_t>(p3) * c_vec];
                            acc3.x = fmaf(iv.x, kv.x, acc3.x); acc3.y = fmaf(iv.y, kv.y, acc3.y);
                            acc3.z = fmaf(iv.z, kv.z, acc3.z); acc3.w = fmaf(iv.w, kv.w, acc3.w);
                        }
                    }
                }
            }
        }

        uint64_t out_row = static_cast<uint64_t>(b) * out_batch_stride + static_cast<uint64_t>(oh) * out_row_stride + c;
        float4 accs[4] = {acc0, acc1, acc2, acc3};
        #pragma unroll
        for (uint32_t r = 0U; r < 4U; ++r) {
            uint32_t ow = ow0 + r;
            if (ow < s.out_w) {
                uint64_t pos = out_row + static_cast<uint64_t>(ow) * c_vec;
                float4 v = accs[r];
                if (has_ep) {
                    if (ep.flags & CONV_EP_BIAS) {
                        v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
                    }
                    if (ep.flags & CONV_EP_RES) {
                        float4 rv = res[pos];
                        v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w;
                    }
                    v.x = conv_ep_act_clamp_f32(v.x, cmin, cmax, ep);
                    v.y = conv_ep_act_clamp_f32(v.y, cmin, cmax, ep);
                    v.z = conv_ep_act_clamp_f32(v.z, cmin, cmax, ep);
                    v.w = conv_ep_act_clamp_f32(v.w, cmin, cmax, ep);
                }
                out[pos] = v;
            }
        }
    }
}

// 128-bit vectorized NHWC Float16 / BFloat16 2D depthwise with R=2 horizontal sliding-window
// register reuse and fused in-register bias/residual/activation/clamp epilogue.
// Launch with gridDim = (((w_tiles * c_vec) + 255) / 256, out_h, min(batch, 65535)), blockDim = (256, 1, 1).
template <bool IS_BF16>
__device__ __forceinline__ void conv2d_depthwise_nhwc_vec8_half_impl(
    const uint4* __restrict__ in,
    const uint4* __restrict__ kernel,
    const uint4* __restrict__ bias,
    const uint4* __restrict__ res,
    const uint16_t* __restrict__ clamp_min,
    const uint16_t* __restrict__ clamp_max,
    uint4* __restrict__ out,
    Conv2DDepthwiseSpec s,
    ConvEpilogueSpec ep
) {
    uint32_t c_vec = s.c_out >> 3;
    uint32_t w_tiles = (s.out_w + 1U) >> 1;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= w_tiles * c_vec) return;
    uint32_t ow_tile = tid / c_vec;
    uint32_t c = tid - ow_tile * c_vec;
    uint32_t ow0 = ow_tile << 1;
    uint32_t oh = blockIdx.y;
    uint64_t k_h_vec = s.k_sp_h_stride >> 3;
    uint64_t k_w_vec = s.k_sp_w_stride >> 3;
    uint64_t in_row_stride = static_cast<uint64_t>(s.in_w) * c_vec;
    uint64_t in_batch_stride = static_cast<uint64_t>(s.in_h) * in_row_stride;
    uint64_t out_row_stride = static_cast<uint64_t>(s.out_w) * c_vec;
    uint64_t out_batch_stride = static_cast<uint64_t>(s.out_h) * out_row_stride;
    int32_t base_ih = static_cast<int32_t>(oh * s.stride_h) - s.pad_h;
    int32_t in_h_i = static_cast<int32_t>(s.in_h);
    int32_t in_w_i = static_cast<int32_t>(s.in_w);
    bool has_ep = (ep.flags != 0U) || (ep.act != 0U);
    float bv[8];
    if (ep.flags & CONV_EP_BIAS) {
        uint4 b_raw = bias[c];
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(&b_raw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) bv[j] = IS_BF16 ? bf16_to_f32(bp[j]) : f16_to_f32(bp[j]);
    }
    float cmin = (ep.flags & CONV_EP_CLAMP) ? (IS_BF16 ? bf16_to_f32(clamp_min[0]) : f16_to_f32(clamp_min[0])) : 0.0f;
    float cmax = (ep.flags & CONV_EP_CLAMP) ? (IS_BF16 ? bf16_to_f32(clamp_max[0]) : f16_to_f32(clamp_max[0])) : 0.0f;

    for (uint32_t b = blockIdx.z; b < s.batch; b += gridDim.z) {
        uint64_t in_batch_base = static_cast<uint64_t>(b) * in_batch_stride + c;
        float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        if (s.stride_w == 1U && s.k_dil_w == 1U && ow0 + 1U < s.out_w) {
            int32_t iw_base = static_cast<int32_t>(ow0) - s.pad_w;
            for (uint32_t kh = 0U; kh < s.k_h; ++kh) {
                int32_t ih = base_ih + static_cast<int32_t>(kh * s.k_dil_h);
                if (ih < 0 || ih >= in_h_i) continue;
                const uint4* in_row = in + in_batch_base + static_cast<uint64_t>(ih) * in_row_stride;
                const uint4* k_row = kernel + static_cast<uint64_t>(kh) * k_h_vec + c;
                uint4 x0 = dw2d_load_u4_or_zero(in_row, iw_base, in_w_i, c_vec);
                for (uint32_t kw = 0U; kw < s.k_w; ++kw) {
                    uint4 x1 = dw2d_load_u4_or_zero(in_row, iw_base + static_cast<int32_t>(kw) + 1, in_w_i, c_vec);
                    uint4 kv = k_row[static_cast<uint64_t>(kw) * k_w_vec];
                    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&x0);
                    const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&x1);
                    const uint16_t* kp = reinterpret_cast<const uint16_t*>(&kv);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float kf = IS_BF16 ? bf16_to_f32(kp[j]) : f16_to_f32(kp[j]);
                        float v0 = IS_BF16 ? bf16_to_f32(p0[j]) : f16_to_f32(p0[j]);
                        float v1 = IS_BF16 ? bf16_to_f32(p1[j]) : f16_to_f32(p1[j]);
                        acc0[j] = fmaf(v0, kf, acc0[j]);
                        acc1[j] = fmaf(v1, kf, acc1[j]);
                    }
                    x0 = x1;
                }
            }
        } else {
            int32_t iw0 = static_cast<int32_t>(ow0 * s.stride_w) - s.pad_w;
            int32_t sw = static_cast<int32_t>(s.stride_w);
            bool ok1 = (ow0 + 1U < s.out_w);
            for (uint32_t kh = 0U; kh < s.k_h; ++kh) {
                int32_t ih = base_ih + static_cast<int32_t>(kh * s.k_dil_h);
                if (ih < 0 || ih >= in_h_i) continue;
                const uint4* in_row = in + in_batch_base + static_cast<uint64_t>(ih) * in_row_stride;
                const uint4* k_row = kernel + static_cast<uint64_t>(kh) * k_h_vec + c;
                for (uint32_t kw = 0U; kw < s.k_w; ++kw) {
                    int32_t kw_off = static_cast<int32_t>(kw * s.k_dil_w);
                    uint4 kv = k_row[static_cast<uint64_t>(kw) * k_w_vec];
                    const uint16_t* kp = reinterpret_cast<const uint16_t*>(&kv);
                    int32_t p0 = iw0 + kw_off;
                    if (p0 >= 0 && p0 < in_w_i) {
                        uint4 iv = in_row[static_cast<uint64_t>(p0) * c_vec];
                        const uint16_t* ip = reinterpret_cast<const uint16_t*>(&iv);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            float kf = IS_BF16 ? bf16_to_f32(kp[j]) : f16_to_f32(kp[j]);
                            float vf = IS_BF16 ? bf16_to_f32(ip[j]) : f16_to_f32(ip[j]);
                            acc0[j] = fmaf(vf, kf, acc0[j]);
                        }
                    }
                    if (ok1) {
                        int32_t p1 = iw0 + sw + kw_off;
                        if (p1 >= 0 && p1 < in_w_i) {
                            uint4 iv = in_row[static_cast<uint64_t>(p1) * c_vec];
                            const uint16_t* ip = reinterpret_cast<const uint16_t*>(&iv);
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                float kf = IS_BF16 ? bf16_to_f32(kp[j]) : f16_to_f32(kp[j]);
                                float vf = IS_BF16 ? bf16_to_f32(ip[j]) : f16_to_f32(ip[j]);
                                acc1[j] = fmaf(vf, kf, acc1[j]);
                            }
                        }
                    }
                }
            }
        }

        uint64_t out_row = static_cast<uint64_t>(b) * out_batch_stride + static_cast<uint64_t>(oh) * out_row_stride + c;
        {
            uint64_t pos0 = out_row + static_cast<uint64_t>(ow0) * c_vec;
            uint4 r_raw = (ep.flags & CONV_EP_RES) ? res[pos0] : make_uint4(0U, 0U, 0U, 0U);
            const uint16_t* rp = reinterpret_cast<const uint16_t*>(&r_raw);
            uint4 ov;
            uint16_t* op = reinterpret_cast<uint16_t*>(&ov);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = acc0[j];
                if (has_ep) {
                    if (ep.flags & CONV_EP_BIAS) v += bv[j];
                    if (ep.flags & CONV_EP_RES) v += IS_BF16 ? bf16_to_f32(rp[j]) : f16_to_f32(rp[j]);
                    v = conv_ep_act_clamp_f32(v, cmin, cmax, ep);
                }
                op[j] = IS_BF16 ? f32_to_bf16(v) : f32_to_f16(v);
            }
            out[pos0] = ov;
        }
        if (ow0 + 1U < s.out_w) {
            uint64_t pos1 = out_row + static_cast<uint64_t>(ow0 + 1U) * c_vec;
            uint4 r_raw = (ep.flags & CONV_EP_RES) ? res[pos1] : make_uint4(0U, 0U, 0U, 0U);
            const uint16_t* rp = reinterpret_cast<const uint16_t*>(&r_raw);
            uint4 ov;
            uint16_t* op = reinterpret_cast<uint16_t*>(&ov);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = acc1[j];
                if (has_ep) {
                    if (ep.flags & CONV_EP_BIAS) v += bv[j];
                    if (ep.flags & CONV_EP_RES) v += IS_BF16 ? bf16_to_f32(rp[j]) : f16_to_f32(rp[j]);
                    v = conv_ep_act_clamp_f32(v, cmin, cmax, ep);
                }
                op[j] = IS_BF16 ? f32_to_bf16(v) : f32_to_f16(v);
            }
            out[pos1] = ov;
        }
    }
}

extern "C" __global__ void conv2d_depthwise_nhwc_vec8_f16(
    const uint4* __restrict__ in, const uint4* __restrict__ kernel,
    const uint4* __restrict__ bias, const uint4* __restrict__ res,
    const uint16_t* __restrict__ clamp_min, const uint16_t* __restrict__ clamp_max,
    uint4* __restrict__ out, Conv2DDepthwiseSpec s, ConvEpilogueSpec ep
) {
    conv2d_depthwise_nhwc_vec8_half_impl<false>(in, kernel, bias, res, clamp_min, clamp_max, out, s, ep);
}

extern "C" __global__ void conv2d_depthwise_nhwc_vec8_bf16(
    const uint4* __restrict__ in, const uint4* __restrict__ kernel,
    const uint4* __restrict__ bias, const uint4* __restrict__ res,
    const uint16_t* __restrict__ clamp_min, const uint16_t* __restrict__ clamp_max,
    uint4* __restrict__ out, Conv2DDepthwiseSpec s, ConvEpilogueSpec ep
) {
    conv2d_depthwise_nhwc_vec8_half_impl<true>(in, kernel, bias, res, clamp_min, clamp_max, out, s, ep);
}

// 128-bit vectorized NHWC Float64 2D depthwise with fused epilogue.
extern "C" __global__ void conv2d_depthwise_nhwc_vec2_f64(
    const double2* __restrict__ in,
    const double2* __restrict__ kernel,
    const double2* __restrict__ bias,
    const double2* __restrict__ res,
    const double* __restrict__ clamp_min,
    const double* __restrict__ clamp_max,
    double2* __restrict__ out,
    uint64_t total_vec,
    Conv2DDepthwiseSpec s,
    ConvEpilogueSpec ep
) {
    uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx64 >= total_vec) return;
    uint32_t c_vec = s.c_out >> 1;
    uint64_t k_h_vec = s.k_sp_h_stride >> 1;
    uint64_t k_w_vec = s.k_sp_w_stride >> 1;
    uint32_t c, ow, oh, b;
    if (idx64 <= 0xFFFFFFFFULL) {
        uint32_t idx = static_cast<uint32_t>(idx64);
        uint32_t t0 = idx / c_vec;
        c = idx - t0 * c_vec;
        uint32_t t1 = t0 / s.out_w;
        ow = t0 - t1 * s.out_w;
        b = t1 / s.out_h;
        oh = t1 - b * s.out_h;
    } else {
        uint64_t t0 = idx64 / c_vec;
        c = static_cast<uint32_t>(idx64 - t0 * c_vec);
        uint64_t t1 = t0 / s.out_w;
        ow = static_cast<uint32_t>(t0 - t1 * s.out_w);
        uint64_t b64 = t1 / s.out_h;
        b = static_cast<uint32_t>(b64);
        oh = static_cast<uint32_t>(t1 - b64 * s.out_h);
    }
    uint64_t in_batch_base = static_cast<uint64_t>(b) * s.in_h * s.in_w * c_vec + c;
    uint64_t in_row_stride = static_cast<uint64_t>(s.in_w) * c_vec;
    int32_t base_ih = static_cast<int32_t>(oh * s.stride_h) - s.pad_h;
    int32_t base_iw = static_cast<int32_t>(ow * s.stride_w) - s.pad_w;
    int32_t in_h_i = static_cast<int32_t>(s.in_h);
    int32_t in_w_i = static_cast<int32_t>(s.in_w);
    double a0 = 0.0, a1 = 0.0;
    for (uint32_t kh = 0U; kh < s.k_h; ++kh) {
        int32_t ih = base_ih + static_cast<int32_t>(kh * s.k_dil_h);
        if (ih < 0 || ih >= in_h_i) continue;
        uint64_t in_row = in_batch_base + static_cast<uint64_t>(ih) * in_row_stride;
        uint64_t k_row = static_cast<uint64_t>(kh) * k_h_vec + c;
        for (uint32_t kw = 0U; kw < s.k_w; ++kw) {
            int32_t iw = base_iw + static_cast<int32_t>(kw * s.k_dil_w);
            if (iw >= 0 && iw < in_w_i) {
                double2 iv = in[in_row + static_cast<uint64_t>(iw) * c_vec];
                double2 kv = kernel[k_row + static_cast<uint64_t>(kw) * k_w_vec];
                a0 = fma(iv.x, kv.x, a0);
                a1 = fma(iv.y, kv.y, a1);
            }
        }
    }
    if ((ep.flags != 0U) || (ep.act != 0U)) {
        if (ep.flags & CONV_EP_BIAS) { double2 bv = bias[c]; a0 += bv.x; a1 += bv.y; }
        if (ep.flags & CONV_EP_RES) { double2 rv = res[idx64]; a0 += rv.x; a1 += rv.y; }
        double cmin = (ep.flags & CONV_EP_CLAMP) ? clamp_min[0] : 0.0;
        double cmax = (ep.flags & CONV_EP_CLAMP) ? clamp_max[0] : 0.0;
        a0 = conv_ep_act_clamp_f64(a0, cmin, cmax, ep);
        a1 = conv_ep_act_clamp_f64(a1, cmin, cmax, ep);
    }
    out[idx64] = make_double2(a0, a1);
}

// Direct shared-memory 3x3 stride-1 pad-1 NHWC Float32 forward convolution for small C_in <= 4
// and C_out <= 64, with optional fused bias and activation (0=None, 1=ReLU, 2=GELUApprox).
// Eliminates im2col global memory traffic completely and produces 100% coalesced NHWC stores.
// Launch with blockDim = (32, 8, 1), gridDim = ((W+7)/8, (H+7)/8, B).
__device__ __forceinline__ float conv_apply_act_f32(float x, uint32_t act) {
    if (act == 1U) {
        return x > 0.0f ? x : 0.0f;
    }
    if (act == 2U) {
        float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        float t;
        asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(inner));
        return 0.5f * x * (1.0f + t);
    }
    return x;
}

extern "C" __global__ void conv2d_3x3_s1_p1_small_cin_f32(
    const float* __restrict__ in,
    const float* __restrict__ kernel,
    const float* __restrict__ bias,
    float* __restrict__ out,
    uint32_t in_h,
    uint32_t in_w,
    uint32_t c_in,
    uint32_t c_out,
    uint32_t has_bias,
    uint32_t act) {
    __shared__ float s_in[10 * 10 * 4];
    __shared__ float s_k[9 * 4 * 64];
    __shared__ float s_b[64];

    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t tid = ty * 32U + tx;
    uint32_t b = blockIdx.z;
    int32_t tile_h0 = static_cast<int32_t>(blockIdx.y * 8U) - 1;
    int32_t tile_w0 = static_cast<int32_t>(blockIdx.x * 8U) - 1;

    uint32_t in_tile_elems = 100U * c_in;
    uint64_t b_in_off = static_cast<uint64_t>(b) * in_h * in_w * c_in;
    for (uint32_t i = tid; i < in_tile_elems; i += 256U) {
        uint32_t ci = i % c_in;
        uint32_t pix = i / c_in;
        uint32_t ly = pix / 10U;
        uint32_t lx = pix - ly * 10U;
        int32_t ih = tile_h0 + static_cast<int32_t>(ly);
        int32_t iw = tile_w0 + static_cast<int32_t>(lx);
        float v = 0.0f;
        if (ih >= 0 && ih < static_cast<int32_t>(in_h) &&
            iw >= 0 && iw < static_cast<int32_t>(in_w)) {
            v = in[b_in_off + (static_cast<uint64_t>(ih) * in_w + static_cast<uint32_t>(iw)) * c_in + ci];
        }
        s_in[i] = v;
    }

    uint32_t k_elems = 9U * c_in * c_out;
    for (uint32_t i = tid; i < k_elems; i += 256U) {
        s_k[i] = kernel[i];
    }
    if (has_bias && tid < c_out) {
        s_b[tid] = bias[tid];
    }
    __syncthreads();

    uint32_t oh = blockIdx.y * 8U + ty;
    if (oh >= in_h) return;

    uint32_t ow_base = blockIdx.x * 8U;
    uint64_t out_row_base = (static_cast<uint64_t>(b) * in_h + oh) * in_w;

    for (uint32_t co_base = 0U; co_base < c_out; co_base += 32U) {
        uint32_t co = co_base + tx;
        if (co >= c_out) continue;
        float bv = has_bias ? s_b[co] : 0.0f;

        if (c_in == 1U) {
            float w00 = s_k[0U * c_out + co], w01 = s_k[1U * c_out + co], w02 = s_k[2U * c_out + co];
            float w10 = s_k[3U * c_out + co], w11 = s_k[4U * c_out + co], w12 = s_k[5U * c_out + co];
            float w20 = s_k[6U * c_out + co], w21 = s_k[7U * c_out + co], w22 = s_k[8U * c_out + co];
            const float* r0 = &s_in[(ty + 0U) * 10U];
            const float* r1 = &s_in[(ty + 1U) * 10U];
            const float* r2 = &s_in[(ty + 2U) * 10U];
            #pragma unroll
            for (uint32_t lx = 0U; lx < 8U; ++lx) {
                uint32_t ow = ow_base + lx;
                if (ow >= in_w) break;
                float acc = bv;
                acc = fmaf(r0[lx + 0U], w00, acc);
                acc = fmaf(r0[lx + 1U], w01, acc);
                acc = fmaf(r0[lx + 2U], w02, acc);
                acc = fmaf(r1[lx + 0U], w10, acc);
                acc = fmaf(r1[lx + 1U], w11, acc);
                acc = fmaf(r1[lx + 2U], w12, acc);
                acc = fmaf(r2[lx + 0U], w20, acc);
                acc = fmaf(r2[lx + 1U], w21, acc);
                acc = fmaf(r2[lx + 2U], w22, acc);
                out[(out_row_base + ow) * c_out + co] = conv_apply_act_f32(acc, act);
            }
        } else {
            for (uint32_t lx = 0U; lx < 8U; ++lx) {
                uint32_t ow = ow_base + lx;
                if (ow >= in_w) break;
                float acc = bv;
                #pragma unroll
                for (uint32_t kh = 0U; kh < 3U; ++kh) {
                    #pragma unroll
                    for (uint32_t kw = 0U; kw < 3U; ++kw) {
                        uint32_t in_off = ((ty + kh) * 10U + (lx + kw)) * c_in;
                        uint32_t k_off = (kh * 3U + kw) * c_in * c_out + co;
                        for (uint32_t ci = 0U; ci < c_in; ++ci) {
                            acc = fmaf(s_in[in_off + ci], s_k[k_off + ci * c_out], acc);
                        }
                    }
                }
                out[(out_row_base + ow) * c_out + co] = conv_apply_act_f32(acc, act);
            }
        }
    }
}

// ============================================================================
// 2. General Direct Convolution (handles batchGroupCount > 1 and integer/complex dtypes)
// ============================================================================

struct ConvDirectSpec {
    uint64_t out_dims[MAX_BCAST_RANK];
    uint64_t in_strides[MAX_BCAST_RANK];
    uint64_t k_strides[MAX_BCAST_RANK];
    uint64_t in_sp_dims[MAX_SPATIAL_RANK];
    uint64_t k_sp_dims[MAX_SPATIAL_RANK];
    uint64_t strides[MAX_SPATIAL_RANK];
    int64_t  pad_low[MAX_SPATIAL_RANK];
    uint64_t in_dilations[MAX_SPATIAL_RANK];
    uint64_t k_dilations[MAX_SPATIAL_RANK];
    uint64_t k_sp_size;
    uint64_t k_in_chans;
    uint64_t out_batch_size;
    uint64_t out_chans_per_cgroup;
    uint64_t out_chans_per_bgroup;
    uint32_t rank;
    uint32_t spatial_rank;
    uint32_t in_batch_axis;
    uint32_t in_chan_axis;
    uint32_t k_in_chan_axis;
    uint32_t k_out_chan_axis;
    uint32_t out_batch_axis;
    uint32_t out_chan_axis;
    uint32_t in_sp_axes[MAX_SPATIAL_RANK];
    uint32_t k_sp_axes[MAX_SPATIAL_RANK];
    uint32_t out_sp_axes[MAX_SPATIAL_RANK];
    uint32_t chan_groups;
    uint32_t batch_groups;
};

#define DEFINE_CONV_DIRECT(SUFFIX, IN_T, ACC_T, ZERO_EXPR, LOAD_EXPR, STORE_EXPR, MUL_ADD_EXPR)          \
    extern "C" __global__ void conv_direct_##SUFFIX(                                                     \
        const IN_T* input, const IN_T* kernel, IN_T* output, uint64_t total, ConvDirectSpec spec) {      \
        uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                     \
        if (idx >= total) return;                                                                        \
        uint64_t out_coords[MAX_BCAST_RANK];                                                             \
        uint64_t rem = idx;                                                                              \
        for (int d = static_cast<int>(spec.rank) - 1; d >= 0; --d) {                                     \
            out_coords[d] = rem % spec.out_dims[d];                                                      \
            rem /= spec.out_dims[d];                                                                     \
        }                                                                                                \
        uint64_t b_out = out_coords[spec.out_batch_axis];                                                \
        uint64_t c_out = out_coords[spec.out_chan_axis];                                                 \
        uint64_t b_in = b_out;                                                                           \
        if (spec.batch_groups > 1) {                                                                     \
            uint64_t sub_b = c_out / spec.out_chans_per_bgroup;                                          \
            b_in = sub_b * spec.out_batch_size + b_out;                                                  \
        }                                                                                                \
        uint64_t c_in_base = 0;                                                                          \
        if (spec.chan_groups > 1) {                                                                      \
            uint64_t f_grp = c_out / spec.out_chans_per_cgroup;                                          \
            c_in_base = f_grp * spec.k_in_chans;                                                         \
        }                                                                                                \
        uint64_t in_base = b_in * spec.in_strides[spec.in_batch_axis]                                    \
                         + c_in_base * spec.in_strides[spec.in_chan_axis];                               \
        uint64_t k_base = c_out * spec.k_strides[spec.k_out_chan_axis];                                  \
        uint64_t in_c_stride = spec.in_strides[spec.in_chan_axis];                                       \
        uint64_t k_c_stride = spec.k_strides[spec.k_in_chan_axis];                                       \
        ACC_T acc = ZERO_EXPR;                                                                           \
        for (uint64_t ksp = 0; ksp < spec.k_sp_size; ++ksp) {                                            \
            uint64_t in_off = in_base;                                                                   \
            uint64_t k_off = k_base;                                                                     \
            bool valid = true;                                                                           \
            uint64_t rk = ksp;                                                                           \
            for (int s = static_cast<int>(spec.spatial_rank) - 1; s >= 0; --s) {                         \
                uint64_t k_coord = rk % spec.k_sp_dims[s];                                               \
                rk /= spec.k_sp_dims[s];                                                                 \
                uint64_t o_coord = out_coords[spec.out_sp_axes[s]];                                      \
                int64_t dil_in_dim = static_cast<int64_t>((spec.in_sp_dims[s] - 1) * spec.in_dilations[s] + 1); \
                int64_t pos = static_cast<int64_t>(o_coord * spec.strides[s] + k_coord * spec.k_dilations[s]) - spec.pad_low[s]; \
                if (pos < 0 || pos >= dil_in_dim) { valid = false; break; }                              \
                uint64_t idil = spec.in_dilations[s];                                                    \
                if (idil > 1) {                                                                          \
                    if (static_cast<uint64_t>(pos) % idil != 0) { valid = false; break; }                \
                    pos /= static_cast<int64_t>(idil);                                                   \
                }                                                                                        \
                in_off += static_cast<uint64_t>(pos) * spec.in_strides[spec.in_sp_axes[s]];              \
                k_off += k_coord * spec.k_strides[spec.k_sp_axes[s]];                                    \
            }                                                                                            \
            if (!valid) continue;                                                                        \
            for (uint64_t ci = 0; ci < spec.k_in_chans; ++ci) {                                          \
                ACC_T iv = LOAD_EXPR(input[in_off + ci * in_c_stride]);                                  \
                ACC_T kv = LOAD_EXPR(kernel[k_off + ci * k_c_stride]);                                   \
                acc = MUL_ADD_EXPR(acc, iv, kv);                                                         \
            }                                                                                            \
        }                                                                                                \
        output[idx] = STORE_EXPR(acc);                                                                   \
    }

#define ID_CAST(x) (x)
#define SCALAR_FMA(a, b, c) ((a) + (b) * (c))
__device__ __forceinline__ float2 c64_fma(float2 a, float2 b, float2 c) {
    return make_float2(a.x + b.x * c.x - b.y * c.y, a.y + b.x * c.y + b.y * c.x);
}
__device__ __forceinline__ double2 c128_fma(double2 a, double2 b, double2 c) {
    return make_double2(a.x + b.x * c.x - b.y * c.y, a.y + b.x * c.y + b.y * c.x);
}

DEFINE_CONV_DIRECT(f32,  float,    float,    0.0f, ID_CAST,     ID_CAST,     SCALAR_FMA)
DEFINE_CONV_DIRECT(f64,  double,   double,   0.0,  ID_CAST,     ID_CAST,     SCALAR_FMA)
DEFINE_CONV_DIRECT(f16,  uint16_t, float,    0.0f, f16_to_f32,  f32_to_f16,  SCALAR_FMA)
DEFINE_CONV_DIRECT(bf16, uint16_t, float,    0.0f, bf16_to_f32, f32_to_bf16, SCALAR_FMA)
DEFINE_CONV_DIRECT(i8,   int8_t,   int8_t,   0,    ID_CAST,     ID_CAST,     SCALAR_FMA)
DEFINE_CONV_DIRECT(i16,  int16_t,  int16_t,  0,    ID_CAST,     ID_CAST,     SCALAR_FMA)
DEFINE_CONV_DIRECT(i32,  int32_t,  int32_t,  0,    ID_CAST,     ID_CAST,     SCALAR_FMA)
DEFINE_CONV_DIRECT(i64,  int64_t,  int64_t,  0,    ID_CAST,     ID_CAST,     SCALAR_FMA)
DEFINE_CONV_DIRECT(u8,   uint8_t,  uint8_t,  0,    ID_CAST,     ID_CAST,     SCALAR_FMA)
DEFINE_CONV_DIRECT(u16,  uint16_t, uint16_t, 0,    ID_CAST,     ID_CAST,     SCALAR_FMA)
DEFINE_CONV_DIRECT(u32,  uint32_t, uint32_t, 0,    ID_CAST,     ID_CAST,     SCALAR_FMA)
DEFINE_CONV_DIRECT(u64,  uint64_t, uint64_t, 0,    ID_CAST,     ID_CAST,     SCALAR_FMA)
DEFINE_CONV_DIRECT(c64,  float2,   float2,   make_float2(0.0f, 0.0f), ID_CAST, ID_CAST, c64_fma)
DEFINE_CONV_DIRECT(c128, double2,  double2,  make_double2(0.0, 0.0),  ID_CAST, ID_CAST, c128_fma)

// ============================================================================
// 3. ReduceWindow (Sum=0, Product=1, Max=2, Min=3)
// ============================================================================

struct ReduceWindowSpec {
    uint64_t out_dims[MAX_BCAST_RANK];
    uint64_t in_dims[MAX_BCAST_RANK];
    uint64_t in_strides[MAX_BCAST_RANK];
    uint64_t win_dims[MAX_BCAST_RANK];
    uint64_t strides[MAX_BCAST_RANK];
    uint64_t base_dilations[MAX_BCAST_RANK];
    uint64_t win_dilations[MAX_BCAST_RANK];
    int64_t  pad_low[MAX_BCAST_RANK];
    uint64_t win_size;
    uint32_t rank;
    uint32_t op;
};

__device__ __forceinline__ float rw_init_f32(uint32_t op) {
    if (op == 1) return 1.0f;
    if (op == 2) return -INFINITY;
    if (op == 3) return INFINITY;
    return 0.0f;
}
__device__ __forceinline__ float rw_comb_f32(float a, float b, uint32_t op) {
    if (op == 0) return a + b;
    if (op == 1) return a * b;
    if (op == 2) return (isnan(a) || isnan(b)) ? NAN : (a > b ? a : b);
    return (isnan(a) || isnan(b)) ? NAN : (a < b ? a : b);
}
__device__ __forceinline__ double rw_init_f64(uint32_t op) {
    if (op == 1) return 1.0;
    if (op == 2) return -static_cast<double>(INFINITY);
    if (op == 3) return static_cast<double>(INFINITY);
    return 0.0;
}
__device__ __forceinline__ double rw_comb_f64(double a, double b, uint32_t op) {
    if (op == 0) return a + b;
    if (op == 1) return a * b;
    if (op == 2) return (isnan(a) || isnan(b)) ? static_cast<double>(NAN) : (a > b ? a : b);
    return (isnan(a) || isnan(b)) ? static_cast<double>(NAN) : (a < b ? a : b);
}
template <typename T, T MIN_V, T MAX_V>
__device__ __forceinline__ T rw_init_int(uint32_t op) {
    if (op == 1) return static_cast<T>(1);
    if (op == 2) return MIN_V;
    if (op == 3) return MAX_V;
    return static_cast<T>(0);
}
template <typename T>
__device__ __forceinline__ T rw_comb_int(T a, T b, uint32_t op) {
    if (op == 0) return static_cast<T>(a + b);
    if (op == 1) return static_cast<T>(a * b);
    if (op == 2) return a > b ? a : b;
    return a < b ? a : b;
}

#define DEFINE_REDUCE_WINDOW(SUFFIX, IN_T, ACC_T, LOAD_EXPR, STORE_EXPR, INIT_FN, COMB_FN)               \
    extern "C" __global__ void reduce_window_##SUFFIX(                                                   \
        const IN_T* in, IN_T* out, uint64_t total, ReduceWindowSpec spec) {                              \
        uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                     \
        if (idx >= total) return;                                                                        \
        uint32_t out_coords[MAX_BCAST_RANK];                                                             \
        if (idx <= 0xFFFFFFFFULL) {                                                                      \
            uint32_t rem = static_cast<uint32_t>(idx);                                                   \
            for (int d = static_cast<int>(spec.rank) - 1; d >= 0; --d) {                                 \
                uint32_t dim = static_cast<uint32_t>(spec.out_dims[d]);                                  \
                uint32_t q = rem / dim;                                                                  \
                out_coords[d] = rem - q * dim;                                                           \
                rem = q;                                                                                 \
            }                                                                                            \
        } else {                                                                                         \
            uint64_t rem = idx;                                                                          \
            for (int d = static_cast<int>(spec.rank) - 1; d >= 0; --d) {                                 \
                out_coords[d] = static_cast<uint32_t>(rem % spec.out_dims[d]);                           \
                rem /= spec.out_dims[d];                                                                 \
            }                                                                                            \
        }                                                                                                \
        ACC_T acc = INIT_FN(spec.op);                                                                    \
        uint32_t win_sz = static_cast<uint32_t>(spec.win_size);                                          \
        for (uint32_t w = 0; w < win_sz; ++w) {                                                          \
            uint32_t rw = w;                                                                             \
            uint64_t in_off = 0;                                                                         \
            bool valid = true;                                                                           \
            for (int d = static_cast<int>(spec.rank) - 1; d >= 0; --d) {                                 \
                uint32_t wd = static_cast<uint32_t>(spec.win_dims[d]);                                   \
                uint32_t wc = 0;                                                                         \
                if (wd > 1U) {                                                                           \
                    uint32_t q = rw / wd;                                                                \
                    wc = rw - q * wd;                                                                    \
                    rw = q;                                                                              \
                }                                                                                        \
                uint32_t bd = static_cast<uint32_t>(spec.base_dilations[d]);                             \
                int32_t pos = static_cast<int32_t>(out_coords[d] * static_cast<uint32_t>(spec.strides[d]) + wc * static_cast<uint32_t>(spec.win_dilations[d])) - static_cast<int32_t>(spec.pad_low[d]); \
                if (bd == 1U) {                                                                          \
                    if (pos < 0 || pos >= static_cast<int32_t>(spec.in_dims[d])) { valid = false; break; } \
                } else {                                                                                 \
                    int32_t dil_dim = static_cast<int32_t>((static_cast<uint32_t>(spec.in_dims[d]) - 1U) * bd + 1U); \
                    if (pos < 0 || pos >= dil_dim || (static_cast<uint32_t>(pos) % bd) != 0U) { valid = false; break; } \
                    pos = static_cast<int32_t>(static_cast<uint32_t>(pos) / bd);                         \
                }                                                                                        \
                in_off += static_cast<uint64_t>(static_cast<uint32_t>(pos)) * spec.in_strides[d];        \
            }                                                                                            \
            if (valid) {                                                                                 \
                acc = COMB_FN(acc, LOAD_EXPR(in[in_off]), spec.op);                                      \
            }                                                                                            \
        }                                                                                                \
        out[idx] = STORE_EXPR(acc);                                                                      \
    }

DEFINE_REDUCE_WINDOW(f32,  float,    float,  ID_CAST,     ID_CAST,     rw_init_f32, rw_comb_f32)
DEFINE_REDUCE_WINDOW(f64,  double,   double, ID_CAST,     ID_CAST,     rw_init_f64, rw_comb_f64)
DEFINE_REDUCE_WINDOW(f16,  uint16_t, float,  f16_to_f32,  f32_to_f16,  rw_init_f32, rw_comb_f32)
DEFINE_REDUCE_WINDOW(bf16, uint16_t, float,  bf16_to_f32, f32_to_bf16, rw_init_f32, rw_comb_f32)

__device__ __forceinline__ int8_t   rwi_i8(uint32_t op)  { return rw_init_int<int8_t,   SCHAR_MIN, SCHAR_MAX>(op); }
__device__ __forceinline__ int16_t  rwi_i16(uint32_t op) { return rw_init_int<int16_t,  SHRT_MIN,  SHRT_MAX>(op); }
__device__ __forceinline__ int32_t  rwi_i32(uint32_t op) { return rw_init_int<int32_t,  INT_MIN,   INT_MAX>(op); }
__device__ __forceinline__ int64_t  rwi_i64(uint32_t op) { return rw_init_int<int64_t,  LLONG_MIN, LLONG_MAX>(op); }
__device__ __forceinline__ uint8_t  rwi_u8(uint32_t op)  { return rw_init_int<uint8_t,  0,         UCHAR_MAX>(op); }
__device__ __forceinline__ uint16_t rwi_u16(uint32_t op) { return rw_init_int<uint16_t, 0,         USHRT_MAX>(op); }
__device__ __forceinline__ uint32_t rwi_u32(uint32_t op) { return rw_init_int<uint32_t, 0,         UINT_MAX>(op); }
__device__ __forceinline__ uint64_t rwi_u64(uint32_t op) { return rw_init_int<uint64_t, 0,         ULLONG_MAX>(op); }

DEFINE_REDUCE_WINDOW(i8,  int8_t,   int8_t,   ID_CAST, ID_CAST, rwi_i8,  rw_comb_int<int8_t>)
DEFINE_REDUCE_WINDOW(i16, int16_t,  int16_t,  ID_CAST, ID_CAST, rwi_i16, rw_comb_int<int16_t>)
DEFINE_REDUCE_WINDOW(i32, int32_t,  int32_t,  ID_CAST, ID_CAST, rwi_i32, rw_comb_int<int32_t>)
DEFINE_REDUCE_WINDOW(i64, int64_t,  int64_t,  ID_CAST, ID_CAST, rwi_i64, rw_comb_int<int64_t>)
DEFINE_REDUCE_WINDOW(u8,  uint8_t,  uint8_t,  ID_CAST, ID_CAST, rwi_u8,  rw_comb_int<uint8_t>)
DEFINE_REDUCE_WINDOW(u16, uint16_t, uint16_t, ID_CAST, ID_CAST, rwi_u16, rw_comb_int<uint16_t>)
DEFINE_REDUCE_WINDOW(u32, uint32_t, uint32_t, ID_CAST, ID_CAST, rwi_u32, rw_comb_int<uint32_t>)
DEFINE_REDUCE_WINDOW(u64, uint64_t, uint64_t, ID_CAST, ID_CAST, rwi_u64, rw_comb_int<uint64_t>)

// Fast 128-bit vectorized 2x2 stride-2 NHWC MaxPool forward for Float32 (C % 4 == 0, pad == 0).
__device__ __forceinline__ float fmax_nan_f32(float a, float b) {
    return (isnan(a) || isnan(b)) ? NAN : (a > b ? a : b);
}

extern "C" __global__ void reduce_window_max_2x2_s2_nhwc_vec4_f32(
    const float4* __restrict__ in,
    float4* __restrict__ out,
    uint32_t total_vec4,
    uint32_t in_h,
    uint32_t in_w,
    uint32_t out_h,
    uint32_t out_w,
    uint32_t c_vec4) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec4) return;
    uint32_t tmp = idx / c_vec4;
    uint32_t c4 = idx - tmp * c_vec4;
    uint32_t tmp2 = tmp / out_w;
    uint32_t ow = tmp - tmp2 * out_w;
    uint32_t b = tmp2 / out_h;
    uint32_t oh = tmp2 - b * out_h;

    uint64_t row0 = (static_cast<uint64_t>(b) * in_h + (oh << 1)) * in_w + (ow << 1);
    uint64_t row1 = row0 + in_w;
    float4 v00 = in[row0 * c_vec4 + c4];
    float4 v01 = in[(row0 + 1U) * c_vec4 + c4];
    float4 v10 = in[row1 * c_vec4 + c4];
    float4 v11 = in[(row1 + 1U) * c_vec4 + c4];

    float4 res;
    res.x = fmax_nan_f32(fmax_nan_f32(v00.x, v01.x), fmax_nan_f32(v10.x, v11.x));
    res.y = fmax_nan_f32(fmax_nan_f32(v00.y, v01.y), fmax_nan_f32(v10.y, v11.y));
    res.z = fmax_nan_f32(fmax_nan_f32(v00.z, v01.z), fmax_nan_f32(v10.z, v11.z));
    res.w = fmax_nan_f32(fmax_nan_f32(v00.w, v01.w), fmax_nan_f32(v10.w, v11.w));
    out[idx] = res;
}

extern "C" __global__ void reduce_window_sum_2x2_s2_nhwc_vec4_f32(
    const float4* __restrict__ in,
    float4* __restrict__ out,
    uint32_t total_vec4,
    uint32_t in_h,
    uint32_t in_w,
    uint32_t out_h,
    uint32_t out_w,
    uint32_t c_vec4) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec4) return;
    uint32_t tmp = idx / c_vec4;
    uint32_t c4 = idx - tmp * c_vec4;
    uint32_t tmp2 = tmp / out_w;
    uint32_t ow = tmp - tmp2 * out_w;
    uint32_t b = tmp2 / out_h;
    uint32_t oh = tmp2 - b * out_h;

    uint64_t row0 = (static_cast<uint64_t>(b) * in_h + (oh << 1)) * in_w + (ow << 1);
    uint64_t row1 = row0 + in_w;
    float4 v00 = in[row0 * c_vec4 + c4];
    float4 v01 = in[(row0 + 1U) * c_vec4 + c4];
    float4 v10 = in[row1 * c_vec4 + c4];
    float4 v11 = in[(row1 + 1U) * c_vec4 + c4];

    float4 res;
    res.x = v00.x + v01.x + v10.x + v11.x;
    res.y = v00.y + v01.y + v10.y + v11.y;
    res.z = v00.z + v01.z + v10.z + v11.z;
    res.w = v00.w + v01.w + v10.w + v11.w;
    out[idx] = res;
}

// ============================================================================
// 3b. Fast 2D NCHW Spatial ReduceWindow (Max / Min / Sum / Product) &
//     Warp-Collaborative Global / Large-Window 2D NCHW ReduceWindow
// ============================================================================

struct ReduceWindow2DNCHWSpec {
    uint32_t batch_c;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t win_h;
    uint32_t win_w;
    uint32_t stride_h;
    uint32_t stride_w;
    int32_t  pad_h;
    int32_t  pad_w;
    uint32_t win_dil_h;
    uint32_t win_dil_w;
    uint32_t op; // 0=Sum, 1=Product, 2=Max, 3=Min
    double   post_scale;
};

template <int MODE> struct RW2DTraits;
template <> struct RW2DTraits<0> { // Float32
    using T = float;
    using AccT = float;
    static __device__ __forceinline__ AccT load(T v) { return v; }
    static __device__ __forceinline__ T store(AccT v) { return v; }
    static __device__ __forceinline__ AccT init(uint32_t op) { return rw_init_f32(op); }
    static __device__ __forceinline__ AccT comb(AccT a, AccT b, uint32_t op) { return rw_comb_f32(a, b, op); }
    static __device__ __forceinline__ AccT comb_max(AccT a, AccT b) { return (isnan(a) || isnan(b)) ? NAN : (a > b ? a : b); }
    static __device__ __forceinline__ AccT comb_min(AccT a, AccT b) { return (isnan(a) || isnan(b)) ? NAN : (a < b ? a : b); }
};
template <> struct RW2DTraits<1> { // Float64
    using T = double;
    using AccT = double;
    static __device__ __forceinline__ AccT load(T v) { return v; }
    static __device__ __forceinline__ T store(AccT v) { return v; }
    static __device__ __forceinline__ AccT init(uint32_t op) { return rw_init_f64(op); }
    static __device__ __forceinline__ AccT comb(AccT a, AccT b, uint32_t op) { return rw_comb_f64(a, b, op); }
    static __device__ __forceinline__ AccT comb_max(AccT a, AccT b) { return (isnan(a) || isnan(b)) ? static_cast<double>(NAN) : (a > b ? a : b); }
    static __device__ __forceinline__ AccT comb_min(AccT a, AccT b) { return (isnan(a) || isnan(b)) ? static_cast<double>(NAN) : (a < b ? a : b); }
};
template <> struct RW2DTraits<2> { // Float16
    using T = uint16_t;
    using AccT = float;
    static __device__ __forceinline__ AccT load(T v) { return f16_to_f32(v); }
    static __device__ __forceinline__ T store(AccT v) { return f32_to_f16(v); }
    static __device__ __forceinline__ AccT init(uint32_t op) { return rw_init_f32(op); }
    static __device__ __forceinline__ AccT comb(AccT a, AccT b, uint32_t op) { return rw_comb_f32(a, b, op); }
    static __device__ __forceinline__ AccT comb_max(AccT a, AccT b) { return (isnan(a) || isnan(b)) ? NAN : (a > b ? a : b); }
    static __device__ __forceinline__ AccT comb_min(AccT a, AccT b) { return (isnan(a) || isnan(b)) ? NAN : (a < b ? a : b); }
};
template <> struct RW2DTraits<3> { // BFloat16
    using T = uint16_t;
    using AccT = float;
    static __device__ __forceinline__ AccT load(T v) { return bf16_to_f32(v); }
    static __device__ __forceinline__ T store(AccT v) { return f32_to_bf16(v); }
    static __device__ __forceinline__ AccT init(uint32_t op) { return rw_init_f32(op); }
    static __device__ __forceinline__ AccT comb(AccT a, AccT b, uint32_t op) { return rw_comb_f32(a, b, op); }
    static __device__ __forceinline__ AccT comb_max(AccT a, AccT b) { return (isnan(a) || isnan(b)) ? NAN : (a > b ? a : b); }
    static __device__ __forceinline__ AccT comb_min(AccT a, AccT b) { return (isnan(a) || isnan(b)) ? NAN : (a < b ? a : b); }
};

template <int MODE>
__device__ __forceinline__ void reduce_window_2d_nchw_impl(
    const typename RW2DTraits<MODE>::T* __restrict__ in,
    typename RW2DTraits<MODE>::T* __restrict__ out,
    uint64_t total,
    ReduceWindow2DNCHWSpec s
) {
    using Tr = RW2DTraits<MODE>;
    using AccT = typename Tr::AccT;
    uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx64 >= total) return;
    uint32_t ow, oh, bc;
    if (idx64 <= 0xFFFFFFFFULL) {
        uint32_t idx = static_cast<uint32_t>(idx64);
        uint32_t t0 = idx / s.out_w;
        ow = idx - t0 * s.out_w;
        bc = t0 / s.out_h;
        oh = t0 - bc * s.out_h;
    } else {
        uint64_t t0 = idx64 / s.out_w;
        ow = static_cast<uint32_t>(idx64 - t0 * s.out_w);
        uint64_t bc64 = t0 / s.out_h;
        bc = static_cast<uint32_t>(bc64);
        oh = static_cast<uint32_t>(t0 - bc64 * s.out_h);
    }
    uint64_t in_plane = static_cast<uint64_t>(bc) * s.in_h * s.in_w;
    int32_t base_ih = static_cast<int32_t>(oh * s.stride_h) - s.pad_h;
    int32_t base_iw = static_cast<int32_t>(ow * s.stride_w) - s.pad_w;
    int32_t in_h_i = static_cast<int32_t>(s.in_h);
    int32_t in_w_i = static_cast<int32_t>(s.in_w);
    AccT acc = Tr::init(s.op);

    if (s.win_dil_h == 1U && s.win_dil_w == 1U) {
        int32_t ih_lo = base_ih > 0 ? base_ih : 0;
        int32_t ih_hi = base_ih + static_cast<int32_t>(s.win_h);
        if (ih_hi > in_h_i) ih_hi = in_h_i;
        int32_t iw_lo = base_iw > 0 ? base_iw : 0;
        int32_t iw_hi = base_iw + static_cast<int32_t>(s.win_w);
        if (iw_hi > in_w_i) iw_hi = in_w_i;

        if (s.op == 2U) {
            for (int32_t ih = ih_lo; ih < ih_hi; ++ih) {
                const typename Tr::T* row = in + in_plane + static_cast<uint64_t>(ih) * s.in_w;
                for (int32_t iw = iw_lo; iw < iw_hi; ++iw) {
                    acc = Tr::comb_max(acc, Tr::load(row[iw]));
                }
            }
        } else if (s.op == 0U) {
            for (int32_t ih = ih_lo; ih < ih_hi; ++ih) {
                const typename Tr::T* row = in + in_plane + static_cast<uint64_t>(ih) * s.in_w;
                for (int32_t iw = iw_lo; iw < iw_hi; ++iw) {
                    acc += Tr::load(row[iw]);
                }
            }
        } else if (s.op == 3U) {
            for (int32_t ih = ih_lo; ih < ih_hi; ++ih) {
                const typename Tr::T* row = in + in_plane + static_cast<uint64_t>(ih) * s.in_w;
                for (int32_t iw = iw_lo; iw < iw_hi; ++iw) {
                    acc = Tr::comb_min(acc, Tr::load(row[iw]));
                }
            }
        } else {
            for (int32_t ih = ih_lo; ih < ih_hi; ++ih) {
                const typename Tr::T* row = in + in_plane + static_cast<uint64_t>(ih) * s.in_w;
                for (int32_t iw = iw_lo; iw < iw_hi; ++iw) {
                    acc *= Tr::load(row[iw]);
                }
            }
        }
    } else {
        for (uint32_t wh = 0U; wh < s.win_h; ++wh) {
            int32_t ih = base_ih + static_cast<int32_t>(wh * s.win_dil_h);
            if (ih < 0 || ih >= in_h_i) continue;
            const typename Tr::T* row = in + in_plane + static_cast<uint64_t>(ih) * s.in_w;
            for (uint32_t ww = 0U; ww < s.win_w; ++ww) {
                int32_t iw = base_iw + static_cast<int32_t>(ww * s.win_dil_w);
                if (iw >= 0 && iw < in_w_i) {
                    acc = Tr::comb(acc, Tr::load(row[iw]), s.op);
                }
            }
        }
    }
    if (s.op == 0U && s.post_scale != 1.0) {
        acc *= static_cast<AccT>(s.post_scale);
    }
    out[idx64] = Tr::store(acc);
}

// Warp-collaborative 2D NCHW spatial ReduceWindow (1 warp = 32 lanes per output element,
// 4 warps = 128 threads per CTA). Ideal for GlobalAvgPool / GlobalMaxPool and large windows.
template <int MODE>
__device__ __forceinline__ void reduce_window_2d_nchw_global_impl(
    const typename RW2DTraits<MODE>::T* __restrict__ in,
    typename RW2DTraits<MODE>::T* __restrict__ out,
    uint64_t total,
    ReduceWindow2DNCHWSpec s
) {
    using Tr = RW2DTraits<MODE>;
    using AccT = typename Tr::AccT;
    uint32_t lane = threadIdx.x & 31U;
    uint64_t idx64 = (static_cast<uint64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (idx64 >= total) return;

    uint32_t ow, oh, bc;
    if (idx64 <= 0xFFFFFFFFULL) {
        uint32_t idx = static_cast<uint32_t>(idx64);
        uint32_t t0 = idx / s.out_w;
        ow = idx - t0 * s.out_w;
        bc = t0 / s.out_h;
        oh = t0 - bc * s.out_h;
    } else {
        uint64_t t0 = idx64 / s.out_w;
        ow = static_cast<uint32_t>(idx64 - t0 * s.out_w);
        uint64_t bc64 = t0 / s.out_h;
        bc = static_cast<uint32_t>(bc64);
        oh = static_cast<uint32_t>(t0 - bc64 * s.out_h);
    }

    uint64_t in_plane = static_cast<uint64_t>(bc) * s.in_h * s.in_w;
    int32_t base_ih = static_cast<int32_t>(oh * s.stride_h) - s.pad_h;
    int32_t base_iw = static_cast<int32_t>(ow * s.stride_w) - s.pad_w;
    int32_t ih_lo = base_ih > 0 ? base_ih : 0;
    int32_t ih_hi = base_ih + static_cast<int32_t>(s.win_h);
    if (ih_hi > static_cast<int32_t>(s.in_h)) ih_hi = static_cast<int32_t>(s.in_h);
    int32_t iw_lo = base_iw > 0 ? base_iw : 0;
    int32_t iw_hi = base_iw + static_cast<int32_t>(s.win_w);
    if (iw_hi > static_cast<int32_t>(s.in_w)) iw_hi = static_cast<int32_t>(s.in_w);

    AccT acc = Tr::init(s.op);
    if (ih_lo < ih_hi && iw_lo < iw_hi) {
        uint32_t span_h = static_cast<uint32_t>(ih_hi - ih_lo);
        uint32_t span_w = static_cast<uint32_t>(iw_hi - iw_lo);
        if (iw_lo == 0 && span_w == s.in_w) {
            // Contiguous rows: linear coalesced 32-lane sweep!
            const typename Tr::T* ptr = in + in_plane + static_cast<uint64_t>(ih_lo) * s.in_w;
            uint64_t count = static_cast<uint64_t>(span_h) * span_w;
            if (s.op == 0U) {
                for (uint64_t i = lane; i < count; i += 32ULL) {
                    acc += Tr::load(ptr[i]);
                }
            } else if (s.op == 2U) {
                for (uint64_t i = lane; i < count; i += 32ULL) {
                    acc = Tr::comb_max(acc, Tr::load(ptr[i]));
                }
            } else {
                for (uint64_t i = lane; i < count; i += 32ULL) {
                    acc = Tr::comb(acc, Tr::load(ptr[i]), s.op);
                }
            }
        } else {
            uint64_t count = static_cast<uint64_t>(span_h) * span_w;
            for (uint64_t i = lane; i < count; i += 32ULL) {
                uint32_t dh = static_cast<uint32_t>(i / span_w);
                uint32_t dw = static_cast<uint32_t>(i - static_cast<uint64_t>(dh) * span_w);
                uint64_t off = in_plane + static_cast<uint64_t>(ih_lo + static_cast<int32_t>(dh)) * s.in_w +
                               static_cast<uint64_t>(iw_lo + static_cast<int32_t>(dw));
                acc = Tr::comb(acc, Tr::load(in[off]), s.op);
            }
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        AccT other = __shfl_down_sync(0xFFFFFFFFU, acc, offset);
        acc = Tr::comb(acc, other, s.op);
    }
    if (lane == 0U) {
        if (s.op == 0U && s.post_scale != 1.0) {
            acc *= static_cast<AccT>(s.post_scale);
        }
        out[idx64] = Tr::store(acc);
    }
}

#define DEFINE_REDUCE_WINDOW_2D_NCHW(SUFFIX, MODE)                                                        \
    extern "C" __global__ void reduce_window_2d_nchw_##SUFFIX(                                            \
        const RW2DTraits<MODE>::T* __restrict__ in,                                                       \
        RW2DTraits<MODE>::T* __restrict__ out,                                                            \
        uint64_t total,                                                                                   \
        ReduceWindow2DNCHWSpec s                                                                          \
    ) {                                                                                                   \
        reduce_window_2d_nchw_impl<MODE>(in, out, total, s);                                              \
    }                                                                                                     \
    extern "C" __global__ void reduce_window_2d_nchw_global_##SUFFIX(                                     \
        const RW2DTraits<MODE>::T* __restrict__ in,                                                       \
        RW2DTraits<MODE>::T* __restrict__ out,                                                            \
        uint64_t total,                                                                                   \
        ReduceWindow2DNCHWSpec s                                                                          \
    ) {                                                                                                   \
        reduce_window_2d_nchw_global_impl<MODE>(in, out, total, s);                                       \
    }

DEFINE_REDUCE_WINDOW_2D_NCHW(f32,  0)
DEFINE_REDUCE_WINDOW_2D_NCHW(f64,  1)
DEFINE_REDUCE_WINDOW_2D_NCHW(f16,  2)
DEFINE_REDUCE_WINDOW_2D_NCHW(bf16, 3)

// ============================================================================
// 3c. Fast 2D NHWC Spatial & Global ReduceWindow (Max / Min / Sum / Product)
//     Adjacent threads process adjacent channels for 100% coalesced reads/writes
//     with 128-bit vectorized paths for F32 (vec4) and F16/BF16 (vec8).
// ============================================================================

struct ReduceWindow2DNHWCSpec {
    uint32_t batch;
    uint32_t channels;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t win_h;
    uint32_t win_w;
    uint32_t stride_h;
    uint32_t stride_w;
    int32_t  pad_h;
    int32_t  pad_w;
    uint32_t win_dil_h;
    uint32_t win_dil_w;
    uint32_t op; // 0=Sum, 1=Product, 2=Max, 3=Min
    uint32_t _pad0;
    double   post_scale;
};

template <int MODE>
__device__ __forceinline__ void reduce_window_2d_nhwc_impl(
    const typename RW2DTraits<MODE>::T* __restrict__ in,
    typename RW2DTraits<MODE>::T* __restrict__ out,
    uint64_t total,
    ReduceWindow2DNHWCSpec s
) {
    using Tr = RW2DTraits<MODE>;
    using AccT = typename Tr::AccT;
    uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx64 >= total) return;
    uint32_t c, ow, oh, b;
    if (idx64 <= 0xFFFFFFFFULL) {
        uint32_t idx = static_cast<uint32_t>(idx64);
        uint32_t t0 = idx / s.channels;
        c = idx - t0 * s.channels;
        uint32_t t1 = t0 / s.out_w;
        ow = t0 - t1 * s.out_w;
        b = t1 / s.out_h;
        oh = t1 - b * s.out_h;
    } else {
        uint64_t t0 = idx64 / s.channels;
        c = static_cast<uint32_t>(idx64 - t0 * s.channels);
        uint64_t t1 = t0 / s.out_w;
        ow = static_cast<uint32_t>(t0 - t1 * s.out_w);
        uint64_t b64 = t1 / s.out_h;
        b = static_cast<uint32_t>(b64);
        oh = static_cast<uint32_t>(t1 - b64 * s.out_h);
    }
    uint64_t in_batch_base = static_cast<uint64_t>(b) * s.in_h * s.in_w * s.channels + c;
    uint64_t in_row_stride = static_cast<uint64_t>(s.in_w) * s.channels;
    int32_t base_ih = static_cast<int32_t>(oh * s.stride_h) - s.pad_h;
    int32_t base_iw = static_cast<int32_t>(ow * s.stride_w) - s.pad_w;
    int32_t in_h_i = static_cast<int32_t>(s.in_h);
    int32_t in_w_i = static_cast<int32_t>(s.in_w);
    AccT acc = Tr::init(s.op);
    if (s.win_dil_h == 1U && s.win_dil_w == 1U) {
        int32_t ih_lo = base_ih > 0 ? base_ih : 0;
        int32_t ih_hi = base_ih + static_cast<int32_t>(s.win_h);
        if (ih_hi > in_h_i) ih_hi = in_h_i;
        int32_t iw_lo = base_iw > 0 ? base_iw : 0;
        int32_t iw_hi = base_iw + static_cast<int32_t>(s.win_w);
        if (iw_hi > in_w_i) iw_hi = in_w_i;
        for (int32_t ih = ih_lo; ih < ih_hi; ++ih) {
            uint64_t row = in_batch_base + static_cast<uint64_t>(ih) * in_row_stride;
            for (int32_t iw = iw_lo; iw < iw_hi; ++iw) {
                acc = Tr::comb(acc, Tr::load(in[row + static_cast<uint64_t>(iw) * s.channels]), s.op);
            }
        }
    } else {
        for (uint32_t wh = 0U; wh < s.win_h; ++wh) {
            int32_t ih = base_ih + static_cast<int32_t>(wh * s.win_dil_h);
            if (ih < 0 || ih >= in_h_i) continue;
            uint64_t row = in_batch_base + static_cast<uint64_t>(ih) * in_row_stride;
            for (uint32_t ww = 0U; ww < s.win_w; ++ww) {
                int32_t iw = base_iw + static_cast<int32_t>(ww * s.win_dil_w);
                if (iw >= 0 && iw < in_w_i) {
                    acc = Tr::comb(acc, Tr::load(in[row + static_cast<uint64_t>(iw) * s.channels]), s.op);
                }
            }
        }
    }
    if (s.op == 0U && s.post_scale != 1.0) {
        acc *= static_cast<AccT>(s.post_scale);
    }
    out[idx64] = Tr::store(acc);
}

#define DEFINE_REDUCE_WINDOW_2D_NHWC(SUFFIX, MODE)                                                        \
    extern "C" __global__ void reduce_window_2d_nhwc_##SUFFIX(                                            \
        const RW2DTraits<MODE>::T* __restrict__ in,                                                       \
        RW2DTraits<MODE>::T* __restrict__ out,                                                            \
        uint64_t total,                                                                                   \
        ReduceWindow2DNHWCSpec s                                                                          \
    ) {                                                                                                   \
        reduce_window_2d_nhwc_impl<MODE>(in, out, total, s);                                              \
    }

DEFINE_REDUCE_WINDOW_2D_NHWC(f32,  0)
DEFINE_REDUCE_WINDOW_2D_NHWC(f64,  1)
DEFINE_REDUCE_WINDOW_2D_NHWC(f16,  2)
DEFINE_REDUCE_WINDOW_2D_NHWC(bf16, 3)

extern "C" __global__ void reduce_window_2d_nhwc_vec4_f32(
    const float4* __restrict__ in,
    float4* __restrict__ out,
    uint64_t total_vec,
    ReduceWindow2DNHWCSpec s
) {
    uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx64 >= total_vec) return;
    uint32_t c_vec = s.channels >> 2;
    uint32_t c, ow, oh, b;
    if (idx64 <= 0xFFFFFFFFULL) {
        uint32_t idx = static_cast<uint32_t>(idx64);
        uint32_t t0 = idx / c_vec;
        c = idx - t0 * c_vec;
        uint32_t t1 = t0 / s.out_w;
        ow = t0 - t1 * s.out_w;
        b = t1 / s.out_h;
        oh = t1 - b * s.out_h;
    } else {
        uint64_t t0 = idx64 / c_vec;
        c = static_cast<uint32_t>(idx64 - t0 * c_vec);
        uint64_t t1 = t0 / s.out_w;
        ow = static_cast<uint32_t>(t0 - t1 * s.out_w);
        uint64_t b64 = t1 / s.out_h;
        b = static_cast<uint32_t>(b64);
        oh = static_cast<uint32_t>(t1 - b64 * s.out_h);
    }
    uint64_t in_batch_base = static_cast<uint64_t>(b) * s.in_h * s.in_w * c_vec + c;
    uint64_t in_row_stride = static_cast<uint64_t>(s.in_w) * c_vec;
    int32_t base_ih = static_cast<int32_t>(oh * s.stride_h) - s.pad_h;
    int32_t base_iw = static_cast<int32_t>(ow * s.stride_w) - s.pad_w;
    int32_t in_h_i = static_cast<int32_t>(s.in_h);
    int32_t in_w_i = static_cast<int32_t>(s.in_w);
    float init_v = rw_init_f32(s.op);
    float a0 = init_v, a1 = init_v, a2 = init_v, a3 = init_v;
    if (s.win_dil_h == 1U && s.win_dil_w == 1U) {
        int32_t ih_lo = base_ih > 0 ? base_ih : 0;
        int32_t ih_hi = base_ih + static_cast<int32_t>(s.win_h);
        if (ih_hi > in_h_i) ih_hi = in_h_i;
        int32_t iw_lo = base_iw > 0 ? base_iw : 0;
        int32_t iw_hi = base_iw + static_cast<int32_t>(s.win_w);
        if (iw_hi > in_w_i) iw_hi = in_w_i;
        if (s.op == 2U) {
            for (int32_t ih = ih_lo; ih < ih_hi; ++ih) {
                uint64_t row = in_batch_base + static_cast<uint64_t>(ih) * in_row_stride;
                for (int32_t iw = iw_lo; iw < iw_hi; ++iw) {
                    float4 v = in[row + static_cast<uint64_t>(iw) * c_vec];
                    a0 = fmax_nan_f32(a0, v.x); a1 = fmax_nan_f32(a1, v.y);
                    a2 = fmax_nan_f32(a2, v.z); a3 = fmax_nan_f32(a3, v.w);
                }
            }
        } else if (s.op == 0U) {
            for (int32_t ih = ih_lo; ih < ih_hi; ++ih) {
                uint64_t row = in_batch_base + static_cast<uint64_t>(ih) * in_row_stride;
                for (int32_t iw = iw_lo; iw < iw_hi; ++iw) {
                    float4 v = in[row + static_cast<uint64_t>(iw) * c_vec];
                    a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
                }
            }
        } else {
            for (int32_t ih = ih_lo; ih < ih_hi; ++ih) {
                uint64_t row = in_batch_base + static_cast<uint64_t>(ih) * in_row_stride;
                for (int32_t iw = iw_lo; iw < iw_hi; ++iw) {
                    float4 v = in[row + static_cast<uint64_t>(iw) * c_vec];
                    a0 = rw_comb_f32(a0, v.x, s.op); a1 = rw_comb_f32(a1, v.y, s.op);
                    a2 = rw_comb_f32(a2, v.z, s.op); a3 = rw_comb_f32(a3, v.w, s.op);
                }
            }
        }
    } else {
        for (uint32_t wh = 0U; wh < s.win_h; ++wh) {
            int32_t ih = base_ih + static_cast<int32_t>(wh * s.win_dil_h);
            if (ih < 0 || ih >= in_h_i) continue;
            uint64_t row = in_batch_base + static_cast<uint64_t>(ih) * in_row_stride;
            for (uint32_t ww = 0U; ww < s.win_w; ++ww) {
                int32_t iw = base_iw + static_cast<int32_t>(ww * s.win_dil_w);
                if (iw >= 0 && iw < in_w_i) {
                    float4 v = in[row + static_cast<uint64_t>(iw) * c_vec];
                    a0 = rw_comb_f32(a0, v.x, s.op); a1 = rw_comb_f32(a1, v.y, s.op);
                    a2 = rw_comb_f32(a2, v.z, s.op); a3 = rw_comb_f32(a3, v.w, s.op);
                }
            }
        }
    }
    if (s.op == 0U && s.post_scale != 1.0) {
        float sc = static_cast<float>(s.post_scale);
        a0 *= sc; a1 *= sc; a2 *= sc; a3 *= sc;
    }
    out[idx64] = make_float4(a0, a1, a2, a3);
}

template <bool IS_BF16>
__device__ __forceinline__ void reduce_window_2d_nhwc_vec8_half_impl(
    const uint4* __restrict__ in,
    uint4* __restrict__ out,
    uint64_t total_vec,
    ReduceWindow2DNHWCSpec s
) {
    uint64_t idx64 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx64 >= total_vec) return;
    uint32_t c_vec = s.channels >> 3;
    uint32_t c, ow, oh, b;
    if (idx64 <= 0xFFFFFFFFULL) {
        uint32_t idx = static_cast<uint32_t>(idx64);
        uint32_t t0 = idx / c_vec;
        c = idx - t0 * c_vec;
        uint32_t t1 = t0 / s.out_w;
        ow = t0 - t1 * s.out_w;
        b = t1 / s.out_h;
        oh = t1 - b * s.out_h;
    } else {
        uint64_t t0 = idx64 / c_vec;
        c = static_cast<uint32_t>(idx64 - t0 * c_vec);
        uint64_t t1 = t0 / s.out_w;
        ow = static_cast<uint32_t>(t0 - t1 * s.out_w);
        uint64_t b64 = t1 / s.out_h;
        b = static_cast<uint32_t>(b64);
        oh = static_cast<uint32_t>(t1 - b64 * s.out_h);
    }
    uint64_t in_batch_base = static_cast<uint64_t>(b) * s.in_h * s.in_w * c_vec + c;
    uint64_t in_row_stride = static_cast<uint64_t>(s.in_w) * c_vec;
    int32_t base_ih = static_cast<int32_t>(oh * s.stride_h) - s.pad_h;
    int32_t base_iw = static_cast<int32_t>(ow * s.stride_w) - s.pad_w;
    int32_t in_h_i = static_cast<int32_t>(s.in_h);
    int32_t in_w_i = static_cast<int32_t>(s.in_w);
    float init_v = rw_init_f32(s.op);
    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = init_v;
    if (s.win_dil_h == 1U && s.win_dil_w == 1U) {
        int32_t ih_lo = base_ih > 0 ? base_ih : 0;
        int32_t ih_hi = base_ih + static_cast<int32_t>(s.win_h);
        if (ih_hi > in_h_i) ih_hi = in_h_i;
        int32_t iw_lo = base_iw > 0 ? base_iw : 0;
        int32_t iw_hi = base_iw + static_cast<int32_t>(s.win_w);
        if (iw_hi > in_w_i) iw_hi = in_w_i;
        for (int32_t ih = ih_lo; ih < ih_hi; ++ih) {
            uint64_t row = in_batch_base + static_cast<uint64_t>(ih) * in_row_stride;
            for (int32_t iw = iw_lo; iw < iw_hi; ++iw) {
                uint4 raw = in[row + static_cast<uint64_t>(iw) * c_vec];
                const uint16_t* p = reinterpret_cast<const uint16_t*>(&raw);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float vf = IS_BF16 ? bf16_to_f32(p[j]) : f16_to_f32(p[j]);
                    acc[j] = rw_comb_f32(acc[j], vf, s.op);
                }
            }
        }
    } else {
        for (uint32_t wh = 0U; wh < s.win_h; ++wh) {
            int32_t ih = base_ih + static_cast<int32_t>(wh * s.win_dil_h);
            if (ih < 0 || ih >= in_h_i) continue;
            uint64_t row = in_batch_base + static_cast<uint64_t>(ih) * in_row_stride;
            for (uint32_t ww = 0U; ww < s.win_w; ++ww) {
                int32_t iw = base_iw + static_cast<int32_t>(ww * s.win_dil_w);
                if (iw >= 0 && iw < in_w_i) {
                    uint4 raw = in[row + static_cast<uint64_t>(iw) * c_vec];
                    const uint16_t* p = reinterpret_cast<const uint16_t*>(&raw);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float vf = IS_BF16 ? bf16_to_f32(p[j]) : f16_to_f32(p[j]);
                        acc[j] = rw_comb_f32(acc[j], vf, s.op);
                    }
                }
            }
        }
    }
    uint4 ov;
    uint16_t* op = reinterpret_cast<uint16_t*>(&ov);
    float sc = (s.op == 0U && s.post_scale != 1.0) ? static_cast<float>(s.post_scale) : 1.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float val = acc[j] * sc;
        op[j] = IS_BF16 ? f32_to_bf16(val) : f32_to_f16(val);
    }
    out[idx64] = ov;
}

extern "C" __global__ void reduce_window_2d_nhwc_vec8_f16(
    const uint4* __restrict__ in, uint4* __restrict__ out, uint64_t total_vec, ReduceWindow2DNHWCSpec s
) {
    reduce_window_2d_nhwc_vec8_half_impl<false>(in, out, total_vec, s);
}

extern "C" __global__ void reduce_window_2d_nhwc_vec8_bf16(
    const uint4* __restrict__ in, uint4* __restrict__ out, uint64_t total_vec, ReduceWindow2DNHWCSpec s
) {
    reduce_window_2d_nhwc_vec8_half_impl<true>(in, out, total_vec, s);
}

// 2D block-collaborative global (out_h == 1, out_w == 1) NHWC ReduceWindow:
// blockDim = (8, 32, 1), gridDim = ((c_count + 7) / 8, min(batch, 65535), 1).
// tx in [0..7] sweeps adjacent channels (100% coalesced), ty in [0..31] splits H*W across 32 workers.
template <int MODE>
__device__ __forceinline__ void reduce_window_2d_nhwc_global_impl(
    const typename RW2DTraits<MODE>::T* __restrict__ in,
    typename RW2DTraits<MODE>::T* __restrict__ out,
    ReduceWindow2DNHWCSpec s
) {
    using Tr = RW2DTraits<MODE>;
    using AccT = typename Tr::AccT;
    __shared__ AccT smem[32][8];
    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t c = blockIdx.x * 8U + tx;
    int32_t in_h_i = static_cast<int32_t>(s.in_h);
    int32_t in_w_i = static_cast<int32_t>(s.in_w);
    int32_t ih_lo = (-s.pad_h) > 0 ? (-s.pad_h) : 0;
    int32_t ih_hi = (-s.pad_h) + static_cast<int32_t>(s.win_h);
    if (ih_hi > in_h_i) ih_hi = in_h_i;
    int32_t iw_lo = (-s.pad_w) > 0 ? (-s.pad_w) : 0;
    int32_t iw_hi = (-s.pad_w) + static_cast<int32_t>(s.win_w);
    if (iw_hi > in_w_i) iw_hi = in_w_i;
    uint32_t span_h = (ih_hi > ih_lo) ? static_cast<uint32_t>(ih_hi - ih_lo) : 0U;
    uint32_t span_w = (iw_hi > iw_lo) ? static_cast<uint32_t>(iw_hi - iw_lo) : 0U;
    uint32_t span_hw = span_h * span_w;
    bool full_plane = (ih_lo == 0 && iw_lo == 0 && span_h == s.in_h && span_w == s.in_w);
    uint64_t in_batch_stride = static_cast<uint64_t>(s.in_h) * s.in_w * s.channels;

    for (uint32_t b = blockIdx.y; b < s.batch; b += gridDim.y) {
        AccT acc = Tr::init(s.op);
        if (c < s.channels && span_hw > 0U) {
            uint64_t base = static_cast<uint64_t>(b) * in_batch_stride + c;
            if (full_plane) {
                for (uint32_t i = ty; i < span_hw; i += 32U) {
                    acc = Tr::comb(acc, Tr::load(in[base + static_cast<uint64_t>(i) * s.channels]), s.op);
                }
            } else {
                for (uint32_t i = ty; i < span_hw; i += 32U) {
                    uint32_t dh = i / span_w;
                    uint32_t dw = i - dh * span_w;
                    uint64_t pix = static_cast<uint64_t>(ih_lo + static_cast<int32_t>(dh)) * s.in_w +
                                   static_cast<uint64_t>(iw_lo + static_cast<int32_t>(dw));
                    acc = Tr::comb(acc, Tr::load(in[base + pix * s.channels]), s.op);
                }
            }
        }
        smem[ty][tx] = acc;
        __syncthreads();
        for (uint32_t st = 16U; st > 0U; st >>= 1) {
            if (ty < st) {
                smem[ty][tx] = Tr::comb(smem[ty][tx], smem[ty + st][tx], s.op);
            }
            __syncthreads();
        }
        if (ty == 0U && c < s.channels) {
            AccT res = smem[0][tx];
            if (s.op == 0U && s.post_scale != 1.0) {
                res *= static_cast<AccT>(s.post_scale);
            }
            out[static_cast<uint64_t>(b) * s.channels + c] = Tr::store(res);
        }
        if (b + gridDim.y < s.batch) {
            __syncthreads();
        }
    }
}

#define DEFINE_REDUCE_WINDOW_2D_NHWC_GLOBAL(SUFFIX, MODE)                                                 \
    extern "C" __global__ void reduce_window_2d_nhwc_global_##SUFFIX(                                     \
        const RW2DTraits<MODE>::T* __restrict__ in,                                                       \
        RW2DTraits<MODE>::T* __restrict__ out,                                                            \
        ReduceWindow2DNHWCSpec s                                                                          \
    ) {                                                                                                   \
        reduce_window_2d_nhwc_global_impl<MODE>(in, out, s);                                              \
    }

DEFINE_REDUCE_WINDOW_2D_NHWC_GLOBAL(f32,  0)
DEFINE_REDUCE_WINDOW_2D_NHWC_GLOBAL(f64,  1)
DEFINE_REDUCE_WINDOW_2D_NHWC_GLOBAL(f16,  2)
DEFINE_REDUCE_WINDOW_2D_NHWC_GLOBAL(bf16, 3)

extern "C" __global__ void reduce_window_2d_nhwc_global_vec4_f32(
    const float4* __restrict__ in,
    float4* __restrict__ out,
    ReduceWindow2DNHWCSpec s
) {
    __shared__ float4 smem[32][8];
    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t c_vec = s.channels >> 2;
    uint32_t c = blockIdx.x * 8U + tx;
    int32_t in_h_i = static_cast<int32_t>(s.in_h);
    int32_t in_w_i = static_cast<int32_t>(s.in_w);
    int32_t ih_lo = (-s.pad_h) > 0 ? (-s.pad_h) : 0;
    int32_t ih_hi = (-s.pad_h) + static_cast<int32_t>(s.win_h);
    if (ih_hi > in_h_i) ih_hi = in_h_i;
    int32_t iw_lo = (-s.pad_w) > 0 ? (-s.pad_w) : 0;
    int32_t iw_hi = (-s.pad_w) + static_cast<int32_t>(s.win_w);
    if (iw_hi > in_w_i) iw_hi = in_w_i;
    uint32_t span_h = (ih_hi > ih_lo) ? static_cast<uint32_t>(ih_hi - ih_lo) : 0U;
    uint32_t span_w = (iw_hi > iw_lo) ? static_cast<uint32_t>(iw_hi - iw_lo) : 0U;
    uint32_t span_hw = span_h * span_w;
    bool full_plane = (ih_lo == 0 && iw_lo == 0 && span_h == s.in_h && span_w == s.in_w);
    uint64_t in_batch_stride = static_cast<uint64_t>(s.in_h) * s.in_w * c_vec;
    float init_v = rw_init_f32(s.op);

    for (uint32_t b = blockIdx.y; b < s.batch; b += gridDim.y) {
        float4 acc = make_float4(init_v, init_v, init_v, init_v);
        if (c < c_vec && span_hw > 0U) {
            uint64_t base = static_cast<uint64_t>(b) * in_batch_stride + c;
            if (full_plane && s.op == 0U) {
                for (uint32_t i = ty; i < span_hw; i += 32U) {
                    float4 v = in[base + static_cast<uint64_t>(i) * c_vec];
                    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                }
            } else if (full_plane && s.op == 2U) {
                for (uint32_t i = ty; i < span_hw; i += 32U) {
                    float4 v = in[base + static_cast<uint64_t>(i) * c_vec];
                    acc.x = fmax_nan_f32(acc.x, v.x); acc.y = fmax_nan_f32(acc.y, v.y);
                    acc.z = fmax_nan_f32(acc.z, v.z); acc.w = fmax_nan_f32(acc.w, v.w);
                }
            } else {
                for (uint32_t i = ty; i < span_hw; i += 32U) {
                    uint64_t pix = i;
                    if (!full_plane) {
                        uint32_t dh = i / span_w;
                        uint32_t dw = i - dh * span_w;
                        pix = static_cast<uint64_t>(ih_lo + static_cast<int32_t>(dh)) * s.in_w +
                              static_cast<uint64_t>(iw_lo + static_cast<int32_t>(dw));
                    }
                    float4 v = in[base + pix * c_vec];
                    acc.x = rw_comb_f32(acc.x, v.x, s.op); acc.y = rw_comb_f32(acc.y, v.y, s.op);
                    acc.z = rw_comb_f32(acc.z, v.z, s.op); acc.w = rw_comb_f32(acc.w, v.w, s.op);
                }
            }
        }
        smem[ty][tx] = acc;
        __syncthreads();
        for (uint32_t st = 16U; st > 0U; st >>= 1) {
            if (ty < st) {
                float4 a = smem[ty][tx];
                float4 o = smem[ty + st][tx];
                a.x = rw_comb_f32(a.x, o.x, s.op); a.y = rw_comb_f32(a.y, o.y, s.op);
                a.z = rw_comb_f32(a.z, o.z, s.op); a.w = rw_comb_f32(a.w, o.w, s.op);
                smem[ty][tx] = a;
            }
            __syncthreads();
        }
        if (ty == 0U && c < c_vec) {
            float4 res = smem[0][tx];
            if (s.op == 0U && s.post_scale != 1.0) {
                float sc = static_cast<float>(s.post_scale);
                res.x *= sc; res.y *= sc; res.z *= sc; res.w *= sc;
            }
            out[static_cast<uint64_t>(b) * c_vec + c] = res;
        }
        if (b + gridDim.y < s.batch) {
            __syncthreads();
        }
    }
}

template <bool IS_BF16>
__device__ __forceinline__ void reduce_window_2d_nhwc_global_vec8_half_impl(
    const uint4* __restrict__ in,
    uint4* __restrict__ out,
    ReduceWindow2DNHWCSpec s
) {
    __shared__ float smem[32][8][8];
    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t c_vec = s.channels >> 3;
    uint32_t c = blockIdx.x * 8U + tx;
    int32_t in_h_i = static_cast<int32_t>(s.in_h);
    int32_t in_w_i = static_cast<int32_t>(s.in_w);
    int32_t ih_lo = (-s.pad_h) > 0 ? (-s.pad_h) : 0;
    int32_t ih_hi = (-s.pad_h) + static_cast<int32_t>(s.win_h);
    if (ih_hi > in_h_i) ih_hi = in_h_i;
    int32_t iw_lo = (-s.pad_w) > 0 ? (-s.pad_w) : 0;
    int32_t iw_hi = (-s.pad_w) + static_cast<int32_t>(s.win_w);
    if (iw_hi > in_w_i) iw_hi = in_w_i;
    uint32_t span_h = (ih_hi > ih_lo) ? static_cast<uint32_t>(ih_hi - ih_lo) : 0U;
    uint32_t span_w = (iw_hi > iw_lo) ? static_cast<uint32_t>(iw_hi - iw_lo) : 0U;
    uint32_t span_hw = span_h * span_w;
    bool full_plane = (ih_lo == 0 && iw_lo == 0 && span_h == s.in_h && span_w == s.in_w);
    uint64_t in_batch_stride = static_cast<uint64_t>(s.in_h) * s.in_w * c_vec;
    float init_v = rw_init_f32(s.op);

    for (uint32_t b = blockIdx.y; b < s.batch; b += gridDim.y) {
        float acc[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = init_v;
        if (c < c_vec && span_hw > 0U) {
            uint64_t base = static_cast<uint64_t>(b) * in_batch_stride + c;
            for (uint32_t i = ty; i < span_hw; i += 32U) {
                uint64_t pix = i;
                if (!full_plane) {
                    uint32_t dh = i / span_w;
                    uint32_t dw = i - dh * span_w;
                    pix = static_cast<uint64_t>(ih_lo + static_cast<int32_t>(dh)) * s.in_w +
                          static_cast<uint64_t>(iw_lo + static_cast<int32_t>(dw));
                }
                uint4 raw = in[base + pix * c_vec];
                const uint16_t* p = reinterpret_cast<const uint16_t*>(&raw);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float vf = IS_BF16 ? bf16_to_f32(p[j]) : f16_to_f32(p[j]);
                    acc[j] = rw_comb_f32(acc[j], vf, s.op);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) smem[ty][tx][j] = acc[j];
        __syncthreads();
        for (uint32_t st = 16U; st > 0U; st >>= 1) {
            if (ty < st) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    smem[ty][tx][j] = rw_comb_f32(smem[ty][tx][j], smem[ty + st][tx][j], s.op);
                }
            }
            __syncthreads();
        }
        if (ty == 0U && c < c_vec) {
            uint4 ov;
            uint16_t* op = reinterpret_cast<uint16_t*>(&ov);
            float sc = (s.op == 0U && s.post_scale != 1.0) ? static_cast<float>(s.post_scale) : 1.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float val = smem[0][tx][j] * sc;
                op[j] = IS_BF16 ? f32_to_bf16(val) : f32_to_f16(val);
            }
            out[static_cast<uint64_t>(b) * c_vec + c] = ov;
        }
        if (b + gridDim.y < s.batch) {
            __syncthreads();
        }
    }
}

extern "C" __global__ void reduce_window_2d_nhwc_global_vec8_f16(
    const uint4* __restrict__ in, uint4* __restrict__ out, ReduceWindow2DNHWCSpec s
) {
    reduce_window_2d_nhwc_global_vec8_half_impl<false>(in, out, s);
}

extern "C" __global__ void reduce_window_2d_nhwc_global_vec8_bf16(
    const uint4* __restrict__ in, uint4* __restrict__ out, ReduceWindow2DNHWCSpec s
) {
    reduce_window_2d_nhwc_global_vec8_half_impl<true>(in, out, s);
}

// ============================================================================
// 4. SelectAndScatter (Max / Min; ties break to first index; overlapping windows sum)
// ============================================================================

struct SelectAndScatterSpec {
    uint64_t src_dims[MAX_BCAST_RANK];
    uint64_t op_dims[MAX_BCAST_RANK];
    uint64_t op_strides[MAX_BCAST_RANK];
    uint64_t win_dims[MAX_BCAST_RANK];
    uint64_t strides[MAX_BCAST_RANK];
    int64_t  pad_low[MAX_BCAST_RANK];
    uint64_t win_size;
    uint32_t rank;
    uint32_t is_min;
};

__device__ __forceinline__ void sas_atomic_add_f32(float* addr, float val) { atomicAdd(addr, val); }
__device__ __forceinline__ void sas_atomic_add_f64(double* addr, double val) {
    unsigned long long* a = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *a, assumed;
    do {
        assumed = old;
        double cur = __longlong_as_double(static_cast<long long>(assumed));
        unsigned long long next = static_cast<unsigned long long>(__double_as_longlong(cur + val));
        old = atomicCAS(a, assumed, next);
    } while (assumed != old);
}
__device__ __forceinline__ void sas_atomic_add_f16(uint16_t* base, uint64_t idx, uint16_t val) {
    float fv = f16_to_f32(val);
    uint32_t* word = reinterpret_cast<uint32_t*>(reinterpret_cast<uintptr_t>(base + idx) & ~uintptr_t(3));
    uint32_t shift = static_cast<uint32_t>(((reinterpret_cast<uintptr_t>(base + idx) & 3) * 8));
    uint32_t mask = 0xFFFFu << shift;
    uint32_t old = *word, assumed;
    do {
        assumed = old;
        uint16_t cur = static_cast<uint16_t>((assumed >> shift) & 0xFFFFu);
        uint16_t nxt = f32_to_f16(f16_to_f32(cur) + fv);
        uint32_t next_word = (assumed & ~mask) | (static_cast<uint32_t>(nxt) << shift);
        old = atomicCAS(word, assumed, next_word);
    } while (assumed != old);
}
__device__ __forceinline__ void sas_atomic_add_bf16(uint16_t* base, uint64_t idx, uint16_t val) {
    float fv = bf16_to_f32(val);
    uint32_t* word = reinterpret_cast<uint32_t*>(reinterpret_cast<uintptr_t>(base + idx) & ~uintptr_t(3));
    uint32_t shift = static_cast<uint32_t>(((reinterpret_cast<uintptr_t>(base + idx) & 3) * 8));
    uint32_t mask = 0xFFFFu << shift;
    uint32_t old = *word, assumed;
    do {
        assumed = old;
        uint16_t cur = static_cast<uint16_t>((assumed >> shift) & 0xFFFFu);
        uint16_t nxt = f32_to_bf16(bf16_to_f32(cur) + fv);
        uint32_t next_word = (assumed & ~mask) | (static_cast<uint32_t>(nxt) << shift);
        old = atomicCAS(word, assumed, next_word);
    } while (assumed != old);
}
__device__ __forceinline__ void sas_atomic_add_i32(int32_t* addr, int32_t val) { atomicAdd(addr, val); }
__device__ __forceinline__ void sas_atomic_add_u32(uint32_t* addr, uint32_t val) { atomicAdd(addr, val); }
__device__ __forceinline__ void sas_atomic_add_i64(int64_t* addr, int64_t val) {
    atomicAdd(reinterpret_cast<unsigned long long*>(addr), static_cast<unsigned long long>(val));
}
__device__ __forceinline__ void sas_atomic_add_u64(uint64_t* addr, uint64_t val) {
    atomicAdd(reinterpret_cast<unsigned long long*>(addr), static_cast<unsigned long long>(val));
}

#define DEFINE_SELECT_AND_SCATTER(SUFFIX, T, CMP_T, LOAD_EXPR, ADD_CALL)                                 \
    extern "C" __global__ void select_and_scatter_##SUFFIX(                                              \
        const T* operand, const T* source, T* out, uint64_t src_total, SelectAndScatterSpec spec) {      \
        uint64_t s = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                       \
        if (s >= src_total) return;                                                                      \
        uint32_t src_coords[MAX_BCAST_RANK];                                                             \
        if (s <= 0xFFFFFFFFULL) {                                                                        \
            uint32_t rem = static_cast<uint32_t>(s);                                                     \
            for (int d = static_cast<int>(spec.rank) - 1; d >= 0; --d) {                                 \
                uint32_t dim = static_cast<uint32_t>(spec.src_dims[d]);                                  \
                uint32_t q = rem / dim;                                                                  \
                src_coords[d] = rem - q * dim;                                                           \
                rem = q;                                                                                 \
            }                                                                                            \
        } else {                                                                                         \
            uint64_t rem = s;                                                                            \
            for (int d = static_cast<int>(spec.rank) - 1; d >= 0; --d) {                                 \
                src_coords[d] = static_cast<uint32_t>(rem % spec.src_dims[d]);                           \
                rem /= spec.src_dims[d];                                                                 \
            }                                                                                            \
        }                                                                                                \
        bool found = false;                                                                              \
        CMP_T best_v = static_cast<CMP_T>(0);                                                            \
        uint64_t best_off = 0;                                                                           \
        uint32_t win_sz = static_cast<uint32_t>(spec.win_size);                                          \
        for (uint32_t w = 0; w < win_sz; ++w) {                                                          \
            uint32_t rw = w;                                                                             \
            uint64_t op_off = 0;                                                                         \
            bool valid = true;                                                                           \
            for (int d = static_cast<int>(spec.rank) - 1; d >= 0; --d) {                                 \
                uint32_t wd = static_cast<uint32_t>(spec.win_dims[d]);                                   \
                uint32_t wc = 0;                                                                         \
                if (wd > 1U) {                                                                           \
                    uint32_t q = rw / wd;                                                                \
                    wc = rw - q * wd;                                                                    \
                    rw = q;                                                                              \
                }                                                                                        \
                int32_t pos = static_cast<int32_t>(src_coords[d] * static_cast<uint32_t>(spec.strides[d]) + wc) - static_cast<int32_t>(spec.pad_low[d]); \
                if (pos < 0 || pos >= static_cast<int32_t>(spec.op_dims[d])) { valid = false; break; }   \
                op_off += static_cast<uint64_t>(static_cast<uint32_t>(pos)) * spec.op_strides[d];        \
            }                                                                                            \
            if (!valid) continue;                                                                        \
            CMP_T v = LOAD_EXPR(operand[op_off]);                                                        \
            if (!found || (spec.is_min ? (v < best_v) : (v > best_v))) {                                 \
                found = true;                                                                            \
                best_v = v;                                                                              \
                best_off = op_off;                                                                       \
            }                                                                                            \
        }                                                                                                \
        if (found) {                                                                                     \
            T sv = source[s];                                                                            \
            ADD_CALL;                                                                                    \
        }                                                                                                \
    }

DEFINE_SELECT_AND_SCATTER(f32,  float,    float,    ID_CAST,     sas_atomic_add_f32(&out[best_off], sv))
DEFINE_SELECT_AND_SCATTER(f64,  double,   double,   ID_CAST,     sas_atomic_add_f64(&out[best_off], sv))
DEFINE_SELECT_AND_SCATTER(f16,  uint16_t, float,    f16_to_f32,  sas_atomic_add_f16(out, best_off, sv))
DEFINE_SELECT_AND_SCATTER(bf16, uint16_t, float,    bf16_to_f32, sas_atomic_add_bf16(out, best_off, sv))
DEFINE_SELECT_AND_SCATTER(i32,  int32_t,  int32_t,  ID_CAST,     sas_atomic_add_i32(&out[best_off], sv))
DEFINE_SELECT_AND_SCATTER(u32,  uint32_t, uint32_t, ID_CAST,     sas_atomic_add_u32(&out[best_off], sv))
DEFINE_SELECT_AND_SCATTER(i64,  int64_t,  int64_t,  ID_CAST,     sas_atomic_add_i64(&out[best_off], sv))
DEFINE_SELECT_AND_SCATTER(u64,  uint64_t, uint64_t, ID_CAST,     sas_atomic_add_u64(&out[best_off], sv))

// Fast 128-bit vectorized non-overlapping 2x2 stride-2 NHWC SelectAndScatterMax for Float32.
// Requires exact tiling (op_h == src_h * 2, op_w == src_w * 2, pad == 0, C % 4 == 0).
// Writes all 4 slots directly per thread — eliminates both MemsetD8Async and atomicAdd.
__device__ __forceinline__ void sas_2x2_lane(
    float v00, float v01, float v10, float v11, float sv,
    float& o00, float& o01, float& o10, float& o11) {
    int win = 0;
    float best = v00;
    if (v01 > best) { best = v01; win = 1; }
    if (v10 > best) { best = v10; win = 2; }
    if (v11 > best) { win = 3; }
    o00 = (win == 0) ? sv : 0.0f;
    o01 = (win == 1) ? sv : 0.0f;
    o10 = (win == 2) ? sv : 0.0f;
    o11 = (win == 3) ? sv : 0.0f;
}

extern "C" __global__ void select_and_scatter_max_2x2_s2_nhwc_vec4_f32(
    const float4* __restrict__ operand,
    const float4* __restrict__ source,
    float4* __restrict__ out,
    uint32_t src_total_vec4,
    uint32_t op_h,
    uint32_t op_w,
    uint32_t src_h,
    uint32_t src_w,
    uint32_t c_vec4) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= src_total_vec4) return;
    uint32_t tmp = idx / c_vec4;
    uint32_t c4 = idx - tmp * c_vec4;
    uint32_t tmp2 = tmp / src_w;
    uint32_t ow = tmp - tmp2 * src_w;
    uint32_t b = tmp2 / src_h;
    uint32_t oh = tmp2 - b * src_h;

    uint64_t row0 = (static_cast<uint64_t>(b) * op_h + (oh << 1)) * op_w + (ow << 1);
    uint64_t row1 = row0 + op_w;
    uint64_t i00 = row0 * c_vec4 + c4;
    uint64_t i01 = (row0 + 1U) * c_vec4 + c4;
    uint64_t i10 = row1 * c_vec4 + c4;
    uint64_t i11 = (row1 + 1U) * c_vec4 + c4;

    float4 v00 = operand[i00];
    float4 v01 = operand[i01];
    float4 v10 = operand[i10];
    float4 v11 = operand[i11];
    float4 sv = source[idx];

    float4 o00, o01, o10, o11;
    sas_2x2_lane(v00.x, v01.x, v10.x, v11.x, sv.x, o00.x, o01.x, o10.x, o11.x);
    sas_2x2_lane(v00.y, v01.y, v10.y, v11.y, sv.y, o00.y, o01.y, o10.y, o11.y);
    sas_2x2_lane(v00.z, v01.z, v10.z, v11.z, sv.z, o00.z, o01.z, o10.z, o11.z);
    sas_2x2_lane(v00.w, v01.w, v10.w, v11.w, sv.w, o00.w, o01.w, o10.w, o11.w);

    out[i00] = o00;
    out[i01] = o01;
    out[i10] = o10;
    out[i11] = o11;
}

// ============================================================================
// 5. BatchNorm (Inference, Training, Gradient)
//    Feature channel c = (idx / inner_stride) % C
// ============================================================================

#define DEFINE_BATCHNORM(SUFFIX, T, ACC_T, LOAD_EXPR, STORE_EXPR, RSQRT_EXPR)                            \
    extern "C" __global__ void batchnorm_infer_##SUFFIX(                                                 \
        const T* x, const T* scale, const T* offset, const T* mean, const T* variance, T* out,           \
        uint64_t total, uint64_t C, uint64_t inner_stride, float epsilon) {                              \
        uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                     \
        if (idx >= total) return;                                                                        \
        uint64_t c = (idx / inner_stride) % C;                                                           \
        ACC_T xv = LOAD_EXPR(x[idx]);                                                                    \
        ACC_T m  = LOAD_EXPR(mean[c]);                                                                   \
        ACC_T v  = LOAD_EXPR(variance[c]);                                                               \
        ACC_T sc = LOAD_EXPR(scale[c]);                                                                  \
        ACC_T of = LOAD_EXPR(offset[c]);                                                                 \
        ACC_T inv_std = RSQRT_EXPR(v + static_cast<ACC_T>(epsilon));                                     \
        out[idx] = STORE_EXPR((xv - m) * inv_std * sc + of);                                             \
    }                                                                                                    \
                                                                                                         \
    extern "C" __global__ void batchnorm_train_stats_##SUFFIX(                                           \
        const T* x, T* out_mean, T* out_var,                                                             \
        uint64_t outer_size, uint64_t C, uint64_t inner_stride) {                                        \
        uint64_t c = static_cast<uint64_t>(blockIdx.x);                                                  \
        if (c >= C) return;                                                                              \
        __shared__ ACC_T s_sum[256];                                                                     \
        __shared__ ACC_T s_sq[256];                                                                      \
        uint64_t M = outer_size * inner_stride;                                                          \
        ACC_T sum = static_cast<ACC_T>(0);                                                               \
        for (uint64_t i = threadIdx.x; i < M; i += blockDim.x) {                                         \
            uint64_t o = i / inner_stride;                                                               \
            uint64_t in_i = i % inner_stride;                                                            \
            uint64_t pos = (o * C + c) * inner_stride + in_i;                                            \
            sum += LOAD_EXPR(x[pos]);                                                                    \
        }                                                                                                \
        s_sum[threadIdx.x] = sum;                                                                        \
        __syncthreads();                                                                                 \
        for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {                                              \
            if (threadIdx.x < s) s_sum[threadIdx.x] += s_sum[threadIdx.x + s];                           \
            __syncthreads();                                                                             \
        }                                                                                                \
        ACC_T mean = s_sum[0] / static_cast<ACC_T>(M);                                                   \
        ACC_T sq = static_cast<ACC_T>(0);                                                                \
        for (uint64_t i = threadIdx.x; i < M; i += blockDim.x) {                                         \
            uint64_t o = i / inner_stride;                                                               \
            uint64_t in_i = i % inner_stride;                                                            \
            uint64_t pos = (o * C + c) * inner_stride + in_i;                                            \
            ACC_T diff = LOAD_EXPR(x[pos]) - mean;                                                       \
            sq += diff * diff;                                                                           \
        }                                                                                                \
        s_sq[threadIdx.x] = sq;                                                                          \
        __syncthreads();                                                                                 \
        for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {                                              \
            if (threadIdx.x < s) s_sq[threadIdx.x] += s_sq[threadIdx.x + s];                             \
            __syncthreads();                                                                             \
        }                                                                                                \
        if (threadIdx.x == 0) {                                                                          \
            out_mean[c] = STORE_EXPR(mean);                                                              \
            out_var[c] = STORE_EXPR(s_sq[0] / static_cast<ACC_T>(M));                                    \
        }                                                                                                \
    }                                                                                                    \
                                                                                                         \
    extern "C" __global__ void batchnorm_grad_stats_##SUFFIX(                                            \
        const T* x, const T* mean, const T* variance, const T* grad_out,                                 \
        T* grad_scale, T* grad_offset,                                                                   \
        uint64_t outer_size, uint64_t C, uint64_t inner_stride, float epsilon) {                         \
        uint64_t c = static_cast<uint64_t>(blockIdx.x);                                                  \
        if (c >= C) return;                                                                              \
        __shared__ ACC_T s_gs[256];                                                                      \
        __shared__ ACC_T s_go[256];                                                                      \
        uint64_t M = outer_size * inner_stride;                                                          \
        ACC_T m = LOAD_EXPR(mean[c]);                                                                    \
        ACC_T inv_std = RSQRT_EXPR(LOAD_EXPR(variance[c]) + static_cast<ACC_T>(epsilon));                \
        ACC_T gs = static_cast<ACC_T>(0);                                                                \
        ACC_T go = static_cast<ACC_T>(0);                                                                \
        for (uint64_t i = threadIdx.x; i < M; i += blockDim.x) {                                         \
            uint64_t o = i / inner_stride;                                                               \
            uint64_t in_i = i % inner_stride;                                                            \
            uint64_t pos = (o * C + c) * inner_stride + in_i;                                            \
            ACC_T dy = LOAD_EXPR(grad_out[pos]);                                                         \
            ACC_T x_hat = (LOAD_EXPR(x[pos]) - m) * inv_std;                                             \
            go += dy;                                                                                    \
            gs += dy * x_hat;                                                                            \
        }                                                                                                \
        s_gs[threadIdx.x] = gs;                                                                          \
        s_go[threadIdx.x] = go;                                                                          \
        __syncthreads();                                                                                 \
        for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {                                              \
            if (threadIdx.x < s) {                                                                       \
                s_gs[threadIdx.x] += s_gs[threadIdx.x + s];                                              \
                s_go[threadIdx.x] += s_go[threadIdx.x + s];                                              \
            }                                                                                            \
            __syncthreads();                                                                             \
        }                                                                                                \
        if (threadIdx.x == 0) {                                                                          \
            grad_scale[c] = STORE_EXPR(s_gs[0]);                                                         \
            grad_offset[c] = STORE_EXPR(s_go[0]);                                                        \
        }                                                                                                \
    }                                                                                                    \
                                                                                                         \
    extern "C" __global__ void batchnorm_grad_input_##SUFFIX(                                            \
        const T* x, const T* scale, const T* mean, const T* variance, const T* grad_out,                 \
        const T* grad_scale, const T* grad_offset, T* grad_x,                                            \
        uint64_t total, uint64_t C, uint64_t inner_stride, float epsilon) {                              \
        uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                     \
        if (idx >= total) return;                                                                        \
        uint64_t c = (idx / inner_stride) % C;                                                           \
        ACC_T M = static_cast<ACC_T>(total / C);                                                         \
        ACC_T m = LOAD_EXPR(mean[c]);                                                                    \
        ACC_T inv_std = RSQRT_EXPR(LOAD_EXPR(variance[c]) + static_cast<ACC_T>(epsilon));                \
        ACC_T sc = LOAD_EXPR(scale[c]);                                                                  \
        ACC_T dy = LOAD_EXPR(grad_out[idx]);                                                             \
        ACC_T gs = LOAD_EXPR(grad_scale[c]);                                                             \
        ACC_T go = LOAD_EXPR(grad_offset[c]);                                                            \
        ACC_T x_hat = (LOAD_EXPR(x[idx]) - m) * inv_std;                                                 \
        ACC_T dx = (sc * inv_std / M) * (M * dy - go - x_hat * gs);                                      \
        grad_x[idx] = STORE_EXPR(dx);                                                                    \
    }

DEFINE_BATCHNORM(f32,  float,    float,  ID_CAST,     ID_CAST,     rsqrtf)
DEFINE_BATCHNORM(f64,  double,   double, ID_CAST,     ID_CAST,     rsqrt)
DEFINE_BATCHNORM(f16,  uint16_t, float,  f16_to_f32,  f32_to_f16,  rsqrtf)
DEFINE_BATCHNORM(bf16, uint16_t, float,  bf16_to_f32, f32_to_bf16, rsqrtf)
