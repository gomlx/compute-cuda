// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Batched integer matrix multiplication kernels (for integer DotGeneral).
// Compiled to compute_75 PTX.

#include "common.cuh"

// Computes C[b, m, n] = sum_{k=0}^{K-1} A[b, m, k] * B[b, k, n]
// with optional transpose flags (lhs_trans: A is [B, K, M]; rhs_trans: B is [B, N, K]).
#define DEFINE_INT_MATMUL(SUFFIX, T)                                                                    \
    extern "C" __global__ void matmul_##SUFFIX(                                                         \
        const T* A, const T* B, T* C,                                                                   \
        uint64_t batch_size, uint64_t M, uint64_t N, uint64_t K,                                        \
        uint32_t lhs_trans, uint32_t rhs_trans) {                                                       \
        uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                    \
        uint64_t total = batch_size * M * N;                                                            \
        if (idx >= total) return;                                                                       \
        uint64_t n = idx % N;                                                                           \
        uint64_t tmp = idx / N;                                                                         \
        uint64_t m = tmp % M;                                                                           \
        uint64_t b = tmp / M;                                                                           \
        const T* Ab = A + b * (M * K);                                                                  \
        const T* Bb = B + b * (K * N);                                                                  \
        T acc = static_cast<T>(0);                                                                      \
        for (uint64_t k = 0; k < K; ++k) {                                                              \
            T av = lhs_trans ? Ab[k * M + m] : Ab[m * K + k];                                           \
            T bv = rhs_trans ? Bb[n * K + k] : Bb[k * N + n];                                           \
            acc = static_cast<T>(acc + av * bv);                                                        \
        }                                                                                               \
        C[idx] = acc;                                                                                   \
    }

DEFINE_INT_MATMUL(i8,  int8_t)
DEFINE_INT_MATMUL(i16, int16_t)
DEFINE_INT_MATMUL(i32, int32_t)
DEFINE_INT_MATMUL(i64, int64_t)
DEFINE_INT_MATMUL(u8,  uint8_t)
DEFINE_INT_MATMUL(u16, uint16_t)
DEFINE_INT_MATMUL(u32, uint32_t)
DEFINE_INT_MATMUL(u64, uint64_t)

// Bank-conflict-free shared-memory register-tiled strided-batched Int32 GEMM:
//   C[b, M, N] = A[b, M, K] @ B[b, K, N]
// with stride_a = 0 supported for broadcasting weights across batch (2D NCHW ConvInteger).
// blockDim = (16, 16, 1), tile = (16*TM) x (16*TN) x 16.
template <uint32_t TM, uint32_t TN>
__device__ __forceinline__ void gemm_strided_i32_impl(
    const int32_t* __restrict__ A,
    const int32_t* __restrict__ B,
    int32_t* __restrict__ C,
    uint32_t batch_size,
    uint32_t M, uint32_t N, uint32_t K,
    uint64_t stride_a,
    uint64_t stride_b
) {
    constexpr uint32_t BM = 16U * TM;
    constexpr uint32_t BN = 16U * TN;
    constexpr uint32_t BK = 16U;
    __shared__ int32_t As[BM][BK + 1U];
    __shared__ int32_t Bs[BK][BN + 1U];

    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t bm = blockIdx.y * BM;
    uint32_t bn = blockIdx.x * BN;
    uint64_t stride_c = static_cast<uint64_t>(M) * N;

    for (uint32_t b = blockIdx.z; b < batch_size; b += gridDim.z) {
        const int32_t* Ab = A + static_cast<uint64_t>(b) * stride_a;
        const int32_t* Bb = B + static_cast<uint64_t>(b) * stride_b;
        int32_t* Cb = C + static_cast<uint64_t>(b) * stride_c;

        int32_t acc[TM][TN];
        #pragma unroll
        for (uint32_t i = 0U; i < TM; ++i) {
            #pragma unroll
            for (uint32_t j = 0U; j < TN; ++j) {
                acc[i][j] = 0;
            }
        }

        for (uint32_t k0 = 0U; k0 < K; k0 += BK) {
            uint32_t a_col = k0 + tx;
            #pragma unroll
            for (uint32_t i = 0U; i < TM; ++i) {
                uint32_t r = bm + ty + i * 16U;
                As[ty + i * 16U][tx] = (r < M && a_col < K)
                    ? Ab[static_cast<uint64_t>(r) * K + a_col]
                    : 0;
            }
            uint32_t b_row = k0 + ty;
            #pragma unroll
            for (uint32_t j = 0U; j < TN; ++j) {
                uint32_t c = bn + tx + j * 16U;
                Bs[ty][tx + j * 16U] = (b_row < K && c < N)
                    ? Bb[static_cast<uint64_t>(b_row) * N + c]
                    : 0;
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t k = 0U; k < BK; ++k) {
                int32_t av[TM];
                int32_t bv[TN];
                #pragma unroll
                for (uint32_t i = 0U; i < TM; ++i) av[i] = As[ty + i * 16U][k];
                #pragma unroll
                for (uint32_t j = 0U; j < TN; ++j) bv[j] = Bs[k][tx + j * 16U];
                #pragma unroll
                for (uint32_t i = 0U; i < TM; ++i) {
                    #pragma unroll
                    for (uint32_t j = 0U; j < TN; ++j) {
                        acc[i][j] += av[i] * bv[j];
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (uint32_t i = 0U; i < TM; ++i) {
            uint32_t r = bm + ty + i * 16U;
            if (r < M) {
                #pragma unroll
                for (uint32_t j = 0U; j < TN; ++j) {
                    uint32_t c = bn + tx + j * 16U;
                    if (c < N) {
                        Cb[static_cast<uint64_t>(r) * N + c] = acc[i][j];
                    }
                }
            }
        }
    }
}

extern "C" __global__ void gemm_strided_i32_64x64(
    const int32_t* __restrict__ A, const int32_t* __restrict__ B, int32_t* __restrict__ C,
    uint32_t batch_size, uint32_t M, uint32_t N, uint32_t K,
    uint64_t stride_a, uint64_t stride_b
) {
    gemm_strided_i32_impl<4U, 4U>(A, B, C, batch_size, M, N, K, stride_a, stride_b);
}

extern "C" __global__ void gemm_strided_i32_32x32(
    const int32_t* __restrict__ A, const int32_t* __restrict__ B, int32_t* __restrict__ C,
    uint32_t batch_size, uint32_t M, uint32_t N, uint32_t K,
    uint64_t stride_a, uint64_t stride_b
) {
    gemm_strided_i32_impl<2U, 2U>(A, B, C, batch_size, M, N, K, stride_a, stride_b);
}
