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
