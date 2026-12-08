// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// ============================================================================
// Generic Fused Point-Wise Multi-Input / Multi-Output Register-VM CUDA Kernels
// ============================================================================
//
// Provides precompiled, zero-JIT register-VM kernel pairs sharing one unified
// bytecode format (`ElemVMProgram`, 536 bytes, defined in `elem_vm_core.cuh`):
//
//   1. `fused_elem_vm_<domain>`: executes an arbitrary fused point-wise DAG with up to
//      12 external inputs, 6 external outputs, 12 inline 64-bit bit-encoded constants,
//      and 48 bytecode instructions over a 16-register thread-local register file.
//
//   2. `fused_multi_tensor_vm_<domain>`: horizontally batches up to 24 independent
//      tensors of heterogeneous lengths that share the exact same bytecode program
//      into ONE single GPU kernel launch (zero H2D upload, 100% CUDA Graph compatible).
//
// Supported Compute Domains (All 13 Non-Complex GoMLX Data Types):
//   - `f32`: Float32, Float16, BFloat16, Bool
//   - `f64`: Float64, Bool
//   - `i8`, `i16`, `i32`, `i64`: exact-width signed integers + Bool
//   - `u8`, `u16`, `u32`, `u64`: exact-width unsigned integers + Bool
//
// Compiled to compute_75 PTX for Turing (RTX 2080 Ti) through Blackwell (RTX 5090)+.

#include "elem_vm_core.cuh"

__device__ __forceinline__ bool locate_multi_item(
    const ElemVMMultiBatch& batch,
    uint32_t bid,
    uint32_t& out_item_idx,
    uint64_t& out_elem_idx
) {
    const uint32_t num_items = batch.num_items;
    uint32_t lo = 0;
    uint32_t hi = num_items;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (bid < batch.items[mid].block_end) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    if (lo >= num_items) return false;
    const uint32_t prev_end = (lo == 0) ? 0U : batch.items[lo - 1].block_end;
    const uint64_t i = static_cast<uint64_t>(bid - prev_end) * blockDim.x + threadIdx.x;
    if (i >= static_cast<uint64_t>(batch.items[lo].n)) return false;
    out_item_idx = lo;
    out_elem_idx = i;
    return true;
}

#define DEFINE_ELEM_VM_ENTRYPOINTS(SUFFIX, EXEC_CALL, EXEC_VEC_CALL, VEC)                               \
    extern "C" __global__ void fused_elem_vm_##SUFFIX(                                                  \
        ElemVMProgram prog, ElemVMPtrs ptrs, uint64_t n                                                 \
    ) {                                                                                                 \
        const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;              \
        if (i >= n) return;                                                                             \
        SinglePtrResolver res{ptrs};                                                                    \
        EXEC_CALL(prog, i, res);                                                                        \
    }                                                                                                   \
    extern "C" __global__ void fused_elem_vm_vec_##SUFFIX(                                              \
        ElemVMProgram prog, ElemVMPtrs ptrs, uint64_t n_vecs                                            \
    ) {                                                                                                 \
        const uint64_t v = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                \
        if (v >= n_vecs) return;                                                                        \
        SinglePtrResolver res{ptrs};                                                                    \
        EXEC_VEC_CALL(prog, v * static_cast<uint64_t>(VEC), res);                                       \
    }                                                                                                   \
    extern "C" __global__ void fused_multi_tensor_vm_##SUFFIX(                                          \
        ElemVMProgram prog, ElemVMMultiBatch batch                                                      \
    ) {                                                                                                 \
        uint32_t item_idx;                                                                              \
        uint64_t i;                                                                                     \
        if (!locate_multi_item(batch, blockIdx.x, item_idx, i)) return;                                 \
        MultiPtrResolver res{batch, batch.items[item_idx]};                                             \
        EXEC_CALL(prog, i, res);                                                                        \
    }

#define DEFINE_ELEM_VM_SIGNED_INT(SUFFIX, T, U, BITS, VEC)                                              \
    template <typename Resolver>                                                                        \
    __device__ __forceinline__ void elem_vm_exec_##SUFFIX(                                              \
        const ElemVMProgram& prog, uint64_t i, const Resolver& res                                      \
    ) {                                                                                                 \
        elem_vm_exec_int<T, U, BITS, true, Resolver, false>(prog, i, res);                              \
    }                                                                                                   \
    template <typename Resolver>                                                                        \
    __device__ __forceinline__ void elem_vm_exec_vec_##SUFFIX(                                          \
        const ElemVMProgram& prog, uint64_t i0, const Resolver& res                                     \
    ) {                                                                                                 \
        elem_vm_exec_int_vec<T, U, BITS, true, VEC, Resolver, false>(prog, i0, res);                    \
    }                                                                                                   \
    DEFINE_ELEM_VM_ENTRYPOINTS(SUFFIX, elem_vm_exec_##SUFFIX, elem_vm_exec_vec_##SUFFIX, VEC)

#define DEFINE_ELEM_VM_UNSIGNED_INT(SUFFIX, U, BITS, VEC)                                               \
    template <typename Resolver>                                                                        \
    __device__ __forceinline__ void elem_vm_exec_##SUFFIX(                                              \
        const ElemVMProgram& prog, uint64_t i, const Resolver& res                                      \
    ) {                                                                                                 \
        elem_vm_exec_int<U, U, BITS, false, Resolver, false>(prog, i, res);                             \
    }                                                                                                   \
    template <typename Resolver>                                                                        \
    __device__ __forceinline__ void elem_vm_exec_vec_##SUFFIX(                                          \
        const ElemVMProgram& prog, uint64_t i0, const Resolver& res                                     \
    ) {                                                                                                 \
        elem_vm_exec_int_vec<U, U, BITS, false, VEC, Resolver, false>(prog, i0, res);                   \
    }                                                                                                   \
    DEFINE_ELEM_VM_ENTRYPOINTS(SUFFIX, elem_vm_exec_##SUFFIX, elem_vm_exec_vec_##SUFFIX, VEC)

DEFINE_ELEM_VM_ENTRYPOINTS(f32, elem_vm_exec_f32, elem_vm_exec_f32_vec4, 4)
extern "C" __global__ void fused_elem_vm_vec_reg8_f32(
    ElemVMProgram prog, ElemVMPtrs ptrs, uint64_t n_vecs
) {
    const uint64_t v = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (v >= n_vecs) return;
    SinglePtrResolver res{ptrs};
    elem_vm_exec_f32_vec4_reg8(prog, v * 4ULL, res);
}
DEFINE_ELEM_VM_ENTRYPOINTS(f64, elem_vm_exec_f64, elem_vm_exec_f64_vec2, 2)

DEFINE_ELEM_VM_SIGNED_INT(i8,  int8_t,  uint8_t,  8,  4)
DEFINE_ELEM_VM_SIGNED_INT(i16, int16_t, uint16_t, 16, 4)
DEFINE_ELEM_VM_SIGNED_INT(i32, int32_t, uint32_t, 32, 4)
DEFINE_ELEM_VM_SIGNED_INT(i64, int64_t, uint64_t, 64, 2)

DEFINE_ELEM_VM_UNSIGNED_INT(u8,  uint8_t,  8,  4)
DEFINE_ELEM_VM_UNSIGNED_INT(u16, uint16_t, 16, 4)
DEFINE_ELEM_VM_UNSIGNED_INT(u32, uint32_t, 32, 4)
DEFINE_ELEM_VM_UNSIGNED_INT(u64, uint64_t, 64, 2)
