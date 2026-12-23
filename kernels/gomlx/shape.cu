// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
//
// Shape manipulation, slicing, padding, iota, gather, scatter, and dynamic slice/update kernels.
// Compiled to compute_75 PTX for Turing (RTX 2080 Ti) through Blackwell (RTX 5090)+ compatibility.

#include "common.cuh"

// Integer index dtype codes matching internal/ptx/opcodes.go DTypeCode.
enum IdxDTypeCode : uint32_t {
    IDX_I8  = 1,
    IDX_I16 = 2,
    IDX_I32 = 3,
    IDX_I64 = 4,
    IDX_U8  = 5,
    IDX_U16 = 6,
    IDX_U32 = 7,
    IDX_U64 = 8,
};

__device__ __forceinline__ int64_t load_index_at(const void* base, uint64_t elem_off, uint32_t idx_dt) {
    switch (idx_dt) {
        case IDX_I8:  return static_cast<int64_t>(reinterpret_cast<const int8_t*>(base)[elem_off]);
        case IDX_I16: return static_cast<int64_t>(reinterpret_cast<const int16_t*>(base)[elem_off]);
        case IDX_I32: return static_cast<int64_t>(reinterpret_cast<const int32_t*>(base)[elem_off]);
        case IDX_I64: return reinterpret_cast<const int64_t*>(base)[elem_off];
        case IDX_U8:  return static_cast<int64_t>(reinterpret_cast<const uint8_t*>(base)[elem_off]);
        case IDX_U16: return static_cast<int64_t>(reinterpret_cast<const uint16_t*>(base)[elem_off]);
        case IDX_U32: return static_cast<int64_t>(reinterpret_cast<const uint32_t*>(base)[elem_off]);
        case IDX_U64: return static_cast<int64_t>(reinterpret_cast<const uint64_t*>(base)[elem_off]);
        default:      return 0;
    }
}

// ============================================================================
// 1. Strided Copy & Strided Write (Transpose, BroadcastInDim, Slice, Reverse, Concatenate)
// ============================================================================

struct StridedCopySpec {
    uint64_t dims[MAX_BCAST_RANK];
    int64_t  strides[MAX_BCAST_RANK];
    int64_t  base_offset;
    uint32_t rank;
    uint32_t _pad;
};

__device__ __forceinline__ int64_t decode_strided_offset(uint64_t idx, const StridedCopySpec& spec) {
    int64_t off = spec.base_offset;
    if (idx <= 0xFFFFFFFFULL) {
        uint32_t rem = static_cast<uint32_t>(idx);
        for (int d = static_cast<int>(spec.rank) - 1; d >= 0; --d) {
            uint32_t dim = static_cast<uint32_t>(spec.dims[d]);
            uint32_t coord = rem % dim;
            rem /= dim;
            off += static_cast<int64_t>(coord) * spec.strides[d];
        }
        return off;
    }
    uint64_t rem = idx;
    for (int d = static_cast<int>(spec.rank) - 1; d >= 0; --d) {
        uint64_t dim = spec.dims[d];
        uint64_t coord = rem % dim;
        rem /= dim;
        off += static_cast<int64_t>(coord) * spec.strides[d];
    }
    return off;
}

#define DEFINE_STRIDED_KERNELS(BYTES, T)                                                                         \
    extern "C" __global__ void strided_copy_b##BYTES(                                                            \
        const T* in, T* out, uint64_t n, StridedCopySpec spec) {                                                 \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        if (i < n) out[i] = in[decode_strided_offset(i, spec)];                                                  \
    }                                                                                                            \
    extern "C" __global__ void strided_write_b##BYTES(                                                           \
        const T* in, T* out, uint64_t n, StridedCopySpec spec) {                                                 \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        if (i < n) out[decode_strided_offset(i, spec)] = in[i];                                                  \
    }

DEFINE_STRIDED_KERNELS(1, uint8_t)
DEFINE_STRIDED_KERNELS(2, uint16_t)
DEFINE_STRIDED_KERNELS(4, uint32_t)
DEFINE_STRIDED_KERNELS(8, uint64_t)
DEFINE_STRIDED_KERNELS(16, double2)

// 128-bit vectorized scalar-broadcast fill kernels (used when all output axes collapse to stride 0).
extern "C" __global__ void broadcast_scalar_vec16_b1(const uint8_t* in, int64_t base_off, uint4* out, uint64_t n_vecs) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vecs) return;
    uint32_t v = static_cast<uint32_t>(in[base_off]);
    uint32_t p = v | (v << 8) | (v << 16) | (v << 24);
    out[i] = make_uint4(p, p, p, p);
}

extern "C" __global__ void broadcast_scalar_vec16_b2(const uint16_t* in, int64_t base_off, uint4* out, uint64_t n_vecs) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vecs) return;
    uint32_t v = static_cast<uint32_t>(in[base_off]);
    uint32_t p = v | (v << 16);
    out[i] = make_uint4(p, p, p, p);
}

extern "C" __global__ void broadcast_scalar_vec16_b4(const uint32_t* in, int64_t base_off, uint4* out, uint64_t n_vecs) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vecs) return;
    uint32_t p = in[base_off];
    out[i] = make_uint4(p, p, p, p);
}

extern "C" __global__ void broadcast_scalar_vec16_b8(const uint2* in, int64_t base_off, uint4* out, uint64_t n_vecs) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vecs) return;
    uint2 p = in[base_off];
    out[i] = make_uint4(p.x, p.y, p.x, p.y);
}

// ============================================================================
// 1b. Multi-Input Concatenate & Multi-Output Sibling Slice (All 1..16 B dtypes)
// ============================================================================

static constexpr uint32_t CONCAT_MULTI_MAX_INPUTS = 24;
static constexpr uint32_t SLICE_MULTI_MAX_OUTPUTS = 24;

// Passed by value (416 bytes, 8-byte aligned).
struct ConcatMultiSpec {
    uint64_t in_ptrs[CONCAT_MULTI_MAX_INPUTS];   // 192 B
    uint64_t col_ends[CONCAT_MULTI_MAX_INPUTS];  // 192 B (exclusive prefix sum of input row widths)
    uint64_t chunk_base_col;                     //   8 B
    uint64_t out_row_elems;                      //   8 B
    uint64_t chunk_row_elems;                    //   8 B
    uint32_t num_inputs;                         //   4 B
    uint32_t _pad;                               //   4 B
};
static_assert(sizeof(ConcatMultiSpec) == 416, "ConcatMultiSpec size must match Go ptx.ConcatMultiSpec");

// Passed by value (608 bytes, 8-byte aligned).
struct SliceMultiSpec {
    uint64_t out_ptrs[SLICE_MULTI_MAX_OUTPUTS];       // 192 B
    uint64_t src_col_starts[SLICE_MULTI_MAX_OUTPUTS]; // 192 B (starting col in src row)
    uint64_t out_col_ends[SLICE_MULTI_MAX_OUTPUTS];   // 192 B (exclusive prefix sum of output row widths)
    uint64_t src_row_elems;                           //   8 B
    uint64_t total_out_row_elems;                     //   8 B
    uint64_t outer;                                   //   8 B
    uint32_t num_outputs;                             //   4 B
    uint32_t _pad;                                    //   4 B
};
static_assert(sizeof(SliceMultiSpec) == 608, "SliceMultiSpec size must match Go ptx.SliceMultiSpec");

#define DEFINE_MULTI_CONCAT_SPLIT_KERNELS(BYTES, T)                                                              \
    extern "C" __global__ void concat_multi_b##BYTES(                                                            \
        T* __restrict__ out, uint64_t total_elems, uint64_t outer, ConcatMultiSpec spec) {                       \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        if (i >= total_elems) return;                                                                            \
        uint64_t row, col;                                                                                       \
        if (outer == 1ULL) {                                                                                     \
            row = 0ULL;                                                                                          \
            col = i;                                                                                             \
        } else if (i <= 0xFFFFFFFFULL && spec.chunk_row_elems <= 0xFFFFFFFFULL) {                                \
            uint32_t w = static_cast<uint32_t>(spec.chunk_row_elems);                                            \
            uint32_t u = static_cast<uint32_t>(i);                                                               \
            row = static_cast<uint64_t>(u / w);                                                                  \
            col = static_cast<uint64_t>(u % w);                                                                  \
        } else {                                                                                                 \
            row = i / spec.chunk_row_elems;                                                                      \
            col = i % spec.chunk_row_elems;                                                                      \
        }                                                                                                        \
        uint32_t lo = 0U, hi = spec.num_inputs;                                                                  \
        while (lo < hi) {                                                                                        \
            uint32_t mid = (lo + hi) >> 1;                                                                       \
            if (col < spec.col_ends[mid]) {                                                                      \
                hi = mid;                                                                                        \
            } else {                                                                                             \
                lo = mid + 1U;                                                                                   \
            }                                                                                                    \
        }                                                                                                        \
        uint64_t prev_end = (lo == 0U) ? 0ULL : spec.col_ends[lo - 1U];                                          \
        uint64_t in_w = spec.col_ends[lo] - prev_end;                                                            \
        uint64_t local_col = col - prev_end;                                                                     \
        const T* src = reinterpret_cast<const T*>(spec.in_ptrs[lo]);                                             \
        out[row * spec.out_row_elems + spec.chunk_base_col + col] = src[row * in_w + local_col];                 \
    }                                                                                                            \
    extern "C" __global__ void split_multi_b##BYTES(                                                             \
        const T* __restrict__ src, uint64_t total_elems, SliceMultiSpec spec) {                                  \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        if (i >= total_elems) return;                                                                            \
        uint64_t row, col;                                                                                       \
        if (spec.outer == 1ULL) {                                                                                \
            row = 0ULL;                                                                                          \
            col = i;                                                                                             \
        } else if (i <= 0xFFFFFFFFULL && spec.total_out_row_elems <= 0xFFFFFFFFULL) {                            \
            uint32_t w = static_cast<uint32_t>(spec.total_out_row_elems);                                        \
            uint32_t u = static_cast<uint32_t>(i);                                                               \
            row = static_cast<uint64_t>(u / w);                                                                  \
            col = static_cast<uint64_t>(u % w);                                                                  \
        } else {                                                                                                 \
            row = i / spec.total_out_row_elems;                                                                  \
            col = i % spec.total_out_row_elems;                                                                  \
        }                                                                                                        \
        uint32_t lo = 0U, hi = spec.num_outputs;                                                                 \
        while (lo < hi) {                                                                                        \
            uint32_t mid = (lo + hi) >> 1;                                                                       \
            if (col < spec.out_col_ends[mid]) {                                                                  \
                hi = mid;                                                                                        \
            } else {                                                                                             \
                lo = mid + 1U;                                                                                   \
            }                                                                                                    \
        }                                                                                                        \
        uint64_t prev_end = (lo == 0U) ? 0ULL : spec.out_col_ends[lo - 1U];                                      \
        uint64_t out_w = spec.out_col_ends[lo] - prev_end;                                                       \
        uint64_t local_col = col - prev_end;                                                                     \
        T* dst = reinterpret_cast<T*>(spec.out_ptrs[lo]);                                                        \
        dst[row * out_w + local_col] = src[row * spec.src_row_elems + spec.src_col_starts[lo] + local_col];      \
    }

DEFINE_MULTI_CONCAT_SPLIT_KERNELS(1, uint8_t)
DEFINE_MULTI_CONCAT_SPLIT_KERNELS(2, uint16_t)
DEFINE_MULTI_CONCAT_SPLIT_KERNELS(4, uint32_t)
DEFINE_MULTI_CONCAT_SPLIT_KERNELS(8, uint64_t)
DEFINE_MULTI_CONCAT_SPLIT_KERNELS(16, double2)

// ============================================================================
// 2. Pad (edge, interior, and negative cropping)
// ============================================================================

struct PadSpec {
    uint64_t out_dims[MAX_BCAST_RANK];
    uint64_t in_dims[MAX_BCAST_RANK];
    uint64_t in_strides[MAX_BCAST_RANK];
    int64_t  start[MAX_BCAST_RANK];
    uint64_t interior_step[MAX_BCAST_RANK]; // interior + 1 (>= 1)
    uint32_t rank;
    uint32_t _pad;
};

__device__ __forceinline__ bool decode_pad_offset(uint64_t idx, uint64_t n, const PadSpec& spec, uint64_t& in_off) {
    in_off = 0ULL;
    if (n <= 0xFFFFFFFFULL) {
        uint32_t rem = static_cast<uint32_t>(idx);
        for (int d = static_cast<int>(spec.rank) - 1; d >= 0; --d) {
            uint32_t dim = static_cast<uint32_t>(spec.out_dims[d]);
            uint32_t coord = rem % dim;
            rem /= dim;
            int64_t shifted = static_cast<int64_t>(coord) - spec.start[d];
            if (shifted < 0) return false;
            uint64_t step = spec.interior_step[d];
            uint64_t ic;
            if (step == 1ULL) {
                ic = static_cast<uint64_t>(shifted);
            } else {
                uint64_t ushifted = static_cast<uint64_t>(shifted);
                if ((ushifted % step) != 0ULL) return false;
                ic = ushifted / step;
            }
            if (ic >= spec.in_dims[d]) return false;
            in_off += ic * spec.in_strides[d];
        }
        return true;
    }
    uint64_t rem = idx;
    for (int d = static_cast<int>(spec.rank) - 1; d >= 0; --d) {
        uint64_t dim = spec.out_dims[d];
        int64_t coord = static_cast<int64_t>(rem % dim);
        rem /= dim;
        int64_t shifted = coord - spec.start[d];
        if (shifted < 0) return false;
        uint64_t step = spec.interior_step[d];
        uint64_t ic;
        if (step == 1ULL) {
            ic = static_cast<uint64_t>(shifted);
        } else {
            uint64_t ushifted = static_cast<uint64_t>(shifted);
            if ((ushifted % step) != 0ULL) return false;
            ic = ushifted / step;
        }
        if (ic >= spec.in_dims[d]) return false;
        in_off += ic * spec.in_strides[d];
    }
    return true;
}

#define DEFINE_PAD_KERNEL(BYTES, T)                                                                              \
    extern "C" __global__ void pad_b##BYTES(                                                                     \
        const T* __restrict__ in, const T* __restrict__ fill_ptr, T* __restrict__ out, uint64_t n, PadSpec spec  \
    ) {                                                                                                          \
        uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                             \
        if (idx >= n) return;                                                                                    \
        uint64_t in_off;                                                                                         \
        if (decode_pad_offset(idx, n, spec, in_off)) {                                                           \
            out[idx] = in[in_off];                                                                               \
        } else {                                                                                                 \
            out[idx] = fill_ptr[0];                                                                              \
        }                                                                                                        \
    }

DEFINE_PAD_KERNEL(1, uint8_t)
DEFINE_PAD_KERNEL(2, uint16_t)
DEFINE_PAD_KERNEL(4, uint32_t)
DEFINE_PAD_KERNEL(8, uint64_t)
DEFINE_PAD_KERNEL(16, double2)

// 128-bit vectorized Pad kernels when the innermost unpadded contiguous axis is 16-byte aligned.
extern "C" __global__ void pad_vec16_b1(const uint4* __restrict__ in, const uint8_t* __restrict__ fill_ptr, uint4* __restrict__ out, uint64_t n, PadSpec spec) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint64_t in_off;
    if (decode_pad_offset(idx, n, spec, in_off)) {
        out[idx] = in[in_off];
    } else {
        uint32_t v = static_cast<uint32_t>(fill_ptr[0]);
        uint32_t p = v | (v << 8) | (v << 16) | (v << 24);
        out[idx] = make_uint4(p, p, p, p);
    }
}

extern "C" __global__ void pad_vec16_b2(const uint4* __restrict__ in, const uint16_t* __restrict__ fill_ptr, uint4* __restrict__ out, uint64_t n, PadSpec spec) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint64_t in_off;
    if (decode_pad_offset(idx, n, spec, in_off)) {
        out[idx] = in[in_off];
    } else {
        uint32_t v = static_cast<uint32_t>(fill_ptr[0]);
        uint32_t p = v | (v << 16);
        out[idx] = make_uint4(p, p, p, p);
    }
}

extern "C" __global__ void pad_vec16_b4(const uint4* __restrict__ in, const uint32_t* __restrict__ fill_ptr, uint4* __restrict__ out, uint64_t n, PadSpec spec) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint64_t in_off;
    if (decode_pad_offset(idx, n, spec, in_off)) {
        out[idx] = in[in_off];
    } else {
        uint32_t p = fill_ptr[0];
        out[idx] = make_uint4(p, p, p, p);
    }
}

extern "C" __global__ void pad_vec16_b8(const uint4* __restrict__ in, const uint2* __restrict__ fill_ptr, uint4* __restrict__ out, uint64_t n, PadSpec spec) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint64_t in_off;
    if (decode_pad_offset(idx, n, spec, in_off)) {
        out[idx] = in[in_off];
    } else {
        uint2 p = fill_ptr[0];
        out[idx] = make_uint4(p.x, p.y, p.x, p.y);
    }
}

// ============================================================================
// 3. Iota
// ============================================================================

#define DEFINE_IOTA_KERNEL(SUFFIX, T)                                                                            \
    extern "C" __global__ void iota_##SUFFIX(T* out, uint64_t n, uint64_t axis_dim, uint64_t inner_stride) {     \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        if (i < n) out[i] = static_cast<T>((i / inner_stride) % axis_dim);                                       \
    }

DEFINE_IOTA_KERNEL(i8, int8_t)
DEFINE_IOTA_KERNEL(i16, int16_t)
DEFINE_IOTA_KERNEL(i32, int32_t)
DEFINE_IOTA_KERNEL(i64, int64_t)
DEFINE_IOTA_KERNEL(u8, uint8_t)
DEFINE_IOTA_KERNEL(u16, uint16_t)
DEFINE_IOTA_KERNEL(u32, uint32_t)
DEFINE_IOTA_KERNEL(u64, uint64_t)
DEFINE_IOTA_KERNEL(f32, float)
DEFINE_IOTA_KERNEL(f64, double)

extern "C" __global__ void iota_f16(uint16_t* out, uint64_t n, uint64_t axis_dim, uint64_t inner_stride) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32_to_f16(static_cast<float>((i / inner_stride) % axis_dim));
}
extern "C" __global__ void iota_bf16(uint16_t* out, uint64_t n, uint64_t axis_dim, uint64_t inner_stride) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32_to_bf16(static_cast<float>((i / inner_stride) % axis_dim));
}
extern "C" __global__ void iota_c64(float2* out, uint64_t n, uint64_t axis_dim, uint64_t inner_stride) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = make_float2(static_cast<float>((i / inner_stride) % axis_dim), 0.0f);
}
extern "C" __global__ void iota_c128(double2* out, uint64_t n, uint64_t axis_dim, uint64_t inner_stride) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = make_double2(static_cast<double>((i / inner_stride) % axis_dim), 0.0);
}

// ============================================================================
// 4. Gather (general XLA Gather)
// ============================================================================

struct GatherSpec {
    uint64_t out_dims[MAX_BCAST_RANK];
    uint64_t op_dims[MAX_BCAST_RANK];
    uint64_t op_strides[MAX_BCAST_RANK];
    uint64_t slice_sizes[MAX_BCAST_RANK];
    uint64_t idx_batch_strides[MAX_BCAST_RANK]; // stride in startIndices per output axis (0 for offset axes)
    uint64_t idx_vec_stride;                    // stride along indexVectorAxis in startIndices
    int32_t  out_to_op_offset_axis[MAX_BCAST_RANK]; // >= 0 if output axis is an offset axis, else -1
    int32_t  start_index_map[MAX_BCAST_RANK];       // maps j in [0..idx_vec_len) -> operand axis
    uint32_t out_rank;
    uint32_t op_rank;
    uint32_t idx_vec_len;
    uint32_t idx_dt;
};

#define DEFINE_GATHER_KERNEL(BYTES, T)                                                                           \
    extern "C" __global__ void gather_b##BYTES(                                                                  \
        const T* operand, const void* start_indices, T* out, uint64_t n, GatherSpec spec) {                      \
        uint64_t out_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                         \
        if (out_idx >= n) return;                                                                                \
        uint64_t op_coord[MAX_BCAST_RANK];                                                                       \
        for (uint32_t d = 0; d < spec.op_rank; ++d) op_coord[d] = 0;                                             \
        uint64_t idx_base = 0;                                                                                   \
        uint64_t rem = out_idx;                                                                                  \
        for (int d = static_cast<int>(spec.out_rank) - 1; d >= 0; --d) {                                         \
            uint64_t dim = spec.out_dims[d];                                                                     \
            uint64_t coord = rem % dim;                                                                          \
            rem /= dim;                                                                                          \
            int32_t oa = spec.out_to_op_offset_axis[d];                                                          \
            if (oa >= 0) {                                                                                       \
                op_coord[oa] = coord;                                                                            \
            } else {                                                                                             \
                idx_base += coord * spec.idx_batch_strides[d];                                                   \
            }                                                                                                    \
        }                                                                                                        \
        for (uint32_t j = 0; j < spec.idx_vec_len; ++j) {                                                        \
            int32_t target = spec.start_index_map[j];                                                            \
            int64_t raw = load_index_at(start_indices, idx_base + j * spec.idx_vec_stride, spec.idx_dt);         \
            int64_t max_start = static_cast<int64_t>(spec.op_dims[target] - spec.slice_sizes[target]);           \
            if (raw < 0) raw = 0;                                                                                \
            if (raw > max_start) raw = max_start;                                                                \
            op_coord[target] += static_cast<uint64_t>(raw);                                                      \
        }                                                                                                        \
        uint64_t op_off = 0;                                                                                     \
        for (uint32_t d = 0; d < spec.op_rank; ++d) op_off += op_coord[d] * spec.op_strides[d];                  \
        out[out_idx] = operand[op_off];                                                                          \
    }

DEFINE_GATHER_KERNEL(1, uint8_t)
DEFINE_GATHER_KERNEL(2, uint16_t)
DEFINE_GATHER_KERNEL(4, uint32_t)
DEFINE_GATHER_KERNEL(8, uint64_t)
DEFINE_GATHER_KERNEL(16, double2)

// Fast contiguous axis-0 Gather: single scalar index selecting a contiguous slice of elements
// along axis 0 with zero coordinate division/modulo and 16/8/4/2/1-byte coalesced transfers.
#define DEFINE_GATHER_AXIS0_KERNEL(BYTES, T)                                                                     \
    extern "C" __global__ void gather_axis0_b##BYTES(                                                            \
        const T* __restrict__ operand,                                                                           \
        const void* __restrict__ start_index,                                                                    \
        T* __restrict__ out,                                                                                     \
        uint64_t n,                                                                                              \
        uint64_t slice_stride,                                                                                   \
        int64_t max_start,                                                                                       \
        uint32_t idx_dt                                                                                          \
    ) {                                                                                                          \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        if (i >= n) return;                                                                                      \
        int64_t raw = load_index_at(start_index, 0, idx_dt);                                                     \
        if (raw < 0) raw = 0;                                                                                    \
        if (raw > max_start) raw = max_start;                                                                    \
        out[i] = operand[static_cast<uint64_t>(raw) * slice_stride + i];                                         \
    }

DEFINE_GATHER_AXIS0_KERNEL(1, uint8_t)
DEFINE_GATHER_AXIS0_KERNEL(2, uint16_t)
DEFINE_GATHER_AXIS0_KERNEL(4, uint32_t)
DEFINE_GATHER_AXIS0_KERNEL(8, uint64_t)
DEFINE_GATHER_AXIS0_KERNEL(16, double2)

__device__ __forceinline__ uint32_t shape_fast_div_u32(uint32_t n, uint32_t mul, uint32_t shift) {
    if (shift == 0) return n;
    uint32_t hi = __umulhi(mul, n);
    return (hi + ((n - hi) >> 1)) >> (shift - 1);
}

// Fast single-axis Gather: operand[Outer, OpAxisDim, Inner], indices[NumIdx] -> out[Outer, NumIdx, Inner].
// Uses 32-bit Barrett/magic division (zero hardware integer divides) and 16/8/4/2/1-byte coalesced
// vectorized transfers along contiguous Inner, accelerating GatherAxis (ONNX Resize H/W gathers,
// token/embedding lookups, KV-cache indexing) across all 15 GoMLX dtypes.
#define DEFINE_GATHER_AXIS_KERNEL(BYTES, T)                                                                      \
    extern "C" __global__ void gather_axis_b##BYTES(                                                             \
        const T* __restrict__ operand,                                                                           \
        const void* __restrict__ start_indices,                                                                  \
        T* __restrict__ out,                                                                                     \
        uint32_t total,                                                                                          \
        uint32_t op_axis_dim,                                                                                    \
        uint32_t num_idx,                                                                                        \
        uint32_t inner_vec,                                                                                      \
        uint32_t mul_inner, uint32_t shift_inner,                                                                \
        uint32_t mul_num_idx, uint32_t shift_num_idx,                                                            \
        uint32_t idx_dt                                                                                          \
    ) {                                                                                                          \
        uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;                                                    \
        if (tid >= total) return;                                                                                \
        uint32_t row, iv;                                                                                        \
        if (inner_vec == 1) {                                                                                    \
            row = tid;                                                                                           \
            iv = 0;                                                                                              \
        } else {                                                                                                 \
            row = shape_fast_div_u32(tid, mul_inner, shift_inner);                                               \
            iv = tid - row * inner_vec;                                                                          \
        }                                                                                                        \
        uint32_t o = shape_fast_div_u32(row, mul_num_idx, shift_num_idx);                                        \
        uint32_t k = row - o * num_idx;                                                                          \
        int64_t raw = load_index_at(start_indices, static_cast<uint64_t>(k), idx_dt);                            \
        int64_t max_start = static_cast<int64_t>(op_axis_dim - 1);                                               \
        if (raw < 0) raw = 0;                                                                                    \
        if (raw > max_start) raw = max_start;                                                                    \
        uint64_t op_off = (static_cast<uint64_t>(o) * op_axis_dim + static_cast<uint64_t>(raw)) * inner_vec + iv;\
        out[tid] = operand[op_off];                                                                              \
    }

DEFINE_GATHER_AXIS_KERNEL(1, uint8_t)
DEFINE_GATHER_AXIS_KERNEL(2, uint16_t)
DEFINE_GATHER_AXIS_KERNEL(4, uint32_t)
DEFINE_GATHER_AXIS_KERNEL(8, uint64_t)
DEFINE_GATHER_AXIS_KERNEL(16, double2)

// Fast fused 2D separable Gather (e.g. ONNX Resize nearest H+W gathers):
// operand[Outer, D1, D2, Inner], idx1[K1], idx2[K2] -> out[Outer, K1, K2, Inner].
// Uses 32-bit magic division (zero hardware divides) and up to 128-bit coalesced vectorization
// along contiguous Inner across all 15 GoMLX dtypes and all integer index dtypes.
#define DEFINE_GATHER_2D_KERNEL(BYTES, T)                                                                         \
    extern "C" __global__ void gather_2d_b##BYTES(                                                                \
        const T* __restrict__ operand,                                                                            \
        const void* __restrict__ idx1,                                                                            \
        const void* __restrict__ idx2,                                                                            \
        T* __restrict__ out,                                                                                      \
        uint32_t total,                                                                                           \
        uint32_t d1, uint32_t d2,                                                                                 \
        uint32_t k1, uint32_t k2,                                                                                 \
        uint32_t inner_vec,                                                                                       \
        uint32_t mul_inner, uint32_t shift_inner,                                                                 \
        uint32_t mul_k2, uint32_t shift_k2,                                                                       \
        uint32_t mul_k1, uint32_t shift_k1,                                                                       \
        uint32_t idx1_dt, uint32_t idx2_dt                                                                        \
    ) {                                                                                                           \
        uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;                                                     \
        if (tid >= total) return;                                                                                 \
        uint32_t row, iv;                                                                                         \
        if (inner_vec == 1) {                                                                                     \
            row = tid;                                                                                            \
            iv = 0;                                                                                               \
        } else {                                                                                                  \
            row = shape_fast_div_u32(tid, mul_inner, shift_inner);                                                \
            iv = tid - row * inner_vec;                                                                           \
        }                                                                                                         \
        uint32_t ok1 = shape_fast_div_u32(row, mul_k2, shift_k2);                                                 \
        uint32_t j2 = row - ok1 * k2;                                                                             \
        uint32_t o = shape_fast_div_u32(ok1, mul_k1, shift_k1);                                                   \
        uint32_t j1 = ok1 - o * k1;                                                                               \
        int64_t r1 = load_index_at(idx1, static_cast<uint64_t>(j1), idx1_dt);                                     \
        int64_t max1 = static_cast<int64_t>(d1 - 1);                                                              \
        if (r1 < 0) r1 = 0;                                                                                       \
        if (r1 > max1) r1 = max1;                                                                                 \
        int64_t r2 = load_index_at(idx2, static_cast<uint64_t>(j2), idx2_dt);                                     \
        int64_t max2 = static_cast<int64_t>(d2 - 1);                                                              \
        if (r2 < 0) r2 = 0;                                                                                       \
        if (r2 > max2) r2 = max2;                                                                                 \
        uint64_t op_off = ((static_cast<uint64_t>(o) * d1 + static_cast<uint64_t>(r1)) * d2 +                     \
                           static_cast<uint64_t>(r2)) * inner_vec + iv;                                           \
        out[tid] = operand[op_off];                                                                               \
    }

DEFINE_GATHER_2D_KERNEL(1, uint8_t)
DEFINE_GATHER_2D_KERNEL(2, uint16_t)
DEFINE_GATHER_2D_KERNEL(4, uint32_t)
DEFINE_GATHER_2D_KERNEL(8, uint64_t)
DEFINE_GATHER_2D_KERNEL(16, double2)

// ============================================================================
// 5. Scatter (Sum / Max / Min with full atomic safety across all dtypes)
// ============================================================================

enum ScatterOp : uint32_t {
    SCATTER_SUM = 0,
    SCATTER_MAX = 1,
    SCATTER_MIN = 2,
};

struct ScatterSpec {
    uint64_t upd_dims[MAX_BCAST_RANK];
    uint64_t op_dims[MAX_BCAST_RANK];
    uint64_t op_strides[MAX_BCAST_RANK];
    uint64_t idx_batch_strides[MAX_BCAST_RANK]; // stride in scatterIndices per update axis (0 for window axes)
    uint64_t idx_vec_stride;
    int32_t  upd_to_op_window_axis[MAX_BCAST_RANK]; // >= 0 if update axis is a window axis, else -1
    int32_t  scatter_to_op_axis[MAX_BCAST_RANK];    // maps j in [0..idx_vec_len) -> operand axis
    uint32_t upd_rank;
    uint32_t op_rank;
    uint32_t idx_vec_len;
    uint32_t idx_dt;
};

__device__ __forceinline__ bool compute_scatter_op_offset(
    uint64_t upd_idx,
    const void* scatter_indices,
    const ScatterSpec& spec,
    uint64_t& op_off
) {
    int64_t op_coord[MAX_BCAST_RANK];
    for (uint32_t d = 0; d < spec.op_rank; ++d) op_coord[d] = 0;
    uint64_t idx_base = 0;
    uint64_t rem = upd_idx;
    for (int d = static_cast<int>(spec.upd_rank) - 1; d >= 0; --d) {
        uint64_t dim = spec.upd_dims[d];
        uint64_t coord = rem % dim;
        rem /= dim;
        int32_t oa = spec.upd_to_op_window_axis[d];
        if (oa >= 0) {
            op_coord[oa] = static_cast<int64_t>(coord);
        } else {
            idx_base += coord * spec.idx_batch_strides[d];
        }
    }
    for (uint32_t j = 0; j < spec.idx_vec_len; ++j) {
        int32_t target = spec.scatter_to_op_axis[j];
        int64_t raw = load_index_at(scatter_indices, idx_base + j * spec.idx_vec_stride, spec.idx_dt);
        op_coord[target] += raw;
    }
    op_off = 0;
    for (uint32_t d = 0; d < spec.op_rank; ++d) {
        if (op_coord[d] < 0 || op_coord[d] >= static_cast<int64_t>(spec.op_dims[d])) {
            return false; // XLA scatter ignores out-of-bounds updates
        }
        op_off += static_cast<uint64_t>(op_coord[d]) * spec.op_strides[d];
    }
    return true;
}

__device__ __forceinline__ void atomic_combine_f32(float* addr, float val, uint32_t op) {
    if (op == SCATTER_SUM) {
        atomicAdd(addr, val);
        return;
    }
    uint32_t* uaddr = reinterpret_cast<uint32_t*>(addr);
    uint32_t old = *uaddr, assumed;
    do {
        assumed = old;
        float cur = __uint_as_float(assumed);
        float next = (op == SCATTER_MAX)
            ? ((isnan(cur) || isnan(val)) ? NAN : (val > cur ? val : cur))
            : ((isnan(cur) || isnan(val)) ? NAN : (val < cur ? val : cur));
        old = atomicCAS(uaddr, assumed, __float_as_uint(next));
    } while (assumed != old);
}

__device__ __forceinline__ void atomic_combine_f64(double* addr, double val, uint32_t op) {
    unsigned long long* uaddr = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *uaddr, assumed;
    do {
        assumed = old;
        double cur = __longlong_as_double(static_cast<long long>(assumed));
        double next;
        if (op == SCATTER_SUM) next = cur + val;
        else if (op == SCATTER_MAX) next = (isnan(cur) || isnan(val)) ? static_cast<double>(NAN) : (val > cur ? val : cur);
        else next = (isnan(cur) || isnan(val)) ? static_cast<double>(NAN) : (val < cur ? val : cur);
        old = atomicCAS(uaddr, assumed, static_cast<unsigned long long>(__double_as_longlong(next)));
    } while (assumed != old);
}

__device__ __forceinline__ void atomic_combine_u16_float(uint16_t* base, uint64_t off, uint16_t val, uint32_t op, bool is_bf16) {
    uintptr_t byte_addr = reinterpret_cast<uintptr_t>(base + off);
    uint32_t shift = static_cast<uint32_t>((byte_addr & 2U) * 8U);
    uint32_t* word_ptr = reinterpret_cast<uint32_t*>(byte_addr & ~static_cast<uintptr_t>(3U));
    uint32_t mask = 0xffffU << shift;
    uint32_t old = *word_ptr, assumed;
    float fv = is_bf16 ? bf16_to_f32(val) : f16_to_f32(val);
    do {
        assumed = old;
        uint16_t cur16 = static_cast<uint16_t>((assumed >> shift) & 0xffffU);
        float fc = is_bf16 ? bf16_to_f32(cur16) : f16_to_f32(cur16);
        float fn;
        if (op == SCATTER_SUM) fn = fc + fv;
        else if (op == SCATTER_MAX) fn = (isnan(fc) || isnan(fv)) ? NAN : (fv > fc ? fv : fc);
        else fn = (isnan(fc) || isnan(fv)) ? NAN : (fv < fc ? fv : fc);
        uint16_t next16 = is_bf16 ? f32_to_bf16(fn) : f32_to_f16(fn);
        uint32_t next_word = (assumed & ~mask) | (static_cast<uint32_t>(next16) << shift);
        old = atomicCAS(word_ptr, assumed, next_word);
    } while (assumed != old);
}

template <typename T>
__device__ __forceinline__ void atomic_combine_sub32(T* base, uint64_t off, T val, uint32_t op) {
    uintptr_t byte_addr = reinterpret_cast<uintptr_t>(base + off);
    uint32_t shift = static_cast<uint32_t>((byte_addr & 3U) * 8U);
    uint32_t* word_ptr = reinterpret_cast<uint32_t*>(byte_addr & ~static_cast<uintptr_t>(3U));
    uint32_t elem_mask = (sizeof(T) == 1) ? 0xffU : 0xffffU;
    uint32_t mask = elem_mask << shift;
    uint32_t old = *word_ptr, assumed;
    do {
        assumed = old;
        uint32_t raw = (assumed >> shift) & elem_mask;
        T cur = static_cast<T>(raw);
        T next;
        if (op == SCATTER_SUM) next = static_cast<T>(cur + val);
        else if (op == SCATTER_MAX) next = val > cur ? val : cur;
        else next = val < cur ? val : cur;
        uint32_t next_word = (assumed & ~mask) | ((static_cast<uint32_t>(next) & elem_mask) << shift);
        old = atomicCAS(word_ptr, assumed, next_word);
    } while (assumed != old);
}

template <typename T>
__device__ __forceinline__ void atomic_combine_32(T* addr, T val, uint32_t op) {
    uint32_t* uaddr = reinterpret_cast<uint32_t*>(addr);
    uint32_t old = *uaddr, assumed;
    do {
        assumed = old;
        T cur = static_cast<T>(assumed);
        T next = (op == SCATTER_SUM) ? static_cast<T>(cur + val) : (op == SCATTER_MAX ? (val > cur ? val : cur) : (val < cur ? val : cur));
        old = atomicCAS(uaddr, assumed, static_cast<uint32_t>(next));
    } while (assumed != old);
}

template <typename T>
__device__ __forceinline__ void atomic_combine_64(T* addr, T val, uint32_t op) {
    unsigned long long* uaddr = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *uaddr, assumed;
    do {
        assumed = old;
        T cur = static_cast<T>(assumed);
        T next = (op == SCATTER_SUM) ? static_cast<T>(cur + val) : (op == SCATTER_MAX ? (val > cur ? val : cur) : (val < cur ? val : cur));
        old = atomicCAS(uaddr, assumed, static_cast<unsigned long long>(next));
    } while (assumed != old);
}

extern "C" __global__ void scatter_f32(float* out, const void* idx, const float* upd, uint64_t n, uint32_t op, ScatterSpec s) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t off;
    if (i < n && compute_scatter_op_offset(i, idx, s, off)) atomic_combine_f32(out + off, upd[i], op);
}
extern "C" __global__ void scatter_f64(double* out, const void* idx, const double* upd, uint64_t n, uint32_t op, ScatterSpec s) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t off;
    if (i < n && compute_scatter_op_offset(i, idx, s, off)) atomic_combine_f64(out + off, upd[i], op);
}
extern "C" __global__ void scatter_f16(uint16_t* out, const void* idx, const uint16_t* upd, uint64_t n, uint32_t op, ScatterSpec s) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t off;
    if (i < n && compute_scatter_op_offset(i, idx, s, off)) atomic_combine_u16_float(out, off, upd[i], op, false);
}
extern "C" __global__ void scatter_bf16(uint16_t* out, const void* idx, const uint16_t* upd, uint64_t n, uint32_t op, ScatterSpec s) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t off;
    if (i < n && compute_scatter_op_offset(i, idx, s, off)) atomic_combine_u16_float(out, off, upd[i], op, true);
}

#define DEFINE_SCATTER_INT(SUFFIX, T, FN)                                                                        \
    extern "C" __global__ void scatter_##SUFFIX(                                                                 \
        T* out, const void* idx, const T* upd, uint64_t n, uint32_t op, ScatterSpec s) {                         \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        uint64_t off;                                                                                            \
        if (i < n && compute_scatter_op_offset(i, idx, s, off)) FN;                                              \
    }

DEFINE_SCATTER_INT(i8, int8_t, atomic_combine_sub32<int8_t>(out, off, upd[i], op))
DEFINE_SCATTER_INT(i16, int16_t, atomic_combine_sub32<int16_t>(out, off, upd[i], op))
DEFINE_SCATTER_INT(u8, uint8_t, atomic_combine_sub32<uint8_t>(out, off, upd[i], op))
DEFINE_SCATTER_INT(u16, uint16_t, atomic_combine_sub32<uint16_t>(out, off, upd[i], op))
DEFINE_SCATTER_INT(i32, int32_t, atomic_combine_32<int32_t>(out + off, upd[i], op))
DEFINE_SCATTER_INT(u32, uint32_t, atomic_combine_32<uint32_t>(out + off, upd[i], op))
DEFINE_SCATTER_INT(i64, int64_t, atomic_combine_64<int64_t>(out + off, upd[i], op))
DEFINE_SCATTER_INT(u64, uint64_t, atomic_combine_64<uint64_t>(out + off, upd[i], op))

extern "C" __global__ void scatter_c64(float2* out, const void* idx, const float2* upd, uint64_t n, uint32_t op, ScatterSpec s) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t off;
    if (i < n && compute_scatter_op_offset(i, idx, s, off)) {
        atomicAdd(&out[off].x, upd[i].x);
        atomicAdd(&out[off].y, upd[i].y);
    }
}
extern "C" __global__ void scatter_c128(double2* out, const void* idx, const double2* upd, uint64_t n, uint32_t op, ScatterSpec s) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t off;
    if (i < n && compute_scatter_op_offset(i, idx, s, off)) {
        atomic_combine_f64(&out[off].x, upd[i].x, SCATTER_SUM);
        atomic_combine_f64(&out[off].y, upd[i].y, SCATTER_SUM);
    }
}

// ============================================================================
// 6. DynamicSlice & DynamicUpdateSlice (GPU-side clamped start indices)
// ============================================================================

struct DynamicSliceSpec {
    uint64_t op_dims[MAX_BCAST_RANK];
    uint64_t op_strides[MAX_BCAST_RANK];
    uint64_t slice_dims[MAX_BCAST_RANK];
    uint64_t idx_ptrs[MAX_BCAST_RANK]; // CUdeviceptr to scalar index value for each axis
    uint32_t rank;
    uint32_t idx_dt;
};

__device__ __forceinline__ uint64_t compute_dynamic_slice_op_off(uint64_t slice_idx, const DynamicSliceSpec& spec) {
    uint64_t op_off = 0;
    uint64_t rem = slice_idx;
    for (int d = static_cast<int>(spec.rank) - 1; d >= 0; --d) {
        uint64_t sdim = spec.slice_dims[d];
        uint64_t coord = rem % sdim;
        rem /= sdim;
        const void* ptr = reinterpret_cast<const void*>(static_cast<uintptr_t>(spec.idx_ptrs[d]));
        int64_t start = load_index_at(ptr, 0, spec.idx_dt);
        int64_t max_start = static_cast<int64_t>(spec.op_dims[d] - sdim);
        if (start < 0) start = 0;
        if (start > max_start) start = max_start;
        op_off += (static_cast<uint64_t>(start) + coord) * spec.op_strides[d];
    }
    return op_off;
}

#define DEFINE_DYNSLICE_KERNELS(BYTES, T)                                                                        \
    extern "C" __global__ void dynamic_slice_b##BYTES(                                                           \
        const T* operand, T* out, uint64_t n, DynamicSliceSpec spec) {                                           \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        if (i < n) out[i] = operand[compute_dynamic_slice_op_off(i, spec)];                                      \
    }                                                                                                            \
    extern "C" __global__ void dynamic_update_slice_b##BYTES(                                                    \
        T* out, const T* update, uint64_t n, DynamicSliceSpec spec) {                                            \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        if (i < n) out[compute_dynamic_slice_op_off(i, spec)] = update[i];                                       \
    }

DEFINE_DYNSLICE_KERNELS(1, uint8_t)
DEFINE_DYNSLICE_KERNELS(2, uint16_t)
DEFINE_DYNSLICE_KERNELS(4, uint32_t)
DEFINE_DYNSLICE_KERNELS(8, uint64_t)
DEFINE_DYNSLICE_KERNELS(16, double2)

// Fast contiguous axis-0 DynamicUpdateSlice: when update.Dims[1:] == operand.Dims[1:],
// every trailing axis clamps to start 0, so the update writes a single contiguous region
// at offset clamp(start0, 0, max_start) * slice_stride with 16/8/4/2/1-byte transfers.
#define DEFINE_DYN_UPDATE_SLICE_AXIS0(BYTES, T)                                                                  \
    extern "C" __global__ void dynamic_update_slice_axis0_b##BYTES(                                              \
        T* __restrict__ out,                                                                                     \
        const T* __restrict__ update,                                                                            \
        const void* __restrict__ start0_ptr,                                                                     \
        uint64_t n,                                                                                              \
        uint64_t slice_stride,                                                                                   \
        int64_t max_start,                                                                                       \
        uint32_t idx_dt                                                                                          \
    ) {                                                                                                          \
        uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;                               \
        if (i >= n) return;                                                                                      \
        int64_t raw = load_index_at(start0_ptr, 0, idx_dt);                                                      \
        if (raw < 0) raw = 0;                                                                                    \
        if (raw > max_start) raw = max_start;                                                                    \
        out[static_cast<uint64_t>(raw) * slice_stride + i] = update[i];                                          \
    }

DEFINE_DYN_UPDATE_SLICE_AXIS0(1, uint8_t)
DEFINE_DYN_UPDATE_SLICE_AXIS0(2, uint16_t)
DEFINE_DYN_UPDATE_SLICE_AXIS0(4, uint32_t)
DEFINE_DYN_UPDATE_SLICE_AXIS0(8, uint64_t)
DEFINE_DYN_UPDATE_SLICE_AXIS0(16, double2)

// Fused DynamicUpdateSlice chain: collapses L <= 32 consecutive single-slice DynamicUpdateSlice
// ops writing Slice(src, src_offset + step) along `axis` into `out` at dynamic indices idx_ptrs[step]
// (clamped to [0, cap-1]) into a single 128-bit vectorized launch. Preserves exact sequential
// last-write-wins semantics even when multiple steps resolve to the same destination slot.
#define DUS_CHAIN_MAX_LEN 32

struct DynamicUpdateSliceChainSpec {
    uint64_t outer;
    uint64_t cap;
    uint64_t src_axis_dim;
    uint64_t src_offset;
    uint64_t inner_vec;
    uint64_t idx_ptrs[DUS_CHAIN_MAX_LEN];
    uint32_t chain_len;
    uint32_t idx_dt;
};

#define DEFINE_DYN_UPDATE_SLICE_CHAIN(BYTES, T)                                                                  \
    extern "C" __global__ void dynamic_update_slice_chain_b##BYTES(                                              \
        T* __restrict__ out,                                                                                     \
        const T* __restrict__ src,                                                                               \
        uint64_t total_vec,                                                                                      \
        DynamicUpdateSliceChainSpec spec                                                                         \
    ) {                                                                                                          \
        __shared__ uint64_t s_dst[DUS_CHAIN_MAX_LEN];                                                            \
        __shared__ uint8_t s_skip[DUS_CHAIN_MAX_LEN];                                                            \
        const uint32_t tid = threadIdx.x;                                                                        \
        if (tid < spec.chain_len) {                                                                              \
            const void* ptr = reinterpret_cast<const void*>(static_cast<uintptr_t>(spec.idx_ptrs[tid]));         \
            int64_t raw = load_index_at(ptr, 0, spec.idx_dt);                                                    \
            int64_t max_start = static_cast<int64_t>(spec.cap) - 1LL;                                            \
            if (raw < 0LL) raw = 0LL;                                                                            \
            if (raw > max_start) raw = max_start;                                                                \
            s_dst[tid] = static_cast<uint64_t>(raw);                                                             \
        }                                                                                                        \
        __syncthreads();                                                                                         \
        if (tid < spec.chain_len) {                                                                              \
            uint64_t my_dst = s_dst[tid];                                                                        \
            uint8_t skip = 0U;                                                                                   \
            for (uint32_t b = tid + 1U; b < spec.chain_len; ++b) {                                               \
                if (s_dst[b] == my_dst) {                                                                        \
                    skip = 1U;                                                                                   \
                    break;                                                                                       \
                }                                                                                                \
            }                                                                                                    \
            s_skip[tid] = skip;                                                                                  \
        }                                                                                                        \
        __syncthreads();                                                                                         \
        const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;                               \
        if (idx >= total_vec) return;                                                                            \
        const uint64_t in_vec = idx % spec.inner_vec;                                                            \
        const uint64_t tmp = idx / spec.inner_vec;                                                               \
        const uint32_t step = static_cast<uint32_t>(tmp % static_cast<uint64_t>(spec.chain_len));                \
        if (s_skip[step]) return;                                                                                \
        const uint64_t o = tmp / static_cast<uint64_t>(spec.chain_len);                                          \
        const uint64_t dst_slot = s_dst[step];                                                                   \
        const uint64_t src_slot = spec.src_offset + static_cast<uint64_t>(step);                                 \
        out[(o * spec.cap + dst_slot) * spec.inner_vec + in_vec] =                                               \
            src[(o * spec.src_axis_dim + src_slot) * spec.inner_vec + in_vec];                                   \
    }

DEFINE_DYN_UPDATE_SLICE_CHAIN(1, uint8_t)
DEFINE_DYN_UPDATE_SLICE_CHAIN(2, uint16_t)
DEFINE_DYN_UPDATE_SLICE_CHAIN(4, uint32_t)
DEFINE_DYN_UPDATE_SLICE_CHAIN(8, uint64_t)
DEFINE_DYN_UPDATE_SLICE_CHAIN(16, double2)

// ============================================================================
// 7. Inline Int64 Write (sync-free DynamicShape / DynamicDimensionSize)
// ============================================================================

struct InlineI64Spec {
    int64_t vals[MAX_BCAST_RANK];
};

extern "C" __global__ void write_i64_inline(int64_t* out, uint32_t n, InlineI64Spec spec) {
    uint32_t i = threadIdx.x;
    if (i < n) {
        out[i] = spec.vals[i];
    }
}

// ============================================================================
// 8. Bank-Conflict-Free 32x32 Shared-Memory Tiled Batched 2D Transpose
//    [Batch, Rows, Cols] -> [Batch, Cols, Rows]
//    blockDim = (32, 8, 1), gridDim = (ceil(Cols/32), ceil(Rows/32), min(Batch, 65535))
// ============================================================================

template <typename T>
__device__ __forceinline__ void transpose_tiled_impl(
    const T* __restrict__ in,
    T* __restrict__ out,
    uint32_t batch,
    uint32_t rows,
    uint32_t cols
) {
    __shared__ T tile[32][33];
    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t tile_col = blockIdx.x * 32U;
    uint32_t tile_row = blockIdx.y * 32U;
    uint32_t in_col = tile_col + tx;
    uint32_t out_col = tile_row + tx;
    uint64_t plane_elems = static_cast<uint64_t>(rows) * cols;

    for (uint32_t b = blockIdx.z; b < batch; b += gridDim.z) {
        uint64_t base = static_cast<uint64_t>(b) * plane_elems;
        if (in_col < cols) {
            #pragma unroll
            for (uint32_t j = 0U; j < 32U; j += 8U) {
                uint32_t in_row = tile_row + ty + j;
                if (in_row < rows) {
                    tile[ty + j][tx] = in[base + static_cast<uint64_t>(in_row) * cols + in_col];
                }
            }
        }
        __syncthreads();
        if (out_col < rows) {
            #pragma unroll
            for (uint32_t j = 0U; j < 32U; j += 8U) {
                uint32_t out_row = tile_col + ty + j;
                if (out_row < cols) {
                    out[base + static_cast<uint64_t>(out_row) * rows + out_col] = tile[tx][ty + j];
                }
            }
        }
        if (b + gridDim.z < batch) {
            __syncthreads();
        }
    }
}

#define DEFINE_TRANSPOSE_TILED(B, T) \
extern "C" __global__ void transpose_tiled_b##B( \
    const T* __restrict__ in, T* __restrict__ out, uint32_t batch, uint32_t rows, uint32_t cols \
) { \
    transpose_tiled_impl<T>(in, out, batch, rows, cols); \
}

DEFINE_TRANSPOSE_TILED(1, uint8_t)
DEFINE_TRANSPOSE_TILED(2, uint16_t)
DEFINE_TRANSPOSE_TILED(4, uint32_t)
DEFINE_TRANSPOSE_TILED(8, uint64_t)
DEFINE_TRANSPOSE_TILED(16, uint4)

// Fused 32x32 shared-memory tiled batched 2D Transpose with optional pre-transpose column scale
// (scale[cols]) and post-transpose residual addition (res[batch, cols, rows]):
//   out[b, c, r] = in[b, r, c] * (scale ? scale[c] : 1) + (res ? res[b, c, r] : 0)
template <int MODE> struct TransposeEpTraits;
template <> struct TransposeEpTraits<0> { // Float32
    using T = float;
    using AccT = float;
    static __device__ __forceinline__ AccT load(T v) { return v; }
    static __device__ __forceinline__ T store(AccT v) { return v; }
};
template <> struct TransposeEpTraits<1> { // Float64
    using T = double;
    using AccT = double;
    static __device__ __forceinline__ AccT load(T v) { return v; }
    static __device__ __forceinline__ T store(AccT v) { return v; }
};
template <> struct TransposeEpTraits<2> { // Float16
    using T = uint16_t;
    using AccT = float;
    static __device__ __forceinline__ AccT load(T v) { return f16_to_f32(v); }
    static __device__ __forceinline__ T store(AccT v) { return f32_to_f16(v); }
};
template <> struct TransposeEpTraits<3> { // BFloat16
    using T = uint16_t;
    using AccT = float;
    static __device__ __forceinline__ AccT load(T v) { return bf16_to_f32(v); }
    static __device__ __forceinline__ T store(AccT v) { return f32_to_bf16(v); }
};

template <int MODE>
__device__ __forceinline__ void transpose_tiled_ep_impl(
    const typename TransposeEpTraits<MODE>::T* __restrict__ in,
    const typename TransposeEpTraits<MODE>::T* __restrict__ scale,
    const typename TransposeEpTraits<MODE>::T* __restrict__ res,
    typename TransposeEpTraits<MODE>::T* __restrict__ out,
    uint32_t batch,
    uint32_t rows,
    uint32_t cols
) {
    using Tr = TransposeEpTraits<MODE>;
    using AccT = typename Tr::AccT;
    __shared__ AccT tile[32][33];
    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t tile_col = blockIdx.x * 32U;
    uint32_t tile_row = blockIdx.y * 32U;
    uint32_t in_col = tile_col + tx;
    uint32_t out_col = tile_row + tx;
    uint64_t plane_elems = static_cast<uint64_t>(rows) * cols;

    AccT s_val = static_cast<AccT>(1.0);
    if (scale != nullptr && in_col < cols) {
        s_val = Tr::load(scale[in_col]);
    }

    for (uint32_t b = blockIdx.z; b < batch; b += gridDim.z) {
        uint64_t base = static_cast<uint64_t>(b) * plane_elems;
        if (in_col < cols) {
            #pragma unroll
            for (uint32_t j = 0U; j < 32U; j += 8U) {
                uint32_t in_row = tile_row + ty + j;
                if (in_row < rows) {
                    AccT v = Tr::load(in[base + static_cast<uint64_t>(in_row) * cols + in_col]);
                    if (scale != nullptr) {
                        v *= s_val;
                    }
                    tile[ty + j][tx] = v;
                }
            }
        }
        __syncthreads();
        if (out_col < rows) {
            #pragma unroll
            for (uint32_t j = 0U; j < 32U; j += 8U) {
                uint32_t out_row = tile_col + ty + j;
                if (out_row < cols) {
                    uint64_t dst_off = base + static_cast<uint64_t>(out_row) * rows + out_col;
                    AccT v = tile[tx][ty + j];
                    if (res != nullptr) {
                        v += Tr::load(res[dst_off]);
                    }
                    out[dst_off] = Tr::store(v);
                }
            }
        }
        if (b + gridDim.z < batch) {
            __syncthreads();
        }
    }
}

#define DEFINE_TRANSPOSE_TILED_EP(SUFFIX, MODE) \
extern "C" __global__ void transpose_tiled_ep_##SUFFIX( \
    const TransposeEpTraits<MODE>::T* __restrict__ in, \
    const TransposeEpTraits<MODE>::T* __restrict__ scale, \
    const TransposeEpTraits<MODE>::T* __restrict__ res, \
    TransposeEpTraits<MODE>::T* __restrict__ out, \
    uint32_t batch, uint32_t rows, uint32_t cols \
) { \
    transpose_tiled_ep_impl<MODE>(in, scale, res, out, batch, rows, cols); \
}

DEFINE_TRANSPOSE_TILED_EP(f32,  0)
DEFINE_TRANSPOSE_TILED_EP(f64,  1)
DEFINE_TRANSPOSE_TILED_EP(f16,  2)
DEFINE_TRANSPOSE_TILED_EP(bf16, 3)
