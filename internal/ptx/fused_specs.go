// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ptx

// SDPABlockSize matches SDPA_BLOCK_SIZE in kernels/gomlx/fused.cu.
const SDPABlockSize uint32 = 128

// SDPAMaxHeadDim matches SDPA_MAX_HEAD_DIM in kernels/gomlx/fused.cu.
const SDPAMaxHeadDim = 1024

// TopKMaxKernelK matches TOPK_MAX_K in kernels/gomlx/fused.cu.
const TopKMaxKernelK = 64

// SDPASpec matches struct SDPASpec in kernels/gomlx/fused.cu (184 bytes, 8-byte aligned).
type SDPASpec struct {
	BatchSize       uint64
	NumHeads        uint64
	NumKVHeads      uint64
	SeqLen          uint64
	KVLen           uint64
	HeadDim         uint64
	QBatchStride    uint64
	QHeadStride     uint64
	QSeqStride      uint64
	KVBatchStride   uint64
	KVHeadStride    uint64
	KVSeqStride     uint64
	MaskBatchStride uint64
	MaskHeadStride  uint64
	MaskSeqStride   uint64
	MaskKVStride    uint64
	BiasBatchStride uint64
	BiasHeadStride  uint64
	BiasSeqStride   uint64
	BiasKVStride    uint64
	Scale           float64
	Causal          uint32
	MaskMode        uint32 // 0=none, 1=bool, 2=additive
	HasBias         uint32
	HasSeqLens      uint32
}

// RoPESpec matches struct RoPESpec in kernels/gomlx/fused.cu (176 bytes, 8-byte aligned).
type RoPESpec struct {
	OuterDims     [MaxBroadcastRank]uint64
	CosRowStrides [MaxBroadcastRank]uint64
	TotalRows     uint64
	HeadDim       uint64
	DimStart      uint64
	RotaryHalfDim uint64
	OuterRank     uint32
	Interleaved   uint32
	Inverse       uint32
	CosIsF32      uint32
}

// SplitMultiSpec matches struct SplitMultiSpec in kernels/gomlx/fused.cu (152 bytes, 8-byte aligned).
type SplitMultiSpec struct {
	OutPtrs  [4]uint64
	BiasPtrs [4]uint64
	Offsets  [4]uint64
	Dims     [4]uint64
	NumRows  uint64
	TotalOut uint64
	Count    uint32
	_        uint32
}
