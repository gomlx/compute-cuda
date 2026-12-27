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

// QKVPrepFlag bits for QKVPrepSpec.Flags (matching fused.cu).
const (
	QKVPrepFlagHasQNorm    uint32 = 1 << 0
	QKVPrepFlagHasQGamma   uint32 = 1 << 1
	QKVPrepFlagHasKNorm    uint32 = 1 << 2
	QKVPrepFlagHasKGamma   uint32 = 1 << 3
	QKVPrepFlagHasKCache   uint32 = 1 << 4
	QKVPrepFlagHasVCache   uint32 = 1 << 5
	QKVPrepFlagCosIsF32    uint32 = 1 << 6
	QKVPrepFlagInterleaved uint32 = 1 << 7
	QKVPrepFlagQGammaIsF32 uint32 = 1 << 8
	QKVPrepFlagKGammaIsF32 uint32 = 1 << 9
	QKVPrepFlagHasVNorm    uint32 = 1 << 10
)

// QKVPrepSpec matches struct QKVPrepSpec in kernels/gomlx/fused.cu (224 bytes, 8-byte aligned).
type QKVPrepSpec struct {
	BatchSize       uint64
	SeqLen          uint64
	NumQHeads       uint64
	NumKVHeads      uint64
	HeadDim         uint64
	RotaryHalfDim   uint64
	KVCap           uint64
	QInBatchStride  uint64
	QInHeadStride   uint64
	QInSeqStride    uint64
	QOutBatchStride uint64
	QOutHeadStride  uint64
	QOutSeqStride   uint64
	KInBatchStride  uint64
	KInHeadStride   uint64
	KInSeqStride    uint64
	KOutBatchStride uint64
	KOutHeadStride  uint64
	KOutSeqStride   uint64
	VInBatchStride  uint64
	VInHeadStride   uint64
	VInSeqStride    uint64
	CosBatchStride  uint64
	CosSeqStride    uint64
	QEps            float32
	QGammaOffset    float32
	KEps            float32
	KGammaOffset    float32
	Flags           uint32
	PosDType        uint32
	VEps            float32
	Pad             uint32
}

// QKVPrepScatterPos matches struct QKVPrepScatterPos in kernels/gomlx/fused.cu (256 bytes, 8-byte aligned).
type QKVPrepScatterPos struct {
	Ptrs [32]uint64
}

// HalfMultiDenseArgs matches struct FusedHalfMultiOut in kernels/gomlx/fused.cu (248 bytes, 8-byte aligned).
// Passes per-member weight, output, and optional bias pointers directly so BF16/FP16 multi-output
// M=1 GEMVs (e.g. Q+K+V or 6-way GDP v+k+q+z+b+a) execute zero-copy without duplicating weights in VRAM.
type HalfMultiDenseArgs struct {
	WPtrs    [6]uint64
	OutPtrs  [6]uint64
	BiasPtrs [6]uint64
	Offsets  [6]uint64
	Dims     [6]uint64
	Count    uint32
	HasBias  uint32
}
