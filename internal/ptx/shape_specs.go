// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ptx

// ScatterOp matches enum ScatterOp in kernels/gomlx/shape.cu.
const (
	ScatterOpSum uint32 = 0
	ScatterOpMax uint32 = 1
	ScatterOpMin uint32 = 2
)

// ConcatMultiMaxInputs is the maximum number of inputs handled in a single concat_multi launch.
// Larger Concatenates are dispatched in chunks of ConcatMultiMaxInputs.
const ConcatMultiMaxInputs = 24

// SliceMultiMaxOutputs is the maximum number of sibling Slice outputs handled in a single split_multi launch.
// Larger sibling slice groups are dispatched in chunks of SliceMultiMaxOutputs.
const SliceMultiMaxOutputs = 24

// ConcatMultiSpec matches struct ConcatMultiSpec in kernels/gomlx/shape.cu (416 bytes).
type ConcatMultiSpec struct {
	InPtrs        [ConcatMultiMaxInputs]uint64
	ColEnds       [ConcatMultiMaxInputs]uint64
	ChunkBaseCol  uint64
	OutRowElems   uint64
	ChunkRowElems uint64
	NumInputs     uint32
	_             uint32
}

// SliceMultiSpec matches struct SliceMultiSpec in kernels/gomlx/shape.cu (608 bytes).
type SliceMultiSpec struct {
	OutPtrs          [SliceMultiMaxOutputs]uint64
	SrcColStarts     [SliceMultiMaxOutputs]uint64
	OutColEnds       [SliceMultiMaxOutputs]uint64
	SrcRowElems      uint64
	TotalOutRowElems uint64
	Outer            uint64
	NumOutputs       uint32
	_                uint32
}

// StridedCopySpec matches struct StridedCopySpec in kernels/gomlx/shape.cu.
type StridedCopySpec struct {
	Dims       [MaxBroadcastRank]uint64
	Strides    [MaxBroadcastRank]int64
	BaseOffset int64
	Rank       uint32
	_          uint32
}

// PadSpec matches struct PadSpec in kernels/gomlx/shape.cu.
type PadSpec struct {
	OutDims      [MaxBroadcastRank]uint64
	InDims       [MaxBroadcastRank]uint64
	InStrides    [MaxBroadcastRank]uint64
	Start        [MaxBroadcastRank]int64
	InteriorStep [MaxBroadcastRank]uint64
	Rank         uint32
	_            uint32
}

// GatherSpec matches struct GatherSpec in kernels/gomlx/shape.cu.
type GatherSpec struct {
	OutDims           [MaxBroadcastRank]uint64
	OpDims            [MaxBroadcastRank]uint64
	OpStrides         [MaxBroadcastRank]uint64
	SliceSizes        [MaxBroadcastRank]uint64
	IdxBatchStrides   [MaxBroadcastRank]uint64
	IdxVecStride      uint64
	OutToOpOffsetAxis [MaxBroadcastRank]int32
	StartIndexMap     [MaxBroadcastRank]int32
	OutRank           uint32
	OpRank            uint32
	IdxVecLen         uint32
	IdxDT             uint32
}

// ScatterSpec matches struct ScatterSpec in kernels/gomlx/shape.cu.
type ScatterSpec struct {
	UpdDims           [MaxBroadcastRank]uint64
	OpDims            [MaxBroadcastRank]uint64
	OpStrides         [MaxBroadcastRank]uint64
	IdxBatchStrides   [MaxBroadcastRank]uint64
	IdxVecStride      uint64
	UpdToOpWindowAxis [MaxBroadcastRank]int32
	ScatterToOpAxis   [MaxBroadcastRank]int32
	UpdRank           uint32
	OpRank            uint32
	IdxVecLen         uint32
	IdxDT             uint32
}

// DynamicSliceSpec matches struct DynamicSliceSpec in kernels/gomlx/shape.cu.
type DynamicSliceSpec struct {
	OpDims    [MaxBroadcastRank]uint64
	OpStrides [MaxBroadcastRank]uint64
	SliceDims [MaxBroadcastRank]uint64
	IdxPtrs   [MaxBroadcastRank]uint64
	Rank      uint32
	IdxDT     uint32
}

// DUSChainMaxLen matches DUS_CHAIN_MAX_LEN in kernels/gomlx/shape.cu.
const DUSChainMaxLen = 32

// DynamicUpdateSliceChainSpec matches struct DynamicUpdateSliceChainSpec in kernels/gomlx/shape.cu (304 bytes).
type DynamicUpdateSliceChainSpec struct {
	Outer      uint64
	Cap        uint64
	SrcAxisDim uint64
	SrcOffset  uint64
	InnerVec   uint64
	IdxPtrs    [DUSChainMaxLen]uint64
	ChainLen   uint32
	IdxDT      uint32
}

// InlineI64Spec matches struct InlineI64Spec in kernels/gomlx/shape.cu.
type InlineI64Spec struct {
	Vals [MaxBroadcastRank]int64
}

// RowMajorStrides computes contiguous row-major element strides for dims (requires len(dims) <= MaxBroadcastRank).
func RowMajorStrides(dims []int) [MaxBroadcastRank]uint64 {
	var strides [MaxBroadcastRank]uint64
	if len(dims) == 0 {
		return strides
	}
	s := uint64(1)
	for i := len(dims) - 1; i >= 0; i-- {
		strides[i] = s
		s *= uint64(dims[i])
	}
	return strides
}

// RowMajorStridesSlice computes contiguous row-major element strides for dims of arbitrary rank,
// reusing scratch without heap allocation whenever len(dims) <= MaxBroadcastRank.
func RowMajorStridesSlice(dims []int, scratch *[MaxBroadcastRank]uint64) []uint64 {
	n := len(dims)
	if n == 0 {
		return nil
	}
	var strides []uint64
	if n <= MaxBroadcastRank && scratch != nil {
		strides = scratch[:n]
	} else {
		strides = make([]uint64, n)
	}
	s := uint64(1)
	for i := n - 1; i >= 0; i-- {
		strides[i] = s
		s *= uint64(dims[i])
	}
	return strides
}

// InnerStride returns the product of dims[axis+1:] (the row-major element stride along axis)
// for shapes of arbitrary rank without allocating.
func InnerStride(dims []int, axis int) uint64 {
	s := uint64(1)
	for i := len(dims) - 1; i > axis; i-- {
		s *= uint64(dims[i])
	}
	return s
}
