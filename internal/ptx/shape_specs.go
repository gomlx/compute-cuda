// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ptx

// ScatterOp matches enum ScatterOp in kernels/gomlx/shape.cu.
const (
	ScatterOpSum uint32 = 0
	ScatterOpMax uint32 = 1
	ScatterOpMin uint32 = 2
)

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

// InlineI64Spec matches struct InlineI64Spec in kernels/gomlx/shape.cu.
type InlineI64Spec struct {
	Vals [MaxBroadcastRank]int64
}

// RowMajorStrides computes contiguous row-major element strides for dims.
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
