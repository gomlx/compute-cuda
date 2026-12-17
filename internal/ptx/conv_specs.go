// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ptx

// MaxSpatialRank is the maximum spatial dimensionality supported by ConvGeneral kernels.
const MaxSpatialRank = 6

// ConvEpilogueSpec flags matching CONV_EP_* in kernels/gomlx/conv_epilogue.cuh.
const (
	ConvEpilogueBias  uint32 = 1
	ConvEpilogueRes   uint32 = 2
	ConvEpilogueClamp uint32 = 4
)

// ConvEpilogueSpec matches struct ConvEpilogueSpec in kernels/gomlx/conv_epilogue.cuh (16 bytes, 8-byte aligned).
type ConvEpilogueSpec struct {
	ActParam float64
	Flags    uint32
	Act      uint32
}

// Conv1DDepthwiseSpec matches struct Conv1DDepthwiseSpec in kernels/gomlx/conv_pool_bn.cu (56 bytes, 8-byte aligned).
type Conv1DDepthwiseSpec struct {
	KSpStride   uint64
	KChanStride uint64
	Batch       uint32
	InS         uint32
	OutS        uint32
	Channels    uint32
	KSize       uint32
	Stride      uint32
	PadLow      int32
	InDil       uint32
	KDil        uint32
	_           uint32
}

// Conv2DDepthwiseSpec matches struct Conv2DDepthwiseSpec in kernels/gomlx/conv_pool_bn.cu (88 bytes, 8-byte aligned).
type Conv2DDepthwiseSpec struct {
	KSpHStride  uint64
	KSpWStride  uint64
	KChanStride uint64
	Batch       uint32
	InH         uint32
	InW         uint32
	OutH        uint32
	OutW        uint32
	CIn         uint32
	COut        uint32
	Mult        uint32
	KH          uint32
	KW          uint32
	StrideH     uint32
	StrideW     uint32
	PadH        int32
	PadW        int32
	KDilH       uint32
	KDilW       uint32
}

// Im2Col2DNHWCSpec matches struct Im2Col2DNHWCSpec in kernels/gomlx/conv_pool_bn.cu (64 bytes, 4-byte aligned).
type Im2Col2DNHWCSpec struct {
	Batch   uint32
	InH     uint32
	InW     uint32
	CIn     uint32
	OutH    uint32
	OutW    uint32
	KH      uint32
	KW      uint32
	StrideH uint32
	StrideW uint32
	PadH    int32
	PadW    int32
	InDilH  uint32
	InDilW  uint32
	KDilH   uint32
	KDilW   uint32
}

// Col2Im1DNLCSpec matches struct Col2Im1DNLCSpec in kernels/gomlx/conv_pool_bn.cu (48 bytes, 8-byte aligned).
type Col2Im1DNLCSpec struct {
	Batch    uint32
	InS      uint32
	OutS     uint32
	COut     uint32
	KSize    uint32
	InDil    uint32
	PadLow   int32
	HasBias  uint32
	HasRes   uint32
	Act      uint32
	ActParam float64
}

// Col2Im2DNCHWSpec matches struct Col2Im2DNCHWSpec in kernels/gomlx/conv_pool_bn.cu (48 bytes, 4-byte aligned).
type Col2Im2DNCHWSpec struct {
	Batch  uint32
	InH    uint32
	InW    uint32
	OutH   uint32
	OutW   uint32
	COut   uint32
	KH     uint32
	KW     uint32
	InDilH uint32
	InDilW uint32
	PadH   int32
	PadW   int32
}

// Conv1DImplicitGemmSpec matches struct Conv1DImplicitGemmSpec in kernels/gomlx/conv1d_tc.cu (56 bytes, 4-byte aligned).
type Conv1DImplicitGemmSpec struct {
	Batch    uint32
	InS      uint32
	OutS     uint32
	CIn      uint32
	COut     uint32
	KSize    uint32
	Stride   uint32
	PadLow   int32
	KDil     uint32
	HasBias  uint32
	HasRes   uint32
	Act      uint32
	ActParam float32
	_        uint32
}

// Im2ColSpec matches struct Im2ColSpec in kernels/gomlx/conv_pool_bn.cu.
type Im2ColSpec struct {
	OutSpatialDims   [MaxSpatialRank]uint64
	KSpatialDims     [MaxSpatialRank]uint64
	InSpatialDims    [MaxSpatialRank]uint64
	InSpatialStrides [MaxSpatialRank]uint64
	Strides          [MaxSpatialRank]uint64
	PadLow           [MaxSpatialRank]int64
	InDilations      [MaxSpatialRank]uint64
	KDilations       [MaxSpatialRank]uint64
	InBatchStride    uint64
	InChanStride     uint64
	BatchOut         uint64
	OutSpSize        uint64
	KSpSize          uint64
	CInPerGroup      uint64
	SpatialRank      uint32
	ChanGroups       uint32
}

// ConvDirectSpec matches struct ConvDirectSpec in kernels/gomlx/conv_pool_bn.cu.
type ConvDirectSpec struct {
	OutDims           [MaxBroadcastRank]uint64
	InStrides         [MaxBroadcastRank]uint64
	KStrides          [MaxBroadcastRank]uint64
	InSpDims          [MaxSpatialRank]uint64
	KSpDims           [MaxSpatialRank]uint64
	Strides           [MaxSpatialRank]uint64
	PadLow            [MaxSpatialRank]int64
	InDilations       [MaxSpatialRank]uint64
	KDilations        [MaxSpatialRank]uint64
	KSpSize           uint64
	KInChans          uint64
	OutBatchSize      uint64
	OutChansPerCGroup uint64
	OutChansPerBGroup uint64
	Rank              uint32
	SpatialRank       uint32
	InBatchAxis       uint32
	InChanAxis        uint32
	KInChanAxis       uint32
	KOutChanAxis      uint32
	OutBatchAxis      uint32
	OutChanAxis       uint32
	InSpAxes          [MaxSpatialRank]uint32
	KSpAxes           [MaxSpatialRank]uint32
	OutSpAxes         [MaxSpatialRank]uint32
	ChanGroups        uint32
	BatchGroups       uint32
}

// ReduceWindowSpec matches struct ReduceWindowSpec in kernels/gomlx/conv_pool_bn.cu.
type ReduceWindowSpec struct {
	OutDims       [MaxBroadcastRank]uint64
	InDims        [MaxBroadcastRank]uint64
	InStrides     [MaxBroadcastRank]uint64
	WinDims       [MaxBroadcastRank]uint64
	Strides       [MaxBroadcastRank]uint64
	BaseDilations [MaxBroadcastRank]uint64
	WinDilations  [MaxBroadcastRank]uint64
	PadLow        [MaxBroadcastRank]int64
	WinSize       uint64
	Rank          uint32
	Op            uint32
}

// ReduceWindow2DNCHWSpec matches struct ReduceWindow2DNCHWSpec in kernels/gomlx/conv_pool_bn.cu (64 bytes).
type ReduceWindow2DNCHWSpec struct {
	BatchC    uint32
	InH       uint32
	InW       uint32
	OutH      uint32
	OutW      uint32
	WinH      uint32
	WinW      uint32
	StrideH   uint32
	StrideW   uint32
	PadH      int32
	PadW      int32
	WinDilH   uint32
	WinDilW   uint32
	Op        uint32
	PostScale float64
}

// ReduceWindow2DNHWCSpec matches struct ReduceWindow2DNHWCSpec in kernels/gomlx/conv_pool_bn.cu (72 bytes).
type ReduceWindow2DNHWCSpec struct {
	Batch     uint32
	Channels  uint32
	InH       uint32
	InW       uint32
	OutH      uint32
	OutW      uint32
	WinH      uint32
	WinW      uint32
	StrideH   uint32
	StrideW   uint32
	PadH      int32
	PadW      int32
	WinDilH   uint32
	WinDilW   uint32
	Op        uint32
	Pad0      uint32
	PostScale float64
}

// SelectAndScatterSpec matches struct SelectAndScatterSpec in kernels/gomlx/conv_pool_bn.cu.
type SelectAndScatterSpec struct {
	SrcDims   [MaxBroadcastRank]uint64
	OpDims    [MaxBroadcastRank]uint64
	OpStrides [MaxBroadcastRank]uint64
	WinDims   [MaxBroadcastRank]uint64
	Strides   [MaxBroadcastRank]uint64
	PadLow    [MaxBroadcastRank]int64
	WinSize   uint64
	Rank      uint32
	IsMin     uint32
}
