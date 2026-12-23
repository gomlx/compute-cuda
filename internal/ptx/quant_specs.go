// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ptx

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
)

// QuantWarpBlockSize is the block size (4 warps = 128 threads) used by warp-per-output quantized dense kernels.
const QuantWarpBlockSize uint32 = 128

// XQ8BlockMetaBytes is the byte size of struct XQ8BlockMeta in kernels/gomlx/quant_mmq.cu.
const XQ8BlockMetaBytes uint64 = 8

// MMQTileVariant selects the tile dimensions for INT8 Tensor Core MMQ kernels.
type MMQTileVariant uint8

const (
	MMQTileTiny  MMQTileVariant = iota // BM=16, BN=64, 128 threads (small-M prefill M <= 16)
	MMQTileSmall                       // BM=64, BN=64, 128 threads (medium-M / narrow-N)
	MMQTileLarge                       // BM=128, BN=128, 256 threads (large prefill / batching)
)

// QuantMMQGGMLKernelName returns the INT8 Tensor Core MMQ family kernel name for ggmlType and tile variant.
func QuantMMQGGMLKernelName(ggmlType compute.GGMLQuantType, tile MMQTileVariant) (string, bool) {
	var base string
	switch ggmlType {
	case compute.GGMLQ8_0, compute.GGMLQ4_0, compute.GGMLQ5_0, compute.GGMLIQ4NL, compute.GGMLQ8_K:
		base = "quant_mmq_ggml_sym_"
	case compute.GGMLQ4_K:
		base = "quant_mmq_q4_k_"
	case compute.GGMLQ5_K, compute.GGMLQ4_1, compute.GGMLQ5_1:
		base = "quant_mmq_ggml_aff_"
	case compute.GGMLQ2_K:
		base = "quant_mmq_ggml_q2k_"
	case compute.GGMLQ6_K, compute.GGMLQ3_K:
		base = "quant_mmq_ggml_k16_"
	default:
		return "", false
	}
	switch tile {
	case MMQTileLarge:
		return base + "large", true
	case MMQTileSmall:
		return base + "small", true
	case MMQTileTiny:
		return base + "tiny", true
	default:
		return "", false
	}
}

// QuantMMVQMultiOut matches struct QuantMMVQMultiOut in kernels/gomlx/quant.cu (136 bytes, 8-byte aligned).
type QuantMMVQMultiOut struct {
	OutPtrs  [4]uint64
	BiasPtrs [4]uint64
	Offsets  [4]uint64
	Dims     [4]uint64
	Count    uint32
	HasBias  uint32
}

// QuantMMQSpec matches struct QuantMMQSpec in kernels/gomlx/quant_mmq.cu (64 bytes, 8-byte aligned).
type QuantMMQSpec struct {
	M            uint64
	K            uint64
	N            uint64
	WBytesPerRow uint64
	OutDT        uint32
	BiasDT       uint32
	HasBias      uint32
	ActType      uint32
	GridM        uint32
	GridN        uint32
	GGMLType     uint32
	_            uint32
}

// QuantFP4TCSpec matches struct QuantFP4TCSpec in kernels/gomlx/quant_fp4_tc.cu (80 bytes, 8-byte aligned).
type QuantFP4TCSpec struct {
	M            uint64
	K            uint64
	N            uint64
	WSNumColBlks uint64
	WSMode       uint32 // 0=per-tensor, 1=per-row, 2=per-block
	WSBlkShift   uint32 // log2(block_size / 16) when WSMode == 2
	WSDT         uint32
	OutDT        uint32
	BiasDT       uint32
	HasBias      uint32
	ActType      uint32
	GridM        uint32
	GridN        uint32
	SplitK       uint32
	_            uint32
	_            uint32
}

// QuantLinear4BitM1Spec matches struct QuantLinear4BitM1Spec in kernels/gomlx/quant.cu (80 bytes, 8-byte aligned).
type QuantLinear4BitM1Spec struct {
	K            uint64
	N            uint64
	WSNumColBlks uint64
	WZNumColBlks uint64
	WSBlkShift   uint32
	WZBlkShift   uint32
	WSMode       uint32 // 0=per-tensor, 1=per-row, 2=per-block
	WZMode       uint32 // 0=none, 1=scalar, 2=per-row, 3=per-block
	IsSigned     uint32 // 1=Int4, 0=Uint4
	WSDT         uint32
	WZDT         uint32
	OutDT        uint32
	BiasDT       uint32
	HasBias      uint32
	ActType      uint32
	_            uint32
}

// QuantLinear4BitM1MultiSpec matches struct QuantLinear4BitM1MultiSpec in kernels/gomlx/quant.cu (304 bytes, 8-byte aligned).
type QuantLinear4BitM1MultiSpec struct {
	WPtrs        [4]uint64
	WSPtrs       [4]uint64
	WZPtrs       [4]uint64
	BiasPtrs     [4]uint64
	OutPtrs      [4]uint64
	Offsets      [4]uint64
	Dims         [4]uint64
	K            uint64
	TotalOut     uint64
	WSNumColBlks uint64
	WZNumColBlks uint64
	Count        uint32
	WSBlkShift   uint32
	WZBlkShift   uint32
	WSMode       uint32
	WZMode       uint32
	IsSigned     uint32
	WSDT         uint32
	WZDT         uint32
	OutDT        uint32
	BiasDT       uint32
	HasBias      uint32
	ActType      uint32
}

// QuantMMQLinearSpec matches struct QuantMMQLinearSpec in kernels/gomlx/quant_mmq.cu (120 bytes, 8-byte aligned).
type QuantMMQLinearSpec struct {
	M            uint64
	K            uint64
	N            uint64
	WSRowBlk     uint64
	WSColBlk     uint64
	WSNumColBlks uint64
	WZRowBlk     uint64
	WZColBlk     uint64
	WZNumColBlks uint64
	WeightLayout uint32
	WDT          uint32
	WSDT         uint32
	WZDT         uint32
	HasWZP       uint32
	OutDT        uint32
	BiasDT       uint32
	HasBias      uint32
	ActType      uint32
	GridM        uint32
	GridN        uint32
	_            uint32
}

// QuantDTypeCode maps compute dtypes to the QDT_* constants in kernels/gomlx/quant.cu.
func QuantDTypeCode(dt dtypes.DType) (uint32, bool) {
	switch dt {
	case dtypes.Float32:
		return 0, true
	case dtypes.Float16:
		return 1, true
	case dtypes.BFloat16:
		return 2, true
	case dtypes.Int8:
		return 3, true
	case dtypes.Uint8:
		return 4, true
	case dtypes.Int16:
		return 5, true
	case dtypes.Uint16:
		return 6, true
	case dtypes.Int32:
		return 7, true
	case dtypes.Uint32:
		return 8, true
	case dtypes.Int64:
		return 9, true
	case dtypes.Uint64:
		return 10, true
	case dtypes.Int4:
		return 11, true
	case dtypes.Uint4:
		return 12, true
	case dtypes.Int2:
		return 13, true
	case dtypes.Uint2:
		return 14, true
	default:
		return 0, false
	}
}

// QuantGatherSpec matches struct QuantGatherSpec in kernels/gomlx/quant.cu (104 bytes, 8-byte aligned).
type QuantGatherSpec struct {
	NumRowsOut      uint64
	VocabSize       uint64
	K               uint64
	ScaleRowBlk     uint64
	ScaleColBlk     uint64
	ScaleNumColBlks uint64
	ZPRowBlk        uint64
	ZPColBlk        uint64
	ZPNumColBlks    uint64
	Scheme          uint32
	XDT             uint32
	IdxDT           uint32
	ScaleDT         uint32
	ZPDT            uint32
	OutDT           uint32
	HasZP           uint32
	_               uint32
}

// QuantDenseSpec matches struct QuantDenseSpec in kernels/gomlx/quant.cu (264 bytes, 8-byte aligned).
type QuantDenseSpec struct {
	M            uint64
	K            uint64
	N            uint64
	WSRowBlk     uint64
	WSColBlk     uint64
	WSNumColBlks uint64
	WZRowBlk     uint64
	WZColBlk     uint64
	WZNumColBlks uint64
	XSColBlk     uint64
	XSNumColBlks uint64
	XZColBlk     uint64
	XZNumColBlks uint64
	OSColBlk     uint64
	OSNumColBlks uint64
	OZColBlk     uint64
	OZNumColBlks uint64
	WBytesPerRow uint64
	XBytesPerRow uint64
	Scheme       uint32
	GGMLWType    uint32
	GGMLXType    uint32
	VPB          uint32
	BPBW         uint32
	BPBX         uint32
	WeightLayout uint32
	XDT          uint32
	WDT          uint32
	WSDT         uint32
	WZDT         uint32
	XSDT         uint32
	XZDT         uint32
	BiasDT       uint32
	OSDT         uint32
	OZDT         uint32
	OutDT        uint32
	ActType      uint32
	HasWZP       uint32
	XSKind       uint32
	XZKind       uint32
	HasBias      uint32
	BiasIsI32    uint32
	HasOutQuant  uint32
	OSKind       uint32
	OZKind       uint32
	_            uint32
}
