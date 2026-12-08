// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ptx

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

// TernaryBroadcastSpec matches struct TernaryBroadcastSpec in kernels/gomlx/common.cuh (520 bytes).
type TernaryBroadcastSpec struct {
	Dims [MaxBroadcastRank]uint64
	S0   [MaxBroadcastRank]uint64
	S1   [MaxBroadcastRank]uint64
	S2   [MaxBroadcastRank]uint64
	Rank uint32
	_    uint32
}

// BuildTernaryBroadcastSpec constructs a collapsed 3-operand broadcast spec for Where / Clamp.
// Drops size-1 axes and merges adjacent contiguous/repeated axes before checking MaxBroadcastRank.
// Returns needsBcast=false if all three inputs already match out's dimensions.
func BuildTernaryBroadcastSpec(s0, s1, s2, out shapes.Shape) (TernaryBroadcastSpec, bool, error) {
	var spec TernaryBroadcastSpec
	if s0.EqualDimensions(out) && s1.EqualDimensions(out) && s2.EqualDimensions(out) {
		return spec, false, nil
	}
	rank := out.Rank()

	var b0, b1, b2 [MaxBroadcastRank]uint64
	var st0, st1, st2 []uint64
	if rank <= MaxBroadcastRank {
		st0, st1, st2 = b0[:rank], b1[:rank], b2[:rank]
	} else {
		st0 = make([]uint64, rank)
		st1 = make([]uint64, rank)
		st2 = make([]uint64, rank)
	}

	fill := func(s shapes.Shape, dst []uint64) {
		sRank := s.Rank()
		if sRank == 0 {
			return
		}
		offset := rank - sRank
		stride := uint64(1)
		for i := sRank - 1; i >= 0; i-- {
			if s.Dimensions[i] == 1 {
				dst[offset+i] = 0
			} else {
				dst[offset+i] = stride
			}
			stride *= uint64(s.Dimensions[i])
		}
	}
	fill(s0, st0)
	fill(s1, st1)
	fill(s2, st2)

	cRank := 0
	for i := range rank {
		dim := uint64(out.Dimensions[i])
		if dim <= 1 {
			continue
		}
		v0, v1, v2 := st0[i], st1[i], st2[i]
		if cRank > 0 && spec.S0[cRank-1] == dim*v0 && spec.S1[cRank-1] == dim*v1 && spec.S2[cRank-1] == dim*v2 {
			spec.Dims[cRank-1] *= dim
			spec.S0[cRank-1] = v0
			spec.S1[cRank-1] = v1
			spec.S2[cRank-1] = v2
		} else {
			if cRank >= MaxBroadcastRank {
				return TernaryBroadcastSpec{}, false, errors.Errorf("ternary broadcast rank %d (collapsed >%d) exceeds max %d", rank, MaxBroadcastRank, MaxBroadcastRank)
			}
			spec.Dims[cRank] = dim
			spec.S0[cRank] = v0
			spec.S1[cRank] = v1
			spec.S2[cRank] = v2
			cRank++
		}
	}
	spec.Rank = uint32(cRank)
	return spec, true, nil
}

// UnaryOpCode maps compute.OpType to kernels/gomlx/unary.cu enum UnaryOp.
func UnaryOpCode(op compute.OpType) (uint32, bool) {
	switch op {
	case compute.OpTypeNeg:
		return 0, true
	case compute.OpTypeAbs:
		return 1, true
	case compute.OpTypeSign:
		return 2, true
	case compute.OpTypeExp:
		return 3, true
	case compute.OpTypeExpm1:
		return 4, true
	case compute.OpTypeLog:
		return 5, true
	case compute.OpTypeLog1p:
		return 6, true
	case compute.OpTypeCeil:
		return 7, true
	case compute.OpTypeFloor:
		return 8, true
	case compute.OpTypeRound:
		return 9, true
	case compute.OpTypeSqrt:
		return 10, true
	case compute.OpTypeRsqrt:
		return 11, true
	case compute.OpTypeCos:
		return 12, true
	case compute.OpTypeSin:
		return 13, true
	case compute.OpTypeTanh:
		return 14, true
	case compute.OpTypeLogistic:
		return 15, true
	case compute.OpTypeErf:
		return 16, true
	case compute.OpTypeBitwiseNot:
		return 17, true
	case compute.OpTypeBitCount:
		return 18, true
	case compute.OpTypeClz:
		return 19, true
	case compute.OpTypeLogicalNot:
		return 20, true
	case compute.OpTypeConj:
		return 21, true
	default:
		return 0, false
	}
}

// PredOpCode maps float predicate ops to kernels/gomlx/unary.cu enum PredOp.
func PredOpCode(op compute.OpType) (uint32, bool) {
	switch op {
	case compute.OpTypeIsFinite:
		return 0, true
	case compute.OpTypeIsNaN:
		return 1, true
	default:
		return 0, false
	}
}

// BinaryOpCode maps compute.OpType to kernels/gomlx/binary.cu enum BinaryOp.
func BinaryOpCode(op compute.OpType) (uint32, bool) {
	switch op {
	case compute.OpTypeAdd:
		return 0, true
	case compute.OpTypeSub:
		return 1, true
	case compute.OpTypeMul:
		return 2, true
	case compute.OpTypeDiv:
		return 3, true
	case compute.OpTypeRem:
		return 4, true
	case compute.OpTypePow:
		return 5, true
	case compute.OpTypeMax:
		return 6, true
	case compute.OpTypeMin:
		return 7, true
	case compute.OpTypeAtan2:
		return 8, true
	case compute.OpTypeBitwiseAnd:
		return 9, true
	case compute.OpTypeBitwiseOr:
		return 10, true
	case compute.OpTypeBitwiseXor:
		return 11, true
	case compute.OpTypeShiftLeft:
		return 12, true
	case compute.OpTypeShiftRightArithmetic:
		return 13, true
	case compute.OpTypeShiftRightLogical:
		return 14, true
	case compute.OpTypeLogicalAnd:
		return 15, true
	case compute.OpTypeLogicalOr:
		return 16, true
	case compute.OpTypeLogicalXor:
		return 17, true
	default:
		return 0, false
	}
}

// CmpOpCode maps comparison ops to kernels/gomlx/binary.cu enum CmpOp.
func CmpOpCode(op compute.OpType) (uint32, bool) {
	switch op {
	case compute.OpTypeEqual:
		return 0, true
	case compute.OpTypeNotEqual:
		return 1, true
	case compute.OpTypeGreaterThan:
		return 2, true
	case compute.OpTypeGreaterOrEqual:
		return 3, true
	case compute.OpTypeLessThan:
		return 4, true
	case compute.OpTypeLessOrEqual:
		return 5, true
	case compute.OpTypeEqualTotalOrder:
		return 6, true
	case compute.OpTypeNotEqualTotalOrder:
		return 7, true
	case compute.OpTypeGreaterThanTotalOrder:
		return 8, true
	case compute.OpTypeGreaterOrEqualTotalOrder:
		return 9, true
	case compute.OpTypeLessThanTotalOrder:
		return 10, true
	case compute.OpTypeLessOrEqualTotalOrder:
		return 11, true
	default:
		return 0, false
	}
}

// DTypeCode maps dtypes.DType to kernels/gomlx/convert.cu enum DTypeCode.
func DTypeCode(dt dtypes.DType) (uint32, bool) {
	switch dt {
	case dtypes.Bool:
		return 0, true
	case dtypes.Int8:
		return 1, true
	case dtypes.Int16:
		return 2, true
	case dtypes.Int32:
		return 3, true
	case dtypes.Int64:
		return 4, true
	case dtypes.Uint8:
		return 5, true
	case dtypes.Uint16:
		return 6, true
	case dtypes.Uint32:
		return 7, true
	case dtypes.Uint64:
		return 8, true
	case dtypes.Float16:
		return 9, true
	case dtypes.BFloat16:
		return 10, true
	case dtypes.Float32:
		return 11, true
	case dtypes.Float64:
		return 12, true
	case dtypes.Complex64:
		return 13, true
	case dtypes.Complex128:
		return 14, true
	default:
		return 0, false
	}
}
