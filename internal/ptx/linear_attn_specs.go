// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ptx

import "github.com/gomlx/compute/dtypes"

// LinearAttnSpec matches struct LinearAttnSpec in kernels/gomlx/linear_attn.cu (104 bytes, 8-byte aligned).
type LinearAttnSpec struct {
	B                uint64
	S                uint64
	NumKHeads        uint64
	NumVHeads        uint64
	HeadKDim         uint64
	HeadVDim         uint64
	QueryScaleF32    float32
	IsBSHD           uint32
	QKVDType         uint32
	GDType           uint32
	BetaDType        uint32
	StateDType       uint32
	DecayMode        uint32 // 0=none, 1=scalar, 2=channel
	HasBeta          uint32
	HasInitState     uint32
	UseQKL2Norm      uint32
	TiledKVHeads     uint32
	ReturnFinalState uint32
	QueryScaleF64    float64
}

// LinearAttnDTypeCode maps floating-point dtypes to LA_DT_* constants in kernels/gomlx/linear_attn.cu.
func LinearAttnDTypeCode(dt dtypes.DType) (uint32, bool) {
	switch dt {
	case dtypes.Float32:
		return 0, true
	case dtypes.Float64:
		return 1, true
	case dtypes.Float16:
		return 2, true
	case dtypes.BFloat16:
		return 3, true
	default:
		return 0, false
	}
}
