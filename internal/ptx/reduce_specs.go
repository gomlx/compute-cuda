// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ptx

// ReduceOp matches enum ReduceOp in kernels/gomlx/reduce.cu.
const (
	ReduceOpSum    uint32 = 0
	ReduceOpProd   uint32 = 1
	ReduceOpMax    uint32 = 2
	ReduceOpMin    uint32 = 3
	ReduceOpBitAnd uint32 = 4
	ReduceOpBitOr  uint32 = 5
	ReduceOpBitXor uint32 = 6
	ReduceOpLogAnd uint32 = 7
	ReduceOpLogOr  uint32 = 8
	ReduceOpLogXor uint32 = 9
)

// ScanOp matches scan_op in kernels/gomlx/reduce.cu.
const (
	ScanOpCumSum uint32 = 0
	ScanOpCumMax uint32 = 1
)

// ReduceSpec matches struct ReduceSpec in kernels/gomlx/reduce.cu.
type ReduceSpec struct {
	OutDims      [MaxBroadcastRank]uint64
	OutInStrides [MaxBroadcastRank]uint64
	RedDims      [MaxBroadcastRank]uint64
	RedInStrides [MaxBroadcastRank]uint64
	RedSize      uint64
	OutRank      uint32
	RedRank      uint32
}
