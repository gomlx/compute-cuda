// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/passes"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapeinference"
	"github.com/pkg/errors"
)

type dotGeneralParams struct {
	lhsContractingAxes []int
	lhsBatchAxes       []int
	rhsContractingAxes []int
	rhsBatchAxes       []int
	config             compute.DotGeneralConfig
}

// DotGeneralAxes implements passes.DotGeneralAxesInfo.
func (p dotGeneralParams) DotGeneralAxes() (lhsContract, lhsBatch, rhsContract, rhsBatch []int, accDT, outDT dtypes.DType) {
	return p.lhsContractingAxes, p.lhsBatchAxes, p.rhsContractingAxes, p.rhsBatchAxes, p.config.AccumulatorDType, p.config.OutputDType
}

// DenseEquivalentLayout reports whether this DotGeneral contraction is equivalent to
// FusedDense(lhs, rhs, nil, DenseConfig{WeightLayout: layout}).
func (p dotGeneralParams) DenseEquivalentLayout(lhsRank, rhsRank int, lhsDT, rhsDT, outDT dtypes.DType) (compute.DenseLayout, bool) {
	if lhsDT != rhsDT || lhsDT != outDT || !passes.IsFusedFloatDType(outDT) {
		return 0, false
	}
	if p.config.AccumulatorDType != dtypes.InvalidDType && p.config.AccumulatorDType != outDT &&
		!((outDT == dtypes.Float16 || outDT == dtypes.BFloat16) && p.config.AccumulatorDType == dtypes.Float32) {
		return 0, false
	}
	if p.config.OutputDType != dtypes.InvalidDType && p.config.OutputDType != outDT {
		return 0, false
	}
	if len(p.lhsBatchAxes) != 0 || len(p.rhsBatchAxes) != 0 ||
		len(p.lhsContractingAxes) != 1 || len(p.rhsContractingAxes) != 1 ||
		lhsRank < 2 || rhsRank != 2 {
		return 0, false
	}
	if p.lhsContractingAxes[0] != lhsRank-1 {
		return 0, false
	}
	switch p.rhsContractingAxes[0] {
	case 0:
		return compute.DenseLayoutInputOutputs, true
	case 1:
		return compute.DenseLayoutOutputsInput, true
	default:
		return 0, false
	}
}

// DotGeneral records a generalized tensor contraction (batched matrix multiplication / einsum).
func (f *Function) DotGeneral(
	lhs compute.Value,
	lhsContractingAxes, lhsBatchAxes []int,
	rhs compute.Value,
	rhsContractingAxes, rhsBatchAxes []int,
	config compute.DotGeneralConfig,
) (compute.Value, error) {
	if err := f.checkWritable("DotGeneral"); err != nil {
		return nil, err
	}
	lhsNode, err := f.unwrapNode(lhs, "DotGeneral(lhs)")
	if err != nil {
		return nil, err
	}
	rhsNode, err := f.unwrapNode(rhs, "DotGeneral(rhs)")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.DotGeneral(
		lhsNode.shape, lhsContractingAxes, lhsBatchAxes,
		rhsNode.shape, rhsContractingAxes, rhsBatchAxes,
		config,
	)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: DotGeneral(%s, %s)", BackendName, lhsNode.shape, rhsNode.shape)
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeDotGeneral,
		shape:  outShape,
		inputs: []*irNode{lhsNode, rhsNode},
		data: dotGeneralParams{
			lhsContractingAxes: slices.Clone(lhsContractingAxes),
			lhsBatchAxes:       slices.Clone(lhsBatchAxes),
			rhsContractingAxes: slices.Clone(rhsContractingAxes),
			rhsBatchAxes:       slices.Clone(rhsBatchAxes),
			config:             config,
		},
	}), nil
}
