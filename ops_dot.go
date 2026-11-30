// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"slices"

	"github.com/gomlx/compute"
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
