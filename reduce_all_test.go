// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func TestReduceAllMultiBlockFastPaths(t *testing.T) {
	b, err := New("")
	if err != nil {
		t.Skipf("skipping CUDA test: %v", err)
	}
	defer b.Finalize()

	type tc struct {
		name      string
		dt        dtypes.DType
		op        compute.OpType
		n         int
		injectNaN bool
	}
	cases := []tc{
		{"Max_F32_Large", dtypes.Float32, compute.OpTypeReduceMax, 1<<18 + 3, false},
		{"Min_F32_Large", dtypes.Float32, compute.OpTypeReduceMin, 1<<18 + 5, false},
		{"Max_F32_NaN", dtypes.Float32, compute.OpTypeReduceMax, 8195, true},
		{"Min_F32_NaN", dtypes.Float32, compute.OpTypeReduceMin, 8197, true},
		{"Prod_F32", dtypes.Float32, compute.OpTypeReduceProduct, 4099, false},
		{"Max_F64", dtypes.Float64, compute.OpTypeReduceMax, 16387, false},
		{"Min_F64_NaN", dtypes.Float64, compute.OpTypeReduceMin, 4101, true},
		{"Sum_F64", dtypes.Float64, compute.OpTypeReduceSum, 16385, false},
		{"Max_F16", dtypes.Float16, compute.OpTypeReduceMax, 32775, false},
		{"Min_F16", dtypes.Float16, compute.OpTypeReduceMin, 32773, false},
		{"Sum_F16", dtypes.Float16, compute.OpTypeReduceSum, 4099, false},
		{"Max_BF16", dtypes.BFloat16, compute.OpTypeReduceMax, 32771, false},
		{"Min_BF16", dtypes.BFloat16, compute.OpTypeReduceMin, 32777, false},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			inShape := shapes.Make(c.dt, c.n)
			inF64 := make([]float64, c.n)
			for i := range c.n {
				if c.op == compute.OpTypeReduceProduct {
					inF64[i] = 1.0
					if i%997 == 0 {
						inF64[i] = -1.0
					}
				} else if c.op == compute.OpTypeReduceSum {
					inF64[i] = float64((i%7)-3) * 0.125
				} else {
					inF64[i] = float64((i%1009)-504) * 0.125
				}
			}
			// Put distinctive extreme values in the tail to ensure tail loop is tested.
			if c.op == compute.OpTypeReduceMax {
				inF64[c.n-1] = 123.5
			} else if c.op == compute.OpTypeReduceMin {
				inF64[c.n-1] = -123.5
			}
			if c.injectNaN {
				inF64[c.n/2+17] = math.NaN()
			}

			var want float64
			switch c.op {
			case compute.OpTypeReduceMax:
				want = math.Inf(-1)
				for _, v := range inF64 {
					if math.IsNaN(want) || math.IsNaN(v) {
						want = math.NaN()
					} else if v > want {
						want = v
					}
				}
			case compute.OpTypeReduceMin:
				want = math.Inf(1)
				for _, v := range inF64 {
					if math.IsNaN(want) || math.IsNaN(v) {
						want = math.NaN()
					} else if v < want {
						want = v
					}
				}
			case compute.OpTypeReduceSum:
				for _, v := range inF64 {
					want += v
				}
			case compute.OpTypeReduceProduct:
				want = 1.0
				for _, v := range inF64 {
					want *= v
				}
			}

			builder := b.Builder(c.name)
			fn := builder.Main()
			xVal, err := fn.Parameter("x", inShape, nil)
			if err != nil {
				t.Fatalf("Parameter: %+v", err)
			}
			var outVal compute.Value
			switch c.op {
			case compute.OpTypeReduceMax:
				outVal, err = fn.ReduceMax(xVal, 0)
			case compute.OpTypeReduceMin:
				outVal, err = fn.ReduceMin(xVal, 0)
			case compute.OpTypeReduceSum:
				outVal, err = fn.ReduceSum(xVal, 0)
			case compute.OpTypeReduceProduct:
				outVal, err = fn.ReduceProduct(xVal, 0)
			}
			if err != nil {
				t.Fatalf("Reduce: %+v", err)
			}
			if err := fn.Return([]compute.Value{outVal}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			exec, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			inBuf, err := b.BufferFromFlatData(0, conv1dMakeTypedFlat(c.dt, inF64), inShape)
			if err != nil {
				t.Fatalf("BufferFromFlatData: %+v", err)
			}
			defer inBuf.Finalize()

			for run := range 2 {
				outs, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
				if err != nil {
					t.Fatalf("run %d Execute: %+v", run, err)
				}
				got := conv1dReadFloat64(t, outs[0])
				outs[0].Finalize()
				if math.IsNaN(want) {
					if !math.IsNaN(got[0]) {
						t.Fatalf("run %d: got %v, want NaN", run, got[0])
					}
					continue
				}
				tol := 1e-3
				switch c.dt {
				case dtypes.Float64:
					tol = 1e-10
				case dtypes.Float16:
					tol = 1e-1
				case dtypes.BFloat16:
					tol = 1.0
				}
				if diff := math.Abs(got[0] - want); diff > tol {
					t.Fatalf("run %d: got %v, want %v (diff=%v > tol=%v)", run, got[0], want, diff, tol)
				}
			}
		})
	}
}
