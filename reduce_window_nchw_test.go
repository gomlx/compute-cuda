// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func reduceWindow2DNCHWReference(
	in []float64,
	B, C, iH, iW, oH, oW, wH, wW, sH, sW, pH, pW, dH, dW int,
	op compute.ReduceOpType,
) []float64 {
	out := make([]float64, B*C*oH*oW)
	for bc := range B * C {
		inBase := bc * iH * iW
		outBase := bc * oH * oW
		for oh := range oH {
			for ow := range oW {
				var acc float64
				switch op {
				case compute.ReduceOpSum:
					acc = 0
				case compute.ReduceOpProduct:
					acc = 1
				case compute.ReduceOpMax:
					acc = math.Inf(-1)
				case compute.ReduceOpMin:
					acc = math.Inf(1)
				}
				for kh := range wH {
					ih := oh*sH + kh*dH - pH
					if ih < 0 || ih >= iH {
						continue
					}
					for kw := range wW {
						iw := ow*sW + kw*dW - pW
						if iw < 0 || iw >= iW {
							continue
						}
						v := in[inBase+ih*iW+iw]
						switch op {
						case compute.ReduceOpSum:
							acc += v
						case compute.ReduceOpProduct:
							acc *= v
						case compute.ReduceOpMax:
							if math.IsNaN(acc) || math.IsNaN(v) {
								acc = math.NaN()
							} else if v > acc {
								acc = v
							}
						case compute.ReduceOpMin:
							if math.IsNaN(acc) || math.IsNaN(v) {
								acc = math.NaN()
							} else if v < acc {
								acc = v
							}
						}
					}
				}
				out[outBase+oh*oW+ow] = acc
			}
		}
	}
	return out
}

func TestReduceWindow2DNCHWFastPaths(t *testing.T) {
	b, err := New("")
	if err != nil {
		t.Skipf("skipping CUDA test: %v", err)
	}
	defer b.Finalize()

	type tc struct {
		name           string
		dt             dtypes.DType
		op             compute.ReduceOpType
		B, C, iH, iW   int
		wH, wW         int
		sH, sW         int
		pHLow, pHHigh  int
		pWLow, pWHigh  int
		dH, dW         int
		injectNaN      bool
	}
	cases := []tc{
		{"Max_2x2_S1_AsymPad_F32", dtypes.Float32, compute.ReduceOpMax, 2, 8, 28, 28, 2, 2, 1, 1, 0, 1, 0, 1, 1, 1, false},
		{"Max_3x3_S2_Pad1_F32", dtypes.Float32, compute.ReduceOpMax, 2, 8, 32, 32, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, true},
		{"Max_5x5_S1_Pad2_F16", dtypes.Float16, compute.ReduceOpMax, 2, 8, 20, 20, 5, 5, 1, 1, 2, 2, 2, 2, 1, 1, false},
		{"Sum_2x2_S2_BF16", dtypes.BFloat16, compute.ReduceOpSum, 2, 6, 16, 16, 2, 2, 2, 2, 0, 0, 0, 0, 1, 1, false},
		{"Min_3x3_Dil2_F64", dtypes.Float64, compute.ReduceOpMin, 1, 4, 14, 14, 3, 3, 1, 1, 2, 2, 2, 2, 2, 2, true},
		{"Prod_2x2_S2_F32", dtypes.Float32, compute.ReduceOpProduct, 2, 4, 8, 8, 2, 2, 2, 2, 0, 0, 0, 0, 1, 1, false},
		// Global / large-window warp-collaborative paths
		{"GlobalSum_7x7_F32", dtypes.Float32, compute.ReduceOpSum, 4, 32, 7, 7, 7, 7, 7, 7, 0, 0, 0, 0, 1, 1, false},
		{"GlobalMax_14x14_F16", dtypes.Float16, compute.ReduceOpMax, 2, 16, 14, 14, 14, 14, 14, 14, 0, 0, 0, 0, 1, 1, false},
		{"GlobalSum_28x28_F64", dtypes.Float64, compute.ReduceOpSum, 2, 8, 28, 28, 28, 28, 28, 28, 0, 0, 0, 0, 1, 1, false},
		{"LargeWin2x2Out_Max_NaN_F32", dtypes.Float32, compute.ReduceOpMax, 2, 8, 16, 16, 8, 8, 8, 8, 0, 0, 0, 0, 1, 1, true},
		{"GlobalMin_9x9_BF16", dtypes.BFloat16, compute.ReduceOpMin, 2, 8, 9, 9, 9, 9, 9, 9, 0, 0, 0, 0, 1, 1, false},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			effWH := (c.wH-1)*c.dH + 1
			effWW := (c.wW-1)*c.dW + 1
			oH := (c.iH+c.pHLow+c.pHHigh-effWH)/c.sH + 1
			oW := (c.iW+c.pWLow+c.pWHigh-effWW)/c.sW + 1

			inShape := shapes.Make(c.dt, c.B, c.C, c.iH, c.iW)
			inF64 := make([]float64, inShape.Size())
			for i := range inF64 {
				inF64[i] = float64((i%29)-14) * 0.125
			}
			if c.injectNaN && len(inF64) > 5 {
				inF64[5] = math.NaN()
			}
			want := reduceWindow2DNCHWReference(inF64, c.B, c.C, c.iH, c.iW, oH, oW,
				c.wH, c.wW, c.sH, c.sW, c.pHLow, c.pWLow, c.dH, c.dW, c.op)

			builder := b.Builder(c.name)
			fn := builder.Main()
			xVal, err := fn.Parameter("x", inShape, nil)
			if err != nil {
				t.Fatalf("Parameter: %+v", err)
			}
			outVal, err := fn.ReduceWindow(
				xVal, c.op,
				[]int{1, 1, c.wH, c.wW},
				[]int{1, 1, c.sH, c.sW},
				nil,
				[]int{1, 1, c.dH, c.dW},
				[][2]int{{0, 0}, {0, 0}, {c.pHLow, c.pHHigh}, {c.pWLow, c.pWHigh}},
			)
			if err != nil {
				t.Fatalf("ReduceWindow: %+v", err)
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

				tol := 1e-4
				switch c.dt {
				case dtypes.Float64:
					tol = 1e-11
				case dtypes.Float16:
					tol = 2e-2
				case dtypes.BFloat16:
					tol = 2e-1
				}
				for i := range want {
					if math.IsNaN(want[i]) {
						if !math.IsNaN(got[i]) {
							t.Fatalf("run %d idx %d: got %v, want NaN", run, i, got[i])
						}
						continue
					}
					if diff := math.Abs(got[i] - want[i]); diff > tol {
						t.Fatalf("run %d idx %d: got %v, want %v (diff=%v > tol=%v)", run, i, got[i], want[i], diff, tol)
					}
				}
			}
		})
	}
}
