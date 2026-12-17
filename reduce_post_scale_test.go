// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func TestFuseReducePostScale(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,notf32,graph=true")
	defer b.Finalize()

	// 1. ReduceWindow(Sum) * scale and / divisor across NHWC/NCHW spatial & global, F32/F64/F16/BF16.
	rwCases := []struct {
		name   string
		dt     dtypes.DType
		nhwc   bool
		global bool
		useDiv bool
		B, H, W, C int
	}{
		{"nhwc_global_mul_f32", dtypes.Float32, true, true, false, 4, 8, 8, 16},
		{"nhwc_global_div_f16", dtypes.Float16, true, true, true, 2, 8, 8, 16},
		{"nhwc_global_mul_bf16", dtypes.BFloat16, true, true, false, 2, 8, 8, 16},
		{"nhwc_global_div_f64", dtypes.Float64, true, true, true, 2, 6, 6, 4},
		{"nhwc_spatial_mul_f32", dtypes.Float32, true, false, false, 2, 6, 6, 8},
		{"nchw_global_div_f32", dtypes.Float32, false, true, true, 2, 8, 8, 6},
		{"nchw_spatial_mul_f16", dtypes.Float16, false, false, false, 2, 6, 6, 4},
	}

	for _, tc := range rwCases {
		t.Run("rw/"+tc.name, func(t *testing.T) {
			var inDims []int
			var winDims, strides []int
			if tc.nhwc {
				inDims = []int{tc.B, tc.H, tc.W, tc.C}
				if tc.global {
					winDims = []int{1, tc.H, tc.W, 1}
					strides = []int{1, tc.H, tc.W, 1}
				} else {
					winDims = []int{1, 2, 2, 1}
					strides = []int{1, 2, 2, 1}
				}
			} else {
				inDims = []int{tc.B, tc.C, tc.H, tc.W}
				if tc.global {
					winDims = []int{1, 1, tc.H, tc.W}
					strides = []int{1, 1, tc.H, tc.W}
				} else {
					winDims = []int{1, 1, 2, 2}
					strides = []int{1, 1, 2, 2}
				}
			}
			inShape := shapes.Make(tc.dt, inDims...)
			inVals := make([]float64, inShape.Size())
			for i := range inVals {
				inVals[i] = float64((i*7+3)%17-8) * 0.1
			}
			divisor := float64(winDims[1] * winDims[2])
			if !tc.nhwc {
				divisor = float64(winDims[2] * winDims[3])
			}

			build := func(fuse bool) ([]float64, *Executable) {
				bldr := b.Builder(fmt.Sprintf("rwps_%s_%v", tc.name, fuse))
				fn := bldr.Main()
				px, _ := fn.Parameter("x", inShape, nil)
				rw, err := fn.ReduceWindow(px, compute.ReduceOpSum, winDims, strides, nil, nil, nil)
				if err != nil {
					t.Fatalf("ReduceWindow: %+v", err)
				}
				var out compute.Value
				if tc.useDiv {
					sc, _ := fn.Constant(denseFloat64sToTypedFlat(tc.dt, []float64{divisor}))
					out, err = fn.Div(rw, sc)
				} else {
					sc, _ := fn.Constant(denseFloat64sToTypedFlat(tc.dt, []float64{1.0 / divisor}))
					out, err = fn.Mul(rw, sc)
				}
				if err != nil {
					t.Fatalf("scale op: %+v", err)
				}
				if fuse {
					_ = fn.Return([]compute.Value{out}, nil)
				} else {
					_ = fn.Return([]compute.Value{out, rw}, nil)
				}
				execIface, err := bldr.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				exec := execIface.(*Executable)
				bx := mmqBufFromFloat64s(t, b, tc.dt, inVals, inDims...)
				defer bx.Finalize()
				// Execute twice to verify CUDA Graph capture + replay.
				outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
				if err != nil {
					t.Fatalf("Execute 1: %+v", err)
				}
				for _, o := range outs {
					o.Finalize()
				}
				outs, err = exec.Execute([]compute.Buffer{bx}, nil, 0)
				if err != nil {
					t.Fatalf("Execute 2: %+v", err)
				}
				defer func() {
					for _, o := range outs {
						o.Finalize()
					}
				}()
				return bufferToFloat64s(t, outs[0]), exec
			}

			got, execFused := build(true)
			defer execFused.Finalize()
			for i, n := range execFused.mainFn.nodes {
				if !execFused.mainFn.live[i] {
					continue
				}
				if n.opType == compute.OpTypeMul || n.opType == compute.OpTypeDiv {
					t.Errorf("expected %s to fuse into ReduceWindow, still live at node %d", n.opType, i)
				}
			}
			ref, execRef := build(false)
			defer execRef.Finalize()

			tol := 1e-5
			if tc.dt == dtypes.Float16 {
				tol = 2e-3
			} else if tc.dt == dtypes.BFloat16 {
				tol = 2e-2
			}
			maxDiff := 0.0
			for i := range ref {
				if d := math.Abs(got[i] - ref[i]); d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > tol {
				t.Errorf("%s: maxDiff=%g > tol=%g", tc.name, maxDiff, tol)
			}
		})
	}

	// 2. Middle-axis [B, H, W, C] ReduceSum / ConvertDType(Int64) (including B=1 & dynamic batch).
	for _, tc := range []struct {
		name     string
		dt       dtypes.DType
		B        int
		dynBatch bool
	}{
		{"b4_f32_i64div", dtypes.Float32, 4, false},
		{"b1_f32_i64div", dtypes.Float32, 1, false},
		{"dyn_b4_f32_i64div", dtypes.Float32, 4, true},
		{"dyn_b1_f16_i64div", dtypes.Float16, 1, true},
		{"b2_bf16_i64div", dtypes.BFloat16, 2, false},
	} {
		t.Run("reducesum/"+tc.name, func(t *testing.T) {
			const H, W, C = 8, 8, 16
			inShape := shapes.Make(tc.dt, tc.B, H, W, C)
			paramShape := inShape
			if tc.dynBatch {
				paramShape = shapes.MakeDynamic(tc.dt, []int{shapes.DynamicDim, H, W, C}, []string{"batch", "", "", ""})
			}
			inVals := make([]float64, inShape.Size())
			for i := range inVals {
				inVals[i] = float64((i*11+5)%19-9) * 0.1
			}

			bldr := b.Builder("rsps_" + tc.name)
			fn := bldr.Main()
			px, _ := fn.Parameter("x", paramShape, nil)
			rs, err := fn.ReduceSum(px, 1, 2)
			if err != nil {
				t.Fatalf("ReduceSum: %+v", err)
			}
			cInt, _ := fn.Constant([]int64{H * W})
			cFlt, _ := fn.ConvertDType(cInt, tc.dt)
			out, err := fn.Div(rs, cFlt)
			if err != nil {
				t.Fatalf("Div: %+v", err)
			}
			_ = fn.Return([]compute.Value{out}, nil)

			execIface, err := bldr.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer execIface.Finalize()
			exec := execIface.(*Executable)
			for i, n := range exec.mainFn.nodes {
				if !exec.mainFn.live[i] {
					continue
				}
				if n.opType == compute.OpTypeDiv {
					t.Errorf("expected Div to fuse into ReduceSum, still live at node %d", i)
				}
			}

			bx := mmqBufFromFloat64s(t, b, tc.dt, inVals, tc.B, H, W, C)
			defer bx.Finalize()
			outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
			if err != nil {
				t.Fatalf("Execute 1: %+v", err)
			}
			outs[0].Finalize()
			outs, err = exec.Execute([]compute.Buffer{bx}, nil, 0)
			if err != nil {
				t.Fatalf("Execute 2: %+v", err)
			}
			defer outs[0].Finalize()
			got := bufferToFloat64s(t, outs[0])

			tol := 1e-4
			if tc.dt == dtypes.Float16 {
				tol = 3e-3
			} else if tc.dt == dtypes.BFloat16 {
				tol = 2e-2
			}
			maxDiff := 0.0
			for bi := range tc.B {
				for ci := range C {
					sum := 0.0
					for hi := range H {
						for wi := range W {
							sum += inVals[((bi*H+hi)*W+wi)*C+ci]
						}
					}
					want := sum / float64(H*W)
					if d := math.Abs(got[bi*C+ci] - want); d > maxDiff {
						maxDiff = d
					}
				}
			}
			if maxDiff > tol {
				t.Errorf("%s: maxDiff=%g > tol=%g", tc.name, maxDiff, tol)
			}
		})
	}
}

func TestElemVMOuterInnerBroadcast(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,notf32,graph=true")
	defer b.Finalize()

	for _, tc := range []struct {
		name     string
		dt       dtypes.DType
		B, H, W, C int
		dynBatch bool
	}{
		{"f32_vec4_static", dtypes.Float32, 3, 7, 7, 24, false},
		{"f32_vec4_dynamic", dtypes.Float32, 4, 8, 8, 24, true},
		{"f16_vec8_dynamic", dtypes.Float16, 2, 6, 6, 16, true},
		{"bf16_vec8_static", dtypes.BFloat16, 2, 5, 5, 16, false},
		{"f32_scalar_c5", dtypes.Float32, 2, 4, 4, 5, false},
		{"f64_vec2_static", dtypes.Float64, 2, 4, 4, 6, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			xVals := make([]float64, tc.B*tc.H*tc.W*tc.C)
			for i := range xVals {
				xVals[i] = float64((i*7+1)%15-7) * 0.1
			}
			gVals := make([]float64, tc.B*tc.C)
			for i := range gVals {
				gVals[i] = 0.2 + float64(i%9)*0.1
			}

			xShape := shapes.Make(tc.dt, tc.B, tc.H, tc.W, tc.C)
			gShape := shapes.Make(tc.dt, tc.B, 1, 1, tc.C)
			if tc.dynBatch {
				xShape = shapes.MakeDynamic(tc.dt, []int{shapes.DynamicDim, tc.H, tc.W, tc.C}, []string{"batch", "", "", ""})
				gShape = shapes.MakeDynamic(tc.dt, []int{shapes.DynamicDim, 1, 1, tc.C}, []string{"batch", "", "", ""})
			}

			bldr := b.Builder("outer_inner_" + tc.name)
			fn := bldr.Main()
			px, _ := fn.Parameter("x", xShape, nil)
			pg, _ := fn.Parameter("g", gShape, nil)
			// SE residual attention: x * gate[B, 1, 1, C] + x
			mul, err := fn.Mul(px, pg)
			if err != nil {
				t.Fatalf("Mul: %+v", err)
			}
			out, err := fn.Add(mul, px)
			if err != nil {
				t.Fatalf("Add: %+v", err)
			}
			_ = fn.Return([]compute.Value{out}, nil)

			execIface, err := bldr.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer execIface.Finalize()
			exec := execIface.(*Executable)
			if len(exec.mainFn.fusedElemVM) != 1 {
				t.Fatalf("expected 1 fused ElemVM cluster for [B,1,1,C]->[B,H,W,C] Mul+Add, got %d", len(exec.mainFn.fusedElemVM))
			}

			bx := mmqBufFromFloat64s(t, b, tc.dt, xVals, tc.B, tc.H, tc.W, tc.C)
			defer bx.Finalize()
			bg := mmqBufFromFloat64s(t, b, tc.dt, gVals, tc.B, 1, 1, tc.C)
			defer bg.Finalize()

			outs, err := exec.Execute([]compute.Buffer{bx, bg}, nil, 0)
			if err != nil {
				t.Fatalf("Execute 1: %+v", err)
			}
			outs[0].Finalize()
			outs, err = exec.Execute([]compute.Buffer{bx, bg}, nil, 0)
			if err != nil {
				t.Fatalf("Execute 2: %+v", err)
			}
			defer outs[0].Finalize()
			got := bufferToFloat64s(t, outs[0])

			tol := 1e-5
			if tc.dt == dtypes.Float16 {
				tol = 3e-3
			} else if tc.dt == dtypes.BFloat16 {
				tol = 2e-2
			}
			maxDiff := 0.0
			for bi := range tc.B {
				for hi := range tc.H {
					for wi := range tc.W {
						for ci := range tc.C {
							idx := ((bi*tc.H+hi)*tc.W+wi)*tc.C + ci
							want := xVals[idx]*gVals[bi*tc.C+ci] + xVals[idx]
							if d := math.Abs(got[idx] - want); d > maxDiff {
								maxDiff = d
							}
						}
					}
				}
			}
			if maxDiff > tol {
				t.Errorf("%s: maxDiff=%g > tol=%g", tc.name, maxDiff, tol)
			}
		})
	}
}
