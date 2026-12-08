// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend_test

import (
	"slices"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

type paramInput struct {
	name  string
	shape shapes.Shape
	data  any
}

func runGraphSingleOutput[T any](
	t *testing.T,
	b compute.Backend,
	name string,
	inputs []paramInput,
	build func(fn compute.Function, params []compute.Value) (compute.Value, error),
) []T {
	t.Helper()
	builder := b.Builder(name)
	fn := builder.Main()
	params := make([]compute.Value, len(inputs))
	for i, inp := range inputs {
		p, err := fn.Parameter(inp.name, inp.shape, nil)
		if err != nil {
			t.Fatalf("%s: Parameter(%s) failed: %+v", name, inp.name, err)
		}
		params[i] = p
	}
	out, err := build(fn, params)
	if err != nil {
		t.Fatalf("%s: build failed: %+v", name, err)
	}
	if err := fn.Return([]compute.Value{out}, nil); err != nil {
		t.Fatalf("%s: Return failed: %+v", name, err)
	}
	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("%s: Compile failed: %+v", name, err)
	}
	defer exec.Finalize()

	inBufs := make([]compute.Buffer, len(inputs))
	donate := make([]bool, len(inputs))
	for i, inp := range inputs {
		buf, err := b.BufferFromFlatData(0, inp.data, inp.shape)
		if err != nil {
			t.Fatalf("%s: BufferFromFlatData(%s) failed: %+v", name, inp.name, err)
		}
		inBufs[i] = buf
	}
	defer func() {
		for _, buf := range inBufs {
			_ = buf.Finalize()
		}
	}()

	outs, err := exec.Execute(inBufs, donate, 0)
	if err != nil {
		t.Fatalf("%s: Execute failed: %+v", name, err)
	}
	defer func() {
		for _, o := range outs {
			_ = o.Finalize()
		}
	}()
	outShape, err := outs[0].Shape()
	if err != nil {
		t.Fatalf("%s: outs[0].Shape failed: %+v", name, err)
	}
	got := make([]T, outShape.Size())
	if err := outs[0].ToFlatData(got); err != nil {
		t.Fatalf("%s: outs[0].ToFlatData failed: %+v", name, err)
	}
	return got
}

// TestHighRankOps verifies operations with rank > 8 (up to 16 uncollapsed, and >16 when
// collapsible or rank-independent) such as those emitted by SAM / ONNX mask generation models.
func TestHighRankOps(t *testing.T) {
	b := newBackendOrSkip(t, "")
	defer b.Finalize()

	t.Run("BroadcastInDim_Rank10_Uncollapsible", func(t *testing.T) {
		// Broadcast [2, 2, 2, 2, 2] into rank-10 [2, 2, 2, 2, 2, 2, 2, 2, 2, 2]
		// mapping onto alternating axes (0, 2, 4, 6, 8) so no two adjacent axes can merge.
		in := make([]float32, 32)
		for i := range in {
			in[i] = float32(i + 1)
		}
		outDims := []int{2, 2, 2, 2, 2, 2, 2, 2, 2, 2}
		outShape := shapes.Make(dtypes.Float32, outDims...)
		got := runGraphSingleOutput[float32](t, b, "bcast_rank10",
			[]paramInput{{name: "x", shape: shapes.Make(dtypes.Float32, 2, 2, 2, 2, 2), data: in}},
			func(fn compute.Function, params []compute.Value) (compute.Value, error) {
				return fn.BroadcastInDim(params[0], outShape, []int{0, 2, 4, 6, 8})
			})
		if len(got) != 1024 {
			t.Fatalf("len(got) = %d, want 1024", len(got))
		}
		for idx := range 1024 {
			c0 := (idx >> 9) & 1
			c2 := (idx >> 7) & 1
			c4 := (idx >> 5) & 1
			c6 := (idx >> 3) & 1
			c8 := (idx >> 1) & 1
			inIdx := (c0 << 4) | (c2 << 3) | (c4 << 2) | (c6 << 1) | c8
			want := in[inIdx]
			if got[idx] != want {
				t.Fatalf("idx=%d: got %v, want %v", idx, got[idx], want)
			}
		}
	})

	t.Run("BroadcastInDim_Rank20_Collapsible", func(t *testing.T) {
		// Rank-20 broadcast with size-1 and contiguous axes collapses well below MaxBroadcastRank.
		in := []float32{10, 20, 30}
		outDims := make([]int, 20)
		for i := range outDims {
			outDims[i] = 1
		}
		outDims[3] = 2
		outDims[12] = 3
		outDims[19] = 2
		outShape := shapes.Make(dtypes.Float32, outDims...)
		got := runGraphSingleOutput[float32](t, b, "bcast_rank20",
			[]paramInput{{name: "x", shape: shapes.Make(dtypes.Float32, 3), data: in}},
			func(fn compute.Function, params []compute.Value) (compute.Value, error) {
				return fn.BroadcastInDim(params[0], outShape, []int{12})
			})
		want := []float32{
			10, 10, 20, 20, 30, 30,
			10, 10, 20, 20, 30, 30,
		}
		if !slices.Equal(got, want) {
			t.Fatalf("got %v, want %v", got, want)
		}
	})

	t.Run("Transpose_Slice_Reverse_Rank10", func(t *testing.T) {
		// 10D tensor [2, 1, 2, 1, 2, 1, 2, 1, 2, 1] -> Transpose -> Reverse -> Slice.
		in := make([]float32, 32)
		for i := range in {
			in[i] = float32(i)
		}
		inShape := shapes.Make(dtypes.Float32, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1)
		got := runGraphSingleOutput[float32](t, b, "shape_rank10",
			[]paramInput{{name: "x", shape: inShape, data: in}},
			func(fn compute.Function, params []compute.Value) (compute.Value, error) {
				// Reverse axis order (permutation 9..0).
				tr, err := fn.Transpose(params[0], 9, 8, 7, 6, 5, 4, 3, 2, 1, 0)
				if err != nil {
					return nil, err
				}
				// Reverse along axis 1 (originally axis 8, size 2).
				rev, err := fn.Reverse(tr, 1)
				if err != nil {
					return nil, err
				}
				// Slice axis 9 (originally axis 0) to index [1:2].
				starts := []int{0, 0, 0, 0, 0, 0, 0, 0, 0, 1}
				limits := []int{1, 2, 1, 2, 1, 2, 1, 2, 1, 2}
				strides := []int{1, 1, 1, 1, 1, 1, 1, 1, 1, 1}
				return fn.Slice(rev, starts, limits, strides)
			})
		if len(got) != 16 {
			t.Fatalf("len(got) = %d, want 16", len(got))
		}
		// Out coords (0, c8', 0, c6, 0, c4, 0, c2, 0, c0=1) -> orig (c0=1, 0, c2, 0, c4, 0, c6, 0, 1-c8', 0).
		for idx := range 16 {
			c8p := (idx >> 3) & 1
			c6 := (idx >> 2) & 1
			c4 := (idx >> 1) & 1
			c2 := idx & 1
			c0 := 1
			c8 := 1 - c8p
			origIdx := (c0 << 4) | (c2 << 3) | (c4 << 2) | (c6 << 1) | c8
			if got[idx] != float32(origIdx) {
				t.Fatalf("idx=%d: got %v, want %v", idx, got[idx], float32(origIdx))
			}
		}
	})

	t.Run("Concatenate_Iota_ArgMax_CumSum_Rank18", func(t *testing.T) {
		dims := make([]int, 18)
		for i := range dims {
			dims[i] = 1
		}
		dims[5] = 2
		dims[14] = 3
		iotaShape := shapes.Make(dtypes.Int32, dims...)
		got := runGraphSingleOutput[int32](t, b, "rank18_ops",
			[]paramInput{{name: "bias", shape: shapes.Make(dtypes.Int32), data: []int32{0}}},
			func(fn compute.Function, params []compute.Value) (compute.Value, error) {
				a, err := fn.Iota(iotaShape, 14) // [..., 2, ..., 3, ...], values 0, 1, 2 along axis 14
				if err != nil {
					return nil, err
				}
				a, err = fn.Add(a, params[0]) // prevent constant hoisting
				if err != nil {
					return nil, err
				}
				c, err := fn.Concatenate(14, a, a) // axis 14 becomes length 6: [0, 1, 2, 0, 1, 2]
				if err != nil {
					return nil, err
				}
				// CumSum along axis 14 -> [0, 1, 3, 3, 4, 6] repeated twice (axis 5=2)
				return fn.CumSum(c, 14, compute.CumSumOptions{})
			})
		want := []int32{0, 1, 3, 3, 4, 6, 0, 1, 3, 3, 4, 6}
		if !slices.Equal(got, want) {
			t.Fatalf("got %v, want %v", got, want)
		}

		// Also verify ArgMinMax on rank 18.
		gotArg := runGraphSingleOutput[int32](t, b, "rank18_argmax",
			[]paramInput{{name: "x", shape: shapes.Make(dtypes.Float32, dims...), data: []float32{1, 5, 2, 9, 3, 4}}},
			func(fn compute.Function, params []compute.Value) (compute.Value, error) {
				return fn.ArgMinMax(params[0], 14, dtypes.Int32, false)
			})
		wantArg := []int32{1, 0}
		if !slices.Equal(gotArg, wantArg) {
			t.Fatalf("argmax got %v, want %v", gotArg, wantArg)
		}
	})

	t.Run("ReduceSum_And_Pad_Rank10", func(t *testing.T) {
		dims := []int{2, 1, 2, 1, 2, 1, 2, 1, 2, 1}
		in := make([]float32, 32)
		for i := range in {
			in[i] = 1
		}
		gotRed := runGraphSingleOutput[float32](t, b, "reduce_rank10",
			[]paramInput{{name: "x", shape: shapes.Make(dtypes.Float32, dims...), data: in}},
			func(fn compute.Function, params []compute.Value) (compute.Value, error) {
				return fn.ReduceSum(params[0], 0, 4, 8)
			})
		// Kept non-trivial axes: 2 (size 2) and 6 (size 2) -> 4 outputs, each summing 2*2*2 = 8 ones.
		wantRed := []float32{8, 8, 8, 8}
		if !slices.Equal(gotRed, wantRed) {
			t.Fatalf("reduce got %v, want %v", gotRed, wantRed)
		}

		gotPad := runGraphSingleOutput[float32](t, b, "pad_rank10",
			[]paramInput{
				{name: "x", shape: shapes.Make(dtypes.Float32, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1), data: []float32{7}},
				{name: "fill", shape: shapes.Make(dtypes.Float32), data: []float32{-1}},
			},
			func(fn compute.Function, params []compute.Value) (compute.Value, error) {
				cfg := make([]compute.PadAxis, 10)
				cfg[9] = compute.PadAxis{Start: 1, End: 1}
				return fn.Pad(params[0], params[1], cfg...)
			})
		wantPad := []float32{-1, 7, -1}
		if !slices.Equal(gotPad, wantPad) {
			t.Fatalf("pad got %v, want %v", gotPad, wantPad)
		}
	})

	t.Run("Binary_And_Ternary_Broadcast_Rank10_And_Rank20", func(t *testing.T) {
		// Uncollapsible rank-10 binary Add (alternating broadcast axes between lhs and rhs).
		lhsIn := make([]float32, 32)
		rhsIn := make([]float32, 32)
		for i := range 32 {
			lhsIn[i] = float32(i)
			rhsIn[i] = float32(100 + i)
		}
		got := runGraphSingleOutput[float32](t, b, "add_bcast_rank10",
			[]paramInput{
				{name: "lhs", shape: shapes.Make(dtypes.Float32, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1), data: lhsIn},
				{name: "rhs", shape: shapes.Make(dtypes.Float32, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2), data: rhsIn},
			},
			func(fn compute.Function, params []compute.Value) (compute.Value, error) {
				return fn.Add(params[0], params[1])
			})
		if len(got) != 1024 {
			t.Fatalf("len(got) = %d, want 1024", len(got))
		}
		for idx := range 1024 {
			li := (((idx >> 9) & 1) << 4) | (((idx >> 7) & 1) << 3) | (((idx >> 5) & 1) << 2) | (((idx >> 3) & 1) << 1) | ((idx >> 1) & 1)
			ri := (((idx >> 8) & 1) << 4) | (((idx >> 6) & 1) << 3) | (((idx >> 4) & 1) << 2) | (((idx >> 2) & 1) << 1) | (idx & 1)
			want := lhsIn[li] + rhsIn[ri]
			if got[idx] != want {
				t.Fatalf("idx=%d: got %v, want %v", idx, got[idx], want)
			}
		}

		// Rank-20 collapsible Where (ternary broadcast).
		d20Cond := make([]int, 20)
		d20On := make([]int, 20)
		d20Off := make([]int, 20)
		for i := range 20 {
			d20Cond[i], d20On[i], d20Off[i] = 1, 1, 1
		}
		d20Cond[19] = 2
		d20On[10] = 2
		d20Off[10] = 2
		gotWhere := runGraphSingleOutput[float32](t, b, "where_bcast_rank20",
			[]paramInput{
				{name: "cond", shape: shapes.Make(dtypes.Bool, d20Cond...), data: []bool{true, false}},
				{name: "onTrue", shape: shapes.Make(dtypes.Float32, d20On...), data: []float32{1, 2}},
				{name: "onFalse", shape: shapes.Make(dtypes.Float32, d20Off...), data: []float32{10, 20}},
			},
			func(fn compute.Function, params []compute.Value) (compute.Value, error) {
				return fn.Where(params[0], params[1], params[2])
			})
		wantWhere := []float32{1, 10, 2, 20}
		if !slices.Equal(gotWhere, wantWhere) {
			t.Fatalf("where got %v, want %v", gotWhere, wantWhere)
		}
	})
}
