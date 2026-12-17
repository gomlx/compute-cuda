// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
)

func TestGatherAxisFastPaths(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	// Helper to build a single-axis Gather matching GoMLX's GatherAxis convention:
	// operand[...], indices[...] (with optional trailing size-1 indexVectorAxis) -> out[...].
	buildGatherAxis := func(
		f compute.Function,
		operand, indices compute.Value,
		axis int,
		explicitVecAxis bool,
	) (compute.Value, error) {
		opShape := operand.(*irNode).shape
		idxShape := indices.(*irNode).shape
		opRank := opShape.Rank()
		idxRank := idxShape.Rank()
		idxBatchRank := idxRank
		indexVectorAxis := idxRank
		if explicitVecAxis {
			idxBatchRank = idxRank - 1
			indexVectorAxis = idxRank - 1
		}
		sliceSizes := make([]int, opRank)
		copy(sliceSizes, opShape.Dimensions)
		sliceSizes[axis] = 1
		offsetAxes := make([]int, 0, opRank-1)
		for a := range opRank {
			if a < axis {
				offsetAxes = append(offsetAxes, a)
			} else if a > axis {
				offsetAxes = append(offsetAxes, a-1+idxBatchRank)
			}
		}
		return f.Gather(operand, indices, indexVectorAxis, offsetAxes, []int{axis}, []int{axis}, sliceSizes, false)
	}

	// 1. 4D NCHW spatial H (axis=2, vec16) and W (axis=3, inner=1) gathers + CUDA Graph replay + OOB clamping.
	t.Run("NCHW_ResizeH_and_W_Float32", func(t *testing.T) {
		B, C, H, W := 2, 3, 5, 8 // W=8 float32 = 32 bytes -> 16-byte vectorized on H gather!
		Hout, Wout := 9, 13
		opShape := shapes.Make(dtypes.Float32, B, C, H, W)
		hIdxShape := shapes.Make(dtypes.Int64, Hout, 1) // explicit indexVectorAxis=1
		wIdxShape := shapes.Make(dtypes.Int32, Wout)    // implicit indexVectorAxis=1

		builder := b.Builder("gather_axis_nchw")
		f := builder.Main()
		x, _ := f.Parameter("x", opShape, nil)
		hIdx, _ := f.Parameter("hIdx", hIdxShape, nil)
		wIdx, _ := f.Parameter("wIdx", wIdxShape, nil)

		gh, err := buildGatherAxis(f, x, hIdx, 2, true)
		if err != nil {
			t.Fatalf("Gather H: %+v", err)
		}
		gw, err := buildGatherAxis(f, gh, wIdx, 3, false)
		if err != nil {
			t.Fatalf("Gather W: %+v", err)
		}
		_ = f.Return([]compute.Value{gw}, nil)

		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()

		// Verify FuseGather2D merged both adjacent single-axis Gather nodes into 1 live Gather2D.
		liveFused2D := 0
		for i, n := range exec.mainFn.nodes {
			if !exec.mainFn.live[i] {
				continue
			}
			if n.opType == compute.OpTypeGather {
				p := n.data.(gatherParams)
				if !p.fused2D || p.axis1 != 2 || p.axis2 != 3 {
					t.Fatalf("expected fused2D Gather(axes 2,3) for live node %d, got fused2D=%v axes=(%d,%d)",
						n.id, p.fused2D, p.axis1, p.axis2)
				}
				liveFused2D++
			}
		}
		if liveFused2D != 1 {
			t.Fatalf("expected 1 live fused Gather2D node, got %d", liveFused2D)
		}

		xData := make([]float32, opShape.Size())
		for i := range xData {
			xData[i] = float32(i)*0.25 - 10.0
		}
		// Include negative and out-of-range indices to verify clamping.
		hIdxData := []int64{-3, 0, 0, 1, 2, 2, 4, 4, 99}
		wIdxData := []int32{-1, 0, 1, 1, 2, 3, 4, 5, 6, 7, 7, 10, 42}

		bx, _ := b.BufferFromFlatData(0, xData, opShape)
		bh, _ := b.BufferFromFlatData(0, hIdxData, hIdxShape)
		bw, _ := b.BufferFromFlatData(0, wIdxData, wIdxShape)
		defer func() { _ = bx.Finalize(); _ = bh.Finalize(); _ = bw.Finalize() }()

		// Run 3 times to exercise CUDA Graph capture + replay.
		for step := range 3 {
			outs, err := exec.Execute([]compute.Buffer{bx, bh, bw}, []bool{false, false, false}, 0)
			if err != nil {
				t.Fatalf("Execute step %d: %+v", step, err)
			}
			got := make([]float32, B*C*Hout*Wout)
			_ = outs[0].ToFlatData(got)
			_ = outs[0].Finalize()
			for bi := range B {
				for ci := range C {
					for hi := range Hout {
						srcH := int(hIdxData[hi])
						if srcH < 0 {
							srcH = 0
						} else if srcH >= H {
							srcH = H - 1
						}
						for wi := range Wout {
							srcW := int(wIdxData[wi])
							if srcW < 0 {
								srcW = 0
							} else if srcW >= W {
								srcW = W - 1
							}
							gotV := got[((bi*C+ci)*Hout+hi)*Wout+wi]
							wantV := xData[((bi*C+ci)*H+srcH)*W+srcW]
							if gotV != wantV {
								t.Fatalf("step %d [%d,%d,%d,%d] = %v, want %v", step, bi, ci, hi, wi, gotV, wantV)
							}
						}
					}
				}
			}
		}
	})

	// 2. Axis-0 embedding lookup with 2D indices [B, S] across all 5 byte widths (b1, b2, b4, b8, b16)
	//    and both vectorized (D aligned) and odd-D unaligned cases.
	t.Run("EmbeddingLookupAllByteWidths", func(t *testing.T) {
		// Uint8 (1 B) with D=16 (vec16) and D=5 (b1)
		for _, D := range []int{16, 5} {
			V, B, S := 12, 2, 4
			opShape := shapes.Make(dtypes.Uint8, V, D)
			idxShape := shapes.Make(dtypes.Uint32, B, S)
			builder := b.Builder("gather_u8")
			f := builder.Main()
			table, _ := f.Parameter("table", opShape, nil)
			ids, _ := f.Parameter("ids", idxShape, nil)
			out, err := buildGatherAxis(f, table, ids, 0, false)
			if err != nil {
				t.Fatalf("Gather u8 D=%d: %+v", D, err)
			}
			_ = f.Return([]compute.Value{out}, nil)
			execRaw, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile u8 D=%d: %+v", D, err)
			}
			exec := execRaw.(*Executable)
			tableData := make([]uint8, V*D)
			for i := range tableData {
				tableData[i] = uint8((i*37 + 11) & 0xFF)
			}
			idsData := []uint32{0, 5, 11, 20, 3, 7, 1, 9}
			bt, _ := b.BufferFromFlatData(0, tableData, opShape)
			bi, _ := b.BufferFromFlatData(0, idsData, idxShape)
			outs, err := exec.Execute([]compute.Buffer{bt, bi}, []bool{false, false}, 0)
			_ = bt.Finalize()
			_ = bi.Finalize()
			exec.Finalize()
			if err != nil {
				t.Fatalf("Execute u8 D=%d: %+v", D, err)
			}
			got := make([]uint8, B*S*D)
			_ = outs[0].ToFlatData(got)
			_ = outs[0].Finalize()
			for k, raw := range idsData {
				row := int(raw)
				if row >= V {
					row = V - 1
				}
				for d := range D {
					if got[k*D+d] != tableData[row*D+d] {
						t.Fatalf("u8 D=%d [%d,%d] = %d, want %d", D, k, d, got[k*D+d], tableData[row*D+d])
					}
				}
			}
		}

		// Float16 (2 B) with D=8 (vec16) and Float64 (8 B) with D=3 (b8) and Complex128 (16 B) with D=2 (b16).
		{
			V, D, K := 7, 8, 5
			opShape := shapes.Make(dtypes.Float16, V, D)
			idxShape := shapes.Make(dtypes.Int8, K)
			builder := b.Builder("gather_f16")
			f := builder.Main()
			table, _ := f.Parameter("table", opShape, nil)
			ids, _ := f.Parameter("ids", idxShape, nil)
			out, _ := buildGatherAxis(f, table, ids, 0, false)
			_ = f.Return([]compute.Value{out}, nil)
			execRaw, _ := builder.Compile()
			exec := execRaw.(*Executable)
			tableData := make([]float16.Float16, V*D)
			for i := range tableData {
				tableData[i] = float16.FromFloat32(float32(i) * 0.5)
			}
			idsData := []int8{-2, 0, 3, 6, 12}
			bt, _ := b.BufferFromFlatData(0, tableData, opShape)
			bi, _ := b.BufferFromFlatData(0, idsData, idxShape)
			outs, err := exec.Execute([]compute.Buffer{bt, bi}, []bool{false, false}, 0)
			_ = bt.Finalize()
			_ = bi.Finalize()
			exec.Finalize()
			if err != nil {
				t.Fatalf("Execute f16: %+v", err)
			}
			got := make([]float16.Float16, K*D)
			_ = outs[0].ToFlatData(got)
			_ = outs[0].Finalize()
			for k, raw := range idsData {
				row := max(0, min(V-1, int(raw)))
				for d := range D {
					if got[k*D+d] != tableData[row*D+d] {
						t.Fatalf("f16 [%d,%d] = %v, want %v", k, d, got[k*D+d], tableData[row*D+d])
					}
				}
			}
		}
		{
			V, D, K := 5, 3, 4
			opShape := shapes.Make(dtypes.Float64, V, D)
			idxShape := shapes.Make(dtypes.Int64, K)
			builder := b.Builder("gather_f64")
			f := builder.Main()
			table, _ := f.Parameter("table", opShape, nil)
			ids, _ := f.Parameter("ids", idxShape, nil)
			out, _ := buildGatherAxis(f, table, ids, 0, false)
			_ = f.Return([]compute.Value{out}, nil)
			execRaw, _ := builder.Compile()
			exec := execRaw.(*Executable)
			tableData := make([]float64, V*D)
			for i := range tableData {
				tableData[i] = float64(i) + 0.125
			}
			idsData := []int64{4, 1, 0, 2}
			bt, _ := b.BufferFromFlatData(0, tableData, opShape)
			bi, _ := b.BufferFromFlatData(0, idsData, idxShape)
			outs, err := exec.Execute([]compute.Buffer{bt, bi}, []bool{false, false}, 0)
			_ = bt.Finalize()
			_ = bi.Finalize()
			exec.Finalize()
			if err != nil {
				t.Fatalf("Execute f64: %+v", err)
			}
			got := make([]float64, K*D)
			_ = outs[0].ToFlatData(got)
			_ = outs[0].Finalize()
			for k, raw := range idsData {
				for d := range D {
					if got[k*D+d] != tableData[int(raw)*D+d] {
						t.Fatalf("f64 [%d,%d] = %v, want %v", k, d, got[k*D+d], tableData[int(raw)*D+d])
					}
				}
			}
		}
		{
			V, D, K := 4, 2, 3
			opShape := shapes.Make(dtypes.Complex128, V, D)
			idxShape := shapes.Make(dtypes.Int32, K)
			builder := b.Builder("gather_c128")
			f := builder.Main()
			table, _ := f.Parameter("table", opShape, nil)
			ids, _ := f.Parameter("ids", idxShape, nil)
			out, _ := buildGatherAxis(f, table, ids, 0, false)
			_ = f.Return([]compute.Value{out}, nil)
			execRaw, _ := builder.Compile()
			exec := execRaw.(*Executable)
			tableData := make([]complex128, V*D)
			for i := range tableData {
				tableData[i] = complex(float64(i), float64(-i)*0.5)
			}
			idsData := []int32{3, 0, 2}
			bt, _ := b.BufferFromFlatData(0, tableData, opShape)
			bi, _ := b.BufferFromFlatData(0, idsData, idxShape)
			outs, err := exec.Execute([]compute.Buffer{bt, bi}, []bool{false, false}, 0)
			_ = bt.Finalize()
			_ = bi.Finalize()
			exec.Finalize()
			if err != nil {
				t.Fatalf("Execute c128: %+v", err)
			}
			got := make([]complex128, K*D)
			_ = outs[0].ToFlatData(got)
			_ = outs[0].Finalize()
			for k, raw := range idsData {
				for d := range D {
					if got[k*D+d] != tableData[int(raw)*D+d] {
						t.Fatalf("c128 [%d,%d] = %v, want %v", k, d, got[k*D+d], tableData[int(raw)*D+d])
					}
				}
			}
		}
	})

	// 3. Non-matching Gather (batch axes before outer axes on axis=1) must fall back to general gather_b*.
	t.Run("NonMatchingLayoutFallsBackCleanly", func(t *testing.T) {
		opShape := shapes.Make(dtypes.Float32, 2, 3, 4)
		idxShape := shapes.Make(dtypes.Int32, 2)
		builder := b.Builder("gather_fallback")
		f := builder.Main()
		x, _ := f.Parameter("x", opShape, nil)
		idx, _ := f.Parameter("idx", idxShape, nil)
		// Put batch axis at 0 and offset axes at [1, 2] -> output is [2(idx), 2(op0), 4(op2)], NOT [op0, idx, op2]!
		out, err := f.Gather(x, idx, 1, []int{1, 2}, []int{1}, []int{1}, []int{2, 1, 4}, false)
		if err != nil {
			t.Fatalf("Gather fallback: %+v", err)
		}
		_ = f.Return([]compute.Value{out}, nil)
		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile fallback: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()

		for _, n := range exec.mainFn.nodes {
			if n.opType == compute.OpTypeGather {
				p := n.data.(gatherParams)
				if _, _, _, _, ok := matchSingleAxisGather(p, n.inputs[0].shape, n.inputs[1].shape, n.shape); ok {
					t.Fatalf("expected matchSingleAxisGather=false for transposed output axis order")
				}
			}
		}

		xData := make([]float32, 24)
		for i := range xData {
			xData[i] = float32(i)
		}
		idxData := []int32{2, 0}
		bx, _ := b.BufferFromFlatData(0, xData, opShape)
		bi, _ := b.BufferFromFlatData(0, idxData, idxShape)
		defer func() { _ = bx.Finalize(); _ = bi.Finalize() }()
		outs, err := exec.Execute([]compute.Buffer{bx, bi}, []bool{false, false}, 0)
		if err != nil {
			t.Fatalf("Execute fallback: %+v", err)
		}
		got := make([]float32, 16)
		_ = outs[0].ToFlatData(got)
		_ = outs[0].Finalize()
		for k, src1 := range idxData {
			for d0 := range 2 {
				for d2 := range 4 {
					gotV := got[(k*2+d0)*4+d2]
					wantV := xData[(d0*3+int(src1))*4+d2]
					if gotV != wantV {
						t.Fatalf("fallback [%d,%d,%d] = %v, want %v", k, d0, d2, gotV, wantV)
					}
				}
			}
		}
	})
}
