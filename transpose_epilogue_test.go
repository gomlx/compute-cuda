// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
)

func TestFuseTransposeEpilogue(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	// 1. ConvNeXt-style Mul(x, gamma[C]) -> Transpose(NHWC->NCHW) -> Add(residual)
	//    across Float32, Float64, Float16, and BFloat16 (with CUDA Graph replay & donated residual).
	for _, dt := range []dtypes.DType{dtypes.Float32, dtypes.Float64, dtypes.Float16, dtypes.BFloat16} {
		if dt == dtypes.BFloat16 && !b.devCtx.Info().SupportsNativeBF16() {
			continue
		}
		t.Run("ScaleTransposeAdd_"+dt.String(), func(t *testing.T) {
			B, H, W, C := 2, 7, 9, 37 // non-multiple-of-32 dims to exercise tile boundary masks
			inShape := shapes.Make(dt, B, H, W, C)
			outShape := shapes.Make(dt, B, C, H, W)
			scaleShape := shapes.Make(dt, C)

			builder := b.Builder("fuse_transpose_ep_" + dt.String())
			f := builder.Main()
			x, _ := f.Parameter("x", inShape, nil)
			gamma, _ := f.Parameter("gamma", scaleShape, nil)
			res, _ := f.Parameter("res", outShape, nil)

			gammaB, _ := f.BroadcastInDim(gamma, inShape, []int{3})
			scaled, _ := f.Mul(x, gammaB)
			trans, _ := f.Transpose(scaled, 0, 3, 1, 2)
			out, _ := f.Add(res, trans)
			_ = f.Return([]compute.Value{out}, nil)

			execRaw, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile %s: %+v", dt, err)
			}
			exec := execRaw.(*Executable)
			defer exec.Finalize()

			var liveMul, liveAdd, fusedTrans int
			for step, n := range exec.mainFn.nodes {
				if !exec.mainFn.live[step] {
					continue
				}
				switch n.opType {
				case compute.OpTypeMul:
					liveMul++
				case compute.OpTypeAdd:
					liveAdd++
				case compute.OpTypeTranspose:
					tp := n.data.(transposeParams)
					if tp.scaleIdx > 0 && tp.resIdx > 0 {
						fusedTrans++
					}
				}
			}
			if liveMul != 0 || liveAdd != 0 || fusedTrans != 1 {
				t.Fatalf("%s: expected liveMul=0 liveAdd=0 fusedTrans=1, got %d/%d/%d",
					dt, liveMul, liveAdd, fusedTrans)
			}

			nElem := B * H * W * C
			xF := make([]float64, nElem)
			gF := make([]float64, C)
			rF := make([]float64, nElem)
			for i := range xF {
				xF[i] = float64((i%23)-11) * 0.25
			}
			for c := range gF {
				gF[c] = float64((c%9)-4) * 0.125
			}
			for i := range rF {
				rF[i] = float64((i%17)-8) * 0.5
			}

			toBuf := func(vals []float64, sh shapes.Shape) compute.Buffer {
				switch dt {
				case dtypes.Float32:
					s := make([]float32, len(vals))
					for i, v := range vals {
						s[i] = float32(v)
					}
					buf, _ := b.BufferFromFlatData(0, s, sh)
					return buf
				case dtypes.Float64:
					buf, _ := b.BufferFromFlatData(0, vals, sh)
					return buf
				case dtypes.Float16:
					s := make([]float16.Float16, len(vals))
					for i, v := range vals {
						s[i] = float16.FromFloat32(float32(v))
					}
					buf, _ := b.BufferFromFlatData(0, s, sh)
					return buf
				case dtypes.BFloat16:
					s := make([]bfloat16.BFloat16, len(vals))
					for i, v := range vals {
						s[i] = bfloat16.FromFloat32(float32(v))
					}
					buf, _ := b.BufferFromFlatData(0, s, sh)
					return buf
				}
				return nil
			}
			fromBuf := func(buf compute.Buffer) []float64 {
				res := make([]float64, nElem)
				switch dt {
				case dtypes.Float32:
					s := make([]float32, nElem)
					_ = buf.ToFlatData(s)
					for i, v := range s {
						res[i] = float64(v)
					}
				case dtypes.Float64:
					_ = buf.ToFlatData(res)
				case dtypes.Float16:
					s := make([]float16.Float16, nElem)
					_ = buf.ToFlatData(s)
					for i, v := range s {
						res[i] = float64(v.Float32())
					}
				case dtypes.BFloat16:
					s := make([]bfloat16.BFloat16, nElem)
					_ = buf.ToFlatData(s)
					for i, v := range s {
						res[i] = float64(v.Float32())
					}
				}
				return res
			}

			bx := toBuf(xF, inShape)
			bg := toBuf(gF, scaleShape)
			defer func() { _ = bx.Finalize(); _ = bg.Finalize() }()

			tol := 1e-5
			if dt == dtypes.Float16 {
				tol = 2e-2
			} else if dt == dtypes.BFloat16 {
				tol = 8e-2
			}

			// Execute 3 times with donated residual buffer (exercises in-place reuse + CUDA Graph replay).
			for step := range 3 {
				br := toBuf(rF, outShape)
				outs, err := exec.Execute([]compute.Buffer{bx, bg, br}, []bool{false, false, true}, 0)
				if err != nil {
					t.Fatalf("%s step %d: %+v", dt, step, err)
				}
				got := fromBuf(outs[0])
				_ = outs[0].Finalize()

				for bi := range B {
					for ci := range C {
						for hi := range H {
							for wi := range W {
								srcIdx := ((bi*H+hi)*W+wi)*C + ci
								dstIdx := ((bi*C+ci)*H+hi)*W + wi
								want := xF[srcIdx]*gF[ci] + rF[dstIdx]
								if math.Abs(got[dstIdx]-want) > tol {
									t.Fatalf("%s step %d [%d,%d,%d,%d] = %v, want %v", dt, step, bi, ci, hi, wi, got[dstIdx], want)
								}
							}
						}
					}
				}
			}
		})
	}

	// 2. Dynamic batch dimension + Transpose(NCHW->NHWC) + Add(residual) (no scale).
	t.Run("DynamicBatch_TransposeAddOnly", func(t *testing.T) {
		H, W, C := 6, 5, 8
		inDyn := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, C, H, W}, []string{"batch", "", "", ""})
		outDyn := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, H, W, C}, []string{"batch", "", "", ""})

		builder := b.Builder("fuse_transpose_dyn")
		f := builder.Main()
		x, _ := f.Parameter("x", inDyn, nil)
		res, _ := f.Parameter("res", outDyn, nil)
		tr, _ := f.Transpose(x, 0, 2, 3, 1)
		out, _ := f.Add(tr, res)
		_ = f.Return([]compute.Value{out}, nil)

		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile dyn: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()

		for _, B := range []int{1, 3, 3} {
			inSh := shapes.Make(dtypes.Float32, B, C, H, W)
			outSh := shapes.Make(dtypes.Float32, B, H, W, C)
			xData := make([]float32, inSh.Size())
			rData := make([]float32, outSh.Size())
			for i := range xData {
				xData[i] = float32(i%19) * 0.5
				rData[i] = float32((i*3)%13) * 0.25
			}
			bx, _ := b.BufferFromFlatData(0, xData, inSh)
			br, _ := b.BufferFromFlatData(0, rData, outSh)
			outs, err := exec.Execute([]compute.Buffer{bx, br}, []bool{false, false}, 0)
			_ = bx.Finalize()
			_ = br.Finalize()
			if err != nil {
				t.Fatalf("Execute B=%d: %+v", B, err)
			}
			got := make([]float32, outSh.Size())
			_ = outs[0].ToFlatData(got)
			_ = outs[0].Finalize()
			for bi := range B {
				for hi := range H {
					for wi := range W {
						for ci := range C {
							srcIdx := ((bi*C+ci)*H+hi)*W + wi
							dstIdx := ((bi*H+hi)*W+wi)*C + ci
							want := xData[srcIdx] + rData[dstIdx]
							if math.Abs(float64(got[dstIdx]-want)) > 1e-5 {
								t.Fatalf("dyn B=%d [%d,%d,%d,%d] = %v, want %v", B, bi, hi, wi, ci, got[dstIdx], want)
							}
						}
					}
				}
			}
		}
	})

	// 3. Non-block-swap permutation [0, 2, 1, 3] must NOT fuse into transpose_tiled_ep.
	t.Run("NonBlockSwapStaysUnfused", func(t *testing.T) {
		inSh := shapes.Make(dtypes.Float32, 2, 3, 4, 5)
		outSh := shapes.Make(dtypes.Float32, 2, 4, 3, 5)
		builder := b.Builder("non_block_swap")
		f := builder.Main()
		x, _ := f.Parameter("x", inSh, nil)
		res, _ := f.Parameter("res", outSh, nil)
		tr, _ := f.Transpose(x, 0, 2, 1, 3)
		out, _ := f.Add(tr, res)
		_ = f.Return([]compute.Value{out}, nil)
		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()

		for step, n := range exec.mainFn.nodes {
			if exec.mainFn.live[step] && n.opType == compute.OpTypeTranspose {
				tp := n.data.(transposeParams)
				if tp.scaleIdx > 0 || tp.resIdx > 0 {
					t.Fatalf("unexpected epilogue fusion on non-block-swap permutation [0,2,1,3]")
				}
			}
		}
	})
}
