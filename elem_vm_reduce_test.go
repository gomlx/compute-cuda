// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
)

func buildReduceOp(f compute.Function, op compute.OpType, x compute.Value, axes ...int) (compute.Value, error) {
	switch op {
	case compute.OpTypeReduceSum:
		return f.ReduceSum(x, axes...)
	case compute.OpTypeReduceProduct:
		return f.ReduceProduct(x, axes...)
	case compute.OpTypeReduceMax:
		return f.ReduceMax(x, axes...)
	case compute.OpTypeReduceMin:
		return f.ReduceMin(x, axes...)
	case compute.OpTypeReduceBitwiseAnd:
		return f.ReduceBitwiseAnd(x, axes...)
	case compute.OpTypeReduceBitwiseOr:
		return f.ReduceBitwiseOr(x, axes...)
	case compute.OpTypeReduceBitwiseXor:
		return f.ReduceBitwiseXor(x, axes...)
	case compute.OpTypeReduceLogicalAnd:
		return f.ReduceLogicalAnd(x, axes...)
	case compute.OpTypeReduceLogicalOr:
		return f.ReduceLogicalOr(x, axes...)
	case compute.OpTypeReduceLogicalXor:
		return f.ReduceLogicalXor(x, axes...)
	default:
		return nil, fmt.Errorf("unsupported reduce op %s", op)
	}
}

func TestFusedElemVMReduceFloatAllOpsAndGeometries(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	type geomCase struct {
		name  string
		dims  []int
		axes  []int
		bAxis int // broadcast axis for 1D scale vector (-1 = scalar)
	}
	geoms := []geomCase{
		{name: "small_trailing", dims: []int{40, 4}, axes: []int{1}, bAxis: 1},
		{name: "block_leading_64", dims: []int{48, 36}, axes: []int{0}, bAxis: 1},
		{name: "block_trailing_128", dims: []int{12, 100}, axes: []int{1}, bAxis: 1},
		{name: "warp_trailing", dims: []int{24, 23}, axes: []int{1}, bAxis: 1},
		{name: "block_full", dims: []int{16, 32}, axes: []int{0, 1}, bAxis: 1},
		{name: "block_large_trailing", dims: []int{8, 600}, axes: []int{1}, bAxis: 1},
		{name: "middle_axis", dims: []int{4, 12, 10}, axes: []int{1}, bAxis: 2},
		{name: "multi_axis", dims: []int{3, 5, 4, 6}, axes: []int{1, 3}, bAxis: 3},
	}

	floatDTypes := []dtypes.DType{dtypes.Float32, dtypes.Float64, dtypes.Float16, dtypes.BFloat16}
	floatOps := []compute.OpType{
		compute.OpTypeReduceSum,
		compute.OpTypeReduceProduct,
		compute.OpTypeReduceMax,
		compute.OpTypeReduceMin,
	}

	for _, dt := range floatDTypes {
		for _, op := range floatOps {
			for _, g := range geoms {
				// Keep product inputs near 1.0 to avoid overflow in F16/BF16 on large redSize.
				if op == compute.OpTypeReduceProduct && (g.name == "block_full" || g.name == "block_large_trailing" || g.name == "block_trailing_128") {
					continue
				}
				t.Run(fmt.Sprintf("%s/%s/%s", dt, op, g.name), func(t *testing.T) {
					builder := b.Builder("vmred_" + dt.String() + "_" + op.String() + "_" + g.name)
					f := builder.Main()

					inShape := shapes.Make(dt, g.dims...)
					x, _ := f.Parameter("x", inShape, nil)
					sShape := shapes.Make(dt, g.dims[g.bAxis])
					s, _ := f.Parameter("s", sShape, nil)
					sBcast, _ := f.BroadcastInDim(s, inShape, []int{g.bAxis})

					// Build a multi-op ElemVM: (x * sBcast) + biasConst
					var biasVal compute.Value
					biasF := float32(0.25)
					if op == compute.OpTypeReduceProduct {
						biasF = 1.0
					}
					switch dt {
					case dtypes.Float32:
						biasVal, _ = f.Constant([]float32{biasF})
					case dtypes.Float64:
						biasVal, _ = f.Constant([]float64{float64(biasF)})
					case dtypes.Float16:
						biasVal, _ = f.Constant([]float16.Float16{float16.FromFloat32(biasF)})
					case dtypes.BFloat16:
						biasVal, _ = f.Constant([]bfloat16.BFloat16{bfloat16.FromFloat32(biasF)})
					}
					biasBcast, _ := f.BroadcastInDim(biasVal, inShape, nil)
					prod, _ := f.Mul(x, sBcast)
					added, _ := f.Add(prod, biasBcast)
					red, err := buildReduceOp(f, op, added, g.axes...)
					if err != nil {
						t.Fatalf("buildReduceOp: %+v", err)
					}
					if err := f.Return([]compute.Value{red}, nil); err != nil {
						t.Fatalf("Return: %+v", err)
					}

					execRaw, err := builder.Compile()
					if err != nil {
						t.Fatalf("Compile: %+v", err)
					}
					exec := execRaw.(*Executable)
					defer exec.Finalize()

					if len(exec.mainFn.fusedElemVMReduce) != 1 {
						t.Fatalf("expected 1 fusedElemVMReduce, got %d (fusedElemVM=%d)",
							len(exec.mainFn.fusedElemVMReduce), len(exec.mainFn.fusedElemVM))
					}

					nIn := inShape.Size()
					sLen := sShape.Size()
					xF64 := make([]float64, nIn)
					sF64 := make([]float64, sLen)
					for i := range sLen {
						if op == compute.OpTypeReduceProduct {
							sF64[i] = 0.02 * float64((i%5)-2)
						} else {
							sF64[i] = 0.5 + 0.1*float64(i%7)
						}
					}
					for i := range nIn {
						if op == compute.OpTypeReduceProduct {
							xF64[i] = float64((i%5)-2) * 0.5
						} else {
							xF64[i] = float64((i%19)-9) * 0.25
						}
					}

					var xBuf, sBuf compute.Buffer
					switch dt {
					case dtypes.Float32:
						xd := make([]float32, nIn)
						for i, v := range xF64 {
							xd[i] = float32(v)
							xF64[i] = float64(xd[i])
						}
						sd := make([]float32, sLen)
						for i, v := range sF64 {
							sd[i] = float32(v)
							sF64[i] = float64(sd[i])
						}
						xBuf, _ = b.BufferFromFlatData(0, xd, inShape)
						sBuf, _ = b.BufferFromFlatData(0, sd, sShape)
					case dtypes.Float64:
						xBuf, _ = b.BufferFromFlatData(0, xF64, inShape)
						sBuf, _ = b.BufferFromFlatData(0, sF64, sShape)
					case dtypes.Float16:
						xd := make([]float16.Float16, nIn)
						for i, v := range xF64 {
							xd[i] = float16.FromFloat32(float32(v))
							xF64[i] = float64(xd[i].Float32())
						}
						sd := make([]float16.Float16, sLen)
						for i, v := range sF64 {
							sd[i] = float16.FromFloat32(float32(v))
							sF64[i] = float64(sd[i].Float32())
						}
						xBuf, _ = b.BufferFromFlatData(0, xd, inShape)
						sBuf, _ = b.BufferFromFlatData(0, sd, sShape)
					case dtypes.BFloat16:
						xd := make([]bfloat16.BFloat16, nIn)
						for i, v := range xF64 {
							xd[i] = bfloat16.FromFloat32(float32(v))
							xF64[i] = float64(xd[i].Float32())
						}
						sd := make([]bfloat16.BFloat16, sLen)
						for i, v := range sF64 {
							sd[i] = bfloat16.FromFloat32(float32(v))
							sF64[i] = float64(sd[i].Float32())
						}
						xBuf, _ = b.BufferFromFlatData(0, xd, inShape)
						sBuf, _ = b.BufferFromFlatData(0, sd, sShape)
					}
					defer xBuf.Finalize()
					defer sBuf.Finalize()

					outs, err := exec.Execute([]compute.Buffer{xBuf, sBuf}, nil, 0)
					if err != nil {
						t.Fatalf("Execute: %+v", err)
					}
					defer outs[0].Finalize()

					outShape := exec.Outputs()[0]
					gotF64 := make([]float64, outShape.Size())
					switch dt {
					case dtypes.Float32:
						raw := make([]float32, outShape.Size())
						_ = outs[0].ToFlatData(raw)
						for i, v := range raw {
							gotF64[i] = float64(v)
						}
					case dtypes.Float64:
						_ = outs[0].ToFlatData(gotF64)
					case dtypes.Float16:
						raw := make([]float16.Float16, outShape.Size())
						_ = outs[0].ToFlatData(raw)
						for i, v := range raw {
							gotF64[i] = float64(v.Float32())
						}
					case dtypes.BFloat16:
						raw := make([]bfloat16.BFloat16, outShape.Size())
						_ = outs[0].ToFlatData(raw)
						for i, v := range raw {
							gotF64[i] = float64(v.Float32())
						}
					}

					// Host reference.
					inStrides := make([]int, len(g.dims))
					st := 1
					for d := len(g.dims) - 1; d >= 0; d-- {
						inStrides[d] = st
						st *= g.dims[d]
					}
					isRed := make([]bool, len(g.dims))
					for _, a := range g.axes {
						isRed[a] = true
					}
					var keptDims []int
					for d, dim := range g.dims {
						if !isRed[d] {
							keptDims = append(keptDims, dim)
						}
					}
					wantF64 := make([]float64, outShape.Size())
					for i := range wantF64 {
						switch op {
						case compute.OpTypeReduceSum:
							wantF64[i] = 0
						case compute.OpTypeReduceProduct:
							wantF64[i] = 1
						case compute.OpTypeReduceMax:
							wantF64[i] = math.Inf(-1)
						case compute.OpTypeReduceMin:
							wantF64[i] = math.Inf(1)
						}
					}
					coords := make([]int, len(g.dims))
					for lin := range nIn {
						rem := lin
						for d := range g.dims {
							coords[d] = rem / inStrides[d]
							rem %= inStrides[d]
						}
						outIdx := 0
						for d := range g.dims {
							if !isRed[d] {
								outIdx = outIdx*g.dims[d] + coords[d]
							}
						}
						v := xF64[lin]*sF64[coords[g.bAxis]] + float64(biasF)
						switch op {
						case compute.OpTypeReduceSum:
							wantF64[outIdx] += v
						case compute.OpTypeReduceProduct:
							wantF64[outIdx] *= v
						case compute.OpTypeReduceMax:
							if v > wantF64[outIdx] {
								wantF64[outIdx] = v
							}
						case compute.OpTypeReduceMin:
							if v < wantF64[outIdx] {
								wantF64[outIdx] = v
							}
						}
					}

					tol := 1e-4
					if dt == dtypes.Float64 {
						tol = 1e-11
					} else if dt == dtypes.Float16 {
						tol = 5e-2
					} else if dt == dtypes.BFloat16 {
						tol = 1.5e-1
					}
					for i := range wantF64 {
						diff := math.Abs(gotF64[i] - wantF64[i])
						scale := math.Max(1.0, math.Abs(wantF64[i]))
						if diff > tol*scale {
							t.Fatalf("out[%d]: got %v, want %v (diff=%v, tol=%v)", i, gotF64[i], wantF64[i], diff, tol*scale)
						}
					}
				})
			}
		}
	}
}

func TestFusedElemVMReduceAllIntDTypesAndOps(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	intOps := []compute.OpType{
		compute.OpTypeReduceSum,
		compute.OpTypeReduceProduct,
		compute.OpTypeReduceMax,
		compute.OpTypeReduceMin,
		compute.OpTypeReduceBitwiseAnd,
		compute.OpTypeReduceBitwiseOr,
		compute.OpTypeReduceBitwiseXor,
	}

	// Test across small (40x5), warp (16x19), and block (1x64 full) geometries.
	type geom struct {
		name string
		dims []int
		axes []int
	}
	geoms := []geom{
		{name: "small", dims: []int{40, 5}, axes: []int{1}},
		{name: "warp", dims: []int{16, 19}, axes: []int{1}},
		{name: "block", dims: []int{4, 16}, axes: []int{0, 1}},
	}

	runIntCase := func(t *testing.T, dt dtypes.DType, signed bool, bits int) {
		for _, op := range intOps {
			for _, g := range geoms {
				t.Run(fmt.Sprintf("%s/%s/%s", dt, op, g.name), func(t *testing.T) {
					builder := b.Builder("vmred_int_" + dt.String() + "_" + op.String() + "_" + g.name)
					f := builder.Main()

					sh := shapes.Make(dt, g.dims...)
					a, _ := f.Parameter("a", sh, nil)
					c, _ := f.Parameter("c", sh, nil)
					// 2-op ElemVM: (a + c) ^ a  (or just a + c for product to keep values small)
					sum, _ := f.Add(a, c)
					var expr compute.Value = sum
					if op != compute.OpTypeReduceProduct {
						expr, _ = f.BitwiseXor(sum, a)
					}
					red, err := buildReduceOp(f, op, expr, g.axes...)
					if err != nil {
						t.Fatalf("buildReduceOp: %+v", err)
					}
					if err := f.Return([]compute.Value{red}, nil); err != nil {
						t.Fatalf("Return: %+v", err)
					}
					execRaw, err := builder.Compile()
					if err != nil {
						t.Fatalf("Compile: %+v", err)
					}
					exec := execRaw.(*Executable)
					defer exec.Finalize()

					if len(exec.mainFn.fusedElemVMReduce) != 1 {
						t.Fatalf("expected 1 fusedElemVMReduce, got %d", len(exec.mainFn.fusedElemVMReduce))
					}

					n := sh.Size()
					aVals := make([]int64, n)
					cVals := make([]int64, n)
					for i := range n {
						if op == compute.OpTypeReduceProduct {
							aVals[i] = 1
							cVals[i] = int64(i % 2)
						} else if signed {
							aVals[i] = int64((i%11) - 5)
							cVals[i] = int64((i%7) - 3)
						} else {
							aVals[i] = int64((i % 13) + 1)
							cVals[i] = int64((i % 9) + 2)
						}
					}

					makeIntBuf := func(vals []int64) compute.Buffer {
						switch dt {
						case dtypes.Int8:
							d := make([]int8, len(vals))
							for i, v := range vals {
								d[i] = int8(v)
							}
							buf, _ := b.BufferFromFlatData(0, d, sh)
							return buf
						case dtypes.Int16:
							d := make([]int16, len(vals))
							for i, v := range vals {
								d[i] = int16(v)
							}
							buf, _ := b.BufferFromFlatData(0, d, sh)
							return buf
						case dtypes.Int32:
							d := make([]int32, len(vals))
							for i, v := range vals {
								d[i] = int32(v)
							}
							buf, _ := b.BufferFromFlatData(0, d, sh)
							return buf
						case dtypes.Int64:
							buf, _ := b.BufferFromFlatData(0, vals, sh)
							return buf
						case dtypes.Uint8:
							d := make([]uint8, len(vals))
							for i, v := range vals {
								d[i] = uint8(v)
							}
							buf, _ := b.BufferFromFlatData(0, d, sh)
							return buf
						case dtypes.Uint16:
							d := make([]uint16, len(vals))
							for i, v := range vals {
								d[i] = uint16(v)
							}
							buf, _ := b.BufferFromFlatData(0, d, sh)
							return buf
						case dtypes.Uint32:
							d := make([]uint32, len(vals))
							for i, v := range vals {
								d[i] = uint32(v)
							}
							buf, _ := b.BufferFromFlatData(0, d, sh)
							return buf
						case dtypes.Uint64:
							d := make([]uint64, len(vals))
							for i, v := range vals {
								d[i] = uint64(v)
							}
							buf, _ := b.BufferFromFlatData(0, d, sh)
							return buf
						}
						t.Fatalf("unexpected dtype %s", dt)
						return nil
					}

					aBuf := makeIntBuf(aVals)
					cBuf := makeIntBuf(cVals)
					defer aBuf.Finalize()
					defer cBuf.Finalize()

					outs, err := exec.Execute([]compute.Buffer{aBuf, cBuf}, nil, 0)
					if err != nil {
						t.Fatalf("Execute: %+v", err)
					}
					defer outs[0].Finalize()

					outN := exec.Outputs()[0].Size()
					gotU64 := make([]uint64, outN)
					switch dt {
					case dtypes.Int8:
						d := make([]int8, outN)
						_ = outs[0].ToFlatData(d)
						for i, v := range d {
							gotU64[i] = uint64(uint8(v))
						}
					case dtypes.Int16:
						d := make([]int16, outN)
						_ = outs[0].ToFlatData(d)
						for i, v := range d {
							gotU64[i] = uint64(uint16(v))
						}
					case dtypes.Int32:
						d := make([]int32, outN)
						_ = outs[0].ToFlatData(d)
						for i, v := range d {
							gotU64[i] = uint64(uint32(v))
						}
					case dtypes.Int64:
						d := make([]int64, outN)
						_ = outs[0].ToFlatData(d)
						for i, v := range d {
							gotU64[i] = uint64(v)
						}
					case dtypes.Uint8:
						d := make([]uint8, outN)
						_ = outs[0].ToFlatData(d)
						for i, v := range d {
							gotU64[i] = uint64(v)
						}
					case dtypes.Uint16:
						d := make([]uint16, outN)
						_ = outs[0].ToFlatData(d)
						for i, v := range d {
							gotU64[i] = uint64(v)
						}
					case dtypes.Uint32:
						d := make([]uint32, outN)
						_ = outs[0].ToFlatData(d)
						for i, v := range d {
							gotU64[i] = uint64(v)
						}
					case dtypes.Uint64:
						_ = outs[0].ToFlatData(gotU64)
					}

					mask := uint64(0xFFFFFFFFFFFFFFFF)
					if bits < 64 {
						mask = (uint64(1) << bits) - 1
					}
					sext := func(u uint64) int64 {
						u &= mask
						if !signed {
							return int64(u)
						}
						shift := 64 - bits
						return int64(u<<shift) >> shift
					}

					rows, cols := g.dims[0], g.dims[1]
					wantU64 := make([]uint64, outN)
					for outI := range outN {
						var acc uint64
						first := true
						for r := range rows {
							for col := range cols {
								idx := r*cols + col
								if outN > 1 && r != outI {
									continue
								}
								va := uint64(aVals[idx]) & mask
								vc := uint64(cVals[idx]) & mask
								val := (va + vc) & mask
								if op != compute.OpTypeReduceProduct {
									val = (val ^ va) & mask
								}
								if first {
									acc = val
									first = false
									continue
								}
								switch op {
								case compute.OpTypeReduceSum:
									acc = (acc + val) & mask
								case compute.OpTypeReduceProduct:
									acc = (acc * val) & mask
								case compute.OpTypeReduceMax:
									if signed {
										if sext(val) > sext(acc) {
											acc = val
										}
									} else if val > acc {
										acc = val
									}
								case compute.OpTypeReduceMin:
									if signed {
										if sext(val) < sext(acc) {
											acc = val
										}
									} else if val < acc {
										acc = val
									}
								case compute.OpTypeReduceBitwiseAnd:
									acc = (acc & val) & mask
								case compute.OpTypeReduceBitwiseOr:
									acc = (acc | val) & mask
								case compute.OpTypeReduceBitwiseXor:
									acc = (acc ^ val) & mask
								}
							}
						}
						wantU64[outI] = acc
					}

					for i := range wantU64 {
						if gotU64[i] != wantU64[i] {
							t.Fatalf("out[%d]: got 0x%x, want 0x%x", i, gotU64[i], wantU64[i])
						}
					}
				})
			}
		}
	}

	runIntCase(t, dtypes.Int8, true, 8)
	runIntCase(t, dtypes.Int16, true, 16)
	runIntCase(t, dtypes.Int32, true, 32)
	runIntCase(t, dtypes.Int64, true, 64)
	runIntCase(t, dtypes.Uint8, false, 8)
	runIntCase(t, dtypes.Uint16, false, 16)
	runIntCase(t, dtypes.Uint32, false, 32)
	runIntCase(t, dtypes.Uint64, false, 64)
}

func TestFusedElemVMReduceBoolAndComparisonOps(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	boolOps := []compute.OpType{
		compute.OpTypeReduceLogicalAnd,
		compute.OpTypeReduceLogicalOr,
		compute.OpTypeReduceLogicalXor,
		compute.OpTypeReduceBitwiseAnd,
		compute.OpTypeReduceBitwiseOr,
		compute.OpTypeReduceBitwiseXor,
		compute.OpTypeReduceMax,
		compute.OpTypeReduceMin,
	}

	// Test Float32 comparison -> Bool reduction (f32 domain) AND Int32 comparison -> Bool reduction (i32 domain).
	for _, isInt := range []bool{false, true} {
		domName := "f32_cmp"
		if isInt {
			domName = "i32_cmp"
		}
		for _, op := range boolOps {
			t.Run(domName+"/"+op.String(), func(t *testing.T) {
				builder := b.Builder("vmred_bool_" + domName + "_" + op.String())
				f := builder.Main()

				dt := dtypes.Float32
				if isInt {
					dt = dtypes.Int32
				}
				sh := shapes.Make(dt, 16, 17)
				a, _ := f.Parameter("a", sh, nil)
				c, _ := f.Parameter("c", sh, nil)
				sum, _ := f.Add(a, c)
				cmp, _ := f.GreaterThan(sum, a) // Bool: true iff c > 0
				red, err := buildReduceOp(f, op, cmp, 1)
				if err != nil {
					t.Fatalf("buildReduceOp: %+v", err)
				}
				_ = f.Return([]compute.Value{red}, nil)
				execRaw, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				exec := execRaw.(*Executable)
				defer exec.Finalize()

				if len(exec.mainFn.fusedElemVMReduce) != 1 {
					t.Fatalf("expected 1 fusedElemVMReduce, got %d", len(exec.mainFn.fusedElemVMReduce))
				}

				const rows, cols = 16, 17
				var aBuf, cBuf compute.Buffer
				want := make([]bool, rows)
				if !isInt {
					ad := make([]float32, rows*cols)
					cd := make([]float32, rows*cols)
					for r := range rows {
						for col := range cols {
							idx := r*cols + col
							ad[idx] = float32(r)
							switch r % 4 {
							case 0:
								cd[idx] = 1.0 // all true
							case 1:
								cd[idx] = -1.0 // all false
							case 2:
								if col == 5 {
									cd[idx] = 1.0 // single true (odd)
								} else {
									cd[idx] = -1.0
								}
							case 3:
								if col == 2 || col == 9 {
									cd[idx] = 1.0 // two trues (even)
								} else {
									cd[idx] = -1.0
								}
							}
						}
					}
					aBuf, _ = b.BufferFromFlatData(0, ad, sh)
					cBuf, _ = b.BufferFromFlatData(0, cd, sh)
					for r := range rows {
						allT, anyT, xorT := true, false, false
						for col := range cols {
							v := cd[r*cols+col] > 0
							allT = allT && v
							anyT = anyT || v
							xorT = xorT != v
						}
						switch op {
						case compute.OpTypeReduceLogicalAnd, compute.OpTypeReduceBitwiseAnd, compute.OpTypeReduceMin:
							want[r] = allT
						case compute.OpTypeReduceLogicalOr, compute.OpTypeReduceBitwiseOr, compute.OpTypeReduceMax:
							want[r] = anyT
						case compute.OpTypeReduceLogicalXor, compute.OpTypeReduceBitwiseXor:
							want[r] = xorT
						}
					}
				} else {
					ad := make([]int32, rows*cols)
					cd := make([]int32, rows*cols)
					for r := range rows {
						for col := range cols {
							idx := r*cols + col
							ad[idx] = int32(r)
							switch r % 4 {
							case 0:
								cd[idx] = 1
							case 1:
								cd[idx] = -1
							case 2:
								if col == 5 {
									cd[idx] = 1
								} else {
									cd[idx] = -1
								}
							case 3:
								if col == 2 || col == 9 {
									cd[idx] = 1
								} else {
									cd[idx] = -1
								}
							}
						}
					}
					aBuf, _ = b.BufferFromFlatData(0, ad, sh)
					cBuf, _ = b.BufferFromFlatData(0, cd, sh)
					for r := range rows {
						allT, anyT, xorT := true, false, false
						for col := range cols {
							v := cd[r*cols+col] > 0
							allT = allT && v
							anyT = anyT || v
							xorT = xorT != v
						}
						switch op {
						case compute.OpTypeReduceLogicalAnd, compute.OpTypeReduceBitwiseAnd, compute.OpTypeReduceMin:
							want[r] = allT
						case compute.OpTypeReduceLogicalOr, compute.OpTypeReduceBitwiseOr, compute.OpTypeReduceMax:
							want[r] = anyT
						case compute.OpTypeReduceLogicalXor, compute.OpTypeReduceBitwiseXor:
							want[r] = xorT
						}
					}
				}
				defer aBuf.Finalize()
				defer cBuf.Finalize()

				outs, err := exec.Execute([]compute.Buffer{aBuf, cBuf}, nil, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				defer outs[0].Finalize()
				got := make([]bool, rows)
				_ = outs[0].ToFlatData(got)
				for r := range rows {
					if got[r] != want[r] {
						t.Fatalf("row %d: got %v, want %v", r, got[r], want[r])
					}
				}
			})
		}
	}
}

func TestFusedElemVMReduceSingleOpSideOutputsAndCUDAGraph(t *testing.T) {
	bGraph := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer bGraph.Finalize()
	bEager := newInternalBackendOrSkip(t, "streams=1,graph=false")
	defer bEager.Finalize()

	build := func(bk *Backend) *Executable {
		builder := bk.Builder("vmred_side_and_single")
		f := builder.Main()

		sh := shapes.Make(dtypes.Float32, 16, 23)
		wShape := shapes.Make(dtypes.Float32, 32, 20)
		x, _ := f.Parameter("x", sh, nil)
		y, _ := f.Parameter("y", sh, nil)
		w, _ := f.Parameter("w", wShape, nil)

		// 1. Multi-output ElemVM + ReduceSum with side output escaping:
		//    side = x + y (escapes!), reduced = side * x (ONLY consumed by ReduceSum -> not materialized!)
		side, _ := f.Add(x, y)
		prod, _ := f.Mul(side, x)
		rowSum, _ := f.ReduceSum(prod, 1)

		// 2. Single-op Abs(w) -> ReduceSum (L1 regularization) AND Mul(w, w) -> ReduceSum (L2).
		absW, _ := f.Abs(w)
		l1, _ := f.ReduceSum(absW)
		sqW, _ := f.Mul(w, w)
		l2, _ := f.ReduceSum(sqW)

		// 3. Reduced source ALSO escaping as a side output (keepSrcAsSideOut == true):
		//    negY = Neg(y), consumed by both ReduceMax(negY, 1) and ReduceMin(negY, 1).
		negY, _ := f.Neg(y)
		rMax, _ := f.ReduceMax(negY, 1)
		rMin, _ := f.ReduceMin(negY, 1)

		_ = f.Return([]compute.Value{side, rowSum, l1, l2, rMax, rMin}, nil)
		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		return execRaw.(*Executable)
	}

	execGraph := build(bGraph)
	defer execGraph.Finalize()
	execEager := build(bEager)
	defer execEager.Finalize()

	// Expect 4 fusedElemVMReduce nodes: (side/rowSum), (l1), (l2), (negY/rMax).
	if len(execGraph.mainFn.fusedElemVMReduce) != 4 {
		t.Fatalf("expected 4 fusedElemVMReduce nodes, got %d", len(execGraph.mainFn.fusedElemVMReduce))
	}

	sh := shapes.Make(dtypes.Float32, 16, 23)
	wShape := shapes.Make(dtypes.Float32, 32, 20)
	for iter := range 5 {
		xData := make([]float32, sh.Size())
		yData := make([]float32, sh.Size())
		wData := make([]float32, wShape.Size())
		for i := range xData {
			xData[i] = float32((i+iter*7)%19-9) * 0.25
			yData[i] = float32((i*3+iter)%13-6) * 0.5
		}
		for i := range wData {
			wData[i] = float32((i+iter)%17-8) * 0.125
		}

		gx, _ := bGraph.BufferFromFlatData(0, xData, sh)
		gy, _ := bGraph.BufferFromFlatData(0, yData, sh)
		gw, _ := bGraph.BufferFromFlatData(0, wData, wShape)
		ex, _ := bEager.BufferFromFlatData(0, xData, sh)
		ey, _ := bEager.BufferFromFlatData(0, yData, sh)
		ew, _ := bEager.BufferFromFlatData(0, wData, wShape)

		gOuts, err := execGraph.Execute([]compute.Buffer{gx, gy, gw}, []bool{true, false, false}, 0)
		_ = gx.Finalize()
		_ = gy.Finalize()
		_ = gw.Finalize()
		if err != nil {
			t.Fatalf("graph Execute iter %d: %+v", iter, err)
		}
		eOuts, err := execEager.Execute([]compute.Buffer{ex, ey, ew}, nil, 0)
		_ = ex.Finalize()
		_ = ey.Finalize()
		_ = ew.Finalize()
		if err != nil {
			t.Fatalf("eager Execute iter %d: %+v", iter, err)
		}

		for o := range gOuts {
			sz := execGraph.Outputs()[o].Size()
			got := make([]float32, sz)
			want := make([]float32, sz)
			_ = gOuts[o].ToFlatData(got)
			_ = eOuts[o].ToFlatData(want)
			_ = gOuts[o].Finalize()
			_ = eOuts[o].Finalize()
			for i := range want {
				if math.Abs(float64(got[i]-want[i])) > 1e-4*math.Max(1, math.Abs(float64(want[i]))) {
					t.Fatalf("iter %d out[%d][%d]: graph=%v eager=%v", iter, o, i, got[i], want[i])
				}
			}
		}
	}
}

func TestFusedElemVMReduceNaNPropagation(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	for _, dt := range []dtypes.DType{dtypes.Float32, dtypes.Float64} {
		for _, op := range []compute.OpType{compute.OpTypeReduceMax, compute.OpTypeReduceMin} {
			t.Run(dt.String()+"/"+op.String(), func(t *testing.T) {
				builder := b.Builder("vmred_nan_" + dt.String() + "_" + op.String())
				f := builder.Main()
				sh := shapes.Make(dt, 10, 20)
				x, _ := f.Parameter("x", sh, nil)
				ax, _ := f.Abs(x)
				red, err := buildReduceOp(f, op, ax, 1)
				if err != nil {
					t.Fatalf("buildReduceOp: %+v", err)
				}
				_ = f.Return([]compute.Value{red}, nil)
				execRaw, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				exec := execRaw.(*Executable)
				defer exec.Finalize()

				if len(exec.mainFn.fusedElemVMReduce) != 1 {
					t.Fatalf("expected 1 fusedElemVMReduce, got %d", len(exec.mainFn.fusedElemVMReduce))
				}

				var xBuf compute.Buffer
				if dt == dtypes.Float32 {
					d := make([]float32, 200)
					for i := range d {
						d[i] = float32(i%7) + 1.0
					}
					d[3*20+7] = float32(math.NaN())
					xBuf, _ = b.BufferFromFlatData(0, d, sh)
				} else {
					d := make([]float64, 200)
					for i := range d {
						d[i] = float64(i%7) + 1.0
					}
					d[3*20+7] = math.NaN()
					xBuf, _ = b.BufferFromFlatData(0, d, sh)
				}
				defer xBuf.Finalize()

				outs, err := exec.Execute([]compute.Buffer{xBuf}, nil, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				defer outs[0].Finalize()
				if dt == dtypes.Float32 {
					got := make([]float32, 10)
					_ = outs[0].ToFlatData(got)
					if !math.IsNaN(float64(got[3])) {
						t.Fatalf("row 3: expected NaN, got %v", got[3])
					}
					if math.IsNaN(float64(got[0])) {
						t.Fatalf("row 0: unexpected NaN")
					}
				} else {
					got := make([]float64, 10)
					_ = outs[0].ToFlatData(got)
					if !math.IsNaN(got[3]) {
						t.Fatalf("row 3: expected NaN, got %v", got[3])
					}
					if math.IsNaN(got[0]) {
						t.Fatalf("row 0: unexpected NaN")
					}
				}
			})
		}
	}
}

func TestFusedElemVMReduceAllMultiBlockAtomicSum(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	const n = 2048 // > 512 triggers multi-block fused_elem_vm_reduce_all_<dom>

	allDTypes := []dtypes.DType{
		dtypes.Float32, dtypes.Float64,
		dtypes.Int32, dtypes.Uint32,
		dtypes.Int64, dtypes.Uint64,
	}
	for _, dt := range allDTypes {
		t.Run(dt.String(), func(t *testing.T) {
			builder := b.Builder("vmred_all_" + dt.String())
			f := builder.Main()
			sh := shapes.Make(dt, 32, 64)
			x, _ := f.Parameter("x", sh, nil)
			y, _ := f.Parameter("y", sh, nil)
			// Return side output (x + y) and reduced scalar Sum((x + y) * x) across all axes.
			sumXY, _ := f.Add(x, y)
			prod, _ := f.Mul(sumXY, x)
			red, err := f.ReduceSum(prod, 0, 1)
			if err != nil {
				t.Fatalf("ReduceSum: %+v", err)
			}
			if err := f.Return([]compute.Value{sumXY, red}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}

			execRaw, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			exec := execRaw.(*Executable)
			defer exec.Finalize()

			if len(exec.mainFn.fusedElemVMReduce) != 1 {
				t.Fatalf("expected 1 fusedElemVMReduce, got %d", len(exec.mainFn.fusedElemVMReduce))
			}

			// Execute 3 times to test eager + CUDA Graph capture + CUDA Graph replay!
			for iter := range 3 {
				offset := iter + 1
				var xBuf, yBuf compute.Buffer
				var wantSideF64 []float64
				var wantRedF64 float64
				var wantSideU64 []uint64
				var wantRedU64 uint64
				switch dt {
				case dtypes.Float32:
					xd, yd := make([]float32, n), make([]float32, n)
					wantSideF64 = make([]float64, n)
					for i := range n {
						xd[i] = float32((i%11)-5+offset) * 0.25
						yd[i] = float32((i%7)-3) * 0.5
						s := float64(xd[i] + yd[i])
						wantSideF64[i] = s
						wantRedF64 += float64((xd[i] + yd[i]) * xd[i])
					}
					xBuf, _ = b.BufferFromFlatData(0, xd, sh)
					yBuf, _ = b.BufferFromFlatData(0, yd, sh)
				case dtypes.Float64:
					xd, yd := make([]float64, n), make([]float64, n)
					wantSideF64 = make([]float64, n)
					for i := range n {
						xd[i] = float64((i%11)-5+offset) * 0.25
						yd[i] = float64((i%7)-3) * 0.5
						s := xd[i] + yd[i]
						wantSideF64[i] = s
						wantRedF64 += s * xd[i]
					}
					xBuf, _ = b.BufferFromFlatData(0, xd, sh)
					yBuf, _ = b.BufferFromFlatData(0, yd, sh)
				case dtypes.Int32:
					xd, yd := make([]int32, n), make([]int32, n)
					wantSideU64 = make([]uint64, n)
					var acc int32
					for i := range n {
						xd[i] = int32((i%11) - 5 + offset)
						yd[i] = int32((i % 7) - 3)
						s := xd[i] + yd[i]
						wantSideU64[i] = uint64(uint32(s))
						acc += s * xd[i]
					}
					wantRedU64 = uint64(uint32(acc))
					xBuf, _ = b.BufferFromFlatData(0, xd, sh)
					yBuf, _ = b.BufferFromFlatData(0, yd, sh)
				case dtypes.Uint32:
					xd, yd := make([]uint32, n), make([]uint32, n)
					wantSideU64 = make([]uint64, n)
					var acc uint32
					for i := range n {
						xd[i] = uint32((i % 11) + offset)
						yd[i] = uint32((i % 7) + 1)
						s := xd[i] + yd[i]
						wantSideU64[i] = uint64(s)
						acc += s * xd[i]
					}
					wantRedU64 = uint64(acc)
					xBuf, _ = b.BufferFromFlatData(0, xd, sh)
					yBuf, _ = b.BufferFromFlatData(0, yd, sh)
				case dtypes.Int64:
					xd, yd := make([]int64, n), make([]int64, n)
					wantSideU64 = make([]uint64, n)
					var acc int64
					for i := range n {
						xd[i] = int64((i%11) - 5 + offset)
						yd[i] = int64((i % 7) - 3)
						s := xd[i] + yd[i]
						wantSideU64[i] = uint64(s)
						acc += s * xd[i]
					}
					wantRedU64 = uint64(acc)
					xBuf, _ = b.BufferFromFlatData(0, xd, sh)
					yBuf, _ = b.BufferFromFlatData(0, yd, sh)
				case dtypes.Uint64:
					xd, yd := make([]uint64, n), make([]uint64, n)
					wantSideU64 = make([]uint64, n)
					var acc uint64
					for i := range n {
						xd[i] = uint64((i % 11) + offset)
						yd[i] = uint64((i % 7) + 1)
						s := xd[i] + yd[i]
						wantSideU64[i] = s
						acc += s * xd[i]
					}
					wantRedU64 = acc
					xBuf, _ = b.BufferFromFlatData(0, xd, sh)
					yBuf, _ = b.BufferFromFlatData(0, yd, sh)
				}

				outs, err := exec.Execute([]compute.Buffer{xBuf, yBuf}, nil, 0)
				_ = xBuf.Finalize()
				_ = yBuf.Finalize()
				if err != nil {
					t.Fatalf("iter %d Execute: %+v", iter, err)
				}
				switch dt {
				case dtypes.Float32:
					gotSide := make([]float32, n)
					gotRed := make([]float32, 1)
					_ = outs[0].ToFlatData(gotSide)
					_ = outs[1].ToFlatData(gotRed)
					if math.Abs(float64(gotRed[0])-wantRedF64) > 1e-2 {
						t.Fatalf("iter %d red: got %v, want %v", iter, gotRed[0], wantRedF64)
					}
					if math.Abs(float64(gotSide[7])-wantSideF64[7]) > 1e-5 {
						t.Fatalf("iter %d side[7]: got %v, want %v", iter, gotSide[7], wantSideF64[7])
					}
				case dtypes.Float64:
					gotSide := make([]float64, n)
					gotRed := make([]float64, 1)
					_ = outs[0].ToFlatData(gotSide)
					_ = outs[1].ToFlatData(gotRed)
					if math.Abs(gotRed[0]-wantRedF64) > 1e-9 {
						t.Fatalf("iter %d red: got %v, want %v", iter, gotRed[0], wantRedF64)
					}
					if math.Abs(gotSide[7]-wantSideF64[7]) > 1e-9 {
						t.Fatalf("iter %d side[7]: got %v, want %v", iter, gotSide[7], wantSideF64[7])
					}
				case dtypes.Int32:
					gotSide := make([]int32, n)
					gotRed := make([]int32, 1)
					_ = outs[0].ToFlatData(gotSide)
					_ = outs[1].ToFlatData(gotRed)
					if uint64(uint32(gotRed[0])) != wantRedU64 {
						t.Fatalf("iter %d red: got %d, want %d", iter, gotRed[0], int32(wantRedU64))
					}
					if uint64(uint32(gotSide[7])) != wantSideU64[7] {
						t.Fatalf("iter %d side[7]: got %d, want %d", iter, gotSide[7], int32(wantSideU64[7]))
					}
				case dtypes.Uint32:
					gotSide := make([]uint32, n)
					gotRed := make([]uint32, 1)
					_ = outs[0].ToFlatData(gotSide)
					_ = outs[1].ToFlatData(gotRed)
					if uint64(gotRed[0]) != wantRedU64 {
						t.Fatalf("iter %d red: got %d, want %d", iter, gotRed[0], wantRedU64)
					}
					if uint64(gotSide[7]) != wantSideU64[7] {
						t.Fatalf("iter %d side[7]: got %d, want %d", iter, gotSide[7], wantSideU64[7])
					}
				case dtypes.Int64:
					gotSide := make([]int64, n)
					gotRed := make([]int64, 1)
					_ = outs[0].ToFlatData(gotSide)
					_ = outs[1].ToFlatData(gotRed)
					if uint64(gotRed[0]) != wantRedU64 {
						t.Fatalf("iter %d red: got %d, want %d", iter, gotRed[0], int64(wantRedU64))
					}
					if uint64(gotSide[7]) != wantSideU64[7] {
						t.Fatalf("iter %d side[7]: got %d, want %d", iter, gotSide[7], int64(wantSideU64[7]))
					}
				case dtypes.Uint64:
					gotSide := make([]uint64, n)
					gotRed := make([]uint64, 1)
					_ = outs[0].ToFlatData(gotSide)
					_ = outs[1].ToFlatData(gotRed)
					if gotRed[0] != wantRedU64 {
						t.Fatalf("iter %d red: got %d, want %d", iter, gotRed[0], wantRedU64)
					}
					if gotSide[7] != wantSideU64[7] {
						t.Fatalf("iter %d side[7]: got %d, want %d", iter, gotSide[7], wantSideU64[7])
					}
				}
				_ = outs[0].Finalize()
				_ = outs[1].Finalize()
			}
		})
	}
}
