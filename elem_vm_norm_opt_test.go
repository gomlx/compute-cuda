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

func TestElemVMVecAllDomainsAndModes(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	// Test float domains (F32, F16, BF16, F64) with FULL + MOD + DIV + DIV_MOD + SCALAR + Bool output.
	t.Run("FloatDomains", func(t *testing.T) {
		for _, tc := range []struct {
			dt  dtypes.DType
			tol float64
		}{
			{dtypes.Float32, 1e-5},
			{dtypes.Float64, 1e-11},
			{dtypes.Float16, 2e-2},
			{dtypes.BFloat16, 5e-2},
		} {
			for _, shapeCase := range []struct {
				name string
				dims []int
			}{
				// [8, 16, 16] = 2048 elems (aligned vec4/vec2, param1=16, param2=16).
				{"vec_aligned", []int{8, 16, 16}},
				// [7, 13, 13] = 1183 elems (unaligned scalar fallback).
				{"scalar_fallback", []int{7, 13, 13}},
			} {
				t.Run(fmt.Sprintf("%s_%s", tc.dt, shapeCase.name), func(t *testing.T) {
					d0, d1, d2 := shapeCase.dims[0], shapeCase.dims[1], shapeCase.dims[2]
					n := d0 * d1 * d2
					xShape := shapes.Make(tc.dt, d0, d1, d2)
					divShape := shapes.Make(tc.dt, d0)      // mode DIV (param1 = d1*d2)
					modShape := shapes.Make(tc.dt, d2)      // mode MOD (param1 = d2)
					dmShape := shapes.Make(tc.dt, d1)       // mode DIV_MOD (param1 = d2, param2 = d1)
					scalarShape := shapes.Make(tc.dt, 1)    // mode SCALAR

					xVals := make([]float64, n)
					for i := range xVals {
						xVals[i] = float64((i*7+3)%17-8) * 0.25
					}
					divVals := make([]float64, d0)
					for i := range divVals {
						divVals[i] = float64(i+1) * 0.125
					}
					modVals := make([]float64, d2)
					for i := range modVals {
						modVals[i] = float64((i%5)+1) * 0.25
					}
					dmVals := make([]float64, d1)
					for i := range dmVals {
						dmVals[i] = float64(i%4-1) * 0.5
					}
					scVals := []float64{0.5}

					bldr := b.Builder("elemvm_vec_float")
					fn := bldr.Main()
					pX, err := fn.Parameter("x", xShape, nil)
					if err != nil {
						t.Fatal(err)
					}
					pDiv, err := fn.Parameter("div", divShape, nil)
					if err != nil {
						t.Fatal(err)
					}
					pMod, err := fn.Parameter("mod", modShape, nil)
					if err != nil {
						t.Fatal(err)
					}
					pDM, err := fn.Parameter("dm", dmShape, nil)
					if err != nil {
						t.Fatal(err)
					}
					pSc, err := fn.Parameter("sc", scalarShape, nil)
					if err != nil {
						t.Fatal(err)
					}

					bDiv, err := fn.BroadcastInDim(pDiv, xShape, []int{0})
					if err != nil {
						t.Fatal(err)
					}
					bMod, err := fn.BroadcastInDim(pMod, xShape, []int{2})
					if err != nil {
						t.Fatal(err)
					}
					bDM, err := fn.BroadcastInDim(pDM, xShape, []int{1})
					if err != nil {
						t.Fatal(err)
					}
					bSc, err := fn.BroadcastInDim(pSc, xShape, []int{0})
					if err != nil {
						t.Fatal(err)
					}

					t1, err := fn.Mul(pX, bMod)
					if err != nil {
						t.Fatal(err)
					}
					t2, err := fn.Add(t1, bDiv)
					if err != nil {
						t.Fatal(err)
					}
					t3, err := fn.Sub(t2, bDM)
					if err != nil {
						t.Fatal(err)
					}
					t4, err := fn.Mul(t3, bSc)
					if err != nil {
						t.Fatal(err)
					}
					outVal, err := fn.Tanh(t4)
					if err != nil {
						t.Fatal(err)
					}
					zeroConst, err := fn.Constant(floatSliceForDType(tc.dt, []float64{0}), 1)
					if err != nil {
						t.Fatal(err)
					}
					bZero, err := fn.BroadcastInDim(zeroConst, xShape, []int{0})
					if err != nil {
						t.Fatal(err)
					}
					outMask, err := fn.GreaterThan(outVal, bZero)
					if err != nil {
						t.Fatal(err)
					}

					if err := fn.Return([]compute.Value{outVal, outMask}, nil); err != nil {
						t.Fatal(err)
					}
					exec, err := bldr.Compile()
					if err != nil {
						t.Fatalf("Compile failed: %+v", err)
					}
					defer exec.Finalize()

					cuExec := exec.(*Executable)
					if len(cuExec.mainFn.fusedElemVM) == 0 {
						t.Fatalf("expected ElemVM fusion to fire")
					}

					// Run twice to exercise CUDA Graph capture + replay.
					for run := range 2 {
						inX, err := b.BufferFromFlatData(0, floatSliceForDType(tc.dt, xVals), xShape)
						if err != nil {
							t.Fatal(err)
						}
						inDiv, err := b.BufferFromFlatData(0, floatSliceForDType(tc.dt, divVals), divShape)
						if err != nil {
							t.Fatal(err)
						}
						inMod, err := b.BufferFromFlatData(0, floatSliceForDType(tc.dt, modVals), modShape)
						if err != nil {
							t.Fatal(err)
						}
						inDM, err := b.BufferFromFlatData(0, floatSliceForDType(tc.dt, dmVals), dmShape)
						if err != nil {
							t.Fatal(err)
						}
						inSc, err := b.BufferFromFlatData(0, floatSliceForDType(tc.dt, scVals), scalarShape)
						if err != nil {
							t.Fatal(err)
						}
						outs, err := exec.Execute([]compute.Buffer{inX, inDiv, inMod, inDM, inSc}, []bool{true, false, false, false, false}, 0)
						if err != nil {
							t.Fatalf("run %d Execute failed: %+v", run, err)
						}
						gotF64 := bufferToFloat64s(t, outs[0])
						gotMask := make([]bool, n)
						if err := outs[1].ToFlatData(gotMask); err != nil {
							t.Fatal(err)
						}
						_ = inDiv.Finalize()
						_ = inMod.Finalize()
						_ = inDM.Finalize()
						_ = inSc.Finalize()
						_ = outs[0].Finalize()
						_ = outs[1].Finalize()

						for i := range n {
							i0 := i / (d1 * d2)
							i1 := (i / d2) % d1
							i2 := i % d2
							want := math.Tanh(((xVals[i]*modVals[i2] + divVals[i0]) - dmVals[i1]) * scVals[0])
							if math.Abs(gotF64[i]-want) > tc.tol {
								t.Fatalf("run %d idx %d: got %v, want %v (tol %v)", run, i, gotF64[i], want, tc.tol)
							}
							wantMask := want > 0
							if math.Abs(want) > tc.tol && gotMask[i] != wantMask {
								t.Fatalf("run %d idx %d mask: got %v, want %v (val=%v)", run, i, gotMask[i], wantMask, want)
							}
						}
					}
				})
			}
		}
	})

	// Test all 8 integer domains (i8, i16, i32, i64, u8, u16, u32, u64) with vectorized n = 1024.
	t.Run("IntDomains", func(t *testing.T) {
		intDTypes := []dtypes.DType{
			dtypes.Int8, dtypes.Int16, dtypes.Int32, dtypes.Int64,
			dtypes.Uint8, dtypes.Uint16, dtypes.Uint32, dtypes.Uint64,
		}
		for _, dt := range intDTypes {
			t.Run(dt.String(), func(t *testing.T) {
				d0, d1 := 64, 16 // 1024 elements, mod param1=16 divisible by 4 and 2
				n := d0 * d1
				xShape := shapes.Make(dt, d0, d1)
				modShape := shapes.Make(dt, d1)

				bldr := b.Builder("elemvm_vec_int")
				fn := bldr.Main()
				pA, err := fn.Parameter("a", xShape, nil)
				if err != nil {
					t.Fatal(err)
				}
				pB, err := fn.Parameter("b", modShape, nil)
				if err != nil {
					t.Fatal(err)
				}
				bB, err := fn.BroadcastInDim(pB, xShape, []int{1})
				if err != nil {
					t.Fatal(err)
				}
				sum, err := fn.Add(pA, bB)
				if err != nil {
					t.Fatal(err)
				}
				xored, err := fn.BitwiseXor(sum, bB)
				if err != nil {
					t.Fatal(err)
				}
				out, err := fn.Add(xored, pA)
				if err != nil {
					t.Fatal(err)
				}
				if err := fn.Return([]compute.Value{out}, nil); err != nil {
					t.Fatal(err)
				}
				exec, err := bldr.Compile()
				if err != nil {
					t.Fatalf("Compile failed: %+v", err)
				}
				defer exec.Finalize()

				aFlat, bFlat, wantFlat := makeIntVecTestData(dt, n, d1)
				inA, err := b.BufferFromFlatData(0, aFlat, xShape)
				if err != nil {
					t.Fatal(err)
				}
				defer func() { _ = inA.Finalize() }()
				inB, err := b.BufferFromFlatData(0, bFlat, modShape)
				if err != nil {
					t.Fatal(err)
				}
				defer func() { _ = inB.Finalize() }()

				outs, err := exec.Execute([]compute.Buffer{inA, inB}, nil, 0)
				if err != nil {
					t.Fatalf("Execute failed: %+v", err)
				}
				defer func() { _ = outs[0].Finalize() }()
				verifyIntFlatEqual(t, dt, outs[0], wantFlat)
			})
		}
	})
}

func TestFuseDecomposedNormAllFloatDTypes(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	for _, tc := range []struct {
		dt  dtypes.DType
		tol float64
	}{
		{dtypes.Float32, 1e-5},
		{dtypes.Float64, 1e-11},
		{dtypes.Float16, 2e-2},
		{dtypes.BFloat16, 5e-2},
	} {
		for _, mode := range []string{"l2_plain", "l2_scaled", "l2_implicit_bcast", "rms_mul_invD_gamma", "rms_implicit_gamma", "rms_div_D_no_gamma"} {
			for _, cols := range []int{128, 13} { // 128 -> warp vec4/vec8; 13 -> scalar fallback
				t.Run(fmt.Sprintf("%s_%s_D%d", tc.dt, mode, cols), func(t *testing.T) {
					rows := 16
					xShape := shapes.Make(tc.dt, 4, 4, cols)
					eps := 1e-6
					scale := 0.08838834764831845 // 1/sqrt(128)
					isImplicit := mode == "l2_implicit_bcast" || mode == "rms_implicit_gamma"
					hasGamma := mode == "rms_mul_invD_gamma" || mode == "rms_implicit_gamma"
					isRMS := hasGamma || mode == "rms_div_D_no_gamma"

					xVals := make([]float64, rows*cols)
					for i := range xVals {
						xVals[i] = float64((i*11+5)%23-11) * 0.25
					}
					gammaVals := make([]float64, cols)
					for c := range gammaVals {
						gammaVals[c] = 0.75 + float64(c%7)*0.1
					}

					bldr := b.Builder("decomposed_norm")
					fn := bldr.Main()
					pX, err := fn.Parameter("x", xShape, nil)
					if err != nil {
						t.Fatal(err)
					}
					var pGamma compute.Value
					if hasGamma {
						pGamma, err = fn.Parameter("gamma", shapes.Make(tc.dt, cols), nil)
						if err != nil {
							t.Fatal(err)
						}
					}

					sq, err := fn.Mul(pX, pX)
					if err != nil {
						t.Fatal(err)
					}
					stat, err := fn.ReduceSum(sq, 2)
					if err != nil {
						t.Fatal(err)
					}
					if hasGamma {
						invDConst, err := fn.Constant(floatSliceForDType(tc.dt, []float64{1.0 / float64(cols)}))
						if err != nil {
							t.Fatal(err)
						}
						var invDVal compute.Value = invDConst
						if !isImplicit {
							invDVal, err = fn.BroadcastInDim(invDConst, shapes.Make(tc.dt, 4, 4), nil)
							if err != nil {
								t.Fatal(err)
							}
						}
						stat, err = fn.Mul(stat, invDVal)
						if err != nil {
							t.Fatal(err)
						}
					} else if mode == "rms_div_D_no_gamma" {
						dConst, err := fn.Constant(floatSliceForDType(tc.dt, []float64{float64(cols)}))
						if err != nil {
							t.Fatal(err)
						}
						dBcast, err := fn.BroadcastInDim(dConst, shapes.Make(tc.dt, 4, 4), nil)
						if err != nil {
							t.Fatal(err)
						}
						stat, err = fn.Div(stat, dBcast)
						if err != nil {
							t.Fatal(err)
						}
					}
					// ReduceAndKeep-style Reshape([4, 4, 1]).
					kept, err := fn.Reshape(stat, 4, 4, 1)
					if err != nil {
						t.Fatal(err)
					}
					epsConst, err := fn.Constant(floatSliceForDType(tc.dt, []float64{eps}))
					if err != nil {
						t.Fatal(err)
					}
					var epsVal compute.Value = epsConst
					if !isImplicit {
						epsVal, err = fn.BroadcastInDim(epsConst, shapes.Make(tc.dt, 4, 4, 1), nil)
						if err != nil {
							t.Fatal(err)
						}
					}
					added, err := fn.Add(kept, epsVal)
					if err != nil {
						t.Fatal(err)
					}
					rsq, err := fn.Rsqrt(added)
					if err != nil {
						t.Fatal(err)
					}
					var rsqVal compute.Value = rsq
					if !isImplicit {
						rsqVal, err = fn.BroadcastInDim(rsq, xShape, []int{0, 1, 2})
						if err != nil {
							t.Fatal(err)
						}
					}
					out, err := fn.Mul(pX, rsqVal)
					if err != nil {
						t.Fatal(err)
					}
					if mode == "l2_scaled" || mode == "l2_implicit_bcast" {
						scConst, err := fn.Constant(floatSliceForDType(tc.dt, []float64{scale}))
						if err != nil {
							t.Fatal(err)
						}
						var scVal compute.Value = scConst
						if !isImplicit {
							scVal, err = fn.BroadcastInDim(scConst, xShape, nil)
							if err != nil {
								t.Fatal(err)
							}
						}
						out, err = fn.Mul(out, scVal)
						if err != nil {
							t.Fatal(err)
						}
					} else if hasGamma {
						var gVal compute.Value = pGamma
						if isImplicit {
							gVal, err = fn.Reshape(pGamma, 1, 1, cols)
							if err != nil {
								t.Fatal(err)
							}
						} else {
							gVal, err = fn.BroadcastInDim(pGamma, xShape, []int{2})
							if err != nil {
								t.Fatal(err)
							}
						}
						out, err = fn.Mul(out, gVal)
						if err != nil {
							t.Fatal(err)
						}
					}

					if err := fn.Return([]compute.Value{out}, nil); err != nil {
						t.Fatal(err)
					}
					exec, err := bldr.Compile()
					if err != nil {
						t.Fatalf("Compile failed: %+v", err)
					}
					defer exec.Finalize()

					// Verify FuseDecomposedNorm actually rewrote the chain to a single OpTypeFusedLayerNorm.
					cuExec := exec.(*Executable)
					foundLN := false
					for step, node := range cuExec.mainFn.nodes {
						if !cuExec.mainFn.live[step] {
							continue
						}
						if node.opType == compute.OpTypeReduceSum {
							t.Fatalf("expected ReduceSum to be fused into FusedLayerNorm, still live!")
						}
						if node.opType == compute.OpTypeFusedLayerNorm {
							p := node.data.(fusedLayerNormParams)
							foundLN = true
							switch mode {
							case "l2_plain":
								if !p.IsL2Norm || p.HasOutputScale || p.HasGamma {
									t.Fatalf("unexpected params for %s: %+v", mode, p)
								}
							case "l2_scaled", "l2_implicit_bcast":
								if !p.IsL2Norm || !p.HasOutputScale || p.HasGamma {
									t.Fatalf("unexpected params for %s: %+v", mode, p)
								}
							case "rms_mul_invD_gamma", "rms_implicit_gamma":
								if p.IsL2Norm || !p.IsRMSNorm || !p.HasGamma {
									t.Fatalf("unexpected params for %s: %+v", mode, p)
								}
							case "rms_div_D_no_gamma":
								if p.IsL2Norm || !p.IsRMSNorm || p.HasGamma {
									t.Fatalf("unexpected params for %s: %+v", mode, p)
								}
							}
						}
					}
					if !foundLN {
						t.Fatalf("FuseDecomposedNorm did not rewrite %s (%s, D=%d) to FusedLayerNorm", mode, tc.dt, cols)
					}

					// Execute twice (CUDA Graph capture + replay) and verify numerically.
					for run := range 2 {
						inX, err := b.BufferFromFlatData(0, floatSliceForDType(tc.dt, xVals), xShape)
						if err != nil {
							t.Fatal(err)
						}
						inputs := []compute.Buffer{inX}
						donate := []bool{true}
						var inG compute.Buffer
						if hasGamma {
							inG, err = b.BufferFromFlatData(0, floatSliceForDType(tc.dt, gammaVals), shapes.Make(tc.dt, cols))
							if err != nil {
								t.Fatal(err)
							}
							inputs = append(inputs, inG)
							donate = append(donate, false)
						}
						outs, err := exec.Execute(inputs, donate, 0)
						if err != nil {
							t.Fatalf("run %d Execute failed: %+v", run, err)
						}
						got := bufferToFloat64s(t, outs[0])
						_ = outs[0].Finalize()
						if inG != nil {
							_ = inG.Finalize()
						}

						for r := range rows {
							sqSum := 0.0
							for c := range cols {
								v := xVals[r*cols+c]
								sqSum += v * v
							}
							denom := sqSum
							if isRMS {
								denom /= float64(cols)
							}
							invStd := 1.0 / math.Sqrt(denom+eps)
							for c := range cols {
								want := xVals[r*cols+c] * invStd
								if mode == "l2_scaled" || mode == "l2_implicit_bcast" {
									want *= scale
								} else if hasGamma {
									want *= gammaVals[c]
								}
								idx := r*cols + c
								if math.Abs(got[idx]-want) > tc.tol {
									t.Fatalf("run %d row %d col %d: got %v, want %v (tol %v)", run, r, c, got[idx], want, tc.tol)
								}
							}
						}
					}
				})
			}
		}
	}
}

func TestElemVMReduceWarpAndWarpVecAllDomains(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	// Float domains: redSize=128 (warp_vec) and redSize=77 (looping warp).
	for _, tc := range []struct {
		dt  dtypes.DType
		tol float64
	}{
		{dtypes.Float32, 1e-4},
		{dtypes.Float64, 1e-10},
		{dtypes.Float16, 1e-1},
		{dtypes.BFloat16, 2e-1},
	} {
		for _, cols := range []int{128, 77} {
			t.Run(fmt.Sprintf("%s_cols%d", tc.dt, cols), func(t *testing.T) {
				rows := 16
				xShape := shapes.Make(tc.dt, rows, cols)
				xVals := make([]float64, rows*cols)
				for i := range xVals {
					xVals[i] = float64((i*3+1)%11-5) * 0.125
				}

				bldr := b.Builder("elemvm_red_float")
				fn := bldr.Main()
				pX, err := fn.Parameter("x", xShape, nil)
				if err != nil {
					t.Fatal(err)
				}
				sq, err := fn.Mul(pX, pX)
				if err != nil {
					t.Fatal(err)
				}
				added, err := fn.Add(sq, pX)
				if err != nil {
					t.Fatal(err)
				}
				red, err := fn.ReduceSum(added, 1)
				if err != nil {
					t.Fatal(err)
				}
				if err := fn.Return([]compute.Value{red}, nil); err != nil {
					t.Fatal(err)
				}
				exec, err := bldr.Compile()
				if err != nil {
					t.Fatalf("Compile failed: %+v", err)
				}
				defer exec.Finalize()

				cuExec := exec.(*Executable)
				if len(cuExec.mainFn.fusedElemVMReduce) == 0 {
					t.Fatalf("expected FuseElemVMReduce to fire")
				}

				inX, err := b.BufferFromFlatData(0, floatSliceForDType(tc.dt, xVals), xShape)
				if err != nil {
					t.Fatal(err)
				}
				defer func() { _ = inX.Finalize() }()
				outs, err := exec.Execute([]compute.Buffer{inX}, nil, 0)
				if err != nil {
					t.Fatalf("Execute failed: %+v", err)
				}
				defer func() { _ = outs[0].Finalize() }()
				got := bufferToFloat64s(t, outs[0])
				for r := range rows {
					want := 0.0
					for c := range cols {
						v := xVals[r*cols+c]
						want += v*v + v
					}
					if math.Abs(got[r]-want) > tc.tol {
						t.Fatalf("row %d: got %v, want %v (tol %v)", r, got[r], want, tc.tol)
					}
				}
			})
		}
	}

	// All 8 integer domains: redSize=64 (warp_vec) and redSize=45 (looping warp), ReduceMax + ReduceSum.
	for _, dt := range []dtypes.DType{
		dtypes.Int8, dtypes.Int16, dtypes.Int32, dtypes.Int64,
		dtypes.Uint8, dtypes.Uint16, dtypes.Uint32, dtypes.Uint64,
	} {
		for _, cols := range []int{64, 45} {
			t.Run(fmt.Sprintf("%s_cols%d", dt, cols), func(t *testing.T) {
				rows := 16
				xShape := shapes.Make(dt, rows, cols)
				bldr := b.Builder("elemvm_red_int")
				fn := bldr.Main()
				pX, err := fn.Parameter("x", xShape, nil)
				if err != nil {
					t.Fatal(err)
				}
				doubled, err := fn.Add(pX, pX)
				if err != nil {
					t.Fatal(err)
				}
				red, err := fn.ReduceMax(doubled, 1)
				if err != nil {
					t.Fatal(err)
				}
				if err := fn.Return([]compute.Value{red}, nil); err != nil {
					t.Fatal(err)
				}
				exec, err := bldr.Compile()
				if err != nil {
					t.Fatalf("Compile failed: %+v", err)
				}
				defer exec.Finalize()

				inFlat, wantMax := makeIntReduceMaxTestData(dt, rows, cols)
				inX, err := b.BufferFromFlatData(0, inFlat, xShape)
				if err != nil {
					t.Fatal(err)
				}
				defer func() { _ = inX.Finalize() }()
				outs, err := exec.Execute([]compute.Buffer{inX}, nil, 0)
				if err != nil {
					t.Fatalf("Execute failed: %+v", err)
				}
				defer func() { _ = outs[0].Finalize() }()
				verifyIntFlatEqual(t, dt, outs[0], wantMax)
			})
		}
	}
}

func floatSliceForDType(dt dtypes.DType, vals []float64) any {
	switch dt {
	case dtypes.Float32:
		out := make([]float32, len(vals))
		for i, v := range vals {
			out[i] = float32(v)
		}
		return out
	case dtypes.Float64:
		out := make([]float64, len(vals))
		copy(out, vals)
		return out
	case dtypes.Float16:
		out := make([]float16.Float16, len(vals))
		for i, v := range vals {
			out[i] = float16.FromFloat32(float32(v))
		}
		return out
	case dtypes.BFloat16:
		out := make([]bfloat16.BFloat16, len(vals))
		for i, v := range vals {
			out[i] = bfloat16.FromFloat32(float32(v))
		}
		return out
	default:
		panic("unsupported float dtype: " + dt.String())
	}
}

func bufferToFloat64s(t *testing.T, buf compute.Buffer) []float64 {
	t.Helper()
	sh, err := buf.Shape()
	if err != nil {
		t.Fatal(err)
	}
	n := sh.Size()
	out := make([]float64, n)
	switch sh.DType {
	case dtypes.Float32:
		tmp := make([]float32, n)
		if err := buf.ToFlatData(tmp); err != nil {
			t.Fatal(err)
		}
		for i, v := range tmp {
			out[i] = float64(v)
		}
	case dtypes.Float64:
		if err := buf.ToFlatData(out); err != nil {
			t.Fatal(err)
		}
	case dtypes.Float16:
		tmp := make([]float16.Float16, n)
		if err := buf.ToFlatData(tmp); err != nil {
			t.Fatal(err)
		}
		for i, v := range tmp {
			out[i] = float64(v.Float32())
		}
	case dtypes.BFloat16:
		tmp := make([]bfloat16.BFloat16, n)
		if err := buf.ToFlatData(tmp); err != nil {
			t.Fatal(err)
		}
		for i, v := range tmp {
			out[i] = float64(v.Float32())
		}
	default:
		t.Fatalf("unexpected dtype %s", sh.DType)
	}
	return out
}

func makeIntVecTestData(dt dtypes.DType, n, d1 int) (aFlat, bFlat, wantFlat any) {
	switch dt {
	case dtypes.Int8:
		a, bv, w := make([]int8, n), make([]int8, d1), make([]int8, n)
		for i := range bv {
			bv[i] = int8(i - 5)
		}
		for i := range a {
			a[i] = int8((i*7)%31 - 15)
			bi := bv[i%d1]
			w[i] = ((a[i] + bi) ^ bi) + a[i]
		}
		return a, bv, w
	case dtypes.Int16:
		a, bv, w := make([]int16, n), make([]int16, d1), make([]int16, n)
		for i := range bv {
			bv[i] = int16(i*3 - 10)
		}
		for i := range a {
			a[i] = int16((i*13)%200 - 100)
			bi := bv[i%d1]
			w[i] = ((a[i] + bi) ^ bi) + a[i]
		}
		return a, bv, w
	case dtypes.Int32:
		a, bv, w := make([]int32, n), make([]int32, d1), make([]int32, n)
		for i := range bv {
			bv[i] = int32(i*17 - 40)
		}
		for i := range a {
			a[i] = int32((i*29)%500 - 250)
			bi := bv[i%d1]
			w[i] = ((a[i] + bi) ^ bi) + a[i]
		}
		return a, bv, w
	case dtypes.Int64:
		a, bv, w := make([]int64, n), make([]int64, d1), make([]int64, n)
		for i := range bv {
			bv[i] = int64(i*101 - 500)
		}
		for i := range a {
			a[i] = int64((i*53)%1000 - 500)
			bi := bv[i%d1]
			w[i] = ((a[i] + bi) ^ bi) + a[i]
		}
		return a, bv, w
	case dtypes.Uint8:
		a, bv, w := make([]uint8, n), make([]uint8, d1), make([]uint8, n)
		for i := range bv {
			bv[i] = uint8(i + 3)
		}
		for i := range a {
			a[i] = uint8((i * 7) % 60)
			bi := bv[i%d1]
			w[i] = ((a[i] + bi) ^ bi) + a[i]
		}
		return a, bv, w
	case dtypes.Uint16:
		a, bv, w := make([]uint16, n), make([]uint16, d1), make([]uint16, n)
		for i := range bv {
			bv[i] = uint16(i*5 + 1)
		}
		for i := range a {
			a[i] = uint16((i * 19) % 1000)
			bi := bv[i%d1]
			w[i] = ((a[i] + bi) ^ bi) + a[i]
		}
		return a, bv, w
	case dtypes.Uint32:
		a, bv, w := make([]uint32, n), make([]uint32, d1), make([]uint32, n)
		for i := range bv {
			bv[i] = uint32(i*11 + 7)
		}
		for i := range a {
			a[i] = uint32((i * 37) % 5000)
			bi := bv[i%d1]
			w[i] = ((a[i] + bi) ^ bi) + a[i]
		}
		return a, bv, w
	case dtypes.Uint64:
		a, bv, w := make([]uint64, n), make([]uint64, d1), make([]uint64, n)
		for i := range bv {
			bv[i] = uint64(i*23 + 9)
		}
		for i := range a {
			a[i] = uint64((i * 41) % 9000)
			bi := bv[i%d1]
			w[i] = ((a[i] + bi) ^ bi) + a[i]
		}
		return a, bv, w
	default:
		panic("unexpected int dtype: " + dt.String())
	}
}

func makeIntReduceMaxTestData(dt dtypes.DType, rows, cols int) (inFlat, wantFlat any) {
	n := rows * cols
	switch dt {
	case dtypes.Int8:
		in, w := make([]int8, n), make([]int8, rows)
		for r := range rows {
			mx := int8(-128)
			for c := range cols {
				v := int8(((r*17+c*7)%41) - 20)
				in[r*cols+c] = v
				if 2*v > mx {
					mx = 2 * v
				}
			}
			w[r] = mx
		}
		return in, w
	case dtypes.Int16:
		in, w := make([]int16, n), make([]int16, rows)
		for r := range rows {
			mx := int16(-32768)
			for c := range cols {
				v := int16(((r*19+c*11)%201) - 100)
				in[r*cols+c] = v
				if 2*v > mx {
					mx = 2 * v
				}
			}
			w[r] = mx
		}
		return in, w
	case dtypes.Int32:
		in, w := make([]int32, n), make([]int32, rows)
		for r := range rows {
			mx := int32(math.MinInt32)
			for c := range cols {
				v := int32(((r*23+c*13)%1001) - 500)
				in[r*cols+c] = v
				if 2*v > mx {
					mx = 2 * v
				}
			}
			w[r] = mx
		}
		return in, w
	case dtypes.Int64:
		in, w := make([]int64, n), make([]int64, rows)
		for r := range rows {
			mx := int64(math.MinInt64)
			for c := range cols {
				v := int64(((r*29+c*17)%2001) - 1000)
				in[r*cols+c] = v
				if 2*v > mx {
					mx = 2 * v
				}
			}
			w[r] = mx
		}
		return in, w
	case dtypes.Uint8:
		in, w := make([]uint8, n), make([]uint8, rows)
		for r := range rows {
			var mx uint8
			for c := range cols {
				v := uint8((r*13 + c*7) % 60)
				in[r*cols+c] = v
				if 2*v > mx {
					mx = 2 * v
				}
			}
			w[r] = mx
		}
		return in, w
	case dtypes.Uint16:
		in, w := make([]uint16, n), make([]uint16, rows)
		for r := range rows {
			var mx uint16
			for c := range cols {
				v := uint16((r*19 + c*11) % 500)
				in[r*cols+c] = v
				if 2*v > mx {
					mx = 2 * v
				}
			}
			w[r] = mx
		}
		return in, w
	case dtypes.Uint32:
		in, w := make([]uint32, n), make([]uint32, rows)
		for r := range rows {
			var mx uint32
			for c := range cols {
				v := uint32((r*23 + c*13) % 5000)
				in[r*cols+c] = v
				if 2*v > mx {
					mx = 2 * v
				}
			}
			w[r] = mx
		}
		return in, w
	case dtypes.Uint64:
		in, w := make([]uint64, n), make([]uint64, rows)
		for r := range rows {
			var mx uint64
			for c := range cols {
				v := uint64((r*29 + c*17) % 10000)
				in[r*cols+c] = v
				if 2*v > mx {
					mx = 2 * v
				}
			}
			w[r] = mx
		}
		return in, w
	default:
		panic("unexpected int dtype: " + dt.String())
	}
}

func verifyIntFlatEqual(t *testing.T, dt dtypes.DType, buf compute.Buffer, wantAny any) {
	t.Helper()
	switch want := wantAny.(type) {
	case []int8:
		got := make([]int8, len(want))
		if err := buf.ToFlatData(got); err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s[%d]: got %d, want %d", dt, i, got[i], want[i])
			}
		}
	case []int16:
		got := make([]int16, len(want))
		if err := buf.ToFlatData(got); err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s[%d]: got %d, want %d", dt, i, got[i], want[i])
			}
		}
	case []int32:
		got := make([]int32, len(want))
		if err := buf.ToFlatData(got); err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s[%d]: got %d, want %d", dt, i, got[i], want[i])
			}
		}
	case []int64:
		got := make([]int64, len(want))
		if err := buf.ToFlatData(got); err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s[%d]: got %d, want %d", dt, i, got[i], want[i])
			}
		}
	case []uint8:
		got := make([]uint8, len(want))
		if err := buf.ToFlatData(got); err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s[%d]: got %d, want %d", dt, i, got[i], want[i])
			}
		}
	case []uint16:
		got := make([]uint16, len(want))
		if err := buf.ToFlatData(got); err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s[%d]: got %d, want %d", dt, i, got[i], want[i])
			}
		}
	case []uint32:
		got := make([]uint32, len(want))
		if err := buf.ToFlatData(got); err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s[%d]: got %d, want %d", dt, i, got[i], want[i])
			}
		}
	case []uint64:
		got := make([]uint64, len(want))
		if err := buf.ToFlatData(got); err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s[%d]: got %d, want %d", dt, i, got[i], want[i])
			}
		}
	default:
		t.Fatalf("unexpected slice type %T", wantAny)
	}
}
