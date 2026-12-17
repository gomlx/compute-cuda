// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func conv2dNCHWReference(
	inF64, kF64 []float64,
	B, cIn, iH, iW, cOut, oH, oW, kH, kW, sH, sW, pH, pW, inDilH, inDilW, kDilH, kDilW, gc int,
) []float64 {
	out := make([]float64, B*cOut*oH*oW)
	cInG := cIn / gc
	cOutG := cOut / gc
	dilH := (iH-1)*inDilH + 1
	dilW := (iW-1)*inDilW + 1
	for b := range B {
		for g := range gc {
			for coLocal := range cOutG {
				co := g*cOutG + coLocal
				for oh := range oH {
					for ow := range oW {
						var sum float64
						for ciLocal := range cInG {
							ci := g*cInG + ciLocal
							for kh := range kH {
								posH := oh*sH + kh*kDilH - pH
								if posH < 0 || posH >= dilH || posH%inDilH != 0 {
									continue
								}
								ih := posH / inDilH
								for kw := range kW {
									posW := ow*sW + kw*kDilW - pW
									if posW < 0 || posW >= dilW || posW%inDilW != 0 {
										continue
									}
									iw := posW / inDilW
									inIdx := ((b*cIn+ci)*iH+ih)*iW + iw
									kIdx := ((co*cInG+ciLocal)*kH+kh)*kW + kw
									sum += inF64[inIdx] * kF64[kIdx]
								}
							}
						}
						out[((b*cOut+co)*oH+oh)*oW+ow] = sum
					}
				}
			}
		}
	}
	return out
}

func TestConv2DNCHWFastPaths(t *testing.T) {
	for _, cfg := range []string{"notf32", "notf32,nocudnn"} {
		t.Run("cfg="+cfg, func(t *testing.T) {
			b, err := New(cfg)
			if err != nil {
				t.Skipf("skipping CUDA test: %v", err)
			}
			defer b.Finalize()

			type tc struct {
				name           string
				dt             dtypes.DType
				B, cIn, iH, iW int
				cOut, kH, kW   int
				sH, sW         int
				pHLow, pHHigh  int
				pWLow, pWHigh  int
				inDilH, inDilW int
				kDilH, kDilW   int
				gc             int
			}
			cases := []tc{
				{"1x1_Spatial_F32", dtypes.Float32, 4, 32, 1, 1, 16, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1},
				{"1x1_Pointwise_B4_F32", dtypes.Float32, 4, 24, 14, 14, 48, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1},
				{"1x1_Pointwise_B1_F16", dtypes.Float16, 1, 16, 16, 16, 32, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1},
				{"1x1_Pointwise_B2_BF16", dtypes.BFloat16, 2, 16, 12, 12, 24, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1},
				{"3x3_S1_SymPad_F32", dtypes.Float32, 2, 12, 18, 18, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
				{"3x3_S2_AsymPad_F32", dtypes.Float32, 2, 8, 28, 28, 16, 3, 3, 2, 2, 0, 1, 0, 1, 1, 1, 1, 1, 1},
				{"4x4_S4_Stem_F16", dtypes.Float16, 2, 3, 32, 32, 16, 4, 4, 4, 4, 0, 0, 0, 0, 1, 1, 1, 1, 1},
				{"3x3_Dil2_F32", dtypes.Float32, 2, 8, 16, 16, 12, 3, 3, 1, 1, 2, 2, 2, 2, 1, 1, 2, 2, 1},
				{"3x3_Grouped4_F32", dtypes.Float32, 2, 16, 12, 12, 24, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4},
				{"3x3_F64", dtypes.Float64, 2, 4, 10, 10, 6, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
				{"Transpose2x2_InDil2_F32", dtypes.Float32, 2, 12, 14, 14, 8, 2, 2, 1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1},
				{"Transpose4x4_InDil2_F16", dtypes.Float16, 2, 8, 8, 8, 6, 4, 4, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 1},
			}

			axes := compute.ConvolveAxesConfig{
				InputBatch: 0, InputChannels: 1, InputSpatial: []int{2, 3},
				KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2, 3},
				OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2, 3},
			}

			for _, c := range cases {
				t.Run(c.name, func(t *testing.T) {
					effIH := (c.iH-1)*c.inDilH + 1
					effIW := (c.iW-1)*c.inDilW + 1
					effKH := (c.kH-1)*c.kDilH + 1
					effKW := (c.kW-1)*c.kDilW + 1
					oH := (effIH+c.pHLow+c.pHHigh-effKH)/c.sH + 1
					oW := (effIW+c.pWLow+c.pWHigh-effKW)/c.sW + 1

					inShape := shapes.Make(c.dt, c.B, c.cIn, c.iH, c.iW)
					kShape := shapes.Make(c.dt, c.cOut, c.cIn/c.gc, c.kH, c.kW)

					inF64 := make([]float64, inShape.Size())
					for i := range inF64 {
						inF64[i] = float64((i%19)-9) * 0.125
					}
					kF64 := make([]float64, kShape.Size())
					for i := range kF64 {
						kF64[i] = float64((i%17)-8) * 0.125
					}

					want := conv2dNCHWReference(inF64, kF64,
						c.B, c.cIn, c.iH, c.iW, c.cOut, oH, oW, c.kH, c.kW,
						c.sH, c.sW, c.pHLow, c.pWLow, c.inDilH, c.inDilW, c.kDilH, c.kDilW, c.gc)

					builder := b.Builder(c.name)
					fn := builder.Main()
					xVal, err := fn.Parameter("x", inShape, nil)
					if err != nil {
						t.Fatalf("Parameter x: %+v", err)
					}
					kVal, err := fn.Parameter("k", kShape, nil)
					if err != nil {
						t.Fatalf("Parameter k: %+v", err)
					}
					outVal, err := fn.ConvGeneral(
						xVal, kVal, axes,
						[]int{c.sH, c.sW},
						[][2]int{{c.pHLow, c.pHHigh}, {c.pWLow, c.pWHigh}},
						[]int{c.inDilH, c.inDilW},
						[]int{c.kDilH, c.kDilW},
						c.gc, 1,
					)
					if err != nil {
						t.Fatalf("ConvGeneral: %+v", err)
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
						t.Fatalf("BufferFromFlatData in: %+v", err)
					}
					defer inBuf.Finalize()
					kBuf, err := b.BufferFromFlatData(0, conv1dMakeTypedFlat(c.dt, kF64), kShape)
					if err != nil {
						t.Fatalf("BufferFromFlatData k: %+v", err)
					}
					defer kBuf.Finalize()

					// Run twice to exercise CUDA Graph capture + replay.
					for run := range 2 {
						outs, err := exec.Execute([]compute.Buffer{inBuf, kBuf}, nil, 0)
						if err != nil {
							t.Fatalf("run %d Execute: %+v", run, err)
						}
						got := conv1dReadFloat64(t, outs[0])
						outs[0].Finalize()

						tol := 1e-3
						switch c.dt {
						case dtypes.Float64:
							tol = 1e-10
						case dtypes.Float16:
							tol = 3e-2
						case dtypes.BFloat16:
							tol = 2e-1
						}
						for i := range want {
							diff := math.Abs(got[i] - want[i])
							if diff > tol {
								t.Fatalf("run %d mismatch at %d: got %v, want %v (diff=%v > tol=%v)", run, i, got[i], want[i], diff, tol)
							}
						}
					}
				})
			}
		})
	}
}

func TestConv2DNCHWAndDotGeneralInt32Tiled(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()

	axes := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 1, InputSpatial: []int{2, 3},
		KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2, 3},
		OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2, 3},
	}

	type convCase struct {
		name              string
		B, cIn, iH, iW    int
		cOut, kH, kW      int
		sH, sW            int
		pHLo, pHHi        int
		pWLo, pWHi        int
	}
	cases := []convCase{
		// 1x1 pointwise exercising 32x32 tile (cOut=29 <= 48) and 64x64 tile (cOut=71, outHW=81 > 48)
		{"1x1_Tile32", 2, 19, 6, 7, 29, 1, 1, 1, 1, 0, 0, 0, 0},
		{"1x1_Tile64", 2, 35, 9, 9, 71, 1, 1, 1, 1, 0, 0, 0, 0},
		// 3x3 im2col + gemm_strided_i32 exercising both tile sizes & asymmetric padding + stride 2
		{"3x3_S1_Tile64", 2, 17, 10, 9, 67, 3, 3, 1, 1, 1, 1, 1, 1},
		{"3x3_S2_AsymPad_Tile32", 2, 11, 12, 13, 25, 3, 3, 2, 2, 0, 1, 1, 0},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			oH := (c.iH+c.pHLo+c.pHHi-c.kH)/c.sH + 1
			oW := (c.iW+c.pWLo+c.pWHi-c.kW)/c.sW + 1
			inSh := shapes.Make(dtypes.Int32, c.B, c.cIn, c.iH, c.iW)
			kSh := shapes.Make(dtypes.Int32, c.cOut, c.cIn, c.kH, c.kW)

			inData := make([]int32, inSh.Size())
			for i := range inData {
				inData[i] = int32((i*17+3)%251) - 125
			}
			kData := make([]int32, kSh.Size())
			for i := range kData {
				kData[i] = int32((i*31+7)%251) - 125
			}

			// Exact int32 reference.
			want := make([]int32, c.B*c.cOut*oH*oW)
			for bi := range c.B {
				for co := range c.cOut {
					for oh := range oH {
						for ow := range oW {
							var acc int32
							for ci := range c.cIn {
								for kh := range c.kH {
									ih := oh*c.sH + kh - c.pHLo
									if ih < 0 || ih >= c.iH {
										continue
									}
									for kw := range c.kW {
										iw := ow*c.sW + kw - c.pWLo
										if iw < 0 || iw >= c.iW {
											continue
										}
										xv := inData[((bi*c.cIn+ci)*c.iH+ih)*c.iW+iw]
										kv := kData[((co*c.cIn+ci)*c.kH+kh)*c.kW+kw]
										acc += xv * kv
									}
								}
							}
							want[((bi*c.cOut+co)*oH+oh)*oW+ow] = acc
						}
					}
				}
			}

			builder := b.Builder("conv_i32_" + c.name)
			f := builder.Main()
			x, _ := f.Parameter("x", inSh, nil)
			k, _ := f.Parameter("k", kSh, nil)
			y, err := f.ConvGeneral(x, k, axes, []int{c.sH, c.sW}, [][2]int{{c.pHLo, c.pHHi}, {c.pWLo, c.pWHi}}, nil, nil, 1, 1)
			if err != nil {
				t.Fatalf("ConvGeneral: %+v", err)
			}
			_ = f.Return([]compute.Value{y}, nil)
			execRaw, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer execRaw.Finalize()

			bx, _ := b.BufferFromFlatData(0, inData, inSh)
			bk, _ := b.BufferFromFlatData(0, kData, kSh)
			defer func() { _ = bx.Finalize(); _ = bk.Finalize() }()

			for run := range 2 {
				outs, err := execRaw.Execute([]compute.Buffer{bx, bk}, []bool{false, false}, 0)
				if err != nil {
					t.Fatalf("run %d Execute: %+v", run, err)
				}
				got := make([]int32, len(want))
				_ = outs[0].ToFlatData(got)
				_ = outs[0].Finalize()
				for i, w := range want {
					if got[i] != w {
						t.Fatalf("run %d mismatch at %d: got %d, want %d", run, i, got[i], w)
					}
				}
			}
		})
	}

	// Verify batched Int32 DotGeneral exercises gemm_strided_i32_64x64 with bit-exact results.
	t.Run("DotGeneral_Int32_Batched64", func(t *testing.T) {
		B, M, K, N := 2, 70, 37, 68
		aSh := shapes.Make(dtypes.Int32, B, M, K)
		bSh := shapes.Make(dtypes.Int32, B, K, N)
		aData := make([]int32, aSh.Size())
		bData := make([]int32, bSh.Size())
		for i := range aData {
			aData[i] = int32((i*13+5)%199) - 99
		}
		for i := range bData {
			bData[i] = int32((i*29+11)%199) - 99
		}
		builder := b.Builder("dot_i32_tiled")
		f := builder.Main()
		pa, _ := f.Parameter("a", aSh, nil)
		pb, _ := f.Parameter("b", bSh, nil)
		out, err := f.DotGeneral(pa, []int{2}, []int{0}, pb, []int{1}, []int{0}, compute.DotGeneralConfig{})
		if err != nil {
			t.Fatalf("DotGeneral: %+v", err)
		}
		_ = f.Return([]compute.Value{out}, nil)
		execRaw, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer execRaw.Finalize()
		ba, _ := b.BufferFromFlatData(0, aData, aSh)
		bb, _ := b.BufferFromFlatData(0, bData, bSh)
		defer func() { _ = ba.Finalize(); _ = bb.Finalize() }()
		outs, err := execRaw.Execute([]compute.Buffer{ba, bb}, []bool{false, false}, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		got := make([]int32, B*M*N)
		_ = outs[0].ToFlatData(got)
		_ = outs[0].Finalize()
		for bi := range B {
			for m := range M {
				for n := range N {
					var acc int32
					for k := range K {
						acc += aData[(bi*M+m)*K+k] * bData[(bi*K+k)*N+n]
					}
					if got[(bi*M+m)*N+n] != acc {
						t.Fatalf("DotGeneral[%d,%d,%d] = %d, want %d", bi, m, n, got[(bi*M+m)*N+n], acc)
					}
				}
			}
		}
	})
}
