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

func refLinearAttnF64(
	q, k, v, g, beta, initState []float64,
	B, S, Hk, Hv, Dk, Dv int,
	isBSHD, channelDecay, useNorm, tiled bool,
	scale float64,
) ([]float64, []float64) {
	if scale == 0 {
		scale = 1.0 / math.Sqrt(float64(Dk))
	} else if scale < 0 {
		scale = 1.0
	}
	rep := Hv / Hk
	out := make([]float64, B*S*Hv*Dv)
	finalSt := make([]float64, B*Hv*Dk*Dv)
	for b := range B {
		for h := range Hv {
			hk := h / rep
			if tiled {
				hk = h % Hk
			}
			st := make([]float64, Dk*Dv)
			if initState != nil {
				base := ((b*Hv + h) * Dk) * Dv
				copy(st, initState[base:base+Dk*Dv])
			}
			qv := make([]float64, Dk)
			kv := make([]float64, Dk)
			kvMem := make([]float64, Dv)
			for t := range S {
				var qOff, vOff, gbOff int
				if isBSHD {
					qOff = ((b*S+t)*Hk + hk) * Dk
					vOff = ((b*S+t)*Hv + h) * Dv
					gbOff = (b*S+t)*Hv + h
				} else {
					qOff = ((b*Hk+hk)*S + t) * Dk
					vOff = ((b*Hv+h)*S + t) * Dv
					gbOff = (b*Hv+h)*S + t
				}
				copy(qv, q[qOff:qOff+Dk])
				copy(kv, k[qOff:qOff+Dk])
				if useNorm {
					var qs, ks float64
					for i := range Dk {
						qs += qv[i] * qv[i]
						ks += kv[i] * kv[i]
					}
					iq, ik := 1.0/math.Sqrt(qs+1e-6), 1.0/math.Sqrt(ks+1e-6)
					for i := range Dk {
						qv[i] *= iq
						kv[i] *= ik
					}
				}
				for i := range Dk {
					qv[i] *= scale
				}
				if g != nil {
					if channelDecay {
						for i := range Dk {
							dec := math.Exp(g[gbOff*Dk+i])
							for j := range Dv {
								st[i*Dv+j] *= dec
							}
						}
					} else {
						dec := math.Exp(g[gbOff])
						for i := range st {
							st[i] *= dec
						}
					}
				}
				if beta != nil {
					bv := beta[gbOff]
					clear(kvMem)
					for i := range Dk {
						for j := range Dv {
							kvMem[j] += kv[i] * st[i*Dv+j]
						}
					}
					for j := range Dv {
						kvMem[j] = (v[vOff+j] - kvMem[j]) * bv
					}
					for i := range Dk {
						for j := range Dv {
							st[i*Dv+j] += kv[i] * kvMem[j]
						}
					}
				} else {
					for i := range Dk {
						for j := range Dv {
							st[i*Dv+j] += kv[i] * v[vOff+j]
						}
					}
				}
				for j := range Dv {
					var sum float64
					for i := range Dk {
						sum += qv[i] * st[i*Dv+j]
					}
					out[vOff+j] = sum
				}
			}
			base := ((b*Hv + h) * Dk) * Dv
			copy(finalSt[base:base+Dk*Dv], st)
		}
	}
	return out, finalSt
}

func TestFusedLinearAttentionAllDimsAndCUDAGraph(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	type dimCase struct {
		name         string
		dt           dtypes.DType
		auxDT        dtypes.DType
		B, S, Hk, Hv int
		Dk, Dv       int
		retState     bool
		channelDecay bool
	}
	cases := []dimCase{
		{name: "RegD32_F32_Graph", dt: dtypes.Float32, auxDT: dtypes.Float32, B: 2, S: 11, Hk: 2, Hv: 4, Dk: 32, Dv: 36, retState: true},
		{name: "RegD64_F16_AuxF16", dt: dtypes.Float16, auxDT: dtypes.Float16, B: 1, S: 15, Hk: 2, Hv: 4, Dk: 64, Dv: 64, retState: false},
		{name: "RegD128_BF16_AuxF32", dt: dtypes.BFloat16, auxDT: dtypes.Float32, B: 1, S: 25, Hk: 2, Hv: 4, Dk: 128, Dv: 128, retState: true},
		{name: "RegD256_F32_KDA", dt: dtypes.Float32, auxDT: dtypes.Float32, B: 1, S: 8, Hk: 1, Hv: 2, Dk: 256, Dv: 48, retState: true, channelDecay: true},
		{name: "LargeDk300_NoState_Workspace", dt: dtypes.Float32, auxDT: dtypes.Float32, B: 1, S: 6, Hk: 1, Hv: 2, Dk: 300, Dv: 32, retState: false},
		{name: "LargeDk300_F64_WithState", dt: dtypes.Float64, auxDT: dtypes.Float64, B: 1, S: 4, Hk: 1, Hv: 2, Dk: 300, Dv: 16, retState: true},
	}

	makeBuf := func(dt dtypes.DType, vals []float64, dims ...int) compute.Buffer {
		var flat any
		switch dt {
		case dtypes.Float32:
			s := make([]float32, len(vals))
			for i, v := range vals {
				s[i] = float32(v)
			}
			flat = s
		case dtypes.Float64:
			flat = vals
		case dtypes.Float16:
			s := make([]float16.Float16, len(vals))
			for i, v := range vals {
				s[i] = float16.FromFloat32(float32(v))
			}
			flat = s
		case dtypes.BFloat16:
			s := make([]bfloat16.BFloat16, len(vals))
			for i, v := range vals {
				s[i] = bfloat16.FromFloat32(float32(v))
			}
			flat = s
		}
		buf, err := b.BufferFromFlatData(0, flat, shapes.Make(dt, dims...))
		if err != nil {
			t.Fatalf("BufferFromFlatData: %+v", err)
		}
		return buf
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fill := func(n, seed int, sc, bias float64) []float64 {
				r := make([]float64, n)
				for i := range r {
					r[i] = float64(((i*17+seed*29)%23)-11)*sc + bias
				}
				return r
			}
			qData := fill(tc.B*tc.S*tc.Hk*tc.Dk, 1, 0.03, 0)
			kData := fill(tc.B*tc.S*tc.Hk*tc.Dk, 2, 0.03, 0)
			vData := fill(tc.B*tc.S*tc.Hv*tc.Dv, 3, 0.04, 0)
			gDims := []int{tc.B, tc.S, tc.Hv}
			gLen := tc.B * tc.S * tc.Hv
			if tc.channelDecay {
				gDims = append(gDims, tc.Dk)
				gLen *= tc.Dk
			}
			gData := fill(gLen, 4, 0.02, -0.3)
			betaData := fill(tc.B*tc.S*tc.Hv, 5, 0.02, 0.35)
			initData := fill(tc.B*tc.Hv*tc.Dk*tc.Dv, 6, 0.015, 0)

			bld := b.Builder("la_" + tc.name)
			fn := bld.Main()
			pq, _ := fn.Parameter("q", shapes.Make(tc.dt, tc.B, tc.S, tc.Hk, tc.Dk), nil)
			pk, _ := fn.Parameter("k", shapes.Make(tc.dt, tc.B, tc.S, tc.Hk, tc.Dk), nil)
			pv, _ := fn.Parameter("v", shapes.Make(tc.dt, tc.B, tc.S, tc.Hv, tc.Dv), nil)
			pg, _ := fn.Parameter("g", shapes.Make(tc.auxDT, gDims...), nil)
			pb, _ := fn.Parameter("beta", shapes.Make(tc.auxDT, tc.B, tc.S, tc.Hv), nil)
			ps, _ := fn.Parameter("init", shapes.Make(tc.auxDT, tc.B, tc.Hv, tc.Dk, tc.Dv), nil)
			outV, stV, err := fn.FusedLinearAttention(pq, pk, pv, compute.AttentionAxesLayoutBSHD, &compute.FusedLinearAttentionConfig{
				LogDecay:         pg,
				Beta:             pb,
				InitialState:     ps,
				UseQKL2Norm:      true,
				TiledKVHeads:     true,
				ReturnFinalState: tc.retState,
			})
			if err != nil {
				t.Fatalf("FusedLinearAttention: %+v", err)
			}
			// Add a trivial second op (Add 0) when retState==false so liveGPUOps >= 2 and
			// CUDA Graph capture + replay is exercised on every single test case.
			if !tc.retState {
				zConst, _ := fn.Constant([]float32{0})
				if tc.dt != dtypes.Float32 {
					zConst, _ = fn.ConvertDType(zConst, tc.dt)
				}
				zBcast, _ := fn.BroadcastInDim(zConst, shapes.Make(tc.dt, tc.B, tc.S, tc.Hv, tc.Dv), nil)
				outV, _ = fn.Add(outV, zBcast)
			}
			rets := []compute.Value{outV}
			if tc.retState {
				rets = append(rets, stV)
			}
			_ = fn.Return(rets, nil)
			execRaw, err := bld.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			exec := execRaw.(*Executable)
			defer exec.Finalize()

			if !exec.mainFn.graphCapturable {
				t.Fatalf("expected FusedLinearAttention graph to be CUDA-Graph capturable")
			}

			bufs := []compute.Buffer{
				makeBuf(tc.dt, qData, tc.B, tc.S, tc.Hk, tc.Dk),
				makeBuf(tc.dt, kData, tc.B, tc.S, tc.Hk, tc.Dk),
				makeBuf(tc.dt, vData, tc.B, tc.S, tc.Hv, tc.Dv),
				makeBuf(tc.auxDT, gData, gDims...),
				makeBuf(tc.auxDT, betaData, tc.B, tc.S, tc.Hv),
				makeBuf(tc.auxDT, initData, tc.B, tc.Hv, tc.Dk, tc.Dv),
			}
			defer func() {
				for _, buf := range bufs {
					_ = buf.Finalize()
				}
			}()

			// Round reference inputs through target dtypes.
			qRef := bufferToFloat64s(t, bufs[0])
			kRef := bufferToFloat64s(t, bufs[1])
			vRef := bufferToFloat64s(t, bufs[2])
			gRef := bufferToFloat64s(t, bufs[3])
			bRef := bufferToFloat64s(t, bufs[4])
			sRef := bufferToFloat64s(t, bufs[5])
			wantOut, wantSt := refLinearAttnF64(
				qRef, kRef, vRef, gRef, bRef, sRef,
				tc.B, tc.S, tc.Hk, tc.Hv, tc.Dk, tc.Dv,
				true, tc.channelDecay, true, true, 0,
			)

			tol := 2e-4
			switch tc.dt {
			case dtypes.Float64:
				tol = 1e-10
			case dtypes.Float16:
				tol = 4e-3
			case dtypes.BFloat16:
				tol = 2e-2
			}

			// Execute twice to verify CUDA Graph capture + replay.
			for iter := range 2 {
				outs, err := exec.Execute(bufs, nil, 0)
				if err != nil {
					t.Fatalf("Execute(iter=%d): %+v", iter, err)
				}
				gotOut := bufferToFloat64s(t, outs[0])
				for i := range wantOut {
					if math.IsNaN(gotOut[i]) || math.Abs(gotOut[i]-wantOut[i]) > tol+tol*math.Abs(wantOut[i]) {
						t.Fatalf("iter=%d out[%d]=%v want=%v (tol=%v)", iter, i, gotOut[i], wantOut[i], tol)
					}
				}
				if tc.retState {
					gotSt := bufferToFloat64s(t, outs[1])
					for i := range wantSt {
						if math.IsNaN(gotSt[i]) || math.Abs(gotSt[i]-wantSt[i]) > tol+tol*math.Abs(wantSt[i]) {
							t.Fatalf("iter=%d state[%d]=%v want=%v (tol=%v)", iter, i, gotSt[i], wantSt[i], tol)
						}
					}
				}
				for _, o := range outs {
					_ = o.Finalize()
				}
			}
		})
	}
}
