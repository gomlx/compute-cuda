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
		{name: "DecodeD32_F32_Graph", dt: dtypes.Float32, auxDT: dtypes.Float32, B: 2, S: 1, Hk: 2, Hv: 4, Dk: 32, Dv: 36, retState: true},
		{name: "DecodeD64_F16_S3_Graph", dt: dtypes.Float16, auxDT: dtypes.Float32, B: 1, S: 3, Hk: 2, Hv: 4, Dk: 64, Dv: 64, retState: true},
		{name: "DecodeD128_F32_Graph", dt: dtypes.Float32, auxDT: dtypes.Float32, B: 1, S: 1, Hk: 4, Hv: 8, Dk: 128, Dv: 128, retState: true},
		{name: "DecodeD128_BF16_S2_Graph", dt: dtypes.BFloat16, auxDT: dtypes.Float32, B: 1, S: 2, Hk: 2, Hv: 4, Dk: 128, Dv: 128, retState: true},
		{name: "DecodeD256_F32_Graph", dt: dtypes.Float32, auxDT: dtypes.Float32, B: 1, S: 1, Hk: 1, Hv: 2, Dk: 256, Dv: 64, retState: true},
		{name: "ChunkwiseS256_F32_Exact", dt: dtypes.Float32, auxDT: dtypes.Float32, B: 1, S: 256, Hk: 2, Hv: 4, Dk: 128, Dv: 128, retState: true},
		{name: "ChunkwiseS269_F32_Unaligned", dt: dtypes.Float32, auxDT: dtypes.Float32, B: 2, S: 269, Hk: 2, Hv: 4, Dk: 64, Dv: 64, retState: true},
		{name: "ChunkwiseS260_BF16_NoRetState", dt: dtypes.BFloat16, auxDT: dtypes.Float32, B: 1, S: 260, Hk: 2, Hv: 4, Dk: 128, Dv: 128, retState: false},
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

func TestFuseConv1DStepAndGatedDeltaNetFusions(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	t.Run("Conv1DStep_InPlace_F32_F16_BF16", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			dt   dtypes.DType
			B    int
			K    int
			C    int
			act  compute.ActivationType
			tol  float64
		}{
			{"F32_Vec4_SiLU", dtypes.Float32, 1, 4, 256, compute.ActivationSilu, 1e-5},
			{"F32_Scalar_NoAct", dtypes.Float32, 2, 4, 19, compute.ActivationNone, 1e-5},
			{"F16_SiLU", dtypes.Float16, 1, 4, 64, compute.ActivationSilu, 5e-3},
			{"BF16_SiLU", dtypes.BFloat16, 1, 4, 64, compute.ActivationSilu, 2e-2},
		} {
			t.Run(tc.name, func(t *testing.T) {
				B, K, C := tc.B, tc.K, tc.C
				bld := b.Builder("conv1d_step_" + tc.name)
				fn := bld.Main()
				pSt, _ := fn.Parameter("st", shapes.Make(tc.dt, B, K-1, C), nil)
				pX, _ := fn.Parameter("x", shapes.Make(tc.dt, B, 1, C), nil)
				wVals := make([]float32, K*C)
				for i := range wVals {
					wVals[i] = float32(((i*13+5)%17)-8) * 0.05
				}
				wConst, _ := fn.Constant(wVals, 1, K, C)
				wNode := wConst
				if B > 1 {
					wNode, _ = fn.BroadcastInDim(wConst, shapes.Make(dtypes.Float32, B, K, C), []int{0, 1, 2})
				}

				padded, _ := fn.Concatenate(1, pSt, pX)
				newSt, _ := fn.Slice(padded, []int{0, 1, 0}, []int{B, K, C}, []int{1, 1, 1})
				paddedW := padded
				if tc.dt != dtypes.Float32 {
					paddedW, _ = fn.ConvertDType(padded, dtypes.Float32)
				}
				prod, _ := fn.Mul(paddedW, wNode)
				red, _ := fn.ReduceSum(prod, 1)
				if tc.dt != dtypes.Float32 {
					red, _ = fn.ConvertDType(red, tc.dt)
				}
				outV, _ := fn.Reshape(red, B, 1, C)
				if tc.act != compute.ActivationNone {
					outV, _ = fn.FusedActivation(outV, compute.ActivationConfig{Type: tc.act})
				}
				_ = fn.Return([]compute.Value{outV, newSt}, nil)

				execRaw, err := bld.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				exec := execRaw.(*Executable)
				defer exec.Finalize()

				if len(exec.mainFn.fusedConv1DStep) != 1 {
					t.Fatalf("expected 1 fusedConv1DStep entry, got %d", len(exec.mainFn.fusedConv1DStep))
				}

				makeDTBuf := func(vals []float64, dims ...int) compute.Buffer {
					var flat any
					switch tc.dt {
					case dtypes.Float32:
						s := make([]float32, len(vals))
						for i, v := range vals {
							s[i] = float32(v)
						}
						flat = s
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
					buf, err := b.BufferFromFlatData(0, flat, shapes.Make(tc.dt, dims...))
					if err != nil {
						t.Fatalf("BufferFromFlatData: %+v", err)
					}
					return buf
				}

				stData := make([]float64, B*(K-1)*C)
				for i := range stData {
					stData[i] = float64(((i*7+3)%19)-9) * 0.1
				}
				stBuf := makeDTBuf(stData, B, K-1, C)
				curSt := bufferToFloat64s(t, stBuf)

				// Run 3 steps with donated convState to test in-place update + CUDA Graph capture/replay.
				for step := range 3 {
					xData := make([]float64, B*C)
					for i := range xData {
						xData[i] = float64(((i*11+step*17+1)%23)-11) * 0.1
					}
					xBuf := makeDTBuf(xData, B, 1, C)
					xRef := bufferToFloat64s(t, xBuf)

					outs, err := exec.Execute([]compute.Buffer{stBuf, xBuf}, []bool{true, false}, 0)
					_ = xBuf.Finalize()
					if err != nil {
						_ = stBuf.Finalize()
						t.Fatalf("Execute(step=%d): %+v", step, err)
					}
					stBuf = outs[1]

					// Compute reference output and next state.
					wantOut := make([]float64, B*C)
					wantSt := make([]float64, B*(K-1)*C)
					for bi := range B {
						for ci := range C {
							var acc float64
							for ti := range K - 1 {
								v := curSt[(bi*(K-1)+ti)*C+ci]
								acc += v * float64(wVals[ti*C+ci])
								if ti > 0 {
									wantSt[(bi*(K-1)+ti-1)*C+ci] = v
								}
							}
							xv := xRef[bi*C+ci]
							acc += xv * float64(wVals[(K-1)*C+ci])
							wantSt[(bi*(K-1)+K-2)*C+ci] = xv
							if tc.act == compute.ActivationSilu {
								acc = acc / (1.0 + math.Exp(-acc))
							}
							wantOut[bi*C+ci] = acc
						}
					}

					gotOut := bufferToFloat64s(t, outs[0])
					gotSt := bufferToFloat64s(t, stBuf)
					_ = outs[0].Finalize()

					for i := range wantOut {
						if math.IsNaN(gotOut[i]) || math.Abs(gotOut[i]-wantOut[i]) > tc.tol+tc.tol*math.Abs(wantOut[i]) {
							_ = stBuf.Finalize()
							t.Fatalf("step=%d out[%d]=%v want=%v", step, i, gotOut[i], wantOut[i])
						}
					}
					for i := range wantSt {
						if math.IsNaN(gotSt[i]) || math.Abs(gotSt[i]-wantSt[i]) > tc.tol+tc.tol*math.Abs(wantSt[i]) {
							_ = stBuf.Finalize()
							t.Fatalf("step=%d newSt[%d]=%v want=%v", step, i, gotSt[i], wantSt[i])
						}
					}
					curSt = gotSt
				}
				_ = stBuf.Finalize()
			})
		}
	})

	t.Run("GatedDeltaNet_ElemVM_ByConsumer_Merge", func(t *testing.T) {
		bld := b.Builder("gdn_elemvm_merge")
		fn := bld.Main()
		pQ, _ := fn.Parameter("q", shapes.Make(dtypes.Float32, 1, 1, 2, 32), nil)
		pK, _ := fn.Parameter("k", shapes.Make(dtypes.Float32, 1, 1, 2, 32), nil)
		pV, _ := fn.Parameter("v", shapes.Make(dtypes.Float32, 1, 1, 4, 32), nil)
		pA, _ := fn.Parameter("a", shapes.Make(dtypes.Float32, 1, 1, 4), nil)
		pB, _ := fn.Parameter("b", shapes.Make(dtypes.Float32, 1, 1, 4), nil)
		pSt, _ := fn.Parameter("st", shapes.Make(dtypes.Float32, 1, 4, 32, 32), nil)
		dtBias, _ := fn.Constant([]float32{0.1, 0.2, 0.3, 0.4}, 1, 1, 4)
		negExpA, _ := fn.Constant([]float32{-0.5, -0.6, -0.7, -0.8}, 1, 1, 4)

		beta, _ := fn.FusedActivation(pB, compute.ActivationConfig{Type: compute.ActivationSigmoid})
		aSum, _ := fn.Add(pA, dtBias)
		sp, _ := fn.FusedActivation(aSum, compute.ActivationConfig{Type: compute.ActivationSoftplus})
		g, _ := fn.Mul(negExpA, sp)

		outV, stV, err := fn.FusedLinearAttention(pQ, pK, pV, compute.AttentionAxesLayoutBSHD, &compute.FusedLinearAttentionConfig{
			LogDecay:         g,
			Beta:             beta,
			InitialState:     pSt,
			UseQKL2Norm:      true,
			TiledKVHeads:     true,
			ReturnFinalState: true,
		})
		if err != nil {
			t.Fatalf("FusedLinearAttention: %+v", err)
		}
		_ = fn.Return([]compute.Value{outV, stV}, nil)
		execRaw, err := bld.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()

		// For coalesced decode (S <= 32), FuseLinearAttnHistory absorbs beta=sigmoid(b) and
		// logDecay=scale*softplus(a+bias) directly into FusedLinearAttention warp 2 lane 0
		// (0 FusedElemVM launches instead of 1).
		if len(exec.mainFn.fusedElemVM) != 0 {
			t.Fatalf("expected beta + logDecay to be absorbed directly into FusedLinearAttention (0 FusedElemVM), got %d", len(exec.mainFn.fusedElemVM))
		}
		laNode := exec.mainFn.nodes[outV.(*irNode).parentNode.id]
		p, ok := laNode.data.(fusedLinearAttentionParams)
		if !ok || !p.BetaApplySigmoid || !p.GModeSoftplus {
			t.Fatalf("expected BetaApplySigmoid and GModeSoftplus on FusedLinearAttention, got %+v", p)
		}
	})
}
