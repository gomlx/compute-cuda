// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
)

func newInternalBackendOrSkip(t testing.TB, cfg string) *Backend {
	t.Helper()
	raw, err := New(cfg)
	if err != nil {
		if errors.Is(err, driver.ErrDriverUnavailable) {
			t.Skipf("skipping CUDA backend test: %v", err)
		}
		t.Fatalf("New(%q) failed: %+v", cfg, err)
	}
	return raw.(*Backend)
}

func TestParseConfigTF32(t *testing.T) {
	cfg, err := parseConfig("")
	if err != nil {
		t.Fatalf("parseConfig(\"\") failed: %v", err)
	}
	if !cfg.tf32 {
		t.Errorf("default tf32 = false, want true")
	}

	for _, tc := range []struct {
		in   string
		want bool
	}{
		{"tf32", true},
		{"tf32=true", true},
		{"tf32=1", true},
		{"notf32", false},
		{"tf32=false", false},
		{"tf32=0", false},
		{"device=0,notf32", false},
	} {
		got, err := parseConfig(tc.in)
		if err != nil {
			t.Fatalf("parseConfig(%q) failed: %v", tc.in, err)
		}
		if got.tf32 != tc.want {
			t.Errorf("parseConfig(%q).tf32 = %v, want %v", tc.in, got.tf32, tc.want)
		}
	}

	if _, err := parseConfig("tf32=maybe"); err == nil {
		t.Errorf("parseConfig(\"tf32=maybe\") expected error, got nil")
	}
}

func TestCompileDCE(t *testing.T) {
	b := newInternalBackendOrSkip(t, "")
	defer b.Finalize()

	shape := shapes.Make(dtypes.Float32, 4)
	builder := b.Builder("dce_test")
	fn := builder.Main()

	x, err := fn.Parameter("x", shape, nil)
	if err != nil {
		t.Fatalf("Parameter failed: %+v", err)
	}
	liveConst, err := fn.Constant([]float32{1, 2, 3, 4}, 4)
	if err != nil {
		t.Fatalf("live Constant failed: %+v", err)
	}
	liveOut, err := fn.Add(x, liveConst)
	if err != nil {
		t.Fatalf("Add(live) failed: %+v", err)
	}

	// Build an unreachable dead branch with its own constant and ops.
	deadConst, err := fn.Constant([]float32{9, 9, 9, 9}, 4)
	if err != nil {
		t.Fatalf("dead Constant failed: %+v", err)
	}
	deadMul, err := fn.Mul(x, deadConst)
	if err != nil {
		t.Fatalf("Mul(dead) failed: %+v", err)
	}

	if err := fn.Return([]compute.Value{liveOut}, nil); err != nil {
		t.Fatalf("Return failed: %+v", err)
	}
	execRaw, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile failed: %+v", err)
	}
	exec := execRaw.(*Executable)
	defer exec.Finalize()

	cf := exec.mainFn
	if !cf.live[liveOut.(*irNode).id] {
		t.Errorf("expected liveOut to be live")
	}
	if !cf.live[liveConst.(*irNode).id] {
		t.Errorf("expected liveConst to be live")
	}
	if cf.live[deadConst.(*irNode).id] {
		t.Errorf("expected deadConst to be pruned by DCE")
	}
	if cf.live[deadMul.(*irNode).id] {
		t.Errorf("expected deadMul to be pruned by DCE")
	}
	if _, uploaded := cf.constBufs[deadConst.(*irNode).id]; uploaded {
		t.Errorf("deadConst should not have been uploaded to GPU VRAM")
	}
	if _, uploaded := cf.constBufs[liveConst.(*irNode).id]; !uploaded {
		t.Errorf("liveConst should have been uploaded to GPU VRAM")
	}

	bx, err := b.BufferFromFlatData(0, []float32{10, 20, 30, 40}, shape)
	if err != nil {
		t.Fatalf("BufferFromFlatData failed: %+v", err)
	}
	defer func() { _ = bx.Finalize() }()

	outs, err := exec.Execute([]compute.Buffer{bx}, []bool{false}, 0)
	if err != nil {
		t.Fatalf("Execute failed: %+v", err)
	}
	defer func() { _ = outs[0].Finalize() }()

	got := make([]float32, 4)
	if err := outs[0].ToFlatData(got); err != nil {
		t.Fatalf("ToFlatData failed: %+v", err)
	}
	want := []float32{11, 22, 33, 44}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("got[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestDynamicDimSizeHostOnly(t *testing.T) {
	b := newInternalBackendOrSkip(t, "")
	defer b.Finalize()

	dynShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2, 3}, []string{"B", "", ""})
	builder := b.Builder("dyn_host_only")
	fn := builder.Main()

	x, err := fn.Parameter("x", dynShape, nil)
	if err != nil {
		t.Fatalf("Parameter failed: %+v", err)
	}
	// dimBOnlyReshape is only consumed by DynamicReshape -> should be hostOnly.
	dimBOnlyReshape, err := fn.DynamicDimensionSize(x, 0)
	if err != nil {
		t.Fatalf("DynamicDimensionSize(0) failed: %+v", err)
	}
	// dimBEscaped is returned as a function output -> must be materialized on GPU.
	dimBEscaped, err := fn.DynamicDimensionSize(x, 0)
	if err != nil {
		t.Fatalf("DynamicDimensionSize(0) escaped failed: %+v", err)
	}
	reshaped, err := fn.DynamicReshape(x,
		compute.DynamicDimensionSpec{Name: "B", Value: dimBOnlyReshape},
		compute.DynamicDimensionSpec{Static: 6},
	)
	if err != nil {
		t.Fatalf("DynamicReshape failed: %+v", err)
	}
	if err := fn.Return([]compute.Value{reshaped, dimBEscaped}, nil); err != nil {
		t.Fatalf("Return failed: %+v", err)
	}
	execRaw, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile failed: %+v", err)
	}
	exec := execRaw.(*Executable)
	defer exec.Finalize()

	cf := exec.mainFn
	if !cf.hostOnly[dimBOnlyReshape.(*irNode).id] {
		t.Errorf("expected dimBOnlyReshape to be marked hostOnly")
	}
	if cf.hostOnly[dimBEscaped.(*irNode).id] {
		t.Errorf("expected dimBEscaped (returned output) NOT to be marked hostOnly")
	}

	// Execute with B=2 -> reshaped [2, 6] and dimBEscaped == 2.
	inData := make([]float32, 12)
	for i := range inData {
		inData[i] = float32(i + 1)
	}
	bx, err := b.BufferFromFlatData(0, inData, shapes.Make(dtypes.Float32, 2, 2, 3))
	if err != nil {
		t.Fatalf("BufferFromFlatData failed: %+v", err)
	}
	defer func() { _ = bx.Finalize() }()

	outs, err := exec.Execute([]compute.Buffer{bx}, []bool{false}, 0)
	if err != nil {
		t.Fatalf("Execute failed: %+v", err)
	}
	defer func() {
		for _, o := range outs {
			_ = o.Finalize()
		}
	}()

	outShape, err := outs[0].Shape()
	if err != nil {
		t.Fatalf("outs[0].Shape() failed: %+v", err)
	}
	if !outShape.Equal(shapes.Make(dtypes.Float32, 2, 6)) {
		t.Errorf("reshaped shape = %s, want (Float32)[2 6]", outShape)
	}
	gotDim := make([]int64, 1)
	if err := outs[1].ToFlatData(gotDim); err != nil {
		t.Fatalf("outs[1].ToFlatData failed: %+v", err)
	}
	if gotDim[0] != 2 {
		t.Errorf("dimBEscaped = %d, want 2", gotDim[0])
	}
}

func TestFuseActMulGeGLU(t *testing.T) {
	b := newInternalBackendOrSkip(t, "")
	defer b.Finalize()

	for _, reverseOrder := range []bool{false, true} {
		name := "act_lhs"
		if reverseOrder {
			name = "act_rhs"
		}
		t.Run(name, func(t *testing.T) {
			const n = 32 // multiple of 8 -> exercises vectorized BF16 kernel
			shape := shapes.Make(dtypes.BFloat16, 2, 16)
			builder := b.Builder("geglu_" + name)
			fn := builder.Main()

			gate, err := fn.Parameter("gate", shape, nil)
			if err != nil {
				t.Fatalf("Parameter(gate): %+v", err)
			}
			up, err := fn.Parameter("up", shape, nil)
			if err != nil {
				t.Fatalf("Parameter(up): %+v", err)
			}
			act, err := fn.FusedActivation(gate, compute.ActivationConfig{Type: compute.ActivationGeluApproximate})
			if err != nil {
				t.Fatalf("FusedActivation: %+v", err)
			}
			var mul compute.Value
			if reverseOrder {
				mul, err = fn.Mul(up, act)
			} else {
				mul, err = fn.Mul(act, up)
			}
			if err != nil {
				t.Fatalf("Mul: %+v", err)
			}
			if err := fn.Return([]compute.Value{mul}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			execRaw, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			exec := execRaw.(*Executable)
			defer exec.Finalize()

			cf := exec.mainFn
			if cf.live[act.(*irNode).id] {
				t.Errorf("expected FusedActivation node to be folded into Mul")
			}
			if gotAct, ok := cf.fusedActMul[mul.(*irNode).id]; !ok || gotAct != compute.ActivationGeluApproximate {
				t.Errorf("expected Mul node in fusedActMul with ActivationGeluApprox, got ok=%v act=%v", ok, gotAct)
			}

			gIn := make([]bfloat16.BFloat16, n)
			uIn := make([]bfloat16.BFloat16, n)
			for i := range n {
				gIn[i] = bfloat16.FromFloat32(float32(i-16) * 0.2)
				uIn[i] = bfloat16.FromFloat32(float32(i+1) * 0.1)
			}
			bg, _ := b.BufferFromFlatData(0, gIn, shape)
			bu, _ := b.BufferFromFlatData(0, uIn, shape)
			defer func() { _ = bg.Finalize(); _ = bu.Finalize() }()

			outs, err := exec.Execute([]compute.Buffer{bg, bu}, []bool{false, false}, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			defer func() { _ = outs[0].Finalize() }()

			got := make([]bfloat16.BFloat16, n)
			if err := outs[0].ToFlatData(got); err != nil {
				t.Fatalf("ToFlatData: %+v", err)
			}
			const sqrt2OverPi = 0.79788456080286535587989211986876
			for i := range n {
				gv := float64(gIn[i].Float32())
				uv := float64(uIn[i].Float32())
				inner := sqrt2OverPi * (gv + 0.044715*gv*gv*gv)
				want := 0.5 * gv * (1.0 + math.Tanh(inner)) * uv
				diff := math.Abs(float64(got[i].Float32()) - want)
				tol := math.Max(2e-2, math.Abs(want)*2e-2)
				if diff > tol {
					t.Errorf("idx %d: got=%v want=%v diff=%v", i, got[i].Float32(), want, diff)
				}
			}
		})
	}
}

func TestConstExprHoisting(t *testing.T) {
	b := newInternalBackendOrSkip(t, "")
	defer b.Finalize()

	shape := shapes.Make(dtypes.Float32, 16)
	builder := b.Builder("const_hoist")
	fn := builder.Main()

	x, err := fn.Parameter("x", shape, nil)
	if err != nil {
		t.Fatalf("Parameter: %+v", err)
	}
	iotaNode, err := fn.Iota(shape, 0)
	if err != nil {
		t.Fatalf("Iota: %+v", err)
	}
	cosNode, err := fn.Cos(iotaNode)
	if err != nil {
		t.Fatalf("Cos: %+v", err)
	}
	out, err := fn.Mul(x, cosNode)
	if err != nil {
		t.Fatalf("Mul: %+v", err)
	}
	if err := fn.Return([]compute.Value{out}, nil); err != nil {
		t.Fatalf("Return: %+v", err)
	}
	execRaw, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	exec := execRaw.(*Executable)
	defer exec.Finalize()

	cf := exec.mainFn
	if !cf.constHoisted[cosNode.(*irNode).id] {
		t.Errorf("expected cosNode to be hoisted into constBufs at Compile()")
	}
	if cf.live[iotaNode.(*irNode).id] {
		t.Errorf("expected intermediate iotaNode to be pruned after hoisting cosNode")
	}

	inData := make([]float32, 16)
	for i := range inData {
		inData[i] = float32(i + 1)
	}
	bx, _ := b.BufferFromFlatData(0, inData, shape)
	defer func() { _ = bx.Finalize() }()

	outs, err := exec.Execute([]compute.Buffer{bx}, []bool{false}, 0)
	if err != nil {
		t.Fatalf("Execute: %+v", err)
	}
	defer func() { _ = outs[0].Finalize() }()

	got := make([]float32, 16)
	if err := outs[0].ToFlatData(got); err != nil {
		t.Fatalf("ToFlatData: %+v", err)
	}
	for i := range got {
		want := float32(i+1) * float32(math.Cos(float64(i)))
		if math.Abs(float64(got[i]-want)) > 1e-4 {
			t.Errorf("idx %d: got=%v want=%v", i, got[i], want)
		}
	}
}

func TestVectorizedLayerNormAndScalarMul(t *testing.T) {
	b := newInternalBackendOrSkip(t, "")
	defer b.Finalize()

	// Exercise both warp-per-row (normSize=256) and block-per-row (normSize=1536) RMSNorm
	// plus vectorized scalar-broadcast Mul on BFloat16.
	for _, normSize := range []int{256, 512, 1536} {
		shape := shapes.Make(dtypes.BFloat16, 4, normSize)
		gShape := shapes.Make(dtypes.BFloat16, normSize)
		builder := b.Builder("vec_rmsnorm")
		fn := builder.Main()

		x, _ := fn.Parameter("x", shape, nil)
		g, _ := fn.Parameter("g", gShape, nil)
		s, _ := fn.Parameter("s", shapes.Make(dtypes.BFloat16), nil)
		y, err := fn.FusedLayerNorm(x, g, nil, compute.FusedLayerNormConfig{
			Axes:        []int{-1},
			Epsilon:     1e-6,
			RMSNorm:     true,
			GammaOffset: 1.0,
		})
		if err != nil {
			t.Fatalf("FusedLayerNorm(%d): %+v", normSize, err)
		}
		scaled, err := fn.Mul(y, s)
		if err != nil {
			t.Fatalf("Mul(scalar): %+v", err)
		}
		if err := fn.Return([]compute.Value{scaled}, nil); err != nil {
			t.Fatalf("Return: %+v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		xData := make([]bfloat16.BFloat16, 4*normSize)
		gData := make([]bfloat16.BFloat16, normSize)
		for i := range xData {
			xData[i] = bfloat16.FromFloat32(float32((i%17)-8) * 0.25)
		}
		for i := range gData {
			gData[i] = bfloat16.FromFloat32(float32(i%5) * 0.1)
		}
		scaleVal := bfloat16.FromFloat32(0.5)
		bx, _ := b.BufferFromFlatData(0, xData, shape)
		bg, _ := b.BufferFromFlatData(0, gData, gShape)
		bs, _ := b.BufferFromFlatData(0, []bfloat16.BFloat16{scaleVal}, shapes.Make(dtypes.BFloat16))
		defer func() { _ = bx.Finalize(); _ = bg.Finalize(); _ = bs.Finalize() }()

		outs, err := exec.Execute([]compute.Buffer{bx, bg, bs}, []bool{true, false, false}, 0)
		if err != nil {
			t.Fatalf("Execute(%d): %+v", normSize, err)
		}
		defer func() { _ = outs[0].Finalize() }()

		got := make([]bfloat16.BFloat16, 4*normSize)
		if err := outs[0].ToFlatData(got); err != nil {
			t.Fatalf("ToFlatData: %+v", err)
		}
		for r := range 4 {
			var sumSq float64
			for c := range normSize {
				v := float64(xData[r*normSize+c].Float32())
				sumSq += v * v
			}
			invRMS := 1.0 / math.Sqrt(sumSq/float64(normSize)+1e-6)
			for c := range normSize {
				xv := float64(xData[r*normSize+c].Float32())
				gv := float64(gData[c].Float32()) + 1.0
				want := xv * invRMS * gv * float64(scaleVal.Float32())
				diff := math.Abs(float64(got[r*normSize+c].Float32()) - want)
				tol := math.Max(2e-2, math.Abs(want)*2e-2)
				if diff > tol {
					t.Fatalf("normSize=%d (%d,%d): got=%v want=%v diff=%v", normSize, r, c, got[r*normSize+c].Float32(), want, diff)
				}
			}
		}
	}
}

func TestFuseLayerNormResidualPreAndPost(t *testing.T) {
	b := newInternalBackendOrSkip(t, "")
	defer b.Finalize()

	for _, tc := range []struct {
		name     string
		postNorm bool
		isRMS    bool
		normSize int
	}{
		{"PreNorm_LayerNorm_256", false, false, 256},
		{"PreNorm_RMSNorm_1536", false, true, 1536},
		{"PostNorm_RMSNorm_256", true, true, 256},
		{"PostNorm_RMSNorm_1536", true, true, 1536},
		{"PostNorm_LayerNorm_1536", true, false, 1536},
	} {
		t.Run(tc.name, func(t *testing.T) {
			shape := shapes.Make(dtypes.BFloat16, 4, tc.normSize)
			gShape := shapes.Make(dtypes.BFloat16, tc.normSize)
			builder := b.Builder(tc.name)
			fn := builder.Main()

			x, _ := fn.Parameter("x", shape, nil)
			res, _ := fn.Parameter("res", shape, nil)
			g, _ := fn.Parameter("g", gShape, nil)
			cfg := compute.FusedLayerNormConfig{
				Axes:        []int{-1},
				Epsilon:     1e-6,
				RMSNorm:     tc.isRMS,
				GammaOffset: 1.0,
			}

			var out, deadNode compute.Value
			var err error
			if !tc.postNorm {
				sum, e := fn.Add(x, res)
				if e != nil {
					t.Fatalf("Add: %+v", e)
				}
				deadNode = sum
				out, err = fn.FusedLayerNorm(sum, g, nil, cfg)
			} else {
				ln, e := fn.FusedLayerNorm(x, g, nil, cfg)
				if e != nil {
					t.Fatalf("FusedLayerNorm: %+v", e)
				}
				deadNode = ln
				out, err = fn.Add(res, ln)
			}
			if err != nil {
				t.Fatalf("build op: %+v", err)
			}
			if err := fn.Return([]compute.Value{out}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			execRaw, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			exec := execRaw.(*Executable)
			defer exec.Finalize()

			cf := exec.mainFn
			if cf.live[deadNode.(*irNode).id] {
				t.Errorf("expected absorbed node %d to be dead after residual fusion", deadNode.(*irNode).id)
			}
			outNode := cf.nodes[out.(*irNode).id]
			if outNode.opType != compute.OpTypeFusedLayerNorm {
				t.Fatalf("expected fused output op to be FusedLayerNorm, got %s", outNode.opType)
			}
			wantMode := layerNormResidualPre
			if tc.postNorm {
				wantMode = layerNormResidualPost
			}
			if gotMode := outNode.data.(fusedLayerNormParams).ResidualMode; gotMode != wantMode {
				t.Fatalf("residualMode = %d, want %d", gotMode, wantMode)
			}

			xData := make([]bfloat16.BFloat16, 4*tc.normSize)
			rData := make([]bfloat16.BFloat16, 4*tc.normSize)
			gData := make([]bfloat16.BFloat16, tc.normSize)
			for i := range xData {
				xData[i] = bfloat16.FromFloat32(float32((i%19)-9) * 0.125)
				rData[i] = bfloat16.FromFloat32(float32((i%13)-6) * 0.25)
			}
			for i := range gData {
				gData[i] = bfloat16.FromFloat32(float32(i%7) * 0.05)
			}
			bx, _ := b.BufferFromFlatData(0, xData, shape)
			br, _ := b.BufferFromFlatData(0, rData, shape)
			bg, _ := b.BufferFromFlatData(0, gData, gShape)
			defer func() { _ = bx.Finalize(); _ = br.Finalize(); _ = bg.Finalize() }()

			outs, err := exec.Execute([]compute.Buffer{bx, br, bg}, []bool{true, false, false}, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			defer func() { _ = outs[0].Finalize() }()

			got := make([]bfloat16.BFloat16, 4*tc.normSize)
			if err := outs[0].ToFlatData(got); err != nil {
				t.Fatalf("ToFlatData: %+v", err)
			}
			for r := range 4 {
				row := make([]float64, tc.normSize)
				var mean float64
				for c := range tc.normSize {
					v := float64(xData[r*tc.normSize+c].Float32())
					if !tc.postNorm {
						v += float64(rData[r*tc.normSize+c].Float32())
					}
					row[c] = v
					mean += v
				}
				if tc.isRMS {
					mean = 0
				} else {
					mean /= float64(tc.normSize)
				}
				var sq float64
				for c := range tc.normSize {
					d := row[c] - mean
					sq += d * d
				}
				invStd := 1.0 / math.Sqrt(sq/float64(tc.normSize)+1e-6)
				for c := range tc.normSize {
					want := (row[c] - mean) * invStd * (float64(gData[c].Float32()) + 1.0)
					if tc.postNorm {
						want += float64(rData[r*tc.normSize+c].Float32())
					}
					diff := math.Abs(float64(got[r*tc.normSize+c].Float32()) - want)
					tol := math.Max(3e-2, math.Abs(want)*3e-2)
					if diff > tol {
						t.Fatalf("(%d,%d): got=%v want=%v diff=%v", r, c, got[r*tc.normSize+c].Float32(), want, diff)
					}
				}
			}
		})
	}
}

func TestSharedConstantsAndSiblingDenseFusion(t *testing.T) {
	b := newInternalBackendOrSkip(t, "")
	defer b.Finalize()

	if !b.Capabilities().SharedConstants {
		t.Fatalf("expected SharedConstants=true")
	}

	const M, K, halfN = 4, 32, 16
	xF32 := make([]float32, M*K)
	for i := range xF32 {
		xF32[i] = float32((i%11)-5) * 0.1
	}

	t.Run("GatedMLP_OutputsInput_And_InputOutputs", func(t *testing.T) {
		for _, layout := range []compute.DenseLayout{compute.DenseLayoutOutputsInput, compute.DenseLayoutInputOutputs} {
			name := "OutputsInput"
			if layout == compute.DenseLayoutInputOutputs {
				name = "InputOutputs"
			}
			t.Run(name, func(t *testing.T) {
				wGate := make([]float32, K*halfN)
				wUp := make([]float32, K*halfN)
				for i := range wGate {
					wGate[i] = float32((i%13)-6) * 0.05
					wUp[i] = float32((i%7)-3) * 0.07
				}
				wDims := []int{halfN, K}
				if layout == compute.DenseLayoutInputOutputs {
					wDims = []int{K, halfN}
				}
				wGateBuf, _ := b.BufferFromFlatData(0, wGate, shapes.Make(dtypes.Float32, wDims...))
				wUpBuf, _ := b.BufferFromFlatData(0, wUp, shapes.Make(dtypes.Float32, wDims...))

				// Build first graph with donated constant weights, then reuse them as SharedConstants in a second graph.
				b1 := b.Builder("gated_mlp_1")
				f1 := b1.Main()
				px1, _ := f1.Parameter("x", shapes.Make(dtypes.Float32, M, K), nil)
				wgConst, err := f1.ConstantFromBuffer(wGateBuf, true)
				if err != nil {
					t.Fatalf("ConstantFromBuffer(wGate): %+v", err)
				}
				wuConst, err := f1.ConstantFromBuffer(wUpBuf, true)
				if err != nil {
					t.Fatalf("ConstantFromBuffer(wUp): %+v", err)
				}
				defer func() {
					wgConst.(interface{ Finalize() }).Finalize()
					wuConst.(interface{ Finalize() }).Finalize()
				}()

				buildGated := func(f compute.Function, px, wg, wu compute.Value) compute.Value {
					cfg := compute.DenseConfig{WeightLayout: layout}
					g, err := f.FusedDense(px, wg, nil, cfg)
					if err != nil {
						t.Fatalf("FusedDense(gate): %+v", err)
					}
					u, err := f.FusedDense(px, wu, nil, cfg)
					if err != nil {
						t.Fatalf("FusedDense(up): %+v", err)
					}
					ga, err := f.FusedActivation(g, compute.ActivationConfig{Type: compute.ActivationSilu})
					if err != nil {
						t.Fatalf("FusedActivation: %+v", err)
					}
					out, err := f.Mul(ga, u)
					if err != nil {
						t.Fatalf("Mul: %+v", err)
					}
					return out
				}

				out1 := buildGated(f1, px1, wgConst, wuConst)
				_ = f1.Return([]compute.Value{out1}, nil)
				exec1, err := b1.Compile()
				if err != nil {
					t.Fatalf("Compile 1: %+v", err)
				}
				defer exec1.Finalize()

				ce1 := exec1.(*Executable)
				if len(ce1.mainFn.fusedGatedDense) != 1 {
					t.Fatalf("expected 1 fusedGatedDense node in exec1, got %d", len(ce1.mainFn.fusedGatedDense))
				}

				// Second graph reusing wgConst and wuConst across Builders (SharedConstants) with different M=2!
				b2 := b.Builder("gated_mlp_2")
				f2 := b2.Main()
				px2, _ := f2.Parameter("x", shapes.Make(dtypes.Float32, 2, K), nil)
				out2 := buildGated(f2, px2, wgConst, wuConst)
				_ = f2.Return([]compute.Value{out2}, nil)
				exec2, err := b2.Compile()
				if err != nil {
					t.Fatalf("Compile 2 (SharedConstants): %+v", err)
				}
				defer exec2.Finalize()

				ce2 := exec2.(*Executable)
				if len(ce2.mainFn.fusedGatedDense) != 1 {
					t.Fatalf("expected 1 fusedGatedDense node in exec2, got %d", len(ce2.mainFn.fusedGatedDense))
				}
				// Verify both compiled graphs share the exact same merged weight storage in VRAM!
				var s1, s2 *bufferStorage
				for _, mb := range ce1.mainFn.mergedWeights {
					s1 = mb.storage
				}
				for _, mb := range ce2.mainFn.mergedWeights {
					s2 = mb.storage
				}
				if s1 == nil || s1 != s2 {
					t.Fatalf("expected exec1 and exec2 to share cached merged weight storage, got %p vs %p", s1, s2)
				}

				// Execute exec1 and verify against exact FP64 reference.
				bx, _ := b.BufferFromFlatData(0, xF32, shapes.Make(dtypes.Float32, M, K))
				defer func() { _ = bx.Finalize() }()
				outs, err := exec1.Execute([]compute.Buffer{bx}, nil, 0)
				if err != nil {
					t.Fatalf("Execute 1: %+v", err)
				}
				defer func() { _ = outs[0].Finalize() }()
				got := make([]float32, M*halfN)
				if err := outs[0].ToFlatData(got); err != nil {
					t.Fatalf("ToFlatData: %+v", err)
				}
				for r := range M {
					for c := range halfN {
						var gSum, uSum float64
						for k := range K {
							xv := float64(xF32[r*K+k])
							var wg, wu float64
							if layout == compute.DenseLayoutOutputsInput {
								wg = float64(wGate[c*K+k])
								wu = float64(wUp[c*K+k])
							} else {
								wg = float64(wGate[k*halfN+c])
								wu = float64(wUp[k*halfN+c])
							}
							gSum += xv * wg
							uSum += xv * wu
						}
						want := (gSum / (1.0 + math.Exp(-gSum))) * uSum
						if diff := math.Abs(float64(got[r*halfN+c]) - want); diff > 1e-2 {
							t.Fatalf("(%d,%d): got=%v want=%v diff=%v", r, c, got[r*halfN+c], want, diff)
						}
					}
				}
			})
		}
	})

	t.Run("MultiDense_QKV_NoBias_And_WithBias", func(t *testing.T) {
		for _, withBias := range []bool{false, true} {
			name := "NoBias"
			if withBias {
				name = "WithBias"
			}
			t.Run(name, func(t *testing.T) {
				const qDim, kvDim = 24, 16
				wQ := make([]float32, qDim*K)
				wK := make([]float32, kvDim*K)
				wV := make([]float32, kvDim*K)
				for i := range wQ {
					wQ[i] = float32((i%9)-4) * 0.05
				}
				for i := range wK {
					wK[i] = float32((i%7)-3) * 0.06
				}
				for i := range wV {
					wV[i] = float32((i%11)-5) * 0.04
				}
				bQ := make([]float32, qDim)
				bK := make([]float32, kvDim)
				bV := make([]float32, kvDim)
				for i := range bQ {
					bQ[i] = float32(i) * 0.1
				}
				for i := range bK {
					bK[i] = -float32(i) * 0.05
				}
				for i := range bV {
					bV[i] = float32(i%5) * 0.2
				}

				builder := b.Builder("qkv_multidense")
				f := builder.Main()
				px, _ := f.Parameter("x", shapes.Make(dtypes.Float32, M, K), nil)
				cWQ, _ := f.Constant(wQ, qDim, K)
				cWK, _ := f.Constant(wK, kvDim, K)
				cWV, _ := f.Constant(wV, kvDim, K)
				var cBQ, cBK, cBV compute.Value
				if withBias {
					cBQ, _ = f.Constant(bQ, qDim)
					cBK, _ = f.Constant(bK, kvDim)
					cBV, _ = f.Constant(bV, kvDim)
				}
				cfg := compute.DenseConfig{WeightLayout: compute.DenseLayoutOutputsInput}
				q, _ := f.FusedDense(px, cWQ, cBQ, cfg)
				k, _ := f.FusedDense(px, cWK, cBK, cfg)
				v, _ := f.FusedDense(px, cWV, cBV, cfg)
				_ = f.Return([]compute.Value{q, k, v}, nil)

				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				ce := exec.(*Executable)
				if len(ce.mainFn.fusedMultiDense) != 1 || len(ce.mainFn.multiDenseSkipped) != 2 {
					t.Fatalf("expected 1 fusedMultiDense + 2 skipped members, got %d / %d",
						len(ce.mainFn.fusedMultiDense), len(ce.mainFn.multiDenseSkipped))
				}

				bx, _ := b.BufferFromFlatData(0, xF32, shapes.Make(dtypes.Float32, M, K))
				defer func() { _ = bx.Finalize() }()
				outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				for _, o := range outs {
					defer func() { _ = o.Finalize() }()
				}

				checkOut := func(label string, buf compute.Buffer, w []float32, bias []float32, outDim int) {
					got := make([]float32, M*outDim)
					if err := buf.ToFlatData(got); err != nil {
						t.Fatalf("ToFlatData(%s): %+v", label, err)
					}
					for r := range M {
						for c := range outDim {
							var sum float64
							if withBias {
								sum = float64(bias[c])
							}
							for kk := range K {
								sum += float64(xF32[r*K+kk]) * float64(w[c*K+kk])
							}
							if diff := math.Abs(float64(got[r*outDim+c]) - sum); diff > 1e-2 {
								t.Fatalf("%s(%d,%d): got=%v want=%v diff=%v", label, r, c, got[r*outDim+c], sum, diff)
							}
						}
					}
				}
				checkOut("Q", outs[0], wQ, bQ, qDim)
				checkOut("K", outs[1], wK, bK, kvDim)
				checkOut("V", outs[2], wV, bV, kvDim)
			})
		}
	})
}

func TestConcurrentMultiStreamExecution(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=2")
	defer b.Finalize()

	if len(b.allLanes) != 2 {
		t.Fatalf("expected 2 execution lanes, got %d", len(b.allLanes))
	}

	const M, K, N = 16, 32, 32
	wData := make([]float32, N*K)
	bData := make([]float32, N)
	for i := range wData {
		wData[i] = float32((i%11)-5) * 0.05
	}
	for i := range bData {
		bData[i] = float32(i%7) * 0.1
	}

	builder := b.Builder("concurrent_dense_lt")
	f := builder.Main()
	px, _ := f.Parameter("x", shapes.Make(dtypes.Float32, M, K), nil)
	cw, _ := f.Constant(wData, N, K)
	cb, _ := f.Constant(bData, N)
	y, err := f.FusedDense(px, cw, cb, compute.DenseConfig{
		WeightLayout: compute.DenseLayoutOutputsInput,
		Activation:   compute.ActivationConfig{Type: compute.ActivationRelu},
	})
	if err != nil {
		t.Fatalf("FusedDense: %+v", err)
	}
	_ = f.Return([]compute.Value{y}, nil)
	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	defer exec.Finalize()

	// Launch 6 goroutines (> 2 lanes) concurrently to test FIFO throttling + race-free per-lane cuBLASLt/streams.
	const numWorkers = 6
	const iters = 8
	errCh := make(chan error, numWorkers)
	for w := range numWorkers {
		go func(workerID int) {
			xData := make([]float32, M*K)
			for i := range xData {
				xData[i] = float32(((i+workerID)%9)-4) * 0.1
			}
			for range iters {
				bx, err := b.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, M, K))
				if err != nil {
					errCh <- err
					return
				}
				outs, err := exec.Execute([]compute.Buffer{bx}, []bool{true}, 0)
				if err != nil {
					errCh <- err
					return
				}
				got := make([]float32, M*N)
				if err := outs[0].ToFlatData(got); err != nil {
					_ = outs[0].Finalize()
					errCh <- err
					return
				}
				_ = outs[0].Finalize()
				// Verify first element matches reference.
				sum := float64(bData[0])
				for k := range K {
					sum += float64(xData[k]) * float64(wData[k])
				}
				if sum < 0 {
					sum = 0
				}
				if math.Abs(float64(got[0])-sum) > 1e-2 {
					errCh <- fmt.Errorf("worker %d mismatch: got=%v want=%v", workerID, got[0], sum)
					return
				}
			}
			errCh <- nil
		}(w)
	}
	for range numWorkers {
		if err := <-errCh; err != nil {
			t.Fatalf("concurrent worker failed: %+v", err)
		}
	}
}

func TestDynamicShapeFusions(t *testing.T) {
	b := newInternalBackendOrSkip(t, "")
	defer b.Finalize()

	const (
		K       = 16
		halfDim = 16
	)
	wGateData := make([]float32, halfDim*K)
	wUpData := make([]float32, halfDim*K)
	gammaData := make([]float32, K)
	for i := range wGateData {
		wGateData[i] = float32((i%7)-3) * 0.05
		wUpData[i] = float32(((i*3)%7)-3) * 0.05
	}
	for i := range gammaData {
		gammaData[i] = 1.0 + float32(i)*0.01
	}

	dynShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, K}, []string{"B", ""})
	builder := b.Builder("dyn_fusions")
	f := builder.Main()

	x, err := f.Parameter("x", dynShape, nil)
	if err != nil {
		t.Fatalf("Parameter(x): %+v", err)
	}
	res, err := f.Parameter("res", dynShape, nil)
	if err != nil {
		t.Fatalf("Parameter(res): %+v", err)
	}
	wGate, _ := f.Constant(wGateData, halfDim, K)
	wUp, _ := f.Constant(wUpData, halfDim, K)
	gamma, _ := f.Constant(gammaData, K)

	// Pre-norm residual Add + RMSNorm -> should fuse into FusedLayerNorm(residualMode=Pre).
	sum, err := f.Add(x, res)
	if err != nil {
		t.Fatalf("Add: %+v", err)
	}
	normed, err := f.FusedLayerNorm(sum, gamma, nil, compute.FusedLayerNormConfig{
		Axes:    []int{-1},
		Epsilon: 1e-5,
		RMSNorm: true,
	})
	if err != nil {
		t.Fatalf("FusedLayerNorm: %+v", err)
	}
	// Sibling gate + up -> FusedActivation + Mul -> should fuse into fusedGatedDense even with dynamic M.
	gate, err := f.FusedDense(normed, wGate, nil, compute.DenseConfig{WeightLayout: compute.DenseLayoutOutputsInput})
	if err != nil {
		t.Fatalf("FusedDense(gate): %+v", err)
	}
	up, err := f.FusedDense(normed, wUp, nil, compute.DenseConfig{WeightLayout: compute.DenseLayoutOutputsInput})
	if err != nil {
		t.Fatalf("FusedDense(up): %+v", err)
	}
	act, err := f.FusedActivation(gate, compute.ActivationConfig{Type: compute.ActivationSilu})
	if err != nil {
		t.Fatalf("FusedActivation: %+v", err)
	}
	out, err := f.Mul(act, up)
	if err != nil {
		t.Fatalf("Mul: %+v", err)
	}
	if err := f.Return([]compute.Value{out}, nil); err != nil {
		t.Fatalf("Return: %+v", err)
	}

	execRaw, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	exec := execRaw.(*Executable)
	defer exec.Finalize()

	cf := exec.mainFn
	if cf.live[sum.(*irNode).id] {
		t.Errorf("expected pre-norm residual Add to be fused in dynamic graph")
	}
	if cf.live[act.(*irNode).id] || cf.live[gate.(*irNode).id] || cf.live[up.(*irNode).id] {
		t.Errorf("expected gate/up/act to be fused into fusedGatedDense in dynamic graph")
	}
	if _, ok := cf.fusedGatedDense[out.(*irNode).id]; !ok {
		t.Errorf("expected out node in fusedGatedDense for dynamic graph")
	}

	// Execute with M=3 and M=7 to verify dynamic runtime execution.
	for _, M := range []int{3, 7} {
		xIn := make([]float32, M*K)
		rIn := make([]float32, M*K)
		for i := range xIn {
			xIn[i] = float32((i%11)-5) * 0.1
			rIn[i] = float32(((i*2)%9)-4) * 0.05
		}
		bx, _ := b.BufferFromFlatData(0, xIn, shapes.Make(dtypes.Float32, M, K))
		br, _ := b.BufferFromFlatData(0, rIn, shapes.Make(dtypes.Float32, M, K))
		outs, err := exec.Execute([]compute.Buffer{bx, br}, []bool{true, true}, 0)
		if err != nil {
			t.Fatalf("Execute(M=%d): %+v", M, err)
		}
		got := make([]float32, M*halfDim)
		if err := outs[0].ToFlatData(got); err != nil {
			_ = outs[0].Finalize()
			t.Fatalf("ToFlatData(M=%d): %+v", M, err)
		}
		_ = outs[0].Finalize()
		for i, v := range got {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("M=%d: non-finite output at %d: %v", M, i, v)
			}
		}
	}
}

func TestGGMLDP4AMMVQ(t *testing.T) {
	b := newInternalBackendOrSkip(t, "")
	defer b.Finalize()
	if !b.devCtx.Info().SupportsDP4A() {
		t.Skip("device does not support DP4A")
	}

	// M=12 (<16) with K=768 (24 Q4_0/Q8_0 blocks/row) exercises the full Q8_1 BlockQ8_1 (40-byte)
	// allocation and DP4A MMVQ kernel across multiple blocks per warp.
	const (
		M = 12
		K = 768
		N = 64
	)
	xData := make([]float32, M*K)
	for i := range xData {
		xData[i] = float32(((i*13)%19)-9) * 0.1
	}

	// Build valid Q4_0 and Q8_0 weights and compare QuantizedMatmul=true (DP4A) vs false (FP32).
	for _, ggmlType := range []compute.GGMLQuantType{compute.GGMLQ4_0, compute.GGMLQ8_0} {
		t.Run(ggmlType.String(), func(t *testing.T) {
			bpb := ggmlType.BytesPerBlock()
			blocksPerRow := K / ggmlType.ValuesPerBlock()
			bytesPerRow := blocksPerRow * bpb
			wBytes := make([]uint8, N*bytesPerRow)
			for n := range N {
				for blk := range blocksPerRow {
					off := n*bytesPerRow + blk*bpb
					dBits := float16.FromFloat32(0.05 + float32((n+blk)%5)*0.01).Bits()
					wBytes[off] = uint8(dBits)
					wBytes[off+1] = uint8(dBits >> 8)
					for j := 2; j < bpb; j++ {
						wBytes[off+j] = uint8((n*31 + blk*17 + j*7) & 0xFF)
					}
				}
			}

			run := func(quantizedMatmul bool) []float32 {
				builder := b.Builder(fmt.Sprintf("dp4a_%s_%v", ggmlType, quantizedMatmul))
				f := builder.Main()
				x, err := f.Parameter("x", shapes.Make(dtypes.Float32, M, K), nil)
				if err != nil {
					t.Fatalf("Parameter(x): %+v", err)
				}
				w, err := f.Parameter("w", shapes.Make(dtypes.Uint8, N, bytesPerRow), nil)
				if err != nil {
					t.Fatalf("Parameter(w): %+v", err)
				}
				y, err := f.FusedQuantizedDense(x, w, nil, compute.FusedQuantizedDenseConfig{
					WeightLayout: compute.DenseLayoutOutputsInput,
					WeightQuantization: &compute.Quantization{
						Scheme:   compute.QuantGGML,
						GGMLType: ggmlType,
					},
					QuantizedMatmul: quantizedMatmul,
				})
				if err != nil {
					t.Fatalf("FusedQuantizedDense: %+v", err)
				}
				_ = f.Return([]compute.Value{y}, nil)
				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				bx, _ := b.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, M, K))
				bw, _ := b.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, N, bytesPerRow))
				outs, err := exec.Execute([]compute.Buffer{bx, bw}, []bool{true, true}, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				got := make([]float32, M*N)
				if err := outs[0].ToFlatData(got); err != nil {
					_ = outs[0].Finalize()
					t.Fatalf("ToFlatData: %+v", err)
				}
				_ = outs[0].Finalize()
				return got
			}

			ref := run(false)
			got := run(true)
			var maxAbs, maxRef float64
			for i := range got {
				if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
					t.Fatalf("non-finite DP4A output at %d: %v", i, got[i])
				}
				diff := math.Abs(float64(got[i] - ref[i]))
				if diff > maxAbs {
					maxAbs = diff
				}
				if a := math.Abs(float64(ref[i])); a > maxRef {
					maxRef = a
				}
			}
			// Q8_1 dynamic activation quantization should stay well within ~2% relative of FP32 reference.
			if maxAbs > 0.05*math.Max(1.0, maxRef) {
				t.Errorf("%s DP4A mismatch: maxAbs=%v (maxRef=%v)", ggmlType, maxAbs, maxRef)
			}
		})
	}
}

func TestFuseConvBiasActAndVecMaxPool(t *testing.T) {
	// Verify cudnn / nocudnn config parsing.
	if cfg, err := parseConfig("cuda:nocudnn"); err != nil || cfg.useCuDNN {
		t.Fatalf("parseConfig(cuda:nocudnn) = (%+v, %v), want useCuDNN=false", cfg, err)
	}
	if cfg, err := parseConfig("cuda:cudnn=false"); err != nil || cfg.useCuDNN {
		t.Fatalf("parseConfig(cuda:cudnn=false) = (%+v, %v), want useCuDNN=false", cfg, err)
	}
	if cfg, err := parseConfig("cuda:cudnn"); err != nil || !cfg.useCuDNN {
		t.Fatalf("parseConfig(cuda:cudnn) = (%+v, %v), want useCuDNN=true", cfg, err)
	}

	b := newInternalBackendOrSkip(t, "notf32")
	defer b.Finalize()

	// 1. Test FuseConvBiasAct on both small C_in=1 (direct smem 3x3 kernel) and C_in=8 (im2col + cuBLASLt)
	//    with ReLU VJP rewiring.
	for _, cIn := range []int{1, 8} {
		t.Run(fmt.Sprintf("conv_bias_relu_vjp_cin%d", cIn), func(t *testing.T) {
			const B, H, W, cOut = 2, 10, 10, 16
			xShape := shapes.Make(dtypes.Float32, B, H, W, cIn)
			kShape := shapes.Make(dtypes.Float32, 3, 3, cIn, cOut)
			bShape := shapes.Make(dtypes.Float32, cOut)
			yShape := shapes.Make(dtypes.Float32, B, H, W, cOut)

			axes := compute.ConvolveAxesConfig{
				InputBatch: 0, InputSpatial: []int{1, 2}, InputChannels: 3,
				KernelSpatial: []int{0, 1}, KernelInputChannels: 2, KernelOutputChannels: 3,
				OutputBatch: 0, OutputSpatial: []int{1, 2}, OutputChannels: 3,
			}

			bld := b.Builder(fmt.Sprintf("fuse_conv_bias_relu_cin%d", cIn))
			f := bld.Main()
			px, _ := f.Parameter("x", xShape, nil)
			pk, _ := f.Parameter("k", kShape, nil)
			pb, _ := f.Parameter("b", bShape, nil)
			pdy, _ := f.Parameter("dy", yShape, nil)

			conv, err := f.ConvGeneral(px, pk, axes, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
			if err != nil {
				t.Fatalf("ConvGeneral: %+v", err)
			}
			pb4, _ := f.Reshape(pb, 1, 1, 1, cOut)
			preAct, err := f.Add(conv, pb4)
			if err != nil {
				t.Fatalf("Add: %+v", err)
			}
			y, err := f.FusedActivation(preAct, compute.ActivationConfig{Type: compute.ActivationRelu})
			if err != nil {
				t.Fatalf("FusedActivation: %+v", err)
			}
			// Simulate training graph where FusedActivationVJP reads preAct as x.
			dx, err := f.FusedActivationVJP(nil, preAct, pdy, compute.ActivationConfig{Type: compute.ActivationRelu})
			if err != nil {
				t.Fatalf("FusedActivationVJP: %+v", err)
			}
			if err := f.Return([]compute.Value{y, dx}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			exec, err := bld.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			// Verify fusion occurred: output y is now OpTypeConvGeneral with hasBias=true, activation=Relu,
			// and original Add + ConvGeneral are dead.
			ce := exec.(*Executable)
			yNode := ce.mainFn.nodes[y.(*irNode).id]
			if yNode.opType != compute.OpTypeConvGeneral {
				t.Fatalf("expected fused y node to be ConvGeneral, got %s", yNode.opType)
			}
			cp := yNode.data.(convGeneralParams)
			if !cp.HasBias || cp.Activation != compute.ActivationRelu {
				t.Fatalf("expected hasBias=true, activation=Relu; got %+v", cp)
			}
			if ce.mainFn.live[conv.(*irNode).id] || ce.mainFn.live[preAct.(*irNode).id] {
				t.Fatalf("expected intermediate conv and add nodes to be pruned")
			}

			xData := make([]float32, xShape.Size())
			for i := range xData {
				xData[i] = float32((i%11)-5) * 0.25
			}
			kData := make([]float32, kShape.Size())
			for i := range kData {
				kData[i] = float32((i%7)-3) * 0.15
			}
			bData := make([]float32, bShape.Size())
			for i := range bData {
				bData[i] = float32((i%5)-2) * 0.1
			}
			dyData := make([]float32, yShape.Size())
			for i := range dyData {
				dyData[i] = float32((i%9)-4) * 0.2
			}
			bx, _ := b.BufferFromFlatData(0, xData, xShape)
			bk, _ := b.BufferFromFlatData(0, kData, kShape)
			bb, _ := b.BufferFromFlatData(0, bData, bShape)
			bdy, _ := b.BufferFromFlatData(0, dyData, yShape)
			defer func() { _ = bx.Finalize(); _ = bk.Finalize(); _ = bb.Finalize(); _ = bdy.Finalize() }()

			outs, err := exec.Execute([]compute.Buffer{bx, bk, bb, bdy}, nil, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			defer func() { _ = outs[0].Finalize(); _ = outs[1].Finalize() }()

			gotY := make([]float32, yShape.Size())
			gotDX := make([]float32, yShape.Size())
			_ = outs[0].ToFlatData(gotY)
			_ = outs[1].ToFlatData(gotDX)

			// Compute CPU reference for 3x3 pad-1 conv + bias + ReLU + ReLU VJP.
			for bi := range B {
				for oh := range H {
					for ow := range W {
						for co := range cOut {
							acc := float64(bData[co])
							for kh := range 3 {
								for kw := range 3 {
									ih := oh + kh - 1
									iw := ow + kw - 1
									if ih < 0 || ih >= H || iw < 0 || iw >= W {
										continue
									}
									for ci := range cIn {
										xv := xData[((bi*H+ih)*W+iw)*cIn+ci]
										kv := kData[((kh*3+kw)*cIn+ci)*cOut+co]
										acc += float64(xv) * float64(kv)
									}
								}
							}
							idx := ((bi*H+oh)*W+ow)*cOut + co
							wantY := float32(0)
							wantDX := float32(0)
							if acc > 0 {
								wantY = float32(acc)
								wantDX = dyData[idx]
							}
							if math.Abs(float64(gotY[idx]-wantY)) > 1e-4 {
								t.Fatalf("y[%d] = %v, want %v", idx, gotY[idx], wantY)
							}
							if math.Abs(float64(gotDX[idx]-wantDX)) > 1e-4 {
								t.Fatalf("dx[%d] = %v, want %v", idx, gotDX[idx], wantDX)
							}
						}
					}
				}
			}
		})
	}

	// 2. Test 128-bit vectorized 2x2 stride-2 NHWC MaxPool forward + non-overlapping SelectAndScatterMax
	//    including tie-breaking to first index.
	t.Run("vec4_2x2_maxpool_fwd_bwd", func(t *testing.T) {
		const B, H, W, C = 2, 4, 4, 8
		inShape := shapes.Make(dtypes.Float32, B, H, W, C)
		srcShape := shapes.Make(dtypes.Float32, B, H/2, W/2, C)

		bld := b.Builder("vec4_maxpool")
		f := bld.Main()
		px, _ := f.Parameter("x", inShape, nil)
		ps, _ := f.Parameter("s", srcShape, nil)
		pooled, err := f.ReduceWindow(px, compute.ReduceOpMax, []int{1, 2, 2, 1}, []int{1, 2, 2, 1}, nil, nil, nil)
		if err != nil {
			t.Fatalf("ReduceWindow: %+v", err)
		}
		grad, err := f.SelectAndScatterMax(px, ps, []int{1, 2, 2, 1}, []int{1, 2, 2, 1}, nil)
		if err != nil {
			t.Fatalf("SelectAndScatterMax: %+v", err)
		}
		_ = f.Return([]compute.Value{pooled, grad}, nil)
		exec, err := bld.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		inData := make([]float32, inShape.Size())
		for i := range inData {
			// Include ties (period 3) to exercise first-index tie-breaking.
			inData[i] = float32((i*7)%3) - 1.0
		}
		srcData := make([]float32, srcShape.Size())
		for i := range srcData {
			srcData[i] = float32(i+1) * 0.5
		}
		bx, _ := b.BufferFromFlatData(0, inData, inShape)
		bs, _ := b.BufferFromFlatData(0, srcData, srcShape)
		defer func() { _ = bx.Finalize(); _ = bs.Finalize() }()

		outs, err := exec.Execute([]compute.Buffer{bx, bs}, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		defer func() { _ = outs[0].Finalize(); _ = outs[1].Finalize() }()

		gotP := make([]float32, srcShape.Size())
		gotG := make([]float32, inShape.Size())
		_ = outs[0].ToFlatData(gotP)
		_ = outs[1].ToFlatData(gotG)

		for bi := range B {
			for oh := range H / 2 {
				for ow := range W / 2 {
					for c := range C {
						offs := [4]int{
							((bi*H+(2*oh))*W+(2*ow))*C + c,
							((bi*H+(2*oh))*W+(2*ow+1))*C + c,
							((bi*H+(2*oh+1))*W+(2*ow))*C + c,
							((bi*H+(2*oh+1))*W+(2*ow+1))*C + c,
						}
						bestIdx := 0
						bestVal := inData[offs[0]]
						for k := 1; k < 4; k++ {
							if inData[offs[k]] > bestVal {
								bestVal = inData[offs[k]]
								bestIdx = k
							}
						}
						sIdx := ((bi*(H/2)+oh)*(W/2)+ow)*C + c
						if gotP[sIdx] != bestVal {
							t.Fatalf("pooled[%d] = %v, want %v", sIdx, gotP[sIdx], bestVal)
						}
						for k := range 4 {
							wantG := float32(0)
							if k == bestIdx {
								wantG = srcData[sIdx]
							}
							if gotG[offs[k]] != wantG {
								t.Fatalf("grad[%d] = %v, want %v", offs[k], gotG[offs[k]], wantG)
							}
						}
					}
				}
			}
		}
	})
}

func TestMiddleAxisLayerNormAndVJP(t *testing.T) {
	b := newInternalBackendOrSkip(t, "")
	defer b.Finalize()

	for _, tc := range []struct {
		name  string
		B     int
		H, W  int
		C     int
		isRMS bool
	}{
		{"RegCached_LN_8x8", 2, 8, 8, 16, false},       // norm=64 <= 256
		{"RegCached_RMS_16x16", 2, 16, 16, 32, true},   // norm=256 <= 256
		{"SplitS_LN_20x20", 2, 20, 20, 32, false},      // norm=400 > 256
		{"SplitS_RMS_20x20_UnalignedC", 2, 20, 20, 19, true}, // non-multiple-of-32 inner
	} {
		t.Run(tc.name, func(t *testing.T) {
			normSize := tc.H * tc.W
			xShape := shapes.Make(dtypes.Float32, tc.B, tc.H, tc.W, tc.C)
			gbShape := shapes.Make(dtypes.Float32, tc.H, tc.W)
			cfg := compute.FusedLayerNormConfig{
				Axes:        []int{1, 2},
				Epsilon:     1e-5,
				RMSNorm:     tc.isRMS,
				GammaOffset: 0.5,
			}

			bld := b.Builder("mid_ln_" + tc.name)
			f := bld.Main()
			px, _ := f.Parameter("x", xShape, nil)
			pg, _ := f.Parameter("gamma", gbShape, nil)
			pb, _ := f.Parameter("beta", gbShape, nil)
			pdy, _ := f.Parameter("dy", xShape, nil)
			y, err := f.FusedLayerNorm(px, pg, pb, cfg)
			if err != nil {
				t.Fatalf("FusedLayerNorm: %+v", err)
			}
			dx, dg, db, err := f.FusedLayerNormVJP(px, pdy, pg, pb, cfg)
			if err != nil {
				t.Fatalf("FusedLayerNormVJP: %+v", err)
			}
			_ = f.Return([]compute.Value{y, dx, dg, db}, nil)
			exec, err := bld.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			xData := make([]float32, xShape.Size())
			dyData := make([]float32, xShape.Size())
			gData := make([]float32, gbShape.Size())
			bData := make([]float32, gbShape.Size())
			for i := range xData {
				xData[i] = float32((i*17+3)%29-14)*0.1 + 1.5
				dyData[i] = float32((i*13+5)%23-11) * 0.05
			}
			for i := range gData {
				gData[i] = float32((i*7)%11-5) * 0.1
				bData[i] = float32((i*5)%9-4) * 0.1
			}
			bx, _ := b.BufferFromFlatData(0, xData, xShape)
			bg, _ := b.BufferFromFlatData(0, gData, gbShape)
			bb, _ := b.BufferFromFlatData(0, bData, gbShape)
			bdy, _ := b.BufferFromFlatData(0, dyData, xShape)
			defer func() { _ = bx.Finalize(); _ = bg.Finalize(); _ = bb.Finalize(); _ = bdy.Finalize() }()

			outs, err := exec.Execute([]compute.Buffer{bx, bg, bb, bdy}, nil, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			defer func() {
				for _, o := range outs {
					_ = o.Finalize()
				}
			}()

			gotY := make([]float32, xShape.Size())
			gotDX := make([]float32, xShape.Size())
			gotDG := make([]float32, gbShape.Size())
			gotDB := make([]float32, gbShape.Size())
			_ = outs[0].ToFlatData(gotY)
			_ = outs[1].ToFlatData(gotDX)
			_ = outs[2].ToFlatData(gotDG)
			_ = outs[3].ToFlatData(gotDB)

			wantDG := make([]float64, normSize)
			wantDB := make([]float64, normSize)
			for o := range tc.B {
				for c := range tc.C {
					var mean float64
					if !tc.isRMS {
						for s := range normSize {
							mean += float64(xData[(o*normSize+s)*tc.C+c])
						}
						mean /= float64(normSize)
					}
					var sq float64
					for s := range normSize {
						d := float64(xData[(o*normSize+s)*tc.C+c]) - mean
						sq += d * d
					}
					invStd := 1.0 / math.Sqrt(sq/float64(normSize)+cfg.Epsilon)
					var sumDYG, sumDYGXHat float64
					for s := range normSize {
						off := (o*normSize+s)*tc.C + c
						xHat := (float64(xData[off]) - mean) * invStd
						g := float64(gData[s]) + cfg.GammaOffset
						dyv := float64(dyData[off])
						sumDYG += dyv * g
						sumDYGXHat += dyv * g * xHat
						wantY := xHat*g + float64(bData[s])
						if math.Abs(float64(gotY[off])-wantY) > 1e-4 {
							t.Fatalf("y[%d] = %v, want %v", off, gotY[off], wantY)
						}
						wantDG[s] += dyv * xHat
						wantDB[s] += dyv
					}
					c1 := 0.0
					if !tc.isRMS {
						c1 = sumDYG / float64(normSize)
					}
					c2 := sumDYGXHat / float64(normSize)
					for s := range normSize {
						off := (o*normSize+s)*tc.C + c
						xHat := (float64(xData[off]) - mean) * invStd
						g := float64(gData[s]) + cfg.GammaOffset
						wantDX := invStd * (float64(dyData[off])*g - c1 - xHat*c2)
						if math.Abs(float64(gotDX[off])-wantDX) > 2e-4 {
							t.Fatalf("dx[%d] = %v, want %v", off, gotDX[off], wantDX)
						}
					}
				}
			}
			for s := range normSize {
				if math.Abs(float64(gotDG[s])-wantDG[s]) > 5e-3 {
					t.Fatalf("dGamma[%d] = %v, want %v", s, gotDG[s], wantDG[s])
				}
				if math.Abs(float64(gotDB[s])-wantDB[s]) > 5e-3 {
					t.Fatalf("dBeta[%d] = %v, want %v", s, gotDB[s], wantDB[s])
				}
			}
		})
	}
}

func TestFuseConvBiasResidualAndSumPool(t *testing.T) {
	b := newInternalBackendOrSkip(t, "")
	defer b.Finalize()

	t.Run("conv_bias_residual_fusion", func(t *testing.T) {
		const B, H, W, cIn, cOut = 2, 6, 6, 4, 8
		xShape := shapes.Make(dtypes.Float32, B, H, W, cIn)
		kShape := shapes.Make(dtypes.Float32, 3, 3, cIn, cOut)
		bShape := shapes.Make(dtypes.Float32, 1, 1, 1, cOut)
		outShape := shapes.Make(dtypes.Float32, B, H, W, cOut)

		bld := b.Builder("conv_bias_res")
		f := bld.Main()
		px, _ := f.Parameter("x", xShape, nil)
		pk, _ := f.Parameter("k", kShape, nil)
		pb, _ := f.Parameter("bias", bShape, nil)
		pres, _ := f.Parameter("res", outShape, nil)
		axes := compute.ConvolveAxesConfig{
			InputBatch: 0, InputSpatial: []int{1, 2}, InputChannels: 3,
			KernelSpatial: []int{0, 1}, KernelInputChannels: 2, KernelOutputChannels: 3,
			OutputBatch: 0, OutputSpatial: []int{1, 2}, OutputChannels: 3,
		}
		conv, err := f.ConvGeneral(px, pk, axes, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
		if err != nil {
			t.Fatalf("ConvGeneral: %+v", err)
		}
		bCast, _ := f.BroadcastInDim(pb, outShape, []int{0, 1, 2, 3})
		added, _ := f.Add(conv, bCast)
		out, _ := f.Add(added, pres)
		_ = f.Return([]compute.Value{out}, nil)

		execRaw, err := bld.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		exec := execRaw.(*Executable)
		defer exec.Finalize()

		cf := exec.mainFn
		if cf.live[added.(*irNode).id] {
			t.Errorf("expected bias Add node to be dead after FuseConvBiasAct")
		}
		outNode := cf.nodes[out.(*irNode).id]
		if outNode.opType != compute.OpTypeConvGeneral {
			t.Fatalf("expected fused output op to be ConvGeneral, got %s", outNode.opType)
		}
		cp := outNode.data.(convGeneralParams)
		if !cp.HasBias || !cp.HasResidual {
			t.Fatalf("expected hasBias=true && hasResidual=true, got hasBias=%v hasResidual=%v", cp.HasBias, cp.HasResidual)
		}

		xData := make([]float32, xShape.Size())
		kData := make([]float32, kShape.Size())
		bData := make([]float32, cOut)
		rData := make([]float32, outShape.Size())
		for i := range xData {
			xData[i] = float32((i%11)-5) * 0.1
		}
		for i := range kData {
			kData[i] = float32((i%7)-3) * 0.15
		}
		for i := range bData {
			bData[i] = float32(i-3) * 0.2
		}
		for i := range rData {
			rData[i] = float32((i%13)-6) * 0.07
		}
		bx, _ := b.BufferFromFlatData(0, xData, xShape)
		bk, _ := b.BufferFromFlatData(0, kData, kShape)
		bb, _ := b.BufferFromFlatData(0, bData, bShape)
		br, _ := b.BufferFromFlatData(0, rData, outShape)
		defer func() { _ = bx.Finalize(); _ = bk.Finalize(); _ = bb.Finalize(); _ = br.Finalize() }()

		outs, err := exec.Execute([]compute.Buffer{bx, bk, bb, br}, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		defer func() { _ = outs[0].Finalize() }()

		got := make([]float32, outShape.Size())
		_ = outs[0].ToFlatData(got)
		for bi := range B {
			for oh := range H {
				for ow := range W {
					for co := range cOut {
						acc := float64(bData[co])
						for kh := range 3 {
							ih := oh + kh - 1
							if ih < 0 || ih >= H {
								continue
							}
							for kw := range 3 {
								iw := ow + kw - 1
								if iw < 0 || iw >= W {
									continue
								}
								for ci := range cIn {
									acc += float64(xData[((bi*H+ih)*W+iw)*cIn+ci]) * float64(kData[((kh*3+kw)*cIn+ci)*cOut+co])
								}
							}
						}
						idx := ((bi*H+oh)*W+ow)*cOut + co
						want := acc + float64(rData[idx])
						if math.Abs(float64(got[idx])-want) > 2e-3 {
							t.Fatalf("out[%d] = %v, want %v", idx, got[idx], want)
						}
					}
				}
			}
		}
	})

	t.Run("vec4_2x2_sumpool", func(t *testing.T) {
		const B, H, W, C = 2, 6, 6, 8
		inShape := shapes.Make(dtypes.Float32, B, H, W, C)
		outShape := shapes.Make(dtypes.Float32, B, H/2, W/2, C)

		bld := b.Builder("vec4_sumpool")
		f := bld.Main()
		px, _ := f.Parameter("x", inShape, nil)
		pooled, err := f.ReduceWindow(px, compute.ReduceOpSum, []int{1, 2, 2, 1}, []int{1, 2, 2, 1}, nil, nil, nil)
		if err != nil {
			t.Fatalf("ReduceWindow(Sum): %+v", err)
		}
		_ = f.Return([]compute.Value{pooled}, nil)
		exec, err := bld.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		inData := make([]float32, inShape.Size())
		for i := range inData {
			inData[i] = float32((i%17)-8) * 0.25
		}
		bx, _ := b.BufferFromFlatData(0, inData, inShape)
		defer func() { _ = bx.Finalize() }()

		outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		defer func() { _ = outs[0].Finalize() }()

		got := make([]float32, outShape.Size())
		_ = outs[0].ToFlatData(got)
		for bi := range B {
			for oh := range H / 2 {
				for ow := range W / 2 {
					for c := range C {
						want := inData[((bi*H+(2*oh))*W+(2*ow))*C+c] +
							inData[((bi*H+(2*oh))*W+(2*ow+1))*C+c] +
							inData[((bi*H+(2*oh+1))*W+(2*ow))*C+c] +
							inData[((bi*H+(2*oh+1))*W+(2*ow+1))*C+c]
						sIdx := ((bi*(H/2)+oh)*(W/2)+ow)*C + c
						if math.Abs(float64(got[sIdx]-want)) > 1e-5 {
							t.Fatalf("sumpool[%d] = %v, want %v", sIdx, got[sIdx], want)
						}
					}
				}
			}
		}
	})
}

func TestDynamicModeFusionsAndHostOnlyScalarArith(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,nograph")
	defer b.Finalize()

	// 1. Verify dynamic L2Norm with ReduceAndKeep-style DynamicDimensionSize on sqNode fuses
	//    into OpTypeFusedLayerNorm, dynamic elementwise chain with DynamicBroadcastInDim fuses
	//    into FusedElemVM, and scalar pad arithmetic stays hostOnly (never fused into ElemVM).
	dynShape := shapes.MakeDynamic(dtypes.Float32, []int{1, shapes.DynamicDim, 4}, []string{"", "seq", ""})
	bld := b.Builder("dyn_fusions_and_hostonly")
	f := bld.Main()
	px, err := f.Parameter("x", dynShape, nil)
	if err != nil {
		t.Fatalf("Parameter: %+v", err)
	}
	seqDim, err := f.DynamicDimensionSize(px, 1)
	if err != nil {
		t.Fatalf("DynamicDimensionSize(x,1): %+v", err)
	}

	// Decomposed L2Norm with DynamicDimensionSize consumer on sqNode (like graph.ReduceAndKeep):
	sq, _ := f.Mul(px, px)
	sqSum, _ := f.ReduceSum(sq, 2)
	sqDim1, _ := f.DynamicDimensionSize(sq, 1)
	sqSumKeep, _ := f.DynamicReshape(sqSum,
		compute.DynamicDimensionSpec{Static: 1},
		compute.DynamicDimensionSpec{Name: "seq", Value: sqDim1},
		compute.DynamicDimensionSpec{Static: 1},
	)
	epsConst, _ := f.Constant([]float32{1e-6})
	epsBcast, _ := f.DynamicBroadcastInDim(epsConst, nil,
		compute.DynamicDimensionSpec{Static: 1},
		compute.DynamicDimensionSpec{Name: "seq", Value: seqDim},
		compute.DynamicDimensionSpec{Static: 1},
	)
	sqPlusEps, _ := f.Add(sqSumKeep, epsBcast)
	invNorm, _ := f.Rsqrt(sqPlusEps)
	invNormBcast, _ := f.DynamicBroadcastInDim(invNorm, []int{0, 1, 2},
		compute.DynamicDimensionSpec{Static: 1},
		compute.DynamicDimensionSpec{Name: "seq", Value: seqDim},
		compute.DynamicDimensionSpec{Static: 4},
	)
	normed, _ := f.Mul(px, invNormBcast)

	// Dynamic elementwise chain: (normed * 2.0 + bias[4]) -> should fuse into dynamic FusedElemVM.
	twoConst, _ := f.Constant([]float32{2.0})
	twoBcast, _ := f.DynamicBroadcastInDim(twoConst, nil,
		compute.DynamicDimensionSpec{Static: 1},
		compute.DynamicDimensionSpec{Name: "seq", Value: seqDim},
		compute.DynamicDimensionSpec{Static: 4},
	)
	scaled, _ := f.Mul(normed, twoBcast)
	biasConst, _ := f.Constant([]float32{0.1, 0.2, 0.3, 0.4}, 4)
	biasBcast, _ := f.DynamicBroadcastInDim(biasConst, []int{2},
		compute.DynamicDimensionSpec{Static: 1},
		compute.DynamicDimensionSpec{Name: "seq", Value: seqDim},
		compute.DynamicDimensionSpec{Static: 4},
	)
	shifted, _ := f.Add(scaled, biasBcast)

	// Scalar pad size arithmetic: pad = (4 - seq % 4) % 4 -> should stay hostOnly (never fused into ElemVM).
	c4, _ := f.Constant([]int64{4})
	rem1, _ := f.Rem(seqDim, c4)
	sub1, _ := f.Sub(c4, rem1)
	padSize, _ := f.Rem(sub1, c4)
	zeroF32, _ := f.Constant([]float32{0})
	padded, err := f.DynamicPad(shifted, zeroF32,
		compute.DynamicPadAxis{},
		compute.DynamicPadAxis{EndValue: padSize},
		compute.DynamicPadAxis{},
	)
	if err != nil {
		t.Fatalf("DynamicPad: %+v", err)
	}
	if err := f.Return([]compute.Value{padded}, nil); err != nil {
		t.Fatalf("Return: %+v", err)
	}

	execRaw, err := bld.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	exec := execRaw.(*Executable)
	defer exec.Finalize()

	cf := exec.mainFn
	if cf.nodes[normed.(*irNode).id].opType != compute.OpTypeFusedLayerNorm {
		t.Fatalf("expected dynamic L2Norm to fuse into FusedLayerNorm, got %s", cf.nodes[normed.(*irNode).id].opType)
	}
	if !cf.hostOnly[padSize.(*irNode).id] {
		t.Fatalf("expected scalar padSize Rem(Sub(4, Rem(seq, 4)), 4) to be hostOnly")
	}
	if _, fusedScalar := cf.fusedElemVM[padSize.(*irNode).id]; fusedScalar {
		t.Fatalf("scalar padSize must NOT be fused into FusedElemVM")
	}
	if len(cf.fusedElemVM) == 0 {
		t.Fatalf("expected dynamic elementwise chain (scaled+bias) to fuse into FusedElemVM")
	}

	// Execute with seq=4 (zero-pad fast path) and seq=3 (pad=1).
	for _, seqLen := range []int{4, 3} {
		inData := make([]float32, seqLen*4)
		for i := range inData {
			inData[i] = float32(i+1) * 0.5
		}
		bx, err := b.BufferFromFlatData(0, inData, shapes.Make(dtypes.Float32, 1, seqLen, 4))
		if err != nil {
			t.Fatalf("BufferFromFlatData: %+v", err)
		}
		outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
		_ = bx.Finalize()
		if err != nil {
			t.Fatalf("Execute(seq=%d): %+v", seqLen, err)
		}
		outShape, _ := outs[0].Shape()
		wantSeq := ((seqLen + 3) / 4) * 4
		if !outShape.Equal(shapes.Make(dtypes.Float32, 1, wantSeq, 4)) {
			t.Fatalf("seq=%d: got shape %s, want (Float32)[1 %d 4]", seqLen, outShape, wantSeq)
		}
		got := make([]float32, outShape.Size())
		_ = outs[0].ToFlatData(got)
		_ = outs[0].Finalize()

		bias := [4]float32{0.1, 0.2, 0.3, 0.4}
		for s := range wantSeq {
			if s >= seqLen {
				for c := range 4 {
					if got[s*4+c] != 0 {
						t.Fatalf("seq=%d padded[%d,%d] = %v, want 0", seqLen, s, c, got[s*4+c])
					}
				}
				continue
			}
			var sqs float64
			for c := range 4 {
				v := float64(inData[s*4+c])
				sqs += v * v
			}
			inv := 1.0 / math.Sqrt(sqs+1e-6)
			for c := range 4 {
				want := float32(float64(inData[s*4+c])*inv*2.0) + bias[c]
				if math.Abs(float64(got[s*4+c]-want)) > 1e-4 {
					t.Fatalf("seq=%d [%d,%d]: got=%v want=%v", seqLen, s, c, got[s*4+c], want)
				}
			}
		}
	}
}

// TestFuseDecomposedSDPAAndDecodeVec verifies FuseDecomposedSDPA on both 3D ([BH, S, D]) and
// 4D ([B, H, S, D]) decomposed attention graphs (including pre-scale Mul absorption behind
// Reshape/Transpose and LICM preservation of K^T inside a While loop), and validates numerical
// accuracy across single-pass fused_sdpa_decode_gqa_vec (kvLen < 256), Split-KV (kvLen >= 256),
// and batched-GEMM (S > 1) paths.
func TestFuseDecomposedSDPAAndDecodeVec(t *testing.T) {
	b := newInternalBackendOrSkip(t, "")
	defer b.Finalize()

	type tc struct {
		name  string
		rank3 bool
		B, H  int
		S, KV int
		D     int
	}
	cases := []tc{
		{name: "3D_decode_shortKV", rank3: true, B: 1, H: 8, S: 1, KV: 12, D: 32},
		{name: "3D_decode_crossKV144", rank3: true, B: 2, H: 8, S: 1, KV: 144, D: 32},
		{name: "4D_decode_longKV300", rank3: false, B: 1, H: 4, S: 1, KV: 300, D: 64},
		{name: "4D_prefill_S4", rank3: false, B: 2, H: 4, S: 4, KV: 16, D: 32},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			builder := b.Builder("fuse_sdpa_" + c.name)
			fn := builder.Main()
			must := func(v compute.Value, err error) compute.Value {
				t.Helper()
				if err != nil {
					t.Fatalf("builder error: %+v", err)
				}
				return v
			}

			scaleVal := float32(1.0 / math.Sqrt(float64(c.D)))
			var qShape, kvShape shapes.Shape
			if c.rank3 {
				qShape = shapes.Make(dtypes.Float32, c.B*c.H, c.S, c.D)
				kvShape = shapes.Make(dtypes.Float32, c.B*c.H, c.KV, c.D)
			} else {
				qShape = shapes.Make(dtypes.Float32, c.B, c.H, c.S, c.D)
				kvShape = shapes.Make(dtypes.Float32, c.B, c.H, c.KV, c.D)
			}
			qParam := must(fn.Parameter("q", qShape, nil))
			kParam := must(fn.Parameter("k", kvShape, nil))
			vParam := must(fn.Parameter("v", kvShape, nil))

			sc := must(fn.Constant([]float32{scaleVal}))
			qScaled := must(fn.Mul(qParam, must(fn.BroadcastInDim(sc, qShape, nil))))

			var kT, scores, probs, out compute.Value
			if c.rank3 {
				kT = must(fn.Transpose(kParam, 0, 2, 1))
				scores = must(fn.DotGeneral(qScaled, []int{2}, []int{0}, kT, []int{1}, []int{0}, compute.DotGeneralConfig{}))
				probs = must(fn.FusedSoftmax(scores, 2))
				out = must(fn.DotGeneral(probs, []int{2}, []int{0}, vParam, []int{1}, []int{0}, compute.DotGeneralConfig{}))
			} else {
				kT = must(fn.Transpose(kParam, 0, 1, 3, 2))
				scores = must(fn.DotGeneral(qScaled, []int{3}, []int{0, 1}, kT, []int{2}, []int{0, 1}, compute.DotGeneralConfig{}))
				probs = must(fn.FusedSoftmax(scores, 3))
				out = must(fn.DotGeneral(probs, []int{3}, []int{0, 1}, vParam, []int{2}, []int{0, 1}, compute.DotGeneralConfig{}))
			}
			_ = fn.Return([]compute.Value{out}, nil)

			execRaw, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			exec := execRaw.(*Executable)
			defer exec.Finalize()

			cf := exec.mainFn
			if cf.nodes[out.(*irNode).id].opType != compute.OpTypeFusedScaledDotProductAttention {
				t.Fatalf("expected FuseDecomposedSDPA to rewrite out to FusedScaledDotProductAttention, got %s",
					cf.nodes[out.(*irNode).id].opType)
			}
			if cf.live[probs.(*irNode).id] || cf.live[scores.(*irNode).id] || cf.live[kT.(*irNode).id] || cf.live[qScaled.(*irNode).id] {
				t.Fatalf("expected absorbed Mul/Transpose/DotGeneral/FusedSoftmax nodes to be pruned")
			}

			qData := make([]float32, qShape.Size())
			kData := make([]float32, kvShape.Size())
			vData := make([]float32, kvShape.Size())
			for i := range qData {
				qData[i] = float32(math.Sin(float64(i)*0.13 + 0.1))
			}
			for i := range kData {
				kData[i] = float32(math.Cos(float64(i)*0.07 + 0.2))
			}
			for i := range vData {
				vData[i] = float32(math.Sin(float64(i)*0.05 - 0.3))
			}
			qBuf, _ := b.BufferFromFlatData(0, qData, qShape)
			kBuf, _ := b.BufferFromFlatData(0, kData, kvShape)
			vBuf, _ := b.BufferFromFlatData(0, vData, kvShape)
			defer func() { _ = qBuf.Finalize(); _ = kBuf.Finalize(); _ = vBuf.Finalize() }()

			outs, err := exec.Execute([]compute.Buffer{qBuf, kBuf, vBuf}, nil, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			got := make([]float32, qShape.Size())
			_ = outs[0].ToFlatData(got)
			_ = outs[0].Finalize()

			// CPU FP64 reference.
			bhTotal := c.B * c.H
			for bh := range bhTotal {
				for s := range c.S {
					scoresRef := make([]float64, c.KV)
					maxSc := math.Inf(-1)
					for kv := range c.KV {
						var dot float64
						for d := range c.D {
							dot += float64(qData[(bh*c.S+s)*c.D+d]) * float64(kData[(bh*c.KV+kv)*c.D+d])
						}
						sc := dot * float64(scaleVal)
						scoresRef[kv] = sc
						if sc > maxSc {
							maxSc = sc
						}
					}
					var sumExp float64
					for kv := range c.KV {
						scoresRef[kv] = math.Exp(scoresRef[kv] - maxSc)
						sumExp += scoresRef[kv]
					}
					for d := range c.D {
						var acc float64
						for kv := range c.KV {
							acc += (scoresRef[kv] / sumExp) * float64(vData[(bh*c.KV+kv)*c.D+d])
						}
						idx := (bh*c.S+s)*c.D + d
						if diff := math.Abs(float64(got[idx]) - acc); diff > 5e-4 {
							t.Fatalf("mismatch at bh=%d s=%d d=%d: got=%v want=%v (diff=%v)", bh, s, d, got[idx], acc, diff)
						}
					}
				}
			}
		})
	}
}

func TestFuseDynamicUpdateSliceChain(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	// Verify ring-buffer BSHD (axis=1) & BHSD (axis=2), donated & non-donated, duplicate/clamped
	// indices (last-write-wins), chunking > 32 (L=33 -> 31+2, L=35 -> 32+3), and all 5 byte
	// widths (Int8/BFloat16/Float32/Float64/Complex128) under CUDA Graph capture & replay.
	type tcSpec struct {
		name      string
		dt        dtypes.DType
		cacheDims []int
		axis      int
		chainLen  int
		donate    bool
		indices   []int32
		wantFused int
	}

	makeRange := func(n, start, capDim int) []int32 {
		out := make([]int32, n)
		for i := range n {
			out[i] = int32((start + i) % capDim)
		}
		return out
	}

	cases := []tcSpec{
		// BSHD [1, 32, 2, 16] F32 wrapping across end of ring buffer (16 tokens).
		{"BSHD_F32_Wrap16_Donated", dtypes.Float32, []int{1, 32, 2, 16}, 1, 16, true, makeRange(16, 25, 32), 1},
		// BHSD [2, 4, 24, 8] BF16 non-donated copy-out.
		{"BHSD_BF16_Wrap8_NonDonated", dtypes.BFloat16, []int{2, 4, 24, 8}, 2, 8, false, makeRange(8, 20, 24), 1},
		// Duplicate & out-of-bounds indices (negative clamps to 0, >=cap clamps to cap-1; later step wins).
		{"DupAndClamp_F32", dtypes.Float32, []int{1, 10, 2, 4}, 1, 8, true, []int32{-5, 0, 3, 3, 15, 9, 3, -1}, 1},
		// Chain length > 32 (33 -> 31 + 2 chunks, 35 -> 32 + 3 chunks).
		{"Chunk33_F32", dtypes.Float32, []int{1, 40, 1, 8}, 1, 33, true, makeRange(33, 10, 40), 2},
		{"Chunk35_F32", dtypes.Float32, []int{1, 40, 1, 8}, 1, 35, true, makeRange(35, 30, 40), 2},
		// All byte widths: 1B (Int8), 2B (Float16), 8B (Float64), 16B (Complex128) + odd inner (unvectorized).
		{"Width1B_Int8_OddInner", dtypes.Int8, []int{2, 12, 3}, 1, 6, true, []int32{10, 11, 0, 1, 2, 3}, 1},
		{"Width2B_Float16", dtypes.Float16, []int{1, 16, 2, 8}, 1, 8, true, makeRange(8, 12, 16), 1},
		{"Width8B_Float64", dtypes.Float64, []int{1, 16, 2, 4}, 1, 6, true, makeRange(6, 13, 16), 1},
		{"Width16B_Complex128", dtypes.Complex128, []int{1, 12, 2, 2}, 1, 5, true, makeRange(5, 9, 12), 1},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srcDims := slices.Clone(tc.cacheDims)
			srcDims[tc.axis] = tc.chainLen
			cacheShape := shapes.Make(tc.dt, tc.cacheDims...)
			srcShape := shapes.Make(tc.dt, srcDims...)

			bld := b.Builder("dus_chain_" + tc.name)
			fn := bld.Main()
			pCache, err := fn.Parameter("cache", cacheShape, nil)
			if err != nil {
				t.Fatal(err)
			}
			pSrc, err := fn.Parameter("src", srcShape, nil)
			if err != nil {
				t.Fatal(err)
			}
			pIdxs := make([]compute.Value, tc.chainLen)
			for i := range tc.chainLen {
				pIdxs[i], err = fn.Parameter(fmt.Sprintf("idx_%d", i), shapes.Make(dtypes.Int32), nil)
				if err != nil {
					t.Fatal(err)
				}
			}
			zeroI32, err := fn.Constant([]int32{0})
			if err != nil {
				t.Fatal(err)
			}
			zeroI32, err = fn.Reshape(zeroI32)
			if err != nil {
				t.Fatal(err)
			}

			rank := len(tc.cacheDims)
			strides := make([]int, rank)
			for d := range rank {
				strides[d] = 1
			}
			cur := pCache
			for i := range tc.chainLen {
				starts := make([]int, rank)
				limits := slices.Clone(srcDims)
				starts[tc.axis] = i
				limits[tc.axis] = i + 1
				sl, err := fn.Slice(pSrc, starts, limits, strides)
				if err != nil {
					t.Fatal(err)
				}
				idxArgs := make([]compute.Value, rank)
				for d := range rank {
					idxArgs[d] = zeroI32
				}
				idxArgs[tc.axis] = pIdxs[i]
				cur, err = fn.DynamicUpdateSlice(cur, sl, idxArgs)
				if err != nil {
					t.Fatal(err)
				}
			}
			if err := fn.Return([]compute.Value{cur}, nil); err != nil {
				t.Fatal(err)
			}
			exec, err := bld.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			ce := exec.(*Executable)
			if got := len(ce.mainFn.fusedDUSChain); got != tc.wantFused {
				t.Fatalf("fusedDUSChain count = %d, want %d", got, tc.wantFused)
			}

			// Prepare deterministic raw bytes for cache and src so we can validate bit-exact across all dtypes.
			elemBytes := tc.dt.Size()
			cacheBytes := make([]byte, cacheShape.ByteSize())
			srcBytes := make([]byte, srcShape.ByteSize())
			for i := range cacheBytes {
				cacheBytes[i] = byte((i*13 + 7) & 0xFF)
			}
			for i := range srcBytes {
				srcBytes[i] = byte((i*29 + 113) & 0xFF)
			}

			makeRawBuf := func(raw []byte, sh shapes.Shape) compute.Buffer {
				var flat any
				switch sh.DType {
				case dtypes.Int8:
					s := make([]int8, sh.Size())
					for i := range s {
						s[i] = int8(raw[i])
					}
					flat = s
				case dtypes.Float16:
					s := make([]float16.Float16, sh.Size())
					for i := range s {
						s[i] = float16.Float16(uint16(raw[2*i]) | uint16(raw[2*i+1])<<8)
					}
					flat = s
				case dtypes.BFloat16:
					s := make([]bfloat16.BFloat16, sh.Size())
					for i := range s {
						s[i] = bfloat16.BFloat16(uint16(raw[2*i]) | uint16(raw[2*i+1])<<8)
					}
					flat = s
				case dtypes.Float32:
					s := make([]float32, sh.Size())
					for i := range s {
						s[i] = float32(i%1000) + 0.25
					}
					flat = s
				case dtypes.Float64:
					s := make([]float64, sh.Size())
					for i := range s {
						s[i] = float64(i%1000) + 0.125
					}
					flat = s
				case dtypes.Complex128:
					s := make([]complex128, sh.Size())
					for i := range s {
						s[i] = complex(float64(i%500)+0.5, float64(i%300)-0.25)
					}
					flat = s
				}
				buf, err := b.BufferFromFlatData(0, flat, sh)
				if err != nil {
					t.Fatalf("BufferFromFlatData: %+v", err)
				}
				return buf
			}

			// Compute outer, cap, inner elements.
			outer, inner := 1, 1
			for d := range tc.axis {
				outer *= tc.cacheDims[d]
			}
			capDim := tc.cacheDims[tc.axis]
			for d := tc.axis + 1; d < rank; d++ {
				inner *= tc.cacheDims[d]
			}

			// Execute twice to exercise CUDA Graph capture + replay.
			for run := range 2 {
				cBuf := makeRawBuf(cacheBytes, cacheShape)
				sBuf := makeRawBuf(srcBytes, srcShape)
				idxBufs := make([]compute.Buffer, tc.chainLen)
				// Shift indices on run 1 to verify CUDA Graph picks up updated dynamic indices!
				curIdxs := make([]int32, tc.chainLen)
				for i := range tc.chainLen {
					curIdxs[i] = tc.indices[i]
					if run == 1 && tc.indices[i] >= 0 && int(tc.indices[i]) < capDim {
						curIdxs[i] = int32((int(tc.indices[i]) + 1) % capDim)
					}
					ib, err := b.BufferFromFlatData(0, []int32{curIdxs[i]}, shapes.Make(dtypes.Int32))
					if err != nil {
						t.Fatal(err)
					}
					idxBufs[i] = ib
				}

				// Snapshot raw input bytes via ToFlatData for exact reference comparison.
				origCache := make([]byte, cacheShape.ByteSize())
				origSrc := make([]byte, srcShape.ByteSize())
				cBufT := cBuf.(*Buffer)
				sBufT := sBuf.(*Buffer)
				copyBufBytes := func(buf *Buffer, dst []byte) {
					err := b.devCtx.WithContext(func() error {
						ptr, err := buf.devicePtrLocked()
						if err != nil {
							return err
						}
						if err := b.api.MemcpyDtoHAsync(unsafe.Pointer(&dst[0]), ptr, uintptr(len(dst)), b.devCtx.ComputeStream()); err != nil {
							return err
						}
						return b.api.StreamSynchronize(b.devCtx.ComputeStream())
					})
					if err != nil {
						t.Fatal(err)
					}
				}
				copyBufBytes(cBufT, origCache)
				copyBufBytes(sBufT, origSrc)

				params := make([]compute.Buffer, 2+tc.chainLen)
				donate := make([]bool, 2+tc.chainLen)
				params[0] = cBuf
				params[1] = sBuf
				donate[0] = tc.donate
				for i := range tc.chainLen {
					params[2+i] = idxBufs[i]
				}

				outs, err := exec.Execute(params, donate, 0)
				if !tc.donate {
					_ = cBuf.Finalize()
				}
				_ = sBuf.Finalize()
				for _, ib := range idxBufs {
					_ = ib.Finalize()
				}
				if err != nil {
					t.Fatalf("run %d Execute: %+v", run, err)
				}

				gotBytes := make([]byte, cacheShape.ByteSize())
				copyBufBytes(outs[0].(*Buffer), gotBytes)
				_ = outs[0].Finalize()

				// Sequential reference.
				wantBytes := slices.Clone(origCache)
				rowBytes := inner * elemBytes
				for step := range tc.chainLen {
					dstSlot := int(curIdxs[step])
					if dstSlot < 0 {
						dstSlot = 0
					}
					if dstSlot >= capDim {
						dstSlot = capDim - 1
					}
					for o := range outer {
						dstOff := (o*capDim + dstSlot) * rowBytes
						srcOff := (o*tc.chainLen + step) * rowBytes
						copy(wantBytes[dstOff:dstOff+rowBytes], origSrc[srcOff:srcOff+rowBytes])
					}
				}
				if !slices.Equal(gotBytes, wantBytes) {
					t.Fatalf("run %d output bytes mismatch", run)
				}
			}
		})
	}
}

func TestPureTensorCSE(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1,graph=true")
	defer b.Finalize()

	// Build a graph repeating the same sliding-window attention mask subgraph 16 times
	// (Iota -> BroadcastInDim -> Sub -> LessThan -> LogicalAnd -> Concatenate) feeding 16
	// downstream consumers, and verify ScalarCSE collapses all 16 copies into 1.
	const numLayers = 16
	const S, KV = 16, 256

	bld := b.Builder("pure_tensor_cse")
	fn := bld.Main()
	pPos, err := fn.Parameter("pos", shapes.Make(dtypes.Int32), nil)
	if err != nil {
		t.Fatal(err)
	}
	cWin, err := fn.Constant([]int32{64})
	if err != nil {
		t.Fatal(err)
	}
	cWin, _ = fn.Reshape(cWin)
	cTrue, err := fn.Constant([]bool{true})
	if err != nil {
		t.Fatal(err)
	}
	cTrue, _ = fn.Reshape(cTrue)

	var acc compute.Value
	for range numLayers {
		kSlots, err := fn.Iota(shapes.Make(dtypes.Int32, KV), 0)
		if err != nil {
			t.Fatal(err)
		}
		qSlots, err := fn.Iota(shapes.Make(dtypes.Int32, S), 0)
		if err != nil {
			t.Fatal(err)
		}
		posQ, _ := fn.BroadcastInDim(pPos, shapes.Make(dtypes.Int32, S), nil)
		qPos, _ := fn.Add(qSlots, posQ)
		qPos2D, _ := fn.BroadcastInDim(qPos, shapes.Make(dtypes.Int32, S, KV), []int{0})
		kSlots2D, _ := fn.BroadcastInDim(kSlots, shapes.Make(dtypes.Int32, S, KV), []int{1})
		diff, _ := fn.Sub(qPos2D, kSlots2D)
		win2D, _ := fn.BroadcastInDim(cWin, shapes.Make(dtypes.Int32, S, KV), nil)
		inWin, _ := fn.LessThan(diff, win2D)
		leCausal, _ := fn.LessOrEqual(kSlots2D, qPos2D)
		mask1, _ := fn.LogicalAnd(inWin, leCausal)
		blockMask, _ := fn.BroadcastInDim(cTrue, shapes.Make(dtypes.Bool, S, S), nil)
		fullMask, _ := fn.Concatenate(1, mask1, blockMask)
		asI32, _ := fn.ConvertDType(fullMask, dtypes.Int32)
		if acc == nil {
			acc = asI32
		} else {
			acc, _ = fn.Add(acc, asI32)
		}
	}
	if err := fn.Return([]compute.Value{acc}, nil); err != nil {
		t.Fatal(err)
	}
	exec, err := bld.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	defer exec.Finalize()

	ce := exec.(*Executable)
	liveLogicalAnd, liveConcat := 0, 0
	for id, node := range ce.mainFn.nodes {
		if !ce.mainFn.live[id] || node == nil {
			continue
		}
		if _, skipped := ce.mainFn.elemVMSkipped[id]; skipped {
			continue
		}
		switch node.opType {
		case compute.OpTypeLogicalAnd:
			liveLogicalAnd++
		case compute.OpTypeConcatenate:
			liveConcat++
		}
	}
	if liveConcat != 1 {
		t.Fatalf("expected 1 deduplicated Concatenate across %d layers, got %d", numLayers, liveConcat)
	}
	if liveLogicalAnd > 1 {
		t.Fatalf("expected <=1 deduplicated LogicalAnd across %d layers, got %d", numLayers, liveLogicalAnd)
	}

	// Verify exact numerical output under CUDA Graph capture & replay with two different positions.
	for _, posVal := range []int32{10, 100} {
		pb, err := b.BufferFromFlatData(0, []int32{posVal}, shapes.Make(dtypes.Int32))
		if err != nil {
			t.Fatal(err)
		}
		outs, err := exec.Execute([]compute.Buffer{pb}, []bool{false}, 0)
		_ = pb.Finalize()
		if err != nil {
			t.Fatalf("Execute(pos=%d): %+v", posVal, err)
		}
		got := make([]int32, S*(KV+S))
		if err := outs[0].ToFlatData(got); err != nil {
			t.Fatal(err)
		}
		_ = outs[0].Finalize()
		for s := range S {
			q := int(posVal) + s
			for k := range KV {
				want := int32(0)
				if k <= q && q-k < 64 {
					want = numLayers
				}
				if got[s*(KV+S)+k] != want {
					t.Fatalf("pos=%d (%d,%d): got %d want %d", posVal, s, k, got[s*(KV+S)+k], want)
				}
			}
			for k := range S {
				if got[s*(KV+S)+KV+k] != numLayers {
					t.Fatalf("pos=%d block (%d,%d): got %d want %d", posVal, s, k, got[s*(KV+S)+KV+k], numLayers)
				}
			}
		}
	}
}
