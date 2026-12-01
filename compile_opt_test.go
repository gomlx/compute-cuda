// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"errors"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/shapes"
)

func newInternalBackendOrSkip(t *testing.T, cfg string) *Backend {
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
			if gotMode := outNode.data.(fusedLayerNormParams).residualMode; gotMode != wantMode {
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
