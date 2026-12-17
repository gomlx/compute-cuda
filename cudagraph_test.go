// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func totalCachedGraphExecs(exec *Executable) int {
	n := 0
	for _, c := range exec.graphCaches {
		if c == nil {
			continue
		}
		for _, e := range c.entries {
			if e != nil && e.graphExec != 0 {
				n++
			}
		}
	}
	return n
}

func firstCachedGraphEntry(exec *Executable) *capturedGraphEntry {
	for _, c := range exec.graphCaches {
		if c == nil {
			continue
		}
		for _, e := range c.entries {
			if e != nil && e.graphExec != 0 {
				return e
			}
		}
	}
	return nil
}

func TestCUDAGraphCaptureOnFirstRunAndReplay(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()
	if !b.api.HasGraphAPI() {
		t.Skip("CUDA Graph API unavailable")
	}

	const (
		M = 4
		K = 32
		N = 32
	)
	wData := make([]float32, N*K)
	bData := make([]float32, N)
	gammaData := make([]float32, K)
	for i := range wData {
		wData[i] = float32((i%9)-4) * 0.05
	}
	for i := range bData {
		bData[i] = float32(i%5) * 0.1
	}
	for i := range gammaData {
		gammaData[i] = 1.0
	}

	builder := b.Builder("cudagraph_first_run")
	f := builder.Main()
	x, _ := f.Parameter("x", shapes.Make(dtypes.Float32, M, K), nil)
	w, _ := f.Constant(wData, N, K)
	bias, _ := f.Constant(bData, N)
	gamma, _ := f.Constant(gammaData, K)

	ln, err := f.FusedLayerNorm(x, gamma, nil, compute.FusedLayerNormConfig{
		Axes: []int{-1}, Epsilon: 1e-5, RMSNorm: true,
	})
	if err != nil {
		t.Fatalf("FusedLayerNorm: %+v", err)
	}
	// Exercises cuBLASLt ReLU+Bias epilogue inside CUDA Graph capture!
	dense, err := f.FusedDense(ln, w, bias, compute.DenseConfig{
		WeightLayout: compute.DenseLayoutOutputsInput,
		Activation:   compute.ActivationConfig{Type: compute.ActivationRelu},
	})
	if err != nil {
		t.Fatalf("FusedDense: %+v", err)
	}
	y, err := f.Add(dense, ln)
	if err != nil {
		t.Fatalf("Add: %+v", err)
	}
	_ = f.Return([]compute.Value{y}, nil)

	execRaw, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	exec := execRaw.(*Executable)
	defer exec.Finalize()

	if !exec.mainFn.graphCapturable {
		t.Fatalf("expected graphCapturable=true")
	}

	// Build an eager reference backend (`nograph`) to compare outputs across 3 distinct inputs.
	bRef := newInternalBackendOrSkip(t, "nograph,streams=1")
	defer bRef.Finalize()
	bRefB := bRef.Builder("cudagraph_ref")
	rf := bRefB.Main()
	rx, _ := rf.Parameter("x", shapes.Make(dtypes.Float32, M, K), nil)
	rw, _ := rf.Constant(wData, N, K)
	rbias, _ := rf.Constant(bData, N)
	rgamma, _ := rf.Constant(gammaData, K)
	rln, _ := rf.FusedLayerNorm(rx, rgamma, nil, compute.FusedLayerNormConfig{Axes: []int{-1}, Epsilon: 1e-5, RMSNorm: true})
	rdense, _ := rf.FusedDense(rln, rw, rbias, compute.DenseConfig{
		WeightLayout: compute.DenseLayoutOutputsInput,
		Activation:   compute.ActivationConfig{Type: compute.ActivationRelu},
	})
	ry, _ := rf.Add(rdense, rln)
	_ = rf.Return([]compute.Value{ry}, nil)
	refExec, err := bRefB.Compile()
	if err != nil {
		t.Fatalf("ref Compile: %+v", err)
	}
	defer refExec.Finalize()

	var capturedHandle uintptr
	for iter := range 3 {
		xIn := make([]float32, M*K)
		for i := range xIn {
			xIn[i] = float32(((i+iter*7)%13)-6) * 0.2
		}
		bx, _ := b.BufferFromFlatData(0, xIn, shapes.Make(dtypes.Float32, M, K))
		outs, err := exec.Execute([]compute.Buffer{bx}, []bool{true}, 0)
		if err != nil {
			t.Fatalf("iter %d Execute: %+v", iter, err)
		}
		got := make([]float32, M*N)
		if err := outs[0].ToFlatData(got); err != nil {
			_ = outs[0].Finalize()
			t.Fatalf("ToFlatData: %+v", err)
		}
		_ = outs[0].Finalize()

		rbx, _ := bRef.BufferFromFlatData(0, xIn, shapes.Make(dtypes.Float32, M, K))
		rOuts, err := refExec.Execute([]compute.Buffer{rbx}, []bool{true}, 0)
		if err != nil {
			t.Fatalf("ref Execute: %+v", err)
		}
		want := make([]float32, M*N)
		_ = rOuts[0].ToFlatData(want)
		_ = rOuts[0].Finalize()

		for i := range got {
			if math.Abs(float64(got[i]-want[i])) > 1e-3 {
				t.Fatalf("iter %d mismatch at %d: got=%v want=%v", iter, i, got[i], want[i])
			}
		}

		entry := firstCachedGraphEntry(exec)
		if entry == nil {
			t.Fatalf("iter %d: expected CUDA Graph to be captured on first run, got nil entry", iter)
		}
		// On iter 0 float parameter x is bound directly; on iter 1 (new pointer) x is adaptively
		// promoted to a fixed staging slot, so iter 2+ replays the exact same GraphExec handle!
		if iter == 1 {
			capturedHandle = uintptr(entry.graphExec)
		} else if iter >= 2 && uintptr(entry.graphExec) != capturedHandle {
			t.Errorf("iter %d: expected GraphExec handle reuse (%x), got %x", iter, capturedHandle, entry.graphExec)
		}
	}
	if totalCachedGraphExecs(refExec.(*Executable)) != 0 {
		t.Errorf("expected nograph backend to cache 0 graphs")
	}
}

func TestCUDAGraphDonatedKVCacheInPlaceAndUpdate(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()
	if !b.api.HasGraphAPI() {
		t.Skip("CUDA Graph API unavailable")
	}

	// 8 MiB KV cache (> 4 MiB maxGraphStageInputBytes) so it binds as a direct large input
	// and updates in-place via DynamicUpdateSlice.
	const (
		seqLen = 1024
		dim    = 2048 // 1024*2048*4 = 8 MiB
	)
	kvShape := shapes.Make(dtypes.Float32, seqLen, dim)
	updShape := shapes.Make(dtypes.Float32, 1, dim)
	posShape := shapes.Make(dtypes.Int32)

	builder := b.Builder("cudagraph_kvcache")
	f := builder.Main()
	kvIn, _ := f.Parameter("kv", kvShape, nil)
	updIn, _ := f.Parameter("upd", updShape, nil)
	posIn, _ := f.Parameter("pos", posShape, nil)
	zeroConst, _ := f.Constant([]int32{0})
	zeroScalar, _ := f.Reshape(zeroConst)
	scaleConst, _ := f.Constant([]float32{2.0})
	scaleBcast, _ := f.BroadcastInDim(scaleConst, updShape, nil)
	scaledUpd, _ := f.Mul(updIn, scaleBcast)
	kvOut, err := f.DynamicUpdateSlice(kvIn, scaledUpd, []compute.Value{posIn, zeroScalar})
	if err != nil {
		t.Fatalf("DynamicUpdateSlice: %+v", err)
	}
	_ = f.Return([]compute.Value{kvOut}, nil)

	execRaw, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	exec := execRaw.(*Executable)
	defer exec.Finalize()

	makeKV := func() compute.Buffer {
		zeros := make([]float32, seqLen*dim)
		buf, err := b.BufferFromFlatData(0, zeros, kvShape)
		if err != nil {
			t.Fatalf("BufferFromFlatData(kv): %+v", err)
		}
		return buf
	}
	makeUpd := func(val float32) compute.Buffer {
		d := make([]float32, dim)
		for i := range d {
			d[i] = val + float32(i%7)
		}
		buf, err := b.BufferFromFlatData(0, d, updShape)
		if err != nil {
			t.Fatalf("BufferFromFlatData(upd): %+v", err)
		}
		return buf
	}
	makePos := func(p int32) compute.Buffer {
		buf, err := b.BufferFromFlatData(0, []int32{p}, posShape)
		if err != nil {
			t.Fatalf("BufferFromFlatData(pos): %+v", err)
		}
		return buf
	}

	// Prompt A: Step 0 (pos=0) captures; Step 1 (pos=1) replays on exact same KV pointer!
	kvA := makeKV()
	kvAPtr, _ := kvA.(*Buffer).devicePtrLocked()

	outs, err := exec.Execute([]compute.Buffer{kvA, makeUpd(10), makePos(0)}, []bool{true, true, true}, 0)
	if err != nil {
		t.Fatalf("Prompt A step 0: %+v", err)
	}
	kvA = outs[0]
	kvAPtrAfter0, _ := kvA.(*Buffer).devicePtrLocked()
	if kvAPtrAfter0 != kvAPtr {
		t.Errorf("expected in-place donated KV pointer %x, got %x", kvAPtr, kvAPtrAfter0)
	}
	entry := firstCachedGraphEntry(exec)
	if entry == nil || entry.graphExec == 0 {
		t.Fatalf("expected captured GraphExec after step 0")
	}
	if len(entry.outputSources) != 1 || entry.outputSources[0].kind != outSourceDonatedInput {
		t.Fatalf("expected outSourceDonatedInput, got %+v", entry.outputSources)
	}
	handleAfter0 := entry.graphExec

	outs, err = exec.Execute([]compute.Buffer{kvA, makeUpd(20), makePos(1)}, []bool{true, true, true}, 0)
	if err != nil {
		t.Fatalf("Prompt A step 1: %+v", err)
	}
	kvA = outs[0]
	if entry.graphExec != handleAfter0 {
		t.Errorf("expected same GraphExec handle across same-prompt decode steps")
	}
	gotA := make([]float32, seqLen*dim)
	if err := kvA.ToFlatData(gotA); err != nil {
		t.Fatalf("ToFlatData(kvA): %+v", err)
	}
	if gotA[0] != 20 || gotA[dim] != 40 || gotA[2*dim] != 0 {
		t.Errorf("kvA values wrong: row0=%v row1=%v row2=%v (want 20, 40, 0)", gotA[0], gotA[dim], gotA[2*dim])
	}

	// Prompt B: Fresh KV buffer (different CUdeviceptr!) -> exercises cuGraphExecUpdate!
	kvB := makeKV()
	kvBPtr, _ := kvB.(*Buffer).devicePtrLocked()
	if kvBPtr == kvAPtr {
		t.Logf("note: pool reused identical pointer %x", kvBPtr)
	}
	outs, err = exec.Execute([]compute.Buffer{kvB, makeUpd(30), makePos(0)}, []bool{true, true, true}, 0)
	if err != nil {
		t.Fatalf("Prompt B step 0: %+v", err)
	}
	kvB = outs[0]
	gotB := make([]float32, seqLen*dim)
	_ = kvB.ToFlatData(gotB)
	if gotB[0] != 60 || gotB[dim] != 0 {
		t.Errorf("kvB values wrong after pointer update: row0=%v row1=%v (want 60, 0)", gotB[0], gotB[dim])
	}
	_ = kvA.Finalize()
	_ = kvB.Finalize()
}

func TestCUDAGraphDynamicShapesAndConcurrentMultiStream(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=2")
	defer b.Finalize()
	if !b.api.HasGraphAPI() {
		t.Skip("CUDA Graph API unavailable")
	}

	const K = 16
	const N = 16
	wData := make([]float32, N*K)
	bData := make([]float32, N)
	for i := range wData {
		wData[i] = float32((i%5)-2) * 0.1
	}
	for i := range bData {
		bData[i] = 0.25
	}

	dynShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, K}, []string{"B", ""})
	builder := b.Builder("cudagraph_dyn_concurrent")
	f := builder.Main()
	x, _ := f.Parameter("x", dynShape, nil)
	w, _ := f.Constant(wData, N, K)
	bias, _ := f.Constant(bData, N)
	y1, _ := f.FusedDense(x, w, bias, compute.DenseConfig{
		WeightLayout: compute.DenseLayoutOutputsInput,
		Activation:   compute.ActivationConfig{Type: compute.ActivationRelu},
	})
	y2, _ := f.Add(y1, x)
	_ = f.Return([]compute.Value{y2}, nil)

	execRaw, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	exec := execRaw.(*Executable)
	defer exec.Finalize()

	// Verify 6 concurrent goroutines across 2 dynamic batch sizes (B=4 and B=12) on 2 streams.
	const numWorkers = 6
	errCh := make(chan error, numWorkers)
	for wID := range numWorkers {
		go func(id int) {
			M := 4
			if id%2 == 1 {
				M = 12
			}
			for iter := range 4 {
				xIn := make([]float32, M*K)
				for i := range xIn {
					xIn[i] = float32(((i+id+iter)%7)-3) * 0.2
				}
				bx, err := b.BufferFromFlatData(0, xIn, shapes.Make(dtypes.Float32, M, K))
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
				// Verify first element against reference.
				sum := float64(bData[0])
				for k := range K {
					sum += float64(xIn[k]) * float64(wData[k])
				}
				if sum < 0 {
					sum = 0
				}
				want0 := sum + float64(xIn[0])
				if math.Abs(float64(got[0])-want0) > 1e-2 {
					errCh <- fmt.Errorf("worker %d iter %d mismatch: got=%v want=%v", id, iter, got[0], want0)
					return
				}
			}
			errCh <- nil
		}(wID)
	}
	for range numWorkers {
		if err := <-errCh; err != nil {
			t.Fatalf("concurrent dynamic CUDA graph worker failed: %+v", err)
		}
	}
	if n := totalCachedGraphExecs(exec); n < 2 {
		t.Errorf("expected at least 2 cached dynamic GraphExecs across shapes/lanes, got %d", n)
	}
}

func TestCUDAGraphMultiStreamForkJoin(t *testing.T) {
	bGraph := newInternalBackendOrSkip(t, "streams=1")
	defer bGraph.Finalize()
	if !bGraph.api.HasGraphAPI() {
		t.Skip("CUDA Graph API unavailable")
	}
	bEager := newInternalBackendOrSkip(t, "streams=1,nograph")
	defer bEager.Finalize()

	// Build a training-like graph exercising all multi-stream CUDA Graph fork paths:
	// - ConvGeneral forward + dKernel backward (forked onto stream 1 with bwdCuBLAS/bwdCuDNN)
	// - FusedDenseVJP (dW + dBias forked onto stream 1)
	// - >= 32 pure-PTX optimizer tail ops updating donated parameters across fork streams 2..8
	// - Shared scalar parameter (lr) kept on stream 0
	const (
		B, H, W, C = 2, 4, 4, 8
		numOpt     = 10
		optSize    = 64
	)
	xShape := shapes.Make(dtypes.Float32, B, H, W, C)
	kShape := shapes.Make(dtypes.Float32, 3, 3, C, C)
	dInShape := shapes.Make(dtypes.Float32, 16, 16)
	dWShape := shapes.Make(dtypes.Float32, 16, 16)
	dBShape := shapes.Make(dtypes.Float32, 16)
	optShape := shapes.Make(dtypes.Float32, optSize)
	scalarShape := shapes.Make(dtypes.Float32)

	build := func(b *Backend) *Executable {
		bld := b.Builder("cudagraph_multistream_fork")
		f := bld.Main()
		px, _ := f.Parameter("x", xShape, nil)
		pk, _ := f.Parameter("k", kShape, nil)
		pdx, _ := f.Parameter("dx_in", dInShape, nil)
		pdw, _ := f.Parameter("dw_in", dWShape, nil)
		pdb, _ := f.Parameter("db_in", dBShape, nil)
		pdy, _ := f.Parameter("dy_in", dInShape, nil)
		plr, _ := f.Parameter("lr", scalarShape, nil)
		optParams := make([]compute.Value, numOpt)
		for i := range numOpt {
			optParams[i], _ = f.Parameter(fmt.Sprintf("p%d", i), optShape, nil)
		}

		// Forward conv + dKernel backward conv (NHWC/HWIO axes matching isForkBwdConvDKernel).
		fwdAxes := compute.ConvolveAxesConfig{
			InputBatch: 0, InputSpatial: []int{1, 2}, InputChannels: 3,
			KernelSpatial: []int{0, 1}, KernelInputChannels: 2, KernelOutputChannels: 3,
			OutputBatch: 0, OutputSpatial: []int{1, 2}, OutputChannels: 3,
		}
		convY, err := f.ConvGeneral(px, pk, fwdAxes, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
		if err != nil {
			t.Fatalf("ConvGeneral fwd: %+v", err)
		}
		bwdKAxes := compute.ConvolveAxesConfig{
			InputChannels: 0, InputSpatial: []int{1, 2}, InputBatch: 3,
			KernelInputChannels: 0, KernelSpatial: []int{1, 2}, KernelOutputChannels: 3,
			OutputSpatial: []int{0, 1}, OutputBatch: 2, OutputChannels: 3,
		}
		dKernel, err := f.ConvGeneral(px, convY, bwdKAxes, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
		if err != nil {
			t.Fatalf("ConvGeneral dKernel: %+v", err)
		}
		lrK, _ := f.BroadcastInDim(plr, kShape, nil)
		stepK, _ := f.Mul(dKernel, lrK)
		newK, _ := f.Sub(pk, stepK)

		// FusedDenseVJP (dW and dBias forked onto stream 1, dx on stream 0).
		denseY, err := f.FusedDense(pdx, pdw, pdb, compute.DenseConfig{})
		if err != nil {
			t.Fatalf("FusedDense: %+v", err)
		}
		denseDX, denseDW, denseDB, err := f.FusedDenseVJP(pdx, pdw, pdb, denseY, pdy, compute.DenseConfig{})
		if err != nil {
			t.Fatalf("FusedDenseVJP: %+v", err)
		}
		lrW, _ := f.BroadcastInDim(plr, dWShape, nil)
		stepW, _ := f.Mul(denseDW, lrW)
		newW, _ := f.Sub(pdw, stepW)
		lrB, _ := f.BroadcastInDim(plr, dBShape, nil)
		stepB, _ := f.Mul(denseDB, lrB)
		newB, _ := f.Sub(pdb, stepB)

		// 10 independent 5-op Adam-like tail chains (50 pure-PTX tail ops >= minForkEligibleNodes).
		lrOpt, _ := f.BroadcastInDim(plr, optShape, nil)
		epsVal, _ := f.Constant([]float32{1e-5})
		epsOpt, _ := f.BroadcastInDim(epsVal, optShape, nil)
		outs := []compute.Value{denseDX, newK, newW, newB}
		for i := range numOpt {
			p := optParams[i]
			sq, _ := f.Mul(p, p)
			den, _ := f.Sqrt(sq)
			denEps, _ := f.Add(den, epsOpt)
			upd, _ := f.Div(p, denEps)
			scaled, _ := f.Mul(upd, lrOpt)
			newP, _ := f.Sub(p, scaled)
			outs = append(outs, newP)
		}
		_ = f.Return(outs, nil)
		execRaw, err := bld.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		return execRaw.(*Executable)
	}

	execGraph := build(bGraph)
	defer execGraph.Finalize()
	execEager := build(bEager)
	defer execEager.Finalize()

	makeInputs := func(b *Backend) []compute.Buffer {
		fill := func(n int, scale float32, offset int) []float32 {
			d := make([]float32, n)
			for i := range d {
				d[i] = float32(((i+offset)*11)%19-9) * scale
			}
			return d
		}
		mustBuf := func(data []float32, sh shapes.Shape) compute.Buffer {
			buf, err := b.BufferFromFlatData(0, data, sh)
			if err != nil {
				t.Fatalf("BufferFromFlatData: %+v", err)
			}
			return buf
		}
		ins := []compute.Buffer{
			mustBuf(fill(xShape.Size(), 0.05, 1), xShape),
			mustBuf(fill(kShape.Size(), 0.02, 2), kShape),
			mustBuf(fill(dInShape.Size(), 0.05, 3), dInShape),
			mustBuf(fill(dWShape.Size(), 0.05, 4), dWShape),
			mustBuf(fill(dBShape.Size(), 0.05, 5), dBShape),
			mustBuf(fill(dInShape.Size(), 0.05, 6), dInShape),
			mustBuf([]float32{0.01}, scalarShape),
		}
		for i := range numOpt {
			ins = append(ins, mustBuf(fill(optSize, 0.1, 10+i), optShape))
		}
		return ins
	}

	gIns := makeInputs(bGraph)
	eIns := makeInputs(bEager)
	defer func() {
		for _, buf := range gIns {
			if buf != nil {
				_ = buf.Finalize()
			}
		}
		for _, buf := range eIns {
			if buf != nil {
				_ = buf.Finalize()
			}
		}
	}()

	// Donate k, dw, db, and all optParams across 4 multi-step iterations to test WAR sync & graph replay.
	donate := make([]bool, len(gIns))
	donate[1] = true
	donate[3] = true
	donate[4] = true
	for i := 7; i < len(donate); i++ {
		donate[i] = true
	}

	for step := range 4 {
		gOuts, err := execGraph.Execute(gIns, donate, 0)
		if err != nil {
			t.Fatalf("step %d graph Execute: %+v", step, err)
		}
		eOuts, err := execEager.Execute(eIns, donate, 0)
		if err != nil {
			t.Fatalf("step %d eager Execute: %+v", step, err)
		}
		for i := range gOuts {
			gShape, err := gOuts[i].Shape()
			if err != nil {
				t.Fatalf("step %d out[%d] Shape: %+v", step, i, err)
			}
			gData := make([]float32, gShape.Size())
			eData := make([]float32, gShape.Size())
			_ = gOuts[i].ToFlatData(gData)
			_ = eOuts[i].ToFlatData(eData)
			for j := range gData {
				if math.Abs(float64(gData[j]-eData[j])) > 1e-4 {
					t.Fatalf("step %d out[%d][%d]: graph=%v eager=%v", step, i, j, gData[j], eData[j])
				}
			}
		}
		// Feed donated state outputs back into next iteration (freeing non-state output denseDX).
		_ = gOuts[0].Finalize()
		_ = eOuts[0].Finalize()
		gIns[1], eIns[1] = gOuts[1], eOuts[1]
		gIns[3], eIns[3] = gOuts[2], eOuts[2]
		gIns[4], eIns[4] = gOuts[3], eOuts[3]
		for i := range numOpt {
			gIns[7+i], eIns[7+i] = gOuts[4+i], eOuts[4+i]
		}
	}
	if n := totalCachedGraphExecs(execGraph); n < 1 {
		t.Errorf("expected multi-stream CUDA Graph to be captured and cached, got %d", n)
	}
}

func TestCUDAGraphDonatedBroadcastBinaryInPlace(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()
	if !b.api.HasGraphAPI() {
		t.Skip("CUDA Graph API unavailable")
	}

	const N = 4096
	vecShape := shapes.Make(dtypes.Float32, N)
	builder := b.Builder("center_donated")
	f := builder.Main()
	x, _ := f.Parameter("x", vecShape, nil)
	sum, _ := f.ReduceSum(x, 0)
	invN, _ := f.Constant([]float32{1.0 / float32(N)})
	mean, _ := f.Mul(sum, invN)
	bcast, _ := f.BroadcastInDim(mean, vecShape, nil)
	out, _ := f.Sub(x, bcast)
	_ = f.Return([]compute.Value{out}, nil)

	execRaw, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	exec := execRaw.(*Executable)
	defer exec.Finalize()

	inData := make([]float32, N)
	var sumWant float64
	for i := range inData {
		inData[i] = float32((i%19)-9)*0.25 + 3.5
		sumWant += float64(inData[i])
	}
	meanWant := float32(sumWant / N)

	curBuf, err := b.BufferFromFlatData(0, inData, vecShape)
	if err != nil {
		t.Fatalf("BufferFromFlatData: %+v", err)
	}
	defer func() {
		if curBuf != nil {
			_ = curBuf.Finalize()
		}
	}()

	origPtr, err := curBuf.(*Buffer).devicePtrLocked()
	if err != nil {
		t.Fatalf("devicePtrLocked: %+v", err)
	}

	for step := range 4 {
		outs, err := exec.Execute([]compute.Buffer{curBuf}, []bool{true}, 0)
		if err != nil {
			t.Fatalf("step %d Execute: %+v", step, err)
		}
		curBuf = outs[0]
		gotPtr, err := curBuf.(*Buffer).devicePtrLocked()
		if err != nil {
			t.Fatalf("step %d devicePtrLocked: %+v", step, err)
		}
		if gotPtr != origPtr {
			t.Errorf("step %d: expected donated buffer pointer %x to be reused in-place, got %x", step, origPtr, gotPtr)
		}
	}

	entry := firstCachedGraphEntry(exec)
	if entry == nil {
		t.Fatalf("expected captured CUDA Graph entry")
	}
	if len(entry.outputSources) != 1 || entry.outputSources[0].kind != outSourceDonatedInput {
		t.Errorf("expected outSourceDonatedInput, got %+v", entry.outputSources)
	}
	if entry.neededArenaBytes > 4096 {
		t.Errorf("expected tiny arena highWater (<= 4 KiB for scalar intermediates), got %d bytes", entry.neededArenaBytes)
	}

	got := make([]float32, N)
	if err := curBuf.ToFlatData(got); err != nil {
		t.Fatalf("ToFlatData: %+v", err)
	}
	for i := range got {
		want := inData[i] - meanWant
		if math.Abs(float64(got[i]-want)) > 1e-4 {
			t.Fatalf("mismatch at %d: got=%v want=%v", i, got[i], want)
		}
	}
}

func TestVectorizedScalarBroadcastAllWidths(t *testing.T) {
	b := newInternalBackendOrSkip(t, "nograph,streams=1")
	defer b.Finalize()

	for _, n := range []int{128, 131} {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			// b1: Uint8
			{
				builder := b.Builder("bcast_u8")
				f := builder.Main()
				x, _ := f.Parameter("x", shapes.Make(dtypes.Uint8), nil)
				y, _ := f.BroadcastInDim(x, shapes.Make(dtypes.Uint8, n), nil)
				_ = f.Return([]compute.Value{y}, nil)
				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile u8: %+v", err)
				}
				inBuf, _ := b.BufferFromFlatData(0, []uint8{0xAB}, shapes.Make(dtypes.Uint8))
				outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{true}, 0)
				if err != nil {
					t.Fatalf("Execute u8: %+v", err)
				}
				got := make([]uint8, n)
				_ = outs[0].ToFlatData(got)
				_ = outs[0].Finalize()
				exec.Finalize()
				for i, v := range got {
					if v != 0xAB {
						t.Fatalf("u8[%d] = 0x%x, want 0xAB", i, v)
					}
				}
			}
			// b2: Int16 (via Slice with BaseOffset > 0 + BroadcastInDim)
			{
				builder := b.Builder("bcast_i16")
				f := builder.Main()
				x, _ := f.Parameter("x", shapes.Make(dtypes.Int16, 3), nil)
				sl, _ := f.Slice(x, []int{2}, []int{3}, []int{1})
				y, _ := f.BroadcastInDim(sl, shapes.Make(dtypes.Int16, 2, n), []int{0})
				_ = f.Return([]compute.Value{y}, nil)
				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile i16: %+v", err)
				}
				inBuf, _ := b.BufferFromFlatData(0, []int16{11, 22, -12345}, shapes.Make(dtypes.Int16, 3))
				outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{true}, 0)
				if err != nil {
					t.Fatalf("Execute i16: %+v", err)
				}
				got := make([]int16, 2*n)
				_ = outs[0].ToFlatData(got)
				_ = outs[0].Finalize()
				exec.Finalize()
				for i, v := range got {
					if v != -12345 {
						t.Fatalf("i16[%d] = %d, want -12345", i, v)
					}
				}
			}
			// b4: Float32
			{
				builder := b.Builder("bcast_f32")
				f := builder.Main()
				x, _ := f.Parameter("x", shapes.Make(dtypes.Float32), nil)
				y, _ := f.BroadcastInDim(x, shapes.Make(dtypes.Float32, n), nil)
				_ = f.Return([]compute.Value{y}, nil)
				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile f32: %+v", err)
				}
				inBuf, _ := b.BufferFromFlatData(0, []float32{-3.75}, shapes.Make(dtypes.Float32))
				outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{true}, 0)
				if err != nil {
					t.Fatalf("Execute f32: %+v", err)
				}
				got := make([]float32, n)
				_ = outs[0].ToFlatData(got)
				_ = outs[0].Finalize()
				exec.Finalize()
				for i, v := range got {
					if v != -3.75 {
						t.Fatalf("f32[%d] = %v, want -3.75", i, v)
					}
				}
			}
			// b8: Int64
			{
				builder := b.Builder("bcast_i64")
				f := builder.Main()
				x, _ := f.Parameter("x", shapes.Make(dtypes.Int64), nil)
				y, _ := f.BroadcastInDim(x, shapes.Make(dtypes.Int64, n), nil)
				_ = f.Return([]compute.Value{y}, nil)
				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile i64: %+v", err)
				}
				const want int64 = 0x123456789ABCDEF0
				inBuf, _ := b.BufferFromFlatData(0, []int64{want}, shapes.Make(dtypes.Int64))
				outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{true}, 0)
				if err != nil {
					t.Fatalf("Execute i64: %+v", err)
				}
				got := make([]int64, n)
				_ = outs[0].ToFlatData(got)
				_ = outs[0].Finalize()
				exec.Finalize()
				for i, v := range got {
					if v != want {
						t.Fatalf("i64[%d] = 0x%x, want 0x%x", i, v, want)
					}
				}
			}
		})
	}
}

func TestCUDAGraphLargeChangingInputPromotion(t *testing.T) {
	b := newInternalBackendOrSkip(t, "streams=1")
	defer b.Finalize()
	if !b.api.HasGraphAPI() {
		t.Skip("CUDA Graph API unavailable")
	}

	// 12 MiB changing image-like input (> old 4 MiB cap, <= 64 MiB maxGraphStageInputBytes)
	// plus a stable 4 MiB weight buffer: changing input must be promoted to stagedParams on
	// call #2 so call #3+ hits zero-update replay, while stable weight stays direct.
	const n = 3 * 1024 * 1024 // 12 MiB of Float32
	inShape := shapes.Make(dtypes.Float32, n)
	builder := b.Builder("cudagraph_large_stage")
	f := builder.Main()
	x, _ := f.Parameter("x", inShape, nil)
	w, _ := f.Parameter("w", inShape, nil)
	y0, _ := f.Reverse(x, 0)
	y1, _ := f.Add(y0, w)
	y2, _ := f.Reverse(y1, 0)
	_ = f.Return([]compute.Value{y2}, nil)

	execRaw, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	exec := execRaw.(*Executable)
	defer exec.Finalize()

	wData := make([]float32, n)
	for i := range wData {
		wData[i] = 2.0
	}
	wBuf, err := b.BufferFromFlatData(0, wData, inShape)
	if err != nil {
		t.Fatalf("BufferFromFlatData(w): %+v", err)
	}
	defer wBuf.Finalize()

	// Allocate 3 distinct input buffers kept alive simultaneously so device pointers differ.
	inBufs := make([]compute.Buffer, 3)
	for k := range 3 {
		d := make([]float32, n)
		val := float32(k + 1)
		for i := range d {
			d[i] = val
		}
		buf, err := b.BufferFromFlatData(0, d, inShape)
		if err != nil {
			t.Fatalf("BufferFromFlatData(x%d): %+v", k, err)
		}
		defer buf.Finalize()
		inBufs[k] = buf
	}

	var graphAfter2 driver.GraphExec
	got := make([]float32, n)
	for k := range 3 {
		outs, err := exec.Execute([]compute.Buffer{inBufs[k], wBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute %d: %+v", k, err)
		}
		if err := outs[0].ToFlatData(got); err != nil {
			t.Fatalf("ToFlatData %d: %+v", k, err)
		}
		outs[0].Finalize()
		want := float32(k+1) + 2.0
		if got[0] != want || got[n-1] != want {
			t.Fatalf("call %d: got (%v, %v), want %v", k, got[0], got[n-1], want)
		}
		cache := exec.graphCaches[0]
		if cache == nil || len(cache.entries) != 1 {
			t.Fatalf("call %d: expected 1 cached graph entry", k)
		}
		for _, entry := range cache.entries {
			if k == 1 {
				if !entry.stagedParams[0] || entry.stagedParams[1] {
					t.Fatalf("call 1: expected param 0 staged and param 1 direct, got stagedParams=%v", entry.stagedParams)
				}
				graphAfter2 = entry.graphExec
			} else if k == 2 {
				if entry.graphExec != graphAfter2 {
					t.Fatalf("call 2: expected zero-update replay keeping same GraphExec")
				}
			}
		}
	}
}
