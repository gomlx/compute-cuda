// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute"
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
