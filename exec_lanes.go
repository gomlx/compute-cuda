// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"sync"
	"unsafe"

	"github.com/gomlx/compute-cuda/internal/cublas"
	"github.com/gomlx/compute-cuda/internal/cudnn"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/pkg/errors"
)

const (
	defaultNumExecStreams = 2
	maxNumExecStreams     = 8
	numGraphForkStreams   = 8
)

// execLane holds a dedicated CUDA compute stream and per-stream cuBLAS / cuBLASLt handles
// and 32 MiB workspace. Lanes are managed in a bounded FIFO channel (b.execLanes), so at
// most one goroutine uses a given lane at a time without mutex contention while capping
// concurrent GPU executions to prevent SM oversubscription and VRAM spikes.
type execLane struct {
	backend             *Backend
	index               int
	stream              driver.Stream
	ownsStream          bool
	cublasAPI           *cublas.API
	cublasHandle        cublas.Handle
	cublasWorkspace     driver.DevicePtr
	cublasLtAPI         *cublas.LtAPI
	cublasLtHandle      cublas.LtHandle
	cublasLtPlans       map[cublas.LtPlanKey]*cublas.LtPlan
	cublasLtUnavailable bool
	cudnnAPI            *cudnn.API
	cudnnHandle         cudnn.Handle
	cudnnPlans          map[cudnn.Conv2DPlanKey]*cudnn.Conv2DPlan
	cudnnUnavailable    bool

	// Per-lane grow-only VRAM arena shared across CUDA Graphs captured on this lane.
	// Only one graph executes on a lane at a time, so all executables on this lane reuse
	// the same arena without duplicating scratch VRAM.
	graphArenaPtr driver.DevicePtr
	graphArenaCap uintptr
	graphArenaGen uint64
	activeArena   *graphCaptureArena
	cublasWarmed  bool

	// Auxiliary non-blocking streams & events used only during CUDA Graph capture to
	// fork/join independent pure-PTX elementwise chains (e.g., per-parameter AdamW + EMA
	// updates) and backward-filter ConvGeneral (dKernel) ops in parallel across SMs inside
	// the captured CUgraph DAG.
	forkStreams     []driver.Stream
	forkEvents      []driver.Event
	bwdCuBLASHandle cublas.Handle
	bwdCuDNNHandle  cudnn.Handle
	bwdCuDNNPlans   map[cudnn.Conv2DPlanKey]*cudnn.Conv2DPlan
	bwdWorkspace    driver.DevicePtr
	bwdWarmed       bool
}

func (b *Backend) initExecLanes(numStreams int) error {
	if numStreams < 1 {
		numStreams = defaultNumExecStreams
	}
	if numStreams > maxNumExecStreams {
		numStreams = maxNumExecStreams
	}
	lanes := make([]*execLane, numStreams)
	// Every execution lane owns its own dedicated non-blocking CUstream, completely isolated
	// from devCtx.ComputeStream() (which may be used concurrently by GC buffer cleanups and
	// Buffer.Finalize()). This prevents stream-capture collisions during CUDA Graph capture.
	err := b.devCtx.WithContext(func() error {
		for i := range numStreams {
			s, sErr := b.api.StreamCreate(driver.StreamNonBlocking)
			if sErr != nil {
				for j := range i {
					_ = b.api.StreamDestroy(lanes[j].stream)
				}
				return sErr
			}
			lanes[i] = &execLane{
				backend:    b,
				index:      i,
				stream:     s,
				ownsStream: true,
			}
		}
		return nil
	})
	if err != nil {
		return err
	}

	b.allLanes = lanes
	b.laneBusy = make([]bool, numStreams)
	b.laneCond = sync.NewCond(&b.laneMu)
	return nil
}

// acquireExecLane obtains an exclusive execution lane, preferring the lowest-index idle lane
// so single-threaded callers consistently reuse lane 0 (maximizing CUDA Graph and arena cache
// locality) while concurrent callers spread across lanes 0..N-1 and block when all are busy.
func (b *Backend) acquireExecLane() *execLane {
	b.laneMu.Lock()
	for {
		for i, busy := range b.laneBusy {
			if !busy {
				b.laneBusy[i] = true
				lane := b.allLanes[i]
				b.laneMu.Unlock()
				return lane
			}
		}
		b.laneCond.Wait()
	}
}

// releaseExecLane returns an execution lane to the pool and wakes one waiting caller.
func (b *Backend) releaseExecLane(l *execLane) {
	b.laneMu.Lock()
	b.laneBusy[l.index] = false
	b.laneCond.Signal()
	b.laneMu.Unlock()
}

// laneForStream returns the execLane owning stream (lock-free scan over <= 8 immutable lanes).
func (b *Backend) laneForStream(stream driver.Stream) *execLane {
	for _, l := range b.allLanes {
		if l.stream == stream {
			return l
		}
		for _, fs := range l.forkStreams {
			if fs == stream {
				return l
			}
		}
	}
	return b.allLanes[0]
}

// initGraphForkStreamsInContext lazily creates auxiliary non-blocking streams and events
// for multi-stream CUDA Graph DAG capture on this lane. Must be called outside capture.
func (l *execLane) initGraphForkStreamsInContext() error {
	if len(l.forkStreams) == numGraphForkStreams && len(l.forkEvents) == numGraphForkStreams+1 {
		return nil
	}
	api := l.backend.api
	streams := make([]driver.Stream, 0, numGraphForkStreams)
	events := make([]driver.Event, 0, numGraphForkStreams+1)
	cleanup := func() {
		for _, s := range streams {
			_ = api.StreamDestroy(s)
		}
		for _, ev := range events {
			_ = api.EventDestroy(ev)
		}
	}
	for range numGraphForkStreams {
		s, err := api.StreamCreate(driver.StreamNonBlocking)
		if err != nil {
			cleanup()
			return err
		}
		streams = append(streams, s)
	}
	for range numGraphForkStreams + 1 {
		ev, err := api.EventCreate(driver.EventDisableTiming)
		if err != nil {
			cleanup()
			return err
		}
		events = append(events, ev)
	}
	l.forkStreams = streams
	l.forkEvents = events
	return nil
}

// withCuBLASInContext lazily initializes this lane's cuBLAS handle + workspace and runs fn.
// Caller must already own this lane and be inside b.devCtx.WithContext.
func (l *execLane) withCuBLASInContext(fn func(api *cublas.API, h cublas.Handle) error) error {
	return l.withCuBLASOnStreamInContext(l.stream, fn)
}

func (l *execLane) withCuBLASOnStreamInContext(stream driver.Stream, fn func(api *cublas.API, h cublas.Handle) error) error {
	if len(l.forkStreams) > 0 && stream == l.forkStreams[0] && l.bwdCuBLASHandle != 0 && l.cublasAPI != nil {
		return fn(l.cublasAPI, l.bwdCuBLASHandle)
	}
	if l.cublasAPI == nil {
		api, err := cublas.Load()
		if err != nil {
			return errors.Wrapf(err, "backend %q: loading cuBLAS", BackendName)
		}
		h, err := api.Create()
		if err != nil {
			return errors.Wrapf(err, "backend %q: creating cuBLAS handle", BackendName)
		}
		if err := api.SetStream(h, l.stream); err != nil {
			_ = api.Destroy(h)
			return errors.Wrapf(err, "backend %q: binding cuBLAS stream", BackendName)
		}
		if api.HasSetWorkspace() {
			if l.cublasWorkspace == 0 {
				if ws, wsErr := l.backend.api.MemAlloc(cublasWorkspaceBytes); wsErr == nil && ws != 0 {
					l.cublasWorkspace = ws
				}
			}
			if l.cublasWorkspace != 0 {
				_ = api.SetWorkspace(h, l.cublasWorkspace, cublasWorkspaceBytes)
			}
		}
		l.cublasAPI = api
		l.cublasHandle = h
	}
	return fn(l.cublasAPI, l.cublasHandle)
}

func (l *execLane) initCuBLASLtInContext() (*cublas.LtAPI, cublas.LtHandle, driver.DevicePtr, uintptr) {
	if l.cublasLtUnavailable {
		return nil, 0, 0, 0
	}
	if l.cublasLtAPI == nil {
		api, err := cublas.LoadLt()
		if err != nil {
			l.cublasLtUnavailable = true
			return nil, 0, 0, 0
		}
		h, err := api.Create()
		if err != nil {
			l.cublasLtUnavailable = true
			return nil, 0, 0, 0
		}
		if l.cublasWorkspace == 0 {
			if ws, wsErr := l.backend.api.MemAlloc(cublasWorkspaceBytes); wsErr == nil && ws != 0 {
				l.cublasWorkspace = ws
			}
		}
		l.cublasLtAPI = api
		l.cublasLtHandle = h
		l.cublasLtPlans = make(map[cublas.LtPlanKey]*cublas.LtPlan)
	}
	var wsSize uintptr
	if l.cublasWorkspace != 0 {
		wsSize = cublasWorkspaceBytes
	}
	return l.cublasLtAPI, l.cublasLtHandle, l.cublasWorkspace, wsSize
}

func (l *execLane) initCuDNNInContext() (*cudnn.API, cudnn.Handle, driver.DevicePtr, uintptr) {
	return l.initCuDNNOnStreamInContext(l.stream)
}

func (l *execLane) initCuDNNOnStreamInContext(stream driver.Stream) (*cudnn.API, cudnn.Handle, driver.DevicePtr, uintptr) {
	if len(l.forkStreams) > 0 && stream == l.forkStreams[0] && l.bwdCuDNNHandle != 0 && l.cudnnAPI != nil {
		var wsSize uintptr
		if l.bwdWorkspace != 0 {
			wsSize = 32 << 20
		}
		return l.cudnnAPI, l.bwdCuDNNHandle, l.bwdWorkspace, wsSize
	}
	if l.cudnnUnavailable {
		return nil, 0, 0, 0
	}
	if l.cudnnAPI == nil {
		api, err := cudnn.Load()
		if err != nil {
			l.cudnnUnavailable = true
			return nil, 0, 0, 0
		}
		h, err := api.Create()
		if err != nil {
			l.cudnnUnavailable = true
			return nil, 0, 0, 0
		}
		if err := api.SetStream(h, l.stream); err != nil {
			_ = api.Destroy(h)
			l.cudnnUnavailable = true
			return nil, 0, 0, 0
		}
		if l.cublasWorkspace == 0 {
			if ws, wsErr := l.backend.api.MemAlloc(cublasWorkspaceBytes); wsErr == nil && ws != 0 {
				l.cublasWorkspace = ws
			}
		}
		l.cudnnAPI = api
		l.cudnnHandle = h
		l.cudnnPlans = make(map[cudnn.Conv2DPlanKey]*cudnn.Conv2DPlan)
	}
	var wsSize uintptr
	if l.cublasWorkspace != 0 {
		wsSize = cublasWorkspaceBytes
	}
	return l.cudnnAPI, l.cudnnHandle, l.cublasWorkspace, wsSize
}

func (l *execLane) cudnnPlansForStream(stream driver.Stream) map[cudnn.Conv2DPlanKey]*cudnn.Conv2DPlan {
	if len(l.forkStreams) > 0 && stream == l.forkStreams[0] && l.bwdCuDNNPlans != nil {
		return l.bwdCuDNNPlans
	}
	return l.cudnnPlans
}

// initBwdHandlesForCaptureInContext initializes dedicated cuBLAS/cuDNN handles and a 32 MiB
// workspace bound to forkStreams[0] so ConvGeneral dKernel ops can execute concurrently with
// stream-0 backward ops inside a captured CUDA Graph without workspace races.
func (l *execLane) initBwdHandlesForCaptureInContext(wantCuDNN bool) {
	if l.bwdWarmed || len(l.forkStreams) == 0 {
		return
	}
	const bwdWSBytes uintptr = 32 << 20
	if l.bwdWorkspace == 0 {
		if ws, err := l.backend.api.MemAlloc(bwdWSBytes); err == nil && ws != 0 {
			l.bwdWorkspace = ws
		}
	}
	if l.cublasAPI != nil && l.bwdCuBLASHandle == 0 {
		if h, err := l.cublasAPI.Create(); err == nil {
			if l.cublasAPI.SetStream(h, l.forkStreams[0]) == nil {
				if l.cublasAPI.HasSetWorkspace() && l.bwdWorkspace != 0 {
					_ = l.cublasAPI.SetWorkspace(h, l.bwdWorkspace, bwdWSBytes)
				}
				l.bwdCuBLASHandle = h
			} else {
				_ = l.cublasAPI.Destroy(h)
			}
		}
	}
	if wantCuDNN && l.cudnnAPI != nil && l.bwdCuDNNHandle == 0 {
		if h, err := l.cudnnAPI.Create(); err == nil {
			if l.cudnnAPI.SetStream(h, l.forkStreams[0]) == nil {
				l.bwdCuDNNHandle = h
				l.bwdCuDNNPlans = make(map[cudnn.Conv2DPlanKey]*cudnn.Conv2DPlan)
			} else {
				_ = l.cudnnAPI.Destroy(h)
			}
		}
	}
	l.bwdWarmed = true
}

// destroyInContext destroys all per-lane cuBLAS/cuBLASLt/cuDNN handles, workspaces, and owned streams.
// Called exclusively from Backend.Finalize() after all in-flight operations have completed.
func (l *execLane) destroyInContext(api *driver.API) {
	if l == nil {
		return
	}
	if l.stream != 0 {
		_ = api.StreamSynchronize(l.stream)
	}
	if l.cudnnAPI != nil {
		for k, plan := range l.bwdCuDNNPlans {
			if plan != nil {
				l.cudnnAPI.DestroyConv2DPlan(plan)
			}
			delete(l.bwdCuDNNPlans, k)
		}
		l.bwdCuDNNPlans = nil
		if l.bwdCuDNNHandle != 0 {
			_ = l.cudnnAPI.Destroy(l.bwdCuDNNHandle)
			l.bwdCuDNNHandle = 0
		}
		for k, plan := range l.cudnnPlans {
			if plan != nil {
				l.cudnnAPI.DestroyConv2DPlan(plan)
			}
			delete(l.cudnnPlans, k)
		}
		l.cudnnPlans = nil
		if l.cudnnHandle != 0 {
			_ = l.cudnnAPI.Destroy(l.cudnnHandle)
			l.cudnnHandle = 0
		}
		l.cudnnAPI = nil
	}
	if l.cublasLtAPI != nil {
		for k, plan := range l.cublasLtPlans {
			if plan != nil {
				l.cublasLtAPI.DestroyPlan(plan)
			}
			delete(l.cublasLtPlans, k)
		}
		l.cublasLtPlans = nil
		if l.cublasLtHandle != 0 {
			_ = l.cublasLtAPI.Destroy(l.cublasLtHandle)
			l.cublasLtHandle = 0
		}
		l.cublasLtAPI = nil
	}
	if l.cublasAPI != nil {
		if l.bwdCuBLASHandle != 0 {
			_ = l.cublasAPI.Destroy(l.bwdCuBLASHandle)
			l.bwdCuBLASHandle = 0
		}
		if l.cublasHandle != 0 {
			_ = l.cublasAPI.Destroy(l.cublasHandle)
			l.cublasHandle = 0
		}
		l.cublasAPI = nil
	}
	if l.bwdWorkspace != 0 {
		_ = api.MemFree(l.bwdWorkspace)
		l.bwdWorkspace = 0
	}
	if l.cublasWorkspace != 0 {
		_ = api.MemFree(l.cublasWorkspace)
		l.cublasWorkspace = 0
	}
	if l.graphArenaPtr != 0 {
		_ = api.MemFree(l.graphArenaPtr)
		l.graphArenaPtr = 0
		l.graphArenaCap = 0
	}
	if l.ownsStream && l.stream != 0 {
		_ = api.StreamDestroy(l.stream)
		l.stream = 0
		l.ownsStream = false
	}
	for _, s := range l.forkStreams {
		if s != 0 {
			_ = api.StreamDestroy(s)
		}
	}
	l.forkStreams = nil
	for _, ev := range l.forkEvents {
		if ev != 0 {
			_ = api.EventDestroy(ev)
		}
	}
	l.forkEvents = nil
}

// ensureGraphArenaInContext guarantees this lane's shared VRAM arena is at least neededBytes.
// When reallocation is required, synchronizes the lane stream first and increments graphArenaGen
// so any previously captured CUDA Graph referencing the old base pointer is invalidated.
func (l *execLane) ensureGraphArenaInContext(neededBytes uintptr) (driver.DevicePtr, uint64, error) {
	if neededBytes == 0 {
		return l.graphArenaPtr, l.graphArenaGen, nil
	}
	if l.graphArenaCap >= neededBytes && l.graphArenaPtr != 0 {
		return l.graphArenaPtr, l.graphArenaGen, nil
	}
	newCap := alignUp256(neededBytes)
	if newCap < 64<<10 {
		newCap = 64 << 10
	}
	if grown := alignUp256(l.graphArenaCap + l.graphArenaCap/2); grown > newCap {
		newCap = grown
	}
	api := l.backend.api
	if l.graphArenaPtr != 0 {
		if err := api.StreamSynchronize(l.stream); err != nil {
			return 0, 0, err
		}
		if err := api.MemFree(l.graphArenaPtr); err != nil {
			return 0, 0, err
		}
		l.graphArenaPtr = 0
		l.graphArenaCap = 0
	}
	ptr, err := api.MemAlloc(newCap)
	if err != nil {
		return 0, 0, err
	}
	l.graphArenaPtr = ptr
	l.graphArenaCap = newCap
	l.graphArenaGen++
	return l.graphArenaPtr, l.graphArenaGen, nil
}

// warmupCuBLASForCaptureInContext ensures cuBLAS/cuBLASLt handles are initialized and have
// completed any lazy one-time internal library loading BEFORE cuStreamBeginCapture starts.
func (l *execLane) warmupCuBLASForCaptureInContext() error {
	if l.cublasWarmed {
		return nil
	}
	err := l.withCuBLASInContext(func(api *cublas.API, h cublas.Handle) error {
		// Use a tiny 256-byte region of cublasWorkspace (or a temporary device alloc) for a
		// 1x1 dummy GEMM to force cuBLAS's one-time context initialization before stream capture.
		tmp, aErr := l.backend.api.MemAlloc(256)
		if aErr != nil {
			return aErr
		}
		defer func() { _ = l.backend.api.MemFree(tmp) }()
		_ = l.backend.api.MemsetD8Async(tmp, 0, 256, l.stream)
		alpha := float32(1)
		beta := float32(0)
		if gErr := api.GemmEx(
			h, cublas.OpN, cublas.OpN, 1, 1, 1,
			unsafe.Pointer(&alpha),
			tmp, cublas.DataR32F, 1,
			tmp+64, cublas.DataR32F, 1,
			unsafe.Pointer(&beta),
			tmp+128, cublas.DataR32F, 1,
			cublas.Compute32F, cublas.GemmDefault,
		); gErr != nil {
			return gErr
		}
		return l.backend.api.StreamSynchronize(l.stream)
	})
	if err != nil {
		return err
	}
	_, _, _, _ = l.initCuBLASLtInContext()
	l.cublasWarmed = true
	return nil
}
