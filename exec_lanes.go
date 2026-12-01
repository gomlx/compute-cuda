// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"github.com/gomlx/compute-cuda/internal/cublas"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/pkg/errors"
)

const (
	defaultNumExecStreams = 2
	maxNumExecStreams     = 8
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
}

func (b *Backend) initExecLanes(numStreams int) error {
	if numStreams < 1 {
		numStreams = defaultNumExecStreams
	}
	if numStreams > maxNumExecStreams {
		numStreams = maxNumExecStreams
	}
	lanes := make([]*execLane, numStreams)
	lanes[0] = &execLane{
		backend:    b,
		index:      0,
		stream:     b.devCtx.ComputeStream(),
		ownsStream: false,
	}
	if numStreams > 1 {
		err := b.devCtx.WithContext(func() error {
			for i := 1; i < numStreams; i++ {
				s, sErr := b.api.StreamCreate(driver.StreamNonBlocking)
				if sErr != nil {
					for j := 1; j < i; j++ {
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
	}

	ch := make(chan *execLane, numStreams)
	for _, l := range lanes {
		ch <- l
	}
	b.allLanes = lanes
	b.execLanes = ch
	return nil
}

// acquireExecLane obtains an exclusive execution lane from the bounded FIFO pool.
func (b *Backend) acquireExecLane() *execLane {
	return <-b.execLanes
}

// releaseExecLane returns an execution lane to the FIFO pool.
func (b *Backend) releaseExecLane(l *execLane) {
	b.execLanes <- l
}

// laneForStream returns the execLane owning stream (lock-free scan over <= 8 immutable lanes).
func (b *Backend) laneForStream(stream driver.Stream) *execLane {
	for _, l := range b.allLanes {
		if l.stream == stream {
			return l
		}
	}
	return b.allLanes[0]
}

// withCuBLASInContext lazily initializes this lane's cuBLAS handle + 32 MiB workspace and runs fn.
// Caller must already own this lane and be inside b.devCtx.WithContext.
func (l *execLane) withCuBLASInContext(fn func(api *cublas.API, h cublas.Handle) error) error {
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

// destroyInContext destroys all per-lane cuBLAS/cuBLASLt handles, workspaces, and owned streams.
// Called exclusively from Backend.Finalize() after all in-flight operations have completed.
func (l *execLane) destroyInContext(api *driver.API) {
	if l == nil {
		return
	}
	if l.stream != 0 {
		_ = api.StreamSynchronize(l.stream)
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
	if l.cublasAPI != nil && l.cublasHandle != 0 {
		_ = l.cublasAPI.Destroy(l.cublasHandle)
		l.cublasHandle = 0
		l.cublasAPI = nil
	}
	if l.cublasWorkspace != 0 {
		_ = api.MemFree(l.cublasWorkspace)
		l.cublasWorkspace = 0
	}
	if l.ownsStream && l.stream != 0 {
		_ = api.StreamDestroy(l.stream)
		l.stream = 0
		l.ownsStream = false
	}
}
