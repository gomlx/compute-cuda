// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package driver

// bindGraphSymbols binds optional CUDA Graph Driver API symbols (CUDA 11.4+ / 12.0+).
// If any core graph symbol is unavailable, HasGraphAPI() returns false and callers fall back
// cleanly to eager stream execution.
func (a *API) bindGraphSymbols() {
	if _, err := a.lib.RegisterFuncFallback(&a.cuStreamBeginCapture, "cuStreamBeginCapture_v2", "cuStreamBeginCapture"); err != nil {
		return
	}
	if err := a.lib.RegisterFunc(&a.cuStreamEndCapture, "cuStreamEndCapture"); err != nil {
		return
	}
	if err := a.lib.RegisterFunc(&a.cuStreamIsCapturing, "cuStreamIsCapturing"); err != nil {
		return
	}
	if err := a.lib.RegisterFunc(&a.cuGraphInstantiateWithFlags, "cuGraphInstantiateWithFlags"); err != nil {
		return
	}
	if err := a.lib.RegisterFunc(&a.cuGraphLaunch, "cuGraphLaunch"); err != nil {
		return
	}
	if err := a.lib.RegisterFunc(&a.cuGraphDestroy, "cuGraphDestroy"); err != nil {
		return
	}
	if err := a.lib.RegisterFunc(&a.cuGraphExecDestroy, "cuGraphExecDestroy"); err != nil {
		return
	}
	// cuGraphExecUpdate_v2 is CUDA 12.0+ and optional: if absent, callers re-instantiate.
	_ = a.lib.RegisterFunc(&a.cuGraphExecUpdate, "cuGraphExecUpdate_v2")
	a.hasGraphAPI = true
}

// HasGraphAPI reports whether CUDA Graph stream capture and replay symbols are available.
func (a *API) HasGraphAPI() bool {
	return a.hasGraphAPI
}

// HasGraphExecUpdate reports whether cuGraphExecUpdate_v2 is available.
func (a *API) HasGraphExecUpdate() bool {
	return a.hasGraphAPI && a.cuGraphExecUpdate != nil
}

// StreamBeginCapture begins capturing asynchronous GPU work submitted to stream into a CUDA Graph.
func (a *API) StreamBeginCapture(stream Stream, mode StreamCaptureMode) error {
	if res := a.cuStreamBeginCapture(stream, mode); res != Success {
		return a.resultErr("cuStreamBeginCapture_v2", res)
	}
	return nil
}

// StreamEndCapture terminates stream capture and returns the captured Graph.
func (a *API) StreamEndCapture(stream Stream) (Graph, error) {
	var g Graph
	if res := a.cuStreamEndCapture(stream, &g); res != Success {
		return 0, a.resultErr("cuStreamEndCapture", res)
	}
	return g, nil
}

// StreamIsCapturing queries whether stream is currently capturing into a graph.
func (a *API) StreamIsCapturing(stream Stream) (StreamCaptureStatus, error) {
	var st StreamCaptureStatus
	if res := a.cuStreamIsCapturing(stream, &st); res != Success {
		return StreamCaptureStatusNone, a.resultErr("cuStreamIsCapturing", res)
	}
	return st, nil
}

// GraphInstantiate instantiates a captured Graph into a launchable GraphExec.
func (a *API) GraphInstantiate(graph Graph, flags uint64) (GraphExec, error) {
	var exec GraphExec
	if res := a.cuGraphInstantiateWithFlags(&exec, graph, flags); res != Success {
		return 0, a.resultErr("cuGraphInstantiateWithFlags", res)
	}
	return exec, nil
}

// GraphExecUpdate attempts to update an instantiated GraphExec in-place from a topologically
// identical Graph. Returns updated=true on success; updated=false (with nil error) when
// cuGraphExecUpdate_v2 is unavailable or reports a non-updatable change so the caller can
// fall back to destroying and re-instantiating the GraphExec.
func (a *API) GraphExecUpdate(graphExec GraphExec, graph Graph) (bool, error) {
	if a.cuGraphExecUpdate == nil {
		return false, nil
	}
	var info GraphExecUpdateResultInfo
	res := a.cuGraphExecUpdate(graphExec, graph, &info)
	if res == Success && info.Result == GraphExecUpdateSuccess {
		return true, nil
	}
	return false, nil
}

// GraphLaunch submits an instantiated GraphExec onto stream.
func (a *API) GraphLaunch(graphExec GraphExec, stream Stream) error {
	if res := a.cuGraphLaunch(graphExec, stream); res != Success {
		return a.resultErr("cuGraphLaunch", res)
	}
	return nil
}

// GraphDestroy releases a captured Graph template (independent of any instantiated GraphExec).
func (a *API) GraphDestroy(graph Graph) error {
	if graph == 0 {
		return nil
	}
	if res := a.cuGraphDestroy(graph); res != Success {
		return a.resultErr("cuGraphDestroy", res)
	}
	return nil
}

// GraphExecDestroy releases an instantiated GraphExec.
func (a *API) GraphExecDestroy(graphExec GraphExec) error {
	if graphExec == 0 {
		return nil
	}
	if res := a.cuGraphExecDestroy(graphExec); res != Success {
		return a.resultErr("cuGraphExecDestroy", res)
	}
	return nil
}
