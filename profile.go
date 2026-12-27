// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-cuda/internal/driver"
	"github.com/gomlx/compute/profile"
	"github.com/pkg/errors"
)

var _ profile.BackendProfiler = (*Backend)(nil)

// AttachProfiler implements profile.BackendProfiler.
func (b *Backend) AttachProfiler(session *profile.Session) error {
	if b.IsFinalized() {
		return errors.Wrapf(compute.ErrBackendFinalized, "backend %q: AttachProfiler", BackendName)
	}
	if !b.profileSession.CompareAndSwap(nil, session) {
		return errors.Errorf("backend %q: AttachProfiler: another profiling session is already attached", BackendName)
	}
	return nil
}

// DetachProfiler implements profile.BackendProfiler.
func (b *Backend) DetachProfiler(session *profile.Session) error {
	b.profileSession.CompareAndSwap(session, nil)
	return nil
}

// HasAnnotatedExecutables implements profile.BackendProfiler.
func (b *Backend) HasAnnotatedExecutables() (hasCompiled bool, hasAnnotations bool) {
	return b.compiledExecCount.Load() > 0, b.annotatedExecCount.Load() > 0
}

func mergeCompiledFuncFusionAnnotations(cf *compiledFunc) {
	mergeMap := func(skipped map[int]int) {
		for skippedID, leaderID := range skipped {
			if skippedID < 0 || skippedID >= len(cf.nodes) || leaderID < 0 || leaderID >= len(cf.nodes) {
				continue
			}
			src := cf.nodes[skippedID]
			dst := cf.nodes[leaderID]
			if src != nil && dst != nil && len(src.annotations) > 0 {
				dst.annotations = profile.MergeAnnotations(dst.annotations, src.annotations, src.opType)
			}
		}
	}
	mergeMap(cf.multiDenseSkipped)
	mergeMap(cf.elemVMSkipped)
	mergeMap(cf.multiSliceSkipped)
	mergeMap(cf.qkvPrepSkipped)
	mergeMap(cf.conv1DStepSkipped)
	mergeMap(cf.linearAttnHistSkipped)
	mergeMap(cf.layerNormSumSkipped)
}

func hasCompiledAnnotations(all []*compiledFunc) bool {
	for _, cf := range all {
		for _, n := range cf.nodes {
			if n != nil && len(n.annotations) > 0 {
				return true
			}
		}
	}
	return false
}

func buildCUDAExecHandle(sess *profile.Session, execName string, cf *compiledFunc) *profile.ExecHandle {
	metas := make([]profile.NodeMeta, len(cf.nodes))
	for i, n := range cf.nodes {
		if n == nil {
			continue
		}
		m := profile.NodeMeta{
			ExecName:    execName,
			OpType:      n.opType,
			Shape:       n.shape,
			Annotations: slices.Clone(n.annotations),
		}
		if _, ok := cf.fusedElemVM[i]; ok {
			m.Label = "CUDA.FusedElemVM"
		} else if _, ok := cf.fusedMultiElemVM[i]; ok {
			m.Label = "CUDA.FusedMultiElemVM"
		} else if _, ok := cf.fusedElemVMReduce[i]; ok {
			m.Label = "CUDA.FusedElemVMReduce"
		} else if _, ok := cf.fusedGatedDense[i]; ok {
			m.Label = "CUDA.FusedGatedDense"
		} else if _, ok := cf.fusedMultiDense[i]; ok {
			m.Label = "CUDA.FusedMultiDense"
		} else if _, ok := cf.fusedMultiSlice[i]; ok {
			m.Label = "CUDA.FusedMultiSlice"
		} else if _, ok := cf.fusedDUSChain[i]; ok {
			m.Label = "CUDA.FusedDUSChain"
		} else if _, ok := cf.fusedQKVPrep[i]; ok {
			m.Label = "CUDA.FusedQKVPrep"
		} else if _, ok := cf.fusedConv1DStep[i]; ok {
			m.Label = "CUDA.FusedConv1DStep"
		} else if _, ok := cf.fusedLinearAttnHist[i]; ok {
			m.Label = "CUDA.FusedLinearAttnHist"
		}
		metas[i] = m
	}
	return sess.RegisterExecutable(cf, execName, metas)
}

// opProfiler collects per-op GPU execution time using CUDA events (cuEventRecord / cuEventElapsedTime)
// when GOMLX_OP_PROFILE is enabled (matching the "go" backend's env var convention).
type opProfiler struct {
	printEvery int

	mu       sync.Mutex
	runs     int
	totalMS  float64
	opMS     map[compute.OpType]float64
	opCounts map[compute.OpType]int
}

func newOpProfilerFromEnv() *opProfiler {
	raw := strings.TrimSpace(os.Getenv("GOMLX_OP_PROFILE"))
	if raw == "" || raw == "0" || strings.EqualFold(raw, "false") {
		return nil
	}
	n := 5
	if strings.EqualFold(raw, "true") {
		n = 5
	} else if v, err := strconv.Atoi(raw); err == nil && v > 0 {
		n = v
	}
	return &opProfiler{
		printEvery: n,
		opMS:       make(map[compute.OpType]float64),
		opCounts:   make(map[compute.OpType]int),
	}
}

type profStep struct {
	cf       *compiledFunc
	nodeID   int
	op       compute.OpType
	outBytes int64
	start    driver.Event
	end      driver.Event
}

func recordCUDAProfStepsToSession(
	api *driver.API,
	sess *profile.Session,
	execName string,
	execStartNs int64,
	baseEv driver.Event,
	steps []profStep,
	destroyEvents bool,
) {
	if sess == nil || len(steps) == 0 {
		if destroyEvents {
			for _, st := range steps {
				_ = api.EventDestroy(st.start)
				_ = api.EventDestroy(st.end)
			}
		}
		return
	}
	handles := make(map[*compiledFunc]*profile.ExecHandle, 2)
	timelineOps := sess.Config().TimelineLevel >= profile.TimelineOps
	for _, st := range steps {
		h := handles[st.cf]
		if h == nil && st.cf != nil {
			h = buildCUDAExecHandle(sess, execName, st.cf)
			handles[st.cf] = h
		}
		if h != nil {
			if durMS, err := api.EventElapsedTime(st.start, st.end); err == nil {
				durNs := int64(float64(durMS) * 1e6)
				if durNs < 0 {
					durNs = 0
				}
				h.RecordOp(st.nodeID, durNs, durNs, 0, st.outBytes)
				if timelineOps {
					startNs := execStartNs
					if baseEv != 0 {
						if offMS, offErr := api.EventElapsedTime(baseEv, st.start); offErr == nil && offMS >= 0 {
							startNs = execStartNs + int64(float64(offMS)*1e6)
						}
					}
					h.RecordTimelineOp(st.nodeID, 1, startNs, durNs, st.outBytes)
				}
			}
		}
		if destroyEvents {
			_ = api.EventDestroy(st.start)
			_ = api.EventDestroy(st.end)
		}
	}
}

func (p *opProfiler) record(api *driver.API, steps []profStep) {
	if p == nil || len(steps) == 0 {
		return
	}
	var runTotal float64
	perOp := make(map[compute.OpType]float64, 16)
	perCount := make(map[compute.OpType]int, 16)
	for _, st := range steps {
		if ms, err := api.EventElapsedTime(st.start, st.end); err == nil {
			perOp[st.op] += float64(ms)
			perCount[st.op]++
			runTotal += float64(ms)
		}
		_ = api.EventDestroy(st.start)
		_ = api.EventDestroy(st.end)
	}

	p.mu.Lock()
	defer p.mu.Unlock()
	p.runs++
	// Skip the very first warm-up run from totals when printEvery > 1.
	if p.runs == 1 && p.printEvery > 1 {
		return
	}
	p.totalMS += runTotal
	for op, ms := range perOp {
		p.opMS[op] += ms
		p.opCounts[op] += perCount[op]
	}
	timedRuns := p.runs
	if p.printEvery > 1 {
		timedRuns--
	}
	if timedRuns > 0 && timedRuns%p.printEvery == 0 {
		p.printLocked(timedRuns)
	}
}

func (p *opProfiler) printLocked(timedRuns int) {
	type entry struct {
		op    compute.OpType
		ms    float64
		count int
	}
	entries := make([]entry, 0, len(p.opMS))
	for op, ms := range p.opMS {
		entries = append(entries, entry{op: op, ms: ms, count: p.opCounts[op]})
	}
	slices.SortFunc(entries, func(a, b entry) int {
		if a.ms > b.ms {
			return -1
		}
		if a.ms < b.ms {
			return 1
		}
		return 0
	})
	fmt.Fprintf(os.Stderr, "\n=== CUDA Op Profile (%d timed runs, total GPU %.2f ms, avg %.2f ms/run) ===\n",
		timedRuns, p.totalMS, p.totalMS/float64(timedRuns))
	fmt.Fprintf(os.Stderr, "%-36s %8s %10s %10s %9s\n", "OpType", "Count", "Total(ms)", "Avg(us)", "Share(%)")
	for _, e := range entries {
		pct := 0.0
		if p.totalMS > 0 {
			pct = 100.0 * e.ms / p.totalMS
		}
		avgUS := 0.0
		if e.count > 0 {
			avgUS = (e.ms * 1000.0) / float64(e.count)
		}
		fmt.Fprintf(os.Stderr, "%-36s %8d %10.2f %10.1f %8.1f%%\n", e.op.String(), e.count, e.ms, avgUS, pct)
	}
}
