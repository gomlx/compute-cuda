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
)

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
	op    compute.OpType
	start driver.Event
	end   driver.Event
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
