# Changelog

- 2026-11-30:
  - **Milestone 1:** Implemented root package `cudabackend` dummy `compute.Backend` skeleton (`backend.go`, `builder.go`, `executable.go`, `backend_test.go`) registering `"cuda"`, embedding `notimplemented.Builder`/`Function`, wiring `xsync.Lifecycle` + `xsync.WeakTracker`, and integrating `backendtest` compliance/finalization/benchmark harnesses.
  - Updated `docs/Plan.md` with phased testable milestones (1–7), `internal/dynlib` purego containment, per-P scratch arena pools, Turing (`sm_75`) compatibility strategy, and design decisions log.
  - Bootstrapped the `github.com/gomlx/compute-cuda` repository with initial `README.md`, Apache-2.0 `LICENSE`, `THIRD_PARTY_NOTICES.md`, `.gitignore`, `.agents/AGENTS.md`, and `docs/CHANGELOG.md`.
