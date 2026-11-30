# Pure-Go CUDA Backend for GoMLX — Architecture Brief

## Goal
Build a `CGO_ENABLED=0` direct CUDA backend for GoMLX (`gomlx/compute`) that dynamically loads NVIDIA's runtime libraries in Pure Go, runs precompiled CUDA kernels directly via the Driver API, and complements the existing `xla:cuda` backend.

## Why Build This Alongside `xla:cuda`
* **Deployment & startup:** Zero build-time CUDA Toolkit dependency, small binaries (no PJRT/XLA runtime), fast startup, and native support for dynamic shapes without recompilation stalls.
* **Closing the XLA / Pallas gap:** Directly invoke hand-tuned kernels (FlashAttention, quantized int4/int8 MatMul, MoE routing) behind `gomlx/compute`'s fused op API without wrestling with XLA FFI/CustomCall.
* **Future memory offloading:** Direct control over VRAM allocation and CUDA streams makes dynamic weight streaming (models larger than VRAM) feasible—something XLA's static buffer assignment makes very difficult.

---

## Core Architecture

### 1. Pure-Go NVIDIA Bindings (`purego` / `dlopen`)
* **`libcuda.so.1` (CUDA Driver API):** Contexts, streams, events, device/pinned memory, `cuModuleLoadData`, `cuLaunchKernel`, and CUDA Graph capture/replay.
* **`libcublas.so` (C ABI):** All dense GEMM / `DotGeneral` operations (do not reimplement dense GEMM).
* **`libnvrtc.so` (Optional / Deferred):** Not needed for v1 if we rely on precompiled kernels + fused ops; keep as an optional escape hatch for future runtime fusion.

### 2. Hybrid Kernel Strategy (`//go:embed` PTX / Fatbin)
Precompile `.cu` sources to PTX/fatbin in CI and embed them directly in the Go package:
* **General-purpose base ops:** Adapt **HuggingFace `candle-kernels`** (MIT / Apache-2.0) for unary, binary, reduce, cast, indexing, and standard ops. These are already structured for PTX + Driver API execution.
* **Fused & quantized hot paths:** Implement the macro-ops in `gomlx/compute/ops_fused.go` (`FusedDense`, `FusedLayerNorm`, `FusedScaledDotProductAttention`, etc.) using hand-tuned kernels cherry-picked from **`llama.cpp` (`ggml-cuda`, MIT)**, FlashAttention, or CUTLASS.

### 3. Execution & Launch Overhead
* **Skip JIT fusion in v1:** Rely on `ops_fused.go` to capture the majority of memory-bandwidth wins.
* **Use CUDA Graphs for glue ops:** Use `cuStreamBeginCapture` / `cuGraphLaunch` via `libcuda` to record and replay sequences of small unfused ops (residuals, masks, casts) in a single driver call, eliminating low-batch launch overhead.

---

## Future-Proofing: Dynamic Weight Streaming (Host RAM / SSD → VRAM)
Keep two lightweight abstractions in v1 so offloading can be added later without a rewrite:
1. **Residency-aware weight handles:** Do not assume every constant/weight tensor permanently owns a `CUdeviceptr`. Represent weights with a residency state (VRAM, pinned host RAM, or `mmap`'d file) so a double-buffered VRAM ring buffer can be plugged in later.
2. **Dual-stream execution model:** Keep the backend stream-aware from day one—plan for a compute stream and an async H2D copy stream (`cuMemcpyHtoDAsync`, `cuEventRecord`, `cuStreamWaitEvent`, and pinned host memory via `cuMemHostRegister`) to overlap PCIe prefetching of layer $N+1$ with compute on layer $N$.

---

## Immediate Next Steps (for `agy`)
1. Inspect `gomlx/compute` backend interfaces (`backend.go` and `ops_fused.go`) to map required capabilities and buffer lifecycles.
2. Scaffold the Pure-Go `libcuda` and `libcublas` wrapper package (`dlopen` / `purego`) and verify `cuInit`, device/context creation, and `cuLaunchKernel` with a minimal PTX vector-add kernel.
3. Define the CI/build pipeline for compiling `candle-kernels` `.cu` files into embedded PTX/fatbins.
4. Implement the minimal backend skeleton (buffer management, `DotGeneral` via cuBLAS, and a handful of base ops) and run GoMLX's backend conformance tests.