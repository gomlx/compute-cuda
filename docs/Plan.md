# Pure-Go CUDA Backend for GoMLX — Architecture & Implementation Plan

> **Living Document:** Keep this plan updated as milestones are completed, design choices are refined, and edge cases are discovered.

## 1. Goal

Build a `CGO_ENABLED=0` direct CUDA compute backend (`github.com/gomlx/compute-cuda`, registered as `"cuda"`) for [GoMLX](https://github.com/gomlx/gomlx) / [`github.com/gomlx/compute`](https://github.com/gomlx/compute) that dynamically loads NVIDIA's runtime libraries in Pure Go, runs precompiled CUDA kernels directly via the Driver API and cuBLAS, supports native dynamic shapes, and complements the existing `xla:cuda` and `onnx:cuda` backends.

### Why Build This Alongside `xla:cuda`
* **Deployment & startup:** Zero build-time CUDA Toolkit or C compiler dependency (`CGO_ENABLED=0`), small binaries (no PJRT/XLA runtime), fast startup, and native support for dynamic shapes (`compute.DynamicShapesNative`) without JIT recompilation stalls.
* **Closing the XLA / Pallas gap:** Directly invoke hand-tuned CUDA kernels (FlashAttention, GGML/INT4/INT8 quantized MatMul, fused LayerNorm/Softmax/Activations, MoE routing) behind `compute.FusedOps` without wrestling with XLA FFI/CustomCall.
* **Future memory offloading:** Direct control over VRAM allocation, pinned host memory, and CUDA streams makes dynamic weight streaming (running models larger than VRAM) feasible—something XLA's static buffer assignment makes very difficult.

---

## 2. Core Architecture & Key Technical Decisions

### 2.1 Pure-Go NVIDIA Bindings (`CGO_ENABLED=0`, Contained Behind `internal/dynlib`)
Isolate **all** dynamic-loading / FFI code inside a single small internal package (`internal/dynlib`), initially backed by [`github.com/ebitengine/purego`](https://github.com/ebitengine/purego) (`v0.11+`, supporting up to 32 arguments on 64-bit platforms via register + stack spilling—required for `cuLaunchKernel` [11 args] and `cublasGemmStridedBatchedEx` [17 args]):
* **Future-Proof Swappability:** `internal/dynlib` exposes a tiny internal interface (`Open(candidates []string) (Library, error)`, `RegisterFunc(fnPtr any, symbol string) error`, `Sym(symbol string) (uintptr, error)`). Neither `internal/driver`, `internal/cublas`, nor top-level `cudabackend` imports `purego` directly—making it straightforward to swap in an upcoming Go standard FFI/dynamic-call mechanism later by replacing only `internal/dynlib`.
* **`libcuda.so.1` (Linux) / `nvcuda.dll` (Windows) — CUDA Driver API (`internal/driver`):**
  * Initialization, device enumeration, primary context management (`cuInit`, `cuDeviceGetCount`, `cuDeviceGet`, `cuDeviceGetName`, `cuDeviceGetAttribute`, `cuDeviceTotalMem_v2`, `cuDevicePrimaryCtxRetain`, `cuDevicePrimaryCtxRelease_v2`, `cuCtxSetCurrent`).
  * Memory & streams (`cuMemAlloc_v2`, `cuMemFree_v2`, `cuMemAllocAsync`, `cuMemFreeAsync`, `cuMemHostAlloc`, `cuMemFreeHost`, `cuMemHostRegister_v2`, `cuMemcpyHtoDAsync_v2`, `cuMemcpyDtoHAsync_v2`, `cuMemcpyDtoDAsync_v2`, `cuMemsetD8Async`, `cuStreamCreate`, `cuStreamSynchronize`, `cuStreamDestroy_v2`, `cuEventCreate`, `cuEventRecord`, `cuStreamWaitEvent`, `cuEventDestroy_v2`).
  * Kernel modules & execution (`cuModuleLoadData`, `cuModuleLoadDataEx`, `cuModuleUnload`, `cuModuleGetFunction`, `cuLaunchKernel`).
  * CUDA Graphs (`cuStreamBeginCapture_v2`, `cuStreamEndCapture`, `cuGraphInstantiateWithFlags`, `cuGraphLaunch`, `cuGraphExecDestroy`, `cuGraphDestroy`).
  * **ABI Versioning Guardrail:** In `libcuda.so.1`, unversioned symbol names like `cuMemAlloc` point to legacy 32-bit v1 functions. Always bind explicit `_v2` symbols (or resolve via `cuGetProcAddress_v2` on CUDA 12+) so 64-bit `CUdeviceptr` and `size_t` ABIs are guaranteed.
  * **Linux `CGO_ENABLED=0` Note:** `purego` builds cleanly with `CGO_ENABLED=0` and zero C compiler/toolchain; at runtime it dynamically resolves `libc`/`libdl` to `dlopen` `libcuda.so.1` (already expected on any host with NVIDIA drivers installed).
* **`libcublas.so` (`libcublas.so.13` → `libcublas.so.12` → `libcublas.so`) & `libcublasLt.so` (`internal/cublas`):**
  * Dense GEMM and batched GEMM (`cublasCreate_v2`, `cublasDestroy_v2`, `cublasSetStream_v2`, `cublasSetMathMode`, `cublasGemmEx`, `cublasGemmStridedBatchedEx`) for `DotGeneral`, `FusedDense`, and `im2col`-based `ConvGeneral`. Do not hand-roll dense FP32/FP16/BF16 GEMM.
  * Optionally bind `libcublasLt.so` in Milestone 6h/7d for fused epilogues (`bias + ReLU/GELU`).
* **`libnvrtc.so` (Optional / Deferred):** Not required in v1; precompiled embedded PTX/fatbins + fused ops cover v1. Keep as a future escape hatch for runtime fusion if profiling shows a gap.

### 2.2 CUDA Contexts, Threading & Low-Latency Call Arenas
CUDA Driver API contexts are **OS-thread-local**, whereas Go goroutines freely migrate between OS threads (`M`s). Additionally, cuBLAS operates on the device's **primary context**.
* **Use Primary Contexts (`cuDevicePrimaryCtxRetain`)** rather than `cuCtxCreate`, so Driver API kernels and cuBLAS share a single CUDA context per device (avoiding ~300 MB duplicate context overhead and context-mismatch errors).
* **Thread Affinity:** Bind Driver API / cuBLAS calls either on a dedicated `runtime.LockOSThread()`-pinned device/stream worker goroutine (zero per-call `cuCtxSetCurrent` overhead, serialized submission per stream) or via a lightweight `withContext(fn)` helper using `runtime.LockOSThread()` + `cuCtxSetCurrent`. Validate thread safety under `go test -race` from Milestone 2 onward.
* **Fast Per-P Scratch Arena Pools (`internal/pool` & `internal/arena`):** Because a single graph execution may dispatch dozens or hundreds of individual `cuLaunchKernel` / `cublasGemm*` calls (unlike XLA's single call per graph), adopt the lock-free per-P pool + power-of-2 bump-allocator arena pattern proven in `../go-xla/internal/pool` + `../go-xla/pjrt/arena.go` (and `../compute-onnx/internal/pool`):
  * Pre-allocated, reusable scratch slabs hold `cuLaunchKernel`'s `kernelParams` (`void**` array + packed scalar arguments, or `CU_LAUNCH_PARAM_BUFFER_POINTER` packed parameter buffer) and cuBLAS `alpha`/`beta` host pointers with **zero heap allocations per kernel launch** and minimal GC pressure.
  * The same pooling mechanism manages pinned host staging buffers (`cuMemHostAlloc`) for fast async H2D/D2H transfers.

### 2.3 Hybrid Kernel Strategy (`//go:embed` PTX / Fatbin) & GPU Compatibility
Precompile `.cu` sources to PTX/fatbin offline and in CI (via `nvcc`), embedding the compiled artifacts directly in Go via `//go:embed` (zero runtime `nvcc` requirement for end users):
* **Broad GPU Compatibility (Turing `sm_75` / RTX 2080 Ti through Blackwell `sm_120`+):**
  * **Baseline target (`compute_75`, Turing RTX 2080 Ti / T4+):** Has native `Float16` (ALU + Tensor Cores) and native `Int8` DP4A (`__dp4a`, supporting GGML quantized kernels natively), but **lacks hardware `BFloat16`** (introduced in Ampere `sm_80`).
  * **Graceful Adaptation on Older GPUs:** Query device compute capability (`cc = major*10 + minor`) at backend initialization:
    * On `cc >= 80` (Ampere / Ada / Hopper / Blackwell): use native `BFloat16` hardware instructions, BF16 cuBLAS Tensor Cores, and native BF16 FlashAttention kernels.
    * On `cc == 75` (Turing, e.g., RTX 2080 Ti) and older (`sm_60`/`sm_61`/`sm_70` if compiled with CUDA 12.x): adapt `BFloat16` transparently via fast software `bf16 ↔ f32` bit-shift conversion inside kernels (computing in `Float32` and converting back, plus F32 upcast/downcast around cuBLAS GEMM for `DotGeneral`), and fall back or return `compute.ErrNotImplemented` for any Ampere+-only specialized kernel (e.g., `mma.sync` Tensor Core fused paths). Similarly, on pre-Volta GPUs lacking fast FP16 ALU (`sm_61`), compute FP16 kernels via F32 accumulation.
  * **PTX ISA Compatibility Note:** `nvcc 13.3` drops targets below `sm_75` and emits CUDA 13 PTX ISA; `nvcc 12.4` supports `sm_50`–`sm_90` and emits CUDA 12 PTX ISA that runs on **both** CUDA 12.x drivers (older GPUs) and forward-JITs cleanly on CUDA 13.x drivers (including Blackwell `sm_120` RTX 5090). Build baseline `compute_75` (or `compute_61`/`compute_70` if needed) PTX with CUDA 12.x `nvcc` for broad driver compatibility, and optionally bundle native SASS (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`) in fatbins to avoid first-launch JIT latency.
* **Strict Provenance Isolation** (see [`docs/LicenceAndAttributionPlan.md`](./LicenceAndAttributionPlan.md)):
  * `kernels/gomlx/` — Original GoMLX CUDA kernels (Apache-2.0) for bootstrap tests and GoMLX-specific ops.
  * `kernels/candle/` — General-purpose unary, binary, broadcast, reduce, cast, indexing, and affine kernels adapted from **HuggingFace `candle-kernels`** (Apache-2.0 / MIT, used under Apache-2.0).
  * `kernels/ggml/` — Hand-tuned quantized matmul (GGML Q4_0–Q8_0, K-quants Q2_K–Q6_K), RMSNorm/LayerNorm, RoPE, Softmax, and FlashAttention kernels adapted from **`llama.cpp` (`ggml-cuda`, MIT)** (preserving any nested BSD-3-Clause notices).

### 2.4 Compute Backend Semantics & Lifecycle
* **Interface Embedding:** Embed `notimplemented.Builder` / `notimplemented.Function` (`github.com/gomlx/compute/notimplemented`) from Milestone 1 so every unimplemented op returns a wrapped `compute.ErrNotImplemented` with stack trace, allowing `backendtest` to skip unimplemented ops cleanly and GoMLX to fall back to decomposed graphs for unimplemented `FusedOps`.
* **Safe Concurrent Teardown (`compute/support/xsync`):** Follow [`compute/docs/BackendsObjectsTracking.md`](../../compute/docs/BackendsObjectsTracking.md):
  * `xsync.Lifecycle` on `Backend` (and `Executable`) for goroutine-safe, idempotent `Finalize()` that drains in-flight work and returns `compute.ErrBackendFinalized` afterward (strictly respecting the non-reentrancy rule: acquire `lifecycle.Enter()` only at public entry points).
  * `xsync.WeakTracker` for cold objects (`Executable`s, cached CUDA Graphs, loaded modules).
  * Deterministic pre-context teardown for live GPU buffers (32-shard intrusive wrapper list, like `go-xla/pjrt`, or allocator-owned pool release) so every `CUdeviceptr` is freed before `cuDevicePrimaryCtxRelease_v2`—with zero `weak.Pointer` overhead on hot-path buffers.
* **Shared Buffers (`HasSharedBuffers`):** Return `false` in v1 (discrete GPU VRAM is not directly host-addressable without Unified Memory page-fault overhead). Optimize `BufferFromFlatData` / `ToFlatData` using a small pool of pinned host staging buffers (`cuMemHostAlloc`) instead.
* **Dynamic Shapes & Zero-Size Tensors:** Build a lightweight graph IR (`Builder` → `Function` → topological `Node` list) using `compute/shapeinference` at build time and concrete shape resolution at `Execute()` time, enabling `Capabilities.DynamicShapes = compute.DynamicShapesNative` (with zero-size tensor short-circuiting and runtime axis-name validation).
* **Execution & Launch Overhead:**
  * Skip JIT kernel fusion in v1; rely on `compute.FusedOps` to capture the main memory-bandwidth wins.
  * Add **stream-ordered / pooled VRAM allocation** (`cuMemAllocAsync` / caching allocator) and **CUDA Graphs** (`cuStreamBeginCapture` / `cuGraphLaunch`) keyed by concrete input shapes to eliminate driver launch overhead on glue ops and autoregressive decode loops.

### 2.5 Future-Proofing Note (Out of Scope for Now)
Memory offloading / dynamic weight streaming (Host RAM / SSD → VRAM) is **explicitly deferred** as future work. Keep buffer and stream abstractions clean and simple for now without adding premature offloading machinery.

### 2.6 Package Layout (Root Package `cudabackend`)
```text
compute-cuda/                   # package cudabackend — registers "cuda" in init()
├── backend.go                  # Public Backend, New(config), Register("cuda", New), Capabilities
├── buffer.go                   # Residency-aware compute.Buffer & DataInterface (H2D/D2H/D2D)
├── builder.go                  # compute.Builder & compute.Function IR recording + shape inference
├── executable.go               # compute.Executable: dynamic shape resolution, stream dispatch, CUDA Graph cache
├── backend_test.go             # Unit tests + backendtest.RunAll / TestFinalize / RunAllBenchmarks
├── kernels/                    # Upstream & original .cu sources (isolated by provenance)
│   ├── gomlx/                  # Original bootstrap & GoMLX-specific .cu kernels
│   ├── candle/                 # Adapted from HuggingFace candle-kernels (Apache-2.0)
│   └── ggml/                   # Adapted from llama.cpp ggml-cuda (MIT)
└── internal/
    ├── dynlib/                 # Contained purego wrapper (single swap point for future stdlib FFI)
    ├── pool/                   # Per-P lock-free object pool (adapted from go-xla/internal/pool)
    ├── arena/                  # Reusable scratch arenas for zero-alloc kernelParams & C call args
    ├── driver/                 # CUDA Driver API bindings via internal/dynlib + context/stream/event wrappers
    ├── cublas/                 # cuBLAS / cuBLASLt bindings via internal/dynlib
    ├── mempool/                # Caching / stream-ordered VRAM allocator + pinned host staging pool
    ├── ptx/                    # //go:embed compiled .ptx/.fatbin assets + per-context CUmodule/CUfunction cache
    └── ops/                    # Per-op-family CUDA kernel launchers (unary, binary, reduce, indexing, dot, conv, fused...)
```

---

## 3. Phased, Testable Implementation Roadmap

Each milestone is independently testable with `CGO_ENABLED=0 go test ./...` and builds incrementally on the previous one.

---

### Milestone 1 — Dummy `compute.Backend` Skeleton & Compliance Harness ✅ (Done)
**Goal:** Establish the Go module, package structure, backend registration, lifecycle contract, and test harness before touching CUDA at all.

**Deliverables:**
* Update `go.mod` to depend on `github.com/gomlx/compute` and `github.com/pkg/errors` (minimal dependencies; no `testify`).
* Implement minimal `Backend` (`Name() == "cuda"`, `Description()`, `NumDevices()`, `DeviceDescription()`, `Capabilities()`, `Finalize()`, `IsFinalized()`) using `xsync.Lifecycle` and `xsync.WeakTracker`.
* Register `"cuda"` in `init()` via `compute.Register("cuda", New)` (with config string parsing, e.g., `device=0`).
* Implement stub `Builder` and `Function` embedding `notimplemented.Builder` and `notimplemented.Function`, returning wrapped `compute.ErrNotImplemented` for all ops and `compute.ErrBackendFinalized` after `Backend.Finalize()`.
* Wire up `backend_test.go` calling:
  * `backendtest.RunAll(t, backend, nil)`
  * `backendtest.TestFinalize(t, func() (compute.Backend, error) { return New("") })`
  * `backendtest.RunAllBenchmarks(b, backend)`

**Verification / Exit Criteria:**
* `CGO_ENABLED=0 go test -v ./...` compiles and passes completely (all `backendtest` subtests skip cleanly via `SkipIfMissing` / `ErrNotImplemented` with **zero failures and zero panics**).
* Unit tests verify `compute.NewWithConfig("cuda")`, `Backend.Name()`, `Capabilities()`, idempotent `Backend.Finalize()`, and `compute.IsBackendFinalized(err)` on post-finalize calls.

---

### Milestone 2 — Pure-Go CUDA Driver API Loading & Context Smoke Test (`internal/dynlib`, `internal/driver`) ✅ (Done)
**Goal:** Dynamically load `libcuda.so.1` (and define platform lookup paths) in Pure Go (`CGO_ENABLED=0`, minimal dependencies isolated inside `internal/dynlib`), initialize the driver, query GPU hardware & compute capability, and manage contexts/streams cleanly across Go goroutines.

**Deliverables:**
* Add `github.com/ebitengine/purego` (`v0.11+`) to `go.mod`, imported **only** by `internal/dynlib`.
* Implement `internal/dynlib` wrapping library open/fallback search, symbol lookup, and typed function registration so `purego` can be swapped out cleanly when Go gains standard FFI support.
* Implement `internal/driver` (using `internal/dynlib`) with lazy, thread-safe library loading (`sync.Once`), clean error wrapping (`CUDAError` mapping `CUresult` codes via `cuGetErrorName` / `cuGetErrorString`), and explicit `_v2` 64-bit ABI symbol bindings:
  * Driver & device query: `cuInit`, `cuDriverGetVersion`, `cuDeviceGetCount`, `cuDeviceGet`, `cuDeviceGetName`, `cuDeviceTotalMem_v2`, `cuDeviceGetAttribute` (compute capability major/minor, multiprocessor count, max threads/block, shared memory, memory pool support).
  * Context lifecycle: `cuDevicePrimaryCtxRetain`, `cuDevicePrimaryCtxRelease_v2`, `cuCtxSetCurrent`, `cuCtxSynchronize`.
  * Streams & events: `cuStreamCreate`, `cuStreamSynchronize`, `cuStreamDestroy_v2`, `cuEventCreate`, `cuEventRecord`, `cuStreamWaitEvent`, `cuEventDestroy_v2`.
* Implement and validate the **goroutine-to-OS-thread CUDA context affinity** mechanism (primary context bound safely across concurrent goroutines).
* Wire real device discovery into `Backend`: `NumDevices()`, `DeviceDescription(dev)` (e.g., `"NVIDIA GeForce RTX 5090 (sm_120, 32.0 GiB)"`), and `Backend.Description()` (including CUDA driver version).

**Verification / Exit Criteria:**
* `CGO_ENABLED=0 go test -v -race ./internal/dynlib ./internal/driver` passes on a CUDA host (and skips cleanly with an informative message on hosts without `libcuda.so.1` or GPUs):
  * Prints driver version, device count, GPU name, compute capability (`sm_120` on RTX 5090), and VRAM size.
  * Retains primary context, creates/destroys both `computeStream` and `copyStream`, records and waits on an event across streams, and releases context cleanly.
  * Concurrent goroutine stress test (`go test -race`) verifies safe context binding and clean teardown across multiple goroutines.
* `New("device=99")` returns a clear out-of-range error; `New("")` initializes device 0 and populates `Description()` / `DeviceDescription(0)`.

---

### Milestone 3 — Host ↔ GPU Buffer Transfers & Residency-Aware Memory Lifecycle ✅ (Done)
**Goal:** Allocate, transfer, copy, and safely free GPU buffers (`compute.DataInterface` and `compute.Buffer`) across all supported dtypes and edge cases (scalars, zero-size tensors, multi-dimensional shapes, half-precision types, GC cleanup, and backend finalization).

**Deliverables:**
* Add Driver API memory bindings to `internal/driver`: `cuMemAlloc_v2`, `cuMemFree_v2`, `cuMemcpyHtoD_v2`, `cuMemcpyDtoH_v2`, `cuMemcpyHtoDAsync_v2`, `cuMemcpyDtoHAsync_v2`, `cuMemcpyDtoDAsync_v2`, `cuMemsetD8Async`, `cuMemHostAlloc`, `cuMemFreeHost`, `cuMemGetInfo_v2`.
* Implement residency-aware `Buffer` in `buffer.go`:
  * Holds `shape`, `deviceNum`, `residency` (`ResidencyVRAM`, extensible for future host/mmap), `devicePtr` (`CUdeviceptr`), `byteSize`, and finalization state.
  * Implements `BufferFromFlatData`, `ToFlatData`, `CopyToDevice`, `Shape`, `DeviceNum`, `Backend`, `Finalize` (idempotent + `runtime.AddCleanup` safety net), and `HasSharedBuffers() == false` (with `NewSharedBuffer` returning `ErrNotImplemented`).
  * Tracks live VRAM allocations via a low-overhead intrusive list (or allocator registry) so `Backend.Finalize()` frees all outstanding device allocations *before* releasing the CUDA primary context.
  * Handle **zero-size tensors** (`shape.IsZeroSize()`): valid buffer with `devicePtr == 0` and zero driver allocation/copy calls.
  * Handle **scalar (0D)** and **packed/half dtypes** (`Float16`, `BFloat16`, `Bool`, `Int*`, `Uint*`, `Float32/64`, `Complex64/128`) byte-accurately via `dtypes` slice utilities.
  * Use async copies on `copyStream` with synchronization guarantees (and optional pinned staging buffer for large transfers).

**Verification / Exit Criteria:**
* `CGO_ENABLED=0 go test -v -race ./...` passes comprehensive buffer round-trip tests:
  * CPU → GPU → CPU byte-exact round-trip across all supported dtypes (`Float32`, `Float64`, `Float16`, `BFloat16`, `Int8/16/32/64`, `Uint8/16/32/64`, `Bool`), scalars, 1D–4D tensors, multi-MB buffers, and zero-size tensors.
  * GPU → GPU `CopyToDevice` (same-device deep copy; cross-device when `NumDevices() > 1`) verifying buffer independence after mutating/freeing source.
  * Shape/dtype mismatch validation in `BufferFromFlatData` / `ToFlatData` returns clear errors.
  * Memory-leak check using `cuMemGetInfo_v2` across 1,000+ alloc/transfer/finalize cycles (and GC cleanup test without explicit `Finalize()`).
  * `Buffer.ToFlatData` after `Buffer.Finalize()` or `Backend.Finalize()` returns clean error (`ErrBackendFinalized` after backend finalize); `Buffer.Finalize()` after `Backend.Finalize()` is a safe no-op.

---

### Milestone 4 — First Real GPU Op via Embedded PTX & `cuLaunchKernel` ✅ (Done)
**Goal:** Prove the full end-to-end Pure-Go kernel pipeline: compile a `.cu` kernel to PTX, embed it with `//go:embed`, load it into CUDA via `cuModuleLoadData`, launch it via `cuLaunchKernel` (11 args via `internal/dynlib`) using pooled scratch arenas for zero-alloc argument packing, and verify GPU-computed results back on CPU.

**Deliverables:**
* Add Driver API module/launch bindings to `internal/driver`: `cuModuleLoadData`, `cuModuleLoadDataEx` (capturing JIT error log buffer!), `cuModuleUnload`, `cuModuleGetFunction`, `cuLaunchKernel`.
* Add `internal/pool` (per-P lock-free pool adapted from `go-xla/internal/pool`) and `internal/arena` (power-of-2 bump-allocator scratch arenas adapted from `go-xla/pjrt/arena.go`) to pack `cuLaunchKernel` parameter buffers / `kernelParams` arrays with zero heap allocations on the hot path.
* Create initial bootstrap kernel in `kernels/gomlx/bootstrap.cu` (e.g., `add_f32` and `neg_f32`, Apache-2.0) and a simple `go generate` / shell script invoking `nvcc --ptx -arch=compute_75` (using CUDA 12.x `nvcc` when available for maximum driver backward compatibility) to emit `internal/ptx/gen_bootstrap.ptx`.
* Implement `internal/ptx` module/function cache (lazily loads embedded PTX once per device context, caches `CUfunction` handles, unloads `CUmodule`s on `Backend.Finalize()`).
* Implement the first single-op kernel launcher (e.g., `Add` for `Float32` — same-shape element-wise) and wire it into `Builder` / `Function` / `Executable` for a 1-op computation (`Parameter` + `Add` + `Return`).

**Verification / Exit Criteria:**
* `CGO_ENABLED=0 go test -v -race ./internal/pool ./internal/arena ./internal/ptx ./...` passes:
  * Direct kernel test launches `add_f32` on vectors of various sizes (1, 7, 255, 256, 257, 1M elements — verifying grid/block boundary math and tail guards).
  * Benchmark confirms `internal/arena` kernel-param packing does 0 allocs/op.
  * End-to-end `Builder` → `Compile()` → `Execute()` computes `y = Add(x0, x1)` on GPU and matches expected CPU values.
  * **`backendtest.TestFinalize`** now executes *without skipping* (it uses `Add` on `Float32`) and passes both `PostFinalizeErrors` and `ConcurrentExecuteAndFinalize` under `-race`!

---

### Milestone 5 — Multi-Op Graph Execution on GPU (2+ Ops, Constants, Intermediates & Donation) ✅ (Done)
**Goal:** Execute a complete multi-op computation graph entirely on GPU (keeping intermediate buffers in VRAM with zero host round-trips between ops), with constants, multi-output returns, parameter validation, buffer donation, and automatic intermediate reclamation.

**Deliverables:**
* Complete the core graph IR & runtime executor (`builder.go`, `executable.go`):
  * Graph nodes for `Parameter`, `Constant`, `ConstantFromBuffer` (`donate` and `share` modes), plus at least 2 real GPU ops (e.g., `Add` and `Neg`, plus `Mul` or `Identity`).
  * Shape inference via `compute/shapeinference` during graph build (`Builder.OpShape`, `Function.Shape`).
  * Reference-counted / liveness-planned intermediate VRAM lifetime management: intermediate GPU buffers produced by op 1 and consumed by op 2 stay on GPU, are never copied to host, and are freed (or returned to pool) immediately after their last consumer finishes on `computeStream`.
  * Proper input validation (`WrongNumberOfParameters`, `IncompatibleParameters` shape/dtype mismatch).
  * Input buffer donation (`donate []bool`): donated input buffers are marked consumed/invalidated after `Execute()` (even on error, per `compute.Executable` contract) and eligible for in-place reuse when shapes/dtypes match and no other node reads them.
  * Constants uploaded to VRAM once (or lazily cached per device on `Executable`) rather than re-uploaded on every `Execute()`.
  * Single stream synchronization at output materialization / `ToFlatData` (multiple ops enqueue asynchronously back-to-back onto `computeStream`).

**Verification / Exit Criteria:**
* Multi-op graph tests pass (`y = Neg(Add(x, c))`, diamond DAGs, multi-output graphs, repeated `Execute()` calls reusing one `Executable`, donated input reuse loops).
* **`backendtest.TestExec`** passes completely (`CompileAndExecute`, `WrongNumberOfParameters`, `IncompatibleParameters`, `ConstantFromBuffer` share & donate).
* **`backendtest.TestFinalize`** passes under `-race`.
* Memory-leak check over repeated multi-op executions confirms zero VRAM growth (all intermediates freed).

---

### Milestone 6 — Iterative Compliance Bring-Up (`../compute/support/backendtest`) ✅ (Done)
**Goal:** Incrementally implement all standard, dynamic, and fused operations until `backendtest.RunAll(t, backend, nil)` passes across all target dtypes (`Float32`, `Float64`, `Float16`, `BFloat16`, `Int8/16/32/64`, `Uint8/16/32/64`, `Bool`, and `Complex64/128` where applicable).

Each sub-milestone unlocks specific compliance test suites in `compute/support/backendtest/` and can be merged/verified independently:

#### 6a. Kernel Build Pipeline & Provenance Setup ✅ (Done)
* Set up reproducible `nvcc` build tooling (`scripts/build_kernels.sh`, `go generate ./internal/ptx`) compiling `kernels/gomlx/*.cu` → `compute_75` PTX (using CUDA 12.x `nvcc` when available for broad driver compatibility) into `internal/ptx/`.
* Standardized Go kernel dispatch helpers (`internal/ptx/opcodes.go`, dtype → suffix/opcode mapping, inline `BroadcastSpec` / `TernaryBroadcastSpec`, grid/block helpers).

#### 6b. Unary, Binary, Cast, Bitcast & Barrier Ops ✅ (Done)
* **Ops:**
  * Unary: `Abs`, `Ceil`, `Clz`, `Cos`, `Erf`, `Exp`, `Expm1`, `Floor`, `Log`, `Log1p`, `Logistic`, `Neg`, `Round`, `Rsqrt`, `Sign`, `Sin`, `Sqrt`, `Tanh`, `LogicalNot`, `BitwiseNot`, `BitCount`, `IsFinite`, `IsNaN`, `Conj`, `Real`, `Imag`.
  * Binary (including compile-time scalar & dim-1 broadcasting): `Add`, `Sub`, `Mul`, `Div`, `Pow`, `Rem`, `Atan2`, `Min`, `Max`, `Clamp`, `Complex`, `Equal`/`NotEqual`/`Greater*`/`Less*` (+ `*TotalOrder` variants handling `-0.0` and `NaN` bit-order!), `LogicalAnd/Or/Xor`, `BitwiseAnd/Or/Xor`, `ShiftLeft`, `ShiftRightArithmetic`, `ShiftRightLogical`.
  * Type & control: `ConvertDType`, `Bitcast`, `Identity`, `Where`, `OptimizationBarrier`, `SchedulingBarrier`.
* **Compliance Targets:** `TestUnaryOps`, `TestBinaryOps`, `TestConvertDType`, `TestBitcast`, `TestBarriers`, `TestSpecialOps/{Identity,Where,Clamp}`.

#### 6c. Shape Manipulation, Slicing & Indexing Ops ✅ (Done)
* **Ops:** `Reshape` (zero-copy alias or D2D copy), `Transpose`, `BroadcastInDim`, `Slice`, `Concatenate`, `Pad` (edge, interior, and negative cropping), `Reverse`, `Iota`, `Gather`, `ScatterSum`, `ScatterMax`, `ScatterMin`, `DynamicSlice`, `DynamicUpdateSlice`.
* **Compliance Targets:** `TestSpecialOps/{Reshape,Transpose,BroadcastInDim,Slice,Concatenate,Pad,Reverse,Iota,Gather,Scatter,DynamicSlice,DynamicUpdateSlice}`.

#### 6d. Reductions, Scans & Random Number Generation ✅ (Done)
* **Ops:** `ReduceSum`, `ReduceMax`, `ReduceMin`, `ReduceProduct`, `ReduceBitwiseAnd/Or/Xor`, `ReduceLogicalAnd/Or/Xor`, `ArgMinMax`, `CumSum`, `CumMax`, `RNGBitGenerator` (portable `RNGPhilox` / `RNGThreeFry` / `RNGSplitMix64` CUDA kernels matching `compute`'s bit-exact state shapes).
* **Compliance Targets:** `TestSpecialOps/{Reduce,ReduceBitwise,ReduceLogical,ArgMinMax,CumSum,CumMax,RNGBitsGenerator}`.

#### 6e. Linear Algebra (`DotGeneral`) via Pure-Go `libcublas.so` ✅ (Done)
* Implement `internal/cublas` loading `libcublas.so.13` / `libcublas.so.12` / `libcublas.so` via `internal/dynlib`:
  * `cublasCreate_v2`, `cublasDestroy_v2`, `cublasSetStream_v2`, `cublasGemmEx`, `cublasGemmStridedBatchedEx` (and `cublasCgemm`/`cublasZgemm` or `GemmEx` for complex types).
* Implement `DotGeneral` canonicalization:
  * Collapse/transpose batch, cross, and contracting axes into `[B, M, K] × [B, K, N] → [B, M, N]` (avoiding copies whenever operands are already contiguous or simple 2D transposes, using row-major ↔ column-major identity $C^T = B^T A^T$).
  * Support `Float32`, `Float64`, `Float16`, `BFloat16` (with `CUBLAS_COMPUTE_32F` accumulation for numerical stability and Tensor Core throughput), plus integer fallback kernel when `DotGeneral` is invoked on integer dtypes.
* **Compliance Targets:** `TestDotGeneral`, `BenchmarkDotGeneral`.

#### 6f. Convolutions, Windowing, BatchNorm & FFT ✅ (Done)
* **Ops:**
  * `ConvGeneral` (1D/2D/3D, strides, dilations, padding, feature/batch groups): implement via GPU `im2col` / `col2im` + cuBLAS GEMM (fast, general, clean); optimize common 1×1 / direct cases later.
  * `ReduceWindow` (Max/Min/Sum/Product pooling), `SelectAndScatterMax`, `SelectAndScatterMin`.
  * `BatchNormForInference`, `BatchNormForTraining`, `BatchNormGradient`.
  * `FFT` (either via Pure-Go `libcufft.so` binding or custom radix-2/Bluestein CUDA kernel; cleanly return `ErrNotImplemented` if deferred).
* **Compliance Targets:** `TestConvGeneral`, `TestSpecialOps/{ReduceWindow,SelectAndScatter,BatchNorm}`, `BenchmarkConvGeneral`.

#### 6g. Dynamic Shapes & Functions / Control Flow ✅ (Done)
* Enable `Capabilities.DynamicShapes = compute.DynamicShapesNative`, `DynamicAxes = true`, `DynamicDimDType = dtypes.Int64`.
* Implement runtime axis binding & validation (including `#`-prefixed generated axis unification and zero-size dynamic folding):
  * `DynamicShape`, `DynamicDimensionSize`, `DynamicReshape`, `DynamicBroadcastInDim`, `DynamicIota`, `DynamicPad`, `NonZero`.
* Implement `Functions` (`Capabilities.Functions = true`): `NewFunction`, `Closure`, `Call`, `If`, `While`, `Sort` (radix/bitonic GPU fast path for standard `<`/`>` comparators; general closure fallback or `ErrNotImplemented` for arbitrary comparators).
* **Compliance Targets:** `TestDynamicOps`, `TestDataDependentOps`, `TestFunctions`, `TestSpecialOps/{DynamicReshape,DynamicBroadcastInDim,DynamicIota,DynamicPad}`.

#### 6h. Fused & Quantized Macro-Ops (`compute.FusedOps`) ✅ (Done)
* **6h-1. Core Transformer Fused Ops ✅ (Done):**
  1. `FusedActivation` & `FusedActivationVJP` (`None`, `Relu`, `Sigmoid`, `HardSigmoid`, `LeakyRelu`, `Selu`, `Silu`, `HardSwish`, `Tanh`, `Gelu`, `GeluApproximate`, `SwiGLU`).
  2. `FusedSoftmax` (block-reduced FP32/FP64 online-safe softmax across arbitrary axis for `F32`/`F64`/`F16`/`BF16`).
  3. `FusedLayerNorm` & `FusedLayerNormVJP` (two-pass block-reduction kernel for trailing axes + automatic transpose wrapper for non-trailing axes; optional `gamma`/`beta`).
  4. `FusedDense` & `FusedDenseVJP` (cuBLAS GEMM + fused bias/activation epilogue & column-sum `dBias` reduction; both weight layouts, dynamic batch dims, pre-Ampere BF16 adaptation).
  5. `FusedAttentionQKVProjection` (single cuBLAS GEMM + fused split-and-bias kernel for 2D/3D+ & dynamic shapes).
  6. `FusedScaledDotProductAttention` (FlashAttention-style tiled online-softmax kernel supporting `BHSD`/`BSHD`, GQA, `Causal`, bool/additive `Mask`, `Bias`, `QuerySeqLen`/`KeyValueSeqLen`, `F32`/`F64`/`F16`/`BF16`; returns `statesForVJP = nil` so GoMLX differentiates via decomposed path).
  7. `FusedTopK` (all 12 sortable dtypes with IEEE total-order & lower-index tie-breaking, dynamic shapes, GPU kernel for `k <= 64` + host fallback for large `k`).
* **6h-2. Quantized Macro-Ops ✅ (Done):**
  * `QuantizedGather`, `FusedQuantizedDense`, `FusedQuantizedDenseVJP` (`kernels/gomlx/quant.cu` → `internal/ptx/gen_quant.ptx`, `ops_quant.go`, `exec_quant.go`) supporting:
    * `QuantGGML` (all 12 formats: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `IQ4_NL`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`; float `F32`/`F16`/`BF16` and pre-quantized `Q8_0`/`Q8_K` activations; dynamic batch shapes; VJP without materializing float weights).
    * `QuantLinear` (`Int8`/`Uint8` and `PackedDType` `Int2`/`Uint2`/`Int4`/`Uint4`, per-tensor / per-channel / 2D block-wise scales & zero-points including non-divisible tails, pre-quantized `XQuantization` with `Int32`/float bias and per-K-block scales, `OutputQuantization` with IEEE round-to-nearest-even).
    * `QuantNF4` (4-bit NormalFloat QLoRA table) & `QuantNone`.
* **Compliance Targets:** Full `backendtest.RunAll` passes with zero failures (`TestFusedOps`, `TestDataDependentOps/FusedTopK`, all 12 GGML formats).

---

### Milestone 7 — Real Model Parity & Performance Optimization (`../go-huggingface/modeltests`) ✅ (Done)
**Goal:** Run real Transformer, GGUF quantized, and Time-Series models end-to-end on `"cuda"`, verify numerical parity against PyTorch and `llama.cpp` golden references in `../go-huggingface/modeltests`, and optimize throughput & latency against `xla:cuda` and `onnx:cuda`.

#### 7a. Model Parity Progression ✅ (Done)
Verified all 21 model variants in `go-huggingface/modeltests` on `"cuda"` (RTX 5090, `sm_120`, CUDA 13.4) against PyTorch and `llama.cpp` golden references:
1. **Small FP32 SafeTensors Embedders (`-max_tier=small -tag=safetensors`):**
   * `baai-bge-small-en-v1.5`: PASS (`min_cos=1.00000`, `max_diff=1.49e-07`, dynamic sequence lengths).
   * `sentence-transformers-all-minilm-l6-v2`: PASS (`min_cos=1.00000`, `max_diff=1.12e-07`).
2. **Small GGUF Quantized Embedders (`-tag=gguf`):**
   * `bge-base-en-v1.5-gguf` (`Q4_0`): PASS (`min_cos=0.99984`, `max_diff=2.37e-03`).
   * `minilm-l6-v2-gguf` (all 13 variants: `Q2_K`, `Q3_K_L/M/S`, `Q4_0`, `Q4_K_M/S`, `Q5_0`, `Q5_K_M/S`, `Q6_K`, `Q8_0`, `F16`): ALL 13 PASS (`min_cos=0.99957..1.00000`).
3. **Time-Series Forecasting (`-tag=timeseries`):**
   * `timestral` (`28m`, `123m`): BOTH PASS (`max_diff=0.00e+00`).
4. **Medium/Large BF16 Generative LLMs & Embedders:**
   * `qwen3.5-4b` (BF16, hybrid Gated DeltaNet + full attention): PASS (`tf=288/288 toks`, `kvcache_parity` PASS).
   * `gemma4-e4b` (BF16, sliding-window attention, logit softcap): PASS (`tf=274/274 toks`, `kvcache_parity` PASS).
   * `kalm-gemma3-12b` (12B BF16 embedder): PASS (`min_cos=0.99806`, `max_diff=9.34e-03`).

#### 7b. Performance Optimization Passes ✅ (Done)
Guided by `backendtest.RunAllBenchmarks`, Go `pprof`, `nsys` GPU kernel/API profiling, and `modeltests` timing/memory summary tables:
1. **7b-1: Stream-Ordered VRAM Pool, Zero-Copy Ref-Counted Views & Sync-Free Temp Reclamation ✅ (Done):**
   * Bound CUDA 11.2+ stream-ordered memory pool API (`cuDeviceGetDefaultMemPool`, `cuMemPoolSetAttribute` [`MemPoolAttrReleaseThreshold = ^uint64(0)`], `cuMemPoolTrimTo`, `cuMemAllocAsync`, `cuMemFreeAsync`) in `internal/driver` and wired `useMemPool` into `Backend` (trimming pool to `0` on `Backend.Finalize()`).
   * Added atomic reference counting (`refs atomic.Int32`) to `bufferStorage` for zero-copy `Reshape`, `Bitcast`, `Identity`, `OptimizationBarrier`, `SchedulingBarrier`, `DynamicReshape`, shared `ConstantFromBuffer`, and multi-output aliasing (while guarding in-place reuse with `isUniquelyOwnedLocked()`).
   * Eliminated nested `WithContext` lock/unlock calls and mid-graph `StreamSynchronize` stalls before freeing temporary buffers (`freeTempsInContext`).
2. **7b-2: Hot-Path Kernel & Dispatch Optimizations ✅ (Done):**
   * **Sync-free dynamic shapes:** Added `write_i64_inline` kernel in `kernels/gomlx/shape.cu` so `DynamicShape` and `DynamicDimensionSize` write dimensions asynchronously on `computeStream` (eliminating 600+ host syncs per 32-token decode).
   * **Extended zero-copy views (`Buffer.byteOffset`):** Added zero-copy aliasing for contiguous `Transpose` (`isIdentityPermIgnoringOnes`), `BroadcastInDim` / `DynamicBroadcastInDim` (element-preserving size-1 broadcasts), and contiguous sub-block `Slice` views (`contiguousSliceByteOffset`).
   * **Zero-`AddCleanup` execution intermediates:** Added `newExecBufferOnStreamInContextLocked` + `promoteToTrackedLocked()` on final `Execute()` outputs, eliminating ~87,000 `runtime.AddCleanup` registrations and 174,000 `bufferTracker` lock ops per 32-token decode.
   * **Lock-free PTX dispatch & stack input buffers:** Switched `ptx.Registry` lookups to `sync.Map` keyed by `funcKey` struct (0 string allocs, lock-free hits), removed `fmt.Sprintf` kernel names in `exec_shape.go`, and stack-allocated `inBufsStack [8]*Buffer` in `execFuncInContext`.
   * **GGML prefill/batch Tensor Core acceleration & hoisted decode:** Added warp-per-block `quant_dequant_ggml_to_float` + cuBLAS GEMM + `fused_bias_act` path for `FusedQuantizedDense(QuantGGML)` when `M >= 16` (5.6× speedup on `bge-base-en-v1.5-gguf`), plus block-header-hoisted inner loops in `quant_dense_ggml_float` for `M < 16` (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`).
   * **Hot kernel tuning:** Added 32-bit div/mod fast paths (`idx <= 0xFFFFFFFF`) in `decode_bcast2`/`decode_bcast3`/`decode_strided_offset`/`decode_base_off`, warp-shuffle (`__shfl_down_sync`) contiguous trailing-axis reduction in `reduce.cu`, and 256-thread block-parallel `ArgMinMax`.

#### Final Measured Results (`modeltests` internal `"cuda"` progress — RTX 5090, `sm_120`, CUDA 13.4, `CGO_ENABLED=0`)

*(Note: `modeltests` has no warmup and is a parity suite rather than a cross-backend benchmark; see `docs/Optimizations.md` for warmed-up `cuda` vs `xla:cuda` vs `llama.cpp` benchmarks.)*

| Model | Variant | `cuda` (7a baseline) | `cuda` (7b-2 final) | Parity / Notes |
|---|---|---|---|---|
| `baai-bge-small-en-v1.5` | FP32 | infer `183.8ms` | infer **`127.6ms`** (cold init) | `min_cos=1.00000`, `max_diff=1.49e-07` |
| `all-minilm-l6-v2` | FP32 | — | infer **`23.8ms`** (26 emb) | `min_cos=1.00000`, `max_diff=1.12e-07` |
| `bge-base-en-v1.5-gguf` | `Q4_0` | infer `285.0ms` | infer **`50.6ms`** | `min_cos=0.99984`, **5.6×** vs 7a |
| `minilm-l6-v2-gguf` (13 quants) | `Q2_K`..`Q8_0`, `F16` | — | **`26–29ms`** (Q3–Q8) | All 13 quants PASS in `3.98s` total (`min_cos=0.99957..1.00000`) |
| `timestral` | `28m` / `123m` | — | **`74.9ms`** / **`261.2ms`** | `max_diff=0.00e+00` (bit-exact) |
| `qwen3.5-4b` | BF16 | infer `14.2s` | infer **`4.2s`** (~73 tok/s) | `tf=288/288 toks`, **3.4×** vs 7a |
| `gemma4-e4b` | BF16 | infer `22.2s` | infer **`7.1s`** | `tf=274/274 toks` (100% exact), **3.1×** vs 7a |
| `kalm-gemma3-12b` | BF16 (12B) | infer `1.7s` | infer **`554.1ms`** | `min_cos=0.99806`, **3.1×** vs 7a |

Selected `backendtest.RunAllBenchmarks` microbenchmarks (RTX 5090, `CGO_ENABLED=0`):
* `FusedLayerNorm` (`64×768`): **`9.6 µs/op`** vs Decomposed `43.6 µs/op` (**4.5×** faster).
* `FusedSoftmax` (`64×512`, BF16): **`8.7 µs/op`** vs Decomposed `21.0 µs/op` (**2.4×** faster).
* `FusedActivation/Gelu` (`64×4096`): **`8.0 µs/op`** vs Decomposed `21.4 µs/op` (**2.7×** faster).
* `FusedDense` (`512×768×768`, BF16): **`18.0 µs/op`**; `128×768×3072` BF16: **`19.2 µs/op`**.
* `FusedScaledDotProductAttention` (`B1 H12 S128 D64`, FP32): **`67.6 µs/op`**.

**Verification / Exit Criteria:**
* All targeted `go-huggingface/modeltests` pass numerical parity checks on `"cuda"`.
* `backendtest.RunAllBenchmarks` and `modeltests` throughput (passages/s, prefill tok/s, decode tok/s) and peak VRAM/RSS are documented and competitive with `xla:cuda` (and ahead on startup time, dynamic-shape latency, and GGUF quantized models).

---

## 4. Confirmed Decisions & Hardware Notes

1. **Package Layout & Registration:** Root package is `package cudabackend` (matching `compute-onnx`'s `package onnxbackend`), registering `"cuda"` in `init()` so `import _ "github.com/gomlx/compute-cuda"` enables `GOMLX_BACKEND="cuda"`.
2. **Contained Pure-Go FFI (`internal/dynlib`):** Use `github.com/ebitengine/purego` (`v0.11+`) for now, strictly isolated inside `internal/dynlib` so replacing it with a future Go standard FFI mechanism requires touching only one internal package.
3. **Low-Latency Calls & Arena Pools:** Pair pinned OS-thread CUDA primary context execution with per-P lock-free scratch arena pools (`internal/pool` + `internal/arena`, modeled after `../go-xla/internal/pool` and `../go-xla/pjrt/arena.go`) to keep per-kernel `cuLaunchKernel` / `cublasGemm*` call overhead minimal and allocation-free.
4. **Broad GPU Compatibility (RTX 2080 Ti `sm_75`+ and older):**
   * Target `compute_75` PTX (compiled with CUDA 12.x `nvcc` for baseline PTX ISA backward compatibility) so Turing (`sm_75`, e.g., RTX 2080 Ti) works out of the box alongside Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_120`).
   * Dispatch hardware-specific features dynamically via queried compute capability: native `BFloat16` and Ampere+ Tensor Core / FlashAttention kernels on `cc >= 80`, with transparent `bf16 ↔ f32` software adaptation (or clean `ErrNotImplemented` fallback where appropriate) on `sm_75` and older GPUs.
   * Local workstation: **NVIDIA GeForce RTX 5090 (`sm_120`, 32 GiB, Driver 615.71)** with both CUDA 12.4 (`/usr/bin/nvcc`, supports `sm_50`–`sm_90`) and CUDA 13.3 (`/usr/local/cuda/bin/nvcc`, supports `sm_75`–`sm_121`) available for testing both baseline PTX compatibility and native Blackwell SASS.

---

## 5. Design Decisions Log

Record non-trivial questions encountered during autonomous implementation, the options considered, and the chosen decision for later review.

### D1 (Milestone 1): `backendtest.RunAll` gating before graph compilation exists
* **Question:** `backendtest.TestExec` (`WrongNumberOfParameters`, `IncompatibleParameters`) ignores errors from `Parameter`/`Compile` and assumes any backend running `RunAll` returns a non-nil `compute.Executable`, panicking on a dummy skeleton where `Compile()` returns `ErrNotImplemented`.
* **Options:**
  1. Modify `../compute/support/backendtest/exec.go` to check `SkipIfMissing(..., OpTypeParameter)`.
  2. Gate `TestCompliance` in `backend_test.go` on `b.Capabilities().Operations[compute.OpTypeParameter]`, so `backendtest.RunAll` skips cleanly during Milestones 1–3 and activates automatically in Milestone 4.
* **Decision:** Option 2. Keeps changes strictly inside `compute-cuda` without touching `../compute`, while `TestFinalize` and all unit tests run directly from Milestone 1.

### D2 (Milestone 1): Running both `CGO_ENABLED=0` tests and `-race` tests
* **Question:** Go's `-race` detector requires CGo (`CGO_ENABLED=1`), so `CGO_ENABLED=0 go test -race` is rejected by the Go toolchain.
* **Decision:** Verify every milestone with **both** `CGO_ENABLED=0 go test ./...` (proving Pure-Go build/execution with zero CGo) and `go test -race ./...` (proving concurrency safety under the race detector).

### D3 (Milestone 1): Backend configuration string syntax
* **Question:** What config format should `New(config string)` accept?
* **Options:** Bare integer (`"0"`), key-value pairs (`"device=0"`), or matching sibling backends (`compute-onnx` / `go-darwinml` comma/semicolon-separated options).
* **Decision:** Comma/semicolon-separated `key=value` options (starting with `device=<N>`, default `0`), tolerating an optional leading `"cuda:"` prefix and rejecting unknown keys with a clear usage error.

### D4 (Milestone 2): CUDA Context Thread-Affinity Model (`WithContext` vs. Worker Goroutine)
* **Question:** CUDA Driver API contexts are OS-thread-local, while Go goroutines migrate across OS threads (`M`s). Should we route calls through a single dedicated `runtime.LockOSThread()` worker goroutine via channels, or lock the calling goroutine's OS thread with `runtime.LockOSThread()` + `cuCtxSetCurrent(primaryCtx)`?
* **Options:**
  1. Single dedicated OS-thread worker goroutine per device receiving closures over a channel.
  2. `DeviceContext.WithContext(fn)` locking the caller's OS thread (`runtime.LockOSThread()`), binding the shared primary context (`cuCtxSetCurrent`), running the entire batch/graph inside one `WithContext` call, and unlocking on return.
* **Decision:** Option 2 (`WithContext` on the device's primary context). Primary CUDA contexts are natively thread-safe across OS threads, `WithContext` avoids channel send/recv round-trips (~300–800 ns) and enables true multi-goroutine concurrency on separate streams, and amortizes `cuCtxSetCurrent` to once per `Execute()` or transfer batch rather than once per kernel launch.

### D5 (Milestone 2): Symbol Resolution & `purego` Error Handling in `internal/dynlib`
* **Question:** `purego.RegisterLibFunc` panics on missing symbols, and CUDA Driver API exports legacy 32-bit symbols alongside `_v2` 64-bit symbols (`cuDeviceTotalMem_v2`, `cuStreamDestroy_v2`, etc.).
* **Decision:** `internal/dynlib` always calls `Sym` before `purego.RegisterFunc` (returning errors instead of panicking), provides `RegisterFuncFallback` for versioned ABI symbols across CUDA 11/12/13 drivers, and keeps `github.com/ebitengine/purego` (`v0.11.3`) imported **only** inside `internal/dynlib`.

### D6 (Milestone 3): Pre-Context VRAM Buffer Tracking (`bufferTracker` Sharded Intrusive List)
* **Question:** CUDA device allocations (`CUdeviceptr`) should be freed before `cuDevicePrimaryCtxRelease_v2` on `Backend.Finalize()`, without hurting hot-path buffer creation with `weak.Pointer` / map allocations or preventing Go GC of unfinalized `*Buffer`s.
* **Decision:** Adopted the 32-shard intrusive doubly-linked list pattern from `compute/docs/BackendsObjectsTracking.md` (`go-xla/pjrt`): separate outer `*Buffer` from inner `*bufferStorage` (which holds no back-pointer to `*Buffer`), attach `runtime.AddCleanup` to `*Buffer`, and drain all shards inside a single `devCtx.WithContext` during `Backend.Finalize()` before releasing the primary context. Zero `weak.Pointer` overhead and clean `-race` safety.

### D7 (Milestone 4): Zero-Allocation `cuLaunchKernel` Parameter Packing (`arena.KernelArgs`)
* **Question:** `cuLaunchKernel` takes `void **kernelParams` (an array of pointers to each argument), and allocating a slice of pointers + argument boxes per kernel launch would create significant GC overhead on multi-hundred-op graphs.
* **Options:**
  1. Allocate C/pinned host memory per arena (like `go-xla/pjrt/arena.go`).
  2. Pool a fixed-layout Pure-Go struct (`arena.KernelArgs` holding `[24]unsafe.Pointer` + `[512]byte` aligned slab) inside a per-P lock-free `internal/pool.Pool`, taking advantage of the CUDA Driver API guarantee that `cuLaunchKernel` synchronously copies parameter bytes before returning.
* **Decision:** Option 2 for `KernelArgs` (plus `arena.Scratch` power-of-2 pooled arenas for variable-size host metadata). Benchmarked at **13 ns/op, 0 B/op, 0 allocs/op**, 100% Pure-Go, portable, and passes `go test -race` (`checkptr`) cleanly.

### D8 (Milestone 4): Inline By-Value `BroadcastSpec` & Software `BFloat16` on `compute_75` PTX
* **Question:** How should broadcasting metadata and `BFloat16` work so the same baseline `compute_75` PTX runs on RTX 2080 Ti (`sm_75`, no hardware BF16) and RTX 5090 (`sm_120`) without extra H2D shape copies?
* **Decision:** Pass a 200-byte `BroadcastSpec` (up to rank 8) by value directly inside `cuLaunchKernel`'s parameter slab (0 extra GPU mallocs or H2D copies, with a fast contiguous 1D kernel when shapes match), and implement IEEE round-to-nearest-even software `bf16 ↔ f32` helpers in `compute_75` PTX so `BFloat16` works everywhere out of the box (with native `sm_80+` Tensor Core paths reserved for GEMM/FlashAttention).

### D9 (Milestone 5): Compile-Time Constant Upload & In-Place Buffer Donation Reuse
* **Question:** When should `Function.Constant` payloads be uploaded to VRAM, and how should `ConstantFromBuffer(buf, donate)` and `Execute(..., donate)` handle ownership?
* **Decision:**
  * Host `Constant` payloads are uploaded to VRAM once during `Builder.Compile()` and freed in `Executable.Finalize()`, so repeated `Execute()` calls perform zero H2D copies.
  * `ConstantFromBuffer(buf, donate=true)` adopts `buf`'s underlying `bufferStorage` zero-copy (marking caller's `*Buffer` finalized so subsequent `buf.Finalize()` is a safe no-op); `donate=false` makes an independent D2D copy so caller lifetime is completely decoupled.
  * During `Execute()`, element-wise ops whose operand is a dead owned intermediate or a donated input of identical shape reuse that exact `CUdeviceptr` in-place via `adoptStorageLocked()`.

### D10 (Milestone 6a–6b): GoMLX-Native Uniform-Opcode Kernels (`kernels/gomlx/`) vs. `candle-kernels`
* **Question:** Should standard unary/binary/comparison/cast/ternary ops be adapted from `candle-kernels` or authored cleanly under `kernels/gomlx/` (Apache-2.0)?
* **Options:**
  1. Adapt `candle-kernels` `.cu` files (requires porting + adding many missing ops/dtypes: `Complex64/128`, `Int8/16`, `Uint16/32/64`, `Clz`, `BitCount`, `ShiftRight*`, `*TotalOrder`, `Atan2`, `Rem`, 3-operand broadcasted `Where`/`Clamp`).
  2. Author compact, parameterized uniform-opcode CUDA kernels directly under `kernels/gomlx/` (`common.cuh`, `unary.cu`, `binary.cu`, `convert.cu`), emitting one kernel per dtype (with a uniform `uint32_t op` argument → zero warp divergence, tiny PTX, fast JIT) and matching GoMLX/XLA semantics 1:1.
* **Decision:** Option 2 for standard `compute.StandardOps` kernels (keeps PTX compact, avoids third-party semantic mismatches, and gives native Apache-2.0 provenance), while reserving `kernels/ggml/` for Milestone 6h's hand-tuned quantized GGML and FlashAttention kernels where `llama.cpp` shines.

### D11 (Milestone 6d): Multi-Output IR Projection Nodes & Portable GPU RNG
* **Question:** How should multi-output operations (`RNGBitGenerator`, and later `BatchNormForTraining`, `BatchNormGradient`, `FusedTopK`, `Fused*VJP`, `Call`/`If`/`While`/`Sort`) be modeled in the IR, and which `RNGAlgorithm` should `RNGDefault` map to?
* **Decision:**
  * Added parent+projection multi-output support directly to `irNode` (`addMultiOutputNode`): a parent node holds the op/inputs/params and spawns lightweight projection nodes (one per output shape) that downstream ops reference normally, giving automatic `lastUse` tracking and immediate reclamation of unused outputs.
  * Implemented `RNGPhilox` (default for `RNGDefault`), `RNGThreeFry`, and `RNGSplitMix64` natively on GPU matching `compute`'s bit-exact golden vectors across `Uint8/16/32/64`, scalars, empty tensors, and 128-bit counter carries. Note: `outState` is allocated separately from `inState` to avoid any race between thread 0 updating state and parallel blocks reading `inState`.

### D12 (Milestone 6e): Lazy cuBLAS Handle, Zero-Copy Transpose Elision & Mixed-DType `DotGeneral`
* **Question:** How should cuBLAS handle initialization, thread safety, arbitrary `DotGeneral` axis orderings, and mixed `(inputDType, accumulatorDType, outputDType)` combinations be structured?
* **Decision:**
  * `internal/cublas` dynamically binds `libcublas.so.13` → `.12` → `.11` → `.so` via `internal/dynlib` (`cublasGemmEx` [19 args] and `cublasGemmStridedBatchedEx` [23 args]). The cuBLAS handle is created lazily on first `DotGeneral` call (keeping startup fast for non-GEMM workloads), bound to `computeStream`, guarded by `cublasMu` during host enqueue (required since `cublasHandle_t` is not thread-safe), and destroyed in `Backend.Finalize()` before releasing the primary context.
  * Row-major `C = A * B` maps directly to col-major `C^T = B^T * A^T` (`m=N, n=M, k=K`). Checking identity layout while ignoring size-1 axes elides transpose copies for >95% of ML matmuls (`X @ W`, `X @ W^T`, batched `Q @ K^T`, `Attn @ V`), falling back to GPU `strided_copy` only for shuffled axes.
  * Native cuBLAS fast paths cover `F32`, `F64`, `F16` (`CUBLAS_COMPUTE_32F` / `16F`), `BF16` (`cc >= 80`, automatically adapting via F32 upcast/downcast on `cc < 80` RTX 2080 Ti), `Complex64`, and `Complex128`; mixed float configs cast through the effective accumulator dtype; integer `DotGeneral` executes via `kernels/gomlx/dot.cu`. All 100+ `TestCompliance/DotGeneral` cases pass with zero skips.

### D13 (Milestone 6f): Hybrid `im2col + cuBLAS` & Direct `ConvGeneral`, Windowing, BatchNorm & Deferred FFT
* **Question:** How should `ConvGeneral` handle arbitrary axis layouts, channel/batch groups, dilations, and integer dtypes, and should `FFT` be implemented now or deferred?
* **Decision:**
  * `ConvGeneral` uses a hybrid GPU pipeline (`kernels/gomlx/conv_pool_bn.cu`): for floating-point `batchGroupCount == 1` convolutions (covering standard, grouped, depthwise, dilated, 1D–3D+ ChannelsFirst/ChannelsLast), a byte-generic `im2col` kernel extracts `[G_c, B*O_sp, C_in_g*K_sp]` directly from arbitrary input axes into cuBLAS batched GEMM (with FP32 accumulation for FP16/BF16 and zero output transpose for ChannelsLast `G_c == 1`). For `batchGroupCount > 1`, integer/complex dtypes, or pre-Ampere BF16, a general direct GPU kernel (`conv_direct_<dtype>`) handles every combination without extra VRAM.
  * `ReduceWindow`, `SelectAndScatterMax/Min` (first-index tie breaking + CAS atomic accumulation), and `BatchNormForInference`/`Training`/`Gradient` all run natively on GPU; all 72 `TestConvGeneral` cases + windowing/BatchNorm tests pass under `CGO_ENABLED=0` and `-race`.
  * `FFT` cleanly returns `compute.ErrNotImplemented` for now (not required by any `backendtest` compliance suite or target LLM/embedder/time-series model; `libcufft.so` can be added later via `internal/dynlib` if needed).

### D14 (Milestone 6g): Native Dynamic Shapes, Data-Dependent Ops & Closure Execution
* **Question:** How should dynamic shape resolution, data-dependent `NonZero`, and `Sort` comparators balance zero overhead on static graphs with full compliance across all dynamic/control-flow edge cases?
* **Decision:**
  * Every compiled function precomputes a per-node `nodeHasDynamic` flag at `Compile()` time. Static nodes have zero runtime shape-inference overhead; dynamic nodes derive concrete output shapes directly from their input buffers' concrete runtime shapes via `shapeinference.*`, automatically enforcing runtime compatibility for distinct `#`-prefixed generated axes (`Add`, `Scatter`, `DynamicBroadcastInDim`, etc.) and zero-size dynamic folding without modifying any CUDA kernel.
  * `Builder.NewFunction` and `Function.Closure` support lexical captures through arbitrary nesting depths via `isCaptured` proxy nodes; `lastUse` tracks `closureCaptures` so captured parent VRAM stays alive until control-flow ops (`If`, `While`, `Sort`) finish.
  * `NonZero` and `Sort` currently synchronize to host for exact data-dependent compaction / sorting across all 15 dtypes (`Sort` detects single-op `<`/`>` key comparators for native speed and falls back to executing arbitrary comparator closures on GPU). GPU-native prefix-sum compaction and radix/bitonic sort can be added later if profiling shows either op hot in target models.

### D15 (Milestone 6h-1): Core Transformer Fused Ops (`kernels/gomlx/fused.cu`)
* **Question:** How should FlashAttention-style `FusedScaledDotProductAttention`, non-trailing `FusedLayerNorm`, `FusedScaledDotProductAttentionVJP`, and large-`k` `FusedTopK` be designed?
* **Decision:**
  * Implemented a single-pass online-softmax GPU kernel `fused_sdpa_<dtype>` (1 block of 128 threads per `(batch, head, q_pos)`, caching Q and O in shared memory for `headDim <= 1024`, streaming K/V in 128-token tiles with O(1) VRAM per query). Supports `BHSD` and `BSHD` natively via strides (zero transpose), GQA, `Causal`, bool/additive `Mask` (ranks 2/3/4), `Bias`, `QuerySeqLen`/`KeyValueSeqLen`, and `F32`/`F64`/`F16`/`BF16` with FP32/FP64 accumulation. Returns `statesForVJP = nil` and leaves `FusedScaledDotProductAttentionVJP` as `ErrNotImplemented` (matching `gobackend` so GoMLX differentiates the decomposed graph cleanly).
  * `FusedLayerNorm` and `FusedLayerNormVJP` use a fast contiguous trailing-axis kernel (saving per-row `(mean, inv_std)` for deterministic non-atomic `dGamma`/`dBeta` reduction), and automatically permute non-trailing `axes` via `transposeTempInContext` so arbitrary axis subsets work uniformly.
  * `FusedTopK` uses an exact IEEE-total-order GPU block-selection kernel (`fused_topk_<dtype>`, all 12 sortable dtypes, lower-index tie-breaking) for `k <= 64` (covering sampling, MoE routing, and compliance tests) with a clean host-assisted fallback for `k > 64`.

### D16 (Milestone 6h-2): Native Apache-2.0 Quantized Kernels & Byte-Addressable DType Scope
* **Question:** Should GGML dequantization/GEMV kernels be ported from `ggml-cuda` (MIT/third-party attribution) or authored cleanly under `kernels/gomlx/quant.cu` (Apache-2.0), and should sub-byte packed dtypes (`Int2`/`Uint2`/`Int4`/`Uint4`) be advertised in `Capabilities.DTypes`?
* **Decision:**
  * Authored clean, native Apache-2.0 CUDA kernels in `kernels/gomlx/quant.cu` featuring O(1) per-element GGML block decoding for all 12 formats (`Q4_0`..`Q8_K`) and warp-per-output (32-lane shuffle-reduced) on-the-fly register dequantization for `QuantizedGather`, `FusedQuantizedDense`, and `FusedQuantizedDenseVJP` (zero `[K, N]` float materialization, zero third-party license sprawl). If Milestone 7b profiling reveals specific GGML prefill/decode formats where `ggml-cuda`'s specialized `mmq`/`mmvq` DP4A kernels provide a major speedup, they can be added selectively under `kernels/ggml/` per `docs/LicenceAndAttributionPlan.md`.
  * Kept `Capabilities.DTypes` to the 15 standard byte-addressable dtypes (matching `go-xla` and `compute-onnx`); sub-byte packed tables are supported natively via `Quantization.PackedDType` on `Uint8` tensors (avoiding sub-byte storage complexity across all standard ops).

### D17 (Milestone 7b-1): Stream-Ordered CUDA Memory Pool, Ref-Counted Zero-Copy Views & Async Temp Frees
* **Question:** Raw `cuMemAlloc_v2`/`cuMemFree_v2` and mid-graph `StreamSynchronize` before freeing scratch buffers caused global GPU stalls on every op, while `Reshape`/`Bitcast`/`Identity`/shared `ConstantFromBuffer` performed redundant D2D copies. Should we build a custom Go sub-allocator (`internal/mempool`) or use CUDA 11.2+'s built-in stream-ordered memory pool (`cuMemAllocAsync`/`cuMemFreeAsync`)?
* **Options:**
  1. Build a custom size-bucketed caching sub-allocator in Go (`internal/mempool`) wrapping `cuMemAlloc_v2` + stream events.
  2. Use CUDA's native stream-ordered memory pool (`cuDeviceGetDefaultMemPool`, `cuMemPoolSetAttribute(RELEASE_THRESHOLD = ^uint64(0))`, `cuMemAllocAsync`, `cuMemFreeAsync`, `cuMemPoolTrimTo(0)` on `Backend.Finalize()`), with graceful fallback to `cuMemAlloc_v2`/`cuMemFree_v2` on drivers/devices without `MemoryPoolsSupported`.
* **Decision:** Option 2. CUDA's stream-ordered allocator natively tracks stream ordering across async allocations and frees with zero host synchronization, zero Go fragmentation/lock complexity, and immediate VRAM reclamation via `cuMemPoolTrimTo(0)` on finalize. Combined with atomic reference counting (`refs atomic.Int32`) on `bufferStorage` for zero-copy view ops (`Reshape`, `Bitcast`, `Identity`, barriers, `DynamicReshape`, shared `ConstantFromBuffer`) and in-context alloc/free helpers (`freeTempsInContext`), this cut `qwen3.5-4b` inference time 3.1× (`14.2s → 4.6s`), `qwen3.5-4b` weight load 3.9× (`8.1s → 2.1s`), and `gemma4-e4b` inference time 2.85× (`22.2s → 7.8s`, RSS `15.0 GiB → 9.8 GiB`).

### D18 (Milestone 7b-2): GGML Dequant+cuBLAS Prefill Split, Zero-`AddCleanup` Execution Intermediates, Sub-Offset Views & Deferring CUDA Graphs
* **Question:** `nsys` profiling on `qwen3.5-4b` and `bge-base-en-v1.5-gguf` revealed four distinct optimization opportunities: (a) GGML `FusedQuantizedDense` re-read weights `M` times on prefill/batch workloads, (b) `DynamicShape`/`DynamicDimensionSize` issued 600+ synchronous H2D copies, (c) 87,000 short-lived execution intermediates per 32 tokens registered `runtime.AddCleanup` and locked `bufferTracker`, and (d) ~100k tiny element-wise/strided launches incurred ~200 ms of driver `cuLaunchKernel` CPU overhead in `qwen3.5-4b` decode. Should we also implement CUDA Graph capture/replay now?
* **Decision:**
  * Implemented the general, zero-complexity wins immediately:
    1. **GGML `M >= 16` dequant + cuBLAS Tensor Core GEMM** (`quant_dequant_ggml_to_float` + `execCuBLASGemmInContext` + `fused_bias_act`), freeing the single-layer `[N, K]` temp via stream-ordered async pool (cut `bge-base-en-v1.5-gguf` from `219.8ms → 50.6ms`, 5.6× faster than baseline; all 13 `minilm-l6-v2-gguf` variants run in `26–29ms` each).
    2. **Sync-free `write_i64_inline`** kernel for `DynamicShape` / `DynamicDimensionSize`.
    3. **Untracked execution intermediates (`newExecBufferOnStreamInContextLocked`)** promoted via `promoteToTrackedLocked()` only for outputs escaping `Execute()`, plus sub-offset zero-copy `Buffer.byteOffset` views for contiguous `Slice`, `Transpose`, and `BroadcastInDim`.
    4. **Lock-free `sync.Map` PTX cache**, warp-shuffle trailing-axis reductions, 256-thread block-parallel `ArgMinMax`, and 32-bit index div/mod fast paths.
  * **Deferred CUDA Graph capture/replay to future work:** In GoMLX's functional KV-cache execution model, every autoregressive decode step produces fresh output buffers for KV-cache and DeltaNet state whose `CUdeviceptr` addresses change on the next step (and dynamic shapes can change across prompts). Replaying a captured `CUgraphExec` safely therefore requires either fixed staging slots + D2D copies or per-node `cuGraphExecKernelNodeSetParams` address patching across hundreds of cuBLAS + custom kernel nodes. Without CUDA Graphs, `"cuda"` already achieves `~73 tok/s` steady decode on `qwen3.5-4b`, `554ms` on 12B `kalm-gemma3-12b`, and `23.8ms–50.6ms` on FP32/GGUF embedders while remaining completely simple and dynamic-shape native. CUDA Graph capture can be layered cleanly on top in a future pass (for example when `donate[i] == true` stabilizes KV-cache addresses in-place).

### D19 (Post-M7 Batch/Prefill Optimization): DCE, Tensor Core TF32/BF16 GEMM, Hybrid Batched-GEMM SDPA & Host-Only `DynamicDimensionSize`
* **Question:** Why did the MS MARCO GGUF `Q4_0` embedding benchmark (`bge-base-en-v1.5.Q4_0.gguf`, `bucket=4192`) initially run at `1.3K–1.4K passages/s` (vs `llama.cpp`'s `~4K passages/s`), and why was `-dynamic=true` slower than `-dynamic=false`?
* **Root Causes Found (via new `GOMLX_OP_PROFILE` CUDA event profiler in `profile.go`):**
  1. **Missing Dead-Code Elimination (~20% wasted GPU time):** GoMLX's `FusedOpCaller` emits both `FusedScaledDotProductAttention` and its decomposed attention subgraph (for VJP) into the same function. Without DCE at `Compile()`, both ran on every layer during inference.
  2. **FP32 SIMT instead of Tensor Cores in `FusedQuantizedDense` (`205.5µs` avg, 49% of GPU time):** `DotGeneral`/`FusedQuantizedDense` used `CUBLAS_COMPUTE_32F` (FP32 SIMT) instead of TF32/BF16 Tensor Cores on Ampere+ (`cc >= 80`).
  3. **Uncoalesced 1-query-per-block SDPA (`690.1µs` avg, 27% of GPU time):** `fused_sdpa_f32` read `K` with uncoalesced `head_dim` strides and processed 1 query row per block without Tensor Cores.
  4. **Mid-graph `MemcpyDtoH + StreamSynchronize` stalls in `-dynamic=true` (~21% wasted GPU time):** `DynamicDimensionSize` wrote a host-known `int64` to GPU VRAM and `DynamicReshape` immediately synchronized the stream to read that same `int64` back to the host (124+ stalls/batch).
* **Decision:**
  * Added compile-time backward-reachability DCE (`compiledFunc.live`) pruning unreachable ops and dead constant uploads.
  * Added `tf32` config option (default `true`, opt-out `cuda:notf32` / `cuda:tf32=false`, matching `xla:cuda`): uses `CUBLAS_COMPUTE_32F_FAST_TF32` for FP32 GEMMs on `cc >= 80`, and dequantizes low-bit (`<= 6-bit`) GGML weights directly to `BFloat16` for `M >= 32` with `DataR16BF × DataR16BF → DataR32F` Tensor Core cuBLAS GEMMs (keeping `Q8_0`/`Q8_K` at TF32/FP32).
  * Added hybrid batched-GEMM SDPA (`cuBLAS Q@K^T` → single-pass register-resident warp-shuffle `fused_sdpa_mask_softmax` → `cuBLAS P@V`) for `seqLen > 1 && numHeads == numKVHeads` when the score matrix fits in 64 MiB (`690.1µs → 98.5µs`, **7.0× faster**), and upgraded the FlashAttention fallback `sdpa_impl` to warp-collaborative 32-lane coalesced `Q·K` dot products.
  * Added host-cached scalar integer tracking on `Buffer` (`hasHostScalarInt`/`hostScalarInt`) + compile-time `hostOnly` analysis for `DynamicDimensionSize`, eliminating all 124+ mid-graph D2H stalls per batch (`DynamicReshape` `33.66ms → 1.29ms`).
* **Measured Result (RTX 5090, `bge-base-en-v1.5.Q4_0.gguf`, `bucket=4192`, `limit=1000`, `num_embedders=2`):**
  * GPU time per batch: `30.33 ms → 8.60 ms` (`-dynamic=false`) / `8.75 ms` (`-dynamic=true`), **3.5× GPU speedup**.
  * End-to-end throughput: `1.3K–1.4K passages/s` → **`5.5K passages/s`** (`525.7K tok/s`, **~4.1× faster**, surpassing `llama.cpp`'s `~4K passages/s` by +37%), with `-dynamic=true` now matching/beating `-dynamic=false` (`5.5K` vs `5.4K passages/s`, lower RSS, zero per-shape recompilation) and mean cosine distance `8.66e-05` (`cos = 0.99991`) vs `"go"` backend.








