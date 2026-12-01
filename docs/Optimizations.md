# CUDA Backend Optimizations Log

This document records the performance optimizations implemented (and attempted) for `github.com/gomlx/compute-cuda` (`"cuda"` backend), the profiling methodology that guided them, what worked, what didn't (or had trade-offs), and prioritized ideas for future work.

All measurements below were collected on **NVIDIA GeForce RTX 5090 (`sm_120`, 31.4 GiB, 170 SMs, CUDA 13.4)** running `CGO_ENABLED=0` Pure-Go binaries with embedded `compute_75` PTX kernels.

---

## 1. Summary of End-to-End Gains

### Real-Model Suite (`go-huggingface/modeltests` — internal `"cuda"` progress only)

> **Note:** `go-huggingface/modeltests` is a correctness/parity suite with **no warmup**. It is useful for tracking internal `"cuda"` before/after regressions (since `"cuda"` has negligible compilation overhead), but should **not** be used to benchmark JIT-compiling backends like `xla:cuda` whose un-warmed times are dominated by one-time compilation.

| Model | Variant | Initial Baseline (M7a) | Current (`cuda`) | Speedup vs Baseline |
|---|---|---:|---:|---:|
| `baai-bge-small-en-v1.5` | FP32 | `183.8 ms` | **`117.3 ms`** | 1.6× |
| `bge-base-en-v1.5-gguf` | `Q4_0` | `285.0 ms` | **`50.6–76.9 ms`** | 3.7–5.6× |
| `minilm-l6-v2-gguf` (13 quants) | `Q2_K`..`Q8_0` | — | **`27–31 ms`** each | — |
| `qwen3.5-4b` (32-tok decode) | BF16 | `14.2 s` | **`3.4 s`** (~93 tok/s) | **4.2×** |
| `gemma4-e4b` (32-tok decode) | BF16 | `22.2 s` | **`3.3 s`** (~88–97 tok/s) | **6.7×** |
| `kalm-gemma3-12b` | BF16 | `1.7 s` | **`554 ms`** | **3.1×** |

### MS MARCO GGUF Batch Embedding Benchmark (Warmed-Up Steady-State)

Command:
```bash
GOEXPERIMENT=simd GOMLX_BACKEND=cuda go run github.com/gomlx/go-huggingface/examples/msmarco/benchmark_embed/ \
  -bucket=4192 -model ChristianAzinn/bge-base-en-v1.5-gguf -limit 1000 \
  -num_embedders=2 -warmup -dynamic=true -gguf_file=bge-base-en-v1.5.Q4_0.gguf
```

| Backend / Stage | Mode | Warmup | GPU ms/batch | Steady-State Passages/s | Steady-State Tokens/s | Max RSS |
|---|---|---:|---:|---:|---:|---:|
| `cuda` initial (`M7b-2` baseline) | `-dynamic=false` | `~0.4 s` | `30.33 ms` | `~1.3K–1.4K` (`7.4 s`) | — | — |
| `llama.cpp` (`yzma_embedder`, reference) | CUDA | — | — | `~4.0K` | — | — |
| `xla:cuda` (warmed-up, 11 shapes) | `-dynamic=false` | `34.9 s` | — | `4.8K` (`2.1 s`) | `458.6K` (`368.3K` non-pad) | `2.5 GiB` |
| `cuda` after DCE + TF32/BF16 + Hybrid SDPA | `-dynamic=false` | `0.38 s` | `8.60 ms` | **`5.4K`** (`1.8 s`) | `524.9K` (`421.6K` non-pad) | `793.8 MiB` |
| `cuda` before host-cached dynamic dims | `-dynamic=true` | `0.42 s` | `11.22 ms` | `3.9K` (`2.5 s`) | `379.3K` (`304.6K` non-pad) | `769.9 MiB` |
| **`cuda` current (with host-cached dyn dims)** | **`-dynamic=true`** | **`0.40 s`** | **`8.75 ms`** | **`5.5K`** (`1.8 s`) | **`525.7K`** (`422.2K` non-pad) | **`768.6 MiB`** |

Accuracy vs `"go"` reference (`-test_backend=go`, `Q4_0`): mean element-wise abs diff `3.77e-04`, mean cosine distance `8.66e-05` (`cos = 0.99991`, max cosine distance `1.76e-04`). On this warmed-up GGUF `Q4_0` workload, `"cuda"` runs **15% faster steady-state than `xla:cuda`** (which decomposes GGML unpacking into generic XLA ops), with **87× faster warmup** and **3.3× lower RSS**.

---

## 2. What Worked

### Pass 1 (Milestone 7b-1): Memory Allocation, Stream Syncs & Zero-Copy Views

1. **CUDA 11.2+ Stream-Ordered Memory Pool (`internal/driver/memory.go`, `backend.go`, `buffer.go`):**
   - **Problem:** Raw `cuMemAlloc_v2` / `cuMemFree_v2` implicitly synchronized the entire GPU context on every allocation/free, causing massive inter-op pipeline bubbles.
   - **Fix:** Bound `cuDeviceGetDefaultMemPool`, `cuMemPoolSetAttribute` (`ReleaseThreshold = ^uint64(0)`), `cuMemAllocAsync`, `cuMemFreeAsync`, and `cuMemPoolTrimTo(0)` on `Backend.Finalize()`.
   - **Impact:** Eliminated driver-level allocation stalls across all ops; combined with items 2–3 below, accelerated `qwen3.5-4b` **3.1×** (`14.2 s → 4.6 s`) and `gemma4-e4b` **2.85×** (`22.2 s → 7.8 s`, RSS `15.0 GiB → 9.8 GiB`).

2. **Atomic Ref-Counted Zero-Copy Views (`buffer.go`, `executable.go`):**
   - **Problem:** `Reshape`, `Bitcast`, `Identity`, barriers, `DynamicReshape`, and shared `ConstantFromBuffer` previously allocated new buffers and ran `cuMemcpyDtoDAsync`.
   - **Fix:** Added `bufferStorage.refs` (`atomic.Int32`) and `Buffer.byteOffset` so view ops return zero-copy aliases (`aliasWithShapeOffsetLocked`), while guarding in-place reuse with `isUniquelyOwnedLocked()` (`refs == 1 && byteOffset == 0`). Extended in Pass 2 to contiguous `Transpose` (`isIdentityPermIgnoringOnes`), element-preserving `BroadcastInDim`/`DynamicBroadcastInDim`, and contiguous sub-block `Slice` views.

3. **Eliminating Nested `WithContext` & Mid-Graph Temp-Free Syncs (`executable.go`):**
   - **Problem:** Freeing temporary scratch buffers called `StreamSynchronize` before `cuMemFree` and repeatedly acquired/released `devCtx.WithContext` (`runtime.LockOSThread`).
   - **Fix:** Kept the entire `Execute()` loop inside a single `WithContext` scope and freed all temps asynchronously on `computeStream` via `freeTempsInContext`.

---

### Pass 2 (Milestone 7b-2): Go Runtime Overhead & Hot Kernels

4. **Zero-`AddCleanup` Execution Intermediates (`buffer.go`):**
   - **Problem:** A 32-token LLM decode allocated ~87,000 short-lived intermediate buffers, registering `runtime.AddCleanup` and locking/unlocking `bufferTracker` 174,000 times even though `execFuncInContext` deterministically freed them at `lastUse`.
   - **Fix:** Split allocation into `newExecBufferOnStreamInContextLocked` (untracked, zero cleanup/lock overhead) and `promoteToTrackedLocked()` called only on final buffers escaping `Execute()`.

5. **Lock-Free PTX Cache, Zero-Alloc Dispatch & Stack Arg Arrays (`internal/ptx`, `internal/arena`, `executable.go`):**
   - Replaced mutex + `fmt.Sprintf` PTX lookups with `sync.Map` keyed by a comparable `funcKey` struct (0 allocs on hits).
   - Used per-P lock-free `arena.KernelArgs` (`internal/pool` + `internal/arena`: `13 ns/op`, `0 allocs/op`) and stack-allocated `[8]*Buffer` input arrays in `execFuncInContext`.

6. **Sync-Free Inline GPU Shape Writes (`kernels/gomlx/shape.cu`, `exec_dynamic.go`):**
   - **Problem:** `DynamicShape` and `DynamicDimensionSize` uploaded small `int64` arrays via `MemcpyHtoDAsync` + `StreamSynchronize` (600+ syncs per 32-token decode).
   - **Fix:** Added `write_i64_inline` kernel taking up to 8 `int64` values by value in kernel arguments, executing asynchronously on `computeStream`.

7. **GGML Prefill Dequant + cuBLAS GEMM Split (`kernels/gomlx/quant.cu`, `exec_quant.go`):**
   - **Problem:** On-the-fly register-dequantizing GEMV kernels re-read the quantized weight matrix `M` times (ideal for `M = 1..15` autoregressive decode, terrible for `M = 64..4192` prefill/batching).
   - **Fix:** For `M >= 16`, launched a warp-per-block `quant_dequant_ggml_to_float` kernel into a stream-pooled scratch buffer, ran cuBLAS GEMM + `fused_bias_act`, and immediately freed the scratch buffer asynchronously. Cut `bge-base-en-v1.5-gguf` modeltest inference **5.6×** (`285 ms → 50.6 ms`). For `M < 16` decode, hoisted GGML block headers (`d`, `dmin`, scales) outside inner loops.

8. **Warp-Shuffle Reductions & 32-Bit Index Fast Paths (`kernels/gomlx/reduce.cu`, `common.cuh`):**
   - Added warp-shuffle (`__shfl_down_sync`) contiguous trailing-axis reductions, 256-thread block-parallel `ArgMinMax`, and 32-bit `uint32_t` div/mod fast paths (`idx <= 0xFFFFFFFF`) for strided/broadcast indexing.

---

### Pass 3 (Post-M7): MS MARCO GGUF Batch Embedding Investigation

9. **Built-In Per-Op GPU Event Profiler (`profile.go`, `GOMLX_OP_PROFILE`):**
   - Enabled exact per-op GPU timing under `CGO_ENABLED=0` using `cuEventRecord` / `cuEventElapsedTime` evaluated only after the single end-of-execution `StreamSynchronize`. Immediately exposed the exact hotspots:
     - `FusedQuantizedDense`: `205.5 µs` avg (48.8% of GPU time)
     - `FusedScaledDotProductAttention`: `690.1 µs` avg (27.3%)
     - Unreachable decomposed attention ops: ~20% combined (`DotGeneral`, `Where`, `ReduceMax`, `Exp`, `Div`, `Transpose`, etc.)

10. **Compile-Time Dead-Code Elimination (`builder.go`, `executable.go`):**
    - **Root Cause:** `gomlx/ml/nn/sdpa.go` (`FusedOpCaller` when `hasFusedVJP == false`) emits both `FusedScaledDotProductAttention` and its entire decomposed attention graph into the same `compute.Function`, expecting the backend to prune the unused branch during inference.
    - **Fix:** Added backward-reachability DCE (`compiledFunc.live`) at `Compile()` time, skipping dead nodes during execution and avoiding uploading dead constants (freeing any dead donated `constBuf`).
    - **Impact:** Eliminated **~20% of total GPU time** (~120 ms per 20 batches) with zero complexity.

11. **TF32 & Low-Bit GGML BFloat16 Tensor Core GEMMs (`backend.go`, `exec_dot.go`, `exec_quant.go`):**
    - **Root Cause:** FP32 `DotGeneral` and `FusedQuantizedDense` used `CUBLAS_COMPUTE_32F` (FP32 SIMT cores) rather than Tensor Cores on Ampere+ GPUs (`cc >= 80`).
    - **Fix:**
      - Enabled `CUBLAS_COMPUTE_32F_FAST_TF32` by default on `cc >= 80` for FP32 GEMMs (opt-out via `GOMLX_BACKEND="cuda:notf32"` / `tf32=false`, matching `xla:cuda`).
      - For low-bit GGML formats (`<= 6-bit`, i.e., excluding `Q8_0`/`Q8_K`) when `M >= 32`, `cc >= 80`, `tf32=true`, and FP32 activations: dequantize `W` directly into `BFloat16` (half VRAM bandwidth, same dynamic exponent range as FP32 → zero overflow risk), cast `x` to `BFloat16`, and run cuBLAS `DataR16BF × DataR16BF → DataR32F` (`CUBLAS_COMPUTE_32F`) on full 16-bit Tensor Cores.
    - **Impact:** Cut `FusedQuantizedDense` average GPU time **2.5×** (`205.5 µs → 81.9 µs`).

12. **Hybrid Tensor Core Batched-GEMM SDPA & Coalesced FlashAttention (`kernels/gomlx/fused.cu`, `exec_fused.go`):**
    - **Root Cause:** `fused_sdpa_f32` assigned 1 thread per key position reading `K[tile_start+tid, d]` across `d` — 100% uncoalesced global loads with stride `head_dim` — and processed only 1 query row per block without Tensor Cores (`690.1 µs`/layer).
    - **Fix:**
      - For `seqLen > 1 && numHeads == numKVHeads` when the `[B, H, S, KV]` score matrix fits in 64 MiB: transpose `Q`/`K`/`V` to `BHSD` (if `BSHD`) via coalesced `fused_bshd_bhsd_b<2|4>`, run cuBLAS strided batched GEMM (`Q @ K^T`), apply a single-pass in-place warp-shuffle `fused_sdpa_mask_softmax_<f32|f16|bf16>` (1 warp per row; keeps all `kv_len <= 256` scores in registers with zero shared memory and zero `__syncthreads()`), and run cuBLAS strided batched GEMM (`P @ V`).
      - Upgraded the FlashAttention fallback `sdpa_impl` (used for `seqLen == 1` decode, GQA, `Float64`, or `> 64 MiB` score matrices) to warp-collaborative 32-lane coalesced `Q·K` dot products with `__shfl_down_sync`.
    - **Impact:** Cut `FusedScaledDotProductAttention` **7.0×** (`690.1 µs → 98.5 µs` per layer).

13. **Host-Cached Scalar Ints & Host-Only `DynamicDimensionSize` (`buffer.go`, `builder.go`, `exec_dynamic.go`, `executable.go`):**
    - **Root Cause:** In `-dynamic=true`, `DynamicReshape` called `readScalarIntInContext` (`MemcpyDtoHAsync` + `StreamSynchronize`) on outputs of `DynamicDimensionSize` — stalling the GPU 124+ times per batch to read back integers already known on the CPU (`DynamicReshape` took `33.66 ms` = 15% + `DynamicDimensionSize` `13.07 ms` = 5.8% of GPU time).
    - **Fix:** Cached scalar integer values on `Buffer` (`hasHostScalarInt`, `hostScalarInt`) across `DynamicDimensionSize`, scalar integer `Constant`s, and scalar integer arithmetic/`ConvertDType` (clearing the cache on in-place reuse). Added compile-time `compiledFunc.hostOnly` analysis so `DynamicDimensionSize` nodes consumed exclusively by host-side shape specs skip VRAM allocation and `write_i64_inline` kernel launches completely.
    - **Impact:** Cut `DynamicReshape` **26×** (`33.66 ms → 1.29 ms`) and boosted `-dynamic=true` throughput **+41%** (`3.9K → 5.5K passages/s`), making `-dynamic=true` slightly faster than `-dynamic=false` (`5.4K`) while using less RAM (`768.6 MiB` vs `793.8 MiB`) and compiling only a single graph.

---

## 3. What Didn't Work / Trade-Offs & Pitfalls

1. **Profiling Pure-Go CUDA binaries with `nsys`:**
   - Running `nsys profile` on `benchmark_embed` captured zero CUDA driver trace events because `compute-cuda` loads `libcuda.so.1` dynamically via `purego.Dlopen` rather than linking against `libcuda` / `libcudart`.
   - **Resolution:** Built the native `GOMLX_OP_PROFILE` CUDA event profiler directly into `compute-cuda` (`profile.go`), which works with `CGO_ENABLED=0` and zero external tooling.

2. **CPU `pprof` on `go run` binaries:**
   - Capturing CPU profiles from `go run` failed symbolization because `go run` deletes its temporary compiled binary immediately upon exit, before `go tool pprof` reads it.
   - **Resolution:** Always `go build` an explicit binary before running `pprof`.

3. **Increasing `-num_embedders` from `2` to `4` slightly reduced throughput (`5.5K → 5.2K passages/s`):**
   - All goroutines currently share a single `DeviceContext.computeStream` and serialize on `cublasMu`. Adding 4 concurrent embedders increased mutex contention and host-thread switching without overlapping GPU execution (the GPU is already near-saturated at `num_embedders=2` with 1 thread feeding the stream while the other tokenizes/prepares batches).

4. **Leaving `Q8_0`/`Q8_K` out of BF16 GGML dequantization:**
   - BFloat16 has only 7 mantissa bits (effectively 8-bit signed precision), which would slightly degrade 8-bit quantized weights (`Q8_0`/`Q8_K`). Keeping `Q8_0`/`Q8_K` in FP32/TF32 (10 mantissa bits) preserves full 8-bit weight fidelity while still using TF32 Tensor Cores.

5. **BF16 Accumulation Order Variance on Deep 42-Layer Models (`gemma4-e4b`):**
   - Switching `sdpa_impl`'s `Q·K` dot product from sequential `0..head_dim` summation to 32-lane coalesced warp-shuffle reduction changed 1 BF16 ULP (`0.125`) on one prompt (`gemma4-e4b/prefill_logits/code_fib`: `max_abs = 0.875` vs `0.75` tolerance, while top-1 token matches with margin `15.56` and cosine similarity `0.999355` is actually closer to PyTorch than `xla:cuda`'s `0.998055`). This is normal floating-point non-associativity amplified over 42 BF16 layers.

6. **Deferring CUDA Graph Capture/Replay (`docs/Plan.md` D18):**
   - In GoMLX's functional execution model, every KV-cache / DeltaNet decode step allocates fresh output buffers with new `CUdeviceptr` addresses, and dynamic shapes vary across calls. Replaying a captured `CUgraphExec` safely requires either fixed staging slots + D2D copies or patching hundreds of kernel/cuBLAS node parameters per step. Given `qwen3.5-4b` already runs at `~73 tok/s` without CUDA Graphs, we deferred capture/replay until buffer donation (`donate[i] == true`) stabilizes KV-cache addresses in-place.

---

## 4. Remaining Bottleneck Profile & Future Ideas to Try

After all optimizations above, `GOMLX_OP_PROFILE` on `bge-base-en-v1.5.Q4_0.gguf` (`bucket=4192`, `8.60–8.75 ms/batch`) shows where GPU time still goes:

| OpType | Calls / 20 runs | Total (ms) | Avg (µs) | Share |
|---|---:|---:|---:|---:|
| `FusedQuantizedDense` | 1440 | `117.92` | `81.9` | **67.4%** |
| `FusedScaledDotProductAttention` | 240 | `24.08` | `100.3` | **13.8%** |
| `FusedLayerNorm` | 500 | `8.46` | `16.9` | **4.8%** |
| `Add` | 520 | `6.89` | `13.2` | **3.9%** |
| `FusedActivation` | 240 | `6.44` | `26.8` | **3.7%** |
| Everything else | — | `~11.3` | — | **6.4%** |

### Prioritized Future Optimization Ideas

1. **Fuse `bias + activation` into `cuBLASLt` Epilogue (High impact on `FusedQuantizedDense` & `FusedDense`):**
   - Currently each `FusedQuantizedDense` launches 4 kernels: `convert_dtype` (`x` F32→BF16) → `quant_dequant_ggml_to_float` (`W` Q4_0→BF16) → `cublasGemmEx` → `fused_bias_act_f32`.
   - Binding `libcublasLt.so` (`cublasLtMatmul` with `CUBLASLT_EPILOGUE_BIAS` / `GELU_BIAS` / `RELU_BIAS`) eliminates the separate `fused_bias_act` global memory read+write pass (~15–20 µs × 72 layers ≈ **1.1–1.4 ms/batch**, ~15% faster on `bge-base`).

2. **Cache / Deduplicate Input Casts (`x` F32→BF16) Across Sibling Projections:**
   - In every Transformer layer, `Q`, `K`, and `V` (or `gate` and `up` in SwiGLU MLPs) all take the **exact same** `x` buffer as input, currently casting `x` from `Float32` to `BFloat16` 2–3× redundantly per layer.
   - A tiny per-step/per-buffer ephemeral BF16 cache inside `execFuncInContext` (freed when `x` hits `lastUse`) or fusing Q/K/V quantized projections eliminates 2/3 of `convert_dtype` launches.

3. **Keep Activations in `BFloat16` Between Layers (or Native Mixed-Precision Graph Execution):**
   - Even with `Q4_0` weights, BERT/BGE currently stores intermediate activations in `Float32` (4 bytes/elem), doubling memory traffic for `Add`, `FusedLayerNorm`, `FusedActivation`, and SDPA compared to `BFloat16`. Running activations in `BFloat16` where supported cuts memory-bandwidth-bound ops nearly in half.

4. **Direct `DP4A` / Tensor Core Quantized GEMM Kernels (Eliminate Weight Materialization):**
   - For `Q4_0`/`Q4_K`/`Q8_0`, `llama.cpp` (`ggml-cuda`) achieves very high throughput without materializing `[N, K]` dequantized weights by quantizing `x` on the fly to `Q8_1` and using `dp4a` (`__dp4a`) / `mma.sync` INT8/FP16 instructions (`mmq` / `mmvq` kernels).
   - Porting or writing clean `mmq`-style shared-memory tiled kernels (especially for `M = 1..32` decode and medium batches, and for large models where VRAM is tight) would reduce peak scratch VRAM and further speed up `FusedQuantizedDense` (67% of current GPU time).

5. **Fused Residual-Add + LayerNorm / RMSNorm & Pattern Fusion Pass:**
   - `FusedLayerNorm` (`4.8%`) + `Add` (`3.9%`) + `FusedActivation` (`3.7%`) account for `12.4%` of GPU time and are purely memory-bandwidth-bound.
   - A lightweight compile-time peephole fusion pass in `builder.go` fusing `Add → FusedLayerNorm`, `FusedDense/FusedQuantizedDense → FusedActivation` (when activation wasn't already fused into the op), or chained element-wise ops (`Sub → Mul → Add`) would halve global VRAM round-trips for those ops.

6. **FlashAttention-2 Warp-Tiled Tensor Core Kernel (for GQA & Long Sequences):**
   - The hybrid cuBLAS SDPA path handles MHA (`numHeads == numKVHeads`) when scores fit in 64 MiB (`S <= ~512` at large batch sizes), while GQA (Qwen, Gemma, Llama 3) and long contexts (`S >= 2048`) fall back to `sdpa_impl` (SIMT).
   - Expanding the hybrid path to support GQA (strided batched GEMM over KV head groups, or repeating K/V pointers without copying) and/or implementing a FlashAttention-2 warp-tiled `mma.sync` kernel would accelerate both prefill on GQA LLMs and long-context attention.

7. **Per-Goroutine CUDA Streams for Concurrent `Execute()`:**
   - Currently all concurrent `Execute()` calls contend on a single `computeStream` and `cublasMu`.
   - Pooling `(CUstream, cublasHandle_t)` pairs per concurrent execution would allow independent smaller batches (e.g., `-num_embedders=4` or multi-tenant serving) to overlap kernel launches and H2D/D2H transfers across SMs.

8. **Pinned Host Staging Buffers for H2D/D2H Transfers:**
   - `BufferFromFlatData` and `ToFlatData` currently pass pageable Go slices directly to `cuMemcpyHtoDAsync`/`cuMemcpyDtoHAsync` and synchronize `copyStream`. Using a small pool of pinned host buffers (`cuMemHostAlloc`, already bound in `internal/driver/memory.go`) increases PCIe DMA bandwidth for larger inputs/outputs (e.g., vision models or large embedding batches).

9. **CUDA Graph Capture/Replay for Static-Address Decode Steps:**
   - When all mutable KV-cache inputs are donated in-place (`donate[i] == true`) and shapes match the previous step, a captured `CUgraphExec` can replay the entire ~1,500-kernel decode graph in a single driver call, cutting CPU launch overhead during autoregressive LLM generation (`qwen3.5-4b`, `gemma4-e4b`).

10. **GPU-Native `NonZero` and Radix/Bitonic `Sort`:**
    - `NonZero` and `Sort` currently synchronize to host for compaction/sorting. If future models (e.g., detection, sparse MoE routing with dynamic token dispatch) make them hot, replacing them with GPU prefix-sum compaction and cub-style radix sort removes those host syncs.

---

## 5. Gemma-4 E2B BF16 Transformer Optimizations (`309 → 535 passages/s`)

Benchmark workload on RTX 5090 (`sm_120`):
```bash
GOEXPERIMENT=simd GOMLX_BACKEND=cuda go run github.com/gomlx/go-huggingface/examples/msmarco/benchmark_embed/ \
  -bucket=4192 -model google/gemma-4-E2B-it -limit 1000 -num_embedders=2 -warmup -dynamic=false
```

### Progression Summary

| Stage | Throughput (passages/s) | Total (10K passages) | Warmup | Key Change |
|---|---:|---:|---:|---|
| Initial (`cuda`, pre-RMSNorm) | `309` | `~32.4s` | `~2.5s` | Decomposed RMSNorm, scalar GQA SDPA, unfused GeGLU, scalar elementwise/strided ops |
| + Fused `RMSNorm` (`FusedLayerNormConfig`) | `368` | `27.1s` | `2.5s` | Eliminated decomposed RMSNorm subgraphs (`-20.6 ms/batch`) |
| + GQA cuBLAS SDPA + Vec LayerNorm + GeGLU Fusion + Vec Binary + Const Hoisting | `493` | `20.3s` | `2.3s` | 8:1 GQA Tensor Core SDPA (`307→71µs`), warp/block vec LayerNorm (`30→16µs`), `fused_act_mul`, vec binary/scalar |
| + Switch Hoisting + `tanh.approx.f32` + Vec `strided_copy_b16` + 1 MiB Hoist Cap + In-Place LayerNorm | `513` *(steady `525`)* | `19.5s` | `2.3s` | 128-bit `Slice`/`Broadcast`/`Concat` (`2.4–3.1×`), 100% static RoPE/mask hoisting, `FusedDense` at 81.8% of GPU time |
| + Residual-Add LayerNorm/RMSNorm Fusion + `FusedRoPE` (`-dynamic=false`) | **`535`** *(steady `545`)* | **`18.7s`** | **`2.2s`** | Eliminated all 105 residual `Add`s and ~450 decomposed RoPE kernels/batch (`FusedRoPE` `9.4µs` avg; `FusedDense` now **85.2%** of GPU time) |
| + Residual-Add LayerNorm/RMSNorm Fusion + `FusedRoPE` (`-dynamic=true`) | **`505`** *(steady `515`)* | **`19.8s`** | **`2.3s`** | Single dynamic graph for all 11 shapes |
| Reference: `xla:cuda` (`-dynamic=false`) | `559` | `17.9s` | `~90s` | Warmed-up XLA JIT (`cuda` reaches **95.7%** of XLA steady-state, **5.1× faster** end-to-end incl. warmup) |

*(Side effect on LLM decode in `go-huggingface/modeltests`: `gemma4-e4b` inference dropped `22.2s → 7.1s → 3.7s → 3.3s` at up to `97.0 tok/s` with improved BF16 precision from FP32 `cos`/`sin` tables, and `qwen3.5-4b` dropped `14.2s → 4.2s → 3.4s` with `288/288` exact token match.)*

### Final `GOMLX_OP_PROFILE` on `google/gemma-4-E2B-it` (`bucket=4192`, 17 runs, `90.54 ms/run` profiled, `-num_embedders=1`)

| OpType | Calls / 17 runs | Total (ms) | Avg (µs) | Share |
|---|---:|---:|---:|---:|
| `FusedDense` | 4692 | `1312.06` | `279.6` | **85.2%** |
| `Mul` *(incl. fused GeGLU)* | 1853 | `83.88` | `45.3` | **5.4%** |
| `FusedLayerNorm` *(incl. fused residual-add)* | 4114 | `69.36` | `16.9` | **4.5%** |
| `FusedScaledDotProductAttention` | 595 | `42.54` | `71.5` | **2.8%** |
| `FusedRoPE` | 850 | `7.98` | `9.4` | **0.5%** |
| `Gather` | 51 | `7.53` | `147.6` | **0.5%** |
| Everything else (`LogicalAnd`, `Reshape`, `Slice`, `LessThan`, …) | — | `15.86` | — | **1.0%** |

*Note: `Add`, `BroadcastInDim`, `FusedActivation`, `Iota`, `Cos`, `Sin`, `Pow`, `Div`, `GreaterOrEqual`, and `Pad` all dropped to **0 calls** per batch; `Concatenate` and `Sub` dropped to **1 call** per batch.*

### Follow-Up 1: Priority-Ordered `graphPass` Registry & Residual-Add + LayerNorm/RMSNorm Fusion

Introduced a priority-ordered compile-time IR pass registry (`registerGraphPass` / `runGraphPasses` in `compile_opt.go`, modeled after `gobackend/optimization.go`):

1. **`ScalarBroadcastFold` (priority 100):** Bypasses size-1 `BroadcastInDim` nodes feeding standard float binary ops so `binary_scalar_vec_*` executes directly without materializing the broadcasted tensor.
2. **`FuseActMul` (priority 90):** Fuses single-consumer `Mul(FusedActivation(gate, act), up)` into `fused_act_mul_vec_*`.
3. **`FuseLayerNormResidual` (priority 80):**
   - **Pre-norm (`residualMode=1`):** Fuses single-consumer equal-shaped `Add(a, b)` → `FusedLayerNorm` (BERT/BGE, both LayerNorm and RMSNorm).
   - **Post-norm (`residualMode=2`):** Fuses single-consumer `FusedLayerNorm(x)` → `Add(residual, ln)` (Gemma-2/3/4 post-attention, post-FFN, and PLE blocks).
   - Eliminates all **105 residual `Add` launches/batch** on `google/gemma-4-E2B-it` (`Add`: `2652 → 850` calls / 17 runs, `25.44 → 5.12 ms`; combined `Add + FusedLayerNorm` `91.33 → 77.13 ms`, **`-0.84 ms/run`**).

### Follow-Up 2: `FusedRoPE` (`OpTypeFusedRoPE` + `FusedRoPEConfig`)

Added a first-class `FusedRoPE(x, cos, sin, FusedRoPEConfig)` backend operation across `compute`, `compute-cuda`, and `gomlx`:
- **128-Bit Vectorized & General CUDA Kernels (`exec_rope.go`, `kernels/gomlx/fused.cu`, `internal/ptx/fused_specs.go`):**
  - `fused_rope_vec4_f32` (4 pairs/thread via `float4`) and `fused_rope_vec8_{f16,bf16}` (8 pairs/thread via `uint4`) for full split-half RoPE (Llama, Gemma, Qwen, Mistral, Phi), with host-side outer-axis collapsing + leading broadcast stripping and in-place input reuse.
  - General fallback kernels (`fused_rope_{f32,f64,f16,bf16}`) supporting interleaved pairing, `DimStart` + partial RoPE pass-through (Qwen3.5), `Inverse` (single-kernel autodiff VJP), dynamic shapes, and `Float32` `cos`/`sin` tables for `Float16`/`BFloat16` activations (eliminating BF16 angle quantization and 2 `ConvertDType` ops).
- **Microbenchmark (`backendtest.BenchmarkRoPE`):**

| Shape / DType | `cuda` Decomposed | `cuda` Fused | `cuda` Speedup | `go` Decomposed | `go` Fused | `go` Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `BSHD 16×64×8×128 F32` | `33.8 µs` | **`9.50 µs`** | **3.56×** | `1.03 ms` | **`266 µs`** | **3.88×** |
| `BSHD 64×64×8×256 BF16` | `54.6 µs` | **`14.3 µs`** | **3.81×** | `8.23 ms` | **`1.31 ms`** | **6.27×** |
| `BHSD 16×8×64×128 F32` | `33.2 µs` | **`9.87 µs`** | **3.36×** | `423 µs` | **`223 µs`** | **1.90×** |

- **End-to-End Impact on `google/gemma-4-E2B-it`:** Replaced ~450 decomposed RoPE kernels/batch (`Slice`, `BroadcastInDim`, 4×`Mul`, `Sub`, `Add`, `Concatenate`) with 50 `FusedRoPE` launches averaging **`9.4 µs`** (`7.98 ms` total across 17 runs, `0.5%` of GPU time), reducing total profiled GPU time from `94.55 → 90.54 ms/run` (`-4.01 ms/run` combined with residual-add fusion) and lifting throughput to **`535 passages/s`** (`545` steady, **95.7% of `xla:cuda`**).
