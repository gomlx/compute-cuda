# CUDA Backend Optimizations Log

This document records the performance optimizations implemented (and attempted) for `github.com/gomlx/compute-cuda` (`"cuda"` backend), the profiling methodology that guided them, what worked, what didn't (or had trade-offs), and prioritized ideas for future work.

All measurements below were collected on **NVIDIA GeForce RTX 5090 (`sm_120`, 31.4 GiB, 170 SMs, CUDA 13.4)** running `CGO_ENABLED=0` Pure-Go binaries with embedded `compute_75` PTX kernels.

---

## 1. Summary of End-to-End Gains

### Real-Model Suite (`go-huggingface/modeltests -warmup` — `cuda` vs `cuda:nograph` vs `xla:cuda` Target Goals)

With `-warmup=2` in `go-huggingface/modeltests`, each test runs untimed warmup passes before timing steady-state inference, giving a clean side-by-side comparison of `cuda` (CUDA Graphs enabled by default), `cuda:nograph` (eager dispatch), and `xla:cuda` (our steady-state target goal):

```bash
go test -v -count=1 ./modeltests -modeltests -warmup=2 -backends="cuda;cuda:nograph" \
  -run "TestModels/(baai-bge-small-en-v1\.5|bge-base-en-v1\.5-gguf|minilm-l6-v2-gguf|gemma4-e4b|qwen3\.5-4b)"
```

| Model | Variant | `cuda:nograph` Infer | `cuda` (Graphs) Infer | Graph Speedup | `xla:cuda` Infer *(Target)* | `cuda` vs `xla:cuda` | Parity (`cuda` / `xla:cuda`) |
|---|---|---:|---:|---:|---:|---:|---|
| `baai-bge-small-en-v1.5` | FP32 | `11.1 ms` | **`7.3 ms`** | **1.52×** | `5.7 ms` | `1.28×` | `cos=1.00000` / `cos=1.00000` |
| `bge-base-en-v1.5-gguf` | `Q4_0` | `15.3 ms` | **`12.9 ms`** | **1.19×** | `11.4 ms` | **`1.13×`** | `cos=0.99990` / `cos=0.99984` |
| `minilm-l6-v2-gguf` | `Q4_0` | `6.9 ms` | **`4.5 ms`** | **1.53×** | `4.2 ms` | **`1.07×`** | `cos=0.99981` / `cos=0.99969` |
| `minilm-l6-v2-gguf` | `Q4_K_M` | `7.5 ms` | **`5.9 ms`** | **1.27×** | `4.5 ms` | `1.31×` | `cos=0.99967` / `cos=0.99968` |
| `minilm-l6-v2-gguf` | `Q6_K` | `6.5 ms` | **`4.8 ms`** | **1.35×** | `4.4 ms` | **`1.09×`** | `cos=0.99966` / `cos=0.99962` |
| `minilm-l6-v2-gguf` | `Q8_0` | `6.6 ms` | **`4.6 ms`** | **1.43×** | `4.4 ms` | **`1.05×`** | `cos=0.99975` / `cos=0.99971` |
| `minilm-l6-v2-gguf` | `F16` | `9.4 ms` | **`4.3 ms`** | **2.19×** | `3.8 ms` | **`1.13×`** | `cos=1.00000` / `cos=1.00000` |
| `gemma4-e4b` (32-tok decode) | BF16 | `2.9 s` *(97.6 tok/s)* | **`2.8 s`** *(101.7 tok/s)* | **1.04×** | `2.4 s` | **`1.17×`** | `tf=273/274` / `tf=271/274` |
| `qwen3.5-4b` (32-tok decode) | BF16 | `2.8 s` *(107.2 tok/s)* | **`2.8 s`** *(108.2 tok/s)* | `1.01×` | `2.2 s` | `1.27×` | `tf=288/288` / `tf=287/288` |

*Warmup comparison (`cuda` vs `xla:cuda`): `baai-bge-small-en-v1.5` `145 ms` vs `26.9 s` (**185× faster**), `minilm-l6-v2-gguf` `32–44 ms` vs `3.9–4.8 s` (**110× faster**), `gemma4-e4b` `1.0 s` vs `53.9 s` (**54× faster**), `qwen3.5-4b` `1.6 s` vs `1m04s` (**40× faster**). Earlier M7a un-warmed `cuda` baselines: `qwen3.5-4b` `14.2 s → 2.8 s` (**5.1×**), `gemma4-e4b` `22.2 s → 2.8 s` (**7.9×**).*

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
| `cuda` after DCE + TF32/BF16 + Hybrid SDPA | `-dynamic=false` | `0.38 s` | `8.60 ms` | `5.4K` (`1.8 s`) | `524.9K` (`421.6K` non-pad) | `793.8 MiB` |
| `cuda` before host-cached dynamic dims | `-dynamic=true` | `0.42 s` | `11.22 ms` | `3.9K` (`2.5 s`) | `379.3K` (`304.6K` non-pad) | `769.9 MiB` |
| `cuda` after host-cached dyn dims | `-dynamic=true` | `0.40 s` | `8.75 ms` | `5.5K` (`1.8 s`) | `525.7K` (`422.2K` non-pad) | `768.6 MiB` |
| **`cuda` current (+ cuBLASLt + BF16 dedup + dyn resid-LN + `streams=2`)** | **`-dynamic=true`** | **`0.38 s`** | **`~6.8 ms`** | **`6.7K`** (`1.5 s`) | **`642.1K`** (`515.7K` non-pad) | **`768.5 MiB`** |

Accuracy vs `"go"` reference (`-test_backend=go`, `Q4_0`): mean element-wise abs diff `3.77e-04`, mean cosine distance `8.66e-05` (`cos = 0.99991`, max cosine distance `1.76e-04`). On this warmed-up GGUF `Q4_0` workload, `"cuda"` runs **40% faster steady-state than `xla:cuda`** (and **68% faster than `llama.cpp`**), with **91× faster warmup** and **3.3× lower RSS**.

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

3. **Why Default `streams=2` Beats Both `streams=1` and `streams=4`:**
   - With `streams=1`, concurrent embedders serialize on the lane lock (`535 passages/s` on Gemma-4 E2B). With `streams=2` (the default bounded FIFO pool), one stream executes while the second overlaps host dispatch, H2D/D2H copies, and tail SMs (`570 passages/s`, **+6.5%** on Gemma-4 E2B; `6.7K passages/s` on BGE-Base for both `-num_embedders=2` and `-num_embedders=4`).
   - Pushing concurrency further to `streams=4` with `-num_embedders=4` regresses BGE-Base throughput (`6.7K → 6.0K passages/s`) and raises RSS (`767.6 → 789.1 MiB`) because 4 simultaneous large batches thrash L2 cache and oversubscribe SMs. Capping concurrent GPU executions via a bounded FIFO channel of 2 lanes avoids thrashing without fragile GPU-utilization polling.

4. **Dynamic-Shape `AxisNames` Pitfall in Peephole Passes:**
   - Static dimensions in `shapes.MakeDynamic(dt, []int{DynamicDim, K}, []string{"B", ""})` always have `AxisNames[i] == ""`. An earlier `shapesGuaranteedEqual` helper rejected any dynamic shape with any empty `AxisNames` entry — silently disabling `FuseActMul`, `FuseSiblingDense` (gated MLPs), and `FuseLayerNormResidual` in `-dynamic=true` mode (`496` vs `568 passages/s` on Gemma-4 E2B!).
   - Replacing it with `shapesMatchForBinaryFusion` (plus runtime shape-equality guards in `exec_fused.go`) immediately restored all three passes in dynamic graphs (`+14.5%` on `-dynamic=true` Gemma-4 E2B, bringing it to parity with `-dynamic=false`).

5. **Leaving `Q8_0`/`Q8_K` out of BF16 GGML dequantization:**
   - BFloat16 has only 7 mantissa bits (effectively 8-bit signed precision), which would slightly degrade 8-bit quantized weights (`Q8_0`/`Q8_K`). Keeping `Q8_0`/`Q8_K` in FP32/TF32 (10 mantissa bits) preserves full 8-bit weight fidelity while still using TF32 Tensor Cores.

6. **BF16 Accumulation Order Variance on Deep 42-Layer Models (`gemma4-e4b`):**
   - Switching `sdpa_impl`'s `Q·K` dot product from sequential `0..head_dim` summation to 32-lane coalesced warp-shuffle reduction changed 1 BF16 ULP (`0.125`) on one prompt (`gemma4-e4b/prefill_logits/code_fib`: `max_abs = 0.875` vs `0.75` tolerance, while top-1 token matches with margin `15.56` and cosine similarity `0.999355` is actually closer to PyTorch than `xla:cuda`'s `0.998055`). This is normal floating-point non-associativity amplified over 42 BF16 layers.

7. **Three Subtle Pitfalls Caught While Bringing Up CUDA Graphs:**
   - **Shared `ComputeStream()` collision with GC cleanups:** Giving `lane[0]` the same stream as `devCtx.ComputeStream()` caused Go's background `cleanupBufferStorage` (`cuMemFreeAsync(..., ComputeStream())`) to collide with `cuStreamBeginCapture` on `lane[0]`. Giving *every* lane its own dedicated `StreamNonBlocking` stream eliminated the collision completely.
   - **Staging `Parameter` weights & donated KV caches:** In `modeltests`, weights and KV caches are passed as `Parameter`s (`<= 4 MiB` per layer). Naively staging all `<= 4 MiB` inputs copied hundreds of MiB of weights/KV caches per token. Switching to pre-staging only small integer/bool inputs (`<= 64 KiB`), never promoting `donate[i] == true` buffers (keeping KV caches in-place + `cuGraphExecUpdate_v2` on new prompts), and adaptively promoting only changing non-donated float inputs `<= 4 MiB` eliminated all redundant copies.
   - **FIFO vs. lowest-index lane selection:** FIFO channel pooling ping-ponged single-threaded callers across `lane 0` and `lane 1`, doubling captures and arena VRAM. Switching to lowest-index idle lane selection keeps single-threaded callers on `lane 0` (100% cache hit) while preserving full `streams=2` overlap for concurrent embedders.

---

## 4. Remaining Bottleneck Profile & Future Ideas to Try

After all optimizations (including Follow-Up 4 CUDA Graphs), steady-state `GOMLX_OP_PROFILE` on `bge-base-en-v1.5.Q4_0.gguf` (`-dynamic=true`, `bucket=4192`, `~6.8 ms/batch`) shows:
- `FusedQuantizedDense`: **`68.9 µs` avg** (`4.96 ms/batch`, down from `81.9 µs`), with `bias` fused via `cuBLASLt` and sibling `Q/K/V` F32→BF16 casts deduplicated.
- `FusedScaledDotProductAttention`: **`55.8 µs` avg** (`0.67 ms/batch`).
- `FusedLayerNorm` *(with all 25 residual `Add`s fused)*: **`17.2 µs` avg** (`0.43 ms/batch`).
- `FusedActivation` *(standalone GELU emitted after `FusedQuantizedDense(act=None)` by BERT/BGE)*: **`19.7 µs` avg** (`0.24 ms/batch`).

### Prioritized Future Optimization Ideas

1. **`M=1` BF16 GEMV & DeltaNet Kernel Optimization (Closing the Remaining 17–27% LLM Decode Gap):**
   - Measuring CUDA Graphs vs `cuda:nograph` on `gemma4-e4b` (`101.7` vs `97.6 tok/s`) and `qwen3.5-4b` (`108.2` vs `107.2 tok/s`) proved that CPU launch overhead is no longer the bottleneck on 4B–8B BF16 decode: the remaining `~1.4–1.6 ms/token` gap vs `xla:cuda` is GPU VRAM bandwidth on `M=1` BF16 GEMVs (`cuBLAS` vs specialized warp-vectorized BF16 GEMV) and unfused elementwise/DeltaNet recurrence chains in `qwen3.5-4b`.

2. **Peephole `FusedDense`/`FusedQuantizedDense(act=None) → FusedActivation(ReLU|GELUApprox)` Fusion Pass:**
   - BERT/BGE models in `go-huggingface` emit `FusedQuantizedDense(act=None)` followed by a separate `FusedActivation(GeluApproximate)` node. Folding that single-consumer `FusedActivation` into the preceding dense op's `Activation` field lets `cuBLASLt` fuse `Bias + GELU` directly in the GEMM epilogue (`~0.24 ms/batch` free on BGE-Base).

3. **Direct `mmq` Shared-Memory Tiled Quantized GEMM Kernels (Large-Batch `M >= 16`):**
   - `DP4A` MMVQ already covers `M < 16` decode without materializing weights; adding `mmq`-style Tensor Core / `dp4a` tiled GEMM kernels for `M >= 16` would eliminate the `[N, K]` BF16 dequantization scratch pass on large quantized models.

4. **Keep Activations in `BFloat16` Between Layers (Native Mixed-Precision Graph Execution):**
   - Even with `Q4_0` weights, BERT/BGE currently stores intermediate activations in `Float32` (4 bytes/elem), doubling memory traffic for `FusedLayerNorm`, `FusedActivation`, and SDPA compared to `BFloat16`.

5. **FlashAttention-2 Warp-Tiled `mma.sync` Kernel (for Long Sequences `S >= 2048`):**
   - The hybrid cuBLAS SDPA path handles both MHA and GQA when scores fit in 64 MiB (`S <= ~512` at large batch sizes), while very long contexts fall back to `sdpa_impl` (SIMT).

6. **Pinned Host Staging Buffers for H2D/D2H Transfers:**
   - Useful for large PCIe transfers (e.g., KV-cache offloading to host during prefill or large vision inputs) using `cuMemHostAlloc` (already bound in `internal/driver/memory.go`).

7. **GPU-Native `NonZero` and Radix/Bitonic `Sort`:**
   - `NonZero` and `Sort` currently synchronize to host for compaction/sorting; replacing them with GPU prefix-sum compaction and radix sort would remove those host syncs if future models make them hot.

---

## 5. Gemma-4 E2B BF16 Transformer Optimizations (`309 → 570 passages/s`)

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
| + Residual-Add LayerNorm/RMSNorm Fusion + `FusedRoPE` (`-dynamic=false`) | `535` *(steady `545`)* | `18.7s` | `2.2s` | Eliminated all 105 residual `Add`s and ~450 decomposed RoPE kernels/batch (`FusedRoPE` `9.4µs` avg) |
| + Residual-Add LayerNorm/RMSNorm Fusion + `FusedRoPE` (`-dynamic=true`) | `505` *(steady `515`)* | `19.8s` | `2.3s` | Single dynamic graph for all 11 shapes |
| Reference: `xla:cuda` (`-dynamic=false`) | `559` | `17.9s` | `~90s` | Warmed-up XLA JIT baseline target |
| **+ `SharedConstants` + Sibling `FusedDense` Fusion + 32 MiB Workspace + `streams=2` (`-dynamic=false`)** | **`570`** *(steady `577–584`)* | **`17.5s`** | **`3.2s`** | **Beats `xla:cuda` (+2% steady-state, 28× faster warmup)**; `100` fewer GEMMs/batch (`-1.43 ms/run` GPU) + 2-lane overlap (`+35 passages/s` vs `streams=1`) |
| **+ Dynamic-Shape Fusion Fix (`-dynamic=true`)** | **`568`** *(steady `572–580`)* | **`17.6s`** | **`3.1s`** | **Single dynamic graph beats `xla:cuda` static too!** (`+12.5%` vs `505`, matches `-dynamic=false`) |

*(Side effect on warmed-up LLM decode in `go-huggingface/modeltests -warmup`: `gemma4-e4b` inference dropped to **`2.9 s`** vs `xla:cuda` `2.4 s`, `tf=273/274`, and `qwen3.5-4b` dropped to **`2.8 s`** vs `xla:cuda` `2.2 s`, `tf=288/288`.)*

### Latest `GOMLX_OP_PROFILE` on `google/gemma-4-E2B-it` (`bucket=4192`, 17 runs, `89.11 ms/run` profiled, `-num_embedders=1`)

| OpType | Calls / 17 runs | Total (ms) | Avg (µs) | Share |
|---|---:|---:|---:|---:|
| `Mul` *(incl. 35 fused GatedMLP double-width GEMMs + `fused_glu_act`)* | 1853 | `732.36` | `395.2` | **48.3%** |
| `FusedDense` *(incl. fused QKV multi-dense; down from 4692 → 2992 calls)* | 2992 | `637.70` | `213.1` | **42.1%** |
| `FusedLayerNorm` *(incl. fused residual-add)* | 4114 | `70.24` | `17.1` | **4.6%** |
| `FusedScaledDotProductAttention` | 595 | `43.76` | `73.6` | **2.9%** |
| `FusedRoPE` | 850 | `8.06` | `9.5` | **0.5%** |
| `Gather` | 51 | `7.58` | `148.7` | **0.5%** |
| Everything else (`LogicalAnd`, `Reshape`, `Slice`, `LessThan`, …) | — | `15.20` | — | **1.0%** |

*Note: `FusedDense` dropped by **100 calls/batch** (`276 → 176`, fusing all 35 `gate+up` MLPs and all `Q+K+V` attention projections); combined `FusedDense + Mul` dropped `1395.94 → 1370.06 ms` (`-1.52 ms/run`), and total profiled GPU time dropped `90.54 → 89.11 ms/run`.*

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

- **End-to-End Impact on `google/gemma-4-E2B-it`:** Replaced ~450 decomposed RoPE kernels/batch (`Slice`, `BroadcastInDim`, 4×`Mul`, `Sub`, `Add`, `Concatenate`) with 50 `FusedRoPE` launches averaging **`9.4 µs`** (`7.98 ms` total across 17 runs, `0.5%` of GPU time), reducing total profiled GPU time from `94.55 → 90.54 ms/run` (`-4.01 ms/run` combined with residual-add fusion) and lifting throughput to `535 passages/s` (`545` steady, 95.7% of `xla:cuda`).

### Follow-Up 3: 32 MiB cuBLAS Workspace, `SharedConstants` + Sibling `FusedDense` Fusion, `cuBLASLt` Epilogues, `DP4A` MMVQ, and Bounded Multi-Stream Lanes

Five coordinated backend optimizations lifted `google/gemma-4-E2B-it` past `xla:cuda` in both static and dynamic modes (**`570 passages/s`** `-dynamic=false`, **`568 passages/s`** `-dynamic=true` vs `xla:cuda`'s `559 passages/s`) and lifted `bge-base-en-v1.5.Q4_0.gguf` from `5.5K → 6.7K passages/s` (**+22%**, **40% faster than `xla:cuda`**):

1. **32 MiB cuBLAS Workspace (`internal/cublas/cublas.go`, `exec_lanes.go`):** Bound `cublasSetWorkspace_v2` and attached a 32 MiB device workspace to each execution lane's cuBLAS handle, unlocking split-K and larger Hopper/Blackwell Tensor Core GEMM tiles.
2. **`SharedConstants` + Compile-Time Sibling `FusedDense` Fusion (`shared_const.go`, `exec_multidense.go`, `compile_opt.go`, `kernels/gomlx/fused.cu`):**
   - Enabled `Capabilities.SharedConstants = true` (cross-builder ref-counted VRAM constants with `FinalizeConstantValue`) so donated model weights stay constants across all bucketed graphs.
   - Added `FuseSiblingDense` (priority 85) merging:
     - Gated MLPs (`gate + up -> fusedActMul`) → 1 double-width GEMM + 128-bit vectorized `fused_glu_act`.
     - 2–4 sibling projections (`Q + K + V`) → 1 merged GEMM + 128-bit `fused_split_multi`.
   - Packs merged weights once into `[N_total, K]` (`DenseLayoutOutputsInput` — cuBLAS's fastest TN layout, using contiguous D2D copy or one-time compile-time transpose) and caches them across graphs in `Backend.mergedWeights`. Eliminated **100 GEMMs/batch** on Gemma-4 E2B (`FusedDense` `4692 → 2992` calls/17 runs, `-1.43 ms/run` GPU).
3. **`cuBLASLt` Bias + Activation Epilogue Fusion & BF16 Cast Dedup (`internal/cublas/lt.go`, `exec_cublaslt.go`, `exec_fused.go`, `exec_quant.go`, `executable.go`):**
   - Added Pure-Go `libcublasLt` bindings with per-lane cached `LtPlan` heuristics fusing `Bias`, `Relu`, `ReluBias`, `GeluApproximate`, and `GeluApproximateBias` directly into GEMMs (both `FusedDense` and `FusedQuantizedDense`).
   - Added an ephemeral per-execution F32→BF16 activation cast cache (`bf16CastCache`, freed at `lastUse`) deduplicating casts across sibling quantized projections (`Q/K/V`). Cut BGE-Base `FusedQuantizedDense` avg GPU time `81.9 → 68.9 µs` (`-16%`) and total batch GPU time `8.75 → ~6.8 ms`.
4. **Direct `DP4A` (`__dp4a`) Quantized GEMV Kernels (`kernels/gomlx/quant.cu`, `exec_quant.go`):**
   - Added 40-byte `BlockQ8_1` (`quant_x_to_q8_1`) dynamic activation quantizer + `quant_dense_ggml_dp4a_q8_1` (`Q4_0`, `Q4_1`, `Q8_0`, `Q4_K` for `M < 16` when `QuantizedMatmul == true`) and upgraded pre-quantized `Q8_0 × {Q4_0, Q8_0}` to `__dp4a`.
5. **Bounded FIFO Multi-Stream Execution Lanes (`exec_lanes.go`, `backend.go`):**
   - Added `streams=<1..8>` config (default `2`) using a buffered FIFO channel of `execLane`s, each owning its own non-blocking `CUstream`, `cublas.Handle`, `cublas.LtHandle`, cached `LtPlan`s, and 32 MiB workspace — eliminating global cuBLAS mutex contention while capping GPU concurrency.
   - Ablation on Gemma-4 E2B (`-num_embedders=2`): `streams=1` → `535 passages/s` (`18.7s`), default `streams=2` → **`570 passages/s`** (`17.5s`, **+6.5%**). On BGE-Base (`-num_embedders=4`): `streams=2` holds **`6.7K passages/s`**, while `streams=4` drops to `6.0K`.
6. **Dynamic-Shape Peephole Fusion Fix (`compile_opt.go`, `exec_fused.go`):**
   - Replaced `shapesGuaranteedEqual` (which rejected any dynamic shape containing a static axis with `AxisNames[i] == ""`) with `shapesMatchForBinaryFusion` + runtime shape-equality guards, lifting Gemma-4 E2B `-dynamic=true` from `496 → 568 passages/s` (**+14.5%**) and eliminating all 25 residual `Add`s/batch on dynamic BGE-Base.

### Follow-Up 4: CUDA Graph Capture/Replay + Per-Lane Shared VRAM Arena

Added automatic CUDA Graph stream capture, per-lane shared VRAM arena allocation, and `cuGraphExecUpdate_v2` in-place pointer updates (`internal/driver/graph.go`, `graph_arena.go`, `exec_cudagraph.go`, `exec_lanes.go`; opt-out via `GOMLX_BACKEND="cuda:nograph"`):

- **Upfront Sizing & Zero-Alloc Arena Capture (`graph_arena.go`):** Estimates peak live working VRAM + op scratch headroom from compile-time static shapes or dynamic axis-name bindings before `cuStreamBeginCapture`, then satisfies *all* intermediate and op-internal scratch allocations during capture from a 256-byte-aligned best-fit coalescing free-list inside the lane's single grow-only `lane.graphArena` (zero `cuMemAllocAsync` graph nodes; auto-grows and recaptures once if exceeded).
- **Capture-on-First-Run & Adaptive Input Staging (`exec_cudagraph.go`):** Preloads needed PTX modules and warms `cuBLAS`/`cuBLASLt` once per lane before capture so graphs capture on run #1. Pre-stages only small integer/bool inputs (`<= 64 KiB`, e.g., tokens/positions/masks), keeps read-only weights/biases/gammas and donated KV caches bound directly with zero copies (`outSourceDonatedInput`), updates changed direct pointers via `cuGraphExecUpdate_v2`, and adaptively promotes changing non-donated float inputs `<= 4 MiB`.
- **Isolated Dedicated Lane Streams & Lowest-Index Acquisition (`exec_lanes.go`):** Every `execLane` owns a dedicated `StreamNonBlocking` stream (isolated from `devCtx.ComputeStream()` so background GC cleanups never collide with capture), and `acquireExecLane` prefers the lowest-index idle lane so single-threaded callers reuse `lane 0` (100% cache hit) while multi-embedder workloads spread across `streams=2`.
- **Impact (RTX 5090, `modeltests -warmup=2`, `cuda` vs `cuda:nograph`):**
  - `minilm-l6-v2-gguf F16`: `9.4 →` **`4.3 ms`** (**2.19×**, `1.13×` of `xla:cuda`), `Q4_0`: `6.9 →` **`4.5 ms`** (**1.53×**, `1.07×` of `xla:cuda`), `Q8_0`: `6.6 →` **`4.6 ms`** (**1.43×**, **`1.05×` of `xla:cuda`**).
  - `baai-bge-small-en-v1.5`: `11.1 →` **`7.3 ms`** (**1.52×**); `bge-base-en-v1.5-gguf Q4_0`: `15.3 →` **`12.9 ms`** (**1.19×**, `1.13×` of `xla:cuda`).
  - `gemma4-e4b`: `97.6 →` **`101.7 tok/s`** (`2.9 → 2.8 s`, **+4%**); `qwen3.5-4b`: **`108.2 tok/s`** (`2.8 s`).
  - Zero regression on large-batch `benchmark_embed`: `gemma-4-E2B-it` **`570 items/s`** (`17.5s`), `bge-base-en-v1.5-gguf` **`6.6K–6.7K items/s`** (`1.5s`).

### Follow-Up 5: CNN Training Kernel Optimizations (`ConvGeneral` 2D NHWC, Coalesced Multi-Block `ReduceSum`, Vectorized `FusedLayerNormVJP`, 32-Bit Pooling)

Benchmark workload on RTX 5090 (`sm_120`):
```bash
GOMLX_BACKEND=cuda go run github.com/gomlx/gomlx/examples/mnist/demo/ \
  -set="model=cnn;batch_size=<32|64|128>;train_steps=2_000" -report=false
```

Steady-state `GOMLX_OP_PROFILE=20` on `batch_size=64` (CUDA Graph already captured `Trainer#1` with 0 recaptures) pinpointed four batch-scaling training hotspots (`ConvGeneral` `241 µs/step`, `ReduceSum` `125 µs/step`, `FusedLayerNormVJP` `82 µs/step`, and `ReduceWindow` + `SelectAndScatterMax` `63 µs/step`):

1. **Zero-Transpose 2D NHWC `ConvGeneral` Forward, `dInput`, and `dKernel` (`exec_conv.go`, `kernels/gomlx/conv_pool_bn.cu`, `internal/ptx/conv_specs.go`):**
   - Added 32-bit coalesced `im2col_2d_nhwc_b2`, `im2col_2d_nhwc_b4`, and 128-bit `im2col_2d_nhwc_vec4_f32` producing `[B*oH*oW, kH*kW*C_in]` directly matching GoMLX's default `HWIO` filter layout.
   - Eliminated all 3 surrounding `Transpose` kernels (input, kernel, output) on NHWC forward convs (`col @ W`) and eliminated the input/output transposes on `dInput` (`HWOI` kernel).
   - Recognized GoMLX's `convVJPWrtKernel` NHWC `dKernel` layout (`InputChannels=0, InputBatch=3, KernelInputChannels=0, KernelOutputChannels=3, OutputSpatial=[0,1], OutputBatch=2, OutputChannels=3`) and mapped it to `im2col_2d_nhwc(x)` (swapping `strides <-> kernelDilations`) + a single cuBLAS `col^T @ dOut` GEMM with zero transposes.
   - **Impact (`batch_size=64`):** `ConvGeneral` (5 ops/step) `241 → 109 µs/step` (**2.21× faster**, `-132 µs/step`).
2. **Coalesced Multi-Block Leading-Axis & Full `ReduceSum` (`exec_reduce.go`, `kernels/gomlx/reduce.cu`):**
   - Added 2D coalesced multi-block `reduce_sum_leading_f32` (`blockDim=(32, 8)`, up to `gridY=256` blocks with `atomicAdd`) for contiguous leading reduced axes (`R >= 64`, e.g., bias gradients `[B, H, W, C] -> [C]`) and 128-bit vectorized multi-block `reduce_sum_all_f32` for full reductions (`inSize >= 1024`).
   - **Impact (`batch_size=64`):** `ReduceSum` (7 ops/step) `125 → 39 µs/step` (**3.21× faster**, `-86 µs/step`).
3. **128-Bit Register-Cached `FusedLayerNormVJP` (`exec_fused.go`, `kernels/gomlx/fused.cu`):**
   - Added single-read `float4` register-cached `fused_layernorm_vjp_dx_block_f32` (`normSize <= 4096 && normSize%4 == 0`, warp-shuffle + 8-float smem, `float32` row stats) and 2D coalesced multi-block `fused_layernorm_vjp_gb_tiled_f32` (`blockDim=(32, 8)`), avoiding unused `float64` row-stat scratch allocations.
   - **Impact (`batch_size=64`):** `FusedLayerNormVJP` (2 ops/step) `82 → 33 µs/step` (**2.48× faster**, `-49 µs/step`).
4. **32-Bit Index Arithmetic in `ReduceWindow` & `SelectAndScatter` (`kernels/gomlx/conv_pool_bn.cu`):**
   - Switched 64-bit div/mod coordinate decoding in `reduce_window` and `select_and_scatter` to `uint32_t` when total elements fit in 32 bits (`ReduceWindow` `30 → 20 µs/step`, `SelectAndScatterMax` `33 → 27 µs/step`).

#### Head-to-Head MNIST CNN Training Results (`train_steps=2_000`, RTX 5090)

| `batch_size` | `cuda` (Before) | `cuda` (After) | `xla:cuda` | `cuda` vs `xla:cuda` | Accuracy (`cuda` / `xla:cuda`) |
|---|---:|---:|---:|---:|---|
| **32** | `499.8 µs` | **`355 µs`** (`356.0 µs`) | `410 µs` (`410.1 µs`) | **13.4% faster** (**1.15×**) | `92.49%` / `92.55%` |
| **64** | `~726 µs` | **`436 µs`** (`436.9 µs`) | `418 µs` (`418.3 µs`) | `4.3%` slower (`+18 µs`) | `94.73%` / `94.80%` |
| **128** | — | **`604 µs`** (`604.8 µs`) | `524 µs` (`524.1 µs`) | `15.3%` slower (`+80 µs`) | `95.30%` / `95.69%` |

- At `batch_size=32`, `cuda` improves by **29% (`1.41×`)** and **beats `xla:cuda` by 13.4%** (`355 µs` vs `410 µs`) thanks to low-overhead CUDA Graph replay.
- At `batch_size=64`, `cuda` improves by **40% (`1.67×`)**, closing the gap to within **4.3% (`18 µs`)** of `xla:cuda`.
- Marginal per-sample cost is `~2.6 µs/sample` on `cuda` vs `~1.66 µs/sample` on `xla:cuda`; the remaining `~1 µs/sample` gap at `batch_size=128` (`+80 µs`) is primarily cuDNN implicit-GEMM/Winograd convolution (avoiding global-memory `im2col` materialization) and XLA elementwise fusion (`Conv+Bias+ReLU+LayerNorm` and `MaxPool+Dropout`).

### Follow-Up 6: Closing the Large-Batch CNN Gap — `FuseConvBiasAct`, Direct 3×3 Small-`C_in`, Vectorized 2×2 MaxPool Fwd/Bwd & Hybrid Optional cuDNN

To close the remaining `batch_size=128` / `256` gap vs `xla:cuda`, we implemented and compared **Method 1 (100% Pure PTX + `cuBLASLt`)** and **Method 2 (optional Pure-Go `libcudnn.so.9` binding in `internal/cudnn`)**, discovering an exact hardware crossover point that lets a hybrid dispatch beat `xla:cuda` at **every** batch size (`32`, `64`, `128`, `256`):

1. **128-Bit Vectorized 2×2 Stride-2 NHWC MaxPool Forward & Zero-Memset/Zero-Atomic Backward (`kernels/gomlx/conv_pool_bn.cu`, `exec_conv.go`):**
   - `reduce_window_max_2x2_s2_nhwc_vec4_f32`: 128-bit `float4` coalesced loads/stores with exact NaN propagation (`ReduceWindow` `33 → 9 µs/step`, **3.6× faster** at `BS=128`).
   - `select_and_scatter_max_2x2_s2_nhwc_vec4_f32`: for exact non-overlapping 2×2 stride-2 tiling (`pad == 0`, `opH == 2*srcH`, `opW == 2*srcW`, `C % 4 == 0`), writes all 4 output slots per thread directly with `float4` and exact first-index tie-breaking — eliminating both `MemsetD8Async` and `atomicAdd` (`SelectAndScatterMax` `44 → 18 µs/step`, **2.4× faster** at `BS=128`).
2. **Compile-Time `FuseConvBiasAct` Pass (`compile_opt.go`, `ops_conv.go`, `exec_conv.go`, `kernels/gomlx/fused.cu`):**
   - Priority 88 pass fusing 2D NHWC/HWIO `ConvGeneral + Add(bias)` (both implicit NumPy broadcast `[1,1,1,C]`/`[C]` and explicit `BroadcastInDim`) and trailing `FusedActivation(ReLU | GELUApprox)` — including ReLU training graphs by safely rewiring `FusedActivationVJP(x, dy, Relu)` to read post-ReLU `y` (`relu(x) > 0 ⇔ x > 0` for all IEEE floats including `-0.0` and `NaN`).
   - Dispatches via `cuBLASLt` fused epilogues (`EpilogueBias`/`ReluBias`/`GeluBias`) on the `im2col` path, or `fused_bias_act_vec4_f32` (new 128-bit `float4` epilogue kernel) after cuDNN.
3. **Direct Shared-Memory 3×3 NHWC Kernel for Small `C_in <= 4` (`conv2d_3x3_s1_p1_small_cin_f32`):**
   - `blockDim=(32, 8)` over an `8×8` spatial output tile (`10×10` halo in smem + hoisted weights in registers for `C_in == 1`), fusing optional bias + ReLU/GELU directly with 100% coalesced NHWC stores and zero `im2col`.
4. **Optional Pure-Go cuDNN Binding (`internal/cudnn`, `exec_cudnn.go`, `backend.go`, `exec_lanes.go`; opt-out `cuda:nocudnn`):**
   - Dynamically loads `libcudnn.so.9`/`.8` via `internal/dynlib`, caches per-lane `Conv2DPlan`s reusing the lane's 32 MiB workspace, and accelerates 2D NHWC forward, `dInput` (`HWOI`), and `dKernel` (`cudnnConvolutionBackwardFilter`).
   - **Key Profiling Discovery on RTX 5090:** cuDNN 9's deprecated `cudnnConvolutionBiasActivationForward` falls back to a slow non-Tensor-Core kernel (`59.8 µs` on `conv2 fwd` at `BS=128`), whereas plain `cudnnConvolutionForward` runs on full Tensor Cores (`23.3 µs`) + our `fused_bias_act_vec4_f32` (`~4 µs`), saving **`~32 µs` at `BS=128`** and **`~63 µs` at `BS=256`**.
   - **Hybrid 20 MiB `im2col` Crossover (`cudnnMinIm2ColBytes = 20 << 20`):** Below 20 MiB of `im2col` scratch, `im2col_2d_nhwc + cuBLASLt` fits inside L2 cache with zero filter-transpose launches (`25–33 µs` faster than cuDNN at `BS=32/64`). At `>= 20 MiB`, cuDNN eliminates 29–116 MiB of global-memory `im2col` traffic per conv (`39–115 µs` faster than `im2col` at `BS=128/256`).

#### Full Method Comparison on MNIST CNN Training (`train_steps=2_000`, RTX 5090)

| `batch_size` | `cuda` (Original) | `cuda:nocudnn` *(Method 1: Pure PTX + `cuBLASLt`)* | `cuda` *(Always cuDNN)* | **`cuda` (Hybrid 20 MiB + cuDNN)** | `xla:cuda` | **Hybrid `cuda` vs `xla:cuda`** |
|---|---:|---:|---:|---:|---:|---|
| **32** | `499.8 µs` | `337.5 µs` | `362.2 µs` | **`336.0 µs`** | `395.5 µs` | **15.0% faster** (**1.18×**) |
| **64** | `~726 µs` | `392.0 µs` | `425.2 µs` | **`386.3 µs`** | `421.2 µs` | **8.3% faster** (**1.09×**) |
| **128** | — | `531.1 µs` | `492.6 µs` | **`491.6 µs`** | `510.9 µs` | **3.8% faster** (**1.04×**) |
| **256** | — | `819.6 µs` | `704.6 µs` | **`704.4 µs`** | `728.3 µs` | **3.3% faster** (**1.03×**) |

Moving-average accuracy matches `xla:cuda` across all 4 batch sizes (`92.3–96.4%`), and even with `cuda:nocudnn` (zero cuDNN dependency), `cuda` beats `xla:cuda` at `BS=32` and `BS=64` and stays within 4% at `BS=128`.

### Follow-Up 7: FlowMatching U-Net Training — Zero-Transpose Middle-Axis LayerNorm/VJP, Multi-Stream CUDA Graph Fork/Join, `Conv+Bias+Residual` Fusion & 64 MiB Workspace

Next we benchmarked the 4-stage U-Net diffusion model in `gomlx/examples/FlowMatching/demo` (`batch_size=32, image_size=64, channels=[32, 64, 96, 128]`, 4 residual blocks/stage, spatial `LayerNorm(axes=[1,2])`, `Swish`, `MeanPool`, `AdamW`, `EMA`):

```bash
GOMLX_BACKEND=cuda go run github.com/gomlx/gomlx/examples/FlowMatching/demo/ -set="train_steps=200" -eval=false
```

Baseline before these optimizations on RTX 5090 was **`20.1 ms`** median train step for `cuda` vs **`11.5–11.7 ms`** for `xla:cuda`. Profiling revealed four major bottlenecks (`LayerNorm`/`VJP` transposes, sequential optimizer/EMA & weight-gradient chains, cuDNN workspace cap, and residual `Add` traffic), which we eliminated step by step:

1. **Direct Contiguous-Middle-Axis (`[Outer, Norm, Inner]`) `FusedLayerNorm` & `FusedLayerNormVJP` (`kernels/gomlx/fused.cu`, `exec_fused.go`):**
   - FlowMatching applies spatial `LayerNorm` over NHWC axes `[1, 2]` (`36` fwd + `36` VJP/step), which previously performed 2 full-tensor transposes on forward and 3 on VJP (`>1 GB/step` wasted).
   - Added pure-FP32 shifted-variance (`d = x - x0`, zero FP64 instructions — avoiding RTX consumer 1/64× FP64 throughput) split-S two-kernel kernels (`fused_layernorm_mid_stats`/`apply_{f32,f16,bf16}`, `fused_layernorm_vjp_mid_stats`/`apply_f32` with fused warp-reduced `dGamma`/`dBeta` and race-free in-place `out == x` support via `stats[2] = x0`), plus zero-spill `#pragma unroll` single-pass register-cached `fused_layernorm_mid_reg_f32` and `fused_layernorm_vjp_mid_reg_f32` for `normSize <= 256` (Stages 2 & 3).
   - **Impact:** `FusedLayerNorm` **`1.91 → 0.67 ms/step`** (**2.85×**), `FusedLayerNormVJP` **`4.08 → 1.34 ms/step`** (**3.04×**).
2. **`FusedDenseVJP` 2D Coalesced `dBias`, Zero-Copy `1×1` NHWC Conv & Vectorized `2×2` NHWC SumPool (`exec_fused.go`, `exec_conv.go`, `kernels/gomlx/conv_pool_bn.cu`):**
   - Switched `FusedDenseVJP`'s `dBias` (`Float32 && M >= 64`) from uncoalesced `fused_sum_rows_f32` to 2D coalesced `reduce_sum_leading_f32` (`FusedDenseVJP` `1.31 → 0.84 ms/step`, **1.56×**).
   - Added direct zero-copy `cuBLASLt`/`cuBLAS` GEMM fast paths for `1×1` stride-1 pad-0 NHWC convs (fwd, `dInput`, `dKernel`) and 128-bit `float4` `reduce_window_sum_2x2_s2_nhwc_vec4_f32` (`MeanPool`).
   - Combined Steps 1–2 cut FlowMatching **`20.1 → 15.4 ms`**.
3. **Multi-Stream CUDA Graph Fork/Join Capture (`exec_graph_fork.go`, `exec_lanes.go`, `graph_arena.go`, `buffer.go`, `exec_cudagraph.go`, `executable.go`, `exec_fused.go`):**
   - Added `numGraphForkStreams = 8` auxiliary `StreamNonBlocking` streams + `EventDisableTiming` events per `execLane`, stream-tagged arena free-list recycling (`graphCaptureArena.multiStream`), and donated-parameter WAR synchronization (`paramLastRead`).
   - Dedicated `bwdCuBLASHandle`, `bwdCuDNNHandle`, `bwdCuDNNPlans`, and separate `32 MiB` `bwdWorkspace` on `forkStreams[0]` (stream `1`) overlap all `36` `ConvGeneral` `dKernel` ops and all `22` `FusedDenseVJP` `dW`/`dBias` projections concurrently with stream 0's `dInput` + `LayerNormVJP` critical path.
   - Backward reachability (`!feedsHeavy`) distributes all non-scalar pure-PTX tail chains (`~3,250` AdamW + EMA + `ReduceSum` ops/step) across fork streams `2..8`, keeping shared scalars (`Size() <= 1`) on stream 0 so per-parameter chains never serialize.
   - **Impact:** Cut FlowMatching **`-1.9 ms/step`** total (`-0.8 ms` from optimizer/EMA tail forking + `-1.1 ms` from parallel `dKernel`/`dW`/`dBias` overlap) and also dropped MNIST CNN further (**`336 → 254 µs`** at `BS=32`, **`386 → 305 µs`** at `BS=64`, **`491 → 421 µs`** at `BS=128`)!
4. **64 MiB Per-Lane Workspace + 32 MiB `BwdFilter` Cap (`exec_dot.go`, `exec_cudnn.go`):**
   - Probing FlowMatching's UpBlock conv `up0_3x3_64->32` (`[32,64,64,64] -> [32,64,64,32]`) revealed cuDNN `IMPLICIT_PRECOMP_GEMM` (`algo=1`, `88.0 µs`) required `32.1 MiB` workspace — `0.1 MiB` above our previous `32 MiB` limit, forcing fallback to `algo=0` (`288.3 µs`, **3.3× slower**), whereas `BwdFilter` preferred `algo=0` (`122.8 µs` at `<= 32 MiB`) over `algo=1` (`209.2 µs` at `50.5 MiB`).
   - Bumped `cublasWorkspaceBytes` to `64 MiB` while capping `BwdFilter` plans at `32 MiB`, cutting FlowMatching **`14.6 → 13.7 ms`** (`-0.9 ms/step`).
5. **`ConvGeneral + Bias + Residual` Fusion (`compile_opt.go`, `ops_conv.go`, `exec_conv.go`, `exec_cudnn.go`, `kernels/gomlx/fused.cu`):**
   - Extended `FuseConvBiasAct` (Pass 3) to fuse `Add(ConvGeneral[+Bias], residual)` into `fused_bias_act_res_vec4_f32` / `fused_bias_act_res_{f32,f16,bf16}`, eliminating 36 large U-Net residual `Add` launches and cutting FlowMatching **`13.7 → 13.1 ms`** (`-0.6 ms/step`).

#### Head-to-Head FlowMatching & Updated MNIST CNN Results (RTX 5090)

| Benchmark | `cuda` (Before) | **`cuda` (After)** | `xla:cuda` | `cuda` vs `xla:cuda` | Notes |
|---|---:|---:|---:|---|---|
| **FlowMatching U-Net (`train_steps=200 -eval=false`)** | `20.1 ms` | **`12.0 ms`** (**1.68×**) | `11.7 ms` | Within **`2.5%`** (`+0.3 ms`) | `~1.0 GiB` MaxRSS vs `3.0 GiB` (**3× less RAM**), matching loss (`0.834–0.876` vs `0.879`) |
| **MNIST CNN `BS=32` (`train_steps=2_000`)** | `336.0 µs` *(orig `499.8 µs`)* | **`254 µs`** (**1.97×** vs orig) | `395.5 µs` | **35.8% faster** (**1.56×**) | Matching accuracy (`92.77%`) |
| **MNIST CNN `BS=64` (`train_steps=2_000`)** | `386.3 µs` *(orig `~726 µs`)* | **`305 µs`** (**2.38×** vs orig) | `421.2 µs` | **27.6% faster** (**1.38×**) | Matching accuracy (`94.13%`) |
| **MNIST CNN `BS=128` (`train_steps=2_000`)** | `491.6 µs` | **`421 µs`** | `510.9 µs` | **17.6% faster** (**1.21×**) | Matching accuracy (`95.41%`) |

---

### Follow-Up 8: Minimal-Graph Execution Latency, CUDA vs. `xla:cuda` Dispatch/Transfer Overhead & Broadcast In-Place Donation

To quantify the exact floor of going from Go to CUDA (and how `"cuda"` compares against `"xla:cuda"` and Pure-Go `"go"` CPU across minimal graphs), we benchmarked both raw `compute.Backend` (`BufferFromFlatData` + `Executable.Execute` + `Buffer.ToFlatData`) and high-level GoMLX (`graph.NewExec` + `tensors.Tensor`) on RTX 5090 (`sm_120`, `CGO_ENABLED=0`).

#### 1. Minimal Scalar Overhead Breakdown (`f32[]` Scalar, Median Latency)

| Operation (`f32[]` scalar) | `cuda` (Graphs) | `cuda:nograph` | `xla:cuda` (PJRT) | `cuda` vs `xla:cuda` | What It Measures |
|---|---:|---:|---:|---:|---|
| **H2D scalar** (`BufferFromFlatData` + `Finalize`) | **`5.43 µs`** | `5.46 µs` | `8.46 µs` | **1.56× faster** | `cuMemAllocAsync` + `cuMemcpyHtoDAsync` + `StreamSynchronize(copyStream)` + `cuMemFreeAsync` |
| **D2H scalar** (`Buffer.ToFlatData`) | **`4.77 µs`** | `4.79 µs` | `41.5 µs` | **8.7× faster** | `cuMemcpyDtoHAsync` + `StreamSynchronize(copyStream)` (vs PJRT async `PJRT_Event` thread-pool/CGO callback) |
| **Exec 0-op `Identity`** (device-resident, no donate) | **`0.77 µs`** | `0.79 µs` | `58.2 µs` | **75× faster** | Pure Go + `WithContext` + zero-copy view + `StreamSynchronize` on an idle stream |
| **Exec 1-op `Add(x, 0)`** (device-resident, **donated**) | **`5.75 µs`** | `5.62 µs` | `13.4 µs` | **2.3× faster** | 1 kernel launch + PCIe doorbell + SM execution + `StreamSynchronize` (`~4.9 µs` GPU launch/sync above `0.77 µs` floor) |
| **Exec 1-op `Add(x, 0)`** (device-resident, **no donate**) | **`6.96 µs`** | `6.95 µs` | `58.5 µs` | **8.4× faster** | Adds `cuMemAllocAsync` + `cuMemFreeAsync` (`~1.2 µs` on `cuda` vs `~45 µs` PJRT BFC buffer lifecycle on `xla:cuda`) |
| **Exec 2-op `Mul+Add`** (device-resident, **donated**) | **`5.93 µs`** | `6.57 µs` | `17.9 µs` | **3.0× faster** | Single `cuGraphLaunch` replay (`+0.2 µs` for 2nd op vs `+0.95 µs` eager) |
| **Full 1-op Roundtrip** (`H2D + Exec(donated) + D2H`) | **`16.1 µs`** | `16.1 µs` | `84.6 µs` | **5.3× faster** | 3 synchronous stream barriers (`~5.4 µs` H2D + `~5.8 µs` Exec + `~4.8 µs` D2H) |

**Key Overhead Takeaways:**
- **Pure Go / Driver Dispatch Floor:** Entering `Executable.Execute`, locking the OS thread/CUDA primary context (`WithContext`), aliasing a view, and calling `cuStreamSynchronize` on an idle stream takes **`0.77 µs` (`770 ns`)** under Pure-Go `purego` FFI.
- **Single-Kernel Launch + Sync Latency:** Launching 1 GPU kernel and waiting for completion (`StreamSynchronize`) takes **`~5.2–5.8 µs`** (`~4.5–5.0 µs` hardware PCIe doorbell + GPU command processor + completion interrupt). A 2-op CUDA Graph replays in **`5.93 µs`** (**3.0× faster** than `xla:cuda`'s `17.9 µs`).
- **Why Full H2D + Exec + D2H Roundtrip Floor Is `~16–19 µs` on `cuda` vs `~85–95 µs` on `xla:cuda`:**
  - Because `BufferFromFlatData`, `Executable.Execute`, and `Buffer.ToFlatData` are independent synchronous `compute.Backend` calls operating on caller-owned pageable Go slices, a full host→GPU→host step executes **three** `cuStreamSynchronize` barriers (`copyStream` H2D `~5.5 µs` + `lane.stream` Exec `~5.8–8.5 µs` + `copyStream` D2H `~4.8 µs` = **`16–20 µs`**).
  - On `xla:cuda`, `PJRT_Buffer_ToHostBuffer` (`41.5 µs` even for 4 bytes) routes completion through XLA's C++ `StreamExecutor` async event thread pool + C-to-Go callback channel wakeup, and non-donated output buffer allocation/destruction adds another `~45 µs`, resulting in **`85–96 µs`** per small roundtrip (**4.5×–5.3× slower** than `cuda`).

#### 2. Two Bottlenecks Found & Fixed While Benchmarking Functions B, C1, and C2

1. **In-Place Donated/Dead Buffer Reuse on Broadcasted `Binary`, `Where`, and `Clamp` Ops (`executable.go`):**
   - **Bug Found:** `isBinaryElementwiseOp` (and `Where`/`Clamp`) gated `tryReuseInputLocked(step, outShape, ...)` behind `inBufs[0].shape.EqualDimensions(inBufs[1].shape)`. In **C** (`Sub(x, ReduceMean(x))`, where `ScalarBroadcastFold` folds `BroadcastInDim(mean)` so `Sub` receives `x: f32[N]` and `mean: f32[]`), `[N] != []` prevented `Sub` from reusing donated `x` in-place! During CUDA Graph capture at `N = 16M` (`64 MiB`), `Sub` allocated a `64 MiB` output buffer in `capArena` (`outSourceArena`) and `replayCUDAGraphInContext` ran an extra `64 MiB` `MemcpyDtoDAsync` back into `x` on every step (`109 µs` on `cuda` vs `62.0 µs` on `cuda:nograph` and `80.5 µs` on `xla:cuda`).
   - **Fix:** Removed the redundant `EqualDimensions` pre-check on `Binary`, `Where`, and `Clamp` (`tryReuseInputLocked` already enforces `inBuf.shape.Equal(outShape)` and `inBuf.isUniquelyOwnedLocked()`, guaranteeing 1-to-1 contiguous element mapping and disjoint storage from any broadcasted operand).
   - **Impact on C2 (`f:[N] -> [N]` donated, device-resident):** Arena `highWater` at `N = 16M (64 MiB)` dropped from `64 MiB → 512 B` (`outSourceDonatedInput`), cutting `cuda` C2 latency from **`109 µs → 42.8 µs`** (**2.55× faster**, and **1.88× faster than `xla:cuda`'s `80.5 µs`**) because `x` stays in-place inside RTX 5090's 96 MiB L2 cache across iterations. Small-`N` C2 also dropped from `9.2–10.2 µs → 7.20–7.73 µs` (**2.2×–3.0× faster than `xla:cuda`**).
2. **128-Bit Vectorized Scalar-Broadcast Fill Kernels (`kernels/gomlx/shape.cu`, `exec_shape.go`):**
   - **Bottleneck Found:** When broadcasting a scalar `[]` (or size-1 `[1, 1, ...]`) to `[N]`, `collapseAndVectorizeStridedSpec` collapsed all axes to `Rank=1, Strides[0]=0`, which bypassed `Strides[last] == 1` vectorization and fell back to `strided_copy_b4` (4 bytes/thread + 32-bit `%`/`/` per element: `38.3 µs` at `64 MiB`).
   - **Fix:** Added `broadcast_scalar_vec16_b<1|2|4|8>` (`uint4` 16-byte coalesced stores, zero coordinate division) for `Rank == 1 && Strides[0] == 0`.
   - **Impact on B (`f:[] -> [N]` device-only):** `N = 16M (64 MiB)` dropped **`38.3 → 25.5 µs`** (**1.50× faster**, **1.96× faster than `xla:cuda`'s `50.0 µs`**), and `N = 4M (16 MiB)` dropped **`14.9 → 11.6 µs`** (**2.37× faster than `xla:cuda`'s `27.5 µs`**).

#### 3. Full Comparison Across `N`: Functions A, B, C1, and C2 (`Float32`, Median Latency)

Functions benchmarked:
- **A (`f:[N] -> []`):** `ReduceMean(x)` (`ReduceSum` + `MulScalar`), **including H2D and D2H every step** *(plus device-only `[A Dev]` reference)*.
- **B (`f:[] -> [N]`):** `BroadcastInDim(x, [N])`, **including H2D and D2H every step** *(plus device-only `[B Dev]` reference; note at `N=1`, `[] -> [1]` is a `0.88 µs` zero-copy view!)*.
- **C1 (`f:[N] -> [N]`, donated, H2D + D2H):** `x - ReduceMean(x)` with `x` donated, **including H2D and D2H every step**.
- **C2 (`f:[N] -> [N]`, donated, on-device):** `x - ReduceMean(x)` chaining donated `buf = exec(buf)` on GPU **without ever bringing to host**.

##### Raw `compute.Backend` (`cuda` vs `cuda:nograph` vs `xla:cuda` vs `"go"` CPU)

| `N` (`Float32` Bytes) | **A** `cuda` / `xla` / `go` *(H2D+Exec+D2H)* | **A** *(Dev-Only)* `cuda` / `xla` | **B** `cuda` / `xla` / `go` *(H2D+Exec+D2H)* | **B** *(Dev-Only)* `cuda` / `xla` | **C1** `cuda` / `xla` / `go` *(H2D+Exec+D2H)* | **C2** `cuda` / `nograph` / `xla` / `go` *(On-Device Donated)* |
|---|---:|---:|---:|---:|---:|---:|
| **`1` (`4 B`)** | **`19.4`** / `89.7` / `1.06 µs` | **`9.17`** / `61.6 µs` | **`11.4`** / `91.1` / `0.62 µs` | **`0.88`** / `13.8 µs` | **`17.6`** / `93.6` / `1.25 µs` | **`7.73`** / `9.62` / `15.7` / `1.13 µs` |
| **`64` (`256 B`)** | **`19.6`** / `88.0` / `1.17 µs` | **`9.17`** / `65.3 µs` | **`17.6`** / `97.7` / `0.64 µs` | **`6.97`** / `13.3 µs` | **`17.9`** / `89.8` / `1.28 µs` | **`7.73`** / `9.56` / `15.6` / `1.15 µs` |
| **`1,024` (`4 KiB`)** | **`20.2`** / `90.6` / `1.33 µs` | **`8.43`** / `54.5 µs` | **`17.8`** / `87.2` / `0.85 µs` | **`6.98`** / `13.2 µs` | **`18.5`** / `96.3` / `1.47 µs` | **`7.20`** / `10.8` / `15.8` / `1.17 µs` |
| **`16,384` (`64 KiB`)** | **`28.0`** / `103` / `3.06 µs` | **`9.29`** / `56.9 µs` | **`21.2`** / `94.9` / `2.43 µs` | **`7.06`** / `13.7 µs` | **`30.7`** / `102` / `3.88 µs` | **`7.29`** / `10.6` / `18.4` / `1.74 µs` |
| **`65,536` (`256 KiB`)** | **`33.7`** / `103` / `7.00 µs` | **`9.43`** / `53.0 µs` | **`32.1`** / `107` / `8.18 µs` | **`7.06`** / `26.7 µs` | **`46.9`** / `119` / `15.0 µs` | **`7.36`** / `10.7` / `16.1` / `3.31 µs` |
| **`262,144` (`1 MiB`)** | **`73.6`** / `157` / `66.4 µs` | **`9.84`** / `34.8 µs` | **`75.0`** / `125` / `57.2 µs` | **`7.20`** / `14.5 µs` | **`137`** / `235` / `110 µs` | **`7.73`** / `10.4` / `21.9` / `14.9 µs` |
| **`1,048,576` (`4 MiB`)** | **`181`** / `368` / `269 µs` | **`9.83`** / `18.8 µs` | **`241`** / `270` / `221 µs` | **`8.18`** / `27.6 µs` | **`418`** / `542` / `478 µs` | **`9.25`** / `11.9` / `28.3` / `63.1 µs` |
| **`4,194,304` (`16 MiB`)** | **`611`** / `1142` / `1353 µs` | **`12.2`** / `28.7 µs` | `893` / **`749`** / `1479 µs` | **`11.6`** / `27.5 µs` | **`1560`** / `1897` / `2494 µs` | **`15.6`** / `16.7` / `39.6` / `210 µs` |
| **`16,777,216` (`64 MiB`)** | **`2543`** / `3604` / `6108 µs` | **`20.5`** / `37.6 µs` | **`3485`** / `4450` / `7440 µs` | **`25.5`** / `50.0 µs` | **`6048`** / `8606` / `11223 µs` | **`42.8`** / `43.4` / `80.5` / `2725 µs` |

##### High-Level GoMLX (`graph.Exec` + `tensors.Tensor` — `cuda` vs `xla:cuda`)

| `N` (`Float32` Bytes) | **A** (`cuda` / `xla:cuda`) | **B** (`cuda` / `xla:cuda`) | **C1** (`cuda` / `xla:cuda`) | **C2** (`cuda` / `xla:cuda`) |
|---|---:|---:|---:|---:|
| **`1` (`4 B`)** | **`20.3 µs`** / `92.2 µs` (**4.5×**) | **`11.7 µs`** / `86.1 µs` (**7.4×**) | **`18.1 µs`** / `81.0 µs` (**4.5×**) | **`7.38 µs`** / `19.7 µs` (**2.7×**) |
| **`1,024` (`4 KiB`)** | **`20.3 µs`** / `88.9 µs` (**4.4×**) | **`18.6 µs`** / `86.7 µs` (**4.7×**) | **`19.1 µs`** / `88.5 µs` (**4.6×**) | **`7.63 µs`** / `18.9 µs` (**2.5×**) |
| **`65,536` (`256 KiB`)** | **`33.9 µs`** / `107 µs` (**3.2×**) | **`39.8 µs`** / `105 µs` (**2.6×**) | **`53.0 µs`** / `134 µs` (**2.5×**) | **`7.73 µs`** / `19.3 µs` (**2.5×**) |
| **`262,144` (`1 MiB`)** | **`74.5 µs`** / `162 µs` (**2.2×**) | **`104 µs`** / `154 µs` (**1.5×**) | **`167 µs`** / `260 µs` (**1.6×**) | **`7.92 µs`** / `17.5 µs` (**2.2×**) |
| **`1,048,576` (`4 MiB`)** | **`181 µs`** / `360 µs` (**2.0×**) | **`323 µs`** / `342 µs` (**1.06×**) | **`500 µs`** / `727 µs` (**1.45×**) | **`9.50 µs`** / `34.3 µs` (**3.6×**) |
| **`4,194,304` (`16 MiB`)** | **`612 µs`** / `1155 µs` (**1.9×**) | **`1209 µs`** / `1587 µs` (**1.31×**) | **`1799 µs`** / `2653 µs` (**1.47×**) | **`15.8 µs`** / `42.3 µs` (**2.7×**) |
| **`16,777,216` (`64 MiB`)** | **`2526 µs`** / `3568 µs` (**1.41×**) | **`4740 µs`** / `6515 µs` (**1.37×**) | **`8100 µs`** / `10242 µs` (**1.26×**) | **`42.6 µs`** / `82.3 µs` (**1.93×**) |

#### 4. Architectural Insights from the Minimal-Graph Study

1. **PCIe Transfer Dominates Roundtrip Tasks (`A`, `B`, `C1`) Above `64 KiB`:**
   - At `N = 16M` (`64 MiB`), pure GPU compute takes only **`20.5 µs` (`A`)**, **`25.5 µs` (`B`)**, and **`42.8 µs` (`C2`)**, whereas pageable host↔GPU transfers take **`~2.5 ms` (`H2D`, `~26.8 GB/s`)** and **`~3.45 ms` (`D2H`, `~19.4 GB/s`)** — **98–99% of total wall time** (`C1 = 6.05 ms` vs `C2 = 42.8 µs`, a **141× speedup** from keeping donated state on device!).
   - Both `"cuda"` and `"xla:cuda"` hit the same `~19–27 GB/s` pageable-memory ceiling because standard Go slices live on the pageable heap, requiring the CUDA driver to stage through internal pinned bounce buffers during DMA.
2. **CPU (`"go"`) vs. GPU (`"cuda"`) Crossover Points:**
   - **When tensors stay on device (`C2`):** `"cuda"` beats `"go"` CPU starting around **`N ≈ 128K–256K` (`512 KiB – 1 MiB`)** (`7.73 µs` vs `14.9 µs` at `1 MiB`), reaching **6.8× faster at `4 MiB`** and **64× faster at `64 MiB`** (`42.8 µs` vs `2,725 µs`).
   - **When paying H2D + D2H every step (`A`, `B`, `C1`):** Because a trivial 1-pass op does almost zero arithmetic per byte transferred over PCIe, `"cuda"` only crosses `"go"` CPU around **`N ≈ 1M` (`4 MiB`)** (`A`: `181` vs `269 µs`; `C1`: `418` vs `478 µs`), reaching **1.9×–2.4× faster at `64 MiB`**. For tiny single-op arrays (`N <= 64K`) that start and end on CPU, staying on `"go"` (`1–15 µs`) avoids the `~16 µs` PCIe roundtrip floor.
3. **GoMLX `graph.Exec` + `tensors.Tensor` Wrapper Overhead:**
   - For device-resident execution (`C2`) and scalar-output graphs (`A`), `graph.Exec` + `tensors.Tensor` adds only **`~0.2–0.9 µs`** over raw `compute.Executable.Execute` (`7.38–7.63 µs` vs `7.20–7.73 µs`).
   - For large tensor D2H (`B` and `C1` at `16–64 MiB`), calling `outTensor.ConstFlatData(...)` on a newly returned output `Tensor` allocates and zero-fills a fresh `[]float32` on the Go heap (`~1.2–2.0 ms` at `64 MiB` on both `cuda` and `xla:cuda`) before `Buffer.ToFlatData` DMA-overwrites it; callers transferring large outputs repeatedly in a tight loop can avoid this heap allocation at the `compute.Buffer.ToFlatData(reusedSlice)` layer.

---

### Follow-Up 9: Generic Fused Point-Wise Multi-Input / Multi-Output Register-VM (`ElemVM`) & Horizontal Multi-Tensor Batching (`MultiElemVM`)

Benchmark workload on RTX 5090 (`sm_120`):
```bash
GOMLX_BACKEND=cuda go run github.com/gomlx/gomlx/examples/adult/demo -set=train_steps=2_000
```

#### 1. Root Cause on Small-Tensor Tabular Graphs (`adult/demo`)
Before this change, `adult/demo` (`batch_size=128`, 1-hidden-layer 4-node FNN + 8 categorical embeddings + 5 piecewise-linear calibrated continuous features + Adam + L1/L2) ran at **`399.1 µs`** median train step on `cuda` (`1,420 µs` on `cuda:nograph`) vs **`317.7 µs`** on `xla:cuda` (and **`665.1 µs` vs `285.7 µs`** with `-set=kan=true`).

Profiling `Trainer#1` (`68` inputs, `66` outputs) pinpointed the exact cause:
- **Zero large tensors:** Out of `625` live non-param/const ops (`708` live IR nodes), `134` output `<= 16 B`, `311` output `<= 1 KiB`, `180` output `<= 64 KiB`, and **`0` output `> 64 KiB`**.
- **94% launch/barrier overhead:** Scaling `batch_size` 8× (`128 → 1024`) added only `+24.7 µs` (`382.2 → 406.9 µs` on `Trainer.TrainStep`), proving **`~357 µs`** was pure GPU hardware dispatch/barrier latency across **`~605` unfused tiny kernel nodes** (`~266` Adam+L1/L2 ops across 19 variables, `~180` PWL/BCE/Sigmoid/metric ops, `33` `Concatenate` writes, `26` `Slice`s).

#### 2. Generic Fused Point-Wise Register-VM Architecture (`kernels/gomlx/elem_vm.cu`, `internal/ptx/elem_vm_specs.go`, `compile_elem_vm.go`, `exec_elem_vm.go`)
To fuse arbitrary point-wise multi-input / multi-output DAGs with **zero runtime JIT latency** and **zero `libnvrtc` dependency** (`CGO_ENABLED=0` precompiled `compute_75` PTX, `663 KiB`), we added a multi-domain family of precompiled register-VM kernel pairs sharing one unified Go compiler & bytecode format:

1. **Multi-Domain Warp-Uniform Bytecode Switch Execution (`fused_elem_vm_<domain>`):**
   - A compact `ptx.ElemVMProgram` (`416 bytes`, with `uint64` bit-encoded inline constants and a `Domain` tag) + `ptx.ElemVMPtrs` (`144 bytes`) is passed **by value** in CUDA kernel parameter memory (cached in GPU constant cache `c[0x0]` for 1-cycle warp-wide broadcast).
   - **Covers all 13 non-complex GoMLX data types across 10 exact-width compute domains:**
     - `f32`: `float32` register file — fuses `Float32`, `Float16`, `BFloat16`, and `Bool` (including mixed-precision `F32 ↔ F16 ↔ BF16 ↔ Bool` clusters with exact `VMOpRoundF16`/`VMOpRoundBF16` on explicit casts and comparison/predicate consumers).
     - `f64`: `float64` register file — fuses `Float64` and `Bool` at full IEEE 53-bit double precision.
     - `i8`, `i16`, `i32`, `i64` and `u8`, `u16`, `u32`, `u64`: exact-width signed/unsigned integer register files (+ `Bool`), preserving exact 2's-complement / unsigned wraparound, width-clamped shifts, `BitCount`, `Clz`, bitwise ops, integer `Pow`/`Div`/`Rem`, signed vs. unsigned comparisons, `Where`, and `Clamp`.
     - Pure-`Bool` clusters use a compile-time `ElemVMDomainAny` wildcard so they merge freely into any typed neighbor domain (or execute standalone on `f32`).
   - Supports up to **12 external inputs**, **6 external outputs**, **12 inline 64-bit bit-encoded scalar constants** (including compile-time folded scalar const-exprs like `1 - beta1`, `1 - beta2`, `2 * l2`), **48 32-bit bytecode instructions**, and a **16-register thread-local register file** (`T r[16]`).
   - Each thread `i` executes `for (pc = 0; pc < prog.num_insts; ++pc)` with a `switch (op)` over unary (`Neg`, `Abs`, `Sign`, `Sqrt`, `Rsqrt`, `Exp`, `Expm1`, `Log`, `Log1p`, `Sin`, `Cos`, `Tanh`, `Sigmoid`, `Relu`, `Silu`, `Floor`, `Ceil`, `Round`, `Erf`, `LogicalNot`, `ToBool`, `IsFinite`, `IsNaN`, `BitwiseNot`, `BitCount`, `Clz`), binary (`Add`, `Sub`, `Mul`, `Div`, `Max`, `Min`, `Pow`, `Rem`, `Atan2`, `BitwiseAnd/Or/Xor`, `ShiftLeft`, `ShiftRightArithmetic`, `ShiftRightLogical`), comparison/logical (`Eq`, `Ne`, `Gt`, `Ge`, `Lt`, `Le`, `LogAnd`, `LogOr`, `LogXor`), ternary (`Where`, `Clamp`), and within-domain `ConvertDType` ops. Because `pc` and `op` depend only on `prog`, all 32 warp lanes take identical branches (**zero warp divergence**).
   - **5 Compact Input Broadcast Modes (`0=Full`, `1=Scalar`, `2=i/p1`, `3=i%p1`, `4=(i/p1)%p2`):** `BroadcastInDim` nodes feeding a cluster (e.g., PWL `[B, 1]` + `[1, K] -> [B, K]` and KAN `[1, M, 1] -> [B, M, K]`) are folded directly into `VM_OP_LOAD_INPUT` indexing with zero intermediate broadcast kernels or buffers.
   - **Race-Free Multi-Output In-Place Donation:** The bytecode compiler emits **all `VM_OP_STORE_OUTPUT` instructions strictly after all `VM_OP_LOAD_INPUT` and arithmetic instructions**, restricts in-place reuse to uniquely-owned `mode=0` (`Full`) inputs that never appear in a non-Full broadcast slot, and prefers each output's own ancestor `Parameter` so donated variables (`w`, `m1`, `m2`) keep identical `CUdeviceptr`s across steps (**100% CUDA Graph cache hit**).

2. **Compile-Time Cycle-Free DAG Clustering & Horizontal Multi-Tensor Batching (`compile_elem_vm.go`, priority 60):**
   - **Vertical + Sibling DAG Clustering:** Anchors each cluster at `execStep = max(memberIDs)` and merges same-shape, domain-compatible eligible nodes (both producer→consumer chains/diamonds and shared-input siblings like Adam's `m1'/m2'/w'` or PWL's `leftWeights/rightWeights`) whenever every external consumer/capture occurs strictly after `execStep` and linear-scan register allocation fits within the 16-register / 48-instruction budget. Pure `isConstExpr` nodes are skipped so `hoistConstExprsLocked` still evaluates them once at `Compile()` time.
   - **Horizontal Multi-Tensor Batching (`fused_multi_tensor_vm_<domain>`, up to 24 items/launch):** Groups independent small clusters (`N <= 65536`, modes `0/1`) sharing an identical `ElemVMProgram` into a single `ptx.ElemVMMultiBatch` (`2,224 bytes`, passed by value — zero H2D upload, 100% CUDA Graph capturable, binary-searched prefix-sum block ranges over heterogeneous tensor lengths) across all 10 domains. On `adult/demo`, **17 Adam variable updates (`238` IR ops) collapse into ONE single 21-block GPU launch** (`458` IR ops eliminated overall; `586` eliminated on `kan=true`).
   - **Multi-Stream Fork Integration (`exec_graph_fork.go`):** Marks non-scalar `fusedElemVM` and `fusedMultiElemVM` nodes as `isForkPurePTXOp` so fused AdamW/EMA tails overlap across fork streams `2..8` concurrently with backward convolutions on stream 0/1.

#### 3. Cross-Model Impact (RTX 5090, `CGO_ENABLED=0`)

| Benchmark | `cuda` (Before `ElemVM`) | **`cuda` (After `ElemVM`)** | `xla:cuda` | **`cuda` vs `xla:cuda`** | Notes |
|---|---:|---:|---:|---|---|
| **UCI Adult FNN (`train_steps=2_000`, `Loop` median)** | `399.1 µs` | **`286.8 µs`** (**1.39×**) | `317.7 µs` | **9.7% faster** (**1.11×**) | `cuda:nograph` `1,420 → 485 µs` (**2.93×**); `458` ops fused (`17` Adam vars in `1` launch); matching `86.89%` test acc |
| **UCI Adult FNN (`full step wall`: `ds.Iter + TrainStep + 50% D2H`)** | `423.8 µs` | **`313.5 µs`** (**1.35×**) | `374.7 µs` | **16.3% faster** (**1.20×**) | Warmup `108 ms` vs `1.4 s` (**13× faster**) |
| **UCI Adult KAN (`-set=kan=true`, `TrainStep`)** | `665.1 µs` | **`534.6 µs`** (**1.24×**) | `285.7 µs` | `1.87×` slower | `586` ops fused (`3` `MultiElemVM` + `64` `ElemVM`); remaining gap is `45` `Concat` writes + `46` `Slice`s + `16` `Transpose`s |
| **MNIST CNN `BS=32` (`train_steps=2_000`)** | `254.0 µs` *(orig `499.8 µs`)* | **`180.9 µs`** (**1.40×** / **2.76×** vs orig) | `395.5 µs` | **54.3% faster** (**2.19×**) | Matching accuracy (`92.72%`) |
| **FlowMatching U-Net (`train_steps=200 -eval=false`)** | `12.0 ms` *(orig `20.1 ms`)* | **`10.4 ms`** (**1.15×** / **1.93×** vs orig) | `11.7 ms` | **11.1% faster** (**1.13×**) | **Now beats `xla:cuda`!** Matching loss (`0.862` vs `0.879`), `1.0 GiB` vs `3.0 GiB` MaxRSS (**3× less RAM**) |

*(Remaining `adult/demo` opportunity for a future Step 2: `11` `Concatenate` nodes still emit `33` serial `strided_write` kernels (`45` on KAN) and `26` `Slice` nodes emit `26` serial `strided_copy` kernels (`46` on KAN) — adding `concat_multi` + `FuseSiblingSlices` would remove another ~45–65 kernel launches per step.)*

---

### Follow-Up 10: KAN Profiling & General Kernel Fixes (Fast Small/Warp `Reduce`, Zero-Copy Middle-Batch `DotGeneral`, `ElemVM` `MagicDivU32`, and CUDA Graph Donated-Batch Staging)

Investigating why `adult/demo -set=kan=true` scaled poorly with batch size (`540 µs` at `BS=128` → `1,109 µs` at `BS=1024`, vs `265 → 313 µs` on `xla:cuda`) and occasionally spiked to `~950 µs` mid-training revealed four general-purpose bottlenecks affecting all models:

1. **Fast `Reduce` Kernels for Small & Medium `redSize` (`kernels/gomlx/reduce.cu`, `exec_reduce.go`):**
   - Previously `execReduceInContext` launched one full 256-thread block per output element for every non-leading reduction, causing 91–98% idle threads and millions of wasted threads on `[N, 23] → [N]` (KAN B-spline backward) and middle-axis `[B, 4, 69] → [B, 69]` reductions (`26.2%` of total GPU time at `BS=1024`). Also `reduce_sum_leading_f32` split `gridY > 1` starting at `R = 64`, inserting redundant `MemsetD8Async` + `atomicAdd` nodes on `R = 128` reductions.
   - Added:
     - **Axis collapsing** in `execReduceInContext` + `rank == 0/1` fast path in `decode_base_off` (eliminating integer div/mod when kept axes collapse to 1).
     - **`reduce_warp_<f32|f16|bf16>`** (8 warps per 256-thread block, 1 warp/row, zero shared memory, zero `__syncthreads()`) for contiguous trailing `redSize ∈ [9..512]` (`outSize >= 8`).
     - **`reduce_small_<f32|f16|bf16|f64>`** (1 thread/output, zero `__syncthreads()`, coalesced across inner kept axes) for tiny trailing (`redSize <= 8`) and non-contiguous small (`redSize <= 64`, `outSize >= 32`) reductions.
     - Single-pass `gridY = 1` in `reduce_sum_leading_f32` for `R < 512` (eliminating 13 `MemsetD8Async` nodes/step on `BS=128`).
   - **Impact:** Cut `ReduceSum` GPU time at `BS=1024` **2.42×** (`436.0 → 179.9 ms`, `11.9 → 4.9 µs` avg).

2. **Zero-Copy Non-Leading Middle-Batch `DotGeneral` (`exec_dot.go`):**
   - Extended `execDotGeneralInContext` + `execCuBLASGemmStridedInContext` to detect middle-batch layouts (`lhs` `[M, B, K]` / `[K, B, M]`, `rhs` `[K, B, N]` / `[N, B, K]`) and pass native `ldA = B*K, strideA = K` (and symmetric `ldB`/`strideB`) directly to `cublasGemmStridedBatchedEx`, eliminating 4 temporary transpose allocations + 4 `strided_copy` launches per KAN step (up to `5.6 MiB` copied at `BS=1024`).

3. **Magic-Multiplier Unsigned 32-Bit Division in `ElemVM` (`internal/ptx/elem_vm_specs.go`, `compile_elem_vm.go`, `kernels/gomlx/elem_vm.cu`):**
   - Precomputed exact `MagicDivU32(d) -> (mul, shift)` reciprocals into `ElemVMProgram` (`536 bytes`) so `ELEM_VM_MODE_DIV`/`MOD`/`DIV_MOD` execute `fast_div_u32` via `__umulhi` (~4 cycles) instead of ~25-cycle runtime integer division.
   - *(Microarchitecture note: we also tested replacing `T r[16]` with 16 explicit scalar fields `v0..v15` via switch-muxed `get`/`set` to eliminate `.local` memory; it was 7–9% **slower** (`491 → 526 µs` at `BS=128`, `822 → 895 µs` at `BS=1024`) and 66% larger PTX because `float r[16]` stays 100% resident in L1 cache while 3× 16-way switch muxes per instruction increase register pressure and branch overhead. Reverted to `T r[16]`.)*

4. **CUDA Graph Adaptive Staging Fix for Read-Only Donated Batch Inputs (`exec_cudagraph.go`):**
   - GoMLX's `train.Trainer` marks freshly yielded dataset batch tensors (`continuous`, `weights`, `labels`) with `donate=true` even though they are read-only inputs (not returned in-place as `outSourceDonatedInput`). Previously, `exec_cudagraph.go` skipped adaptive staging promotion for *all* `donate=true` inputs, causing intermittent `cuGraphExecUpdate_v2` full graph re-captures (`~400 µs` spikes, jumping median `adult/demo` KAN from `~517 µs` to `928–958 µs`) whenever the stream-ordered memory pool returned a new batch pointer.
   - Restricted the non-staging exemption strictly to `outSourceDonatedInput` parameters (weights, optimizer state, KV caches), allowing read-only donated batch inputs (`<= 4 MiB`) to promote cleanly to staged arena slots.

#### Results (RTX 5090, `CGO_ENABLED=0`)

| Benchmark | Before Follow-Up 10 | **After Follow-Up 10** | `xla:cuda` | Notes |
|---|---:|---:|---:|---|
| **`adult/demo` KAN `BS=128` (`Loop` median)** | `565–576 µs` *(spiked to `958 µs`)* | **`517.7 µs`** *(rock-steady)* | `392–397 µs` | **Zero spikes; `831` vs `738` steps/s wall time** (faster total 2K-step time due to `86 ms` vs `1.4 s` warmup) |
| **`adult/demo` KAN `BS=128` (`model.Exec` donated)** | `540.1 µs` | **`491.0 µs`** (**-49 µs**) | `265.0 µs` | Pure `Execute` `595.4 → 534.6 µs` |
| **`adult/demo` KAN `BS=1024` (`model.Exec` donated)** | `1,109.2 µs` | **`822.6 µs`** (**1.35×**, **-287 µs**) | `312.7 µs` | Pure `Execute` `1,157.7 → 869.4 µs` (**1.33×**); `ReduceSum` **2.42×** faster |
| **`adult/demo` FNN `BS=128` (`model.Exec` donated)** | `286 µs` | **`267.0 µs`** (**-19 µs**) | `~318 µs` | Full `adult/demo` `287.7 µs` |

*(Remaining KAN gap vs `xla:cuda`: `46` `Slice`s + `17` `Concatenate`s (`45` `strided_write` launches) + `10` `Pad`s + `16` `Transpose`s, plus `[B*69, 23]` Cox-de Boor B-spline intermediate round-trips across 7 `ElemVM`s and 8 `ElemVM → ReduceSum` pairs — next natural wins are `concat_multi` + `FuseSiblingSlices` and/or fused `ElemVM → trailing ReduceSum`.)*

---

### Follow-Up 11: Multi-Input `Concatenate` (`concat_multi`) & Compile-Time `FuseSiblingSlices` (`split_multi`) Across All 15 GoMLX DTypes (2026-12-02)

#### Problem
Every `Concatenate` previously issued `K` separate `strided_write` kernels (one per operand), and sibling `Slice` operations reading the same source tensor along the same axis (e.g., splitting a batch of categorical/numerical features, splitting concatenated gradients in `ConcatenateVJP`, or overlapping KAN B-spline windows `0:22` / `1:23`) each launched a separate `strided_copy` kernel. On UCI Adult KAN (`BS=128`), `Slice` + `Concatenate` alone accounted for **46 + 45 = 91** kernel launches per training step (and **26 + 33 = 59** on FNN).

#### Implementation
Because `Concatenate` and `Slice` are pure byte-copying operations, **all 15 GoMLX dtypes** map to just **5 element byte widths** (`1, 2, 4, 8, 16` bytes: `Bool/Int8/Uint8`, `Float16/BFloat16/Int16/Uint16`, `Float32/Int32/Uint32`, `Float64/Int64/Uint64/Complex64`, `Complex128`):
1. **`concat_multi_b<1|2|4|8|16>` (`kernels/gomlx/shape.cu`, `internal/ptx/shape_specs.go`, `exec_shape.go`):**
   - Single-kernel multi-input `Concatenate` handling up to `ptx.ConcatMultiMaxInputs = 24` inputs per launch via by-value `ptx.ConcatMultiSpec` (416 B), with automatic chunking for `> 24` inputs, single-non-empty-operand D2D copy fast path, `outer == 1` division-free fast path, 32-bit `u / w` fast path, and automatic alignment-safe 16/8/4/2-byte vectorization (upgrading e.g. aligned `Float32`/`Float16`/`Uint8` rows to 16-byte `double2` loads/stores). Works for both static and dynamic shapes.
2. **`FuseSiblingSlices` compile-time IR pass & `split_multi_b<1|2|4|8|16>` (`compile_shape_opt.go`, `compile_opt.go`, `builder.go`, `graph_arena.go`, `exec_cudagraph.go`, `exec_graph_fork.go`, `executable.go`):**
   - Priority `55` pass grouping 2+ live, non-constant, non-contiguous single-axis unit-stride sibling `Slice` nodes sharing `(srcID, sliceAxis)`.
   - Zero-copy contiguous slices (`contiguousSliceByteOffset`) are never fused (preserving 0-kernel views).
   - Anchored at the **earliest** sibling `leadID = outIDs[0]`: because `src.id < leadID <= outIDs[k] < consumerID`, anchoring at `outIDs[0]` is unconditionally cycle-free even when consumers (like `Gather` or `Mul`) are interleaved between sibling `Slice` nodes, and handles partitioned, gapped, and overlapping slices generically in chunks of up to `ptx.SliceMultiMaxOutputs = 24` via by-value `ptx.SliceMultiSpec` (608 B) with automatic 16/8/4/2-byte vectorization.

#### Results (RTX 5090, `adult/demo`, `train_steps=2_000`)
- On Adult KAN (`BS=128`), `Slice` kernel launches dropped from **46 → 15/step** (`-31`) and `Concatenate` launches from **45 → 17/step** (`-28`), cutting **59 kernel launches/step** and halving `Slice + Concatenate` GPU time.

| Workload | Before (`27600bc`) | After (`concat_multi` + `split_multi`) | Speedup |
| :--- | :---: | :---: | :---: |
| Adult KAN `BS=128` (`adult/demo` median step) | `517.7 µs` (`831 steps/s`) | **`474.7 µs` (`997 steps/s`)** | **1.09×** (`-43.0 µs`) |
| Adult KAN `BS=128` (`model.Exec` donated) | `491.0 µs` | **`447.7 µs`** | **1.10×** (`-43.3 µs`) |
| Adult KAN `BS=1024` (`model.Exec` donated) | `822.6 µs` | **`772.8 µs`** | **1.06×** (`-49.8 µs`) |
| Adult FNN `BS=128` (`adult/demo` median step) | `287.7–293.9 µs` | **`259.8 µs`** (`xla:cuda`: `317.7 µs`) | **1.12×** (**22% faster than `xla:cuda`**) |
| Adult FNN `BS=128` (`model.Exec` donated) | `267.0 µs` | **`234.0 µs`** | **1.14×** (`-33.0 µs`) |

Unit tests in `shape_multi_test.go` and `internal/ptx/ptx_test.go` verify all 15 GoMLX dtypes, unaligned vs. 16-byte vectorized paths, multi-chunking (`> 24`), empty operands, dynamic shapes, partitioned/gapped/overlapping/interleaved slices, zero-copy guard, and CUDA Graph capture/replay (passing under both `CGO_ENABLED=0` and `-race`).

---

### Follow-Up 12: Generic Fused `ElemVM → Reduce` Across All 13 Non-Complex DTypes & All 10 Reduction Ops

After Follow-Up 11 (`concat_multi` + `FuseSiblingSlices`), UCI Adult KAN still executed **39 separate `ReduceSum` kernels per step**, 37 of which were directly fed by an `ElemVM` cluster or standalone elementwise op (e.g., B-spline backward `[8832, 23] → [8832]`, gradient reductions `[B, 4, 69] → [4, 69]` and `[B, 52] → [52]`, and L1/L2 regularizers `Abs(w)` / `Mul(w, w) → ()`). Each pair materialized its intermediate tensor to VRAM only to immediately reduce it in the next kernel launch.

#### Architecture & Implemented Changes

1. **Shared Register-VM Core Header (`kernels/gomlx/elem_vm_core.cuh`, `kernels/gomlx/elem_vm.cu`):**
   - Extracted the complete 10-domain register-VM interpreter (`ElemVMProgram`, `ElemVMPtrs`, `elem_vm_exec_{f32,f64,int}`) into `elem_vm_core.cuh` parameterized by `template <typename Resolver, bool RET_REG = false>` so `elem_vm.cu` and `elem_vm_reduce.cu` share one single interpreter with zero duplication. When `RET_REG == true`, `elem_vm_exec_*` executes the DAG, writes any escaping side outputs via `VM_OP_STORE_OUTPUT`, and returns `r[ret_reg]` directly into the reduction accumulator without materializing the reduced tensor to VRAM.
2. **Four Specialized Fused `ElemVM → Reduce` Geometries (`kernels/gomlx/elem_vm_reduce.cu`, lazy-loaded `ptx.ModuleElemVMReduce`):**
   - Covers **all 10 ElemVM domains (all 13 non-complex GoMLX dtypes: `Float32`, `Float16`, `BFloat16`, `Float64`, `Int8/16/32/64`, `Uint8/16/32/64`, `Bool`)** and **all 10 `Reduce*` ops** (`Sum`, `Product`, `Max`, `Min`, `BitwiseAnd/Or/Xor`, `LogicalAnd/Or/Xor`) with exact NaN propagation on float `Max`/`Min` and zero register spills (`30–46` registers across all `f32` kernels):
     - **`fused_elem_vm_reduce_small_<dom>`**: thread-per-output (`256` threads/block, zero smem / `__syncthreads()`) for tiny low-instruction reductions (`redSize <= 4`, `outSize >= 32`, `NumInsts <= 6`), 100% coalesced across `out_idx`.
     - **`fused_elem_vm_reduce_warp_<dom>`**: loop-free warp-per-output (`8` warps/block, `32` registers = 100% occupancy, zero smem / `__syncthreads()`, fast-path `RED_SUM` warp butterfly shuffle) for `redSize <= 32` and `outSize >= 8` — executes 1 single VM evaluation per lane with zero loop overhead.
     - **`fused_elem_vm_reduce_block_<dom>`**: block-per-output with dynamic `blockDim.x ∈ {64, 128, 256}` (matched to `redSize` so `redSize <= 64` uses 2 warps, `<= 128` uses 4 warps, `> 128` uses 8 warps — 1 VM eval per thread up to `redSize = 256` with a single `__syncthreads()`).
     - **`fused_elem_vm_reduce_all_<dom>`** (`f32`, `f64`, `i32`, `u32`, `i64`, `u64`): multi-block full `RED_SUM` via `MemsetD8Async(0)` + `atomicAdd` (`gridX = min(256, ceil(N / 256))`, `30` registers), saturating all SMs on large scalar reductions (e.g., L1/L2 weight norms `[69, 4, 20] → ()` and full batch losses) instead of serializing on a single SM.
3. **Compile-Time `FuseElemVMReduce` Pass (`internal/passes/fuse_elem_vm_reduce.go`, priority 58):**
   - Runs immediately after `FuseElementwiseSubgraphs` (priority 60), handling both **Case A** (fusing an existing multi-op `FusedElemVM` cluster into its consuming `Reduce*`, stripping the reduced intermediate's `VM_OP_STORE_OUTPUT` while keeping any other escaping side outputs) and **Case B** (compiling a standalone single elementwise op such as `Abs(w)` or `Mul(w, w)` directly into a `FusedElemVMReduce` node).
   - Multi-block atomic `RED_SUM` full reductions are uncapped; non-atomic `outSize < 8` reductions are capped at `redSize <= 512` to prevent single-SM serialization.
4. **Multi-Stream CUDA Graph Fork Support (`exec_graph_fork.go`, `graph_arena.go`, `exec_cudagraph.go`, `executable.go`):**
   - Enabled `fusedElemVMReduce` in `isForkPurePTXOp` and added `feedsHeavy` propagation across all outputs of multi-output fused ops (`fusedElemVM`, `fusedMultiElemVM`, `fusedElemVMReduce`, `fusedMultiDense`, `fusedMultiSlice`), so independent backward weight-gradient reductions and optimizer tails continue forking concurrently across auxiliary CUDA Graph streams.

#### RTX 5090 Benchmark Results (UCI Adult KAN & FNN)

| Benchmark | Before (`5022888`) | After (`FuseElemVMReduce`) | Speedup | Notes |
|---|---:|---:|---:|---|
| **Adult KAN `BS=128`** (`model.Exec`, donated) | `447.8 µs` | **`424.1 µs`** | **-23.7 µs (-5.3%)** | `37/39` `ReduceSum`s fused (`396 → 359` ops/step) |
| **Adult KAN `BS=128`** (pure `Execute`, noDonate) | `491.9 µs` | **`467.2 µs`** | **-24.7 µs (-5.0%)** | `adult/demo` 5k steps: **`1,466 steps/s`** (`86.23%` test acc) |
| **Adult KAN `BS=1024`** (`model.Exec`, donated) | `773.3 µs` | **`767.7 µs`** | **-5.6 µs (-0.7%)** | `34/39` `ReduceSum`s fused; pure `Execute` `820.9 → 814.0 µs` |
| **Adult FNN `BS=128`** (`model.Exec`, donated) | `234.0 µs` | **`219.9 µs`** | **-14.1 µs (-6.0%)** | `16` `ElemVMReduce` nodes; **within 1.8% of `xla:cuda` (`215.9 µs`)**; `adult/demo` 5k steps: **`2,266 steps/s`** (`87.18%` test acc) |

Unit tests in `elem_vm_reduce_test.go` (~300 subtests) verify all 13 non-complex GoMLX dtypes, all 10 reduction ops, all 4 kernel geometries (`small`, `warp`, dynamic `64/128/256` `block`, and multi-block atomic `all`), middle-axis & multi-axis reductions, NaN propagation, standalone single-op fusion, escaping side outputs (`keepSrcAsSideOut` false & true), and CUDA Graph capture/replay (passing under both `CGO_ENABLED=0` and `-race`).

---

### Follow-Up 13 (Investigation): `Qwen/Qwen3.5-4B` Batch Embedding Gap vs. `xla:cuda` (2026-12-03)

#### 1. Benchmark & Head-to-Head Measurements (RTX 5090 `sm_120`)

Command:
```bash
GOEXPERIMENT=simd GOMLX_BACKEND=cuda go run github.com/gomlx/go-huggingface/examples/msmarco/benchmark_embed/ \
  -bucket=4192 -model 'Qwen/Qwen3.5-4B' -limit 200 -num_embedders=2 -warmup -dynamic=false
```

| Backend | Warmup (10 shapes) | Benchmark Wall Time | Passages/s | Tokens/s (Non-Pad) | CPU Time (`~Cores`) | Max RSS |
|---|---:|---:|---:|---:|---:|---:|
| **`cuda`** (Graphs, `streams=2`) | **`3.3 s`** (**27.6× faster**) | `17.6 s` | `114 items/s` | `12.0K` (`8.7K`) | `35.9 s` (`2.0`) | **`5.3 GiB`** |
| **`cuda:nograph`** (`streams=2`) | **`3.3 s`** | `17.4 s` | `115 items/s` | `12.1K` (`8.8K`) | `36.2 s` (`2.1`) | **`5.3 GiB`** |
| **`xla:cuda`** (PJRT `v0.116`) | `1m 31s` | **`10.4 s`** | **`192 items/s`** | **`20.2K`** (`14.7K`) | `2.7 s` (`0.3`) | `8.5 GiB` |

`cuda` is **`1.69×` slower** steady-state than `xla:cuda` (`17.6 s` vs `10.4 s`, `+7.2 s` across ~51 batches), while `cuda:nograph` matches `cuda` (`17.4 s`), confirming the slowdown is GPU kernel/bandwidth overhead rather than CPU launch latency.

#### 2. Per-Shape Steady-State Comparison (Single Embedder, Warmed Up)

| Shape `[B, S]` | Tokens | DeltaNet Chunks | `cuda` Steady | `xla:cuda` Steady | Gap (`cuda - xla`) | Ratio |
|---|---:|---|---:|---:|---:|---:|
| `[524, 8]` | 4,192 | 1 (no `While`) | `270.22 ms` | `171.00 ms` | **`+99.22 ms`** | `1.58×` |
| `[131, 32]` | 4,192 | 1 (no `While`) | `268.02 ms` | `174.79 ms` | **`+93.23 ms`** | `1.53×` |
| `[65, 64]` | 4,160 | 1 (no `While`) | `273.20 ms` | `174.94 ms` | **`+98.26 ms`** | `1.56×` |
| `[43, 96]` | 4,128 *(padded 5,504)* | 2 (`While`) | `412.61 ms` | `232.66 ms` | **`+179.95 ms`** | `1.77×` |
| `[32, 128]` | 4,096 | 2 (`While`) | `350.99 ms` | `210.81 ms` | **`+140.18 ms`** | `1.66×` |
| `[16, 256]` | 4,096 | 4 (`While`) | `350.49 ms` | `203.70 ms` | **`+146.79 ms`** | `1.72×` |

In the `-limit 200` run (50 timed batches), **66%** of batches (`33/50`) have `seqLen > 64` (multi-chunk `While` shapes) and **38%** (`19/50`) require chunk-alignment padding (`[43, 96]`, `[87, 48]`, `[174, 24]`).

#### 3. Key Finding: BF16 GEMMs Are Already at Hardware Peak — 100% of the Gap Is in the 24 Gated DeltaNet Layers

Qwen3.5-4B has 32 layers: **24 `linear_attention` (Gated DeltaNet)** layers and **8 `full_attention`** layers. Granular CUDA event profiling shows:
- **Dense BF16 GEMMs (`134.5 ms/batch`, identical across all shapes):** `FusedGatedDense` (`56.4 ms`, 32 calls) + `FusedDense` (`39.1 ms`, 64 calls) + `FusedMultiDense` (`38.9 ms`, 32 calls) deliver **`~222 TFLOPs/s`** effective (`29.9 TFLOPs / 134.5 ms`, including `fused_glu_act_vec8_bf16` and `fused_split_multi_nobias_b16`) — right on par with `xla:cuda`.
- **Full attention (`8` layers):** Only `0.9–1.7 ms/batch` in `FusedScaledDotProductAttention` and `1.2 ms/batch` in `FusedRoPE`.
- **Non-GEMM DeltaNet overhead:** Subtracting `~134 ms` of BF16 GEMMs from `xla:cuda`'s `171–233 ms` leaves **`~37–41 ms`** (1-chunk) and **`~70–99 ms`** (multi-chunk) for all non-GEMM ops on `xla:cuda`, vs **`~130–139 ms`** (`3.3×` slower) and **`~217–285 ms`** (`2.9–3.1×` slower) on `cuda`.

#### 4. Root Causes Ranked by Measured Impact

1. **1D Depthwise `ConvGeneral` (`ChannelGroupCount = 8192`) Routed Through Uncoalesced 520 MiB `im2col_b4` + 8,192-Batch cuBLAS GEMM (`45.5–48.9 ms/batch` on 100% of batches; 11.1–18.7% of total GPU time):**
   - Each of the 24 DeltaNet layers runs `CausalDepthwiseConv1D` (`gomlx/ml/layers/attention/linear/ops.go`) as `ConvGeneral` on `Float32[B, S+3, 8192] * Float32[4, 1, 8192]` (`cg = 8192`).
   - Because `tryExecConv2DNHWCInContext` only handles rank-4 `cg == 1`, `execConvGeneralInContext` falls into `execConvIm2ColGEMMInContext` (`exec_conv.go:474`), allocating **`520 MiB` `colBuf` (`[8192, 4160, 4]`) + `130 MiB` `gemmOut` (`[8192, 4160, 1]`) = `650 MiB` scratch per layer**:
     - `im2col_b4`: **`0.815 ms/layer`** (64-bit div/mod + 100% uncoalesced stride-8192 channel reads).
     - `cublasGemmStridedBatchedEx(batch=8192, M=4160, N=1, K=4)`: **`0.773 ms/layer`**.
     - `strided_copy` transpose `[8192, 4160] → [B, S, 8192]`: **`0.371 ms/layer`**.
     - Total: **`1.96 ms/layer` × 24 = `45.5–48.9 ms/batch`**.
   - **Fix opportunity (`~43–45 ms/batch` saved on every batch):** Add a direct 1D channels-last depthwise conv kernel (`out[b,s,c] = sum_k in[b,s+k,c]*w[k,c]`, 100% coalesced across `c`, 128-bit `float4`/BF16 vectorized, zero scratch → `~0.15 ms/layer` = `~3.6 ms/batch`).

2. **`While::Gather` on Axis-0 Contiguous Slices (`44.2–59.2 ms/batch` on multi-chunk shapes; 66% of batches, 12.4–14.1% of total GPU time):**
   - For `seqLen > 64`, `coreChunked` (`gomlx/ml/layers/attention/linear/core.go:469`) transposes 6 chunked tensors to `[numChunks, B, H, C, D]` and runs `Gather(tensor, idx)` inside a `While` loop (`192–384` calls/batch on `[B, 32, 64, 128]` + `48–96` calls on `[B, 32, 64, 64]`).
   - `execGatherInContext` (`exec_shape.go:706`, `gather_b4` in `kernels/gomlx/shape.cu:327`) executes a **scalar 64-bit modulo/division loop per float32 element** (`5` rounds of 64-bit `%`/`/` per element), achieving only `~250 GB/s` (`204–273 µs` per call → **`44.2 ms` on `[32, 128]`, `45.3 ms` on `[16, 256]`, `59.0 ms` on `[43, 96]`**).
   - Yet `Gather` on axis 0 with a scalar index (`collapsedSliceAxes=[0], startIndexMap=[0]`, full inner slices) is a **contiguous byte slice** (`offset = idx * innerBytes`).
   - **Fix opportunity (`~44–59 ms/batch` on multi-chunk shapes):** (a) Add a fast path in `execGatherInContext` returning a **zero-copy sub-buffer view** when `startIndices` is a host-cached scalar int (tracking `idx` on host across `While` iterations!) or a vectorized 128-bit / `MemcpyDtoDAsync` slice kernel otherwise; (b) consider unrolling static small `numChunks` (`<= 4–8`) or eliminating `While` host-syncs, which also recovers CUDA Graph capture (`[cudagraph] "main" not capturable: op While`) and removes `10.0–15.1 ms/batch` of axis-0 `Transpose`s.

3. **Unvectorized Scalar `FusedElemVM` & Two-Pass `FusedElemVMReduce` on Large 17M–34M-Element Tensors (`32.0–47.0 ms/batch`; 11–12% of total GPU time):**
   - `fused_elem_vm_f32` (`kernels/gomlx/elem_vm.cu`) executes **1 scalar element/thread** through a runtime `for (pc) switch (op)` loop over a thread-local `float r[16]` array (built for tiny `<= 64 KiB` launch-bound tabular tensors). On Qwen3.5-4B's huge `8.5M–34M`-element (`34–136 MB`) DeltaNet tensors, it runs at `400–850 GB/s` (`2–4×` below RTX 5090 bandwidth), taking **`22.7 ms`** (`[65, 64]`), **`32.0 ms`** (`[32, 128]`, incl. `7.7 ms` `While::FusedElemVM(6)` on `[B, 32, 128, 128]`), and **`37.8 ms`** (`[43, 96]`, incl. `10.3 ms` `While::FusedElemVM(6)`).
   - In addition, `L2NormLastAxis` (`q`, `k`) and `RMSNormGated` (`coreOut`) decompose into `Square → ReduceSum/Mean(-1)` (`FusedElemVMReduce`: `72` calls × `127 µs` = **`9.2 ms/batch`**, reading `68 MB` at `530 GB/s`) followed by a second `FusedElemVM(6/8)` pass reading `68 MB` a **second time** (`7.2 ms` + `FusedActMul` `2.1 ms` + `Mul` `1.7 ms` = **`~20.2 ms/batch`** for 72 `D=128` norm passes).
   - **Fix opportunity (`~15–25 ms/batch`):** (a) Add a vectorized 4-element-per-thread (`float4`/`uint4`) `ElemVM` path for contiguous large tensors (`N >= 65536`, mode-0/scalar/aligned inputs); (b) fuse `L2Norm` and `RMSNormGated` into single-pass warp-per-row `float4` kernels (32 lanes × `float4` = 128 floats in registers, 0 smem, 0 `__syncthreads()`, 1 read of `x` → `~5–6 ms/batch` vs `~20 ms/batch`).

4. **`While::DynamicUpdateSlice` Non-Donated Full Buffer Copy + Scalar 64-Bit Kernel (`6.4–9.7 ms/batch` on multi-chunk shapes):**
   - `execWhileInContext` (`exec_controlflow.go:103`) passes **`donate = nil`** to `execFuncInContext(bodyCF, state, nil, ...)`, even though `state` is freed immediately on line 104!
   - As a result, `DynamicUpdateSlice(outBuf, chunkOut, [idx, 0, 0, 0, 0])` can never reuse `outBuf` in-place: every chunk iteration allocates a fresh `[numChunks, B, H, C, Dv]` buffer (`67–90 MB`), runs a full `MemcpyDtoDAsync` copy of `outBuf`, and launches scalar 64-bit div/mod `dynamic_update_slice_b4` (`101–185 µs` → **`6.4 ms` on `[32, 128]`, `8.9 ms` on `[43, 96]`, `9.7 ms` on `[16, 256]`**).
   - **Fix opportunity (`~6–9 ms/batch`):** Pass `donate = stateOwned` into `bodyCF` (respecting `consumedDonate` in `freeOwnedState`) and add a contiguous axis-0 `MemcpyDtoDAsync` / vectorized fast path in `execDynamicUpdateSliceInContext`.

5. **Scalar `ConvertDType` Routing `BF16 ↔ F32` Through `FP64` (`double`) (`8.0–9.4 ms/batch` on 100% of batches):**
   - `convert_dtype` (`kernels/gomlx/convert.cu:91-120`) converts all floating-point pairs via `double` (`bf16 → f32 → double → f32 → bf16`) at **1 element/thread** — hitting consumer RTX 5090's **1/64× FP64 throughput** across 96 large BF16↔F32 casts/batch (`[B, S+3, 8192]` before `Conv1D`: `3.3–4.6 ms`; `q, k, v` `[B, S, 32, 128]`: `3.3 ms`; `coreOut` back to BF16: `1.3 ms`).
   - **Fix opportunity (`~6–7 ms/batch`):** Add dedicated 128-bit vectorized `convert_bf16_to_f32_vec` / `convert_f32_to_bf16_vec` (and `f16 ↔ f32`) kernels with zero `double` instructions (and let the direct 1D depthwise conv kernel read BF16 directly, eliminating the `3.4 ms` pre-conv cast altogether).

6. **Scalar 64-Bit `Pad` Kernel on Chunk-Padded Shapes (`13.4 ms/batch` on `[43, 96]`; 38% of batches):**
   - `pad_b4` (`kernels/gomlx/shape.cu:236`) runs scalar 4-byte writes with 64-bit `%`/`/` per axis (no axis collapsing, no 32-bit fast path, no 128-bit vectorization), taking `186.7 µs` × 72 calls = **`13.44 ms/batch`** on `[43, 96]` (vs `~3.5 ms` at bandwidth).
   - **Fix opportunity (`~10 ms/batch` on padded shapes):** Collapse contiguous non-padded trailing axes in `execPadWithConfigInContext` + 32-bit div/mod + 128-bit `double2` vectorization (matching `collapseAndVectorizeStridedSpec`).

7. **Secondary Contributors & CPU Spin-Wait Accounting:**
   - **Axis-0 `Transpose`s for `While` (`10.0–15.1 ms/batch`) & BSHD↔BHSD `Transpose` (`7.0 ms/batch`):** Multi-chunk `While` adds 7 transposes (`[B, H, N, C, D] ↔ [N, B, H, C, D]`) per layer (`10.0 ms` on `[32, 128]`, `15.1 ms` on `[43, 96]`).
   - **Tiny batched `DotGeneral`s in `invertUnitLowerTriangular` (`3.4–5.4 ms/batch`):** `144` calls/batch of `[B, 32, N, 4, 16, 16]` (8,320 tiny 16×16 GEMMs) or `[524, 32, 1, 8, 8]` (16,768 tiny 8×8 GEMMs) via cuBLAS.
   - **Why `cuda` shows `35.9 s` CPU time (`~2.0` cores) vs `xla:cuda`'s `2.7 s` (`0.3` cores):** `RetainDeviceContext` (`internal/driver/context.go:47`) retains the primary CUDA context with default `CU_CTX_SCHED_AUTO` (spin-wait), so both embedder threads busy-spin inside `cuStreamSynchronize` (`2 × 17.6 s ≈ 35.2 s`). This does not bottleneck GPU throughput on multi-core CPUs, but explains the 13× higher CPU time metric.

#### 5. Projected Impact

Fixing just the top 5 pure-backend bottlenecks — **(1) direct 1D depthwise `ConvGeneral` (`-44 ms`), (2) zero-copy/fast axis-0 `Gather` (`-45 ms` on `While` shapes), (3) `While` state donation + fast axis-0 `DynamicUpdateSlice` (`-8 ms` on `While` shapes), (4) vectorized FP32-only `ConvertDType` BF16↔F32 (`-6 ms`), (5) vectorized `Pad` (`-10 ms` on padded shapes)** — plus **(6) vectorized `ElemVM` / single-pass `L2Norm` & `RMSNormGated` (`-15–20 ms`)** eliminates **`~70–130 ms/batch`** across shapes, closing virtually the entire `17.6 s → ~10.4 s` gap vs. `xla:cuda` (while preserving `cuda`'s **27× faster warmup** and **1.6× lower RSS**).

#### 6. Implemented Optimizations (Items 1–5) & Measured Results

All 5 general-purpose backend optimizations were implemented across all applicable GoMLX data types:

1. **Direct 1D Depthwise Channels-Last `ConvGeneral` (`kernels/gomlx/conv_pool_bn.cu`, `internal/ptx/conv_specs.go`, `exec_conv.go`):**
   - Added `conv1d_depthwise_<f32|f64|f16|bf16>` (general coalesced kernel handling arbitrary channel count, kernel layout `[K, 1, C]` or `[C, 1, K]`, strides, padding, input/kernel dilations) and 128-bit vectorized `conv1d_depthwise_vec4_f32`, `conv1d_depthwise_vec2_f64`, `conv1d_depthwise_vec8_f16`, and `conv1d_depthwise_vec8_bf16` (zero scratch, zero `im2col`, zero cuBLAS).
   - **Impact on `[43, 96]`:** `ConvGeneral` dropped **`1,947.2 µs → 181.7 µs`** (**10.7× faster**, `46.73 → 4.36 ms/batch`, saving **`42.4 ms/batch`** and `650 MiB` scratch/layer).
2. **Contiguous Axis-0 `Gather` Fast Paths & Host-Scalar Bool Propagation (`kernels/gomlx/shape.cu`, `exec_shape.go`, `executable.go`, `exec_dynamic.go`, `buffer.go`, `exec_cudagraph.go`):**
   - Added **Tier 1 zero-copy sub-buffer view** when `startIndices` is a host-cached scalar/1-element integer (`hasHostScalarInt`), preserving `hasHostScalarInt` across `Reshape(() ↔ [1])` (`addByteOffset == 0 && newShape.Size() == 1`) so GoMLX `graph.Gather`'s `ExpandDims(idx, -1)` hits the zero-copy path inside `While` loops (`0.00 ms` GPU time).
   - Added **Tier 2 vectorized `gather_axis0_b<1|2|4|8|16>`** (all 15 GoMLX dtypes, automatic 16/8/4/2-byte alignment-safe vectorization, zero div/mod) for GPU-resident runtime indices and CUDA Graphs.
   - Added `hasHostScalarBool` propagation for scalar integer comparisons and boolean ops so `While` loop conditions (`LessThan(idx, numChunks)`) evaluate without per-iteration `StreamSynchronize` stalls.
3. **`While` State Donation & Fast Contiguous Axis-0 `DynamicUpdateSlice` (`exec_controlflow.go`, `executable.go`, `exec_shape.go`, `kernels/gomlx/shape.cu`):**
   - Transferred uniquely-owned dead `While` init buffers into `execWhileInContext` and passed per-slot `donate`/`consumedDonate` (with duplicate-buffer and capture-aliasing guards) into `bodyCF`, allowing `DynamicUpdateSlice` and recurrent state updates to overwrite buffers in-place starting on iteration 0.
   - Added fast contiguous axis-0 `DynamicUpdateSlice` (all 15 GoMLX dtypes): direct `MemcpyDtoDAsync` when `start0` is host-cached, and vectorized `dynamic_update_slice_axis0_b<1|2|4|8|16>` for GPU-resident indices.
   - **Combined `While` Impact on `[43, 96]`:** `While` dropped **`105.44 → 35.76 ms/batch`** (**2.95× faster**, **`-69.7 ms/batch`**; Tier 2 alone saved `55.1 ms`, and preserving `hasHostScalarInt` across `ExpandDims(idx, -1)` saved another `14.6 ms` via zero-copy views).
4. **Vectorized 128-Bit & FP32-Path `ConvertDType` (`kernels/gomlx/convert.cu`, `exec_elementwise.go`):**
   - Added 128-bit `vec8` kernels (`convert_{bf16,f16}_to_f32_vec8`, `convert_f32_to_{bf16,f16}_vec8`, `convert_{bf16_to_f16,f16_to_bf16}_vec8`) plus a lossless pure-FP32 path in general `convert_dtype` (avoiding 1/64× FP64 `double` for all `{Bool, I8/16, U8/16, F16, BF16, F32}` pairs and `I32/U32 ↔ F32`), saturating **`~1,700 GB/s`** (95% of RTX 5090 peak memory bandwidth; `24.08 → 21.73 ms` / 3 runs on `[43, 96]`).
5. **Axis-Collapsed 32-Bit & 128-Bit Vectorized `Pad` (`kernels/gomlx/shape.cu`, `exec_shape.go`):**
   - Added `collapseAndVectorizePadSpec` merging adjacent unpadded axes, 32-bit `n <= 0xFFFFFFFF` div/mod + `interior_step == 1` fast paths in `pad_b<1|2|4|8|16>`, and 128-bit `pad_vec16_b<1|2|4|8>` covering all 15 GoMLX dtypes.
   - **Impact on `[43, 96]`:** `Pad` dropped **`114.2 → 64.7 µs`** (**1.77× faster**, `13.71 → 7.77 ms/batch`, reaching ~1,460 GB/s = 82% of peak bandwidth).

##### End-to-End & Per-Shape Results (`Qwen/Qwen3.5-4B`, RTX 5090 `sm_120`)

- **Full `benchmark_embed` (`-limit 200 -num_embedders=2 -warmup -dynamic=false`):**
  - `cuda` wall time: **`17.6 s → 13.2 s`** (**1.33× faster**, **`-4.4 s`**), throughput **`114 → 152 items/s`** (`12.0K → 16.0K tokens/s`, `8.7K → 11.6K non-pad tokens/s`, mid-run steady `165–169 items/s`), warmup **`3.3 s → 2.7 s`** (**34× faster** than `xla:cuda`'s `1m 31s`), Max RSS **`5.3 GiB`** (vs `8.5 GiB`).
  - Gap vs `xla:cuda` (`10.4 s`, `192 items/s`) shrunk from **`1.69×` (`+7.2 s`) → `1.27×` (`+2.8 s`)** (**61% of the gap eliminated**).
  - Numerical parity vs `xla:cuda` (`-limit 10 -test_backend=xla:cuda`, 100 passages): mean cosine distance **`9.40e-05`** (`cos = 0.99991`, max `4.49e-04`).

| Shape `[B, S]` | `cuda` Before | **`cuda` After (Items 1–5)** | Speedup (`Δ ms`) | `xla:cuda` | Remaining Ratio |
|---|---:|---:|---:|---:|---:|
| `[524, 8]` | `270.22 ms` | **`214.17 ms`** | **`1.26×` (`-56.05 ms`)** | `171.00 ms` | `1.25×` |
| `[131, 32]` | `268.02 ms` | **`211.41 ms`** | **`1.27×` (`-56.61 ms`)** | `174.79 ms` | `1.21×` |
| `[65, 64]` | `273.20 ms` | **`215.74 ms`** | **`1.27×` (`-57.46 ms`)** | `174.94 ms` | `1.23×` |
| `[43, 96]` | `412.61 ms` | **`295.74 ms`** | **`1.40×` (`-116.87 ms`)** | `232.66 ms` | `1.27×` |
| `[32, 128]` | `350.99 ms` | **`257.91 ms`** | **`1.36×` (`-93.08 ms`)** | `210.81 ms` | `1.22×` |
| `[16, 256]` | `350.49 ms` | **`252.13 ms`** | **`1.39×` (`-98.36 ms`)** | `203.70 ms` | `1.24×` |

*(Remaining `~21–27%` gap vs `xla:cuda` is primarily item #6: unvectorized scalar `FusedElemVM` + two-pass `FusedElemVMReduce` on `17M–34M`-element DeltaNet tensors, plus `While` axis-0 `Transpose`s. Unit tests in `deltanet_ops_test.go` and `internal/ptx/ptx_test.go` verify all 5 optimizations across all applicable dtypes, aligned/unaligned layouts, clamping, `While` donation/aliasing, and CUDA Graph capture/replay under both `CGO_ENABLED=0` and `-race`.)*

---

### Follow-Up 14: Vectorized `ElemVM` (All 10 Domains), Single-Pass `FuseDecomposedNorm` (All Float DTypes), Vectorized `ElemVMReduce` & Small-Chunk Auto-Unroll (`2026-12-03`)

Implemented the next three general-purpose optimizations across `compute-cuda` and `gomlx/ml/layers/attention/linear`:

1. **Vectorized `ElemVM` across all 10 compute domains (all 13 non-complex GoMLX dtypes)** (`kernels/gomlx/{elem_vm_core.cuh,elem_vm.cu}`, `internal/ptx/elem_vm_specs.go`, `exec_elem_vm.go`):
   - Added `fused_elem_vm_vec_<domain>` evaluating `VEC=4` contiguous elements/thread (`f32`/`i8`/`i16`/`i32`/`u8`/`u16`/`u32`) and `VEC=2` (`f64`/`i64`/`u64`) using `alignas(VEC*sizeof(T)) ElemVMVec<T, VEC>` register files (`float4` / `double2` / `uint2` / `uint4` loads & stores, 4×/2× fewer bytecode iterations) across all 5 broadcast modes (`FULL`, `SCALAR`, `DIV`, `MOD`, `DIV_MOD`) when `n >= 1024 && n%vec == 0`, pointers are vector-aligned, and `DIV`/`MOD`/`DIV_MOD` `InParam1 % vec == 0`.
   - **Shared-constant scalar bytes retention (`shared_const.go`, `builder.go`, `const_hoist.go`)**: retained an immutable 16-byte `scalarBytes` copy for size-1 host-created `sharedConstData` nodes so `runGraphPasses` exposes scalar values to compile-time passes even under `Capabilities.SharedConstants` — restoring immediate constant folding (`VM_OP_LOAD_CONST`) in `ElemVM` and enabling `FuseDecomposedNorm` constant matching. Updated `analyzeCUDAGraphEligibility` so horizontally batched `fusedMultiElemVM` (`len(Items) > 1`) remains CUDA-Graph-capturable even when all scalar constants inline into a single kernel launch.
2. **Single-pass `FuseDecomposedNorm` (all 4 float dtypes) + looping/vectorized `ElemVMReduce` (all 10 domains)** (`internal/passes/{passes,fuse_norm}.go`, `kernels/gomlx/{fused,elem_vm_reduce}.cu`, `exec_fused.go`, `exec_elem_vm.go`, `ops_dynamic.go`):
   - Extended `fused_layernorm[_warp|_block]_{f32,f64,f16,bf16}` with `is_rms=2` (`IsL2Norm`, omitting `1/N`) and `has_gamma=2` (`HasOutputScale`, folding a scalar multiplier directly into `inv_std` once per row with zero inner-loop FLOPs).
   - Added `FuseDecomposedNorm` (priority 75) recognizing trailing-axis decomposed `L2Norm` (`x * rsqrt(sum(x^2, -1) + eps) [* scale]`) and `RMSNorm` (`x * rsqrt(mean(x^2, -1) + eps) [* gamma]`) across `Float32`, `Float64`, `Float16`, and `BFloat16`, supporting both explicit `BroadcastInDim`/`DynamicBroadcastInDim` and GoMLX's implicit NumPy broadcasting in `Mul`. On Qwen3.5-4B, all 72 DeltaNet norms (`q` L2Norm + `queryScale`, `k` L2Norm, `RMSNormGated`) fuse cleanly into single-pass `FusedLayerNorm` (`FusedLayerNorm`: `81 → 153`, `Rsqrt`: `72 → 0`).
   - Upgraded `fused_elem_vm_reduce_warp_<domain>` to loop over `red_size <= 256` without shared memory or `__syncthreads()`, and added 128-bit vectorized `fused_elem_vm_reduce_warp_vec_<domain>` across all 10 domains and all 10 reduction ops for contiguous trailing reductions (`red_size / vec <= 256`).
3. **Auto-unroll small static chunks in `gomlx/ml/layers/attention/linear`** (`core.go`, `builder.go`):
   - Added `DefaultMaxUnrollChunks = 4` and updated `Builder.DoneWithState()` to automatically unroll static sequences requiring `<= 4` chunks (`seqLen <= 256` at `ChunkSize=64`) unless `WithUnrollChunks` is explicitly set. This eliminates the 5D axis-0 `Transpose`s needed for `While`, lets DCE prune chunk-0 zero-state matmuls and dead final-state updates, restores full CUDA Graph capture on `seqLen <= 256`, and speeds up **both** `cuda` and `xla:cuda`.

#### Results on RTX 5090 (`Qwen/Qwen3.5-4B`)

**End-to-End `benchmark_embed -bucket=4192 -model 'Qwen/Qwen3.5-4B' -limit 200 -num_embedders=2 -warmup -dynamic=false`:**

| Backend / Version | Warmup (10 shapes) | Benchmark Wall Time | Throughput (items/s) | Total Tokens/s | Non-Pad Tokens/s | Max RSS |
|---|---:|---:|---:|---:|---:|---:|
| `cuda` (baseline, before Follow-Up 13) | `3.3 s` | `17.6 s` | `114` | `12.0K` | `8.7K` | `5.3 GiB` |
| `cuda` (after Follow-Up 13) | `2.7 s` | `13.2 s` | `152` | `16.0K` | `11.6K` | `5.3 GiB` |
| **`cuda` (after Follow-Up 14)** | **`2.6 s`** | **`12.1 s`** | **`164`** | **`17.3K`** | **`12.6K`** | **`5.3 GiB`** |
| `xla:cuda` (before `linear` auto-unroll) | `1m 31s` | `10.4 s` | `192` | `20.2K` | `14.7K` | `8.5 GiB` |
| `xla:cuda` (after `linear` auto-unroll) | `1m 19s` | `9.5 s` | `210` | `22.1K` | `16.1K` | `8.6 GiB` |

**Per-Shape Steady-State Latency (`bench_shapes.go`, 1 embedder, 5 timed runs after 2 warmups):**

| Bucket Shape `[B, S]` | `cuda` (Follow-Up 13) | **`cuda` (Follow-Up 14)** | Speedup vs FU13 | `xla:cuda` (Follow-Up 14) | Ratio (`cuda / xla`) |
|---|---:|---:|---:|---:|---:|
| `[524, 8]` | `214.17 ms` | **`209.51 ms`** | `1.02×` | `171.34 ms` | `1.22×` |
| `[131, 32]` | `211.41 ms` | **`206.89 ms`** | `1.02×` | `174.96 ms` | `1.18×` |
| `[65, 64]` | `215.74 ms` | **`211.34 ms`** | `1.02×` | `176.51 ms` | `1.20×` |
| `[43, 96]` | `295.74 ms` | **`262.38 ms`** | **`1.13×`** | `199.25 ms` | `1.32×` |
| `[32, 128]` | `257.91 ms` | **`233.27 ms`** | **`1.11×`** | `187.63 ms` | `1.24×` |
| `[16, 256]` | `252.13 ms` | **`237.19 ms`** | **`1.06×`** | `193.00 ms` | `1.23×` |

**Numerical Parity (`-limit 10 -test_backend=xla:cuda`, 100 MS MARCO passages):** mean cosine distance `9.20e-05` (`cos = 0.99991`, max `3.41e-04`), matching `xla:cuda` within normal BF16 accumulation precision.

*(Cumulative `cuda` speedup on Qwen3.5-4B: **`17.6 s → 12.1 s` = `1.45×` faster**, with `30×` faster warmup (`2.6 s` vs `1m 19s`) and `38%` lower RAM (`5.3 GiB` vs `8.6 GiB`). Unit tests in `elem_vm_norm_opt_test.go` verify all 10 vectorized `ElemVM` domains, all 4 `FuseDecomposedNorm` float dtypes with explicit & implicit broadcasts, and all 10 `ElemVMReduce` `warp`/`warp_vec` domains under both `CGO_ENABLED=0` and `-race`.)*

---

### Follow-Up 15: GGML Quantized Prefill Optimization (`Qwen3.5-4B-GGUF:Q4_K_M`, All 12 GGML Formats) (`2026-12-03`)

#### 1. Root-Cause Analysis: Why `Q4_K_M` Was Slower Than BF16 (`15.1 s` vs `12.1 s`)

Profiling `benchmark_embed -bucket=4192 -model 'ggml-org/Qwen3.5-4B-GGUF:Q4_K_M' -limit 200 -num_embedders=2 -warmup -dynamic=false` on RTX 5090 (`sm_120`) revealed that baseline `Q4_K_M` took **`15.1 s`** (`132 items/s`, `13.9K tok/s`; `[65, 64]` steady-state **`276.70 ms`** vs BF16's `211.34 ms`, `+65.4 ms/batch`), with `FusedQuantizedDense` accounting for **`284.75 ms` across 248 calls** (75.0% of GPU time):

1. **`Q8_0` & `Q8_K` were excluded from BF16 Tensor Core prefill (`exec_quant.go`):** Inspecting `Qwen3.5-4B-Q4_K_M.gguf` (426 tensors) showed that **all 152 attention & DeltaNet linear projections (`1,304.2M` weights — 37% of non-embedding weights)** are stored as **`Q8_0`** (while the 97 `ffn_gate`/`ffn_up`/`ffn_down`/`token_embd` tensors are `Q4_K`). Because `useBF16TensorCore` explicitly excluded `GGMLQ8_0` and `GGMLQ8_K`, all 152 `Q8_0` projections dequantized to 2× larger `Float32` (`5.2 GB` scratch traffic) and ran on **2× slower TF32 cuBLAS (`121.6 TFLOPs/s` vs `240.3 TFLOPs/s` BF16 Tensor Cores)**.
2. **Unvectorized scalar GGML dequantization (`kernels/gomlx/quant.cu`):** `quant_dequant_ggml_to_float` wrote 1 element (2 bytes for BF16/F16) per thread with a per-element `switch(out_dt)`, redundant scale/min unpacking on every lane, and no fast case for `Q5_K`.
3. **Unmerged sibling GGML projections (`internal/passes/fuse_sibling_dense.go`):** `FuseSiblingDense` only matched `OpTypeFusedDense`, leaving all 32 MLP `gate+up` pairs and attention/DeltaNet multi-projections (`Q+K+V`, `attn_qkv+attn_gate+ssm_alpha+ssm_beta`) as **248 separate GEMMs** instead of `96 + 32 FusedGatedDense` (including 48 tiny `N=32` `ssm_alpha`/`ssm_beta` launches and separate `SiLU` + `Mul` passes on 32 MLPs).
4. **Float32 `mergedBuf` intermediate traffic:** In merged GGML prefill (`F32` model activations), writing `[M, 2*N]` or `[M, sum(N_i)]` from cuBLAS in `Float32` and reading it back in `fused_glu_act` / `fused_split_multi` added `~16.1 GB/batch` of extra intermediate VRAM traffic vs writing `BFloat16` directly and unpacking `8×BF16 → 8×F32` in the epilogue.

#### 2. Implemented Optimizations (All 12 GGML Formats & `F32`/`F16`/`BF16`)

1. **BF16 Tensor Core Prefill for All 12 GGML Types (`exec_quant.go`):**
   - Removed the `Q8_0`/`Q8_K` exclusion from `useBF16TensorCore` (`M >= 32 && dt == Float32 && tf32 && nativeBF16`) and allowed `BFloat16` output buffers so merged GEMM intermediates avoid a `BF16→F32→BF16` round-trip.
   - Micro-benchmark (`[4160, 2560] × [18432, 2560]` on RTX 5090): `Q8_0 × F32 → F32` jumped from **`~3.35 ms` (`117 TFLOPs/s`) → `1.778 ms` (`220.8 TFLOPs/s`)** — matching `Q4_K × F32 → F32` (`1.768 ms`, `221.9 TFLOPs/s`) and within 8% of native `BF16 × BF16 → BF16` (`1.633 ms`, `240.3 TFLOPs/s`).
2. **128-Bit Vectorized GGML Dequantization (`kernels/gomlx/quant.cu`, `exec_quant.go`):**
   - Added `quant_dequant_ggml_vec_bf16`, `quant_dequant_ggml_vec_f16`, and `quant_dequant_ggml_vec_f32` (8 contiguous elements/thread, coalesced `uint4` 16-byte stores for BF16/F16 and `2×float4` 32-byte stores for F32) across **all 12 GGML types** (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `IQ4_NL`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`), with hoisted per-8-element scale unpacking, a dedicated fast `Q5_K` unpacker, and wide aligned loads (`uint2` for `Q4_K`/`Q5_K`, `uint16_t` for `Q8_0`, `uint32_t` for `Q8_K`).
3. **Compile-Time Sibling GGML `FusedQuantizedDense` Merging (`internal/passes/{passes,fuse_sibling_dense}.go`, `ops_quant.go`, `exec_multidense.go`, `executable.go`, `exec_cudagraph.go`, `graph_arena.go`):**
   - Extended `FuseSiblingDense` (priority 85) via `QuantizedDenseGGMLInfo` to merge sibling constant-weight GGML `FusedQuantizedDense` nodes sharing `(X, GGMLType, K, BlockSize)` into `FusedGatedDense` (SwiGLU/GeGLU MLPs) and `FusedMultiDense` (`Q+K+V` / DeltaNet projections), concatenating raw GGML rows once and caching the merged weight on `Backend.mergedWeights`. On Qwen3.5-4B `Q4_K_M`, GEMM launches dropped from **`248 → 128` (`96` single/multi + `32` `FusedGatedDense`)**.
4. **BF16 Merged Intermediate + Vectorized `BF16 → F32` Epilogues (`kernels/gomlx/fused.cu`, `exec_multidense.go`):**
   - Added `fused_glu_act_bf16_to_f32_vec8` and `fused_split_multi_bf16_to_f32_vec8` (`uint4` 8×BF16 load → `2×float4` F32 store). When `spec.IsGGML && M >= 32 && dt == Float32 && tf32 && nativeBF16`, `execFusedGatedDenseInContext` and `execFusedMultiDenseInContext` write `mergedBuf` directly in `BFloat16` (halving intermediate VRAM traffic) and unpack to `Float32` in the epilogue.

#### 3. Results on RTX 5090 (`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`)

**End-to-End `benchmark_embed -bucket=4192 -limit 200 -num_embedders=2 -warmup -dynamic=false`:**

| Model / Backend | Warmup | Wall Time | Throughput | Total Tokens/s | Non-Pad Tokens/s | Max RSS |
|---|---:|---:|---:|---:|---:|---:|
| `Q4_K_M` (`cuda` before Follow-Up 15) | `3.6 s` | `15.1 s` | `132 items/s` | `13.9K` | `10.1K` | `2.6 GiB` |
| **`Q4_K_M` (`cuda` after Follow-Up 15)** | **`2.8 s`** | **`13.1 s`** | **`153 items/s`** *(peak 170)* | **`16.1K`** | **`11.7K`** | **`2.6 GiB`** |
| `BF16` (`Qwen/Qwen3.5-4B`, `cuda` FU14) | `2.6 s` | `12.1 s` | `164 items/s` | `17.3K` | `12.6K` | `5.3 GiB` |

**Per-Shape Steady-State Latency (`bench_shapes.go`, 1 embedder, 5 timed runs after 2 warmups):**

| Bucket Shape `[B, S]` | `Q4_K_M` Before | **`Q4_K_M` After** | Speedup (`Δ ms`) | `BF16` (FU14) | Remaining `Q4_K_M − BF16` |
|---|---:|---:|---:|---:|---:|
| `[524, 8]` | `274.76 ms` | **`225.47 ms`** | **`1.22×` (`-49.3 ms`)** | `209.51 ms` | `+16.0 ms` (`+7.6%`) |
| `[131, 32]` | `272.11 ms` | **`223.11 ms`** | **`1.22×` (`-49.0 ms`)** | `206.89 ms` | `+16.2 ms` (`+7.8%`) |
| `[65, 64]` | `276.70 ms` | **`227.58 ms`** | **`1.22×` (`-49.1 ms`)** | `211.34 ms` | `+16.2 ms` (`+7.7%`) |
| `[43, 96]` | `325.23 ms` | **`278.25 ms`** | **`1.17×` (`-47.0 ms`)** | `262.38 ms` | `+15.9 ms` (`+6.1%`) |
| `[32, 128]` | `291.85 ms` | **`249.40 ms`** | **`1.17×` (`-42.5 ms`)** | `233.27 ms` | `+16.1 ms` (`+6.9%`) |
| `[16, 256]` | `296.07 ms` | **`253.60 ms`** | **`1.17×` (`-42.5 ms`)** | `237.19 ms` | `+16.4 ms` (`+6.9%`) |

**Numerical Parity (`-limit 5 -test_backend=xla:cuda`, 50 MS MARCO passages):** mean cosine distance **`1.49e-05`** (`cos = 0.999985`, max `6.87e-05`) — **6× tighter than BF16 safetensors (`9.20e-05`)**.

**Remaining Gap Breakdown (`+16 ms/batch` vs `BF16`, and `153` vs `yzma+llama.cpp`'s `~169 passages/s`):**
- Across all 6 bucket shapes, `Q4_K_M` is now a nearly constant **`+16.0 ms` (+6–8%)** behind native `BF16` (at **half the RAM**: `2.6 GiB` vs `5.3 GiB`). That constant `+16 ms` comes from (a) `~6.3 ms` dequantizing `3.56B` quantized weights to `BF16` scratch (`9.7 GB` at `~1.55 TB/s`) and (b) `~9.7 ms` from GGUF running activations & non-GEMM ops (`LayerNorm`, `RoPE`, `Conv1D`, DeltaNet, GEMM input/output casts) in `Float32` rather than `BFloat16`.
- Closing the remaining gap vs `yzma+llama.cpp` (`~169 passages/s`) would require either (1) running GGUF activations in `BFloat16` (in `go-huggingface` / model layer dtype) so non-GEMM ops halve their memory traffic, (2) a fused Tensor-Core MMQ (`Q4_K`/`Q8_0 × Q8_1` or on-the-fly register dequant) avoiding the `7.1 GB` BF16 weight scratch write, or (3) a custom fused Gated DeltaNet CUDA kernel (as in `llama.cpp`'s `ggml_cuda_op_gated_delta_net`).

*(Unit tests in `quant_opt_test.go` verify exact `quant_dequant_ggml_vec_f32` (`notf32`), BF16 Tensor Core prefill, `BFloat16`/`Float16` dequant across all 12 GGML formats, and GGML `FusedGatedDense` + `FusedMultiDense` at both decode `M=4` and prefill `M=48` with BF16 merged intermediates and CUDA Graph capture/replay under both `CGO_ENABLED=0` and `-race`.)*

---

### Follow-Up 16: Ampere+ INT8 Tensor Core MMQ (`mma.sync.m16n8k32` / `m16n8k16`) Across All 12 GGML Formats & `QuantLinear` (`2026-12-03`)

#### 1. Architecture & Kernel Design (`kernels/gomlx/quant_mmq.cu`, `internal/ptx/{registry,quant_specs}.go`, `internal/driver/types.go`, `exec_quant.go`, `executable.go`, `exec_cudagraph.go`)

Added a dedicated, lazy-loaded `compute_80` PTX module (`ptx.ModuleQuantMMQ` / `gen_quant_mmq.ptx`, `1.7 MB`, compiled by `scripts/build_kernels.sh` alongside the existing `compute_75` modules and loaded only when `DeviceInfo.SupportsInt8TensorCore()` (`sm_80+`) is true, preserving full Turing `sm_75` compatibility):

1. **Dynamic SoA `Q8_1` Activation Quantization (`quant_x_to_q8_1_soa`) & Sibling Cache (`q8QuantCache`):**
   - Quantizes floating-point activations `X[M, K]` (`Float32`, `Float16`, `BFloat16`) once into a 16-byte-aligned `int8_t[M, K]` payload plus an 8-byte `XQ8BlockMeta` (`{float d; float s}` pre-multiplying `s = d * sum(qs[0..31])`, or `{float d; int16_t sum_lo, sum_hi}` in `Q2_K` mode) — **7× smaller scratch than `[N, K]` BF16 weight dequantization** (`13.3 MB` vs `94.4 MB` for `[4160, 2560] × [18432, 2560]`).
   - Added `q8QuantCache` in `executable.go` (mirroring `bf16CastCache`) so sibling `FusedQuantizedDense` projections sharing `X` (even with different GGML types) quantize `X` only once.
2. **Double-Buffered `128×128` (`large`, 256 threads / 2 CTAs per SM) & `64×64` (`small`, 128 threads / 4 CTAs per SM) INT8 Tensor Core MMQ:**
   - Uses `cp.async.cg.shared.global` (`16 B`) for `x_qs` and `cp.async.ca.shared.global` (`8 B`) for `x_meta`, zero-bank-conflict XOR-swizzled shared memory (0 bytes padding), **`ldmatrix.sync.aligned.m8n8.x4.shared.b16`** (4× fewer A/B shared-memory instructions), transposed `float2 smem_B_scale[2][BN]` for single **`float4` `LDS.128`** scale loads, 2D L2-friendly CTA swizzling (`GROUP_M = 8`), coalesced `float2`/`bf16x2` fast-path epilogue + shared-memory coalesced general epilogue (bias + all 11 activations + `Float16` + odd `N`).
   - Covers **all 12 GGML formats** via 5 compact warp-uniform kernel families (keeping cold JIT fast and PTX at `1.7 MB`):
     - `quant_mmq_q4_k_{large,small}`: dedicated 2×-coalesced split loader (`Q4_K`, `m16n8k32`).
     - `quant_mmq_ggml_sym_{large,small}`: `Q8_0` (aligned 32-bit + `__funnelshift_r`), `Q4_0` (`__vsub4`), `Q5_0`, `IQ4_NL`, `Q8_K` (`m16n8k32`, `HasOffset=false`, 0 spills).
     - `quant_mmq_ggml_aff_{large,small}`: `Q5_K` (2×-coalesced split loader), `Q4_1`, `Q5_1` (`m16n8k32`, `HasOffset=true`).
     - `quant_mmq_ggml_q2k_{large,small}`: `Q2_K` (`sc * q` packed bytewise multiply `<= 45` fitting `int8`, `m16n8k32` + split `sum_lo`/`sum_hi`).
     - `quant_mmq_ggml_k16_{large,small}`: `Q6_K`, `Q3_K` (word-wide unpackers + `m16n8k16` per-16-element scaling, 0 spills).
   - Also covers **`QuantLinear`** (`quant_mmq_linear_{large,small}`, 0 spills) across `Int8`/`Uint8`/`Int4`/`Uint4`/`Int2`/`Uint2`, both layouts (`OutputsInput` & `InputOutputs`), symmetric & affine zero-points (shifting `Uint8` by `-128` into signed `int8`), and per-channel / group-32+ K-blocks.
   - Dispatched automatically for `M >= 16, K % 32 == 0` whenever `QuantizedMatmul == true` (including merged `FusedGatedDense` and `FusedMultiDense`), while `QuantizedMatmul == false` preserves exact float weight-only matmuls.

#### 2. Tuning Ablation Findings (RTX 5090 `sm_120`, `[4160, 2560] × [18432, 2560]`)

- **Register-only INT8 MMA ceiling:** `0.408 ms` (`976 TOPs/s`) pure `s8×s8→s32`, `0.494 ms` (`806 TOPs/s`) with per-32 `I2F + 2×FFMA` — proving per-32 FP32 rescaling is *not* the bottleneck.
- **Shared-memory LSU pipe was the primary bottleneck:** Naive `uint32_t` LDS + per-`mi` `LDS.64` scale loads took `1.163 ms` (`337 TOPs/s`) with zero global loads; switching to `ldmatrix.x4` + transposed `float4` `LDS.128` cut that to `0.856 ms` (`459 TOPs/s`).
- **Tile & occupancy comparison (tried & discarded):**
  - `BM=128, BN=64, 3 CTAs/SM` (`80` reg cap) spilled 88 B and halved arithmetic intensity (`2.80 ms` vs `1.52 ms`) — discarded.
  - `BM=128, BN=128, 1 CTA/SM` (`BK=64` or `BK=128` single-buffered) ran `1.43 ms` (`Q4_K`) / `1.36–1.56 ms` (`Q8_0`) vs **`2 CTAs/SM` `BK=64` double-buffered (`1.12 ms` / `1.21 ms` K-loop)** — discarded.
  - Software `prefetch.global.L1` before MMA added LSU pressure (`+0.15 ms`) — discarded.
  - Pre-multiplying `s = d * sum(q)` into `XQ8BlockMeta` + word-wide zero-stack unpackers boosted `Q5_K`/`Q6_K`/`Q3_K` by `1.9×–2.5×` and `Q4_K`/`Q8_0` past native `BF16` cuBLAS.

#### 3. Micro-Benchmark & End-to-End Results (RTX 5090 `sm_120`)

**Single-GEMM Micro-Benchmark (`[4160, 2560] × [18432, 2560]`, incl. activation quant + output store):**

| Path / Format | Latency | Effective Throughput | vs Native `BF16` cuBLAS |
|---|---:|---:|---:|
| `BF16 × BF16 → BF16` (cuBLAS) | `1.637 ms` | `239.7 TFLOPs/s` | `1.00×` |
| `Q4_K × F32` (FU15 dequant+BF16) | `1.768 ms` | `222.0 TFLOPs/s` | `0.93×` |
| **`Q4_K × F32` (INT8 MMQ)** | **`1.427 ms`** | **`275.0 TFLOPs/s`** | **`1.15×` faster** |
| **`Q4_K × BF16` (INT8 MMQ)** | **`1.399 ms`** | **`280.5 TFLOPs/s`** | **`1.17×` faster** |
| `Q8_0 × F32` (FU15 dequant+BF16) | `1.788 ms` | `219.5 TFLOPs/s` | `0.92×` |
| **`Q8_0 × F32` (INT8 MMQ)** | **`1.501 ms`** | **`261.4 TFLOPs/s`** | **`1.09×` faster** |
| **`Q8_0 × BF16` (INT8 MMQ)** | **`1.446 ms`** | **`271.3 TFLOPs/s`** | **`1.13×` faster** |
| **`Q4_0 × F32` (INT8 MMQ)** | **`1.432 ms`** | **`274.1 TFLOPs/s`** | **`1.14×` faster** |
| **`Q2_K × F32` (INT8 MMQ)** | **`1.568 ms`** | **`250.2 TFLOPs/s`** | **`1.04×` faster** |
| **`Q5_K × F32` (INT8 MMQ)** | **`1.582 ms`** | **`248.1 TFLOPs/s`** | **`1.03×` faster** |
| `Q6_K × F32` (INT8 MMQ `k16`) | `2.188 ms` | `179.4 TFLOPs/s` | `0.75×` |
| `Q3_K × F32` (INT8 MMQ `k16`) | `2.311 ms` | `169.9 TFLOPs/s` | `0.71×` |

**End-to-End `benchmark_embed -bucket=4192 -limit 200 -num_embedders=2 -warmup -dynamic=false` (`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`):**

| Model / Version | Warmup | Wall Time | Throughput | Total Tok/s | Non-Pad Tok/s | Max RSS |
|---|---:|---:|---:|---:|---:|---:|
| `Q4_K_M` (baseline, before FU15) | `3.6 s` | `15.1 s` | `132 items/s` | `13.9K` | `10.1K` | `2.6 GiB` |
| `Q4_K_M` (FU15, BF16 TC dequant) | `2.8 s` | `13.1 s` | `153 items/s` | `16.1K` | `11.7K` | `2.6 GiB` |
| **`Q4_K_M` (FU16, INT8 TC MMQ)** | **`2.5 s`** | **`12.2 s`** | **`164 items/s`** *(peak `183`)* | **`17.3K`** | **`12.6K`** | **`2.3 GiB`** |
| `BF16` (`Qwen/Qwen3.5-4B`, FU14) | `2.6 s` | `12.1 s` | `164 items/s` | `17.3K` | `12.6K` | `5.3 GiB` |

**Per-Shape Steady-State Latency (`bench_shapes.go`):**

| Bucket `[B, S]` | `Q4_K_M` Baseline | `Q4_K_M` FU15 | **`Q4_K_M` FU16 (INT8 MMQ)** | Native `BF16` (FU14) | `Q4_K_M − BF16` |
|---|---:|---:|---:|---:|---:|
| `[524, 8]` | `274.76 ms` | `225.47 ms` | **`211.90 ms`** (`1.30×`) | `209.51 ms` | `+2.4 ms` (`+1.1%`) |
| `[131, 32]` | `272.11 ms` | `223.11 ms` | **`209.90 ms`** (`1.30×`) | `206.89 ms` | `+3.0 ms` (`+1.4%`) |
| `[65, 64]` | `276.70 ms` | `227.58 ms` | **`213.94 ms`** (`1.29×`) | `211.34 ms` | `+2.6 ms` (`+1.2%`) |
| `[43, 96]` | `325.23 ms` | `278.25 ms` | **`261.50 ms`** (`1.24×`) | `262.38 ms` | **`-0.9 ms` (faster)** |
| `[32, 128]` | `291.85 ms` | `249.40 ms` | **`233.77 ms`** (`1.25×`) | `233.27 ms` | `+0.5 ms` (`+0.2%`) |
| `[16, 256]` | `296.07 ms` | `253.60 ms` | **`238.77 ms`** (`1.24×`) | `237.19 ms` | `+1.6 ms` (`+0.7%`) |

**Numerical Parity (`-limit 5 -test_backend=xla:cuda`, 50 MS MARCO passages):** mean cosine distance **`1.97e-04`** (`cos = 0.99980`, max `8.67e-04`).

*(Unit tests in `quant_mmq_test.go` and `internal/ptx/ptx_test.go` verify all 12 GGML types across `small`/`large` odd-shaped tiles, `K % 64 == 32`, `Float32`/`Float16`/`BFloat16`, bias + activations, sibling `q8QuantCache` reuse, and `QuantLinear` `Int8`/`Uint8` across both layouts, zero-points, and K-groups with CUDA Graph capture/replay under both `CGO_ENABLED=0` and `-race`.)*

---

## Follow-Up 17: Small-`M` / Dynamic-Shape Prefill Optimizations (Split-K + `tiny` `16×64` MMQ & Dynamic-Mode Fusion / Sync Fixes) (2026-12-03)

**Motivation & Baseline:** Profiling single-sentence prefill (`-bucket=0`, `batchSize=1`, `seqLen=8..256`, avg `76` non-pad tokens) on `ggml-org/Qwen3.5-4B-GGUF:Q4_K_M` (`-limit 200 -num_embedders=2 -warmup -mmap=false`, RTX 5090) exposed two major bottlenecks:
- Baseline `-bucket=0 -dynamic=false`: **`86 items/s`** (`23.2 s`), with `FusedQuantizedDense` taking **`12.57 ms/passage` (51% of GPU time, avg `130.9 µs/call`)** because `BM=128, BN=128` (`M > 64`) launched only `gridM=1 × gridN=20 = 20` CTAs on 170 SMs (**88% of GPU idle**), `BM=64, BN=64` launched only `40` CTAs (**76% idle**), and `M < 16` fell back to `quant_dense_ggml_dp4a_q8_1` (re-reading compressed weights `M` times).
- Baseline `-bucket=0 -dynamic=true`: **`63 items/s`** (`31.6 s`), with Go CPU profiling revealing **41.5% of total runtime** spent in `execDynamicPadInContext → readScalarIntInContext → cuStreamSynchronize` (**144 mid-graph GPU sync stalls per passage!**). Root cause: `FuseElementwiseSubgraphs` fused scalar `Rem(Sub(c, Rem(seqLenDyn, c)), c)` into a scalar `FusedElemVM` node, destroying `hasHostScalarInt`. In addition, `ScalarBroadcastFold` skipped `OpTypeDynamicBroadcastInDim`, `FuseDecomposedNorm` rejected `sqNode` because `graph.ReduceAndKeep` attached a `DynamicDimensionSize(sqNode, axis)` consumer (`useCount == 2`), and `FuseElementwiseSubgraphs` rejected all dynamic-shape nodes.

### Optimizations Implemented

1. **Dynamic-Mode Sync Stall Fix & Dynamic Compile-Time Fusions (`internal/passes/{elem_vm_ops,fuse_elem_vm,scalar_broadcast_fold,fuse_norm,passes}.go`, `builder.go`, `ops_dynamic.go`, `exec_dynamic.go`, `exec_elem_vm.go`, `executable.go`):**
   - **Preserve Host-Scalar Propagation & Expand `hostOnly`:** Excluded scalar nodes (`IsScalar()`) from `elemVMNodeOp` so `FuseElementwiseSubgraphs` never destroys `hasHostScalarInt` / `hasHostScalarBool`; extended `builder.go` `hostOnly` analysis across scalar integer arithmetic (`Add`/`Sub`/`Mul`/`Div`/`Rem`/`Max`/`Min`) and `ConvertDType` derived from `DynamicDimensionSize` + host-cached scalar constants (including `sharedConstData`), eliminating all 144 mid-graph `DynamicPad` sync stalls.
   - **Zero-Pad `DynamicPad` Alias:** Added a zero-copy alias fast path in `execDynamicPadInContext` when all runtime pad sizes are zero.
   - **Dynamic `ScalarBroadcastFold` & `FuseDecomposedNorm`:** Extended `ScalarBroadcastFold` to fold `OpTypeDynamicBroadcastInDim` of size-1 scalars and taught `FuseDecomposedNorm` to rewire `OpTypeDynamicDimensionSize` consumers of absorbed intermediates (e.g. `Square(x)` from `graph.ReduceAndKeep`) onto `x`, fusing all **72/72** Qwen3.5-4B DeltaNet norms in `-dynamic=true` (`FusedLayerNorm` `81 → 153/run`, eliminating 72 `ReduceSum` + 72 `Rsqrt` + 24 `Div`).
   - **Dynamic-Shape `FusedElemVM`:** Extended `FuseElementwiseSubgraphs` to cluster dynamic-shape elementwise subgraphs (matching named dynamic axes for sibling merges and direct edges for same-rank chains, folding `DynamicBroadcastInDim` whenever inner divisor/modulo runs are static, and deriving concrete output dimensions at runtime from a `ModeFull` input slot in `executable.go` + `execFusedElemVMInContext`).

2. **Split-K & `tiny` (`16×64`) INT8 Tensor Core MMQ (`kernels/gomlx/quant_mmq.cu`, `internal/ptx/quant_specs.go`, `exec_quant.go`, `graph_arena.go`):**
   - Added `tiny` (`BM=16, BN=64`, `WARPS_M=1, WARPS_N=4`, `WM=1, WN=2`, `ldmatrix.x2` for `BlockK=16`) tile kernels across all 5 GGML families and `QuantLinear` (`M >= 2`, replacing multi-pass DP4A for `M = 2..15`).
   - Added deterministic Split-K (`gridDim.y = split_k`, balanced `K/64` partitioning writing FP32 partials via the `float2` fast epilogue + vectorized `float4` `quant_mmq_splitk_reduce` epilogue with fused bias, all 11 activations, and `Float32`/`Float16`/`BFloat16` output) across all 12 GGML formats and `QuantLinear`.
   - Added `chooseMMQTileAndSplitK` in `exec_quant.go`: triggers Split-K only when `baseCTAs < 0.75 * numSMs` (`totalK64 >= 8`), targeting 1 full wave (`numSMs` CTAs) with `maxSplitK = 8`, `minK64PerSplit = 4` (`256` K-elements = 1 K-quant super-block), and a `16 MiB` scratch cap (zero overhead on large-`M` batches like `-bucket=1024`/`4192`).
   - *Tuning note:* Targeting `2 * numSMs` (`maxSplitK = 16`, `32 MiB` cap) scored `122 items/s` on `-bucket=0 -dynamic=false`; tightening to `1 * numSMs` (`baseCTAs < 0.75 * numSMs`, `maxSplitK = 8`, `16 MiB` cap) eliminated excess partial-buffer write+read traffic on wide projections (`ffn_gate+up` `N=18432`) and improved `-bucket=0 -dynamic=false` to **`126 items/s`**.

### Results (`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`, `-limit 200 -num_embedders=2 -warmup -mmap=false`, RTX 5090)

| Mode | Before | After Follow-Up 17 | Speedup |
|---|---:|---:|---:|
| `-bucket=0 -dynamic=false` | `86 items/s` (`23.2 s`) | **`126 items/s`** (`15.9 s`, `11.5K tok/s`) | **`1.47×` (+46.5%)** |
| `-bucket=0 -dynamic=true` | `63 items/s` (`31.6 s`) | **`112 items/s`** (`17.9 s`, `8.5K tok/s`) | **`1.78×` (+77.8%)** |
| `-bucket=1024 -dynamic=false` | `211 items/s` (`9.5 s`) | **`209 items/s`** (`9.6 s`, `19.7K tok/s`) | neutral |

- **Op Profile (`-bucket=0 -dynamic=false`, 1 embedder):** `FusedQuantizedDense` dropped **`12.57 → 4.43 ms/passage`** (**2.84× faster**, avg `130.9 → 46.1 µs/call`).
- **Remaining Dominant Bottleneck:** Decomposed Gated DeltaNet now accounts for **~53% of remaining GPU time** (`~8.5 ms/passage` across 389 `DotGeneral`s, 342 `Slice`s, 267 `Concatenate`s, 144 `Transpose`s, and 932 `Reshape`s in `-dynamic=false`, and `~11.5 ms/passage` plus 24 `While` loops blocking CUDA Graph capture in `-dynamic=true`). Fusing Gated DeltaNet into a single register-resident recurrent kernel (analogous to `FusedScaledDotProductAttention` / `llama.cpp`'s `gated_delta_net.cu`) is the clear next lever to surpass `yzma`'s `169 items/s` on `-bucket=0` in both static and dynamic modes.
- **Numerical Parity (`-bucket=0 -dynamic=false` vs `xla:cuda`, `-limit 5`, 50 passages):** Mean cosine distance **`1.92e-04`** (`cos = 0.99981`, max `6.15e-04`).

*(Unit tests in `quant_mmq_test.go` (`TestGGMLMMQTinyAndSplitK`, `TestQuantLinearInt8TensorCoreMMQ`) and `compile_opt_test.go` (`TestDynamicModeFusionsAndHostOnlyScalarArith`) pass under both `CGO_ENABLED=0` and `-race`.)*

---

## Follow-Up 18: `FusedLinearAttention` (Register-Resident Gated DeltaNet & Linear Attention Kernel) (2026-12-03)

**Motivation:** After Follow-Up 17, decomposed Gated DeltaNet accounted for ~53% of remaining GPU time on `ggml-org/Qwen3.5-4B-GGUF:Q4_K_M` `-bucket=0` (`~8.5 ms/passage` across hundreds of `DotGeneral`/`Slice`/`Concatenate`/`Transpose`/`Reshape` ops in `-dynamic=false`, and `~11.5 ms/passage` plus 24 `OpTypeWhile` loops blocking CUDA Graph capture in `-dynamic=true`).

### Implementation (`compute`, `gomlx`, `compute-cuda`)

1. **Backend Interface & Go Reference (`compute`):** Added `OpTypeFusedLinearAttention` and `FusedOps.FusedLinearAttention(query, key, value, axesLayout, options *FusedLinearAttentionConfig)` supporting all 6 linear-attention variants (`LogDecay` scalar/channel-wise, `Beta` delta rule, `InitialState`, `UseQKL2Norm`, `QueryScale`, `TiledKVHeads`, `ReturnFinalState`, `QuantizedMatmuls`), BSHD/BHSD layouts, dynamic batch/sequence dims, all 4 float dtypes (with mixed float aux dtypes), `"go"` backend reference implementation, and 11 compliance tests in `support/backendtest`.
2. **GoMLX Graph & `ml/layers/attention/linear` Wiring (`gomlx`):** Added `NodeTypeFusedLinearAttention` / `BackendFusedLinearAttention` / `graphbridge.FusedLinearAttention`, and wired `linear.Core` / `linear.Builder` to dispatch to `FusedLinearAttention` via `FusedOpCallerMulti` (skipping decomposed alternate VJP graph construction during inference and skipping `finalState` materialization when unused, while preserving full decomposed fallback for training/autodiff and backends without `OpTypeFusedLinearAttention`). Eliminates all `OpTypeWhile` loops in Qwen3.5-4B dynamic inference, enabling full CUDA Graph capture in `-dynamic=true` mode as well.
3. **CUDA Register-Resident Kernels (`compute-cuda`, `kernels/gomlx/linear_attn.cu`, `exec_linear_attn.go`, `internal/ptx/{registry,linear_attn_specs}.go`):**
   - **Specialized Zero-Barrier Register-Resident Kernels (`fused_linear_attn_reg_d{32,64,128,256}`):** Evolved in two iterations:
     - *v1 (shared-memory double-buffered):* 4 warps (`128` threads/block, 16 `Dv` cols/block), 1 `__syncthreads()`/token, `256` CTAs on 170 SMs (`1.51` waves), runtime dtype switches inside the token loop → `91.2 µs/call` (`2.19 ms/passage`), lifting `-bucket=0 -dynamic=false` `126 → 132 items/s` and `-dynamic=true` `112 → 122 items/s`.
     - *v2 (zero-barrier, zero-smem, vectorized):* 2 warps (`64` threads/block, 8 `Dv` cols/block, `512` CTAs = `3.01` CTAs/SM eliminating 2-wave tail effect), each 8-lane column segment owns all `Dk` elements in 4-element contiguous vector chunks (`row = g*32 + lane_in_col*4 + c`) issuing coalesced 128-bit `float4` (`F32`) / 64-bit `uint2` (`F16`/`BF16`) loads hitting L1 broadcast across warps with **zero shared memory and zero `__syncthreads()`**, hoisted dtype/mode specialization (`la_loop_gdn_fast<DK, QKV_DT, USE_NORM>`), lane-0 `expf(g)` + `beta` warp-broadcast, algebraic `inv_k` folding (`delta_scaled = (v - g*kv)*beta*inv_k` saving `Dk/8` multiplies/token), and streamed 4-element `q` loads overlapping `s_shard` FMAs → cut kernel time **2.0×** (`91.2 → 45.6 µs/call`, `2.19 → 1.07 ms/passage`, **~7.9× faster than decomposed Gated DeltaNet**).
   - **General Fallback Kernels (`fused_linear_attn_general_{f32,f64}`):** Arbitrary `Dk` (register-resident up to `Dk <= 256`, workspace-backed for `Dk > 256`) and full `Float64` precision.
   - Compiled into lazy-loaded `ptx.ModuleLinearAttn` (`gen_linear_attn.ptx`, `compute_75`), preloaded before CUDA Graph capture in `exec_cudagraph.go`, and integrated with `graph_arena.go` and dynamic-shape execution (`exec_dynamic.go`).
4. **Dynamic-Shape CUDA Graph LRU Cache (`compute-cuda/exec_cudagraph.go`):**
   - Previously `maxCachedGraphsPerLane = 16` with full-cache wipe on overflow. In `-dynamic=true` mode (173 unique sequence lengths in MS MARCO), the cache thrashed every 16 passages, destroying all graphs and re-capturing/re-instantiating continuously.
   - Raised `maxCachedGraphsPerLane` to `256` (all cached graphs share the lane's single VRAM arena, costing zero extra VRAM) and replaced full-cache wipe with single-entry LRU eviction (`lastUsed` counter), boosting `-bucket=0 -dynamic=true` from **`132 → 151 items/s`** (surpassing static `-dynamic=false`'s `144 items/s`!).
5. **Discarded Experiment — Raising `chooseMMQTileAndSplitK` `Tiny`/`Small` Thresholds (`M <= 32` / `M <= 128`):**
   - Tested raising `MMQTileTiny` (`16×64`) to `M <= 32` and `MMQTileSmall` (`64×64`) to `M <= 128` to increase base CTAs and cut Split-K on `M = 65..128`. Regressed `-bucket=0 -dynamic=true` from `151 → 143 items/s` (`13.2 → 13.9 s`), confirming that `M = 65..128` is weight-bandwidth bound: splitting M into `gridM = 2` reads compressed weights twice from DRAM, whereas keeping `M <= 16 → 16×64`, `M <= 64 → 64×64`, `M > 64 → 128×128` keeps `gridM == 1` (single weight read). Reverted.

### Results (`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`, `-limit 200 -num_embedders=2 -warmup -mmap=false`, RTX 5090)

| Mode | Pre-FU17 | After FU17 | FU18 v1 (smem) | **FU18 Final (zero-barrier + LRU 256)** | Speedup vs FU17 / Pre-FU17 |
|---|---:|---:|---:|---:|---:|
| `-bucket=0 -dynamic=true` | `63 items/s` (`31.6 s`) | `112 items/s` (`17.9 s`) | `122 items/s` (`16.4 s`) | **`151 items/s`** (`13.2 s`, `11.6K tok/s`) | **`+34.8%` / `2.40×`** |
| `-bucket=0 -dynamic=false` | `86 items/s` (`23.2 s`) | `126 items/s` (`15.9 s`) | `132 items/s` (`15.1 s`) | **`144 items/s`** (`13.9 s`, warmup **`310 ms`**) | **`+14.3%` / `1.67×`** |
| `-bucket=1024 -dynamic=false` | `211 items/s` (`9.5 s`) | `209 items/s` (`9.6 s`) | `223 items/s` (`9.0 s`) | **`232 items/s`** (`8.6 s`, warmup **`636 ms`**) | **`+11.0%` / `1.10×`** |

- **Op Profile (`-bucket=0 -dynamic=false`, 1 embedder):** `FusedLinearAttention` is `1.07 ms/passage` (`45.6 µs/call`, **10.8%** of steady-state GPU time, down from `~8.5 ms/passage` decomposed). Remaining GPU time is dominated by `FusedQuantizedDense` (`4.48 ms`, 45.3%) and `FusedGatedDense` + `Mul` (`2.53 ms`, 25.6%).
- **Numerical Parity (`-bucket=0 -dynamic=false` vs `xla:cuda`, `-limit 5`, 50 passages):** Mean cosine distance **`1.9334e-04`** (`cos = 0.99981`, max `8.04e-04`).
- **Unit & Compliance Tests:** All 11 `backendtest` `FusedLinearAttention` compliance tests, `TestFusedLinearAttentionAllDimsAndCUDAGraph`, `gomlx/ml/layers/attention/linear/...`, and `go-huggingface/models/transformer` (`TestQwen35*`) pass under both `CGO_ENABLED=0` and `-race`.

---

## Follow-Up 19: Text Generation Correctness Fixes & Autoregressive Decode Optimizations (`Qwen3.5-4B-GGUF:Q4_K_M`, RTX 5090) (`2026-12-05`)

**Benchmark Command (11 Dolly examples, 10 warm, `1526` prompt tokens / `2527` generated tokens, RTX 5090 `sm_120`, 170 SMs):**
```bash
GOMLX_BACKEND=cuda go run github.com/gomlx/go-huggingface/examples/dolly/benchmark_generate/ \
  -n=11 -model="ggml-org/Qwen3.5-4B-GGUF:Q4_K_M" -prompt_tokens=1024 -gen_tokens=512 -quiet \
  -teacher_forced=./examples/dolly/benchmark_generate/saved/ollama-gpu-qwen3.5-4b-Q4_K_M.json
```
Saved Ollama GPU (`llama.cpp`) reference on the same GPU: `Prefill: 250.2ms (6258.94 tok/s)`, `Decode: 9.1s (278.76 tok/s)`, `Wall: 9.6s`.

### 1. Root-Cause Analysis & Correctness Fixes (`0/2616 → 2119/2616` = `81.00%` Token Parity)

Before this fix, the `"cuda"` backend produced `0/2616` matching tokens (emitting token `id=0` / `"!"` at every step due to `NaN` logits starting at DeltaNet layer 1). Two independent bugs combined to cause this:

1. **Missing `ActivationSoftplus` & Unvalidated Activation Enum (`kernels/gomlx/{fused,quant,quant_mmq}.cu`, `ops_{fused,quant}.go`, `exec_{fused,quant}.go`, `internal/passes/fuse_act_mul.go`):**
   - `compute` and `gomlx` added `ActivationSoftplus` (with optional `Beta`) and wired `Softplus(a + dt_bias)` into `linear.Builder`'s DeltaNet decay chain (`logDecay = -exp(A_log) * softplus(a + dt_bias)`).
   - `compute-cuda` had no `ACT_SOFTPLUS` case in its CUDA kernels and did not validate `ActivationConfig.Type` in `ops_fused.go`/`ops_quant.go`, so `ActivationSoftplus` (`12`) silently fell through `default: return x`, turning negative `a + dt_bias` values into positive `logDecay` (`exp(g) → +Inf → NaN`).
   - **Fix:** Implemented numerically stable `ACT_SOFTPLUS` (`12U`, `x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))`) forward & VJP across `fused.cu`, `quant.cu`, and `quant_mmq.cu` (plus parameterized `fused_softplus[_vec|_vjp]_{f32,f64,f16,bf16}` for `Beta != 1.0`), and added `validateSupportedActivation` returning `compute.ErrNotImplemented` for any future unrecognized activation type.
2. **Dynamic-Shape `ShapesMatchForBinaryFusion` Bug & Silent `fusedActMul` Drop (`internal/passes/passes.go`, `executable.go`):**
   - Under `WithDynamicAxes([]string{"", "seq_len"})`, `Mul(negExpA [1, 1, 32], Softplus(Add(a [1, ?seq_len, 32], dt_bias [1, 1, 32])))` falsely matched `ShapesMatchForBinaryFusion`, which only rejected `da >= 0 && db >= 0 && da != db` (incorrectly pairing `DynamicDim (-1)` with static `1`).
   - `FuseActMul` absorbed `Softplus` into `Mul` (`fusedActMul`), and at runtime `executable.go` saw `lhsBuf.shape ([1,15,32]) != rhsBuf.shape ([1,1,32])` and fell through to plain `execBinaryInContext(OpTypeMul)` — **silently dropping `Softplus`**.
   - **Fix:** Tightened `ShapesMatchForBinaryFusion` to require `da == db` on every axis and matching non-empty dynamic axis names, and updated `executable.go`'s `fusedActMul` fallback to materialize `execFusedActivationInContext` into a temp buffer before `execBinaryInContext` so an activation can never be dropped.

With both fixes applied, post-bugfix baseline parity reached **`2119/2616 (81.00%)`** (matching the `"go"` backend's `~78–81%`; Ollama uses a slightly different thinking prompt prefix of +4 tok/ex), with `Prefill: 220.3ms (6927.28 tok/s)` (already +10.7% faster than Ollama GPU) and `Decode: 14.3s (175.69 tok/s)`.

### 2. Step-by-Step Decode Optimizations

Ordered by highest reward and lowest complexity, verifying each step on `-n=11`:

1. **Step 1 — Multi-Block Vectorized `ArgMinMax` (`kernels/gomlx/reduce.cu`, `exec_reduce.go`):**
   - *Bottleneck:* `argminmax_f32` launched 1 block of 256 threads for `[1, 248320]` (`321 µs/tok` = 5.7% of decode).
   - *Fix:* Added 2-stage split reduction `argminmax_split_stage1_{f32,f16,bf16,f64}` (128-bit `float4`/`uint4` loads + warp-shuffle block reduce, up to 128 splits/slice) and `argminmax_split_stage2_{f32,f64}` for contiguous `innerStride == 1 && axisDim >= 8192 && numSlices <= 64`, preserving NaN-wins and first-index tie-breaking.
   - *Impact:* `ArgMinMax` dropped **`321 µs → 9.0 µs` (`35.7×` faster)**; decode **`175.69 → 185.73 tok/s` (`+5.7%`)**.
2. **Step 2 — Split-KV FlashDecoding for `FusedScaledDotProductAttention` (`kernels/gomlx/fused.cu`, `exec_fused.go`):**
   - *Bottleneck:* Decode SDPA (`B=1, H=16, KVH=4, S=1, KV=1536, D=256`) launched only `16` blocks on 170 SMs (91% idle), scanning 12 tiles of 128 KV entries sequentially with 14 `__syncthreads()` per tile and no early-skip for masked KV slots.
   - *Fix:* Added 2-stage Split-KV FlashDecoding (`fused_sdpa_splitkv_stage1_{f32,f16,bf16}` + `fused_sdpa_splitkv_reduce_{f32,f16,bf16}`) for `seqLen <= 4 && totalRows <= 64 && kvLen >= 64 && headDim <= 256`: up to 32 KV splits/head (`grid = (totalRows, numSplits)`), `__syncthreads_or` early-skip on all-masked bool chunks, 100% register-resident `q_reg[8]`/`o_reg[8]`, zero inner-loop barriers, and online log-sum-exp combine.
   - *Impact:* Decode **`185.73 → 230.04 tok/s` (`+23.9%`, `-1.04 ms/tok`)**.
3. **Step 3 — Specialized Aligned `M=1` DP4A MMVQ & Direct `FusedMultiDense` (`kernels/gomlx/quant.cu`, `internal/ptx/quant_specs.go`, `exec_quant.go`, `exec_multidense.go`):**
   - *Bottleneck:* `quant_dense_ggml_dp4a_q8_1` used byte-by-byte `read_u32_le`/`read_u16_le` loads, runtime format switch, and `FusedMultiDense` launched 32 extra `fused_split_multi` kernels/token.
   - *Fix:* Made `BlockQ8_1` 8-byte aligned and added specialized `quant_mmvq_m1_{q4_k,q6_k,q8_0,q4_0,q4_1}` and direct multi-output `quant_mmvq_m1_multi_*` kernels (aligned 64-bit `uint2`/`int2` + aligned `uint32_t` scale unpack for `Q4_K`; branch-free 2-byte-aligned `uint16_t` loads for `Q8_0`/`Q4_0`/`Q6_K`; aligned `uint32_t` for `Q4_1`; `#pragma unroll 2` capping all variants at `<= 40` registers for 100% SM occupancy).
   - *Cold-DRAM Micro-Benchmark (`bench_mmvq.go`, RTX 5090):* `lm_head` (`Q4_K`, 357.6 MB) `1,372 → 1,591 GB/s` (`260 → 224 µs`, `+16.0%`); `ffn_gate_up` (`Q4_K`) `1,287 → 1,463 GB/s` (`+13.7%`); `deltanet_in` (`Q8_0`) `1,430 → 1,506 GB/s`; `deltanet_out` (`Q8_0`) `1,225 → 1,336 GB/s`; `Q4_0` `1,498 GB/s`.
   - *Impact:* Decode **`230.04 → 266.98 tok/s` (`+16.1%`, `-0.60 ms/tok`)**, tying Ollama GPU's `9.6s` total wall time.
4. **Step 4 — `FusedLayerNorm` `nVecs <= 1024`, Dual-Output Pre-Norm `Add+RMSNorm`, Post-Norm SiLU Gate (`RMSNormGated`) & `VMOpSoftplus` (`kernels/gomlx/{fused.cu,elem_vm_core.cuh}`, `internal/ptx/elem_vm_specs.go`, `internal/passes/{passes,fuse_layernorm_residual,elem_vm_ops,fuse_elem_vm,fuse_elem_vm_reduce}.go`, `exec_fused.go`, `executable.go`, `builder.go`, `const_hoist.go`, `graph_arena.go`, `exec_cudagraph.go`, `exec_graph_fork.go`):**
   - *Bottleneck:* `exec_fused.go` capped 1-pass `float4` `fused_layernorm_block_f32` at `nVecs <= 512` (`normSize <= 2048` in F32), sending all 65 `normSize = 2560` RMSNorms to the 3-pass scalar kernel; all 64 multi-consumer Pre-Norm residual `Add`s and 24 DeltaNet `RMSNormGated` (`FusedActMul(Silu)`) ran as separate kernels (**88 extra launches/tok**).
   - *Fix:* Raised `layernorm_fwd_block_vec_impl` register cache to `reg[4][8]` (`nVecs <= 1024`, `normSize <= 4096` F32 / `<= 8192` F16/BF16); added `LayerNormResidualPreWriteSum` (fusing multi-consumer/output Pre-Norm `Add` into trailing-axis `FusedLayerNorm` with dual outputs `out` + `sum_out`, skipping the standalone `Add` node) and `LayerNormResidualPostSiLUGate` (fusing `Mul(Silu(z), RMSNorm(x))` directly into `FusedLayerNorm`); added `VMOpSoftplus` to `ElemVM` (fusing `Add(a, dt_bias) → Softplus → Mul(negExpA)` in dynamic prefill).
   - *Impact:* `FusedLayerNorm` avg latency dropped `7.2 → 5.2 µs` and `-88` kernel launches/token were eliminated; Decode **`266.98 → 284.50 tok/s` (`+6.6%`, surpassing Ollama GPU's `278.76 tok/s`)** and Prefill improved **`215.2ms → 207.7ms` (`7090 → 7346 tok/s`)**.
5. **Step 5 — 4-Warp-Per-Row (`quant_mmvq_m1_row4_*`) `M=1` MMVQ for Moderate-`N`, Large-`K` Projections (`kernels/gomlx/quant.cu`, `exec_quant.go`):**
   - *Bottleneck:* `ffn_down` (`N=2560, K=9216`, 32 layers), `deltanet_out` (`N=2560, K=4096`, 24 layers), and `attn_o` (`N=2560, K=4096`, 8 layers) launched only `2560 / 4 = 640` CTAs on 170 SMs (`3.76` CTAs/SM = 31% occupancy + wave tail on critical dependency paths).
   - *Fix:* Added `quant_mmvq_m1_row4_{q4_k,q6_k,q8_0,q4_0,q4_1}` (1 CTA of 4 warps = 128 threads per output row, 16-byte `__shared__ float s_warp[4]` reduction, `39–40` regs, zero VRAM scratch) dispatched when `N <= 4096 && K >= 2048` (`2560` CTAs = `15` CTAs/SM = 100% SM occupancy and 4× fewer serial K-loop iterations per warp).
   - *Impact:* Decode **`280.73 → 293.37 tok/s` (`+4.5%`, `-153 µs/tok`)**, reaching **`+5.2%` faster decode** and **`+17.0%` faster prefill** than Ollama GPU!

### 3. Discarded Experiments

- **In-CTA shared-memory `x → BlockQ8_1` quantization (`mmvq_quant_x_to_smem`):** Tested eliminating the `quant_x_to_q8_1` launch by quantizing `x` into dynamic `__shared__` inside each MMVQ CTA. Hurt occupancy and caused redundant L2 reads at `K=4096`/`9216` (`ffn_down` dropped `1,097 → 550 GB/s`, `deltanet_out` `1,225 → 797 GB/s`) and was still slightly slower at `K=2560` (`deltanet_in` `270 µs` vs `264 µs` pre-quantized). Discarded.
- **Dual-row `mmvq_dot_pair` fused GLU MMVQ (`quant_mmvq_m1_gated_q4_k`):** Tested reading `w_gate` and `w_up` rows together in one warp to skip `fused_glu_act`. Regressed `FusedGatedDense` by `+22%` (`92.5 → 114.5 ms`) because `w_gate[n]` and `w_up[n]` are `13.25 MB` apart (thrashing DRAM row buffers / L2 prefetchers while doubling register pressure and halving CTA count). Kept merged `quant_mmvq_m1_*` + `fused_glu_act`.
- **Branched `addr & 2` 4-lanes/block `Q8_0` MMVQ:** Caused 50/50 warp divergence between odd and even 34-byte `Q8_0` blocks (`deltanet_out` `1,225 → 1,186 GB/s`); replaced with branch-free 8-lanes/block `2 × uint16_t` loads (`1,336 GB/s`).
- **Unbounded compiler loop unrolling on `Q8_0` MMVQ:** Removing `extern __shared__` let `nvcc` unroll `Q8_0` to `48` registers (dropping occupancy from 12 → 10 blocks/SM and regressing `deltanet_out` `1,336 → 1,252 GB/s`, decode `-4 tok/s`); explicit `#pragma unroll 2` locked all MMVQ kernels to `<= 40` registers.
- **Excluding `ActivationSoftplus` from `FuseActMul` in static `S=1` decode:** Although it fused `Add(a, dt_bias) → Softplus → Mul(negExpA)` into 1 `ElemVM` kernel for `[1, 1, 32]`, the 536-byte `ElemVMProgram` argument + interpreter loop was `~1 tok/s` slower on 32-element tensors than `Add` + `FusedActMul(Softplus)` (`276.4` vs `277.3 tok/s`). Kept `FuseActMul` enabled for static `[1, 1, 32]` while keeping `VMOpSoftplus` in `ElemVM` for dynamic prefill (`214.7 → 208.5 ms`).

### 4. Summary Progression (`Qwen3.5-4B-GGUF:Q4_K_M`, `-n=11`, RTX 5090)

| Step | Prefill | Decode | Total Wall | Parity (`matched/2616`) |
|---|---:|---:|---:|---:|
| Initial (broken `Softplus` + dynamic `FuseActMul`) | — | — | — | `0/2616` (`0.00%`) |
| Post-Bugfix Baseline | `220.3 ms` (`6927 tok/s`) | `14.3 s` (`175.69 tok/s`) | `14.5 s` | `2119/2616` (`81.00%`) |
| + Step 1: Multi-block vectorized `ArgMinMax` | `216.8 ms` (`7038 tok/s`) | `13.6 s` (`185.73 tok/s`, `+5.7%`) | `13.8 s` | `2119/2616` (`81.00%`) |
| + Step 2: Split-KV FlashDecoding SDPA | `216.7 ms` (`7043 tok/s`) | `10.9 s` (`230.04 tok/s`, `+23.9%`) | `11.1 s` | `2116/2616` (`80.89%`) |
| + Step 3: Specialized `M=1` DP4A MMVQ + Direct Multi | `215.2 ms` (`7090 tok/s`) | `9.4 s` (`266.98 tok/s`, `+16.1%`) | `9.6 s` | `2123/2616` (`81.15%`) |
| + Step 4: `FusedLayerNorm` (`<=4096` 1-pass + PreWriteSum + SiLUGate) + `VMOpSoftplus` | `207.7 ms` (`7346 tok/s`) | `8.8–9.0 s` (`280.7–284.5 tok/s`) | `9.1–9.2 s` | `2119/2616` (`81.00%`) |
| **+ Step 5: 4-warp/row `quant_mmvq_m1_row4_*` (+ `Q6_K`)** | **`208.5 ms` (`7320.17 tok/s`)** | **`8.6 s` (`293.37 tok/s`, `+67.0%`)** | **`8.8 s`** | **`2121/2616` (`81.08%`)** |
| *Reference: Ollama GPU (`llama.cpp` saved)* | *`250.2 ms` (`6258.94 tok/s`)* | *`9.1 s` (`278.76 tok/s`)* | *`9.6 s`* | *reference* |

*(Unit tests in `decode_opt_test.go` and `quant_opt_test.go` cover `ActivationSoftplus` forward/VJP, dynamic broadcast `FuseActMul` regression, multi-block `ArgMinMax`, Split-KV FlashDecoding SDPA, `LayerNormResidualPreWriteSum` / `LayerNormResidualPostSiLUGate` up to `normSize=4096`, and all 5 `M=1` GGML MMVQ formats (`Q4_K`, `Q6_K`, `Q8_0`, `Q4_0`, `Q4_1`) across 1-warp, 4-warp `row4`, and direct multi-output variants under both `CGO_ENABLED=0` and `-race`.)*

---

## Follow-Up 20: Packed 4-bit `QuantLinear` `M=1` Kernels, Zero-Copy Sibling Multi-Output Fusion & ONNX GenAI Decode Optimizations (`KnightsAnalytics/qwen3-4B-int4`, RTX 5090) (`2026-12-06`)

**Goal & Workload:** Optimize 4-bit `QuantLinear` autoregressive decode on ONNX GenAI models (`KnightsAnalytics/qwen3-4B-int4`, 36 layers, `H=2560`, `Q=32`, `KV=8`, `D=128`, `FFN=9728`, `V=151936`, `MatMulNBits` 4-bit `group_size=32`, `Float16` scales/KV, scalar `uint8(8)` zero-point) while keeping all 4-bit weights stored in their **packed 4-bit format in VRAM** (`N × K/2` bytes, zero unpacking or weight duplication), benchmarked via:
```bash
GOMLX_BACKEND=cuda go run ./benchmarks/generate/ -n=11 -model="KnightsAnalytics/qwen3-4B-int4" \
  -prompt_tokens=1024 -gen_tokens=512 -quiet \
  -teacher_forced=./benchmarks/generate/saved/ort-gpu-qwen3-4b-int4.json
```
Idle-GPU ONNX Runtime CUDA 1.31.1 reference (`ort-gpu-qwen3-4b-int4.json`, 10 warm examples, 1,511 prompt / 4,010 gen tok): `Prefill: 6.7s (227.07 tok/s), Decode: 12.3s (325.02 tok/s, 3.1ms/tok), Wall: 19.0s, MaxRSS: 2.1 GiB`.

### 1. Initial Bottlenecks (`27.71 tok/s` decode, `145.2s` wall)

- **Baseline `QuantLinear` `M=1` path:** With `M >= 2` already using INT8 Tensor Core MMQ (`quant_mmq_linear_*`, giving **`2,819 tok/s`** prefill — **12.5× faster** than ORT CUDA), `M == 1` decode fell back to generic scalar `quant_dense_linear_nf4_float` (nibble-by-nibble loads + runtime integer divisions per element), taking `144.7s` (`27.71 tok/s`).
- **253 unmerged `MatMulNBits` projections & 759 runtime `Reshape`/`Bitcast` views:** Every `MatMulNBits` weight came through `Reshape(Bitcast(Reshape(const_u8), Uint4), N, K)`, blocking `FuseSiblingDense` from seeing `OpTypeConstant` weights and leaving `Q/K/V` (108 launches) and `gate/up` (72 launches) separate.
- **Uncollapsed ONNX-style `SiLU(gate) * up`:** Emitted as `Mul(Mul(gate, Sigmoid(gate)), up)` → 72 `Mul` launches/token instead of 36 `FusedActMul(SiLU)`.
- **Redundant GQA helpers & full-`kvCap` boolean mask (`onnx-gomlx` + `gomlx`):** Each of the 36 `GroupQueryAttention` layers emitted duplicate `Sub`/`Add` position IDs, 72 `Gather(cos_cache/sin_cache)`, and 36 `[1, 1, 1, kvCap]` boolean masks (forcing Split-KV FlashDecoding to split across the full `kvCap=1536` instead of only the active `seqlens_k + 1` tokens, `44.9 µs/layer` = `1.62 ms/tok`).

### 2. Step-by-Step Optimizations

1. **Step 1 — Packed 4-bit `M=1` Vectorized `QuantLinear` Kernels (`kernels/gomlx/quant.cu`, `internal/ptx/quant_specs.go`, `exec_quant.go`):**
   - Added `quant_linear_4bit_m1_{f16,bf16,f32}` (`1` warp/row, `43–44` regs, `0` spills) and `quant_linear_4bit_m1_row4_{f16,bf16,f32}` (`4` warps/row = 1 CTA/row for `N <= 4096 && K >= 1024`, `46–47` regs, `0` spills, `__launch_bounds__(128, 4)`).
   - Operates directly on packed 4-bit `Uint4`/`Int4` weights (`N × K/2` bytes): 4 lanes per 32-element sub-block issue 100% coalesced `128B/warp` `uint32_t` weight loads (`xor_mask = 0x88888888U` for branch-free `Int4` shift), 128-bit L1-cached `uint4`/`float4` activation loads, and shift-based scale/zero-point indexing (zero integer divisions in the inner loop).
   - *Micro-Benchmark (`BenchmarkQuantLinear4BitM1`, RTX 5090):* `lm_head` (`151936×2560`, 209 MB) **`1,387 GB/s`** (`157.7 µs`); `gate`/`down` (`9728×2560` / `2560×9728`) **`~1,425–1,540 GB/s`** pure GPU.
   - *Impact:* Decode jumped **`27.71 → 179.78 tok/s` (`6.5×` faster, `144.7s → 22.2s`)**.
2. **Step 2 — GQA Layer Deduplication & `LayoutBHSD` `QuerySeqLen`/`KVSeqLen` FlashDecoding (`onnx-gomlx/internal/onnxgomlx/microsoft/attention.go`, `gomlx/ml/{nn/sdpa.go,layers/attention/{attention,masks,multiheadattention}.go}`):**
   - Cached per-graph `startPos`, `posIDs`, RoPE `cos`/`sin` `Gather`s (`73 → 3`/tok), `startPosScalar`, and causal masks across all 36 GQA layers in `ctx.ConvertedOutputs`.
   - Enabled `QuerySeqLen`/`KVSeqLen` for `LayoutBHSD` in `gomlx` (`nn.FusedScaledDotProductAttention` and `attention.Core`) and passed `QuerySeqLen=[1]` + `KVSeqLen=seqlens_k+1` directly on single-token decode (`qSeqLen == 1`, `local_window_size <= 0`), eliminating all 36 `GreaterOrEqual` mask kernels and letting `fused_sdpa_splitkv_stage1` partition only the active `[0..seqlens_k]` tokens.
   - *Impact:* `FusedScaledDotProductAttention` dropped **`44.9 → 13.5 µs` (`3.3×` faster)**; `-n=3` warm decode jumped **`186.9 → 250.4 tok/s`** (`-1.4 ms/tok`).
3. **Step 3 — Zero-Copy Constant `Reshape`/`Bitcast` Folding, Zero-Copy Multi-Pointer `FusedMultiDense` (`IsLinear4Bit`) & Self-Gated `SiLU` Collapsing (`builder.go`, `ops_quant.go`, `internal/passes/{passes,fuse_act_mul,fuse_sibling_dense}.go`, `kernels/gomlx/quant.cu`, `internal/ptx/quant_specs.go`, `exec_quant.go`, `exec_multidense.go`, `executable.go`, `exec_cudagraph.go`, `graph_arena.go`):**
   - Folded static `Reshape`/`Bitcast` chains over `Constant`s (`SharedConstants`, `constBuf`, single-use `constBytes`) into zero-copy aliased `OpTypeConstant`s before fusion passes (**`253 → 0` `Bitcast`s**, **`975 → 297` `Reshape`s** per token, **0 extra VRAM**).
   - Extended `FuseActMul` to collapse self-gated `Mul(FusedActMul(g, g, Sigmoid), up)` into a single `FusedActMul(g, up, ActivationSilu)` (**`72 → 36` `Mul`s/token**).
   - Extended `FuseSiblingDense` with zero-copy `IsLinear4Bit` multi-pointer `FusedMultiDense` grouping (skipping `prepareMergedWeightsLocked` so **0 bytes of merged weights are allocated**): merges `Q+K+V` (3→1) and `gate+up` (2→1) into `quant_linear_4bit_m1_multi_{f16,bf16,f32}` (`61–62` regs, `0` spills) on `M=1` and `q8QuantCache`-sharing MMQ loops on `M >= 2`, cutting `FusedQuantizedDense` launches **`253 → 145` per token** and wiring `getOrQuantizeXQ8M1InContext` into `execGGMLMMVQM1InContext` as well.
   - *Impact:* `-n=3` warm decode jumped **`250.4 → 296.4 tok/s`**; full `-n=11` warm decode reached **`262.04 tok/s` (`15.3s`)**, bringing **Total Wall time to `15.8s` vs ORT CUDA `19.0s` (`20%` faster end-to-end)**!

### 3. Discarded Experiments

- **2-step `BlockQ8_1` + `__byte_perm(0x6420/0x7531)` + `__dp4a` `M=1` `QuantLinear` (`quant_mmvq_m1[_row4]_linear_4bit`):** Benchmarked head-to-head against direct FP32 `quant_linear_4bit_m1_f16` on RTX 5090 (`BenchmarkQuantLinear4BitM1`): on Blackwell's FP32 ALU throughput, unpacking 8 nibbles in FP32 is already 100% hidden behind DRAM latency (`lm_head` `1,387 GB/s` vs DP4A `1,395 GB/s`), while DP4A's extra `quant_x_to_q8_1` launch added **`+2.3–2.5 µs`** on every projection (`gate` `18.5 vs 16.2 µs`, `down` `19.4 vs 17.0 µs`, `o_proj` `14.9 vs 12.6 µs`, `q_proj` `15.3 vs 12.9 µs`, `k_proj` `12.7 vs 10.2 µs`) and lowered `-n=3` decode (`238.3 vs 250.4 tok/s`) and parity (`99.19% vs 99.33%`). Discarded in favor of the faster, exact direct FP32 kernel.
- **Dual-row per warp (`linear_4bit_dot_row2`):** Processing 2 adjacent rows per warp in `quant_linear_4bit_m1_multi` raised register usage from `61 → 72` with `12B` register spills and halved CTA count on `QKV`, regressing `-n=3` decode **`296.4 → 272.5 tok/s` (`-8.1%`)**. Reverted.
- **Omitting `minBlocksPerMultiprocessor` (`__launch_bounds__(128)` vs `__launch_bounds__(128, 4)`):** Caused `nvcc` to cap `quant_linear_4bit_m1_row4_f16` at 32 registers with `16B` local memory spills; restoring `__launch_bounds__(128, 4)` eliminated all spills (`46` regs, `0` stack).

### 4. Summary Progression (`KnightsAnalytics/qwen3-4B-int4`, `-n=11 -prompt_tokens=1024 -gen_tokens=512`, RTX 5090)

| Step | Prefill (1,511 tok) | Decode (4,010 tok) | Total Wall | MaxRSS | Parity vs ORT |
|---|---:|---:|---:|---:|---:|
| Baseline (`quant_dense_linear_nf4_float` `M=1`) | `536 ms` (`2819 tok/s`) | `144.7 s` (`27.71 tok/s`) | `145.2 s` | `3.7 GiB` | — |
| + Step 1: Packed 4-bit `M=1` kernels (`1-warp` + `row4`) | `535.9 ms` (`2819.5 tok/s`) | `22.2 s` (`179.78 tok/s`, `6.5×`) | `22.8 s` | `3.7 GiB` | `4465/4522` (`98.74%`) |
| **+ Steps 2 & 3: GQA dedup/`KVSeqLen` + Zero-Copy Multi-4bit + Self-SiLU** | **`531.2 ms` (`2844.73 tok/s`)** | **`15.3 s` (`262.04 tok/s`, `9.5×`)** | **`15.8 s`** | **`3.7 GiB`** | **`4466/4522` (`98.76%`)** |
| *Reference: ORT CUDA 1.31.1 (`ort-gpu-qwen3-4b-int4.json`)* | *`6.7 s` (`227.07 tok/s`)* | *`12.3 s` (`325.02 tok/s`)* | *`19.0 s`* | *`2.1 GiB`* | *reference* |

*(Unit tests `TestQuantLinear4BitM1`, `TestQuantLinear4BitM1MultiAndSelfSilu`, and `BenchmarkQuantLinear4BitM1` in `quant_mmq_test.go` verify `Uint4`/`Int4`, `Float16`/`BFloat16`/`Float32` activations and scales, all zero-point modes, bias/activations, zero-copy `Bitcast` folding, zero `mergedWeights` allocation, `FuseActMul` self-gated SiLU collapsing, and `M=1`/`M=8` CUDA Graph capture/replay under both `CGO_ENABLED=0` and `-race`.)*

---

## Follow-Up 21: GQA-Grouped, 128-Bit Vectorized Split-KV FlashDecoding (`264.95 → 288.32 tok/s`, KV Slope `1.09 → 0.19 µs/kv_tok`)

Per-example decode profiling on `KnightsAnalytics/qwen3-4B-int4` (`-n=11 -prompt_tokens=1024 -gen_tokens=512`, RTX 5090) against ORT CUDA 1.31.1 revealed a sharp linear scaling gap with active KV cache length (`avg_kv = prompt + gen/2`):
- **Post-FU20 GoMLX CUDA:** `3.37 ms + 1.09 µs × avg_kv` (`ex=8` `avg_kv=153`: `3.53 ms` vs ORT `3.05 ms`; `ex=10` `avg_kv=696`: `4.13 ms` vs ORT `3.10 ms`, `+1.03 ms`).
- **ORT CUDA 1.31.1:** `3.04 ms + 0.08 µs × avg_kv`.
- **Root cause (`GOMLX_OP_PROFILE=50`):** `fused_sdpa_splitkv_stage1_f16` launched 1 CTA per query head (loading K and V `4×` redundantly for GQA `H=32, KVH=8`) using scalar element-by-element loads (`load_norm_val`) with `expf()` and 3 separate scratch allocations per call (`22.6 µs/layer` = `0.81 ms/tok` at `kv_len ~ 470`).

### 1. Kernel & Host Changes (`kernels/gomlx/fused.cu`, `internal/ptx/gen_fused.ptx`, `exec_fused.go`, `decode_opt_test.go`)

1. **GQA-Grouped, 128-Bit Vectorized Split-KV Stage 1 (`fused_sdpa_splitkv_gqa_{vec16,vec32}_{f32,f16,bf16}`):**
   - **GQA tile sharing (`≤ 4` query heads per CTA):** 1 CTA of 256 threads (8 warps, `__launch_bounds__(256, 2)`) per `(batch, kv_head, g_tile, seq_pos, kv_split)` loads K and V **once** and updates up to 4 query heads simultaneously (`4×` less KV DRAM traffic for `GQA=4`), handling arbitrary `group_size` via `g_tiles = ceil(group_size / 4)` and `g_cnt = min(4, remaining)`.
   - **128-bit `uint4`/`float4` loads + concurrent K/V prefetching:** Extracted `ln_unpack_vec<Mode>` so each sub-warp issues both `k_vec[...]` and `v_vec[...]` 128-bit global loads before the 4 Q·K dot products + sub-warp `__shfl_xor_sync` reductions, overlapping `V`'s DRAM latency with K-dot compute.
   - **Sub-warp geometry (`vec16` vs `vec32`):**
     - `SubLanes=16` (`16` sub-warps/CTA → 16 KV tokens in parallel) for `head_dim <= 128` (`F16`/`BF16`) or `<= 64` (`F32`); pairs of 16-lane sub-warps merge in registers via `__shfl_xor_sync(..., 16)` and all `≤ 4` heads reduce in parallel across 4×64 thread groups in `16.6 KB` shared memory after a single `__syncthreads()`.
     - `SubLanes=32` (`8` warps/CTA) for `head_dim <= 256` (`F16`/`BF16`) or `<= 128` (`F32`) in `8.2 KB` shared memory.
   - **Zero spills & fast math:** Unrolling the epilogue `g ∈ [0..3]` kept `o_reg[4][VEC]`, `w_max[4]`, `w_sum[4]` 100% register-resident (**`0` bytes stack frame, `0` spills** across all 6 kernels; `92` regs for `vec16_f16/bf16`, `70` regs for `vec16_f32`, `95` regs for `vec32_f16/bf16`, `71` regs for `vec32_f32`), reused shared memory via a `union` (`smem.q` / `smem.wout`), switched `expf` → `__expf` in both stage 1 and `sdpa_splitkv_reduce_impl`, and clamped `chunk >= NUM_SUB` so short `kv_limit` steps dynamically exit unused splits early (and stage 2 skips their `part_out` loads via `sc != 0.0f`).
2. **Single Merged Split-KV Scratch Allocation (`allocSDPASplitKVScratchInContext` in `exec_fused.go`):**
   - Packed `partOut`, `partMax`, and `partSum` into a single 256-byte-aligned scratch buffer (cutting 6 alloc/free calls to 2 per SDPA op) and dispatched `fused_sdpa_splitkv_gqa_{vec16,vec32}_{f32,f16,bf16}` for `seqLen <= 4, totalRows <= 64, kvLen >= 64, headDim <= 256`, 16-byte aligned pointers, no bias, and `MaskMode == 0 || (MaskMode == 1 && MaskHeadStride == 0)`.

### 2. Cold-DRAM Micro-Benchmark Tuning (`BenchmarkSDPASplitKVGQA/ColdDRAM`, 36 Distinct KV Buffers = 226 MB, RTX 5090)

| Variant (`F16, H=32, KVH=8, D=128, kvCap=1536`) | `kv=150` | `kv=470` | `kv=700` | `kv=1024` | `kv=1536` | `kv=1536` BW |
|---|---:|---:|---:|---:|---:|---:|
| `128` thr, `32` splits, sequential K→V load | `7.82 µs` | `9.33 µs` | `11.72 µs` | `13.55 µs` | `16.73 µs` | `376 GB/s` |
| `128` thr, `32` splits, + concurrent K+V prefetch | `7.70 µs` | `8.99 µs` | `10.81 µs` | `12.31 µs` | `14.86 µs` | `423 GB/s` |
| `256` thr, `32` splits, + K+V prefetch, unclamped `chunk` | `8.62 µs` | `8.95 µs` | `10.73 µs` | `11.48 µs` | `13.03 µs` | `483 GB/s` |
| `256` thr, `21` splits (1 CTA/SM) *(discarded)* | `7.70 µs` | `9.02 µs` | `10.91 µs` | `12.60 µs` | `14.02 µs` | `449 GB/s` |
| `256` thr, `42` splits + `s_scales[64]` *(discarded)* | `8.43 µs` | `9.28 µs` | `11.62 µs` | `12.56 µs` | `14.28 µs` | `441 GB/s` |
| **`256` thr, `32` splits + K+V prefetch + `chunk >= NUM_SUB` (kept)** | **`8.14 µs`** | **`8.99 µs`** | **`10.77 µs`** | **`11.54 µs`** | **`13.13 µs`** | **`479 GB/s`** |

- *Discarded:* Raising `numSplits` to `42` (2 CTAs/SM with `s_scales[64]`) expanded `part_out` (`512 → 672 KB`) and stage-2 loop overhead (`42` vs `32`), regressing all lengths (`14.28 vs 13.13 µs` at `kv=1536`); dropping to `21` splits (`1` CTA/SM) under-saturated DRAM latency at `kv >= 1024` (`14.02 vs 13.13 µs`).

### 3. End-to-End Impact (`KnightsAnalytics/qwen3-4B-int4`, `-n=11 -prompt_tokens=1024 -gen_tokens=512`, RTX 5090)

| Metric (10 warm examples, 1,511 prompt / 4,010 gen tok) | Post-FU20 | Post-FU21 (GQA Vec Split-KV) | ORT CUDA 1.31.1 |
|---|---:|---:|---:|
| Prefill | `523.2 ms` (`2887.8 tok/s`) | **`523.4 ms` (`2887.1 tok/s`)** | `6.7 s` (`227.1 tok/s`) |
| Decode | `15.1 s` (`264.95 tok/s`, `3.77 ms/tok`) | **`13.9 s` (`288.32 tok/s`, `3.47 ms/tok`, `+8.8%`)** | `12.3 s` (`325.02 tok/s`, `3.08 ms/tok`) |
| Total Wall | `15.6 s` | **`14.4 s` (`32%` faster than ORT)** | `19.0 s` |
| Decode KV-Length Fit | `3.37 ms + 1.09 µs/kv_tok` | **`3.39 ms + 0.19 µs/kv_tok` (`5.7×` lower slope)** | `3.04 ms + 0.08 µs/kv_tok` |
| `ex=10` (`avg_kv=696`) Decode | `4.13 ms/tok` (`+1.03 ms` vs ORT) | **`3.52 ms/tok` (`+0.42 ms` vs ORT, `-0.61 ms/tok`)** | `3.10 ms/tok` |
| Parity vs ORT | `4466/4522` (`98.76%`) | **`4468/4522` (`98.81%`, `2/11` exact)** | reference |

*(Unit tests `TestSDPASplitKVGQAVec` covering `BHSD`/`BSHD`, `Float16`/`BFloat16`/`Float32`, `vec16`/`vec32`, partial-lane `D=80`, GQA group sizes `1/2/4/6/8`, `QuerySeqLen`/`KeyValueSeqLen` including zero/padded/mixed batch lengths, bool masks, causal, and CUDA Graph capture/replay, plus `BenchmarkSDPASplitKVGQA` in `decode_opt_test.go`, all pass under `CGO_ENABLED=0` and `-race`.)*

---

## Follow-Up 22: 6-in-1 `FuseAttentionQKVPrep` Pass & Kernel (`288.32 → 306.60 tok/s`, `-180` Launches/Token)

After Follow-Up 21 eliminated the SDPA KV-length scaling gap (`1.09 → 0.19 µs/kv_tok`), the remaining gap vs ORT CUDA 1.31.1 on `KnightsAnalytics/qwen3-4B-int4` was dominated by the constant per-token intercept (`3.39 ms` vs ORT `3.04 ms`, `+0.35 ms/tok`): every attention layer executed **6 tiny sequential kernels** (`q_norm`, `k_norm`, `q_rope`, `k_rope`, `k_dus`, `v_dus` — touching only `12 KB` total per layer, `216` launches/token across 36 layers) plus `Reshape`/`Transpose([0,2,1,3])` views between `QKV FusedMultiDense` and `FusedScaledDotProductAttention`.

### 1. Compile-Time Pass & Kernel (`internal/passes/fuse_qkv_prep.go`, `kernels/gomlx/fused.cu`, `internal/ptx/{fused_specs.go,gen_fused.ptx}`, `exec_rope.go`, `executable.go`)

1. **`FuseAttentionQKVPrep` Compile-Time IR Pass (priority `70`, after `FuseSiblingDense` and `FuseDecomposedNorm`):**
   - Groups eligible 4D split-half (full or partial, `dimStart == 0`, `headDim <= 256`) `FusedRoPE` pairs sharing `(cos, sin, dtype, seqAxis, B, S, headDim, rotaryHalfDim)` within non-overlapping consumer windows (preventing cross-layer mis-pairing when `cos`/`sin` are shared across all 36 layers).
   - Walks backwards through single-use `Reshape` (any layout-preserving reshape of `B*H*S*D` elements, such as Qwen3's `[B, S, H*D] → [B*S*H, D]`) and `Transpose([0,2,1,3])` view chains to absorb optional upstream `q_norm`/`k_norm` (`FusedLayerNorm` with `IsRMSNorm && !IsL2Norm && !HasBeta && ResidualMode == None`, supporting arbitrary `Epsilon` and `GammaOffset`).
   - Looks forward from `kRope` to absorb a sole-consumer 4D KV-cache `DynamicUpdateSlice` along `seqAxis` (requiring compile-time constant `0` starts on the other 3 axes) plus a sibling `vDUS` sharing the same `(seqAxis, posScalar)` and cache/update shape (peeling `V`'s `Reshape`/`Transpose` views too).
   - Anchors at `leadID = max(qOut, kOut, vOut)` with deduplicated external inputs on `g.Nodes[leadID].Inputs` so `builder.go`'s `lastUse` and `tryReuseInputLocked` preserve **zero-copy in-place KV cache donation** (`past_present_share_buffer`) under both eager execution and CUDA Graphs, while disconnecting absorbed intermediates for `PruneDead`.
2. **Zero-Spill 6-in-1 Kernel (`fused_qkv_prep_{f32,f16,bf16}`, `47–48` regs, `0` bytes stack / `0` spills, `0` smem):**
   - 1 warp (`32` lanes, `4` warps/CTA = `128` threads, `__launch_bounds__(128, 4)`) per `(b, head, s)` vector across `rows_q + rows_k + rows_v` (`48` warps = `12` CTAs for Qwen3-4B decode).
   - Applies optional RMSNorm (`warp_reduce_sum_f32` + `rsqrtf` + `gamma + gamma_offset`), full or partial split-half RoPE (supporting `F32` `cos`/`sin` on `F16`/`BF16` activations), `BSHD↔BHSD` strided layout conversion, and clamped device-scalar KV-cache scatter for K and V in a single launch.

### 2. Profile & End-to-End Impact (`KnightsAnalytics/qwen3-4B-int4`, `-n=11 -prompt_tokens=1024 -gen_tokens=512`, RTX 5090)

- **Op-Count Reduction (`GOMLX_OP_PROFILE=50`, 100 decode steps):**
  - `FusedLayerNorm`: **`145 → 73` / tok** (all 72 `q_norm + k_norm` absorbed)
  - `FusedRoPE`: **`72 → 0` / decode tok** (all 72 decode RoPE launches absorbed)
  - `DynamicUpdateSlice`: **`72 → 36` / tok** (all 6 prep ops per layer run as 1 single `5.4 µs` `FusedQKVPrep` launch)
  - `Reshape`: **`188 → 45` / tok** (`-143`/tok); `Transpose`: **`144 → 37` / tok** (`-107`/tok); `FusedQuantizedDense` now accounts for **`71.6%`** of total GPU time.

| Metric (10 warm examples, 1,511 prompt / 4,010 gen tok) | Post-FU21 (Step #1) | Post-FU22 (Step #2) | ORT CUDA 1.31.1 |
|---|---:|---:|---:|
| Prefill | `523.4 ms` (`2887.1 tok/s`) | **`523.9 ms` (`2884.4 tok/s`)** | `6.7 s` (`227.1 tok/s`) |
| Decode | `13.9 s` (`288.32 tok/s`, `3.47 ms/tok`) | **`13.0 s` (`306.60 tok/s`, `3.26 ms/tok`, `+6.3%`)** | `12.3 s` (`325.02 tok/s`, `3.08 ms/tok`) |
| Total Wall | `14.4 s` (`32%` faster than ORT) | **`13.6 s` (`40%` faster than ORT)** | `19.0 s` |
| Decode KV-Length Fit | `3.39 ms + 0.19 µs/kv_tok` | **`3.19 ms + 0.17 µs/kv_tok` (`-0.20 ms` intercept)** | `3.04 ms + 0.08 µs/kv_tok` |
| `ex=8` (`avg_kv=153`) | `3.41 ms/tok` (`+0.37 ms` vs ORT) | **`3.21 ms/tok` (`+0.16 ms` vs ORT)** | `3.05 ms/tok` |
| `ex=10` (`avg_kv=696`) | `3.52 ms/tok` (`+0.42 ms` vs ORT) | **`3.31 ms/tok` (`+0.21 ms` vs ORT)** | `3.10 ms/tok` |
| Parity vs ORT | `4468/4522` (`98.81%`) | **`4465/4522` (`98.74%`)** | reference |

*(Unit test `TestFuseAttentionQKVPrep` in `decode_opt_test.go` verifies Qwen3-style `F16 BHSD` `S=1`/`S=5` donated & non-donated KV caches with out-of-range `pos` clamping, Llama-style `F32 BSHD` no-norm `S=4`, Qwen3.5/Gemma-style `BF16` partial RoPE `D=256, halfD=32` with `F32` `cos`/`sin` and `GammaOffset=1.0`, and 2-layer shared `cos`/`sin` non-interference; `sizeof(QKVPrepSpec) == 216` is checked in `internal/ptx/ptx_test.go`; all pass under `CGO_ENABLED=0` and `-race`.)*

---

## Follow-Up 23: High-Bandwidth `group_size=32` 4-Bit `QuantLinear` `M=1` Kernels (`306.60 → 419.19 tok/s`, `+29%` Faster Decode & `1.88×` Faster End-to-End vs ORT CUDA)

After Follow-Up 22, `FusedQuantizedDense` accounted for **`71.6%`** of total GPU time on `KnightsAnalytics/qwen3-4B-int4`. Adding a 36-layer cold-DRAM microbenchmark (`BenchmarkQuantLinear4BitM1ColdDRAM`, streaming all 2.26 GB of layer weights out of L2 cache) exposed why the 4 per-layer projections were lagging `lm_head` (`1,473 GB/s`):
- `linear_4bit_dot_row` ran a generic per-iteration inner loop with `switch (spec.ws_dt)`, `if (block_wz)`, `if (eff_zp != 0.0f)`, `if (block_ws)`, runtime shifts `blk >> shift`, 32-bit (`uint32_t`) weight loads (`4` bytes/lane), 8 `I2F` conversions + 7 `FADD`s (`sx`) per 8 nibbles, and `61` registers on `multi` (`8` CTAs/SM → wave-2 tail on `QKV_multi`'s `1,536` CTAs) while `row4` launched `2,560` CTAs on `o_proj`/`down_proj` (`1.50` waves on 170 SMs).

### 1. Kernel & Dispatch Optimizations (`kernels/gomlx/quant.cu`, `internal/ptx/gen_quant.ptx`, `exec_quant.go`, `quant_mmq_test.go`)

1. **Zero-Branch `group_size=32`, `Float16`-Scale Fast Path (`linear_4bit_dot_row_g32_f16s` + `dot8_q4_h2magic_f32`):**
   - **64-bit coalesced `uint2` weight loads:** `2` lanes per 32-element block load `8` bytes = `16` packed 4-bit weights (`256 B/warp`, `512` elements/warp/iteration — exact divisor of `K = 2560, 4096, 9728`), halving weight load instructions, `w_scale` loads, and loop iterations.
   - **IEEE FP16 `0x64006400` magic nibble unpack with folded integer zero-point & FP32 accumulation:** Maps each 4-bit nibble pair `(n_i, n_{i+4})` via `((q4 >> shift) & 0x000F000F) | 0x64006400` → `__hsub2(..., __float2half2_rn(1024.0f + zp))` → `__half22float2` → 4-way ILP FP32 FMA (`__fmaf_rn`), eliminating all 8 `I2F` instructions, all 7 `sx` `FADD`s, and every inner-loop branch/switch while preserving 100% FP32 accumulation (zero FP16 overflow risk) and keeping packed 4-bit weights unchanged in VRAM.
2. **2-Warp/Row (`row2`) & Low-Register Multi-Output Specialized Kernels (`__launch_bounds__(128, 6)`):**
   - Added `quant_linear_4bit_m1_g32_f16s_{f16,bf16,f32}` (`55` regs, `0` spills), `quant_linear_4bit_m1_row2_g32_f16s_{f16,bf16,f32}` (`2` warps/row, `2` rows/CTA with CTA-uniform loop for arbitrary odd/even `N`, `56` regs, `0` spills — launching `1,280` CTAs for `N = 2560` to fit in 1 single wave on RTX 5090), and `quant_linear_4bit_m1_multi_g32_f16s_{f16,bf16,f32}` (`54` regs vs `61`, `0` spills, eliminating the local `QuantLinear4BitM1Spec` copy and using a tight `if/else if` segment resolver).
   - Dispatched automatically in `exec_quant.go` whenever `wsMode == 2 && wsBlkShift == 0 && wsDT == Float16 && (wzMode == 0 || (wzMode == 1 && wzDT in {Int8, Uint8}))` and 8-byte aligned `wPtr` (`row2` for `N <= 4096 && K >= 1024`, `1-warp` for larger `N`, `multi_g32_f16s` for sibling groups).

### 2. Cold-DRAM Micro-Benchmark (`BenchmarkQuantLinear4BitM1ColdDRAM`, RTX 5090 = 1,792 GB/s Peak)

| Qwen3-4B Shape (36-layer cold DRAM) | Pre-FU23 | `#pragma unroll 1` *(discarded)* | **`#pragma unroll 2` (kept)** | Speedup |
|---|---:|---:|---:|---:|
| `QKV_multi` `(4096+1024+1024)×2560` | `14.43 µs` (`613 GB/s`) | `9.09 µs` (`973 GB/s`) | **`8.18 µs` (`1,081 GB/s`)** | **`1.76×`** |
| `o_proj` `2560×4096` | `8.80 µs` (`670 GB/s`) | `5.82 µs` (`1,013 GB/s`) | **`5.88 µs` (`1,003 GB/s`)** | **`1.50×`** |
| `gate_up_multi` `(9728+9728)×2560` | `27.85 µs` (`1,006 GB/s`) | `19.69 µs` (`1,423 GB/s`) | **`19.23 µs` (`1,457 GB/s`)** | **`1.45×`** |
| `down_proj` `2560×9728` | `17.47 µs` (`802 GB/s`) | `11.37 µs` (`1,232 GB/s`) | **`11.08 µs` (`1,264 GB/s`)** | **`1.58×`** |
| `lm_head` `151936×2560` | `148.6 µs` (`1,473 GB/s`) | `136.3 µs` (`1,605 GB/s`) | **`136.1 µs` (`1,607 GB/s`, `89.7%` peak)** | **`1.09×`** |
| **36-layer GEMV Sum (`2.26 GB`)** | **`2.617 ms` (`864 GB/s`)** | `1.797 ms` (`1,259 GB/s`) | **`1.733 ms` (`1,305 GB/s`, `-0.884 ms/tok`)** | **`1.51×`** |

- *Discarded:* `#pragma unroll 1` lowered register count from `54–56 → 42–47`, but regressed `QKV_multi` (`1,081 → 973 GB/s`), `gate_up_multi` (`1,457 → 1,423 GB/s`), and `down_proj` (`1,264 → 1,232 GB/s`) because keeping 2 `uint2` loads (`16 B/thread`) in flight via `#pragma unroll 2` hid DRAM latency better than the extra occupancy.

### 3. End-to-End Progression (`KnightsAnalytics/qwen3-4B-int4`, `-n=11 -prompt_tokens=1024 -gen_tokens=512`, RTX 5090)

| Stage (10 warm examples, 1,511 prompt / 4,010 gen tok) | Prefill | Decode | Total Wall | Decode KV-Length Fit | Parity vs ORT |
|---|---:|---:|---:|---:|---:|
| Baseline (`quant_dense_linear_nf4_float` `M=1`) | `536 ms` (`2819 tok/s`) | `144.7 s` (`27.71 tok/s`) | `145.2 s` | — | — |
| Follow-Up 20 (Packed 4-bit `M=1` + Multi + GQA dedup) | `523.2 ms` (`2888 tok/s`) | `15.1 s` (`264.95 tok/s`, `3.77 ms/tok`) | `15.6 s` | `3.37 ms + 1.09 µs/kv_tok` | `4466/4522` (`98.76%`) |
| Follow-Up 21 (GQA Vec Split-KV FlashDecoding) | `523.4 ms` (`2887 tok/s`) | `13.9 s` (`288.32 tok/s`, `3.47 ms/tok`) | `14.4 s` | `3.39 ms + 0.19 µs/kv_tok` | `4468/4522` (`98.81%`) |
| Follow-Up 22 (6-in-1 `FuseAttentionQKVPrep`) | `523.9 ms` (`2884 tok/s`) | `13.0 s` (`306.60 tok/s`, `3.26 ms/tok`) | `13.6 s` | `3.19 ms + 0.17 µs/kv_tok` | `4465/4522` (`98.74%`) |
| **Follow-Up 23 (`g32_f16s` `uint2` + `h2magic` + `row2`)** | **`523.0 ms` (`2889 tok/s`)** | **`9.5 s` (`419.19 tok/s`, `2.38 ms/tok`)** | **`10.1 s`** | **`2.31 ms + 0.18 µs/kv_tok`** | **`4466/4522` (`98.76%`)** |
| *Reference: ORT CUDA 1.31.1 (`ort-gpu-qwen3-4b-int4.json`)* | *`6.7 s` (`227.1 tok/s`)* | *`12.3 s` (`325.02 tok/s`, `3.08 ms/tok`)* | *`19.0 s`* | *`3.04 ms + 0.08 µs/kv_tok`* | *reference* |

- **vs ORT CUDA 1.31.1:** **`12.7×`** faster prefill, **`+29.0%`** faster decode (`1.27×–1.31×` faster on every single example), and **`1.88×`** faster end-to-end (`10.1s` vs `19.0s`), with packed 4-bit weights preserved in VRAM.
- *(Verified with `TestQuantLinear4BitM1` including odd-`N` `row2` `N=255`/`129` and large-`N` `1-warp` `N=4097`, `TestQuantLinear4BitM1MultiAndSelfSilu`, and `BenchmarkQuantLinear4BitM1ColdDRAM` under both `CGO_ENABLED=0` and `-race`.)*

---

## Follow-Up 24: 1D ChannelsLast Convolutions, Transposed `col2im`, Zero-Im2Col Tensor Core Implicit-GEMM, `ElemVM` Reg8 & Dynamic CUDA Graph Deferral (`facebook/mms-tts-eng` `369.6 → 110.3 ms` Single-Run / `92.7 ms` Steady-State, `3.35×–4.0×` Faster)

Profiling Meta's VITS Text-to-Speech model (`facebook/mms-tts-eng`, `go-huggingface/benchmarks/tts/`, ~1m18s of 16 kHz speech across 10 variable-length chunks) with `GOMLX_OP_PROFILE=20` and `GOMLX_CUDA_GRAPH_DEBUG=1` exposed five major bottlenecks causing `cuda` (`369.6 ms`, `212×` realtime) to lag PyTorch CUDA TF32 (`282 ms`, `273×`) and `xla:cuda` (`109.7 ms`, `714×`):

1. **Missing `WithDynamicAxes` in `go-huggingface/models/tts/vits/synthesizer.go`:** Both `getStage1Exec` and `getStage2Exec` called `exec.Compile(dynShapes...)` without `exec.WithDynamicAxes(...)`, causing every chunk with a distinct length to miss the dynamic cache and recompile a new static graph (`#2..#11`) + capture a one-off CUDA Graph right inside the timed loop (`~65–125 ms` overhead).
2. **1D ChannelsLast `ConvGeneral` fell through to generic N-D scalar `im2col_b4` (`72.8%` of GPU time, `185 ms/run`):**
   - `tryExecConv2DNHWCInContext` only handled `Rank == 4` (2D), so all 1D NLC (`[B, T, C]`) HiFi-GAN/WaveNet/FFN convolutions ran generic 64-bit divmod `im2col_b4` with uncoalesced `[B*T, C_in, K]` layout and transposed `[K, C_in, C_out]` kernels on every call.
   - Transposed 1D convolutions (`vitsConvTranspose1d`, `InputDilations = [8]` / `[2]`, `K = 16` / `4`) filled 87.5% zeros in `im2col` (allocating up to **524 MiB** scratch for a single upsampler!) and executed **8×** redundant GEMM FLOPs.
   - Large-`T` HiFi-GAN residual blocks (`T = 30k–226k`, `C = 32–128`, `K = 3, 7, 11`, `dil = 1, 3, 5`) materialized **~5.4 GB/chunk** of `im2col` VRAM traffic even though `input` fit in RTX 5090's 96 MiB L2 cache.
3. **`FuseConvBiasAct` only handled 2D and lacked `LeakyRelu` (`Where` = `13.2%`, `33.5 ms/run`; `Add` = `4.6 ms/run`):** None of the 94 Stage 2 1D convs fused `bias`, `residual`, or `activation.LeakyReluWith(x, alpha)` (`Where(GreaterOrEqual(x, 0), x, Mul(x, alpha))`).
4. **`.local` stack spilling in `fused_elem_vm_vec_f32` (`__local_depot1[288]`):** Runtime-indexed `ElemVMVec<float, 4> r[16]` spilled 288 bytes/thread to local memory, causing standalone `LeakyRelu` clusters to take `29–40 µs` instead of VRAM-bandwidth speed.
5. **One-off dynamic CUDA Graph captures & unnecessary cuDNN init for 1D convs:** Capturing a CUDA Graph on the very first observation of every unique dynamic shape key wasted `~3–6 ms` per chunk, and `analyzeCUDAGraphEligibility` unconditionally set `cf.usesCuDNN = true` for 1D `ConvGeneral` (triggering lazy `dlopen(libcudnn)` + two `cudnnCreate` calls taking `~15–18 ms` despite 1D convs never calling cuDNN).

### 1. What Worked

1. **1D NLC Fast Paths & Zero-Atomic Transposed `col2im_1d_nlc` (`kernels/gomlx/conv_pool_bn.cu`, `internal/ptx/conv_specs.go`, `exec_conv.go`):**
   - Added `tryExecConv1DNLCInContext` covering 1D `[B, T, C]` with `[K, C_in, C_out]` (KIO) or `[K, C_out, C_in]` (KOI) kernels across `Float32`, `Float64`, `Float16`, `BFloat16`:
     - Zero-copy `1×1` pointwise direct `cuBLASLt`/`cuBLAS` GEMM.
     - Transposed 1D conv (`InputDilation > 1, Stride == 1, KDilation == 1`): `cols[B*T_in, K*C_out] = input @ W_t` GEMM (**`inDil×` fewer FLOPs**, **`16×` smaller scratch** for HiFi-GAN `S=8, K=16`) + zero-atomic coalesced `col2im_1d_nlc_vec4_f32` / `col2im_1d_nlc_{f32,f64,f16,bf16}` summing only `ceil(K/inDil)` non-zero taps with fused bias, residual, and activation (`ReLU`, `LeakyReLU(param)`, `GELUApprox`).
     - Vectorized `im2col_2d_nhwc` (`H=1`, adding `im2col_2d_nhwc_vec8_b2` for F16/BF16 and `im2col_2d_nhwc_b8` for F64) + zero-transpose `cuBLASLt`/`cuBLAS` GEMM for small-`T` / large-`C` 1D convs and 1D `dKernel`.
   - Cut `ConvGeneral` GPU time in half immediately (`185 → 98 ms/run`).
2. **Zero-Im2Col Ampere+ Tensor Core Implicit-GEMM 1D Conv (`kernels/gomlx/conv1d_tc.cu`, `internal/ptx/gen_conv1d_tc.ptx`, `exec_conv.go`):**
   - Added lazy-loaded `compute_80` module `ModuleConv1DTC` with zero-spill (`0` `.local`), zero-bank-conflict (`sA` stride `36`, `sB` stride `BN+8`), `BK=32` Tensor Core implicit-GEMM kernels (`conv1d_implicit_gemm_tf32_{n32,n64}` using `mma.sync.m16n8k8` with `BM=64,BN=32` / `BM=128,BN=64`, and `conv1d_implicit_gemm_{f16,bf16}_{n32,n64}` using `mma.sync.m16n8k16`) with fused bias, residual, and activation (`ReLU`/`LeakyReLU`/`GELUApprox`) in registers.
   - Dispatched for large-`T` 1D convs (`outS >= 4096 && cIn <= 128 && im2colBytes >= 8 MiB`, respecting `notf32` for `Float32`), eliminating `~5.4 GB/chunk` of im2col VRAM traffic and dropping `ConvGeneral` to **`66.9 ms/run`** (`2.93×` faster than baseline).
3. **1D `FuseConvBiasAct` + Parameterized `LeakyRelu` Epilogue (`internal/passes/{passes,fuse_conv_bias_act}.go`, `kernels/gomlx/fused.cu`, `exec_conv.go`):**
   - Extended `FuseConvBiasAct` to both 1D NLC (standard, transposed, depthwise) and 2D NHWC convs, reordered residual fusion before activation fusion (`Conv + Bias + Residual + Act`), and matched both `FusedActivation(LeakyRelu)` and decomposed `Where(x >= 0, x, x * alpha)` (preserving full FP64 `ActivationParam`).
   - Added `act_param` fast path to `fused_bias_act[_res]_vec4_f32` and scalar `{f32,f64,f16,bf16}` kernels. Cut standalone `Where` launches by `45%` (`830 → 460`) and `Add` launches by `29%`.
4. **Register-Resident 8-Slot `FusedElemVM` (`kernels/gomlx/elem_vm_core.cuh`, `elem_vm.cu`, `internal/passes/{elem_vm_ops,fuse_elem_vm}.go`, `exec_elem_vm.go`):**
   - Templated `elem_vm_exec_f32_vec4_rf` on `ElemVMRegFile8` (8 explicit struct fields accessed via `switch(idx & 7)`), shrinking `.local` stack frame from `288 → 28 B` (zero register-file spills!) and dispatching `fused_elem_vm_vec_reg8_f32` automatically whenever `spec.NumRegs <= 8`. Cut remaining `Where` (`LeakyRelu`) GPU time another `30%` (`28.7 → 19.3 µs` avg).
5. **Dynamic-Shape CUDA Graph Capture Deferral, 2D-Only cuDNN Flag & Peak Arena Sizing (`builder.go`, `exec_cudagraph.go`, `graph_arena.go`, `go-huggingface/models/tts/vits/synthesizer.go`):**
   - Fixed `vits/synthesizer.go` to call `exec.WithDynamicAxes(...)` before `exec.Compile(dynShapes...)` so dynamic backends compile Stage 1 & Stage 2 once instead of per chunk.
   - Deferred CUDA Graph capture on `hasDynamicShapes` executables until a concrete shape key is seen a 2nd time (`seenCount >= 1`), eliminating wasted captures on one-off variable-length inputs while preserving full CUDA Graph replay on repeated shapes (`modeltests -warmup=2`, bucketed batches, multi-run loops).
   - Restricted `cf.usesCuDNN = true` to 4D (2D) convs (avoiding lazy `libcudnn` init on 1D-only models), tracked `peakHighWater` in `graphCaptureArena`, and added 1D conv scratch estimation to `estimateGraphArenaBytes`.

### 2. What Was Attempted & Discarded

- **Legacy cuDNN 2D (`[B, 1, T, C]`) for 1D Audio Convolutions:** Mapping 1D `[B, T, C]` to 2D NHWC `[B, 1, T, C]` in `cudnnConvolutionForward` was **`3.0×` slower** than vectorized `im2col_2d_nhwc + cuBLAS` (`295 ms` vs `98 ms` on `ConvGeneral`, warmup `837 ms` vs `158 ms`) because legacy `cudnnGetConvolutionForwardAlgorithm_v7` selects poor tiles for `H=1, W=100k` and triggers heavy per-shape Blackwell JIT compilation. Discarded for 1D convs (cuDNN remains enabled for 2D NHWC `>= 20 MiB`).
- **3-Stage `cp.async` Pipeline in `conv1d_tc.cu`:** Tripling shared memory (`9.5 → 28.4 KB`) cut SM occupancy and moving `cvt.rna.tf32.f32` into the inner MMA loop (`4×` more converts) regressed `56512×128, K=11` from `291 → 350 µs` and `113024×64, K=11` from `158 → 194 µs`. Discarded in favor of `BK=32` single-stage pre-converted TF32 with zero-bank-conflict SMEM strides.
- **`BM=64, BN=128` 3rd TF32 Tile Variant (`conv1d_implicit_gemm_tf32_n128`):** Slightly slower than `m64n64`/`m128n64` on `48384×128` (`300` vs `268 µs`) and bloated PTX JIT warmup (`138 → 643 ms`). Discarded; using `BM=128, BN=64, BK=32` (`256` threads) for all `cOut > 32` cut `113024×64` by `27%` (`183 → 144 µs`) and kept PTX compact.
- **Deferring `cuBLASLt` Plan Creation on Dynamic Shapes (`cublasLtSeen`):** Regressed `cuda:nograph` (`109.5 → 115.0 ms`) because `cublasGemmEx` uses cuBLASLt internally on CUDA 12/13, so skipping `tryExecCuBLASLtGemmEpilogueInContext` merely added an extra `fused_bias_act` kernel launch without avoiding internal heuristic overhead. Reverted.

### 3. End-to-End Progression (`facebook/mms-tts-eng`, `go-huggingface/benchmarks/tts/`, ~1m18s 16 kHz Audio, 10 Chunks, RTX 5090)

| Runtime / Stage | Warmup / Compile | Synthesis Wall (`-runs=1`) | Steady-State (`-runs=10`) | Speed (`×` realtime) | RTF | MaxRSS | Parity vs PyTorch (`modeltests`) |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline `cuda` (before FU24) | `199 ms` | `369.6 ms` | — | `212×` | `0.0047` | `1.1 GiB` | `cos=0.9983` |
| + 1D NLC `col2im` & `im2col_2d_nhwc` (`nograph`) | `158 ms` | `219.6 ms` | — | `357×` | `0.0028` | `884 MiB` | `cos=0.9983` |
| + 1D `FuseConvBiasAct` (`Bias+Res+LeakyRelu`) | `162 ms` | `199.0 ms` | — | `394×` | `0.0025` | `900 MiB` | `cos=0.9983` |
| + `ElemVM` Reg8 (`0`-spill `fused_elem_vm_vec_reg8_f32`) | `158 ms` | `195.8 ms` | — | `400×` | `0.0025` | `888 MiB` | `cos=0.9983` |
| + Zero-im2col `ModuleConv1DTC` (`n32`/`m128n64`) | `148 ms` | `154.8 ms` | — | `506×` | `0.0020` | `956 MiB` | `cos=0.9982` |
| + `vits` `WithDynamicAxes` + Dynamic Graph Deferral + 2D-only cuDNN (`cuda`) | **`136 ms`** | **`110.3 ms`** | **`92.7 ms`** | **`710×` / `845×`** | **`0.0014` / `0.0012`** | **`852 MiB`** | `cos=0.9982` (`16.4 ms` modeltest) |
| `cuda:nograph` (after FU24) | **`137 ms`** | **`104.2 ms`** | — | **`752×`** | **`0.0013`** | **`840 MiB`** | `cos=0.9982` |
| `cuda:notf32` (strict IEEE FP32, after FU24) | **`133 ms`** | **`171.9 ms`** | — | **`456×`** | **`0.0022`** | **`849 MiB`** | **`cos=1.000000`** (`rmse=7e-6`) |
| *Reference: PyTorch CUDA FP32 (cuDNN)* | *~1.0 s* | *`954 ms`* | — | *`81×`* | *`0.0124`* | *`2.3 GiB`* | *reference* |
| *Reference: PyTorch CUDA TF32 (cuDNN)* | *~300 ms* | *`282 ms`* | — | *`273×`* | *`0.0037`* | *`2.4 GiB`* | *reference* |
| *Reference: GoMLX `xla:cuda` (TwoBits TF32)* | *`37.0 s`* | *`109.7 ms`* | — | *`714×`* | *`0.0014`* | *`3.3 GiB`* | *`cos=0.998+`* |

*(Verified with `TestConv1DNLCFastPaths`, `TestElemVMReg8FastPathAndDynamicGraphDeferral`, `ptx_test.go` struct ABI assertions, full `CGO_ENABLED=0 go test ./...` & `go test -race ./...`, and `go-huggingface/modeltests` `facebook-mms-tts-eng` + `baai-bge-small-en-v1.5`.)*

---

## Follow-Up 25: Image Classification Vision Suite (`NCHW` Convs, 2D Depthwise, Pooling, Fusions, Full `ReduceMin`/`ReduceMax` & Quantized Dense) (`2026-12-17`)

**Workload & Benchmark Command (RTX 5090 `sm_120`, 170 SMs, CUDA 13.5, ONNX Runtime v1.32.0 CUDA, PJRT XLA CUDA v0.116):**
```bash
GOMLX_BACKEND=<cuda|onnx:cuda|xla:cuda> go run -tags=onnx \
  github.com/gomlx/go-huggingface/benchmarks/image_classification \
  -model=<model> -limit=512 -batch=16 -preload -dtype=<dtype>
```

**Baseline Diagnosis (`GOMLX_OP_PROFILE=4`):**
SafeTensors NHWC/transformer models (`microsoft/resnet-50` `5,293 img/s`, `google/vit-base-patch16-224` `2,066 img/s`) already beat both `onnx:cuda` (`2,785` / `1,882`) and `xla:cuda` (`5,031` / `1,903`). All six ONNX `NCHW` vision models (`mobilenet_v2`, `mobilenetv3_small`, `mobilenetv4_conv_small`, `convnext-tiny`, `PP-OCRv6_small_det_onnx`, `tasmania-mewc-hgnetv2-b4`) hit six clear bottlenecks:
1. **No 2D depthwise conv kernel:** `ConvGeneral` routed 2D depthwise ops (`ChannelGroupCount == C_in`) through generic 64-bit divmod `im2col_b4` + `gc=C` `N=1` batched GEMM + `strided_copy` transpose (`ConvNeXt-Tiny:f32` `7×7` depthwise averaged `795.8 µs/call`, 83.7% of total GPU time).
2. **No 2D `NCHW` standard/`1×1`/grouped/transposed conv fast paths:** All `NCHW` convolutions fell back to `im2col_b4` + `strided_copy` output transpose (`MobileNetV2:f32` 85.2%, `HGNetV2-B4:f32` 88.9%).
3. **Slow N-D `ReduceWindow`:** `PP-OCRv6_small_det_onnx` spent `35.9%` (`584.2 µs/call`) in generic N-D `reduce_window`.
4. **Unfused `NCHW` conv bias / residual / activation / `Clamp` (ReLU6):** `Clamp` alone took `12.1%` of `MobileNetV2:f32`, `FusedActivation`+`Add` took `13.5%` of `MobileNetV3-Small` and `12.6%` of `MobileNetV4-Small`.
5. **Single-block full-tensor `ReduceMin`/`ReduceMax`:** `DynamicQuantizeLinear` in `q8`/`int8`/`uint8` models ran 1-block reductions over millions of floats (`92.2%` of `MobileNetV2:q8` at `1,166 µs/call`, `49.2%` of `ConvNeXt-Tiny:q8` at `2,095 µs/call`).
6. **Large-`M` `QuantLinear`/`QuantNF4` `FusedQuantizedDense`:** `ConvNeXt-Tiny` (`M = 50,176`) fell back to naive scalar `quant_dense_linear_nf4_float` / `quant_dense_linear_int_matmul` (`94.3%` of `q4f16` at `8,102 µs/call`, `89.4%` of `bnb4` at `5,172 µs/call`, `47.1%` of `q8` at `6,378 µs/call`).

### Step 1: Direct 2D Depthwise Convolution Kernels (`NCHW` & `NHWC`, `F32`/`F64`/`F16`/`BF16`/`I32`)

- Added `Conv2DDepthwiseSpec` (`88 B`, `internal/ptx/conv_specs.go`), `exec_conv_dw2d.go` (`tryExecConv2DDepthwiseInContext` wired ahead of `im2col` in `exec_conv.go` so `Int32` `ConvInteger` depthwise is accelerated too), and 3 zero-im2col / zero-transpose CUDA kernel families in `kernels/gomlx/conv_pool_bn.cu`:
  - `conv2d_depthwise_nchw_smem_{f32,f64,f16,bf16,i32}`: `blockDim=(32, 8)` computing `32×16` output tiles (2 rows/thread) with cooperative dynamic shared-memory input halo + kernel cache (converting `F16`/`BF16` → `F32` once per pixel instead of `kH×kW` times, zero inner-loop bounds checks, unrolled `3×3`/`5×5`/`7×7` stride-1 paths) for `oW >= 20 && smemBytes <= 16 KiB`.
  - `conv2d_depthwise_nchw_{f32,f64,f16,bf16,i32}`: 1-thread-per-output coalesced kernel for small L1-resident spatial maps (`7×7`, `14×14`, `18×18`) with 100% active warp lanes.
  - `conv2d_depthwise_nhwc_vec4_f32` & `conv2d_depthwise_nhwc_{f32,f64,f16,bf16,i32}`: coalesced channel-inner NHWC kernels with arbitrary kernel layouts (`OIHW`/`HWIO`/`HWOI`) and depth multipliers (`mult >= 1`).
- Verified with `TestConv2DDepthwiseFastPaths` (17 cases including CUDA Graph capture/replay, `CGO_ENABLED=0`, `-race`) and end-to-end ArgMax/logit parity (`16/16` matches on `ConvNeXt-Tiny:f32/f16` vs `onnx:cuda`/`go`, `MobileNetV2:f32/f16`, `MobileNetV3-Small:f16`, `HGNetV2-B4:f32`). *(Note: on `ConvNeXt-Tiny:f16`, both `cuda` and `go` match `f32` predictions (`16/16`, `max |diff| = 0.029`), whereas `onnx:cuda` and `xla:cuda` suffer FP16 variance overflow in decomposed LayerNorm.)*

#### Step 1 Results (`img/s`, `-limit=512 -batch=16 -preload`, RTX 5090)

| Model | DType | Baseline `cuda` | **After Step 1** | Gain | `onnx:cuda` | `xla:cuda` | vs `onnx:cuda` | vs `xla:cuda` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `resnet-50` | `f32` | 5,293.0 | **5,298.8** | 1.00× | 2,784.9 | 5,031.2 | **1.90×** | **1.05×** |
| `vit-base-patch16-224` | `f32` | 2,065.5 | **2,071.6** | 1.00× | 1,881.7 | 1,903.3 | **1.10×** | **1.09×** |
| `mobilenet_v2_1.0_224` | `f32` | 2,557.4 | **5,406.0** | **2.11×** | 5,658.3 | 10,843.3 | 0.96× | 0.50× |
| `mobilenet_v2_1.0_224` | `f16` | 2,801.6 | **5,750.7** | **2.05×** | 4,593.9 | 13,919.0 | **1.25×** | 0.41× |
| `mobilenet_v2_1.0_224` | `q8` | 121.5 | **123.0** | 1.01× | 2,035.2 | error | 0.06× | — |
| `mobilenet_v2_1.0_224` | `int8` | 121.5 | **123.1** | 1.01× | 2,166.1 | error | 0.06× | — |
| `mobilenet_v2_1.0_224` | `uint8` | 121.5 | **123.1** | 1.01× | 2,033.0 | error | 0.06× | — |
| `mobilenet_v2_1.0_224` | `q4` | 2,560.3 | **5,409.2** | **2.11×** | 5,718.4 | 10,529.9 | 0.95× | 0.51× |
| `mobilenet_v2_1.0_224` | `bnb4` | 2,568.0 | **5,410.0** | **2.11×** | 5,727.3 | 10,923.7 | 0.94× | 0.50× |
| `mobilenetv3_small_100.lamb_in1k` | `f32` | 6,262.4 | **11,188.4** | **1.79×** | 6,745.4 | 15,247.6 | **1.66×** | 0.73× |
| `mobilenetv3_small_100.lamb_in1k` | `f16` | 6,856.6 | **11,367.1** | **1.66×** | 6,440.4 | 15,477.7 | **1.76×** | 0.73× |
| `mobilenetv3_small_100.lamb_in1k` | `q8` | 506.7 | **516.4** | 1.02× | 2,507.4 | error | 0.21× | — |
| `mobilenetv3_small_100.lamb_in1k` | `int8` | 506.9 | **516.8** | 1.02× | 2,528.8 | error | 0.20× | — |
| `mobilenetv3_small_100.lamb_in1k` | `uint8` | 506.8 | **516.2** | 1.02× | 2,495.3 | error | 0.21× | — |
| `mobilenetv3_small_100.lamb_in1k` | `q4` | 6,244.4 | **11,201.2** | **1.79×** | 6,717.3 | 14,788.9 | **1.67×** | 0.76× |
| `mobilenetv3_small_100.lamb_in1k` | `bnb4` | 6,271.8 | **11,160.2** | **1.78×** | 6,739.5 | 15,105.0 | **1.66×** | 0.74× |
| `mobilenetv4_conv_small.e2400_r224_in1k` | `f32` | 6,056.2 | **9,736.5** | **1.61×** | 8,704.8 | 15,405.2 | **1.12×** | 0.63× |
| `mobilenetv4_conv_small.e2400_r224_in1k` | `f16` | 6,809.3 | **10,631.5** | **1.56×** | 8,277.8 | 16,542.5 | **1.28×** | 0.64× |
| `mobilenetv4_conv_small.e2400_r224_in1k` | `q8` | 372.8 | **377.3** | 1.01× | 3,535.1 | error | 0.11× | — |
| `mobilenetv4_conv_small.e2400_r224_in1k` | `int8` | 373.2 | **377.5** | 1.01× | 3,559.2 | error | 0.11× | — |
| `mobilenetv4_conv_small.e2400_r224_in1k` | `uint8` | 374.1 | **377.4** | 1.01× | 3,431.8 | error | 0.11× | — |
| `mobilenetv4_conv_small.e2400_r224_in1k` | `q4` | 6,069.6 | **9,754.2** | **1.61×** | 8,593.1 | 17,390.1 | **1.14×** | 0.56× |
| `mobilenetv4_conv_small.e2400_r224_in1k` | `bnb4` | 6,051.8 | **9,761.8** | **1.61×** | 8,615.9 | 15,624.3 | **1.13×** | 0.62× |
| `convnext-tiny-224` | `f32` | 761.9 | **3,550.6** | **4.66×** | 3,079.2 | 4,690.3 | **1.15×** | 0.76× |
| `convnext-tiny-224` | `f16` | 894.0 | **4,419.3** | **4.94×** | 4,742.1 | 7,394.8 | 0.93× | 0.60× |
| `convnext-tiny-224` | `q8` | 32.1 | **32.6** | 1.02× | 225.9 | error | 0.14× | — |
| `convnext-tiny-224` | `int8` | 37.9 | **38.5** | 1.02× | 235.3 | error | 0.16× | — |
| `convnext-tiny-224` | `uint8` | 32.1 | **32.6** | 1.02× | 223.0 | error | 0.15× | — |
| `convnext-tiny-224` | `q4f16` | 51.5 | **54.1** | **1.05×** | 4,323.9 | 7,158.6 | 0.01× | 0.01× |
| `convnext-tiny-224` | `q4` | 51.8 | **54.8** | **1.06×** | 2,737.8 | 4,603.1 | 0.02× | 0.01× |
| `convnext-tiny-224` | `bnb4` | 83.1 | **90.8** | **1.09×** | 2,796.9 | 4,569.1 | 0.03× | 0.02× |
| `PP-OCRv6_small_det_onnx` | `f32` | 1,093.7 | **1,522.2** | **1.39×** | 5,153.4 | 9,117.9 | 0.30× | 0.17× |
| `tasmania-mewc-hgnetv2-b4` | `f32` | 954.5 | **1,423.4** | **1.49×** | 2,107.9 | 4,112.6 | 0.68× | 0.35× |
| `tasmania-mewc-hgnetv2-b4` | `f16` | 1,125.9 | **1,642.7** | **1.46×** | 2,567.5 | 6,243.9 | 0.64× | 0.26× |

### Step 2: Fast 2D `NCHW` Standard, `1×1` Pointwise, Grouped & Transposed `ConvGeneral` (`exec_conv_nchw.go`, `exec_cudnn.go`, `internal/cudnn/cudnn.go`)

- **Zero-copy `1×1` pointwise `NCHW` GEMM (`tryExecConv2DNCHWInContext`):**
  - `outHW == 1` (e.g. Squeeze-and-Excite `[B, C_in, 1, 1] → [B, C_out, 1, 1]`): single `cuBLAS` GEMM `[B, C_in] @ [C_out, C_in]^T`.
  - General `1×1` (`outHW > 1`): single `cublasGemmStridedBatchedEx` (`strideA = 0` broadcasting `kernel[C_out, C_in]` across all `B` batches directly into `out[B, C_out, outHW]` — zero im2col, zero scratch, zero transpose).
- **Optional cuDNN `TensorNCHW` (`internal/cudnn/cudnn.go`, `exec_cudnn.go`):**
  - Extended `Conv2DPlanKey` with `IsNCHW` and `Groups` (binding `cudnnSetConvolutionGroupCount`). Unlike `NHWC`, `NCHW` + `OIHW` matches cuDNN's native layout with **zero filter transpose** and **zero im2col**, unlocking Winograd / implicit-GEMM Tensor Core kernels across all symmetric-padded `Float32`/`Float16`/`BFloat16` standard & grouped convolutions.
- **Transposed 2D `NCHW` (`col2im_2d_nchw_{f32,f64,f16,bf16}`) & Coalesced `im2col_2d_nchw_b{2,4,8}` (`kernels/gomlx/conv_pool_bn.cu`, `internal/ptx/conv_specs.go`):**
  - For `InputDilation > 1` (`ConvTranspose`, e.g. `PP-OCRv6` `2×2` upsamplers): runs `[C_out*kH*kW, C_in] @ input` (`inDilH*inDilW`× fewer FLOPs & smaller scratch) + zero-atomic coalesced `col2im_2d_nchw_*`.
  - For asymmetric padding, `Float64`, and `cuda:nocudnn`: coalesced `im2col_2d_nchw_b{2,4,8}` producing `[B, C_in*kH*kW, oH*oW]` + zero-transpose strided-batched GEMM.
- Verified with `TestConv2DNCHWFastPaths` (24 cases across both `notf32` and `notf32,nocudnn`, `CGO_ENABLED=0`, `-race`, CUDA Graph capture/replay) and end-to-end ArgMax/logit parity (`16/16` matches on `MobileNetV2:f32/f16`, `MobileNetV3-Small:f32`, `MobileNetV4-Small:f32`, `PP-OCRv6:f32`, `HGNetV2-B4:f32`). *(Note: `cuda:nocudnn` also jumped strongly — `MobileNetV2:f32` `8,308 img/s`, `HGNetV2-B4:f32` `2,238 img/s`, `HGNetV2-B4:f16` `2,717 img/s`.)*

#### Step 2 Results (`img/s`, `-limit=512 -batch=16 -preload`, RTX 5090)

| Model | DType | Baseline `cuda` | Step 1 `cuda` | **After Step 2** | Step | Cumul. | `onnx:cuda` | `xla:cuda` | vs `onnx:cuda` | vs `xla:cuda` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `resnet-50` | `f32` | 5,293.0 | 5,298.8 | **5,303.8** | 1.00× | 1.00× | 2,784.9 | 5,031.2 | **1.90×** | **1.05×** |
| `vit-base-patch16-224` | `f32` | 2,065.5 | 2,071.6 | **2,076.6** | 1.00× | 1.01× | 1,881.7 | 1,903.3 | **1.10×** | **1.09×** |
| `mobilenet_v2_1.0_224` | `f32` | 2,557.4 | 5,406.0 | **8,282.0** | 1.53× | **3.24×** | 5,658.3 | 10,843.3 | **1.46×** | 0.76× |
| `mobilenet_v2_1.0_224` | `f16` | 2,801.6 | 5,750.7 | **8,930.2** | 1.55× | **3.19×** | 4,593.9 | 13,919.0 | **1.94×** | 0.64× |
| `mobilenet_v2_1.0_224` | `q4` | 2,560.3 | 5,409.2 | **8,338.3** | 1.54× | **3.26×** | 5,718.4 | 10,529.9 | **1.46×** | 0.79× |
| `mobilenet_v2_1.0_224` | `bnb4` | 2,568.0 | 5,410.0 | **8,328.8** | 1.54× | **3.24×** | 5,727.3 | 10,923.7 | **1.45×** | 0.76× |
| `mobilenetv3_small_100.lamb_in1k` | `f32` | 6,262.4 | 11,188.4 | **14,275.7** | 1.28× | **2.28×** | 6,745.4 | 15,247.6 | **2.12×** | 0.94× |
| `mobilenetv3_small_100.lamb_in1k` | `f16` | 6,856.6 | 11,367.1 | **14,818.3** | 1.30× | **2.16×** | 6,440.4 | 15,477.7 | **2.30×** | 0.96× |
| `mobilenetv3_small_100.lamb_in1k` | `q4` | 6,244.4 | 11,201.2 | **14,281.3** | 1.27× | **2.29×** | 6,717.3 | 14,788.9 | **2.13×** | 0.97× |
| `mobilenetv3_small_100.lamb_in1k` | `bnb4` | 6,271.8 | 11,160.2 | **14,126.9** | 1.27× | **2.25×** | 6,739.5 | 15,105.0 | **2.10×** | 0.94× |
| `mobilenetv4_conv_small.e2400_r224_in1k` | `f32` | 6,056.2 | 9,736.5 | **13,802.0** | 1.42× | **2.28×** | 8,704.8 | 15,405.2 | **1.59×** | 0.90× |
| `mobilenetv4_conv_small.e2400_r224_in1k` | `f16` | 6,809.3 | 10,631.5 | **15,345.0** | 1.44× | **2.25×** | 8,277.8 | 16,542.5 | **1.85×** | 0.93× |
| `mobilenetv4_conv_small.e2400_r224_in1k` | `q4` | 6,069.6 | 9,754.2 | **13,826.9** | 1.42× | **2.28×** | 8,593.1 | 17,390.1 | **1.61×** | 0.80× |
| `mobilenetv4_conv_small.e2400_r224_in1k` | `bnb4` | 6,051.8 | 9,761.8 | **13,764.4** | 1.41× | **2.27×** | 8,615.9 | 15,624.3 | **1.60×** | 0.88× |
| `convnext-tiny-224` | `f32` | 761.9 | 3,550.6 | **3,541.0** | 1.00× | **4.65×** | 3,079.2 | 4,690.3 | **1.15×** | 0.75× |
| `convnext-tiny-224` | `f16` | 894.0 | 4,419.3 | **4,567.2** | 1.03× | **5.11×** | 4,742.1 | 7,394.8 | 0.96× | 0.62× |
| `PP-OCRv6_small_det_onnx` | `f32` | 1,093.7 | 1,522.2 | **2,097.6** | 1.38× | **1.92×** | 5,153.4 | 9,117.9 | 0.41× | 0.23× |
| `tasmania-mewc-hgnetv2-b4` | `f32` | 954.5 | 1,423.4 | **2,848.2** | 2.00× | **2.98×** | 2,107.9 | 4,112.6 | **1.35×** | 0.69× |
| `tasmania-mewc-hgnetv2-b4` | `f16` | 1,125.9 | 1,642.7 | **3,723.7** | 2.27× | **3.31×** | 2,567.5 | 6,243.9 | **1.45×** | 0.60× |

### Step 3: Fast 2D `NCHW` Spatial & Warp-Collaborative Global `ReduceWindow` (`kernels/gomlx/conv_pool_bn.cu`, `exec_conv.go`)

- Added `ReduceWindow2DNCHWSpec` (`56 B`, `internal/ptx/conv_specs.go`) and two zero-div/mod 2D `NCHW` pooling kernel families supporting `Sum`, `Product`, `Max`, and `Min` with exact IEEE NaN propagation across `Float32`, `Float64`, `Float16`, and `BFloat16`:
  - `reduce_window_2d_nchw_{f32,f64,f16,bf16}`: pre-clamped `[ih_lo, ih_hi) × [iw_lo, iw_hi)` window bounds with zero inner-loop branches and hoisted op dispatch, coalesced along `oW`.
  - `reduce_window_2d_nchw_global_{f32,f64,f16,bf16}`: warp-collaborative (1 warp = 32 lanes per output, 4 warps/CTA, contiguous-row linear sweep + `__shfl_down_sync`) for global and large-window pooling (`winH*winW >= 32 && outH*outW <= 16`).
- Verified with `TestReduceWindow2DNCHWFastPaths` (11 cases including NaN propagation, asymmetric padding, dilation, global pooling, and CUDA Graph capture/replay under `CGO_ENABLED=0` and `-race`) and `16/16` ArgMax parity on `PP-OCRv6` and `HGNetV2-B4`.

#### Step 3 Highlights (`img/s`, `-limit=512 -batch=16 -preload`, RTX 5090)

| Model | DType | Baseline `cuda` | Step 2 `cuda` | **After Step 3** | Step | Cumul. | `onnx:cuda` | `xla:cuda` | vs `onnx:cuda` | vs `xla:cuda` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PP-OCRv6_small_det_onnx` | `f32` | 1,093.7 | 2,097.6 | **6,561.1** | **3.13×** | **6.00×** | 5,153.4 | 9,117.9 | **1.27×** | 0.72× |
| `tasmania-mewc-hgnetv2-b4` | `f32` | 954.5 | 2,848.2 | **2,960.1** | 1.04× | **3.10×** | 2,107.9 | 4,112.6 | **1.40×** | 0.72× |
| `tasmania-mewc-hgnetv2-b4` | `f16` | 1,125.9 | 3,723.7 | **3,918.8** | 1.05× | **3.48×** | 2,567.5 | 6,243.9 | **1.53×** | 0.63× |
| `mobilenet_v2_1.0_224` | `f32` / `f16` | 2,557 / 2,802 | 8,282 / 8,930 | **8,465 / 9,219** | 1.02–1.03× | **3.31× / 3.29×** | 5,658 / 4,594 | 10,843 / 13,919 | **1.50× / 2.01×** | 0.78× / 0.66× |
| `mobilenetv3_small_100` | `f32` / `f16` | 6,262 / 6,857 | 14,276 / 14,818 | **14,350 / 15,309** | 1.01–1.03× | **2.29× / 2.23×** | 6,745 / 6,440 | 15,248 / 15,478 | **2.13× / 2.38×** | 0.94× / 0.99× |
| `mobilenetv4_conv_small` | `f32` / `f16` | 6,056 / 6,809 | 13,802 / 15,345 | **14,101 / 15,808** | 1.02–1.03× | **2.33× / 2.32×** | 8,705 / 8,278 | 15,405 / 16,543 | **1.62× / 1.91×** | 0.92× / 0.96× |

### Step 4: Two-Stage Multi-Block 128-Bit Vectorized Full-Tensor `ReduceMax` / `ReduceMin` / `ReduceSum` / `ReduceProduct` (`kernels/gomlx/reduce.cu`, `exec_reduce.go`)

- Previously, full-tensor reductions (`outSize == 1`) other than `Float32` `ReduceSum` launched only **1 single 256-thread block** on 170 SMs — making `DynamicQuantizeLinear`'s `ReduceMin`/`ReduceMax` over millions of floats take `92.2%` of `MobileNetV2:q8` (`1,166 µs/call`) and `49.2%` of `ConvNeXt-Tiny:q8` (`2,095 µs/call`).
- Added deterministic 2-stage multi-block 128-bit vectorized kernels (`reduce_all_stage1_{f32,f64,f16,bf16}` + `reduce_all_stage2_{f32,f64,f16,bf16}`) for `outSize == 1 && inSize >= 2048` across all 4 float dtypes and all 4 arithmetic reduction ops (`Sum`, `Product`, `Max`, `Min`), using `float4`/`double2`/`uint4` loads, hoisted op dispatch, warp-shuffle block reductions, a `<= 2 KiB` stream-pooled/arena partial buffer, and exact IEEE NaN propagation.
- Verified with `TestReduceAllMultiBlockFastPaths` (13 cases including odd tails, NaN propagation, and CUDA Graph capture/replay under `CGO_ENABLED=0` and `-race`).

#### Step 4 Highlights (`img/s`, `-limit=512 -batch=16 -preload`, RTX 5090)

| Model | DType | Baseline `cuda` | Step 3 `cuda` | **After Step 4** | Step | Cumul. | `onnx:cuda` | vs `onnx:cuda` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `mobilenet_v2_1.0_224` | `q8` / `int8` / `uint8` | 121.5 | 123.0 | **2,259 / 2,260 / 2,250** | **18.4×** | **18.6×** | 2,035 / 2,166 / 2,033 | **1.11× / 1.04× / 1.11×** |
| `mobilenetv3_small_100` | `q8` / `int8` / `uint8` | 506.8 | 517.0 | **4,678 / 4,718 / 4,693** | **9.1×** | **9.3×** | 2,507 / 2,529 / 2,495 | **1.87× / 1.87× / 1.88×** |
| `mobilenetv4_conv_small` | `q8` / `int8` / `uint8` | 373.4 | 377.7 | **3,394 / 3,410 / 3,397** | **9.0×** | **9.1×** | 3,535 / 3,559 / 3,432 | 0.96× / 0.96× / 0.99× |
| `convnext-tiny-224` | `q8` / `int8` / `uint8` | 32.1 / 37.9 / 32.1 | 32.6 / 38.5 / 32.6 | **62.4 / 91.5 / 62.3** | **1.91–2.38×** | **1.94–2.41×** | 225.9 / 235.3 / 223.0 | 0.28× / 0.39× / 0.28× |

### Step 5: Large-`M` Dequant + `cuBLASLt` Tensor Core GEMM for `QuantLinear` & `QuantNF4` (`kernels/gomlx/quant.cu`, `exec_quant_dequant_gemm.go`, `exec_quant.go`, `graph_arena.go`)

- Previously, `FusedQuantizedDense` with `QuantLinear` (when `QuantizedMatmul=false`, e.g., ONNX `MatMulNBits` `q4`/`q4f16`, or pre-quantized 8-bit `X` `q8`/`int8`/`uint8`) and `QuantNF4` (`bnb4`) fell through to warp-per-output scalar kernels (`quant_dense_linear_nf4_float` / `quant_dense_linear_prequant`) that re-read and dequantized `W` `M` separate times (`M` up to `50,176` in `ConvNeXt-Tiny`), taking `92–94%` of total runtime (`~54–91 img/s`).
- Added two general coalesced dequantization kernels in `kernels/gomlx/quant.cu`:
  - `quant_dequant_linear_nf4_to_float`: dequantizes `QuantLinear` (`Int8`/`Uint8`/`Int4`/`Uint4`/`Int2`/`Uint2`, packed or unpacked, with arbitrary block scale/zero-point) and `QuantNF4` weights into `Float32`/`Float16`/`BFloat16`, preserving `WeightLayout` (`[K, N]` or `[N, K]`) with zero transpose.
  - `quant_dequant_x_to_float`: dequantizes pre-quantized `Int8`/`Uint8` activations `x[M, K]` (per-tensor, per-row, per-col-block, or per-row-col-block scales & zero-points) into `Float32`/`Float16`/`BFloat16`.
- Added `execLinearNF4DequantGemmInContext` (`exec_quant_dequant_gemm.go`) for `M >= 8` (float output, non-`Int32` bias, non-`SwiGLU`), dispatching to `cuBLASLt` Tensor Core GEMM with fused bias/ReLU/GELU epilogue (falling back to `cuBLAS` GEMM + `fused_bias_act`), and updated `graph_arena.go` scratch estimates for CUDA Graph capture.
- Verified with `TestLinearNF4LargeMDequantGemm` & `TestPreQuantizedXLargeMDequantGemm` (covering `Uint4`/`Int4` packed, `Int8`/`Uint8`, `NF4`, `F32`/`F16`/`BF16`, both weight layouts, pre-quantized `X`, activations, and CUDA Graph capture/replay under `CGO_ENABLED=0` and `-race`) and `16/16` ArgMax parity on `ConvNeXt-Tiny` (`q4`/`bnb4` vs `xla:cuda` max diff `0.002–0.003`, `q4f16` vs `go` max diff `0.057`, `q8`/`int8`/`uint8` vs `onnx:cuda` `16/16`).

#### Step 5 Highlights (`img/s`, `-limit=512 -batch=16 -preload`, RTX 5090)

| Model | DType | Baseline `cuda` | Step 4 `cuda` | **After Step 5** | Step | Cumul. | `onnx:cuda` | `xla:cuda` | vs `onnx:cuda` | vs `xla:cuda` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `convnext-tiny-224` | `q4f16` | 51.5 | 54.1 | **3,800.0** | **70.24×** | **73.79×** | 4,323.9 | 7,158.6 | 0.88× | 0.53× |
| `convnext-tiny-224` | `q4` | 51.8 | 54.7 | **3,098.3** | **56.64×** | **59.81×** | 2,737.8 | 4,603.1 | **1.13×** | 0.67× |
| `convnext-tiny-224` | `bnb4` | 83.1 | 90.4 | **3,078.6** | **34.06×** | **37.05×** | 2,796.9 | 4,569.1 | **1.10×** | 0.67× |
| `convnext-tiny-224` | `q8` | 32.1 | 62.4 | **1,341.3** | **21.50×** | **41.79×** | 225.9 | error | **5.94×** | — |
| `convnext-tiny-224` | `int8` | 37.9 | 91.5 | **1,345.9** | **14.71×** | **35.51×** | 235.3 | error | **5.72×** | — |
| `convnext-tiny-224` | `uint8` | 32.1 | 62.3 | **1,340.0** | **21.51×** | **41.74×** | 223.0 | error | **6.01×** | — |
| `mobilenetv3_small_100` | `q8` / `int8` / `uint8` | 506.8 | 4,678–4,718 | **4,777–4,782** | 1.01–1.02× | **9.43×** | 2,495–2,529 | error | **1.89–1.91×** | — |
| `mobilenetv4_conv_small` | `q8` / `int8` / `uint8` | 373.4 | 3,394–3,410 | **3,428–3,449** | 1.01× | **9.21×** | 3,432–3,559 | error | 0.97–1.00× | — |

### Step 6: 2D `NCHW` & `NHWC` `FuseConvBiasAct` + `Clamp` (ReLU6) & Direct In-Kernel Epilogue Fusion (`internal/passes/fuse_conv_bias_act.go`, `kernels/gomlx/{conv_epilogue.cuh,conv_pool_bn.cu,fused.cu}`, `exec_conv_epilogue.go`, `exec_conv_{dw2d,nchw}.go`, `exec_{conv,cudnn}.go`)

- Extended `FuseConvBiasAct` (`internal/passes/fuse_conv_bias_act.go`) from channels-last `1D NLC` / `2D NHWC` (`gc == 1`) to **all 2D `NCHW` (`OIHW`) and `NHWC` (`HWIO`) float `ConvGeneral` ops** (standard, `1×1`, depthwise, grouped, and transposed), matching:
  - Channel-broadcast bias `Add` along axis 1 (`[1, C, 1, 1]`, `[C, 1, 1]`, or `BroadcastInDim`),
  - Equal-shaped residual `Add`,
  - All 11 pointwise `FusedActivation` ops (`Relu`, `Sigmoid`, `HardSigmoid`, `LeakyRelu`, `Selu`, `Silu`, `HardSwish`, `Tanh`, `Gelu`, `GeluApproximate`, `Softplus` `beta=1`) plus decomposed `LeakyReLU`,
  - `Clamp(scalarMin, conv, scalarMax)` (e.g., ReLU6 = `Clamp(0, x, 6)`) supporting **both compile-time `Constant` and runtime `Parameter` scalar bounds** (required for ONNX opset 11+ `Clip` initializers in `MobileNetV2`, which previously ran scalar strided-broadcast `clamp_bcast_f16` for `47.4%` of total GPU time!).
- Added shared `ConvEpilogueSpec` (`16 B`, `internal/ptx/conv_specs.go` + `kernels/gomlx/conv_epilogue.cuh`):
  - **Zero-extra-pass in-register epilogue** directly inside `conv2d_depthwise_nchw_smem_*` and `conv2d_depthwise_nchw_*` (eliminating separate bias/residual/activation/clamp launches and global memory traffic for every 2D depthwise conv).
  - **128-bit vectorized `NCHW` epilogue kernels** (`fused_bias_act_nchw_vec4_f32`, `fused_bias_act_nchw_vec8_{f16,bf16}`, `fused_bias_act_nchw_vec4_{f16,bf16}`, plus general `fused_bias_act_nchw_{f32,f64,f16,bf16}` and channels-last `fused_bias_act_cl_ep_*`) using a zero-div/mod 3D grid `(gridX, C, B)` with uniform-register `bias[blockIdx.y]` and scalar `clamp_min[0]`/`clamp_max[0]` loads.
- Verified with `TestConv2DNCHWAndClampEpilogueFusion` (15 cases covering depthwise smem/small, `1×1` vec8/vec4/scalar/`HW=1`, cuDNN, im2col, grouped, transposed, `NHWC`, `Constant` & `Parameter` clamp bounds, `F32`/`F64`/`F16`/`BF16`, IR fusion assertions, and CUDA Graph replay under `CGO_ENABLED=0` and `-race`) and end-to-end parity across all affected vision models.

#### Step 6 Highlights (`img/s`, `-limit=512 -batch=16 -preload`, RTX 5090)

| Model | DType | Baseline `cuda` | Step 5 `cuda` | **After Step 6** | Step | Cumul. | `onnx:cuda` | `xla:cuda` | vs `onnx:cuda` | vs `xla:cuda` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mobilenet_v2_1.0_224` | `f32` | 2,557.4 | 8,440.8 | **11,194.9** | **1.33×** | **4.38×** | 5,658.3 | 10,843.3 | **1.98×** | **1.03×** |
| `mobilenet_v2_1.0_224` | `f16` | 2,801.6 | 9,184.0 | **13,055.4** | **1.42×** | **4.66×** | 4,593.9 | 13,919.0 | **2.84×** | 0.94× |
| `mobilenet_v2_1.0_224` | `q4` / `bnb4` | 2,564 | 8,364–8,462 | **11,354–11,370** | **1.34–1.36×** | **4.43×** | 5,718–5,727 | 10,530–10,924 | **1.98–1.99×** | **1.04–1.08×** |
| `mobilenetv3_small_100` | `f32` / `f16` | 6,262 / 6,857 | 14,702 / 15,138 | **16,547 / 17,636** | **1.13–1.16×** | **2.64× / 2.57×** | 6,745 / 6,440 | 15,248 / 15,478 | **2.45× / 2.74×** | **1.09× / 1.14×** |
| `mobilenetv4_conv_small` | `f32` / `f16` | 6,056 / 6,809 | 14,108 / 15,776 | **15,587 / 17,877** | **1.10–1.13×** | **2.57× / 2.63×** | 8,705 / 8,278 | 15,405 / 16,543 | **1.79× / 2.16×** | **1.01× / 1.08×** |
| `convnext-tiny-224` | `f32` / `f16` | 762 / 894 | 3,533 / 4,559 | **3,647 / 4,754** | 1.03–1.04× | **4.79× / 5.32×** | 3,079 / 4,742 | 4,690 / 7,395 | **1.18× / 1.00×** | 0.78× / 0.64× |
| `PP-OCRv6_small_det_onnx` | `f32` | 1,093.7 | 6,580.9 | **7,418.6** | **1.13×** | **6.78×** | 5,153.4 | 9,117.9 | **1.44×** | 0.81× |
| `tasmania-mewc-hgnetv2-b4` | `f32` / `f16` | 955 / 1,126 | 2,980 / 3,936 | **3,285 / 4,568** | **1.10–1.16×** | **3.44× / 4.06×** | 2,108 / 2,568 | 4,113 / 6,244 | **1.56× / 1.78×** | 0.80× / 0.73× |

### Step 7: Adaptive Large-Input CUDA Graph Staging (`exec_cudagraph.go`, `cudagraph_test.go`)

- Previously, `maxGraphStageInputBytes` was capped at `4 MiB`, so changing image-batch inputs larger than `4 MiB` (e.g., `HGNetV2-B4` `[16, 3, 288, 288]` `Float32` = `15.9 MiB`, or `224×224` batch-16 `Float32` = `9.2 MiB` when device addresses vary across calls) could never be promoted to fixed arena staging slots and forced full `cuStreamBeginCapture` + `cuGraphExecUpdate_v2` (~`400–800 µs`) on every pointer change instead of a `~5–10 µs` D2D staging copy.
- Raised `maxGraphStageInputBytes` from `4 MiB` to `64 MiB` with a per-graph `maxGraphTotalStagedBytes = 128 MiB` cap (`exec_cudagraph.go`). Stable model weights/biases still never promote (zero copies), and in-place donated outputs (KV caches, optimizer state) remain excluded.
- Verified with `TestCUDAGraphLargeChangingInputPromotion` (12 MiB changing input + 12 MiB stable weight asserting promotion on call #2 and zero-update `GraphExec` reuse on call #3 under `CGO_ENABLED=0` and `-race`).
- Result on RTX 5090: `HGNetV2-B4:f32` improved **`+5.9%`** (`3,285 → 3,478 img/s`, **`3.64×`** vs baseline, **`1.65×`** vs `onnx:cuda`, p95 batch latency dropped from `5.28 ms` to `4.62 ms` with `19 µs` spread), and `MobileNetV2:f32` (`11,414 img/s`, `1.05×` vs `xla:cuda`) & `MobileNetV4-Small:f32` (`15,803 img/s`, `1.03×` vs `xla:cuda`) gained `+1.4–2.0%`.

### Step 8: Bank-Conflict-Free 32×32 Shared-Memory Tiled Batched 2D `Transpose` (`kernels/gomlx/shape.cu`, `exec_shape.go`, `exec_dot.go`, `transpose_tiled_test.go`)

- Previously, `Transpose` (and `transposeTempInContext` used by `DotGeneral` / `ConvGeneral`) dispatched every non-trivial permutation to generic `strided_copy`, which performs uncoalesced global loads whenever the innermost axis changes (`NCHW ↔ NHWC`, `NCL ↔ NLC`, `NCDHW ↔ NDHWC`, 2D/batched matrix transposes) — taking `18.4%` (`0.60 ms/batch`, `16.7 µs/op`) of `ConvNeXt-Tiny:f16`.
- Added `matchBatched2DTranspose` (`exec_shape.go`) collapsing arbitrary-rank permutations (ignoring size-1 axes) into `[batch, rows, cols] → [batch, cols, rows]`, fast `execCopyBytesInContext` for identity-ignoring-ones permutations, and bank-conflict-free 32×32 shared-memory tiled kernels (`transpose_tiled_b{1,2,4,8,16}` with `tile[32][33]`, `blockDim=(32,8,1)`, 100% coalesced loads & stores, zero integer div/mod) covering all 15 GoMLX dtypes.
- Wired into both `execTransposeInContext` and `transposeTempInContext`.
- Verified with `TestTransposeTiledAllByteWidthsAndLayouts` (35 cases across `Uint8`/`Uint16`/`Uint32`/`Uint64`/`Complex128`, odd sizes, `NCHW ↔ NHWC`, `BHSD`, unit axes, and CUDA Graph capture/replay under `CGO_ENABLED=0` and `-race`) and `16/16` ArgMax parity on `ConvNeXt-Tiny` (`f32` vs `xla:cuda` max diff `0.00255`, `f16` vs `go` max diff `0.0282`).

#### Step 8 Highlights (`img/s`, `-limit=512 -batch=16 -preload`, RTX 5090)

| Model | DType | Baseline `cuda` | Step 7 `cuda` | **After Step 8** | Step | Cumul. | `onnx:cuda` | `xla:cuda` | vs `onnx:cuda` | vs `xla:cuda` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `convnext-tiny-224` | `f16` | 894.0 | 4,758.7 | **5,448.3** | **1.14×** | **6.09×** | 4,742.1 | 7,394.8 | **1.15×** | 0.74× |
| `convnext-tiny-224` | `q4f16` | 51.5 | 3,935.6 | **4,389.1** | **1.12×** | **85.23×** | 4,323.9 | 7,158.6 | **1.02×** | 0.61× |
| `convnext-tiny-224` | `f32` | 761.9 | 3,652.2 | **4,011.3** | **1.10×** | **5.26×** | 3,079.2 | 4,690.3 | **1.30×** | 0.86× |
| `convnext-tiny-224` | `q4` | 51.8 | 3,178.8 | **3,445.1** | **1.08×** | **66.51×** | 2,737.8 | 4,603.1 | **1.26×** | 0.75× |
| `convnext-tiny-224` | `bnb4` | 83.1 | 3,156.5 | **3,422.4** | **1.08×** | **41.18×** | 2,796.9 | 4,569.1 | **1.22×** | 0.75× |
| `convnext-tiny-224` | `q8` / `int8` / `uint8` | 32–38 | 1,342–1,347 | **1,388–1,392** | **1.03–1.04×** | **36.7–43.3×** | 223–235 | error | **5.92–6.23×** | — |
| `resnet-50` | `f32` | 5,293.0 | 5,298.1 | **5,359.8** | 1.01× | 1.01× | 2,784.9 | 5,031.2 | **1.92×** | **1.07×** |

### Step 9: `FuseDenseBiasAct` (`FusedDense` & `FusedQuantizedDense`) + 128-Bit `fused_bias_act_vec8_{f16,bf16}` (`internal/passes/fuse_dense_bias_act.go`, `kernels/gomlx/fused.cu`, `exec_{fused,quant_dequant_gemm,quant,conv}.go`, `ops_quant.go`, `dense_bias_act_test.go`)

- Added priority-82 compile-time pass `FuseDenseBiasAct` (running after `FuseSiblingDense` at 85 so `Q+K+V`/`gate+up` sibling merges remain intact) fusing trailing channel-broadcast bias `Add` and pointwise `FusedActivation` ops directly into `FusedDense` and `FusedQuantizedDense` (via `QuantizedDenseBiasActMutator` in `internal/passes/passes.go`).
- Added 128-bit vectorized `fused_bias_act[_res]_vec8_{f16,bf16}` kernels in `kernels/gomlx/fused.cu` and routed `FusedDense` / `FusedQuantizedDense` epilogues through `launchConvBiasActInContext`. When bias is present and an activation is not natively supported by `cuBLASLt` (e.g., exact `GELU`, `SiLU`), runs `cuBLASLt` GEMM+Bias followed by zero-modulo 128-bit `FusedActivation` rather than falling back to legacy `cublasGemmEx`.
- Verified with `TestFuseDenseAndQuantizedDenseBiasAct` (9 cases across `F32`/`F16`/`BF16`/`F64`, `FusedDense`, `QuantLinear` 4-bit, `QuantNF4`, IR fusion assertions, and CUDA Graph replay under `CGO_ENABLED=0` and `-race`) and `16/16` ArgMax parity on `ConvNeXt-Tiny` (`q4` vs `xla:cuda` max diff `0.0031`, `q4f16` vs `go` max diff `0.0557`).

#### Step 9 Highlights (`img/s`, `-limit=512 -batch=16 -preload`, RTX 5090)

| Model | DType | Baseline `cuda` | Step 8 `cuda` | **After Step 9** | Step | Cumul. | `onnx:cuda` | `xla:cuda` | vs `onnx:cuda` | vs `xla:cuda` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `convnext-tiny-224` | `q4f16` | 51.5 | 4,389.1 | **5,057.4** | **1.15×** | **98.20×** | 4,323.9 | 7,158.6 | **1.17×** | 0.71× |
| `convnext-tiny-224` | `q4` | 51.8 | 3,445.1 | **3,816.2** | **1.11×** | **73.67×** | 2,737.8 | 4,603.1 | **1.39×** | 0.83× |
| `convnext-tiny-224` | `bnb4` | 83.1 | 3,422.4 | **3,629.9** | **1.06×** | **43.68×** | 2,796.9 | 4,569.1 | **1.30×** | 0.79× |

### Step 10: `FusedElemVM` Float-Scalar Cluster Fusion & `Round` Round-to-Nearest-Even Fix (`internal/passes/{elem_vm_ops,fuse_elem_vm}.go`, `exec_elem_vm.go`, `kernels/gomlx/{unary.cu,elem_vm_core.cuh}`, `elem_vm_dtypes_test.go`)

- Previously, `elemVMNodeOp` rejected all scalar nodes (`node.Shape.IsScalar()`) to protect host-cached scalar `Int`/`Bool` propagation (`hasHostScalarInt` / `hasHostScalarBool`) and `hostOnly` dynamic-shape arithmetic. On `DynamicQuantizeLinear`-heavy 8-bit models (`q8`/`int8`/`uint8`), every layer runs an 8–10 op float-scalar chain (`Min`, `Max`, `Sub`, `Div`, `Equal`, `Where`, `Neg`, `Div`, `Round`, `Clamp`) computing `(scale, zero_point)` from `ReduceMin`/`ReduceMax` — generating ~420+ tiny scalar kernel launches per batch (`mobilenetv4_conv_small:q8`).
- Allowed float-domain scalar nodes (`isElemVMFloatDomain(domain)`, including internal float comparisons such as `Equal(scale, 0)` feeding `Where`) in `elemVMNodeOp`, while guarding `compileClusterToElemVM` so no scalar cluster can emit escaping `Bool` or `Int` outputs (leaving `hasHostScalarInt`/`hasHostScalarBool`/`hostOnly` untouched) and using a single 32-thread warp (`blockSize = 32`) in `exec_elem_vm.go` when `launchCount <= 32`.
- While verifying `q8` numerical parity against `go` and `onnx:cuda`, caught and fixed a rounding-mode bug in `kernels/gomlx/unary.cu` (`UNARY_ROUND`) and `kernels/gomlx/elem_vm_core.cuh` (`VM_OP_ROUND`): both used `roundf`/`round` (ties away from zero) instead of `rintf`/`rint` (round to nearest even, as specified by `compute.StandardOps.Round` and ONNX `Round`). Switching to `rintf`/`rint` slashed `mobilenetv4_conv_small:q8` logit error vs `go` `185×` (`1.749 → 0.0094`, `16/16` ArgMax matches) and `mobilenet_v2:q8` error `148×` (`0.250 → 0.0017`, `16/16` ArgMax matches).
- Verified with `TestElemVMFloatScalarClusterFusion` (4 subtests: `DynamicQuantizeLinearScalarChain`, `EscapingBoolScalarNotFused`, `IntScalarNotFused`, `RoundToNearestEven` across standalone + `ElemVM` `F32`/`F64`, passing under `CGO_ENABLED=0` and `-race`).

#### Step 10 Highlights (`img/s`, `-limit=512 -batch=16 -preload`, RTX 5090)

| Model | DType | Baseline `cuda` | Step 9 `cuda` | **After Step 10** | Step | Cumul. | `onnx:cuda` | `xla:cuda` | vs `onnx:cuda` | vs `xla:cuda` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mobilenetv3_small_100` | `q8` / `int8` / `uint8` | 506.8 | 4,770–4,780 | **5,107–5,118** | **1.07×** | **10.07–10.10×** | 2,495–2,529 | error | **2.02–2.05×** | — |
| `mobilenetv4_conv_small` | `q8` / `int8` / `uint8` | 373.4 | 3,444–3,448 | **3,596–3,611** | **1.04–1.05×** | **9.63–9.68×** | 3,432–3,559 | error | **1.01–1.05×** | — |
| `mobilenet_v2_1.0_224` | `q8` / `int8` / `uint8` | 121.5 | 2,278–2,280 | **2,356–2,357** | **1.03×** | **19.39–19.40×** | 2,033–2,166 | error | **1.09–1.16×** | — |
| `convnext-tiny-224` | `q8` / `int8` / `uint8` | 32–38 | 1,389–1,392 | **1,410–1,416** | **1.01–1.02×** | **37.2–44.1×** | 223–235 | error | **5.99–6.35×** | — |

After Step 10, `"cuda"` beats `"onnx:cuda"` on **all 34 out of 34** benchmark cases (`1.01×` to `6.35×`).

### Step 11: Fast Single-Axis `Gather` (`gather_axis_b{1,2,4,8,16}`) (`kernels/gomlx/shape.cu`, `exec_shape.go`, `gather_axis_test.go`)

- Previously, `execGatherInContext` only accelerated scalar-index axis-0 gathers (`gather_axis0_b*`), sending all other `Gather` calls — including ONNX `Resize` spatial `GatherAxis` along `H` (axis 2) and `W` (axis 3), `Gather(axis=a)`, and multi-token embedding lookups (`Gather(vocab, tokenIDs)`) — to the generic N-D `gather_b*` kernel (64-bit coordinate div/mod loops + local `op_coord[8]` array + unvectorized loads/stores). On `PP-OCRv6_small_det_onnx`, those 12 `Resize` `Gather` ops consumed `16.0%` (`0.315 ms/batch`, `26.9 µs/op`) of steady-state GPU time.
- Added `matchSingleAxisGather` (`exec_shape.go`) collapsing any single-axis `Gather` into `[Outer, OpAxisDim, Inner]` + `indices[NumIdx]` → `[Outer, NumIdx, Inner]` (verifying ascending non-trivial axis ordering and handling both explicit size-1 and implicit `indexVectorAxis`) and `gather_axis_b{1,2,4,8,16}` (`kernels/gomlx/shape.cu`) using 32-bit Barrett/magic division (`ptx.MagicDivU32`, zero hardware integer divides) and up to 128-bit coalesced vectorization along `Inner` across all 15 GoMLX dtypes and all integer index dtypes.
- Verified with `TestGatherAxisFastPaths` (4D NCHW `H`/`W` Resize gathers with OOB clamping and CUDA Graph replay, axis-0 2D embedding lookups across all 5 byte widths `Uint8`/`Float16`/`Float32`/`Float64`/`Complex128` aligned & odd `D`, and non-matching layout fallback under `CGO_ENABLED=0` and `-race`) and `16/16` ArgMax parity on `PP-OCRv6` vs `xla:cuda`.
- Result on RTX 5090: `Gather` average latency on `PP-OCRv6` dropped **`4.34×`** (`26.9 → 6.2 µs/op`), lifting `PP-OCRv6_small_det_onnx:f32` by **`+12.4%`** (`7,434.9 → 8,356.7 img/s`, **`7.64×`** vs baseline, **`1.62×`** vs `onnx:cuda`, **`0.92×`** of `xla:cuda`).

### Step 12: Adaptive `R=4` Vertical-Sliding-Window 2D `NCHW` Depthwise Kernels (`kernels/gomlx/conv_pool_bn.cu`, `exec_conv_dw2d.go`, `conv2d_dw_test.go`)

- **Discarded / Neutral Experiments Investigated Before Step 12:**
  1. **`cuDNN FindEx` Autotuning (`cudnnFindConvolutionForwardAlgorithmEx` + global cache + pre-capture tuning):** Tested on RTX 5090 with `perfs [16]` and `64 MiB` workspace. While `FindEx` beat `GetV7` on isolated dense `5×5` `FP32` convs, on real vision models (`HGNetV2-B4` uses `5×5` depthwise convs + `3×3` standard convs) `GetV7` already selected the fastest `TensorNCHW` algorithm: `HGNetV2-B4:{f32,f16}`, `ResNet-50:f32`, and `ConvNeXt-Tiny:f16` showed `0%` steady-state change and `PP-OCRv6:f32` gained only `+0.8%` (`8,357 → 8,437 img/s`) for `+30 ms` extra warmup and ~300 lines of complexity. Reverted.
  2. **Double-Buffered Pinned H2D Staging (`BufferFromFlatData` via `cuMemHostAlloc` + parallel 4–8 thread `copy` + `cuMemcpyHtoDAsync`):** Microbenchmarked on `9.19 MiB` (`224×224` batch 16) and `15.93 MiB` (`288×288` batch 16). Direct pageable `cuMemcpyHtoDAsync` already pipelines internally at `25.8–26.5 GB/s` (`373 µs` / `600 µs`). Write-combined pinned staging was slightly slower (`383 µs` / `614 µs`) and cached pinned `1 MiB × 2` with 8 CPU copy threads gained only `14–61 µs` (`26.9–29.6 GB/s`, constrained by host DDR5 contention between parallel `copy` and simultaneous PCIe DMA read, while `xla:cuda` pays the same pageable upload cost). Reverted.
- **Root Cause Found in 2D Depthwise Microbenchmarks:**
  - Microbenchmarking `ConvNeXt-Tiny` (`7×7` DW) and `HGNetV2-B4` (`5×5` DW) revealed our 2D depthwise kernels ran at only `90–229 GB/s` (`5–12%` of RTX 5090 peak):
    1. `exec_conv_dw2d.go` gated `conv2d_depthwise_nchw_smem_*` on `oW >= 20`, so `14×14` (9 of 18 blocks in `ConvNeXt-Tiny`), `7×7`, `18×18` (12 blocks in `HGNetV2-B4`), and `9×9` all fell back to the uncached dynamic-loop scalar kernel `conv2d_depthwise_nchw_*` (`90–188 GB/s`).
    2. `conv2d_depthwise_nchw_smem_*` computed 2 rows **8 rows apart** (`oy0 = ty`, `oy1 = ty+8` — zero vertical reuse: `73.5` shared-memory loads per output pixel for `7×7`) and loaded the input tile with a 1D loop doing integer division `i / smem_w` per pixel and uncoalesced cross-row reads.
- **Optimization Implemented:**
  - Rewrote `conv2d_depthwise_nchw_smem_impl` (`kernels/gomlx/conv_pool_bn.cu`) to compute **`R = 4` consecutive vertical output rows per thread** (`oy = tile_oy + 4*ty + 0..3`) with:
    - A **coalesced zero-division 2D cooperative tile loader** (`for sh = ty; sh < smem_h; sh += ty_dim`, `for sw = tx; sw < smem_w; sw += tw`).
    - **Vertical sliding-window register reuse** (`dw2d_nchw_smem_fixed_k_r4<MODE, K>` for `K ∈ {3, 5, 7}`): for each `kw`, loads `K + 3` vertically adjacent shared-memory values into registers (`x[0..K+2]`) and broadcasts each `smem_k[kh*K + kw]` across 4 FMAs (`acc0..acc3`), cutting total shared-memory loads **`2.0–2.8×`** (`73.5 → 29.75` LDS/pixel for `7×7`) while actually **reducing register count from `48 → 40`** (0 spills, verified via `ptxas -v`).
  - Updated `exec_conv_dw2d.go` to launch adaptive CTA shapes `blockDim = (16|32, clamp(ceil(oH/4), 2, 8))` covering `oW >= 5 || oH >= 5` (`7×7` → `16×2` 1-warp CTA, `9×9` → `16×3`, `14×14` → `16×4`, `18×18` → `32×5`, `28×28` → `32×7`, `56×56` → `32×8` with 2× fewer vertical tiles), shrinking `blockY` if needed to stay within `24 KiB` shared memory.
- Verified with expanded `TestConv2DDepthwiseFastPaths` (+5 adaptive-CTA subtests across `56×56`, `18×18`, `9×9`, `7×7`, and `4×4` fallback under `CGO_ENABLED=0` and `-race`) and end-to-end parity across `ConvNeXt-Tiny`, `HGNetV2-B4`, and `PP-OCRv6`.

#### Step 12 Highlights (`img/s`, `-limit=512 -batch=16 -preload`, RTX 5090)

| Model | DType | Baseline `cuda` | Step 11 `cuda` | **After Step 12** | Step | Cumul. | `onnx:cuda` | `xla:cuda` | vs `onnx:cuda` | vs `xla:cuda` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `convnext-tiny-224` | `f16` | 894.0 | 5,452.7 | **6,390.4** | **1.17×** | **7.15×** | 4,742.1 | 7,394.8 | **1.35×** | 0.86× |
| `convnext-tiny-224` | `q4f16` | 51.5 | 5,059.2 | **5,864.7** | **1.16×** | **113.88×** | 4,323.9 | 7,158.6 | **1.36×** | 0.82× |
| `convnext-tiny-224` | `f32` | 761.9 | 4,011.2 | **4,463.2** | **1.11×** | **5.86×** | 3,079.2 | 4,690.3 | **1.45×** | 0.95× |
| `convnext-tiny-224` | `q4` | 51.8 | 3,821.1 | **4,236.8** | **1.11×** | **81.79×** | 2,737.8 | 4,603.1 | **1.55×** | 0.92× |
| `convnext-tiny-224` | `bnb4` | 83.1 | 3,645.0 | **4,026.6** | **1.10×** | **48.45×** | 2,796.9 | 4,569.1 | **1.44×** | 0.88× |
| `convnext-tiny-224` | `q8` / `int8` / `uint8` | 32–38 | 1,414–1,419 | **1,466–1,470** | **1.04×** | **38.8–45.7×** | 223–235 | error | **6.25–6.58×** | — |
| `PP-OCRv6_small_det_onnx` | `f32` | 1,093.7 | 8,356.7 | **8,709.0** | **1.04×** | **7.96×** | 5,153.4 | 9,117.9 | **1.69×** | 0.96× |
| `tasmania-mewc-hgnetv2-b4` | `f16` | 1,125.9 | 4,570.7 | **4,756.6** | **1.04×** | **4.22×** | 2,567.5 | 6,243.9 | **1.85×** | 0.76× |
| `tasmania-mewc-hgnetv2-b4` | `f32` | 954.5 | 3,475.2 | **3,567.1** | **1.03×** | **3.74×** | 2,107.9 | 4,112.6 | **1.69×** | 0.87× |
| `mobilenet_v2_1.0_224` | `f16` | 2,801.6 | 13,193.0 | **13,527.1** | **1.03×** | **4.83×** | 4,593.9 | 13,919.0 | **2.94×** | 0.97× |
| `mobilenetv3_small_100` | `f16` | 6,856.6 | 17,691.1 | **18,087.4** | **1.02×** | **2.64×** | 6,440.4 | 15,477.7 | **2.81×** | **1.17×** |

### Step 13: `FuseTransposeEpilogue` (`Mul(scale) + Batched 2D Transpose + Add(residual)`) (`internal/passes/{passes,fuse_transpose_epilogue}.go`, `kernels/gomlx/shape.cu`, `ops_shape.go`, `exec_shape.go`, `executable.go`, `transpose_epilogue_test.go`)

- Profiling `ConvNeXt-Tiny:f16` showed every block executing `Mul(pwconv2, gamma[C])` (`170 µs`) → `Transpose(NHWC → NCHW)` (`80 µs`) → `Add(residual)` (`145 µs`) as 3 separate kernels (`395 µs/batch`, 5 global memory passes).
- Added priority-70 compile-time pass `FuseTransposeEpilogue` (`internal/passes/fuse_transpose_epilogue.go`) and `TransposeEpilogueMutator` (`internal/passes/passes.go`, `ops_shape.go`) fusing optional pre-transpose trailing-axis channel scale `Mul` and/or post-transpose residual `Add` directly into structurally batched 2D `Transpose` nodes (`[0..p-1, q..r-1, p..q-1]`, covering `NHWC ↔ NCHW`, `NLC ↔ NCL`, `NDHWC ↔ NCDHW`, and 2D transposes on both static and dynamic shapes).
- Added bank-conflict-free 32×32 shared-memory tiled `transpose_tiled_ep_{f32,f64,f16,bf16}` kernels (`kernels/gomlx/shape.cu`) loading `scale[in_col]` once per thread for 4 rows, computing `v * s` on shared-memory fill, and adding `res[dst_off]` on coalesced store — plus in-place residual buffer reuse in `executable.go`.
- Verified with `TestFuseTransposeEpilogue` (all 4 float dtypes with non-multiple-of-32 dims, donated in-place residual reuse + CUDA Graph replay, dynamic batch dimension, and non-block-swap exclusion under `CGO_ENABLED=0` and `-race`) and `16/16` ArgMax parity on `ConvNeXt-Tiny` (`f16` vs `go` max diff `0.0283`, `f32` vs `xla:cuda` max diff `0.0023`).

#### Step 13 Highlights (`img/s`, `-limit=512 -batch=16 -preload`, RTX 5090)

| Model | DType | Baseline `cuda` | Step 12 `cuda` | **After Step 13** | Step | Cumul. | `onnx:cuda` | `xla:cuda` | vs `onnx:cuda` | vs `xla:cuda` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `convnext-tiny-224` | `f32` | 761.9 | 4,463.2 | **4,682.2** | **1.05×** | **6.15×** | 3,079.2 | 4,690.3 | **1.52×** | **1.00×** |
| `convnext-tiny-224` | `f16` | 894.0 | 6,390.4 | **6,729.2** | **1.05×** | **7.53×** | 4,742.1 | 7,394.8 | **1.42×** | 0.91× |
| `convnext-tiny-224` | `q4f16` | 51.5 | 5,864.7 | **6,145.9** | **1.05×** | **119.34×** | 4,323.9 | 7,158.6 | **1.42×** | 0.86× |
| `convnext-tiny-224` | `q4` | 51.8 | 4,236.8 | **4,412.0** | **1.04×** | **85.17×** | 2,737.8 | 4,603.1 | **1.61×** | 0.96× |
| `convnext-tiny-224` | `bnb4` | 83.1 | 4,026.6 | **4,184.3** | **1.04×** | **50.35×** | 2,796.9 | 4,569.1 | **1.50×** | 0.92× |
| `convnext-tiny-224` | `q8` / `int8` / `uint8` | 32–38 | 1,466–1,470 | **1,486–1,491** | 1.01× | **39.4–46.4×** | 223–235 | error | **6.34–6.67×** | — |

### Step 14: Register-Tiled Strided-Batched `Int32` GEMM for 2D `NCHW` `ConvGeneral` (`ConvInteger`) & `DotGeneral` (`kernels/gomlx/dot.cu`, `exec_dot.go`, `exec_conv_nchw.go`, `exec_conv.go`, `exec_cudagraph.go`, `conv2d_nchw_test.go`)

- Profiling `q8` models showed all non-depthwise `Int32` `ConvGeneral` ops (`ConvInteger` from ONNX) falling back to the unoptimized N-D scalar `conv_direct_i32` kernel, consuming `34.5%` (`2.72 ms/run`) on `MobileNetV2:q8` and `44.5%` (`2.40 ms/run`) on `MobileNetV4-Small:q8`.
- Added bank-conflict-free shared-memory register-tiled strided-batched `Int32` GEMM kernels (`gemm_strided_i32_64x64` (`TM=4, TN=4`, 40 regs, 8.3 KiB smem, 0 spills) and `gemm_strided_i32_32x32` (`TM=2, TN=2`, 37 regs, 4.2 KiB smem, 0 spills) with `strideA = 0` weight broadcasting) in `kernels/gomlx/dot.cu` and `execGemmStridedI32InContext` in `exec_dot.go`.
- Wired `Int32` 2D `NCHW` `ConvGeneral` into `tryExecConv2DNCHWInContext` (`exec_conv.go`, `exec_conv_nchw.go`): zero-copy `1×1` pointwise `gemm_strided_i32_*` and standard/strided/dilated `im2col_2d_nchw_b4` + `gemm_strided_i32_*` (plus `Int32` `DotGeneral` in `exec_dot.go`, and preloading `ptx.ModuleDot` for `OpTypeConvGeneral` in `exec_cudagraph.go`).
- Verified with `TestConv2DNCHWAndDotGeneralInt32Tiled` (5 bit-exact `Int32` cases across `1×1`/`3×3`, `32×32`/`64×64` tiles, stride-2 asymmetric pad, CUDA Graph replay, and batched `DotGeneral` under `CGO_ENABLED=0` and `-race`) and bit-for-bit `16/16` ArgMax parity vs `go` across all 4 `q8` vision models.

#### Step 14 Highlights (`img/s`, `-limit=512 -batch=16 -preload`, RTX 5090)

| Model | DType | Baseline `cuda` | Step 13 `cuda` | **After Step 14** | Step | Cumul. | `onnx:cuda` | `xla:cuda` | vs `onnx:cuda` | vs `xla:cuda` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mobilenetv4_conv_small` | `q8` / `int8` / `uint8` | 373.4 | 3,596–3,613 | **5,073–5,086** | **1.41×** | **13.56–13.63×** | 3,432–3,559 | error | **1.43–1.48×** | — |
| `convnext-tiny-224` | `q8` / `int8` / `uint8` | 32–38 | 1,486–1,491 | **2,023–2,031** | **1.36×** | **53.6–63.1×** | 223–235 | error | **8.63–9.08×** | — |
| `mobilenet_v2_1.0_224` | `q8` / `int8` / `uint8` | 121.5 | 2,348–2,363 | **2,954–2,962** | **1.25–1.26×** | **24.31–24.38×** | 2,033–2,166 | error | **1.37–1.46×** | — |
| `mobilenetv3_small_100` | `q8` / `int8` / `uint8` | 506.8 | 5,101–5,143 | **5,828–5,873** | **1.13–1.15×** | **11.50–11.59×** | 2,495–2,529 | error | **2.30–2.35×** | — |

After Step 14, `"cuda"` beats `"onnx:cuda"` on all **34/34** cases by **`1.10×` to `9.08×`**.

### Step 15: Whole-Graph `NCHW → NHWC` Layout Propagation with Native `OHWI`/`NHWC` Kernels & Cached Weight Transposition (`layout_opt.go`, `weight_cache.go`, `kernels/gomlx/conv_pool_bn.cu`, `exec_{conv,conv_dw2d,cudnn,reduce,cudagraph}.go`, `const_hoist.go`, `internal/passes/fuse_{conv_bias_act,layernorm_residual}.go`, `layout_opt_test.go`)

- **Motivation:** After Step 14, the remaining `xla:cuda` gaps (`HGNetV2-B4:f16` `0.76×`, `HGNetV2-B4:f32` `0.86×`, `MobileNetV2:f16` `0.98×`, `PP-OCRv6:f32` `0.95×`, `ConvNeXt-Tiny`) all stemmed from executing ONNX vision models in `NCHW` (`OIHW` filters), whereas `xla:cuda` runs a whole-network `NCHW → NHWC` layout assignment pass. Microbenchmarks on RTX 5090 confirmed `NHWC` `1×1` single `cuBLASLt` GEMMs (with fused Bias+ReLU) are `1.13–1.69×` faster than `NCHW` strided-batched GEMMs and `cuDNN TensorNHWC` `3×3` convs are `1.21–1.36×` faster than `TensorNCHW`.
- **Whole-Graph Layout Pass (`layout_opt.go`, `builder.go`):**
  - Added `convertNCHWToNHWCPass` running right before `runGraphPasses` on functions with `>= 4` eligible float 2D `NCHW`/`OIHW` forward convolutions (skipping single-conv ViTs and `Int32` `ConvInteger` models).
  - Propagates `NHWC` across pointwise unary/multiary ops (zero-copy reshaping `[1, C, 1, 1]`/`[C, 1, 1]` to `[1, 1, 1, C]`), `Concatenate` (`axis 1→3`), `Pad`/`DynamicPad`, `ReduceWindow`, `FusedLayerNorm` (`axis 1→3`, converting middle-axis NCHW LayerNorm into trailing-axis register-cached LayerNorm), `Slice`, single-axis spatial `Gather` (`PP-OCRv6` `Resize`), `BroadcastInDim`/`DynamicBroadcastInDim`, `DynamicDimensionSize`, `[B, C, 1, 1] ↔ [B, C]` zero-copy `Reshape`s, and order-preserving `Reduce*` (`axes=[2,3] → [1,2]`).
  - Cancels `NCHW ↔ NHWC` `Transpose` pairs directly (eliminating all 36 mid-graph transposes in `ConvNeXt-Tiny`).
  - Converts standard/grouped conv kernels to cuDNN/cuBLASLt-native **`OHWI`** (`[C_out, kH, kW, C_in/g]`, zero-copy `Reshape` for `1×1` pointwise!) and depthwise conv kernels to **`HWIO`** (`[kH, kW, 1, C_out]`, `KChanStride == 1`).
- **Zero-Runtime-Cost Weight Caching (`weight_cache.go`, `const_hoist.go`, `buffer.go`, `backend.go`, `executable.go`, `exec_cudagraph.go`):**
  - Added `Backend.transposedWeights` keyed by `(storage, byteOffset, storage.version, perm)` for non-donated `Parameter` conv weights, resolved outside CUDA Graph capture (zero transpose nodes in captured graphs, automatic eviction via `hasTransposedCache` atomic fast-path when original weight buffers are finalized, and version invalidation on donated in-place reuse).
  - Raised compile-time hoisting caps in `const_hoist.go` for `cacheWeight` constant weight transposes (`16 MiB` single / `128 MiB` total) so all ONNX `SharedConstant` conv filters transpose once at compile time.
- **Fast `NHWC` Kernels & Fusion Upgrades:**
  - **2D `NHWC` `OHWI` `ConvGeneral` (`exec_conv.go`, `exec_cudnn.go`, `internal/passes/fuse_conv_bias_act.go`):** zero-copy `1×1` `cuBLASLt` `TN` GEMM with fused Bias+ReLU/GELU, zero-filter-transpose `cuDNN TensorNHWC` (supporting grouped convs `gc >= 1` with no `20 MiB` floor when filter transpose is identity), `im2col_2d_nhwc` `TN` GEMM fallback, and `OHWI` matching in `FuseConvBiasAct`.
  - **2D `NHWC` Depthwise (`kernels/gomlx/conv_pool_bn.cu`, `exec_conv_dw2d.go`):** upgraded all `conv2d_depthwise_nhwc*` kernels with in-register fused `ConvEpilogueSpec` (`bias`/`res`/`act`/`clamp`), 128-bit `R=4` horizontal sliding-window `conv2d_depthwise_nhwc_vec4_f32`, `R=2` horizontal sliding-window `conv2d_depthwise_nhwc_vec8_{f16,bf16}`, and `conv2d_depthwise_nhwc_vec2_f64` (all 0 spills).
  - **2D `NHWC` Spatial & Global `ReduceWindow` + Middle-Axis `[B, Red, C]` `Reduce*` (`kernels/gomlx/conv_pool_bn.cu`, `exec_conv.go`, `exec_reduce.go`):** added coalesced 128-bit `reduce_window_2d_nhwc[_vec4_f32|_vec8_{f16,bf16}|*]` plus 2D `(8, 32)` block-collaborative `reduce_window_2d_nhwc_global_*` kernels (splitting `H*W` across 32 threads per channel vector — fixed an initial `PP-OCRv6` `ReduceWindow` bottleneck `0.54 → 0.06 ms`, `+28.1%` recovery!), reused directly by middle-axis float `[B, Red, C]` reductions in `exec_reduce.go`.
  - **Decomposed LayerNorm Affine Fusion (`internal/passes/fuse_layernorm_residual.go`):** folded single-axis `FusedLayerNorm(gamma=nil, beta=nil) -> Mul(scale) [+ Add(bias)]` directly into `FusedLayerNorm(gamma=scale, beta=bias)` (eliminating all 4 stem/downsampler affine `Mul+Add` pairs in `ConvNeXt-Tiny`).
- Verified with `TestNHWCConvDepthwiseAndReduceF16Parity`, `TestNHWCReduceWindowSpatialAndGlobal`, and `TestConvertNCHWToNHWCEndToEndAndWeightCache` (verifying transpose cancellation, cached weight eviction, post-swap parity, and CUDA Graph capture/replay under `CGO_ENABLED=0` and `-race`) plus 12-case end-to-end parity across all 7 converted CNN models.

#### Step 15 Highlights (`img/s`, `-limit=512 -batch=16 -preload`, RTX 5090)

| Model | DType | Baseline `cuda` | Step 14 `cuda` | **After Step 15** | Step | Cumul. | `onnx:cuda` | `xla:cuda` | vs `onnx:cuda` | vs `xla:cuda` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tasmania-mewc-hgnetv2-b4` | `f16` | 1,125.9 | 4,753.6 | **6,694.5** | **1.41×** | **5.95×** | 2,567.5 | 6,243.9 | **2.61×** | **1.07×** |
| `tasmania-mewc-hgnetv2-b4` | `f32` | 954.5 | 3,549.5 | **4,201.0** | **1.18×** | **4.40×** | 2,107.9 | 4,112.6 | **1.99×** | **1.02×** |
| `mobilenetv4_conv_small` | `f32` / `q4` / `bnb4` | 6,056 | 15,854–15,869 | **17,708–17,772** | **1.12×** | **2.92–2.93×** | 8,593–8,705 | 15,405–17,390 | **2.04–2.07×** | **1.02–1.15×** |
| `mobilenetv4_conv_small` | `f16` | 6,809.3 | 17,861.3 | **19,633.9** | **1.10×** | **2.88×** | 8,277.8 | 16,542.5 | **2.37×** | **1.19×** |
| `resnet-50` | `f32` | 5,293.0 | 5,365.3 | **5,584.0** | **1.04×** | **1.05×** | 2,784.9 | 5,031.2 | **2.01×** | **1.11×** |
| `mobilenet_v2_1.0_224` | `f16` | 2,801.6 | 13,609.1 | **13,974.6** | **1.03×** | **4.99×** | 4,593.9 | 13,919.0 | **3.04×** | **1.00×** |
| `mobilenet_v2_1.0_224` | `f32` / `q4` / `bnb4` | 2,560 | 11,628–11,646 | **11,936–11,940** | **1.03×** | **4.65–4.67×** | 5,658–5,727 | 10,530–10,924 | **2.08–2.11×** | **1.09–1.13×** |
| `convnext-tiny-224` | `q4` / `bnb4` | 52 / 83 | 4,409 / 4,181 | **4,442 / 4,215** | 1.01× | **85.8× / 50.7×** | 2,738 / 2,797 | 4,603 / 4,569 | **1.62× / 1.51×** | 0.96× / 0.92× |

After Step 15, `"cuda"` beats `"onnx:cuda"` on all **34/34** cases (`1.10×–9.13×`) and beats or matches `"xla:cuda"` on **17/22** non-error cases (now including `HGNetV2-B4` `f32`/`f16`, `MobileNetV2:f16`, and `MobileNetV4-Small:q4`). Note: on `MobileNetV3-Small` (a tiny `0.9 ms` model dominated by 9 small SE blocks), the single `[16, 3, 224, 224]` input transpose adds ~`45 µs`, settling at `16,121–17,289 img/s` (still **1.06–1.12×** faster than `xla:cuda` and **2.39–2.68×** faster than `onnx:cuda`).

#### Step 16: `cuBLASLt` `Float16`/`BFloat16` `GELU` Epilogue, `beta=1.0` Residual & LayerScale Folding, and Vectorized 4-Bit/8-Bit Weight Dequantization

Steady-state profiling of the remaining trailing `ConvNeXt-Tiny` variants (`f16`, `q4f16`, `q4`, `bnb4`) after Step 15 showed three remaining bottlenecks across all 18 blocks:
1. All 18 `pwconv1` (`FusedDense`/`FusedQuantizedDense`) layers used exact `ActivationGelu` (`erf`), forcing `cuBLASLt(Bias)` + a separate `fused_act_vec_f16` kernel pass (`~549 MB` of extra VRAM traffic = `~350 µs/batch`). For `Float16` and `BFloat16`, `cuBLASLt`'s tanh-approximated `GELU` epilogue differs from exact `erf` `GELU` by at most `0.000288` (`< 0.6` ULP of `FP16`, `< 0.08` ULP of `BF16`).
2. All 18 `pwconv2` layers executed `FusedDense/FusedQuantizedDense(bias) -> Mul(layer_scale[C]) -> Add(residual)`, costing 15 `Add` (`FusedElemVM`) + 3 `Mul` launches (`~220–240 µs/batch`).
3. `quant_dequant_linear_nf4_to_float` dequantized 1 element per thread with 64-bit integer divisions and byte loads (`~180–230 µs` across 36 quantized layers).

What was implemented:
1. **`cuBLASLt` `Float16`/`BFloat16` `GELU` Epilogue & `beta=1.0` Residual Support (`internal/cublas/lt.go`, `exec_cublaslt.go`, `exec_conv.go`, `exec_conv_nchw.go`):**
   - Extended `LtAPI.ExecutePlan` and `tryExecCuBLASLtGemmEpilogueInContext` with an optional residual buffer `C` (`beta = 1.0`, out-of-place `C != D` and in-place `C == D`) for `ActivationNone`, fusing trailing residuals into `FusedDense`, `FusedQuantizedDense`, and `1×1`/im2col `ConvGeneral` (`MobileNetV2`/`V3`/`V4` inverted-residual projections).
   - Mapped `ActivationGelu` to `LtEpilogueGelu`/`LtEpilogueGeluBias` for `Float16`/`BFloat16` outputs (preserving exact `erf` for `Float32`/`Float64`).
   - *Evaluated and discarded*: enabling `cuBLASLt` `LtEpilogueReluBias` with `beta=1.0` on `ResNet-50:f32`'s TF32 `1×1 Conv + Bias + Residual + ReLU` blocks regressed `resnet-50:f32` by `-6%` (`5,584 → 5,250 img/s`) because cuBLASLt's heuristic chose slower TF32 kernels for `ReluBias` with non-zero `beta`. Restricting `cuBLASLt` residual fusion to `ActivationNone` immediately restored `resnet-50:f32` to `5,586 img/s` (`1.11×` vs `xla:cuda`).
2. **Channel-Scale `Mul` & Residual `Add` Fusion in `FuseDenseBiasAct` + Compile-Time Weight/Bias Pre-Folding (`internal/passes/{passes,fuse_dense_bias_act}.go`, `exec_dense_epilogue.go`, `builder.go`, `executable.go`, `exec_fused.go`, `ops_quant.go`, `graph_arena.go`, `kernels/gomlx/fused.cu`):**
   - Extended `FuseDenseBiasAct` (priority 82) to fuse trailing channel-scale `Mul(dense, scale[C])` and equal-shaped residual `Add(dense, residual)` into `FusedDense` and `FusedQuantizedDense` (eliminating all 15 `Add` and 3 `Mul` ops on `ConvNeXt-Tiny`).
   - Added `preFoldScaledDenseLocked` in `exec_dense_epilogue.go` to pre-multiply compile-time constant `W' = W * colScale` and `bias' = bias * colScale` once at `Compile()` time (with FP16 host-side magnitude verification `|v| <= 16.0` + residual guard to prevent FP16 overflow/subnormal underflow), plus runtime weight-scaling (`K*4 < M`) and 128-bit `fused_scale_res[_vec4_f32|_vec8_{f16,bf16}]` fallbacks for parameter weights.
3. **Vectorized 8-Elements/Thread 4-Bit & 8-Bit Weight Dequantization with In-Kernel `colScale` Folding (`kernels/gomlx/quant.cu`, `exec_quant_dequant_gemm.go`, `exec_quant.go`):**
   - Added `quant_dequant_4bit_vec_to_float` (32-bit packed nibble loads, 32-bit integer arithmetic, 1 scale/zp/colScale load per 8 elements, 128-bit `float4`/`uint4` stores for `QuantLinear` `Uint4`/`Int4` and `QuantNF4`) and `quant_dequant_8bit_vec_to_float` (`uint2` loads for `Int8`/`Uint8`), plus optional `col_scale` support in scalar `quant_dequant_linear_nf4_to_float`.
   - Verified with `TestCuBLASLtResidualBetaOne`, `TestFuseDenseColScaleAndResidual`, and `TestFuseQuantizedDenseColScaleAndResidual` (27 subtests across `F32`/`F64`/`F16`/`BF16`, constant & parameter weights, `QuantLinear` 4-bit/8-bit, `QuantNF4`, `M=1` & `M=32`, CUDA Graph capture/replay) under both `CGO_ENABLED=0` and `-race`, plus 9-model end-to-end numerical parity.

| Model | DType | Baseline `cuda` | Step 15 `cuda` | **After Step 16** | Step | Cumul. | `onnx:cuda` | `xla:cuda` | vs `onnx:cuda` | vs `xla:cuda` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `convnext-tiny-224` | `q4f16` | 51.5 | 6,152.4 | **7,061.7** | **1.15×** | **137.12×** | 4,323.9 | 7,158.6 | **1.63×** | 0.99× |
| `convnext-tiny-224` | `f16` | 894.0 | 6,686.2 | **7,545.0** | **1.13×** | **8.44×** | 4,742.1 | 7,394.8 | **1.59×** | **1.02×** |
| `convnext-tiny-224` | `q4` | 51.8 | 4,441.7 | **4,793.9** | **1.08×** | **92.55×** | 2,737.8 | 4,603.1 | **1.75×** | **1.04×** |
| `convnext-tiny-224` | `bnb4` | 83.1 | 4,215.4 | **4,487.2** | **1.06×** | **54.00×** | 2,796.9 | 4,569.1 | **1.60×** | 0.98× |
| `convnext-tiny-224` | `f32` | 761.9 | 4,677.7 | **4,784.3** | **1.02×** | **6.28×** | 3,079.2 | 4,690.3 | **1.55×** | **1.02×** |
| `mobilenet_v2_1.0_224` | `f16` | 2,801.6 | 13,974.6 | **14,232.4** | **1.02×** | **5.08×** | 4,593.9 | 13,919.0 | **3.10×** | **1.02×** |
| `mobilenet_v2_1.0_224` | `f32` / `q4` / `bnb4` | 2,560 | 11,936–11,940 | **12,095–12,133** | **1.01–1.02×** | **4.71–4.74×** | 5,658–5,727 | 10,530–10,924 | **2.11–2.14×** | **1.11–1.15×** |
| `mobilenetv4_conv_small` | `f16` | 6,809.3 | 19,633.9 | **19,898.7** | **1.01×** | **2.92×** | 8,277.8 | 16,542.5 | **2.40×** | **1.20×** |
| `PP-OCRv6_small_det_onnx` | `f32` | 1,093.7 | 8,734.1 | **8,816.0** | **1.01×** | **8.06×** | 5,153.4 | 9,117.9 | **1.71×** | 0.97× |

After Step 16, `"cuda"` beats `"onnx:cuda"` on all **34/34** cases (`1.11×–9.20×`) and beats `"xla:cuda"` on **19/22** non-error cases (`1.02×–1.20×`, including `ConvNeXt-Tiny:f32/f16/q4`), with the remaining 3 cases within `1–3%` (`ConvNeXt-Tiny:q4f16` `0.99×`, `ConvNeXt-Tiny:bnb4` `0.98×`, `PP-OCRv6:f32` `0.97×`).

#### Step 17: `DotGeneral → FusedDense` Fusion, Compact Packed-Weight Constant Hoisting & Zero-Division 4-Bit/8-Bit Dequantization

Profiling `ConvNeXt-Tiny:bnb4` after Step 16 showed two remaining inefficiencies:
1. 6 of the 33 `MatMulBnb4` nibble-swap `BitwiseOr(ShiftRightLogical, ShiftLeft)` ops on `[3072, 384]` `Uint8` packed weights (`1.18 MiB` each) exceeded `MaxHoistSingleTensorBytes` (`1 MiB`), so `FuseElementwiseSubgraphs` fused them into runtime `FusedElemVM` launches instead of hoisting them at compile time (`~36 µs/batch`).
2. The 3 stage-0 `pwconv1` layers (`K=96`, not divisible by `block_size=64`) fell back to `DotGeneral + Add(bias) + FusedActivation(GELU)` (plus the final classifier `DotGeneral + Add(bias)` across all vision models), missing `cuBLASLt` fused bias epilogues (`~170 µs/batch` on `bnb4`).

What was implemented:
1. **`DotGeneral → FusedDense` Upgrading in `FuseDenseBiasAct` (`ops_dot.go`, `internal/passes/{passes,fuse_dense_bias_act}.go`, `exec_dynamic.go`):**
   - Implemented `DotGeneralDenseInfo.DenseEquivalentLayout` on `dotGeneralParams` so trailing-contracting float `DotGeneral` ops (`lhs[..., K] @ rhs[K, N]` or `rhs[N, K]`) followed by trailing bias `Add`, channel-scale `Mul`, equal-shaped residual `Add`, or pointwise `FusedActivation` automatically upgrade to `OpTypeFusedDense` and use `cuBLASLt` fused epilogues.
   - Updated `exec_dynamic.go` `OpTypeFusedDense` dynamic shape inference to pass `shapes.Invalid()` for bias so leading-ones fused channel biases (e.g., `[1, 1, 1, N]`) work cleanly under dynamic batch sizes.
2. **Compact Packed-Weight Preprocessing Hoisting (`internal/passes/passes.go`, `const_hoist.go`):**
   - Added `passes.IsCompactWeightPreprocOp` (`Uint8`/`Int8` bitwise ops up to `16 MiB` single tensor, counted against the `128 MiB` weight-hoist budget) in both `ComputeConstExprMask` and `hoistConstExprsLocked`, eliminating all 6 runtime `BitwiseOr` nibble-swap launches on `ConvNeXt-Tiny:bnb4` with zero net VRAM overhead (DCE immediately releases the un-swapped original constant).
3. **Zero-Division Addressing in `quant_dequant_{4bit,8bit}_vec_to_float` (`kernels/gomlx/quant.cu`, `exec_quant_dequant_gemm.go`):**
   - Replaced all 5 runtime integer divisions per thread with `ptx.MagicDivU32(cols8)` and power-of-two shift indexing for `ws_col_blk`/`wz_col_blk`, plus `fmaf` fusion for `(q - wz) * ws`. (Note: `ConvNeXt-Tiny:q4f16` remained ~`7,050 img/s` because the 8-element coalesced dequantizer is already memory-bandwidth bound on RTX 5090.)
   - Verified with `TestFuseDotGeneralToFusedDense` (including dynamic-batch 4D leading-ones bias), `CGO_ENABLED=0 go test -count=1 ./...`, `go test -race -count=1 ./...`, and end-to-end parity (`ConvNeXt-Tiny:bnb4` `16/16` vs `xla:cuda`, `q4f16` `16/16` vs `go`).

| Model | DType | Baseline `cuda` | Step 16 `cuda` | **After Step 17** | Step | Cumul. | `onnx:cuda` | `xla:cuda` | vs `onnx:cuda` | vs `xla:cuda` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `convnext-tiny-224` | `bnb4` | 83.1 | 4,487.2 | **4,763.4** | **1.06×** | **57.32×** | 2,796.9 | 4,569.1 | **1.70×** | **1.04×** |
| `mobilenetv4_conv_small` | `f32` / `q4` | 6,056 | 17,705–17,728 | **17,889–17,923** | **1.01×** | **2.95–2.96×** | 8,593–8,705 | 15,405–17,390 | **2.06–2.08×** | **1.03–1.16×** |
| `mobilenetv3_small` | `f32` / `bnb4` | 6,262 | 16,230–16,267 | **16,367–16,418** | **1.01×** | **2.61–2.62×** | 6,740–6,745 | 15,105–15,248 | **2.43–2.44×** | **1.07–1.09×** |

After Step 17, `"cuda"` beats `"onnx:cuda"` on all **34/34** cases (`1.11×–9.18×`) and beats `"xla:cuda"` on **20/22** non-error cases (`1.02×–1.20×`, including `ConvNeXt-Tiny:bnb4` at `1.04×`), with only 2 cases slightly behind (`ConvNeXt-Tiny:q4f16` `0.98×` and `PP-OCRv6:f32` `0.97×`).

#### Step 18: Fused 2D Separable `Gather` (`FuseGather2D`), Post-Reduction Scalar Scale Fusion (`FuseReducePostScale`) & `ElemVMModeOuterInner` (`[B, 1, 1, C] → [B, H, W, C]`)

Profiling `PP-OCRv6_small_det_onnx:f32` (`8,846 img/s` vs `xla:cuda` `9,118 img/s`, `52 µs/batch` gap) after Step 17 revealed three concrete kernel-launch overheads across NHWC vision models:
1. **Back-to-back 2D nearest-neighbor `Resize` `Gather` pairs**: `PP-OCRv6`'s FPN decoder executes 6 pairs of consecutive single-axis `Gather(axis=H)` → `Gather(axis=W)` (12 launches total), materializing the full intermediate H-resized tensor to VRAM before reading it right back for the W-resize.
2. **Global average pooling (`ReduceSum` + `Div(H*W)`)**: Every SE-block and classifier global-average-pool executes `ReduceSum` (`reduce_window_2d_nhwc_global_*`) followed by a separate scalar `Div`/`Mul` launch on `[B, 1, 1, C]` (`5` extra launches in `PP-OCRv6`, `10+` in `MobileNetV3`/`HGNetV2`).
3. **Unfused NHWC SE-block channel scaling (`[B, 1, 1, C] → [B, H, W, C]`)**: `FusedElemVM` only supported scalar (`0`), exact (`1`), stride-1 inner (`2`), leading-axis (`3`), and outer-repeat (`4`) broadcast modes — missing the `[B, 1, 1, C] → [B, H, W, C]` (`(i / (H*W*C)) * C + (i % C)`) pattern used by every NHWC Squeeze-and-Excitation `Mul` and `Add`, leaving SE-block `Mul` + downstream `Add` unfused (`21` standalone `Mul` launches in `PP-OCRv6`).

What was implemented:
1. **Fused 2D Separable `Gather` (`internal/passes/fuse_gather_2d.go`, `kernels/gomlx/shape.cu`, `ops_shape.go`, `exec_shape.go`, `exec_dynamic.go`, `executable.go`):**
   - Added priority-78 `FuseGather2D` pass fusing adjacent single-axis `Gather(Gather(data, idx1, axis1), idx2, axis2)` (`axis1 != axis2`) into a single 2D gather node (`gatherParams.fused2D`).
   - Added `gather_2d_b{1,2,4,8,16}` kernels in `kernels/gomlx/shape.cu` using 32-bit `MagicDivU32` and up to 128-bit coalesced vectorization along the trailing `Inner` dimension across all 15 GoMLX dtypes and all integer index dtypes, eliminating the intermediate tensor allocation and halving VRAM traffic for 2D nearest-neighbor `Resize`.
2. **Post-Reduction Scalar Scale Fusion (`internal/passes/fuse_reduce_scale.go`, `internal/ptx/conv_specs.go`, `kernels/gomlx/conv_pool_bn.cu`, `ops_conv.go`, `exec_conv.go`, `exec_reduce.go`):**
   - Added priority-76 `FuseReducePostScale` pass folding trailing constant scalar `Div(sum, C)` or `Mul(sum, C)` (evaluating constant scalar expressions including `ConvertDType(Int64)`) directly into `ReduceWindow` (`Sum`) and float `ReduceSum` (`HasPostScale`/`PostScale float64`).
   - Extended `ReduceWindow2DNCHWSpec` (`64 B`) and `ReduceWindow2DNHWCSpec` (`72 B`) with `PostScale` in all 8 spatial & global `reduce_window_2d_{nchw,nhwc}[_global]_*` kernels (applying `acc *= post_scale` in registers when `op == 0 && post_scale != 1.0`), and wired `exec_reduce.go` to dispatch `HasPostScale` reductions through the global `NHWC` kernel for all `B >= 1` and `C >= 1`.
3. **`ElemVMModeOuterInner` (`[Outer, 1, Inner] → [Outer, Mid, Inner]`) (`internal/ptx/elem_vm_specs.go`, `kernels/gomlx/elem_vm_core.cuh`, `internal/passes/{elem_vm_ops,fuse_elem_vm}.go`, `exec_elem_vm.go`):**
   - Added `ElemVMModeOuterInner = 5` (`in_idx = (i / param2) * param1 + (i % param1)` with zero-division `fast_div_u32` and 128-bit vectorized `vec4`/`vec2`/`int_vec` loads when `param1` is aligned), enabling `FuseElementwiseSubgraphs` to fold `[B, 1, 1, C] → [B, H, W, C]` SE-block broadcasts into fused elementwise clusters.
4. **Discarded experiment (do not repeat):**
   - Routing `1×1` `ConvGeneral + Bias + non-cuBLASLt Activation` (e.g., `HardSwish`/`SiLU`) through `cuBLASLt(LtEpilogueBias)` + separate `FusedActivation` regressed `PP-OCRv6:f32` (`8,846 → 8,709 img/s`) and `MobileNetV3-Small:f16` (`17,466 → 17,114 img/s`) because `cuBLASLt` `LtEpilogueBias` picks slower GEMM kernels than `cublasGemmEx` on small-channel `1×1` convs (`N = 6..96`). Reverted immediately.
5. **Verification:** Added `TestFuseReducePostScale`, `TestElemVMOuterInnerBroadcast` (`reduce_post_scale_test.go`), and updated `TestGatherAxisFastPaths` (`gather_axis_test.go`). Both `CGO_ENABLED=0 go test -count=1 ./...` and `go test -race -count=1 ./...` pass; end-to-end parity vs `xla:cuda` verified on `PP-OCRv6:f32`, `MobileNetV3-Small:f16`, and `HGNetV2-B4:f16`.

On `PP-OCRv6_small_det_onnx:f32`, Step 18 eliminated **27 kernel launches per batch** (`Mul` `21 → 5`, `Div` `5 → 0`, `Gather` `12 → 6`):

| Model | DType | Baseline `cuda` | Step 17 `cuda` | **After Step 18** | Step | Cumul. | `onnx:cuda` | `xla:cuda` | vs `onnx:cuda` | vs `xla:cuda` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PP-OCRv6_small_det_onnx` | `f32` | 1,093.7 | 8,846.3 | **9,056.3** | **1.02×** | **8.28×** | 5,153.4 | 9,117.9 | **1.76×** | **0.99×** |
| `mobilenetv3_small` | `f16` | 6,856.6 | 17,466.1 | **17,644.4** | **1.01×** | **2.57×** | 6,440.4 | 15,477.7 | **2.74×** | **1.14×** |
| `mobilenetv3_small` | `f32` / `q4` / `bnb4` | 6,260 | 16,293–16,418 | **16,470–16,587** | **1.01–1.02×** | **2.63–2.65×** | 6,717–6,745 | 14,789–15,248 | **2.44–2.46×** | **1.08–1.12×** |
| `mobilenet_v2_1.0_224` | `f32` / `q4` / `bnb4` | 2,560 | 12,006–12,122 | **12,146–12,172** | **1.01×** | **4.73–4.76×** | 5,658–5,727 | 10,530–10,924 | **2.12–2.15×** | **1.11–1.15×** |
| `convnext-tiny-224` | `q4f16` | 51.5 | 7,050.4 | **7,070.1** | 1.00× | **137.28×** | 4,323.9 | 7,158.6 | **1.64×** | **0.99×** |

(Note: adding the `ElemVMModeOuterInner` switch arm to `elem_vm_input_index` caused a minor `~1.0–1.5%` dip on the 12 8-bit `q8`/`int8`/`uint8` models due to one extra branch in `gen_elem_vm.ptx`, still `1.35×–9.11×` faster than `onnx:cuda`.) After Step 18, `"cuda"` beats `"onnx:cuda"` on **34/34** cases (`1.11×–9.11×`) and beats `"xla:cuda"` on **20/22** non-error cases (`1.02×–1.20×`), with both remaining cases within **`1%`** (`PP-OCRv6:f32` only `11 µs/batch` behind, `ConvNeXt-Tiny:q4f16` only `28 µs/batch` behind).

#### Step 19: Fast 2D `NHWC` Transposed Convolution (`col2im_2d_nhwc` + In-Register Epilogue + `layout_opt.go` Propagation) & Decomposed `HardSigmoid(alpha, 0.5)` Fusion

Profiling `PP-OCRv6_small_det_onnx:f32` (`9,056 img/s` vs `xla:cuda` `9,118 img/s`, `11 µs/batch` gap) after Step 18 revealed two remaining inefficiencies shared by vision decoders and PyTorch/Paddle SE-block models:
1. **Mid-graph `NHWC → NCHW` boundary transpose before `ConvTranspose`**: `layout_opt.go` rejected `InputDilations > 1` in `isNCHWConvSeed`, forcing a `19.3 MB` `[16, 56, 56, 96] → [16, 96, 56, 56]` transpose right before the 2 DBNet transposed convs (each of which then transposed its kernel at runtime, ran strided-batched GEMM, ran `col2im_2d_nchw`, and launched a separate epilogue). Meanwhile, 2D `NHWC` `InputDilations > 1` convs (both `ConvTranspose` and strided-conv `dInput` in training) previously fell back to `(inDilH*inDilW)x` zero-filled `im2col_2d_nhwc` + wasted GEMM FLOPs.
2. **Unfused custom-alpha `HardSigmoid(alpha=1/6, beta=0.5)`**: PyTorch/Paddle models (`PP-OCRv6`, `MobileNetV3-Small`) emit `HardSigmoid(alpha=1/6, beta=0.5)` in SE blocks, which GoMLX decomposes into `Clamp(0, Add(Mul(x, 1/6), 0.5), 1)` (leaving 5 extra `FusedElemVM` launches on `PP-OCRv6` and 7+ on `MobileNetV3-Small` right after `Conv1x1 + Bias`).

What was implemented:
1. **Fast 2D `NHWC` Transposed Convolution (`kernels/gomlx/conv_pool_bn.cu`, `exec_conv.go`, `layout_opt.go`, `graph_arena.go`, `internal/passes/fuse_conv_bias_act.go`):**
   - Added zero-atomic coalesced `col2im_2d_nhwc_{f32,f64,f16,bf16}` and 128-bit vectorized `col2im_2d_nhwc_vec{4_f32,8_f16,8_bf16,2_f64}` kernels with full in-register `ConvEpilogueSpec` fusion (bias, residual, all 11 activations, and clamp — zero extra epilogue pass).
   - Wired `tryExecConv2DNHWCInContext` (`exec_conv.go`) for `gc == 1 && (inDilH > 1 || inDilW > 1) && sH == 1 && sW == 1 && kDilH == 1 && kDilW == 1` across `HWOI` (zero kernel transpose), `HWIO`, and `OHWI` kernels using a single `cublasGemmEx` `input[B*iH*iW, cIn] @ W_hwoi[kH*kW*cOut, cIn]^T` + `col2im_2d_nhwc*` (also accelerating 2D `NHWC` strided-conv `dInput` in training), and added 4D transposed `col2im` scratch sizing in `graph_arena.go`.
   - Enabled `InputDilations > 1` in `layout_opt.go` (`isNCHWConvSeed` + cached `OIHW → HWOI` kernel transposition) and added `HWOI` support to `FuseConvBiasAct`, eliminating the `19.3 MB` mid-graph transpose (and the final `[B, 224, 224, 1] → [B, 1, 224, 224]` output is zero-copy `isIdentityPermIgnoringOnes`).
2. **Parameterized `HardSigmoid(alpha, 0.5)` Fusion (`kernels/gomlx/{conv_epilogue.cuh,fused.cu}`, `internal/passes/fuse_conv_bias_act.go`):**
   - Extended `conv_ep_apply_act_{f32,f64}` and `apply_act_{f32,f64}_param` so `ActivationHardSigmoid` honors custom non-zero `act_param` (`alpha`, defaulting to `0.2`).
   - Added `matchDecomposedHardSigmoid` in `FuseConvBiasAct` to fuse `Clamp(0, Add(Mul(conv, alpha), 0.5), 1)` directly into `ConvGeneral`, eliminating all 5 `Clamp` (`FusedElemVM`) launches in `PP-OCRv6` and all SE-block `HardSigmoid` launches in `MobileNetV3-Small`.
3. **Verification:** Added `TestConv2DNHWCTransposedAndEpilogues`, `TestConvDecomposedHardSigmoidFusion`, and `TestLayoutOptTransposedConvPropagation` (`conv2d_nhwc_transposed_test.go`). Both `CGO_ENABLED=0 go test -count=1 ./...` and `go test -race -count=1 ./...` pass; `PP-OCRv6:f32` matches `xla:cuda` `16/16` ArgMax (`max |logit diff| = 0.00651`).

| Model | DType | Baseline `cuda` | Step 18 `cuda` | **After Step 19** | Step | Cumul. | `onnx:cuda` | `xla:cuda` | vs `onnx:cuda` | vs `xla:cuda` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PP-OCRv6_small_det_onnx` | `f32` | 1,093.7 | 9,056.3 | **9,218.1** | **1.02×** | **8.43×** | 5,153.4 | 9,117.9 | **1.79×** | **1.01×** |
| `mobilenetv3_small` | `f32` | 6,262.4 | 16,469.7 | **16,937.0** | **1.03×** | **2.70×** | 6,745.4 | 15,247.6 | **2.51×** | **1.11×** |
| `mobilenetv3_small` | `f16` | 6,856.6 | 17,644.4 | **18,104.6** | **1.03×** | **2.64×** | 6,440.4 | 15,477.7 | **2.81×** | **1.17×** |
| `mobilenetv3_small` | `q4` / `bnb4` | 6,258 | 16,552–16,587 | **16,848–16,859** | **1.02×** | **2.69–2.70×** | 6,717–6,740 | 14,789–15,105 | **2.50–2.51×** | **1.12–1.14×** |
| `mobilenet_v2_1.0_224` | `f16` | 2,801.6 | 14,241.7 | **14,333.2** | **1.01×** | **5.12×** | 4,593.9 | 13,919.0 | **3.12×** | **1.03×** |

After Step 19, `"cuda"` beats `"onnx:cuda"` on **34/34** cases (`1.11×–9.10×`) and beats `"xla:cuda"` on **21/22** non-error cases (`1.01×–1.20×`, including `PP-OCRv6:f32`), leaving only **`ConvNeXt-Tiny:q4f16`** (`7,075` vs `7,159`, `26 µs/batch` gap) for a 22/22 sweep!

#### Step 20: Double-Buffered Multi-Stream CUDA Graph Weight-Dequantization Prefetcher (`quantDequantPrefetcher`)

Profiling `ConvNeXt-Tiny:q4f16` (`7,075 img/s`, `2.261 ms/batch`) vs `ConvNeXt-Tiny:f16` (`7,570 img/s`, `2.113 ms/batch`) showed a `148 µs/batch` gap across the 36 `FusedQuantizedDense` layers — spent serially running `quant_dequant_4bit_vec_to_float` on stream 0 immediately before each `cuBLASLt` Tensor Core GEMM. Because quantized weights, scales, zero-points, and column scales are graph-entry constants/parameters with zero dependency on activations, every weight dequantization can run asynchronously ahead of time inside the captured CUDA Graph DAG.

What was implemented (`exec_quant_dequant_gemm.go`, `exec_quant.go`, `exec_multidense.go`, `executable.go`, `exec_cudagraph.go`, `graph_arena.go`, `quant_dequant_gemm_test.go`):
1. **Double-Buffered Arena Ring (`quantDequantPrefetcher`):**
   - During CUDA Graph capture when `graphForkScheduler` is inactive (`forkSched == nil`), scans `cf.nodes` for `QuantLinear` / `QuantNF4` `FusedQuantizedDense` layers (`M >= 8` or dynamic) whose weight inputs (`w`, `wScale`, optional `wZP`, optional `colScale`) are immutable graph-entry constants, hoisted constants, or non-donated parameters (unwrapping zero-copy views) with `wDeqBytes <= 32 MiB`.
   - Allocates two virgin arena slots `slots[0..1]` at `t = 0` (before step 0, preventing any arena address overlap with stream-0 intermediates) and joins `deqStream = lane.forkStreams[0]` into the CUDA Graph capture via `startEvt` at `t = 0` (rejoining via `endEvt` in `finish()` before `StreamEndCapture`).
   - For layer `k` (`slot = k & 1`): `deqStream` waits on `gemmDoneEvt[slot]` (for `k >= 2`, WAR safety) before writing `quant_dequant_*` into `slots[slot]` and recording `deqReadyEvt[slot]`. Meanwhile stream 0 runs any activation dequantization/cast/bias prep, waits on `deqReadyEvt[slot]` (RAW safety) right before the `cuBLASLt`/`cuBLAS` GEMM, and records `gemmDoneEvt[slot]` immediately after the GEMM completes.
   - This overlaps `dequant(W_0)` and `dequant(W_1)` with the stem conv / `DWConv` / `LayerNorm`, and overlaps `dequant(W_{k+2})` with `GEMM_{k+1}` + `DWConv` + `LayerNorm` across the entire network.
2. **Verification:** Added `TestQuantDequantPrefetchMultiLayerCUDAGraph` (5-layer stacked 4-bit `FusedQuantizedDense` with GELU + residuals across `Float16` and `Float32`, verifying CUDA Graph capture + multi-input replay parity vs eager `cuda:nograph`). Both `CGO_ENABLED=0 go test -count=1 ./...` and `go test -race -count=1 ./...` pass; end-to-end parity verified (`ConvNeXt-Tiny:q4f16` `16/16` vs `go`, `q4` and `bnb4` `16/16` vs `xla:cuda`).

| Model | DType | Baseline `cuda` | Step 19 `cuda` | **After Step 20** | Step | Cumul. | `onnx:cuda` | `xla:cuda` | vs `onnx:cuda` | vs `xla:cuda` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `convnext-tiny-224` | `q4f16` | 51.5 | 7,075.4 | **7,281.2** | **1.03×** | **141.38×** | 4,323.9 | 7,158.6 | **1.68×** | **1.02×** |
| `convnext-tiny-224` | `q4` | 51.8 | 4,782.4 | **4,860.5** | **1.02×** | **93.83×** | 2,737.8 | 4,603.1 | **1.78×** | **1.06×** |
| `convnext-tiny-224` | `bnb4` | 83.1 | 4,764.2 | **4,806.2** | **1.01×** | **57.84×** | 2,796.9 | 4,569.1 | **1.72×** | **1.05×** |
| `convnext-tiny-224` | `q8` / `int8` / `uint8` | 32–38 | 2,017–2,035 | **2,024–2,041** | **1.00×** | **53.85–63.50×** | 223–235 | error | **8.67–9.14×** | — |

#### Final Standings After Step 20 (All 34 Benchmark Cases)

`"cuda"` now beats **`"onnx:cuda"` on 34/34 cases (`1.11×–9.14×`)** AND beats **`"xla:cuda"` on ALL 22/22 non-error cases (`1.01×–1.21×`)** (while `xla:cuda` fails on all 12 `q8`/`int8`/`uint8` models), achieving up to **`141.4×`** speedup over the initial `"cuda"` baseline.

---

### Follow-Up 26: `PaddlePaddle/PP-LCNet_x1_0_textline_ori_onnx` — Compile-Time `Identity` Elimination, `Conv + BatchNorm / Channel-Affine` Folding & Host-Only Dynamic Shape Vectors (`batch=1, 16, 256`)

Benchmark workload on RTX 5090 (`sm_120`, `80×160×3` NCHW Float32 ONNX classifier, `-limit=2048 -preload`):
```bash
GOMLX_BACKEND=cuda go run -tags=onnx github.com/gomlx/go-huggingface/benchmarks/image_classification \
  -model=PaddlePaddle/PP-LCNet_x1_0_textline_ori_onnx -limit=2048 -batch=<1|16|256> -preload
```

#### Baseline Profiling Findings (`GOMLX_OP_PROFILE` + `GOMLX_CUDA_GRAPH_DEBUG=1`)

Before optimization, `"cuda"` beat `"onnx:cuda"` across all three batch sizes but trailed `"xla:cuda"` by `15–30%` (`batch=1`: `2,714` vs `3,858–4,280 img/s`; `batch=16`: `16,311` vs `21,559–22,027 img/s`; `batch=256`: `18,387` vs `21,551–21,671 img/s`). Profiling immediately pinpointed three general bottlenecks:

1. **Unfolded Decomposed Inference `BatchNormalization` After All 27 Convs (`66.1%` of GPU time at `batch=256`, `54.6%` at `batch=16`, `33.3%` at `batch=1`):**
   - `onnx-gomlx` lowers ONNX `BatchNormalization` into `Sub(conv, mean) → Div(..., Sqrt(Add(var, eps))) → Mul(..., gamma) → Add(..., beta)`.
   - `FuseElementwiseSubgraphs` fused each BN into a standalone `FusedElemVM` (`Add`, 27 launches/run = **`46.4%`** of GPU time at `batch=256`, `5.66 ms/batch`), AND blocked `FuseConvBiasAct` from seeing the trailing `FusedActivation(HardSwish)` (27 more separate launches = **`19.7%`** of GPU time at `batch=256`, `2.41 ms/batch`).
2. **Stray `OpTypeIdentity` Ops Blocking SE-Block Epilogue Fusion:**
   - Exported Paddle/ONNX `Identity` nodes sat between `Conv1x1 + Add(bias)` and `FusedActivation(Relu)` / decomposed `HardSigmoid(1/6, 0.5)` (`Clamp`), leaving 2 `Relu`, 2 `Clamp`, and 7 `Identity` ops unfused per batch.
3. **Mid-Graph `cuStreamSynchronize` Breaking Dynamic-Batch CUDA Graph Capture (`-dynamic=true`):**
   - `onnx-gomlx` translates dynamic ONNX `Shape → Slice → Concat([batch], [-1]) → Reshape` into `DynamicShape → Slice → Concatenate → Slice → Reshape([]) → Equal(0) → Where(eq, DynamicDimensionSize, val) → DynamicReshape`.
   - Because `DynamicShape`, 1D `Slice`, 1D `Concatenate`, and `sharedConstData` 1D integer constants (`[-1]`) did not propagate host-cached integer vectors (`hostIntVec`), `DynamicReshape` fell back to `readScalarIntInContext` (`MemcpyDtoHAsync` + `StreamSynchronize`), which aborted CUDA Graph capture (`CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED (900)`) and forced eager dispatch (`+66 µs/batch` at `batch=1`).

#### What Was Implemented

1. **Compile-Time `Identity` Elimination (`builder.go`, `internal/passes/elim_identity.go`):**
   - Added `elimIdentityNodes` in `builder.go` (before `convertNCHWToNHWCPass`) and priority-110 `ElimIdentity` in `internal/passes` to rewire consumers of non-captured `OpTypeIdentity` nodes directly to their underlying inputs and prune non-output `Identity` ops.
2. **General Compile-Time `ConvGeneral + BatchNorm / Channel-Affine` Folding (`conv_affine_opt.go`, `layout_opt.go`, `const_hoist.go`, `builder.go`, `internal/passes/passes.go`):**
   - Added `foldConvAffinePass` running right after `convertNCHWToNHWCPass` and before `runGraphPasses` for 1D (`NLC`) and 2D (`NHWC`/`NCHW`) float convolutions (`Float32`, `Float64`, `BFloat16`; excluding `Float16` to avoid narrow-exponent overflow/underflow from high-gain BN scales).
   - Algebraically folds arbitrary single-consumer constant-parameter channel-affine chains (`Add`, `Sub`, `Mul`, `Div`, decomposed `BatchNormalization`, and native `OpTypeBatchNormForInference` — also propagated through `layout_opt.go` with `featureAxis` remapping) into pure const-expr IR nodes `W' = W * scale` (marked `hoistAsWeight = true`, eligible up to `16 MiB` single / `128 MiB` total in `ComputeConstExprMask` and `hoistConstExprsLocked`) and `Add(Conv(x, W'), bias')`.
   - `FuseConvBiasAct` then automatically absorbs `Conv + Bias + HardSwish/ReLU/HardSigmoid/Clamp` (in-register for all 13 depthwise convs; fused epilogue for all pointwise/standard convs), and `hoistConstExprsLocked` evaluates `W'` and `bias'` once at compile time and frees the original unfolded weights and BN constants. (As a bonus, SE-block `Conv + Bias + Mul(1/6) + Add(0.5) + Clamp(0, 1)` folds the `1/6` scale and `0.5` offset directly into the conv weights and bias, leaving only a fused `[0, 1]` clamp!)
3. **Host-Cached Small 1D Integer Shape Vectors & Extended `hostOnly` Analysis (`buffer.go`, `shared_const.go`, `builder.go`, `exec_dynamic.go`, `executable.go`):**
   - Added `hostIntVec []int64` (`<= 16` elements) on `Buffer` and `sharedConstData` (plus scalar `Bool` caching on `sharedConstData`), propagated across `DynamicShape`, 1D `Slice`, 1D `Concatenate`, `Reshape` (including zero-copy views/slices), integer/bool scalar comparisons, `LogicalNot`, and scalar `Where`.
   - Extended compile-time `hostOnly` analysis in `builder.go` across the full dynamic shape-vector chain, eliminating all 8 shape-op GPU launches and mid-graph `StreamSynchronize` stalls so dynamic-batch CUDA Graphs capture and replay with zero failures.
4. **Verification (`conv_affine_test.go`):**
   - Added `TestElimIdentityUnblocksConvFusion`, `TestFoldConvAffineAndBatchNorm` (4-conv NCHW→NHWC trunk with standard/depthwise/pointwise/pre-biased/native-BN + `Float64`/`BFloat16`/`Float16`-safety subtests), and `TestHostOnlyDynamicShapeVectorAndCUDAGraph` (verifying `hostOnly` flags and 0-failure CUDA Graph capture across dynamic batch sizes `1, 4, 16`).
   - Verified `CGO_ENABLED=0 go test -count=1 ./...` and `go test -race -count=1 ./...` both pass, end-to-end `PP-LCNet` parity (`16/16` ArgMax vs `"go"`, `max |logit diff| = 0.000930`; `16/16` vs `"xla:cuda"`, `max |logit diff| = 0.000370`), and zero regressions on `PP-OCRv6_small_det_onnx` (`9,184 img/s`) and `ConvNeXt-Tiny:f16` (`7,498 img/s`).

#### Results on `PaddlePaddle/PP-LCNet_x1_0_textline_ori_onnx` (`-limit=2048 -preload`, RTX 5090)

| Batch | `cuda` Baseline | **`cuda` After** | **`cuda` Speedup** | `cuda:nocudnn` | `onnx:cuda` | `xla:cuda` | **`cuda` vs `onnx:cuda`** | **`cuda` vs `xla:cuda`** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | `2,714 img/s` (`368 µs`) | **`4,888 img/s`** (`205 µs`) | **1.80×** | `4,853 img/s` (`206 µs`) | `2,250 img/s` (`445 µs`) | `4,280 img/s` (`234 µs`) | **2.17× faster** | **1.14× faster** |
| **16** | `16,311 img/s` (`981 µs`) | **`29,314 img/s`** (`546 µs`) | **1.80×** | `28,807 img/s` (`555 µs`) | `12,338 img/s` (`1,297 µs`) | `21,559 img/s` (`742 µs`) | **2.38× faster** | **1.36× faster** |
| **256** | `18,387 img/s` (`13.92 ms`) | **`32,797 img/s`** (`7.81 ms`) | **1.78×** | `31,539 img/s` (`8.12 ms`) | `8,047 img/s` (`31.81 ms`) | `21,551 img/s` (`11.88 ms`) | **4.08× faster** | **1.52× faster** |

*Warmup & memory: `cuda` compiles in `177–225 ms` (vs `xla:cuda` `2.15–2.98 s`, **12–13× faster**) using `1.3 GiB` MaxRSS (vs `xla:cuda` `2.4–2.7 GiB`, **~2× lower**). Post-optimization `GOMLX_OP_PROFILE` shows `Add`: `27→0`, `FusedActivation`: `29→0`, `Clamp`: `2→0`, `Identity`: `7→0`, with `ConvGeneral` now accounting for `79.2%` (`batch=1`), `87.0%` (`batch=16`), and `91.7%` (`batch=256`, `5.35 ms/batch`) of total GPU execution time.*

---

### Follow-Up 27: `SLANet-plus` (`While` Control-Flow Optimizations, `If → Where`, Host-Cached Shape Propagation & In-Arena `While` Body CUDA Graph Capture) (2026-12-20)

Benchmark workload on **NVIDIA GeForce RTX 5090** (`sm_120`, CUDA 13.5): `ms://RapidAI/RapidTable` (`slanet-plus.onnx`, PaddleOCR table-structure recognition: 77-conv CNN backbone + opset-14 `Loop` GRU/attention decoder), comparing warmed-up GoMLX `exec.Call` (`cuda` and `cuda:notf32`) vs warmed-up ORT 1.32.0 CUDA `session.Run` (3 warmup runs, 20 timed iterations for `batch=1,2`, 10 timed iterations for `batch=16`, identical seeded inputs as in `../compute/docs/Optimizations.md`):
- `batch1_488`: `[1, 3, 488, 488]` → `[1, 10, 8]` + `[1, 10, 50]` (9 decoder loop steps)
- `batch2_488`: `[2, 3, 488, 488]` → `[2, 18, 8]` + `[2, 18, 50]` (17 decoder loop steps)
- `batch16_488`: `[16, 3, 488, 488]` → `[16, 103, 8]` + `[16, 103, 50]` (102 decoder loop steps)

#### Baseline Profiling Findings (`GOMLX_OP_PROFILE=1` + `GOMLX_CUDA_GRAPH_DEBUG=1`)

After fixing multi-output dead-projection slot corruption in `layout_opt.go` and `conv_affine_opt.go` (PR #12), baseline `"cuda"` ran `1.15×–1.56×` slower than ORT 1.32.0 CUDA (`batch=1`: `6.000 ms` vs `3.849 ms`; `batch=2`: `11.108 ms` vs `7.397 ms`; `batch=16`: `65.056 ms` vs `56.394 ms`). Profiling revealed the CNN trunk was already blazingly fast (`0.66 ms` at `batch=1`, `3.22 ms` at `batch=16`), while **`While` consumed `85.7%` (`batch=1`) to `93.8%` (`batch=16`) of total runtime** at a virtually batch-independent **`585–602 µs/step`** (~275 eager ops/step):

1. **Unoptimized `While` State & Loop-Invariant Ops (`32` states, `3` invariant ops repeated `9×/17×/102×`)**: `paddle2onnx` passes 18 unchanged weights/features as pass-through loop states, plus dead write-only states (`undefined_var_*`, `set_value_2`, `fill_constant_21` self-cycle, unused `iter` when unreferenced), and recomputes loop-invariant `MatMul.0 [B,256,96]×[96,256]` and `Transpose`s inside every iteration.
2. **Mid-Body `OpTypeIf` Host Sync**: a trivial 4-op scalar `If` (`if (pred) { const } else { x + 1 }`) inside the loop body forced a `MemcpyDtoHAsync + cuStreamSynchronize` on every iteration and blocked CUDA Graph capture of `bodyCF`.
3. **Mid-Body Dynamic Shape Sync Stalls (`[1]Int64` & `Float64` `runtimeRange`)**: `Slice` zero-copy alias dropped `hostIntVec`, size-1 `[1]Int64`/`[1]Bool` shape ops were not host-propagated (and got fused into `FusedElemVM`), `Gather`/`ReduceProduct` on `hostIntVec` were not host-propagated, and ONNX `Range`'s `Float64` `Ceil(Div(limit-start, delta)) → Int64 → DynamicIota` fused into `FusedElemVM` and forced GPU→CPU `StreamSynchronize` inside `DynamicIota` on every step.
4. **Eager Per-Iteration Dispatch & `condCF` Overhead**: `While` executed `condCF` (`LogicalAnd(state[bool], LessThan(state[iter], limit))` = 2 GPU kernels + 2 pool allocs + D2H sync) and all ~200+ ops of `bodyCF` eagerly on every step instead of capturing `bodyCF` into a CUDA Graph.
5. **Cross-Slot Donated Output Ping-Pong (caught during optimization)**: `bodyCF` returned `outSourceDonatedInput` with `paramIdx != outIdx` (`set_value_0` adopting `fill_constant_9`'s buffer while `fill_constant_9` adopted `set_value_0`'s old buffer), ping-ponging two `directInputs` pointers every iteration and triggering `cuGraphExecUpdate` on every step until `donatedOutParams` was restricted to same-slot in-place updates (`os.paramIdx == j`).

#### What Was Implemented

1. **Compile-Time Control-Flow Optimizations (`while_opt.go`, `builder.go`)**:
   - **Pure small `If → Where` lowering (`lowerSimpleIfsInFunction`)**: inlines exclusive pure static-shape `OpTypeIf` closures (`<= 16` compute ops/branch, output `<= 256` elems) as branchless `Where` ops, eliminating mid-body `OpTypeIf` host syncs and unblocking `While` body CUDA Graph capture.
   - **`While` pass-through state elimination, inter-iteration dead-state elimination & LICM (`optimizeWhileLoopsInFunction`)**: compacts `32 → 14 → 11` state slots on `slanet-plus` (eliminating 18 pass-through states + 3 dead states/cycles), hoists pure loop-invariant subgraphs (`MatMul.0`, `Transpose`s) into `parentFn` before `While`, and runs `hoistConstExprsLocked` + `analyzeCUDAGraphEligibility` across all compiled closures.
   - Fixed `execWhileInContext` exit copy to use on-stream `copyBufferOnStreamInContextLocked` instead of `copyBufferInContextLocked`, and forwarded `profSteps` into `Call`/`If`/`While` closures for accurate `GOMLX_OP_PROFILE` inner-op visibility.
2. **Complete Host-Cached Size-1 / 1D Int & Scalar Float Propagation (`buffer.go`, `shared_const.go`, `exec_dynamic.go`, `executable.go`, `exec_shape.go`, `builder.go`, `internal/passes/{elem_vm_ops,fuse_elem_vm}.go`)**:
   - Propagated `hasHostScalarInt`/`hasHostScalarBool`/`hasHostScalarFloat`/`hostIntVec` across size-1 `[1]` & 1D `<= 16` `BinaryOp`, `UnaryOp` (`LogicalNot`, `Ceil`/`Floor`/`Round`/`Neg`/`Abs`), `Where`, `ConvertDType` (`Int ↔ Float32/Float64`), `Reshape`, `BroadcastInDim`, `Slice` (including zero-copy alias fast path), `Gather` (1D `hostIntVec`), `Reduce*`, `DynamicReshape`, `DynamicBroadcastInDim`, and `DynamicIota`, and excluded size-1 non-float ops + dynamic-dim-spec-feeding scalar float chains (`feedsDynDimSpec`) from `FuseElementwiseSubgraphs`.
   - Guarded `Gather` and `DynamicUpdateSlice` host-scalar byte-offset shortcuts with `!isCapturing` so CUDA Graph capture never bakes a changing loop index into a static pointer offset.
3. **Fast `While` Condition Evaluation, Deferred-Warmup Closure CUDA Graph Capture & In-Arena Steady-State Loop (`exec_while_graph.go`, `exec_controlflow.go`, `exec_cudagraph.go`)**:
   - Added `detectFastWhileCond` supporting direct bool state (`state[bool]`), pure counted loops (`state[iter] <cmp> limit`), and `LogicalAnd(state[bool], state[iter] <cmp> limit)` without launching `condCF` GPU kernels.
   - Added `analyzeClosureHostEval` + `evalClosureHostMeta` to verify all concrete dynamic dim specs (`dynDimSpecKey`) on host in `< 1 µs` before `GraphLaunch` (guaranteeing soundness even for growing-shape loops like `DynamicIota(i+1)` or boundary transitions) and propagate host-computable loop-counter outputs across `GraphLaunch` iterations.
   - Added `execClosureWithCUDAGraphInContext` (deferred capture on first key observation so iter 0 warms cuBLAS/PTX, adaptive staging of changing captures copied once per `While` invocation via `copyStagedCapsOnce`, same-slot `k == j` reuse preference in `replayCUDAGraphInContext`, and `os.paramIdx == j` check preventing cross-slot pointer ping-pong) plus `tryRunInArenaWhileLoop` keeping all-staged `While` state resident in the CUDA Graph arena across iterations 0..N (`arena[out] → arena[in]` directly, 0 per-step buffer allocs/adoptions, 0 syncs on pure counted loops).
4. **Verification (`controlflow_test.go`)**:
   - Added `TestWhileOptimizationsAndCUDAGraph` covering `If → Where`, pass-through/dead-state elimination, LICM, multi-run in-arena CUDA Graph replay, and growing-shape `DynamicIota(i+1)` safety.
   - Verified `CGO_ENABLED=0 go test -p 1 -count=1 ./...` and `go test -race -p 1 -count=1 ./...` pass, `slanet-plus` (`cuda:notf32`: `cos=1.0000000`, `max_abs=8.08e-06`) and `paddleocr-textline-cls` (`static`+`dynamic`, `max_abs=2.68e-07`) pass in `onnx-gomlx/modeltests`.

#### Step-by-Step Results (`slanet-plus.onnx`, RTX 5090, warmed-up median latency)

| Case | Steps | Baseline (`cuda`) | + `If→Where`, Pass-Through & LICM | + Size-1/1D Host Shape Prop | + Closure CUDA Graph & Dead-State Elim | **+ `fastWhileCond` & In-Arena Loop (`cuda`)** | `cuda:notf32` | Total Speedup | ORT 1.32.0 CUDA | **`cuda` vs ORT CUDA** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `batch1_488` | 9 | `6.000 ms` | `5.584 ms` | `5.122 ms` | `2.767 ms` | **`2.654 ms`** *(min `2.628 ms`)* | `2.735 ms` | **`2.26×`** | `3.849 ms` | **`1.45×` faster** |
| `batch2_488` | 17 | `11.108 ms` | `10.427 ms` | `9.600 ms` | `5.116 ms` | **`4.765 ms`** *(min `4.638 ms`)* | `4.713 ms` | **`2.33×`** | `7.397 ms` | **`1.55×` faster** |
| `batch16_488` | 102 | `65.056 ms` | `61.688 ms` | `57.561 ms` | `31.197 ms` | **`28.784 ms`** *(min `28.257 ms`)* | `28.733 ms` | **`2.26×`** | `56.394 ms` | **`1.96×` faster** |

---

### Follow-Up 28: `PP-FormulaNet_plus-M` (Varying-Shape In-Arena `While` CUDA Graphs, Pre-`While` Encoder Prefix Graphs, `FuseDecomposedSDPA` & Single-Pass Vectorized Decode SDPA) (2026-12-20)

Benchmark workload on **NVIDIA GeForce RTX 5090** (`sm_120`, CUDA 13.5): `opendatalab/MinerU-4_models_onnx` (`MFR/pp_formulanet_plus_m/PP-FormulaNet_plus-M.onnx`, formula OCR encoder-decoder: 174-conv vision backbone + 12 precomputed cross-attention K/V projections + opset-14 varying-shape `Loop` 6-layer Transformer decoder with `d=512`, 16 heads, `head_dim=32`, 50,000-vocab LM head, and 12 growing KV-cache tensors `[B, 16, past, 32]` + growing `history [B, length]`), comparing warmed-up GoMLX `exec.Exec` (`cuda` in both `static` and `dynamic` batch modes) vs warmed-up ORT 1.32.0 CUDA `session.Run` (3 warmup runs, 10 timed iterations):
- `batch1_384`: `[1, 1, 384, 384]` → `[1, 24]` (23 decoder loop steps)
- `batch2_384`: `[2, 1, 384, 384]` → `[2, 24]` (23 decoder loop steps)
- `batch8_384`: `[8, 1, 384, 384]` → `[8, 24]` (23 decoder loop steps)

#### Baseline Profiling Findings (`GOMLX_OP_PROFILE=1`, `compute/profile`, Go `pprof`)

At baseline (`6fb638c`), GoMLX `"cuda"` already beat ORT 1.32.0 CUDA (`18.90 / 21.96 / 29.48 ms` static vs ORT `21.50 / 30.46 / 40.52 ms`), but profiling revealed four major bottlenecks:
1. **Varying-Shape `While` Body Forced Eager Execution (`~15.95–17.23 ms`, `56–85%` of total runtime)**: `execWhileInContext` skipped CUDA Graph capture whenever `whileParams.hasVaryingShape` was true, dispatching ~250 ops × 23 steps eagerly despite `bodyCF.graphCapturable == true`.
2. **Per-Step Host Meta, Capture Staging & Allocation Overhead (`~3.5 ms` across 23 steps even after enabling per-step CUDA Graphs)**:
   - `capIsConst` only checked `OpTypeConstant` (missing `OpTypeParameter` and `parentCF.constHoisted`), staging 149 model weights (~96 MiB) instead of 18 runtime captures (~3 MiB).
   - `evalClosureHostMeta` walked ~900 nodes per step (`1.4 ms`), `replayCUDAGraphInContext` issued `759 MemcpyDtoDAsync` + `368 cuMemAllocAsync/cuMemFreeAsync` calls across the 23 steps (`1.5 ms`), and `buildClosureGraphCacheKey` / `directCapsMatch` re-serialized 151 capture shapes and locked 130 pointers every step (`0.5 ms`).
   - `condCaps[limitCapIdx]` (`max_trip_count`) lacked `hasHostScalarInt`, causing `fastCond` to fall back to launching `condCF` (`LessThan` + `LogicalAnd`) on the GPU 24 times and blocking the in-arena fast loop.
3. **Eager Pre-`While` Encoder Trunk**: `mainCF` rejected CUDA Graph capture at `OpTypeWhile` (step 1448), launching all 174 encoder Convs + 15 Concats + 13 Dense eagerly (also affecting `slanet-plus`'s 77-conv trunk).
4. **12 Decomposed 3D Attention Blocks (`60` serial kernels/step → `1,380` launches/run)**: both self-attention (6 layers) and cross-attention (6 layers, whose `Transpose(K)` had been prematurely hoisted by LICM before fusion passes ran) ran `Mul(Q, scale) → Transpose(K) → DotGeneral(Q, K^T) → FusedSoftmax → DotGeneral(P, V)` as 5 separate kernels; furthermore, `FusedScaledDotProductAttention` ran 2-stage Split-KV for `kvLen >= 64` (2 kernels + scratch) or scalar `fused_sdpa_f32` (17 barriers/tile) for `kvLen < 64` / `totalRows > 64`.

#### What Was Implemented

1. **Per-Step Varying-Shape `While` CUDA Graph Capture & Self-Packing In-Arena Loop (`exec_while_graph.go`, `exec_controlflow.go`, `exec_cudagraph.go`, `executable.go`)**:
   - Enabled `execClosureWithCUDAGraphInContext` for varying-shape `While` loops (`hasVaryingShape == true`) with deferred capture on `seenCount == 0`, upfront capture staging of non-constant activations at `arena[0..capPrefix)` (`capIsConst` recognizing `OpTypeConstant`, `OpTypeParameter`, and `parentCF.constHoisted`), and larger initial arena headroom (`min(max(2*needed, needed+8 MiB), 64 MiB)`) to avoid mid-loop arena resizes.
   - Added `evalClosureHostMeta` support for multi-output projections (`node.parentNode != nil`), `FusedAttentionQKVProjection`, `fusedMultiDense`, `fusedGatedDense`, `layerNormSumSkipped`, and `elemVMSkipped`, and memoized `(dimSpecKey, outMeta)` per lane in `laneGraphCache.hostMetaCache` (eliminating `1.4 ms` of repeated host shape evaluation).
   - Precomputed `whileLoopCapState` (`capShapeKey`, `capHostMetaKey`, `capPtrs`) once per `While` invocation, and read loop-invariant scalar integer bounds (`condCaps[limitCapIdx]`) once before iteration 0 into a race-free local copy of `fastWhileCond` (eliminating all 24 `condCF` GPU launches).
   - Implemented **self-packing varying-shape graphs** (`inArenaNextReady`): before `StreamEndCapture`, each all-staged varying-shape step graph `entry[t]` packs its outputs directly into `[capPrefix .. capPrefix+nextStagedInBytes)` — matching `entry[t+1]`'s exact `stagedInputs` layout byte-for-byte — enabling **`tryRunInArenaVaryingWhileLoop`** to execute all 23 varying-shape steps back-to-back with **0 per-step host D2D copies and 0 per-step `cuMemAllocAsync`/`cuMemFreeAsync` calls**, dropping total host/driver overhead across the entire model to `~0.2–0.3 ms`.
2. **Pre-`While` Encoder Prefix CUDA Graph Capture (`builder.go`, `exec_cudagraph.go`, `exec_while_graph.go`, `executable.go`)**:
   - Extended `analyzeCUDAGraphEligibility` with `buildPrefixCompiledFunc`: when a top-level function's full-graph capture is blocked by a trailing control-flow op (`While`/`If`/`Call`/`Sort`/`NonZero`/`FusedTopK`) after `>= 16` live GPU ops, builds a lightweight `cf.prefixCF` view over `nodes[:splitStep]` with GPU frontier outputs plus host-evaluated `prefixHostOutIDs` (`hostOnly` dims crossing `splitStep`).
   - Refactored `execWithCUDAGraphInContext` into shared `execCompiledFuncWithCUDAGraphInContext` supporting both full graphs and prefix graphs (sharing the lane's single VRAM arena and `cachedWeights`).
   - Neutral on `PP-FormulaNet_plus-M` (where 174 heavy cuDNN convs already saturated the GPU queue, though cutting CPU enqueue from `1.8 ms → 0.2 ms`), and a massive **`-35% to -37%` bonus win on `slanet-plus`** (`batch1_488`: `2.654 → 2.412 ms` vs previous PR #12; `batch2_488`: `4.765 → 4.397 ms`; `batch16_488`: `28.784 → 26.967 ms`).
3. **`FuseDecomposedSDPA` Pass, LICM Cross-Attention Preservation & Single-Pass Vectorized Decode SDPA (`internal/passes/{fuse_sdpa,passes}.go`, `while_opt.go`, `const_hoist.go`, `ops_{dot,fused}.go`, `exec_fused.go`, `kernels/gomlx/fused.cu`, `internal/ptx/gen_fused.ptx`)**:
   - Added priority-79 `FuseDecomposedSDPA` pass matching 3D (`[BH, S, D]`) and 4D (`[B, H, S, D]`) decomposed attention `DotGeneral(FusedSoftmax(DotGeneral(Q, K_or_Kt) [* or / scale]), V)` across all 4 float dtypes, absorbing scalar pre-scale `Mul` on `Q` (even behind zero-copy `Reshape`/`DynamicReshape`/`Transpose` chains) and eliminating `Transpose(K^T)`, `Mul`, `DotGeneral`, and `FusedSoftmax` in favor of `OpTypeFusedScaledDotProductAttention`.
   - Taught `hoistWhileBodyInvariants` (`while_opt.go`) not to prematurely hoist a single-consumer last-two-axis `Transpose(K)` feeding `DotGeneral → FusedSoftmax → DotGeneral`, allowing `FuseDecomposedSDPA` to fuse all 6 cross-attention blocks as well (collapsing all 12 decoder attention blocks = 60 kernels/step into 12 SDPA launches and eliminating 6 encoder transposes).
   - Extended `execFusedSDPAInContext` to accept 3D `[BH, S, D]` inputs directly (zero `DynamicReshape` overhead).
   - Added single-pass direct-out vectorized FlashDecoding kernels (`fused_sdpa_decode_gqa_vec{16,32}_{f32,f16,bf16}`, `DirectOut=true` specialization of `sdpa_splitkv_gqa_vec_impl`) using 128-bit `float4`/`uint4` loads, register-resident Q/O, zero inner-loop barriers, zero scratch workspace, and zero stage-2 reduce kernel for `kvLen < 256` or `totalRows > 64` (keeping 2-stage Split-KV for long-KV `kvLen >= 256, totalRows <= 64`).
   - Also optimized fallback `sdpa_impl` (`fused_sdpa_{f32,f64,f16,bf16}`) to replace 14 shared-memory tree-reduction barriers with warp-shuffle reductions (4–5 barriers/tile total), bound the Q·K loop to `tile_len`, and parallelize V accumulation across all 4 warps when `head_dim <= 32`.

#### Attempted & Discarded Ideas

- **Raising `exec_cudnn.go`'s `im2col` fallback threshold for zero-transpose `OHWI` convs (`8 / 12 / 32 MiB`)**: Running `PP-FormulaNet_plus-M` with `cuda:nocudnn` was `0.47 ms` faster at `batch=2` (`14.86 ms` vs `15.33 ms`) because `batch=2`'s `im2col` buffers (`32–64 MiB`) still fit inside RTX 5090's 96 MB L2 cache, but lost **`3.9 ms`** at `batch=8` (`27.23 ms` vs `23.30 ms`). Testing `8 / 12 / 32 MiB` thresholds yielded `< 0.05 ms` change while risking L2/VRAM regressions on smaller-L2 GPUs (e.g., 2080Ti/3090); discarded.
- **Using scalar `fused_sdpa_f32` instead of vectorized Split-KV/Decode for `kvLen = 144`**: Raising the Split-KV threshold from `64 → 256` without a vectorized single-pass kernel regressed `[1, 16, 1, 32] × [1, 16, 144, 32]` from `5.63 µs` to `17.81 µs` (`3.2×` slower), motivating the direct-out `fused_sdpa_decode_gqa_vec*` specialization above.

#### Results (`PP-FormulaNet_plus-M.onnx`, RTX 5090, warmed-up median latency, `i64_exact=72` parity)

| Case (Mode) | Baseline (`6fb638c`) | + Varying `While` Graph | + In-Arena Varying `While` + Prefix Graph | **+ `FuseDecomposedSDPA` + Single-Pass Decode Vec** | Total Speedup | ORT 1.32.0 CUDA | **`cuda` vs ORT CUDA** |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `batch1_384` (static) | `18.904 ms` | `13.939 ms` | `11.800 ms` | **`11.299 ms`** *(min `11.272 ms`)* | **`1.67×`** | `21.496 ms` | **`1.90×` faster** |
| `batch2_384` (static) | `21.955 ms` | `17.803 ms` | `15.663 ms` | **`15.335 ms`** *(min `15.307 ms`)* | **`1.43×`** | `30.464 ms` | **`1.99×` faster** |
| `batch8_384` (static) | `29.478 ms` | `25.836 ms` | `23.708 ms` | **`23.137 ms`** *(min `23.082 ms`)* | **`1.27×`** | `40.523 ms` | **`1.75×` faster** |
| `batch1_384` (dynamic) | `20.058 ms` | `14.168 ms` | `11.938 ms` | **`11.542 ms`** *(min `11.495 ms`)* | **`1.74×`** | `21.496 ms` | **`1.86×` faster** |
| `batch2_384` (dynamic) | `23.473 ms` | `18.163 ms` | `15.882 ms` | **`15.508 ms`** *(min `15.480 ms`)* | **`1.51×`** | `30.464 ms` | **`1.96×` faster** |
| `batch8_384` (dynamic) | `30.787 ms` | `26.259 ms` | `24.068 ms` | **`23.527 ms`** *(min `23.517 ms`)* | **`1.31×`** | `40.523 ms` | **`1.72×` faster** |

Bonus impact on `slanet-plus.onnx` (RTX 5090, warmed-up median latency, via Pre-`While` Encoder Prefix CUDA Graph Capture):
- `batch1_488`: `2.654 ms → 2.412 ms` (**`1.60×` faster** than ORT `3.849 ms`)
- `batch2_488`: `4.765 ms → 4.397 ms` (**`1.68×` faster** than ORT `7.397 ms`)
- `batch16_488`: `28.784 ms → 26.967 ms` (**`2.09×` faster** than ORT `56.394 ms`)

---

### Follow-Up 29: `QuantFP4` (OCP MXFP4 / NVIDIA NVFP4 E2M1) Support & High-Bandwidth `M=1` GEMV Kernels (`muse-glimmer-1.5`, 2026-12-22)

#### Motivation & Design

Supporting `muse-glimmer-1.5` (NVFP4 `group_size=16` 4-bit floating-point E2M1 weights) and general OCP MXFP4 (`group_size=32`) models requires both full functional coverage across `QuantizedGather`, `FusedQuantizedDense`, and `FusedQuantizedDenseVJP`, and high-bandwidth decode/prefill kernels without constant-cache stalls.

#### What Was Implemented

1. **Branchless Zero-Memory Register FP4 E2M1 Decoder (`fp4_e2m1_to_f32_2x` in `kernels/gomlx/quant.cu`)**:
   - Standard `__constant__ float kFP4E2M1LUT[16]` lookups serialize across a warp whenever the 32 lanes access different indices in constant memory.
   - `fp4_e2m1_to_f32_2x(nib)` packs all 8 doubled magnitudes `2 * fp4(0..7) = {0, 1, 2, 3, 4, 6, 8, 12}` into a single 32-bit immediate (`0xC8643210U`), extracts the 4-bit magnitude via a single shift+mask, converts via `__uint2float_rn`, and ORs the sign bit `(nib & 8U) << 28` — zero memory loads and zero warp divergence. The factor of `0.5f` is folded once per block into the block scale (`ws * 0.5f`).
2. **High-Bandwidth `M=1` FP4 GEMV Kernels (`quant_fp4_m1[_row4]_{f16,bf16,f32}` in `kernels/gomlx/quant.cu`, `exec_quant.go`)**:
   - 2 lanes per 16-element sub-block: each lane loads 4 packed bytes (8 FP4 nibbles) and 8 L1-cached `x` elements (`uint4` / `2×float4`), decoding via `fp4_e2m1_to_f32_2x` and accumulating in FP32 with `fmaf(dot, ws * 0.5f, acc)`.
   - Uses 1 warp/row (`quant_fp4_m1_*`) for wide outputs (`N > 4096`) and 4 warps/row (`quant_fp4_m1_row4_*`) for `N <= 4096 && K >= 1024` to maximize SM occupancy.
   - Generalized beyond NVFP4 `group_size=16` with zero inner-loop branches (`ws_row_off + (blk >> ws_blk_shift)`) to cover **NVFP4 (`group_size=16`)**, **OCP MXFP4 (`group_size=32`)**, arbitrary power-of-2 block sizes `>= 16`, per-row (`WSRowBlk=1, WSColBlk>=K`), and per-tensor (`WSRowBlk>=N, WSColBlk>=K`) across `Float16`, `BFloat16`, and `Float32` inputs/outputs/scales, plus optional bias and all activations.
3. **Large-`M` Vectorized Dequant + `cuBLASLt` Tensor Core GEMM & Multi-Stream Prefetch (`exec_quant_dequant_gemm.go`, `ops_quant.go`)**:
   - Added `QSCHEME_FP4` to `quant_dequant_4bit_vec_to_float` (using `fp4_e2m1_to_f32_2x` + in-kernel `col_scale` folding), `quantDequantPrefetcher` (double-buffered multi-stream CUDA Graph weight dequantization on `forkStreams[0]` for `M >= 8`), and `FuseDenseBiasAct` (`colScale` / `residual` / `bias` / activation fusion).
   - Fixed `is4Bit` detection in `execLinearNF4DequantGemmInContext` (`logicalWDType == Uint4 || Int4`) so unpacked `Uint8`/`Int8` `QuantFP4` and `QuantNF4` weights at `M >= 8` fall back accurately to `quant_dequant_linear_nf4_to_float` instead of reading packed nibbles.
4. **Full Op Coverage (`kernels/gomlx/quant.cu`, `quant_fp4_test.go`, `quant_dequant_gemm_test.go`, `dense_bias_act_test.go`)**:
   - Wired `QSCHEME_FP4` into `quant_gather_linear_nf4`, `quant_dense_linear_nf4_float`, `quant_dequant_linear_nf4_to_float`, and `quant_dense_vjp_linear_nf4`.
   - Verified across `compute/support/backendtest` (`QuantizedGather`, `FusedQuantizedDense`, `FusedQuantizedDenseVJP`) and new CUDA-specific tests (`TestQuantFP4M1`, `TestQuantFP4UnpackedUint8LargeM`, `TestQuantFP4PrefetchMultiLayerCUDAGraph`, `TestLinearNF4LargeMDequantGemm`, `TestFuseQuantizedDenseColScaleAndResidual`).

---

### Follow-Up 30: `Muse-Glimmer-1.5-30B-GGUF` (`Q4_K`) Prefill & Decode Parity with `llama.cpp` (2026-12-22)

#### 1. Workload, Hardware & Baseline Profiling

Benchmark workload on **NVIDIA GeForce RTX 5090** (`sm_120`, 31.4 GiB VRAM, 170 SMs, CUDA 13.5, `~1,650 GB/s` cold DRAM ceiling): `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`: 52 layers, `hidden=6656`, `ffn=19968`, `heads=32`, `kv_heads=2`, `head_dim=128`, `vocab=202048`, `Float32` activations, 39 sliding-window interleaved-RoPE layers + 13 global NoPE layers, Gemma-style sandwich norms, attention output gate `attn_out * sigmoid(gate)`), benchmarked via `go-huggingface/benchmarks/generate` against saved Ollama (`llama.cpp`, `muse-glimmer-1.5:30b-nodraft`, no DFlash2 draft) on both `swebench` and `dolly` (`-prompt_tokens=1024 -gen_tokens=128`, iterating at `-n=11` and verifying at `-n=50`).

At baseline, GoMLX `"cuda"` lagged Ollama significantly on both prefill and decode:
- `dolly -n=11`: Prefill **`2,759 tok/s`** (`1.10s`) vs Ollama `3,690 tok/s` (`788ms`); Decode **`65.00 tok/s`** vs Ollama `92.25 tok/s`; Wall `13.4s` vs `9.5s`.
- `swebench -n=11`: Prefill **`2,506 tok/s`**; Decode **`64.51 tok/s`** vs Ollama `89.54 tok/s`.

Profiling (`GOMLX_OP_PROFILE=1`, `GOMLX_CUDA_GRAPH_DEBUG=1`, and cold-DRAM microbenchmarks added to `quant_mmq_test.go`) uncovered nine compounding bottlenecks:
1. **CUDA Graph capture blocked by arena overestimation (`graph_arena.go`):** `estimateGraphArenaBytes` estimated full FP32/BF16 dequantization buffers (`[N, K]`, e.g., `202048 × 6656 × 4 = 5.0 GiB` for `lm_head`) even for `M=1` quantized decode, triggering OOM and forcing eager dispatch of all ~1,200 decode ops/token.
2. **Slow scalar `FusedLayerNorm` at `hidden=6656` (`exec_fused.go`, `kernels/gomlx/fused.cu`):** Vectorized register-cached `fused_layernorm_block_*` capped at `nVecs <= 1024` (`normSize <= 4096` in F32), dropping all 209 hidden-size `RMSNorm(6656)` ops (`nVecs=1664`) onto the scalar 256-thread fallback (`128 B` local-memory stack frame on dynamic `reg[4][8]` indexing as well).
3. **Unbounded/untiled 1024-token BSHD SDPA (`exec_fused.go`, `kernels/gomlx/fused.cu`):** Batched-GEMM SDPA computed all `kvLen=2048` keys even when `Causal=true` (`effTotalKV = min(KV, S)`), fell back to slow FlashAttention whenever `scoresBytes > 64 MiB` (e.g., `S=1024, H=32` = `128 MiB`), and warp softmax only register-cached `kvLen <= 512`, causing 1024-token SDPA to take `173.8 ms`.
4. **Unvectorized AoS `Q4_K` M=1 MMVQ & unfused gated MLP (`kernels/gomlx/quant.cu`, `exec_quant.go`, `exec_multidense.go`):** Reading `BlockQ8_1` (40 B AoS) + 1-row/warp `Q4_K` + separate `FusedGatedDense` + `fused_glu_act` saturated far below DRAM bandwidth, and 2-rows/warp under-populated moderate-`N` projections (`N=6656..8704`) on 170 SMs.
5. **Per-32-element FP32 rescaling in `Q4_K`/`Q5_K` INT8 Tensor Core MMQ (`kernels/gomlx/quant_mmq.cu`):** Standard `Q8_1` MMQ converted INT32 accumulators to FP32 and rescaled every 32 elements, and `128×128` tiles padded `M=288` by 25%.
6. **203 redundant scalar GPU ops/token & unfused interleaved-RoPE / NoPE layers (`internal/passes/`):** 52 sliding-window layers emitted duplicate `Rem`/`Min`/`Add`/`BroadcastInDim` index expressions, and `FuseAttentionQKVPrep` only matched split-half RoPE (missing interleaved RoPE and global NoPE layers).
7. **104 back-to-back sandwich-norm pairs (`PostNorm + ResidualAdd + NextPreNorm`) & 157 standalone `quant_x_to_q8_1_soa_m1` launches/token:** Gemma/Muse-Glimmer sandwich norms ran as two separate RMSNorm kernels with an intermediate global read/write, and every `RMSNorm` / `FusedActMul` feeding a `Q4_K` M=1 GEMV launched a separate `quant_x_to_q8_1_soa_m1` kernel.

#### 2. Implemented Optimizations (Generalized Across DTypes & Models)

1. **Accurate `M`- & Scheme-Aware Arena Estimation (`graph_arena.go`, `exec_cudagraph.go`):**
   - Updated `estimateGraphArenaBytes` for `FusedQuantizedDense`, `FusedGatedDense`, and `FusedMultiDense` to estimate actual `Q8_1`/`Q8_K`/SoA activation scratch instead of `[N, K]` dequantized weights when using MMVQ/MMQ paths. Decode CUDA Graph capture now succeeds cleanly (`highWater=0 MiB`).
2. **Zero-Stack-Frame Wide Vectorized `FusedLayerNorm` (`kernels/gomlx/fused.cu`, `exec_fused.go`):**
   - Expanded `fused_layernorm_block_*` from `nVecs <= 1024` to `nVecs <= 4096` (F32, `normSize <= 16,384`, `__launch_bounds__(1024, 1)`) and `nVecs <= 2048` (F16/BF16, `normSize <= 16,384`, `__launch_bounds__(512, 1)`), and replaced dynamic `n_reg` indexing on `reg[4][8]` with compile-time unrolled `r=0..3` over `float reg[4][VEC]` — dropping stack frame from `128 B → 0 B` (0 spills).
3. **Causal-Bounded & Query-Tiled Batched-GEMM SDPA (`exec_fused.go`, `kernels/gomlx/fused.cu`):**
   - Clamped `effTotalKV = min(kvLen, seqLen)` when `Causal=true` and `mask == nil`; tiled BSHD queries into `<= 32 MiB` score chunks; raised `fused_softmax_warp_*` register cache to `kvLen <= 1024`. Cut 1024-token SDPA **`9.6×`** (`173.8 ms → 18.07 ms`).
4. **128-Bit Global SoA `Q4_K` M=1 MMVQ, Fused Gated MMVQ & Adaptive 1-Row/2-Row Dispatch (`kernels/gomlx/quant.cu`, `exec_quant.go`, `exec_multidense.go`):**
   - Added `quant_x_to_q8_1_soa_m1` and 128-bit SoA kernels (`quant_mmvq_m1_soa_{q4_k,1row_q4_k,gated_q4_k,multi_q4_k,multi_1row_q4_k}`) using 7× `LDG.128` (`uint4` header + `uint4` `qs` + `uint4` `x_qs` + `float4` `x_ds`) per superblock and branchless scale extraction, plus fused single-kernel `quant_mmvq_m1_gated_*` across all 5 M=1 GGML formats (`Q4_K`/`Q6_K`/`Q8_0`/`Q4_0`/`Q4_1`).
   - Adaptive dispatch uses 1-row/warp (`quant_mmvq_m1_soa_[multi_]1row_q4_k`) for moderate `N <= 64*SMs && K <= 8192` (eliminating tail waves on `qkvg_multi`: `1,340 → 1,388 GB/s`) and 2-rows/warp for wide/deep projections (`lm_head`: **`1,650 GB/s`**, `ffn_gated`: **`1,595 GB/s`**, `ffn_down`: **`1,512 GB/s`**).
5. **`Q8_K` Superblock-Accumulating INT8 Tensor Core MMQ for `Q4_K` & `Q5_K` (`kernels/gomlx/quant_mmq.cu`, `exec_quant.go`):**
   - Added SoA `Q8_K` activation quantization (`quant_x_to_q8_k_soa`: 1 `float d` + 8 `int16` `bsums` per 256 elements) and `quant_mmq_{q4_k,q5_k}_q8k_{med,small,tiny}` (`64×128`, `64×64`, `16×64` tiles + Split-K). Accumulates 8 consecutive `k=32` `m16n8k32` MMAs in INT32 (`IMAD` by 6-bit integer scale `sc`), folds into FP32 + hardware `__dp2a_lo`/`__dp2a_hi` 8-subblock min term **once per 256 elements** (cutting `I2F`/`FMUL` 4× and `FFMA` 8×), and overlaps both `X` (`cp.async`) and `W` (`LDG.E.128` register prefetch) with MMA.
   - `BenchmarkGGMLQ4KPrefill` (RTX 5090): `M1024_gate_up` `282 → 293 TFLOPS`, `M1024_down` `209 → 266 TFLOPS` (`+28%`), `M1024_qkvg` `227 → 270 TFLOPS`, `M1024_o` `192 → 266 TFLOPS` (`+38%`), `M288_gate_up` `201 → 245 TFLOPS`, `M288_down` `131 → 191 TFLOPS` (`+46%`), `M288_qkvg` `130 → 253 TFLOPS` (`+95%`).
6. **`ScalarCSE` Pass & Interleaved RoPE / NoPE `FuseAttentionQKVPrep` (`internal/passes/{cse_scalar,fuse_qkv_prep}.go`, `exec_rope.go`, `kernels/gomlx/fused.cu`):**
   - Added priority-105 `ScalarCSE` deduplicating pure scalar constants, arithmetic, and `BroadcastInDim` ops (eliminating **203 redundant scalar GPU ops/token** in `Muse-Glimmer`).
   - Extended `FuseAttentionQKVPrep` with `QKVPrepFlagInterleaved` (`interleaved=true`) and NoPE (`CosID=-1`) fusion across `F32`/`F16`/`BF16`, fusing all **52/52** layers (39 interleaved RoPE + 13 NoPE, absorbing all 104 Q/K RMSNorms and 104 KV-cache `DynamicUpdateSlice`s into 52 kernels).
7. **Sandwich-Norm Fusion (`internal/passes/fuse_layernorm_residual.go`, `kernels/gomlx/fused.cu`, `exec_fused.go`, `executable.go`, `const_hoist.go`, `graph_arena.go`):**
   - Added `LayerNormResidualPostNorm` and `LayerNormResidualPostNormWriteSum` (`fused_layernorm_sandwich_{f32,f16,bf16}`, 0-stack-frame), collapsing all **104/104** `PostNorm + ResidualAdd + NextPreNorm` pairs into single register-resident kernels; also cleared `addNode.Inputs = nil` when `LayerNormResidualPreWriteSum` skips an `Add` node to prevent ghost `useCount == 2`.
8. **Fused Producer → SoA `Q8_1` Epilogue (`builder.go`, `kernels/gomlx/fused.cu`, `exec_fused.go`, `exec_quant.go`, `exec_multidense.go`, `executable.go`):**
   - Added `planLayerNormQ8Fusion` and sub-warp shuffle `ln_store_q8_soa_vec` emitting 16-byte aligned SoA `Q8_1` directly from `fused_layernorm_{block,sandwich}_q8_{f32,f16,bf16}` and `fused_act_mul_vec_q8_{f32,f16,bf16}` with zero extra SMEM/barriers/global reads, eliminating **157** standalone `quant_x_to_q8_1_soa_m1` launches/token (`105` LayerNorm/SandwichNorm + `52` `FusedActMul`).

#### 3. Attempted & Discarded Experiments

1. **BF16 dequant + cuBLAS (`QuantizedMatmul=false`) vs INT8 MMQ for `Q4_K` prefill:** INT8 MMQ beat BF16 dequant+cuBLAS on every shape (`282 vs 188 TFLOPS` on `M1024_gate_up`, `201 vs 124 TFLOPS` on `M288_gate_up`). Discarded.
2. **`cp.async` raw `Q4_K` SMEM buffer + `ni_pair` outer MMA loop in `128×128` MMQ:** Regressed `282 → 260 TFLOPS` because `ni_pair` outer doubled `LDSM`/`LDS` traffic for `A`/`sA_meta` and extra SMEM round-trips hurt LSU throughput. Reverted in favor of `Q8_K` register-prefetched `64×128` MMQ (`293 TFLOPS`).
3. **Direct L1-cached float-X `Q4_K` M=1 (`quant_mmvq_m1_direct_q4_k_*` with `0x6400` FP16 nibble unpack):** Regressed `qkvg_multi` (`1,326 → 1,164 GB/s`) and `ffn_gated` (`1,601 → 1,565 GB/s`) due to 4× higher activation L1 traffic (`float4` vs `int8`) and higher ALU instruction count vs hardware `__dp4a`. Reverted.
4. **In-CTA dynamic-SMEM `x → SoA Q8_1` quantization (`quant_mmvq_m1_smem_*_q4_k`):** Regressed sharply to `410–867 GB/s` (2–3× slower) because 832–4,992 CTAs redundantly quantized `x` and dynamic SMEM hurt occupancy + caused bank conflicts. Removed.
5. **Single-pass SDPA decode (`fused_sdpa_decode_gqa_vec32_f32`) & 1-wave Split-KV (`numSMs/totalGroups`) for GQA 32:2 `kv=2048`:** Single-pass launched only 8 CTAs on 170 SMs (`462 → 1,721 µs` at `eff=300`, `556 → 5,281 µs` at `eff=1024`); 1-wave Split-KV regressed `eff=1024` (`556 → 619 µs`). Kept `numSMs*2`.
6. **Fused `FusedGatedDense → SoA Q8_1` (`quant_mmvq_m1_soa_gated_q8_q4_k`, `block=256`, 32 outputs/CTA):** Regressed end-to-end decode (`dolly`: `91.72 → 90.65 tok/s`, `swebench`: `90.89 → 89.74 tok/s`, `+98 µs/tok`) because `half_dim=19968` produced `624` heavy CTAs (`624 = 3×170 + 114` = 18% partial tail wave on 170 SMs) plus an extra `__syncthreads()`, outweighing the `~2 µs` saved by dropping `quant_x_to_q8_1_soa_m1`. Reverted.

#### 4. Progression (`-n=11`, 10 warm examples, RTX 5090) & Final `-n=50` Results vs Ollama (`llama.cpp`)

**Step-by-Step Progression (`-n=11`, 10 warm examples):**

| Stage | `swebench` Prefill | `swebench` Decode | `dolly` Prefill | `dolly` Decode | `dolly` Wall |
|---|---:|---:|---:|---:|---:|
| Baseline | `2,506 tok/s` | `64.51 tok/s` | `2,759 tok/s` (`1.10s`) | `65.00 tok/s` | `13.4s` |
| + Arena Fix + Wide LN + Causal/Tiled SDPA | `3,990 tok/s` | `78.40 tok/s` | `3,122 tok/s` (`931ms`) | `79.01 tok/s` | `11.1s` |
| + `uint4` 2-Row `Q4_K` MMVQ + Fused Gated | `3,999 tok/s` | `85.12 tok/s` | `3,132 tok/s` (`928ms`) | `85.94 tok/s` | `10.3s` |
| + `Q8_K` Superblock INT8 TC MMQ (`Q4_K`/`Q5_K`) | `4,514 tok/s` | `85.17 tok/s` | `3,886 tok/s` (`748ms`) | `85.95 tok/s` | `10.0s` |
| + `ScalarCSE` + Interleaved/NoPE QKVPrep + SoA MMVQ | `4,522 tok/s` | `88.13 tok/s` | `3,893 tok/s` (`746ms`) | `89.03 tok/s` | `9.7s` |
| + Sandwich-Norm Fusion | `4,532 tok/s` | `90.07 tok/s` | `3,911 tok/s` (`743ms`) | `91.05 tok/s` | `9.5s` |
| **+ 0-Stack LN + Producer→Q8_1 + 1-Row SoA MMVQ** | **`4,560 tok/s`** | **`90.88 tok/s`** | **`3,921 tok/s` (`741ms`)** | **`91.76 tok/s`** | **`9.4s`** |
| Ollama (`llama.cpp` saved, no draft) | `4,696 tok/s`* | `89.54 tok/s` | `3,690 tok/s` (`788ms`) | `92.25 tok/s` | `9.5s` |

*\*Note: saved `swebench` Ollama reference ran with `-prompt_tokens=8192` (longer prompts, avg `1,919` tok/ex at `-n=11` and `1,058` tok/ex at `-n=50`) vs our `-prompt_tokens=1024` (avg `940` / `707` tok/ex).*

**Final Full Benchmark (`-n=50`, 49 warm examples, RTX 5090):**

| Dataset (`-n=50`) | Backend | Prompt / Gen Tokens | Prefill | Decode | Total Wall | Token Match | JIT Compile / MaxRSS |
|---|---|---:|---:|---:|---:|---:|---:|
| **`swebench`** | **GoMLX (`cuda`)** | `34,645 / 6,212` | `4,444.41 tok/s` (`7.8s`) | **`91.20 tok/s` (`1m7s`)** | **`1m15s`** | `93.63%` (`5936/6340`) | `44.8ms` / `1.7 GiB` |
| `swebench` | Ollama (`llama.cpp`) | `51,824* / 6,212` | `4,863.31 tok/s`* (`10.7s`) | `90.45 tok/s` (`1m8s`) | `1m19s` | ref | — |
| **`dolly`** | **GoMLX (`cuda`)** | `12,594 / 4,409` | `3,635.83 tok/s` (`3.5s`) | **`91.78 tok/s` (`47.5s`)** | **`51.0s`** | `98.33%` (`4360/4434`) | `46.8ms` / `1.7 GiB` |
| `dolly` | Ollama (`llama.cpp`) | `12,724 / 4,409` | `3,782.22 tok/s` (`3.4s`) | `92.17 tok/s` (`47.8s`) | `51.4s` | ref | — |

*(Verified with new CUDA unit tests in `decode_prefill_opt_test.go` covering wide 6656 & sandwich `FusedLayerNorm`, producer→`Q8_1` fusion across `LayerNorm`/`SandwichNorm`/`FusedActMul`, `Q8_K` MMQ for `Q4_K` & `Q5_K`, `ScalarCSE`, interleaved-RoPE & NoPE `FuseAttentionQKVPrep`, causal-bounded & query-tiled BSHD SDPA, and `Q4_K` M=1 1-row/2-row SoA + tight `estimateGraphArenaBytes` under `CGO_ENABLED=0`, `-race`, and `GOWORK=off`.)*

---

### Follow-Up 31: Tensor-Core FlashAttention-2 Prefill (`compute_80` `ModuleSDPAFA2`, 2026-12-22, RTX 5090 @ 400W)

#### 1. Motivation & Design (`kernels/gomlx/sdpa_fa2.cu`, `internal/ptx/{registry.go,gen_sdpa_fa2.ptx}`, `scripts/build_kernels.sh`, `exec_fused.go`, `sdpa_fa2_test.go`)

Profiling warm 1024-token prefill on `Muse-Glimmer-1.5-30B-GGUF` (`Q4_K`, RTX 5090 capped at 400W) showed `FusedScaledDotProductAttention` taking **`18.39 ms` (6.9% of 1024-tok prefill, `354 µs/layer`)** because Batched-GEMM SDPA transposed `Q`/`K`/`V`/`O` between `BSHD` and `BHSD`, computed the full `S × KV` score matrix in TF32 cuBLAS (including masked upper-triangle and out-of-window positions on the 39 sliding-window Bool-mask layers), and wrote/read `128–256 MB/layer` of scores through DRAM.

Implemented a dedicated lazy-loaded `compute_80` PTX module (`ptx.ModuleSDPAFA2`, `gen_sdpa_fa2.ptx`, preserving full Turing `sm_75` compatibility):
- **Direct BSHD / BHSD / 3D-BHSD loads & stores** via `cp.async.cg.shared.global` (16 B) — zero layout transposes and zero score-matrix VRAM scratch.
- **Native Tensor Cores with 0-spill register-resident online softmax & O accumulation:**
  - `Float32` (`tf32=true`, `headDim <= 128`): exact TF32 `mma.sync.m16n8k8.tf32` (`sdpa_fa2_d{64,128}_f32`) with register-shuffled `P @ V` (zero `P` SMEM; `cuda:notf32` keeps exact FP32 cuBLAS).
  - `Float16` / `BFloat16` (`headDim <= 256`): native `mma.sync.m16n8k16.{f16,bf16}` (`sdpa_fa2_d{64,128,256}_{f16,bf16}`), packing `P` directly into `A` operand registers with zero shuffles and zero `P` SMEM.
  - Bank-conflict-free XOR-swizzled static SMEM (`<= 48 KiB`, 0 bytes padding, 0 bytes stack frame / 0 spills across all 8 kernels).
- **Exact causal skip + 128-bit vectorized Bool-mask tile classification (`fa2_bool_mask_tile_classify`):**
  - For `MaskMode == 1` (sliding window / padded KV cache), 128 threads scan each `BR × BC` Bool mask block via `uint4` (1 `LDG.128`/thread for `64×32`): all-`false` tiles skip K/V loads + both MMAs + softmax (`0` work), and all-`true` interior tiles skip per-element mask loads in softmax (`F32_Win512` dropped **`265.7 → 189.9 µs/layer`**, `BF16_Win512` dropped **`205.3 → 125.4 µs/layer`**).
- Supports MHA/GQA/MQA, `Causal`, Bool & additive masks, attention bias, `QuerySeqLen`/`KeyValueSeqLen`, odd/non-multiple `S`/`KV`/`D`, and NaN-free all-masked rows.

#### 2. Results (RTX 5090 @ 400W)

**Microbenchmark (`BenchmarkSDPAFA2Prefill`, GQA 32:2, `D=128`, BSHD):**

| Case | Latency / Layer | 52-Layer Total |
|---|---:|---:|
| `F32_Batched_notf32_S1024_KV2048_Win512` | `1,430 µs` | `74.35 ms` |
| `F32_Batched_tf32_S1024_KV2048` (end-to-end profile before) | `354 µs` | `18.39 ms` |
| **`F32_FA2_S1024_KV2048_Win512`** | **`189.9 µs`** | **`9.88 ms`** |
| **`F32_FA2_S1024_KV2048_Causal`** | **`192.6 µs`** | **`10.01 ms`** |
| **`BF16_FA2_S1024_KV2048_Causal`** | **`113.2 µs`** | **`5.88 ms`** |
| **`BF16_FA2_S1024_KV2048_Win512`** | **`125.4 µs`** | **`6.52 ms`** |
| **`F16_FA2_S1024_KV2048_Causal`** | **`113.6 µs`** | **`5.91 ms`** |
| **`F32_FA2_S2048_KV2048_Causal`** | **`595.5 µs`** | **`30.96 ms`** |
| **`BF16_FA2_S2048_KV2048_Causal`** | **`344.5 µs`** | **`17.91 ms`** |

**End-to-End `Muse-Glimmer-1.5-30B-GGUF` (`Q4_K`, `-n=11`, 10 warm examples, RTX 5090 @ 400W):**

| Dataset (`-n=11`, 400W) | Before (Batched-GEMM) | **After (FlashAttention-2)** | Gain | Ollama (400W ref) | GoMLX vs Ollama |
|---|---:|---:|---:|---:|---:|
| `dolly` Prefill | `3,376.25 tok/s` (`860.7ms`) | **`3,448.59 tok/s` (`842.7ms`)** | **`+2.1%`** | `3,100.41 tok/s` (`937.3ms`) | **`+11.2%` faster** |
| `dolly` Decode | `91.40 tok/s` | **`91.78 tok/s`** | `+0.4%` | `88.22 tok/s` | **`+4.0%` faster** |
| `swebench` Prefill (`-prompt_tokens=1024`) | `3,671.38 tok/s` | **`3,785.51 tok/s`** | **`+3.1%`** | `3,775.59 tok/s`* | **`+0.3%` faster** |
| `swebench` Decode | `90.52 tok/s` | **`90.58 tok/s`** | — | `85.02 tok/s` | **`+6.5%` faster** |

*(1024-token `FusedScaledDotProductAttention` GPU time across 52 layers dropped from `18.39 ms → ~9.0 ms` warm and `69.89 ms → ~9.0 ms` cold. Verified with `TestSDPAFA2PrefillComprehensive` + full Pure-Go / `-race` / `GOWORK=off` suites.)*

---

### Follow-Up 32: Optional Donated-Weight Tensor-Core Repacking (`Q4_K`, `Q5_K`, `Q8_0`, `Q4_0`, `compute_80` `ModuleQuantRepack`, 2026-12-22, RTX 5090 @ 400W)

#### 1. Motivation & Design (`kernels/gomlx/quant_repack.cu`, `internal/ptx/{registry.go,gen_quant_repack.ptx}`, `scripts/build_kernels.sh`, `buffer.go`, `shared_const.go`, `builder.go`, `exec_quant_repack.go`, `exec_multidense.go`, `exec_quant.go`, `quant_repack_test.go`)

After Follow-Up 31 (FlashAttention-2), ~90% (`~230 ms` of `~256 ms`) of 1024-token prefill on `Muse-Glimmer-1.5-30B-GGUF` (`Q4_K`) was spent in INT8 Tensor Core MMQ (`~236–243 TFLOPS`), where native GGML row-major weights incur three structural overheads:
1. Non-power-of-2 row strides (`144 B` for `Q4_K`, `176 B` for `Q5_K`, `34 B` for `Q8_0`, `18 B` for `Q4_0`) require scattered per-row loads and nibble/bit unpacking into expanded 8-bit `smem_B` (`16 KiB` for `BN=128`), blocking `128×128` tiles within default 48 KiB SMEM.
2. Inner MMA loops execute `ldmatrix.x2` on expanded `smem_B` and decode packed 12-byte scales on the fly.
3. Non-repacked weights (`Parameter`, `ConstantFromBuffer(..., donate=false)`, Turing `sm_75`, tied embeddings) must continue working seamlessly without mutation.

Implemented an optional, zero-extra-VRAM, dual-friendly **16×256 macro-tile Tensor-Core repacked layout** in lazy-loaded `compute_80` module `ptx.ModuleQuantRepack` (`gen_quant_repack.ptx`) covering **`Q4_K`, `Q5_K`, `Q8_0`, and `Q4_0`** across **`Float32`, `Float16`, and `BFloat16`** activations/outputs:
- **Exact Same Byte Footprint (0 Extra Net VRAM):** Each `16 rows × 256 K` macro-tile occupies the exact same bytes as native GGML (`2,304 B` `Q4_K`, `2,816 B` `Q5_K`, `4,352 B` `Q8_0`, `2,304 B` `Q4_0`) with a uniform 256-byte metadata header (`dm[16]` + pre-decoded `sc_words[3][16]` for `Q4_K`/`Q5_K`, `d[8][16]` for `Q8_0`/`Q4_0`) followed by quants pre-interleaved in exact `mma.sync.m16n8k32` `B`-operand lane order.
- **Handles Both Repacked & Non-Repacked Weights Cleanly:**
  - `sharedConstData.donated` tracks ownership (`Constant(...)` and `ConstantFromBuffer(buf, true)` set `donated=true`; `ConstantFromBuffer(buf, false)` and `Parameter` weights stay `repackNone` and execute existing native kernels untouched).
  - For donated standalone `FusedQuantizedDense` constants (not referenced by `QuantizedGather`, `FusedQuantizedDenseVJP`, or `QuantizedMatmul=false` in the graph), `prepareRepackedGGMLWeightsLocked` repacks `sc.buf` in-place via `quant_repack_ggml_{q4_k,q5_k,q8_0,q4_0}` and frees the old native buffer immediately (O(1) no-op when shared across subsequent graphs such as prefill + decode).
  - For donated sibling `FusedGatedDense` (`gate+up`) and `FusedMultiDense` (`Q+K+V+gate`), `getOrBuildRepackedMergedGGMLWeightLocked` repacks directly into the merged VRAM buffer.
  - Lossless inverse `quant_unpack_ggml_{q4_k,q5_k,q8_0,q4_0}` kernels provide an airtight defensive fallback if a previously repacked `SharedConstant` is ever read by `QuantizedGather`, `QuantizedMatmul=false`, or `FusedQuantizedDenseVJP` in a separate graph.
- **Architecture Iteration (Zero-`smem_B` vs. `cp.async`-Pipelined Compact `smem_B` + `128×128` `xl` Tile):**
  - *Initial attempt (discarded):* Direct global `LDG.64` per MMA step with zero `smem_B` improved `Q5_K`/`Q8_0`/`Q4_0` (`+4.5%` to `+16%`), but regressed `Q4_K` (`241.8 → 202.2 TFLOPS`, `-16%`) due to unhidden L2/DRAM load-to-use latency and `WARPS_M×` redundant weight reads across warps.
  - *Final design (kept):* Double-buffered hardware `cp.async.cg.16` directly from contiguous 512-byte repacked chunks into compact compressed `smem_B_q4` (half the SMEM of expanded int8 `smem_B`, ZERO register unpacking on load, ZERO `STS`, ZERO `ldmatrix` on `B`, 0-bank-conflict `LDS.64`/`LDS.128` reads) + double-buffered `smem_B_hdr` (`dm` + pre-decoded `sc_words`). Because compressed `smem_B` halves SMEM usage, **`128×128` (`xl`, 16 warps, 4× X & 4× W reuse)** fits comfortably in `30.7–38.9 KiB` static SMEM across all 4 formats! Added a padding-waste guard (`M >= 512 || M%128 == 0 || M%128 > 64`) so medium prompts like `M=288` select `64×128` (`med`, jumping `M288_gate_up` from `230.6 → 266.4 TFLOPS`).
- **Dual-Friendly `M=1` Decode MMVQ + Producer→`Q8_1` Fusion:** `quant_mmvq_m1_repacked[_gated|_multi]_{q4_k,q5_k,q8_0,q4_0}` (4 warps/CTA per 16-row macro-tile, 0 spills, 256–512 B SMEM) reads the exact same repacked layout and shares the SoA `Q8_1` activation buffer, extending `planLayerNormQ8Fusion` to all 4 repacked formats including `ffn_down` and `attn_o`.

#### 2. Results (RTX 5090 @ 400W)

**Prefill Microbenchmark (`BenchmarkGGMLRepackedPrefill`, Native vs. Repacked):**

| Shape & Format | Native MMQ | **Repacked MMQ** | Gain |
|---|---:|---:|---:|
| `Q4_K` `M1024_gate_up` (`39936×6656`) | `242.9 TFLOPS` (`2.24 ms`) | **`320.5 TFLOPS` (`1.70 ms`)** | **`+31.9%`** |
| `Q4_K` `M1024_down` (`6656×19968`) | `235.8 TFLOPS` (`1.15 ms`) | **`281.8 TFLOPS` (`0.97 ms`)** | **`+19.5%`** |
| `Q4_K` `M1024_qkvg` (`8704×6656`) | `240.9 TFLOPS` (`0.49 ms`) | **`272.5 TFLOPS` (`0.44 ms`)** | **`+13.1%`** |
| `Q4_K` `M1024_o` (`6656×4096`) | `240.0 TFLOPS` (`0.23 ms`) | **`263.2 TFLOPS` (`0.21 ms`)** | **`+9.7%`** |
| `Q4_K` `M288_gate_up` (`39936×6656`) | `214.7 TFLOPS` (`0.71 ms`) | **`266.4 TFLOPS` (`0.57 ms`)** | **`+24.1%`** |
| `Q4_K` `M288_down` (`6656×19968`) | `166.7 TFLOPS` (`0.46 ms`) | **`204.4 TFLOPS` (`0.37 ms`)** | **`+22.6%`** |
| `Q5_K` `M1024_gate_up` (`18432×4096`) | `195.1 TFLOPS` (`0.79 ms`) | **`264.0 TFLOPS` (`0.59 ms`)** | **`+35.3%`** |
| `Q8_0` `M1024_gate_up` (`18432×4096`) | `186.6 TFLOPS` (`0.83 ms`) | **`266.4 TFLOPS` (`0.58 ms`)** | **`+42.8%`** |
| `Q4_0` `M1024_gate_up` (`18432×4096`) | `203.5 TFLOPS` (`0.76 ms`) | **`250.4 TFLOPS` (`0.62 ms`)** | **`+23.0%`** |

**Cold-DRAM `M=1` Decode Microbenchmark (`BenchmarkGGMLRepackedM1ColdDRAM`, Native vs. Repacked):**

| Shape & Format | Native M=1 | **Repacked M=1** | Delta |
|---|---:|---:|---:|
| `Q4_K` `qkvg_multi` (`8704×6656`) | `1,278 GB/s` (`25.5 µs`) | **`1,282 GB/s` (`25.4 µs`)** | `+0.3%` |
| `Q4_K` `attn_o` (`6656×4096`) | `1,181 GB/s` (`13.0 µs`) | **`1,190 GB/s` (`12.9 µs`)** | `+0.8%` |
| `Q4_K` `ffn_gated` (`19968×6656`) | `1,589 GB/s` (`94.1 µs`) | `1,564 GB/s` (`95.6 µs`) | `-1.5%` |
| `Q4_K` `ffn_down` (`6656×19968`) | `1,502 GB/s` (`49.8 µs`) | **`1,515 GB/s` (`49.4 µs`)** | `+0.9%` |
| `Q4_K` `lm_head` (`202048×6656`) | `1,653 GB/s` (`457.6 µs`) | `1,652 GB/s` (`458.0 µs`) | `-0.1%` |
| `Q5_K` `ffn_down` (`6656×19968`) | `256.5 GB/s` (`356.2 µs`) | **`1,451 GB/s` (`63.0 µs`)** | **`5.66×`** |
| `Q8_0` `ffn_down` (`6656×19968`) | `1,438 GB/s` (`98.2 µs`) | **`1,560 GB/s` (`90.5 µs`)** | **`+8.5%`** |
| `Q4_0` `ffn_down` (`6656×19968`) | `1,462 GB/s` (`51.1 µs`) | **`1,470 GB/s` (`50.9 µs`)** | `+0.5%` |

**End-to-End `Muse-Glimmer-1.5-30B-GGUF` (`Q4_K`, `-n=11`, 10 warm examples, RTX 5090 @ 400W):**

| Dataset (`-n=11`, 400W) | Before (FA2) | **After (FA2 + Repacking)** | Step Gain | Ollama (400W ref) | GoMLX vs Ollama |
|---|---:|---:|---:|---:|---:|
| `dolly` Prefill | `3,448.59 tok/s` (`842.7ms`) | **`4,277.43 tok/s` (`679.4ms`)** | **`+24.0%`** | `3,100.41 tok/s` (`937.3ms`) | **`+38.0%` faster** |
| `dolly` Decode | `91.78 tok/s` | **`91.83 tok/s`** | `+0.1%` | `88.22 tok/s` | **`+4.1%` faster** |
| `dolly` Wall | `9.5s` | **`9.3s`** | `-2.1%` | `10.1s` | **`8.6%` faster** |
| `swebench` Prefill (`-prompt_tokens=1024`) | `3,785.51 tok/s` | **`4,922.10 tok/s`** | **`+30.0%`** | `3,775.59 tok/s`* | **`+30.4%` faster** |
| `swebench` Decode | `90.58 tok/s` | **`90.86 tok/s`** | `+0.3%` | `85.02 tok/s` | **`+6.9%` faster** |

*(JIT compile time stayed ~61–62 ms including GPU repacking of all 52 layers, MaxRSS 1.7 GiB, 0 extra VRAM, 98.55% dolly teacher-forced token match. Verified with `TestGGMLRepackUnpackRoundTrip` + `TestGGMLRepackedAndNonRepackedAllFormats` across all 4 formats, all 3 float dtypes, donated/non-donated/Parameter weights, cross-graph SharedConstant + QuantizedGather safety, and full Pure-Go / `-race` / `GOWORK=off` suites.)*

---

### Follow-Up 33: Dynamic-Shape `FuseAttentionQKVPrep` (2026-12-22, RTX 5090 @ 400W)

#### 1. Motivation & Design (`internal/passes/fuse_qkv_prep.go`, `executable.go`, `exec_rope.go`, `decode_prefill_opt_test.go`)

`FuseAttentionQKVPrep` previously skipped all dynamic-shape nodes (`node.Shape.IsDynamic()`), so dynamic-sequence-length prefill graphs (`[B, ?, H, D]`) launched separate Q/K `FusedLayerNorm`s (`104`), `FusedRoPE`s (`78`), and KV-cache `DynamicUpdateSlice`s (`104`) across 52 layers even though `execFusedQKVPrepInContext` and `fused_qkv_prep_{f32,f16,bf16}` already read concrete dimensions from runtime buffers.

- Extended `FuseAttentionQKVPrep` (`internal/passes/fuse_qkv_prep.go`) across `dusValidPos`, `peelViews`, `ropeGroups`, and the NoPE second pass to support dynamic batch `B` and dynamic sequence length `S` (plus dynamic KV cache capacity) while keeping `H`, `D`, and `rotaryHalfDim` static, and added `OpTypeDynamicReshape` peeling alongside `OpTypeReshape` / `OpTypeTranspose`.
- Updated `executable.go` (`fusedQKVPrep` dispatch) to resolve concrete runtime `qOutShape`, `kOutShape`, and `vOutShape` from `qInBuf`/`kInBuf` and `kCacheOrig`/`vCacheOrig`, and added a runtime `seqLen <= kvCap` guard in `exec_rope.go`.
- Added `TestFuseAttentionQKVPrepDynamicShapes` covering `Float32`/`Float16`/`BFloat16`, split-half/interleaved RoPE & NoPE, `BSHD`/`BHSD`, and multi-length (`S=5`, `S=13`) execution on the same compiled dynamic executable.

#### 2. Results (RTX 5090 @ 400W)

Profiling `Muse-Glimmer-1.5-30B-GGUF` dynamic prefill (`GOMLX_OP_PROFILE=1`) confirmed all **52/52** attention layers fused into `FusedQKVPrep`:
- `FusedLayerNorm`: `210 → 106` (`-104` launches)
- `FusedRoPE`: `78 → 0` (`-78` launches)
- `DynamicUpdateSlice`: `104 → 52` fused `FusedQKVPrep` ops (**`0.65 ms` total / `12.5 µs/layer`** vs `~5.8 ms` unfused — **`234` fewer launches per prefill**).

**End-to-End `Muse-Glimmer-1.5-30B-GGUF` (`Q4_K`, `-n=11`, 10 warm examples, RTX 5090 @ 400W):**

| Dataset (`-n=11`, 400W) | Step 2 (FA2 + Repacking) | **Step 3 (+ Dynamic QKVPrep)** | Step Gain | Ollama (400W ref) | GoMLX vs Ollama |
|---|---:|---:|---:|---:|---:|
| `dolly` Prefill | `4,277.43 tok/s` (`679.4ms`) | **`4,300.69 tok/s` (`675.7ms`)** | **`+0.54%`** | `3,100.41 tok/s` (`937.3ms`) | **`+38.7%` faster** |
| `dolly` Decode | `91.83 tok/s` | `91.76 tok/s` | `-0.1%` | `88.22 tok/s` | **`+4.0%` faster** |
| `swebench` Prefill (`-prompt_tokens=1024`) | `4,922.10 tok/s` | **`4,938.68 tok/s`** | **`+0.34%`** | `3,775.59 tok/s`* | **`+30.8%` faster** |
| `swebench` Decode | `90.86 tok/s` | `90.79 tok/s` | `-0.1%` | `85.02 tok/s` | **`+6.8%` faster** |

*(Dolly teacher-forced match: `99.28%` (822/828). Verified with `TestFuseAttentionQKVPrepDynamicShapes` + full Pure-Go / `-race` / `GOWORK=off` suites.)*

---

### Follow-Up 34: Single-Kernel Fused Prefill `FusedGatedDense` (`Q4_K`, `Q5_K`, `Q8_0`, `Q4_0`, 2026-12-22, RTX 5090 @ 400W)

#### 1. Motivation & Design (`kernels/gomlx/quant_repack.cu`, `internal/ptx/gen_quant_repack.ptx`, `exec_quant_repack.go`, `exec_multidense.go`, `quant_repack_test.go`)

During prefill (`M >= 2`), `FusedGatedDense` (`act(X @ W_gate^T) * (X @ W_up^T)`) previously allocated an `[M, 2*halfDim]` intermediate `mergedBuf` (`80 MB/layer` BF16 at `M=1024, halfDim=19968`), ran `X @ [W_gate; W_up]^T` reading `X` twice (once for gate tiles, once for up tiles) and writing `80 MB`, then launched `fused_glu_act_*` reading `80 MB` and writing `outBuf` (`~160 MB/layer` extra DRAM traffic + BF16 truncation of intermediate logits + 52 extra kernel launches).

Extended `quant_repack.cu` with templated `<IsGated=true>` single-kernel gated prefill Tensor-Core MMQ kernels (`quant_mmq_repacked_gated_{q4_k,q5_k,q8_0,q4_0}_{xl,med,small,tiny}`) covering all 4 repacked GGML formats, all 3 float dtypes (`Float32`, `Float16`, `BFloat16`), and all pointwise activations (`SiLU`, `GELU`, `GELUApproximate`, `ReLU`, etc.):
- **Zero Extra Registers, Zero Extra SMEM, 2× Less `X` Traffic:** Each CTA computes `BN_OUT = BN / 2` output columns (`64` cols for `xl`/`med`, `32` cols for `small`/`tiny`): the first `WARPS_N/2` warps compute `gate` (`w_gate` tiles `0..HALF_TILES-1`) and the second `WARPS_N/2` warps compute `up` (`w_up` tiles `HALF_TILES..BN_TILES-1`) for the exact same output columns while sharing the same `smem_A` (`X`) tile.
- **Full-FP32 SMEM-Staged GLU Epilogue (`r_store_gated_epilogue`):** Aliases `smem_A` (`BM * 32` floats = `BM * 16` gate + `BM * 16` up) in 16-column strips, computes `act(gate) * up` in full FP32 precision straight from the MMQ accumulators (eliminating BF16 `mergedBuf` quantization error!), and writes directly to `out[M, halfDim]` (zero `mergedBuf` allocation, zero `fused_glu_act` launch).
- Dispatched automatically from `execFusedGatedDenseInContext` (`exec_multidense.go`) when `mergedW.storage.repackFmt != repackNone && M >= 2 && halfDim%16 == 0`; non-repacked (`donate=false` / `Parameter`) weights keep using the existing 2-kernel path cleanly.

#### 2. Results (RTX 5090 @ 400W)

**Gated Prefill Microbenchmark (`BenchmarkGGMLRepackedGatedPrefill`, Native 2-Kernel vs. Repacked Single-Kernel Fused):**

| Shape & Format | Native 2-Kernel (`MMQ + glu_act`) | **Repacked Single-Kernel Fused** | Gain |
|---|---:|---:|---:|
| `Q4_K` `M1024` (`19968×6656`) | `235.6 TFLOPS` (`2.31 ms`) | **`340.0 TFLOPS` (`1.60 ms`)** | **`+44.3%`** (`+11.9%` vs Step 2 repacked 2-kernel) |
| `Q4_K` `M288` (`19968×6656`) | `203.5 TFLOPS` (`0.75 ms`) | **`278.2 TFLOPS` (`0.55 ms`)** | **`+36.7%`** |
| `Q5_K` `M1024` (`9216×4096`) | `193.7 TFLOPS` (`0.80 ms`) | **`280.4 TFLOPS` (`0.55 ms`)** | **`+44.8%`** |
| `Q8_0` `M1024` (`9216×4096`) | `182.5 TFLOPS` (`0.85 ms`) | **`267.3 TFLOPS` (`0.58 ms`)** | **`+46.5%`** |
| `Q4_0` `M1024` (`9216×4096`) | `199.0 TFLOPS` (`0.78 ms`) | **`256.9 TFLOPS` (`0.60 ms`)** | **`+29.1%`** |

**End-to-End 4-Step Progression on `Muse-Glimmer-1.5-30B-GGUF` (`Q4_K`, `-n=11`, RTX 5090 @ 400W):**

| Stage (`-n=11`, 400W) | `dolly` Prefill | `dolly` Decode | `swebench` Prefill (`-prompt_tokens=1024`) | `swebench` Decode |
|---|---:|---:|---:|---:|
| Follow-Up 30 baseline (400W) | `3,376.25 tok/s` (`860.7ms`) | `91.40 tok/s` | `3,671.38 tok/s` | `90.52 tok/s` |
| + Step 1 (FA2 Prefill) | `3,448.59 tok/s` (`+2.1%`) | `91.78 tok/s` | `3,785.51 tok/s` (`+3.1%`) | `90.58 tok/s` |
| + Step 2 (Donated-Weight Repacking) | `4,277.43 tok/s` (`+24.0%`) | `91.83 tok/s` | `4,922.10 tok/s` (`+30.0%`) | `90.86 tok/s` |
| + Step 3 (Dynamic `FuseAttentionQKVPrep`) | `4,300.69 tok/s` (`+0.5%`) | `91.76 tok/s` | `4,938.68 tok/s` (`+0.3%`) | `90.79 tok/s` |
| **+ Step 4 (Fused Gated Prefill MMQ)** | **`4,466.24 tok/s` (`+3.85%`, `+32.3%` total)** | **`91.93 tok/s`** | **`5,181.15 tok/s` (`+4.91%`, `+41.1%` total)** | **`90.87 tok/s`** |
| Ollama (`llama.cpp`, 400W ref) | `3,100.41 tok/s` (`937.3ms`) | `88.22 tok/s` | `3,775.59 tok/s`* | `85.02 tok/s` |

*(Dolly `-n=11` teacher-forced match jumped to **`99.52%`** (`824/828`, `8/11` exact matches) due to full-FP32 `SiLU(gate)*up`.)*

**Final Authoritative `-n=50` Verification (49 warm examples, RTX 5090 @ 400W):**

| Dataset (`-n=50`, 400W) | Metric | **GoMLX (`cuda`)** | Ollama (`llama.cpp`, no draft) | GoMLX vs Ollama |
|---|---|---:|---:|---:|
| **`dolly`** (`-prompt_tokens=1024`, `-gen_tokens=128`) | **Prefill** | **`4,238.62 tok/s` (`3.0s`)** | `3,216.43 tok/s` (`4.0s`) | **`+31.8%` faster** |
| **`dolly`** (`4,409` gen tok) | **Decode** | **`92.02 tok/s` (`47.4s`)** | `87.97 tok/s` (`50.1s`) | **`+4.6%` faster** |
| **`dolly`** (`98.76%` match, `27/50` exact) | **Total Wall** | **`50.4s`** | `54.3s` | **`7.7%` faster** |
| **`swebench`** (`-prompt_tokens=1024`, `-gen_tokens=128`) | **Prefill** | **`4,930.52 tok/s` (`7.0s`, avg 707 tok)** | `3,961.85 tok/s` (`13.1s`, avg 1,058 tok) | **`+24.5%` faster** |
| **`swebench`** (`6,212` gen tok, `93.77%` match) | **Decode** | **`91.08 tok/s` (`1m7s`)** | `85.86 tok/s` (`1m12s`) | **`+6.1%` faster** |

*(JIT compile: `64–67 ms`, MaxRSS: `1.7 GiB`, 0 extra net VRAM. Verified with `TestGGMLRepackedGatedPrefill` across `Q4_K`/`Q5_K`/`Q8_0`/`Q4_0`, `F32`/`F16`/`BF16`, `tiny`/`small`/`med`/`xl`, `SiLU`/`GELU`/`GELUApprox`/`ReLU`, and full Pure-Go / `-race` / `GOWORK=off` suites.)*

---

### Follow-Up 35: 16-Warp Repacked `M=1` MMVQ & Lockstep Gated Execution (`Q4_K`, `Q5_K`, `Q8_0`, `Q4_0`, 2026-12-22, RTX 5090 @ 400W)

#### 1. Motivation, Discarded Experiments & Final Design (`kernels/gomlx/quant_repack.cu`, `internal/ptx/gen_quant_repack.ptx`, `exec_quant_repack.go`, `quant_repack_test.go`)

Steady-state decode profiling (`GOMLX_OP_PROFILE=1`) showed that repacked `M=1` GEMVs (`14.91 GB/tok`) used 4 warps (`128` threads, 80 registers) per 16-row macro-tile (`gridDim.x = N/16`) and called `mmvq_repacked_*_tile` twice sequentially for `FusedGatedDense` (`gate` then `up`). On 170-SM RTX 5090, moderate-`N` shapes (`attn_o` `416` CTAs = `9.8` warps/SM, `qkvg_multi` `544` CTAs = `12.8` warps/SM, `ffn_down` `416` CTAs = `9.8` warps/SM) suffered SM warp underutilization and repacked `ffn_gated` (`1,561 GB/s`) trailed native SoA `quant_mmvq_m1_soa_gated_q4_k` (`1,589 GB/s`).

**Discarded Experiments (Documented):**
1. *Single-kernel deterministic Split-K (`gridDim.y > 1`) with `__threadfence()` + L2 arrival counters:* Regressed every split shape (`attn_o` `1,191 → 1,155 GB/s`, `ffn_down` `1,521 → 1,476 GB/s`, `Q5_K` `1,448 → 1,398 GB/s`) because `membar.gl` (`__threadfence()`) stalled warps waiting for global stores to drain before atomic handoff.
2. *Chunk-parallel warp decomposition (`c = wid & 3`, 4 warps sharing 1 superblock):* Regressed severely (`lm_head` `1,651 → 1,430 GB/s`, `ffn_gated` `1,568 → 1,387 GB/s`, `ffn_down` `1,521 → 1,227 GB/s`) due to 4× redundant header (`dm`, `sc`) loads/decodes and `f16_to_f32` conversions per superblock.

**Winning Design:**
- Kept the 1-header-decode-per-superblock structure (`mmvq_repacked_{q4k_q5k,q80_q40}_tile`), upgraded `x_ds` loads to 128-bit `float4` (`LDG.128`), and compiled all variants with zero spills at 64 registers (`__launch_bounds__(128, 8)`, `(256, 4)`, `(512, 2)` — 32 warps/SM occupancy with 2 resident CTAs/SM for barrier overlap).
- Added 8-warp (`256`-thread, `_w8`) and 16-warp (`512`-thread, `_w16`) superblock-parallel variants for standalone (`quant_mmvq_m1_repacked[_w8|_w16]_*`) and multi-output (`quant_mmvq_m1_repacked_multi[_w8|_w16]_*`), dispatched adaptively by `numSB = K >> 8` (`>= 16 → _w16`, `>= 8 → _w8`, else 4-warp) so every warp processes `>= 1` superblock while issuing up to 16 concurrent superblock `LDG.128` streams per macro-tile.
- Replaced sequential `gate`-then-`up` calls in `mmvq_m1_repacked_gated_impl` with **lockstep half-CTA execution** (`2+2` / `4+4` / `8+8` warps: first half streams `gate`, second half streams `up` over the same superblocks in lockstep, sharing L1-hot `x_qs`/`x_ds` at 64 registers with 0 spills and 0 extra SMEM), dispatched by `numSB` (`>= 8 → _w16`, `>= 4 → _w8`, else 4-warp).
- Added `TestGGMLRepackedM1WarpVariants` exercising `_w4`/`_w8`/`_w16` standalone, gated, and multi kernels across `Q4_K`/`Q5_K`/`Q8_0`/`Q4_0`, `Float32`/`Float16`/`BFloat16`, and non-power-of-2 superblock counts (`K=1024/2048/4608`).

#### 2. Results (RTX 5090 @ 400W)

**Cold-DRAM `M=1` Decode Microbenchmark (`BenchmarkGGMLRepackedM1ColdDRAM`):**

| Shape & Format | Native SoA | Old Repacked (4-warp) | **New Repacked (16-warp / 8+8 Lockstep)** | Gain vs Old Repacked |
|---|---:|---:|---:|---:|
| `Q4_K` `qkvg_multi 8704×6656` | `1,278 GB/s` (`25.50µs`) | `1,282 GB/s` (`25.42µs`) | **`1,306 GB/s` (`24.96µs`)** | **`+24 GB/s` (`-0.46µs/layer`)** |
| `Q4_K` `attn_o 6656×4096` | `1,181 GB/s` (`12.98µs`) | `1,191 GB/s` (`12.88µs`) | **`1,218 GB/s` (`12.59µs`)** | **`+27 GB/s` (`-0.29µs/layer`)** |
| `Q4_K` `ffn_gated 19968×6656×2` | `1,589 GB/s` (`94.11µs`) | `1,561 GB/s` (`95.78µs`) | **`1,588 GB/s` (`94.14µs`)** | **`+27 GB/s` (`-1.64µs/layer`)** |
| `Q4_K` `ffn_down 6656×19968` | `1,500 GB/s` (`49.84µs`) | `1,521 GB/s` (`49.15µs`) | **`1,522 GB/s` (`49.13µs`)** | `+1 GB/s` (`+22 GB/s` vs Native) |
| `Q4_K` `lm_head 202048×6656` | `1,654 GB/s` (`457.4µs`) | `1,648 GB/s` (`458.9µs`) | **`1,657 GB/s` (`456.6µs`)** | **`+9 GB/s`** (`+3 GB/s` vs Native) |
| `Q5_K` `ffn_down 6656×19968` | `257.3 GB/s` (`355.1µs`) | `1,448 GB/s` (`63.12µs`) | **`1,509 GB/s` (`60.54µs`)** | **`+61 GB/s` (`+4.2%`, 5.9× Native)** |
| `Q8_0` `ffn_down 6656×19968` | `1,436 GB/s` (`98.37µs`) | `1,561 GB/s` (`90.48µs`) | **`1,570 GB/s` (`89.94µs`)** | **`+9 GB/s`** (`+134 GB/s` vs Native) |
| `Q4_0` `ffn_down 6656×19968` | `1,461 GB/s` (`51.18µs`) | `1,470 GB/s` (`50.87µs`) | **`1,525 GB/s` (`49.02µs`)** | **`+55 GB/s` (`+3.7%`)** |

**End-to-End `Muse-Glimmer-1.5-30B-GGUF` (`Q4_K`, `-n=11`, 10 warm examples, RTX 5090 @ 400W):**

| Dataset (`-n=11`, 400W) | Before (Follow-Up 34) | **After (Follow-Up 35)** | Step Gain | Ollama (400W ref) | GoMLX vs Ollama |
|---|---:|---:|---:|---:|---:|
| `dolly` Decode | `91.93 tok/s` (`8.6s`) | **`92.99 tok/s` (`8.5s`)** | **`+1.15%`** | `88.22 tok/s` (`9.1s`) | **`+5.4%` faster** |
| `dolly` Prefill | `4,466.24 tok/s` (`650.7ms`) | **`4,468.70 tok/s` (`650.3ms`)** | `+0.1%` | `3,100.41 tok/s` (`937.3ms`) | **`+44.1%` faster** |
| `dolly` Wall | `9.3s` | **`9.2s`** | `-1.1%` | `10.1s` | **`9.8%` faster** |
| `swebench` Decode | `90.87 tok/s` (`14.0s`) | **`91.80 tok/s` (`13.8s`)** | **`+1.02%`** | `85.02 tok/s` (`15.1s`) | **`+8.0%` faster** |
| `swebench` Prefill (`-prompt_tokens=1024`) | `5,181.15 tok/s` | `5,146.56 tok/s` | `-0.7%` (noise) | `3,775.59 tok/s`* | **`+36.3%` faster** |

*(Dolly teacher-forced match: `99.40%` (`823/828`). Verified across Pure-Go `CGO_ENABLED=0`, `-race`, and `GOWORK=off` suites.)*

---

### Follow-Up 36: Faster GQA Decode SDPA — 128-Bit Bool-Mask Skipping, 1-Barrier Parallel Epilogue, 64-Reg 4-CTA/SM Residency & 128-Split `float4` Reduction (2026-12-22, RTX 5090 @ 400W)

#### 1. Motivation, Discarded Experiments & Final Design (`kernels/gomlx/fused.cu`, `internal/ptx/gen_fused.ptx`, `exec_fused.go`, `sdpa_decode_test.go`)

Steady-state decode profiling (`GOMLX_OP_PROFILE=1`) showed 52 layers of `FusedScaledDotProductAttention` (`B=1, H=32, KVH=2, D=128, F32`, static `kvLen=1152` Bool mask) taking `10.78–12.60 µs/layer` (`560–655 µs/tok`), limited by: (1) 4 sequential `__syncthreads()` barriers in the `SubLanes == 32` (`F32, D=128`) epilogue (`WOUT_HEADS = 1`), (2) byte-by-byte Bool-mask scanning + per-token mask checks inside the inner KV loop, (3) `numSplits` capped at `32` (leaving `58%` of RTX 5090's 170 SMs idle on `Act320` where only 9/32 splits are non-empty), (4) `69` registers limiting SM residency to 3 CTAs/SM instead of 4, and (5) scalar Stage-2 reduction scanning all splits linearly.

**Discarded Experiments (Documented):**
1. *Q-head-parallel CTA (`16` warps = `16` Q-heads sharing 16-token KV SMEM tiles, `1` warp along `kv_len`) & Single-kernel deterministic arrival-counter reduction (`__threadfence()` + `atomicAdd`):*
   - Moving warps from KV-token parallelism (`8` warps along `kv_len`) to Q-head parallelism cut KV-token parallelism 8× and increased serial token latency (`10.78 → 13.59 µs/layer` at 32 splits; `71.3 µs/layer` single-pass).
   - Single-kernel `__threadfence()` + L2 `atomicAdd` was slower than 2-stage CUDA Graph launch (`14.08 vs 13.59 µs/layer` on `Act320`, `16.06 vs 15.20 µs/layer` on `Act1024`).
2. *Register-heavy `GTile = 8` (`8` Q-heads/CTA along `kv_len`, `95–128` registers):* Halved CTA count and reduced occupancy to 2 CTAs/SM, trailing `GTile = 4` across all 8 benchmarks (`9.94 vs 9.26 µs/layer` on `Act320`, `19.86 vs 16.68 µs/layer` on `KV4096`).

**Winning Design:**
- **Zero-Stack-Frame 1-Barrier Parallel Multi-Head Epilogue (`kernels/gomlx/fused.cu`):** Raised `WOUT_HEADS` to `4` for `MAX_D <= 128` (`16 KiB` SMEM) and `2` for `MAX_D == 256` with `#pragma unroll` over compile-time `GTile` (0-byte stack frame, 0 spills), reducing all 4 Q-heads in parallel after **1 single `__syncthreads()`** instead of 4 sequential barriers.
- **64-Register 4-CTA/SM Residency:** Compiled `fused_sdpa_{splitkv,decode}_gqa_vec{16,32}_f32` with `__launch_bounds__(256, 4)` (`64` registers, 0 spills), increasing SM residency from 3 → **4 CTAs/SM** (`680` CTAs in a single wave on RTX 5090), while keeping `(256, 2)` (0 spills) for `F16`/`BF16`.
- **128-Bit `uint4` Bool-Mask Pre-Scan (`any_valid` + `all_valid`):** Scans 16 mask bytes per `LDG.128`, exiting empty splits immediately AND bypassing per-token `mask_raw` loads in the inner KV loop for all-true interior splits (`split_all_valid == true`), with 16-aligned `chunk` rounding and dead-tail-split trimming in `exec_fused.go` (targeting `4 * numSMs` CTAs, up to `128` splits).
- **128-Split 4-Warp `float4` Compacted Stage-2 Reduction (`sdpa_splitkv_reduce_impl`):** Extended `fused_sdpa_splitkv_reduce_{f32,f16,bf16}` to up to `128` splits (`4` splits/lane in warp 0, `51` regs, 0 spills), compacting active non-zero splits via `__ballot_sync` + `__popc` and reducing them across all 4 warps with 128-bit `float4` loads.
- Added `TestSDPADecodeGQAComprehensive` (11 subtests covering `F32`/`F16`/`BF16`, `BSHD`/`BHSD`, GQA `1:1`/`3:1`/`4:1`/`8:1`/`16:1`, odd `D`/`kvLen`, Bool prefix/window/all-false masks, causal, `KeyValueSeqLen`, and CUDA Graph capture/replay) and `BenchmarkSDPADecodeGQA`.

#### 2. Results (RTX 5090 @ 400W)

**Decode SDPA Microbenchmark (`BenchmarkSDPADecodeGQA`, Multi-Layer CUDA Graph):**

| Benchmark Case | Baseline | **New (Follow-Up 36)** | Speedup |
|---|---:|---:|---:|
| `Muse_F32_BSHD_GQA16_D128_KV1152_Act320` (52L) | `10.78 µs` (`560.5µs`) | **`7.985 µs` (`415.2µs`)** | **`-26.0%`** (`-145µs/tok`) |
| `Muse_F32_BSHD_GQA16_D128_KV1152_Act1024` (52L) | `12.60 µs` (`655.0µs`) | **`10.27 µs` (`534.2µs`)** | **`-18.5%`** (`-121µs/tok`) |
| `Muse_F32_BSHD_GQA16_D128_KV2048_Act512` (32L) | `13.37 µs` | **`9.045 µs`** | **`-32.4%`** |
| `Muse_F32_BSHD_GQA16_D128_KV4096_Act2048` (16L) | `21.09 µs` | **`13.42 µs`** | **`-36.4%`** |
| `GQA16_BF16_BSHD_D128_KV1152_Act320` (52L) | `10.26 µs` | **`9.499 µs`** | **`-7.4%`** |
| `GQA8_BF16_BSHD_D128_KV2048_Act1024` (32L) | `12.19 µs` | **`10.97 µs`** | **`-10.0%`** |
| `GQA8_F16_BHSD_D128_KV2048_Act1024` (32L) | `12.19 µs` | **`10.97 µs`** | **`-10.0%`** |
| `GQA4_F32_BSHD_D128_KV2048_Act1024` (16L) | `16.50 µs` | **`12.41 µs`** | **`-24.8%`** |

**End-to-End `Muse-Glimmer-1.5-30B-GGUF` (`Q4_K`, `-n=11`, RTX 5090 @ 400W):**

| Stage (`-n=11`, 400W) | `dolly` Prefill | `dolly` Decode | `dolly` Wall | `swebench` Decode |
|---|---:|---:|---:|---:|
| Follow-Up 34 (Prefill Steps 1–4) | `4,466.24 tok/s` | `91.93 tok/s` | `9.3s` | `90.87 tok/s` |
| + Decode Step 1 (16-Warp Repacked MMVQ) | `4,468.70 tok/s` | `92.99 tok/s` (`+1.15%`) | `9.2s` | `91.80 tok/s` (`+1.02%`) |
| **+ Decode Step 2 (GQA Decode SDPA)** | **`4,473.46 tok/s`** | **`93.47 tok/s` (`+0.52%`, `+1.68%` total)** | **`9.1s`** | **`92.46 tok/s` (`+0.72%`, `+1.75%` total)** |
| Ollama (`llama.cpp`, 400W ref) | `3,100.41 tok/s` | `88.22 tok/s` | `10.1s` | `85.02 tok/s` |

*(Dolly `-n=11` teacher-forced match: **`99.52%`**, `824/828`, `8/11` exact matches.)*

**Final Authoritative `-n=50` Verification (49 warm examples, RTX 5090 @ 400W):**

| Dataset (`-n=50`, 400W) | Metric | Follow-Up 34 | **Final (Follow-Up 36)** | Ollama (`llama.cpp`, no draft) | GoMLX vs Ollama |
|---|---|---:|---:|---:|---:|
| **`dolly`** (`-prompt_tokens=1024`, `-gen_tokens=128`) | **Prefill** | `4,238.62 tok/s` | **`4,230.29 tok/s` (`3.0s`)** | `3,216.43 tok/s` (`4.0s`) | **`+31.5%` faster** |
| **`dolly`** (`4,409` gen tok) | **Decode** | `92.02 tok/s` (`47.4s`) | **`93.58 tok/s` (`46.6s`, `+1.70%`)** | `87.97 tok/s` (`50.1s`) | **`+6.4%` faster** |
| **`dolly`** (`98.49%` match, `24/50` exact) | **Total Wall** | `50.4s` | **`49.6s`** | `54.3s` | **`9.5%` faster** |
| **`swebench`** (`-prompt_tokens=1024`, `-gen_tokens=128`) | **Prefill** | `4,930.52 tok/s` | **`4,902.73 tok/s` (`7.1s`)** | `3,961.85 tok/s` (`13.1s`) | **`+23.7%` faster** |
| **`swebench`** (`6,212` gen tok, `93.75%` match) | **Decode** | `91.08 tok/s` (`1m7s`) | **`92.48 tok/s` (`1m6s`, `+1.54%`)** | `85.86 tok/s` (`1m12s`) | **`+7.7%` faster** |

*(Verified with `TestSDPADecodeGQAComprehensive` + full `CGO_ENABLED=0`, `-race`, and `GOWORK=off` suites.)*

---

### Follow-Up 37 — High-Bandwidth `QuantFP4` (NVFP4 / MXFP4) `M=1` Decode & Zero-Copy Sibling Fusion (`quant_fp4_m1_vec16_*`, `FusedGatedDense`, `FusedMultiDense`)

**Goal:** Optimize `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (and general `QuantFP4` models) `M=1` decoding on RTX 5090 @ 400W, where baseline `FusedQuantizedDense` (417 ops = `13.07 ms/tok`, `84.8%` of decode) only achieved `~1,240 GB/s` (`65.97 tok/s` vs Ollama `70.11 tok/s`) due to 32-bit `LDG.32` weight loads, duplicate per-lane `LDG.16` scale loads, `I2F` nibble decoding, 1-row/warp `x` re-reads for `N > 4096`, and zero sibling fusion (`Q+K+V+Gate` unfused; `ffn_gate+ffn_up+SiLU` unfused).

#### 1. Investigation & Architecture
- **128-Bit `uint4` (`LDG.128`) + Warp-Shuffle FP4 LUT + 2-Rows-Per-Warp (`kernels/gomlx/quant.cu`, `exec_quant.go`):**
  - Added vectorized `K % 32 == 0` (`wPtr % 16 == 0`, `wScalePtr % 8 == 0`) FP4 `M=1` kernels (`quant_fp4_m1_vec16_r2_*`, `quant_fp4_m1_vec16_row4_*`, `quant_fp4_m1_gated[_row4]_*`, `quant_fp4_m1_multi_*`) across `BFloat16`, `Float16`, and `Float32`:
    - Each lane loads `uint4` (`16` bytes = `32` FP4 nibbles = two NVFP4 `group_size=16` blocks) per `LDG.128` (`512 B/warp/iter`).
    - Coalesced pair scale loads (`load_fp4_scale_pair`: `LDG.32` for `BF16`/`F16`, `LDG.64` for `F32`, templated outside the K-loop) eliminate duplicate scale loads across lanes and inner-loop dtype branches; `group_size >= 32` loads 1 scale per 32 elements, and per-row/per-tensor scales are hoisted completely outside the K-loop.
    - Replaced 8-instruction `I2F`-based `fp4_e2m1_to_f32_2x` in the inner loop with a 1-instruction warp-shuffle 16-entry register LUT (`__shfl_sync(0xFFFFFFFFU, lut, nib)`), using a branch-free full-warp main loop (`base + 32 <= num_blk32`) + safe masked tail so non-multiple-of-1024 `K` (e.g. `K = 6656`) stays deadlock-free.
    - Processing **2 rows per warp** (`fp4_dot_2rows_vec16_dispatch`) shares `x` in registers across both rows (2× fewer `x` loads/unpacks) and doubles memory-level parallelism with both `LDG.128` weight loads in flight.
  - **Measured Occupancy/Unroll Trade-offs (`BenchmarkQuantFP4M1ColdDRAM`):**
    - Tested `r1` (1 row/warp: `ffn_down 1,190 GB/s`, `attn_o 1,104 GB/s`) and `r2w2` (2 warps/2 rows: `1,362` / `1,157 GB/s`) — both lost to `r2` (`1,510` / `1,249 GB/s`) because `x`-reuse and contiguous K-streaming dominate.
    - For `quant_fp4_m1_multi`, resolving output/bias segment pointers only inside `if (lane == 0)` + `UNROLL = 1` with `__launch_bounds__(128, 8)` eliminated register spills (`0` stack, `0` spills, `64` regs -> 8 CTAs/SM) AND eliminated the `0.4` CTA/SM tail wave on `qkvg` (`8704/8 = 1,088` CTAs / `170` SMs = `6.4 <= 8`), jumping `qkvg` from `1,036` → **`1,236 GB/s`**.
    - Retained `UNROLL = 2` (`80` regs, `0` spills) on `vec16_r2` and `gated`, hitting `1,559 GB/s` on `ffn_gated`, `1,510 GB/s` on `ffn_down`, and `1,630 GB/s` on `lm_head` (~99% of RTX 5090 400W DRAM ceiling).
- **Zero-Copy `QuantFP4` Sibling Fusion (`internal/passes/{passes,fuse_sibling_dense}.go`, `ops_quant.go`, `exec_quant.go`, `exec_multidense.go`, `executable.go`, `exec_cudagraph.go`, `graph_arena.go`):**
  - Added `QuantizedDenseFP4Info` and extended `FuseSiblingDense` to fuse sibling packed 4-bit `QuantFP4` projections into zero-copy **`FusedGatedDense`** (`IsFP4: true`, keeping `[x, wGate, wsGate, wUp, wsUp]` in place -> 1 single `quant_fp4_m1_gated[_row4]_*` kernel computing `act(gate)*up` in registers, eliminating 52 `ffn_up` + 52 `Mul` launches) and zero-copy **`FusedMultiDense`** (`IsFP4: true`, fusing 2..4 siblings such as `Q+K+V+Gate` into 1 `quant_fp4_m1_multi_*` kernel, halving total decode GEMV ops from `417 → 209` with **0 extra VRAM** for both `Constant` and `Parameter` weights).
  - **Bug Fix (`internal/passes/fuse_dense_bias_act.go`):** Guarded step 2 (channel-scale `Mul` fusion) against clobbering `Mul` nodes already fused into `state.FusedActMul` or `state.FusedGatedDense` (previously, static `M=1` `[1, N]` gated MLPs not merged by `FuseSiblingDense` could be mistakenly rewritten as `colScale` `FusedQuantizedDense`, dropping the activation and bypassing `M=1` kernels).

#### 2. Results (RTX 5090 @ 400W)

**Cold-DRAM `M=1` Microbenchmark (`BenchmarkQuantFP4M1ColdDRAM`, CUDA Graph):**

| Shape (Cold DRAM, >200 MB/call) | Baseline | **New (Follow-Up 37)** | Speedup |
|---|---:|---:|---:|
| `NVFP4_bf16_qkvg_8704x6656` (4 sibs) | `910.4 GB/s` (`39.77 µs`) | **`1,236 GB/s` (`29.30 µs`)** | **`+35.8%`** |
| `NVFP4_bf16_attn_o_6656x4096` | `1,199 GB/s` (`14.21 µs`) | **`1,249 GB/s` (`13.64 µs`)** | **`+4.2%`** |
| `NVFP4_bf16_ffn_gated_19968x6656` (gated) | `~1,250 GB/s`* (`~133 µs`) | **`1,559 GB/s` (`106.6 µs`)** | **`~+24.7%`** |
| `NVFP4_bf16_ffn_down_6656x19968` | `1,252 GB/s` (`66.32 µs`) | **`1,510 GB/s` (`55.03 µs`)** | **`+20.6%`** |
| `NVFP4_bf16_lm_head_202048x6656` | `1,482 GB/s` (`567.3 µs`) | **`1,630 GB/s` (`515.6 µs`)** | **`+10.0%`** |
| `NVFP4_f16_ffn_down_6656x19968` | `1,443 GB/s` (`57.56 µs`) | **`1,507 GB/s` (`55.10 µs`)** | **`+4.4%`** |
| `NVFP4_f32_ffn_down_6656x19968` | `1,375 GB/s` (`72.50 µs`) | **`1,419 GB/s` (`70.22 µs`)** | **`+3.2%`** |
| `MXFP4_bf16_ffn_down_6656x19968` (`g=32`) | `1,259 GB/s` (`59.40 µs`) | **`1,418 GB/s` (`52.73 µs`)** | **`+12.6%`** |

*\*Baseline static `M=1` `ffn_gated` measured `393.2 GB/s` (`422.6 µs`) before fixing the `FuseDenseBiasAct` `FusedActMul` clobber bug.*

**End-to-End `Muse-Glimmer-1.5-30B-NVFP4` (`-n=10`, 9 warm examples, RTX 5090 @ 400W):**

| Dataset (`-n=10`, 400W) | Metric | Baseline (NVFP4) | **Step 1 (Follow-Up 37)** | Ollama (`llama.cpp`, 400W ref) | GoMLX vs Ollama |
|---|---|---:|---:|---:|---:|
| **`dolly`** (`-prompt_tokens=1024`) | **Decode** | `65.97 tok/s` (`11.0s`) | **`77.59 tok/s` (`9.4s`, `+17.6%`)** | `70.11 tok/s` (`10.4s`) | **`+10.7%` faster** |
| **`dolly`** (`98.82%` match, `5/10` exact) | **Prefill / Wall** | `2,345 tok/s` / `12.1s` | **`2,356 tok/s` / `10.5s`** | `322 tok/s` / `20.1s` | **`1.91×` wall** |
| **`swebench`** (`-prompt_tokens=1024`) | **Decode** | `64.98 tok/s` (`17.6s`) | **`75.75 tok/s` (`15.1s`, `+16.6%`)** | `61.20 tok/s` (`18.8s`) | **`+23.8%` faster** |
| **`swebench`** (`87.81%` match) | **Prefill / Wall** | `3,336 tok/s` / `20.1s` | **`3,358 tok/s` / `17.6s`** | `2,420 tok/s` / `27s` | **`1.53×` wall** |

*(Verified with `TestQuantFP4M1GatedAndMulti` (14 subtests) + full `CGO_ENABLED=0`, `-race`, and `GOWORK=off` suites; `MaxRSS = 1.7 GiB`, zero extra VRAM.)*

---

### Follow-Up 38 — Direct Tensor-Core `QuantFP4` (NVFP4 / MXFP4) Prefill (`compute_89` FP8 E4M3 & `compute_80` BF16/F16, Single-Kernel Fused Gated & Shared-X Multi-Dense)

**Goal:** Eliminate the `wDeq` (`2×–4×` weight expansion) VRAM allocation, DRAM write/read round-trip, and `gate`/`up` intermediate buffers in `QuantFP4` prefill (`M >= 2`) for `meta-models/Muse-Glimmer-1.5-30B-NVFP4` and general NVFP4/MXFP4 models, while beating `dequant + cuBLASLt` across both short/medium prompts (`dolly`, avg `M ≈ 166`) and long prompts (`swebench`, `M = 1024`).

*(Profiling `Muse-Glimmer-1.5-30B-NVFP4` prefill with `GOMLX_OP_PROFILE=1` also confirmed that Follow-Up 33's dynamic `FuseAttentionQKVPrep` already fuses all 52/52 attention layers in BF16 prefill — `FusedRoPE: 0`, `DynamicUpdateSlice: 52` in `0.38 ms` — leaving `~96%` of prefill GPU time inside `QuantFP4` projections.)*

#### 1. Discarded Experiments & Architecture (`kernels/gomlx/{quant_fp4_fp8,quant_fp4_tc}.cu`, `exec_quant_fp4_tc.go`, `exec_quant.go`, `exec_cudagraph.go`, `graph_arena.go`, `internal/driver/types.go`, `internal/ptx/{quant_specs,registry}.go`, `scripts/build_kernels.sh`)

**Discarded / Bounded Experiments (Documented):**
1. *Direct `QuantFP4 → BF16/F16` (`compute_80` `mma.sync.m16n8k16`) at `M = 1024` on RTX 5090:*
   - On consumer Ada/Blackwell (`sm_89`/`sm_120`), BF16 `m16n8k16` runs at half the rate of FP8 `m16n8k32`; in-register BF16 decoding capped `M=1024` at `~189 TFLOPS` (vs `205 TFLOPS` `dequant + cuBLASLt`), regressing `swebench -n=10` prefill `3,358 → 2,770 tok/s`, while beating `dequant + cuBLASLt` hugely at `M <= 320` (`7×` at `M=16`, `+50%` at `M=166`, `+20%` at `M=288`).
   - Also tested pure-ALU IEEE bit-shift BF16 decode vs `__shfl_sync` BF16 LUT: pure-ALU was `-25%` slower (`151 vs 189 TFLOPS`).
   - **Resolution:** Retained `ptx.ModuleQuantFP4TC` (`compute_80`) gated to `M <= 512` as the Ampere (`sm_80..sm_86`) / `notf32` fast path, and built a dedicated **`compute_89` FP8 E4M3** module (`ptx.ModuleQuantFP4FP8`) for Ada/Hopper/Blackwell (`sm_89+`, `DeviceInfo.SupportsFP8TensorCore()`).
2. *`BK = 64` 3-stage `128×128` 16-warp FP8 kernel (`40.5 KiB` static SMEM):*
   - Although `BK = 64` enabled a 3-stage single-barrier pipeline in `40.5 KiB` SMEM, halving `BK` doubled the frequency of accumulator rescaling (`c += tmp * xs * rs`), `65024 / rmax` reciprocal normalization, and half-width 8-byte `Sraw` loads — regressing every benchmark (`M16: 85.2 → 66.6`, `M166_ffn_down: 185.5 → 114.1`, `M1024_ffn_down: 222.2 → 209.8`, `M1024_ffn_gated: 239.9 → 229.6 TFLOPS`). Kept **`BK = 128`**.
3. *Uniform `WX=2, WY=4` (256 threads) vs `WX=1, WY=4` (128 threads) on `BK=128` `xl`:*
   - `WX=1, WY=4` (`MTILES=8, NTILES=2`) halves B-decode ALU per MMA and jumped `M1024_ffn_down` (`Split-K=2`) to **`252.2 TFLOPS`** (vs `228.1 TFLOPS` for `WX=2, WY=4`), whereas `WX=2, WY=4` won on `M1024_ffn_gated` (`245.9` vs `239.9 TFLOPS`) due to 2× parallel SMEM-staged GLU epilogue stores. Kept `WX=1, WY=4` for `quant_fp4_fp8_xl` and `WX=2, WY=4` for `quant_fp4_fp8_gated_xl`.

**Winning Architecture (`ptx.ModuleQuantFP4FP8`, `compute_89`, zero spills across all 11 kernels):**
- **Dynamic SoA FP8 E4M3 Activation Quantization (`quant_x_to_fp8_soa_{bf16,f16,f32}`):** Quantizes `X[M, K]` to 1-byte/elem `x_fp8` + per-128-element `x_scale` (`25` regs, `0` spills), and **shares a single `x_fp8` buffer** across all 2..4 siblings in `FusedMultiDense` (`tryExecFP4FP8TensorCoreMultiInContext`, eliminating `156` redundant quantizations per 52-layer prefill) as well as across `gate` and `up` inside single-kernel `FusedGatedDense`.
- **Zero-`SHFL` Single-`HMUL2` IEEE FP16-Subnormal FP4→FP8 Decode (`fp4_2bytes_to_e4m3x4_f16`):** Streams `A_fp8` (`128B/row`), `W_fp4` (`64B/row = 2 DRAM sectors`), raw 16-bit `Sraw` (`16B/row` via `cp.async.cg`, plus fast 8-byte `uint2` + `__byte_perm` expansion for `MXFP4` `group_size=32`), and `XS` (`cp.async.ca` 4B) asynchronously into XOR-swizzled bank-conflict-free SMEM (`BK = 128`). Normalizes per-row scales by `65024.0f / rmax` (folding `2^14` into `FP16x2` so `((nib & 8) << 12) | ((nib & 7) << 9)` multiplied by a single `mul.rn.f16x2` yields exact `fp4 * s_norm` across arbitrary scale magnitudes, converted via `cvt.rn.satfinite.e4m3x2.f16x2` into double-rate `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`).
- **Adaptive Tiles, Wave-Tail `Split-K=2` & Tight Arena Sizing:** Uses `tiny` (`16×64`, 3-stage), `small` (`32×128`), `med` (`64×64`), and `xl` (`128×64`: `WX=1, WY=4` standard / `WX=2, WY=4` gated) with small-`M` `Split-K` up to 8×, wave-tail `Split-K=2` for large-`M` sparse final waves (`rem < 65%` of `2*numSMs`, jumping `M1024_ffn_down` `222.2 → 252.2 TFLOPS` and `MXFP4 M1024_ffn_down` `201.7 → 237.9 TFLOPS`), and updated `graph_arena.go` scratch estimates (eliminating unused `wDeq` arena reservations).

#### 2. Results (RTX 5090 @ 400W)

**Prefill Microbenchmark (`BenchmarkQuantFP4Prefill`, CUDA Graph, RTX 5090 @ 400W):**

| Shape | Baseline (`dequant + cuBLASLt`) | **New (`compute_89` FP8 E4M3)** | Speedup |
|---|---:|---:|---:|
| `NVFP4_bf16_M16_ffn_down` | `10.79 TFLOPS` (`394.3 µs`) | **`85.16 TFLOPS` (`49.94 µs`)** | **`7.90×`** |
| `NVFP4_bf16_M166_attn_q` | `116.9 TFLOPS` (`77.44 µs`) | **`153.1 TFLOPS` (`59.13 µs`)** | **`+31.0%`** |
| `NVFP4_bf16_M166_ffn_down` | `99.65 TFLOPS` (`442.8 µs`) | **`185.5 TFLOPS` (`237.8 µs`)** | **`+86.2%`** |
| `NVFP4_bf16_M166_ffn_gated` | `97.70 TFLOPS` (`903.3 µs`) | **`189.8 TFLOPS` (`465.0 µs`)** | **`+94.3%`** |
| `NVFP4_bf16_M288_ffn_down` | `137.5 TFLOPS` (`556.9 µs`) | **`181.8 TFLOPS` (`421.0 µs`)** | **`+32.3%`** |
| `NVFP4_bf16_M288_ffn_gated` | `134.1 TFLOPS` (`1,142 µs`) | **`205.6 TFLOPS` (`744.8 µs`)** | **`+53.3%`** |
| `NVFP4_bf16_M1024_ffn_down` | `205.1 TFLOPS` (`1,327 µs`) | **`252.2 TFLOPS` (`1,079 µs`)** | **`+23.0%`** |
| `NVFP4_bf16_M1024_ffn_gated` | `199.3 TFLOPS` (`2,731 µs`) | **`245.9 TFLOPS` (`2,214 µs`)** | **`+23.4%`** |
| `NVFP4_f16_M1024_ffn_down` | `205.5 TFLOPS` (`1,324 µs`) | **`251.4 TFLOPS` (`1,083 µs`)** | **`+22.3%`** |
| `MXFP4_bf16_M1024_ffn_down` | `206.0 TFLOPS` (`1,322 µs`) | **`237.9 TFLOPS` (`1,144 µs`)** | **`+15.5%`** |

**End-to-End `Muse-Glimmer-1.5-30B-NVFP4` (`-n=10`, 9 warm examples, RTX 5090 @ 400W):**

| Dataset (`-n=10`, 400W) | Metric | Baseline (NVFP4) | Step 1 (Decode) | **Step 2 (+ FP8 Prefill)** | Ollama (`llama.cpp`, 400W) | GoMLX vs Ollama |
|---|---|---:|---:|---:|---:|---:|
| **`dolly`** (`-prompt_tokens=1024`) | **Prefill** | `2,345 tok/s` | `2,356 tok/s` | **`3,256.80 tok/s` (`804.5ms`, `+38.2%`)** | `322.29 tok/s` (`8.1s`) | **`10.1×` faster** |
| **`dolly`** (`97.63%` match) | **Decode / Wall** | `65.97 tok/s` / `12.1s` | `77.59 tok/s` / `10.5s` | **`77.52 tok/s` / `10.2s`** | `70.11 tok/s` / `20.1s` | **`+10.6%` / `1.97×`** |
| **`swebench`** (`-prompt_tokens=1024`) | **Prefill** | `3,336 tok/s` | `3,358 tok/s` | **`3,767.26 tok/s` (`2.2s`, `+12.2%`)** | `2,419.92 tok/s` (`7.5s`) | **`+55.7%` faster** |
| **`swebench`** (`87.03%` match) | **Decode / Wall** | `64.98 tok/s` / `20.1s` | `75.75 tok/s` / `17.6s` | **`76.02 tok/s` / `17.3s`** | `61.20 tok/s` / `27s` | **`+24.2%` / `1.56×`** |

**Final Authoritative `-n=50` Verification (`Muse-Glimmer-1.5-30B-NVFP4`, 49 warm examples, RTX 5090 @ 400W):**

| Dataset (`-n=50`, 400W) | Metric | **GoMLX (`cuda`, Follow-Up 38)** | Ollama (`llama.cpp`, no draft) | GoMLX vs Ollama |
|---|---|---:|---:|---:|
| **`dolly`** (`12,594` prompt tok) | **Prefill** | **`3,152.39 tok/s` (`4.0s`)** | `1,026.30 tok/s` (`12.4s`) | **`3.07×` faster (`+207%`)** |
| **`dolly`** (`4,534` gen tok) | **Decode** | **`77.54 tok/s` (`57.8s`)** | `63.77 tok/s` (`1m10s`) | **`+21.6%` faster** |
| **`dolly`** (`98.00%` match, `15/50` exact) | **Total Wall** | **`1m1s`** | `1m25s` | **`1.39×` faster (`-24s`)** |
| **`swebench`** (`34,645` prompt tok) | **Prefill** | **`3,544.41 tok/s` (`9.8s`)** | `2,485.73 tok/s` (`20.8s`) | **`+42.6%` faster** |
| **`swebench`** (`6,263` gen tok) | **Decode** | **`75.93 tok/s` (`1m21s`)** | `61.22 tok/s` (`1m42s`) | **`+24.0%` faster** |
| **`swebench`** (`93.43%` match, `2/50` exact) | **Total Wall** | **`1m31s`** | `2m5s` | **`1.37×` faster (`-34s`)** |

*(Verified with `TestQuantFP4PrefillTensorCore` (16 subtests covering `sm_89+` FP8 & `sm_80+` BF16/F16 paths, all tile sizes, Split-K, gated, shared-X multi-dense, NVFP4/MXFP4/g64/per-row/per-tensor/negative scales, and CUDA Graph replay) + full `CGO_ENABLED=0`, `-race`, and `GOWORK=off` suites; `MaxRSS = 1.7 GiB`, `JIT Compile = 40–44 ms`, zero extra VRAM.)*

---

### Follow-Up 39 — DFlash2 Speculative Decoding (`Muse-Glimmer-1.5-30B-GGUF` `Q4_K` Draft & `M=16` Verification)

**Goal:** Investigate and optimize why DFlash2 speculative decoding on `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`block=16`, 5-layer DFlash2 drafter + 52-layer 30B `Q4_K` verifier) ran at `81.46 tok/s` (`dolly`) and `71.27 tok/s` (`swebench`) vs Ollama `164.10 tok/s` (`dolly`) and `186.84 tok/s` (`swebench`) on RTX 5090 @ 400W.

#### Baseline Profiling (`-n=5`, 4 warm examples, RTX 5090 @ 400W)
`GOMLX_OP_PROFILE=1` + `GOMLX_CUDA_GRAPH_DEBUG=1` + `pprof` immediately isolated 4 primary bottlenecks across the `~32–36 ms` speculative step (`~9.6 ms` Draft + `~20–26 ms` Target `M=16` Verify):
1. **`FusedTopK` (`5.67 ms/step` = 56–59% of Draft) + CUDA Graph blacklist:** `fused_topk_*` launched only 15 CTAs on 170 SMs (`[1, 15, 202048]`, `k=16`) doing `k` sequential passes with an `O(k²)` skip loop, AND `exec_cudagraph.go` blacklisted all `OpTypeFusedTopK` from CUDA Graph capture — splitting the Draft graph at step 984 and running `FusedTopK` + all 15 sequential `selectCandidateBlock` iterations eagerly on CPU.
2. **`FusedScaledDotProductAttention` at `seqLen=16` (`7.77 ms` Verify + `0.70 ms` Draft = `8.47 ms/step` on `swebench`; `3.30 ms/step` on `dolly`):** `sdpa_fa2_d128_f32` launched only `gridX=1 × numHeads=32 = 32` CTAs on 170 SMs (`BM=64` wasting 75% of tile rows, 16× redundant KV reads for `GQA=16:1`, zero Split-KV).
3. **`FusedQuantizedDense` + `FusedGatedDense` at `M=16` (`15.27 ms` Verify + `2.15 ms` Draft):** `M=16` repacked `Q4_K` `tiny` + `Q6_K` `lm_head` ran at `~1,020 GB/s` vs `~1,550 GB/s` at `M=1` (`~9.5 ms`).
4. **1,664 `DynamicUpdateSlice` + 1,664 `Slice` per Verify step (`7.55 ms` eager):** `kvcache.Update` unrolls 16 per-token `Slice + DynamicUpdateSlice` ops per K/V tensor across 52 layers when `position != 0`.

#### Step 1: Single-Pass & 2-Stage Split-Axis `FusedTopK` + CUDA Graph Capture (`kernels/gomlx/fused.cu`, `exec_fused.go`, `exec_cudagraph.go`, `graph_arena.go`, `fused_test.go`)
- **Kernel Redesign (All 12 Sortable DTypes, `k <= 64`, Largest/Smallest, Exact IEEE Total Order + Lower-Index Tie-Breaking):**
  - Replaced the `O(k² * axis_dim)` multi-pass `topk_impl` with a single-pass threshold-pruned block algorithm (`topk_scan_range`): 4× unrolled coalesced loads (`1,024` elems/iter/CTA), dynamic register threshold filtering (`topk_better`), warp-ballot compaction (`__ballot_sync` + `__popc` + 1 `atomicAdd`/warp), race-free `__syncthreads_or(w_end >= 256)` flush trigger, and parallel 512-element SMEM bitonic sort (`topk_bitonic_sort`).
  - Added 2-stage split kernels (`fused_topk_split_stage1_<dt>`, `fused_topk_split_stage2_<dt>`) for large `axis_dim >= 2048` and low slice counts (`totalSlices < 2*numSMs`), splitting `axis_dim` across up to 64 CTAs per slice (`4 * numSMs` total CTAs) with a fast single-load Stage 2 when `numSplits * k <= 512`.
- **Full Draft CUDA Graph Capture:** Allowed `OpTypeFusedTopK` with `k <= ptx.TopKMaxKernelK` (`64`) in `exec_cudagraph.go` (retaining eager fallback only for host-synced `k > 64`) and added Stage-1 scratch sizing in `graph_arena.go`. Confirmed via `GOMLX_CUDA_GRAPH_DEBUG=1` that 100% of the DFlash2 Draft graph (including `FusedTopK` and all 15 `selectCandidateBlock` steps) captures into a single CUDA Graph.
- **Microbenchmark (`BenchmarkFusedTopK`, CUDA Graph, RTX 5090 @ 400W):**
  - `DFlash2_F32_15x202048_k16`: `5,670 µs` → **`54.56 µs`** (incl. full Go `Execute` + sync; **>100× faster**).
  - `DFlash2_BF16_15x202048_k16`: **`54.63 µs`**, `DFlash2_F16_15x202048_k16`: **`54.76 µs`**, `Vocab_F32_1x202048_k64`: **`58.75 µs`**, `MoE_F32_4096x128_k8`: **`38.17 µs`**.
- **End-to-End Impact (`Muse-Glimmer-1.5-30B-GGUF` `Q4_K`, `-n=5`, 4 warm examples, RTX 5090 @ 400W):**
  - **`dolly` Decode:** `81.46 tok/s` (`2.2s`) → **`98.69 tok/s` (`1.8s`, `+21.2%`)** — identical `2.79 tok/step` (`122/1020` accepted) and `98.09%` match (`205/209`).
  - **`swebench` Decode:** `71.27 tok/s` (`6.2s`) → **`84.03 tok/s` (`5.3s`, `+17.9%`)** — identical `3.29 tok/step` (`389/2550` accepted) and `85.27%` match (`492/577`).
  - Verified with `TestFusedTopKComprehensive` (13 subtests across all 12 sortable dtypes, single-stage & 2-stage split, non-trailing axes, adversarial ascending/all-equal, IEEE NaN/`-0.0`/`+0.0` total order, and CUDA Graph replay).

#### Step 2: GQA-Packed Split-KV Tensor-Core FlashAttention-2 (`kernels/gomlx/sdpa_fa2.cu`, `exec_fused.go`, `exec_cudagraph.go`, `graph_arena.go`, `sdpa_fa2_test.go`)
- **Kernel Design (`sdpa_fa2_gqa_splitkv_d{64,128}_f32`, `sdpa_fa2_gqa_splitkv_d{64,128,256}_{f16,bf16}`):**
  - For small `seqLen` (`seqLen >= 5` with `seqLen < 64` or low-CTA long-KV shapes where per-head `BM=64` FA2 wastes tile rows, re-reads KV `G×` times, and under-fills SMs), packs `(q_pos, head_in_group)` (`seqLen * G`) per KV head into `BR=64` Tensor-Core FA2 tiles (`100%` tile utilization and `16×` less KV DRAM traffic on Muse Verify `GQA=16:1`, `4×` less on DFlash2 Draft `GQA=4:1`).
  - Splits `kvLen` across `gridDim.x = numSplits` CTAs (aligned to `BC`-tile boundaries, up to 128 splits, `targetCTAs = 2 * numSMs`, shrinking trailing empty splits), writing directly to `out` with zero scratch when `numSplits == 1` and reusing the existing 4-warp `float4` `fused_sdpa_splitkv_reduce_{f32,f16,bf16}` Stage-2 reduction when `numSplits >= 2`.
  - Uses `fa2_gqa_bool_mask_tile_classify` scanning only the `<= 4..16` distinct `q_pos` rows per packed tile (0 spills on all `d64`/`d128` kernels across `F32`/`F16`/`BF16`), preloads `ptx.ModuleSDPAFA2` in `exec_cudagraph.go`, and sizes Split-KV scratch in `graph_arena.go`.
- **Microbenchmark (`BenchmarkSDPAFA2GQASplitKV`, Multi-Layer CUDA Graph, RTX 5090 @ 400W):**
  - `MuseVerify_F32_GQA16_S16_KV1152_Act1024` (52L): `149.4 µs/layer` (`7.77 ms`) → **`16.33 µs/layer` (`0.849 ms`, `9.15×` faster)**.
  - `MuseVerify_F32_GQA16_S16_KV1152_Act320` (52L): `57.7 µs/layer` (`3.00 ms`) → **`14.21 µs/layer` (`0.739 ms`, `4.06×` faster)**.
  - `MuseDraft_F32_GQA4_S16_KV2064_Act1024` (5L): `140.0 µs/layer` (`0.70 ms`) → **`20.89 µs/layer` (`0.104 ms`, `6.70×` faster)**.
  - `Verify_BF16_GQA16_S16_KV1152_Act1024` (52L): **`12.96 µs/layer` (`0.674 ms`)**; `Verify_F16_GQA8_S16_KV2048_Act1024` (32L): **`13.94 µs/layer` (`0.446 ms`)**.
- **End-to-End Impact (`Muse-Glimmer-1.5-30B-GGUF` `Q4_K`, `-n=5`, 4 warm examples, RTX 5090 @ 400W):**
  - **`swebench` Decode:** `84.03 tok/s` (`5.3s`) → **`110.10 tok/s` (`4.0s`, `+31.0%`, `+54.5%` cumulative; Total Wall `4.8s` already beats Ollama's `5.7s`)**.
  - **`dolly` Decode:** `98.69 tok/s` (`1.8s`) → **`105.17 tok/s` (`1.7s`, `+6.6%`, `+29.1%` cumulative)**.
  - Verified with `TestSDPAFA2GQASplitKVComprehensive` (12 subtests covering `F32`/`F16`/`BF16`, `D=48/64/96/128/256`, `GQA=1/2/4/8/16`, `BSHD`/`BHSD`, single-split & multi-split, head-varying Bool masks, additive masks, bias, `SeqLens`, causal, and CUDA Graph replay).

#### Step 3: High-Occupancy 1-Wave `Split-K` for `M <= 16` (`tiny`) Quantized MMQ (`exec_quant.go`, `exec_quant_repack.go`, `graph_arena.go`, `quant_repack_test.go`)
- **Root Cause (`BenchmarkGGMLRepackedM16ColdDRAM`):**
  - Cold-DRAM `M=16` benchmarking revealed that `quant_mmq_repacked_q4_k_tiny` (`128` threads, `79` regs, `8.6 KiB` SMEM, 4 CTAs/SM residency) already ran at `1,558 GB/s` on `lm_head` (`3,157` CTAs) and `1,449 GB/s` on `ffn_gated` (`624` CTAs), but collapsed on `qkvg` (`534.4 GB/s`, `136` CTAs, `splitK=1`!), `attn_o` (`654.2 GB/s`, `208` CTAs = `1.22` waves), and `ffn_down` (`820.8 GB/s`, `208` CTAs = `1.22` waves) because all 3 MMQ Split-K selectors only triggered when `baseCTAs < 0.75 * sms` and targeted just `1 * sms` CTAs!
- **Fix (`chooseMMQSplitK` across repacked GGML, Q8_K MMQ, and general GGML/QuantLinear MMQ):**
  - For `tiny` (`M <= 16`, 4-CTA/SM) tiles, targeted **`4 * sms` CTAs** (`maxSplitK = 12`) using floor rounding (`targetCTAs / baseCTAs`, bumping only if `< 3 * sms`) so small-`N` projections fill all 4 CTA slots per SM in a single wave with zero wave-tail stalls (`qkvg`: `splitK=5 -> 680` CTAs; `attn_o`/`ffn_down`/`fc`: `splitK=6 -> 624` CTAs).
  - **Negative Experiment Documented:** Also tested `targetCTAs = 6 * sms` (`1,020` CTAs, `splitK = 7..9`): regressed every shape (`ffn_down 1,326 → 1,121 GB/s`, `qkvg 1,023 → 934 GB/s`, `Q5_K 1,309 → 1,172 GB/s`, `Q8_0 1,406 → 1,299 GB/s`, `Q4_0 1,299 → 1,098 GB/s`) because `__launch_bounds__(128, 4)` caps residency at 4 CTAs/SM, so `> 4 * sms` spills into a partial second wave. Retained `4 * sms`.
- **Cold-DRAM `M=16` Microbenchmark (`BenchmarkGGMLRepackedM16ColdDRAM`, RTX 5090 @ 400W):**
  - `Q4_K_M16_qkvg_8704x6656`: `534.4 GB/s` (`60.98 µs`) → **`1,023 GB/s` (`31.84 µs`, `+91.5%`)**.
  - `Q4_K_M16_attn_o_6656x4096`: `654.2 GB/s` (`23.44 µs`) → **`887.8 GB/s` (`17.27 µs`, `+35.7%`)**.
  - `Q4_K_M16_ffn_down_6656x19968`: `820.8 GB/s` (`91.08 µs`) → **`1,326 GB/s` (`56.39 µs`, `+61.6%`)**.
  - `Q5_K_M16_ffn_down`: `916.5` → **`1,309 GB/s` (`+42.8%`)**; `Q8_0_M16_ffn_down`: `1,163` → **`1,406 GB/s` (`+20.9%`)**; `Q4_0_M16_ffn_down`: `765.4` → **`1,299 GB/s` (`+69.7%`)**.
- **End-to-End Impact (`Muse-Glimmer-1.5-30B-GGUF` `Q4_K`, `-n=5`, 4 warm examples, RTX 5090 @ 400W):**
  - **`dolly` Decode:** `105.17 tok/s` (`1.7s`) → **`126.32 tok/s` (`1.4s`, `+20.1%`, `+55.1%` cumulative; `99.04%` match `207/209`)**.
  - **`swebench` Decode:** `110.10 tok/s` (`4.0s`) → **`127.89 tok/s` (`3.5s`, `+16.2%`, `+79.4%` cumulative; Total Wall `4.2s` vs Ollama `5.7s`)**.
  - Verified with `TestGGMLRepackedM16SplitK` across `Q4_K`/`Q5_K`/`Q8_0`/`Q4_0` and `F32`/`F16`/`BF16`.

#### Step 4: Compile-Time `FuseDynamicUpdateSliceChain` Pass (`internal/passes/fuse_dus_chain.go`, `kernels/gomlx/shape.cu`, `exec_shape.go`, `executable.go`, `builder.go`, `const_hoist.go`, `profile.go`, `compile_opt_test.go`)
- **Root Cause:** For any non-zero-position multi-token KV cache write (`M = 16` speculative verification or chunked decode), `kvcache.Update` unrolls `L` sequential `Slice(src, i) + DynamicUpdateSlice` ops per K and per V tensor (`52 × 2 × 16 = 1,664` `Slice` + `1,664` `DynamicUpdateSlice` launches per Verify step — `7.48 ms` eager and ~2.5 ms of serial dependent kernel launches even inside CUDA Graphs).
- **Fix (Generic Across All 15 GoMLX DTypes, Any Axis, Donated & Non-Donated):**
  - Added compile-time pass `FuseDynamicUpdateSliceChain` (priority 65, running before `FuseElementwiseSubgraphs` and `FuseSiblingSlices`) matching chains of `L >= 2` single-slice `DynamicUpdateSlice` ops scattering consecutive 1-element slices of the same source tensor along the same axis, chunking into segments of up to `ptx.DUSChainMaxLen` (`32`), rewriting the chain tail's inputs to `[baseOperand, src, idx_0, ..., idx_{k-1}]`, and letting DCE prune all `L-1` intermediate DUS nodes and `L` dead `Slice` nodes while preserving donated in-place buffer reuse.
  - Added `dynamic_update_slice_chain_b<1|2|4|8|16>` in `kernels/gomlx/shape.cu` (upgrading to 128-bit `b16` when aligned) loading all `k <= 32` clamped indices into shared memory once per block and computing an exact `s_skip[32]` mask so duplicate or out-of-bounds indices preserve exact sequential last-write-wins semantics.
- **End-to-End Impact (`Muse-Glimmer-1.5-30B-GGUF` `Q4_K`, `-n=5`, 4 warm examples, RTX 5090 @ 400W):**
  - **`dolly` Decode:** `126.32 tok/s` (`1.4s`) → **`145.00 tok/s` (`1.2s`, `+14.8%`, `+78.0%` cumulative; Total Wall `1.5s` matches Ollama `1.5s`)**.
  - **`swebench` Decode:** `127.89 tok/s` (`3.5s`) → **`148.40 tok/s` (`3.0s`, `+16.0%`, `+108.2%` = `2.08×` faster than baseline; Total Wall `3.8s` vs Ollama `5.7s`)**.
  - Verified with `TestFuseDynamicUpdateSliceChain` (9 subtests covering BSHD/BHSD, donated/non-donated, duplicate/clamped indices, `>32` chunking `33`/`35`, all 5 byte widths `Int8`/`Float16`/`BFloat16`/`Float32`/`Float64`/`Complex128`, and CUDA Graph capture/replay with changing indices).

#### Step 5: Generalized Pure-Tensor CSE for Duplicated Per-Layer Attention Masks (`internal/passes/cse_scalar.go`, `ops_shape.go`, `compile_opt_test.go`)
- **Root Cause:** Re-profiling Verify after Step 4 revealed `~1.8 ms` (`11%` of Verify) still spent rebuilding identical `[1, 16, 1, 1152]` boolean attention masks 52 times (39 identical sliding-window local masks + 13 identical global masks: 52 `LogicalAnd`, 52 `Where`, 52 `GreaterOrEqual`, 39 `LogicalOr`, 91 `LessThan`), plus 5 identical masks in DFlash2 Draft — because `ScalarCSE` restricted deduplication to `Size() == 1`.
- **Fix:** Extended `ScalarCSE` to deduplicate pure static-shape tensor expressions up to `512 KiB` (`Iota`, `BroadcastInDim`, `DynamicBroadcastInDim`, `Reshape`, `Concatenate`, and all pure unary/binary/ternary elementwise/comparison ops, keying on exact `(op, dtype, rank, dims, inputs, axes)`), and implemented `passes.AxisProvider` on `concatParams` and `iotaParams`.
  - Collapsed all 52 per-layer Verify masks into 2 (`LogicalAnd: 52 → 0`, `LogicalOr: 39 → 0`, `GreaterOrEqual: 52 → 0`, `Where: 52 → 1`, `LessThan: 91 → 2`, `Add: 69 → 17`) and all 5 Draft masks into 1, dropping eager GPU Verify time `16.52 → 14.93 ms` (`79.4%` pure quantized matmuls at `~1,320 GB/s` avg) and Draft `3.48 → 3.35 ms`.
- **End-to-End Impact (`Muse-Glimmer-1.5-30B-GGUF` `Q4_K`, `-n=5`, 4 warm examples, RTX 5090 @ 400W):**
  - **`dolly` Decode:** `145.00 tok/s` (`1.2s`) → **`152.76 tok/s` (`1.2s`, `+5.4%`, `+87.5%` cumulative; Total Wall `1.4s` beats Ollama `1.5s`)**.
  - **`swebench` Decode:** `148.40 tok/s` (`3.0s`) → **`154.29 tok/s` (`2.9s`, `+4.0%`, `+116.5%` = `2.16×` faster than baseline; Total Wall `3.6s` vs Ollama `5.7s` = `1.58×` faster)**.
  - Verified with `TestPureTensorCSE` (16-layer sliding-window mask deduplication + CUDA Graph replay).

#### Step 6: Fused `Split-K` Reduction + Multi-Output Split (`quant_mmq_splitk_reduce_multi`) (`kernels/gomlx/quant_mmq.cu`, `exec_quant_repack.go`, `exec_multidense.go`, `quant_repack_test.go`)
- **Motivation:** After Step 3 enabled `Split-K` (`splitK = 5`) for `M <= 16` `FusedMultiDense` (`Q+K+V+Gate` projections across 52 Verify + 5 Draft layers = 57 ops/step), each `FusedMultiDense` still ran `quant_mmq_splitk_reduce` into a `[M, totalOut]` `mergedBuf` (`557 KiB`) followed by a separate `fused_split_multi` kernel to scatter into `outBufs[0..count-1]`.
- **Fix (Generic Across `Q4_K`/`Q5_K`/`Q8_0`/`Q4_0`, `F32`/`F16`/`BF16`, `M <= 64`, `count <= 4`, Optional Per-Member Bias):**
  - Added `quant_mmq_splitk_reduce_multi` in `kernels/gomlx/quant_mmq.cu` (128-bit `float4` fast path when all `memberDims % 4 == 0` + scalar fallback for odd dimensions, supporting optional per-member bias across `F32`/`F16`/`BF16`) and `tryExecGGMLRepackedMultiSplitKInContext` in `exec_quant_repack.go` wired into `execFusedMultiDenseInContext`.
  - Eliminated 57 `[16, 8704]` `mergedBuf` allocations/round-trips and 57 `fused_split_multi` kernel launches per speculative step (`BenchmarkGGMLRepackedM16ColdDRAM/Q4_K_M16_qkvg_8704x6656`: `31.84 µs` / `1,023 GB/s` → **`30.90 µs` / `1,055 GB/s`, `+3.1%`**; eager Verify GPU `14.93 → 14.82 ms`).
  - Verified with `TestGGMLRepackedMultiSplitK` (7 subtests covering all 4 repacked GGML formats, `F32`/`F16`/`BF16`, `M=15/16/32`, 3- and 4-output groups, full/partial/no bias, and odd non-multiple-of-4 dimensions).

#### Full Follow-Up 39 Progression (`Muse-Glimmer-1.5-30B-GGUF` `Q4_K` + DFlash2, RTX 5090 @ 400W)

**Step-by-Step Progression (`-n=5`, 4 warm examples):**

| Stage | `dolly` Decode (`-n=5`) | `dolly` Wall | `swebench` Decode (`-n=5`) | `swebench` Wall | Key Change |
|---|---:|---:|---:|---:|---|
| Baseline | `81.46 tok/s` (`2.2s`) | `2.4s` | `71.27 tok/s` (`6.2s`) | `7.0s` | Multi-pass `FusedTopK` (eager), per-head FA2, `splitK=1`, 1,664 `DUS`, 52 masks |
| + Step 1 (`FusedTopK` + Graph) | `98.69 tok/s` (`+21.2%`) | `2.0s` | `84.03 tok/s` (`+17.9%`) | `6.0s` | 2-stage split `FusedTopK` (`>100×`), 100% Draft CUDA Graph capture |
| + Step 2 (GQA Split-KV FA2) | `105.17 tok/s` (`+6.6%`) | `1.9s` | `110.10 tok/s` (`+31.0%`) | `4.8s` | `sdpa_fa2_gqa_splitkv_*` (`4.1–9.2×` Verify/Draft SDPA) |
| + Step 3 (`M<=16` 1-Wave Split-K) | `126.32 tok/s` (`+20.1%`) | `1.6s` | `127.89 tok/s` (`+16.2%`) | `4.2s` | `chooseMMQSplitK` `4*SMs` (`+36–92%` `M=16` MMQ bandwidth) |
| + Step 4 (`FuseDUSChain`) | `145.00 tok/s` (`+14.8%`) | `1.5s` | `148.40 tok/s` (`+16.0%`) | `3.8s` | `dynamic_update_slice_chain_b*` (`1,664 → 104` launches) |
| + Step 5 (Pure-Tensor CSE) | `152.76 tok/s` (`+5.4%`) | `1.4s` | `154.29 tok/s` (`+4.0%`) | `3.6s` | `ScalarCSE <= 512 KiB` (`52 → 2` masks) |
| **+ Step 6 (`Split-K` Multi-Reduce)** | **`154.06 tok/s` (`+89.1%`)** | **`1.4s`** | **`154.01 tok/s` (`+116.1%`)** | **`3.6s`** | `quant_mmq_splitk_reduce_multi` (`-57` `mergedBuf` + split launches) |

**Final Authoritative `-n=50` Verification (`Muse-Glimmer-1.5-30B-GGUF` `Q4_K` + DFlash2, 49 warm examples, RTX 5090 @ 400W):**

*(On `-n=50`, the dynamic `ctx_len` Draft CUDA Graph cache warms over 1,464–2,042 steps (>99% hit rate), lifting steady-state Decode from `~154` to **`~178 tok/s`** — **~2.2–2.5×** faster than baseline.)*

| Dataset (`-n=50`, 400W) | Metric | **GoMLX (`cuda`, Follow-Up 39)** | Ollama (`llama.cpp`, DFlash2 ref) | GoMLX vs Ollama |
|---|---|---:|---:|---:|
| **`dolly`** (`12,594` prompt tok) | **Prefill** | **`4,188.04 tok/s` (`3.0s`)** | `3,235.88 tok/s` (`3.9s`) | **`+29.4%` faster** |
| **`dolly`** (`4,434` gen tok, `3.11 tok/step`) | **Decode** | **`177.95 tok/s` (`24.6s`)** | `182.27 tok/s` (`24.3s`) | `97.6%` (`+0.3s`) |
| **`dolly`** (`97.85%` match, `19/50` exact) | **Total Wall** | **`27.6s`** | `28.5s` | **`3.3%` faster (`-0.9s`)** |
| **`swebench`** (`34,645` prompt tok) | **Prefill** | **`4,965.30 tok/s` (`7.0s`)** | `3,930.59 tok/s` (`13.2s`) | **`+26.3%` faster** |
| **`swebench`** (`6,149` gen tok, `3.23 tok/step`) | **Decode** | **`177.17 tok/s` (`34.4s`)** | `189.28 tok/s` (`32.5s`) | `93.6%` (`+1.9s`) |
| **`swebench`** (`93.88%` match, `7/50` exact) | **Total Wall** | **`41.4s`** | `46.4s` | **`12.1%` faster (`-5.0s`)** |

*(Verified with `CGO_ENABLED=0 go test ./...`, `go test -race ./...`, and `GOWORK=off CGO_ENABLED=0 go test ./...`; `MaxRSS = 1.7 GiB`, `JIT Compile = 76–80 ms`.)*

---

### Follow-Up 40: Multi-Row Small-M Repacked GGML Tensor-Core `nano_m8` (`M = 2..8`), Native `Float32` Norm Weights in `F16`/`BF16` Fused Ops & GGML Compliance Micro-Benchmarks

#### Motivation & Audit Findings
Following Follow-Up 39, profiling speculative verification (`block = 5..8`) and auditing `F16`/`BF16` readiness for quantized GGUF models identified two high-leverage backend gaps and clarified one false alarm:
1. **Small-`M` (`M = 2..8`) Quantized Matmul Gap:** At `M = 1`, repacked `MMVQ` sustained ~1,600 GB/s (`qkvg 1,306`, `attn_o 1,218`, `ffn_gated 1,588`, `lm_head 1,657 GB/s`). For any `M >= 2`, `exec_quant.go` fell through to `BM = 16` Tensor-Core `tiny` MMQ + `Split-K` (`5–6`) + `splitk_reduce`, paying `2×` padded `M` overhead, `cp.async` SMEM pipeline stalls, and Split-K partial-buffer round-trips (`attn_o 888 GB/s`, `qkvg 1,055 GB/s`).
2. **Mixed-Precision `Float16`/`BFloat16` Activations with `Float32` Norm Weights (`NormDType = Float32`):** All fused ops used in Prefill, Verify, and Draft (`FusedQuantizedDense`, `FusedGatedDense`, `FusedMultiDense`, `FusedSDPA` FA2 + Split-KV + Decode, `FusedRoPE`, `FusedTopK`, `FusedActivation`, `FusedActMul`, `FuseDynamicUpdateSliceChain`, `ArgMinMax`) already supported `Float16`/`BFloat16`, **except** `FusedLayerNorm` and `FusedQKVPrep` rejected `Float32` `gamma`/`beta` parameters on `Float16`/`BFloat16` activations, and `FuseDecomposedNorm` (priority 75) ran *after* `FuseLayerNormResidual` (80) and did not collapse `ConvertDType(F16/BF16 -> F32) -> Div(x, Sqrt(Mean(x^2)+eps)) * (gamma+off) -> ConvertDType(F32 -> F16/BF16)`.
3. **Residual-Add + RMSNorm Audit (Already 100% Fused in Verify):** Inspecting the compiled Verify graph on `Muse-Glimmer-1.5-30B-GGUF` confirmed all `104` residual `Add`s across 52 layers were *already* fused into `104` Sandwich-Norms (`fused_layernorm_sandwich_*`), and `78` Q/K RMSNorms were fused into `FusedQKVPrep` (`314 - 104 - 78 = 132` remaining `FusedLayerNorm` nodes: `104` sandwich + `2` embed/layer0 + `26` NoPE Q/K norms; the 17 remaining `Add`s are scalar position-index adds). Enabling `Float32` `gamma`/`beta` + priority-81 `FuseDecomposedNorm` guarantees all 104 Sandwich-Norms and `FusedQKVPrep` continue firing under `Float16`/`BFloat16` activations as well.

#### Step 1: Superblock-Parallel Tensor-Core "Nano" MMQ for `M = 2..8` (`kernels/gomlx/quant_repack.cu`, `internal/ptx/gen_quant_repack.ptx`, `exec_quant_repack.go`, `exec_quant.go`, `exec_multidense.go`, `quant_repack_test.go`)
- **Architecture (`quant_mmq_repacked_nano_m8[_gated|_multi]_{q4_k,q5_k,q8_0,q4_0}`, 12 kernels):**
  - Streams each `16×256` repacked macro-tile **once** from DRAM via `LDG.128` directly into registers (zero `smem_A`, zero `smem_B`, zero `cp.async`, zero `__syncthreads()` in the K-loop, zero Split-K partial buffers/reductions, zero `mergedBuf`), dotting against `M <= 8` SoA `Q8_1` activation rows via `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`.
  - Runs `8` warps (`256` threads, `__launch_bounds__(256, 4)` → `4` CTAs/SM = `680` CTAs/wave on RTX 5090, fitting `attn_o` 416 / `qkvg` 544 / `ffn_down` 416 in **1 single wave**) with **48–52 registers and 0 spills** (`4 KiB` SMEM) on `Q4_K`, reducing across the 8 warps once at the end and emitting standalone, gated (`act(gate) * up`), or multi-output (`<= 4` outputs with optional per-member bias) results across `Float32`/`Float16`/`BFloat16`.
- **Negative / Abandoned Experiments Documented:**
  1. **Pure DP4A Multi-Row MMVQ (`quant_mmvq_m{2,4,5,8}_repacked_*` with SoA `Q8_1` + `__dp4a`):** Compiled with 0 spills on `Q4_K` and passed all 23 correctness tests, but `5 × M` LSU loads + `16 × M` FP32 `I2F`/`FMUL`/`FMA` instructions per chunk scaled linearly with `M`: at `M=5`, `qkvg` hit `1,052 GB/s`, `attn_o 981 GB/s`, `ffn_gated 1,384 GB/s`, `ffn_down 1,185 GB/s`, `lm_head 1,445 GB/s` (slower than `tiny` MMQ on `ffn_down`/`lm_head`); at `M=8`, bandwidth collapsed to `726 / 662 / 870 / 745 / 964 GB/s`. Replacing DP4A with `mma.sync.m16n8k32` `nano_m8` boosted `M=8` by **`+64–88%`**.
  2. **16-Row Extension `nano_m16` (`M = 9..16`, `M_CAP = 16`, `8 KiB` SMEM, no `smem_A`):** Regressed `M=16` across every shape vs `tiny` MMQ (`qkvg 731 vs 1,055 GB/s`, `ffn_down 899 vs 1,326 GB/s`, `lm_head 924 vs 1,558 GB/s`) due to doubling L1 `x_qs` traffic without `smem_A` sharing and lower occupancy (`62` regs + `8 KiB` SMEM). Kept `nano_m8` strictly for `M = 2..8` and `tiny` MMQ + `Split-K` for `M >= 9`.
  3. **16-Warp `w16` Variant (`NWARPS = 16`, `512` threads, `2` CTAs/SM) for `nano_m8`:** Slightly regressed `attn_o` (`1,086 → 1,065 GB/s`), `ffn_gated` (`1,512 → 1,480 GB/s`), `ffn_down` (`1,399 → 1,344 GB/s`), `Q5_K` (`1,397 → 1,390 GB/s`), and `Q4_0` (`1,412 → 1,385 GB/s`) because `2` CTAs/SM (`340` CTAs/wave) spills `416..544`-CTA shapes into 2 waves. Retained pure `w8` (`256` threads, `4` CTAs/SM).
- **Cold-DRAM Microbenchmark (`BenchmarkGGMLRepackedMultiRowColdDRAM`, RTX 5090 @ 400W):**

| Shape (`Q4_K` / format) | Old `tiny` Split-K (`M=5`) | New `nano_m8` (`M=5`) | Gain (`M=5`) | New `nano_m8` (`M=8`) |
|---|---:|---:|---:|---:|
| `Q4_K qkvg` (`8704×6656`) | `1,055 GB/s` (`30.90 µs`) | **`1,194 GB/s` (`27.29 µs`)** | **`+13.2%`** | **`1,188 GB/s` (`27.43 µs`)** |
| `Q4_K attn_o` (`6656×4096`) | `888 GB/s` (`17.27 µs`) | **`1,086 GB/s` (`14.11 µs`)** | **`+22.3%`** | **`1,081 GB/s` (`14.18 µs`)** |
| `Q4_K ffn_gated` (`19968×6656`) | `1,449 GB/s` (`103.2 µs`) | **`1,512 GB/s` (`98.92 µs`)** | **`+4.3%`** | **`1,506 GB/s` (`99.27 µs`)** |
| `Q4_K ffn_down` (`6656×19968`) | `1,326 GB/s` (`56.39 µs`) | **`1,397 GB/s` (`53.50 µs`)** | **`+5.5%`** | **`1,399 GB/s` (`53.44 µs`)** |
| `Q4_K lm_head` (`202048×6656`) | `1,558 GB/s` (`485.6 µs`) | **`1,629 GB/s` (`464.3 µs`)** | **`+4.6%`** | **`1,596 GB/s` (`473.8 µs`)** |
| `Q5_K ffn_down` (`6656×19968`) | `1,309 GB/s` | **`1,397 GB/s`** | **`+6.7%`** | — |
| `Q8_0 ffn_down` (`6656×19968`) | `1,406 GB/s` | **`1,508 GB/s`** | **`+7.3%`** | — |
| `Q4_0 ffn_down` (`6656×19968`) | `1,299 GB/s` | **`1,412 GB/s`** | **`+8.7%`** | — |

- **End-to-End Impact (`Muse-Glimmer-1.5-30B-GGUF` `Q4_K` + DFlash2, `-n=5`, 4 warm examples, RTX 5090 @ 400W):**
  - `dolly -draft_block=5`: `149.71` → **`161.51 tok/s` (`+7.9%`, Total Wall `1.3s` vs Ollama `1.5s`)**.
  - `dolly -draft_block=8`: `160.65` → **`176.55 tok/s` (`+9.9%`, `+7.6%` faster than Ollama's `164.10 tok/s` even on `-n=5`)**.
  - `swebench -draft_block=5`: `147.62` → **`172.09 tok/s` (`+16.6%`)**.
  - `swebench -draft_block=8`: `157.29` → **`184.38 tok/s` (`+17.2%`, matching Ollama's `186.84 tok/s` on `-n=5`)**.
  - Verified with `TestGGMLRepackedMultiRowMMVQ` (23 subtests covering `M=2..8`, standalone/gated/multi, partial bias, odd dims, `Q4_K`/`Q5_K`/`Q8_0`/`Q4_0`, `F32`/`F16`/`BF16`, and CUDA Graphs).

#### Step 2: Native `Float32` `gamma`/`beta` in `Float16`/`BFloat16` `FusedLayerNorm` & `FusedQKVPrep`, plus Mixed-Precision `FuseDecomposedNorm` (`kernels/gomlx/fused.cu`, `internal/ptx/{gen_fused.ptx,fused_specs.go}`, `ops_fused.go`, `exec_{fused,rope}.go`, `internal/passes/{fuse_norm,fuse_layernorm_residual}.go`, `decode_prefill_opt_test.go`)
- Encoded `is_f32` in bit 2 (`4U`) of `has_gamma`/`has_beta`/`has_g1`/`has_g2` across all `FusedLayerNorm` kernels (scalar, warp-vec, block-vec, block-vec `Q8_1`, sandwich-norm, sandwich-norm `Q8_1`, and mid-axis apply, loading `2 × float4` for 8 `F32` params on `F16`/`BF16`), and added `QKVPrepFlagQGammaIsF32` (`1<<8`) / `QKVPrepFlagKGammaIsF32` (`1<<9`) to `fused_qkv_prep_{f16,bf16}`.
- Bumped `FuseDecomposedNorm` priority `75 → 81` (before `FuseLayerNormResidual` at 80 and `FuseAttentionQKVPrep` at 70), added `Div(x, Sqrt(...))` + `(gamma + offset)` matching, and added Stage 3 collapsing `ConvertDType(F16/BF16 -> F32) -> FusedLayerNorm(F32, gamma[F32]?) -> ConvertDType(F32 -> F16/BF16)` directly into `FusedLayerNorm(F16/BF16, gamma[F32]?)`, unlocking all 104 Sandwich-Norms and `FusedQKVPrep` on `F16`/`BF16` graphs. Also guarded `FuseLayerNormResidual` Stage 2 (`LayerNormResidualPost`) against absorbing single-use `BroadcastInDim`/`DynamicBroadcastInDim` nodes (preventing unnecessary broadcast materialization).
- Verified with `TestHalfPrecisionF32NormWeightsAndDecomposedFusion` (12 subtests across `Float16` and `BFloat16` covering warp/block/scalar/mid-axis F32 params, decomposed RMSNorm → Sandwich-Norm fusion, and `FusedQKVPrep` with F32 Q/K gamma + cos/sin under CUDA Graphs).

#### Step 3: Cross-Backend Compliance Micro-Benchmarks (`compute/support/backendtest/bench_quantized_dense_ggml.go`)
- Added `BenchmarkQuantizedDenseGGML` to `compute/support/backendtest` (wired into `RunAllBenchmarks`) benchmarking small-`M` (`M = 1, 2, 4, 5, 8, 16`) standalone (`Q4_K`/`Q5_K`/`Q8_0`/`Q4_0`, `F32`/`F16`/`BF16`), SwiGLU `GatedMLP` (`4096×11008`), and multi-output `QKV` (`4096 → 4096,1024,1024`) with donated `ConstantFromBuffer` weights and `GB/s` + duration/op reporting.

---

### Follow-Up 41: `-dtype=f16` Apples-to-Apples Speculative Decode Optimizations (`FuseActMul` for `Logistic`/`Tanh`, `M >= 2` `Q8_K` Producer Epilogues, Scatter/K-Only `FusedQKVPrep` & Adaptive `BC=32` GQA Split-KV FA2)

#### Profiling Findings (`Muse-Glimmer-1.5-30B-GGUF` `Q4_K` + DFlash2 `block=5`, `-dtype=f16`, RTX 5090 @ 400W)
After merging `compute` PR #128 and adopting the new apples-to-apples `-dtype=f16` benchmark command (which picks `draft_block=5` from the Ollama teacher file), profiling the Verify (`52` layers, `M=5`) and Draft (`5` layers, `M=5`) graphs revealed four concrete remaining inefficiencies:
1. **52 Unfused `attn_out * sigmoid(attn_gate)` Ops + 157 Separate `quant_x_to_q8_k_soa` Launches per Verify Step:** `FuseActMul` only matched `OpTypeFusedActivation`, missing standard unary `OpTypeLogistic` (sigmoid) and `OpTypeTanh`, sending all 52 attention output gates to the `8.3 µs` `FusedElemVM` bytecode interpreter (`~0.43 ms/step`). Meanwhile, `planLayerNormQ8Fusion` only emitted `Q8_1` for `M == 1`, leaving all `M >= 2` (`block = 5`, `block = 8`, prefill) `FusedLayerNorm`, Sandwich-Norm, and `FusedActMul` producers followed by separate `quant_x_to_q8_k_soa` launches (`157` launches/step in Verify + `10` in Draft).
2. **104 Unfused Ring-Wrapped `FusedDUSChain`s + 26 Unfused NoPE Q/K `FusedLayerNorm`s in Verify + 20 Unfused `ctxKV` `FusedRoPE`/`DynamicUpdateSlice` Ops in Draft:** `FuseDynamicUpdateSliceChain` (priority 65) ran *after* `FuseAttentionQKVPrep` (priority 70), and `FuseAttentionQKVPrep` only accepted contiguous single `DynamicUpdateSlice` nodes and required a Q stream, leaving all 52 ring-wrapped Verify layers (39 RoPE + 13 NoPE) and all 5 Draft `ctxKV` K-only RoPE+KV-cache chains unfused.
3. **Under-Saturated Small-Block `S=5` `D=128` GQA Split-KV FA2:** At `S=5, GQA=16, KV=2048` (`4` KV heads × `32` `BC=64` tiles = `128` CTAs < `170` SMs on RTX 5090), `sdpa_fa2_gqa_splitkv_d128_{f16,bf16}` (`BC=64`) left ~25% of SMs idle.

#### Step 1: `FuseActMul` for `OpTypeLogistic`/`OpTypeTanh` + `Q8_K` Producer Epilogue for All `M >= 2` (`internal/passes/fuse_act_mul.go`, `kernels/gomlx/fused.cu`, `builder.go`, `exec_fused.go`, `executable.go`, `exec_quant_repack.go`, `exec_multidense.go`, `decode_prefill_opt_test.go`)
- Extended `canFuseAct` in `internal/passes/fuse_act_mul.go` to match `OpTypeLogistic` (`ActivationSigmoid`) and `OpTypeTanh` (`ActivationTanh`), collapsing all 52 Verify `attn_out * sigmoid(attn_gate)` ops from `FusedElemVM` into native `FusedActMul`.
- Added warp-local zero-SMEM `ln_store_q8k_soa_vec8` and `fused_{act_mul_vec,layernorm_block,layernorm_sandwich}_q8k_{f32,f16,bf16}` in `kernels/gomlx/fused.cu` producing the exact SoA `Q8_K` layout (`q8_qs`, `q8_d`, `q8_bsums`) directly from FP32 registers during the producer's writeback (bit-exact on `F32`, equal-or-better accuracy than unfused `F16/BF16 → Q8_K` since quantization skips intermediate `F16`/`BF16` truncation).
- Generalized `cf.lnEmitQ8SoA` from `[]bool` to `[]uint8` (`q8EmitNone=0`, `q8EmitQ8_1=1` for `M == 1`, `q8EmitQ8_K=2` for `M >= 2` or dynamic-`M` feeding `Q4_K`/`Q5_K` `FusedQuantizedDense`/`FusedGatedDense`/`FusedMultiDense`), forwarding `xQ8Cached` into `execGGMLRepackedNanoGatedMMQInContext`, `execGGMLRepackedNanoMultiMMQInContext`, `execGGMLRepackedGatedMMQInContext`, and `tryExecGGMLRepackedMultiSplitKInContext` (eliminating `157` `quant_x_to_q8_k_soa` launches/step in Verify and `10` in Draft, as well as prefill!).
- **End-to-End Impact (`-n=5`, `-dtype=f16`, 4 warm examples):**
  - `dolly`: `165.30` → **`169.20 tok/s` (`+2.4%`)**; `swebench`: `176.61` → **`180.76 tok/s` (`+2.4%`)**.
  - Verified with `TestFuseActMulLogisticTanhAndQ8KEpilogue` across `F32`/`F16`/`BF16` and CUDA Graphs.

#### Step 2: Ring-Wrapped Scatter `FusedDUSChain` & K-Only `FusedQKVPrep` (`internal/passes/{fuse_dus_chain,fuse_qkv_prep}.go`, `internal/ptx/fused_specs.go`, `kernels/gomlx/fused.cu`, `exec_rope.go`, `executable.go`, `decode_prefill_opt_test.go`)
- Raised `FuseDynamicUpdateSliceChain` priority `65 → 71` (immediately before `FuseAttentionQKVPrep` at `70`).
- Extended `FuseAttentionQKVPrep` Pass 1 (RoPE) and Pass 2 (NoPE) to absorb `FusedDUSChain` (`Axis == seqAxis`, `SrcOffset == 0`, `ChainLen == S <= 32`) alongside contiguous `DynamicUpdateSlice`, and added **Pass 3** fusing standalone K-only `FusedRoPE` + sibling K/V cache `DynamicUpdateSlice`/`FusedDUSChain` (`QInID = QOutID = -1`, supporting dynamic `ctx_len`).
- Added `QKVPrepScatterPos { Ptrs [32]uint64 }` and `fused_qkv_prep_scatter_{f32,f16,bf16}` (`qkv_prep_impl<..., ScatterPos=true>`) preserving exact sequential last-write-wins duplicate/clamped index semantics in registers without extra memory traffic.
- Chrome trace verification (`prof_f16_v2_trace.json.gz`): Verify dropped **`1,070 → 874` ops** (`52/52` layers in `FusedQKVPrep`, **0** remaining `FusedDUSChain`s, **0** remaining NoPE Q/K `FusedLayerNorm`s); Draft reached **`10/10` `FusedQKVPrep`** (`5` self-attn + `5` K-only `ctxKV`, **0** remaining `DynamicUpdateSlice`s).
- **End-to-End Impact (`-n=5`, `-dtype=f16`, 4 warm examples):**
  - `dolly`: `169.20` → **`172.77 tok/s` (`+4.5%` cumulative)**; `swebench`: `180.76` → **`183.69 tok/s` (`+4.0%` cumulative)**.
  - Verified with `TestFuseAttentionQKVPrepScatterAndKOnly` (9 subtests: `RoPE_Scatter`, wrap-around `NoPE_Scatter`, and `KOnly_DynamicCtxKV` across `F32`/`F16`/`BF16`).

#### Step 3: Adaptive `BC = 32` Half-Precision `D=128` GQA Split-KV FA2 (`kernels/gomlx/sdpa_fa2.cu`, `exec_fused.go`, `sdpa_fa2_test.go`)
- Added `sdpa_fa2_gqa_splitkv_d128_bc32_{f16,bf16}` (`BC = 32`, `32 KiB` SMEM) in `kernels/gomlx/sdpa_fa2.cu` and dispatched it only when `seqLen <= 6 && totalGroupsGQA*((kvLen+63)/64) < numSMs` (under-saturated small-block GQA).
- **Microbenchmark (`BenchmarkSDPAFA2GQASplitKV`, RTX 5090 @ 400W):**
  - `MuseVerify_F16_GQA16_S5_KV2048_Act320`: `11.10` → **`9.85 µs/layer` (`-11.3%`, `-65 µs/step`)**.
  - `MuseVerify_F16_GQA16_S5_KV2048_Act1024`: `11.52` → **`10.45 µs/layer` (`-9.3%`, `-55 µs/step`)**.
  - Zero regression on `S=8`, `S=16`, and `Draft` (`BC=64` retained).
- **Negative Experiments Documented:**
  1. **Routing `S = 5..8` GQA SDPA to FlashDecoding (`fused_sdpa_splitkv_gqa_vec16_f16`):** Regressed every case by **`1.43–2.50×`** (`S=5 Act320`: `11.10 → 15.89 µs/layer`; `S=5 Act1024`: `11.52 → 17.48 µs/layer`; `S=8 Act1024`: `11.49 → 28.71 µs/layer`; `Draft S=5 GQA4`: `13.43 → 18.49 µs/layer`) because FlashDecoding shares each KV load across only 4 Q-rows vs Tensor-Core FA2's 64 Q-rows. Reverted.
  2. **Applying `BC = 32` to `S >= 8` / `S = 16` Half-Precision `D=128` GQA Split-KV FA2:** Regressed `S=8` (`11.49 → 12.57 µs/layer`, `-9.4%`) and `S=16` (`12.97 → 14.91 µs/layer`, `-15.0%`) due to halving K/V tile reuse when `>= 128` Q-rows are active. Gated strictly to `seqLen <= 6 && totalGroupsGQA*((kvLen+63)/64) < numSMs`.

#### End-to-End Verification (`Muse-Glimmer-1.5-30B-GGUF` `Q4_K` + DFlash2 `block=5`, `-dtype=f16`, `-n=10`, 9 warm examples, RTX 5090 @ 400W)

| Dataset (`-n=10`, `-dtype=f16`, 400W) | Metric | **GoMLX (`cuda`, Follow-Up 41)** | Ollama (`llama.cpp`, DFlash2 ref) | GoMLX vs Ollama |
|---|---|---:|---:|---:|
| **`dolly`** (`2,621` prompt tok) | **Prefill** | **`4,533.91 tok/s` (`577.9ms`)** | `3,092.70 tok/s` (`847.2ms`) | **`+46.6%` faster** |
| **`dolly`** (`620` gen tok) | **Decode** | **`196.53 tok/s` (`3.1s`)** | `182.55 tok/s` (`3.4s`) | **`+7.7%` faster** |
| **`dolly`** (`98.31%` match, `7/10` exact) | **Total Wall** | **`3.7s`** | `4.3s` | **`16.2%` faster (`-0.6s`)** |
| **`swebench`** (`8,359` prompt tok) | **Prefill** | **`5,326.33 tok/s` (`1.6s`)** | `3,749.12 tok/s` (`4.8s`) | **`+42.1%` faster** |
| **`swebench`** (`1,103` gen tok) | **Decode** | **`192.38 tok/s` (`5.6s`)** | `191.91 tok/s` (`5.7s`) | **`+0.2%` faster** |
| **`swebench`** | **Total Wall** | **`7.2s`** | `10.7s` | **`48.6%` faster (`-3.5s`)** |

*(Both Verify and Draft execute 100% inside captured CUDA Graphs: Verify `874` ops, Draft `~105` ops, `~13.6 ms/step` combined.)*

---

### Follow-Up 42: Qwen3.5 4B Hybrid Gated DeltaNet + Full-Attention Optimization (In-Place State Donation, Coalesced Decode & Chunkwise Prefill, Float32 `D=256` GQA FlashDecoding, `FuseConv1DStep`, `ElemVM` Consumer-Sibling Merging & `Q8_1` Epilogues)

#### Motivation & Profiling Findings
Benchmarking `ggml-org/Qwen3.5-4B-GGUF:Q4_K_M` (`32` layers = `24` Gated DeltaNet linear-attention layers + `8` full GQA attention layers with `D=256`, `Float32` compute & KV cache; `1,556 MiB Q4_K` + `1,321 MiB Q8_0` weights) in `../ollame` on GSM8K (`--limit 100`, RTX 5090) showed Ollame trailing Ollama (`llama.cpp` CUDA) on decode (`301.0` vs `313.9 tok/s`, `61.8 s` vs `53.2 s` inference wall) while tying on prefill (`13,858.7` vs `13,836.5 tok/s`).

Capturing per-op Perfetto/Chrome traces (`-profile=ops`) and `GOMLX_CUDA_GRAPH_DEBUG=1` on `swebench` (`S=1024`, `kv~1024`) identified **five** distinct bottlenecks:

1. **Unnecessary CUDA Graph Staging & Uncoalesced State Access in `FusedLinearAttention`:**
   - `execFusedLinearAttentionInContext` always allocated a fresh `2.0 MiB` `stateBuf` (`48 MiB` across 24 layers) instead of reusing donated `initState` in-place. Because `recurrentState` (and `convState`) were classified as `outSourceArena` instead of `outSourceDonatedInput`, changing pointers between prompts promoted **all 48 linear state buffers (`50.25 MiB`) to `stagedInputs`** (`staged=50 direct=16 highWater=102 MiB`), triggering `~100.5 MiB/tok` of redundant `cuMemcpyDtoDAsync` (in + out) and `48` `cuMemAllocAsync` calls on every decode step.
   - `fused_linear_attn_reg_d128` loaded/stored `S[row, col]` with `lane_in_col = lane & 7` striding by `4 * Dv * 4B = 2,048 bytes` between adjacent lanes (`12.5%` coalescing efficiency = `8×` wasted cache-line traffic).
2. **`Float32` `D = 256` Missed Vectorized GQA FlashDecoding (`326 µs/step`, `40.8 µs/layer`):**
   - `exec_fused.go` gated `canGQAVec` on `headDim / vecElems <= 32`. For `Float32` (`vecElems = 4`) and Qwen3.5's `headDim = 256`, `256 / 4 = 64 > 32` fell back to scalar per-head `fused_sdpa_splitkv_f32` (`4×` redundant K/V reads across GQA=4 heads and scalar `LDG.32`).
3. **Unfused `S == 1` Causal Depthwise Conv1D & DeltaNet Gating Micro-Ops (`~550 µs/step` eager, `24` layers):**
   - Each linear-attention decode layer executed `Concatenate` (`[1, 3, 8192]` + `[1, 1, 8192]`) → `Slice` (`newConvState`) → `FusedElemVMReduce` (`ReduceSum(Mul(padded, w), 1)`) → `FusedActivation(SiLU)` as 4 separate ops (and kept `convState` non-donated).
   - `FuseActMul` (priority 90) prematurely fused `Mul(negExpA, Softplus(Add(aProj, dt_bias)))` on static `[1, 1, 32]`, blocking `FuseElementwiseSubgraphs` (priority 60) from fusing `Add → Softplus → Mul` and from combining `beta = Sigmoid(bProj)` and `logDecay` into a single launch (`3 × 24 = 72` sequential tiny launches/step).
4. **Missing `Q8_1` Producer Epilogues for Multi-Head `RMSNormGated` & `FusedGatedDense` (`56` `quant_x_to_q8_1_soa_m1` launches/step):**
   - `planLayerNormQ8Fusion` required `normSize == K && normSize % 256 == 0`, missing `RMSNormGated` (`[1, 1, 32, 128]` → `ssm_out` `K = 4096`, `24` layers).
   - `FusedGatedDense` did not emit SoA `Q8_1`, forcing `32` standalone `quant_x_to_q8_1_soa_m1` launches before `ffn_down` (`K = 9216`).
5. **Sequential Scalar FP32 Recurrence in Prefill `FusedLinearAttention` (`19.9 ms` = `35.2%` of `S=1024` prefill):**
   - Running `fused_linear_attn_reg_d128` sequentially over `t = 0..1023` took `829.2 µs/layer` (`19.90 ms` across 24 layers) on CUDA cores with four serial warp-shuffle reductions per token.

#### Optimizations Implemented

1. **Step 1 — In-Place `FusedLinearAttention` State Donation & 128-Bit Coalesced Decode Kernel (`executable.go`, `exec_linear_attn.go`, `kernels/gomlx/linear_attn.cu`, `linear_attn_test.go`):**
   - Wired `tryReuseInputLocked` in `executable.go` for `OpTypeFusedLinearAttention` so uniquely-owned/donated `InitialState` buffers are updated **in-place** (`stateBuf = reusedStateBuf`), converting all 24 `recurrentState` buffers (`48 MiB`) to `outSourceDonatedInput` (`staged: 50 → 26`, arena `highWater: 102 → 6 MiB`).
   - Added `fused_linear_attn_decode_d{32,64,128,256}` (`S <= 4`, `decayMode == 1 && hasBeta == 1`, `Dv % 4 == 0`, F32 state): `128` threads (`4` warps, `32` row-groups × `4` `float4`s = `16` contiguous `Dv` columns/block, `grid = (Hv, B, ceil(Dv/16))`), issuing 100%-coalesced 64B `LDG.128`/`STG.128` transactions with SMEM-cached normalized Q/K and safe in-place state update.
2. **Step 2 — `Float32` `D = 256` Vectorized GQA Split-KV & Direct FlashDecoding (`kernels/gomlx/fused.cu`, `exec_fused.go`):**
   - Generalized `sdpa_splitkv_gqa_vec_impl` with `int Chunks = 1` and instantiated `fused_sdpa_{splitkv,decode}_gqa_vec64_f32` (`SubLanes=32, Chunks=2`, `8` floats/lane = `MAX_D=256`, `MIN_BLOCKS=2`), sharing 128-bit K/V loads across up to 4 GQA heads.
   - Tuned `vec64_f32` split targeting to `targetWaves = 1` (`maxByKV = kvLen/32`), cutting 8-layer decode SDPA from **`326.1 µs` (`40.8 µs/layer`) → `~131 µs` (`16.4 µs/layer`)**.
3. **Step 3 — `FuseConv1DStep` Pass (Priority 65) & `ElemVM` Consumer-Sibling Merging (`internal/passes/{fuse_conv1d_step,fuse_act_mul,fuse_elem_vm,passes,fuse_elem_vm_reduce,fuse_sibling_slices}.go`, `kernels/gomlx/fused.cu`, `exec_fused.go`, `executable.go`, `builder.go`, `const_hoist.go`, `exec_cudagraph.go`, `exec_graph_fork.go`, `exec_while_graph.go`, `graph_arena.go`, `profile.go`):**
   - Added compile-time `FuseConv1DStep` matching `S == 1` `Concatenate([convState, x], axis=1)` → optional `Slice(1:K)` + `ReduceSum(Mul(padded, w), 1)` + optional `ConvertDType`/`Reshape`/`FusedActivation` (`K = 2..8`, `F32`/`F16`/`BF16`), executed by `fused_conv1d_step_vec4_f32` and `fused_conv1d_step_{f32,f16,bf16}` with **in-place `convState` and `x` donation** (dropping CUDA Graph `staged: 26 → 2`, `direct: 40 → 64`, `highWater: 6 → <1 MiB`!).
   - Guarded `FuseActMul` from absorbing `Softplus(ElemwiseOp(...))` and added a `byConsumer` sibling merge in `FuseElementwiseSubgraphs` (same-shape small static `<= 4096` or dynamic trailing `<= 256` clusters feeding the same consumer), collapsing `Sigmoid(bProj)` + `Add` + `Softplus` + `Mul` into **1 multi-output `FusedElemVM`** per layer (dropping decode graph from **`744 → 600` ops/step**).
4. **Step 4 — Multi-Row `RMSNormGated` & Parallel-Tile `FusedGatedDense` → SoA `Q8_1` Epilogues (`builder.go`, `exec_fused.go`, `executable.go`, `exec_multidense.go`, `exec_quant_repack.go`, `kernels/gomlx/quant_repack.cu`):**
   - Generalized `planLayerNormQ8Fusion` and `execFusedLayerNormInContext` (`fused_layernorm_block_q8_*`) to support multi-row `outer >= 1 && normSize % 32 == 0` when `totalElems == K`, fusing `Q8_1` emission into all 24 `RMSNormGated` layers (`ssm_out` avg `12.56 → 10.64 µs`).
   - Added `quant_mmvq_m1_repacked_gated_q8[_w8|_w16]_{q4_k,q5_k,q8_0,q4_0}` (`mmvq_m1_repacked_gated_q8_impl`) processing 2 consecutive 16-row macro-tiles (`32` outputs = 1 exact `Q8_1` block) **in parallel across 4 warp quarters** with a single `__syncthreads()` and direct warp-0 register `Q8_1` quantization, eliminating all 32 `quant_x_to_q8_1_soa_m1` launches before `ffn_down` (`ffn_down` avg `14.05 → 12.10 µs`).
5. **Step 5 — Chunkwise Parallel WY-Representation Gated DeltaNet Prefill (`kernels/gomlx/linear_attn.cu`, `exec_linear_attn.go`, `exec_cudagraph.go`, `linear_attn_test.go`):**
   - Added `execFusedLinearAttentionChunkwiseInContext` (`C = 64`, `S >= 256`, mega-segmented at `<= 16` chunks = `1024` tokens to cap scratch VRAM) combining `cuBLAS` TF32/FP32 Tensor-Core `GemmStridedBatchedEx` with 5 compact PTX kernels: register-cached `linear_attn_chunk_prep`, single-16.6-KiB-SMEM-matrix triangular inversion `linear_attn_chunk_solve_t_mask` (packing `L^T` in the upper triangle and `T = L^{-1}` in the lower triangle), `linear_attn_chunk_scale_qk_zero_o`, fused `[2C, Dk] @ S` inter-chunk recurrence (`D_c = U_c - W_c @ S` and `O_c = Q_g_c @ S` in **one GEMM reading `S` once**, skipping chunk-0 `W@S`/`Q_g@S`/`scale_state` when `!hasInitState`), `linear_attn_scale_state_f32`, and `linear_attn_chunk_store_out`.
   - Slashed 24-layer `S = 1024` `FusedLinearAttention` prefill from **`19.90 ms` (`829.2 µs/layer`) → `9.02 ms` (`375.7 µs/layer`, `2.21×` faster)**, lifting `swebench` prefill from `17,681 → 20,000 tok/s`.

#### Negative Experiments Documented & Reverted
1. **Sequential 2-Tile Loop in `mmvq_m1_repacked_gated_q8_impl`:** Computing macro-tiles `nt0` and `nt1` sequentially with 2 `__syncthreads()` per tile pair regressed `FusedGatedDense` by **`+62 µs/step`** (`641 → 703 µs`), canceling out the `ffn_down` `quant_x_to_q8_1_soa_m1` savings. Replaced with parallel 4-quarter warp execution (1 `__syncthreads()`), recovering the full gain (`swebench` decode `357.8 → 366.1 tok/s`, `dolly` `363.9 → 371.9 tok/s`).
2. **1024-Thread (`_w32`) Small-`N` (`N = 2560`, `160` CTAs) Repacked MMVQ:** Splitting `Q8_0` superblocks across 32 warps/CTA (`quant_mmvq_m1_repacked_w32_q8_0`) was completely neutral on `attn_output` (`11.11 → 11.11 µs`), and striding `Q4_K` `ffn_down` (`numSB = 36`) across 32 warps suffered `1.78×` intra-CTA tail imbalance (`4` warps doing 2 superblocks while `28` did 1). Reverted and removed unused `_w32` PTX kernels.
3. **Lowering Chunkwise Prefill Threshold Below `S = 256` (`S >= 64` / `S >= 192`):** On short `dolly` prompts (`~107–200` tokens), `2–3` chunks incurred more cuBLAS/workspace overhead than the zero-scratch `fused_linear_attn_reg_d128` kernel (`11,355 → 10,374–10,635 tok/s`). Gated strictly to `S >= 256`.

#### Step-by-Step Progression (`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`, `benchmarks/generate`, RTX 5090)

| Stage | `swebench` Prefill | `swebench` Decode | `dolly` Decode | CUDA Graph (`decode`) | Key Change |
|---|---:|---:|---:|---|---|
| Baseline | `17,681 tok/s` | `301.20 tok/s` | `320.63 tok/s` | `staged=50, HW=102 MiB` | Uncoalesced state, scalar `D=256` SDPA, unfused conv1d/g/beta, seq prefill |
| + Step 1 (`LinearAttn` donate + decode) | `18,851 tok/s` | `312.25 tok/s` (`+3.7%`) | `332.69 tok/s` (`+3.8%`) | `staged=26, HW=6 MiB` | In-place `recurrentState` + 128-bit coalesced `fused_linear_attn_decode_d*` |
| + Step 2 (`vec64_f32` GQA SDPA) | `18,858 tok/s` | `327.16 tok/s` (`+8.6%`) | `337.55 tok/s` (`+5.3%`) | `staged=26, HW=6 MiB` | `fused_sdpa_{splitkv,decode}_gqa_vec64_f32` (`D=256` `F32` GQA) |
| + Step 3 (`FuseConv1DStep` + `ElemVM`) | `18,934 tok/s` | `352.13 tok/s` (`+16.9%`) | `363.53 tok/s` (`+13.4%`) | `staged=2, HW=<1 MiB` | In-place `convState` + 4-op conv1d+SiLU fusion + `beta`/`g` `ElemVM` merge (`744 → 600` ops) |
| + Step 4 (`Q8_1` epilogues + SDPA splits) | `18,914 tok/s` | `366.12 tok/s` (`+21.6%`) | `371.87 tok/s` (`+16.0%`) | `staged=2, HW=<1 MiB` | `RMSNormGated` + parallel-tile `FusedGatedDense` → `Q8_1` (`-56` launches) + `vec64` `targetWaves=1` |
| **+ Step 5 (Chunkwise `C=64` Prefill)** | **`20,000 tok/s` (`+13.1%`)** | **`364.63–366.26 tok/s`** | **`371.77 tok/s`** | **`staged=2, HW=<1 MiB`** | `C=64` WY Tensor-Core chunkwise prefill (`19.90 → 9.02 ms`, `2.21×` faster) |

#### Authoritative End-to-End Verification (`ollame` vs `Ollama`, GSM8K `--limit 100`, `ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`, RTX 5090)

| Metric (`gsm8k`, 5-shot, `--limit 100`, `num_ctx=4096`) | Ollama (`0.40.25`, `llama.cpp` CUDA) | Ollame (`cuda`, Before) | **Ollame (`cuda`, Follow-Up 42)** | **vs Before** | **vs Ollama** |
|---|---:|---:|---:|---:|---:|
| **GSM8K Strict / Flexible** | `75.0% / 76.0%` | `83.0% / 82.0%` | **`83.0% / 83.0%`** | `+0.0 / +1.0 pp` | **`+8.0 / +7.0 pp`** |
| **Prefill (`102,942` prompt tok)** | `13,836.5 tok/s` (`7.44 s`) | `13,858.7 tok/s` (`7.43 s`) | **`16,285.0 tok/s` (`6.32 s`)** | **`+17.5%` faster** | **`+17.7%` faster** |
| **Decode** | `313.9 tok/s` (`44.05 s`) | `301.0 tok/s` (`49.76 s`) | **`368.0 tok/s` (`39.38 s`)** | **`+22.3%` faster** | **`+17.2%` faster** |
| **End-to-End Gen (tok/s)** | `259.9 tok/s` | `242.4 tok/s` | **`293.3 tok/s`** | **`+21.0%` faster** | **`+12.9%` faster** |
| **Inference Wall (100 Q)** | `53.2 s` (`13,829` tok) | `61.8 s` (`14,977` tok) | **`49.4 s` (`14,493` tok)** | **`-12.4 s` (`-20.1%`)** | **`-3.8 s` (`-7.1%` faster)** |
| **Latency (mean / p50 / p95)** | `0.53 s / 0.48 s / 0.95 s` | `0.62 s / 0.57 s / 1.15 s` | **`0.49 s / 0.48 s / 0.80 s`** | **`-20% / -16% / -30%`** | **`-7% / -1% / -16%`** |

*(Verified with `CGO_ENABLED=0 go test ./...` and `go test -race ./...`, including `TestFusedLinearAttentionAllDimsAndCUDAGraph` decode/chunkwise parity tests and `TestFuseConv1DStepAndGatedDeltaNetFusions`.)*

---

### Follow-Up 43: Gemma 4 E2B (BF16) Correctness, `D=512` FlashDecoding, Pure-PTX Half GEMV, Scaled Sandwich/MulGate/QKVPrep Fusions, Zero-Copy Tied/Merged VRAM & $O(N \log N)$ BPE Tokenization (2026-12-25)

#### Baseline & Root-Cause Profiling (`google/gemma-4-E2B-it`, BF16 SafeTensors, RTX 5090, GSM8K `--limit 100`)
Comparing `ollame` (`GOMLX_BACKEND=cuda`) against Ollama (`0.40.25`, `gemma4:e2b-it-bf16`) on GSM8K 5-shot (`--limit 100`, `num_ctx=4096`, `raw=true`, greedy):
- **Ollama baseline**: GSM8K **`47.0% / 50.0%`** (6 truncated), Prefill **`27,764.8 tok/s`** (`3.69 s`), Decode **`245.2 tok/s`** (`53.31 s`), E2E Gen **`227.3 tok/s`**, Inference Wall **`57.5 s`**, Peak VRAM `6,829 MiB` (Ollama keeps the `4.48 GiB` PLE embedding table in CPU RAM).
- **Ollame initial baseline**: GSM8K **`15.0% / 17.0%`** (22 truncated), Prefill **`24,646.4 tok/s`** (`4.16 s`), Decode **`44.5 tok/s`** (`368.84 s`), E2E Gen **`42.4 tok/s`**, Inference Wall **`386.8 s`**, Peak VRAM `13,075 MiB` fresh load (`31,699 MiB` in dirty multi-model server run).

Profiling traced the correctness, decode, prefill, VRAM, and wall-time gaps to **six distinct root causes** across `ollame`, `gomlx`, `go-huggingface`, and `compute-cuda`:
1. **Missing BOS token on `raw=true` (`ollame`)**: `google/gemma-4-E2B-it`'s `tokenizer.json` `TemplateProcessing` post-processor does not insert `<bos>` (ID `2`), whereas Ollama prepends BOS on raw completions.
2. **Sliding-window ring-buffer overwrite & 24,576-op prefill DUS loop (`gomlx`)**: When `promptLen > slidingWindow` (`~1,025 > 512`), `KVCache.Update` overwrote slots `0..511` *before* attention ran (corrupting queries in the same chunk and KV-shared layers `15..34`), emitted 1,024 per-token `DynamicUpdateSlice` ops (`768 FusedDUSChain`, `4.1 ms` + `685 ms` JIT compile), and forced `nextPrefillChunkEnd` to split 1,025-token prompts into 3 prefill chunks (`512 + 512 + 1`).
3. **Global `headDim = 512` SDPA scalar fallback (`compute-cuda`, 74.4% of decode)**: Gemma 4's 7 global attention layers (`layers 4, 9, 14, 19, 24, 29, 34`) use `headDim = 512`, exceeding the `headDim <= 256` cap in `exec_fused.go`, falling back to scalar 8-CTA `fused_sdpa_bf16` (**`2,190 µs/layer × 7 = 15.33 ms / 21.05 ms`**).
4. **BF16 `M=1` GEMV small-N overhead & per-layer launch count (`compute-cuda`, 862 ops/step)**: BF16 decode projections ran through `cuBLASLt` + separate `fused_glu_act` / `fused_split_multi` kernels, while `layer_scalar` broke sandwich-norm fusion (`35 Mul + 35 FusedLayerNorm`), `ple_gate * perLayerInput` emitted 35 extra `Mul` ops, and `FusedQKVPrep` missed `D=512` global layers, scaleless `v_norm` (`15` layers), and Q-only KV-shared layers (`20` layers).
5. **Duplicated VRAM (`+3.55 GiB`) & slow CPU transpose on load (`go-huggingface`, `gomlx`, `compute-cuda`)**: `tieEmbeddings` CPU-transposed and duplicated `/token_embed/embeddings` into `/output/dense/weights` (`+768 MiB` VRAM, `+1.5 s` load); unused `layers.15..34.self_attn.{k_proj,v_proj,k_norm}` tensors were loaded (`+40 MiB`); and `FuseSiblingDense` duplicated BF16 `gate+up` and `Q+K+V` weights into `mergedWeights` (`+2.74 GiB` VRAM).
6. **$O(N^2)$ BPE tokenization (`go-huggingface`, `259 ms/prompt` = `+13.7 s` across 100 Q)**: Gemma 4 runs BPE on the entire prompt without a whitespace pre-tokenizer (`~4,464` runes), so `bpeTokenizeWithSpans` executed ~7M `a + " " + b` string allocations and slice copies per prompt.

#### Optimizations Implemented
1. **Step 1 — Raw-Mode BOS & Single-Pass Sliding-Window Prefill (`ollame/internal/engine/llm_runner.go`, `gomlx/ml/layers/attention/kvcache/kvcache.go`, `gomlx/ml/zoo/transformer/{transformer,gated_deltanet}.go`, `gomlx/ml/zoo/transformer/generate/{options,generate}.go`):**
   - Prepended `BOSPrefix`'s token ID in `LLMRunner.encodePrompt` when `raw && r.template.BOSPrefix != ""` and absent at `ids[0]`.
   - Added `KVCache.updateRingBufferGather` (single exact `GatherAxis` ring-buffer update for any `position >= 0` and static/dynamic `S >= 1` when `SinkPositions == 0`), `ConvertToCacheLayout`, and `BuildConcatAttentionMask`.
   - Updated `buildCachedAttention` to attend directly on unwrapped `keyProjected/valueProjected` at `position == 0` (sharing the `[B, S, S]` causal+sliding mask in `forwardPassCache` across all 28 local layers and folding `options.SeqLen` into it) or on `Concatenate([prevK, nextK])` at `position > 0` before updating the ring buffer, populated `sharedKVs` for KV-shared layers even when `cache != nil`, and removed `localCap` chunking/dynamic-shape restrictions when `SinkPositions == 0`.
   - Lifted 20Q GSM8K accuracy **`0% → 45.0% / 55.0%`** and prefill **`18,625 → 31,164 tok/s`** (single dynamic pass).
2. **Step 2 — `headDim = 512` FP16/BF16 FlashDecoding (`kernels/gomlx/fused.cu`, `exec_fused.go`, `sdpa_decode_test.go`):**
   - Instantiated `fused_sdpa_{splitkv,decode}_gqa_vec64_{f16,bf16}` (`SubLanes=32, Chunks=2, VEC=8, MAX_D=512`, `WOUT_HEADS=1`, 16,448 B SMEM, 0 spills, 128 regs), widened `sdpa_splitkv_reduce_impl` `s_wpart[4][512]`, and raised the half-precision FlashDecoding cap to `headDim <= 512`.
   - Cut global `D=512` SDPA **`2,190 → 20.2 µs/layer`** (**`108.4×` faster**, `15.33 → 0.141 ms`), lifting 20Q decode **`49.6 → 227.7 tok/s`**.
3. **Step 3A & 3D — Pure-PTX 128-Bit FP16/BF16 `M=1` GEMV Kernels (`kernels/gomlx/fused.cu`, `exec_fused.go`, `exec_multidense.go`):**
   - Added zero-spill 128-bit `uint4` (8-element) `M=1` GEMV kernels (`fused_half_gemv_m1_{r1,r2,k2_r1,k4_r1,k4_r2,k8_r1,gated,gated_r1,multi,multi_k2}_{f16,bf16}` with 2× K-unrolling, matching `k8_r1` to wide-K `down_proj`/`global o_proj`, `k4_r1` to `local o_proj`/`ple_gate`, `k2_r1`/`multi_k2` to `K=1536` `K_vec=192=3*64` zero-tail-waste `q_proj`/`QKV`, `gated_r1` to `halfDim <= 8192`, and `gated` to `halfDim > 8192`), saturating RTX 5090 GDDR7 at **`~1,685 GB/s`** with zero `mergedBuf` / `fused_glu_act` / `fused_split_multi` overhead.
   - Lifted 20Q decode **`227.7 → 248.0 tok/s`**.
4. **Step 3B — Scaled Sandwich-Norm (`layer_scalar`) & `FusedDense` `HasMulGate` (`ple_gate * perLayerInput`) Fusions (`internal/passes/{passes,fuse_layernorm_residual,fuse_dense_bias_act}.go`, `kernels/gomlx/fused.cu`, `exec_fused.go`, `executable.go`):**
   - Added Step 4b in `FuseLayerNormResidual` (`HasResScale`) fusing `post_per_layer_input_norm + residual + Mul(layer_scalar) + next_input_norm` into `layernorm_sandwich_block_vec_impl` (`-70` launches/step), and Step 5 in `FuseDenseBiasAct` (`HasMulGate`) folding `Mul(FusedDense, gate)` / `FusedActMul(act, FusedDense, gate)` directly into `fused_half_gemv_m1*` (`-35` launches/step; total `862 → 757` ops/step, 20Q decode **`248.0 → 254.4 tok/s`**).
5. **Step 3C — `FusedQKVPrep` `D=512`, Scaleless `HasVNorm` & Q-Only KV-Shared Pass (`internal/ptx/fused_specs.go`, `kernels/gomlx/fused.cu`, `internal/passes/fuse_qkv_prep.go`, `exec_rope.go`, `executable.go`):**
   - Templated `qkv_prep_impl<..., MaxHalfK>` (`fused_qkv_prep[_scatter]_d512_{f32,f16,bf16}`, `headDim <= 512`, 0 spills), added scaleless V RMSNorm (`QKVPrepFlagHasVNorm`), and added Pass 4 (ordered after Pass 3 K-only DUS) fusing standalone Q-only `q_norm + RoPE(Q)` for KV-shared layers `15..34`.
   - Fused **`35 / 35`** layers into `FusedQKVPrep` (`0` remaining `FusedRoPE`, `DynamicUpdateSlice`, or `q/k/v_norm` ops; `757 → 666` ops/step; eager trace `5.543 → 5.355 ms`).
6. **Step 4 — Zero-Copy Tied Embeddings, Unused KV-Shared Weight Skipping & Zero-Copy FP16/BF16 `FusedGatedDense`/`FusedMultiDense` (`gomlx/ml/zoo/transformer/transformer.go`, `go-huggingface/models/transformer/{model,transformer}.go`, `compute-cuda/{internal/ptx/fused_specs.go,kernels/gomlx/fused.cu,exec_multidense.go,executable.go}`):**
   - Added `transformer.Model.WithTieWordEmbeddings(true)` so `LogitsFromEmbeddings` reuses `/token_embed/embeddings` directly (`DenseLayoutOutputsInput`) with zero duplication and zero CPU transpose (`-768 MiB` VRAM, `-1.5 s` host RAM & load time; `lm_head` holds **`478.0 µs` = `1,685 GB/s`** via `fused_half_gemv_m1_r2_bf16`).
   - Skipped loading unused `layers.{N}.self_attn.{k_proj,v_proj,k_norm}` tensors for KV-shared layers (`-40 MiB`).
   - Made FP16/BF16 `DenseLayoutOutputsInput` `FusedGatedDense` and `FusedMultiDense` zero-copy (`wg_vec`/`wu_vec` separate pointers and `HalfMultiDenseArgs.WPtrs[4]` for `M=1`; separate `cuBLASLt` GEMMs + `FusedActMul` for `M > 1`), eliminating `mergedWeights` duplication (`-2.74 GiB` VRAM).
   - Cut fresh `nvidia-smi` VRAM **`13,075 → 10,163 MiB` (`-2,912 MiB`)** and cold server load **`3.69 s → 1.73 s` (`2.13×` faster; `4.56×` vs initial `7.89 s`)**.
7. **Step 5 — $O(N \log N)$ Heap + Doubly-Linked-List BPE Tokenization (`go-huggingface/tokenizers/hftokenizer/{types,hftokenizer,tokenize}.go`):**
   - Replaced `map[string]int` (`a + " " + b`) and $O(N^2)$ slice reallocation in `bpeTokenizeWithSpans` with `map[bpePair]int`, zero-allocation substring merges (`text[startByte:endByte]`), an in-place fast path for `<= 16` runes, and a versioned doubly-linked-list + typed binary min-heap (tie-breaking on `left` index for exact merge parity) for long strings.
   - Slashed 4,464-char Gemma 4 prompt encoding **`259 ms → 1.17 ms` (`221×` faster)**, removing **`12.7 s`** of pure CPU overhead from the 100-question GSM8K wall time (`66.2 s → 53.5 s`).

#### Negative Experiments Documented & Reverted
1. **Single-Stage Direct-Out SDPA for `kvLen <= 512` (`exec_fused.go`):** Raising the `SplitKV` threshold from `kvLen >= 256` to `kvLen > 512` eliminated 28 Stage-2 reduce launches on Gemma 4's local sliding-window layers, but regressed local `D=256, kvLen=512` SDPA **`6.4×`** (`10.9 → 69.8 µs/layer`, total SDPA `0.448 → 2.111 ms`) because `totalGroups = 2` (`8` Q heads / `4` per group) only occupied 2 of 170 SMs. Reverted to `kvLen >= 256`.
2. **Using `gated_r1` (1 row/warp) for `halfDim = 12288` (`exec_multidense.go`):** Switching `halfDim = 12288` from 2 rows/warp (`gated`, 6,144 warps) to 1 row/warp (`gated_r1`, 12,288 warps) doubled `x` reads without adding SM occupancy past 36–48 warps/SM, slightly regressing `FusedGatedDense` (`1.365 → 1.374 ms`). Capped `gated_r1` to `halfDim <= 8192` (giving `1.359 ms`).

#### Step-by-Step Progression (`google/gemma-4-E2B-it`, BF16, `ollame` GSM8K, RTX 5090)

| Stage | GSM8K Strict / Flex | Prefill (tok/s) | Decode (tok/s) | Peak VRAM | Cold Load | Key Change |
|---|---:|---:|---:|---:|---:|---|
| Baseline (100Q) | `15.0% / 17.0%` | `24,646.4` | `44.5` | `13,075 MiB`* | `7.89 s` | Missing raw BOS, ring overwrite, scalar `D=512` SDPA |
| + Step 1 (20Q, BOS + Ring Gather) | `45.0% / 55.0%` | `31,164` | `49.6` | `13,075 MiB` | `3.67 s` | Raw BOS + single-pass unwrapped/gather local prefill |
| + Step 2 (20Q, `D=512` FlashDecode) | `45.0% / 50.0%` | `31,448` | `227.7` | `13,075 MiB` | `3.67 s` | `vec64_{f16,bf16}` (`D=512` SDPA `2,190 → 20.2 µs`, `108×`) |
| + Step 3A (20Q, Pure-PTX Half GEMV) | `45.0% / 50.0%` | `31,304` | `248.0` | `13,075 MiB` | `3.67 s` | `fused_half_gemv_m1_{r1,r2,k4,gated,multi}` |
| + Step 3B (20Q, Sandwich+MulGate) | `45.0% / 55.0%` | `31,475` | `254.4` | `13,075 MiB` | `3.67 s` | `HasResScale` + `HasMulGate` (`862 → 757` ops/step) |
| + Step 3C/3D (20Q, QKVPrep + `k8`/`k2`) | `50.0% / 55.0%` | `31,543` | `256.2` | `13,075 MiB` | `3.69 s` | 35/35 `FusedQKVPrep` (`757 → 666` ops) + `k8_r1`/`k2_r1`/`multi_k2` |
| + Step 4 (20Q, Zero-Copy Tied+Merged) | `45.0% / 50.0%` | `30,773` | `256.1` | **`10,163 MiB`** | **`1.95 s`** | Tied `lm_head` + skip unused KV + zero-copy gated/multi (`-2.84 GiB`) |
| **+ Step 5 (100Q, $O(N\log N)$ BPE)** | **`49.0% / 52.0%`** | **`33,379.7`** | **`255.8`** | **`10,163 MiB`** | **`1.73 s`** | Heap+DLL BPE (`259 → 1.17 ms`, `infer_wall` `66.2 → 53.5 s`) |

*\*Initial multi-model server run reported `31,699 MiB` due to mempool residue from Muse Glimmer 30B; isolated fresh Gemma 4 load was `13,075 MiB`.*

#### Authoritative End-to-End Verification (`ollame` vs `Ollama`, GSM8K `--limit 100`, `google/gemma-4-E2B-it` BF16, RTX 5090)

| Metric (`gsm8k`, 5-shot, `--limit 100`, `num_ctx=4096`) | Ollama (`0.40.25`, `gemma4:e2b-it-bf16`) | Ollame (`cuda`, Before) | **Ollame (`cuda`, Follow-Up 43)** | **vs Before** | **vs Ollama** |
|---|---:|---:|---:|---:|---:|
| **GSM8K Strict / Flexible** | `47.0% / 50.0%` | `15.0% / 17.0%` | **`49.0% / 52.0%`** | **`+34.0 / +35.0 pp`** | **`+2.0 / +2.0 pp`** |
| **Truncated at `max_gen_toks=512`** | `6 / 100` | `22 / 100` | **`6 / 100`** | `-16` | parity |
| **Prefill (`102,569` prompt tok)** | `27,764.8 tok/s` (`3.69 s`) | `24,646.4 tok/s` (`4.16 s`) | **`33,379.7 tok/s` (`3.07 s`)** | **`+35.4%` faster** | **`+20.2%` faster** |
| **Decode** | `245.2 tok/s` (`53.31 s`) | `44.5 tok/s` (`368.84 s`) | **`255.8 tok/s` (`49.41 s`)** | **`5.75×` faster** | **`+4.3%` faster** |
| **End-to-End Gen (tok/s)** | `227.3 tok/s` | `42.4 tok/s` | **`236.3 tok/s`** | **`5.57×` faster** | **`+4.0%` faster** |
| **Inference Wall (100 Q)** | `57.5 s` | `386.8 s` | **`53.5 s`** | **`7.23×` faster** | **`-4.0 s` (`-7.0%` faster)** |
| **Latency (mean / p50 / p95)** | — | `3.87 s / 1.51 s / 13.24 s` | **`0.53 s / 0.43 s / 2.06 s`** | **`7.23×` faster** | — |
| **Cold Warmup / Load** | — | `8.27 s / 7.89 s` | **`2.30 s / 1.73 s`** | **`4.56×` faster load** | — |
| **Peak GPU VRAM** | `6,829 MiB` (CPU PLE) | `13,075 MiB` fresh | **`10,163 MiB`** (`8.62 GiB` weights) | **`-2,912 MiB`** | All weights resident on GPU |

*(Verified with `CGO_ENABLED=0 go test ./...` and `go test -race ./...` in `compute-cuda`, plus unit tests in `gomlx`, `go-huggingface`, and `ollame`.)*

---

### Follow-Up 44 (2026-12-27): NVIDIA Nemotron-Labs Dory2.0 4B (`Relu2`, Constant-Dense Hoisting & AdaLN Pre-Folding, BF16 Tensor-Core Chunkwise Linear Attention, `RMSNormGatedGroup`, 6-Way Half Multi-Dense, Native 1D Depthwise Conv+SiLU, Half GEMV Tuning & `FusedConv1DStep` `vec8`+Concat3)

#### Baseline & Root-Cause Profiling (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`, BF16, RTX 5090)
Dory2.0 4B is a looped hybrid transformer (`52` physical layers with `K = 4` recurrent loops over 24 core layers = **124 effective layers**: `56` Gated Delta Product (GDP) linear-attention layers with `Hk=8, Hv=96` (`12×` GVA), `Dk=64, Dv=32`, `num_householder=3` (`S_virt = 3*S`), `conv_kernel=4`; `15` NoPE GQA full-attention layers (`24Q/8KV, D=128`); `53` `Relu2` (`SquaredRelu`) MLPs (`3072 ↔ 12288`); plus `110` loop-conditioned AdaLN + rank-256 low-rank adapters). Every decode step streams **`~16.03 GB`** of BF16 weights (placing RTX 5090's ~`1,550–1,650 GB/s` practical HBM roofline around `~93 tok/s`).

Baseline measurements on RTX 5090 (`sm_120`, 170 SMs, CUDA 13.5):
- **`ollame` GSM8K (`--limit 3`, `cached_toks=0`)**: GSM8K `66.7% / 66.7%`, Prefill **`4,802.7 tok/s`**, Decode **`71.6 tok/s`**, `infer_wall=3.5 s` (`eval_toks=199`), Peak VRAM **`9,689 MiB`**, Load `1.85 s`.
- **`ollame` GSM8K (`--limit 5`, `cached_toks=0`)**: GSM8K **`80.0% / 80.0%`**, Prefill **`4,890.0 tok/s`**, Decode **`72.0 tok/s`**, `infer_wall=6.0 s` (`eval_toks=345`), Peak VRAM **`9,689 MiB`**, Load `1.83 s`.
- **`hf-generate` `swebench` 1024-tok warm prefill**: GPU **`194.28 ms`** (`TTFT = 203.7 ms`, **`5,027.6 tok/s`**): `FusedDense` 651 calls (`85.32 ms`, 43.9%), `FusedLinearAttention` 56 calls (`84.13 ms`, 43.3%, **`1,502 µs/layer`**), `ConvertDType` 519 (`4.30 ms`), `Add` 509 (`3.85 ms`), `FusedActivation` 224 (`3.22 ms`), `ConvGeneral` 168 (`3.20 ms`).
- **Eager decode per-step profile (`GOMLX_OP_PROFILE=1`)**: `18.63 ms` eager (`13.9 ms` CUDA Graph): `FusedDense` 651 calls (`12.76 ms`), `Add` 339 (`1.41 ms`), `FusedLayerNorm` 184 (`0.89 ms`), `Mul` 169 (`0.66 ms`), `Concatenate` 168 (`0.55 ms`), `FusedActivation` 112 (`0.53 ms`), `ConvertDType` 112 (`0.52 ms`), `FusedLinearAttention` 56 (`0.39 ms`).

Profiling identified six primary bottlenecks across prefill and decode:
1. **Missing `ActivationRelu2` (`SquaredRelu`) support**: Dory2.0's 53 MLPs fell back to decomposed `Max(0, x)^2` instead of fusing `Relu2` into `FusedDense`, `FusedActivation`, `ElemVM`, `Conv`, and quantized kernels.
2. **461 unhoisted pure-constant conditioning `FusedDense`s & AdaLN affine ops**: Loop-conditioning projections (`gamma_head`, `beta_head`, `gate_head`, `adapter_gate`) depended purely on compile-time constants (`loop_emb`), yet ran at runtime every step and left 334 trailing `Add`/`Mul` AdaLN ops unfused (`FusedLayerNorm -> Mul(scale) -> Add(shift)`).
3. **Chunkwise `FusedLinearAttention` prefill (`1,585 µs/layer` = 43.3% of prefill)**: At `S_virt = 3072, Hk=8, Hv=96, Dk=64, Dv=32`, the original FP32 chunkwise path ignored `12×` K-head sharing (running `KK`/`QK` GEMMs on all 96 V-heads), used a 1-warp serial triangular solve, ran a separate `scaleQK` launch (`213 µs`), and executed `7.recur` (`462 µs`) + `8.AttnD` (`75 µs`) + `9.store` (`27 µs`) as separate FP32 cuBLAS/PTX launches across 3 segments.
4. **Unfused GDP `RMSNormGatedGroup`, 4-way cap on `HalfMultiDenseArgs`, & F32-wrapped 1D depthwise `ConvGeneral`**: Each of 56 GDP layers ran 7–8 separate ops for `RMSNormGatedGroup` (`BF16 -> F32 -> SiLU -> Mul -> Reshape -> RMSNorm -> Reshape -> Mul(w) -> BF16`), split its 6 sibling projections (`v,k,q,z,b,a`) into 4-way + 2-way launches, and cast 168 1D depthwise convs (`BF16 -> F32 -> Conv -> BF16 -> SiLU`) through FP32.
5. **Suboptimal `M=1` BF16 GEMV dispatch & scalar `FusedConv1DStep` + `Concatenate(v,k,q)`**: `MLP down_proj` (`K=12288, N=3072`) and `out_proj`/`o_proj` (`3072×3072`) missed `k8_r1`/`k4_r1`, `MLP up_proj` (`3072×12288`) ran `r2` instead of `k4_r1`, `GDP 6-way` (`TotalOut=14720`) missed `multi_k2` due to an `8192` cap, and 56 `FusedConv1DStep` layers ran scalar BF16 behind 56 separate `Concatenate([v,k,q], axis=2)` launches.

#### Optimizations Implemented
1. **Step 1 — First-Class `compute.ActivationRelu2` (`ActivationSquaredRelu`) (`ops_fused.go`, `internal/ptx/elem_vm_specs.go`, `internal/passes/{elem_vm_ops,fuse_conv_bias_act,fuse_conv1d_step}.go`, `kernels/gomlx/{fused.cu,conv_epilogue.cuh,elem_vm_core.cuh,quant*.cu}`):**
   - Wired `ActivationRelu2` forward & VJP (both `use_y=0` and `use_y=1`), vectorized `apply_act_vec_f32`, `glu_act_vec8_half_impl`, `fused_half_gemv_m1*`, `VMOpRelu2 = 37`, Conv epilogues, and all quantized kernels.
   - GSM8K `--limit 5`: Prefill `4,890.0 → 4,996.6 tok/s` (`+2.2%`), Decode `72.0 → 72.7 tok/s` (`+1.0%`), `infer_wall=5.9 s`, VRAM `9,689 MiB`, `80.0% / 80.0%`.
2. **Step 2 — Pure-Constant `FusedDense`/`DotGeneral` Hoisting, AdaLN `HasGammaScale` Pre-Folding & `preFoldScaledDenseLocked` Guard (`internal/passes/{passes,fuse_sibling_dense,fuse_layernorm_residual}.go`, `exec_dense_epilogue.go`, `builder.go`, `executable.go`, `exec_cudagraph.go`, `exec_fused.go`, `graph_arena.go`):**
   - Added `OpTypeFusedDense`/`OpTypeDotGeneral` to `IsPureConstExprOp` and skipped `isConstExpr` nodes in `FuseSiblingDense` so all 461 pure-constant loop-conditioning projections hoist cleanly at compile time (`FusedDense` calls/step `651 → 529`).
   - Extended `FuseLayerNormResidual` Section 0 to fold `FusedLayerNorm(x, constGamma) -> Mul(constScale) [-> Add(constShift)]` into `FusedLayerNorm(HasGamma=true, HasGammaScale=true, HasBeta=...)` with compile-time `gamma * scale` pre-folding (`cf.scaledNormGamma`, handling mixed F32/BF16 dtypes), slashing decode `Add` calls **`339 → 5`** (`1.41 → 0.03 ms`) and `Mul` calls `169 → 116`.
   - Guarded `preFoldScaledDenseLocked` on shared/large weights (`wUses > 1 || wBytes > 8 MiB || total > 64 MiB`) so Dory2.0's recurrent shared weights are never duplicated in VRAM.
   - GSM8K `--limit 5`: **Decode `72.7 → 79.1 tok/s` (`+9.9%` vs baseline)**, Prefill `4,996.6 → 5,057.7 tok/s`, **VRAM `9,689 → 9,615 MiB` (`-74 MiB`)**, `80.0% / 80.0%`.
3. **Step 3 — Chunkwise `FusedLinearAttention` Prefill: K-Head Sharing, Parallel `4×(16×16)` Solve & `compute_80` Tensor-Core Fused Steps 7+8+9 (`kernels/gomlx/{linear_attn.cu,linear_attn_tc.cu}`, `internal/ptx/registry.go`, `scripts/build_kernels.sh`, `exec_linear_attn.go`, `exec_cudagraph.go`):**
   - Added K-head-shared `linear_attn_chunk_prep_k` (`12×` reduction on `KK`/`QK` GEMMs: `147 → 25 µs`), parallel `4×(16×16)` unit lower-triangular inversion `linear_attn_chunk_solve_t_mask_shared[_bf16]`, eliminated Step 5 (`scaleQK`, `213 → 0 µs`), and added lazy-loaded `compute_80` `ptx.ModuleLinearAttnTC` fusing Steps `7a+7b+8+9+7c` into a single Tensor-Core kernel with full FP32 recurrent state `S`.
   - **Step 3a (TF32 `mma.sync.m16n8k8.tf32`)**: `1,585 → 804 µs/layer`; GSM8K `--limit 5` Prefill **`5,057.7 → 6,230.1 tok/s`**, VRAM `9,615 → 9,519 MiB`.
   - **Step 3b (BF16 V-head intermediates + `mma.sync.m16n8k16.bf16`, `maxSegChunks=48` = 1 segment for `S=3072`)**: `804 → 586 µs/layer` (`2.70×` faster); GSM8K `--limit 5` Prefill **`6,230.1 → 6,745.4 tok/s` (`+37.9%` vs baseline)**, **VRAM `9,519 → 9,455 MiB` (`-234 MiB`)**, `80.0% / 80.0%`.
4. **Step 4 — `RMSNormGatedGroup` (`LayerNormResidualPreSiLUGateGroup`), 6-Way Zero-Copy Half `FusedMultiDense` & Native Half 1D Depthwise `ConvGeneral+SiLU` (`internal/passes/{passes,fuse_layernorm_residual,fuse_sibling_dense,fuse_conv_bias_act}.go`, `internal/ptx/{fused_specs,conv_specs}.go`, `const_hoist.go`, `exec_{fused,multidense,conv}.go`, `kernels/gomlx/{fused,conv_pool_bn}.cu`):**
   - **4A**: Added zero-SMEM, zero-barrier warp-per-group `fused_layernorm_pre_silu_gate_group_{f32,f16,bf16}` (128-bit `uint4`/`float4` fast path for `group_size <= 512` + `gamma_is_f32` support) fusing all 7–8 ops of `RMSNormGatedGroup` (`norm_before_gate=false`) into 1 kernel (`-112` `ConvertDType`, `-56` `FusedActivation`, `-56` `Mul` per step).
   - **4B**: Widened `MaxHalfMultiDenseSiblings` and `HalfMultiDenseArgs` / `FusedHalfMultiOut` from `4 → 6`, collapsing all 6 GDP projections (`v,k,q,z,b,a`) into 1 zero-copy launch (`FusedDense` calls/step `529 → 473`).
   - **4C**: Unwrapped half-precision 1D depthwise `ConvGeneral` FP32 sandwiches (`BF16/F16 -> F32 -> Conv1D -> BF16/F16`) and fused `Conv1DDepthwiseSpec.Act` into `conv1d_depthwise[_vec*]_{f32,f64,f16,bf16}` (cutting 168-conv + SiLU prefill time `6.42 → 2.09 ms`, `3.07×` faster).
   - GSM8K `--limit 5`: **Decode `79.0 → 81.6 tok/s`**, **Prefill `6,745.4 → 6,985.0 tok/s`**, `infer_wall=5.1 s`, `80.0% / 80.0%`.
5. **Step 5 — Dynamic-Shape `RMSNormGatedGroup` Rewiring + Packed-SMEM/Factorized-Exp Solve & `cp.async` Double-Buffered BF16 Tensor-Core Linear Attention (`internal/passes/fuse_layernorm_residual.go`, `kernels/gomlx/{linear_attn,linear_attn_tc}.cu`):**
   - **5A**: Allowed `DynamicDimensionSize` consumers on `gatedNode`/`unGrouped`/`wMul` in `FuseLayerNormResidual` Section 3b (rewiring them to `xSrc`) and used `ShapesMatchForBinaryFusion`, enabling all 56 `RMSNormGatedGroup` layers to fuse in dynamic-shape prefill too (`ConvertDType` prefill `2.65 → 0.59 ms`).
   - **5B**: Packed strictly-lower `L` (upper triangle) and lower-triangular `T` (lower triangle) into a single `s_M[64][65]` matrix (`33.8 → 17.2 KiB` SMEM, `__launch_bounds__(256, 4)`), replaced `2,016` per-chunk `__expf` calls with shifted factorized `s_ep[row] * s_em[col]` (`128 __expf`s, exact overflow fallback), skipped upper-triangle global reads, and vectorized global I/O (`float4`/`uint2`).
   - **5C**: Double-buffered `s_W[2][64][72]` with `cp.async.cg.shared.global` in `linear_attn_chunk_recur_out_tc_bf16_d64_vt16` to overlap `Attn[c]` behind `7a+7b` MMAs and `W_neg[c+1]` behind `7c` MMA, precomputed `s_eg`/`s_ed` once per chunk (`128` vs `2,048` `__expf`s), and packed BF16/FP16 output stores (`uint32_t`).
   - Cut 56-layer `FusedLinearAttention` prefill **`32.84 → 27.03 ms`** (`586 → 482.7 µs/layer`, **`3.11×` faster** than baseline `84.13 ms`), lifting `swebench` 1024-tok warm prefill **`137.5 → 128.5 ms` (`7,967.6 tok/s`, `+58.5%`)** and GSM8K `--limit 5` prefill **`6,985.0 → 7,353.7 tok/s`**.
6. **Step 6 — Cold-HBM `M=1` Half GEMV Dispatch Tuning & `FusedConv1DStep` `vec8` + 3-Input `Concatenate` Absorption (`exec_{fused,multidense}.go`, `internal/passes/fuse_conv1d_step.go`, `executable.go`, `kernels/gomlx/fused.cu`):**
   - **6A**: Cold-HBM microbenchmarks (`>256 MB` slab rotation on RTX 5090) showed `k8_r1` wins on `MLP down_proj` (`12288×3072`: `49.74 → 46.09 µs`, `1,638 GB/s`) and `Adapter down` (`3072×256`: `2.57 → 2.36 µs`), `k4_r1` wins on `MLP up_proj` (`3072×12288`: `47.18 → 46.18 µs`, `1,635 GB/s`), `out_proj` (`3072×3072`), and `lm_head` (`477.45 → 473.45 µs`, `1,701 GB/s`), and `multi_k2` beats `multi_r2` on `GDP 6-way` (`TotalOut=14720`: `56.82 → 54.91 µs`, `1,647 GB/s`). Updated dispatch thresholds in `exec_fused.go` and `exec_multidense.go` (`-0.40 ms/tok` across 453 GEMVs).
   - **6B**: Added 128-bit `uint4` (`vec8`) kernels `fused_conv1d_step_vec8_{bf16,f16}` and extended `FuseConv1DStep` to absorb single-consumer 2/3-input `Concatenate([v, k, q], axis=2)` inputs directly (`XConcatCount`), eliminating all 56 `Concatenate(v,k,q)` launches per token (`Concatenate` calls `168 → 112`).
   - GSM8K `--limit 5`: **Decode `81.7 → 84.3 tok/s` (`+17.1%` vs baseline, ~91% of RTX 5090's 16 GB/tok HBM ceiling)**, **Prefill `7,429.6 tok/s` (`+51.9%`)**, `infer_wall = 4.9 s` (`-18.3%`), VRAM **`9,455 MiB` (`-234 MiB`)**, `80.0% / 80.0%`.

#### Negative Experiments Documented & Reverted
1. **SIMT register-resident `linear_attn_chunk_recur_d64_vt16` (`kernels/gomlx/linear_attn.cu`):** Fusing Steps `7a+7b+7c` with 1D SIMT thread tiling (`192 CTAs × 4 warps`) regressed Step 7 from `462 → 568 µs` because 8 FMAs per 9 SMEM loads left it LDS-throughput-bound at low warp occupancy. Replaced with `mma.sync` Tensor-Core `linear_attn_chunk_recur_out_tc[_bf16]_d64_vt16` and removed the dead SIMT kernel.
2. **Single-CTA-per-head `linear_attn_chunk_recur_out_tc_d64_v32` (`96 CTAs`):** Keeping all `Dv = 32` columns in one CTA left 74 of 170 SMs idle and doubled per-CTA serial MMA work, regressing Steps 7+8+9 from `295 → 354 µs` vs `vt16` (`192 CTAs`). Reverted to `vt16`.
3. **8-column-tile TF32 `linear_attn_chunk_recur_out_tc_d64_vt8` (`384 CTAs`) for `Dv = 32`:** Measured `298 µs` vs `vt16`'s `295 µs` — 4× redundant `w_neg`/`qk_attn` DRAM reads offset the occupancy gain (kept only for `Dv % 16 != 0 && Dv % 8 == 0` shapes).

#### Step-by-Step Progression (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`, BF16, `ollame` GSM8K `--limit 5`, RTX 5090)

| Stage | GSM8K Strict / Flex | Prefill (tok/s) | Decode (tok/s) | Infer Wall | Peak VRAM | Key Change |
|---|---:|---:|---:|---:|---:|---|
| Baseline (`--limit 5`) | `80.0% / 80.0%` | `4,890.0` | `72.0` | `6.0 s` | `9,689 MiB` | Initial Dory2.0 baseline (`swebench` 1024-tok: `5,027.6 tok/s`) |
| + Step 1 (`ActivationRelu2`) | `80.0% / 80.0%` | `4,996.6` | `72.7` | `5.9 s` | `9,689 MiB` | First-class `Relu2` across FusedDense/ElemVM/Conv/Quant |
| + Step 2 (Const-Dense + AdaLN) | `80.0% / 80.0%` | `5,057.7` | `79.1` | `5.6 s` | `9,615 MiB` | Hoist 461 const `FusedDense` + pre-fold AdaLN `HasGammaScale` (`Add: 339→5`) |
| + Step 3a (LA K-Share + TF32 TC) | `80.0% / 80.0%` | `6,230.1` | `79.0` | `5.6 s` | `9,519 MiB` | `12×` K-head sharing + parallel solve + TF32 TC `7+8+9` (`1,585→804 µs`) |
| + Step 3b (LA BF16 TC + 1-seg) | `80.0% / 80.0%` | `6,745.4` | `79.0` | `5.6 s` | `9,455 MiB` | BF16 intermediates + `m16n8k16.bf16` + FP32 state `S` (`804→586 µs`) |
| + Step 4 (RMSNormGrp + 6-way + Conv1D) | `80.0% / 80.0%` | `6,985.0` | `81.6` | `5.1 s` | `9,455 MiB` | `RMSNormGatedGroup` + 6-way `HalfMultiDense` + native BF16 Conv1D+SiLU |
| + Step 5 (Dyn RMSNormGrp + LA `cp.async`) | `80.0% / 80.0%` | `7,353.7` | `81.7` | `5.0 s` | `9,455 MiB` | Dynamic prefill `RMSNormGatedGroup` + packed-SMEM solve + `cp.async` TC (`586→483 µs`, `swebench` `7,968 tok/s`) |
| **+ Step 6 (GEMV Tune + Conv1DStep `vec8`+Concat3)** | **`80.0% / 80.0%`** | **`7,429.6`** | **`84.3`** | **`4.9 s`** | **`9,455 MiB`** | Cold-HBM `k8_r1`/`k4_r1`/`multi_k2` + `vec8` 3-input `FusedConv1DStep` (`+51.9%` prefill, `+17.1%` decode, `-234 MiB` VRAM) |
| **Final `--limit 10` Verification** | **`80.0% / 80.0%`** | **`7,695.3`** | **`84.3`** | **`14.1 s`** | — | `1,051` eval tokens (`cached_toks=0`, greedy) |

*(Verified with `CGO_ENABLED=0 go test ./...` and `go test -race ./...` in `compute-cuda`.)*

### Follow-Up 45 (2026-12-27): NVIDIA Nemotron-Labs Dory2.0 4B Self-Speculative `loop_draft` Decoding (`M=2..8` Half GEMM & 6-Way Multi-Dense, `seqLen>=2` GQA Split-KV FA2, `FuseLinearAttnHistory`, Compact `Q`/`g` + Fused `beta`/`logDecay` Linear Attention, Multi-Step `FusedConv1DStep`)

#### Baseline & Root-Cause Profiling (`hf-generate`, `-model nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF -draft loop_draft`, BF16, `draft_loops=1 → target_loops=4, block=4`, RTX 5090)
Dory2.0's self-speculative `loop_draft` reuses 100% of target weights (`0` extra VRAM weights) to draft `3` tokens/round through `52` layers (`draft_loops=1`) in one fused CUDA Graph (`proposeExec` `[S=1, 1, 1]`, or `proposeCatchupExec` `[S=2, 1, 1]` when all 3 draft tokens were accepted in the prior round), then verifies all `4` tokens (`M=4`) in parallel through `124` effective layers (`verifyExec`) with history-buffered linear-attention states (`histRecState [4, 1, 96, 64, 32]`, `histConvState [1, 6, 11264]`) and scalar `commitIdx` rollback.

Baseline measurements on RTX 5090 (`sm_120`, 170 SMs, CUDA 13.5):
- **`dolly` (`-n 6 -warmup 1 -gen_tokens 128`, 5 warm)**: Prefill `2,133.91 tok/s` (`308.4 ms`), **Decode `93.06 tok/s`** (`3.34 tok/step`, `77.9%` acc, **`35.20 ms/step`**), Total `4.7 s`.
- **`swebench` (`-n 4 -warmup 1 -gen_tokens 128`, 3 warm)**: Prefill `5,253.53 tok/s` (`536.6 ms`), **Decode `103.88 tok/s`** (`3.72 tok/step`, `90.6%` acc, **`35.88 ms/step`**), Total `4.2 s`.
- **CUDA Graph debug (`GOMLX_CUDA_GRAPH_DEBUG=1`)**: All 3 graphs captured cleanly, but `verifyExec` had **`highWater = 182 MiB`** (`56 × 3 MiB` non-donatable `Stack` linear-state history buffers).
- **Eager per-round op profile (`GOMLX_BACKEND=cuda:nograph`)**:
  - **Target Verify (`M=4`, ~4,100 ops, `21.2 ms` eager)**:
    1. `FusedDense` (`8.87 ms`) + `FusedMultiDense` (`5.19 ms`): `M=4` missed `fused_half_gemv_m1` and fell back to `cuBLASLt` + separate epilogues + 6 separate `cuBLAS` GEMMs per GDP layer (`85.0 µs` for 6-way `M=4` vs `56.5 µs` for `M=1`).
    2. `56 × (Gather(histState) + 4× FusedLinearAttention(S=3) + 20× Slice + Concat(outs) + 4× Reshape + Stack(states))` (`~2.95 ms`, `168 MiB` arena VRAM, `756 MB` redundant state traffic).
    3. `56 × (Gather(convHist) + Concat([v,k,q]) + Concat([state,x]) + Slice(newConvHist) + ConvGeneral + FusedMultiSlice)` (`1.15 ms`, 336 ops).
    4. `15 × FusedScaledDotProductAttention` (`0.809 ms`, `54.0 µs/layer`): `useGQASplitKV` required `seqLen >= 5` while FlashDecoding `SplitKV` capped at `totalRows <= 64` (`24 × 4 = 96 > 64`), forcing 32-CTA single-pass `fused_sdpa_decode_gqa`.
    5. `112 × CUDA.FusedElemVM` (`0.554 ms`) for GDP `beta = sigmoid(b)` & `logDecay = -exp(A_log) * softplus(a + dt_bias)`, plus `112 × Concatenate` (`0.392 ms`) for zero-padded `qVirtual`/`logDecayVirtual`.
  - **Draft `propose` / `proposeCatchup` (`S=1,1,1` / `S=2,1,1`, `2,637–2,808` ops)**: `M=2` Catchup fell back to `cuBLAS` (`+1.69 ms` over `M=1`) and `S=6` uncoalesced linear attention; `138 × Concatenate` (`0.482 ms`) zero-padded `Q`/`g`; `138 × CUDA.FusedElemVM` (`0.656 ms`) computed `beta`/`logDecay`; `46 × Gather` (`0.325 ms`) extracted `histRecState`/`histConvState`.

#### Optimizations Implemented
1. **Step 1 — Lower GQA-Packed Split-KV FA2 Threshold to `seqLen >= 2` (`exec_fused.go`, `graph_arena.go`):**
   - Enabled `sdpa_fa2_gqa_splitkv_*` for half-precision `seqLen >= 2` and `Float32` `seqLen >= 2` when `totalRows > 64` (preserving full FP32 FlashDecoding precision for small `Float32` `totalRows <= 64`).
   - Cut Verify SDPA **`0.809 → 0.242 ms`** (`54.0 → 16.1 µs/layer`, **`3.34×`**) and Draft Catchup SDPA **`0.435 → 0.217 ms`** (`2.0×`).
   - Benchmarks: `dolly` `93.06 → 94.63 tok/s` (`35.20 → 34.82 ms/step`); `swebench` `35.88 → 34.84 ms/step` (`-1.04 ms/step`).
2. **Step 2 — Pure-PTX 128-Bit Small-Batch (`M = 2..8`) Half (`BF16`/`FP16`) GEMM & Zero-Copy 6-Way Multi-Dense (`kernels/gomlx/fused.cu`, `exec_fused.go`, `exec_multidense.go`):**
   - Added `fused_half_gemm_small_m_{k2,k4,k8,r1}_{f16,bf16}` and 6-way zero-copy `fused_half_gemm_small_m_multi_k2_{f16,bf16}` (specialized 2× K-unrolled `M==4` & `M==2` paths + generic `M<=8` loop, streaming weights once via 128-bit `uint4`, fusing `bias + col_scale + residual + activation + mul_gate` in registers, parallel `tid < M` epilogue/store).
   - Eliminated the entire `M=2`/`M=4` penalty over `M=1`: GDP 6-way `M=4` dropped **`85.0 → 57.1 µs`** (`1,584 GB/s`, matching `M=1`'s `57.2 µs`!), MLP `12288` hit `49.1 µs` (`1,538 GB/s`), and `lm_head` `M=4` hit `478.8 µs` (`1,681 GB/s`, 93.8% of RTX 5090 theoretical HBM peak!).
   - Benchmarks: `dolly` **`94.63 → 104.88 tok/s`** (`34.82 → 31.42 ms/step`); `swebench` **`103.00 → 113.97 tok/s`** (`34.84 → 31.20 ms/step`, **`-4.68 ms/step`** vs baseline).
3. **Step 3 — `FuseLinearAttnHistory` Pass (Priority 64) & Register-Resident Snapshot Kernel (`internal/passes/{passes,fuse_linear_attn_history,fuse_elem_vm,fuse_elem_vm_reduce,fuse_sibling_slices}.go`, `kernels/gomlx/linear_attn.cu`, `ops_{fused,shape}.go`, `exec_{linear_attn,cudagraph,while_graph,graph_fork}.go`, `executable.go`, `builder.go`, `const_hoist.go`, `graph_arena.go`, `profile.go`):**
   - Collapsed each layer's speculative verification chain (`optional Gather(histRecState, commitIdx) + H × FusedLinearAttention(S=m) + Slice(last sub-step) + Concat(outs, 1) + Stack(states, 0)`) into one `fused_linear_attn_decode_snapshots_d{32,64,128,256}` launch that loads the starting state once into registers, writes all `H` post-token snapshots safely in-place (`init == final` donated history reuse), and skips `Q` loads & output reductions on intermediate sub-steps (`keep_last_substep`).
   - All 56 Verify GDP layers fused (`~2.95 → 0.922 ms`, ops **`~4,100 → 1,943`**), slashing Verify CUDA Graph arena **`182 → 9 MiB` (`20×` reduction)**!
   - Benchmarks: `dolly` **`104.88 → 108.20 tok/s`** (`31.42 → 30.33 ms/step`); `swebench` **`113.97 → 117.45 tok/s`** (`31.20 → 29.63 ms/step`).
4. **Step 4 — Coalesced `S <= 32` Linear Attention + Compact Zero-Padded `Q`/`g` & Draft `Gather(histState, commitIdx)` Absorption (`internal/passes/{passes,fuse_linear_attn_history}.go`, `kernels/gomlx/linear_attn.cu`, `exec_linear_attn.go`, `executable.go`, `graph_arena.go`):**
   - Raised `canCoalescedDecode` from `S <= 4` to `S <= 32` (covering Draft Catchup `S=6` and short prefill), peeled zero-padded GDP `Concat([zeros, qReal])` and `Concat([gReal, zeros])` in both `FuseLinearAttnHistory` and standalone coalesced `FusedLinearAttention` (eliminating `112` Verify + `138` Draft `Concatenate` launches and skipping `expf(0)` + `Q` loads/reductions on 2/3 of sub-steps), and absorbed upstream axis-0 scalar `Gather(histState, commitIdx)` in standalone `FusedLinearAttention` (`-23` Draft `Gather`s).
   - Eager GPU time dropped `-0.706 ms` in Draft (`19.72 → 19.02 ms`) and `-0.467 ms` in Verify (`16.23 → 15.77 ms`).
   - Benchmarks: `dolly` **`108.20 → 110.64 tok/s`** (`29.75 ms/step`); `swebench` **`117.45 → 119.05 tok/s`** (identical `86.1%` acc).
5. **Step 5 — Multi-Step `FuseConv1DStep` (`S = 1..8`) with History `GatherAxis`, 3-Way Input Concat & 3-Way Output Split + Zero-Spill `K=4` Kernel (`internal/passes/fuse_conv1d_step.go`, `kernels/gomlx/fused.cu`, `exec_fused.go`, `executable.go`):**
   - Extended `FuseConv1DStep` to match `S = 2..8` 1D depthwise `ConvGeneral`, upstream `GatherAxis(convHist, Add(Iota(K-1), commitIdx), 1)` (also eliminating 23 `Gather`s in Draft `propose`), 2/3-way input channel `Concatenate`, and 2/3-way output channel `Slice` split with in-place `convHist` donation (`Verify` ops `1,719 → 1,437`, zero `Concatenate`, zero `ConvGeneral`, zero `FusedMultiSlice`).
   - **Step 5a (generic `raw_st[7]`/`raw_x[8]` multi-step kernel)**: Initial `fused_conv1d_step_multi_vec8_bf16` took `11.6 µs/layer` (`0.649 ms`) due to a `240 B/thread` `.local` stack spill from runtime-indexed arrays (`dolly` `111.41 tok/s`, `swebench` `119.94 tok/s`).
   - **Step 5b (zero-spill `K=4` sliding-register `fused_conv1d_step_multi_vec8_k4_{f16,bf16}`, `64` threads/block)**: Replaced arrays with explicit register variables `t0, t1, t2` and single weight load per channel (`0` `.local` bytes in PTX), dropping Verify `FusedConv1DStep` `11.6 → 9.5 µs` (`0.649 → 0.531 ms`, vs `1.154 ms` unfused).
   - Benchmarks: `dolly` **`110.64 → 112.51 tok/s`** (`29.68 ms/step`); `swebench` **`119.05 → 121.51 tok/s`** (`29.53 ms/step`).
6. **Step 6 — Fused `beta = sigmoid(b_raw)` & `logDecay = scale * softplus(a_raw + bias)` inside Linear Attention Warp 2 (`internal/passes/{passes,fuse_linear_attn_history}.go`, `kernels/gomlx/linear_attn.cu`, `exec_linear_attn.go`):**
   - Absorbed `beta = Logistic/Sigmoid(ConvertDType(b_raw))` and `logDecay = Mul(scale[Hv], Softplus(Add(ConvertDType(a_raw), bias[Hv])))` directly into warp 2 `lane == 0` of both `FusedLinearAttnHist` and coalesced `FusedLinearAttention` (`S <= 32`), overlapping scalar gate computation inside Warp 0/1's `K`/`Q` L2-norm shadow.
   - Eliminated **`250` `CUDA.FusedElemVM` launches/round** (`Verify`: `118 → 6`, `0.634 → 0.058 ms`; `Draft`: `141 → 3`, `0.647 → 0.029 ms`), reducing total Verify ops to **`1,213`** (`834` real GPU launches, `79.1%` pure HBM-floor dense GEMMs) and also lifting non-speculative Dory2.0 decode (`84.3 → 86.9 tok/s`).
   - Benchmarks: `dolly` **`112.51 → 114.69 tok/s` (`+23.2%` vs baseline, `29.11 ms/step`)**; `swebench` **`121.51 → 123.81 tok/s` (`+19.2%` vs baseline, `28.99 ms/step`, identical `86.3%` acc)**.

#### Step-by-Step Progression (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`, BF16, `hf-generate -draft loop_draft`, RTX 5090)

| Stage | `dolly` Decode (`n=6`) | `dolly` ms/step | `swebench` Decode (`n=4`) | `swebench` ms/step | Verify Arena | Key Change |
|---|---:|---:|---:|---:|---:|---|
| Baseline (`loop_draft`) | `93.06 tok/s` | `35.20 ms` | `103.88 tok/s` | `35.88 ms` | `182 MiB` | Initial `loop_draft` speculative baseline (`~4,100` Verify ops) |
| + Step 1 (FA2 Split-KV `S>=2`) | `94.63 tok/s` | `34.82 ms` | `103.00 tok/s` | `34.84 ms` | `182 MiB` | GQA Split-KV FA2 for `seqLen >= 2` (Verify SDPA `54.0→16.1 µs`) |
| + Step 2 (`M=2..8` Half GEMM + Multi6) | `104.88 tok/s` | `31.42 ms` | `113.97 tok/s` | `31.20 ms` | `182 MiB` | Pure-PTX 128-bit `M=2..8` GEMM + 6-way Multi-Dense (`85→57 µs`, 88–94% HBM peak) |
| + Step 3 (`FuseLinearAttnHistory`) | `108.20 tok/s` | `30.33 ms` | `117.45 tok/s` | `29.63 ms` | **`9 MiB`** | Single-launch register-resident `H`-token snapshot kernel + in-place donation (`-173 MiB` arena) |
| + Step 4 (Compact `Q`/`g` + `S<=32` LA) | `110.64 tok/s` | `29.75 ms` | `119.05 tok/s` | `29.87 ms` | `9 MiB` | Coalesced `S<=32` + zero-pad `Q`/`g` & Draft `Gather` absorption (`-250` Concats, `-23` Gathers) |
| + Step 5 (`FusedConv1DStep` Multi + `K=4`) | `112.51 tok/s` | `29.68 ms` | `121.51 tok/s` | `29.53 ms` | `9 MiB` | Multi-step `S=1..8` Conv1D + `GatherAxis` + 3-in/3-out split + zero-spill `K=4` (`11.6→9.5 µs`) |
| **+ Step 6 (Fused `beta`/`logDecay` LA)** | **`114.69 tok/s`** | **`29.11 ms`** | **`123.81 tok/s`** | **`28.99 ms`** | **`9 MiB`** | Warp-2 fused `sigmoid`/`softplus` gates (`-250` `ElemVM`s; `1,213` Verify ops) |

#### Final Verification (`dolly -n 11` / 10 warm & `swebench -n 6` / 5 warm, `gen_tokens=128`, RTX 5090)

| Dataset | Mode | Prefill (tok/s) | Decode (tok/s) | Acceptance / tok-step | Step Latency | Speedup vs Non-Spec |
|---|---|---:|---:|---:|---:|---:|
| `dolly` (10 warm) | `-draft none` | `4,207.16` | `86.87` | — | `11.51 ms/tok` | `1.00×` |
| `dolly` (10 warm) | **`-draft loop_draft`** | `2,361.25` | **`114.57`** | `78.4%` (`3.35 tok/step`) | **`28.98 ms/step`** | **`1.32×` (`+31.9%`)** |
| `swebench` (5 warm) | `-draft none` | `8,270.43` | `86.54` | — | `11.56 ms/tok` | `1.00×` |
| `swebench` (5 warm) | **`-draft loop_draft`** | `5,349.68` | **`128.21`** *(peak `137.60`)* | `90.5%` (`3.72 tok/step`) | **`29.02 ms/step`** | **`1.48×` (`+48.2%`)** |

*(Verified with `CGO_ENABLED=0 go test ./...` and `go test -race ./...` in `compute-cuda`.)*

---

### Follow-Up 46 — Self-Speculative `loop_draft` Round 2: NVFP4 AdaLN Constant-Hoist, `QuantFP4` Fused `colScale`/`residual` Epilogue, & Dynamic Confidence Optimizations

#### 1. Step 1 — NVFP4 `OpTypeFusedQuantizedDense` Constant-Hoisting + `QuantFP4` `colScale`/`residual` Fast Paths (`internal/passes/passes.go`, `kernels/gomlx/quant.cu`, `internal/ptx/gen_quant.ptx`, `exec_quant.go`, `dory2_opt_test.go`)

- **Diagnosis (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4`, RTX 5090)**:
  - In `Dory2.0-4B-NVFP4`, AdaLN conditioning heads (`loop_conditioning.{beta_head,gate_head,adapter_gate}`) are `QuantFP4` (`OpTypeFusedQuantizedDense`). Because `IsPureConstExprOp` included `OpTypeFusedDense` but omitted `OpTypeFusedQuantizedDense`, ~220 constant AdaLN projections ran on every decode/draft/verify step and blocked downstream epilogue fusion (`380` unfused `Add`s = `1.59 ms` and `90` `Mul`s = `0.29 ms` in Verify alone).
  - Worse, in `exec_quant.go`, `!hasScaleOrRes` (`colScaleIdx >= 0 || residualIdx >= 0`) bypassed both `tryExecFP4M1InContext` (`M=1`) and `tryExecFP4FP8TensorCoreInContext` (`M>=2`), forcing FP4 layers with fused `branchGate`/`residual` (`mlp/down_proj`) into `execLinearNF4DequantGemmInContext` (dequantizing the FP4 weights to BF16 in VRAM + cuBLASLt).
- **Changes**:
  - Added `compute.OpTypeFusedQuantizedDense` to `passes.IsPureConstExprOp`.
  - Extended `quant_fp4_m1[_row4|_vec16_r2|_vec16_row4]_{f16,bf16,f32}` with optional in-register `col_scale` + `residual` epilogue pointers (race-free when `out == residual` via in-place donation).
  - Enabled `tryExecFP4FP8TensorCoreInContext` / `tryExecFP4TensorCoreInContext` (`M >= 2`) when `hasScaleOrRes` is true, applying `launchScaleResInContext` / `Add` in-place (with a tiny `[M, N]` scratch buffer only when `out` aliases `residual`) instead of dequantizing FP4 weights.
- **Negative Experiment Reverted**:
  - Implemented zero-spill 128-bit SIMT `quant_fp4_small_m_vec16[_row4|_multi]_{f16,bf16,f32}` kernels for `M in 2..8`. Even with zero `.local` spills, scalar SIMT FMAs across `M=4..8` were compute-bound relative to `tryExecFP4FP8TensorCoreInContext` (`mma.sync.m16n8k32` FP8 Tensor Cores): SWE-bench `conf=0.50 max=8` dropped from `152.41 → 121.33 tok/s` (`27.4 → 33.7 ms/step`), and Dolly `block=4` step latency regressed `22.1 → 23.9 ms/step`. Reverted immediately and kept the FP4-FP8 Tensor Core path for `M >= 2`.
- **Step 1 Results (`Dory2.0-4B-NVFP4`, RTX 5090, `gen_tokens=128`, warm examples)**:

| Workload (`NVFP4`) | Baseline | **Step 1 (Const-Hoist + FP4 Epilogue)** | Delta |
| --- | ---: | ---: | ---: |
| Dolly `-draft=none` (`5` warm) | `105.85 tok/s` (Prefill `3,674`) | **`120.80 tok/s`** (Prefill **`3,928`**) | **`+14.1%` decode (`+6.9%` prefill)** |
| Dolly `-draft=loop_draft -draft_block 4` (`5` warm) | `134.92 tok/s` (`24.3 ms/step`, Prefill `2,004`) | **`137.14 tok/s`** (**`21.4 ms/step`**, Prefill **`2,207`**) | **`-12.0%` step latency (`+10.1%` prefill)** |
| SWE-bench `-draft=loop_draft -draft_block 4` (`3` warm) | `137.96 tok/s` (`3.41 tok/step`, `24.7 ms/step`) | **`155.13 tok/s`** (`3.41 tok/step`, **`22.0 ms/step`**) | **`+12.4%` decode (exact `80.2%` acc)** |
| SWE-bench `-draft=loop_draft -draft_confidence 0.50 -draft_block 8` (`3` warm) | `138.76 tok/s` (`31.5 ms/step`) | **`152.93 tok/s`** (**`27.3 ms/step`**) | **`+10.2%` decode (`-13.3%` step latency)** |

#### 2. Step 2 — Zero-Spill Vectorized `ReduceSum(Exp(Sub(x, scalar)))` + Single Packed D2H Sync in `LoopDrafter` (`compute-cuda`: `kernels/gomlx/elem_vm_reduce.cu`, `internal/ptx/gen_elem_vm_reduce.ptx`, `exec_elem_vm.go`, `dory2_opt_test.go`; `gomlx`: `ml/zoo/transformer/loop_drafter.go`)

- **Diagnosis**:
  - `LoopDrafter`'s `argMaxAndConfidence` cast the full `131,072`-vocab BF16 logits to FP32, ran both `ArgMax` and `ReduceMax` over all 131K floats, evaluated `ReduceSum(Exp(Sub(logitsF32, maxLogit)))` via the generic `fused_elem_vm_reduce_all_f32` bytecode interpreter (`96 B/thread` `.local` register-file spills), and performed 2 separate D2H `CopyFlatData` syncs per dynamic draft step (`pred` + `conf`).
- **Changes**:
  - Added zero-spill 128-bit vectorized `fused_reduce_sum_exp_sub_{f32,bf16,f16}` kernels in `elem_vm_reduce.cu` and `matchReduceSumExpSub` dispatch in `exec_elem_vm.go` (reading raw BF16/F16/F32 logits directly without materializing an FP32 intermediate; steady-state `~2.7 µs/call` on 131K BF16 vocab).
  - Updated `argMaxAndConfidence` in `gomlx/ml/zoo/transformer/loop_drafter.go` to run `ArgMax` on raw logits, replace `ReduceMax` with a single-element `Gather(logits1D, pred)`, and pack `(pred, Bitcast(conf, Int32))` into a single `[2]Int32` output tensor (halving host syncs per dynamic step from 2 → 1).
- **Step 2 Results (RTX 5090, `gen_tokens=128`, warm examples)**:
  - Steady-state `Exp`+`ReduceSum` on `131,072` BF16 logits: **`~2.7 µs/call`**, `ReduceMax` calls: **`21 → 0`**, D2H syncs/draft step: **`2 → 1`**.
  - BF16 Dolly `conf=0.50 max=8`: `107.81 → 108.00 tok/s`; BF16 SWE-bench `conf=0.35 max=8`: `133.65 → 133.85 tok/s`; NVFP4 SWE-bench `conf=0.50 max=8`: `152.93 → 152.94 tok/s`.

#### 3. Step 3 — Bucketed Verify (`M = 2, 4, 6, 8`) for Dynamic Confidence (`gomlx`: `ml/layers/attention/linear/gdp.go`, `gdp_test.go`; `compute-cuda`: `kernels/gomlx/linear_attn.cu`, `internal/ptx/gen_linear_attn.ptx`, `exec_linear_attn.go`, `internal/passes/{fuse_conv1d_step,fuse_linear_attn_history}.go`, `executable.go`, `dory2_opt_test.go`; `go-huggingface`: `benchmarks/generate/draft.go`)

- **Diagnosis**:
  - In dynamic-confidence mode (`max_block=8`), Target Verify always padded every short candidate block (e.g. `actualBlock = 2..4` on Dolly where average committed length is `3.83 tok/step`) all the way to `M = 8`, wasting `~3.3 ms/round` on unused BF16/NVFP4 verify tokens (`24` vs `12` sequential Householder steps + larger GEMMs).
- **Changes**:
  - **`gomlx/ml/layers/attention/linear/gdp.go`**: Relaxed `WithStateCommitIdx` from `seqDim == historySlots` to `2 <= seqDim <= historySlots`. When `seqDim < historySlots`, `newConvState` and `newRecurrentState` update the leading prefix `[0..seqDim-1]` of the fixed-size history buffers via zero-offset `DynamicUpdateSlice` so history buffer shapes stay invariant across all verify buckets.
  - **`compute-cuda`**:
    - Extended `FuseConv1DStep` (`B == 1`) and `FuseLinearAttnHistory` to absorb single-consumer zero-offset trailing `DynamicUpdateSlice` nodes directly into `NewStateOutID` (zero extra kernels, in-place donated updates, plus `MemcpyDtoDAsync` tail preservation when non-donated in `executable.go`).
    - Packed full `hist_slots = initBuf.shape.Dimensions[0]` into upper bits `16..31` of `flags` in `fused_linear_attn_decode_snapshots_impl` (`linear_attn.cu` / `exec_linear_attn.go`) so `commitIdx` clamps against `hist_slots` rather than `num_tokens` (preventing truncation when e.g. an `M=8` round commits 7 tokens with `commitIdx=6` and the next round runs bucket `M=4`).
  - **`go-huggingface/benchmarks/generate/draft.go`**: Added `verifyBlockBucket(actualBlock, maxBlock)` rounding variable-length dynamic blocks to even buckets (`2, 4, 6, 8`), keeping `0–3 MiB` CUDA Graph arena per bucket and `7` compiled graphs total (`265–366 ms` JIT compile).
- **Step 3 Results (RTX 5090, `gen_tokens=128`, warm examples)**:

| Workload (`-draft=loop_draft`) | Before Step 3 | **After Step 3 (Bucketed Verify)** | Delta |
| --- | ---: | ---: | ---: |
| BF16 Dolly `conf=0.50 max=8` (`5` warm) | `108.00 tok/s` | **`114.09 tok/s`** | **`+5.6%`** (`+5.8%` vs baseline) |
| BF16 SWE-bench `conf=0.35 max=8` (`3` warm) | `133.85 tok/s` | **`135.50 tok/s`** | **`+1.2%`** (`+1.4%` vs baseline) |
| NVFP4 SWE-bench `conf=0.50 max=8` (`3` warm) | `152.94 tok/s` | **`160.15 tok/s`** | **`+4.7%`** (**`+15.4%`** vs baseline `138.76`) |
| NVFP4 Dolly `conf=0.50 max=8` (`5` warm) | — | **`141.50 tok/s`** | **`+4.9%`** vs baseline `block=4` (`134.92`) |

#### 4. Step 4 — In-Place Dynamic History-Slot Write Fusion in `FusedLinearAttention` & `FusedConv1DStep` (plus `minDraft=2` Burst Analysis) (`compute-cuda`: `kernels/gomlx/{linear_attn,fused}.cu`, `internal/ptx/gen_{linear_attn,fused}.ptx`, `internal/passes/{passes,fuse_linear_attn_history,fuse_conv1d_step}.go`, `exec_{linear_attn,fused}.go`, `executable.go`, `graph_arena.go`, `dory2_opt_test.go`; `gomlx`: `ml/zoo/transformer/loop_drafter.go`)

- **Diagnosis**:
  - Profiling dynamic-confidence drafting after Step 3 (`GOMLX_OP_PROFILE=20`, `GOMLX_CUDA_GRAPH_DEBUG=1`) revealed two major overheads:
    1. `LoopDrafter`'s `step0`/`stepNext` dynamic draft graphs had a `19 MiB` CUDA Graph arena (`24 × 768 KiB` temporary `finalState` buffers) and executed **48 `DynamicUpdateSlice` kernels per draft step** (`24` copying `18.4 MB` of recurrent state into `hist[writeSlot]` + `24` copying conv frames into `convHist[writeOff]`), accounting for `4,800` `DynamicUpdateSlice` calls (`28.61 ms`, `4.1%` of total GPU time).
    2. In Step 3, advancing `leadID` to `dusCand.ID` when `dusCand` was emitted after layer consumers caused `FuseConv1DStep` to bail out on `step0`, leaving `Mul` at `12.68 ms`.
  - Meanwhile, measuring fused `block=4` (`114.57 tok/s`, `29.03 ms/step`) vs `conf=0.0001 block=4` (`114.26 tok/s`, `28.80 ms/step`) proved that the host roundtrip overhead of 2 extra `model.Exec.Call` steps per round is **`< 0.08 ms/round` (`< 0.3%`)** once Step 2 + Step 4a are in place. Therefore forcing a `minDraft = 2` burst (which wastes a `2.9 ms` draft step on the `~13%` of Dolly rounds with `conf0 < 0.50`, costing `+0.38 ms/round`) would be net negative and was intentionally skipped.
- **Changes**:
  - **`compute-cuda`**:
    - Extended `FuseLinearAttnHistory` Phase 2 (`FusedLinearAttentionParams.{HasOutHistWrite,OutHistNodeID,OutHistWriteIdx}`) and `fused_linear_attn_decode_d{32,64,128,256}` (`write_slot_ptr`, `gate_flags` bits `6..7`) to absorb `ExpandDims(proj1, 0) -> DynamicUpdateSlice(histRecState, ..., [writeSlot, 0, 0, 0, 0])` and write `final_state` directly into donated `histRecState[writeSlot]` in-place (with `MemcpyDtoDAsync` full-history preservation when non-donated).
    - Extended `FuseConv1DStep` (`HasWriteOff`, `WriteOffInputIdx`) and `fused_conv1d_step_multi*` (`write_off_ptr`, `flags` bits `2..3`) to absorb chained `Slice(padded) -> [Slice(lastFrame)] -> DynamicUpdateSlice(convHist, ..., [0, writeOff, 0])` while keeping `leadID` anchored at the conv output so `step0` and `stepNext` both fuse cleanly.
    - Updated `graph_arena.go` to ignore dead (`!cf.live[proj.id]`) multi-output projections.
  - **`gomlx/ml/zoo/transformer/loop_drafter.go`**: Precomputed `convWriteIdx = AddScalar(writeSlot, padLen-1)` before `d.draftModel.Forward` in `buildDynamicStepGraph` so `convWriteIdx.ID < leadID` for all 24 linear layers.
- **Step 4 Results (RTX 5090, `gen_tokens=128`, warm examples)**:
  - Draft `step0` / `stepNext` CUDA Graph arena: **`19 MiB → 0 MiB`** (`-54 MiB` VRAM across draft graphs); `DynamicUpdateSlice` count cut **`-53.5%`** (`60.0 → 27.9/run`); `Mul` time `12.68 → 2.33 ms`.
  - **BF16 Dolly `conf=0.50 max=8`**: `114.09 →` **`115.33 tok/s`** (`+1.1%`, `+7.0%` vs baseline `107.81`, exact `3.87 tok/step` & `81.4%` acc).
  - **BF16 SWE-bench `conf=0.35 max=8`**: `135.50 →` **`136.58 tok/s`** (`+0.8%`, `+2.2%` vs baseline `133.65`, exact `6.32 tok/step` & `95.4%` acc).
  - **NVFP4 SWE-bench `conf=0.50 max=8`**: `159.34 tok/s` (`2.4s`, `+14.8%` vs baseline `138.76`); **NVFP4 Dolly `conf=0.50 max=8`**: `141.41 tok/s`.

#### 5. Step 5 — `generate.Generator` Variable-Length Bug Fix, On-Device Greedy `ArgMax` Verify Fast Path & Bucketed Verify (`gomlx`: `ml/zoo/transformer/generate/{generate,draft_decode,options}.go`, `ml/zoo/transformer/loop_drafter_test.go`)

- **Diagnosis**:
  - `Generator.Decode` (`draft_decode.go:399`) still had a stale `if len(candidateBlock) != blockSize` check that broke variable-length dynamic confidence in `Decode()` (only `Generate()` worked).
  - Both `Decode()` and `Generate()` cast `[1, verifyLen, vocabSize]` verify logits to `Float32` and copied the full `2–4 MB` logits tensor D2H every verify round even under greedy decoding (`StrategyGreedy`), and padded short dynamic blocks to `maxBlock`.
- **Changes**:
  - Removed the stale `len(candidateBlock) != blockSize` error in `draft_decode.go`.
  - Added `getDraftVerifyGreedyExec` computing `ArgMax(logits, -1, dtypes.Int32)` on-device (transferring `8–32 bytes` instead of `2–4 MB` per verify round) and verifying via `draft.VerifyGreedyPreds` / `draft.VerifyTeacherForcedPreds` in both `Decode()` and `Generate()`.
  - Added `verifyBlockBucket(actualBlock, maxBlock)` (even buckets `2, 4, 6, ..., maxBlock`) to both `draft_decode.go` and `options.go`.
  - Expanded `TestDory2LoopDrafterGreedyParity` to test `genDyn.Decode()` alongside `genDyn.Generate()` for `thresh ∈ {0.05, 0.99}` (verified across `go` and `cuda`).

#### 6. Step 6 — Share Dory2.0's 14 Unconditioned Input Layers (`0..13`) Between Target Prefill and `LoopDrafter.Prefill` (`gomlx`: `ml/zoo/transformer/{dory2,loop_drafter,loop_drafter_test}.go`; `go-huggingface`: `benchmarks/generate/draft.go`)

- **Diagnosis**:
  - In Dory2.0-4B (`14` input + `24` recurrent + `14` output layers), the `14` input layers (`0..13`) have `cond == nil`, making both their output `inputH` (`[1, promptLen, 3072]`) and their post-prefill attention KV / linear conv+recurrent caches bit-for-bit identical between Target Prefill (`4` loops) and `LoopDrafter.Prefill` (`1` loop). Running full `LoopDrafter.Prefill` recomputed all `14` input layers (`26.9%` of draft prefill) from scratch.
- **Changes**:
  - **`gomlx/ml/zoo/transformer/dory2.go`**: Factored `forwardDory2FromInputH` out of `forwardDory2Layers` and added `forwardDory2FromInputHWithCache` and `dory2InputCacheScopes`.
  - **`gomlx/ml/zoo/transformer/loop_drafter.go`**: Added `InputCaptureLayer()`, `CompilePrefillFromInputH`, and `PrefillFromInputH(backend, inputH, targetCache)`. Inside a single dynamic-shape on-device graph, seeds layers `0..nIn-1`'s caches from read-only `targetCache` into donated draft cache buffers via `DynamicUpdateSlice` (copying only slot `0` / first `padLen` conv frames for linear layers, zero host copies, no aliasing) and executes only the `38` recurrent + output layers from `inputH`.
  - **`go-huggingface/benchmarks/generate/draft.go`**: Captures `loopDrafter.InputCaptureLayer()` during Target Prefill only (zero overhead during Verify) and calls `PrefillFromInputH` whenever `bucketLen == promptLen`.
  - **`gomlx/ml/zoo/transformer/loop_drafter_test.go`**: Added parity test confirming `PrefillFromInputH` yields identical candidate blocks to full `Prefill` across `go` and `cuda`.
- **Step 6 Results (RTX 5090, `gen_tokens=128`, warm examples)**:

| Workload (`-draft=loop_draft`) | Prefill Before Step 6 | **Prefill After Step 6 (Shared Input Block)** | Delta (Exact Same Draft Acc/Steps) |
| --- | ---: | ---: | ---: |
| BF16 Dolly `conf=0.50 max=8` (`5` warm) | `357.7 ms` (`1,839.5 tok/s`) | **`306.2 ms` (`2,149.0 tok/s`)** | **`+16.8%` prefill (`-14.4%` TTFT)** |
| BF16 SWE-bench `conf=0.35 max=8` (`3` warm) | `526.1 ms` (`5,358.3 tok/s`) | **`500.2 ms` (`5,635.6 tok/s`)** | **`+5.2%` prefill (`-25.9 ms` TTFT)** |
| NVFP4 SWE-bench `conf=0.50 max=8` (`3` warm) | `623.3 ms` (`4,522.5 tok/s`) | **`579.3 ms` (`4,866.0 tok/s`)** | **`+7.6%` prefill (`-44.0 ms` TTFT)** |
| NVFP4 Dolly `conf=0.50 max=8` (`5` warm) | `372.6 ms` (`1,766.0 tok/s`) | **`331.8 ms` (`1,983.3 tok/s`)** | **`+12.3%` prefill (`-40.8 ms` TTFT)** |

#### Follow-Up 46 Cumulative Summary (`Dory2.0-4B`, RTX 5090 `sm_120`, `gen_tokens=128`, warm examples)

| Workload | Baseline | **Final (Steps 1–6)** | Total Gain |
| --- | ---: | ---: | ---: |
| NVFP4 Dolly `-draft=none` | `105.85 tok/s` (Prefill `3,674`) | **`120.80 tok/s`** (Prefill **`3,928`**) | **`+14.1%` decode (`+6.9%` prefill)** |
| NVFP4 SWE-bench `block=4` | `137.96 tok/s` | **`155.13 tok/s`** | **`+12.4%` decode** |
| NVFP4 SWE-bench `conf=0.50 max=8` | `138.76 tok/s` (Prefill `4,524`) | **`159.25–160.15 tok/s`** (Prefill **`4,866`**) | **`+14.8–15.4%` decode (`+7.6%` prefill)** |
| NVFP4 Dolly `conf=0.50 max=8` | `134.92 tok/s` (`block=4`, Prefill `2,004`) | **`140.89–141.50 tok/s`** (Prefill **`1,983–2,197`**) | **`+4.4–4.9%` decode (`+9.6%` `block=4` prefill)** |
| BF16 Dolly `conf=0.50 max=8` | `107.81 tok/s` (Prefill `1,871`) | **`115.30 tok/s`** (Prefill **`2,149`**) | **`+6.9%` decode (`+14.9%` prefill)** |
| BF16 SWE-bench `conf=0.35 max=8` | `133.65 tok/s` (Prefill `5,349`) | **`136.53 tok/s`** (Prefill **`5,636`**) | **`+2.2%` decode (`+5.4%` prefill)** |
