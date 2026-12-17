# AGENTS.md — project documentation for AI coding agents

## Project Overview

`github.com/gomlx/compute-cuda` provides a Pure-Go (`CGO_ENABLED=0`) direct **CUDA** compute backend implementation (`package cudabackend`, registered as `"cuda"`) for [GoMLX](https://github.com/gomlx/gomlx) / [`github.com/gomlx/compute`](https://github.com/gomlx/compute).

See [`docs/Plan.md`](../docs/Plan.md) for the phased architecture & implementation plan (including the Design Decisions Log in Section 5).

### Build & Test Commands

Verify every change with **both** Pure-Go and race-detector test runs:
```bash
CGO_ENABLED=0 go test -v ./...
go test -race ./...
```

### Package Layout

- Root package `cudabackend` (`backend.go`, `buffer.go`, `builder.go`, `shared_const.go`, `const_hoist.go`, `graph_arena.go`, `executable.go`, `exec_elem_vm.go`, `exec_lanes.go`, `exec_cudagraph.go`, `exec_graph_fork.go`, `exec_cublaslt.go`, `exec_cudnn.go`, `exec_multidense.go`, `profile.go`, `ops_*.go`, `exec_*.go`, `*_test.go`): implements `compute.Backend`, `compute.Buffer`, `compute.DataInterface`, `compute.Builder`, `compute.Function`, `compute.FusedOps`, and `compute.Executable`, registers `"cuda"` in `init()` (config options `device=<N>`, `tf32`/`notf32`/`tf32=true|false`, `streams=<1..8>` default `2`, `graph`/`nograph`/`graph=true|false` default `true`, `cudnn`/`nocudnn`/`cudnn=true|false` default `true`, plus `GOMLX_OP_PROFILE` CUDA event profiler), embeds `notimplemented.Builder`/`Function`, supports `Capabilities.SharedConstants` (`sharedConstData` cross-builder ref-counted VRAM constants), bounded FIFO multi-stream execution lanes (`exec_lanes.go`: per-lane dedicated non-blocking `CUstream`, `cublas.Handle`, `cublas.LtHandle` + cached plans, optional `cudnn.Handle` + cached `Conv2DPlan`s, 64 MiB primary workspace, 8 auxiliary CUDA Graph fork streams with dedicated `bwdCuBLASHandle`/`bwdCuDNNHandle` + 32 MiB `bwdWorkspace` on fork stream 0, and grow-only shared VRAM arena), multi-stream CUDA Graph capture/replay (`graph_arena.go`, `exec_cudagraph.go`, `exec_graph_fork.go`: upfront shape/liveness arena sizing, stream-tagged best-fit coalescing arena sub-allocator with zero `cuMemAllocAsync` graph nodes, multi-stream fork/join overlapping `ConvGeneral` `dKernel` + `FusedDenseVJP` `dW`/`dBias` on stream 1 and pure-PTX / fused `ElemVM` optimizer/EMA tail chains across streams 2..8 with donated-parameter WAR synchronization, capture-on-first-run for static shapes (deferred to 2nd observation per shape key for dynamic-shape executables to avoid wasted one-off captures) with preloaded PTX and pre-warmed cuBLAS, adaptive changing-input D2D staging `<= 64 MiB` (`128 MiB` total per graph, including read-only donated batch inputs not returned in-place), zero-copy in-place donated large inputs/outputs (`outSourceDonatedInput`) with `cuGraphExecUpdate_v2` on pointer changes, and automatic eager fallback for host-sync ops), compile-time dead-code elimination (`compiledFunc.live`), pure constant-expression subgraph hoisting (`const_hoist.go`: `hoistConstExprsLocked` + `runGraphPasses` bridge to `internal/passes`), and host-only `DynamicDimensionSize` + scalar-int arithmetic analysis, hybrid 2D NHWC convolution (zero-copy `1×1` direct GEMMs, direct shared-memory 3×3 for small `C_in <= 4`, vectorized `im2col_2d_nhwc` + `cuBLASLt` epilogue below 20 MiB, and optional `cuDNN` Tensor Core implicit-GEMM + vectorized `fused_bias_act[_res]_vec4_f32` at `>= 20 MiB` with `32 MiB` `BwdFilter` workspace cap), fast 2D NCHW convolution (`exec_conv_nchw.go`, `exec_conv_epilogue.go`: zero-copy `1×1` spatial & strided-batched `strideA=0` GEMMs, transposed `InputDilation > 1` `col2im_2d_nchw_{f32,f64,f16,bf16}`, zero-transpose optional cuDNN `TensorNCHW` with group support, coalesced `im2col_2d_nchw_b{2,4,8}` + zero-transpose batched GEMM, and 128-bit vectorized zero-div/mod 3D-grid `fused_bias_act_nchw_*` epilogue with bias/residual/activation/clamp), fast 1D channels-last NLC `ConvGeneral` (`tryExecConv1DNLCInContext`: zero-copy `1×1` pointwise GEMM, transposed `InputDilation > 1` `input @ W_t` + zero-atomic coalesced `col2im_1d_nlc[_vec4_f32|_{f32,f64,f16,bf16}]` with fused bias/residual/activation, lazy-loaded `compute_80` `ModuleConv1DTC` zero-im2col Tensor Core implicit-GEMM `conv1d_implicit_gemm_{tf32,f16,bf16}_{n32,n64}` with fused epilogue for large-`T` standard/dilated 1D convs, and vectorized `im2col_2d_nhwc` `H=1` fallback), direct zero-scratch 128-bit vectorized 1D depthwise channels-last `ConvGeneral` (`conv1d_depthwise[_vec*]_{f32,f64,f16,bf16}`), direct zero-scratch 2D depthwise `ConvGeneral` (`exec_conv_dw2d.go`: adaptive `(16|32)×(2..8)` `R=4` vertical-sliding-window shared-memory tiled `conv2d_depthwise_nchw_smem_*` covering `>= 5×5` and tiny-map `conv2d_depthwise_nchw_*` with in-register fused bias/residual/activation/clamp epilogue, and coalesced `conv2d_depthwise_nhwc[_vec4_f32|_{f32,f64,f16,bf16,i32}]` supporting `F32`/`F64`/`F16`/`BF16`/`I32`), 128-bit vectorized 2×2 stride-2 NHWC MaxPool/SumPool forward & zero-memset/zero-atomic `SelectAndScatterMax`, fast 2D NCHW spatial & warp-collaborative global `ReduceWindow` (`reduce_window_2d_nchw[_global]_{f32,f64,f16,bf16}`), supports native dynamic shapes (`DynamicShapesNative`) with sync-free inline GPU shape writes, functions/closures with lexical captures (`Call`/`If`/`While`/`Sort`) plus `While` loop state donation and host-cached scalar int/bool propagation (zero-copy axis-0 `Gather` views and sync-free loop conditions), full `FusedOps` (vectorized 128-bit activations/VJP including parameterized `ActivationSoftplus`, softmax, warp/block register-cached trailing LayerNorm/RMSNorm up to `nVecs <= 1024` (`normSize <= 4096` F32 / `<= 8192` F16/BF16) with dual-output `LayerNormResidualPreWriteSum` and `LayerNormResidualPostSiLUGate` (`RMSNormGated`) & VJP plus zero-transpose pure-FP32 split-S & register-cached middle-axis `[Outer, Norm, Inner]` LayerNorm/RMSNorm & VJP with in-place reuse, 128-bit vectorized split-half & general `FusedRoPE`, cuBLASLt bias+ReLU/GELU epilogue `FusedDense`/VJP with 2D coalesced `dBias`, QKV projection, hybrid cuBLAS batched-GEMM MHA/GQA/MQA + warp-shuffle softmax SDPA, 2-stage Split-KV FlashDecoding for decode `seqLen <= 4`, & coalesced FlashAttention fallback, register-resident warp-collaborative `FusedLinearAttention` (`exec_linear_attn.go`, lazy-loaded `ModuleLinearAttn` `fused_linear_attn_reg_d{32,64,128,256}` + `fused_linear_attn_general_{f32,f64}` covering all 6 linear-attention / Gated DeltaNet variants, BSHD/BHSD, GVA interleaved/tiled, fused Q/K L2 norm, all 4 float dtypes, dynamic shapes, and CUDA Graph capture/replay), TopK, `QuantizedGather`, `FusedQuantizedDense`/VJP across `QuantLinear`/`QuantNF4`/all 12 `QuantGGML` formats with Ampere+ (`sm_80+`, lazy-loaded `ModuleQuantMMQ`) `ldmatrix.x4` + `cp.async` INT8 Tensor Core MMQ (`mma.sync.m16n8k32`/`m16n8k16`, dynamic SoA `Q8_1` activation quantization + `q8QuantCache` sibling deduplication) across all 12 GGML formats & `QuantLinear` (`M >= 2, QuantizedMatmul=true`, adaptive `16×64`/`64×64`/`128×128` tiles + deterministic Split-K + vectorized `quant_mmq_splitk_reduce` epilogue for small-`M` SM saturation), 128-bit vectorized `quant_dequant_ggml_vec_{bf16,f16,f32}` + BF16/TF32 Tensor Core cuBLASLt fallback (`QuantizedMatmul=false` or `sm_75`), large-`M` (`M >= 8`) `QuantLinear` (float & pre-quantized `X`) and `QuantNF4` dequant + `cuBLASLt` Tensor Core GEMM (`exec_quant_dequant_gemm.go`: `quant_dequant_linear_nf4_to_float`, `quant_dequant_x_to_float`), ephemeral F32→BF16 cast deduplication, and specialized `M=1` aligned DP4A `BlockQ8_1` MMVQ kernels (`quant_mmvq_m1[_row4|_multi]_{q4_k,q6_k,q8_0,q4_0,q4_1}`) + zero-spill packed 4-bit `QuantLinear` `M=1` kernels (`quant_linear_4bit_m1[_row4|_multi]_{f16,bf16,f32}` operating directly on packed `N×K/2` weights) plus general `Q8_1`/`Q8_0` decode kernels), zero-copy compile-time `Reshape`/`Bitcast` constant view folding, 2-stage multi-block vectorized `ArgMinMax` (`argminmax_split_stage{1,2}_*`), 2-stage deterministic 128-bit vectorized multi-block full-tensor `ReduceMax`/`ReduceMin`/`ReduceSum`/`ReduceProduct` (`reduce_all_stage{1,2}_{f32,f64,f16,bf16}`), 128-bit vectorized elementwise, `vec8` half/float & FP32-path `ConvertDType`, scalar-broadcast, scalar-fill (`broadcast_scalar_vec16`), axis-collapsed 32-bit/128-bit `Pad` (`pad_vec16_b<1|2|4|8>`), fast contiguous axis-0 & general single-axis `Gather`/`DynamicUpdateSlice` (`gather_axis0_b*`/`gather_axis_b*`/`dynamic_update_slice_axis0_b*`), single-kernel multi-input `Concatenate` (`concat_multi_b<1|2|4|8|16>` across all 15 dtypes), bank-conflict-free 32×32 shared-memory tiled batched 2D `Transpose` (`transpose_tiled_b<1|2|4|8|16>` covering `NCHW ↔ NHWC`, `NCL ↔ NLC`, and matrix transposes), and axis-collapsed strided copy/write kernels, multi-output IR projection nodes, coordinates teardown via `xsync.Lifecycle` + `xsync.WeakTracker`, tracks escaping VRAM allocations in a 32-shard intrusive list, uses atomic ref-counting (`bufferStorage.refs`) + `Buffer.byteOffset` for zero-copy views, uses CUDA 11.2+ stream-ordered memory pools (`cuMemAllocAsync`/`cuMemFreeAsync`), and reuses uniquely-owned dead intermediates & donated inputs in-place (including broadcasted binary/`Where`/`Clamp` ops and multi-output `ElemVM` nodes).
- `internal/passes`: driver-free compile-time IR pattern-matching and fusion passes run strictly once during `Builder.Compile()` in descending priority order (never during `Execute()`): `passes.go` (`Graph`, `Node`, `State`, shared op-param structs, priority `Register`/`Run` + dead-code pruning), `scalar_broadcast_fold.go` (`ScalarBroadcastFold` 100), `fuse_act_mul.go` (`FuseActMul` 90, including self-gated `Mul(Mul(g, Sigmoid(g)), up)` → `FusedActMul(g, up, SiLU)` collapsing), `fuse_conv_bias_act.go` (`FuseConvBiasAct` 88 fusing 1D NLC/KIO, 2D NHWC/HWIO, and 2D NCHW/OIHW `ConvGeneral + Bias [+ Residual] + Activation/Clamp(ReLU6)` across all 11 pointwise activations, decomposed `Where(x >= 0, x, x * alpha)`, and constant/Parameter scalar `Clamp` bounds with training ReLU VJP rewiring), `fuse_sibling_dense.go` (`FuseSiblingDense` 85 merging sibling constant-weight `FusedDense` and GGML `FusedQuantizedDense` projections into gated MLPs + `fused_glu_act[_bf16_to_f32_vec8]` or multi-RHS `Q+K+V` GEMMs + `fused_split_multi[_bf16_to_f32_vec8]`, and zero-copy multi-pointer `IsLinear4Bit` grouping for packed 4-bit `QuantLinear` siblings), `fuse_dense_bias_act.go` (`FuseDenseBiasAct` 82 fusing trailing channel-broadcast bias `Add` and pointwise `FusedActivation` into `FusedDense` and `FusedQuantizedDense`, backed by `cuBLASLt` epilogues and 128-bit `fused_bias_act[_res]_vec{4_f32,8_f16,8_bf16}`), `fuse_layernorm_residual.go` (`FuseLayerNormResidual` 80 fusing single- and multi-consumer pre-norm residual-add, post-norm residual-add, and post-norm SiLU gate `RMSNormGated` across LayerNorm & RMSNorm), `fuse_norm.go` (`FuseDecomposedNorm` 75 fusing trailing-axis decomposed L2Norm `[* scale]` & RMSNorm `[* gamma]` across all 4 float dtypes into single-pass `FusedLayerNorm`), `elem_vm_ops.go` + `fuse_elem_vm.go` (`FuseElementwiseSubgraphs` 60 fusing static & dynamic-shape pointwise multi-input/multi-output DAGs, float-domain scalar chains with float-only escaping outputs, + folded `BroadcastInDim`/`DynamicBroadcastInDim`s across all 13 non-complex dtypes into scalar `fused_elem_vm_<domain>`, vectorized `fused_elem_vm_vec_<domain>` (plus zero-spill 8-register `fused_elem_vm_vec_reg8_f32` for `NumRegs <= 8`), and horizontal multi-tensor batching `fused_multi_tensor_vm_<domain>`), `fuse_elem_vm_reduce.go` (`FuseElemVMReduce` 58 fusing `FusedElemVM` clusters or standalone elementwise ops into downstream `Reduce*` across all 13 non-complex dtypes and all 10 reduction ops via lazy-loaded `ModuleElemVMReduce` `small`/`warp`/`warp_vec`/`block`/`all` kernels with optional side outputs), and `fuse_sibling_slices.go` (`FuseSiblingSlices` 55 merging 2+ non-contiguous single-axis sibling `Slice`s across all 15 GoMLX dtypes into `split_multi_b<1|2|4|8|16>`).
- `internal/dynlib`: isolates all `github.com/ebitengine/purego` dynamic-loading usage behind a minimal internal wrapper (`Open`, `OpenWithSearch`, `Sym`, `RegisterFunc`, `RegisterFuncFallback`, `Close`) so it can be swapped cleanly for a future Go standard FFI mechanism, and implements structured multi-path library search (`GOMLX_CUDA_LIB_DIR`, OS linker / `LD_LIBRARY_PATH`, `CUDA_PATH`/`CUDA_HOME`/`CUDA_ROOT`, `CONDA_PREFIX`/`VIRTUAL_ENV`, standard/versioned CUDA dirs) with detailed missing-library diagnostics.
- `internal/driver`: Pure-Go CUDA Driver API bindings (`libcuda.so.1` / `nvcuda.dll`) loaded via `internal/dynlib`, explicit `_v2` 64-bit symbols, `DeviceInfo` capability queries (`SupportsNativeBF16`, `SupportsNativeFP16`, `SupportsDP4A`, `SupportsInt8TensorCore`), `DeviceContext` (retained primary context, `computeStream`/`copyStream`, `WithContext` OS-thread affinity), stream-ordered memory pools & async transfers (`memory.go`), module/kernel launch (`module.go`), and CUDA Graph capture/instantiate/update/replay (`graph.go`).
- `internal/cublas`: Pure-Go cuBLAS (`cublas.go`: `libcublas.so.13`/`.12`/`.so`, `cublasSetWorkspace_v2`, `cublasGemmEx`, `cublasGemmStridedBatchedEx`) and cuBLASLt (`lt.go`: `libcublasLt.so.13`/`.12`/`.so`, cached `LtPlan` heuristics with fused `Bias`/`Relu`/`ReluBias`/`Gelu`/`GeluBias` epilogues) bindings loaded via `internal/dynlib`.
- `internal/cudnn`: Optional Pure-Go cuDNN (`cudnn.go`: `libcudnn.so.9`/`.8`/`.so`, cached `Conv2DPlan` heuristics for 2D NHWC forward, `dInput`, and `dKernel` reusing the lane's 64 MiB workspace / 32 MiB `BwdFilter` workspace) loaded via `internal/dynlib`; transparently falls back to built-in PTX/`cuBLASLt` kernels when unavailable.
- `internal/pool` & `internal/arena`: per-P lock-free object pool (modeled after `go-xla/internal/pool`) and zero-allocation `KernelArgs` / power-of-2 `Scratch` arenas for hot-path `cuLaunchKernel` parameter packing.
- `kernels/gomlx/` & `internal/ptx`: CUDA `.cu` kernel sources compiled via `scripts/build_kernels.sh` (`go generate ./internal/ptx`) to `compute_75` PTX (plus lazy-loaded `compute_80` `gen_quant_mmq.ptx` for Ampere+ INT8 Tensor Core MMQ and `gen_conv1d_tc.ptx` for Ampere+ Tensor Core 1D implicit-GEMM convolutions, using CUDA 12.x `nvcc` when available for broad driver compatibility) and embedded via `//go:embed` with per-context module/function caching in `ptx.Registry`.

### Related Repositories (including this one)

- **[`github.com/gomlx/gomlx`](https://github.com/gomlx/gomlx)**: High-level ML framework in Go (tensors, layers, automatic differentiation, optimizers, model training loops). GoMLX delegates lower-level graph compilation and execution to a `compute.Backend`.
- **[`github.com/gomlx/compute`](https://github.com/gomlx/compute)**: Foundational execution and backend abstraction interface (`compute.Backend`, `compute.Builder`, `compute.Function`, `compute.Executable`, `compute.Buffer`), shared `dtypes`, `shapes`, `shapeinference`, and backend compliance tests (`compute/support/backendtest`). It also includes the pure-Go `"go"` backend.
- **[`github.com/gomlx/go-xla`](https://github.com/gomlx/go-xla)**: Go binding to OpenXLA/PJRT and the `"xla"` backend (`xla:cpu`, `xla:cuda`, `xla:tpu`). Depends **only** on `github.com/gomlx/compute`.
- **[`github.com/gomlx/compute-onnx`](https://github.com/gomlx/compute-onnx)**: ONNX Runtime (ORT) backend (`onnx:cpu`, `onnx:cuda`, `onnx:rocm`, `onnx:wasm`, `onnx:webgpu`). Supports dynamic shapes. Depends **only** on `github.com/gomlx/compute`.
- **[`github.com/gomlx/go-darwinml`](https://github.com/gomlx/go-darwinml)**: Apple Silicon hardware acceleration backends (`mps` via Apple MPSGraph and `mlx` via Apple MLX). Depends **only** on `github.com/gomlx/compute`.
- **`github.com/gomlx/compute-cuda` (This Repository)**: Pure-Go direct CUDA backend using NVIDIA's Driver API (`libcuda.so.1`), cuBLAS (`libcublas.so`), and precompiled embedded PTX/fatbin kernels. Depends **only** on `github.com/gomlx/compute` (never on `github.com/gomlx/gomlx`, to avoid circular dependencies).
- **[`github.com/gomlx/onnx-gomlx`](https://github.com/gomlx/onnx-gomlx)**: Converts `.onnx` models to GoMLX models.
- **[`github.com/gomlx/go-huggingface`](https://github.com/gomlx/go-huggingface)**: Hugging Face tools to download model files, iterate datasets, tokenize, and run model implementations in GoMLX.

When navigating the codebase of any related project, read its `.agents/AGENTS.md` file for its directory layout and specific conventions.

---

## Documentation & Git Workflow Conventions

- **Always update `docs/CHANGELOG.md`**: Record every meaningful change in `docs/CHANGELOG.md` with an entry arranged by date of the change (`YYYY-MM-DD`), newest first.
- **Always update `.agents/AGENTS.md`**: Keep `.agents/AGENTS.md` (commonly symlinked to `GEMINI.md` or `CLAUDE.md`) up to date whenever architecture, directory structure, build steps, conventions, or non-obvious nuances change.
- **Always update user-facing backend documentation**: Whenever backend configuration options, environment variables, runtime requirements, or major user-visible capabilities change, update both [`README.md`](../README.md) (plus the package doc comment in [`backend.go`](../backend.go)) and the GoMLX website docs at `../gomlx.github.io/content/docs/backends.md` (when the sibling `gomlx.github.io` repo is present).
- **Never commit or push without explicit approval**: Never run `git commit` or `git push` unless explicitly asked by the user. Leave modified and new files uncommitted in the working tree for review.

--

## Optimizations

- A large part of this project is making the backend as efficient as possible -- sometimes having to make some trade-off between efficiency, memory, compile-time, maintainability (not making the code too complicated or brittle).
- Notes on optimizaitons and benchmarks used so far are in `docs/Optimizations.md`. When optimizing something always add to the end of it what was done (or discarded), and results on the benchmark used. Even when it doesn't work,
  it's important to take notes on what was attempted and didn't work.
- When optimizing a model or a target benchmark, always expand the optimization to cover related cases: different data-types or variations that may be useful for other models/users.

---

## Licensing & Attribution Conventions

All CUDA kernels in this repository live under `kernels/gomlx/` and are authored natively for GoMLX under Apache-2.0 (with `kernels/gomlx/quant.cu` crediting `ggml`/`llama.cpp` for the GGML quantization block format specifications):

- **Avoid GPL / AGPL / proprietary code** — never copy kernels from GPL-licensed projects or NVIDIA proprietary sources.
- If third-party Apache-2.0/MIT/BSD code is ever imported in the future, preserve all original copyright headers and add a root `THIRD_PARTY_NOTICES.md` with full license texts.

---

## Go Coding Style & Conventions

### Minimal External Dependencies (No Testify)

- Keep external dependencies minimal, especially for tests.
- **Do NOT use or import `github.com/stretchr/testify`** (`assert`, `require`, etc.) anywhere in this repository.
- Use standard Go `testing` primitives (`t.Fatalf`, `t.Errorf`, `t.Run`) and `github.com/gomlx/compute/support/testutil`.
- Never depend on `github.com/gomlx/gomlx` (depend only on `github.com/gomlx/compute`) to avoid circular module dependencies.

### Error Handling

- Wrap errors with stack traces using `github.com/pkg/errors` (`errors.Errorf`, `errors.Wrapf`, `errors.WithMessagef`).
- Format errors with `"%+v"` when logging or printing stack traces.
- Wrap unsupported operations, dtypes, or option combinations with `compute.ErrNotImplemented` so GoMLX and `backendtest` can fall back or skip cleanly.

### Modern Go Style

- Use modern `for range` constructs where applicable.
- Use generics where appropriate.
- Use standard library `slices` and `maps` packages for slice and map operations.

### Follow Existing Patterns & Avoid Large Files

- Before writing new code, read neighboring files in the same package to match established conventions (buffer/stream management, residency handles, dtype dispatch, error wrapping).
- **Avoid monolithic files**: Keep source files focused and scannable. Split per-op (or op-family) implementations larger than ~200 lines into their own dedicated files.

### Copyright Headers

- Original Go and CUDA source files start with:
  ```go
  // Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0
  ```
- Auto-generated files (`gen_*`) omit the copyright header and instead carry a comment identifying the generator tool.

### Compliance Tests & Benchmarks

- Generic backend tests and benchmarks belong in `github.com/gomlx/compute/support/backendtest` (`backendtest.RunAll` and `backendtest.RunAllBenchmarks`), rather than duplicating generic tests inside this repository.
- Backend tests should gracefully skip missing capabilities or dtypes (`testutil.SkipIfMissing`, `testutil.SkipIfMissingDType`, `testutil.SkipIfMissingDynamicShapes`, or `compute.IsNotImplemented(err)`).

### Profiling (`profile.go`, `builder.go`, `executable.go`, EXPERIMENTAL)

- Implements `compute.Builder.{PushAnnotation,PopAnnotation,CurrentAnnotation}` retaining `irNode.annotations` across compile-time fusion maps (`multiDenseSkipped`, `elemVMSkipped`, `multiSliceSkipped`, `qkvPrepSkipped`, `layerNormSumSkipped`) and `profile.BackendProfiler` (`AttachProfiler`, `DetachProfiler`, `HasAnnotatedExecutables`).
- Advertises `Capabilities.Profiling = {Annotations: true, RuntimeToggle: true, OpTimers: true, Timeline: true}`. When a `profile.Session` is actively recording, `Executable.Execute()` dynamically bypasses CUDA Graph replay and multi-stream `graphForkScheduler` to bracket each op with GPU stream `cuEventRecord` / `cuEventElapsedTime` (plus a stream-base anchor event for Perfetto timeline offsets), resuming CUDA Graph replay immediately on `Pause()` / `Stop()`.
