# Seppia · Core Architectural Principles & Invariant Contract

**Seppia** is a standalone, zero-Python C++20/CUDA LLM inference engine and multi-protocol agentic serving stack targeting 16–32 GB NVIDIA GPUs (**CMP 170HX `sm_80`**, **RTX 3090 `sm_86`**, **RTX 4090 `sm_89`**, **RTX 5090 `sm_120a`**).

This document defines the concise architectural principles, six-layer invariants, seam contracts, and verification discipline that govern the codebase. For full subsystem blueprints, dataflow diagrams, memory formulas, and multi-GPU / router specifications, see **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**, **[docs/MODULES.md](docs/MODULES.md)**, and **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)**.

---

## 1. Scope & Supported Model Families

Seppia auto-detects and executes both **Hugging Face Safetensors** directories and **GGUF v3** single-file checkpoints (`src/models/common/registry.{h,cpp}`) across two production model families:

- **`Qwen4-35B-A3B` (`src/models/qwen4/`):** 40-layer `3:1` hybrid (`30 × Gated DeltaNet` linear recurrent layers + `10 × QSA` `D = 256` block-sparse GQA layers), `256` routed + `1` shared MoE (`top-8 + 1`), `4`-stream mHC residual highway, optional `20.5B` Per-Layer Embeddings (`PLE`, zero-VRAM `mmap` streaming via `--ple-path`), Qwen4 ViT + 3D M-RoPE vision, dynamic `--max-batch 1..8` continuous batching, `PP=2` / `TP=2` PCIe multi-GPU execution, and `Native MTP` / `Hybrid MTP` / `DFlash2` speculative decoding.
- **`Inkling-2-Mini` (`src/models/inkling2/`):** 24 physical layers executed as `48` logical visits (`0..5`, `[6, 18) × 3` loop passes with rank-64 cross-pass gates, `18..23`), `8` global full-attention visits + `40` sliding-window (`1024`-token) visits (`D = 128`, ALiBi-relative bias), `128`-expert `NVFP4`/`MXFP8`/K-quant MoE (`top-8`), per-visit activation edits (`--ablate` / `--steer`), 23-layer ViT vision tower, and `DSpark` / `Hybrid` speculative decoding.

---

## 2. Six-Layer Acyclic DAG & Build Discipline

Dependencies flow strictly downward with zero cycles (`CMakeLists.txt`):

```text
core/ -> kernels/ -> nn/ -> models/{common,inkling2,qwen4}/ -> engine/ -> serve/ -> cli/
```

1. **Zero-NVCC `.h` Boundary:** Every `.h` file under `include/seppia/` and `src/` compiles cleanly with host C++20 compilers (`g++`, `clang++`, `cl /W4`). Device `__device__` templates and inline PTX live strictly in `.cuh` files included only by `.cu` translation units.
2. **CUDA-Free Upper Stack:** `seppia_serve`, `seppia_text`, `seppia_image`, and `seppia_engine_host` never link CUDA headers or `cudart`, enabling sub-10-second CPU test builds (`SEPPIA_ENABLE_CUDA=OFF`) across Linux, Windows, and Apple Silicon macOS.
3. **Explicit CMake Targets on `nn/` and `models/`:** `seppia_nn` (`src/nn/`), `seppia_models_common{_host,}` (`src/models/common/`), `seppia_model_qwen4{_host,}`, and `seppia_model_inkling2{_host,}` list every source file explicitly—zero `GLOB` or `GLOB_RECURSE` on neural primitives or model runtimes.
4. **One Primitive Per File Pair in `src/nn/`:** Trivially copyable, non-polymorphic (`static_assert(!std::is_polymorphic_v<...>)`) primitives (`ctx.h`, `tensor.h`, `norm`, `rope`, `linear`, `mlp`, `embedding`, `attn`, `moe`, `head`) with zero virtual dispatch on inference hot paths.

---

## 3. Memory & Execution Invariants

All weights, KV caches, recurrent states, drafter rings, and scratch workspaces allocate once during `open_engine()` (`src/engine/cuda/live.cpp`). **Zero device or pinned-host allocations occur inside prefill or decode loops.**

- **Single-Source Scratch Sizing (`nn::Ctx`, `src/nn/ctx.h`):** Every forward pass sizes its peak workspace by running once under `nn::Ctx::measure()` (`scratch.base == nullptr`) and executes over a preallocated `cuda::Arena` via `nn::Ctx::over(ptr, bytes, stream)` with LIFO `c.scope()` guards. Non-LIFO lifetimes and persistent `[0, ∞)` CTA atomic counters pack via `layout::pack_slots()` (`src/core/host/layout.{h,cpp}`).
- **Stable Virtual Addresses (`cuda::Heap`, `src/core/cuda/heap.{h,cpp}`):** Weight and KV pools reserve contiguous CUDA VMM virtual address ranges (`cuMemGetAllocationGranularity(MINIMUM)`) before CUDA Graph capture so captured device pointers never relocate.
- **Weight-Stationary Continuous Batching (`--max-batch 1..8`):** Shared-weight projections (`mHC` INT8 MMA, `Dense` GEMVs, `256`-expert `MoE` router + `up`/`down`/`wgemm`, `LmHead`) batch across `M = b_bucket × m_stride <= 64` (`1.0×` weight read, `0` silent BF16 `dequant_rows` fallbacks), while sequence-indexed state (`QSA` indexer, `GQA` Split-K decode with per-lane `eff_splits`, `GDN` conv1d + WY recurrent state, `PLE` dilated conv1d, penalties) executes isolated per lane (`grid.z = lane`) with inactive lanes bound to a writable 1-block `dummy_slot`.
- **Multi-Slot `SlotPool`, `~2 ms` HBM2e Fork & SRPF Preemption (`src/engine/cuda/{slot_pool,live}.cpp`):**
  - `SlotPool` resolves prefix reuse across: (1) `0 ms` VRAM-resident `extend` / `checkpoint`, (2) `~2 ms` intra-GPU HBM2e D2D `clone_slot_checkpoint` from busy or idle sibling slots (`0` PCIe/SSD I/O), and (3) 3-tier `tier::Store` restore (`HostRam` L2 → `DiskStore` `O_DIRECT` NVMe L3).
  - Slice-Reentrant Chunked Prefill (`SRPF`, `--prefill-slice`, default `4096`) interleaves `2` decode/verify bursts with `1` prefill slice on disjoint prefill buffers so short prompts maintain sub-second TTFT during long background prefills.
- **5-Point NVMe SSD Write-Endurance Guardrails (`0 B/tok` Decode I/O, `125× → ~1×` Write Amplification):**
  1. Per-slot `checkpoint_dirty` bit skips writeback on clean/restored/forked slot eviction (`skipped_parks++`).
  2. Lazy eviction-only parking + `tier::HostRam` L2 DDR4 write-back coalescing (`!ev.superseded` spills to NVMe only on cold L2 LRU eviction).
  3. `--min-park-tokens 4096` (`SEPPIA_MIN_PARK_TOKENS`) skips flash writes for short prompts.
  4. `--min-park-delta-tokens 4096` (`SEPPIA_MIN_PARK_DELTA_TOKENS`) skips redundant `.kv` rewrites for minor prefix extensions, and `DiskStore` throttles read-hit `mtime` updates to `>= 300 s`.
  5. Lifetime `bytes_written`, `bytes_read`, `park_ops`, `restore_ops`, and `skipped_parks` report live under `parking.{host,disk}` in `GET /v1/stats`.

---

## 4. The Six Public Seams (`include/seppia/`)

All runtime variability is isolated behind six NVCC-free headers in `include/seppia/` (with kernel-safe POD splits `gpu_facts.h`, `weights.h`, `model_config.h`, `edit_visit.h` free of `<filesystem>`/`<string>`/`<vector>`/`<memory>`) and one public runtime boundary (`include/seppia/engine.h`):

1. **GPU Profile (`include/seppia/{gpu_facts,gpu}.h`, `src/gpu/{host,cuda}/`):** Queries `gpu::Facts` once at startup and resolves `gpu::Profile` (`Precision`, kernel `Paths`, `CtxLimit`, and multi-slot `fit_ctx()`) without `#ifdef` per GPU model in host code.
2. **KV Format (`include/seppia/kv.h`, `src/kernels/attn/`):** Unifies `bf16`, `fp8`, `MFlashKV` (`int8`, `k8v4`, `int4`, `fp4`, `tq4`, `tq3`), and sub-byte `SealKV` (`seal4`, `seal42`, `seal3`, `seal2`) behind 16-byte aligned `kv::Spec` (`D = 128` and `D = 256`, `4.26 GiB` @ `1M` tokens in `seal42` on `Qwen4-35B-A3B`; see [docs/sealkv.md](docs/sealkv.md)).
3. **KV Storage Tier (`include/seppia/tier.h`, `src/tier/{host,cuda}/`):** `tier::Store` unifying 2 MiB hugepage pinned `HostRam` (L2) and `O_DIRECT` / `FILE_FLAG_NO_BUFFERING` NVMe `DiskStore` (L3) with fingerprint validation and `cuda::Event` DMA fencing.
4. **Speculative Drafter (`include/seppia/draft.h`, `src/models/common/{dflash2,suffix}*`, `src/models/qwen4/mtp.*`, `src/models/inkling2/dspark.*`):** `draft::Drafter` (`none`, `dspark`, `dflash2`, `mtp`, `suffix`, `hybrid`) with fixed-address device `Proposal` buffers, hidden-state tap capture, terminal `finish_round` bit-exact sync, and multi-slot `*_slot()` hooks.
5. **Weight Container & Policy (`include/seppia/{weights,weights_policy}.h`, `src/weights/`, `src/kernels/{dense,moe}/`):** Trivially copyable `weights::Dense` and `weights::Expert` views spanning `BF16`, `FP8`, `INT8`, GPTQ `INT4`, `NVFP4`, `MXFP8`, `MXFP4`, and GGUF K/I-quants (`Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`).
6. **Activation Edits (`include/seppia/{edit_visit,edit}.h`, `src/models/inkling2/edit.{h,cpp}`):** Zero-overhead-when-inactive directional ablation and activation steering (`<= 40 B` `edit::Visit` POD).

---

## 5. Multi-GPU, Agentic Protocols & Verification Contract

- **Non-NVLink PCIe Multi-GPU (`src/core/cuda/{peer,allreduce}.*`):** `--devices 0,1 --parallel pp` pipelines stages over `cuda::PeerLink` (direct P2P or automatic `2 × 4 MiB` pinned host bounce); `--devices 0,1 --parallel tp` shards heads and experts across `TpWorker` ranks synchronized by custom 1-shot BF16 `cuda::AllReduce2` with `%globaltimer` watchdog fault recovery.
- **Agentic Protocol Fidelity & Cluster Routing (`src/serve/`, `src/text/`, `tools/seppia-router/`):** Serves OpenAI `/v1/chat/completions`, stateful OpenAI `/v1/responses`, and Anthropic `/v1/messages` with `DriftMap` Token-In-Token-Out (`TITO`) zero-re-tokenization prefix stability, paired with `tools/seppia-router` for multi-card prefix-affinity routing (see [tools/seppia-router/README.md](tools/seppia-router/README.md)).
- **Five-Gate Verification Discipline:**
  1. **Static Perf-Lint (`python3 scripts/perf_lint.py --strict`):** Zero hot-path syncs/allocs, zero `cudaDeviceSynchronize`, zero mutable `__device__` mailboxes, zero unbounded pins, zero `getenv` leaks ([docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)).
  2. **Zero-Spill SASS Audit (`ptxas` + `cuobjdump`):** `0` stack frame, `0` spill loads/stores, and `0` SASS `STL`/`LDL` across production CUDA kernels.
  3. **CPU Suite (`ctest -L cpu`):** Deterministic unit tests covering parsers, tokenizers, TITO `DriftMap`, `SlotPool` math, `DiskStore`, and HTTP protocols without a GPU.
  4. **L0 GPU Suite (`ctest -L l0`, `RESOURCE_LOCK gpu`):** Synthetic kernel parity against FP64 CPU oracles (`-fno-fast-math -ffp-contract=off`), `AllReduce2` soak/timeout tests, and bit-lock hashes.
  5. **L1 & L2 Model Suites (`ctest -L l1` & `seppia validate`):** Full-model teacher-forced logit KL/top-1, eager-vs-CUDA-Graph bit-identity, multi-turn reuse, and `PP=2`/`TP=2` parity.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete technical specification and [docs/roadmap.md](docs/roadmap.md) for optimization history.
