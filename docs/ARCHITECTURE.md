# Seppia System Architecture Specification

**Repository:** `https://github.com/leinasi2014/170hx-seppia-mflashkv-qwen4`  
**Binary & Root C++ Namespace:** `seppia`  
**Companion Principle Contract:** [DESIGN.md](../DESIGN.md) · **Per-File Module Reference:** [MODULES.md](MODULES.md)

**Seppia** is a bare-metal, zero-Python C++20/CUDA LLM inference engine and agentic serving stack engineered for sub-byte million-token KV caching (`MFlashKV` / `SealKV`), hybrid recurrent-sparse attention (`Qwen4-35B-A3B`) and looped MoE (`Inkling-2-Mini`) execution, dynamic `1..8` multi-request continuous batching, PCIe multi-GPU parallelism (`PP=2` / `TP=2`), and multi-card prefix-affinity routing across 16–32 GB NVIDIA GPUs (`CMP 170HX sm_80`, `RTX 3090 sm_86`, `RTX 4090 sm_89`, `RTX 5090 sm_120a`).

---

## Table of Contents

1. [System Overview & Six-Layer Acyclic DAG](#1-system-overview--six-layer-acyclic-dag)
2. [Model Architectures & Hybrid Execution](#2-model-architectures--hybrid-execution)
3. [`MFlashKV` & `SealKV` Million-Token Sub-Byte KV Subsystem](#3-mflashkv--sealkv-million-token-sub-byte-kv-subsystem)
4. [Dynamic Multi-Request Continuous Batching (`--max-batch 1..8`)](#4-dynamic-multi-request-continuous-batching---max-batch-18)
5. [Multi-GPU Execution (`PP=2` Pipeline & `TP=2` Tensor Parallelism)](#5-multi-gpu-execution-pp2-pipeline--tp2-tensor-parallelism)
6. [Serving Stack, Agentic Protocol Fidelity & Multi-GPU Prefix-Affinity Router](#6-serving-stack-agentic-protocol-fidelity--multi-gpu-prefix-affinity-router)
7. [Performance Engineering & Zero-Spill Discipline](#7-performance-engineering--zero-spill-discipline)

---

## 1. System Overview & Six-Layer Acyclic DAG

### 1.1 Six-Layer Dependency Graph

Seppia enforces a strict downward-only directed acyclic graph (DAG) across six architectural layers inside `src/`, paired with six NVCC-free public seam headers under `include/seppia/` and a standalone zero-dependency Go 1.21 cluster router under `tools/seppia-router/`:

```text
core/ -> kernels/ -> nn/ -> models/{common,inkling2,qwen4}/ -> engine/ -> serve/ -> cli/
```

```mermaid
flowchart TD
    Router["tools/seppia-router (Go 1.21 Prefix-Affinity Router)"]
    CLI["Layer 6 · src/cli/ (seppia serve | bench | validate | suffix-build)"]
    Serve["Layer 5 · src/serve/ + src/text/ + src/image/ (CUDA-Free HTTP/SSE, ChatFormat, TITO DriftMap)"]
    Engine["Layer 4 · src/engine/{host,cuda}/ + src/tier/{host,cuda}/ (Scheduler, LiveEngine, SlotPool, L2/L3 KV Tiers)"]
    ModelsCommon["Layer 3a · src/models/common/ (ModelRuntime, GraphCache, DFlash2, SuffixIndex, QCache)"]
    ModelQ4["Layer 3b · src/models/qwen4/ (Qwen4-35B-A3B: GDN + QSA + 256-MoE + mHC + PLE + MTP)"]
    ModelI2["Layer 3c · src/models/inkling2/ (Inkling-2-Mini: 48-Visit Looped MoE + DSpark + ViT)"]
    NN["Layer 2 · src/nn/ (Ctx, Tensor, Norm, RoPE, Linear, Mlp, Embedding, Attn, MoE, Head)"]
    Kernels["Layer 1 · src/kernels/{common,attn,gdn,moe,dense,norm,rope,head,control,blas}/"]
    Core["Layer 0 · src/core/{host,cuda}/ + src/weights/ + src/gpu/ (VMM Heap, Arena, AllReduce2, PeerLink, GGUF/Safetensors)"]

    Router -->|"HTTP/1.1 SSE"| CLI
    CLI --> Serve
    CLI --> Engine
    Serve --> Engine
    Engine --> ModelsCommon
    Engine --> ModelQ4
    Engine --> ModelI2
    ModelQ4 --> ModelsCommon
    ModelI2 --> ModelsCommon
    ModelsCommon --> NN
    ModelQ4 --> NN
    ModelI2 --> NN
    ModelQ4 --> Kernels
    ModelI2 --> Kernels
    NN --> Kernels
    Kernels --> Core
    Engine --> Core
```

| Layer | Directories | CMake Targets | Architectural Contract |
|---|---|---|---|
| **0 · Core & Hardware Seams** | `src/core/{host,cuda}/`, `src/weights/`, `src/gpu/{host,cuda}/` | `seppia_core_host`, `seppia_core_cuda`, `seppia_weights`, `seppia_gpu_host`, `seppia_gpu_cuda` | Zero ML or model-family concepts. Owns `MappedFile` (`mmap`), GGUF v3 & Safetensors zero-copy bundles, `perf::State`, CUDA VMM `Heap`, lifetime-packed `Arena`, `Graph`, `PeerLink`, `AllReduce2`, and runtime `gpu::Facts`. |
| **1 · Compute Kernels** | `src/kernels/{common,attn,gdn,moe,dense,norm,rope,head,control,blas}/` | `seppia_kernels_*` (+ `*_120a` object targets) | Pure stateless CUDA/PTX primitives. Zero dynamic memory allocation, zero stream syncs, zero mutable `__device__` globals. All `.h` headers are 100% NVCC-free; device templates live in `.cuh`. |
| **2 · Neural Primitives** | `src/nn/` | `seppia_nn` (explicit source list, zero `GLOB`) | Trivially copyable, non-polymorphic (`static_assert(!std::is_polymorphic_v<...>)`) PyTorch-style building blocks: one primitive per file pair (`ctx.h`, `tensor.h`, `norm`, `rope`, `linear`, `mlp`, `embedding`, `attn`, `moe`, `head`). |
| **3 · Model Runtimes** | `src/models/common/`, `src/models/qwen4/`, `src/models/inkling2/` | `seppia_models_common{_host,}`, `seppia_model_qwen4{_host,}`, `seppia_model_inkling2{_host,}` | `models/common/` is 100% model-agnostic (`ModelRuntime`, `GraphCache`, `DFlash2`, `SuffixIndex`, `qcache`). Family folders own weights, forward passes, state, and family-specific kernels under `models/<family>/kernels/`. |
| **4 · Engine & Tiering** | `src/engine/{host,cuda}/`, `src/tier/{host,cuda}/` | `seppia_engine_host`, `seppia_engine_cuda`, `seppia_tier_host`, `seppia_tier_cuda` | `Options` resolution (single non-CLI `getenv` site), bounded `Scheduler`, `LiveEngine`, multi-slot `SlotPool`, and 3-tier KV cache hierarchy (`VRAM` ↔ `HostRam` ↔ `DiskStore`). |
| **5 · Serving, Text & Vision** | `src/serve/`, `src/text/`, `src/image/`, `web/index.html` | `seppia_serve`, `seppia_text`, `seppia_image` (100% CUDA-free) | BPE tokenizer, Jinja2 chat renderer, `DriftMap` TITO cache stabilizer, O(1) `StreamParser`, PNG/JPEG/WebP decoder, and OpenAI / Responses / Anthropic HTTP/SSE endpoints. |
| **6 · CLI & Companion Router** | `src/cli/`, `tools/seppia-router/` | `seppia` binary, `seppia-router` Go binary | Unified CLI (`serve`, `bench`, `validate`, `suffix-build`) and zero-dependency Go multi-GPU prefix-affinity reverse proxy. |

### 1.2 `nn::Ctx` Dual-Pass Single-Source Scratch Sizing

Traditional C++ inference engines suffer from dual-maintenance bugs where manual workspace byte formulas drift from actual forward-pass tensor shapes. Seppia eliminates this class of defects via `nn::Ctx` (`src/nn/ctx.h`) backed by dual-pass `Bump` (`src/core/host/bump.h`):

1. **Measure Mode (`nn::Ctx::measure()`, `is_measuring() == true`):** `scratch.base` is `nullptr`. Running the exact production forward function advances `scratch.offset` (256-byte aligned by default) and tracks high-water `peak_bytes` across nested RAII `auto s = c.scope();` blocks without touching the GPU or launching kernels.
2. **Bind / Execute Mode (`nn::Ctx::over(mem, bytes, stream)`):** Binds `Bump::over(mem, bytes)` onto a preallocated `cuda::Arena` slice. The identical forward function executes against live device pointers, rewinding `scratch.offset` deterministically in LIFO order as `Ctx::Scope` guards exit. Overrunning `Bump::limit` fails fast at the host boundary before any kernel launch.

For non-LIFO or persistent cross-kernel buffers (such as zero-initialized atomic CTA counters that must never alias transient scratch), `layout::pack_slots()` (`src/core/host/layout.{h,cpp}`) packs `[first_step, last_step]` lifetime intervals greedily largest-first while assigning persistent counters `[0, ∞)` lifetime in `cuda::Arena`.

### 1.3 Zero-Python Runtime, RAII GPU Ownership & Zero Hot-Path Allocations

- **Zero Python / Zero Framework Dependency:** Model weights load directly via `os::MappedFile` (`mmap` / `CreateFileMappingW`) through `checkpoint::Bundle` (`src/core/host/checkpoint.{h,cpp}`), unifying sharded Hugging Face Safetensors and single-file GGUF v3 checkpoints behind `Uploader` (`2 × 64 MiB` pinned bounce buffers + 4-thread parallel `pread` pool in `src/core/cuda/uploader.{h,cpp}`).
- **RAII GPU Primitives:** Every CUDA handle is owned by a move-only RAII type in `src/core/cuda/`:
  - `cuda::Heap` (`heap.{h,cpp}`): CUDA Driver Virtual Memory Management (`cuMemAddressReserve` + `cuMemCreate` + `cuMemMap` at `cuMemGetAllocationGranularity(MINIMUM)`), reserving contiguous virtual address space up front so CUDA Graph device pointers never relocate.
  - `cuda::Arena` (`arena.{h,cpp}`), `cuda::DeviceBuffer`, `cuda::PinnedHost` (2 MiB hugepage-backed when available), `cuda::MappedHost` (zero-copy `cudaHostAllocMapped`), `cuda::OwnedStream`, `cuda::Event`, and `cuda::Graph`.
- **Zero Runtime `cudaMalloc` After Initialization:** Once `open_engine()` (`src/engine/cuda/live.cpp`) finishes loading model weights, constructing the speculative drafter, fitting `max_ctx_tokens` against remaining free VRAM, and sizing multi-slot `StageState` arenas (`finalize_ctx_and_graphs()`), **zero device or pinned-host allocations occur on the prefill or decode hot path**. Idle CUDA thread-local stack memory is reclaimed prior to VRAM fitting via `cudaDeviceSetLimit(cudaLimitStackSize, 0)` in Release builds.

---

## 2. Model Architectures & Hybrid Execution

`models::detect_model()` (`src/models/common/registry.{h,cpp}`) inspects `config.json` or GGUF `general.architecture` metadata at startup and dispatches to the self-contained model family runtime implementing `models::ModelRuntime` (`src/models/common/model.h`).

| Architectural Dimension | `Qwen4-35B-A3B` (`src/models/qwen4/`) | `Inkling-2-Mini` (`src/models/inkling2/`) |
|---|---|---|
| **Topology** | 40 physical layers (`3:1` hybrid: `30 × GDN` + `10 × QSA`) | 24 physical layers executed as **48 logical visits** (`0..5`, `[6,18) × 3` loop passes, `18..23`) |
| **Hidden Dimension** | `2048` (`4`-stream mHC residual state `4 × 2048 = 8192`) | `2304` (cross-pass rank-`64` message gates on looped layers) |
| **Attention / Sequence Mixing** | `30` Gated DeltaNet (`16` K / `32` V heads × `128`, `conv_k = 4`) + `10` QSA/GQA (`16` Q / `2` KV heads × `D = 256`, `rotary_dim = 64`, `theta = 1e7`) | `8` global full-attention visits (`l ∈ {5, 11, 17, 23}`) + `40` sliding-window visits (`window = 1024`); `24` Q / `8` KV heads × `D = 128`, ALiBi-relative bias (`d_rel = 16`) |
| **Sparse Attention Indexer** | QSA FP8 block-sparse indexer (`4` Q / `1` KV × `128`, `4:1` compression, `2048`-token active budget = `512` blocks) | Dense full visits + `1024`-token circular BF16 rings on sliding visits |
| **MoE Feed-Forward** | `256` routed experts (`top-8`, `inter = 512`) + `1` sigmoid-gated shared expert (`inter = 512`) | `128` routed experts (`top-8`, `inter = 1152`), native `NVFP4` / `MXFP8` / GGUF K-quants |
| **Vocabulary & Embeddings** | `248,320` vocab + optional **`20.5B` PLE** (`3`-gram × `16` heads, `conv_k = 4` at layer 1) | `200,058` vocab (`201,024` padded) + per-visit KLE/PLE adapters & activation edits |
| **Multimodal Vision** | Qwen4 ViT tower + 3D interleaved M-RoPE (`apply_imrope_neox_bf16`) | 23-layer ViT tower (`40 × 40` px/tile, `609 MiB` weights) |
| **Speculative Drafters** | `Native MTP`, `Hybrid MTP` (MTP + `SuffixIndex`), `DFlash2` block diffusion (`block_size = 8`), `Hybrid DFlash2` | `DSpark` 3-layer drafter (`max_tokens = 7`, shortlist + Markov head), `SuffixIndex`, `Hybrid` |

### 2.1 `Qwen4-35B-A3B` Hybrid Execution (`src/models/qwen4/`)

```mermaid
flowchart LR
    Tok["Token IDs + Optional PLE 3-Gram Hashes"] --> Emb["Embedding (--embed-host MappedHost or VRAM) + broadcast_hc_init (4 x 2048)"]
    Emb --> Block0["Layer 0: mHC -> GDN -> mHC -> 256-MoE + Shared"]
    Block0 --> PLE["Layer 1: PLE 20.5B N-Gram Gather -> Gated Value -> Dilated Conv1D (k=4, d=3)"]
    PLE --> GDN["30 x GDN Layers (l+1 % 4 != 0): Conv1D(k=4) + WY Delta Rule State [32, 128, 128]"]
    GDN --> QSA["10 x QSA Layers (l+1 % 4 == 0): FP8 4:1 Indexer (Top-512 Blocks) + D=256 GQA + SealKV"]
    QSA --> Head["Final mHC Mix + Pruned/Batched LmHead (248,320 Vocab)"]
```

1. **3:1 Hybrid Gated DeltaNet (`GDN`) + Query-Sparse Attention (`QSA`):**
   - Every layer `l` where `(l + 1) % 4 != 0` (`30` layers total) runs **Gated DeltaNet** (`src/kernels/gdn/`): fused causal depthwise `conv1d_silu` (`conv_k = 4` across `qkv_dim = 2 * 16 * 128 + 32 * 128 = 8192` channels), exponential decay / beta gating (`compute_gates`), Householder/WY recurrent delta-rule state update (`recurrent_step_fused` over FP32 state `[32, 128, 128]` = `2 MiB/layer`, `62.81 MiB` total across all 30 GDN layers — strictly $O(1)$ in sequence length), and `rms_norm_gated_sigmoid_q8` feeding the output projection directly in Q8.
   - Every fourth layer `l ∈ {3, 7, 11, ..., 39}` (`10` layers total) runs **QSA + `D = 256` GQA** (`src/kernels/attn/{qsa_indexer.cu,gqa_decode.cu,gqa_prefill.cu}`): `16` query heads and `2` KV heads (`8:1` GQA) with partial NeoX RoPE (`rotary_dim = 64`, `rope_theta = 10,000,000`) and per-head output sigmoid gating. An auxiliary `4`-head `D = 128` indexer compresses every `4` keys into one normalized FP8 E4M3 descriptor (`qsa_index_append`), scores all historical blocks, and selects the top `512` 4-token blocks (`2,048` active tokens) once context exceeds `2,048` tokens.
2. **4-Stream mHC Residual Highway (`HcWeights`, `qwen4_kernels.cu`):**
   - Hidden activations propagate as a 4-stream tensor `[M, 4 × 2048]` initialized by `broadcast_hc_init`. Before each sub-layer (`hc_attn`, `hc_mlp`, and `hc_head`), `grouped_rms_norm_bf16` normalizes the 4 streams, `hc_down_inject_silu_int8` projects `8192 → 256 (+ 4)` via INT8 Tensor Core `mma.sync.aligned.m16n8k32` with Split-K = 4, and `hc_up_pre_mix_int8` expands mixing gates `256 → 8192`, blends the 4 streams into a `[M, 2048]` branch input, optionally records speculative drafter hidden taps, and quantizes the branch input to Q8 on the fly. After the sub-layer, `hc_post_combine` fuses routed MoE + sigmoid-gated shared expert addition, 4-stream weighted residual injection, and the **next** sub-layer's `grouped_rms_norm_bf16` (+ Q8 quantization) into a single kernel pass.
3. **`256`-Expert Routed + Shared MoE (`top-8 + 1`):**
   - Each layer pairs `256` routed SwiGLU experts (`top_k = 8`, `inter_size = 512`) with `1` always-active shared SwiGLU expert (`shared_inter_size = 512`) gated by a learned scalar logit (`shared_gate_inp`, fused as a piggyback row inside `kernels::dense::router`).
4. **Zero-VRAM `--embed-host` & `20.5B` Per-Layer Embeddings (`PLE`):**
   - `--embed-host` (`SEPPIA_EMBED_HOST=1`) maps the BF16 token embedding table (`248,320 × 2048 × 2 ≈ 970 MiB`) into pinned `cuda::MappedHost` RAM so `LmHead` / drafters share weights while only active token rows cross PCIe per step.
   - The `20.5B`-parameter PLE table (`src/models/qwen4/ple.{h,cpp}`, `--ple-path`) hashes token `3`-grams (`splitmix64` multipliers across `(3 - 1) × 8 = 16` sub-heads, `embed_dim = 2048`) directly from read-only `os::MappedFile` shards in **zero GPU VRAM**. During decode and prefill, an asynchronous background `PlePretouchWorker` pre-faults OS pages while double-buffered `PinnedHost` rings (`ple_host_ring`, `prefill_ple_ring`) stream gathered FP8/BF16 rows on `ple_copy_stream` overlapped via `ple_ready_event` with Layer 0 execution, feeding Layer 1's key/query gated value projection and dilated depthwise `conv1d` (`conv_k = 4`, `dilation = 3`, state `[9, 8192]`).
5. **Qwen4 Speculative Decoding Suite (`qwen4_spec.cpp`, `mtp.cpp`, `dflash2.cpp`):**
   - **Native MTP (`--drafter mtp`):** Single-layer Qwen4 Multi-Token Prediction module sharing embeddings/unembed, featuring dynamic vocabulary tiering (`65,536` / `98,304` / `151,648` / `248,320`) and dedicated `GraphCache<MtpGraphKey, 32>` modes (`advance_full`, `propose_full`, `advance_d1`, `tail_after_d1`).
   - **Hybrid MTP (`--drafter hybrid` without external DFlash2 path):** Combines `MtpDrafter` with CPU-resident `draft::SuffixIndex` (`512K` rolling session history + optional read-only `mmap` Tier-2 `.bin` corpus built by `seppia suffix-build`), grafting high-confidence $n$-gram continuations onto `d1` MTP proposals at near-zero GPU cost.
   - **`DFlash2` Block Diffusion (`--drafter dflash2` / `--drafter-path`):** Parallel non-causal block drafter (`src/models/common/dflash2.{h,cpp}`, `dflash2_kernels.cu`) conditioned on multi-layer target hidden taps via grouped depthwise convolutions (`grouped_conv_add_norm`), INT4 group-128 GEMVs / Q6_K top-$k$ head, and low-rank bilinear `selector_walk` codebook decoding (`block_size = 8` → `7` draft tokens in one forward pass, multi-slot capable for `--max-batch 1..8`).

### 2.2 `Inkling-2-Mini` Looped MoE Execution (`src/models/inkling2/`)

- **48-Visit Looped Transformer (`inkling2_loop`):** `24` physical weight layers execute as `48` logical visits: entry layers `0..5` (1 pass), middle loop block `[6, 18)` traversed **3 times** (`3 × 12 = 36` visits) with low-rank (`gate_rank = 64`) cross-pass residual message gates, and exit layers `18..23` (1 pass).
- **Hybrid Sliding + Global Attention without RoPE:** `40` visits use `1,024`-token circular BF16 sliding-window rings (`160 MiB` fixed VRAM), while `8` visits (`l ∈ {5, 11, 17, 23}`) run global full attention up to `1.4M` tokens with learned relative position biases (`d_rel = 16`, `rel_extent = 1024`) and logarithmic attention scaling.
- **Block-Scaled MoE & `DSpark` Drafter:** `128` routed experts (`top-8`, `inter = 1152`) execute directly from `NVFP4` (including automatic GGUF `ggml_type = 40` to native interleaved `nvfp4` reorder via `src/models/common/nvfp4_reorder.{h,cpp}`) or `MXFP8`, using hardware block-scaled Tensor Core MMA (`*_120a.cu`) on `sm_120a` Blackwell and software-pipelined BF16 MMA on `sm_80`/`sm_86`/`sm_89`. Speculative decoding uses `draft::Dspark` (`src/models/inkling2/dspark.{h,cpp}`), a 3-layer shortlist + Markov drafter (`max_tokens = 7`) replayed inside CUDA 12.8 conditional `SWITCH` graphs when supported.

---

## 3. `MFlashKV` & `SealKV` Million-Token Sub-Byte KV Subsystem

### 3.1 Quantized KV Formats & `SealKV` (`4+2` Viterbi Trellis + Block-Sparse QSA)

All full-attention KV formats conform to `seppia::kv::Spec` (`include/seppia/kv.h`), storing 16-token blocks (`block_tokens = 16` for all low-bit formats) with 16-byte aligned `k_block_bytes`, `v_block_bytes`, and `aux_block_bytes`:

- **`MFlashKV` Low-Bit Codecs (`src/kernels/attn/{kv_codec.cuh,decode_lb.cu,prefill_lb.cu}`):**
  - `int8` (`8/8`-bit), `k8v4` (`8`-bit Key + `4`-bit Value with FWHT Walsh-Hadamard rotation and RMS-normalized scale-free V), `int4`, `fp4` (group-16 E4M3 scales), and TurboQuant `tq4` (`4/4`-bit) / `tq3` (`3/3`-bit).
- **`SealKV` Sub-Byte Trellis Codecs (`seal4`, `seal42`, `seal3`, `seal2` in `src/kernels/attn/{seal_codec.cuh,seal_pack.cu,decode_seal.cu,gqa_decode.cu,gqa_prefill.cu}`):**
  - Partitions each full-attention head into three rollback-proof regions: (1) a `128`-token rotated BF16 **prefix sink** (`[0, 128)`), (2) a **sealed interior** (`[128, M)`) in 16-token blocks, and (3) a `256`-slot circular rotated BF16 **recent ring** (`W_eff = 240`, seal distance `Delta = 208`, leaving 10 untouched guard slots under worst-case `M = 8, commit = 1` speculative rollback).
  - For `D = 256` (`Qwen4-35B-A3B`), each head splits into `h = D / 128 = 2` independent 128-dim FWHT-rotated halves. Each sealed 16-token half-block subtracts an exact pairwise-tree FP32 channel mean (quantized to INT4 + BF16 scale in a `144`-byte `aux` record per half, `288` B per `D = 256` head) and encodes variance-normalized residuals with a warp-specialized `L = 10` centered-boundary tail-biting Viterbi encoder over a 1,024-entry symmetric E2M5 Convolutional Permutation Trellis Codebook (`CPTC`).

#### Exact Per-Format Memory Footprint on `Qwen4-35B-A3B` (`10` Full Layers, `2` KV Heads, `D = 256`)

| KV Format | Key / Val Bits | `k_block` / `v_block` / `aux_block` (per 16 tok/head) | Bytes / Tok (All 10 Layers) | Bits / Scalar | KV Pool @ `1 Mi` (`1,048,576` tok) | Fixed Sink+Ring (`kv::fixed_bytes`) |
|---|---:|---:|---:|---:|---:|---:|
| `bf16` | 16 / 16 | `512 B` / `512 B` / `0 B` (1-tok) | `20,480 B` (`20.00 KiB`) | `16.00` | `20.00 GiB` (`20,480 MiB`) | `0 MiB` |
| `fp8` | 8 / 8 | `256 B` / `256 B` / `0 B` (1-tok) | `10,240 B` (`10.00 KiB`) | `8.00` | `10.00 GiB` (`10,240 MiB`) | `0 MiB` |
| `seal4` | 4 / 4 | `2,112 B` / `2,112 B` / `288 B` | `5,640 B` (`5.51 KiB`) | `4.41` | `5.51 GiB` (`5,640 MiB`) | `7.50 MiB` |
| **`seal42`** | **4 / 2** | **`2,112 B` / `1,088 B` / `288 B`** | **`4,360 B` (`4.26 KiB`)** | **`3.41`** | **`4.26 GiB` (`4,360 MiB`)** | **`7.50 MiB`** |
| `seal3` | 3 / 3 | `1,600 B` / `1,600 B` / `288 B` | `4,360 B` (`4.26 KiB`) | `3.41` | `4.26 GiB` (`4,360 MiB`) | `7.50 MiB` |
| `seal2` | 2 / 2 | `1,088 B` / `1,088 B` / `288 B` | `3,080 B` (`3.01 KiB`) | `2.41` | `3.01 GiB` (`3,080 MiB`) | `7.50 MiB` |

Paired with the QSA FP8 4:1 block-sparse indexer (`320.02 MiB` @ `1,048,576` tokens across 10 full layers) and fixed `62.81 MiB` GDN recurrent/conv state across 30 linear layers, **`Qwen4-35B-A3B` holds a full `1,048,576`-token context in `4.26 GiB` of `seal42` KV VRAM (`4.64 GiB` total sequence state including sink/ring, QSA index, and GDN state)**—fitting `1M` context comfortably on a single GPU while reading only `2,048` sparse tokens per QSA layer during decode.

### 3.2 Multi-Wave `256 MiB` Sparse-Union Prefill Unpack & `1`-Bit `1M` Union Bitmap

Unpacking an entire `1M`-token `SealKV` cache to BF16 during chunked prefill would require `20 GiB` of transient VRAM, while inline per-query CPTC Viterbi LUT decoding inside FlashAttention repeats identical block decompressions across query heads and tiles. Seppia solves both problems with two complementary sparse-union structures:

1. **Multi-Wave Bounded `256 MiB` Sparse-Union Prefill Unpack (`src/kernels/attn/gqa_prefill.cu`):**
   - `compute_seal_prefill_layout()` caps transient BF16 K/V unpack buffers to `k_unpack_wave_blocks = 8,192` sealed 16-token blocks (`131,072` tokens/wave):
     $$\text{Wave KV Scratch} = 2 \times (8192 \times 16) \times 2_{\text{kv\_heads}} \times 256_{D} \times 2\,\text{B} = 2 \times 128\,\text{MiB} = 256\,\text{MiB}$$
   - For sparse continuation chunks (`pos0 + qi >= 2048`), `seal_mark_sparse_union_bmap_kernel` atomically marks every sealed 16-token block referenced by *any* query token in the chunk into a `1`-bit device bitmap `bmap` (`65,536` bits = `8 KiB` at `1 Mi` tokens; `16 KiB` at `2 Mi` `k_gqa_prefill_unpack_max_kv`), and `seal_compact_union_bmap_kernel` prefix-scans `__popc(word)` into a deduplicated `union_sblks[0..union_count)` array.
   - Execution proceeds in waves of at most `8,192` unique sealed blocks: `seal_unpack_selected_to_bf16_kernel` decompresses each unique sealed block **once** into `k_compact`/`v_compact` (`256 MiB`) and stamps `sblk_to_slot[bi] = ((w + 1) << 20) | slot`; `gqa_prefill_sparse_tc_bf16_1w_kernel` then runs Tensor Core BF16 MMA attention over blocks present in wave `w`, merging partial `(acc_m, acc_l, acc_o)` log-sum-exp accumulators across waves accurately.
2. **Decode / Speculative-Verify `1`-Bit `1M+` Union Bitmap (`src/kernels/attn/gqa_decode.cu`):**
   - During width-`M` speculative verification (`M ∈ [2, 8]`), `M` query positions select partially overlapping sets of `512` QSA 4-token blocks. `gqa_build_sparse_union` deduplicates all `M × 512` selections on-GPU so Split-K `gqa_decode` loads each unique KV block once and applies an 8-bit per-query attendance mask `union_masks[u]`:
   - **Direct 8-bit SMEM table (`<= 512K` tokens on `128 KiB` opt-in SMEM):** Uses `k_union_max_smem_bytes = 131,072` (`128 KiB`) of dynamic shared memory (`1` byte per QSA 4-token block up to `k_union_direct_max_slots = 131,072` blocks = `524,288` tokens) to accumulate per-query bitmasks (`1u << mi`) in a single pass.
   - **`1`-Bit Union Bitmap (`1M–2M` tokens within `<= 64–128 KiB` SMEM):** Above the 1-byte direct table limit (or on `sm_86`/`sm_89` devices with `48–64 KiB` opt-in SMEM), `gqa_build_sparse_union` switches to a **`1`-bit bitmap** (`1` bit per QSA block / token slot: `262,144` QSA blocks at `1 Mi` tokens = `32 KiB`; `k_union_large_bitmap_slots = 524,288` QSA blocks = `2 Mi` tokens = `64 KiB`; `1,048,576` 1-bit entries = `128 KiB`), compacting unique active blocks via warp `__popc` scans and reconstructing exact 8-bit `union_masks` without global memory traffic.

### 3.3 Three-Tier KV Hierarchy & 5-Point NVMe SSD Write-Endurance Guardrails

Seppia manages multi-turn conversation state across a coherent three-tier storage hierarchy (`include/seppia/tier.h`, `src/tier/`, `src/engine/cuda/slot_pool.{h,cpp}`):

```mermaid
flowchart LR
    L1["L1 · GPU VRAM (SlotPool[1..8]: KV + QSA + GDN + PLE + Drafter Checkpoints)"]
    L2["L2 · HostRam (src/tier/cuda/host_ram.cpp: 2 MiB Hugepage Pinned DDR4 Slab, cuda::Event Fenced)"]
    L3["L3 · DiskStore (src/tier/host/disk.cpp: O_DIRECT / FILE_FLAG_NO_BUFFERING NVMe .kv Files)"]

    L1 -->|"Evict Dirty Slot (>= 4096 tok)"| L2
    L2 -->|"Async H2D Restore"| L1
    L2 -->|"Cold LRU Spill (!ev.superseded)"| L3
    L3 -->|"2 x 8 MiB Pinned Double-Buffered H2D"| L1
```

- **L1 GPU VRAM (`SlotPool`):** Holds `N = max_batch` resident slots (`extend` at `0 ms`, in-slot `restore_slot_checkpoint`, or `~2 ms` intra-GPU HBM2e `clone_slot_checkpoint` across slots).
- **L2 DDR4 `HostRam` (`src/tier/cuda/host_ram.cpp`, `src/tier/host/slab.{h,cpp}`):** Auto-sized (`--kv-host-budget auto`, bounded by `min(max(2 × full_snapshot, min(RAM/4, 32 GiB)), RAM/2)` and `ram_available_bytes() - 2 GiB`) 2 MiB hugepage pinned slab managed by a first-fit gap allocator with per-entry `cuda::Event` DMA synchronization and disjoint MSB-tagged ID delegation (`k_spill_id_bit = 1ULL << 63`) to L3.
- **L3 NVMe `DiskStore` (`src/tier/host/disk.{h,cpp}`, `src/tier/cuda/make.cpp`):** Fingerprint-validated `SPKV` v1 binary snapshots streamed through `2 × 8 MiB` pinned bounce buffers using `O_DIRECT` + `fdatasync` + `POSIX_FADV_DONTNEED` on Linux (`FILE_FLAG_NO_BUFFERING` on Windows) so multi-gigabyte KV restores never pollute the OS page cache or evict `mmap`'d `20.5B` PLE shards.

#### The 5-Point NVMe SSD Write-Endurance Guardrails (`0 B/tok` Decode I/O, `125× → ~1×` Write Amplification)

Naive per-turn KV persistence rewrites the entire cumulative KV prefix to flash after every short assistant reply, causing up to `125×` write amplification over long agentic coding sessions. Seppia enforces five hardware-protective invariants:

1. **Zero Runtime Decode SSD I/O & Clean-Slot Dirty Bit (`checkpoint_dirty`):** Decode steps never touch L2 or L3 (`0 B/tok` disk I/O). Each `SlotPool::SlotEntry` tracks `checkpoint_dirty` (`true` only after a new prefill completes); evicting an unmodified restored or forked slot skips writeback completely and increments `skipped_parks`.
2. **Lazy Eviction-Only Parking & `HostRam` L2 Dirty Coalescing:** Completed turns stay hot in L1 VRAM (`extend`) until the slot is actually evicted by an incoming non-matching request. Evicted dirty snapshots land in L2 `HostRam` DDR4; prefix-extending turns supersede older L2 slab entries in RAM (`ev.superseded == true`), spilling to L3 NVMe **only** when a cold session is LRU-evicted out of L2 (`!ev.superseded`).
3. **Minimum Park Threshold (`--min-park-tokens 4096`):** Prompts shorter than `4,096` tokens (`SEPPIA_MIN_PARK_TOKENS`, raised from `256`) are faster to re-prefill on GPU than to stage to flash and are never written to L2/L3.
4. **Delta-Extension Coalescing (`--min-park-delta-tokens 4096`) & `300s` Read-`mtime` Throttle:**
   - Before staging any D2H copy to L3, `DiskStore` checks whether an existing on-disk prefix already covers within `min_park_delta_tokens` (`4,096` tokens, `SEPPIA_MIN_PARK_DELTA_TOKENS`) of the new snapshot length; if so, the redundant multi-hundred-MB `.kv` rewrite is skipped (`skipped_parks++`).
   - On L3 cache-hit reads, `DiskStore` updates in-memory `last_used_tick` LRU order on every hit while throttling filesystem `mtime` metadata updates (`k_mtime_touch_interval = 300s` in `src/tier/host/disk.cpp`), eliminating ext4/XFS/NTFS inode journal writes on repeated restores.
5. **First-Class Endurance Telemetry (`GET /v1/stats`):** `tier::Usage` (`include/seppia/tier.h`) tracks lifetime `bytes_written`, `bytes_read`, `park_ops`, `restore_ops`, and `skipped_parks` separately for `parking.host` and `parking.disk`, enabling continuous TBW/day auditing in production.

---

## 4. Dynamic Multi-Request Continuous Batching (`--max-batch 1..8`)

Seppia scales from zero-overhead single-stream inference (`--max-batch 1`) to concurrent multi-agent continuous batching (`--max-batch 1..8`, `SEPPIA_MAX_BATCH`) while preserving **0.0% single-stream (`active_B == 1`) latency regression**.

### 4.1 Core Architectural Split: Weight-Stationary Compute vs. Per-Lane Sequence State

During batched decode and speculative verification, `active_B` requests (`1..8`) are packed into power-of-two batch buckets `b_bucket ∈ {1, 2, 4, 8}` with uniform per-lane token stride `m_stride ∈ {1, 8}` (`M_total = b_bucket × m_stride <= 64`). Inactive padding lanes bind a dedicated writable 1-block sacrificial `dummy_slot` (`state_->dummy_slot`) allocated once at startup.

```mermaid
flowchart TD
    Stage["16-Slot Event-Fenced Pinned BatchInputStageSlot Ring (H2D)"]
    Stage --> WS["Weight-Stationary Shared Compute (M = B_bucket * m_stride <= 64, 1.0x Weight Read)"]
    Stage --> PL["Per-Lane Sequence-Indexed State (grid.z = lane, AttnSlotPointers / BatchSlotPointers)"]

    subgraph WS_Ops["Weight-Stationary Kernels"]
        HC1["grouped_rms_norm_bf16 + hc_down_inject_silu_int8 + hc_up_pre_mix_int8 (mma.m16n8k32)"]
        Dense["dense::gemv_q8_0 / q6_k / q5_k / swiglu (in-CTA m_tile, L2::evict_first, Q8Scratch)"]
        MoE["256-Expert fused dense::router + moe::up/down (M<=8) or moe::route + wgemm + combine (M<=64)"]
        Head["Active-Row Compacted LmHead"]
        HC1 --> Dense --> MoE --> Head
    end

    subgraph PL_Ops["Per-Lane Isolated Sequence Kernels (0 Cross-Slot Mixing)"]
        QSA_K["qsa_qkv_prep_batched + gqa_pack_kv_batched + qsa_index_select_batched"]
        GQA_K["gqa_decode_batched + gqa_reduce_splits_batched (per-lane qsa_blocks & eff_splits)"]
        GDN_K["gdn::conv1d_silu_batched + gdn::recurrent_step_fused_batched + commit_replay_batched"]
        PLE_K["ple_dilated_conv1d_batched + apply_penalties_batched + verify_accept"]
        QSA_K --> GQA_K --> GDN_K --> PLE_K
    end

    WS --> Sync["Single Packed AcceptResult[active_B] D2H + 1 cuda::sync_download per Round"]
    PL --> Sync
```

| Execution Domain | Kernels & Files | Batching Mechanics & Invariants |
|---|---|---|
| **Weight-Stationary Dense & mHC (`M = B × S <= 64`)** | `hc_down_inject_silu_int8`, `hc_up_pre_mix_int8` (`src/models/qwen4/qwen4_kernels.cu`); `dense::gemv_*` (`src/kernels/dense/gemv.cu`, `nn/linear.cpp`) | Reads model weights **1.0× per batch step** with `L2::evict_first` streaming hints and stream-owned `Q8Scratch`. INT8 `mma.sync.aligned.m16n8k32` tiles across `m_tiles = ceil(M / 8)` with non-overlapping per-tile `hc_split_partial`/`hc_split_done` buffers and **0** `dequant_rows` BF16 fallbacks. |
| **Weight-Stationary `256`-Expert MoE & `LmHead`** | `dense::router` (`src/kernels/dense/router.cu`), `moe::{up,down,route,wgemm}` (`src/kernels/moe/`), `nn::LmHead` (`src/nn/head.cpp`) | Fuses shared-expert gate dot product as a piggyback row inside `router`. Uses decode `moe::up`/`down` for `M <= 8` and token-grouped `moe::route` → `moe::wgemm` → `combine` for `M ∈ {16, 32, 64}`. `LmHead` compacts active output rows before projection. |
| **Per-Lane Sequence-Indexed State (`grid.z = lane`)** | `qsa_qkv_prep_batched`, `gqa_pack_kv_batched`, `qsa_index_select_batched`, `gqa_decode_batched` (`src/kernels/attn/`); `gdn::{conv1d_silu_batched,recurrent_step_fused_batched,commit_replay_batched}` (`src/kernels/gdn/`); `ple_dilated_conv1d_batched`, `apply_penalties_batched` (`qwen4_kernels.cu`) | Driven by device-resident `AttnLaneControl[8]`, `gdn::BatchLaneControl[8]`, and `Qwen4BatchLaneDesc[8]` uploaded via a 16-slot event-guarded pinned `BatchInputStageSlot` ring. Each lane dereferences its own `phys_slot` pointer table (`d_attn_slots`, `d_gdn_slots`, `d_ple_conv_states`). `gqa_decode_batched` computes per-lane `qsa_blocks` and `eff_splits` so a `512`-token lane and a `500K`-token lane coexist in one launch with zero `NaN`s and exact dense attention at `<= 2,048` tokens. Inactive padded lanes (`active == 0`) bind `dummy_slot` and early-exit cleanly. |

### 4.2 `SlotPool` State Machine, `{1, 2, 4, 8}` `GraphCache` & Segment-0 Normalization

```mermaid
stateDiagram-v2
    [*] --> Free
    Free --> Prefilling: "acquire() [cold reset or partial prefix match]"
    Free --> ActiveDecode: "acquire() [exact checkpoint / 2ms HBM2e fork]"
    Parked --> Prefilling: "acquire() -> tier::Store::restore() [L2 HostRam / L3 NVMe]"
    Prefilling --> ActiveDecode: "advance_slot_prefill() done -> note_prefill_complete() [save checkpoint, dirty=true]"
    Prefilling --> Free: "cancel / abort -> restore_slot_checkpoint() or reset_slot_cold()"
    ActiveDecode --> Free: "release_request() [stays VRAM-hot idle for 0ms extend]"
    Free --> Parked: "LRU eviction when checkpoint_dirty && len >= min_park_tokens"
```

- **CUDA Graph Bucketing (`GraphKey` in `src/models/qwen4/qwen4_internal.h`):** Each pipeline/TP stage owns a `160`-entry LRU `model::GraphCache<GraphKey, std::monostate, 160>` keyed by `{m, part (seg_index), qsa_block_bucket, b_bucket ∈ {1, 2, 4, 8}, snapshots, sparse_qsa}`.
- **Segment-0 Normalization & Pointer Stability:** When PLE splits decoding at Layer 1 (`Segment 0` = Layer 0 GDN-only; `Segment 1` = Layers `1..39`), Segment 0 contains zero QSA layers and normalizes its `GraphKey` to `sparse_qsa = false, qsa_block_bucket = 0`, bounding the entire `0 → 1M` token state space to `80` keys (`<= 160` cache capacity, `0` steady-state `graph_cache_evict` churn). All graph-captured kernels read token IDs, sequence positions, and slot indices exclusively from fixed-address `dev_batch_input` (`fixed_io_arena`) rather than host scalar arguments. When `active_B == 1`, `b_bucket = 1` replays the exact single-stream graph.

### 4.3 `~2 ms` Intra-GPU HBM2e D2D Exact-Checkpoint Fork (`clone_slot_checkpoint`)

Agentic workflows (subagent swarms, tree-of-thought branching, parallel tool exploration, `n > 1` sampling) frequently fan out multiple concurrent requests sharing an identical system + conversation prefix while the parent or sibling slot is **actively decoding**.

When `SlotPool::acquire()` (`src/engine/cuda/slot_pool.cpp`) detects that a busy slot (`best_busy_src`) or a diverged idle slot holds a post-prefill checkpoint matching `prompt_ids[0..matched)`:
1. It selects an idle destination slot `dst_slot` (parking `dst_slot` first only if `checkpoint_dirty`).
2. It executes `Qwen4Runtime::clone_slot_checkpoint(src_slot, dst_slot, matched)` (`src/models/qwen4/qwen4_batch.cpp`) + `drafter_->clone_checkpoint_slot(src_slot, dst_slot, stream)`:
   - Copies fixed checkpoint state (`ckpt_gdn` `62.81 MiB`, `ckpt_ple` `288 KiB`, `ckpt_qsa_tail`, SealKV `128`-token `ckpt_k/v_sink` + `256`-token `ckpt_k/v_win`, `ckpt_logits`, `CheckpointMeta`, and `DFlash2` drafter ring checkpoint) via `cudaMemcpyAsync(..., cudaMemcpyDeviceToDevice)`.
   - Copies only the `[0, matched)` prefix prefix slices of append-only `kv_k`, `kv_v`, `kv_aux`, and `qsa_k_pool` (`~140 MiB` total at `32K` tokens in `seal42`).
3. At `~1.5 TB/s` HBM2e bandwidth (e.g., `CMP 170HX`), cloning a `32K`–`64K` agentic context completes in **`~2 ms` purely on-GPU with `0` PCIe traffic, `0` SSD reads, and `0` re-prefill compute**, leaving `checkpoint_dirty = false` on the forked child.

### 4.4 Slice-Reentrant Chunked Prefill Preemption (`SRPF`, `--prefill-slice`)

To prevent a `128K`-token background prompt from stalling active decode streams, `LiveEngine::step_requests()` (`src/engine/cuda/live.cpp`) implements **Slice-Reentrant Chunked Prefill (`SRPF`)** controlled by `--prefill-slice N` (`Options::prefill_slice_tokens`, `SEPPIA_PREFILL_SLICE`, minimum `256`, default `4096` tokens):

- Whenever at least one slot is in `RequestPhase::prefill` alongside active `RequestPhase::decode` slots, the engine executes **`k_interleaved_decode_burst = 2` batched decode/verify rounds** (completing `drafter.advance_slot` cleanly so decode arenas and drafter state are quiescent) followed by **`1` `advance_slot_prefill()` slice** of up to `prefill_slice_tokens` tokens.
- Prefill uses dedicated staging buffers (`prefill_dev_logits`, `prefill_ple_ring`, `prefill_scratch`) completely disjoint from `decode_scratch` and `dev_logits`, guaranteeing zero state clobbering across decode/prefill handovers.
- Among multiple concurrent prefill slots, `pick_srpf_prefill_slot()` schedules **shortest-remaining-prefill-first** so short interactive prompts achieve sub-second TTFT, bounded by an aging counter (`k_srpf_starvation_slices = 4`) that forces progress on long prefills to prevent starvation.

---

## 5. Multi-GPU Execution (`PP=2` Pipeline & `TP=2` Tensor Parallelism)

Seppia supports 2-GPU execution (`--devices 0,1 --parallel pp` or `--devices 0,1 --parallel tp`) engineered specifically for non-NVLink PCIe boards—including dual/multi-card `NVIDIA CMP 170HX` mining chassis running over PCIe Gen3/Gen4 switches or x4/x8/x16 risers—without depending on NCCL.

```mermaid
flowchart LR
    subgraph PP2["--parallel pp (Pipeline Parallelism, 2 Stages)"]
        PP_G0["GPU 0 (Front Stage: Embed + PLE + Layers 0..19)"] -->|"cuda::PeerLink::copy() (hc_state [M, 8192] BF16)"| PP_G1["GPU 1 (Head Stage: Layers 20..39 + LmHead + Drafter)"]
    end

    subgraph TP2["--parallel tp (Tensor Parallelism, 2 Ranks via TpWorker)"]
        TP_G0["GPU 0 (Rank 0: Sharded Heads & Expert Inter)"] <-->|"cuda::AllReduce2 (direct_p2p or host_bounce)"| TP_G1["GPU 1 (Rank 1: Sharded Heads & Expert Inter)"]
    end
```

### 5.1 PCIe Peer Transport (`cuda::PeerLink`, `src/core/cuda/peer.{h,cpp}`)

- At startup, `cuda::enable_peer_access(a, b)` probes bidirectional `cudaDeviceCanAccessPeer` and enables `cudaDeviceEnablePeerAccess`.
- **Direct P2P Mode (`PeerLink::direct() == true`):** Synchronizes source and destination streams entirely on-device via `cudaEventRecord(src_ready_)` → `cudaStreamWaitEvent(dst_stream)` → `cudaMemcpyPeerAsync` → `copy_done_` event wait (zero host stalls).
- **Automatic Pinned Bounce Fallback (`PeerMode::bounce` / `SEPPIA_PEER=bounce`):** On root complexes or IOMMU topologies where PCIe P2P is disabled, `PeerLink` automatically allocates `2 × 4 MiB` double-buffered `PinnedHost` slots (`try_pin`) and pipelines `D2H → Event → H2D` asynchronously while emitting `perf::state().note("peer_bounce", ...)`.
- **`PP=2` Partitioning (`plan_stages`):** Splits layers evenly across `GPU 0` (front stage: embedding, PLE, layers `0..L/2 - 1`) and `GPU 1` (head stage: layers `L/2..L - 1`, `hc_head`, `LmHead`, and speculative drafter), transferring only the compact 4-stream `hc_state` (`[M, 8192]` BF16 = `16 KiB` at `M = 1`) once per forward pass while doubling total KV capacity across two cards.

### 5.2 Custom Non-NVLink `AllReduce2` Kernel (`src/core/cuda/allreduce.{h,cu}`)

Standard collective libraries degrade severely or hang on consumer/mining PCIe topologies lacking NVLink or P2P BAR1 support. Seppia implements a custom, CUDA-Graph-capturable 2-rank BF16 all-reduce primitive (`cuda::AllReduce2`):

- **1-Shot Double-Buffered Pull/Push Protocol (`allreduce2_kernel`, `256` threads, up to `32` CTAs):**
  - Alternates between `2` sequence-numbered inbox slots (`slot = seq & 1`) per CTA (`16 KiB` aligned header + `2 × max_rows × hidden × 2 B` payload) so back-to-back all-reduces never require a trailing barrier.
  - Each CTA writes `uint4` (`8 × BF16`) chunks into its peer's inbox, executes a system-scoped release store `st.release.sys.global.u64` packing `(uint64_t(rows) << 32) | seq` onto the peer's flag line (`128`-byte cache-line strided), spins on its own inbox flag via `ld.acquire.sys.global.u64`, and sums `add_bf16x8(in[i], peer)` in FP32 registers before rounding back to BF16 (`__ldcg` on `AllReduceBackend::direct_p2p`, `ld.volatile.global.v4.u32` on `AllReduceBackend::host_bounce` over zero-copy `MappedHost` memory).
- **Hardware Watchdog & Non-Hanging Fault Recovery:**
  - Every `64` spin iterations, `wait_peer` reads the PTX `%globaltimer` nanosecond clock (`timeout_ns = 4 s` default) and checks `abort_me`. Any `timeout`, `shape_mismatch` (`peer_rows != rows`), or `desync` (`lo != seq`) atomically latches `HostFault` in zero-copy `MappedHost` memory, notifies `abort_peer` to release the sibling GPU immediately without wedging the PCIe bus, and allows `AllReduce2::check()` / `AllReduce2::recover()` to reset cleanly on session error.
- **`TP=2` Sharding (`local_model_config` & `TpWorker`):** Shards attention Q/KV heads (`16/2 → 8/1` per rank on Qwen4), GDN K/V heads (`16/32 → 8/16`), and MoE / shared-expert intermediate dimensions (`512 → 256`) across two synchronized host worker threads (`TpWorker::run_pair`), executing `AllReduce2::enqueue` inside per-rank CUDA Graphs.

---

## 6. Serving Stack, Agentic Protocol Fidelity & Multi-GPU Prefix-Affinity Router

### 6.1 Multi-Protocol HTTP/SSE Server (`src/serve/`)

`seppia_serve` (`src/serve/{http,chat,openai,responses,anthropic,telemetry}.{h,cpp}`) is 100% CUDA-free and exposes three native agentic wire protocols simultaneously on one port (default `127.0.0.1:8003`), backed by `Scheduler` (`active_slots <= max_batch`, bounded `max_queue`, HTTP `503 Retry-After: 1` backpressure, and `50 ms` socket-disconnect polling triggering `CancelToken` mid-prefill or mid-decode):

| Endpoint | Protocol | Key Capabilities |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions (`openai.{h,cpp}`) | Streaming SSE & non-streaming JSON, `reasoning_effort` (`none`..`max`) / `enable_thinking`, `reasoning_content` separation, parallel `tool_calls` (JSON & ChatML XML `<tool_call>`), multimodal `image_url` (`data:` base64), `prompt_tokens_details.cached_tokens`. |
| `POST /v1/responses`, `GET/DELETE /v1/responses/{id}`, `POST /v1/responses/input_tokens` | OpenAI Responses API (`responses.{h,cpp}`) | Stateful `previous_response_id` multi-turn chaining via in-memory `ResponsesStore`, `instructions`, `function_call` / `function_call_output` items, reasoning summary items, and SSE lifecycle events (`response.created`, `response.output_text.delta`, `response.completed`). |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic Messages API (`anthropic.{h,cpp}`) | Native Claude Code / Anthropic SDK compatibility: `thinking` blocks, `tool_use` / `tool_result` blocks, base64 image sources, `cache_read_input_tokens` reporting, and `event: ping` / `content_block_delta` SSE framing. |
| `GET /`, `GET /health`, `GET /v1/models`, `GET /v1/stats`, `GET /v1/logs` | Web UI & Observability (`http.cpp`, `telemetry.cpp`) | Single-binary embedded offline Seppia Web UI (`web/index.html` → `generated/serve/web_ui.h`), queue health, NVML GPU power/temp/utilization (`dlopen` `libnvidia-ml.so.1` / `nvml.dll`), active batch slots, and L2/L3 KV SSD endurance counters. |

### 6.2 Token-In-Token-Out (`TITO`) `DriftMap` Zero-Re-Tokenization Cache Stability

BPE tokenizers are not strictly round-trip invertible across arbitrary token boundaries: when an assistant emits token IDs $T_{\text{gen}}$, decoding $T_{\text{gen}} \to S_{\text{gen}}$ and re-tokenizing $S_{\text{gen}}$ on the next HTTP turn can split boundary merges differently ($T'_{\text{gen}} \neq T_{\text{gen}}$), silently invalidating the KV prefix cache right at the assistant turn boundary and forcing expensive re-prefills across 50-turn agentic tool loops.

Seppia achieves **100% stateless HTTP prefix cache stability** without requiring clients to pass raw token arrays via **`DriftMap`** (`src/text/chat.cpp`, `ChatFormat::note_generation`):

```mermaid
sequenceDiagram
    participant Client as "Agent Client (Stateless HTTP JSON)"
    participant Chat as "ChatFormat (RenderCache + DriftMap)"
    participant Pool as "SlotPool (L1 VRAM / L2 HostRam / L3 NVMe)"

    Client->>Chat: "Turn N: POST messages[0..k]"
    Chat->>Pool: "prompt_ids[0..P)"
    Pool-->>Chat: "Generated materialized_ids[0..G)"
    Chat->>Chat: "note_generation(): record (prefix_hash, gen_bytes -> materialized_ids) in DriftMap (512 entries / 20 MiB cap)"
    Chat-->>Client: "UTF-8 assistant text / tool_calls"
    Client->>Chat: "Turn N+1: POST messages[0..k+2] (echoing UTF-8 assistant reply)"
    Chat->>Chat: "Match prefix_hash + exact gen_bytes span -> splice exact materialized_ids[0..G) (0 BPE drift)"
    Chat->>Pool: "Bit-identical prefix_ids[0..P+G) + suffix_ids"
    Pool-->>Chat: "100% ReuseMode::extend (0 ms KV hit)"
```

1. On completion of every generation job, `Scheduler` invokes `ChatFormat::note_generation(prompt_text, prompt_ids, materialized_ids)`, storing `{prefix_byte_len, prefix_hash, gen_bytes, materialized_ids}` in an LRU `DriftMap` (`k_max_entries = 512`, `k_max_bytes = 20 MiB`).
2. On the subsequent turn, `ChatFormat::render()` combines its 4-entry incremental `RenderCache` with `DriftMap` span splicing: whenever the rendered Jinja prompt matches `prefix_hash` followed verbatim by `gen_bytes`, `ChatFormat` splices the exact `materialized_ids` generated by the GPU rather than re-running BPE over `gen_bytes`, guaranteeing bit-exact token prefixes across arbitrarily long multi-turn tool-calling sessions.

### 6.3 `tools/seppia-router`: Zero-Dependency Go Multi-GPU Prefix-Affinity Router

For multi-GPU clusters running independent `seppia serve` replicas (e.g., 3× `CMP 170HX` workers on `127.0.0.1:18090..18092` behind `:8099`), `tools/seppia-router/` provides a zero-external-dependency Go 1.21 HTTP/SSE reverse proxy that maximizes cluster-wide L1 VRAM and L3 SSD KV hit rates:

- **Zero-Copy Multi-Protocol Rolling SHA-256 Fingerprinting (`prefix.go`):** Scans raw JSON request bodies in place without duplicating multi-megabyte base64 images across `/v1/chat/completions`, `/v1/messages` (normalizing Claude Code's rotating `x-anthropic-billing-header: ... cch=<hex>;` cache-buster to `cch=fffff;` without mutating the forwarded payload), and `/v1/responses`. Shared system/developer preambles (`idx < MinPrefixIdx`) are folded into the rolling hash seed rather than emitted as standalone keys, preventing false cross-session collisions on shared agent system prompts.
- **5-Tier Affinity & Spill Decision Engine (`router.go`, `state.go`):**
  1. **`resp_pin` (Priority 0):** Hard-pins stateful OpenAI `/v1/responses` requests carrying `previous_response_id` (Plus `GET`/`DELETE /v1/responses/{id}`) to the worker owning the in-memory `ResponsesStore` chain (`RespOwnerLRU`).
  2. **`vram_hot` / `vram_hot_wait` (Priority 1):** Matches longest rolling prefix in a worker's live `vramHot` table (`0 ms` `extend`/`checkpoint`). If busy, short prompts (`< --short-spill-tokens`, default `8192`) spill to an idle GPU (`spill_short`), while deep prefixes (`>= --long-affinity-tokens`, default `16384`) wait on the affinity GPU if queue load `< --max-affinity-queue` (default `2`), else `spill_busy`.
  3. **`ssd_parked` / `ssd_parked_wait` (Priority 2):** Matches longest prefix in per-worker `ParkedLRU` (`--max-prefixes-per-worker 2048`, populated by compacting demoted `vramHot` sessions `>= 1024` tokens into `<= 17` representative checkpoints and persisted atomically to `--state-file`). Large idle SSD restores (`>= 65,536` est tokens) are gated by a global NVMe bandwidth semaphore (`--max-concurrent-ssd-restores 2`) held only until the first real SSE decode token arrives.
  4. **`idle_lru` (Priority 3):** Assigns new conversations to an empty idle GPU first, then the least-recently-active idle GPU to protect hot VRAM caches.
  5. **`least_loaded` & `failover` (Priority 4):** Balances overflow across busy workers and retries transparently on dial errors or upstream HTTP `503` queue-full responses across remaining healthy workers, backed by `1s` `/health` polling with `releaseSeq` race protection.

See [tools/seppia-router/README.md](../tools/seppia-router/README.md) for build, CLI flags, and deployment configuration.

---

## 7. Performance Engineering & Zero-Spill Discipline

Seppia enforces performance invariants mechanically in CI and at runtime rather than relying on manual code review alone (full operational guide in [PERF_ENGINEERING.md](PERF_ENGINEERING.md)):

### 7.1 Static `scripts/perf_lint.py --strict` Gate

A stdlib-only Python static analyzer scans every `.cpp`, `.cu`, `.h`, and `.cuh` file under `src/` and `include/` in `< 0.2 s` with **zero baseline file and zero file-level exemptions**, failing CI (`exit 1`) on any violation of six rules:

| Rule ID | Blocked Anti-Pattern | Required Architectural Alternative |
|---|---|---|
| `device-sync` | `cudaDeviceSynchronize()` anywhere in `src/` or `include/` | Stream-ordered `cuda::Event` or `core/cuda/check.h` semantic stream drains (`// perf-lint-ok:` reserved strictly for VMM teardown & bench timing fence) |
| `hot-path-sync-alloc` | `cudaStreamSynchronize`, `cudaMalloc*`, `cudaFree*`, `cudaMallocManaged` in `src/{nn,models,kernels,tier,engine/cuda}/` | Preallocated `cuda::Heap`, `cuda::Arena`, `nn::Ctx::over()`, and `cuda::sync_download` / `sync_setup` |
| `uncached-lt-heuristic` | `cublasLtMatmulAlgoGetHeuristic()` outside `src/kernels/blas/blas.cpp` | Cached `kernels::blas::gemm()` plan lookup |
| `hot-getenv` | `getenv()` / `std::getenv()` outside `src/cli/`, `src/engine/host/options.cpp`, `src/core/host/os.*` | Parse once at startup into `seppia::Options` |
| `static-device-mailbox` | Mutable `__device__` global arrays in `src/kernels/` or `models/*/kernels/` | Caller-owned `cuda::Arena` workspace & persistent counter slices |
| `unbounded-pin` | `PinnedHost`, `MappedHost`, `cudaHostAlloc`, `cudaHostRegister`, `cudaMallocHost` without nearby `ram_available_bytes` / `budget` / `try_pin` check | Budget-checked `cuda::try_pin()` / `cuda::try_map()` |

### 7.2 Runtime `[seppia:perf]` Fast-Path Telemetry Contract

Every completed generation request emits one atomic summary line to `stderr` (`src/core/host/perf.{h,cpp}`):

```text
[seppia:perf] decode_graph=ON spec_graph=ON l2_hints=ON prefill_gemm_pin=ON sliding_l2_split=N/A moe_mma=ON kv_format=seal42 reuse=extend reused=32768 prefilled=128 generated=256 accept=4.85/rnd prefill=0.042s decode=0.510s ttft=0.048s total=0.552s
```

- Fast-path gates (`decode_graph`, `spec_graph`, `l2_hints`, `prefill_gemm_pin`, `sliding_l2_split`, `moe_mma`) latch `ON`, `N/A`, or `OFF(<reason>)`.
- Zero silent fallbacks: any degraded path (`dequant_fallback`, `pageable_h2d`, `graph_cache_evict`, `seal_unpack_fallback`, `gqa_sparse_union_fallback`, `peer_bounce`, `allreduce_host_bounce`, `tier_lru_evict`) calls `perf::state().note(tag, reason)` and emits an explicit `[seppia:perf:warn]` delta line.

### 7.3 `ptxas` & `cuobjdump` Zero-Spill SASS Verification

Release CUDA builds pass `--ptxas-options=--warn-on-local-memory-usage` across all `.cu` targets (`CMakeLists.txt`), and every production kernel (`decode_seal`, `gqa_decode`, `gqa_prefill`, `qsa_indexer`, `gdn::recurrent_step_fused`, `hc_down_inject_silu_int8`, `hc_up_pre_mix_int8`, `moe::{up,down,wgemm}`, `allreduce2_kernel`) is register-audited across target architectures (`sm_80`, `sm_86`, `sm_89`, `sm_120a`) for **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** and zero SASS `STL`/`LDL` local-memory instructions:

```bash
cuobjdump --dump-resource-usage build/libseppia_kernels_attn.a
cuobjdump --dump-sass build/libseppia_kernels_attn.a | grep -E "STL|LDL" || true
```
