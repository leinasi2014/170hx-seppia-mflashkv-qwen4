# Performance Engineering & Observability

`seppia` ships four complementary mechanisms so silent fast-path fallbacks, CUDA Graph drops, register spills, GPU pipeline bubbles, and NVMe SSD write-amplification regressions never go unnoticed:

1. **Runtime `[seppia:perf]` telemetry + NVTX3 ranges** — emitted automatically to `stderr` on every generation request (`src/core/host/perf.{h,cpp}`).
2. **Live HTTP `GET /v1/stats` telemetry** — exposes active batching slots, NVML GPU power/temperature/utilization, and L2/L3 KV SSD write-endurance counters (`src/serve/{chat,telemetry}.cpp`).
3. **Static `scripts/perf_lint.py --strict`** — `< 0.2 s` CI/local static analyzer blocking hot-path syncs, allocations, mutable `__device__` mailboxes, uncached cuBLASLt heuristics, unbounded host pinning, and `std::getenv` leaks.
4. **1-command `scripts/profile_nsys.sh` + `cuobjdump` zero-spill audit** — NVIDIA Nsight Systems timeline capture and SASS `STL`/`LDL` register-spill verification.

---

## 1. Runtime Fast-Path Telemetry (`[seppia:perf]`)

Every completed generation request (both single-stream and each completed slot in `--max-batch 1..8`) writes one atomic summary line to `stderr`:

```text
[seppia:perf] decode_graph=ON spec_graph=ON l2_hints=ON prefill_gemm_pin=ON sliding_l2_split=N/A moe_mma=ON kv_format=seal42 reuse=extend reused=32768 prefilled=128 generated=256 accept=4.85/rnd prefill=0.042s decode=0.510s ttft=0.048s total=0.552s
```

### Summary Fields

| Field | Values & Meaning |
|---|---|
| `decode_graph` | `ON`, `OFF(<reason>)`, or `N/A`. Latches `ON` when plain (`m = 1`) or batched (`b_bucket ∈ {1, 2, 4, 8}, m_stride = 1`) decode segments replay from `model::GraphCache` / `cuda::Graph`. |
| `spec_graph` | `ON`, `OFF(<reason>)`, or `N/A`. Latches `ON` when speculative verification (`m ∈ [2, 8]` or batched `b_bucket × 8 <= 64` with snapshot recording) replays via CUDA Graphs. |
| `l2_hints` | `ON` when `L2HintMode::evict_first` streaming cache hints are active (`sm_80+` / `sm_86+` with CUDA 12.4+), else `OFF(<reason>)`. |
| `prefill_gemm_pin` | `ON` when prefill GEMMs use pinned cuBLASLt algorithms or native INT8/FP8/K-quant Tensor Core paths, else `OFF(<reason>)`. |
| `sliding_l2_split` | `ON` when 1024-window L2-split prefill runs on `Inkling-2-Mini`; `N/A` on `Qwen4-35B-A3B` (which has 0 sliding-window visits). |
| `moe_mma` | `ON` when Tensor Core MMA MoE/split-Q8 kernels (`block_scaled_120a` on `sm_120a` or Q8/BF16 Tensor Core MMA on `Qwen4`) are active; `OFF(bf16 dequant MMA)` when intentionally configured as non-warning baseline. |
| `kv_format` | Active full-attention KV cache format: `bf16`, `fp8`, `int8`, `k8v4`, `int4`, `fp4`, `tq4`, `tq3`, `seal4`, `seal42`, `seal3`, or `seal2`. |
| `reuse`, `reused`, `prefilled` | Prefix reuse mode (`extend`, `checkpoint`, `parked`, `none`), reused prefix token count (including `0 ms` VRAM hits, `~2 ms` HBM2e `clone_slot_checkpoint` forks, and L2/L3 restores), and newly prefilled suffix tokens (`prompt_tokens - reused_tokens`). |
| `generated`, `accept` | Generated output tokens and average accepted tokens per speculative verification round (`spec_accepted_tokens / spec_rounds`). |
| `prefill`, `decode`, `ttft`, `total` | Stage wall-clock durations in seconds (`total = prefill + decode`). |

### Warning & Fallback Notes (`[seppia:perf:warn]`)

Whenever any fast-path gate drops to an unexpected `OFF(<reason>)` (`is_warn == true`) or any slow-path note fires during the request, `seppia` emits a delta `[seppia:perf:warn]` line immediately after `[seppia:perf]`:

```text
[seppia:perf:warn] graph_cache_evict(x1: CUDA graph cache evicted LRU entry)
```

Key built-in fallback tags across the engine:

| Tag | Source | Meaning & Action |
|---|---|---|
| `dequant_fallback` | `src/nn/{linear,head}.cpp` | Quantized weight format lacked a direct GEMV/GEMM kernel for the requested row count and fell back to transient BF16 `dequant_rows()`. Must be `0` across all `M = 1..64` batched decode shapes. |
| `graph_cache_evict` | `src/models/common/graph.h` | `model::GraphCache` exceeded `MaxEntries` (`160` per stage on Qwen4) and evicted an LRU `cudaGraphExec_t`. Steady-state multi-batch decode should emit `0` evictions thanks to Segment-0 key normalization. |
| `pageable_h2d` / `dspark_pageable_stage` / `suffix_pageable_stage` | `src/models/{qwen4,inkling2}/` | Host-RAM pin budget was exhausted; input or embedding staging fell back to pageable memory. |
| `seal_unpack_fallback` | `src/kernels/attn/gqa_prefill.cu` | Multi-wave `256 MiB` `SealKV` prefill unpack scratch was unavailable or `kv_len > 2M`; prefill fell back to inline CPTC LUT decoding. |
| `gqa_sparse_union_fallback` / `gqa_batch_splitk_fallback` / `qsa_topk_multi_fallback` | `src/kernels/attn/{gqa_decode,qsa_indexer}.cu` | Sparse-union or batched Split-K scratch was smaller than required; fell back to per-query or non-Split-K path. |
| `fp8_gemm_fallback` / `int8_gemm_fallback` | `src/models/qwen4/qwen4_forward.cpp` | Activation-quantized prefill GEMM fell back to BF16 linear path. |
| `peer_access_unavailable` / `peer_bounce` / `peer_bounce_pageable` | `src/core/cuda/peer.cpp` | Direct PCIe P2P unavailable between `--parallel pp` GPUs; `PeerLink` routed transfers via `2 × 4 MiB` host bounce buffers. |
| `allreduce_host_bounce` | `src/core/cuda/allreduce.cu` | `--parallel tp` `AllReduce2` is running over zero-copy `MappedHost` memory instead of direct PCIe BAR1 P2P. |
| `pp_park_disabled` / `tp_park_disabled` | `src/engine/cuda/live.cpp` | L2/L3 KV parking was automatically disabled because state is sharded across multiple GPUs. |
| `tier_lru_evict` / `tier_disk_lru_evict` / `tier_restore_evicted` / `tier_disk_unpinned` / `tier_host_disabled` | `src/tier/`, `src/engine/cuda/slot_pool.cpp` | L2 `HostRam` or L3 `DiskStore` evicted cold LRU entries, lacked pinned bounce headroom, or lost a race under tight budget. |

### Adding a New Fallback Hook

Include `"core/host/perf.h"` (zero `include/seppia/` dependencies) and record one note on the degraded path:

```cpp
#include "core/host/perf.h"

seppia::perf::state().note("my_fallback_tag", "plain-English reason this slow path ran");
```

### NVTX3 Ranges

When `<nvtx3/nvToolsExt.h>` is available at compile time, `seppia::perf::Range` labels `prefill_chunk`, `decode_step`, `verify_graph`, `draft_advance`, `kv_park`, `kv_restore`, and `vision_encode` in Nsight Systems timelines with zero overhead when unprofiled.

---

## 2. Live HTTP Stats & KV/SSD Endurance Counters (`GET /v1/stats`)

`GET /v1/stats` (on both `seppia serve` and aggregated under `workers.<name>` on `seppia-router`) returns real-time hardware, batching, and storage endurance metrics:

- **Continuous Batching & Queue Fields:**
  - `active_slots`, `max_batch`: currently executing VRAM slots (`0..8`) and configured `--max-batch`.
  - `queue.{running, running_slots, waiting, max_batch, max_queue}`: live scheduler occupancy.
  - `last_request.{prompt_tokens, reused_tokens, generated_tokens, reuse, prefill_s, decode_s, ttft_s, max_batch, avg_active_batch}`: latency, cache hit mode, and mean batch width experienced by the most recently completed request.
- **L2 `HostRam` & L3 NVMe `DiskStore` Endurance Counters (`parking.host` & `parking.disk`):**
  - `slots_used`, `used_bytes`, `budget_bytes`: current parked conversation count and capacity utilization.
  - `bytes_written`, `bytes_read`: cumulative lifetime payload + header bytes written to or read from DDR4 (`parking.host`) and NVMe flash (`parking.disk`). During decode, `parking.disk.bytes_written` increases by **`0 B/tok`**.
  - `park_ops`, `restore_ops`: lifetime park writes and cache-hit restores executed by each tier.
  - `skipped_parks`: lifetime evictions or prefix updates elided by the **5-Point NVMe SSD Write-Endurance Guardrails** (clean `checkpoint_dirty == false` evictions and `< --min-park-delta-tokens` disk prefix-extension skips).
- **Hardware Telemetry (`gpu` & `system`):** NVML GPU utilization (`util_pct`), board power (`power_w` / `power_limit_w`), core temperature (`temp_c`), VRAM usage, CPU utilization, and host RAM / swap usage.

---

## 3. Static Perf-Lint (`scripts/perf_lint.py`)

Stdlib-only Python static analyzer scanning `src/` and `include/` in `< 0.2 s` with **zero baseline file and zero file-level exemptions**:

```bash
# CI gate (default & --strict): fail (exit 1) on ANY violation
python3 scripts/perf_lint.py --strict

# Full breakdown by rule & file (exits 0)
python3 scripts/perf_lint.py --report
```

### Rules Enforced

- `device-sync`: `cudaDeviceSynchronize()` anywhere in `src/` or `include/`.
- `hot-path-sync-alloc`: `cudaStreamSynchronize()`, `cudaMalloc()`, `cudaFree()`, `cudaMallocAsync()`, `cudaFreeAsync()`, or `cudaMallocManaged()` in `HOT_DIRS` (`src/nn/`, `src/models/`, `src/kernels/`, `src/tier/`, `src/engine/cuda/`).
- `uncached-lt-heuristic`: `cublasLtMatmulAlgoGetHeuristic()` outside `src/kernels/blas/blas.cpp`.
- `hot-getenv`: `getenv()` / `std::getenv()` outside `src/cli/`, `src/engine/host/options.cpp`, or `src/core/host/os.*`.
- `static-device-mailbox`: mutable `__device__` global arrays in `src/kernels/` or `*/kernels/*` (pass caller-owned `cuda::Arena` workspace slices instead).
- `unbounded-pin`: `PinnedHost`, `MappedHost`, `cudaHostRegister`, `cudaHostAlloc`, or `cudaMallocHost` in `PIN_DIRS` (`src/nn/`, `src/models/`, `src/tier/`, `src/engine/cuda/`) without a nearby (`±25` lines) `ram_available_bytes`, `ram_total_bytes`, `budget`, or `try_pin` check.

### Zero-Pragma Cold-Path Helpers

Never silence routine cold-path syncs or host pins with inline `// perf-lint-ok:` comments. Route them through `src/core/cuda/` semantic helpers (`cuda::sync_download`, `cuda::sync_setup`, `cuda::sync_diagnostic`, `cuda::drain_teardown`, `cuda::try_pin`, `cuda::try_map`). Reserve `// perf-lint-ok: <reason>` strictly for irreducible `cudaDeviceSynchronize()` barriers (`src/core/cuda/heap.cpp` VMM unmap teardown and `src/cli/bench.cpp` benchmark timing fence).

---

## 4. Nsight Systems Profiling & SASS Zero-Spill Verification

### 1-Command Nsight Systems Capture (`scripts/profile_nsys.sh`)

```bash
scripts/profile_nsys.sh -o /tmp/seppia_profile -- \
  ./build/seppia bench /path/to/Qwen4-35B-A3B.gguf --quant kv=seal42 --drafter dflash2 --tokens 128 --runs 1
```

Inspect `nvtx_sum` (stage wall times), `cuda_gpu_kern_sum` (verify top kernels are fused Tensor Core / Split-K paths with zero `dequant_rows` fallbacks), and `cuda_gpu_mem_time_sum` (verify zero unexpected H2D/D2H stalls during decode steps).

### Register & Zero-Spill SASS Audit (`ptxas` + `cuobjdump`)

Release builds enable `--ptxas-options=--warn-on-local-memory-usage` on every `.cu` target. Audit any modified kernel library before merging to confirm `0` stack frame and `0` SASS local-memory spill instructions (`STL`/`LDL`):

```bash
cuobjdump --dump-resource-usage build/libseppia_kernels_attn.a
cuobjdump --dump-sass build/libseppia_kernels_attn.a | grep -E "STL|LDL" || true
```
