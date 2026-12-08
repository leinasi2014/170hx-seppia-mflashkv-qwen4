# Seppia · Module Map, File Names & Namespaces

Modeled on strict six-layer acyclic ownership (`core/ -> kernels/ -> nn/ -> models/{common,inkling2,qwen4}/ -> engine/ -> serve/ -> cli/` + companion `tools/seppia-router/`). Leaf modules use `seppia_library()` (filtering `*_120a.cu` into dedicated `sm_120a` object targets when CUDA >= 12.8), while `seppia_kernels_attn`, `seppia_kernels_norm`, `seppia_kernels_rope`, `seppia_kernels_gdn`, `seppia_nn`, `seppia_models_common{_host,}`, `seppia_model_inkling2{_host,}`, and `seppia_model_qwen4{_host,}` declare explicit source lists in [CMakeLists.txt](../CMakeLists.txt) with zero `GLOB`.

Every `.h` file is 100% NVCC-free; `__device__` and PTX templates live strictly in `.cuh` files included only by `.cu` files. Pure-host CUDA Runtime/Driver wrappers compile as `.cpp` against `CUDA::cudart`. See [ARCHITECTURE.md](ARCHITECTURE.md) for full subsystem blueprints.

---

## 1. Static-Library Dependency DAG

```text
seppia (single CLI binary: src/cli)
  ├── seppia_serve (src/serve + generated serve/web_ui.h)          [CUDA-free]
  │     ├── seppia_engine_host (src/engine/host)                   [CUDA-free]
  │     │     ├── seppia_gpu_host (src/gpu/host)                   [CUDA-free]
  │     │     ├── seppia_tier_host (src/tier/host)                 [CUDA-free]
  │     │     ├── seppia_models_common_host                        [CUDA-free: dflash2_host, nvfp4_reorder, qcache, registry, suffix]
  │     │     ├── seppia_model_inkling2_host                       [CUDA-free: edit, name_map]
  │     │     ├── seppia_model_qwen4_host                          [CUDA-free: ple]
  │     │     └── seppia_weights (src/weights)                     [CUDA-free]
  │     ├── seppia_text (src/text)                                 [CUDA-free]
  │     └── seppia_image (src/image)                               [CUDA-free]
  ├── seppia_text
  ├── seppia_image
  └── seppia_engine_cuda (src/engine/cuda: live, slot_pool, validate)
        ├── seppia_engine_host
        ├── seppia_tier_cuda (src/tier/cuda: host_ram, make)
        ├── seppia_gpu_cuda (src/gpu/cuda: device)
        ├── seppia_models_common (src/models/common: dflash2, dflash2_kernels, graph)
        ├── seppia_model_inkling2 (src/models/inkling2 + kernels/{draft,vision})
        └── seppia_model_qwen4 (src/models/qwen4 + kernels/vision)
              ├── seppia_model_qwen4_host
              ├── seppia_models_common
              ├── seppia_nn (src/nn: attn, embedding, head, linear, mlp, moe, norm, rope)
              └── seppia_kernels_{attn,gdn,moe,dense,blas,norm,rope,head,control}
                    ├── seppia_kernels_common                      [INTERFACE: .cuh headers only]
                    └── seppia_core_cuda                           [CUDA: allreduce, arena, check, device_cache, graph, heap, memory, peer, stream, uploader]
                          └── seppia_core_host                     [CUDA-free leaf: zero include/seppia/ deps in perf.h]
```

**CPU-only build (`-DSEPPIA_ENABLE_CUDA=OFF`):** builds every CUDA-free library (`seppia_core_host`, `seppia_weights`, `seppia_gpu_host`, `seppia_tier_host`, `seppia_models_common_host`, `seppia_model_inkling2_host`, `seppia_model_qwen4_host`, `seppia_text`, `seppia_image`, `seppia_engine_host`, `seppia_serve`) and all CPU unit tests with zero CUDA headers.

---

## 2. Public Headers (`include/seppia/`, 100% NVCC-Free)

### Kernel-Safe POD Headers (Zero `<filesystem>`, `<string>`, `<vector>`, `<memory>`)
| File | Namespace | Key Types & Verbs |
|---|---|---|
| `include/seppia/array.h` | `seppia` | `constexpr` `to_array()` lookup-table helper |
| `include/seppia/types.h` | `seppia` | `Stream`, `BasicDeviceSpan<Ptr>`, `DeviceSpan`, `ConstDeviceSpan`, `lookup_name()`, `lookup_value()` |
| `include/seppia/model_config.h` | `seppia` | `RopeKind`, trivially copyable `ModelConfig` (`qwen4_35b_a3b()` and `inkling2_mini()` presets, GDN/QSA/mHC/PLE/loop geometry) |
| `include/seppia/kv.h` | `seppia::kv` | `Format` (`bf16`, `fp8`, `int8`, `k8v4`, `int4`, `fp4`, `tq4`, `tq3`, `seal4`, `seal42`, `seal3`, `seal2`), `Spec`, `CacheView`, `spec(fmt, head_dim)`, `is_low_bit()`, `is_sealed()`, `seal_boundary()`, `fixed_bytes()`, `blocks()`, `{k,v,aux,visit,total}_bytes()` |
| `include/seppia/weights.h` | `seppia::weights` | `Container`, `Storage` (incl. `q4_0`, `q5_0`, `q8_0`, `q4_k`, `q5_k`, `q6_k`, `iq4_nl`, `iq4_xs`, `mxfp4`, `nvfp4_ggml`), `DenseFormat`, `ExpertFormat`, `GateUpLayout`, `Dense`, `Expert`, `storage_bytes()` |
| `include/seppia/gpu_facts.h` | `seppia::gpu` | `Facts` (SMs, SMEM opt-in, L2, VRAM, `has_fp8`, `has_clusters`, `has_pdl`, `has_l2_evict_first`, `has_graph_conditionals`, `has_block_scaled_mma`), `Paths` & path enums |
| `include/seppia/edit_visit.h` | `seppia::edit` | `AblationKind`, `Visit` (`<= 40 B` POD ablation & steering descriptors) |

### Host-Only Seam Headers
| File | Namespace | Key Types & Verbs |
|---|---|---|
| `include/seppia/weights_policy.h` | `seppia::weights` | `LayerOverrides`, `Policy`, `parse_overrides()`, `resolve()`, `summarize()`, `hash()` |
| `include/seppia/gpu.h` | `seppia::gpu` | `Support`, `Preset`, `VisionFormat`, `CtxMode`, `CtxLimit`, `PathOverrides`, `Precision`, `Overrides`, `Profile`, `read()`, `is_supported()`, `pick()`, `describe()`, `fit_ctx()` |
| `include/seppia/edit.h` | `seppia::edit` | `Kind`, `Settings`, move-clearing `Plan`, `load()` |
| `include/seppia/draft.h` | `seppia::draft` | `Kind` (`none`, `dspark`, `dflash2`, `mtp`, `suffix`, `hybrid`), `Mode`, `Settings`, `Proposal`, `SharedWeights`, `Drafter` (single-slot & multi-slot `*_slot()` / `clone_checkpoint_slot()` interface), `make()` |
| `include/seppia/tier.h` | `seppia::tier` | `Kind`, `Location`, `HostMode`, `Fingerprint`, `Entry`, `Meta`, `PrefixMatch`, `Usage` (`bytes_written`, `bytes_read`, `park_ops`, `restore_ops`, `skipped_parks`), `Stats`, `Settings`, `Store`, `make()` |
| `include/seppia/engine.h` | `seppia` | `k_max_batch_limit` (`8`), `CancelToken`, `Sampling`, `PromptImage`, `Prompt`, `ReuseMode`, `FinishReason`, `GenerateStats`, `LiveStats`, `ParallelMode` (`none`, `pp`, `tp`), `AllReduceMode` (`auto`, `direct`, `bounce`), `Options`, `EngineSlotStep`, `Engine` (`begin_request`, `step_requests`, `release_request`, `generate`), `open_engine()` |

---

## 3. Source Tree (`src/` & `tools/`)

### `src/core/host/` — `seppia_core_host` (100% CUDA-Free Leaf)
| File | Namespace | One-Line Job |
|---|---|---|
| `check.h` | `seppia` | `SEPPIA_UNREACHABLE()`, `SEPPIA_CHECK()` host invariant macros |
| `convert.h` | `seppia` | Exact `bf16_to_f32`, `f32_to_bf16`, `f16_to_f32`, `f32_to_f16` |
| `math.h` | `seppia::math` | `align_up()`, `ceil_div()`, `splitmix64()`, `fnv1a64()`, `hash_combine()` |
| `parse.h` | `seppia::parse` | `fail()`, `trim_ascii()`, `ascii_lower()`, `named()`, `number()`, `bytes()` |
| `bump.h` | `seppia` | Dual-pass `Bump::measure()` / `Bump::over()` scratch allocator |
| `layout.h`, `layout.cpp` | `seppia::layout` | `Slot`, `Placement`, `pack_slots()` greedy largest-first lifetime interval packer |
| `log.h`, `log.cpp` | `seppia::log` | Atomic structured stderr logger + ring buffer for `GET /v1/logs` |
| `perf.h`, `perf.cpp` | `seppia::perf` | Zero-seam `[seppia:perf]` `Gate`/`Summary`/`State` telemetry + NVTX3 `Range` |
| `os.h`, `os.cpp` | `seppia::os`, `seppia::env` | `MappedFile` (`mmap`), `AlignedBuffer`, `copy_stream()`, `open_library()`, `ram_total_bytes()`, `ram_available_bytes()`, `env::*` |
| `tensor.h`, `tensor.cpp` | `seppia` | Non-owning `Tensor` checkpoint view (`data`, `weights::Storage`, `ne[4]`, `ndim`) |
| `safetensors.h`, `safetensors.cpp` | `seppia::safetensors` | Zero-copy `mmap` `File` + sharded `Bundle` (`model.safetensors.index.json`) |
| `gguf.h`, `gguf.cpp` | `seppia::gguf` | Model-agnostic GGUF v3 zero-copy `mmap` `File` (13 KV types, `ggml_type` 40 → `nvfp4_ggml`) |
| `checkpoint.h`, `checkpoint.cpp` | `seppia::checkpoint` | Unified `Bundle` over Safetensors or GGUF checkpoints |

### `src/core/cuda/` — `seppia_core_cuda` (`seppia::cuda`)
| File | Namespace | One-Line Job |
|---|---|---|
| `check.h` | `seppia::cuda` | `CUDA_CHECK()`, semantic cold-path drains `sync_download()`, `sync_setup()`, `sync_diagnostic()`, `drain_teardown()` |
| `device_cache.h` | `seppia::cuda` | Per-CUDA-device thread-safe lazy attribute/init cache (`DeviceCache<T>`) |
| `stream.h` | `seppia::cuda` | RAII `OwnedStream` and `Event` (`cudaEventDisableTiming`) |
| `heap.h`, `heap.cpp` | `seppia::cuda` | CUDA Driver VMM `Heap` (`cuMemGetAllocationGranularity(MINIMUM)`) + VA reservation |
| `arena.h`, `arena.cpp` | `seppia::cuda` | Single-allocation `Arena` consuming `layout::pack_slots()` |
| `memory.h`, `memory.cpp` | `seppia::cuda` | RAII `DeviceBuffer`, `PinnedHost`, `MappedHost`, budget-checked `try_pin()` / `try_map()` |
| `graph.h`, `graph.cpp` | `seppia::cuda` | RAII `Graph` + CUDA 12.8 conditional `SWITCH` graph node handles |
| `uploader.h`, `uploader.cpp` | `seppia::cuda` | `Uploader` (`2 × 64 MiB` pinned bounce buffers + 4-thread `pread` pool) |
| `peer.h`, `peer.cpp` | `seppia::cuda` | `ScopedDevice`, `enable_peer_access()`, `PeerLink` (direct PCIe P2P or `2 × 4 MiB` pinned bounce) |
| `allreduce.h`, `allreduce.cu` | `seppia::cuda` | Custom 2-GPU BF16 `AllReduce2` (`direct_p2p` & `host_bounce`) with `%globaltimer` fault watchdog |

### Seam Modules (`src/weights/`, `src/gpu/`, `src/tier/`)
| Folder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `src/weights/policy.cpp` | `seppia_weights` [CPU] | `seppia::weights` | `parse_overrides()`, `resolve()`, `summarize()`, `hash()` |
| `src/gpu/host/profile.cpp` | `seppia_gpu_host` [CPU] | `seppia::gpu` | Pure CPU `is_supported()`, `pick()`, `describe()`, `fit_ctx()` |
| `src/gpu/cuda/device.cpp` | `seppia_gpu_cuda` | `seppia::gpu` | `gpu::read()` querying hardware `Facts` once at startup |
| `src/tier/host/{slab,disk}.{h,cpp}` | `seppia_tier_host` [CPU] | `seppia::tier` | `Slab` gap allocator/LRU + `DiskStore` (`O_DIRECT` / `FILE_FLAG_NO_BUFFERING` NVMe `.kv` store, `300s` `mtime` throttle, delta-park skip) |
| `src/tier/cuda/{internal.h,host_ram.cpp,make.cpp}` | `seppia_tier_cuda` | `seppia::tier` | `HostRam` (2 MiB hugepage pinned L2 slab + `cuda::Event` fence + L3 spill) & `CudaDisk` (`2 × 8 MiB` pinned streaming) |

### `src/kernels/` — Pure Compute Primitives (Zero Alloc, Zero Sync, Zero Mutable `__device__` Globals)
| Subfolder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `common/{pdl,mma,convert,fp8x,l2,quant_blocks,topk}.cuh` | `seppia_kernels_common` [`INTERFACE`] | `seppia::kernels` | PDL (`pdl_wait_fenced`), Tensor Core MMA (`m16n8k16`, `m16n8k32`, `ldmatrix`), BF16/INT8/FP8 converts, L2 `evict_first`, GGUF block decoders, warp top-$k$ |
| `blas/{blas.h,blas.cpp}` | `seppia_kernels_blas` | `seppia::kernels::blas` | Cached cuBLASLt `Plan` lookup + `gemm()` (sole `CUDA::cublasLt` link site) |
| `attn/{attn.h,common.cuh,kv_codec.cuh,seal_codec.cuh,decode_m1.cu,decode_tc.cu,decode_lb.cu,decode_seal.cuh,decode_seal.cu,decode_seal_low.cu,prefill.cu,prefill_lb.cu,prefill_seal.cu,seal_pack.cu,dispatch.cpp}` + `{gqa_qsa.h,gqa_common.cuh,gqa_decode.cu,gqa_prefill.cu,qsa_indexer.cu}` | `seppia_kernels_attn` | `seppia::kernels::attn` | `D=128` & `D=256` GQA FlashAttention, `MFlashKV`/`TurboQuant`/`SealKV` pack/decode/multi-wave `256 MiB` prefill unpack, `1`-bit `1M` union bitmap, batched per-lane Split-K decode, and QSA FP8 4:1 block-sparse indexer |
| `gdn/{gdn.h,gdn_device.cuh,conv1d.cu,norm_gated.cu,prefill.cu,recurrent.cu}` | `seppia_kernels_gdn` | `seppia::kernels::gdn` | Gated DeltaNet causal `conv1d_silu`, chunked WY prefill, fused recurrent delta-rule decode, batched multi-slot step & speculative SSM replay commit, `rms_norm_gated_sigmoid{_q8}` |
| `dense/{dense.h,weight_tile.cuh,reduce.cuh,gemv.cu,dequant.cu,mix.cu,gates.cu,router.cu,rows.cu}` | `seppia_kernels_dense` | `seppia::kernels::dense` | Weight-stationary `WeightTile<Fmt>` batched/single GEMVs (`M <= 64`), `dequant_rows()`, fused `router` (with shared-expert piggyback gate), `mix`, `gates`, `embed` |
| `moe/{moe.h,moe_device.cuh,up.cu,down.cu,route.cu,wgemm.cu}` (+ `{up,down}_120a.cu`) | `seppia_kernels_moe` | `seppia::kernels::moe` | Decode `up`/`down` (`M <= 8`), token-grouped `route` + `wgemm` (`M > 8` & prefill) across `NVFP4`, `MXFP8`, `INT8`, `FP8`, `BF16`, and GGUF K/I-quants |
| `control/{control.h,ops.cu}` | `seppia_kernels_control` | `seppia::kernels::control` | Pipelined width-1 chain advance/undo, verify rollback, CUDA conditional `SWITCH` ops |
| `head/{head.h,head_device.cuh,pruned_unembed.h,select.cu,radix.cu,pruned_unembed.cu}` | `seppia_kernels_head` | `seppia::kernels::head` | Vectorized `argmax`, pruned Tensor Core unembed, top-$k$/top-$p$/min-$p$ radix sampling, penalties, and batched speculative `verify_accept` |
| `norm/{norm.h,norm.cu}` | `seppia_kernels_norm` | `seppia::kernels::norm` | RMSNorm, LayerNorm, GELU, SiLU, SwiGLU, residual/bias ops |
| `rope/{rope.h,rope.cu}` | `seppia_kernels_rope` | `seppia::kernels::rope` | Zero-spill NeoX + YaRN rotary embeddings with Cody-Waite $2\pi$ range reduction |

### `src/nn/` & `src/models/` — Neural Primitives & Multi-Model Runtimes (Explicit Targets, Zero `GLOB`)
| Folder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `src/nn/{ctx.h,tensor.h,nn_internal.h}` + `{norm,rope,linear,mlp,embedding,attn,moe,head}.{h,cpp}` | `seppia_nn` | `seppia::nn` | Non-polymorphic primitives + `nn::Ctx::measure()` / `nn::Ctx::over()` scoped scratch bump allocator and stream-owned Q8 activation scratch |
| `src/models/common/{model.h,host_stage.h}` + `{registry,qcache,nvfp4_reorder,suffix,dflash2_host}.{h,cpp}` + `{graph,dflash2}.{h,cpp}` + `dflash2_kernels.cu` | `seppia_models_common_host`, `seppia_models_common` | `seppia::models`, `seppia::model`, `seppia::dflash2`, `seppia::qcache`, `seppia::draft` | `ModelRuntime` interface, checkpoint auto-detection registry, LRU `GraphCache`, multi-slot `DFlash2` block-diffusion drafter, `SuffixIndex` Tier-1/Tier-2 drafter, NVFP4 reorder, quantized weight disk cache |
| `src/models/qwen4/{arch.h,qwen4.h,qwen4_internal.h,ple.h,ple.cpp,mtp.h,mtp.cpp,vision.h,vision.cpp,qwen4.cpp,qwen4_load.cpp,qwen4_forward.cpp,qwen4_batch.cpp,qwen4_spec.cpp,qwen4_kernels.h,qwen4_kernels.cu}` + `kernels/vision/vision.{h,cu}` | `seppia_model_qwen4_host`, `seppia_model_qwen4` | `seppia::models::qwen4` | `Qwen4-35B-A3B` runtime: 3:1 GDN + QSA/SealKV hybrid forward, 4-stream INT8 MMA mHC kernels, `20.5B` `mmap` PLE streaming, Native/Hybrid MTP, `--max-batch 1..8` continuous batching (`160`-entry `GraphCache`, `~2 ms` HBM2e `clone_slot_checkpoint`, SRPF slices), `PP=2`/`TP=2`, and Qwen4 ViT + M-RoPE |
| `src/models/inkling2/{arch.h,inkling2.h,runtime_internal.h,name_map.h,name_map.cpp,edit.h,edit.cpp,weights.h,weights.cpp,state.h,state.cpp,inkling2.cpp,prefill.cpp,decode.cpp,spec.cpp,dspark.h,dspark.cpp,vision.h,vision.cpp}` + `kernels/draft/{draft.h,device.cuh,rng.cuh,shortlist.h,shortlist.cpp,draft_shortlist.bin,accept.cu,attention.cu,block.cu,fold.cu,markov.cu}` + `kernels/vision/vision.{h,cu}` | `seppia_model_inkling2_host`, `seppia_model_inkling2` | `seppia::models::inkling2`, `seppia::draft`, `seppia::edit` | `Inkling-2-Mini` runtime: 48-visit looped MoE, SealKV, CUDA 12.8 conditional `SWITCH` graphs, `DSpark` + hybrid drafter, ViT tower, and `--ablate`/`--steer` loader |

### `src/text/`, `src/image/`, `src/engine/`, `src/serve/`, `src/cli/`, `tools/seppia-router/`
| Folder & Files | Target | Namespace / Package | One-Line Job |
|---|---|---|---|
| `src/text/{unicode,pyjson,jinja,tokenizer,chat}.{h,cpp}` | `seppia_text` [CPU] | `seppia::text` | BPE tokenizer (Safetensors & GGUF), Jinja2 chat renderer, `DriftMap` TITO zero-re-tokenization cache stabilizer, O(1) `StreamParser` |
| `src/image/{image.h,image.cpp,resize.cpp,stb_image_impl.cpp}` | `seppia_image` [CPU] | `seppia::image` | PNG/JPEG/GIF/BMP/WebP decode, alpha checkerboard, box-filter resize, content-hash image token IDs |
| `src/engine/host/{options,scheduler,fake}.{h,cpp}` | `seppia_engine_host` [CPU] | `seppia` | `Options` parser (sole non-CLI `getenv` site), continuous-batching & single-stream `Scheduler` (`CancelToken`), `FakeEngine` |
| `src/engine/cuda/{live.cpp,slot_pool.h,slot_pool.cpp,validate.h,validate.cpp}` | `seppia_engine_cuda` | `seppia` | `LiveEngine` (`open_engine()`, SRPF interleaved decode/prefill), multi-slot `SlotPool` (VRAM reuse, `~2 ms` HBM2e fork, L2/L3 parking with 5-point SSD guardrails), `validate` driver |
| `src/serve/{http,chat,openai,responses,anthropic,telemetry}.{h,cpp}`, `web/index.html` → `${CMAKE_BINARY_DIR}/generated/serve/web_ui.h` | `seppia_serve` [CPU] | `seppia::serve` | OpenAI `/v1/chat/completions`, stateful `/v1/responses`, Anthropic `/v1/messages`, `/health`, `/v1/models`, `/v1/stats` (NVML + KV/SSD endurance), `/v1/logs`, and embedded Web UI |
| `src/cli/{args,banner,bench_suite}.{h,cpp}`, `commands.h`, `{main,serve,bench,validate,suffix_build}.cpp` | `seppia` [CLI bin] | `seppia::cli`, `seppia::bench` | Unified `seppia` binary (`serve | bench | validate | suffix-build`), `llm-serving-bench v3.3` runner, `ArgParser`, TTY startup banner |
| `tools/seppia-router/{go.mod,main.go,prefix.go,router.go,state.go,proxy.go,router_test.go}` | `seppia-router` [Go 1.21 bin] | `main` | Zero-dependency multi-GPU prefix-affinity HTTP/SSE router (zero-copy rolling SHA-256 across OpenAI Chat / Responses / Anthropic Messages, VRAM-hot & SSD-parked LRU affinity, failover, aggregated `/health` & `/v1/stats`) |

---

## 4. Test Layout (`tests/<tier>/`, Target-Scoped Linking)

Every test executable links `seppia_test_support` (`tests/common/test_support.h`) plus only the libraries under test. GPU tests (`l0`, `l1`, `soak`) declare `RESOURCE_LOCK gpu` and `SKIP_RETURN_CODE 77`; L0 CPU reference oracles compile with `-fno-fast-math -ffp-contract=off`.

- **`tests/cpu/`** (`ctest -L cpu`, 32 tests):
  `design_headers`, `core_parse_math`, `core_safetensors`, `core_gguf`, `core_layout_pack`, `core_os_memory`, `weights_policy`, `gpu_profile`, `kv_math`, `kv_sealkv`, `tier_host`, `draft_suffix`, `disk_tier`, `edit_parser`, `model_name_map`, `model_nvfp4_reorder`, `qcache`, `models_registry`, `models_qwen4`, `models_dflash2`, `text_pyjson`, `text_tokenizer`, `text_stream`, `image_decode`, `engine_options`, `engine_scheduler`, `serve_stats_http`, `serve_protocols`, `bench_suite` (+ `core_cuda_memory`, `nn_ctx`, `engine_session` when `SEPPIA_ENABLE_CUDA=ON`).
- **`tests/l0/`** (`ctest -L l0`, 22 tests):
  `nn_primitives`, `kernels_dense_gemv`, `kernels_moe_experts`, `kernels_moe_tp`, `kernels_attn_decode`, `kernels_attn_lb`, `kernels_attn_seal`, `kernels_attn_prefill`, `kernels_gqa_qsa`, `kernels_head_sample`, `kernels_pruned_unembed`, `dflash2_kernels`, `kernels_draft_block`, `kernels_vision_vit`, `kernels_qwen4_vision`, `kernels_bitlock`, `kernels_gdn`, `core_peer`, `core_allreduce`, `core_allreduce_timeout`, `core_allreduce_stab`, `core_allreduce_stab_launch` (+ `core_allreduce_soak` under `-L soak`).
- **`tests/l1/`** (`ctest -L l1`, 9 tests):
  `model_layer`, `model_reuse`, `model_decode_graph`, `model_prefill`, `model_drafter`, `model_vision`, `model_pp_synthetic`, `model_tp_synthetic`, `model_batch_parity`.

---

## 5. CLI Serving Reference (`seppia serve` / `bench` / `validate` / `suffix-build`)

```bash
# Qwen4-35B-A3B with SealKV 4+2, DFlash2 speculative decoding, 8-slot continuous batching, and L2/L3 KV tiering
seppia serve /path/to/Qwen4-35B-A3B.gguf \
  --quant kv=seal42 --ctx auto \
  --drafter dflash2 --drafter-path /path/to/Qwen4-DFlash2 \
  --ple-path /path/to/Qwen4-PLE --embed-host \
  --max-batch 8 --prefill-slice 4096 \
  --kv-host-budget auto --kv-disk-dir /var/cache/seppia-kv --kv-disk-budget 64G
```

| Flag | Scope | Behavior |
|---|---|---|
| `--quant COMP=FMT[,...]` | All engine cmds | Repeatable quantization spec: `dense=<fmt>`, `draft={int4,int8,bf16}`, `kv={bf16,fp8,int8,k8v4,int4,fp4,tq4,tq3,seal4,seal42,seal3,seal2}`, `vision={auto,bf16,fp8,int8,int4,w4a8}`. |
| `--ctx N\|auto[:CAP]` | All engine cmds | Fixed context tokens or `auto` (`auto:CAP` overrides the default `512,000` auto-fit ceiling, e.g. `auto:1048576`). |
| `--max-batch N` | All engine cmds | Concurrent continuous-batching slots `[1, 8]` (default: `1`; env: `SEPPIA_MAX_BATCH`). |
| `--prefill-chunk N` | All engine cmds | Tokens per internal prefill forward chunk (env: `SEPPIA_PREFILL_CHUNK`). |
| `--prefill-slice N` | All engine cmds | Tokens per reentrant SRPF prefill slice interleaved between decode bursts (`>= 256`, default: `4096`; env: `SEPPIA_PREFILL_SLICE`). |
| `--drafter KIND` / `--spec` | All engine cmds | Speculative drafter `{none,dspark,dflash2,mtp,suffix,hybrid}` (`--spec` is shorthand for `dspark`); configure paths via `--drafter-path`, `--suffix-corpus`, `--draft-tokens`, `--min-confidence`. |
| `--ple-path PATH` | All engine cmds | External `20.5B` PLE $n$-gram table checkpoint directory (`mmap`-streamed in zero VRAM; env: `SEPPIA_PLE_PATH`). |
| `--embed-host` / `--no-embed-host` | All engine cmds | Pin BF16 token embedding table in `cuda::MappedHost` RAM vs. GPU VRAM (env: `SEPPIA_EMBED_HOST`). |
| `--vision` / `--no-vision` | All engine cmds | Enable/disable ViT vision tower; `--vision-path` / `--mmproj` loads a sidecar `mmproj-*.gguf`. |
| `--devices LIST` / `--parallel MODE` | All engine cmds | 2-GPU execution (`--devices 0,1 --parallel {pp,tp}`; env: `SEPPIA_DEVICES`, `SEPPIA_PARALLEL`, `SEPPIA_ALLREDUCE`, `SEPPIA_PEER`). |
| `--kv-host-budget SIZE\|auto\|off` | All engine cmds | L2 pinned DDR4 `HostRam` KV parking budget (env: `SEPPIA_KV_HOST_BUDGET`). |
| `--kv-disk-dir DIR` / `--kv-disk-budget SIZE` | All engine cmds | L3 `O_DIRECT` NVMe disk spill tier directory and byte budget (env: `SEPPIA_KV_DISK_DIR`, `SEPPIA_KV_DISK_BUDGET`). |
| `--min-park-tokens N` | All engine cmds | Minimum prompt tokens eligible for L2/L3 KV parking (default: `4096`; env: `SEPPIA_MIN_PARK_TOKENS`). |
| `--min-park-delta-tokens N` | All engine cmds | Minimum token growth required before rewriting an existing L3 disk `.kv` prefix (default: `4096`; env: `SEPPIA_MIN_PARK_DELTA_TOKENS`). |
| `--append-system-file PATH` | `serve` | Append UTF-8 system prompt file unless request sends `X-Seppia-No-System-Patch: 1` (env: `SEPPIA_APPEND_SYSTEM_FILE`). |
| `--image-max-tokens N` / `--max-images N` / `--max-image-tokens N` | `serve` | Per-image (`4096`), count (`16`), and per-request (`32768`) vision token guardrails. |
