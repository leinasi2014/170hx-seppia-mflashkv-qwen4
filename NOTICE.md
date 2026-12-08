# Provenance & Dual-License Notice (`170hx-seppia-mflashkv-qwen4`)

**Repository:** [`https://github.com/leinasi2014/170hx-seppia-mflashkv-qwen4`](https://github.com/leinasi2014/170hx-seppia-mflashkv-qwen4)  
**Upstream Base:** [`https://github.com/sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia) (codebase forked at commit `8760ed5`; verbatim upstream `LICENSE` text from `sfumato-ai/seppia@d3c1e3f`)

This document defines the exact, unambiguous legal provenance boundary across all files in `170hx-seppia-mflashkv-qwen4`:

1. **Upstream Base & Modified / Derivative C++20/CUDA Engine, Kernels & Tests ([LICENSE](LICENSE) — BSL-1.1 → Apache-2.0 on `2030-12-07`)**:
   Under the upstream Business Source License 1.1 (*"All copies of the original and modified Licensed Work, and derivative works of the Licensed Work, are subject to this License"*), **all C++20/CUDA engine, kernel, model, tier, CLI, web, and C++/CUDA test sources** under `include/`, `src/`, `tests/`, `web/`, `cmake/`, and `scripts/` — explicitly including `src/engine/cuda/slot_pool.{h,cpp}` (derived from upstream `session.{h,cpp}`), `src/models/qwen4/qwen4_batch.cpp` (implementing `Qwen4Runtime` methods and derived from `qwen4_spec.cpp`), and `tests/l1/model_batch_parity.cpp` (binding internal BSL-1.1 engine/kernel headers) — are governed as a combined/derivative work by upstream **BSL-1.1** (`Copyright © 2026 ScrapeGraphAI Inc. (d/b/a Sfumato AI)`, converting automatically to **Apache-2.0** on `2030-12-07`). Additionally, `leinasi2014` (`Copyright (c) 2026 leinasi2014`) grants a permissive **MIT** license ([LICENSE-MIT](LICENSE-MIT)) over `leinasi2014`'s own separable copyrightable author contributions to the fullest extent permitted without overriding upstream BSL-1.1 terms.
2. **Standalone Original Tools, Benchmark Dossiers, Figures & Governance ([LICENSE-MIT](LICENSE-MIT) — Pure MIT License)**:
   Components authored independently from scratch by `leinasi2014` with zero C++20/CUDA linkage to the BSL-1.1 engine — specifically `tools/seppia-router/`, `docs/ARCHITECTURE.md`, `docs/BENCHMARKS.md`, `docs/assets/fig_cmp170hx_*`, `docs/HOUSE/FIRST_TRY_BUILDER.md`, `NOTICE.md`, `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md`, `.editorconfig`, `.clang-format`, and `.github/` — are standalone original works licensed purely under the OSI-approved **MIT License** (`Copyright (c) 2026 leinasi2014`).
3. **Vendored Third-Party Libraries (`third_party/`, [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md))**:
   The 7 vendored open-source C/C++ libraries under `third_party/` remain governed by their respective permissive licenses (MIT / BSD-3-Clause / Public Domain).

---

## 1. Component-Level Provenance Matrix

| Category & Component Path | Copyright Holder(s) | Governing License | Provenance & Technical Scope |
| :--- | :--- | :--- | :--- |
| **Upstream `seppia` Base (`8760ed5`)**<br>`include/seppia/`, `src/`, `cmake/`, `scripts/`, `tests/`, `web/`, `CMakeLists.txt`, `CMakePresets.json`, `DESIGN.md`, `docs/{CODING_STYLE,DEVELOPMENT,MODULES,PERF_ENGINEERING,ceilings,sealkv}.md`, `docs/HOUSE/{BIG_CHIEF_UNSLOP,GENERAL_OF_PRS}.md` | `Copyright © 2026 ScrapeGraphAI Inc. (d/b/a Sfumato AI)` | **BSL-1.1** ([LICENSE](LICENSE)) → **Apache-2.0** on `2030-12-07` | Bare-metal C++20/CUDA inference foundation, `SealKV` / `TurboQuant` codecs, `Qwen4` & `Inkling-2-Mini` base runtimes, `DFlash2` / `DSpark` / `SuffixDecoding` drafters, GGUF/Safetensors loaders, HTTP/Web UI shell, and `perf_lint.py`. |
| **Modified & Derivative C++20/CUDA Engine, Kernels & Tests (`f2f5e73..HEAD`)**<br>`src/engine/cuda/slot_pool.{h,cpp}`, `src/models/qwen4/qwen4_batch.cpp`, `tests/l1/model_batch_parity.cpp`, and all modifications across `include/`, `src/`, `tests/`, `web/`, `CMakeLists.txt`, `CMakePresets.json`, `DESIGN.md` | Upstream base: `Copyright © 2026 ScrapeGraphAI Inc.`<br>Modifications & additions: `Copyright (c) 2026 leinasi2014` | **BSL-1.1** ([LICENSE](LICENSE)) → **Apache-2.0** on `2030-12-07`<br>*(+ author **MIT** grant in [LICENSE-MIT](LICENSE-MIT) over `leinasi2014`'s separable contributions, subordinate to BSL-1.1 until `2030-12-07`)* | • **Dynamic Continuous Batching (`--max-batch 1..8`)**: `SlotPool` (`slot_pool.{h,cpp}`, derived from upstream `session.{h,cpp}`), `qwen4_batch.cpp` (`Qwen4Runtime` batched decode/verify, `{1,2,4,8}` CUDA Graphs, `~2 ms` HBM2e `clone_slot_checkpoint` fork), SRPF (`--prefill-slice`), and `model_batch_parity.cpp` L1 parity tests.<br>• **`SM80` 64 GB (`CMP 170HX` / `A100` GA100) & Multi-GPU `PP=2`/`TP=2`**: lazy VMM heap reservation, Q8_0 split-layout MoE/Dense INT8 `m16n8k32` Tensor Core kernels, weight-stationary `M <= 64` GEMV/HC/Router, `PeerLink`, `AllReduce2` (direct P2P + host-bounce), and half-intermediate `TP=2` MoE (`h2048_i256_e256`).<br>• **`MFlashKV`-Inspired `1M–2M` QSA + `seal42` & 5-Point NVMe Endurance**: `8 KiB` 1-bit sparse-block union bitmap, `256 MiB` multi-wave online-softmax unpack, post-commit `seal42` packing, Direct-I/O (`O_DIRECT` / `FILE_FLAG_NO_BUFFERING`) `tier::DiskStore`, non-PLE GGUF page eviction, `checkpoint_dirty`, `HostRam` L2 coalescing, `--min-park-tokens 4096`, `--min-park-delta-tokens 4096`, `300 s` read-`mtime` throttle, and `/v1/stats` telemetry.<br>• **Agentic Protocols**: on-policy TITO `DriftMap`, OpenAI `/v1/responses`, Anthropic `/v1/messages`, Qwen4 dual-mode sampling defaults, and `--append-system-file`. |
| **Standalone Go Cluster Router (`tools/seppia-router/`)**<br>`go.mod`, `main.go`, `prefix.go`, `proxy.go`, `router.go`, `router_test.go`, `state.go`, `README.md` | `Copyright (c) 2026 leinasi2014` | **Pure MIT** ([LICENSE-MIT](LICENSE-MIT)) | **100% standalone zero-dependency Go 1.21+ binary** communicating strictly over standard HTTP/SSE (zero C++20/CUDA headers or linkage). Implements FNV-1a block-hashed prefix-affinity & load-aware routing, Anthropic `cch=` nonce normalization, `/v1/responses` `previous_response_id` worker pinning, `/v1/stats` cluster aggregation, and health-checked failover. |
| **Standalone Architecture & Benchmark Dossiers & Figures**<br>`docs/ARCHITECTURE.md`, `docs/BENCHMARKS.md`, `docs/assets/fig_cmp170hx_qwen4_1m_4domain.png`, `docs/assets/fig_cmp170hx_qwen4_concurrency.png`, `docs/HOUSE/FIRST_TRY_BUILDER.md`, `NOTICE.md` | `Copyright (c) 2026 leinasi2014` | **Pure MIT** ([LICENSE-MIT](LICENSE-MIT)) | Original system architecture specification, real-hardware benchmark & SASS register-audit dossier, first-try engineering standard, and sanitized performance charts. |
| **Repository Governance, Release Notes & CI Templates**<br>`CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md`, `.editorconfig`, `.clang-format`, `.github/` | `Copyright (c) 2026 leinasi2014` | **Pure MIT** ([LICENSE-MIT](LICENSE-MIT)) | Contributor guidelines, vulnerability disclosure policy, community standards, semantic changelog, formatting configs, and CI/release workflow definitions. |

---

## 2. Third-Party Research & External Code Independence

- **Zero External GPL / Non-OSI Third-Party Code**: All `MFlashKV`-inspired QSA sparse-block union unpacking, multi-wave online-softmax reduction, and Direct-I/O (`O_DIRECT` / `FILE_FLAG_NO_BUFFERING`) NVMe tiering optimizations added on top of `sfumato-ai/seppia` were implemented directly in user-space C++20/CUDA 12.8 without linking Linux kernel modules (`GPL`), NVIDIA DOCA/RDMA libraries, or any code from external non-OSI repositories.
- **Model Weights & Checkpoints**: Neither [LICENSE](LICENSE) nor [LICENSE-MIT](LICENSE-MIT) grants any rights to third-party pretrained model weights (`Qwen/Qwen4-35B-A3B`, `thinkingmachines/Inkling-2-Mini`, `RadixArk/Qwen4-35B-A3B-Dflash2`, etc.), which remain governed by their respective upstream model licenses.

---

## 3. Vendored Third-Party Libraries (`third_party/`)

All 7 third-party libraries bundled under `third_party/` use OSI-approved permissive open-source licenses (zero copyleft / zero GPL). Full copyright notices and verbatim license texts are maintained in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

| Path | Upstream Project | License | Role in `seppia` |
| :--- | :--- | :--- | :--- |
| `third_party/nlohmann/` | [`nlohmann/json`](https://github.com/nlohmann/json) | MIT | Header-only JSON parser and serializer for HTTP APIs, GGUF/Safetensors metadata, and stats |
| `third_party/cpp-httplib/` | [`yhirose/cpp-httplib`](https://github.com/yhirose/cpp-httplib) | MIT | Embedded multi-threaded HTTP/1.1 & SSE server runtime |
| `third_party/utf8proc/` | [`JuliaStrings/utf8proc`](https://github.com/JuliaStrings/utf8proc) | MIT (+ Unicode Data License) | UTF-8 normalization and codepoint classification for BPE tokenization |
| `third_party/spdlog/` | [`gabime/spdlog`](https://github.com/gabime/spdlog) (with bundled `fmt`) | MIT | Structured low-overhead C++ logging |
| `third_party/llama-jinja/` | [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`common/jinja`) | MIT | Native C++ Jinja2 chat-template and tool-call rendering engine |
| `third_party/stb/` | [`nothings/stb`](https://github.com/nothings/stb) (`stb_image.h`) | MIT or Public Domain (Unlicense) | Single-header PNG/JPEG/GIF/BMP decoding for multimodal vision inputs |
| `third_party/libwebp/` | [`webmproject/libwebp`](https://github.com/webmproject/libwebp) (`v1.6.0` decoder) | BSD-3-Clause | Static WebP & animated-WebP image decoder (`x86` SSE2/SSE4.1/AVX2 + generic C) |
