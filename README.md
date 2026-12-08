<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/seppia-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/seppia-banner-light.png">
    <img alt="170hx-seppia-mflashkv-qwen4: Pure C++20/CUDA 12.8 Million-Token LLM Inference Engine" src="docs/assets/seppia-banner-dark.png" width="100%">
  </picture>
</p>

<h1 align="center">170hx-seppia-mflashkv-qwen4</h1>

<h4 align="center">
Pure C++20 / CUDA 12.8 Million-Token LLM Inference Engine<br>
<code>SM80</code> 64 GB <code>CMP 170HX</code> / <code>A100</code> &amp; <code>SM86/89/120</code> · <code>MFlashKV</code> / <code>SealKV</code> Sub-Byte KV Tiering · Dynamic Continuous Batching <code>1..8</code> · Multi-GPU <code>PP=2</code> / <code>TP=2</code> · <code>Qwen4-35B-A3B</code> Speculative Serving
</h4>

<p align="center">
  <a href="#flagship-capabilities"><b>Capabilities</b></a> ·
  <a href="#中文速览-chinese-quick-overview"><b>中文速览</b></a> ·
  <a href="#quickstart"><b>Quickstart</b></a> ·
  <a href="#cli-flags--environment-reference"><b>CLI Flags</b></a> ·
  <a href="#benchmarks-overview"><b>Benchmarks</b></a> ·
  <a href="docs/ARCHITECTURE.md"><b>Architecture</b></a> ·
  <a href="docs/BENCHMARKS.md"><b>Full Dossier</b></a> ·
  <a href="#dual-license--provenance"><b>License</b></a>
</p>

---

## Flagship Capabilities

`170hx-seppia-mflashkv-qwen4` extends the bare-metal `seppia` C++20/CUDA engine (`#include <seppia/...>`, CLI binary `seppia`) into a production-grade million-token and multi-agent serving stack spanning **64 GB Ampere `SM80` (`NVIDIA CMP 170HX` / `A100`)**, **24 GB consumer GPUs (`RTX 3090` `sm_86`, `RTX 4090` `sm_89`)**, and **Blackwell (`RTX 5090` / `RTX PRO 6000` `sm_120a`)**:

- **Pure C++20 / CUDA 12.8, Zero Python**: Single native binary (`seppia`) with zero external runtime dependencies, strict 6-layer acyclic DAG (`core → kernels → nn → models → engine → serve → cli`), zero hot-loop `cudaMalloc`/`cudaDeviceSynchronize` enforced in CI by `scripts/perf_lint.py --strict`, and **`0` register spills (`0 B` stack frame, `0` `STL`, `0` `LDL`)** audited across **`16,884` kernel instantiations** (`14.1M` SASS instructions) on `sm_80`, `sm_86`, `sm_89`, and `sm_120`.
- **`1M–2M` Context on a Single `64 GB CMP 170HX` (`SM80`) or `24 GB RTX 4090 / 3090`**: Clean-room `MFlashKV`-inspired 1-bit QSA block-union multi-wave unpack + trellis-coded [SealKV](docs/sealkv.md) (`seal42` 4-bit K / 2-bit V CPTC `L=10` Viterbi trellis) packs **`1M` KV tokens into `4.26 GiB`** (`4.57 GiB` including FP8 QSA index). On a single `64 GB CMP 170HX` running **`Qwen4-35B-A3B-Q8_0` + `DFlash2`**, `seppia` sustains **`333.3 tok/s` decode at `1,042,969` tokens** (`79.5%` retention from `4K → 1M` across a `256×` context jump!) and peaks at **`430.5 tok/s` (`16K` Code)** / **`8,783.9 tok/s` cold prefill** inside **`40.88 GiB` (`41,860 MiB`) flat peak VRAM** — while a `24 GB RTX 4090` (`UD-IQ4_XS`, `kv=seal2`, `--embed-host`) reaches **`704.1 tok/s`** (`math_reasoning`) / **`700.3 tok/s`** (`code`) and holds `1M` context in `23.0 GiB` VRAM.
- **Dynamic Continuous Batching (`--max-batch 1..8`) for Multi-Agent Swarms**: Hybrid execution pairs weight-stationary INT8 `m16n8k32` batched Dense/HC/MoE/LmHead (`M_total <= 64`, streaming `35 GiB` weights **`1.0×` per verify step**) with per-lane isolated QSA/GQA/GDN/PLE sequence kernels and `{1, 2, 4, 8}` CUDA Graph bucketing (`0.0%` `B = 1` single-stream regression; `100%` token-exact across all 12 `L1` batch parity suites). On a single `CMP 170HX 64GB`, scaling `1 → 8` `64K` slots adds only **`+3.51 GiB` VRAM** (`~514 MiB/slot`), reaches **`238.7 tok/s` wall / `254.7 tok/s` decode** while cutting multi-agent `TTFT` **`4.02×–4.38×`** (`1,787 → 445 ms` at `C=4`; `3,841 → 876 ms` at `C=8`), forks a **`22,748`-token shared prefix in `40 ms` first-branch `TTFT`** (`14.76×` faster than cold via intra-GPU HBM2e `clone_slot_checkpoint`), and slashes interactive `TTFT` under a concurrent `55.7K`-token cold prefill by **`16.25×` (`7,028.6 ms → 432.6 ms`)** via **SRPF slice-reentrant prefill preemption** (`--prefill-slice`).
- **3-Tier Direct-I/O KV Hierarchy & 5-Point NVMe SSD Write-Endurance Guardrails**: `L1 GPU VRAM ↔ L2 Pinned DDR4 HostRam ↔ L3 O_DIRECT / FILE_FLAG_NO_BUFFERING NVMe SSD` bypasses OS page caches so `200+ GB` NVMe KV swaps never evict Qwen4's host-mapped `20.5B` PLE n-gram table (`0.00 GiB` GPU VRAM). Verified on hardware at **`0 B/tok` runtime decode SSD I/O**, backed by per-slot `checkpoint_dirty` tracking, `HostRam` L2 dirty coalescing (`0 B` disk write on L2 hits), `--min-park-tokens 4096`, `--min-park-delta-tokens 4096` (`+0 B` disk write on `< 4,096`-token extensions via `disk.skipped_parks`), a `300 s` lazy read-`mtime` throttle (`0` inode journal writes on hot NVMe restores), and live `/v1/stats` byte/op counters.
- **Multi-GPU (`PP=2` & `TP=2` PCIe P2P) + `tools/seppia-router` Go Prefix-Affinity Cluster Router**: Built for multi-card `CMP 170HX` / `A100` / `RTX 3090/4090` servers without NVLink (including PCIe Gen2/Gen3/Gen4 switches), pairing single-process `--devices 0,1 --parallel tp|pp` with a standalone zero-dependency Go 1.21+ prefix-affinity HTTP/SSE cluster router ([tools/seppia-router/README.md](tools/seppia-router/README.md)).
- **Full Agentic API Compatibility**: Native OpenAI `/v1/chat/completions`, stateful `/v1/responses` (`previous_response_id`), Anthropic `/v1/messages` & `/v1/messages/count_tokens`, on-policy Token-In-Token-Out (`TITO`) `DriftMap`, Qwen4 dual-mode thinking/non-thinking sampling defaults, `--append-system-file`, and an embedded offline Web UI.

---

## 中文速览 (Chinese Quick Overview)

**`170hx-seppia-mflashkv-qwen4`** 是纯 C++20 / CUDA 12.8 原生零 Python 依赖的百万上下文大模型推理引擎（单二进制 `seppia`，C++ 命名空间 `seppia`），专为 **`64 GB NVIDIA CMP 170HX` / `A100` (`SM80`)** 多卡无 NVLink 矿机/服务器与 **`24 GB RTX 3090 / 4090 / 5090` (`SM86/89/120`)** 消费级显卡打造：

1. **单卡 `64 GB CMP 170HX` 跑满 `1M` (`1,048,576`) `Qwen4-35B-A3B-Q8_0`**：净室融合 `MFlashKV` 1-bit QSA 稀疏并集多波次按需解包与 `SealKV` (`seal42` 4b K / 2b V 维特比格型量化，**`1M` 主 KV 仅占 `4.26 GiB`**），配合 `20.5B` PLE n-gram 词表主机 `mmap` 零显存驻留与 `DFlash2` 投机解码，`16K` 代码峰值达 **`430.5 tok/s`**（冷预填充 **`8,783.9 tok/s`**），在 **`1,042,969` token** 百万深度下仍保持 **`333.3 tok/s`** 解码（相比 `4K` 保持 **`79.5%`** 速度，峰值显存恒定 **`40.88 GiB`**，留有 `23.12 GiB` 余量）。
2. **`1..8` 动态连续批处理 (`--max-batch 1..8`) + `40 ms` 显存内前缀分叉 + `16.25×` SRPF 切片抢占**：权重驻留 INT8 `m16n8k32` 批算子每步仅读 `1.0×` 权重，序列状态（QSA/GQA/30 层 GDN/PLE/`DFlash2`）严格按槽位隔离（`32/32` CPU 与 `38/38` GPU `L0/L1` 单测全绿，`B=2,4,8` 12 组批等价性 `100%` 逐 token 精确一致）。单张 `CMP 170HX 64GB` 从 `1` 槽扩至 `8 × 64K` 槽仅增 **`+3.51 GiB` 显存**（`~514 MiB/槽`），多 Agent 并发聚合吞吐达 **`238.7 tok/s`（解码窗口 `254.7 tok/s`）** 且 `TTFT` 缩短 **`4.02×–4.38×`**；`22.7K` 共享仓库前缀 4 路并发 HBM2e 分叉首分支 **`TTFT` 仅 `40 ms`**（比冷填充快 **`14.76×`**）；后台 `55.7K` 长文冷预填充期间插入交互短请求，通过 SRPF 切片抢占将 `TTFT` 从 `7,028.6 ms` 压至 **`432.6 ms`（提速 `16.25×`）**。
3. **三级零页缓存污染 KV 存储与 5 重 NVMe 寿命保护（真机验证 `0 B/tok` 解码写盘）**：`L1 VRAM ↔ L2 DDR4 HostRam ↔ L3 O_DIRECT / NO_BUFFERING NVMe SSD` 彻底保护主机 `30 GiB` 内存中的 `20.5B` PLE 表不被页缓存挤出；实测验证解码期 **`0 B/tok`** SSD I/O、`HostRam` L2 脏页合并 `0 B` 落盘、`< 4096` token 增量写盘精准拦截（`disk.skipped_parks`）与 `300s` 惰性 `mtime` 节流（热恢复零 inode 元数据写）。
4. **多卡与生态全兼容**：支持单进程 PCIe P2P `--parallel tp` / `--parallel pp`，附带零外部依赖的 Go 前缀亲和集群路由器 [`tools/seppia-router`](tools/seppia-router/README.md)，原生支持 OpenAI `/v1/chat/completions`、`/v1/responses`、Anthropic `/v1/messages` 与 TITO `DriftMap`。详尽硬件实测与算子寄存器审计见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)，系统架构见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

### `seal42` vs 无损 `bf16` KV 缓存精度与显存对比

**一句话结论**：`seal42`（`4-bit K / 2-bit V` `L = 10` 维特比格型量化 CPTC）将 `Qwen4-35B-A3B` 的 **`1M`（百万 token）KV 缓存压缩 `4.69×`（立省 `15.73 GiB` / `-78.65%`：`20.00 GiB → 4.27 GiB`；计入 `0.31 GiB` FP8 QSA 索引为 `20.31 GiB → 4.58 GiB` 即 `-77.45%`；再计入 `62.81 MiB` FP32 GDN 全序列状态为 `20.37 GiB → 4.64 GiB` 即 `-77.22%`）**，同时端到端输出 Logit 偏移控制在 **`0.024%–0.35%`** 以内，贪婪解码 **Top-1 一致率 `100.00%`**，`32K–128K` 32 项高熵多针精确召回 **`32 / 32`（`100.00%`）**。

| 评估维度 | `seal42` (`4-bit K / 2-bit V` CPTC) | 无损 `bf16` (`16-bit K / 16-bit V`) | 精度差异 / 显存收益 |
| :--- | :---: | :---: | :--- |
| **`1M` Token KV 显存占用** *(含 `0.31 GiB` FP8 QSA)* | **`4.27 GiB`** *(`4.58 GiB`；纯压缩池 `4.26 GiB`)* | `20.00 GiB` *(`20.31 GiB`)* | **缩小 `4.69×`（直省 `15.73 GiB` / KV `-78.65%`；含 QSA `-77.45%`）** |
| **贪婪解码一致率 (`4K` Top-1 Match)** | **`100.00%`** | `100.00%` | **`0.00%` 差距** *(优于标量 6-bit `k8v4` 的 `94.12%`)* |
| **输出 Logit 余弦相似度 (Cosine)** | **`0.999761`** | `1.000000` | **仅 `0.024%` 偏差** *(单层注意力余弦 `> 0.9999`)* |
| **输出概率分布偏移 (Mean KL 散度)** | **`0.003492` nats** | `0.000000` | **`< 0.01` 人类无感无损区** *(约 `0.35%` 概率偏移，`0` 投机违例)* |
| **长上下文高熵多针精确召回 (`32K–128K`, 32 针)** | **`32 / 32` (`100.00%`)** | `100.00%` | **`0%` 掉点** *(16 位十六进制/IPv6:端口/9 位小数/中文编号/状态覆盖与算术，纯 `reuse=extend` 关闭思考)* |
| **`4K → 1M` 投机解码附加接受率 (`DFlash2`)** | **`1.58 → 2.08` bonus tok/rnd** | 无损基准流形 | **`1,043,726` token 全程零分布漂移** |

> **为什么 `Qwen4 + seal42` 几乎等效无损？** ① 全模型 **`30 / 40`（`75%`）层 GDN 线性记忆层**保持 **`FP32` 无压缩（固定 `62.81 MiB`）**；② 每层注意力首部 **`128` token Prefix Sink + 最近 `240` token 滑动窗口**保持 **`BF16` 无损（`7.50 MiB`）**；③ `1M` 全局粗检索由独立的 **`FP8` QSA 索引池（`0.31 GiB`）**完成；④ 仅 `10` 层 QSA 中段历史在 `128` 维沃尔什-阿达玛旋转消峰与 `16`-token 均值剥离后执行 `4b K / 2b V` 维特比编码（详见 [docs/sealkv.md](docs/sealkv.md)）。若业务需对超长不可压缩随机 Base64 / 密文做逐字符原样复读，可切换 `--quant kv=seal4`（`4b K / 4b V`，`1M` 仅 `5.52 GiB` KV［纯压缩池 `5.51 GiB`］/ 含 `0.31 GiB` QSA `5.83 GiB`，`Mean KL` 进一步降至 `0.001062`）。

---

## Visual Showcase

<p align="center">
  <img src="docs/assets/fig_cmp170hx_qwen4_1m_4domain.png" alt="NVIDIA CMP 170HX 64GB SM80 x Qwen4-35B-A3B-Q8_0 1K to 1M 4-Domain Benchmark" width="100%">
  <br>
  <sub><b>Single-Card 1K → 1M Context (`1,043,726` tokens) on `CMP 170HX 64GB` (`SM80`)</b>: `333.3 tok/s` decode at `1,042,969` tokens (`79.5%` speed retention vs `4K`), `430.5 tok/s` peak `16K` Code decode, `8,783.9 → 5,213.0 tok/s` cold prefill, flat `40.88 GiB` VRAM.</sub>
</p>

<p align="center">
  <img src="docs/assets/fig_cmp170hx_qwen4_concurrency.png" alt="Dynamic Continuous Batching (Batch = 1..8) x Concurrency (C = 1..8), SRPF Preemption, 40 ms HBM2e Fork, and NVMe SSD Endurance on CMP 170HX 64GB" width="100%">
  <br>
  <sub><b>Real GPU Dynamic Continuous Batching (`Batch = 1..8` × `Concurrency = 1..8`) on `CMP 170HX 64GB` (`SM80`)</b>: `4.38×` faster `C=8` `TTFT` (`3,841 → 876 ms`), `254.7 tok/s` peak decode-window / `238.7 tok/s` wall throughput, `16.25×` faster interactive `TTFT` via SRPF (`7,028.6 → 432.6 ms`), `40 ms` first-branch / `190.9 ms` avg 4-way `22.7K`-token HBM2e fork, `+514 MiB`/slot VRAM scaling, and `0 B/tok` 5-Point NVMe SSD endurance.</sub>
</p>

<p align="center">
  <img src="docs/assets/fig_seppia_vs_sglang.png" alt="seppia on 1x RTX 4090 vs SGLang on 1x H200 and Qwen4 1M Native Context" width="100%">
</p>

<p align="center">
  <img alt="seppia streaming Qwen4-35B-A3B with 1M context, DFlash2, and live telemetry HUD in 1x real-time on one 24 GiB RTX 4090" src="docs/assets/seppia-demo-qwen4-1m-470tps.gif" width="100%">
</p>

---

## Quickstart

### 1. Build from Source or Download a [Release Binary](https://github.com/leinasi2014/170hx-seppia-mflashkv-qwen4/releases)

Requires **CMake 3.28+**, **Ninja**, a **C++20 compiler** (`GCC 13+` on Linux or `MSVC 2022` on Windows), and **CUDA Toolkit 12.8+** (`12.4+` supported for `sm_80/86/89`; `12.8+` required for Blackwell `sm_120a`).

```bash
git clone https://github.com/leinasi2014/170hx-seppia-mflashkv-qwen4.git
cd 170hx-seppia-mflashkv-qwen4

# Target-specific single-arch builds (fastest compile):
cmake --preset sm80  && cmake --build --preset sm80 -j     # NVIDIA CMP 170HX 64GB / A100 (sm_80)
cmake --preset sm86  && cmake --build --preset sm86 -j     # RTX 3090 (sm_86)
cmake --preset sm89  && cmake --build --preset sm89 -j     # RTX 4090 (sm_89)
cmake --preset sm120 && cmake --build --preset sm120 -j    # RTX 5090 / RTX PRO 6000 (sm_120a)

# Multi-arch portable release fatbin (sm_80 + sm_86 + sm_89 + sm_120):
cmake --preset release && cmake --build --preset release -j

# Zero-GPU CPU unit test suite + static hot-path perf-lint gate:
python3 scripts/perf_lint.py --strict
cmake --workflow --preset cpu-tests
```

### 2. Serve `1M` Context + Dynamic Batching on `64 GB CMP 170HX` / `A100` (`SM80`)

On `64 GB` HBM2e cards, `Qwen4-35B-A3B` runs in full **`Q8_0`** precision (`35.05 GiB` weights) with `seal42` KV (`4.26 GiB @ 1M`), host-mapped `20.5B` PLE shard (`0.00 GiB` VRAM), `DFlash2` speculation, dynamic continuous batching (`--max-batch 4` fits **`4 × 1M` full slots simultaneously** in `55.3 GiB` VRAM!), SRPF slice preemption, and 3-tier `O_DIRECT` NVMe parking:

```bash
./build/sm80/seppia serve ./Qwen4-35B-A3B-Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --drafter dflash2 --drafter-path ./Qwen4-35B-A3B/DFlash2 \
  --quant kv=seal42 --ctx 1048576 \
  --max-batch 4 --max-queue 16 --prefill-slice 4096 \
  --kv-host-budget auto --kv-disk-dir /mnt/nvme-kv/gpu0 --kv-disk-budget 80G \
  --min-park-tokens 4096 --min-park-delta-tokens 4096 \
  --host 0.0.0.0 --port 18090
```

### 3. Serve `1M` Context on One `24 GB RTX 4090 / RTX 3090` (`SM89 / SM86`)

Pull `UD-IQ4_XS` from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and the 754 MB drafter from [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2):

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-IQ4_XS*" --local-dir ./Qwen4-35B-A3B/UD-IQ4_XS
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./Qwen4-35B-A3B/DFlash2

# 1M context + DFlash2 speculative decoding in 23.0 GiB VRAM (swap sm89 -> sm86 on RTX 3090)
./build/sm89/seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter dflash2 --drafter-path ./Qwen4-35B-A3B/DFlash2 \
  --quant kv=seal2 --embed-host --ctx 1048576 --port 8003
```

### 4. Multi-GPU (`TP=2` / `PP=2`) & Multi-Worker Prefix-Affinity Cluster (`seppia-router`)

```bash
# Single-instance 2-GPU Tensor Parallelism (TP=2) or Pipeline Parallelism (PP=2) over PCIe P2P:
./build/sm80/seppia serve ./Qwen4-35B-A3B-Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --devices 0,1 --parallel tp --drafter dflash2 --drafter-path ./Qwen4-35B-A3B/DFlash2 \
  --quant kv=seal42 --ctx 1048576 --port 18090

# Multi-worker cluster aggregation via zero-dependency Go prefix-affinity router:
cd tools/seppia-router && go build -o seppia-router .
./seppia-router -listen 0.0.0.0:8099 \
  -backends http://127.0.0.1:18090,http://127.0.0.1:18091,http://127.0.0.1:18092
```

Open `http://127.0.0.1:8003` (or `:8099`) for the embedded Web UI, or point OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) SDKs directly at the server.

### 5. Run `Inkling-2-Mini` (`NVFP4 + MXFP8` Looped MoE + Vision)

```bash
hf download thinkingmachines/Inkling-2-Mini --local-dir ./Inkling-2-Mini

./build/sm89/seppia serve ./Inkling-2-Mini \
  --drafter hybrid --quant kv=seal2,dense=int8,vision=int8 --ctx 1048576 --port 8003
```

---

## CLI Flags & Environment Reference

All runtime environment reads are centralized once at startup in [`src/engine/host/options.cpp`](src/engine/host/options.cpp) and [`src/cli/args.cpp`](src/cli/args.cpp) (`0` hot-path `getenv()` calls). Run `seppia serve --help` or `seppia bench --help` for full subcommand usage.

| CLI Flag | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--ctx N\|auto[:CAP]` | `SEPPIA_CTX` | `auto` (`512000`) | Maximum context tokens per slot (e.g., `1048576` for `1M`, `2097152` for `2M`, or `auto:1048576`) |
| `--quant kv=FMT[,dense=FMT,...]` | `SEPPIA_KV` / `SEPPIA_DENSE` | profile `auto` | KV cache & weight formats: `kv={bf16,fp8,int8,k8v4,tq4,tq3,seal4,seal42,seal3,seal2}`, `dense={bf16,fp8,int8,int4}`, `vision={bf16,int8}` |
| `--max-batch N` | `SEPPIA_MAX_BATCH` | `1` | Dynamic continuous batching concurrency slots `[1..8]` (`{1,2,4,8}` CUDA Graph buckets; `1` = zero-overhead single-stream path) |
| `--prefill-slice N` | `SEPPIA_PREFILL_SLICE` | `4096` | Prompt tokens per slice-reentrant prefill step (`>= 256`; interleaves short-request `TTFT` with active decode rounds) |
| `--prefill-chunk N` | `SEPPIA_PREFILL_CHUNK` | profile `auto` | Internal FlashAttention / GEMM tile chunk size (`2048` default) |
| `--drafter KIND` | `SEPPIA_DRAFTER` | profile `auto` | Speculative drafter: `none`, `dflash2`, `mtp`, `dspark`, `suffix`, or `hybrid` |
| `--drafter-path PATH` | `SEPPIA_DRAFTER_PATH` | — | Path to external `DFlash2` / `DSpark` drafter checkpoint |
| `--draft-tokens N` | `SEPPIA_DRAFT_TOKENS` | `7` | Maximum speculative draft tokens per verify round `[1..16]` (`m_stride = N + 1 <= 8` in `8`-wide verify graphs) |
| `--embed-host` / `--no-embed-host` | `SEPPIA_EMBED_HOST` | model `auto` | Stream BF16 token embedding table from pinned host RAM (`0.00 GiB` VRAM; Qwen4 `20.5B` PLE shard always `mmap`-streams at `0.00 GiB` VRAM) |
| `--ple-path PATH` | `SEPPIA_PLE_PATH` | sibling shard 2 | Optional explicit path to Qwen4 shard-2 `20.5B` PLE n-gram GGUF |
| `--kv-host-budget SIZE\|auto\|off` | `SEPPIA_KV_HOST_BUDGET` | `auto` | Tier-2 pinned DDR4 host-RAM KV parking & write-back coalescing pool (e.g., `16G`, `auto`, `off`) |
| `--kv-disk-dir DIR` | `SEPPIA_KV_DISK_DIR` | disabled | Tier-3 Direct-I/O (`O_DIRECT` / `FILE_FLAG_NO_BUFFERING`) NVMe SSD KV snapshot directory |
| `--kv-disk-budget SIZE` | `SEPPIA_KV_DISK_BUDGET` | unbounded | Maximum NVMe disk KV pool capacity before LRU eviction (e.g., `80G`) |
| `--min-park-tokens N` | `SEPPIA_MIN_PARK_TOKENS` | `4096` | Minimum sequence length eligible for host/NVMe KV parking |
| `--min-park-delta-tokens N` | `SEPPIA_MIN_PARK_DELTA_TOKENS` | `4096` | Minimum newly appended tokens required before superseding an existing NVMe `.kv` prefix snapshot (SSD endurance guard) |
| `--device N` | `SEPPIA_DEVICE` | `0` | Single-GPU CUDA device index |
| `--devices LIST` | `SEPPIA_DEVICES` | — | Comma-separated multi-GPU device indices (e.g., `0,1`; requires `--parallel`) |
| `--parallel none\|pp\|tp` | `SEPPIA_PARALLEL` | `none` | Multi-GPU execution strategy: `pp` (`PP=2` 2-stage pipeline over P2P) or `tp` (`TP=2` tensor parallelism with `AllReduce2`) |
| `--append-system-file PATH` | `SEPPIA_APPEND_SYSTEM_FILE` | — | Append a UTF-8 system prompt file to incoming HTTP requests (bypassable per request via `X-Seppia-No-System-Patch: 1`) |
| `--max-queue N` | — | `4` | Waiting HTTP requests permitted behind `max_batch` active GPU slots |

---

## Benchmarks Overview

Complete hardware testbed configurations, exact CLI reproduction commands, `Batch = 1..8 × Concurrency = 1..8` continuous-batching & SRPF/fork/SSD endurance receipts, `1K → 1M` `O_DIRECT` NVMe cold-tier stress logs, `SealKV` KL-divergence tables, and the `16,884`-kernel SASS register audit are maintained in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

### 1. Single `64 GB NVIDIA CMP 170HX` (`GA100 SM80`, 74 SMs) × `Qwen4-35B-A3B-Q8_0` (`1K → 1M`)

Measured cold (`reused = 0`, `kv=seal42`, `DFlash2`, `--ctx 1048576`, `CUDA Graph = ON`, flat **`41,860 MiB` / `40.88 GiB`** peak VRAM out of `64 GiB`). Values show **`1728 MHz HBM2e` (High-Clock VBIOS) / `1458 MHz HBM2e` (Standard VBIOS)**:

| Context Tier | Code Decode (`tok/s`) | Code Cold Prefill (`tok/s`) | Reasoning Decode (`tok/s`) | JSON/Doc Decode (`tok/s`) | JSON/Doc Cold Prefill (`tok/s`) | Prose Decode (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1K`** (`~1,030`) | `388.4 / 356.7` | `6,860.0 / 5,959.5` | `300.9 / 327.3` | `388.4 / 335.1` | `7,518.2 / 6,535.0` | `128.4 / 118.4` |
| **`4K`** (`~4,108`) | `419.1 / 370.3` | `8,416.0 / 7,828.6` | `319.9 / 292.6` | `408.4 / 416.4` | `8,446.5 / 7,864.0` | `139.2 / 121.2` |
| **`16K`** (`~16,390`) | **`430.5 / 353.8`** | `8,674.1 / 8,055.5` | `232.6 / 215.6` | `340.5 / 208.2` | **`8,783.9 / 8,167.0`** | `135.0 / 114.1` |
| **`64K`** (`~65,550`) | `372.4 / 332.5` | `8,424.4 / 7,892.7` | `263.5 / 237.8` | `256.6 / 187.9` | `8,561.1 / 7,947.0` | `135.7 / 126.4` |
| **`128K`** (`~130,600`) | `373.5 / 351.8` | `8,347.2 / 7,762.1` | `285.4 / 291.9` | `217.1 / 211.3` | `8,358.6 / 7,752.4` | `112.1 / 106.3` |
| **`256K`** (`~262,200`) | `388.4 / 325.6` | `7,693.1 / 7,134.4` | `319.9 / 252.0` | `184.3 / 167.1` | `7,650.6 / 7,097.6` | `116.4 / 108.2` |
| **`512K`** (`~530,000`) | `386.0 / 300.2` | `6,623.3 / 6,141.2` | `291.3 / 253.5` | `269.6 / 234.8` | `6,601.5 / 6,117.3` | `125.7 / 104.1` |
| **`1M`** (`1,042,969–1,043,726`) | **`333.3 / 331.6`** | **`5,185.0 / 4,800.8`** | **`295.4 / 186.2`** | **`258.7 / 203.8`** | **`5,213.0 / 4,826.6`** | `112.5 / 96.8` |

### 2. Dynamic Continuous Batching (`--max-batch 1..8`), HBM2e Fork, SRPF & SSD Endurance (`CMP 170HX 64GB`, `Qwen4-35B-A3B-Q8_0 + DFlash2 + seal42`)

| Capability / Real-Hardware Gate (`--ctx 65536`, `decode_graph=ON spec_graph=ON`, `0` warns) | Baseline (`--max-batch 1`) | Dynamic Batch (`--max-batch 2..8`) | Measured Gain / Receipt |
| :--- | :--- | :--- | :--- |
| **8-Slot VRAM Footprint (`8 × 64K = 512K` total ctx)** | `37,086 MiB` (`1 × 64K`) | **`40,682 MiB`** (`24,140 MiB` free HBM2e) | **`+3.51 GiB` total** (`~514 MiB` per extra `64K` slot) |
| **Single-Stream Fast Path (`C = 1`)** | `192.7 tok/s` (`373 ms` TTFT) | **`240.7 – 247.2 tok/s`** (`172 ms` TTFT) | **`0.0%` regression** (`b_bucket = 1` fast path) |
| **4-Agent Concurrent Burst (`C = 4`, cold unique prompts)** | `137.9 tok/s` wall · `1,787 ms` TTFT | **`238.7 tok/s` wall (`254.7` dec) · `445 ms` TTFT** | **`4.02×` faster `TTFT`**, `+73.1%` wall throughput |
| **8-Agent Concurrent Burst (`C = 8`, cold unique prompts)** | `167.1` *(131.7 cold)* `tok/s` · `2,893–3,841 ms` TTFT | **`234.5 tok/s` wall (`240.4` dec) · `876 ms` TTFT** | **`3.30×–4.38×` faster `TTFT`**, `+40.3% / +78.1%` throughput |
| **4-Way Shared-Prefix HBM2e Fork (`22,748` tok `clone_slot_checkpoint`)** | `2,818.0 ms` single cold TTFT | **`40 ms` first-branch / `190.9 ms` avg TTFT · `230.7 tok/s`** | **`14.76×` faster** vs 1× cold (**`59.0×`** vs 4× cold) |
| **SRPF Long-Prefill Preemption (`55,665`-tok bg + `1,002`-tok fg)** | `7,028.6 ms` fg TTFT (HoL blocked) | **`432.6 ms` fg TTFT** (`--prefill-slice 2048`) | **`16.25×` faster interactive `TTFT`** (`9.39×` @ `27.9K`) |
| **5-Point NVMe SSD Endurance (`/v1/stats` `parking.disk`)** | Unthrottled `.kv` rewrites | **`0 B/tok` decode I/O · `+0 B` on `< 4K` Δ · `mtime_ns` static** | **`100%` guarded** (`L2` coalescing + `O_DIRECT` `110 MiB` spill verified) |

### 3. KV Cache Precision: `seal42` vs. Lossless `BF16`

**Bottom-line takeaway**: `seal42` (`4-bit K / 2-bit V` `L = 10` tail-biting Viterbi CPTC) shrinks `Qwen4-35B-A3B`'s `1M`-token KV cache by **`4.69×` (`20.00 GiB → 4.27 GiB` incl. `7.50 MiB` BF16 sink/ring, saving `-15.73 GiB` / `-78.65%`; `20.31 GiB → 4.58 GiB` / `-77.45%` incl. `0.31 GiB` FP8 QSA index; `20.37 GiB → 4.64 GiB` / `-77.22%` across full sequence state incl. `62.81 MiB` FP32 GDN)** while holding end-to-end logit divergence within **`0.024%–0.35%`**, achieving **`100.00%` greedy Top-1 match**, and passing **`100.00%` (`32 / 32`) exact high-entropy multi-needle recall**:

| Metric | `seal42` (`4-bit K / 2-bit V` CPTC) | Lossless `bf16` (`16-bit K / 16-bit V`) | Precision Delta / Memory Gain |
| :--- | :---: | :---: | :--- |
| **1M-Token KV Footprint** *(+ `0.31 GiB` FP8 QSA)* | **`4.27 GiB`** *(`4.58 GiB`; `4.26 GiB` sealed pool)* | `20.00 GiB` *(`20.31 GiB`)* | **`4.69×` smaller KV (`-15.73 GiB` / `-78.65%`; `-77.45%` incl. QSA)** |
| **Greedy Token Match (`4K` Top-1 Fidelity)** | **`100.00%`** | `100.00%` | **`0.00%` gap** *(exceeds scalar 6-bit `k8v4` at `94.12%`)* |
| **Output Logit Cosine Similarity** | **`0.999761`** | `1.000000` | **`0.024%` delta** *(single-layer attention cosine `> 0.9999`)* |
| **Distribution Shift (Mean KL Divergence)** | **`0.003492` nats** | `0.000000` | **`< 0.01` lossless perceptual zone** *(~`0.35%` prob shift; `0` spec violations)* |
| **Long-Context Exact Needle Recall (`32K–128K`, 32 High-Entropy Probes)** | **`32 / 32` (`100.00%`)** | `100.00%` | **`0%` recall drop** *(16-char hex, IPv6:port, 9-dec float, CJK ID, state override & math via pure `reuse=extend` KV, thinking OFF)* |
| **Speculative Acceptance Across `4K → 1M` (`DFlash2`)** | **`1.58 → 2.08` bonus tok/rnd** | Baseline manifold | **Zero long-context drift** across `1,043,726` tokens |

<sub>*Logit-level CPTC `L = 10` oracle rows (`4K` Top-1, Cosine, Mean KL, `0` speculative verify violations) are measured via `seppia validate` against unquantized `BF16` ([docs/sealkv.md](docs/sealkv.md)); `1M` footprint, `32/32` high-entropy needle recall, and `4K → 1M` `DFlash2` acceptance are measured on `Qwen4-35B-A3B`.*</sub>

- **Why `Qwen4-35B-A3B + seal42` stays virtually lossless**: **`30 / 40` (`75%`) Gated DeltaNet (`GDN`) layers** remain in uncompressed `FP32` (`62.81 MiB` fixed); every full-attention head keeps an uncompressed **`128`-token `BF16` prefix sink + `240`-token effective `BF16` recent ring** (`7.50 MiB`); `1M`-token coarse retrieval runs on an independent **`FP8` `QSA` indexer (`0.31 GiB`)**; and only the `10` interior QSA layers seal `4-bit K / 2-bit V` residuals after `128`-dim Walsh-Hadamard outlier rotation and `16`-token `FP32` block-mean subtraction.
- **When to use `--quant kv=seal4`**: For verbatim copying of huge incompressible random Base64 or ciphertext blobs, pass `--quant kv=seal4` (`4-bit K / 4-bit V`, `5.52 GiB` KV [`5.51 GiB` sealed pool] / **`5.83 GiB` incl. `0.31 GiB` FP8 QSA** at `1M` tokens, reducing `Mean KL` `3.3×` further to **`0.001062` nats**).

### 4. Consumer `24 GB RTX 4090 / RTX 3090` × `Qwen4-35B-A3B` (`UD-IQ4_XS`, `--embed-host`, `llm-serving-bench v3.3`)

| GPU (`24 GiB`) | Mode (`--drafter`) | KV Format | Peak VRAM | `mt_bench` | `translation` | `code` (HumanEval) | `math_reasoning` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **RTX 4090** (`sm_89`) | Plain (`none`) | `seal2` | `19.5 GiB` | — | — | `222.4 tok/s` | — |
| **RTX 4090** (`sm_89`) | Hybrid MTP (`hybrid`) | `seal2` | `20.8 GiB` | — | — | `556.8 tok/s` (`3.88`) | — |
| **RTX 4090** (`sm_89`) | `DFlash2` (`dflash2`) | `seal2` (1M-ready) | `21.3 GiB` | `296.3 tok/s` (`2.63`) | **`478.2 tok/s`** (`4.30`) | `672.6 tok/s` (`6.11`) | **`704.1 tok/s`** (`6.29`) |
| **RTX 4090** (`sm_89`) | `DFlash2` (`dflash2`) | `bf16` (16-bit) | `21.9 GiB` | **`309.3 tok/s`** (`2.75`) | `459.1 tok/s` (`4.11`) | **`700.3 tok/s`** (`6.32`) | `690.7 tok/s` (`6.17`) |
| **RTX 3090** (`sm_86`) | `DFlash2` (`dflash2`) | `seal2` (1M-ready) | `21.2 GiB` | `190.5 tok/s` (`2.68`) | **`298.0 tok/s`** (`4.30`) | `402.9 tok/s` (`5.91`) | `416.0 tok/s` (`6.03`) |
| **RTX 3090** (`sm_86`) | `DFlash2` (`dflash2`) | `bf16` (16-bit) | `21.5 GiB` | **`191.4 tok/s`** (`2.71`) | `277.5 tok/s` (`4.00`) | **`416.2 tok/s`** (`5.98`) | **`430.6 tok/s`** (`6.25`) |

---

## Documentation Map

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — End-to-end 6-layer architecture, `SM80` 64 GB kernels, `Batch = 1..8` weight-stationary execution, `2 ms` HBM2e fork, SRPF, 3-tier Direct-I/O KV, `PP=2`/`TP=2`, and TITO `DriftMap`.
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** — Full hardware benchmark dossier (`[Real-Hardware Measurements]` vs `[Static / Unit / Kernel Gate Audits]`), `SM80` `1K→1M` 4-domain matrix, `Batch = 1..8 × C = 1..8` dynamic continuous batching / SRPF / HBM2e fork / SSD endurance tables, `O_DIRECT` NVMe cold-tier stress baseline, `RTX 4090/3090` suites, and `16,884`-kernel SASS zero-spill register audit.
- **[DESIGN.md](DESIGN.md)** & **[docs/MODULES.md](docs/MODULES.md)** — Core subsystem invariants, memory arenas, and module dependency DAG.
- **[tools/seppia-router/README.md](tools/seppia-router/README.md)** — Zero-dependency Go prefix-affinity multi-GPU HTTP/SSE cluster router.
- **[docs/sealkv.md](docs/sealkv.md)** & **[docs/ceilings.md](docs/ceilings.md)** — `SealKV` CPTC `L=10` Viterbi trellis algorithm and first-principles GDDR6X / L2 / Tensor Core roofline analysis.
- **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** & **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)** — `[seppia:perf]` runtime telemetry contract, `perf_lint.py --strict` rules, Nsight Systems profiling, and C++20/CUDA style guide.

---

## References & Credits

- **Models & Speculative Drafters**: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF) · [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [DFlash & DFlash2 (arXiv:2602.06036)](https://arxiv.org/abs/2602.06036) · [DSpark (arXiv:2607.05147)](https://arxiv.org/abs/2607.05147) · [SuffixDecoding (arXiv:2411.04975)](https://arxiv.org/abs/2411.04975).
- **Attention, KV Compression & Tiering**: [SealKV (arXiv:2612.02036)](https://arxiv.org/abs/2612.02036) · [TurboQuant (arXiv:2504.19874)](https://arxiv.org/abs/2504.19874) · [MiniMax MFlashKV / MSA](https://github.com/MiniMax-AI/MFlashKV) · [FlashAttention-2 (arXiv:2307.08691)](https://arxiv.org/abs/2307.08691) · [Gated DeltaNet (arXiv:2412.06464)](https://arxiv.org/abs/2412.06464) · [Hyper-Connections (arXiv:2409.19606)](https://arxiv.org/abs/2409.19606) · [Native Sparse Attention (arXiv:2502.11089)](https://arxiv.org/abs/2502.11089).
- **Upstream Foundation & Systems Inspiration**: Upstream [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia) & [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) · [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) · [`sgl-project/sglang`](https://github.com/sgl-project/sglang) · [`vllm-project/vllm`](https://github.com/vllm-project/vllm) · [`flashinfer-ai/flashinfer`](https://github.com/flashinfer-ai/flashinfer) · [`NVIDIA/cutlass`](https://github.com/NVIDIA/cutlass) · [`Francesco/llm-serving-bench`](https://huggingface.co/datasets/Francesco/llm-serving-bench).

---

## Dual-License & Provenance

This repository maintains an unambiguous two-category provenance boundary (see **[NOTICE.md](NOTICE.md)** for the complete component matrix):

- **Upstream Base & Modified / Derivative C++20/CUDA Engine, Kernels & Tests ([LICENSE](LICENSE))**: All C++20/CUDA engine, kernel, model, tier, CLI, web, and C++/CUDA test sources under `include/`, `src/`, `tests/`, and `web/` — including `src/engine/cuda/slot_pool.{h,cpp}`, `src/models/qwen4/qwen4_batch.cpp`, `tests/l1/model_batch_parity.cpp`, `SM80` 64 GB multi-GPU `PP=2`/`TP=2`, Dynamic Continuous Batching (`1..8`), and `MFlashKV`/`SealKV` Direct-I/O NVMe write-endurance extensions — are modifications or derivative works of upstream [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia) (`Copyright © 2026 ScrapeGraphAI Inc. (d/b/a Sfumato AI)`). They are governed as a combined work by the **Business Source License 1.1 (BSL-1.1)** in [LICENSE](LICENSE) (permitting free production use for individuals, academic/non-profit research, and commercial entities with `< USD $1,000,000` Total Finances, excluding competing standalone hosted inference APIs, and **converting automatically to Apache-2.0 on `2030-12-07`**), while `leinasi2014` additionally grants a permissive **MIT ([LICENSE-MIT](LICENSE-MIT))** license over `leinasi2014`'s own separable copyrightable author contributions without overriding upstream BSL-1.1 terms.
- **Standalone Original Tools, Benchmark Dossiers, Figures & Governance ([LICENSE-MIT](LICENSE-MIT))**: `tools/seppia-router/` (100% standalone zero-dependency Go HTTP/SSE prefix-affinity router), standalone architecture & benchmark dossiers and figures (`docs/ARCHITECTURE.md`, `docs/BENCHMARKS.md`, `docs/assets/fig_cmp170hx_*`, `docs/HOUSE/FIRST_TRY_BUILDER.md`), and repository governance/CI files (`CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md`, `.github/`) are standalone original works by `leinasi2014` licensed purely under the OSI-approved **MIT License**.
- **Vendored Third-Party Libraries ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md))**: `nlohmann/json`, `cpp-httplib`, `utf8proc`, `spdlog`, `llama-jinja`, `stb_image`, and `libwebp` under permissive MIT / BSD-3-Clause / Public Domain licenses.
