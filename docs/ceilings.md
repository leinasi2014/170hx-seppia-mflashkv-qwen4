# RTX 4090 (`sm_89`) Silicon Ceilings & Inkling-2-Mini First-Principles Bounds

> **Testbed:** `RTX 4090 24GB Testbed` (NVIDIA GeForce RTX 4090 **only**)  
> **Ground-Truth Model Sources:** `/path/to/Inkling-2-Mini/{config.json,hf_quant_config.json,model-00001-of-00001.safetensors,mtp.safetensors}` + `include/seppia/{arch.h,kv.h,weights.h}` + `src/model/cuda/{state.cpp,weights.cpp}` + `src/draft/cuda/dspark.cpp`.  
> **Units:** Bandwidth is decimal **GB/s** (`10^9 B/s`, matching NVIDIA nominal `1,008 GB/s`); capacity/VRAM is binary **MiB / GiB** (`2^20 / 2^30 B`); compute is decimal **TFLOPS / TOPS** (`10^12 op/s`).

---

## 1. Hardware Telemetry (`RTX 4090 24GB Testbed`)

| Property | Measured Value | Notes |
|---|---|---|
| GPU | NVIDIA GeForce RTX 4090 (`sm_89`, 128 SMs) | AD102 consumer silicon |
| L2 Cache | `75,497,472 B` (**72.00 MiB** / 75.50 MB) | 12x larger than RTX 3090 (6 MB) |
| VRAM | `24,564 MiB` (`nvidia-smi`) / `25,252,724,736 B` (**23.518 GiB** CUDA `totalGlobalMem`) | ~481 MiB reserved by display/driver/ECC |
| Driver / CUDA Toolkit | Driver `595.99.02` · CUDA Toolkit `13.4` (`V13.4.92`, runtime `13040`, driver API `13020`) | Persistence Mode: `Disabled` |
| SM Clock (Idle / Load Med / Max / Spec Max) | `210` / **`2,805`** / `2,820` / `3,150 MHz` | Boosts +11.3% above 2,520 MHz nominal |
| Memory Clock (Idle / Load / P0 Max) | `405` / **`10,251`** / `10,501 MHz` | **P2 compute state** (`984.1 GB/s` bus cap vs `1,008.0 GB/s` P0 nominal) |
| Power Limit & Draw (Idle / Load Med / Load Max) | Limit `400.0 W` (max `600.0 W`) · `14.4 W` / `309.9 W` / `372.0 W` | `SW_POWER_CAP (0x4)` observed on sustained TC bursts |
| GPU Temperature (Idle / Load Max) | `37 °C` / `59 °C` | Zero thermal throttling |

---

## 2. Measured RTX 4090 Silicon Ceilings (3 Interleaved Repeats)

### 2.1 GDDR6X Bandwidth Floor (512 MiB – 4 GiB)

| Benchmark | Size | Median (`GB/s`) | Runs (`GB/s`) | A/A Spread (`%`) | % of Live P2 Bus (`984.1 GB/s`) |
|---|---:|---:|---|---:|---:|
| Vectorized `float4` Read-Only | 512 MiB | **959.60** | `959.36, 960.02, 959.60` | 0.07% | **97.5%** (95.2% of 1,008 P0) |
| Vectorized `float4` Write-Only | 512 MiB | **886.65** | `886.65, 887.78, 886.46` | 0.15% | 90.1% |
| Vectorized `float4` Copy (R+W) | 512 MiB | **892.12** | `891.55, 892.12, 892.19` | 0.07% | 90.7% |
| `cudaMemcpyD2D` | 256 MiB | **920.91** | `920.91, 920.59, 921.13` | 0.06% | 93.6% |
| `cudaMemcpyD2D` | 512 MiB | **918.90** | `918.59, 918.90, 919.20` | 0.07% | 93.4% |
| `cudaMemcpyD2D` | 1 GiB | **919.70** | `919.70, 918.70, 919.80` | 0.12% | 93.5% |
| `cudaMemcpyD2D` | 4 GiB | **919.56** | `919.56, 919.50, 920.27` | 0.08% | 93.4% |

- **Binding Decode Roofline Ceiling:** **`959.60 GB/s`** (read-only weight+KV streaming floor; `cudaMemcpyD2D` copy reference **`919.6 GB/s`**). All spreads `<= 0.15%` (rock-solid noise floor).

### 2.2 72 MB L2 Cache Bandwidth & Spill Cliff (`ld.global.cg.v4.f32`, L1-Bypassed)

| Working Set | Median (`GB/s`) | A/A Spread (`%`) | vs. GDDR6X Read (`959.6 GB/s`) | Regime |
|---:|---:|---:|---:|---|
| 8 MiB | **4,957.8** | 1.20% | 5.17x | L2 resident |
| 16 MiB | **4,976.9** | 1.15% | 5.19x | L2 resident |
| 32 MiB | **5,040.0** | 1.55% | **5.25x** | L2 peak plateau |
| 48 MiB | **5,013.6** | 2.13% | 5.22x | L2 resident |
| **64 MiB** | **5,036.7** | 3.05% | **5.25x** | **Last fully L2-resident size (67.1 / 75.5 MB)** |
| **96 MiB** | **2,189.8** | 3.14% | 2.28x | **2.30x SPILL CLIFF (> 72 MiB L2)** |
| 128 MiB | **1,366.4** | 0.63% | 1.42x | Partial L2 thrash |
| 256 MiB | **1,119.2** | 0.60% | 1.17x | Near-GDDR6X streaming |

- **L2 Physics Law:** Working sets `<= 64 MiB` sustain **`~5.04 TB/s` (`5.25x` GDDR6X)**; exceeding `72 MiB` triggers an immediate **2.30x bandwidth cliff** at `96 MiB` and decays toward `960 GB/s`.

### 2.3 cuBLASLt Tensor Core Throughput (Best of Top-16 Heuristics, 64 MiB Workspace)

| Shape (`M × N × K`) | Role in Inkling-2-Mini | BF16 (`FP32` acc) | INT8 (`INT32` acc) | FP8 E4M3 (`fast_accum=1`) | FP8 E4M3 (`fast_accum=0`, FP32 acc) |
|---|---|---:|---:|---:|---:|
| `4096 × 4096 × 4096` | Square ref (fits in L2) | **324.29** TFLOPS *(6.7%)* | **583.71** TOPS *(0.5%)* | **621.15** TFLOPS *(0.1%)* | **504.52** TFLOPS *(0.2%)* |
| `8192 × 8192 × 8192` | Large square (L2 spill) | **215.07** TFLOPS *(0.2%)* | **675.79** TOPS *(3.7%)* | **639.84** TFLOPS *(0.5%)* | **511.08** TFLOPS *(0.6%)* |
| `2048 × 6144 × 2304` | Prefill `wq + wgate` | **329.85** TFLOPS *(0.2%)* | **543.02** TOPS *(2.0%)* | **579.82** TFLOPS *(0.3%)* | **518.76** TFLOPS *(17.0%)* |
| `2048 × 5120 × 2304` | Prefill `qkv` (`wq+wk+wv`) | **277.99** TFLOPS *(0.3%)* | **478.32** TOPS *(1.3%)* | **580.17** TFLOPS *(1.3%)* | **441.43** TFLOPS *(6.4%)* |
| `2048 × 4608 × 2304` | Prefill `2 × H` | **214.27** TFLOPS *(0.2%)* | **436.08** TOPS *(1.2%)* | **545.37** TFLOPS *(0.6%)* | **425.23** TFLOPS *(0.5%)* |
| `2048 × 3072 × 2304` | Prefill `wo` / `wq` | **219.11** TFLOPS *(0.1%)* | **379.93** TOPS *(1.0%)* | **569.44** TFLOPS *(0.3%)* | **424.66** TFLOPS *(0.2%)* |
| `2048 × 2304 × 2304` | Prefill MoE `w13` (`2×I`) | **188.11** TFLOPS *(1.6%)* | **360.01** TOPS *(0.2%)* | **449.88** TFLOPS *(0.2%)* | **372.19** TFLOPS *(0.1%)* |

> **Key Silicon Observations:**
> 1. **FP8 (`fast_accum=1`) beats BF16 by `1.76x – 2.60x`** across real Inkling-2-Mini `M = 2048` shapes (`579.8` vs `329.9`, `569.4` vs `219.1`, `449.9` vs `188.1 TFLOPS`). `fast_accum=1` uses internal FP16 accumulation (verified exact on small values; loses precision above `2^14` on `K=8192` stress inputs), while `fast_accum=0` preserves bit-exact FP32 accumulation at `372–519 TFLOPS`.
> 2. **Algorithm pinning matters:** For `bf16 2048×6144×2304` and `4096^3`, the fastest cuBLASLt algorithm was heuristic index `#4` and `#6`, not `#0` — directly validating `PrefillGemmPath::pinned_algo`.
> 3. **400 W SW power cap (`0x4`)** accounts for the `6.7%–17.0%` run-to-run variance on the heaviest sustained GEMMs (`bf16 4096^3`, `fp8_fp32 2048×6144×2304`).

### 2.4 Kernel Launch & CUDA Graph Replay Floor (500 Empty Kernels)

| Mode | 500-Kernel Wall (`µs`) | 500-Kernel GPU (`µs`) | Per-Kernel (`µs`) | A/A Spread (`%`) | Speedup |
|---|---:|---:|---:|---:|---:|
| Eager launch loop (`500× <<<1,1>>>`) | **582.11** | **581.89** | **1.164** | 1.31% | 1.00x |
| CUDA Graph replay (`1× cudaGraphLaunch`) | **249.52** | **249.34** | **0.499** | **0.013%** | **2.33x** |

- A 48-visit Inkling-2-Mini decode step typically launches `~450–650` kernels: eager dispatch alone burns **`~520–760 µs/step`**, while a single captured CUDA Graph cuts pure launch overhead to **`~225–325 µs/step`** with `0.01%` jitter.

---

## 3. Exact First-Principles Inkling-2-Mini Byte Footprint (48 Logical Visits)

### 3.1 Physical-to-Logical Topology (Verified Against Checkpoint Headers)
- **Geometry:** `H = 2304`, `24` Q / `8` KV heads × `D = 128` (`Q = 3072`, `KV = 1024`), `d_rel = 16` (`384`), `128` MoE experts top-8 (`I = 1152`), `vocab = 201,024` (`200,058` unpadded).
- **24 physical layers -> 48 logical visits:** Prefix `[0..5]` (6 visits) + looped core `[6..17] × 3` (36 visits) + suffix `[18..23]` (6 visits).
- **Attention split:** `4` full-attention physical layers `{5, 11, 17, 23}` -> **`8` full-attention visits** (`5`, `11×3`, `17×3`, `23`); `20` local physical layers -> **`40` sliding-window visits** (`W = 1024`, BF16 ring `k_ring + v_ring = 4.00 MiB/visit` = `160.0 MiB` total).
- **Expert quant split (checkpoint ground truth):**
  - Layers **`0..19` (44 visits, including all 36 looped visits)**: **NVFP4** (`w13`: `2304×1152` U8 + `2304×144` FP8 scale; `w2`: `2304×576` U8 + `2304×72` FP8 scale = **`4,478,984 B`** / active expert = **`35.83 MB`** for top-8).
  - Layers **`20..23` (4 suffix visits)**: **MXFP8** (`w13`: `2304×2304` FP8 + `2304×72` U8 scale; `w2`: `2304×1152` FP8 + `2304×36` U8 scale = **`8,211,456 B`** / active expert = **`65.69 MB`** for top-8).
- **Concatenated `wproj` rows (`weights.cpp`):** `8,600` rows on local layers (`wq 3072 + wgate 3072 + wr 384 + wsink 24 + wk 1024 + wv 1024`) and `8,664` rows on full layers (`+ wk_dyn 32 + wv_dyn 32`). Dense `int8`/`fp8` stores `1 B/elem + 4 B/row` FP32 scale.

### 3.2 Per-Token Active Bytes Breakdown (`w = 1`, Top-8 Experts, 48 Visits)

| Tensor Group | Scope Across 48 Visits | `bf16` Dense (`MB`) | `int8` / `fp8` Dense (`MB`) | Share (`int8` @ 4K) |
|---|---|---:|---:|---:|
| **`wproj`** (`wq,wgate,wr,wsink,wk,wv[,dyn]`) | 40×`[8600,2304]` + 8×`[8664,2304]` | 1,904.54 | **953.92** | 23.7% |
| **`wo`** (`wo_ud`) | 48×`[2304,3072]` | 679.48 | **340.18** | 8.5% |
| **Experts `w13 + w2` (top-8)** | 44×NVFP4 (`1,576.60`) + 4×MXFP8 (`262.77`) | 1,839.37 | **1,839.37** | **45.7%** |
| **`unembed`** (LM head) | `[201024, 2304]` | 926.32 | **463.96** | 11.5% |
| **Norms / controllers / router / sconv / rel** | 48×router/norms/sconv + 36×4-ctrl (`169.87 MB`) | 204.52 | **204.52** | 5.1% |
| **Total Active Weights** | **All 48 visits + head** | **5,554.23** | **3,801.96** | **94.6%** |
| **Sliding-Window KV** (`W = 1024`, BF16) | 40 visits × `4.194 MB` | 167.77 | **167.77** | 4.2% |
| **Full-Attention KV (4K / 32K / 230K / 500K)** | 8 visits (`fp8`: 16.00 KiB/tok; `k8v4`: 12.125 KiB/tok) | `67.1 / 536.9 / 3,768.3 / 8,192.0` | `50.9 / 406.9 / 2,855.7 / 6,208.0` | `1.3% -> 61.0%` |
| **Total Active Bytes @ 4K ctx** | Weights + Sliding KV + Full KV | **5,789.11** | **4,020.59** | **100.0%** |

### 3.3 Physics of 72 MB L2 Residency for Looped `[6, 18)` Layers + Sliding KV
- **Can the 12 looped layers `[6, 18)` fit in the 72 MiB (75.5 MB) L2 across passes 1->2->3?** **NO.**
  - One pass of `[6, 18)` dense `wproj + wo` alone is **`323.5 MB`** in `int8`/`fp8` (`646.0 MB` in `bf16`) — **`4.3x` larger than L2**.
  - Including top-8 active experts per pass, one pass of `[6, 18)` is **`753.5 MB`** (`10.0x` L2) in `int8`/`fp8`! Under normal LRU streaming, **zero** looped weights survive the 12-layer wrap distance.
  - All 40 sliding-window KV rings are **independent** (`40 × 4.00 MiB = 160 MiB = 2.2x` L2), so they also spill across the full 48-visit step (though each single `4.00 MiB` ring fits comfortably in L2 during its own visit).
- **What CAN reside in the 72 MB L2?**
  - **Realistic L2 Pinning (`64 MiB` cap before the measured 96 MiB cliff):** Using `L2HintMode::evict_first` on streaming tensors (experts, unembed, full KV) allows pinning up to **`64 MiB`** of hot `[6, 18)` dense weights (e.g., ~9 layers of `wo`) across passes 2 and 3, avoiding `2 × 64 MiB = 128 MiB` (`134.2 MB`) of GDDR6X reads and serving them at `5,037 GB/s` L2 (`-0.113 ms/tok`, `+2.8%` at 4K).
  - **DSpark Markov Head (`16.38 MB`):** Fits **100% resident in L2** across all `gamma = 7` sequential draft steps (`5.04 TB/s` vs `960 GB/s`).
  - **Intra-visit Speculative Reuse (`w = 2..8`):** Dense weights (`wproj`, `wo`, `unembed`) and shared experts are read once from GDDR6X and broadcast across all `w` tokens via L2/SMEM.

---

## 4. Bare-Metal Decode Ceilings (`w = 1`, Drafter OFF)

Evaluated at measured GDDR6X read ceiling (**`959.60 GB/s`**), `cudaMemcpyD2D` ceiling (**`918.90 GB/s`**), realistic **64 MiB L2 Pin** (`5,037 GB/s` on `128 MiB` reused), and an **Ideal Infinite-L2 Reference** (upper-bound sensitivity if all `[6,18)` dense weights were read once + sliding KV in L2).

| Config | Context | Full KV (`MB`) | Total Bytes (`MB`) | Pure GDDR6X (`959.6 GB/s`) | D2D Ref (`918.9 GB/s`) | 64 MiB L2-Pin | Ideal L2 Ref *(unphysical)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`bf16 + fp8`** | 4K | 67.1 | 5,789.1 | **165.8 tok/s** (`6.03 ms`) | 158.7 tok/s | 168.9 tok/s (`5.92 ms`) | 208.3 tok/s |
| | 32K | 536.9 | 6,258.9 | **153.3 tok/s** (`6.52 ms`) | 146.8 tok/s | 156.0 tok/s (`6.41 ms`) | 189.0 tok/s |
| | 230K | 3,768.3 | 9,490.3 | **101.1 tok/s** (`9.89 ms`) | 96.8 tok/s | 102.3 tok/s (`9.78 ms`) | 115.5 tok/s |
| | 500K | 8,192.0 | 13,914.0 | **69.0 tok/s** (`14.50 ms`) | 66.0 tok/s | 69.5 tok/s (`14.39 ms`) | 75.4 tok/s |
| **`int8 + k8v4`** | 4K | 50.9 | 4,020.6 | **238.7 tok/s** (`4.19 ms`) | 228.5 tok/s | 245.3 tok/s (`4.08 ms`) | 285.5 tok/s |
| *(4090 default)* | 32K | 406.9 | 4,376.6 | **219.3 tok/s** (`4.56 ms`) | 210.0 tok/s | 224.8 tok/s (`4.45 ms`) | 258.2 tok/s |
| | 230K | 2,855.7 | 6,825.4 | **140.6 tok/s** (`7.11 ms`) | 134.6 tok/s | 142.9 tok/s (`7.00 ms`) | 155.6 tok/s |
| | 500K | 6,208.0 | 10,177.7 | **94.3 tok/s** (`10.61 ms`) | 90.3 tok/s | 95.3 tok/s (`10.49 ms`) | 100.8 tok/s |
| **`fp8 + k8v4`** | 4K | 50.9 | 4,020.6 | **238.7 tok/s** (`4.19 ms`) | 228.5 tok/s | 245.3 tok/s (`4.08 ms`) | 285.5 tok/s |
| *(same byte floor)* | 32K | 406.9 | 4,376.6 | **219.3 tok/s** (`4.56 ms`) | 210.0 tok/s | 224.8 tok/s (`4.45 ms`) | 258.2 tok/s |
| | 230K | 2,855.7 | 6,825.4 | **140.6 tok/s** (`7.11 ms`) | 134.6 tok/s | 142.9 tok/s (`7.00 ms`) | 155.6 tok/s |
| | 500K | 6,208.0 | 10,177.7 | **94.3 tok/s** (`10.61 ms`) | 90.3 tok/s | 95.3 tok/s (`10.49 ms`) | 100.8 tok/s |

> **Hard Conclusion:** Bare-metal `w = 1` decode is physically walled at **`238.7 tok/s`** (`int8/fp8 + k8v4`, 4K ctx). Reaching **`500 tok/s`** is strictly impossible without speculative decoding (amortizing dense/KV reads across multiple tokens per round).

---

## 5. Speculative Decode Ceilings (`w = 2, 4, 8`, DSpark ON) & The Exact Physics Path to `500 tok/s`

### 5.1 DSpark Drafter Cost per Round (`dspark.cpp`)
DSpark runs its 3 FP8 transformer layers **once** per round for a parallel block of `8` positions (`248.06 MB`), projects committed KV via `wkv_all` (`14.18 MB`), and executes its lightweight Markov head (`rnn_proj` `7.86 MB` + `32K`-shortlist INT8 `fold_w` `8.52 MB` = **`16.38 MB`**, which fits **100% in 72 MB L2** across all `gamma = 7` steps):
- **DSpark Weights / Round:** **`278.63 MB`** (`0.290 ms` @ 959.6 GB/s).
- **DSpark KV / Round** (2 local `W=1024` + 1 full `min(ctx, 65536)` in BF16): `25.2 MB` (4K) / `142.6 MB` (32K) / `276.8 MB` (`>= 64K`).
- **Total DSpark Traffic / Round:** **`303.8 MB`** (`0.317 ms` @ 4K) / **`421.2 MB`** (`0.439 ms` @ 32K) / **`555.5 MB`** (`0.579 ms` @ 230K).

### 5.2 The MoE Multiplicative Trap at Verify Width `w` (`int8 + k8v4`)
Dense weights (`1,962.6 MB`) and KV (`218.6 MB` @ 4K) are read **once** per verify round (`w`-way amortized), **but each unique MoE expert activated across the `w` tokens costs `229.92 MB` across all 48 visits (`0.240 ms` @ 100% BW)**:
- Under **independent uniform routing**, `E_unique(w) = 128 × (1 - (120/128)^w)`: `8.00` (`w=1`), `15.50` (`w=2`), `29.12` (`w=4`), **`51.62`** (`w=8`).
- Under **correlated real-text/code routing** (~28% extra token-to-token expert overlap): `~13.4` (`w=2`), `~23.2` (`w=4`), **`~39.4`** (`w=8`).

| Context | Verify Width `w` | Routing Model (`E_unique`) | Target Verify (`MB`) | + DSpark (`MB`) | Round Floor (`ms`) | `E[a] = 3.5` | `E[a] = 4.2` | `E[a] = 5.0` | `E[a] = 6.0` |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **4K** | `w = 2` | Indep (`15.5`) / Corr (`13.4`) | 5,745 / 5,262 | 303.8 | **6.30 / 5.80** | *(max a=2)* | — | — | — |
| | `w = 4` | Indep (`29.1`) / Corr (`23.2`) | 8,877 / 7,517 | 303.8 | **9.57 / 8.15** | 365.8 / 429.4 | *(max a=4: 418 / 491)* | — | — |
| | **`w = 8`** | **Indep (`51.6`)** | 14,050 | 303.8 | **14.96** *(L2: 14.84)* | 234.0 | 280.8 | 334.3 | **401.1** *(404.2)* |
| | **`w = 8`** | **Corr (`39.4`)** | 11,242 | 303.8 | **12.03** *(L2: 11.92)* | 290.9 | 349.1 | 415.6 | **498.7** *(**503.4**)* |
| **32K** | `w = 4` | Indep (`29.1`) / Corr (`23.2`) | 9,233 / 7,873 | 421.2 | **10.06 / 8.64** | 347.9 / 405.1 | *(max a=4: 398 / 463)* | — | — |
| | **`w = 8`** | **Indep (`51.6`)** | 14,406 | 421.2 | **15.45** *(L2: 15.34)* | 226.5 | 271.8 | 323.6 | **388.3** |
| | **`w = 8`** | **Corr (`39.4`)** | 11,598 | 421.2 | **12.52** *(L2: 12.41)* | 279.4 | 335.3 | 399.2 | **479.1** *(483.4)* |
| **230K** | **`w = 8`** | **Indep (`51.6`)** | 16,855 | 555.5 | **18.14** *(L2: 18.03)* | 192.9 | 231.5 | 275.6 | **330.7** |
| | **`w = 8`** | **Corr (`39.4`)** | 14,046 | 555.5 | **15.22** *(L2: 15.10)* | 230.0 | 276.0 | 328.6 | **394.3** |

### 5.3 Exact Physics Contour for **`500 tok/s`** (`2.00 ms/tok` at 4K ctx)
`tok/s = E[a] / T_round >= 500  <=>  T_round <= 2.00 * E[a] ms  <=>  Bytes_round <= 1,919.2 * E[a] MB (at 100% GDDR6X)`

| Target `E[a]` (`tok/round`) | Max `T_round` for `500 tok/s` | Max Bytes @ 100% BW (`959.6 GB/s`) | Max `E_unique` (`int8` dense, 100% / 85% BW) | Max `E_unique` (`int4` dense, 100% / 85% BW) | Feasibility Verdict |
|---:|---:|---:|---:|---:|---|
| **3.5** | `<= 7.00 ms` | `<= 6,717 MB` | `18.4` / `14.0` | `22.1` / `17.7` | **Infeasible** for `w>=4` (needs `<18` unique experts) |
| **4.2** | `<= 8.40 ms` | `<= 8,061 MB` | `24.3` / `19.0` | `28.0` / `22.7` | **Borderline** only with `w=5..6` + INT4 dense + strong overlap |
| **5.0** | `<= 10.00 ms` | `<= 9,596 MB` | `30.9` / `24.7` | `34.6` / `28.4` | **Achievable** with `w=6..8` + INT4 dense/pruned head + `E_unique <= 28` |
| **6.0** | `<= 12.00 ms` | `<= 11,515 MB` | **`39.3`** / `31.8` | **`43.0`** / **`35.5`** | **Primary Target Window (`w=8`, correlated routing + INT4/pruned head)** |
| **6.5** | `<= 13.00 ms` | `<= 12,475 MB` | **`43.4`** / **`35.3`** | **`47.2`** / **`39.0`** | **Comfortable** even at 85% effective BW |
| **7.0** | `<= 14.00 ms` | `<= 13,434 MB` | **`47.6`** / **`38.9`** | **`51.3`** / **`42.6`** | **Clears 500 tok/s even near independent routing** |

**The Four Physical Levers Required to Hit `500 tok/s` on RTX 4090:**
1. **High acceptance (`E[a] >= 5.5–6.0`) + confidence-gated verify width (`w`)**: Never pay `w = 8` MoE reads (`+2.9 ms`) on low-confidence tails when `w = 5..6` suffices.
2. **Exact single-read deduplicated MoE verify kernels at `>= 85%` GDDR6X BW**: Every unique expert in the verify batch must be loaded **once** from GDDR6X and reused across all tokens routed to it; the 4 MXFP8 layers `[20..23]` alone cost `32.85 MB/unique-expert` (`14.3%` of all MoE traffic).
3. **Cut non-expert round bytes (`2,485 MB -> ~1,300 MB`, saving `~1.2 ms/round`)**: INT4 dense (`-853 MB`), shortlisted/pruned verify `unembed` (`-380 MB`), compact DSpark, and `64 MiB` L2 pinning (`-128 MiB` HBM).
4. **Full CUDA Graph capture (verify + DSpark)**: Keep launch floor at `~0.25–0.35 ms/round` instead of `>1 ms` eager dispatch.

---

## 6. Prefill Ceilings (`4K / 32K / 128K / 230K`, Chunk = 2048)

### 6.1 Exact FLOPs per Token Across 48 Visits
- **Linear GEMMs (fixed per token):** `wproj` (`1.905G`) + `wo` (`0.679G`) + MoE top-8 `w13+w2` (`6.115G`) + router (`0.028G`) + 36 looped controllers (`0.170G`) = **`8.898 GFLOPs/tok`**.
- **Causal Attention:**
  - `40` sliding visits (`W = 1024`): `40 × 4 × 3072 × (W - W^2/(2S))` -> `0.44G` (`4K`) to `0.50G` (`>= 32K`) `GFLOPs/tok`.
  - `8` full visits (average causal length `S/2`): `8 × 2 × 3072 × S` = `49,152 × S` FLOPs/tok -> **`0.20G` (`4K`), `1.61G` (`32K`), `6.44G` (`128K`), `11.30G` (`230K`)**.

### 6.2 Theoretical Maximum Prefill Throughput (BF16 vs. FP8 TC)
Using measured RTX 4090 ceilings: **BF16 peak `329.9 TFLOPS`** (real-shape weighted **`242.4 TFLOPS`**), **FP8 `fast_accum=1` peak `639.8 TFLOPS`** (real-shape weighted **`513.3 TFLOPS`**). Because FlashAttention runs in BF16 TC (`329.9 TFLOPS`), the **FP8-Hybrid** column applies FP8 TC to linear GEMMs and BF16 TC to attention (the honest physical ceiling!).

| Prompt Length `S` | Linear (`GFLOP/tok`) | Sliding + Full Attn (`GFLOP/tok`) | Total (`GFLOP/tok`) | BF16 Peak / Real-Shape (`tok/s`) | **FP8-Hybrid Peak / Real-Shape (`tok/s`)** | FP8-All Upper Bound (`tok/s`) |
|---:|---:|---:|---:|---:|---:|---:|
| **4K** (`4,096`) | 8.90 | 0.44 + 0.20 = 0.64 | **9.54** | 34,578 / **25,407** | **63,087 / 51,868** | 67,075 |
| **32K** (`32,768`) | 8.90 | 0.50 + 1.61 = 2.11 | **11.00** | 29,977 / **22,026** | **49,284 / 42,160** | 58,149 |
| **128K** (`131,072`) | 8.90 | 0.50 + 6.44 = 6.94 | **15.84** | 20,822 / **15,300** | **28,607 / 26,052** | 40,391 |
| **230K** (`230,000`) | 8.90 | 0.50 + 11.30 = 11.80 | **20.70** | 15,931 / **11,706** | **20,120 / 18,822** | 30,903 |

> **Prefill Physics Takeaway:** At `4K–32K`, `81–93%` of FLOPs are linear GEMMs (where FP8 TC delivers a **1.9x–2.0x** ceiling jump over BF16!). By `230K`, full-attention quadratic FLOPs reach **`54.6%`** of total work (`11.30 / 20.70 GFLOP/tok`), making FlashAttention BF16 TC efficiency the dominant prefill bottleneck.

---

## 7. 24 GiB VRAM Budget & Maximum Context Capacity

Usable CUDA VRAM (`totalGlobalMem`): **`23.518 GiB`** (`24,083 MiB`; `nvidia-smi` reports `24,564 MiB`).  
Fixed non-KV footprint components (text-only `--no-vision`; enabling 23-layer ViT adds **`607.0 MiB`**):
- **Experts (all 128 across 24 physical layers):** 20×NVFP4 (`10.679 GiB`) + 4×MXFP8 (`3.916 GiB`) = **`14.594 GiB`** (fixed across all dense formats).
- **Dense `wproj + wo` (24 physical layers) + `unembed`:** `0.603 + 0.432 = 1.035 GiB` (`int8`/`fp8`) vs `1.203 + 0.863 = 2.066 GiB` (`bf16`).
- **Token `embed` table (`[201024, 2304]` BF16):** **`0.863 GiB`** (`0` VRAM when `--embed-host` is ON).
- **Misc weights (norms, router, controllers, sconv, attn_res):** `0.069 GiB`.
- **Runtime fixed state:** Sliding KV + conv state (`164.0 MiB`) + workspace & CUDA/cuBLASLt context (`~784 MiB`) + optional DSpark (`619.8 MiB` at `k_draft_ctx = 65,536` compact VRAM). `auto_fit` reserves **`512 MiB`** safety margin (`k_auto_fit_margin_bytes`).

### 7.1 Per-KV-Format Footprint & Max Context (`--no-vision`, Safe / Hard)

| Config (`Dense` / `--embed-host` / `DSpark`) | Fixed VRAM (`GiB`) | Free for Full KV (`Safe / Hard GiB`) | `bf16` (`32.00 KiB/tok`) | `fp8` (`16.00 KiB/tok`) | `int8` (`16.25 KiB/tok`) | **`k8v4` (`12.125 KiB/tok`)** | `fp4` (`9.00 KiB/tok`) | `int4` (`8.125 KiB/tok`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`int8/fp8` · Host · DSpark ON** *(4090 default)* | **17.23** | **5.79 / 6.29** | 189K / 206K | 379K / 412K | 373K / 405K | **500K / 543K** | 674K / 732K | 747K / 811K |
| **`int8/fp8` · Host · DSpark OFF** | **16.62** | **6.39 / 6.89** | 209K / 225K | 419K / 451K | 412K / 444K | **553K / 596K** | 745K / 803K | 825K / 889K |
| **`int8/fp8` · GPU · DSpark ON** | **18.09** | **4.93 / 5.43** | 161K / 177K | 322K / 355K | 317K / 350K | 426K / 469K | 573K / 632K | 635K / 700K |
| **`int8/fp8` · GPU · DSpark OFF** | **17.49** | **5.53 / 6.03** | 181K / 197K | 362K / 395K | 356K / 389K | 478K / 521K | 644K / 702K | 713K / 778K |
| **`bf16` · Host · DSpark ON** | **18.26** | **4.76 / 5.26** | 155K / 172K | 311K / 344K | 307K / 339K | 411K / 454K | 554K / 612K | 614K / 678K |
| **`bf16` · Host · DSpark OFF** | **17.66** | **5.36 / 5.86** | 175K / 192K | 351K / 384K | 346K / 378K | 463K / 507K | 624K / 683K | 692K / 756K |
| **`bf16` · GPU · DSpark ON** | **19.12** | **3.90 / 4.40** | 127K / 144K | 255K / 288K | 251K / 283K | 336K / 380K | 453K / 512K | 502K / 567K |
| **`bf16` · GPU · DSpark OFF** | **18.52** | **4.50 / 5.00** | 147K / 163K | 294K / 327K | 290K / 322K | 389K / 432K | 524K / 582K | 580K / 645K |

- **Full-KV Reference Sizes (`230K / 500K`):** `bf16` = `7.02 / 15.26 GiB`, `fp8` = `3.51 / 7.63 GiB`, `int8` = `3.56 / 7.75 GiB`, **`k8v4` = `2.66 / 5.78 GiB`**, `fp4` = `1.97 / 4.29 GiB`, `int4` = `1.78 / 3.87 GiB`.
- **500K Fit Law:** On 24 GiB RTX 4090 with DSpark ON, **`500K` context fits safely (`500,664` tokens with 512 MiB margin)** *only* with `int8`/`fp8` dense + `--embed-host` + `--no-vision` + **`k8v4`** (or `fp4`/`int4`) KV. Every extra `+100 MiB` of VRAM regression costs **`8,448` tokens** of `k8v4` headroom.

---

