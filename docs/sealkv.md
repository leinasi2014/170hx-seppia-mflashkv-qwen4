# SealKV in Seppia

Seppia implements [SealKV](https://arxiv.org/abs/2612.02036) in bare-metal C++20 and CUDA across four sub-byte full-attention KV cache formats—`seal4`, `seal42`, `seal3`, and `seal2`—for both **`Inkling-2-Mini`** (`D = 128` head dim, `8` global full-attention visits) and **`Qwen4-35B-A3B`** (`D = 256` head dim, `10` QSA/GQA full-attention layers). Select any format with `--quant kv=seal42` (or `seal4`, `seal3`, `seal2`) or `SEPPIA_KV=seal42`.

---

## 1. Formats and Memory Footprint on `Inkling-2-Mini` (`D = 128`)

On `Inkling-2-Mini`, only the 8 global full-attention visits (`8` KV heads × `D = 128`) use `SealKV`; the 40 sliding-window visits remain in BF16 at a fixed `160 MiB`. Each sealed 16-token block stores 16 per-token CPTC bitstreams, 16 BF16 residual scales (`32 B`), and one shared `144`-byte K+V block-mean `aux` record. All sealed formats also allocate a fixed `12 MiB` rotated BF16 buffer (`kv::fixed_bytes`) for the `128`-token prefix sink and `256`-slot recent ring across the 8 full visits.

| Format | Key / Val Bits | Bytes / Tok / Head | Bits / Val | KiB / Tok | KV @ 512K | KV @ 1 Mi (`1,048,576`) |
|---|---:|---:|---:|---:|---:|---:|
| `k8v4` | 8 / 4 | 194.0 | 6.0625 | 12.125 | 6,062.5 MiB | 12,416.0 MiB |
| `tq4` | 4 / 4 | 130.0 | 4.0625 | 8.125 | 4,062.5 MiB | 8,320.0 MiB |
| `tq3` | 3 / 3 | 98.0 | 3.0625 | 6.125 | 3,062.5 MiB | 6,272.0 MiB |
| `seal4` | 4 / 4 | 141.0 | 4.40625 | 8.8125 | 4,417.2 MiB | 9,034.9 MiB |
| `seal42` | 4 / 2 | 109.0 | 3.40625 | 6.8125 | 3,417.4 MiB | 6,987.2 MiB |
| `seal3` | 3 / 3 | 109.0 | 3.40625 | 6.8125 | 3,417.4 MiB | 6,987.2 MiB |
| `seal2` | 2 / 2 | 77.0 | 2.40625 | 4.8125 | 2,417.7 MiB | 4,939.4 MiB |

---

## 2. `Qwen4-35B-A3B` (`D = 256`): `4.26 GiB @ 1M`, Multi-Wave `256 MiB` Unpack & `1`-Bit `1M` Union Bitmap

On `Qwen4-35B-A3B` (`40` layers = `30` Gated DeltaNet recurrent layers + `10` QSA/GQA full-attention layers with `16` Q heads / `2` KV heads and head dimension **`D = 256`**), `include/seppia/kv.h` and `src/kernels/attn/{gqa_qsa.h,gqa_decode.cu,gqa_prefill.cu}` generalize `SealKV` to `h = D / 128 = 2` independent 128-dimensional FWHT-rotated halves per KV head:

- **Block Layout (`D = 256`, `h = 2`, `block_tokens = 16`):**
  - `k_block_bytes = (b_k * 256 + 32) * 2`, `v_block_bytes = (b_v * 256 + 32) * 2`, and `aux_block_bytes = 144 * 2 = 288 B` per 16-token block per KV head.
  - Fixed rotated BF16 `128`-token prefix sink + `256`-slot recent ring across all `10` full layers (`kv::fixed_bytes`): `10 × 2 × (128 + 256) × 2 × 256 × 2 B = 7.50 MiB`.

| Format | Key / Val Bits | Bytes / 16-Tok Block / Head | Bits / Val | KiB / Tok (10 Layers) | Sealed KV Pool @ `512K` | Sealed KV Pool @ `1 Mi` (`1,048,576`) |
|---|---:|---:|---:|---:|---:|---:|
| `bf16` | 16 / 16 | 16,384 B | 16.00000 | 20.0000 | 10.00 GiB (`10,240 MiB`) | 20.00 GiB (`20,480 MiB`) |
| `fp8` | 8 / 8 | 8,192 B | 8.00000 | 10.0000 | 5.00 GiB (`5,120 MiB`) | 10.00 GiB (`10,240 MiB`) |
| `seal4` | 4 / 4 | 4,512 B | 4.40625 | 5.5078 | 2.75 GiB (`2,820 MiB`) | 5.51 GiB (`5,640 MiB`) |
| **`seal42`** | **4 / 2** | **3,488 B** | **3.40625** | **4.2578** | **2.13 GiB (`2,180 MiB`)** | **`4.26 GiB` (`4,360 MiB`)** |
| `seal3` | 3 / 3 | 3,488 B | 3.40625 | 4.2578 | 2.13 GiB (`2,180 MiB`) | `4.26 GiB` (`4,360 MiB`) |
| `seal2` | 2 / 2 | 2,464 B | 2.40625 | 3.0078 | 1.50 GiB (`1,540 MiB`) | 3.01 GiB (`3,080 MiB`) |

With **`seal42`** (`4`-bit Keys + `2`-bit Values, `4,571,791,360 B = 4.2578 GiB ≈ 4.26 GiB` + `7.50 MiB` sink/ring), plus `320.02 MiB` for the 10-layer QSA FP8 4:1 block-sparse indexer pool and `62.81 MiB` fixed $O(1)$ GDN state across the 30 linear layers, **`Qwen4-35B-A3B` fits a complete `1,048,576`-token KV context in `4.26 GiB` of `SealKV` VRAM** (`4.7×` smaller than BF16) while preserving `100%` 4K top-1 fidelity.

### Multi-Wave `256 MiB` Bounded Sparse-Union Prefill Unpack (`src/kernels/attn/gqa_prefill.cu`)

During long-context continuation prefill, inline CPTC LUT decoding inside every FlashAttention query tile redundantly decompresses the same sealed blocks across `16` query heads and multiple query tiles, while full-context BF16 unpacking at `1M` tokens would require `20 GiB` of scratch VRAM. `gqa_prefill` eliminates both bottlenecks:

1. **Bounded `256 MiB` Wave Buffer:** `compute_seal_prefill_layout()` caps transient BF16 K/V unpack buffers (`k_compact`, `v_compact`) to `k_unpack_wave_blocks = 8,192` sealed 16-token blocks (`131,072` tokens per wave):
   $$2 \times (8192 \times 16) \times 2_{\text{kv\_heads}} \times 256_{D} \times 2\,\text{B} = 2 \times 128\,\text{MiB} = 256\,\text{MiB}$$
   holding transient unpack VRAM strictly constant from `128K` up to `2M` (`k_gqa_prefill_unpack_max_kv = 2,097,152`) tokens.
2. **Sparse-Union Sealed-Block Deduplication & Multi-Wave Softmax Accumulation:**
   - `seal_mark_sparse_union_bmap_kernel` projects every sparse query token's selected QSA 4-token blocks (`top_blocks = 512`) onto a `1`-bit sealed-block bitmap `bmap` (`65,536` bits = `8 KiB` at `1 Mi` tokens), and `seal_compact_union_bmap_kernel` compacts active bits via warp `__popc` prefix scans into `union_sblks[0..union_count)`.
   - Each wave `w` unpacks at most `8,192` unique sealed blocks **once** to BF16 (`seal_unpack_selected_to_bf16_kernel`), stamping `sblk_to_slot[bi] = ((w + 1) << 20) | slot`, and `gqa_prefill_sparse_tc_bf16_1w_kernel` accumulates exact Tensor Core BF16 attention across waves via online log-sum-exp buffers (`acc_m`, `acc_l`, `acc_o`).

### `1`-Bit `1M+` Union Bitmap for Speculative Verify Decode (`src/kernels/attn/gqa_decode.cu`)

During width-`M` speculative verification (`M ∈ [2, 8]`), `M` draft tokens select partially overlapping `512`-block QSA sets. `gqa_build_sparse_union` merges them on-GPU into a sorted unique block list `union_blocks` plus an 8-bit per-query attendance mask `union_masks` so Split-K `gqa_decode` streams each unique `SealKV` block once:

- Up to `k_union_direct_max_slots = 131,072` QSA 4-token blocks (`524,288` tokens) when `128 KiB` opt-in dynamic shared memory (`k_union_max_smem_bytes = 131,072`) is available, `gqa_build_sparse_union` accumulates 1-byte per-query masks directly in SMEM.
- Across **`1M–2M` tokens** (or on consumer GPUs with `48–64 KiB` opt-in SMEM), `gqa_build_sparse_union` switches to a **`1`-bit union bitmap** (`32 KiB` for `262,144` QSA blocks at `1 Mi` tokens; `64 KiB` for `k_union_large_bitmap_slots = 524,288` QSA blocks at `2 Mi` tokens; `128 KiB` for `1,048,576` 1-bit slots), deduplicating blocks in a single `atomicOr` pass and reconstructing exact 8-bit `union_masks` during `__popc` warp compaction with zero global-memory sort passes.

---

## 3. Algorithm and CUDA Implementation

### Three-Region Cache and Rollback-Proof Ring

Each full-attention head partitions context into three disjoint regions:

1. A `128`-token rotated BF16 prefix sink covering positions `0..127`.
2. A sealed interior covering positions `128..M - 1` in complete 16-token blocks.
3. A `256`-slot circular rotated BF16 recent ring covering positions `M..N - 1`.

To preserve speculative rollback safety for up to 8 verify tokens without modifying rollback state, the logical BF16 tail uses `W_eff = 240` tokens and seal distance `Delta = 208` inside the 256-slot physical ring. Every sealed block ends at least 193 tokens behind the decode frontier, leaving 10 untouched ring guard slots under worst-case `m = 8, commit = 1` rollback.

### Rotation, Block-Mean Subtraction, and CPTC L=10 Viterbi

Each 128-dim half-vector is rotated by a normalized Walsh-Hadamard transform with a fixed balanced sign vector. Each completed 16-token block computes its per-channel mean via a fixed pairwise FP32 summation tree for bitwise idempotency across prefill, extend, and decode recomputes. Means quantize to offset-binary INT4 with one BF16 scale per 16-token half-block. Residuals are normalized by population standard deviation against target standard deviation `2.0` and coded by a warp-specialized `L = 10` centered-boundary tail-biting Viterbi encoder with 12-step boundary padding.

The CPTC `L = 10` codebook hashes 10-bit sliding windows via `a0 = 0x39C0` and `a1 = 0x4E00` into a symmetric 64-entry E2M5 table. The 1,024-entry codebook has 127 distinct values, zero mean, standard deviation `2.000764`, and range `[-6.75, +6.75]`. Every entry has at most 5 mantissa bits and is bit-exact in both FP16 and BF16.

### Consumer & Mining-GPU Attention Kernels

The paper H100 kernel replicates its BF16 LUT 32 times across `128 KiB` of shared memory, which exceeds the `100 KiB` per-CTA limit on RTX 3090, RTX 4090, and RTX 5090. Seppia packs adjacent codebook pairs into 4-byte bank words at `64 KiB` for `M <= 2` with zero bank conflicts, and falls back to a compact `2 KiB` / `4 KiB` LUT for `M > 2` and prefill.

- `decode_seal` (`D = 128`) and `gqa_decode` (`D = 256`, batched `grid.z = lane` with per-lane `eff_splits`) stream K and V half-blocks separately to eliminate register spills across `sm_80`, `sm_86`, and `sm_89` with `STACK:0 LOCAL:0`, decoding CPTC windows directly into `mma.m16n8k16` fragments and folding block means and per-token scales in registers.
- `seal_step` / `gqa_seal_step` reads `*pos_dev` on device with zero host sync and captures cleanly inside CUDA Graphs.
- Both `Inkling-2-Mini` and `Qwen4-35B-A3B` include the rotated BF16 sink and ring buffers in per-slot device checkpoints and `tier::Store` spans, giving bit-exact `extend`, `~2 ms` HBM2e `clone_slot_checkpoint` fork, and L2 `HostRam` / L3 NVMe `DiskStore` parking compatibility.

---

## 4. Verified Quality on `Inkling-2-Mini`

Measured on RTX 4090 against unquantized BF16 with `dense=int8`. Short-suite fidelity uses `scripts/quality_gate.py`. Long-context logit fidelity uses `seppia validate` across two 3.5K-token prompts plus 16 greedy decode steps where over 90 percent of KV tokens reside in the sealed interior.

| Format | Bits / Val | Short Mean KL | 4K Mean KL | 4K Max KL | 4K Top-1 | 4K RMSE | 4K Cosine | Spec Width-1 Violations | 32K Needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `k8v4` | 6.06 | - | 0.003474 | 0.06344 | 94.12% | 0.4335 | 0.999715 | - | - |
| `tq4` | 4.06 | 0.00278 | 0.002057 | 0.01961 | 97.06% | 0.4455 | 0.999671 | 1 | ok |
| `tq3` | 3.06 | 0.01205 | 0.011500 | 0.13740 | 97.06% | 0.6728 | 0.999338 | 2 | ok |
| `seal4` | 4.41 | 0.00150 | 0.001062 | 0.01254 | 100.00% | 0.3719 | 0.999797 | 0 | ok |
| `seal42` | 3.41 | 0.00150 | 0.003492 | 0.03230 | 100.00% | 0.4415 | 0.999761 | 0 | ok |
| `seal3` | 3.41 | 0.00150 | 0.002047 | 0.02561 | 97.06% | 0.3394 | 0.999836 | 0 | ok |
| `seal2` | 2.41 | 0.00150 | 0.004645 | 0.06692 | 97.06% | 0.3877 | 0.999769 | 0 | ok |

---

## 5. RTX 4090 Long-Context Throughput (`Inkling-2-Mini`)

Measured apples-to-apples on RTX 4090 with `Inkling-2-Mini`, `dense=int8`, `--drafter none`, `--ctx 512000`, and `llm-serving-bench v3.3` long prompts.

| Format | Peak VRAM | 4K Prefill | 4K Decode | 32K Prefill | 32K Decode | 224K Prefill | 224K Decode | 500K Prefill | 500K Decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `k8v4` | 23,587 MiB | 13,531.9 tok/s | 201.6 tok/s | 12,778.2 tok/s | 188.7 tok/s | 8,432.4 tok/s | 127.0 tok/s | 5,658.0 tok/s | 87.7 tok/s |
| `tq4` | 21,587 MiB | 13,569.7 tok/s | 201.9 tok/s | 12,598.2 tok/s | 193.2 tok/s | 7,867.7 tok/s | 137.3 tok/s | 5,130.3 tok/s | 108.2 tok/s |
| `tq3` | 20,595 MiB | 13,625.0 tok/s | 201.9 tok/s | 12,671.4 tok/s | 195.2 tok/s | 8,150.6 tok/s | 155.8 tok/s | 4,980.8 tok/s | 122.3 tok/s |
| `seal4` | 21,963 MiB | 12,858.9 tok/s | 196.9 tok/s | 10,938.9 tok/s | 185.8 tok/s | 5,434.9 tok/s | 135.6 tok/s | 3,129.4 tok/s | 99.1 tok/s |
| `seal42` | 20,971 MiB | 12,726.2 tok/s | 196.3 tok/s | 10,831.9 tok/s | 184.9 tok/s | 5,404.9 tok/s | 139.1 tok/s | 3,184.2 tok/s | 105.8 tok/s |
| `seal3` | 20,971 MiB | 12,651.4 tok/s | 196.3 tok/s | 10,676.8 tok/s | 185.7 tok/s | 5,256.3 tok/s | 135.8 tok/s | 3,077.5 tok/s | 100.1 tok/s |
| `seal2` | 19,979 MiB | 12,642.7 tok/s | 195.9 tok/s | 10,737.7 tok/s | 186.7 tok/s | 5,425.1 tok/s | 142.5 tok/s | 3,209.1 tok/s | 109.2 tok/s |

### 24 GB RTX 4090 Capacity Headlines

| Configuration | Context Limit | Peak VRAM | Free VRAM | Measured Depth Throughput |
|---|---:|---:|---:|---|
| `seal2` + Hybrid DSpark + Vision `int8` | 1,048,576 | 22,969 MiB | 1,595 MiB | 264.1 tok/s @ 32K, 186.8 tok/s @ 224K, 108.5 tok/s @ 802K |
| `seal2` plain `--ctx auto:2000000` | 1,381,328 | 23,831 MiB | 733 MiB | 12,703.3 tok/s prefill, 187.5 tok/s @ 4K |
| `seal2` plain `--ctx 1400000` | 1,400,000 | 23,911 MiB | 653 MiB | 12,762.5 tok/s prefill, 187.5 tok/s @ 4K |
| `seal3` plain `--ctx 1000256` | 1,000,256 | 23,975 MiB | 589 MiB | 12,761.9 tok/s prefill, 187.8 tok/s @ 4K |
