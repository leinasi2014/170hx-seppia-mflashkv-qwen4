---
name: Bug Report
about: Report a crash, numerical mismatch, CUDA kernel error, or performance regression
title: "[Bug] "
labels: bug
---

## Environment

- **Commit SHA or Tag:**
- **GPU Model(s) & SM Architecture (e.g., CMP 170HX 64GB `sm_80`, RTX 4090 `sm_89`):**
- **HBM / Memory & SM Clocks (`nvidia-smi -q -d CLOCK`):**
- **NVIDIA Driver & CUDA Toolkit Version:**
- **OS & Compiler (e.g., Ubuntu 24.04 GCC 13.3 / Windows 11 MSVC 2022):**

## Model & Exact CLI Command

- **Checkpoint & Quantization (e.g., `Qwen4-35B-A3B-Q8_0.gguf`, `DFlash2`):**
- **Exact Command Line:**

```bash
./build/sm80/seppia serve ...
```

## Minimal Reproduction Steps

1.
2.
3.

## Observed vs. Expected Behavior

- **Expected:**
- **Observed (paste exact error output or stack trace):**

## `[seppia:perf]` Telemetry Output

Paste the full `[seppia:perf]` and any `[seppia:perf:warn]` lines printed to `stderr`:

```text
[seppia:perf] ...
```
