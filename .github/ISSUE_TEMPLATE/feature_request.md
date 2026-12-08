---
name: Feature Request
about: Propose a kernel optimization, model family, KV codec, or serving capability
title: "[Feature] "
labels: enhancement
---

## Problem or Workload Motivation

Describe the concrete inference bottleneck, missing model architecture, or serving workflow this change addresses.

## Target Hardware & Model Scope

- **Target GPU Architecture(s) (`sm_80`, `sm_86`, `sm_89`, `sm_120a`):**
- **Target Model Family (`qwen4`, `inkling`, or new family under `src/models/<family>/`):**
- **Context / Batch Regime (e.g., `1M` `seal42`, `--max-batch 8`, `PP=2` / `TP=2`):**

## Proposed Design & Roofline / VRAM Estimate

Outline where this fits in the six-layer DAG (`core -> kernels -> nn -> models -> engine -> serve -> cli`), plus expected HBM bandwidth, FLOPs, or VRAM impact if applicable.

## Verification Plan

State how correctness (FP32/FP64 or PyTorch oracle parity) and throughput (`[seppia:perf]`, `nsys`, `0`-spill `ptxas`) should be measured.
