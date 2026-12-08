# Contributing to `170hx-seppia-mflashkv-qwen4`

Contributions are welcome when they solve a verified problem with zero code bloat, zero register spills, and apples-to-apples hardware evidence. Before opening a pull request, read [docs/CODING_STYLE.md](docs/CODING_STYLE.md), [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md), and [docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md).

---

## Build Prerequisites

- **CUDA Toolkit:** `12.8+` (required for full `sm_80` / `sm_86` / `sm_89` / `sm_120a` support and L2 residency hints)
- **C++20 Compiler:**
  - Linux: GCC `13+` or Clang `17+` (`-Wall -Wextra -Werror`)
  - Windows: Visual Studio 2022 MSVC (`/W4 /WX`, UTF-8 source encoding)
- **CMake & Build Tool:** CMake `3.28+` (`3.27+` minimum ecosystem tooling; `CMakeLists.txt` requires `3.28`) and Ninja
- **Python:** Python `3.10+` (for `scripts/perf_lint.py`)
- **Go:** Go `1.21+` (only when building or modifying `tools/seppia-router`)

### Quick Build & Test Commands

```bash
# Configure and build for GA100 / CMP 170HX (sm_80) with warnings-as-errors
cmake -S . -B build/sm80 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="80" \
  -DSEPPIA_WARNINGS_AS_ERRORS=ON
cmake --build build/sm80 -j

# Or use built-in presets (cpu-tests, dev, sm86, sm89, sm120)
cmake --preset cpu-tests && cmake --build --preset cpu-tests -j

# Run CPU tests (no GPU required)
CUDA_VISIBLE_DEVICES="" ctest --test-dir build/sm80 --output-on-failure -L cpu

# Run L0 GPU kernel parity and L1 model integration tests
ctest --test-dir build/sm80 --output-on-failure -L l0
ctest --test-dir build/sm80 --output-on-failure -L l1

# Build and test the prefix-affinity Go router
cd tools/seppia-router && go test -race ./... && go build .
```

Optional environment variables for local checkpoint metadata tests in `tests/cpu/`:
- `SEPPIA_TEST_INKLING_DFLASH2_DIR`: path to an `Inkling-2-Mini-DFlash2` directory
- `SEPPIA_TEST_QWEN4_DFLASH2_DIR`: path to a `Qwen4-35B-A3B/DFlash2` directory
- `SEPPIA_TEST_QWEN4_META_DIR`: path to a `Qwen4-35B-A3B` HuggingFace metadata directory

---

## Core Engineering Rules

### 1. Strict Six-Layer Acyclic Architecture

Keep the `src/` dependency DAG strictly acyclic:

```text
core/ -> kernels/ -> nn/ -> models/{common,<family>}/ -> engine/ -> serve/ -> cli/
```

- Put one primitive per file pair in `src/nn/` (`tensor.h`, `ctx.h`, `norm.{h,cpp}`, `linear.{h,cpp}`, `mlp.{h,cpp}`). Keep `.h` headers NVCC-free, trivially copyable, and zero-`virtual`.
- Keep `src/models/common/` 100% model-agnostic with zero family includes.
- Put each model family in `src/models/<family>/` with family-specific CUDA kernels under `src/models/<family>/kernels/`.
- Declare explicit source lists in `CMakeLists.txt` with zero `GLOB` or `GLOB_RECURSE` on `src/nn/` or `src/models/`.

### 2. `nn::Ctx` Single-Source Scratch Sizing & Rewrite-Never-Wrap

- Size every scratch workspace by running the exact forward graph once with `nn::Ctx::measure()`, allocate once in `cuda::Arena`, and execute via `nn::Ctx::over(ptr, bytes, stream)` using LIFO `c.scope()` guards.
- Never pass a fake zero-byte `nn::Ctx::over(ptr, 0, stream)`.
- When replacing legacy buffers or dispatch paths, delete the old plumbing in the same commit rather than adding wrapper shims or `--opt-in-*` flag sprawl.

### 3. Zero Explanatory Prose Comments

- Code must be self-documenting through crisp types and units-last names (`_bytes`, `_ms`, `_rows`, `_tokens`, `k_...` constants, `namespace = noun`, `function = 1–2 word verb`).
- Delete all prose comments, narration comments, and section banners in `src/`, `include/`, and `tests/`.
- Keep **only**:
  1. Rare 1–2 line verified hardware/PTX/MMA/SMEM/spill invariants stating exact lane or alignment math and what breaks if removed.
  2. Irreducible `// perf-lint-ok: <reason>` annotations on VMM teardown or benchmark timing barriers.

### 4. Static `perf_lint` Gate (Zero Violations)

Every change must pass:

```bash
python3 scripts/perf_lint.py --strict
```

Route cold-path operations through semantic helpers in `src/core/` (`seppia::env::*`, `cuda::sync_download`, `cuda::sync_setup`, `cuda::sync_diagnostic`, `cuda::drain_teardown`, `cuda::try_pin`). Never call raw `cudaDeviceSynchronize()`, hot-loop `cudaMalloc()`/`cudaStreamSynchronize()`, uncached `cublasLtMatmulAlgoGetHeuristic()`, mutable `__device__` global mailboxes, or unbounded host pinning.

### 5. Zero-Spill `ptxas` and `cuobjdump` SASS Gate

Audit every touched `.cu` target at full production template shapes:

```bash
cuobjdump --dump-resource-usage build/sm80/libseppia_models_qwen4.a
cuobjdump --dump-sass build/sm80/libseppia_models_qwen4.a | grep -E "STL|LDL" || true
```

Hot kernels must report `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` and `0` SASS local-memory spill instructions (`STL` / `LDL`).

---

## Pull Request Checklist

- [ ] Clean Release build with `-DSEPPIA_WARNINGS_AS_ERRORS=ON` (`0` GCC/Clang `-Wall -Wextra` and Windows MSVC `/W4` warnings; no nested generic-lambda `constexpr` captures in `.cu` files).
- [ ] `python3 scripts/perf_lint.py --strict` exits `0` with zero violations.
- [ ] `ptxas` / `cuobjdump` resource and SASS audit confirms `0` register spills and `0` `STL`/`LDL` on all touched CUDA kernels.
- [ ] CPU (`ctest -L cpu`) and relevant GPU (`ctest -L l0`, `ctest -L l1`) test suites pass; new tests drive real production code against FP32/FP64 or reference weight oracles.
- [ ] Runtime `[seppia:perf]` telemetry verified on GPU (`decode_graph=ON`, `spec_graph=ON`, zero `[seppia:perf:warn]` silent fallbacks) with apples-to-apples throughput/VRAM numbers.
- [ ] Zero explanatory prose comments, zero hardcoded personal filesystem paths, and zero private hostnames/IPs.

---

## License & Provenance Boundary

By submitting a contribution to `170hx-seppia-mflashkv-qwen4`, you agree that:
- Contributions to standalone original components (`tools/seppia-router/`, `docs/ARCHITECTURE.md`, `docs/BENCHMARKS.md`, `docs/assets/fig_cmp170hx_*`, `docs/HOUSE/FIRST_TRY_BUILDER.md`, and repository governance/CI files) are licensed under the **MIT License** ([LICENSE-MIT](LICENSE-MIT)).
- Contributions to the C++20/CUDA engine, kernels, models, tiering, CLI, web UI, and C++/CUDA test suites (`include/`, `src/`, `tests/`, `web/`) modify or derive from upstream `sfumato-ai/seppia` and are distributed as part of the combined work under upstream **BSL-1.1** ([LICENSE](LICENSE), converting to `Apache-2.0` on `2030-12-07`), with your own separable copyrightable contributions additionally granted under **MIT** ([LICENSE-MIT](LICENSE-MIT)) without overriding upstream BSL-1.1 terms. See [NOTICE.md](NOTICE.md) for full details.
