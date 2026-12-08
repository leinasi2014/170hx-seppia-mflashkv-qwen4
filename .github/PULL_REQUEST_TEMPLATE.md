## Summary

- **Problem / Root Cause:**
- **Solution & Architectural Layer (`core`, `kernels`, `nn`, `models`, `tier`, `engine`, `serve`, `cli`, `tools/seppia-router`):**
- **Net Diffstat (`git diff --shortstat`):**

## Verification Gates

- [ ] **Static Perf-Lint:** `python3 scripts/perf_lint.py --strict` exits `0` with `0` violations (routine cold-path syncs/pins/env reads routed through `src/core/` semantic helpers).
- [ ] **Zero Register Spills (`ptxas` & SASS):** Every touched `.cu` target audited with `cuobjdump --dump-resource-usage` (`0` stack frame, `0` spill stores, `0` spill loads) and `cuobjdump --dump-sass` (`0` `STL` / `LDL` instructions).
- [ ] **CPU Test Suite (`ctest`):** `ctest --output-on-failure -L cpu` passes (`100%`), plus `go test -race ./...` if `tools/seppia-router` was modified.
- [ ] **GPU Parity Tests:** Relevant `ctest -L l0` and `ctest -L l1` suites pass on target GPU hardware.
- [ ] **Coding Style & Hygiene (`docs/CODING_STYLE.md`):**
  - Acyclic 6-layer DAG preserved; `nn::Ctx::measure()` + `nn::Ctx::over(...)` used for scratch sizing with zero fake 0-byte contexts.
  - Zero explanatory prose comments, zero hardcoded personal paths, and zero private hostnames/IPs.
  - Clean Release build under `-DSEPPIA_WARNINGS_AS_ERRORS=ON` (Linux GCC/Clang `-Wall -Wextra -Werror` and Windows MSVC `/W4`-safe C++20).

## Runtime `[seppia:perf]` Telemetry & Benchmark Evidence

Paste apples-to-apples before/after `[seppia:perf]` output on real hardware confirming `decode_graph=ON`, `spec_graph=ON`, and zero unexpected `[seppia:perf:warn]` fallbacks:

```text
# Before:
[seppia:perf] ...

# After:
[seppia:perf] ...
```
