# `seppia-router` · Multi-GPU Prefix-Affinity Router

`seppia-router` is a standalone, **zero-external-dependency Go 1.21** HTTP/1.1 & SSE reverse proxy designed for multi-card `seppia serve` deployments (such as 3×–8× `NVIDIA CMP 170HX` or multi-RTX nodes). It maximizes cluster-wide L1 GPU VRAM (`extend` / `checkpoint` / `~2 ms` HBM2e fork) and L2/L3 (`HostRam` / NVMe `DiskStore`) KV cache hit rates across **OpenAI Chat Completions**, **OpenAI Responses**, and **Anthropic Messages** clients without re-tokenizing prompts or duplicating large multimodal payloads.

For full engine and KV tier architecture details, see [../../docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md) §6.3.

---

## 1. Architecture Overview

```mermaid
flowchart LR
    Client["Agent / SDK Clients (OpenAI Chat, Responses, Claude Code / Anthropic)"]
    Router["seppia-router (:8099) - Zero-Copy SHA-256 Prefix Scanner & LRU Affinity"]
    W0["gpu0 - seppia serve (127.0.0.1:18090, CUDA_VISIBLE_DEVICES=0)"]
    W1["gpu1 - seppia serve (127.0.0.1:18091, CUDA_VISIBLE_DEVICES=1)"]
    W2["gpu2 - seppia serve (127.0.0.1:18092, CUDA_VISIBLE_DEVICES=2)"]

    Client -->|"HTTP / SSE"| Router
    Router -->|"vram_hot / ssd_parked / resp_pin / idle_lru"| W0
    Router -->|"vram_hot / ssd_parked / resp_pin / idle_lru"| W1
    Router -->|"vram_hot / ssd_parked / resp_pin / idle_lru"| W2
```

### Source Layout (`tools/seppia-router/`)

| File | Responsibility |
|---|---|
| `go.mod` | Standard-library-only Go 1.21 module (`module seppia-router`, zero third-party packages). |
| `main.go` | CLI flag parsing, initial synchronous `/health` probe, HTTP server lifecycle, and graceful `SIGINT`/`SIGTERM` drain with final state flush. |
| `prefix.go` | Zero-copy streaming JSON byte scanner computing cumulative rolling SHA-256 prefix chains and token estimates (`4 B/tok` text + `2,000 tok/image`) for `/v1/chat/completions`, `/v1/messages`, and `/v1/responses`. |
| `router.go` | 5-tier worker selection engine, `/health` polling loop with `releaseSeq` stale-probe protection, NVMe SSD restore concurrency semaphore (`ssdRestoreSem`), and router telemetry counters. |
| `state.go` | O(1) `ParkedLRU` and `RespOwnerLRU` tables, `<= 17`-checkpoint session demotion compaction (`selectDemoteCheckpoints`), and debounced atomic temp-file + `fsync` + `rename` JSON state persistence. |
| `proxy.go` | Streaming SSE / JSON reverse proxy, protocol-native error formatting, SSE first-decode-token inspector, dial-error & HTTP `503` failover, and aggregated `GET /health` & `GET /v1/stats` endpoints. |
| `router_test.go` | Unit & integration tests covering zero-copy prefix hashing, Anthropic billing-header normalization, affinity spill rules, `previous_response_id` pinning, SSE promotion, and failover. |

### Key Routing Mechanisms

1. **Zero-Copy Multi-Protocol Rolling Prefix Fingerprinting (`prefix.go`):**
   - Scans raw request bytes directly in place without allocating full DOM trees or copying multi-megabyte base64 image payloads.
   - Folds `tools`, `tool_choice`, `prompt_cache_key`, `X-Session-ID` header, and leading `system`/`developer` messages (`idx < MinPrefixIdx`) into the rolling SHA-256 seed **without** emitting standalone system-only keys—preventing false cross-session affinity collisions when many independent agents share the same system prompt.
   - Normalizes Claude Code's rotating cache-buster (`x-anthropic-billing-header: ... cch=<hex>;` → `cch=fffff;`) on `/v1/messages` while forwarding the untouched original body upstream.
   - Hashes `/v1/responses` string-shorthand `"input": "..."` identically to single user message items so turn-1 string inputs match turn-2 item-array continuations.
2. **5-Tier Prefix-Affinity & Spill Selection (`Router.Select` in `router.go`):**
   - **Priority 0 — `resp_pin`:** Requests with `previous_response_id` (plus `GET`/`DELETE /v1/responses/{id}`) hard-pin to the owning worker recorded in `RespOwnerLRU` because only that `seppia serve` replica holds the in-memory `ResponsesStore` chain.
   - **Priority 1 — `vram_hot` / `vram_hot_wait`:** Scans rolling prefixes from longest to shortest against each healthy worker's live `vramHot` table. Idle matches dispatch immediately (`vram_hot`). If the affinity worker is busy:
     - Prompts shorter than `--short-spill-tokens` (`8192`) spill to an idle GPU (`spill_short`) rather than queueing.
     - Matched prefixes `>= --long-affinity-tokens` (`16384`) wait on the affinity GPU (`vram_hot_wait`) while its effective load `< --max-affinity-queue` (`2`); otherwise they spill to an idle GPU (`spill_busy`) or least-loaded worker (`least_loaded`).
   - **Priority 2 — `ssd_parked` / `ssd_parked_wait`:** Scans per-worker `ParkedLRU` tables for the longest previously demoted prefix (`>= 1024` tokens). Applies the same short-spill / long-affinity queue trade-off, even preferring a busy worker's deep `>= 16384`-token parked prefix over a tiny `< 16384`-token idle match when within `--max-affinity-queue`.
   - **Priority 3 — `idle_lru`:** New sessions prefer an idle GPU with an empty `vramHot` table first, and otherwise evict the oldest `lastActiveSeq` (LRU) idle GPU so recently active VRAM caches remain undisturbed.
   - **Priority 4 — `least_loaded` & `failover`:** When all GPUs are busy, selects the lowest effective load (`max(inFlight, remoteRunning + remoteWaiting)`), tie-breaking by oldest `lastActiveSeq`.
3. **First-Real-Decode SSE Promotion & NVMe Restore Semaphore (`proxy.go`):**
   - `seppia serve` returns HTTP `200 text/event-stream` upon queue admission before prefill begins. `seppia-router` inspects SSE frames in flight (`sseInspector`) and promotes prefixes into `vramHot` **only after the first real decode token** arrives without an SSE error.
   - Idle `ssd_parked` restores with `>= 65,536` estimated tokens acquire `--max-concurrent-ssd-restores` (`2` default) without holding `inFlight` while waiting, and release the semaphore immediately once prefill finishes and the first decode token streams—protecting shared NVMe bandwidth under bursty long-context restores.
4. **Health Probing & Automatic Failover:**
   - Polls `GET /health` on every backend every `--health-interval` (`1s`). If a worker recovers from unhealthy → healthy (indicating a process restart), `seppia-router` automatically demotes its stale `vramHot` entries to `ssdParked` and purges its volatile `RespOwnerLRU` entries.
   - Connection dial errors mark the backend unhealthy immediately and retry remaining healthy workers (`RouteFailover`); upstream HTTP `503` (worker queue full) also retries remaining healthy workers before surfacing `503` to the client.
   - Every proxied inference response includes `X-Seppia-Worker: <name>` and `X-Seppia-Route: <reason>` headers.

---

## 2. Build & Test

Requires **Go 1.21+** (uses only the Go standard library):

```bash
cd tools/seppia-router

# Run unit & proxy failover test suite
go test -v ./...

# Build standalone binary
go build -trimpath -ldflags="-s -w" -o seppia-router .
```

---

## 3. CLI Flags & Configuration

| Flag | Default | Description |
|---|---|---|
| `--listen ADDR` | `0.0.0.0:8099` | HTTP listen address (`host:port`). |
| `--backends LIST` | *(required)* | Comma-separated `name=url` worker list, e.g. `gpu0=http://127.0.0.1:18090,gpu1=http://127.0.0.1:18091`. |
| `--state-file PATH` | `""` (disabled) | Optional JSON file path to persist per-worker `ssd_parked` prefix affinity across router restarts (debounced `250 ms` / `2 s` max-age atomic `fsync` + `rename`). |
| `--short-spill-tokens N` | `8192` | Spill busy-affinity requests shorter than `N` estimated tokens to an idle GPU (`spill_short`). |
| `--long-affinity-tokens N` | `16384` | Minimum matched prefix estimated tokens required to wait on a busy affinity GPU (`vram_hot_wait` / `ssd_parked_wait`). |
| `--max-affinity-queue N` | `2` | Maximum effective load allowed on a busy affinity GPU before spilling to an idle GPU (`spill_busy`). |
| `--max-concurrent-ssd-restores N` | `2` | Maximum concurrent `>= 65,536` est-token idle `ssd_parked` restores across the cluster. |
| `--max-body-mb N` | `256` | Maximum HTTP request body size in MiB (returns `413` when exceeded). |
| `--health-interval DUR` | `1s` | Backend `GET /health` polling interval. |
| `--request-timeout DUR` | `0` (unlimited) | Upstream response header / request timeout (`0` allows unbounded long-thinking streaming generations). |
| `--max-prefixes-per-worker N` | `2048` | Bounded LRU capacity of `ssd_parked` prefix hashes per worker. |
| `--max-response-owners N` | `2048` | Bounded LRU capacity of stateful OpenAI `/v1/responses` ID → worker mappings. |

---

## 4. Proxied Protocols, `/health` & Telemetry (`/v1/stats`)

### Inference & Management Routes

- `POST /v1/chat/completions` — OpenAI Chat Completions (streaming SSE & JSON).
- `POST /v1/responses`, `POST /v1/responses/input_tokens`, `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}` (plus `/responses*` aliases) — OpenAI Responses API with automatic `previous_response_id` worker pinning.
- `POST /v1/messages`, `POST /v1/messages/count_tokens` (plus `/messages*` aliases) — Anthropic Messages API.
- `GET /v1/models`, `GET /v1/models/{id}`, `GET /v1/logs`, `GET /` — Proxied to the first healthy worker with dial-error failover.

### `GET /health` — Cluster Health Snapshot

Returns HTTP `200` when `healthy_workers > 0` and HTTP `503` when all workers are down:

```json
{
  "status": "ok",
  "model": "qwen4-35b-a3b",
  "running": true,
  "waiting": 0,
  "max_queue": 12,
  "healthy_workers": 3,
  "total_workers": 3,
  "workers": [
    {
      "name": "gpu0",
      "url": "http://127.0.0.1:18090",
      "healthy": true,
      "model": "qwen4-35b-a3b",
      "running": true,
      "waiting": 0,
      "max_queue": 4,
      "in_flight": 1,
      "vram_hot_prefixes": 14,
      "ssd_parked_prefixes": 82
    }
  ]
}
```

### `GET /v1/stats` — Aggregated Cluster & Router Metrics

Concurrently fetches `/v1/stats` from every healthy `seppia serve` worker (`2s` timeout) and combines them with router affinity telemetry (`router` object):

- **`router.routes`:** Exact request counts per `RouteReason` (`vram_hot`, `vram_hot_wait`, `ssd_parked`, `ssd_parked_wait`, `spill_short`, `spill_busy`, `idle_lru`, `least_loaded`, `failover`, `resp_pin`).
- **`router.{vram_hit_rate, ssd_hit_rate, prefix_hit_rate, token_cache_hit_rate}`:** Request-level affinity hit ratios and actual token-level cache reuse (`cached_tokens_total / prompt_tokens_total` parsed directly from upstream usage payloads).
- **`router.{ssd_restores_total, ssd_restores_active, client_cancels, active_sessions, response_owners}`:** Live SSD restore semaphore occupancy, client disconnects, and session table sizes.
- **`workers.<name>`:** Full per-GPU `seppia serve` `/v1/stats` payload (VRAM, NVML power/temp, `active_slots`, `max_batch`, and `parking.{host,disk}` SSD endurance counters).

---

## 5. Multi-Card `CMP 170HX` Deployment Example

The example below launches three independent `Qwen4-35B-A3B` workers on GPUs `0, 1, 2` bound to `127.0.0.1:18090..18092` (each with its own NVMe KV spill directory and `--max-batch 4`) fronted by `seppia-router` on `0.0.0.0:8099`:

```bash
# 1. Start 3 per-GPU seppia serve workers on loopback ports 18090..18092
for i in 0 1 2; do
  port=$((18090 + i))
  CUDA_VISIBLE_DEVICES=$i ./build/seppia serve /models/Qwen4-35B-A3B.gguf \
    --host 127.0.0.1 --port "$port" \
    --quant kv=seal42 --ctx auto \
    --drafter dflash2 --drafter-path /models/Qwen4-DFlash2 \
    --ple-path /models/Qwen4-PLE --embed-host \
    --max-batch 4 --prefill-slice 4096 --max-queue 4 \
    --kv-host-budget 8G \
    --kv-disk-dir "/var/cache/seppia-kv/gpu${i}" --kv-disk-budget 64G \
    --min-park-tokens 4096 --min-park-delta-tokens 4096 &
done

# 2. Start seppia-router on :8099 with persistent SSD affinity table
./tools/seppia-router/seppia-router \
  --listen 0.0.0.0:8099 \
  --backends gpu0=http://127.0.0.1:18090,gpu1=http://127.0.0.1:18091,gpu2=http://127.0.0.1:18092 \
  --state-file /var/cache/seppia-kv/router-affinity.json \
  --short-spill-tokens 8192 \
  --long-affinity-tokens 16384 \
  --max-affinity-queue 2 \
  --max-concurrent-ssd-restores 2
```

Verify cluster health and routing headers:

```bash
curl -s http://127.0.0.1:8099/health | jq .
curl -s http://127.0.0.1:8099/v1/stats | jq .router
```
