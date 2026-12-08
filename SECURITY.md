# Security Policy

## Supported Versions

Security fixes are applied to the latest `0.3.x` release line on `main`.

| Version | Supported |
| :--- | :--- |
| `0.3.x` | Yes |
| `< 0.3.0` | No |

---

## Reporting a Vulnerability

**Do not report undisclosed security vulnerabilities through public GitHub issues or pull requests.**

Please report suspected vulnerabilities privately via **GitHub Private Vulnerability Reporting**:
- <https://github.com/leinasi2014/170hx-seppia-mflashkv-qwen4/security/advisories/new>

Include the following details in your report so we can reproduce and fix the issue quickly:
1. Affected component (`src/core/` GGUF/Safetensors loader, `src/serve/` HTTP server, `src/tier/` disk tier, `tools/seppia-router`, or CUDA kernels) and commit SHA / tag.
2. Minimal reproduction steps, request payload, or synthetic malformed header proof-of-concept.
3. Observed impact (out-of-bounds read/write, integer overflow, path traversal, denial-of-service crash, or cross-request data exposure).

We aim to acknowledge reports within **72 hours** and publish a coordinated fix and advisory once verified.

---

## Deployment Scope & Threat Model Notes

### 1. Local and Trusted-LAN Inference Server
`seppia serve` and `tools/seppia-router` are high-throughput inference daemons built for `localhost` (`127.0.0.1`) and isolated trusted-LAN GPU clusters. They do not bundle TLS termination, multi-tenant authentication, or per-user billing quotas. If exposing an endpoint across untrusted networks, place it behind a hardened reverse proxy (such as Caddy, Envoy, or Nginx) enforcing TLS, authentication, rate limiting, and request-body size caps.

### 2. GGUF and Safetensors Memory-Mapped Parser Bounds
`seppia` memory-maps (`mmap` / `CreateFileMapping`) GGUF shards, Safetensors bundles, and Qwen4 PLE n-gram tables directly into host virtual address space.
- Only load model checkpoints obtained from trusted publishers and verified hashes.
- Missing bounds checks, 32-bit/64-bit integer multiplication overflows on tensor dimensions or PLE head offset/vocabulary metadata, or out-of-range file slice mappings in `src/core/host/` and `src/models/` are treated as **in-scope security defects**.

### 3. `O_DIRECT` NVMe KV Cache Directory Permissions
When disk-backed KV tiering (`--kv-disk-dir`) is enabled, compressed KV slabs representing active user prompts are written directly to local NVMe storage via aligned `O_DIRECT` / unbuffered file descriptors.
- Always point `--kv-disk-dir` to a dedicated directory owned exclusively by the service account with restrictive permissions (`chmod 0700` on Linux or owner-only ACLs on Windows).
- Never point `--kv-disk-dir` at world-readable `/tmp` directories or shared network filesystems on multi-user hosts.
