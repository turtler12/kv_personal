# Customer Guide

## Package identity

This package serves mapped prefill from `Qwen/Qwen3-1.7B` to `Qwen/Qwen3-8B` through the exact included `kvt` runtime snapshot.

| Item | Pinned value |
|---|---|
| Source model | `Qwen/Qwen3-1.7B` |
| Source revision | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Target model | `Qwen/Qwen3-8B` |
| Target revision | `b968826d9c46dd6066d109eabc6255188de91218` |
| Mapper filename | `G2n8sup1k.safetensors` |
| Mapper file SHA-256 | `9cb42f6e83a5804c8e33966d579ffcd41b9ad4ab82df7f1d8efc5a5179e4fab6` |
| Mapper semantic digest | `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a` |
| API model ID | `kvt-qwen3-1.7b-to-8b` |
| Maximum context | 32,768 tokens, including requested completion |
| Runtime source commit | `3efa8e6e561f6ac46dfb9d01f139007d8df6c4c6` |

The entrypoint verifies the mapper file hash before launch. The service independently loads the safetensors artifact, checks model IDs and revisions embedded in it, and verifies the semantic digest.

## Architecture

Docker Compose runs two containers:

1. `runtime`: CUDA 12.8.1, PyTorch 2.9.1+cu128, Transformers 4.57.3, safetensors 0.7.0, NumPy 2.3.5, and Accelerate 1.12.0. It runs `python3 -m kvt serve` internally on port 8000.
2. `api`: nginx 1.27.5, the only service published to the host. It leaves `/health` public and requires an exact bearer token on `/v1/`.

The runtime accepts only the implemented OpenAI-compatible chat-completions subset at `POST /v1/chat/completions`. Generation is greedy. Review `kvt/serve.py` for accepted fields and response details.

## Mapper delivery

The public launcher downloads the canonical mapper from the pinned Hugging Face artifact repository and verifies SHA-256 `9cb42f6e83a5804c8e33966d579ffcd41b9ad4ab82df7f1d8efc5a5179e4fab6` before use. The verified file is cached in the runtime mapper volume, so later launches do not download it again.

For controlled or offline deployments, mount a read-only host directory through `MAPPER_DIR`, with the mapper named exactly `G2n8sup1k.safetensors`. A valid mounted mapper takes priority over the public URL. You may also override `MAPPER_URL` with another HTTPS location. Every path is subject to the same exact hash and embedded metadata checks.

## Model access and offline operation

On first public launch, Transformers downloads the exact revisions pinned in `kvt/registry.py`; the launcher also downloads and verifies the mapper. Set `HF_TOKEN` only when model access requires it. Treat the populated `.env` as a secret.

For offline operation:

1. Launch once in a controlled connected environment to populate the default `hf-cache` volume, or preload equivalent pinned snapshots in a host directory.
2. For a preloaded directory, set `HF_CACHE_DIR` to its absolute path.
3. Confirm both revisions are present and readable by the container.
4. Set `LOCAL_FILES_ONLY=1`.

The revisions are immutable identifiers, not moving branches.

## API authentication and network security

Set `API_KEY` to a high-entropy random value. nginx compares `Authorization` to `Bearer <API_KEY>` and returns HTTP 401 for unauthenticated `/v1/` requests. Do not expose this plain-HTTP compose deployment directly to an untrusted network. Terminate TLS in a trusted load balancer or reverse proxy and apply firewall restrictions, rate limits, audit logging, and secret rotation appropriate to your environment.

`/health` intentionally remains public and includes model/runtime metadata. Restrict it at an outer network layer if that metadata is sensitive.

## Operations

- Start: `sh start.sh`
- Logs: `docker compose logs -f runtime api`
- Health: `curl --fail http://localhost:${API_PORT:-8000}/health`
- Restart: `docker compose restart`
- Stop: `docker compose down`
- Regenerate package checksums: `./scripts/generate_sha256s.sh`
- Verify package checksums: `(cd package-root && shasum -a 256 -c SHA256SUMS)`

The runtime serializes GPU requests. Horizontal scaling should use independent runtime replicas with an external load balancer and capacity planning.

## IP protection, plainly stated

Self-hosting is not a secrecy boundary. A customer or administrator with host, container, filesystem, or debugger access can inspect the runtime source, container layers, loaded model files, mapper file, memory, and requests. Obfuscation or packaging cannot provide true protection against a privileged self-hosted operator.

If true secrecy of implementation or mapper weights is required, use our hosted API. A confidential-computing deployment can improve protection only when backed by a verified threat model, hardware-backed remote attestation, measured images, protected key release, and operational controls. Merely claiming to run in a confidential VM is not sufficient.

## Validation boundary

This exact package was built and exercised end to end on an NVIDIA H100 80 GB. Authentication, model listing, non-streaming and streaming completions, a 13,837-token retrieval, malformed input, unknown model, over-context rejection, and four concurrent requests all passed. See `VALIDATION_REPORT.md` and `ACCEPTANCE_RESULTS.json`.

Customers should still repeat the smoke test on their own driver, GPU, network, and orchestration environment before production rollout.
