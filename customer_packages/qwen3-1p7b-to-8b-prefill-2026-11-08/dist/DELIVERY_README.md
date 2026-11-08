# Qwen3 1.7B to 8B Customer Delivery

This folder contains the validated OneTriangle deployment for mapped prefill from `Qwen/Qwen3-1.7B` into `Qwen/Qwen3-8B`.

## Files

- `Qwen3-1p7B-to-8B-Prefill-Customer-Package-2026-11-08.zip`: Dockerfile, Docker Compose, authenticated API proxy, exact runtime snapshot, examples, customer guide, and validation results.
- `G2n8sup1k.safetensors`: the canonical mapper required for a self-hosted deployment.
- `SHA256SUMS`: integrity hashes for both deliverables.

## Customer workflow

1. Verify `shasum -a 256 -c SHA256SUMS`.
2. Extract the package ZIP.
3. Follow `QUICKSTART.md` in the extracted package.
4. Copy `G2n8sup1k.safetensors` into the package's `models/` directory before `docker compose up`.

## Important IP note

A self-hosted customer with administrator access can inspect the mapper and container. If mapper secrecy is required, provide the separately hosted API instead of this self-hosted mapper file. The hosted endpoint credentials are intentionally not included in this customer delivery folder.
