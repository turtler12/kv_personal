# Read this first

This folder is the customer-facing Docker and CLI package for fitting a Qwen3.5-4B to customer Qwen3.8-27B KV-cache mapper.

The Dockerfile intentionally builds from the root of the `kv_cache` repository because it invokes the repository's canonical stage 1, stage 2, and mapped-cache validation implementations. Use the package from the dedicated repository branch named in the delivery checksum file. Do not move only this folder into an unrelated directory and expect the Docker build to work.

1. Clone or check out the supplied repository branch.
2. Enter this package directory.
3. Read `QUICKSTART.md`.
4. Copy `.env.example` to `.env` and set absolute on-prem paths.
5. Run `./scripts/smoke_preflight.sh`, then the Compose preflight profile.

Customer checkpoints and LoRA weights are mounted read-only and are not included in this package or container image.
