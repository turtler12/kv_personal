# Read this first

This folder is the customer-facing Docker and CLI package for warm-starting from the validated general Qwen3.5-4B to Qwen3.8-27B mapper and refining it for a customer's own fine-tuned 27B checkpoint.

The Dockerfile intentionally builds from the root of the `kv_cache` repository because it invokes the repository's canonical stage 1, stage 2, and mapped-cache validation implementations. Use repository branch `customer/zach-qwen35-4b-to-qwen38-27b-mapper-builder-20261109`. Do not move only this folder into an unrelated directory and expect the Docker build to work.

1. Clone or check out the supplied repository branch.
2. Enter this package directory.
3. Read `MAPPER_ARTIFACTS.md`, verify the general mapper, then read `QUICKSTART.md`.
4. Copy `.env.example` to `.env` and set the absolute on-prem model, tokenizer, general-mapper, output, and cache mount roots.
5. Run `./scripts/smoke_preflight.sh`, then the Compose preflight profile.

Customer checkpoints, LoRA weights, and the general initializer are mounted read-only and are not included in the Git repository or container image.
