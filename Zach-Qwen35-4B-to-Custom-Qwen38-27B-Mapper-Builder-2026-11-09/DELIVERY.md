# Delivery metadata

- Repository: `TrustAI-Inc/kv_cache`
- Branch: `customer/zach-qwen35-4b-to-qwen38-27b-mapper-builder-20261109`
- Commit: `297e8dc07`
- Package path: `customer_packages/zach-qwen35-4b-to-qwen38-27b-mapper-builder-2026-11-09`
- Delivery date: 2026-11-09

This ZIP contains the customer-facing package directory. The Docker build must be run from the checked-out repository branch because it uses the repository's canonical mapper fitting and validation code. It does not contain customer model weights, LoRA weights, the 4B source model, or a generated mapper.

Validated before delivery:

- 11 unit tests passed
- Docker image built and `qwen-mapper-builder --help` ran successfully
- Real Docker Compose preflight passed against the pinned Qwen3.8-27B Hugging Face snapshot
- Target geometry, 26 checkpoint files, and pinned tokenizer digests were verified
- Incompatible geometry was rejected
- Credential and large-file scans passed

A full mapper fit was not run because Zach's fine-tuned checkpoint was not provided. Run the production or adapter-production profile on Zach's on-prem GPUs to generate the checkpoint-specific `mapper.safetensors`.
