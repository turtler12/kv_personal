# Quickstart

This package builds a KV-cache mapper from the pinned `Qwen/Qwen3.5-4B` source to a customer-provided Qwen3.8-27B checkpoint. The target checkpoint remains mounted **read-only** on the customer's on-prem machine. No customer model weights leave the machine.

## Prerequisites

- Linux host with Docker Engine, Docker Compose v2, NVIDIA Container Toolkit, and an NVIDIA driver compatible with CUDA 12.8
- The validated general mapper from `MAPPER_ARTIFACTS.md`
- Two H100 GPUs recommended for the production workflow, which warm-starts stage 2 and then validates the refined mapper
- Local Qwen3.8-27B base checkpoint, optionally plus a PEFT LoRA directory

Run commands from this package directory.

```bash
cp .env.example .env
# Edit the target/tokenizer/base-mapper mount roots and subpaths, OUTPUT_DIR, HF_CACHE_DIR,
# and HOST_UID/HOST_GID (`id -u` and `id -g`).
./scripts/smoke_preflight.sh
```

## Build and inspect the checkpoint

```bash
docker compose build
docker compose --profile preflight run --rm preflight
```

Preflight validates target geometry, fingerprints local files, checks tokenizer compatibility when tokenizer files are present, and confirms the pinned source configuration. The target mount is read-only.

## Recommended generic SlotMap warm-start on two H100 GPUs

Set `SLOTMAP_DIR`, `TASK_JSON_DIR`, `TASK_NAME`, `KVT_HOT_DIR`, and `KVT_DURABLE_DIR` in `.env`. The initializer must be the `kvt-slotmap-v1` artifact with digest `3b5ecb09a147fd9b` documented in `MAPPER_ARTIFACTS.md`.

```bash
docker compose config
docker compose --profile generic-warm-start run --rm generic-warm-start
```

The service mounts the validated general SlotMap and customer target read-only, verifies the pinned initializer digest, automatically sizes the selected recipe from the frozen task JSON, proves the generated plan contains no stage-1 stats work, and refines stage 2 against the customer target. The final deliverables are `mapper.safetensors`, `mapper-record.json`, and `mapper-manifest.json` in `OUTPUT_DIR`.

## Timing

- Validated 64-train/32-held-out, 20-step warm refinement: **315 seconds** on two H100 GPUs.
- The default generic profile uses the actual counts in the supplied task JSON and 160 steps. Budget **tens of minutes to a few hours**, depending on context lengths, trace length, storage, kernels, and early stopping. This is an estimate, not a measured SLA.
- A scratch fit is slower and lower quality in our controlled test. It took about **15 minutes** for the matched small experiment and scored 1/64, versus 50/64 for warm-start.

The generic service requests two GPUs. The final time must be measured on the customer's checkpoint and corpus.

## Optional scratch stage 1

Use this only as a diagnostic or when no validated general mapper is available:

```bash
docker compose --profile stage1 run --rm stage1
```

This one-GPU path fits `mapper.safetensors` from scratch with `--profile standard --no-stage2`. It is not the recommended customer-quality path.

## Optional LoRA

Set `ADAPTER_DIR` to a PEFT LoRA directory and keep `TARGET_CHECKPOINT` pointed at the LoRA's base checkpoint. For the final customer mapper, use the warm-start two-GPU profile:

```bash
docker compose --profile adapter-production run --rm production-with-adapter
```

The one-GPU scratch profile remains available as a diagnostic:

```bash
docker compose --profile adapter run --rm stage1-with-adapter
```

All model mounts are read-only. Only generated mapper artifacts and reports are written to `OUTPUT_DIR`.
