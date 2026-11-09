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

## Recommended warm-start refinement on two H100 GPUs

```bash
docker compose --profile production run --rm production
```

The production service mounts the validated general mapper read-only, skips stage 1, refines it against the customer's target with frozen receiver-policy KL, and runs validation. Outputs appear in `OUTPUT_DIR` and include `mapper.safetensors`, `manifest.json`, `preflight.json`, `stage2.log`, `stage2-work/`, `policy-store/`, and `validation-report.json`.

## Timing

- Validated 64-train/32-held-out, 20-step warm refinement: **315 seconds** on two H100 GPUs.
- The included production profile uses 384 train documents, 99 held-out documents, and up to 160 steps with early stopping. Budget **tens of minutes to a few hours**, depending on context lengths, storage, kernels, and early stopping. This is an estimate, not a measured SLA.
- A scratch fit is slower and lower quality in our controlled test. It took about **15 minutes** for the matched small experiment and scored 1/64, versus 50/64 for warm-start.

The production service requests two GPUs and assigns `cuda:0` to source work and `cuda:1` to target work. The final time must be measured on the customer's checkpoint and corpus.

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
