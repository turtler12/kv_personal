# Quickstart

This package builds a KV-cache mapper from the pinned `Qwen/Qwen3.5-4B` source to a customer-provided Qwen3.8-27B checkpoint. The target checkpoint remains mounted **read-only** on the customer's on-prem machine. No customer model weights leave the machine.

## Prerequisites

- Linux host with Docker Engine, Docker Compose v2, NVIDIA Container Toolkit, and an NVIDIA driver compatible with CUDA 12.8
- One H100 for sequential stage 1 fitting
- Two H100 GPUs recommended for the production `all` workflow, which runs stage 1, stage 2 refinement, and validation
- Local Qwen3.8-27B base checkpoint, optionally plus a PEFT LoRA directory

Run commands from this package directory.

```bash
cp .env.example .env
# Edit the target/tokenizer mount roots and subpaths, OUTPUT_DIR, HF_CACHE_DIR,
# and HOST_UID/HOST_GID (`id -u` and `id -g`).
./scripts/smoke_preflight.sh
```

## Build and inspect the checkpoint

```bash
docker compose build
docker compose --profile preflight run --rm preflight
```

Preflight validates target geometry, fingerprints local files, checks tokenizer compatibility when tokenizer files are present, and confirms the pinned source configuration. The target mount is read-only.

## Fit stage 1 on one H100

```bash
docker compose --profile stage1 run --rm stage1
```

Stage 1 may run sequentially on one H100. This service explicitly selects `--profile standard --no-stage2`. Outputs appear in `OUTPUT_DIR` and include `mapper.safetensors`, `manifest.json`, `preflight.json`, `fit.log`, and the `work/` directory.

## Production fit and validation on two H100 GPUs

```bash
docker compose --profile production run --rm production
```

The production service invokes `all --profile production` with stage 2 enabled by default. It requests two GPUs and assigns `cuda:0` to source work and `cuda:1` to target work for both stage 2 and validation. Production profile defaults are not replaced with smoke-sized document, sequence, or chunk values. Expected additional outputs include `stage1.safetensors`, `stage2.log`, `stage2-work/`, and `policy-store/`.

## Optional LoRA

Set `ADAPTER_DIR` to a PEFT LoRA directory and keep `TARGET_CHECKPOINT` pointed at the LoRA's base checkpoint. The supplied adapter service is intentionally stage1-only and passes `--profile standard --no-stage2`:

```bash
docker compose --profile adapter run --rm stage1-with-adapter
```

For the best mapper for that LoRA, run the full two-GPU stage 2 path:

```bash
docker compose --profile adapter-production run --rm production-with-adapter
```

All model mounts are read-only. Only generated mapper artifacts and reports are written to `OUTPUT_DIR`.

## Warm-start from a general mapper

Use a prior general mapper to skip stage 1 and initialize target-specific stage 2 refinement:

```bash
qwen-mapper-builder \
  --repo-root /opt/kv_cache \
  --target-checkpoint /models/target \
  --adapter /models/adapter \
  --canonical-tokenizer-dir /models/canonical-tokenizer \
  --output-dir /outputs/custom \
  fit --profile production \
  --base-mapper /outputs/general/mapper.safetensors
```

Keep the general mapper's generated `manifest.json` beside `mapper.safetensors`. Warm-start always requires stage 2. It does not relax preflight: source, target geometry, tokenizer, target files, original mapper checksum, and lineage are all checked before refinement. The LoRA base checkpoint must be exactly the checkpoint used by the general mapper. For a full fine-tune, add the general mapper's target digest to its `config.json` as `kv_mapper_base_target_fingerprint` and omit `--adapter`.
