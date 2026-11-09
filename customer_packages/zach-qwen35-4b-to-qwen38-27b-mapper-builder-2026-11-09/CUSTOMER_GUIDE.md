# Customer deployment guide

## Security and data boundary

The customer Qwen3.8-27B model root is mounted at `/models/target-root:ro`. The CLI addresses the checkpoint through `TARGET_CHECKPOINT_SUBPATH`. An optional LoRA is mounted at `/models/adapter:ro`. The container writes only to `/outputs` and the Hugging Face cache. No customer weights, tensor shards, or adapter weights are copied into the image, mapper manifest, or validation report, and no customer weights leave the machine.

The source is fixed in code to `Qwen/Qwen3.5-4B` revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. An initial connected run may download that pinned public source into the mounted Hugging Face cache. For an air-gapped run, pre-populate `HF_CACHE_DIR`, set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, and add the global `--offline` flag to the Compose command before `fit`, `all`, or `preflight`.

The image defaults to an unprivileged UID 10001. Compose overrides it with `HOST_UID` and `HOST_GID` so output and cache bind mounts are owned by the invoking host operator. Set those values from `id -u` and `id -g`. The container drops Linux capabilities, enables `no-new-privileges`, and mounts customer model inputs read-only. Review local Docker daemon, registry, logging, and storage policies before production use.

Both `.dockerignore` and the Dockerfile-specific `Dockerfile.dockerignore` exclude common model-weight extensions and result directories from the build context. Keep all customer checkpoints outside the repository and outside the Docker build context as an additional control.

## Supported inputs

### Target base checkpoint

`TARGET_MODEL_ROOT` plus `TARGET_CHECKPOINT_SUBPATH` must identify a local Qwen3.8-27B-geometry checkpoint directory with `config.json` and `.safetensors` or `.bin` weights. For a materialized checkpoint, set the root to the checkpoint and the subpath to `.`. For a Hugging Face cache snapshot, set the root to the cache's `hub` directory and the subpath to `models--Qwen--Qwen3.8-27B/snapshots/<revision>`. Mounting the entire hub preserves both ordinary and Xet-backed relative blob symlinks inside the container. Configure the canonical tokenizer root/subpath the same way. If target tokenizer files are included, their digests must match the pinned Qwen3.8 tokenizer.

### Optional LoRA

Supply both:

- `TARGET_MODEL_ROOT` and `TARGET_CHECKPOINT_SUBPATH`: the local base checkpoint
- `ADAPTER_DIR`: a PEFT LoRA or AdaLoRA directory containing `adapter_config.json` and adapter weights

The adapter is merged in memory for fitting. Neither the base checkpoint nor adapter is modified.

Use `production-with-adapter` for the recommended two-GPU stage 1 + stage 2 + validation workflow. The one-GPU `stage1-with-adapter` profile is a faster preliminary gate, not the final quality path.

### Optional calibration token IDs

The CLI's `--tokens-json` input is a JSON array, not JSONL. Each element is one list of integer token IDs. The number of rows must equal `--documents` and every row length must equal `--sequence-length`. See `examples/calibration-tokens.schema.json`. Token IDs must be prepared with the pinned source-compatible tokenizer and approved customer data handling procedures.

To use a token file, append these arguments after `fit` or `all` in the Compose command:

```text
--tokens-json /inputs/calibration-tokens.json
```

Also add a read-only input volume such as `${CALIBRATION_DIR}:/inputs:ro`. Never bake customer calibration data into the image.

### Optional general-mapper warm-start

Pass `--base-mapper /path/to/general-output/mapper.safetensors` after `fit` or `all` to skip stage 1 and initialize stage 2 from an existing general mapper. The sibling generated `manifest.json` must remain present. Warm-start is rejected with `--no-stage2`.

The builder fails closed unless the original manifest uses the supported v2 format, identifies the same pinned source, records a non-adapter target fingerprint, and matches the mapper checksum. LoRA warm-start additionally requires the supplied target checkpoint fingerprint to equal the original target fingerprint and `adapter_config.json` to identify that checkpoint as its base. A materialized full fine-tune must carry this explicit top-level field in `config.json`:

```json
{
  "kv_mapper_base_target_fingerprint": "<sha256-tree-v1 digest from the general mapper manifest>"
}
```

This field is a customer provenance assertion. It does not replace checkpoint geometry, tokenizer, source, or file fingerprint validation. The refined artifact's manifest records the original mapper and manifest checksums, original source and target identity, lineage type, and the customized target revision. For LoRA, that revision is the adapter fingerprint. For a full fine-tune, it is the fine-tuned checkpoint fingerprint.

## Workflows and hardware

### Preflight

Runs geometry, file, tokenizer, source revision, and fingerprint checks. It produces `preflight.json` and does not fit a mapper.

### Stage 1

The stage1 Compose service runs `fit --profile standard --no-stage2` and builds `mapper.safetensors`. Stage 1 may run sequentially on one H100. Override profile parameters only through an approved calibration plan.

### Production validation

The production path is `all --profile production` with stage 2 enabled. It runs preflight, a full-length stage 1 calibration, receiver-policy stage 2 refinement, and smoke validation. Two H100 GPUs are recommended. Stage 2 and validation assign source work to `cuda:0` and target work to `cuda:1`. The Compose service deliberately leaves production document count, sequence length, chunking, ridge, and stage 2 sizing at the CLI's production profile defaults.

## Output contract

Expected outputs under `OUTPUT_DIR` are:

- `mapper.safetensors`: fitted mapper parameters
- `stage1.safetensors`: stage 1 artifact retained when stage 2 is enabled
- `manifest.json`: builder, source, target fingerprint, and mapper checksum metadata
- `preflight.json`: validated source/target identity and fingerprints
- `validation-report.json`: smoke validation summary from `all` or `validate`
- `fit.log` and `validation.log`: execution logs
- `work/`: intermediate stage 1 state
- `stage2.log` and `stage2-work/`: stage 2 refinement log and state
- `policy-store/`: frozen receiver-policy calibration data used by stage 2

Use `MANIFEST.template.json` as a customer delivery record around these generated artifacts. The template is not a substitute for the generated `manifest.json`.

For a warm-start run, `manifest.json` also contains `base_mapper` provenance. The input general mapper is read-only and is not copied into the new output directory.

## Direct CLI reference

Global options must appear before the command name:

```bash
qwen-mapper-builder \
  --repo-root /opt/kv_cache \
  --target-checkpoint /models/target \
  --canonical-tokenizer-dir /models/canonical-tokenizer \
  --output-dir /outputs \
  fit \
  --profile standard \
  --no-stage2 \
  --device cuda:0 \
  --band-width 2
```

For two-GPU fit plus validation:

```bash
qwen-mapper-builder \
  --repo-root /opt/kv_cache \
  --target-checkpoint /models/target \
  --canonical-tokenizer-dir /models/canonical-tokenizer \
  --output-dir /outputs \
  all \
  --profile production \
  --device cuda:0 \
  --stage2-source-device cuda:0 \
  --stage2-target-device cuda:1 \
  --source-device cuda:0 \
  --target-device cuda:1
```

To warm-start the same workflow, append `--base-mapper /general-output/mapper.safetensors` after `--profile production`. Do not pass `--no-stage2`.

## Delivery checks

1. Run `./scripts/smoke_preflight.sh`.
2. Run the Compose `preflight` profile against the read-only target mount.
3. Confirm target and optional adapter paths are outside the Docker build context.
4. Confirm only expected mapper, manifest, report, work, and log files exist in `OUTPUT_DIR`.
5. Record image digest, repository commit, generated manifest checksum, operator, and date in a copy of `MANIFEST.template.json`.
