# Generic SlotMap warm start

This is the recommended path for the Zach delivery. It uses the validated generic KVT engine and accepts only the real generic initializer:

- format: `kvt-slotmap-v1`
- digest: `3b5ecb09a147fd9b`
- source/receiver pair: `qwen3.5-4b__qwen3.8-27b`
- target: a materialized Qwen3.8-27B checkpoint supplied by the customer
- calibration: a customer-supplied frozen task JSON file

The older `qwen35-hybrid-v1` initializer format is rejected.

## Security and data boundaries

The package does not contain or copy model weights, initializer tensors, customer task contents, tokens, or credentials. The target and initializer remain at the paths supplied by the operator. The task JSON is copied only into the selected local KVT hot root at `data/eval-raw/taskdata/<task>-v1.json`. Generated pipeline/config files contain paths and configuration, not task content.

The validated generic KVT source tree is vendored under `vendor/generic_kvt` in this package. The wrapper checks SHA-256 pins for `kvt/fit.py`, `kvt/maps/artifact.py`, and `kvt/pipeline/dag.py`, copies `kvt/` and `configs/` under `<output>/generic-engine`, and applies one package-local DAG patch: when `KVT_STAGE1_MAP_OVERRIDE` is present, the fit node does not depend on a stage-1 `stats` node. The vendored source remains unchanged. At runtime the generic engine performs the full SlotMap tensor/structure digest verification.

## Prepare without running GPUs

```bash
qwen-generic-warm-start \
  --engine-root ./vendor/generic_kvt \
  --target-checkpoint /models/qwen3.8-27b-materialized \
  --initializer /artifacts/q35-4b__q38-27b-slotmap.safetensors \
  --task-json /secure/calibration/marker-v1.json \
  --task-name marker \
  --output-dir /runs/zach-stage2
```

Preparation is the default. It validates inputs, verifies and copies the pinned generic engine into the run directory, patches its DAG to omit stage-1 stats for an override, changes only the Qwen3.8-27B model/tokenizer paths to the materialized target, installs the frozen task JSON under the hot root, derives train/validation counts from that JSON, writes `customer-stage2.toml`, and prints the exact command. It does not start a fit.

Use `marker` for the generic customer schema documented below: document `context`, item `question`, and an exact `A` or `B` answer. Existing benchmark-compatible recipe names `quality`, `contractnli`, `bamboo`, `longhealth`, `deveval`, `qmsum`, `math500`, and `bcb` are also accepted when the supplied JSON has the fields and answer format required by that exact recipe. The wrapper preserves the recipe's internal benchmark binding and automatically replaces its document and item counts with the supplied JSON counts.

## Execute stage 2

On the approved GPU host, repeat the command with `--execute`. Optional `--hot-root` and `--durable-root` select existing KVT storage roots.

```bash
qwen-generic-warm-start \
  --engine-root ./vendor/generic_kvt \
  --target-checkpoint /models/qwen3.8-27b-materialized \
  --initializer /artifacts/q35-4b__q38-27b-slotmap.safetensors \
  --task-json /secure/calibration/marker-v1.json \
  --task-name marker \
  --output-dir /runs/zach-stage2 \
  --hot-root /local/kvt-hot \
  --durable-root /shared/kvt-durable \
  --steps 160 \
  --trace-tokens 1024 \
  --effective-batch 8 \
  --execute
```

Before execution, the wrapper plans the exact `--only fit` path and refuses to continue if the generated plan contains any `stats` node, any paid API step, or lacks the expected `fit` node. The generated pipeline sets the engine's compatibility `allow_paid` flag because the selected evaluation registry contains a dormant OpenRouter arm, but the wrapper requires the selected fit plan to report exactly zero paid steps. The fit command then runs:

```text
python -m kvt run <output>/customer-stage2.toml --only fit
```

with these fail-closed environment settings:

```text
KVT_STAGE1_MAP_OVERRIDE=/absolute/path/to/initializer.safetensors
KVT_STAGE1_MAP_OVERRIDE_DIGEST=3b5ecb09a147fd9b
KVT_CONFIGS=<output>/configs
KVT_HOT=<hot-root>
KVT_DURABLE=<durable-root>
```

The generic fit loader restores the supplied SlotMap as stage 1, verifies its computed digest, and proceeds to stage-2 refinement. The patched generated plan has no stage-1 stats dependency, so no stage-1 capture, moments calculation, or ridge fit is performed. On success the wrapper copies the fitted artifact into stable customer-facing files:

- `<output>/mapper.safetensors`
- `<output>/mapper-record.json`
- `<output>/mapper-manifest.json`

The manifest records the initializer digest and SHA-256, final mapper digest and SHA-256, run key, and the derived task counts.

## Docker Compose

The `generic-warm-start` profile uses the checksum-pinned engine vendored in the image, and explicitly mounts the target, SlotMap, and frozen task JSON read-only, with separate writable hot, durable, and output roots:

```bash
docker compose --profile generic-warm-start run --rm generic-warm-start
```

Set the `SLOTMAP_DIR`, `SLOTMAP_FILENAME`, `TASK_JSON_DIR`, `TASK_JSON_FILENAME`, and `TASK_NAME` values shown in `.env.example`. No separate generic-engine checkout is required. `STAGE2_STEPS`, `TRACE_TOKENS`, and `EFFECTIVE_BATCH` control the refinement budget. The pinned Qwen3.5-4B source is downloaded once into `KVT_HOT_DIR/_hot/weights` unless that cache is already populated.

## Frozen task JSON minimum

For the recommended `marker` recipe, set the top-level `bench` field to `marker`. The task file must contain `docs`, plus non-empty `train` and `val` item arrays. An optional `stage1_docs` array may provide a different stage-1 document set. Each document needs `doc_id`, `context`, and a `split` of `train` or `val`. Each item needs `id`, `doc_id`, `question`, and an exact `A` or `B` answer; `doc_id` must reference `docs`. The wrapper validates this boundary and derives exact counts before the generic engine plans the run. Benchmark-specific recipes additionally require the fields expected by their vendored prompt template and may set `bench` to their taskdata filename stem.

## How long it takes

Measured on two H100 GPUs with the validated initializer and a fine-tuned Qwen3.8-27B target:

| Calibration | Steps | Observed fit time |
|---|---:|---:|
| 64 train / 32 held out | 20 | 315 seconds |

For the recommended 160-step production setting, budget **tens of minutes to a few hours**. Runtime depends most strongly on the number and length of calibration examples, `TRACE_TOKENS`, kernel availability, storage speed, and early stopping. The first run also needs the pinned 4B source download if the cache is empty. This is a planning estimate, not an SLA.

The controlled 64-example comparison favored warm start: the refined mapper scored 50/64, the unchanged general mapper 42/64, and a matched scratch mapper 1/64. The customer must still validate the final mapper on held-out data from their own fine-tuned checkpoint.

## Non-GPU verification

```bash
python -m pytest tests/test_generic_workflow.py -q
python -m pytest -q
```
