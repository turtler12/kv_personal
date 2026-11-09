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

Use the validated generic KVT source tree delivered as `kv_lily_exp`. The engine is an explicit read-only input, not an unpinned Python dependency. The wrapper checks SHA-256 pins for `kvt/fit.py`, `kvt/maps/artifact.py`, and `kvt/pipeline/dag.py`, copies `kvt/` and `configs/` under `<output>/generic-engine`, and applies one package-local DAG patch: when `KVT_STAGE1_MAP_OVERRIDE` is present, the fit node does not depend on a stage-1 `stats` node. The source mount remains unchanged. At runtime the generic engine performs the full SlotMap tensor/structure digest verification.

## Prepare without running GPUs

```bash
qwen-generic-warm-start \
  --engine-root /opt/kv_lily_exp \
  --target-checkpoint /models/qwen3.8-27b-materialized \
  --initializer /artifacts/q35-4b__q38-27b-slotmap.safetensors \
  --task-json /secure/calibration/deveval-v1.json \
  --task-name deveval \
  --output-dir /runs/zach-stage2
```

Preparation is the default. It validates inputs, verifies and copies the pinned generic engine into the run directory, patches its DAG to omit stage-1 stats for an override, changes only the Qwen3.8-27B model/tokenizer paths to the materialized target, installs the frozen task JSON under the hot root, writes `customer-stage2.toml`, and prints the exact command. It does not start a fit.

Supported task recipe names are `quality`, `contractnli`, `bamboo`, `longhealth`, `deveval`, `qmsum`, `math500`, and `bcb`. The supplied JSON replaces the frozen input for that selected recipe and must match its expected split/count contract.

## Execute stage 2

On the approved GPU host, repeat the command with `--execute`. Optional `--hot-root` and `--durable-root` select existing KVT storage roots.

```bash
qwen-generic-warm-start \
  --engine-root /opt/kv_lily_exp \
  --target-checkpoint /models/qwen3.8-27b-materialized \
  --initializer /artifacts/q35-4b__q38-27b-slotmap.safetensors \
  --task-json /secure/calibration/deveval-v1.json \
  --task-name deveval \
  --output-dir /runs/zach-stage2 \
  --hot-root /local/kvt-hot \
  --durable-root /shared/kvt-durable \
  --execute
```

Before execution, the wrapper runs the generic `--plan` path and refuses to continue if the generated plan contains any `stats` node or lacks the expected `fit` node. The fit command then runs:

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

The generic fit loader restores the supplied SlotMap as stage 1, verifies its computed digest, and proceeds to stage-2 refinement. The patched generated plan has no stage-1 stats dependency, so no stage-1 capture, moments calculation, or ridge fit is performed.

## Docker Compose

The `generic-warm-start` profile explicitly mounts the validated engine, target, SlotMap, and frozen task JSON read-only, with separate writable hot, durable, and output roots:

```bash
docker compose --profile generic-warm-start run --rm generic-warm-start
```

Set the `GENERIC_ENGINE_ROOT`, `SLOTMAP_DIR`, `SLOTMAP_FILENAME`, `TASK_JSON_DIR`, `TASK_JSON_FILENAME`, and `TASK_NAME` values shown in `.env.example`. Task aliases are constrained to generic engine recipes because each alias selects recipe counts, trace configuration, and evaluation registration. Customer data may replace the frozen JSON for that alias only when it conforms to the selected recipe contract.

## Frozen task JSON minimum

The generic task file must contain `docs` or `stage1_docs`. Each document needs `doc_id`, `context`, and a `split` of `train` or `val`. It must also contain the receiver-trace/task item fields required by the selected generic task recipe. The wrapper checks the document boundary, while the generic engine validates the complete task contract during planning and execution.

## Non-GPU verification

```bash
python -m pytest tests/test_generic_workflow.py -q
python -m pytest -q
```
