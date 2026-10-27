# Task-Specific KV Adapter SDK: Seven-Hour Build and Validation Plan

Date: 2026-10-27
Owner: Jcode
Primary GPU host: `hannah` with 4x H100 80GB (`lily` was rejected after CUDA error 802 persisted across reset and reboot)
Model pair: `Qwen/Qwen3-1.7B` prefill to `Qwen/Qwen3-8B` decode

## 1. Outcome

Deliver a reproducible end-to-end product that lets a user provide task data, trains a task-specific KV-cache adapter, evaluates it against native baselines on 100 held-out examples, packages the selected artifact, and serves mapped generation through a Python SDK and command-line interface.

The product must expose the complete workflow:

1. validate and normalize user data;
2. create document-grouped train, validation, and test splits;
3. generate native-8B teacher traces;
4. fit the stage-1 cache map;
5. distill and select the task-specific adapter;
6. compare native 1.7B, generic map, task map, and native 8B on the same 100 test items;
7. package the winning adapter with its immutable manifest;
8. load it for inference through a stable SDK/API.

## 2. Non-negotiable research rules

- Both language models stay frozen. Only the cache mapper/adapter is trained.
- Every run-defining field is serialized in a typed configuration and artifact manifest.
- Train, validation, and test documents are group-disjoint.
- Selection uses validation loss or validation task score only, never the test set.
- Method iterations change one declared knob at a time.
- All four evaluation arms score identical test examples and generation settings.
- Results report paired differences and document-grouped 95% bootstrap confidence intervals.
- Failed runs and superseded artifacts are retained, not silently deleted.
- A method is described as better only when the paired confidence interval supports it.

## 3. User data contract

Canonical JSONL row:

```json
{
  "id": "stable-item-id",
  "group_id": "document-or-customer-group",
  "context": "text prefetched by the small model",
  "query": "instruction or question read by the large decoder",
  "reference": "optional expected answer",
  "metadata": {"source": "optional"}
}
```

Required fields: `id`, `group_id`, `context`, `query`.

Optional scoring modes:

- `exact_match`: normalized answer equality;
- `choice`: extracted label equality;
- `contains`: required facts or strings;
- `python`: user-supplied import path implementing `score(row, prediction)`;
- `judge`: explicitly configured external or local judge, never an implicit default.

The importer will reject duplicate IDs, empty contexts or queries, group leakage, tokenizer-incompatible examples, and datasets without enough held-out groups for a 100-item test.

## 4. Product surface

### Python SDK

```python
from kvt.task_sdk import TaskAdapterProject

project = TaskAdapterProject.create(
    project_dir="runs/acme_support",
    source_model="1.7B",
    target_model="8B",
)
project.prepare("data/support.jsonl", test_size=100)
project.generate_teacher_traces()
project.train()
report = project.evaluate(n=100)
artifact = project.package()
answer = project.generate(context="...", query="...")
```

### CLI

```bash
python -m kvt task-adapter init --project runs/acme_support
python -m kvt task-adapter prepare --project runs/acme_support --data data/support.jsonl --test-size 100
python -m kvt task-adapter train --project runs/acme_support --gpus 0,1
python -m kvt task-adapter evaluate --project runs/acme_support --n 100
python -m kvt task-adapter package --project runs/acme_support
python -m kvt task-adapter generate --artifact runs/acme_support/package --context-file context.txt --query "..."
```

The implementation will favor a local SDK/CLI over a network service during the seven-hour window because it is easier to reproduce, secure, and deploy. A thin HTTP wrapper can be added only after the local workflow passes end to end.

## 5. Training pipeline

### Stage 0: validation and splitting

- Normalize rows into a versioned project dataset.
- Split by `group_id` with deterministic seed 0.
- Reserve exactly 100 test items when available.
- Reserve 10% of remaining groups for validation, bounded to 4 to 100 validation items.
- Store row hashes and split manifests.

### Stage 1: ridge base

- Use all task training documents at natural length, bounded by an explicit token cap.
- Qwen3-1.7B prefills each context.
- Fit uncentered ridge maps into each Qwen3-8B K/V layer.
- Start with relative-depth `nu=2`, lambda `0.01`, and stride 1.
- Cache sufficient statistics and the base artifact for reuse across adapter variants.

### Stage 2: adapter distillation

- Generate one deterministic seed-0 native-8B teacher response per train and validation item.
- Map the frozen 1.7B context cache, then run the frozen 8B over the native query and teacher response.
- Minimize full-vocabulary forward KL from native 8B logits to mapped-cache 8B logits over response rows.
- Baseline adapter: linear rank 16, effective batch 8, AdamW `3e-4`, no weight decay, 5% warmup, constant LR, gradient clip 1.0.
- Maximum 1,280 training item-views, with validation checks and patience-based early stopping.
- Fold the selected low-rank residual into the packaged linear maps where possible.

## 6. Iteration ladder

Each promotion changes one knob and is selected on validation only.

| ID | Change from baseline | Purpose | Promotion gate |
|---|---|---|---|
| B0 | Rank 16, 1,024 trace tokens, 1,280 views | Canonical task adapter | Establish baseline |
| B1 | Rank 32 | Test adapter capacity | Lower validation KL and no task-score regression |
| B2 | 2,048 trace tokens | Reduce long-rollout drift | Better late-token KL or held-out score |
| B3 | 2,560 item-views | Test whether optimization is step-bound | Improvement beyond CI/noise floor |
| B4 | `nu=4` stage-1 source layers | Improve cache read fidelity | Better validation KL per added mapping cost |
| B5 | Optional task-CE auxiliary loss when references exist | Align to task correctness | Better validation task score without native-quality collapse |

Only variants affordable within the time budget and supported by dataset length will run. B0 is mandatory. B1 to B5 are attempted in order of expected value, with early termination of losing variants.

## 7. Evaluation contract

The held-out benchmark uses `n=100` examples and four arms:

1. `small_native`: Qwen3-1.7B reads context and answers;
2. `generic_map`: canonical generic mapper if available;
3. `task_map`: selected task-specific adapter;
4. `big_native`: Qwen3-8B reads context and answers.

Metrics:

- task score and 95% grouped bootstrap CI;
- paired deltas against small, generic map, and big;
- fraction of the native-small to native-big quality gap recovered;
- output length and failure categories;
- teacher-forced validation KL;
- total latency and mapper overhead when the environment supports stable timing.

Primary product gate:

- task adapter clearly beats native small or recovers at least 50% of the small-to-big quality gap;
- task adapter is within 5 absolute score points of native big, or the report explicitly marks that target as unmet;
- no train/test group leakage;
- artifact can be loaded in a fresh process and reproduces saved predictions.

“Close to large-model quality” is a measured target, not a guaranteed claim. If the dataset or representation cannot support it, the SDK must fail honestly with diagnostics rather than package a misleading winner.

## 8. GPU execution plan

### H100 0 and 1

- native-8B teacher generation for QuALITY and ContractNLI in parallel;
- stage-1 sufficient statistics and task-adapter fits after trace completion.

### H100 2 and 3

- paired native n=100 baselines in parallel;
- ridge-map baseline fitting while teacher traces run;
- mapped n=100 evaluation and promoted adapter variants after B0 artifacts are available.

Large shared inputs are copied once to local disk or `/dev/shm`. Checkpoints and logs stay local during training, then a single serialized writer publishes final artifacts to persistent storage.

## 9. Engineering work

- `kvt/task_sdk.py`: project lifecycle and Python API.
- `kvt/task_project.py`: schemas, manifests, state machine, splitting, resumability.
- `kvt/task_train.py`: teacher generation and training orchestration over existing `kvt` primitives.
- `kvt/task_eval.py`: four-arm n=100 evaluator, paired bootstrap, result tables.
- CLI registration under `python -m kvt task-adapter ...`.
- CPU tests for schemas, leakage prevention, manifests, command construction, state transitions, and bootstrap statistics.
- Two-example GPU smoke before full training.
- Example dataset and quickstart documentation.

Existing `kvt` fitting, trace-distillation, artifact, and mapped-generation paths remain the source of truth. The product layer orchestrates them instead of duplicating model code.

## 10. Seven-hour schedule

| Time | Milestone |
|---|---|
| 0:00-0:30 | Plan committed, GPU and repository readiness verified |
| 0:30-2:00 | Data/project layer, CLI/SDK skeleton, CPU tests |
| 2:00-3:00 | GPU smoke and baseline teacher generation |
| 3:00-4:30 | B0 training plus native/generic baselines |
| 4:30-5:45 | Highest-value one-knob iterations |
| 5:45-6:30 | n=100 final evaluation and artifact packaging |
| 6:30-7:00 | Fresh-process end-to-end validation, report, usage docs |

## 11. Completion criteria

The task is complete only when all of the following are true:

- a user JSONL dataset can be prepared without manual code edits;
- the training job is resumable and its complete configuration is persisted;
- a task adapter is trained and selected without test leakage;
- all four arms run on the same 100 held-out examples;
- benchmark results and confidence intervals are written to a durable report;
- the adapter package loads in a fresh process;
- the SDK/CLI generates an answer using the mapped cache;
- commands, artifact paths, known limitations, and failed variants are documented.
