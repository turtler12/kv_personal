# Task-specific KV adapter SDK

The SDK turns user JSONL into a group-disjoint task dataset, generates frozen 8B teacher traces, trains a cache mapper from Qwen3-1.7B to Qwen3-8B, evaluates four paired arms on exactly 100 held-out items, and packages the mapper for inference.

## Data format

One JSON object per line:

```json
{"id":"q-1","group_id":"document-1","context":"...","query":"...","reference":"...","metadata":{}}
```

`id`, `group_id`, `context`, and `query` are required. Rows sharing a document must share `group_id` and the same context. The split is deterministic and group-disjoint.

## CLI

```bash
python -m kvt task-adapter init \
  --project runs/support --name support --variant B0

python -m kvt task-adapter prepare \
  --project runs/support --data support.jsonl --test-size 100

# Inspect the exact resumable commands before spending GPU time.
python -m kvt task-adapter plan --project runs/support

python -m kvt task-adapter train --project runs/support

# `generic-cfg` is the registered no-distillation or generic mapper baseline.
python -m kvt task-adapter evaluate \
  --project runs/support --generic-cfg rc-0123456789ab --n 100

python -m kvt task-adapter package \
  --project runs/support --destination runs/support/package

python -m kvt --device cuda:0 task-adapter generate \
  --artifact runs/support/package \
  --context "Customer context..." --query "What should we do?"
```

Training is append-only and resumable through `training/commands.jsonl`. The package embeds the selected `mapper.safetensors`, its SHA-256 digest, the model pair, variant, source data, and immutable manifests. Packaged inference loads the mapper by path and does not require the original mapper store.

## Python

```python
from kvt.task_sdk import TaskAdapterProject

project = TaskAdapterProject.create("runs/support", name="support", variant="B0")
project.ingest_jsonl("support.jsonl")
project.prepare(test_size=100)
project.train()
report = project.evaluate(generic_cfg="rc-0123456789ab", n=100)
package = project.package()
answer = TaskAdapterProject.generate_from_package(
    package,
    context="Customer context...",
    query="What should we do?",
)
```

## Training method and rollout count

Both language models remain frozen. Stage 1 fits a linear ridge cache map on task documents. Stage 2 trains a rank-16 low-rank KVLingo residual by minimizing forward KL between native-8B teacher logits and mapped-cache 8B logits over teacher response tokens.

The default B0 budget is:

- up to 1,280 deterministic seed-0 training teacher rollouts;
- all validation items, capped by the prepared split;
- 1,024 response tokens per trace;
- 1,280 training item-views, effective batch 8, at most 160 optimizer steps;
- validation-based early stopping, never test-based selection.

One-knob variants are B1 rank 32, B2 2,048 trace tokens, B3 2,560 item-views, and B4 four source layers per target (`kv_nu=4`).

## Evaluation

The evaluator runs identical held-out items through:

1. native 1.7B;
2. baseline mapped cache, normally ridge without trace fine-tuning;
3. fine-tuned task map;
4. native 8B.

It writes `reports/evaluation.json` and `reports/evaluation.md` with per-arm scores, paired differences, document-grouped 95% bootstrap confidence intervals, and the fraction of the native-small to native-big gap recovered.

Exact-match is the default user-task scorer. Custom scoring can be supplied through `kvt.task_eval` when a task needs choice extraction, containment, or a Python scoring plugin.
