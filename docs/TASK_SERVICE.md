# Task-adapter service: customer guide

Train a task-specific KV adapter on your own data, benchmark it against the
native small and big models, and ship a portable artifact, all behind an API
key.

## 1. Get an API key (operator)

```bash
python -m kvt task-service issue-key --root /srv/kvt-service --customer "Acme Research"
# {"api_key": "kvt_sk_...", "key_id": "key_...", "customer": "acme_research"}
```

The secret prints exactly once; only a salted SHA-256 digest is stored.
Revoke with `task-service revoke-key --key-id key_...`. Per-key quotas:
`--max-projects` (default 8) and `--max-train-runs-per-day` (default 24).

## 2. Bring your data

One JSONL row per question over your documents:

```json
{"id": "item-1", "group_id": "contract-07", "context": "<full document text>",
 "query": "Can the supplier terminate without cause?", "reference": "No"}
```

- `group_id` ties every question to its document (or customer, matter, repo).
  Splits are group-disjoint: a held-out question's document is never trained on.
- `reference` is used for scoring only; training uses the big model's own
  answers (traces), never your references.

## 3. Lifecycle

```bash
export KVT_API_KEY=kvt_sk_...
ROOT=/srv/kvt-service
python -m kvt task-service create-project --root $ROOT --project support-bot --data ./data.jsonl
python -m kvt task-service prepare        --root $ROOT --project support-bot --test-size 100
python -m kvt task-service train          --root $ROOT --project support-bot
python -m kvt task-service evaluate       --root $ROOT --project support-bot --generic-cfg rc-<generic>
python -m kvt task-service package        --root $ROOT --project support-bot
python -m kvt task-service generate       --root $ROOT --project support-bot \
    --context "<document>" --query "<question>"
python -m kvt task-service usage          --root $ROOT
```

`prepare` reserves exactly `--test-size` held-out questions using whole
document groups and publishes training data. `train` runs the five-command
native pipeline (task data, stats, traces, fit). `evaluate` runs the paired
four-arm benchmark (small native, generic map, your task map, big native) on
the held-out questions and writes `reports/evaluation.{json,md}` with
document-grouped bootstrap confidence intervals. `package` writes a portable
directory embedding the trained mapper (SHA-256 manifest); it loads anywhere
with `TaskAdapterProject.generate_from_package`.

Every call is metered to `customers/<slug>/usage.jsonl`.

## 4. Python API

```python
from kvt.task_service import TaskService

service = TaskService("/srv/kvt-service")
secret, record = service.issue_key("acme")
service.create_project(secret, project="support-bot", data="data.jsonl")
service.prepare(secret, "support-bot", test_size=100)
service.train(secret, "support-bot")
report = service.evaluate(secret, "support-bot", generic_cfg="rc-...")
package = service.package(secret, "support-bot")
answer = service.generate(secret, "support-bot", context=doc, query=question)
```

## 5. Isolation and security

- Customers are separated by filesystem namespace
  (`customers/<slug>/projects/...`); one customer's key cannot read another's
  projects or usage.
- API keys: 256-bit URL-safe random, salted SHA-256 at rest, constant-time
  comparison, revocable.
- Quotas are enforced at create-project and train time from the usage log.
