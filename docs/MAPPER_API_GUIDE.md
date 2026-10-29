# Fine-tuned Mapper API: end-to-end user guide

Train a **task-specific KV-cache mapper** on your own documents and questions,
then answer questions at big-model quality while only the small model ever
reads your documents.

**Production model pair: Qwen3.5-4B (reader) → Qwen3.8-27B (answerer).**
The 4B prefills your document, the trained mapper converts its KV cache into
the 27B's representation, and the 27B writes the answer without re-reading the
document. Measured results on this pair (n=100, 95% CI):

| Benchmark | 4B alone | **Your mapper** | 27B native |
|---|---:|---:|---:|
| QuALITY (long stories) | 0.850 | **0.900** | 0.900 |
| BAMBOO PaperQA (papers) | 0.857 | **0.881** | 0.869 |
| MATH-500 | 0.930 | 0.900 | 0.960 |
| QMSum (meetings, judge) | 0.440 | 0.424 | 0.497 |

Mappers pay off most when your task has **long, domain-specific documents**
(stories, contracts, papers, patient records, codebases) — exactly where small
models fall behind and big-model prefill is most expensive.

---

## 0. What you need

| Requirement | Detail |
|---|---|
| API key | `kvt_sk_...`, issued by your operator (shown once; revocable) |
| Data | One JSONL file: questions over your documents (format below) |
| Scale | Recommended ≥ 1,000 questions over ≥ 50 documents; ≥ 150 questions minimum |
| Doc length | Up to ~32k tokens per document works today; >100k-token docs are not yet supported |
| Labels | Optional. `reference` answers are used **only for your benchmark report**, never for training |

Nothing else: no GPUs, no model weights, no training configs.

## 1. Format your data

One JSON object per line (`data.jsonl`):

```json
{"id": "q-0017",
 "group_id": "contract-07",
 "context": "<the full document text>",
 "query": "Can the supplier terminate without cause? Answer Yes or No.",
 "reference": "No"}
```

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Unique per row |
| `group_id` | yes | The document this question is about. Every row with the same `group_id` must carry the **identical** `context`. Splits are group-disjoint: a held-out question's document is never trained on |
| `context` | yes | Full document text (repeated per question of that document) |
| `query` | yes | The question. Include answer-format instructions here ("Answer with the exact phrase...") — they become part of the task |
| `reference` | no | Gold answer, for scoring your benchmark report only |
| `metadata` | no | Free-form JSON, carried through untouched |

Rules the validator enforces: unique ids, non-empty `group_id`/`context`/`query`,
one context per group, no blank lines.

## 2. Create your project

```bash
export KVT_API_KEY=kvt_sk_...
BASE=https://<your-deployment>/v1
```

```bash
curl -X POST $BASE/projects \
  -H "Authorization: Bearer $KVT_API_KEY" -H "Content-Type: application/json" \
  -d '{"project": "support-bot", "data_path": "/uploads/data.jsonl"}'
# -> {"status": {"stage": "ingested", "bench": "user_support_bot", ...}}
```

(Small datasets can be sent inline as `"rows": [...]` instead of `data_path`.)

CLI equivalent of every call in this guide:
`python -m kvt task-service create-project|prepare|train|evaluate|package|generate|status|usage --root <svc> --project support-bot ...`

## 3. Prepare: validate + split

```bash
curl -X POST $BASE/projects/support-bot/prepare \
  -H "Authorization: Bearer $KVT_API_KEY" -H "Content-Type: application/json" \
  -d '{"test_size": 100}'
```

Reserves **exactly 100 held-out questions using whole documents** (your final
benchmark; these documents are excluded from all training), splits the rest
into train/validation, records the dataset hash, and publishes the task data.
Fails loudly if 100 can't be reserved with whole groups — vary questions per
document rather than padding.

## 4. Train

```bash
curl -X POST $BASE/projects/support-bot/train \
  -H "Authorization: Bearer $KVT_API_KEY"
```

What happens (no input needed, ~2–6 h on a 4×H100 host):

1. **Stage 1** — the 4B and 27B both read your training documents; a
   closed-form ridge map is fitted between their caches.
2. **Teacher traces** — the 27B answers up to 1,280 of your training questions
   itself; these are the training targets (your `reference` labels are not used).
3. **Stage 2** — a rank-16 adapter is trained by KL to those answers, with
   early stopping on a held-out validation split.

Poll `GET $BASE/projects/support-bot` until `"stage": "trained"`.

## 5. Evaluate: your benchmark report

```bash
curl -X POST $BASE/projects/support-bot/evaluate \
  -H "Authorization: Bearer $KVT_API_KEY" -H "Content-Type: application/json" \
  -d '{"n": 100}'
```

Runs all four arms on your 100 held-out questions — 4B alone, generic mapper,
**your mapper**, 27B native — scores them identically, and returns per-arm
accuracy with 95% document-grouped bootstrap CIs, paired deltas, and
"gap closed" (how much of the 4B→27B gap your mapper recovers).
Also written to the project as `reports/evaluation.{json,md}`.

Accept when: `task_map` ≥ `big_native` − 0.03, or gap-closed CI excludes 0.5.

## 6. Use it

**Hosted inference** (document + question per call):

```bash
curl -X POST $BASE/projects/support-bot/generate \
  -H "Authorization: Bearer $KVT_API_KEY" -H "Content-Type: application/json" \
  -d '{"context": "<document>", "query": "<question>", "max_new": 512}'
# -> {"answer": "..."}
```

**Or take the artifact** and run it in your own stack:

```bash
curl -X POST $BASE/projects/support-bot/package -H "Authorization: Bearer $KVT_API_KEY"
# -> {"package": ".../package"}   (mapper.safetensors + SHA-256 manifest + configs)
```

```python
from kvt.task_sdk import TaskAdapterProject
answer = TaskAdapterProject.generate_from_package(
    "package/", context=document, query=question, device="cuda:0")
```

The package is self-contained and verified by hash; it needs only the two
base models and the `kvt` library.

## 7. Account

`GET $BASE/usage` returns your append-only metered log (every create / prepare
/ train / evaluate / generate call). Quotas: 8 projects and 24 training runs
per day per key by default. Keys are salted-SHA-256 at rest, compared in
constant time, and revocable; customers are filesystem-isolated.

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `cannot reserve exactly 100 items using whole groups` | Question counts per document are too uniform; vary them or change `test_size` |
| `group X has multiple contexts` | Same `group_id` used for different documents; make ids per-document |
| Train OOM on stage 1 | Documents too long (>32k tokens, or >100k-char outliers); trim or split them |
| `task_map` ≈ `small_native` on your report | Context may be too short to matter (see MATH-500 row above), or too few training questions; add data |
| 401 / 429 | Bad or revoked key / quota exhausted; ask your operator |

## 9. Honest limits

- Quality is **task-specific by design**: the mapper matches the 27B on the
  trained distribution, not on unrelated tasks.
- Short-context tasks gain little (the generic mapper or the 4B alone is
  already close to the 27B there).
- Very long documents (100k+ tokens) OOM in stage-1 capture on 80 GB GPUs today.
- Train/evaluate/generate run inline in the reference server; put it behind a
  queue for multi-tenant production.
