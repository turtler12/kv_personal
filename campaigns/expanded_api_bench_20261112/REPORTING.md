# Campaign report generator

`aggregate_report.py` combines one or more append-only runner checkpoints with optional canonical scorer JSONL. It writes a machine-readable JSON report and a Markdown summary without copying prompts, completions, gold answers, or credentials.

```bash
python -m campaigns.expanded_api_bench_20261112.aggregate_report \
  --raw reports/expanded-api/qwen-mapped.jsonl \
  --raw reports/expanded-api/qwen-native.jsonl \
  --scores reports/expanded-api/canonical-scores.jsonl \
  --json-output reports/expanded-api/aggregate.json \
  --markdown-output reports/expanded-api/aggregate.md
```

Inputs are repeatable. Each input's path, SHA-256 digest, accepted row count, rejected row count, and parse diagnostics are retained as provenance. Canonical score rows replace runner-local scores when `(task, item_id, variant, model)` matches.

The report includes:

- distinct provenance identities for mapped Qwen, native Qwen, the local GLM receiver, and OpenRouter GLM
- per-arm/per-task row and score counts, accuracy where boolean correctness exists, and mean score
- statuses, finish reasons, redacted error summaries, and context-block reasons
- mapped-prefill marker and map-digest evidence
- paired item deltas for every pair of arms with matching scored `(task, item_id)` rows

Classification evidence is explicit in the JSON. Prefer unambiguous model, variant, provider, base URL, and `prefill.mapped` fields in runner rows. Unknown endpoints remain `unknown` rather than being silently assigned.

Run focused tests with:

```bash
python -m unittest campaigns.expanded_api_bench_20261112.test_aggregate_report
```
