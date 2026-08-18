# KV-transfer functional benchmark v1

This is a deliberately small **sanity benchmark**, not a sufficient production
promotion gate. It contains 40 cases, five for each capability:

1. exact recall
2. semantic recall
3. needle retrieval
4. instruction execution
5. reasoning over cached facts
6. distractor resistance
7. native-cache behavioral agreement
8. end-task quality

Every case separates `prefix` from `probe`. Only `prefix` is prefilled before the
cache transfer. The target model consumes `probe` after receiving the cache.
This tests whether information in the source prefix remains usable by the target.

## Required experimental arms

Run every case with deterministic decoding in these four arms:

| Variant | Operation |
|---|---|
| `target_native` | Target prefills `prefix`, then consumes `probe` through its native cache and generates. This split-path oracle matches the transfer arms' execution shape. |
| `direct` | Source prefills `prefix`; inject its unmodified cache into target; target consumes `probe`. |
| `mapped` | Source prefills `prefix`; map and inject the cache; target consumes `probe`. |
| `no_context` | Target sees only `probe`. This detects cases answerable without the cache. |

A shuffled-cache negative control is also recommended. Use the same decoding
parameters, generated-token limit, stop rules, dtype, and token sequence in all
paired arms.

## Canonical token boundary

Do not independently apply different chat templates to the models. The sibling
experiment requires identical raw prefix and probe token IDs. One simple
canonical construction for checkpoints with the same tokenizer is:

```python
prefix_ids = tokenizer.encode(case["prefix"] + "\n\n", add_special_tokens=True)
probe_ids = tokenizer.encode(case["probe"], add_special_tokens=False)
```

Use those exact arrays for both checkpoints. The transferred cache has length
`len(prefix_ids)`, and the first probe token must receive that next absolute
position. Record hashes of both arrays. If using a chat template, render it once,
freeze the resulting IDs, and explicitly record the split index.

For a Thinking checkpoint, put only its externally visible final answer in
`response`. Preserve all raw generated token IDs, including reasoning tokens, in
`continuation_token_ids`. Do not compare a hidden reasoning trace from one arm
to a final answer from another.

## Result JSONL contract

Write one row per case and arm:

```json
{"schema_version":"kv-transfer-functional-result/v1","case_id":"exact_recall_01","variant":"mapped","response":"X7Q-19v-K2","first_token_id":55,"continuation_token_ids":[55,22,91]}
```

Required fields:

- `schema_version`
- `case_id`
- `variant`
- `response`, containing the final answer used for task scoring

Strongly recommended fields:

- `first_token_id`, the first generated token after the complete prefix and probe
- `continuation_token_ids`, generated with a common maximum horizon
- additional provenance such as model revision, token hashes, mapper revision,
  seed, dtype, and decoding settings

`first_token_id` is **not** the first token of `probe`. It is the first generated
continuation token.

## Validate and score

After the real transfer pipeline has completed `fit`, run all four arms from
the `kv_cache` directory. The runner checkpoints complete cases and safely
resumes only when checkpoint revisions, mapper path and digest,
runtime/decoding settings, and token hashes still match:

```bash
PYTHONPATH=research python -m \
  router.research.real_kv_transfer.functional_benchmark_runner \
  --config configs/kv-transfer/qwen3-4b-instruct-2507-to-thinking-2507.yaml \
  --run-dir /path/to/completed-transfer-run \
  --cases benchmarks/kv_transfer_functional_v1/cases.jsonl \
  --results /path/to/functional-results.jsonl \
  --report /path/to/functional-report.json \
  --max-new-tokens 512
```

The optional `--report` path scores the completed JSONL in the same command.
You can also score or re-score a result file independently:

From `kv_cache/research`:

```bash
python -m router.research.real_kv_transfer.functional_benchmark validate \
  --cases ../benchmarks/kv_transfer_functional_v1/cases.jsonl

python -m router.research.real_kv_transfer.functional_benchmark evaluate \
  --cases ../benchmarks/kv_transfer_functional_v1/cases.jsonl \
  --results /path/to/results.jsonl \
  --output /path/to/report.json
```

The report contains:

- task score and pass rate overall and by category
- native-relative and no-context-floor-normalized task retention
- 95% Wilson intervals for binary pass rates
- exact final-response agreement with `target_native`
- first-generated-token agreement with `target_native`
- mean continuation-token agreement when token IDs are supplied
- generation truncation rate, which is especially important for Thinking models
- missing cases for each required arm
- paired bootstrap 95% intervals for task-score and pass-rate deltas versus
  `target_native`

After scoring, apply the strict smoke gate from the `kv_cache` directory:

```bash
PYTHONPATH=research python -m \
  router.research.real_kv_transfer.functional_acceptance \
  --cases benchmarks/kv_transfer_functional_v1/cases.jsonl \
  --results /path/to/functional-results.jsonl \
  --candidate mapped \
  --output /path/to/functional-acceptance.json
```

The command exits nonzero for an invalid or rejected experiment. A passing
result is only a functional smoke pass, not production approval. Continue with
the staged protocol in
[`docs/mapped-cache-acceptance-protocol.md`](../../docs/mapped-cache-acceptance-protocol.md).

The semantic-recall scorer awards fractional credit for required concept groups.
The other cases use conservative normalized exact match. With only five cases per
category, category intervals are wide and results are descriptive.

## Interpretation

A useful transfer should satisfy all of these:

1. `target_native` scores well, proving the cases suit the destination model.
2. `no_context` scores poorly, proving the cached prefix is necessary.
3. `mapped` or `direct` retains native task quality across all categories.
4. It preserves first-token and continuation behavior, not only final answers.
5. It also passes the existing logit/KL, forced-trajectory, long-context, and
   latency gates. This suite complements those gates and does not replace them.

Report both absolute task accuracy and native-relative retention. Do not hide a
weak native baseline by reporting only transfer/native ratios. For stronger
evidence, generate a larger blinded set with randomized secrets, multiple context
lengths, needle positions near the beginning/middle/end, and at least hundreds of
cases before fitting or selecting the mapper.
