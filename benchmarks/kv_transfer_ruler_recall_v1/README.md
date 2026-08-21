# KV Transfer RULER Recall v1

CPU-only public data workflow for the pinned pilot in
`configs/kv-transfer/ruler-recall-pilot-protocol.json`.

It imports official NVIDIA RULER NIAH JSONL, runs the five required cache arms
against a fitted real-transfer pipeline, validates case/result artifacts, and
scores real model responses. Synthetic rows are suitable for tests only, never
benchmark claims.

## Why RULER

RULER directly tests whether information survives a long KV-backed context.
The official containment metric behaves like answer recall and does not penalize
extra numeric answers. This workflow therefore adds atom precision, exact-set F1,
hallucination count, and missing count. RULER is the primary recall benchmark;
GSM8K/MMLU remain downstream-quality checks rather than KV-specific diagnostics.

Supported pinned tasks are `niah_single_2`, `niah_multikey_1`,
`niah_multivalue`, and `niah_multiquery`. Their required answer cardinalities are
1, 1, 4, and 4 respectively.

## Public CLI

Run from `research/` with the project environment, or set `PYTHONPATH=research`
from the repository root.

```bash
python -m router.research.real_kv_transfer.ruler_recall import-ruler \
  --input official_niah_single_2_4096.jsonl \
  --output cases.niah_single_2.4096.jsonl \
  --task niah_single_2 --context-length 4096 --random-seed 42

python -m router.research.real_kv_transfer.ruler_recall validate \
  --cases cases.niah_single_2.4096.jsonl

python -m router.research.real_kv_transfer.ruler_recall validate \
  --cases cases.niah_single_2.4096.jsonl --results results.jsonl

python -m router.research.real_kv_transfer.ruler_recall evaluate \
  --cases cases.niah_single_2.4096.jsonl \
  --results results.jsonl --output evaluation.json \
  --per-example-output scored.jsonl
```

After all frozen pilot cells have completed, apply the fail-closed acceptance
verdict from the repository root:

```bash
PYTHONPATH=research python -m \
  router.research.real_kv_transfer.ruler_recall_acceptance \
  --cases /path/to/all-ruler-cases.jsonl \
  --results /path/to/all-ruler-results.jsonl \
  --candidate mapped \
  --output /path/to/ruler-acceptance.json
```

Exit code `0` means `pass_ruler_pilot`. The gate rejects incomplete fidelity
metrics, invalid native/no-context/shuffled controls, excessive truncation,
aggregate non-inferiority failure, a failing task-by-context-length cell,
excess answer hallucination, or regression versus direct cache injection.
Default pilot cell size is 50. Thresholds must be frozen before inspecting the
candidate results.

Writes are atomic within the destination directory. Validation failures return a
nonzero process exit.

## Generate through the real KV-transfer pipeline

After the selected pipeline run has passed `fit`, run all five arms and score them
in one command from the repository root:

```bash
PYTHONPATH=research python -m \
  router.research.real_kv_transfer.ruler_recall_runner \
  --config configs/kv-transfer/qwen3-4b-instruct-2507-to-thinking-2507.yaml \
  --run-dir /path/to/completed-transfer-run \
  --cases /path/to/imported-ruler-cases.jsonl \
  --results /path/to/ruler-results.jsonl \
  --report /path/to/ruler-evaluation.json \
  --max-new-tokens 64 --shuffle-seed 0
```

The runner fails unless source and target token IDs match and the separately
tokenized prefix/probe exactly reconstructs the canonical full input. It computes
the token hashes and every answer atom's normalized token position, checkpoints
complete cases atomically, and refuses to resume after mapper, checkpoint,
runtime, decoding, token-boundary, or shuffle changes. `shuffled_cache` permutes
the target-native prefix cache with a case-specific deterministic seed, isolating
position destruction from source-model cache mismatch.

Use `--source-device` and `--target-device` when the two checkpoints must be split
across GPUs. An optional `--residual-checkpoint` adds an `optimized_mapped` arm
with checkpoint provenance while retaining all five required controls. The
checkpoint-declared `base_mode` selects the residual base cache (`direct` or
ridge-backed) and `feature_mode` selects the deployed residual features. The
required `mapped` arm remains the ridge-only baseline.

To check the installed Torch/Transformers cache integration in a separate process
without checkpoints, run:

```bash
PYTHONPATH=research python -m \
  router.research.real_kv_transfer.ruler_recall_runner --self-check
```

This uses a tiny randomly initialized Qwen3 model and labels its JSON output with
`synthetic: true` and `benchmark_claim_eligible: false`. It validates the software
path only and must never be reported as a benchmark measurement.

## Imported case contract

Official rows must contain `input`, `outputs`, `answer_prefix`, `length`, and
`token_position_answer`. The importer records the pinned upstream revision,
seed, sample index, source line, context length, atom character offsets, and the
official first-answer token position. It splits at the final `\nWhat ` marker and
enforces:

```text
prefix + probe == input + answer_prefix
```

Case rows use `schema_version = kv-transfer-ruler-recall-case/v1`.

## GPU result contract

Every case requires these five variants:

- `target_native`
- `direct`
- `mapped`
- `no_context`
- `shuffled_cache`

Each `kv-transfer-ruler-recall-result/v1` row requires:

- `case_id`, `variant`, and raw `response`
- `generation_truncated` boolean
- lowercase 64-hex `prefix_token_sha256` and `probe_token_sha256`
- `needle_normalized_positions`, one value in `[0, 1]` per answer atom

The hashes and positions must match across variants of a case. Compute them from
the canonical shared token sequence in the GPU runner. Official RULER exposes
only the first answer's token position, so multi-answer normalized positions must
be computed by that runner, not inferred from character offsets.

Optional finite fields are nonnegative `kl32`, nonnegative `first_token_kl`, and
`first_token_top1_agreement` / `continuation_token_agreement` in `[0, 1]`.

## Evaluation and KL interpretation

Per example, evaluation reports exact-set match, atom precision/recall/F1,
hallucinated/missing counts, official containment percentage, truncation, and same-item
fidelity fields. Aggregates are sliced by variant, task, context length, and
needle-position bin. Native-relative output includes score ratio, delta,
floor-normalized retention, and a deterministic paired-prompt bootstrap 95% CI
for the F1 delta.

For each non-native variant on target-native-correct examples, `fidelity_link`
reports:

- Spearman correlation between same-item KL32 and F1
- AUROC and AUPRC for KL32 predicting exact-set failure

These answer what KL means operationally: whether larger distribution drift ranks
examples more likely to lose or hallucinate recalled values. Correlation is not
causation, and null metrics mean the sample had fewer than three usable points or
only one outcome class. The protocol's mixed-effects model still belongs in the
full confirmation analysis, not this dependency-free CPU scorer.

The validity block reports missing rows, token-hash mismatches, the 1% generation
truncation gate, and whether native/no-context scores permit interpreting
retention. The validator hard-fails before evaluation for missing rows or hash
mismatches. The acceptance command enforces the pilot protocol gates. A pilot
pass still requires confirmation with real GPU outputs and at least 200 samples
per retained task-length cell.
