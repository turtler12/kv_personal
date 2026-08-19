# Mapped KV-cache acceptance protocol

## Decision rule

A mapped cache is good enough only when it is **non-inferior to the target
model's native cache on held-out behavior** and still produces a measured
end-to-end latency win. Cache reconstruction error is diagnostic evidence, not
the acceptance target.

Use the exact same prompt, probe token IDs, target checkpoint, runtime, dtype,
decoder, and generation cap for every arm. Freeze the test items and thresholds
before examining the new mapper.

## Required paired arms

Run every item through:

1. `target_native`: target model prefills the prefix. This is the oracle.
2. `candidate`: source cache transformed by the new mapper.
3. `direct`: unmodified source cache. This measures whether mapping adds value.
4. `no_context`: target sees only the probe. This proves the prefix matters.
5. Recommended: shuffled or wrong-position cache as a destructive control.
6. Same-checkpoint extraction and reinjection as a runtime correctness control.

The transcript remains the source of truth. A failed gate must fall back to
normal target prefill.

## Staged evaluation

| Stage | Data | Purpose | Promotion condition |
|---|---|---|---|
| 0. Runtime controls | Same-checkpoint and destructive controls | Detect cache layout, position, RoPE, serialization, and injection bugs | Reinjection matches native within numeric tolerance and destructive controls fail visibly |
| 1. Functional smoke | Existing 40-case `kv_transfer_functional_v1` suite | Fast recall, instruction, reasoning, and generation check | The strict smoke gate below passes |
| 2. Recall stress | Frozen RULER pilot, 600 examples per arm | Long-context retrieval by task, length, and needle position | Candidate retains native F1, does not hallucinate answer atoms, and has no failing context-length slice |
| 3. Output-quality pilot | Balanced, model-context-compatible subset of LongBench v2 | Test realistic long-context QA, reasoning, dialogue, code, and structured-data understanding | Paired accuracy interval meets the product non-inferiority margin |
| 4. Confirmation | All compatible LongBench v2 items plus production-shaped prompts | One final unbiased quality estimate | Pre-registered quality and worst-slice gates pass |
| 5. Systems gate | Production hardware and prefix-length distribution | Establish useful economics | End-to-end switch latency and memory beat target prefill, including transfer and mapping overhead |

Do not promote directly from stage 1. The 40-case suite is intentionally small.

The strict stage-2 RULER verdict is available as:

```bash
PYTHONPATH=research python -m \
  router.research.real_kv_transfer.ruler_recall_acceptance \
  --cases /path/to/all-ruler-cases.jsonl \
  --results /path/to/all-ruler-results.jsonl \
  --candidate mapped \
  --output /path/to/ruler-acceptance.json
```

It uses paired prompt bootstraps both overall and within every task-by-context-
length cell. Missing same-item KL/top-1/continuation diagnostics invalidate the
experiment rather than silently weakening the evidence.

Generate result rows with the real GPU runner before invoking that gate:

```bash
PYTHONPATH=research python -m \
  router.research.real_kv_transfer.ruler_recall_runner \
  --config configs/kv-transfer/llama31-minitron-4b-width-to-llama31-8b.yaml \
  --run-dir /path/to/completed-transfer-run \
  --cases /path/to/imported-ruler-cases.jsonl \
  --results /path/to/ruler-results.jsonl \
  --report /path/to/ruler-report.json \
  --max-new-tokens 128 \
  --source-device cuda:0 --target-device cuda:1
```

A one-case execution proves checkpoint loading, cache conversion, mapping,
injection, decoding, controls, and report generation. It is an integration
check only. A promotion claim requires the frozen 600-case, 12-cell campaign
and the acceptance command above. Runs whose generation-truncation validity
gate fails are not acceptance evidence even when the expected atom is present.
The runner defaults to RULER's official 128-token generation budget. Exhausting
the configured cap without EOS is recorded as truncation, including at 128.

## Metrics to record on the same held-out items

### Primary outcomes

- exact or task-specific score for native and candidate
- paired candidate-minus-native task-score delta
- 95% paired prompt-bootstrap confidence interval
- floor-normalized retention:
  `(candidate - no_context) / (native - no_context)`
- truncation and generation failure rates
- scores by task, prefix length, and other deployment-critical slices

### Behavioral diagnostics

- first-token `KL(target_native || candidate)` in nats
- oracle-forced KL over 32 steps
- first-token top-1 agreement
- free-running continuation-token agreement and common-prefix length
- repetition or loop excess relative to native

### Systems outcomes

- p50 and p95 end-to-end switch time, including serialization, transfer,
  mapping, injection, and synchronization
- native target-prefill p50 and p95 on the same inputs
- peak memory and transferred bytes
- fallback rate under the online safety rule

Do not accept a mapper because cache NRMSE, cosine similarity, R², or KL improved
alone. A mapper can reconstruct tensors well while changing generation, and
small local KL errors can compound on a free-running trajectory.

## Functional smoke gate

The repository now has a strict model-agnostic gate. It requires complete paired
arms, verifies that native succeeds and no-context fails, applies a paired
bootstrap non-inferiority test, checks floor-normalized task retention, requires
incremental value over direct transfer, and checks first-token, continuation,
and truncation fidelity.

From `kv_cache`:

```bash
PYTHONPATH=research python -m \
  router.research.real_kv_transfer.functional_acceptance \
  --cases benchmarks/kv_transfer_functional_v1/cases.jsonl \
  --results /path/to/functional-results.jsonl \
  --candidate mapped \
  --output /path/to/functional-acceptance.json
```

Exit code `0` means `pass_smoke`. Exit code `1` means `reject` or
`invalid_experiment`. The default thresholds are:

- at least 40 complete paired cases
- native mean task score at least 0.80
- no-context mean score at most 0.25
- lower endpoint of the paired 95% score-delta interval at least `-0.10`
- floor-normalized retention at least 0.80
- no capability category loses more than 0.20 mean score
- candidate mean score no worse than direct transfer
- first-token agreement at least 0.80
- continuation-token agreement at least 0.80
- native and candidate truncation at most 0.05

The non-inferiority margin is a product decision. Tighten it before a production
confirmation run rather than after seeing the test result. CLI options expose
the main experimental thresholds.

## Production promotion rule

Pre-register one rule of this form on pilot data, then confirm it once:

1. runtime controls pass;
2. the target-native benchmark is suitable and the no-context control is low;
3. the lower endpoint of the paired 95% confidence interval for candidate minus
   native task score is above the allowed loss margin;
4. every critical slice passes a wider, explicitly declared safety margin;
5. truncation, collapse, and hallucination rates are no worse than their limits;
6. the mapper has useful incremental value over direct transfer;
7. production-hardware p95 end-to-end switch latency beats native prefill by the
   required margin;
8. failure detection and native-prefill fallback are tested.

Report the full interval and absolute scores, not only a pass/fail label.
