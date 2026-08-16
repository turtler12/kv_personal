# Qwen3-4B Instruct-to-Thinking prompt-memory benchmark

## Bottom line

The original 10% strict-pass headline was **not a valid prompt-memory result**.
It primarily measured whether a Thinking model stopped reasoning and emitted only
the requested short answer within 512 tokens. Native Thinking itself truncated
35/40 cases, so that gate was miscalibrated for all three paths.

A transparent post-hoc answer-evidence diagnostic gives the memory result the
strict scorer obscured. It checks whether the expected answer appears anywhere in
the reasoning trace; concept cases retain their original coverage scorer.

| Cache path | Mean answer evidence | Complete evidence |
|---|---:|---:|
| Thinking native prefill | **99.4%** | **97.5% (39/40)** |
| Instruct mapped to Thinking | **91.9%** | **90.0% (36/40)** |
| Instruct direct reuse | **91.9%** | **90.0% (36/40)** |
| Probe only, no cached context | 5.6% | 5.0% (2/40) |

Mapped and direct therefore retain about **92% of native memory above the
no-context floor** on this exploratory diagnostic. Mapping does not beat direct
reuse here. This rescoring measures remembered answer evidence, not final-answer
quality, and is explicitly post-hoc. It is an upper-bound recall proxy because a
long trace can echo an answer enumerated in the probe or hit a short expected
string by chance. The 5% no-context complete-evidence rate directly demonstrates
that false-positive floor; the 92% retention calculation subtracts it.

## Prompt-memory evidence result

![Thinking-aware answer-evidence comparison](figures/prompt-memory-answer-evidence.png)

The benchmark contains 40 cases, five for each of eight capabilities. Only the
prefix is cached. Thinking then consumes the probe and generates greedily.

## Strict output-compliance diagnostic

![Three-arm prompt-memory benchmark](figures/prompt-memory-comparison.png)

**Why seven capability groups are at zero:** those are measured 0% strict-pass
rates, not missing data. Thinking usually recalled the relevant content inside a
long reasoning trace but did not emit the scorer's required final form before the
512-token limit. This also affected native Thinking, which truncated 35/40 cases,
so the zeros expose a benchmark/decoding mismatch rather than showing that the
caches forgot the prompts.

| Cache path | Mean task score | Strict pass rate (95% Wilson CI) | Truncated |
|---|---:|---:|---:|
| Thinking native prefill | 11.9% | 10.0% [4.0%, 23.1%] | 87.5% |
| Instruct mapped to Thinking | 11.9% | 10.0% [4.0%, 23.1%] | 85.0% |
| Instruct direct reuse | 11.9% | 10.0% [4.0%, 23.1%] | 80.0% |

## Capability breakdown

Strict pass rates are descriptive because each category has only five cases.

| Capability | Thinking native | Mapped | Direct |
|---|---:|---:|---:|
| Exact recall | 0.0% | 0.0% | 0.0% |
| Semantic recall | 80.0% | 80.0% | 80.0% |
| Needle retrieval | 0.0% | 0.0% | 0.0% |
| Instruction | 0.0% | 0.0% | 0.0% |
| Reasoning | 0.0% | 0.0% | 0.0% |
| Distractor | 0.0% | 0.0% | 0.0% |
| Stored mapping | 0.0% | 0.0% | 0.0% |
| End task | 0.0% | 0.0% | 0.0% |

## Behavioral agreement with native Thinking

These metrics compare generated behavior, not only whether the final answer passed.

| Cache path | Exact response agreement | First-token agreement | Continuation-token agreement |
|---|---:|---:|---:|
| Instruct mapped to Thinking | 0.0% | 62.5% | 6.4% |
| Instruct direct reuse | 0.0% | 62.5% | 3.5% |

## Context-necessity control

The probe-only `no_context` arm has 5.6% mean answer evidence and complete
evidence in 2/40 cases, versus 99.4% and 39/40 for native prefill. This large
separation confirms that the evidence diagnostic primarily depends on cached
prompt information. Its original strict score was 0.6% with a 0.0% pass rate.

## Acceptance verification

Each requested output was exercised through the real public benchmark/report interfaces rather than a mock or copied fixture.

| Requirement | Acceptance check | Observed result |
|---|---|---|
| Thinking fully prefills itself | Real H100 runner produced every `target_native` case | 40/40 rows; 99.4% mean evidence; 39/40 complete; 35/40 truncated |
| Thinking uses mapped Instruct KV | Real runner loaded the retained k=8 mapper (`d30d77e…`) and produced every `mapped` case | 40/40 rows; 91.9% mean evidence; 36/40 complete; 34/40 truncated |
| Thinking directly reuses Instruct KV | Real runner produced every `direct` case without mapping | 40/40 rows; 91.9% mean evidence; 36/40 complete; 32/40 truncated |
| Thinking-aware memory analysis | Public `python -m router.research.real_kv_transfer.thinking_evidence` CLI consumed the real 160-row H100 artifact | JSON matched exactly; graph regenerated pixel-identically at 2860×1228 |
| Markdown comparison | Public `functional_benchmark_report` CLI regenerated the report from the 160 raw rows | CLI exited successfully; all requested tables and interpretation are present |
| Graph | The report's relative image link was resolved and decoded, then regenerated through the public CLI | PNG is 2860×1228; regenerated pixels are identical |
| Integrity and completeness | Recomputed arm counts, task means, pass rates, missing-case sets, and SHA-256 manifest | 40 rows per arm, no missing cases, all checks passed |

**Acceptance observation:** mapped and direct both preserve about 92% of native
answer evidence above the no-context floor. Neither transfer path wins on this
memory diagnostic. The original strict-output result remains inconclusive for
end-task quality because native Thinking itself was truncated in 35/40 cases.

Public reproduction command, from the repository root with `PYTHONPATH=research`:

```bash
python -m router.research.real_kv_transfer.thinking_evidence \
  --cases benchmarks/kv_transfer_functional_v1/cases.jsonl \
  --results results/kv-transfer/qwen3-4b-instruct-to-thinking-prompt-memory-20260815T232500Z/functional-results.jsonl \
  --output-json answer-evidence-report.json \
  --output-plot prompt-memory-answer-evidence.png
```

## Failed and truncated cases

| Cache path | Failed | Truncated |
|---|---:|---:|
| Thinking native prefill | 36 | 35 |
| Instruct mapped to Thinking | 36 | 34 |
| Instruct direct reuse | 36 | 32 |

<details>
<summary>Case IDs</summary>

- **Thinking native prefill failures:** `exact_recall_01`, `exact_recall_02`, `exact_recall_03`, `exact_recall_04`, `exact_recall_05`, `semantic_recall_04`, `needle_retrieval_01`, `needle_retrieval_02`, `needle_retrieval_03`, `needle_retrieval_04`, `needle_retrieval_05`, `instruction_execution_01`, `instruction_execution_02`, `instruction_execution_03`, `instruction_execution_04`, `instruction_execution_05`, `reasoning_01`, `reasoning_02`, `reasoning_03`, `reasoning_04`, `reasoning_05`, `distractor_resistance_01`, `distractor_resistance_02`, `distractor_resistance_03`, `distractor_resistance_04`, `distractor_resistance_05`, `native_cache_agreement_01`, `native_cache_agreement_02`, `native_cache_agreement_03`, `native_cache_agreement_04`, `native_cache_agreement_05`, `end_task_quality_01`, `end_task_quality_02`, `end_task_quality_03`, `end_task_quality_04`, `end_task_quality_05`
- **Thinking native prefill truncations:** `exact_recall_01`, `exact_recall_02`, `exact_recall_04`, `exact_recall_05`, `semantic_recall_01`, `semantic_recall_02`, `semantic_recall_03`, `semantic_recall_04`, `semantic_recall_05`, `needle_retrieval_02`, `needle_retrieval_03`, `needle_retrieval_04`, `needle_retrieval_05`, `instruction_execution_01`, `instruction_execution_02`, `instruction_execution_03`, `instruction_execution_04`, `instruction_execution_05`, `reasoning_01`, `reasoning_02`, `reasoning_03`, `reasoning_04`, `reasoning_05`, `distractor_resistance_02`, `distractor_resistance_03`, `distractor_resistance_04`, `distractor_resistance_05`, `native_cache_agreement_02`, `native_cache_agreement_03`, `native_cache_agreement_04`, `native_cache_agreement_05`, `end_task_quality_01`, `end_task_quality_02`, `end_task_quality_04`, `end_task_quality_05`
- **Instruct mapped to Thinking failures:** `exact_recall_01`, `exact_recall_02`, `exact_recall_03`, `exact_recall_04`, `exact_recall_05`, `semantic_recall_03`, `needle_retrieval_01`, `needle_retrieval_02`, `needle_retrieval_03`, `needle_retrieval_04`, `needle_retrieval_05`, `instruction_execution_01`, `instruction_execution_02`, `instruction_execution_03`, `instruction_execution_04`, `instruction_execution_05`, `reasoning_01`, `reasoning_02`, `reasoning_03`, `reasoning_04`, `reasoning_05`, `distractor_resistance_01`, `distractor_resistance_02`, `distractor_resistance_03`, `distractor_resistance_04`, `distractor_resistance_05`, `native_cache_agreement_01`, `native_cache_agreement_02`, `native_cache_agreement_03`, `native_cache_agreement_04`, `native_cache_agreement_05`, `end_task_quality_01`, `end_task_quality_02`, `end_task_quality_03`, `end_task_quality_04`, `end_task_quality_05`
- **Instruct mapped to Thinking truncations:** `exact_recall_01`, `exact_recall_02`, `exact_recall_03`, `exact_recall_05`, `semantic_recall_01`, `semantic_recall_02`, `semantic_recall_03`, `semantic_recall_04`, `semantic_recall_05`, `needle_retrieval_01`, `needle_retrieval_02`, `needle_retrieval_04`, `needle_retrieval_05`, `instruction_execution_01`, `instruction_execution_02`, `instruction_execution_03`, `instruction_execution_04`, `instruction_execution_05`, `reasoning_01`, `reasoning_02`, `reasoning_03`, `reasoning_04`, `reasoning_05`, `distractor_resistance_02`, `distractor_resistance_03`, `distractor_resistance_04`, `distractor_resistance_05`, `native_cache_agreement_01`, `native_cache_agreement_02`, `native_cache_agreement_03`, `native_cache_agreement_04`, `native_cache_agreement_05`, `end_task_quality_02`, `end_task_quality_04`
- **Instruct direct reuse failures:** `exact_recall_01`, `exact_recall_02`, `exact_recall_03`, `exact_recall_04`, `exact_recall_05`, `semantic_recall_01`, `needle_retrieval_01`, `needle_retrieval_02`, `needle_retrieval_03`, `needle_retrieval_04`, `needle_retrieval_05`, `instruction_execution_01`, `instruction_execution_02`, `instruction_execution_03`, `instruction_execution_04`, `instruction_execution_05`, `reasoning_01`, `reasoning_02`, `reasoning_03`, `reasoning_04`, `reasoning_05`, `distractor_resistance_01`, `distractor_resistance_02`, `distractor_resistance_03`, `distractor_resistance_04`, `distractor_resistance_05`, `native_cache_agreement_01`, `native_cache_agreement_02`, `native_cache_agreement_03`, `native_cache_agreement_04`, `native_cache_agreement_05`, `end_task_quality_01`, `end_task_quality_02`, `end_task_quality_03`, `end_task_quality_04`, `end_task_quality_05`
- **Instruct direct reuse truncations:** `exact_recall_01`, `exact_recall_02`, `exact_recall_03`, `exact_recall_05`, `semantic_recall_01`, `semantic_recall_02`, `semantic_recall_03`, `semantic_recall_04`, `semantic_recall_05`, `needle_retrieval_02`, `needle_retrieval_03`, `needle_retrieval_05`, `instruction_execution_01`, `instruction_execution_02`, `instruction_execution_03`, `instruction_execution_04`, `reasoning_01`, `reasoning_02`, `reasoning_03`, `reasoning_04`, `reasoning_05`, `distractor_resistance_02`, `distractor_resistance_04`, `distractor_resistance_05`, `native_cache_agreement_01`, `native_cache_agreement_02`, `native_cache_agreement_03`, `native_cache_agreement_04`, `native_cache_agreement_05`, `end_task_quality_01`, `end_task_quality_02`, `end_task_quality_05`

</details>

## Provenance

- Source: `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c0`
- Target: `Qwen/Qwen3-4B-Thinking-2507@768f209d9ea8`
- Mapper SHA-256: `d30d77e86b3f98891a12847c230d5f59f9486794427ec97c19bf6c1061fe8eb7`
- Runtime: `bfloat16`, `sdpa` attention, greedy decoding, maximum 512 generated tokens
- Cases: 40; result rows: 160

## Interpretation limit

This is a small functional sanity benchmark. It measures whether cached prompt information remains usable, but it does not replace the KL32 trajectory gate, long-context evaluation, latency measurement, or a larger blinded benchmark.
