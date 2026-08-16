# Qwen3-4B Instruct-to-Thinking prompt-memory benchmark

## Bottom line

The three requested paths tied on the benchmark's formal score: **11.9% mean task score and 10.0% strict pass rate** for native Thinking, mapped Instruct→Thinking, and direct Instruct reuse. This does **not** establish equivalence. Native Thinking itself hit the 512-token limit on 35/40 cases and passed only 4/40, so the benchmark is floor-limited for this checkpoint and decoding setup.

The raw generations show that all three paths often recall the requested content but continue reasoning instead of emitting the exact short answer. For example, all three reproduce `X7Q-19v-K2` in `exact_recall_01`, yet all fail the exact-output scorer after generating 512 tokens. The defensible result is therefore: **mapped and direct retain visible prompt information, but this run cannot rank them against native prefill on end-task quality.** Mapped is behaviorally somewhat closer to native than direct by continuation-token agreement (6.4% vs 3.5%), while both have 62.5% first-token agreement.

## Result

![Three-arm prompt-memory benchmark](figures/prompt-memory-comparison.png)

**Why seven capability groups are at zero:** those are measured 0% strict-pass
rates, not missing data. Thinking usually recalled the relevant content inside a
long reasoning trace but did not emit the scorer's required final form before the
512-token limit. This also affected native Thinking, which truncated 35/40 cases,
so the zeros primarily expose a benchmark/decoding mismatch rather than proving
that the caches forgot the prompts.

The benchmark contains 40 cases, five for each of eight capabilities. Only the prefix is cached. Thinking then consumes the probe and generates greedily.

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

The probe-only `no_context` arm scored 0.6% with a 0.0% strict pass rate. A high score here would mean some cases do not actually test cache memory.

## Acceptance verification

Each requested output was exercised through the real public benchmark/report interfaces rather than a mock or copied fixture.

| Requirement | Acceptance check | Observed result |
|---|---|---|
| Thinking fully prefills itself | Real H100 runner produced every `target_native` case | 40/40 rows; 11.9% mean score; 10.0% pass; 35/40 truncated |
| Thinking uses mapped Instruct KV | Real runner loaded the retained k=8 mapper (`d30d77e…`) and produced every `mapped` case | 40/40 rows; 11.9% mean score; 10.0% pass; 34/40 truncated |
| Thinking directly reuses Instruct KV | Real runner produced every `direct` case without mapping | 40/40 rows; 11.9% mean score; 10.0% pass; 32/40 truncated |
| Markdown comparison | Public `functional_benchmark_report` CLI regenerated the report from the 160 raw rows | CLI exited successfully; all requested tables and interpretation are present |
| Graph | The report's relative image link was resolved and decoded, then regenerated through the public CLI | PNG is 2860×1228; regenerated pixels are identical |
| Integrity and completeness | Recomputed arm counts, task means, pass rates, missing-case sets, and SHA-256 manifest | 40 rows per arm, no missing cases, all checks passed |

**Acceptance observation:** the requested workflow and artifacts are complete, but the experiment does not establish that one cache path is better. The formal scores tie, and the native reference itself is floor-limited. Mapped has higher continuation-token agreement with native than direct (6.4% vs 3.5%), while direct has three fewer truncations than native; neither difference is an end-task-quality win under this benchmark.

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
