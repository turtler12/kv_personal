# Small-model prefill, larger-model answers

**A working Qwen3-8B → Qwen3-32B cache handoff is available at http://127.0.0.1:8765.** The final V4 run passed every predeclared acceptance check and all 23 independent integrity checks. On 512 fresh synthetic operational questions, transferred Qwen3-32B answered 498 correctly, native Qwen3-32B answered 495, and Qwen3-8B alone answered 422. At about 8.3K tokens, complete warmed time to first token was 505 ms transferred versus 1,307 ms native.

This is a **task-trained experimental translator**, not general interchangeability between model caches. An unseen cross-record question probe remains weak: transferred 32B scored 11/64 versus native 32B's 20/64. Both successful and failed experiments are retained.

## What runs

```python
import onetriangle

small = onetriangle.prefill("qwen3-8b", context)
large = onetriangle.transfer(small, "qwen3-32b")
answer = onetriangle.decode(large, query)
```

The OneTriangle-themed UI exposes these three steps, repeated questions against one immutable cache, an explicit native comparison, measured results, and an individual-answer explorer. The Python and browser clients use the same loopback API. [Setup and reproduction](../../demos/onetriangle-transfer/README.md).

Qwen3-8B prefills the full context. A learned translator removes source rotary position encoding, maps source features into the receiver's 64 cache layers, and applies target rotary encoding. Qwen3-32B receives only the query suffix before decoding. Actual model-forward hooks recorded **zero target-prefix forwards** for every mapped quality case. The service never silently substitutes a full native prefill.

The base model weights remain frozen. Only the translator is trained, using answer/EOS cross-entropy, native-teacher KL, and normalized cache reconstruction. Its locally saved FP32 artifact is 2.25 GB; serving folds the map into BF16. Source and target model revisions, data hashes, checkpoint selection, and tensor geometry are saved with the run.

## Fresh held-out quality

V4 uses seed 20261005, 128 fresh documents, and four questions per document. Main generation is greedy with the thinking block explicitly closed, a 32-token output limit, and no truncation. Primary scoring is whitespace-normalized exact answer **plus EOS**; strict raw-text scores were identical.

| Path | Correct / total | Accuracy | 95% document-cluster interval |
| --- | ---: | ---: | ---: |
| 8B alone | 422/512 | 82.42% | 80.27–84.38% |
| Native 32B | 495/512 | 96.68% | 95.12–98.05% |
| 8B prefill → 32B decode | 498/512 | 97.27% | 95.90–98.63% |

The transferred path gains 14.84 percentage points over unadapted 8B alone. Its three-answer lead over native 32B is not evidence of general superiority: the translator received task-specific training, and the intervals overlap. No task-fine-tuned 8B baseline was measured.

The useful distinction appears in **grounded capacity addition**: 8B alone scored 41/128, native 32B 112/128, and transferred 32B 117/128. Owner lookup was 128/128 for all three. For route-to-runbook lookup, 8B/native32B/transferred32B scored 128/127/126 out of 128, so transfer did not improve every category. Identifier copying scored 125/128, 128/128, and 127/128 respectively.

![Quality by task](category-quality.png)

Controls passed: changed rollback revision **128/128**, no-context gold answers **0/128**, same-model generation-token reinjection **8/8**, and repeated immutable-cache generation-token equality **8/8**. The edit control changes the rollback revision; it does not certify every possible document edit.

## Complete latency and reuse

Each length probe uses four documents and three timed repetitions, with counterbalanced arm order. Both native and mapped 32B answered **12/12** identifier queries in every bucket. The contexts append neutral repeated filler; this is an exploratory scaling probe, not broad long-context QA certification. The nominal length settings can be shorter than the original documents, so actual median tokenizer lengths are reported below.

| Actual median tokens | Transferred TTFT | Native 32B TTFT | Native / transferred |
| ---: | ---: | ---: | ---: |
| 1,909 | 158.1 ms | 317.1 ms | 2.01× |
| 3,199 | 216.1 ms | 494.0 ms | 2.29× |
| 8,314 | 504.7 ms | 1,306.9 ms | 2.59× |

TTFT includes small-model prefill, complete learned mapping/copying, receiver-cache cloning, question-suffix processing, and first-token generation. GPU work is synchronized. Loading, HTTP, and SSH transport are excluded. Medians are computed on complete per-request totals; adding separately reported stage medians need not reproduce a total median exactly.

![Complete first-token latency](latency.png)

Cache reuse is real, but its relative benefit shrinks once decoding dominates. On the 8,847-token fanout document, speedup was 1.87× for one answer, 1.38× for four, and 1.12× for sixteen. Both paths answered every query correctly and reused their own prefix cache. This probe repeats the same four questions over one document at each length; it is neither sixteen independent questions nor a concurrent throughput test.

![Native and transferred cache reuse](fanout.png)

The source uses one H100; the receiver is split across two H100s. Both large-model paths use identical receiver placement, BF16 SDPA, and batch size one. Transfer is within one host. These measurements do not establish equal-total-GPU-budget efficiency, production throughput, network handoff speed, or savings under vLLM or another serving engine.

## What the additional experiments taught us

**The earlier failure mattered.** V3 scored 504/512 on its own task test but followed changed revisions in only 110/128 cases, failing its predeclared 90% gate. V4 removed a correlation between service numbers and revisions and added paired revision variants in training. It used fresh development/test data and kept the thresholds unchanged. V3 remains a failed overall run in [RESULTS-v3.md](RESULTS-v3.md); the two test sets are different, so their scores are not a paired improvement estimate.

V4 selected step 512 solely on development accuracy/EOS and then NLL: **64/64**, versus native development 60/64. Its warm start was V3 step 320. The 256-update V4 training job took 764 seconds including its capture/evaluation work; the preceding V3 job took 1,258 seconds. [Frozen V4 manifest](frozen-evaluation-v4.json), [development measurements](training-v4/dev-evaluations.json).

**Recomputing a few native prefix layers did not help the measured development cases.** On a four-document V3 diagnostic, pure transfer and all tested repair budgets scored 16/16, while repairing 1/4/8/16 receiver layers added latency. Actual layer hooks checked that only the requested prefix layers executed. This small probe cannot establish that repair never helps. [Hybrid evidence](hybrid-v3.json).

**New question types remain a limitation.** A separate 32-document probe asks cross-service sums and largest-capacity-owner comparisons, absent from training. Frozen V4 transfer scored **11/64**, 8B alone **10/64**, and native 32B **20/64**. These counts include strict answer-format failures under the closed-thinking contract. The corresponding V3 transfer scored 10/64 on the same probe; V4 was not selected on these results. [V4 raw probe](compositional-v4/compositional.json), [preserved V3 probe](compositional-v3.json).

![Unseen question types](compositional.png)

**Allowing reasoning helps, but does not preserve native reasoning quality.** On the fixed first four documents of the cross-record probe (eight identical questions), closed-thinking source/native32B/transferred32B scored **2/8, 4/8, 0/8**. Allowing a reasoning block with a 1,024-token budget scored **8/8, 8/8, 4/8** respectively. One transferred answer hit the token limit. Median generated tokens grew from 2.5/3/2.5 to 392/354/204.5.

The reasoning score requires exactly one `</think>` delimiter, an exact final answer after it, and EOS; it never searches the reasoning for the expected answer. Whole raw-output exact scores are separately retained (0/8 for each reasoning arm). The thinking prefix, budget (48 → 1,024), and answer extraction intentionally differ, so this is an exploratory mode comparison, not an equal-budget accuracy claim. In particular, this small test shows that native 8B with reasoning can outperform the present transferred 32B state. The SDK and UI expose thinking as an experimental option, defaulting to closed thinking. [Raw reasoning-mode evidence](thinking-v4/thinking.json).

![Reasoning mode on exactly matched questions](thinking-comparison.png)

The initial precision diagnostic and all development curves are also preserved. FP32/BF16 mapper outputs failed similarly in the early pilot, so lowering serving precision was not its principal quality failure. Development panels use distinct datasets and must not be read as a controlled comparison.

## Evidence and reproducibility

- [Independent audit](benchmark-v4/independent-verification.json): recomputed raw scores, deterministic document-cluster intervals, frozen identities/hashes, coverage, token/cache boundaries, EOS, and timing arithmetic. All 23 integrity checks and all frozen acceptance checks pass.
- [Frozen acceptance criteria](ACCEPTANCE.md) and [V4 intervention plan](PLAN-v4.md) were written before their corresponding held-out outcomes.
- [Complete benchmark](benchmark-v4/benchmark.json) and [raw JSONL](benchmark-v4/benchmark-rows.jsonl) retain all 1,925 rows, including failures, controls, timing repeats, and reuse outputs.
- [Runtime versions](runtime-environment.json), [deployed source hashes](runtime-source-manifest-v4.json), [checkpoint manifest](training-v4/best.manifest.json), and [engineering checks](engineering-validation.json) provide reproduction details. The pre-extension SDK source is saved under `runtime-sources-v4/`.
- [Final localhost smoke test](ui-smoke-v4.json) records actual GPU prefill/transfer/decode events, native comparison, optional reasoning, and verified dashboard state.
- [Two-argument SDK smoke test](sdk-default-smoke-v4.json) records the exact requested call shape, omitted-mode mapped transfer, zero target-prefix forwards, exact `12`, EOS, and cleanup of only its two caches.
- [Fresh service check](ralph-fresh-service-check.json) records ready health plus ten artifact downloads that returned HTTP 200 and matched the saved bytes. [Architecture review](architect-completion-review.md) is `CLEAR`; [cleanup review](cleanup-completion-report.md) found no justified source changes.
- All **77 engineering tests passed** after the SDK-default correction and again after the bounded cleanup review; Ruff, Python compilation, and inline UI JavaScript syntax checks passed.
- [Prior repository survey](PRIOR_RESULTS.md) separates task QA, next-token agreement/KL, systems optimizations, and incomplete campaigns. These metrics are not interchangeable.

Full translator weights for V2/V3/V4 are saved locally in their training directories, with verified hashes. Large `.pt` files are ignored by Git; code, datasets, metrics, raw results, PNG/SVG graphs, and reports are saved in this repository directory. The public base-model cache on the pod is memory-backed and disappears when that pod stops.
