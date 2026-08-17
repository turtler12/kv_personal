# Qwen3-30B learned KV transfer versus native prefill

## Decision

**The selected ridge + residual-NN cache achieves prompt-memory parity with native prefill on this small functional suite, but it does not reproduce the native generation trajectory and the residual NN has not shown a meaningful practical gain over static ridge.**

The learned transfer matched native strict score on every case and produced complete expected-answer evidence on 39/40 cases versus 38/40 for native prefill. However, it matched only 17.15% of native continuation tokens on average and exactly reproduced only 2/40 native responses. This is encouraging for preserving useful prompt information, not evidence of interchangeable caches.

## Protocol

- Direction: `Qwen3-30B-A3B-Instruct-2507` to `Qwen3-30B-A3B-Thinking-2507`
- Candidate: standardized FP64 ridge mapper plus rank-8, step-70 rollout residual at scale `0.25`
- Mapper SHA-256: `4dc482e7d0be2d1287407436b521798983567b2ce2230aa24c5cf5a4367eb51b`
- Residual checkpoint SHA-256: `132c367c1127f15036bfa68f79e925ee485a9d6351713a7c269f47e4b25a1312`
- Benchmark: 40 pre-existing cases, five per capability, five cache arms, 200 total generations
- Arms: target-native prefill, direct reuse, static ridge, ridge + residual NN, and no context
- Decoding: greedy, maximum 512 new tokens
- Runtime: BF16, SDPA, two NVIDIA H100 GPUs
- The `KL32 = 0.011208` result came from the separate scale-selection validation set. This functional run tests its practical relevance rather than recomputing KL.

## Main results

| Cache path | Mean answer evidence | Complete evidence | Strict mean | Strict pass | Truncated | First-token agreement | Continuation agreement | Exact native response |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Target native | 95.00% | 95.0% (38/40) | 12.50% | 12.5% (5/40) | 65.0% | n/a | n/a | n/a |
| Ridge + residual NN | **97.50%** | **97.5% (39/40)** | **12.50%** | **12.5% (5/40)** | **62.5%** | 85.0% | 17.15% | 5.0% (2/40) |
| Static ridge | 96.88% | 95.0% (38/40) | 11.88% | 10.0% (4/40) | 67.5% | 87.5% | 16.24% | 5.0% (2/40) |
| Direct reuse | 94.38% | 92.5% (37/40) | 11.88% | 10.0% (4/40) | 72.5% | 90.0% | 17.59% | 5.0% (2/40) |
| No context | 13.13% | 12.5% (5/40) | 0.63% | 0.0% (0/40) | 87.5% | 40.0% | 2.40% | 0.0% |

Answer evidence searches for the expected answer anywhere in the Thinking trace. It is an exploratory recall proxy, not final-answer precision. The no-context arm measures its false-positive floor.

## Learned transfer versus native prefill

- **Strict task score:** identical on all 40 paired cases. Mean delta `0.00` points.
- **Answer evidence:** `+2.50` percentage points for learned transfer, with paired normal 95% interval `[-2.40, +7.40]` points. There was one win, no losses, and 39 ties.
- The only evidence difference was `exact_recall_05`, where the transferred trace contained the requested text and the native trace did not.
- Exact-recall answer evidence was complete on 5/5 cases for transfer versus 4/5 for native. Semantic-recall and needle-retrieval evidence was complete on 5/5 for both.
- Distractor-resistance evidence was complete on 5/5 for both.

There is no metric literally named precision in the earlier suite. The closest exactness proxies are strict task score and distractor resistance. Both tied native here. Strict output scoring is weak for this Thinking model because long reasoning traces caused 25/40 transferred and 26/40 native generations to hit the 512-token limit.

## Does the residual NN matter?

Not yet on functional outcomes. Relative to static ridge, ridge + residual NN improved mean evidence and strict mean score by only `+0.625` percentage points, each from one changed case. The paired 95% interval was `[-0.60, +1.85]` points. It also reduced first-token native agreement from 87.5% to 85.0%, although mean continuation agreement increased from 16.24% to 17.15%.

The lower KL therefore identified a cache that preserves prompt-memory evidence well, but this 40-case run does not establish that the residual NN is practically better than the simpler ridge mapper.

## Interpretation

1. **Prompt-memory signal: pass.** The learned cache retained essentially all measured recall and exactness behavior relative to native prefill.
2. **Native-behavior equivalence: fail.** Low continuation and exact-response agreement show that the generated trajectory is usually different.
3. **Shipping evidence: incomplete.** The suite is small, the evidence measure is post-hoc, and no end-to-end latency or long-prompt-length benchmark was included.

## Recommended next gates

1. Run a larger prospective held-out suite with short, machine-scoreable final answers and a formal precision metric across multiple prompt lengths.
2. Measure end-to-end transfer latency, bandwidth, and memory against native prefill on realistic long prompts. Functional parity only matters if transfer is materially cheaper.
3. Repeat the functional A/B with enough cases to distinguish ridge + NN from static ridge. If the residual remains indistinguishable, ship or optimize the simpler ridge path first.

## Verification

- Remote finalizer completed all 200 rows and verified every frozen artifact checksum.
- Public functional evaluation regenerated the report exactly on the remote host and again locally.
- Public answer-evidence analysis regenerated the report exactly locally.
- Independent stdlib-only analysis reproduced all strict, evidence, category, truncation, and trajectory metrics.
- All 200 rows have unique case-arm keys, identical per-case token hashes across arms, and the expected mapper, checkpoint, step, and scale provenance.
- Analysis script compiled and passed Ruff.

## Acceptance-loop recheck

The original request named "recall and precision," but this suite has no metric called precision. The necessary interpretation was to use expected-answer evidence for recall, and strict output score plus distractor resistance as exactness/precision proxies. Expected-answer evidence is explicitly post-hoc. No claim here treats it as a formal precision measure.

| Requirement | Real-path observation | Conclusion |
|---|---|---|
| Compare learned transfer with normal native prefill | The public GPU runner loaded both pinned 30B checkpoints, generated all five arms for all 40 cases, and emitted `complete: true`, `result_count: 200` | Satisfied |
| Preserve recall | Complete answer evidence was 39/40 for transfer versus 38/40 for native; paired delta `+2.50` points, 95% interval `[-2.40, +7.40]` | Parity signal, not statistically better |
| Preserve exactness/"precision" proxies | Strict scores tied on every case; distractor-resistance evidence was complete on 5/5 for both | No observed regression, not a formal precision result |
| Show benefit from the learned residual | Ridge + NN exceeded static ridge by one partial case, `+0.625` points with 95% interval `[-0.60, +1.85]` | Not demonstrated |
| Behave like native generation | 85% first-token agreement, 17.15% continuation agreement, and 2/40 exact responses | Not satisfied |

The real project acceptance path was exercised again after retrieval: public `functional_benchmark validate` accepted all 40 balanced cases, and public `functional_benchmark evaluate` consumed the 200 production rows and reproduced the committed report byte-for-byte. The public Thinking-evidence CLI also reproduced its report byte-for-byte. This is in addition to the remote runner and finalizer, not a substitute harness.

Edge and integration checks covered duplicate/missing candidate handling, missing continuation tokens, report rendering and missing variants, four-arm resume behavior, residual checkpoint provenance, residual scaling, checkpoint compatibility, split-device cache normalization, cross-device target RoPE, no-double-RoPE behavior, truncation consistency, token identity, and bundle checksums. The focused suite reported `31 passed, 1 skipped`; the skip was a local Transformers-dependent dynamic-cache smoke test because the local environment lacks `transformers`. The completed two-H100 30B runner exercised that real dependency and dynamic cache path directly.

The acceptance loop therefore reports **functional prompt-memory parity, no native-trajectory equivalence, and no demonstrated incremental benefit from the residual NN over ridge**. It does not report that the learned candidate is materially better overall.

## Reproduce analysis

From the repository root:

```bash
python \
  results/kv-transfer/qwen3-30b-r8-alpha025-prompt-memory-20260817T002500Z/independent_analysis.py
```
