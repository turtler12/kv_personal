# DeepSeek V4 Learned-Prefill Campaign

**Started:** 2026-09-04 11:03 PDT
**Target:** `deepseek-ai/DeepSeek-V4-Flash-0731`
**Hardware:** 8 × NVIDIA H100 80GB HBM3
**Goal:** reduce *cold first-request* TTFT, not merely warm-prefix reuse, while preserving useful DeepSeek behavior.

## Acceptance contract

A candidate is successful only if it passes all applicable gates:

1. **Cold TTFT:** at least 1.5× faster than a matched uncached target prefill at 8K–16K input.
2. **Quality:** at least 95% exact on deterministic retrieval/copy controls and no material regression on held-out QA judged against the full-context DeepSeek output.
3. **Causality:** quality is measured by multi-token rollout, not hidden-state cosine or teacher-forced MSE alone.
4. **Latency accounting:** include surrogate/compression, transfer, target repair, verification, and serving overhead.
5. **Serving:** exercise the real OpenAI-compatible streaming interface, not only an offline tensor proxy.
6. **Safety:** preserve a verified rollback to the production service. Approximate results must be labeled approximate.

## Baseline system

The live service uses vLLM 0.25.0 with DP4 × TP2 on all eight H100s, FP8 KV, block size 256, expert parallelism, and DSpark greedy width 7. The original service remains the rollback target.

The earlier exact same-target LMCache experiment reduced *warm shared-prefix* TTFT but did not reduce cold first-request prefill. This campaign targets that missing cold path.

## Architecture audit

DeepSeek V4 Flash has 43 layers, hidden size 4096, 64 query heads, one shared KV head, 512-dimensional heads, 256 routed experts with 6 selected per token, FP8 weights, and alternating compressed sparse attention and heavily compressed attention after two sliding-attention layers. The checkpoint is about 167 GiB.

The cache is already highly compressed. Each attention layer projects hidden states to one shared K=V vector, while CSA/HCA layers also maintain learned compressed entries. A learned shortcut therefore cannot safely predict one ordinary KV tensor. It must approximate state across many target layers or compress the prompt before target prefill.

## Hypotheses

### H1: final-hidden-only DeltaNet

A small recurrent model predicts the target's final prompt hidden state from the input. This may produce an early first token, but it cannot support exact subsequent decoding because the 43 target-layer caches are missing. Treat this as a falsification/control arm, not a serving candidate.

### H2: per-layer compressed-state surrogate

A recurrent student predicts each layer's shared K=V and CSA/HCA compressed entries. Train with hidden, cache, router, logit-KL, and rollout losses. This is the most direct learned-cache approach but has the hardest integration and data requirements.

### H3: SSM semantic compressor plus sparse exact anchors

A small SSM selects or summarizes prompt chunks, retains exact head/tail/query-relevant anchors, and sends a shorter prompt through the full DeepSeek target. This is approximate, but it has a simple serving boundary and can lower cold prefill immediately. Reusable compressed prefixes can then use exact same-target LMCache sharing, while DSpark continues to accelerate output verification.

### H4: asynchronous optimistic first token

The SSM emits before target prefill finishes, then the target verifies. This lowers apparent TTFT but is not exact unless the protocol supports retraction. It will not be promoted as an ordinary OpenAI-compatible endpoint.

## Planned stages

| Stage | Experiment | Decision rule |
|---|---|---|
| E00 | Frozen cold target baseline and quality controls | Establish public-interface denominator |
| E01 | Distributed Transformers load and selected teacher-state capture | Continue only if hidden/cache capture is operational |
| E02 | Exact-boundary causal ceiling and final-hidden-only control | Reject direct hidden injection if rollout collapses |
| E03 | Small DeltaNet/SSM student trained with logit-only vs multi-level losses | Promote only on held-out rollout, never cosine alone |
| E04 | Sparse-anchor and prompt-compression sweep | Find Pareto frontier of retained tokens, TTFT, and quality |
| E05 | Combine best cold path with DSpark and optional exact LMCache reuse | Measure full end-to-end latency |
| E06 | Held-out public-interface confirmation, concurrency, failures, rollback | Promotion decision |

## Experiment log

### E00: live architecture and resource audit

- Production health and model-list interfaces passed.
- All H100s hold approximately 74.9–76.9 GiB while the DP4 × TP2 target is resident.
- No auxiliary student can be added without changing topology or target memory utilization.
- The checkpoint and tokenizer are fully cached locally. Transformers exposes hidden-state, router-logit, and custom DeepSeek V4 cache objects, so an offline teacher-capture attempt is technically possible after a controlled service stop.
- Production rollback is the frozen original systemd service used in the prior KV-transfer campaign.

**Next:** run a rollback-protected distributed Transformers smoke load. If unsupported, pivot teacher capture to a patched vLLM worker path or directly to prompt-compression distillation through the public logits interface.

### E01: distributed teacher-state capture

Six rollback-protected attempts established the integration boundary:

1. The stock vLLM image loaded all 1,736 checkpoint tensors across eight H100s,
   then failed because Transformers' fine-grained FP8 path required
   `kernels==0.15.2`.
2. A reproducible probe image with that package again loaded the full checkpoint,
   then failed because DeepGEMM kernel version 2 was absent.
3. Preloading the default DeepGEMM artifact was insufficient. Transformers asks
   for the version-2 artifact specifically, and offline version resolution failed.
4. A corrected image contained the exact version-2 DeepGEMM artifact, but the
   production model-cache mount hid it and was read-only.
5. A writable shared kernel cache reached the first FP8 projection, where the
   DeepGEMM path rejected the scale-factor layout.
6. Forcing the documented Triton FP8 linear fallback completed a real forward
   pass across all eight H100s. It captured all 44 hidden-state boundaries and
   40 router-logit tensors from a seven-token prompt. Six selected hidden vectors
   and cryptographic digests were persisted. The forward returned no
   `past_key_values`, despite `use_cache=True`.

Every attempt restored the original production model. Both `/health` and
`/v1/models` passed after the successful capture and after every failed attempt.

The full checkpoint consistently loads in about 45 seconds. Hidden-state teacher
capture is therefore operational. Generic target-cache supervision is not
available from this public Transformers forward: DeepSeek V4's heterogeneous
CSA/HCA serving state is constructed inside the optimized runtime rather than
returned as ordinary KV. This closes E01 with a deliberate pivot. We will train
the DeltaNet as a query-aware semantic selector and pass selected original text
through the target's native cache construction, rather than pretending that a
final hidden vector is an authoritative target cache.

### E04a: sparse exact text anchors through the live endpoint

We generated a held-out 16-case LongBench slice from `hotpotqa`, `2wikimqa`,
`multifieldqa_en`, and `passage_retrieval_en` at offsets not used for selector
training. Each full prompt was paired with BM25-selected original text chunks.
Every request used a unique cache salt and the production OpenAI-compatible SSE
endpoint, so the result measures cold prefill rather than prefix-cache reuse.

| Retained prompt tokens, median | TTFT speedup, paired median | Wall speedup, paired median | Full F1 | Compressed F1 |
|---:|---:|---:|---:|---:|
| 14.0% | 2.379× | 2.172× | 0.434 | 0.399 |
| 26.9% | 1.957× | 1.836× | 0.502 | 0.522 |
| 53.8% | 1.763× | 1.626× | 0.434 | 0.593 |

The 26.9% arm was promoted to a three-repetition confirmation. Across 48 paired
rows it retained 26.9% of prompt tokens, reduced median TTFT by **2.187×** and
median wall latency by **2.040×**, and increased mean normalized token F1 from
0.454 to 0.547. It contained an accepted reference on 22/48 compressed rows
versus 16/48 full rows. Full and compressed outputs were byte-identical on
31/48 rows.

This is a successful *approximate cold-prefill* result, not literal cross-model
KV synthesis. The current best path transfers selected exact prompt information
through the target's normal prefill boundary. DSpark width 7 then accelerates
target-authoritative output decoding. Exact same-target LMCache can still share
the resulting prefix across workers on reuse, but was intentionally disabled by
unique salts for this cold test.

The result clears the latency gate and shows no aggregate held-out QA regression.
It does not yet clear the 95% exact deterministic-control gate. In particular,
`passage_retrieval_en` exposed an instruction mismatch: both full and compressed
prompts often returned paragraph content instead of the requested paragraph ID.
The next acceptance run therefore needs task-specific LongBench formatting and
a dedicated copy/retrieval control where the full target itself passes.

That dedicated control now passes. We generated 20 seeded 65.6K-character
ledger contexts, placed one unique record/value pair at a different interior
position in each context, and verified before serving that BM25 retained every
answer-bearing chunk. Through the real cold SSE path, the full and compressed
arms both returned the exact expected value on **20/20** cases. At 25.3% median
prompt tokens, compression improved median TTFT by **3.012×** and wall latency by
**2.772×**. This clears the deterministic 95% gate without using a warm cache.

**Next:** compare the trained DeltaNet selector and a BM25+DeltaNet union against
the 26.9% control, then run task-correct deterministic controls and concurrent
SSE confirmation. Promote only if selection overhead remains included and the
quality gate holds.

### E03/E04b: trained DeltaNet selector and rank fusion

A real delta-rule recurrent selector was trained on 256 LongBench rows disjoint
from the 16-row endpoint set. It scans 64-token chunks with a 64-dimensional
fast-weight state, reconstructs selected original text, and is supervised on
answer-bearing chunks. Three model/chunk configurations were screened. The best
held-out answer-chunk recall was 0.80; the alternatives reached 0.70 and 0.50.

At a matched 25% budget, pure DeltaNet retained an answer-bearing chunk on 8/10
eligible held-out rows. BM25 and BM25+DeltaNet rank fusion retained 10/10. The
live pure-DeltaNet arm was rejected: including its 39.4 ms median selector cost,
it improved TTFT by 1.928× but reduced mean F1 from 0.439 to 0.284.

A 50/50 rank fusion retained 26.1% of prompt tokens. Across 48 repeated live SSE
pairs, including its 52.8 ms median selector cost, it improved effective TTFT by
1.890× and wall latency by 1.704×. Mean F1 increased from 0.450 to 0.487. This is
a viable learned hybrid, but pure BM25 remains the Pareto leader because it is
faster and reached higher F1. The experiment therefore rejects the assumption
that adding a randomly initialized, lightly supervised DeltaNet must help. A
larger pretrained semantic state model would need to beat the lexical control
before promotion.

### E05a: interaction with target-native KV reuse and DSpark

The production target already uses DSpark width 7 for speculative output. We
measured how cold sparse selection composes with its exact native prefix cache on
a 65.6K-character copy control. All outputs remained exact.

| Path | Median TTFT | Exact |
|---|---:|---:|
| Full prompt, cold unique salt | 785.04 ms | 8/8 |
| 25% sparse prompt, cold unique salt | 268.61 ms | 8/8 |
| Full prompt, all four DP caches primed | 144.93 ms | 16/16 |
| 25% sparse prompt, all four DP caches primed | 98.33 ms | 16/16 |

Cold sparse selection alone is 2.92× faster. Sparse selection plus a same-target
KV hit is **7.98× faster** than the cold full prompt. This does not claim that a
new prefix avoided prefill: the first compressed request still constructs the
target cache. Exact KV reuse only removes that work on later matching prefixes.
The earlier LMCache campaign showed that the same target cache can move between
DP ranks, but its independent cache-server restart behavior was unsafe, so the
current accepted stack keeps local prefix caching and does not re-enable LMCache.

### E04c: task-correct repeated confirmation

The initial LongBench prompt omitted an instruction that is implicit in
`passage_retrieval_en`. We fixed the prompt to require `Paragraph N`, added a
regression test, and repeated all 16 held-out cases three times through the live
streaming endpoint. All 48 full/compressed pairs completed successfully.

| Metric | Full prompt | 25% BM25 sparse prompt |
|---|---:|---:|
| Mean normalized token F1 | 0.686 | **0.773** |
| Contains an accepted reference | 27/48 | **33/48** |
| Median TTFT | 596.95 ms | 211.73 ms |
| Median wall latency | 601.47 ms | 240.49 ms |
| Median prompt-token ratio | 100% | 26.9% |

The selector itself was measured separately on the production host over 480
complete chunking, scoring, selection, and reconstruction samples. Its median
latency was 3.59 ms, p95 was 7.81 ms, and maximum was 8.91 ms. Adding the median
selector cost to every compressed request still gives a **2.680× paired-median
TTFT speedup** and **2.546× paired-median wall speedup**. Mean F1 improves by
0.088 rather than regressing.

The per-dataset quality result is also directionally consistent: compressed F1
was 0.750 versus 0.500 on `2wikimqa`, tied at 0.700 on `hotpotqa`, 0.644 versus
0.543 on `multifieldqa_en`, and tied at 1.000 on task-correct
`passage_retrieval_en`. This is approximate context selection, but every output
token is still generated by the production DeepSeek target with DSpark width 7.

### E06: concurrency, edge cases, and final promotion decision

We added matched-arm concurrency to the public SSE benchmark. It runs all full
requests as one load-equivalent batch and all compressed requests as another, so
the arms do not interfere with each other. At concurrency 8, the live eight-H100
service completed all 16 task-correct cases in both arms:

| Metric at C8 | Full prompt | 25% sparse prompt |
|---|---:|---:|
| TTFT p50 | 1,789.77 ms | **652.11 ms** |
| TTFT p95 | 2,392.70 ms | **883.76 ms** |
| Wall p50 | 2,204.33 ms | **936.98 ms** |
| Mean normalized token F1 | 0.684 | **0.772** |
| Contains an accepted reference | 9/16 | **11/16** |

Including the measured per-case selector latency, paired-median speedup is
**2.280× for TTFT** and **2.329× for wall latency**. There were no request
failures. A malformed OpenAI request returned HTTP 400 and the health endpoint
remained healthy afterward. Both the model and gateway services remained active.

The only two selector-adjusted TTFT regressions among 48 repeated serial pairs
were short prompts with 1,754 and 2,170 full prompt tokens. A conservative
4,000-token activation threshold produced 42/42 wins in this evidence, with a
2.797× paired-median speedup and a minimum 1.051× speedup. At 8,000 tokens it
produced 30/30 wins, 2.995× median speedup, and at least 1.897× speedup. The
candidate should therefore be opt-in for retrieval-style prompts and bypass
compression below 4,000 tokens.

## Final result

The promoted research candidate is **query-aware 25% sparse exact-text prefill,
DeepSeek-native cache construction, local exact target-prefix reuse, and DSpark
width 7 target decoding**. It succeeds on the user's cold-TTFT goal:

- repeated held-out serial: **2.680× TTFT** and **2.546× wall** speedup after
  selector overhead, with mean F1 improving from 0.686 to 0.773;
- concurrency 8: **2.280× TTFT** and **2.329× wall** speedup, with mean F1
  improving from 0.684 to 0.772;
- deterministic copy controls: **20/20 exact** in both arms and 3.012× cold TTFT;
- exact repeat path: sparse selection plus native prefix-cache hit is **7.984×
  faster** than a cold full prompt, with 16/16 exact warm outputs.

This is not cross-model KV synthesis. The learned DeltaNet arm was tested and
rejected because it lost quality. The earlier LMCache arm proved exact same-target
cross-rank KV transfer but was not promoted because independent cache-server
restart recovery was unsafe. DFlash was not used because no target-matched
DeepSeek DFlash checkpoint exists; DSpark is the model's attached speculative
decoder and remains enabled. The production service was not changed by this
research campaign and is healthy on its original configuration.

Reproducible raw data, a machine-readable summary, and PNG/SVG figures are under
`results/deepseek-v4-ssm-prefill-20260904/`.

## Acceptance traceability

This table reruns the acceptance contract over the whole result, including the
earlier rejected branches rather than only the final candidate.

| Requirement | Whole-result check | Observed result |
|---|---|---|
| Cold TTFT ≥1.5× | 48 serial task-correct pairs and 16 C8 pairs, all with unique cache salts | Pass: 2.680× serial and 2.280× C8 after selector overhead |
| Deterministic quality ≥95% | 20 seeded interior-record copy controls through the public endpoint | Pass: full 20/20 and sparse 20/20 exact |
| No held-out QA regression | Three repetitions over 16 task-correct LongBench cases | Pass: mean F1 0.686 → 0.773; reference containment 27/48 → 33/48 |
| Multi-token causal behavior | Real target rollouts through streaming chat, not hidden cosine or teacher-forced loss | Pass for promoted path; pure DeltaNet rejected after F1 fell 0.439 → 0.284 |
| Complete latency accounting | Target TTFT/wall plus separately measured chunking, BM25 scoring, selection, and reconstruction | Pass: selector p50 3.59 ms, p95 7.81 ms, maximum 8.91 ms included in reported speedups |
| Real serving boundary | OpenAI-compatible SSE endpoint on the resident DP4 × TP2 eight-H100 service | Pass: 48/48 serial pairs and 16/16 C8 pairs completed |
| Concurrency and tail behavior | Matched full-arm and compressed-arm C8 batches | Pass: p50 1,789.77 → 652.11 ms; p95 2,392.70 → 883.76 ms |
| Short-prompt edge case | Stratify all repeated pairs by full prompt length | Conditional pass: route only at ≥4,000 tokens; 42/42 wins above threshold |
| Failure recovery | Malformed request followed by health check | Pass: HTTP 400, then healthy model and gateway |
| Exact cache semantics | Cold/warm deterministic control with target-native cache | Pass: all outputs exact; 7.984× is explicitly full-cold versus sparse-warm |
| Cross-rank KV safety | Earlier LMCache exactness plus independent restart test | Not promoted: exact transfer worked, but restart recovery was unsafe |
| Learned recurrent selector | Pure DeltaNet and BM25+DeltaNet live endpoint arms | Pure model rejected; hybrid viable but Pareto-dominated by BM25 |
| Target-matched parallel decoder | Check available DeepSeek-native and DFlash mechanisms | DSpark width 7 retained; DFlash excluded because no compatible checkpoint exists |
| Production rollback | Post-experiment `/health`, `/v1/models`, service state, and speculative config | Pass: original DeepSeek V4 Flash + DSpark-7 service remained active |

Changed public outputs were also exercised end to end: the task-specific case
generator passed its focused tests, the concurrent benchmark passed serial,
batching, failure-association, and CLI tests, the analysis script regenerated the
machine-readable summary and all eight PNG/SVG artifacts from committed raw data,
and whitespace/syntax checks passed on the complete campaign commit.

## Established LongBench v2 pilot

We additionally ran the pinned public `THUDM/LongBench-v2` 60-item pilot at
revision `2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9`. This is a harder,
multiple-choice benchmark covering all six official task categories. Each full
prompt was matched with a 25% BM25 evidence selection. Both arms used the real
DeepSeek V4 Flash streaming endpoint at concurrency 8 with unique cache salts.

| Metric | Full prompt | BM25 sparse prompt |
|---|---:|---:|
| Accuracy | 31/60 (51.7%) | 31/60 (51.7%) |
| Median prompt-token ratio | 100% | 26.3% |
| Median TTFT | 5,425.86 ms | 1,588.94 ms |
| Median wall latency | 6,204.24 ms | 2,074.66 ms |
| Successful requests | 60/60 | 60/60 |

The paired median TTFT speedup was **3.243×**. Answers agreed on 42/60 items.
Five items were correct only with full context and five only with BM25, so the
aggregate retention was exactly 100% but the methods are not interchangeable on
individual questions. The paired-bootstrap 95% interval for the accuracy change
was -10 to +10 percentage points. Category slices were mostly tied; BM25 gained
one code-repository item and lost one long-dialogue item. This supports BM25 as
a latency-quality tradeoff, not a universal quality-preserving transformation.
The raw result is
`results/deepseek-v4-ssm-prefill-20260904/raw/longbench-v2-60-bm25-20260905.json`.
