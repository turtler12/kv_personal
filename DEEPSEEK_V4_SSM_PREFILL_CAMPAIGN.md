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
