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
