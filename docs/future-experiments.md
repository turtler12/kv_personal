# Future KV-cache transfer experiments

This file is the running backlog for experiments that are interesting but are not part of the current committed benchmark campaign.

## Large-model prefill to small-model decode

### Research question

Can a small model decode from a cache produced by a larger related model while
retaining more prefix understanding than native small-model prefilling?

This reverses the usual cost-saving direction: the large model pays the prefix
cost, then a small model generates the continuation. The primary hypothesis is
that a mapped large-model cache can improve the small decoder on prefix-bound
recall and comprehension relative to native small-model prefill, but cannot
transfer the large model's generation capability. Benefits should therefore be
largest for long, information-dense prefixes followed by long or numerous
small-model continuations. A cold one-shot request is expected to be dominated
by native small-model inference on cost and latency.

### Candidate use cases

- prefill one document once with a strong model, then serve many inexpensive
  queries or continuations with a smaller model;
- offline ingestion followed by latency-sensitive edge or constrained-GPU
  decoding;
- prompt compression where the large model acts as a learned reader;
- tiered serving that falls back to the large model when small-model confidence
  or a transfer compatibility gate fails.

### Model pair and controls

Start with the existing lineage-related pair in the reverse-control config:
`NousResearch/Meta-Llama-3.1-8B` to
`nvidia/Llama-3.1-Minitron-4B-Width-Base`. Reuse identical raw token IDs and
absolute positions. Run these paired arms:

1. `small_native`: small model prefills and decodes, the deployment baseline.
2. `large_native`: large model prefills and decodes, the quality ceiling.
3. `direct`: large model prefills, then its cache is directly adapted or copied
   into the small model where shapes permit.
4. `mapped`: large model prefills, then a frozen learned mapper produces the
   small-model cache.
5. `no_context` and `shuffled_cache`: negative controls proving that the cache
   carries usable prefix information.

Treat the small model's native cache as the tensor/logit mapping target. Treat
small-native task quality, rather than large-native behavior, as the primary
behavioral reference because the decoder remains the small model.

### Staged protocol

**Stage 0: feasibility and leakage controls.** Use the existing doctor, same-model
boundary, token-hash, position, serialization, corruption, and shuffled-cache
checks. Reject the run if the native small-model incremental path does not match
its own full-prefill path.

**Stage 1: cheap mapping screen.** Freeze disjoint train, validation, and test
prefixes before fitting. Compare direct copy, standardized ridge with
`k in {1,2,4}`, and a low-rank residual on the strongest base. Use at least 64
training, 16 validation, and 64 untouched test prompts. Select only on validation
small-native oracle-forced KL32, then report test KL32, top-1 agreement,
free-running agreement, per-layer KV error, and collapse/non-finite rates.

**Stage 2: prefix-usefulness tasks.** Run the functional suite and RULER NIAH at
4K, 8K, 16K, and 32K, balanced across beginning, middle, and end needle
positions. Add reading-comprehension and multi-query document tasks. Report
absolute accuracy, paired mapped-minus-small-native deltas, native-relative and
no-context-floor-normalized retention, hallucination rate, and bootstrap 95%
intervals. Separate factual retrieval from reasoning because better cached
reading need not improve small-decoder reasoning.

**Stage 3: systems and economics.** Measure synchronized p50/p95/p99 for large
prefill, mapping, transfer, cache injection, and small-model time per output
token. Report warm-cache TTFT, cold end-to-end latency, GPU-seconds, peak VRAM,
bytes transferred, and cost. Sweep prefix lengths and output lengths, plus query
fan-out `N in {1,2,4,8,16,64}` when one large-prefilled cache can be reused.
Compute the break-even fan-out against repeated small-native prefills and against
large-native generation.

### Expected benefits and failure modes

Potential benefits are stronger prefix representations, cheap long generation,
amortized large-prefill cost, and separating expensive reading from inexpensive
writing. Risks are mapping information loss, no transfer of large-model reasoning
ability, a larger-than-needed KV cache before conversion, transfer latency,
cross-model tokenizer or positional incompatibility, and worse cold-request
economics. The approach is unattractive for short prompts, short outputs,
one-shot traffic, or tasks whose difficulty lies mainly in autoregressive
reasoning rather than understanding the prefix.

### Promotion rule

Promote only if mapped transfer:

1. beats `small_native` on a predeclared prefix-dependent task metric with a
   paired 95% interval excluding zero, rather than merely matching its logits;
2. remains non-inferior to `small_native` on general generation quality and
   safety slices;
3. materially beats `no_context` and `shuffled_cache` in every critical length
   and position slice;
4. has a measured economic regime, such as long output or cache reuse fan-out,
   where total latency or GPU cost beats the appropriate native baseline; and
5. reproduces across at least three fit seeds on untouched prompts.

If it only approximates `small_native`, reject it for cold serving. It may still
be useful as a cache-reuse mechanism when the large prefill is already sunk.

## Qwen3 direct versus composed size transfer

### Research question

Does routing a Qwen3 cache through an intermediate model make a large size transfer easier?

Compare:

1. **Direct:** `Qwen3-0.6B -> Qwen3-4B`.
2. **Naive composition:** independently trained `0.6B -> 1.7B` and `1.7B -> 4B` mappers applied sequentially.
3. **Composition-aware:** freeze the `0.6B -> 1.7B` mapper, produce projected 1.7B caches, and train the `1.7B -> 4B` mapper on those projected caches rather than native 1.7B caches.
4. **Optional end-to-end composition:** fine-tune both stages jointly against the native 4B cache and output distribution.

The main hypothesis is:

`direct ≈ composition-aware > naive composition`

Composition-aware mapping may win if the intermediate 1.7B representation makes the large transformation easier to learn. Naive composition is expected to suffer from distribution shift because its second mapper was trained on native 1.7B caches but receives imperfect projected caches at inference.

### Fair experimental design

- Use identical training, validation, and untouched test prompts for every method.
- Fit the direct and composed candidates without looking at final benchmark outcomes.
- Match mapper capacity where possible. Otherwise report parameter counts, training compute, and storage explicitly.
- Freeze checkpoints, seeds, token IDs, mapper settings, and selection rules before final evaluation.
- Use native Qwen3-4B prefill as the oracle.
- Preserve `direct`, `no_context`, and `shuffled_cache` controls.
- Report the extra latency, memory traffic, storage, and operational complexity of two-stage mapping.

### Stage 1: cheap fidelity screen

Suggested scale:

- 64 training prompts
- 16 validation prompts
- 64 untouched held-out prompts

Measure against native Qwen3-4B:

- oracle-forced KL32
- first-token top-1 agreement
- free-running continuation agreement
- cache error by layer
- non-finite, collapse, and generation failure rates

Eliminate clearly weak candidates before task-level evaluation.

### Stage 2: RULER recall pilot

Run surviving candidates on NVIDIA RULER NIAH:

- context lengths: 4K and 8K
- tasks: single-key and multivalue
- 20 cases per task-length cell
- 80 unique cases and 160 candidate evaluations for two promoted candidates
- balance needle positions across beginning, middle, and end
- use the official 128-token generation budget

Required arms:

- `target_native`
- direct `0.6B -> 4B`
- naive composition
- composition-aware mapping
- optional end-to-end composition
- `no_context`
- `shuffled_cache`

Report exact-set F1, precision, recall, hallucinations, paired candidate-minus-native deltas, bootstrap confidence intervals, and results by length and position.

### Stage 3: economics

Measure end-to-end TTFT for the direct and composed paths, including:

- source prefill
- first mapping stage
- intermediate cache materialization
- second mapping stage
- device transfer
- target cache injection
- synchronization
- first target token

Report p50/p95 latency, GPU-seconds, transferred bytes, peak memory, cost per 1,000 requests, and break-even prefix length.

### Promotion rule

Promote composition-aware mapping only if:

1. its paired task-quality interval is better than direct mapping;
2. it remains non-inferior to native Qwen3-4B behavior;
3. its advantage appears on RULER, not only tensor error or KL;
4. its additional mapping latency and cost still leave useful savings over native prefill; and
5. the result holds on untouched prompts and critical context-length slices.

Use direct `0.6B -> 4B` as the primary large-gap baseline. Treat composition as an ablation unless its quality improvement clearly exceeds its systems overhead.
