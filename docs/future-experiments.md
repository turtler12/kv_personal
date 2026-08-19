# Future KV-cache transfer experiments

This file is the running backlog for experiments that are interesting but are not part of the current committed benchmark campaign.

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
