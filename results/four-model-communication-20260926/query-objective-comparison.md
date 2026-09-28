# Query-objective comparison and bounded next change

## Finding

The successful TinyLlama→Qwen v7/v8 pilot did **not** cycle one factual question per document visit. It supervised all eight factual questions for the selected document in the **same optimizer step**.

The archived helper enumerates every fact found in the unchanged prefix and returns one suffix/answer pair per fact ([v7 `execution-training.py`, lines 17–39](../cross-family-20260925/mps-train-v7-fp16-all-queries/execution-training.py#L17)). It then right-pads all question/answer inputs into one batch and masks labels outside answer-token positions ([lines 42–122](../cross-family-20260925/mps-train-v7-fp16-all-queries/execution-training.py#L42)).

The v7 loop selects one document without replacement, constructs all eight questions, expands the one translated prefix cache to the question batch, computes one batched CE, calls `loss.backward()`, and performs one `optimizer.step()` ([v7 `execution-source.py`, lines 439–473](../cross-family-20260925/mps-train-v7-fp16-all-queries/execution-source.py#L439)). V8 preserves the same update structure ([v8 `execution-source.py`, lines 445–479](../cross-family-20260925/mps-train-v8-lower-lr/execution-source.py#L445)). The CE uses PyTorch's default mean over all non-ignored supervised tokens; the prefix MSE is added once per document.

Both archived configurations explicitly set `all_queries=true`, `train_count=1024`, and `steps=1024` ([v7 config, lines 10–26](../cross-family-20260925/mps-train-v7-fp16-all-queries/config.json#L10), [v8 config, lines 10–26](../cross-family-20260925/mps-train-v8-lower-lr/config.json#L10)). Directly re-running the archived enumerator over the frozen train files produced exactly eight questions for every one of 1,024 documents in each run. The archived coverage files independently record eight supervised questions for every document: [v7 coverage](../cross-family-20260925/mps-train-v7-fp16-all-queries/training-coverage.json) and [v8 coverage](../cross-family-20260925/mps-train-v8-lower-lr/training-coverage.json). Therefore:

- V7: 1,024 optimizer updates, 1,024 distinct document visits, 8,192 supervised question presentations; selected checkpoint step 768.
- V8: another 1,024 optimizer updates from the v7 checkpoint, 1,024 distinct document visits, 8,192 supervised question presentations; selected checkpoint step 512.

The later frozen held-out pilot passed its synthetic eight-record acceptance gates at 187/192 mapped answers ([acceptance report](../cross-family-20260925/mps-heldout-v3/acceptance-report.md)). That is evidence for this exact pilot only. It does not establish that batching all questions caused the result, nor does it certify the present Qwen→Phi route.

## Current mesh objective

The mesh loop instead maintains a visit count and selects exactly one view per case ([`mesh_campaign.py`, lines 991–1010](../../research/router/research/real_kv_transfer/mesh_campaign.py#L991)). For lookup, prose, and relation, `training_query` advances by one record per visit; natural and comparison cases always return the original case ([lines 822–832](../../research/router/research/real_kv_transfer/mesh_campaign.py#L822)). It then constructs one suffix/answer target and performs one CE+KL+MSE backward and optimizer update ([lines 1015–1052](../../research/router/research/real_kv_transfer/mesh_campaign.py#L1015)).

The frozen larger run has 1,536 cases and 6,144 steps, hence four complete visits per case ([run config, lines 7–16 and 42–46](mps-qwen-phi-train-scale-v1-memory1/config.json#L7)). Among its 384 non-comparison exact cases, the prefixes contain 7,128 record facts:

- 129 eight-record cases: 1,032 possible facts; current four visits expose 516 distinct facts.
- 129 sixteen-record cases: 2,064 possible facts; current four visits expose 516 distinct facts.
- 126 thirty-two-record cases: 4,032 possible facts; current four visits expose 504 distinct facts.

Thus the current schedule exposes at most 1,536/7,128 distinct lookup/prose/relation facts, or **21.5%**. This agrees with the independent [training-label audit](training-label-audit.md), which found no question/gold, token-boundary, teacher-pairing, or gradient-detach defect.

The completed functional-span oracle does not support a capacity conclusion: span recovered 0/8 exact, unrestricted full cache recovered 1/8, while native was 8/8; natural paired-native NLL deltas were +0.568 and +0.561 versus mapped +0.692 ([oracle summary, lines 8–54](functional-span-oracle/mps-full-v1/summary.json#L8)). Because the unrestricted comparator also failed, that experiment does not show that widening the mapper is the next justified source-only change.

## Bounded next source-only training change

Use a deterministic **up-to-eight-query objective per frozen prefix and optimizer step**, preserving the 6,144-step schedule, data split, adapter, source captures, online frozen-target supervision, CE/KL/MSE weights, development selection rule, and source-only inference contract.

For lookup, prose, and relation case visit `v`, select the consecutive record window

`start = original_record_index + 8 * (v - 1) mod record_count`

and include the next `min(8, record_count)` records modulo `record_count`. Render every question with the existing fixed category grammar and assert all rendered prefix IDs and geometry equal the original cached prefix. This gives disjoint windows until all records have been visited:

- 8 records: all eight questions on every visit;
- 16 records: visits 1–2 cover all sixteen, visits 3–4 repeat the same two windows;
- 32 records: visits 1–4 cover all thirty-two exactly once.

Keep natural cases unchanged at one 64-token continuation objective. Keep comparison cases at the existing single global-maximum question for this bounded change; creating new ranking tasks would be a separate data intervention and would confound the factual-coverage test.

For `Q` rendered factual questions sharing one prefix, define

`L = mean_q CE_q + kl_weight * mean_q KL(native_teacher_q || mapped_q) + mse_weight * normalized_prefix_MSE`.

Reduce each query's CE and KL over its own supervised answer positions, including EOS, then average queries equally. Apply prefix MSE once. Call `optimizer.step()` once after the complete `Q`-query objective. If a physical batch of eight exceeds memory, split it into deterministic query microbatches, scale each query loss by `1/Q`, accumulate gradients without stepping, add/backpropagate MSE once, clip once, and step once. This is mathematically the same per-prefix objective and avoids changing update count or optimizer state evolution merely to fit memory.

The target-native teacher should compute or load the native prefix cache once per case visit and forward suffixes only. The mapped path should compute one translated prefix when memory allows and expand its cache across the query batch; the microbatch fallback may recompute the mapped prefix graph per query group while accumulating the same normalized loss. Neither path may forward target prefix tokens in mapped inference, and no target-native tensors enter the deployed mapper input.

With the frozen four visits, this raises distinct lookup/prose/relation fact coverage from 1,536/7,128 to **7,128/7,128** without adding documents or optimizer updates. It yields 12,288 factual question presentations across those cases, versus 1,536 currently. Including unchanged comparison and natural objectives, the run contains 16,896 query-level loss items across the same 6,144 optimizer steps.

## Interpretation and stop condition

This is supported as the next bounded experiment because it repairs a measured objective-coverage difference from the successful pilot while leaving architecture and schedule fixed. It remains a hypothesis, not a diagnosis of the observed output collapse. The old and current experiments differ in architecture, data mixture, target supervision, mapper, and receiver size, so the historical result cannot establish causality.

Record per-step query count, selected record keys, unique-fact coverage, query-reduced CE/KL, MSE, memory, and gradient norm. Before a full run, require CPU/tiny-model equality between one physical batch and accumulated query microbatches, plus a worst-prefix memory smoke that does not alter the predeclared objective.

Model-quality certification remains separate. Select checkpoints only with the existing development rule, and evaluate any selected checkpoint through the unchanged source-only held-out controls and acceptance gates. Training coverage, lower training loss, or resemblance to the TinyLlama→Qwen pilot cannot qualify the route.
