# Record-order candidate: modest recall improvement, quality gates still unmet

Llama 3.1 8B → Qwen2.5 72B sparse transfer scores **60/64 (93.75%) at 8K**, versus native Qwen's **64/64**. Median time to the first answer logit is **517.23 ms** versus **2180.14 ms** natively; median paired time saved is **76.27%**. Independent validation confirms **76/79 development gates pass**. This candidate is rejected; **the final set remains unused**.

Training candidate `record-order-v1` was evaluated by runtime version `record-order-evaluation-v2`. Update **96** is the selected checkpoint for both quality and timing, scoring **496/512 (96.88%)** on the frozen short-context selector. Checkpoint SHA256: `2e16f0065f202ba82d1e156daa96f7f8fb7047d2922de39681c1507bace73200`.

## Quality and latency

- **1K:** native 63/64; dense 63/64; sparse 63/64 (98.44%). Median first-logit time: native 252.30 ms, dense 131.64 ms, sparse 129.43 ms. Paired sparse savings 48.71%.
- **2K:** native 63/64; dense 64/64; sparse 64/64 (100.00%). Median first-logit time: native 513.22 ms, dense 188.34 ms, sparse 178.72 ms. Paired sparse savings 65.15%.
- **4K:** native 64/64; dense 61/64; sparse 61/64 (95.31%). Median first-logit time: native 1039.21 ms, dense 326.85 ms, sparse 285.80 ms. Paired sparse savings 72.49%.
- **8K:** native 64/64; dense 60/64; sparse 60/64 (93.75%). Median first-logit time: native 2180.14 ms, dense 679.05 ms, sparse 517.23 ms. Paired sparse savings 76.27%.

![Development quality](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/development-record-order-v2-quality.png)

![Development latency](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/development-record-order-v2-latency.png)

## What changed and what failed

The mapper was trained on each original/counterfactual context and one fixed permutation of each. The permutation changes all eight record positions and removes every original directed adjacent pair. Only training identities determine it. Four contexts receive equal loss weights, with the same 128-update schedule, parent, learning rate, CE/cache-MSE/neighbor-margin losses, rank-64 residual, precision, placement, and frozen language models. There is no attention-response term. This approximately doubles context exposure and training compute versus the neighbor-margin recipe; no matched-compute control isolates the effect of record order.

Aggregate sparse correctness improves from **246/256 to 248/256** versus both the neighbor-margin and attention-response candidates. Relative to attention-response, 2K gains two correct answers, 4K loses one, and 8K gains one. Dense and sparse now produce identical saved answer tokens and recorded termination across all 256 cases and three repeats. The selector's 496/512 is below attention-response's 497/512 and neighbor-margin's 500/512. The inference path is unchanged; small cross-run timing differences are not evidence that this training change accelerates inference.

The three failed gates are:

- 8K sparse accuracy is **93.75%**, below the fixed **95%** minimum.
- The 8K gap from native is **6.25 percentage points**, above the **five-point** maximum.
- On changed-answer swapped-source cases at 4K, recall is **14/16 (87.5%)**, below **90%**.

Native/split-native and finite-logit checks pass. Zeroed-source and zeroed-target controls each score 0/256; no-context scores 8/256. At 4K the changed-answer subset fails even though the aggregate counterfactual accuracy passes. All failed outcomes and the frozen gates are preserved.

## Verification and limits

The strict independent validator recomputed all **3,840 paired/control rows**, **2,560 selector rows**, checkpoint selection, exact saved answer tokens/termination, complete pair geometry, paired latency, and all **79 gates**. Original-host CPU audits checked actual tokenization and answer/EOS supervision, checkpoint hashes and frozen state, record permutations, private-input hashes, generated-token decoding and forward/cache geometry. All 15 CPU proof/receipt files and 20 evaluation result artifacts were retrieved. Private checkpoint tensors and frozen inputs stayed on the original host.

An evaluation-v1 CPU preflight failed because the trainer could not import a sibling helper. The runtime-only v2 loader repair preserved training, precision, checkpoints, all data, selection and scientific criteria. The failed preflight and its hashes are retained, and both the evaluator and independent audit bind that history. It did not run GPU evaluation or access final data.

These are **adaptive synthetic eight-record recall development results**. Each length has 64 dependent questions from eight shared fact sets. All 1K–8K lengths occur in training. This does not establish general-language capability, extrapolation beyond trained lengths, or fresh-final performance. Multiple candidates have used this development set; it remains selection evidence.

Latency has three balanced paired repeats per question and includes cold metadata preparation, fresh Llama prefill and translated-cache construction. Native Qwen uses **three H100s**, while transfer uses **four H100s**, with the same Qwen placement and precision. The endpoint is the first answer logit; model loading and full-answer decoding are excluded. This is not an equal-GPU throughput result. The plotted values are descriptive medians without confidence bands; the questions are not independent replicates.

The producer omits terminal EOS IDs from saved generated IDs. Recorded termination and forward/cache geometry were checked, but omitted terminal IDs cannot be recovered. Selector rows omit per-row checkpoint/stage fields; all ten selector products are bound to verified checkpoints and terminal supervisor evidence at the file level.

## Next diagnostic

A CPU-only alignment-identifiability audit is being prepared before choosing the next training change. It will check whether distinct target tokens receive identical aligned mapper inputs and whether overlapping source states end before or after the target token, across all training/development contexts, including both successes and failures. This is a structural hypothesis, not an established explanation of the remaining errors. It changes no model, selector, evaluation threshold, or final data.

Independent audit SHA256: `1ef88650fffb6849da27e15b02c78a8de4386e4be36278ada97f6cb1035e3f88`.

[Independent audit](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/remote-evidence/record-order-evaluation-v2/independent-development-validation.json), [raw paired rows](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/remote-evidence/record-order-evaluation-v2/development/paired-rows.jsonl), [selection](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/remote-evidence/record-order-evaluation-v2/development/selection.json), [training plan](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/dev-next-iteration-analysis-v12.md), and [preserved runtime repair](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/RUNTIME-REPAIR-record-order-evaluation-v2.md). PNG/PDF figures are saved beside this report and were visually checked, including PDF renders.
