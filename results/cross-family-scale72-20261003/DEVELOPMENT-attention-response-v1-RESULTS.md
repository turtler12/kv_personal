# Attention-response v1: faster prefill, quality target still unmet

Llama 3.1 8B → Qwen2.5 72B sparse transfer scores **59/64 (92.19%) at 8K**, versus native Qwen's **64/64**. Median time to the first answer logit is **517.44 ms** versus **2179.67 ms** natively; median paired time saved is **76.26%**. Independent validation confirms **75/79 development gates pass**. This candidate is rejected; **the final set remains unused**.

Update **32** is the selected checkpoint for both quality and timing. It scores **497/512 (97.07%)** on the short-context selector. Checkpoint SHA256: `e3cd9dc2f4485a951609fb607d727861af0faba8d324b62bae9c15416613f3eb`.

## Quality and latency

- **1K:** native 63/64; dense 63/64; sparse 63/64 (98.44%). Median first-logit time: native 252.55 ms, dense 131.78 ms, sparse 129.70 ms. Paired sparse savings 48.67%.
- **2K:** native 63/64; dense 62/64; sparse 62/64 (96.88%). Median first-logit time: native 513.27 ms, dense 188.75 ms, sparse 179.17 ms. Paired sparse savings 65.10%.
- **4K:** native 64/64; dense 62/64; sparse 62/64 (96.88%). Median first-logit time: native 1039.29 ms, dense 327.40 ms, sparse 285.95 ms. Paired sparse savings 72.48%.
- **8K:** native 64/64; dense 58/64; sparse 59/64 (92.19%). Median first-logit time: native 2179.67 ms, dense 679.16 ms, sparse 517.44 ms. Paired sparse savings 76.26%.

![Development quality](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/development-attention-response-v1-quality.png)

![Development latency](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/development-attention-response-v1-latency.png)

## What changed and what failed

Training added a 0.05-weight cosine-distance loss between native and translated attention responses entering Qwen's 80 output projections at answer/EOS positions. Both LMs stayed frozen. The rank-64 residual, original parent, 128-update schedule, CE/cache/neighbor losses, optimizer, precision, placement and evaluation gates remained fixed.

The attention loss decreased, but aggregate sparse correctness stayed **246/256**, the same as neighbor-margin training. At 8K it gained one correct answer; at 2K it lost one. Four unique sparse outputs changed: two rescues and two losses. Dense correctness fell from 246 to 245; swapped-source correctness rose from 244 to 245. The short selector fell from the previous candidate's 500/512 to 497/512. Timing is effectively unchanged; the small cross-run differences are not evidence that this training term speeds inference.

The four failed gates are:

- 8K sparse accuracy is 92.19%, below the fixed 95% minimum.
- The 8K gap from native is 7.81 percentage points, above the five-point maximum.
- Changed-answer swapped-source recall at 4K is 14/16 (87.5%), below 90%.
- Dense/sparse exact output agreement fails for one 8K question across all three repeats: dense answers `purple`; sparse and native answer the correct `black`.

Native/split-native and finite-logit checks pass. Zeroed source and target controls each score 0/256; no-context scores 8/256. The 1K changed-answer swapped-source control now passes. Eight of ten sparse errors return the preceding record's color; this motivates a train-only record-order augmentation test, but does not prove the cause.

## Verification and limits

The independent validator recomputed all 3,840 paired/control rows, all 2,560 selector rows, checkpoint selection, raw output/termination consistency, paired latency, and all 79 gates. Separate CPU audits on the original host checked checkpoint hashes and frozen state, actual tokenization, original/counterfactual answer-and-EOS supervision, stored generated-token decoding, and cache/forward geometry. Checkpoints and frozen inputs stayed on that host.

These are **adaptive synthetic eight-record recall development results**. Each length contains 64 dependent questions from eight shared fact sets. All 1K–8K lengths occur in training. This is neither a fresh-final test nor evidence of general-language capability or extrapolation beyond training length.

Timing has three paired repeats per question and includes fresh Llama prefill, alignment/cache construction, and cold metadata. Native Qwen uses three H100s; transfer uses four. It ends at the first answer logit and excludes model loading and full-answer decoding; it is not an equal-GPU throughput comparison.

The producer omits terminal EOS IDs from saved generated IDs. Recorded termination and trace geometry were verified, but the omitted terminal IDs cannot be recovered. Selector rows also omit per-row checkpoint/stage fields; all ten selector files are hash-bound to the terminal supervisor and verified candidate checkpoints at the product level.

Independent audit SHA256: `265f577b8abe9b749af3d4b6e2f50083d0993d012c0fbe9497685a4cb56b0aa4`.

[Independent audit](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/remote-evidence/attention-response-evaluation-v1/independent-development-validation.json), [raw paired rows](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/remote-evidence/attention-response-evaluation-v1/development/paired-rows.jsonl), [selection](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/remote-evidence/attention-response-evaluation-v1/development/selection.json), [comparison with predecessor](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/remote-evidence/attention-response-v1-vs-neighbor-margin-v1-descriptive-comparison.json), and [next prospective experiment](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/dev-next-iteration-analysis-v12.md). PNG/PDF figures are saved beside this report.
