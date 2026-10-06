# Neighbor-margin v1: speed retained, accuracy unchanged

Llama 3.1 8B → Qwen2.5 72B sparse KV transfer still scores **58/64 (90.63%) at 8K**, versus native Qwen's **64/64**. Median first-answer-logit latency is **517.25 ms** versus **2179.64 ms** natively; paired median time saved is **76.27%**. The candidate fails four of 79 development gates. **Final remains unused.**

The same selected checkpoint, update64, supplies both quality and timing. Its short-context selector scores500/512 (97.66%). Checkpoint SHA256: `430e54a5990af6fefc442e055ff4df9edb6cd4f5a3e66e4151dda93fc2c58ec2`.

## Quality and paired latency

- **1K:** native 63/64; dense and sparse 63/64 (98.44%). Native 252.70 ms; dense 131.83 ms; sparse 129.48 ms. Paired sparse savings 48.71%.
- **2K:** native 63/64; dense and sparse 63/64 (98.44%). Native 513.10 ms; dense 188.77 ms; sparse 178.99 ms. Paired sparse savings 65.10%.
- **4K:** native 64/64; dense and sparse 62/64 (96.88%). Native 1039.37 ms; dense 327.09 ms; sparse 285.87 ms. Paired sparse savings 72.50%.
- **8K:** native 64/64; dense and sparse 58/64 (90.62%). Native 2179.64 ms; dense 678.94 ms; sparse 517.25 ms. Paired sparse savings 76.27%.

![Development quality](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/development-neighbor-margin-v1-quality.png)

![Development latency](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/development-neighbor-margin-v1-latency.png)

## What changed, and what it taught us

This candidate added a fixed first-answer-token margin against the previous record's color, derived only from training data. The margin is1.0 with weight0.1. Both language models remain frozen; only the mapper's rank64 nonlinear residual is trained. The lower learning rate, 128-update schedule, data, cache MSE term, precision, model placement, checkpoint selector and all79 gates stayed unchanged.

Against the preceding lower-LR candidate, all768 dense and768 sparse outputs and all256 swapped-source outputs have identical saved answer IDs and recorded termination flags. The two extra correct selector rows concern one question repeated at512 and1024tokens. They did not yield a gain in paired long-context quality. Some source-zero negative-control outputs changed, while its accuracy remained zero at every length. Cross-run sub-millisecond differences do not establish a training-induced speed improvement.

The four failed gates remain changed-answer swapped-source accuracy at1K and4K,8K sparse accuracy below95%, and the8K gap from native above five percentage points. All finite-logit, negative-control, native/split-native, dense/sparse output-parity and positive8K speed gates pass. The next planned test combines native and translated keys/values separately on the frozen development set to locate sensitivity; it is a diagnostic, not an accepted translator or speed result.

## Scope and verification

These are adaptive **synthetic eight-record recall development results**, not a fresh-final test or evidence of general-language capability. Each length has64questions from eight shared fact sets, so questions are dependent. All1K–8K lengths were represented in adaptation training; this curve does not establish extrapolation beyond training length.

Each primary arm has192timings per length (64questions ×3 paired repetitions). Transfer pays fresh Llama prefill, alignment, translated-cache construction and cold metadata. Native uses three H100s; transfer adds a fourth for Llama and the mapper. Timing ends at the first answer logit and excludes full-answer decoding and model loading. This is not an equal-GPU throughput comparison.

The independent validator recomputed all3840paired/control rows, five512-row selector products, paired timing and every gate. Original-host CPU audits rehashed all five checkpoints, checked frozen state and model placement, retokenized cases and decoded saved outputs. Checkpoints and frozen data stayed on the original host. The producer omits terminal EOS IDs: saved answer IDs, termination flags and cache/forward geometry were checked, but omitted IDs cannot be recovered.

Local validator v1/v2 metadata adapters failed and are preserved. V3 corrects producer field names, distinguishes the inherited evaluator rejection from the newer candidate rejection, binds the recorded schedule hash without transferring its contents, and retains the producer's frozen case order. These fixes changed no experiment data, checkpoint, acceptance gate or outcome.

Independent audit SHA256: `790cb6fea51e93659af0c2a06940b5ab8692ca725f982f4804a876cd516c45e7`.

[Independent audit](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/remote-evidence/neighbor-margin-evaluation-v1/independent-development-validation.json), [raw paired rows](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/remote-evidence/neighbor-margin-evaluation-v1/development/paired-rows.jsonl), [selection](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/remote-evidence/neighbor-margin-evaluation-v1/development/selection.json), and [comparison to predecessor](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/remote-evidence/neighbor-margin-v1-vs-lower-lr-v2-descriptive-comparison.json). PNG/PDF quality and latency figures are saved beside this report.
