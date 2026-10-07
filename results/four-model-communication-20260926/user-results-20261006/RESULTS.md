# Cross-model KV cache transfer — results for 6 October 2026

The mechanism works on a narrow toy task, and preprocessing optimizations reduced latency while preserving identical outputs. **Reliable transfer across the full four-model system has not been demonstrated: 0 of 48 required paths are quality-qualified.** The 48 paths are 12 direct transfers, 24 two-hop paths, and 12 round trips; this count is not an answer-accuracy percentage.

![Measured accuracy, latency, optimization and recent GPU quality](/Users/medha/Desktop/yc/kv_cache/results/four-model-communication-20260926/user-results-20261006/results-overview.png)

- **Historical TinyLlama→Qwen accuracy:** 16/16 exact answers at 91 prefix tokens, then 11/16 at 258, 514 and 1,026 tokens. Native Qwen scored 16/16 at every length. These are repeated probes over eight fixed facts with neutral filler, not a broad natural-language benchmark.
- **Latency in that same experiment:** at 1,026 tokens, native Qwen took a median 2.49 seconds and transferred-cache inference 2.31 seconds. Both models were resident on local MPS. These timings include source prefill and exclude loading, disk and network.
- **Later alignment optimization:** measured latency fell by 7.7%, 5.8% and 21.9% at requested lengths 256, 512 and 1,024, relative to the previous mapped-transfer implementation. All 8,192 checked optimized logit comparisons were identical. This preserved the original long-context errors. It is a fixed-range timing result, not general latency certification or an additional speedup over native Qwen.
- **Recent Qwen3→Granite GPU evaluation:** the selected-layer endpoint was worse on all 64 paired cases. Its mean divergence from native Granite was 6.001 and 6.105 KL, compared with 0.585 and 0.703 for the control endpoint. Lower is better; both remain above the 0.02 reference. KL measures the next-token probability distribution, not the percentage of correct answers. This endpoint comparison changed both layer routing and learned weights, so it does not isolate the cause.

The graphs deliberately keep different hardware, cohorts and metrics in separate panels. A passing source-control test establishes that the receiver depends on the transferred cache; it does not establish that the cache preserves native answer quality.

![Current Qwen3 to Granite transfer mechanism](/Users/medha/Desktop/yc/kv_cache/results/four-model-communication-20260926/user-results-20261006/mechanism.png)

The source model reads the prefix once. We remove its positional rotation from the keys, select source layers, encode their vectors, align the source and receiver token positions, and decode approximate receiver K/V vectors. We then apply the receiver's key rotation and install the resulting cache. The receiver processes only the suffix or question, avoiding its own forward pass over the prefix. The trained translation is approximate; the missing part is preserving enough of the receiver's native behavior.

The mechanism diagram describes the current Qwen3→Granite adapter. The older TinyLlama→Qwen experiment uses a different translator architecture. The two should not be treated as one experiment.

A new **GH200 diagnostic completed in 184 seconds** and passed independent evidence checks. It kept all learned weights fixed and compared the original layer map (A), the selected map with old input statistics (B), and the selected map with recalibrated input statistics (C). Recalibration reduced mean cache error by approximately 97% relative to B, and mean output KL by 46–47%. However, C's output KL remained **8.7–9.8 times A's**, so this repaired only part of the regression.

![Fixed-weight normalization diagnostic on GH200](/Users/medha/Desktop/yc/kv_cache/results/four-model-communication-20260926/user-results-20261006/normalization-diagnostic.png)

This diagnostic used 32 previously exposed TRAIN measurement cases and 32 separate TRAIN calibration cases. It performed no optimizer updates. The intervention also changes the sample used to estimate normalization statistics, including statistics in blocks whose selected source layer did not change. It establishes a conditional normalization effect; it does not establish fresh evaluation quality, a uniquely optimal layer map, or a full explanation of the regression. The source-only transfer, physical source-zero and native-cache parity checks passed. The original Python-version failure and metadata-collector failure remain preserved; the successful GPU run was not repeated.

The next proposed experiment tests fresh initialization fitted separately for each fixed layer map, before committing to more training. It is a proposal, not a running or completed experiment. **The full four-model research remains incomplete.**

Latest evidence: [normalization diagnostic acceptance](/Users/medha/Desktop/yc/kv_cache/results/four-model-communication-20260926/qwen-granite-input-normalization-diagnostic-v1/python310-retry-v1/diagnostic-independent-acceptance-v1.json), [normalization diagnostic PDF](/Users/medha/Desktop/yc/kv_cache/results/four-model-communication-20260926/user-results-20261006/normalization-diagnostic.pdf).

Evidence and exports: [data and source bindings](/Users/medha/Desktop/yc/kv_cache/results/four-model-communication-20260926/user-results-20261006/results-data.json), [independent graph review](/Users/medha/Desktop/yc/kv_cache/results/four-model-communication-20260926/user-results-20261006/graph-independent-review-v1.json), [results PDF](/Users/medha/Desktop/yc/kv_cache/results/four-model-communication-20260926/user-results-20261006/results-overview.pdf), [mechanism PDF](/Users/medha/Desktop/yc/kv_cache/results/four-model-communication-20260926/user-results-20261006/mechanism.pdf).
