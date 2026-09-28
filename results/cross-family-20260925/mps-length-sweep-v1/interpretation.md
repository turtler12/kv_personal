# Frozen TinyLlama→Qwen translator: longer-prefix diagnostic

The frozen translator did not preserve answer quality on the longer prompts in this diagnostic. Native Qwen answered all 16 cases correctly at each length. Translation answered 16/16 near 90 tokens and 11/16 at each of the three longer lengths. Translation was faster at the longer lengths under this local, synchronous measurement, with a smaller advantage at 1,024 tokens.

## Measured results

Lengths below are approximate Qwen prefix token counts. Actual median counts were 91, 258, 514, and 1,026. Correctness requires the exact normalized color and EOS termination. Each bucket contains the same 16 base fact/question pairs, extended with neutral filler and balanced filler placements.

- About 90 tokens: native 16/16, mapped 16/16. Median first-logit pipeline: native 274.32 ms, mapped 309.62 ms. Median paired mapped/native ratio 1.12399; median paired difference +30.87 ms.
- About 256 tokens: native 16/16, mapped 11/16. Native 625.83 ms, mapped 530.58 ms. Median paired ratio 0.83640; paired difference −108.75 ms.
- About 512 tokens: native 16/16, mapped 11/16. Native 1,170.77 ms, mapped 997.46 ms. Median paired ratio 0.84448; paired difference −183.40 ms.
- About 1,024 tokens: native 16/16, mapped 11/16. Native 2,494.05 ms, mapped 2,313.63 ms. Median paired ratio 0.92567; paired difference −186.30 ms.

The paired ratios correspond to approximately 12.4% greater latency at 90 tokens, and 16.4%, 15.6%, and 7.4% lower latency at the longer lengths. Ratios use paired per-case measurements; they are not ratios of the separately reported arm medians.

Mapped EOS termination was 16/16, 16/16, 15/16, and 16/16. The 512-token accuracy includes the nonterminating response as incorrect. Native termination was 16/16 throughout. The numerical accuracy drop is descriptive evidence from 16 paired probes, not a population accuracy estimate or a qualification test.

## Source controls

Zeroing source features before translation produced 0/16 correct answers in every bucket. Zeroing translated target-cache content also produced 0/16 throughout. The no-context control scored 2/16 throughout; its prompt differs and its latency is excluded from speed comparisons.

Swapping two source fact values while retaining cache lengths and the question made the receiver answer with the counterfactual value in 16/16, 12/16, 10/16, and 12/16 cases. Across all lengths it followed the new value in 50/64 cases and retained the original answer in 3/64. These controls show source dependence within this diagnostic; they do not certify all transfers or recover the lost accuracy.

## Scaling interpretation

The mapped path includes tokenization and alignment, TinyLlama prefill, inverse RoPE and pooling, the translator and Qwen cache construction, and Qwen's suffix-only first forward. Native uses one fused Qwen prefix-plus-suffix forward.

At 256, 512, and 1,024 tokens, median tokenization/alignment construction costs were approximately 49, 189, and 749 ms. This roughly fourfold growth on doubling length is consistent with the retained dense alignment implementation. At 1,024 tokens, source prefill took about 1,206 ms, cache mapping/construction 161 ms, and the receiver's first suffix forward 158 ms. These are separate stage medians and must not be summed to reconstruct the median outer latency. Dense alignment is an evident optimization target; optimizing it would not by itself establish restored answer quality.

The unchanged translator was trained on the short eight-record task. This experiment shows length sensitivity but does not isolate its cause: contextual source features, positions, and repeated-filler distribution shift can all matter. Broader-length training and a separate held-out evaluation would be needed to test a repair.

## Scope and verification

- Same frozen v8 step-512 checkpoint; no retraining or checkpoint selection.
- Eight facts per document, with neutral filler added before, after, or between records. This does not test more competing facts or natural long documents.
- Maximum audited TinyLlama prefix-plus-suffix length: 1,581 tokens, within its 2,048-token context limit. Longer Qwen contexts cannot be assumed to work with this sender.
- Both models resident on local MPS, with synchronized stage measurements. Model/checkpoint loading, disk loading, and network transfer are excluded. Instrumentation differs from the historical TTFT experiment, so compare arms within this run.
- Four excluded warmup cases; 64 measured cases × six arms = 384 rows. These are 16 base pairs repeated at four lengths, not 64 independent semantic examples.
- Independent verification passed for all rows, EOS/decode extents, fused native and suffix-only cache traces, timing summaries, frozen provenance, DONE, process exit0, and process shutdown.
- Evidence: `length-sweep-rows.jsonl`, `summary.json`, `config.json`, `frozen-protocol.json`, `execution-run.py`, and `../length-sweep-v1/verification.json`. Figure: `length-sweep-v1.png` and `.svg`.

No new route is quality-qualified. The original 187/192 short-context pilot remains unchanged, and none of the four-model mesh routes is certified by this experiment.
