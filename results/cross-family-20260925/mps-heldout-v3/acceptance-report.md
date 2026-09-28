# Cross-family prefill acceptance

Outcome: **pass**

Scope: Eight-record synthetic recall pilot only; this is not evidence for arbitrary language transfer, larger receivers, or acceleration.

Held-out cases: 192

## Gates

- PASS: `heldout_case_count` = 192 (>= 48)
- PASS: `native_accuracy` = 1 (>= 0.95)
- PASS: `mapped_accuracy` = 0.9739583333333334 (>= 0.90)
- PASS: `mapped_native_deficit` = 0.02604166666666663 (native - mapped <= 0.05)
- PASS: `split_native_answer_match` = True (all cases match native)
- PASS: `mapped_no_target_context_prefill` = True (first forward equals target_input_tokens, later forwards equal 1, prefilled=false)
- PASS: `counterfactual_cache_geometry` = True (mapped and wrong_source source/target cache geometry is identical)
- PASS: `no_context_ceiling` = 0.09375 (<= 0.35)
- PASS: `zero_cache_ceiling` = 0 (<= 0.35)
- PASS: `wrong_source_original_ceiling` = 0 (<= 0.35)
- PASS: `wrong_source_counterfactual_accuracy` = 0.9947916666666666 (>= 0.80)
- PASS: `wrong_native_counterfactual_accuracy` = 1 (>= 0.95)

## Measured pilot results

- Accuracy: native=1.000, mapped=0.974, no_context=0.094, zero=0.000.
- Counterfactual accuracy: wrong_source=0.995, wrong_native=1.000.
- Median paired native/mapped TTFT ratio: 0.923.
- No acceleration was observed in the paired pilot TTFT measurements.
