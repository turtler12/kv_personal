# TinyLlama → Qwen length sweep v1

This diagnostic reuses the frozen step-512 v8 translator without training. It
asks whether its existing eight-record box-color behavior survives benign,
semantically irrelevant filler at target-prefix lengths near 90, 256, 512, and
1024 tokens. It does not test 128-record retrieval, establish independent
generalization samples, certify quality, or optimize transfer speed.

The 16 base fact sets are repeated at all four lengths. Queried record position
is balanced, and filler appears before, after, or between records with counts
differing by at most one per bucket. Four separate cases, one per bucket, warm
resident model and shape paths and are excluded from rows and metrics. The seed,
rendered text, actual tokenizer counts, counterfactuals, arm order, original
v8 train/dev/selection bindings, checkpoint hash, model/tokenizer hashes, and
archived implementation hashes are frozen in `protocol.json`.

Run the tokenizer-only audit before requesting a GPU:

```bash
research/kv-transfer/.venv/bin/python \
  results/cross-family-20260925/length-sweep-v1/run.py --audit-only
```

The reviewed GPU launcher can then choose an exclusive output directory:

```bash
research/kv-transfer/.venv/bin/python \
  results/cross-family-20260925/length-sweep-v1/run.py \
  --device mps \
  --output results/cross-family-20260925/mps-length-sweep-v1
```

Each case executes native, mapped, no-context, target-zero, source-zero, and
wrong-source arms in a deterministic block-balanced order. Source-zero clears
aligned source features immediately before the frozen mapper. Target-zero
clears mapper output. Wrong-source swaps two existing record values while both
tokenizers' prefix lengths and the query suffix remain fixed.

Models and translator weights stay resident. Every named GPU stage synchronizes
before and after measurement. Native timing preserves the original fused target
forward over prefix plus suffix. Mapped timing contains tokenization/alignment
construction, source prefill, inverse-RoPE and dense pooling, mapper plus target
RoPE/cache construction, and cached suffix first-forward. The per-row
`instrumented_stage_sum_ms` sums the named stages. The primary per-row
`pipeline_to_first_token_ms` is a separate synchronized outer wall clock from
before tokenization through available first-answer logits, so it also includes
instrumentation and validation gaps between stages. Paired mapped/native
statistics are computed from those per-case outer measurements. Model loading,
checkpoint loading,
disk access, and network access are excluded. No-context uses its original
system-and-question prompt and is explicitly excluded from pipeline comparisons.
These timings are not comparable to historical TTFT measurements.

Mapped and intervention arms assert an already populated target cache and a
suffix-only first receiver forward. All arms use the same question semantics,
eight-token generation limit, and target EOS set. Native and cache-transfer arms
use the frozen question suffix; no-context intentionally uses the original
system-and-question rendering and remains latency-noncomparable. Rows record
original and counterfactual correctness separately and count an answer only
when its exact normalized color is followed by EOS.
