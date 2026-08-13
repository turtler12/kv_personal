# Qwen3 KV-transfer local real-checkpoint report

**Date:** 2026-08-09
**Pair:** `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca` to `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
**Host:** Apple M2 Max, 32 GiB RAM, CPU execution
**Status:** local 50-sequence quality failure; official CUDA latency remains blocked

## What was exercised

The local run used the actual pinned Hugging Face model weights, tokenizers, and
FineWeb-Edu revision. It did not use a mock model or synthetic cache for the
reported cross-model result.

- Verified both model revisions and all pinned dataset revisions upstream.
- Loaded both real checkpoints and checked their 28-layer cache layouts:
  `[batch, 8 KV heads, sequence, 128 head dimension]`.
- Confirmed tokenizer probes, RoPE base `1,000,000`, maximum context `40,960`,
  no sliding window, and compatible cache geometry.
- Exercised the pinned FineWeb-Edu, WikiText-2, HellaSwag, and PIQA streaming
  dataset interfaces and required schemas.
- Reinserted each target model's own cache and observed finite logits with
  maximum absolute boundary-logit errors of approximately `3.1e-5` for the
  0.6B checkpoint and `3.7e-5` for the 1.7B checkpoint on CPU FP32.
- Ran target-cache layer, head, and position negative controls. All three were
  detected after correcting the position control to perturb key/value alignment.
- Ran full configured `k={1,2,4}` fits with 50 FineWeb-Edu documents of 1,024
  tokens, stride 4, for 12,800 calibration samples. The `k=1` layer scoring
  selected the same-index source layer for every target layer.
- Evaluated each mapper's boundary-token decoding on the same 10 disjoint
  128-token FineWeb-Edu prefixes against a full target-prefill oracle.
- Applied a predeclared local minimum-KL policy on 25 separate prefixes, froze
  `k=1`, and then evaluated that mapper on 100 fresh 128-token prefixes with
  deterministic 10,000-resample bootstrap confidence intervals.

## Preliminary ten-prefix mapper-width diagnostic

| Variant | Mean KL from oracle | Mean logit NRMSE | Top-1 agreement |
|---|---:|---:|---:|
| Direct source injection | 8.1879257901 | 0.9727296114 | 0% |
| Mapped `k=1` | **0.3341666249** | **0.3494056284** | **80%** |
| Mapped `k=2` | 4.0868883412 | 0.6812474772 | 20% |
| Mapped `k=4` | 15.4199859134 | 1.5195801497 | 0% |

Only `k=1` met the plan's 80% next-token threshold in this reduced test and it
beat direct injection on both KL and NRMSE. `k=2` improved KL and NRMSE over
direct injection but reached only 20% top-1 agreement. `k=4` was worse than
direct injection. This is evidence that wider maps can overfit or otherwise
degrade at the pilot sample count, not evidence that `k=1` has passed the frozen
selection suite. All-pairs scoring took 62.08 seconds. The `k={1,2,4}` fits took
6.27, 10.19, and 34.42 seconds respectively on CPU. These timings are diagnostic
only and cannot establish the serving latency claim.

The exact metric summary is retained in
[`results/raw/kv_transfer/qwen3_0p6b_to_1p7b_cpu_k_sweep.json`](raw/kv_transfer/qwen3_0p6b_to_1p7b_cpu_k_sweep.json).

## Frozen-width 100-prefix result

The dedicated 25-prefix local selector again chose `k=1`. On 100 fresh prefixes:

| Metric | Direct injection | Frozen mapped `k=1` |
|---|---:|---:|
| Mean KL from oracle | 7.9499 [7.2266, 8.7347] | **0.5157 [0.3371, 0.7583]** |
| Mean logit NRMSE | 1.1548 [1.0812, 1.2331] | **0.3898 [0.3409, 0.4456]** |
| Top-1 agreement | 3% [0%, 7%] | **67% [58%, 76%]** |

Brackets are deterministic 95% percentile-bootstrap intervals with 10,000
resamples. Mapping materially improved all three metrics over direct injection,
but the frozen mapper **failed the predeclared 80% top-1 gate**. Its 95% interval
ended at 76%, so this is not explained by the point estimate alone. The earlier
80% result on ten prefixes was too small to establish the requirement.

The exact split IDs, selection metrics, and held-out intervals are retained in
[`results/raw/kv_transfer/qwen3_0p6b_to_1p7b_cpu_frozen_k1_100.json`](raw/kv_transfer/qwen3_0p6b_to_1p7b_cpu_frozen_k1_100.json).

## Defects found by real-boundary testing

Real checkpoints exposed and drove fixes for issues that deterministic fixtures
did not catch:

1. Qwen3-0.6B explicitly uses `head_dim=128`; it cannot be inferred as
   `hidden_size / num_attention_heads`.
2. The evaluation oracle must execute full target prefill. Target-cache
   reinjection is a separate control and cannot serve as the oracle.
3. Rolling keys and values together is attention-permutation invariant. The
   position negative control now shifts keys while retaining value positions.
4. BF16 RoPE round trips need a bounded normalized-error gate. The real target
   passed with max absolute error `0.25` and NRMSE `0.0004808` under limits of
   `0.5` and `0.001`.
5. FineWeb-Edu needs deterministic pre-tokenization oversampling. A 600-row
   hash-ranked candidate pool contained 156 documents at least 1,024 Qwen tokens
   long, enough for the required 75 train-plus-selection documents.
6. Small-smoke ridge fitting now uses the mathematically equivalent dual solve
   when samples are fewer than features, avoiding an unnecessarily large Gram
   matrix.

## What remains before a POC verdict

This result is not the declared acceptance workflow. It now covers all three
mapper widths, a dedicated local 25-prefix KL selector, and 100 fresh next-token
prefixes. The plan's actual selector also requires prefix NLL, attention cosine,
and GPU mapping time. The official run must still execute the public staged CLI
on one NVIDIA L40S and retain its immutable artifacts for:

- frozen `k` selection using only the declared selection split;
- 50 WikiText-2 continuation chunks;
- 500 HellaSwag and 500 PIQA examples;
- at least 100 next-token comparisons and 50 128-token greedy rollouts;
- CUDA latency at 128, 512, 2,048, and 8,192 tokens with the declared warmups,
  repetitions, and synchronization;
- all quality, task-retention, absolute-latency, and 2x-speedup gates.

The local host has no NVIDIA GPU or CUDA. Existing configured cluster aliases
were checked, but no valid Kerberos ticket or SSH identity was available. No
paid GPU was provisioned without authorization. Follow
[`docs/kv-transfer-poc-runbook.md`](../docs/kv-transfer-poc-runbook.md) on the
specified host to finish the experiment.

## Local verdict

**No-go for the current 50-sequence mapper as an acceptance candidate.** The
full-count real sweep shows that `k=1` materially improves target behavior over
direct injection, but its frozen 67% top-1 agreement misses the required 80% and
the larger maps are worse. Do not enable mapped cross-model caches in TrustRouter
production. An L40S run is still required to measure the remaining task, rollout,
and latency gates, but the current configuration already has a concrete quality
failure that should be improved before treating GPU time as a likely acceptance
run.
