# KV-cache formation and cross-model transfer probe

## Purpose

This experiment turns the KV-cache explanation into an executable oracle. It is a
controlled NumPy decoder, not evidence that arbitrary production models can share
caches. It answers four prerequisite questions before spending GPU time:

1. Does prefill plus cached one-token decoding match a full causal forward pass?
2. Are caches exactly reusable where two checkpoints share the embedding and lower
   transformer layers?
3. How wrong is direct reuse after model weights diverge?
4. Can a map fitted only on training prompts improve held-out target-cache and
   next-token errors?

Run the default probe:

```bash
uv run python -m router.research.kv_transfer
```

Machine-readable output:

```bash
uv run python -m router.research.kv_transfer --json
```

The command exits nonzero if a required control fails.

## What the harness computes

For normalized hidden states `H` at every transformer layer, it computes:

```text
Q = H @ Wq
K = RoPE(H @ Wk, position)
V = H @ Wv
attention = softmax(Q @ K.T / sqrt(head_dim) + causal_mask) @ V
```

The cache retains the post-RoPE `K` and the `V` tensors with shape:

```text
[token position, attention head, head dimension]
```

The full model cache is one key/value tensor pair per layer. During one-token
decoding, the new query attends to the stored prefix keys and retrieves the stored
prefix values. The older hidden states are not recomputed.

The controlled source and target checkpoints use the same tokenizer-shaped token
IDs and architecture. Their embedding and first layer are exactly shared. Higher
layers are perturbed. This gives the experiment both a known-compatible region and
a known-incompatible region.

For every layer, the probe removes the known RoPE rotation from keys, then fits
separate affine maps on training prompts:

```text
RoPE^-1(K_target) ~= [RoPE^-1(K_source), 1] @ M_key
V_target ~= [V_source, 1] @ M_value
```

It re-applies the target-position rotation after mapping, then injects the mapped
prefix cache on disjoint test prompts and compares the result with a real
target-model prefill. This assumes source and target passed the positional-alignment
gate below.

## Default deterministic result

With seed `17`, 192 training prompts, 48 held-out prompts, one shared layer, and a
`0.12` checkpoint perturbation, the checked-in implementation reports approximately:

```text
same-model max logit error:       3.2e-15
shared layer direct cache NRMSE:  0.0000
changed layer direct NRMSE:       0.1174, 0.1866, 0.2204
changed layer mapped NRMSE:       0.0000, 0.0849, 0.1174
changed-layer aggregate NRMSE:    0.1748 -> 0.0674
direct target-logit NRMSE:        0.1478
mapped target-logit NRMSE:        0.0537
direct next-token agreement:      79.2%
mapped next-token agreement:      97.9%
```

These values establish that:

- Incremental KV reuse is numerically equivalent inside one checkpoint.
- Exact shared lower layers produce exact reusable cache tensors.
- Equal tensor shapes do not make changed-layer caches compatible.
- A learned map can recover useful structure for deliberately related toy models.

The result does **not** establish that the same map works for independently trained
or proprietary models.

The near-zero mapped error at the first changed layer is a construction control,
not independent evidence. Its input hidden states are identical because all lower
layers are shared, and the toy model's square random projections make the target
key and value projections affine functions of the source projections. The later
layers, held-out target-logit NRMSE, and next-token behavior are the non-circular
diagnostics. Aggregate cache NRMSE excludes exact shared layers so their zeros do
not dilute the result.

The controlled decoder deliberately uses multi-head attention with square key and
value projections. Those projections preserve more recoverable information than
the reduced KV-head projections used by GQA or MQA models, so the affine result can
overestimate transferability. It also evaluates one-token continuation rather than
a long autoregressive rollout, where small cache errors can compound. These are
requirements for the real-checkpoint phase, not assumptions hidden by the probe.

A perturbation sweep provides an additional negative boundary. As the controlled
target moves farther from the source, the affine map still reduces average error,
but absolute next-token agreement degrades:

```text
weight perturbation   direct agreement   mapped agreement
0.05                  93.8%              97.9%
0.12                  79.2%              97.9%
0.30                  52.1%              70.8%
0.70                  16.7%              66.7%
1.00                  14.6%              43.8%
```

Therefore, relative improvement alone is not a production acceptance criterion.
Real pairs need an absolute quality threshold and a latency advantage.

The single default seed is not an uncertainty estimate. Across ten deterministic
checkpoint and held-out prompt seeds at perturbation `0.12`, direct next-token
agreement averaged `83.5%` with a `72.9%` to `93.8%` range, while mapped agreement
averaged `94.0%` with an `87.5%` to `100.0%` range. Mapped agreement dropped by one
of 48 examples on one seed even though continuous target-logit NRMSE improved from
`0.1178` to `0.0463`. For that reason the executable gate requires held-out logit
NRMSE improvement and reports discrete agreement as a noisy diagnostic rather than
requiring per-seed monotonicity.

## Compatibility gates for real checkpoints

Classify each pair before attempting transfer:

| Gate | Requirement | Failure consequence |
|---|---|---|
| Token alignment | Same tokenizer IDs and prefix boundaries | Cache rows no longer refer to the same tokens |
| Positional alignment | Same RoPE form, scaling, and absolute positions | Key rotations are incompatible |
| Shape alignment | Same layer pairing, KV-head count, and head dimension | Tensors cannot be directly injected |
| Weight identity | Exact embedding and layer weights | Only identical layers can be reused exactly |
| Runtime layout | Compatible dtype, quantization, sharding, and cache format | Conversion or resharding is required |
| Held-out oracle | Lower cache error and target-logit divergence | Mapping does not preserve target behavior |
| Economic oracle | Mapping plus transfer is faster than target prefill | Transfer has no serving benefit |

A real-model experiment must use open-weight checkpoints in an inference runtime
that exposes `past_key_values`. Hosted OpenAI and Anthropic APIs expose cached-token
accounting, not raw KV tensors, so they cannot validate tensor transfer.

## Real-model experiment protocol

1. Pin immutable source and target checkpoint revisions.
2. Start with two copies of the same checkpoint as the positive control.
3. Use identical text and verify exact token-ID equality.
4. Capture prefix `past_key_values` for both models at every layer.
5. Confirm target prefill and target cached decoding produce matching logits.
6. Measure direct source-cache injection before fitting anything.
7. Split prompts by document or conversation so prefixes cannot leak across train
   and test sets.
8. Fit per-layer key and value maps only on the training split.
9. Inject mapped held-out caches and measure cache NRMSE, logit KL divergence,
   top-k overlap, perplexity, and task quality.
10. Benchmark mapping, serialization, transfer, and resharding against target
    prefill latency and cost.
11. Reject the method unless all correctness and economic gates pass.

The current environment does not include PyTorch or Transformers, and no vetted
model-artifact integration is available. Therefore this repository deliberately
stops at the deterministic controlled oracle rather than silently downloading an
unpinned checkpoint or claiming unverified real-model transfer.

## Production implication for TrustRouter

Until a real checkpoint pair passes the protocol:

- Reuse raw KV only across replicas of the identical model revision.
- Reuse exact lower-layer caches only when weights and embedding are identical.
- Keep sessions pinned to avoid unnecessary target prefill.
- Treat mapped cross-model caches as research data, never as a transparent
  production optimization.
