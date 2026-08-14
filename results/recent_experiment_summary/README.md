# KV-cache transfer experiments, 13–14 August 2026

![Experiment summary](experiment_summary.png)

## Bottom line

The experiment asked whether Qwen3-1.7B could prefill a prompt, then cheaply
convert its KV cache for Qwen3-4B using one learned linear map per layer. The
answer for this mapper is **no for production**. It retained task performance,
but not model fidelity: next-token agreement was 65% against an 80% gate, and
free generation diverged after 2.45 tokens on average.

## What we tested and why

1. **Controls:** same-model reuse, target-cache reinjection, positions, RoPE,
   layer counts, and heads. These passed, so the cache execution path is real.
2. **Mapper rank:** compare `k=1..24`. Larger `k` helped gradually, but `k=24`
   still missed the fidelity gate.
3. **Causal layer replacement:** swap mapped K, V, or both for exact target
   cache values. No small set fixed the behavior. More than 80% KL recovery
   required replacing 24 of 36 layers.
4. **Numerical conditioning:** standardized FP64 ridge barely changed KL.
5. **More diverse calibration:** four times as many documents, at the same
   128,000-position fit budget, helped modestly but missed the frozen promotion
   threshold.

The two follow-ups used different validation slices and baselines, so each KL
gain should be compared only with its own frozen threshold.

Together these tests point to a context-dependent nonlinear representation
mismatch that accumulates through the upper target layers. A static linear KV
map is too weak, rather than merely under-tuned or numerically unstable.

## Important distinction

The target-recompute result in panel D is a ten-seed **toy-model** experiment.
It showed that exact target-side recomputation can restore fidelity, which
motivated the next real-model protocol. It is not evidence that the real
Qwen3 pair already reaches 100%.

## Next experiment

The frozen follow-up tests mapped lower-layer KV plus a learned hidden-state
boundary and real target suffix recomputation at boundaries 12, 18, and 24.
The quality target is at least 80% next-token agreement and 80% KL-gap recovery.
There is a hard tradeoff: recomputing layers 12–35 is the most promising quality
arm but can save at most 1.5x target-layer work, below the declared 2x target.
The protocol is frozen, but no measurement is reported here.

## Reproduce the graphs

```bash
uv run --project research/kv-transfer python \
  results/recent_experiment_summary/generate.py
```

Numbers are transcribed from `docs/kv-transfer-h100-results.md`,
`results/toy_fix_validation/README.md`, and the frozen anchor protocol in
`configs/kv-transfer/qwen3-1p7b-to-4b-anchor-recompute-protocol.json`; the exact
values and provenance are in `data.json`.
