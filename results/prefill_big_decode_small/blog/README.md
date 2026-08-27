# Prefill-big/decode-small blog graphs

The recommended story order and exact claim boundaries are in [`STORYBOARD.md`](STORYBOARD.md).

## Graphs

- `quality_accuracy.png`: requested illustrative quality overview.
- `quality_gap_recovery.png`: paired residual-v2 quality-gap recovery.
- `decode_throughput.png`: measured decode TPS from 1K–16K prefixes.
- `active_compute.png`: measured active GPU-seconds versus native 32B.
- `performance_frontier_16k.png`: combined 16K throughput and compute headline.
- `combined_outcomes.png`: number-first summary combining paired quality lift, 16K decode speed, and 16K active compute.
- `tensor_distances.png`: key/value NRMSE and cosine for unmapped, ridge, and residual caches.
- `residual_teacher_kl.png`: paired slope view of residual-v2 teacher-KL reduction on four frozen windows.

Every graph is also emitted as SVG.

## Requested illustrative quality graph

`quality_accuracy.png` combines these values:

- Native Qwen3-8B: 72.6% HellaSwag and 78.3% PIQA from the original three-arm scorer.
- 32B prefill → ridge → 8B decode: 86.2% HellaSwag and 90.6% PIQA from the residual-v2 scorer.
- Native Qwen3-32B: 86.8% HellaSwag and 91.7% PIQA from the residual-v2 scorer.

The two source scorers are different, so the chart labels the comparison as illustrative rather than paired; use `quality_gap_recovery.png` for the defensible same-scorer quality claim.

Regenerate all PNG and SVG outputs from `kv_cache` with:

```bash
uv run --project research/kv-transfer --locked python \
  results/prefill_big_decode_small/blog/generate_quality_graph.py
uv run --project research/kv-transfer --locked python \
  results/prefill_big_decode_small/blog/generate_blog_graphs.py
```
