# Blog quality graph

`quality_accuracy.png` combines the requested values:

- Native Qwen3-8B: 72.6% HellaSwag and 78.3% PIQA from the original three-arm scorer.
- 32B prefill → ridge → 8B decode: 86.2% HellaSwag and 90.6% PIQA from the residual-v2 scorer.
- Native Qwen3-32B: 86.8% HellaSwag and 91.7% PIQA from the residual-v2 scorer.

The two source scorers are different, so the chart labels the comparison as illustrative rather than paired.

Regenerate both PNG and SVG outputs from `kv_cache` with:

```bash
uv run --project research/kv-transfer --locked python \
  results/prefill_big_decode_small/blog/generate_quality_graph.py
```
