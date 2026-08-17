# Best KV-cache transfer result

![Best KV-cache transfer result](best-kv-cache-results.png)

The left panel shows quality as `-log10(KL32)`, making higher values better. Native prefill has KL = 0, so its transformed value is infinite and is shown with an upward arrow rather than assigned an arbitrary finite score. The right panel uses one line for representative 8K H100 p50 latency and reports the corresponding marginal price per million prefills at `$4/H100-hour`.

## Evidence boundary

- Quality uses the untouched 20-window Qwen3-4B feature-ablation confirmation set.
- Ridge and TrustAI latency use measured integrated transfer timings at an 8,192-token prefix.
- Native latency uses measured full target-model prefill.
- Direct latency uses the measured target boundary phase and excludes source-cache movement.
- Source prefill is treated as sunk work for every transfer method.
- Cost is marginal one-H100 GPU time, not necessarily a cloud invoice.
- Timing is post-hoc for the same ridge plus rank-8 residual architecture, not the feature-ablation checkpoint itself.

## Files

- `best-kv-cache-results.png`: 3200 × 1700 raster figure
- `best-kv-cache-results.svg`: vector figure
- `CAPTION.md`: separate caption
- `data.json`: recomputed values, efficiency assumptions, and source hashes
- `generate.py`: deterministic figure source

## Reproduce

```bash
python3 results/best-results-summary-20260817/generate.py
```
