# Best KV-cache transfer result

![Best KV-cache transfer result](best-kv-cache-results.png)

The chart shows mean 32-step trajectory KL divergence, making lower values better. It compares ridge regression, TrustAI prefilling, and native large-model prefill. Native prefill has KL = 0.

## Evidence boundary

- Quality uses the untouched 20-window Qwen3-4B feature-ablation confirmation set.
- Displayed scores are means over the same paired confirmation windows.
- Native prefill has exact KL = 0.

## Files

- `best-kv-cache-results.png`: 1600 × 900 raster figure
- `../../svg/results/best-results-summary-20260817/best-kv-cache-results.svg`: vector figure
- `trustai-logo.png`: TrustAI wordmark used in the figure
- `CAPTION.md`: separate caption
- `data.json`: recomputed values, efficiency assumptions, and source hashes
- `generate.py`: deterministic figure source

## Reproduce

```bash
python3 results/best-results-summary-20260817/generate.py
```
