# Best KV-cache transfer result

![Best KV-cache transfer result](best-kv-cache-results.png)

This four-method bar graph presents negative 32-step trajectory KL, making higher values better. On an untouched Qwen3-4B confirmation set, TrustAI prefilling closes 41.4% of the gap between direct cache reuse and exact large-model prefill.

## Files

- `best-kv-cache-results.png`: 2400 × 1500 raster graph
- `best-kv-cache-results.svg`: vector graph
- `CAPTION.md`: separate caption
- `data.json`: recomputed values and source hash
- `generate.py`: deterministic graph source

## Reproduce

```bash
python3 results/best-results-summary-20260817/generate.py
```
