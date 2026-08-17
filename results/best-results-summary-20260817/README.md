# Best KV-cache transfer result

![Best KV-cache transfer result](best-kv-cache-results.png)

This simple waterfall graph shows the strongest completed result: on an untouched Qwen3-4B confirmation set, the selected ridge-conditioned rank-8 residual reduced 32-step trajectory KL by 41.4% relative to direct cache reuse and by 11.5% beyond static ridge.

## Files

- `best-kv-cache-results.png`: 2400 × 1500 raster graph
- `best-kv-cache-results.svg`: vector graph
- `CAPTION.md`: separate caption with experimental context
- `data.json`: recomputed values and source hash
- `generate.py`: deterministic graph source

## Reproduce

```bash
python3 results/best-results-summary-20260817/generate.py
```
