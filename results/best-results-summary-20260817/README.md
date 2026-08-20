# Best KV-cache transfer result

![Best KV-cache transfer result](best-kv-cache-results.png)

The chart shows quality as `-log10(KL32)`, making higher values better. It compares ridge regression, TrustAI prefilling, and native large-model prefill. Native prefill has KL = 0, so its transformed value is infinite and is shown with an upward arrow rather than assigned an arbitrary finite score.

## Evidence boundary

- Quality uses the untouched 20-window Qwen3-4B feature-ablation confirmation set.
- Displayed scores are means over the same paired confirmation windows.
- Native prefill has exact KL = 0 and is represented symbolically rather than with a finite score.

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
