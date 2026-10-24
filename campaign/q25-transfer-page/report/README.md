# Q25 transfer report generator

CPU-only join and rendering for the Q25 full quality analysis and transfer timing campaign. It never runs models or CUDA.

```bash
python campaign/q25-transfer-page/report/generate.py \
  --quality results/q25-full.json \
  --performance results/q25-transfer-page.summary.json \
  --context-quality results/context-quality.summary.json \
  --hidden-states results/hidden/summary.json \
  --output-dir results/report
```

`--quality` accepts the q25-full `.json` or `.csv`. Context-quality and hidden-state summaries are optional. Output includes deterministic, sorted `web-data.json` for trytrust.ai plus PNG and PDF figures for TTFT/quality frontier, latency/quality, transfer phases, context TTFT, benchmark profile, native model-size quality, memory scaling, and decode throughput. `hidden_diagnostics` is emitted only when that input is supplied.

The JSON preserves unavailable points rather than interpolating them. Skips mentioning out-of-memory are labeled `oom`; absent matrix cells are labeled `missing`. Negative scores and paired deltas are retained with `negative: true`. Cold end-to-end TTFT and sunk-source TTFT have separate fields and definitions.
