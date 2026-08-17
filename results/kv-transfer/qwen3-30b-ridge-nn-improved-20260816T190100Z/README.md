# Qwen3-30B improved ridge-residual live performance

This directory tracks the running `qwen3-30b-ridge-nn-improved-20260816T190100Z` campaign.

- [`live-performance.png`](live-performance.png): current graph.
- [`live-performance.svg`](live-performance.svg): vector graph.
- [`live-performance-data.json`](live-performance-data.json): latest machine-readable snapshot.
- [`update_live_performance.py`](update_live_performance.py): read-only remote collector and renderer.
- [`run_campaign.sh`](run_campaign.sh): frozen remote campaign launcher.

Each refresh also saves discoverable copies at
[`graphs/qwen3-30b-ridge-nn-live-performance.png`](../../../graphs/qwen3-30b-ridge-nn-live-performance.png)
and
[`graphs/qwen3-30b-ridge-nn-live-performance.svg`](../../../graphs/qwen3-30b-ridge-nn-live-performance.svg).

The validation panel only compares candidates measured on the same frozen 32-sample split. Grid arms use their best recorded validation checkpoint. Scale-evaluated candidates use their selected residual scale. These are selection results, not unbiased final estimates.

Untouched final-set results are shown in a separate panel when they become available. The updater never compares absolute KL32 across different sample sets.

Refresh once:

```bash
python3 results/kv-transfer/qwen3-30b-ridge-nn-improved-20260816T190100Z/update_live_performance.py
```

Watch until all tracked workflows finish, checking every five minutes:

```bash
python3 results/kv-transfer/qwen3-30b-ridge-nn-improved-20260816T190100Z/update_live_performance.py \
  --watch --interval-seconds 300 --max-hours 48
```

The updater only reads the two experiment hosts over SSH. It writes canonical and top-level graph files atomically so a viewer never sees a partially rendered artifact.
