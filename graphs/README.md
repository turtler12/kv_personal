# KV-transfer result graphs

- [`qwen3-30b-validation-results.png`](qwen3-30b-validation-results.png): completed candidates on the common frozen 32-sample validation split, shown as KL32 reduction versus ridge-only.
- [`qwen3-4b-feature-ablation-results.png`](qwen3-4b-feature-ablation-results.png): completed six-arm feature ablation with final KL32 uncertainty and gap recovery.
- [`qwen3-30b-functional-results.png`](qwen3-30b-functional-results.png): prompt-memory task score, truncation, and first-token fidelity for all five cache variants.
- [`qwen3-30b-ridge-nn-live-performance.png`](qwen3-30b-ridge-nn-live-performance.png): live campaign dashboard.
- `generate_larger_model_projections.py`: launch-style 8B measured anchor plus
  70B and 405B planning projections. The rendered PNG and JSON sidecar are
  written to `launch_1/larger_model_projections.*`. The figure explicitly uses
  H100-equivalent active compute and does not project quality or wall-clock
  latency.

Generate the larger-model projection from any working directory:

```bash
python /path/to/kv_cache/graphs/generate_larger_model_projections.py \
  --output /path/to/larger_model_projections.png
```

The command prints the PNG and JSON sidecar paths. Parent directories are
created automatically.

Each graph also has an SVG version. `generate_result_graphs.py` renders the three result summaries from the live 30B snapshot and the retained 4B ablation snapshot. The live updater invokes it after every successful refresh, so the 30B validation and functional graphs remain synchronized with experiment artifacts.

Interpretation constraints are printed directly on the figures. Validation candidates are selection results rather than unbiased final estimates. The 4B uncertainty intervals overlap. The functional benchmark has high generation truncation and sparse task success.
