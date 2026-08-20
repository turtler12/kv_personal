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
- `generate_model_scale_prefix_projections.py`: transposes the scaling view so
  target parameter count is the x-axis and 8K and 16K prefixes are
  separate color series. Native prefill and TrustAI Source + NN appear together
  on one white-background graph and share the same logarithmic compute scale.
  The 8B points are measured, while 70B and 405B are parameter-linear planning
  projections. Outputs are written to
  `launch_1/model_scale_prefix_projections.*`.

Generate the single-panel model-scale graph from any working directory:

```bash
python /path/to/kv_cache/graphs/generate_model_scale_prefix_projections.py \
  --output /path/to/model_scale_prefix_projections.png
```

The command prints the PNG and JSON sidecar paths. It creates missing parent
directories and rejects non-PNG output paths without leaving partial artifacts.

Generate the larger-model projection from any working directory:

```bash
python /path/to/kv_cache/graphs/generate_larger_model_projections.py \
  --output /path/to/larger_model_projections.png
```

The command prints the PNG and JSON sidecar paths. Parent directories are
created automatically. The output path must end in `.png`.

## Larger-model projection acceptance map

| Requirement | Public evidence | Automated check | Observed result |
|---|---|---|---|
| Use the requested title and remove the identified subtitle/footer copy | PNG title plus blank subtitle and footer bands | Exact embedded-title assertion and pixel checks over the former text regions | Title is `Time (TTFT) and cost saved at scale`; both removed regions contain zero non-black pixels |
| Match the supplied dark, three-panel launch style | `launch_1/larger_model_projections.png` | Image dimensions, black-background coverage, three distinct accent regions, and three open-source gray bars | 2,400×1,350 PNG; >80% black; cyan, orange, green, and all three open-source bars detected |
| Preserve the measured 8B result | PNG first panel and JSON `measured_anchor` | Exact 576.04/700.518 ms anchor and 17.769% savings assertions | 576 ms vs 701 ms and 17.8% rendered; source values round-trip through strict JSON |
| Add larger-model projections | Visible 70B and 405B panels plus JSON rows | Target ordering, projection status, scaling equations, savings, and cost identities | 70B: 81.8% and $4,873/M; 405B: 88.6% and $30,550/M |
| Preserve evidence status outside the simplified panel labels | Embedded PNG metadata and JSON assumptions | Status and assumption assertions across PNG metadata and JSON | 8B status is `measured`; 70B/405B statuses are `projection`; compatibility and quality are unvalidated in the sidecar |
| Be reproducible from `kv_cache` or elsewhere | Documented CLI | Subprocess test from an unrelated working directory with nested output | Repeated isolated runs produced byte-identical PNG and JSON and printed both paths |
| Integrate with the repository runtime | Locked `research/kv-transfer` environment | New suite plus adjacent graph suite under `uv run --locked` | 10 projection tests, 25 top-level tests, and 331 research tests passed |
| Fail safely on unsupported output formats | CLI error with no partial files | Parameterized Python API test and subprocess `.svg` rejection test | CLI exited 2 with a clear `.png` error and created no partial SVG or JSON |
| Work without a display server | Forced Matplotlib `Agg` backend | Backend assertion and locked-environment CLI rendering | Isolated locked-environment render passed with backend `agg` |

The automated checks validate rendering structure, calculations, artifact
contracts, and integration. They do not turn the 70B or 405B estimates into
benchmarks. Compatibility, quality retention, and wall-clock latency require
real runs on those target pairs.

Each graph also has an SVG version. `generate_result_graphs.py` renders the three result summaries from the live 30B snapshot and the retained 4B ablation snapshot. The live updater invokes it after every successful refresh, so the 30B validation and functional graphs remain synchronized with experiment artifacts.

Interpretation constraints are printed directly on the figures. Validation candidates are selection results rather than unbiased final estimates. The 4B uncertainty intervals overlap. The functional benchmark has high generation truncation and sparse task success.
