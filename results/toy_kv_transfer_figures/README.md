# Toy KV-transfer performance

![Four-panel toy KV-transfer performance graph](toy_kv_transfer_performance.png)

## Main result

For the default deterministic run (`seed=17`, `α=0.12`), mapping the source cache into the target basis:

- increased target-oracle top-1 agreement from **79.2% (38/48)** to **97.9% (47/48)**;
- reduced changed-layer cache error from **0.1748** to **0.0674**, a **61.4% reduction**;
- reduced target-logit error from **0.1478** to **0.0537**, a **63.7% reduction**.

Across ten seeds at `α=0.12`, mean agreement rose from **81.7%** to **92.7%**. Mapping remained better as perturbation increased, but absolute performance deteriorated. At `α=1.0`, mapped agreement averaged only **57.7%**, showing that the method does not make arbitrarily different models compatible.

## Panels

- **A:** Per-layer target-cache reconstruction in the default run.
- **B:** Mean next-token agreement over five perturbation levels. Bands show the ten-seed minimum and maximum.
- **C:** Default aggregate cache and logit error reductions.
- **D:** Relationship between continuous logit error and discrete target-token agreement across all 50 sweep runs.

## Reproducibility

```bash
uv run --project research/kv-transfer python results/toy_kv_transfer_figures/generate.py
```

Data and artifacts:

- `toy_kv_transfer_sweep.csv`: 50-run source data
- `default_report.json`: exact default-run values
- `toy_kv_transfer_performance.svg`: vector figure
- `generate.py`: deterministic generator
