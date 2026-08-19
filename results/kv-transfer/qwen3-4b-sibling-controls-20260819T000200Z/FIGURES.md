# Experiment graphs

These figures are derived from the frozen JSON artifacts. They do not modify the evidence bundle or acceptance decision.

## Overview

![Experiment dashboard](figures/experiment-dashboard.png)

## Recall

![RULER recall](figures/recall.png)

The recall curves are descriptive only. The RULER generation-truncation validity gate failed, so apparent gains must not be interpreted as mapper acceptance.

## Output quality

![LongBench v2 output quality](figures/output-quality.png)

## End-to-end latency

![Time to first token](figures/ttft.png)

## Estimated cost

![Cost per 1,000 requests](figures/cost.png)

Vector SVG versions and the reproducibility manifest are available in [`figures/`](figures/).

Regenerate with:

```bash
python results/kv-transfer/qwen3-4b-sibling-controls-20260819T000200Z/figures/generate_figures.py
```
