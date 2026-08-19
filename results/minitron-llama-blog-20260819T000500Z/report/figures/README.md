# Four-domain campaign figures

These publication-ready figures visualize the final Llama 4B → 8B KV-transfer campaign across recall, output quality, prefill time, and prefill cost.

## Combined dashboard

![Four-domain dashboard](four-domain-dashboard.png)

SVG: [`four-domain-dashboard.svg`](four-domain-dashboard.svg)

## 1. Recall

![RULER recall](01-recall-ruler.png)

SVG: [`01-recall-ruler.svg`](01-recall-ruler.svg)

The optimized candidate had descriptive exact-set F1 of **0.9291**, compared with **0.8609** for target-native, **0.8569** for direct, and **0.8566** for ridge. Optimized-minus-native was **+0.0682**, with paired bootstrap 95% CI **[+0.0346, +0.1061]**. This result is descriptive only because the frozen RULER validity gate failed due to generation truncation.

## 2. Output quality

![LongBench v2 quality pilot](02-output-quality-longbench.png)

SVG: [`02-output-quality-longbench.svg`](02-output-quality-longbench.svg)

In the 60-item LongBench v2 pilot, target-native scored **25.0%**, direct and optimized scored **16.7%**, and ridge scored **15.0%**. Optimized-minus-native was **−8.33 percentage points**, with paired bootstrap 95% CI **[−21.67, +6.67]**. This pilot did not establish non-inferiority.

## 3. Prefill time

![Prefill TTFT](03-prefill-time-ttft.png)

SVG: [`03-prefill-time-ttft.svg`](03-prefill-time-ttft.svg)

Optimized end-to-end p50 TTFT saved **11.1 ms at 4K**, **49.8 ms at 8K**, and **124.5 ms at 16K** versus target-native. The interpolated optimized latency break-even was approximately **3,085 prefix tokens**.

## 4. Prefill cost

![Prefill cost](04-prefill-cost.png)

SVG: [`04-prefill-cost.svg`](04-prefill-cost.svg)

At the configurable **$3.50 per H100-hour** assumption, optimized active-compute cost was **$0.125 / $0.246 / $0.560 per 1,000 requests** at 4K / 8K / 16K, versus **$0.136 / $0.294 / $0.681** for target-native. The interpolated optimized active-cost break-even was approximately **3,109 prefix tokens**. The second panel separately reports two-GPU reserved-capacity cost.

## Sources and reproduction

- Exact plotted values: [`figure-data.json`](figure-data.json)
- Canonical report: [`../BLOG_RESULTS.md`](../BLOG_RESULTS.md)
- Machine-readable source: [`../campaign-summary.json`](../campaign-summary.json)
- Generator: [`../../reproduction/generate_figures.py`](../../reproduction/generate_figures.py)

From the repository root:

```bash
python results/minitron-llama-blog-20260819T000500Z/reproduction/generate_figures.py \
  --summary results/minitron-llama-blog-20260819T000500Z/report/campaign-summary.json \
  --output-dir results/minitron-llama-blog-20260819T000500Z/report/figures
```

**Campaign conclusion: INCONCLUSIVE.** Timing and cost improve for longer prefixes, but RULER validity failed and the LongBench pilot did not establish output-quality non-inferiority.
