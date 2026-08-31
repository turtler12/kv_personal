# Qwen3 latency versus quality

## Result

For the five dense Qwen3 base models, latency is **convex rather than linear**. A two-parameter exponential fit describes the observed raw latency better than a straight line:

| Fit | Equation | Raw-latency R² | Raw RMSE | Leave-one-out RMSE |
| --- | --- | ---: | ---: | ---: |
| Linear | `latency = -56.268 + 1.8546 × quality` | 0.598 | 22.06 s | 42.89 s |
| Exponential | `latency = 0.7748 × exp(0.06666 × quality)` | **0.743** | **17.64 s** | **29.34 s** |

The exponential regression has R² = 0.901 in log-latency space and implies a latency doubling for every 10.4 MMLU-Pro points. That is a description of the **dense, one-GPU slice**, not a universal scaling law.

## Does it continue above 32B?

No, not once the Qwen3 architecture and serving topology change. The next larger Qwen3 base checkpoint with both official measurements is **Qwen3-235B-A22B**, a mixture-of-experts model. It scores 68.18 on MMLU-Pro and takes 27.50 seconds for this workload, versus 65.54 and 98.89 seconds for dense Qwen3-32B.

That does not mean 235B parameters are intrinsically faster. The MoE model activates only 22B parameters per token and the official benchmark runs BF16 on **8 H20 GPUs**, while every dense point uses one H20. It therefore should not be included in the dense-model regression. If all six points are pooled anyway, both simple fits become poor and linear barely beats exponential on raw latency (R² 0.414 versus 0.403). The larger point shows that architecture and parallel compute reset the frontier rather than extending one universal exponential curve.

![Latency versus MMLU-Pro quality for five dense Qwen3 models](latency_vs_quality.png)

## Data and method

- **Family:** Five Qwen3 dense base models plus Qwen3-235B-A22B. The report does not publish the same base-model MMLU-Pro table entry for Qwen3-14B or Qwen3-30B-A3B, so those are omitted rather than mixed with a different evaluation mode.
- **Quality:** 5-shot chain-of-thought MMLU-Pro scores reported by the Qwen Team for Qwen3-0.6B, 1.7B, 4B, 8B, and 32B base models.
- **Performance:** Official Qwen speed benchmark, SGLang 0.4.6.post1, BF16, batch size 1, minimum GPU count, NVIDIA H20 96 GB, input length 1, generation length 2,048. Dense checkpoints use one GPU; 235B-A22B uses eight-way tensor parallelism.
- **Latency derivation:** Qwen defines speed as `(prompt tokens + generated tokens) / time`. Therefore `time = 2,049 / reported speed`. This is full-request runtime for this fixed workload, not TTFT.
- **Frontier:** The five dense points are monotonic in quality and latency. Under the official minimum-GPU setup, 235B-A22B is both more accurate and faster than 32B, but uses eight times as many GPUs, so this is not a resource-matched Pareto comparison.
- **Fits:** Ordinary least squares for latency versus quality. The exponential is fit by least squares to `log(latency)` and then evaluated in raw seconds. Leave-one-out RMSE is included because five points are too few to rely on in-sample R² alone.

## Same-architecture extension

For a dense architecture family that continues beyond 32B, see [Qwen2.5 dense scaling through 72B](QWEN25_DENSE.md).

## Sources

1. Qwen Team, [Qwen3 Technical Report](https://arxiv.org/html/2505.09388v1), Tables 4–7 and evaluation methodology. Accessed 2026-08-31.
2. Qwen Team, [Qwen3 Speed Benchmark](https://qwen.readthedocs.io/en/latest/getting_started/speed_benchmark.html), environment, metric definition, and SGLang BF16 results. Accessed 2026-08-31.

## Reproduce

```bash
python3 plot.py
```

This rewrites `fit_results.json`, `latency_vs_quality.png`, and `latency_vs_quality.svg` from `data.csv`.
