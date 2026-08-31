# Qwen3 latency versus quality

## Result

For these five dense Qwen3 base models, latency is **convex rather than linear**. A two-parameter exponential fit describes the observed raw latency better than a straight line:

| Fit | Equation | Raw-latency R² | Raw RMSE | Leave-one-out RMSE |
| --- | --- | ---: | ---: | ---: |
| Linear | `latency = -56.268 + 1.8546 × quality` | 0.598 | 22.06 s | 42.89 s |
| Exponential | `latency = 0.7748 × exp(0.06666 × quality)` | **0.743** | **17.64 s** | **29.34 s** |

The exponential regression has R² = 0.901 in log-latency space and implies a latency doubling for every 10.4 MMLU-Pro points. That is a description of this benchmark slice, not a universal scaling law. There are only five observations, the 32B point creates much of the curvature, and latency depends on hardware, runtime, quantization, batching, prompt length, and output length.

![Latency versus MMLU-Pro quality for five dense Qwen3 models](latency_vs_quality.png)

## Data and method

- **Family:** Qwen3 dense base models. The report does not publish the same base-model MMLU-Pro table entry for Qwen3-14B, so it is omitted rather than mixed with a different evaluation mode.
- **Quality:** 5-shot chain-of-thought MMLU-Pro scores reported by the Qwen Team for Qwen3-0.6B, 1.7B, 4B, 8B, and 32B base models.
- **Performance:** Official Qwen speed benchmark, SGLang 0.4.6.post1, BF16, batch size 1, minimum GPU count, NVIDIA H20 96 GB, input length 1, generation length 2,048.
- **Latency derivation:** Qwen defines speed as `(prompt tokens + generated tokens) / time`. Therefore `time = 2,049 / reported speed`. This is full-request runtime for this fixed workload, not TTFT.
- **Frontier:** Each included point has higher quality and higher latency than the preceding point, so all five are on the within-family quality-latency Pareto frontier for this slice.
- **Fits:** Ordinary least squares for latency versus quality. The exponential is fit by least squares to `log(latency)` and then evaluated in raw seconds. Leave-one-out RMSE is included because five points are too few to rely on in-sample R² alone.

## Sources

1. Qwen Team, [Qwen3 Technical Report](https://arxiv.org/html/2505.09388v1), Tables 4–7 and evaluation methodology. Accessed 2026-08-31.
2. Qwen Team, [Qwen3 Speed Benchmark](https://qwen.readthedocs.io/en/latest/getting_started/speed_benchmark.html), environment, metric definition, and SGLang BF16 results. Accessed 2026-08-31.

## Reproduce

```bash
python3 plot.py
```

This rewrites `fit_results.json`, `latency_vs_quality.png`, and `latency_vs_quality.svg` from `data.csv`.
