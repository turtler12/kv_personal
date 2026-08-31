# Qwen2.5 dense scaling through 72B

Qwen3 does **not** preserve the same architecture above 32B: its larger open checkpoint is Qwen3-235B-A22B, a mixture-of-experts model with 22B active parameters. Qwen2.5 provides the cleaner extension because all seven open checkpoints from 0.5B through 72B use the same dense decoder architecture family.

![Qwen2.5 dense latency versus quality through 72B](qwen25_dense_latency_vs_quality.png)

## Result

The Qwen2.5 dense series remains convex through 72B. Across all seven points, the exponential fit is stronger than the linear fit:

| Fit | Raw-latency R² | Raw RMSE | Leave-one-out RMSE |
| --- | ---: | ---: | ---: |
| Linear | 0.709 | 21.09 s | 32.61 s |
| Exponential | **0.867** | **14.29 s** | **19.45 s** |

This supports an exponential-like latency-quality frontier within a dense architecture family, but not a universal exponential law. Quality gains saturate from 32B to 72B while latency keeps rising.

## Controls and limitations

- **Architecture:** Qwen2.5-0.5B, 1.5B, 3B, 7B, 14B, 32B, and 72B are all dense Transformer decoders using GQA, SwiGLU, RoPE, QKV bias, and RMSNorm. Layer counts and attention geometry still vary by size.
- **Quality:** Official 5-shot MMLU-Pro scores for Qwen2.5 base models.
- **Latency proxy:** Derived from the official Qwen2.5 Instruct speed benchmark as `2,049 / tokens_per_second`. Base and Instruct checkpoints have the same architecture but different weights, so quality and speed are family-level rather than exact-checkpoint pairs.
- **Runtime:** vLLM 0.6.3, BF16, batch size 1, input length 1, generation length 2,048, NVIDIA A100 80 GB.
- **GPU count:** Models through 32B use one A100. The minimum-GPU 72B BF16 result uses two A100s. This parallelism lowers 72B wall time, so the observed post-32B bend is conservative, but it prevents calling the result a one-GPU scaling law.
- **Latency definition:** Full runtime for the fixed 2,049-token workload, not TTFT.

## Sources

1. Qwen Team, [Qwen2.5 Technical Report](https://arxiv.org/html/2412.15115), architecture and base-model MMLU-Pro tables. Accessed 2026-08-31.
2. Qwen Team, [Qwen2.5 Speed Benchmark](https://qwen.readthedocs.io/en/v2.5/benchmark/speed_benchmark.html), vLLM BF16 measurements and environment. Accessed 2026-08-31.

## Reproduce

```bash
python3 plot_qwen25.py
```

This rewrites `qwen25_fit_results.json`, `qwen25_dense_latency_vs_quality.png`, and `qwen25_dense_latency_vs_quality.svg` from `qwen25_data.csv`.
