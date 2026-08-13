# Forced-k4 lambda-10 result

## Result

The fixed FP64 lambda selection grid chose **lambda 10** on 25 separate FineWeb-Edu prefixes. Its selection NLL was **3.9984** and attention-output cosine was **0.8175**, both better than the lambda-1 selection baseline.

On the frozen 500-example HellaSwag and 500-example PIQA evaluation, lambda 10 reached **0.8224 floor-normalized retention**, above the required **0.80** point threshold:

| Candidate | Top-1 | Attention cosine | KL | Perplexity | HellaSwag | PIQA | Floor retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| selected k=1, lambda 0.01 | 0.61 | 0.7935 | 1.2606 | 17.3496 | 0.546 | 0.702 | **0.8511** |
| forced k=4, FP32 lambda 1 | 0.62 | 0.7578 | 1.1208 | 17.0744 | 0.512 | 0.684 | 0.7641 |
| forced k=4, FP64 lambda 0.01 | 0.60 | 0.7355 | 1.2042 | 18.0977 | 0.514 | 0.674 | 0.7462 |
| forced k=4, FP64 lambda 10 | 0.61 | 0.7769 | **1.0766** | **16.5632** | 0.532 | 0.698 | **0.8224** |

Lambda 10 added 10 correct HellaSwag answers and 7 correct PIQA answers relative to lambda 1. The paired bootstrap improvement was **+0.0582**, with a 95% interval of **[+0.0056, +0.1120]** and a 98.5% bootstrap probability of improvement.

## What this establishes

- The **0.80 floor-normalized retention gate passes** at 0.8224.
- All 125 capture files were tensor-identical across comparable runs.
- Training and evaluation sample manifests were byte-identical.
- All 22 checksum sidecars in each new full run passed.
- The independent public report replay reproduced the result.

## Remaining limitation

The overall TrustRouter verdict remains `quality_failure`. Next-token top-1 agreement is **0.61**, below its separate 0.80 gate. Latency was therefore skipped. The retention bootstrap interval is **[0.7511, 0.8925]**, with a 73.3% bootstrap probability of being at least 0.80, so the point estimate passes but the lower confidence bound does not.

## Recommendation

Use **k=4, FP64 solve, lambda 10** as the current forced-k4 retention winner. Do not increase k. For a robust confirmatory result, move to 200 calibration sequences, repeat lambda selection on a separate validation split, and reserve a fresh held-out manifest for one final run. If the actual requirement is the full public verdict rather than task retention, treat the 0.80 top-1 gate as a separate research objective. Regularization alone did not move top-1 beyond 0.62.

Durable artifacts are under `/lambda/nfs/kv/artifacts/qwen3-0p6b-to-1p7b-k4-fp64-lambda10-selection-20260809T213800Z` and the grid is under `/lambda/nfs/kv/experiments/lambda-grid-20260809T213800Z`.
