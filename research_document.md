# KV-Transfer Research Log

Last updated: 2026-08-09 22:06 UTC

## Goal

Reach at least **0.80 mean floor-normalized task retention** for Qwen3 0.6B → 1.7B KV transfer.

The TrustRouter report also has a separate **0.80 next-token top-1** gate. No learned mapper has passed that gate yet. The NVIDIA paper does not use this top-1 gate.

## Shared setup

- GPU: NVIDIA H100 80GB
- Runtime inference and cache capture: BF16
- Calibration data: 50 FineWeb-Edu training sequences
- Mapper selection: 25 separate FineWeb-Edu sequences
- Final tasks: 500 HellaSwag and 500 PIQA examples
- Next-token evaluation: 100 prompts
- Source: Qwen3 0.6B
- Target: Qwen3 1.7B

This is paper-inspired, not an exact paper reproduction. The paper used larger model pairs and 500 calibration sequences.

## Completed experiments

| Experiment | k | λ | Solve | HellaSwag | PIQA | Floor retention | Top-1 | Attention cosine | Result |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| Selected baseline | 1 | 0.01 | FP32 | 0.546 | 0.702 | **0.8511** | 0.61 | 0.7935 | Retention passes |
| Forced k=4 baseline | 4 | 0.01 | FP32 | 0.236 | 0.464 | -0.0953 | 0.00 | 0.3166 | Numerical failure |
| Stabilized k=4 | 4 | 1.0 | FP32 | 0.512 | 0.684 | 0.7641 | 0.62 | 0.7578 | Stable, below target |
| High-precision k=4 | 4 | 0.01 | FP64 | 0.514 | 0.674 | 0.7462 | 0.60 | 0.7355 | Stable, below target |
| High-regularization k=4 | 4 | 10.0 | FP64 | 0.532 | 0.698 | **0.8224** | 0.61 | 0.7769 | Retention passes |

## Experiment notes

### 1. Selected k=1 baseline

- **Change:** Let mapper selection choose k from the original candidate set.
- **Result:** k=1 was selected and reached 0.8511 floor-normalized retention.
- **Conclusion:** The model pair can pass the task-retention target, but not the separate 0.80 top-1 gate.
- **Artifact:** `results/kv_transfer_h100_20260809T084345Z/`

### 2. Forced k=4, FP32, λ=0.01

- **Hypothesis:** More source layers would improve target reconstruction.
- **Result:** The fit became numerically unstable. Top-1 fell to 0%, perplexity rose to 5.74M, and floor retention fell below zero.
- **Conclusion:** Increasing k without fixing conditioning is harmful.
- **Artifact:** `results/kv_transfer_k4_h100_20260809T181600Z/`

### 3. Forced k=4, FP32, λ=1.0

- **Change:** Increased ridge regularization from 0.01 to 1.0.
- **Result:** Stability returned, but floor retention reached only 0.7641.
- **Conclusion:** Regularization fixed the collapse, but forced k=4 remained worse than k=1.
- **Artifact:** `results/kv_transfer_k4_lambda1_selection_20260809T185500Z/`

### 4. Forced k=4, FP64, λ=0.01

- **Change:** Added `transfer.solve_dtype` and used FP64 only for final ridge-map fitting. Centering, Gram and cross-covariance formation, λI addition, and the Cholesky/direct solve used FP64. Model inference and runtime mapper application remained BF16.
- **Hypothesis:** The original k=4 failure was mainly FP32 numerical instability.
- **Fit result:** All weights were finite. Maximum absolute weight fell to 155.47. Selection NLL was 4.1120 and selection attention cosine was 0.7858.
- **Final result:** HellaSwag 0.514, PIQA 0.674, raw task retention 0.8881, floor retention 0.7462, top-1 0.60, KL 1.2042, perplexity 18.10.
- **Conclusion:** FP64 fixed the numerical collapse but did not improve final quality over λ=1.0. Precision alone is not enough.
- **Run:** `qwen3-0p6b-to-1p7b-k4-fp64-lambda0p01-20260809T211600Z`
- **Commits:** local `ee7948d`, H100 deployment `d480242`

### 5. Forced k=4, FP64, λ=10.0

- **Change:** Selected λ=10 from an FP64 grid over `0.03, 0.1, 0.3, 1, 3, 10`. All other experiment settings remained fixed.
- **Hypothesis:** Stronger shrinkage would reduce overfitting and suppress unstable extra-layer features.
- **Selection result:** NLL 3.9984 and attention cosine 0.8175, the best values in the grid.
- **Final result:** HellaSwag 0.532, PIQA 0.698, raw task retention 0.9194, floor retention **0.8224**, top-1 0.61, KL 1.0766, and perplexity 16.56.
- **Conclusion:** This is the first forced-k=4 run to pass the 0.80 task-retention target. It remains worse than k=1 retention at 0.8511 and does not pass the separate top-1 gate.
- **Public verdict:** `quality_failure`. Top-1 failed at 0.61 and latency was not evaluated after the quality failure.
- **Run:** `qwen3-0p6b-to-1p7b-k4-fp64-lambda10-selection-20260809T213800Z`

## Current status

The forced-k=4 task-retention target has been reached with FP64 and λ=10. The result is a successful retention experiment, not a full TrustRouter acceptance pass.

## Recommended next step

1. Freeze the k=4, FP64, λ=10 configuration.
2. Repeat it once with 200 FineWeb-Edu calibration sequences and a new held-out evaluation manifest.
3. Require the repeat to remain above 0.80 before treating the gain as robust.
4. If the goal is the full TrustRouter verdict, address top-1 separately with adaptive per-layer k and a k=1 fallback. Do not keep increasing global λ.
5. Run the latency stage after the quality policy is resolved.

Do not tune on the frozen 500 HellaSwag and 500 PIQA examples already used. Use new held-out examples for confirmation.

## Template for future updates

### Experiment N: name

- **Status:** planned, running, completed, or failed
- **Change:** one controlled change from the prior experiment
- **Hypothesis:** what the change should improve
- **Result:** selection metrics and final held-out metrics
- **Conclusion:** what was learned
- **Next:** one clearly defined follow-up
- **Run/artifact:** durable run ID or repository path
