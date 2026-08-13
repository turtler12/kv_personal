# Forced k=4 failure analysis

Date: 2026-08-09 UTC  
Run: `qwen3-0p6b-to-1p7b-k4-h100-20260809T181600Z`

## Conclusion

The forced k=4 run failed primarily because the k=4 ridge solve became numerically
unstable in FP32 at the configured absolute regularization of `lambda=0.01`. Seven
middle-layer **value** maps had negative joint training R-squared, with one map
exploding to R-squared `-378,306`. This corrupted the transferred values before the
held-out evaluation. The RoPE and position controls passed and are not the observed
failure source.

This does not establish that a numerically stable k=4 mapper would fail. The next
controlled experiment should first stabilize and select the ridge solve, then repeat
the disjoint selection and full held-out evaluation.

## Saved R-squared evidence

The original run retained all 784 source-target layer-pair probes in
`fit/layer_scores.json` and the full ranked selection in
`fit/layer_diagnostics-k4.json`.

These are **calibration-set, single-source, same-head probe R-squared values**. They
are not held-out R-squared values for the final joint k=4 mapper.

| Saved probe statistic | Value |
|---|---:|
| Source-target pairs | 784 |
| Selected pairs, four per 28 target layers | 112 |
| Selected mean R-squared, mean | 0.3782 |
| Selected mean R-squared, median | 0.3558 |
| Selected mean R-squared, range | 0.2344 to 0.5856 |
| Selected key R-squared, mean | 0.4601 |
| Selected value R-squared, mean | 0.2964 |
| Best source per target, mean R-squared | 0.4866 |
| Fourth source per target, mean R-squared | 0.3303 |

The probes looked finite and moderately predictive because each probe solves a much
smaller 128-input same-head regression. The final mapper instead concatenates every
KV head from all selected layers.

## Actual joint mapper geometry

| Item | k=1 | k=4 |
|---|---:|---:|
| Training token samples after stride | 12,800 | 12,800 |
| Input features per target-layer map | 1,024 | 4,096 |
| Outputs per map | 1,024 | 1,024 |
| Samples per input feature | 12.5 | 3.125 |
| Ridge lambda | 0.01 | 0.01 |
| Mapper size | 237 MB | 947 MB |

The design width grew fourfold while the fit data and absolute regularization stayed
fixed. The implementation solves the normal equations in FP32 without feature
standardization or scale-relative regularization.

## Post-run joint training R-squared

The complete cache captures and exact mapper were preserved, so the final joint maps
were replayed against the 12,800 training tokens. An exact k=1 comparator was refit
from the same captures.

| Joint map result across 28 key and 28 value maps | k=1 | k=4 |
|---|---:|---:|
| Maps with negative training R-squared | 0 of 56 | **7 of 56** |
| Median training R-squared | 0.6720 | 0.8037 |
| Stable-map mean training R-squared | 0.6633 | 0.8014 |
| Worst training R-squared | 0.5016 | **-378,306.3** |
| Median coefficient Frobenius norm | 783.9 | 1,954.7 |
| Maximum coefficient Frobenius norm | 1,724.8 | **17,505,080** |
| Maximum absolute coefficient | 189.7 | **367,781.4** |

All 28 k=4 key maps had positive training R-squared. The failures were value maps at
target layers 8 through 14:

| Target layer | Joint training R-squared | Weight Frobenius norm | Max coefficient |
|---:|---:|---:|---:|
| 8 | -27.25 | 86,515 | 1,367 |
| 9 | -0.215 | 11,830 | 133 |
| 10 | -57.48 | 107,819 | 1,575 |
| 11 | -20.31 | 83,515 | 1,125 |
| 12 | -121.90 | 312,263 | 5,998 |
| 13 | -177.53 | 261,510 | 2,149 |
| 14 | **-378,306.31** | **17,505,080** | **367,781** |

A correct ridge optimum with this weak penalty should not fit the training responses
hundreds of thousands of times worse than predicting their mean. The coefficient
explosion localizes the immediate fault to numerical conditioning of the solve.

## Direct stability experiment

Target layer 14's k=4 value map was refit from the same saved captures while changing
only solver precision or lambda:

| Solve | Lambda | Training R-squared | Weight Frobenius norm |
|---|---:|---:|---:|
| FP32 | 0.01 | **-378,306.22** | 17,505,080 |
| FP32 | 0.1 | 0.2965 | 22,171 |
| FP32 | 1.0 | **0.6712** | 695 |
| FP32 | 10.0 | 0.6557 | 254 |
| FP64 | 0.01 | **0.6880** | 4,304 |

FP64 recovered a valid fit at the original lambda. FP32 also recovered with stronger
regularization. This directly confirms a numerical stability problem rather than a
position-encoding problem.

## Why the saved probe R-squared did not catch it

The fit gate called `finite_held_out_r2` only checks whether the calibration probe
scores are finite. The underlying pipeline field is `finite_r2`, and the scores are
computed on the same calibration tensors used to fit each 128-feature probe. It does
not evaluate joint-map R-squared on either training or held-out caches. Consequently,
all implementation gates passed even though seven actual k=4 value maps were already
invalid on their training data.

The disjoint 25-sample selection stage did catch the consequence:

| Selection metric | selected k=1 | forced k=4 |
|---|---:|---:|
| Mean next-token NLL | 3.9653 | **15.0175** |
| Mean attention-output cosine | 0.8286 | **0.3292** |

The full 100-prompt held-out evaluation then produced 0% next-token agreement and
5.74 million perplexity for k=4.

## Public H100 pipeline confirmation

The diagnosis was then exercised through TrustRouter's packaged public CLI on the
actual H100, not only through the post-run analysis harness. A new k=4 run changed
only `lambda` from 0.01 to 1.0. Its doctor, Stage 0, smoke, controls, capture, and fit
stages all passed. Sample IDs and all 784 layer scores were byte-identical to the
failed run.

| Disjoint 25-sample selection | selected k=1, lambda 0.01 | forced k=4, lambda 0.01 | forced k=4, lambda 1.0 |
|---|---:|---:|---:|
| Mean next-token NLL, lower is better | 3.9653 | 15.0175 | **4.0333** |
| Attention-output cosine, higher is better | 0.8286 | 0.3292 | **0.8020** |

The baseline labeled `selected k=1` came from the original `[1, 2, 4]` sweep: its
manifest retains `transfer.k=4`, but `fit/selection.json` selected and evaluated the
k=1 mapper. It was not a separately forced-k=1 configuration.

Stronger regularization recovered nearly all of the selection-stage quality through
the real workflow. This confirms that the catastrophic k=4 result came from the
unstable ridge fit rather than k=4 itself or position handling. The lambda-1 run has
also completed the same held-out evaluation on byte-identical evaluation samples:

| Held-out metric | selected k=1, lambda 0.01 | forced k=4, lambda 0.01 | forced k=4, lambda 1.0 |
|---|---:|---:|---:|
| Next-token top-1 agreement | 61% | 0% | **62%** |
| Top-5 overlap | 59.4% | 0.2% | **61.4%** |
| Attention-output cosine | **0.7935** | 0.3166 | 0.7578 |
| KL from target oracle, lower is better | 1.2606 | 14.0493 | **1.1208** |
| Prefix perplexity, lower is better | 17.3496 | 5,738,823.4771 | **17.0744** |
| HellaSwag accuracy | **54.6%** | 23.6% | 51.2% |
| PIQA accuracy | **70.2%** | 46.4% | 68.4% |
| Mean raw task retention | **93.39%** | 51.22% | 89.31% |
| Mean floor-normalized task retention | **0.8511** | -0.0953 | 0.7641 |

The controlled intervention therefore removed the catastrophic failure and restored
approximately k=1 next-token and likelihood quality. It did **not** produce a passing
POC verdict. The public report returned `quality_failure` because 62% top-1 agreement
missed the predeclared 80% gate and 0.7641 floor-normalized retention missed the 0.80
gate. The fail-fast workflow consequently skipped latency.

This also narrows the replication conclusion. Numerical conditioning explains the
failed lambda-0.01 k=4 run, but a stable solve does not by itself reproduce the paper's
headline result on this untested 0.6B to 1.7B pair. Lambda 1.0 is a TrustRouter
stability intervention, not the paper's setting; a faithful next experiment should
retain lambda 0.01 and use a stable solve, such as FP64 covariance/solve, before
changing model pair, calibration scale, or benchmark suite.

## Retained diagnostics

- Original 784 probe scores: `results/kv_transfer_k4_h100_20260809T181600Z/fit/layer_scores.json`
- Per-target rankings and selected layers: `results/kv_transfer_k4_h100_20260809T181600Z/fit/layer_diagnostics-k4.json`
- Per-selection-sample NLL and attention cosine: `results/kv_transfer_k4_h100_20260809T181600Z/fit/selection_details.json`
- Per-evaluation-sample similarity diagnostics: `results/kv_transfer_k4_h100_20260809T181600Z/evaluation/similarity_diagnostics.json`
- Public lambda-1 selection confirmation: `results/kv_transfer_k4_lambda1_selection_20260809T185500Z/public_selection_recheck.json`
- Public lambda-1 full-evaluation comparison and requirement traceability: `results/kv_transfer_k4_lambda1_selection_20260809T185500Z/public_full_evaluation.json`
- Deterministic public report replay: `results/kv_transfer_k4_lambda1_selection_20260809T185500Z/public_report_recheck.json`
- Independent raw-artifact reconstruction and NFS integrity recheck: `results/kv_transfer_k4_lambda1_selection_20260809T185500Z/independent_acceptance_recheck.json`
- Representative public CLI and H100 integration regression: `results/kv_transfer_k4_lambda1_selection_20260809T185500Z/representative_public_regression.json`
- Final independent primary-artifact, full-suite, Ruff, NFS report, and integrity audit: `results/kv_transfer_k4_lambda1_selection_20260809T185500Z/final_independent_audit.json`
- Lambda-1 held-out metrics and verdict: `results/kv_transfer_k4_lambda1_selection_20260809T185500Z/evaluation.json`, `results/kv_transfer_k4_lambda1_selection_20260809T185500Z/verdict.json`
- Post-run joint R-squared and coefficient diagnostics: `results/kv_transfer_k4_h100_20260809T181600Z/fit/k4_failure_analysis.json`
- Layer-14 precision and lambda sweep: `results/kv_transfer_k4_h100_20260809T181600Z/fit/k4_layer14_ridge_sweep.json`

The complete failed run, mapper, and captures remain on persistent NFS at
`/home/ubuntu/kv/artifacts/qwen3-0p6b-to-1p7b-k4-h100-20260809T181600Z`.
The complete stabilized run is retained at
`/home/ubuntu/kv/artifacts/qwen3-0p6b-to-1p7b-k4-lambda1-selection-20260809T185500Z`.
