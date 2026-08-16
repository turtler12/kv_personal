# Qwen3-4B residual feature ablation

**Verdict:** confirmed selected input.
**Selection-half winner:** `ridge-r8`.
**Recommendation:** `ridge-r8`.

## Confirmation results

| NN input | Deployable | Rank | Parameters | KL32 mean ± SE | Relative change vs static ridge |
|---|---:|---:|---:|---:|---:|
| ridge-r8 | yes | 8 | 1,179,648 | 0.036115 ± 0.003089 | +11.5% |
| source-r8 | yes | 8 | 1,179,648 | 0.036304 ± 0.003023 | +11.0% |
| source-minus-ridge-r8 | yes | 8 | 1,179,648 | 0.038208 ± 0.003169 | +6.3% |
| source-ridge-r8 | yes | 8 | 1,769,472 | 0.036102 ± 0.002950 | +11.5% |
| source-ridge-r5-param-control | yes | 5 | 1,105,920 | 0.036316 ± 0.002959 | +11.0% |
| oracle-residual-r8 | no (oracle) | 8 | 1,179,648 | 0.038940 ± 0.003209 | +4.5% |

The true residual `z_target - z_ridge` is a valid label, but the corresponding input arm is an oracle because it requires target prefill. It is excluded from the deployable recommendation.

![Residual feature ablation](residual-feature-ablation.png)
