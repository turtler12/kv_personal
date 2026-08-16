# Interpretation

## Recommendation

Use the ridge cache as the residual network input:

\[
\hat Z_{target}=Z_{ridge}+B(A(Z_{ridge})).
\]

`ridge-r8` won the frozen 20-sample selection half and then improved over static ridge on the untouched 20-sample confirmation half:

- static ridge: **0.040796 KL32**
- ridge-input NN: **0.036115 KL32**
- paired change: **-0.004681**, 95% CI **[-0.006163, -0.003200]**
- relative reduction: **11.5%**

## What the other inputs showed

On confirmation, no alternate deployable input beat `ridge-r8` significantly:

| Alternate input | Alternate minus ridge-input NN KL32 | Paired 95% CI | Interpretation |
|---|---:|---:|---|
| `z_source` | +0.000189 | [-0.000415, +0.000793] | statistical tie |
| `z_source - z_ridge` | +0.002094 | [+0.000978, +0.003209] | significantly worse |
| `[z_source; z_ridge]`, rank 8 | -0.000012 | [-0.001052, +0.001027] | statistical tie, 50% more parameters |
| `[z_source; z_ridge]`, rank 5 | +0.000201 | [-0.000685, +0.001088] | statistical tie |
| target residual oracle | +0.002826 | [+0.001379, +0.004273] | worse and nondeployable |

Thus concatenation gives no supported gain, while costing more parameters at rank 8. The inference-available residual proxy is clearly worse. `z_source` is close, but does not improve on the simpler ridge-conditioned design.

## Holdout hygiene

The preregistered offset 128 was unavailable because the pinned validation corpus ends at chunk 127. It failed before any final metric was observed. Amendment 001, frozen before retry, uses fresh chunks **57 through 96**, disjoint from previously consumed chunks 1–56 and 101–127. Chunks 57–76 formed selection and chunks 77–96 formed untouched confirmation.

The true residual `Z_target - Z_ridge` is usable as a training target, but not as a deployable input because it requires target-model prefill. Its arm is shown only as an explicitly labeled oracle diagnostic.
