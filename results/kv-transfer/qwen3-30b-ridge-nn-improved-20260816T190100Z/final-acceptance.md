# Qwen3-30B tuned-NN final acceptance

**Status:** `complete`  
**Verdict:** `tuned_residual_does_not_generalize`  
**Llama strategy:** `ridge_only`

Validation selection is kept separate and is never used as final evidence.

## Untouched final results

| Final | Ridge KL32 | Residual KL32 | Reduction | Paired 95% CI | Verdict |
|---|---:|---:|---:|---:|---|
| improved comparable offset 0 | 0.017956 | 0.018266 | -1.72% | [-0.001063, 0.001682] | not_better |
| improved replication offset 28 | 0.020667 | 0.020717 | -0.24% | [-0.001182, 0.001282] | not_better |
| legacy r8 alpha 0.25 offset 0 | 0.017956 | 0.018064 | -0.60% | [-0.000423, 0.000639] | not_better |

## Improved versus legacy on the shared final set

Mean delta: 0.000202; paired 95% CI [-0.001268, 0.001671].
