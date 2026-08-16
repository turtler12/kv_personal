# Qwen3-30B direct, ridge, and legacy residual summary

Transfer direction: `Qwen/Qwen3-30B-A3B-Instruct-2507` → `Qwen/Qwen3-30B-A3B-Thinking-2507`.

## Direct baseline, matched frozen final set

Panel A adds direct cache reuse using the historical frozen 28-sample final set. All values in this table are matched on those same samples.

| Variant | Mean KL32 ± SE |
|---|---:|
| Direct, no map | 0.02014487 ± 0.00316105 |
| Static ridge | **0.01795632 ± 0.00217011** |
| Ridge + rank-8 residual, raw α=1 | 0.01833344 ± 0.00215047 |

Static ridge is 10.86% below direct. The unscaled rank-8 residual is 2.10% worse than ridge on this set.

## Residual-scale selection set

Panels B-D use a separate frozen 32-sample validation split. All residual candidates use the same frozen ridge base. `α` multiplies the residual output.

| Residual | Selected α | Step | KL32 | Paired Δ vs ridge | Paired 95% CI | Wins/losses/ties |
|---|---:|---:|---:|---:|---:|---:|
| Rank 4 | 0.25 | 40 | 0.01152277 | -0.00024891 | [-0.00060902, +0.00011120] | 20/12/0 |
| **Rank 8** | **0.25** | **70** | **0.01120758** | **-0.00056410** | **[-0.00090561, -0.00022259]** | **23/9/0** |
| Rank 16 | 0.125 | 40 | 0.01145601 | -0.00031567 | [-0.00060025, -0.00003108] | 22/9/1 |

The scale-selection-set ridge KL32 is `0.01177168`.

**Do not compare absolute KL32 between the n=28 and n=32 tables.** They contain different frozen sample sets. The valid conclusions are within each table: ridge beats direct on n=28, and scale-0.25 rank 8 beats ridge on the n=32 selection set.

The apparent reversal is not evidence that the sample split alone changed whether the NN works. Two factors changed together: panel A evaluates the residual at its raw training scale `α=1`, while panels B-D evaluate a post-hoc selected quarter-strength correction, `α=0.25`; the sample sets also differ. The current evidence is consistent with the raw residual overshooting and shrinkage retaining a useful direction. An unbiased answer requires evaluating the fixed step-70 rank-8 checkpoint at `α=0.25` on the untouched n=28 final set.

## How the selected legacy rank-8 residual was trained

### Frozen models and base mapper

- Source: `Qwen3-30B-A3B-Instruct-2507`, revision `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`.
- Target: `Qwen3-30B-A3B-Thinking-2507`, revision `144afc2f379b542fdd4e85a1fcd5e1f79112d95d`.
- Both language models stayed frozen.
- The NN was trained on top of the frozen standardized ridge mapper, `k=1`, ridge `λ=1.0`, solved in float64.

### Residual architecture

For each of 48 target layers, 4 KV heads, and both keys and values, the model applies

`Z_out = Z_ridge + B(A(Z_ridge))`.

- Linear low-rank residual, no activation function.
- Head dimension: 128.
- Rank: 8.
- Separate A/B factors for keys and values at every layer and KV head.
- Trainable parameters: `4 × 48 × 4 × 128 × 8 = 786,432`.
- A factors: Gaussian initialization scaled by `1/sqrt(128)`.
- B factors: zero initialized, so training starts exactly at static ridge.
- Parameters and residual math: float32. Frozen source and target models: bfloat16.

### Data and optimization

| Parameter | Value |
|---|---:|
| Training sequences | 32 FineWeb-Edu sequences |
| Validation sequences used during training | 4 disjoint FineWeb-Edu sequences |
| Sequence length | 256 tokens |
| Oracle-forced rollout horizon | 32 tokens |
| Objective | KL32 to the frozen target model under oracle-forced rollout |
| Optimizer | AdamW |
| Batch size / accumulation | 1 / none |
| Weight decay | 0 |
| Gradient clipping | global norm 1.0 |
| Total optimizer steps | 80 |
| Steps 1-40 LR | `3e-4`, constant |
| Steps 41-80 LR | `1e-4`, constant resume/refinement |
| LR warmup | none |
| KV-MSE warmup | none |
| Validation cadence | every 5 steps |
| Checkpoint cadence | every 5 steps |
| Seed | 20260816 |
| Hardware placement | source on H100 `cuda:0`, target/residual on H100 `cuda:1` |
| Selected legacy checkpoint | step 70 |

Training used one sequence per optimizer step, cycling through the 32 training sequences. At each step, it prefetched source KV, mapped it through frozen ridge, applied the low-rank residual, decoded 32 oracle-forced target tokens, and backpropagated KL32 only into the residual factors.

The checkpoint was trained at residual scale `α=1`. The later 32-sample sweep selected `α=0.25` without retraining. This is why the graph distinguishes **raw rank 8** from **scaled rank 8**.

## Main findings

1. Direct cache reuse is clearly worse than static ridge on the matched historical final set.
2. Rank 8 is the strongest scale-selected residual, reducing KL32 by 4.79% relative to ridge and winning 23/32 samples.
3. Rank 16 also has a paired 95% interval below zero. Rank 4's interval crosses zero.
4. More rank is not automatically better. Rank 8 beats rank 16 despite using half the rank.
5. Every selected residual is strongly shrunk, with `α ≤ 0.25`. The legacy residuals were directionally useful but too large at native scale.
6. Scale was selected on the same 32 validation samples, so an untouched final evaluation is required for an unbiased scaled-model claim.

The paired confidence intervals are normal approximations, `delta ± 1.96 × paired SE`, and are not adjusted for selecting among multiple scales or ranks.

## Files

- `legacy-ridge-residual-scale-results.png`: high-resolution graph
- `legacy-ridge-residual-scale-results.svg`: vector graph
- `historical_final_n28.csv`: direct/ridge/raw-r8 matched final values
- `data.csv`: scale-selected rank values
- `data.json`: both datasets plus the selected rank-8 training parameters
- `make_graph.py`: reproducible graph generator
