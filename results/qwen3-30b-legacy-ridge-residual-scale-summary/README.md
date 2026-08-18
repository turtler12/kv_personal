# Qwen3-30B direct, ridge, and legacy residual summary

Transfer direction: `Qwen/Qwen3-30B-A3B-Instruct-2507` → `Qwen/Qwen3-30B-A3B-Thinking-2507`.

## Direct baseline, matched frozen final set

Panel A adds direct cache reuse using the historical frozen 28-sample final set. All values in this table are matched on those same samples.

| Variant | Mean KL32 ± SE |
|---|---:|
| Direct, no map | 0.02014487 ± 0.00316105 |
| Static ridge | **0.01795632 ± 0.00217011** |
| Ridge + rank-8 residual, raw α=1 | 0.01833344 ± 0.00215047 |
| Ridge + rank-8 residual, α=0.25 | 0.01806423 ± 0.00218487 |

Static ridge is 10.86% below direct. The unscaled rank-8 residual is 2.10% worse than ridge. Shrinking the exact same checkpoint to `α=0.25` reduces that harm by 71.39%, but it remains 0.60% worse than ridge.

The fixed step-70, rank-8, `α=0.25` candidate **failed the untouched-final acceptance gate**:

- Paired residual − ridge ΔKL32: `+0.00010790` where negative is better.
- Normal paired 95% CI: `[-0.00039911, +0.00061492]`.
- Paired t-test: `p=0.680`.
- Sample outcomes: residual better on 14, ridge better on 12, 2 ties.
- Exact sample IDs and input SHA256s matched the historical n=28 set in order; direct and ridge per-sample values reproduced exactly.

## Residual-scale selection set

Panels B-D use a separate frozen 32-sample validation split. All residual candidates use the same frozen ridge base. `α` multiplies the residual output.

| Residual | Selected α | Step | KL32 | Paired Δ vs ridge | Paired 95% CI | Wins/losses/ties |
|---|---:|---:|---:|---:|---:|---:|
| Rank 4 | 0.25 | 40 | 0.01152277 | -0.00024891 | [-0.00060902, +0.00011120] | 20/12/0 |
| **Rank 8** | **0.25** | **70** | **0.01120758** | **-0.00056410** | **[-0.00090561, -0.00022259]** | **23/9/0** |
| Rank 16 | 0.125 | 40 | 0.01145601 | -0.00031567 | [-0.00060025, -0.00003108] | 22/9/1 |

The scale-selection-set ridge KL32 is `0.01177168`.

**Do not compare absolute KL32 between the n=28 and n=32 tables.** They contain different frozen sample sets. Compare only paired effects within each set.

The earlier apparent reversal initially mixed two effects: panel A used the raw training scale `α=1`, while the n=32 result used a post-hoc selected `α=0.25`, and the sample sets differed. The decisive follow-up held checkpoint and scale fixed and evaluated `α=0.25` on untouched n=28. It did **not** reproduce the n=32 gain. The most likely explanation is selection optimism: checkpoint, rank, and scale were chosen using the same small n=32 set on which the 4.79% gain was reported. Sampling variation also remains large, as shown by the final CI crossing zero. Shrinkage clearly controls overshoot, but the available evidence does not establish a generalizable gain over ridge.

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
2. Rank 8 was the strongest **on the n=32 selection set**, reducing KL32 by 4.79% relative to ridge and winning 23/32 samples.
3. That selected rank-8 model did not generalize to untouched n=28: it was 0.60% worse than ridge, its paired CI crossed zero, and the acceptance gate failed.
4. Rank 16 also had a selection-set interval below zero. Rank 4's interval crossed zero. These are exploratory because rank, checkpoint, and scale were selected on that set.
5. More rank is not automatically better. Rank 8 beat rank 16 on the selection set despite using half the rank.
6. Every selected residual was strongly shrunk, with `α ≤ 0.25`. Shrinkage reduced overshoot substantially, but static ridge remains the best validated legacy configuration on the untouched final set.

The paired confidence intervals are normal approximations, `delta ± 1.96 × paired SE`, and are not adjusted for selecting among multiple scales or ranks.

## Files

- `legacy-ridge-residual-scale-results.png`: high-resolution graph
- `legacy-ridge-residual-scale-results.svg`: vector graph
- `historical_final_n28.csv`: direct/ridge/raw-r8/scaled-r8 matched final values
- `data.csv`: scale-selected rank values
- `data.json`: both datasets plus the selected rank-8 training parameters
- `make_graph.py`: reproducible graph generator
- `unbiased-final-n28-alpha025/`: checksummed raw final-evaluation artifacts, paired samples, and acceptance analysis
