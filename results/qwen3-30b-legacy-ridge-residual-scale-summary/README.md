# Qwen3-30B legacy ridge + residual scale summary

Transfer direction: `Qwen/Qwen3-30B-A3B-Instruct-2507` → `Qwen/Qwen3-30B-A3B-Thinking-2507`.

All three candidates use the same frozen ridge base and the same 32-sample validation split. The NN is a low-rank linear residual added after ridge. `α` is the multiplier on the residual output.

## Results

| Residual | Selected α | Step | KL32 | Paired Δ vs ridge | Paired 95% CI | Wins/losses/ties |
|---|---:|---:|---:|---:|---:|---:|
| Rank 4 | 0.25 | 40 | 0.01152277 | -0.00024891 | [-0.00060902, +0.00011120] | 20/12/0 |
| **Rank 8** | **0.25** | **70** | **0.01120758** | **-0.00056410** | **[-0.00090561, -0.00022259]** | **23/9/0** |
| Rank 16 | 0.125 | 40 | 0.01145601 | -0.00031567 | [-0.00060025, -0.00003108] | 22/9/1 |

Frozen ridge KL32 is `0.01177168`.

## Main findings

1. Rank 8 is best, reducing KL32 by 4.79% relative to ridge. Panel A uses a truncated y-axis to make these small absolute differences visible.
2. Rank 8 and rank 16 have paired 95% intervals entirely below zero. Rank 4's interval crosses zero.
3. More rank is not automatically better. Rank 8 beats rank 16 despite using half the residual rank.
4. Every selected correction is strongly shrunk, with `α ≤ 0.25`. The legacy residuals appear directionally useful but overpowered at their native magnitude.
5. These are scale-selection validation estimates. Because α was selected on these same 32 samples, an untouched final evaluation is required for an unbiased final claim.

The confidence intervals are normal approximations, `delta ± 1.96 × paired SE`, and are not adjusted for selecting among multiple scales or ranks.

## Files

- `legacy-ridge-residual-scale-results.png`: high-resolution graph
- `legacy-ridge-residual-scale-results.svg`: vector graph
- `data.csv`, `data.json`: machine-readable plotted values
- `make_graph.py`: deterministic graph generator
