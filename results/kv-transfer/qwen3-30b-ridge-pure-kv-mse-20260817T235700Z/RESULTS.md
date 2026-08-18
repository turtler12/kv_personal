# Qwen3-30B pure residual-cache MSE result

**Verdict:** improves static ridge, but does not beat the prior hybrid objective.

The run trained `NN(z_ridge)` for all 120 steps against the ideal correction label `z_target - z_ridge`. All 120 training rows are `objective=kv_mse`; rollout KL32 was used only for frozen validation every 20 steps.
The focused run took **39.9 minutes** on two H100s because both 30B models were frozen and only the rank-8 residual was optimized.

| Candidate | Selected validation KL32 | Change vs ridge |
|---|---:|---:|
| Static ridge | 0.011772 | baseline |
| Pure KV-MSE, step 80 | 0.011341 | 3.66% better |
| Prior hybrid, step 80 | 0.010960 | 6.90% better |

The selected pure-MSE checkpoint is **3.48% higher KL32** than the prior hybrid best (absolute gap `0.000381`). KV-MSE alone learned useful correction, but behavioral rollout training supplied additional value.

## Mechanism and limitations

Rollout KL32 bottomed at step 80 and then regressed **2.76%** by step 120, even as the teacher-forced cache objective continued training. This objective mismatch supports MSE warm-start followed by rollout-KL optimization and early stopping on frozen KL32.

This was one ridge-base, rank-8, `lr=3e-4`, seed-20260816 run. **Learning rate was not swept.** The file `run/selection_summary.json` records the terminal step-120 snapshot, while the frozen-validation selection rule correctly chooses step 80.

No held-out final was run because this validation-only objective ablation did not beat the prior hybrid benchmark.

![Training and validation trajectories](trajectories.png)
