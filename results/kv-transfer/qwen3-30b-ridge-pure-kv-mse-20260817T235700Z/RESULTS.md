# Qwen3-30B pure residual-cache MSE result

**Verdict:** improves static ridge, but does not beat the prior hybrid objective.

The run trained `NN(z_ridge)` for all 120 steps against the ideal correction label `z_target - z_ridge`. All 120 training rows are `objective=kv_mse`; rollout KL32 was used only for frozen validation every 20 steps.

| Candidate | Selected validation KL32 | Change vs ridge |
|---|---:|---:|
| Static ridge | 0.011772 | baseline |
| Pure KV-MSE, step 80 | 0.011341 | 3.66% better |
| Prior hybrid, step 80 | 0.010960 | 6.90% better |

The selected pure-MSE checkpoint is **3.48% higher KL32** than the prior hybrid best (absolute gap `0.000381`). KV-MSE alone learned useful correction, but behavioral rollout training supplied additional value.

No held-out final was run because this validation-only objective ablation did not beat the prior hybrid benchmark.

![Training and validation trajectories](trajectories.png)
