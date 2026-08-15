# Qwen3-4B rollout-aware KV residual experiment

## Decision

**NO-GO for promotion.** The rollout-trained residual substantially improves direct KV injection, but it does not beat the retained static ridge mapper on the frozen 28-sample WikiText KL32 window.

## Protocol

- Direction: `Qwen3-4B-Instruct-2507 -> Qwen3-4B-Thinking-2507`
- Frozen source and target checkpoints from the sibling protocol
- Mapper: per-layer, per-KV-head low-rank linear residual initialized as exact identity
- Key residuals: learned in content space, target RoPE applied only to the delta
- Objective: mean oracle-forced KL over 32 target-greedy continuation steps
- Training data: 32 FineWeb samples, four held-out FineWeb validation samples
- Final data: the same 28 WikiText validation chunks used by the earlier strict KL32 gate, chunk offset 0 and 1,024-token prompt
- Hardware: one NVIDIA H100 80GB
- Code commit: `e1323d8`

## Optimization

| Candidate | Best/last held-out KL32 |
|---|---:|
| rank 2, LR 3e-4, step 40 | 0.05200 |
| rank 2, LR 1e-3, step 40 | 0.04077 |
| rank 8, LR 1e-3, step 40 | **0.03427** |
| rank 8, annealed LR 3e-4, step 80 | 0.03436 |

Rank 8 at step 40 was selected. The annealed continuation plateaued and did not improve validation KL32. All checkpoints at steps 10 through 80 are retained.

## Final results

Mean ± standard error over 28 paired samples:

| Variant | KL32 | Top-1 agreement | Gap recovery vs direct |
|---|---:|---:|---:|
| Direct injection | 0.06683 ± 0.00412 | 0.8817 | 0.0000 |
| Static ridge k=8 | **0.04287 ± 0.00361** | **0.9096** | **0.3586** |
| Rollout residual, rank 8 | 0.04408 ± 0.00324 | 0.9018 | 0.3405 |

Paired residual-minus-ridge KL32 was `+0.00121 ± 0.00388`, with a normal 95% interval of `[-0.00639, 0.00881]`. The residual won 8 of 28 samples and ridge won 20 of 28.

The residual recovers 34.0% of the direct-injection gap, but the strict promotion threshold is 80%. It also fails the proposed requirement to improve gap recovery by at least 0.15 over ridge.

## Interpretation

The experiment validates the training mechanism: gradients propagated through 32-step target decoding, validation KL32 improved monotonically, and rank/capacity mattered. However, a small linear residual around identity does not add reliable value over the existing static ridge map. The next controlled intervention should test nonlinear residual structure or a rollout-trained correction around the ridge output, not spend on latency.

## Artifacts

- `rank8-lr1e-3/checkpoint-step-00040.pt`: selected checkpoint
- `rank8-lr1e-3/metrics.jsonl`: training and validation trajectory
- `rank8-lr1e-3/final_samples.json`: paired final sample measurements
- `rank8-lr1e-3/final_summary.json`: final aggregate
- `selection.json`: machine-readable selection and decision
- `figures/sweep-validation.png`: hyperparameter trajectories
- `figures/final-kl32-comparison.png`: final aggregate comparison
- `figures/final-paired-ridge-vs-residual.png`: paired sample comparison
- `SHA256SUMS`: artifact checksums
