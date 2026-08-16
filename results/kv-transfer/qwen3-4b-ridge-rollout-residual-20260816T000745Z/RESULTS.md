# Qwen3-4B rollout residual on top of ridge

## Decision

**GO for replication and a larger held-out evaluation.** The rank-8 rollout residual trained on top of the frozen ridge mapper reduced KL32 from `0.04287` to `0.03813` on the same frozen 28-sample WikiText window. This is not yet a production promotion because total gap recovery is `42.9%`, below the 80% gate.

## Protocol

- Direction: `Qwen3-4B-Instruct-2507 -> Qwen3-4B-Thinking-2507`
- Frozen base: retained static ridge k=8 mapper
- Learned component: per-layer, per-KV-head rank-8 linear residual
- Objective: oracle-forced KL over 32 target-greedy rollout steps
- Training: 32 FineWeb samples; validation: four held-out FineWeb samples
- Final evaluation: the same 28 WikiText chunks used by the previous strict gate, offset 0 and 1,024-token prompts
- Hardware: dual-H100 host, one candidate per GPU during the sweep
- Code commit: `359ff91`
- Mapper SHA-256: `d30d77e86b3f98891a12847c230d5f59f9486794427ec97c19bf6c1061fe8eb7`

## Optimization

| Candidate | Best step | Held-out KL32 |
|---|---:|---:|
| rank 8, LR 1e-3 | 40 | 0.02853 |
| rank 8, LR 3e-4 then 1e-4 | 80 | 0.02664 |
| rank 16, LR 3e-4 | 40 | 0.02750 |


Rank 8 at step 80 was selected. It began at LR 3e-4 for 40 steps and continued at LR 1e-4 through step 80.

## Final results

Mean ± standard error over 28 paired samples:

| Variant | KL32 | Top-1 agreement | Gap recovery vs direct |
|---|---:|---:|---:|
| Direct injection | 0.06683 ± 0.00412 | 0.8817 | 0.0000 |
| Static ridge k=8 | 0.04287 ± 0.00361 | 0.9096 | 0.3586 |
| Ridge + rollout residual | **0.03813 ± 0.00289** | **0.9163** | **0.4295** |

The residual reduced KL32 by **11.1% relative to ridge**. Paired residual-minus-ridge KL32 was `-0.00474 ± 0.00114`, with a normal 95% interval of `[-0.00696, -0.00251]`. It won 24 samples, lost three, and tied one.

Compared with the earlier residual around direct transfer (`0.04408`), putting the residual around ridge reached `0.03813`.

## Verification

- The selected checkpoint independently loaded as step 80 with `base_mode=ridge` and the recorded mapper digest.
- Remote and retrieved SHA-256 hashes matched for the code, selected checkpoint, final rows, summary, and sample manifest.
- Recomputing all means and paired statistics from the 28 raw rows reproduced the stored summary and selection.
- All artifact checksums and PNG decodes passed. Ruff passed and the focused tests passed in the GPU environment (`10 passed`).

## Caveats

- `n=28` is small and the chunks come from one corpus window. Replicate on a larger, more diverse holdout before promotion.
- This evaluates oracle-forced KL32 and top-1 agreement, not free-generation judged quality.
- Gap recovery improved by only 0.071 over ridge and remains below the strict 0.8 total-recovery gate.
- Dataset tokenization emitted a maximum-length warning for the concatenated corpus stream; actual model inputs were explicitly bounded.

## Artifacts

- `rank8-lr3e-4/checkpoint-step-00080.pt`: selected checkpoint
- `rank8-lr3e-4/final_samples.json`: paired final measurements
- `rank8-lr3e-4/final_summary.json`: final aggregate
- `selection.json`: machine-readable selection and statistics
- `figures/sweep-validation.png`: optimization trajectories
- `figures/final-kl32-comparison.png`: direct, ridge, and both residual variants
- `figures/paired-ridge-vs-residual.png`: paired final comparison
- `SHA256SUMS`: artifact integrity manifest
