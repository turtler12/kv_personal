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

### Matched-step visualization

[![Matched-step 4B validation trajectories](figures/matched-step-validation.png)](figures/matched-step-validation.svg)

The new figure separates two controlled comparisons rather than treating rank and LR as one axis:

- Rank 8 versus rank 16 at fixed LR 3e-4 and matched steps 10, 20, 30, and 40.
- LR 1e-3 versus LR 3e-4 at fixed rank 8 and matched steps through 40. Only the selected lower-LR arm continues to step 80, annealing to 1e-4 after step 40.

All arms use the same 32 training and four validation sequences. Validation KL32 need not decrease monotonically because stochastic training optimizes minibatch train loss, not this small held-out estimate. Run `python3 make_matched_step_figure.py` to regenerate the PNG and SVG from raw `metrics.jsonl` files.

## Final results

Mean ± standard error over 28 paired samples:

| Variant | KL32 | Top-1 agreement | Gap recovery vs direct |
|---|---:|---:|---:|
| Direct injection | 0.06683 ± 0.00412 | 0.8817 | 0.0000 |
| Static ridge k=8 | 0.04287 ± 0.00361 | 0.9096 | 0.3586 |
| Ridge + rollout residual | **0.03813 ± 0.00289** | **0.9163** | **0.4295** |

The residual reduced KL32 by **11.1% relative to ridge**. Paired residual-minus-ridge KL32 was `-0.00474 ± 0.00114`, with a normal 95% interval of `[-0.00696, -0.00251]`. It won 24 samples, lost three, and tied one.

Compared with the earlier residual around direct transfer (`0.04408`), putting the residual around ridge reached `0.03813`.

## Evidence-supported explanation

The two stages solve different problems. Static ridge aligns source KV states to the target's state space using a closed-form token-level fit. The residual begins from that stronger cache and is trained through 32 target decoding steps, so it can prioritize corrections that matter to downstream predictions rather than re-learning the whole alignment.

The paired data has the signature expected from that explanation: residual improvement correlates with the error left by ridge (`Pearson r=0.72`). The hardest ridge-error quartile gained `0.01060` KL32 on average, versus `0.00259` for the easiest quartile, a `4.1×` difference. This supports the mechanism but does not prove it causally.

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
- `figures/why-ridge-plus-residual-works.png`: explanatory result and mechanism summary
- `SHA256SUMS`: artifact integrity manifest
