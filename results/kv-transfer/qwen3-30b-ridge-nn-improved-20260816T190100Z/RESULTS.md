# Qwen3-30B ridge + rollout-NN campaign

## Outcome

The strongest residual trajectory was **rank 8, peak LR 3e-4, step 80**. It clearly improved the frozen 32-sample validation set, but the improvement did not reliably generalize across final sets.

**Recommendation: keep static ridge as the production winner.** The scale-0.5 residual improved pooled fresh acceptance KL32 by 0.00019073, but its paired 95% CI crossed zero and it narrowly worsened offset 84. Therefore it failed the predeclared requirement that both untouched offsets improve.

## Models and protocol

- Source: `Qwen/Qwen3-30B-A3B-Instruct-2507`
- Target: `Qwen/Qwen3-30B-A3B-Thinking-2507`
- Base: frozen static ridge mapper, SHA-256 `4dc482e7d0be2d1287407436b521798983567b2ce2230aa24c5cf5a4367eb51b`
- Residual: per-layer linear low-rank key/value delta
- Grid: ranks 8, 12, 16 by peak LR 3e-5, 1e-4, 3e-4, plus a no-KV-warmup control
- Training: 128 samples, batch 4, 120 optimizer steps, 32 rollout tokens
- Schedule: 12-step LR warmup, cosine decay to 10% of peak LR
- Objective: 12-step KV-MSE warmup, then rollout KL32; optimizer reset at the objective switch
- Selection: frozen 32-sample validation set only, matched checkpoints at steps 40, 80, 120
- Final sets: 28 samples per offset

The requested "best validation KL32" was interpreted as the lowest mean KL32 on the frozen validation set. Generalization was assessed separately and was never used to select the initial winner.

## Rank and LR sweep

Best frozen validation KL32 across matched steps:

| Rank | LR 3e-5 | LR 1e-4 | LR 3e-4 |
|---:|---:|---:|---:|
| 8 | 0.01159096 | 0.01127863 | **0.01095963** |
| 12 | 0.01125050 | 0.01110172 | 0.01098919 |
| 16 | 0.01132441 | 0.01132107 | 0.01133585 |

The rank-12, LR 1e-4 control without KV warmup reached 0.01102448 at step 80. The old rank-8 model, after posthoc scale selection, reached 0.01120758. Thus the new rank-8 trajectory was the best tested residual NN.

## Best residual NN

- Rank: **8**
- Parameters: **786,432**
- Tensor structure: 48 layers × 4 KV heads × 128 head dimension, with rank-8 A/B factors for keys and values
- Peak LR: **3e-4**
- LR schedule: 12-step warmup, then cosine to 3e-5
- KV warmup: 12 steps
- Batch size: 4
- Checkpoint: step **80**
- Checkpoint averaging: rejected because it was worse on validation
- Mean-optimal residual scale: 1.0
- Conservative residual scale: 0.5

### Frozen validation

| Variant | Ridge KL32 | Ridge + NN KL32 | Paired delta | SE | Wins / losses / ties |
|---|---:|---:|---:|---:|---:|
| Scale 1.0 | 0.01177168 | **0.01095963** | -0.00081205 | 0.00026203 | 20 / 11 / 1 |
| Scale 0.5 | 0.01177168 | 0.01101732 | -0.00075436 | 0.00020571 | 24 / 7 / 1 |

Both validation deltas have normal-approximation 95% upper bounds below zero. Scale 0.5 was frozen for the follow-up because it had more sample-level wins and lower paired uncertainty, while giving up only 0.00005770 mean KL32 versus scale 1.0.

## Generalization results

Delta is `ridge + NN - static ridge`; negative is better.

### Original scale-1.0 finals

| Offset | Ridge KL32 | Ridge + NN KL32 | Delta | Paired 95% CI | Gate |
|---:|---:|---:|---:|---:|---|
| 0 | **0.01795632** | 0.01826586 | +0.00030954 | [-0.00100170, +0.00162077] | Fail |
| 28 | **0.02066694** | 0.02071708 | +0.00005014 | [-0.00112671, +0.00122698] | Fail |

These results showed that choosing the lowest validation mean overfit the validation split.

### Conservative scale-0.5 follow-up

Offsets 0 and 28 became development diagnostics after observing the scale-1 results. The conservative rule was then frozen before opening offsets 56 and 84.

| Class | Offset | Ridge KL32 | Ridge + NN KL32 | Delta | Paired 95% CI | Wins / losses / ties |
|---|---:|---:|---:|---:|---:|---:|
| Development | 0 | **0.01795632** | 0.01831927 | +0.00036294 | [-0.00046391, +0.00118979] | 15 / 13 / 0 |
| Development | 28 | 0.02066694 | **0.02028111** | -0.00038583 | [-0.00119441, +0.00042275] | 18 / 9 / 1 |
| Fresh acceptance | 56 | 0.02194541 | **0.02154432** | -0.00040109 | [-0.00116293, +0.00036076] | 15 / 12 / 1 |
| Fresh acceptance | 84 | **0.01968602** | 0.01970564 | +0.00001962 | [-0.00076298, +0.00080222] | 16 / 11 / 1 |
| Fresh pooled | 56 + 84 | 0.02081571 | **0.02062498** | -0.00019073 | [-0.00073469, +0.00035322] | 31 / 23 / 2 |

The fresh pooled mean is 0.92% lower than ridge, but the effect is not statistically resolved and the residual missed the predeclared both-offset gate because offset 84 increased by 0.00001962.

## Whole-result acceptance recheck

The final feedback loop was rerun over the entire campaign after all work completed. The verifier reported **57/57 evidence checks passed** for campaign completeness, matched checkpoints, identical frozen splits, validation-only selection, packaged-checkpoint final loading, recomputed per-sample means, train/validation/final disjointness, pairwise offset disjointness, public outputs, and saved graphs. The project public CLI exposed all new controls, focused integration tests passed 23/23, and the full suite passed 233 with 1 skipped.

The requirement-level result was: 6 evidence requirements passed, while `residual_must_improve_both_fresh_offsets` failed. The observed deltas were -0.00040109 at offset 56 and +0.00001962 at offset 84. This independently confirms the production recommendation of static ridge.

## What changed in the trainer

- True gradient accumulation with deterministic sample indexing
- Warmup plus cosine LR schedule
- KV reconstruction warmstart with optimizer reset at the MSE-to-KL switch
- Posthoc residual shrinkage sweeps without retraining
- Paired ridge-versus-residual validation statistics
- Runtime scale preserved in packaged checkpoints and inference loaders
- Missing-checkpoint guards and checkpoint provenance
- Adjacent-checkpoint averaging
- Separate metrics for KV-MSE and KL32

Validation of the implementation passed Ruff, 19 focused residual tests, and the current full `real_kv_transfer` suite: 233 passed and 1 skipped. Remote H100 smoke tests also exercised training, paired evaluation, scale packaging, packaged-checkpoint final loading, and inference loading.

## Artifacts

- Main graph: [`results-graphs.png`](results-graphs.png)
- PDF graph: [`results-graphs.pdf`](results-graphs.pdf)
- Machine-readable summary: [`results-summary.json`](results-summary.json)
- Grid selection: [`grid_selection.json`](grid_selection.json)
- Initial selection: [`selection.json`](selection.json)
- Conservative protocol: [`conservative-scale-followup/protocol.json`](conservative-scale-followup/protocol.json)
- Packaged conservative residual: [`conservative-scale-followup/best-model/checkpoint.pt`](conservative-scale-followup/best-model/checkpoint.pt)
- Whole-result verification: [`verification-report.json`](verification-report.json)
- Acceptance verifier: [`verify_results.py`](verify_results.py)
- Reproducible analyzer: [`analyze_results.py`](analyze_results.py)
- Complete integrity manifest: [`SHA256SUMS`](SHA256SUMS)

The local folder contains 1.1 GB and 293 files, including every grid checkpoint, metric log, sample manifest, per-sample validation/final record, packaged checkpoint, figure, and console log.
