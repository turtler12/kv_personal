# Qwen3-30B rollout-residual rank sweep

> **Superseded:** This sparse rank-2/8/32 result omitted ranks 4 and 16 and did not sweep learning rate. See [`../rank-lr-sweep-r2-r4-r8-r16-r32/SUMMARY.md`](../rank-lr-sweep-r2-r4-r8-r16-r32/SUMMARY.md) for the corrected full result. Rank 4 at LR 1e-3 is the updated winner.

## Result

The best frozen validation result is **KL32 = 0.016323089599609375** from the **direct-base rank-2** linear rollout residual at **step 5**. This is 7.52% lower than the comparable direct-base rank-8 result.

| Base cache | Rank | Best validation KL32 | Step | Validation top-1 |
|---|---:|---:|---:|---:|
| Direct | **2** | **0.0163230896** | 5 | 0.9375 |
| Direct | 8 | 0.0176506042 | 5 | 0.9297 |
| Direct | 32 | 0.0313415527 | 5 | 0.9219 |
| Ridge | 2 | 0.0230789185 | 60 | 0.9297 |
| Ridge | 8 | **0.0212326050** | 70 | 0.9062 |
| Ridge | 32 | **0.0212326050** | 5 | 0.9375 |

Lower is better. The rank-8 rows are the retained control runs from the original 30B experiment. Ranks 2 and 32 were newly trained on the same pinned Qwen3-30B-A3B Instruct-to-Thinking siblings.

## Controlled setup

- Identical 32-example FineWeb training set and frozen four-example validation set across all ranks, verified from the sample manifests.
- Linear K/V rollout residual, 32 oracle-forced rollout steps, batch size 1, seed 20260816.
- Direct-base runs: 40 optimizer steps at learning rate 1e-3.
- Ridge-base runs: 40 steps at 3e-4, then 40 steps at 1e-4.
- Validation and checkpoints every five steps.
- Selection rule: lowest validation KL32, with exact ties resolved by the earlier step.

The validation set has only four examples, so the numerical ordering is a model-selection result rather than a final-set generalization claim.

## Reproduction

Run `python3 analyze_rank_sweep.py` from anywhere to regenerate [`summary.json`](summary.json) from the retained raw metric histories and verify that every train/validation manifest matches the rank-8 reference.

Large checkpoints remain on `ubuntu@192.222.52.220` under `/home/ubuntu/kv-runs/qwen3-30b-rank-sweep-20260816T052700Z/`.
