# Qwen3-30B intermediate rollout-residual ranks

## Result

Adding ranks 4 and 16 changes the selected model. Across the complete **2, 4, 8, 16, 32** sweep, the best frozen validation result is:

- **Validation KL32: 0.01604461669921875**
- **Rank: 4**
- **Base cache: direct**
- **Checkpoint: step 5**
- Validation top-1: 0.921875

This KL32 is 9.10% lower than the direct-base rank-8 control.

| Base cache | Rank | Best validation KL32 | Step | Validation top-1 |
|---|---:|---:|---:|---:|
| Direct | 2 | 0.0163230896 | 5 | 0.9375 |
| Direct | **4** | **0.0160446167** | 5 | 0.9219 |
| Direct | 8 | 0.0176506042 | 5 | 0.9297 |
| Direct | 16 | 0.0215034485 | 5 | 0.9141 |
| Direct | 32 | 0.0313415527 | 5 | 0.9219 |
| Ridge | 2 | 0.0230789185 | 60 | 0.9297 |
| Ridge | 4 | 0.0227432251 | 40 | 0.9297 |
| Ridge | 8 | 0.0212326050 | 70 | 0.9062 |
| Ridge | 16 | 0.0217208862 | 40 | 0.9062 |
| Ridge | 32 | 0.0212326050 | 5 | 0.9375 |

Lower is better.

## Controls

- The same 32 FineWeb training examples and frozen four-example validation set were used for every rank. All ten sample manifests match the rank-8 reference.
- Linear K/V rollout residual, 32 oracle-forced rollout steps, batch size 1, seed 20260816.
- Direct-base runs used 40 optimizer steps at learning rate 1e-3.
- Ridge-base runs used 40 steps at 3e-4 followed by 40 steps at 1e-4.
- Validation and checkpoints were recorded every five steps.
- Selection used the lowest validation KL32, breaking exact ties by earlier step.

The frozen validation set has only four examples. This is a checkpoint-selection result, not a final-set generalization estimate.

## Evidence

Run `python3 analyze_full_rank_sweep.py` to regenerate [`full_summary.json`](full_summary.json) from the retained raw metrics and recheck sample identity.

Large rank-4 and rank-16 checkpoints remain on `ubuntu@192.222.52.220` under `/home/ubuntu/kv-runs/qwen3-30b-rank-sweep-middle-20260816T081740Z/`.
