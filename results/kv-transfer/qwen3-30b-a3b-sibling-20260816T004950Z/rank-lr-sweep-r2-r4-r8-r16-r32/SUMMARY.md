# Qwen3-30B rollout-residual rank/LR sweep and ridge combination

## Corrected model-selection result

The complete direct-base grid tested ranks **2, 4, 8, 16, and 32** at learning rates **3e-4 and 1e-3** on the same frozen four-example validation set.

**Best validation KL32: 0.0160446167**

- Rank: **4**
- Learning rate: **1e-3**
- Checkpoint: **step 5**
- Validation top-1: 0.921875

| Rank | LR 3e-4: best KL32 (step) | LR 1e-3: best KL32 (step) |
|---:|---:|---:|
| 2 | 0.0165557861 (25) | 0.0163230896 (5) |
| **4** | 0.0165939331 (20) | **0.0160446167 (5)** |
| 8 | 0.0164909363 (5) | 0.0176506042 (5) |
| 16 | 0.0181350708 (5) | 0.0215034485 (5) |
| 32 | 0.0186042786 (5) | 0.0313415527 (5) |

All ten arms use identical train and validation token manifests. Lower KL32 is better. This supersedes the earlier sparse-rank conclusion that rank 2 was best.

## Best NN plus ridge

The selected rank-4/LR-1e-3 architecture was retrained on the frozen static-ridge base. Its best validation checkpoint was step 25 with KL32 **0.0219879150**.

On the same frozen 28-sample WikiText final set used by the original 30B experiment:

| Variant | Final KL32 ± SE | Top-1 |
|---|---:|---:|
| Direct cache | 0.0201449 ± 0.0031610 | 0.9308 |
| **Static ridge** | **0.0179563 ± 0.0021701** | **0.9353** |
| Ridge + selected rank-4 NN | 0.0188359 ± 0.0022611 | 0.9297 |
| Original ridge + rank-8 NN | 0.0183334 ± 0.0021505 | 0.9286 |

The selected rank-4 NN does **not** improve ridge on the final set:

- It is 0.0008796 KL32, or **4.90%**, worse than static ridge.
- Paired difference versus static ridge: 95% CI [0.0000317, 0.0017275], with 9 wins, 3 ties, and 16 losses.
- It is 0.0005025 KL32, or **2.74%**, worse than the original rank-8 ridge NN. That paired interval crosses zero: [-0.0001817, 0.0011866].

Therefore, **static ridge remains the best final-set variant**, despite rank 4/LR 1e-3 being the best direct-base validation NN.

## Graphs

[![30B rank, learning-rate, ridge, and final-set results](results-graphs.png)](results-graphs.svg)

The dashboard contains three views sourced from the retained JSON artifacts:

1. Direct-base hyperparameter selection using each arm's best checkpoint within the same 40-step budget. The green star marks rank 4/LR 1e-3, selected on the frozen four-example validation set.
2. Ridge-base validation trajectories at matched steps 5, 10, …, 80. Every rank uses the same data, validation set, 80-step budget, and staged LR schedule, with the common LR change marked at step 40.
3. Frozen 28-sample final evaluation with standard-error bars. The annotation reports the paired 95% CI for selected rank-4 ridge+NN minus static ridge.

Run `python3 plot_results.py` to regenerate both `results-graphs.png` and the scalable `results-graphs.svg`.

## Integrity and reproduction

- [`summary.json`](summary.json) contains the independently recomputed grid, final means, standard errors, paired comparisons, manifest checks, and artifact hashes.
- Run `python3 analyze_rank_lr_and_combo.py` to regenerate it from raw metrics.
- [`best-nn-ridge/final-ridge-combo/final_samples.json`](best-nn-ridge/final-ridge-combo/final_samples.json) contains all 28 paired rows.
- Final sample IDs exactly match the original 28-sample evaluation.

The remote evaluator completed and wrote all scientific outputs, then initially failed during optional plotting because an evaluation-only directory had no `metrics.jsonl`. The regression fix makes plotting skip an absent training curve. The retained remote artifact was subsequently finalized successfully with complete progress metadata and plots; scientific metrics were unchanged.
