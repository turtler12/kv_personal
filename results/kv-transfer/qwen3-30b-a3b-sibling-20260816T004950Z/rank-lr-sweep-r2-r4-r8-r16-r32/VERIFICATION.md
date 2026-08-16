# Retrospective whole-result verification

Run after the complete rank/LR sweep, ridge-combo training, final evaluation, and plotting repair were finished.

## Requirement-to-check traceability

| Requirement / public output | Acceptance check rerun over whole result | Observed result |
|---|---|---|
| Test ranks 2, 4, 8, 16, and 32 | Parsed every direct candidate's raw `metrics.jsonl` and required the exact rank set at both LRs | 10/10 rank/LR arms present and complete |
| Account for learning rate | Required LR grid `{3e-4, 1e-3}` for every requested rank | Both rates present for all five ranks |
| Controlled comparison | Compared train/validation token manifests for all ten arms and required validation at steps 5 through 40 in increments of 5 | All manifests byte-identical by digest; all checkpoint grids complete |
| Report best validation KL32 | Recomputed every minimum directly from raw validation rows, without trusting `summary.json` | Rank 4, LR 1e-3, step 5, KL32 `0.01604461669921875`, top-1 `0.921875` |
| Train best NN on ridge | Checked `selected_nn.json` against recomputed winner, then parsed ridge-combo training metrics | Selected provenance matches exactly; ridge-combo best is step 25, validation KL32 `0.0219879150390625` |
| Evaluate ridge + best NN | Recomputed means from all raw final rows and compared with evaluator summary | 28 unique rows; ridge + NN KL32 `0.018835885184151784`; static ridge `0.017956324986049106` |
| Preserve paired final protocol | Compared final sample IDs and order with the original 28-sample sequential evaluation | Exact ID and order match |
| Large-checkpoint integration boundary | Loaded remote selected and evaluation checkpoints, checked format, rank/base/mapper provenance, step, parameter names, and every model tensor | Exact semantic model-state handoff passed. Serialized file hashes differ because evaluation rewrites `checkpoint.pt` after loading |
| Public CLI | Ran `python -m ...residual_rollout --help` and required rank, LR, base mode, final samples, and split-device options | Public options present and command exited successfully |
| Reproducibility interface | Ran `analyze_rank_lr_and_combo.py` from the retained bundle | Summary regenerated successfully with identical selected and final metrics |
| Evaluation-only plotting failure | Exercised the regression through the residual-rollout tests and required final plots, metrics, progress, and completion markers | Repaired artifact is complete; `curves.png`, `final-kl32.png`, `metrics.jsonl`, and complete progress all present |
| Packaging | Required no untracked files inside the experiment bundle, no tracked `.pt` files, no retained file over 100 MB, and all referenced reports/artifacts nonempty | Packaging boundary passed; large checkpoints remain remote |

## Broader regression and integration coverage

- Full `research/tests/real_kv_transfer` suite: **208 passed**.
- Focused residual-rollout suite: **16 passed**.
- Whole-result requirement trace: **passed**.
- Public CLI and analyzer invocation: **passed**.
- Remote semantic checkpoint handoff: **passed**.
- Artifact packaging boundary: **passed**.

## Verified conclusion

The whole-result pass reported the same corrected winner: **rank 4, LR 1e-3, step 5, validation KL32 `0.01604461669921875`**. The requested ridge combination completed, but its final KL32 is **4.90% worse than static ridge**, so static ridge remains the best final-set variant.
