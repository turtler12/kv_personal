# Qwen3-30B improved ridge-residual live performance

This directory tracks the running `qwen3-30b-ridge-nn-improved-20260816T190100Z` campaign with one continuously updated, clearly labeled performance graph.

- [`live-performance.png`](live-performance.png): current graph.
- [`live-performance.svg`](live-performance.svg): vector graph.
- [`live-performance-data.json`](live-performance-data.json): latest machine-readable snapshot.
- [`update_live_performance.py`](update_live_performance.py): read-only remote collector and renderer.
- [`final-acceptance.md`](final-acceptance.md): automatic final verdict, or the exact blockers while finals are pending.
- [`final-acceptance.json`](final-acceptance.json): machine-readable paired final analysis.
- [`analyze_final_acceptance.py`](analyze_final_acceptance.py): public final-verdict interface.
- [`run_campaign.sh`](run_campaign.sh): frozen remote campaign launcher.

Each refresh also saves discoverable copies at
[`graphs/qwen3-30b-ridge-nn-live-performance.png`](../../../graphs/qwen3-30b-ridge-nn-live-performance.png)
and
[`graphs/qwen3-30b-ridge-nn-live-performance.svg`](../../../graphs/qwen3-30b-ridge-nn-live-performance.svg).

The validation panel only compares candidates measured on the same frozen 32-sample split. Lines show the recorded raw `α=1` checkpoints at steps 40, 80, and 120. Stars show the exact selected-alpha evaluation at the chosen checkpoint. Legacy candidates have point-only markers because they were re-evaluated on this split at only one retained checkpoint. These are selection results, not unbiased final estimates.

While finals are pending, the graph shows validation improvement over the static-ridge baseline. Once all required finals complete, the same graph switches to improvement over ridge on each untouched final set. It never compares absolute KL32 across different sample sets.

Refresh once:

```bash
python3 results/kv-transfer/qwen3-30b-ridge-nn-improved-20260816T190100Z/update_live_performance.py
```

Watch until all tracked workflows finish, checking every five minutes:

```bash
python3 results/kv-transfer/qwen3-30b-ridge-nn-improved-20260816T190100Z/update_live_performance.py \
  --watch --interval-seconds 300 --max-hours 48
```

The updater only reads the two experiment hosts over SSH. It writes canonical and top-level graph files atomically so a viewer never sees a partially rendered artifact.

Require a completed final verdict from the current snapshot:

```bash
python3 results/kv-transfer/qwen3-30b-ridge-nn-improved-20260816T190100Z/analyze_final_acceptance.py \
  --require-complete
```

This returns exit code 2 while required final artifacts are absent. A complete verdict requires two disjoint improved-candidate n=28 finals, the comparable legacy n=28 final, matching per-sample artifacts and content hashes, the declared holdout offsets, and paired 95% intervals. It also verifies that the packaged model and both improved finals match the validation-selected checkpoint, rank, scale, mapper, and residual type. Validation metrics are provenance only and never enter the final verdict.

The final launcher resumes the packaged validation-selected checkpoint. The runner also detects evaluation-only packaged checkpoints as a safety net, so a copied selected checkpoint cannot be silently discarded and replaced by a fresh training trajectory.

The live campaign records that correction in `protocol-hotfix.json`, including pre-change and deployed runner digests plus compile and packaged-checkpoint smoke checks. Final acceptance requires this record to pass validation.
