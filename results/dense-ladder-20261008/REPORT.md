# Expanded Qwen3 KV-transfer pilot — completed

Completed 44 directed comparisons across 12 pinned public Qwen3 checkpoints on one H100 80GB: post-trained 0.6B, 1.7B, 4B, 8B, 14B and 32B; corresponding Base models through 14B; and 4B-Instruct-2507. Ten independent adapters cover both directions of each adjacent size pair. The other 34 comparisons reuse those adapters with Base or Instruct endpoint weights, without retraining.

**Main finding:** 4B↔8B transfer retains much of the native accuracy in this pilot. Performance across the broader ladder and checkpoint substitutions is inconsistent, with several directions near the no-source baseline. These results do not establish reliable arbitrary subprompt routing.

## Measured trained directions

Values below are translated accuracy versus native receiver accuracy. All use the same 128 held-out questions; bracketed intervals are paired 95% bootstrap intervals for translated minus native, in percentage points.

- 0.6B Post → 1.7B Post: **44.53% vs 68.75%**; difference -24.22 pp [-35.16, -14.06].
- 1.7B Post → 0.6B Post: **58.59% vs 46.88%**; difference +11.72 pp [+2.34, +21.09].
- 1.7B Post → 4B Post: **21.88% vs 71.09%**; difference -49.22 pp [-58.59, -39.84].
- 4B Post → 1.7B Post: **21.88% vs 68.75%**; difference -46.88 pp [-57.81, -35.94].
- 4B Post → 8B Post: **71.88% vs 75.00%**; difference -3.12 pp [-11.72, +4.71].
- 8B Post → 4B Post: **68.75% vs 71.09%**; difference -2.34 pp [-10.94, +5.47].
- 8B Post → 14B Post: **45.31% vs 78.91%**; difference -33.59 pp [-43.75, -23.44].
- 14B Post → 8B Post: **42.19% vs 75.00%**; difference -32.81 pp [-42.97, -22.66].
- 14B Post → 32B Post: **40.62% vs 86.72%**; difference -46.09 pp [-54.69, -37.50].
- 32B Post → 14B Post: **21.09% vs 78.91%**; difference -57.81 pp [-67.19, -48.44].

The 4B→8B wrong-cache control scores 23.44%, versus 71.88% with the correct translated cache. Its −3.12 pp native gap has an interval spanning zero; this small experiment does not prove equivalence. The 1.7B→0.6B improvement is exploratory: intervals are nominal, without correction for testing many directions.

Weight reuse is pair dependent. Instruct-4B→8B reaches 71.09% and Base-4B→8B reaches 64.84% using the hybrid 4B→8B adapter. Base-8B→14B reaches only 24.22%, versus 45.31% with the hybrid 8B source and 78.91% native 14B. The CSV includes all 44 comparisons and sender-native baselines.

## Figures and complete measurements

![Aggregate controls and weight-variant matrix](/Users/medha/Desktop/yc/kv_cache/results/dense-ladder-20261008/overview/overview.png)

[Overview SVG](/Users/medha/Desktop/yc/kv_cache/results/dense-ladder-20261008/overview/overview.svg) · [All 44 comparisons, CSV](/Users/medha/Desktop/yc/kv_cache/results/dense-ladder-20261008/comparison-summary.csv) · [Per-task measurements, CSV](/Users/medha/Desktop/yc/kv_cache/results/dense-ladder-20261008/task-plots/per-task-cells.csv)

![Accuracy on each downstream benchmark](/Users/medha/Desktop/yc/kv_cache/results/dense-ladder-20261008/task-plots/per-task-accuracy.png)

![Per-task change from native receiver accuracy](/Users/medha/Desktop/yc/kv_cache/results/dense-ladder-20261008/task-plots/per-task-delta-native.png)

[Per-task accuracy SVG](/Users/medha/Desktop/yc/kv_cache/results/dense-ladder-20261008/task-plots/per-task-accuracy.svg) · [Per-task delta SVG](/Users/medha/Desktop/yc/kv_cache/results/dense-ladder-20261008/task-plots/per-task-delta-native.svg) · [Native controls](/Users/medha/Desktop/yc/kv_cache/results/dense-ladder-20261008/plots/pilot__qwen3-hybrid-canonical-chat-wire-v1__teacher-forced-summed-logprob-v2__p1-256__p2-32__d299a4d7153d/native-controls.png) · [All matrix artifacts](/Users/medha/Desktop/yc/kv_cache/results/dense-ladder-20261008/plots/index.json)

## Protocol and limits

- Independent Dense Latent Communication implementation: frozen sender/receiver models; learned tokenwise K/V maps with the paper’s fixed depth mapping; sender RoPE removed and receiver RoPE applied. The ladder spans 28 to 64 layers; the Instruct variant also changes RoPE theta.
- **Pilot budget:** 256 reconstruction updates over 128 OpenHermes training examples, then 32 supervised updates over 16 validated receiver-self traces selected from 64 ARC-Challenge training questions. This is separate from the 30,000/2,000-update paper-budget campaign. Each direction received the same update budget, not the same compute.
- **Evaluation:** 32 questions each from ARC-Challenge, MMLU-Redux, MedQA and OpenBookQA, for 128 unique held-out questions. The 14,336 result rows repeat these questions across conditions; they are not independent questions. Inputs over 512 source tokens were excluded; retained questions were not truncated.
- Accuracy uses teacher-forced summed log probability of complete `Answer: <label>` continuations. This is multiple-choice accuracy, not free-form generation accuracy. The receiver gets no source question/options in its unaware suffix.
- Every variant receives identical canonical Qwen3 hybrid chat token IDs. Base and Instruct scores measure weight substitution under this shared protocol, not optimal native templates. No task-specific model fine-tuning was performed; the model variants are official public checkpoints.
- Native uses the receiver’s own cache for the same question. No-source removes the prefix. Wrong-cache uses another question’s mapped cache, deranged within benchmark. Macro and micro accuracy coincide because each benchmark contributes 32 questions.
- Intervals use 2,000 deterministic task-stratified bootstrap resamples. Native differences pair exact question IDs. Close rankings are uncertain with this small sample and one adapter-training seed.
- These are adjacent, single-hop translations. Non-adjacent all-pairs transfer, chained A→B→C caches, arbitrary chat-boundary handoffs, long contexts, transport costs and routing latency remain untested.
- Low scores have no detected nonfinite-gradient or layer-geometry error. Several adapters collapse toward the no-source answer preference despite active gradients. Insufficient training is plausible, not a proven cause; held-out reconstruction error and converged training were not measured.

## Verification and reproducibility

49 local tests passed; Ruff and Python compilation passed. The full result audit verified 44 edges and 12 baselines, 14,336 rows, 57,344 finite candidate scores, and 5,632 wrong-cache score replays with zero issues. All 2,880 optimizer updates were logged in sequence with finite, nonzero gradients. Cache, sample, model-revision and checkpoint receipts agree. The 32B training and evaluations completed on the single assigned H100.

[Implementation and commands](/Users/medha/Desktop/yc/kv_cache/research/dense_ladder/README.md) · [Result audit](/Users/medha/Desktop/yc/kv_cache/results/dense-ladder-20261008/evidence/evaluation-audit.json) · [Training audit](/Users/medha/Desktop/yc/kv_cache/results/dense-ladder-20261008/evidence/training-diagnostics.json) · [Checkpoint audit](/Users/medha/Desktop/yc/kv_cache/results/dense-ladder-20261008/evidence/evaluation-checkpoint-audit.json) · [Campaign manifest](/Users/medha/Desktop/yc/kv_cache/results/dense-ladder-20261008/evidence/campaign-manifest.json) · [Question sample](/Users/medha/Desktop/yc/kv_cache/results/dense-ladder-20261008/evidence/sample/eval.jsonl)

The original full-budget 4B/8B/14B six-direction campaign resumed after the pilot exited successfully. Its 8B→4B training advanced beyond paused step 15,629. That campaign remains in progress; its results are not mixed into these plots. Larger training budgets for the expanded ladder have not been run.

[Resume evidence](/Users/medha/Desktop/yc/kv_cache/results/dense-ladder-20261008/evidence/paper-resume-progress.json) · [Protocol specification and paper references](/Users/medha/Desktop/yc/kv_cache/docs/dense-latent-replication-spec.md)
