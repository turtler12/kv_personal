# Norm-balanced v008: does not advance

The fixed 128-update treatment failed its preregistered development comparison.
On the identical fresh DEV36–59 panel, mapped accuracy stayed at 11/24 (45.8%)
at 16K and declined from 11/24 to 10/24 (41.7%) at 32K. Composition stayed at
1/8 at 16K and declined from 1/8 to 0/8 at 32K. Lookup remained 2/8 and prose
8/8 at both lengths. The required two additional mapped answers and one
additional composition answer at each length were not achieved. This candidate
is not promoted; the campaign remains incomplete and FINAL outcomes remain unread.

The treatment changes only the weight of the existing fact-cache loss. All 128
TRAIN updates and probe-state invariants completed, with both LMs frozen and
zero LM gradients. Applied coefficients ranged from 0.47563 to 1177.62221 with
no bound hits. This shows that a material nominal auxiliary-gradient contribution
was executed. It does not show improved cache reconstruction or task quality.
Training took 3136.68 seconds and peaked at 29.04 GB process-group RSS.

The common initialization was SHA767e6b3afe4a5da4256241468e679f7feed5122e4f74cd887fa6718643df9b6a.
The fixed prior fact-v007 endpoint was SHA59a7a4039c3bb0de096c5dadbc29766a151230d6ea714977ff4963c078474026.
The new fixed step128 endpoint was SHA6e85e41090a739e9159131b99bb0ffee66bc84b4852b7b7042e9e481f0ba9610.
Selection was independent of intermediate DEV monitoring. Checkpoint bytes stay
on Lily; bound workers and admission verified their hashes. Local evidence
cross-checks those receipts rather than independently hashing downloaded weights.

## Baselines and cache integrity

All seven arms ran on 24 cases per length, eight of each task, for both candidates.
Native and split-native each scored 24/24 at both lengths. Zero-source and
no-context scored 0/24 throughout. Wrong-source counterfactual following was
5/24 for both candidates at 16K, and 7/24 control versus 6/24 treatment at 32K.
The source arm scored 16/24 at 16K and 14/24 at 32K for both. This source arm
decodes its own augmented, reconstructed cache; it is not an independent
full-prompt source baseline.

Both candidates failed the unchanged native reconstruction criterion on
dev-b32768-prose-00041-AF40440C28. Native generated `Bellweather in 2049.` and
split-native generated `Bellweather in 2049`; punctuation token1046 makes the
greedy sequences unequal. Both terminated, and recorded first-logit cosine
0.9999446869 and maximum absolute error0.1875 pass their numerical thresholds.
Equal answer correctness does not override the exact-token requirement. The
remaining 47 native comparisons in each evaluation passed their recorded gates.

Independent audit verified matching case contents/hashes, saved-answer scoring,
summaries, fixed-checkpoint provenance, and receiver forward lengths. All mapped
calls begin with the short receiver suffix and continue with single tokens; the
hash-bound path inserts translated KV without receiver context prefill. Evaluation
freezing is a deployed-code invariant, separate from the 128 explicit training
freeze receipts. Actual evaluation logits and per-call position tensors were not
saved, so numerical metrics and positions cannot be independently recomputed from
raw tensors. These limitations are retained in the audit.

## Systems measurements

Both frozen BF16 LMs ran on Lily's H100 pair: Qwen and the FP32 mapper on CUDA0,
Ministral on CUDA1. Transferred KV is BF16; local CUDA Tensor.to transport is
included in translation timing, and peer access is available.

For the treatment, mean warm first-token handoff was 808.50 ms versus native
1108.30 ms at 16K, and 1519.16 ms versus native2659.11 ms at 32K. Warm handoff
was faster on all eight timed cases per length. Paired case-bootstrap 95%
intervals for native-minus-warm savings were295.06–304.51 ms and
1130.72–1148.25 ms respectively. Each case has three retained alternating-order
repeats after a discarded warmup; repeats are not treated as independent cases.

Adding each case's single observed source prefill gives derived source-inclusive
means1492.85 ms and3329.97 ms. These are slower than native on every timed case.
They are not repeated cold end-to-end measurements. No cold speedup is claimed.
Treatment mean full-answer warm times over all24 cases were1057.84 ms and
1783.90 ms; derived source-inclusive totals were1745.61 ms and3597.12 ms.
These include variable generated lengths and incorrect answers.

Treatment case-level peak allocated GPU memory across all evaluation arms was
24.87/33.52 GB at16K and32.30/39.16 GB at32K on source/receiver respectively.
This is allocator peak evidence, not standalone serving occupancy or measured
GPU utilization. Full control and treatment timings, retained per-case values,
memory, token ranges, and bootstrap method are in
`norm-balanced-v008-operator/paired-systems-v008.json`.

## Preserved evidence

- Preregistered design: `NORM-BALANCED-V008-DEVELOPMENT-PLAN.md` and adjacent design/resource/control JSON.
- Training: `norm-balanced-v008-operator/status-20261014T155607567211Z` and `training-completion-root-review.json`.
- Control: `norm-balanced-v008-operator/status-20261014T161307794056Z`.
- Treatment: `norm-balanced-v008-operator/status-20261014T163805270341Z`.
- Independent audit: `norm-balanced-v008-operator/paired-independent-audit-v008.json`; auditor has 11 mutation/gate regression checks.
- Systems reproduction: `norm-balanced-v008-operator/summarize_systems_v008.py`.

Successful execution, warm latency savings, and cache-integrity measurements
remain separate from the failed quality and native reconstruction gates.
