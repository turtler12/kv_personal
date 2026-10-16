# ROUND 3 — W-A2: anchor-aware distillation, 14B→72B (yash, quality-only)

Owner: scorpion. Branch `manifold-1015`. Host **yash** (82.70.210.241), 8×A100-SXM4-**40GB**
(not 80GB as planned), me-west-1, full bootstrap this round. Per CLAUDE.md rule 8 **no A100
number here is a timing number**; all TTFT references are W-B's H100 measurements.

Goal (stretch): anchor-aware distillation on the 14B line → mean quality > **.800**
(= 32B native), which with the 14B pipeline's measured TTFT (W-B: 4448 ms @ m1024
optimized) would dominate 32B native (5805 ms).

## Verdict up front: NEGATIVE, high confidence

**1017_aa14b loses to the round-2 champion at every deployable anchor and never
approaches .800.** Anchor-aware distillation on 14B r64 reproduces W-A's 7B failure mode
exactly: the anchored held-out KL optimizes train/deploy co-adaptation, not deployed
quality, and the anchor optimum shifts right (toward ~2–3× the training m) without the
curve ever crossing the champion's mean.

| arm (n=150, letters, ctx, seed 0) | QuALITY | ContractNLI | mean |
|---|---|---|---|
| champion r64 + anc1k (hannah, r2) | .767 | .713 | .740 |
| champion r64 + anc1k — **yash gate** | .760 | .713 | .737 |
| **aa14b + m1024** (matched anchor) | .713 | .700 | .707 |
| aa14b + m1536 | .700 | .713 | .707 |
| aa14b + m2048 | .740 | **.727** | .733 |
| aa14b + m3072 (diagnostic, over 32B TTFT budget) | **.773** | .673 | .723 |
| 32B native (target) | .872 (n=500) | .716 (n=500) | **~.800** |

Notes on the shape (mirrors raccoon's 7B shift-grid):
- The deployed-m optimum **moved** from the training m=1024 to ≥2048: QuALITY rises
  monotonically (.713 → .700 → .740 → .773) while the champion's grid FELL past 1024.
  The AA mapper learned to lean on the natively recomputed tail, not to map better.
- ContractNLI peaks at m2048 (.727, the best 14B-line CNLI point of the campaign) then
  collapses at m3072 (.673) — the two benches' optima diverge, so no single operating
  point gets both.
- Anchored held-out KL was **monotone-excellent the whole fit** (base 2.297 → 0.1288
  @ step 154 of 160, no early stop) and still produced a worse deployed arm: the
  seventh campaign instance of "KL ranks checkpoints, not configs", and the second
  (after W-A) showing anchored KL is co-adaptation-confounded as a config signal.

## Dominance stats (tools/dominance_stats.py, 10k doc-clustered bootstrap, W-D clusters)

Raw: `raw/dominance-aa14b-yash.json`. Best deployable point (m2048) vs **32B native**:
pooled Δ = **−.067** [−.120, −.017], P(>) = .006 — decisively below the dominance target.
QuALITY alone Δ = −.140 [−.213, −.067], P = .000. Even vs **14B native** the pooled delta
is −.010 [−.057, +.037] (P = .33): the AA arm does not even clear the one-rung-down bar
the champion already ties. m1024 (matched) vs 32B: pooled −.093, P < .001. m3072 vs 32B:
pooled −.077, P = .010. There is no (quality, TTFT) point on this mapper that dominates
anything the champion doesn't already.

## What this closes (taken with W-A's 7B result)

Anchor-aware distillation at fixed budget is **falsified on both tested lines**
(7B ν4/r16 and 14B ν2/r64 — both of round 2's caveat axes). Consistent cross-line
signature: matched-anchor regression, rightward optimum shift, same-or-worse mean at
the shifted optimum, large m0 collapse (7B) / CNLI-QuALITY divergence (14B). The idea's
one residual open door is a steps/lr study at the shifted deployment point (train at m,
deploy at 2m was never trained FOR), but nothing in this data says it closes the −.067.

## Reproduction / provenance

- Config `sweeps/1017_aa14b.json` = 1015v_rank64 + `learned.context_len` 4096 +
  `learned.anchor_tokens` 1024 (raccoon's mechanism, commit 37dfe004), seed 0,
  run_hash `175102cc0dc6`, store tag `kv-n1280-L4k-st160-8296d47d`. CPU tests
  `tests/kvt/test_distill_anchor.py` 7/8 on yash (the 1 failure is a harness bug in the
  detach-control, reported to W-A; mechanism equality tests all pass).
- **Cross-hardware gate PASSED** before any fit: hannah's r64 mapper (sha256-identical,
  digest `72e85effea75`) + anc1k re-evaluated on yash = QuALITY .760 (114/150; hannah
  115/150 — one item flipped), CNLI .713 bit-exact. Raws
  `raw/anchor-q25-14B-q25-72B-*-m1024-gate-yash.json`.
- **Stage-1 base cache reuse (coordinator-approved):** nipun's
  `ridge_distill_base-21af9e6a3c2d217c` (fp64 CPU suffstats fit from H100 captures) was
  alias-copied to the A100-computed key `f5ddcf788b517ad3` — `capture_gpu` is a
  provenance field in `basecache.base_key`, and the gate above is the empirical license.
  Provenance JSON beside the cache on yash
  (`_base_cache/ALIAS-f5ddcf788b517ad3.provenance.json`); loader verified the artifact
  digest and reported the exact H100 NRMSE (.4234) on hit. Distill context_len does NOT
  enter the base key (verified in learn.py/basecache.py before the run).
- Fit: 160/160 steps (no early stop), eff_batch 8, `KVT_STAGE1_MOMENTS=force
  --fit-device cpu`, 72B student sharded `cuda:0-5`, 14B source `cuda:6`; best anchored
  held-out KL 0.1288 @ step 154; mapper digest `f0af1beac548`. Log on yash
  `~/logs/fit-q25-14B-1017_aa14b-v2.log` (~5.2 h wall).
- Evals: `tools/anchor_eval.py`, 72B on `cuda:0,1,2,3,4`, each point its own run dir;
  per-row `mapper_digest` verified = `f0af1beac548` for every aa arm and `72e85effea75`
  for the gate (the round-2 rc-collision gotcha does not recur here).
- Raws in `raw/`: `aa14b-{quality,contractnli}-m{1024,1536,2048,3072}.json`,
  gate files, `dominance-aa14b-yash.json`.
- Skipped by design: sink1 arm (contingent on beating the champion at matched anchor —
  it didn't; round-2 showed sink1 costs 14B QuALITY, and W-A's AA+sink1 QuALITY also
  regressed), m0 diagnostic (raccoon's .460/.367 already established anchor-co-adaptation;
  my grid's matched-point loss confirms it on this line).

## GPU wall (yash, quality-only host)

Bootstrap ≈ 1 h (163 GB weights + artifacts + datasets, parallelized), gate ≈ 20 min,
fit ≈ 5.2 h, evals ≈ 1.2 h. One aborted fit attempt (~35 min): first launch used
`--fit-device cuda:7`, which would have keyed the base cache under
`fit_device_type=cuda` and refit stage 1; killed and relaunched CPU-keyed.
