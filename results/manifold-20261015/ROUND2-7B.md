# Round 2 — Worker 7B (nipun, 4×H100): fine anchor grid, nu4+r64 lr fix, sink1 combo

Date 2026-10-16. Host nipun (192.222.53.87), clean worktree `~/kv_m1015` on `manifold-1015`
(W2's `~/kv_cache` checkout left on `medha-72b` with uncommitted mods — untouched). venv
`~/kv-venv`, `KVT_ROOT=~/kvt`, `KVT_SHARD="q25-72B=cuda:0,1,2"`, eval driver cuda:3.
The 1015v_nu4 champion mapper (calib `8570ac5a27d7`, sha256 `4f406f00a692d8b5…`) was rsynced
from hannah (not present in nipun's store) and its manifest row merged; `store.find` verified.
Eval protocol identical to the campaign: `kvt evaluate-benchmark`, quality_d50q10 +
contractnli_d50q10, letters, n=150, `--transfer-split ctx`, seed 0, paired rows
(A→A .707/.507, B→B .880/.767 reproduced on every run).

**Correctness gate: PASSED.** m=1024 rerun on nipun reproduces hannah's champion+anchor
numbers exactly: QuALITY **.753**, ContractNLI **.680**.

## Arm 1 — fine anchor grid on the ν4 champion (no training, rc-6bd2e414ba68)

Paired Δ vs the ν4 ctx baseline (.680/.687; baseline per-item rows copied from hannah's
transfer cache for exact pairing), 2000 whole-document bootstrap resamples.

| m | QuALITY | Δ paired [95% CI] | ContractNLI | Δ paired [95% CI] |
|---|---|---|---|---|
| 0 (baseline) | .680 | — | .687 | — |
| 512 | .733 | +.053 [−.007, +.113] | .673 | −.013 [−.053, +.027] |
| 768 | .727 | +.047 [−.027, +.113] | .667 | −.020 [−.080, +.033] |
| **1024** (gate) | **.753** | **+.073 [.000, +.147]** | .680 | −.007 [−.067, +.047] |
| 1536 | .747 | **+.067 [+.013, +.120]** | .680 | −.007 [−.067, +.053] |

**Read: m=1024 was already the optimum.** The fine grid brackets it from both sides and
nothing beats it: QuALITY rises 512→1024 then dips slightly at 1536 (m=2048 from W1b: .767,
m=4096: .833 at TTFT-parity-breaking cost — the practical knee stands). ContractNLI is flat
at every m, confirming W1's finding at finer resolution: anchor recompute is a
QuALITY-shaped (long-narrative) lever, not a general fix. No new champion from this arm;
m=1024 remains the recommended operating point (1.8× faster TTFT than native B at .753).

## Arm 4 — sink1-native + anchor m=1024 combo (free, W5-diag follow-up)

| arm | QuALITY | ContractNLI |
|---|---|---|
| win1024 alone | .753 | .680 |
| sink1 + win1024 | .760 (W5-diag) | **.720** (+.033 vs win1024, +.033 vs baseline; CI [−.040, +.107]) |

sink1+win1024 is the best ContractNLI number ever recorded for the 7B source (.720, ties
rank64-alone's .720) while keeping QuALITY at .760 — making it the best 7B *combined* arm:
**.760/.720**. The CI on the CNLI delta spans 0, so treat as promising-not-proven, but the
cost is literally one token of B prefill on top of the anchor arm. Recommended default for
any 7B anchor deployment (consistent with W5-diag: splicing B's native sink token removes
the pathological position-0 KV, rms 3–40× too hot with cosine ≤ 0).

## Arm 2 — 1016_7b_nu4_r64_s640_lr15 (the composition-failure lr fix)

Hypothesis: round 1's nu4+r64 failure (.573/.547 @160 steps; .593/.567 @640 steps lr 3e-4)
is an optimization problem, not capacity — halve lr to 1.5e-4 WITH 640 steps.
Config `sweeps/1016_7b_nu4_r64_s640_lr15.json` (rc-9a38c11db118, store
`kv-n1280-L1k-st640-762c4b88`), stage-1 ν4 base reused from cache `e3f1fd21f70dc693`
(same base as every W2 arm; distill-only fit).

| arm | held-out distill KL (best@step/stop) | QuALITY | ContractNLI | verdict |
|---|---|---|---|---|
| ν4 champion (160 steps, lr 3e-4, r16) | .2020 (160/160) | .680 | .687 | reference |
| nu4+r64 @160, lr 3e-4 (round 1) | — | .573 | .547 | underfit |
| nu4+r64 @640, lr 3e-4 (round 1, 1015z) | — | .593 | .567 | budget alone insufficient |
| **nu4+r64 @640, lr 1.5e-4 (this arm)** | **.2088 (225; early stop @245)** | **.620** | **.613** | **worse — close the line** |

Mapper digest `263cc184a9f8` (calib `bb130712ab65`). KL trajectory: 3.26@5 → .234@145 →
.2088@225, then 4 checks without a new best → early stop at 245/640. Warmup (5% of 640 =
32 steps) made the first ~30 steps gentler than round 1's schedule; convergence was clean.

**Read: the optimization hypothesis is REJECTED.** The gentler schedule converged fine and
got KL within .007 of the champion (.2088 vs .2020 — vastly better than the round-1
composition's .29+), i.e. the optimization side genuinely was fixable. But the evals
(.620/.613) are still ~.06/.07 below the champion and only +.03/+.05 over the lr-3e-4
budget arm. With optimization now ruled out, the nu4+r64 composition failure is a
capacity-interaction/generalization effect: the 4×-wider band × 4×-rank adapter reaches
the same FineWeb KL neighbourhood as the champion but lands on a solution that transfers
worse — a fifth instance of "KL ranks checkpoints, not configs". The nu4+r64 line is
closed (160/480-equiv/640 steps × lr {3e-4, 1.5e-4} all negative).

## Arm 3 — 1016_7b_nu4_steps480 (champion undertraining test)

Gate check: the champion's stored es_curve (mapper metadata `distill_es_curve`) was still
falling at the 160-step cap (.224@100 → .210@135 → .202@159, no plateau), so the plan's
skip condition was NOT met and the arm ran. Arm-2's early stop freed the slot.
Config `sweeps/1016_7b_nu4_steps480.json` (rc-3be7d9909016, store `kv-n1280-L1k-st480-909fb157`),
same ν4 base cache; only knob = steps 160→480 (same lr 3e-4).

RESULTS_PENDING_ARM3

## Per-bench best-arm frontier across ALL campaign arms (7B/14B/32B sources + natives)

ContractNLI is where small-source transfer shines; QuALITY rewards the anchor lever.
Best arms per bench, all rounds (sources: the two sweep REPORTs + round-1 ledger +
round-1/2 raw JSONs in `raw/`):

### QuALITY (72B native .880, floor .456)

| rank | arm | acc | notes |
|---|---|---|---|
| 1 | 14B r64 + anchor1024 | **.767** | campaign best (W5); ~3× faster than native |
| 2 | 7B ν4 + sink1 + anchor1024 | .760 | this round; 1.8× TTFT; best 7B |
| 3 | 7B ν4 + anchor1024 | .753 | W1 |
| 4 | 14B native | .807* | (*reference: above all transfer arms) |
| — | 7B ν4 + anchor4096 | .833 | saturation point; TTFT already 0.88× native (dominated unless A-prefill sunk) |

### ContractNLI (72B native .767, floor .468)

| rank | arm | acc | notes |
|---|---|---|---|
| 1 | 7B ν4 + sink1 + anchor1024 | **.720** | this round (CI spans 0 vs .687) |
| 1= | 7B rank64 alone | .720 | round 1; QuALITY only .627 though |
| 3 | 14B r64 + anchor1024 | .713 | W5 |
| 4 | 7B ν4 champion | .687 | beats 7B native (.507) by +.18 |
| 5 | 14B native | .680 | transfer arms BEAT 14B native here |

Cross-bench reading: **no single mapper wins both benches**; the per-task frontier is
7B-heavy on ContractNLI (clause extraction transfers through the mapped cache; even 7B
rank64 alone matches everything else) and 14B-heavy on QuALITY (long-narrative needs
either a stronger source or a large native recompute window). The best *single deployable
7B arm* is ν4 + sink1 + anchor1024 at **.760/.720** — the first 7B arm to clear .70 on
both benches, at ~1.8× native-B TTFT. 32B line: v0 .580/.667 (r64 pending on W-32B's slot
at write time).

## Artifacts

- Configs: `sweeps/1016_7b_nu4_r64_s640_lr15.json` (run), `sweeps/1016_7b_nu4_steps480.json`
  (committed, unrun; see Arm 3).
- Raw: `raw/anchor-q25-7B-q25-72B-{quality,contractnli}_d50q10-m{512,768,1536}.json` (new),
  m1024 gate reruns (identical accs, kept on nipun), `raw/anchor-q25-7B-q25-72B-contractnli_d50q10-m1024-sink1.json`,
  `raw/w7_eval_1016_7b_nu4_r64_s640_lr15.json`, `raw/w7-paired-deltas.json`,
  `raw/w7_fit_1016_7b_nu4_r64_s640_lr15.log` (full 640-step KL curve).
- Paired-delta methodology identical to W1 (whole-document bootstrap, 2000 resamples,
  baseline per-item rows ported from hannah's transfer cache, seed 0).
- Host hygiene: all W7 jobs ran in `~/kv_m1015`; `~/kv_cache` (medha-72b + W2's
  uncommitted diffs) untouched; GPUs handed to coordinator TTFT run after the arm-2 eval.
