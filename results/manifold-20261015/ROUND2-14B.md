# Round 2 — Worker 14B: fine anchor grid, sink+anchor combo, rank 128 (2026-10-16)

Host hannah (4×H100, `KVT_SHARD="q25-72B=cuda:0,1,2"`, eval driver cuda:3), branch
`manifold-1015` (base `cbc636c2b`). Protocol identical to round 1 / W5: prefill
**q25-14B** → decode **q25-72B**, `kvt evaluate-benchmark` via `tools/anchor_eval.py`,
letters, n=150, ctx split, seed 0, QuALITY `quality_d50q10` + ContractNLI
`contractnli_d50q10`. Paired baselines (these runs): QuALITY A→A .807 / B→B .880;
ContractNLI A→A .680 / B→B .767.

Setup: 14B weights (pinned rev `cf98f3b3`), the round-1 r64 mapper
(`2757de4fa3c3`, sha256 `3ccc35f6…` verified vs nipun's authoritative store), and the
stage-1 base cache (`ridge_distill_base-21af9e6a3c2d217c`, nu2/CPU-moments) rsynced
nipun → hannah. **Correctness gate PASSED**: m=1024 on r64 reproduced round 1
exactly — QuALITY **.767**, ContractNLI **.713**.

## 1. Fine anchor grid on the existing r64 mapper (no training)

m = native recompute of the last m ctx tokens on the mapped prefix (`--native-window`).
Round-1 points (m 0/64/256/1024/2048) included for the full curve.

| m | QuALITY | ContractNLI |
|---|---|---|
| 0 (plain ctx) | .720 | .660 |
| 64 (r1) | .713 | .700 |
| 256 (r1) | .693 | .667 |
| 512 | .713 | .673 |
| 768 | .733 | .713 |
| **1024** | **.767** | **.713** |
| 1536 | .747 | .713 |
| 2048 (r1, QuALITY only) | .727 | — |

**m=1024 is confirmed as the optimum.** The bracket is clean on QuALITY
(.713 → .733 → .767 → .747 → .727): a genuine peak, not a plateau edge. ContractNLI
plateaus at .713 for m ∈ {768, 1024, 1536} — anything ≥768 is equivalent there. The
campaign champion stands: **14B r64 + anchor1024 = .767/.713**. Measured end-to-end
32k TTFT for this arm (coordinator-extras, TTFT-MEASURED.md): m=0 4003 ms,
m=1024 4914 ms vs 12120 ms native 72B → **2.47× faster than native at the champion
operating point**.

## 2. sink1 + anchor1024 combo on r64 — NOT a free win for 14B

W5-diag showed the mapped position-0 KV is pathological and that splicing B's native
sink token (s=1, exact, ~free) was neutral-positive for 7B (+0.7 QuALITY at m=1024).
For 14B it is NOT neutral:

| arm | QuALITY | ContractNLI |
|---|---|---|
| r64 + m1024 | .767 | .713 |
| r64 + sink1 + m1024 | .727 (−4.0) | .733 (+2.0) |

Both deltas are within the paired-CI noise band individually, but the QuALITY drop is
the larger move and lands exactly at the m=2048 regression level. Reading: the 14B r64
mapper's position-0 KV, while surely imprecise, interacts differently with 72B's sink
attention than the 7B ν4 mapper's does; replacing it shifts attention mass onto the
recomputed tail and costs long-range mapped context on QuALITY. **Do not adopt sink1
as a default for 14B**; it remains correct and necessary only in the full-recompute
limit (W5-diag).

## 3. 1016_14b_r128 — rank 64 → 128, single knob. Capacity is SATURATED (and past it)

`sweeps/1016_14b_r128.json` (run_hash `764020038811`): the 1015v_rank64 recipe with
only `distill_rank` 64→128 (canonical store tag `kv-n1280-L1k-st160-4a930ccf`,
calib_key `34fe71634448`). Stage-1 base cache HIT (`21af9e6a3c2d217c`), so the fit was
distill-only: ~30 min on hannah, early-stopped at step 155/160, best held-out
KL **0.2268 @ step 135** — already worse than r64's **0.2014**. Mapper digest
`2bd03de1538f`.

| arm | QuALITY | ContractNLI |
|---|---|---|
| r64, m=0 | .720 | .660 |
| **r128, m=0** | **.640** | **.507** |
| r64 + m1024 | .767 | .713 |
| **r128 + m1024** | **.727** | **.687** |

**r128 is worse on all four points** — ContractNLI m=0 collapses to .507 (retention
.40). Held-out distill KL again rank-orders arms correctly (r1 lesson), and at rank
128 the 160-step budget overfits/underconverges: the r16→r64 gain (+.087/+.153 vs
r16) does NOT extrapolate. The capacity knob is exhausted at r64 for this recipe; if
anyone revisits r128 it needs a steps/lr study, not a drop-in. The conditional arm 4
(anchor grid on r128) is moot; the single m=1024 point (+8.7/+18.0 over r128 m=0)
shows anchoring rescues some of the damage but stays below the r64 champion.

### Eval-infrastructure gotcha (fixed, worth knowing)

My first r128 config accidentally inherited the rank64 `store_tag`/`calib_key`; `kvt
learn` refused it (StoreCollisionError — the collision guard works) but
`kvt evaluate-benchmark --run-config` had already registered that broken JSON as
`rc-764020038811` in `~/kvt/runconfigs/`, and `register()` is idempotent — after I
fixed and re-fit, the eval silently resolved the OLD registered config and scored the
**r64** mapper under the r128 arm label (caught because all four "r128" numbers
matched r64 bit-for-bit; confirmed via per-item `mapper_digest` in the transfer
cache: all `72e85effea75`). Fix: overwrite the stale
`$KVT_ROOT/runconfigs/rc-<hash>.json`, purge, rerun; the real runs carry digest
`2bd03de1538f` (verified). Follow-up for the eval harness: `register()` should
refuse (or refresh) when the registered JSON differs from the one on disk, and the
result row should carry the mapper digest, not just the rc hash.

## Verdict

1. **Capacity is saturated at r64.** Rank 128 at the same 160-step recipe is strictly
   worse (held-out KL 0.2268 vs 0.2014; −8.0/−15.3 pts at m=0). The 14B line's
   remaining headroom is not in mapper rank.
2. **m=1024 is the confirmed anchor optimum** (fine grid brackets it on QuALITY;
   ContractNLI is flat ≥768). Champion unchanged: **r64 + anchor1024 .767/.713**,
   2.47× native-72B TTFT at 32k (measured).
3. **sink1 is not free for 14B** (−4.0 QuALITY at m=1024): skip it at practical
   windows.

## Artifacts

- Configs: `sweeps/1016_14b_r128.json` (run_hash `764020038811`).
- Raw: `raw/anchor-q25-14B-q25-72B-{quality,contractnli}_d50q10-m{512,768,1536}.json`
  (grid), `…-m1024-gate-hannah.json` (gate rerun), `…-m1024-sink1.json` (combo),
  `…-r128-m{0,1024}.json` (rank 128).
- Fit log on hannah `~/logs/fit-q25-14B-1016_14b_r128.log`; eval logs `~/w14b_out/`.
- GPU wall: grid+gate ≈ 35 min, sink ≈ 15 min, r128 fit ≈ 30 min, r128 eval ≈ 25 min
  (plus one invalid eval discarded).
