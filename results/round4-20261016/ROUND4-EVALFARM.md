# ROUND 4 — EVAL FARM (guppy): pre-staged parallel tail (2026-10-16/17)

Owner: guppy. Branch `round4-g2n8` @ bb14f679+. Goal: collapse the serial fit→eval→verdict
tail so each line's dominance verdict lands within ~30 min of its fit finishing.
Claims announced via swarm broadcast (deepseek 4-7, megha/david/lily, yash quality-only);
nipun was NOT borrowed — vole's stage-2 started ~02:10 UTC and owns all 4 GPUs.

## 1. ν8 TTFT — the decision-critical early answer (HOURS before the folds)

Trick: the map cost depends only on matrix geometry, and the stage-1-only base artifact has
IDENTICAL map FLOPs to the final folded stage-2 mapper. New `tools/ttft_bench.py --mapper-path`
times an explicit artifact (here the `_base_cache` base) instead of the store selection;
new `tools/ttft_native.py` gives same-session native baselines (round-3 wc schema).

Protocol: deepseek GPUs 4-7 (72B sharded cuda:4,5,6 + driver 7, `KVT_SHARD`), packed path,
@32k, 10 reps / 3 warmups, natives measured in the SAME session on the same driver GPU.

| arm (@32k) | 7B line (base d00d0fd2, ν8, NRMSE .367) | 3B line (base ee528978, ν8, NRMSE .394) |
|---|---|---|
| transfer m=0 | 1781 ms (10.7×→6.8× vs 72B 12115) | 1131 ms (10.7× vs 72B 12127) |
| transfer m=128 | 2059 ms | 1410 ms |
| transfer m=1024 | 2800 ms | 2172 ms |
| same-session natives | 7B 1462 / 14B 3261 | 3B 887 / 7B 1462 |

**Verdicts** (budget = next-size native TTFT, PLAN primary):
- **7B line vs 14B native (3261 ms): budget holds everywhere.** m=1024 is 2800 ms (14%
  margin; round-3 ν4 was 2720 — ν8's doubled map cost costs ~80 ms, fine).
- **3B line vs 7B native (1453/1462 ms): m=0 clear (22%), m=128 knife-edge (1410, 3%
  margin), m=1024 BLOWN (2172, 49% over).** The 3B dominance claim can only ride m0/m128
  arms. DM'd to coordinator + hare (eval-ladder weighting toward m128±sink1).
- 14B-line references for vole: 14B native 3261 ms measured here; 32B-native budget 5805 ms
  (round-3 W-B). ν8 map cost at 14B geometry ≈ +100 ms over ν4 → no budget risk expected.

Raw: `raw/evalfarm/ttft-early-g2n8-{7b,3b}-stage1.json`, `ttft-natives-deepseek47.json`,
`ttft-native-3b-deepseek47.json`.

## 2. Native-row audit + gap fill (letters, seed 0, full-n)

Audit of committed caches (nothing recomputed that existed):
- megha `~/kvt/cache/native/`: **7B and 14B complete** — quality 500, CNLI 500,
  longhealth 200, bamboo 84.
- david: **32B complete** (same four).
- nipun: 3B quality 500 + CNLI 500.
- GAP: 3B longhealth/bamboo — **filled on david cuda:1** (lily's GPUs are down, below):
  longhealth .725 (n=200), bamboo .821 (n=84) → `david ~/kvt/cache/native/q25-3B/`.

All n=150/300 rows for every pairing are prefix-subsets of these full-n caches (round-3
provenance check), so the eval wave only ever ADDS arm rows.

**Host incident**: lily (68.209.74.213) CUDA error 802, `nvidia-smi` Fabric State stuck
"In Progress", fabricmanager fails to start → GPUs unusable, likely needs reboot. Reported.

**A-side prefill pre-warm**: not persistable for letters rows — eval-time `_PrefixCache` is
in-memory per document; the persistable capture store (`kvt/capstore.py`) covers calibration
docs only, and the fit workers already warmed those on their own hosts. No action available;
documented so nobody burns GPU time on it.

## 3. Second 72B eval instance (deepseek 4-6 + driver 7)

Stood up in `~/kv_evalfarm` (branch synced via bundle relay — hosts have no GitHub access)
and SMOKED by the TTFT runs themselves (both lines loaded 72B on the 4-6 bank and decoded).
At fold time the 4-bench wave splits: poodle's 0-2 bank + this 4-6 bank → eval wall time
halved. 3B weights (pinned aa8e7253) pre-downloaded to deepseek; hare's stage-1 base
relayed hannah→deepseek (direct host-to-host ssh is blocked; relayed via control host).

## 4. Verdict automation dry-run (zero-debug drop-in)

- `clusters-r4.json`: exact_id→doc for all four benches (1,284 ids; QuALITY 500/50,
  CNLI 500/50, bamboo 84/22, longhealth 200/10) — committed.
- Placeholder arm caches (source-native rows relabeled under
  `A->B(ctx+win1024)@rc-PLACEHOLDER`) exercised the full plumbing on megha for all three
  pairings × 4 benches: `dominance-dryrun.json`. Values reproduce the round-3 native
  ladder exactly (e.g. 7B-vs-14B pooled −.128 [−.151,−.106]; 14B-vs-32B pooled −.023
  [−.048,+.000] — the n=500 sharpening of W-D's −.054 at n=300).
- Gotcha for the real run, found by the dry-run: pass --root paths ABSOLUTE
  (`~` inside the arg does not expand under the remote shell quoting).
- Drop-in recipe per line: rsync arm cache → megha
  `~/results/evalfarm/root-<line>/transfer/...`, swap the arm label
  (`A->B(...)@rc-<run_hash>`), rerun the same command. <5 min to verdict.

## 5. Coordination state

- vole: stage-2 live since ~02:10 on nipun (all 4 GPUs); runs own matched-anchor n=150
  ladder; guppy takes n=300 extensions + final-mapper TTFT re-measures (on deepseek 4-7,
  no concurrent load). Config pinned: rc-83a7699e5f5d, store_tag g2n8-14b-67ebbd70.
- hare: informed of the m0/m128-only TTFT condition + 3B native 4-bench rows location.
- poodle: fit still running (early-stop window); its 7B TTFT budget answer already delivered.

## Overflow queue (as folds land)
1. TTFT re-measure with each FINAL folded mapper (confirm vs the early numbers; same
   session + protocol) — expected within ms of stage-1 numbers (identical FLOPs).
2. n=300 extensions (quality/CNLI) + longhealth/bamboo rows for winning arms, split
   across the two deepseek 72B banks (+ yash quality-only if saturated).
3. dominance_stats with real arm labels → hand row sets + verdicts to each fit worker.
