# ROUND 4 — W-FIT-3B: q25-3B → q25-72B G2n8 (2026-10-17)

Owner: hare (W-FIT-3B, resumed from kitten's prep, `WFIT3B-PREP.md`). Host hannah
(192.222.53.65, 4×H100, 885 GB RAM), branch `round4-g2n8`. Config
`sweeps/1018_g2n8_3b.json` (rc-83a7699e5f5d, store_tag `g2n8-3b-67ebbd70`, pool pin
b446e0d3, corpus `reasoning:generic-selfstudy-q25` sha 1e36695e). Protocol: letters,
n=150 (extension n=300 on trigger), `--transfer-split ctx`, seed 0.

## Timeline / discipline

- Captures: 3B 15.1 GB (190 s, cuda:3) + 72B 134.2 GB (2513 s, sharded cuda:0-2), /dev/shm.
- Stage-1 held for the suffstats tolerance gate; poodle's ruling 23:44 UTC (pre-existing
  arm64 platform tolerance, NOT merge numerics; fix 9d69f7d1) → gate opened 01:09, fit
  launched 01:13 UTC.
- Stage 1: ν8 uncentered ridge, band 36→80, fp64 suffstats on CPU
  (`KVT_STAGE1_MOMENTS=force --fit-device cpu`, 14B/WA2 keying precedent).
- Stage 2: rank-16 distill, 72B student cuda:0-2 + 3B source cuda:3, eff_batch 8,
  lr 3e-4 constant, ctx 12,288, continuation_source=next (pre-generated 72B responses).
  **EARLY STOP at step 170/640** (patience 4): best heldout KL **.1613 @ step 150**
  (round-3 nu4: .2877; v0: .3565 — largest stage-2 KL on this line to date).
  GPU peak 33.3 GiB alloc. ~30 s/step.

## Results (n=150, seed 0; bamboo n=84; A→B accuracies)

| arm | QuALITY | CNLI | pooled(Q,C) | LongHealth | bamboo |
|---|---|---|---|---|---|
| m=0 | .320 | .480 | .400 | .313 | .631 |
| anchor m=128 | .333 | .300 | .317 | .300 | .476 |
| anchor m=1024 | .307 | .433 | .370 | .307 | .476 |
| **anchor m=128 + sink1** | **.653** | **.647** | **.650** | **.587** | **.810** |
| anchor m=1024 + sink1 | .733 | .720 | .727 | .600 | .833 |
| (ref) 3B native A→A | .660 | .287 | — | (.725 david n=200) | .821 |
| (ref) 72B native B→B | .880 | .767 | — | — | .869 |

**Headline findings**

1. **Bare anchors COLLAPSE under G2n8** (m128/m1024 at or below m0), unlike round-3's
   nu4 base where bare m128 was the dominance arm. **sink1 is load-bearing** for the
   ν8+mix base: +sink1 recovers +.33 pooled at the same m.
2. **PRIZE TRIGGER MET**: m128+sink1 pooled(Q,CNLI) = .650 ≥ .616 at m≤128 →
   n=300 extension run (below).
3. **LongHealth recovered**: .587 (m128+sink1) / .600 (m1024+sink1) vs round-3's
   universal collapse (≈.31). PLAN secondary criterion (coverage hypothesis) CONFIRMED
   on this line; still below 3B-native .725, so recovery is partial.
4. bamboo .810-.833 ≈ 3B native (.821), approaching 72B native (.869).

## TTFT @32k (tools/ttft_bench.py, 10 reps, hannah cuda:3, final mapper)

| m | transfer p50 ms | vs 7B native 1453 ms |
|---|---|---|
| 0 | 1124 | −23% |
| 64 | 1340 | −8% |
| 128 | **1401** | **−3.6% (under budget)** |

(@4k: 164/197/208 ms.) ν8's extra map cost keeps m128 under the 1453 ms budget;
m1024 arms are quality-only reference rows (guppy's same-session measure: 2172 ms, blown).

## n=300 anti-fluke extension + dominance verdict vs 7B native

`tools/dominance_stats.py`, paired on exact_id intersection with hannah's committed
7B-native rows (n=300 per bench), per-doc clustered bootstrap (QuALITY 30 docs;
CNLI conservatively row-per-cluster), 10k boots (default), seed 0.

**m128+sink1 (the TTFT-eligible arm, n=300):**

| bench | 3B G2n8 | 7B native (paired) | Δ | CI95 | P(Δ>0) |
|---|---|---|---|---|---|
| quality_d50q10 | .693 | .720 | −.027 | [−.073, +.020] | .137 |
| contractnli_d50q10 | .663 | .513 | **+.150** | [+.097, +.203] | 1.000 |
| **POOLED** | .678 | .616 | **+.062** | **[+.027, +.097]** | **1.000** |

m1024+sink1 (quality-only reference, n=150): pooled Δ=+.120 [+.073, +.167], P=1.000.

## VERDICT: STRICT DOMINANCE — met

The pre-registered round-4 primary criterion (3B line vs 7B native: pooled paired
CI > 0 at n=300 AND measured TTFT lower) is **MET** by the **G2n8 m128+sink1** arm:

- pooled quality: Δ=+.062, CI [+.027, +.097] entirely above 0 (round-3's best was
  point-only, p=.075 — this is the CI-grade claim);
- TTFT: 1401 ms < 1453 ms @32k (same 3×H100-shard class, same bench harness).

Per-bench honesty: the win is CNLI-carried (+.150 CI-separable); QuALITY is a
statistical tie (−.027, CI spans 0) — G2n8 closed round-3's significant QuALITY
DEFICIT (−.066, CI<0) to a tie, which with the CNLI margin is what flips the pooled
CI. LongHealth (.587) and bamboo (.810) do not regress the claim benches and both
beat 7B-native-free round-3 transfer levels by wide margins.

## Raw

`results/round4-20261016/raw/3b/`: anchor-*.json (18 arms), n300-*.json, ttft-3b-g2n8.json.
Fit log: hannah `~/logs/g3_fit.log`; run `~/kvt/runs/20261017T030316Z-learn`.
