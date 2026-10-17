# ROUND 4 — W-FIT-14B: G2n8 port, q25-14B → q25-72B (nipun) — COMPLETE

Owner: hog (staging) → vole (fit/eval/verdict). Branch `round4-g2n8`. Host **nipun**
(192.222.53.87, 4×H100-80GB). Line history: `results/manifold-20261015/ROUND2-14B.md` (OLD-recipe
champion r64+anc1024 = .767/.713, capacity saturated at r64), `results/round3-20261016/ROUND3-WA2.md`.
Dominance bar: **pooled > .794 vs 32B native** (TTFT class 5805 ms).

## VERDICT: NO DOMINANCE on either rank. r64 (coordinator-authorized) confirms the capacity
diagnosis and ties the old champion's pooled with far better LongHealth/bamboo, but stays below
the .77 n=300 trigger.

rank16 best arm (m1024+sink1) pools Q+CNLI **.587**; the authorized r64 one-knob run lifts it to
**.740** (+.153 from rank alone). .740 < .77 trigger → no n=300, no dominance test vs 32B native
(bar .794 out of reach).

## Staging corrections (vs hog's commit 31775890)

1. **Config bug found and fixed**: hog's generator (`sweeps/overrides/gen_1018_g2n8_14b.py`)
   predated the q25 port (2355ede9) and emitted lily's stage-2 semantics — `data
   reasoning:generic-selfstudy` + `continuation_source=policy` (in-fit 72B sampling) — instead of
   the committed pre-generated corpus (`generic-selfstudy-q25`, `next`, PLAN decision 3). It would
   have silently diverged from the 3B/7B arms. Superseded by `tools/make_g2n8_14b_sweep.py` (the
   3B/7B generator with only line fields changed + the declared r64 one-knob variant). Hog's
   run_hash `13dcc3416a2c` is dead.
2. Suffstats tolerance gate: GREEN ruling from the 7B worker (platform-only macOS arm64 Accelerate
   issue; tolerance 2e-4→5e-4 in 9d69f7d1). `test_suffstats.py` 8/8 on nipun post-pull.

## Configs (final, pool pin b446e0d3)

| file | run_hash | calib_key | store_tag | knobs |
|---|---|---|---|---|
| `sweeps/1018_g2n8_14b.json` | `83a7699e5f5d` | `012b909f3be4` | `g2n8-14b-67ebbd70` | G2n8 verbatim + declared port knobs (ν8, generic-mix base, selfstudy-q25 stage-2 next/natural cont2048, rank 16, early-stop cap 640 p4, lr 3e-4 constant, seed 0) |
| `sweeps/1018_g2n8_14b_r64.json` | `2f2679dbc092` | `a13db8cba6d5` | `g2n8-14b-569063f4` | ONLY `learned.rank` 16→64 — run under coordinator authorization after rank16's verdict |

## Fit (2026-10-17, nipun; 72B cuda:0-2, 14B cuda:3, stage-1 CPU)

- Stage-1: `KVT_STAGE1_MOMENTS=force --fit-device cpu`; B-side capstore 134.2 GB (/dev/shm),
  ν-independent fp64 suffstats 104.4 GB as predicted (885 GB box, no pressure); statistics+solve
  3,936 s.
- Stage-2: supervised 961,481 tok (1280+100 docs, tokens 97–9,559), 23.6M trainable params,
  38.5 s/step, gpu_peak 63.7 GiB. Base heldout KL **1.4206** → EARLY STOP 185/640, best
  **KL 0.1009 @ step 165**. Digest `c186ff46e96b`, k=8.
- Note: base KL 1.4206 is far below the 7B line's 5.9924 (14B starts much closer to 72B), and the
  converged KL 0.1009 is the lowest of the three lines — **yet evals are the worst. Heldout
  selfstudy KL does not rank the lines' eval quality.**

## Evals (letters n=150, ctx split, seed 0; bamboo n=84; raw/14b/)

| arm (A→B) | QuALITY | CNLI | pooled(Q,C) | LongHealth | bamboo_paperqa_16k |
|---|---|---|---|---|---|
| m=0 | .253 | .213 | .233 | .427 | .333 |
| anchor m=1024 | .273 | .327 | .300 | .180 | .238 |
| **anchor m=1024+sink1** | **.567** | **.607** | **.587** | **.553** | **.810** |
| (ref) 14B native A→A | .807 | .680 | — | .860 | .857 |
| (ref) 72B native B→B | .880 | .767 | — | .860 | .869 |
| (ref) OLD 14B champion (r64+anc1024, round 2) | .767 | .713 | .740 | — | — |

**Findings**

1. **The sink1 interaction FLIPPED, as the brief suspected it might**: round-2's "sink1 hurts 14B
   QuALITY" was an OLD-mapper (ν2/FineWeb) result. Under ν8+mix the bare arms are chance-level
   (m0 .233 pooled, m1024 .300) and sink1 recovers +.29 pooled — same position-0 pathology
   mechanism as the 3B/7B lines (W5-diag). sink1 is mandatory on ALL three G2n8 lines.
2. **G2n8 rank16 badly underperforms the 14B line's old recipe** (−.15 pooled vs round-2 champion)
   even though it improved the 3B and 7B lines. Consistent with round-2's capacity finding: the
   14B→72B map was saturated at r64 on the old recipe — rank16 is the recipe's weak point for this
   (largest, 48-layer) source. The 7B arm beating the 14B arm (.767 vs .587 pooled) with the same
   recipe was the smoking gun — **confirmed by the r64 run below**.
3. LongHealth .553 (vs old universal-collapse .550 at m0-class arms): barely moved, unlike 7B
   (.727) — at this accuracy level it reads as the same capacity ceiling, not coverage.
   bamboo .810 ≈ the other lines (n=84, mostly format-robust).

## r64 one-knob run (coordinator-authorized 05:07Z; fit 05:26–06:39Z, stage-1 reused)

- Stage-2 only (base cache hot): 94.4M params, 39.5 s/step, gpu_peak 42.7 GiB. Base KL 1.4206 →
  EARLY STOP 95/640, best **KL 0.1236 @ step 75**. Digest `e277c0ff6cfb`.
- **Heldout KL inverts again: r64's 0.1236 is WORSE than rank16's 0.1009, yet evals are +.15
  pooled.** Two data points on one line: heldout selfstudy KL must not be used for arm selection.

| arm (A→B, n=150; bamboo n=84) | QuALITY | CNLI | pooled(Q,C) | LongHealth | bamboo |
|---|---|---|---|---|---|
| bare m=1024 (doc point) | .267 | .260 | .263 | — | — |
| m=0+sink1 | .740 | .653 | .697 | **.753** | .821 |
| **m=1024+sink1** | **.760** | **.720** | **.740** | .733 | .821 |

- **Capacity hypothesis CONFIRMED**: +.153 pooled from the single rank knob; round-2's "14B is
  capacity-starved below r64" transfers to the G2n8 recipe.
- **LongHealth RECOVERED on this line too**: .553 → .733/.753 (vs round-3 collapse ≈.55 and
  source-native .860). PLAN secondary criterion (coverage) holds on all three lines once capacity
  suffices. bamboo .821 = source-native .821.
- Pooled .740 exactly ties the OLD champion's pooled (.767/.713) with different composition
  (Q −.007, CNLI +.007) and much better LongHealth/bamboo — but misses the .77 trigger, so no
  n=300/dominance per the authorization conditions. The .794 bar is out of reach at n=150 CIs.
- TTFT r64 @32k: m0 3,793 / m1024 4,693 ms (raw/14b/r64/ttft_g2n8_14b_r64.json) — identical to
  rank16 (map cost is ridge-path-dominated, not rank-dominated); headroom vs the 5805 class stands.

## TTFT @32k (ttft_bench.py, 10 reps p50, nipun cuda:3 idle; raw/14b/ttft_g2n8_14b.json)

| arm | p50 ms | note |
|---|---|---|
| transfer m=0 | 3,789 | ν2-line pipeline measured 3,530 → ν8 map cost ≈ +260 ms |
| transfer m=1024 | 4,691 | ν2 line 4,448 → +243 ms |
| native 72B (same box) | 12,103 | speedup 3.2× / 2.6× |
| (ref) 32B-native class | 5,805 | both arms still well under the class bar |

TTFT headroom vs 32B native survives ν8 (≥1.1 s at m1024), so the dominance failure is purely
on the accuracy axis.

## Deliverables

- raw: `raw/14b/anchor-*.json` (12 rank16 cells), `raw/14b/r64/anchor-*.json` (10 r64 cells),
  `raw/14b/ttft_g2n8_14b.json`, `raw/14b/r64/ttft_g2n8_14b_r64.json`.
- Mappers: nipun `~/kvt/mappers/q25-14B-to-q25-72B/` — rank16 `…012b909f3be4…` (digest
  `c186ff46e96b`), r64 `…a13db8cba6d5…` (digest `e277c0ff6cfb`); store_tags `g2n8-14b-67ebbd70`
  / `g2n8-14b-569063f4`.
- Fit/eval logs: nipun `~/r4logs/`.

---

# R64 ADDENDUM (2026-10-17, closing worker; vole's rank16 content above kept intact)

The declared one-knob variant `sweeps/1018_g2n8_14b_r64.json` (rc-`2f2679dbc092`, ONLY
`learned.rank` 16→64, calib_key `a13db8cba6d5`, store_tag `g2n8-14b-569063f4`) was fired
after all (per the integrator's re-open). Same host/layout as rank16.

## VERDICT (r64): NO DOMINANCE, but the regression is FIXED. New line-best pooled **.740**
— exactly ties the OLD round-2 champion (r64+anc1024, .740) under the G2n8 recipe, +.153
over the rank16 arm (.587), but below the .77 n=300 trigger, so no n=300 extension and no
dominance test vs 32B native (bar .794). The round-2 capacity diagnosis is confirmed:
rank, not recipe/data, was the 14B line's binding constraint — yet r64 only RECOVERS the
old ceiling, it does not break it. The 14B→72B map appears capacity-saturated at ≈.74
pooled across two different recipes.

## Fit (nipun, 2026-10-17 05:26–06:30Z)

- Stage-1 base reused from cache `71ba12a9b17c` (held-out NRMSE 0.3980).
- Stage-2: 94.37M trainable params (4× rank16's 23.6M), 39.4 s/step, gpu_peak 43.8 GiB.
  EARLY STOP **95/640**, best heldout **KL 0.1236 @ step 75** (rank16: 0.1009 @ 165 —
  higher KL, better evals: further confirmation that heldout selfstudy KL does not rank
  eval quality). Digest `e277c0ff6cfb`, k=8.
- Mapper: nipun `~/kvt/mappers/q25-14B-to-q25-72B/mapper-k8-l0.01-s16-std0-a13db8cba6d5-ridge_distill.safetensors`.

## Evals (letters n=150, ctx split, seed 0; raw/14b-r64/)

Eval-path gate: rank16 CNLI m1024+sink1 reproduced exactly (.607 ✓,
`raw/14b-r64/gate-r16-cnli-m1024sink1.json`).

| arm (A→B, rc-2f2679dbc092) | QuALITY | CNLI | pooled(Q,C) | LongHealth | bamboo |
|---|---|---|---|---|---|
| **anchor m=1024+sink1** | **.760** | **.720** | **.740** | .733 | .821 |
| m=0+sink1 | .740 | .653 | .697 | **.753** | .821 |
| bare anchor m=1024 (doc point) | .267 | .260 | .263 | — | — |
| (ref) rank16 m1024+sink1 | .567 | .607 | .587 | .553 | .810 |
| (ref) OLD 14B champion (round 2) | .767 | .713 | .740 | — | — |
| (ref) 14B native A→A | .807 | .680 | — | .860 | .857 |
| (ref) 72B native B→B | .880 | .767 | — | .860 | .869 |

**Findings**

1. **r64 recovers the full rank16 deficit** (+.193 Q, +.113 CNLI, +.18 LongHealth,
   pooled .587→.740) and lands on the old champion's pooled number to three decimals —
   with CNLI now at .720 > old .713 and QuALITY .760 < old .767. LongHealth .733 is a big
   gain over both rank16 (.553) and the old universal-collapse (.550): the G2n8 recipe DOES
   add value on the 14B line once capacity is restored.
2. **Bare-anchor arms remain chance-level (.263)** — position-0 pathology is unchanged by
   rank; sink1 stays mandatory (same as rank16 and the 3B/7B lines).
3. m0+sink1 at .697 pooled is only −.043 below m1024+sink1 (rank16 gap from m0-class was
   far larger), and actually WINS LongHealth (.753). The anchor budget matters less at r64.
4. No n=300 / dominance run: pooled .740 < .77 trigger. Gap to the 32B bar is −.054
   pooled, consistent with the native 14B-vs-32B ladder gap — the line is mapping-limited
   at the source model's own ceiling.

## TTFT (verification only, 3 reps @ m1024, 32k; raw/14b-r64/ttft_g2n8_14b_r64.json)

r64 m1024 p50 **4,679 ms** (reps 4678.6/4680.6/4678.6) vs rank16's 4,691 ms — rank-identical
map geometry confirmed, map-cost delta ≈ −12 ms (noise). Inherit vole's full rank16 table
(m0 3,789 / m1024 4,691 / 72B native 12,103 / 32B class bar 5,805): both arms keep ≥1.1 s
headroom under the class bar.

## Deliverables (r64)

- raw: `raw/14b-r64/anchor-*.json` (9 cells + gate), `raw/14b-r64/ttft_g2n8_14b_r64.json`.
- Logs: nipun `~/r4logs/fit-14b-1018_g2n8_14b_r64.log`, `eval-14b-r64/`, `ttft-14b-r64.log`.
- Line status: best-known arm is now **r64 G2n8 m1024+sink1, pooled .740** (ties old champion,
  beats it on CNLI/LongHealth coverage). Dominance vs 32B native remains NOT achieved.
