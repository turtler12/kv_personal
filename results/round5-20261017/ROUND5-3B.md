# ROUND 5 — W-3B5: q25-3B → q25-72B G2n8 + XL corpus (2026-10-17/18)

Owner: duckling (W-3B5) → iwazaru (harvest; original worker expired, chain relaunched
23:05Z). Host hannah (192.222.53.65, 4×H100), branch `round4-g2n8`.
Question: does 4× stage-2 data still help the SMALLEST mapper (ν8 3B: 336M params,
round-4 tokens/param .0029 — the least data-starved line), or has it saturated?
Either answer is the third point of the round-5 scaling read; a positive also
EXTENDS the strict-dominance margin (round 4: m128+sink1 pooled +.062 [+.027,+.097]
vs 7B native, TTFT 1401 < 1453 ms).

Config `sweeps/1018_g2n8_3b_xl.json` (rc-`99db43373379`; one knob vs round-4
`1018_g2n8_3b`: data → reasoning:generic-selfstudy-q25-xl, n_train 1280→5120,
n_heldout 100→400, steps cap 640→1280; generator `tools/make_g2n8_3b_xl_sweep.py`
asserts nothing else moved). Protocol: letters, seed 0, `--transfer-split ctx`;
n=300 on the primary arm UNCONDITIONALLY (the dominance claim deserves the tight CI).

## Discipline

- Stage-1 ν8 base: PURE CACHE HIT `ee5289781cb38934` (corpus-independent key verified
  on hannah pre-launch: tokens_sha e06035b3…, KVT_STAGE1_MOMENTS=force + cpu fit knobs
  reproduce the round-4 key exactly; digest-verified load). NRMSE .3939 (unchanged).
- Gate: round-4 m128+sink1 Q/CNLI rows REPRODUCED with the round-4 config before any
  XL number (harness integrity): **.6533 / .6467 vs .653/.647 — EXACT** (raw
  `gate-r4-*.json`, rc-83a7699e5f5d).
- Stage 2: supervised 3,872,804 tok (5120+400 docs), 23.6M trainable, 132.6 s/step,
  gpu_peak 14.4 GiB. EARLY STOP **250/1280**, best **KL 0.1543 @ step 230**
  (round-4: .1613 @ 150). Digest `3da94d4a9977`, k=8.
- Fit wall 23:08→08:33Z = 9.4 h on 4×H100 (72B student cuda:0-2 + 3B cuda:3)
  ≈ **37.7 GPU-h** (round-4: ~1.4h ≈ 5.7 GPU-h; the 4× data + 4× heldout dominate).
  (A duplicate fit launch at 23:05 OOM'd and exited at 23:09; the surviving chain-owned
  fit is the one recorded here — stage-1 untouched, cache hit confirmed.)

## Results (n=150, seed 0; bamboo n=84; A→B accuracies, rc-99db43373379)

| arm | QuALITY | CNLI | pooled(Q,C) | LongHealth | bamboo |
|---|---|---|---|---|---|
| bare m128 | .313 | .287 | .300 | .267 | .524 |
| m0+sink1 | .647 | .700 | .673 | .607 | .821 |
| **m128+sink1 (PRIMARY)** | .680 | .720 | **.700** | .580 | .810 |
| m1024+sink1 | .727 | .733 | .730 | .607 | .833 |
| (round-4 ref) m128+sink1 | .653 | .647 | .650 | .587 | .810 |
| (round-4 ref) m1024+sink1 | .733 | .720 | .727 | .600 | .833 |

n=150 read: the PRIMARY arm gains +.050 pooled over round 4 (CNLI-led, +.073);
m1024+sink1 is flat (.727→.730) — the XL gain concentrates where the anchor budget
is tight. Bare m128 still collapses (.300 pooled): sink1 remains load-bearing under
ν8+mix, unchanged. LongHealth/bamboo within noise of round 4.

## Δ(XL − round-4) and n=300 dominance vs 7B native (bar .616)

n=300 m128+sink1: QuALITY **.7033**, CNLI **.6867**, pooled **.695**.
**Δ(XL − round-4 pooled .678) = +.017.**

`tools/dominance_stats.py` (paired exact_id intersection vs hannah's committed 7B-native
n=300 rows, per-doc clustered bootstrap, 10k boots, seed 0;
raw `dominance-3b-g2n8xl-vs-7bnative.json`):

| bench | 3B G2n8-XL | 7B native (paired) | Δ | CI95 | P(Δ>0) |
|---|---|---|---|---|---|
| quality_d50q10 | .703 | .720 | −.017 | [−.067, +.033] | .268 |
| contractnli_d50q10 | .687 | .513 | **+.173** | [+.120, +.227] | 1.000 |
| **POOLED** | .695 | .616 | **+.078** | **[+.042, +.115]** | **1.000** |

m1024+sink1 (quality-only reference, n=150): pooled Δ=+.123 [+.073, +.173], P=1.000
(round-4: +.120).

## TTFT

Geometry unchanged (same ν8 bands, rank 16, m128) → inherit round-4 1401/1410 ms @32k.
3-rep confirmation with the XL final mapper (`ttft-3b-g2n8-xl-confirm.json`):
**p50 1401.8 ms** (1401.0/1401.8/1404.5) < 1453 ms budget ✓.

## VERDICT: STRICT DOMINANCE EXTENDED — the XL knob helps the smallest mapper

The round-4 dominance claim strengthens on every axis at n=300: pooled .678→.695,
Δ vs 7B native +.062→+.078, CI floor +.027→+.042, QuALITY deficit −.027→−.017
(still a statistical tie; the win stays CNLI-carried, +.150→+.173), TTFT unchanged
under budget. No regressions on LongHealth/bamboo.

Scaling read (Δ pooled at XL, labeled tokens-per-mapper-param at XL):

| line | mapper params | XL tokens/param | Δ(XL − round-4 best) |
|---|---|---|---|
| 3B (this) | 336M | **.0116** | **+.017** (n=300; +.050 at n=150) |
| 14B | 1.34B | .0029 | **−.187** (ROUND5-14B.md) |

The owner hypothesis ("Δ grows with mapper size — bigger mappers are more
data-starved") is INVERTED on these two points: the smallest mapper, with the most
tokens per parameter, is the only one that improved; the largest regressed badly.
(7B point: puppy's line, pending.) Consistent alternative: XL's scaling-stream-side
distribution shift hurts bigger mappers more than extra volume helps them, and
early-stop (250/1280 here, 120/1280 on 14B) caps consumed volume well below 4× anyway.

## Raw

`results/round5-20261017/raw/3b/`: gate-r4-*.json, anchor-*.json (16 cells),
n300-*.json, dominance-3b-g2n8xl-vs-7bnative.json, ttft-3b-g2n8-xl-confirm.json,
sweep-1018_g2n8_3b_xl.json, g5_fit.log. Mapper: hannah
`~/kvt/mappers/q25-3B-to-q25-72B/mapper-k8-l0.01-s16-std0-268fe75a2b96-ridge_distill.safetensors`
(digest `3da94d4a9977`); run `~/kvt/runs/20261018T083332Z-learn`.
