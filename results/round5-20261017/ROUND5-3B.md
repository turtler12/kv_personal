# ROUND 5 — W-3B5: q25-3B → q25-72B G2n8 + XL corpus (2026-10-17)

Owner: duckling (W-3B5). Host hannah (192.222.53.65, 4×H100), branch `round4-g2n8`.
Question: does 4× stage-2 data still help the SMALLEST mapper (ν8 3B: 336M params,
round-4 tokens/param .0029 — the least data-starved line), or has it saturated?
Either answer is the third point of the round-5 scaling read; a positive also
EXTENDS the strict-dominance margin (round 4: m128+sink1 pooled +.062 [+.027,+.097]
vs 7B native, TTFT 1401 < 1453 ms).

Config `sweeps/1018_g2n8_3b_xl.json` (one knob vs round-4 `1018_g2n8_3b`:
data → reasoning:generic-selfstudy-q25-xl, n_train 1280→5120, n_heldout 100→400,
steps cap 640→1280; generator `tools/make_g2n8_3b_xl_sweep.py` asserts nothing else
moved). Protocol: letters, seed 0, `--transfer-split ctx`; n=300 on the primary arm
UNCONDITIONALLY (the dominance claim deserves the tight CI).

## Discipline

- Stage-1 ν8 base: PURE CACHE HIT `ee5289781cb38934` (corpus-independent key verified
  on hannah pre-launch: tokens_sha e06035b3…, KVT_STAGE1_MOMENTS=force + cpu fit knobs
  reproduce the round-4 key exactly; digest-verified load). NRMSE .3939 (unchanged).
- Gate: round-4 m128+sink1 Q/CNLI rows REPRODUCED with the round-4 config before any
  XL number (harness integrity): TBD vs .653/.647.
- Stage 2: TBD (fit log `hannah ~/logs/g5_fit.log`).

## Results (n=150, seed 0; bamboo n=84; A→B accuracies)

| arm | QuALITY | CNLI | pooled(Q,C) | LongHealth | bamboo |
|---|---|---|---|---|---|
| bare m128 | TBD | TBD | TBD | TBD | TBD |
| m0+sink1 | TBD | TBD | TBD | TBD | TBD |
| **m128+sink1 (PRIMARY)** | TBD | TBD | TBD | TBD | TBD |
| m1024+sink1 | TBD | TBD | TBD | TBD | TBD |
| (round-4 ref) m128+sink1 | .653 | .647 | .650 | .587 | .810 |
| (round-4 ref) m1024+sink1 | .733 | .720 | .727 | .600 | .833 |

## Δ(XL − round-4) and n=300 dominance vs 7B native (bar .616)

TBD (`tools/dominance_stats.py`, paired per-doc clustered bootstrap, 10k boots, seed 0;
round-4 n=300 reference: pooled .678, Δ=+.062 [+.027, +.097]).

## TTFT

Geometry unchanged (same ν8 bands, rank 16, m128) → inherit round-4 1401/1410 ms @32k.
3-rep confirmation with the XL final mapper: TBD.

## VERDICT

TBD — scaling read: Δ(XL) at 336M mapper vs the 7B (671M) and 14B (1.34B) points.

## Raw

`results/round5-20261017/raw/3b/`: gate-r4-*.json, anchor-*.json, n300-*.json,
ttft-3b-g2n8-xl-confirm.json. Fit log: hannah `~/logs/g5_fit.log`.
