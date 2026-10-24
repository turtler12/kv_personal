# MRCR investigation, Qwen3-1.7B -> Qwen3-8B (branch mrcr-investigate, night of 2026-10-24)

User goal: "investigate using 1.7B->8B on MRCR ... check it doesnt degrade deveval and zebralogic and RULER too much.
aim to be Above 1.7B native. break down MRCR tasks ... keep iterating until i get a 'can the map do such multi turn
tasks / work multi turn' (MRCR, locomo)". Baseline map = canonical `sup1k_tok` v4 (MRCR .244 vs native 1.7B .290,
8B .408; screen n = 100, D29 items, same for every arm).

Tools (all in scratchpads/mrcr/): `build_task_mrcr.py` (MRCR task pin), `probe.py` + `probe_queue.sh` (K/V splice
probe, eval-only, scratch root /root/kvt/probe/<tag>), `breakdown.py` (sub-task + outcome breakdown).

## 1. MRCR breakdown of the baseline (breakdown.py; n = 100)

| arm | mean | exact | right msg, not verbatim | wrong instance | other msg | invented |
|---|---|---|---|---|---|---|
| native 1.7B | .290 | 14 | 11 | 48 | 10 | 17 |
| native 8B | .408 | 32 | 5 | 60 | 1 | 2 |
| map sup1k_tok | .244 | 3 | 15 | 46 | 2 | 34 |

* Wrong instance (best-matching history reply = another reply to the SAME request) is the dominant failure of EVERY
  arm, the 8B included (60/100): it is MRCR's difficulty, not the map's. (The 1024 report read 49/100 wrong instance
  for the map as the map's binding failure; the natives were not classified then.)
* The map's own deficit = copy fidelity: verbatim reproductions 3 (source 14, 8B 32) and "invented" replies that match
  no history message 34 (source 17, 8B 2): it finds a message but cannot copy it, or writes a fresh piece on the topic.
* Sub-tasks (mean score, 1.7B / 8B / map): needles 2: .447 / .630 / .342; 4: .237 / .367 / .196; 8: .163 / .188 /
  .182. Gold late: .465 / .598 / .418, mid .170 / .332 / .176, early .185 / .250 / .099. Ordinal 1st: .208 / .250 /
  .113; 2nd: .391 / .561 / .377.

## 2. K/V splice probe (probe.py; eval-only, native receiver slots spliced into the mapped cache)

MRCR n = 100 (mapped .244, all-native target .408); vs map = paired diff [95% CI]:

| spliced natively | MRCR | vs map | exact / invented |
|---|---|---|---|
| K, all layers (V mapped) | .304 | +.060 [-.009,+.132] | 13 / 19 |
| V, all layers (K mapped) | .208 | (below) | 2 / 48 |
| K+V layers 0-11 | .242 | ~0 | |
| K+V layers 12-23 | .335 | +.091 [+.019,+.166]* | 17 / 14 |
| RULER: K all layers | .702 (map .667) | +.035 [-.021,+.094] | |

Native V under mapped K is worse than the map (the map's K and V are co-adapted); native K helps; the middle third
of the layers carries the largest share. No single splice clears the 1.7B source (.290): mid-layer K+V +.045 n.s.


## 3. MRCR task-map ceiling `task_mrcr_tok` (done; compare.py, out /root/kvt/logs/mrcr/compare_r1.json)

Held-out MRCR-task KL 0.855 (stage 1 only) -> 0.031 @ step 60 (early stop 80).

| eval | 1.7B | 8B | sup1k_tok | task_mrcr_tok | task - 1.7B | task - sup1k_tok |
|---|---|---|---|---|---|---|
| MRCR | .290 | .408 | .244 | .327 | +.036 [-.024,+.097] | +.082 [+.012,+.154]* |
| LoCoMo (1 conv.) | .334 | .461 | .294 | .277 | -.056 | -.017 |
| RULER | .878 | .915 | .667 | .662 | -.215* | -.004 |
| DevEval | .280 | .400 | .280 | .310 | +.030 | +.030 |
| ZebraLogic | .430 | .480 | .430 | .270 | -.160* | -.160* |

MRCR-matched data buys +.08 (exact 3 -> 11, invented 34 -> 9) but only ties the source and costs ZebraLogic -.16.
Caveat: the LoCoMo screen is 100 QA of ONE conversation (conv-26): no CI, weak evidence either way.
pin task-mrcr-v2-qwen3: 265 openai/mrcr conversations no eval uses (ranks 60..99 per cell, bins 0-2, <= 31,744
tokens), stage 2 on them (240 train / 25 held-out), stage 1 = sup1k_tok's.
