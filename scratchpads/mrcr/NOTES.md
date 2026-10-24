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

Round 2 (same 100 items; select = exact + right; breakdown.py v2 = full-ratio classifier, critic round 1):

| spliced natively | MRCR | share of map->native gap | select | exact | wrong inst. | invented |
|---|---|---|---|---|---|---|
| nothing (mapped re-run; = canonical .244) | .244 | 0 | 20 | 3 | 47 | 31 |
| everything (sanity; native 8B .408) | .427 | 100% | 39 | 33 | 58 | 2 |
| assistant-reply rows only, K+V | .358 | 62% | 31 | 26 | 62 | 5 |
| layers 12-23, K+V | .335 | 50% | 29 | 17 | 55 | 14 |
| layers 24-35, K+V | .294 | 27% | 24 | 10 | 56 | 16 |
| user-request rows only, K+V | .274 | 16% | 23 | 3 | 45 | 31 |
| RULER: mapped re-run / native V | .667 / .590 | | | | | |

* The map's MRCR deficit lives in the mapped ASSISTANT REPLIES (the content to be found and copied): native reply rows
  restore verbatim copying (exact 3 -> 26, invented 31 -> 5); native request rows (the "keys") do almost nothing.
* Wrong instance is the receiver's own ordinal habit: it rises to the natives' level (58-62) as soon as copying works.
* Classifier check: sibling replies to the same request are very unlike each other (gold vs nearest sibling ratio p50
  .08), <= 2 ambiguous items per arm; "right but not verbatim" replies are full length (len / gold p50 .91-.99): lossy
  copies, not truncation.
* Units (user 2026-10-24): KL / NRMSE are compared only within one run (early stopping); across row sets or maps use
  evals, or a normalized ratio (KL(map) / KL(no-context receiver) on the same rows).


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

## 4. LoCoMo multi-conversation slice (NON-canonical diagnostic; probe.py --slice per_doc:10)

The LoCoMo screen is 100 QA of ONE conversation (conv-26: one bootstrap cluster). Slice = the first 10 QA (canonical
order) of each of the 10 conversations within the pair window, ids fixed in /root/kvt/probe/slices/locomo@off-per_doc10.json.
Open decision for the user: whether the LoCoMo screen should be a multi-conversation set (no-silent-conventions).

| arm | slice (100 QA, 10 conv.) | conv-26 screen |
|---|---|---|
| map sup1k_tok | .292 | .294 |
| native 1.7B | .242 | .334 |
| native 8B | .384 (vs 1.7B +.143 [+.090,+.188]*) | .461 |
| map sup1k_tok (again, paired) | .292 (vs 1.7B +.050 [-.021,+.115]) | .294 |
| task map task_mrcr_tok | .186 (vs 1.7B -.056 [-.119,+.001]) | .277 |

By category (slice): multi-hop (41) 1.7B .30 / 8B .54 / map .43 / task .27; temporal (43) .20 / .32 / .19 / .13;
open-domain (14) .15 / .15 / .22 / .10. On ten conversations the generic map is above its source on the point
estimate (multi-hop carries it); the MRCR task map hurts LoCoMo.

## 5. Round 2 knobs on the task map (one knob each vs task_mrcr_tok; MRCR screen n = 100)

| map | MRCR | vs 1.7B | vs sup1k_tok |
|---|---|---|---|
| task_mrcr_tok (round 1) | .327 | +.036 [-.024,+.097] | +.082 [+.012,+.154]* |
| task_mrcr_tok_c64 (KL over the first 64 answer tokens) | .288 | -.002 [-.071,+.065] | +.044 [-.018,+.108] |
| task_mrcr_tok_r64 (adapter rank 64) | .259 | -.031 [-.112,+.048] | +.015 [-.052,+.079] |

Neither the "decision tokens" loss (c64) nor capacity (r64) helps: both below task_mrcr_tok (single seed each).

## 6. Where the precision goes (fidelity.py, feas_h.py; unit-free relative error ||m - n|| / ||n||, cosine)

Mapped (sup1k_tok, stage 2 included) vs native slots on 20 MRCR prefixes, by role:

| | user rows | assistant rows | other |
|---|---|---|---|
| K L12-23 | .380 (.919) | .329 (.941) | .347 |
| K L24-35 | .368 | .324 | .455 |
| V L0-11 | .548 (.827) | .538 (.832) | .605 |
| V L12-23 | .667 (.737) | .645 (.761) | .690 |
| V L24-35 | .655 | .649 | .862 |

Assistant replies are NOT mapped worse than other rows: the map is uniformly imprecise (V ~.65 relative error in mid /
late layers) and verbatim copying of a long earlier reply is the task that cannot tolerate it (gist tasks can).

Feasibility filter for fix plan #3 (source h features; NOT a result of record): stage-1-style ridge (nu 8 band,
uncentered, lam .01) on 36 pool docs x 4,096 tokens, 12 held out; held-out relative error base K/V -> +h:
L6 K .178 -> .169, V .498 -> .468; L18 K .436 -> .436, V .714 -> .712; L30 K .347 -> .343, V .686 -> .672.
The source's residual stream adds ~nothing a linear per-position map can use in the mid / late layers: the 8B's V
there is only ~.7-cosine predictable from the 1.7B's same position. Fix plan #3 (h features) is not worth building.

## 7. Round 3: fidelity dose-response, oracles, seeds, generic candidates (compare_r3.json)

Fidelity dose-response (probe alpha: every K / V row = native + alpha x (mapped - native), all layers):

| alpha (share of the map's error kept) | MRCR |
|---|---|
| 0 (all native) | .427 |
| .25 | .383 |
| .50 | .392 |
| .75 | .300 |
| 1 (the map, sup1k_tok) | .244 |
| .50 on assistant-reply rows only | .341 |

=> the numeric target for any representation fix: cutting the map's K / V error by ~25% ties the source, by ~50%
reaches the native 8B. Source h features cut it by ~0% (section 6); every stage-2 data / capacity knob so far leaves
it roughly where it is (fidelity of sup1k_tok: V ~.65 relative error mid / late layers).

MRCR oracles (native K/V only on): the gold reply's rows .482 (LEAKY upper bound: a lone native message among mapped
ones stands out; says little about selection); every reply to the asked request (no gold leak) .320.

Seeds and candidates (screen n = 100; vs 1.7B / vs sup1k_tok; * = 95% CI excludes 0):

| map | MRCR | RULER | DevEval | ZebraLogic |
|---|---|---|---|---|
| native 1.7B / 8B | .290 / .408 | .878 / .915 | .280 / .400 | .430 / .480 |
| sup1k_tok (seed 0) | .244 | .667 | .280 | .430 |
| sup1k_tok_r1 (seed 1) | .229 (-.015 vs seed 0) | .656 | .300 | .460 |
| task_mrcr_tok (seed 0) | .327 (+.036 / +.082*) | .662 | .310 | .270* |
| task_mrcr_tok_r1 (seed 1) | .354 (+.064 [-.006,+.135] / +.110*) | .585* | .340 | .210* |
| mix_mrcr_tok (v4 + 48% MRCR task rows) | .279 (-.012 / +.034) | .680 | .380 (+.100*/+.100*) | .440 |
| sup1k_tok_rc (generic recall rows) | .249 (+.004) | .675 | .310 | .440 |

* The MRCR task map is ~.34 over two seeds: above the source on the point estimate, not clearly; it costs ZebraLogic
  (-.16 / -.22) and RULER in one seed. The generic+MRCR mix keeps every guard (DevEval +.10*) but MRCR only +.034.
* sup1k_tok_rc is NOT a copy test: the 8B teacher reproduced the earlier reply verbatim in 47 / 276 recall rows
  (median ratio .06): it mostly repeats the USER's message ("Repeat your answer to my nth message" is read as "my nth
  message") and many WildChat replies exceed the 1,024-token answer cap.

Teacher-forced copy test (copytest.py; gold reply teacher-forced after the native question): sup1k_tok per-token top-1
.951, median 11 flips per reply, ~0 flip-free replies (the 1009 report's bar for long exact copy: >= .99).

## 8. Brainstorm (three read-only agents, 2026-10-24) — the main ideas, with what tonight's data says

* Representation (A): ridge = conditional mean, shrinks rare-token identity and deflates K norms (flat attention ->
  blended copies); mid-layer contextual content of the 8B is not in the 1.7B's same-position state (feas_h: h adds 0).
  Proposed: K gain / manifold projection (old 1009 note: forcing native K norms DESTROYED recall for learned maps),
  receiver-embedding token features E_rcv[t], E_rcv[t-1] (lookup, no receiver pass), ordered multi-position window,
  a copy-preserving map class (map into the receiver residual, then the frozen receiver W_k / k_norm / W_v).
* Training signal (B): the task map's held-out KL .031/token is ~15 nats per 500-token reply; exact copy needs ~0
  flips, so per-token mean KL optimizes the wrong unit. Proposed: flip / KL-budget diagnostic (done: copytest), on-policy
  (stage2.cont.source = "student" exists), flip-weighted loss + sequence-level held-out selection, gold-target copy rows.
* Mechanism (C): copy-aware decoding over the context ids (keeps no receiver pass; changes what "the map" claims),
  two-pass mapped retrieval + native re-read of the selected message (partial receiver pass: the user's call), source
  fallback router (ceiling ~ max(map, 1.7B)), nonlinear cross-position mapper (weeks; gated by the alpha target).

## 9. Can the map do it WITH REASONING? (user 2026-10-24: "if it cant then its not in the mapped info")

mrcr@on / ruler@on (thinking on: think sampling, 4096 -> retry 8192, scored after </think>; screen n = 100, D29 items
of the @on window, the same for every arm):

| | off: 1.7B / 8B / map | on: 1.7B / 8B / map |
|---|---|---|
| MRCR | .290 / .408 / .244 | .326 / .425 / .240 (map vs 1.7B -.086*) |
| RULER | .878 / .915 / .667 | .745 / .790 / .568 |
| RULER multikey_3 | 1.00 / 1.00 / .00 | .50 / 1.00 / .00 |
| RULER multikey_2 | 1.00 / 1.00 / .62 | .75 / 1.00 / .62 |
| RULER vt (multi-hop) | .77 / .49 / .20 | .97 / 1.00 / .71 |

(Thinking on costs every arm on cwe / fwe aggregation under the think budget: compare per task.)
* Verbatim recall (MRCR) and multi-token key binding (multikey_3) are NOT recoverable by reasoning: not in the mapped
  cache in a usable form. Multi-hop chains (vt) ARE: .20 -> .71 with thinking.

## 10. Teacher-forced copy test (copytest.py) and token-feature filter (feas_tok.py)

| cache | top-1 on gold reply (all 100) | flip-free after 16 tokens | top-1 on the 32 items the 8B copies exactly |
|---|---|---|---|
| sup1k_tok | .951 | 1 | .977 |
| task_mrcr_tok | .980 | 13 | .992 |
| sup1k_tok + native assistant-reply rows | .991 | 41 | .997 |
| all native | .991 | 43 | .998 |

Task data halves the per-token copy error but stays far from native; native reply rows = native copy fidelity.

feas_tok (held-out relative error all / rare-token rows): L18 V src_tok .714/.725, rcv_tok (the 8B's own embedding
rows) .715/.726, + ordered window t-1, t-2 .727/.740; L30 V .686/.703, .686/.703, .695/.715. Receiver embeddings and an
ordered source window add nothing to a linear per-position map (the window overfits slightly).

## 11. Snap oracle (snap.py; stdout of 2026-10-24 night, recorded here) and the MLP filter

Snap = replace a reply's body with the history reply it best matches (ratio >= tau), keeping the arm's own choice
(an upper bound for copy-aware decoding, not a decoder). MRCR mean (unsnapped / tau .5 / tau .7):
1.7B .290 / .305 / .297; 8B .408 / .415 / .415; sup1k_tok .244 / .271 / .261; task_mrcr_tok .327 / .347 / .338;
task_mrcr_tok_r1 .354 / .371 (+.081 [+.007,+.156]* vs 1.7B) / .365; mix_mrcr_tok .284 / .297 / .295.

feas_mlp (ridge vs ridge + residual 2-layer MLP, src_tok features, 36 x 4k pool docs; held-out relative error, cos):
L18 V .716 (.688) -> .714 (.691); L18 K .438 -> .437; L30 V .688 (.717) -> .672 (.731); L30 K .348 -> .347.

Critic review of the draft report (2026-10-24): other 1.7B -> 8B maps on the pod score multikey_3 > 0 with thinking off
on the same items (sup1k_copy_mapq 3/8, sup1k_tok_copy 2/8, ...): the 0/8 is a property of sup1k_tok, not a source
limit. MRCR thinking-on also barely helps the natives (90 shared items: 1.7B .296 -> .315, 8B .395 -> .433, map .254
-> .232), so it cannot separate "absent" from "reasoning does not help copying". task_mrcr_tok_r1 is n.s. vs the 8B
on MRCR (-.054 [-.132,+.022]). Task map + native reply rows = .383.

## 12. Final candidates (compare_r4 / locslice)

mix_mrcr_tok seed 1: MRCR .266, RULER .639, DevEval .340 (+.060 [+.000,+.126]), ZebraLogic .420, LoCoMo slice .290
(+.048). mix2_mrcr_tok (74% MRCR rows): MRCR .303 (+.013), RULER .637, DevEval .270, ZebraLogic .390, LoCoMo slice
.269 (+.027); best held-out KL .126 @ 120. MRCR share 0 / 48 / 74 / 100% -> MRCR .244 / ~.27 / .303 / ~.34,
ZebraLogic .43 / ~.43 / .39 / ~.24. 96-doc MLP filter: L18 V ridge .649 vs + MLP .646.
