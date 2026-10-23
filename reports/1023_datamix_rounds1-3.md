# Datamix rounds 1-3: Qwen3 1.7B -> 8B

2026-10-23, branch `datamix`, pipeline `configs/pipelines/datamix-8b.toml`. Consolidated by a workflow: two analysts recomputed every number from the raw pod score files, three skeptics attacked the headline conclusions (verdicts below), and a critic picked round 4.

## TL;DR

- **No arm is a clear winner.** On RULER, only two arms have a 95% CI above sup1k (.617): sup1k_nu28 at +.045 [+.016,+.075] and sup1k_s1retr at +.035 [+.011,+.061]. Native 8B is at .905, so the gap is about 29 points and these gains are small next to it. Neither gain shows up on MRCR. nu28 also has worse held-out KL than sup1k, and ν was picked using RULER on this same eval set. On MRCR, only sup1k_nu16 clears 0: +.054 [+.017,+.096].
- **RULER is neither flat nor near native.** Every map arm trails native 8B by about .19 to .31 at 4k, 8k and 16k. UUID-key → UUID-value lookup (niah_multikey_3) scores **0/30 for all 17 map arms**; the natives score .97 (1.7B) and 1.00 (8B). Retrieval-family data raises word-key → UUID (niah_single_3, up to 24/30). It costs about 0.1 on aggregation (cwe+fwe) and hurts MRCR 2-needle items.
- **No clean generic data rule has come out yet.** Every generic-data lever ties with sup1k or loses to it. The retrieval gains look like training on a RULER look-alike, not a general gain. Next is a 2×2 block, token features × copy data, aimed at multikey_3.

## What was tried

All arms are scored on the full RULER set (n=390); none is limited to the 100-item screen any more. MRCR uses 93 items. Deltas are paired against sup1k; * means the 95% CI excludes 0. "single_3" is niah_single_3 correct out of 30. niah_multikey_3 is 0/30 for every map arm, so it is not a column.

| arm | one-knob change (vs) | RULER | Δ RULER vs sup1k [CI] | single_3 /30 | mk2 look-alike Δ | vt | aggr | MRCR | Δ MRCR [CI] |
|---|---|---|---|---|---|---|---|---|---|
| native 8B | target | .905 | +.289* | – | +.400* | .527 | .946 | .427 | +.225 [+.151,+.303] |
| native 1.7B | source | .848 | – | – | – | .653 | .639 | .334 | +.131 [+.068,+.199] |
| **sup1k** | baseline | **.617** | – | 15 | – | .200 | .537 | **.203** | – |
| sup1k fp32 | map arithmetic in fp32 | .611 | −.006 [−.014,.000] | Δ0 | −.033 | .200 | .532 | – | – |
| sup1k_nu16 | stage-1 ν 8→16 | .624 | +.007 | 15 | −.133 | .247 | .512 | .256 | **+.054 [+.017,+.096]*** |
| sup1k_nu28 | stage-1 ν 8→28 | .661 | **+.045 [+.016,+.075]*** | 17 | +.033 | .240 | .563 | .232 | +.030 [−.021,+.080] |
| sup1k_L32k | longer context | .604 | −.012 | 9 | +.100 | .193 | .511 | .177 | −.025 |
| sup1k_retr (refit) | + retrieval family in stage 2 | .563 | **−.053 [−.086,−.021]*** | 13 | +.033 | .200 | .461 | .145 | **−.057 [−.110,−.007]*** |
| sup1k_retr [old pin] | same recipe, old data pin | .615 | −.001 | 19 | .000 | .173 | .467 | .154 | −.048 |
| sup1k_s1retr (R2) | retrieval family in stage 1 | .652 | **+.035 [+.011,+.061]*** | 20 | +.033 | .213 | .561 | .196 | −.006 |
| sup1k_retr_both (R3) | retrieval in stages 1 and 2 | .617 | .000 | 22 | +.033 | .173 | .431 | .132 | **−.071 [−.118,−.032]*** |
| sup1k_qnative | question run native in stage 2 | .624 | +.007 | 9 | +.067 | .193 | .553 | .224 | +.021 |
| sup1k_retr_qnative | qnative (vs retr) | .613 | −.003 | 19 | +.033 | .187 | .442 | .234 | +.031 |
| sup1k_copykl | copy-weighted KL (×11) | .607 | −.009 | 11 | .000 | .200 | .536 | .252 | +.050 [−.003,+.104] |
| sup1k_qnative_copykl | qnative (vs copykl) | .611 | −.005 | 12 | .000 | .213 | .529 | .237 | +.034 |
| sup1k_retr_qnative_copykl | copykl (vs retr_qnative) | .612 | −.005 | 24 | +.100 | .193 | .441 | .217 | +.014 |
| s1_nu8 / nu16 / nu28 / retr | stage 1 only | .166 / .283 / .449 / .196 | −.45* to −.17* | – | −.600* | ≤.053 | .34–.45 | – | – |

**Gap to native 8B by length** (map minus native, paired):

| arm | 4k | 8k | 16k |
|---|---|---|---|
| sup1k | −.259 | −.306 | −.301 |
| nu28 | −.187 | −.290 | −.254 |
| s1retr | −.211 | −.276 | −.273 |

Most of nu28's gain is at 4k. At 8k and 16k the gap is nearly unchanged.

## What we learned

1. **UUID-key → UUID-value is 0/30 everywhere, but the cause is not yet known.** *(C1: qualified.)*
   - What holds: there is no partial credit hidden behind the 0. Arms find the correct needle in only 1–3 of 30 items, nearly all at 4k. Stage 1 alone answers "not present". After stage 2, the receiver invents a UUID instead.
   - What is not shown: that this is a stage-1 limit. The retrieval family has 0 of 276 UUID keys, so the UUID-key form was never trained. The relevant rows were barely seen (an estimated 3–6 UUID-value rows by the best checkpoint). copykl never weights the first token of an answer value, which is where multikey_3 fails.
2. **nu28 and s1retr are real-but-small gains at best, not winners.** *(C2: qualified.)*
   - What holds: both gains survive Holm correction (adjusted p = .026 and .034) and dropping any single task.
   - nu28: it loses on held-out KL (.1296 at step 25, against .1069 for sup1k). 46% of its gain is QA on n=30 cells. It does not replicate on MRCR (+.030, n.s.). ν is also non-monotone: nu16 gives only +.007.
   - s1retr: this is the cleanest one-knob contrast, because its stage-2 KL curve matches sup1k. But 36% of its gain is niah_single_3, which is close to the synthetic retrieval data, and it gives −.006 on MRCR.
   - There is no seed replica of sup1k, so the CIs leave out fit-to-fit variance.
3. **Precision and the question split are not the main cause of the gap. They are not ruled out in general.** *(C3: qualified.)*
   - fp32 map arithmetic ties bf16 (−.006). This only tests the map's own matrix multiply, on one arm and on RULER only.
   - A harmless numeric change flips about 2.6% of items and moves the score about 0.6 points. Treat that as a noise floor for every contrast.
   - qnative is a weak lever: it barely changes the training signal (untrained KL .310 vs .313). Of its three one-knob contrasts, only retr_qnative − retr refit is significant (+.050 RULER, +.089 MRCR). That one uses the refit sup1k_retr as its baseline, which looks anomalous.
4. **Retrieval-family data trades aggregation for single_3.** retr_both and retr_qnative_copykl gain UUID (+.12 / +.15*), but cwe+fwe drops by about 0.10* and MRCR 2-needle items drop by about 0.16. Net RULER is flat.
5. **The refit sup1k_retr is anomalous.** It sits 5.2 points below the old-pin fit of the same recipe name, which differs only in the data pin.
6. **Helper bug:** `ruler_tasks.py` keys arms by `arm_label`. For sup1k_retr, which has two result keys, it currently reports the old-pin score (.615) instead of the refit's (.563). The numbers in this report use the refit.

## Next round (critic's pick)

The critic's pick is a 2×2 on niah_multikey_3: token-identity features × copy-family data. The copy family has UUID-keyed rows: 118 log-grep rows and 41 table rows.

| arm | one knob | vs | status |
|---|---|---|---|
| A s1_tok | stage-1 token features → `embed_t_tm1` | s1_nu8 | running |
| B sup1k_tok | same | sup1k | running |
| C sup1k_copy | stage-2 prompts → copy family, question native | sup1k_qnative | queued |
| D sup1k_tok_copy | token features (on C) | sup1k_copy | needs a recipe |

- **Readouts:** multikey_3 exact, then correct needle found (first 8 hex characters). Then single_3, RULER overall and cwe+fwe, then MRCR. Also report the best step and how many UUID-key rows were seen by that checkpoint.
- **"Moved"** means at least 6/30 exact. The critic's priors are 15% for A, 25% for B, 20% for C and 35% for D.
- **Validity:** a fit with best step under 40, or fewer than about 25 UUID-key rows seen, counts as "not tested", not null.
- **Trade-off:** an arm that moves multikey_3 but drops RULER by .03 or more (CI excludes 0), or cwe+fwe by .08 or more, counts as a trade-off, not a win.
- **If B, C and D are all null:** round 5 is adapter capacity (mlp, then full). That needs a smoke run first and an exact-match eval on copy rows.
- **Stop:** retrieval and copykl stacks, ν sweeps, the nu28+s1retr stack, and more fp32, qnative-alone or L32k arms.
- **Cost:** about 6 GPU-h, which leaves about 10 GPU-h, enough for a conditional round 5 and the Mistral prep.

## Open decisions for you

1. ~~Approve recipe D~~ — added (`sup1k_tok_copy`, recipes.toml) and queued with the round-4 block.
2. **sup1k_copy_mapq:** run it now, or only if C or D moves multikey_3, as the critic suggests.
3. **sup1k seed replica** (about 9 minutes of fitting plus one RULER pass). This is C2's check on whether nu28 and s1retr are real. The critic says to run it only on an idle GPU.
4. **sup1k RULER with the question mapped at eval time** (n=390). This is C3's check that would rule out the split mismatch from the eval side.
5. **Data rule:** decide whether synthetic families that look like RULER (the retrieval family, possibly the copy family) are allowed in a "generic" mix. So far, gains from them are narrow and test-like.
6. **Round 5 direction if everything is null:** adapter capacity, which first needs a copy-row exact-match eval built.
7. ~~Fix `ruler_tasks.py`~~ — fixed (keeps the most complete, then newest result key per label).