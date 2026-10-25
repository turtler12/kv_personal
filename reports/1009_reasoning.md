# Reasoning with KV transfer (1.7B → 8B, Qwen3 thinking on): iterations and findings (2026-10-09/10)

## Summary (read this first)

**Final numbers (200 ZebraLogic items, matched): H0 HeteroFold + reasoning traces .750, K1 .695, R1 .680 vs 1.7B alone
.585 and 8B alone .800 (all three significantly above the 1.7B). CONTROL: the 1.7B itself LoRA-tuned on the same 8B
traces (parameter-matched, generating alone) .690 (rank 32: .715) -- most of the gain is task tuning on in-domain 8B
reasoning traces, which the map delivers through B's context and a tuned small model gets on its own. Data: more
DISTINCT training contexts help (115 → 460 puzzles: .45 → .78); more questions on the same contexts do not; capacity
(rank 64) and budget (2× steps) do not. Non-reasoning long-context QA (Part 2): on-policy distillation helps only a
little and only on ContractNLI (+.036 on-policy FineWeb continuations, +.072 eval-specific, above the 8B alone);
eval-specific on-policy also +.077 on LongHealth; QuALITY unchanged. Figures: `plots/reasoning_zebralogic_1.7B-to-8B_{dev64,final200}.png` (every arm on
the same items) and the shaded ON-POLICY column in `plots/{quality,contractnli,longhealth}_1.7B-4B-8B.png`.**
 -- checked against the final 200-item results

**Result.** KV-cache transfer 1.7B → 8B now works WITH reasoning (Qwen3 thinking mode) on ZebraLogic. On the same 200
items (paired 95% bootstrap CIs), every map whose learned stage was trained on the 8B's reasoning traces beats the 1.7B
reasoning on its own context:

| arm (200 items) | acc | vs 1.7B alone | vs 8B alone |
|---|---|---|---|
| 8B alone | .800 | +.215 [+.145, +.285] | – |
| **H0** HeteroFold (Recolor+calib) + reasoning traces | **.750** | **+.165 [+.095, +.235]** | −.050 [−.100, .000] |
| **it12** KVLingo + reasoning traces (all 1,695 questions) + copy items | **.730** | **+.145 [+.075, +.215]** | −.070 |
| **R0** KVLingo + reasoning traces | **.710** | **+.125 [+.050, +.200]** | −.090 |
| **K1** ridge + key-norm + reasoning traces | **.695** | **+.110 [+.035, +.180]** | −.105 |
| **R1** KVLingo + reasoning traces + copy items | **.680** | **+.095 [+.020, +.170]** | −.120 |
| 1.7B alone (target) | .585 | – | −.215 |
| **CONTROL: 1.7B + LoRA r32 tuned on the SAME 8B traces, alone** | **.715** | **+.130 [+.060, +.205]** | −.085 |
| **CONTROL: 1.7B + LoRA r3 (≈ map-adapter size), alone** | **.690** | **+.105 [+.035, +.175]** | −.110 |
| 8B, question only | .210 | −.375 | −.590 |
| KVLingo trained on FineWeb (before) | .160 | −.425 | −.640 |

Up from .016–.160 for every FineWeb-trained map; the best (H0) recovers 77% of the 1.7B→8B gap. The reasoning-trained
maps do not differ significantly from each other (H0 − K1 +.055 [−.005, +.120]; R1 − R0 −.030 [−.090, +.030]).

**⚠ Important control (`kvt/reason_sft.py`, same traces / KL / steps):** fine-tuning the 1.7B ALONE on the same 8B
reasoning traces gets about as far as the transfer maps -- H0 − tuned-1.7B(r32) = +.035 [−.020, +.090] (n.s.),
H0 − tuned-1.7B(r3) = +.060 [+.005, +.120] (marginal), R0 − tuned-1.7B(r32) = −.005 (tie). So most of the gain over the
UNTUNED 1.7B comes from the in-domain reasoning data, which helps a fine-tuned small model just as much. What is
established: KV transfer with reasoning went from broken (.16) to at least as good as a 1.7B trained on the same data
(and, nominally, slightly better for H0). What is NOT yet shown: a clear advantage from the 8B's larger reasoning
capacity over that tuned-1.7B baseline -- the fair bar for future work is the tuned 1.7B (.69–.72), not .585.

**What makes reasoning work -- the mapped prefill must keep the information the big model READS while it reasons:**
1. *The failure was exact recall, through the KEYS* (copy test, 32 items). FineWeb maps keep the gist (number of houses,
   which values exist) but drop or invent individual clues; with the 8B's native keys every map's values already carry
   the information (value-token recall ≥ .996), so the loss is in addressing. Recall must be near-perfect: 93% per-token
   recall leaves ~3 wrong names per puzzle -- enough to make it unsolvable, and the model then re-checks until the
   budget ends (independent readers: dropped clues → under-determined puzzle; invented clues → contradictions).
2. *Train the learned stage on the 8B's own REASONING traces over chat-formatted context* -- this is the fix. Same
   loss (full-vocab KL), same rank-16 adapter, only the data changes from FineWeb continuations to (chat prefix |
   question + the 8B's thinking trace): held-out trace KL .185 → .035, value recall .93 → .99, and on 200 items
   reasoning .160 → .710 (KVLingo R0). The same data fix works on all three map families (HeteroFold H0 .750, ridge
   K1 .695). HeteroFold's own attention-output calibration run on the traces also beats the 1.7B on the dev set
   (H1 .609, 64 items; two knobs vs H0) but trails the logit KL.
3. *Exact recall alone is not enough.* Training only to restate the context gives the best recall (.998) but only
   1.7B-level reasoning (C0 .562 vs R0 .672 on the same 64 dev items). Adding restatement items on top of the traces
   does NOT help (R1 − R0 = −.030 [−.090, +.030] on 200 items; the +.11 seen on the 64 dev items was noise).
4. *The traces must come from contexts like the task's.* A map trained on generic HotpotQA + GSM8K traces reaches only
   .328 (64 dev items): little pressure to retain dense name/value/relation tables.
5. *What is and isn't the constraint.* Not: training steps (2×: tie), adapter capacity (rank 64 with alpha/r scaling:
   tie), exposure bias (on-policy student traces: tie), key-norm alone (fixes ridge recall .54 → .90 but reasoning
   loops 45%) -- all on the 64 dev items. More traces on the same puzzles helps at most slightly (it12 − R1 +.050
   [.000, +.105] on 200). The number of distinct training puzzles mattered up to ~460 (R1 recipe, 64 dev items:
   115 → 230 → 460 = .453 → .641 → .781) but is NOT a constraint beyond it: with unlimited synthetic puzzles
   (`kvt/zebra_synth.py`, iteration 15) the best recipe (H0) stays at .750 / .745 on 1,000 / 2,000 puzzles (200 real
   eval items) while its trace KL keeps falling (.033 → .021 → .017) -- the remaining ~5-point gap to the 8B is not a
   data, step, capacity or exposure-bias limit. A map trained ONLY on generated puzzles transfers to the real
   puzzles as well as one trained on real ones.
6. *Caveats.* The reasoning maps are trained on ZebraLogic-train puzzles (sizes disjoint from the eval; eval-matched
   per the per-eval rule). They do not transfer to 16k-token haystacks (BABILong qa2: 17–25% loops; and there the 8B
   is no better than the 1.7B) and LongReason cannot separate methods (8B question-only .656). A general reasoning map
   needs information-dense generic training contexts. Loops are a diagnostic only (never trained on); all reasoning-
   trained maps loop ≤1% on ZebraLogic.

Goal: A→B with reasoning at ≈ A-native accuracy. Dev set: ZebraLogic (mc_mode, Medium+Large, one question per puzzle),
first 64 items in `kvt.reason_benches` order; context ~330 tokens; 8192-token thinking budget; sampled (t 0.6 / p 0.95 /
k 20). Harness: `kvt/reason.py` (StaticCache + grouped-query decode attention + CUDA graphs; loop diagnostic: tail block
repeated ≥3×, stops the row, scored wrong; loops are never a training signal).

## Baselines (before iterations)
| arm | acc | finished | notes |
|---|---|---|---|
| B native (8B) | .875 (48) | .88 | |
| A native (1.7B) | .583 (48) | .65 | **target** |
| B question-only | .146 (48) | 1.00 | floor |
| A→B ridge 200×16k (FineWeb) | .109 (64) | .58 | hallucinates clues |
| A→B Recolor+calib 200×16k (FineWeb) | .016 (64) | .17 | hallucinates clues, loops |

## Iterations

### Iteration 0: what fails (independent reader, 96 transfer traces + 48 per native arm)
- **No harness bug; the context gets through, the relations do not.** Transferred traces state the right number of
  houses in 100% (question-only: 6%), recall attribute values absent from the options (HeteroFold .69, ridge .34,
  question-only .01), and quote clue 1 verbatim (HeteroFold .80, ridge .20). Prompt/split token counts identical to B.
- **Verbatim clue recall by clue position** (≥60% of a clue's 4-grams appear in the thinking):

  | arm | first | early | late | last | invented clue numbers | re-check phrases / trace | finished |
  |---|---|---|---|---|---|---|---|
  | B native | .50 | .44 | .36 | .40 | 0 | 2.0 | .88 |
  | A native | .46 | .45 | .45 | .46 | 0 | 2.4 | .65 |
  | A→B HeteroFold | .80 | .52 | .30 | .24 | 6 | 31 | .18 |
  | A→B ridge | .20 | .04 | .02 | .01 | 125 | 28 | .61 |
  | B question-only | 0 | 0 | 0 | 0 | 26 | 0.4 | 1.00 |

  Natives recall every clue position equally; HeteroFold's recall decays with position (gist + the first clues),
  ridge keeps "which values exist" but invents the relations (templated clues, the classic Einstein riddle in 10/96).
  Both then notice the inconsistency ("typo", "not part of the problem") and re-check endlessly (≈30 re-check phrases
  per trace vs ≈2 native) until the budget runs out -- degenerate re-reading, not exact token loops (2-3%).
- Early transfer numbers were on the SHORTEST puzzles (the harness length-sorted items, so a partial run was biased);
  on the 24 items common to all arms: B .958, A .792, Bq .167, ridge .125, HeteroFold .000. Fixed: items now run in
  their hashed order (length-sorted only within 4-batch windows).
- **Principle for the iterations:** the mapped prefill must retain the information B actually READS during reasoning
  (exact clue relations at every position), not just the distributional gist that next-token prediction on FineWeb
  rewards. A cheap proxy for that is the per-clue verbatim recall above / the held-out KL on B's own reasoning traces.
- **Harness check (identity control):** 8B→8B through the exact identity mapper (`ridge@identity-control`) on the
  same split-prefill/bridge/static-cache path: **.781** vs 8B native .844 (n=32, sampling noise; 0 loops). The pipeline
  is sound; the failure is the maps.

### Iteration 1: copy test, where exactly is the information lost? (`kvt/reason_copytest.py`, 32 dev items)
B is teacher-forced to restate the puzzle verbatim over each prefix cache; top-1 accuracy on re-emitted tokens, split
into VALUE tokens (names / attribute values, wherever they occur) and other tokens. Oracle swaps replace parts of the
mapped cache with B's native cache.

| value-token top-1 (other) | ridge 200×16k | Recolor+calib 200×16k | KVLingo 200×16k (FineWeb distill) |
|---|---|---|---|
| B native prefix | 1.000 (.992) | 1.000 | 1.000 |
| no context | .400 (.712) | .400 | .400 |
| **mapped** | .538 (.786) | .829 (.901) | **.927** (.947) |
| mapped + key renorm (inference) | **.902** (.965) | .182 | .189 |
| **native K + mapped V** | **.999** | **.996** | **.999** |
| mapped K + native V | .734 | .831 | .888 |
| sink (pos 0) native | .560 | .830 | .930 |
| layers 0–8 native | .727 | .861 | .943 |
| layers 9–17 native | .949 | .947 | .983 |
| layers 18–26 native | .865 | .998 | 1.000 |
| layers 27–35 native | .577 | .866 | .942 |

**Findings.** (1) **Keys (addressing) are the bottleneck for every method**: with B's native keys, every map's VALUES
already carry essentially all the information (≥.996). (2) Ridge's keys break B's k_norm invariant (we map RoPE-free
keys AFTER k_norm; KVLingo/HeteroFold map before): re-imposing B's key RMS norm at inference, with no training, lifts
ridge's exact recall .54 → .90. The learned maps (KVLingo, Recolor+calib) already learned their own key scale, so
forcing the norm on them destroys recall (.18). (3) The damage is in the middle–late layers (9–26). (4) Teacher-forced,
the FineWeb KVLingo already restates the puzzle well (.93) -- so for it, reasoning must fail through COMPOUNDING small
errors during free generation, which is what on-policy trace distillation targets.

### Iteration 2: does better recall carry over to free reasoning? (64 dev items)
| arm | acc | finished | looped | copy-test value top-1 |
|---|---|---|---|---|
| KVLingo 200×16k (FineWeb distill) | .156 | .16 | .03 | .927 |
| ridge 200×16k + key renorm (inference) | .031 | .03 | **.45** | .902 |

- Teacher-forced recall of .93 per value token is NOT enough: a puzzle has ~40 value tokens, so a free restatement
  carries ~3 wrong names/values; one wrong clue makes the puzzle inconsistent and the model re-checks until the budget
  ends. **The bar is near-perfect recall (≥.99, what native keys give), not "good" recall.**
- Key renorm fixed ridge's recall but its reasoning degenerates into exact loops (45%) -- the renormed keys are
  addressable for copying but something in long generation breaks (attention sharpness / over-confident retrieval?).
- New targets: copy-test value top-1 → ≥.99 and finished-rate → native.

**Training on reasoning traces (R0, `kvt/reason_distill.py`):** FineWeb KVLingo map + rank-16 residual distilled on
the 8B's own thinking traces (chat prefix | question + first 1536 trace tokens), 460 ZebraLogic-train puzzles (disjoint
sizes), 240 steps × 8. Held-out trace KL **0.185 (FineWeb KVLingo) → 0.040** by step 100. (K1: same on ridge + key
renorm.)
- **Independent reader (training data + eval traces):** chat template, context/question boundary and train/eval size
  split all correct; teacher traces 100% `<think>`, coherent, no loops (68% hit the 1536-token cap = supervision is
  mostly clue restatement + early deduction, exactly the failing phase). **FineWeb-KVLingo restatement errors are
  OMISSIONS, not substitutions**: 38/45 clues correct, 0 with a wrong value, 7 DROPPED (mid-list identity / position
  clues) over 6 puzzles. With clues missing the puzzle is underdetermined; B finds several solutions, insists "the
  answer must be unique" and re-reads the prompt (23 re-read phrases / 10k chars vs 1.0 native) until the budget ends.
  Ridge+renorm loops repeat CORRECT content without committing, and invents positional clues where KVLingo drops them.
  → Restatement (copy) items should directly penalise omissions (iteration 3).
- **R0 trained (best step 219, held-out trace KL 0.185 → 0.0345). Copy test: value-token top-1 .927 → .994**
  (other tokens .947 → .974; native 1.000 / .992). Training on B's own reasoning traces -- never on copying -- closed
  almost all of the exact-recall gap; native keys now add only +.002 (the keys are fixed), native values −.026.

### ✅ Iteration 2 result: reasoning-trace distillation WORKS (R0)
| arm (ZebraLogic dev, 64 items unless noted) | acc | finished | looped | copy value top-1 |
|---|---|---|---|---|
| A→B KVLingo FineWeb distill | .156 | .16 | .03 | .927 |
| **A→B KVLingo + reasoning-trace distill (R0)** | **.672** | .67 | .00 | **.994** |
| A native (1.7B) | .583 (48) | .65 | – | – |
| B native (8B) | .875 (48) | .88 | – | 1.000 |

One change -- the distillation data: the 8B's OWN thinking traces on chat-formatted ZebraLogic-train puzzles (disjoint
sizes) instead of FineWeb continuations -- takes A→B from .156 to .672, above the 1.7B's native accuracy on this set,
with no loops. (Same-item native rows for the 64 items are being completed for the paired comparison.)

**Same 64 items (paired):**
| arm | acc | finished | looped |
|---|---|---|---|
| B native (8B) | .859 | .86 | 0 |
| **A→B ridge+key-renorm + reasoning-trace distill (K1)** | **.719** | .73 | 0 |
| **A→B KVLingo + reasoning-trace distill (R0)** | **.672** | .67 | 0 |
| A native (1.7B) -- target | .531 | .64 | 0 |
| A→B KVLingo FineWeb | .156 | .16 | .03 |
| B question-only | .156 | 1.00 | 0 |
| A→B ridge + key renorm (no distill) | .031 | .03 | .45 |

Both reasoning-distilled maps clearly exceed the 1.7B's native accuracy (target met on the dev set); K1 recovers about
half of the A→B gap up to the 8B. Next: is it the domain (ZebraLogic-train contexts) or reasoning traces in general?
→ generic maps trained ONLY on HotpotQA + GSM8K traces (iteration 6), evaluated on ZebraLogic and LongReason 16k.
- **Independent reader on R0 / K1 outputs:** no loops, garbage, prompt echo or lucky guesses; extraction exact (0
  mismatches on re-score). Clue restatement (9 items, 95 clues): **R0 93/95, K1 93/95, native B 95/95** (old FineWeb
  KVLingo 38/45 with 7 dropped). Doubt phrases per 10k chars: R0 1.8, K1 2.0 vs native 1.1–1.4 (old 9.4). Failures
  are almost all budget exhaustion: ~1/3 (R0) to ~1/2 (K1) start from ONE swapped / dropped / invented clue (e.g.
  tennis→basketball, Peter↔Arnold), the rest are logic errors like native A's. Paired: on the 30 items native A gets
  wrong, R0 is right on 18 and K1 on 19. **Remaining gap = rare single-token recall errors (~1 per 50 clues).**

### Iteration 5: is exact recall enough? (copy-only ablation C0)
Same base / items / steps as R0, but trained ONLY on restatement items (B re-emits the context verbatim over the mapped
prefix); held-out selection still on reasoning traces.
| map | copy value top-1 | held-out trace KL | ZebraLogic acc (64) |
|---|---|---|---|
| FineWeb KVLingo | .927 | .185 | .156 |
| C0 copy-only | **.998** | .159 | .562 |
| R0 reasoning traces | .994 | **.0345** | **.672** |
| K1 ridge+renorm + traces | .995 | – | **.719** |

**Recall is necessary but not sufficient.** Restatement training alone fixes verbatim recall (.998) and lifts reasoning
from .156 to .562 (≈ 1.7B native .531), but leaves the trace KL high (.159): the mapped cache supports copying yet B
still reasons differently over it. Distilling on B's own reasoning traces matches B's behaviour while it REASONS over
the context (KL .0345) and adds +.11 on top.

### Iteration 6: a GENERIC reasoning map? (trained only on HotpotQA + GSM8K traces, no eval-benchmark data)
| map | ZebraLogic (64) | LongReason 16k (64) |
|---|---|---|
| B native / A native / B question-only | .859 / .531 / .156 | .734 / .547 / **.656** |
| FineWeb KVLingo | .156 | .641 |
| G0 = KVLingo + generic traces | .328 | .656 |
| G1 = ridge+renorm + generic traces | .078 | .625 |
| R0 = KVLingo + ZebraLogic-train traces | .672 | .688 |
| K1 = ridge+renorm + ZebraLogic-train traces | .719 | – |

- Generic reasoning traces help (.156 → .328 on the KVLingo base) but far less than in-distribution traces (.672):
  the traces must come from contexts that carry the KIND of exact information the task needs (dense name/value/
  relation tables here; HotpotQA paragraphs + short GSM8K problems put little pressure on exact retention).
- LongReason 16k cannot separate methods: B question-only reaches .656 (the questions are largely self-contained).
  Useful only as a sanity check: R0 (trained on ~330-token puzzles) does not hurt at 16k contexts (.688).
- BABILong qa2 16k (question-only 0, A .417) is the context-dependent long benchmark → evals queued.

### Iteration 3 result: recall items + reasoning traces together (R1) -- best so far
R1 = R0 + restatement (copy) items interleaved with the trace items + copy-weighted KL (β=4: positions that copy a
context 4-gram weigh 5×). Copy test value top-1 .997; held-out trace KL .0436 (R0 .0345 -- half the trace passes).
**ZebraLogic .781** (64; finished .80, 0 loops) vs R0 .672, C0 (copy only) .562, A native .531, B native .859:
recall training and reasoning-trace distillation are complementary; together they recover ~76% of the A→B gap.

### Iteration 10: K1 base + R1 objective (KR) -- under-trained
ridge+key-renorm base + traces + copy items + β=4, 240 steps: ZebraLogic **.516**, held-out trace KL .085 (K1 .045,
R1 .044). The ridge base starts far from B (trace KL .21 vs KVLingo's .185 → after 240 steps K1 .045) and the copy
items halve the trace passes, so it did not converge: **training budget is a live constraint** → re-run at 480 steps
(it11, with R1 at 480 for the same budget). Held-out trace KL broadly tracks accuracy across maps
(FineWeb .185 → .156; C0 .159 → .562; KR .085 → .516; K1 .045 → .719; R1 .044 → .781; R0 .035 → .672 is the outlier).

### BABILong qa2 16k: not usable as a transfer benchmark (fails the native sanity check)
48 items: B native .333 < A native .375 (the 8B over-thinks the 15k-token haystack), so there is no A→B gap to recover.
Transfers: G0 (generic) .312 (10% loops), R1 .229, R0 .208, K1 .188 (25% loops), FineWeb KVLingo .167. The
ZebraLogic-trained maps do NOT carry over to 16k haystacks (17–25% loops); the generic map degrades least.

### Iterations 8, 9, 11: what is NOT the constraint (ZebraLogic, 64 items; SE ≈ ±.055)
| map | change vs its reference | held-out trace KL | acc |
|---|---|---|---|
| R1 (KVLingo + traces + copy, 240 steps) | reference | .044 | .781 |
| R1b | 2× steps (480) | .036 | .750 |
| K1 (ridge+renorm + traces, 240) | reference | .045 | .719 |
| it8a | K1 at 2× steps | .039 | .703 |
| it8b | K1 at 2× steps, rank 64 | .057 | .328 |
| P1 | K1 recipe + ON-POLICY student traces (sampled through K1), 480 steps | .053 | .719 |
| KRb | ridge+renorm + traces + copy, 480 steps | .068 | .578 |

- **Training budget is not the constraint** once converged (R1b ≈ R1); **on-policy traces add nothing** (P1 = K1):
  exposure bias is not what limits the remaining gap.
- Copy items help the KVLingo base (R0 .672 → R1 .781) but hurt the ridge+renorm base (K1 .719 → KRb .578, still
  under-converged at KL .068): the ridge base needs its trace passes to repair the keys/values first.
- A 200-item confirmation (R1, K1, natives) is queued for the final numbers.
- **Rank 64 is UNDER-optimised, not overfit** (independent reader): its held-out KL never rises and it fits train AND
  held-out worse than rank 16 (train KL .028 vs .020; held-out .057 vs .039). The adapter has no rank scaling (no
  alpha/r; A ~ N(0, .02), B = 0, same lr), so rank 64 is effectively a different step size / init, not just more
  capacity. Capacity is therefore NOT ruled out as a constraint -- an alpha/r-scaled rank-64 run is the follow-up.

### Iteration 7: HeteroFold on reasoning (Recolor+calib 200×16k base, same 460 ZebraLogic-train traces)
| map | objective on the reasoning traces | held-out trace KL | copy value top-1 | acc (64) |
|---|---|---|---|---|
| Recolor+calib (FineWeb) | – | .262 | .829 | .016 |
| **H0** | final-logit KL (KVLingo objective) | **.033** | .996 | **.750** |
| **H1** | attention-output relative MSE (HeteroFold's calibration objective), every 4th layer -- NB two knobs vs H0 (objective AND loss_every 4) | .095 | .983 | **.609** (5% loops) |

Reasoning transfer is not specific to KVLingo: the SAME fix (train the learned stage on the 8B's reasoning traces
over chat-formatted context) takes HeteroFold from .016 to .750. HeteroFold's own attention-output calibration, run on
reasoning traces, also clears the 1.7B (.609) but trails the logit KL: matching attention outputs layer by layer is a
weaker proxy for "B continues its reasoning identically" than matching B's next-token distribution.
- **Independent reader (H0 / H1 / it8b):** no garbage, prompt echo, wrong language or leakage; chat template correct.
  When an arm commits to an answer it is right 98% of the time (H0, H1, K1; it8b 84%), so **the remaining gap is
  budget exhaustion caused by recall errors** (a swapped entity, a dropped clue → contradiction or an under-determined
  puzzle → re-checking until 8192 tokens), not wrong reasoning. Clue lines restated correctly (all 64 items, out of
  679): B 612 (matcher ceiling), it8a 616, K1 600, H0 574, H1 512, it8b 416. H1's loops (3 items) are failed attempts
  to recall an attribute VALUE LIST verbatim ("black, blonde, red, and..." ×100). One B row is correct but cut at the
  budget (B ≈ .875); scoring is equally strict for all arms. The copy-test recall (.976 for it8b) under-states
  clue-level errors: per-token teacher-forced recall is necessary but not a sufficient proxy.

## Confirmation: 200 ZebraLogic items (same items for every arm; paired bootstrap 95% CI, 4000 resamples)
| arm | acc | vs A native | vs B native | finished |
|---|---|---|---|---|
| B native (8B) | .800 [.745, .855] | +.215 | – | .80 |
| **H0: Recolor+calib + reasoning traces (KL)** | **.750 [.685, .810]** | **+.165 [+.095, +.235]** | −.050 [−.100, .000] | .76 |
| **K1: ridge+key-norm + reasoning traces** | **.695 [.630, .760]** | **+.110 [+.035, +.180]** | −.105 [−.165, −.045] | .70 |
| **R1: KVLingo + traces + copy** | **.680 [.615, .745]** | **+.095 [+.020, +.170]** | −.120 [−.180, −.060] | .70 |
| A native (1.7B) -- target | .585 [.515, .655] | – | −.215 | .64 |
| B question-only | .210 | −.375 | −.590 | 1.00 |
| KVLingo (FineWeb distill) | .160 | −.425 | −.640 | .17 |

**All three reasoning-trained maps clearly beat the 1.7B's native accuracy; the best (HeteroFold base + reasoning-trace
KL, H0) recovers 77% of the A→B gap and is within 5 points of the 8B reasoning natively (CI touches 0).** The 64-item
dev ranking (R1 > H0 > K1) was within noise; on 200 items H0 leads.

Figures: `plots/reasoning_zebralogic_1.7B-to-8B_final200.png` (200 items) and `..._dev64.png` (all iterations, 64 dev items).

## Status at 03:00 UTC and follow-ups (queue on the pod keeps running: `python tools/qmulti.py status`)
- **Still landing:** it14 data-size curve (R1 recipe on 115 / 230 training puzzles vs 460), it12 data scale (traces
  for ALL 1,695 questions of the training puzzles → R1 recipe at equal passes per trace), it13 capacity done right
  (R1 recipe at rank 64 with alpha/r scaling = rank-16 step size), plus the parallel session's `reason_sft` control
  (distil the 8B into the 1.7B with the same data) and on-policy QA maps. Read results with
  `python /root/rescore.py zebralogic` on the pod; plot with `python tools/reason_plot.py zebralogic`.
- **Open questions:** (1) a GENERIC reasoning map needs information-dense generic training contexts (synthetic logic
  grids / tables / variable tracking, not HotpotQA+GSM8K); (2) long contexts: the ZebraLogic-trained maps loop on 16k
  haystacks -- train on long-context reasoning traces; (3) why the HeteroFold base (H0) ends best: lowest held-out trace
  KL (.033) from a richer base (Recolor's 3-layer neighbourhood + calibration).
- **it14 data-size curve (R1 recipe, 64 dev items; queued by the parallel session):** 115 training puzzles .453,
  230 → .641, 460 → .781 (R1). **The number of training puzzles is still a live constraint** → it12 (all 1,695
  questions of the training puzzles, traces at the 1536-token cap: B .261) queued at R1's passes per trace (836 steps),
  evaluated on the 64 dev and the 200 confirmation items.

### Iteration 12–14: data amount, capacity, and the CONTROL (64 dev items)
| arm | acc |
|---|---|
| R1 recipe, 115 training puzzles (4.2 passes/item) | .453 |
| R1 recipe, 230 training puzzles | .641 |
| R1 recipe, 460 training puzzles (= R1) | .781 |
| R1 at rank 64, alpha 16 (properly scaled) | .688 (tie with R1 → capacity is not the limit) |
| **CONTROL: 1.7B + LoRA rank 3 (3.3M params ≈ the map adapter), same traces + KL, generating ALONE** | **.719** |
| **CONTROL: 1.7B + LoRA rank 32 (35M params)** | **.781** |
| 1.7B alone / 8B alone | .531 / .859 |

- **More training puzzles help monotonically** (115 → 230 → 460: .45 → .64 → .78); the run on all questions of the
  460 puzzles (it12) is queued.
- **The control matches the maps.** Distilling the SAME 8B traces with the SAME loss into the 1.7B's own weights
  (parameter-matched LoRA) reaches .719 -- the same as K1, and the rank-32 LoRA .781 = R1. So on ZebraLogic most of
  the gain over the 1.7B alone is task tuning on the 8B's reasoning traces, and the tuned 1.7B decodes ~5× cheaper
  than the 8B. The maps do fix something real (FineWeb maps sat at .16, far BELOW the 1.7B), but "KV transfer beats
  the small model" does not hold against a fairly tuned small model on this task. 200-item control evals queued.
- **it13 capacity, done right:** R1 recipe at rank 64 with alpha/r scaling (= rank-16 step size): .688 (64), held-out
  KL .0438 (R1 .0436) → **adapter capacity is not the constraint.**
- **it12 more traces on the SAME contexts:** R1 recipe on all 1,695 questions of the 517 training puzzles (3,200 docs,
  836 steps = R1's passes per trace): .734 (64), held-out KL .0359 → tie with R1. Together with it14 (115 → 230 → 460
  puzzles: .453 → .641 → .781), **the live constraint is the number of DISTINCT training contexts, not traces per
  context** -- the next lever is more (e.g. synthetic) puzzles. On 200 items: it12 .730 vs R1 .680 (+.050 [.000, +.105]), vs R0 .710.
- **200-item controls:** 1.7B + LoRA rank 3 (parameter-matched) **.690**, rank 32 **.715** -- vs maps H0 .750, K1 .695,
  R1 .680; 1.7B alone .585, 8B .800. A fairly tuned 1.7B matches the maps; only HeteroFold H0 is nominally above it
  (within CI).
- **More questions on the SAME puzzles does not help:** all 3,200 questions of the 460 training puzzles (R1 recipe,
  same passes/item) .734 vs R1 .781 (64 items, tie). More DISTINCT puzzles did (115 → 230 → 460: .45 → .64 → .78):
  what matters is the number of distinct contexts.

## Part 2: does on-policy distillation help NON-reasoning long-context QA? (kvt/qa_onpolicy.py)
Matched design: every map CONTINUES training the same canonical KVLingo map (kv_r16_d500_v2@fineweb-16k-s16-n200:
200×16k base + FineWeb distill 500×1k) with the same rank 16 / 240 steps × 8 / lr 3e-4; only the training docs differ.
Evaluated with the original long-QA setup (`evaluate-benchmark --mapper-file`, letters, ctx split, 500 questions,
1.7B→8B) and added to the original long-QA plots (shaded "on-policy" column).
| map | training docs |
|---|---|
| canonical start | (none: the campaign map) |
| Q-off (control: "just more training") | the canonical 500 FineWeb distill docs, REAL last-128-token continuation |
| Q-on (variant 1) | the SAME 896-token FineWeb prefixes, continuation = 128 tokens SAMPLED from the 8B |
| Q-eval (variant 2, per benchmark) | the benchmark's OWN non-eval docs + questions in the exact eval format, continuation = question + 64 tokens sampled from the 8B after "Answer:" |

Independent reader on the training data: formats byte-identical to the eval (500/500), no eval-document leakage, 8B
continuations fluent (~2% repetitive). Caveats: QuALITY has only 237 usable non-eval docs, so the own-QuALITY held-out
block shares documents with its training rows (affects only checkpoint selection); the 8B's QuALITY responses are 59%
"Okay, let me try to figure out ..." monologue after the letter (its genuine non-thinking behaviour; only the first
token is the scored letter); ContractNLI responses are short label + explanation.

### Part 2 results (1.7B→8B, 500 questions, paired document-clustered CIs)
| map | QuALITY | ContractNLI | LongHealth |
|---|---|---|---|
| 1.7B alone / 8B alone | .586 / .756 | .482 / .660 | .662 / .787 |
| canonical start (KVLingo 200×16k, FineWeb distill) | .674 | .618 | .527 |
| Q-off: + more FineWeb distill, real continuation | .674 | .614 | .527 |
| Q-on: + FineWeb prefixes, 8B ON-POLICY continuation | .670 | .650 | .535 |
| Q-eval: + own docs/questions, 8B ON-POLICY responses | .680 | **.686** | **.605** (2-fold patient split, union) |

| paired Δ | QuALITY | ContractNLI | LongHealth |
|---|---|---|---|
| Q-off − canonical ("just more training") | .000 | −.004 [−.018, +.010] | .000 [−.013, +.010] |
| **Q-on − Q-off** (on-policy continuation, same prefixes) | −.004 [−.022, +.017] | **+.036 [+.012, +.061]** | +.007 [−.020, +.033] |
| **Q-eval − Q-off** (eval-specific on-policy) | +.006 [−.025, +.040] | **+.072 [+.034, +.110]** | **+.077 [+.043, +.110]** |

**Verdict (non-reasoning): on-policy helps modestly, not dramatically.** More training on real FineWeb does nothing
(Q-off = canonical), so any gain is the data. GENERIC on-policy (FineWeb prefixes + the 8B's own continuation) helps
only ContractNLI (+.036). EVAL-SPECIFIC on-policy (the benchmark's own documents + questions + the 8B's own answers)
gives a consistent ~+.07 on ContractNLI (+.072, .686, above the 8B alone .660) and LongHealth (+.077, .605 -- via the
2-fold patient split; still below the 1.7B alone .662), and nothing on QuALITY. Versus reasoning (+.5–.6): a small,
benchmark-dependent help, as expected.

### Why does on-policy help SO much more for reasoning? (both parts together)
1. **Answering MC QA needs gist; reasoning needs exact recall, repeatedly.** For letter-scored QA the 8B reads the
   question and emits one token -- the FineWeb-distilled map already carries enough (KVLingo was ABOVE the 1.7B on
   QuALITY/ContractNLI before any of this). In reasoning, the 8B re-reads the context dozens of times over thousands of
   self-generated tokens; one wrong or missing clue makes the puzzle inconsistent and the trace never converges. Recall
   that is "93% per token" is fine for gist QA and fatal for reasoning -- so the reasoning failure was much larger
   (.16 vs 1.7B .59) and so was the room to fix it.
2. **The distribution shift was much larger for reasoning.** FineWeb plain-text continuations vs chat template +
   thinking mode + dense name/value/relation tables: the reasoning maps were applied far out of their training
   distribution; the QA maps (plain text, letters) were not. On-policy reasoning traces close that shift; for QA there
   is little shift to close (ContractNLI -- contracts, the text least like FineWeb -- is where it helped).
3. **Part of the reasoning gain is task tuning, not transfer.** The parameter-matched control (the 1.7B LoRA-tuned on
   the same 8B traces, generating alone) reaches .690 on 200 items vs the maps' .68–.75: training on in-domain 8B
   reasoning traces teaches the task itself. The map captures that same benefit through B's context, but a fairly
   tuned small model gets most of it too.
4. **Data:** more DISTINCT contexts help (115 → 460 puzzles: .45 → .78); more questions on the same contexts do not.

### Iteration 15: removing the data constraint -- SYNTHETIC puzzles (`kvt/zebra_synth.py`)
The live constraint was the number of distinct training puzzles (only 517 non-eval ZebraLogic puzzles exist). New
generator: fresh puzzles in ZebraLogic's exact format (25 attribute families, value sets, entity phrases, the 8 clue
relations at ZebraLogic's kind mix) in the EVAL size buckets, each with a UNIQUE solution (CSP solver, verified
against brute force in `tests/kvt/test_zebra_synth.py`), clues pruned to a minimal set (~10 per puzzle); none is an
eval puzzle. 2,400 built; the 8B's traces (1536-token cap, coherent `<think>` restatement + deduction, read by hand).
Contrast at H0's 4.2 passes/puzzle: H0 recipe on 1,000 and 2,000 synthetic puzzles, and the tuned-1.7B control
(LoRA r32) on the same 2,000 -- all scored on the same 200 real ZebraLogic eval items.
**Result (200 real eval items):** H0 recipe on 1,000 synthetic puzzles **.750** (held-out KL .0207), on 2,000 **.745**
(KL .0166) -- same as H0 on the 460 real training puzzles (.750, KL .033). (1) **Data is no longer the constraint**:
4× more distinct training puzzles keep lowering the trace KL but accuracy has plateaued at .75 (~5 points under the 8B's
.800); the earlier 115→230→460 curve was the R1 recipe on 64 items, H0 was already at its plateau. (2) **No real
training data is needed**: a map trained only on generated puzzles transfers to the real eval puzzles equally well.
(Tuned-1.7B control on the same 2,000 synthetic puzzles: NOT run -- killed, re-queued, then cancelled by the parallel session to prioritise its joint replications; the open comparison is whether, with data no longer limiting, transfer pulls ahead of the tuned 1.7B (.715 at 460 puzzles).)
