# REFINED PLAN: R5 onward (moderator synthesis, 2026-10-29)

Sources: ~/kvwp/MAP_LESSONS.md, ~/kvwp/fixmaps_steer.md (22:05-23:05), ~/kvwp/fixmaps_designs.md, the Qwen log and the Gemma log (origin/fixmaps-qwen 4d014a3f, origin/fixmaps-gemma c8f6620f), and three critiques plus their debate.
Scope: this plan refines the current R5/R6/R7 plan. It adds exactly one new arm, the Qwen layer-band oracle. All three reviewers proposed it independently, and it replaces "R7 by default".

## 1. Open questions, ranked

1. **Does a generic-data gain transfer to eval contexts?**
   - Under the generic-only rule this is the binding question. If select-doc gains do not show up on eval prompts, no R5/R6/R7 variant can work.
   - The "1.7x gap" in P11 is not like-for-like. It compares s1 held-out .458 (stride positions, all layers) with s2 realised .79 (L31-55).
   - It is also not about length. The stage-1 docs are already 32,768 tokens, and realised error is flat across length (.77 vs .80).
   - It is settled by a transfer table built from existing captures, in minutes and with no eval.
2. **Which attention layers must improve to cross the knee on Qwen: shallow (L3-31) or deep (L35-63)?**
   - Even in-domain, per-token capacity gets L3-31 to ~.2-.36 centered while L35-63 stay at ~.64-.67 (steer 22:25).
   - If the shallow band cannot move gsminf, the MLP is predestined to tie, and R7 is low value.
3. **Which lever moves realised error in the band that matters?** The candidates are the objective (generic MSE refit vs KL-drifted s2), nonlinearity (MLP vs refit) and local context (taps vs refit).
   - This must be read against a shared linear-refit anchor.
   - Canonical s2 is not the "linear × per-token" cell, because it differs by objective/drift. Pure-MSE s1 scored .000 against s2's .167 (reports/1029_improve_maps.md:54).

Gemma-specific: ×1.25 (.317 vs .117, +.200 [+.100,+.317], 13 won / 1 lost) is the only deployable candidate. It is a best-of-3 picked on the screen items, so it needs disjoint-item confirmation before it counts as the incumbent.

## 2. Experiment sequence

Write the decision rules below into each log BEFORE the numbers land.

### Common prerequisites (both pairs, before any R5/R6 eval is read)
- **Transfer table**: CPU or one capture pass, minutes.
  - Same code, same positions, sink row dropped.
  - Per band, centered and uncentered k/v NRMSE as a RATIO to s2 on the same docs:
    - Qwen bands: L3-31 and L35-63.
    - Gemma: the 10 global k_g layers.
  - Each ratio on (i) the 32 generic select docs, used for selection, and (ii) the eval prompts, diagnostic only.
  - Rows: s2 (s2_es), gate_s1 vs gate_s2, refit, MLP, and later the taps.
  - Transfer ratio = (eval-prompt gain) / (select-doc gain).
- **Path smoke**:
  - The zero-init overlay or refit path through the exact eval path (Qwen HF one-shot; Gemma streamed vLLM export) must give rows close to canonical on 2 items. This is a GPU closeness check (memory: gpu-smoke-over-cpu-exactness), not bitwise equality.
  - On vLLM, external_prefix_cache_hits_total must rise.
  - Passing the smoke licenses reuse of the existing canonical rows: Qwen .167 cf78246b4417fa90; Gemma .117 1990f8c611b643f6 and .317 f20d8c068185c1c5.
- **Held fixed**: the same 60 screen items, seed 0, budget_first 16384, loop stop, one engine per pair. Decide on "all" only; n=20 buckets are description only.

### Qwen (gsminf, HF)

| # | Arm (knob) | Control | When | GPU-h |
|---|---|---|---|---|
| Q1 | Generic linear refit rlin16g (4d014a3f): objective/drift | s2 .167 | NOW, free GPU | ~0.5 |
| Q2 | Band oracle: natkv k+v on L3-31 only, s2 base (needs a small key-affecting layer filter on native_slots, kvt/evals/arms.py:103/155, plus a key test) | s2 .167; e.5 .467 as the knee reference | NOW, parallel | ~0.5 |
| Q2b | Band oracle: L35-63 only | same | only if Q2 < .40 | ~0.5 |
| Q3 | Generic MLP rmlp16g (7bed911a): nonlinearity | Q1 refit | when trained | ~0.5 |
| Q4 | R6 closed-form tap screen {1}, {1,2}, {1,2,4} (one knob; rank, λ, rows and slots fixed; same solver as Q1) | taps={} must reproduce Q1's select NRMSE within ~.01, otherwise fix the code first | parallel with R5, after conv code is committed | ~1-2 |
| Q5 | Eval of the best tap set only: local context | Q1 refit | after Q4 | ~0.5 |
| Q6 | R7 MLP+taps | Q3 / Q5 | proxy gate only | n/a until gated |

Pre-registered readouts:
- **Q2 (band oracle)**:
  - ≥ .40: shallow gains can cross the knee. Q3 vs Q1 is decisive, and R7 is allowed.
  - ≤ .25: the shallow band cannot move gsminf. Q3 is a predicted tie, R6 targets L35-63, and R7 is cancelled unless deep-band NRMSE moves.
  - In between: report it and change nothing.
- **Q1 (refit) vs s2**:
  - Significantly worse: MSE-refitting the slots destroys stage 2's gain. Every MSE-trained slot then needs the KL pass afterwards, and later arms are judged against the refit, not s2.
  - Wins: the lever is the objective. Carry the refit forward as the base, and drop the MLP unless Q3 − Q1 also wins.
- **MLP early stopping**:
  - If the best step is the last step and select loss is still falling > 1%/epoch, extend training once (≤ 2× steps).
  - Otherwise evaluate it and label a tie "under-trained, uninformative".
  - Do not run width or lr sweeps unless the MLP beats the refit.
- **Q3/Q5 kill rules** (generic select docs, deep band):
  - Nonlinearity is not the lever if MLP vs refit gives < 10% relative centered-NRMSE cut. Then no MLP in R7.
  - Context is not the lever if best taps vs refit gives < .03 absolute. Pre-register "tie expected", run Q5 once, and stop the context line if it ties.
- **Q4 gate**: evaluate the best tap set even if it misses the designs file's "≲ .3" gate (fixmaps_designs.md:39). That gate comes from uniform blends and was never validated for learned maps.
- **R7 gate (proxy only, never n=60 point estimates)**: all four must hold.
  1. MLP vs refit and taps vs refit each cut select-doc centered NRMSE by ≥ 10% in the band Q2 says matters.
  2. Additivity: the taps refit on the MLP residual still cuts ≥ 5%.
  3. Each transfers to eval prompts at ≥ 1/3 of its select-doc gain.
  4. Q2/Q2b say that band moves the eval.
- **STOP rules**: report to the user, without deciding, if any of these holds.
  - (a) Every arm's transfer ratio is < .33. The binding limit is then the generic-to-eval gap, and domain matching is forbidden.
  - (b) An arm reaches the e.5 realised level (ratio ≤ .5, ~.40 uncentered in L31-55) on eval prompts and still ties s2. Slot MSE is then not sufficient, and the next step is the stage-2 attention-target objective on those layers.
  - (c) Q1, Q3 and Q5 all tie, and none reaches the e.75 realised level (~.59).

### Gemma (docmath, vLLM)

| # | Arm (knob) | Control | When | GPU-h |
|---|---|---|---|---|
| G0 | ×1.25 confirmation: a disjoint 60-item docmath set with a fresh canonical arm, ×1.25 the single pre-registered setting | fresh canonical on the same items | NOW, idle vLLM GPU | ~0.5 |
| G1 | R5g ridge refit exported as an arm (fixg_r5_mlp.py ~396), τ=1 | canonical .117 | after the path smoke | ~0.25 |
| G2 | R5g k_g MLP (c8f6620f), τ=1 | G1 refit | when trained | ~0.25 |
| G3 | The same map at a fixed τ=1.25 | ×1.25 .317 | only for an arm with τ=1 point ≥ +.10 vs its control | ~0.25 each |
| G4 | R6 tap screen on the k_g globals, then eval of the best set at τ=1 | G1 refit | after the conv code is committed | ~1 + 0.25 |

Rules:
- τ is never re-gridded on docmath.
- The variance-matching gain 1/sqrt(1−NRMSE²) (1.27 from k_g .616) is an explanation only, not an arm and not a rule. It was fitted after the fact, Qwen falsifies it (it predicts 1.14, but every τ > 1 hurts Qwen), and the user closed generic τ re-derivation at 22:55.
- G0 fails (point estimate < +.05 or the sign flips): drop ×1.25 from the incumbent and say so.
- "Better map" for Gemma means beating .317 (G3), or beating .317 outright at τ=1. Beating .117 alone shows mechanism, not a better map.

### Logistics
- The conv code (context_taps) exists only as 10 uncommitted modified files in ~/kvwp/fixmaps-conv, and origin/fixmaps-conv does not exist. Commit and push it before Q4/G4; it is a blocker.
- Qwen τ is closed: 1.0 .167 > 1.25 .033 > 1.5 .000. The only exception is a final 2-arm {1.0, 1.25} re-check on a winning map.

## 3. Statistics rules

- **Power at n=60**:
  - The paired SE of the difference is ~.051-.059, based on observed CIs: e.75−s2 +.05 [−.083,+.183]; e.5−s2 +.30 [+.167,+.433]; Gemma ×1.25 +.20 [+.100,+.317].
  - The 95% half-width is ~.11.
  - The 80%-power minimum detectable effect is ~.15-.19. A true +.10 reaches CI > 0 only ~40-50% of the time.
  - So the screen detects knee crossings (e.5 = +.30), not increments. "Helps partly" cannot be read from evals, which is why R7 is gated on proxies.
- **WIN**: paired diff ≥ +.10 with CI lower bound > 0 against the ONE-KNOB control (not canonical s2 when the arm differs by two knobs), on the same engine.
- **Multiplicity**:
  - Use Holm within each pair's pre-registered contrast family {refit−s2, MLP−refit, besttaps−refit, R7}. That is at most 4 confirmatory contrasts per pair through R7.
  - Oracle arms (Q2/Q2b) and G0 are outside the family. They gate and confirm; they do not claim.
  - With 4 null arms, expect ~10% chance of one spurious "win". A single win with lower bound < ~+.03 is provisional.
- **Ties are ties** (memory: winning-means-clearly-winning). A tie does not kill an arm whose realised proxy moved less than the e.75 level. A +.05 to +.15 n.s. result goes to the user as "extend to fresh items?", not as a trigger for a new arm.
- **Adoption** requires all of the following:
  1. A win, Holm-adjusted.
  2. Replication on a DISJOINT 60-item set on the same engine with one pre-registered setting: same sign, ≥ +.05, ideally lower bound > 0.
    - Qwen can reuse the n=150 complement rows only if the run key and eval config match cf78246b (HF continuous, @on, budget_first 16384, seed 0). The 1028 rows are fedaf565, which is not shown to match. Otherwise decode canonical on those items too, ~0.5 GPU-h.
    - Gemma always needs a fresh canonical arm.
  3. One LongReason no-harm screen, for the adopted arm only.
  4. Generic held-out stage-2 KL no worse.
  5. Cost to apply stated as a % of map MACs. The Qwen MLP is +15% of the map and is acceptable only if it wins.
- **Selection hygiene**: every diagnostic so far (STEP A, τ, swaps) used the same 60 screen items, so the screen is partly spent. Eval prompts may confirm a proxy but never select (tap set, rank, λ and steps are chosen on generic select docs).

## 4. Claims weaker than stated, and the cheap firm-up

| Claim (MAP_LESSONS / steer) | Problem | Cheap firm-up |
|---|---|---|
| Goal header and steer lines 3-5: "GLM lesson = selection precision; R5/R6 aim at selection precision" | GLM's own map fails gsminf: .093 vs receiver .967, −.87 (1028 report). Qwen dir_c tied s2 (.183 vs .167). Every Qwen sharpening hurts. | Rewrite the target as the within-pair R2 ladder on full k AND v (e.75 .217 n.s.; e.5 .467). No GPU. |
| P6 (GLM sits past the knee, .16 vs .44-.62) | Cross-geometry uncentered NRMSE; already downgraded | Cite it only as a hypothesis. The user declined the GLM measurement (23:05). |
| P11 (1.7x realised vs held-out) | Different maps, positions and layers are compared. Length is not the cause: the docs are already 32k, and error is .77 vs .80 across length. | s2_es plus the transfer table (§2), minutes. |
| Recipe-v2 C (long eval-like data) | The stage-1 docs are already 32k. The domain part is forbidden. | Drop C at stage 1. Stage-2 row length (~3.3k) is a later, separate knob. |
| Recipe-v2 B (centered emphasis) | Unconstrained LS is invariant to output reweighting (P5), so B is a no-op for linear arms. | State it as the MLP's loss choice only. |
| P13 ("data is the biggest factor") | In-domain templated gsminf, now banned. It mixes drift undo, domain and easiness. | Q1 vs s2 (generic refit) on select docs and eval prompts. |
| P2 knee (~.40 realised for e.5) | Two points of a UNIFORM blend. A learned map's residual is non-uniform (L3-31 improves ~3x, L35-63 barely). | Q2/Q2b band oracle. Use ratio gates, as screens only. |
| P9 cross-pair ("magnitude matters for Qwen, direction for Gemma") | Qwen tested dir_c and Gemma tested dir; the other variants were never evaluated | Do not cite it as a mechanism. No run needed. |
| P10/P12 (sink hedging calibrates τ) | Post hoc. The proxies predicted τ wrongly (proxy miss #2). Qwen: context mass .27 vs .50, yet every τ hurts. | Log context/sink mass per arm in the transfer table. It predicts that better maps recover mass without τ. |
| "Gemma ×1.25 is a fix" | Best-of-3 on the selection screen, one eval. The less biased estimate is pre-specified ×1.5: +.133. | G0 disjoint replication. LongReason only if adopted. |

## 5. Remaining disagreements, and what settles them

1. **Gemma τ=1.25 arm: always, or only if τ=1 is ≥ +.10?** The moderator picks conditional (2 of 3 reviewers).
   - Settled by the first Gemma arm that wins at τ=1. If its τ=1.25 arm is not better than its τ=1 arm (the gain optimum falls as the map improves), conditional is right.
   - If a τ=1 tie later turns into a τ=1.25 win on another arm, run both by default from then on.
2. **Band oracle: one arm or two?** Run L3-31 first, and L35-63 only if L3-31 < .40.
   - Settled by Q2 itself.
   - Caveat: the natkv .617 point is on the s1 base, and no s2-base e=0 row exists (Qwen log line 216). The knee reference is therefore e.5 .467 on s2.
3. **MLP under-training: extend, or evaluate now?** Rule: extend once if the select loss is still falling > 1%/epoch. Settled by the ES curve.
4. **R7 gate: select docs or eval prompts?** Select docs select, and eval prompts only confirm (transfer ≥ 1/3).
   - The disagreement only matters if the two diverge. In that case the transfer table shows it and STOP (a) applies.
5. **Falsifier threshold for "reconstruction is not sufficient"**: ratio ≤ .5 (the e.5 level), not .6, because e.75 tied and e.5 won, so .6 sits inside the knee.
   - Settled only if a learned arm reaches ≤ .5 realised on eval prompts.
