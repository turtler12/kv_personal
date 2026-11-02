# PRINCIPLED DIRECTION (01:00, the user: "most generic principled thing, not small improvements")
Keep the principled objective (receiver BEHAVIOUR = KL), but fix how stage 2 measures and learns it:
1. CONTEXT-WEIGHTED KL: weight each token by w_t = KL(native || no-context) at that token (the information the cache must convey; no constants). This targets the P3 dilution.
2. LONG GENERIC stage-2 rows (16-32k from the canonical pool docs; length-matched, never domain-matched). This targets P11.
3. CAPACITY on the full-attention slots trained INSIDE stage 2 (MLP/taps; fixmaps-joint). This targets P14.
- One recipe for every pair, with no calibration constants: the temperature/ranking fixes become learned.
- Gain tweaks stop (R6n is the last, as a diagnostic).
- Run: (a) s2 with weighted KL on long rows vs canonical s2; (b) + capacity vs (a). Fixed protocol.
- History caveat: earlier attention-level losses (R1 attn_out, HeteroFold attn-KL, old attn_map) changed the TARGET and failed. This keeps the target and fixes the signal/data/capacity.

# GENERAL PRINCIPLE (00:40, hypothesis; the SAME recipe for every pair)
A map works when, on the receiver's FULL-ATTENTION layers, the mapped cache reproduces the receiver's ATTENTION BEHAVIOUR:
(1) RANKING: the right tokens score highest. This needs INFORMATION: a better conditional-mean predictor (more source context/capacity), trained JOINTLY with KL in stage 2, never bolted on post hoc (P14).
(2) TEMPERATURE / MASS vs the native sink/head rows: this needs a CALIBRATED DE-SHRINK fitted on GENERIC docs by matching the native attention mass, never a scale picked on evals (P15).
- Procedure for every pair: canonical s1+s2 → attention-slot capacity inside stage 2 → per-layer key calibration on generic docs. The pair-specific numbers come from the data.
- Evidence: (2) helps Gemma (×1.25/×1.5 significant; generic-calibrated R6 best on dev, n.s. on fresh); Qwen's s2 seems already calibrated (all rescaling never helps). (1) is untested until joint training.
- GLM: its selection keys are well mapped (ranking ✓), and DSA's hard top-k removes the mass leak (temperature ✓).
- Evaluation follows ~/kvwp/EVAL_PROTOCOL.md (fixed dev/confirm sets, the same 3 evals for both pairs).

# NOTE (23:10): the refinement panel (REFINED_PLAN.md §4) found several claims below to be weaker than stated: P6 cross-geometry; P11 isn't like-for-like (not length: docs are already 32k, and error is flat across length); recipe-v2 C is moot and B is a no-op for linear arms; P13 is in-domain only; the P2 knee comes from uniform blends; the P9 cross-pair contrast is dir vs dir_c; P10/P12 are post hoc; Gemma ×1.25 is best-of-3 on the screen items. Also: GLM's own map FAILS gsminf (.093 vs receiver .967), so 'GLM = selection precision' is a hypothesis, not a target. The operational target is each pair's own R2 ladder.

# THE GOAL (user, 23:00): A BETTER MAP, informed by GLM's success and Qwen's/Gemma's failure.
'Better' = higher eval scores vs the canonical map (same engine), with generic training, cheap to apply and the receiver unchanged. The GLM-vs-Qwen/Gemma contrast is the GUIDE to what to change, not the goal itself.
- GLM's well-mapped part is the SELECTION signal (DSA index keys .155, rope_k .175), even though content is bad (.73), plus DSA's hard top-k (no leaking attention to sinks/noise).
- Target for Qwen/Gemma: mapped full-attention keys that select the right tokens as reliably as GLM's, and attention that stays on the selected context instead of the sinks.
- R5/R6 aim at selection precision; the key gain aims at staying on the context (works for Gemma).
- MISSING: GLM measured in the same geometry-invariant terms (mapped vs native attention overlap / logit correlation / sink mass on its retrieval layers) + the DSA-dense ablation. DECIDED NOT TO RUN (23:05): it is not directly comparable (DSA sparse vs dense attention, MLA geometry, different evals/source strength) and would not change the next steps. The within-pair oracle ladder (R2 blends) is the better target. Optional cheap alternative: centered NRMSE for GLM from its stored fit stats (CPU), only if the user asks.

# Map lessons: principles, conclusions, designs (running notes)

Owner: the main session. Updated with every new conclusion. Each entry has its evidence, a confidence level, and what would make it wrong. Rule: think critically, but don't spend GPU time on baselines unless a result can't be read without one.
Related: ~/kvwp/fixmaps_designs.md (design table), ~/kvwp/fixmaps_steer.md (loop steering), reports/1029_improve_maps*.md, reports/1028_why_glm_map_works.md.

## CENTRAL QUESTION: why does GLM's map work but not the others fully?
Every principle and experiment should be tied back to this.

| | GLM (works) | Hy | Qwen3.8 | Gemma-31B |
|---|---|---|---|---|
| key-side NRMSE | rope_k .175, DSA index keys .155 | k .439 | k .499 | k_g .616 |
| content NRMSE | latent .726 (bad) | v .759 | v .450 | (k_g = v) .616 |
| decode attention | DSA: top-2048 tokens chosen by the index keys | dense | dense | dense |

(Source: reports/1028_why_glm_map_works.md.)

**Hypothesis H-GLM (2026-10-29 20:15):** GLM's content is mapped as badly as Hy's. What is well mapped is the SELECTION signal: the index keys and rope_k. On top of that, DSA turns selection into a hard top-k.
- In dense attention over ~30k positions, small logit errors on thousands of irrelevant positions add up to most of the softmax mass, which flattens retrieval.
- Top-2048 selection cuts that tail. Once the right tokens are in the set, poorly mapped content suffices.
- This is consistent with P2's knee: halving key error cuts the tail mass.
- Also contributing: GLM's weak source (it flatters map vs source) and identical MLA geometry (smallest expansion).

**Would be wrong if:**
- Qwen R3 already showed native k alone ≈ 0 (it needs k+v), so selection alone may not suffice for dense GQA receivers.
- Hard top-k on Qwen/Gemma mapped prefixes doesn't help.
- The GLM map decoded with dense attention (indexer bypassed) still beats its source.

**Tests:**
1. MIRROR (cheap, no training): decode the canonical map with hard top-k (k = 2048) attention over the mapped prefix, on the full-attention layers only (Qwen 16, Gemma 10). This is cheaper than dense at inference. USER DECISION (20:20): top-k is NOT an allowed fix; the receiver must run as normal (dense). DIAGNOSTIC ONLY.
   - If top-k helps: the failure is TAIL MASS (diffuse logit errors on irrelevant positions). The map fix is to lower mapped logits off-target: attention-pattern CE on the native top positions, centered key gain, error in query-relevant directions.
   - If it does not help: the error is AT the relevant positions (wrong content). The map fix is better reconstruction of those tokens: conv / context inputs, nonlinearity, slot-MSE.
2. GLM DSA ablation (dense attention, indexer bypassed). This needs GLM-5.3 re-downloaded (~750 GB, deleted for DeepSeek); held unless test 1 is ambiguous.

## SYNTHESIS (21:59): what "learn a better map" points to (RECIPE v2, hypothesis; each piece is being tested)

| Ingredient | What it is | Why | Inference cost |
|---|---|---|---|
| A | Capacity only on the attention slots: context inputs (conv taps / more depths) + a small MLP | the token-specific part isn't linearly predictable from same-token inputs (P5, P9) | ~+2–10% of the map |
| B | Train those slots on K/V reconstruction, emphasising the CENTERED part (or per-head whitening) | the R2 target; removes the sink hedge (P2, P12) | 0 |
| C | Long, eval-like training data (16–60k) for both stages | the 1.7x realised-error gap (P11) | 0 |
| D | Calibrated per-layer key gain (match the native context attention mass on held-out long prompts) | Gemma τ1.25 +.20 (P10, P12) | 0 |
| E | Keep KL for the rest of the cache | works there (P1) | — |

**Test order:**
- R5 = A + B + C at max generality (the nonlinear reconstruction ceiling).
- R6 = context inputs, if R5's NRMSE stalls.
- Then combine with D.

**Caveat:** apart from Gemma τ, every big gain so far is an oracle. If even the ceiling can't approach the R2 level, the information isn't usably in the source cache, and source choice (GLM-like geometry) becomes the lever.

## Principles (current best understanding)

### P1. Reasoning-eval failures come from a few full-attention ("retrieval") layers.
**Confidence:** HIGH for both (Gemma's engine confound resolved 20:15: canonical on HF = .133, so a map effect).

**Evidence:** at eval time, splicing the receiver's native K/V into just those layers recovers the eval.
- Qwen3.8: the 16 attention layers give gsminf .617 vs s1 .000 / s2 .167. Same engine.
- Gemma-31B: k_g on the 10 global layers gives docmath .450 vs .117. HF vs vLLM, so engine-confounded; the control is running.
- Rest of the cache: DeltaNet / sliding layers stay mapped; their splices did little.

**Would be wrong if:**
- the gains come from the oracle's receiver prefill leaking something besides K/V. Unlikely: only those slots are swapped.
- for Gemma, the HF control scores about .45 as well (engine, not map).

### P2. The cached slots themselves are the right target.
**Confidence:** HIGH for Qwen.

**Evidence (R2 dose-response):** mapped + e·(native − mapped) error scaling.
- Qwen at e=.5: gsminf .467 vs .167, +.30 [+.17, +.43], same engine. At e=.75 it ties.
- So there is a KNEE: k NRMSE needs to fall from ~.45 to ~.2–.33.
- Gemma, same engine (HF): canonical .133 → mix .5 .450, +.317 [+.200, +.433] (19 won / 0 lost); mix .75 .450, +.317 [+.200, +.450]. The knee lies below mix .5 (k_g relative error ~.83 → ~.43).

**Caveats:**
- The oracle shrinks the error uniformly in every direction. A learned map lowers it unevenly, so the "~.25–.3 NRMSE" target is approximate. It could be stricter if the remaining error concentrates in query-relevant directions.
- NRMSE is uncentered, so the shared mean direction inflates the denominator. A centered NRMSE would be a stricter metric; report both.

### P3. Next-token KL is a poor proxy and a weak training signal for retrieval.
**Confidence:** HIGH as a weak proxy. Corrected by the critic (00:35): KL moved against the eval in Qwen R1 and R4 only; in Qwen R2 it moved right but barely, and in Gemma R1 it was flat.

**Evidence:**
- Oracle splices fix the evals while KL barely moves.
- Qwen R2: KL fell 4–19% while gsminf nearly tripled.
- R1: held-out KL tracked canonical step for step, with or without new loss terms.

**Mechanism (theory):** the gradient into mapped key i is scaled by p_i (its attention probability). Keys the map has already broken (p_i ≈ 0) get almost no gradient, and most tokens don't need retrieval.

**Caveat:** this is KL on self-study continuations (~3.3k tokens). KL restricted to retrieval-dependent tokens on long contexts is untested.

### P4. Average attention-output error is the wrong objective.
**Confidence:** MEDIUM-HIGH.

**Evidence:** R1 attn_out cut its own target by 26% (Qwen) / 41% (Gemma) with no eval gain. Qwen was .067 vs .167, n.s., leaning worse. Same p_i-scaled gradient problem as P3.

**Caveat:** it was supervised on short self-study rows. It might behave differently on long-context rows, but the slot-target evidence (P2) makes it moot.

### P5. Per-token linear maps have plateaued at ~.44–.49 k NRMSE; more same-token inputs buy little.
**Confidence:** MEDIUM.

**Evidence:**
- All 8 source attention layers: k .448 (R2 improve).
- Source-h routing: k .440 (R5).
- Canonical: ~.47–.49.
- Ridge λ≈0 is already the best linear map from given inputs. Reweighting the output metric of an unconstrained linear map changes nothing.

**Caveat:** an all-depth per-token ceiling and context (conv) inputs have NOT been measured yet. That is the ceiling screen.

### P6. GLM works because its map sits on the good side of the knee.
**Confidence:** LOW-MEDIUM (downgraded 20:40). Uncentered NRMSE is NOT comparable across architectures: shared-mean components and anisotropy differ by geometry. GLM's .16 may partly reflect its MLA/rope geometry. A cross-pair test needs geometry-invariant metrics (logit correlation, top-k attention overlap vs native), which needs GLM-5.3 weights (deleted).

**Evidence:**
- GLM key-side NRMSE ~.16 vs .44–.62 for the failing pairs. GLM is the only map that beats its source.
- The P2 knee for Qwen sits at ~.2–.33.

**Caveat:** GLM's slots are MLA latents (different geometry), so NRMSE isn't strictly comparable. GLM's weak source also flatters it (reports/1028).

### P7. No norm or RoPE bug in the slot ↔ cache path.
**Confidence:** HIGH at code level (audit).

**Evidence:**
- Every norm, RoPE and cast is applied once. HF and vLLM paths are identical. Native and mapped rows get the same conversion.
- Targets are captured in the injection space.

**Open:**
- S1: the Gemma derived value amplifies non-equivariant errors by 1/|w|.
- S3: an unexplained 0.12–0.21 worst-case vLLM-vs-HF native-row error.
- The pod's vLLM source isn't byte-verified.

### P8. Inference cost budget: the attention slots are ~2% of the map (Qwen).
**Evidence:** k and v are 16 layers × [7168 → 1024], 0.24B of 10.4B params. Their input is narrow: 2 source attention layers + the tok block, while DeltaNet slots get 20480 inputs. Making them 5× richer adds ~10% to the cost of applying the map.


### P9. It is DIRECTION *and* the token-specific MAGNITUDE together. Neither alone works; sharpening a wrong direction hurts.
**REVISED 20:50 by the STEP-B evals.** Qwen gsminf (HF): norm_c .050 (worse than s2 .167); dir_c .183 (TIE) despite top-32 overlap .67 > e .5's .53; e .5 .467. Gemma docmath (HF): dir .400 vs HF canonical .133 (natg .45). Gemma's dir also restores V exactly (v = v_norm(k_g/w) is scale-free), so it is not a clean keys-only test.
- Reading: the right direction with the shrunk mapped magnitude points at the right positions, but too weakly (mass8 .042 vs e .5 .047 vs native .102). The right magnitude with the wrong direction amplifies the wrong positions. Halving the error fixes both partially, and that is enough.
- PROXY LESSON: top-k overlap ALONE failed as a proxy (dir_c). Candidates: TV/KL distance of the attention distribution to native (Gemma dir: 79% of the TV gap closed ↔ ~84% of the eval gap). Validate on Qwen.
- Fix implications: unchanged (better prediction of the centered component via inputs/capacity). Additionally, a variance gain may help ON TOP of a better direction, never alone.

(Original STEP-A text follows.)
**Confidence:** HIGH for the attention metrics (R3 STEP A, both pairs); eval confirmation is pending (R3 STEP B).

**Evidence** (eval-time swaps on the full-attention layers; attention at the question/continuation queries vs native):
- Gemma (20 items, 10 global layers). Top-32 overlap with native attention:
  - canonical .22;
  - native-norm swap .22 (+0% of the gap);
  - native-direction swap .56 (+69%), Pearson of logits .89;
  - natg .70.
  - Sharpening τ = 1.5 raises mass but LOWERS overlap (−5%): it concentrates on the wrong positions.
- Gemma k_g relative error: canonical .85 total, **.94 CENTERED**. The token-specific part of the key is almost entirely unpredicted; the map gets roughly the shared mean.
- Qwen (60 items, 16 attention layers):
  - top-32 overlap: s2 .32 → native-direction .77 (k only, Pearson .997) vs e = .5 .53. Native norm .32 (no change).
  - logit std ratio .77 (flatter), but restoring it (norm_c, τ) does not restore overlap.

**Conclusion:**
- Renorm, centered gain and τ are ruled out as fixes.
- The map must predict the token-specific DIRECTION of keys better. This needs new information (context / conv inputs, more source depth) or nonlinearity / capacity, trained on slot error.
- Overlap and logit-correlation metrics track the oracle ladder (e .75 < e .5 < natkv) and could be the proxy; check against the STEP-B evals.

**Central-question link:** GLM's index/rope keys fit at NRMSE ~.16, i.e. their direction is right. That fits "selection works when key direction is right".

**Caveat:** a "direction" swap with the native direction at the mapped norm still carries native information in every component of the direction. The split is between scale and everything else, so it doesn't say which directions matter.


### P10. [Gemma τ was SELECTED ON docmath EVALS: for a generic map, τ must be re-derived on generic held-out docs, e.g. by matching context attention mass, then confirmed on ALL evals] A free scalar key gain (×τ on the full-attention keys) may help, though the attention proxies say otherwise.
**Confidence:** LOW-MEDIUM (one arm, at the win bar, HF only).

**Evidence:**
- Gemma docmath (HF): k_g ×1.5 on the 10 global layers gives .233 vs HF canonical .133: +.100 [+.033, +.183], 6 won / 0 lost.
- The value is unchanged (v = v_norm(k_g/w) doesn't depend on scale). So this is pure key sharpening, deployable as one scalar folded into W (zero cost, receiver unchanged).

**Contradiction:** STEP A predicted it would be worse (top-32 overlap −5%, TV −33%). This is the second proxy miss; attention metrics at the question rows don't capture long-generation behaviour. ONLY EVALS DECIDE.

**Would be wrong if:**
- it doesn't replicate on vLLM (Gemma's engine) vs .117;
- a τ sweep (1.25 / 1.5 / 2.0) isn't monotone or coherent;
- it is a selection effect: best of 4 diagnostic arms, n = 60.

**Qwen:** a centered per-token size swap hurt (.050), but uniform τ is a different op. STEP A τ1.25 brought mass8 to native level. Evaluate τ on Qwen too.

**UPDATE 21:25 (R4):**
- Gemma ×1.5 REPLICATES on vLLM: .250 vs vLLM canonical .117 (~+.13; CI from the executor). Two independent decodes agree.
- Qwen ×1.25 is a significant LOSS: .033 vs .167, −.133 [−.233, −.033], 1 won / 9 lost.
- Interpretation (hypothesis): both canonical maps pull attention off the mapped context onto native head/sink rows. τ pushes mass back, which helps only up to native level.
  - Gemma ×1.5: head mass .212, native .148, still below → helps.
  - Qwen ×1.25: context mass .568 > native .495 → OVERSHOOTS onto wrongly ranked tokens (overlap .21) → hurts.
- So τ must be CALIBRATED (per layer: match mapped context mass to native on held-out long prompts, never on eval items), not guessed. Even calibrated, it can't fix the ranking: a partial, pair-specific fix.
- Central-question link: GLM's DSA top-k has no such mass problem (it reads a fixed number of selected tokens), which is again consistent with H-GLM.


### P11. The map generalises poorly to long, eval-like contexts: realised eval-time error ~1.7x the held-out figure.
**Confidence:** MEDIUM-HIGH (Qwen R3 STEP A, 60 eval prompts of 8-59k tokens).

**Evidence:**
- Realised k NRMSE in layers 31-55 on the eval prompts is ~.79, vs held-out stage-1 ~.45 on generic docs.
- Stage-2 rows average ~3.3k tokens; eval contexts are 8-59k.
- The canonical s2 map pulls attention OFF the mapped context: context mass .27 vs native .50, LOWER entropy (4.10 vs 4.92), and the wrong ranking within the context (top-32 overlap .21).

**Implications:**
- (a) Screen on long, eval-LIKE prompts (matched length/domain, NOT the 60 eval items, to avoid selection on eval).
- (b) New design: match the training length/domain to eval (long-context stage-2 rows). Inference cost is unchanged.
- (c) The R2 "halve the error" target is in realised eval-time terms (~.79 → ~.40).

**Central-question link:** DSA's top-k selection may make GLM robust to a map that degrades at long range.

**Caveat:** this is measured on the 60 eval prompts themselves, as a diagnostic (no selection made on it).

### P9 update (Qwen R3 verdict): JOINT. Full-vector k AND v precision is needed. Scale fixes move mass only, direction fixes ranking only, and neither alone wins.


### P12. Attention sinks: the canonical maps lose attention mass to the native sink rows (Gemma). This hedging may be what KL training rewards.
**Confidence:** MEDIUM (mechanism hypothesis; the τ results support it).

**Evidence:**
- Gemma canon: head/sink mass .284 vs native .148. τ1.25 → .317 vs .117 (+.200*), ties the source; τ1.5 .250; τ2.0 .017 (inverted U).
- Qwen: s2 context mass .27 vs native .50, yet every τ hurts (1.25 .033, 1.5 .000): τ1.25 overshoots the context mass (.568) onto wrongly ranked rows.

**Mechanism:**
- A mapped key that is uncertain is pulled toward the mean (regression to the mean). It then scores below the native sinks, so attention falls back on the sinks as a "no-op".
- For next-token KL this hedge is cheap: most tokens don't need retrieval. So training never pushes back, and the gradient into context keys is scaled by their (now small) p_i (P3).

**Why Gemma likes τ and Qwen doesn't:**
- Gemma's ranking inside the context is partly right, and its V is key-scale-free.
- Qwen's ranking is badly wrong (overlap .21) and its separate V is shrunk and misdirected, so more mass = more wrong content.

**Open:** stage-1 capture includes position 0 (BOS) rows in the moments; check their leverage.

**Central-question link:** DSA reads a fixed top-k set, so it cannot "hedge to the sinks" the same way. That is consistent with H-GLM.


### P13. [DIAGNOSTIC ONLY: in-domain data is not allowed for maps] Training DATA (long, in-domain) is the biggest single factor for attention-slot reconstruction. Nonlinearity adds a little; the deep layers stay hard.
**Confidence:** MEDIUM. Reconstruction only, no eval yet; Qwen only; in-domain gsminf (synthetic and templated, so it may be unusually easy).

**Evidence** (R5 Qwen, centered NRMSE on 8 held-out items):
- L3-31: canonical s2 .69-.90 → in-domain LINEAR refit .23-.66 → MLP mean .36 (~.20 at L3).
- L35-63: .88-.98 → .67-.79 → ~.65.

**Implications:**
- Matches P11: the canonical map's realised error is mostly a train/eval distribution gap.
- The MLP vs canonical comparison mixes two knobs. The in-domain linear refit eval is the isolating control.
- A deployable map must show gains with generic long data too.

**Central-question link:** GLM's map was trained on the same generic recipe. If GLM's source/receiver caches are closer in distribution (same family and geometry), a generic-data map transfers better, consistent with H-GLM / P6.


### P14. Bolting an MSE-improved attention slot onto stage 2 HURTS, even with lower slot error. Stage 2's gain is not in attention-slot reconstruction.
**Confidence:** MEDIUM-HIGH (Qwen R5 generic, HF, same engine).

**Evidence** (realised centered error on 6 eval prompts; L3-31 k_c / L35-63 k_c):
- s1 .000 at ~.70 / .93;
- s2 .167 at .80 / .93 (about the same as s1);
- rmlp16g (s2 + generic MLP residual on k/v, trained on MSE) .017 at .75 / .89, i.e. LOWER error than s2. rmlp16g − s2 = −.150 [−.250, −.067], 0 won / 9 lost.
- Gemma k_g MLP: .117 = canonical .117 (tie).

**Reading:**
- Stage 2's KL training changes something eval-relevant that slot NRMSE doesn't capture (contrast/scale in the attention slots, or the jointly trained rest of the map).
- An MSE-trained post-hoc replacement (shrunk toward the conditional mean) undoes it.
- Small NRMSE gains don't predict the eval; only large moves toward native (the R2 blends) do. This is proxy failure #N.

**Implication:**
- Improvements must be trained JOINTLY with stage 2 (KL, optionally + slot MSE), not overlaid afterwards.
- The R6 overlay design (tapped s1 slots on s2) has the same flaw.

**CONFIRMED (23:40):** s2 with its attention slots replaced by the generic LINEAR MSE refit scores .000 vs .167 (−.167 [−.267, −.083]); MLP − refit = +.017 [.000, +.050] (tie). Any MSE refit of the attention slots erases stage 2's KL gain; nonlinearity adds nothing.

**Central-question link:** GLM's map was also a joint stage-2 fit. Nothing new there, but it reinforces that the map's eval behaviour is set by the joint KL optimum, not by slot MSE.


### P15. Shrinkage hurts through TEMPERATURE / competition with native rows, not ranking. Fix = conditional-mean predictor (for ranking) + calibrated de-shrink (for temperature).
**Confidence:** MEDIUM (theory + consistent with all arms; Gemma R6 tests it).

**Theory:**
- Any low-MSE predictor shrinks: Cov(ŷ) = Σ_y − E[Cov(y|x)].
- Ranking of mapped positions under q·k is invariant to a uniform scale, and q·E[k|x] is the best score estimate under prediction noise. So the MSE estimate is RIGHT for ranking.
- Shrinkage hurts via softmax temperature and the competition with UNscaled native rows (sinks/head/question tokens): mass leaks off the mapped context.
- Full re-colouring (Σ_y^{1/2} Σ_ŷ^{-1/2}) restores spread but amplifies poorly predicted directions, which hurts ranking. Avoid it, or apply it only partially.

**Recipe:**
- Best conditional-mean predictor (MSE / MLP / taps, generic data) for direction.
- PLUS a de-shrink gain per layer/head on the CENTERED part (keep the mean), calibrated on GENERIC held-out docs to match native centered spread or logit spread.
- Or train jointly with KL (implicit calibration).

**Consistent with:**
- MLP alone: Gemma tie (direction ↑, temperature ↓); Qwen worse (and it broke s2's KL calibration).
- Uniform τ: Gemma + (ranking partly right), Qwen − (ranking wrong, and τ also scales the mean).
- s1 → s2: +.167 at the same NRMSE (KL calibrates).
- Blend: both improve.

**Gemma R6 RESULT (23:50, vLLM, 60 items): generic k_g MLP + per-layer de-shrink gain (calibrated on generic select docs to canonical×1.25's key RMS) = .417. vs canonical×1.25 (same scale, so direction only) +.100 [+.017, +.200] 7/1; vs the un-de-shrunk MLP .117 +.300 [+.167, +.433] 20/2; vs canonical .117 +.300. Receiver .450 (HF).** Caveats: the RMS target τ1.25 was best-of-3 on the same items; the screen is reused; disjoint replication + other evals are needed.
**Tests:** Gemma R6 (above) vs canonical×1.25; Qwen: MLP + calibrated centered per-head gain vs MLP and vs s2.


### P16. HeteroFold / Recolor history: FULL de-shrink (CCA with S → I, Cov(ŷ) = Σy) helps pure retrieval and hurts long reasoning / distillation. PARTIAL de-shrink was never tried.
**Source:** search agent 23:45. Introduced 49fb6071 (10-06), removed cf5881d2 (10-25); code at cf5881d2^:kvt/methods/recolor.py, ~/kvt_ref/kvt/moment_match.py.

**Results:**
- Needle 1.7B→4B: .975 vs ridge .842 (+.133*).
- Thinking-off MCQ 1.7B→8B: +.03 to +.18 over ridge, tie vs KVLingo.
- Thinking-on ZebraLogic (generic map): .01 collapse.
- As the KL-distillation init 7B→72B: QuALITY/CNLI .49/.35 vs ridge .68/.69. Moment penalties also hurt.
- Held-out NRMSE .455 vs ridge .390.

**Fit with P15:** full de-shrinking restores temperature (retrieval ↑) but inflates the poorly predicted directions to full variance (noise → ranking/reasoning ↓).

**Untried middle ground:**
- (a) the existing stage1.k_gain = "variance" (a per-(layer, head) K de-shrink from the moments; never evaluated);
- (b) partial Recolor S → S^α (α ~ .5), then stage 2.


### P17. The eval failure sits in the DEEP full-attention layers, for BOTH pairs (Qwen: all of it in L35-63; Gemma: most of it in globals 35-59).
**Confidence:** HIGH (oracle, HF, s2 base, 60 items).

**Evidence:**
- Native k+v on L35-63 ONLY = .633 vs s2 .167: +.467 [+.350, +.600], 28 won / 0 lost. That is ≥ the full 16-layer natkv .617 and ≥ the source .600.
- L3-31 only: .233, +.067 n.s.
- 16 slots (~1% of the map) carry the whole gap.

**Why per-token fixes failed:** the realised token-specific error in L35-63 stays at ~.89-.93 even with the generic MLP. Deep receiver keys encode the receiver's long-range computation, and the map gives them only a narrow same-token source band.

**Recipe implication:**
- Target the deep attention layers.
- Give them much richer source INFORMATION (deeper source layers, neighbour/earlier-token taps), not just capacity.
- Train with context-weighted KL on long generic rows inside stage 2.
- The cost is tiny (16 slots).

**Gemma CONFIRMED (02:10, vLLM, docmath 60):** native k_g on the deep globals 35-59 only = .383 vs .117, +.267 [+.150, +.383] 16/0; shallow 5-29 only = .183, +.067 [−.017, +.167]. P17 GENERALISES: both pairs fail at the deep full-attention layers. CAVEAT (agent): the map's error is ALSO largest there (Gemma relative k_g error deep .96-1.00 vs shallow .69-.75; Qwen deep ~.9 vs shallow ~.7-.8), so 'deep layers matter more' and 'the map is worst in deep layers' are confounded. Either way the target is the deep full-attention slots.

**Central question:** "can the map reproduce the receiver's deep retrieval keys?"


### P18. FIRST GENERAL GAIN (Gemma, 03:45): generic k_g MLP + native-RMS-matched per-layer gains (R6n, no constants) beats canonical AND the source on all 3 evals (confirm sets, vLLM).
- Confirm (60 each):
  - gsminf .267 vs canonical .033 (+.233 [+.133, +.350]*, 14/0);
  - docmath .367 vs .267 (+.100 [.000, +.217], 9/3);
  - longreason .783 vs .667 (+.117 [−.017, +.250], 13/6).
- Source E4B: .167 / .317 / .750, so R6n is above it on all three; canonical is below it on all three.
- Dev agrees: gsminf +.233*, docmath +.217*.
- R6n ≈ R6 (whose gains were anchored on the eval-picked 1.25): the principled native-RMS target is enough.
- Gains 1.07-1.34 (larger in mid/deep globals).
- Mechanism (P15): the MSE/MLP predictor improves direction; de-shrinking to the NATIVE key scale restores temperature / context mass vs the sinks.
- Caveats: one seed, n=60 per eval; R6n caps 35% at longreason 64k+ (where canonical loops 40%).
- Qwen analogue (04:25, HF): rmlp16g + native-RMS gains on k/v ties s2 (dev −.050 [−.183, +.083]; confirm +.067 [−.050, +.183]; pooled +.008). It repairs the MLP's own loss (+.100*) but adds nothing beyond s2. Reading: Qwen's bottleneck is INFORMATION in the deep attention layers (per-token MLP doesn't improve deep direction; s2 already calibrated). Gemma had both a direction gain and an under-scale to fix. The decisive Qwen test is J1 (context taps + joint s2).


### P19. Qwen's ENTIRE gsminf failure sits in 4 MIDDLE-DEEP attention layers (35, 39, 43, 47): 8 slots, ~0.5% of the map.
**Evidence** (gsminf confirm, HF, s2 base, oracle):
- native k+v on L35-47 only = .767 vs canonical .117, +.650 [+.500, +.783], 41 won / 2 lost. That beats the source .617; the receiver is .967. Dev: .800 (+.633*, 39/1), better than the full 35-63 band on dev (+.167*), equal on confirm; loops 25% → 2%.
- The last 4 (51-63) = .100; the last 2 (59, 63) = .083: no effect.

**Implications:**
- (1) The map target is tiny and well-defined, so it can afford heavy specialised machinery there (richer source info, a small model over source states, dedicated training) at negligible inference cost.
- (2) The stitching moonshot would need the receiver to compute layers ~35-47 (13 layers incl. DeltaNet, ~20% of a prefill) from a mapped h_35: bounded but not tiny.
- (3) Cross-pair: Gemma's deep globals (35-59) carry most of its gap. The general pattern is "a few middle-deep retrieval attention layers".

## Designs (details in fixmaps_designs.md)
Principle → mechanism → cost:
1. causal conv over source features (1–4 taps): local / previous-token context.
2. all-depth per-token source info: the source K/V projection is narrow.
3. MLP on the attention slots: post-RMSNorm keys are nonlinear.
4. content-dependent local mixing (tiny local attention): selective neighbours.
5. stage-2 slot-MSE objective: aligned with P2, avoids P3.
6. scale fix (renorm / centered gain): only if measured.
7. (NEW, P11) length/domain-matched training: stage-2 (and stage-1 select) rows at eval-like lengths (8-60k) and domains. It targets the 1.7x realised-error gap; inference cost unchanged.

**Ceiling screen first** (closed-form ridge, minutes each; metric = held-out attention-slot NRMSE):
1. all-depth per-token floor;
2. + conv taps 1/2/4/8;
3. then the MLP;
4. eval only at ≲ .3.

## Metric rules (user caution 20:40: 'each model arch has a different KV geometry, some more anisotropic')
- Uncentered NRMSE: within-pair screening only, calibrated against that pair's own oracle ladder (e.g. Qwen's knee = between the e .75 and e .5 maps). Always also report the CENTERED NRMSE.
- Across pairs: only receiver-attention metrics (Pearson of logits over positions, top-k overlap with native attention). These are invariant to the cache's coordinate system and are what retrieval uses.
- Evals decide regardless.

## Process lessons
- **USR1 stack dumps: target ONLY the kvt rank processes, never the torch.distributed.run launcher (03:35).** USR1 kills non-kvt Python; I killed the J1 s1-fit launcher this way and broke TP. Also set KVT_HELDOUT_DOCS=0 for experiment fits (the held-out pass is launch-bound) and measure held-out NRMSE with the separate script.
- **Disk budget for tapped stats (02:45):** the Qwen ctx124 stats are 359 GB fp64; the J1 save hit ENOSPC with 329 GB free. Check `df` before any tapped capture (stats + 2 maps ≈ 450 GB). Freed 514 GB by deleting dead capture caches (fixq/r5g/rmlp/cap, fixg/r5g/data); maps/overlays/results kept.
- **pkill -f self-match struck again (02:50):** a restart one-liner contained the pattern text. Restarts go through a script file on the pod.
- **HARD RULE (user, 22:40): the map is ALWAYS one GENERIC map for everything.** Never train or calibrate any part on eval-benchmark data. Length-matching to eval is OK; domain-matching never. P13's in-domain numbers are diagnostics only.
- **In-domain vs deployable (22:15).** Training on other items of the eval benchmark's split (R5) gives an in-domain ceiling; gains partly reflect domain adaptation. Deployable claims need generic/held-out training data. Full evals must exclude the training ids (lists saved with the artifacts).
- **ONLY EVALS DECIDE (user, 20:40).** Proxies (slot NRMSE, attention overlap, KL) only rank candidates for screening. A fix is real only if the 60-item eval beats canonical, same engine, by +.10 with CI lower bound > 0. Every proxy is itself validated against evals; one that disagrees is dropped (as KL was).
- **Engine confounds are easy to miss.** (The Gemma one turned out NOT to matter: HF .133 vs vLLM .117. The check was still worth its 45 min, because the result was otherwise unreadable.) Every comparison must be same-engine, or the result must be marked confounded. Gemma: all HF arms .45, all vLLM map arms ~.1, and this was nearly read as a map effect.
- **One shared kvt ledger on a pod:** `kvt stop --finalize` and ledger stop requests are keyed by step key. Use exact keys when tracks share a pod. Both R1 executors misattributed the main-session early-finalize to "the other track".
- **Early finalize** at the canonical best step plus a margin saves hours with no measurable loss: both R1 fits selected past the canonical best step.
- **HF Gemma-31B generation:** ~1.2–1.7 rows/min on one B300. A 60-item eval takes ~45 min.
- **Stage-1 held-out NRMSE pass is launch-bound** (blockers report). Cap it to a few docs instead of skipping it when NRMSE is the metric.

## Conclusion log (newest last)
- 2026-10-29 19:00: R1 (attn_out at stage 2): tie on both pairs. → P4.
- 19:40: R2 dose-response: knee at about 2x lower slot error. → P2, P6.
- 19:35: code norm audit: clean. → P7. Hypothesis: regression to the mean shrinks token-specific key spread (untested; R3 measures).
- 19:45: Gemma engine confound flagged; HF control launched (GPU 3).
- 20:05: designs and ceiling screen agreed with the user (cheap inference is a hard constraint).
- 20:15: the user puts the central question first: 'why does GLM work but not the others'. → H-GLM (well-mapped selection signal + DSA hard top-k). The mirror test is queued.
- 20:20: the user ruled out receiver-side top-k as a fix (the receiver must run as normal). It stays a diagnostic: tail-mass vs wrong-content.
- 20:15: Gemma HF control = .133 (vs vLLM .117), so no engine effect. Halving the k_g error recovers .45 on both pairs' evidence → P1/P2 HIGH for Gemma. S3 (vLLM-vs-HF row error) is not decision-relevant for now.
- 20:30: ENGINE RULE (user): one engine per pair, its fast path. Qwen: HF fast path. Gemma: vLLM (oracle prefixes built on HF, decoded on vLLM). The Gemma HF rows form a self-consistent HF set: compare them only HF vs HF.
- 20:35: R3 STEP A on both pairs: DIRECTION decides attention overlap; norm/τ do not (τ sharpens the wrong positions). Gemma centered k_g error .94. → P9. Renorm/gain is ruled out; next is the ceiling screen (context/conv, all-depth) and capacity on the attention slots.
- 20:40: the user's reminder: only evals tell us whether something actually works. Proxies are for screening only; P9's overlap result needs the STEP-B evals.
- 20:40: R3 STEP B (Qwen): the norm_c swap gives gsminf .050 vs s2 .167. Restoring the token-specific SIZE hurts; the eval agrees with P9 and with the overlap ranking (first proxy validation). The second arm scored .217 (identity to be confirmed from the executor).
- 20:40: the user cautioned about NRMSE geometry. → Metric rules section added; P6 downgraded.
- 20:50: STEP-B evals: Qwen norm_c .050, dir_c .183 (tie), e .75 .217; Gemma dir .400 (HF). P9 revised to direction AND magnitude together. Overlap-alone proxy FAILED; TV/KL to native is the next proxy candidate.
- 21:00: Gemma HF: x1.5 key gain → .233, +.100 [+.033, +.183] (6/0), meeting the win bar; dir swap → .400 (+.267). The proxies had predicted x1.5 worse (proxy miss #2). → P10 (a cheap fix candidate). It needs vLLM confirmation, a τ sweep and a Qwen test.
- 21:00: Gemma R3 verdict: norm audit clean (key size ratio .91, centered cosine .60). S1 is ruled out: each global k_norm weight is a constant .060-.065. Proxy: mass on native top-8 ranked the Gemma arms like docmath, but on Qwen it MISRANKS norm_c (highest mass .055, worst eval .050). No attention proxy has worked on both pairs yet, so they stay screening-only. Gemma R4 = τ ∈ {1.25, 1.5, 2.0} on vLLM vs .117.
- 21:05: Qwen R3 verdict: JOINT (norm_c .050, dir_c .183, both ties). Realised eval-time k error ~.79 vs held-out .45 (P11). s2 pulls attention off the context. Design 7 added (length/domain-matched training). Both tracks are now on R4 τ sweeps.
- 21:25: R4 τ: Gemma ×1.5 on vLLM .250 vs .117 (replicates HF +.10). Qwen ×1.25 .033, −.133 [−.233, −.033]* (a loss). τ is pair-specific; calibrate it by matching context mass to native. The main lever is still k/v precision.
- 21:40: Qwen R4: τ1.25 .033 (−.133*), τ1.5 .000 (−.167*; 98% copy loops). A dose-response LOSS, so scale fixes are CLOSED for Qwen (norm_c, τ1.25, τ1.5). KL moved the wrong way a 3rd time (τ1.25 lowered 64-token KL). Why Gemma differs: its v = v_norm(k_g/w) is key-scale-free, so τ sharpens selection only; Qwen's separate, shrunk, misdirected V gets read more. H-GLM link: top-k/sharpening only helps when the selection keys are right (GLM index keys .155). Qwen R5 = stage-2 slot-MSE on the 16 attention layers.
- 21:45: Gemma R4 (vLLM): τ2.0 → .017 (collapse). The curve peaks: 1.0 .117, 1.5 .250, 2.0 .017; 1.25 pending. Consistent with the overshoot hypothesis (Qwen's peak is at ≤1.0). τ is a fragile, pair-specific partial fix; if used, calibrate it on context mass. The user then asked for the NONLINEAR RECONSTRUCTION CEILING (attention-slot MLP trained on pure K/V MSE on long eval-like docs → eval): R5 for both pairs.
- 21:58: Gemma R4: ROBUST WIN τ1.25 .317 vs .117 (+.200 [+.100, +.317], 13/1), ties the source; τ1.5 +.133*; τ2.0 −.100*. A free deployable fix for Gemma. → P12 (sink-hedging hypothesis). Switched both tracks to R5 = nonlinear reconstruction ceiling (Qwen's linear slot-MSE run stopped; code 2457b78b kept).
- 22:05: user-agreed 2x2 factorial {linear, MLP} x {per-token, +conv}. R5 = MLP/per-token (running), R6 = linear/+conv (closed-form screen → eval best), R7 = both only if each helps partly. Prior: conv (same-token input changes bought only .47 → .44; prev-token features were a historic win).
- 22:15: the R5 captures use same-benchmark eval-split items (eval items, docs and prefixes excluded). R5 is labelled an IN-DOMAIN ceiling; deployable versions must use generic/held-out data.
- 22:25: R5 Qwen recon: in-domain LINEAR refit already cuts centered NRMSE massively (L3k .69 → .24); the MLP adds a little (→ .20); L35-63 stay hard (~.65). → P13: data is the biggest factor. The in-domain linear eval is needed as the control.
- 22:35: Qwen R5 per-layer recon (centered NRMSE): the MLP beats the in-domain linear refit by only ~.02-.08 everywhere; linear-in-domain beats s2 by ~3x in L3-11 but only ~.2 in L35-63 (MLP ~.64-.79 there vs the R2 'halved' level ~.45). Per-token info (linear or nonlinear) seems exhausted in the deep layers, so context (conv) targets them. The MLP is under-trained (best = last step); the executor is retraining at lr 1e-3. The MLP is ~1.6B params (+15% of the map). Eval pending (~23:15-23:30).
- 22:40: the user ruled out in-domain training entirely (the map must be generic). The R5 in-domain runs were killed and not evaluated. R5 is redone on generic long docs (longdoc-units-v1 / generic pools, 8-60k). Open question now: does LENGTH matching on generic data give part of P13's gain?
- 23:10: refinement panel → REFINED_PLAN.md: the generic linear refit is the shared anchor; Qwen band oracle (L3-31) arm; Gemma ×1.25 disjoint replication; transfer table; Holm and power rules (n=60 detects only ~.15-.19); weaker claims flagged (see the note at the top).
- 22:55: R5 GENERIC Qwen recon (32 select docs, centered NRMSE): s2 .52-.79 → generic linear refit −.02-.10 → generic MLP another −.02-.08. MLP vs s2: ~10-17% shallow, ~5-9% deep. The R2 knee needs ~50%, so a TIE is predicted (eval pending). MLP vs refit passes the panel's ≥10% rule only in L3-11. The in-domain gains (P13) do NOT carry over to generic data (templated gsminf was easy). Per-token capacity looks exhausted under the generic rule, so R6 context and the Q2 band oracle are the informative next steps.
- 23:15: user: no arbitrary threshold gates. Evaluate every arm that improves reconstruction even a bit, and report it with CIs; the user decides. The generic MLP helped a bit on reconstruction, so evaluate it.
- 23:15: conv taps code pushed (fixmaps-conv b56042f5, CPU-tested only); inference adds ~3.4% of Qwen map MACs at 3 taps. R6 design: s2 + attention slots from the tapped s1 fit vs s2 + the untapped s1 fit (one knob = context); not standalone s1 maps (Qwen s1 = .000 floor).
- 23:25: R5 GENERIC evals: Qwen rmlp16g .017 vs s2 .167 (−.150 [−.250, −.067]); Gemma k_g MLP .117 (tie). The rmlp has LOWER realised slot error than s2 on eval prompts, so → P14 (post-hoc MSE slot replacement breaks stage 2's KL-tuned optimum). Proposed R6: joint training (MLP/taps inside stage 2) instead of overlays; awaiting the user.
- 23:30: reconciliation: the blend removes error WITHOUT shrinking (moves toward the true vector); MSE fits remove error BY shrinking toward the conditional mean (flattening contrast); KL partly de-shrinks (s1/s2 same NRMSE, .000 vs .167). NRMSE can't tell these apart. The test is the centered-spread ratio s1 < s2 > rmlp (queued).
- 23:35: Gemma R5 generic (vLLM): k_g MLP overlay .117 vs .117 (tie). Recon −24% (.785 → .593; it transfers to DocMath prompts .83 → .65), direction improves (centered cos .57 → .71), but the MSE fit SHRINKS keys (RMS ratio .945 → .801, centered .893 → .764). Direction gain and contrast loss cancel. This independently supports the shrinkage reconciliation. Gemma R6 (running) = de-shrink: a per-layer gain set on generic select docs to match canonical×1.25 key RMS, compared vs canonical×1.25 (.317), so the one knob is key direction.
- 23:40: user: 'MSE optimizes via shrinkage; want something that doesn't shrink'. → P15: MSE is right for ranking; shrinkage hurts temperature/mass vs native rows; the fix is a predictor + calibrated centered de-shrink (generic data), or joint KL. Full re-colouring hurts ranking.
- 23:45: HeteroFold found = Recolor (full CCA de-shrink). It won needle retrieval and lost on thinking/distillation; partial de-shrink was never tried. → P16. Next: k_gain-variance gains on s2 (free), then partial Recolor S^α on the attention slots + stage 2.
- 23:40: Qwen R5 control: generic linear refit .000 (−.167* vs s2); MLP vs refit +.017 n.s. P14 is confirmed: MSE refitting the attention slots erases s2's KL calibration, and nonlinearity adds nothing. Next for Qwen: de-shrink s2 (k_gain variance gains, free), then partial Recolor + stage 2.
- 23:50: FIRST REAL MAP GAIN: Gemma generic k_g MLP + calibrated per-layer de-shrink = docmath .417 vs canonical .117 (+.300*) and vs canonical×1.25 .317 (+.100 [+.017, +.200]). This confirms P15 (direction from the MSE predictor + a calibrated de-shrink). Next: a disjoint-items replication + another eval for Gemma; the same recipe for Qwen (MLP + calibrated centered gain vs s2).
- 00:25: Gemma R6 REPLICATION (vLLM, exact map, no re-tuning): fresh docmath (60 disjoint) R6 .383 vs canonical .267, +.117 [+.000, +.250] 11/4 (n.s. by a hair); longreason .767 vs .750, +.017 [−.083, +.117] (tie, loops at 64k+ 25% vs 15%). Pooled 120 docmath +.208 [+.125, +.292] (descriptive; half reused). The screen inflated the gain (canonical unusually low there). Reading: a real but modest docmath gain, neutral on longreason. Missing: the ×1.25 control on fresh items (running) to split scale vs direction.
- 00:30: Qwen R6: s2 + a generic-calibrated per-head centered key de-shrink (kcg16) = .050 vs .167, −.117 [−.233, .000], 3/10. Every post-hoc change to Qwen s2's attention slots hurts (τ, MSE refit, MLP, de-shrink). Reading: Qwen s2 sits at a KL-calibrated optimum and its RANKING is wrong, so post-hoc scale or MSE moves only hurt. Qwen needs better INFORMATION learned INSIDE stage 2 (joint KL with taps/MLP). Gemma differs: under-attended context + partly right ranking, so de-shrink helps (+.117 fresh docmath). Proposed next: stage-2 trainer support for tapped/MLP maps → joint training vs s2; awaiting the user.
- 00:35: the loop finished; report reports/1029_fix_maps.md on origin/fixmaps d5f34a3c (critic-corrected). Critic corrections adopted:
  - KL moved against the eval twice, not three times;
  - Qwen post-hoc changes 'never help' (τ arms significant losses; norm_c/kcg16 ties) rather than 'all hurt';
  - Gemma ×1.25 was selected on the screen items, so R4/R6 absolute scores inherit that; R6's fresh-item gain is not significant (+.117 [+.000, +.250]);
  - e .5 (s2 base) vs natkv .617 (s1 base) crosses stages;
  - natkv/natg rows were decoded on an H200;
  - the cap metric is fixed;
  - GPU total ~19-20 h.
- 00:50: Gemma R8 (fresh docmath, vLLM): canonical .267 < ×1.25 .333 < R6 .383. Scale step +.067 [−.033, +.167] 7/3; direction step +.050 [−.033, +.133] 5/2; R6 − canonical +.117 [+.000, +.250]. Longreason all tied (.750/.750/.767). Holistic: the ordering replicates on selection-free items, each step is n.s. alone, effects are ~half the screen values (screen canonical was unusually low), and the gain is docmath-specific so far. Next: the protocol grid (gsminf dev+confirm, all 3 arms) on GPUs 2-3.
- 00:55: user: ×1.25 is arbitrary, a DIAGNOSTIC only. R6 inherits it (gains target 1.25×canonical RMS ≈ 1.18× native RMS). Robust version R6n: per-layer gain = RMS(native)/RMS(MLP overlay) on generic select docs (no constant; expected mean ~1.25 since the overlay sits at .80 of native). Behavioural alternative: match the native context attention mass on generic docs. R6n added to the Gemma protocol grid.
- 01:00: Qwen band oracle (HF, s2 base): native k+v on L3-31 ONLY = .233 vs s2 .167, +.067 [−.083, +.217] 12/8. Perfect shallow slots buy little, so the eval-relevant error is in the DEEP attention layers (L35-63), exactly where per-token capacity barely helps (generic MLP .64-.79). This explains R5 (the MLP helped shallow layers). Deep-band arm running. Implication: aim capacity and context-weighted/long-context training at the deep attention layers; context taps/long rows over per-token capacity.
- 01:10: Qwen deep-band oracle: native k+v on L35-63 ONLY = .633 (+.467 [+.350, +.600], 28/0). → P17: the entire failure is in 8 deep attention layers. The principled plan is now aimed at the deep slots: richer source info + taps + context-weighted KL on long generic rows.
- 01:15: band-oracle details: deep L35-63 .633, B − e.5 +.167*, B vs source +.033 n.s., all finished rows correct; shallow-only finishes FAST but WRONG (9/23 wrong, 16k+ buckets): correct shallow + wrong deep = confident wrong retrieval. Launched the Gemma deep-vs-shallow global band oracle (GPUs 0-1, vLLM decode) to test whether P17 generalises.
- 02:05: user: "the big model has knowledge in its deep layers the source doesn't have, so how?" Reasoning:
  - deep keys are a function of the text (k = k_norm(W_k h_L(x_≤t))), so the information isn't absent; the source's cache is a weaker, differently encoded summary, and the map sees only a thin slice of it;
  - the keys need only ROUTING info ("what this token is about"), since the receiver's own queries bring its knowledge (the e .5 blend shows half-accurate keys suffice).
  Path:
  - (1) feed the deep slots the source's DEEPEST hidden states + context (taps running);
  - (2) map to the receiver's hidden state h_L at the deep attention layers and apply the receiver's OWN W_k/k_norm/W_v (consistent k/v, exact norm, cheap, the same for every pair);
  - (3) context-weighted KL on long generic rows;
  - (4) if the information ceiling is too low: a closer/bigger source (the GLM story) or partial receiver compute on the deep layers (the user's trade-off).
  Diagnostic: an info-ceiling fit (deep source states + context, nonlinear) vs the R2 e .5 level on generic docs.
- 02:10: Gemma band oracle: deep globals .383 (+.267*, 16/0), shallow .183 (+.067 n.s.). P17 holds for both pairs, so the recipe can be identical: richer info + capacity + context-weighted KL on the deep full-attention slots (Qwen 8 layers, Gemma 5).
- 02:25: MOONSHOT (user): model stitching / partial receiver compute.
  - Map the cache below a cut L + the receiver's hidden state h_L at the cut; the receiver runs its own layers L..end over the context (exact deep K/V given h_L), then decodes normally.
  - Extra cost = (depth−L)/depth of a receiver prefill (last 4/64 ≈ 6%); the user wants only a TINY fraction.
  - Motivation: P17 (the failure is in the deep full-attention layers; their keys need the receiver's own long-range computation).
  - Gate: a FINER band oracle (native K/V in the last 2 / 4 / 6 attention layers; Qwen L59-63 / L51-63 / L43-63, Gemma the last 1-3 globals) sets the cut, and also tells the main path where to concentrate.
  - Hybrid caveat: running from L means all layers from L incl. DeltaNet, so the cut must be late.
  - Prototype if the cut is late: a linear source→h_L map (generic) + a partial receiver forward (HF) → eval.
  - Queued after J1.
- 03:45: Gemma protocol grid done → P18: R6n (generic MLP + native-RMS gains) beats canonical and source on all 3 evals (confirm); gsminf significant, docmath/longreason borderline. Launched the Qwen R6n analogue (GPUs 2-3).
- 04:25: Qwen R6n analogue ties s2 (pooled +.008). The recipe is pair-dependent in effect: it helps where the MLP improves direction and canonical is under-scaled (Gemma), and is neutral where per-token info is exhausted (Qwen deep layers). J1 stage 2 KL .121 vs canonical .134 at step 30 (KL is not decisive).
- 06:05: Qwen J1 (taps ctx124 + joint s2, generic): gsminf dev .033 vs s2 .167 (−.133 [−.233, −.033]*, 1/9); confirm .117 vs .117 (tie, 4/4). Held-out KL was 8% LOWER (.0748 vs .0811), so the KL proxy fails again. For Qwen nothing beats s2 (refit, MLP, gains, de-shrink, taps-joint). Reading: the deep attention layers need information that per-token AND local-context source features don't carry. Remaining levers change what is computed: stitching (the receiver computes its last layers), long-context / context-weighted KL, or a closer source. Next diagnostic: the finer band oracle (last 2/4 attention layers) to price the moonshot.
- 06:50: Qwen J1 multi-eval (confirm, HF): gsminf .117 vs .117 (tie), docmath .483 vs .517 (−.033 n.s.), longreason .783 vs .783 (tie); dev gsminf −.133*. Taps + joint s2 = NO effect on Qwen on any eval; slot error essentially unchanged (taps added no usable info). Qwen canonical already ≈ source on docmath (.517 vs .509) and below it on longreason (.783 vs .867); the collapse is gsminf (.117 vs .617). Protocol note: per-pair item walks differ slightly (5 docmath confirm ids beyond Qwen's position 50; canonical decoded for them). Saved to /workspace/experiments/fixmaps_20261030/qwen/.
- 07:05: Gemma J1g (taps ctx124 on k_g + joint s2, vLLM confirm): gsminf .050 vs canonical .033 (+.017 n.s.), docmath .217 vs .267 (−.050 n.s.), longreason .483 vs .667 (−.183 [−.300, −.067]*); all far below R6n (−.15 to −.30*). Confounded: joint s2 was unstable (best KL at step 30, then drift; the map is the step-30 checkpoint). But s1 taps add ~nothing (deep k_g NRMSE .662 vs .664; Qwen .515 vs .522). CONCLUSION: local context taps carry no usable information for the deep attention slots in either pair, so the taps line is closed. The best generic recipe remains R6n (Gemma).
- 07:25: Qwen finer band oracle (gsminf confirm, HF, s2 base): native k+v on the LAST 4 attention layers (51-63) only = .100 vs .117 (−.017 n.s.). The deep-band gain must sit in L35-47 (arm running). The stitching moonshot is NOT cheap for Qwen: the receiver would need to compute from ~L35/64 (~45-50% of a prefill). The retrieval-critical keys are in the MIDDLE-DEEP attention layers.
- 07:35: Gemma J1g final: dev sets agree (J1g ≤ canonical, −.15 to −.25* vs R6n). Artifacts saved to /workspace/experiments/fixmaps_20261030/gemma/. (The base Gemma stats 6a6a4d28 were deleted by the main session at 05:35 for disk space.) Launched Gemma R6n on zebralogic_r confirm (the 4th reason4 eval) on GPUs 2-3.
- 07:55: Gemma R6n zebralogic_r confirm +.138* (above the source, ≈ receiver). R6n is now positive on all 4 reason4 evals. Launched R6n vs canonical on screen9 non-reasoning long-context evals (GPUs 2-3) to check 'works for everything'.
- 08:15: Qwen finer band: the last 2 (59, 63) = .083 vs .117 (n.s.); the last 4 = .100 (n.s.). The tail layers don't matter; L35-47 is running.
- 08:30: Qwen band L35-47 only = .767 (+.650*, 41/2), above the source. → P19: the failure is localised to 4 middle-deep attention layers.
- 08:40: Gemma R6n generalises to non-reasoning retrieval evals: RULER +.199*, MRCR +.087*. Positive on 6/6 evals (4 significant).
- 08:50: LoCoMo +.152* (ties the source). Gemma R6n is positive on 7/7 evals (5 significant). Saving the R6n overlay + gains + Qwen MLP checkpoints to /workspace/experiments/fixmaps_20261030/maps/. QuALITY + LongBench v2 queued on GPUs 2-3.

### 09:12 Gemma fine band oracle (docmath screen20 n=60, vLLM, canonical base)
- native k_g into globals 35+41 ONLY: .400 vs canon .117 (+.283 [+.167,+.400], won 17 / lost 0).
  All deep globals 35-59 gave .383 -> the first two deep globals carry the whole gap.
- Mirrors Qwen (L35-47 = 4 attention layers carry it; L51-63 ~nothing). P17 sharpened: in BOTH pairs the
  failure is concentrated in the FIRST ~2-4 full-attention layers of the receiver's middle-deep stack.
  Arm B (47+53+59 only) pending.

### 09:30 Gemma R6n on QuALITY + LongBench v2 (screen n=100, vLLM, think off)
- QuALITY: R6n .810 vs canon .640, +.170 [+.030,+.310]* (article-clustered), won/lost 23/6. Ties source .810;
  receiver .910. R6n now 8/9 evals above canonical, 6 significant.
- LongBench v2: R6n .450 vs canon .430, +.020 [-.090,+.127], won/lost 15/13: a tie. Both are above source .340.
- NEW FAILURE MODE: R6n turns into token garbage on 8 items, 7 of them at 95-123k contexts (canonical 0). Excluding
  them, .489 vs .457. Read critically: the de-shrink gains were calibrated on <=32k generic docs; at 100k+ either
  the gains over-sharpen (more keys compete) or the MLP extrapolates badly. Robustifying R6n = calibrate on long
  generic docs, or make the gain length-aware (e.g. match native RMS per length bucket). Ablation (MLP-only vs
  gains-only on >=64k items) is running on GPUs 2-3 until 10:30.

### 09:33 Gemma fine band, arm B (docmath dev n=60, vLLM)
- native k_g in globals 47+53+59 ONLY: .300 vs canon .117 (+.183 [+.083,+.283]*, won 11 / lost 0).
  A (35+41) .400 vs B .300: +.100 [-.017,+.217], n.s. Deep band 35-59 .383 = A. natg on all globals (HF) .450.
- Not additive: +.283 and +.183 vs union +.267. Unlike Qwen's inert last layers, Gemma's last globals help on their own.
  The layers with SMALLER key error (35/41, rel err .90) gave the larger gain -> it is about which layers, not just
  how large the error is.
- Practical reading for both pairs: map quality on the first deep full-attention layers (Qwen L35-47, Gemma globals
  35/41) is the lever; spend map capacity / calibration there first.

### 10:00 R6n long-context ablation (LongBench v2, n=100; >=64k stratum n=43; vLLM)
- garbage rows: R6n 8, overlay-only 4, gains-only 1, canonical 0. Accuracy: canon .430, R6n .450, overlay-only .380,
  gains-only .460. All contrasts n.s. (e.g. gains-only − canonical +.030 [−.063,+.114]; R6n − overlay-only +.070 n.s.).
- Reading: the per-token MLP (trained on <=32k generic docs) extrapolates badly on 64-122k contexts and is the main
  source of the garbage; the de-shrink gains amplify it (4 -> 8). The gains alone are benign at long context.
  Combined with the reason4 results (the MLP adds to the gains there: R6 .383 vs x1.25 .317-.333 on docmath), the fix
  is to train/calibrate the overlay on LONG generic docs (64-128k, length-matched), not to drop it.
- Caveats: crude heuristic, small counts, one seed. All GPU work for the night is done (09:59).
