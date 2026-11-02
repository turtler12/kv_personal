# How to make a better generic map: conclusions from the 2026-10-29/30 overnight run

The goal (user): a better map than canonical, informed by why GLM works and Qwen/Gemma don't. The map must be generic
(trained only on the canonical generic data), cheap to apply, and leave the receiver running as normal. Only evals decide.
- Pairs: Qwen3.5-4B → Qwen3.8-27B (HF fast path) and Gemma-4-E4B → Gemma-4-31B (vLLM). One engine per pair.
- Protocol: ~/kvwp/EVAL_PROTOCOL.md (fixed dev/confirm item sets, canonical decoded once, nothing chosen on eval items).
- CIs: paired 95% bootstrap (10k resamples); * = CI excludes 0. Diagnostics (oracle splices) are labelled as such.
- Running notes with all evidence: ~/kvwp/MAP_LESSONS.md. Per-run write-ups are in the same directory.

## 1. The one-paragraph answer
In both pairs, the eval failure sits in a FEW MIDDLE-DEEP FULL-ATTENTION LAYERS of the receiver: Qwen L35-47 (4 layers,
8 slots, ~0.5% of the map) and Gemma globals 35+41. Splicing native K/V into just those layers recovers the whole gap, and
lifts both pairs above their source. The canonical map fails there in two separable ways:
- (a) RANKING / direction: the key directions are wrong, an information problem;
- (b) TEMPERATURE: MSE-trained keys are shrunk toward the conditional mean, which flattens attention and leaks mass to the
  native sink rows.

Gemma's map can be fixed on both counts generically. The recipe is R6n: a small per-token MLP on the global-layer keys,
plus per-layer gains that match the native key RMS on generic docs (no tuned constants). It beats canonical on 8 of 9
evals (6 significant) and ties the 9th.

Qwen's map cannot be fixed this way. Its deep keys need information that neither per-token features (linear or MLP) nor
local context taps of the source carry, and its stage 2 is already calibrated. Every generic fix tried ties canonical.

GLM's lesson, restated: its map works where the SELECTION signal (keys of the retrieval layers) is well mapped. The
general rule is "get the retrieval-layer keys right in direction AND scale"; the rest of the cache tolerates error.

## 2. What works: Gemma R6n (generic, cheap, receiver unchanged)
- **Recipe:**
  - canonical map (sup1k_tad_nu4_p128_tok);
  - a per-token k_g MLP overlay on the 10 global layers, trained on the canonical generic pool;
  - per-layer gain = RMS(native k_g) / RMS(overlay k_g), measured on generic select docs (gains 1.07-1.34).
- **Cost:** an MLP on 10 layers' keys plus a scalar per layer.
- **Artifacts:** /workspace/experiments/fixmaps_20261030/maps/gemma_r6n/ (kgmlp_generic.safetensors, gains_native.json).
  Code is on branch fixmaps-gemma.

| eval (set, n) | canonical | R6n | R6n − canonical | E4B source | 31B receiver |
|---|---|---|---|---|---|
| gsminf (confirm, 60) | .033 | .267 | +.233 [+.133,+.350]* | .167 | |
| docmath (confirm, 60) | .267 | .367 | +.100 [.000,+.217] | .317 | |
| longreason (confirm, 60) | .667 | .783 | +.117 [−.017,+.250] | .750 | |
| zebralogic_r (confirm, 80) | .812 | .950 | +.138 [+.050,+.225]* (13/2) | .838 | .975 |
| RULER (screen, 100) | .640 | .840 | +.199* (30/2) | .907 | .960 |
| MRCR (screen, 100) | .061 | .147 | +.087* (71/25) | .283 | .760 |
| LoCoMo (screen, 100) | .336 | .487 | +.152* (47/18) | .476 | .651 |
| QuALITY (screen, 100) | .640 | .810 | +.170 [+.030,+.310]* (23/6) | .810 | .910 |
| LongBench v2 (screen, 100) | .430 | .450 | +.020 [−.090,+.127] (15/13) | .340 | .570 |

- **Dev sets agree:** gsminf +.233*, docmath +.217*.
- **Versus the source:** canonical is below the source on gsminf, docmath and longreason, and ties it on zebralogic. R6n is above or tied with the source on
  gsminf, docmath, longreason, zebralogic, LoCoMo, QuALITY and LongBench v2, and below it on RULER and MRCR.
- **Mechanism, two parts:**
  - The MLP improves key direction.
  - De-shrinking to the native scale restores attention temperature and context mass against the sinks.
  - Neither part alone is the recipe. The x1.25 constant (a diagnostic only) recovered part of the gain; R6n reaches it
    with no constant.
- **Known weakness, very long contexts:** on LongBench v2, R6n degenerates into token garbage on 8 of 100 items, 7 of them
  at 95-123k tokens (canonical: 0). Its gains were calibrated on docs of ≤32k.
  - Ablation (§6): mainly the MLP, amplified by the gains.
  - Robustifying: calibrate the gains on long generic docs, or make them length-aware.
- **Caveats:** one seed; n = 60-100 per eval; docmath and longreason are borderline on confirm.

## 3. What does not work (generic), in both pairs or in Qwen
| attempt | Qwen | Gemma | reading |
|---|---|---|---|
| post-hoc MSE refit of attention slots (linear) | .000 vs .117 | worse | erases stage 2 (P14) |
| per-token MLP alone | .017 | part of R6n | needs a de-shrink |
| R6n analogue (MLP + native-RMS gains on k/v) | ties (pooled +.008) | WIN (above) | Qwen: direction not improved in deep layers; already calibrated |
| context taps (causal conv) + joint stage 2 (J1) | ties on 3 evals; dev gsminf −.133* | worse (unstable s2) | taps add ~no stage-1 info (NRMSE .515 vs .522; .662 vs .664) |
| attention-output / attention-KL losses | no gain | no gain | gradient scaled by p_i, so broken keys get no signal (P3/P4) |
| a fixed key gain (x1.25) | never helps | helps (diagnostic only) | arbitrary, selected on evals; replaced by native-RMS |

- KL is a poor proxy: J1 had 8% lower held-out KL and no eval gain; R2 tripled the eval with KL down only 4-19%.
- Uncentered NRMSE isn't comparable across architectures.

## 4. Where the failure is: band oracles (diagnostic; native K/V spliced into named layers only)
| pair / eval | spliced layers | score | vs canonical |
|---|---|---|---|
| Qwen gsminf confirm (HF) | L35, 39, 43, 47 | .767 | +.650 [+.500,+.783]* (41/2); source .617, receiver .967 |
| | L35-63 | .767 (dev .633) | +.467* |
| | L51-63 / L59-63 | .100 / .083 | n.s. |
| | L3-31 (shallow) | .233 | +.067 n.s. |
| Gemma docmath dev (vLLM) | globals 35+41 | .400 | +.283 [+.167,+.400]* (17/0) |
| | globals 47+53+59 | .300 | +.183 [+.083,+.283]* (11/0) |
| | globals 35-59 | .383 | +.267* |
| | shallow globals | .183 | +.067 n.s. |
| | all 10 globals (HF) | .450 | |

- **The general pattern:** the first few deep full-attention layers carry the retrieval computation. They are the
  receiver's own long-range keys, so a small source predicts them worst.
- **Error size is not the whole story:** in Gemma, layers 35/41 have the SMALLER key error (.90 vs 1.04) but the larger
  gain.
- **Stitching (moonshot) price:** the receiver would recompute ~L35-47 from a mapped hidden state, ~20% of a Qwen prefill.
  Feasible, but not "a tiny fraction".

## 5. Recommendations: the next map (one generic recipe for every pair)
1. **Adopt R6n for Gemma now** as the better generic map.
   - First fix the long-context degeneration (§6: it comes mainly from the MLP, and the gains amplify it): train the
     overlay and calibrate its gains on long generic docs (64-128k from the canonical pool, length-matched, never
     domain-matched).
   - Re-check LongBench v2, then run full n=500 when the user asks.
2. **The general recipe, the same procedure for every pair:**
   - canonical s1 + s2;
   - then locate the retrieval layers with a band oracle (cheap, eval-free if done with KL/NLL on generic long docs);
   - then put capacity (MLP) on those layers' keys;
   - then a native-RMS de-shrink calibrated on generic docs.
   - The pair-specific numbers come from data, not constants.
3. **Qwen needs more information for L35-47, not more capacity or calibration.** Options, in order of cost:
   - (a) Feed those 4 layers richer source signals: deeper source layers, or a small attention head over source states.
     8 slots, so cheap at inference.
   - (b) Train them with context-weighted KL on long generic rows, weighting tokens by KL(native ‖ no-context), so the
     retrieval-dependent tokens dominate the gradient.
   - (c) Stitch: the receiver computes L35-47 itself (~20% of a prefill).
   - (d) A closer/stronger source.
   - Local taps are closed (no information).
4. **Stop:** fixed gain constants, post-hoc slot replacement, local-context taps, and attention-output losses.

## 6. Late result: R6n long-context ablation (LongBench v2, n=100; ≥64k stratum n=43)
| arm | all 100 | ≥64k | garbage rows (all / ≥64k) | length stops (all / ≥64k) |
|---|---|---|---|---|
| canonical | .430 | .349 | 0 / 0 | 2% / 0% |
| R6n (MLP + gains) | .450 | .395 | 8 / 7 | 13% / 19% |
| MLP overlay only | .380 | .302 | 4 / 4 | 12% / 12% |
| gains only (R6n gains on canonical; diagnostic) | .460 | .395 | 1 / 1 | 5% / 5% |

- All accuracy contrasts are n.s.:
  - gains-only − canonical: +.030 [−.063, +.114];
  - R6n − MLP-only: +.070 [−.022, +.160];
  - R6n − gains-only: −.010 n.s.
- **Reading:** the per-token MLP was trained on ≤32k generic docs. It extrapolates badly on 64-122k contexts and is the
  main source of the garbage. The de-shrink gains amplify it (4 → 8 rows); alone they are benign.
- On the reasoning evals the MLP does add on top of a pure gain (docmath R6 .383 vs x1.25 .317-.333), so the fix is to
  train and calibrate the overlay on long generic docs (64-128k, length-matched), not to drop it.
- **Caveats:** a crude garbage heuristic, small counts, one seed.

## 7. Where everything is
- **/workspace/experiments/fixmaps_20261030/:**
  - notes/: all ~/kvwp/*.md, item lists;
  - maps/: gemma_r6n, qwen_rmlp16g;
  - qwen/: J1, r7, r8, band_fine;
  - gemma/: J1g, zebralogic, screen9 incl. QuALITY/LongBench, band_fine.
- **Branches (pushed, never lily/main):**
  - fixmaps-gemma (R6n code, analyzers, logs reports/1029_fix_maps_gemma_log.md);
  - fixmaps-qwen;
  - fixmaps (synthesis report reports/1029_fix_maps.md);
  - fixmaps-conv (taps);
  - fixmaps-joint (joint s2 for tapped/MLP maps);
  - fixmaps-joint-run;
  - fixmaps-joint-gemma.
