# 1006 — Ridge vs HeteroFold vs KVLingo: needle (1.7B→4B) and QA (1.7B→4B, 4B→8B)

Overnight sweep, one H100 (Lambda). Full iteration log: `scratchpads/1006_scratchpad.md`.
Plots (local `plots/`, not in git): `needle_1.7B-to-4B.png` and `<benchmark>_1.7B-4B-8B.png`.
All mapper training uses FineWeb-Edu text only; nothing is fit or selected on eval data.

**Needle sets.** **Screen** = needle2s: 40 variations per length at 1k/8k/16k/32k; configs were chosen on it.
**Confirm** = needle2c: a frozen set of 20 variations per length at 1k–32k, scored only for finalists.
Every needle number below is labelled with its set. Natives score 1.00 on both.

## TL;DR

0. **Headline (1.7B→8B, added last):** with a big target, the dense maps clearly beat the small native on
   both short and long QA, with ContractNLI excluded, after Holm.
   - **KVLingo-dense (500):** SHORT **+.075**, LONG **+.105** (w/o CNLI +.079); all six benchmarks survive Holm.
   - **HeteroFold base-only:** SHORT **+.040**, LONG **+.083** (w/o CNLI +.062).
   - **Ridge-1k** does not gain: LONG w/o CNLI −.086.
   - The 1.7B→4B and 4B→8B gains below are small because the native gap there is small (4B→8B) or
     1.7B→4B fidelity is limited.
   - **Eval-matched fitting** (long-QA train docs instead of FineWeb; §2b): no gain excluding ContractNLI.
     It helps only ContractNLI (+.05 to +.17 in 6 of 7 comparisons) and slightly hurts BAMBOO.

1. **For HeteroFold, the lever is the closed-form base fit, not the learned stage.** Fit the Recolor base
   on long FineWeb docs (16k tokens, 50 docs) sampled densely (every 16th position).
   - **Result:** .975 confirm (1.00 up to 8k, .95 at 16k, .90 at 32k). HeteroFold-1k scores .842.
   - **The attention-calibration stage adds nothing on top:** base-only − +calib, confirm Δacc +.017
     [.000, +.042], Δlog p +.028 [−.026, +.100]; screen Δlog p −.023 [−.075, +.023].
   - **It reproduces:** a reseed on fresh base docs scores .963 on screen (vs .969).
   - **The 4B→8B QA is the same with or without calibration** (§2).
2. **The Recolor structure matters, not only the data.** Dense ridge fit on the identical docs scores .842
   confirm. HeteroFold base-only − dense ridge: confirm Δacc **+.133 [+.067, +.200]**, Δlog p +.46
   [+.24, +.71].
3. **For KVLingo, distillation does matter.** On the same dense base, KVLingo improves monotonically with
   distillation docs up to 500, then drops: screen .894 (50) → .912 (200) → **.925 (500)** → .894 (1000).
   HeteroFold is the opposite: more calibration docs hurt (.956 → .881 → .575 at 50/200/500), and 0 is best. On 16k bases, distillation beats the
   best undistilled ridge maps by +.10 to +.18 (iter-4 audit). Adapter rank was flat (4/16/64), but that
   was tested only on the 1k base.
   - **Needle:** KVLingo-dense (500) is behind HeteroFold base-only on confirm: Δacc −.050 [−.100, −.008].
4. **QA vs the small native (A→A):**
   - **Holm-corrected endpoint:** the pre-registered endpoint is pooled SHORT/LONG Δ vs A→A, Holm over
     methods × {SHORT, LONG}. Under it, the **only surviving gain is KVLingo-dense SHORT on 4B→8B: +.031
     [+.013, +.048]**.
   - **Nominal only:** HeteroFold-dense base-only SHORT on 4B→8B is +.021 [+.003, +.039], p=.021; Holm-adj
     .084. KVLingo-dense SHORT on 1.7B→4B is +.022 [+.002, +.041], p=.030; Holm-adj ~.12.
   - **Long QA:** the dense HeteroFold/KVLingo maps **hold A→A** on both pairs (Δ within ±.035, n.s.).
     Ridge-1k, HeteroFold-1k and dense ridge **lose** long QA on 4B→8B (−.04 to −.11). KVLingo-1k holds it
     (+.008), i.e. distillation rescues the 1k base on 4B→8B QA.
   - **Per benchmark (Holm over 6 per config):** the surviving gains are HellaSwag on 4B→8B for all three
     dense learned/Recolor maps, and ContractNLI for KVLingo-1k on 1.7B→4B (+.082). The ContractNLI gain
     is against a degenerate A→A (§3).
5. **KVLingo-dense vs HeteroFold-dense base-only head-to-head on QA:**
   - 1.7B→4B: SHORT +.019 [+.003, +.035] (p=.021, nominal).
   - 4B→8B: SHORT +.010 (n.s.), LONG w/o ContractNLI −.026 [−.047, −.005].
   - There is no clean QA winner between them.

**Recommendation.**
- **For QA transfer, use KVLingo-dense (500 distillation docs).**
  - It has the highest short-QA gain in every pair, and the largest win on 1.7B→8B (+.035 short QA over
    HeteroFold base-only).
  - On long QA it ties HeteroFold, except 4B→8B without ContractNLI, where HeteroFold base-only is ahead
    by .026 [.005, .047].
- **For long-context retrieval, or the simplest pipeline, use HeteroFold base-only on a dense 16k FineWeb
  fit.** It has the best needle (.975 vs .925) and no gradient stage, and is a close second on QA.
- Both need the dense 16k FineWeb base. The 1k-base maps never beat A→A.

## Methods compared (final configs)

| label | what | base fit data (FineWeb) | learned stage |
|---|---|---|---|
| Ridge-1k | centered ridge, top-k layers by R², canonical k | 50 docs × 1k, stride 4 | — |
| HeteroFold-1k | Recolor moment-matching + rank-16 attention-output calibration | 50 × 1k | calib 50 docs × 1k |
| KVLingo-1k | relative-depth ridge base + rank-16 residual, self-distilled (forward KL on B's logits) | 50 × 1k | distill 200 docs × 1k, 400 steps |
| Ridge-dense16k | as Ridge-1k | **50 × 16k, stride 16** | — |
| **HeteroFold-dense16k (base only)** | Recolor only | **50 × 16k, stride 16** | none |
| HeteroFold-dense16k (+4k calib) | Recolor + attention calibration | 50 × 16k, stride 16 | calib 50 docs × 4k |
| KVLingo-dense16k (500 docs) | as KVLingo-1k | 50 × 16k, stride 16 | distill 500 docs × 1k, 400 steps |

**What changed from the papers.** The core math of each method is unchanged. The knobs changed are base-fit
length/density, learned-stage doc count, and adapter rank. KVLingo uses a rank-16 low-rank residual on top
of the ridge init instead of updating the full weight matrix. With the full matrix, the best held-out
checkpoint was always the ridge init, so the trained map equalled its base.

**Fit wall-times** (queue timestamps; include model loads and selection):

| config | 1.7→4 | 4→8 |
|---|---|---|
| HeteroFold-dense base-only | ~10 min | ~12 min |
| HeteroFold-dense +calib | ~15 min | ~16 min |
| KVLingo-dense | ~18 min (d200) | ~19 min (d500) |

## 1. Needle, 1.7B→4B (ctx arm), confirmation set

| config | 1k | 2k | 4k | 8k | 16k | 32k | pooled acc | pooled log p |
|---|---|---|---|---|---|---|---|---|
| Ridge-1k | .90 | .95 | .75 | .50 | .30 | .20 | .600 | −1.17 |
| HeteroFold-1k | 1.00 | 1.00 | 1.00 | .95 | .85 | .25 | .842 | −.58 |
| KVLingo-1k (d200) | 1.00 | 1.00 | 1.00 | .85 | .80 | .35 | .833 | −.45 |
| Ridge-dense16k | 1.00 | .95 | 1.00 | .85 | .75 | .50 | .842 | −.56 |
| **HeteroFold-dense16k base only** | 1.00 | 1.00 | 1.00 | 1.00 | .95 | **.90** | **.975** | **−.10** |
| HeteroFold-dense16k +4k calib | 1.00 | 1.00 | 1.00 | 1.00 | .95 | .80 | .958 | −.13 |
| KVLingo-dense16k (500 docs) | 1.00 | 1.00 | 1.00 | 1.00 | .90 | .65 | .925 | −.22 |

- **Small per-length samples:** 20 rows per length, so per-length CIs are wide (see the plot). Pooled
  paired contrasts use variation-clustered bootstraps.
- **vs HeteroFold-1k:** HeteroFold-dense base-only Δacc **+.133 [+.08, +.18]**.
- **Screen → confirm agree** (no visible winner's curse): HeteroFold-dense +calib .963 → .958;
  KVLingo-dense d500 .925 → .925; base-only .969 → .975.
- **No 4B→8B needle was run, by design** (the user specified needle only for 1.7B→4B).

![needle](../plots/needle_1.7B-to-4B.png)

### Sweeps (screen set, pooled acc over 1k/8k/16k/32k; 3-point shape rule)

- **Base-fit length/density, HeteroFold +calib:** 1k .750 → 4k .863 → 16k stride 64 .838 → **16k stride 16
  .963** → 16k stride 8 .956 (plateau; stop).
  - Stride-only contrast (same docs, same calibration): Δacc +.125 [+.07, +.19].
- **The same knob for ridge is non-monotone:** 1k .487, 4k .744, **8k .550** (a real dip vs 4k: −.194
  [−.26, −.13]), 16k stride 64 .719, 16k stride 16 .800.
  - Part of the 1k→4k jump is fit-sample volume: 1k with 4× docs gives .719.
  - So the claim is "**dense sampling over long docs**", not "longer is always better".
- **HeteroFold learned stage:** base-only .969 vs +4k calib .963 (Δlog p −.023 [−.075, +.023]).
- **HeteroFold calibration docs (dense base, 1k-token calibration docs):** base-only (0) .969 → **d50 .956 → d200 .881 →
  d500 .575**. More calibration docs *hurt*, monotonically:
  - d200 − d50: Δacc −.075 [−.125, −.031].
  - d500 − d50: Δacc −.381 [−.475, −.281].
  - **Docs and steps are confounded.** HeteroFold calibration runs 4 epochs × N single-doc steps at a fixed lr
    (no schedule). So d500 is 10× more optimisation than d50 (2000 vs 200 steps per layer).
  - Every layer still selects its last epoch, so held-out checkpointing never stops it.
  - The held-out calibration docs shift with N, so the held-out losses (layer 35: .773 / .744 / .661) are not
    comparable across N.
  - An audit found no code bug (no pool exhaustion, no train/held-out overlap, tail/precision independent of N).
  - Most plausible reading: **objective mismatch.** The loss only sees queries in the last 64 positions of 1k docs.
    Fitting it harder improves short-range attention and degrades 16–32k retrieval.
  - Not run: N=500 at a fixed 200 steps, which would separate "more docs" from "more steps".
  - d50 vs base-only: Δacc −.013 [−.044, +.019]. Best number of calibration docs = 0.
  - Plot: `plots/needle_1.7B-4B_ntrain_sweep.png`.
- **Density for HeteroFold base-only:** stride 16 .969 vs stride 8 .950 (Δlog p −.087 [−.173, −.021]).
  Stride 16 is the optimum; stride 8 is no better.
- **KVLingo distillation docs (dense base, rank 16, 400 steps fixed):**
  - d50 .894 (log p −.345) → d200 .912 (−.274) → **d500 .925 (−.204)**.
  - d500 − d200 Δlog p +.070 [+.019, +.130]; Δacc +.013 (n.s.).
  - Monotone through 500, so it continued to d1000: **d1000 .894 (−.344)**, d1000 − d500 Δlog p **−.141 [−.214, −.076]**.
    → **bump at 500; stop.** d1000 reaches a lower held-out KL (.115 vs .142) but worse needle: with steps fixed at 400,
    more docs means fewer passes per doc, and the distillation objective is not retrieval.
- **KVLingo rank:**
  - 1k base (d200): r4 .731 / r16 .713 / r64 .719 (flat).
  - Dense base (d200): **r4 .875 < r16 .912 ≈ r64 .925**. r4 − r16 Δlog p −.090 [−.189, −.007];
    r64 − r16 +.047 [−.013, +.121] (n.s.).
  - It saturates at rank 16, so rank 16 is kept.
- **KVLingo base without distillation:** the dense-base relative-depth ridge scores **.394**, vs .912 distilled
  (Δacc −.519 [−.613, −.425]). The 16k stride-64 base gives .456 vs .900.
  - That +.44 is against a weak, uncentered base.
  - Against the best undistilled maps on the same docs, distillation adds +.10 to +.18 (paired).

## 2. QA: paired Δ vs the SMALL native A→A

All CIs below are **benchmark-stratified bootstraps**: questions for short QA, whole documents for long QA.

- **Short QA:** HellaSwag, PIQA, ARC-Challenge, 500 each, full arm.
- **Long QA:** QuALITY (500), ContractNLI (500), BAMBOO-PaperQA-16k (84); ctx arm, letter options.
- **"w/o CNLI"** excludes ContractNLI (§3).

### 1.7B→4B (A→A 1.7B: short .571, long .582 · B→B 4B: short .645, long .734)

| config | SHORT Δ | LONG Δ | LONG w/o CNLI Δ | per-benchmark, Holm-surviving |
|---|---|---|---|---|
| Ridge-1k | −.005 [−.025,+.015] | −.008 [−.066,+.054] | −.036 [−.086,+.010] | ARC-C −.060 |
| HeteroFold-1k | −.015 [−.037,+.005] | −.006 [−.052,+.041] | −.026 [−.067,+.016] | — |
| KVLingo-1k | +.002 [−.017,+.021] | +.031 [−.005,+.069] | −.012 [−.060,+.034] | ContractNLI +.082 |
| HeteroFold-dense base only | +.003 [−.015,+.023] | +.000 [−.041,+.043] | +.033 [−.012,+.079] | — |
| HeteroFold-dense +calib | +.007 [−.012,+.027] | +.054 [+.006,+.105] | +.036 [−.005,+.078] | — |
| KVLingo-dense (500) | +.022 [+.002,+.041] | +.032 [−.008,+.078] | +.024 [−.018,+.068] | — |
| Ridge-dense16k | +.005 [−.014,+.023] | −.006 [−.054,+.042] | −.029 [−.074,+.015] | — |

- **Finals Holm on 1.7B→4B** (3 finalists × {SHORT, LONG}): nothing survives. The smallest p is
  KVLingo-dense SHORT, p=.030, adj .18.
- Dense ridge improves needle over Ridge-1k (.842 vs .600 confirm) but not QA.
- The one nominally significant pooled-long gain (HeteroFold +calib, +.054) disappears without
  ContractNLI. Treat it as suggestive.

### 4B→8B: untouched replication, same configs, no sweeping (A→A 4B: long .724/.632/.845 · B→B 8B: .756/.660/.869)

| config | SHORT Δ | LONG Δ | LONG w/o CNLI Δ | per-benchmark, Holm-surviving |
|---|---|---|---|---|
| Ridge-1k | −.005 [−.023,+.013] | **−.113 [−.156,−.073]** | −.091 [−.136,−.048] | ARC-C −, QuALITY −, CNLI − |
| HeteroFold-1k | +.002 [−.017,+.021] | −.039 [−.070,−.007] | −.022 [−.058,+.015] | — |
| KVLingo-1k (d200) | +.020 [+.002,+.038] | +.008 [−.021,+.037] | −.021 [−.061,+.019] | — |
| Ridge-dense16k | +.004 [−.015,+.023] | **−.075 [−.111,−.039]** | −.034 [−.075,+.005] | CNLI − |
| HeteroFold-dense base only | +.021 [+.003,+.039] | +.004 [−.024,+.030] | +.012 [−.021,+.046] | HellaSwag +.050 |
| HeteroFold-dense +calib | +.021 [+.003,+.039] | −.011 [−.042,+.019] | +.014 [−.022,+.052] | HellaSwag +.046 |
| KVLingo-dense (500) | **+.031 [+.013,+.048]** | +.006 [−.016,+.029] | −.014 [−.044,+.018] | HellaSwag +.048 |

**Pre-registered finals test.** Holm over 3 finalists (HeteroFold base-only, KVLingo-dense, Ridge-dense) ×
{SHORT, LONG}, using stratified p-values:
- KVLingo-dense SHORT gain (p<.001): survives.
- Ridge-dense LONG loss (p<.001): survives.
- HeteroFold base-only SHORT (p=.021, adj .084): does not survive.

**Reading 4B→8B.**
- Ridge-1k, HeteroFold-1k and dense ridge lose 4–11 points of long QA. Both KVLingo maps (1k and dense) and
  both dense HeteroFold maps keep A→A.
- The dense Recolor/KVLingo maps keep A→A on long QA, and all three nominally beat it on short QA.
- Long-QA headroom (B→B − A→A) is only ~.03 here, so holding A→A is the meaningful outcome.

### 1.7B→8B: winners only, plus Ridge-1k reference (A→A 1.7B: short .571, long .582 · B→B 8B: long .756/.660/.869)

Added after the 4B→8B finals; same configs, no sweeping. This pair has the largest native gap, so it shows
best whether the transfer adds the big model's ability.

| config | SHORT Δ | LONG Δ | LONG w/o CNLI Δ | per-benchmark, Holm-surviving |
|---|---|---|---|---|
| Ridge-1k | +.010 [−.011,+.031] | −.077 [−.159,+.006] | **−.086 [−.137,−.035]** | HellaSwag +.054; BAMBOO −.167 |
| HeteroFold-dense base only | **+.040 [+.021,+.061]** | **+.083 [+.031,+.142]** | **+.062 [+.019,+.101]** | HellaSwag +.052 |
| KVLingo-dense (500) | **+.075 [+.055,+.095]** | **+.105 [+.051,+.164]** | **+.079 [+.038,+.119]** | all six (HellaSwag +.100, PIQA +.032, ARC-C +.094, QuALITY +.072, CNLI +.136, BAMBOO +.119) |

- **Finals Holm** (3 configs × {SHORT, LONG}): all four HeteroFold/KVLingo gains survive (largest p .003, adj ≤ .009).
  Ridge-1k does not gain.
- **Head-to-head, KVLingo − HeteroFold base-only:** SHORT **+.035 [+.020, +.051]**; LONG +.022 [−.002, +.047] (n.s.).
- **Gap closed:** KVLingo-dense recovers QuALITY .658 vs .586 (1.7B) / .756 (8B), and BAMBOO .798 vs .679 / .869.
  That closes 42% (QuALITY) and 63% (BAMBOO) of the small-to-big gap. HeteroFold base-only: .642 / .774.
- **These are the night's clearest wins over the small native.** They hold without ContractNLI, and they
  are not at the 4B→8B ceiling.

## 2b. Eval-matched fits: does training the mapper on the eval's own distribution help? (long QA only)

**Setup** (`kvt/evalmatched.py`, preset `evalmatched-longqa`; an opt-in exception to FineWeb-only fitting).
- **Corpus:** the benchmarks' own *non-eval* documents, as the exact prefill text, 325 docs:
  - QuALITY train, 150 articles (eval = validation, article-disjoint);
  - ContractNLI train, 150 of 422 contracts (eval = test; 1 dropped as a near-duplicate of a test contract);
  - BAMBOO PaperQA-4k, 25 papers (eval = PaperQA-16k; no overlap).
- **Mix:** the caps match the eval-row mix (46/46/8%).
- **Test rows** are identical to every other long-QA number here, so all comparisons are paired.
- **Fit:** 2048-token prefixes, every 2nd token, 50 base docs. That is the same sample count as the 50×16k fits.
  Only docs ≥2048 tokens are eligible, so the base draw is 34 QuALITY / 14 ContractNLI / 2 BAMBOO.
- **KVLingo** distills on the same corpus: 150 docs × 1k (pool-limited, vs 500 on FineWeb).
- **Plots:** crosses on the quality / contractnli / bamboo plots, coloured like the matching FineWeb series.

**Paired Δ, eval-matched − FineWeb counterpart** (stratified document bootstrap):

| comparison | LONG | QuALITY | ContractNLI | BAMBOO | LONG w/o CNLI |
|---|---|---|---|---|---|
| ridge, 1.7→4: EM vs FineWeb 50×2k (same length) | +.025 [−.002,+.052] | +.008 | +.048 | −.012 | +.005 |
| heterofold-recolor, 1.7→4: EM vs FineWeb 50×2k (same length) | **+.048 [+.021,+.076]** | +.014 | **+.106** | **−.095** | −.002 [−.035,+.034] |
| heterofold-recolor, 1.7→4: EM vs FineWeb 50×16k | **+.077 [+.037,+.121]** | +.008 | **+.166** | −.036 | +.002 |
| kvlingo, 1.7→4: EM (150 distill) vs FineWeb 50×16k + 500 distill | **+.031 [+.008,+.054]** | −.006 | **+.088** | **−.083** | −.017 |
| ridge, 4→8: EM vs FineWeb 50×16k | **+.041 [+.013,+.068]** | +.002 | **+.092** | −.036 | −.003 |
| heterofold-recolor, 4→8: EM vs FineWeb 50×16k | +.021 [−.001,+.046] | −.018 | **+.070** | −.036 | **−.021 [−.039,−.003]** |
| kvlingo, 4→8: EM vs FineWeb 50×16k + 500 distill | .000 [−.021,+.021] | .000 | .000 | .000 | .000 |
| ridge, 1.7→8: EM vs FineWeb 50×1k (the only FineWeb ridge run on 1.7→8) | **+.098 [+.070,+.126]** | **+.064** | **+.136** | +.071 | **+.065 [+.036,+.095]** |
| heterofold-recolor, 1.7→8: EM vs FineWeb 50×16k | **+.043 [+.017,+.070]** | +.016 | **+.078** | .000 | +.014 [−.019,+.047] |
| kvlingo, 1.7→8: EM (150 distill) vs FineWeb 50×16k + 500 distill | **−.029 [−.052,−.005]** | **−.038** | −.010 | **−.083** | **−.045 [−.079,−.011]** |

**Reading.**
- **No general gain.** Excluding ContractNLI, eval-matched fitting is ≈0 or slightly negative in every
  comparison.
- **ContractNLI is the only benchmark that moves:** +.05 to +.17 in 6 of 7 comparisons (the KVLingo 4→8
  tie is the exception). Contracts are the text
  furthest from FineWeb-Edu. ContractNLI is also the benchmark whose 1.7B A→A is degenerate (§3).
- **QuALITY doesn't move**, even though it is 68% of the base fit.
- **BAMBOO gets worse** (−.01 to −.10; 0 in the KVLingo 4→8 tie). Only 2 of the 50 base docs are papers.
- **The length control** (FineWeb at the same 2k length, first two rows) shows this is the domain, not the
  shorter fit docs.
- **The KVLingo 4→8 zero is real, not a bug.** The two maps have different digests and per-question
  outputs, and disagree on 27 QuALITY / 48 ContractNLI questions. The disagreements cancel exactly.
- **vs A→A:** eval-matched heterofold-recolor on 1.7→4 is LONG +.077 [+.023, +.143], but only +.034 (n.s.)
  without ContractNLI. On 4→8 it is +.025 / −.009.
- **1.7B→8B (added later).**
  - Eval-matched heterofold-recolor vs A→A (1.7B): LONG **+.126 [+.070, +.188]**, w/o CNLI **+.075 [+.033, +.118]**.
    That is the largest long-QA number here; KVLingo-50×16k FineWeb is +.105 / +.079.
  - vs its FineWeb sibling, though, the gain is again mostly ContractNLI (+.078; w/o CNLI +.014, n.s.).
  - Eval-matched ridge beats ridge-50x1k by +.098 (+.065 w/o CNLI). But its sibling is the weak 1k fit;
    ridge-50x16k was not run on 1.7→8, so this mixes domain with the 16k-vs-1k base effect.
  - Eval-matched KVLingo is *worse* than FineWeb KVLingo (−.029; −.045 w/o CNLI). It has only 150 distillation
    docs vs 500, so this mixes domain with distillation volume.
- **Conclusion:** matching the fit distribution to the eval mostly helps the out-of-domain, degenerate-baseline
  benchmark (ContractNLI). It is not a lever for transfer quality in general. Generic dense FineWeb remains
  the better default, and the user's FineWeb-only rule loses nothing.

## 3. Controls and caveats

- **Question-only floor (document omitted).**
  - QuALITY: .39 (1.7B) / .43 (4B). BAMBOO: .49 (1.7B) / .58 (4B).
  - For the ctx arm the relevant floor is B's (the model that reads the question).
  - All dense maps are well above it (QuALITY ≥ .60, BAMBOO ≥ .71).
  - Ridge-1k on 1.7B→4B BAMBOO (.584) is *at* the 4B floor, i.e. no measurable use of the document there.
- **ContractNLI's A→A at 1.7B is degenerate.**
  - The 1.7B with the contract predicts one class on 492/500 rows (acc .482; gold 53/240/207).
  - It scores higher without the contract (.540) because the "(document omitted)" cue shifts it to the
    frequent classes. That .540 is a label-prior artifact, not a real floor.
  - So ContractNLI gains on 1.7B→4B mostly measure fixing a broken baseline. Hence "LONG w/o CNLI".
- **Multiple comparisons.** Per-config Holm over 6 benchmarks, plus the pre-registered finals Holm above.
  Configs were chosen on needle, never on QA.
- **Selection.**
  - Configs were picked on screen and confirmed on confirm.
  - 4B→8B finalists followed a rule written before the sweeps finished: best per family on screen log p;
    ties go to the cheaper config. That made HeteroFold base-only the finalist over +calib.
  - The KVLingo finalist moved from d200 to d500 on screen evidence only (no QA or 4B→8B number seen).
  - HeteroFold-dense +calib and the 1k originals were also run on 4B→8B for the plots. They are reported,
    not selected on.
- **Needle measures fidelity only.** Natives score 1.00, so needle cannot show a transfer *helping*.
- **Seeds.**
  - One distillation seed per KVLingo config, so the needle gap to HeteroFold could partly be seed noise.
  - The base-doc reseed was run for HeteroFold base-only only.
- **Disjointness.**
  - Base-fit docs, selection docs and needle haystacks (row ≥200k) are disjoint.
  - When learned-stage doc length ≠ base length, learned-stage docs may overlap base docs. This is
    FineWeb-internal, so there is no eval leakage.
- **Fairness.**
  - The KVLingo docs sweep holds steps fixed (400), so more docs means fewer passes per doc.
  - HeteroFold base-only uses less data and compute than KVLingo-dense.
- **Not measured tonight:** speedup vs always-big (`kvt timing`). The dense 16k fit changes only the map,
  not inference cost, so earlier timing results for the same arm structure should carry over. This was
  not re-verified.
- **Retracted earlier claims** (see scratchpad):
  - "position drift explains failures": error is flat with position.
  - "base length is the lever": it is dense sampling over long docs; ridge is non-monotone in length.
  - "+.44 from distillation": +.10 to +.18 vs the best undistilled maps.
