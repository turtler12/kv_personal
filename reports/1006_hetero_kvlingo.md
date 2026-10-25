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
   - **Eval-matched fitting** (§2b, per benchmark): in-domain training text helps only ContractNLI (ridge +.096
     vs the same-shape FineWeb fit, 1.7B→8B); no gain on QuALITY or BAMBOO.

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

## 2b. Eval-matched fits, per benchmark (QuALITY, ContractNLI, BAMBOO)

**Setup** (`kvt/evalmatched.py`; `plots/doc.md` has the full table). One mapper per benchmark, trained only on that
benchmark's own documents (all HF splits minus every document the eval scores), and scored only on that benchmark.
The same test questions are used as everywhere else, so all comparisons are paired.

| benchmark | docs available | base fit (all methods use the same docs) | learned stage |
|---|---|---|---|
| QuALITY | 237 | 50 + 6 × 2k, every 2nd token | HF calibration 50 × 2k; KVLingo distill 156 × 1k (6.4 passes/doc) |
| ContractNLI | 576 | 50 + 6 × 2k, every 2nd token | HF calibration 50 × 2k; KVLingo distill 404 × 1k (6.4 passes/doc) |
| BAMBOO | 25 | 20 + 4 × 2k | none left: Recolor only, no KVLingo |

**The clean comparison is the FineWeb 2k sibling.** It uses the same doc count, length, stride, held-out docs and
learned stage, so only the training text differs. It was run for 1.7B→8B only.

Paired Δ, eval-matched − FineWeb-2k sibling, 1.7B→8B (document-clustered 95% CI):

| benchmark | ridge | heterofold (+calib; BAMBOO: Recolor) | kvlingo |
|---|---|---|---|
| QuALITY | +.026 [−.01, +.06] | −.002 [−.04, +.04] | −.034 [−.08, +.01] |
| ContractNLI | **+.096 [+.05, +.15]** | +.044 [+.00, +.09] | +.022 [−.02, +.06] |
| BAMBOO | +.036 [−.06, +.13] | −.012 [−.07, +.05] | — |

Eval-matched vs the small native (A→A), all pairs:

| pair | QuALITY: ridge / HF / KV | ContractNLI: ridge / HF / KV | BAMBOO: ridge / HF |
|---|---|---|---|
| 1.7B→4B | −.018 / +.048 / +.044 | +.084 / +.070 / +.094 | −.107 / +.012 |
| 4B→8B | −.034 / +.014 / −.014 | −.052 / +.012 / .000 | −.012 / −.012 |
| 1.7B→8B | +.020 / **+.074** / +.036 | +.074 / **+.152** / **+.134** | −.071 / +.071 |

Bold marks a CI that excludes 0. HF = heterofold-recolor + calibration (Recolor only on BAMBOO); KV = kvlingo.

**Reading.**
- **In-domain text helps only ContractNLI**, mostly for ridge (+.096). Contracts are the text least like
  FineWeb-Edu, and ContractNLI is also the benchmark whose 1.7B A→A is degenerate (§3).
- **QuALITY and BAMBOO: no gain.** QuALITY's stories and BAMBOO's papers are close enough to FineWeb that
  matching the domain adds nothing.
- **The learned stages close most of the gap.** With calibration (HF) or distillation (KV), the matched−FineWeb
  difference on ContractNLI shrinks to +.04 / +.02: the learned stage already adapts the map.
- **The big eval-matched gains vs A→A on 1.7B→8B** (HF +.152 on ContractNLI) come mostly from 1.7B→8B itself;
  the FineWeb sibling is nearly as good.
- **BAMBOO** has only 20 base papers, so its CIs are wide.

**Correction.** An earlier version pooled all three benchmarks into one mixed corpus and one mapper. That is not
per-eval matching; it was purged and redone as above (scratchpad MISTAKES LOG).

## 2c. LongHealth (added; 1.7B→8B only): transfers fail on exact numbers

LongHealth is 400 clinical MC questions (5 options) over 20 patient records of 10–13k tokens. The 1.7B native
scores .662 and the 8B native .787. Every transfer is far **below** the 1.7B native: ridge .372, heterofold-recolor
.350, kvlingo .525. This is not a pipeline bug: nothing is truncated, natives score normally on the same
context/question split, and accuracy is flat across record length and question position.

**Diagnostics** (transfer − A→A, 1.7B→8B; pre-registered rule: a cause must shift ≥ +.10 for 2 of 3 methods):

| variant | ridge | heterofold-recolor | kvlingo |
|---|---|---|---|
| original | −.290 | −.312 | −.138 |
| formatting stripped (space runs, table rules, `**`) | −.250 | −.242 | −.107 |
| instruction header moved out of the transferred context | −.285 | −.168 | −.135 |
| eval-matched, 2-fold patient split (43 + 6 windows × 2k per fold) | −.285 | −.312 | — |
| FineWeb sibling of the same shape (43 × 2k, stride 2) | −.265 | −.217 | — |

Formatting, the instruction and the domain each explain little. Eval-matched vs its FineWeb sibling:
ridge −.020 (n.s.), heterofold −.095.

**By question type:**

| question type | n | 1.7B | 8B | ridge | HF | KV |
|---|---|---|---|---|---|---|
| gold answer contains a number | 161 | .66 | .75 | .26 | .21 | .36 |
| no number in the answer | 239 | .66 | .81 | .45 | .44 | .64 |

**Pipeline controls (rule out a bug):**
- **Exact identity mapper, 8B→8B** (`tools/identity_mapper.py`): each layer mapped to itself, run through the normal
  transfer path. It scores **.790 vs the 8B native .7875**, with the same predicted letter on 399/400 questions, so the
  transfer machinery and scoring are clean on LongHealth.
- **4B→8B** with the same three mappers (4B native .770, 8B native .788): ridge .612, heterofold-recolor .688,
  **kvlingo .772** (= the 4B native). From a closer source model, transfer carries the record over fully, numbers
  included.

**Diagnosis: the mapped cache keeps the gist of the record but loses exact numeric details.** On numeric questions
(doses, durations, sizes, lab values in dense tables) transfers are near chance (.20). On the rest, kvlingo matches
the 1.7B native. LongHealth hinges on exact numbers in 40% of its questions; QuALITY and BAMBOO rarely do.
Single-needle digit retrieval works (needle ~.97 at 1.7B→4B), so the failure is likely interference among many
similar numbers in tables. Distillation (KVLingo) helps the most, which points to number-dense distillation text as
the next thing to try. 1.7B→8B needle fidelity has not been measured.

## 3. Controls and caveats

- **Correction (FineWeb scan window).** Long-doc presets only scanned FineWeb-Edu rows 0–160k, to stay clear of the
  needle haystacks at 200k+. That made 16k-token docs look scarce (324) and 32k fits look impossible. The needle uses only
  ~2–3k rows, so only rows 200k–250k are now protected. Longer and larger base fits (32k tokens, 400+ docs) now draw from
  a pool cached from rows 250k–2.25M.

- **DocFinQA** was not added: its 10-K contexts run 40k–400k tokens (beyond Qwen3's 32k window) and its answers
  are free-form numbers.
- **Correction (scaling design).** Data-scaling sweeps must keep each method's canonical epochs and only add docs.
  - The old KVLingo docs sweep held 400 steps fixed, so passes per doc fell from 16 to 3.2 as docs grew. Its
    "peaks at 500 docs" result therefore mixes more data with less training per doc.
  - It is redone at the canonical 6.4 passes per doc (`plots/scaling_1.7B-4B.png`).
  - The HeteroFold calibration-docs sweep already held 4 epochs fixed, so "more calibration docs hurt" stands.
- **Correction (eval-matched design).** The first eval-matched run fit one mapper on a mixed pool of all three
  long-QA benchmarks. That is not per-eval matching (the base draw was 34 QuALITY / 14 ContractNLI /
  2 BAMBOO docs). Its mappers and results were deleted and §2b is being redone per benchmark.
- **Correction (confounded sweeps).** Two sweeps changed more than one thing at once:
  - the earlier base-length sweeps changed stride together with length;
  - the KVLingo distill-docs sweep fixed steps, so passes per doc changed too.
  Clean one-variable versions are queued (scratchpad iter 14).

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

## Matched data: is it context length or just more data? (1.7B→8B, 08–10:40 UTC 10-08)
**Design.**
- Closed-form base maps at EQUAL total fit samples (docs × tokens per doc ÷ stride 16): 51.2k and 102.4k.
- Only the split between few long docs and many short docs changes. Stride 16 and 6 held-out selection docs are fixed.
- Scored on the frozen needle confirmation set at 1k / 8k / 32k (20 variations per length).
- Plots: `plots/needle_matched_{recolor,ridge}_1.7B-8B.png`.

Cells give 8k / 32k accuracy and pooled log p. Every cell scores 1.00 at 1k.

| samples | docs × tokens | Recolor | ridge |
|---|---|---|---|
| 51.2k | 25 × 32k | .95 / .80, −.343 | .85 / **.50**, −.685 |
| | 50 × 16k | .90 / .80, −.28 | .95 / .45, −.63 |
| | 100 × 8k | 1.00 / .80, −.205 | .85 / .55, −.617 |
| | 200 × 4k | 1.00 / .85, −.152 | .85 / .30, −.901 |
| | 800 × 1k | 1.00 / **.90**, −.115 | .85 / .30, −.962 |
| 102.4k | 50 × 32k | (eval running at 10:40) | .90 / .55, −.595 |
| | 100 × 16k | 1.00 / .80, −.183 | .90 / .45, −.585 |
| | 200 × 8k | 1.00 / .80, −.185 | .90 / **.60**, −.549 |
| | 400 × 4k | 1.00 / .85, −.138 | .85 / .35, −.812 |
| | 1600 × 1k | 1.00 / .85, −.151 | .80 / .30, −.996 |

**Paired, longest − shortest docs at equal samples** (95% CI over needle variations):

| method | budget | Δacc @32k | Δlog p @32k | pooled Δlog p |
|---|---|---|---|---|
| ridge | 51.2k (32k − 1k) | **+.20 [+.05,+.40]** | **+.52 [+.13,+.99]** | **+.28 [+.09,+.52]** |
| ridge | 102.4k (32k − 1k) | **+.25 [+.05,+.45]** | **+.78 [+.31,+1.32]** | **+.40 [+.18,+.66]** |
| Recolor | 51.2k (32k − 1k) | −.10 [−.25,0] | **−.50 [−1.09,−.08]** | **−.23 [−.42,−.08]** |
| Recolor | 102.4k (16k − 1k) | −.05 [−.15,0] | −.09 [−.43,+.17] | −.03 [−.15,+.05] |

**Conclusions.**
1. **Ridge: context length really matters**, beyond data. At equal samples, 32k-token docs beat 1k-token docs on 32k retrieval by
   +.20–.25 accuracy. 16k docs also help: pooled Δlog p +.33 / +.41, CIs exclude 0. Ridge regresses the target KV directly, so it
   only learns long-range key geometry from documents that contain long ranges.
2. **Recolor: it's data, not context.** Long docs never help at equal samples; at 51.2k they hurt log p. Recolor matches
   position-free statistics, so many short docs (more diverse text) are at least as good. Doubling samples at fixed length (800 → 1600
   docs × 1k) doesn't help either: Recolor is already at its plateau.
3. **Recolor ≥ ridge in every cell** at 32k (.80–.90 vs .30–.60), so long training docs matter only for the weaker map.

**Caveats.**
- Recolor 50×16k / 100×16k are RunPod refits; see the 09:45 incident in the scratchpad.
- Recolor 16k and 32k statistics are CPU fits, 1k–8k are GPU fits. Ridge 32k is a CPU fit, the other ridge points are GPU fits.
  All agree to float tolerance.

## Domain-matched vs FineWeb (1.7B→8B; only the corpus differs)
**Design.**
- Best existing FineWeb HeteroFold shape:
  - Recolor 200 docs × 16k (stride 16, 6 selection docs);
  - + attention calibration 200 docs × 1k, 4 epochs (`hf_d200_cs1k_v2`).
- The same configs on domain pools (field-for-field equal presets, CPU-tested; calibration docs drawn from the same pool):
  - `gutenberg-fiction` (18k Gutenberg fiction books) → scored on QuALITY;
  - `atticus-contracts` (113k EDGAR contracts) → scored on ContractNLI.
- Pools are decontaminated against the benchmark: 198 / 215 near-copies removed.
- Δ = domain − FineWeb, paired, document-clustered 95% CI, n = 500 questions.

| | Recolor only | Recolor + calibration |
|---|---|---|
| Gutenberg → QuALITY | −.026 [−.059,+.006] (tie) | −.020 [−.05,+.01] (tie) |
| contracts → ContractNLI | **−.044 [−.078,−.010]** | **−.058 [−.097,−.022]** |

The vs-1.7B-native gains shrink accordingly:
- QuALITY: FineWeb +.068 → Gutenberg +.048 (calibrated).
- ContractNLI: FineWeb +.136 → contracts +.078 (calibrated).

**Conclusion:**
- In-domain text does not help a FineWeb-trained mapper. Fiction ties on QuALITY, and contracts are significantly *worse* on
  ContractNLI, with or without calibration.
- At matched size and shape, the training-text distribution matters little, and broad web text is the better default.
- Caveats:
  - The domain fits use GPU statistics while the FineWeb siblings used CPU (float tolerance).
  - Gutenberg's 16k docs skew to Victorian adventure novels, and EDGAR keeps hard 80-character line wraps that ContractNLI lacks.
    A format mismatch could explain part of the contracts loss.

## HeteroFold long-context ceilings: calibration at 16k / 32k (1.7B→8B, 11:20 UTC)
**Design.**
- Base: Recolor 50 docs × 16k or × 32k (stride 16).
- Calibration: ± attention calibration on 50 docs at the SAME context as the base (16k or 32k), 4 epochs. This uses the new
  memory-lean `attn_calib` (layer groups; bitwise equal to the old code on CPU).
- Needle: confirmation set 1k–32k. QA: Δ vs the 1.7B native, doc/patient-clustered CI.

| config | needle pooled / 32k | HellaSwag | LongHealth | ContractNLI |
|---|---|---|---|---|
| Recolor 50×16k | .950 / .80 | +.056 | −.318 | +.116 |
| + calibration 50×16k | .942 / .85 | +.068 | −.270 | +.112 |
| Recolor 50×32k | .975 / .85 | +.066 | −.223 | +.078 |
| + calibration 50×32k | .958 / .80 | +.074 | −.230 | +.058 |
| *ref:* Recolor 200×16k + calibration 200×1k (best HeteroFold) | — | +.074 | **−.142** | **+.136** |
| *ref:* KVLingo ceiling (200-doc base, distillation 500×1k) | — | **+.106** | **−.135** | **+.136** |

**Paired comparisons.**
- Calibration at matched context is basically a no-op:
  - 16k: LongHealth +.048 [+.01,+.09], everything else n.s.;
  - 32k: all n.s. (LongHealth −.007, ContractNLI −.020, HellaSwag +.008).
- The 32k ceiling vs the best HeteroFold: LongHealth **−.087 [−.13,−.04]**, long-QA pooled **−.082 [−.13,−.03]**.
- The 32k ceiling vs the KVLingo ceiling: HellaSwag −.032, LongHealth −.095, ContractNLI −.078 (all CIs exclude 0).

**Conclusion.**
- **Training at 32k is not the answer for HeteroFold.**
  - With the 50-doc base, 32k context lifts 32k needle and LongHealth over 50×16k, but that is the "more data" effect from the
    matched-data grid: 50×32k ≈ 100×16k at equal samples.
  - Long-context calibration adds nothing on top.
  - Both 32k ceilings are clearly worse on QA than the 200-doc-base HeteroFold with 1k calibration, and worse than the KVLingo ceiling.
- **The lever for HeteroFold is the number of docs** (plateau at 200 × 16k), not context length.
- Recolor 100/200 × 32k (plateau at 32k) and the KVLingo 16k/32k-context distillation runs are still in the queue. KVLingo is the
  one family where context length (distillation context) did help needle.

## KVLingo distillation context, now including 16k (1.7B→8B, 13:30 UTC)
**Design.**
- Each context L is paired with a reference `D<L>`: the same 500 docs drawn from the ≥L-token pool, same base, steps and device,
  but distilled at 1k context. So L − D isolates the distillation context.
- Base: 50 docs × 16k ridge. The 16k pair uses `fineweb-16k-s16-x` (same 56 base docs; the pool is needed for 525 docs ≥16k).
- 16k distillation runs on the memory-lean code: peak 54 GiB on an 80 GB H100.

| distill ctx | 32k needle L / D | pooled acc L / D | 32k Δacc L − D | LONG QA L − D | HellaSwag L − D |
|---|---|---|---|---|---|
| 1k (baseline) | .70 | .906 | — | — | — |
| 4k | .80 / .68 | .931 / .894 | (n.s.) | tie | tie |
| 8k | **.90** / .62 | **.956** / .887 | +.275 [+.15,+.43] | tie | tie |
| 16k | .72 / .62 | .919 / .875 | +.10 [+.025,+.20] | **+.030 [+.010,+.049]** (CNLI +.030 [+.01,+.05]) | −.006 n.s. |
| 32k | running (step 50/400 at 12:45, ETA ~19:45) | | | | |

**Paired 16k − 8k** (different doc pool, so indicative): 32k needle −.175 [−.30,−.075], LONG QA +.024 [+.006,+.043].

**vs the 1.7B native.** 16k-context KVLingo: HellaSwag +.086, LongHealth −.115, ContractNLI **+.174**, LONG +.046 (n.s.).
That is the best ContractNLI and LONG of any 50-doc-base map, but LongHealth is still below the small model.

**Reading.**
- Distillation context helps long-range retrieval, but **not monotonically**: 32k needle peaks at 8k context (.90) and falls back at 16k (.72).
- 16k context adds a small long-QA gain (+.03) instead. HellaSwag is never hurt.
- The 32k context fit and its D32k reference will close the line.
- D32k (1k distillation with docs from the ≥32k pool, on the 32k ridge base) ≈ the plain 1k distillation on the 32k base (32k needle .82 vs .85):
  the doc pool alone doesn't matter, the same as at 4k / 8k / 16k.

### Addendum: the benchmark's OWN documents (14:00 UTC)
- **Can't match the 16k shape.** ContractNLI's own non-eval contracts have a median of 1.9k tokens: 251 reach 2k, 54 reach 4k, 2 reach 8k,
  0 reach 16k. So the own-docs comparison uses the existing matched pair at 50 + 6 docs × 2k, stride 2, + calibration 50 × 2k. Its
  FineWeb sibling has the identical shape (`fineweb-2k-s2-sel6`).
- Own − FineWeb, paired and document-clustered:

  | benchmark | ridge | Recolor + calibration |
  |---|---|---|
  | ContractNLI | **+.096 [+.052, +.146]** | +.044 [+.000, +.085] (borderline) |
  | QuALITY | +.026 n.s. | −.002 n.s. |

- So the benchmark's own contracts help ContractNLI, while general EDGAR contracts hurt it (−.044 / −.058). Being "in-domain" isn't
  enough. The gain appears only with the exact document distribution (NDAs written like ContractNLI's), and it's smaller for the stronger map.
- Figure: `plots/domain_matched_1.7B-8B.png`.
- **GPU stopped at 13:45 UTC on user request.** These four were cancelled:
  - KVLingo 32k distillation fit (past step 100/400);
  - QA evals for Recolor 200 × 32k.

  These queued runs never ran: the 204.8k short-doc Recolor runs, HeteroFold with the 4k-n800 base, and the KVLingo 200-doc L16k/D16k pair.
