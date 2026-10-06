# 1006 — Ridge vs HeteroFold vs KVLingo: needle (1.7B→4B) and QA (1.7B→4B, 4B→8B)

Overnight sweep, one H100 (Lambda). Full iteration log: `scratchpads/1006_scratchpad.md`.
Plots: `plots/needle_1.7B-to-4B.png` and `plots/<benchmark>_1.7B-4B-8B.png`.
All mapper training uses FineWeb-Edu text only; nothing is fit or selected on eval data.

## TL;DR

1. **The biggest lever is the closed-form base fit, not the learned stage.** Fit the map on long FineWeb
   docs (16k tokens) sampled densely (every 16th position, 50 docs). This takes needle transfer from
   .60–.84 to **.93–.98** on the frozen confirmation set. Natives are 1.00.
2. **The simplest strong method is HeteroFold's Recolor base alone, fit densely.** No attention
   calibration and no distillation. On 1.7B→4B needle it scores .975 pooled (1.00 up to 8k, .95 at 16k,
   .90 at 32k). Adding the 4k attention calibration gives no detectable gain: paired Δlog p
   −.023 [−.075,+.023]. A reseed on fresh base docs reproduces the base-only result (.963 vs .969).
3. **Dense ridge (same data, top-k ridge instead of Recolor) is only .84.** So the Recolor structure
   matters as well as the data.
4. **KVLingo is best on short QA but behind on needle.** On the same dense base with 500 docs it scores
   needle .925. Short QA vs the small native: **+.022 [+.003,+.041]** (1.7→4) and **+.031 [+.013,+.049]**
   (4→8). That is the most consistent short-QA gain of any method. KVLingo improves monotonically with
   distillation docs (50 → 200 → 500; 1000 running). Adapter rank does not matter (4/16/64 flat).
5. **Versus the small native, on QA:**
   - **Short QA:** the dense methods are ≥ A→A everywhere. They are significantly above it on 4B→8B
     (+.021 to +.031) and for KVLingo on 1.7B→4B.
   - **Long QA:** the dense methods are ≈ A→A. On 4→8 the 4B native is only ~.03 below the 8B native,
     so there is little headroom. On 1.7→4 the pooled long gains (+.03 to +.05) are significant only with
     ContractNLI included, and ContractNLI's A→A baseline is degenerate (see caveats). No per-benchmark
     gain survives Holm correction except HellaSwag on 4→8.
   - **The 1k-base originals (ridge, HeteroFold-1k, KVLingo-1k) never beat A→A.** Ridge-1k is well
     below it on 4→8 long QA (−.113).

**Recommendation:** use **HeteroFold base-only on a dense 16k FineWeb fit** (simplest, best needle, QA ≥ A→A
on both pairs). Use **KVLingo-dense (500 docs)** when short-QA quality matters more than 32k retrieval.

## Methods compared (final configs)

| label | what | fit data (FineWeb) | learned stage |
|---|---|---|---|
| Ridge-1k | centered ridge, top-k layers, canonical k | 50 docs × 1k, stride 4 | — |
| HeteroFold-1k | Recolor moment-matching + rank-16 attention calibration | 50 × 1k | calib 50 docs × 1k |
| KVLingo-1k | relative-depth ridge base + rank-16 residual, self-distilled (fwd KL) | 50 × 1k | distill 200 docs × 1k, 400 steps |
| Ridge-dense16k | as Ridge-1k | **50 docs × 16k, stride 16** | — |
| **HeteroFold-dense16k (base only)** | Recolor only | **50 × 16k, stride 16** | none |
| HeteroFold-dense16k (+4k calib) | Recolor + attention calibration | 50 × 16k, stride 16 | calib 50 docs × 4k |
| KVLingo-dense16k (500 docs) | as KVLingo-1k | 50 × 16k, stride 16 | distill 500 docs × 1k |

The core math of each paper is unchanged. The knobs changed are base-fit length/density, number of
learned-stage docs, and adapter rank (KVLingo uses a rank-16 low-rank residual instead of the full weight
matrix, which overfit and always fell back to the ridge init).

Measured queue wall-times (fit incl. model loads + canonical selection): HeteroFold-dense base-only
1.7→4 ~9 min / 4→8 ~12 min; +4k calib ~15 / ~16 min; KVLingo-dense ~18 / ~19 min.

## 1. Needle, 1.7B→4B (ctx arm)

The frozen **confirmation** set (needle2c) was never used for selection. It has 20 variations per length
with depth cycling 10/50/90%, and haystacks from FineWeb rows ≥200k, disjoint from all fit data.
Configs were chosen on a separate 40-variation **screen** set (needle2s at 1k/8k/16k/32k). Natives score
1.00 at every length.

| config | 1k | 2k | 4k | 8k | 16k | 32k | pooled acc | pooled log p |
|---|---|---|---|---|---|---|---|---|
| Ridge-1k | .90 | .95 | .75 | .50 | .30 | .20 | .600 | −1.17 |
| HeteroFold-1k | 1.00 | 1.00 | 1.00 | .95 | .85 | .25 | .842 | −.58 |
| KVLingo-1k (d200) | 1.00 | 1.00 | 1.00 | .85 | .80 | .35 | .833 | −.45 |
| Ridge-dense16k | 1.00 | .95 | 1.00 | .85 | .75 | .50 | .842 | −.56 |
| **HeteroFold-dense16k base only** | 1.00 | 1.00 | 1.00 | 1.00 | .95 | **.90** | **.975** | **−.10** |
| HeteroFold-dense16k +4k calib | 1.00 | 1.00 | 1.00 | 1.00 | .95 | .80 | .958 | −.13 |
| KVLingo-dense16k (500 docs) | 1.00 | 1.00 | 1.00 | 1.00 | .90 | .65 | .925 | −.22 |

Paired vs HeteroFold-1k (variation-clustered bootstrap): HF-dense base-only Δacc **+.133 [+.08,+.18]**,
Δlog p +.48 [+.34,+.63]. Screen → confirmation agree, so there is no visible winner's curse
(HF-dense +calib .963 → .958; KV-dense d500 .925 → .925).

![needle](../plots/needle_1.7B-to-4B.png)

### Sweeps (screen set, pooled over 1k/8k/16k/32k; 3-point shape rule)

- **Base-fit length/density (the lever), HeteroFold +calib:**
  - 1k .750 → 4k .863 → 16k stride 64 .838 → **16k stride 16 .963** → 16k stride 8 .956 (plateau, stop).
  - Clean stride-only contrast (same docs, same calibration): +.125 [+.07,+.19].
  - Ridge shows the same pattern, weaker: 1k .487, 4k .744, 16k .719, 16k-s16 .800.
  - Part of ridge's 1k→4k jump is fit-sample volume: 1k with 4× docs gives .719.
- **HeteroFold learned stage:** base-only .969 vs +4k calib .963 (Δlog p −.023 [−.075,+.023]).
  Base-only reseed (fresh 16k docs) .963.
  - The planned HeteroFold calibration-docs sweep (50/200/500 at 1k calib) is queued *after* the finals.
    Because calibration does not help at all on the dense base, more calibration docs can only be tested
    for QA. These results were not available at writing time.
- **KVLingo distillation docs (dense base, rank 16, 400 steps):**
  - d50 .894 (log p −.345) → d200 .912 (−.274) → **d500 .925 (−.204)**.
  - Monotone. d500 − d200 Δlog p +.070 [+.019,+.130]. → continued to d1000 (see addendum).
- **KVLingo rank (1k base, d200):** r4 .731 / r16 .713 / r64 .719, flat (Δ within ±.02, n.s.).
  Distillation KL improves (base .249 → .13–.14) but the needle does not.
  Dense-base rank points (r4/r64) are queued as fillers.
- **KVLingo base alone (no distillation):** .456 at 1k, vs .713 distilled. On the 1k base the
  distillation is worth +.26. On the dense base it ends behind HeteroFold base-only.

## 2. QA (paired Δ vs the SMALL native A→A; 95% CI, long QA document-clustered)

Short QA = HellaSwag, PIQA, ARC-Challenge, 500 each, full arm. Long QA = QuALITY (500), ContractNLI (500),
BAMBOO-PaperQA-16k (84), ctx arm, letter options. "Long w/o CNLI" excludes ContractNLI (see caveats).

### 1.7B→4B (A→A 1.7B: short .571, long .582 · B→B 4B: short .645, long .734)

| config | SHORT Δ | LONG Δ | LONG w/o CNLI Δ | Holm-surviving benchmarks |
|---|---|---|---|---|
| Ridge-1k | −.005 [−.025,+.016] | −.008 [−.066,+.054] | −.036 [−.086,+.010] | ARC-C (−.060) |
| HeteroFold-1k | −.015 [−.036,+.005] | −.006 [−.052,+.041] | −.026 [−.067,+.016] | — |
| KVLingo-1k | +.002 [−.018,+.021] | +.031 [−.005,+.069] | −.012 [−.060,+.034] | ContractNLI (+.082) |
| HeteroFold-dense base only | +.003 [−.016,+.023] | +.000 [−.041,+.043] | +.033 [−.012,+.079] | — |
| HeteroFold-dense +calib | +.007 [−.012,+.026] | **+.054 [+.006,+.105]** | +.036 [−.005,+.078] | — |
| KVLingo-dense (500) | **+.022 [+.003,+.041]** | +.032 [−.008,+.078] | +.024 [−.018,+.068] | — |

Ridge-dense16k 1.7→4 short/long QA: see addendum. Before the finals only ARC-C + QuALITY were screened.

### 4B→8B (untouched replication; same configs, no sweeping) (A→A 4B: long .724/.632/.845 · B→B 8B: .756/.660/.869)

| config | SHORT Δ | LONG Δ | LONG w/o CNLI Δ | Holm-surviving |
|---|---|---|---|---|
| Ridge-1k | −.005 [−.024,+.014] | **−.113 [−.156,−.073]** | −.091 [−.136,−.048] | ARC-C −, QuALITY −, CNLI − |
| HeteroFold-1k | +.002 [−.017,+.021] | −.039 [−.070,−.007] | −.022 [−.058,+.015] | — |
| Ridge-dense16k | +.004 [−.015,+.022] | −.075 [−.111,−.039] | −.034 [−.075,+.005] | CNLI − |
| HeteroFold-dense base only | **+.021 [+.003,+.039]** | +.004 [−.024,+.030] | +.012 [−.021,+.046] | HellaSwag + (+.050) |
| HeteroFold-dense +calib | **+.021 [+.003,+.039]** | −.011 [−.042,+.018] | +.014 [−.022,+.052] | HellaSwag + |
| KVLingo-dense (500) | **+.031 [+.013,+.049]** | +.006 [−.016,+.029] | −.014 [−.044,+.018] | HellaSwag + |

**Reading 4→8:** the same settings transfer. The dense methods keep A→A on long QA and beat it on short QA.
The 1k-base methods (and dense ridge) lose 4–11 points of long QA. Long-QA headroom (B→B − A→A) is
only ~.03, so "beat A→A" on long QA is nearly impossible here. Holding it is the meaningful result.
KVLingo-1k on 4→8: see addendum.

Per-benchmark plots (natives grey at 1.7/4/8; each method one colour in both directions):
`plots/{hellaswag,piqa,arc_challenge,quality,contractnli,bamboo_paperqa_16k}_1.7B-4B-8B.png`.

## 3. Controls and caveats (read before quoting numbers)

- **Question-only floor (document omitted).** Without the document, the natives score:
  QuALITY .39 (1.7B) / .43 (4B); BAMBOO .49 / .58. All transfers sit far above this, so they use the
  transferred document.
- **ContractNLI is a degenerate baseline at 1.7B.**
  - With the contract, the 1.7B native predicts one class on 492/500 rows (acc .482).
  - Without the contract it scores *higher* (.540), because the "(document omitted)" cue pushes it to the
    majority-ish classes.
  - So "beats A→A on ContractNLI" mostly measures un-degenerating a broken baseline. This is why
    "LONG w/o CNLI" is reported, and why the 1.7→4 pooled long gains are only *suggestive*.
- **Multiple comparisons:**
  - Holm across 6 benchmarks per config; only HellaSwag on 4→8 (HF-dense, KV-dense) survives as a gain.
  - Pooled SHORT/LONG use a benchmark-stratified document bootstrap.
  - Each config was chosen on needle, never on QA.
- **Selection:**
  - Configs were picked on the needle *screen* set and confirmed on the frozen *confirmation* set.
  - 4B→8B finalists were fixed by a rule written before the sweeps finished: best per family on screen
    log p; ties go to the cheaper config.
  - The 4B→8B KVLingo finalist was switched from d200 to d500 when d500 beat d200 on the screen set.
    This decision did not look at any QA or 4→8 number.
- **Needle measures fidelity only.** Natives are 1.00, so needle cannot show a transfer *helping*.
- **Seeds:** one distillation seed per KVLingo config. The base-doc reseed was done for HeteroFold
  base-only only (reproduced).
- **Disjointness:**
  - Mapper fit docs, selection docs and needle haystacks (row ≥200k) are disjoint.
  - When the learned-stage doc length ≠ base length, the learned-stage docs may overlap base-fit docs.
    This is FineWeb-internal, so there is no eval leakage.
- **Fairness:** KVLingo's docs sweep holds steps fixed (400), so more docs = fewer passes per doc.
  HeteroFold base-only uses less data and compute than KVLingo-dense.
- **Retracted earlier claims (see scratchpad):**
  - "position drift explains failures": pos_drift error is flat with position.
  - "base *length* is the lever": it is fit-sample volume/density over long docs.
  - "distillation +.44": vs the best undistilled maps it is +.10–.18.

## Addendum (jobs finishing after this was written)

_Pending at 21:45 UTC: KVLingo-dense d1000 (needle screen), Ridge-dense16k QA on 1.7→4, KVLingo-1k on 4→8,
HeteroFold-dense base-only at stride 8, then fillers (HeteroFold calib-docs sweep, KVLingo rank on the dense base,
KVLingo base-only on the dense base)._
