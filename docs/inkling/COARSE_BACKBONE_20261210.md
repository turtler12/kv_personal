# Full-position residual from a native shallow and compact Small backbone

The S5 candidate improves held-out cache/readout metrics over its frozen S5 parent and a compact-feature-ablated control. It has **not yet established downstream answer quality or end-to-end speed**, and its readout error remains above the stronger S11 parent.

| Same 32 calibration documents and 56 bank/rank cells | Readout NMSE ↓ | Key NMSE ↓ | Value NMSE ↓ | Exact attention top-position agreement ↑ |
|---|---:|---:|---:|---:|
| Frozen native-query-calibrated S5 parent | .114856 | .609423 | .667690 | 58.46% |
| S5 plus compact-input-ablated residual, scale .5 | .104873 | .501772 | .639300 | 59.52% |
| S5 plus full coarse residual, scale .5 | **.103400** | **.488820** | **.636567** | **59.67%** |
| Frozen native-query-calibrated S11 reference | .085752 | .374576 | .536055 | 68.98% |

These are native-query diagnostics, not benchmark accuracy. Top-position agreement compares the highest-attended **original prefix** position, conditional on examining prefix attention. Calibration selected the residual scale from `.25, .5, 1`; independent development answers are still required.

## Inference data flow

1. Run the frozen S5 parent on every original prefix position, retaining its existing native opening, tail, local caches and convolution policy. The S5 development parent includes the existing `native-local4-conv` policy.
2. Separately run genuine full-depth Small on the fixed opening plus last eight tokens of each block of 64. This is a deterministic compressed input; no question or learned selector chooses its positions.
3. At original position `i`, find the most recent kept position `a <= i`. For each later global KV head, form 801 features: native shallow K/V at `i` (256), same-cell compact late K/V at `a` (256), compact-minus-original shallow K/V drift at `a` (256), a frozen 32-dimensional projection of current/previous Mini token embeddings, and an intercept.
4. A learned linear residual predicts 256 K/V coordinates. Add it to the frozen parent prediction and cast once to BF16. Every original token retains a cache entry at its original position. Earlier exact global banks, native opening and all local/convolution state stay unchanged.

The drift is zero before the first non-opening compact anchor, avoiding dependence on short-prefill versus full-prefix rounding in the separately protected opening. The compact feature at `a` is causal: later compact tokens cannot affect position `i`.

The original full-depth Small's late K/V and native readouts are **training targets only**. Inference consumes shallow full-position states and full-depth **compressed-input** states. A regression test alters all original full-depth teacher labels and verifies that inference features remain unchanged.

## Training and controls

- Frozen parent: `head-mixed-values-5`, the native-query K-refit/V-refit checkpoint, not the earlier mixed ridge.
- Data: the pinned 160-document collection, 128 fit and 32 calibration; no development or official answers enter fitting.
- Fit 256 uniformly spaced non-opening positions per fit document, with equal document weighting and diagonal-scaled ridge `.2`.
- S5 residual: 11,483,136 learned parameters. The compact-ablated sibling uses identical rows and regularization; all compact late-K/V and drift input columns are removed while shallow and lexical features remain.
- Validate K/V errors on every prefix row and readouts on the last two captured positions in each verified question/teacher-forced-answer category. Categories and TP ranks receive equal weight. Native kernel replay is checked before accepting the readout comparisons.
- Nominate only if readout NMSE beats both parent and best ablated control by at least 1%, without increasing combined K/V NMSE. S5 passes this diagnostic gate at scale `.5`; this is insufficient to claim answer retention.

## Artifacts and verification

Training source: `scripts/inkling_coarse_backbone_fit.py`; causal feature/runtime arithmetic: `kvt_vllm/inkling_coarse_backbone.py`; matched S11 scoring: `scripts/inkling_coarse_backbone_reference.py`; development publication: `scripts/inkling_coarse_backbone_overlay.py`.

The publication script starts from the exact frozen parent cache and verifies hashes of every protected tensor, including the opening of changed global tensors. It preserves original prompt IDs, positions, generation budgets and the parent's convolution policy.

Inkling artifact roots:

- `/home/ubuntu/quality-hillclimb-20261210/candidates/coarse-backbone-s5-v1/`
- `/home/ubuntu/quality-hillclimb-20261210/coarse-backbone-dev12/`
- `/home/ubuntu/quality-hillclimb-20261210/coarse-s11-reference.json`

Cloud copies use the same suffixes beneath `r2:onetriangle-research/inkling-2/mini-to-small/quality-hillclimb-20261210/`; rely on the run's archive verification receipt before claiming that a copy is verified. An analogous S11 residual is a separate candidate and cannot inherit the S5 scores.

### Compact-free matched residual screening

The S11 full coarse arm misses the predeclared incremental 1% readout gate
against its matched ablation (0.090276 vs 0.091175, a 0.985% improvement).
Its original checkpoint remains un-nominated. The ablated arm nevertheless
improves its own S11 parent by 8.87% on the 32 calibration documents. We therefore
stage it as a separately declared parent-improvement development screen, using
the already selected alpha 0.5. This is calibration evidence, not an answer score.

`--ablated --parent-improvement-screen` verifies >1% readout improvement against
the frozen parent and exact zeros in every compact-input weight column. It never
loads compact Small tensors. Its only inputs are the existing native shallow K/V
and Mini token embeddings, so it requires no additional compact-model prefill.
The full 801-column FP32 multiply retains the calibration arithmetic with the
unused columns set to zero; a regression test proves byte-identical predictions
against the original full design with those zero weights. All local/convolution
states, native opening, original positions and generation budgets stay pinned to
the corresponding parent. The recipe records the original nomination outcome
and explicitly labels this provisional screen. S11 is staged before S5.
