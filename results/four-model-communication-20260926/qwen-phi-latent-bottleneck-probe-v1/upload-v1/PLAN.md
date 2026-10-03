# Qwen-to-Phi frozen latent bottleneck probe

## Question and status

The completed multisource receiver improved mapped native KL and NLL over the
primary-monotone reference, but missed the predeclared mean-KL-gain gate in both
DEV buckets (KL gain `0.06468` for approximately-256-token prefixes and
`0.03578` for approximately-512-token prefixes, versus `0.10`).  This probe asks
one narrower TRAIN-only question: after holding the accepted sparse token
alignment fixed, does the receiver target remain more linearly predictable from
the uncompressed aligned source features than from the actual trained rank-256
latent?

This is a representation diagnostic over historically exposed TRAIN documents.
It does not evaluate logits, NLL, answers, route quality, or generalization.  It
cannot qualify or promote an adapter, and every quality, qualification, route,
promotion, and winner flag remains false.  A later prospectively frozen receiver
intervention on fresh data is required before any functional claim.

## Frozen inputs

The split and token positions are reused byte-for-byte from the accepted GH200
layer-correspondence audit: 32 FIT documents, 32 inner-SELECTION documents, and
64 OUTER documents, with the same eight `probe_positions` per document.  OUTER
is held out inside this computation but was exposed by prior diagnostics and is
not fresh route validation.

The implementation must bind and revalidate:

- `layer-correspondence-audit-v1/cases-v1.json`, SHA-256
  `25418e12fe9db85542dee547f19d6cdc8f5b75ce8e1797821db2af8d3c68fa6d`.
  Its `qwen3_to_phi3` records provide the exact 128 case IDs, split, full source
  capture binding and geometry, target render geometry, and probe positions.
- `layer-correspondence-audit-v1/multisource-probe-v1/cleanup-retry-v1/sample-manifest-v1.json`,
  SHA-256 `5f1cc87c8c2f3e2916c1152424185cf8ae9a27cfb39f1b8d8b1553853aa13602`.
  The 128 existing remote `samples/*.pt` files contain aligned source samples and
  native Phi target K+V tensors; their accepted physical closure is
  `6928a06eab383bf5dab0e7588885b94099e7b3ffb20ee2a2f2be339c38fe7ec2`.
- The frozen trained multisource endpoint record
  `qwen-phi-multisource-receiver-v1/initialization-retry-v1/retrieved-v1/gh200/run-v1/recipient/training/multisource/endpoint-02048.json`,
  SHA-256 `bb632c20226578310ce8e536bdb1a8a0de55cf8ab0a1e9a60e63debd4f32f58d`.
  It binds the existing 444,817,706-byte checkpoint at SHA-256
  `24cf1dcaae711e80de9e7e2485c03ab7521b8e18ca67f93d6ddcaae3cbd22bd5`.
- The exact adapter/alignment implementations from that run:
  `mesh_adapter.py` SHA-256 `9ecff4481e3e849f7f1992339661f79386681f6d22b87dddf78e727b96182840`,
  `multisource_adapter.py` SHA-256
  `87c4b9305170bc10bea79992e263aed040401c33632fe959f5f11529b80e8d57`,
  and `mesh_rendering.py` SHA-256
  `267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded`.

No source capture, native target cache, tokenizer output, or model parameter is
regenerated.  The source and target models are not loaded.  Existing full Qwen
source capture files are streamed one case at a time; existing audit target
samples supply the regression targets.

## Why the full source capture is required

The saved audit `source` sample is already aggregated onto target positions.
That aggregation discards the individual sparse edges and their eight geometry
features.  The trained adapter instead performs
`encode(full_source) -> per-edge FiLM -> weighted sparse aggregation`; therefore
neither the learned FiLM output nor the actual rank-256 latent can be recovered
exactly from the eight-position aligned sample.  The implementation must load
the frozen endpoint and call its real `encode` and `align_latent` methods using
`mesh_rendering.alignment_plan` reconstructed from the bound full-capture and
target-render geometries.  It then retains only the eight frozen positions.
An encoder-only or post-aggregation proxy is invalid for the primary arm.

## Two primary arms

For every target layer and sampled target position, use the endpoint's frozen
primary map, layer-zero anchor, companion map, normalization buffers, and sparse
alignment plan.

1. **`aligned_trained_latent256` (A).** Load the frozen endpoint on its declared
   FP32 execution basis.  Compute the exact rank-256 value after primary and
   companion encoders, trained FiLM, and row-stochastic sparse aggregation, but
   before the decoder.  Fit a linear kernel ridge predictor from this value to
   the cached native target K and V halves separately.
2. **`aligned_uncompressed_features` (B).** At each source edge, construct the
   exact standardized raw input that the endpoint receives: primary source
   layer plus layer-zero anchor, and the deduplicated companion layer for the 25
   treated targets.  Use the endpoint's frozen normalization buffers.  Apply the
   same sparse edge weights to aggregate these raw blocks to each sampled target
   position, without encoder, decoder, or FiLM parameters.  Fit the same kernel
   ridge predictors to native target K and V.

For the seven untreated targets `[0,1,2,7,8,27,31]`, the companion contribution
must be absent and the endpoint implementation must reproduce that invariant.
Primary, anchor, and companion source IDs must be deduplicated before raw feature
construction.

## Edge-resolution sensitivity and controls

One nongating sensitivity records whether first-order edge-geometry moments add
linear recoverability beyond B.  For B's raw blocks, compute the fixed linear
kernel equivalent to the feature map
`sum_edge weight * raw_edge ⊗ [1, edge_geometry / sqrt(8)]`.  This preserves
weighted raw and raw-times-geometry first moments without materializing the
large tensor-product feature. Different edge multisets can share those moments,
so it is reported as `geometry_moment_uncompressed`, not as an edge-preserving
representation. It is not a third selectable arm and does not change the
primary A-versus-B decision.

The following fixed controls are mandatory:

- FIT-mean target prediction, which defines the held-out R² denominator;
- an aligned layer-zero-anchor-only ridge;
- a within-document one-position rotation of every non-anchor raw block;
- a deterministic, outcome-blind 256-dimensional projection of B. Before any
  target tensor is loaded, create one CPU float64
  `torch.randn((6144,256), generator=torch.Generator().manual_seed(2026100210))
  / sqrt(256)` matrix. Share it across every layer and split; untreated
  4,096-feature layers use its first 4,096 rows. Apply it after the FIT-derived
  centering/block scaling in the fixed primary, anchor, companion block order,
  then use the same trace-scaled ridge formula. This is reported as a
  dimension-matched sensitivity rather than a decision arm; and
- exact replay of the frozen case/split/position inventory and target tensor
  hashes.

These controls do not make the unequal-dimensional comparison causal.  B has
4,096 features for untreated targets and 6,144 for treated targets, while A has
256, with only 256 FIT rows and 512 FIT+SELECTION rows.  The report must include
per-arm Gram trace, eigenvalue spectrum, numerical rank, effective rank
`trace(K)^2 / trace(K^2)`, ridge effective degrees of freedom, condition number
after regularization, and FIT/SELECTION/OUTER scores.  Those values disclose
collinearity, capacity, and interpolation; they are not adaptive gates.

## Fixed fitting and scoring

All feature centering and block scaling use FIT rows only for the inner pass.
Target centering also uses FIT only.  For each arm and target layer, set
`lambda = 0.01 * mean(diagonal(K_fit))`; do not share an absolute lambda across
representations with different trace.  Fit once on 32 FIT documents (256 fixed
positions) and score SELECTION without search.  Then recompute the same
normalization and fixed formula on FIT+SELECTION (64 documents, 512 positions)
and score OUTER exactly once.  K and V are scored separately using equal-weight
article-macro predictive R².  No layer, lambda, arm, or checkpoint is selected.

Use a paired-document bootstrap with 10,000 resamples and seed `2026100209`.
`LATENT_BOTTLENECK_LINEAR_SIGNAL` is reported only if B minus A satisfies every
condition on both SELECTION and OUTER across the 25 treated target layers:

1. mean article-macro R² gain is at least `0.02` separately for K and V;
2. the equal-weight K/V paired-document 95% confidence lower bound is greater
   than zero; and
3. at least 16 of 25 target layers improve strictly on both K and V.

Otherwise the result is `LATENT_BOTTLENECK_LINEAR_SIGNAL_NOT_SUPPORTED`.
Anchor, rotation, matched-dimension, geometry-moment, untreated-layer, and
spectrum results remain descriptive and cannot rescue a failed primary result.

## Interpretation limits

If B exceeds A, the evidence is consistent with target-predictive linear
information surviving the fixed token alignment but being lost by the trained
rank-256 encoder/FiLM latent.  It does not prove rank alone is causal: learned
normalization, encoder orientation, FiLM, optimization, and unequal effective
degrees of freedom remain bundled. A large geometry-moment-minus-B sensitivity
would show that fixed first-order geometry interactions add linear
recoverability and would make a compression-only account incomplete; it would
not establish that arbitrary edge resolution is required.

If A and B are similar, the result does not prove that the architecture has
enough capacity or that more data would solve quality.  If both are weak, it
only says this fixed linear probe finds no residual ceiling after the current
alignment.  Nonlinear information and functional receiver behavior remain
untested.  Under every outcome, the next evidentiary step would be a separately
frozen matched receiver intervention with source-only, physical-zero, shuffled,
and architecture-matched untrained controls on fresh evaluation data.
