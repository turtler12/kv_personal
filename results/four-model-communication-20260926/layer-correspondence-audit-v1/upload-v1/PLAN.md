# All-Layer Correspondence Audit v1

Status: **PROSPECTIVE / NOT EXECUTED**

This audit measures native cache representation correspondence for Qwen3→Phi3 and Phi3→Granite. It does not train or evaluate a communication adapter, alter a running study, certify output quality, qualify a route, select a production checkpoint, or authorize promotion. Correlation and held-out linear predictability are representation diagnostics; neither implies lower continuation KL/NLL or better generated text.

The centered-kernel alignment metric follows Kornblith et al., [Similarity of Neural Network Representations Revisited](https://proceedings.mlr.press/v97/kornblith19a.html).

## Frozen TRAIN-only cohorts

`cases-v1.json` binds 128 original TRAIN articles per edge. Each edge is balanced over two prefix buckets and four target-tokenizer prefix quartiles. Every bucket/quartile stratum contributes:

- 4 cases to `fit` (32 total);
- 4 different cases to inner `selection` (32 total); and
- 8 different cases to outer `validation` (64 total).

Qwen3→Phi3 is selected outcome-blind from the original natural-scale 2,048 TRAIN cohort. Phi3→Granite uses all 128 original TRAIN cases. Audit splits are fixed by seed `2026100115`. Articles are disjoint across splits within each edge.

These cases have already been exposed to their edge's trained adapter. Outer validation is held out only from this probe's fitting and mapping selection. It is not fresh route-generalization data and cannot support a quality claim.

For every case the artifact freezes the original raw case, exact source-capture binding and shape, source/target native prefix IDs, complete rendering geometry and digest, 128 deterministic regular target-token positions for CKA, and 8 deterministic positions for the kernel-ridge probe. Source captures are read in place from their accepted remote studies; no tensor is uploaded or recaptured.

## Runtime construction

Run the two edges independently on their authorized server. Load only the frozen target model; the source model is unnecessary because its native content capture already exists. Re-render the raw case with the bound tokenizer, require byte-identical prefix IDs and geometry, hash-check the source tensor file, and validate its source-only prefill proof.

Generate one native target prefix cache with the existing `prefix_cache` path, require its native-prefix trace, and convert it with `mesh_architectures.cache_to_content`. Use the frozen semantic `alignment_plan` to align every source layer to target-token positions. Split each content width exactly in half into pre-RoPE key and value channels. Parameter manifests before/after must be identical and finite; no adapter or optimizer may be loaded.

## Primary conditional kernel-ridge mapping

For each source-layer/target-layer pair, use the 8 frozen probe positions per case. The candidate feature is the aligned candidate source layer concatenated with aligned source layer 0, matching the current adapter's anchored layer input. The baseline feature is source layer 0 alone. The input is combined source K+V, exactly as in the current adapter encoder; cross-channel prediction is allowed. Score target K and target V separately with equal weight. This is not a K-only-to-K-only or V-only-to-V-only experiment. Candidate layer 0 is duplicated to match current features; trace-scaled regularization makes this equivalent to the anchor-only prediction.

Fit feature centering/scaling and target centering on the 32 `fit` cases only. Predictive R² uses the fit-mean baseline (1 minus residual energy divided by observed energy relative to the FIT mean), not the validation mean. Compute this per article and macro-average articles; also retain pooled descriptive scores. Fit linear kernel ridge with `lambda = 0.01 * mean(diagonal(train_Gram))`. Evaluate each pair on the 32 inner `selection` cases. The selection score is the mean of key and value held-out R² minus the corresponding anchor-only R². The anchor-only term is constant for a target layer but must be recorded for interpretation and replay.

Using selection scores only, freeze before outer validation:

1. an independent best source layer for each target layer; and
2. the primary nondecreasing mapping chosen by dynamic programming, without forced endpoint assignments. Independent argmax is secondary. Both use deterministic lowest-index tie breaks.

Also record the current fixed mapping `round(target_layer * (source_layers-1)/(target_layers-1))`. After freezing maps, refit each chosen pair on the combined 64 `fit + selection` cases using normalization derived only from those 64, then evaluate the 64 outer-validation cases once. Report key/value R², anchor-only R², conditional deltas, mean across target layers and paired-article bootstrap intervals, per-layer values, and fixed-versus-selected differences. No threshold is a route gate.

## Descriptive CKA

At the 128 frozen regular positions per document, compute centered linear CKA separately for keys, values, and anchored K+V features. Each document contributes equally: compute per-document matrices first, then average within a split. Save bound source/target sampled tensors remotely so every score can be replayed. Ordinary centered linear CKA is biased in high feature dimensions and is descriptive only. Report a fixed within-document token-permutation null (seed 2026100117), raw and null-subtracted scores. The joint descriptive score balances K and V blocks by their document RMS before concatenating the layer-zero anchor; source0 appears as row0. No CKA score is a quality gate.

On inner selection only, freeze independent-argmax and nondecreasing (no forced endpoints) CKA mappings using the equally weighted mean of K and V CKA before reading outer CKA scores. Compare both with the current fixed mapping. CKA mapping is descriptive and independent of the primary kernel-ridge mapping.

## Interpretation

Higher outer conditional ridge predictability for a new map than the fixed map is evidence that fixed layer selection discards native-cache information that is linearly available from another source layer. Agreement across ridge, key/value CKA, buckets, and both edges strengthens that representation-level observation. It still does not establish an output-quality improvement.

No outer improvement argues against hard source-layer selection as the immediate bottleneck under this probe. It does not establish that rank-256 compression, row-stochastic token alignment, optimization, or data coverage is adequate.

All artifacts must set `quality_certified`, `qualification_allowed`, `route_qualified`, `winner_selected`, and `promotion_allowed` to false. The audit must preserve the original experiments and publish failure evidence if capture, rendering, trace, finite-value, frozen-model, cleanup, or split-freeze checks fail.
