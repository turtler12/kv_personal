# Phi→Granite selected-layer comparison v1

Status: **PROSPECTIVE / NOT EXECUTED / BLOCKED ON NATIVE-PRECISION DIAGNOSTIC**

## Question and scope

This study asks one bounded receiver-quality question: under the same target execution domain, initialization data, TRAIN schedule, optimizer, objective, seed, and evaluation cohort, does the frozen `primary_monotone` source-layer map improve Phi→Granite continuation KL/NLL over the current normalized-depth map?

The accepted layer-correspondence audit is representation evidence, not answer-quality evidence. Its outer probe reported mean key R² `0.3830215377` versus `0.3196233834` and mean value R² `0.0307958007` versus `-0.0189110626` for the monotone map versus normalized depth. Those gains motivate this experiment but are not a gate result, quality certificate, or prediction that KL/NLL must improve.

Bind before implementation:

- `../layer-correspondence-audit-v2/retrieved-v1/h100/run-v1/result.json`, SHA256 `da0796c34898813fa484c4404b8759b35366064ea94c03b5938946519e95bc31`;
- `../layer-correspondence-audit-v2/retrieved-v1/h100/run-v1/FROZEN-MAPPINGS.json`, SHA256 `c82a2a38cc185fa40d08a1c0c3fbd1f0d7e8d7a5882f5506f33f38acc80f4ad7`;
- `../layer-correspondence-audit-v2/completion-independent-acceptance-v1.json`, SHA256 `3963d9bbb374266924cf77ba96d521e66565d70bac78439dc9d784aac41fceb2`, verdict `PASS_EXECUTION_VALID_REPRESENTATION_DIAGNOSTIC`.

The frozen treatment map, target layers 0 through 39, is:

```text
[2, 4, 6, 6, 7, 7, 8, 10, 10, 10, 12, 13, 13, 16, 17, 17, 17, 17, 17, 17,
 18, 18, 18, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 22, 22, 22, 29]
```

The control map is the existing normalized-depth mapping:

```text
[0, 1, 2, 2, 3, 4, 5, 6, 6, 7, 8, 9, 10, 10, 11, 12, 13, 14, 14, 15,
 16, 17, 17, 18, 19, 20, 21, 21, 22, 23, 24, 25, 25, 26, 27, 28, 29, 29, 30, 31]
```

## Target execution domain prerequisite

Do not freeze or launch the adapter protocol until `../granite-native-precision-diagnostic-v1` completes and receives independent execution acceptance. The comparison must use exactly one Granite load domain for both arms and every native reference; it must never choose a domain from adapter outcomes.

Choose the domain using only the precision diagnostic's execution-validity evidence:

1. Use direct `BF16 checkpoint load → FP32 execution` if both deterministic repeats are finite, preserve the bound BF16 coefficients under BF16-to-FP32 conversion, have identical within-domain logits/greedy traces, and close with strict-zero cleanup.
2. Otherwise, use historical `FP16 checkpoint load → FP32 execution` only if that domain independently satisfies the same determinism, finite-state, trace, and cleanup conditions.
3. If neither domain is valid, classify the proposed study `BLOCKED_INVALID_TARGET_EXECUTION_DOMAIN`; do not train.

The measured sign of native NLL, token differences between domains, or anticipated adapter performance must not select the domain. Record the chosen domain and rejected branch before adapter initialization. This prerequisite keeps load precision from becoming an unplanned third treatment.

## Matched arms and fair initialization

Train exactly two arms:

- `normalized_depth`: the current 40-entry control map;
- `primary_monotone`: the frozen audit map above.

The existing normalized-depth checkpoint is not a valid parent for this contrast. `PositionAwareAdapter.features` concatenates `source[selected[target_layer]]` with source layer 0, while initialization fits normalization and decoder coefficients for that exact feature identity. Reusing depth-trained weights under a changed `selected` buffer would give the treatment arm coefficients and normalization learned for different source layers.

Instead, construct both adapters from the same code, dimensions (`32×6144 → 40×2048`, rank 256, residual rank 64), parameter initialization seed, dtype, and initial RNG state. Set each arm's immutable layer map before initialization. Use the same fixed 16 TRAIN-only initialization cases and target-prefix teachers in the chosen execution domain. Run the same reviewed FP64 ridge initializer independently for each arm, with identical row selection, ridge, and solver gates. The arm-specific normalization and decoder solution are necessary consequences of the layer-map treatment; all other parameter initialization, architecture, position features, and solver settings must match. Persist initialization evidence for every target layer and prove both arms have identical parameter names, shapes, count, and trainability.

Do not copy weights between arms, warm-start from a prior endpoint, resume optimizer state, or adapt the mapping during training.

## TRAIN schedule

Reuse the accepted 2,048 unique Phi→Granite TRAIN cases, physical source captures, and exact one-pass order from `../phi-granite-pure-kl-coverage-v1`. Do not recapture or reorder them. Reset the same fresh AdamW state and RNG before each arm. Each arm receives exactly 2,048 updates with the unchanged pure-KL objective, learning rate `1e-5`, epsilon `1e-6`, weight decay `0.01`, `foreach=false`, and clip norm `1.0`.

The only intended arm difference is the frozen source-layer map and the initialization values necessarily produced from that map. Require exact first-update input/order parity, exact 2,048-update inventories, equal teacher-forward counts, identical target labels, and matched resource barriers. Freeze both endpoints and deallocate both optimizers before any comparison evaluation begins. No intermediate checkpoint is evaluated or selected.

## Fresh evaluation cohort

Prepare 64 new public natural-text cases outcome-blind: 32 in each established Granite prefix bucket, with eight cases per TRAIN-derived Granite prefix-token quartile in each bucket. Article identities must be disjoint from every prior TRAIN, audit, fit, DEV, held-out, and active-study exposure. Bind IDs, renders, target IDs, quartile cuts, wrong-source derangement, and all exclusion receipts before training.

Evaluate the two frozen endpoints in fixed declared order on all 64 cases. The fresh cohort is read exactly once after both endpoints are frozen. It cannot change the layer map, initialization, objective, update count, checkpoint, threshold, or target execution domain.

For each arm and direction record the same 64-token native-reference and mapped measurements used by the accepted Phi→Granite studies:

- mapped NLL minus native NLL and full `KL(P_native || P_mapped)`;
- native full-prefix versus cached parity with raw failure flags retained;
- physical pre-adapter zero, shuffled-source, and frozen-untrained-mapper controls;
- source-only suffix trace, unchanged target IDs, endpoint identity, and frozen before/after manifests.

Controls are constructed per arm with the same layer map and copied normalization contract. Never feed a native target prefix cache to a mapped arm. Preserve all rows even if deterministic native parity fails; parity failure makes the corresponding gate false and is not a reason to rerun or replace cases.

## Prospective decision rules

The primary contrast is `normalized_depth − primary_monotone` for KL and `primary_monotone − normalized_depth` for mapped NLL. Apply the following conjunctively in **each** 32-case prefix bucket:

- mean KL gain at least `0.10`;
- at least `20/32` cases have strictly lower KL under `primary_monotone`;
- mean mapped-NLL degradation no greater than `0.05`;
- at most `8/32` cases have mapped-NLL degradation greater than `0.10`;
- at least `20/32` `primary_monotone` cases beat physical-zero, shuffled-source, and frozen-untrained controls on both KL and NLL;
- native parity passes `32/32` under the frozen parity contract.

Report the unchanged absolute references—mean mapped-NLL gap at most `0.02` and mean native KL at most `0.02`—separately for both arms and buckets. They remain descriptive and are not relaxed or relabeled.

Classify prospectively:

- `SELECTED_LAYER_RECEIVER_QUALITY_SUPPORTED` only if every relative gate passes in both buckets;
- `SELECTED_LAYER_HARMFUL_TRADEOFF` only if the KL-gain and paired-KL gates pass in both buckets while at least one NLL-preservation gate fails;
- `SELECTED_LAYER_RECEIVER_QUALITY_NOT_SUPPORTED` for every other valid result;
- `INVALID_EXECUTION` for missing inventory, lineage, finite-state, parity, source-only, freeze-order, cleanup, or lifecycle evidence.

The representation probe and receiver-quality decision remain separate in every report. A supported result would show that the predeclared map improves this matched continuation metric on fresh cases; it would not prove general factual-answer quality, a globally optimal layer map, or production readiness. A negative result would reject this map intervention under the fixed budget; it would not prove that layer correspondence, rank, token alignment, or recipient representations are universally adequate.

Every artifact must set `quality_certified`, `qualification_allowed`, `route_qualified`, `winner_selected`, and `promotion_allowed` to `false`. No deployment, route promotion, or further DEV selection is authorized by this plan.

