# Qwen3 → Granite fixed repeat-pass diagnostic

Status: **prospective design only**. This document does not select a cohort, read a tensor, authorize a model forward, qualify a route, or approve GPU execution. Every artifact must keep `quality_certified`, `qualification_allowed`, `route_qualified`, `promotion_allowed`, and `winner_selected` false.

## Question and evidence boundary

Test one fixed additional pure-KL pass over the exact accepted 960-case TRAIN schedule, starting from the independently accepted step-1,536 endpoint and ending at step 2,496. The accepted TRAIN diagnostic still has substantial residual mismatch at step 1,536: mean mapped-native KL is `0.5064654564` and `0.5494030137`, and mean native-relative NLL delta is `0.1045171209` and `0.2416007183`, for the approximately-256 and approximately-512 buckets. All 64 paired TRAIN KL values improved from step 576. On the separately accepted held-out DEV cohort, step 1,536 also improved every frozen relative gate, while mean KL remained `0.7225689217` and `0.6972990627` and mean NLL delta remained `0.2250917088` and `0.3267475162`.

These observations are consistent with incomplete optimization, but do not prove it. The intervention bundles repeated exposure, 960 additional updates, the same fixed order, and a fresh optimizer reset. It does not isolate duration, optimizer state, curriculum, coverage, memorization, or architecture. Improvement on a newly frozen DEV cohort would support this fixed intervention only; it would not certify quality or establish a mechanism.

## Immutable starting state and training intervention

Use only the accepted step-1,536 checkpoint: 278,287,737 bytes, SHA-256 `c93b2718ce7fe98ff2cfaaccff768fb31ab316e6dd058bd376b1e128f6c4e27f`. Bind its accepted training result, physical closure, independent acceptance, checkpoint metadata, frozen endpoint receipt, accepted capture result/physical closure/acceptance, exact 960-case cases file, and accepted source combined manifest listed in `prospective-inputs-v1.json`.

Train exactly 960 updates, one update for each accepted TRAIN case, in the exact accepted order with schedule digest `d015c4ba5e8a7ba66032ac9854c384211aebdf4f15640afefdbcac63508fd7a5`. Preserve runtime seed `2026100222`, normalized-depth mapping, `PositionAwareAdapter(36,2048,40,2048)`, rank 256, residual rank 64, FiLM, layer-zero anchor, source alignment, precision, 64 scored continuation tokens, and pure KL(native‖mapped). Use a fresh AdamW state with LR `1e-5`, epsilon `1e-6`, betas `(0.9,0.999)`, weight decay `0.01`, `foreach=false`, and gradient clipping `1.0`. Optimizer state was not saved, so reset is mandatory and is part of the intervention. No sweep, early stopping, intermediate checkpoint selection, reordered pass, or adaptive follow-up is allowed. Save only endpoint 2,496.

The 960 accepted Qwen source caches are historical scientific inputs. Validate their accepted metadata and current lstat identities before and after each load; do not copy or hash their bytes. Preserve exact source-only recipient execution, cached-suffix receiver proofs, positive adapter/cache gradients, target-model invariance, and strict-zero cleanup.

## New held-out cohort before training

Before any new training value is read, freeze one **new** 64-case DEV cohort. It must contain 32 cases per prefix bucket and eight cases per `(prefix_bucket, Granite-prefix quartile)` stratum, with unique case and article identities. Selection is CPU-only, outcome-blind, DEV-first, and deterministic under selection seed `2026100305`, using the already pinned corpus, tokenizers, renderers, reference quartile definitions, and length rules. A separately reviewed executable must define the exact ordering rule before selection.

The exposure closure must union every recorded TRAIN, DEV, fit, calibration, diagnostic, capture, training, and evaluation article identity available at freeze time. It must explicitly include the accepted Qwen coverage-960 TRAIN/DEV cases, the reused TRAIN-fit64 diagnostic cases, the earlier Qwen held-out cohorts, the accepted selected-layer H cohort, and the accepted cache-supervision H fresh cohort bound in `prospective-inputs-v1.json`. Previously evaluated DEV examples may not be reused, trained on, filtered, or consulted for selection. Any insufficient stratum stops the study; no fallback, resizing, replacement, or gate change is allowed.

After independent cohort acceptance, capture exactly 64 fresh Qwen prefix tensors for these DEV cases using the accepted source-only capture path. No Granite forward, continuation score, or model outcome is permitted during source capture.

## Frozen evaluations

Evaluate candidates in fixed order: accepted endpoint 1,536, then repeat-pass endpoint 2,496.

### New DEV64 primary comparison

Freeze 64 shared Granite native-full references after endpoint 2,496 is independently accepted and before either candidate is loaded. Both candidates must use the identical cases, source tensors, target IDs, donor plan, references, and scorer. Each case has exactly five arms:

1. `native_cached` parity;
2. `mapped_correct_source`;
3. `physical_source_zero` before the adapter;
4. `within_bucket_wrong_source`, frozen cyclic next-case donor within the same bucket, resampled to recipient source-token count and aligned with recipient geometry;
5. the accepted normalized-depth `seeded_untrained` control.

All mapped and control arms forward zero recipient prefix tokens and score exactly the frozen 64 continuation targets through cached suffix execution. Require all 32 native parity passes per bucket with KL at most `1e-5`, absolute NLL delta at most `1e-4`, and 64/64 argmax matches per case.

Retain the accepted Qwen per-bucket relative gates unchanged: mean mapped-native KL gain at least `0.10`; at least 20/32 strict paired KL improvements; candidate mean NLL degradation at most `0.05`; at most eight cases with NLL degradation above `0.10`; at least 20/32 candidate cases beating all three source/control arms; and 32/32 native parity passes. Keep mean mapped-native KL and mean NLL delta at most `0.02` as descriptive absolute references. No aggregate may override a bucket, parity, provenance, physical, or cleanup failure. Passing supports only this fixed repeat-pass intervention; every qualification flag remains false.

### Reused TRAIN-fit64 descriptive comparison

Reuse the independently accepted, outcome-blind TRAIN-fit64 case selection and accepted source tensors. Do not select another TRAIN subset. Existing source tensors and accepted native references are stat-only historical inputs with no content rehash or transfer. Compare endpoints 1,536 and 2,496 with the same cases, donors, target IDs, five arms, parity rules, and scorer. Report bucket/quartile means, paired KL/NLL changes, control-win counts, and the unchanged absolute `0.02` references. Classification is execution-only and unqualified; TRAIN results cannot qualify the route or replace the new DEV64 comparison.

Interpret the joint pattern prospectively: improvement on TRAIN and new DEV supports additional fixed duration; TRAIN improvement with flat/worse DEV is consistent with increasing fit/generalization pressure; a plateau on both is consistent with an objective, representation, or optimization limit. None identifies a cause.

## Resource, storage, and lifecycle bounds

Reuse the accepted GH200 helper stack and lifecycle code through narrow study-specific wrappers only where immutable predecessor schemas require them. Add no dependency or new framework.

Use the original GH200 UUID and lock with an empty external-owner baseline, strict resource admission, process-group reap, inner cleanup margin, before/after frozen model and checkpoint manifests, and strict-zero success/failure evidence. Bound phases independently: source capture outer/inner `900/780` seconds; training `3600/3480`; combined TRAIN64+DEV64 evaluation `2400/2280`. Expected active GPU time is about 1,800 seconds from accepted timings; the sum of hard outer bounds is 6,900 seconds. No phase may begin without the preceding independent acceptance.

Historical tensors and checkpoints are regular nonsymlinks checked by accepted content bindings plus before/after lstat identity only: zero historical content hashes, copies, or transport. New source tensors, endpoint 2,496, and new native references receive a producer content binding at finalization and exactly one independent physical-verification hash after all metadata validates. Keep at least 30 GiB free-disk reserve and the accepted GPU/host/RSS ceilings.

## Stop conditions

Stop on any changed binding, exposure ambiguity, unavailable stratum, render/token mismatch, historical stat drift, parity/provenance failure, model or checkpoint mutation, resource breach, timeout, nonfinite value, cleanup failure, or lock/service-owner change. Do not use the result to alter cases, order, optimizer, objective, gates, or a later run. This plan authorizes no selection, payload, remote action, or GPU execution.
