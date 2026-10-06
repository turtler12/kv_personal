# Qwen3 → Granite matched fresh-coverage continuation

Status: **prospective design only**. This document authorizes no data selection, tensor read, payload build, upload, remote action, model forward, or GPU execution. Every artifact must keep `quality_certified`, `qualification_allowed`, `route_qualified`, `promotion_allowed`, and `winner_selected` false.

## Question and evidence boundary

Test whether 960 updates on 960 newly exposed, article-disjoint WikiText TRAIN cases improve held-out Qwen3 → Granite cache translation more than 960 repeated updates on the accepted coverage-960 TRAIN cases. Both arms start from the exact independently accepted step-1,536 endpoint and preserve the same optimizer, update count, seed, architecture, mapping, objective, precision, and scored-token count. The accepted step-2,496 repeat-pass endpoint is the fixed matched control and will not be retrained.

The accepted bridge comparison motivates this intervention. On the same prior DEV64, step 576 → 1,536 produced mean mapped-native KL gains of `0.10415197908878326` and `0.15000426955521107`, while the repeated step 1,536 → 2,496 pass produced only `0.030564050190150738` and `0.029041755944490433` and failed the frozen `0.10` mean-gain gate in both prefix buckets. The repeated endpoint nevertheless improved all 64 reused TRAIN-fit cases, with bucket gains `0.11542844260111451` and `0.11701509496197104`. This pattern supports a prospective coverage-versus-repeat comparison; it does not identify memorization, data coverage, optimization, architecture, or any causal mechanism.

The treatment is the fixed fresh-coverage policy below. Because the fresh TRAIN pool is not forced into the old quartile-balanced allocation or old execution order, the intervention bundles new examples with its prospectively fixed natural quartile mix and hash order. It does not isolate article novelty from those composition and order differences. Passing supports only this fixed intervention on one newly frozen cohort. It cannot certify route quality, establish a causal mechanism, or justify selection on the new DEV outcomes.

## Immutable matched arms

Start the treatment from the accepted step-1,536 checkpoint at `/home/ubuntu/model-mesh-20260926/qwen-granite-coverage-960-v1/training-v1/attempt-v1/run-v1/training/adapter-endpoint-01536.pt`, 278,287,737 bytes, SHA-256 `c93b2718ce7fe98ff2cfaaccff768fb31ab316e6dd058bd376b1e128f6c4e27f`. Bind its accepted training result, physical closure, independent acceptance, endpoint metadata, and endpoint-frozen receipt listed in `prospective-inputs-v1.json`.

The control is the already accepted repeat-pass endpoint at step 2,496, checkpoint SHA-256 `0ef6a3641d91d73a0996b6332ab809af9b7fd07f4a580ad3fc67c1f4a7d6eb2f`. It started from the same accepted step-1,536 checkpoint and used exactly 960 updates, a fresh AdamW state, runtime seed `2026100222`, normalized-depth mapping, `PositionAwareAdapter(36,2048,40,2048)`, rank 256, residual rank 64, FiLM, layer-zero anchor, source alignment, FP32 adapter/source execution, 64 scored continuation tokens, and pure `KL(P_native || P_mapped)`. Its optimizer was AdamW with LR `1e-5`, epsilon `1e-6`, betas `(0.9,0.999)`, weight decay `0.01`, `foreach=false`, and gradient clipping `1.0`.

The treatment must use those exact settings and exactly 960 updates, one per new TRAIN case in the frozen order. It receives a fresh empty AdamW state and saves only one endpoint labeled `fresh_coverage_endpoint_02496`. No sweep, early stop, intermediate checkpoint, changed schedule, optimizer-state resume, adaptive retry, or control retraining is allowed. The accepted repeat endpoint remains an immutable historical checkpoint and matched control.

## Availability audit and deterministic cohort freeze

Before any selection, capture, training, or model outcome is read, run one independently reviewed CPU-only metadata audit over the pinned WikiText corpus, tokenizers, renderers, prefix rules, quartile definitions, and the complete current exposure registry. The audit selects no cases. It freezes the exact dependency hashes and exposure union plus **separate** eligible inventories and per-bucket/per-quartile counts for WikiText `split="dev"` / `study_split="candidate_validation"` and WikiText `split="train"` / `study_split="training"`. The later selector must consume those accepted snapshots byte-for-byte. The audit must fail closed on a symlink, malformed or unknown identity field, empty exposure source, changed dependency, duplicate case/article identity, render mismatch, split mismatch, or incomplete recorded-exposure closure. It must union all recorded TRAIN, DEV, fit, calibration, diagnostic, capture, training, and evaluation identities through freeze time, including both accepted repeat-pass cohorts and every accepted H-study cohort. No exposure source may be removed to make counts feasible.

The stopped availability evidence concerns only the WikiText TRAIN inventory: it recorded 125 eligible long-prefix first-quartile TRAIN articles before the accepted coverage-960 TRAIN consumed 120. It does not establish scarcity in the distinct WikiText DEV inventory and cannot justify changing the accepted balanced DEV design. This plan therefore keeps balanced DEV strata while fixing natural-quartile TRAIN selection prospectively:

1. Use selection seed `2026100307`.
2. Enumerate eligible rendered candidates separately from WikiText DEV and TRAIN under the exact accepted identity, tokenizer, renderer, prefix-bucket, quartile, and continuation rules. Never merge or substitute the two corpus splits.
3. Freeze DEV first from `split="dev"`, with `study_split="candidate_validation"`, processing buckets in fixed order `approximately-256`, then `approximately-512`, and quartiles in fixed order `q1`, `q2`, `q3`, `q4`. Within each `(bucket, quartile)` stratum, order candidates by ascending `(sha256('2026100307:dev:' + case_id), case_id)` and accept the first eight whose case and article identities are globally unused. Freeze exactly eight per stratum, 32 per bucket, 64 total. If any DEV stratum has fewer than eight, stop without fallback.
4. Add all frozen DEV case and article identities to the global exclusion set and remove them from the eligible TRAIN inventory before considering TRAIN.
5. Freeze TRAIN only from `split="train"`, with `study_split="training"`. Process the same fixed bucket order. Within each prefix bucket, order eligible candidates by ascending `(sha256('2026100307:train:' + case_id), case_id)`, scan once, and accept the first 480 candidates whose case and article identities are globally unused. Freeze exactly 480 per bucket, 960 total, with natural quartile composition recorded descriptively and no per-quartile minimum.
6. Freeze TRAIN execution order by ascending `(sha256('2026100307:training-order:' + case_id), case_id)` and assign steps 1–960.
7. Freeze the DEV within-bucket wrong-source donor as the cyclic next case in frozen bucket order. Every donor must have a distinct case and article identity and use the accepted recipient-geometry resampling rule.

DEV balance preserves the accepted eight-per-quartile coverage for evaluation, while the natural TRAIN quartile counts avoid making the nearly exhausted TRAIN first quartile an artificial bottleneck. Relative comparison gates remain predeclared per 32-case prefix bucket. DEV quartile summaries use eight cases each; TRAIN quartile composition is descriptive and cannot override either bucket. If any DEV stratum has fewer than eight or either TRAIN bucket has fewer than 480 after DEV exclusions, stop without fallback. The audit and selection are single-shot and outcome-blind; they may use metadata and hashes only and may not read tensors, model outputs, losses, correctness, or any previous per-case measurement.

After independent acceptance of both frozen splits, capture exactly 1,024 new Qwen source tensors once, source-only: DEV64 first, then TRAIN960. TRAIN must consume an operative manifest containing exactly the frozen TRAIN960 and excluding every DEV path and tensor value. DEV tensors and outcomes remain unavailable to training.

## Training and contemporaneous evaluation

Train the treatment once from the accepted step-1,536 checkpoint. Preserve source-only recipient execution, cached-suffix proofs, positive finite adapter/cache gradients, target-model invariance, exact update order, historical-initializer stat identity, resource controls, and strict-zero cleanup. Compute Granite teacher logits online for each TRAIN update and persist no TRAIN native logits.

Only after the treatment endpoint is independently accepted, create and freeze 64 new Granite native-full references for the new DEV64 before either candidate is loaded. Evaluate candidates in fixed order: accepted `repeat_pass_endpoint_02496`, then `fresh_coverage_endpoint_02496`. Both candidates use the identical new cases, frozen order, source tensors, target IDs, donor plan, native references, and scorer. This is a contemporaneous 128-row comparison on a wholly new cohort; the older repeat DEV64 is evidence and an exposure exclusion, never a selection input or primary evaluation cohort.

Every row has exactly five arms: `native_cached`, `mapped_correct_source`, `physical_source_zero`, `within_bucket_wrong_source`, and the accepted normalized-depth `seeded_untrained` control. Require physical pre-adapter zero, correct-geometry donor resampling, zero recipient prefix tokens forwarded in mapped/control arms, cached-suffix-only execution, immutable model/checkpoint identities, and exact 64-token scoring. Native parity must pass on every case for both candidates: KL at most `1e-5`, absolute NLL delta at most `1e-4`, and 64/64 argmax matches.

Replay the accepted gates independently in both 32-case prefix buckets, with repeat endpoint as control and fresh-coverage endpoint as candidate:

1. mean `KL_repeat2496 - KL_fresh2496 >= 0.10`;
2. at least 20/32 strict paired KL improvements;
3. mean fresh-minus-repeat native-relative NLL degradation at most `0.05`;
4. at most 8/32 cases with native-relative NLL degradation above `0.10`;
5. fresh endpoint strictly beats physical-zero, wrong-source, and seeded-untrained in both KL and NLL on at least 20/32 cases;
6. native parity passes 32/32 for both candidates.

Report mean mapped-native KL and mean native-relative NLL delta at most `0.02` separately as descriptive absolute references. Report DEV quartile summaries using the fixed eight cases per stratum and TRAIN composition summaries using its frozen natural quartile counts. Neither has a quartile gate, and no aggregate may override a bucket result. A relative pass with an absolute miss remains unqualified evidence. All five qualification flags and `mechanism_identified` remain false regardless of outcome.

## Resource, storage, authorization, and lifecycle bounds

Reuse the accepted GH200 UUID, lock, empty external-owner baseline, deterministic settings, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, disabled TF32, allocator/process/RSS/host ceilings, process-group reap, preservation of unrelated services, and strict-zero cleanup. Each phase requires a new admission and independent readiness review. Hard outer/inner time bounds are capture `3600/3480` seconds, treatment training `3600/3480`, and 128-row evaluation `1800/1680`. The accepted measurements supporting these bounds are about 530 seconds for 1,024 captures, about 960–967 seconds for 960 updates, and about 462 seconds for 256 evaluation rows.

The accepted same-sized study bounded total newly serialized tensors at 138,471,398,138 bytes and required minimum free space of 170,683,652,858 bytes, exactly preserving a separate 30 GiB (32,212,254,720-byte) reserve. Reuse those conservative bounds for 1,024 new source tensors, 64 new native references, and one new endpoint. Admission must measure at least 170,683,652,858 free bytes before new tensor production; it may not count historical checkpoints or tensors as newly serialized. If exact frozen token geometry yields a larger bound, use the larger bound plus the same reserve or stop.

Historical checkpoints, metadata-bound tensors, and the accepted control are stat/manifest crosslinks only: current O_NOFOLLOW same-file-descriptor stat brackets around each load, zero new content hashes, zero copies, and zero transport. Newly produced tensors receive producer hashes at finalization and one bounded independent physical-verification hash only after all metadata validates.

The existing user upload authorization bound in `prospective-inputs-v1.json` covers task experiment code, configuration, evaluation files, and execution on the two approved Ubuntu hosts under `/home/ubuntu/model-mesh-20260926/`, with existing services preserved. This plan does not itself exercise that authorization. Any later upload or execution additionally requires accepted data, code review, immutable payload, CPU preflight, fresh admission, and independent readiness for that phase.

## Stop conditions

Stop on any changed binding; incomplete exposure closure; insufficient bucket count; selection retry; render/token mismatch; DEV leakage; historical stat drift; source/provenance/parity failure; nonfinite value; model or checkpoint mutation; resource, storage, or timeout breach; cleanup failure; or lock/service-owner change. Stop after one independently accepted evaluation. Do not use new DEV outcomes to change cases, order, optimizer, objective, gates, or a later experiment. Further training, altered architecture, a second cohort, or a different decision rule requires a new prospective plan and another wholly fresh held-out cohort.
