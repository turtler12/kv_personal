# Qwen3 → Granite: fixed 960-case coverage extension

Prospective scientific plan only. This document does not select data, authorize a model forward, freeze an executable protocol, or qualify a route. Every artifact and result must keep `quality_certified`, `qualification_allowed`, `route_qualified`, `winner_selected`, and `promotion_allowed` false.

## Question and interpretation boundary

Test one fixed continuation of the accepted Qwen3→Granite normalized-depth route: start from the independently accepted step-576 endpoint, reset AdamW, train once on 960 new article-disjoint TRAIN cases, and compare the resulting step-1,536 endpoint with step 576 on one newly frozen 64-case DEV cohort. The intervention is the conjunction of broader recorded coverage and 960 additional ordered updates. It does not isolate dataset size, update count, curriculum, source-family causality, or an architecture effect.

The accepted 64→576 extension supports this bounded continuation. On its held-out fresh DEV64, all predeclared relative gates passed in both buckets: mean mapped KL changed from `1.7620254531502724` to `0.7744449209421873` for approximately-256-token prefixes and from `2.0504703372716904` to `0.8279565246775746` for approximately-512-token prefixes; all `32/32` cases in each bucket improved and beat all three controls. Both buckets still missed the descriptive absolute KL and NLL targets of `0.02`. This is evidence that the fixed training path generalized beyond the original four fit articles. It does not establish that another extension will help or that the absolute target is reachable.

The stopped 2,048-case and 1,920-case proposals are availability evidence only. The exhaustive pinned TRAIN pool contained 19,436 articles. The corrected selected-row-reservation audit for the fixed 1,920 proposal selected DEV first and then reserved exactly 240 selected cases in each approximately-256 quartile before testing the approximately-512 bucket. It observed remaining approximately-512 counts `q1=125`, `q2=603`, `q3=642`, and `q4=415`, so the fixed requirement of 240 per quartile was unavailable. This plan fixes 120 cases in each of eight bucket/quartile strata, totaling 960 TRAIN cases. Under the unchanged deterministic selector, the first 120 selected rows of each approximately-256 stratum are a subset of the prior first 240; therefore the unavailable article set before approximately-512 selection can only shrink. Every previously remaining approximately-512 candidate remains eligible with respect to cross-bucket reservation, and the observed counts are all at least 120. This establishes a monotonic availability bound for the declared per-stratum count. It does not replace the full audit: changed dependencies, added exposure exclusions, render mismatch, identity ambiguity, or other frozen checks must still stop the study.

Neither stopped proposal produced a cohort, tensor read, model forward, network action, or GPU action. This is a new prospective study, not a post hoc acceptance or resizing of either failed proposal.

## Immutable starting state

Use only the accepted step-576 endpoint whose checkpoint is bound by the accepted training physical closure: 278,287,737 serialized bytes, SHA-256 `3bf235b5d37c0d5229b823ae642696b791ad1f4e577f5f10e692fc1650bc6f98`. Bind the accepted training result, endpoint metadata, endpoint-freeze receipt, physical closure, training acceptance, evaluation result, evaluation physical closure, evaluation acceptance, comparison, both stopped 2,048 availability failures, the stopped 2,048 plan, the stopped 1,920 plan and prospective inputs, both stopped 1,920 selector failures, the selected-row-reservation repair evidence, and the independently accepted H-study fresh-DEV candidate and acceptance listed in `prospective-inputs-v1.json`. Refuse execution if any binding or crosslink changes.

Preserve Qwen/Qwen3-4B-Instruct-2507 revision `cdbee75f17c01a7cc42f958dc650907174af0554`, Granite 3.3 8B Instruct revision `51dd4bc2ade4059a6bd87649d68aa11e4fb2529b`, accepted artifact manifests and tokenizers, Qwen source-key normalization, sparse geometry alignment, FiLM, layer-zero anchor, rank 256, residual rank 64, `PositionAwareAdapter(36,2048,40,2048)`, and normalized-depth map `round(i*35/39)`. No layer-map, precision, objective, seed, optimizer, schedule, rank, checkpoint, or gate sweep is permitted.

## Outcome-blind data availability and freeze

The H-study fresh-DEV selection is an immutable accepted exclusion input: 64 ordered cases with case-ID digest `68e6aef0370f3187e590998588d2f6f1b5ae64ae499a79f1b287f00259b129ef`, bound by the candidate and independent acceptance in `prospective-inputs-v1.json`. The new exposure closure must include those exact H-study article identities before this study selects either split. The H cases remain exclusions only and may not be used for training, tuning, or evaluation here.

After that prerequisite, run one CPU-only audit against the same pinned corpus and tokenizers. Select DEV first, then TRAIN, with selection seed `2026100301`; runtime seed remains `2026100222`.

- Freeze exactly 64 fresh DEV cases: 32 per prefix bucket and 8 per frozen Granite-prefix-length quartile within each bucket.
- Then freeze exactly 960 fresh TRAIN cases: 480 per prefix bucket and 120 per frozen Granite-prefix-length quartile within each bucket.
- Require unique cases and article identities across both new splits.
- Exclude every recorded historical identity, including all prior Qwen→Granite fit, TRAIN, replay, capture, evaluation, both stopped 2,048 availability attempts, both stopped 1,920 attempts, and the independently frozen H-study cohort. Support all audited plural and singular identity fields.
- Preserve DEV order exactly. Freeze TRAIN order by ascending `(sha256('2026100301:training-order:' + case_id), case_id)` and assign steps 1–960.
- Freeze a deterministic within-bucket cyclic-next-case wrong-source derangement for DEV, with different case and article identities and accepted correct-geometry resampling.

Use the selected-row-reservation selector: maintain bucket-local duplicate suppression while scanning a bucket, and add only the exact balanced selected rows to the cross-bucket unavailable set after that bucket passes all four strata. Preserve the same corpus traversal, bucket order, quartile cuts, deterministic ranking, and DEV-first chronology. No global allocator, adaptive count, fallback, substitution, or second selection attempt is permitted.

Selection may use identity, split, tokenizer/render metadata, prefix length, bucket, quartile, and exposure hashes only. It may not read source tensors, model outputs, losses, correctness, prior per-case outcomes, or DEV measurements. Insufficient eligible data, exposure ambiguity, changed dependency, or balance/render mismatch stops the study without substitution, resampling, or relaxed criteria. The monotonic bound supports the declared count but does not waive complete audit validation.

## Source capture and training

Capture all 1,024 new Qwen prefixes once and source-only using the accepted FP32 de-RoPE `[36,S,2048]` representation and exact prefix proofs. Training must consume an operative manifest of exactly TRAIN960 and exclude all DEV64 paths and tensor values until the new endpoint is frozen and training is independently accepted.

Start from a separate mutable copy of step 576. Instantiate a fresh AdamW with empty state, learning rate `1e-5`, epsilon `1e-6`, weight decay `0.01`, betas `[0.9,0.999]`, `foreach=false`, and gradient-norm cap `1.0`. Do not resume optimizer state. Run exactly one pass and 960 updates in frozen order. Use only `KL(P_native || P_mapped)` over exactly 64 continuation tokens. Compute Granite native teacher logits online for each TRAIN update and never persist TRAIN native logits.

Require the accepted source-only mapped-suffix proof, zero Granite prefix tokens forwarded by mapped arms, finite positive adapter and cache gradients on every update, fresh optimizer state proof after update 1 and step 960, frozen Qwen and Granite manifests, immutable source tensors, strict resource gates, and strict-zero cleanup. Save one final endpoint only, labeled `extended_endpoint_01536`, with `prior_updates:576`, `added_updates:960`, `cumulative_updates:1536`, `optimizer_steps:960`, `fresh_optimizer:true`, and `optimizer_state_resumed:false`. No interim checkpoint, evaluation, early stop, retry-dependent schedule, or outcome-conditioned action is allowed.

## Frozen evaluation and controls

Only after independent training acceptance, freeze 64 new Granite native-full references for the new DEV64 before either candidate is evaluated. Evaluate `current_endpoint_00576` and `extended_endpoint_01536` once on identical cases, order, source captures, native references, donors, and scorer.

Every row must include `native_cached`, `mapped_correct_source`, `physical_source_zero`, deterministic within-bucket `wrong_source`, and the accepted seeded-untrained control. Require physical pre-adapter zero, correct-geometry wrong-source resampling, source-only cache transfer, cached-suffix-only recipient execution, immutable adapter/model/checkpoint identities, and exact 64-token scoring. Native-full versus native-cached parity must pass on all 64 cases for both candidates: KL at most `1e-5`, absolute NLL delta at most `1e-4`, and 64/64 argmax matches. Reject nonfinite values and mapped KL below `-1e-5`.

Replay the existing frozen relative gates separately for both 32-case buckets:

1. mean `KL_current576 - KL_extended1536 >= 0.10`;
2. at least 20/32 cases have strictly lower extended KL;
3. mean extended-minus-current native-relative NLL delta is at most `0.05`;
4. at most 8/32 cases have native-relative NLL degradation greater than `0.10`;
5. extended strictly beats physical-zero, wrong-source, and seeded-untrained in both KL and NLL on at least 20/32 identical cases;
6. native parity passes 32/32 for both candidates.

Report extended mean KL at most `0.02` and mean native-relative NLL delta at most `0.02` separately as descriptive absolute targets in both buckets. A relative pass with an absolute miss remains unqualified relative evidence.

## Resources, storage, closure, and stop conditions

Derive exact source/native/checkpoint bytes from frozen token counts before remote action. Bound one new source tensor per frozen case, 64 native references, and one final checkpoint; add a conservative serialization allowance and separate 30 GiB reserve. Preserve the accepted GH200 UUID, original lock, empty external-owner baseline, minimum free-memory floor, allocator/process/RSS/host-memory ceilings, deterministic algorithms, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and disabled TF32. Every phase requires fresh admission and reviewed timeouts based on frozen bytes and updates.

Hash each new tensor once at finalization and once in its bounded physical collector only where the established contract requires it. Historical step-576 and seeded-control checkpoints are stat/manifest crosslinks only. Collection is metadata-only, preserves failures, verifies PIDs absent and lock released, and cannot rerun a phase implicitly.

This plan permits only later CPU availability work after independent prospective review and exact validation of the already frozen H-study exclusion input. It does not authorize selection, capture, upload, or GPU execution. Stop if the exact 960/64 balanced article-disjoint cohort cannot be frozen, any accepted binding changes, or resource/storage admission fails. Stop after one independently accepted evaluation. Further training, alternate schedules, architecture changes, or use of new DEV outcomes requires a new prospective plan and fresh held-out cohort.
