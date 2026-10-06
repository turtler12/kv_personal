# Qwen3 → Granite: fixed 2,048-case coverage extension

Prospective scientific plan only. This document does not select data, authorize a model forward, freeze an executable protocol, or qualify a route. Every artifact and result must keep `quality_certified`, `qualification_allowed`, `route_qualified`, `winner_selected`, and `promotion_allowed` false.

## Question and interpretation boundary

Test one fixed continuation of the accepted Qwen3→Granite normalized-depth route: start from the independently accepted step-576 endpoint, reset AdamW, train once on 2,048 new article-disjoint TRAIN cases, and compare the resulting step-2,624 endpoint with step 576 on one newly frozen 64-case DEV cohort. The intervention is the conjunction of broader recorded coverage and 2,048 additional ordered updates. It does not isolate dataset size, update count, curriculum, source-family causality, or any architecture effect.

The accepted 64→576 extension supports this bounded continuation. On its held-out fresh DEV64, all predeclared relative gates passed in both buckets: mean mapped KL changed from `1.7620254531502724` to `0.7744449209421873` for approximately-256-token prefixes and from `2.0504703372716904` to `0.8279565246775746` for approximately-512-token prefixes; all `32/32` cases in each bucket improved and beat all three controls. Both buckets still missed the descriptive absolute KL and NLL targets of `0.02`. This is evidence that the fixed training path generalized beyond the original four fit articles; it is not evidence that another extension must help or that the absolute route-quality target is reachable.

## Immutable starting state

Use only the accepted step-576 endpoint whose checkpoint is bound by the accepted training physical closure: 278,287,737 serialized bytes, SHA-256 `3bf235b5d37c0d5229b823ae642696b791ad1f4e577f5f10e692fc1650bc6f98`. Bind the accepted training result, endpoint metadata, endpoint-freeze receipt, physical closure, training acceptance, evaluation result, evaluation physical closure, evaluation acceptance, and comparison listed in `prospective-inputs-v1.json`. Refuse execution if any binding or crosslink changes.

Preserve Qwen/Qwen3-4B-Instruct-2507 revision `cdbee75f17c01a7cc42f958dc650907174af0554`, Granite 3.3 8B Instruct revision `51dd4bc2ade4059a6bd87649d68aa11e4fb2529b`, the accepted artifact manifests, tokenizer versions, Qwen source-key normalization, sparse geometry alignment, FiLM, layer-zero anchor, rank 256, residual rank 64, `PositionAwareAdapter(36,2048,40,2048)`, and normalized-depth map `round(i*35/39)`. No layer-map, precision, objective, seed, optimizer, schedule, rank, checkpoint, or gate sweep is permitted.

## Outcome-blind data freeze

Before any tensor read or model forward, run one CPU-only availability and exclusion audit against the pinned corpus and tokenizers. Select DEV first, then TRAIN, with fixed selection seed `2026100301`; runtime seed remains `2026100222`.

- Freeze exactly 64 fresh DEV cases: 32 per existing prefix bucket and 8 per frozen Granite-prefix-length quartile within each bucket.
- Then freeze exactly 2,048 fresh TRAIN cases: 1,024 per prefix bucket and 256 per frozen Granite-prefix-length quartile within each bucket.
- Require unique cases and article identities across both new splits.
- Exclude every recorded historical article identity, including all prior Qwen→Granite fit, TRAIN, replay, capture, and evaluation cohorts and every plural or singular exposure-registry field supported by the audited closure.
- Preserve DEV order exactly. Freeze TRAIN order by ascending `(sha256('2026100301:training-order:' + case_id), case_id)` and assign steps 1–2,048.
- Freeze a deterministic within-bucket cyclic-next-case wrong-source derangement for DEV, with different case and article identities and the accepted correct-geometry resampling contract.

Selection may use corpus identity, split, tokenizer/render metadata, prefix length, bucket, quartile, and exposure hashes only. It may not read source tensors, model outputs, losses, correctness, prior per-case outcomes, or any DEV measurement. Insufficient eligible data, an exposure ambiguity, a changed dependency, or a balance/render mismatch stops the study; it cannot trigger substitution or relaxed criteria.

## Source capture and training

Capture all 2,112 new Qwen prefixes once and source-only using the accepted FP32 de-RoPE `[36,S,2048]` representation and exact prefix proofs. Capturing DEV is permitted because capture is label- and outcome-blind, but training must consume an operative manifest of exactly the new TRAIN2,048 and must exclude all DEV64 paths and tensor values until the new endpoint is frozen and training is independently accepted.

Start from a separate mutable copy of step 576. Instantiate a fresh AdamW with empty state, learning rate `1e-5`, epsilon `1e-6`, weight decay `0.01`, betas `[0.9,0.999]`, `foreach=false`, and gradient-norm cap `1.0`. Do not resume optimizer state. Run exactly one pass, 2,048 cases, and 2,048 updates in the frozen order. Use only `KL(P_native || P_mapped)` over exactly 64 continuation tokens. Compute Granite native teacher logits online for each TRAIN update and never persist TRAIN native logits.

Require the accepted source-only mapped-suffix proof, zero Granite prefix tokens forwarded by mapped arms, finite positive adapter and cache gradients on every update, fresh optimizer state proof after update 1 and step 2,048, frozen Qwen and Granite manifests, immutable source tensors, strict resource gates, and strict-zero cleanup. Save one final endpoint only, labeled `extended_endpoint_02624`, with `prior_updates:576`, `added_updates:2048`, `cumulative_updates:2624`, `optimizer_steps:2048`, `fresh_optimizer:true`, and `optimizer_state_resumed:false`. No interim checkpoint, evaluation, early stop, retry-dependent schedule, or outcome-conditioned action is allowed.

## Frozen evaluation and controls

Only after independent training acceptance, freeze 64 new Granite native-full references for the new DEV64 before either candidate is evaluated. Evaluate `current_endpoint_00576` and `extended_endpoint_02624` once on the identical cases, order, source captures, native references, donors, and scorer.

Every candidate/case row must include `native_cached`, `mapped_correct_source`, `physical_source_zero`, deterministic within-bucket `wrong_source`, and the accepted seeded-untrained control. Require physical pre-adapter zero, correct-geometry wrong-source resampling, source-only cache transfer, cached-suffix-only recipient execution, immutable adapter/model/checkpoint identities, and exact 64-token scoring. Native-full versus native-cached parity must pass on all 64 cases for both candidates: KL at most `1e-5`, absolute NLL delta at most `1e-4`, and 64/64 argmax matches. Reject nonfinite values and mapped KL below `-1e-5`.

Replay the existing frozen relative gates separately for the approximately-256 and approximately-512 buckets, 32 cases each:

1. mean `KL_current576 - KL_extended2624 >= 0.10`;
2. at least 20/32 cases have strictly lower extended KL;
3. mean extended-minus-current native-relative NLL delta is at most `0.05`;
4. at most 8/32 cases have native-relative NLL degradation greater than `0.10`;
5. extended strictly beats physical-zero, wrong-source, and seeded-untrained in both KL and NLL on at least 20/32 identical cases;
6. native parity passes 32/32 for both candidates.

Report extended mean KL at most `0.02` and mean native-relative NLL delta at most `0.02` separately as descriptive absolute targets in both buckets. Do not fold them into the relative truth table or weaken them. A relative pass with an absolute miss remains unqualified relative evidence.

## Resources, storage, and closure

Derive exact source/native/checkpoint bytes from the frozen token counts before any remote action. Bound one new source tensor per frozen case, 64 native references, and one final checkpoint; add a conservative serialization allowance and a separate 30 GiB disk reserve. Preserve the accepted GH200 UUID, original lock identity, empty external-owner baseline, minimum free-memory floor, allocator/process/RSS/host-memory ceilings, deterministic algorithms, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and disabled TF32. Every remote phase requires fresh admission and its own reviewed timeout based on the frozen byte and update counts.

Inventory expected files before hashing. Hash each new tensor once at finalization and once in its bounded physical collector only where the established contract requires it. Historical step-576 and seeded-control checkpoints are stat/manifest crosslinks only: no historical content rehash or tensor transport. Collection is metadata-only, preserves failure evidence, verifies PIDs absent and the original lock released, and cannot rerun an accepted phase implicitly.

## Stop conditions

This plan permits only later CPU data-availability work after independent prospective review. It does not authorize selection, capture, upload, or GPU execution. Stop if the exact 2,048/64 balanced article-disjoint cohort cannot be frozen, if any accepted endpoint or code/data/model binding changes, or if resource/storage admission fails. Stop after one independently accepted evaluation. Any further training, alternate schedule, architecture change, or reuse of the new DEV outcomes requires a new prospective plan and a new fresh held-out cohort.
