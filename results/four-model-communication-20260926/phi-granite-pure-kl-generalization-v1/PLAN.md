# Prospective Phi-to-Granite pure-KL generalization study

Status: prospective plan only. No fresh DEV cases have been selected, captured, or evaluated. This study is conditional on independent acceptance of the completed H100 fitting continuation and cannot certify quality, routing, qualification, promotion, or a deployable checkpoint.

## Scientific question and fixed intervention

The completed 16-case fitting continuation established that the current Phi-to-Granite adapter can reach the unchanged `.02` TRAIN-fit reference under pure KL: mean native KL was `0.0139666058` and `0.0155077681` in the two prefix buckets, with negative mean mapped NLL deltas. That result is bound by comparison SHA-256 `43657343a5f8b0ab983ec2cda4cd6e0b1b057e4b0aa0f484ae9d18893b90fc91`. It is evidence that a fitting bottleneck is not established on those exposed 16 cases; it is not generalization evidence.

The next experiment asks whether the same fixed pure-KL budget generalizes when trained on the original broad 128-case TRAIN cohort. Start from the accepted pre-fit cumulative-128 checkpoint `ead60c765403e222f2695e2f6c81401aecbc1c6243e94b996e0bcd228ce26fff` (616,454,265 bytes), not the 16-case fit endpoint or its cumulative-2048 continuation. Reuse the 128 original physical Phi source captures and the original 128-case order. Do not load Phi or recapture TRAIN. Construct fresh AdamW state (`lr=1e-5`, `eps=1e-6`, weight decay `.01`, `foreach=false`, clip norm `1.0`); optimizer state is explicitly not resumed. Run pure `KL(P_native || Q_mapped)` for exactly 2,048 updates: 16 exact repeats of the original 128-case order. CE and cache-MSE coefficients are zero and `weight_sweep:false`. The new-study checkpoint file is `step-02048`, while its lineage total is 2,176 updates: 128 inherited plus 2,048 new-study updates. Save and freeze only that fixed endpoint; no intermediate checkpoint is evaluated or selected.

The exact reusable files, order, capture hashes, checkpoint, source evidence, accepted fitting receipt, quartile cuts, resource limits, and schedule digest are frozen in `reuse-inventory-v1.json` (SHA-256 `19bf5a60571398e3dd43bf44174f979723c62c5363a98cf5e7bc6c27e2f9eefc`).

## Original TRAIN inventory

The original cohort is a valid fixed broad baseline for this question: 128 unique TRAIN articles, 64 in each approximately-256/approximately-512 bucket, each used once in the original training order. Within each bucket, ranking by `(Granite prefix tokens, article SHA-256)` yields exactly 16 cases in each quartile. The short bucket spans 270–358 Granite prefix tokens; the long bucket spans 524–720. This supports a prospectively matched fresh DEV design.

The original selection was balanced by prefix bucket, not prospectively randomized by Granite quartile. The quartiles are therefore a post hoc inventory description used only to match the new cohort. They do not create a new TRAIN gate or justify subgroup quality claims.

## Fresh held-out DEV

Freeze 64 new WikiText validation cases outcome-blind with seed `2026100111`: 32 per prefix bucket and exactly 8 per Granite-prefix quartile. Define quartiles from the original 64-case TRAIN bucket order using the frozen cut tuples at sorted indices 15, 31, and 47; compare `(Granite prefix tokens, article SHA-256)` so ties are deterministic. Each case must have exactly 64 scored Granite continuation targets.

Every selected article must be absent from every historical article inventory available at data freeze, including the original Phi-to-Granite 160 cases, all 16-case fitting cohorts, all Qwen-to-Phi scale/audit/ablation/continuation/generalization cohorts, and the active GH generalization payload. Persist the scanned bindings, excluded article count and digest, selected identities, render proofs, and false model-outcome/capture-observation flags. Rotate wrong-source donors within the frozen prefix bucket; never use a correct source as its own control.

Capture only the 64 fresh DEV Phi source prefixes. After the endpoint is frozen and the optimizer is deallocated, evaluate the accepted inherited step-128 start and the fixed new-study step-2,048 endpoint on the same ordered 64 DEV cases. Preserve native full/cached parity, mapped correct source, physical pre-adapter zero, within-bucket shuffled source, and frozen-untrained mapper controls. Native prefix state is never supplied to mapped arms. Record tiny deterministic native-parity failures and fail their gate without aborting the remaining descriptive rows.

## Prospective generalization gates

For each 32-case bucket, the endpoint must satisfy all of the following:

1. Reduce mean native KL by at least `.10` versus the step-128 start.
2. Lower native KL on at least 20 of 32 paired cases.
3. Have mean mapped NLL degradation versus start no greater than `.05`.
4. Have no more than 8 of 32 cases with NLL degradation greater than `.10`.
5. Beat physical-zero, shuffled-source, and frozen-untrained controls on both KL and NLL on at least 20 of 32 cases.
6. Pass the original native-full/native-cached parity gate on all 32 cases.

All six gates are conjunctive in both buckets. Report endpoint mean native KL and mean mapped NLL delta against the unchanged absolute `.02` references separately; absolute fit is descriptive and does not qualify or promote the endpoint. Classify valid evidence as `PHI_GRANITE_PURE_KL_GENERALIZATION_SUPPORTED`, `PHI_GRANITE_PURE_KL_HARMFUL_TRADEOFF` when the KL criteria pass but NLL preservation fails, or `PHI_GRANITE_PURE_KL_GENERALIZATION_NOT_SUPPORTED`. Invalid execution remains separate. `quality_certified`, `qualification_allowed`, `route_qualified`, `winner_selected`, and `promotion_allowed` remain false for every outcome.

## Resource and lifecycle bounds

The measured H100 continuation used 2,374.90 seconds for 1,536 updates plus 32 evaluations. Linear scaling gives about 3,166.53 seconds for 2,048 updates at the same mixed workload before adding the larger fresh capture and evaluation stages. Freeze conservative stage deadlines of 600 seconds for 64 DEV captures, 3,900 seconds for training, and 1,200 seconds for 128 evaluation rows; inner and operator deadlines are 5,700 and 5,760 seconds.

Preserve the accepted H100 UUID, 44 GiB allocator limit, 43 GiB sampled process ceiling, host/disk floors, persistent lock, protected service, deterministic eager FP32 Granite execution, and post-update/post-case lifetime barriers. These barriers establish memory only at sampled observation points and do not claim an unsampled peak. Require physical source/checkpoint hashes before and after use, frozen Phi and Granite manifests, optimizer deallocation before DEV, endpoint freeze before every DEV row, dead owned PIDs, original lock freedom, protected-service presence, and strict-zero cleanup on success and failure.

## Design limitation and stop condition

Repeating 128 cases for 16 epochs is the smallest controlled test of whether the pure-KL fitting result transfers from the 16-case diagnostic to a broader historical TRAIN distribution and fresh held-out articles. Its disadvantage versus expanding unique TRAIN now is memorization risk and lower coverage: additional unique TRAIN would provide stronger scale evidence and may improve generalization, but it would simultaneously change data quantity, article identities, capture inventory, and exposure breadth. That would confound the immediate objective/generalization question. If this fixed 128-case experiment does not support generalization, the result should motivate a separately prospective unique-TRAIN expansion rather than further repetition or post-outcome weight tuning.
