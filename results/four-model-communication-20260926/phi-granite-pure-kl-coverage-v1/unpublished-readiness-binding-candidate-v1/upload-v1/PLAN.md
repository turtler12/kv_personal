# Prospective Phi-to-Granite fixed-compute coverage study

Status: prospective, outcome-blind data construction only. No new source captures, training, or DEV evaluation have run. This study cannot certify quality, qualify a route, select a winner, promote a checkpoint, or authorize deployment.

## Question and fixed contrast

The completed narrow generalization study repeated 128 TRAIN articles for 16 epochs (2,048 updates) and passed its relative gates on fresh DEV, while absolute KL and NLL references remained far above `.02`. Its independently accepted completion is `phi-granite-pure-kl-generalization-v1/completion-independent-acceptance-v1.json`, SHA-256 `48d23ee64a26ac84ea9f36843aff1c71ab7e619df791309bf4e67b79406e6a56`. The next study asks whether spending the same 2,048-update budget on 2,048 unique TRAIN articles improves fresh-article generalization relative to the narrow repeated schedule.

Start from the same original cumulative-128 Phi-to-Granite checkpoint, SHA-256 `ead60c765403e222f2695e2f6c81401aecbc1c6243e94b996e0bcd228ce26fff`. Use pure `KL(P_native || Q_mapped)`, deterministic eager FP32 Granite execution, and fresh AdamW state with `lr=1e-5`, `eps=1e-6`, weight decay `.01`, `foreach=false`, and clip norm `1.0`. CE and normalized cache-MSE weights remain zero and `weight_sweep:false`. The runtime seed remains `2026100111`; data selection and new-case order use seed `2026100113`.

Run exactly one epoch and 2,048 updates. Steps 1–128 replay the original accepted case order exactly. Steps 129–2,048 are a fixed seed-derived shuffle that interleaves the new buckets and strata across the remainder of the schedule. This gives a matched first-128 numerical replay followed by one exposure to every new identity. Save and freeze only the fixed broad endpoint. Do not evaluate, select, or stop at an intermediate checkpoint.

The intervention is a one-pass broad schedule versus a repeated narrow schedule. Exposure frequency and article diversity necessarily co-vary, so a positive result supports this combined coverage schedule; it does not isolate a causal effect of diversity alone.

## Frozen data

Reuse the original 128 TRAIN records byte-for-byte and their physical Phi source captures. Add 1,920 new TRAIN records, for 2,048 unique TRAIN articles total. In each prefix bucket, derive Granite-prefix quartiles from the original 64 TRAIN rows sorted by `(Granite prefix tokens, article SHA-256)`, using indices 15, 31, and 47 as inclusive cut tuples. Add exactly 240 TRAIN rows per quartile per bucket; together with the 16 original rows, every bucket has 256 rows per quartile.

Freeze 64 new primary DEV records: 32 per prefix bucket and 8 per Granite-prefix quartile. They must be article-disjoint from every historical exposure available at construction, including the completed H generalization DEV, all GH studies including the active duration cohort, and all prior Phi-to-Granite cohorts. The original 128 TRAIN identities are the only explicit historical-reuse exemption. Capture only the 1,920 new TRAIN and 64 new DEV Phi prefixes. The prior H DEV is exposed and may be reported only as secondary replication; it is never the primary decision cohort.

All continuations contain exactly 64 scored Granite targets. Wrong-source controls use a deterministic within-bucket derangement. Native full/cached parity, correct mapped source, physical pre-adapter zero, shuffled source, and frozen-untrained mapper evidence remain mandatory. Native prefix cache state is never supplied to mapped arms.

## Candidates and fixed evaluation

Freeze all candidate bindings before the first new DEV row:

1. `starting_checkpoint`: the accepted `ead60c...` original cumulative-128 checkpoint.
2. `narrow_endpoint`: the completed narrow endpoint, SHA-256 `6644ea7f7cf1a90202f0bfe04abe77c3fc64762af453fd6e9ad0701261785020`.
3. `coverage_endpoint`: the sole new fixed endpoint after 2,048 updates.

Evaluate all three candidates on the same ordered 64 new DEV records only after the broad endpoint is frozen and the optimizer is deallocated. Collect 192 rows. Before continuing beyond update 128, compare the first-128 TRAIN replay against the accepted original trace with absolute KL tolerance `1e-5`; this is descriptive execution evidence and never an adaptive training or outcome gate. Preserve tiny deterministic parity mismatches as failed gates while continuing descriptive collection; never repeat or replace the cohort based on model outcomes.

## Prospective gates

The primary contrast is `coverage_endpoint` versus `narrow_endpoint`. For each 32-case bucket, broad must satisfy all six unchanged requirements:

1. Reduce mean native KL by at least `.10`.
2. Lower native KL on at least 20 of 32 paired cases.
3. Have mean mapped NLL degradation versus narrow no greater than `.05`.
4. Have no more than 8 of 32 cases with NLL degradation greater than `.10`.
5. Beat physical-zero, shuffled-source, and frozen-untrained controls on both KL and NLL on at least 20 of 32 cases.
6. Pass native-full/native-cached parity on all 32 cases.

All primary gates are conjunctive in both buckets. Classify valid evidence as `PHI_GRANITE_COVERAGE_GENERALIZATION_SUPPORTED`; as `PHI_GRANITE_COVERAGE_HARMFUL_TRADEOFF` only when both buckets pass the KL and paired-improvement prerequisites but at least one bucket fails NLL preservation; otherwise as `PHI_GRANITE_COVERAGE_GENERALIZATION_NOT_SUPPORTED`. Invalid execution remains separate.

Apply and report the same six gates separately for `coverage_endpoint` versus `starting_checkpoint` as a secondary contrast. The secondary result never combines with, substitutes for, or relaxes the primary decision. Report all three candidates against the unchanged absolute `.02` mean KL and NLL references separately; these references are descriptive and do not qualify or promote any candidate.

## Resource and lifecycle contract

The accepted 128-capture inventory occupies 41.85 GiB, projecting roughly 670 GiB for 2,048 captures at the observed mean. The operator reported 5.376 TB decimal (about 4.89 TiB) free on the intended H host before construction, which makes the fixed inventory plausible while retaining the existing 30 GiB disk reserve; runtime admission must remeasure rather than trust this planning observation. Preserve the accepted GPU UUID, 44 GiB allocator ceiling, 43 GiB sampled process ceiling, protected process, persistent lock, host/disk floors, post-update and post-case barriers, strict-zero cleanup, immutable source hashes, and frozen Phi/Granite manifests.

The previous run measured about 1.348 seconds per update. The producer must set fixed stage and outer deadlines before execution, retain cleanup margin, and write durable failure evidence. No timeout, memory observation, or intermediate training metric changes the schedule or evaluation cohort.

## Stop and interpretation

Stop after the fixed broad endpoint and the 192 new DEV rows. Do not tune weights, extend training, select a checkpoint, or reuse the primary DEV for another selection decision. A supported result favors the combined one-pass broad schedule at equal update count. A non-supported result does not prove that coverage cannot help at another scale, and a harmful result does not establish a general architecture defect. `quality_certified`, `qualification_allowed`, `route_qualified`, `winner_selected`, and `promotion_allowed` remain false for every outcome.
