# Oracle K/V hybrid probe v1

## Status and scope

This is a bounded diagnostic proposed after the completed 32-case CUDA FP32 experiment was inspected. The subset is therefore post hoc and is not an independent test set. It cannot certify quality, promotion, deployment, source-only operation, or a training objective.

The experiment uses the first two lexicographically sorted case IDs in each frozen category from `counterfactual-logit-diagnostic/selection-v4.json`. This outcome-independent rule fixes eight cases without filtering or replacement. One fixed comparison case was previously `native-invalid`; it remains in the inventory and is reported, while the frozen historical exclusions control aggregate eligibility.

## Fixed inventory

For each of eight cases and both original/counterfactual variants, measure exactly five arms:

1. `split_native`: native K and native V.
2. `mapped`: mapped K and mapped V.
3. `source_zero`: the frozen zero-source control.
4. `oracle_native_k_mapped_v`: target-native K and mapped V.
5. `oracle_mapped_k_native_v`: mapped K and target-native V.

This is exactly 80 rows, 240 teacher/generation physical executions, and 16 target-native prefix captures. Every row has two teacher scores and one greedy generation. A valid scientific verdict requires all 80 rows. A structural, resource, or baseline-replay failure aborts with its completed rows and case spool preserved, produces no scientific classification, and cannot be converted into an exclusion.

The three baseline arms retain the frozen `counterfactual-logit-measurement/v2` schema. Hybrid rows use `kv-hybrid-measurement/v1`, inventory `oracle`, and truthful arm names. Hybrid rows must state `uses_native_target_cache=true` and `source_only=false`. They must never be presented as mapped, production, or source-only executions.

## Hybrid evidence

Each hybrid artifact binds its immutable artifact identity and exact K/V parentage. `component_provenance` contains exactly `key_parent` and `value_parent`; each records the parent kind, artifact SHA-256, full-prefix SHA-256, and ordered all-layer component SHA-256. The native parent must match the separate native-prefill trace's produced artifact. Every teacher/generation execution uses a fresh cache instance and proves that the immutable hybrid prefix hash is unchanged before and after the call.

The row retains the full hybrid descriptor. Its artifact SHA-256 is the canonical commitment over artifact ID, prefix digest, layer count, prefix length, bytes, dtype, shapes, and provenance; provenance embeds the exact component records and frozen case, variant, arm, target identity, geometry, and prefix-token bindings. The component parents must match the newly measured `split_native` and `mapped` baseline artifacts for that case and variant. Across the run, all 80 artifact IDs and all 240 execution, fresh-cache, and execution-trace IDs are unique. Exactly 16 unique native-prefill traces are captured and reused unchanged by the corresponding hybrids.

Native and mapped components must have identical target layer, batch, head, prefix-token, head-dimension, FP32 dtype, case, variant, target identity, and semantic geometry. The target-native prefix capture is an oracle intervention. No source-only claim applies to either hybrid or to the experiment as a whole.

At the maximum frozen target shape, one FP32 cache is 526,123,008 bytes. Native and mapped components are spooled with hashes, parent artifacts are released, and one hybrid is built and measured at a time. Holding two parents, a hybrid artifact, and a fresh execution clone simultaneously is forbidden because it exceeds the 2 GiB cache-copy budget. Temporary component files remain on failure and are deleted only after durable validated case evidence exists.

## Baseline replay

Bind the completed CUDA v4 raw rows and score. Recomputed `split_native`, `mapped`, and `source_zero` rows must match their corresponding historical rows for suffix and geometry, exact generated content IDs and stop token, selected teacher-token log probabilities within max absolute `0.01`, and preference D within max absolute `0.02`. These are unchanged replay tolerances. Any replay failure invalidates the entire probe; it is never relaxed or converted into an exclusion.

Generation evidence is recomputed from the bound tokenization runtime: content hashes must match, stop tokens must belong to `generation_stop_ids`, accepted EOS is membership in `accepted_stop_ids`, and the pad stop never counts as EOS. Source-zero rows retain the frozen schema and must prove all three norms and the nonzero count are exactly zero with the `zero-source-mapped-content-to-cache` derivation.

## Scoring

For each physical context row:

- `D = mean_logp(original gold) - mean_logp(counterfactual gold)`.
- Correct-preference `P = D` for the original context and `P = -D` for the counterfactual context.
- `K_gain = P(oracle_native_k_mapped_v) - P(mapped)`.
- `V_gain = P(oracle_mapped_k_native_v) - P(mapped)`.
- `native_mapped_gap = P(split_native) - P(mapped)`.
- `interaction = P(split_native) - P(oracle_native_k_mapped_v) - P(oracle_mapped_k_native_v) + P(mapped)`.

Average the two variants within each case before inference. Use a fixed seed `20260929`, 10,000 case-cluster bootstrap draws, and percentile 95% intervals for medians. The frozen historical exclusions determine aggregate eligibility; excluded fixed cases remain visible. Two cases per category are descriptive only.

The descriptive classification is falsifiable:

- `key-dominant`: K gain lower CI > 0 and K-minus-V lower CI > 0.
- `value-dominant`: V gain lower CI > 0 and K-minus-V upper CI < 0.
- `both-contribute`: both gain lower CIs > 0 and the difference CI includes 0.
- `coupled-or-neither-single-component-rescues`: native-minus-mapped gap lower CI > 0 while both gain upper CIs are <= 0.
- `ambiguous`: every other result.

Exact-generation and accepted-EOS counts are corroborating evidence. A log-probability rescue without a generation rescue is reported as such. The interaction term prevents failure of both hybrids from being interpreted as proof that K and V are independently defective.

## Additive implementation boundary

Frozen experiment files are read-only. `hybrid_science.py` owns artifact construction and physical measurement. `hybrid_score.py` independently validates the complete mixed-schema inventory, replay evidence, hybrid provenance/traces, and scalar calculations. The driver owns binding validation, CUDA admission, locks, lifecycle, cleanup, and immutable terminal evidence. All additive code, tests, this plan, the frozen selection/tokenization/checkpoint/runtime files, the prior source artifacts, and the completed v4 raw rows/score must be SHA-bound before launch.

The run remains diagnostic-only with `quality_certified=false`, `promotion_allowed=false`, and `training_allowed=false` regardless of outcome. No threshold may be changed after execution begins.
