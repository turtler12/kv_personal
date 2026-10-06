# Qwen3 → Granite 1536 TRAIN Fit Diagnostic v1

Status: **prospective plan pending independent review**. This is one bounded TRAIN-only diagnostic. It does not authorize execution, additional training, held-out selection, route qualification, promotion, or a new source capture. All five quality and promotion flags remain false for every result.

## Question and existing evidence

The accepted fixed coverage extension compared update 576 with update 1536 on 64 fresh DEV articles. It passed every predeclared relative gate: mean mapped-native KL changed from `0.8390006172` to `0.7225689217` in the approximately-256 bucket and from `0.8079368724` to `0.6972990627` in the approximately-512 bucket; paired KL improved on 31/32 and 30/32 cases, all 32 cases in each bucket beat all three controls, and all native parity checks passed. The absolute references of mean KL and mean native-relative NLL delta at most `0.02` were not met. These measurements show a supported fixed coverage intervention with diminishing residual error; they do not establish accuracy or route qualification.

The accepted Qwen bounded fit is not an equivalent diagnostic. It used four already exposed fit articles in a cyclic 64-update schedule and compared the initialized start with update 64. This study instead compares the already accepted update-576 and update-1536 checkpoints on 64 articles drawn outcome-blind from the exact 960 articles used once in the later coverage stage. It asks whether the residual mismatch is also high on those TRAIN examples, which would describe incomplete fit, or is much lower on TRAIN than on the independently frozen DEV cohort, which would be consistent with a held-out generalization gap. Neither pattern identifies a causal mechanism.

## Frozen selection rule

The sole case source is the accepted `qwen-granite-coverage-960-v1/data-v1/cases-v1.json`, SHA-256 `cc39767390ea57e4c7c77fd7faa6765220418821b19bc9cbb818e3361ea19db8`. Selection may read only its 960 `training_cases`, `training_ids`, and `training_order`. It must not read DEV rows, evaluation measurements, training losses, update metrics, or model outcomes.

Partition the 960 TRAIN rows by the exact eight frozen `(prefix_bucket, granite_prefix_quantile_stratum)` combinations: bucket order `approximately-256`, `approximately-512`; within each bucket stratum order `q1`, `q2`, `q3`, `q4`. Within each stratum, order rows by the ascending tuple

`(sha256("qwen-granite-1536-train-fit-v1:2026100301:" + case_id), case_id)`

and select the first eight. This yields exactly 64 unique cases, eight per stratum, without replacement. Freeze each selected row's case ID, article identity, bucket, stratum, original training step, source-file binding, render checks, and canonical row digest before execution. The selection receipt must bind the data file and this PLAN and must declare that no outcome input was read.

For each bucket, freeze a cyclic next-selected-case wrong-source donor over the 32 selected rows in `(q1,q2,q3,q4)` then within-stratum hash order. Donor and recipient must differ in case and article identity. Resample the donor source content to the recipient source-token count, then use the recipient geometry for target alignment. No donor, case, order, checkpoint, threshold, or follow-up may change after any model value is observed.

## Fixed execution

Use runtime seed `2026100222`. Reuse the accepted Qwen source captures for the selected 64 TRAIN cases, their exact source/render/geometry evidence, the accepted Granite target model, normalized-depth mapping, PositionAwareAdapter architecture, helper implementations, and scorer. Historical source tensors and the three historical checkpoints are stat/crosslink checked only; they are not copied or rehashed. No source recapture, optimizer, backward pass, parameter update, checkpoint write, DEV tensor/value access, or model selection is allowed.

Evaluate exactly two accepted checkpoints:

1. `current_endpoint_00576`, before these 960 TRAIN articles were used;
2. `extended_endpoint_01536`, after one fixed pass over those 960 TRAIN articles with a fresh AdamW optimizer.

Use the accepted seeded-untrained control. Before scoring either checkpoint, create and freeze exactly 64 shared native-full Granite references, one per selected TRAIN case. Both checkpoints must use the identical reference set, case order, source tensors, donors, target IDs, and scorer. Each row contains the same five arms as the accepted held-out evaluation:

1. native cached parity;
2. mapped correct source;
3. physical pre-adapter source zero;
4. frozen within-bucket wrong source with correct-geometry resampling;
5. accepted seeded-untrained adapter.

Every recipient scores exactly the frozen 64 continuation targets. Require flat frozen token digests and distinct batch-of-one runtime proof digests, native-full and native-cached provenance, zero recipient prefix tokens forwarded by all mapped/control arms, cached-suffix receiver proofs, source-only control construction, unchanged source files, unchanged target model and adapter manifests, checkpoint before/after stat identities, and strict-zero cleanup. Native parity remains KL at most `1e-5`, absolute NLL delta at most `1e-4`, and 64/64 argmax matches for every case and checkpoint.

Use the accepted GH200 device UUID and empty external-owner baseline, original lock, and limits: 50GiB free GPU admission, 44GiB allocator ceiling, 43GiB own-GPU ceiling, 64GiB host-RSS ceiling and available-host-memory floor, and 30GiB disk reserve. The outer bound is 1,800 seconds and the cleanup-aware inner bound is 1,680 seconds; metadata/physical verification is bounded by 600 seconds. At most 1GiB of new native-reference tensors may be written. Hash those 64 new files once after all metadata checks. Transfer metadata only.

## Predeclared reporting

Report all 64 raw rows for both checkpoints and all five arms. Summarize mapped correct-source KL and native-relative NLL delta by checkpoint, prefix bucket (32 cases), and bucket × Granite prefix quartile (8 cases). Report paired update-576 minus update-1536 KL, paired improvement counts, and counts where each checkpoint beats all three controls in both KL and NLL. Report the accepted absolute references of mean KL at most `0.02` and mean native-relative NLL delta at most `0.02` separately by bucket and checkpoint, descriptively only.

Replay the accepted relative arithmetic by bucket only as a fixed descriptive comparison: mean KL gain at least `0.10`, at least 20/32 paired KL improvements, mean NLL degradation at most `0.05`, at most 8/32 cases with NLL degradation above `0.10`, at least 20/32 cases where update 1536 beats all three controls in both KL and NLL, and 32/32 native parity passes. These checks describe fit change on TRAIN and are not held-out quality gates.

The only valid scientific classification is `TRAIN_FIT_DIAGNOSTIC_COMPLETE_UNQUALIFIED`. Execution is invalid if any prerequisite, identity, order, trace, parity, finiteness, resource, cleanup, or physical-verification check fails. No numerical result can set `quality_certified`, `qualification_allowed`, `route_qualified`, `promotion_allowed`, or `winner_selected` true.

## Interpretation and stop rule

Low update-1536 TRAIN residuals alongside the accepted nonzero DEV residuals would be consistent with a generalization gap. High TRAIN residuals, especially across both buckets and quartiles, would describe incomplete optimization or capacity on observed examples. Mixed strata would identify where a later TRAIN-only investigation could be justified. The diagnostic cannot separate optimization, capacity, data difficulty, order, or memorization causally, and it cannot estimate the effect of sample count independently from the additional fixed updates.

Stop after one valid 64-case comparison and its predeclared summaries. Do not train further, inspect or select DEV cases, tune thresholds, choose a subset, certify the route, or automatically launch a follow-up.
