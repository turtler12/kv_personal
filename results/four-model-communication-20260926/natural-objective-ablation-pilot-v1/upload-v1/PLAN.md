# Matched objective-ablation pilot

Status: prospective implementation plan. The completed gradient audit classifies `EQUAL_WEIGHT_OUTPUT_TARGET_MISMATCH` (analytic native-to-ideal-mixture KL 0.259910/0.255503). Independent acceptance of that audit is required before launch. This diagnoses the loss target, not the cause of the whole observed error; supporting current parameter gradients have positive median CE/KL cosine 0.680154. The 512 TRAIN/64 DEV cohort was frozen before reading that classification. The added starting-checkpoint reference and non-degradation gate below are declared before any ablation inference.

## Question and fixed contrast

Test one bounded explanation for the valid negative 2,048-unique scale result: whether equal-weight reference-token CE conflicts with native-distribution fidelity enough that removing CE improves mapped transfer. This is a controlled objective contrast, not a weight search.

Both arms start from the exact same failed scale endpoint, SHA `0bbb5ecbc3182170fa43cff360ee07739add3fa8ea94c8396c0d7cf63193ad37`, size 392,225,017 bytes. Each arm receives the same ordered 512 fresh unique TRAIN cases exactly once and performs exactly 512 updates. Reset model, adapter, optimizer, RNG, and counters before the second arm; never continue one arm from the other.

- `unchanged_objective`: `CE(reference,Q) + KL(P_native||Q) + 0.02*normalized_prefix_cache_MSE`.
- `kl_cache_ablation`: `KL(P_native||Q) + 0.02*normalized_prefix_cache_MSE`.

Everything else is identical: AdamW learning rate 1e-5, epsilon 1e-6, weight decay 0.01, `foreach=False`, global gradient clipping at 1.0, the existing mapper architecture and normalization, frozen Qwen/Phi models, exact 64-token natural target construction, case order, source captures, and update count. There is no coefficient sweep, checkpoint selection, early stopping, or alternate architecture.

## Prospective data

Use `cases-v1.json`, selection seed 2026100105. It contains 576 distinct WikiText TRAIN-partition articles selected with the existing deterministic Qwen/Phi renderer: 512 study-TRAIN cases and 64 study-DEV cases. Each split is balanced across the approximately-256 and approximately-512 prefix buckets and across lower/upper Phi-prefix halves. Every case has exactly 64 scored Phi continuation targets.

All selected articles must be absent from the repository-wide scanned historical article hashes at freeze time. This includes the 2,112-case scale cohort, the 32-case gradient-audit cohort, and all 160 Phi-to-Granite cases. Study-DEV is never used for training, checkpoint selection, debugging, or retries. A failed or incomplete run cannot release these DEV cases for reuse.

Capture each Qwen FP16 source prefix once and hash-bind it before either arm. Unload Qwen with strict-zero cleanup before Phi FP32/eager execution. Preserve exact case order and require byte-identical capture bindings for both arms.

## Measurements and controls

Freeze each arm's update-512 endpoint before any DEV evaluation. Evaluate the frozen starting checkpoint (`starting_checkpoint`) and both endpoints over the same ordered 64 DEV cases, after both trained endpoints are frozen. Reference evaluation performs no update. For every endpoint/case retain native full and native cached parity, mapped correct source, physical pre-adapter source zero, within-split/bucket shuffled source, and independently seeded frozen default mapper. Require suffix-only recipient proofs, exact native-logit identity across all three candidates, source-only capture traces, immutable model/adapter manifests, no update during DEV, and strict-zero final cleanup.

The shuffled donor mapping is the frozen within-study-split and within-prefix-bucket derangement in the data file. It never crosses TRAIN/DEV. The default mapper copies normalization buffers only and receives no endpoint parameters.

## Predeclared comparison

Lower `nll_delta` and native-to-arm KL are better. Compare `kl_cache_ablation` directly with `unchanged_objective` on paired DEV rows, separately in each 32-case bucket. The pilot supports the ablation only if every item below passes in both buckets:

1. Mean mapped-correct-source `nll_delta` improves by at least 0.10.
2. Mean mapped-correct-source native-to-arm KL improves by at least 0.10.
3. At least 20 of 32 paired cases improve strictly on both metrics.
4. The ablated mapped-correct-source mean is strictly better than each of its physical-zero, shuffled-source, and frozen-default controls on both metrics.
5. At least 20 of 32 ablated cases beat all three controls strictly on both metrics.
6. The ablated endpoint has no worse mean NLL delta and no worse mean native KL than the unchanged starting checkpoint (`starting_checkpoint`). This prevents declaring a useful improvement when it only beats a more degraded trained control. Report paired changes against both the trained control and the starting checkpoint.

If all relative criteria pass, classify `KL_CACHE_OBJECTIVE_ABLATION_SUPPORTED`; otherwise classify `KL_CACHE_OBJECTIVE_ABLATION_NOT_SUPPORTED`. Report every bucket mean, paired count, and control comparison regardless of classification. No post-hoc subgroup, relaxed threshold, or alternative weight may replace this rule.

Keep the existing absolute diagnostics separate and unchanged: the ablated endpoint must have mean `nll_delta` at most 0.02 and mean native-to-arm KL at most 0.02 in each bucket to pass the absolute fidelity diagnostic. Relative support without these absolute results does not certify quality, qualify a route, or authorize promotion. Even if both relative and absolute checks pass, this bounded pilot alone does not qualify the requested multi-edge deployment paths.

## Execution and stopping rules

The eventual protocol must bind code, data, starting checkpoint, optimizer construction, objective formulas, source captures, schedules, endpoint hashes, controls, manifests, call traces, and lifecycle receipts. It must use exclusive fresh outputs and the established GH200 lock, protected-service, memory, disk, and cleanup requirements. Any mismatch is execution-invalid and is preserved separately from the scientific classification.

Stop after the two update-512 endpoints and the three-candidate 64-case DEV comparison. Use fixed source600s/training1800s/evaluation1200s stages and an outer3600s process timeout, original GH200 memory limits and original persistent lock. No stage may access DEV until both training endpoints are hash-frozen. Do not branch into weight calibration, longer schedules, additional objectives, architectures, or reruns from these DEV results. Root owns review and any launch decision.
