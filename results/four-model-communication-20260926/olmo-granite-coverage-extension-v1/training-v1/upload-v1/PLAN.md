# OLMo2 → Granite: disjoint coverage extension with optimizer reset

Frozen prospective scientific plan. Source capture may begin only after independent capture-specific plan/code/payload review and fresh resource admission. Training and evaluation require their own exact package reviews and acceptance of the preceding phase. The user has already authorized this task's code, configuration, evaluation uploads and GPU experiments on the named H100/GH200 hosts.

## Question and evidence

The accepted 64-case TRAIN replay improved over the original pre-update encounter on 63 cases. Its endpoint KL means were 0.537518 and 0.730245 for the short and long buckets, versus 0.684932 and 1.889859 on the separate accepted DEV cohort. A single long TRAIN case deteriorated from 0.448801 to 6.928790. This motivates testing additional disjoint coverage; it does not identify a causal coverage deficit, forgetting, or architecture sufficiency. Both existing cohorts fail the descriptive absolute KL/NLL references.

The experiment asks whether one fixed second training stage improves the current endpoint on fresh, unseen cases. It is an optimizer-reset second stage: the accepted endpoint contains adapter weights but no saved AdamW state. Do not describe it as optimizer-continuous 4,096-step training.

## Fixed data

Use the already-local pinned WikiText corpus and frozen rendering/tokenizer artifacts. Prospective selection seed is 2026100301. Select 2,048 new TRAIN cases, 1,024 per existing prefix bucket, with 256 in each of the four previously frozen Granite prefix-length strata. Select 64 fresh DEV cases, 32 per bucket and 8 per stratum, before any training or output measurement. The stratum boundaries remain derived from the original pilot TRAIN data, never from outcomes in this experiment.

Every article and case must be disjoint from the complete historical exposure union and from the other new split. Audit singular and plural article identity fields in authoritative case, exclusion, selection, provenance and measurement metadata. Do not use the old DEV64 or the TRAIN replay cohort as new data. Retain corpus hash-based train/dev separation. Tokenizer-only rendering, token-count validation, deterministic data ordering and source-prefix byte-budget arithmetic are allowed during freezing; model output, loss and correctness are not selection inputs.

Select DEV first, then TRAIN. Within each split use the deterministic pinned selector order. Freeze TRAIN update order by ascending `(sha256('2026100301:training-order:' + case_id), case_id)` and declare phase steps 1–2,048. Freeze a cyclic next-case wrong-source derangement separately within each DEV bucket. Freeze all rows, rendering digests, article identities, order, donors and comprehensive exclusions before GPU execution. Insufficient availability is a failed prerequisite, not permission to reduce disjointness or change the cohort silently.

## Starting point and training

Start from the independently accepted `adapter-endpoint-02048.pt`, SHA-256 `4c307b4d074703e8c5eff1571e59e10a7fbf35c6b22dd6fa3ae202226eb6683d`, with its accepted manifest, physical closure and training acceptance. Stat/check provenance before and after reuse; do not rehash or transfer the old tensor file.

Keep the adapter unchanged: normalized-depth mapping; source 32 layers × 8,192 dimensions, target 40 layers × 2,048 dimensions; rank 256 and residual rank 64; 194,908,160 parameters. Source OLMo2 uses the accepted FP16-load-to-FP32 execution domain; target Granite uses BF16-load-to-FP32. Both base models remain frozen and must match their accepted manifests.

Create a fresh AdamW with empty state, LR 1e-5, epsilon 1e-6, weight decay 0.01, foreach false, frozen helper defaults and gradient norm cap 1.0. Use only the accepted pure-KL objective `KL(P_native || P_mapped)` over exactly 64 continuation tokens. Runtime/training seed remains 2026100222, distinct from the new selection seed. Enable deterministic algorithms and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, with TF32 disabled and the accepted runtime controls unchanged. Run one predetermined pass of 2,048 updates, no tuning, early stopping, weight sweep, architecture change or checkpoint selection. Record `fresh_optimizer: true` and `optimizer_state_resumed: false`; distinguish new optimizer steps 1–2,048 from cumulative adapter updates 2,049–4,096. Save and freeze the final second-stage endpoint only, labeled `endpoint-04096`, with `prior_updates: 2048`, `added_updates: 2048`, `cumulative_updates: 4096` and `optimizer_steps: 2048`. Original source-only mapped-suffix proof, positive finite cache/adapter gradients, frozen source/recipient checks and resource barriers remain mandatory. Require the accepted endpoint-02048 stat identity and live tensor manifest to be unchanged before and after training/evaluation, and require a structural/change proof between the baseline and new endpoint.

## Execution phases and resource ceilings

1. Source-only capture: create exactly 2,112 new prefix-only OLMo caches, no historical cache reuse. DEV source-prefix preprocessing may occur here because it is frozen, label-free input preprocessing; no DEV continuation/target prediction, quality metric or recipient forward is permitted before the extended endpoint is frozen. No source or target parameter is trained in this phase.
2. Training: consume only the new 2,048 TRAIN cases under the schedule above. Its operative source-tensor input manifest must contain exactly those 2,048 TRAIN cache paths and reject every DEV cache path. Full capture acceptance/closure metadata may remain bound as provenance, but no DEV cache value may be loaded by training or influence normalization, order, schedule, thresholds, retries or checkpoint decisions. Accept the endpoint and physical cleanup before evaluation.
3. Evaluation: create 64 new shared native-full Granite references for the frozen fresh DEV cohort, freeze them before candidate scoring, then evaluate the accepted current endpoint and the extended endpoint against exactly those same references. No prior DEV/native tensors are reused.

Use H100 GPU1 UUID `GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e`, preserve PID68068 and the original lock at device64769/inode30718008. Preserve all unrelated services and GH200 PID25085. Never duplicate a running job. Retain 50GiB free GPU admission, 44GiB allocator ceiling, 43GiB own-GPU ceiling, 64GiB process RSS ceiling and available-host-memory floor, and 30GiB untouched disk reserve.

Before capture, compute exact source token totals and raw FP32 tensor bytes from the frozen rows, allow at most 1TiB of new capture tensors, and require free disk for the proven budget plus reserve. Capture has a 7,200-second outer and 7,080-second inner bound. Training has 5,400/5,280-second bounds and at most 1GiB for the new final checkpoint. Evaluation has 1,800/1,680-second bounds and at most 1GiB for 64 new native references. Each new physical collector is bounded to 600 seconds. Verify newly created tensor files once; stat/crosslink old tensor files only; transfer metadata only. Do not alter old accepted or failed experiments.

## Predeclared comparison and interpretation

Primary comparison is **extended endpoint versus current accepted endpoint**, never initialized-start versus extended endpoint. For each 32-case bucket preserve the existing relative arithmetic:

- Mean baseline-minus-extended KL at least 0.10.
- At least 20 paired cases have lower extended KL.
- Mean extended-minus-baseline NLL delta at most 0.05.
- At most 8 cases have NLL degradation above 0.10.
- On at least 20 cases the extended endpoint strictly beats all three controls in both KL and NLL: physical pre-adapter source zero, frozen within-bucket wrong source with the accepted resampler, and the original seeded-untrained adapter.
- Both candidates pass native full/cached parity on all 32 cases: KL within 1e-5, absolute NLL difference within 1e-4 and 64/64 argmax matches.

Report descriptive absolute references of mean KL ≤0.02 and mean native-relative NLL delta ≤0.02 for both candidates. Preserve exact case/control order, cached-suffix-only recipient evidence, model/adapter manifests, seeded-control invariance, original checkpoint identities, deterministic runtime settings and strict-zero cleanup.

After independent execution acceptance, use the accepted comparator's exact truth table: `OLMO_GRANITE_COVERAGE_EXTENSION_SUPPORTED` if all six gates pass in both buckets; otherwise `OLMO_GRANITE_COVERAGE_EXTENSION_HARMFUL_TRADEOFF` if both buckets pass both KL gates and at least one mean-NLL-preservation or large-NLL-degradation-count gate fails; otherwise `OLMO_GRANITE_COVERAGE_EXTENSION_NOT_SUPPORTED`. These labels apply only after provenance, finiteness and native-parity execution validity is accepted; invalid execution receives no scientific verdict. Initialized-start, original encounter measurements, intermediate training losses and absolute references cannot enter this classification. Both endpoint candidates use exactly the same native references, case order and donors; the extended endpoint must strictly beat finite controls in both metrics for the predeclared same-case count. Stop this fixed experiment after the final comparison. Do not extend training, retry a negative scientific result with changed seeds, or select favorable cases/checkpoints.

The strongest permitted positive claim is that this fixed optimizer-reset stage using additional disjoint TRAIN coverage improved held-out relative performance on this fresh cohort. It cannot prove a causal coverage mechanism, globally optimal layers, architecture sufficiency, route quality, general task accuracy or optimizer-continuous training. `quality_certified`, `qualification_allowed`, `route_qualified`, `promotion_allowed` and `winner_selected` remain false for every classification. The larger four-model task remains incomplete while any of its 48 required paths is unqualified.

## Frozen data and evidence bindings

The selected 2,112 cases contain 830,340 OLMo2 prefix tokens and require 870,674,595,840 raw FP32 bytes. All articles are unique and have zero overlap with the 13,140 historical identities collected in the independently reviewed exposure registry. Completeness is scoped to the task’s recorded JSON/JSONL article identities; it does not imply knowledge of undocumented exposures.

The files below are immutable inputs. Their physical SHA-256 values differ intentionally from canonical parsed-object digests recorded inside readiness receipts. The cases file freezes the TRAIN order and cyclic within-bucket DEV wrong-source donors.


- `data-audit-v1/candidate-selection-audit-v1.json`: 18523010 bytes; SHA-256 `5dac9292be025497a0e157c858374e45ddb14bbfaaea2b208d119842b5e498c7`.
- `data-audit-v1/exclusion-registry-v1.json`: 1219020 bytes; SHA-256 `e92813a646d85eb33f100c344041af2d7c525e186e69dae23c8d0dd579441b31`.
- `data-audit-v1/dependency-bindings-v1.json`: 8003 bytes; SHA-256 `38c22ac887ae029d3801d3d40dfba12763f19770beb1664dea7b85c0185ee1b1`.
- `exposure-closure-v1.json`: 3004 bytes; SHA-256 `697bdea969f83b90f2bb8cd32903f18efcb456e26ba381a979d5de66dd99e6ff`.
- `data-v1/cases-v1.json`: 18779153 bytes; SHA-256 `349df740d1fea4ca2a0bfb42afc34ccc9801e7e306efe051664fe8c62347d5fb`.
- `data-v1/data-construction-v1.json`: 1938 bytes; SHA-256 `c6a8bd5998ed41d0202ceb43c665eac50cd5da3d24fbb8182994ec2cb5189e64`.
- `data-v1/exclusions-v1.json`: 947060 bytes; SHA-256 `49ea93a96eb7b4deb2588e936cf954fa983721204951dd2e3ba5f508acf2480c`.
- `data-v1/data-readiness-v1.json`: 1293 bytes; SHA-256 `797100d4b016145d1bb2bef6c9c68b4421d5c88645aee41e81c11968dab95464`.

Comparison arithmetic reference: `../olmo-granite-route-v1/compare_route.py`, 6524 bytes, SHA-256 `248f9f70f8ecc699d7f8875124ea862a67d60855d5da1d1aff4710df33cdc85c`. The future evaluation wrapper must preserve this arithmetic and truth table while explicitly substituting current endpoint-02048 as baseline and endpoint-04096 as the extended candidate, with the coverage-extension labels above.

## Phase gates

Capture-specific independent approval binds this plan, cases and readiness file hashes. Its reviewed package must preserve prefix-only preprocessing, the exact 2,112 rows and the 1TiB storage cap. No recipient forward, adapter update, or DEV outcome evaluation is authorized by the capture package.

Before training starts, independently verify its operative source-tensor manifest contains exactly the 2,048 TRAIN paths and cannot load the 64 DEV cache values. Freeze and review the actual optimizer-reset implementation and training payload. Before evaluation starts, independently accept the new endpoint, freeze the exact comparison wrapper and payload, and verify the prescribed 64 fresh DEV cases/native references/controls and primary endpoint comparison. Code, configuration and payload hashes are bound in each phase-specific review; they may not change this scientific plan or its gates.
