# Qwen3 → Granite: fixed repeat-pass bridge diagnostic

Status: **prospective design only**. This plan selects no data, reads no tensor value, runs no model, builds no payload, and authorizes no remote or GPU action. Every artifact and result must keep `quality_certified`, `qualification_allowed`, `route_qualified`, `winner_selected`, and `promotion_allowed` false.

## Question and evidence boundary

Evaluate one existing historical checkpoint, the independently accepted step-576 endpoint, on the exact already frozen repeat-pass DEV64. Append its 64 five-arm rows to the accepted step-1,536 and step-2,496 DEV rows without rerunning either accepted candidate. This creates one same-cohort bridge across steps 576, 1,536, and 2,496; it performs no training and does not reuse the DEV cohort for selection, tuning, or any update.

The accepted repeat-pass comparison reports absolute mean mapped-native KL gains of `0.030564050190150738` and `0.029041755944490433` in the approximately-256 and approximately-512 buckets. These fail the frozen minimum absolute gain of `0.10`; the threshold is an absolute KL difference, not a percentage. The repeat endpoint nevertheless has strict paired KL improvements in `26/32` and `22/32` DEV cases, and every DEV case passes native parity and beats all source controls. On the reused TRAIN-fit diagnostic, the corresponding gains are `0.11542844260111451` and `0.11701509496197104`, with `32/32` strict paired improvements in both buckets. The accepted classification is `REPEAT_PASS_NOT_SUPPORTED`, and `mechanism_identified` is false.

The earlier step-576→1,536 comparison passed the same relative gates on a different frozen DEV cohort, with mean KL gains `0.11643169540911913` and `0.11063780961558223`. Because that comparison used a different cohort, it cannot show whether the smaller repeat-pass gains reflect an intervention difference or cohort variation. Evaluating step 576 on the current repeat-pass DEV64 closes that measurement gap. A stronger 576→1,536 contrast than 1,536→2,496 on this same cohort would support the bounded observation that the accepted fresh-coverage-plus-update intervention generalized more than the fixed repeat pass. It would not isolate coverage, update count, starting state, or optimizer reset. Similar gains across both intervals would instead show that the earlier cross-cohort difference was not stable on this cohort. Neither outcome establishes a cause, certifies quality, or licenses more same-data epochs.

## Fixed candidate and immutable lineage

The only evaluated candidate is `current_endpoint_00576`, checkpoint SHA-256 `3bf235b5d37c0d5229b823ae642696b791ad1f4e577f5f10e692fc1650bc6f98`, 278,287,737 bytes. Its accepted endpoint metadata binds 576 cumulative pure-KL updates, normalized-depth mapping, runtime seed `2026100222`, and `PositionAwareAdapter(36,2048,40,2048,rank=256,residual_rank=64)`. Its accepted training physical closure binds the original remote stat identity: device `64769`, inode `28025483`, mtime_ns `1791018019415201870`, and the exact accepted checkpoint path. Its accepted training result, physical closure, independent acceptance, endpoint-freeze receipt, and prior evaluation comparison are immutable prerequisites.

Preserve the accepted Qwen/Qwen3-4B-Instruct-2507 revision `cdbee75f17c01a7cc42f958dc650907174af0554`, Granite 3.3 8B Instruct revision `51dd4bc2ade4059a6bd87649d68aa11e4fb2529b`, artifact manifests, execution precision, source-key normalization, layer-zero anchor, sparse alignment, FiLM path, rank, residual rank, normalized-depth source map, renderers, scorer, and 64-token target geometry. Load no alternative checkpoint and perform no checkpoint conversion.

Before use, validate the checkpoint against its accepted metadata and require its current regular nonsymlink stat identity to equal the exact accepted original identity. Bracket the load with same-descriptor `fstat` and path `lstat` checks using `O_NOFOLLOW`, then require the same identity after evaluation. A changed path, byte count, device, inode, or mtime is a stop condition. The bridge must not hash, copy, stage, archive, or transport checkpoint tensor bytes.

The five-arm evaluation also loads the accepted `seeded_untrained` control checkpoint, SHA-256 `097cb1f6192fc6755de3f675b61df60aa356815f6bca258c513fe1c5c3a61cf3`, 278,287,609 bytes. Its accepted seeded-control identity, the accepted repeat evaluation checkpoint-identities receipt, and the repeat evaluation physical closure independently agree on remote path `/home/ubuntu/model-mesh-20260926/qwen-granite-adapter-fit-map-retry-v1/attempt-v1/run-v1/training/adapter-seeded-untrained.pt`, device `64769`, inode `28024586`, and mtime_ns `1791007404477189683`. Require that exact current regular nonsymlink stat identity. Bracket the seeded-control load with the same `O_NOFOLLOW`, same-descriptor `fstat`, path `lstat`, and after-load identity checks. Its tensor bytes are also historical and receive zero hashes, copies, staging, archives, or transport.

## Frozen cohort, tensors, controls, and order

Use the accepted repeat-pass DEV64 exactly as frozen by candidate SHA-256 `5e979b0bf273822d916051f1f696e9fe08e00e00bc8961e411f33d4bd492a52b`, independent acceptance, and ordered case-ID digest `27b99a70bbb03154cef24e8a9d70d5bd0fdc3aad5eb5be063ec4639f6b765705`. Preserve all 64 cases, order, 32/32 bucket split, eight cases per bucket/quartile, target IDs, correct source association, and deterministic within-bucket cyclic donor plan. Run no selector and introduce no replacement, resampling choice, or new article.

Reuse exactly the 64 accepted DEV source captures and the 64 accepted DEV native-reference tensors from the repeat-pass evaluation. The prior physical closure contains 128 source stat identities because it covered DEV64 and TRAIN-fit64; this bridge loads only the DEV64 subset selected by exact case-to-source bindings in the accepted DEV source manifest. The other 64 TRAIN source identities remain metadata-only and are never loaded. Reuse the DEV manifests, case-to-file bindings, target traces, stat identities, and frozen-native receipt. These 128 DEV tensor files plus the step-576 and seeded-untrained checkpoints total 130 historical tensors: validate accepted metadata plus exact current regular-file identity before and after each load, with zero new content hashes, copies, transport, archives, or tensor files. The content hashes already recorded by their original producers remain metadata crosslinks and must not be recomputed by this study.

Evaluate `current_endpoint_00576` once and only once, producing exactly 64 metadata rows in frozen case order. Every row retains the accepted five arms:

1. `native_cached`;
2. `mapped_correct_source`;
3. `physical_source_zero` before the adapter;
4. `within_bucket_wrong_source` using the already frozen donor and accepted geometry resampling;
5. the accepted normalized-depth `seeded_untrained` control.

Preserve source-only transfer, zero recipient prefix tokens forwarded by mapped and control arms, cached-suffix recipient execution, exact native-reference identity, physical source-zero evidence, wrong-source provenance, seeded-control immutability, model immutability, adapter before/after equality, and strict-zero cleanup. The fixed candidate order contains only `current_endpoint_00576`. Do not rerun step 1,536 or step 2,496. Their accepted measurement files, adapter receipts, result, physical closure, acceptance, config, and comparison are read-only metadata inputs to the later comparison.

## Comparisons and fixed gates

Report the ordered descriptive trajectory `current_endpoint_00576`, `accepted_endpoint_01536`, `repeat_pass_endpoint_02496` on the identical DEV64. The new comparison is step 576→1,536. The already accepted step 1,536→2,496 comparison must replay byte-for-byte from its accepted rows; adding the bridge candidate may not change its values or classification.

Replay the existing gates separately in each 32-case bucket for step 576→1,536:

1. absolute mean mapped-native KL gain `mean(KL_576 - KL_1536) >= 0.10`;
2. at least `20/32` strict paired KL improvements;
3. mean step-1,536-minus-step-576 native-relative NLL delta at most `0.05`;
4. at most eight cases with NLL degradation greater than `0.10`;
5. step 1,536 strictly beats physical-zero, wrong-source, and seeded-untrained in both KL and NLL on at least `20/32` identical cases;
6. native parity passes `32/32` for both candidates.

Native parity remains KL at most `1e-5`, absolute NLL delta at most `1e-4`, and 64/64 target-token argmax matches per case. Report mean mapped-native KL at most `0.02` and mean native-relative NLL delta at most `0.02` as descriptive absolute references only. No aggregate can override a bucket, parity, provenance, physical, or cleanup failure. The bridge is a diagnostic; it cannot change any qualification flag or select a winner.

## Resources, outputs, and closure

Preserve the accepted GH200 UUID `GPU-6921986c-762e-7cca-b03f-abc354e13109`, empty external-owner baseline, lock path/device/inode, 50 GiB minimum free memory, 44 GiB allocator ceiling, 43 GiB own-process ceiling, 64 GiB RSS and host-available bounds, 30 GiB disk reserve, runtime controls, disabled TF32, deterministic algorithms, process ownership checks, and strict-zero success and failure cleanup. Require fresh admission and independent readiness before any later execution.

The accepted four-candidate, 256-row evaluation completed in about 462 seconds; its individual DEV candidates took about 94 seconds each. Fix outer/inner bounds at `900/780` seconds for this one-candidate, 64-row diagnostic. A timeout is a preserved failure and cannot trigger an implicit retry.

The only scientific output is one 64-row metadata measurement file plus bounded metadata receipts for config, admission, resources, model/checkpoint/control identities, lifecycle, and cleanup. There is no endpoint, optimizer state, source capture, native reference, or other tensor output. Collection must validate every metadata prerequisite before reading any historical tensor binding, transfer metadata only, prove task processes absent and the original lock released, and preserve failures. Historical tensor content hash counts, copied tensors, transported tensors, and newly created tensors must all be zero. Physical closure must report exactly 64 DEV source files, 64 DEV native-reference files, and two checkpoint files statted; it must reject any TRAIN source load.

## Phase gates and stop conditions

Independent prospective review is required before implementation. Later code, tests, config, payload, CPU validation, fresh admission, and independent launch readiness require separate review. Execution remains blocked until all those artifacts exist and every accepted binding in `prospective-inputs-v1.json` rehashes exactly.

Stop on a changed accepted byte binding; checkpoint, source, native-reference, donor, case, target, scorer, helper, model, lock, or resource mismatch; a symlink or nonregular file; stat drift; tensor copy/hash/transport; unexpected candidate or row; training, selection, capture, or native creation; parity/provenance/control failure; nonfinite value; timeout; process/resource violation; or nonzero cleanup. Stop after one independently accepted bridge comparison. No result authorizes data selection, retraining, another DEV reuse, a threshold change, or a causal or quality claim.
