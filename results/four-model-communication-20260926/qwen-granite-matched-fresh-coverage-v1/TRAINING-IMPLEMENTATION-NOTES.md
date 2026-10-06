# Fixed matched-fresh training implementation

This records the implementation seam for the already approved PLAN.md. It does
not change the scientific plan or qualify any route. No training payload may be
frozen before independent acceptance of the current source capture.

Use the accepted `qwen-granite-repeat-pass-v1/training-v1/training_phase.py`
execution loop: normalized-depth PositionAwareAdapter(36,2048,40,2048), rank256,
residual64, FP32 source/adapter, pure KL with online Granite teacher and64 scored
tokens, seed2026100222, fresh AdamW lr1e-5/eps1e-6/betas(.9,.999)/weight_decay.01,
foreach false, clip1.0. Start only from the accepted step1536 checkpoint
c93b2718ce7fe98ff2cfaaccff768fb31ab316e6dd058bd376b1e128f6c4e27f. Perform exactly
960 updates and produce one fresh_coverage_endpoint_02496. Do not load/retrain
the historical repeat2496 control during training.

The accepted cases file is SHA9860b6072800e92749486fbeffe310ac86405844724991e60cee229eed7ea1db.
Its exact960-row schedule digest is
c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32. Both the frozen
training_order and the execution schedule of step/epoch/case_id have that digest.
Never sort training_ids again. Natural TRAIN quartile counts are256:[26,109,199,146]
and512:[29,186,167,98]; DEV remains eight cases in each of eight strata.

After capture acceptance, derive one operative manifest from the accepted full
1024-record manifest, selecting only records in operative_training_ids order.
Exactly960 operative records may be loaded; all64 DEV IDs and paths must be
excluded from the loadable records. DEV exclusion metadata is permissible but
must never become a load input. The full manifest is metadata lineage only.
Use matched-fresh capture/combined-manifest schemas and
matched_fresh_new_source_capture provenance. Bind capture result, physical
closure and independent acceptance, data acceptance, and the full manifest.

Replace old path-stat/torch.load(path) seams with O_NOFOLLOW single-descriptor
loads for all960 historical source files and the step1536 checkpoint. Compare
fstat before/after and current lstat to the accepted identity; torch.load must
read the verified file object. Preserve post-use identity checks. Historical
tensors/checkpoints get zero new content hashes, copies or transport. The
seeded control is stat-only and is never loaded in this training phase.

Use a distinct matched-fresh training root and study-specific metadata schemas.
Retain exact clip arithmetic, positive finite adapter/cache gradients,
cached-suffix-only and zero-recipient-prefix-forward proofs, frozen target model,
fresh optimizer first/final state proofs, source provenance, endpoint-change
proof, exact960 update journal, DEV tensor values loaded=0, and strict cleanup.

Use the actual frozen cohort storage bound172609310253 bytes, the maximum of
the plan baseline and exact geometry, with serialized bound140397055533 and
separate30GiB reserve. Preserve GH UUID GPU-6921986c-762e-7cca-b03f-abc354e13109,
empty external-owner baseline, lock64769/19190451, 50GiB admission, 44GiB
allocator/43GiB process/64GiB RSS and host memory, and3600/3480 time limits.

Do not create DEV native references or evaluate candidates until the new
training endpoint is independently accepted. All five qualification flags stay
false; the later frozen comparison decides its declared relative gates and
reports absolute quality separately.
