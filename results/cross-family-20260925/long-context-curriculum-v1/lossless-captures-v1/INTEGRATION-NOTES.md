# Lossless capture integration notes

Status: feasibility mapping only. This does not authorize a new dataset, capture run, or training run. A future candidate must freeze a new runner and protocol; the existing capture corpus, `curriculum_data.py`, `train_runner.py`, `train_runner_v2.py`, objective, dtypes, shapes, ordering, schedule, and checkpoints remain unchanged.

## Existing boundaries

- Raw capture publication is localized to `training-v1/train_runner.py:467-540`. Each `exp.capture([case])[0]` is serialized with `torch.save`, then described by `curriculum_data.capture_manifest_entry`; the manifest is written and fully verified after all shards exist.
- Raw loading is localized to `training-v1/curriculum_data.py:165-236` and `training-v1/train_runner_v2.py:514-547,577-584`. `DiskCaptureSequence` requires the exact raw-manifest schema and uses `torch.load(..., mmap=True)`. It cannot read compressed shards.
- The capture enters the scientific computation at `training-v1/train_runner_v2.py:839-862`, as the `capture` argument to the unchanged one-step callable. This is the only training-loop substitution point needed.
- Milestone checkpoints are created at `training-v1/train_runner_v2.py:894-896`. The current runner calls `exp.save` directly; a future runner needs a separately frozen exclusive/atomic publication wrapper if atomic checkpoints are required.

## Minimal additive capture writer

A future runner should replace only the storage portion after `exp.capture`:

1. Serialize the single in-memory capture to a private raw spool in the new capture output directory.
2. Call the existing public `capture_manifest_entry` on that spool. This preserves the exact geometry, CPU dtype, tensor shape, and token-count validation.
3. Call `capture_codec.encode_file(raw_spool, compressed_shard)`. Store its complete returned metadata, including both hashes and byte counts, in the new entry.
4. Publish progress only after the compressed shard is durable. Delete that operation's raw spool in `finally`, then release the capture. Keep only compressed shards.
5. Write the new ordered manifest and completion record last. Bind the codec source, new manifest schema, cases, models, checkpoint, archived implementation, and future runner in the new protocol.

The new manifest should use a new schema rather than overloading `cross-family-sharded-captures/v1`. Each ordered entry needs `index`, `case_id`, compressed relative `path`, the complete codec metadata, and the existing scientific fields `source`, `target`, `source_tokens`, and `target_tokens`. The manifest `identity` should retain the existing source, target, train-case hash, checkpoint hash, alignment, and attention values. Storage identity belongs in the new schema/protocol and must not alter scientific identity.

`encode_file` writes its `.partial` in the destination directory and publishes with an exclusive hard link. The link is another name for the same inode, so publication does not duplicate the compressed payload. Capture-stage live disk is therefore completed compressed shards plus one raw spool plus one compressed partial/current shard, journals, and the required reserve. It never requires a persistent raw corpus.

Successful hard-link publication is the commit point. A later temporary-cleanup failure raises `CommittedCaptureCleanupError` carrying `committed=True`, destination, owned temporary path, and full codec metadata. The future runner must record that committed failure and stop its normal publication flow; it must neither retry to the same destination nor delete that destination to roll back. Reconcile only the operation's temporary when safe. Before accepting the committed artifact, verify its current bytes against the recorded metadata, since another process could have replaced its path. Preserve the error and chained cause; retain any unremoved temporary in disk accounting until cleanup is confirmed.

## Minimal additive loader

Do not adapt this through `DiskCaptureSequence.__getitem__`: that interface returns mmap-backed tensors after the loader has returned, while `decode_to_verified_spool` removes its spool on context exit.

Add a future-runner-owned context manager with this shape:

```python
with captures.open_verified(document_index) as capture:
    record = microbatch_training_step(..., capture=capture, ...)
```

`open_verified` must:

1. Recheck ordered case identity and compressed path metadata.
2. Enter `decode_to_verified_spool(..., spool_dir=<new-run scratch>)`; the codec verifies compressed and restored hashes and lengths before yielding.
3. Load the spool with `torch.load(..., map_location="cpu", weights_only=True, mmap=True)`.
4. Reuse `capture_manifest_entry` against the loaded object and spool, comparing its raw hash/bytes, tensor metadata, and token counts with the compressed-manifest entry. This avoids depending on private `curriculum_data` functions while preserving its exact geometry validation.
5. Yield the capture across the complete eight-question microbatch call. After the optimizer step and MPS cleanup return, delete all capture/tensor references and collect them before leaving the decode context.

The future runner should fully decode and validate every ordered shard once during CPU preflight, then repeat compressed/raw hash and geometry validation on every training access. This is intentionally more work than the raw loader and remains outside the scientific computation.

The context boundary is mandatory. Unlinking an mmap spool while tensors remain live may appear to work on POSIX, but the filesystem blocks remain allocated invisibly until the mappings close. It also makes disk accounting and failure cleanup unreliable. The one-step callable completes all capture transfers, forward/backward work, optimizer update, garbage collection, and MPS synchronization before returning, so wrapping that complete call is the narrow safe lifetime.

## Disk admission accounting

The existing 128-shard raw corpus is 10,226,461,312 bytes; its largest shard is 174,575,317 bytes. The four retained training checkpoints are each 331,760,758 bytes, or 1,327,043,032 bytes total. These measurements describe existing artifacts and do not predict a compression ratio.

For capture, admit only if:

```text
free bytes >= required reserve
            + final/proven upper bound for the compressed corpus
            + largest raw serialization spool
            + largest compressed partial/current shard
            + manifests, journals, and explicit concurrency headroom
```

For training, admit only if:

```text
free bytes >= required reserve
            + complete compressed corpus
            + largest decoded raw spool
            + all retained checkpoints
            + one checkpoint publication temporary when it is additional
            + logs, manifests, and explicit concurrency headroom
```

Use the maximum of phase peaks only when the future runner proves they cannot overlap. Close the capture context before checkpoint publication so a decoded spool cannot coexist with the checkpoint temporary. An exclusive same-directory link/rename of a completed checkpoint temporary does not duplicate its blocks; during the fourth equal-size milestone the retained-plus-current checkpoint payload is four files, not five. Budget an extra checkpoint-sized payload if the chosen publication procedure copies rather than links/renames, or if it retains an additional selected-checkpoint copy.

Admission must use actual compressed sizes or a conservative proven bound over the exact future shards. A sample compression ratio cannot lower the 30 GiB reserve, and the prior 20.45 GB raw estimate for a larger candidate is not an approved storage budget.

## Required focused tests in the future runner

- Ordered manifest, identity, case, geometry, dtype, token-count, compressed hash, and restored raw hash failures all fail before training.
- A shard changed after preflight fails again on access.
- The decoded spool exists throughout the one-step call and is removed after success, loader failure, training failure, and interruption cleanup.
- A retained mmap tensor cannot escape `open_verified`; checkpoint publication starts only after the spool is gone.
- Capture publication never overwrites or rolls back a destination. Precommit failure cleanup touches only owned raw/partial files; postcommit cleanup failure is recorded explicitly, never mistaken for an absent destination, and never deletes a concurrent replacement.
- Disk admission covers capture and training phase peaks with the full reserve and rejects an insufficient bound.

## Codec API needed by the future runner

The current `encode_file(source, destination, *, chunk_bytes=...) -> metadata` and `decode_to_verified_spool(source, metadata, *, spool_dir=...) -> context manager[Path]` are sufficient when the caller also handles `CommittedCaptureCleanupError` as specified above. The future protocol should bind the codec file hash and record returned metadata or committed-exception metadata verbatim. Exporting `SCHEMA` is optional; the manifest can bind the complete per-entry metadata without importing that constant.
