# Post-completion H200 preservation

Run this local-only step only after `execute_native_tp2_h200_plan.py` has written a successful `98/98` `summary.json`. Supply both SHA-256 pins independently. Every output path must be new, and both output parent directories must already exist as real directories.

```bash
uv run python campaigns/qwen38_flagship_hillclimb_20261122/preserve_completed_h200_outputs.py \
  --source-root "$H200_KVT_ROOT" \
  --completion-summary "$H200_EXECUTOR_OUTPUT/summary.json" \
  --destination "$H200_PRESERVED_ROOT" \
  --checksum-record "$H200_PRESERVED_CHECKSUMS" \
  --expected-native-sha256 "$H200_NATIVE_SHARD_SHA256" \
  --expected-mapped-sha256 "$H200_MAPPED_TEST_SHA256"
```

The wrapper fails closed unless the executor summary reports exact native completion. It preserves the native shard byte-for-byte at:

```text
results/parity_mrcr200@off/native/qwen3.8-27b/5513c3da75df92dd.shard0.jsonl
```

The single mapped LongBench2 H200 test row is deliberately absent from its canonical mapped result path. It is retained only as noncanonical evidence at:

```text
evidence/h200-mapped-longbench2/results/parity_longbench2_200@off/mapped/qwen3.5-4b__qwen3.8-27b/640dc53e1d51a76b.shard0.jsonl
```

This separation prevents `union_mapped_tp2_results.py` from treating the H200 test row as a canonical mapped contributor. The wrapper refuses symlinks, checksum drift, source mutation, existing destinations, and existing checksum records. It commits the root without replacement and invokes `write_preserved_root_checksums.py` through its `write_record` API. A checksum-record failure rolls back the newly committed root.
