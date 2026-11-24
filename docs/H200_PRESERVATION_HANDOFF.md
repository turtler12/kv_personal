# H200 LongBench2 preservation handoff

`tools/preserve_h200_longbench2.py` is a local-filesystem-only copy wrapper. It does not inspect or contact remote workloads. Each invocation preserves exactly one already-local file, verifies a caller-pinned SHA-256 before and after copying, creates the destination without overwriting it, and writes a new exclusive audit receipt.

## Required safety inputs

- `--preservation-root` must name an existing local directory. The destination and audit receipt must both be below it.
- Supply every canonical mapped shard file or containing directory with repeatable `--protect-path`. The wrapper rejects any destination or audit path that equals, contains, or is contained by a protected path.
- Destination and audit parent paths may not traverse symlinks.
- `--expected-sha256` must come from the completed artifact's trusted handoff. The wrapper never infers the pin.

## Preserve the two evidence files

Run once for the completed native shard and once for the noncanonical mapped evidence. Use separate destinations and receipts:

```bash
python tools/preserve_h200_longbench2.py \
  --source "$LOCAL_NATIVE_SHARD" \
  --destination "$PRESERVATION_ROOT/native/$(basename "$LOCAL_NATIVE_SHARD")" \
  --audit "$PRESERVATION_ROOT/audit/native.json" \
  --expected-sha256 "$NATIVE_SHA256" \
  --preservation-root "$PRESERVATION_ROOT" \
  --protect-path "$CANONICAL_MAPPED_SHARD_ROOT"

python tools/preserve_h200_longbench2.py \
  --source "$LOCAL_NONCANONICAL_MAPPED_EVIDENCE" \
  --destination "$PRESERVATION_ROOT/noncanonical-mapped/$(basename "$LOCAL_NONCANONICAL_MAPPED_EVIDENCE")" \
  --audit "$PRESERVATION_ROOT/audit/noncanonical-mapped.json" \
  --expected-sha256 "$MAPPED_EVIDENCE_SHA256" \
  --preservation-root "$PRESERVATION_ROOT" \
  --protect-path "$CANONICAL_MAPPED_SHARD_ROOT"
```

Add another `--protect-path` for each canonical path that must remain untouched. Do not point the preservation root at a live results tree.

## Expected behavior

Success prints the JSON receipt and records `network_contact: false`, the resolved preservation root, protected paths, byte count, digest, and whether the destination was created or an identical existing copy was verified. Any ambiguity exits nonzero. A checksum mismatch, existing conflicting destination, existing receipt, symlink traversal, out-of-root write, or protected-path overlap is rejected before an audit receipt is committed.
