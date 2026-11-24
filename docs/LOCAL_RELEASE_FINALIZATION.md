# Local release finalization runbook

`tools/finalize_local_release.py` materializes the release directly from the two authoritative provider roots. It performs local filesystem operations only.

## Provider roots

- `--lambda-mapped-root` is the complete canonical mapped TP2 root from Lambda. Pass the mixed base/shard root unchanged. Every file under it is preserved, including the canonical H200-produced mapped row, which remains mapped evidence rather than a native result.
- `--h200-native-root` is the H200 preservation root containing the native TP2 shard. The preservation root is valid as the native provider root, so no separate native-union step is required.
- There is no mapped-union input and the finalizer does not create a mapped-union output.

## Finalize

```bash
python tools/finalize_local_release.py \
  --lambda-mapped-root "$LAMBDA_MIXED_MAPPED_ROOT" \
  --h200-native-root "$H200_PRESERVATION_ROOT" \
  --destination "$LOCAL_RELEASE_ROOT"
```

The destination must not exist, overlap either provider root, or sit inside either provider root. The provider roots must be distinct and non-overlapping.

## Output layout

- `lambda-mapped/` is a byte-for-byte materialization of the Lambda mixed base/shard root.
- `h200-native/` is a byte-for-byte materialization of the H200 preserved root.
- `RELEASE.json` records every copied relative path, byte count, and SHA-256, identifies both provider roots, and records `network_contact: false`.

## Safety guarantees

The finalizer rejects symlinks and special files, detects source changes during hashing or copying, verifies every destination checksum, and stages the entire release before one rename. It never overwrites an existing release. Any failure removes the incomplete staging tree while leaving both provider roots untouched. No discovery, download, upload, or other network operation occurs.
