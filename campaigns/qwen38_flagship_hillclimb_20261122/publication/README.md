# Final artifact publication

`tool.py` publishes a directory beneath a caller-selected R2 prefix and verifies the result without credentials.

```bash
python campaigns/qwen38_flagship_hillclimb_20261122/publication/tool.py publish \
  /path/to/final-artifacts r2:BUCKET/PUBLIC_PREFIX

python campaigns/qwen38_flagship_hillclimb_20261122/publication/tool.py verify \
  https://PUBLIC_HOST/PUBLIC_PREFIX
```

Publication requires `rclone` and whatever R2 credentials/configuration the caller normally supplies. The tool never reads,
prints, or writes credential values. Tests do not require credentials. Verification performs only unauthenticated HTTP GETs.

Safety and resume behavior:

- Every payload file is uploaded with `rclone copyto --immutable`. Existing matching objects are retained, interrupted runs can
  be repeated, and a different object at the same key causes failure instead of replacement.
- Uploads never use sync, purge, or delete operations.
- Symbolic links, empty trees, unsafe paths, and a source-provided `publication-manifest.json` are rejected.
- The deterministic manifest is uploaded last and acts as the publication commit marker. It records each relative path, byte
  count, and SHA-256 digest.
- Public verification fetches that manifest and checks the size and SHA-256 of every listed object.

Use a new destination prefix when artifact contents intentionally change. Do not repoint an already published prefix.
