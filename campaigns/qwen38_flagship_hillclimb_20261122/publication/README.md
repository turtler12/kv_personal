# Final artifact publication

`tool.py` publishes a directory beneath a caller-selected R2 prefix and verifies the result without credentials.

```bash
python campaigns/qwen38_flagship_hillclimb_20261122/publication/tool.py publish \
  /path/to/final-artifacts r2:BUCKET/PUBLIC_PREFIX

# If preverified large maps already exist in R2 and must not be staged locally:
python campaigns/qwen38_flagship_hillclimb_20261122/publication/tool.py publish \
  /path/to/local-small-artifacts r2:BUCKET/NEW_PUBLIC_PREFIX \
  --external-inventory /path/to/external-objects.json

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

## Preverified external objects

`--external-inventory` adds large objects to the same deterministic publication manifest without downloading them. The
inventory is strict JSON with no additional fields:

```json
{
  "schema": "kvt-campaign-external-objects-v1",
  "source": "r2:BUCKET/EXISTING_PREVERIFIED_PREFIX",
  "files": [
    {
      "path": "campaign/maps/example/map.bin",
      "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
      "size": 123456789
    }
  ]
}
```

Each `path` is both relative to `source` and the final publication prefix. Entries require an exact nonnegative byte size
and lowercase SHA-256. Before copying, the tool rejects unsafe, duplicate, reserved, or locally overlapping paths, source
and destination prefix overlap, different rclone remotes, and any nonempty destination. It confirms each source object has
exactly the inventoried size, then uses immutable rclone `copyto` with server-side copying enabled. Local small files are
uploaded normally. `publication-manifest.json`, containing both local and external files sorted by path, is still uploaded
last. The inventory SHA-256 values must come from the prior byte-for-byte verification record. Final credential-free public
verification remains the end-to-end digest check.

For the flagship benchmark's map-only external metadata mode, this must be the exact same inventory file supplied to
`assemble_results.py --external-inventory` and `build_benchmark_spec.py --external-inventory`. Those tools require exactly
the three expected map paths, unique map IDs, exact path/size/SHA-256 matches, and an `external: "preverified"` declaration
that pins the SHA-256 of this inventory file. They never open or fabricate absent map bytes. Map records, task pins, result
artifacts, and scores remain local and are verified normally.

Use a new destination prefix when artifact contents intentionally change. Do not repoint an already published prefix.
