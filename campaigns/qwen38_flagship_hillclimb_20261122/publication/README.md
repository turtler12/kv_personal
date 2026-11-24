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

## Direct fail-closed R2 publisher

`r2_publisher.py` is the prepared direct S3-compatible publisher. It does not read rclone configuration, command-line
credentials, dotenv files, or checked-in configuration. Remote configuration is accepted only through these environment
variables:

- `R2_ENDPOINT_URL`: HTTPS R2 S3 endpoint without embedded credentials
- `R2_ACCESS_KEY_ID`: R2 access key ID
- `R2_SECRET_ACCESS_KEY`: R2 secret access key
- `R2_BUCKET`: destination bucket name
- `R2_BASE_PREFIX`: safe base prefix such as `flagship/releases`

The runtime also needs `boto3`; it is imported only when a real client is created. Do not put credentials in shell history.
Set them through the deployment secret manager, then run:

```bash
python campaigns/qwen38_flagship_hillclimb_20261122/publication/r2_publisher.py \
  /path/to/final-artifacts qwen38-final
```

The publisher computes a deterministic manifest, allocates
`R2_BASE_PREFIX/<release-id>-<manifest-sha-prefix>-<random-nonce>`, confirms that prefix is empty, and uploads every object
with the S3 `If-None-Match: *` precondition. It sends the SHA-256 through the S3 checksum field and object metadata, then
checks the reported size, metadata checksum, object checksum, and a freshly downloaded byte stream. The manifest is uploaded
and verified last. Any missing configuration, existing key, failed precondition, missing checksum, size mismatch, metadata
mismatch, or content mismatch stops publication. Provider exception text is not printed, so credential-bearing diagnostics
cannot leak through this tool.

The tool never lists or deletes outside the newly generated prefix and has no overwrite, sync, purge, or delete path. A failed
attempt may leave an incomplete unique prefix. Treat it as abandoned and run again to allocate a different prefix. Local tests
use an in-memory fake client and do not access Cloudflare or credentials:

```bash
python -m pytest tests/campaigns/test_qwen38_flagship_r2_publisher.py
```
