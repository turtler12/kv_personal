# CUDA mechanism input staging notes

This package stages input bytes only. It does not load a model, decode a capture, invoke CUDA, launch the diagnostic, or certify a result. The source files remain in place, and no local transport archive is created.

## Closure

`staging-upload-manifest-v1.json` contains exactly 35 files and 9,968,490,500 bytes:

- 24 selected zlib-compressed source-capture shards: 1,575,624,826 bytes.
- Selected step-256 FP32 mapper checkpoint: 331,969,187 bytes.
- Ten exact public Qwen3 artifact files for revision `cdbee75f17c01a7cc42f958dc650907174af0554`: 8,060,896,487 bytes.

Every record has the local logical path, resolved source path, SHA256, byte count, canonical remote relative path, and full intended destination. Hugging Face snapshot symlinks are permitted only for the ten explicitly marked local model sources; their exact resolved blob paths and contents are bound. Uploaded, incoming, and final remote files must all be regular files, never symlinks.

The two authorized hosts are `192.222.52.111` (preferred H100 GPU1) and `192.222.58.253` (GH200 staging source/fallback). Both use this new destination tree:

`/home/ubuntu/model-mesh-20260926/long-context-mechanism-cuda-v1/inputs-v1`

The exact incoming tree is:

`/home/ubuntu/model-mesh-20260926/long-context-mechanism-cuda-v1/incoming-v1`

The manifest and staging script live outside the incoming tree. The incoming tree must contain exactly the 35 declared relative paths and no extra file, directory symlink, or file symlink.

## Procedure for each host

First run the local source verification. It reads every source and follows only the explicitly bound Qwen snapshot symlinks:

```text
research/kv-transfer/.venv/bin/python \
  results/cross-family-20260925/long-context-diversity-v1/mechanism-diagnostic-v1/cuda-port-v1/input-staging-v1.py \
  --manifest results/cross-family-20260925/long-context-diversity-v1/mechanism-diagnostic-v1/cuda-port-v1/staging-upload-manifest-v1.json \
  --mode verify-local
```

Upload each manifest record directly to its `remote_incoming_root` relative path, dereferencing local Qwen symlinks into regular file bytes. Do not use an archive and do not publish directly into `inputs-v1`. Upload the manifest and script separately under the task root. Root owns these remote copy commands and their transport receipts.

Before staging, require the task root and incoming root to be real directories, and require `inputs-v1` and the chosen receipt path to be absent even as broken symlinks. Then run on the corresponding host:

```text
python input-staging-v1.py \
  --manifest staging-upload-manifest-v1.json \
  --mode stage \
  --host HOST_IP \
  --incoming-root /home/ubuntu/model-mesh-20260926/long-context-mechanism-cuda-v1/incoming-v1 \
  --destination-root /home/ubuntu/model-mesh-20260926/long-context-mechanism-cuda-v1/inputs-v1 \
  --receipt HOST_SPECIFIC_INPUT_STAGING_RECEIPT.json
```

The script verifies the complete incoming closure before creating the destination. It then copies every file with exclusive `xb` creation, fsyncs it, and re-verifies the exact final closure. Ordinary validation failures leave no destination. An actual I/O failure may leave a partial destination as durable failure evidence; recovery uses a new versioned destination rather than overwriting it.

## Runner protocol handoff

The future runner protocol must bind:

1. This staging script and manifest by exact SHA256 and bytes.
2. The host-specific staging receipt, including the authorized host, destination, exact 35-file closure, 9,968,490,500 verified bytes, exclusive publication, and `gpu_started=false`/`model_loaded=false`.
3. Every file row from the manifest, not only aggregate counts. Before importing Torch or Transformers, the runner must rehash all ten Qwen artifacts, the mapper, and all 24 compressed shards at the final destination.
4. `input-mapping-v1.json`, prepared metadata, capture manifest, zlib codec, capture store, capture-data geometry, scorer, exact cases, frozen MPS failure, and the new CUDA implementation/protocol reviews.
5. H100 device index 1 and UUID `GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e` for the preferred execution. Staging on both hosts does not authorize a launch or permit device fallback.

At runtime, decode only the current selected shard through the bound lossless codec into a private verified spool. The maximum raw spool is 174,575,621 bytes. Remove it in `finally`; do not persist a decoded corpus. Staging receipts prove byte availability only and carry no training, quality, route, latency, or ETA claim.

