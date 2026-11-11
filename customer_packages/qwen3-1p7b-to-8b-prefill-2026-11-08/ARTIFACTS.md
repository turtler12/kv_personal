# Customer package artifacts

This directory contains the versioned Docker package for mapped prefill from `Qwen/Qwen3-1.7B` to `Qwen/Qwen3-8B`.

## Versioned in Git

- Dockerfile and Docker Compose deployment
- Authenticated nginx API boundary
- Exact `kvt` runtime snapshot from commit `3efa8e6e561f6ac46dfb9d01f139007d8df6c4c6`
- Customer guide, quickstart, examples, manifest, checksums, and H100 acceptance results
- `dist/Qwen3-1p7B-to-8B-Prefill-Customer-Package-2026-11-08.zip`, which contains the runtime package without proprietary mapper weights

## Mapper artifact

The mapper remains outside normal Git history because it is approximately 2.3 GiB and exceeds GitHub's regular-file limits. It is now published as a separate public Hugging Face artifact and downloaded automatically by `start.sh`.

- Filename: `G2n8sup1k.safetensors`
- SHA-256: `9cb42f6e83a5804c8e33966d579ffcd41b9ad4ab82df7f1d8efc5a5179e4fab6`
- Semantic digest: `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`
- Public artifact: `turtler12/onetriangle-qwen3-1.7b-to-8b-prefill-mapper`
- Internal R2 backup: `onetriangle-research/lily_vm/_home/kvt_untracked_20261019/weights/G2n8sup1k.safetensors`

The runtime downloads the public artifact automatically, then rejects it unless its exact file hash and embedded mapper metadata match.

## Why the complete customer ZIP is 2.3 GiB

The complete Downloads ZIP contains the 2.3 GiB mapper. The Docker runtime package itself is only about 746 KiB compressed and does not include Qwen model weights. The earlier 27B customer package was similarly small because it contained Docker/configuration files and API instructions, not the proprietary mapper or model weights.

Safetensors files are already densely encoded, so ZIP compression does not materially reduce the mapper size.
