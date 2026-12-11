# Customer package artifacts

This directory contains the versioned Docker package for mapped prefill from `Qwen/Qwen3-1.7B` to `Qwen/Qwen3-8B`.

## Versioned in Git

- Dockerfile and Docker Compose deployment
- Authenticated nginx API boundary
- Exact `kvt` runtime snapshot from commit `3efa8e6e561f6ac46dfb9d01f139007d8df6c4c6`
- Customer guide, quickstart, examples, manifest, checksums, and H100 acceptance results
- One-command `start.sh` and `stop.sh` launch controls

## Mapper artifact

The mapper remains outside normal Git history because it is approximately 2.3 GiB and exceeds GitHub's regular-file limits. It is now published as a separate public Hugging Face artifact and downloaded automatically by `start.sh`.

- Filename: `G2n8sup1k.safetensors`
- SHA-256: `9cb42f6e83a5804c8e33966d579ffcd41b9ad4ab82df7f1d8efc5a5179e4fab6`
- Semantic digest: `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`
- Public artifact: `turtler12/onetriangle-qwen3-1.7b-to-8b-prefill-mapper`
- Internal R2 backup: `onetriangle-research/lily_vm/_home/kvt_untracked_20261019/weights/G2n8sup1k.safetensors`

The runtime downloads the public artifact automatically, then rejects it unless its exact file hash and embedded mapper metadata match.

## Download size

The Docker source package is small. The launcher separately downloads the 2.3 GiB mapper, the pinned Qwen model snapshots, and container layers. Safetensors model data is already densely encoded, so wrapping the mapper in another ZIP would not materially reduce its size.
