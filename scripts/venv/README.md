# Prebuilt Python environment (scripts/venv)

A new pod gets the kvt environment from ONE file on the durable volume instead of downloading torch and the nvidia-*
CUDA wheels from PyPI / download.pytorch.org (where downloads sometimes stall for many minutes).

    $KVT_DURABLE/envs/kvt-env-py3.12-x86_64-<sha256(uv.lock)[:16]>.tar.zst   # relocatable venv + its own CPython 3.12
    $KVT_DURABLE/envs/kvt-env-py3.12-x86_64-<...>.manifest                  # size, versions, build info; written last

- `restore_env.sh REPO DEST`: one sequential read + local extract into DEST, then `verify_env.py` (every installed
  package is in uv.lock, every direct requirement is installed, torch/transformers import, a CUDA matmul matches CPU).
  If no artifact matches the lock, it restores the newest older one as a seed, so `uv sync` downloads only what the
  lock changed. If nothing exists it does nothing (exit 1) and `uv sync` builds from scratch. If DEST already holds a
  working env it leaves it alone. Always run `uv sync --locked --extra scorers` after it: that installs the editable
  kvt project (not in the artifact) and checks everything else in milliseconds.
- `build_env_artifact.sh [REPO] [--force]`: builds the env for the lock (seeded from the newest older artifact when one
  exists) and uploads the artifact. It is a no-op if the artifact already exists.

**When uv.lock changes**, run this once on any GPU pod, as the only /workspace writer (it needs about 11 GB free on /root):

    bash scripts/venv/build_env_artifact.sh

Until then, new pods start from the previous artifact plus a delta `uv sync`. To delete an old artifact, remove both of
its files (`rm $KVT_DURABLE/envs/<old key>.*`).

Measured on a 1x4090 pod (2026-10-20, healthy network): cold build 25-29 s (uv-managed CPython plus `uv sync` from an
empty cache), pack 18 s (7.6 GB -> 3.1 GB, zstd -9), upload 16 s. Restore 18-28 s, verify 2 s, then `uv sync` 0.7 s.
pod_setup's whole venv step took 21 s. The artifact pays off when PyPI or fastly stalls: the restore never touches the
network, except for the small hatchling download that `uv sync` needs to build the editable kvt.

Notes:
- Only pyvenv.cfg's `home` names an absolute path. restore rewrites it, and `bin/python` is a relative link to the bundled
  `DEST/python`. Entry-point scripts are relocatable (`uv venv --relocatable`). If you move a restored env, rewrite
  `home` (or restore again). The base image's Python and torch are never used.
- torch is the cu128 build, so the pod needs an NVIDIA driver that supports CUDA 12.8 (driver 570 or newer). The same
  is true for a plain `uv sync`. If the driver is older, the verify step fails with "torch.cuda.is_available() is False".
- Needs `zstd` on the pod (the RunPod images ship it). The python-build-standalone CPython and the manylinux_2_28 wheels
  need glibc 2.28 or newer.

Scorer side-envs (DevEval py3.9, BigCodeBench py3.10): they are built by the runner's `scorer_env` steps under
`$KVT_HOT/_hot/scorer_envs/<scorer>@<version>/` with absolute paths (pip shebangs, pyvenv.cfg home). Because
KVT_HOT is the same on every pod, the same trick works without relocation. After a pod builds one, store the directory
as one file: `tar -C $KVT_HOT/_hot/scorer_envs -cf - <scorer>@<version> | zstd -T0 -9 > $KVT_DURABLE/envs/scorer-<scorer>@<version>.tar.zst`.
On a new pod, extract it to the same path (`zstd -dc < ... | tar -x --no-same-owner -C $KVT_HOT/_hot/scorer_envs`),
provided its base interpreter exists there: `/usr/bin/python3.9` from the image for DevEval, or `uv python install
3.10` for BigCodeBench. Wiring this into the runner belongs to kvt.pipeline. It is not done here.

vLLM side venv (GLM-5.3 injection engine), separate from the kvt env and uv.lock: `bash scripts/venv/install_vllm.sh
[/root/venv-vllm]` on the pod (local disk only), then `source /root/venv-vllm/env.sh` before a GPU run (CUDA_HOME = the
venv's CUDA 13.0 nvcc for DeepGEMM's JIT). All 206 wheels are pinned with sha256 in the script and fetched over ranged
connections (`fetch_wheels.py`); it ends with CPU-only checks (`verify_vllm.py`). Re-running is a no-op in ~40 s.
