# GPU runs on RunPod — the exact workflow

> **Current layout (since 2026-10-08):** the campaign artifacts live under `/workspace/lambda_OT/` (copied from
> Lambda): `KVT_MAPPER_ROOT=/workspace/lambda_OT/kvt/mappers`, `KVT_CACHE_ROOT=/workspace/lambda_OT/kvt/cache`,
> `HF_HOME=/workspace/lambda_OT/hf`, index in `/workspace/lambda_OT/kvt/index/`. Env scripts:
> `/workspace/kvenv-1006.sh` (4×H100 campaign pod, code in `/opt/kv_cache`) and `/workspace/kvenv-cpu.sh`
> (CPU/A5000 analysis pod, code in `/root/kv_cache`); template `tools/runpod_env.sh`. Queue: `tools/qmulti.py`.
> Run configs, caches and naming: `CLAUDE.md` §3–§6. The `/workspace/kvt/...` roots below are the older layout.

> **Fresh pod, 2026-10-09 on:** `bash tools/setup_pod.sh 1.7B 8B` on the pod (env `/workspace/kvenv-gpu.sh`, weights in
> `/dev/shm/hf-hub`, venv `/opt/kv-venv`). See CLAUDE.md §2 for the why; §2 below is the older recipe.

Authoritative guide for running this repo's GPU work on RunPod. Any agent: follow this
verbatim. It covers connecting, running `kvt`, getting results back, and the non-obvious
gotchas that will otherwise waste an hour each.

## Mental model

**Git is the single source of truth; your Mac and the pod are both just checkouts.** Never
sync machine↔machine. Big artifacts (model weights, KV captures, mappers, run outputs,
plots) never go in git — they live on the RunPod **network volume**.

### Three storage layers
| Layer | What | Persists? | Use for |
|---|---|---|---|
| `/`, `/opt` | local container SSD | ❌ wiped on pod terminate | the git **code clone** (`/opt/kv_cache`), the uv **venv** (`/opt/kv-venv`) |
| `/workspace` | **network volume** (`fuse.geesefs`, S3-backed) | ✅ survives pods, re-attaches | HF model cache, uv wheel cache, mappers, eval cache, run outputs, env/scripts |
| GitHub `TrustAI-Inc/kv_cache` (branch `lily`) | remote | ✅ | **code only** |

geesefs has **no chmod, no hardlinks, cannot host a `.git`, slow small-file IO** — which is
exactly why code+venv live on local disk and only big blobs live on `/workspace`.

## 1. Connect (SSH)

Deploy a pod with the network volume attached + a **CUDA 12.8** image
(`runpod/pytorch:...-cu1281-...-ubuntu2404`), GPU **≥ 24 GB**. Use the pod's
**"SSH over exposed TCP"** line and always add **`-A`** (agent forwarding) so git on the
pod can auth to GitHub as you:

```bash
# one-time on your Mac: load the (passphrase-protected) key into the agent + keychain
ssh-add --apple-use-keychain ~/.ssh/id_ed25519

# connect (IP/PORT come from the pod's Connect panel; they change per pod)
ssh -A -o StrictHostKeyChecking=accept-new root@<IP> -p <PORT>
```

Add your **public** key at GitHub → Settings → SSH keys and **authorize it for TrustAI-Inc
SSO** (org repos reject unauthorized keys).

**Gotcha — "Permission denied (publickey)" right after `Server accepts key`:** `~/.ssh`
perms too open for sshd StrictModes (common on fresh pods). Fix from the RunPod **web
terminal**:
```bash
mkdir -p /root/.ssh && chmod 700 /root/.ssh
chmod 600 /root/.ssh/authorized_keys && chown -R root:root /root/.ssh
```

## 2. One command to make the pod ready

Everything the pod needs is captured in two files on the volume (they persist):
`/workspace/kvenv.sh` (env) and `/workspace/setup-pod.sh` (clone/pull code + build venv).

```bash
ssh -A root@<IP> -p <PORT>
bash /workspace/setup-pod.sh      # git pull to /opt/kv_cache + uv sync the local venv (~1 min, cached wheels)
```

`setup-pod.sh` (already on the volume; recreate it if the volume is new):
```bash
#!/usr/bin/env bash
set -euo pipefail
source /workspace/kvenv.sh
mkdir -p "$HF_HOME" "$UV_CACHE_DIR"
if [ -d /opt/kv_cache/.git ]; then
  git -C /opt/kv_cache pull --ff-only || echo "WARN: resolve git state manually"
else
  git clone --filter=blob:none --no-checkout -b lily git@github.com:TrustAI-Inc/kv_cache.git /opt/kv_cache
  git -C /opt/kv_cache sparse-checkout init --cone
  git -C /opt/kv_cache sparse-checkout set kvt research configs docs tests
  git -C /opt/kv_cache checkout lily
fi
cd /opt/kv_cache && uv sync --project research/kv-transfer --locked
echo "READY code=/opt/kv_cache venv=$UV_PROJECT_ENVIRONMENT"
```

`/workspace/kvenv.sh`:
```bash
export HF_HOME=/workspace/hf                 # model cache (volume, persists)
export UV_PROJECT_ENVIRONMENT=/opt/kv-venv   # venv on LOCAL disk (geesefs can't link)
export UV_CACHE_DIR=/workspace/uv-cache      # wheel cache (volume, no re-download on new pods)
export KVT_MAPPER_ROOT=/workspace/kvt/mappers
export KVT_CACHE_ROOT=/workspace/kvt/cache
export KVT_RUN_ROOT=/workspace/kvt/runs
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/opt/kv_cache/research      # for the legacy research package
```

## 3. Run GPU jobs (the `kvt` toolkit)

Always: `source /workspace/kvenv.sh && cd /opt/kv_cache`, then prefix with
`uv run --project research/kv-transfer python -m kvt`. Models are named by the registry
(`0.6B 1.7B 4B 8B 14B 32B`, in `kvt/registry.py`).

```bash
KV="uv run --project research/kv-transfer python -m kvt"

# Learn a mapper (sweeps k candidates, selects best on held-out FineWeb, caches every k). Method + preset are required.
$KV learn --prefill 0.6B --decode 1.7B --map-method ridge --calibration fineweb-1k

# QA benchmarks: native-small (A-A) / transfer (A-B) / native-big (B-B), with bootstrap CIs.
$KV evaluate-benchmark --prefill 0.6B --decode 1.7B --map-method ridge --calibration fineweb-1k \
    --benchmarks hellaswag piqa arc_challenge --examples 500

# LM metrics (A-B vs B-B on WikiText); latency (CUDA-synced transfer vs baseline prefill).
$KV evaluate-lm --prefill 0.6B --decode 1.7B --prompts 50
$KV timing --prefill 0.6B --decode 1.7B --map-method ridge --calibration fineweb-1k --benchmarks piqa   # TTFT, same rows + mapper

# Heatmaps (prefill x decode accuracy per benchmark), read from the cache.
$KV plot --benchmarks hellaswag piqa arc_challenge --models 0.6B 1.7B 4B
```

Notes:
- **Eval is cache-aware + resumable**: each (arm, models, mapper, prompt) result is cached
  per prompt (`/workspace/kvt/cache/native/<model>/` and `.../transfer/<A>-to-<B>/`). A
  rerun recomputes nothing; a fully-cached run loads **no models**. `--examples N` composes
  (N=500 reuses the first 100). `learn` caches every fitted k and early-stops the sweep.
- **24 GB fits** 0.6B→{1.7B,4B,8B} (one decode model at a time). 32B needs a bigger card.
- Artifacts live under `/workspace/kvt/` (`mappers/`, `cache/`, `runs/`, `plots/`).

### Long runs (background) + progress
GPU jobs can run hours; launch detached and poll:
```bash
nohup bash -c 'source /workspace/kvenv.sh; cd /opt/kv_cache; <KV ...>' > /workspace/kvt/run.log 2>&1 &
```
Track progress by **cache counts**, not the log (Python stdout is block-buffered under
`nohup`; prefix `PYTHONUNBUFFERED=1` if you need live logs):
```bash
python3 -c "import json;print(len(json.load(open('/workspace/kvt/cache/transfer/0.6B-to-1.7B/piqa.json'))))"
# learn sweep progress: ls /workspace/kvt/mappers/<A>-to-<B>/ and cat its manifest.json
```

## 4. Get results back to your Mac

- **Heatmaps**: from your Mac run `tools/kvt_plot.sh` — it runs `kvt plot` on the pod and
  `scp`s the PNGs into `./plots/`. Pod connection via env `KVT_POD`/`KVT_PORT`:
  ```bash
  KVT_POD=root@<IP> KVT_PORT=<PORT> bash tools/kvt_plot.sh --benchmarks hellaswag piqa arc_challenge --models 0.6B 1.7B 4B
  ```
- **Tables**: re-run `evaluate-benchmark` over SSH (fully cached → instant, no GPU) and read
  stdout, or `scp` `/workspace/kvt/runs/<ts>-*/result.json`.

## 5. Code sync (no rsync)

Edit on your Mac on branch **`lily`** → commit → **push** → `git pull` on the pod. Code
flows one way (Mac → git → pod); the pod produces artifacts, not code.

**Pushing from the Mac:** `origin` is the SSH URL, but **port 22 is often blocked** on this
network — push via GitHub's **443** endpoint:
```bash
git push ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git lily
```
(The pod's own `git pull` uses port 22 fine via the forwarded agent.)

## 6. Agent gotchas (hard-won)

- **`pkill` self-match:** `pkill -f "python -m kvt"` also matches the SSH command carrying
  that string → it kills your own session (exit 255, nothing runs). Use the bracket trick so
  the pattern can't match itself: `pkill -f '[k]vt evaluate'`, `pkill -f '[c]hain.sh'`.
- **nohup stdout is buffered** → use cache files / the mapper `manifest.json` for progress,
  or set `PYTHONUNBUFFERED=1`.
- **geesefs**: run scripts with `bash x.sh` (no `+x`); keep the venv and any `.git` on local
  disk; the "`Operation not permitted`" chmod warnings during HF downloads are harmless.
- **Agent-forwarded SSH can blip** (exit 255 with no output) — just retry.

## 7. Cost & lifecycle
- The **network volume bills continuously** (storage) even with no pod; delete it to stop.
- A pod bills per second running; **stop** pauses compute (volume persists), **terminate**
  frees it (local `/`, `/opt` wiped — rebuilt by `setup-pod.sh`).
- Volume is **single-attach** (one pod at a time) and **region-locked**.

## Current provisioning (example — IP/PORT change per pod)
Volume holds: `kvenv.sh`, `setup-pod.sh`, `uv-cache/` (preseeded wheels), `hf/` (Qwen3
0.6B/1.7B/4B downloaded), `kvt/{mappers,cache,runs,plots}/`. Code at `/opt/kv_cache`
(clone of `lily`). A recent pod was `root@81.27.69.179 -p 50855` — always take the live
IP/PORT from the RunPod Connect panel.
