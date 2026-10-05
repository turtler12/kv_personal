# RunPod setup (task-agnostic)

How to run this repo's GPU work on RunPod cleanly, spin up a new pod fast, and
avoid code drift between your Mac, the pod, and GitHub. Nothing here is specific
to any one experiment — it's the environment, not the task.

## Mental model (read this first)

**Git is the single source of truth. Your Mac and the pod are just checkouts.**
You never sync machine↔machine; each machine syncs to git. Big artifacts
(model weights, KV captures, fitted mappers, run outputs) never go in git — they
live on the RunPod **network volume**.

### Three storage layers

| Layer | What it is | Persists? | Speed | Put here |
|---|---|---|---|---|
| `/workspace` | **network volume**, `fuse.geesefs` (S3-backed) | ✅ survives pod termination; re-attaches to new pods | slow for many small files; **no hardlinks, no chmod** | git checkout, HF model cache, uv wheel cache, run artifacts |
| `/` , `/opt` | local container SSD (overlay) | ❌ wiped when the pod is terminated | fast | the Python **venv** (required — geesefs can't do uv linking), hot scratch |
| GitHub (`TrustAI-Inc/kv_cache`) | remote | ✅ | — | **code only** |

The geesefs quirks drive every non-obvious decision below: the venv must sit on
local disk, the wheel cache sits on the volume so rebuilds skip re-downloading,
and anything the repo writes with many small files is slow on `/workspace`.

## The env file (lives on the volume, persists)

`/workspace/kvenv.sh` — source it in every shell before running anything:

```bash
# Source this on any pod that has the network volume attached.
export HF_HOME=/workspace/hf                 # model cache on the volume (persists)
export UV_PROJECT_ENVIRONMENT=/opt/kv-venv   # venv on LOCAL disk (geesefs can't link)
export UV_CACHE_DIR=/workspace/uv-cache      # wheel cache on the volume (no re-download on new pods)
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/workspace/kv_cache/research
```

## First-time setup (brand-new network volume)

Do this once per volume. Later pods skip to the fast path.

1. **Create a Network Volume** in your region (e.g. 150–250 GB), then deploy a pod
   **with that volume attached**. Image: a **CUDA 12.8** PyTorch image
   (e.g. `runpod/pytorch:...-cu1281-...-ubuntu2404`) — the repo pins the `cu128`
   torch wheel. GPU: any **≥ 24 GB** card for small pairs; bigger for larger ones.
2. **Connect** (see SSH section below).
3. **Get the code onto the volume via git** (source of truth). Easiest auth for a
   private repo is a PAT embedded in the clone URL (the volume is private to you):
   ```bash
   cd /workspace
   git clone -b lily https://<GITHUB_PAT>@github.com/TrustAI-Inc/kv_cache.git kv_cache
   ```
   (Alternative: a GitHub **deploy key**. Because geesefs files are world-readable
   and un-chmod-able, ssh will reject a private key stored on `/workspace`; copy it
   to local disk and `chmod 600` it at pod start, then
   `GIT_SSH_COMMAND="ssh -i /opt/gh_deploy -o IdentitiesOnly=yes" git ...`.)
4. **Write `/workspace/kvenv.sh`** (contents above) and **`/workspace/setup-pod.sh`**
   (contents below).
5. **Build the env** — first time downloads wheels into the volume cache:
   ```bash
   source /workspace/kvenv.sh
   cd /workspace/kv_cache && uv sync --project research/kv-transfer --locked
   ```

## Fast path (every subsequent pod)

Because the volume already has the code, the wheel cache, and the model cache:

1. Deploy a pod with the **same network volume** attached + the cu128 image.
2. Connect, then:
   ```bash
   bash /workspace/setup-pod.sh
   ```
   That sources the env, `git pull`s, and rebuilds the local-disk venv from the
   cached wheels (~1 min, no downloads). It prints `READY ...` when done.
3. Run your task (see below).
4. **Stop or terminate the pod** when done — the volume and everything on it
   persist. Terminating also wipes `/opt/kv-venv`, which `setup-pod.sh` rebuilds.

`/workspace/setup-pod.sh` (invoke with `bash`, since geesefs can't mark it +x):

```bash
#!/usr/bin/env bash
set -euo pipefail
source /workspace/kvenv.sh
mkdir -p /opt "$HF_HOME" "$UV_CACHE_DIR"
cd /workspace/kv_cache
[ -d .git ] && { git pull --ff-only || echo "WARN: git pull skipped; resolve manually"; }
uv sync --project research/kv-transfer --locked
echo "READY  venv=$UV_PROJECT_ENVIRONMENT  code=$(pwd)  HF_HOME=$HF_HOME"
```

## Running commands

Always source the env and run through uv:

```bash
source /workspace/kvenv.sh
cd /workspace/kv_cache
uv run --project research/kv-transfer python -m <module> ...
```

Two repo-specific flags that bite on RunPod:
- Pass **`--allow-24gb`** to the `real_kv_transfer` CLI on a 24 GB card (otherwise
  it enforces the 48 GB acceptance profile).
- The CLI's `doctor` wants **≥ 95 GiB free local disk at the run dir's parent**.
  The container disk may be just under that, so put the run dir on the volume:
  `--run-dir /workspace/runs/<name>`.

## Code sync workflow (no more rsync)

The initial code copy was a one-time `rsync`/`tar` bootstrap. Steady state is git:

- **Edit locally** (your Mac, with agents) on branch **`lily`** → `git commit` →
  `git push`.
- **On the pod**: `git pull` (or just `bash /workspace/setup-pod.sh`) → run.
- **Code flows one direction**: Mac → git → pod. The pod *pulls* and produces
  **artifacts**, not code. This is what prevents conflicts.

### Avoiding the "local agent changed code vs. pod version" problem
- Commit before you sync; don't leave uncommitted edits on both sides.
- If you must hotfix **on the pod**, `commit` + `push` from the pod, then `pull`
  on the Mac — never edit the same files in both places uncommitted.
- Record the **commit SHA** a run was produced from (`git rev-parse HEAD`); the
  pipeline's manifests already capture run provenance, so pair them.
- Conflicts then surface as explicit `git` conflicts, not silent drift.

Artifacts (`/workspace/hf`, `/workspace/runs`, mappers) stay on the volume and are
**not** gitted. Pull select results down to your Mac with `scp`/`rsync` when needed.

## Connecting via SSH

RunPod shows two SSH lines under the pod's **Connect** tab. Use the **"SSH over
exposed TCP"** one (`ssh root@<IP> -p <PORT> ...`) — it supports `scp`/`rsync`;
the proxy one does not.

One-time on your Mac — if your key has a passphrase, load it into the agent (the
`--apple-use-keychain` saves it so you're not re-prompted after reboots):
```bash
ssh-add --apple-use-keychain ~/.ssh/id_ed25519
ssh-add -l   # confirm it's listed
```

Add your **public** key in RunPod → **Settings → SSH Public Keys** *before* the
pod boots (keys are injected at boot; add-then-restart if you forgot).

**Gotcha — "Permission denied (publickey)" right after `Server accepts key`:** the
key is present but `~/.ssh` perms are too open for sshd's StrictModes (common on
fresh pods). Fix from the RunPod **web terminal**:
```bash
mkdir -p /root/.ssh && chmod 700 /root/.ssh
chmod 600 /root/.ssh/authorized_keys && chown -R root:root /root/.ssh
```
Then SSH works without a restart. (`authorized_keys` lives on local disk, so this
may recur on a brand-new pod; the web-terminal one-liner is the reliable fix.)

## Costs & lifecycle

- **Network volume bills continuously** (storage) even with no pod running — that's
  the price of persistence and fast spin-ups. Delete the volume to stop that.
- A pod bills per second while running; **stop** pauses compute billing (volume
  persists), **terminate** frees the pod entirely (local `/`, `/opt` wiped).
- The volume is **single-attach** (one pod at a time) and **region-locked** (only
  attaches in the region it was created). Pick a region with the GPUs you want.

## geesefs gotchas (why things are the way they are)

- **No hardlinks** → uv can't build a venv on `/workspace`; venv goes on `/opt`.
- **No chmod** → scripts on the volume run via `bash script.sh`, not `./script.sh`;
  and private SSH keys can't live there (ssh rejects world-readable keys).
- **Slow for many small files** → keep the venv and any hot scratch on local disk;
  the volume is for the git checkout, model cache, wheel cache, and run outputs.
- **Files show as `nobody:nogroup`, mode `0666`** — expected, not a bug.

## Current state of this volume (as provisioned)

Already on `/workspace` and ready to reuse:
- `kv_cache/` — code (currently a bootstrapped subset: `research/` + `configs/`;
  convert to a full `git clone -b lily` per "First-time setup" step 3 for the git
  workflow).
- `kvenv.sh`, `setup-pod.sh` — env + fast-path script.
- `uv-cache/` — ~7 GB of preseeded wheels (torch cu128, transformers, …).
- `hf/` — Hugging Face model cache.
- `runs/` — put run dirs here (`--run-dir /workspace/runs/<name>`).
