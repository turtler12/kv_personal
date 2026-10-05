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
| `/` , `/opt` | local container SSD (overlay) | ❌ wiped when the pod is terminated | fast | the **git clone of the code**, the Python **venv**, hot scratch |
| `/workspace` | **network volume**, `fuse.geesefs` (S3-backed) | ✅ survives pod termination; re-attaches to new pods | slow for many small files; **no hardlinks, no chmod, can't host a git repo** | HF model cache, uv wheel cache, run artifacts, env/script files |
| GitHub (`TrustAI-Inc/kv_cache`) | remote | ✅ | — | **code only** |

The geesefs limitations drive every non-obvious decision here:
- **no chmod** → git can't create a repo on it (`chmod .git/config.lock failed`),
  so the **code clone lives on local disk** and is re-cloned/pulled per pod. The
  code is tiny (~6 MB with a sparse checkout) and always one clone from source of
  truth, so making it ephemeral is a feature, not a cost.
- **no hardlinks** → the uv venv also lives on local disk.
- **slow small-file IO** → keep the volume for a few big things (model cache, wheel
  cache, run outputs), not for a working tree.

## The env file (lives on the volume, persists)

`/workspace/kvenv.sh` — source it in every shell before running anything:

```bash
# Source this on any pod that has the network volume attached.
export HF_HOME=/workspace/hf                 # model cache on the volume (persists)
export UV_PROJECT_ENVIRONMENT=/opt/kv-venv   # venv on LOCAL disk (geesefs can't link)
export UV_CACHE_DIR=/workspace/uv-cache      # wheel cache on the volume (no re-download on new pods)
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/opt/kv_cache/research     # the local git clone
```

## GitHub auth from the pod: SSH agent forwarding (no secrets on the pod)

The pod authenticates to GitHub using **your Mac's key, forwarded over SSH** — so
no private key or token is ever stored on the pod or the volume.

One-time on your Mac:
- Load your key into the agent (passphrase saved to Keychain):
  `ssh-add --apple-use-keychain ~/.ssh/id_ed25519`
- Add the **public** key at GitHub → Settings → SSH keys, and **authorize it for
  the TrustAI-Inc SAML SSO** (org private repos reject unauthorized keys).

Then always connect to the pod with **`-A`** (agent forwarding):
```bash
ssh -A root@<IP> -p <PORT>
```
On the pod, `git clone git@github.com:...` / `git pull` then just work.
(Alternatives if you can't forward an agent: a PAT in an HTTPS URL, or a deploy
key copied to local disk and `chmod 600`'d — neither can live on geesefs.)

## First-time setup (brand-new network volume)

Do this once per volume. Later pods use the fast path.

1. **Create a Network Volume** in your region (~150–250 GB), then deploy a pod
   **with that volume attached**. Image: a **CUDA 12.8** PyTorch image
   (e.g. `runpod/pytorch:...-cu1281-...-ubuntu2404`); GPU **≥ 24 GB**.
2. **Connect with agent forwarding**: `ssh -A root@<IP> -p <PORT>`
   (see the SSH gotcha below if the key is rejected).
3. **Write `/workspace/kvenv.sh`** (contents above) and **`/workspace/setup-pod.sh`**
   (contents below).
4. **Run the setup script** — clones the code to local disk and builds the env
   (first time downloads wheels into the volume cache):
   ```bash
   bash /workspace/setup-pod.sh
   ```

## Fast path (every subsequent pod)

1. Deploy a pod with the **same network volume** attached + the cu128 image.
2. `ssh -A root@<IP> -p <PORT>` and fix SSH perms if needed (below).
3. `bash /workspace/setup-pod.sh` — clones/pulls the code to `/opt/kv_cache` and
   rebuilds the local venv from the cached wheels (~1 min, no downloads). Prints
   `READY ...`.
4. Run your task (below).
5. **Stop or terminate** the pod — the volume persists; `setup-pod.sh` rebuilds the
   local-disk pieces next time.

`/workspace/setup-pod.sh` (invoke with `bash`; geesefs can't mark it +x):

```bash
#!/usr/bin/env bash
set -euo pipefail
source /workspace/kvenv.sh
mkdir -p "$HF_HOME" "$UV_CACHE_DIR"
# Code on LOCAL disk (geesefs can't host a .git). Clone once, pull thereafter.
# Requires agent forwarding (ssh -A) so git can auth to GitHub as you.
if [ -d /opt/kv_cache/.git ]; then
  git -C /opt/kv_cache pull --ff-only || echo "WARN: git pull skipped; resolve manually"
else
  git clone --filter=blob:none --no-checkout -b lily \
    git@github.com:TrustAI-Inc/kv_cache.git /opt/kv_cache
  git -C /opt/kv_cache sparse-checkout init --cone
  git -C /opt/kv_cache sparse-checkout set research configs docs
  git -C /opt/kv_cache checkout lily
fi
cd /opt/kv_cache
uv sync --project research/kv-transfer --locked
echo "READY  code=/opt/kv_cache  venv=$UV_PROJECT_ENVIRONMENT  HF_HOME=$HF_HOME"
```

## Running commands

```bash
source /workspace/kvenv.sh
cd /opt/kv_cache
uv run --project research/kv-transfer python -m <module> ...
```

Two repo-specific flags that bite on RunPod:
- Pass **`--allow-24gb`** to the `real_kv_transfer` CLI on a 24 GB card (otherwise
  it enforces the 48 GB acceptance profile).
- The CLI's `doctor` wants **≥ 95 GiB free local disk at the run dir's parent**.
  Put the run dir on the volume: `--run-dir /workspace/runs/<name>`.

## Code sync workflow (no more rsync)

- **Edit locally** (your Mac, with agents) on branch **`lily`** → `git commit` →
  `git push`.
- **On the pod**: `bash /workspace/setup-pod.sh` (or `git -C /opt/kv_cache pull`) →
  run.
- **Code flows one direction**: Mac → git → pod. The pod *pulls* code and produces
  **artifacts**, not code. This is what prevents conflicts.

### Avoiding "local agent changed code vs. pod version"
- Commit before you sync; don't leave uncommitted edits on both sides.
- If you must hotfix **on the pod**, `commit` + `push` from the pod, then `pull` on
  the Mac — never edit the same files in both places uncommitted.
- Record the **commit SHA** a run came from (`git -C /opt/kv_cache rev-parse HEAD`);
  the pipeline's manifests already capture run provenance, so pair them.

Artifacts (`/workspace/hf`, `/workspace/runs`, mappers) stay on the volume and are
**not** gitted. Pull select results to your Mac with `scp`/`rsync` when needed.

## Connecting via SSH

Use the pod's **"SSH over exposed TCP"** line (`ssh root@<IP> -p <PORT>`), and add
**`-A`** so git on the pod can use your forwarded key.

**Gotcha — "Permission denied (publickey)" right after `Server accepts key`:** the
key is present but `~/.ssh` perms are too open for sshd's StrictModes (common on
fresh pods). Fix from the RunPod **web terminal**:
```bash
mkdir -p /root/.ssh && chmod 700 /root/.ssh
chmod 600 /root/.ssh/authorized_keys && chown -R root:root /root/.ssh
```
Then SSH works without a restart. (`authorized_keys` is on local disk, so this can
recur on a brand-new pod.)

## Costs & lifecycle

- **Network volume bills continuously** (storage) even with no pod running — the
  price of persistence and fast spin-ups. Delete the volume to stop that.
- A pod bills per second while running; **stop** pauses compute (volume persists),
  **terminate** frees the pod (local `/`, `/opt` wiped).
- The volume is **single-attach** (one pod at a time) and **region-locked** (only
  attaches in the region it was created).

## geesefs gotchas (why things are the way they are)

- **No chmod** → git can't host a repo on `/workspace`; code clone goes on local
  disk. Scripts run via `bash x.sh`, not `./x.sh`. Private SSH keys can't live
  there (ssh rejects world-readable keys).
- **No hardlinks** → uv venv goes on local disk too.
- **Slow for many small files** → volume is for the model cache, wheel cache, and
  run outputs; not a working tree.
- Files show as `nobody:nogroup`, mode `0666` — expected.

## Current state of this volume (as provisioned)

On `/workspace` (persists, reuse on any new pod):
- `kvenv.sh`, `setup-pod.sh` — env + fast-path script.
- `uv-cache/` — ~7 GB preseeded wheels (torch cu128, transformers, …).
- `hf/` — Hugging Face model cache (Qwen3-0.6B / 1.7B already downloaded).
- `runs/` — put run dirs here (`--run-dir /workspace/runs/<name>`).

Code lives on local disk at `/opt/kv_cache` (git clone of `lily`), recreated per
pod by `setup-pod.sh`.
