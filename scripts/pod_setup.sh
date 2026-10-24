#!/bin/bash
# New-pod bootstrap, run ON the pod as root:
#
#   bash pod_setup.sh <pipeline.toml> [--takeover] [--no-run] [--checkout DIR]
#
# 1. code: clone branch lily (or $KVT_BRANCH) into DIR (default /root/kvc), or fast-forward an existing checkout
#    (never a worktree; agent forwarding with the GitHub key: `ssh-add ~/.ssh/id_ed25519_github; ssh -A ...`);
# 2. source scripts/env.sh (KVT_DURABLE / KVT_HOT and the local caches);
# 3. restore the prebuilt env artifact (scripts/venv), then uv sync --locked (+ the "scorers" extra, + "ptxas" when
#    Triton's bundled ptxas lacks the GPU, e.g. the B300) into
#    $KVT_HOT/_hot/venv with a LOCAL uv cache (a geesefs uv cache fails "Operation not permitted"), deleted afterwards;
# 4. in parallel: `kvt weights --pipeline P` (pinned revisions from configs/models into each model's own HF cache;
#    network) and `kvt restore --pipeline P` (the ONE serial /workspace reader: data pins, artifacts, resume state);
# 5. after the restore: the scorer environments (the DAG's scorer_env steps, through the runner), and
#    /nonexistent_path (BigCodeBench/536 test_case_7 expects it to exist, as on the old pods);
# 6. `kvt run P --plan`, then `kvt run P` detached (setsid nohup; log $KVT_HOT/_hot/runner.log) unless --no-run.
#
# Every log goes to $KVT_HOT/_hot/setup/. Re-running is safe: each piece skips what is already there.
set -uo pipefail

REPO_URL="ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git"
BRANCH="${KVT_BRANCH:-lily}"   # KVT_BRANCH=<branch>: another branch (e.g. a pre-TP backup: backup/pre-tp-20261022)
CHECKOUT="/root/kvc"
PIPELINE=""
TAKEOVER=""
RUN=1
while [ $# -gt 0 ]; do
  case "$1" in
    --takeover) TAKEOVER="--takeover" ;;
    --no-run) RUN=0 ;;
    --checkout) CHECKOUT="$2"; shift ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) [ -z "$PIPELINE" ] && PIPELINE="$1" || { echo "unexpected argument $1" >&2; exit 2; } ;;
  esac
  shift
done
[ -n "$PIPELINE" ] || { echo "usage: pod_setup.sh <pipeline.toml> [--takeover] [--no-run] [--checkout DIR]" >&2; exit 2; }

say() { echo "$(date -u +%FT%TZ) $*"; }

# -- 1. code ---------------------------------------------------------------------------------------------------------
if [ -d "$CHECKOUT/.git" ]; then
  git -C "$CHECKOUT" fetch -q origin "$BRANCH" && git -C "$CHECKOUT" checkout -q "$BRANCH" \
    && git -C "$CHECKOUT" merge -q --ff-only "origin/$BRANCH" || { say "git update of $CHECKOUT failed"; exit 1; }
else
  git clone -q --branch "$BRANCH" "$REPO_URL" "$CHECKOUT" || { say "git clone failed"; exit 1; }
fi
cd "$CHECKOUT" || exit 1
say "code: $(git rev-parse --short HEAD) on $BRANCH"
case "$PIPELINE" in /*) ;; *) PIPELINE="$CHECKOUT/$PIPELINE" ;; esac
[ -f "$PIPELINE" ] || { say "no pipeline file $PIPELINE"; exit 2; }

# -- 2. environment --------------------------------------------------------------------------------------------------
# shellcheck source=env.sh
source "$CHECKOUT/scripts/env.sh" || exit 1
LOGS="$KVT_HOT/_hot/setup"
mkdir -p "$LOGS" "$KVT_HOT"
timeout 20 stat "$KVT_DURABLE" > /dev/null 2>&1 || timeout 20 mkdir -p "$KVT_DURABLE" \
  || { say "durable root $KVT_DURABLE unreachable (stat timed out)"; exit 1; }
say "roots: durable=$KVT_DURABLE hot=$KVT_HOT"

# -- 3. venv ---------------------------------------------------------------------------------------------------------
command -v uv > /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh > "$LOGS/uv_install.log" 2>&1; \
  export PATH="$HOME/.local/bin:$PATH"; }
# One sequential /workspace read of the env artifact for this uv.lock (no PyPI); uv sync then installs only the editable
# kvt (or the lock delta from an older artifact, or everything when there is none).
bash "$CHECKOUT/scripts/venv/restore_env.sh" "$CHECKOUT" "$UV_PROJECT_ENVIRONMENT" > "$LOGS/venv_restore.log" 2>&1
say "venv restore rc=$?: $(tail -n 1 "$LOGS/venv_restore.log")"
UV_CACHE_DIR="$KVT_HOT/_hot/uv-cache" UV_CONCURRENT_DOWNLOADS=16 UV_HTTP_TIMEOUT=60 UV_HTTP_RETRIES=5 \
  uv sync --locked --extra scorers > "$LOGS/venv.log" 2>&1
VENV_RC=$?
# A GPU newer than Triton's bundled ptxas (the B300's sm_103a vs Triton 3.5.1's CUDA 12.8 ptxas): also the "ptxas"
# extra, a CUDA 12.9 ptxas that kvt.models.kernels.ensure_ptxas hands to Triton. Other pods (H200 sm_90a) skip the wheel.
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2> /dev/null | head -n 1 | tr -d ' .')
BUNDLED=$("$UV_PROJECT_ENVIRONMENT/bin/python" -c "import os, triton; \
print(os.path.join(os.path.dirname(triton.__file__), 'backends', 'nvidia', 'bin', 'ptxas'))" 2> /dev/null)
if [ $VENV_RC -eq 0 ] && [ -n "$CAP" ] && [ -x "$BUNDLED" ]; then
  ARCH="sm_$CAP"; [ "$CAP" -ge 90 ] && ARCH="${ARCH}a"
  if ! "$BUNDLED" --help 2> /dev/null | grep -qw "$ARCH"; then
    say "Triton's ptxas has no $ARCH: adding the ptxas extra"
    UV_CACHE_DIR="$KVT_HOT/_hot/uv-cache" UV_HTTP_TIMEOUT=60 UV_HTTP_RETRIES=5 \
      uv sync --locked --extra scorers --extra ptxas >> "$LOGS/venv.log" 2>&1
    VENV_RC=$?
  fi
fi
rm -rf "$KVT_HOT/_hot/uv-cache"
[ $VENV_RC -eq 0 ] || { say "uv sync failed (rc $VENV_RC): tail $LOGS/venv.log"; tail -n 20 "$LOGS/venv.log"; exit 1; }
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
"$PY" -c "import torch; n = torch.cuda.device_count(); print('torch', torch.__version__, 'gpus', n, \
[torch.cuda.get_device_name(i) for i in range(n)])" 2>&1 | tee -a "$LOGS/venv.log"
say "venv ok"

# -- 4. weights || restore -------------------------------------------------------------------------------------------
"$PY" -m kvt weights --pipeline "$PIPELINE" > "$LOGS/weights.log" 2>&1 & W=$!
"$PY" -m kvt restore --pipeline "$PIPELINE" > "$LOGS/restore.log" 2>&1 & R=$!
wait $R; RESTORE_RC=$?
say "restore rc=$RESTORE_RC: $(tail -n 1 "$LOGS/restore.log")"

# -- 5. scorer envs (need the restored data pins) --------------------------------------------------------------------
mkdir -p /nonexistent_path
"$PY" -m kvt run "$PIPELINE" --only scorer_env --no-restore $TAKEOVER > "$LOGS/scorer_envs.log" 2>&1
SCORER_RC=$?
say "scorer envs rc=$SCORER_RC: $(tail -n 1 "$LOGS/scorer_envs.log")"

wait $W; WEIGHTS_RC=$?
say "weights rc=$WEIGHTS_RC: $(tail -n 1 "$LOGS/weights.log")"
df -h / /dev/shm | tail -n 2
free -g | head -n 2

if [ $RESTORE_RC -ne 0 ] || [ $WEIGHTS_RC -ne 0 ]; then
  say "setup incomplete (restore rc $RESTORE_RC, weights rc $WEIGHTS_RC); not starting the runner"
  exit 1
fi

# -- 6. plan, then the runner ----------------------------------------------------------------------------------------
"$PY" -m kvt run "$PIPELINE" --plan > "$LOGS/plan.log" 2>&1 || { say "plan failed: see $LOGS/plan.log"; \
  grep -E '^(ERROR|WARNING)' "$LOGS/plan.log" | head -n 20; exit 1; }
say "plan ok: $(head -n 1 "$LOGS/plan.log")"
if [ $RUN -eq 1 ]; then
  setsid nohup "$PY" -m kvt run "$PIPELINE" $TAKEOVER > "$KVT_HOT/_hot/runner.log" 2>&1 < /dev/null &
  say "runner started (pid $!); log $KVT_HOT/_hot/runner.log; watch with: kvt status $PIPELINE"
fi
say SETUP_DONE
