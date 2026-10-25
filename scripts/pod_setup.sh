#!/bin/bash
# New-pod bootstrap, run ON the pod as root:
#
#   bash pod_setup.sh <pipeline.toml> [<pipeline2.toml> ...] [--takeover] [--no-run] [--checkout DIR]
#   (from the lead VM: scripts/pod.sh <pod> setup <pipeline.toml> ...)
#
# 1. code: clone branch lily (or $KVT_BRANCH) into DIR (default /root/kvc), or fast-forward an existing checkout (a
#    failed fetch only warns: the checkout runs as it is), then re-exec the checkout's own pod_setup.sh;
# 2. source scripts/env.sh; check the secrets (~/.openrouter_key, the HF token);
# 3. restore the prebuilt env artifact (scripts/venv), then uv sync --locked (+ "scorers", + "ptxas" when Triton's
#    bundled ptxas lacks the GPU) into $KVT_HOT/_hot/venv with a local uv cache;
# 4. `kvt up P [P2 ...]` (one runner, detached: restore, weights, scorer envs and every step are its DAG; it returns
#    once the runner planned and claimed), or with --no-run only `kvt run P [P2 ...] --plan`.
#
# Every log goes to $KVT_HOT/_hot/setup/; each stage prints its seconds, the last line sums them. Re-running is safe.
set -uo pipefail

REPO_URL="ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git"
BRANCH="${KVT_BRANCH:-lily}"   # KVT_BRANCH=<branch>: another branch (e.g. a pre-TP backup: backup/pre-tp-20261022)
CHECKOUT="/root/kvc"
PIPELINES=()
TAKEOVER=""
RUN=1
UPDATE=1
ARGS=("$@")
while [ $# -gt 0 ]; do
  case "$1" in
    --no-update) UPDATE=0 ;;
    --takeover) TAKEOVER="--takeover" ;;
    --no-run) RUN=0 ;;
    --checkout) CHECKOUT="$2"; shift ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    -*) echo "unexpected argument $1" >&2; exit 2 ;;
    *) PIPELINES+=("$1") ;;
  esac
  shift
done
[ ${#PIPELINES[@]} -gt 0 ] || { echo "usage: pod_setup.sh <pipeline.toml> [...] [--takeover] [--no-run] [--checkout DIR]" >&2; exit 2; }

say() { echo "$(date -u +%FT%TZ) $*"; }
SECONDS=${KVT_SETUP_S:-0}   # carried over the re-exec below
T_STAGE=$SECONDS
TIMES="${KVT_SETUP_TIMES:-}"
unset KVT_SETUP_S KVT_SETUP_TIMES
stage() { TIMES="$TIMES $1 $((SECONDS - T_STAGE))s,"; say "[$1 $((SECONDS - T_STAGE)) s]"; T_STAGE=$SECONDS; }

# -- 1. code ---------------------------------------------------------------------------------------------------------
if [ $UPDATE -eq 1 ]; then
  if [ -d "$CHECKOUT/.git" ]; then
    git -C "$CHECKOUT" fetch -q origin "$BRANCH" && git -C "$CHECKOUT" checkout -q "$BRANCH" \
      && git -C "$CHECKOUT" merge -q --ff-only "origin/$BRANCH" \
      || say "WARNING: git update of $CHECKOUT failed (no agent forwarding?): running the checkout as it is"
  else
    git clone -q --branch "$BRANCH" "$REPO_URL" "$CHECKOUT" || { say "git clone failed"; exit 1; }
  fi
  stage code
  if grep -q -- "--no-update" "$CHECKOUT/scripts/pod_setup.sh"; then   # the updated script body runs the rest
    KVT_SETUP_S=$SECONDS KVT_SETUP_TIMES="$TIMES" exec bash "$CHECKOUT/scripts/pod_setup.sh" --no-update "${ARGS[@]}"
  fi
fi
cd "$CHECKOUT" || exit 1
say "code: $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD)"
for i in "${!PIPELINES[@]}"; do
  case "${PIPELINES[$i]}" in /*) ;; *) PIPELINES[$i]="$CHECKOUT/${PIPELINES[$i]}" ;; esac
  [ -f "${PIPELINES[$i]}" ] || { say "no pipeline file ${PIPELINES[$i]}"; exit 2; }
done

# -- 2. environment --------------------------------------------------------------------------------------------------
# shellcheck source=env.sh
source "$CHECKOUT/scripts/env.sh" || exit 1
LOGS="$KVT_HOT/_hot/setup"
mkdir -p "$LOGS" "$KVT_HOT"
timeout 20 stat "$KVT_DURABLE" > /dev/null 2>&1 || timeout 20 mkdir -p "$KVT_DURABLE" \
  || { say "durable root $KVT_DURABLE unreachable (stat timed out)"; exit 1; }
say "roots: durable=$KVT_DURABLE hot=$KVT_HOT"
[ -s "$HOME/.openrouter_key" ] || [ -n "${OPENROUTER_API_KEY:-}" ] && say "secrets: OpenRouter key present" \
  || say "WARNING: no ~/.openrouter_key (OpenRouter arms and judges will fail)"
[ -s "${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}" ] || [ -n "${HF_TOKEN:-}" ] && say "secrets: HF token present" \
  || say "WARNING: no HF token (gated weights will fail)"
stage env

# -- 3. venv ---------------------------------------------------------------------------------------------------------
command -v uv > /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh > "$LOGS/uv_install.log" 2>&1; \
  export PATH="$HOME/.local/bin:$PATH"; }
# One sequential /workspace read of the env artifact for this uv.lock (no PyPI); uv sync then installs only the editable
# kvt (or the lock delta from an older artifact, or everything when there is none).
bash "$CHECKOUT/scripts/venv/restore_env.sh" "$CHECKOUT" "$UV_PROJECT_ENVIRONMENT" > "$LOGS/venv_restore.log" 2>&1
say "venv restore rc=$?: $(tail -n 1 "$LOGS/venv_restore.log")"
grep -q "WARNING: seeded" "$LOGS/venv_restore.log" \
  && say "HINT: the env artifact is stale for this uv.lock; refresh it once: bash scripts/venv/build_env_artifact.sh"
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
# Fast DeltaNet kernels (fla + tilelang, --no-deps; uv sync above removes them, so this runs after it).
[ "${KVT_DELTANET:-1}" = 0 ] || bash "$CHECKOUT/scripts/venv/install_deltanet.sh" "$PY" 2>&1 | tail -n 1 | tee -a "$LOGS/venv.log"
say "venv ok"
stage venv

# -- 4. the runner ---------------------------------------------------------------------------------------------------
mkdir -p /nonexistent_path   # BigCodeBench/536 test_case_7 expects it to exist
df -h / /dev/shm | tail -n 2
if [ $RUN -eq 1 ]; then
  "$PY" -m kvt up "${PIPELINES[@]}" $TAKEOVER || { say "kvt up failed"; exit 1; }
else
  "$PY" -m kvt run "${PIPELINES[@]}" --plan > "$LOGS/plan.log" 2>&1 || { say "plan failed: see $LOGS/plan.log"; \
    grep -E '^(ERROR|WARNING)' "$LOGS/plan.log" | head -n 20; exit 1; }
  say "plan ok: $(head -n 1 "$LOGS/plan.log")"
fi
stage runner
say "SETUP_DONE in $SECONDS s:${TIMES%,} (weights, restore, scorer envs and steps run in the runner: kvt status)"
