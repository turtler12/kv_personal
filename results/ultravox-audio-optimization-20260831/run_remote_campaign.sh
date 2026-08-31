#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$HOME/ultravox_campaign"
RUN="$ROOT/overnight-audio-20260831"
REPO="$HOME/kv_cache"
PY="$REPO/research/kv-transfer/.venv/bin/python"
LOG="$RUN/driver.log"
mkdir -p "$RUN"
exec > >(tee -a "$LOG") 2>&1

if ! mkdir "$RUN/.driver.lock" 2>/dev/null; then
  echo "A campaign driver already owns $RUN/.driver.lock" >&2
  exit 73
fi
trap 'rmdir "$RUN/.driver.lock" 2>/dev/null || true' EXIT

progress() {
  printf 'JCODE_PROGRESS {"kind":"indeterminate","message":"%s"}\n' "$1"
}

compute_pids() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null \
    | tr -d ' ' | sed '/^$/d' | sort -u
}

progress "waiting for exclusive access to both H100s; unrelated jobs will not be interrupted"
while [[ -n "$(compute_pids)" ]]; do
  echo "$(date -u +%FT%TZ) queued behind compute PIDs: $(compute_pids | tr '\n' ' ')"
  nvidia-smi --query-gpu=index,memory.free,memory.used --format=csv,noheader
  sleep 60
done

cd "$REPO/research/kv-transfer"
export PYTHONPATH="$REPO/research"
{
  date -u +%FT%TZ
  git -C "$REPO" rev-parse HEAD 2>/dev/null || true
  sha256sum \
    "$REPO/research/router/research/real_kv_transfer/ultravox_residual.py" \
    "$REPO/research/kv-transfer/ultravox_audio/train_ultravox_8b_to_1b_residual.py" \
    "$ROOT/ridge-arms-nf4/normalized-k2-ridge-10-train0-319-eval320-383.safetensors" \
    "$ROOT/8b-to-1b-ridge-arms/normalized-k4-ridge-10-train0-319-eval320-383.safetensors"
  nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version --format=csv
  "$PY" -m pip freeze
} > "$RUN/environment.txt"

TEACHERS="$RUN/teacher-trajectories-r4"
progress "capturing frozen four-step 70B teacher trajectories for development rows 0-383"
CUDA_VISIBLE_DEVICES=0,1 "$PY" -m router.research.real_kv_transfer.ultravox_residual \
  capture-teacher \
  --campaign-root "$ROOT" \
  --output-dir "$RUN/teacher-capture" \
  --teacher-dir "$TEACHERS" \
  --rollout-steps 4 \
  --seed 20260831 \
  2>&1 | tee "$RUN/teacher-capture.log"

progress "training two NF4-aware 70B-to-8B teacher-KL residual variants"
set +e
CUDA_VISIBLE_DEVICES=0 "$PY" -m router.research.real_kv_transfer.ultravox_residual \
  train-eval \
  --campaign-root "$ROOT" \
  --output-dir "$RUN/70b-8b-kl-anchor005-scale030" \
  --mapper "$ROOT/ridge-arms-nf4/normalized-k2-ridge-10-train0-319-eval320-383.safetensors" \
  --source-cache-dir "$ROOT/source-70b-nf4-openbookqa-dev" \
  --teacher-dir "$TEACHERS" \
  --steps 80 --rollout-steps 4 \
  --native-anchor-weight 0.05 --residual-scale 0.30 \
  --seed 20260831 --device cuda:0 \
  > "$RUN/70b-8b-kl-anchor005-scale030.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" -m router.research.real_kv_transfer.ultravox_residual \
  train-eval \
  --campaign-root "$ROOT" \
  --output-dir "$RUN/70b-8b-kl-anchor020-scale015" \
  --mapper "$ROOT/ridge-arms-nf4/normalized-k2-ridge-10-train0-319-eval320-383.safetensors" \
  --source-cache-dir "$ROOT/source-70b-nf4-openbookqa-dev" \
  --teacher-dir "$TEACHERS" \
  --steps 80 --rollout-steps 4 \
  --native-anchor-weight 0.20 --residual-scale 0.15 \
  --seed 20260831 --device cuda:0 \
  > "$RUN/70b-8b-kl-anchor020-scale015.log" 2>&1 &
P1=$!
wait "$P0"; R0=$?
wait "$P1"; R1=$?
echo "70B-to-8B wave exit codes: $R0 $R1"

progress "training two 8B-to-1B residual ranks against the frozen development split"
CUDA_VISIBLE_DEVICES=0 "$PY" "$REPO/research/kv-transfer/ultravox_audio/train_ultravox_8b_to_1b_residual.py" \
  --mapper "$ROOT/8b-to-1b-ridge-arms/normalized-k4-ridge-10-train0-319-eval320-383.safetensors" \
  --output-dir "$RUN/8b-1b-residual-r8" \
  --epochs 5 --rank 8 --patience 2 --seed 20260831 --device cuda:0 \
  > "$RUN/8b-1b-residual-r8.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" "$REPO/research/kv-transfer/ultravox_audio/train_ultravox_8b_to_1b_residual.py" \
  --mapper "$ROOT/8b-to-1b-ridge-arms/normalized-k4-ridge-10-train0-319-eval320-383.safetensors" \
  --output-dir "$RUN/8b-1b-residual-r32" \
  --epochs 5 --rank 32 --patience 2 --seed 20260831 --device cuda:0 \
  > "$RUN/8b-1b-residual-r32.log" 2>&1 &
P1=$!
wait "$P0"; S0=$?
wait "$P1"; S1=$?
echo "8B-to-1B wave exit codes: $S0 $S1"
set -e

"$PY" - <<'PY'
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
run = Path.home() / "ultravox_campaign/overnight-audio-20260831"
artifacts = []
for path in sorted(run.rglob("*")):
    if path.is_file() and path.name not in {"artifact-manifest.json"}:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        artifacts.append({"path": str(path.relative_to(run)), "bytes": path.stat().st_size, "sha256": digest})
payload = {"completed_at_utc": datetime.now(timezone.utc).isoformat(), "artifacts": artifacts}
(run / "artifact-manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY

echo "$(date -u +%FT%TZ) campaign driver complete"
exit $(( R0 || R1 || S0 || S1 ))
