#!/usr/bin/env bash
# Exact-prefix runtime recovery for the fixed r8 70B→8B prospective candidate.
set -Eeuo pipefail
IFS=$'\n\t'
umask 077

REPO=${REPO:-/home/ubuntu/kv_cache}
CAMPAIGN=${CAMPAIGN:-/home/ubuntu/ultravox_campaign}
PYTHON_BIN=${PYTHON_BIN:-$REPO/research/kv-transfer/.venv/bin/python}
RUN=$CAMPAIGN/prospective-one-shot-20260831-r8
OUTPUT=$RUN/evaluation-70b-to-8b
MANIFEST=$RUN/voicebench-192-manifest.json
EVALUATOR=$REPO/research/kv-transfer/ultravox_audio/evaluate_prospective_voicebench.py
LEASE_HELPER=$REPO/results/ultravox-audio-optimization-20260831/gpu_dual_lease.py
READY=$CAMPAIGN/prospective-r8-resume.gpu-lease.ready
CONTENTION=$CAMPAIGN/prospective-r8-resume.contention-abort
EXPECTED_PREFIX_ROWS=64
EXPECTED_PREFIX_SHA=61785b9c4cdc17a8fede6418e7ed4264c4b8d2e60e662d07efe1339bcb7bdac0
EXPECTED_MANIFEST_SHA=6a99727c38359b0186c888ad5cef28a7eba58f74c5c645f35f72b91cec72bc2e
EXPECTED_EVALUATOR_SHA=baf355fb280948beffd4e464b686bf74f9666d0b4d2b4907ef6351a4c8b19c3d
OWNER_PGID=$(ps -o pgid= -p "$$" | tr -d ' ')
[[ "$OWNER_PGID" == "$$" ]] || { echo "launch with setsid" >&2; exit 64; }
cd "$REPO"
export PYTHONPATH="$REPO/research:$REPO/research/kv-transfer${PYTHONPATH:+:$PYTHONPATH}"

LEASE_PID=""; GUARD_PID=""; WORKER_PID=""
cleanup() {
  trap - EXIT
  [[ -z "$WORKER_PID" ]] || { kill "$WORKER_PID" 2>/dev/null || true; wait "$WORKER_PID" 2>/dev/null || true; }
  [[ -z "$GUARD_PID" ]] || { kill "$GUARD_PID" 2>/dev/null || true; wait "$GUARD_PID" 2>/dev/null || true; }
  [[ -z "$LEASE_PID" ]] || { kill "$LEASE_PID" 2>/dev/null || true; wait "$LEASE_PID" 2>/dev/null || true; }
  rm -f "$READY"
}
trap cleanup EXIT
trap 'kill -TERM -- "-$OWNER_PGID"' TERM INT HUP

compute_pids() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | sed '/^$/d' | sort -u
}

while true; do
  PIDS=$(compute_pids) || PIDS=failed
  [[ -z "$PIDS" ]] && break
  echo "waiting for unrelated compute: $PIDS"
  sleep 30
done

[[ $(sha256sum "$OUTPUT/rows.jsonl" | awk '{print $1}') == "$EXPECTED_PREFIX_SHA" ]]
[[ $(wc -l < "$OUTPUT/rows.jsonl") -eq $EXPECTED_PREFIX_ROWS ]]
[[ $(sha256sum "$MANIFEST" | awk '{print $1}') == "$EXPECTED_MANIFEST_SHA" ]]
[[ $(sha256sum "$EVALUATOR" | awk '{print $1}') == "$EXPECTED_EVALUATOR_SHA" ]]
[[ ! -e "$OUTPUT/RESULT.json" ]]
rm -f "$READY"
"$PYTHON_BIN" "$LEASE_HELPER" \
  --devices 0,1 --ready-file "$READY" --contention-marker "$CONTENTION" \
  --expected-pgid "$OWNER_PGID" --expected-parent-pid "$$" \
  --allocation-bytes $((16 * 1024 * 1024 * 1024)) --poll-seconds 1 &
LEASE_PID=$!
for _ in $(seq 1 300); do
  [[ -s "$READY" ]] && break
  kill -0 "$LEASE_PID" 2>/dev/null || { wait "$LEASE_PID"; exit $?; }
  sleep 0.1
done
[[ -s "$READY" ]]

(
  while true; do
    kill -0 "$LEASE_PID" 2>/dev/null || { echo "lease lost" >&2; kill -TERM -- "-$OWNER_PGID"; exit; }
    PIDS=$(compute_pids) || { echo "ownership query failed" >&2; kill -TERM -- "-$OWNER_PGID"; exit; }
    while read -r PID; do
      [[ -z "$PID" ]] && continue
      PGID=$(ps -o pgid= -p "$PID" 2>/dev/null | tr -d ' ')
      [[ -n "$PGID" && "$PGID" == "$OWNER_PGID" ]] || {
        echo "foreign GPU owner $PID; stopping only recovery group" >&2
        kill -TERM -- "-$OWNER_PGID"
        exit
      }
    done <<< "$PIDS"
    sleep 3
  done
) &
GUARD_PID=$!

for CHECK in 1 2 3 4; do
  kill -0 "$LEASE_PID" 2>/dev/null && [[ -s "$READY" ]]
  (( CHECK == 4 )) || sleep 30
done

"$PYTHON_BIN" "$EVALUATOR" \
  --manifest "$MANIFEST" \
  --data-root "$CAMPAIGN/overnight-audio-20260831/prospective-data/voicebench" \
  --profile 70b-to-8b run \
  --execute-final OPEN_FROZEN_VOICEBENCH_ROWS_ONCE \
  --manifest-sha256 "$EXPECTED_MANIFEST_SHA" \
  --mapper "$CAMPAIGN/overnight-audio-20260831/selected-nf4-mapper.safetensors" \
  --mapper-sha256 5686dfff0435e406e10b813dd38282aba5217235c5f44ef0abd0a4d66ca30b30 \
  --residual "$CAMPAIGN/overnight-audio-20260831/70b-8b-kl-anchor020-scale015/checkpoint.pt" \
  --residual-sha256 472f1b3bb2ba85f6792198cdda57b73c0ba46b654712274ca6872a320b007ef4 \
  --output-dir "$OUTPUT" --forced-throughput-tokens 128 \
  --local-files-only --resume-partial &
WORKER_PID=$!
wait "$WORKER_PID"
WORKER_PID=""
[[ $(wc -l < "$OUTPUT/rows.jsonl") -eq 192 ]]
[[ -s "$OUTPUT/RESULT.json" ]]
