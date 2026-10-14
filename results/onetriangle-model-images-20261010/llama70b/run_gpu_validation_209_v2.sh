#!/usr/bin/env bash
set -euo pipefail

# Reviewed, single-use runner for ubuntu@209.20.157.40.
# It intentionally refuses to run if the recorded endpoint PID, command, image,
# model pins, evidence directory, or restore contract has changed.

EXPECTED_PID=3382883
IMAGE=onetriangle-llama-sparse-context:20261010
EXPECTED_IMAGE_ID=sha256:1e0007e6fc39f8557f307b67111b47a88ad29dc2ad4fd92e6647f75c1842d7b3
CONTAINER=onetriangle-llama70b-validation-v2
PORT=8782

BASE=/home/ubuntu/onetriangle-model-images-20261010
BUILD_ROOT="$BASE/sparse-build-v1"
EVIDENCE="$BUILD_ROOT/gpu-validation-v2"
RESTORE_RUN=/home/ubuntu/onetriangle-inference-endpoint-20261007/runs/server-llama70-restore-v2
LAUNCHED=/home/ubuntu/onetriangle-inference-endpoint-20261007/runs/server-llama70-restore-v1/launched.json
RESTORE_RECEIPT="$BUILD_ROOT/gpu-validation-v1/restored-health.json"
RESTORE_MODEL_CONFIG="$BASE/mapped-v2/restore-model-config.json"
GLOBAL_LOCK=/home/ubuntu/cross-family-scale72-20261003/h100-campaign.lock
RUNTIME_PY=/home/ubuntu/cross-family-scale72-20261003/runtime-v2/bin/python
GPU_JOB=demos/onetriangle-transfer/gpu_job.py
SERVER=demos/onetriangle-transfer/server.py
HTTP_EVENTS=/home/ubuntu/onetriangle-inference-endpoint-20261007/runs/http-events

SOURCE_REV=d10aef7999a2b5ba950ab3974312feeedbfe0b77
TARGET_REV=7ced2d99aa416177f4a9b582bb1d7f6f45457e44
SOURCE_HOST_ROOT=/home/ubuntu/cross-family-scale72-20261003/models
TARGET_HOST_ROOT=$BASE/public-models/hub
SOURCE_CONTAINER=/models/source/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/$SOURCE_REV
TARGET_CONTAINER=/models/target/models--mlx-community--Llama-3.3-70B-Instruct-bf16/snapshots/$TARGET_REV

STOPPED_ORIGINAL=0
LOCKS_HELD=0
OWN_CONTAINER_STARTED=0
ORIGINAL_CWD=

health_ready() {
  local url=$1
  python3 - "$url" <<'PY_HEALTH'
import json, sys
from urllib.request import urlopen
try:
    with urlopen(sys.argv[1], timeout=5) as response:
        ready = json.load(response).get("ready") is True
except Exception:
    ready = False
raise SystemExit(0 if ready else 1)
PY_HEALTH
}

record_checksums() {
  if [[ -d "$EVIDENCE" ]]; then
    find "$EVIDENCE" -maxdepth 1 -type f ! -name evidence-sha256.txt -print0 \
      | sort -z \
      | xargs -0 sha256sum > "$EVIDENCE/evidence-sha256.txt"
  fi
}

restore_original() {
  local prior_status=$?
  trap - EXIT INT TERM
  set +e

  if [[ "$OWN_CONTAINER_STARTED" == 1 ]]; then
    sudo -n docker logs "$CONTAINER" > "$EVIDENCE/service.log" 2>&1
    sudo -n docker rm -f "$CONTAINER" > "$EVIDENCE/container-cleanup.txt" 2>&1
    OWN_CONTAINER_STARTED=0
  fi

  if [[ "$LOCKS_HELD" == 1 ]]; then
    exec 11>&-
    exec 10>&-
    exec 9>&-
    exec 8>&-
    LOCKS_HELD=0
  fi

  local restore_failed=0
  if [[ "$STOPPED_ORIGINAL" == 1 ]]; then
    if health_ready http://127.0.0.1:8780/health; then
      curl -fsS http://127.0.0.1:8780/health > "$EVIDENCE/restored-health.json"
    elif [[ -e "$RESTORE_RUN" ]]; then
      printf 'restore run directory already exists: %s\n' "$RESTORE_RUN" > "$EVIDENCE/restore-error.txt"
      restore_failed=1
    else
      local mapper_json
      mapper_json=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["ONETRIANGLE_MAPPER_PATHS"])' "$RESTORE_MODEL_CONFIG")
      (
        cd "$ORIGINAL_CWD" || exit 91
        nohup env ONETRIANGLE_MAPPER_PATHS="$mapper_json" \
          flock -n "$GLOBAL_LOCK" \
          "$RUNTIME_PY" "$GPU_JOB" \
          --gpus 0,1,2 \
          --run-dir "$RESTORE_RUN" \
          -- \
          "$RUNTIME_PY" "$SERVER" \
          --engine --chat --port 8780 --results "$HTTP_EVENTS" \
          > "$EVIDENCE/restore-launch.log" 2>&1 &
        echo $! > "$EVIDENCE/restore-launch.pid"
      )
      local restored=0
      for _ in $(seq 1 900); do
        if health_ready http://127.0.0.1:8780/health; then
          restored=1
          break
        fi
        sleep 1
      done
      if [[ "$restored" == 1 ]]; then
        curl -fsS http://127.0.0.1:8780/health > "$EVIDENCE/restored-health.json"
      else
        printf 'original endpoint did not become ready within 900 seconds\n' > "$EVIDENCE/restore-error.txt"
        restore_failed=1
      fi
    fi
  fi

  record_checksums
  if [[ "$restore_failed" == 1 ]]; then
    exit 97
  fi
  exit "$prior_status"
}

[[ ! -e "$EVIDENCE" ]]
[[ ! -e "$RESTORE_RUN" ]]
[[ -f "$SOURCE_HOST_ROOT/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/$SOURCE_REV/config.json" ]]
[[ -f "$TARGET_HOST_ROOT/models--mlx-community--Llama-3.3-70B-Instruct-bf16/snapshots/$TARGET_REV/config.json" ]]
[[ -f "$LAUNCHED" ]]
[[ -f "$RESTORE_RECEIPT" ]]
[[ -f "$RESTORE_MODEL_CONFIG" ]]
[[ -z $(sudo -n docker ps -a --filter "name=^/${CONTAINER}$" --format '{{.ID}}') ]]
mkdir -p "$EVIDENCE"
trap restore_original EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

sudo -n docker image inspect "$IMAGE" > "$EVIDENCE/image-inspect.json"
ACTUAL_IMAGE_ID=$(sudo -n docker image inspect "$IMAGE" --format '{{.Id}}')
[[ "$ACTUAL_IMAGE_ID" == "$EXPECTED_IMAGE_ID" ]]
printf '%s\n' "$ACTUAL_IMAGE_ID" > "$EVIDENCE/image-id.txt"

# Container imports and policy tests must pass before the current endpoint is touched.
sudo -n docker run --rm --entrypoint python3 "$IMAGE" \
  -m unittest discover -s demos/onetriangle_transfer/sparse_context -p 'test_*.py' -v \
  > "$EVIDENCE/container-tests.txt" 2>&1

health_ready http://127.0.0.1:8780/health
curl -fsS http://127.0.0.1:8780/health > "$EVIDENCE/original-health-before.json"

python3 - "$LAUNCHED" "$RESTORE_RECEIPT" "$RESTORE_MODEL_CONFIG" "$EXPECTED_PID" <<'PY'
import json
import pathlib
import sys

launched_path, restore_path, config_path, expected_pid = sys.argv[1:]
launched = json.load(open(launched_path))
restore = json.load(open(restore_path))
config = json.load(open(config_path))
expected_command = [
    "/home/ubuntu/cross-family-scale72-20261003/runtime-v2/bin/python",
    "demos/onetriangle-transfer/server.py",
    "--engine", "--chat", "--port", "8780", "--results",
    "/home/ubuntu/onetriangle-inference-endpoint-20261007/runs/http-events",
]
if launched.get("pid") != int(expected_pid):
    raise SystemExit("recorded endpoint PID changed")
if launched.get("command") != expected_command:
    raise SystemExit("recorded endpoint command changed")
actual = pathlib.Path(f"/proc/{expected_pid}/cmdline").read_bytes().rstrip(b"\0").split(b"\0")
if actual != [part.encode() for part in expected_command]:
    raise SystemExit("live endpoint cmdline differs from its saved receipt")
if restore.get("health", restore).get("ready") is not True:
    raise SystemExit("saved restore receipt was not healthy")
if set(config) != {"ONETRIANGLE_MAPPER_PATHS"}:
    raise SystemExit("restore model environment changed")
mapper = json.loads(config["ONETRIANGLE_MAPPER_PATHS"])
if mapper != {"qwen3-8b->qwen3-32b": "/home/ubuntu/onetriangle-qwen-generalization-20261004/weights/best.pt"}:
    raise SystemExit("restore mapper configuration changed")
PY

ORIGINAL_CWD=$(readlink -f "/proc/$EXPECTED_PID/cwd")
printf '%s\n' "$ORIGINAL_CWD" > "$EVIDENCE/original-cwd.txt"
tr '\0' ' ' < "/proc/$EXPECTED_PID/cmdline" > "$EVIDENCE/original-cmdline.txt"

# Stop only the exact PID proven above. Its gpu_job supervisor then releases the
# campaign lock; no broad process matching or unrelated container action occurs.
kill -TERM "$EXPECTED_PID"
STOPPED_ORIGINAL=1
for _ in $(seq 1 60); do
  [[ ! -e "/proc/$EXPECTED_PID" ]] && break
  sleep 1
done
[[ ! -e "/proc/$EXPECTED_PID" ]]

# Hold the campaign and the complete original endpoint allocation until our
# container is stopped. GPU 2 remains reserved but is not exposed to the image.
exec 8>"$GLOBAL_LOCK"
LOCKS_HELD=1
flock -w 60 8
exec 9>/tmp/onetriangle-gpu-0.lock
flock -w 60 9
exec 10>/tmp/onetriangle-gpu-1.lock
flock -w 60 10
exec 11>/tmp/onetriangle-gpu-2.lock
flock -w 60 11

nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader > "$EVIDENCE/gpus-after-stop.csv"
python3 - "$EVIDENCE/gpus-after-stop.csv" <<'PY'
import csv, sys
rows = list(csv.reader(open(sys.argv[1])))[:3]
if [int(row[0].strip()) for row in rows] != [0, 1, 2]:
    raise SystemExit("GPU inventory changed")
used = [int(row[3].strip().split()[0]) for row in rows]
if any(value >= 256 for value in used):
    raise SystemExit(f"GPUs 0-2 are not idle: {used} MiB")
PY

sudo -n docker run -d --name "$CONTAINER" \
  --network host --ipc host --gpus '"device=0,1"' \
  -v "$SOURCE_HOST_ROOT:/models/source:ro" \
  -v "$TARGET_HOST_ROOT:/models/target:ro" \
  "$IMAGE" \
  --host 127.0.0.1 --port "$PORT" \
  --source-model "$SOURCE_CONTAINER" --source-revision "$SOURCE_REV" \
  --target-model "$TARGET_CONTAINER" --target-revision "$TARGET_REV" \
  --source-device cuda:0 --target-device cuda:1 \
  > "$EVIDENCE/container-id.txt"
OWN_CONTAINER_STARTED=1

ready=0
for _ in $(seq 1 1800); do
  if health_ready "http://127.0.0.1:$PORT/health"; then
    ready=1
    break
  fi
  if [[ $(sudo -n docker inspect "$CONTAINER" --format '{{.State.Running}}') != true ]]; then
    break
  fi
  sleep 1
done
[[ "$ready" == 1 ]]
curl -fsS "http://127.0.0.1:$PORT/health" > "$EVIDENCE/sparse-health.json"
sudo -n docker inspect "$CONTAINER" > "$EVIDENCE/container-inspect.json"
nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader > "$EVIDENCE/gpus-ready.csv"

# Six labeled synthetic document-QA cases: three independent fact types at
# approximately 4K and 16K context. Facts occur away from both raw boundaries.
python3 - "$EVIDENCE/cases.jsonl" <<'PY'
import json
import sys

out = open(sys.argv[1], "w")
facts = [
    ("deadline", "The cancellation deadline is October 31, 2031.", "What is the cancellation deadline?", "October 31, 2031"),
    ("liability", "The aggregate liability cap is exactly 7.25 million dollars.", "What is the aggregate liability cap?", "7.25 million dollars"),
    ("jurisdiction", "Exclusive jurisdiction belongs to the courts of Reykjavík, Iceland.", "Which courts have exclusive jurisdiction?", "Reykjavík, Iceland"),
]
filler = "Routine archive entry states that ordinary operations continued without a material exception. "
for target in (4000, 16000):
    # The repeated text is intentionally larger in words than the target token
    # label; actual tokenizer counts are retained by every endpoint response.
    repeat = 300 if target == 4000 else 1200
    for name, fact, query, expected in facts:
        left = filler * (repeat // 2)
        right = filler * (repeat - repeat // 2)
        row = {
            "id": f"{name}-{target}",
            "context": left + fact + " " + right,
            "query": query,
            "expected_contains": expected,
            "category": "Single-Document QA",
            "scope": "fresh synthetic document QA smoke",
            "nominal_context_tokens": target,
        }
        out.write(json.dumps(row, separators=(",", ":")) + "\n")
out.close()
PY
sha256sum "$EVIDENCE/cases.jsonl" > "$EVIDENCE/cases-sha256.txt"

python3 "$BUILD_ROOT/demos/onetriangle-transfer/sparse_context/benchmark_http.py" \
  --url "http://127.0.0.1:$PORT/v1/chat/completions" \
  --cases "$EVIDENCE/cases.jsonl" \
  --warmups 1 --repetitions 3 --max-tokens 32 \
  --output "$EVIDENCE/paired-http-benchmark.json" \
  > "$EVIDENCE/benchmark-stdout.txt" 2>&1

python3 - "$EVIDENCE/paired-http-benchmark.json" > "$EVIDENCE/benchmark-verification.json" <<'PY'
import json
import statistics
import sys

d = json.load(open(sys.argv[1]))
rows = d["rows"]
if d["case_count"] != 6 or d["repetitions"] != 3 or d["warmups_per_mode_per_case"] != 1:
    raise SystemExit("benchmark cardinality changed")
if len(rows) != 36 or len(d["warmup_rows"]) != 12:
    raise SystemExit("benchmark row count changed")
if any(row["correct"] is not True for row in rows):
    raise SystemExit("one or more labeled measured responses were incorrect")
if any(row["truncated"] is not False for row in rows):
    raise SystemExit("one or more measured responses were truncated")
if any(row["finish_reason"] != "stop" for row in rows):
    raise SystemExit("one or more measured answers hit the output cap")
if any("full_response" not in row for row in rows):
    raise SystemExit("full response evidence is missing")
by_mode = {
    mode: [float(row["http_ms"]) for row in rows if row["mode"] == mode]
    for mode in ("native", "optimized")
}
summary = {
    "scope": "fresh synthetic document QA smoke; sequential paired resident full-HTTP timing",
    "measured_rows": len(rows),
    "warmup_rows": len(d["warmup_rows"]),
    "correct_rows": sum(row["correct"] is True for row in rows),
    "truncated_rows": sum(row["truncated"] is True for row in rows),
    "output_cap_limited_rows": sum(row["finish_reason"] != "stop" for row in rows),
    "median_http_ms": {mode: statistics.median(values) for mode, values in by_mode.items()},
    "native_over_optimized_ratio": statistics.median(by_mode["native"]) / statistics.median(by_mode["optimized"]),
    "actual_context_token_counts": sorted({row["full_response"]["usage"]["context_tokens"] for row in rows}),
    "image_health_identity": d["model_identity"],
}
print(json.dumps(summary, indent=2))
PY

nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader > "$EVIDENCE/gpus-after-benchmark.csv"

# EXIT trap now stops only our container, releases leases, restores the exact
# original command with its saved mapper environment, and verifies port 8780.
