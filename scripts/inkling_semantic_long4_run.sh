#!/usr/bin/env bash
set -euo pipefail
base=/home/ubuntu/inkling-mini-day1
run="$base/semantic-donor-long4"
image=sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34
checkpoint="$base/ridge-archive-20261207/checkpoint"
exec 8>>"$run/supervisor.lock"
flock -n 8 || exit 0
owned_cid=''
status() {
 python3 - "$run/status.json" "$1" <<'PY'
import json,os,sys,time
p,s=sys.argv[1:];t=p+'.tmp'
with open(t,'w')as f:json.dump(dict(stage=s,updated_unix=time.time(),pid=os.getppid(),new_long_cases=4,arms=["mapped_replay","evidence_only"],baseline_router_changed=False),f,indent=2)
os.replace(t,p)
PY
}
mirror() {
 mkdir -p "$base/results/semantic-donor-long4"
 rsync -rt --exclude='*.pt' "$run/results/" "$base/results/semantic-donor-long4/"
}
cleanup() {
 rc=$?
 if test -n "$owned_cid"; then
  sudo -n docker stop -t 20 "$owned_cid" >/dev/null 2>&1 || true
 fi
 if test "$rc" -ne 0; then status failed; fi
 mirror
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP
cpu() {
 sudo -n docker run --rm --cpus 8 --memory 32g --ipc=host -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e PYTHONPATH=/code \
  -v "$run/code:/code:ro" -v "$run:/run" -v "$base/fresh-panels-20261208/development-plan.json:/native.json:ro" \
  -v "$base/models/Mini/tokenizer.json:/tokenizer.json:ro" -v "$base/selective-reference-head:/opening:ro" \
  -v "$checkpoint:/checkpoint:ro" --entrypoint python3 "$image" -P "$@"
}
status validating_frozen_semantic_long4_and_physical_head
cpu -m kvt_vllm.inkling_semantic_development prepare --native-plan /native.json --selector /run/selector \
 --tokenizer /tokenizer.json --directory /run/results --opening /opening --checkpoint /checkpoint > "$run/prepare.log" 2>&1
cpu -m kvt_vllm.inkling_semantic_development verify --native-plan /native.json --selector /run/selector \
 --tokenizer /tokenizer.json --directory /run/results > "$run/selection-audit.log" 2>&1
mirror
exec 9>>"$base/postqa-gpu.lock"
acquire() {
 while true; do
  status waiting_for_exclusive_gpu_lease
  if ! flock -n 9; then sleep 15; continue; fi
  if test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; then return; fi
  flock -u 9
  sleep 30
 done
}
intent() {
 python3 - "$run/$1-intent.json" "$1" <<'PY'
import json,sys,time
p,phase=sys.argv[1:]
with open(p,'x')as f:json.dump(dict(phase=phase,cases=4,started_unix=time.time(),never_retry_attempted_cases=True),f)
PY
}
monitor() {
 role=$1
 deadline=$((SECONDS + 3600))
 printf '%s\n' "$owned_cid" > "$run/$role-container-id.txt"
 while test "$(sudo -n docker inspect "$owned_cid" --format '{{.State.Running}}')" = true; do
  test "$SECONDS" -lt "$deadline"
  mirror
  sleep 20
 done
 sudo -n docker logs "$owned_cid" > "$run/$role.log" 2>&1
 sudo -n docker inspect "$owned_cid" > "$run/$role-inspect.json"
 exit_code=$(sudo -n docker inspect "$owned_cid" --format '{{.State.ExitCode}}')
 owned_cid=''
 test "$exit_code" = 0
}
acquire
intent donor
status capturing_long4_semantic_evidence_complement_bounded_donors
owned_cid=$(sudo -n docker run -d --name inkling-semantic-long4-mini --gpus device=0 --ipc=host \
 -e OMP_NUM_THREADS=4 -e PYTHONPATH=/code -v "$run/code:/code:ro" -v "$run:/run" -v "$base/models:/models:ro" \
 -v "$base/day2-native-small/engine.json:/engine.json:ro" \
 -v "$base/fresh-panels-20261208/development-plan.json:/native.json:ro" --entrypoint python3 "$image" -P \
 -m kvt_vllm.inkling_semantic_development capture --model /models/Mini --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 \
 --tp 1 --engine-config /engine.json --directory /run/results)
monitor donor
flock -u 9
status donor_complete_gpu_released
mirror
status mapping_long4_genuine_selective_states_cpu
cpu -m kvt_vllm.inkling_semantic_development map --directory /run/results --checkpoint /checkpoint \
 > "$run/map.log" 2>&1
mirror
python3 - "$run/round.json" <<'PY'
import json,sys
with open(sys.argv[1],'w')as f:json.dump([dict(directory='/run/results',arms=['mapped_replay','evidence_only'],mapped_batch=8)],f)
PY
acquire
intent receiver
status generating_mapped4_then_control4
owned_cid=$(sudo -n docker run -d --name inkling-semantic-long4-small --gpus all --ipc=host \
 -e OMP_NUM_THREADS=4 -e PYTHONPATH=/code -v "$run/code:/code:ro" -v "$run:/run" -v "$base/models:/models:ro" \
 -v "$base/day2-native-small/engine.json:/engine.json:ro" -v "$base/day2-cross/kernel-cache:/root/.cache/flashinfer" \
 --entrypoint python3 "$image" -P -m kvt_vllm.inkling_quality_round --round /run/round.json --cache /run/receiver-cache \
 --model /models/Small --revision 885d78bfca61a7e9a498e33cfa7ad35850533b8c --engine-config /engine.json)
monitor receiver
flock -u 9
cpu -m kvt_vllm.inkling_semantic_development complete --directory /run/results > "$run/completion-audit.log" 2>&1
status complete_gpu_released
mirror
