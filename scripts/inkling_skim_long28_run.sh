#!/usr/bin/env bash
set -euo pipefail
base=/home/ubuntu/inkling-mini-day1
run="$base/skim12-donor-long28"
image=sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34
checkpoint="$base/ridge-archive-20261207/checkpoint"
exec 8>>"$run/supervisor.lock"
flock -n 8 || exit 0
owned_cid=''
status() {
 python3 - "$run/status.json" "$1" <<'PY'
import json,os,sys,time
p,s=sys.argv[1:];t=p+'.tmp'
with open(t,'w')as f:json.dump(dict(stage=s,updated_unix=time.time(),pid=os.getppid(),new_long_cases=28,initial_four_repeated=False),f,indent=2)
os.replace(t,p)
PY
}
mirror() {
 mkdir -p "$base/results/skim12-donor-long28"
 rsync -rt --exclude='*.pt' "$run/results/" "$base/results/skim12-donor-long28/"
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
status waiting_for_verified_initial4_expansion_gate
set +e
PYTHONPATH="$run/code" python3 -m scripts.inkling_skim_expand wait --directory "$run" --config "$run/gate-config.json" > "$run/gate.log" 2>&1
gate_code=$?
set -e
if test "$gate_code" = 3; then status not_released_quality_threshold; exit 0; fi
test "$gate_code" = 0
status validating_frozen_long28_and_physical_head
cpu -m scripts.inkling_skim_expand verify --native /native.json --early /run/early-probes.json \
 --tokenizer /tokenizer.json --directory /run > "$run/prepare.log" 2>&1
cpu -m kvt_vllm.inkling_skim_donor heads --plan /run/results/plan.json --directory /run/results --opening /opening --checkpoint /checkpoint \
 > "$run/head-audit.log" 2>&1
mirror
exec 9>>"$base/postqa-gpu.lock"
acquire() {
 while true; do
  status waiting_for_coverage_and_exclusive_gpu_lease
  if ! flock -n 9; then sleep 15; continue; fi
  if test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; then
   PYTHONPATH="$run/code" python3 -m scripts.inkling_skim_expand check --directory "$run"
   return
  fi
  flock -u 9
  sleep 30
 done
}
intent() {
 python3 - "$run/$1-intent.json" "$1" <<'PY'
import json,sys,time
p,phase=sys.argv[1:]
with open(p,'x')as f:json.dump(dict(phase=phase,cases=28,started_unix=time.time(),never_retry_attempted_cases=True),f)
PY
}
monitor() {
 role=$1
 printf '%s\n' "$owned_cid" > "$run/$role-container-id.txt"
 while test "$(sudo -n docker inspect "$owned_cid" --format '{{.State.Running}}')" = true; do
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
status capturing_long28_true12_skim_then_bounded48_donors
owned_cid=$(sudo -n docker run -d --name inkling-skim12-long28-mini --gpus device=0 --ipc=host \
 -e OMP_NUM_THREADS=4 -e PYTHONPATH=/code -v "$run/code:/code:ro" -v "$run:/run" -v "$base/models:/models:ro" \
 -v "$base/day2-native-small/engine.json:/engine.json:ro" \
 -v "$base/fresh-panels-20261208/development-plan.json:/native.json:ro" --entrypoint python3 "$image" -P \
 -m kvt_vllm.inkling_skim_donor capture --model /models/Mini --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 \
 --tp 1 --engine-config /engine.json --plan /run/results/plan.json --directory /run/results \
 --native-plan /native.json --early-probes /run/early-probes.json --tokenizer /models/Mini/tokenizer.json)
monitor donor
flock -u 9
status donor_complete_gpu_released
mirror
status mapping_long28_genuine_selective_states_cpu
cpu -m kvt_vllm.inkling_skim_donor map --plan /run/results/plan.json --directory /run/results --checkpoint /checkpoint \
 > "$run/map.log" 2>&1
mirror
python3 - "$run/round.json" <<'PY'
import json,sys
with open(sys.argv[1],'w')as f:json.dump([dict(directory='/run/results',arms=['mapped_replay','evidence_only'],mapped_batch=8)],f)
PY
acquire
intent receiver
status generating_mapped28_then_control28
owned_cid=$(sudo -n docker run -d --name inkling-skim12-long28-small --gpus all --ipc=host \
 -e OMP_NUM_THREADS=4 -e PYTHONPATH=/code -v "$run/code:/code:ro" -v "$run:/run" -v "$base/models:/models:ro" \
 -v "$base/day2-native-small/engine.json:/engine.json:ro" -v "$base/day2-cross/kernel-cache:/root/.cache/flashinfer" \
 --entrypoint python3 "$image" -P -m kvt_vllm.inkling_quality_round --round /run/round.json --cache /run/receiver-cache \
 --model /models/Small --revision 885d78bfca61a7e9a498e33cfa7ad35850533b8c --engine-config /engine.json)
monitor receiver
flock -u 9
status verifying_all28_actual_rank_depth_and_batch_receipts
cpu -m scripts.inkling_skim_expand complete --directory /run/results > "$run/completion-audit.log" 2>&1
status complete_gpu_released
mirror
