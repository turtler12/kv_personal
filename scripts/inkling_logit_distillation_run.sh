#!/usr/bin/env bash
set -euo pipefail
base=/home/ubuntu/inkling-mini-day1
run="$base/logit-distillation-v1"
image=sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34
exec 8>>"$run/supervisor.lock"
flock -n 8 || exit 0
owned_cid=''
status() {
 python3 - "$run/status.json" "$1" <<'PY'
import json,os,sys,time
p,s=sys.argv[1:];t=p+'.tmp'
with open(t,'w')as f:json.dump(dict(stage=s,updated_unix=time.time(),pid=os.getppid(),public_requests=0),f,indent=2)
os.replace(t,p)
PY
}
mirror() {
 mkdir -p "$base/results/logit-distillation-v1"
 if ! python3 "$run/code/scripts/inkling_live_mirror.py" --source "$run/results" --destination "$base/results/logit-distillation-v1" --status "$run/backup-status.json"; then
  printf '%s\n' 'metadata backup process failed; model work continues' >&2
 fi
}
cleanup() {
 rc=$?
 if test -n "$owned_cid"; then sudo -n docker stop -t 20 "$owned_cid" >/dev/null 2>&1 || true; fi
 if test "$rc" -ne 0; then status failed; fi
 mirror
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP
exec 9>>"$base/postqa-gpu.lock"
acquire() {
 while true; do
  status waiting_for_exclusive_gpu_lease
  if ! flock -w 30 9; then continue; fi
  if test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; then return; fi
  flock -u 9
  sleep 30
 done
}
intent() {
 python3 - "$run/$1-intent.json" "$1" <<'PY'
import json,sys,time
p,phase=sys.argv[1:]
with open(p,'x')as f:json.dump(dict(phase=phase,documents=30,terminal_boundaries_per_doc=2,started_unix=time.time(),no_retries=True),f)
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
python3 - "$base/day2-native-small/engine.json" "$run/engine.json" <<'PY'
import json,sys
v=json.load(open(sys.argv[1]));v['max_logprobs']=128
with open(sys.argv[2],'x')as f:json.dump(v,f,indent=2)
PY
acquire
intent donor
status capturing_thirty_frozen_bounded_mini_inputs
owned_cid=$(sudo -n docker run -d --name inkling-logit-distill-mini --gpus device=0 --ipc=host \
 -e OMP_NUM_THREADS=4 -e PYTHONPATH=/code -v "$run/code:/code:ro" -v "$run:/run" -v "$base/models:/models:ro" \
 -v "$base/day2-cross/kernel-cache:/root/.cache/flashinfer" --entrypoint python3 "$image" -P \
 -m kvt_vllm.inkling_logit_distillation capture --model /models/Mini --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 \
 --tp 1 --engine-config /run/engine.json --directory /run/results)
monitor donor
flock -u 9
status donor_complete_gpu_released
mirror
acquire
intent receiver
status real_native_teacher_and_forward_only_student_fit
owned_cid=$(sudo -n docker run -d --name inkling-logit-distill-small --gpus all --ipc=host \
 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e PYTHONPATH=/code -v "$run/code:/code:ro" -v "$run:/run" -v "$base/models:/models:ro" \
 -v "$base/ridge-archive-20261207/checkpoint:/checkpoint:ro" -v "$base/day2-cross/kernel-cache:/root/.cache/flashinfer" \
 --entrypoint python3 "$image" -P -m kvt_vllm.inkling_logit_distillation small --directory /run/results \
 --checkpoint /checkpoint --model /models/Small --revision 885d78bfca61a7e9a498e33cfa7ad35850533b8c --tp 8 \
 --gpu-memory-utilization .96 --engine-config /run/engine.json)
monitor receiver
flock -u 9
status complete_gpu_released
mirror
