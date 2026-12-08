#!/usr/bin/env bash
set -euo pipefail
base=/home/ubuntu/inkling-mini-day1
run="$base/logit-distillation-v1"
recovery="$run/recovery-mirror24"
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
 if ! python3 "$recovery/code/scripts/inkling_live_mirror.py" --source "$run/results" --destination "$base/results/logit-distillation-v1" --status "$run/backup-status.json"; then
  printf '%s\n' 'metadata backup process failed; model work continues' >&2
 fi
}
cleanup() {
 rc=$?
 if test -n "$owned_cid"; then sudo -n docker stop -t 20 "$owned_cid" >/dev/null 2>&1 || true; fi
 if test "$rc" -ne 0; then status recovery_failed; fi
 mirror
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP
exec 9>>"$base/postqa-gpu.lock"
acquire() {
 while true; do
  status waiting_for_exclusive_gpu_lease
  flock -x 9
  if test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; then return; fi
  flock -u 9
  sleep 30
 done
}
monitor() {
 role=$1
 deadline=$((SECONDS + 3600))
 printf '%s\n' "$owned_cid" > "$recovery/$role-container-id.txt"
 while test "$(sudo -n docker inspect "$owned_cid" --format '{{.State.Running}}')" = true; do
  test "$SECONDS" -lt "$deadline"
  mirror
  sleep 20
 done
 sudo -n docker logs "$owned_cid" > "$recovery/$role.log" 2>&1
 sudo -n docker inspect "$owned_cid" > "$recovery/$role-inspect.json"
 exit_code=$(sudo -n docker inspect "$owned_cid" --format '{{.State.ExitCode}}')
 owned_cid=''
 test "$exit_code" = 0
}
old_cid=$(cat "$run/receiver-container-id.txt")
test "$(sudo -n docker inspect "$old_cid" --format '{{.State.Running}}')" = false
if test "${1:-}" = "--resume-mapped"; then
 test ! -e "$recovery/receiver-container-id.txt"
 python3 - "$recovery/map-inspect.json" "$run/results/mapping.json" <<'PYCODE'
import json,sys
container=json.load(open(sys.argv[1]))[0]
assert container["State"]["ExitCode"]==0 and not container["State"]["Running"]
assert len(json.load(open(sys.argv[2]))["items"])==30
PYCODE
else
python3 - "$recovery/intent.json" <<'PYCODE'
import json,sys,time
with open(sys.argv[1],'x')as f:json.dump(dict(reason='rsync24 killed supervisor during CPU mapping',queued_unix=time.time(),new_capture_requests=0),f)
PYCODE
acquire
status recovery_verifying_captures_and_finishing_cpu_maps
owned_cid=$(sudo -n docker run -d --name inkling-logit-distill-map-recovery --runtime=runc --cpus 8 --memory 32g --ipc=host \
 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e PYTHONPATH=/code -v "$recovery/code:/code:ro" -v "$run:/run" \
 -v "$base/ridge-archive-20261207/checkpoint:/checkpoint:ro" --entrypoint python3 "$image" -P \
 -m kvt_vllm.inkling_logit_distillation resume-map --directory /run/results --checkpoint /checkpoint)
monitor map
flock -u 9
fi
mirror
acquire
status recovery_running_previously_unattempted_teacher_and_student_logits
owned_cid=$(sudo -n docker run -d --name inkling-logit-distill-small-recovery --gpus all --ipc=host \
 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e PYTHONPATH=/code -v "$recovery/code:/code:ro" -v "$run:/run" -v "$base/models:/models:ro" \
 -v "$base/ridge-archive-20261207/checkpoint:/checkpoint:ro" -v "$base/day2-cross/kernel-cache:/root/.cache/flashinfer" \
 --entrypoint python3 "$image" -P -m kvt_vllm.inkling_logit_distillation small-resume --directory /run/results \
 --checkpoint /checkpoint --model /models/Small --revision 885d78bfca61a7e9a498e33cfa7ad35850533b8c --tp 8 \
 --gpu-memory-utilization .96 --engine-config /run/engine.json)
monitor receiver
flock -u 9
mirror
python3 - "$run/results/report.json" "$run/backup-status.json" "$run/status.json" <<'PYCODE'
import json,os,sys,time
report=json.load(open(sys.argv[1]));backup=json.load(open(sys.argv[2]))
assert report['native_teacher_terminals']==60 and report['current_process_native_head_terminals']==0
assert report['reused_native_head_terminals']==30 and report['student_terminals']<=192
with open(sys.argv[3]+'.tmp','w')as f:json.dump(dict(stage='complete_gpu_released'if backup['stage']!='failed'else'model_complete_backup_failed',updated_unix=time.time(),recovery=True,new_head_or_mini_requests=0),f,indent=2)
os.replace(sys.argv[3]+'.tmp',sys.argv[3])
PYCODE
