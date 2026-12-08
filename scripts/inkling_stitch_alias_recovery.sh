#!/usr/bin/env bash
set -euo pipefail
day2=/home/ubuntu/inkling-day2
day1=/home/ubuntu/inkling-day1
root="$day2/learned-layer36-stitch"
restore="$root/recovery-model-alias"
image=sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34
cd "$root"
mkdir "$restore"
python3 - <<'PY'
import json
r=json.load(open("screen/screen.json"))
assert not r["complete"] and len(r["requests"])==1 and r["requests"][0]["status"]=="ok" and r["requests"][0]["label"]=="native-prefix"
assert json.load(open("small-outcome.json"))["exit_code"]==1 and "checkpoint mini model/revision differs" in open("small.log").read()
PY
cp small-intent.json status.json screen/screen.json small.log "$restore/"
mv small-outcome.json "$restore/small-outcome.json"
common=(--ipc=host -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=8 -e PYTHONPATH=/work -v "$root/code:/work:ro" -v "$root:/run" -v "$day1:/day1:ro" -v "$day1/models:/models:ro" -v "$day2/kernel-cache:/root/.cache/flashinfer" --entrypoint python3 "$image")
sudo -n docker run --rm --runtime=runc "${common[@]}" -c 'from pathlib import Path; assert all(Path("/models",k).samefile(Path("/day1/models",k)) for k in ("Small","Mini"))' > "$restore/alias-proof.log" 2>&1
printf '{"stage":"queued_verified_saved_native_prefix","new_requests":0}\n' > status.json
exec 9>>"$day1/postqa-gpu.lock"
while true; do
 flock -x 9
 if test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; then break; fi
 flock -u 9
 sleep 5
done
cid=$(sudo -n docker run -d --name inkling-stitch-prefix-resume --gpus all "${common[@]}" -m scripts.inkling_stitch_learned_screen small --model /day1/models/Small --adapter /run/adapter --directory /run/screen --checkpoint /day1/logs/inkling-day1-train-20261207T2140Z/ridge --resume-native-prefix)
printf '{"stage":"recovering_missing_five_small_terminals","container_id":"%s"}\n' "$cid" > status.json
code=$(sudo -n docker wait "$cid")
sudo -n docker logs "$cid" > "$restore/small.log" 2>&1
flock -u 9
printf '{"exit_code":%s,"container_id":"%s","reused_native_prefix":true}\n' "$code" "$cid" > small-outcome.tmp
mv small-outcome.tmp small-outcome.json
if test "$code" = 0; then
 python3 -c 'import json; r=json.load(open("screen/screen.json")); assert r["complete"] and len(r["arms"])==4 and r["reused_native_prefix"]'
 printf '{"stage":"complete","reused_native_prefix":true}\n' > status.json
else
 printf '{"stage":"failed_model_alias_recovery","exit_code":%s}\n' "$code" > status.json
 exit "$code"
fi
