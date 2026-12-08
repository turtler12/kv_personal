#!/usr/bin/env bash
# Fit from completed paired native captures, then compare one original-position continuation.
set -euo pipefail
day2=/home/ubuntu/inkling-day2
day1=/home/ubuntu/inkling-day1
root="$day2/stitch-token-residual"
parent="$day2/learned-layer36-stitch"
image=sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34
exec 8>>"$root/supervisor.lock"
flock -n 8 || exit 0
exec 9>>"$day1/postqa-gpu.lock"
status() { echo "$1" > "$root/status.next"; mv "$root/status.next" "$root/status"; }
trap 'status failed' ERR
take_lease() {
 while true; do
  flock -x 9
  if test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; then return; fi
  flock -u 9
  sleep 5
 done
}
common=(--ipc=host -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=8 -e PYTHONPATH=/work
 -v "$root/code:/work:ro" -v "$root:/run" -v "$day2:/day2:ro" -v "$day1:/day1:ro"
 -v "$day2/kernel-cache:/root/.cache/flashinfer" --entrypoint python3 "$image")
publish_local() {
 local label=$1
 local dest="$day2/results/stitch-token-$label"
 mkdir -p "$dest"
 python3 - "$root/$label" "$dest" "$label" <<'PY'
import json,sys,pathlib,hashlib,shutil
src,dst=map(pathlib.Path,sys.argv[1:3]); stage=sys.argv[3]
names=["index.json","weights.pt","declaration.json","selection.json"] if stage=="adapter" else ["screen.json"]
rows={}
for name in names:
 p=dst/name
 shutil.copyfile(src/name,p)
 h=hashlib.sha256()
 with p.open("rb") as f:
  for chunk in iter(lambda:f.read(2**20),b""): h.update(chunk)
 rows[name]=dict(bytes=p.stat().st_size,sha256=h.hexdigest())
if stage=="adapter" and rows["weights.pt"]["sha256"]!=json.loads((dst/"index.json").read_text())["weights_sha256"]:
 raise ValueError("export weight hash mismatch")
tmp=dst/"complete.next"
tmp.write_text(json.dumps(dict(stage=stage,files=rows))); tmp.replace(dst/"complete.json")
PY
}
status waiting_for_base_adapter
while ! test -s "$parent/adapter/index.json"; do
 if test -e "$parent/fit-outcome.json"; then python3 -c 'import json,sys;sys.exit(json.load(open(sys.argv[1]))["exit_code"])' "$parent/fit-outcome.json"; fi
 sleep 15
done
if test "${1:-}" = "--resume-screen"; then
 test -s "$root/adapter/index.json" && test ! -e "$root/screen-started"
else
status queued_for_token_residual_fit
take_lease
test ! -e "$root/fit-started"
date -u > "$root/fit-started"
status fitting
sudo -n docker run --name inkling-stitch-token-fit --gpus device=0 "${common[@]}" -m kvt_vllm.inkling_stitch_token_residual \
 --source /day2/dense-hidden-local32k/captures --teacher /day2/learned-layer36-stitch/teacher \
 --design /day2/dense-hidden-local32k/design.json --oracle /day2/layer-stitch-oracle36/oracle/screen.json \
 --base /day2/learned-layer36-stitch/adapter --documents /day1/inputs/train/documents.jsonl \
 --table /day2/lexical-joint/token-table.pt --output /run/adapter > "$root/fit.log" 2>&1
flock -u 9
publish_local adapter
fi
if ! python3 -c 'import json,sys;sys.exit(0 if json.load(open(sys.argv[1]))["improves_excluded"] else 1)' "$root/adapter/index.json"; then
 status complete_no_gain; exit 0
fi
status waiting_for_matched_functional_screen
while ! test -s "$parent/small-outcome.json"; do sleep 15; done
python3 -c 'import json,sys;sys.exit(json.load(open(sys.argv[1]))["exit_code"])' "$parent/small-outcome.json"
take_lease
test ! -e "$root/screen-started"
date -u > "$root/screen-started"
status testing
sudo -n docker run --name inkling-stitch-token-screen --gpus all "${common[@]}" -m scripts.inkling_stitch_token_screen \
 --previous /day2/learned-layer36-stitch/screen --model /day1/models/Small --adapter /run/adapter --output /run/screen > "$root/screen.log" 2>&1
flock -u 9
publish_local screen
status complete
