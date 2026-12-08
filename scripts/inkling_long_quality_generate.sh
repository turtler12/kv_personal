#!/usr/bin/env bash
set -euo pipefail
base=/home/ubuntu/inkling-mini-day1
run="$base/long9-inputs"
pin=c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a
image=sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34
exec 8>>"$run/generator.lock"
flock -n 8 || exit 0
status() {
 python3 - "$run/status.json" "$1" <<'PY'
import json,os,sys,time
p,s=sys.argv[1:];t=p+'.tmp'
with open(t,'w')as f:json.dump(dict(stage=s,pid=os.getppid(),updated_unix=time.time(),model_requests=0,cpu_only=True),f,indent=2)
os.replace(t,p)
PY
}
trap 'status generator_failed' ERR
status fetching_exact_canonical_ruler_source
if ! test -d "$run/RULER/.git"; then
 git init -q "$run/RULER"
 git -C "$run/RULER" remote add origin https://github.com/NVIDIA/RULER.git
 GIT_LFS_SKIP_SMUDGE=1 git -C "$run/RULER" fetch -q --depth 1 origin "$pin"
 GIT_LFS_SKIP_SMUDGE=1 git -C "$run/RULER" checkout -q --detach FETCH_HEAD
fi
test "$(git -C "$run/RULER" rev-parse HEAD)" = "$pin"
status generating_canonical_nine_questions_cpu_only
sudo -n docker run --rm --cpus 3 --memory 12g --name inkling-long9-generator \
 -e CUDA_VISIBLE_DEVICES= -e PYTHONHASHSEED=0 -e TOKENIZERS_PARALLELISM=false -e RAYON_NUM_THREADS=1 \
 -e OMP_NUM_THREADS=1 -e NLTK_DATA=/run/nltk_data -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
 -v /usr/bin/git:/usr/local/bin/git:ro -v "$run:/run" -v "$run/code:/code:ro" -v "$base/models:/models:ro" \
 --entrypoint bash "$image" -lc '
 set -euo pipefail
 python3 -m pip install --disable-pip-version-check --target /run/generator-deps --no-deps scipy==1.17.0 joblib==1.5.3 wonderwords==2.2.0 nltk==3.9.1 tenacity==9.1.2
 mkdir -p /run/generator-bin
 ln -sf "$(command -v python3)" /run/generator-bin/python
 export PATH=/run/generator-bin:$PATH
 export PYTHONPATH=/run/generator-deps:/code
 python3 -c "import scipy, yaml, nltk, wonderwords; from transformers import AutoTokenizer; AutoTokenizer.from_pretrained(\"/models/Mini\", trust_remote_code=True, local_files_only=True)"
 git config --global --add safe.directory /run/RULER
 python3 -P -m scripts.inkling_long_quality_inputs generate --repository /run/RULER --tokenizers /models --output /run/generated
 ' > "$run/generation.log" 2>&1
sudo -n chown -R "$(id -u):$(id -g)" "$run/generated"
status frozen_nine_question_index_ready_no_gpu_queued
