#!/bin/bash
# Decode mapped GLM-5.3 eval steps on vLLM, every step in the same round: export (one kvt TP4 load) -> decode (one
# vLLM TP4 load) -> ingest, until no step exports anything. Usage (pod, vllmdecode checkout): $0 PIPE EVAL...
set -uo pipefail
PIPE=$1; shift
KVT=/root/kvt/_hot/venv/bin/python
VLLM=/root/venv-vllm/bin/python
MODEL=${MODEL:-/root/kvt/_hot/weights/models--zai-org--GLM-5.3/snapshots/ba32f8c19c8738e2c57c71798c601d477a7bf844}
MAXGB=${MAXGB:-230}
L=/dev/shm/kvt_vllm/all
export KVT_HOT=${KVT_HOT:-/root/kvt}
source scripts/env.sh >/dev/null
SA=(); DA=(); DIRS=()
for EV in "$@"; do
  D=/dev/shm/kvt_vllm/${EV//@/_}
  SA+=(--step "eval-glm4.7-flash__glm5.3/map:sup1k_tok/${EV}/screen" --dir "$D"); DA+=(--dir "$D"); DIRS+=("$D")
done
for round in $(seq 30); do
  echo "== round $round export $(date +%T)"
  $KVT -m torch.distributed.run --standalone --nproc-per-node=4 -m kvt.gen.vllm_slots export --pipeline "$PIPE" \
    "${SA[@]}" --max-gb "$MAXGB" > "$L.export.$round.log" 2>&1
  rc=$?
  grep -a '^{"step"' "$L.export.$round.log" | sort -u
  [ $rc = 0 ] || { echo "EXPORT FAILED round $round (rc $rc)"; exit 1; }
  n=$(grep -a '^{"step"' "$L.export.$round.log" | sort -u | python3 -c "
import json,sys; print(sum(json.loads(l)['exported'] + json.loads(l)['deferred'] for l in sys.stdin))")
  [ "$n" = 0 ] && { echo "ALL DONE $(date +%T)"; exit 0; }
  echo "== round $round decode $(date +%T)"
  (unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF; source /root/venv-vllm/env.sh >/dev/null
   $VLLM kvt_vllm/decode.py "${DA[@]}" --model "$MODEL" --tp 4) > "$L.decode.$round.log" 2>&1
  rc=$?
  grep -aE ': [0-9]+/[0-9]+ rows|requests to decode' "$L.decode.$round.log"
  [ $rc = 0 ] || { echo "DECODE FAILED round $round (rc $rc)"; exit 1; }
  echo "== round $round ingest $(date +%T)"
  CUDA_VISIBLE_DEVICES= $KVT -m kvt.gen.vllm_slots ingest --pipeline "$PIPE" "${SA[@]}" > "$L.ingest.$round.log" 2>&1 \
    || { echo "INGEST FAILED round $round"; exit 1; }
  grep -a '^{"step"' "$L.ingest.$round.log"
  for D in "${DIRS[@]}"; do rm -f "$D"/kv/*.safetensors; done   # decoded rows are in results.jsonl
done
echo "ROUND LIMIT"
