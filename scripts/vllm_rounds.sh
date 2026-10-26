#!/bin/bash
# Decode mapped GLM-5.3 eval steps on vLLM: per step, rounds of export (kvt TP4) -> decode (vLLM TP4) -> ingest
# until an export writes nothing. Usage (pod, from a vllmdecode checkout): scripts/vllm_rounds.sh PIPE EVAL...
set -uo pipefail
PIPE=$1; shift
KVT=/root/kvt/_hot/venv/bin/python
VLLM=/root/venv-vllm/bin/python
MODEL=${MODEL:-/root/kvt/_hot/weights/models--zai-org--GLM-5.3/snapshots/ba32f8c19c8738e2c57c71798c601d477a7bf844}
MAXGB=${MAXGB:-150}
export KVT_HOT=${KVT_HOT:-/root/kvt}
source scripts/env.sh >/dev/null
for EV in "$@"; do
  STEP="eval-glm4.7-flash__glm5.3/map:sup1k_tok/${EV}/screen"
  D=/dev/shm/kvt_vllm/${EV//@/_}
  for round in $(seq 50); do
    echo "== $EV round $round export $(date +%T)"
    out=$($KVT -m torch.distributed.run --standalone --nproc-per-node=4 -m kvt.gen.vllm_slots export \
          --pipeline "$PIPE" --step "$STEP" --dir "$D" --max-gb "$MAXGB" 2>&1 | tee -a "$D.export.log" | grep '^{"exported"' | head -1)
    echo "   export: ${out:-FAILED}"
    [ -z "$out" ] && { echo "EXPORT FAILED $EV"; exit 1; }
    n=$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d['exported']+d['deferred'])" "$out")
    echo "== $EV round $round decode $(date +%T)"
    (unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF; source /root/venv-vllm/env.sh >/dev/null; $VLLM kvt_vllm/decode.py --dir "$D" --model "$MODEL" --tp 4) 2>&1 \
      | tee -a "$D.decode.log" | grep -aE '^[0-9]+/[0-9]+ rows|requests to decode|Error|error|Traceback' | grep -av '^kernels'
    [ "${PIPESTATUS[0]}" = 0 ] || { echo "DECODE FAILED $EV"; exit 1; }
    echo "== $EV round $round ingest $(date +%T)"
    CUDA_VISIBLE_DEVICES= $KVT -m kvt.gen.vllm_slots ingest --pipeline "$PIPE" --step "$STEP" --dir "$D" 2>&1 \
      | tee -a "$D.ingest.log" | grep '^{"ingested"' || { echo "INGEST FAILED $EV"; exit 1; }
    rm -f "$D"/kv/*.safetensors   # decoded rows are in results.jsonl; free /dev/shm for the next round
    [ "$n" = 0 ] && break
  done
  echo "DONE $EV $(date +%T)"
done
echo "ALL DONE"
