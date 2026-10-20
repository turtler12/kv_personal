#!/usr/bin/env bash
# Phase 0 on a fresh pod (code already rsynced to /opt/kv_cache from branch nu-sweep-1019): venv, pinned 1.7B / 8B
# weights in /dev/shm, inputs copied from /workspace to local disk ONCE (serial; one reader).
set -euo pipefail
source /opt/kv_cache/tools/nu_sweep_1019/env.sh
L=/workspace/lambda_OT
mkdir -p $NU/{logs,s1,maps,mappers,runconfigs,policy_cont,policy_cont16k,domain,selfstudy} "$HF_HUB_CACHE" "$KVT_QUEUE_DIR"
[ -x "$PY" ] || { uv sync -q --project research/kv-transfer --locked; rm -rf "$UV_CACHE_DIR"; }
$PY - <<'EOF'
from huggingface_hub import snapshot_download
from kvt.registry import REGISTRY
for name in ("1.7B", "8B"):
    p = REGISTRY[name]
    print(name, snapshot_download(p.model_id, revision=p.revision, allow_patterns=["*.json", "*.safetensors", "*.txt",
                                                                                   "*.jinja"]), flush=True)
EOF
cpf() { mkdir -p "$(dirname "$2")"; [ -s "$2" ] || { timeout 900 cp "$1" "$2.tmp" && mv "$2.tmp" "$2"; }; echo "ok $2"; }
cpf $L/hf/kvt-raw/domain/generic-mix-v1.jsonl $NU/domain/generic-mix-v1.jsonl
cpf $L/hf/kvt-raw/domain/generic-mix-v1.json $NU/domain/generic-mix-v1.json
cpf $L/kvt/reasoning_corpus/generic-selfstudy-v1.jsonl $NU/selfstudy/generic-selfstudy-v1.jsonl
cpf $L/kvt/reasoning_corpus/generic-selfstudy-v1.meta.json $NU/selfstudy/generic-selfstudy-v1.meta.json
cpf $L/kvt/v2_sup1k/runconfigs/rc-8660e1807241.json $RC
for f in $L/kvt/policy_answers/8B/cap1024/8B-*.json; do cpf $f $NU/policy_cont/$(basename $f); done
for f in $L/kvt/policy_answers/8B/cap16384/8B-*.json; do cpf $f $NU/policy_cont16k/$(basename $f); done
# canonical references: the sup1k map and its kvt-learn stage-1 base (nu 8)
cpf $L/kvt/v2_sup1k/mappers/G2n8sup1k.safetensors $NU/maps/G2n8sup1k.safetensors
cpf $L/kvt/v2_sup1k/mappers/1.7B-to-8B/mapper-k8-l0.01-s16-std0-f3e50568ec81-ridge_distill.safetensors \
    $NU/maps/canon_base_k8.safetensors
$PY -c "import torch; print('torch', torch.__version__, 'gpus', torch.cuda.device_count())"
sha256sum $NU/selfstudy/generic-selfstudy-v1.jsonl $NU/domain/generic-mix-v1.jsonl
df -h / /dev/shm | tail -2
echo SETUP_DONE
