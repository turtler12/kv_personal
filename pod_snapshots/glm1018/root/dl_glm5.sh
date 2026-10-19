#!/bin/bash
# GLM-5.3 (FP8, 755 GB) receiver + GLM-4.7-Flash (bf16, 62 GB) source -> LOCAL disk. Pinned revisions.
set -u
export HF_HUB_CACHE=/root/hf-hub HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_TELEMETRY=1
mkdir -p $HF_HUB_CACHE /root/logs
dl() { uvx -q --from 'huggingface_hub[hf_xet]==0.35.3' hf download "$1" --revision "$2" --max-workers 32 \
        --include '*.json' '*.safetensors' '*.txt' '*.jinja' '*.py' 'tokenizer*' > /root/logs/dl_$3.log 2>&1; echo "$3 exit $?" >> /root/logs/dl_done.txt; }
dl zai-org/GLM-4.7-Flash 7dd20894a642a0aa287e9827cb1a1f7f91386b67 glm4.7-flash
dl zai-org/GLM-5.3 ba32f8c19c8738e2c57c71798c601d477a7bf844 glm5.3
