#!/bin/bash
# GLM pair weights -> LOCAL disk (/root/hf-hub; /dev/shm 704G < 717 GB receiver). Pinned revisions.
set -u
export HF_HUB_CACHE=/root/hf-hub HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_TELEMETRY=1
mkdir -p $HF_HUB_CACHE /root/logs
dl() { uvx -q --from 'huggingface_hub[hf_xet]==0.35.3' hf download "$1" --revision "$2" --max-workers 32 \
        --include '*.json' '*.safetensors' '*.txt' '*.jinja' 'tokenizer*' > /root/logs/dl_$3.log 2>&1; echo "$3 exit $?" >> /root/logs/dl_done.txt; }
dl zai-org/GLM-4-9B-0414 645b8482494e31b6b752272bf7f7f273ef0f3caf glm4-9B
dl zai-org/GLM-4.7 602d01efcdd332c5238ca4bcede555defbe83eb7 glm4.7-355B
