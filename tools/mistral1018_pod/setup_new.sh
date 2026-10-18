#!/bin/bash
# New-pod bootstrap (run ON the pod after /opt/kv_cache is cloned and /root/rs/* copied): venv + weights + restore in
# parallel (weights: 2 streams; /workspace: ONE reader = restore.sh), then the small pieces, scorer envs, sync loop.
set -u
cd /root/rs; mkdir -p logs
bash rebuild_venv.sh > logs/venv.log 2>&1 & V=$!
bash dl_mistral.sh > logs/dl.log 2>&1 & D=$!
bash restore.sh > logs/restore.log 2>&1 & S=$!
wait $V; echo "venv: $(tail -n1 logs/venv.log)"
/opt/kv-venv/bin/python -c "import torch; print('torch', torch.__version__, 'gpus', torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], 'arch', torch.cuda.get_arch_list()); x=torch.randn(256,256,device='cuda'); print('matmul ok', bool((x@x).abs().sum()>0))"
UV_CACHE_DIR=/root/uv-cache-x uv pip install -q --python /opt/kv-venv/bin/python rouge-score==0.1.2 && rm -rf /root/uv-cache-x /root/uv-cache && echo "rouge-score ok"
wait $D; echo "weights: $(tail -n1 logs/dl.log)"
HF_HUB_CACHE=/dev/shm/hf-hub /root/hfdl/bin/python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('Qwen/Qwen3-1.7B', revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e', allow_patterns=['*.json','*.txt','merges.txt','vocab.json']))" && echo "qwen tokenizer ok"
wait $S; echo "restore: $(tail -n1 logs/restore.log)"
bash mk_runconfigs.sh
mkdir -p /nonexistent_path /root/kvt-cap   # capstore warm is a silent no-op without its store dir
( bash build_deveval.sh > logs/build_deveval.log 2>&1; echo "deveval: $(tail -n1 logs/build_deveval.log)" ) &
( bash build_bcb.sh > logs/build_bcb.log 2>&1 && bash bcb_pin_fix.sh > logs/bcb_pin_fix.log 2>&1; echo "bcb: $(tail -n2 logs/bcb_pin_fix.log | tr '\n' ' ')" ) &
setsid nohup bash sync_loop.sh 600 > /dev/null 2>&1 < /dev/null &
wait
df -h / /dev/shm | tail -2; free -g | head -2
echo SETUP_DONE
