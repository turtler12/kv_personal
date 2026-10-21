#!/bin/bash
# Pod: stage the old builder's inputs on LOCAL disk, then run old_units_export.py (old code, separate process).
# One serial /workspace reader (the FineWeb-long pool copy, once). Log: /root/pool_build/export.log
set -euo pipefail
R=/root/gen_raw
mkdir -p $R/fineweb-long $R/am-qwen3-s0 $R/hfhome/kvt-raw $R/xet /root/pool_build/out
WEB=$R/fineweb-long/rows250k-2250k.jsonl
if [ ! -s $WEB ]; then
  timeout 1800 cp /workspace/lambda_OT/hf/kvt-raw/fineweb-long/rows250k-2250k.jsonl $WEB.part && mv $WEB.part $WEB
fi
for f in am-qwen3-reasoning-r49844817-resp1024-pre8192-s0-dc2.jsonl am-qwen3-chat-r49844817-resp1024-pre8192-s0-dc2.jsonl; do
  [ -s $R/am-qwen3-s0/$f ] || { timeout 600 cp /workspace/lambda_OT/kvt/reasoning_corpus/$f $R/am-qwen3-s0/$f.part && mv $R/am-qwen3-s0/$f.part $R/am-qwen3-s0/$f; }
done
# private HF_HOME: the read-only reference raw data by symlink + the local FineWeb-long copy (old code reads HF_HOME/kvt-raw)
for d in /root/kvt_data_ref/hf/kvt-raw/*; do ln -sfn $d $R/hfhome/kvt-raw/$(basename $d); done
ln -sfn $R/fineweb-long $R/hfhome/kvt-raw/fineweb-long
ln -sfn /root/kvt_data_ref/hf/datasets $R/hfhome/datasets
export KVT_GEN_RAW=$R HF_HOME=$R/hfhome HF_XET_CACHE=$R/xet HF_HUB_CACHE=/root/hf-hub \
  HF_DATASETS_CACHE=/root/kvt_data_ref/hf/datasets HF_DATASETS_OFFLINE=1 KVT_ROOT=/root/kvt_data_ref/kvt \
  KVT_DOMAIN_DIR=$R/domain PYTHONPATH=/root/kvt_ref OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
cd /tmp
/root/kvc/.venv/bin/python /root/pool_build/old_units_export.py /root/pool_build/out
