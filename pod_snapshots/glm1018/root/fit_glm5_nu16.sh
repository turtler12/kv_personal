#!/bin/bash
# GLM-5 generic map fit, nu = 16 (1018): sweeps/1018_glm5_sup1k_nu16.json (rc-76cf888b3325) = the nu=8 run with kv_nu 16 only. NOT launched; needs /opt/kv_cache >= dd434e7e and the GPUs free.
source /root/kvenv-glm.sh
unset HF_HUB_OFFLINE                              # FP8 hub kernel (cached after the first load)
cd /opt/kv_cache
export KVT_RECEIVER_GPUS=1,2,3,4,5,6,7            # GLM-5.3 FP8; GLM-4.7-Flash bf16 + moments + map training on cuda:0
export KVT_DOMAIN_DIR=/root/hf/kvt-raw/domain     # generic-mix-v1 (240 docs, sha b446e0d3...)
export KVT_SELFSTUDY_DIR=/root/kvt/selfstudy      # generic-selfstudy-v1.jsonl (pinned sha, stage-2 prompts)
export KVT_GLM5_POLICY=/root/kvt/policy/glm5.3_cap1024.json   # stage-2 turns (1,380 rows, thinking on)
export KVT_GLM5_EFFORT=high
export KVT_PREFILL_CHUNK=2048                     # stage-1 capture 55.8 s/doc vs 58.6 at 1024 (bench 2026-10-18); peak <= 121.2 GiB on GPUs 1-7 at 31,488 tokens; 4096 OOMs
export KVT_TEACHER_MEMO_GB=420   # every teacher memoised once: held-out ~25 GB + train ~306 GB bf16 (RAM 1.5 TB)
export KVT_TOKCACHE_DIR=/root/kvt/tokcache
export KVT_RESUME_ROOT=/root/kvt/resume           # crash-resume state on LOCAL disk (stage-1 moments ~16 GB, stage-2 state)
export KVT_DISTILL_STOP_FILE=/root/STOP_GLM5_NU16_FIT  # touch to stop stage 2 at the next held-out check (keeps the best)
date
/opt/kv-venv5/bin/python -m kvt --device cuda:0 learn --prefill glm4.7-flash --decode glm5.3 --run-config sweeps/1018_glm5_sup1k_nu16.json >> /root/logs/fit_glm5_nu16.log 2>&1
rc=$?; echo "FIT_RC=$rc"; date; exit $rc
