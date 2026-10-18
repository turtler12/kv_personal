# 1018 Mistral pod env (local-first). Source me.
source /workspace/kvenv-gpu.sh
export HF_HOME=/root/hf HF_HUB_CACHE=/dev/shm/hf-hub HF_DATASETS_OFFLINE=1
export M18=/root/m18
export KVT_MAPPER_ROOT=$M18/mappers KVT_RUNCONFIG_ROOT=$M18/runconfigs KVT_CACHE_ROOT=$M18/cache
export KVT_RUN_ROOT=$M18/runs KVT_PLOT_ROOT=$M18/plots KVT_REASON_ROOT=$M18/reason KVT_POLICY_STORE=$M18/policy_cont
export KVT_QUEUE_DIR=$M18/q KVT_SHARED_LOCK=$M18/q/shared.lock KVT_TEACHER_STORE=off
export KVT_DEVEVAL_SCORER_VERSION=deveval-score-v2-clean
export PYTHONPATH=/opt/kv_cache/research
export OMP_NUM_THREADS=16
cd /opt/kv_cache
export KVT_CAPTURE_STORE=/root/kvt-cap            # stage-1 captures on LOCAL disk (184 GB for the Mistral pair)
export KVT_DEVEVAL_ROOT=/root/m18/deveval_logs    # never copy score logs to /workspace
