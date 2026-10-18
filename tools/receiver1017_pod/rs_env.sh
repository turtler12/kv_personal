# 1017 receiver-size study: pod env (local-first roots). source me.
source /workspace/kvenv-gpu.sh
export RS=/root/rs
export KVT_REASON_ROOT=$RS/reason
export KVT_CACHE_ROOT=$RS/cache
export KVT_MAPPER_ROOT=$RS/mappers
export KVT_RUNCONFIG_ROOT=$RS/runconfigs
export KVT_RUN_ROOT=$RS/runs
export KVT_PLOT_ROOT=$RS/plots
export KVT_POLICY_STORE=$RS/policy_cont
export KVT_DOMAIN_DIR=$RS/domain
export KVT_SELFSTUDY_DIR=$RS/selfstudy
export KVT_DEVEVAL_ROOT=$RS/deveval_logs
export KVT_DEVEVAL_SCORER_VERSION=deveval-score-v2-clean
export KVT_DEVEVAL_HARNESS=/root/deveval
export KVT_DEVEVAL_VENV=/root/deveval-venv
export KVT_QUEUE_DIR=/root/q
export KVT_SHARED_LOCK=/root/q/shared.lock
export OMP_NUM_THREADS=20
export MKL_NUM_THREADS=20
[ -f /root/rs/rs_env_extra.sh ] && source /root/rs/rs_env_extra.sh
cd /opt/kv_cache
