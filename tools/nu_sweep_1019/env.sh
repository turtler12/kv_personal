# 1019 nu sweep: pod env (local-first roots, as tools/receiver1017_pod/rs_env.sh). source me.
source /workspace/kvenv-gpu.sh
export NU=/root/nu
export KVT_REASON_ROOT=$NU/reason
export KVT_CACHE_ROOT=$NU/cache
export KVT_MAPPER_ROOT=$NU/mappers
export KVT_RUNCONFIG_ROOT=$NU/runconfigs
export KVT_RUN_ROOT=$NU/runs
export KVT_PLOT_ROOT=$NU/plots
export KVT_POLICY_STORE=$NU/policy_cont          # 8B cap-1024 answers (the sup1k stage-2 supervision)
export KVT_DOMAIN_DIR=$NU/domain
export KVT_SELFSTUDY_DIR=$NU/selfstudy
export WHY_LONG_OUT=$NU/why_long
export WHY_LONG_MAPS=$NU/maps
export OMP_NUM_THREADS=20
export MKL_NUM_THREADS=20
export RC=$NU/runconfigs/rc-8660e1807241.json    # canonical generic recipe G2n8-sup1k
export PY=/opt/kv-venv/bin/python
cd /opt/kv_cache
