# scorer env (CPU only) on the GLM pod, all LOCAL roots. Source me.
source /root/kvenv-glm.sh
export HF_HOME=/root/hf
export CUDA_VISIBLE_DEVICES=
export KVT_DEVEVAL_HARNESS=/root/deveval KVT_DEVEVAL_VENV=/root/deveval-venv
export KVT_DEVEVAL_ROOT=/root/kvt/deveval_logs
export KVT_DEVEVAL_TMPDIR=/root/deveval_tmp
export KVT_DEVEVAL_SCORER_VERSION=deveval-score-v2-clean
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p /root/kvt/deveval_logs /root/deveval_tmp
cd /opt/kv_cache
