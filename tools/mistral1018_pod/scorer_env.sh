# scorer env (CPU only) on the 1018 pod: rs_env.sh + scorer roots, all LOCAL (never /workspace). Source me.
source /root/rs/rs_env.sh
export CUDA_VISIBLE_DEVICES=
export KVT_DEVEVAL_HARNESS=/root/deveval KVT_DEVEVAL_VENV=/root/deveval-venv
export KVT_DEVEVAL_ROOT=/root/m18/deveval_logs        # gold/score log copies (default would be /workspace!)
export KVT_DEVEVAL_TMPDIR=/root/deveval_tmp            # per-repo TMPDIR, emptied after each repo job
export KVT_DEVEVAL_SCORER_VERSION=deveval-score-v2-clean
export KVT_BCB_ROOT=/root/bcb KVT_BCB_PYTHON=/root/bcb/venv/bin/python
export KVT_MV_PYTHON=/root/b2/mvenv/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p /root/m18/deveval_logs /root/deveval_tmp
