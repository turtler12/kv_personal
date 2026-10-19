# env for tools/or_native.py on the GLM pod (source me)
source /root/kvenv-glm.sh
export KVT_REASON_ROOT=/root/kvt/reason KVT_POLICY_STORE=/root/kvt/policy_cont KVT_SELFSTUDY_DIR=/root/kvt/selfstudy
export OMP_NUM_THREADS=8
PY=/opt/or-venv/bin/python
cd /root/or_code
