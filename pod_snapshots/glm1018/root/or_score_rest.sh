#!/bin/bash
# score the OpenRouter natives (CPU, nice'd, local disk): bash or_score_rest.sh <model> [<model> ...]
#   math500_think: kvt.gen_math500 (math_verify venv /root/b2/mvenv; key = KEYS.json math500_key)
#   bcb_think:     kvt.gen_bcb (venv /root/bcb/venv; key = KEYS.json bcb_key)
#   qmsum_think:   tools/qmsum_score.py --bench qmsum_think judge (google/gemini-2.5-flash; the eval's frozen key facts)
source /root/or_env.sh
export CUDA_VISIBLE_DEVICES= KVT_BCB_ROOT=/root/bcb KVT_BCB_PYTHON=/root/bcb/venv/bin/python
export KVT_MV_PYTHON=/root/b2/mvenv/bin/python OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd /root/or_code
$PY -c "import rouge_score, nltk" 2>/dev/null || uv pip install -q --python $PY rouge-score==0.1.2 nltk
R=/root/kvt/reason
for m in "$@"; do
  nice -n 10 $PY -m kvt.gen_math500 score $R/math500_think/native/$m/*.jsonl --workers 24; echo "SCORED math500_think $m rc=$?"
  nice -n 10 $PY -m kvt.gen_bcb score $R/bcb_think/native/$m/*.jsonl --workers 24; echo "SCORED bcb_think $m rc=$?"
  nice -n 10 $PY tools/qmsum_score.py --bench qmsum_think judge --file $R/qmsum_think/native/$m/*.jsonl --workers 8; echo "SCORED qmsum_think $m rc=$?"
done
echo SCORE_REST_DONE
