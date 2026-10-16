#!/bin/bash
# DevEval test harness on LOCAL disk (instructions/1014_code_summ.md §2; BENCHMARKS.md "DevEval gold check").
#   bash tools/deveval_harness.sh [HARNESS_DIR=/root/deveval] [VENV=/root/deveval-venv]
# Inputs: the pinned raw files (kvt.gen_deveval fetch) under $HF_HOME/kvt-raw/deveval/{gh-c1653455e0a1,hf-16ff740d87f5}.
# Builds: HARNESS_DIR/{pass_k.py, check_source_code.py, utils.py, data.jsonl, Source_Code/, nltk_data/} and a Python
# 3.9 venv with exactly DevEval's pins (environment.txt conda pins that pip can install + requirement.txt).
# Local disk only: /dev/shm is noexec on RunPod and /workspace (geesefs) is too slow for the per-item file swaps.
set -euo pipefail
H=${1:-/root/deveval}
V=${2:-/root/deveval-venv}
RAW=${HF_HOME:-/workspace/lambda_OT/hf}/kvt-raw/deveval
GH=$RAW/gh-c1653455e0a1
HFD=$RAW/hf-16ff740d87f5
mkdir -p "$H"
for f in pass_k.py check_source_code.py utils.py requirement.txt; do cp "$GH/$f" "$H/$f"; done
[ -s "$H/data.jsonl" ] || tar -xzf "$GH/data.tar.gz" -C "$H"
if [ ! -d "$H/Source_Code" ]; then
  tar -xzf "${SRC_TGZ:-$HFD/Source_Code.tar.gz}" -C "$H"
fi
mkdir -p "$H/nltk_data"
# NLTK data (DevEval README: NLTK_DATA=<DevEval>/nltk_data; sumy's tests need punkt): nltk_data gh-pages @ pinned commit
NLTK_COMMIT=${NLTK_COMMIT:-5db857e6f7df11eabb5e5665836db9ec8df07e28}
if [ ! -d "$H/nltk_data/tokenizers/punkt" ]; then
  mkdir -p "$H/nltk_data/tokenizers" "$RAW/nltk"
  [ -s "$RAW/nltk/punkt.zip" ] || curl -sSfL --retry 5 -o "$RAW/nltk/punkt.zip" \
    "https://raw.githubusercontent.com/nltk/nltk_data/$NLTK_COMMIT/packages/tokenizers/punkt.zip"
  python3 -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$RAW/nltk/punkt.zip" "$H/nltk_data/tokenizers"
fi
# dependency time pin (kvt.gen_deveval DEP_CUTOFF): unpinned packages at their newest release before the Source_Code
# upload; the same file constrains every egg fetch of the test runs (kvt.gen_deveval._env sets PIP_CONSTRAINT)
C=$RAW/constraints-2024-06-20.txt
if [ -s "$C" ]; then cp "$C" "$H/constraints.txt"; export PIP_CONSTRAINT=$H/constraints.txt; echo "constraints: $C"; else echo "WARNING: no $C (python -m kvt.gen_deveval constraints)"; fi
if [ ! -x "$V/bin/python" ]; then
  python3.9 -m venv "$V"
fi
"$V/bin/python" -m pip install -q "pip==23.3"
"$V/bin/python" -m pip install -q "setuptools==68.0.0" "wheel==0.41.2" "pytest==7.4.0" "pytest-runner==6.0.0" \
  "func_timeout==4.3.5" "tqdm==4.65.0" "pluggy==1.0.0" "iniconfig==1.1.1" "packaging==23.1" "exceptiongroup==1.0.4" \
  "tomli==2.0.1"
"$V/bin/python" -m pip install -q -r "$H/requirement.txt"
"$V/bin/python" -m pip freeze > "$H/pip_freeze.txt"
"$V/bin/python" -c "import sys, pkg_resources, pytest, setuptools; print('harness ok', sys.version.split()[0], 'pytest', pytest.__version__, 'setuptools', setuptools.__version__)"
du -sh "$H/Source_Code" | cat
echo HARNESS_DONE
