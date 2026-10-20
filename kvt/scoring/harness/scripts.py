"""Bash builders of the scorer environments (ported from the old ``tools/deveval_harness.sh`` and
``tools/bcb_harness.sh`` + ``tools/mistral1018_pod/bcb_pin_fix.sh``). Each returns the script text for one environment
directory ``env`` (``_hot/scorer_envs/<scorer>@<version>``, local disk: /dev/shm is noexec on RunPod and the geesefs
volume is too slow for the harness's per-item file swaps). Inputs come only from data pins under ``<hot>/data/``
(never fetched into a pin): ``eval-raw/deveval/`` (DevEval repo + Source_Code archives, the dependency time pin, nltk
punkt), ``bcb-env/`` (the frozen BCB helper-dependency freeze). Pins of every installed package are the old ones,
so the environment lock hash (``kvt.scoring.harness.env_hash``) reproduces the plotted legacy keys."""

from __future__ import annotations

import shlex
from pathlib import Path

__all__ = ["BCB_COMMIT", "DEVEVAL_GH", "DEVEVAL_HF", "MATH_VERIFY_PIN", "NLTK_COMMIT", "bcb_script", "deveval_script",
           "math500_script"]

DEVEVAL_GH = "gh-c1653455e0a1"          # DevEval GitHub repo snapshot (pass_k.py, data.tar.gz, requirement.txt)
DEVEVAL_HF = "hf-16ff740d87f5"          # Source_Code.tar.gz from the HF dataset at this revision
NLTK_COMMIT = "5db857e6f7df11eabb5e5665836db9ec8df07e28"
DEVEVAL_CONSTRAINTS = "constraints-2024-06-20.txt"
BCB_COMMIT = "09dd993f46c3fbf3a799465bb96d524edcb0b199"
MATH_VERIFY_PIN = "math-verify[antlr4_13_2]==0.8.0"


def _q(p: Path | str) -> str:
    return shlex.quote(str(p))


def deveval_script(env: Path, raw: Path) -> str:
    """DevEval harness: ``env/harness/{pass_k.py, check_source_code.py, utils.py, data.jsonl, Source_Code/,
    nltk_data/, constraints.txt}`` and a Python 3.9 venv ``env/venv`` with exactly DevEval's pins. ``raw`` =
    ``<hot>/data/eval-raw/deveval``."""
    return f"""#!/bin/bash
set -euo pipefail
H={_q(env / "harness")}
V={_q(env / "venv")}
RAW={_q(raw)}
GH=$RAW/{DEVEVAL_GH}
HFD=$RAW/{DEVEVAL_HF}
mkdir -p "$H"
for f in pass_k.py check_source_code.py utils.py requirement.txt; do cp "$GH/$f" "$H/$f"; done
[ -s "$H/data.jsonl" ] || tar -xzf "$GH/data.tar.gz" -C "$H"
[ -d "$H/Source_Code" ] || tar -xzf "$HFD/Source_Code.tar.gz" -C "$H"
# NLTK punkt (DevEval README: NLTK_DATA=<DevEval>/nltk_data; sumy's tests need punkt): nltk_data @ {NLTK_COMMIT}
if [ ! -d "$H/nltk_data/tokenizers/punkt" ]; then
  [ -s "$RAW/nltk/punkt.zip" ] || {{ echo "data pin eval-raw lacks deveval/nltk/punkt.zip"; exit 1; }}
  mkdir -p "$H/nltk_data/tokenizers"
  python3 -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$RAW/nltk/punkt.zip" \\
    "$H/nltk_data/tokenizers"
fi
# dependency time pin: unpinned packages at their newest release before the Source_Code upload; the same file
# constrains every egg fetch of the test runs (kvt.scoring.deveval sets PIP_CONSTRAINT from the harness copy)
C=$RAW/{DEVEVAL_CONSTRAINTS}
[ -s "$C" ] || {{ echo "data pin eval-raw lacks deveval/{DEVEVAL_CONSTRAINTS}"; exit 1; }}
cp "$C" "$H/constraints.txt"
export PIP_CONSTRAINT=$H/constraints.txt
[ -x "$V/bin/python" ] || python3.9 -m venv "$V"
"$V/bin/python" -m pip install -q "pip==23.3"
"$V/bin/python" -m pip install -q "setuptools==68.0.0" "wheel==0.41.2" "pytest==7.4.0" "pytest-runner==6.0.0" \\
  "func_timeout==4.3.5" "tqdm==4.65.0" "pluggy==1.0.0" "iniconfig==1.1.1" "packaging==23.1" "exceptiongroup==1.0.4" \\
  "tomli==2.0.1"
"$V/bin/python" -m pip install -q -r "$H/requirement.txt"
"$V/bin/python" -m pip freeze > "$H/pip_freeze.txt"
"$V/bin/python" -c "import sys, pkg_resources, pytest, setuptools; print('harness ok', sys.version.split()[0])"
echo HARNESS_DONE
"""


def bcb_script(env: Path, pin: Path) -> str:
    """BigCodeBench harness: ``env/bigcodebench`` at the pinned commit and a Python 3.10 venv ``env/venv`` with the
    benchmark's ``requirements-eval.txt`` + the ``bigcodebench`` package (no deps; only what sanitize / eval import),
    mirroring its Docker/Evaluate.Dockerfile; then the helper dependencies re-pinned from ``pin/bcb_venv_freeze.txt``
    (the 10-17 build's freeze; old ``bcb_pin_fix.sh``) so the lock matches the plotted key. ``mkdir -p
    /nonexistent_path`` reproduces the old pods' filesystem state (BigCodeBench/536 test_case_7 depends on it)."""
    return f"""#!/bin/bash
set -euo pipefail
R={_q(env)}
PIN={_q(pin)}
export UV_CACHE_DIR=$R/uv-cache UV_LINK_MODE=copy
mkdir -p "$R"
cd "$R"
[ -d bigcodebench ] || git clone -q https://github.com/bigcode-project/bigcodebench.git
git -C bigcodebench checkout -q {BCB_COMMIT}
uv python install 3.10
[ -x venv/bin/python ] || uv venv -q --python 3.10 venv
P="uv pip install -q --python $R/venv/bin/python"
$P numpy==1.24.3 pyarrow==14.0.1
$P --no-deps ./bigcodebench
$P appdirs fire multipledispatch pqdm tempdir termcolor tqdm "tree_sitter>=0.22.0" "tree-sitter-python>=0.21.0" wget rich
# the eval requirements last (as the Dockerfile's `pip install -I -r`): their pins win (numpy 1.21.2 etc.)
$P --reinstall -r bigcodebench/Requirements/requirements-eval.txt
$P datasets==2.17.0
[ -s "$PIN/bcb_venv_freeze.txt" ] || {{ echo "data pin bcb-env lacks bcb_venv_freeze.txt"; exit 1; }}
$P -c "$PIN/bcb_venv_freeze.txt" certifi httpcore2 httpx2 smart-open
$R/venv/bin/python -c "import bigcodebench.eval, bigcodebench.sanitize, numpy, pandas, sklearn; print('bcb venv ok')"
mkdir -p /nonexistent_path
rm -rf "$UV_CACHE_DIR"
echo HARNESS_DONE
"""


def math500_script(env: Path) -> str:
    """math_verify environment: a Python 3.12 venv ``env/venv`` with ``math-verify`` pinned (old ``/root/b2/mvenv``)."""
    return f"""#!/bin/bash
set -euo pipefail
R={_q(env)}
export UV_CACHE_DIR=$R/uv-cache UV_LINK_MODE=copy
mkdir -p "$R"
[ -x "$R/venv/bin/python" ] || uv venv -q --python 3.12 "$R/venv"
uv pip install -q --python "$R/venv/bin/python" "{MATH_VERIFY_PIN}"
"$R/venv/bin/python" -c "from math_verify import parse, verify; print('mvenv ok', verify(parse('\\$1/2\\$'), parse('\\$0.5\\$')))"
rm -rf "$UV_CACHE_DIR"
echo HARNESS_DONE
"""
