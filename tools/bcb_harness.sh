#!/bin/bash
# BigCodeBench harness on LOCAL disk (kvt/gen_bcb.py): Python 3.10 venv with the benchmark's pinned
# Requirements/requirements-eval.txt and the bigcodebench package (--no-deps + only what sanitize/eval import), mirroring
# its Docker/Evaluate.Dockerfile at the pinned commit. Also the math_verify venv for kvt/gen_math500.py.
#   bash tools/bcb_harness.sh            # -> /root/bcb/{bigcodebench,venv}, /root/b2/mvenv
set -euo pipefail
C=09dd993f46c3fbf3a799465bb96d524edcb0b199
R=${KVT_BCB_ROOT:-/root/bcb}
export UV_CACHE_DIR=$R/uv-cache UV_LINK_MODE=copy
mkdir -p "$R"
cd "$R"
if [ ! -d bigcodebench ]; then git clone -q https://github.com/bigcode-project/bigcodebench.git; fi
git -C bigcodebench checkout -q "$C"
uv python install 3.10
[ -x venv/bin/python ] || uv venv -q --python 3.10 venv
P="uv pip install -q --python $R/venv/bin/python"
$P numpy==1.24.3 pyarrow==14.0.1
$P --no-deps ./bigcodebench
$P appdirs fire multipledispatch pqdm tempdir termcolor tqdm "tree_sitter>=0.22.0" "tree-sitter-python>=0.21.0" wget rich
# the eval requirements last (as the Dockerfile's `pip install -I -r`): their pins win (numpy 1.21.2 etc.)
$P --reinstall -r bigcodebench/Requirements/requirements-eval.txt
$P datasets==2.17.0   # as the Dockerfile (bigcodebench.sanitize imports bigcodebench.data -> datasets)
$R/venv/bin/python -c "import bigcodebench.eval, bigcodebench.sanitize, numpy, pandas, sklearn; print('bcb venv ok', numpy.__version__)"
# math_verify venv (kvt/gen_math500.py scorer)
M=/root/b2/mvenv
[ -x $M/bin/python ] || uv venv -q --python 3.12 $M
uv pip install -q --python $M/bin/python "math-verify[antlr4_13_2]==0.8.0"
$M/bin/python -c "from math_verify import parse, verify; print('mvenv ok', verify(parse('\$1/2\$'), parse('\$0.5\$')))"
rm -rf "$UV_CACHE_DIR"
