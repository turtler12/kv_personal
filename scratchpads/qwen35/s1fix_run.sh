#!/bin/bash
# Q35-S1FIX on the pod (run from the podrun.sh sync dir, env from podrun.sh): Qwen3.5 pool rebuild in the private
# roots, the adapter / stage-1 tests, the h-feature stage 1 at nu = 2 blocks (sup1k settings; held-out boundary NLL +
# NRMSE), map:sup1k registered from it, then the reference rows (natives, oracle, zero-S) + per-layer NRMSE.
# GPU = $GPU (one GPU). Never writes /workspace.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=${GPU:-0}
say() { echo "$(date -u +%FT%TZ) $*"; }
say "start GPU $CUDA_VISIBLE_DEVICES hot $KVT_HOT"
mkdir -p "$KVT_HOT/data"
[ -f "$KVT_HOT/data/generic-mix-units-v1/MANIFEST.json" ] || cp -r /workspace/kvt/data/generic-mix-units-v1 "$KVT_HOT/data/"
[ -f "$KVT_HOT/data/generic-mix-v1-qwen3.5/MANIFEST.json" ] || \
  .venv/bin/python -m kvt.data.pool build generic-mix-v1-qwen3.5 --cache-dir /dev/shm/hf-hub | tail -5
say POOL_DONE
.venv/bin/python -m pytest -q -p no:cacheprovider tests/stage1/test_insample.py tests/stage1/test_reldepth_bands.py \
  tests/models_qwen35/test_qwen35_tiny.py tests/models_qwen35/test_qwen35_stage1.py tests/models_qwen35/test_qwen35_exact.py \
  tests/models/test_registry.py -s 2>&1 | grep -E "Q35-EXACT|passed|failed|FAILED|Error" | cut -c1-400
say TESTS_DONE
.venv/bin/python -m kvt fit --pair qwen3.5-0.8b__qwen3.5-4b --map sup1k --stage1-only --nu 2
say SWEEP_DONE
.venv/bin/python scratchpads/qwen35/s1fix_fit.py
say FIT_DONE
.venv/bin/python scratchpads/qwen35/s1fix_diag.py --nus 2 --out "$KVT_HOT/s1fix_diag"
say DIAG_DONE
