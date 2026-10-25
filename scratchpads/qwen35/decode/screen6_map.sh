#!/bin/bash
# screen6 for ONE map arm (pod, inside the podrun dir), fast evals first; each eval its own process, continue on failure.
K=${1:?map run key}
for e in arc quality_off longbench2_off deveval math500 zebralogic; do
  .venv/bin/python scratchpads/qwen35/decode/run_screen.py --n 100 --map-key "$K" --evals $e --arms map:sup1k \
    || echo "SCREEN-FAIL $e"
done
echo SCREEN-ALL-DONE
