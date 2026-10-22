#!/bin/bash
# The remaining screen6 evals (pod, inside the podrun dir): each eval its own process, continue on failure.
K=${1:?map run key}
P=".venv/bin/python scratchpads/qwen35/decode/run_screen.py --n 100 --map-key $K"
$P --evals quality_off,longbench2_off --arms qonly:receiver || echo "SCREEN-FAIL qonly"
for e in arc longbench2_off zebralogic math500; do
  $P --evals $e --arms native:source,map:sup1k,native:receiver || echo "SCREEN-FAIL $e"
done
echo SCREEN-ALL-DONE
