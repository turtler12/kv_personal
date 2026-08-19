# Exact reproduction commands

Run on the two-H100 host from `/home/ubuntu/kv_cache`.

```bash
set -euo pipefail
export PYTHONPATH=/home/ubuntu/kv_cache/research/router:/home/ubuntu/kv_cache/research
export HF_HOME=/home/ubuntu/kv-transfer-local/huggingface
export PYTORCH_ALLOC_CONF=expandable_segments:True
PY=/home/ubuntu/kv_cache/research/kv-transfer/.venv/bin/python
CFG=/home/ubuntu/kv_cache/configs/kv-transfer/qwen3-8b-to-32b.yaml
ROOT=/home/ubuntu/kv-runs/qwen3-8b-to-32b-20260819T030800Z
RIDGE="$ROOT/ridge"
MAP="$RIDGE/fit/mapper-k1.safetensors"
```

## Public pipeline gates and ridge fitting

```bash
$PY -m research.real_kv_transfer.cli --config "$CFG" --run-dir "$RIDGE" --json doctor
$PY -m research.real_kv_transfer.cli --config "$CFG" --run-dir "$RIDGE" --json stage0
$PY -m research.real_kv_transfer.cli --config "$CFG" --run-dir "$RIDGE" --json smoke
$PY -m research.real_kv_transfer.cli --config "$CFG" --run-dir "$RIDGE" --json controls
$PY -m research.real_kv_transfer.cli --config "$CFG" --run-dir "$RIDGE" --json capture
$PY -m research.real_kv_transfer.cli --config "$CFG" --run-dir "$RIDGE" --json fit
```

The frozen ridge sweep evaluated `k=1,2,4`. Selection chose `k=1`; `k=4` was retained as an invalid candidate because it produced non-finite selection NLL.

## Ridge + NN validation candidates

Run once with `RANK=4`, then once with `RANK=8`.

```bash
RANK=8
OUT="$ROOT/residual/rank${RANK}"
$PY -m research.real_kv_transfer.residual_rollout \
  --config "$CFG" --mapper "$MAP" --output-dir "$OUT" \
  --base-mode ridge --feature-mode base --residual-kind linear --rank "$RANK" \
  --source-device cuda:0 --target-device cuda:1 --dtype bfloat16 --local-files-only \
  --train-samples 16 --val-samples 8 --final-samples 0 --sample-offset 0 \
  --steps 40 --rollout-steps 16 --lr 0.0003 --kv-warmup-steps 40 \
  --max-seq-len 128 --eval-every 20 --save-every 20 --seed 20260819 --no-resume

$PY -m research.real_kv_transfer.residual_rollout \
  --config "$CFG" --mapper "$MAP" --output-dir "$OUT/scale-sweep" \
  --base-mode ridge --feature-mode base --residual-kind linear --rank "$RANK" \
  --source-device cuda:0 --target-device cuda:1 --dtype bfloat16 --local-files-only \
  --train-samples 16 --val-samples 8 --final-samples 0 --sample-offset 0 \
  --steps 40 --rollout-steps 16 --lr 0.0003 --kv-warmup-steps 40 \
  --max-seq-len 128 --eval-every 20 --save-every 20 --seed 20260819 \
  --eval-only --checkpoint "$OUT/checkpoint.pt" \
  --residual-scales 0 0.25 0.5 0.75 1.0
```

## Frozen held-out quality

```bash
FINAL="$ROOT/quality/final"
mkdir -p "$FINAL"
$PY - <<'PY'
from pathlib import Path
import torch
from research.real_kv_transfer.residual_rollout import checkpoint_with_residual_scale
root = Path('/home/ubuntu/kv-runs/qwen3-8b-to-32b-20260819T030800Z')
checkpoint_with_residual_scale(
    root / 'residual/rank8/checkpoint.pt',
    root / 'quality/final/selected-checkpoint.pt',
    scale=0.75,
    torch=torch,
)
PY

$PY -m research.real_kv_transfer.residual_rollout \
  --config "$CFG" --mapper "$MAP" --output-dir "$FINAL" \
  --base-mode ridge --feature-mode base --residual-kind linear --rank 8 \
  --residual-scale 0.75 --source-device cuda:0 --target-device cuda:1 \
  --dtype bfloat16 --local-files-only --train-samples 16 --val-samples 8 \
  --final-samples 12 --final-chunk-offset 100 --sample-offset 0 \
  --steps 40 --rollout-steps 32 --lr 0.0003 --kv-warmup-steps 40 \
  --max-seq-len 128 --eval-every 20 --save-every 20 --seed 20260819 \
  --no-resume --checkpoint "$FINAL/selected-checkpoint.pt"
```

## Cold split-H100 TTFT and cost

The first command completes 128 through 8K. At 16K, the Ridge + NN arm reaches the target H100 memory ceiling. The second command measures the three arms that fit at 16K.

```bash
$PY -m research.real_kv_transfer.split_gpu_ttft_cost \
  --config "$CFG" --ridge-mapper "$MAP" \
  --ridge-nn-checkpoint "$FINAL/selected-checkpoint.pt" \
  --output "$ROOT/timing/final/ttft-cost.json" \
  --prefix-lengths 128 512 2048 4096 8192 16384 \
  --warmups 10 --repetitions 30 --source-device cuda:0 --target-device cuda:1 \
  --dtype bfloat16 --h100-hourly-price 3.50 --sample-offset 1024

$PY -m research.real_kv_transfer.split_gpu_ttft_cost \
  --config "$CFG" --ridge-mapper "$MAP" \
  --output "$ROOT/timing/16k-no-nn/ttft-cost.json" \
  --prefix-lengths 16384 --warmups 10 --repetitions 30 \
  --source-device cuda:0 --target-device cuda:1 --dtype bfloat16 \
  --h100-hourly-price 3.50 --sample-offset 1024
```

## Regenerate report and verify hashes

```bash
cd /Users/medha/Desktop/yc/kv_cache
research/kv-transfer/.venv/bin/python \
  results/qwen3-8b-to-32b-20260819T030800Z/reproduction/generate_report.py
cd results/qwen3-8b-to-32b-20260819T030800Z
sha256sum -c SHA256SUMS
```
