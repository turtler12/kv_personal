#!/usr/bin/env bash
set -euo pipefail
REPO=/home/ubuntu/kv_cache
ROOT=/home/ubuntu/kv-runs/qwen3-30b-best-nn-ridge-20260816T082810Z
WAIT_ROOT=/home/ubuntu/kv-runs/qwen3-30b-lr-sweep-20260816T082130Z
BASE=/home/ubuntu/kv-runs/qwen3-30b-sibling-20260816T004950Z
SPARSE=/home/ubuntu/kv-runs/qwen3-30b-rank-sweep-20260816T052700Z
MIDDLE=/home/ubuntu/kv-runs/qwen3-30b-rank-sweep-middle-20260816T081740Z
LRROOT=/home/ubuntu/kv-runs/qwen3-30b-lr-sweep-20260816T082130Z
CONFIG="$REPO/configs/kv-transfer/qwen3-30b-a3b-instruct-2507-to-thinking-2507-small.yaml"
MAPPER="$BASE/ridge/fit/mapper-k1.safetensors"
PY="$REPO/research/kv-transfer/.venv/bin/python"
export PYTHONPATH="$REPO/research:${PYTHONPATH:-}"
export HF_HOME=/home/ubuntu/kv-transfer-local/huggingface
export HF_DATASETS_CACHE="$HF_HOME/datasets"
cd "$REPO/research/kv-transfer"
echo "[$(date -u +%FT%TZ)] QUEUED waiting_for=$WAIT_ROOT/COMPLETE" > "$ROOT/campaign.log"
until [ -f "$WAIT_ROOT/COMPLETE" ]; do
  if [ -f "$WAIT_ROOT/pid" ] && ! kill -0 "$(cat "$WAIT_ROOT/pid")" 2>/dev/null; then
    echo "[$(date -u +%FT%TZ)] BLOCKED LR campaign exited without COMPLETE" | tee -a "$ROOT/campaign.log"
    exit 1
  fi
  sleep 60
done
python3 - "$ROOT/selected_nn.json" "$BASE" "$SPARSE" "$MIDDLE" "$LRROOT" <<'PY'
import json, sys
from pathlib import Path
output, base, sparse, middle, lrroot = map(Path, sys.argv[1:])
paths_1e3 = {
    2: sparse/'direct-residual-r2',
    4: middle/'direct-residual-r4',
    8: base/'direct-residual-r8',
    16: middle/'direct-residual-r16',
    32: sparse/'direct-residual-r32',
}
candidates=[]
reference=None
for lr, paths in ((0.001, paths_1e3), (0.0003, {r: lrroot/f'direct-residual-r{r}-lr3e-4' for r in (2,4,8,16,32)})):
    for rank, path in paths.items():
        manifest=json.loads((path/'sample_manifest.json').read_text())
        signature=(manifest['train'],manifest['validation'])
        if reference is None: reference=signature
        assert signature==reference, (rank,lr,'sample manifest mismatch')
        rows=[json.loads(x) for x in (path/'metrics.jsonl').read_text().splitlines() if x]
        vals=[x for x in rows if x['split']=='val']
        assert len(vals)==8, (rank,lr,len(vals))
        best=min(vals,key=lambda x:(float(x['kl32']),int(x['step'])))
        candidates.append({'rank':rank,'lr':lr,'validation_kl32':float(best['kl32']),'step':int(best['step']),'validation_top1':float(best['top1']),'path':str(path)})
candidates.sort(key=lambda x:(x['validation_kl32'],x['rank'],x['lr'],x['step']))
payload={'selection_rule':'lowest frozen four-sample validation KL32; ties by lower rank, lower LR, earlier step','selected':candidates[0],'candidates':candidates}
output.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,sort_keys=True))
PY
RANK="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["rank"])' "$ROOT/selected_nn.json")"
LR="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["lr"])' "$ROOT/selected_nn.json")"
TRAIN="$ROOT/ridge-combo-train"
echo "[$(date -u +%FT%TZ)] START ridge_combo rank=$RANK lr=$LR" | tee -a "$ROOT/campaign.log"
"$PY" -m router.research.real_kv_transfer.residual_rollout \
  --config "$CONFIG" --mapper "$MAPPER" --output-dir "$TRAIN" \
  --base-mode ridge --residual-kind linear --rank "$RANK" \
  --train-samples 32 --val-samples 4 --final-samples 0 \
  --steps 40 --rollout-steps 32 --lr "$LR" --weight-decay 0 \
  --batch-size 1 --max-seq-len 256 --eval-every 5 --save-every 5 \
  --seed 20260816 --source-device cuda:0 --target-device cuda:1 \
  --dtype bfloat16 --local-files-only \
  >> "$ROOT/ridge-combo-train.log" 2>&1
python3 - "$TRAIN/metrics.jsonl" "$ROOT/combo_selection.json" <<'PY'
import json,sys
from pathlib import Path
rows=[json.loads(x) for x in Path(sys.argv[1]).read_text().splitlines() if x]
vals=[x for x in rows if x['split']=='val']
best=min(vals,key=lambda x:(float(x['kl32']),int(x['step'])))
Path(sys.argv[2]).write_text(json.dumps(best,indent=2,sort_keys=True)+'\n')
PY
STEP="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["step"])' "$ROOT/combo_selection.json")"
FINAL="$ROOT/final-ridge-combo"
mkdir -p "$FINAL"
cp "$TRAIN/checkpoint-step-$(printf '%05d' "$STEP").pt" "$FINAL/checkpoint.pt"
echo "[$(date -u +%FT%TZ)] START final_eval rank=$RANK lr=$LR selected_step=$STEP" | tee -a "$ROOT/campaign.log"
"$PY" -m router.research.real_kv_transfer.residual_rollout \
  --config "$CONFIG" --mapper "$MAPPER" --output-dir "$FINAL" \
  --base-mode ridge --residual-kind linear --rank "$RANK" \
  --train-samples 32 --val-samples 4 --final-samples 28 --final-chunk-offset 0 \
  --steps "$STEP" --rollout-steps 32 --lr "$LR" --weight-decay 0 \
  --batch-size 1 --max-seq-len 256 --eval-every 5 --save-every 5 \
  --seed 20260816 --source-device cuda:0 --target-device cuda:1 \
  --dtype bfloat16 --local-files-only \
  >> "$ROOT/final-ridge-combo.log" 2>&1
printf 'completed_at_utc=%s\n' "$(date -u +%FT%TZ)" > "$ROOT/metadata.txt"
touch "$ROOT/COMPLETE"
echo "[$(date -u +%FT%TZ)] CAMPAIGN COMPLETE" | tee -a "$ROOT/campaign.log"
