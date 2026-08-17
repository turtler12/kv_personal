#!/usr/bin/env bash
set -euo pipefail

REPO=/home/ubuntu/kv_cache
ROOT=/home/ubuntu/kv-runs/qwen3-30b-ridge-nn-improved-20260816T190100Z
BASE=/home/ubuntu/kv-runs/qwen3-30b-sibling-20260816T004950Z
MIDDLE=/home/ubuntu/kv-runs/qwen3-30b-rank-sweep-middle-20260816T081740Z
CONFIG="$REPO/configs/kv-transfer/qwen3-30b-a3b-instruct-2507-to-thinking-2507-small.yaml"
MAPPER="$BASE/ridge/fit/mapper-k1.safetensors"
PY="$REPO/research/kv-transfer/.venv/bin/python"
export PYTHONPATH="$REPO/research:${PYTHONPATH:-}"
export HF_HOME=/home/ubuntu/kv-transfer-local/huggingface
export HF_DATASETS_CACHE="$HF_HOME/datasets"
cd "$REPO/research/kv-transfer"
mkdir -p "$ROOT"

complete_json() {
  local path="$1"
  [ -f "$path" ] && python3 - "$path" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get("status") == "complete" else 1)
PY
}

log() {
  printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$ROOT/campaign.log"
}

if [ ! -f "$ROOT/metadata.txt" ]; then
  {
    printf 'started_at_utc=%s\n' "$(date -u +%FT%TZ)"
    printf 'local_code_commit=%s\n' '726b565'
    printf 'remote_repo_commit=%s\n' "$(git -C "$REPO" rev-parse HEAD)"
    printf 'config_sha256=%s\n' "$(sha256sum "$CONFIG" | awk '{print $1}')"
    printf 'mapper_sha256=%s\n' "$(sha256sum "$MAPPER" | awk '{print $1}')"
    printf 'protocol=train128,val32,final28,seq256,rollout32,seed20260816\n'
    printf 'grid=ranks8,12,16 x lr3e-5,1e-4,3e-4 plus rank12-lr1e-4-no-kv\n'
    printf 'optimizer=AdamW,batch4,grad_clip1,warmup12,cosine,min_lr=0.1*lr,steps120\n'
    printf 'selection=lowest frozen validation KL32; paired delta versus static ridge reported\n'
  } > "$ROOT/metadata.txt"
fi

run_scale_eval() {
  local name="$1" rank="$2" step="$3" checkpoint="$4"
  local out="$ROOT/scale-evals/$name"
  if complete_json "$out/progress.json"; then
    log "SKIP scale_eval=$name already complete"
    return
  fi
  mkdir -p "$out"
  printf '{"checkpoint":"%s","rank":%s,"step":%s}\n' "$checkpoint" "$rank" "$step" > "$out/candidate_source.json"
  log "START scale_eval=$name rank=$rank step=$step"
  "$PY" -m router.research.real_kv_transfer.residual_rollout \
    --config "$CONFIG" --mapper "$MAPPER" --output-dir "$out" \
    --base-mode ridge --residual-kind linear --rank "$rank" \
    --train-samples 128 --val-samples 32 --final-samples 0 \
    --steps "$step" --rollout-steps 32 --lr 1e-4 --batch-size 1 \
    --max-seq-len 256 --eval-every 40 --save-every 20 \
    --seed 20260816 --source-device cuda:0 --target-device cuda:1 \
    --dtype bfloat16 --local-files-only --eval-only --checkpoint "$checkpoint" \
    --residual-scales 0 0.0625 0.125 0.25 0.5 0.75 1 \
    >> "$out/console.log" 2>&1
  log "DONE scale_eval=$name"
}

run_train() {
  local rank="$1" lr="$2" label="$3" kv_warmup="$4"
  local min_lr
  min_lr="$(python3 -c 'import sys; print(float(sys.argv[1])/10)' "$lr")"
  local out="$ROOT/grid/$label"
  if complete_json "$out/progress.json"; then
    log "SKIP train=$label already complete"
    return
  fi
  mkdir -p "$out"
  log "START train=$label rank=$rank lr=$lr kv_warmup=$kv_warmup"
  "$PY" -m router.research.real_kv_transfer.residual_rollout \
    --config "$CONFIG" --mapper "$MAPPER" --output-dir "$out" \
    --base-mode ridge --residual-kind linear --rank "$rank" \
    --train-samples 128 --val-samples 32 --final-samples 0 \
    --steps 120 --rollout-steps 32 --lr "$lr" --lr-schedule cosine \
    --min-lr "$min_lr" --warmup-steps 12 --kv-warmup-steps "$kv_warmup" \
    --weight-decay 0 --batch-size 4 --residual-scale 1 \
    --max-seq-len 256 --eval-every 40 --save-every 20 \
    --seed 20260816 --source-device cuda:0 --target-device cuda:1 \
    --dtype bfloat16 --local-files-only \
    >> "$out/console.log" 2>&1
  log "DONE train=$label"
}

# Re-evaluate the strongest retained ridge-residual checkpoints on the new 32-sample
# frozen validation split. This separates the value of shrinkage from retraining.
run_scale_eval legacy-r8 8 70 "$BASE/ridge-residual-r8/checkpoint-step-00070.pt"
run_scale_eval legacy-r4 4 40 "$MIDDLE/ridge-residual-r4/checkpoint-step-00040.pt"
run_scale_eval legacy-r16 16 40 "$MIDDLE/ridge-residual-r16/checkpoint-step-00040.pt"

# Ridge-specific stabilized grid. The extra no-KV arm isolates the warm-start effect.
for rank in 8 12 16; do
  run_train "$rank" 3e-5 "r${rank}-lr3e-5" 12
  run_train "$rank" 1e-4 "r${rank}-lr1e-4" 12
  run_train "$rank" 3e-4 "r${rank}-lr3e-4" 12
done
run_train 12 1e-4 r12-lr1e-4-no-kv 0

python3 - "$ROOT" <<'PY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1])
candidates=[]
for run in sorted((root/'grid').iterdir()):
    if not run.is_dir():
        continue
    rows=[json.loads(x) for x in (run/'metrics.jsonl').read_text().splitlines() if x]
    vals=[row for row in rows if row.get('split')=='val']
    if not vals:
        raise RuntimeError(f'no validation rows: {run}')
    best=min(vals,key=lambda row:(float(row['kl32']),int(row['step'])))
    progress=json.loads((run/'progress.json').read_text())
    config=progress['summary']
    rank=int(config['rank'])
    candidate={
        'name':run.name,'rank':rank,'best_step':int(best['step']),
        'validation_kl32':float(best['kl32']),
        'checkpoint':str(run/f"checkpoint-step-{int(best['step']):05d}.pt"),
        'run_dir':str(run),
    }
    candidates.append(candidate)
candidates.sort(key=lambda row:(row['validation_kl32'],row['rank'],row['best_step']))
payload={'selection_rule':'lowest frozen 32-sample validation KL32; ties by rank then step','candidates':candidates,'top3':candidates[:3]}
(root/'grid_selection.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload['top3'],indent=2))
PY

# Scale-sweep the raw best checkpoints from the three strongest new trajectories.
python3 - "$ROOT/grid_selection.json" > "$ROOT/top3.tsv" <<'PY'
import json,sys
for row in json.load(open(sys.argv[1]))['top3']:
    print(row['name'],row['rank'],row['best_step'],row['checkpoint'],sep='\t')
PY
while IFS=$'\t' read -r name rank step checkpoint; do
  run_scale_eval "new-$name-raw" "$rank" "$step" "$checkpoint"
done < "$ROOT/top3.tsv"

# Pick the best raw/legacy trajectory using validation only, average three adjacent
# checkpoints from that trajectory, and evaluate the averaged model on the same split.
python3 - "$ROOT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
rows=[]
for out in sorted((root/'scale-evals').iterdir()):
    if not (out/'selection_summary.json').is_file() or out.name.endswith('-avg'):
        continue
    summary=json.loads((out/'selection_summary.json').read_text())
    source=json.loads((out/'candidate_source.json').read_text())
    rows.append({'name':out.name,'output_dir':str(out),**source,**summary})
rows.sort(key=lambda row:(row['validation_kl32'],row['rank'],row['residual_scale']))
selected=rows[0]
Path(root/'preaverage_selection.json').write_text(json.dumps({'candidates':rows,'selected':selected},indent=2,sort_keys=True)+'\n')
print(selected['name'],selected['rank'],selected['step'],selected['checkpoint'],sep='\t')
PY
python3 - "$ROOT/preaverage_selection.json" > "$ROOT/preaverage_selection.tsv" <<'PY'
import json,sys
s=json.load(open(sys.argv[1]))['selected']
print(s['name'],s['rank'],s['step'],s['checkpoint'],sep='\t')
PY
IFS=$'\t' read -r AVG_NAME AVG_RANK AVG_STEP AVG_SOURCE < "$ROOT/preaverage_selection.tsv"

AVG_DIR="$ROOT/averaged/$AVG_NAME"
mkdir -p "$AVG_DIR"
python3 - "$AVG_SOURCE" "$AVG_DIR/checkpoint.pt" "$AVG_STEP" <<'PY'
import sys
from pathlib import Path
import torch
from router.research.real_kv_transfer.residual_rollout import average_checkpoints
source=Path(sys.argv[1]); output=Path(sys.argv[2]); step=int(sys.argv[3])
run=source.parent
spacing=20 if 'grid' in source.parts else 5
if step <= spacing:
    steps=[step,step+spacing,step+2*spacing]
elif (run/f'checkpoint-step-{step+spacing:05d}.pt').is_file():
    steps=[step-spacing,step,step+spacing]
else:
    steps=[step-2*spacing,step-spacing,step]
paths=[run/f'checkpoint-step-{s:05d}.pt' for s in steps]
if not all(path.is_file() for path in paths):
    raise FileNotFoundError(paths)
metadata=average_checkpoints(paths,output,torch=torch)
(output.parent/'average_metadata.json').write_text(__import__('json').dumps(metadata,indent=2,sort_keys=True)+'\n')
print(metadata)
PY
run_scale_eval "$AVG_NAME-avg" "$AVG_RANK" "$AVG_STEP" "$AVG_DIR/checkpoint.pt"

# Final validation-only selection across every evaluated raw and averaged checkpoint.
python3 - "$ROOT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for out in sorted((root/'scale-evals').iterdir()):
    if not (out/'selection_summary.json').is_file(): continue
    s=json.loads((out/'selection_summary.json').read_text())
    src=json.loads((out/'candidate_source.json').read_text())
    upper=float(s['validation_delta_kl32'])+1.96*float(s['validation_delta_kl32_se'])
    rows.append({'name':out.name,'output_dir':str(out),'paired_ci95_upper':upper,**src,**s})
rows.sort(key=lambda row:(row['validation_kl32'],row['rank'],row['residual_scale']))
selected=rows[0]
payload={'selection_rule':'lowest frozen 32-sample validation KL32; no final-set access','candidates':rows,'selected':selected,'selected_passes_paired_95_gate':selected['paired_ci95_upper']<0}
(root/'selection.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(selected,indent=2,sort_keys=True))
PY

SELECTED_CKPT="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["checkpoint"])' "$ROOT/selection.json")"
SELECTED_RANK="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["rank"])' "$ROOT/selection.json")"
SELECTED_STEP="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["step"])' "$ROOT/selection.json")"
SELECTED_SCALE="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["residual_scale"])' "$ROOT/selection.json")"
mkdir -p "$ROOT/best-model"
python3 - "$SELECTED_CKPT" "$ROOT/best-model/checkpoint.pt" "$SELECTED_SCALE" <<'PY'
import json,sys
from pathlib import Path
import torch
from router.research.real_kv_transfer.residual_rollout import checkpoint_with_residual_scale
metadata=checkpoint_with_residual_scale(Path(sys.argv[1]),Path(sys.argv[2]),scale=float(sys.argv[3]),torch=torch)
Path(sys.argv[2]).with_name('checkpoint_metadata.json').write_text(json.dumps(metadata,indent=2,sort_keys=True)+'\n')
PY

run_final() {
  local name="$1" offset="$2"
  local out="$ROOT/$name"
  if complete_json "$out/progress.json"; then
    log "SKIP final=$name already complete"
    return
  fi
  mkdir -p "$out"
  cp "$ROOT/best-model/checkpoint.pt" "$out/checkpoint.pt"
  log "START final=$name offset=$offset rank=$SELECTED_RANK step=$SELECTED_STEP scale=$SELECTED_SCALE"
  "$PY" -m router.research.real_kv_transfer.residual_rollout \
    --config "$CONFIG" --mapper "$MAPPER" --output-dir "$out" \
    --base-mode ridge --residual-kind linear --rank "$SELECTED_RANK" \
    --train-samples 128 --val-samples 32 --final-samples 28 --final-chunk-offset "$offset" \
    --steps "$SELECTED_STEP" --rollout-steps 32 --lr 1e-4 --batch-size 1 \
    --residual-scale "$SELECTED_SCALE" --max-seq-len 256 --eval-every 40 --save-every 20 \
    --seed 20260816 --source-device cuda:0 --target-device cuda:1 \
    --dtype bfloat16 --local-files-only --resume \
    >> "$out/console.log" 2>&1
  log "DONE final=$name"
}
run_final final-comparable-offset0 0
run_final final-replication-offset28 28

printf 'completed_at_utc=%s\n' "$(date -u +%FT%TZ)" >> "$ROOT/metadata.txt"
touch "$ROOT/COMPLETE"
log "CAMPAIGN COMPLETE"
