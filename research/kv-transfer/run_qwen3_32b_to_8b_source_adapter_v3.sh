#!/usr/bin/env bash
set -Eeuo pipefail

# Durable, explicit-stage orchestration for the frozen source-adapter v3 campaign.
# No GPU command is run unless a GPU stage is named and --execute is supplied.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PROTOCOL="${V3_PROTOCOL:-${REPO_ROOT}/configs/kv-transfer/qwen3-32b-to-8b-source-adapter-v3-protocol.json}"
WINDOWS="${V3_WINDOWS:-${REPO_ROOT}/configs/kv-transfer/qwen3-32b-to-8b-source-adapter-v3-windows.json}"
CONFIG="${V3_CONFIG:-${REPO_ROOT}/configs/kv-transfer/qwen3-32b-to-8b-source-adapter-v3.yaml}"
VALIDATOR="${REPO_ROOT}/research/kv-transfer/validate_source_adapter_v3.py"
UV_PROJECT="${REPO_ROOT}/research/kv-transfer"
MAPPER="${V3_MAPPER:-${REPO_ROOT}/artifacts/qwen3-32b-to-8b-20260825T212500Z-amended002/fit/mapper-k2.safetensors}"
EXPECTED_MAPPER_SHA="be9a8e38244f046b334197351dbde0efe58d6baa27cfd13b2e6a9efca7564dca"
RESULT_ROOT="${V3_RESULT_ROOT:-${REPO_ROOT}/results/kv-transfer/qwen3-32b-to-8b-source-adapter-v3-20260826}"
MAX_WALL_SECONDS="${V3_MAX_WALL_SECONDS:-86400}"
LEDGER="${RESULT_ROOT}/stage-ledger.jsonl"
LOCK_DIR="${RESULT_ROOT}/.gpu-pair.lock"
EXECUTE=0
RESUME=0

usage() {
  cat <<'EOF'
Usage:
  run_qwen3_32b_to_8b_source_adapter_v3.sh static
  run_qwen3_32b_to_8b_source_adapter_v3.sh preflight
  run_qwen3_32b_to_8b_source_adapter_v3.sh freeze
  run_qwen3_32b_to_8b_source_adapter_v3.sh plan ROUND
  run_qwen3_32b_to_8b_source_adapter_v3.sh run-round ROUND --execute [--resume]
  run_qwen3_32b_to_8b_source_adapter_v3.sh evaluate-round ROUND --execute
  run_qwen3_32b_to_8b_source_adapter_v3.sh select-round ROUND
  run_qwen3_32b_to_8b_source_adapter_v3.sh kill4k --execute
  run_qwen3_32b_to_8b_source_adapter_v3.sh final --execute
  run_qwen3_32b_to_8b_source_adapter_v3.sh status

Rounds: architecture, rank, anchor, warmup, scale.

GPU stages require --execute. There is deliberately no implicit "all" command.
Required before architecture training:
  V3_PRIOR_MANIFESTS=/path/a.json:/path/b.json:...
Required only before selection-proxy access:
  V3_CURRENT_RESIDUAL, V3_CURRENT_RESIDUAL_SHA256
Round evaluation callback:
  V3_ROUND_METRICS_CMD (writes $V3_METRICS_OUTPUT)
Final callbacks:
  V3_KILL4K_CMD, V3_FINAL_RULER_CMD, V3_FINAL_LONGBENCH_CMD,
  V3_LEGAL_QA_CMD, V3_FINAL_STABILITY_CMD, V3_CORRUPTION_CMD
EOF
}

utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }
sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | awk '{print $1}'
  else shasum -a 256 "$1" | awk '{print $1}'
  fi
}

progress() {
  local event="$1" stage="${2:-}" detail="${3:-}"
  printf 'JCODE_PROGRESS {"event":"%s","stage":"%s","detail":"%s","utc":"%s"}\n' \
    "$event" "$stage" "$detail" "$(utc)"
}

ledger() {
  local event="$1" stage="${2:-}" detail="${3:-}"
  mkdir -p "$RESULT_ROOT"
  EVENT="$event" STAGE="$stage" DETAIL="$detail" python3 - "$LEDGER" <<'PY'
import json, os, pathlib, sys, time
path = pathlib.Path(sys.argv[1])
row = {
    "event": os.environ["EVENT"],
    "stage": os.environ["STAGE"],
    "detail": os.environ["DETAIL"],
    "epoch_seconds": int(time.time()),
}
with path.open("a", encoding="utf-8") as handle:
    handle.write(json.dumps(row, sort_keys=True) + "\n")
    handle.flush()
    os.fsync(handle.fileno())
PY
}

fail() {
  local stage="${1:-campaign}" detail="${2:-unspecified}"
  progress failed "$stage" "$detail"
  ledger failed "$stage" "$detail"
  exit 1
}

require_file() { [[ -f "$1" ]] || fail preflight "missing_file:$1"; }
require_callback() {
  local variable="$1"
  [[ -n "${!variable:-}" ]] || fail callback "missing_environment_command:$variable"
}

require_execute() {
  [[ "$EXECUTE" -eq 1 ]] || fail safety "GPU stage requires explicit --execute"
}

acquire_lock() {
  mkdir -p "$RESULT_ROOT"
  if ! mkdir "$LOCK_DIR" 2>/dev/null; then
    fail lock "GPU pair is already locked at $LOCK_DIR"
  fi
  printf '%s\n' "$$" >"$LOCK_DIR/pid"
  trap 'rm -rf "$LOCK_DIR"' EXIT INT TERM
}

check_budget() {
  local start_file="$RESULT_ROOT/campaign-start-epoch.txt" now start elapsed
  now="$(date +%s)"
  if [[ ! -f "$start_file" ]]; then
    printf '%s\n' "$now" >"$start_file"
  fi
  start="$(cat "$start_file")"
  elapsed="$((now - start))"
  if (( elapsed >= MAX_WALL_SECONDS )); then
    touch "$RESULT_ROOT/STOP-BUDGET"
    fail budget "wall_seconds=$elapsed cap=$MAX_WALL_SECONDS"
  fi
}

static_validate() {
  require_file "$PROTOCOL"
  require_file "$WINDOWS"
  require_file "$CONFIG"
  require_file "$VALIDATOR"
  python3 "$VALIDATOR" --protocol "$PROTOCOL" --windows "$WINDOWS" static
}

strict_preflight() {
  static_validate >/dev/null
  command -v uv >/dev/null 2>&1 || fail preflight missing_uv
  command -v nvidia-smi >/dev/null 2>&1 || fail preflight missing_nvidia_smi
  require_file "$UV_PROJECT/uv.lock"
  require_file "$MAPPER"
  [[ "$(sha256_file "$MAPPER")" == "$EXPECTED_MAPPER_SHA" ]] || fail preflight mapper_sha256_mismatch

  local path
  [[ -n "${V3_PRIOR_MANIFESTS:-}" ]] || fail preflight V3_PRIOR_MANIFESTS_missing
  IFS=':' read -r -a prior_paths <<<"$V3_PRIOR_MANIFESTS"
  (( ${#prior_paths[@]} >= 1 )) || fail preflight no_prior_manifests
  for path in "${prior_paths[@]}"; do require_file "$path"; done

  mapfile -t gpu_names < <(nvidia-smi --query-gpu=name --format=csv,noheader)
  (( ${#gpu_names[@]} == 2 )) || fail preflight "expected_exactly_2_visible_gpus:found_${#gpu_names[@]}"
  [[ "${gpu_names[0]}" == *H100* && "${gpu_names[1]}" == *H100* ]] || fail preflight visible_gpus_are_not_both_H100

  # The conditional direct architecture is legal only when the public runner
  # exposes the direct/base path and the pinned source can supply every target
  # layer at identical KV width. Record the decision instead of substituting an arm.
  local capability_rc=0
  python3 - "$PROTOCOL" "$REPO_ROOT/research/router/research/real_kv_transfer/residual_rollout.py" "$RESULT_ROOT/capability.json" <<'PY' || capability_rc=$?
import json, pathlib, sys
protocol=json.load(open(sys.argv[1], encoding="utf-8"))
source=protocol["models"]["source_prefill_and_native32"]
target=protocol["models"]["target_decode_and_native8"]
code=pathlib.Path(sys.argv[2]).read_text(encoding="utf-8")
checks={
    "cli_direct_base_path": 'if base_mode == "direct"' in code,
    "source_layers_cover_target": source["layers"] >= target["layers"],
    "kv_heads_match": source["kv_heads"] == target["kv_heads"],
    "head_dim_matches": source["head_dim"] == target["head_dim"],
}
payload={"direct_source_conditioned_mapping_supported": all(checks.values()), "checks": checks}
path=pathlib.Path(sys.argv[3]); path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(payload, indent=2, sort_keys=True)+"\n", encoding="utf-8")
raise SystemExit(0 if payload["direct_source_conditioned_mapping_supported"] else 3)
PY
  case "$capability_rc" in
    0) ;;
    3) fail preflight direct_source_conditioned_mapping_unsupported ;;
    *) fail preflight direct_capability_probe_failed ;;
  esac

  mkdir -p "$RESULT_ROOT/repro"
  cp "$PROTOCOL" "$RESULT_ROOT/repro/protocol.json"
  cp "$WINDOWS" "$RESULT_ROOT/repro/windows.json"
  cp "$CONFIG" "$RESULT_ROOT/repro/config.yaml"
  cp "$VALIDATOR" "$RESULT_ROOT/repro/validate_source_adapter_v3.py"
  cp "${BASH_SOURCE[0]}" "$RESULT_ROOT/repro/run_campaign.sh"
  if [[ -n "${V3_CODE_COMMIT:-}" ]]; then
    printf '%s\n' "$V3_CODE_COMMIT" >"$RESULT_ROOT/repro/code-commit.txt"
  elif command -v git >/dev/null 2>&1 && git -C "$REPO_ROOT" rev-parse HEAD >/dev/null 2>&1; then
    git -C "$REPO_ROOT" rev-parse HEAD >"$RESULT_ROOT/repro/code-commit.txt"
  elif [[ "${V3_CODE_SNAPSHOT_SHA256:-}" =~ ^[0-9a-f]{64}$ ]]; then
    printf 'snapshot-sha256:%s\n' "$V3_CODE_SNAPSHOT_SHA256" >"$RESULT_ROOT/repro/code-commit.txt"
  else
    fail preflight "no git metadata; set V3_CODE_COMMIT or V3_CODE_SNAPSHOT_SHA256"
  fi
  {
    for path in "$PROTOCOL" "$WINDOWS" "$CONFIG" "$VALIDATOR" "${BASH_SOURCE[0]}" "$MAPPER"; do
      printf '%s  %s\n' "$(sha256_file "$path")" "$path"
    done
    IFS=':' read -r -a prior_paths <<<"$V3_PRIOR_MANIFESTS"
    for path in "${prior_paths[@]}"; do printf '%s  %s\n' "$(sha256_file "$path")" "$path"; done
  } >"$RESULT_ROOT/repro/frozen-inputs.sha256.tmp"
  if [[ -f "$RESULT_ROOT/repro/frozen-inputs.sha256" ]]; then
    cmp -s "$RESULT_ROOT/repro/frozen-inputs.sha256" "$RESULT_ROOT/repro/frozen-inputs.sha256.tmp" \
      || fail preflight frozen_inputs_changed
    rm "$RESULT_ROOT/repro/frozen-inputs.sha256.tmp"
  else
    mv "$RESULT_ROOT/repro/frozen-inputs.sha256.tmp" "$RESULT_ROOT/repro/frozen-inputs.sha256"
  fi
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader \
    >"$RESULT_ROOT/repro/gpu-inventory.csv"
  progress preflight_completed preflight frozen_inputs_and_two_h100s_verified
}

freeze_current_residual() {
  [[ -n "${V3_CURRENT_RESIDUAL:-}" ]] || fail preflight V3_CURRENT_RESIDUAL_missing
  [[ -n "${V3_CURRENT_RESIDUAL_SHA256:-}" ]] || fail preflight V3_CURRENT_RESIDUAL_SHA256_missing
  require_file "$V3_CURRENT_RESIDUAL"
  [[ "$V3_CURRENT_RESIDUAL_SHA256" =~ ^[0-9a-f]{64}$ ]] || fail preflight current_residual_sha256_invalid
  [[ "$(sha256_file "$V3_CURRENT_RESIDUAL")" == "$V3_CURRENT_RESIDUAL_SHA256" ]] || fail preflight current_residual_sha256_mismatch
  local record="$RESULT_ROOT/repro/current-residual.sha256" candidate="$RESULT_ROOT/repro/current-residual.sha256.tmp"
  printf '%s  %s\n' "$V3_CURRENT_RESIDUAL_SHA256" "$V3_CURRENT_RESIDUAL" >"$candidate"
  if [[ -f "$record" ]]; then
    cmp -s "$record" "$candidate" || fail preflight current_residual_changed_after_freeze
    rm "$candidate"
  else
    mv "$candidate" "$record"
  fi
}

freeze_first_round() {
  strict_preflight
  make_plan architecture >/dev/null
  touch "$RESULT_ROOT/FROZEN.tmp"
  mv "$RESULT_ROOT/FROZEN.tmp" "$RESULT_ROOT/FROZEN"
  ledger campaign_frozen architecture core_inputs_and_plan_frozen
  progress campaign_frozen architecture core_inputs_and_plan_frozen
}

parent_round() {
  case "$1" in
    rank) echo architecture ;;
    anchor) echo rank ;;
    warmup) echo anchor ;;
    scale) echo warmup ;;
    *) return 1 ;;
  esac
}

make_plan() {
  local round="$1" parent="" args=()
  local round_root="$RESULT_ROOT/rounds/$round"
  mkdir -p "$round_root"
  if [[ "$round" != architecture ]]; then
    parent="$(parent_round "$round")" || fail plan "unknown_round:$round"
    require_file "$RESULT_ROOT/rounds/$parent/promotion.json"
    args+=(--parents "$RESULT_ROOT/rounds/$parent/promotion.json")
  fi
  python3 "$VALIDATOR" --protocol "$PROTOCOL" --windows "$WINDOWS" plan \
    --round "$round" ${args[@]+"${args[@]}"} --output "$round_root/plan.json" >/dev/null
  cat "$round_root/plan.json"
}

plan_tsv() {
  python3 - "$1" <<'PY'
import json, sys
plan=json.load(open(sys.argv[1], encoding="utf-8"))
for arm in plan["arms"]:
    c=arm["configuration"]
    values=[
        arm["candidate_id"], arm.get("parent_id") or "__none__", c["base_mode"], c["feature_mode"],
        c["residual_kind"], c["rank"], c["key_rank"], c["value_rank"],
        c["residual_scale"], c["native_anchor_weight"],
        c["kv_warmup_steps"], int(arm.get("evaluation_only", False)), int(arm.get("conditional", False)),
    ]
    print("\t".join(map(str, values)))
PY
}

window_tsv() {
  python3 - "$WINDOWS" "$1" <<'PY'
import json, sys
payload=json.load(open(sys.argv[1], encoding="utf-8"))
window=next(x for x in payload["windows"] if x["id"] == sys.argv[2])
print("\t".join(map(str, [window["sample_offset"], window["train_samples"], window["validation_samples"], window["max_sequence_tokens"]])))
PY
}

round_metadata() {
  python3 - "$PROTOCOL" "$1" <<'PY'
import json, sys
p=json.load(open(sys.argv[1], encoding="utf-8"))
r=next(x for x in p["successive_halving"] if x["id"] == sys.argv[2])
print(f'{r.get("steps", 0)}\t{r["window"]}')
PY
}

verify_generated_manifest() {
  local window="$1" generated="$2"
  local frozen="$RESULT_ROOT/frozen-manifests/$window.json"
  local args=() path
  IFS=':' read -r -a prior_paths <<<"$V3_PRIOR_MANIFESTS"
  for path in "${prior_paths[@]}"; do args+=(--prior "$path"); done
  if [[ -f "$frozen" ]]; then args+=(--frozen "$frozen"); fi
  python3 "$VALIDATOR" --protocol "$PROTOCOL" --windows "$WINDOWS" verify-manifest \
    --window "$window" --generated "$generated" ${args[@]+"${args[@]}"} >/dev/null
  if [[ ! -f "$frozen" ]]; then
    mkdir -p "$(dirname "$frozen")"
    cp "$generated" "$frozen.tmp"
    mv "$frozen.tmp" "$frozen"
  fi
}

write_arm_config() {
  local path="$1" id="$2" parent="$3" base="$4" feature="$5" kind="$6" rank="$7" key_rank="$8" value_rank="$9" scale="${10}" anchor="${11}" warmup="${12}"
  python3 - "$path" "$id" "$parent" "$base" "$feature" "$kind" "$rank" "$key_rank" "$value_rank" "$scale" "$anchor" "$warmup" <<'PY'
import json, pathlib, sys
path=pathlib.Path(sys.argv[1])
payload={"candidate_id":sys.argv[2], "parent_id":sys.argv[3] or None, "configuration":{
    "base_mode":sys.argv[4], "feature_mode":sys.argv[5], "residual_kind":sys.argv[6],
    "rank":int(sys.argv[7]), "key_rank":int(sys.argv[8]), "value_rank":int(sys.argv[9]),
    "residual_scale":float(sys.argv[10]), "native_anchor_weight":float(sys.argv[11]),
    "kv_warmup_steps":int(sys.argv[12])}}
path.write_text(json.dumps(payload, indent=2, sort_keys=True)+"\n", encoding="utf-8")
PY
}

find_parent_checkpoint() {
  local round="$1" parent="$2" previous
  previous="$(parent_round "$round")"
  local path="$RESULT_ROOT/rounds/$previous/arms/$parent/checkpoint.pt"
  require_file "$path"
  printf '%s\n' "$path"
}

run_training_round() {
  local round="$1" steps window
  local round_root="$RESULT_ROOT/rounds/$round"
  read -r steps window < <(round_metadata "$round")
  local offset train_count val_count max_seq
  IFS=$'\t' read -r offset train_count val_count max_seq < <(window_tsv "$window")
  make_plan "$round" >/dev/null

  while IFS=$'\t' read -r id parent base feature kind rank key_rank value_rank scale anchor kv_warmup eval_only conditional; do
    [[ "$parent" == "__none__" ]] && parent=""
    check_budget
    local arm_dir="$round_root/arms/$id"
    if [[ -f "$arm_dir/.complete" ]]; then
      progress skipped "$round/$id" already_complete
      continue
    fi
    if [[ -d "$arm_dir" && "$RESUME" -ne 1 ]]; then
      fail "$round/$id" "partial arm exists; inspect it, then pass --resume"
    fi
    mkdir -p "$arm_dir"
    write_arm_config "$arm_dir/arm-config.json" "$id" "$parent" "$base" "$feature" "$kind" "$rank" "$key_rank" "$value_rank" "$scale" "$anchor" "$kv_warmup"
    progress training_started "$round/$id" "base=$base feature=$feature kind=$kind key_rank=$key_rank value_rank=$value_rank alpha=$scale anchor=$anchor kv_warmup=$kv_warmup"
    ledger training_started "$round/$id" "window=$window"

    local resume_args=()
    [[ "$RESUME" -eq 1 ]] || resume_args+=(--no-resume)
    (
      cd "$REPO_ROOT"
      PYTHONPATH="$REPO_ROOT/research${PYTHONPATH:+:$PYTHONPATH}" \
      uv run --project "$UV_PROJECT" --locked python \
        -m router.research.real_kv_transfer.residual_rollout \
        --config "$CONFIG" --mapper "$MAPPER" --output-dir "$arm_dir" \
        --base-mode "$base" --feature-mode "$feature" --residual-kind "$kind" \
        --rank "$rank" --key-rank "$key_rank" --value-rank "$value_rank" \
        --residual-scale "$scale" --objective source_32b_teacher_kl \
        --native-8b-anchor-weight "$anchor" --kv-warmup-steps "$kv_warmup" \
        --sample-offset "$offset" --train-samples "$train_count" --val-samples "$val_count" \
        --final-samples 0 --max-seq-len "$max_seq" --steps "$steps" --rollout-steps 32 \
        --batch-size 1 --lr 3e-4 --lr-schedule cosine --min-lr 3e-5 --warmup-steps 12 \
        --weight-decay 0 --eval-every 12 --save-every 12 --seed 20260826 \
        --source-device cuda:0 --target-device cuda:1 --local-files-only \
        ${resume_args[@]+"${resume_args[@]}"} 2>&1 | tee -a "$arm_dir/train.log"
    )
    require_file "$arm_dir/checkpoint.pt"
    require_file "$arm_dir/sample_manifest.json"
    verify_generated_manifest "$window" "$arm_dir/sample_manifest.json"
    touch "$arm_dir/.complete.tmp"
    mv "$arm_dir/.complete.tmp" "$arm_dir/.complete"
    ledger training_completed "$round/$id" checkpoint_and_manifest_verified
    progress training_completed "$round/$id" checkpoint_and_manifest_verified
  done < <(plan_tsv "$round_root/plan.json")
  touch "$round_root/.trained.tmp" && mv "$round_root/.trained.tmp" "$round_root/.trained"
}

run_scale_round() {
  local round_root="$RESULT_ROOT/rounds/scale"
  make_plan scale >/dev/null
  while IFS=$'\t' read -r id parent base feature kind rank key_rank value_rank scale anchor kv_warmup eval_only conditional; do
    [[ "$parent" == "__none__" ]] && parent=""
    local arm_dir="$round_root/arms/$id" checkpoint
    checkpoint="$(find_parent_checkpoint scale "$parent")"
    mkdir -p "$arm_dir"
    write_arm_config "$arm_dir/arm-config.json" "$id" "$parent" "$base" "$feature" "$kind" "$rank" "$key_rank" "$value_rank" "$scale" "$anchor" "$kv_warmup"
    printf '%s\n' "$checkpoint" >"$arm_dir/checkpoint-path.txt"
    printf '%s\n' "$(sha256_file "$checkpoint")" >"$arm_dir/checkpoint.sha256"
    touch "$arm_dir/.complete"
  done < <(plan_tsv "$round_root/plan.json")
  touch "$round_root/.trained"
  progress scale_plan_materialized scale evaluation_only_no_retraining
}

run_callback() {
  local variable="$1" stage="$2"
  require_callback "$variable"
  progress callback_started "$stage" "$variable"
  ledger callback_started "$stage" "$variable"
  bash -lc "${!variable}"
  ledger callback_completed "$stage" "$variable"
  progress callback_completed "$stage" "$variable"
}

evaluate_round() {
  local round="$1"
  local round_root="$RESULT_ROOT/rounds/$round"
  require_file "$round_root/plan.json"
  require_file "$round_root/.trained"
  require_callback V3_ROUND_METRICS_CMD
  freeze_current_residual
  export V3_CAMPAIGN_ROOT="$RESULT_ROOT"
  export V3_ROUND="$round"
  export V3_PLAN="$round_root/plan.json"
  export V3_ROUND_ROOT="$round_root"
  export V3_METRICS_OUTPUT="$round_root/metrics.json"
  export V3_CURRENT_RESIDUAL V3_CURRENT_RESIDUAL_SHA256
  run_callback V3_ROUND_METRICS_CMD "evaluate-$round"
  require_file "$V3_METRICS_OUTPUT"
}

select_round() {
  local round="$1"
  local root="$RESULT_ROOT/rounds/$round"
  require_file "$root/metrics.json"
  python3 "$VALIDATOR" --protocol "$PROTOCOL" --windows "$WINDOWS" select \
    --metrics "$root/metrics.json" --output "$root/promotion.json"
  ledger promotion_frozen "$round" "$root/promotion.json"
}

run_kill_gate() {
  freeze_current_residual
  require_file "$RESULT_ROOT/rounds/scale/promotion.json"
  require_callback V3_KILL4K_CMD
  mkdir -p "$RESULT_ROOT/kill4k"
  export V3_CAMPAIGN_ROOT="$RESULT_ROOT"
  export V3_WINNER="$RESULT_ROOT/rounds/scale/promotion.json"
  export V3_KILL4K_METRICS_OUTPUT="$RESULT_ROOT/kill4k/metrics.json"
  run_callback V3_KILL4K_CMD kill4k
  require_file "$V3_KILL4K_METRICS_OUTPUT"
  if python3 "$VALIDATOR" --protocol "$PROTOCOL" --windows "$WINDOWS" gate4k \
    --metrics "$V3_KILL4K_METRICS_OUTPUT" --output "$RESULT_ROOT/kill4k/gate.json"; then
    touch "$RESULT_ROOT/kill4k/PASSED"
  else
    touch "$RESULT_ROOT/kill4k/FAILED"
    fail kill4k gate_failed_final_cases_remain_closed
  fi
}

run_final() {
  freeze_current_residual
  require_file "$RESULT_ROOT/kill4k/PASSED"
  for variable in V3_FINAL_RULER_CMD V3_FINAL_LONGBENCH_CMD V3_LEGAL_QA_CMD V3_FINAL_STABILITY_CMD V3_CORRUPTION_CMD; do
    require_callback "$variable"
  done
  [[ ! -e "$RESULT_ROOT/final/.opened" ]] || fail final "final cases already opened; final is single-use"
  mkdir -p "$RESULT_ROOT/final"
  printf '%s\n' "$(utc)" >"$RESULT_ROOT/final/.opened"
  export V3_CAMPAIGN_ROOT="$RESULT_ROOT"
  export V3_WINNER="$RESULT_ROOT/rounds/scale/promotion.json"
  export V3_FINAL_ROOT="$RESULT_ROOT/final"
  run_callback V3_FINAL_RULER_CMD final-ruler-4k-16k
  run_callback V3_FINAL_LONGBENCH_CMD final-longbench-doc-multihop
  run_callback V3_LEGAL_QA_CMD final-legal-qa
  run_callback V3_FINAL_STABILITY_CMD final-stability-512
  run_callback V3_CORRUPTION_CMD final-causal-corruptions
  touch "$RESULT_ROOT/final/COMPLETE"
}

show_status() {
  static_validate >/dev/null
  printf 'result_root=%s\n' "$RESULT_ROOT"
  local round
  for round in architecture rank anchor warmup scale; do
    printf '%-13s trained=%-3s selected=%-3s\n' "$round" \
      "$([[ -f "$RESULT_ROOT/rounds/$round/.trained" ]] && echo yes || echo no)" \
      "$([[ -f "$RESULT_ROOT/rounds/$round/promotion.json" ]] && echo yes || echo no)"
  done
  printf 'kill4k_passed=%s\n' "$([[ -f "$RESULT_ROOT/kill4k/PASSED" ]] && echo yes || echo no)"
  printf 'final_complete=%s\n' "$([[ -f "$RESULT_ROOT/final/COMPLETE" ]] && echo yes || echo no)"
}

[[ $# -gt 0 ]] || { usage; exit 2; }
COMMAND="$1"; shift
ROUND=""
case "$COMMAND" in
  plan|run-round|evaluate-round|select-round)
    [[ $# -gt 0 ]] || { usage; exit 2; }
    ROUND="$1"; shift
    case "$ROUND" in architecture|rank|anchor|warmup|scale) ;; *) fail arguments "unknown_round:$ROUND" ;; esac
    ;;
esac
while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute) EXECUTE=1 ;;
    --resume) RESUME=1 ;;
    *) fail arguments "unknown_argument:$1" ;;
  esac
  shift
done

case "$COMMAND" in
  static) static_validate ;;
  preflight) strict_preflight ;;
  freeze) freeze_first_round ;;
  plan) static_validate >/dev/null; make_plan "$ROUND" ;;
  run-round)
    require_execute; strict_preflight; require_file "$RESULT_ROOT/FROZEN"; acquire_lock; check_budget
    if [[ "$ROUND" == scale ]]; then run_scale_round; else run_training_round "$ROUND"; fi
    ;;
  evaluate-round)
    require_execute; strict_preflight; acquire_lock; check_budget; evaluate_round "$ROUND"
    ;;
  select-round) static_validate >/dev/null; select_round "$ROUND" ;;
  kill4k) require_execute; strict_preflight; acquire_lock; check_budget; run_kill_gate ;;
  final) require_execute; strict_preflight; acquire_lock; check_budget; run_final ;;
  status) show_status ;;
  *) usage; exit 2 ;;
esac
