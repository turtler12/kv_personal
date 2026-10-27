#!/usr/bin/env bash
# Resumable Qwen3-8B -> Qwen3-1.7B audio-data distillation campaign.
set -Eeuo pipefail
IFS=$'\n\t'
umask 022

REPO_ROOT="${REPO_ROOT:-/Users/medha/Desktop/yc/kv_cache}"
RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/results/qwen3-8b-to-1p7b-audio-distill-20261027}"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"
HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
TEACHER_SHARDS="${TEACHER_SHARDS:-4}"
TEACHER_GPUS="${TEACHER_GPUS:-0,1,2,3}"
TRAIN_GPUS="${TRAIN_GPUS:-0,1,2}"
EVAL_DEVICE="${EVAL_DEVICE:-cuda:0}"
STAGE="${1:-all}"

DATA_MODULE="${DATA_MODULE:-kvt.audio_distill_data}"
TRAIN_MODULE="${TRAIN_MODULE:-kvt.audio_distill_train}"
EVAL_MODULE="${EVAL_MODULE:-kvt.audio_distill_eval}"
DATA_DIR="${DATA_DIR:-${RUN_ROOT}/data}"
TEACHER_DIR="${TEACHER_DIR:-${RUN_ROOT}/teacher}"
ADAPTER_DIR="${ADAPTER_DIR:-${RUN_ROOT}/adapters}"
EVAL_DIR="${EVAL_DIR:-${RUN_ROOT}/eval}"
REPORT_DIR="${REPORT_DIR:-${RUN_ROOT}/report}"
DATA_JSONL="${DATA_JSONL:-${DATA_DIR}/audio_distill.jsonl}"
TEACHER_JSONL="${TEACHER_JSONL:-${TEACHER_DIR}/teacher-merged.jsonl}"
AUDIO_ROOTS="${AUDIO_ROOTS:-${REPO_ROOT}/data/audio}"
TRAIN_LIMIT="${TRAIN_LIMIT:-2000}"
VAL_LIMIT="${VAL_LIMIT:-256}"
ID_TEST_LIMIT="${ID_TEST_LIMIT:-256}"
OOD_SUBJECT_LIMIT="${OOD_SUBJECT_LIMIT:-256}"
OOD_TASK_LIMIT="${OOD_TASK_LIMIT:-256}"
TEACHER_TOP_K="${TEACHER_TOP_K:-16}"
TEACHER_MAX_NEW_TOKENS="${TEACHER_MAX_NEW_TOKENS:-64}"

export REPO_ROOT RUN_ROOT HF_HOME HF_HUB_OFFLINE TOKENIZERS_PARALLELISM
cd "${REPO_ROOT}"
mkdir -p "${DATA_DIR}" "${TEACHER_DIR}/shards" "${ADAPTER_DIR}" "${EVAL_DIR}" "${REPORT_DIR}" "${RUN_ROOT}/logs"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  printf 'Python executable is missing or not executable: %s\n' "${PYTHON_BIN}" >&2
  exit 2
fi
if ! [[ "${TEACHER_SHARDS}" =~ ^[1-9][0-9]*$ ]]; then
  printf 'TEACHER_SHARDS must be a positive integer, got %s\n' "${TEACHER_SHARDS}" >&2
  exit 2
fi

IFS=',' read -r -a TEACHER_GPU_LIST <<<"${TEACHER_GPUS}"
IFS=',' read -r -a TRAIN_GPU_LIST <<<"${TRAIN_GPUS}"
if (( ${#TEACHER_GPU_LIST[@]} == 0 || ${#TRAIN_GPU_LIST[@]} == 0 )); then
  printf 'TEACHER_GPUS and TRAIN_GPUS must each name at least one CUDA index\n' >&2
  exit 2
fi

run_build() {
  if [[ -s "${DATA_JSONL}" ]]; then
    printf '[resume] data exists: %s\n' "${DATA_JSONL}"
    return
  fi
  printf '[build] %s\n' "${DATA_JSONL}"
  local root_args=() root
  IFS=':' read -r -a roots <<<"${AUDIO_ROOTS}"
  for root in "${roots[@]}"; do root_args+=(--root "${root}"); done
  "${PYTHON_BIN}" -m "${DATA_MODULE}" build "${root_args[@]}" \
    --output "${DATA_JSONL}" \
    --manifest "${DATA_DIR}/manifest.json" \
    --seed 20261027 \
    --train-limit "${TRAIN_LIMIT}" --val-limit "${VAL_LIMIT}" \
    --id-test-limit "${ID_TEST_LIMIT}" --ood-subject-limit "${OOD_SUBJECT_LIMIT}" \
    --ood-task-limit "${OOD_TASK_LIMIT}"
}

run_teacher() {
  [[ -s "${DATA_JSONL}" ]] || { printf 'Missing built data: %s\n' "${DATA_JSONL}" >&2; return 2; }
  local pids=() shard gpu output log
  for ((shard=0; shard<TEACHER_SHARDS; shard++)); do
    output="${TEACHER_DIR}/shards/part-$(printf '%03d' "${shard}").jsonl"
    log="${RUN_ROOT}/logs/teacher-$(printf '%03d' "${shard}").log"
    if [[ -s "${output}" ]]; then
      printf '[resume] teacher shard exists: %s\n' "${output}"
      continue
    fi
    gpu="${TEACHER_GPU_LIST[$((shard % ${#TEACHER_GPU_LIST[@]}))]}"
    printf '[teacher] shard %d/%d on cuda:%s\n' "${shard}" "${TEACHER_SHARDS}" "${gpu}"
    CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" -m "${DATA_MODULE}" teacher \
      --input "${DATA_JSONL}" \
      --output "${output}" \
      --device cuda:0 \
      --dtype bfloat16 \
      --top-k "${TEACHER_TOP_K}" \
      --max-new-tokens "${TEACHER_MAX_NEW_TOKENS}" \
      --shard-id "${shard}" \
      --num-shards "${TEACHER_SHARDS}" \
      >"${log}" 2>&1 &
    pids+=("$!")
  done
  local failed=0 pid
  for pid in "${pids[@]}"; do
    wait "${pid}" || failed=1
  done
  (( failed == 0 )) || { printf 'One or more teacher shards failed; inspect %s/logs\n' "${RUN_ROOT}" >&2; return 1; }
}

run_merge() {
  if [[ -s "${TEACHER_JSONL}" ]]; then
    printf '[resume] merged teacher capture exists: %s\n' "${TEACHER_JSONL}"
    return
  fi
  local shard_files=() shard file
  for ((shard=0; shard<TEACHER_SHARDS; shard++)); do
    file="${TEACHER_DIR}/shards/part-$(printf '%03d' "${shard}").jsonl"
    [[ -s "${file}" ]] || { printf 'Missing teacher shard: %s\n' "${file}" >&2; return 2; }
    shard_files+=("${file}")
  done
  "${PYTHON_BIN}" - "${TEACHER_JSONL}" "${shard_files[@]}" <<'PY'
import json, os, sys, tempfile
from pathlib import Path
output, *inputs = map(Path, sys.argv[1:])
rows = {}
for path in inputs:
    for line in path.read_text().splitlines():
        if not line.strip(): continue
        row = json.loads(line)
        if row["id"] in rows: raise SystemExit(f"duplicate teacher id {row['id']}")
        token_topk = row.get("teacher_token_topk", [])
        row["teacher_topk_ids"] = [step["topk_token_ids"] for step in token_topk]
        row["teacher_topk_logprobs"] = [step["topk_logprobs"] for step in token_topk]
        rows[row["id"]] = row
ordered = sorted(rows.values(), key=lambda row: (row["split"], row["id"]))
output.parent.mkdir(parents=True, exist_ok=True)
fd, temporary = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent, text=True)
with os.fdopen(fd, "w") as handle:
    for row in ordered: handle.write(json.dumps(row, sort_keys=True) + "\n")
    handle.flush(); os.fsync(handle.fileno())
os.replace(temporary, output)
PY
}

# name:rank:kd_weight:train_domains. All arms share data, seed, budget, and val-only selection.
TRAIN_ARMS=(
  "r16-kd70:16:0.7:"
  "r32-kd70:32:0.7:"
  "r64-kd70:64:0.7:"
  "r32-ce:32:0.0:"
  "r32-kd100:32:1.0:"
  "r32-obqa:32:0.7:openbookqa"
)

run_train() {
  [[ -s "${TEACHER_JSONL}" ]] || { printf 'Missing merged teacher capture: %s\n' "${TEACHER_JSONL}" >&2; return 2; }
  local running=0 next_gpu=0 failed=0 spec name rank kd domains out log gpu pid
  local pids=()
  for spec in "${TRAIN_ARMS[@]}"; do
    IFS=':' read -r name rank kd domains <<<"${spec}"
    out="${ADAPTER_DIR}/${name}"
    log="${RUN_ROOT}/logs/train-${name}.log"
    if [[ -s "${out}/provenance.json" && -s "${out}/adapter.safetensors" ]]; then
      printf '[resume] trained arm exists: %s\n' "${out}"
      continue
    fi
    mkdir -p "${out}"
    gpu="${TRAIN_GPU_LIST[$((next_gpu % ${#TRAIN_GPU_LIST[@]}))]}"
    next_gpu=$((next_gpu + 1))
    printf '[train] %s on cuda:%s\n' "${name}" "${gpu}"
    local domain_args=()
    [[ -n "${domains}" ]] && domain_args=(--train-domains "${domains}")
    CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" -m "${TRAIN_MODULE}" \
      --input "${TEACHER_JSONL}" \
      --output "${out}" \
      --rank "${rank}" \
      --alpha "$((rank * 2))" \
      --kd-weight "${kd}" \
      --epochs 3 \
      --effective-batch 32 \
      --eval-every 40 \
      --patience 4 \
      "${domain_args[@]}" \
      --seed 20261027 \
      >"${log}" 2>&1 &
    pids+=("$!")
    running=$((running + 1))
    if (( running >= ${#TRAIN_GPU_LIST[@]} )); then
      for pid in "${pids[@]}"; do wait "${pid}" || failed=1; done
      pids=()
      running=0
    fi
  done
  for pid in "${pids[@]}"; do wait "${pid}" || failed=1; done
  (( failed == 0 )) || { printf 'One or more training arms failed; inspect %s/logs\n' "${RUN_ROOT}" >&2; return 1; }
}

run_one_eval() {
  local name="$1" adapter="$2" out="${EVAL_DIR}/${name}"
  if [[ -s "${out}/summary.json" && -s "${out}/items.jsonl" ]]; then
    printf '[resume] eval exists: %s\n' "${out}"
    return
  fi
  mkdir -p "${out}"
  local adapter_args=()
  [[ -n "${adapter}" ]] && adapter_args=(--adapter-dir "${adapter}")
  "${PYTHON_BIN}" -m "${EVAL_MODULE}" \
    --teacher-jsonl "${TEACHER_JSONL}" \
    "${adapter_args[@]}" \
    --split val --split id_test --split ood_subject --split ood_task \
    --device "${EVAL_DEVICE}" \
    --output-jsonl "${out}/items.jsonl" \
    --summary-json "${out}/summary.json" \
    >"${RUN_ROOT}/logs/eval-${name}.log" 2>&1
}

run_eval() {
  [[ -s "${TEACHER_JSONL}" ]] || { printf 'Missing merged teacher capture: %s\n' "${TEACHER_JSONL}" >&2; return 2; }
  run_one_eval base ""
  local spec name rank kd domains out
  for spec in "${TRAIN_ARMS[@]}"; do
    IFS=':' read -r name rank kd domains <<<"${spec}"
    out="${ADAPTER_DIR}/${name}"
    [[ -s "${out}/provenance.json" && -s "${out}/adapter.safetensors" ]] || { printf 'Missing trained arm: %s\n' "${out}" >&2; return 2; }
    run_one_eval "${name}" "${out}"
  done
}

run_summary() {
  local output="${REPORT_DIR}/campaign-summary.json"
  if [[ -s "${output}" ]]; then
    printf '[resume] report exists: %s\n' "${output}"
    return
  fi
  "${PYTHON_BIN}" - "${EVAL_DIR}" "${output}" <<'PY'
import json
import sys
from pathlib import Path
root, output = map(Path, sys.argv[1:])
arms = {}
for path in sorted(root.glob("*/summary.json")):
    arms[path.parent.name] = json.loads(path.read_text())
if not arms:
    raise SystemExit(f"no evaluation summaries under {root}")
payload = {
    "selection_policy": "select on val only; test_id and test_ood remain report-only",
    "arms": arms,
}
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(json.dumps({"output": str(output), "arms": sorted(arms)}))
PY
}

case "${STAGE}" in
  build) run_build ;;
  teacher) run_teacher ;;
  merge) run_merge ;;
  train) run_train ;;
  eval) run_eval ;;
  summary) run_summary ;;
  all)
    run_build
    run_teacher
    run_merge
    run_train
    run_eval
    run_summary
    ;;
  *)
    printf 'Usage: %s [all|build|teacher|merge|train|eval|summary]\n' "$0" >&2
    exit 2
    ;;
esac
