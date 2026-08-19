# Exact reproduction commands

These commands reproduce the frozen Llama 4B to 8B blog campaign on the two-H100 host used for the final run. They assume the fitted ridge pipeline and optimized residual checkpoint from the audited prior campaign are available at the recorded paths.

```bash
set -euo pipefail
export REPO=/home/ubuntu/kv_cache
export INPUT_ROOT=/home/ubuntu/kv-runs/minitron-llama-blog-20260819T000500Z
export ROOT=/home/ubuntu/kv-runs/minitron-llama-blog-repro-$(date -u +%Y%m%dT%H%M%SZ)
export PY=/home/ubuntu/kv_cache/research/kv-transfer/.venv/bin/python
export PYTHONPATH=$REPO/research:$REPO/research/router
export HF_HOME=/home/ubuntu/kv-transfer-local/huggingface
export HF_HUB_CACHE=$HF_HOME/hub
export TOKENIZERS_PARALLELISM=false
cd "$REPO"

mkdir -p "$ROOT"/{ruler/{official-pool-120,imported-120,frozen,final},longbench/{frozen,final},ttft/final,report}

CONFIG=$INPUT_ROOT/frozen/fitted-pipeline-config.yaml
PIPELINE_RUN=/home/ubuntu/kv-runs/llama31-minitron-bidirectional-20260817T235930Z/minitron-4b-to-llama-8b/ridge
RIDGE_MAPPER=$PIPELINE_RUN/fit/mapper-k1.safetensors
OPTIMIZED=$INPUT_ROOT/frozen/optimized_mapped-checkpoint-step-00120-scale-0.75.pt
```

## Verify frozen provenance

```bash
sha256sum \
  "$REPO/configs/kv-transfer/llama31-minitron-4b-width-to-llama31-8b.yaml" \
  "$REPO/configs/kv-transfer/minitron-4b-to-llama-8b-four-way-sweep-protocol.json" \
  "$CONFIG" "$RIDGE_MAPPER" "$OPTIMIZED" \
  "$INPUT_ROOT/frozen/campaign-protocol.json" \
  "$INPUT_ROOT/frozen/campaign-protocol-amendment-001.json" \
  "$INPUT_ROOT/frozen/campaign-protocol-amendment-002.json"
# Expected key hashes:
# fitted config: b8ad36fdd5d61d63d02e622b715425e857d0994b07abfec5193bbb2cab504bf0
# ridge mapper: 52a3880f12ea5907493820fa95cfc9cc766d2afa2877cb8069ffa93bcd586c50
# optimized packaged checkpoint: 08823ce07f75815d1b628eebc3a78fea910ffefb3201506938e2458de6b3e32f
```

Model pins are read from the fitted config:

- `nvidia/Llama-3.1-Minitron-4B-Width-Base@5205ef7d36204947e3b973cb8b147a816ccd7e6a`
- `NousResearch/Meta-Llama-3.1-8B@1f47e50cdbe801ad8a5174156ec3a0655108fb9f`

## Generate and freeze official RULER NIAH cases

```bash
RULER=/home/ubuntu/kv-transfer-benchmarks/RULER-c3f5e3b4
if [ ! -d "$RULER/.git" ]; then
  git clone https://github.com/NVIDIA/RULER.git "$RULER"
fi
git -C "$RULER" checkout c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a

POOL=$ROOT/ruler/official-pool-120
IMPORTED=$ROOT/ruler/imported-120
TOKENIZER=$HF_HUB_CACHE/models--NousResearch--Meta-Llama-3.1-8B/snapshots/1f47e50cdbe801ad8a5174156ec3a0655108fb9f
TEMPLATE='Some special magic {type_needle_v} are hidden within the following text. Make sure to memorize it. I will quiz you about the {type_needle_v} afterwards.
{context}
What are all the special magic {type_needle_v} for {query} mentioned in the provided text? The special magic {type_needle_v} for {query} mentioned in the provided text are'
mkdir -p "$POOL" "$IMPORTED"

for length in 4096 8192 16384; do
  for task in niah_single_2 niah_multikey_1 niah_multivalue niah_multiquery; do
    case "$task" in
      niah_single_2)   nk=1; nv=1; nq=1 ;;
      niah_multikey_1) nk=4; nv=1; nq=1 ;;
      niah_multivalue) nk=1; nv=4; nq=1 ;;
      niah_multiquery) nk=1; nv=1; nq=4 ;;
    esac
    "$PY" "$RULER/scripts/data/synthetic/niah.py" \
      --save_dir "$POOL/$length" --save_name "$task" --subset validation \
      --tokenizer_path "$TOKENIZER" --tokenizer_type hf \
      --max_seq_length "$length" --tokens_to_generate 128 \
      --num_samples 120 --random_seed 42 \
      --type_haystack essay --type_needle_k words --type_needle_v numbers \
      --num_needle_k "$nk" --num_needle_v "$nv" --num_needle_q "$nq" \
      --template "$TEMPLATE"
    "$PY" -m research.real_kv_transfer.ruler_recall import-ruler \
      --input "$POOL/$length/$task/validation.jsonl" \
      --output "$IMPORTED/${task}-${length}.jsonl" \
      --task "$task" --context-length "$length" --random-seed 42
  done
done

"$PY" -m research.real_kv_transfer.ruler_recall select-balanced \
  --cases "$IMPORTED"/*.jsonl \
  --output "$ROOT/ruler/frozen/cases.jsonl" \
  --manifest "$ROOT/ruler/frozen/manifest.json" \
  --samples-per-cell 20
"$PY" -m research.real_kv_transfer.ruler_recall validate \
  --cases "$ROOT/ruler/frozen/cases.jsonl"
sha256sum "$ROOT/ruler/frozen/cases.jsonl" "$ROOT/ruler/frozen/manifest.json"
```

## Run and score the six-arm RULER campaign

The runner is atomic and resumable at complete six-arm cases.

```bash
"$PY" -m research.real_kv_transfer.ruler_recall_runner \
  --config "$CONFIG" --run-dir "$PIPELINE_RUN" \
  --cases "$ROOT/ruler/frozen/cases.jsonl" \
  --results "$ROOT/ruler/final/results.jsonl" \
  --report "$ROOT/ruler/final/evaluation.json" \
  --max-new-tokens 128 \
  --residual-checkpoint "$OPTIMIZED" --residual-scale 0.75 \
  --source-device cuda:0 --target-device cuda:1 --shuffle-seed 20260819

"$PY" -m research.real_kv_transfer.ruler_recall_acceptance \
  --cases "$ROOT/ruler/frozen/cases.jsonl" \
  --results "$ROOT/ruler/final/results.jsonl" \
  --candidate optimized_mapped \
  --output "$ROOT/ruler/final/acceptance.json" \
  --noninferiority-margin 0.05 --critical-cell-margin 0.10 \
  --min-cell-samples 20 || test $? -eq 1
sha256sum "$ROOT/ruler/final/"*.json "$ROOT/ruler/final/results.jsonl"
```

## Freeze, run, and score the 60-item LongBench v2 pilot

```bash
"$PY" -m research.real_kv_transfer.longbench_v2 freeze \
  --dataset-revision 2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9 \
  --out-dir "$ROOT/longbench/frozen" \
  --source-tokenizer nvidia/Llama-3.1-Minitron-4B-Width-Base \
  --source-revision 5205ef7d36204947e3b973cb8b147a816ccd7e6a \
  --target-tokenizer NousResearch/Meta-Llama-3.1-8B \
  --target-revision 1f47e50cdbe801ad8a5174156ec3a0655108fb9f \
  --seed 20260819 --per-category 10

"$PY" -m research.real_kv_transfer.longbench_v2 run \
  --config "$CONFIG" --run-dir "$PIPELINE_RUN" \
  --cases "$ROOT/longbench/frozen/cases.jsonl" \
  --results "$ROOT/longbench/final/results.jsonl" \
  --residual-checkpoint "$OPTIMIZED" --residual-scale 0.75 \
  --source-device cuda:0 --target-device cuda:1 --max-new-tokens 1

"$PY" -m research.real_kv_transfer.longbench_v2 score \
  --cases "$ROOT/longbench/frozen/cases.jsonl" \
  --results "$ROOT/longbench/final/results.jsonl" \
  --report "$ROOT/longbench/final/report.json" \
  --bootstrap-seed 20260819 --bootstrap-samples 10000
sha256sum "$ROOT/longbench/frozen/"* "$ROOT/longbench/final/"*
```

## Measure TTFT and derive cost

The command enforces at least 30 measured repetitions per arm and length after warmup. The H100 price is an explicit assumption and can be changed.

```bash
"$PY" -m research.real_kv_transfer.split_gpu_ttft_cost \
  --config "$CONFIG" --ridge-mapper "$RIDGE_MAPPER" \
  --ridge-nn-checkpoint "$OPTIMIZED" \
  --output "$ROOT/ttft/final/ttft-cost.json" \
  --prefix-lengths 128 512 2048 4096 8192 16384 \
  --warmups 10 --repetitions 30 \
  --source-device cuda:0 --target-device cuda:1 \
  --dtype bfloat16 --h100-hourly-price 3.5
sha256sum "$ROOT/ttft/final/ttft-cost.json"
```

## Build the machine-readable summary and blog report

```bash
"$PY" -m research.real_kv_transfer.campaign_report \
  --protocol-json "$INPUT_ROOT/frozen/campaign-protocol.json" \
  --notes-json "$INPUT_ROOT/report/execution-notes.json" \
  --audit-json "$INPUT_ROOT/audit/candidate-audit.json" \
  --ruler-eval-json "$ROOT/ruler/final/evaluation.json" \
  --ruler-acceptance-json "$ROOT/ruler/final/acceptance.json" \
  --longbench-json "$ROOT/longbench/final/report.json" \
  --ttft-cost-json "$ROOT/ttft/final/ttft-cost.json" \
  --summary-out "$ROOT/report/campaign-summary.json" \
  --markdown-out "$ROOT/report/BLOG_RESULTS.md" \
  --manifest-out "$ROOT/report/report-manifest.json"
(
  cd "$ROOT"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.tmp
  mv SHA256SUMS.tmp SHA256SUMS
)
```

## Validation commands

```bash
cd "$REPO"
PYTHONPATH=research:research/router "$PY" -m pytest -q research/tests/real_kv_transfer
PYTHONPATH=. "$PY" -m pytest -q tests/test_campaign_report.py
"$PY" -m ruff check research/router/research/real_kv_transfer \
  research/tests/real_kv_transfer tests/test_campaign_report.py

"$PY" "$INPUT_ROOT/reproduction/validate_requirements.py" \
  --root "$INPUT_ROOT" \
  --output-json "$ROOT/report/REQUIREMENTS_TRACEABILITY.json" \
  --output-md "$ROOT/report/REQUIREMENTS_TRACEABILITY.md"
```
