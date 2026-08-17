#!/usr/bin/env bash
set -euo pipefail
REPO=/home/ubuntu/kv_cache
OUT=/home/ubuntu/kv-runs/qwen3-30b-r8-alpha025-prompt-memory-20260817T002500Z
PID=$(cat "$OUT/pid")
while kill -0 "$PID" 2>/dev/null; do sleep 60; done
rows=$(wc -l < "$OUT/functional-results.jsonl")
[ "$rows" -eq 200 ]
test -s "$OUT/functional-report.json"
export PYTHONPATH="$REPO/research"
"$REPO/research/kv-transfer/.venv/bin/python" - <<'PY'
import json
from pathlib import Path
from router.research.real_kv_transfer.functional_benchmark import evaluate, read_jsonl
from router.research.real_kv_transfer.thinking_evidence import analyze
repo = Path('/home/ubuntu/kv_cache')
out = Path('/home/ubuntu/kv-runs/qwen3-30b-r8-alpha025-prompt-memory-20260817T002500Z')
cases = read_jsonl(repo / 'benchmarks/kv_transfer_functional_v1/cases.jsonl')
results = read_jsonl(out / 'functional-results.jsonl')
(out / 'functional-report-recheck.json').write_text(json.dumps(evaluate(cases, results), indent=2, sort_keys=True) + '\n')
(out / 'answer-evidence-report.json').write_text(json.dumps(analyze(cases, results), indent=2, sort_keys=True) + '\n')
PY
cmp "$OUT/functional-report.json" "$OUT/functional-report-recheck.json"
printf 'completed_at_utc=%s\n' "$(date -u +%FT%TZ)" >> "$OUT/provenance.txt"
cd "$OUT"
sha256sum functional-results.jsonl functional-report.json functional-report-recheck.json answer-evidence-report.json provenance.txt > SHA256SUMS
printf '{"status":"complete","rows":200,"completed_at_utc":"%s"}\n' "$(date -u +%FT%TZ)" > completion.json
