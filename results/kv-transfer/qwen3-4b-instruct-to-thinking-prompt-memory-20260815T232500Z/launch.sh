#!/usr/bin/env bash
set -euo pipefail

DEPLOY=/home/ubuntu/kv_cache_functional_90acd43
PIPELINE_RUN=/home/ubuntu/kv-runs/sibling-20260815T053200Z/instruct-to-thinking
OUTPUT=/home/ubuntu/kv-runs/prompt-memory-instruct-to-thinking-20260815T232500Z
PYTHON=/home/ubuntu/kv_cache/research/kv-transfer/.venv/bin/python
CONFIG="$DEPLOY/configs/kv-transfer/qwen3-4b-instruct-2507-to-thinking-2507.yaml"
CASES="$DEPLOY/benchmarks/kv_transfer_functional_v1/cases.jsonl"
MAPPER="$PIPELINE_RUN/fit/mapper-k8.safetensors"
RESULTS="$OUTPUT/functional-results.jsonl"
REPORT="$OUTPUT/functional-report.json"
MARKDOWN="$OUTPUT/RESULTS.md"
PLOT="$OUTPUT/figures/prompt-memory-comparison.png"

mkdir -p "$OUTPUT/figures"
export CUDA_VISIBLE_DEVICES=0
exec > >(tee -a "$OUTPUT/console.log") 2>&1

echo "[$(date -u +%FT%TZ)] prompt-memory benchmark started"
export DEPLOY PIPELINE_RUN OUTPUT CONFIG CASES MAPPER
"$PYTHON" - <<'PY' > "$OUTPUT/run-provenance.json"
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

payload = {
    "schema_version": "kv-transfer-functional-run/v1",
    "started_at_utc": datetime.now(timezone.utc).isoformat(),
    "hostname": platform.node(),
    "code_revision": subprocess.check_output(
        ["git", "-C", os.environ["DEPLOY"], "rev-parse", "HEAD"], text=True
    ).strip(),
    "pipeline_run": os.environ["PIPELINE_RUN"],
    "config": {
        "path": os.environ["CONFIG"],
        "sha256": sha256(os.environ["CONFIG"]),
    },
    "cases": {
        "path": os.environ["CASES"],
        "sha256": sha256(os.environ["CASES"]),
        "count": 40,
    },
    "mapper": {
        "path": os.environ["MAPPER"],
        "sha256": sha256(os.environ["MAPPER"]),
        "size_bytes": Path(os.environ["MAPPER"]).stat().st_size,
        "k": 8,
    },
    "runtime": {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "max_new_tokens": 512,
        "decoding": "greedy",
        "nvidia_smi": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip().splitlines(),
    },
}
print(json.dumps(payload, indent=2, sort_keys=True))
PY

(
    cd "$OUTPUT"
    sha256sum "$CONFIG" "$CASES" "$MAPPER" > frozen-inputs.sha256
)

export PYTHONPATH="$DEPLOY/research"
"$PYTHON" -m router.research.real_kv_transfer.functional_benchmark_runner \
    --config "$CONFIG" \
    --run-dir "$PIPELINE_RUN" \
    --cases "$CASES" \
    --results "$RESULTS" \
    --report "$REPORT" \
    --max-new-tokens 512

"$PYTHON" -m router.research.real_kv_transfer.functional_benchmark_report \
    --report "$REPORT" \
    --results "$RESULTS" \
    --output-md "$MARKDOWN" \
    --output-plot "$PLOT"

export RESULTS REPORT
"$PYTHON" - <<'PY'
import json
import os
from collections import Counter
from pathlib import Path

rows = [json.loads(line) for line in Path(os.environ["RESULTS"]).read_text().splitlines()]
report = json.loads(Path(os.environ["REPORT"]).read_text())
counts = Counter(str(row["variant"]) for row in rows)
expected = {"target_native": 40, "mapped": 40, "direct": 40, "no_context": 40}
assert counts == expected, (counts, expected)
assert report["case_count"] == 40
assert report["result_count"] == 160
assert all(not missing for missing in report["missing_required_results"].values())
assert all(len({row["mapper_sha256"] for row in rows if row["variant"] == variant}) == 1 for variant in expected)
print(json.dumps({"validated": True, "row_counts": counts}, sort_keys=True))
PY

"$PYTHON" - <<'PY' > "$OUTPUT/completion.json"
import json
from datetime import datetime, timezone
print(json.dumps({
    "schema_version": "kv-transfer-functional-completion/v1",
    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    "status": "complete",
    "case_count": 40,
    "result_count": 160,
}, indent=2, sort_keys=True))
PY

(
    cd "$OUTPUT"
    sha256sum \
        completion.json \
        frozen-inputs.sha256 \
        functional-report.json \
        functional-results.jsonl \
        launch.sh \
        run-provenance.json \
        RESULTS.md \
        figures/prompt-memory-comparison.png \
        > SHA256SUMS
    sha256sum -c SHA256SUMS
)

echo "[$(date -u +%FT%TZ)] prompt-memory benchmark complete"
