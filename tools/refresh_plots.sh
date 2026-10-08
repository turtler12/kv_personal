#!/usr/bin/env bash
# Regenerate EVERY plot + plots/doc.md (run on the pod, from the repo checkout, after `source /workspace/kvenv-*.sh`).
set -u
PY="uv run -q --project research/kv-transfer python"
$PY tools/bench_plot.py 2>&1 | grep -E "^wrote|not written"
$PY tools/sweep1006.py final_needle --pair 1.7B-4B 2>&1 | grep -E "^wrote|skip"
$PY tools/sweep1006.py final_needle --pair 1.7B-8B 2>&1 | grep -E "^wrote|skip"
$PY tools/sweep1006.py docs_plot --pair 1.7B-4B 2>&1 | grep "^wrote"
$PY tools/sweep1006.py scaling_plot --pair 1.7B-4B 2>&1 | grep "^wrote"
$PY tools/sweep1006.py scaling_evals_plot --pair 1.7B-4B 2>&1 | grep "^wrote"
$PY tools/sweep1006.py scaling_evals_plot --pair 1.7B-8B 2>&1 | grep "^wrote"
# methods_plot retired: its KVLingo method variants were archived (reports/1006_methods_archive.md); the last
# rendered plots/methods_1.7B-8B.png stays as the record.
$PY tools/sweep1006.py matched_plot --pair 1.7B-8B 2>&1 | grep -E "^wrote|skip"
