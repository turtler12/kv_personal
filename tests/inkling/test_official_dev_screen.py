import json
import subprocess
import sys
from pathlib import Path

from kvt_vllm.inkling_pilot import freeze_plan
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_official_dev_screen import prepare


def test_screen_preserves_four_actual_requests_and_budgets(tmp_path):
    jobs = []
    for task in ["arc_chat", "quality_chat", "ruler"]:
        for i in range(2):
            ids = [i + 10, 21, 22]
            jobs.append(
                dict(
                    uid=f"{task}@off:{i}",
                    generation=dict(max_tokens=2048, temperature=0, seed=42),
                    boundary=dict(input_ids=ids, input_ids_sha256=digest(ids)),
                )
            )
    original = freeze_plan(
        dict(
            kind="quality",
            items=jobs,
            quality=dict(ledger=dict(items=[])),
            repair_policy=dict(window=64, maximum_fraction=0.5),
        )
    )
    source = tmp_path / "source.json"
    source.write_text(json.dumps(original))
    selected = prepare(source, tmp_path / "out")
    assert selected["items"] == jobs[2:]
    assert selected["parent_plan_sha256"] == original["plan_sha256"]
    assert selected["quality"]["ledger"]["items"] == [j["boundary"] for j in jobs[2:]]


def test_recipe_import_needs_only_standard_library():
    path = Path(__file__).parents[2] / "kvt_vllm/inkling_official_recipe.py"
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import runpy,sys; runpy.run_path(sys.argv[1]); assert 'torch' not in sys.modules",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
