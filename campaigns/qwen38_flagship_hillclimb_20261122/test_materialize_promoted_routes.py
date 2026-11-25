from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import materialize_promoted_routes as tool


def _jsonl(path: Path, header: dict, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"header": header}) + "\n" + "".join(json.dumps(row) + "\n" for row in rows))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_builds_checksum_pinned_math_and_mrcr_replacements(tmp_path: Path) -> None:
    math_root = tmp_path / "math"
    math_result = math_root / "results" / "thinking.jsonl"
    math_score = math_root / "results" / "thinking.scores" / "math500@v1.jsonl"
    math_ids = [f"math-{i:03d}" for i in range(500)]
    _jsonl(math_result, {"result_key": "math-key", "eval_id": "promotion_math500_format@on", "arm_label": "thinking:test"},
           [{"id": item_id, "text": "x"} for item_id in math_ids])
    _jsonl(math_score, {"format": "kvt-scores-v1", "result_key": "math-key", "scorer": "math500@v1"},
           [{"id": item_id, "score": int(i < 483), "correct": i < 483} for i, item_id in enumerate(math_ids)])
    math_input = tmp_path / "math-route.json"
    math_input.write_text(json.dumps({
        "format": tool.MATH_FORMAT, "candidate": "thinking", "population_n": 500,
        "strictly_exceeds_target": True, "strict_score": "483/500", "result_key": "math-key",
        "evidence": {"result": {"path": str(math_result), "sha256": _sha(math_result)},
                     "score": {"path": str(math_score), "sha256": _sha(math_score)}},
    }))

    mrcr_root = tmp_path / "mrcr"
    mrcr_result = mrcr_root / "mrcr.jsonl"
    mrcr_score = mrcr_root / "mrcr.scores.jsonl"
    mrcr_ids = [f"mrcr-{i:03d}" for i in range(200)]
    _jsonl(mrcr_result, {"result_key": "mrcr-key", "eval_id": tool.MRCR_EVAL, "arm_label": "map:test"},
           [{"id": item_id, "text": "x"} for item_id in mrcr_ids])
    _jsonl(mrcr_score, {"format": "kvt-scores-v1", "result_key": "mrcr-key", "scorer": "mrcr@v1"},
           [{"id": item_id, "score": 1.0} for item_id in mrcr_ids])
    population = hashlib.sha256(("\n".join(mrcr_ids) + "\n").encode()).hexdigest()
    mrcr_input = mrcr_root / "route-input.json"
    mrcr_input.write_text(json.dumps({
        "format": tool.MRCR_FORMAT, "eval_id": tool.MRCR_EVAL, "physical_eval_id": tool.MRCR_EVAL,
        "arm": "map:test", "result_key": "mrcr-key", "row_count": 200, "score": "0.4",
        "strict_improvement": True, "item_population_sha256": population,
        "result": {"path": mrcr_result.name, "sha256": _sha(mrcr_result)},
        "score_rowlog": {"path": mrcr_score.name, "sha256": _sha(mrcr_score)},
    }))

    math = tool.math_route(math_input, _sha(math_input))
    mrcr = tool.mrcr_route(mrcr_input, _sha(mrcr_input))
    assert math["eval_id"] == tool.MATH_EVAL and math["score"] == "0.966"
    assert math["row_count"] == 500 and len(math["artifacts"]) == 2
    assert mrcr["eval_id"] == tool.MRCR_EVAL and mrcr["row_count"] == 200
    assert mrcr["item_population_sha256"] == population


def test_fails_closed_on_checksum_or_score_claim_drift(tmp_path: Path) -> None:
    path = tmp_path / "route.json"
    path.write_text("{}")
    with pytest.raises(tool.RunbookError, match="checksum mismatch"):
        tool.checked_file(path, "0" * 64, "route")

    base = {"routes": [{"eval_id": f"route-{i}"} for i in range(13)]}
    replacement = {"eval_id": "missing"}
    with pytest.raises(tool.RunbookError, match="absent"):
        tool.merged_manifest(base, [replacement])


def test_cli_requires_exactly_dry_run_or_output() -> None:
    common = ["--base-manifest", "b", "--base-manifest-sha256", "0" * 64,
              "--math-route", "m", "--math-route-sha256", "0" * 64,
              "--mrcr-route", "r", "--mrcr-route-sha256", "0" * 64]
    with pytest.raises(SystemExit):
        tool.parse_args(common)
    with pytest.raises(SystemExit):
        tool.parse_args([*common, "--dry-run", "--output-dir", "out"])
