from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


MODULE_PATH = (
    Path(__file__).parents[2]
    / "kv-transfer"
    / "ultravox_audio"
    / "summarize_overnight_results.py"
)
spec = importlib.util.spec_from_file_location("ultravox_overnight_summary", MODULE_PATH)
assert spec is not None and spec.loader is not None
summary = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = summary
spec.loader.exec_module(summary)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def large_candidate(correct: int, residual_kl: float = 0.8) -> dict[str, object]:
    rows = [
        {
            "residual_predicted": "A",
            "residual_output": "A",
        }
        for _ in range(64)
    ]
    return {
        "count": 64,
        "residual_correct": correct,
        "mean_residual_source_teacher_kl": residual_kl,
        "mean_ridge_source_teacher_kl": 1.0,
        "rows": rows,
    }


def small_candidate(accuracy: float, best_epoch: int = 2) -> tuple[dict, dict]:
    summary_payload = {
        "best_validation_actual_greedy_accuracy": accuracy,
        "best_validation_choice_cross_entropy": 0.4,
        "best_epoch": best_epoch,
    }
    validation = {
        "count": 64,
        "results": [{"predicted": "B", "output": "B"} for _ in range(64)],
    }
    return summary_payload, validation


def test_promotes_large_candidate_only_above_baseline_or_tied_with_lower_kl(
    tmp_path: Path,
) -> None:
    write_json(tmp_path / "70b-8b-a/validation.json", large_candidate(57))
    write_json(tmp_path / "70b-8b-b/validation.json", large_candidate(56, 1.2))

    result = summary.summarize_70b_to_8b(tmp_path)

    assert result["winner"]["name"] == "70b-8b-a"
    assert [item["promotable"] for item in result["candidates"]] == [True, False]


def test_rejects_large_candidate_with_missing_or_degenerate_outputs(
    tmp_path: Path,
) -> None:
    payload = large_candidate(60)
    payload["rows"][0]["residual_output"] = ""
    write_json(tmp_path / "70b-8b-a/validation.json", payload)

    assert summary.summarize_70b_to_8b(tmp_path)["winner"] is None


def test_promotes_small_candidate_only_when_it_beats_direct_ridge(
    tmp_path: Path,
) -> None:
    for name, accuracy in (("8b-1b-residual-r8", 23 / 64), ("8b-1b-residual-r32", 22 / 64)):
        summary_payload, validation = small_candidate(accuracy)
        write_json(tmp_path / name / "summary.json", summary_payload)
        write_json(tmp_path / name / "validation-epoch-002.json", validation)

    result = summary.summarize_8b_to_1b(tmp_path)

    assert result["winner"]["name"] == "8b-1b-residual-r8"
    assert result["winner"]["correct"] == 23


def test_incomplete_wave_stays_fail_closed_and_never_opens_final(tmp_path: Path) -> None:
    result = summary.summarize(tmp_path)

    assert result["waves_complete"] is False
    assert result["prospective_final_opened"] is False
    assert result["70b_to_8b"]["winner"] is None
    assert result["8b_to_1b"]["winner"] is None
