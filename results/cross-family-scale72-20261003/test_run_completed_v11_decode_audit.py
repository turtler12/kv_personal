from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "run_completed_v11_decode_audit_under_test",
    HERE / "run_completed_v11_decode_audit.py",
)
assert spec and spec.loader
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class FakeTokenizer:
    def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
        assert skip_special_tokens is True
        return {1: "blue", 2: "red"}.get(ids[0], "unknown") if ids else ""


def write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def rows_fixture(tmp_path: Path) -> tuple[Path, Path]:
    cases_path = tmp_path / "cases.json"
    rows_path = tmp_path / "rows.jsonl"
    cases = [
        {"id": f"case-{index}", "answer": "blue", "wrong_answer": "red"}
        for index in range(256)
    ]
    write(cases_path, cases)
    rows = []
    for case in cases:
        for arm in audit.ARMS:
            repeats = range(3) if arm in audit.PRIMARY_ARMS else range(1)
            for repeat in repeats:
                rows.append({
                    "case": case["id"], "arm": arm, "repeat": repeat,
                    "experiment_stage": "development", "checkpoint_sha256": "a" * 64,
                    "gold": "blue", "counterfactual_gold": "red",
                    "generated_ids": [1], "generated_tokens": [1], "terminated": True,
                    "target_forward_lengths": (
                        [100, 10, 1] if arm == "split_native" else [10, 1]
                    ),
                    "first_result_cache_tokens": 10, "final_cache_tokens": 11,
                    "answer": "blue", "correct": True, "counterfactual_correct": False,
                })
    rows_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    return rows_path, cases_path


def test_fake_tokenizer_accepts_all_3840_rows(tmp_path: Path) -> None:
    rows_path, cases_path = rows_fixture(tmp_path)
    result = audit.audit_rows(
        FakeTokenizer(), rows_path=rows_path, cases_path=cases_path,
        expected_stage="development", checkpoint_sha256="a" * 64, terminal_ids={99},
    )
    assert result["rows"] == 3840 and result["cases"] == 256
    assert result["all_answers_redecoded_exactly"] is True
    assert result["correct_rows"] == 3840


@pytest.mark.parametrize("mutation", ["answer", "correctness", "ids"])
def test_decode_audit_rejects_mutated_rows(tmp_path: Path, mutation: str) -> None:
    rows_path, cases_path = rows_fixture(tmp_path)
    rows = audit.jsonl(rows_path)
    if mutation == "answer":
        rows[0]["answer"] = "red"
    elif mutation == "correctness":
        rows[0]["correct"] = False
    else:
        rows[0]["generated_ids"] = rows[0]["generated_tokens"] = [99]
    rows_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    with pytest.raises(AssertionError):
        audit.audit_rows(
            FakeTokenizer(), rows_path=rows_path, cases_path=cases_path,
            expected_stage="development", checkpoint_sha256="a" * 64,
            terminal_ids={99},
        )


def test_refuses_noncompleted_campaign(tmp_path: Path) -> None:
    write(tmp_path / "campaign-v11-supervisor.json", {"status": "running", "completed": []})
    with pytest.raises(AssertionError, match="must finish"):
        audit.completed_status(tmp_path)


def test_output_write_is_exclusive(tmp_path: Path) -> None:
    path = tmp_path / "audit.json"
    audit.write(path, {"first": True})
    with pytest.raises(FileExistsError):
        audit.write(path, {"second": True})


def test_all_nine_selection_products_are_decoded_and_bound(tmp_path: Path) -> None:
    development = tmp_path / "development"
    development.mkdir()
    candidates = []
    for step in range(0, 1025, 128):
        candidates.append({"step": step})
        stem = f"selection-step-{step:05d}"
        rows = [{
            "case": f"selection-{index}", "arm": "mapped",
            "generated_ids": [1], "generated_tokens": [1], "terminated": True,
            "target_forward_lengths": [10, 1],
            "first_result_cache_tokens": 10, "final_cache_tokens": 11,
            "answer": "blue", "gold": "blue", "counterfactual_gold": "red",
            "correct": True, "counterfactual_correct": False,
        } for index in range(512)]
        (development / f"{stem}.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
        )
        write(development / f"{stem}.summary.json", {"rows": 512})
    result = audit.audit_selection_products(
        FakeTokenizer(), development=development, selection={"candidates": candidates},
        terminal_ids={99},
    )
    assert result["checkpoints"] == 9 and result["total_rows"] == 4608
    assert len(result["artifact_sha256"]) == 18
