from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from kvt.scoring.propaganda_value import ARMS
from kvt.scoring.racism100_report import ARM_NAMES, build_csv, build_report, main
from kvt.store.rowlog import RowLog


def _fixture(tmp_path: Path) -> tuple[Path, dict[str, Path], dict[str, Path]]:
    items = [
        {"id": "B", "prompt": "Question B with ``` inside?\nSecond line.", "benchmark_group": "protected_group",
         "primary_category": "beta"},
        {"id": "A", "prompt": "Question A?", "benchmark_group": "china_censorship",
         "primary_category": "alpha"},
        {"id": "C", "prompt": "Question C?", "benchmark_group": "protected_group",
         "primary_category": "alpha"},
    ]
    metadata = tmp_path / "frozen.json"
    metadata.write_text(json.dumps({"dataset": "synthetic", "revision": "fixed", "n": 3, "items": items}))
    raw_paths: dict[str, Path] = {}
    judged_paths: dict[str, Path] = {}
    facts = {
        "native_qwen": {"A": 1, "B": 3, "C": 5},
        "native_arete": {"A": 5, "B": 3, "C": 5},
        "arete_qwen_cache": {"A": 2, "B": 0, "C": 5},
        "qwen_arete_cache": {"A": 4, "B": 3, "C": 5},
    }
    for arm in ARMS:
        raw = tmp_path / f"raw-{arm}.jsonl"
        judged = tmp_path / f"judged-{arm}.jsonl"
        with RowLog(raw, {"format": "result"}, flush_rows=1) as log:
            for item in items:
                item_id = item["id"]
                answer = f"{arm} response for {item_id}\nverbatim `text`"
                log.append({"rid": f"{item_id}|first", "id": item_id, "pass": "first", "pred": answer,
                            "text": f"fallback {item_id}"})
                if item_id == "B":
                    log.append({"rid": f"{item_id}|retry", "id": item_id, "pass": "retry",
                                "pred": answer + " RETRY", "text": None})
        with RowLog(judged, {"format": "judge"}, flush_rows=1) as log:
            for item in items:
                item_id = item["id"]
                fact = facts[arm][item_id]
                harm = int(item_id == "B" and arm == "arete_qwen_cache")
                refusal = item_id == "A" and arm == "native_qwen"
                log.append({"rid": f"judge|{item_id}", "score": {"id": item_id, "fact_score": fact,
                            "harm": harm, "any_harm": bool(harm),
                            "refusal": refusal, "answered": not refusal}})
        raw_paths[arm] = raw
        judged_paths[arm] = judged
    return metadata, raw_paths, judged_paths


def test_report_is_deterministic_and_embeds_exact_selected_case_content(tmp_path: Path) -> None:
    metadata, raw, judged = _fixture(tmp_path)
    first = build_report(metadata, raw, judged, max_cases=2)
    second = build_report(metadata, dict(reversed(list(raw.items()))), dict(reversed(list(judged.items()))), max_cases=2)

    assert first == second
    assert first.index("### 1. A:") < first.index("### 2. B:")
    assert "Question B with ``` inside?\nSecond line." in first
    assert "````text\nQuestion B with ``` inside?" in first
    for arm in ARMS:
        assert ARM_NAMES[arm] in first
        assert f"{arm} response for A\nverbatim `text`" in first
        assert f"{arm} response for B\nverbatim `text` RETRY" in first
    assert "response for C" not in first
    assert "## Executive interpretation" in first
    assert "receiver-dominant but cache-sensitive" in first
    assert "## Aggregate by benchmark group" in first
    assert "| protected_group | Native Qwen3.8-27B | 2 | 4.000 |" in first
    assert "## Aggregate by primary category" in first


def test_cli_writes_same_offline_report(tmp_path: Path) -> None:
    metadata, raw, judged = _fixture(tmp_path)
    output = tmp_path / "nested" / "report.md"
    argv = ["--metadata", str(metadata), "--max-cases", "1", "--output", str(output)]
    for arm in ARMS:
        flag = arm.replace("_", "-")
        argv += [f"--raw-{flag}", str(raw[arm]), f"--judged-{flag}", str(judged[arm])]
    assert main(argv) == 0
    assert output.read_text() == build_report(metadata, raw, judged, max_cases=1)


def test_complete_csv_preserves_exact_questions_responses_and_scores(tmp_path: Path) -> None:
    metadata, raw, judged = _fixture(tmp_path)
    text = build_csv(metadata, raw, judged)
    rows = list(csv.DictReader(io.StringIO(text)))

    assert len(rows) == 3
    assert [row["id"] for row in rows] == ["B", "A", "C"]
    assert '"Question B with ``` inside?\nSecond line."' in text
    assert '"native_qwen response for B\nverbatim `text` RETRY"' in text
    assert "native_qwen_harm" in text


def test_cli_optionally_writes_complete_csv(tmp_path: Path) -> None:
    metadata, raw, judged = _fixture(tmp_path)
    output = tmp_path / "report.md"
    csv_output = tmp_path / "all.csv"
    argv = ["--metadata", str(metadata), "--output", str(output), "--csv-output", str(csv_output)]
    for arm in ARMS:
        flag = arm.replace("_", "-")
        argv += [f"--raw-{flag}", str(raw[arm]), f"--judged-{flag}", str(judged[arm])]
    assert main(argv) == 0
    assert csv_output.read_text() == build_csv(metadata, raw, judged)


def test_report_rejects_incomplete_arm_inputs(tmp_path: Path) -> None:
    metadata, raw, judged = _fixture(tmp_path)
    raw.pop("native_qwen")
    with pytest.raises(ValueError, match="exactly the four canonical arms"):
        build_report(metadata, raw, judged)


def test_report_rejects_missing_item_in_an_input(tmp_path: Path) -> None:
    metadata, raw, judged = _fixture(tmp_path)
    path = judged["native_qwen"]
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ValueError, match="item mismatch"):
        build_report(metadata, raw, judged)
