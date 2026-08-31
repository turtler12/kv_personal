from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from research.real_kv_transfer import qwen3_8b_to_32b_fp8_mc_quality as quality


def _pin(task: str) -> SimpleNamespace:
    return SimpleNamespace(
        dataset_id=f"dataset/{task}",
        name=None,
        split="validation",
        revision="revision",
        text_key="text",
        id_key="id",
    )


def _rows(task: str, count: int = 12) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index in range(count):
        row: dict[str, object] = {
            "id": f"{task}-{index}",
            "text": f"shared stem {index}",
            "label": index % 2,
        }
        if task == "hellaswag":
            row["endings"] = ["first", "second"]
        else:
            row.update(sol1="first", sol2="second")
        rows.append(row)
    return rows


def test_freeze_cases_applies_exclusions_per_task() -> None:
    cfg = SimpleNamespace(
        data=SimpleNamespace(
            hellaswag=_pin("hellaswag"),
            piqa=_pin("piqa"),
            hellaswag_examples=2,
            piqa_examples=2,
        )
    )
    excluded = hashlib.sha256(b"shared stem 0").hexdigest()

    def loader(dataset_id: str, **_: object) -> list[dict[str, object]]:
        return _rows(dataset_id.rsplit("/", 1)[-1])

    cases = quality.freeze_cases(
        cfg,
        dataset_loader=loader,
        exclude_content_hashes_by_task={"hellaswag": {excluded}},
    )

    hashes = {(case["task"], case["content_hash"]) for case in cases}
    assert ("hellaswag", excluded) not in hashes
    # The same content remains eligible for the other task.
    piqa_all = quality.freeze_task_cases("piqa", _pin("piqa"), _rows("piqa"), count=12)
    assert excluded in {case["content_hash"] for case in piqa_all}


def test_prior_artifact_selection_has_no_overlap(tmp_path: Path) -> None:
    prior = quality.freeze_task_cases(
        "hellaswag", _pin("hellaswag"), _rows("hellaswag"), count=3
    )
    artifact = tmp_path / "prior.json"
    artifact.write_text(json.dumps({"rows": prior}), encoding="utf-8")
    exclusions, provenance = quality.load_excluded_cases(artifact)

    selected = quality.freeze_task_cases(
        "hellaswag",
        _pin("hellaswag"),
        _rows("hellaswag"),
        count=3,
        exclude_content_hashes=exclusions["hellaswag"],
    )

    assert not ({case["content_hash"] for case in prior} & {case["content_hash"] for case in selected})
    assert provenance == {
        "path": str(artifact),
        "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "count": 3,
        "count_by_task": {"hellaswag": 3, "piqa": 0},
    }


@pytest.mark.parametrize(
    "contents",
    ["not json", "{}", '{"rows": []}', '{"rows": [{"task": "piqa"}]}'],
)
def test_malformed_exclusion_file_is_rejected(tmp_path: Path, contents: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="exclusion"):
        quality.load_excluded_cases(path)


def test_cli_propagates_exclusion_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    exclusion = tmp_path / "prior.json"
    output = tmp_path / "output.json"
    captured: dict[str, object] = {}

    def fake_run(args: object) -> dict[str, object]:
        captured["path"] = getattr(args, "exclude_cases_file")
        return {"case_count": 0}

    monkeypatch.setattr(quality, "run", fake_run)
    assert quality.main(
        [
            "--mapper",
            str(tmp_path / "mapper.safetensors"),
            "--output",
            str(output),
            "--exclude-cases-file",
            str(exclusion),
        ]
    ) == 0
    assert captured["path"] == exclusion
    assert quality.build_parser().parse_args(
        ["--mapper", "mapper", "--output", "output"]
    ).exclude_cases_file is None
