from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from router.research.real_kv_transfer import qwen3_32b_to_8b_residual_quality as quality


def _pin(**kwargs: object) -> SimpleNamespace:
    defaults = {
        "dataset_id": "fake/dataset",
        "name": None,
        "revision": "0123456789abcdef",
        "split": "validation",
        "text_key": "ctx",
        "id_key": "id",
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def test_parse_run_defaults_to_qwen_split_gpus_and_k2(tmp_path: Path) -> None:
    args = quality.build_parser().parse_args(
        [
            "run",
            "--mapper",
            "mapper-k2.safetensors",
            "--residual-checkpoint",
            "selected-checkpoint.pt",
            "--output-dir",
            str(tmp_path),
        ]
    )

    assert args.config == Path("configs/kv-transfer/qwen3-32b-to-8b.yaml")
    assert args.mapper_rank == 2
    assert args.source_device == "cuda:0"
    assert args.target_device == "cuda:1"
    assert args.dtype == "bfloat16"
    assert args.bootstrap_samples == 10_000


def test_mapper_rank_is_frozen_to_k2() -> None:
    with pytest.raises(ValueError, match="k=2"):
        quality._validate_mapper_is_k2(argparse.Namespace(mapper_rank=4))


def test_freeze_task_cases_records_exact_ids_and_choice_prompts() -> None:
    records = [
        {"id": "row-0", "ctx": "alpha", "endings": ["one", "two", "three", "four"], "label": 1},
        {"id": "row-1", "ctx": "beta", "endings": ["red", "blue", "green", "gold"], "label": 3},
    ]

    cases = quality.freeze_task_cases("hellaswag", _pin(dataset_id="Rowan/hellaswag"), records, count=2)
    manifest = quality.cases_manifest(cases)

    assert [case["task"] for case in cases] == ["hellaswag", "hellaswag"]
    assert all(case["exact_id"].startswith("Rowan/hellaswag:validation:") for case in cases)
    assert all(case["content_hash"] in case["exact_id"] for case in cases)
    assert cases[0]["choice_labels"] == ["A", "B", "C", "D"]
    assert cases[0]["probe"] == " "
    assert "Answer:" in cases[0]["prompt"]
    assert manifest["case_count"] == 2
    assert manifest["ids_sha256"] == quality.stable_json_sha256([case["id"] for case in cases])


def test_freeze_cases_uses_pinned_dataset_arguments_without_importing_datasets() -> None:
    cfg = SimpleNamespace(
        data=SimpleNamespace(
            hellaswag=_pin(dataset_id="Rowan/hellaswag", text_key="ctx", id_key="ind"),
            piqa=_pin(dataset_id="nthngdy/piqa", text_key="goal", id_key=None),
            hellaswag_examples=1,
            piqa_examples=1,
        )
    )
    calls: list[tuple[str, str | None, str, str]] = []

    def loader(path: str, *, name: str | None, split: str, revision: str):
        calls.append((path, name, split, revision))
        if path == "Rowan/hellaswag":
            return [{"ind": 7, "ctx": "ctx", "endings": ["a", "b", "c", "d"], "label": "2"}]
        return [{"goal": "goal", "sol1": "x", "sol2": "y", "label": 0}]

    cases = quality.freeze_cases(cfg, dataset_loader=loader)

    assert calls == [
        ("Rowan/hellaswag", None, "validation", "0123456789abcdef"),
        ("nthngdy/piqa", None, "validation", "0123456789abcdef"),
    ]
    assert {case["task"] for case in cases} == {"hellaswag", "piqa"}
    assert [case["expected_choice"] for case in cases] == ["C", "A"]


def test_choice_token_ids_and_argmax_choice_are_single_token_greedy() -> None:
    torch = pytest.importorskip("torch")

    class Tok:
        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            assert add_special_tokens is False
            ids = {"A": 10, "B": 11, "C": 12, "D": 13}
            return [ids[text]]

    logits = torch.zeros((1, 20), dtype=torch.float32)
    logits[0, 11] = 1.0
    logits[0, 12] = 1.0

    ids = quality.choice_token_ids(Tok(), ["A", "B", "C", "D"])
    choice, scores = quality.argmax_choice(logits, ids)

    assert ids == {"A": 10, "B": 11, "C": 12, "D": 13}
    assert choice == "B"
    assert scores["B"] == pytest.approx(1.0)


def test_validate_residual_metadata_checks_base_feature_rank_and_oracle() -> None:
    metadata = {"base_mode": "ridge", "feature_mode": "source_base", "architecture": {"rank": 16}}

    quality.validate_residual_metadata(metadata, feature_mode="source_base", rank=16)

    with pytest.raises(ValueError, match="base_mode"):
        quality.validate_residual_metadata({**metadata, "base_mode": "direct"})
    with pytest.raises(ValueError, match="feature_mode"):
        quality.validate_residual_metadata(metadata, feature_mode="base")
    with pytest.raises(ValueError, match="rank"):
        quality.validate_residual_metadata(metadata, rank=8)
    with pytest.raises(ValueError, match="oracle_residual"):
        quality.validate_residual_metadata({**metadata, "feature_mode": "oracle_residual"})


def _result_row(case_id: str, task: str, expected: str, predictions: dict[str, str]) -> dict[str, object]:
    return {
        "schema_version": quality.RESULT_SCHEMA,
        "case_id": case_id,
        "task": task,
        "expected_choice": expected,
        "variants": {
            variant: {"predicted_choice": pred, "correct": pred == expected, "choice_logits": {pred: 1.0}}
            for variant, pred in predictions.items()
        },
    }


def test_score_rows_reports_paired_outputs_and_gap_recovery() -> None:
    rows = [
        _result_row("h1", "hellaswag", "A", {"native_8b": "B", "ridge_k2": "B", "residual": "A", "native_32b": "A"}),
        _result_row("h2", "hellaswag", "A", {"native_8b": "A", "ridge_k2": "A", "residual": "A", "native_32b": "A"}),
        _result_row("p1", "piqa", "B", {"native_8b": "A", "ridge_k2": "B", "residual": "B", "native_32b": "B"}),
    ]

    report = quality.score_rows(rows, bootstrap_samples=0)

    assert report["variants"] == ["native_8b", "ridge_k2", "residual", "native_32b"]
    assert report["overall"]["variants"]["native_8b"]["accuracy"] == pytest.approx(1 / 3)
    assert report["overall"]["variants"]["residual"]["accuracy"] == pytest.approx(1.0)
    assert report["overall"]["gap_recovery_vs_native_8b_to_32b"] == pytest.approx(1.0)
    assert report["overall"]["paired_accuracy_deltas"]["residual_minus_native_8b"]["estimate"] == pytest.approx(2 / 3)
    assert len(report["disagreements"]) == 2


def test_score_subcommand_writes_report_without_gpu(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    results = tmp_path / "results.jsonl"
    report = tmp_path / "report.json"
    row = _result_row("h1", "hellaswag", "A", {"native_8b": "A", "ridge_k2": "A", "residual": "A", "native_32b": "A"})
    results.write_text(json.dumps(row) + "\n", encoding="utf-8")

    assert quality.main(["score", "--results", str(results), "--report", str(report), "--bootstrap-samples", "0"]) == 0

    payload = json.loads(report.read_text(encoding="utf-8"))
    printed = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == quality.REPORT_SCHEMA
    assert printed["case_count"] == 1


def test_public_runner_source_does_not_import_direct_cache_controls() -> None:
    source = Path(quality.__file__).read_text(encoding="utf-8")

    assert "nearest_layer_copy" not in source
    assert "_require_exact_architecture" not in source
    assert '"direct"' not in quality.VARIANTS
