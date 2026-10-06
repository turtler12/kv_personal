from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("validate_lower_lr_adaptation_development_v2.py")


def module() -> Any:
    spec = importlib.util.spec_from_file_location("lower_lr_validator_tested", SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def selection_fixture(tmp_path: Path) -> tuple[Any, dict[str, Path], dict[str, Any]]:
    value = module()
    paths = value._paths(tmp_path)
    checkpoint_hashes, candidates = {}, []
    parent_rows = [{
        "case": f"question-{index:03d}", "bucket": 128, "gold": "yes",
        "counterfactual_gold": "no", "source_tokens": 150,
        "target_prefix_tokens": 128, "suffix_tokens": 15,
    } for index in range(512)]
    parent_path = paths["parent"] / "development/selection-step-00000.jsonl"
    parent_path.parent.mkdir(parents=True, exist_ok=True)
    parent_path.write_text("".join(json.dumps(row) + "\n" for row in parent_rows))
    for index, step in enumerate(value.STEPS):
        stem = f"selection-step-{step:05d}"
        correct_count = 300 + index
        rows = [{
            **row, "arm": "mapped", "answer": "yes" if number < correct_count else "no",
            "terminated": True, "correct": number < correct_count,
            "gold_first_token_nll": float(5 - index),
        } for number, row in enumerate(parent_rows)]
        rows_path = paths["evaluation"] / "development" / f"{stem}.jsonl"
        rows_path.parent.mkdir(parents=True, exist_ok=True)
        rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        arm = {"count": 512, "correct": correct_count, "accuracy": correct_count / 512,
               "mean_gold_first_token_nll": float(5 - index)}
        write(paths["evaluation"] / "development" / f"{stem}.summary.json",
              {"validation_errors": [], "arms": {"mapped": arm}, "by_arm": {"mapped": arm}})
        digest = f"{index + 1:064x}"
        checkpoint_hashes[f"step-{step:05d}.pt"] = digest
        candidates.append({
            "step": step, "checkpoint": f"/remote/step-{step:05d}.pt",
            "checkpoint_sha256": digest, "accuracy": correct_count / 512,
            "mean_gold_first_token_nll": float(5 - index), "validation_errors": [],
        })
    write(paths["selection"], {
        "rule": "highest development exact-answer accuracy, then lower first-token NLL, then earliest step",
        **candidates[-1], "candidates": candidates,
    })
    return value, paths, {"checkpoint_sha256": checkpoint_hashes}


def test_selection_recomputes_all_2560_rows(tmp_path: Path) -> None:
    value, paths, done = selection_fixture(tmp_path)
    selection, products = value._validate_selection(paths, done)
    assert selection["step"] == 128 and len(products) == 10


def test_selection_rejects_correctness_tamper(tmp_path: Path) -> None:
    value, paths, done = selection_fixture(tmp_path)
    path = paths["evaluation"] / "development/selection-step-00064.jsonl"
    rows = value.jsonl(path)
    rows[0]["correct"] = not rows[0]["correct"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="selection correctness differs"):
        value._validate_selection(paths, done)


def test_real_completed_lower_lr_training_metadata_passes() -> None:
    value = module()
    config, done = value._validate_training(value._paths(value.DEFAULT_EVIDENCE))
    assert config["candidate"] == "length-adaptation-v2"
    assert config["lr"] == 3.75e-6 and done["updates"] == 128


def test_real_predecessor_rejection_is_bound() -> None:
    value = module()
    result = value._validate_predecessor(value._paths(value.DEFAULT_EVIDENCE))
    assert result["audit"] == value.PREDECESSOR_AUDIT_SHA256


def test_predecessor_hash_pin_rejects_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    value = module()
    monkeypatch.setattr(value, "PREDECESSOR_AUDIT_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="predecessor rejection differs"):
        value._validate_predecessor(value._paths(value.DEFAULT_EVIDENCE))


def test_failed_evaluation_v2_admission_is_strictly_bound() -> None:
    value = module()
    result = value._validate_failed_v2_admission(value._paths(value.DEFAULT_EVIDENCE))
    assert result["gpu_evaluation_started"] is False
    assert result["source_manifest"] == value.sha(
        value._paths(value.DEFAULT_EVIDENCE)["failed_v2_root"]
        / "length-adaptation-evaluation-src-v2/deployment-manifest.json"
    )


def test_failed_evaluation_v2_manifest_pin_rejects_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    monkeypatch.setitem(paths, "failed_v2_manifest", tmp_path / "manifest.json")
    manifest = value.read(value._paths(value.DEFAULT_EVIDENCE)["failed_v2_manifest"])
    manifest["files"][0]["sha256"] = "0" * 64
    write(paths["failed_v2_manifest"], manifest)
    with pytest.raises(ValueError, match="artifact differs"):
        value._validate_failed_v2_admission(paths)


def test_scope_distinguishes_unadapted_and_adapted_selection() -> None:
    value = module()
    coverage = [{"step": 1, "assigned_length": 1024}, {"step": 2, "assigned_length": 8192}]
    assert value._selection_scope(0, coverage)[:2] == (False, [])
    assert value._selection_scope(2, coverage)[:2] == (True, [1024, 8192])
