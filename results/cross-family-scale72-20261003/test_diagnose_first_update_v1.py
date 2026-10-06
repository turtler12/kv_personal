from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest
import torch


SCRIPT = Path(__file__).with_name("diagnose_first_update_v1.py")
SPEC = importlib.util.spec_from_file_location("diagnose_first_update_v1", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
diagnostic = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = diagnostic
SPEC.loader.exec_module(diagnostic)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def test_tensor_summary_and_comparison_report_layer_errors() -> None:
    left = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]])
    right = left.clone()
    right[1, 0, 1] += 2.0
    summary = diagnostic.tensor_summary(left)
    comparison = diagnostic.compare_tensors(left, right)
    assert summary["finite"] is True
    assert len(summary["per_layer_l2"]) == 2
    assert comparison["exact"] is False
    assert comparison["different_elements"] == 1
    assert comparison["per_layer_max_absolute_error"] == [0.0, 2.0]
    assert comparison["per_layer_l2_error"] == [0.0, 2.0]


def _trial(root: Path, trial: str, offset: float) -> None:
    trial_root = root / trial
    trial_root.mkdir()
    groups = {
        group: {
            name: torch.full((2, 2, 2), offset + index, dtype=torch.float32)
            for index, name in enumerate(diagnostic.PARAMETERS)
        }
        for group in ("pre_update", *diagnostic.TENSOR_GROUPS)
    }
    scratch = trial_root / "private-scratch.pt"
    torch.save(groups, scratch)
    summaries = {
        group: {name: diagnostic.tensor_summary(tensor) for name, tensor in values.items()}
        for group, values in groups.items()
    }
    result = {
        "trial": trial,
        "campaign_runtime": diagnostic.TRIALS[trial][0],
        "source_version": diagnostic.TRIALS[trial][1],
        "metrics": {"loss": offset, "ce": offset, "mse": offset, "gradient_norm": offset},
        "summaries": summaries,
        "bindings": {"scratch_sha256": digest(scratch)},
    }
    write(trial_root / "result.json", result)
    write(
        trial_root / "DONE.json",
        {
            "trial": trial,
            "result_sha256": digest(trial_root / "result.json"),
            "scratch_sha256": digest(scratch),
        },
    )


def test_aggregate_compares_pairs_and_retains_private_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    output = root / "first-update-diagnostic-v1"
    output.mkdir(parents=True)
    monkeypatch.setattr(diagnostic, "ROOT", root)
    for trial, offset in (("A1", 1.0), ("A2", 1.0), ("B1", 1.5), ("B2", 1.5)):
        _trial(output, trial, offset)
    diagnostic.aggregate(root, output)
    artifact = json.loads((output / "aggregate.json").read_text())
    assert artifact["tensor_comparisons"]["within_A"]["raw_gradient"]["down"]["exact"]
    assert not artifact["tensor_comparisons"]["cross_A1_B1"]["raw_gradient"]["down"]["exact"]
    assert artifact["private_scratch_retained_on_original_host"]
    assert all((output / trial / "private-scratch.pt").is_file() for trial in diagnostic.TRIALS)
    assert json.loads((output / "DONE.json").read_text())["private_scratch_retained"] is True


def test_aggregate_rejects_nonfinite_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    output = root / "first-update-diagnostic-v1"
    output.mkdir(parents=True)
    monkeypatch.setattr(diagnostic, "ROOT", root)
    for trial in diagnostic.TRIALS:
        _trial(output, trial, 1.0)
    path = output / "A1/result.json"
    result = json.loads(path.read_text())
    result["summaries"]["raw_gradient"]["down"]["finite"] = False
    write(path, result)
    done_path = output / "A1/DONE.json"
    done = json.loads(done_path.read_text())
    done["result_sha256"] = digest(path)
    write(done_path, done)
    with pytest.raises(ValueError, match="nonfinite"):
        diagnostic.aggregate(root, output)


@pytest.mark.parametrize("replacement, message", [(float("nan"), "nonfinite actual"), (9.0, "summary differs")])
def test_aggregate_rechecks_actual_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replacement: float, message: str
) -> None:
    root = tmp_path / "root"
    output = root / "first-update-diagnostic-v1"
    output.mkdir(parents=True)
    monkeypatch.setattr(diagnostic, "ROOT", root)
    for trial in diagnostic.TRIALS:
        _trial(output, trial, 1.0)
    trial_root = output / "A1"
    scratch_path = trial_root / "private-scratch.pt"
    scratch = torch.load(scratch_path, weights_only=True)
    scratch["raw_gradient"]["up"][0, 0, 0] = replacement
    torch.save(scratch, scratch_path)
    result_path = trial_root / "result.json"
    result = json.loads(result_path.read_text())
    result["bindings"]["scratch_sha256"] = digest(scratch_path)
    write(result_path, result)
    done_path = trial_root / "DONE.json"
    done = json.loads(done_path.read_text())
    done.update(result_sha256=digest(result_path), scratch_sha256=digest(scratch_path))
    write(done_path, done)
    with pytest.raises(ValueError, match=message):
        diagnostic.aggregate(root, output)
    assert not (output / "DONE.json").exists()
