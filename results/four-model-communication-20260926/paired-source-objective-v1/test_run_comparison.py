from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("run_comparison_under_test", HERE / "run_comparison.py")
assert SPEC is not None and SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, str):
        path.write_text(value)
    else:
        path.write_text(json.dumps(value, sort_keys=True) + "\n")


def _retrieved(root: Path, *, version: int = 1) -> Path:
    for arm in RUNNER.ARMS:
        arm_root = root / f"evaluate-{arm}-v{version}"
        for name in ("evaluation-plan.json", "result.json", "DONE.json", "score.json"):
            _write(arm_root / name, {"arm": arm, "file": name})
        _write(arm_root / "raw-rows.jsonl", {"arm": arm, "row": 1})
        _write(root / f"evaluate-{arm}-v{version}.exit.json", {"arm": arm, "returncode": 0})
        _write(root / f"evaluate-{arm}-v{version}-release.json", {"arm": arm, "released": True})
    return root


def _binding(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }


def test_build_inputs_uses_exact_planned_layout_and_frozen_training(tmp_path: Path) -> None:
    root = _retrieved(tmp_path / "retrieved-evaluation-v1")
    frozen, evaluations, train_fit = RUNNER.build_inputs(root, run_version=1)

    assert set(frozen) == set(RUNNER.FROZEN_FILES)
    assert set(evaluations) == {"parent", "control", "sensitivity"}
    assert Path(evaluations["parent"]["evaluation_plan"]["path"]) == (
        root / "evaluate-parent-v1/evaluation-plan.json"
    ).resolve()
    assert Path(evaluations["sensitivity"]["exit"]["path"]) == (
        root / "evaluate-sensitivity-v1.exit.json"
    ).resolve()
    assert Path(evaluations["control"]["release"]["path"]) == (
        root / "evaluate-control-v1-release.json"
    ).resolve()
    assert Path(train_fit["control"]["training_rows"]["path"]).name == "training.jsonl"
    assert train_fit["sensitivity"]["prepared"] == train_fit["control"]["prepared"]
    for arm in RUNNER.ARMS:
        protocol = json.loads(Path(evaluations[arm]["protocol"]["path"]).read_text())
        assert protocol["arm"] == arm


def test_missing_retrieved_evidence_fails_closed(tmp_path: Path) -> None:
    root = _retrieved(tmp_path / "retrieved-evaluation-v1")
    (root / "evaluate-control-v1/score.json").unlink()
    with pytest.raises(RUNNER.RunnerError, match="missing comparison input"):
        RUNNER.build_inputs(root, run_version=1)


def test_historical_reference_must_reproduce_exact_fixed_ids(tmp_path: Path) -> None:
    reference = tmp_path / "reference.json"
    contract = tmp_path / "contract.json"
    _write(reference, {
        "cases": [{"case_id": "a", "native_valid": True}],
        "quality_certified": False,
        "promotion_allowed": False,
    })
    _write(contract, {
        "reference_score_sha256": _binding(reference)["sha256"],
        "frozen_native_valid_case_ids": ["different"] * 30,
    })
    with pytest.raises(RUNNER.RunnerError, match="fixed 30-case"):
        RUNNER._validate_reference({
            "decision_contract": _binding(contract),
            "reference_score": _binding(reference),
        })


def test_run_loads_real_frozen_modules_and_publishes_exclusively(tmp_path: Path) -> None:
    root = _retrieved(tmp_path / "retrieved-evaluation-v1")
    output = tmp_path / "comparison.json"
    observed: dict[str, Any] = {}

    def compare(scorer: Any, runtime_validate: Any, **kwargs: Any) -> dict[str, Any]:
        observed["scorer"] = Path(scorer.__file__).resolve()
        observed["runtime_validate"] = Path(runtime_validate.__file__).resolve()
        observed.update(kwargs)
        return {
            "schema": "paired-source-development-comparison/v1",
            "advance_larger_development": False,
            "quality_certified": False,
            "promotion_allowed": False,
        }

    result = RUNNER.run_comparison(root, output, run_version=1, compare_fn=compare)
    assert result == json.loads(output.read_text())
    assert observed["scorer"] == RUNNER.FROZEN_FILES["scorer"][0].resolve()
    assert observed["runtime_validate"] == RUNNER.FROZEN_FILES["runtime_validate"][0].resolve()
    assert set(observed["evaluations"]) == set(RUNNER.ARMS)
    assert set(observed["train_fit"]) == {"control", "sensitivity"}
    with pytest.raises(FileExistsError):
        RUNNER.run_comparison(root, output, run_version=1, compare_fn=compare)


def test_comparison_failure_does_not_publish_output(tmp_path: Path) -> None:
    root = _retrieved(tmp_path / "retrieved-evaluation-v1")
    output = tmp_path / "comparison.json"

    def fail(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("replay failed")

    with pytest.raises(RuntimeError, match="replay failed"):
        RUNNER.run_comparison(root, output, run_version=1, compare_fn=fail)
    assert not output.exists()


def test_main_routes_concrete_paths_and_prints_noncertification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "retrieved-evaluation-v1"
    output = tmp_path / "comparison.json"
    observed: dict[str, Any] = {}

    def fake_run(
        retrieved_root: Path, destination: Path, *, run_version: int,
    ) -> dict[str, Any]:
        observed.update(root=retrieved_root, output=destination, version=run_version)
        return {"advance_larger_development": True}

    monkeypatch.setattr(RUNNER, "run_comparison", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "run_comparison.py", "--retrieved-root", str(root), "--output", str(output),
    ])
    RUNNER.main()
    printed = json.loads(capsys.readouterr().out)
    assert observed == {"root": root, "output": output, "version": 2}
    assert printed["advance_larger_development"] is True
    assert printed["quality_certified"] is False
    assert printed["promotion_allowed"] is False


def test_v2_is_default_and_requires_8100_second_protocols(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _retrieved(tmp_path / "retrieved-evaluation-v2", version=2)
    _frozen, evaluations, _fit = RUNNER.build_inputs(root)
    assert all(
        Path(evaluations[arm]["evaluation_plan"]["path"]).parent.name
        == f"evaluate-{arm}-v2"
        for arm in RUNNER.ARMS
    )

    protocols: dict[str, tuple[Path, str, int]] = {}
    for arm in RUNNER.ARMS:
        source = json.loads(RUNNER.V2_PROTOCOLS[arm][0].read_text())
        if arm == "control":
            source["timeout_seconds"] = 2400
        path = tmp_path / f"evaluation-protocol-{arm}-v2.json"
        _write(path, source)
        record = _binding(path)
        protocols[arm] = (path, record["sha256"], record["bytes"])
    monkeypatch.setitem(RUNNER.PROTOCOLS, 2, protocols)
    with pytest.raises(RUNNER.RunnerError, match="control/v2 changed"):
        RUNNER.build_inputs(root)


def test_unknown_run_version_is_rejected_before_layout_use(tmp_path: Path) -> None:
    with pytest.raises(RUNNER.RunnerError, match="must be 1 or 2"):
        RUNNER.build_inputs(tmp_path, run_version=3)
