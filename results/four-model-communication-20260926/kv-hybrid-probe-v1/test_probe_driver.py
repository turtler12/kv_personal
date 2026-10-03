"""Fail-closed input and lifecycle checks; no model imports or GPU calls."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


spec = importlib.util.spec_from_file_location("hybrid_probe_driver_tested", Path(__file__).with_name("probe_driver.py"))
assert spec and spec.loader
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def protocol() -> dict:
    bindings = {
        "base_plan": (driver.BASE_ROOT / "plan-v4/plan.json", driver.BASE_PLAN_SHA),
        "base_review": (driver.BASE_ROOT / "plan-v4/launch-review.json", driver.BASE_REVIEW_SHA),
        "base_driver": (driver.BASE_ROOT / "code-v4/cuda_driver.py", driver.BASE_DRIVER_SHA),
        "source_manifest": (driver.BASE_ROOT / "cuda-v4/source/sources/manifest.json", driver.SOURCE_SHA),
        "previous_rows": (driver.BASE_ROOT / "cuda-v4/recipient/raw-rows.jsonl", driver.ROWS_SHA),
        "previous_score": (driver.BASE_ROOT / "cuda-v4/recipient/score.json", driver.SCORE_SHA),
    }
    value = {
        "schema": driver.SCHEMA, "cases": 8, "variants": ["original", "counterfactual"],
        "arms": list(driver.ARMS), "expected_rows": 80, "expected_executions": 240,
        "expected_native_captures": 16, "selection_rule": "first-two-lexical-per-category",
        "selection_after_prior_results": True, "training_allowed": False,
        "network_allowed": False, "quality_certified": False, "promotion_allowed": False,
        "baseline_token_logp_atol": .01, "baseline_preference_atol": .02,
        "baseline_generation_and_stop_exact": True,
        "bindings": {k: {"path": str(p), "sha256": s, "bytes": 1} for k, (p, s) in bindings.items()},
        "code_files": {n: {} for n in driver.CODE_FILES},
    }
    value["bindings"].update({name: {} for name in ("prerequisite_review", "prerequisite_release", "previous_exit", "previous_done")})
    return value


def test_protocol_requires_fixed_subset_and_diagnostic_scope() -> None:
    driver.validate_protocol(protocol())
    for key, bad in [("cases", 7), ("quality_certified", True), ("training_allowed", True),
                     ("baseline_token_logp_atol", .1), ("selection_after_prior_results", False)]:
        value = protocol()
        value[key] = bad
        with pytest.raises(ValueError):
            driver.validate_protocol(value)


def test_wrong_prerequisite_or_missing_code_rejected() -> None:
    value = protocol()
    value["bindings"]["previous_rows"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="prerequisite"):
        driver.validate_protocol(value)
    value = protocol()
    del value["code_files"]["hybrid_science.py"]
    with pytest.raises(ValueError, match="closure"):
        driver.validate_protocol(value)


def test_hash_and_size_both_required(tmp_path: Path) -> None:
    path = tmp_path / "input.json"
    path.write_text("{}\n")
    record = {"path": str(path), "sha256": driver.sha(path), "bytes": path.stat().st_size}
    assert driver.check_binding(record, require_remote=False) == path
    changed = copy.deepcopy(record)
    changed["bytes"] += 1
    with pytest.raises(ValueError, match="changed"):
        driver.check_binding(changed, require_remote=False)
    path.write_text("[]\n")
    with pytest.raises(ValueError, match="changed"):
        driver.check_binding(record, require_remote=False)


def test_bindings_cannot_escape_approved_root_or_use_symlinks(tmp_path: Path) -> None:
    path = tmp_path / "file"
    path.write_text("a")
    record = {"path": str(path), "sha256": driver.sha(path), "bytes": 1}
    with pytest.raises(ValueError, match="approved"):
        driver.check_binding(record)
    link = tmp_path / "link"
    link.symlink_to(path)
    record["path"] = str(link)
    with pytest.raises(ValueError, match="regular"):
        driver.check_binding(record, require_remote=False)


def test_durable_records_cannot_overwrite_evidence(tmp_path: Path) -> None:
    path = tmp_path / "DONE.json"
    driver.write_new(path, {"value": 1})
    with pytest.raises(FileExistsError):
        driver.write_new(path, {"value": 2})
    assert json.loads(path.read_text()) == {"value": 1}


def test_reject_existing_output_before_imports(tmp_path: Path) -> None:
    assert "reviewed_cuda_driver" not in sys.modules
    with pytest.raises(ValueError, match="output"):
        driver.run(tmp_path / "no-protocol", tmp_path / "no-review", tmp_path)
    assert "reviewed_cuda_driver" not in sys.modules


def test_import_name_collision_rejected(tmp_path: Path) -> None:
    path = tmp_path / "fake.py"
    path.write_text("raise RuntimeError('must not execute')\n")
    with pytest.raises(ValueError, match="already loaded"):
        driver.load("sys", path)


@pytest.mark.parametrize("score_fails", [False, True])
def test_run_requires_complete_scoring_before_done(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, score_fails: bool) -> None:
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    output = tmp_path / "kv-hybrid-probe-v1" / "cuda-v1"
    previous = tmp_path / "previous.jsonl"
    previous.write_text("{}\n" * 384)
    previous_score = tmp_path / "previous-score.json"
    previous_score.write_text("{}")
    proto = protocol()
    for name in ("base_driver", "base_plan", "base_review"):
        proto["bindings"][name]["path"] = str(tmp_path / name)
    proto["bindings"]["previous_rows"]["path"] = str(previous)
    proto["bindings"]["previous_score"]["path"] = str(previous_score)
    for name in ("hybrid_science.py", "hybrid_score.py"):
        proto["code_files"][name] = {"path": str(tmp_path / name)}
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text("{}")
    monkeypatch.setattr(driver, "validate_files", lambda *_: proto)
    calls: list[str] = []
    lock = SimpleNamespace(close=lambda: calls.append("lock_closed"))
    original = SimpleNamespace(
        _acquire_lock=lambda *_: lock,
        load_bound_helpers=lambda *_: {"scorer": None},
        load_frozen_core=lambda *_: {},
        _load_bound_modules=lambda *_: {},
    )
    device = SimpleNamespace(
        admission=lambda *_args, **_kwargs: {},
        configure_torch=lambda *_: {},
        cleanup=lambda *_args, **_kwargs: calls.append("final_cleanup") or {"allocated_bytes": 0},
    )
    api = SimpleNamespace(read_bundle=lambda *_: ({}, {}, {}))
    base = SimpleNamespace(
        _validated_context=lambda *_: (api, {"plan_sha256": "base", "bindings": {}}, {}, original, device),
        _require_completed_source=lambda *_: {"manifest_sha256": "source"},
        _additive_module=lambda *_: None,
    )

    def science(*args: object) -> dict:
        (output / "raw-rows.jsonl").write_text("{}\n" * 80)
        for name in ("cuda-runtime-evidence.jsonl", "cuda-memory.jsonl"):
            (output / name).write_text("{}\n")
        cases = [f"case-{i}" for i in range(8)]
        (output / "case-evidence").mkdir()
        case_records = []
        for case in cases:
            path = output / "case-evidence" / (case + ".json")
            path.write_text("{}")
            case_records.append({"path": str(path), "sha256": driver.sha(path), "bytes": 2})
        return {"schema": "kv-hybrid-science-result/v1", "physical_rows": 80,
                "raw_rows": str((output / "raw-rows.jsonl").resolve()),
                "raw_rows_sha256": driver.sha(output / "raw-rows.jsonl"),
                "case_ids": cases, "case_evidence_files": case_records}

    def score(rows: list, historical: list, *_: object) -> dict:
        assert len(rows) == 80 and len(historical) == 384
        assert not (output / "DONE.json").exists()
        calls.append("score")
        if score_fails:
            raise ValueError("scientific validation failed")
        return {"schema": "kv-hybrid-probe-report/v1", "quality_certified": False,
                "promotion_allowed": False, "training_allowed": False}

    modules = {"reviewed_cuda_driver": base,
               "hybrid_science": SimpleNamespace(run_probe=science),
               "hybrid_score": SimpleNamespace(score_probe=score)}
    monkeypatch.delitem(sys.modules, "hybrid_score", raising=False)
    monkeypatch.setattr(driver, "load", lambda name, _path: modules[name])
    if score_fails:
        with pytest.raises(ValueError, match="validation failed"):
            driver.run(protocol_path, tmp_path / "review.json", output)
        assert (output / "FAILED.json").exists()
        assert not (output / "DONE.json").exists()
        assert calls == ["score", "lock_closed"]
    else:
        driver.run(protocol_path, tmp_path / "review.json", output)
        assert calls == ["score", "final_cleanup", "lock_closed"]
        done = json.loads((output / "DONE.json").read_text())
        assert done["score_sha256"] == driver.sha(output / "score.json")
        assert done["raw_rows_sha256"] == driver.sha(output / "raw-rows.jsonl")
        assert done["training_allowed"] is False
        assert len(done["runtime_evidence_files"]) == 2
        assert all(r["sha256"] == driver.sha(Path(r["path"])) for r in done["runtime_evidence_files"])
