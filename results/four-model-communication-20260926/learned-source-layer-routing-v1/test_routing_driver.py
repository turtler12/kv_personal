"""CPU-only closure, lifecycle, and cleanup tests for routing_driver."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import traceback
import weakref
from types import SimpleNamespace
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("routing_driver_tested", HERE / "routing_driver.py")
assert SPEC is not None and SPEC.loader is not None
D = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(D)


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": D.sha256(path)}


def write(path: Path, value: Any) -> Path:
    path.write_text(json.dumps(value))
    return path


def setup_protocol(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], Path]:
    generic = write(tmp_path / "generic.json", {})
    prepared = json.loads((HERE / "prepared-v4.json").read_text())
    prepared_path = write(tmp_path / "prepared.json", prepared)
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"parent")
    stages = tmp_path / "runtime_stages.py"
    stages.write_text("# exact frozen stages")
    monkeypatch.setattr(D, "PARENT_SHA256", D.sha256(parent))
    monkeypatch.setattr(D, "PARENT_BYTES", parent.stat().st_size)
    monkeypatch.setattr(D, "RUNTIME_STAGES_SHA256", D.sha256(stages))
    monkeypatch.setattr(D, "RUNTIME_STAGES_BYTES", stages.stat().st_size)
    base = {name: binding(generic) for name in D.BASE}
    monkeypatch.setattr(D, "BASE", base)

    capture_protocol = write(tmp_path / "capture-protocol.json", {
        "output": str(D.ROOT / "capture-v2"), "case_count": 64,
        "capture_count": 128, "raw_source_bytes": 17_570_267_136,
    })
    capture_manifest = write(tmp_path / "capture-manifest.json", {"captures": []})
    capture_result = write(tmp_path / "capture-result.json", {
        "case_count": 64, "capture_count": 128, "raw_content_bytes": 17_570_267_136,
        "manifest": binding(capture_manifest), "training_performed": False,
        "recipient_model_loaded": False, "quality_certified": False,
        "final_cleanup": {"allocated_after_cublas_clear": 0, "reserved_after_cleanup": 0},
    })
    source_pid, monitor_pid = 1234, 5678
    capture_done = write(tmp_path / "capture-DONE.json", {
        "pid": source_pid, "result_sha256": D.sha256(capture_result),
        "protocol_sha256": D.sha256(capture_protocol), "quality_certified": False,
    })
    capture_exit = write(tmp_path / "capture-exit.json", {
        "pid": source_pid, "monitor_pid": monitor_pid, "returncode": 0,
        "driver_running": False, "error": None,
        "protocol_sha256": D.sha256(capture_protocol),
    })
    capture_release = write(tmp_path / "capture-release.json", {
        "schema": "learned-source-layer-routing-capture-release/v2",
        "capture_protocol_sha256": D.sha256(capture_protocol),
        "source_pid": source_pid, "monitor_pid": monitor_pid,
        "source_exit_returncode": 0, "driver_running": False,
        "source_process_absent": True, "monitor_process_absent": True,
        "allocated_after_cublas_clear": 0, "reserved_after_cleanup": 0,
        "strict_zero_cleanup": True, "gpu_lane_released": True,
        "lock_device": 64_769, "lock_inode": 19_190_451, "lock_free": True,
        "quality_certified": False, "evidence_unix": 1.0,
    })
    decision = write(tmp_path / "decision.json", {
        "schema": "learned-source-layer-routing-decision-contract/v1", "status": "FROZEN",
        "defined_before_outcome_inspection": True,
        "prepared_binding": {"prepared_sha256": D.PREPARED_SHA256},
        "lifecycle": {"quality_certified": False, "promotion_allowed": False,
                      "dev_evaluation_allowed": False, "heldout_evaluation_allowed": False},
    })
    code = {name: binding(HERE / "routing_driver.py") for name in D.CODE_KEYS}
    code["runtime_stages"] = binding(stages)
    inputs = {
        "prepared": binding(prepared_path), "capture_manifest": binding(capture_manifest),
        "capture_protocol": binding(capture_protocol), "capture_result": binding(capture_result),
        "capture_done": binding(capture_done), "capture_exit": binding(capture_exit),
        "capture_release": binding(capture_release), "parent_checkpoint": binding(parent),
        "decision_contract": binding(decision), "study_plan": binding(generic),
    }
    protocol = {
        "schema": D.SCHEMA, "output": str(D.ROOT / "newrun-v3"),
        "seed": 2_026_093_001, "timeout_seconds": 3_600,
        "expected_recipient_forwards": 2_832, "quality_certified": False,
        "promotion_allowed": False, "training_allowed": True,
        "resource_limits": D.RESOURCE_LIMITS, "storage": D.STORAGE,
        "code": code, "inputs": inputs, "base": base,
    }
    protocol_path = write(tmp_path / "protocol.json", protocol)
    monkeypatch.setattr(D.os, "kill", lambda *_args: (_ for _ in ()).throw(ProcessLookupError()))
    return protocol, protocol_path


def test_validate_binds_complete_closure_and_source_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    protocol, path = setup_protocol(tmp_path, monkeypatch)
    assert D.validate(path) == protocol
    assert "torch" not in sys.modules or sys.modules["torch"] is not None


@pytest.mark.parametrize(
    ("artifact", "field", "value"),
    (
        ("capture_release", "strict_zero_cleanup", False),
        ("capture_release", "source_process_absent", False),
        ("capture_release", "lock_inode", 0),
        ("capture_exit", "driver_running", True),
        ("capture_result", "capture_count", 127),
    ),
)
def test_source_completion_mutations_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    artifact: str, field: str, value: object,
) -> None:
    protocol, path = setup_protocol(tmp_path, monkeypatch)
    target = Path(protocol["inputs"][artifact]["path"])
    body = json.loads(target.read_text())
    body[field] = value
    target.write_text(json.dumps(body))
    protocol["inputs"][artifact] = binding(target)
    path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError):
        D.validate(path)


def test_live_capture_pid_prevents_recipient_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _protocol, path = setup_protocol(tmp_path, monkeypatch)
    monkeypatch.setattr(D.os, "kill", lambda *_args: None)
    with pytest.raises(ValueError, match="still active"):
        D.validate(path)


def test_runtime_plan_is_isolated_and_binds_parent_protocol_and_decision() -> None:
    original = {
        "plan_sha256": "old", "training_allowed": False,
        "bindings": {"checkpoint": {"path": "old"}, "protocol": {"path": "old"}},
    }
    protocol = {
        "inputs": {
            "parent_checkpoint": {"path": "parent", "bytes": 1, "sha256": "p"},
            "decision_contract": {"path": "decision", "bytes": 2, "sha256": "d"},
        }
    }
    protocol_binding = {"path": "protocol", "bytes": 3, "sha256": "x"}
    active = D.runtime_plan(protocol, original, protocol_binding)
    assert active["bindings"]["checkpoint"] == protocol["inputs"]["parent_checkpoint"]
    assert active["bindings"]["protocol"] == protocol_binding
    assert active["bindings"]["routing_decision_contract"] == protocol["inputs"]["decision_contract"]
    assert active["training_allowed"] is True
    assert active["paired_source_training"]["expected_recipient_forwards"] == 2_832
    assert original["bindings"]["checkpoint"] == {"path": "old"}
    body = {key: value for key, value in active.items() if key != "plan_sha256"}
    assert active["plan_sha256"] == D.canonical_sha256(body)


def test_validate_only_uses_context_without_importing_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    protocol_path = write(tmp_path / "protocol.json", {})
    protocol = {"code": {"base_capture_driver": {"path": "boundary"}}}
    boundary = SimpleNamespace(context=lambda _protocol: (
        None, {"bindings": {}}, SimpleNamespace(), SimpleNamespace()
    ))
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(D, "validate", lambda *_args: protocol)
    monkeypatch.setattr(D, "check", lambda record: Path(record["path"]))
    monkeypatch.setattr(D, "load", lambda *_args: boundary)
    monkeypatch.setattr(D, "validate_runtime_stage_binding", lambda *_args: None)
    monkeypatch.setattr(sys, "argv", [
        "routing_driver.py", "--protocol", str(protocol_path), "--validate-only",
    ])
    D.main()
    output = json.loads(capsys.readouterr().out)
    assert output["torch_imported"] is False
    assert output["gpu_started"] is False


def test_execute_loads_bound_modules_and_calls_exact_execution_interface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: dict[str, Any] = {}
    fake_torch = SimpleNamespace(set_num_threads=lambda value: observed.update(threads=value),
                                 manual_seed=lambda value: observed.update(seed=value))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    runtime_cache = object()
    monkeypatch.setitem(sys.modules, "runtime_cache", runtime_cache)
    paths = {name: {"path": name} for name in D.CODE_KEYS}
    inputs = {
        "prepared": {"path": str(write(tmp_path / "prepared.json", {"prepared_sha256": D.PREPARED_SHA256}))},
        "capture_manifest": {"path": str(write(tmp_path / "manifest.json", {}))},
        "parent_checkpoint": {"path": "parent", "bytes": D.PARENT_BYTES, "sha256": D.PARENT_SHA256},
    }
    protocol = {"code": paths, "inputs": inputs}
    modules = {name: object() for name in (
        "routing_recipient", "routing_stage", "routing_adapter", "routing_train",
        "routing_diagnostic", "routing_capture", "routing", "coverage_stage",
        "pair_train", "pair_capture", "runtime_stages",
    )}

    def run(*args):
        observed.update(output=args[0], plan=args[1], core=args[2], device=args[3],
                        pilot=args[4], prepared=args[5], manifest=args[6],
                        parent=args[7], modules=args[8])
        return {"schema": "learned-source-layer-routing-recipient-study/v1",
                "prepared_sha256": D.PREPARED_SHA256,
                "forward_audit": {"forward_calls": 2_832},
                "quality_certified": False, "promotion_allowed": False}

    execution = SimpleNamespace(run_recipient_study=run)
    modules["routing_execution"] = execution
    pilot = object()

    def fake_load(name, _path):
        return pilot if name == "pair_pilot_runtime" else modules[name]

    monkeypatch.setattr(D, "load", fake_load)
    monkeypatch.setattr(D, "check", lambda record: Path(record["path"]))
    monkeypatch.setattr(D, "validate_runtime_stage_binding", lambda *_args: None)
    core = {name: object() for name in (
        "mesh_campaign", "mesh_rendering", "mesh_adapter", "mesh_architectures",
    )}
    original = SimpleNamespace(load_frozen_core=lambda _plan: core,
                               load_bound_helpers=lambda _plan: None)
    device = SimpleNamespace(configure_torch=lambda _plan: observed.update(configured=True))
    active_plan = {"plan_sha256": "active"}
    result = D.execute(protocol, {"plan_sha256": "base"}, active_plan,
                       original, device, tmp_path)
    assert result["forward_audit"]["forward_calls"] == 2_832
    assert observed["configured"] is True and observed["threads"] == 8
    assert observed["seed"] == 2_026_093_001
    assert observed["plan"] is active_plan
    assert observed["parent"] == inputs["parent_checkpoint"]
    assert observed["modules"]["runtime_cache"] is runtime_cache
    assert observed["core"]["coverage_stage"] is modules["coverage_stage"]


def test_main_preserves_primary_and_cleanup_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "newrun-v3"
    protocol = {
        "output": str(output), "storage": D.STORAGE,
        "code": {"base_capture_driver": {"path": "boundary"}},
        "inputs": {"parent_checkpoint": {}, "decision_contract": {}},
    }
    protocol_path = write(tmp_path / "protocol.json", protocol)
    review_path = write(tmp_path / "review.json", {})
    plan = {"bindings": {}, "plan_sha256": "base"}

    class Lock:
        closed = False

        def close(self):
            self.closed = True

    lock = Lock()
    original = SimpleNamespace(_acquire_lock=lambda _plan: lock)
    device = SimpleNamespace(
        admission=lambda *_args, **_kwargs: {},
        cleanup=lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("cleanup failed")),
    )
    boundary = SimpleNamespace(context=lambda _protocol: (None, plan, original, device))
    monkeypatch.setattr(D, "validate", lambda *_args: protocol)
    monkeypatch.setattr(D, "load", lambda *_args: boundary)
    monkeypatch.setattr(D, "check", lambda record: Path(record["path"]))
    monkeypatch.setattr(D, "validate_runtime_stage_binding", lambda *_args: None)
    monkeypatch.setattr(D, "storage_admission", lambda *_args: {})
    monkeypatch.setattr(D, "runtime_plan", lambda *_args: plan)
    class PrimaryFailure(RuntimeError):
        pass

    def authoritative_primary_origin(*_args):
        raise PrimaryFailure("primary failed")

    monkeypatch.setattr(D, "execute", authoritative_primary_origin)
    monkeypatch.setattr(sys, "argv", ["routing_driver.py", "--protocol", str(protocol_path),
                                     "--review", str(review_path)])
    with pytest.raises(PrimaryFailure, match="primary failed") as captured:
        D.main()
    frames = traceback.extract_tb(captured.value.__traceback__)
    assert any(frame.name == "authoritative_primary_origin" for frame in frames)
    assert isinstance(captured.value.__cause__, RuntimeError)
    assert str(captured.value.__cause__) == "cleanup failed"
    failed = json.loads((output / "FAILED.json").read_text())
    assert failed["type"] == "PrimaryFailure"
    assert failed["error"] == "primary failed"
    assert failed["cleanup_failure"] == {"type": "RuntimeError", "error": "cleanup failed"}
    assert "authoritative_primary_origin" in failed["primary_traceback"]
    assert failed["quality_certified"] is False
    assert failed["promotion_allowed"] is False
    assert lock.closed is True


def test_exception_frames_release_model_like_objects_without_losing_trace():
    references = []
    class ModelLike:
        pass
    def failing_model_boundary():
        model = ModelLike()
        references.append(weakref.ref(model))
        raise ValueError("model failed")
    try:
        failing_model_boundary()
    except ValueError as failure:
        assert references[0]() is not None
        D.clear_exception_frames(failure)
        assert references[0]() is None
        assert any(frame.name == "failing_model_boundary" for frame in traceback.extract_tb(failure.__traceback__))
