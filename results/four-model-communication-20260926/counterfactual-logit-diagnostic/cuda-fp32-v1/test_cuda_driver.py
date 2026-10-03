from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from collections.abc import Iterator
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
DRIVER_PATH = HERE / "cuda_driver.py"


def _load_driver() -> ModuleType:
    spec = importlib.util.spec_from_file_location("test_counterfactual_cuda_driver", DRIVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def driver() -> Iterator[ModuleType]:
    module = _load_driver()
    yield module
    sys.modules.pop("test_counterfactual_cuda_driver", None)
    sys.modules.pop("cuda_device", None)
    sys.modules.pop("cuda_stages", None)
    sys.modules.pop("runtime_stages", None)


def _module(name: str, **values: Any) -> ModuleType:
    module = ModuleType(name)
    for key, value in values.items():
        setattr(module, key, value)
    return module


def _json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def _source_evidence(output: Path, plan_sha: str, pid: int = 7001) -> dict[str, Any]:
    source = output / "source"
    manifest = source / "sources/manifest.json"
    _json(manifest, {"plan_sha256": plan_sha, "cases": {"case-a": {}}})
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    result = {
        "manifest": str(manifest.resolve()),
        "manifest_sha256": manifest_sha,
        "driver": {"stage": "source", "pid": pid, "plan_sha256": plan_sha},
    }
    _json(source / "result.json", result)
    exit_record = {
        "schema": "counterfactual-logit-stage-exit/v1",
        "stage": "source",
        "pid": pid,
        "started_unix": 1.0,
        "finished_unix": 2.0,
        "exit_code": 0,
        "log_path": str((output / "stage-source.log").resolve()),
        "output_path": str(source.resolve()),
        "plan_sha256": plan_sha,
    }
    _json(output / "stage-source-result.json", exit_record)
    result_sha = hashlib.sha256(
        (json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n").encode()
    ).hexdigest()
    _json(output / "source-DONE.json", {**exit_record, "result_sha256": result_sha})
    return result


def test_import_surface_is_stdlib_only() -> None:
    tree = ast.parse(DRIVER_PATH.read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {
        "__future__",
        "argparse",
        "hashlib",
        "importlib",
        "json",
        "os",
        "pathlib",
        "shutil",
        "subprocess",
        "sys",
        "time",
        "types",
        "typing",
    }
    assert "torch" not in imported
    assert "transformers" not in imported


def test_evidence_writer_never_replaces_existing_file(
    driver: ModuleType, tmp_path: Path
) -> None:
    path = tmp_path / "DONE.json"
    path.write_text('{"original": true}\n')
    with pytest.raises(FileExistsError):
        driver._write_new(path, {"original": False})
    assert path.read_text() == '{"original": true}\n'


def test_context_validates_review_then_configures_environment(
    driver: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    plan = {
        "plan_sha256": "plan",
        "additive_files": {"cuda_driver.py": {"path": str(DRIVER_PATH)}},
    }
    original = _module("original")

    plan_api = _module(
        "plan_api",
        validate_plan=lambda path, **kw: (
            calls.append(f"validate:{kw}"),
            plan,
        )[1],
        validate_review=lambda value, path: (
            calls.append("review"),
            {"decision": "approved"},
        )[1],
        load_driver=lambda value: (calls.append("load_driver"), original)[1],
    )
    device = _module(
        "device",
        configure_environment=lambda value: calls.append("configure_environment"),
    )
    monkeypatch.setattr(driver, "_plan_api", lambda: plan_api)
    monkeypatch.setattr(driver, "_additive_module", lambda value, name: device)

    returned = driver._validated_context(tmp_path / "plan", tmp_path / "review")
    assert returned[1] is plan
    assert calls == [
        "validate:{'verify_models': True, 'verify_environment': True}",
        "review",
        "load_driver",
        "configure_environment",
    ]


def test_internal_stage_gates_before_helper_and_torch_imports(
    driver: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    plan = {
        "plan_sha256": "plan-sha",
        "bindings": {},
        "additive_files": {},
    }
    runtime_stages = _module("runtime_stages")
    original = _module(
        "original",
        _validate_lock_fd=lambda value, fd: (
            calls.append("lock"),
            {"fd": fd, "device": 1, "inode": 2},
        )[1],
        load_bound_helpers=lambda value: (
            calls.append("helpers"),
            {"scorer": object()},
        )[1],
        load_frozen_core=lambda value: (calls.append("core"), {"core": object()})[1],
        _load_bound_modules=lambda names, records: (
            calls.append("frozen_stages"),
            {"runtime_stages": runtime_stages},
        )[1],
    )
    device = _module(
        "device",
        admission=lambda value, output, allow_self=False: (
            calls.append(f"admission:{allow_self}"),
            {"ok": True},
        )[1],
        configure_torch=lambda value: (calls.append("torch"), {"ok": True})[1],
    )
    plan_api = _module(
        "plan_api",
        read_bundle=lambda value, scorer: (
            calls.append("bundle"),
            ({}, {}, {}),
        )[1],
    )
    cuda_stages = _module(
        "cuda_stages",
        run_stage=lambda stage, output, value, core, bundle: (
            calls.append(f"run:{stage}"),
            {"physical_rows": 64},
        )[1],
    )
    monkeypatch.setattr(
        driver,
        "_validated_context",
        lambda plan_path, review_path: (plan_api, plan, {}, original, device),
    )
    monkeypatch.setattr(driver, "_additive_module", lambda value, name: cuda_stages)
    sys.modules["runtime_stages"] = runtime_stages

    result = driver.run_internal_stage(
        "source",
        plan_path=tmp_path / "plan.json",
        review_path=tmp_path / "review.json",
        output=tmp_path / "source",
        lock_fd=9,
    )

    assert calls == [
        "lock",
        "admission:False",
        "torch",
        "helpers",
        "core",
        "bundle",
        "frozen_stages",
        "run:source",
    ]
    assert result["driver"] == {
        "stage": "source",
        "pid": driver.os.getpid(),
        "plan_sha256": "plan-sha",
        "lock": {"fd": 9, "device": 1, "inode": 2},
    }
    run = json.loads((tmp_path / "source/RUN.json").read_text())
    assert run["quality_certified"] is False
    assert run["promotion_allowed"] is False


def test_completed_source_requires_dead_pid_and_exact_manifest(
    driver: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plan = {"plan_sha256": "plan-sha"}
    expected = _source_evidence(tmp_path, "plan-sha")

    def exited(pid: int, signal: int) -> None:
        raise ProcessLookupError

    monkeypatch.setattr(driver.os, "kill", exited)
    assert driver._require_completed_source(tmp_path, plan) == expected

    monkeypatch.setattr(driver.os, "kill", lambda pid, signal: None)
    with pytest.raises(driver.CudaDriverError, match="has not exited"):
        driver._require_completed_source(tmp_path, plan)
    monkeypatch.setattr(driver.os, "kill", exited)
    manifest = tmp_path / "source/sources/manifest.json"
    manifest.write_text("changed\n")
    with pytest.raises(driver.CudaDriverError, match="manifest missing or changed"):
        driver._require_completed_source(tmp_path, plan)


@pytest.mark.parametrize("failure_at", ["torch", "helpers"])
def test_startup_failure_has_owned_immutable_evidence(
    driver: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure_at: str
) -> None:
    plan = {"plan_sha256": "startup-plan"}

    def fail(*_args: Any) -> None:
        raise RuntimeError("startup regression probe")

    original = _module(
        "original", _validate_lock_fd=lambda *_args: {"fd": 9},
        load_bound_helpers=fail,
    )
    device = _module(
        "device", admission=lambda *_args, **_kwargs: {"ok": True},
        configure_torch=fail if failure_at == "torch" else lambda *_args: {"ok": True},
    )
    monkeypatch.setattr(driver, "_validated_context", lambda *_args: (_module("plan"), plan, {}, original, device))
    output = tmp_path / "source"
    result = driver.main(["--stage", "source", "--plan", str(tmp_path / "plan"), "--review", str(tmp_path / "review"), "--output", str(output), "--lock-fd", "9"])
    assert result == 1
    assert json.loads((output / "STARTUP.json").read_text())["plan_sha256"] == "startup-plan"
    failed = json.loads((output / "FAILED.json").read_text())
    assert failed["error"] == "startup regression probe" and failed["stage"] == "source"
    assert not (output / "RUN.json").exists()
    assert not (output / "DONE.json").exists()


def test_failure_helper_does_not_modify_existing_foreign_output(driver: ModuleType, tmp_path: Path) -> None:
    output = tmp_path / "prior-run"
    output.mkdir()
    (output / "DONE.json").write_text("{}\n")
    driver._write_stage_failure(output, "source", RuntimeError("rejected duplicate run"))
    assert sorted(path.name for path in output.iterdir()) == ["DONE.json"]

class _Lock:
    def fileno(self) -> int:
        return 17

    def close(self) -> None:
        self.closed = True


def _supervisor_context(calls: list[str]) -> tuple[dict[str, Any], ModuleType, ModuleType]:
    plan = {"plan_sha256": "plan-sha", "budgets": {"disk_bytes": 1}}
    lock = _Lock()
    original = _module(
        "original",
        _acquire_lock=lambda value: (calls.append("acquire"), lock)[1],
        _validate_lock_fd=lambda value, fd: {"fd": fd, "device": 1, "inode": 2},
    )
    device = _module(
        "device",
        admission=lambda value, output, allow_self=False: (
            calls.append("admission"),
            {"ok": True},
        )[1],
    )
    return plan, original, device


def test_supervisor_never_launches_recipient_without_source_evidence(
    driver: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    plan, original, device = _supervisor_context(calls)
    monkeypatch.setattr(
        driver,
        "_validated_context",
        lambda plan_path, review_path: (_module("plan"), plan, {}, original, device),
    )
    monkeypatch.setattr(
        driver.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(free=10),
    )
    monkeypatch.setattr(
        driver,
        "_launch_stage",
        lambda stage, **kwargs: (calls.append(stage), {"stage": stage})[1],
    )

    output = tmp_path / "run"
    with pytest.raises(driver.CudaDriverError, match="cannot read source completion"):
        driver.run_supervisor(tmp_path / "plan", tmp_path / "review", output)
    assert calls == ["acquire", "admission", "source"]
    failed = json.loads((output / "FAILED.json").read_text())
    assert failed["quality_certified"] is False
    assert failed["promotion_allowed"] is False


def test_supervisor_launches_recipient_only_after_verified_source_exit(
    driver: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    plan, original, device = _supervisor_context(calls)
    monkeypatch.setattr(
        driver,
        "_validated_context",
        lambda plan_path, review_path: (_module("plan"), plan, {}, original, device),
    )
    monkeypatch.setattr(
        driver.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(free=10),
    )

    def launch(stage: str, **kwargs: Any) -> dict[str, Any]:
        calls.append(stage)
        if stage == "source":
            _source_evidence(kwargs["run_output"], "plan-sha")
        return {"stage": stage, "exit_code": 0}

    monkeypatch.setattr(driver, "_launch_stage", launch)

    def exited(pid: int, signal: int) -> None:
        calls.append("source-exited")
        raise ProcessLookupError

    monkeypatch.setattr(driver.os, "kill", exited)
    output = tmp_path / "run"
    done = driver.run_supervisor(tmp_path / "plan", tmp_path / "review", output)
    assert calls == ["acquire", "admission", "source", "source-exited", "recipient"]
    assert done["quality_certified"] is False
    assert done["promotion_allowed"] is False
    assert (output / "DONE.json").is_file()
    assert not (output / "FAILED.json").exists()


def test_additive_import_is_sized_hash_bound(
    driver: ModuleType, tmp_path: Path
) -> None:
    module_path = tmp_path / "cuda_device.py"
    module_path.write_text("VALUE = 7\n")
    digest = hashlib.sha256(module_path.read_bytes()).hexdigest()
    plan = {
        "additive_files": {
            "cuda_device.py": {
                "path": str(module_path),
                "bytes": module_path.stat().st_size,
                "sha256": digest,
            }
        }
    }
    loaded = driver._additive_module(plan, "cuda_device")
    assert loaded.VALUE == 7
    module_path.write_text("VALUE = 8\n")
    with pytest.raises(driver.CudaDriverError, match="binding changed"):
        driver._additive_module(plan, "cuda_device")


def test_bound_stages_imports_the_already_validated_device(
    driver: ModuleType, tmp_path: Path
) -> None:
    device_path = tmp_path / "cuda_device.py"
    stages_path = tmp_path / "cuda_stages.py"
    device_path.write_text("IDENTITY = object()\n")
    stages_path.write_text("import cuda_device\nDEVICE = cuda_device\n")

    def record(path: Path) -> dict[str, Any]:
        return {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    plan = {
        "additive_files": {
            "cuda_device.py": record(device_path),
            "cuda_stages.py": record(stages_path),
        }
    }
    device = driver._additive_module(plan, "cuda_device")
    stages = driver._additive_module(plan, "cuda_stages")
    assert stages.DEVICE is device
