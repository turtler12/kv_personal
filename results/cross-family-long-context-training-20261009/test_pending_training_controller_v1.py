#!/usr/bin/env python3
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

import pending_training_controller_v1 as controller


HERE = Path(__file__).resolve().parent


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def terminal_fixture(root: Path) -> dict[str, Any]:
    source = root / "public-capacity-src-v3"
    source.mkdir()
    source_manifest = source / "source-manifest.json"
    source_manifest.write_text("capacity-source")
    capacity = root / "public-capacity-v3"
    supervisor = root / "public-capacity-supervisor-v3"
    capacity.mkdir()
    supervisor.mkdir()
    command = [str(root / "runtime-v3/bin/python"), str(source / "run_public_capacity_v3.py")]
    phase = root / "public-capacity-phases-v3.json"
    launch = root / "public-capacity-launch-v3.json"
    write(phase, {"source": str(source),
                  "source_manifest_sha256": controller.CAPACITY_SOURCE_MANIFEST_SHA256,
                  "phases": [{"name": "public-capacity", "command": command}]})
    write(launch, {
        "pid": controller.CAPACITY_SUPERVISOR_PID, "started": 1.0,
        "source_manifest_sha256": controller.CAPACITY_SOURCE_MANIFEST_SHA256,
        "phase_manifest_sha256": controller.sha(phase), "capacity_command": command,
        "capacity_only": True, "parent_checkpoint_loaded": False,
        "experiment_split_read": False,
    })
    write(supervisor / "RESERVED.json", {
        "pid": controller.CAPACITY_SUPERVISOR_PID, "started": 2.0,
        "phase_manifest_sha256": controller.sha(phase),
        "source_manifest_sha256": controller.CAPACITY_SOURCE_MANIFEST_SHA256,
    })
    write(supervisor / "ADMITTED.json", {"time": 3.0})
    write(supervisor / "public-capacity-started.json", {
        "pid": controller.CAPACITY_WORKER_PID, "started": 4.0, "command": command,
    })
    write(supervisor / "public-capacity-exit.json", {"exit_code": 0, "ended": 5.0})
    write(supervisor / "DONE.json", {"phases": 1, "completed": 6.0})
    write(capacity / "DONE.json", {"status": "complete"})
    return {
        "capacity_root": str(capacity), "capacity_supervisor": str(supervisor),
        "capacity_launch_receipt": str(launch),
        "capacity_phase_manifest": str(phase),
        "capacity_phase_manifest_sha256": controller.sha(phase),
        "capacity_source": str(source / "run_public_capacity_v3.py"),
        "capacity_source_manifest": str(source_manifest),
        "capacity_source_manifest_sha256": controller.sha(source_manifest),
        "wait_timeout_seconds": 10, "poll_seconds": 1,
    }


def test_frozen_deployment_config_has_exact_ten_phase_policy() -> None:
    path = HERE / "pending-training-deployment-config-v1.json"
    config = json.loads(path.read_text())
    validated = controller.validate_deployment_config(
        path,
        root=controller.REMOTE_ROOT,
        output=controller.REMOTE_ROOT / controller.OUTPUT_NAME,
        template=Path(config["template"]),
        template_manifest_sha256=config["template_manifest_sha256"],
        capacity_launch_receipt_sha256=config["capacity_launch_receipt_sha256"],
    )
    assert [phase["name"] for phase in validated["phases"]] == [
        *(f"smoke-{budget:05d}" for budget in controller.BUDGETS),
        *(f"train-{budget:05d}" for budget in controller.BUDGETS),
    ]


def test_capacity_terminal_chain_binds_launch_worker_and_order(tmp_path: Path) -> None:
    config = terminal_fixture(tmp_path)
    launch_sha = controller.sha(Path(config["capacity_launch_receipt"]))
    controller.wait_for_capacity(config)
    proof = controller.verify_capacity_terminal(
        config, capacity_launch_receipt_sha256=launch_sha)
    assert proof["capacity_supervisor_pid"] == controller.CAPACITY_SUPERVISOR_PID
    assert proof["capacity_worker_pid"] == controller.CAPACITY_WORKER_PID
    started = Path(config["capacity_supervisor"]) / "public-capacity-started.json"
    value = json.loads(started.read_text())
    value["command"] = ["wrong"]
    write(started, value)
    with pytest.raises(ValueError, match="worker launch"):
        controller.verify_capacity_terminal(config, capacity_launch_receipt_sha256=launch_sha)


def test_capacity_terminal_rejects_linked_proof_artifact(tmp_path: Path) -> None:
    config = terminal_fixture(tmp_path)
    launch_sha = controller.sha(Path(config["capacity_launch_receipt"]))
    done = Path(config["capacity_supervisor"]) / "DONE.json"
    external = tmp_path / "external-done.json"
    done.replace(external)
    done.symlink_to(external)
    with pytest.raises(ValueError, match="linked artifacts"):
        controller.verify_capacity_terminal(config, capacity_launch_receipt_sha256=launch_sha)


def test_capacity_failure_and_timeout_never_retry(tmp_path: Path) -> None:
    config = terminal_fixture(tmp_path)
    supervisor = Path(config["capacity_supervisor"])
    (supervisor / "DONE.json").unlink()
    (supervisor / "public-capacity-exit.json").unlink()
    write(Path(config["capacity_root"]) / "FAILED.json", {"failed": True})
    with pytest.raises(RuntimeError, match="no retry"):
        controller.wait_for_capacity(config)
    (Path(config["capacity_root"]) / "FAILED.json").unlink()
    ticks = iter((0.0, 11.0))
    with pytest.raises(TimeoutError, match="six hours"):
        controller.wait_for_capacity(config, monotonic=lambda: next(ticks), sleeper=lambda _: None)


def test_source_resolution_changes_only_capacity_done_literal(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.mkdir()
    verifier = template / "verify_training_capacity_v2.py"
    verifier.write_text(
        "from __future__ import annotations\n"
        "CAPACITY_DONE_SHA256: str | None = None\n"
        "VALUE = 7\n"
    )
    helper = template / "helper.py"
    helper.write_text("VALUE = 1\n")
    manifest = {
        "version": "training-template-v5",
        "files": {"verify_training_capacity_v2.py": controller.sha(verifier),
                  "helper.py": controller.sha(helper)},
    }
    write(template / "source-manifest.json", manifest)
    resolved = tmp_path / "resolved"
    done_sha = "a" * 64
    proof = controller.resolve_training_source(
        template, resolved,
        template_manifest_sha256=controller.sha(template / "source-manifest.json"),
        capacity_done_sha256=done_sha,
    )
    assert proof["capacity_verifier_ast_only_literal_change"] is True
    patched = (resolved / "verify_training_capacity_v2.py").read_text()
    assert f'CAPACITY_DONE_SHA256: str | None = "{done_sha}"' in patched
    tree = ast.parse(patched)
    assert any(isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
               and node.target.id == "CAPACITY_DONE_SHA256" for node in ast.walk(tree))
    assert (resolved / "helper.py").read_bytes() == helper.read_bytes()


def test_actual_deployment_template_resolves_with_one_ast_literal_change(tmp_path: Path) -> None:
    deployment = json.loads((HERE / "training-template-v5-deployment.json").read_text())
    template = tmp_path / deployment["namespace"]
    template.mkdir()
    for relative, body in deployment["files"].items():
        path = template / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    assert controller.sha(template / "source-manifest.json") == controller.TEMPLATE_MANIFEST_SHA256
    proof = controller.resolve_training_source(
        template, tmp_path / "resolved",
        template_manifest_sha256=controller.TEMPLATE_MANIFEST_SHA256,
        capacity_done_sha256="c" * 64,
    )
    assert proof["files"] == 49
    assert proof["capacity_verifier_ast_only_literal_change"] is True


def test_source_resolution_rejects_nonunique_sentinel(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.mkdir()
    verifier = template / "verify_training_capacity_v2.py"
    verifier.write_text((controller.CAPACITY_SENTINEL + "\n") * 2)
    write(template / "source-manifest.json", {
        "version": "training-template-v5",
        "files": {"verify_training_capacity_v2.py": controller.sha(verifier)},
    })
    with pytest.raises(ValueError, match="sentinel inventory"):
        controller.resolve_training_source(
            template, tmp_path / "resolved",
            template_manifest_sha256=controller.sha(template / "source-manifest.json"),
            capacity_done_sha256="b" * 64,
        )


def test_training_supervisor_launch_returns_only_after_admitted(tmp_path: Path) -> None:
    resolved = tmp_path / "training-src-v5"
    resolved.mkdir()
    (resolved / "gpu_lease_supervisor.py").write_text("# supervisor\n")
    write(resolved / "source-manifest.json", {"files": {}})
    supervisor = tmp_path / "mapper-training-supervisor-v1"
    config = {
        "training_phase_manifest": str(tmp_path / "phases.json"),
        "training_launch_receipt": str(tmp_path / "launch.json"),
        "training_supervisor": str(supervisor),
        "training_output": str(tmp_path / "training"),
        "capacity_root": str(tmp_path / "capacity"),
        "phases": [{"name": f"phase-{index}", "command": ["python", "run.py"]}
                   for index in range(10)],
    }
    (tmp_path / "capacity").mkdir()
    write(tmp_path / "capacity" / "DONE.json", {"done": True})

    class FakeProcess:
        pid = 12345
        def poll(self) -> None:
            return None

    def fake_popen(*args: Any, **kwargs: Any) -> FakeProcess:
        assert (tmp_path / "training").is_dir()
        reservation = json.loads((tmp_path / "training" / "RESERVED.json").read_text())
        assert reservation["status"] == "parent_namespace_reserved_before_supervisor_launch"
        # This is the directory contract required by run_training_v5.run(),
        # which creates each child output without parents=True.
        child = tmp_path / "training" / "smoke-08192"
        child.mkdir()
        child.rmdir()
        supervisor.mkdir()
        write(supervisor / "RESERVED.json", {"pid": FakeProcess.pid})
        write(supervisor / "ADMITTED.json", {"time": 1.0})
        return FakeProcess()

    with (
        patch.object(controller, "REMOTE_ROOT", tmp_path),
        patch.object(controller.subprocess, "Popen", side_effect=fake_popen),
    ):
        proof = controller.launch_training_supervisor(
            config, resolved,
            resolved_manifest_sha256=controller.sha(resolved / "source-manifest.json"),
        )
    assert proof["training_supervisor_admitted_sha256"] == controller.sha(
        supervisor / "ADMITTED.json")
    assert json.loads((tmp_path / "launch.json").read_text())["one_attempt_only"] is True
    assert (tmp_path / "training" / "RESERVED.json").is_file()


def test_isolated_admission_preserves_stdout_stderr_on_failure(tmp_path: Path) -> None:
    resolved = tmp_path / "resolved"
    resolved.mkdir()
    config = {"capacity_root": str(tmp_path / "capacity")}
    diagnostic = tmp_path / "CPU-ADMISSION-SUBPROCESS.json"
    completed = SimpleNamespace(returncode=7, stdout="qualification output\n", stderr="failure detail\n")
    with (
        patch.object(controller, "REMOTE_ROOT", tmp_path),
        patch.object(controller.subprocess, "run", return_value=completed),
        pytest.raises(ValueError, match="subprocess failed"),
    ):
        controller.run_isolated_admission(
            config, resolved, resolved_manifest_sha256="d" * 64,
            diagnostic_path=diagnostic,
        )
    value = json.loads(diagnostic.read_text())
    assert value["exit_code"] == 7
    assert value["stdout"] == "qualification output\n"
    assert value["stderr"] == "failure detail\n"
    assert value["deployment_config_sha256"] == controller.DEPLOYMENT_CONFIG_SHA256


def test_execute_records_failure_without_launch_when_capacity_fails(tmp_path: Path) -> None:
    output = tmp_path / controller.OUTPUT_NAME
    deployment_config = tmp_path / "config.json"
    deployment_config.write_text("{}\n")
    original_sha = controller.sha
    machine_sha = "c" * 64
    config = {
        "machine_sha256": machine_sha,
        "training_launch_receipt": str(tmp_path / "never-launch.json"),
    }
    def fake_sha(path: Path) -> str:
        return machine_sha if path == Path("/etc/machine-id") else original_sha(path)
    with (
        patch.object(controller, "validate_deployment_config", return_value=config),
        patch.object(controller, "sha", side_effect=fake_sha),
        patch.object(controller, "wait_for_capacity", side_effect=RuntimeError("capacity failed")),
        patch.object(controller, "launch_training_supervisor",
                     side_effect=AssertionError("GPU supervisor launched")) as launch,
        pytest.raises(RuntimeError, match="capacity failed"),
    ):
        controller.execute(
            root=tmp_path, output=output, template=tmp_path / "template",
            template_manifest_sha256="a" * 64,
            capacity_launch_receipt_sha256="b" * 64,
            deployment_config=deployment_config,
        )
    launch.assert_not_called()
    failed = json.loads((output / "FAILED.json").read_text())
    assert failed["status"] == "failed_no_retry"
    assert failed["gpu_launch_receipt_exists"] is False
