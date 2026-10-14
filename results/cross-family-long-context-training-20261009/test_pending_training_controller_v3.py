#!/usr/bin/env python3
from __future__ import annotations

import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

import pending_training_controller_v3 as controller


HERE = Path(__file__).resolve().parent


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def write_budget_graph(capacity: Path) -> None:
    completed = []
    for budget in controller.BUDGETS:
        stage = capacity / f"budget-{budget:05d}"
        for folder, identity, status in (
            (stage, {"budget": budget}, "capacity_passed"),
            (stage / "update-01", {"update": 1, "kind": "zero_gradient_optimizer_priming"}, "complete"),
            (stage / "update-02", {"update": 2, "kind": "full_four_context_update_with_resident_moments"}, "complete"),
        ):
            reserved = {"schema_version": controller.CAPACITY_SCHEMA, **identity}
            if folder != stage:
                reserved["budget_reservation_sha256"] = controller.sha(stage / "RESERVED.json")
            write(folder / "RESERVED.json", reserved)
            write(folder / "RESULT.json", {
                "schema_version": controller.CAPACITY_SCHEMA, **identity, "status": status,
                "reservation_sha256": controller.sha(folder / "RESERVED.json"),
            })
            write(folder / "DONE.json", {
                "schema_version": controller.CAPACITY_SCHEMA, **identity, "status": "complete",
                "reservation_sha256": controller.sha(folder / "RESERVED.json"),
                "result_sha256": controller.sha(folder / "RESULT.json"),
            })
        completed.append({"budget": budget, "done_sha256": controller.sha(stage / "DONE.json"),
                          "result_sha256": controller.sha(stage / "RESULT.json")})
    write(capacity / "DONE.json", {"schema_version": controller.CAPACITY_SCHEMA,
                                   "status": "complete", "capacity_passed": True,
                                   "completed_budgets": completed})


def deployment_fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Any]]:
    """Adapt the actual old safe configuration without inventing live v2 evidence."""
    terminal = terminal_fixture(root, monkeypatch)
    old = (HERE / "pending-training-deployment-config-v1.json").read_text()
    for previous, successor in (
        ("/home/ubuntu/cross-family-long-context-training-20261009", str(root)),
        ("pending-long-context-training-deployment/v1", controller.CONFIG_SCHEMA),
        ("training-template-v5", "training-template-v7"),
        ("training-src-v5", "training-src-v7"),
        ("run_training_v5", "run_training_v7"),
        ("mapper-training-supervisor-v1", "mapper-training-supervisor-v3"),
        ("mapper-training-v1", "mapper-training-v3"),
        ("mapper-training-launch-v1", "mapper-training-launch-v3"),
        ("mapper-training-phases-v1", "mapper-training-phases-v3"),
        ("public-capacity-v3", "public-capacity-v9"),
        ("public-capacity-src-v3", "public-capacity-src-v9"),
        ("public-capacity-supervisor-v3", "public-capacity-supervisor-v9"),
        ("public-capacity-launch-v3", "public-capacity-launch-v9"),
        ("public-capacity-phases-v3", "public-capacity-phases-v9"),
        ("run_public_capacity_v3", "run_public_capacity_v9"),
    ):
        old = old.replace(previous, successor)
    config = json.loads(old)
    config.update(terminal)
    config["vjp_qualification_done_sha256"] = controller.VJP_QUALIFICATION_DONE_SHA256
    config.update(capacity_supervisor_pid=controller.CAPACITY_SUPERVISOR_PID,
                  capacity_worker_pid=controller.CAPACITY_WORKER_PID,
                  capacity_launch_receipt_sha256=controller.CAPACITY_LAUNCH_RECEIPT_SHA256,
                  template_manifest_sha256="a" * 64,
                  wait_timeout_seconds=controller.WAIT_TIMEOUT_SECONDS,
                  poll_seconds=controller.POLL_SECONDS)
    path = root / "pending-training-deployment-config-v3.json"
    write(path, config)
    monkeypatch.setattr(controller, "DEPLOYMENT_CONFIG_SHA256", controller.sha(path))
    monkeypatch.setattr(controller, "TEMPLATE_MANIFEST_SHA256", "a" * 64)
    return path, config


def terminal_fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(controller, "REMOTE_ROOT", root)
    monkeypatch.setattr(controller, "CAPACITY_SUPERVISOR_PID", 999999991)
    monkeypatch.setattr(controller, "CAPACITY_WORKER_PID", 999999992)
    source = root / "public-capacity-src-v9"
    source.mkdir()
    source_manifest = source / "source-manifest.json"
    source_manifest.write_text("capacity-source")
    monkeypatch.setattr(controller, "CAPACITY_SOURCE_MANIFEST_SHA256", controller.sha(source_manifest))
    capacity = root / "public-capacity-v9"
    supervisor = root / "public-capacity-supervisor-v9"
    capacity.mkdir()
    supervisor.mkdir()
    command = [str(root / "runtime-v3/bin/python"), str(source / "run_public_capacity_v9.py")]
    phase = root / "public-capacity-phases-v9.json"
    launch = root / "public-capacity-launch-v9.json"
    write(phase, {"source": str(source),
                  "source_manifest_sha256": controller.CAPACITY_SOURCE_MANIFEST_SHA256,
                  "phases": [{"name": "public-capacity", "command": command}]})
    write(launch, {
        "pid": controller.CAPACITY_SUPERVISOR_PID, "started": 1.0,
        "source_manifest_sha256": controller.CAPACITY_SOURCE_MANIFEST_SHA256,
        "phase_manifest_sha256": controller.sha(phase), "capacity_command": command,
        "capacity_only": True, "parent_checkpoint_loaded": False,
        "experiment_split_read": False,
        "vjp_qualification_done_sha256": controller.VJP_QUALIFICATION_DONE_SHA256,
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
    write_budget_graph(capacity)
    monkeypatch.setattr(controller, "CAPACITY_PHASE_MANIFEST_SHA256", controller.sha(phase))
    monkeypatch.setattr(controller, "CAPACITY_LAUNCH_RECEIPT_SHA256", controller.sha(launch))
    return {
        "capacity_root": str(capacity), "capacity_supervisor": str(supervisor),
        "capacity_launch_receipt": str(launch),
        "capacity_phase_manifest": str(phase),
        "capacity_phase_manifest_sha256": controller.sha(phase),
        "capacity_source": str(source / "run_public_capacity_v9.py"),
        "capacity_source_manifest": str(source_manifest),
        "capacity_source_manifest_sha256": controller.sha(source_manifest),
        "wait_timeout_seconds": 10, "poll_seconds": 1,
    }


def test_prospective_deployment_config_has_exact_ten_phase_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, config = deployment_fixture(tmp_path, monkeypatch)
    validated = controller.validate_deployment_config(
        path, root=tmp_path, output=tmp_path / controller.OUTPUT_NAME,
        template=Path(config["template"]),
        template_manifest_sha256=config["template_manifest_sha256"],
        capacity_launch_receipt_sha256=config["capacity_launch_receipt_sha256"],
    )
    assert [phase["name"] for phase in validated["phases"]] == [
        *(f"smoke-{budget:05d}" for budget in controller.BUDGETS),
        *(f"train-{budget:05d}" for budget in controller.BUDGETS),
    ]


def test_capacity_terminal_chain_binds_launch_worker_and_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = terminal_fixture(tmp_path, monkeypatch)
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


def test_capacity_terminal_rejects_linked_proof_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = terminal_fixture(tmp_path, monkeypatch)
    launch_sha = controller.sha(Path(config["capacity_launch_receipt"]))
    done = Path(config["capacity_supervisor"]) / "DONE.json"
    external = tmp_path / "external-done.json"
    done.replace(external)
    done.symlink_to(external)
    with pytest.raises(ValueError, match="linked artifacts"):
        controller.verify_capacity_terminal(config, capacity_launch_receipt_sha256=launch_sha)


def test_capacity_failure_and_timeout_never_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = terminal_fixture(tmp_path, monkeypatch)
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
    verifier = template / "verify_training_capacity_v4.py"
    verifier.write_text(
        "from __future__ import annotations\n"
        "CAPACITY_DONE_SHA256: str | None = None\n"
        "VALUE = 7\n"
    )
    helper = template / "helper.py"
    helper.write_text("VALUE = 1\n")
    manifest = {
        "version": "training-template-v7",
        "files": {"verify_training_capacity_v4.py": controller.sha(verifier),
                  "helper.py": controller.sha(helper)},
    }
    (template / "gpu_lease_supervisor.py").write_bytes((HERE / "gpu_lease_supervisor.py").read_bytes())
    manifest["files"]["gpu_lease_supervisor.py"] = controller.GPU_SUPERVISOR_SHA256
    write(template / "source-manifest.json", manifest)
    resolved = tmp_path / "resolved"
    done_sha = "a" * 64
    proof = controller.resolve_training_source(
        template, resolved,
        template_manifest_sha256=controller.sha(template / "source-manifest.json"),
        capacity_done_sha256=done_sha,
    )
    assert proof["capacity_verifier_ast_only_literal_change"] is True
    patched = (resolved / "verify_training_capacity_v4.py").read_text()
    assert f'CAPACITY_DONE_SHA256: str | None = "{done_sha}"' in patched
    tree = ast.parse(patched)
    assert any(isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
               and node.target.id == "CAPACITY_DONE_SHA256" for node in ast.walk(tree))
    assert (resolved / "helper.py").read_bytes() == helper.read_bytes()


def test_actual_verifier_template_changes_only_the_pending_done_literal(tmp_path: Path) -> None:
    template = tmp_path / "training-template-v7"
    template.mkdir()
    verifier_name = "verify_training_capacity_v4.py"
    actual = (HERE / verifier_name).read_bytes()
    (template / verifier_name).write_bytes(actual)
    supervisor = HERE / "gpu_lease_supervisor.py"
    (template / supervisor.name).write_bytes(supervisor.read_bytes())
    write(template / "source-manifest.json", {
        "version": "training-template-v7",
        "files": {name: controller.sha(template / name) for name in (verifier_name, supervisor.name)},
    })
    resolved = tmp_path / "training-src-v7"
    proof = controller.resolve_training_source(
        template, resolved,
        template_manifest_sha256=controller.sha(template / "source-manifest.json"),
        capacity_done_sha256="c" * 64,
    )
    assert proof["files"] == 2 and proof["capacity_verifier_ast_only_literal_change"] is True
    assert (resolved / verifier_name).read_bytes() == actual.replace(
        controller.CAPACITY_SENTINEL.encode(),
        ('CAPACITY_DONE_SHA256: str | None = "' + "c" * 64 + '"').encode())
    assert (template / verifier_name).read_bytes() == actual


def test_source_resolution_rejects_nonunique_sentinel(tmp_path: Path) -> None:
    template = tmp_path / "template"
    template.mkdir()
    verifier = template / "verify_training_capacity_v4.py"
    verifier.write_text((controller.CAPACITY_SENTINEL + "\n") * 2)
    (template / "gpu_lease_supervisor.py").write_bytes((HERE / "gpu_lease_supervisor.py").read_bytes())
    write(template / "source-manifest.json", {
        "version": "training-template-v7",
        "files": {"verify_training_capacity_v4.py": controller.sha(verifier),
                  "gpu_lease_supervisor.py": controller.GPU_SUPERVISOR_SHA256},
    })
    with pytest.raises(ValueError, match="sentinel inventory"):
        controller.resolve_training_source(
            template, tmp_path / "resolved",
            template_manifest_sha256=controller.sha(template / "source-manifest.json"),
            capacity_done_sha256="b" * 64,
        )


def test_training_supervisor_launch_returns_only_after_admitted(tmp_path: Path) -> None:
    resolved = tmp_path / "training-src-v7"
    resolved.mkdir()
    (resolved / "gpu_lease_supervisor.py").write_bytes((HERE / "gpu_lease_supervisor.py").read_bytes())
    write(resolved / "source-manifest.json", {"files": {}})
    supervisor = tmp_path / "mapper-training-supervisor-v3"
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
        environment = kwargs["env"]
        assert environment["CUDA_VISIBLE_DEVICES"] == ""
        assert environment["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
        assert args[0][1] == str(resolved / "gpu_lease_supervisor.py")
        assert controller.sha(resolved / "gpu_lease_supervisor.py") == controller.GPU_SUPERVISOR_SHA256
        assert (tmp_path / "training").is_dir()
        reservation = json.loads((tmp_path / "training" / "RESERVED.json").read_text())
        assert reservation["status"] == "parent_namespace_reserved_before_supervisor_launch"
        # This is the directory contract required by run_training_v7.run(),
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
    with pytest.raises(ValueError, match="namespace already exists"):
        controller.launch_training_supervisor(
            config, resolved,
            resolved_manifest_sha256=controller.sha(resolved / "source-manifest.json"))


def test_isolated_admission_preserves_stdout_stderr_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(controller, "DEPLOYMENT_CONFIG_SHA256", "a" * 64)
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


@pytest.mark.parametrize("pin", [
    "CAPACITY_SUPERVISOR_PID", "CAPACITY_WORKER_PID", "CAPACITY_SOURCE_MANIFEST_SHA256",
    "CAPACITY_LAUNCH_RECEIPT_SHA256", "CAPACITY_PHASE_MANIFEST_SHA256",
    "TEMPLATE_MANIFEST_SHA256", "DEPLOYMENT_CONFIG_SHA256",
])
def test_unresolved_real_pins_fail_before_config_read_or_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pin: str,
) -> None:
    path, config = deployment_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(controller, pin, None)
    monkeypatch.setattr(controller, "read_json", lambda *_: pytest.fail("unresolved config read"))
    with pytest.raises(ValueError, match="unresolved"):
        controller.validate_deployment_config(
            path, root=tmp_path, output=tmp_path / controller.OUTPUT_NAME,
            template=Path(config["template"]), template_manifest_sha256="a" * 64,
            capacity_launch_receipt_sha256=config["capacity_launch_receipt_sha256"])
    assert not (tmp_path / controller.OUTPUT_NAME).exists()


def test_checked_in_launch_pins_match_recorded_capacity() -> None:
    tree = ast.parse(Path(controller.__file__).read_text())
    pending = {"CAPACITY_SUPERVISOR_PID", "CAPACITY_WORKER_PID", "CAPACITY_SOURCE_MANIFEST_SHA256",
               "CAPACITY_LAUNCH_RECEIPT_SHA256", "CAPACITY_PHASE_MANIFEST_SHA256",
               "TEMPLATE_MANIFEST_SHA256", "DEPLOYMENT_CONFIG_SHA256"}
    found = {node.target.id: node.value.value for node in tree.body
             if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
             and node.target.id in pending and isinstance(node.value, ast.Constant)}
    assert found == {'CAPACITY_SUPERVISOR_PID': 74559, 'CAPACITY_WORKER_PID': 74564, 'CAPACITY_SOURCE_MANIFEST_SHA256': 'dacaa9ec955980e9f347eb4e8feb8100fe1944b18f5fa471403cc568a35f2858', 'CAPACITY_LAUNCH_RECEIPT_SHA256': 'e9c4919adc184ec85b76acd0220d03e52a619d53e5c23156f2cfebc07fca78d9', 'CAPACITY_PHASE_MANIFEST_SHA256': 'f1e8e2eb868cfa4204ad2bc4ab1f4fe6a1b97570fa3ff47bf4e4c0a46ae5e4b9', 'TEMPLATE_MANIFEST_SHA256': '7062c5c45593e6e9374e31a9b8ed041cd6a2a0a3d3eafee768bfefd75aec3964', 'DEPLOYMENT_CONFIG_SHA256': '5a3cf8f6d186cc1b1670e83bd727b081cc2ff03cabd253d64be94834d86e7eca'}


@pytest.mark.parametrize("mutation", ["missing-budget", "worker-alive", "supervisor-alive"])
def test_root_done_alone_cannot_release_cpu_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    config = terminal_fixture(tmp_path, monkeypatch)
    if mutation == "missing-budget":
        (Path(config["capacity_root"]) / "budget-65536/update-02/DONE.json").unlink()
    else:
        original_exists = Path.exists
        live = (controller.CAPACITY_WORKER_PID if mutation == "worker-alive"
                else controller.CAPACITY_SUPERVISOR_PID)
        monkeypatch.setattr(Path, "exists", lambda self: True if str(self) == f"/proc/{live}" else original_exists(self))
    assert controller.capacity_terminal_ready(config) is False
    with pytest.raises(ValueError, match="incomplete|processes have not exited"):
        controller.verify_capacity_terminal(
            config, capacity_launch_receipt_sha256=configured_launch_sha(config))


def configured_launch_sha(config: dict[str, Any]) -> str:
    return controller.sha(Path(config["capacity_launch_receipt"]))


@pytest.mark.parametrize("mutation", ["partial-failure", "bad-update-hash", "missing-budget-hash", "old-schema"])
def test_all_five_capacity_budget_graphs_must_be_complete_and_consistent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    config = terminal_fixture(tmp_path, monkeypatch)
    capacity = Path(config["capacity_root"])
    if mutation == "partial-failure":
        write(capacity / "budget-32768/update-02/FAILED.json", {"failed": True})
        with pytest.raises(RuntimeError, match="no retry"):
            controller.wait_for_capacity(config)
        return
    if mutation == "bad-update-hash":
        path = capacity / "budget-32768/update-02/RESULT.json"
        row = controller.read_json(path)
        row["new"] = 1
    else:
        path = capacity / "DONE.json"
        row = controller.read_json(path)
        if mutation == "missing-budget-hash":
            row["completed_budgets"].pop()
        else:
            row["schema_version"] = "long-context-public-capacity/v3"
    write(path, row)
    with pytest.raises(ValueError, match="terminal|five completed budgets"):
        controller.verify_capacity_terminal(config, capacity_launch_receipt_sha256=configured_launch_sha(config))


@pytest.mark.parametrize("mutation", ["old-source", "reorder", "extra-option", "old-preparer"])
def test_exact_ten_phase_policy_rejects_cross_version_or_extra_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    _path, config = deployment_fixture(tmp_path, monkeypatch)
    if mutation == "old-source":
        config["phases"][0]["command"][1] = str(tmp_path / "training-src-v5/run_training_v5.py")
    elif mutation == "reorder":
        config["phases"].reverse()
    elif mutation == "extra-option":
        config["phases"][0]["command"].extend(["--token-chunk-size", "512"])
    else:
        config["preparation_arguments"]["preparer"] = str(tmp_path / "training-src-v7/prepare_campaign_v4.py")
    with pytest.raises(ValueError):
        controller.validate_training_phases(config, root=tmp_path)


def test_rendered_cpu_admission_replays_original_closure_before_v9_and_keeps_cases_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, config = deployment_fixture(tmp_path, monkeypatch)
    resolved = tmp_path / "training-src-v7"
    resolved.mkdir()
    write(resolved / "source-manifest.json", {"files": {}})
    manifest_sha = controller.sha(resolved / "source-manifest.json")
    old_sources = {"original.py": {"path": "/old/original.py", "sha256": "a" * 64}}
    new_sources = {**old_sources, "new.py": {"path": "/new/new.py", "sha256": "b" * 64}}
    calls = []
    original = ModuleType("run_public_capacity_v3")
    new = ModuleType("run_public_capacity_v9")
    training = ModuleType("run_training_v7")
    verifier = ModuleType("verify_training_capacity_v4")

    def qualification(_path: Path, _digest: str, sources: Any) -> dict[str, int]:
        assert sources is old_sources
        calls.append("original-qualification")
        return {"configurations": 12}

    def extend() -> dict[str, Any]:
        assert calls == ["original-qualification"]
        calls.append("extended-source")
        return new_sources

    def metadata(**kwargs: Any) -> dict[str, Any]:
        assert kwargs["preparer_path"] == tmp_path / "preparation-src-v4/prepare_campaign_v4.py"
        calls.append("preparation-metadata")
        return {"admission_source_inventory": {}, "config": {},
                "preparation_done_sha256": "d" * 64, "freshness_done_sha256": "e" * 64}

    def compatibility(_evidence: Any, **kwargs: Any) -> None:
        assert kwargs["expected_target_placement"] == {"new-fixed-map": 1}
        assert kwargs["execution_policy"] == controller.EXECUTION_POLICY
        calls.append("compatibility")

    def execution(*, before_cuda: bool) -> dict[str, Any]:
        assert before_cuda
        return dict(controller.EXECUTION_POLICY)

    attributes = {
        original: {"source_index": lambda: old_sources, "verify_canonical_qualification": qualification},
        new: {"source_index": extend},
        training: {"verify_execution_policy": execution,
                   "verify_runtime_versions": lambda: {"cuda_initialized": False},
                   "capacity_admission_policy": lambda: {},
                   "verify_preparation": metadata,
                   "contiguous_rebalanced_qwen_device_map": lambda count: {"new-fixed-map": 1},
                   "verify_parent_transfer": lambda _path: {"verified": True},
                   "runtime_source_provenance": lambda _inventory: {},
                   "torch": SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False))},
        verifier: {"verify_training_capacity": lambda **_kwargs: {
            "capacity_done_sha256": controller.sha(Path(config["capacity_root"]) / "DONE.json"),
            "capacity_vjp_qualification": {"configurations":16, "done_sha256":controller.VJP_QUALIFICATION_DONE_SHA256, "all_predeclared_configurations_passed":True}},
                   "verify_training_capacity_compatibility": compatibility},
    }
    for module, values in attributes.items():
        for key, value in values.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, module.__name__, module)

    def run(command: list[str], **kwargs: Any) -> SimpleNamespace:
        assert command[0] == str(tmp_path / "runtime-v3/bin/python")
        assert command[4] == str(path)
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert kwargs["env"]["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
        assert "load_budget_cases" not in command[2] and "load_parent_state" not in command[2]
        monkeypatch.setattr(sys, "argv", ["-c", *command[3:]])
        stream = io.StringIO()
        with redirect_stdout(stream):
            exec(compile(command[2], "isolated-cpu-admission", "exec"), {})
        return SimpleNamespace(returncode=0, stdout=stream.getvalue(), stderr="")

    monkeypatch.setattr(controller.subprocess, "run", run)
    proof = controller.run_isolated_admission(config, resolved, resolved_manifest_sha256=manifest_sha)
    assert calls == ["original-qualification", "extended-source", "preparation-metadata", "compatibility"]
    assert proof["proof"]["execution_policy"] == controller.EXECUTION_POLICY
    assert proof["proof"]["capacity_source_sha256"] == new_sources


@pytest.mark.parametrize("mutation", ["configurations", "done_sha256", "all_predeclared_configurations_passed"])
def test_successful_subprocess_cannot_admit_changed_vjp_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    _path, config = deployment_fixture(tmp_path, monkeypatch)
    vjp: dict[str, Any] = {
        "configurations": 16,
        "done_sha256": controller.VJP_QUALIFICATION_DONE_SHA256,
        "all_predeclared_configurations_passed": True,
    }
    vjp[mutation] = {
        "configurations": 15, "done_sha256": "0" * 64,
        "all_predeclared_configurations_passed": False,
    }[mutation]
    value = {
        "cuda_initialized": False, "qualification_configurations": 12,
        "vjp_qualification": vjp, "execution_policy": controller.EXECUTION_POLICY,
        "capacity_done_sha256": controller.sha(Path(config["capacity_root"]) / "DONE.json"),
        "resolved_manifest_sha256": "b" * 64,
    }
    monkeypatch.setattr(controller.subprocess, "run", lambda *_a, **_k:
                        SimpleNamespace(returncode=0, stdout=json.dumps(value), stderr=""))
    with pytest.raises(ValueError, match="isolated CPU admission proof differs"):
        controller.run_isolated_admission(config, tmp_path / "resolved", resolved_manifest_sha256="b" * 64)
