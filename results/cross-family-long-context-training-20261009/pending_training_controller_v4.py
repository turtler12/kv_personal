#!/usr/bin/env python3
"""Admit completed capacity-v9, preserve failed training-v3, and launch once.

This controller is CPU-only until every capacity, qualification, preparation,
parent-transfer, and source-closure check succeeds.  It never retries a failed
capacity or training-supervisor attempt.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback
from typing import Any, Callable, Mapping, Sequence


SCHEMA = "pending-long-context-training-controller/v4"
CONFIG_SCHEMA = "pending-long-context-training-deployment/v4"
DEPLOYMENT_CONFIG_SHA256: str | None = "c0bb35a35f8381da785e57212bd4224785a653cb4854add8751ae2791c90eb69"
REMOTE_ROOT = Path("/home/ubuntu/cross-family-long-context-training-20261009")
OUTPUT_NAME = "pending-training-controller-v4"
CAPACITY_SUPERVISOR_PID: int | None = 74559
CAPACITY_WORKER_PID: int | None = 74564
CAPACITY_SOURCE_MANIFEST_SHA256: str | None = 'dacaa9ec955980e9f347eb4e8feb8100fe1944b18f5fa471403cc568a35f2858'
CAPACITY_LAUNCH_RECEIPT_SHA256: str | None = 'e9c4919adc184ec85b76acd0220d03e52a619d53e5c23156f2cfebc07fca78d9'
CAPACITY_PHASE_MANIFEST_SHA256: str | None = 'f1e8e2eb868cfa4204ad2bc4ab1f4fe6a1b97570fa3ff47bf4e4c0a46ae5e4b9'
CAPACITY_DONE_SHA256 = "5d22874980e636fab8c9f78c1bbad218144972f6e7d41af088a0c3ed7108c21b"
QUALIFICATION_DONE_SHA256 = "d13f7b00a96dd3f2c1e31e58541c45a8d98b47886d6a58e4e711d62ffeced644"
VJP_QUALIFICATION_DONE_SHA256 = "51a0d94b03057ca116294aed3acd99c8714fb988483d7adf45742e30c709e064"
TEMPLATE_MANIFEST_SHA256: str | None = "2cddcfc43612d9c2c68b69555fa4b49f04a670c11f8b0929dfefa1046bcf5606"
CAPACITY_SCHEMA = "long-context-public-capacity/v9"
ALLOCATOR_VALUE = "expandable_segments:True"
GPU_SUPERVISOR_SHA256 = "ff98ab1b33f5f10673b1950451e18dfbef04ca687323bd3e62fe420bec94feb2"
EXECUTION_POLICY = {
    "environment": "PYTORCH_CUDA_ALLOC_CONF",
    "value": ALLOCATOR_VALUE,
    "bf16_reduced_precision_reduction": True,
    "empty_cache_between_budgets": False,
}
BUDGETS = (8192, 16384, 32768, 49152, 65536)
WAIT_TIMEOUT_SECONDS = 6 * 60 * 60
POLL_SECONDS = 30
CAPACITY_SENTINEL = "CAPACITY_DONE_SHA256: str | None = None"
FAILED_PREDECESSOR_PIDS = (75365, 82501, 82506)
FAILED_PREDECESSOR_SHA256 = {
    "pending-training-controller-v3/DONE.json": "0159ef1e543c297a02bb4a38f17983c8ec0c486c68bf3a969abec534c55f6396",
    "mapper-training-supervisor-v3/FAILED.json": "48d902e5631efe8e38a0280c7a388a36baf743f303a5dbca2edf20e2bf87f314",
    "mapper-training-supervisor-v3/smoke-08192-started.json": "9918542b49d9141e3887c916a3b34995082630aecc8943aea69b0deabb0061f1",
    "mapper-training-supervisor-v3/smoke-08192-exit.json": "a5d1e8b652c597366e45d6407f3dc14f1512314e04c9c23dcc9db0f82efd44f6",
    "mapper-training-supervisor-v3/smoke-08192.log": "2ce30edf0ecb3bfce7fad7bf425bdf5f17aeb1ddc4c2ef3beefd211eecff7306",
    "mapper-training-launch-v3.json": "7a1d3ff8e09ba518ff6878579631efafe0ccae316dd4d20fd2fa38c241ea6578",
    "mapper-training-phases-v3.json": "f4cf5e1bf69328155a5cae1124d41f7fa2d46eae93a9ef126cd21160c749eb90",
    "training-src-v7/source-manifest.json": "19153de4541399c41b4ecb4ff848e4dadb584788d2b8b76aa9d970a844b6ff58",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def read_json(path: Path) -> Any:
    return json.loads(path.read_bytes())


def write_new(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write((json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
    path.chmod(0o400)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def require_capacity_pins() -> None:
    require(
        all(type(value) is int and value > 0 for value in
            (CAPACITY_SUPERVISOR_PID, CAPACITY_WORKER_PID))
        and CAPACITY_SUPERVISOR_PID != CAPACITY_WORKER_PID,
        "capacity process pins are unresolved or invalid",
    )
    require(all(is_sha256(value) for value in (
        CAPACITY_SOURCE_MANIFEST_SHA256,
        CAPACITY_LAUNCH_RECEIPT_SHA256,
        CAPACITY_PHASE_MANIFEST_SHA256,
    )), "capacity launch/source pins are unresolved or invalid")


def require_deployment_pins() -> None:
    require_capacity_pins()
    require(all(is_sha256(value) for value in (
        DEPLOYMENT_CONFIG_SHA256, TEMPLATE_MANIFEST_SHA256, QUALIFICATION_DONE_SHA256,
    )), "controller deployment/template pins are unresolved or invalid")


def capacity_processes_exited() -> bool:
    require_capacity_pins()
    return not Path(f"/proc/{CAPACITY_SUPERVISOR_PID}").exists() \
        and not Path(f"/proc/{CAPACITY_WORKER_PID}").exists()


def _regular_file(path: Path) -> bool:
    return path.is_file() and not path.is_symlink()


def verify_failed_predecessor(root: Path) -> dict[str, Any]:
    """Bind the failed first smoke and refuse continuation of its namespaces."""
    require(all(not Path(f"/proc/{pid}").exists() for pid in FAILED_PREDECESSOR_PIDS),
            "failed training-v3 processes have not exited")
    for relative, expected in FAILED_PREDECESSOR_SHA256.items():
        path = root / relative
        require(path.resolve() == path and _regular_file(path) and sha(path) == expected,
                f"failed training-v3 evidence changed: {relative}")
    controller = read_json(root / "pending-training-controller-v3/DONE.json")
    launch = read_json(root / "mapper-training-launch-v3.json")
    started = read_json(root / "mapper-training-supervisor-v3/smoke-08192-started.json")
    exited = read_json(root / "mapper-training-supervisor-v3/smoke-08192-exit.json")
    require(controller.get("status") == "training_supervisor_admitted"
            and controller.get("training_supervisor_pid") == launch.get("pid") == FAILED_PREDECESSOR_PIDS[1]
            and started.get("pid") == FAILED_PREDECESSOR_PIDS[2]
            and type(exited.get("exit_code")) is int and exited["exit_code"] != 0,
            "failed training-v3 process/terminal contract differs")
    old_output = root / "mapper-training-v3"
    old_supervisor = root / "mapper-training-supervisor-v3"
    require(old_output.is_dir() and old_output.resolve() == old_output
            and {path.name for path in old_output.iterdir()} == {"RESERVED.json"}
            and _regular_file(old_output / "RESERVED.json"),
            "failed training-v3 unexpectedly produced phase outputs")
    require({path.name for path in old_supervisor.iterdir()} == {
        "RESERVED.json", "ADMITTED.json", "FAILED.json", "smoke-08192-started.json",
        "smoke-08192-exit.json", "smoke-08192.log"},
        "failed training-v3 supervisor phase inventory differs")
    return {"artifact_sha256": dict(FAILED_PREDECESSOR_SHA256),
            "processes_exited": True, "phase_outputs_absent": True,
            "failure_before_phase_reservation": True}


def _absolute_under(root: Path, value: Any) -> Path:
    require(isinstance(value, str), "deployment path is not a string")
    path = Path(value)
    require(path.is_absolute() and (path == root or path.is_relative_to(root)),
            "deployment path escapes the fixed root")
    return path


def _argument(command: Sequence[str], name: str) -> str:
    require(command.count(name) == 1, f"phase argument {name} differs")
    index = command.index(name)
    require(index + 1 < len(command), f"phase argument {name} is missing")
    return command[index + 1]


def _timestamp(value: Any) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError("capacity launch/supervisor timestamps differ")
    return float(value)


def validate_deployment_config(
    config_path: Path,
    *,
    root: Path,
    output: Path,
    template: Path,
    template_manifest_sha256: str,
    capacity_launch_receipt_sha256: str,
) -> dict[str, Any]:
    """Validate the frozen deployment policy without reading scientific cases."""

    require_deployment_pins()
    require(sha(config_path) == DEPLOYMENT_CONFIG_SHA256,
            "pending-training deployment config digest differs")
    config = read_json(config_path)
    require(isinstance(config, dict) and config.get("schema") == CONFIG_SCHEMA,
            "pending-training deployment config schema differs")
    require(root == REMOTE_ROOT and output == root / OUTPUT_NAME,
            "controller root/output differs from the fixed deployment")
    require(config.get("root") == str(root) and config.get("template") == str(template),
            "controller root/template differs from deployment config")
    require(template_manifest_sha256 == config.get("template_manifest_sha256") == TEMPLATE_MANIFEST_SHA256,
            "template manifest digest differs")
    require(
        capacity_launch_receipt_sha256 == config.get("capacity_launch_receipt_sha256")
        == CAPACITY_LAUNCH_RECEIPT_SHA256
        and is_sha256(capacity_launch_receipt_sha256),
        "capacity launch receipt digest differs",
    )
    require(config.get("wait_timeout_seconds") == WAIT_TIMEOUT_SECONDS
            and config.get("poll_seconds") == POLL_SECONDS,
            "controller wait policy differs")
    require(config.get("capacity_supervisor_pid") == CAPACITY_SUPERVISOR_PID
            and config.get("capacity_worker_pid") == CAPACITY_WORKER_PID,
            "recorded capacity process identities differ")
    require(config.get("capacity_phase_manifest_sha256") == CAPACITY_PHASE_MANIFEST_SHA256,
            "capacity phase manifest pin differs")
    require(config.get("capacity_source_manifest_sha256") == CAPACITY_SOURCE_MANIFEST_SHA256
            and config.get("qualification_done_sha256") == QUALIFICATION_DONE_SHA256,
            "capacity source/qualification pin differs")
    require(config.get("capacity_done_sha256") == CAPACITY_DONE_SHA256,
            "completed capacity-v9 DONE pin differs")
    require(config.get("vjp_qualification_done_sha256") == VJP_QUALIFICATION_DONE_SHA256,
            "VJP qualification pin differs")
    require(config.get("parent_transfer_receipt_sha256")
            == "1b8aea76771de1ff768dee038f5cc55cd33b0ffb1444c0fdebc6f7ada4b441ac",
            "selected parent receipt pin differs")
    path_fields = (
        "capacity_launch_receipt", "capacity_phase_manifest", "capacity_root",
        "capacity_source", "capacity_source_manifest", "capacity_supervisor",
        "parent_transfer_receipt", "qualification_done", "resolved_source",
        "template", "training_launch_receipt", "training_output",
        "training_phase_manifest", "training_supervisor",
    )
    for field in path_fields:
        _absolute_under(root, config.get(field))
    namespaces = {
        "capacity_root": "public-capacity-v9",
        "capacity_source": "public-capacity-src-v9/run_public_capacity_v9.py",
        "capacity_source_manifest": "public-capacity-src-v9/source-manifest.json",
        "capacity_launch_receipt": "public-capacity-launch-v9.json",
        "capacity_phase_manifest": "public-capacity-phases-v9.json",
        "capacity_supervisor": "public-capacity-supervisor-v9",
        "resolved_source": "training-src-v8",
        "template": "training-template-v8",
        "training_supervisor": "mapper-training-supervisor-v4",
        "training_output": "mapper-training-v4",
        "training_launch_receipt": "mapper-training-launch-v4.json",
        "training_phase_manifest": "mapper-training-phases-v4.json",
    }
    require(all(config.get(key) == str(root / relative) for key, relative in namespaces.items()),
            "fixed capacity/training namespace differs")
    validate_training_phases(config, root=root)
    return config


def validate_training_phases(config: Mapping[str, Any], *, root: Path) -> None:
    phases = config.get("phases")
    if not isinstance(phases, list) or len(phases) != 10:
        raise ValueError("training phase count differs")
    expected = [f"smoke-{budget:05d}" for budget in BUDGETS]
    expected += [f"train-{budget:05d}" for budget in BUDGETS]
    require([item.get("name") for item in phases if isinstance(item, dict)] == expected,
            "training phase order differs")
    fixed_args = config.get("preparation_arguments")
    if not isinstance(fixed_args, dict):
        raise ValueError("preparation argument policy differs")
    required_args = {
        "preparation", "audit", "expected-auditor-sha256", "public-manifest", "preparer",
        "source-manifest", "selection", "selection-done", "selection-reservation",
        "selector-source", "capacity-root", "capacity-source", "capacity-source-manifest",
        "parent", "campaign-lock", "gpu-lock-root", "token-chunk-size",
    }
    require(set(fixed_args) == required_args and all(isinstance(value, str) for value in fixed_args.values()),
            "preparation fixed argument inventory differs")
    require(fixed_args["preparer"] == str(root / "preparation-src-v4/prepare_campaign_v4.py")
            and fixed_args["source-manifest"] == str(root / "preparation-src-v4/source-manifest.json")
            and fixed_args["campaign-lock"] == str(root / "campaign.lock")
            and fixed_args["gpu-lock-root"] == "/tmp"
            and all(fixed_args[key] == config[key.replace("-", "_")]
                    for key in ("capacity-root", "capacity-source", "capacity-source-manifest")),
            "fixed preparation/capacity/lease namespace differs")
    for item, expected_name in zip(phases, expected, strict=True):
        if not isinstance(item, dict) or set(item) != {"name", "command"}:
            raise ValueError("training phase schema differs")
        command = item["command"]
        if not isinstance(command, list) or not all(isinstance(value, str) for value in command):
            raise ValueError("training phase command differs")
        require(command[:2] == [str(root / "runtime-v3/bin/python"),
                                str(root / "training-src-v8/run_training_v8.py")],
                "training phase runtime/source differs")
        require(len(command) == 8 + 2 * len(fixed_args),
                "training phase has unreviewed extra arguments")
        mode, budget_text = expected_name.split("-", 1)
        budget = int(budget_text)
        require(_argument(command, "--mode") == mode
                and int(_argument(command, "--budget")) == budget
                and _argument(command, "--token-chunk-size") == "1024",
                "training phase mode/budget/chunk differs")
        require(_argument(command, "--output")
                == str(Path(config["training_output"]) / expected_name),
                "training phase output differs")
        for name, value in fixed_args.items():
            require(_argument(command, f"--{name}") == value,
                    f"training phase fixed argument differs: {name}")


def _capacity_failure(config: Mapping[str, Any]) -> str | None:
    capacity = Path(config["capacity_root"])
    supervisor = Path(config["capacity_supervisor"])
    candidates = (
        capacity / "FAILED.json", capacity / "PARTIAL.json",
        supervisor / "FAILED.json",
        *(capacity / f"budget-{budget:05d}" / "FAILED.json" for budget in BUDGETS),
        *(capacity / f"budget-{budget:05d}" / f"update-{update:02d}" / "FAILED.json"
          for budget in BUDGETS for update in (1, 2)),
    )
    for path in candidates:
        if path.exists():
            return str(path)
    exit_path = supervisor / "public-capacity-exit.json"
    if exit_path.is_file():
        value = read_json(exit_path)
        if not isinstance(value, dict) or value.get("exit_code") != 0:
            return str(exit_path)
    return None


def _budget_files_present(capacity: Path) -> bool:
    return all(_regular_file(path)
               for budget in BUDGETS
               for folder in (capacity / f"budget-{budget:05d}",
                              capacity / f"budget-{budget:05d}" / "update-01",
                              capacity / f"budget-{budget:05d}" / "update-02")
               for path in (folder / "RESERVED.json", folder / "RESULT.json", folder / "DONE.json"))


def verify_budget_terminals(capacity: Path) -> list[dict[str, Any]]:
    """Bind all five stages and both updates before resolving a DONE literal.

    The isolated verifier subsequently replays every numerical/capacity field;
    this first pass establishes the complete immutable file graph.
    """

    require(_regular_file(capacity / "DONE.json") and _budget_files_present(capacity),
            "capacity budget/update terminal product is incomplete")
    root_done = read_json(capacity / "DONE.json")
    require(isinstance(root_done, dict) and root_done.get("schema_version") == CAPACITY_SCHEMA
            and root_done.get("status") == "complete" and root_done.get("capacity_passed") is True,
            "capacity root terminal schema/status differs")
    result = []
    for budget in BUDGETS:
        stage = capacity / f"budget-{budget:05d}"
        for folder, expected_status in ((stage, "capacity_passed"),
                                        (stage / "update-01", "complete"),
                                        (stage / "update-02", "complete")):
            require(not (folder / "FAILED.json").exists(), "capacity stage/update contains failure")
            reserved, report, done = [read_json(folder / name)
                                      for name in ("RESERVED.json", "RESULT.json", "DONE.json")]
            require(all(isinstance(value, dict) and value.get("schema_version") == CAPACITY_SCHEMA
                        for value in (reserved, report, done)), "capacity stage/update schema differs")
            require(report.get("status") == expected_status and done.get("status") == "complete"
                    and done.get("reservation_sha256") == sha(folder / "RESERVED.json")
                    and report.get("reservation_sha256") == sha(folder / "RESERVED.json")
                    and done.get("result_sha256") == sha(folder / "RESULT.json"),
                    "capacity stage/update terminal hash graph differs")
            if folder == stage:
                require(all(type(value.get("budget")) is int and value["budget"] == budget
                            for value in (reserved, report, done)), "capacity budget identity differs")
            else:
                update = 1 if folder.name == "update-01" else 2
                kind = ("zero_gradient_optimizer_priming" if update == 1
                        else "full_four_context_update_with_resident_moments")
                require(all(type(value.get("update")) is int and value["update"] == update
                            and value.get("kind") == kind for value in (reserved, report, done))
                        and reserved.get("budget_reservation_sha256") == sha(stage / "RESERVED.json"),
                        "capacity update identity/budget binding differs")
        result.append({"budget": budget, "done_sha256": sha(stage / "DONE.json"),
                       "result_sha256": sha(stage / "RESULT.json")})
    require(root_done.get("completed_budgets") == result,
            "capacity root terminal does not bind all five completed budgets")
    return result


def capacity_terminal_ready(config: Mapping[str, Any]) -> bool:
    require_capacity_pins()
    capacity = Path(config["capacity_root"])
    supervisor = Path(config["capacity_supervisor"])
    terminal_files = all(_regular_file(path) for path in (
        capacity / "DONE.json",
        supervisor / "DONE.json",
        supervisor / "public-capacity-started.json",
        supervisor / "public-capacity-exit.json",
    ))
    processes_exited = capacity_processes_exited()
    return terminal_files and _budget_files_present(capacity) and processes_exited


def wait_for_capacity(
    config: Mapping[str, Any],
    *,
    monotonic: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
) -> None:
    require_capacity_pins()
    deadline = monotonic() + int(config["wait_timeout_seconds"])
    while True:
        failure = _capacity_failure(config)
        if failure is not None:
            raise RuntimeError(f"recorded capacity attempt failed; no retry: {failure}")
        if capacity_terminal_ready(config):
            return
        if monotonic() >= deadline:
            raise TimeoutError("recorded capacity attempt did not finish within six hours")
        sleeper(int(config["poll_seconds"]))


def verify_capacity_terminal(
    config: Mapping[str, Any], *, capacity_launch_receipt_sha256: str
) -> dict[str, Any]:
    """Verify the one recorded capacity launch and complete supervisor chain."""

    require_capacity_pins()
    require(_capacity_failure(config) is None, "capacity attempt contains failure evidence")
    require(capacity_processes_exited(), "capacity processes have not exited")
    launch_path = Path(config["capacity_launch_receipt"])
    phase_path = Path(config["capacity_phase_manifest"])
    supervisor = Path(config["capacity_supervisor"])
    capacity_done = Path(config["capacity_root"]) / "DONE.json"
    proof_paths = (
        launch_path, phase_path, Path(config["capacity_source_manifest"]), capacity_done,
        supervisor / "RESERVED.json", supervisor / "ADMITTED.json",
        supervisor / "public-capacity-started.json",
        supervisor / "public-capacity-exit.json", supervisor / "DONE.json",
    )
    require(all(_regular_file(path) for path in proof_paths),
            "capacity terminal proof contains absent or linked artifacts")
    require(sha(capacity_done) == CAPACITY_DONE_SHA256,
            "completed capacity-v9 DONE changed")
    require(sha(launch_path) == capacity_launch_receipt_sha256 == CAPACITY_LAUNCH_RECEIPT_SHA256,
            "capacity launch receipt changed")
    require(sha(phase_path) == config.get("capacity_phase_manifest_sha256") == CAPACITY_PHASE_MANIFEST_SHA256,
            "capacity phase manifest changed")
    require(sha(Path(config["capacity_source_manifest"]))
            == config.get("capacity_source_manifest_sha256"),
            "capacity deployed source manifest changed")
    launch, phase = read_json(launch_path), read_json(phase_path)
    reserved = read_json(supervisor / "RESERVED.json")
    admitted = read_json(supervisor / "ADMITTED.json")
    started = read_json(supervisor / "public-capacity-started.json")
    exited = read_json(supervisor / "public-capacity-exit.json")
    done = read_json(supervisor / "DONE.json")
    require(isinstance(launch, dict) and launch.get("pid") == CAPACITY_SUPERVISOR_PID
            and launch.get("source_manifest_sha256") == CAPACITY_SOURCE_MANIFEST_SHA256
            and launch.get("phase_manifest_sha256") == config["capacity_phase_manifest_sha256"]
            and launch.get("capacity_only") is True
            and launch.get("parent_checkpoint_loaded") is False
            and launch.get("experiment_split_read") is False,
            "capacity launch receipt contract differs")
    require(launch.get("vjp_qualification_done_sha256") == VJP_QUALIFICATION_DONE_SHA256,
            "capacity launch VJP qualification differs")
    require(isinstance(phase, dict)
            and phase.get("source") == str(Path(config["capacity_source"]).parent)
            and phase.get("source_manifest_sha256") == CAPACITY_SOURCE_MANIFEST_SHA256
            and phase.get("phases") == [{"name": "public-capacity",
                                          "command": launch.get("capacity_command")}],
            "capacity phase policy differs")
    command = launch.get("capacity_command")
    require(isinstance(command, list) and command[:2] == [
        str(REMOTE_ROOT / "runtime-v3/bin/python"), config["capacity_source"],
    ], "capacity worker runtime/source command differs")
    require(isinstance(reserved, dict) and reserved.get("pid") == CAPACITY_SUPERVISOR_PID
            and reserved.get("phase_manifest_sha256") == config["capacity_phase_manifest_sha256"]
            and reserved.get("source_manifest_sha256") == CAPACITY_SOURCE_MANIFEST_SHA256,
            "capacity supervisor reservation differs")
    require(isinstance(started, dict) and started.get("pid") == CAPACITY_WORKER_PID
            and started.get("command") == launch.get("capacity_command"),
            "capacity worker launch differs")
    require(isinstance(exited, dict) and type(exited.get("exit_code")) is int and exited["exit_code"] == 0,
            "capacity worker exit differs")
    require(isinstance(done, dict) and done.get("phases") == 1,
            "capacity supervisor terminal differs")
    raw_times = (
        launch.get("started"), reserved.get("started"), admitted.get("time"),
        started.get("started"), exited.get("ended"), done.get("completed"),
    )
    times = [_timestamp(value) for value in raw_times]
    require(times == sorted(times), "capacity launch/supervisor timestamps differ")
    budgets = verify_budget_terminals(Path(config["capacity_root"]))
    return {
        "completed_budgets": budgets,
        "capacity_processes_exited": True,
        "capacity_launch_receipt_sha256": sha(launch_path),
        "capacity_phase_manifest_sha256": sha(phase_path),
        "capacity_supervisor_reservation_sha256": sha(supervisor / "RESERVED.json"),
        "capacity_supervisor_admitted_sha256": sha(supervisor / "ADMITTED.json"),
        "capacity_worker_started_sha256": sha(supervisor / "public-capacity-started.json"),
        "capacity_worker_exit_sha256": sha(supervisor / "public-capacity-exit.json"),
        "capacity_supervisor_done_sha256": sha(supervisor / "DONE.json"),
        "capacity_done_sha256": sha(capacity_done),
        "capacity_supervisor_pid": CAPACITY_SUPERVISOR_PID,
        "capacity_worker_pid": CAPACITY_WORKER_PID,
    }


class _NormalizeCapacityPin(ast.NodeTransformer):
    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.target, ast.Name) \
                and node.target.id == "CAPACITY_DONE_SHA256":
            node.value = ast.Constant(value=None)
        return node


def _normalized_ast(source: str) -> str:
    tree = ast.parse(source)
    tree = _NormalizeCapacityPin().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.dump(tree, include_attributes=False)


def resolve_training_source(
    template: Path,
    resolved: Path,
    *,
    template_manifest_sha256: str,
    capacity_done_sha256: str,
) -> dict[str, Any]:
    """Copy the immutable template while changing one reviewed constant literal."""

    require(capacity_done_sha256 == CAPACITY_DONE_SHA256,
            "only the completed capacity-v9 DONE may resolve training")
    manifest_path = template / "source-manifest.json"
    require(template.is_dir() and not template.is_symlink()
            and sha(manifest_path) == template_manifest_sha256,
            "training template/source manifest differs")
    manifest = read_json(manifest_path)
    require(isinstance(manifest, dict) and manifest.get("version") == "training-template-v8"
            and isinstance(manifest.get("files"), dict),
            "training template manifest schema differs")
    require("verify_training_capacity_v4.py" in manifest["files"],
            "training template lacks the capacity verifier")
    require(manifest["files"].get("gpu_lease_supervisor.py") == GPU_SUPERVISOR_SHA256,
            "training template must preserve the nine-lease supervisor")
    require(not resolved.exists() and not resolved.is_symlink(), "resolved training source already exists")
    resolved.mkdir(mode=0o700)
    new_files: dict[str, str] = {}
    verifier_ast: dict[str, str] = {}
    try:
        for relative, expected in manifest["files"].items():
            source = template / relative
            destination = resolved / relative
            require(isinstance(relative, str) and not Path(relative).is_absolute()
                    and ".." not in Path(relative).parts and is_sha256(expected)
                    and source.is_file() and not source.is_symlink() and sha(source) == expected,
                    f"training template file differs: {relative}")
            body = source.read_bytes()
            if relative == "verify_training_capacity_v4.py":
                text = body.decode()
                require(text.count(CAPACITY_SENTINEL) == 1,
                        "capacity verifier sentinel inventory differs")
                replacement = f'CAPACITY_DONE_SHA256: str | None = "{capacity_done_sha256}"'
                patched = text.replace(CAPACITY_SENTINEL, replacement)
                require(_normalized_ast(text) == _normalized_ast(patched),
                        "capacity verifier patch changed more than the DONE literal")
                verifier_ast = {
                    "template_sha256": hashlib.sha256(body).hexdigest(),
                    "resolved_sha256": hashlib.sha256(patched.encode()).hexdigest(),
                }
                body = patched.encode()
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream:
                stream.write(body)
            destination.chmod(0o444)
            new_files[relative] = hashlib.sha256(body).hexdigest()
        require(set(new_files) == set(manifest["files"]), "resolved source inventory differs")
        resolved_manifest = {
            "version": "training-src-v8-resolved",
            "template_manifest_sha256": template_manifest_sha256,
            "capacity_done_sha256": capacity_done_sha256,
            "files": dict(sorted(new_files.items())),
        }
        write_new(resolved / "source-manifest.json", resolved_manifest)
        return {
            "template_manifest_sha256": template_manifest_sha256,
            "resolved_manifest_sha256": sha(resolved / "source-manifest.json"),
            "capacity_done_sha256": capacity_done_sha256,
            "files": len(new_files),
            "capacity_verifier_ast_only_literal_change": True,
            "capacity_verifier": verifier_ast,
        }
    except BaseException:
        # Preserve the failed exclusive namespace for forensic inspection.
        write_new(resolved / "RESOLUTION-FAILED.json", {
            "schema": SCHEMA, "failed": time.time(), "traceback": traceback.format_exc(),
        })
        raise


def _subprocess_environment(source: Path) -> dict[str, str]:
    return {
        **os.environ,
        "USE_TF": "0",
        "USE_FLAX": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "PYTORCH_CUDA_ALLOC_CONF": ALLOCATOR_VALUE,
        "PYTHONPATH": str(source) + os.pathsep + str(source / "research"),
    }


def run_isolated_admission(
    config: Mapping[str, Any], resolved: Path, *, resolved_manifest_sha256: str,
    diagnostic_path: Path | None = None,
) -> dict[str, Any]:
    """Replay full CPU-only qualification, capacity, preparation, and parent checks."""

    python = str(REMOTE_ROOT / "runtime-v3/bin/python")
    script = r'''
import hashlib, json, pathlib, sys
sys.dont_write_bytecode = True
root, config_path, resolved = map(pathlib.Path, sys.argv[1:4])
manifest_sha, expected_config_sha = sys.argv[4:6]
config_bytes = config_path.read_bytes()
assert hashlib.sha256(config_bytes).hexdigest() == expected_config_sha
config = json.loads(config_bytes)
manifest_path = resolved / "source-manifest.json"
assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == manifest_sha
manifest = json.loads(manifest_path.read_bytes())
for name, expected in manifest["files"].items():
    relative = pathlib.Path(name)
    assert not relative.is_absolute() and ".." not in relative.parts
    source = resolved / relative
    assert source.is_file() and source.resolve() == source and not source.is_symlink()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
# Match the real worker: prepare first, without warming the qualification imports.
import run_training_v8 as training
import verify_training_capacity_v4 as verifier
runtime_versions = training.verify_runtime_versions()
execution_policy = training.verify_execution_policy(before_cuda=True)
args = config["preparation_arguments"]
prepared = training.verify_preparation(
    preparation=pathlib.Path(args["preparation"]), audit=pathlib.Path(args["audit"]),
    expected_auditor_sha256=args["expected-auditor-sha256"],
    public_manifest=pathlib.Path(args["public-manifest"]), preparer_path=pathlib.Path(args["preparer"]),
    source_manifest=pathlib.Path(args["source-manifest"]), selection_path=pathlib.Path(args["selection"]),
    selection_done=pathlib.Path(args["selection-done"]),
    selection_reservation=pathlib.Path(args["selection-reservation"]),
    selector_source=pathlib.Path(args["selector-source"]))
training.capacity_admission_policy()
evidence = verifier.verify_training_capacity(
    capacity_root=pathlib.Path(config["capacity_root"]),
    capacity_source=pathlib.Path(config["capacity_source"]),
    capacity_source_manifest=pathlib.Path(config["capacity_source_manifest"]))
vjp = evidence["capacity_vjp_qualification"]
assert vjp["configurations"] == 16
assert vjp["done_sha256"] == config["vjp_qualification_done_sha256"]
assert vjp["all_predeclared_configurations_passed"] is True
# Replay the original 12-case closure only after worker-order admission succeeds.
import run_public_capacity_v3 as original_capacity
import run_public_capacity_v9 as capacity
old_sources = original_capacity.source_index()
qualification = original_capacity.verify_canonical_qualification(
    pathlib.Path(config["qualification_done"]), config["qualification_done_sha256"], old_sources)
assert qualification["configurations"] == 12
sources = capacity.source_index()
verifier.verify_training_capacity_compatibility(
    evidence, current_source_inventory=prepared["admission_source_inventory"],
    training_config=prepared["config"],
    expected_target_placement=training.contiguous_rebalanced_qwen_device_map(80),
    execution_policy=execution_policy)
parent = training.verify_parent_transfer(pathlib.Path(args["parent"]))
provenance = training.runtime_source_provenance(prepared["admission_source_inventory"])
assert not training.torch.cuda.is_initialized()
assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == manifest_sha
for name, expected in manifest["files"].items():
    source = resolved / name
    assert source.resolve() == source and hashlib.sha256(source.read_bytes()).hexdigest() == expected
print(json.dumps({"worker_admission_order": ["preparation", "capacity", "canonical_qualification"],
    "qualification_configurations": qualification["configurations"],
    "vjp_qualification": vjp,
    "capacity_done_sha256": evidence["capacity_done_sha256"],
    "preparation_done_sha256": prepared["preparation_done_sha256"],
    "freshness_done_sha256": prepared["freshness_done_sha256"],
    "parent_transfer": parent, "runtime_source_provenance": provenance,
    "resolved_manifest_sha256": manifest_sha, "cuda_initialized": False,
    "execution_policy": execution_policy, "runtime_versions": runtime_versions,
    "capacity_source_sha256": sources}, sort_keys=True))
'''
    require(is_sha256(DEPLOYMENT_CONFIG_SHA256), "deployment config pin is unresolved")
    assert isinstance(DEPLOYMENT_CONFIG_SHA256, str)
    command = [python, "-c", script, str(REMOTE_ROOT),
               str(REMOTE_ROOT / "pending-training-deployment-config-v4.json"),
               str(resolved), resolved_manifest_sha256, DEPLOYMENT_CONFIG_SHA256]
    completed = subprocess.run(command, cwd=resolved, env=_subprocess_environment(resolved),
                               capture_output=True, text=True, check=False)
    diagnostic = {
        "schema": SCHEMA,
        "command": command,
        "exit_code": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "stdout_sha256": hashlib.sha256(completed.stdout.encode()).hexdigest(),
        "stderr_sha256": hashlib.sha256(completed.stderr.encode()).hexdigest(),
        "deployment_config_sha256": DEPLOYMENT_CONFIG_SHA256,
        "resolved_manifest_sha256": resolved_manifest_sha256,
    }
    if diagnostic_path is not None:
        write_new(diagnostic_path, diagnostic)
    require(completed.returncode == 0, "isolated CPU admission subprocess failed")
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    require(bool(lines), "isolated CPU admission returned no proof")
    proof = json.loads(lines[-1])
    require(proof.get("cuda_initialized") is False
            and proof.get("worker_admission_order") == ["preparation", "capacity", "canonical_qualification"]
            and proof.get("qualification_configurations") == 12
            and proof.get("vjp_qualification", {}).get("configurations") == 16
            and proof.get("vjp_qualification", {}).get("done_sha256") == VJP_QUALIFICATION_DONE_SHA256
            and proof.get("vjp_qualification", {}).get("all_predeclared_configurations_passed") is True
            and proof.get("execution_policy") == EXECUTION_POLICY
            and proof.get("capacity_done_sha256") == sha(Path(config["capacity_root"]) / "DONE.json")
            and proof.get("resolved_manifest_sha256") == resolved_manifest_sha256,
            "isolated CPU admission proof differs")
    return {
        "command": command,
        "stdout_sha256": diagnostic["stdout_sha256"],
        "stderr_sha256": diagnostic["stderr_sha256"],
        "subprocess_diagnostic_sha256": (
            sha(diagnostic_path) if diagnostic_path is not None else None
        ),
        "proof": proof,
    }


def launch_training_supervisor(
    config: Mapping[str, Any], resolved: Path, *, resolved_manifest_sha256: str
) -> dict[str, Any]:
    phase_path = Path(config["training_phase_manifest"])
    receipt_path = Path(config["training_launch_receipt"])
    supervisor = Path(config["training_supervisor"])
    training_output = Path(config["training_output"])
    require(sha(resolved / "gpu_lease_supervisor.py") == GPU_SUPERVISOR_SHA256,
            "training supervisor source differs")
    require(sha(resolved / "source-manifest.json") == resolved_manifest_sha256,
            "resolved training source manifest changed")
    for path in (phase_path, receipt_path, supervisor, training_output):
        require(not path.exists() and not path.is_symlink(), f"training launch namespace already exists: {path}")
    manifest = {
        "source": str(resolved),
        "source_manifest_sha256": resolved_manifest_sha256,
        "phases": config["phases"],
    }
    write_new(phase_path, manifest)
    training_output.mkdir(mode=0o700)
    write_new(training_output / "RESERVED.json", {
        "schema": SCHEMA,
        "status": "parent_namespace_reserved_before_supervisor_launch",
        "created": time.time(),
        "phase_manifest_sha256": sha(phase_path),
        "source_manifest_sha256": resolved_manifest_sha256,
        "expected_child_outputs": [phase["name"] for phase in config["phases"]],
        "one_attempt_only": True,
    })
    python = str(REMOTE_ROOT / "runtime-v3/bin/python")
    command = [python, str(resolved / "gpu_lease_supervisor.py"),
               "--root", str(REMOTE_ROOT), "--manifest", str(phase_path),
               "--output", str(supervisor)]
    log_path = REMOTE_ROOT / "mapper-training-supervisor-v4.log"
    require(not log_path.exists() and not log_path.is_symlink(), "training supervisor log already exists")
    log = log_path.open("xb")
    try:
        child = subprocess.Popen(command, cwd=resolved, env=_subprocess_environment(resolved),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
    finally:
        log.close()
    receipt = {
        "schema": SCHEMA,
        "pid": child.pid,
        "started": time.time(),
        "command": command,
        "phase_manifest_sha256": sha(phase_path),
        "source_manifest_sha256": resolved_manifest_sha256,
        "capacity_done_sha256": sha(Path(config["capacity_root"]) / "DONE.json"),
        "phases": 10,
        "one_attempt_only": True,
    }
    write_new(receipt_path, receipt)
    while True:
        admitted = supervisor / "ADMITTED.json"
        failed = supervisor / "FAILED.json"
        if failed.exists():
            raise RuntimeError("training supervisor failed before admission; no retry")
        if admitted.is_file():
            reservation = supervisor / "RESERVED.json"
            require(reservation.is_file(), "training supervisor admitted without reservation")
            return {
                "training_launch_receipt_sha256": sha(receipt_path),
                "training_phase_manifest_sha256": sha(phase_path),
                "training_supervisor_reservation_sha256": sha(reservation),
                "training_supervisor_admitted_sha256": sha(admitted),
                "training_supervisor_pid": child.pid,
            }
        code = child.poll()
        if code is not None:
            raise RuntimeError(f"training supervisor exited before admission: {code}")
        time.sleep(1)


def execute(
    *, root: Path, output: Path, template: Path, template_manifest_sha256: str,
    capacity_launch_receipt_sha256: str, deployment_config: Path,
) -> dict[str, Any]:
    require(not output.exists() and not output.is_symlink(), "pending-training controller already exists")
    config = validate_deployment_config(
        deployment_config, root=root, output=output, template=template,
        template_manifest_sha256=template_manifest_sha256,
        capacity_launch_receipt_sha256=capacity_launch_receipt_sha256,
    )
    require(sha(Path("/etc/machine-id")) == config.get("machine_sha256"),
            "controller is not on the pinned A100 host")
    predecessor = verify_failed_predecessor(root)
    output.mkdir(mode=0o700)
    write_new(output / "RESERVED.json", {
        "schema": SCHEMA, "status": "waiting_for_recorded_capacity",
        "started": time.time(), "pid": os.getpid(),
        "deployment_config_sha256": sha(deployment_config),
        "template_manifest_sha256": template_manifest_sha256,
        "capacity_launch_receipt_sha256": capacity_launch_receipt_sha256,
        "wait_timeout_seconds": WAIT_TIMEOUT_SECONDS, "poll_seconds": POLL_SECONDS,
        "gpu_work_launched": False,
    })
    try:
        write_new(output / "FAILED-PREDECESSOR.json", {"schema": SCHEMA, **predecessor})
        wait_for_capacity(config)
        capacity = verify_capacity_terminal(
            config, capacity_launch_receipt_sha256=capacity_launch_receipt_sha256)
        write_new(output / "CAPACITY-TERMINAL.json", {"schema": SCHEMA, **capacity})
        resolved = Path(config["resolved_source"])
        source = resolve_training_source(
            template, resolved, template_manifest_sha256=template_manifest_sha256,
            capacity_done_sha256=capacity["capacity_done_sha256"])
        write_new(output / "SOURCE-RESOLVED.json", {"schema": SCHEMA, **source})
        admission = run_isolated_admission(
            config, resolved, resolved_manifest_sha256=source["resolved_manifest_sha256"],
            diagnostic_path=output / "CPU-ADMISSION-SUBPROCESS.json")
        write_new(output / "CPU-ADMISSION.json", {"schema": SCHEMA, **admission})
        require(verify_failed_predecessor(root) == predecessor,
                "failed predecessor evidence changed during CPU admission")
        launch = launch_training_supervisor(
            config, resolved, resolved_manifest_sha256=source["resolved_manifest_sha256"])
        done = {
            "schema": SCHEMA, "status": "training_supervisor_admitted",
            "capacity_terminal_sha256": sha(output / "CAPACITY-TERMINAL.json"),
            "source_resolved_sha256": sha(output / "SOURCE-RESOLVED.json"),
            "cpu_admission_sha256": sha(output / "CPU-ADMISSION.json"),
            "failed_predecessor_sha256": sha(output / "FAILED-PREDECESSOR.json"),
            **launch, "completed": time.time(),
        }
        write_new(output / "DONE.json", done)
        return done
    except BaseException as error:
        write_new(output / "FAILED.json", {
            "schema": SCHEMA, "status": "failed_no_retry", "failed": time.time(),
            "error_type": type(error).__name__,
            "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
            "reservation_sha256": sha(output / "RESERVED.json"),
            "gpu_launch_receipt_exists": Path(config["training_launch_receipt"]).exists(),
        })
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--template-manifest-sha256", required=True)
    parser.add_argument("--capacity-launch-receipt-sha256", required=True)
    parser.add_argument("--deployment-config", type=Path, required=True)
    args = parser.parse_args()
    result = execute(
        root=args.root, output=args.output, template=args.template,
        template_manifest_sha256=args.template_manifest_sha256,
        capacity_launch_receipt_sha256=args.capacity_launch_receipt_sha256,
        deployment_config=args.deployment_config,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
