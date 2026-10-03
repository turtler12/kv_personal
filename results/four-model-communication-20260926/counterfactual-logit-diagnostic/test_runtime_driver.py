from __future__ import annotations

import copy
import fcntl
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import runtime_driver as driver


def _json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, sort_keys=True))


def _record(path: Path) -> dict[str, str]:
    return {"path": str(path.resolve()), "sha256": driver.file_sha256(path)}


def _sized(path: Path) -> dict[str, object]:
    return {**_record(path), "bytes": path.stat().st_size}


def _token_cases() -> list[dict[str, object]]:
    source = {"content_shape": [36, 1, 2048], "content_dtype": "float32"}
    return [
        {
            "case_id": f"case-{index}",
            "geometry": {
                "original": {"source": source},
                "counterfactual": {"source": source},
            },
        }
        for index in range(32)
    ]


def make_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict, Path, SimpleNamespace]:
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    monkeypatch.setattr(driver, "CHECKPOINT_SHA256", driver.file_sha256(checkpoint))
    expected_source_bytes = 32 * 2 * 36 * 2048 * 4
    monkeypatch.setitem(driver.BUDGETS, "expected_source_bytes", expected_source_bytes)

    execution_files = {}
    declared = {}
    for index in range(13):
        name = f"extra_{index}.py"
        if index < len(driver.CORE_ORDER):
            name = f"{driver.CORE_ORDER[index]}.py"
        path = tmp_path / f"execution-{name}"
        path.write_text(f"VALUE = {index}\n")
        execution_files[name] = _record(path)
        declared[name] = execution_files[name]["sha256"]

    environment = driver._environment()
    model_configs: dict[str, dict[str, dict[str, str]]] = {}
    identities = {"qwen3": "source@frozen", "phi3": "target@frozen"}
    models = {}
    for alias in ("qwen3", "phi3"):
        config_path = tmp_path / f"{alias}-config.json"
        generation_path = tmp_path / f"{alias}-generation_config.json"
        _json(config_path, {"model_type": alias})
        _json(generation_path, {"eos_token_id": 1})
        model_configs[alias] = {
            "config": _record(config_path),
            "generation_config": _record(generation_path),
        }
        models[alias] = {
            "identity": identities[alias],
            "artifact_manifest": {
                "files": [
                    {"path": "config.json", "sha256": driver.file_sha256(config_path)},
                    {
                        "path": "generation_config.json",
                        "sha256": driver.file_sha256(generation_path),
                    },
                ]
            }
        }
    manifest = tmp_path / "frozen-manifest.json"
    _json(
        manifest,
        {
            "schema": "four-model-mesh/v1",
            "require_model_integrity": True,
            "device": driver.PINNED["device"],
            "dtype": driver.PINNED["dtype"],
            "attention": driver.PINNED["attention"],
            "maximum_prefix_tokens": 1536,
            "maximum_total_tokens": 2048,
            "models": models,
        },
    )
    config = tmp_path / "config.json"
    _json(
        config,
        {
            "arguments": {"manifest": str(manifest.resolve())},
            "manifest_sha256": driver.file_sha256(manifest),
            "execution_sources": declared,
            "models": models,
            "torch": environment["packages"]["torch"],
            "transformers": environment["packages"]["transformers"],
        },
    )

    selection = tmp_path / "selection.json"
    _json(selection, {"selection": True})
    protocol = tmp_path / "protocol.json"
    tokenization = tmp_path / "tokenization.json"
    source_files: dict[str, Path] = {}
    for name in driver.BOUND_SOURCE_NAMES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name == "runtime_stages.py":
            path.write_text(
                "def run_stage(stage, output, plan, core, bundle):\n"
                "    return {'stage': stage, 'core': sorted(core), 'bundle': len(bundle)}\n"
            )
        else:
            path.write_text(f"VALUE = {name!r}\n")
        source_files[name] = path

    nested_paths: dict[str, Path] = {}
    for name in driver.TOKENIZATION_BINDING_NAMES:
        path = tmp_path / f"nested-{name}.bin"
        path.write_bytes(name.encode())
        nested_paths[name] = path
    nested_paths.update(
        {
            "memory4_config": config,
            "selection_checkpoint": checkpoint,
            "source_config_json": Path(model_configs["qwen3"]["config"]["path"]),
            "source_generation_config_json": Path(
                model_configs["qwen3"]["generation_config"]["path"]
            ),
            "target_config_json": Path(model_configs["phi3"]["config"]["path"]),
            "target_generation_config_json": Path(
                model_configs["phi3"]["generation_config"]["path"]
            ),
            "tokenizer_prepare": source_files["tokenizer_prepare.py"],
            "render_case": Path(execution_files["mesh_rendering.py"]["path"]),
        }
    )
    tokenization_value = {
        "bindings": {name: _sized(path) for name, path in nested_paths.items()},
        "cases": _token_cases(),
        "runtime": {
            "source_identity": identities["qwen3"],
            "target_identity": identities["phi3"],
        },
    }
    _json(tokenization, tokenization_value)
    protocol_value = {
        "selection": {"path": str(selection.resolve()), "sha256": driver.file_sha256(selection)},
        "tokenization": {
            "path": str(tokenization.resolve()),
            "sha256": driver.file_sha256(tokenization),
        },
    }
    _json(protocol, protocol_value)

    bindings = {
        "config": _record(config),
        "checkpoint": _record(checkpoint),
        "manifest": _record(manifest),
        "protocol": _record(protocol),
        "selection": _record(selection),
        "tokenization": _record(tokenization),
        **{name: _record(path) for name, path in source_files.items()},
    }
    lock = tmp_path / ".mps-benchmark.lock"
    lock.touch()
    stat = lock.stat()
    alignment = tmp_path / "alignment"
    alignment.mkdir()
    marker = alignment / "FAILED.json"
    _json(marker, {"passed": False})
    gate_path = tmp_path / "alignment-review.json"
    gate_value = {
        "schema": driver.ALIGNMENT_REVIEW_SCHEMA,
        "independent_review": True,
        "evaluated": True,
        "benchmark_process_exited": True,
        "experiment_output": str(alignment),
        "completion_marker": "FAILED.json",
        "completion_marker_sha256": driver.file_sha256(marker),
    }
    _json(gate_path, gate_value)
    plan = {
        "schema": driver.PLAN_SCHEMA,
        "quality_certified": False,
        "promotion_allowed": False,
        "network_allowed": False,
        **driver.PINNED,
        "budgets": dict(driver.BUDGETS),
        "source_capture": {
            "case_count": 32,
            "artifact_count": 64,
            "bytes": expected_source_bytes,
        },
        "protocol_path": bindings["protocol"]["path"],
        "selection_path": bindings["selection"]["path"],
        "tokenization_path": bindings["tokenization"]["path"],
        "config_path": bindings["config"]["path"],
        "checkpoint_path": bindings["checkpoint"]["path"],
        "manifest_path": bindings["manifest"]["path"],
        "bindings": bindings,
        "execution_files": execution_files,
        "model_configs": model_configs,
        "environment": environment,
        "lock": {"path": str(lock), "device": stat.st_dev, "inode": stat.st_ino},
        "alignment_gate": {
            "experiment_output": str(alignment),
            "review": _record(gate_path),
            "completion_marker": _record(marker),
        },
    }
    plan["plan_sha256"] = driver.canonical_sha256(plan)
    plan_path = tmp_path / "plan.json"
    _json(plan_path, plan)
    review = tmp_path / "runtime-review.json"
    _json(
        review,
        {
            "schema": driver.RUNTIME_REVIEW_SCHEMA,
            "plan_sha256": plan["plan_sha256"],
            "decision": "approved",
            "independent_review": True,
            "reviewed_binding_sha256": {
                name: value["sha256"] for name, value in bindings.items()
            },
        },
    )
    scorer = SimpleNamespace(
        load_protocol=lambda _path: (protocol_value, {"selection": True}, tokenization_value)
    )
    return plan_path, plan, review, scorer


def test_module_load_is_stdlib_only() -> None:
    code = f"import importlib.util,sys; p={str(Path(driver.__file__).resolve())!r}; s=importlib.util.spec_from_file_location('d',p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_write_new_fsyncs_file_and_parent_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    real_fsync = driver.os.fsync

    def observed_fsync(fd: int) -> None:
        driver.os.fstat(fd)
        calls.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(driver.os, "fsync", observed_fsync)
    path = tmp_path / "durable.json"
    driver._write_new(path, {"complete": True})
    assert json.loads(path.read_text()) == {"complete": True}
    assert len(calls) == 2


def test_validate_plan_and_nested_bundle_detect_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_path, plan, _, scorer = make_plan(tmp_path, monkeypatch)
    assert driver.validate_plan(plan_path)["source_capture"]["artifact_count"] == 64
    protocol, selection, tokenization = driver.read_bundle(plan, scorer)  # type: ignore[arg-type]
    assert protocol["selection"]["path"] == plan["selection_path"]
    assert selection == {"selection": True}
    assert len(tokenization["bindings"]) == 18
    Path(tokenization["bindings"]["source_config_json"]["path"]).write_text("changed")
    with pytest.raises(driver.DriverError, match="sized file changed"):
        driver.read_bundle(plan, scorer)  # type: ignore[arg-type]


def test_validate_plan_checks_environment_model_configs_and_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_path, plan, _, _ = make_plan(tmp_path, monkeypatch)
    assert driver.validate_plan(plan_path)["environment"] == driver._environment()
    bad = dict(plan)
    bad["environment"] = json.loads(json.dumps(plan["environment"]))
    bad["environment"]["packages"]["torch"] = "0.0"
    bad["plan_sha256"] = driver.canonical_sha256(
        {key: value for key, value in bad.items() if key != "plan_sha256"}
    )
    bad_path = tmp_path / "bad-plan.json"
    _json(bad_path, bad)
    with pytest.raises(driver.DriverError, match="environment differs"):
        driver.validate_plan(bad_path)
    missing = dict(plan)
    missing["bindings"] = dict(plan["bindings"])
    missing["bindings"].pop("runtime_validate.py")
    missing["plan_sha256"] = driver.canonical_sha256(
        {key: value for key, value in missing.items() if key != "plan_sha256"}
    )
    _json(bad_path, missing)
    with pytest.raises(driver.DriverError, match="binding inventory"):
        driver.validate_plan(bad_path)
    Path(plan["model_configs"]["qwen3"]["config"]["path"]).write_text("changed")
    with pytest.raises(driver.DriverError, match="bound file changed"):
        driver.validate_plan(plan_path)


def test_model_identities_must_match_tokenization_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, plan, _, _ = make_plan(tmp_path, monkeypatch)
    config = json.loads(Path(plan["config_path"]).read_text())
    tokenization = json.loads(Path(plan["tokenization_path"]).read_text())
    driver._validate_model_identities(config, tokenization)
    config["models"]["qwen3"]["identity"] = "different@revision"
    with pytest.raises(driver.DriverError, match="identities differ"):
        driver._validate_model_identities(config, tokenization)


def test_runtime_manifest_is_bound_to_training_config_and_token_budgets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, plan, _, _ = make_plan(tmp_path, monkeypatch)
    config = json.loads(Path(plan["config_path"]).read_text())
    manifest = json.loads(Path(plan["manifest_path"]).read_text())
    record = plan["bindings"]["manifest"]
    driver._validate_runtime_manifest(config, manifest, record)

    invalid_budget = copy.deepcopy(manifest)
    invalid_budget["maximum_prefix_tokens"] = 0
    with pytest.raises(driver.DriverError, match="token budgets"):
        driver._validate_runtime_manifest(config, invalid_budget, record)

    wrong_model = copy.deepcopy(manifest)
    wrong_model["models"]["qwen3"]["identity"] = "different@revision"
    with pytest.raises(driver.DriverError, match="model differs"):
        driver._validate_runtime_manifest(config, wrong_model, record)

    wrong_digest = dict(config)
    wrong_digest["manifest_sha256"] = "0" * 64
    with pytest.raises(driver.DriverError, match="binding changed"):
        driver._validate_runtime_manifest(wrong_digest, manifest, record)


def test_review_and_alignment_gate_bytes_are_frozen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, plan, review, _ = make_plan(tmp_path, monkeypatch)
    assert driver.validate_runtime_review(plan, review)["decision"] == "approved"
    assert driver.validate_alignment_gate(plan)["evaluated"] is True
    Path(plan["alignment_gate"]["review"]["path"]).write_text("{}")
    with pytest.raises(driver.DriverError, match="alignment review"):
        driver.validate_alignment_gate(plan)


def test_active_driver_must_be_the_frozen_bound_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, plan, _, _ = make_plan(tmp_path, monkeypatch)
    with pytest.raises(driver.DriverError, match="active runtime driver differs"):
        driver.validate_active_driver(plan)
    plan["bindings"]["runtime_driver.py"] = _record(Path(driver.__file__))
    driver.validate_active_driver(plan)


def test_lock_is_nonblocking_persistent_and_fd_survives_exec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, plan, _, _ = make_plan(tmp_path, monkeypatch)
    lock = driver._acquire_lock(plan)
    try:
        second = open(plan["lock"]["path"], "r+b")
        with pytest.raises(BlockingIOError):
            fcntl.flock(second.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        second.close()
        code = "import os,sys; s=os.fstat(int(sys.argv[1])); print(f'{s.st_dev}:{s.st_ino}')"
        result = subprocess.run(
            [sys.executable, "-c", code, str(lock.fileno())],
            pass_fds=(lock.fileno(),),
            check=True,
            text=True,
            capture_output=True,
        )
        assert result.stdout.strip() == f"{plan['lock']['device']}:{plan['lock']['inode']}"
        assert Path(plan["lock"]["path"]).exists()
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


def test_process_guard_excludes_self_and_rejects_peer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(driver, "_ancestor_pids", lambda: {10, 11})
    driver.assert_exclusive_gpu_job("10 1 python runtime_driver.py --run\n")
    with pytest.raises(driver.DriverError, match="active"):
        driver.assert_exclusive_gpu_job("99 1 python benchmark_gpu.py --run\n")


def test_source_failure_prevents_recipient_and_preserves_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, plan, review, _ = make_plan(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(driver, "validate_plan", lambda _: plan)
    monkeypatch.setattr(driver, "validate_runtime_review", lambda *_: {})
    monkeypatch.setattr(driver, "validate_alignment_gate", lambda *_: {})
    monkeypatch.setattr(driver, "validate_active_driver", lambda *_: None)
    monkeypatch.setattr(driver, "assert_exclusive_gpu_job", lambda *_: None)
    monkeypatch.setattr(
        driver.shutil, "disk_usage", lambda _: type("D", (), {"free": 100 << 30})()
    )

    def fail(stage: str, **_: object) -> dict:
        calls.append(stage)
        raise driver.DriverError("source exploded")

    monkeypatch.setattr(driver, "_launch_stage", fail)
    output = tmp_path / "run"
    with pytest.raises(driver.DriverError, match="exploded"):
        driver.run_supervisor(tmp_path / "ignored-plan", review, output)
    assert calls == ["source"]
    assert (output / "RUN.json").is_file() and (output / "FAILED.json").is_file()
    assert not (output / "recipient-DONE.json").exists()


def test_supervisor_close_keeps_lock_held_by_inherited_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, plan, review, _ = make_plan(tmp_path, monkeypatch)
    monkeypatch.setattr(driver, "validate_plan", lambda _: plan)
    monkeypatch.setattr(driver, "validate_runtime_review", lambda *_: {})
    monkeypatch.setattr(driver, "validate_alignment_gate", lambda *_: {})
    monkeypatch.setattr(driver, "validate_active_driver", lambda *_: None)
    monkeypatch.setattr(driver, "assert_exclusive_gpu_job", lambda *_: None)
    monkeypatch.setattr(
        driver.shutil, "disk_usage", lambda _: type("D", (), {"free": 100 << 30})()
    )
    children: list[subprocess.Popen[str]] = []

    def launch_then_fail(*_: object, lock_fd: int, **__: object) -> dict:
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            pass_fds=(lock_fd,),
            text=True,
        )
        children.append(child)
        raise driver.DriverError("supervisor interrupted")

    monkeypatch.setattr(driver, "_launch_stage", launch_then_fail)
    second = None
    try:
        with pytest.raises(driver.DriverError, match="interrupted"):
            driver.run_supervisor(tmp_path / "ignored-plan", review, tmp_path / "run")
        child = children[0]
        assert child.poll() is None
        second = open(plan["lock"]["path"], "r+b")
        with pytest.raises(BlockingIOError):
            fcntl.flock(second.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        child.terminate()
        child.wait(timeout=10)
        fcntl.flock(second.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=10)
        if second is not None:
            fcntl.flock(second.fileno(), fcntl.LOCK_UN)
            second.close()


def test_missing_readiness_blocks_before_stage_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_path, _, _, _ = make_plan(tmp_path, monkeypatch)
    imported = []
    monkeypatch.setattr(driver, "_load_module", lambda *_: imported.append(True))
    with pytest.raises(driver.DriverError, match="runtime review"):
        driver.run_internal_stage(
            "source",
            plan_path=plan_path,
            review_path=tmp_path / "absent.json",
            output=tmp_path / "stage",
            lock_fd=-1,
        )
    assert imported == [] and not (tmp_path / "stage").exists()


def test_bound_helpers_set_offline_and_import_exact_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, plan, _, _ = make_plan(tmp_path, monkeypatch)
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    prior = {
        name: sys.modules.pop(name)
        for name in driver.HELPER_ORDER
        if name in sys.modules
    }
    try:
        modules = driver.load_bound_helpers(plan)
        assert tuple(modules) == driver.HELPER_ORDER
        for name, module in modules.items():
            assert Path(str(module.__file__)).resolve() == Path(
                plan["bindings"][f"{name}.py"]["path"]
            )
        assert all(
            driver.os.environ[name] == "1"
            for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
        )
        assert driver.os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    finally:
        for name in driver.HELPER_ORDER:
            sys.modules.pop(name, None)
        sys.modules.update(prior)


def test_frozen_core_imports_exact_paths_without_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, plan, _, _ = make_plan(tmp_path, monkeypatch)
    prior_torch = "torch" in sys.modules
    modules = driver.load_frozen_core(plan)
    try:
        assert tuple(modules) == driver.CORE_ORDER
        for name, module in modules.items():
            assert Path(str(module.__file__)).resolve() == Path(
                plan["execution_files"][f"{name}.py"]["path"]
            )
        if not prior_torch:
            assert "torch" not in sys.modules
        with pytest.raises(driver.DriverError, match="already loaded"):
            driver.load_frozen_core(plan)
    finally:
        for name in driver.CORE_ORDER:
            sys.modules.pop(name, None)


def test_load_frozen_core_detects_provenance_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, plan, _, _ = make_plan(tmp_path, monkeypatch)
    Path(plan["execution_files"]["mesh_data.py"]["path"]).write_text("VALUE = 'changed'\n")
    with pytest.raises(driver.DriverError, match="changed"):
        driver.load_frozen_core(plan)
    for name in driver.CORE_ORDER:
        sys.modules.pop(name, None)
