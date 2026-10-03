from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, cast

import pytest


HERE = Path(__file__).resolve().parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


driver = load("paired_test_evaluation_driver", HERE / "evaluation_driver.py")
builder = load("paired_test_evaluation_builder", HERE / "build_evaluation_protocol.py")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    return {"path": str(path.resolve()), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def bind(path: Path) -> dict:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def endpoint_fixture(tmp_path: Path, arm: str = "sensitivity") -> tuple[dict, dict]:
    checkpoint = tmp_path / "endpoint.pt"
    checkpoint.write_bytes(b"endpoint")
    checkpoint_binding = {"path": str(checkpoint.resolve()), "bytes": checkpoint.stat().st_size,
                          "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    protocol_binding = write_json(tmp_path / "training.json", {"arm": arm})
    result = {
        "schema": "paired-source-training-stage-result/v1", "arm": arm,
        "training_protocol_sha256": protocol_binding["sha256"], "plan_sha256": "a" * 64,
        "parent_checkpoint_sha256": driver.PARENT_SHA256,
        "source_identity": driver.SOURCE_IDENTITY, "target_identity": driver.TARGET_IDENTITY,
        "prepared_sha256": "b" * 64, "capture_manifest_sha256": "c" * 64,
        "updates": 64, "epochs": 4, "case_count": 16, "optimizer_resumed": False,
        "target_parameters_unchanged": True, "quality_certified": False,
        "promotion_allowed": False,
        "checkpoint": {**checkpoint_binding, "step": 64,
            "source_identity": driver.SOURCE_IDENTITY, "target_identity": driver.TARGET_IDENTITY,
            "state_manifest": {"weight": {"sha256": "d" * 64}}},
        "adapter": {"dtype": "torch.float32", "device": "cuda:0", "finite": True,
            "state_manifest": {"weight": {"sha256": "d" * 64}}, "changed_tensors": 1},
    }
    result_binding = write_json(tmp_path / "result.json", result)
    done = {"pid": 999999, "protocol_sha256": protocol_binding["sha256"],
            "result_sha256": result_binding["sha256"]}
    exit_record = {"pid": 999999, "protocol_sha256": protocol_binding["sha256"],
                   "returncode": 0, "driver_running": False, "error": None}
    release = {"gpu_lane_released": True, "pid": 999999,
               "protocol_sha256": protocol_binding["sha256"],
               "result_sha256": result_binding["sha256"],
               "checkpoint_sha256": checkpoint_binding["sha256"]}
    inputs = {"checkpoint": checkpoint_binding, "training_protocol": protocol_binding,
              "endpoint_result": result_binding,
              "endpoint_done": write_json(tmp_path / "DONE.json", done),
              "endpoint_exit": write_json(tmp_path / "exit.json", exit_record),
              "endpoint_release": write_json(tmp_path / "release.json", release)}
    return inputs, result


def test_endpoint_lifecycle_fails_closed_and_binds_checkpoint(tmp_path, monkeypatch):
    inputs, expected = endpoint_fixture(tmp_path)
    monkeypatch.setattr(driver, "dead", lambda pid, label: None)
    assert driver._validate_endpoint("sensitivity", inputs) == expected
    changed = json.loads(Path(inputs["endpoint_exit"]["path"]).read_text())
    changed["driver_running"] = True
    inputs["endpoint_exit"] = write_json(tmp_path / "changed-exit.json", changed)
    with pytest.raises(ValueError, match="completion"):
        driver._validate_endpoint("sensitivity", inputs)


def test_actual_control_endpoint_completion_is_accepted(monkeypatch):
    retrieved = HERE / "retrieved-control-v1"
    checkpoint = HERE / "control-endpoint-v1.pt"
    result_path = retrieved / "train-control-v1/result.json"
    result = json.loads(result_path.read_text())
    checkpoint_binding = {"path": result["checkpoint"]["path"],
        "bytes": checkpoint.stat().st_size, "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    inputs = {"checkpoint": checkpoint_binding,
        "training_protocol": bind(HERE / "training-protocol-control-v1.json"),
        "endpoint_result": bind(result_path),
        "endpoint_done": bind(retrieved / "train-control-v1/DONE.json"),
        "endpoint_exit": bind(retrieved / "train-control-v1.exit.json"),
        "endpoint_release": bind(retrieved / "train-control-v1-release.json")}
    original_check = driver.check
    monkeypatch.setattr(driver, "check", lambda record, label: (
        checkpoint if label == "checkpoint" else original_check(record, label)))
    monkeypatch.setattr(driver, "dead", lambda pid, label: None)
    assert driver._validate_endpoint("control", inputs) == result


def test_actual_original_source_completion_is_accepted(monkeypatch):
    old = (HERE.parent / "counterfactual-logit-diagnostic/cuda-fp32-v1/"
           "retrieved-completion-v4/cuda-v4")
    manifest = old / "source/sources/manifest.json"
    release = (HERE.parent / "counterfactual-logit-diagnostic/cuda-fp32-v1/"
               "experiment-release-cuda-v4.json")
    inputs = {"source_manifest": bind(manifest), "source_done": bind(old / "source-DONE.json"),
              "source_result": bind(old / "source/result.json"),
              "source_exit": bind(old / "stage-source-result.json"),
              "source_release": bind(release)}
    original_check = driver.check
    monkeypatch.setattr(driver, "check", lambda record, label: (
        driver.SOURCE_MANIFEST if label == "source manifest" else original_check(record, label)))
    monkeypatch.setattr(driver, "dead", lambda pid, label: None)
    result = driver._validate_source(inputs)
    assert result["case_count"] == 32
    assert result["capture_count"] == 64


def test_evaluation_plan_preserves_capture_identity_and_binds_endpoint():
    old = {"plan_sha256": driver.CAPTURE_PLAN_SHA256,
           "bindings": {"checkpoint": {"path": "/old"}, "protocol": {"path": "/old-p"}},
           "training_allowed": False}
    endpoint = {"path": "/result", "sha256": "e" * 64, "bytes": 7}
    checkpoint = {"path": "/endpoint", "sha256": "f" * 64, "bytes": 9}
    protocol = {"arm": "control", "inputs": {"checkpoint": checkpoint,
                "endpoint_result": endpoint}, "checkpoint_expectation": {"arm": "control"}}
    current = {"path": "/evaluation.json", "sha256": "1" * 64, "bytes": 11}
    plan = driver.evaluation_plan(old, protocol, current)
    assert old["bindings"]["checkpoint"]["path"] == "/old"
    assert old["plan_sha256"] == driver.CAPTURE_PLAN_SHA256
    assert plan["bindings"]["checkpoint"] == checkpoint
    assert plan["bindings"]["endpoint_stage_result"] == endpoint
    assert plan["paired_source_evaluation"]["capture_plan_sha256"] == driver.CAPTURE_PLAN_SHA256
    body = {key: value for key, value in plan.items() if key != "plan_sha256"}
    assert plan["plan_sha256"] == hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_base_context_requires_exact_inherited_gpu_limits():
    plan = {"plan_sha256": driver.CAPTURE_PLAN_SHA256, "cuda": dict(driver.RESOURCE_LIMITS)}
    driver.validate_base_context(plan)
    plan["cuda"]["minimum_free_bytes"] -= 1
    with pytest.raises(ValueError, match="resource limits"):
        driver.validate_base_context(plan)


def test_execute_passes_old_capture_plan_and_new_evaluation_plan(tmp_path, monkeypatch):
    observed = {}
    capture_plan = {"plan_sha256": driver.CAPTURE_PLAN_SHA256,
                    "bindings": {"runtime_stages.py": {"path": "/stages"},
                                 "checkpoint": {"path": "/parent"},
                                 "protocol": {"path": "/old"}}}
    manifest = tmp_path / "manifest.json"
    checkpoint = tmp_path / "parent.pt"
    manifest.write_text("{}")
    checkpoint.write_bytes(b"parent")
    protocol = {"arm": "parent", "protocol_binding": {"path": "/eval", "sha256": "2" * 64,
                "bytes": 2}, "checkpoint_expectation": {"arm": "parent"},
                "code": {"pair_evaluate": {"path": "/pair-evaluate"}},
                "inputs": {"source_manifest": {"path": str(manifest)},
                           "checkpoint": {"path": str(checkpoint)}}}

    def evaluate(output, new_plan, old_plan, core, device, source, bundle, ckpt, step, arm):
        observed.update(new_plan=new_plan, old_plan=old_plan, source=source, bundle=bundle,
                        checkpoint=ckpt, step=step, arm=arm)
        return {"physical_rows": 384}

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda _: None,
                                                               manual_seed=lambda _: None))
    monkeypatch.setattr(driver, "check", lambda record, label: Path(record["path"]))
    original = SimpleNamespace(
        load_bound_helpers=lambda _: {"scorer": object()}, load_frozen_core=lambda _: {"core": True},
        _load_bound_modules=lambda names, bindings: {"runtime_stages": object()})
    device = SimpleNamespace(configure_torch=lambda _: None)
    boundary = SimpleNamespace(
        load=lambda name, path: SimpleNamespace(evaluate=evaluate),
        write=lambda path, value: path.write_text(json.dumps(value)))
    base = SimpleNamespace(_plan_api=lambda: SimpleNamespace(
        read_bundle=lambda plan, scorer: ("p", "s", "t")))
    assert driver.execute(protocol, capture_plan, original, device, boundary, base, tmp_path) == {
        "physical_rows": 384}
    assert observed["old_plan"] is capture_plan
    assert observed["new_plan"] is not capture_plan
    assert observed["new_plan"]["plan_sha256"] != capture_plan["plan_sha256"]
    assert (observed["step"], observed["arm"], observed["bundle"]) == (4608, "parent", ("p", "s", "t"))


def test_real_capture_boundary_and_base_driver_own_distinct_apis():
    capture = load("paired_real_capture_boundary", HERE / "capture_driver.py")
    base_path = (HERE.parent / "counterfactual-logit-diagnostic/cuda-fp32-v1/cuda_driver.py")
    base = load("paired_real_cuda_base", base_path)
    assert callable(capture.context)
    assert not hasattr(capture, "_plan_api")
    assert callable(base._plan_api)
    plan_api = cast(Any, base._plan_api())
    assert Path(plan_api.__file__).resolve() == base_path.with_name("cuda_plan.py").resolve()
    assert callable(plan_api.read_bundle)


def test_real_base_plan_api_loads_portable_frozen_dev_bundle(tmp_path):
    cuda = HERE.parent / "counterfactual-logit-diagnostic/cuda-fp32-v1"
    base = load("paired_real_cuda_bundle_base", cuda / "cuda_driver.py")
    plan_api = base._plan_api()
    inventory = json.loads((cuda / "portable-input-inventory.json").read_text())
    portable_root = tmp_path / "portable"
    for entry in inventory["portable_files"]:
        destination = portable_root / entry["portable_path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(entry["source_path"])
    files, aliases = plan_api.inventory_records(inventory, portable_root)
    original = json.loads((portable_root / plan_api.ORIGINAL_PLAN).read_text())
    bindings = {name: plan_api.relocate(record, files, aliases)
                for name, record in original["bindings"].items()}
    portable_plan = {"bindings": bindings, "portable_files": files, "path_aliases": aliases,
                     "source_capture": original["source_capture"],
                     "protocol_path": bindings["protocol"]["path"]}
    scorer = load("paired_real_bundle_scorer", Path(bindings["scorer.py"]["path"]))
    try:
        protocol, selection, tokenization = plan_api.read_bundle(portable_plan, scorer)
    finally:
        sys.modules.pop("counterfactual_frozen_driver", None)
    assert len(selection["cases"]) == 32
    assert len(protocol["inventory"]["primary"]) + len(protocol["inventory"]["auxiliary"]) == 384
    assert tokenization["runtime"]["source_identity"] == driver.SOURCE_IDENTITY


def test_evaluation_timeout_is_twice_observed_recipient_runtime_rounded_up():
    record = json.loads((HERE.parent / "counterfactual-logit-diagnostic/cuda-fp32-v1/"
        "retrieved-completion-v4/cuda-v4/stage-recipient-result.json").read_text())
    elapsed = record["finished_unix"] - record["started_unix"]
    assert elapsed == pytest.approx(4001.4563114643097)
    assert math.ceil(2 * elapsed / 100) * 100 == 8100


def test_builder_requires_complete_real_endpoint_evidence(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"not-parent")
    with pytest.raises(ValueError, match="required"):
        builder.build_protocol(arm="control", output=tmp_path / "protocol.json",
            checkpoint=checkpoint, remote_checkpoint=Path("/remote/checkpoint.pt"))
    assert not (tmp_path / "protocol.json").exists()


def test_builder_exclusive_output_precedes_expensive_reads(tmp_path):
    output = tmp_path / "protocol.json"
    output.write_text("preserve")
    with pytest.raises(FileExistsError):
        builder.build_protocol(arm="parent", output=output,
            checkpoint=tmp_path / "missing", remote_checkpoint=Path("/remote/parent.pt"))
    assert output.read_text() == "preserve"


def test_actual_launcher_routes_bound_evaluation_driver(tmp_path, monkeypatch):
    launcher = load("paired_test_evaluation_launcher", HERE / "launch_evaluate.py")
    output = tmp_path / "evaluation"
    protocol = tmp_path / "protocol.json"
    review = tmp_path / "review.json"
    launch_sha = _sha(HERE / "launch_evaluate.py")
    value = {"output": str(output), "timeout_seconds": 8100,
             "code": {"launch": {"sha256": launch_sha},
                      "evaluation_driver": {"path": "/remote/evaluation_driver.py"}}}
    protocol.write_text(json.dumps(value))
    protocol_sha = _sha(protocol)
    review.write_text(json.dumps({"protocol_sha256": protocol_sha,
                                  "verdict": "APPROVE_EVALUATION_EXECUTION"}))
    review_sha = _sha(review)
    observed = {}

    class Process:
        pid = 10101
        returncode = 0

        def __init__(self, command, **kwargs):
            observed["command"] = command

        def wait(self, timeout=None):
            observed["timeout"] = timeout
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(launcher.subprocess, "Popen", Process)
    monkeypatch.setattr(launcher.sys, "argv", ["launch_evaluate.py", "--protocol", str(protocol),
        "--review", str(review), "--protocol-sha256", protocol_sha,
        "--review-sha256", review_sha, "--monitor"])
    launcher.main()
    assert observed["command"][2] == "/remote/evaluation_driver.py"
    assert observed["timeout"] == 8100
