from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load(name: str = "repeat_eval_test") -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, HERE / "evaluate_phase.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixed_contract_and_keyset() -> None:
    module = load()
    assert module.LABELS == (
        "accepted_endpoint_01536",
        "repeat_pass_endpoint_02496",
    )
    assert module.TIMEOUT == 2400 and module.INNER_TIMEOUT == 2280
    assert module.DIMENSIONS == {
        "source_layers": 36,
        "source_width": 2048,
        "target_layers": 40,
        "target_width": 2048,
        "rank": 256,
        "residual_rank": 64,
    }
    required = {
        "fresh_dev_cases",
        "dev_source_manifest",
        "train_fit_selection",
        "train_fit_source_manifest",
        "train_native_references",
        "accepted_endpoint_01536_checkpoint",
        "repeat_pass_endpoint_02496_checkpoint",
        "comparator",
        "prospective_inputs",
    }
    assert required <= module.TOP_KEYS
    assert {"driver", "launcher", "collector"} == {"driver", "launcher", "collector"}
    source = (HERE / "evaluate_phase.py").read_text()
    assert (
        "/qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/attempt-v1"
        in source
    )
    assert "/qwen-granite-repeat-pass-v1/evaluation-v1/attempt-v1" not in source


def test_real_accepted_1536_checkpoint_metadata_validates() -> None:
    module = load("repeat_eval_real_checkpoint")
    prospective = json.loads((HERE.parent / "prospective-inputs-v1.json").read_bytes())
    binding = dict(
        prospective["accepted_evidence_bindings"]["coverage_960_endpoint_metadata"]
    )
    binding["path"] = str(Path(binding["path"]).resolve())
    metadata = json.loads(Path(binding["path"]).read_bytes())
    config = {
        "accepted_endpoint_01536_metadata": binding,
        "accepted_endpoint_01536_checkpoint": metadata["checkpoint"],
    }
    observed = module.validate_checkpoint_metadata(
        config,
        "accepted_endpoint_01536_checkpoint",
        "accepted_endpoint_01536_metadata",
        "qwen-granite-coverage-960-training-checkpoint/v1",
        "endpoint-01536",
        1536,
    )
    assert observed["cumulative_updates"] == 1536


def test_real_accepted_coverage_training_closure_validates() -> None:
    module = load("repeat_eval_real_acceptance")
    prospective = json.loads((HERE.parent / "prospective-inputs-v1.json").read_bytes())
    evidence = prospective["accepted_evidence_bindings"]
    config = {}
    for target, source in (
        ("coverage_training_acceptance", "coverage_960_training_acceptance"),
        ("coverage_training_result", "coverage_960_training_result"),
        ("coverage_training_physical_closure", "coverage_960_training_physical_closure"),
    ):
        config[target] = dict(evidence[source])
        config[target]["path"] = str(Path(config[target]["path"]).resolve())
    result, physical = module.validate_acceptance(
        config,
        "coverage_training",
        "qwen-granite-coverage-960-training",
        "ACCEPT_VALID_COVERAGE_960_TRAINING_PHASE",
        "PASS_COVERAGE_960_TRAINING_PHYSICAL_CLOSURE",
    )
    assert result["cumulative_updates"] == 1536
    assert physical["new_endpoint_files_rehashed"] == 1


def raw_measurement() -> dict[str, object]:
    evidence = {
        "suffix_proof": {"execution_kind": "cached_suffix", "scored_tokens": 64},
        "suffix_trace": [{"cache_present": True, "prefix_tokens_forwarded": 0}],
    }
    arms = {
        name: {"metrics": {"kl_native_to_arm": 0.1, "nll_delta": 0.01}, **evidence}
        for name in (
            "mapped_correct_source",
            "physical_source_zero",
            "within_bucket_wrong_source",
            "seeded_untrained",
        )
    }
    arms["native_cached"] = {
        "metrics": {"kl_native_to_arm": 0.0, "nll_delta": 0.0},
        "parity": {"passed": True, "kl": 0.0, "nll_delta": 0.0, "argmax_matches": 64},
        **evidence,
    }
    return {"case_id": "case", "article_sha256": "a" * 64, "arms": arms}


def test_scope_rows_retain_accepted_shapes() -> None:
    module = load("repeat_eval_scope_rows")
    case = {
        "id": "case",
        "article_sha256": "a" * 64,
        "prefix_bucket": "approximately-256",
        "granite_prefix_quantile_stratum": "q1",
    }
    dev = module.normalized_row(raw_measurement(), case, scope="dev", selection=None)
    selection = {"case_id": "case", "wrong_source_case_id": "donor"}
    train = module.normalized_row(
        raw_measurement(), case, scope="train", selection=selection
    )
    assert set(dev) == {"case_id", "article_sha256", "bucket", "parity", "arms", *module.FLAGS}
    assert train["scope"] == "training_fit_diagnostic"
    assert train["selection"] == selection
    assert train["granite_prefix_quantile_stratum"] == "q1"
    assert "candidate" not in dev and "candidate" not in train


def test_normalized_rows_complete_frozen_comparator() -> None:
    module = load("repeat_eval_comparator_integration")
    fixture_spec = importlib.util.spec_from_file_location(
        "repeat_eval_comparator_fixture", HERE / "test_compare_repeat_pass.py"
    )
    assert fixture_spec and fixture_spec.loader
    fixture = importlib.util.module_from_spec(fixture_spec)
    fixture_spec.loader.exec_module(fixture)
    rows, cases = fixture.measured()

    normalized: dict[str, dict[str, list[dict[str, object]]]] = {
        scope: {candidate: [] for candidate in fixture.subject.CANDIDATES}
        for scope in fixture.subject.SCOPES
    }
    for scope in fixture.subject.SCOPES:
        for candidate in fixture.subject.CANDIDATES:
            for row, case in zip(rows[scope][candidate], cases[scope], strict=True):
                raw_arms = {}
                for name, arm in row["arms"].items():
                    raw_arms[name] = {
                        "metrics": {
                            "kl_native_to_arm": arm["kl"],
                            "nll_delta": arm["nll_delta"],
                        },
                        **arm["evidence"],
                    }
                raw_arms["native_cached"]["parity"] = row["parity"]
                normalized[scope][candidate].append(
                    module.normalized_row(
                        {
                            "case_id": row["case_id"],
                            "article_sha256": row["article_sha256"],
                            "arms": raw_arms,
                        },
                        case,
                        scope=scope,
                        selection=row.get("selection"),
                    )
                )

    summary = fixture.subject.summarize(normalized, cases)
    assert summary["classification"] == "REPEAT_PASS_RELATIVE_EVIDENCE_SUPPORTED"


def test_historical_native_loader_is_stat_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    module = load("repeat_eval_historical_native")
    path = tmp_path / "old-native.pt"
    path.write_bytes(b"historical")
    stat = module.stat_identity(path)
    record = {
        "case_id": "case",
        "file": {"path": str(path), "bytes": len(b"historical"), "sha256": "f" * 64},
        "shape": [1, 64, 49159],
        "dtype": "torch.float32",
        "target_ids_sha256": module.canonical(list(range(64))),
    }

    class Tensor:
        ndim = 3
        shape = (1, 64, 49159)
        dtype = "torch.float32"

    fake_torch = SimpleNamespace(
        load=lambda *_args, **_kwargs: {
            "case_id": "case",
            "logits": Tensor(),
            "target_ids": list(range(64)),
        },
        isfinite=lambda _value: SimpleNamespace(all=lambda: True),
    )
    monkeypatch.setattr(module, "sha256", lambda _path: (_ for _ in ()).throw(AssertionError("hashed")))
    result = module.historical_native_references(
        {
            "train_native_manifest": {"records": [record]},
            "train_native_stats": [stat],
            "scopes": {"train": {"cases": [{"id": "case"}]}},
        },
        fake_torch,
    )
    assert result["case"]["file"] == record["file"]


def test_cpu_receipt_reports_both_scopes_without_tensor_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = load("repeat_eval_cpu_receipt")
    monkeypatch.setattr(module, "validate_config", lambda *_args: {})
    monkeypatch.setattr(module, "load_helpers", lambda _config: {name: object() for name in module.HELPERS})
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False)))
    config = tmp_path / "config.json"
    config.write_text("{}")
    receipt = module.validate_only(config, "a" * 64)
    assert receipt["scope_cases_verified"] == {"dev": 64, "train": 64}
    assert receipt["source_files_statted"] == 128
    assert receipt["historical_native_files_statted"] == 64
    assert receipt["tensor_values_loaded"] == 0
    assert receipt["imported_helpers"] == sorted(module.HELPERS)
    assert all(receipt[key] is False for key in module.FLAGS)


def real_config() -> dict[str, Any]:
    return json.loads(
        (HERE.parent / "evaluation-v1/protocol-gh200-v1.json").read_bytes()
    )


def mock_physical_observations(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    *,
    owner_pid: int | None,
) -> None:
    original_read = Path.read_text

    def read_text(
        path: Path, encoding: str | None = None, errors: str | None = None
    ) -> str:
        if str(path) == "/proc/meminfo":
            return "MemAvailable: 70000000 kB\n"
        if str(path) == "/proc/self/status":
            return "VmRSS: 1000000 kB\n"
        return original_read(path, encoding=encoding, errors=errors)

    def check_output(command: list[str], **_kwargs: object) -> str:
        if any("query-compute-apps" in part for part in command):
            if owner_pid is None:
                return ""
            return f"GPU-6921986c-762e-7cca-b03f-abc354e13109, {owner_pid}, 1024\n"
        if any("query-gpu" in part for part in command):
            return "GPU-6921986c-762e-7cca-b03f-abc354e13109, 60000, 98304\n"
        raise AssertionError(command)

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(module.subprocess, "check_output", check_output)
    monkeypatch.setattr(
        module.shutil, "disk_usage", lambda _path: SimpleNamespace(free=100 << 30)
    )


def test_real_gh200_config_uses_owner_baseline_without_protected_pid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load("repeat_eval_gh200_resources")
    config = real_config()
    assert config["cuda"]["external_owner_baseline"] == []
    assert "protected_pid" not in config["cuda"]
    mock_physical_observations(monkeypatch, module, owner_pid=None)

    observed = module.observe_resources(config, admission=True)

    assert observed["processes"] == []
    assert observed["own_bytes"] == 0
    assert observed["gpu"]["uuid"] == config["cuda"]["gpu_uuid"]


def test_frozen_h_style_guard_reproduces_failure_but_repaired_row_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load("repeat_eval_resource_callback")
    config = real_config()
    guard_path = (
        HERE.parents[1]
        / "qwen-granite-generalization-v1/upload-v1/resource_guard.py"
    )
    spec = importlib.util.spec_from_file_location("frozen_resource_guard", guard_path)
    assert spec and spec.loader
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    pid = module.os.getpid()
    mock_physical_observations(monkeypatch, module, owner_pid=pid)
    monkeypatch.setattr(
        guard,
        "host_memory",
        lambda: {"available_bytes": 70 << 30, "process_rss_bytes": 1 << 30},
    )
    monkeypatch.setattr(guard.subprocess, "check_output", module.subprocess.check_output)
    monkeypatch.setattr(
        guard.shutil, "disk_usage", lambda _path: SimpleNamespace(free=100 << 30)
    )
    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            memory_allocated=lambda: 10,
            memory_reserved=lambda: 20,
            max_memory_allocated=lambda: 30,
            max_memory_reserved=lambda: 40,
        )
    )

    with pytest.raises(KeyError, match="protected_pid"):
        guard.resources(config, admission=False)
    row = module.resource_row(config, torch, "target-model-loaded")

    assert row["stage"] == "target-model-loaded"
    assert row["processes"] == [{"pid": pid, "used_bytes": 1 << 30}]
    assert row["own_bytes"] == 1 << 30
    assert row["peak_reserved_bytes"] == 40


def test_all_resource_stages_resolve_to_local_callback() -> None:
    tree = ast.parse((HERE / "evaluate_phase.py").read_text())
    calls = [node.func for node in ast.walk(tree) if isinstance(node, ast.Call)]
    local = [
        node
        for node in calls
        if isinstance(node, ast.Name) and node.id == "resource_row"
    ]
    inherited = [
        node
        for node in calls
        if isinstance(node, ast.Attribute) and node.attr == "resource_row"
    ]
    assert len(local) == 7
    assert inherited == []


def test_execute_cleans_loaded_runtime_when_first_resource_row_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = load("repeat_eval_execute_cleanup")
    config = real_config()
    config["output_root"] = (
        "/home/ubuntu/model-mesh-20260926/qwen-granite-repeat-pass-v1/"
        "evaluation-resource-contract-v1/attempt-v1"
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    checkpoint_stats = {
        name: {"path": config[name]["path"]}
        for name in (
            "accepted_endpoint_01536_checkpoint",
            "repeat_pass_endpoint_02496_checkpoint",
            "seeded_untrained_checkpoint",
        )
    }
    accepted_manifest = {"schema": "accepted-model-manifest"}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"models": {"granite": {}}}))
    runtime = SimpleNamespace(
        identity=module.TARGET_IDENTITY,
        model_artifacts_sha256=module.TARGET_ARTIFACT,
        model=object(),
    )
    built: list[object] = []
    cleaned: list[tuple[object, Path]] = []

    def build_runtime(*_args: object, **_kwargs: object) -> object:
        built.append(runtime)
        return runtime

    def cleanup(
        _torch: object, _roster: object, value: object, path: Path
    ) -> dict[str, object]:
        receipt = {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
        module.write(path, receipt)
        cleaned.append((value, path))
        return receipt

    roster = SimpleNamespace(_validate_execution_domain=lambda *_args: None)
    mods = {
        "roster_runtime": roster,
        "selected_layer_training": SimpleNamespace(build_bf16_runtime=build_runtime),
        "mesh_rendering": object(),
        "fit_probe": SimpleNamespace(
            _manifest=lambda *_args: accepted_manifest,
            _cleanup=cleanup,
        ),
    }
    cuda = SimpleNamespace(
        matmul=SimpleNamespace(allow_tf32=True),
        memory_allocated=lambda: 0,
        memory_reserved=lambda: 0,
        max_memory_allocated=lambda: 0,
        max_memory_reserved=lambda: 0,
    )
    fake_torch = SimpleNamespace(
        use_deterministic_algorithms=lambda _value: None,
        are_deterministic_algorithms_enabled=lambda: True,
        backends=SimpleNamespace(
            cuda=cuda, cudnn=SimpleNamespace(allow_tf32=True)
        ),
        manual_seed=lambda _value: None,
        cuda=SimpleNamespace(
            manual_seed_all=lambda _value: None,
            set_device=lambda _value: None,
            get_device_properties=lambda _value: SimpleNamespace(
                total_memory=96 << 30
            ),
            set_per_process_memory_fraction=lambda *_args: None,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", config["cuda"]["gpu_uuid"])
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(
        module,
        "validate_config",
        lambda *_args: {
            "checkpoint_stats": checkpoint_stats,
            "accepted_model_manifest": accepted_manifest,
        },
    )
    monkeypatch.setattr(module, "load_helpers", lambda _config: mods)
    monkeypatch.setattr(
        module,
        "observe_resources",
        lambda _config, *, admission: {
            "free_disk_bytes": 100 << 30,
            "processes": [],
            "own_bytes": 0,
            "gpu": {},
            "host_memory": {},
            "unix": 1.0,
        },
    )
    monkeypatch.setattr(module, "stat_check", lambda value: Path(value["path"]))
    monkeypatch.setattr(module, "stat_identity", lambda path: {"path": str(path)})
    monkeypatch.setattr(module, "check", lambda _value: manifest_path)
    stages: list[str] = []

    def fail_resource(_config: object, _torch: object, stage: str) -> object:
        stages.append(stage)
        raise module.EvaluationPhaseError("forced first resource failure")

    monkeypatch.setattr(module, "resource_row", fail_resource)
    output = tmp_path / "run-v1"
    with pytest.raises(module.EvaluationPhaseError, match="forced first resource"):
        module.execute(config_path, "a" * 64, output)

    assert built == [runtime]
    assert stages == ["target-model-loaded"]
    assert cleaned == [(runtime, output / "cleanup-error-state.json")]
    assert json.loads((output / "cleanup-error-state.json").read_text()) == {
        "allocated_bytes": 0,
        "reserved_bytes": 0,
        "strict_zero": True,
    }
    assert not (output / "result.json").exists()
    assert not (output / "resources.jsonl").exists()
    assert list((output / "native").iterdir()) == []
    assert list((output / "evaluation").iterdir()) == []
