from __future__ import annotations

import ast
import importlib.util
import hashlib
import inspect
import json
import types
from pathlib import Path
from typing import Any, Mapping

import pytest


ROOT = Path(__file__).resolve().parent
STUDY_ROOT = ROOT.parent
RESULTS_ROOT = STUDY_ROOT.parent


def load_driver() -> Any:
    spec = importlib.util.spec_from_file_location(
        "fresh_map_initialize_screen", ROOT / "initialize_screen.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = load_driver()


def accepted_writer_contracts() -> tuple[set[str], set[str], set[str], set[str]]:
    path = RESULTS_ROOT / "qwen-granite-adapter-fit-map-retry-v1" / "fit_probe.py"
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (
        "89c3931f156ffc59ef063d3988f000ab20ffd460b830ce3606944ac576c8e0b2"
    )
    tree = ast.parse(raw)
    saved: dict[str, set[str]] = {}
    manifests: dict[str, set[str]] = {}

    def keys(node: ast.Dict) -> set[str]:
        result = set()
        for key in node.keys:
            assert isinstance(key, ast.Constant) and isinstance(key.value, str)
            result.add(key.value)
        return result

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "save"
            and node.args
            and isinstance(node.args[0], ast.Dict)
        ):
            observed = keys(node.args[0])
            if "source" in observed:
                saved["source"] = observed
            if "target" in observed:
                saved["target"] = observed
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Subscript)
            and isinstance(node.targets[0].value, ast.Name)
            and isinstance(node.value, ast.Dict)
            and node.targets[0].value.id in {"captures", "target_captures"}
        ):
            manifests[node.targets[0].value.id] = keys(node.value)
    return (
        saved["source"],
        saved["target"],
        manifests["captures"],
        manifests["target_captures"],
    )


def test_config_envelope_is_exact() -> None:
    binding = {"path": "/tmp/evidence", "bytes": 1, "sha256": "0" * 64}
    config = {
        key: dict(binding)
        for key in driver.TOP_KEYS
        - {
            "schema",
            "worker_id",
            "seed",
            "code",
            "cuda",
            "lock",
            "limits",
            "output_root",
            "timeout_seconds",
            "inner_timeout_seconds",
            "flags",
        }
    }
    config.update(
        {
            "schema": driver.CONFIG_SCHEMA,
            "worker_id": driver.WORKER,
            "seed": driver.SEED,
            "code": {key: dict(binding) for key in driver.CODE_KEYS},
            "cuda": {
                "gpu_uuid": "GPU-fixed",
                "device": "cuda:0",
                "external_owner_baseline": [],
                **driver.LIMITS,
            },
            "lock": {"path": "/tmp/lock"},
            "limits": driver.LIMITS,
            "output_root": driver.OUTPUT_ROOT,
            "timeout_seconds": driver.TIMEOUT,
            "inner_timeout_seconds": driver.INNER_TIMEOUT,
            "flags": driver.FLAGS,
        }
    )
    raw = json.dumps(config, sort_keys=True).encode()
    import hashlib

    driver.validate_config(config, raw, hashlib.sha256(raw).hexdigest())
    config["timeout_seconds"] = driver.TIMEOUT + 1
    with pytest.raises(driver.InitializationScreenError, match="envelope"):
        driver.validate_config(config, raw, hashlib.sha256(raw).hexdigest())


def test_load_initialization_pairs_uses_same_fd_stats_and_alignment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    case_id = "case-1"
    article = "a" * 64
    source_prefix = [1, 2]
    target_prefix = [1, 2, 3]
    source_trace = [{"purpose": "source"}]
    target_trace = [{"purpose": "target"}]
    source_proof = {"source": True}
    target_proof = {"target": True}
    source = torch.arange(36 * 2 * 2048, dtype=torch.float32).reshape(36, 2, 2048)
    target = torch.arange(40 * 3 * 2048, dtype=torch.float32).reshape(40, 3, 2048)
    source_path, target_path = tmp_path / "source.pt", tmp_path / "target.pt"
    torch.save(
        {
            "source": source,
            "case_id": case_id,
            "article_sha256": article,
            "source_geometry": {"side": "source"},
            "prefix_ids": source_prefix,
            "prefix_sha256": "c" * 64,
            "source_only_trace": source_trace,
            "prefill_proof": source_proof,
        },
        source_path,
    )
    torch.save(
        {
            "schema": "qwen-granite-adapter-fit-target-capture/v1",
            "case_id": case_id,
            "article_sha256": article,
            "target": target,
            "target_geometry": {"side": "target"},
            "prefix_ids": target_prefix,
            "source_trace": target_trace,
            "prefill_proof": target_proof,
            "target_model_identity": driver.TARGET_IDENTITY,
            "target_artifact_manifest_sha256": driver.TARGET_ARTIFACT,
        },
        target_path,
    )

    class Plan:
        @staticmethod
        def to_dense():
            return torch.tensor([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])

    rendering = types.SimpleNamespace(alignment_plan=lambda *_args, **_kwargs: Plan())
    ordered = [
        {
            "case_id": case_id,
            "source_stat": {
                **driver.stat_identity(source_path),
                "case_id": case_id,
                "kind": "source",
            },
            "target_stat": {
                **driver.stat_identity(target_path),
                "case_id": case_id,
                "kind": "target",
            },
            "source_metadata": {
                "file": {
                    "path": str(source_path),
                    "bytes": source_path.stat().st_size,
                    "sha256": "1" * 64,
                },
                "article_sha256": article,
                "shape": list(source.shape),
                "dtype": "torch.float32",
                "source_geometry": {"side": "source"},
                "prefix_ids_sha256": driver.canonical(source_prefix),
                "source_only_trace": source_trace,
                "prefill_proof": source_proof,
                "source_model_identity": driver.SOURCE_IDENTITY,
                "source_artifact_manifest_sha256": driver.SOURCE_ARTIFACT,
                "source_prefill_seconds": 1.0,
            },
            "target_metadata": {
                "file": {
                    "path": str(target_path),
                    "bytes": target_path.stat().st_size,
                    "sha256": "2" * 64,
                },
                "article_sha256": article,
                "shape": list(target.shape),
                "dtype": "torch.float32",
                "target_geometry": {"side": "target"},
                "prefix_ids_sha256": driver.canonical(target_prefix),
                "source_trace": target_trace,
                "prefill_proof": target_proof,
            },
        }
    ]
    pairs = driver.load_initialization_pairs(ordered, rendering, torch)
    assert len(pairs) == 1
    assert tuple(pairs[0]["source"].shape) == (36, 3, 2048)
    assert tuple(pairs[0]["target"].shape) == (40, 3, 2048)
    source_stat = ordered[0]["source_stat"]
    del source_stat["kind"]
    with pytest.raises(driver.InitializationScreenError, match="stat tags changed"):
        driver.load_initialization_pairs(ordered, rendering, torch)
    source_stat["kind"] = "source"
    source_stat["case_id"] = ""
    with pytest.raises(driver.InitializationScreenError, match="stat tags changed"):
        driver.load_initialization_pairs(ordered, rendering, torch)
    source_stat["case_id"] = case_id
    source_stat["case_id"] = "other-case"
    with pytest.raises(driver.InitializationScreenError, match="stat tags changed"):
        driver.load_initialization_pairs(ordered, rendering, torch)
    source_stat["case_id"] = case_id
    ordered[0]["source_stat"]["mtime_ns"] += 1
    with pytest.raises(driver.InitializationScreenError, match="identity changed"):
        driver.load_initialization_pairs(ordered, rendering, torch)

    tagged_source = {
        **driver.stat_identity(source_path),
        "case_id": case_id,
        "kind": "source",
    }
    real_stat_identity = driver.stat_identity

    def changed_after_load(path: Path) -> dict[str, Any]:
        value = real_stat_identity(path)
        value["inode"] += 1
        return value

    monkeypatch.setattr(driver, "stat_identity", changed_after_load)
    with pytest.raises(driver.InitializationScreenError, match="during load"):
        driver._load_statted(tagged_source, torch)


def test_loader_contract_is_extracted_from_accepted_writer() -> None:
    source_payload, target_payload, source_metadata, target_metadata = (
        accepted_writer_contracts()
    )
    assert source_payload == driver.SOURCE_PAYLOAD_KEYS
    assert target_payload == driver.TARGET_PAYLOAD_KEYS
    assert source_metadata == driver.SOURCE_METADATA_KEYS
    assert target_metadata == driver.TARGET_METADATA_KEYS


def test_driver_calls_exact_bound_scoring_api_and_real_physical_zero() -> None:
    torch = pytest.importorskip("torch")
    scoring_path = (
        RESULTS_ROOT
        / "qwen-granite-generalization-v1"
        / "upload-v1"
        / "continuation_scoring.py"
    )
    controls_path = scoring_path.with_name("transfer_controls.py")
    assert hashlib.sha256(scoring_path.read_bytes()).hexdigest() == (
        "f3de16243bf61fec81465c0919f27c0eabbe0eba0c705a4c0f1c4671533936cb"
    )
    assert hashlib.sha256(controls_path.read_bytes()).hexdigest() == (
        "b7f2c03b2e81a8120f2b0f1173a34e0c7e579fae7e9b85c6e83732dcc2b421f8"
    )
    scoring = load_module(scoring_path, "accepted_continuation_scoring")
    signature = inspect.signature(scoring.validate_execution)
    positional = [
        item
        for item in signature.parameters.values()
        if item.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    assert [item.name for item in positional] == [
        "trace",
        "prefix_tokens",
        "continuation_ids",
    ]
    tree = ast.parse((ROOT / "initialize_screen.py").read_bytes())
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "validate_execution"
    ]
    assert len(calls) == 4
    assert all(len(call.args) == len(positional) for call in calls)

    controls = load_module(controls_path, "accepted_transfer_controls")
    source = torch.ones(36, 2, 2048, dtype=torch.float32)
    zero, proof = controls.physical_zero(source, torch)
    assert tuple(zero.shape) == tuple(source.shape)
    assert int(torch.count_nonzero(zero)) == 0
    assert zero.data_ptr() != source.data_ptr()
    assert proof == {
        "control": "physical_pre_adapter_source_zero",
        "method": "zeros_like_float32",
        "shape": [36, 2, 2048],
        "dtype": "float32",
        "nonzero_values": 0,
        "applied_before_adapter": True,
        "input_mutated": False,
    }


def test_writer_shaped_payload_rejects_schema_and_alignment_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    case_id = "case-1"
    article = "a" * 64
    source = torch.ones(36, 2, 2048)
    target = torch.ones(40, 3, 2048)
    source_payload = {
        "source": source,
        "case_id": case_id,
        "article_sha256": article,
        "source_geometry": {"side": "source"},
        "prefix_ids": [1, 2],
        "prefix_sha256": "c" * 64,
        "source_only_trace": [{"purpose": "source"}],
        "prefill_proof": {"source": True},
    }
    target_payload = {
        "schema": "qwen-granite-adapter-fit-target-capture/v1",
        "case_id": case_id,
        "article_sha256": article,
        "target": target,
        "target_geometry": {"side": "target"},
        "prefix_ids": [1, 2, 3],
        "source_trace": [{"purpose": "target"}],
        "prefill_proof": {"target": True},
        "target_model_identity": driver.TARGET_IDENTITY,
        "target_artifact_manifest_sha256": driver.TARGET_ARTIFACT,
    }
    ordered = [
        {
            "case_id": case_id,
            "source_stat": {"case_id": case_id, "kind": "source"},
            "target_stat": {"case_id": case_id, "kind": "target"},
            "source_metadata": {
                "file": {"path": "/source", "bytes": 1, "sha256": "1" * 64},
                "shape": list(source.shape),
                "dtype": "torch.float32",
                "article_sha256": article,
                "source_model_identity": driver.SOURCE_IDENTITY,
                "source_artifact_manifest_sha256": driver.SOURCE_ARTIFACT,
                "source_geometry": source_payload["source_geometry"],
                "prefix_ids_sha256": driver.canonical(source_payload["prefix_ids"]),
                "source_only_trace": source_payload["source_only_trace"],
                "prefill_proof": source_payload["prefill_proof"],
                "source_prefill_seconds": 1.0,
            },
            "target_metadata": {
                "file": {"path": "/target", "bytes": 1, "sha256": "2" * 64},
                "shape": list(target.shape),
                "dtype": "torch.float32",
                "article_sha256": article,
                "target_geometry": target_payload["target_geometry"],
                "prefix_ids_sha256": driver.canonical(target_payload["prefix_ids"]),
                "source_trace": target_payload["source_trace"],
                "prefill_proof": target_payload["prefill_proof"],
            },
        }
    ]

    class Plan:
        dense = torch.tensor([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])

        @classmethod
        def to_dense(cls):
            return cls.dense

    rendering = types.SimpleNamespace(alignment_plan=lambda *_a, **_k: Plan())
    payloads = {"source": source_payload, "target": target_payload}
    monkeypatch.setattr(
        driver, "_load_statted", lambda record, _torch: payloads[record["kind"]]
    )
    assert len(driver.load_initialization_pairs(ordered, rendering, torch)) == 1

    mutations = [
        ("source", "schema", "unexpected"),
        ("source", "prefix_sha256", "not-a-sha"),
        ("target", "target_model_identity", "wrong"),
        ("target", "target_artifact_manifest_sha256", "0" * 64),
        ("target", "article_sha256", "b" * 64),
    ]
    for side, key, value in mutations:
        payloads[side][key] = value
        with pytest.raises(driver.InitializationScreenError, match="capture changed"):
            driver.load_initialization_pairs(ordered, rendering, torch)
        if key == "schema" and side == "source":
            del payloads[side][key]
        elif side == "source":
            payloads[side][key] = source_payload[key] = "c" * 64
        elif key == "target_model_identity":
            payloads[side][key] = driver.TARGET_IDENTITY
        elif key == "target_artifact_manifest_sha256":
            payloads[side][key] = driver.TARGET_ARTIFACT
        else:
            payloads[side][key] = article

    removed = payloads["target"].pop("prefill_proof")
    with pytest.raises(driver.InitializationScreenError, match="capture changed"):
        driver.load_initialization_pairs(ordered, rendering, torch)
    payloads["target"]["prefill_proof"] = removed

    Plan.dense = torch.ones(2, 2)
    with pytest.raises(driver.InitializationScreenError, match="alignment plan"):
        driver.load_initialization_pairs(ordered, rendering, torch)
    Plan.dense = torch.tensor([[1.0, 0.0], [float("nan"), 0.5], [0.0, 1.0]])
    with pytest.raises(driver.InitializationScreenError, match="alignment plan"):
        driver.load_initialization_pairs(ordered, rendering, torch)


def test_actual_capture_metadata_joins_exact_stat_inventory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = json.loads(
        (
            STUDY_ROOT / "initialization-capture-prerequisite-candidate-v1.json"
        ).read_text()
    )
    stats = json.loads(
        (STUDY_ROOT / "initialization-capture-stat-inventory-v1.json").read_text()
    )
    accepted = (
        RESULTS_ROOT
        / "qwen-granite-adapter-fit-map-retry-v1"
        / "retrieved-v1"
        / "run-v1"
    )
    source = json.loads((accepted / "source" / "captures.json").read_text())
    target = json.loads(
        (accepted / "initialization" / "target-captures.json").read_text()
    )
    identities = {row["path"]: row for row in stats["files"]}
    monkeypatch.setattr(
        driver,
        "stat_identity",
        lambda path: {
            key: identities[str(path)][key]
            for key in ("path", "bytes", "device", "inode", "mtime_ns", "mode")
        },
    )
    result = driver._validate_capture_contract(candidate, stats, source, target)
    assert len(result["ordered_pairs"]) == 16
    assert len(result["stat_rows"]) == 32

    changed = json.loads(json.dumps(candidate))
    changed["pairs"][0]["source"]["geometry_sha256"] = "0" * 64
    with pytest.raises(driver.InitializationScreenError, match="binding or identity"):
        driver._validate_capture_contract(changed, stats, source, target)

    changed_source = json.loads(json.dumps(source))
    first = candidate["initializer_contract"]["ordered_case_ids"][0]
    changed_source[first]["source_model_identity"] = "wrong"
    with pytest.raises(driver.InitializationScreenError, match="metadata join"):
        driver._validate_capture_contract(candidate, stats, changed_source, target)

    changed_target = json.loads(json.dumps(target))
    changed_target[first]["unexpected"] = True
    with pytest.raises(driver.InitializationScreenError, match="metadata join"):
        driver._validate_capture_contract(candidate, stats, source, changed_target)


def test_constructs_two_fresh_routes_and_only_initializer_state_changes(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")

    class Adapter(torch.nn.Module):
        def __init__(self, **_dimensions: Any) -> None:
            super().__init__()
            self.encoder = torch.nn.Parameter(torch.ones(2, 2))
            self.decoder = torch.nn.Parameter(torch.ones(2, 2))
            self.x_mean = torch.nn.Parameter(torch.ones(2))
            self.x_scale = torch.nn.Parameter(torch.ones(2))
            self.y_mean = torch.nn.Parameter(torch.ones(2))
            self.y_scale = torch.nn.Parameter(torch.ones(2))
            self.bias = torch.nn.Parameter(torch.ones(2))
            self.residual_down = torch.nn.Parameter(torch.ones(2, 2))
            self.residual_up = torch.nn.Parameter(torch.ones(2, 2))
            self.register_buffer("selected", torch.zeros(40, dtype=torch.int64))

    normalized = tuple(range(40))
    direct = tuple(reversed(range(40)))

    def mapped_class(
        base_class: Any,
        *,
        arm: str,
        route: tuple[int, ...],
        torch: Any,
        diagnostics_sink: dict[str, Any],
        evidence_sink: Any,
    ) -> Any:
        class Mapped(base_class):
            def __init__(self, **kwargs: Any) -> None:
                super().__init__(**kwargs)
                self.selected.copy_(torch.tensor(route, dtype=torch.int64))

            def initialize(self, _pairs: Any, **_kwargs: Any) -> None:
                with torch.no_grad():
                    for name in ("decoder", "x_mean", "x_scale", "y_mean", "y_scale"):
                        getattr(self, name).add_(2)
                diagnostics_sink.update({"arm": arm, "reports": [arm]})
                evidence_sink({"arm": arm, "layer": 0})

        return Mapped

    initializer = types.SimpleNamespace(
        NORMALIZED_ARM=driver.ARMS[0],
        DIRECT_ARM=driver.ARMS[1],
        NORMALIZED_DEPTH=normalized,
        EVALUATED_DIRECT=direct,
        exact_mapped_ridge_adapter_class=mapped_class,
    )
    evidence = {
        arm: tmp_path / f"{index}.jsonl" for index, arm in enumerate(driver.ARMS)
    }
    arms, proof = driver.construct_and_initialize_arms(
        Adapter, {}, initializer, [{}], torch, evidence
    )
    assert tuple(int(x) for x in arms[driver.ARMS[0]].selected) == normalized
    assert tuple(int(x) for x in arms[driver.ARMS[1]].selected) == direct
    assert proof["pre_route_byte_identical"] is True
    assert proof["only_selected_changed_at_route"] is True
    assert proof["common_unfitted_state_identical"] is True
    assert all(path.read_text() for path in evidence.values())


def test_measurement_runs_native_once_then_two_arms_with_physical_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    calls: list[str] = []
    runtime = types.SimpleNamespace(trace=[], model=object())

    def continuation_logits(runtime: Any, _rendered: Any, *args: Any, **kwargs: Any):
        purpose = kwargs.get("purpose") or args[-1]
        calls.append(purpose)
        runtime.trace = [{"purpose": purpose}]
        return torch.zeros(64, 4)

    def prefix_cache(runtime: Any, _rendered: Any, purpose: str):
        calls.append(purpose)
        runtime.trace = [{"purpose": purpose}]
        return torch.ones(1)

    scoring = types.SimpleNamespace(
        validate_execution=lambda *_args, **kwargs: {"purpose": kwargs["purpose"]},
        validate_prefill=lambda *_args, **kwargs: {"purpose": kwargs["purpose"]},
        score_logits=lambda *_args: {
            "kl_native_to_arm": 0.0,
            "nll_delta": 0.0,
            "native_nll": 1.0,
            "arm_nll": 1.0,
            "vocab_size": 4,
            "scored_tokens": 64,
            "target_ids_sha256": "b" * 64,
        },
    )
    modules = {
        "reference": types.SimpleNamespace(
            _trace_cached=lambda *_args: True, require_frozen=lambda *_args: None
        ),
        "fit_probe": types.SimpleNamespace(
            _render=lambda *_args: {
                "prefix_ids": [1, 2, 3],
                "continuation_ids": list(range(64)),
                "target_ids": torch.zeros(64, dtype=torch.int64),
                "geometry": {"target": True},
            }
        ),
        "mesh_rendering": types.SimpleNamespace(
            alignment_plan=lambda *_args, **_kwargs: object()
        ),
        "mesh_architectures": types.SimpleNamespace(
            cache_to_content=lambda *_args: torch.ones(40, 3, 2048),
            content_to_cache=lambda value, _model: value,
        ),
        "continuation_scoring": scoring,
        "transfer_runtime": types.SimpleNamespace(
            continuation_logits=continuation_logits, prefix_cache=prefix_cache
        ),
        "mesh_adapter": types.SimpleNamespace(
            map_content=lambda _adapter, _source, _plan: torch.ones(40, 3, 2048)
        ),
        "transfer_controls": types.SimpleNamespace(
            physical_zero=lambda source, _torch: (
                torch.zeros_like(source),
                {"physical_zero": True},
            )
        ),
        "cache_error_metrics": types.SimpleNamespace(
            compute_case_metrics=lambda *_args: [
                {
                    "layer": layer,
                    "component": component,
                    "sse": 1.0,
                    "sst": 2.0,
                    "normalized_error": 0.5,
                }
                for layer in range(40)
                for component in ("key", "value")
            ]
        ),
    }

    class Arm:
        def to(self, *_args: Any, **_kwargs: Any) -> "Arm":
            return self

    row = driver.measure_case(
        case={
            "id": "case",
            "article_sha256": "a" * 64,
            "prefix_bucket": "approximately-256",
        },
        source_record={
            "source": types.SimpleNamespace(
                to=lambda *_args, **_kwargs: torch.ones(36, 2, 2048)
            ),
            "source_geometry": {"source": True},
        },
        arms={arm: Arm() for arm in driver.ARMS},
        runtime=runtime,
        modules=modules,
        torch=torch,
    )
    assert row["native"]["parity"]["argmax_matches"] == 64
    assert [item["arm"] for item in row["arms"]] == list(driver.ARMS)
    assert all(len(item["metric_rows"]) == 80 for item in row["arms"])
    assert calls[:3] == [
        "frozen_native_full",
        "frozen_native_prefix",
        "frozen_native_cached",
    ]
    assert calls[3:] == [
        f"{driver.ARMS[0]}_mapped",
        f"{driver.ARMS[0]}_physical_zero",
        f"{driver.ARMS[1]}_mapped",
        f"{driver.ARMS[1]}_physical_zero",
    ]


def test_cleanup_preserves_primary_and_records_secondary_failure() -> None:
    primary = RuntimeError("primary")

    def fail() -> None:
        raise ValueError("cleanup")

    failures = driver._run_cleanup_steps(primary, [("release", fail)])
    assert failures == ["release: ValueError: cleanup"]
    assert "secondary cleanup failure" in " ".join(getattr(primary, "__notes__", []))

    with pytest.raises(ValueError, match="cleanup"):
        driver._run_cleanup_steps(None, [("release", fail)])


def test_canonical_empty_cleanup_releases_accepted_cublas_workspace() -> None:
    roster_path = (
        RESULTS_ROOT
        / "qwen-granite-generalization-v1"
        / "upload-v1"
        / "roster_runtime.py"
    )
    assert hashlib.sha256(roster_path.read_bytes()).hexdigest() == (
        "37f493adfbc76700ff21bf97f85d616b02f108a6782869cb0923b7a18ff1f96b"
    )
    roster = load_module(roster_path, "accepted_roster_cleanup")
    events: list[str] = []
    memory = {"allocated": 32 << 20, "reserved": 32 << 20}

    def clear() -> None:
        events.append("clear-cublas")
        memory.update(allocated=0, reserved=0)

    cuda = types.SimpleNamespace(
        synchronize=lambda: events.append("synchronize"),
        empty_cache=lambda: events.append("empty-cache"),
        memory_allocated=lambda: memory["allocated"],
        memory_reserved=lambda: memory["reserved"],
    )
    torch = types.SimpleNamespace(
        _C=types.SimpleNamespace(_cuda_clearCublasWorkspaces=clear), cuda=cuda
    )
    receipt = driver._canonical_empty_cleanup(
        torch,
        roster,
        schema="qwen-granite-fresh-map-initialization-screen-initialization-cleanup/v1",
    )
    assert events == ["synchronize", "clear-cublas", "empty-cache", "synchronize"]
    assert receipt == {
        "schema": "qwen-granite-fresh-map-initialization-screen-initialization-cleanup/v1",
        "allocated_bytes": 0,
        "reserved_bytes": 0,
        "strict_zero": True,
        **driver.FLAGS,
    }

    tree = ast.parse((ROOT / "initialize_screen.py").read_bytes())
    execute = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "execute"
    )
    cleanup_calls = [
        node
        for node in ast.walk(execute)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_canonical_empty_cleanup"
    ]
    assert len(cleanup_calls) == 1
    schemas = {
        keyword.value.value
        for call in cleanup_calls
        for keyword in call.keywords
        if keyword.arg == "schema" and isinstance(keyword.value, ast.Constant)
    }
    assert schemas == {
        "qwen-granite-fresh-map-initialization-screen-initialization-cleanup/v1"
    }
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_write_empty_cleanup"
        for node in ast.walk(execute)
    )


def test_canonical_empty_cleanup_fails_closed_and_preserves_primary() -> None:
    def sync() -> None:
        return None

    valid_torch = types.SimpleNamespace(
        _C=types.SimpleNamespace(_cuda_clearCublasWorkspaces=lambda: None),
        cuda=types.SimpleNamespace(synchronize=sync),
    )
    valid_roster = types.SimpleNamespace(
        _final_cleanup=lambda _torch, _runtime: {
            "allocated_bytes": 0,
            "reserved_bytes": 0,
            "strict_zero": True,
        }
    )
    for torch, roster in (
        (
            types.SimpleNamespace(_C=types.SimpleNamespace(), cuda=valid_torch.cuda),
            valid_roster,
        ),
        (valid_torch, types.SimpleNamespace()),
        (
            types.SimpleNamespace(
                _C=valid_torch._C,
                cuda=types.SimpleNamespace(synchronize=None),
            ),
            valid_roster,
        ),
    ):
        with pytest.raises(driver.InitializationScreenError, match="API changed"):
            driver._canonical_empty_cleanup(torch, roster, schema="schema")

    malformed = types.SimpleNamespace(
        _final_cleanup=lambda _torch, _runtime: {
            "allocated_bytes": True,
            "reserved_bytes": 0,
            "strict_zero": True,
        }
    )
    with pytest.raises(driver.InitializationScreenError, match="receipt changed"):
        driver._canonical_empty_cleanup(valid_torch, malformed, schema="schema")

    inconsistent = types.SimpleNamespace(
        _final_cleanup=lambda _torch, _runtime: {
            "allocated_bytes": 1,
            "reserved_bytes": 0,
            "strict_zero": True,
        }
    )
    with pytest.raises(driver.InitializationScreenError, match="receipt changed"):
        driver._canonical_empty_cleanup(valid_torch, inconsistent, schema="schema")

    primary = RuntimeError("primary")

    def cleanup_failure() -> None:
        raise ValueError("clear failed")

    failing_torch = types.SimpleNamespace(
        _C=types.SimpleNamespace(_cuda_clearCublasWorkspaces=cleanup_failure),
        cuda=types.SimpleNamespace(
            synchronize=sync,
            empty_cache=lambda: None,
            memory_allocated=lambda: 32 << 20,
            memory_reserved=lambda: 32 << 20,
        ),
    )
    roster_path = (
        RESULTS_ROOT
        / "qwen-granite-generalization-v1"
        / "upload-v1"
        / "roster_runtime.py"
    )
    roster = load_module(roster_path, "accepted_roster_cleanup_failure")
    failures = driver._run_cleanup_steps(
        primary,
        [
            (
                "empty CUDA cleanup",
                lambda: driver._canonical_empty_cleanup(
                    failing_torch, roster, schema="schema"
                ),
            )
        ],
    )
    assert failures == ["empty CUDA cleanup: ValueError: clear failed"]
    assert "secondary cleanup failure" in " ".join(getattr(primary, "__notes__", []))


def test_empty_cleanup_persists_false_receipt_and_preserves_primary(
    tmp_path: Path,
) -> None:
    torch = types.SimpleNamespace(
        _C=types.SimpleNamespace(_cuda_clearCublasWorkspaces=lambda: None),
        cuda=types.SimpleNamespace(synchronize=lambda: None),
    )
    roster = types.SimpleNamespace(
        _final_cleanup=lambda _torch, _runtime: {
            "allocated_bytes": 32 << 20,
            "reserved_bytes": 32 << 20,
            "strict_zero": False,
        }
    )
    primary = RuntimeError("primary")
    failures = driver._run_cleanup_steps(
        primary,
        [
            (
                "empty CUDA cleanup",
                lambda: driver._write_empty_cleanup(tmp_path, torch, roster),
            )
        ],
    )
    assert json.loads((tmp_path / "cleanup.json").read_text()) == {
        "schema": "qwen-granite-fresh-map-initialization-screen-empty-cleanup/v1",
        "allocated_bytes": 32 << 20,
        "reserved_bytes": 32 << 20,
        "strict_zero": False,
        **driver.FLAGS,
    }
    assert failures == [
        "empty CUDA cleanup: InitializationScreenError: strict-zero cleanup failed"
    ]
    assert "secondary cleanup failure" in " ".join(getattr(primary, "__notes__", []))


def test_actual_builder_metadata_resolves_nested_normalization_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise real F -> NORM -> E prerequisite code with path/stat remapping only."""

    operate_spec = importlib.util.spec_from_file_location(
        "fresh_map_screen_operator_for_preflight", STUDY_ROOT / "operate_screen.py"
    )
    assert operate_spec and operate_spec.loader
    operate = importlib.util.module_from_spec(operate_spec)
    operate_spec.loader.exec_module(operate)
    transport = operate.accepted_operator()

    class CandidateSnapshots:
        @staticmethod
        def get(path: Path) -> tuple[bytes, dict[str, Any]]:
            if path.name in {
                "driver-independent-review-v1.json",
                "launcher-independent-review-v1.json",
                "collector-independent-review-v1.json",
            }:
                role = path.name.split("-")[0]
                subject = (
                    STUDY_ROOT
                    / {
                        "driver": "initialize_screen.py",
                        "launcher": "launch_screen.py",
                        "collector": "collect_screen.py",
                    }[role]
                )
                subject_raw = subject.read_bytes()
                value = {
                    "approved": True,
                    "reviewed_by": "/root/local_probe_review",
                    role: transport.binding(subject_raw, str(subject)),
                    **driver.FLAGS,
                }
                raw = transport.canonical(value)
                record = transport.binding(raw, str(path))
            else:
                raw = path.read_bytes()
                record = transport.binding(raw, str(path))
            return raw, record

    payload, config_raw = operate.build_payload(transport, CandidateSnapshots())
    config = json.loads(config_raw)
    assert len(payload) > 20

    # Only metadata/code bytes are indexed. Tensor suffixes are never opened.
    roots = (
        STUDY_ROOT,
        RESULTS_ROOT / "qwen-granite-input-normalization-diagnostic-v1",
        RESULTS_ROOT / "qwen-granite-direct-map-quality-v1/evaluation-v1",
        RESULTS_ROOT / "qwen-granite-generalization-v1",
        RESULTS_ROOT / "qwen-granite-adapter-fit-map-retry-v1/retrieved-v1",
    )
    by_sha: dict[str, bytes] = {
        hashlib.sha256(raw).hexdigest(): raw for raw in payload.values()
    }
    stat_rows: dict[str, dict[str, Any]] = {}

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            if {
                "path",
                "bytes",
                "device",
                "inode",
                "mtime_ns",
            } <= set(value):
                stat_rows[str(value["path"])] = {
                    key: value[key]
                    for key in ("path", "bytes", "device", "inode", "mtime_ns", "mode")
                    if key in value
                }
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    for root in roots:
        for path in root.rglob("*"):
            if (
                not path.is_file()
                or path.suffix not in {".py", ".json", ".md"}
                or path.stat().st_size > 20 << 20
            ):
                continue
            raw = path.read_bytes()
            by_sha.setdefault(hashlib.sha256(raw).hexdigest(), raw)
            if path.suffix == ".json":
                try:
                    visit(json.loads(raw))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    pass

    original_load = driver.load_module
    observed_stat_paths: list[str] = []

    def resolve(record: Mapping[str, Any], *_args: Any) -> tuple[Path, bytes]:
        raw = by_sha.get(str(record.get("sha256")))
        if raw is None or len(raw) != record.get("bytes"):
            raise AssertionError(f"missing metadata binding {record}")
        return Path(str(record["path"])), raw

    def stat_only(path: Path) -> dict[str, Any]:
        observed_stat_paths.append(str(path))
        try:
            return dict(stat_rows[str(path)])
        except KeyError as error:
            raise AssertionError(f"unexpected stat path {path}") from error

    def verified_load(name: str, path: Path, raw: bytes) -> Any:
        module = original_load(name, path, raw)
        if hasattr(module, "bound_bytes"):
            module.bound_bytes = resolve
        if hasattr(module, "read_regular"):
            module.read_regular = lambda path: resolve(
                next(
                    record
                    for record in _walk_bindings(config)
                    if record.get("path") == str(path)
                )
            )[1]
        if hasattr(module, "stat_identity"):
            module.stat_identity = stat_only
        if hasattr(module, "load_module"):
            module.load_module = verified_load
        return module

    def _walk_bindings(value: Any):
        if isinstance(value, dict):
            if set(value) == {"path", "bytes", "sha256"}:
                yield value
            for item in value.values():
                yield from _walk_bindings(item)
        elif isinstance(value, list):
            for item in value:
                yield from _walk_bindings(item)

    monkeypatch.setattr(driver, "bound_bytes", resolve)
    monkeypatch.setattr(driver, "stat_identity", stat_only)
    monkeypatch.setattr(driver, "load_module", verified_load)
    validated = driver.validate_prerequisites(config)
    runtime_reference = validated["reference"]
    normalization_reference = validated["normalization_reference"]
    for name in (
        "load_helpers",
        "resource_snapshot",
        "resource_row",
        "read_bound",
        "stat_identity",
    ):
        assert callable(getattr(runtime_reference, name))
    for name in (
        "require_frozen",
        "_adapter_manifest",
        "_load_training_source",
        "_trace_cached",
        "_cleanup",
    ):
        assert callable(getattr(normalization_reference, name))
    assert validated["reference_config"]["parity"] == driver.PARITY
    assert validated["normalization_config"]["schema"].startswith(
        "qwen-granite-input-normalization-"
    )
    assert len(validated["capture"]["stat_rows"]) == 32
    tagged_keys = {
        "path",
        "bytes",
        "device",
        "inode",
        "mtime_ns",
        "mode",
        "case_id",
        "kind",
    }
    assert all(
        set(pair[role]) == tagged_keys
        for pair in validated["capture"]["ordered_pairs"]
        for role in ("source_stat", "target_stat")
    )
    assert len(validated["measurement"]) == 32
    modules = runtime_reference.load_helpers(validated["reference_config"])
    assert sorted(modules) == [
        "continuation_scoring",
        "fit_probe",
        "mesh_adapter",
        "mesh_architectures",
        "mesh_rendering",
        "resource_guard",
        "roster_runtime",
        "selected_layer_training",
        "transfer_controls",
        "transfer_runtime",
    ]
    import torch

    assert torch.cuda.is_initialized() is False
    assert len(observed_stat_paths) == 161
    assert len(set(observed_stat_paths)) == 97
