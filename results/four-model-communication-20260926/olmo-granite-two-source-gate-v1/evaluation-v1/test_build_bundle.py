from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent


def load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_actual_build_is_blocked_before_training_acceptance() -> None:
    builder = load("cache_eval_builder_blocked", ROOT / "build_bundle.py")
    with pytest.raises(ValueError, match="regular metadata/code file required"):
        builder.inputs()


def test_temp_build_roundtrips_through_frozen_generic_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = load("cache_eval_builder_roundtrip", ROOT / "build_bundle.py")
    operator = load("cache_eval_operator_roundtrip", ROOT / "operate.py")
    root = tmp_path / "study/evaluation-v1"
    root.mkdir(parents=True)
    transport_source = tmp_path / "qwen-phi-pre-keynorm-cuda-reference-v1/operate.py"
    transport_source.parent.mkdir()
    transport_source.write_bytes(
        (
            ROOT.parent.parent / "qwen-phi-pre-keynorm-cuda-reference-v1/operate.py"
        ).read_bytes()
    )
    payloads = {
        "evaluate_phase.py": b"# driver\n",
        "launch_evaluation.py": b"# launcher\n",
    }
    monkeypatch.setattr(builder, "ROOT", root)
    monkeypatch.setattr(builder, "REMOTE_ROOT", operator.REMOTE)
    monkeypatch.setattr(builder, "REMOTE", operator.REMOTE / "code-v1")
    monkeypatch.setattr(builder, "inputs", lambda: {})
    monkeypatch.setattr(
        builder,
        "protocol",
        lambda _resolved: (
            {"schema": "fixture/v1", "worker_id": "h100"},
            dict(payloads),
        ),
    )
    result = builder.build()
    monkeypatch.setattr(operator, "ROOT", root)
    base = operator.transport()
    manifest, _, _, config_sha = base._local_bundle("h100")
    assert result["files"] == len(manifest["files"]) == 3
    assert config_sha == result["config"]["sha256"]
    assert manifest["contains_tensors"] is False


def test_snapshot_rejects_symlink_and_atomic_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = load("cache_eval_builder_snapshot", ROOT / "build_bundle.py")
    target = tmp_path / "target.json"
    target.write_bytes(b'{"value":1}')
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="regular metadata"):
        builder.read_bound(link)
    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(b'{"value":2}')
    original = builder.os.fstat
    calls = 0

    def replace_after_read(descriptor: int):
        nonlocal calls
        calls += 1
        observed = original(descriptor)
        if calls == 2:
            replacement.replace(target)
        return observed

    monkeypatch.setattr(builder.os, "fstat", replace_after_read)
    with pytest.raises(ValueError, match="changed during read"):
        builder.read_bound(target)


def test_protocol_contract_matches_producer_top_keys() -> None:
    builder_source = (ROOT / "build_bundle.py").read_text()
    producer = load("cache_eval_producer_contract", ROOT / "evaluate_phase.py")
    assert producer.LABELS == (
        "contemporaneous_primary_pure_kl",
        "two_source_scalar_gate_pure_kl",
    )
    assert producer.TIMEOUT == 1800 and producer.INNER_TIMEOUT == 1680
    tree = ast.parse(builder_source)
    protocol = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "protocol"
    )
    config_assignment = next(
        node
        for node in ast.walk(protocol)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "config"
            for target in node.targets
        )
        and isinstance(node.value, ast.Dict)
    )
    assert isinstance(config_assignment.value, ast.Dict)
    configured = {
        key.value
        for key in config_assignment.value.keys
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    }
    assert configured == producer.TOP_KEYS


def test_protocol_uses_recovered_endpoint_and_seeded_stats_directly() -> None:
    builder = load("two_source_recovery_protocol", ROOT / "build_bundle.py")
    producer = load("two_source_recovery_producer", ROOT / "evaluate_phase.py")
    arms = producer.LABELS
    payloads = {name: (name + "\n").encode() for name in builder.TRANSPORTED}
    reference_helpers = {
        name: {"path": f"/remote/{name}.py", "bytes": 1, "sha256": name * 0 + "a" * 64}
        for name in producer.HELPERS - {"exact_zero_gate"}
    }
    exact_gate = {
        "path": "/remote/exact_zero_gate.py",
        "bytes": 1,
        "sha256": "7322d6018f5facea94661a66e1637123956d659f9114581e121548d094b7be65",
    }
    values = {
        builder.REFERENCE_PROTOCOL: {
            "helpers": reference_helpers,
            "manifest": {
                "path": "/remote/manifest.json",
                "bytes": 1,
                "sha256": "m" * 64,
            },
            "cuda": {
                "device": "cuda:0",
                "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
                "protected_pid": 68068,
                "minimum_free_bytes": 50 << 30,
                "allocator_limit_bytes": 44 << 30,
                "process_ceiling_bytes": 43 << 30,
                "minimum_host_available_bytes": 64 << 30,
                "process_rss_ceiling_bytes": 64 << 30,
                "disk_reserve_bytes": 30 << 30,
            },
            "lock": {"path": "/remote/lock", "device": 1, "inode": 2},
            "models": {"source": {}, "target": {}},
        },
        builder.TRAINING / "protocol-h100-v1.json": {
            "helpers": {"exact_zero_gate": exact_gate},
            "secondary_mapping": [1] * 40,
        },
    }
    raws: dict[Path, bytes] = {}
    endpoints = {}
    endpoint_stats = {}
    metadata_paths = {
        arms[0]: builder.TRAINING
        / "failure-metadata-v1/run-v1/training/contemporaneous_primary_pure_kl/adapter-endpoint-contemporaneous_primary_pure_kl-02048.json",
        arms[1]: builder.TRAINING
        / "failure-metadata-v1/run-v1/training/two_source_scalar_gate_pure_kl/adapter-endpoint-two_source_scalar_gate_pure_kl-02048.json",
    }
    for index, arm in enumerate(arms, 1):
        raw = ("endpoint-" + arm).encode()
        raws[metadata_paths[arm]] = raw
        metadata = {
            "path": f"/remote/{arm}.json",
            "bytes": len(raw),
            "sha256": __import__("hashlib").sha256(raw).hexdigest(),
        }
        checkpoint = {
            "path": f"/remote/{arm}.pt",
            "bytes": 100 + index,
            "sha256": str(index) * 64,
        }
        stat_row = {
            "path": checkpoint["path"],
            "bytes": checkpoint["bytes"],
            "device": 10,
            "inode": 20 + index,
            "mtime_ns": 30,
        }
        endpoints[arm] = {
            "checkpoint": checkpoint,
            "metadata": metadata,
            "stat_identity": stat_row,
        }
        endpoint_stats[arm] = stat_row
    seeded_path = (
        builder.REFERENCE
        / "initialization-trace-retry-v1/retrieved-initialization-v1/run-v1/initialization/adapter-seeded-untrained.json"
    )
    seeded_checkpoint = {
        "path": "/remote/seeded.pt",
        "bytes": 103,
        "sha256": "3" * 64,
    }
    values[seeded_path] = {"checkpoint": seeded_checkpoint}
    raws[seeded_path] = b"seeded"
    seeded_proof = seeded_path.parent / "seeded-control-proof.json"
    raws[seeded_proof] = b"proof"
    model_before = builder.TRAINING / "failure-metadata-v1/run-v1/model-before.json"
    raws[model_before] = b"model"
    capture_root = builder.CAPTURE / "retrieved-capture-recovered-endpoints-v1/run-v1"
    raws[capture_root / "result.json"] = b"capture-result"
    raws[capture_root / "source/combined-manifest.json"] = b"capture-manifest"
    recovery_result_path = builder.RECOVERY / "recovery-result-v1.json"
    recovery_physical_path = builder.RECOVERY / "recovery-physical-closure-v1.json"
    values[recovery_result_path] = {"endpoints": endpoints}
    values[recovery_physical_path] = {
        "endpoint_stats": endpoint_stats,
        "historical_checkpoint_stats": {
            seeded_checkpoint["path"]: {
                "path": seeded_checkpoint["path"],
                "bytes": seeded_checkpoint["bytes"],
                "device": 10,
                "inode": 24,
                "mtime_ns": 30,
            }
        },
    }
    for path in (recovery_result_path, recovery_physical_path):
        raws[path] = b"recovery"
    config, generated = builder.protocol(
        {"payloads": payloads, "values": values, "raws": raws}
    )
    assert set(config) == producer.TOP_KEYS
    assert config["training_result"] == builder.binding(
        payloads["training-result-v1.json"],
        builder.REMOTE / "training-result-v1.json",
    )
    anchor = __import__("json").loads(generated["checkpoint-stat-identities-v1.json"])
    assert anchor["files"] == [
        endpoint_stats[arms[0]],
        endpoint_stats[arms[1]],
        values[recovery_physical_path]["historical_checkpoint_stats"][
            seeded_checkpoint["path"]
        ],
    ]
