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
        "pure_kl_primary_monotone",
        "kl_cache_primary_monotone",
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
