from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
operate = ModuleType("operate_capture")
operate.ROOT = HERE  # type: ignore[attr-defined]
operate.REMOTE = Path(  # type: ignore[attr-defined]
    "/home/ubuntu/model-mesh-20260926/"
    "qwen-granite-fresh-map-initialization-v1/fresh-dev-capture-v1"
)
operate.transport = lambda: None  # type: ignore[attr-defined]
sys.modules["operate_capture"] = operate


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = load("fresh_capture_collector", HERE / "collect_capture.py")
builder = load("fresh_capture_builder", HERE / "build_capture_bundle.py")


def test_actual_accepted_payload_replays_cached_prerequisites() -> None:
    config, payloads, snapshots = builder.prepare_payload()
    rows, acceptance = subject.validate_staged_config(config, payloads)
    assert len(rows) == 64
    assert acceptance["schema"] == (
        "qwen-granite-fresh-map-initialization-cohort-independent-acceptance/v1"
    )
    training = json.loads(payloads["training-independent-acceptance-v1.json"])
    result = json.loads(payloads["training-result-v1.json"])
    physical = json.loads(payloads["training-physical-closure-v1.json"])
    stats = subject.validate_training_evidence_local(training, result, physical, config)
    assert stats == physical["endpoint_stat_identities"]
    assert len(stats) == 2
    assert all(
        set(row) == {"path", "bytes", "device", "inode", "mtime_ns", "mode"}
        for row in stats
    )
    snapshots.revalidate()


@pytest.mark.parametrize(
    "mutation",
    [
        lambda accepted, result, physical: accepted.update(total_updates=1919),
        lambda accepted, result, physical: result["arm_results"][result["arms"][0]][
            "endpoint"
        ]["checkpoint_stat_identity"].update(inode=1),
        lambda accepted, result, physical: physical.update(
            new_endpoint_files_hashed_by_collector=1
        ),
    ],
)
def test_cached_training_replay_rejects_detached_evidence(mutation) -> None:
    config, payloads, _ = builder.prepare_payload()
    accepted = json.loads(payloads["training-independent-acceptance-v1.json"])
    result = json.loads(payloads["training-result-v1.json"])
    physical = json.loads(payloads["training-physical-closure-v1.json"])
    mutation(accepted, result, physical)
    with pytest.raises(ValueError, match="training"):
        subject.validate_training_evidence_local(accepted, result, physical, config)


def test_embedded_remote_gate_stats_endpoints_without_reading_or_hashing() -> None:
    tree = ast.parse(subject.REMOTE_CHECK)
    nodes: list[ast.stmt] = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"same_content", "validate_training_evidence_remote"}
    ]
    namespace: dict[str, Any] = {}
    exec(compile(ast.Module(nodes, []), "<remote-training-gate>", "exec"), namespace)
    config, payloads, _ = builder.prepare_payload()
    accepted = json.loads(payloads["training-independent-acceptance-v1.json"])
    result = json.loads(payloads["training-result-v1.json"])
    physical = json.loads(payloads["training-physical-closure-v1.json"])
    observed: list[Path] = []

    def stat_only(path: Path) -> dict[str, Any]:
        observed.append(path)
        for row in physical["endpoint_stat_identities"]:
            if row["path"] == str(path):
                return row
        raise AssertionError("unexpected stat path")

    namespace["stat_identity"] = stat_only
    namespace["pathlib"] = __import__("pathlib")
    namespace["validate_training_evidence_remote"](accepted, result, physical, config)
    assert [str(path) for path in observed] == [
        row["path"] for row in physical["endpoint_stat_identities"]
    ]
    source = subject.REMOTE_CHECK
    function = source[
        source.index("def validate_training_evidence_remote") : source.index(
            "def manifest", source.index("def validate_training_evidence_remote")
        )
    ]
    assert "stat_identity" in function
    assert "read_bytes" not in function
    assert "hashlib" not in function


def test_hashes_only_new_capture_files_once(tmp_path: Path, monkeypatch) -> None:
    paths = []
    for index in range(64):
        path = tmp_path / f"capture-{index:02d}.pt"
        path.write_bytes(bytes([index]) + b"capture")
        paths.append(path)
    records = [
        {
            "file": {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        }
        for path in paths
    ]
    original = subject.sha256
    calls: dict[Path, int] = {}

    def counted(path: Path) -> str:
        calls[path] = calls.get(path, 0) + 1
        return original(path)

    monkeypatch.setattr(subject, "sha256", counted)
    result = subject.hash_new_files(records)
    assert len(result) == 64
    assert calls == {path: 1 for path in paths}
    assert not any("endpoint" in str(path) for path in calls)


def test_physical_closure_declares_capture_hash_and_endpoint_stat_domains() -> None:
    source = subject.REMOTE_CHECK
    assert "'new_tensor_files_rehashed':64" in source
    assert "'new_tensor_stat_identities':new_stat_identities" in source
    assert "'training_endpoint_files_statted':2" in source
    assert "'training_endpoint_files_hashed':0" in source
    assert "'historical_files_rehashed':0" in source
    assert "executor=ThreadPoolExecutor(max_workers=4)" in source
    assert source.index("prehash-metadata-validated") < source.index(
        "executor=ThreadPoolExecutor(max_workers=4)"
    )
