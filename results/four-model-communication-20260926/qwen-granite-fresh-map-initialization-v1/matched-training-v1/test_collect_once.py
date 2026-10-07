from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent


def load_wrapper() -> Any:
    spec = importlib.util.spec_from_file_location(
        "paired_training_collect_once", ROOT / "collect_once.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeSnapshots:
    def __init__(self, values: dict[Path, tuple[bytes, dict[str, Any]]]) -> None:
        self.values = values
        self.revalidations = 0

    def get(self, path: Path) -> tuple[bytes, dict[str, Any]]:
        return self.values[path]

    def revalidate(self) -> None:
        self.revalidations += 1


class FakeDurable:
    RUN_BOUND = "run-bound"

    def __init__(self, transport: Any) -> None:
        self._transport = transport
        self.writes: dict[str, bytes] = {}

    def transport(self) -> Any:
        return self._transport

    @staticmethod
    def canonical(value: Any) -> bytes:
        return (
            json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode()

    def durable(self, path: Path, raw: bytes) -> dict[str, Any]:
        if path.name in self.writes:
            raise FileExistsError(path)
        self.writes[path.name] = raw
        return {
            "path": str(path),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }


class FakeTransport:
    CHILD = "child"
    PYTHON = "/runtime/python"

    def __init__(
        self,
        snapshots: FakeSnapshots,
        response: bytes,
        *,
        collector_error: BaseException | None = None,
    ) -> None:
        self._snapshots = snapshots
        self.response = response
        self.collector_error = collector_error
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def Snapshots(self) -> FakeSnapshots:
        return self._snapshots

    def remote(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((args, kwargs))
        if len(self.calls) == 1:
            return SimpleNamespace(stdout=b'{"returncode":0}\n', stderr=b"")
        if self.collector_error is not None:
            raise self.collector_error
        return SimpleNamespace(stdout=self.response, stderr=b"collector-note\n")


class FakeOperator:
    REMOTE = "/remote/matched-training-v1"

    def __init__(
        self, durable: FakeDurable, bundle: dict[str, Any], config: dict[str, Any]
    ) -> None:
        self._durable = durable
        self._bundle = bundle
        self._config = config
        self.receipt_validated = False

    def accepted_operator(self) -> FakeDurable:
        return self._durable

    def load_bundle(
        self, durable: FakeDurable, snapshots: FakeSnapshots
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        assert durable is self._durable
        assert snapshots is self._durable._transport._snapshots
        return self._bundle, self._config

    def validate_receipt(
        self,
        receipt: dict[str, Any],
        stage: str,
        snapshots: FakeSnapshots,
        config: dict[str, Any],
        bundle: dict[str, Any],
    ) -> None:
        assert receipt == {"stage": "run", "success": True}
        assert stage == "run"
        assert snapshots is self._durable._transport._snapshots
        assert config is self._config and bundle is self._bundle
        self.receipt_validated = True


def binding(raw: bytes, path: str) -> dict[str, Any]:
    return {
        "path": path,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def fixture(
    wrapper: Any, *, collector_error: BaseException | None = None
) -> tuple[FakeOperator, FakeDurable, FakeTransport, FakeSnapshots]:
    collector_raw = b"def validate_collected(metadata, physical, *, config):\n assert metadata['metadata_files'] == 39 and physical['historical_tensor_files_hashed'] == 0\n"
    collector_binding = binding(
        collector_raw, str(wrapper.ROOT / "collect_training.py")
    )
    installed_collector = binding(
        collector_raw, wrapper.REMOTE_ALIAS + "/code-v1/collect_training.py"
    )
    config_raw = b'{"schema":"config"}\n'
    config_binding = binding(config_raw, "/local/protocol-gh200-v1.json")
    run_raw = b'{"stage":"run","success":true}\n'
    run_binding = binding(run_raw, "/local/root-run-v1.json")
    snapshots = FakeSnapshots(
        {
            wrapper.ROOT / "collect_training.py": (
                collector_raw,
                collector_binding,
            ),
            wrapper.ROOT / "root-run-v1.json": (run_raw, run_binding),
        }
    )
    result = {
        "metadata": {"metadata_files": 39, "tensor_files": 0},
        "physical": {"historical_tensor_files_hashed": 0},
    }
    response = (json.dumps(result, sort_keys=True) + "\n").encode()
    transport = FakeTransport(snapshots, response, collector_error=collector_error)
    durable = FakeDurable(transport)
    config = {
        "output_root": wrapper.REMOTE_ALIAS + "/attempt-v1",
        "code": {"collector": installed_collector},
    }
    bundle = {"config": config_binding}
    operator = FakeOperator(durable, bundle, config)
    operator.REMOTE = wrapper.REMOTE_ALIAS
    return operator, durable, transport, snapshots


def test_success_preserves_raw_before_replay_and_uses_exact_invocation() -> None:
    wrapper = load_wrapper()
    operator, durable, transport, snapshots = fixture(wrapper)
    proof = wrapper.collect_once(operator)
    assert operator.receipt_validated is True
    assert snapshots.revalidations == 2
    assert list(durable.writes) == [
        "precollection-guard-v1.json",
        "collection-v1.claim",
        "collection-v1.stdout",
        "collection-v1.stderr",
        "root-collection-replay-v1.json",
    ]
    assert proof["metadata_files"] == 39
    assert proof["tensor_files"] == 0
    assert proof["physical"]["historical_tensor_files_hashed"] == 0
    args, kwargs = transport.calls[1]
    assert args[:6] == (
        transport.CHILD,
        "300",
        transport.PYTHON,
        "-c",
        durable.RUN_BOUND,
        wrapper.REMOTE_ALIAS + "/code-v1/collect_training.py",
    )
    assert args[-2:] == (
        "--root",
        wrapper.REMOTE_ALIAS + "/attempt-v1",
    )
    assert kwargs == {"timeout": 330}


def test_collector_failure_preserves_raw_streams_after_claim() -> None:
    wrapper = load_wrapper()
    error = subprocess.CalledProcessError(
        1, ["collector"], output=b"raw-partial", stderr=b"failure-detail"
    )
    operator, durable, _transport, _snapshots = fixture(wrapper, collector_error=error)
    with pytest.raises(subprocess.CalledProcessError):
        wrapper.collect_once(operator)
    assert durable.writes["collection-v1.stdout"] == b"raw-partial"
    assert durable.writes["collection-v1.stderr"] == b"failure-detail"
    assert "collection-v1.claim" in durable.writes
    assert "root-collection-replay-v1.json" not in durable.writes


def test_response_inventory_rejected_only_after_raw_preservation() -> None:
    wrapper = load_wrapper()
    operator, durable, transport, _snapshots = fixture(wrapper)
    transport.response = (
        b'{"metadata":{"metadata_files":38,"tensor_files":0},"physical":{}}\n'
    )
    with pytest.raises(ValueError, match="inventory"):
        wrapper.collect_once(operator)
    assert durable.writes["collection-v1.stdout"] == transport.response
    assert durable.writes["collection-v1.stderr"] == b"collector-note\n"
    assert "root-collection-replay-v1.json" not in durable.writes


def test_operator_and_collection_constants_match_reviewed_files() -> None:
    wrapper = load_wrapper()
    operator_raw = (ROOT / "operate_training.py").read_bytes()
    assert hashlib.sha256(operator_raw).hexdigest() == wrapper.OPERATOR_SHA256
    source = (ROOT / "collect_once.py").read_text()
    assert 'metadata_files") != 39' in source
    assert 'tensor_files") != 0' in source
    assert "load_bundle(durable, snapshots)" in source


def test_actual_builder_uses_explicit_local_to_remote_collector_alias() -> None:
    wrapper = load_wrapper()
    spec = importlib.util.spec_from_file_location(
        "paired_training_builder_for_collection", ROOT / "build_training_bundle.py"
    )
    assert spec and spec.loader
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    _files, config = builder.prepare_payload()
    raw = (ROOT / "collect_training.py").read_bytes()
    local = binding(raw, str(ROOT / "collect_training.py"))
    remote = config["code"]["collector"]
    assert local["path"] != remote["path"]
    wrapper._validate_collector_alias(local, remote)
    detached = dict(remote, path=str(ROOT / "collect_training.py"))
    with pytest.raises(ValueError, match="detached"):
        wrapper._validate_collector_alias(local, detached)
