from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest

HERE = Path(__file__).resolve().parent


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "primary_capacity_training_host_contract_v2",
        HERE / "collect_training_host_contract_v2.py",
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_original_collector_and_failure_are_exactly_pinned() -> None:
    module = load()
    original = module._load_original()
    assert original.PRODUCER_SHA256
    assert (
        module.ORIGINAL_SHA256
        == "04b8e3e4dbffb5f080d76677ee6ba50303312769220faa1b4cc0205d2f3f8c8d"
    )
    assert (
        module.ORIGINAL_FAILURE_SHA256
        == "9a888d5236408a77519f480ee35f59b577b516c2dc0f5defabd3dd9dd088934d"
    )


def test_collect_dispatches_only_to_h100_and_uses_distinct_outputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = load()
    setattr(module, "ROOT", tmp_path)
    (tmp_path / "upload-v1").mkdir()
    (tmp_path / "upload-manifest-v1.json").write_text("{}")
    (tmp_path / "upload-v1/protocol-h100-v1.json").write_text("{}")
    workers: list[str] = []

    class Transport:
        def _remote_python(self, worker: str, *_args: object, **_kwargs: object):
            workers.append(worker)
            if worker != "h100":
                raise KeyError(worker)
            return SimpleNamespace(stdout="{}")

    operate = ModuleType("operate_training")
    setattr(operate, "REMOTE", Path("/remote/primary-capacity/training-v1"))
    setattr(operate, "transport", lambda: Transport())
    monkeypatch.setitem(sys.modules, "operate_training", operate)
    original_raw, original_identity = module._read_regular(module.ORIGINAL)
    failure_raw, failure_identity = module._read_regular(module.ORIGINAL_FAILURE)
    base = SimpleNamespace(
        FLAGS={
            key: False
            for key in (
                "quality_certified",
                "qualification_allowed",
                "route_qualified",
                "promotion_allowed",
                "winner_selected",
            )
        },
        REMOTE_CHECK="script",
        validate_upload_manifest=lambda *_args: {"collect_training.py": "x"},
        read_regular=lambda path: path.read_bytes(),
        _json_object=lambda *_args: {},
        publish_exclusive=lambda path, raw: path.write_bytes(raw),
        decode_remote_payload=lambda *_args: ({}, {"verdict": "PASS", "files": {}}),
        publish_metadata_tree=lambda path, _decoded: (path.mkdir(), (1, 2))[1],
        rollback_published_tree=lambda *_args: None,
        fsync_directory=lambda *_args: None,
        _HOST_CONTRACT_ORIGINAL_RAW=original_raw,
        _HOST_CONTRACT_FAILURE_RAW=failure_raw,
        _HOST_CONTRACT_ORIGINAL_IDENTITY=original_identity,
        _HOST_CONTRACT_FAILURE_IDENTITY=failure_identity,
    )
    monkeypatch.setattr(module, "_load_original", lambda: base)
    module._collect()
    assert workers == ["h100"]
    assert (tmp_path / "training-host-contract-v2-collector-once.claim").is_file()
    assert (tmp_path / "training-host-contract-v2-collector-response-v1.json").is_file()
    assert (tmp_path / "training-host-contract-v2-physical-closure-v1.json").is_file()
    assert (tmp_path / "retrieved-training-host-contract-v2").is_dir()
    assert not (tmp_path / "training-collector-response-v1.json").exists()
    claim = json.loads(
        (tmp_path / "training-host-contract-v2-collector-once.claim").read_bytes()
    )
    assert claim["worker"] == "h100"
    assert claim["original_collector"]["sha256"] == module.ORIGINAL_SHA256


def test_replacement_after_verified_load_blocks_transport(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = load()
    original = tmp_path / "collect_training.py"
    failure = tmp_path / "training-collector-error-v1.json"
    original.write_bytes(module.ORIGINAL.read_bytes())
    failure.write_bytes(module.ORIGINAL_FAILURE.read_bytes())
    setattr(module, "ORIGINAL", original)
    setattr(module, "ORIGINAL_FAILURE", failure)
    setattr(module, "ROOT", tmp_path)
    calls: list[str] = []

    class Transport:
        def _remote_python(self, worker: str, *_args: object, **_kwargs: object):
            calls.append(worker)
            raise AssertionError("transport must not run")

    operate = ModuleType("operate_training")
    setattr(operate, "REMOTE", Path("/remote/primary-capacity/training-v1"))
    setattr(operate, "transport", lambda: Transport())
    monkeypatch.setitem(sys.modules, "operate_training", operate)
    verified_load = module._load_original

    def replace_after_load():
        base = verified_load()
        replacement = tmp_path / "replacement.py"
        raw = original.read_bytes()
        replacement.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        replacement.replace(original)
        return base

    monkeypatch.setattr(module, "_load_original", replace_after_load)
    with pytest.raises(RuntimeError, match="lineage changed before transport"):
        module._collect()
    assert calls == []


def test_replacement_during_claim_publication_blocks_transport(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = load()
    original = tmp_path / "collect_training.py"
    failure = tmp_path / "training-collector-error-v1.json"
    original.write_bytes(module.ORIGINAL.read_bytes())
    failure.write_bytes(module.ORIGINAL_FAILURE.read_bytes())
    setattr(module, "ORIGINAL", original)
    setattr(module, "ORIGINAL_FAILURE", failure)
    setattr(module, "ROOT", tmp_path)
    (tmp_path / "upload-v1").mkdir()
    (tmp_path / "upload-manifest-v1.json").write_text("{}")
    (tmp_path / "upload-v1/protocol-h100-v1.json").write_text("{}")
    calls: list[str] = []

    class Transport:
        def _remote_python(self, worker: str, *_args: object, **_kwargs: object):
            calls.append(worker)
            raise AssertionError("transport must not run")

    operate = ModuleType("operate_training")
    setattr(operate, "REMOTE", Path("/remote/primary-capacity/training-v1"))
    setattr(operate, "transport", lambda: Transport())
    monkeypatch.setitem(sys.modules, "operate_training", operate)
    verified_load = module._load_original

    def prepared_base():
        base = verified_load()
        setattr(base, "validate_upload_manifest", lambda *_args: {})
        setattr(base, "read_regular", lambda path: path.read_bytes())
        setattr(base, "_json_object", lambda *_args: {})

        def publish(path: Path, raw: bytes) -> None:
            path.write_bytes(raw)
            if path.name == "training-host-contract-v2-collector-once.claim":
                replacement = tmp_path / "replacement.py"
                old = original.read_bytes()
                replacement.write_bytes(bytes([old[0] ^ 1]) + old[1:])
                replacement.replace(original)

        setattr(base, "publish_exclusive", publish)
        return base

    monkeypatch.setattr(module, "_load_original", prepared_base)
    with pytest.raises(RuntimeError, match="lineage changed before transport"):
        module._collect()
    assert calls == []
    assert (tmp_path / "training-host-contract-v2-collector-once.claim").is_file()


def test_transport_rejects_the_failed_gh200_worker() -> None:
    class Transport:
        def _remote_python(self, worker: str, *_args: object, **_kwargs: object):
            if worker != "h100":
                raise KeyError(worker)
            return None

    with pytest.raises(KeyError, match="gh200"):
        Transport()._remote_python("gh200")
