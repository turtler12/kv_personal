from __future__ import annotations

import importlib.util
import json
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


@pytest.fixture
def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    builder = load("cache_capture_builder_test", ROOT / "build_capture_bundle.py")
    study = tmp_path / "study"
    root = study / "capture-v1"
    training = study / "training-v1"
    data = study / "data-v1"
    root.mkdir(parents=True)
    training.mkdir()
    data.mkdir()
    monkeypatch.setattr(builder, "ROOT", root)
    monkeypatch.setattr(builder, "STUDY", study)
    monkeypatch.setattr(builder, "TRAINING", training)
    for path in set(builder.file_sources().values()):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}" if path.suffix == ".json" else "fixture\n")
    for name in builder.REVIEWED:
        path = root / name
        if not path.exists():
            path.write_text("# reviewed fixture\n")
    cases = []
    for index in range(64):
        cases.append(
            {
                "id": f"case-{index}",
                "render_checks": {"olmo2": {"prefix_tokens": index + 1}},
            }
        )
    tokens = sum(range(1, 65))
    raw = tokens * 32 * 8192 * 4
    case_record = {
        "schema": "olmo-granite-cache-supervision-fresh-dev-preparation/v1",
        "cases": cases,
        "case_ids": [row["id"] for row in cases],
        "tensor_budget": {
            "source_prefix_tokens": tokens,
            "source_capture_raw_bytes": raw,
            "source_capture_serialized_bytes_upper_bound": raw + 4096,
            "source_capture_serialized_bytes_maximum": 64 << 30,
        },
    }
    fit = json.loads(builder.FIT_CONFIG.read_text())
    resolved = {
        "fit": fit,
        "cases": case_record,
        "payloads": {
            name: path.read_bytes() for name, path in builder.file_sources().items()
        },
    }
    monkeypatch.setattr(builder, "inputs", lambda: resolved)
    return builder, root, resolved, tokens, raw


def test_protocol_uses_dynamic_frozen_capture_arithmetic(fixture) -> None:
    builder, _, resolved, tokens, raw = fixture
    config, files = builder.protocol(resolved)
    assert config["schema"] == "olmo-granite-cache-supervision-source-capture-config/v1"
    assert set(config) == {
        "schema", "worker_id", "seed", "helpers", "fresh_dev_cases",
        "fresh_dev_acceptance", "training_acceptance", "training_result",
        "training_physical_closure", "manifest", "plan", "plan_approval",
        "prospective_inputs", "code", "cuda", "lock", "output_root",
        "timeout_seconds", "inner_timeout_seconds", "model", "capture",
        "tensor_budget", "flags",
    }
    assert config["capture"]["total_source_tokens"] == tokens
    assert config["capture"]["total_raw_bytes"] == raw
    assert config["tensor_budget"]["serialized_bytes_maximum"] == raw + 4096
    assert config["timeout_seconds"] == 600
    assert config["inner_timeout_seconds"] == 480
    assert set(files) == set(builder.file_sources())


def test_actual_archive_roundtrip_through_frozen_transport(
    fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder, root, _, _, _ = fixture
    result = builder.build()
    operator = load("cache_capture_operator_test", ROOT / "operate_capture.py")
    base = operator.transport()
    monkeypatch.setattr(base, "ROOT", root)
    manifest, _, _, config_sha = base._local_bundle("h100")
    assert result["files"] == len(manifest["files"]) == 12
    assert config_sha == result["config"]["sha256"]
    assert manifest["contains_tensors"] is False
    assert set(manifest["files"]) == {
        *builder.file_sources(), "protocol-h100-v1.json"
    }


def test_snapshot_rejects_symlink_and_atomic_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = load("cache_capture_snapshot_test", ROOT / "build_capture_bundle.py")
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


def test_packaging_uses_frozen_verified_bytes_after_path_replacement(
    fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder, root, resolved, _, _ = fixture
    frozen = dict(resolved)
    frozen["payloads"] = dict(resolved["payloads"])
    original = frozen["payloads"]["capture_phase.py"]
    (root / "capture_phase.py").write_bytes(b"x" * len(original))
    monkeypatch.setattr(builder, "inputs", lambda: frozen)
    builder.build()
    assert (root / "upload-v1/capture_phase.py").read_bytes() == original
    manifest = json.loads((root / "upload-manifest-v1.json").read_text())
    assert manifest["files"]["capture_phase.py"] == builder.binding(
        original, builder.REMOTE / "capture_phase.py"
    )
