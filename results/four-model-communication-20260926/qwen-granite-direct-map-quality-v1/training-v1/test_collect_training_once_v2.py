from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SUBJECT = HERE / "collect_training_once_v2.py"


def load_subject() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "collect_training_once_v2_tested", SUBJECT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def test_actual_frozen_bundle_prepare_passes_without_network_or_collection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_subject()
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("prepare attempted network execution"),
    )

    collector, config_raw, installed, external = module.prepare()

    assert len(installed) == 32
    assert installed["protocol-gh200-v1.json"] == hashlib.sha256(config_raw).hexdigest()
    assert tuple(external) == (
        "data",
        "training_source_manifest",
        "accepted_target_model_manifest",
    )
    assert all(isinstance(raw, bytes) and raw for raw in external.values())
    assert callable(collector.collect_once)


def write_alias_fixture(module: ModuleType, root: Path, historical: Path) -> None:
    upload = root / "upload-v1"
    upload.mkdir(parents=True)
    historical.mkdir(parents=True)
    collector_raw = (
        "from pathlib import Path\n"
        "OBSERVED = {}\n"
        "def read_regular(path):\n"
        "    OBSERVED.setdefault('delegated', []).append(str(path))\n"
        "    return ('delegated:' + str(path)).encode()\n"
        "def validate_protocol(config, config_raw, installed, remote_root):\n"
        "    own = Path(remote_root) / 'code-v1/collect_training.py'\n"
        "    other = Path('/trusted/other.json')\n"
        "    OBSERVED['self'] = read_regular(own)\n"
        "    OBSERVED['other'] = read_regular(other)\n"
        "def staged_metadata(config, *, staged_payloads):\n"
        "    return dict(staged_payloads)\n"
    ).encode()
    config = {
        "data": {"path": "/accepted/data.json"},
        "training_source_manifest": {"path": "/accepted/source.json"},
        "accepted_target_model_manifest": {"path": "/accepted/model.json"},
    }
    config_raw = (json.dumps(config, sort_keys=True) + "\n").encode()
    (root / "collect_training.py").write_bytes(collector_raw)
    (upload / "collect_training.py").write_bytes(collector_raw)
    (root / "protocol-gh200-v1.json").write_bytes(config_raw)
    (upload / "protocol-gh200-v1.json").write_bytes(config_raw)
    for index in range(29):
        (upload / f"metadata-{index:02d}.json").write_text(
            json.dumps({"index": index}) + "\n"
        )
    for name in ("data.json", "source.json", "model.json"):
        (historical / name).write_text(json.dumps({"name": name}) + "\n")

    review_files = {
        name: binding(b"reviewed\n", root / name)
        for name in (
            "training_phase.py",
            "bounded_launcher.py",
            "collect_training.py",
            "dispatch_training.py",
            "train_one_arm.py",
            "direct_map_initialization.py",
        )
    }
    review_files["collect_training.py"] = binding(
        collector_raw, root / "collect_training.py"
    )
    review = {
        "schema": "qwen-granite-direct-map-quality-training-code-review/v1",
        "verdict": "APPROVE_FIXED_ONE_ARM_DIRECT_MAP_TRAINING_CODE",
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        "files": review_files,
        **module.FLAGS,
    }
    review_raw = (json.dumps(review, sort_keys=True) + "\n").encode()
    (root / module.REVIEW_FILENAME).write_bytes(review_raw)
    (upload / "training-code-review-v1.json").write_bytes(review_raw)

    remote_code = Path(module.REMOTE_ROOT) / "code-v1"
    manifest = {
        "schema": "qwen-granite-direct-map-quality-training-payload/v1",
        "remote_directory": str(remote_code),
        "contains_tensors": False,
        "files": {
            path.name: binding(path.read_bytes(), remote_code / path.name)
            for path in sorted(upload.iterdir())
        },
        "historical_tensor_files_hashed": 0,
        "historical_tensor_files_copied": 0,
        **module.FLAGS,
    }
    (root / "upload-manifest-v1.json").write_text(
        json.dumps(manifest, sort_keys=True) + "\n"
    )


def test_prepare_aliases_only_exact_remote_collector_and_delegates_other_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load_subject()
    root, historical = tmp_path / "training-v1", tmp_path / "historical"
    write_alias_fixture(module, root, historical)
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "HISTORICAL_UPLOAD", historical)

    collector, _, installed, external = module.prepare()

    expected_self = (root / "collect_training.py").read_bytes()
    assert collector.OBSERVED == {
        "delegated": ["/trusted/other.json"],
        "self": expected_self,
        "other": b"delegated:/trusted/other.json",
    }
    assert len(installed) == 32
    assert tuple(external) == (
        "data",
        "training_source_manifest",
        "accepted_target_model_manifest",
    )
