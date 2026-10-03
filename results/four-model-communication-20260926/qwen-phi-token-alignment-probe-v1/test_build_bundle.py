from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import tarfile


HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = _load(HERE / "build_bundle.py", "token_alignment_builder")


def test_bundle_matches_selected_layer_operator_contract() -> None:
    manifest = builder.build()
    assert manifest["schema"] == "selected-layer-upload/v1"
    assert manifest["remote_directory"].endswith("qwen-phi-token-alignment-probe-v1/code-v1")
    assert manifest["contains_tensors"] is False
    assert 3 <= len(manifest["files"]) <= 40
    assert "protocol-gh200-v1.json" in manifest["files"]

    with tarfile.open(HERE / "code-config-data-v1.tar.gz", "r:gz") as archive:
        members = archive.getmembers()
        assert {member.name for member in members} == set(manifest["files"])
        assert all(member.isfile() and Path(member.name).name == member.name for member in members)
        for member in members:
            data = archive.extractfile(member).read()  # type: ignore[union-attr]
            expected = manifest["files"][member.name]
            assert len(data) == expected["bytes"]
            assert hashlib.sha256(data).hexdigest() == expected["sha256"]

    stored = json.loads((HERE / "upload-manifest-v1.json").read_text())
    assert stored == manifest


def test_build_is_deterministic() -> None:
    builder.build()
    first = hashlib.sha256((HERE / "code-config-data-v1.tar.gz").read_bytes()).hexdigest()
    builder.build()
    second = hashlib.sha256((HERE / "code-config-data-v1.tar.gz").read_bytes()).hexdigest()
    assert first == second

