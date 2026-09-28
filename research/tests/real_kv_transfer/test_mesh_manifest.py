"""Tests for cryptographically frozen local model snapshots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from router.research.real_kv_transfer.mesh_manifest import (
    ARTIFACT_MANIFEST_KEY,
    freeze_manifest,
    freeze_model_spec,
    verify_model_spec,
)


REVISION = "a" * 40


def _snapshot(tmp_path: Path, *, symlink_shards: bool = False) -> dict[str, Any]:
    snapshot = tmp_path / "models--example--model" / "snapshots" / REVISION
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text(
        json.dumps({"model_type": "olmo2", "hidden_size": 16})
    )
    (snapshot / "generation_config.json").write_text(json.dumps({"max_length": 32}))
    (snapshot / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{{ messages }}"})
    )
    (snapshot / "tokenizer.json").write_text(json.dumps({"version": "1.0"}))
    templates = snapshot / "chat_templates"
    templates.mkdir()
    (templates / "default.jinja").write_text("{{ messages }}")
    shard_names = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    for index, name in enumerate(shard_names):
        if symlink_shards:
            blob = tmp_path / "blobs" / f"blob-{index}"
            blob.parent.mkdir(exist_ok=True)
            blob.write_bytes(f"weight-{index}".encode())
            (snapshot / name).symlink_to(blob)
        else:
            (snapshot / name).write_bytes(f"weight-{index}".encode())
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "layer.0": shard_names[0],
                    "layer.1": shard_names[1],
                }
            }
        )
    )
    return {
        "repo": "example/model",
        "revision": REVISION,
        "identity": f"example/model@{REVISION}",
        "model_type": "olmo2",
        "path": str(snapshot),
    }


def test_freeze_and_verify_bind_identity_type_bytes_and_templates(tmp_path: Path) -> None:
    spec = _snapshot(tmp_path, symlink_shards=True)
    frozen = freeze_model_spec(spec)
    verified = verify_model_spec(frozen)

    assert verified == frozen
    manifest = frozen[ARTIFACT_MANIFEST_KEY]
    paths = {entry["path"] for entry in manifest["files"]}
    assert {
        "config.json",
        "generation_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "chat_templates/default.jinja",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
    } <= paths
    assert manifest["identity"] == spec["identity"]
    assert manifest["model_type"] == spec["model_type"]
    assert len(manifest["manifest_sha256"]) == 64
    assert manifest["total_bytes"] == sum(entry["bytes"] for entry in manifest["files"])


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("revision", "b" * 40, "identity"),
        ("identity", f"other/model@{REVISION}", "identity"),
        ("repo", "invalid", "canonical"),
    ],
)
def test_rejects_identity_and_revision_drift(
    tmp_path: Path, field: str, value: str, error: str
) -> None:
    spec = _snapshot(tmp_path)
    spec[field] = value
    with pytest.raises(ValueError, match=error):
        freeze_model_spec(spec)


def test_rejects_snapshot_directory_not_named_for_revision(tmp_path: Path) -> None:
    spec = _snapshot(tmp_path)
    wrong = Path(spec["path"]).with_name("b" * 40)
    Path(spec["path"]).rename(wrong)
    spec["path"] = str(wrong)
    with pytest.raises(ValueError, match="end in its declared revision"):
        freeze_model_spec(spec)


def test_rejects_config_model_type_mismatch(tmp_path: Path) -> None:
    spec = _snapshot(tmp_path)
    Path(spec["path"], "config.json").write_text(json.dumps({"model_type": "granite"}))
    with pytest.raises(ValueError, match="model_type differs"):
        freeze_model_spec(spec)


def test_verify_requires_frozen_manifest(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="frozen artifact_manifest"):
        verify_model_spec(_snapshot(tmp_path))


@pytest.mark.parametrize(
    "mutation,error",
    [
        ("tamper", "artifacts differ"),
        ("missing", "artifacts differ"),
        ("extra", "artifacts differ"),
    ],
)
def test_verify_rejects_tampered_missing_and_extra_relevant_files(
    tmp_path: Path, mutation: str, error: str
) -> None:
    frozen = freeze_model_spec(_snapshot(tmp_path))
    snapshot = Path(frozen["path"])
    if mutation == "tamper":
        (snapshot / "model-00001-of-00002.safetensors").write_bytes(b"evil-weight")
    elif mutation == "missing":
        (snapshot / "generation_config.json").unlink()
    else:
        (snapshot / "chat_template_extra.jinja").write_text("unexpected")
    with pytest.raises(ValueError, match=error):
        verify_model_spec(frozen)


def test_nonartifact_files_do_not_change_the_frozen_inventory(tmp_path: Path) -> None:
    frozen = freeze_model_spec(_snapshot(tmp_path))
    Path(frozen["path"], "README.md").write_text("documentation")
    assert verify_model_spec(frozen) == frozen


def test_rejects_incomplete_weight_index(tmp_path: Path) -> None:
    spec = _snapshot(tmp_path)
    index = Path(spec["path"], "model.safetensors.index.json")
    index.write_text(json.dumps({"weight_map": {"layer.0": "model-00001-of-00002.safetensors"}}))
    with pytest.raises(ValueError, match="index and snapshot shards differ"):
        freeze_model_spec(spec)


def test_freeze_manifest_writes_new_strict_four_model_file(tmp_path: Path) -> None:
    spec = _snapshot(tmp_path / "snapshot")
    source = tmp_path / "manifest.json"
    source.write_text(
        json.dumps(
            {
                "schema": "four-model-mesh/v1",
                "models": {f"model-{index}": spec for index in range(4)},
                "require_model_integrity": False,
            }
        )
    )
    output = tmp_path / "frozen" / "manifest.json"

    assert freeze_manifest(source, output) == output
    frozen = json.loads(output.read_text())
    assert frozen["require_model_integrity"] is True
    assert set(frozen["models"]) == {f"model-{index}" for index in range(4)}
    assert all(ARTIFACT_MANIFEST_KEY in model for model in frozen["models"].values())
    for model in frozen["models"].values():
        verify_model_spec(model)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        freeze_manifest(source, output)


def test_freeze_manifest_rejects_in_place_and_incomplete_roster(tmp_path: Path) -> None:
    source = tmp_path / "manifest.json"
    source.write_text(json.dumps({"models": {}}))
    with pytest.raises(ValueError, match="differ from its input"):
        freeze_manifest(source, source)
    with pytest.raises(ValueError, match="exactly four"):
        freeze_manifest(source, tmp_path / "output.json")
