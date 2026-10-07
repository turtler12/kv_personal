from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent


def load_builder():
    spec = importlib.util.spec_from_file_location(
        "tested_film_builder", ROOT / "build_film_bundle.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def actual_metadata_with_fixture_code(builder):
    """Real accepted metadata; code-only fixtures avoid coupling unfinished authors."""
    sources = {
        key: builder.read_metadata(path) for key, (path, _) in builder.SOURCES.items()
    }
    sources["reference_config"] = builder.read_metadata(
        builder.REFERENCE / "protocol-gh200-v1.json"
    )
    for role in builder.CODE:
        sources["code_" + role] = b"# fixture code; never executed or dispatched\n"
    return sources


def test_real_accepted_metadata_builds_train_only_payload():
    builder = load_builder()
    sources = actual_metadata_with_fixture_code(builder)
    built = builder.build_payload(sources)
    config = built["config"]
    assert built["tensor_files"] == 0
    assert config["timeout_seconds"] == 600
    assert config["inner_timeout_seconds"] == 480
    assert config["normalized_checkpoint"]["path"].endswith(
        "adapter-endpoint-fresh_normalized_depth-00960.pt"
    )
    assert not any("dev" in key.lower() for key in config)
    assert not any(
        Path(name).suffix in {".pt", ".bin", ".safetensors"} for name in built["files"]
    )
    assert (
        config["checkpoint_stat_identity"]["sha256"]
        == builder.binding(
            built["files"]["checkpoint-stat-identity.json"], Path("unused")
        )["sha256"]
    )


def test_modified_frozen_selection_is_rejected():
    builder = load_builder()
    sources = actual_metadata_with_fixture_code(builder)
    selection = json.loads(sources["stage1_selection"])
    selection["measurement"]["cases"].reverse()
    sources["stage1_selection"] = builder.encode(selection)
    with pytest.raises(ValueError, match="stage1_selection"):
        builder.build_payload(sources)


def test_changed_physical_endpoint_evidence_is_rejected():
    builder = load_builder()
    sources = actual_metadata_with_fixture_code(builder)
    physical = json.loads(sources["training_physical_closure"])
    physical["endpoint_stat_identities"][0]["inode"] += 1
    sources["training_physical_closure"] = builder.encode(physical)
    with pytest.raises(ValueError, match="crosslink"):
        builder.build_payload(sources)


def test_comparator_review_must_bind_actual_code():
    builder = load_builder()
    sources = actual_metadata_with_fixture_code(builder)
    sources["film_comparator"] += b"\n# changed\n"
    with pytest.raises(ValueError, match="Review does not bind"):
        builder.build_payload(sources)


def test_tensor_and_symlink_inputs_are_rejected(tmp_path):
    builder = load_builder()
    tensor = tmp_path / "historical.pt"
    tensor.write_bytes(b"do not read")
    with pytest.raises(ValueError, match="Only code and metadata"):
        builder.read_metadata(tensor)
    link = tmp_path / "masquerading.json"
    link.symlink_to(tensor)
    with pytest.raises(OSError):
        builder.read_metadata(link)


def test_weakened_reference_capacity_is_rejected():
    builder = load_builder()
    sources = actual_metadata_with_fixture_code(builder)
    config = json.loads(sources["reference_config"])
    config["cuda"]["minimum_free_bytes"] = 0
    sources["reference_config"] = builder.encode(config)
    with pytest.raises(ValueError, match="reference_config"):
        builder.build_payload(sources)


def test_generic_approval_cannot_replace_exact_accepted_review():
    builder = load_builder()
    sources = actual_metadata_with_fixture_code(builder)
    original = json.loads(sources["proposal_review"])
    sources["proposal_review"] = builder.encode(
        {k: original[k] for k in ("approved", "reviewed_by", "proposal")}
    )
    with pytest.raises(ValueError, match="proposal_review"):
        builder.build_payload(sources)
