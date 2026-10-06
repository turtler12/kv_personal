from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent


def load(name: str):
    path = ROOT / name
    spec = importlib.util.spec_from_file_location("paired_" + path.stem, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def resolved(builder, tmp_path: Path):
    paths = {
        "base_config": builder.FEASIBILITY / "protocol-h100-v1.json",
        "predecessor_config": builder.PREDECESSOR / "protocol-h100-v1.json",
        "paired_resource_amendment": ROOT / "RESOURCE-AMENDMENT.md",
        "paired_resource_review": ROOT / "resource-plan-review-v1.json",
        "feasibility_acceptance": builder.FEASIBILITY
        / "feasibility-independent-acceptance-v1.json",
        "feasibility_result": builder.FEASIBILITY
        / "retrieved-feasibility-allocator42-v1/run-v1/result.json",
        "feasibility_physical_closure": builder.FEASIBILITY
        / "feasibility-allocator42-physical-closure-v1.json",
        "code_review": tmp_path / "code-review-v1.json",
    }
    paths["code_review"].write_text("{}\n")
    snapshots = {path: builder.read_bound(path) for path in paths.values()}
    for name in (*builder.CODE.values(), "exact_zero_gate.py"):
        path = ROOT / name
        if path.is_file():
            snapshots[path] = builder.read_bound(path)
        else:
            raw = b"# future reviewed collector\n"
            snapshots[path] = (raw, builder.binding(raw, path))
    return {
        "paths": paths,
        "snapshots": snapshots,
        "values": {"base_config": json.loads(snapshots[paths["base_config"]][0])},
    }


def test_protocol_matches_producer_top_and_fixed_paired_contract(
    tmp_path: Path,
) -> None:
    builder = load("build_training_bundle.py")
    producer = load("training_phase.py")
    config, payload = builder.protocol(resolved(builder, tmp_path))
    assert set(config) == producer.TOP_KEYS
    assert config["schema"] == producer.CONFIG_SCHEMA
    assert (
        config["predecessor_config"]["sha256"]
        == "2e08b038bb1a3268f6cf389fe749fea09ba17ef6df6a60aac483a425fce24a3d"
    )
    assert config["training"] == {
        "arms": ["contemporaneous_primary_pure_kl", "two_source_scalar_gate_pure_kl"],
        "updates_per_arm": 2048,
        "total_updates": 4096,
        "epochs_per_arm": 1,
        "cases": 2048,
        "objective": "pure_kl",
        "scored_tokens": 64,
    }
    assert config["cuda"]["allocator_limit_bytes"] == 42 << 30
    assert config["cuda"]["process_ceiling_bytes"] == 43 << 30
    assert (config["timeout_seconds"], config["inner_timeout_seconds"]) == (7200, 6960)
    assert config["tensor_budget"] == {
        "endpoint_bytes_maximum": 1 << 30,
        "endpoint_files": 2,
        "metadata_bytes_maximum": 512 << 20,
        "disk_reserve_bytes": 30 << 30,
    }
    assert set(config["helpers"]) == producer.HELPERS
    assert set(config["code"]) == {"driver", "launcher", "collector"}
    assert len(payload) == 11 and all(not name.endswith(".pt") for name in payload)
    assert (
        payload["predecessor-config.json"]
        == (builder.PREDECESSOR / "protocol-h100-v1.json").read_bytes()
    )


def test_metadata_reader_rejects_symlink_without_reading_target(tmp_path: Path) -> None:
    builder = load("build_training_bundle.py")
    tensor = tmp_path / "old.pt"
    tensor.write_bytes(b"historical tensor")
    link = tmp_path / "record.json"
    link.symlink_to(tensor)
    with pytest.raises(OSError):
        builder.read_bound(link)
    with pytest.raises(ValueError, match="metadata/code"):
        builder.read_bound(tensor)
    assert hashlib.sha256(tensor.read_bytes()).hexdigest() not in repr(builder.REVIEWED)


def test_inputs_fails_before_publication_without_exact_code_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = load("build_training_bundle.py")
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        builder.inputs()
    assert not (tmp_path / "upload-v1").exists()
    assert not (tmp_path / "protocol-h100-v1.json").exists()


def test_inputs_rejects_coherently_changed_feasibility_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = load("build_training_bundle.py")
    original = builder.read_bound

    def hostile(path: Path):
        if path == ROOT / "code-review-v1.json":
            raw = b"{}\n"
            return raw, builder.binding(raw, path)
        raw, record = original(path)
        if path == builder.FEASIBILITY / "protocol-h100-v1.json":
            record = dict(record, sha256="f" * 64)
        return raw, record

    monkeypatch.setattr(builder, "read_bound", hostile)
    with pytest.raises(ValueError, match="paired resource contract"):
        builder.inputs()
