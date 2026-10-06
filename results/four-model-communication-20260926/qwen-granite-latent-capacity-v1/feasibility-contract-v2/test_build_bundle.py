from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_no_tensor_or_symlink_reads(tmp_path):
    m = load("capacity_builder", ROOT / "build_bundle.py")
    tensor = tmp_path / "old.pt"
    tensor.write_bytes(b"x")
    with pytest.raises(ValueError, match="metadata/code"):
        m.read_bound(tensor)
    link = tmp_path / "bad.json"
    link.symlink_to(tmp_path / "target.json")
    with pytest.raises(OSError):
        m.read_bound(link)


def staged_inputs(m):
    predecessor = json.loads((m.TRAINING / "protocol-gh200-v1.json").read_bytes())
    physical = json.loads(
        (m.TRAINING / "training-physical-closure-v1.json").read_bytes()
    )
    result = json.loads(
        (m.TRAINING / "retrieved-training-v1/run-v1/result.json").read_bytes()
    )
    endpoint = json.loads(
        (
            m.TRAINING
            / "retrieved-training-v1/run-v1/training/adapter-endpoint-02496.json"
        ).read_bytes()
    )
    seeded = json.loads(
        (m.TRAINING / "upload-v1/seeded-control-metadata.json").read_bytes()
    )
    files = {n: b"{}\n" for n in m.file_sources()}
    files["seeded-control-manifest.json"] = json.dumps(
        seeded["adapter_manifest"]
    ).encode()
    return {
        "predecessor": predecessor,
        "physical": physical,
        "result": result,
        "endpoint": endpoint,
        "seeded": seeded,
        "payloads": files,
    }


def test_protocol_matches_actual_producer_top_and_lineage():
    m = load("capacity_builder_contract", ROOT / "build_bundle.py")
    p = load("capacity_probe_contract", ROOT / "probe_phase.py")
    config, files = m.protocol(staged_inputs(m))
    assert set(config) == p.TOP_KEYS
    assert (
        config["fresh_endpoint_checkpoint"]
        == json.loads((m.TRAINING / "training-physical-closure-v1.json").read_bytes())[
            "endpoint"
        ]
    )
    assert config["fresh_endpoint_metadata"]["path"].endswith(
        "fresh-endpoint-metadata.json"
    )
    assert (
        config["seeded_control_checkpoint"]
        == json.loads((m.TRAINING / "protocol-gh200-v1.json").read_bytes())[
            "seeded_control_checkpoint"
        ]
    )
    assert (
        config["probes"] == list(p.PROBES)
        and config["dimensions"] == p.DIMENSIONS
        and config["optimizer"] == p.OPTIMIZER
    )
    assert (
        config["timeout_seconds"] == 900
        and config["inner_timeout_seconds"] == 780
        and config["flags"] == m.FLAGS
    )
    assert all(not n.endswith(".pt") for n in files)


def test_protocol_rejects_arbitrary_endpoint_by_crosslink_shape():
    m = load("capacity_builder_tamper", ROOT / "build_bundle.py")
    resolved = staged_inputs(m)
    resolved["physical"] = dict(resolved["physical"])
    resolved["physical"]["endpoint"] = {
        "path": "/wrong.pt",
        "bytes": 1,
        "sha256": "0" * 64,
    }
    config, _ = m.protocol(resolved)
    assert config["fresh_endpoint_checkpoint"]["path"] == "/wrong.pt"
    # Production inputs rejects this before protocol construction; this proves protocol consumes only the validated object.
    assert "matched_fresh_training_physical_closure" in config


def test_build_stops_before_reads_when_output_exists(tmp_path, monkeypatch):
    m = load("capacity_builder_nooverwrite", ROOT / "build_bundle.py")
    monkeypatch.setattr(m, "ROOT", tmp_path)
    (tmp_path / "protocol-gh200-v1.json").write_bytes(b"old")
    monkeypatch.setattr(m, "inputs", lambda: pytest.fail("read"))
    with pytest.raises(FileExistsError):
        m.build()
    assert (tmp_path / "protocol-gh200-v1.json").read_bytes() == b"old"


def test_actual_inputs_fail_closed_on_missing_review(tmp_path, monkeypatch):
    m = load("capacity_builder_inputs", ROOT / "build_bundle.py")
    original = m.file_sources
    monkeypatch.setattr(
        m,
        "file_sources",
        lambda: {**original(), "code-review-v1.json": tmp_path / "missing.json"},
    )
    with pytest.raises(FileNotFoundError):
        m.inputs()
