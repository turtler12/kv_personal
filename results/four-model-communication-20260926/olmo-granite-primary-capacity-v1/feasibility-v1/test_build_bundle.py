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
    predecessor = json.loads((m.PREDECESSOR / "protocol-h100-v1.json").read_bytes())
    files = {
        n: path.read_bytes() if path.is_file() else b"{}\n"
        for n, path in m.file_sources().items()
    }
    return {
        "predecessor": predecessor,
        "payloads": files,
    }


def test_protocol_matches_actual_producer_top_and_lineage():
    m = load("capacity_builder_contract", ROOT / "build_bundle.py")
    p = load("capacity_probe_contract", ROOT / "probe_phase.py")
    config, files = m.protocol(staged_inputs(m))
    assert set(config) == p.TOP_KEYS
    predecessor = json.loads((m.PREDECESSOR / "protocol-h100-v1.json").read_bytes())
    assert config["cuda"] == predecessor["cuda"]
    assert config["lock"] == predecessor["lock"]
    assert config["models"] == predecessor["models"]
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
    assert set(config["helpers"]) == p.HELPERS
    p.validate_helper_lineage(config, predecessor)
    assert (
        config["helpers"]["predecessor_phase"]["sha256"]
        == m.PINS["helper-predecessor_phase.py"]
    )


def test_protocol_uses_only_validated_predecessor_resource_contract():
    m = load("capacity_builder_tamper", ROOT / "build_bundle.py")
    resolved = staged_inputs(m)
    resolved["predecessor"] = dict(resolved["predecessor"])
    resolved["predecessor"]["cuda"] = dict(resolved["predecessor"]["cuda"])
    resolved["predecessor"]["cuda"]["allocator_limit_bytes"] = 1
    config, _ = m.protocol(resolved)
    assert config["cuda"]["allocator_limit_bytes"] == 1
    # Production inputs pins and validates the predecessor before protocol construction.
    assert config["predecessor_config"]["sha256"] == m.PINS["predecessor-config.json"]


def test_build_stops_before_reads_when_output_exists(tmp_path, monkeypatch):
    m = load("capacity_builder_nooverwrite", ROOT / "build_bundle.py")
    monkeypatch.setattr(m, "ROOT", tmp_path)
    (tmp_path / "protocol-h100-v1.json").write_bytes(b"old")
    monkeypatch.setattr(m, "inputs", lambda: pytest.fail("read"))
    with pytest.raises(FileExistsError):
        m.build()
    assert (tmp_path / "protocol-h100-v1.json").read_bytes() == b"old"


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


def test_actual_metadata_and_helper_lineage_replays_before_build(tmp_path, monkeypatch):
    m = load("capacity_builder_actual_inputs", ROOT / "build_bundle.py")
    review_path = tmp_path / "code-review-v1.json"
    review = {
        "schema": "olmo-granite-primary-capacity-feasibility-code-review/v1",
        "verdict": "APPROVE_FIXED_PRIMARY_CAPACITY_FEASIBILITY_CODE",
        "approved": True,
        "files": {
            name: m.binding((ROOT / name).read_bytes(), ROOT / name)
            for name in m.REVIEWED
        },
        **m.FLAGS,
    }
    review_path.write_text(json.dumps(review, sort_keys=True))
    original = m.file_sources
    monkeypatch.setattr(
        m,
        "file_sources",
        lambda: {**original(), "code-review-v1.json": review_path},
    )
    resolved = m.inputs()
    config, files = m.protocol(resolved)
    assert config["predecessor_config"]["sha256"] == m.PINS["predecessor-config.json"]
    assert (
        config["serialization_bound_review"]["sha256"]
        == m.PINS["serialization-bound-review.json"]
    )
    assert config["adapter_review"]["sha256"] == m.PINS["adapter-review.json"]
    assert len(config["helpers"]) == 14
    assert all(not name.endswith(".pt") for name in files)
