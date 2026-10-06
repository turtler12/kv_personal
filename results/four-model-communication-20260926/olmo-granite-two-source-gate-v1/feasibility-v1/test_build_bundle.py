from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent


def load_builder():
    spec = importlib.util.spec_from_file_location("gate_feasibility_builder", ROOT / "build_bundle.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_no_tensor_or_symlink_reads(tmp_path):
    m = load_builder()
    tensor = tmp_path / "old.pt"
    tensor.write_bytes(b"never hash this")
    with pytest.raises(ValueError, match="metadata/code"):
        m.read_bound(tensor)
    link = tmp_path / "disguised.json"
    link.symlink_to(tensor)
    with pytest.raises(OSError):
        m.read_bound(link)


def test_protocol_preserves_accepted_runtime_and_only_changes_fixed_phase():
    m = load_builder()
    predecessor = json.loads((m.PREDECESSOR / "protocol-h100-v1.json").read_bytes())
    prospective = json.loads((m.STUDY / "prospective-inputs-v1.json").read_bytes())
    amendment = json.loads((m.STUDY / "feasibility-resource-amendment-v1.json").read_bytes())
    files = {name: b"{}\n" for name in m.file_sources()}
    files["calibration-result.json"] = b"{}\n"
    config, payload = m.protocol({"predecessor": predecessor, "prospective": prospective, "amendment": amendment, "payloads": files})
    for key in ("cuda", "lock", "models", "helpers", "dimensions", "training", "primary_mapping", "initialized_checkpoint", "source_manifest", "seed", "flags"):
        assert config[key] == predecessor[key]
    assert config["timeout_seconds"] == 900 and config["inner_timeout_seconds"] == 780
    assert config["probes"] == amendment["probe_sequence"]
    assert config["secondary_mapping"] == prospective["source_maps"]["secondary"]
    assert config["code"]["driver"]["path"] == str(m.REMOTE / "feasibility_phase.py")
    assert config["output_root"] == str(m.REMOTE_ROOT / "attempt-v1")
    assert payload == files


def test_build_never_overwrites_previous_attempt(tmp_path, monkeypatch):
    m = load_builder()
    monkeypatch.setattr(m, "ROOT", tmp_path)
    original = tmp_path / "protocol-h100-v1.json"
    original.write_bytes(b"preserved")
    monkeypatch.setattr(m, "inputs", lambda: pytest.fail("must stop before metadata reads"))
    with pytest.raises(FileExistsError):
        m.build()
    assert original.read_bytes() == b"preserved"


def test_protocol_inventory_matches_actual_producer_when_present():
    m = load_builder()
    path = ROOT / "feasibility_phase.py"
    if not path.exists():
        pytest.skip("producer implementation has not landed")
    spec = importlib.util.spec_from_file_location("gate_feasibility_contract", path)
    assert spec and spec.loader
    producer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(producer)
    predecessor = json.loads((m.PREDECESSOR / "protocol-h100-v1.json").read_bytes())
    prospective = json.loads((m.STUDY / "prospective-inputs-v1.json").read_bytes())
    amendment = json.loads((m.STUDY / "feasibility-resource-amendment-v1.json").read_bytes())
    files = {name: b"{}\n" for name in m.file_sources()}
    files["calibration-result.json"] = b"{}\n"
    config, _ = m.protocol({"predecessor": predecessor, "prospective": prospective, "amendment": amendment, "payloads": files})
    assert set(config) == producer.TOP_KEYS
