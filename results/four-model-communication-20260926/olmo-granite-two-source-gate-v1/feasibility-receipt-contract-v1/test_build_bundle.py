from __future__ import annotations

import copy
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


def test_retry_amendment_binds_preserved_zero_probe_failure_and_science():
    m = load_builder()
    retry_path = ROOT / "retry-amendment-v1.json"
    failure_path = m.STUDY / "feasibility-device-contract-v1/receipt-failure-evidence-v1.json"
    retry = json.loads(retry_path.read_bytes())
    failure = json.loads(failure_path.read_bytes())
    bindings = {
        "failure": m.read_bound(failure_path)[1],
        "parent_retry": m.read_bound(Path(retry["parent_retry_amendment"]["path"]))[1],
        "original_failure": m.read_bound(Path(retry["original_startup_failure"]["path"]))[1],
        "plan": m.read_bound(m.STUDY / "PLAN.md")[1],
        "prospective": m.read_bound(m.STUDY / "prospective-inputs-v1.json")[1],
        "resource_amendment": m.read_bound(
            m.STUDY / "feasibility-resource-amendment-v1.json"
        )[1],
        "resource_amendment_review": m.read_bound(
            m.STUDY / "feasibility-resource-amendment-review-v1.json"
        )[1],
    }
    m.validate_retry(retry, failure, bindings)
    for parent in ("parent_retry", "original_failure"):
        changed = copy.deepcopy(bindings)
        changed[parent]["sha256"] = "f" * 64
        with pytest.raises(ValueError, match="retry lineage"):
            m.validate_retry(retry, failure, changed)
    for key, value in (
        ("optimizer_steps", 1),
        ("forward_backward_passes", 7),
        ("manifest_device_normalization_permitted", True),
    ):
        hostile = copy.deepcopy(retry)
        target = (
            hostile["failed_output"]
            if key == "optimizer_steps"
            else hostile["fixed_scientific_contract"]
        )
        target[key] = value
        with pytest.raises(ValueError, match="retry lineage"):
            m.validate_retry(hostile, failure, bindings)


def test_retry_payload_is_metadata_only_and_not_a_config_top_key():
    m = load_builder()
    assert m.file_sources()["retry-amendment-v1.json"] == ROOT / "retry-amendment-v1.json"
    assert m.file_sources()["previous-failure-evidence-v1.json"] == (
        m.STUDY / "feasibility-device-contract-v1/receipt-failure-evidence-v1.json"
    )
    predecessor = json.loads((m.PREDECESSOR / "protocol-h100-v1.json").read_bytes())
    prospective = json.loads((m.STUDY / "prospective-inputs-v1.json").read_bytes())
    amendment = json.loads((m.STUDY / "feasibility-resource-amendment-v1.json").read_bytes())
    files = {name: b"{}\n" for name in m.file_sources()}
    files["calibration-result.json"] = b"{}\n"
    config, payload = m.protocol(
        {
            "predecessor": predecessor,
            "prospective": prospective,
            "amendment": amendment,
            "payloads": files,
        }
    )
    assert "retry_amendment" not in config
    assert "previous_failure" not in config
    assert "retry-amendment-v1.json" in payload
    assert "previous-failure-evidence-v1.json" in payload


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
