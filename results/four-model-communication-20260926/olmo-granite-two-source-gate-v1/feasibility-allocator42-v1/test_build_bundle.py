from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent


def load_builder():
    spec = importlib.util.spec_from_file_location(
        "gate_feasibility_builder", ROOT / "build_bundle.py"
    )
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
    amendment = json.loads(
        (m.STUDY / "feasibility-resource-amendment-v1.json").read_bytes()
    )
    files = {name: b"{}\n" for name in m.file_sources()}
    files["calibration-result.json"] = b"{}\n"
    for name in (
        "BIT-PRESERVATION-AMENDMENT.md",
        "bit-preservation-plan-review-v1.json",
        "bit-preservation-diagnostic-result.json",
        "bit-preservation-diagnostic-closure.json",
        "bit-preservation-diagnostic-acceptance.json",
        "MEMORY-AMENDMENT.md",
        "memory-plan-review-v1.json",
        "memory-failure-evidence-v1.json",
        "original_exact_zero_gate.py",
        "exact_zero_gate.py",
    ):
        files[name] = m.file_sources()[name].read_bytes()
    config, payload = m.protocol(
        {
            "predecessor": predecessor,
            "prospective": prospective,
            "amendment": amendment,
            "payloads": files,
        }
    )
    for key in (
        "lock",
        "models",
        "dimensions",
        "training",
        "primary_mapping",
        "initialized_checkpoint",
        "source_manifest",
        "seed",
        "flags",
    ):
        assert config[key] == predecessor[key]
    assert config["cuda"] == {
        **predecessor["cuda"],
        "allocator_limit_bytes": 42 << 30,
    }
    assert config["cuda"]["process_ceiling_bytes"] == 43 << 30
    assert config["timeout_seconds"] == 900 and config["inner_timeout_seconds"] == 780
    assert config["probes"] == amendment["probe_sequence"]
    assert config["secondary_mapping"] == prospective["source_maps"]["secondary"]
    assert config["code"]["driver"]["path"] == str(m.REMOTE / "feasibility_phase.py")
    assert config["output_root"] == str(m.REMOTE_ROOT / "attempt-v1")
    assert (
        config["schema"]
        == "olmo-granite-two-source-gate-feasibility-allocator42-config/v1"
    )
    assert set(config["helpers"]) == set(predecessor["helpers"]) | {"exact_zero_gate"}
    assert (
        config["helpers"]["exact_zero_gate"]["sha256"] == m.PINS["exact_zero_gate.py"]
    )
    assert (
        config["bit_preservation_diagnostic_physical_closure"]["sha256"]
        == m.PINS["bit-preservation-diagnostic-closure.json"]
    )
    assert config["original_exact_zero_gate"]["sha256"] == m.PINS[
        "original_exact_zero_gate.py"
    ]
    assert config["memory_approval"]["sha256"] == m.PINS[
        "memory-plan-review-v1.json"
    ]
    assert payload == files


def test_retry_amendment_binds_preserved_zero_probe_failure_and_science():
    m = load_builder()
    retry_path = m.RECEIPT_CONTRACT / "retry-amendment-v1.json"
    failure_path = (
        m.STUDY / "feasibility-device-contract-v1/receipt-failure-evidence-v1.json"
    )
    retry = json.loads(retry_path.read_bytes())
    failure = json.loads(failure_path.read_bytes())
    bindings = {
        "failure": m.read_bound(failure_path)[1],
        "parent_retry": m.read_bound(Path(retry["parent_retry_amendment"]["path"]))[1],
        "original_failure": m.read_bound(
            Path(retry["original_startup_failure"]["path"])
        )[1],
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
    assert (
        m.file_sources()["retry-amendment-v1.json"]
        == m.RECEIPT_CONTRACT / "retry-amendment-v1.json"
    )
    assert m.file_sources()["previous-failure-evidence-v1.json"] == (
        m.STUDY / "feasibility-device-contract-v1/receipt-failure-evidence-v1.json"
    )
    predecessor = json.loads((m.PREDECESSOR / "protocol-h100-v1.json").read_bytes())
    prospective = json.loads((m.STUDY / "prospective-inputs-v1.json").read_bytes())
    amendment = json.loads(
        (m.STUDY / "feasibility-resource-amendment-v1.json").read_bytes()
    )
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


def test_bit_preservation_lineage_is_exact_and_metadata_only():
    m = load_builder()
    sources = m.file_sources()
    approval = json.loads(sources["bit-preservation-plan-review-v1.json"].read_bytes())
    result = json.loads(sources["bit-preservation-diagnostic-result.json"].read_bytes())
    closure = json.loads(
        sources["bit-preservation-diagnostic-closure.json"].read_bytes()
    )
    acceptance = json.loads(
        sources["bit-preservation-diagnostic-acceptance.json"].read_bytes()
    )
    bindings = {
        "amendment": m.read_bound(sources["BIT-PRESERVATION-AMENDMENT.md"])[1],
        "result": m.read_bound(sources["bit-preservation-diagnostic-result.json"])[1],
        "closure": m.read_bound(sources["bit-preservation-diagnostic-closure.json"])[1],
        "acceptance": m.read_bound(
            sources["bit-preservation-diagnostic-acceptance.json"]
        )[1],
        "gate": m.read_bound(sources["original_exact_zero_gate.py"])[1],
    }
    m.validate_bit_preservation(
        sources["BIT-PRESERVATION-AMENDMENT.md"].read_bytes(),
        approval,
        result,
        closure,
        acceptance,
        bindings,
    )
    hostile = copy.deepcopy(acceptance)
    hostile["fresh_tensor_comparisons_exact"] = 96
    with pytest.raises(ValueError, match="diagnostic lineage"):
        m.validate_bit_preservation(
            sources["BIT-PRESERVATION-AMENDMENT.md"].read_bytes(),
            approval,
            result,
            closure,
            hostile,
            bindings,
        )
    assert all(Path(path).suffix != ".pt" for path in sources.values())


def test_memory_recompute_lineage_binds_failure_and_both_gate_versions():
    m = load_builder()
    sources = m.file_sources()
    approval = json.loads(sources["memory-plan-review-v1.json"].read_bytes())
    failure = json.loads(sources["memory-failure-evidence-v1.json"].read_bytes())
    bindings = {
        "amendment": m.read_bound(sources["MEMORY-AMENDMENT.md"])[1],
        "failure": m.read_bound(sources["memory-failure-evidence-v1.json"])[1],
        "original_exact_zero_gate": m.read_bound(
            sources["original_exact_zero_gate.py"]
        )[1],
        "exact_zero_gate": m.read_bound(sources["exact_zero_gate.py"])[1],
    }
    m.validate_memory_recompute(
        sources["MEMORY-AMENDMENT.md"].read_bytes(), approval, failure, bindings
    )
    assert bindings["original_exact_zero_gate"]["sha256"] != bindings[
        "exact_zero_gate"
    ]["sha256"]
    hostile = copy.deepcopy(failure)
    hostile["tensor_files_hashed"] = 1
    with pytest.raises(ValueError, match="memory recompute lineage"):
        m.validate_memory_recompute(
            sources["MEMORY-AMENDMENT.md"].read_bytes(),
            approval,
            hostile,
            bindings,
        )


def test_build_never_overwrites_previous_attempt(tmp_path, monkeypatch):
    m = load_builder()
    monkeypatch.setattr(m, "ROOT", tmp_path)
    original = tmp_path / "protocol-h100-v1.json"
    original.write_bytes(b"preserved")
    monkeypatch.setattr(
        m, "inputs", lambda: pytest.fail("must stop before metadata reads")
    )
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
    amendment = json.loads(
        (m.STUDY / "feasibility-resource-amendment-v1.json").read_bytes()
    )
    files = {name: b"{}\n" for name in m.file_sources()}
    files["calibration-result.json"] = b"{}\n"
    config, _ = m.protocol(
        {
            "predecessor": predecessor,
            "prospective": prospective,
            "amendment": amendment,
            "payloads": files,
        }
    )
    assert set(config) == producer.TOP_KEYS
