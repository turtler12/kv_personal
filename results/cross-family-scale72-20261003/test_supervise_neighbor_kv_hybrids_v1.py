from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "hybrid_supervisor_tested", HERE / "supervise_neighbor_kv_hybrids_v1.py")
assert spec and spec.loader
supervisor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(supervisor)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    source = tmp_path / "kv-hybrid-src-v1"
    source.mkdir()
    monkeypatch.setattr(supervisor, "ROOT", tmp_path)
    monkeypatch.setattr(supervisor, "SOURCE", source)
    monkeypatch.setattr(supervisor, "OUTPUT", tmp_path / supervisor.NAME)
    audit = tmp_path / "neighbor-margin-evaluation-v1/independent-development-validation.json"
    audit.parent.mkdir()
    audit.write_text('{"protocol_valid": true}\n')
    for name in supervisor.FILES:
        (source / name).write_text(audit.read_text() if name == audit.name else "placeholder\n")
    policy = {
        "campaign": supervisor.NAME, "source_version": source.name,
        "checkpoint_sha256": "430e54a5990af6fefc442e055ff4df9edb6cd4f5a3e66e4151dda93fc2c58ec2",
        "requests": 2048, "development_only": True, "training": False,
        "final_data_access": False, "serving_speed_claim": False,
        "cuda_visible_devices": "0,1,2,3", "independent_audit_sha256": supervisor.sha(audit),
        "input_sha256": {str(audit.relative_to(tmp_path)): supervisor.sha(audit)},
    }
    (source / "policy.json").write_text(json.dumps(policy))
    manifest = {"version": source.name,
                "files": {name: supervisor.sha(source / name) for name in supervisor.FILES}}
    (source / "deployment-manifest.json").write_text(json.dumps(manifest))
    return source, audit, policy


def test_manifest_and_audit_are_required_and_bound(prepared):
    source, audit, policy = prepared
    assert supervisor.verify_source() == policy
    audit.write_text('{"protocol_valid": false}\n')
    with pytest.raises(ValueError, match="independent completed-development audit"):
        supervisor.verify_source()
    audit.write_text('{"protocol_valid": true}\n')
    (source / "diagnostic_neighbor_kv_hybrids_v2.py").write_text("changed\n")
    with pytest.raises(ValueError, match="source content differs"):
        supervisor.verify_source()


@pytest.mark.parametrize("suffix", ["-supervisor.json", "-exit.json", "-FAILED.json", "-worker.log"])
def test_any_prior_attempt_prevents_duplicate(prepared, suffix):
    supervisor.require_fresh()
    (supervisor.ROOT / f"{supervisor.NAME}{suffix}").write_text("prior evidence\n")
    with pytest.raises(FileExistsError, match="already been admitted"):
        supervisor.require_fresh()


def test_prior_output_prevents_duplicate(prepared):
    supervisor.OUTPUT.mkdir()
    with pytest.raises(FileExistsError, match="already been admitted"):
        supervisor.require_fresh()


def test_receipt_update_rejects_another_owner(prepared):
    path = supervisor.ROOT / "owned.json"
    supervisor.write_new(path, {"pid": -1})
    with pytest.raises(RuntimeError, match="different process"):
        supervisor.update(path, {"pid": -1, "status": "changed"})
    assert supervisor.read(path) == {"pid": -1}
