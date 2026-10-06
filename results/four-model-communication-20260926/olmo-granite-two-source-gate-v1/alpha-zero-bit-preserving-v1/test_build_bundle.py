from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import tarfile
import pytest

HERE = Path(__file__).resolve().parent


def load():
    spec = importlib.util.spec_from_file_location(
        "alpha_zero_builder_test", HERE / "build_bundle.py"
    )
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def staged(tmp_path, monkeypatch):
    m = load()
    monkeypatch.setattr(m, "ROOT", tmp_path)
    for name in m.REVIEWED:
        (tmp_path / name).write_text("# test-only diagnostic code\n")
    for name in [
        "PLAN.md",
        "plan-review-v1.json",
        "CLEANUP-AMENDMENT.md",
        "BIT-PRESERVATION-AMENDMENT.md",
        "bit-preservation-plan-review-v1.json",
    ]:
        (tmp_path / name).write_bytes((HERE / name).read_bytes())
    prior = {
        "prior_diagnostic_result": m.read_bound(
            m.PRIOR / "retrieved-diagnostic-v1/run-v1/result.json"
        )[1],
        "prior_diagnostic_closure": m.read_bound(
            m.PRIOR / "diagnostic-physical-closure-v1.json"
        )[1],
        "prior_diagnostic_acceptance": m.read_bound(
            m.PRIOR / "diagnostic-independent-acceptance-v1.json"
        )[1],
        "prior_control": m.read_bound(
            m.PRIOR / "retrieved-diagnostic-v1/run-v1/arms/control.json"
        )[1],
        "prior_treatment": m.read_bound(
            m.PRIOR / "retrieved-diagnostic-v1/run-v1/arms/treatment.json"
        )[1],
    }
    review = {
        "schema": "olmo-granite-two-source-gate-alpha-zero-bit-preserving-code-review/v1",
        "verdict": "APPROVE_ALPHA_ZERO_BIT_PRESERVING_CODE",
        "approved": True,
        "files": {n: m.read_bound(tmp_path / n)[1] for n in m.REVIEWED},
        "plan": m.read_bound(tmp_path / "PLAN.md")[1],
        "plan_approval": m.read_bound(tmp_path / "plan-review-v1.json")[1],
        "identity_failure_evidence": m.read_bound(
            m.PREVIOUS / "identity-failure-evidence-v1.json"
        )[1],
        "cleanup_failure_evidence": m.read_bound(
            m.ORIGINAL / "cleanup-failure-evidence-v1.json"
        )[1],
        "cleanup_amendment": m.read_bound(tmp_path / "CLEANUP-AMENDMENT.md")[1],
        "bit_preservation_amendment": m.read_bound(
            tmp_path / "BIT-PRESERVATION-AMENDMENT.md"
        )[1],
        "bit_preservation_approval": m.read_bound(
            tmp_path / "bit-preservation-plan-review-v1.json"
        )[1],
        **prior,
        **m.FLAGS,
    }
    (tmp_path / "code-review-v1.json").write_text(json.dumps(review))
    return m


def test_actual_predecessor_replay_builds_metadata_only_once(tmp_path, monkeypatch):
    m = staged(tmp_path, monkeypatch)
    result = m.build()
    assert result["files"] == 20
    config = json.loads((tmp_path / "protocol-h100-v1.json").read_text())
    phase_spec = importlib.util.spec_from_file_location(
        "bit_preserving_phase_contract", HERE / "diagnostic_phase.py"
    )
    assert phase_spec and phase_spec.loader
    phase = importlib.util.module_from_spec(phase_spec)
    phase_spec.loader.exec_module(phase)
    assert set(config) == phase.TOP_KEYS
    previous = json.loads((m.PREVIOUS / "protocol-h100-v1.json").read_text())
    assert config["cuda"] == previous["cuda"] and config["lock"] == previous["lock"]
    assert config["helpers"]["feasibility_base"] == previous["code"]["driver"]
    assert config["predecessor_config"]["sha256"] == m.OLD_CONFIG_SHA256
    assert (
        config["helpers"]["exact_zero_gate"]["sha256"]
        == m.read_bound(tmp_path / "exact_zero_gate.py")[1]["sha256"]
    )
    assert config["prior_diagnostic_result"]["sha256"] == m.PRIOR_RESULT_SHA256
    assert config["bit_preservation_amendment"]["sha256"] == m.BIT_AMENDMENT_SHA256
    assert config["flags"] == m.FLAGS
    with tarfile.open(tmp_path / "code-config-data-v1.tar.gz") as archive:
        members = archive.getmembers()
        assert len(members) == 20
        for member in members:
            assert member.isfile() and Path(member.name).suffix in {
                ".py",
                ".md",
                ".json",
            }
            assert member.mode == 0o644 and member.mtime == 0
            stream = archive.extractfile(member)
            assert stream is not None
            assert stream.read() == (tmp_path / "upload-v1" / member.name).read_bytes()
    with pytest.raises(FileExistsError):
        m.build()


def test_reviewed_code_and_plan_binding_fail_before_build(tmp_path, monkeypatch):
    m = staged(tmp_path, monkeypatch)
    (tmp_path / "diagnostic_phase.py").write_text("changed\n")
    with pytest.raises(ValueError, match="reviewed code changed"):
        m.inputs()
    (tmp_path / "diagnostic_phase.py").write_text("# test-only diagnostic code\n")
    (tmp_path / "CLEANUP-AMENDMENT.md").write_text("changed\n")
    with pytest.raises(ValueError, match="cleanup amendment changed"):
        m.inputs()
    (tmp_path / "CLEANUP-AMENDMENT.md").write_bytes(
        (HERE / "CLEANUP-AMENDMENT.md").read_bytes()
    )
    (tmp_path / "BIT-PRESERVATION-AMENDMENT.md").write_text("changed\n")
    with pytest.raises(ValueError, match="bit-preservation amendment changed"):
        m.inputs()
    (tmp_path / "BIT-PRESERVATION-AMENDMENT.md").write_bytes(
        (HERE / "BIT-PRESERVATION-AMENDMENT.md").read_bytes()
    )
    (tmp_path / "PLAN.md").write_text("changed\n")
    with pytest.raises(ValueError, match="plan approval changed"):
        m.inputs()
    assert not (tmp_path / "upload-v1").exists()


def test_cleanup_failure_lineage_is_exact(tmp_path, monkeypatch):
    m = staged(tmp_path, monkeypatch)
    original = tmp_path / "original"
    original.mkdir()
    failure = json.loads((m.ORIGINAL / "cleanup-failure-evidence-v1.json").read_text())
    failure["treatment_started"] = True
    (original / "cleanup-failure-evidence-v1.json").write_text(json.dumps(failure))
    monkeypatch.setattr(m, "ORIGINAL", original)
    with pytest.raises(ValueError, match="preserved cleanup failure changed"):
        m.inputs()


def test_snapshot_rejects_tensor_or_symlink(tmp_path):
    m = load()
    tensor = tmp_path / "checkpoint.pt"
    tensor.write_bytes(b"no tensor reads")
    with pytest.raises(ValueError, match="metadata and code only"):
        m.read_bound(tensor)
    real = tmp_path / "real.json"
    real.write_text("{}")
    link = tmp_path / "link.json"
    link.symlink_to(real)
    with pytest.raises(OSError):
        m.read_bound(link)
