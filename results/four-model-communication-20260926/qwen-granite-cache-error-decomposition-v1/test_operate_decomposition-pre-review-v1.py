"""Guard the diagnostic payload boundary and irreversible one-shot dispatch."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def module():
    path = Path(__file__).with_name("operate_decomposition.py")
    spec = importlib.util.spec_from_file_location("decomposition_operator_test", path)
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def fixture(tmp_path, m):
    names = {pair[0] for pair in m.CODE.values()} | {"operate_decomposition.py"}
    for name in names:
        (tmp_path / name).write_text("# reviewed fixture code\n")
    proposal = b"Fixed diagnostic proposal\n"
    (tmp_path / "PROPOSAL.md").write_bytes(proposal)
    (tmp_path / "proposal-independent-review-v1.json").write_bytes(
        m.canonical(
            {
                "approved": True,
                "proposal": m.binding(proposal, tmp_path / "PROPOSAL.md"),
            }
        )
    )
    e = json.loads((m.EVALUATION / "protocol-gh200-v1.json").read_bytes())
    projection = {
        "cases": 64,
        "metric_rows": 10240,
        "historical_tensor_files_hashed": 0,
        "tensor_files_created": 0,
        "caps": {
            k: e["cuda"][k]
            for k in (
                "allocator_limit_bytes",
                "process_ceiling_bytes",
                "process_rss_ceiling_bytes",
                "disk_reserve_bytes",
            )
        }
        | {"outer_timeout_seconds": 600, "inner_timeout_seconds": 480},
    }
    raw = m.canonical(projection)
    (tmp_path / "resource-projection-v1.json").write_bytes(raw)
    (tmp_path / "resource-projection-independent-review-v1.json").write_bytes(
        m.canonical(
            {
                "approved": True,
                "projection": m.binding(raw, tmp_path / "resource-projection-v1.json"),
            }
        )
    )
    (tmp_path / "code-independent-review-v1.json").write_bytes(
        m.canonical(
            {
                "schema": "qwen-granite-cache-error-decomposition-code-review/v1",
                "approved": True,
                "files": {
                    n: m.binding((tmp_path / n).read_bytes(), tmp_path / n)
                    for n in names
                },
                **m.FLAGS,
            }
        )
    )


def test_payload_uses_actual_accepted_metadata_without_tensor_io(tmp_path):
    m = module()
    fixture(tmp_path, m)
    payload, config = m.prepare(m.transport().Snapshots(), tmp_path)
    assert len(payload) == 14
    assert all(Path(n).suffix in {".json", ".py", ".md"} for n in payload)
    assert config["accepted_evaluation"]["config"]["sha256"] == m.E_CONFIG_SHA
    assert config["code"]["driver"]["path"] == m.REMOTE + "/code-v1/evaluate_phase.py"
    assert config["cuda"]["external_owner_baseline"] == []
    assert config["timeout_seconds"] == 600
    assert config["inner_timeout_seconds"] == 480


def test_rejects_code_modified_after_review(tmp_path):
    m = module()
    fixture(tmp_path, m)
    (tmp_path / "decompose_cache.py").write_text("# changed\n")
    with pytest.raises(ValueError, match="unreviewed"):
        m.prepare(m.transport().Snapshots(), tmp_path)


def test_rejects_missing_review_and_symlink(tmp_path):
    m = module()
    with pytest.raises(FileNotFoundError):
        m.prepare(m.transport().Snapshots(), tmp_path)
    fixture(tmp_path, m)
    path = tmp_path / "decompose_cache.py"
    path.unlink()
    path.symlink_to(tmp_path / "launch_decomposition.py")
    with pytest.raises(OSError):
        m.prepare(m.transport().Snapshots(), tmp_path)


def test_rejects_changed_projection_even_when_caps_fit(tmp_path):
    m = module()
    fixture(tmp_path, m)
    path = tmp_path / "resource-projection-v1.json"
    projection = json.loads(path.read_bytes())
    projection["metric_rows"] = 10000
    path.write_bytes(m.canonical(projection))
    with pytest.raises(ValueError, match="projection review"):
        m.prepare(m.transport().Snapshots(), tmp_path)


def test_freeze_is_exclusive_and_contains_no_tensors(tmp_path):
    m = module()
    fixture(tmp_path, m)
    bundle = m.freeze(tmp_path)
    assert bundle["files"] == 14 and bundle["tensor_files"] == 0
    raw = (tmp_path / "code-config-data-v1.tar.gz").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == bundle["archive"]["sha256"]
    with pytest.raises(FileExistsError):
        m.freeze(tmp_path)
    assert (tmp_path / "code-config-data-v1.tar.gz").read_bytes() == raw


def test_capacity_template_changes_only_disk_requirement():
    m = module()
    helper = m.transport()
    modified = m.capacity_script(helper)
    assert (
        modified.replace(
            "int(sys.argv[3])", "p['tensor_budget']['native_reference_bytes_maximum']"
        )
        == helper.CAPACITY
    )
    with pytest.raises(ValueError):
        m.capacity_script(SimpleNamespace(CAPACITY="changed"))


def test_missing_prerequisite_never_calls_remote(tmp_path, monkeypatch):
    m = module()
    helper = m.transport()
    calls = []
    helper.remote = lambda *args, **kwargs: calls.append(args)
    monkeypatch.setattr(m, "transport", lambda: helper)
    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(
        m,
        "load_bundle",
        lambda _: (helper.Snapshots(), {"config": {"sha256": "abc"}}, {}),
    )
    with pytest.raises(FileNotFoundError):
        m.operate("run")
    assert not calls and not (tmp_path / "run-v1.claim").exists()


def test_existing_claim_never_calls_remote(tmp_path, monkeypatch):
    m = module()
    helper = m.transport()
    calls = []
    helper.remote = lambda *args, **kwargs: calls.append(args)
    monkeypatch.setattr(m, "transport", lambda: helper)
    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(
        m,
        "load_bundle",
        lambda _: (helper.Snapshots(), {"config": {"sha256": "abc"}}, {}),
    )
    (tmp_path / "upload-v1.claim").write_text("previous attempt\n")
    with pytest.raises(FileExistsError):
        m.operate("upload")
    assert not calls


def test_bound_bootstrap_rejects_changed_code_before_execution(tmp_path):
    import subprocess
    import sys

    m = module()
    script = tmp_path / "candidate.py"
    sentinel = tmp_path / "must-not-exist"
    script.write_text(
        f"from pathlib import Path; Path({str(sentinel)!r}).write_text('ran')"
    )
    completed = subprocess.run(
        [sys.executable, "-c", m.RUN_BOUND, str(script), "0" * 64], capture_output=True
    )
    assert completed.returncode != 0 and not sentinel.exists()


def test_canonical_rejects_nonfinite_metadata():
    with pytest.raises(ValueError):
        module().canonical({"invalid": float("inf")})
