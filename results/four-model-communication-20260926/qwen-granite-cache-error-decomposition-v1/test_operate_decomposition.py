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
    for local, _ in m.DOCUMENTS.values():
        (tmp_path / local).write_bytes((m.ROOT / local).read_bytes())
    (tmp_path / "code-independent-review-v1.json").write_bytes(
        m.canonical(
            {
                "schema": "qwen-granite-cache-error-decomposition-code-review/v1",
                "approved": True,
                "verdict": "APPROVE_FIXED_E64_CACHE_ERROR_DIAGNOSTIC_CODE",
                "reviewed_by": "/root/local_probe_review",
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
    with pytest.raises(ValueError, match="pinned reviewed document"):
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
        modified.replace("'gpu_uuid':p['cuda']['gpu_uuid'],", "").replace(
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
    (tmp_path / "test_operate_decomposition.py").write_text("# fixture\n")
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


@pytest.mark.parametrize("mutation", ["extra", "verdict", "reviewer"])
def test_code_review_must_match_exact_contract(tmp_path, mutation):
    m = module()
    fixture(tmp_path, m)
    path = tmp_path / "code-independent-review-v1.json"
    review = json.loads(path.read_bytes())
    if mutation == "extra":
        review["extra"] = True
    elif mutation == "verdict":
        review["verdict"] = "unreviewed"
    else:
        review["reviewed_by"] = "/root"
    path.write_bytes(m.canonical(review))
    with pytest.raises(ValueError, match="review"):
        m.prepare(m.transport().Snapshots(), tmp_path)


def test_incomplete_capacity_cannot_authorize_launch():
    m = module()
    with pytest.raises(ValueError, match="capacity"):
        m.validate_result(
            "capacity",
            {"observed_unix": 1, "lock_free": True, "attempt_absent": True},
            {},
            {"config": {"sha256": "abc"}},
        )


def test_arbitrary_launcher_json_is_not_success():
    m = module()
    with pytest.raises(ValueError, match="dispatch"):
        m.validate_result("run", {"started": True}, {}, {"config": {"sha256": "abc"}})


def test_durable_publication_retries_short_writes_and_syncs(tmp_path, monkeypatch):
    m = module()
    original_write = m.os.write
    original_sync = m.os.fsync
    syncs = []

    def short_write(fd, raw):
        return original_write(fd, raw[:3])

    def observed_sync(fd):
        syncs.append(fd)
        return original_sync(fd)

    monkeypatch.setattr(m.os, "write", short_write)
    monkeypatch.setattr(m.os, "fsync", observed_sync)
    destination = tmp_path / "claim"
    m.durable(destination, b"all thirteen!")
    assert destination.read_bytes() == b"all thirteen!"
    assert len(syncs) == 2
    with pytest.raises(FileExistsError):
        m.durable(destination, b"duplicate")


def test_failed_freeze_preserves_owned_staging_without_exposing_payload(
    tmp_path, monkeypatch
):
    m = module()
    fixture(tmp_path, m)
    original = m.durable
    count = 0

    def interrupted(path, raw):
        nonlocal count
        count += 1
        if count == 3:
            raise OSError("injected interruption")
        return original(path, raw)

    monkeypatch.setattr(m, "durable", interrupted)
    with pytest.raises(OSError, match="injected"):
        m.freeze(tmp_path)
    assert (tmp_path / "upload-v1.staging").is_dir()
    assert not (tmp_path / "upload-v1").exists()
    assert not (tmp_path / "bundle-v1.json").exists()
    with pytest.raises(FileExistsError):
        m.freeze(tmp_path)


def mocked_upload(tmp_path, monkeypatch, remote):
    import subprocess

    m = module()
    helper = m.transport()
    snapshots = helper.Snapshots()
    for name in (
        "test_operate_decomposition.py",
        "bundle-v1.json",
        "code-independent-review-v1.json",
    ):
        (tmp_path / name).write_text("{}\n")
    snapshots.get(tmp_path / "bundle-v1.json")
    snapshots.get(tmp_path / "code-independent-review-v1.json")
    helper.remote = remote
    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(m, "transport", lambda: helper)
    monkeypatch.setattr(
        m,
        "load_bundle",
        lambda _: (
            snapshots,
            {
                "config": {"sha256": "abc"},
                "archive": {"sha256": "def"},
                "manifest": {"sha256": "ghi"},
            },
            {},
        ),
    )
    monkeypatch.setattr(
        m.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, b"", b"")
    )
    return m


def test_invalid_utf8_external_evidence_survives_failure(tmp_path, monkeypatch):
    import subprocess

    calls = []

    def remote(*args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(
            args, 0, b"" if len(calls) == 1 else b"\xffinvalid-json", b"raw diagnostic"
        )

    m = mocked_upload(tmp_path, monkeypatch, remote)
    with pytest.raises(UnicodeDecodeError):
        m.operate("upload")
    assert (tmp_path / "upload-v1.install.stdout").read_bytes() == b"\xffinvalid-json"
    assert (tmp_path / "upload-v1.install.stderr").read_bytes() == b"raw diagnostic"
    receipt = json.loads((tmp_path / "root-upload-v1.json").read_bytes())
    assert receipt["success"] is False and len(receipt["evidence"]) == 4
    assert (tmp_path / "upload-v1.claim").exists()


def test_post_action_snapshot_change_stops_before_next_action(tmp_path, monkeypatch):
    import subprocess

    calls = []

    def remote(*args, **kwargs):
        calls.append(args)
        (tmp_path / "bundle-v1.json").write_text("changed after remote action\n")
        return subprocess.CompletedProcess(args, 0, b"remote mkdir done", b"")

    m = mocked_upload(tmp_path, monkeypatch, remote)
    with pytest.raises(ValueError, match="changed"):
        m.operate("upload")
    assert len(calls) == 1
    assert (tmp_path / "upload-v1.mkdir.stdout").read_bytes() == b"remote mkdir done"
    assert (
        json.loads((tmp_path / "root-upload-v1.json").read_bytes())["success"] is False
    )


def test_actual_driver_cpu_receipt_matches_operator(tmp_path, monkeypatch):
    """Exercise the producer's actual CPU receipt across the operator boundary."""
    m = module()
    fixture(tmp_path, m)
    payload, config = m.prepare(m.transport().Snapshots(), tmp_path)
    path = Path(__file__).with_name("decompose_cache.py")
    spec = importlib.util.spec_from_file_location(
        "actual_decomposition_driver_for_operator", path
    )
    assert spec is not None and spec.loader is not None
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    accepted = json.loads((m.EVALUATION / "protocol-gh200-v1.json").read_bytes())
    helper_names = sorted(accepted["helpers"])
    assert helper_names == m.CPU_HELPERS
    monkeypatch.setattr(
        driver,
        "validate_prerequisites",
        lambda _: {
            "accepted_inputs": {"dev": list(range(64))},
            "accepted_config": accepted,
            "reference_driver": SimpleNamespace(
                load_helpers=lambda _: dict.fromkeys(helper_names)
            ),
        },
    )
    config_file = tmp_path / "protocol-gh200-v1.json"
    config_file.write_bytes(payload["protocol-gh200-v1.json"])
    bound = m.binding(config_file.read_bytes(), config_file)
    actual_receipt = driver.cpu_validate(config_file, bound["sha256"])
    m.validate_result("validate", actual_receipt, config, {"config": bound})
