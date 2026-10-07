from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "operate_training_under_test", ROOT / "operate_training.py"
)
assert SPEC and SPEC.loader
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)


def _binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _base() -> tuple[dict[str, Any], dict[str, Any]]:
    bundle = {
        "config": {"path": "/config", "bytes": 1, "sha256": "a" * 64},
        "archive": {"path": "/archive", "bytes": 1, "sha256": "b" * 64},
        "manifest": {"path": "/manifest", "bytes": 1, "sha256": "c" * 64},
        "files": 19,
    }
    config = {
        "output_root": subject.REMOTE + "/attempt-v1",
        "code": {"launcher": {"path": subject.REMOTE + "/code-v1/bounded_launcher.py"}},
        "cuda": {
            "gpu_uuid": "GPU-X",
            "minimum_free_bytes": 10,
            "minimum_host_available_bytes": 20,
            "disk_reserve_bytes": 30,
        },
        "lock": {"path": "/lock", "device": 1, "inode": 2},
        "tensor_budget": {"pair_endpoint_serialized_bytes_maximum": 623673984},
    }
    return bundle, config


def _cpu(bundle: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "qwen-granite-fresh-map-initialization-paired-training-cpu-validation/v1",
        "config_sha256": bundle["config"]["sha256"],
        "cpu_validation_passed": True,
        "training_cases_verified": 960,
        "arms_verified": 2,
        "total_updates_planned": 1920,
        "historical_tensor_files_statted": 992,
        "historical_tensor_files_hashed": 0,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "torch_imported": True,
        "imported_helpers": subject.CPU_HELPERS,
        "cuda_initialized": False,
        **subject.FLAGS,
    }


def _run(bundle: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    dispatch = {
        "schema": "qwen-granite-fresh-map-initialization-paired-training-dispatch/v1",
        "config_sha256": bundle["config"]["sha256"],
        "monitor_pid": 123,
        "output": config["output_root"] + "/run-v1",
        "unix": 1.0,
        **subject.FLAGS,
    }
    arguments = [
        "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
        config["code"]["launcher"]["path"],
        "--config",
        subject.REMOTE + "/code-v1/protocol-gh200-v1.json",
        "--config-sha256",
        bundle["config"]["sha256"],
        "--monitor",
    ]
    return {
        "dispatch": dispatch,
        "proof": {
            "dispatch": dispatch,
            "monitor_launch": {
                **dispatch,
                "schema": "qwen-granite-fresh-map-initialization-paired-training-monitor-launch/v1",
                "arguments": arguments,
            },
            "process_arguments": [arguments[0], "/proc/self/fd/7", *arguments[2:]],
            "monitor_alive": True,
        },
    }


def test_exact_cpu_and_monitor_results_pass() -> None:
    bundle, config = _base()
    subject.validate_result("validate", _cpu(bundle), config, bundle)
    subject.validate_result("run", _run(bundle, config), config, bundle)


@pytest.mark.parametrize(
    ("kind", "mutation"),
    [
        ("cpu", lambda value: value.update(training_cases_verified=959)),
        ("cpu", lambda value: value.update(imported_helpers=[])),
        ("run", lambda value: value["proof"].update(monitor_alive=False)),
        (
            "run",
            lambda value: value["proof"]["monitor_launch"].update(arguments=[]),
        ),
    ],
)
def test_result_hostiles_fail(kind: str, mutation: Any) -> None:
    bundle, config = _base()
    value = _cpu(bundle) if kind == "cpu" else _run(bundle, config)
    mutation(value)
    with pytest.raises(ValueError):
        subject.validate_result(
            "validate" if kind == "cpu" else "run", value, config, bundle
        )


class _Snapshots:
    def __init__(self, values: dict[Path, tuple[bytes, dict[str, Any]]]) -> None:
        self.values = values

    def get(self, path: Path) -> tuple[bytes, dict[str, Any]]:
        return self.values[path]


def test_receipt_replays_raw_stdout_and_rejects_detached_result() -> None:
    bundle, config = _base()
    result = _cpu(bundle)
    raw = (json.dumps(result) + "\n").encode()
    stdout_path = ROOT / "validate-v1.validate.stdout"
    stderr_path = ROOT / "validate-v1.validate.stderr"
    bundle_path = ROOT / "bundle-v1.json"
    review_path = ROOT / "operator-independent-review-v1.json"
    bundle_raw, review_raw = b"bundle", b"review"
    values = {
        stdout_path: (raw, _binding(raw, stdout_path)),
        stderr_path: (b"", _binding(b"", stderr_path)),
        bundle_path: (bundle_raw, _binding(bundle_raw, bundle_path)),
        review_path: (review_raw, _binding(review_raw, review_path)),
    }
    receipt = {
        "schema": "qwen-granite-fresh-map-initialization-paired-training-operator-receipt/v1",
        "stage": "validate",
        "config_sha256": bundle["config"]["sha256"],
        "config": bundle["config"],
        "bundle": values[bundle_path][1],
        "code_review": values[review_path][1],
        "started_unix": 1.0,
        "finished_unix": 2.0,
        "success": True,
        "evidence": [
            {
                "action": "validate",
                "returncode": 0,
                "stdout": values[stdout_path][1],
                "stderr": values[stderr_path][1],
            }
        ],
        "result": result,
        "error_type": None,
        "error": None,
        **subject.FLAGS,
    }
    snapshots = _Snapshots(values)
    subject.validate_receipt(receipt, "validate", snapshots, config, bundle)
    changed = copy.deepcopy(receipt)
    changed["result"]["measurement_cases_verified"] = 31
    with pytest.raises(ValueError, match="detached"):
        subject.validate_receipt(changed, "validate", snapshots, config, bundle)


def _cohort_inputs():
    cohort_path = subject.STUDY / "cohort-v1/data-v1/cases-v1.json"
    acceptance_path = subject.STUDY / "cohort-v1/cohort-independent-acceptance-v1.json"
    raw = b'{"cases":[]}'
    binding = _binding(raw, cohort_path)
    acceptance = dict(
        schema="qwen-granite-fresh-map-initialization-cohort-independent-acceptance/v1",
        verdict="ACCEPT_FROZEN_OUTCOME_BLIND_DEV64",
        approved=True,
        reviewed_by="/root/local_probe_review",
        cases=64,
        fresh_dev=True,
        frozen_before_screen_results=True,
        cohort=binding,
        **subject.FLAGS,
    )
    return cohort_path, acceptance_path, raw, acceptance


def test_cohort_gate_binds_independent_acceptance_and_exact_bytes():
    cp, ap, raw, value = _cohort_inputs()
    acceptance_raw = json.dumps(value).encode()
    snap = _Snapshots(
        {
            cp: (raw, _binding(raw, cp)),
            ap: (acceptance_raw, _binding(acceptance_raw, ap)),
        }
    )
    assert subject.cohort_gate(snap)["cohort"] == value["cohort"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("cases", 63),
        ("fresh_dev", False),
        ("frozen_before_screen_results", False),
        ("approved", False),
        ("reviewed_by", "/root"),
        ("quality_certified", True),
    ],
)
def test_cohort_gate_rejects_missing_fresh_review(field, value):
    cp, ap, raw, acceptance = _cohort_inputs()
    acceptance[field] = value
    ar = json.dumps(acceptance).encode()
    with pytest.raises(ValueError):
        subject.cohort_gate(
            _Snapshots({cp: (raw, _binding(raw, cp)), ap: (ar, _binding(ar, ap))})
        )


def test_unreviewed_builder_never_executes(tmp_path, monkeypatch):
    monkeypatch.setattr(subject, "ROOT", tmp_path)
    marker = tmp_path / "executed"
    builder = f"from pathlib import Path\nPath({str(marker)!r}).touch()\n".encode()
    bp = tmp_path / "build_training_bundle.py"
    rp = tmp_path / "code-independent-review-v1.json"
    review = dict(schema="wrong", approved=True, files={})
    rr = json.dumps(review).encode()
    snapshots = _Snapshots(
        {bp: (builder, _binding(builder, bp)), rp: (rr, _binding(rr, rp))}
    )
    with pytest.raises(ValueError, match="exact independent review"):
        subject.build_payload(None, snapshots)
    assert not marker.exists()


def test_review_gate_rejects_unlisted_authority():
    review = dict(
        schema="qwen-granite-fresh-map-matched-training-code-review/v1",
        verdict="APPROVE",
        approved=True,
        reviewed_by="/root/local_probe_review",
        files={},
        **subject.FLAGS,
    )
    subject.review_gate(review, "code", {"files"})
    with pytest.raises(ValueError, match="exact independent review"):
        subject.review_gate({**review, "launch_authorized": True}, "code", {"files"})


class _DiskSnapshots:
    def __init__(self, fail_at=None):
        self.calls = 0
        self.fail_at = fail_at

    def get(self, path):
        raw = subject.read_regular(path)
        return raw, _binding(raw, path)

    def revalidate(self):
        self.calls += 1
        if self.calls == self.fail_at:
            raise ValueError("injected snapshot change")


def _durable(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)


def _transport():
    import types

    return types.SimpleNamespace(durable=_durable, binding=_binding)


def test_freeze_publishes_commit_marker_and_rolls_back_owned_files(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(subject, "ROOT", tmp_path)
    artifacts = {"archive.tar.gz": b"archive", "bundle-v1.json": b"bundle"}
    with pytest.raises(ValueError, match="injected"):
        subject.publish_freeze(
            _transport(), {"a.py": b"a"}, artifacts, _DiskSnapshots(fail_at=2)
        )
    assert list(tmp_path.iterdir()) == []
    subject.publish_freeze(_transport(), {"a.py": b"a"}, artifacts, _DiskSnapshots())
    assert (tmp_path / "bundle-v1.json").read_bytes() == b"bundle"
    assert (tmp_path / "upload-v1/a.py").read_bytes() == b"a"


def test_freeze_rollback_preserves_concurrent_replacement(tmp_path, monkeypatch):
    monkeypatch.setattr(subject, "ROOT", tmp_path)
    original = subject.os.link

    def hostile_link(source, destination):
        if destination.name == "bundle-v1.json":
            prior = tmp_path / "upload-v1/a.py"
            prior.unlink()
            prior.write_bytes(b"concurrent replacement")
            raise OSError("injected link failure")
        return original(source, destination)

    monkeypatch.setattr(subject.os, "link", hostile_link)
    with pytest.raises(OSError, match="injected"):
        subject.publish_freeze(
            _transport(),
            {"a.py": b"a"},
            {"bundle-v1.json": b"bundle"},
            _DiskSnapshots(),
        )
    assert (tmp_path / "upload-v1/a.py").read_bytes() == b"concurrent replacement"
    assert not (tmp_path / "bundle-v1.json").exists()


def _package(tmp_path, monkeypatch):
    import io
    import tarfile

    monkeypatch.setattr(subject, "ROOT", tmp_path)
    config = b'{"example":1}'
    payload = {f"file{i}.py": str(i).encode() for i in range(16)}
    payload["protocol-gh200-v1.json"] = config
    monkeypatch.setattr(subject, "build_payload", lambda d, snap: (payload, config))
    (tmp_path / "upload-v1").mkdir()
    for name, raw in payload.items():
        (tmp_path / "upload-v1" / name).write_bytes(raw)
    for name in ("operate_training.py", "test_operate_training.py"):
        (tmp_path / name).write_bytes(name.encode())
    review = dict(
        schema="qwen-granite-fresh-map-matched-training-operator-review/v1",
        verdict="APPROVE",
        approved=True,
        reviewed_by="/root/local_probe_review",
        operator=_binding(b"operate_training.py", tmp_path / "operate_training.py"),
        test=_binding(
            b"test_operate_training.py", tmp_path / "test_operate_training.py"
        ),
        **subject.FLAGS,
    )
    (tmp_path / "operator-independent-review-v1.json").write_text(json.dumps(review))
    manifest: dict[str, Any] = dict(
        schema="selected-layer-upload/v1",
        remote_directory=subject.REMOTE + "/code-v1",
        contains_tensors=False,
        files={
            name: _binding(raw, subject.REMOTE + "/code-v1/" + name)
            for name, raw in payload.items()
        },
        **subject.FLAGS,
    )
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tf:
        for name, raw in payload.items():
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            tf.addfile(member, io.BytesIO(raw))
    bundle: dict[str, Any] = dict(
        schema="qwen-granite-fresh-map-initialization-paired-training-bundle/v1",
        files=17,
        tensor_files=0,
        **subject.FLAGS,
    )
    for label, name, raw in [
        ("config", "protocol-gh200-v1.json", config),
        ("manifest", "upload-manifest-v1.json", json.dumps(manifest).encode()),
        ("archive", "code-config-data-v1.tar.gz", buffer.getvalue()),
    ]:
        (tmp_path / name).write_bytes(raw)
        bundle[label] = _binding(raw, tmp_path / name)
    (tmp_path / "bundle-v1.json").write_text(json.dumps(bundle))
    return bundle, manifest


def test_load_bundle_validates_real_archive_and_review(tmp_path, monkeypatch):
    bundle, _ = _package(tmp_path, monkeypatch)
    observed, config = subject.load_bundle(_transport(), _DiskSnapshots())
    assert observed == bundle and config == {"example": 1}


@pytest.mark.parametrize(
    "mutation",
    ["schema", "path", "count", "flag", "inventory", "archive", "extra_staged"],
)
def test_load_bundle_rejects_malformed_inventory_before_actions(
    tmp_path, monkeypatch, mutation
):
    bundle, manifest = _package(tmp_path, monkeypatch)
    if mutation == "schema":
        bundle["schema"] = "other"
    elif mutation == "path":
        bundle["config"]["path"] = "/elsewhere"
    elif mutation == "count":
        bundle["files"] = 18
    elif mutation == "flag":
        bundle["route_qualified"] = True
    elif mutation == "extra_staged":
        (tmp_path / "upload-v1/extra.json").write_bytes(b"{}")
    elif mutation == "inventory":
        manifest["files"]["extra.json"] = _binding(
            b"{}", subject.REMOTE + "/code-v1/extra.json"
        )
        raw = json.dumps(manifest).encode()
        path = tmp_path / "upload-manifest-v1.json"
        path.write_bytes(raw)
        bundle["manifest"] = _binding(raw, path)
    elif mutation == "archive":
        import io
        import tarfile

        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tf:
            member = tarfile.TarInfo("../escape.py")
            member.size = 1
            tf.addfile(member, io.BytesIO(b"x"))
        path = tmp_path / "code-config-data-v1.tar.gz"
        path.write_bytes(buffer.getvalue())
        bundle["archive"] = _binding(buffer.getvalue(), path)
    (tmp_path / "bundle-v1.json").write_text(json.dumps(bundle))
    with pytest.raises(ValueError):
        subject.load_bundle(_transport(), _DiskSnapshots())


def test_publication_replacement_at_marker_is_detected(tmp_path, monkeypatch):
    monkeypatch.setattr(subject, "ROOT", tmp_path)
    original = subject.os.link

    def replace_at_marker(source, destination):
        original(source, destination)
        if destination.name == "bundle-v1.json":
            path = tmp_path / "upload-v1/a.py"
            path.unlink()
            path.write_bytes(b"competitor")

    monkeypatch.setattr(subject.os, "link", replace_at_marker)
    with pytest.raises(ValueError, match="publication changed"):
        subject.publish_freeze(
            _transport(),
            {"a.py": b"a"},
            {"bundle-v1.json": b"bundle"},
            _DiskSnapshots(),
        )
    assert (tmp_path / "upload-v1/a.py").read_bytes() == b"competitor"
    assert not (tmp_path / "bundle-v1.json").exists()


@pytest.mark.parametrize("directory", [False, True])
def test_rollback_preserves_replacement_at_rename(tmp_path, monkeypatch, directory):
    path = tmp_path / "owned"
    if directory:
        path.mkdir()
    else:
        path.write_bytes(b"ours")
    stat = path.lstat()
    observed = (stat.st_dev, stat.st_ino) if directory else subject.identity(stat)
    original = subject._rename_noreplace

    def replace_at_rename(source, destination):
        if source == path:
            # Keep the old inode alive to prevent immediate inode reuse.
            path.rename(tmp_path / "old-inode")
            if directory:
                path.mkdir()
                (path / "competitor").write_bytes(b"theirs")
            else:
                path.write_bytes(b"theirs")
        original(source, destination)

    monkeypatch.setattr(subject, "_rename_noreplace", replace_at_rename)
    subject.rollback_owned(path, observed, directory=directory)
    assert (path / "competitor" if directory else path).read_bytes() == b"theirs"


def test_rollback_directory_preserves_new_contents(tmp_path):
    path = tmp_path / "owned"
    path.mkdir()
    stat = path.stat()
    (path / "competitor").write_bytes(b"theirs")
    subject.rollback_owned(path, (stat.st_dev, stat.st_ino), directory=True)
    assert (path / "competitor").read_bytes() == b"theirs"
