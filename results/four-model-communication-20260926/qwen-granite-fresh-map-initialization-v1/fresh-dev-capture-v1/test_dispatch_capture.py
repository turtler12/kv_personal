from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "dispatch_capture.py"


def load() -> Any:
    spec = importlib.util.spec_from_file_location("capture_dispatch_test", DRIVER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_bound_file_rejects_symlink(tmp_path: Path) -> None:
    subject = load()
    path = tmp_path / "value.json"
    path.write_bytes(b"{}")
    assert subject.binding(path)["sha256"] == hashlib.sha256(b"{}").hexdigest()
    link = tmp_path / "link.json"
    link.symlink_to(path)
    with pytest.raises(OSError):
        subject.binding(link)


def test_remote_shell_quoting_and_fixed_destination(monkeypatch) -> None:
    subject = load()
    seen = []

    def run(args, **kwargs):
        seen.append((args, kwargs))
        return subprocess.CompletedProcess(args, 0, "ok", "")

    monkeypatch.setattr(subject.subprocess, "run", run)
    script = "print('literal `$thing` and $(not-a-command)')"
    subject.remote(script, "an argument with spaces")
    args, options = seen[0]
    assert args[-2] == "ubuntu@192.222.58.253"
    assert shlex.split(args[-1]) == [
        subject.PYTHON,
        "-c",
        script,
        "an argument with spaces",
    ]
    assert options["timeout"] == 180 and options["check"] is True


def _binding(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def fixture(subject, root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    root.mkdir(parents=True, exist_ok=True)
    config = {
        "cuda": {
            "minimum_free_bytes": 50 << 30,
            "minimum_host_available_bytes": 64 << 30,
            "disk_reserve_bytes": 30 << 30,
            "gpu_uuid": "GPU-fixed",
        },
        "tensor_budget": {"serialized_bytes_maximum": 9 << 30},
        "lock": {"path": "/lock", "device": 1, "inode": 2},
    }
    (root / "protocol-gh200-v1.json").write_text(json.dumps(config))
    (root / "code-config-data-v1.tar.gz").write_bytes(b"archive")
    names = {
        "capture_phase.py",
        "launch_capture.py",
        "collect_capture.py",
        "operate_capture.py",
        "PROPOSAL.md",
        "proposal-independent-review-v1.json",
        "fresh-dev-cases-v1.json",
        "fresh-dev-independent-acceptance-v1.json",
        "training-config.json",
        "training-independent-acceptance-v1.json",
        "training-result-v1.json",
        "training-physical-closure-v1.json",
        "code-review-v1.json",
        "protocol-gh200-v1.json",
        *(f"{name}.py" for name in subject.HELPERS),
    }
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": subject.REMOTE + "/code-v1",
        "contains_tensors": False,
        "files": {
            name: {
                "path": subject.REMOTE + "/code-v1/" + name,
                "bytes": 1,
                "sha256": "a" * 64,
            }
            for name in names
        },
    }
    (root / "upload-manifest-v1.json").write_text(json.dumps(manifest))
    bundle = {
        "config": _binding(root / "protocol-gh200-v1.json"),
        "manifest": _binding(root / "upload-manifest-v1.json"),
        "archive": _binding(root / "code-config-data-v1.tar.gz"),
        "files": 20,
        "new_tensor_files": 0,
        "new_tensor_bytes": 0,
        **subject.FLAGS,
    }
    (root / "bundle-receipt-v1.json").write_text(json.dumps(bundle))
    return config, bundle


def receipt(
    subject,
    root: Path,
    stage: str,
    stdout: dict[str, Any],
    bindings: dict[str, dict[str, Any]],
    now: float,
) -> dict[str, Any]:
    stdout_raw = (json.dumps(stdout) + "\n").encode()
    stderr_raw = b""
    stdout_path = root / f"root-{stage}-v1.json.raw.stdout"
    stderr_path = root / f"root-{stage}-v1.json.raw.stderr"
    stdout_path.write_bytes(stdout_raw)
    stderr_path.write_bytes(stderr_raw)
    return {
        "schema": f"qwen-granite-fresh-map-initialization-source-capture-{stage}-observation/v1",
        "stage": stage,
        "started_unix": now - 2,
        "finished_unix": now - 1,
        "returncode": 0,
        "stdout": stdout_raw.decode(),
        "stderr": "",
        "config_sha256": bindings["config"]["sha256"],
        "config": bindings["config"],
        "bundle": bindings["bundle"],
        "operator": bindings["operator"],
        "dispatch_review": bindings["dispatch_review"],
        "raw_stdout": _binding(stdout_path),
        "raw_stderr": _binding(stderr_path),
        "error_type": None,
        "error": None,
        **subject.FLAGS,
    }


@pytest.mark.parametrize(
    "mutation",
    [
        None,
        "upload_count",
        "cpu_helpers",
        "capacity_disk",
        "readiness_binding",
        "readiness_extra",
    ],
)
def test_run_requires_exact_stage_and_readiness_evidence(
    tmp_path: Path, monkeypatch, mutation: str | None
) -> None:
    subject = load()
    root = tmp_path / "capture"
    config, bundle = fixture(subject, root)
    monkeypatch.setattr(subject, "ROOT", root)
    monkeypatch.setattr(subject.time, "time", lambda: 1000.0)
    for name in (
        "dispatch_capture.py",
        "test_dispatch_capture.py",
        "dispatch-code-review-v1.json",
    ):
        (root / name).write_text(name)
    bindings = {
        "config": _binding(root / "protocol-gh200-v1.json"),
        "bundle": _binding(root / "bundle-receipt-v1.json"),
        "operator": _binding(root / "dispatch_capture.py"),
        "dispatch_review": _binding(root / "dispatch-code-review-v1.json"),
    }
    upload = {
        "installed_files": 19 if mutation == "upload_count" else 20,
        "archive_sha256": bundle["archive"]["sha256"],
        "manifest_sha256": bundle["manifest"]["sha256"],
        "tensor_files": 0,
    }
    cpu = {
        "schema": "qwen-granite-fresh-map-initialization-source-capture-cpu-validation/v1",
        "config_sha256": bindings["config"]["sha256"],
        "cpu_validation_passed": True,
        "cases_verified": 64,
        "reused_source_files_verified": 0,
        "imported_helpers": subject.HELPERS[:-1]
        if mutation == "cpu_helpers"
        else subject.HELPERS,
        "torch_imported": True,
        "cuda_initialized": False,
        **subject.FLAGS,
    }
    capacity = {
        "observed_unix": 999.0,
        "free_bytes": 60 << 30,
        "host_available_bytes": 70 << 30,
        "disk_free_bytes": 1 if mutation == "capacity_disk" else 50 << 30,
        "gpu_owners": "",
        "lock_free": True,
        "lock": config["lock"],
        "attempt_absent": True,
    }
    values = {
        "upload": receipt(subject, root, "upload", upload, bindings, 1000),
        "validate": receipt(subject, root, "validate", cpu, bindings, 1000),
        "capacity": receipt(subject, root, "capacity", capacity, bindings, 1000),
    }
    for name, value in values.items():
        (root / f"root-{name}-v1.json").write_text(json.dumps(value))
    snapshots = subject.Snapshots()
    readiness = {
        "schema": "qwen-granite-fresh-map-initialization-source-capture-root-readiness/v1",
        "verdict": "APPROVE_ONE_SOURCE_CAPTURE_GPU_DISPATCH",
        "approved": True,
        "config": bindings["config"],
        "bundle": bindings["bundle"],
        "operator": bindings["operator"],
        "dispatch_review": bindings["dispatch_review"],
        "stages": {name: _binding(root / f"root-{name}-v1.json") for name in values},
        **subject.FLAGS,
    }
    if mutation == "readiness_binding":
        readiness["stages"]["capacity"]["sha256"] = "f" * 64
    if mutation == "readiness_extra":
        readiness["gpu_authorized"] = True
    (root / "root-readiness-v1.json").write_text(json.dumps(readiness))
    if mutation is None:
        subject.require_run_prerequisites(
            config, bindings["config"]["sha256"], snapshots, bindings
        )
    else:
        with pytest.raises(ValueError):
            subject.require_run_prerequisites(
                config, bindings["config"]["sha256"], snapshots, bindings
            )


def test_dispatch_review_is_exact_and_false_flagged(tmp_path: Path) -> None:
    subject = load()
    operator, tests = (
        tmp_path / "dispatch_capture.py",
        tmp_path / "test_dispatch_capture.py",
    )
    operator.write_text("operator")
    tests.write_text("tests")
    review = {
        "schema": "qwen-granite-fresh-map-initialization-source-capture-dispatch-code-review/v1",
        "verdict": "APPROVE_BOUND_SOURCE_CAPTURE_DISPATCH",
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        "files": {
            "dispatch_capture.py": _binding(operator),
            "test_dispatch_capture.py": _binding(tests),
        },
        **subject.FLAGS,
    }
    subject._validate_dispatch_review(review, _binding(operator), _binding(tests))
    review["promotion_allowed"] = True
    with pytest.raises(ValueError, match="flags changed"):
        subject._validate_dispatch_review(review, _binding(operator), _binding(tests))
    review["promotion_allowed"] = False
    review["gpu_authorized"] = True
    with pytest.raises(ValueError, match="exact dispatch"):
        subject._validate_dispatch_review(review, _binding(operator), _binding(tests))
    review.pop("gpu_authorized")
    review["reviewed_by"] = ""
    with pytest.raises(ValueError, match="exact dispatch"):
        subject._validate_dispatch_review(review, _binding(operator), _binding(tests))


def test_action_boundary_revalidates_snapshots_before_call(tmp_path: Path) -> None:
    subject = load()
    path = tmp_path / "bound.json"
    path.write_text("{}")
    snapshots = subject.Snapshots()
    snapshots.get(path)
    replacement = tmp_path / "replacement.json"
    replacement.write_text("[]")
    replacement.replace(path)
    called = False

    def action() -> None:
        nonlocal called
        called = True

    with pytest.raises(ValueError, match="changed"):
        subject._act(snapshots, action)
    assert called is False


def test_observation_write_is_complete_fsynced_and_bytes_are_normalized(
    tmp_path: Path, monkeypatch
) -> None:
    subject = load()
    output = tmp_path / "observation.json"
    original_write, original_fsync = os.write, os.fsync
    writes: list[int] = []
    fsyncs: list[int] = []

    def short_write(descriptor: int, raw: bytes) -> int:
        amount = max(1, len(raw) // 3)
        writes.append(amount)
        return original_write(descriptor, raw[:amount])

    def tracked_fsync(descriptor: int) -> None:
        fsyncs.append(descriptor)
        original_fsync(descriptor)

    monkeypatch.setattr(os, "write", short_write)
    monkeypatch.setattr(os, "fsync", tracked_fsync)
    subject._publish(output, {"stdout": subject._text(b"bad\xff")})
    assert json.loads(output.read_bytes())["stdout"] == "bad�"
    assert len(writes) > 1
    assert len(fsyncs) == 2


def test_main_persists_raw_bytes_before_postaction_lineage_rejection(
    tmp_path: Path, monkeypatch
) -> None:
    subject = load()
    root = tmp_path / "capture"
    _, bundle = fixture(subject, root)
    monkeypatch.setattr(subject, "ROOT", root)
    local_test = root / "test_dispatch_capture.py"
    local_test.write_text("reviewed test\n")
    review = {
        "schema": "qwen-granite-fresh-map-initialization-source-capture-dispatch-code-review/v1",
        "verdict": "APPROVE_BOUND_SOURCE_CAPTURE_DISPATCH",
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        "files": {
            "dispatch_capture.py": _binding(DRIVER),
            "test_dispatch_capture.py": _binding(local_test),
        },
        **subject.FLAGS,
    }
    (root / "dispatch-code-review-v1.json").write_text(json.dumps(review))
    calls = 0
    stdout = json.dumps(
        {
            "installed_files": 20,
            "archive_sha256": bundle["archive"]["sha256"],
            "manifest_sha256": bundle["manifest"]["sha256"],
            "tensor_files": 0,
        }
    ).encode()

    def remote(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            config = root / "protocol-gh200-v1.json"
            replacement = root / "replacement.json"
            replacement.write_bytes(b" " * config.stat().st_size)
            replacement.replace(config)
            return subprocess.CompletedProcess([], 0, stdout, b"remote\xff")
        return subprocess.CompletedProcess([], 0, b"", b"")

    monkeypatch.setattr(subject, "remote", remote)
    monkeypatch.setattr(
        subject.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess([], 0, b"", b""),
    )
    output = root / "upload-observation.json"
    with pytest.raises(ValueError, match="prerequisite changed"):
        subject.main(["upload", "--observation", str(output)])
    assert not output.exists()
    assert output.with_name(output.name + ".raw.stdout").read_bytes() == stdout
    assert output.with_name(output.name + ".raw.stderr").read_bytes() == b"remote\xff"


@pytest.mark.parametrize("timeout", [False, True])
def test_actual_embedded_child_wrapper_preserves_raw_and_timeout_partials(
    timeout: bool,
) -> None:
    subject = load()
    child = "import os,time;os.write(1,b'out\\xff');os.write(2,b'err\\xfe');" + (
        "time.sleep(2)" if timeout else "raise SystemExit(7)"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            subject.CHILD,
            "0.05" if timeout else "2",
            sys.executable,
            "-c",
            child,
        ],
        capture_output=True,
        text=False,
        timeout=3,
        check=False,
    )
    assert result.stdout == b"out\xff"
    assert result.stderr == b"err\xfe"
    assert result.returncode == (124 if timeout else 7)
