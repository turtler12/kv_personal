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
DRIVER = HERE / "operate_evaluation.py"
FREEZER = HERE / "freeze_evaluation_payload.py"


def load() -> Any:
    spec = importlib.util.spec_from_file_location("evaluation_operator_test", DRIVER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_freezer() -> Any:
    spec = importlib.util.spec_from_file_location(
        "evaluation_freezer_contract", FREEZER
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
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


def test_collector_transport_uses_only_reviewed_gh200_remote(monkeypatch) -> None:
    subject = load()
    seen = []
    monkeypatch.setattr(
        subject,
        "remote",
        lambda script, *args, timeout: seen.append((script, args, timeout))
        or subprocess.CompletedProcess([], 0, b"ok", b""),
    )
    result = subject.transport()._remote_python("gh200", "print(1)", ["a"], 77)
    assert result.stdout == "ok"
    assert seen == [("print(1)", ("a",), 77)]
    with pytest.raises(ValueError, match="GH200"):
        subject.transport()._remote_python("other", "print(1)", [], 1)


def _binding(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def fixture(subject, root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    root.mkdir(parents=True, exist_ok=True)
    projection = root.parent / "resource-projection-final-v1.json"
    projection.write_bytes((HERE.parent / projection.name).read_bytes())
    review = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-resource-projection-review/v1",
        "verdict": "APPROVE_FIXED_FRESH_DEV_EVALUATION_RESOURCE_PROJECTION",
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        "projection": _binding(projection),
        **subject.FLAGS,
    }
    (root.parent / "resource-projection-final-independent-review-v1.json").write_text(
        json.dumps(review)
    )
    upload = root / "upload-v1"
    upload.mkdir()
    acceptance = {
        "schema": "qwen-granite-fresh-map-initialization-paired-training-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING",
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        **subject.FLAGS,
    }
    acceptance_raw = (json.dumps(acceptance, sort_keys=True) + "\n").encode()
    (upload / "training-acceptance.json").write_bytes(acceptance_raw)
    config = {
        "cuda": {
            "minimum_free_bytes": 50 << 30,
            "minimum_host_available_bytes": 64 << 30,
            "disk_reserve_bytes": 30 << 30,
            "gpu_uuid": "GPU-fixed",
        },
        "tensor_budget": {"native_reference_cpu_bytes_maximum": 1 << 30},
        "lock": {"path": "/lock", "device": 1, "inode": 2},
        "training_acceptance": {
            "path": subject.REMOTE + "/code-v1/training-acceptance.json",
            "bytes": len(acceptance_raw),
            "sha256": hashlib.sha256(acceptance_raw).hexdigest(),
        },
    }
    (root / "protocol-gh200-v1.json").write_text(json.dumps(config))
    (root / "code-config-data-v1.tar.gz").write_bytes(b"archive")
    names = set(subject.PAYLOAD_NAMES)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": subject.REMOTE + "/code-v1",
        "contains_tensors": False,
        **subject.FLAGS,
        "files": {
            name: {
                "path": subject.REMOTE + "/code-v1/" + name,
                "bytes": 1,
                "sha256": "a" * 64,
            }
            for name in names
        },
    }
    reviewed_names = {
        "evaluate_phase.py",
        "launch_evaluation.py",
        "collect_evaluation.py",
        "comparator.py",
        "operate_evaluation.py",
    }
    for name in reviewed_names:
        path = root / (
            {
                "comparator.py": "compare_fresh_map.py",
                "launch_evaluation.py": "bounded_launcher.py",
            }.get(name, name)
        )
        if name == "operate_evaluation.py":
            path.write_bytes(DRIVER.read_bytes())
        else:
            path.write_text(name + "\n")
    payload_review = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-code-review/v1",
        "verdict": "APPROVE_FIXED_PAIRED_FRESH_MAP_EVALUATION_CODE",
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        "files": {
            name: _binding(
                root
                / (
                    {
                        "comparator.py": "compare_fresh_map.py",
                        "launch_evaluation.py": "bounded_launcher.py",
                    }.get(name, name)
                )
            )
            for name in reviewed_names
        },
        **subject.FLAGS,
    }
    (upload / "evaluation-code-review-v1.json").write_text(
        json.dumps(payload_review, sort_keys=True) + "\n"
    )
    (root / "upload-manifest-v1.json").write_text(json.dumps(manifest))
    bundle = {
        "config": _binding(root / "protocol-gh200-v1.json"),
        "manifest": _binding(root / "upload-manifest-v1.json"),
        "archive": _binding(root / "code-config-data-v1.tar.gz"),
        "files": 24,
        "new_tensor_files": 0,
        "new_tensor_bytes": 0,
        **subject.FLAGS,
    }
    (root / "bundle-receipt-v1.json").write_text(json.dumps(bundle))
    return config, bundle


def test_actual_freezer_contract_matches_exact_24_member_stage(tmp_path: Path) -> None:
    subject, freezer = load(), load_freezer()
    root = tmp_path / "evaluation-v1"
    fixture(subject, root)
    manifest_raw = (root / "upload-manifest-v1.json").read_bytes()
    manifest = json.loads(manifest_raw)
    bundle_raw = (root / "bundle-receipt-v1.json").read_bytes()
    bundle = json.loads(bundle_raw)
    snapshots = subject.Snapshots()

    assert freezer.REVIEW_NAMES == {
        "evaluate_phase.py",
        "launch_evaluation.py",
        "collect_evaluation.py",
        "comparator.py",
        "operate_evaluation.py",
    }
    assert len(manifest["files"]) == 24
    assert set(manifest["files"]) == subject.PAYLOAD_NAMES
    assert "evaluation-code-review-v1.json" in manifest["files"]
    assert "code-review-v1.json" not in manifest["files"]
    subject._validate_bundle(
        bundle,
        snapshots.get(root / "protocol-gh200-v1.json")[1],
        snapshots.get(root / "upload-manifest-v1.json")[1],
        snapshots.get(root / "code-config-data-v1.tar.gz")[1],
        manifest,
    )
    review_raw = snapshots.get(root / "upload-v1/evaluation-code-review-v1.json")[0]
    previous_root = subject.ROOT
    try:
        subject.ROOT = root
        subject._validate_payload_review(json.loads(review_raw), snapshots)
    finally:
        subject.ROOT = previous_root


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
        "schema": f"qwen-granite-fresh-map-initialization-fresh-dev-evaluation-{stage}-observation/v1",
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
        "capacity_ram",
        "capacity_ram_just_below",
        "readiness_projection",
        "readiness_binding",
        "readiness_acceptance",
        "acceptance_verdict",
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
        "operate_evaluation.py",
        "test_operate_evaluation.py",
        "dispatch-code-review-v1.json",
    ):
        (root / name).write_text(name)
    bindings = {
        **subject.require_projection(subject.Snapshots()),
        "config": _binding(root / "protocol-gh200-v1.json"),
        "bundle": _binding(root / "bundle-receipt-v1.json"),
        "operator": _binding(root / "operate_evaluation.py"),
        "dispatch_review": _binding(root / "dispatch-code-review-v1.json"),
    }
    upload = {
        "installed_files": 23 if mutation == "upload_count" else 24,
        "archive_sha256": bundle["archive"]["sha256"],
        "manifest_sha256": bundle["manifest"]["sha256"],
        "tensor_files": 0,
    }
    cpu = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-cpu-validation/v1",
        "config_sha256": bindings["config"]["sha256"],
        "cpu_validation_passed": True,
        "evaluation_cases_verified": 64,
        "source_files_statted": 64,
        "checkpoint_files_statted": 2,
        "tensor_values_loaded": 0,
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
        "host_available_bytes": 64 << 30 if mutation == "capacity_ram" else 70 << 30,
        "disk_free_bytes": 1 if mutation == "capacity_disk" else 50 << 30,
        "gpu_owners": "",
        "lock_free": True,
        "lock": config["lock"],
        "attempt_absent": True,
    }
    if mutation == "capacity_ram_just_below":
        capacity["host_available_bytes"] = subject.HOST_ADMISSION_BYTES - 1
    values = {
        "upload": receipt(subject, root, "upload", upload, bindings, 1000),
        "validate": receipt(subject, root, "validate", cpu, bindings, 1000),
        "capacity": receipt(subject, root, "capacity", capacity, bindings, 1000),
    }
    for name, value in values.items():
        (root / f"root-{name}-v1.json").write_text(json.dumps(value))
    if mutation == "acceptance_verdict":
        acceptance_path = root / "upload-v1/training-acceptance.json"
        acceptance = json.loads(acceptance_path.read_text())
        acceptance["verdict"] = "REJECT"
        acceptance_path.write_text(json.dumps(acceptance, sort_keys=True) + "\n")
    snapshots = subject.Snapshots()
    readiness = {
        **{
            key: bindings[key]
            for key in ("resource_projection", "resource_projection_review")
        },
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-root-readiness/v1",
        "verdict": "APPROVE_FRESH_MAP_EVALUATION_GPU_DISPATCH",
        "approved": True,
        "config": bindings["config"],
        "bundle": bindings["bundle"],
        "operator": bindings["operator"],
        "dispatch_review": bindings["dispatch_review"],
        "training_acceptance": _binding(root / "upload-v1/training-acceptance.json"),
        "stages": {name: _binding(root / f"root-{name}-v1.json") for name in values},
        **subject.FLAGS,
    }
    if mutation == "readiness_binding":
        readiness["stages"]["capacity"]["sha256"] = "f" * 64
    if mutation == "readiness_projection":
        readiness["resource_projection"] = dict(
            readiness["resource_projection"], sha256="f" * 64
        )
    if mutation == "readiness_acceptance":
        readiness["training_acceptance"]["sha256"] = "f" * 64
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
        tmp_path / "operate_evaluation.py",
        tmp_path / "test_operate_evaluation.py",
    )
    operator.write_text("operator")
    tests.write_text("tests")
    review = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-operator-code-review/v1",
        "verdict": "APPROVE_BOUND_FRESH_MAP_EVALUATION_OPERATOR",
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        "files": {
            "operate_evaluation.py": _binding(operator),
            "test_operate_evaluation.py": _binding(tests),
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


@pytest.mark.parametrize(
    "mutation",
    [
        None,
        "missing_review",
        "wrong_review",
        "rebound_projection",
        "replaced_after_review",
    ],
)
def test_projection_approval_and_identity_gate(
    tmp_path: Path, monkeypatch, mutation
) -> None:
    subject = load()
    root = tmp_path / "evaluation"
    fixture(subject, root)
    monkeypatch.setattr(subject, "ROOT", root)
    projection = root.parent / "resource-projection-final-v1.json"
    review = root.parent / "resource-projection-final-independent-review-v1.json"
    if mutation == "missing_review":
        review.unlink()
    elif mutation == "wrong_review":
        value = json.loads(review.read_bytes())
        value["approved"] = False
        review.write_text(json.dumps(value))
    elif mutation == "rebound_projection":
        projection.write_bytes(projection.read_bytes() + b" ")
        value = json.loads(review.read_bytes())
        value["projection"] = _binding(projection)
        review.write_text(json.dumps(value))
    snapshots = subject.Snapshots()
    if mutation in {"missing_review", "wrong_review", "rebound_projection"}:
        with pytest.raises((ValueError, FileNotFoundError)):
            subject.require_projection(snapshots)
        return
    bindings = subject.require_projection(snapshots)
    assert bindings["resource_projection"]["sha256"] == subject.PROJECTION_SHA256
    assert subject.HOST_ADMISSION_BYTES == (64 << 30) + (1 << 30) + 376938066 + 32768
    if mutation == "replaced_after_review":
        alternate = root.parent / "replacement.json"
        alternate.write_bytes(projection.read_bytes())
        alternate.replace(projection)
        with pytest.raises(ValueError, match="changed"):
            subject._act(snapshots, lambda: pytest.fail("external action must not run"))
    else:
        snapshots.revalidate()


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
    local_test = root / "test_operate_evaluation.py"
    local_test.write_text("reviewed operator test\n")
    review = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-operator-code-review/v1",
        "verdict": "APPROVE_BOUND_FRESH_MAP_EVALUATION_OPERATOR",
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        "files": {
            "operate_evaluation.py": _binding(DRIVER),
            "test_operate_evaluation.py": _binding(local_test),
        },
        **subject.FLAGS,
    }
    (root / "dispatch-code-review-v1.json").write_text(json.dumps(review))
    calls = 0
    stdout = json.dumps(
        {
            "installed_files": 24,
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
