from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SUBJECT = HERE / "collect_training_once.py"


def load_subject() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "direct_map_collect_once_tested", SUBJECT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bind(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def write_prepare_fixture(
    module: ModuleType, root: Path, historical: Path, *, valid_review: bool
) -> Path:
    upload = root / "upload-v1"
    upload.mkdir(parents=True)
    historical.mkdir(parents=True)
    sentinel = root / "collector-executed"
    collector_raw = (
        "from pathlib import Path\n"
        f"Path({str(sentinel)!r}).write_text('executed')\n"
        "def validate_protocol(config, config_raw, installed, remote_root):\n"
        "    assert set(config) == {'data', 'training_source_manifest', "
        "'accepted_target_model_manifest'}\n"
        "def staged_metadata(config, *, staged_payloads):\n"
        "    assert tuple(staged_payloads) == ('data', 'training_source_manifest', "
        "'accepted_target_model_manifest')\n"
        "    return dict(staged_payloads)\n"
    ).encode()
    config = {
        "data": {"path": "/remote/data.json"},
        "training_source_manifest": {"path": "/remote/source.json"},
        "accepted_target_model_manifest": {"path": "/remote/model.json"},
    }
    config_raw = (json.dumps(config, sort_keys=True) + "\n").encode()
    (root / "collect_training.py").write_bytes(collector_raw)
    (upload / "collect_training.py").write_bytes(collector_raw)
    (root / "protocol-gh200-v1.json").write_bytes(config_raw)
    (upload / "protocol-gh200-v1.json").write_bytes(config_raw)
    for index in range(29):
        (upload / f"metadata-{index:02d}.json").write_bytes(
            (json.dumps({"index": index}) + "\n").encode()
        )
    for name, raw in {
        "data.json": b'{"data":true}\n',
        "source.json": b'{"source":true}\n',
        "model.json": b'{"model":true}\n',
    }.items():
        (historical / name).write_bytes(raw)
    remote_code = Path(module.REMOTE_ROOT) / "code-v1"
    manifest = {
        "schema": "qwen-granite-direct-map-quality-training-payload/v1",
        "contains_tensors": False,
        "remote_directory": str(remote_code),
        "files": {
            name: bind((upload / name).read_bytes(), remote_code / name)
            for name in sorted(path.name for path in upload.iterdir())
        },
        "historical_tensor_files_hashed": 0,
        "historical_tensor_files_copied": 0,
        **module.FLAGS,
    }
    (root / "upload-manifest-v1.json").write_text(
        json.dumps(manifest, sort_keys=True) + "\n"
    )
    collector_binding = bind(collector_raw, root / "collect_training.py")
    if not valid_review:
        collector_binding["sha256"] = "0" * 64
    review_files = {
        name: bind(b"synthetic-reviewed-source\n", root / name)
        for name in (
            "training_phase.py",
            "bounded_launcher.py",
            "collect_training.py",
            "dispatch_training.py",
            "train_one_arm.py",
            "direct_map_initialization.py",
        )
    }
    review_files["collect_training.py"] = collector_binding
    review = {
        "schema": "qwen-granite-direct-map-quality-training-code-review/v1",
        "verdict": "APPROVE_FIXED_ONE_ARM_DIRECT_MAP_TRAINING_CODE",
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        "files": review_files,
        **module.FLAGS,
    }
    (root / module.REVIEW_FILENAME).write_text(
        json.dumps(review, sort_keys=True) + "\n"
    )
    review_raw = (root / module.REVIEW_FILENAME).read_bytes()
    (upload / "training-code-review-v1.json").write_bytes(review_raw)
    manifest["files"]["training-code-review-v1.json"] = bind(
        review_raw, remote_code / "training-code-review-v1.json"
    )
    (root / "upload-manifest-v1.json").write_text(
        json.dumps(manifest, sort_keys=True) + "\n"
    )
    return sentinel


def test_detached_review_never_executes_collector_or_ssh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load_subject()
    root, historical = tmp_path / "training-v1", tmp_path / "historical"
    sentinel = write_prepare_fixture(module, root, historical, valid_review=True)
    review_path = root / module.REVIEW_FILENAME
    review = json.loads(review_path.read_text())
    review["files"]["bounded_launcher.py"]["sha256"] = "a" * 64
    review_path.write_text(json.dumps(review, sort_keys=True) + "\n")
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "HISTORICAL_UPLOAD", historical)
    calls = []
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **kw: calls.append(a))
    with pytest.raises(ValueError, match="detached training review"):
        module.prepare()
    assert not sentinel.exists()
    assert not calls


def test_prepare_rejects_unreviewed_collector_before_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load_subject()
    root = tmp_path / "training-v1"
    historical = tmp_path / "historical"
    sentinel = write_prepare_fixture(module, root, historical, valid_review=False)
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "HISTORICAL_UPLOAD", historical)

    with pytest.raises(ValueError, match="review binding changed"):
        module.prepare()

    assert not sentinel.exists()


def test_prepare_passes_exact_three_external_metadata_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load_subject()
    root = tmp_path / "training-v1"
    historical = tmp_path / "historical"
    sentinel = write_prepare_fixture(module, root, historical, valid_review=True)
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "HISTORICAL_UPLOAD", historical)

    _, _, _, external = module.prepare()

    assert sentinel.read_text() == "executed"
    assert tuple(external) == (
        "data",
        "training_source_manifest",
        "accepted_target_model_manifest",
    )
    assert external == {
        "data": b'{"data":true}\n',
        "training_source_manifest": b'{"source":true}\n',
        "accepted_target_model_manifest": b'{"model":true}\n',
    }


class FakeCollector:
    def __init__(self, *, recovery_expected: bool) -> None:
        self.recovery_expected = recovery_expected
        self.published: dict[str, bytes] = {}

    def publish_exclusive(self, path: Path, raw: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        self.published[path.name] = raw

    def collect_once(self, **kwargs: Any) -> dict[str, Any]:
        recovery = Path(kwargs["recovery"])
        if self.recovery_expected:
            assert recovery.read_bytes() == b'{"cached":true}\n'
        else:
            kwargs["fetch_remote"]()
        return {"files": {}, "new_endpoint_files_rehashed": 1}


def prepared(
    collector: FakeCollector,
) -> tuple[Any, bytes, dict[str, str], dict[str, bytes]]:
    return (
        collector,
        b'{"schema":"synthetic"}\n',
        {},
        {
            "data": b"{}\n",
            "training_source_manifest": b"{}\n",
            "accepted_target_model_manifest": b"{}\n",
        },
    )


def test_recovery_never_invokes_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load_subject()
    root = tmp_path / "training-v1"
    output = root / "collection-v1"
    output.mkdir(parents=True)
    (output / "response.json").write_bytes(b'{"cached":true}\n')
    collector = FakeCollector(recovery_expected=True)
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "prepare", lambda: prepared(collector))
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("recovery attempted network execution"),
    )
    monkeypatch.setattr(sys, "argv", [str(SUBJECT), "--recover-from-raw"])

    module.main()

    assert collector.published == {}


def test_nonzero_remote_preserves_exact_raw_streams_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load_subject()
    root = tmp_path / "training-v1"
    root.mkdir()
    collector = FakeCollector(recovery_expected=False)
    stdout = b"partial-stdout-\xff\n"
    stderr = b"remote-stderr-\xfe\n"
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "prepare", lambda: prepared(collector))
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0], returncode=23, stdout=stdout, stderr=stderr
        ),
    )
    monkeypatch.setattr(sys, "argv", [str(SUBJECT)])

    with pytest.raises(RuntimeError, match="remote collection exited 23"):
        module.main()

    output = root / "collection-v1"
    assert (output / "remote.stderr").read_bytes() == stderr
    assert (output / "failed-remote.stdout").read_bytes() == stdout
    failure = json.loads((output / "failure.json").read_bytes())
    assert failure == {
        "error": "remote collection exited 23; evidence preserved",
        "error_type": "RuntimeError",
        **module.FLAGS,
    }


def test_remote_timeout_preserves_partial_raw_streams_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load_subject()
    root = tmp_path / "training-v1"
    root.mkdir()
    collector = FakeCollector(recovery_expected=False)
    stdout = b"timeout-stdout-\xff\n"
    stderr = b"timeout-stderr-\xfe\n"
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "prepare", lambda: prepared(collector))

    def timeout(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.TimeoutExpired(
            cmd=args[0], timeout=kwargs["timeout"], output=stdout, stderr=stderr
        )

    monkeypatch.setattr(module.subprocess, "run", timeout)
    monkeypatch.setattr(sys, "argv", [str(SUBJECT)])

    with pytest.raises(subprocess.TimeoutExpired):
        module.main()

    output = root / "collection-v1"
    assert (output / "remote.stderr").read_bytes() == stderr
    assert (output / "failed-remote.stdout").read_bytes() == stdout
    failure = json.loads((output / "failure.json").read_bytes())
    assert failure["error_type"] == "TimeoutExpired"
    assert failure | module.FLAGS == failure
