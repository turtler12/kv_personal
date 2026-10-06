from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys
from types import ModuleType
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SUBJECT = HERE / "collect_training_once_v3.py"


def load_subject() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "collect_training_once_v3_tested", SUBJECT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_compatibility_collector() -> ModuleType:
    path = HERE / "collect_training_v2.py"
    spec = importlib.util.spec_from_file_location(
        "compatibility_collector_tested", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def wrapper_review(module: ModuleType, *, valid: bool = True) -> bytes:
    wrapper_raw = SUBJECT.read_bytes()
    test_raw = Path(__file__).read_bytes()
    wrapper_binding = binding(wrapper_raw, SUBJECT)
    if not valid:
        wrapper_binding["sha256"] = "0" * 64
    failure = HERE / "collection-failure-v1.json"
    compatibility = HERE / "collector-compatibility-code-review-v2.json"
    value = {
        "schema": "qwen-granite-direct-map-quality-training-collector-wrapper-review/v3",
        "verdict": "APPROVE_ADDITIVE_COMPATIBILITY_COLLECTION_WRAPPER_V3",
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        "failure_gate": binding(failure.read_bytes(), failure),
        "compatibility_review": binding(compatibility.read_bytes(), compatibility),
        "files": {
            "collect_training_once_v3.py": wrapper_binding,
            "test_collect_training_once_v3.py": binding(test_raw, Path(__file__)),
        },
        **module.FLAGS,
    }
    return (json.dumps(value, sort_keys=True) + "\n").encode()


def test_actual_prepare_replays_frozen32_and_aliases_only_original_self(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_subject()
    original_read = module.read
    review_path = HERE / "collector-wrapper-code-review-v3.json"
    monkeypatch.setattr(
        module,
        "read",
        lambda path: wrapper_review(module)
        if path == review_path
        else original_read(path),
    )

    collector, config_raw, installed, external, collector_raw, review, snapshots = (
        module.prepare()
    )

    assert len(installed) == 32
    assert (
        installed["collect_training.py"]
        == hashlib.sha256((HERE / "collect_training.py").read_bytes()).hexdigest()
    )
    assert collector_raw == (HERE / "collect_training_v2.py").read_bytes()
    assert review == binding(
        (HERE / "collector-compatibility-code-review-v2.json").read_bytes(),
        HERE / "collector-compatibility-code-review-v2.json",
    )
    assert tuple(external) == (
        "data",
        "training_source_manifest",
        "accepted_target_model_manifest",
    )
    assert (
        hashlib.sha256(config_raw).hexdigest()
        == json.loads((HERE / "collection-v1/collector.claim").read_bytes())[
            "config_sha256"
        ]
    )
    assert Path(module.REMOTE_ROOT) / "code-v1/collect_training.py" != Path(
        collector.__file__
    )
    assert len(snapshots) == 8


def test_detached_wrapper_review_never_executes_original_or_compatibility_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_subject()
    original_read = module.read
    review_path = HERE / "collector-wrapper-code-review-v3.json"
    monkeypatch.setattr(
        module,
        "read",
        lambda path: wrapper_review(module, valid=False)
        if path == review_path
        else original_read(path),
    )
    monkeypatch.setattr(
        module,
        "_load_module",
        lambda *_args, **_kwargs: pytest.fail("detached review executed code"),
    )
    with pytest.raises(ValueError, match="wrapper review"):
        module.prepare()


def test_remote_prefix_requires_exact_original_failed_remote_claim(
    tmp_path: Path,
) -> None:
    module = load_subject()
    root = tmp_path / "remote"
    code = root / "code-v1"
    code.mkdir(parents=True)
    installed = {}
    for index in range(32):
        name = f"member-{index:02d}.json"
        raw = (json.dumps({"index": index}) + "\n").encode()
        (code / name).write_bytes(raw)
        installed[name] = hashlib.sha256(raw).hexdigest()
    claim = root / "collector-once.claim"
    claim.write_bytes(b"direct-map-training-collector-v1\n")
    sentinel = root / "compatibility-source-executed"
    collector_raw = (
        "from pathlib import Path\n"
        "def remote_collect(root, installed, *, collector_raw, repair_review):\n"
        f"    Path({str(sentinel)!r}).write_text('executed')\n"
        "    return {'installed': len(installed)}\n"
    ).encode()
    compatibility = load_compatibility_collector()
    command = module.REMOTE_PREFIX + compatibility.REMOTE
    arguments = [
        str(root),
        json.dumps(installed, sort_keys=True),
        base64.b64encode(collector_raw).decode(),
        "{}",
        hashlib.sha256(collector_raw).hexdigest(),
    ]
    passed = subprocess.run(
        [sys.executable, "-c", command, *arguments],
        capture_output=True,
        text=True,
        check=False,
    )
    assert passed.returncode == 0
    assert json.loads(passed.stdout) == {"installed": 32}
    assert sentinel.read_text() == "executed"
    sentinel.unlink()
    claim.write_bytes(b"changed-remote-claim\n")
    rejected = subprocess.run(
        [sys.executable, "-c", command, *arguments],
        capture_output=True,
        text=True,
        check=False,
    )
    assert rejected.returncode != 0
    assert "original remote collector claim changed" in rejected.stderr
    assert not sentinel.exists()
    claim.write_bytes(b"direct-map-training-collector-v1\n")
    (code / "member-00.json").write_bytes(b'{"changed":true}\n')
    installed_rejected = subprocess.run(
        [sys.executable, "-c", command, *arguments],
        capture_output=True,
        text=True,
        check=False,
    )
    assert installed_rejected.returncode != 0
    assert "installed member digest changed" in installed_rejected.stderr
    assert not sentinel.exists()
    original = (json.dumps({"index": 0}) + "\n").encode()
    (code / "member-00.json").write_bytes(original)
    bad_collector_arguments = [*arguments[:-1], "0" * 64]
    collector_rejected = subprocess.run(
        [sys.executable, "-c", command, *bad_collector_arguments],
        capture_output=True,
        text=True,
        check=False,
    )
    assert collector_rejected.returncode != 0
    assert "reviewed compatibility collector changed" in collector_rejected.stderr
    assert not sentinel.exists()


class FakeCollector:
    REMOTE = "print('synthetic remote')"

    def __init__(self, *, recovery: bool) -> None:
        self.recovery = recovery
        self.published: dict[Path, bytes] = {}
        self.kwargs: dict[str, Any] | None = None

    def publish_exclusive(self, path: Path, raw: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        self.published[path] = raw

    def verify_published_tree(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def collect_once(self, **kwargs: Any) -> dict[str, Any]:
        self.kwargs = kwargs
        if self.recovery:
            assert Path(kwargs["recovery"]).read_bytes() == b"cached-response\n"
        else:
            assert kwargs["fetch_remote"]() == b"fresh-response\n"
        # Exercise the wrapper-installed final lineage hook.
        self.verify_published_tree(Path("unused"), {}, (1, 2))
        return {"files": {"result.json": {}}, "new_endpoint_files_rehashed": 1}


def prepared(
    module: ModuleType, collector: FakeCollector, root: Path
) -> tuple[
    Any,
    bytes,
    dict[str, str],
    dict[str, bytes],
    bytes,
    dict[str, Any],
    dict[Path, dict[str, Any]],
]:
    observed = root / "reviewed-input.json"
    observed.write_bytes(b"reviewed\n")
    collector_raw = b"reviewed additive collector\n"
    return (
        collector,
        b'{"schema":"config"}\n',
        {"protocol-gh200-v1.json": "a" * 64},
        {
            "data": b"{}\n",
            "training_source_manifest": b"{}\n",
            "accepted_target_model_manifest": b"{}\n",
        },
        collector_raw,
        {"path": "/review", "bytes": 1, "sha256": "b" * 64},
        {observed: binding(observed.read_bytes(), observed)},
    )


def test_recovery_is_zero_network_and_targets_canonical_absent_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load_subject()
    root = tmp_path / "training-v1"
    operation = root / "collection-compatible-v2"
    operation.mkdir(parents=True)
    (operation / "response.json").write_bytes(b"cached-response\n")
    collector = FakeCollector(recovery=True)
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "prepare", lambda: prepared(module, collector, root))
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("recovery attempted network"),
    )
    monkeypatch.setattr(sys, "argv", [str(SUBJECT), "--recover-from-raw"])

    module.main()

    assert collector.kwargs is not None
    assert collector.kwargs["claim"] == operation / "collector.claim"
    assert collector.kwargs["recovery"] == operation / "response.json"
    assert collector.kwargs["destination"] == root / "collection-v1/metadata"
    assert (
        collector.kwargs["physical_closure"]
        == root / "collection-v1/physical-closure.json"
    )


def test_fresh_fetch_executes_reviewed_additive_bytes_and_preserves_raw_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load_subject()
    root = tmp_path / "training-v1"
    root.mkdir()
    collector = FakeCollector(recovery=False)
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "prepare", lambda: prepared(module, collector, root))
    seen: list[list[str]] = []

    def run(args: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        seen.append(args)
        return subprocess.CompletedProcess(
            args, 0, b"fresh-response\n", b"remote-log\n"
        )

    monkeypatch.setattr(module.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", [str(SUBJECT)])

    module.main()

    assert collector.kwargs is not None and len(seen) == 1
    remote = shlex.split(seen[0][-1])
    assert remote[:3] == [module.PYTHON, "-c", module.REMOTE_PREFIX + collector.REMOTE]
    assert remote[3] == module.REMOTE_ROOT
    assert remote[5] == "cmV2aWV3ZWQgYWRkaXRpdmUgY29sbGVjdG9yCg=="
    assert json.loads(remote[6]) == {
        "path": "/review",
        "bytes": 1,
        "sha256": "b" * 64,
    }
    assert remote[7] == hashlib.sha256(b"reviewed additive collector\n").hexdigest()
    operation = root / "collection-compatible-v2"
    assert (operation / "remote.stderr").read_bytes() == b"remote-log\n"
