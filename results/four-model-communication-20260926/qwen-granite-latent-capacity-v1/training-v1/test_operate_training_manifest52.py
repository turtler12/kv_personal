from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "latent_capacity_manifest52_operator", ROOT / "operate_training_manifest52.py"
)
assert SPEC and SPEC.loader
operator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(operator)


def test_actual_frozen_bundle_requires_exact52_compatibility() -> None:
    operator.validate_frozen_bundle()
    original = operator.original_operator().transport()
    with pytest.raises(ValueError, match="invalid local upload manifest"):
        original._local_bundle("gh200")
    compatible = operator.transport()
    manifest, manifest_sha, archive_sha, config_sha = compatible._local_bundle("gh200")
    assert len(manifest["files"]) == 52
    assert manifest_sha == operator.BUNDLE_SHA256["upload-manifest-v1.json"]
    assert archive_sha == operator.BUNDLE_SHA256["code-config-data-v1.tar.gz"]
    assert config_sha == operator.BUNDLE_SHA256["protocol-gh200-v1.json"]


@pytest.mark.parametrize("count", [51, 53])
def test_derived_transport_rejects_non52_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    for name in operator.BUNDLE_SHA256:
        shutil.copyfile(ROOT / name, tmp_path / name)
    shutil.copytree(ROOT / "upload-v1", tmp_path / "upload-v1")
    manifest_path = tmp_path / "upload-manifest-v1.json"
    manifest = json.loads(manifest_path.read_text())
    files = manifest["files"]
    if count == 51:
        files.pop(next(name for name in files if name != "protocol-gh200-v1.json"))
    else:
        files["extra.py"] = {
            "path": str(operator.transport().REMOTE_CODE / "extra.py"),
            "bytes": 0,
            "sha256": hashlib.sha256(b"").hexdigest(),
        }
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    monkeypatch.setattr(operator, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="invalid local upload manifest"):
        operator.transport()._local_bundle("gh200")
    with pytest.raises(RuntimeError, match="upload-manifest-v1.json"):
        operator.validate_frozen_bundle()


def test_manifest_or_archive_change_fails_before_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in operator.BUNDLE_SHA256:
        shutil.copyfile(ROOT / name, tmp_path / name)
    monkeypatch.setattr(operator, "ROOT", tmp_path)
    for name in ("upload-manifest-v1.json", "code-config-data-v1.tar.gz"):
        path = tmp_path / name
        original = path.read_bytes()
        path.write_bytes(original + b"x")
        with pytest.raises(RuntimeError, match=name):
            operator.validate_frozen_bundle()
        path.write_bytes(original)


def test_upload_and_verify_scripts_keep_all_safety_with_exact52(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = operator.transport()
    calls: list[str] = []

    def remote_python(_worker, script, _arguments=None, **_kwargs):
        calls.append(script)
        if "archive transfer mismatch" in script:
            return SimpleNamespace(
                stdout=json.dumps(
                    {
                        "installed": True,
                        "files": 52,
                        "archive_sha256": operator.BUNDLE_SHA256[
                            "code-config-data-v1.tar.gz"
                        ],
                        "manifest_sha256": operator.BUNDLE_SHA256[
                            "upload-manifest-v1.json"
                        ],
                    }
                )
            )
        if "manifest file count mismatch" in script:
            return SimpleNamespace(
                stdout=json.dumps(
                    {
                        "verified": True,
                        "files": 52,
                        "manifest_sha256": operator.BUNDLE_SHA256[
                            "upload-manifest-v1.json"
                        ],
                    }
                )
            )
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(base, "_remote_python", remote_python)
    monkeypatch.setattr(
        base.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0),
    )
    base.upload("gh200")
    install = next(script for script in calls if "archive transfer mismatch" in script)
    verify = next(
        script for script in calls if "manifest file count mismatch" in script
    )
    assert operator.NEW_COUNT_GATE in install and operator.NEW_COUNT_GATE in verify
    assert "<= 40" not in install and "<= 40" not in verify
    for script in (install, verify):
        assert "unsafe" in script
        assert "sha256" in script
        assert "binding" in script
