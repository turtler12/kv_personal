from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import deploy_pending_training_v4 as deploy


def _fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deploy, "LOCAL", root)
    files = {"verify_training_capacity_v4.py": "CAPACITY_DONE_SHA256: str | None = None\n",
             "run_training_v8.py": "VALUE=8\n"}
    manifest = {"version": "training-template-v8", "files": {
        name: deploy.digest(body.encode()) for name, body in files.items()}}
    files["source-manifest.json"] = json.dumps(manifest, sort_keys=True) + "\n"
    template_sha = deploy.digest(files["source-manifest.json"].encode())
    (root / "training-template-v8-deployment.json").write_text(json.dumps({
        "namespace": "training-template-v8", "source_manifest_sha256": template_sha, "files": files}))
    monkeypatch.setattr(deploy, "TEMPLATE_SHA", template_sha)
    for name, field in (("pending_training_controller_v4.py", "CONTROLLER_SHA"),
                        ("test_pending_training_controller_v4.py", "TEST_SHA")):
        body = "# reviewed fixture source\n"
        (root / name).write_text(body)
        monkeypatch.setattr(deploy, field, deploy.digest(body.encode()))
    body = '{"schema":"pending-long-context-training-deployment/v4"}\n'
    (root / "pending-training-deployment-config-v4.json").write_text(body)
    monkeypatch.setattr(deploy, "CONFIG_SHA", deploy.digest(body.encode()))
    body = '{"user_message":"start it all"}\n'
    (root / "user-start-all-approval-v1.json").write_text(body)
    monkeypatch.setattr(deploy, "APPROVAL_SHA", deploy.digest(body.encode()))


def test_payload_binds_exact_new_namespaces_and_reviewed_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fixture(tmp_path, monkeypatch)
    payload = deploy.make_payload()
    assert payload["root"] == deploy.ROOT
    assert payload["template"]["namespace"] == "training-template-v8"
    manifest = json.loads(payload["controller_files"]["source-manifest.json"])
    assert manifest["version"] == "pending-training-controller-src-v4"
    assert set(manifest["files"]) == {"pending_training_controller_v4.py", "test_pending_training_controller_v4.py"}
    for name, digest in manifest["files"].items():
        assert deploy.digest(payload["controller_files"][name].encode()) == digest


@pytest.mark.parametrize("filename", ["pending_training_controller_v4.py", "test_pending_training_controller_v4.py",
    "pending-training-deployment-config-v4.json", "user-start-all-approval-v1.json"])
def test_changed_reviewed_payload_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str) -> None:
    _fixture(tmp_path, monkeypatch)
    (tmp_path / filename).write_text("changed")
    with pytest.raises(AssertionError):
        deploy.make_payload()


def test_template_body_cannot_change_under_unchanged_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fixture(tmp_path, monkeypatch)
    path = tmp_path / "training-template-v8-deployment.json"
    payload = json.loads(path.read_bytes())
    payload["files"]["run_training_v8.py"] += "EXTRA=1\n"
    path.write_text(json.dumps(payload))
    with pytest.raises(AssertionError):
        deploy.make_payload()


def test_unresolved_reviewed_pin_refuses_before_any_payload_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deploy, "LOCAL", tmp_path)
    monkeypatch.setattr(deploy, "CONTROLLER_SHA", None)
    with pytest.raises(ValueError, match="freeze actual"):
        deploy.make_payload()


def test_remote_and_preflight_scripts_compile_for_actual_python310() -> None:
    tree = ast.parse(deploy.REMOTE_SCRIPT, feature_version=(3, 10))
    preflight = next(ast.literal_eval(node.value) for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "preflight_code"
                                              for target in node.targets))
    ast.parse(preflight, feature_version=(3, 10))
    assert 'module.verify_failed_predecessor(r)' in deploy.REMOTE_SCRIPT
    assert '5d22874980e636fab8c9f78c1bbad218144972f6e7d41af088a0c3ed7108c21b' in deploy.REMOTE_SCRIPT


def test_rendered_template_preflight_keeps_worker_startup_order(tmp_path: Path) -> None:
    tree = ast.parse(deploy.REMOTE_SCRIPT)
    code = next(ast.literal_eval(node.value) for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "preflight_code"
                                              for target in node.targets))
    (tmp_path / "state.py").write_text("prepared=False\n")
    (tmp_path / "run_training_v8.py").write_text(
        "import state,sys\nfrom types import SimpleNamespace\n"
        "def verify_runtime_versions(): pass\n"
        "def verify_execution_policy(**kwargs): pass\n"
        "def verify_preparation(**kwargs):\n"
        "    assert 'run_public_capacity_v9' not in sys.modules\n"
        "    assert kwargs['preparer_path'].name == 'prepare_campaign_v4.py'\n"
        "    state.prepared=True\n"
        "torch=SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda:False))\n")
    (tmp_path / "verify_training_capacity_v4.py").write_text("CAPACITY_DONE_SHA256=None\n")
    (tmp_path / "run_public_capacity_v9.py").write_text(
        "import state\nassert state.prepared\ndef source_index(): return dict.fromkeys(range(38))\n")
    args = {name: str(tmp_path / name) for name in ("preparation", "audit", "public-manifest",
        "source-manifest", "selection", "selection-done", "selection-reservation", "selector-source")}
    args.update(preparer=str(tmp_path / "prepare_campaign_v4.py"), **{"expected-auditor-sha256": "a" * 64})
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"preparation_arguments": args}))
    before = hashlib.sha256(config.read_bytes()).hexdigest()
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(tmp_path)}
    result = subprocess.run([sys.executable, "-B", "-c", code, str(config)],
                            cwd=tmp_path, env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "worker-order-unresolved-template-admission-ok"
    assert hashlib.sha256(config.read_bytes()).hexdigest() == before
    assert not (tmp_path / "__pycache__").exists()
