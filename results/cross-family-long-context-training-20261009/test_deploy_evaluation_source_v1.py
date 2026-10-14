from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

import deploy_evaluation_source_v1 as deploy


def payload_file(tmp_path: Path, files: dict[str, str] | None = None) -> tuple[Path, str]:
    content = {"example.py": "answer = 42\n"} if files is None else files.copy()
    manifest = {"version": deploy.NAMESPACE, "files": {
        name: hashlib.sha256(body.encode()).hexdigest() for name, body in content.items()}}
    content["source-manifest.json"] = json.dumps(manifest)
    payload = {"namespace": deploy.NAMESPACE, "root": deploy.ROOT, "files": content,
               "source_manifest_sha256": deploy.digest(content["source-manifest.json"].encode())}
    data = json.dumps(payload).encode()
    path = tmp_path / "payload.json"
    path.write_bytes(data)
    return path, deploy.digest(data)


def test_reviewed_text_payload_and_both_scripts_parse(tmp_path: Path) -> None:
    path, digest = payload_file(tmp_path)
    assert deploy.reviewed_payload(path, digest)["namespace"] == deploy.NAMESPACE
    ast.parse(Path(deploy.__file__).read_text())
    ast.parse(deploy.REMOTE_SCRIPT)


def test_payload_requires_external_review_digest(tmp_path: Path) -> None:
    path, _ = payload_file(tmp_path)
    with pytest.raises(ValueError, match="externally reviewed"):
        deploy.reviewed_payload(path, "0" * 64)


def test_preserves_exact_historical_numerical_method_text(tmp_path: Path) -> None:
    path, digest = payload_file(tmp_path, {"NUMERICAL-METHOD-v2.md": "# Historical public numerical method\n"})
    assert "NUMERICAL-METHOD-v2.md" in deploy.reviewed_payload(path, digest)["files"]


@pytest.mark.parametrize("name", ["../example.py", "/tmp/example.py", "private/cases.json", "weights.pt"])
def test_refuses_non_source_or_unsafe_names(tmp_path: Path, name: str) -> None:
    path, digest = payload_file(tmp_path, {name: "answer = 42\n"})
    with pytest.raises(ValueError, match="canonical public"):
        deploy.reviewed_payload(path, digest)


def test_refuses_symlink_payload(tmp_path: Path) -> None:
    path, digest = payload_file(tmp_path)
    link = tmp_path / "linked.json"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="regular reviewed"):
        deploy.reviewed_payload(link, digest)


def test_refuses_rehashed_payload_with_unhashed_source_change(tmp_path: Path) -> None:
    path, _ = payload_file(tmp_path)
    value = json.loads(path.read_bytes())
    value["files"]["example.py"] = "answer = 43\n"
    data = json.dumps(value).encode()
    path.write_bytes(data)
    with pytest.raises(ValueError, match="source file digest"):
        deploy.reviewed_payload(path, deploy.digest(data))


def test_remote_deployment_contains_no_gpu_launch_or_private_load() -> None:
    tree = ast.parse(deploy.REMOTE_SCRIPT)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    subprocess_calls = [node for node in calls if isinstance(node.func, ast.Attribute)
                       and isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess"]
    assert [node.func.attr for node in subprocess_calls if isinstance(node.func, ast.Attribute)] == ["run"]
    source = deploy.REMOTE_SCRIPT
    assert "'CUDA_VISIBLE_DEVICES':''" in source
    assert "source.mkdir(mode=0o700)" in source
    assert "path.open('xb')" in source
    assert "partial_source_preserved" in source
    assert "admit_complete_campaign(" not in source
    assert "torch.load(" not in source
    assert "from_pretrained(" not in source
