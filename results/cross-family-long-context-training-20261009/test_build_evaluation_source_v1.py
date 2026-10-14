"""Tests for the explicit public-text evaluation source builder."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

import build_evaluation_source_v1 as builder


def test_real_payload_preserves_template_bytes_and_has_complete_explicit_inventory() -> None:
    template = builder.load_template()
    payload = builder.build_payload()
    assert payload["namespace"] == "evaluation-src-v1"
    assert payload["root"] == template["root"]
    assert set(builder.EVALUATOR_FILES) <= set(payload["files"])
    assert len(builder.EVALUATOR_FILES) == len(set(builder.EVALUATOR_FILES)) == 75
    assert len(payload["files"]) == 111
    for name, text in template["files"].items():
        if name != builder.MANIFEST_NAME:
            assert payload["files"][name] == text
    manifest_text = payload["files"][builder.MANIFEST_NAME]
    manifest = json.loads(manifest_text)
    assert manifest["version"] == builder.NAMESPACE
    assert manifest["files"] == {
        name: hashlib.sha256(text.encode()).hexdigest()
        for name, text in payload["files"].items() if name != builder.MANIFEST_NAME
    }
    assert payload["source_manifest_sha256"] == hashlib.sha256(manifest_text.encode()).hexdigest()
    assert all(isinstance(value, str) and "\x00" not in value for value in payload["files"].values())


def test_payload_is_reproducible_and_written_once_read_only(tmp_path: Path) -> None:
    first = builder.build_payload()
    second = builder.build_payload()
    assert builder.canonical_bytes(first) == builder.canonical_bytes(second)
    output = tmp_path / "evaluation-src-v1-deployment.json"
    digest = builder.write_payload(output, first)
    assert digest == builder.sha_bytes(builder.canonical_bytes(first))
    assert output.read_bytes() == builder.canonical_bytes(first)
    assert output.stat().st_mode & 0o777 == 0o400
    with pytest.raises(builder.BuildError, match="new payload"):
        builder.write_payload(output, first)


def test_extracted_real_payload_imports_with_cuda_hidden_and_no_bytecode() -> None:
    result = builder.import_preflight(builder.build_payload())
    assert result.returncode == 0 and result.stdout == "" and result.stderr == ""


def _small_template(tmp_path: Path, files: dict[str, str]) -> Path:
    manifest = {"files": {name: builder.sha_bytes(text.encode()) for name, text in files.items()},
                "version": "training-template-v7"}
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    template = {"files": {**files, builder.MANIFEST_NAME: manifest_text},
                "namespace": "training-template-v7", "root": "/tmp/campaign",
                "source_manifest_sha256": builder.sha_bytes(manifest_text.encode())}
    path = tmp_path / "template.json"
    path.write_text(json.dumps(template))
    return path


def test_template_tampering_is_rejected_even_when_outer_json_is_valid(tmp_path: Path) -> None:
    original = json.loads(builder.TEMPLATE_PATH.read_text())
    tampered = copy.deepcopy(original)
    name = next(name for name in tampered["files"] if name != builder.MANIFEST_NAME)
    tampered["files"][name] += "\nchanged"
    path = tmp_path / "template.json"
    path.write_text(json.dumps(tampered))
    with pytest.raises(builder.BuildError, match="byte inventory"):
        builder.load_template(path)


def test_duplicate_json_file_path_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "template.json"
    path.write_text('{"files":{"same.py":"one","same.py":"two"},"namespace":"training-template-v7",'
                    '"root":"/tmp/root","source_manifest_sha256":"' + "a" * 64 + '"}')
    with pytest.raises(builder.BuildError, match="duplicate JSON path/key.*same.py"):
        builder.load_template(path)


def test_conflicting_duplicate_path_is_rejected(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(builder, "TEMPLATE_MANIFEST_SHA256", "unused")
    monkeypatch.setattr(builder, "EVALUATOR_FILES", ("same.py",))
    local = tmp_path / "local"
    local.mkdir()
    (local / "same.py").write_text("VALUE = 2\n")
    template = _small_template(tmp_path, {"same.py": "VALUE = 1\n"})
    monkeypatch.setattr(builder, "load_template", lambda _path: {
        "files": {"same.py": "VALUE = 1\n", builder.MANIFEST_NAME: "ignored"},
        "namespace": "training-template-v7", "root": "/tmp/campaign"})
    with pytest.raises(builder.BuildError, match="conflicting duplicate"):
        builder.build_payload(template_path=template, local_directory=local)


@pytest.mark.parametrize("bad", ["../escape.py", "/absolute.py", "a/../b.py", "./local.py"])
def test_path_traversal_and_noncanonical_paths_are_rejected(monkeypatch, tmp_path: Path, bad: str) -> None:
    monkeypatch.setattr(builder, "EVALUATOR_FILES", (bad,))
    monkeypatch.setattr(builder, "load_template", lambda _path: {
        "files": {builder.MANIFEST_NAME: "ignored"}, "namespace": "training-template-v7",
        "root": "/tmp/campaign"})
    with pytest.raises(builder.BuildError, match="non-canonical"):
        builder.build_payload(template_path=tmp_path / "unused", local_directory=tmp_path)


def test_symlinked_reviewed_source_is_rejected(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "target.py"
    target.write_text("VALUE = 1\n")
    (tmp_path / "linked.py").symlink_to(target)
    monkeypatch.setattr(builder, "EVALUATOR_FILES", ("linked.py",))
    monkeypatch.setattr(builder, "load_template", lambda _path: {
        "files": {builder.MANIFEST_NAME: "ignored"}, "namespace": "training-template-v7",
        "root": "/tmp/campaign"})
    with pytest.raises(builder.BuildError, match="non-symlink"):
        builder.build_payload(template_path=tmp_path / "unused", local_directory=tmp_path)


def test_unlisted_new_local_import_fails_closed(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "entry.py").write_text("import omitted\n")
    (tmp_path / "omitted.py").write_text("VALUE = 1\n")
    monkeypatch.setattr(builder, "EVALUATOR_FILES", ("entry.py",))
    monkeypatch.setattr(builder, "load_template", lambda _path: {
        "files": {builder.MANIFEST_NAME: "ignored"}, "namespace": "training-template-v7",
        "root": "/tmp/campaign"})
    with pytest.raises(builder.BuildError, match="closure is incomplete"):
        builder.build_payload(template_path=tmp_path / "unused", local_directory=tmp_path)


def test_extract_rejects_nontext_and_traversal_before_writing_file(tmp_path: Path) -> None:
    with pytest.raises(builder.BuildError, match="non-canonical"):
        builder.extract_payload({"files": {"../escape.py": "x"}}, tmp_path / "one")
    with pytest.raises(builder.BuildError, match="non-text"):
        builder.extract_payload({"files": {"safe.py": b"x"}}, tmp_path / "two")
    assert not (tmp_path / "escape.py").exists()
