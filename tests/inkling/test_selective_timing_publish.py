import io
import json
import tarfile

import pytest

from scripts import inkling_selective_timing_publish as p


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def completed(tmp_path):
    root, exported = tmp_path / "run", tmp_path / "export"
    for name, value in [
        ("status.json", dict(stage="terminal")),
        ("profiles/32768/outcome.json", dict(status="complete")),
        ("config.json", {}),
        ("quality-gate.json", dict(score_threshold_applied=False)),
        ("profiles/32768/measurements/sample.json", dict(arm="selective-transfer")),
    ]:
        write(root / name, value)
    (root / "quality-audit.log").write_text("verified")
    (root / "code.tar.gz").write_bytes(b"exact staged code")
    (root / "credentials").write_text("must remain excluded")
    assert p.export(root, exported)
    return root, exported


def test_export_requires_terminal_and_selects_no_tensor_or_secret_stores(tmp_path):
    assert not p.export(tmp_path, tmp_path / "out")
    root, out = completed(tmp_path)
    with tarfile.open(out / "evidence.tar") as archive:
        assert "credentials" not in archive.getnames()
        assert "source-code.tar.gz" in archive.getnames()
    assert p.export(root, out)
    write(root / "profiles/32768/outcome.json", dict(status="changed"))
    with pytest.raises(ValueError, match="outcome changed"):
        p.export(root, out)


def test_publish_checks_every_member_and_uploads_receipt_last(tmp_path, monkeypatch):
    _, cache = completed(tmp_path)
    monkeypatch.setattr(p.sp, "run", lambda *a, **kw: None)
    copied = []
    monkeypatch.setattr(p, "copy_readback", lambda source, remote: copied.append((source.name, remote)))
    config = dict(cache=str(cache), rsync_ssh="restricted-read-only", primary="primary", r2="r2:bucket/scoped")
    assert p.publish(config)
    assert [name for name, remote in copied] == ["evidence.tar", "complete.json", "verified.json"]
    assert json.loads((cache / "publication.json").read_text())["full_archive_and_member_readback_verified"]


def test_matching_outer_hash_cannot_hide_corrupted_member(tmp_path, monkeypatch):
    _, cache = completed(tmp_path)
    archive = cache / "evidence.tar"
    with tarfile.open(archive) as source:
        members = [(m, source.extractfile(m).read()) for m in source.getmembers()]
    with tarfile.open(archive, "w") as target:
        for member, data in members:
            target.addfile(member, io.BytesIO(b"X" * len(data)))
    manifest = json.loads((cache / "complete.json").read_text())
    manifest["archive_sha256"] = p.sha(archive)
    write(cache / "complete.json", manifest)
    monkeypatch.setattr(p.sp, "run", lambda *a, **kw: None)
    monkeypatch.setattr(p, "copy_readback", lambda *a: pytest.fail("must not publish corrupt data"))
    with pytest.raises(ValueError, match="member hash mismatch"):
        p.publish(dict(cache=str(cache), rsync_ssh="restricted", primary="host", r2="r2:bucket/scoped"))
