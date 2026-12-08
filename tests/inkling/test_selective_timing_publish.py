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


def test_sweep_exports_completed_length_while_other_profiles_run(tmp_path):
    root, _ = completed(tmp_path)
    (root / "profiles/32768").rename(root / "profiles/1024")
    write(root / "status.json", dict(stage="running", length=4096))
    config = dict(root=str(root), export=str(tmp_path / "sweep"), lengths=[1024, 4096])
    assert not p.sweep(config, "export-sweep")
    manifest = json.loads((tmp_path / "sweep/1024/complete.json").read_text())
    assert manifest["profile_length"] == 1024 and manifest["format"] == "inkling-selective-sweep-export-v1"
    assert not (tmp_path / "sweep/4096/complete.json").exists()


def test_comparison_requires_exact_ids_and_keeps_standalone_scope(tmp_path):
    root, _ = completed(tmp_path)
    samples = root / "profiles/32768/measurements"
    for arm, delay in [("native-small", 20), ("selective-transfer", 10)]:
        write(
            samples / (arm + ".json"),
            dict(
                uid="case",
                arm=arm,
                nonce=arm,
                status="ok",
                client_ttft_ms=delay,
                original_input_ids_sha256="ids",
                deployment_sha256="same",
            ),
        )
    export = tmp_path / "new-export"
    assert p.export(root, export)
    reference = tmp_path / "native.jsonl"
    reference.write_text(json.dumps(dict(item_id="case", input_ids_sha256="ids", status="ok", ttft_ms=5)) + "\n")
    config = dict(standalone_reference=str(reference), standalone_sha256=p.sha(reference))
    report = p.comparison(export, config)
    assert report["paired"][0]["same_deployment_native_over_service"] == 2
    assert report["paired"][0]["historical_standalone_over_service"] == 0.5
    assert report["no_confirmation_release"] and "different deployment" in report["historical_comparison_scope"]
    config["standalone_sha256"] = "bad"
    with pytest.raises(ValueError, match="standalone reference changed"):
        p.comparison(export, config)
