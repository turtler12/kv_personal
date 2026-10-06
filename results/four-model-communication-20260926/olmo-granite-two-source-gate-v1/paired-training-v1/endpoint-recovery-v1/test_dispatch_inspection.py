import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest


ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "endpoint_dispatch_tested", ROOT / "dispatch_inspection.py"
)
assert spec is not None and spec.loader is not None
dispatch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dispatch)


def test_frozen_prerequisites_prepare_from_actual_metadata_without_transport(
    monkeypatch,
):
    monkeypatch.setattr(
        dispatch.subprocess, "run", lambda *a, **k: pytest.fail("unexpected transport")
    )
    value = dispatch.prepare()
    assert len(value["files"]) == 8
    assert value["request"]["original_phase_returncode"] == 1
    assert len(value["request"]["endpoint_stats"]) == 2
    assert value["request"]["flags"] == dispatch.FLAGS
    dispatch.unchanged(value["snapshots"])
    with tarfile.open(fileobj=io.BytesIO(value["archive"]), mode="r:gz") as archive:
        assert len(archive.getmembers()) == 8
        for member in archive.getmembers():
            stream = archive.extractfile(member)
            assert stream is not None
            raw = stream.read()
            assert (
                dispatch.binding(value["files"][member.name]["path"], raw)
                == value["files"][member.name]
            )


def test_same_size_atomic_replacement_stops_before_transport_or_dispatch_record(
    tmp_path, monkeypatch
):
    path = tmp_path / "review.json"
    path.write_bytes(b"original")
    value = dispatch.snapshot(path)
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"modified")
    replacement.replace(path)
    monkeypatch.setattr(
        dispatch.subprocess,
        "run",
        lambda *a, **k: pytest.fail("transport after replacement"),
    )
    with pytest.raises(ValueError, match="replaced before dispatch"):
        dispatch.dispatch({"snapshots": [value]}, tmp_path)
    assert not (tmp_path / "inspection-dispatch-v1.json").exists()
    assert value["raw"] == b"original"


def test_symlink_is_rejected(tmp_path):
    path = tmp_path / "real"
    path.write_bytes(b"x")
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(OSError):
        dispatch.snapshot(link)


@pytest.mark.parametrize(
    "mutation", ["digest", "extra", "traversal", "duplicate", "symlink"]
)
def test_remote_install_rejects_bad_archive_before_code_creation(tmp_path, mutation):
    files = {f"item{i}.json": b"{}" for i in range(8)}
    bindings = {
        name: dispatch.binding(tmp_path / "code-v1" / name, raw)
        for name, raw in files.items()
    }
    if mutation == "digest":
        files["item0.json"] = b"[]"
    elif mutation == "extra":
        files["extra.json"] = b"{}"
    elif mutation == "traversal":
        del files["item0.json"]
        files["../item0.json"] = b"{}"
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as archive:
        for name, raw in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            if mutation == "symlink" and name == "item0.json":
                member.type = tarfile.SYMTYPE
                member.linkname = "/etc/passwd"
                member.size = 0
            archive.addfile(member, io.BytesIO(raw))
        if mutation == "duplicate":
            member = tarfile.TarInfo("item0.json")
            member.size = 2
            archive.addfile(member, io.BytesIO(b"{}"))
    raw = out.getvalue()
    path = tmp_path / "code-payload-v1.tar.gz"
    path.write_bytes(raw)
    manifest = {"archive": dispatch.binding(path, raw), "files": bindings}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            dispatch.REMOTE_INSTALL,
            json.dumps(manifest),
            str(tmp_path),
        ],
        capture_output=True,
    )
    assert result.returncode != 0
    assert not (tmp_path / "code-v1").exists()


def test_failed_inspection_preserves_raw_before_parse_and_cannot_dispatch_again(
    tmp_path, monkeypatch
):
    prepared = {
        "snapshots": [],
        "request": {},
        "archive": b"archive",
        "archive_binding": {},
        "files": {},
    }
    outputs = iter(
        [
            subprocess.CompletedProcess([], 0, b"", b""),
            subprocess.CompletedProcess([], 0, b"installed", b""),
            subprocess.CompletedProcess([], 1, b"partial raw", b"error detail"),
        ]
    )
    monkeypatch.setattr(dispatch, "remote", lambda *a, **k: next(outputs))
    monkeypatch.setattr(
        dispatch.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess([], 0, b"", b""),
    )
    with pytest.raises(ValueError, match="inspection failed"):
        dispatch.dispatch(prepared, tmp_path)
    assert (
        tmp_path / "inspection-inspection-stdout-v1.bin"
    ).read_bytes() == b"partial raw"
    assert (
        tmp_path / "inspection-inspection-stderr-v1.bin"
    ).read_bytes() == b"error detail"
    with pytest.raises(FileExistsError):
        dispatch.dispatch(prepared, tmp_path)


def test_timeout_preserves_non_utf8_raw_and_blocks_retry(tmp_path, monkeypatch):
    prepared = {
        "snapshots": [],
        "request": {},
        "archive": b"archive",
        "archive_binding": {},
        "files": {},
    }
    calls = []

    def remote(*args):
        calls.append(args)
        if len(calls) == 3:
            raise subprocess.TimeoutExpired(
                "inspection", 660, output=b"partial\xff", stderr=b"error\xfe"
            )
        return subprocess.CompletedProcess([], 0, b"ok", b"")

    monkeypatch.setattr(dispatch, "remote", remote)
    monkeypatch.setattr(
        dispatch.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess([], 0, b"upload\xff", b""),
    )
    with pytest.raises(subprocess.TimeoutExpired):
        dispatch.dispatch(prepared, tmp_path)
    assert (
        tmp_path / "inspection-inspection-stdout-v1.bin"
    ).read_bytes() == b"partial\xff"
    assert (
        tmp_path / "inspection-inspection-stderr-v1.bin"
    ).read_bytes() == b"error\xfe"
    assert (tmp_path / "inspection-upload-stdout-v1.bin").read_bytes() == b"upload\xff"
    with pytest.raises(FileExistsError):
        dispatch.dispatch(prepared, tmp_path)
    assert len(calls) == 3
