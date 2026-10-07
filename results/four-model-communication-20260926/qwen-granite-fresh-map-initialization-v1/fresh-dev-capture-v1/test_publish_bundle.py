import importlib.util
import io
from pathlib import Path
import tarfile

import pytest


def subject():
    path = Path(__file__).with_name("publish_bundle.py")
    spec = importlib.util.spec_from_file_location("tested_capture_publication", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_archive_preserves_exact_bytes_and_rejects_tensors():
    m = subject()
    files = {"a.py": b"print(1)\n", "b.json": b"{}\n"}
    raw = m.archive(files)
    assert m.archive(files) == raw
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as stream:
        assert set(stream.getnames()) == set(files)
        for name, value in files.items():
            member = stream.extractfile(name)
            assert member is not None and member.read() == value
    for name in ("tensor.pt", "../secret.json", "folder/code.py"):
        with pytest.raises(ValueError):
            m.archive({name: b"bad"})


def test_publication_preserves_existing_paths(tmp_path):
    m = subject()
    p = tmp_path / "receipt.json"
    m.write_once(p, b"original")
    with pytest.raises(FileExistsError):
        m.write_once(p, b"replacement")
    link = tmp_path / "alias.json"
    link.symlink_to(p)
    with pytest.raises(FileExistsError):
        m.write_once(link, b"replacement")
    assert p.read_bytes() == b"original"


def test_review_rejects_detached_bytes():
    m = subject()
    files = {"a.py": m.binding(b"code", Path("/a.py"))}
    r = {
        "schema": "fresh-map-dev-source-capture-code-review/v1",
        "verdict": "APPROVE_SOURCE_ONLY_CAPTURE_PAYLOAD",
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        "files": files,
    }
    m.validate_review(r, files)
    changed = {"a.py": m.binding(b"different", Path("/a.py"))}
    with pytest.raises(ValueError):
        m.validate_review(r, changed)
