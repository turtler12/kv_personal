import hashlib
import json
import tarfile

import pytest

from scripts.inkling_warm_comparison import break_even, members


def test_startup_break_even_is_separate_and_never_claims_no_saving():
    assert break_even(2000, 1000, 10000, 15000)["requests"] == 5
    assert break_even(2000, 1000, 15000, 10000)["requests"] == 0
    assert break_even(1000, 1100, 10000, 15000)["requests"] is None


def test_archive_hash_and_members_are_required(tmp_path):
    f = tmp_path / "raw.json"
    f.write_text('{"ok":true}')
    archive = tmp_path / "evidence.tar.gz"
    with tarfile.open(archive, "w:gz") as t:
        t.add(f, arcname="raw.json")
    receipt = dict(
        readback_verified=True,
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        files={"raw.json": hashlib.sha256(f.read_bytes()).hexdigest()},
    )
    (tmp_path / "verified.json").write_text(json.dumps(receipt))
    assert members(tmp_path)[0]["raw.json"] == {"ok": True}
    receipt["files"]["raw.json"] = "0" * 64
    (tmp_path / "verified.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="member changed"):
        members(tmp_path)
    receipt["sha256"] = "0" * 64
    (tmp_path / "verified.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="archive incomplete"):
        members(tmp_path)
