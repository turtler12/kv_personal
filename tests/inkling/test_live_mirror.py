import json
import shutil
from types import SimpleNamespace

import pytest

from scripts import inkling_live_mirror as m


@pytest.mark.parametrize("code,stage", [(0, "complete"), (24, "complete_with_vanished_files"), (23, "failed")])
def test_backup_status_never_raises_for_rsync_failure(tmp_path, monkeypatch, code, stage):
    monkeypatch.setattr(
        m.subprocess, "run", lambda command, **kwargs: SimpleNamespace(returncode=code, stderr="vanished")
    )
    result = m.mirror(tmp_path / "source", tmp_path / "backup", tmp_path / "status.json")
    assert result["stage"] == stage and result["model_work_must_continue"]
    assert json.loads((tmp_path / "status.json").read_text())["exit_code"] == code


def test_actual_rsync_omits_ephemeral_tensor_and_json_temporaries(tmp_path):
    if not shutil.which("rsync"):
        pytest.skip("rsync unavailable")
    source = tmp_path / "source"
    source.mkdir()
    for name in ("receipt.json", "rank.pt", "rank.pt.uuid.tmp", "receipt.json.uuid.tmp"):
        (source / name).write_text("{}")
    result = m.mirror(source, tmp_path / "backup", tmp_path / "status.json")
    assert result["exit_code"] == 0
    assert {p.name for p in (tmp_path / "backup").iterdir()} == {"receipt.json"}
