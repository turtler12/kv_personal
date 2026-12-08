import json
from types import SimpleNamespace

import pytest

from scripts import inkling_semantic_publish as p


@pytest.mark.parametrize("corrupt", [False, True])
def test_receipt_only_after_full_download_verification(tmp_path, monkeypatch, corrupt):
    archive = tmp_path / "semantic-selector.tar.gz"
    archive.write_bytes(b"actual archive bytes fixture")
    manifest = dict(selector_sha256=p.CHECKPOINT_SHA, report_sha256=p.REPORT_SHA, archive_sha256=p.file_digest(archive))
    (tmp_path / "fit-manifest.json").write_text(json.dumps(manifest))
    remote = {}

    def call(args, **kwargs):
        assert args[0] == "rclone"
        if args[1] == "cat":
            return SimpleNamespace(stdout=remote[args[2]])
        assert args[-1] == "--immutable"
        source, target = args[2:4]
        if source.startswith("r2:"):
            from pathlib import Path

            Path(target).write_bytes(b"corrupt" if corrupt else remote[source])
        else:
            from pathlib import Path

            remote[target] = Path(source).read_bytes()
        return SimpleNamespace(stdout=b"")

    monkeypatch.setattr(p.subprocess, "run", call)
    if corrupt:
        with pytest.raises(ValueError, match="readback differs"):
            p.publish(tmp_path)
        assert p.PREFIX + "/publication.json" not in remote
    else:
        receipt = p.publish(tmp_path)
        assert receipt["full_archive_download_verified"]
        assert list(remote)[-1] == p.PREFIX + "/publication.json"
        assert json.loads((tmp_path / "publication-status.json").read_text())["stage"] == "complete"
