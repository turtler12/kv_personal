import hashlib
import json

import pytest

from scripts import inkling_full_answer_backup as backup


def test_allowlist_excludes_all_raw_tensors_and_requires_committed_selected_weights(tmp_path):
    root = tmp_path / "job"
    for name in ("pilot-status.json", "logs/train.log", "train/pilot/progress.json",
                 "train/pilot/state.pt", "train/pilot/best.pt", "prepared/assemble/example.pt",
                 "prepared/assemble/example.json", "prepared/features/feature.pt", "unknown.txt"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    external = tmp_path / "secret.json"
    external.write_text("outside")
    (root / "foreign-status.json").symlink_to(external)
    selected = root / "train/pilot/selected"
    selected.mkdir()
    (selected / "weights.pt").write_bytes(b"selected serving weights")
    assert not any(p.suffix == ".pt" for p in backup.candidates(root))
    backup.write(selected / "index.json", dict(complete=True, weights_sha256=backup.sha(selected / "weights.pt")))
    names = [str(p.relative_to(root)) for p in backup.candidates(root)]
    assert set(names) == {"pilot-status.json", "logs/train.log", "train/pilot/progress.json",
                          "prepared/assemble/example.json", "train/pilot/selected/weights.pt",
                          "train/pilot/selected/index.json"}
    assert names.index("train/pilot/selected/weights.pt") < names.index("train/pilot/selected/index.json")
    (selected / "weights.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="not committed"):
        backup.candidates(root)


def test_cycle_snapshots_updates_and_verifies_receipt_without_reuploading_unchanged(tmp_path, monkeypatch):
    root, state = tmp_path / "job", tmp_path / "backup"
    root.mkdir()
    state.mkdir()
    source = root / "pilot-status.json"
    source.write_text('{"status":"running"}')
    remote, calls = {}, []

    def upload(tool, path, destination, expected):
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected
        remote[destination] = data
        calls.append(destination)

    monkeypatch.setattr(backup, "upload", upload)
    first = backup.cycle(root, state, "unused", {})
    assert first["complete_scan"] and len(first["files"]) == 1
    assert json.loads((state / "remote-receipt-verified.json").read_text())["files"] == 1
    assert remote[backup.REMOTE + "/pilot-status.json"] == source.read_bytes()
    backup.cycle(root, state, "unused", first)
    assert calls.count(backup.REMOTE + "/pilot-status.json") == 1
    source.write_text('{"status":"complete"}')
    latest = backup.cycle(root, state, "unused", first)
    assert calls.count(backup.REMOTE + "/pilot-status.json") == 2
    assert latest["files"]["pilot-status.json"]["sha256"] == backup.sha(source)


def test_failed_file_is_explicitly_unverified(tmp_path, monkeypatch):
    root, state = tmp_path / "job", tmp_path / "backup"
    root.mkdir()
    state.mkdir()
    (root / "canary-status.json").write_text("{}")

    def upload(tool, path, destination, expected):
        if destination.endswith("canary-status.json"):
            raise ValueError("read-back mismatch")

    monkeypatch.setattr(backup, "upload", upload)
    result = backup.cycle(root, state, "unused", {})
    assert not result["complete_scan"] and not result["files"]
    assert result["errors"] == [{"path": "canary-status.json", "error": "ValueError"}]
