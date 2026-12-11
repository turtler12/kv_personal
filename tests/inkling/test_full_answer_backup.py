import hashlib
import json
import sys
import time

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


def test_teacher_answer_export_is_receipt_bound_and_only_textual_payload(tmp_path):
    import torch

    root, state = tmp_path / "job", tmp_path / "backup"
    source = root / "prepared/answers"
    source.mkdir(parents=True)
    state.mkdir()
    uid = "training/example-1"
    name = hashlib.sha256(json.dumps(uid).encode()).hexdigest()
    artifact = source / (name + ".pt")
    torch.save(dict(answer_ids=[7, 8], text="The native answer.", finish_reason="stop"), artifact)
    proof = source / (name + ".json")
    backup.write(proof, dict(uid=uid, sha256=backup.sha(artifact), input_ids_sha256="input",
                            spec={"stage": "answers", "models": {"small": "pinned"}}))
    files, errors = backup.teacher_answers(root, state)
    assert not errors and len(files) == 1
    remote, output = files[0]
    data = json.loads(output.read_text())
    assert remote == "teacher-answers/" + name + ".json"
    assert data["uid"] == uid and data["text"] == "The native answer." and data["answer_ids"] == [7, 8]
    # Even a correctly hashed stage artifact containing logits must be rejected.
    torch.save(dict(answer_ids=[7], text="answer", finish_reason="stop", teacher_logits=torch.ones(1, 2)), artifact)
    receipt = json.loads(proof.read_text())
    receipt["sha256"] = backup.sha(artifact)
    backup.write(proof, receipt)
    files, errors = backup.teacher_answers(root, state)
    assert not files and errors[0]["error"] == "ValueError"


def test_postpilot_allowlist_does_not_include_capture_or_commands(tmp_path):
    for name in ("gate.json", "status.json", "paired-answers.jsonl", "queue/progress.json",
                 "queue/case-02/summary.json", "joined-candidate/candidate/paired.jsonl",
                 "map-candidate/small/capture.pt", "map-candidate/plan.json", "full-command.json",
                 "credentials.json", "queue/case-02/candidate/responses/mapped/answer.json"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    found = {p.relative_to(tmp_path).as_posix() for p in backup.postpilot_candidates(tmp_path)}
    assert found == {"gate.json", "status.json", "paired-answers.jsonl", "queue/progress.json",
                     "queue/case-02/summary.json", "joined-candidate/candidate/paired.jsonl",
                     "queue/case-02/candidate/responses/mapped/answer.json"}


def test_restart_preserves_deadline_and_history(tmp_path, monkeypatch):
    root, state = tmp_path / "job", tmp_path / "backup"
    root.mkdir()
    state.mkdir()
    deadline = time.time() + 90
    backup.write(state / "watcher.json", dict(root=str(root), remote=backup.REMOTE, started=42, deadline=deadline))
    history = {"files": {"old-status.json": {"sha256": "verified"}}, "errors": []}
    backup.write(state / "receipt.json", history)
    seen = []
    monkeypatch.setattr(backup, "cycle", lambda root, state, tool, previous, **kw: seen.append(previous) or previous)
    monkeypatch.setattr(sys, "argv", ["backup", "--root", str(root), "--state", str(state),
                                     "--postpilot", str(tmp_path / "postpilot"), "--once"])
    backup.main()
    assert seen == [history]
    watcher = json.loads((state / "watcher.json").read_text())
    assert watcher["deadline"] == deadline and watcher["started"] == 42
