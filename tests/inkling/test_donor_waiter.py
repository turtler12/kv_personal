"""CPU tests of post-QA readiness and exactly-once intent; no GPU execution."""
import json

import pytest

from scripts.inkling_donor_waiter import claim_layout, prerequisites, release_ready, sha


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(tmp_path):
    train, evaluator = tmp_path / "train", tmp_path / "eval"
    save(train / "ridge/index.json", {"complete": True, "maps": {str(i): {} for i in range(288)}})
    checksum = sha(train / "ridge/index.json")
    save(train / "status.json", {"stage": "complete", "index_sha256": checksum})
    save(train / "logs/readback.json", {"exit_code": 0})
    save(train / "eval-release.json", {"index_sha256": checksum})
    for role in ("mini", "small"):
        save(train / "gates" / role / "gate.json", {"complete": True, "pass": True})
    save(evaluator / "status.json", {"stage": "complete", "quality_attempts": 64})
    return train, evaluator


def test_waits_until_staged_qa_finishes(tmp_path):
    train, evaluator = fixture(tmp_path)
    save(evaluator / "status.json", {"stage": "quality-map"})
    assert prerequisites(train, evaluator) is None
    save(evaluator / "status.json", {"stage": "complete", "quality_attempts": 64})
    assert len(prerequisites(train, evaluator)) == 7


@pytest.mark.parametrize("failure", ["gate", "readback", "maps", "checksum", "quality"])
def test_complete_status_never_bypasses_failed_prerequisites(tmp_path, failure):
    train, evaluator = fixture(tmp_path)
    if failure == "gate":
        save(train / "gates/small/gate.json", {"complete": True, "pass": False, "capture_only_waiver": True})
    elif failure == "readback":
        save(train / "logs/readback.json", {"exit_code": 1})
    elif failure == "maps":
        save(train / "ridge/index.json", {"complete": True, "maps": {}})
    elif failure == "checksum":
        save(train / "eval-release.json", {"index_sha256": "wrong"})
    else:
        save(evaluator / "status.json", {"stage": "complete", "quality_attempts": 63})
    with pytest.raises(ValueError):
        prerequisites(train, evaluator)


def test_persistent_intent_refuses_uncertain_duplicate_layout(tmp_path):
    marker = claim_layout(tmp_path, 4)
    assert json.loads(marker.read_text())["requests"] == 3
    with pytest.raises(FileExistsError):
        claim_layout(tmp_path, 4)
    assert claim_layout(tmp_path, 8).exists()


def test_secondary_release_requires_explicit_owner_purpose_and_host(tmp_path, monkeypatch):
    path = tmp_path / "release.json"
    assert release_ready(path) is None
    monkeypatch.setattr("scripts.inkling_donor_waiter.command", lambda *args: "secondary")
    record = {"released_by": "/root/native_fwd_capture", "all_gpus": True,
              "purpose": "six-mini-donor-diagnostics", "hostname": "secondary"}
    save(path, record)
    assert release_ready(path) == {str(path): sha(path)}
    record["hostname"] = "primary"
    save(path, record)
    with pytest.raises(ValueError, match="wrong host"):
        release_ready(path)
