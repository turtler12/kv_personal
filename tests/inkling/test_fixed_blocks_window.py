import json

import pytest

from scripts import inkling_fixed_blocks_window as window


def fixture(tmp_path, monkeypatch, *, remaining=800):
    monkeypatch.setattr(window, "gpu_pids", lambda: [])
    monkeypatch.setattr(window.time, "time", lambda: window.CUT - 1000)
    (tmp_path / "plans").mkdir()
    window.write(tmp_path / "plans/gate.json", dict(items=[dict(uid="ruler"), dict(uid="quality")]))
    reference = tmp_path / "reference"
    for mode in ("all-native", "half", "quarter"):
        path = reference / ("blocks-" + mode) / ("blocks-" + mode) / "mapping.json"
        path.parent.mkdir(parents=True)
        window.write(path, dict(items={"ruler": {}, "quality": {}}))
    payload = tmp_path / "frozen.py"
    payload.write_text("# frozen\n")
    window.write(tmp_path / "ticket.json", dict(files={str(payload): window.sha(payload)}, reference=str(reference)))
    window.write(tmp_path / "ready.json", dict(ticket_sha256=window.sha(tmp_path / "ticket.json")))
    grant = dict(
        host="inkling",
        purpose="fixed-block-speed",
        ready_sha256=window.sha(tmp_path / "ready.json"),
        granted_at=window.CUT - 1000,
        expires=window.CUT - 1000 + remaining,
    )
    window.write(tmp_path / "LEASE_GRANTED", grant)
    return payload


def test_reference_manifests_are_bound_before_gpu_start(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    _, _, deadline = window.checked_grant(tmp_path)
    assert deadline == window.CUT - 200
    assert len(json.loads((tmp_path / "reference-manifests.json").read_text())) == 3
    assert not (tmp_path / "started.json").exists()


def test_expired_short_or_mutated_grants_fail_preflight(tmp_path, monkeypatch):
    payload = fixture(tmp_path, monkeypatch, remaining=599)
    with pytest.raises(AssertionError):
        window.checked_grant(tmp_path)
    grant = window.read(tmp_path / "LEASE_GRANTED")
    grant["expires"] = window.CUT - 100
    window.write(tmp_path / "LEASE_GRANTED", grant)
    payload.write_text("# changed\n")
    with pytest.raises(AssertionError, match="frozen file changed"):
        window.checked_grant(tmp_path)
