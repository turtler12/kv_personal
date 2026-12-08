import json
from datetime import UTC, datetime

import pytest

from scripts import inkling_selective_sweep as s


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def seed(root):
    write(root / "config.json", {})
    profile = root / "profiles/32768"
    write(profile / "outcome.json", dict(status="complete"))
    write(profile / "measurements/deployment.json", dict(checkpoint_sha256=s.CHECKPOINT_SHA))
    for i in range(3):
        for arm in ["native-small", "selective-transfer"]:
            row = dict(
                uid=f"realtext-{i}-32768",
                arm=arm,
                nonce=f"{i}-{arm}",
                status="ok",
                client_ttft_ms=10 if arm == "native-small" else 20,
                original_input_ids_sha256=str(i),
                deployment_sha256="same",
            )
            if arm == "selective-transfer":
                row.update(
                    capture=dict(
                        source_prompt_tokens=2048,
                        original_full_prompt_forwarded=False,
                        actual_qkv_proofs=[dict(rank=r) for r in range(4)],
                    ),
                    terminal=dict(load_receipts=[dict(rank=r, prefill_complete=True) for r in range(8)]),
                )
            write(profile / f"measurements/{i}-{arm}.json", row)
    return profile


def test_success_gate_needs_all_actual_pairs_but_not_beneficial_speed(tmp_path):
    profile = seed(tmp_path)
    receipt = s.successful_seed(tmp_path)
    assert receipt["valid"] and receipt["actual_pairs"] == 3
    assert all(r["native_over_selective_client_ttft"] == 0.5 for r in receipt["ratios"])
    path = profile / "measurements/1-selective-transfer.json"
    value = json.loads(path.read_text())
    value["terminal"]["load_receipts"].pop()
    write(path, value)
    with pytest.raises(ValueError, match="physical eight-rank"):
        s.successful_seed(tmp_path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "error"),
        ("client_ttft_ms", float("nan")),
        ("deployment_sha256", "foreign"),
        ("original_input_ids_sha256", "wrong"),
    ],
)
def test_success_gate_rejects_failed_or_foreign_measurements(tmp_path, field, value):
    profile = seed(tmp_path)
    path = profile / "measurements/0-native-small.json"
    row = json.loads(path.read_text())
    row[field] = value
    write(path, row)
    with pytest.raises(ValueError):
        s.successful_seed(tmp_path)


def test_native_capacity_preserved_but_mini_stays_bounded_and_no32k():
    capacity = dict(
        profiles=[dict(length=n, small_kv_bytes=n * 100, mini_kv_bytes=n * 200) for n in [*s.LENGTHS, 32768]]
    )
    rows = s.profile_specs(capacity)
    assert [r["length"] for r in rows] == list(s.LENGTHS) and 32768 not in s.LENGTHS
    assert all(r["small_kv_bytes"] == r["length"] * 100 and r["mini_kv_bytes"] == 6442450944 for r in rows)
    with pytest.raises(ValueError, match="lacks"):
        s.profile_specs(dict(profiles=[]))


def test_yields_to_wan_and_keeps_overnight_window(tmp_path, monkeypatch):
    config = dict(
        wait_sessions=["quality-owner"],
        wan_status=str(tmp_path / "wan.json"),
        overnight_not_before_utc="2026-12-09T06:00:00+00:00",
    )
    now = datetime(2026, 12, 9, 5, tzinfo=UTC)
    monkeypatch.setattr(s, "predecessor_running", lambda names: True)
    assert s.priority_reason(config, 1024, now=now) == "yielding_to_existing_quality"
    monkeypatch.setattr(s, "predecessor_running", lambda names: False)
    assert s.priority_reason(config, 524288, now=now) == "waiting_for_overnight_window"
    assert s.priority_reason(config, 262144, now=now) is None
    write(tmp_path / "wan.json", dict(stage="waiting_for_primary_lease", pid=55))
    assert s.priority_reason(config, 1024, now=now) is None
    write(tmp_path / "wan.json", dict(stage="running", pid=55))
    monkeypatch.setattr(s.os, "kill", lambda pid, signal: None)
    assert s.priority_reason(config, 1024, now=now) == "yielding_to_active_wan"
