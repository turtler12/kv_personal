import json

from scripts.inkling_grid_speed_report import load


def test_audit_rows_do_not_become_latency_measurements(tmp_path):
    root = tmp_path / "results" / "target-gate"
    root.mkdir(parents=True)
    row = dict(uid="audit", status="ok", arm="grid-true", target_gate={"equal": 2304}, client_ttft_ms=999)
    (root / "summary.json").write_text(json.dumps(dict(records=[row])))
    data = load(tmp_path)
    assert data["cells"] == [] and data["audits"][0]["row"] == row


def test_native_comparison_requires_identical_original_prompt_multiset(tmp_path):
    root = tmp_path / "results" / "compact-65536-n3"
    root.mkdir(parents=True)
    row = dict(
        uid="x",
        status="ok",
        arm="grid-true",
        prompt_tokens=65536,
        client_ttft_ms=1000,
        original_input_ids_sha256="hash-x",
        phase_ms={"receiver_to_first_token": 1000},
    )
    (root / "summary.json").write_text(json.dumps(dict(records=[row], deployment={})))
    native = tmp_path / "results" / "native-floor-65536"
    native.mkdir()
    (native / "summary.json").write_text(json.dumps(dict(scope="native synchronous test")))
    record = dict(uid="y", status="ok", prompt_tokens=65536, call_seconds=3, input_ids_sha256="hash-y")
    (native / "row.json").write_text(json.dumps(record))
    cell = next(c for c in load(tmp_path)["cells"] if c["arm"] == "grid-true")
    assert cell["fastest_native_speedup"] is None
    record["input_ids_sha256"] = "hash-x"
    (native / "row.json").write_text(json.dumps(record))
    cell = next(c for c in load(tmp_path)["cells"] if c["arm"] == "grid-true")
    assert cell["fastest_native_speedup"] == 3
