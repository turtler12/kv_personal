from __future__ import annotations

import json
from pathlib import Path

import pytest

import runner


def test_explicit_ids_require_canonical_order(tmp_path: Path) -> None:
    ids = tmp_path / "ids.json"
    ids.write_text('["b", "a"]')
    assert runner.load_ids(ids) == ("b", "a")
    runner.assert_ordered_subset(("b", "a"), ("x", "b", "a"))
    with pytest.raises(runner.GuardError, match="canonical"):
        runner.assert_ordered_subset(("a", "b"), ("x", "b", "a"))


def test_roots_are_isolated_and_key_is_canonical(tmp_path: Path) -> None:
    source = tmp_path / "source"
    hot = tmp_path / "isolated-hot"
    durable = tmp_path / "isolated-durable"
    result = hot / "results" / f"{runner.RESULT_KEY}.jsonl"
    runner.assert_roots((source,), hot, durable, result)
    with pytest.raises(runner.GuardError, match="canonical key"):
        runner.assert_roots((source,), hot, durable, result.with_name("wrong.jsonl"))
    with pytest.raises(runner.GuardError, match="overlaps"):
        runner.assert_roots((tmp_path,), hot, durable, result)


def test_rowlog_state_and_no_clobber(tmp_path: Path) -> None:
    path = tmp_path / f"{runner.RESULT_KEY}.jsonl"
    path.write_text("\n".join((
        json.dumps({"header": {"result_key": runner.RESULT_KEY}}),
        json.dumps({"rid": "id-1|first", "id": "id-1"}),
    )) + "\n")
    state = runner.rowlog_state(path)
    assert state["rids"] == ["id-1|first"]
    report = tmp_path / "report.json"
    runner.write_new(report, {"ok": True})
    with pytest.raises(runner.GuardError, match="clobber"):
        runner.write_new(report, {"ok": False})


def test_gpu_idle_uuid_and_h200(monkeypatch: pytest.MonkeyPatch) -> None:
    replies = iter(("GPU-abc, NVIDIA H200 NVL, 12, 0", ""))
    monkeypatch.setattr(runner, "run_text", lambda *args, **kwargs: next(replies))
    assert runner.assert_gpu("GPU-abc", 100, 1)["name"] == "NVIDIA H200 NVL"


def _write_cmdline(proc_root: Path, pid: int, argv: tuple[str, ...]) -> None:
    process = proc_root / str(pid)
    process.mkdir(parents=True)
    (process / "cmdline").write_bytes(b"\0".join(x.encode() for x in argv) + b"\0")


def test_protected_supervisor_is_exact_and_other_jupyter_is_rejected(tmp_path: Path) -> None:
    argv = runner.SUPERVISOR_PREFIX + ("--ServerApp.token=",)
    check = tmp_path / "protected.json"
    check.write_text(json.dumps({"pid": 41, "argv": list(argv)}))
    protected = runner.load_protected_check(check)
    proc = tmp_path / "proc"
    _write_cmdline(proc, 41, argv)
    assert runner.assert_process_policy(protected, proc) == {"pid": 41, "argv": list(argv)}
    _write_cmdline(proc, 42, ("/usr/bin/python", "-m", "ipykernel_launcher"))
    with pytest.raises(runner.GuardError, match="unexpected Jupyter/ipykernel"):
        runner.assert_process_policy(protected, proc)


def test_protected_supervisor_rejects_bad_declaration_and_argv_drift(tmp_path: Path) -> None:
    check = tmp_path / "protected.json"
    check.write_text(json.dumps({"pid": 41, "argv": ["python", "jupyter-lab"]}))
    with pytest.raises(runner.GuardError, match="must begin"):
        runner.load_protected_check(check)
    expected = runner.SUPERVISOR_PREFIX + ("--no-browser",)
    proc = tmp_path / "proc"
    _write_cmdline(proc, 41, runner.SUPERVISOR_PREFIX + ("--browser",))
    with pytest.raises(runner.GuardError, match="argv changed"):
        runner.assert_process_policy((41, expected), proc)


def test_chunk_size_is_bounded_and_selected_chunk_must_exist() -> None:
    assert runner.assert_chunk_exists("execute", 6, 32, 200) == 7
    with pytest.raises(runner.GuardError, match="does not exist"):
        runner.assert_chunk_exists("probe-load", 7, 32, 200)
    with pytest.raises(runner.GuardError, match="between 1 and 32"):
        runner.assert_chunk_exists("execute", 0, 33, 200)


def test_preexisting_first_pass_row_is_filtered_in_canonical_order() -> None:
    requested = ("id-1", "id-2", "id-3")
    before = {"rids": ["id-2|first"]}
    pending = runner.pending_first_pass_ids(requested, before)
    assert pending == ("id-1", "id-3")
    assert runner.selected_chunk_ids(pending, 0, 16) == pending


def test_repeated_chunk_zero_continues_in_bounded_canonical_batches() -> None:
    requested = tuple(f"id-{i}" for i in range(7))
    before = {"rids": []}
    batches = []
    for _ in range(3):
        pending = runner.pending_first_pass_ids(requested, before)
        selected = runner.selected_chunk_ids(pending, 0, 3)
        batches.append(selected)
        after = {"rids": before["rids"] + [f"{item_id}|first" for item_id in selected]}
        assert runner.assert_rowlog_delta(before, after, selected) == (
            [f"{item_id}|first" for item_id in selected], [])
        before = after
    assert batches == [
        ("id-0", "id-1", "id-2"),
        ("id-3", "id-4", "id-5"),
        ("id-6",),
    ]


def test_rowlog_delta_fails_closed_on_rows_outside_selected_chunk() -> None:
    before = {"rids": ["id-0|first"]}
    after = {"rids": ["id-0|first", "id-1|first", "id-2|first"]}
    with pytest.raises(runner.GuardError, match="unrequested rows"):
        runner.assert_rowlog_delta(before, after, ("id-1",))


def test_generated_contract_is_full_gpu() -> None:
    text = Path(runner.__file__).read_text()
    assert '"--mapped-source-device", "cuda:0"' in text
    assert '"--receiver-devices", "cuda:0"' in text
    assert '"--chunk-max-items", str(args.chunk_max_items)' in text
    assert "--receiver-cpu-offload" not in text
    assert runner.PIN == "96cbff08e0032b2264e8892048e6ca55e8e62ab0"
    assert runner.RESULT_KEY == "640dc53e1d51a76b"
