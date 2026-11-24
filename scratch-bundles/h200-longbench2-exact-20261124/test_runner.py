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


def test_generated_contract_is_full_gpu() -> None:
    text = Path(runner.__file__).read_text()
    assert '"--mapped-source-device", "cuda:0"' in text
    assert '"--receiver-devices", "cuda:0"' in text
    assert "--receiver-cpu-offload" not in text
    assert runner.PIN == "96cbff08e0032b2264e8892048e6ca55e8e62ab0"
    assert runner.RESULT_KEY == "640dc53e1d51a76b"
