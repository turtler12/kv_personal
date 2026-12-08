# Keep tests compatible with the operational hosts' Python 3.10.
# ruff: noqa: UP017
import hashlib
import json
from datetime import datetime, timedelta, timezone

import pytest

from scripts import inkling_overnight_supervisor as overnight


def prepared(tmp_path):
    plans = []
    for i, length in enumerate((524288, 1048575)):
        plans.append({"role": "mini", "prompt_tokens": length, "max_model_len": length + 1, "tp": 8,
                      "collector_argv": ["python3", "collector.py", "--prior-requests", str(94 + 3 * i)],
                      "maximum_requests": 3, "maximum_startup_attempts": 1,
                      "attempt_intent": str(tmp_path / "results" / f"mini-{length}.startup-intent.json"),
                      "lease": str(tmp_path / "gpu.lock"), "launch_argv": ["launch"],
                      "health_url": "http://127.0.0.1:18486/health"})
    plan = {"earliest_time": "2026-12-08T06:00:00Z", "plans": plans}
    overnight.write(tmp_path / "manual-plan.json", plan)
    overnight.write(tmp_path / "readiness-checksums.json",
                    {"manual-plan.json": hashlib.sha256((tmp_path / "manual-plan.json").read_bytes()).hexdigest()})
    overnight.write(tmp_path / "authorization.json", {"authorized": True, "role": "mini"})
    return overnight.Overnight(tmp_path, "mini", tmp_path / "daytime-complete")


def test_both_time_and_daytime_completion_are_required(tmp_path):
    earliest = datetime(2026, 12, 8, 6, tzinfo=timezone.utc)
    marker = tmp_path / "daytime-complete"
    assert not overnight.ready(earliest + timedelta(hours=1), earliest, marker)
    marker.touch()
    assert not overnight.ready(earliest - timedelta(seconds=1), earliest, marker)
    assert overnight.ready(earliest, earliest, marker)


def test_waiting_never_checks_or_launches_gpus(tmp_path, monkeypatch):
    runner = prepared(tmp_path)
    runner.idle = lambda: pytest.fail("must not inspect GPU lease before daytime completion")
    runner.attempt = lambda spec: pytest.fail("must not launch before daytime completion")
    monkeypatch.setattr(overnight.time, "sleep", lambda _: (_ for _ in ()).throw(TimeoutError("waiting")))
    with pytest.raises(TimeoutError, match="waiting"):
        runner.run()


def test_prior_intent_never_retries_and_hold_blocks_new_attempt(tmp_path):
    runner = prepared(tmp_path)
    spec = runner.specs[0]
    overnight.write(spec["attempt_intent"], {"prior_attempt": True})
    runner.idle = lambda: pytest.fail("must not inspect or launch a previous attempt")
    runner.attempt(spec)
    overnight.write(tmp_path / "USER_HOLD.json", {"hold": True})
    with pytest.raises(ValueError, match="hold"):
        runner.attempt(runner.specs[1])


def test_startup_failure_only_stops_exact_owned_container(tmp_path, monkeypatch):
    runner = prepared(tmp_path)
    runner.idle = lambda: None
    calls = []
    monkeypatch.setattr(overnight.subprocess, "check_output",
                        lambda argv, **kwargs: "abc123" if argv == ["launch"] else '{"Running":false}')
    monkeypatch.setattr(overnight.subprocess, "run", lambda argv, **kwargs: calls.append(argv))
    runner.attempt(runner.specs[0])
    assert ["sudo", "-n", "docker", "stop", "--timeout", "30", "abc123"] in calls
    outcome = json.loads((tmp_path / "results/mini-524288.outcome.json").read_text())
    assert not outcome["startup_ok"] and outcome["collector_exit"] is None
    assert not (tmp_path / "results/mini-524288.request-intent.json").exists()


def test_changed_prepared_plan_is_rejected(tmp_path):
    prepared(tmp_path)
    with (tmp_path / "manual-plan.json").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="input changed"):
        overnight.validate_plan(tmp_path, "mini")


def test_budget_cannot_be_raised_even_with_new_checksum(tmp_path):
    prepared(tmp_path)
    path = tmp_path / "manual-plan.json"
    plan = json.loads(path.read_text())
    plan["plans"][1]["collector_argv"][-1] = "98"
    overnight.write(path, plan)
    overnight.write(tmp_path / "readiness-checksums.json", {path.name: hashlib.sha256(path.read_bytes()).hexdigest()})
    with pytest.raises(ValueError, match="budget differs"):
        overnight.validate_plan(tmp_path, "mini")
