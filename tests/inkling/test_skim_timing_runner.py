import json

import pytest

from scripts import inkling_compact_timing_runner as native
from scripts import inkling_skim_timing_runner as r


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_timing_requires_actual_new_quality_and_pinned_predecessor_terminal(tmp_path):
    quality, previous = tmp_path / "quality.json", tmp_path / "previous.json"
    c = dict(quality_status=str(quality), predecessor_outcome=str(previous), predecessor_outcome_sha256="unset")
    assert r.prerequisites(c).startswith("waiting_for_actual")
    write(quality, dict(stage="complete_gpu_released", score=0))
    assert r.prerequisites(c).startswith("waiting_for_existing")
    write(previous, dict(status="complete"))
    c["predecessor_outcome_sha256"] = r.sha(previous)
    assert r.prerequisites(c) is None
    write(previous, dict(status="error"))
    with pytest.raises(ValueError, match="terminal changed"):
        r.prerequisites(c)


def test_reused_profile_runner_allocates_full_original_skim_context_and_only_cleans_owned(tmp_path, monkeypatch):
    c = dict(
        code="/code",
        models="/models",
        checkpoint="/ridge",
        inputs="/inputs",
        overnight_inputs="/inputs",
        image="sha256:pinned",
        revisions=dict(small="small", mini="mini"),
        small_memory_utilization=0.9,
        mini_memory_utilization=0.15,
        shared_directory="/dev/shm/inkling-skim12-timing",
        backend_module="kvt_vllm.inkling_skim_timing",
        profile_timeout_seconds=1800,
    )
    commands, stopped = [], []

    def check(command, **kw):
        commands.append(command)
        if "run" in command:
            if "measure" in command:
                write(tmp_path / "32768/measurements/summary.json", dict(arms={}))
                return "owned-measure\n"
            return "owned-" + command[command.index("--role") + 1] + "\n"
        return json.dumps(dict(Running=False, ExitCode=0))

    def run(command, **kw):
        if "stop" in command:
            stopped.append(command[-1])

    monkeypatch.setattr(native.sp, "check_output", check)
    monkeypatch.setattr(native.sp, "run", run)
    monkeypatch.setattr(native, "ready", lambda *a: dict(ready=True))
    r.run_profile(c, dict(length=32768, small_kv_bytes=6442450944, mini_kv_bytes=6442450944), tmp_path)
    launches = [x for x in commands if "run" in x]
    assert len(launches) == 3 and set(stopped) == {"owned-small", "owned-mini", "owned-measure"}
    assert all(x[x.index("--entrypoint") + 1] == "python3" and "kvt_vllm.inkling_skim_timing" in x for x in launches)
    assert all(x[x.index("--max-model-len") + 1] == "32769" for x in launches[:2])
    previous = len(commands)
    r.run_profile(c, dict(length=32768), tmp_path)
    assert len(commands) == previous
