import json

import pytest

from scripts import inkling_selective_timing_runner as runner


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_gates_require_valid_quality_terminal_and_yield_without_score_threshold(tmp_path, monkeypatch):
    quality, fast = tmp_path / "quality.json", tmp_path / "fast.json"
    config = dict(quality_status=str(quality), fast_outcome=str(fast), wait_sessions=["quality"])
    monkeypatch.setattr(runner, "predecessor_running", lambda names: False)
    assert runner.prerequisites(config) == "waiting_for_valid_long4_outputs"
    write(quality, dict(stage="complete_gpu_released", score=0))
    assert runner.prerequisites(config) == "waiting_for_fast32k_terminal"
    write(fast, dict(status="running"))
    assert runner.prerequisites(config) == "waiting_for_fast32k_terminal"
    write(fast, dict(status="error"))
    assert runner.prerequisites(config) is None
    monkeypatch.setattr(runner, "predecessor_running", lambda names: True)
    assert runner.prerequisites(config) == "yielding_to_existing_evaluations"


def test_existing_profile_intent_never_retries(tmp_path, monkeypatch):
    path = tmp_path / "profiles/32768"
    write(path / "intent.json", dict(attempted=True))
    monkeypatch.setattr(runner.sp, "check_output", lambda *a, **kw: pytest.fail("must not launch"))
    runner.run_profile({}, dict(length=32768), tmp_path)
    assert json.loads((path / "outcome.json").read_text()) == dict(
        status="interrupted_previous_attempt", repeated=False
    )


@pytest.mark.parametrize("length", [1024, 32768, 1048575])
@pytest.mark.parametrize("mini_tp", [1, 4])
def test_launch_and_cleanup_only_own_containers_with_true_bounded_intent(tmp_path, monkeypatch, length, mini_tp):
    config = dict(
        mini_tp=mini_tp,
        code="/code",
        models="/models",
        checkpoint="/weights",
        inputs="/inputs",
        overnight_inputs="/overnight",
        image="sha256:pinned",
        revisions=dict(small="small-pin", mini="mini-pin"),
        small_memory_utilization=0.9,
        mini_memory_utilization=0.15,
        shared_directory="/dev/shm/selective",
    )
    write(tmp_path / "quality-gate.json", dict(valid=True, score_threshold_applied=False))
    commands, stopped = [], []

    def check(command, **kw):
        commands.append(command)
        if "run" in command:
            if "measure" in command:
                write(tmp_path / f"profiles/{length}/measurements/summary.json", dict(arms={}))
                return "owned-measure\n"
            return "owned-" + command[command.index("--role") + 1] + "\n"
        return json.dumps(dict(Running=False, ExitCode=0))

    def run(command, **kw):
        if "stop" in command:
            stopped.append(command[-1])

    monkeypatch.setattr(runner.sp, "check_output", check)
    monkeypatch.setattr(runner.sp, "run", run)
    monkeypatch.setattr(runner, "ready", lambda *a: dict(ready=True))
    monkeypatch.setattr(runner, "gpu_idle", lambda: True)
    runner.run_profile(config, dict(length=length, small_kv_bytes=6442450944, mini_kv_bytes=6442450944), tmp_path)
    launches = [c for c in commands if "run" in c]
    assert len(launches) == 3
    assert all(c[c.index("--entrypoint") + 1] == "python3" for c in launches)
    assert all("kvt_vllm.inkling_selective_timing" in c for c in launches)
    assert set(stopped) == {"owned-small", "owned-mini", "owned-measure"}
    small_command, mini_command = launches[:2]
    assert small_command[small_command.index("--max-model-len") + 1] == str(length + 1)
    assert mini_command[mini_command.index("--max-model-len") + 1] == "2049"
    assert mini_command[mini_command.index("--tp") + 1] == str(mini_tp)
    assert mini_command[mini_command.index("--gpus") + 1] == ('"device=0"' if mini_tp == 1 else '"device=0,1,2,3"')
    assert ("/overnight:/inputs.jsonl:ro" in small_command) == (length > 262144)
    intent = json.loads((tmp_path / f"profiles/{length}/intent.json").read_text())
    assert intent["bounded_donor_forwards"] == (0 if length == 1024 else 3)
    assert intent["source_full_original_prompt_forwards"] == 0 and intent["planned_native_controls"] == 3
    assert intent["planned_selective_requests"] == (0 if length == 1024 else 3)
    assert not intent["automatic_retries"]
    outcome = json.loads((tmp_path / f"profiles/{length}/outcome.json").read_text())
    assert outcome["status"] == "complete" and outcome["all_primary_gpus_idle_after_cleanup"]


def test_cpu_audit_binds_exact_control_source_and_all_physical_target_ranks(tmp_path, monkeypatch):
    from kvt_vllm import inkling_map, inkling_selective_donor, inkling_transfer
    from scripts import inkling_score_candidate

    checkpoint = tmp_path / "checkpoint"
    write(checkpoint / "index.json", {})
    monkeypatch.setattr(runner, "CHECKPOINT_SHA", runner.sha(checkpoint / "index.json"))
    adapter = inkling_transfer.digest([inkling_selective_donor.POLICY, runner.CHECKPOINT_SHA])
    jobs = [
        dict(
            uid=str(i),
            selective=dict(donor_input_ids=[1, 2, 3]),
            boundary=dict(input_ids=[1, 2, 3, 4]),
            prefix_length=2,
            replay=dict(compressed_input_ids=[1, 4]),
        )
        for i in range(4)
    ]
    root = tmp_path / "quality"
    write(root / "plan.json", dict(plan_sha256=runner.PLAN_SHA, items=jobs))
    source = dict(artifact="source", input_ids=[1, 2, 3], request_id="actual-source")
    sources = {j["uid"]: source for j in jobs}
    write(root / "mini/capture.json", dict(complete=True, plan_sha256=runner.PLAN_SHA, records=sources))
    prefix_sha = inkling_transfer.digest([1, 2])
    mapped = {}
    for job in jobs:
        entry = dict(
            artifact="target",
            donor_capture=source,
            translation=dict(
                source_identity=dict(world=1),
                target_identity=dict(world=8),
                mapper_sha256=adapter,
                selective=job["selective"],
            ),
        )
        mapped[job["uid"]] = entry
        path = root / "replay-responses/mapped_replay" / (inkling_transfer.digest(job["uid"]) + ".json")
        loads = [
            dict(rank=r, rank_sha256=str(r), prefix_sha256=prefix_sha, prefix_length=2, prefill_complete=True)
            for r in range(8)
        ]
        write(path, dict(mapping_receipt=entry, actual_input_ids=[1, 2, 3, 4], load_receipts=loads))
        write(root / "replay-responses/evidence_only" / path.name, dict(actual_input_ids=[1, 4]))
    write(root / "mapping.json", dict(plan_sha256=runner.PLAN_SHA, mapper_digest=adapter, items=mapped))
    monkeypatch.setattr(inkling_selective_donor, "validate_job", lambda j: None)
    monkeypatch.setattr(inkling_map, "read_envelopes", lambda *a: [])
    monkeypatch.setattr(inkling_transfer, "verify_ranks", lambda *a: [dict(sha256=str(r)) for r in range(a[-1])])
    monkeypatch.setattr(
        inkling_score_candidate, "export_records", lambda *a: [dict(score=0, score_status="scored")] * 4
    )
    output = tmp_path / "gate.json"
    runner.audit(root, checkpoint, output)
    result = json.loads(output.read_text())
    assert result["valid"] and not result["score_threshold_applied"] and result["new_model_requests"] == 0
    control = root / "replay-responses/evidence_only" / (inkling_transfer.digest("0") + ".json")
    write(control, dict(actual_input_ids=[1, 5]))
    with pytest.raises(ValueError, match="exact mapped/control inputs"):
        runner.audit(root, checkpoint, output)
    write(control, dict(actual_input_ids=[1, 4]))
    path = root / "replay-responses/mapped_replay" / control.name
    record = json.loads(path.read_text())
    record["load_receipts"][0]["rank_sha256"] = "foreign"
    write(path, record)
    with pytest.raises(ValueError, match="physical target load proof"):
        runner.audit(root, checkpoint, output)


def test_saved_gate_rechecks_evidence_before_gpu_use(tmp_path, monkeypatch):
    root = tmp_path
    write(root / "quality/plan.json", {"valid": True})
    write(root / "checkpoint/index.json", {})
    checksum = runner.sha(root / "checkpoint/index.json")
    monkeypatch.setattr(runner, "CHECKPOINT_SHA", checksum)
    write(
        root / "quality-gate.json",
        dict(
            valid=True,
            plan_sha256=runner.PLAN_SHA,
            checkpoint_sha256=checksum,
            score_threshold_applied=False,
            input_file_sha256={"plan.json": runner.sha(root / "quality/plan.json")},
        ),
    )
    config = dict(checkpoint=str(root / "checkpoint"), quality_results=str(root / "quality"))
    runner.check_saved_gate(config, root)
    write(root / "quality/plan.json", {"valid": False})
    with pytest.raises(ValueError, match="evidence changed"):
        runner.check_saved_gate(config, root)
