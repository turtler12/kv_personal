"""Paired v007 admission contracts, using temporary files and CPU-only mocks."""

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

import launch_transfer_v007_lily as launch


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def config(root, phase="train", arm="uniform"):
    if phase == "native":
        return dict(
            phase=phase,
            arm=None,
            native_attempt=None,
            checkpoint=None,
            checkpoint_sha256=None,
        )
    return dict(
        phase=phase,
        arm=arm,
        native_attempt="native-v007-lily-prerequisite-test",
        checkpoint=str(root / "runs" / launch.INITIAL_ATTEMPT / "result/best.pt"),
        checkpoint_sha256=launch.INITIAL_SHA,
    )


def completed(root, attempt):
    directory = root / "runs" / attempt
    write(directory / "supervisor-status.json", dict(stage="completed", returncode=0))
    write(directory / "result/status.json", dict(stage="complete"))
    return directory


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    root = tmp_path / "campaign"
    root.mkdir()
    payloads = {}
    cpu_commands = []

    def checkpoint(path, step, label):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(label.encode())
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        metadata = dict(step=step, dev_score=[0.25, 0.5])
        write(
            path.with_suffix(".json"),
            dict(name=path.name, sha256=sha, metadata=metadata),
        )
        payloads[str(path)] = dict(
            mode="joint",
            metadata=metadata,
            geometry={"rank": 64},
            source_revision=launch.SOURCE.rsplit("/", 1)[1],
            target_revision=launch.TARGET.rsplit("/", 1)[1],
        )
        return sha

    initial = completed(root, launch.INITIAL_ATTEMPT)
    initial_sha = checkpoint(initial / "result/best.pt", 64, "initial")
    monkeypatch.setattr(launch, "INITIAL_SHA", initial_sha)
    write(
        initial / "result/manifest.json",
        dict(args=dict(mode="joint", seed=20261016), mapper_geometry={"rank": 64}),
    )
    audit = dict(
        attempt=launch.INITIAL_ATTEMPT,
        passed_integrity_checks=True,
        training_updates_verified=128,
        cumulative_fresh_updates=256,
        both_models_frozen=True,
        final_outcomes_seen=False,
        checkpoint_receipt=dict(sha256=initial_sha),
    )
    write(root / "train-joint256-completion-audit.json", audit)
    monkeypatch.setattr(
        launch,
        "PRIOR_AUDIT_SHA",
        launch.hash_file(root / "train-joint256-completion-audit.json"),
    )
    c = config(root)
    native = completed(root, c["native_attempt"])
    write(
        native / "launch-receipt.json",
        dict(stage="supervisor-started", files=launch.FILES),
    )
    write(
        root / "native-v007-lily-prerequisite-audit.json",
        dict(
            passed=True,
            failures=[],
            development_only=True,
            transfer_validated=False,
            source_version="src-v007",
            files=launch.FILES,
            seed=20261016,
            native_attempt=c["native_attempt"],
        ),
    )

    def fake_run(command, **kwargs):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert "map_location='cpu'" in command[2]
        assert "weights_only=True" in command[2]
        cpu_commands.append(command)
        return subprocess.CompletedProcess(
            command, 0, json.dumps(payloads[command[-1]]), ""
        )

    monkeypatch.setattr(launch.subprocess, "run", fake_run)
    return SimpleNamespace(
        root=root, checkpoint=checkpoint, payloads=payloads, cpu_commands=cpu_commands
    )


def make_arm(fixture, arm):
    root = fixture.root
    c = config(root, arm=arm)
    attempt = "train-v007-lily-" + arm + "-test"
    directory = completed(root, attempt)
    write(
        root / ("v007-train-" + arm + "-intent.json"),
        dict(
            attempt=attempt,
            config=c,
            design_sha256=launch.DESIGN_SHA,
            files=launch.FILES,
        ),
    )
    write(directory / "v007-config.json", c)
    write(
        directory / "launch-receipt.json",
        dict(
            stage="supervisor-started",
            files=launch.FILES,
            worker_command=launch.paired_worker_command(root, directory, c),
        ),
    )
    manifest = dict(
        args=dict(
            launch.expected_training_args(arm),
            checkpoint=c["checkpoint"],
            root=str(root),
            output=str(directory / "result"),
        ),
        loaded_checkpoint=dict(sha256=launch.INITIAL_SHA, saved_mode="joint"),
        source_revision=launch.SOURCE.rsplit("/", 1)[1],
        target_revision=launch.TARGET.rsplit("/", 1)[1],
        mapper_geometry={"rank": 64},
        target_front=[1, 3],
    )
    write(directory / "result/manifest.json", manifest)
    (directory / "frozen-model-audit.jsonl").write_text(
        "\n".join(
            json.dumps(dict(training=False, trainable_parameters=0)) for _ in range(2)
        )
        + "\n"
    )
    rows = []
    for i in range(128):
        budget = (16384, 32768)[i % 2]
        case_id = launch.expected_case_id(20261016, budget, 188 + i // 2)
        rows.append(
            dict(
                step=i + 1,
                budget=budget,
                case_id=case_id,
                case_hash=hashlib.sha256(case_id.encode()).hexdigest(),
                loss=1.0,
                cache_loss=0.5,
                gradient_norm=0.1,
                cache_supervision=dict(
                    policy=arm,
                    sample_count=128,
                    positions=[2] * 128,
                    uniform_sample_count=128 if arm == "uniform" else 64,
                    fact_sample_count=0 if arm == "uniform" else 64,
                    duplicate_count=127,
                ),
            )
        )
    (directory / "result/training.jsonl").write_text(
        "\n".join(map(json.dumps, rows)) + "\n"
    )
    endpoint = directory / "result/step-00128.pt"
    sha = fixture.checkpoint(endpoint, 128, arm)
    return directory, endpoint, sha


def test_training_command_is_fixed_paired_design(tmp_path):
    for arm in launch.ARMS:
        c = config(tmp_path, arm=arm)
        command = launch.paired_worker_command(tmp_path, tmp_path / "attempt", c)
        assert command[4] == "train"
        for key, value in {
            "--checkpoint": c["checkpoint"],
            "--mode": "joint",
            "--steps": "128",
            "--learning-rate": "3e-6",
            "--seed": "20261016",
            "--chunk-size": "512",
            "--calibration-cases": "188",
            "--training-index-policy": "per-budget",
            "--dev-cases": "12",
            "--evaluate-every": "32",
            "--cache-supervision-policy": arm,
        }.items():
            assert command[command.index(key) + 1] == value
        assert command[command.index("--training-budgets") + 1 :][:2] == [
            "16384",
            "32768",
        ]
        assert "run_stage" not in command[3]


def test_new_native_gate_and_initial_checkpoint_payload(fixture):
    proof = launch.verify_phase(fixture.root, config(fixture.root))
    assert proof["optimizer_reset"] is True
    assert proof["optimizer_state_restored"] is False
    assert proof["initial"]["sha256"] == launch.INITIAL_SHA
    assert len(fixture.cpu_commands) == 1


@pytest.mark.parametrize(
    "key,value",
    [
        ("passed", False),
        ("source_version", "src-v006"),
        ("files", launch.FILES_V006),
        ("seed", 20261007),
        ("native_attempt", "native-v007-lily-other"),
        ("failures", ["bad"]),
        ("transfer_validated", True),
    ],
)
def test_native_audit_must_bind_v007(fixture, key, value):
    path = fixture.root / "native-v007-lily-prerequisite-audit.json"
    row = json.loads(path.read_text())
    row[key] = value
    write(path, row)
    with pytest.raises(RuntimeError, match="native prerequisite"):
        launch.verify_phase(fixture.root, config(fixture.root))
    assert not fixture.cpu_commands


@pytest.mark.parametrize(
    "kind",
    ["content", "receipt", "outside", "wrong-mode", "wrong-step", "unfinished-prior"],
)
def test_initial_checkpoint_or_prior_failure_refuses_admission(fixture, kind):
    root = fixture.root
    c = config(root)
    path = Path(c["checkpoint"])
    if kind == "content":
        path.write_bytes(b"changed")
    elif kind == "receipt":
        row = json.loads(path.with_suffix(".json").read_text())
        row["sha256"] = "a" * 64
        write(path.with_suffix(".json"), row)
    elif kind == "outside":
        c["checkpoint"] = str(root.parent / "outside.pt")
    elif kind == "wrong-mode":
        fixture.payloads[str(path)]["mode"] = "affine"
    elif kind == "wrong-step":
        fixture.payloads[str(path)]["metadata"]["step"] = 128
    else:
        write(
            root / "runs" / launch.INITIAL_ATTEMPT / "supervisor-status.json",
            dict(stage="running"),
        )
    with pytest.raises(RuntimeError):
        launch.verify_phase(root, c)


def test_both_arms_must_complete_before_fresh_dev(fixture):
    directory, endpoint, sha = make_arm(fixture, "uniform")
    c = dict(
        config(fixture.root, phase="evaluate"),
        checkpoint=str(endpoint),
        checkpoint_sha256=sha,
    )
    with pytest.raises(RuntimeError, match="required regular file"):
        launch.verify_phase(fixture.root, c)
    other, _, _ = make_arm(fixture, "fact-mixed")
    write(other / "supervisor-status.json", dict(stage="running"))
    with pytest.raises(RuntimeError, match="completed"):
        launch.verify_phase(fixture.root, c)
    write(other / "supervisor-status.json", dict(stage="completed", returncode=0))
    proof = launch.verify_phase(fixture.root, c)
    assert set(proof["pair"]) == set(launch.ARMS)
    command = launch.paired_worker_command(fixture.root, directory, c)
    assert command[4] == "evaluate"
    assert command[-7:] == [
        "--cases",
        "24",
        "--evaluation-start-index",
        "12",
        "--budgets",
        "16384",
        "32768",
    ]
    assert command[command.index("--split") + 1] == "dev"
    assert "--cache-supervision-policy" not in command


@pytest.mark.parametrize(
    "kind",
    [
        "best",
        "wrong-sha",
        "different-cases",
        "missing-row",
        "reordered-row",
        "wrong-initial",
        "wrong-policy",
        "wrong-source",
        "wrong-endpoint-step",
        "wrong-mode",
        "unfrozen",
    ],
)
def test_paired_endpoint_regressions_refuse(fixture, kind):
    first, endpoint, sha = make_arm(fixture, "uniform")
    second, other_endpoint, _ = make_arm(fixture, "fact-mixed")
    c = dict(
        config(fixture.root, phase="evaluate"),
        checkpoint=str(endpoint),
        checkpoint_sha256=sha,
    )
    if kind == "best":
        c["checkpoint"] = str(first / "result/best.pt")
    elif kind == "wrong-sha":
        c["checkpoint_sha256"] = "0" * 64
    elif kind in ("different-cases", "missing-row", "reordered-row", "wrong-policy"):
        path = second / "result/training.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if kind == "different-cases":
            rows[0]["case_hash"] = "a" * 64
        elif kind == "missing-row":
            rows.pop()
        elif kind == "reordered-row":
            rows[0], rows[1] = rows[1], rows[0]
        else:
            rows[0]["cache_supervision"]["policy"] = "uniform"
        path.write_text("\n".join(map(json.dumps, rows)) + "\n")
    elif kind == "wrong-initial":
        path = second / "result/manifest.json"
        row = json.loads(path.read_text())
        row["loaded_checkpoint"]["sha256"] = "a" * 64
        write(path, row)
    elif kind == "wrong-source":
        path = second / "launch-receipt.json"
        row = json.loads(path.read_text())
        row["files"] = launch.FILES_V006
        write(path, row)
    elif kind == "wrong-endpoint-step":
        path = other_endpoint.with_suffix(".json")
        row = json.loads(path.read_text())
        row["metadata"]["step"] = 64
        write(path, row)
    elif kind == "wrong-mode":
        fixture.payloads[str(other_endpoint)]["mode"] = "affine"
    else:
        (second / "frozen-model-audit.jsonl").write_text(
            json.dumps(dict(training=True, trainable_parameters=1))
        )
    with pytest.raises(RuntimeError):
        launch.verify_phase(fixture.root, c)


def generated(config_value):
    admission, supervisor = launch.version_sources(
        config_value, {"archive_sha256": "b" * 64}
    )
    entry = "\nprint(json.dumps(admit(sys.argv[1],sys.argv[2],sys.argv[3])))\n"
    namespace = {}
    exec(compile(admission[: -len(entry)], "<admission>", "exec"), namespace)
    compile(supervisor, "<supervisor>", "exec")
    return admission, supervisor, namespace


def test_generated_code_preserves_all_four_inherited_locks_and_related_v006(tmp_path):
    admission, supervisor, namespace = generated(config(tmp_path, phase="native"))
    tree = ast.parse(admission)
    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    import inspect

    assert ast.dump(functions["acquire_locks"]) == ast.dump(
        ast.parse(inspect.getsource(launch.base.acquire_locks)).body[0]
    )
    assert (
        "pass_fds=tuple(descriptors)" in admission
        and "pass_fds=tuple(descriptors)" in supervisor
    )
    assert "cwd=root / 'src-v007'" in supervisor
    assert (
        "/tmp/onetriangle-gpu-0.lock" in admission
        and "/tmp/onetriangle-gpu-1.lock" in admission
    )
    assert (
        "source64-resource.lock" in admission
        and "campaign-supervisor.lock" in admission
    )
    assert namespace["FILES"] == launch.FILES
    assert namespace["FILES_V006"] == launch.FILES_V006
    assert "source_version='src-v006'" in admission
    assert "not a v007 audit" in admission
    assert "verify_alignment_audit(root, FILES_V006, ALIGNMENT_SHA)" in admission
    assert "LOCK_UN" not in ast.unparse(functions["acquire_locks"])


def test_busy_gpu_fails_before_command_or_supervisor(tmp_path, monkeypatch):
    _, _, ns = generated(config(tmp_path, phase="native"))
    ns["verify_deployment"] = lambda root: None
    opened = []

    def fake_locks(paths):
        assert len(paths) == 4
        for i in range(4):
            path = tmp_path / f"lock-{i}"
            path.touch()
            opened.append(os.open(path, os.O_RDWR))
        return opened

    ns["acquire_locks"] = fake_locks

    def busy():
        raise RuntimeError("GPU compute processes present; refusing admission")

    ns["verify_empty_gpus"] = busy
    ns["worker_command"] = lambda *args: pytest.fail(
        "worker must not be constructed while busy"
    )
    monkeypatch.setattr(
        ns["subprocess"],
        "Popen",
        lambda *a, **kw: pytest.fail("must not start or kill any process"),
    )
    with pytest.raises(RuntimeError, match="compute processes"):
        ns["admit"](str(tmp_path), "native-v007-lily-prerequisite-busy", "unused")
    for fd in opened:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_gpu_uuid_check_unchanged(tmp_path):
    _, _, ns = generated(config(tmp_path, phase="native"))
    outputs = iter(["0, wrong\n1, wrong\n"])
    with pytest.raises(RuntimeError, match="identity mismatch"):
        ns["verify_empty_gpus"](lambda *a, **kw: next(outputs))


def test_remote_phase_arm_intent_blocks_duplicate(tmp_path):
    c = config(tmp_path, phase="native")
    _, _, ns = generated(c)
    ns["verify_phase"] = lambda *a: {"passed": True}
    ns["verify_alignment_audit"] = lambda *a: {"passed": True}
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    ns["worker_command"](tmp_path, first)
    with pytest.raises(FileExistsError):
        ns["worker_command"](tmp_path, second)
    intent = json.loads((tmp_path / "v007-native-prerequisite-intent.json").read_text())
    assert intent["attempt"] == "first"


def test_local_intent_blocks_ambiguous_retry_without_second_ssh(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "__file__", str(tmp_path / "operator.py"))
    monkeypatch.setattr(
        launch, "load_prepared", lambda here: {"archive_sha256": "b" * 64}
    )
    calls = []

    def timeout(*args, **kwargs):
        calls.append(args)
        raise subprocess.TimeoutExpired("ssh", 360)

    monkeypatch.setattr(launch.subprocess, "run", timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        launch.main(["native"])
    with pytest.raises(FileExistsError):
        launch.main(["native"])
    assert len(calls) == 1
    intent = json.loads(
        (
            tmp_path / "launch-transfer-v007-native-prerequisite-lily-intent.json"
        ).read_text()
    )
    assert intent["status"] == "inspect-before-retry"


def test_invalid_native_or_best_checkpoint_cli_rejected():
    with pytest.raises(SystemExit):
        launch.parse_config(["native", "--arm", "uniform"])
    with pytest.raises(SystemExit):
        launch.parse_config(
            [
                "evaluate",
                "--arm",
                "uniform",
                "--native-attempt",
                "native-v007-lily-test",
                "--checkpoint",
                "/root/best.pt",
                "--checkpoint-sha256",
                "a" * 64,
            ]
        )


def test_prepared_candidate_payload_binding(tmp_path):
    here = Path(launch.__file__).parent
    prepared = json.loads((here / "src-v007-lily-prepared.json").read_text())
    for path in (
        "src-v007-lily-prepared.json",
        "fact-supervision-v007-design-preregistered.json",
        "fact-supervision-candidate-v007/candidate-manifest.json",
        "deployment-bundles/src-v007-lily.tar.gz",
    ):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((here / path).read_bytes())
    assert launch.load_prepared(tmp_path)["files"] == launch.FILES
    altered = copy.deepcopy(prepared)
    altered["files"]["modeling.py"] = "a" * 64
    write(tmp_path / "src-v007-lily-prepared.json", altered)
    with pytest.raises(RuntimeError, match="immutable version-seven"):
        launch.load_prepared(tmp_path)


def test_cpu_preflight_cannot_be_relabelled_from_v006(tmp_path):
    here = Path(launch.__file__).parent
    for name in (
        "fact-supervision-v007-design-preregistered.json",
        "FACT-SUPERVISION-ABLATION-PLAN.md",
    ):
        (tmp_path / name).write_bytes((here / name).read_bytes())
    cpu = dict(
        passed=True,
        version="src-v007",
        files=launch.FILES,
        source=launch.SOURCE,
        target=launch.TARGET,
        gpu_work_performed=False,
        weights_loaded=False,
    )
    write(tmp_path / "transfer-v007-lily-cpu-preflight.json", cpu)
    assert (
        launch.verify_common(tmp_path)["initial_checkpoint_sha256"]
        == launch.INITIAL_SHA
    )
    cpu["version"] = "src-v006"
    write(tmp_path / "transfer-v007-lily-cpu-preflight.json", cpu)
    with pytest.raises(RuntimeError, match="preflight"):
        launch.verify_common(tmp_path)
