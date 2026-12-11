"""Process ownership and CLI contracts for the on-host staged supervisor."""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import inkling_full_answer_job as job


@pytest.fixture
def args(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "prompts.jsonl").write_text("{}\n")
    manifest = dict(format="inkling-full-answer-data-v1", complete=True, data_file="prompts.jsonl",
                    data_sha256=job.sha(data / "prompts.jsonl"), models={"mini": {"revision": "mini-pin"},
                    "small": {"revision": "small-pin"}}, split=dict(pilot=256, train=1536, heldout=120))
    (data / "manifest.json").write_text(json.dumps(manifest))
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "index.json").write_text("{}")
    config = tmp_path / "engine.json"
    config.write_text("{}")
    values = ["--root", str(tmp_path / "job"), "--data", str(data / "manifest.json"), "--parent", str(parent),
              "--small", str(tmp_path / "Small"), "--mini", str(tmp_path / "Mini"),
              "--vllm-python", sys.executable, "--hf-python", sys.executable, "--engine-config", str(config),
              "--phase", "canary", "--hf-source", str(tmp_path / "transformers")]
    result = job.parser().parse_args(values)
    result.directory = tmp_path / "ipc"
    for name in ("cache_utils.py", "core_model_loading.py", "conversion_mapping.py",
                 "models/inkling2/modeling_inkling2.py", "models/inkling2/configuration_inkling2.py"):
        source = result.hf_source / "src" / "transformers" / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("# fixture source pin\n")
    return result


@pytest.mark.parametrize("phase,steps,batch,every,generated", [("canary", 1, 1, 1, 4), ("pilot", 160, 8, 32, 128),
                                                               ("full", 640, 8, 32, 128)])
def test_command_contracts_and_budget_defaults(args, phase, steps, batch, every, generated):
    args.phase = phase
    manifest = json.loads(args.data.read_text())
    plan = job.commands(args, manifest)
    donor = plan["donor"]
    assert donor[donor.index("--batch-tokens") + 1] == "8192"
    assert int(donor[donor.index("--kv-bytes") + 1]) == 8 * 1024**3
    train = plan["train"]
    assert train[train.index("--steps") + 1] == str(steps)
    assert train[train.index("--batch") + 1] == str(batch)
    assert train[train.index("--eval-every") + 1] == str(every)
    assert train[train.index("--generation-tokens") + 1] == str(generated)
    for stage in ("answers", "features", "assemble", "donor"):
        assert plan[stage][plan[stage].index("--engine-config") + 1] == str(args.engine_config)
    for stage in ("assemble", "train"):
        assert plan[stage][plan[stage].index("--receiver-devices") + 1] == args.receiver_devices
        assert plan[stage][plan[stage].index("--expert-storage") + 1] == "device"
    assert str(args.root / "prepared") in plan["answers"]
    # Ask each actual parser for help, with no model load or CUDA work.
    for stage in ("answers", "assemble", "train", "donor"):
        command = plan[stage]
        position = 4 if stage != "train" else 3
        help_text = subprocess.check_output(command[:position] + ["--help"], cwd=args.repo, text=True)
        for option in command[position:]:
            if option.startswith("--"):
                assert option in help_text


def test_native_hf_source_does_not_leak_into_vllm(args):
    vllm = job.environment(args, donor=True)
    hf = job.environment(args, hf=True)
    assert str(args.hf_source / "src") not in vllm["PYTHONPATH"]
    assert hf["PYTHONPATH"].split(os.pathsep)[0] == str(args.hf_source / "src")
    assert vllm["INKLING_DONOR_VISITS"] == "6"


def test_python_virtualenv_symlink_is_preserved(args, tmp_path):
    executable = tmp_path / "venv" / "bin" / "python"
    executable.parent.mkdir(parents=True)
    executable.symlink_to(sys.executable)
    args.hf_python = executable
    assert job.normalize(args).hf_python == executable
    assert args.hf_python != executable.resolve()


@pytest.mark.parametrize("failure", [None, "features", "assemble"])
def test_stage_order_and_donor_cleanup_on_failure(args, monkeypatch, failure):
    events = []

    class FakeProcesses:
        def __init__(self, *a, **kw):
            pass

        def start(self, name, command, env):
            events.append(("start", name))
            return SimpleNamespace(pid=123)

        def stop(self, proc):
            assert proc.pid == 123
            events.append(("stop", "donor"))

        def run(self, name, command, env):
            events.append(("run", name))
            if name == failure:
                raise RuntimeError("test stage failed")

        def close(self):
            events.append(("close", "all-owned"))

    monkeypatch.setattr(job, "Processes", FakeProcesses)
    monkeypatch.setattr(job, "port_available", lambda port: None)
    monkeypatch.setattr(job, "ready", lambda *a: {"role": "mini"})
    if failure:
        with pytest.raises(RuntimeError, match="test stage"):
            job.execute(args)
    else:
        job.execute(args)
    assert events[:4] == [("run", "answers"), ("start", "donor"), ("run", "features"), ("stop", "donor")]
    assert events[-1] == ("close", "all-owned")
    assert ("run", "train") in events if failure is None else ("run", "train") not in events
    status = json.loads((args.root / "canary-status.json").read_text())
    assert status["status"] == ("failed" if failure else "complete")


def test_occupied_port_is_left_untouched():
    with socket.socket() as existing:
        existing.bind(("127.0.0.1", 0))
        existing.listen()
        with pytest.raises(RuntimeError, match="left untouched"):
            job.port_available(existing.getsockname()[1])
        assert existing.fileno() >= 0


def test_owned_group_cleanup_and_reject_foreign_process(args):
    args.root.mkdir()
    (args.root / "logs").mkdir()
    manager = job.Processes(args.root, args.repo, term_timeout=2)
    foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"], start_new_session=True)
    try:
        with pytest.raises(ValueError, match="did not start"):
            manager.stop(foreign)
        proc = manager.start("donor", [sys.executable, "-c", "import time; time.sleep(20)"], dict(os.environ))
        manager.close()
        assert proc.poll() is not None and foreign.poll() is None
        assert not manager.owned
    finally:
        foreign.terminate()
        foreign.wait(timeout=3)


def test_dry_run_has_no_process_or_output_side_effect(args, capsys):
    args.dry_run = True
    job.execute(args)
    printed = json.loads(capsys.readouterr().out)
    assert printed["cohort"] == {"train": 1, "validation": 1}
    assert not args.root.exists()


def test_full_job_automatically_runs_and_reuses_canary(args, monkeypatch):
    args.phase = "full"
    runs = []

    class FakeProcesses:
        def __init__(self, *a, **kw):
            pass

        def start(self, *a):
            return SimpleNamespace(pid=123)

        def stop(self, proc):
            pass

        def close(self):
            pass

        def run(self, name, command, env):
            runs.append((name, command))
            if name == "train":
                output = Path(command[command.index("--output") + 1])
                output.mkdir(parents=True)
                job.write(output / "complete.json", {"complete": True})
                job.write(output / "native-parity.json", dict(format="inkling-native-cache-parity-v2", passed=True, tokens=8, max_absolute_error=0.0, kl=0.0,
                                                               argmax_agreement=1.0))
                job.write(output / "gradient-check.json", dict(full_vocabulary=True, parameters=131328,
                                                                gradient_norms={"b": [[0.1, 0.2]] * 8}))

    monkeypatch.setattr(job, "Processes", FakeProcesses)
    monkeypatch.setattr(job, "port_available", lambda port: None)
    monkeypatch.setattr(job, "ready", lambda *a: {"role": "mini"})
    job.execute(args)
    assert [name for name, _ in runs] == ["answers", "features", "assemble", "train"] * 2
    training = [command for name, command in runs if name == "train"]
    assert [cmd[cmd.index("--steps") + 1] for cmd in training] == ["1", "640"]
    answers = [command for name, command in runs if name == "answers"]
    assert all(cmd[cmd.index("--batch") + 1] == "8" for cmd in answers)
    assert len({cmd[cmd.index("--output") + 1] for cmd in answers}) == 1
    spec = json.loads((args.root / "full-job.json").read_text())
    assert job.canary_complete(args.root, spec)
    gradient = args.root / "train" / "canary" / "gradient-check.json"
    broken = json.loads(gradient.read_text())
    broken["gradient_norms"]["b"][0][0] = 0
    job.write(gradient, broken)
    assert not job.canary_complete(args.root, spec)
