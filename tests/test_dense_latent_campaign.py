from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from dense_latent_replication import campaign


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    models = tmp_path / "models.json"
    checkpoint_root = tmp_path / "models"
    for size in (4, 8, 14):
        (checkpoint_root / str(size)).mkdir(parents=True)
    models.write_text(json.dumps({
        f"Qwen/Qwen3-{size}B": {
            "revision": str(size),
            "path": str(checkpoint_root / str(size)),
        }
        for size in (4, 8, 14)
    }))
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text(json.dumps({"schema": "test-data-v1"}))
    gpu_job = tmp_path / "gpu_job.py"
    gpu_job.write_text("raise RuntimeError('test wrapper must never execute')\n")
    return models, data, gpu_job


def _config(
    tmp_path: Path,
    *,
    pairs: tuple[tuple[str, str], ...] = (("8", "4"),),
    resume: bool = False,
    engineering: bool = False,
) -> campaign.CampaignConfig:
    models, data, gpu_job = _inputs(tmp_path)
    return campaign.CampaignConfig(
        models=models,
        data=data,
        output=tmp_path / "campaign",
        gpu_job=gpu_job,
        python=Path(sys.executable),
        gpu=3,
        max_hours_per_pair=72.0,
        pairs=pairs,
        resume=resume,
        engineering=engineering,
        phase1_steps=2 if engineering else None,
        phase2_steps=2 if engineering else None,
        eval_limit_per_task=1 if engineering else None,
    )


def _complete(pair_output: Path, *, engineering: bool = False) -> None:
    pair_output.mkdir(parents=True, exist_ok=True)
    (pair_output / "progress.json").write_text(
        json.dumps({"phase": "complete", "engineering": engineering})
    )
    (pair_output / "evaluation.json").write_text(
        json.dumps({"engineering": engineering, "results": {"gsm8k": {}}})
    )


class FakeProcess:
    def __init__(self, command: list[str], factory: "ProcessFactory", code: int) -> None:
        self.command = command
        self.factory = factory
        self.code = code
        self.pid = 9000 + len(factory.commands)
        self.waited = False
        self.terminated = False

    def wait(self) -> int:
        self.waited = True
        if self.code == 0 and self.factory.write_completion:
            separator = self.command.index("--")
            training = self.command[separator + 1 :]
            output = Path(training[training.index("--output") + 1])
            _complete(output, engineering="--engineering" in training)
        return self.code

    def poll(self) -> int | None:
        return self.code if self.waited else None

    def terminate(self) -> None:
        self.terminated = True


class ProcessFactory:
    def __init__(self, codes: list[int], *, write_completion: bool = True) -> None:
        self.codes = iter(codes)
        self.write_completion = write_completion
        self.commands: list[list[str]] = []

    def __call__(self, command: list[str]) -> FakeProcess:
        self.commands.append(command)
        return FakeProcess(command, self, next(self.codes))


def test_default_pair_order_starts_with_8_to_4_and_parses_subset() -> None:
    assert campaign.DEFAULT_PAIRS[0] == ("8", "4")
    assert campaign.parse_pairs("8:4,14:8") == (("8", "4"), ("14", "8"))
    assert campaign.parse_pairs("all") == campaign.DEFAULT_PAIRS
    with pytest.raises(Exception, match="source and target"):
        campaign.parse_pairs("8:8")


def test_campaign_launches_exact_lock_wrapper_and_training_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    factory = ProcessFactory([0])
    monkeypatch.setattr(campaign.subprocess, "Popen", factory)
    campaign.run_campaign(config)

    assert len(factory.commands) == 1
    command = factory.commands[0]
    assert command[:4] == [
        str(Path(sys.executable).absolute()),
        str(config.gpu_job.resolve()),
        "--gpus",
        "3",
    ]
    assert "--max-hours" in command and "72.0" in command
    separator = command.index("--")
    training = command[separator + 1 :]
    assert training[:3] == [
        str(Path(sys.executable).absolute()),
        "-m",
        "dense_latent_replication.train",
    ]
    assert training[training.index("--source") + 1] == "Qwen/Qwen3-8B"
    assert training[training.index("--target") + 1] == "Qwen/Qwen3-4B"
    assert training[training.index("--device") + 1] == "cuda:0"
    assert "--resume" not in training
    status = json.loads((config.output / "campaign-status.json").read_text())
    assert status["phase"] == "complete"
    events = [json.loads(line) for line in (config.output / "campaign-events.jsonl").read_text().splitlines()]
    assert any(row["phase"] == "pair-running" and row["child_pid"] for row in events)
    assert any(row.get("command") == command for row in events)


def test_venv_python_symlink_is_preserved_in_wrapper_and_training_commands(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    venv_python = tmp_path / "runtime" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.symlink_to(Path(sys.executable))
    config = campaign.CampaignConfig(**{**config.__dict__, "python": venv_python})

    normalized = campaign.normalized(config)
    assert normalized.python == venv_python.absolute()
    assert normalized.python != venv_python.resolve()
    pair_output = normalized.output / "pairs" / campaign.pair_name(("8", "4"))
    training = campaign.training_command(
        normalized, ("8", "4"), pair_output, resume_pair=False
    )
    wrapper = campaign.wrapper_command(normalized, normalized.output / "lease", training)
    assert training[0] == str(venv_python.absolute())
    assert wrapper[0] == str(venv_python.absolute())
    assert wrapper[wrapper.index("--") + 1] == str(venv_python.absolute())


def test_completed_pair_is_skipped_and_checkpointed_incomplete_pair_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, pairs=(("8", "4"), ("4", "8")))
    first = config.output / "pairs" / campaign.pair_name(("8", "4"))
    _complete(first)
    second = config.output / "pairs" / campaign.pair_name(("4", "8"))
    second.mkdir(parents=True)
    (second / "latest.pt").write_bytes(b"checkpoint")
    (second / "progress.json").write_text(
        json.dumps({"phase": "phase2", "step": 37})
    )
    old_lease = config.output / "leases" / f"{campaign.pair_name(('4', '8'))}-attempt-0001"
    old_lease.mkdir(parents=True)
    factory = ProcessFactory([0])
    monkeypatch.setattr(campaign.subprocess, "Popen", factory)

    campaign.run_campaign(config)

    assert len(factory.commands) == 1
    assert "--resume" in factory.commands[0]
    assert any("attempt-0002" in value for value in factory.commands[0])
    events = [json.loads(line) for line in (config.output / "campaign-events.jsonl").read_text().splitlines()]
    assert any(row["phase"] == "pair-skipped-complete" for row in events)


def test_first_failure_stops_campaign_without_retry_or_second_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, pairs=(("8", "4"), ("4", "8")))
    factory = ProcessFactory([9], write_completion=False)
    monkeypatch.setattr(campaign.subprocess, "Popen", factory)
    with pytest.raises(campaign.CampaignError, match="exit code 9"):
        campaign.run_campaign(config)
    assert len(factory.commands) == 1
    status = json.loads((config.output / "campaign-status.json").read_text())
    assert status["phase"] == "failed"
    assert "exit code 9" in status["error"]


def test_zero_exit_without_scientific_completion_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    factory = ProcessFactory([0], write_completion=False)
    monkeypatch.setattr(campaign.subprocess, "Popen", factory)
    with pytest.raises(campaign.CampaignError, match="without valid completion"):
        campaign.run_campaign(config)


def test_resume_requires_identical_manifest_and_rejects_uncheckpointed_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    pair_output = config.output / "pairs" / campaign.pair_name(("8", "4"))
    _complete(pair_output)
    monkeypatch.setattr(campaign.subprocess, "Popen", ProcessFactory([]))
    campaign.run_campaign(config)

    changed = campaign.CampaignConfig(
        **{**config.__dict__, "resume": True, "max_hours_per_pair": 73.0}
    )
    with pytest.raises(campaign.CampaignError, match="identical campaign manifest"):
        campaign.run_campaign(changed)

    # Restore identical resume settings, but make the completed artifacts
    # incomplete without supplying latest.pt. The supervisor must not retry.
    (pair_output / "evaluation.json").unlink()
    (pair_output / "progress.json").unlink()
    (pair_output / "events.jsonl").write_text("{}\n")
    resumed = campaign.CampaignConfig(**{**config.__dict__, "resume": True})
    with pytest.raises(campaign.CampaignError, match="no resumable latest.pt"):
        campaign.run_campaign(resumed)


def test_engineering_flags_are_explicit_and_scientific_skip_rejects_engineering_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, engineering=True)
    factory = ProcessFactory([0])
    monkeypatch.setattr(campaign.subprocess, "Popen", factory)
    campaign.run_campaign(config)
    training = factory.commands[0][factory.commands[0].index("--") + 1 :]
    assert "--engineering" in training
    assert training[training.index("--phase1-steps") + 1] == "2"
    assert training[training.index("--phase2-steps") + 1] == "2"
    assert training[training.index("--eval-limit-per-task") + 1] == "1"

    pair_output = config.output / "pairs" / campaign.pair_name(("8", "4"))
    assert campaign.completion_state(pair_output, engineering=True) == "complete"
    assert campaign.completion_state(pair_output, engineering=False) == "invalid"
