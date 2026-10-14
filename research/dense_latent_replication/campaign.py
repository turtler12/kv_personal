"""Durably supervise the six directed Dense Latent Qwen training runs.

This module is intentionally sequential and fail-closed.  Every pair is
launched through the repository's shared ``gpu_job.py`` lock wrapper, and a
failed or unverifiable pair stops the campaign without retrying or selecting a
different GPU.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any


SCHEMA = "dense-latent-six-direction-campaign.v1"
MODEL_IDS = {
    "4": "Qwen/Qwen3-4B",
    "8": "Qwen/Qwen3-8B",
    "14": "Qwen/Qwen3-14B",
}
DEFAULT_PAIRS = (("8", "4"), ("4", "8"), ("4", "14"),
                 ("8", "14"), ("14", "4"), ("14", "8"))


class CampaignError(RuntimeError):
    """A fail-closed campaign validation or child-process failure."""


@dataclass(frozen=True)
class CampaignConfig:
    models: Path
    data: Path
    output: Path
    gpu_job: Path
    python: Path
    gpu: int
    max_hours_per_pair: float
    pairs: tuple[tuple[str, str], ...]
    resume: bool = False
    engineering: bool = False
    phase1_steps: int | None = None
    phase2_steps: int | None = None
    eval_limit_per_task: int | None = None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def append_jsonl(path: Path, value: Any) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")


def parse_pairs(value: str) -> tuple[tuple[str, str], ...]:
    if value.strip().casefold() in {"all", "allsix", "six"}:
        return DEFAULT_PAIRS
    result: list[tuple[str, str]] = []
    for item in value.split(","):
        pieces = item.strip().split(":")
        if len(pieces) != 2 or any(piece not in MODEL_IDS for piece in pieces):
            raise argparse.ArgumentTypeError(
                "pairs must be 'all' or comma-separated source:target sizes from 4,8,14"
            )
        pair = (pieces[0], pieces[1])
        if pair[0] == pair[1]:
            raise argparse.ArgumentTypeError("source and target sizes must differ")
        if pair in result:
            raise argparse.ArgumentTypeError(f"duplicate pair: {item}")
        result.append(pair)
    if not result:
        raise argparse.ArgumentTypeError("at least one pair is required")
    return tuple(result)


def _resolved_file(path: Path, name: str) -> Path:
    try:
        result = path.expanduser().resolve(strict=True)
    except FileNotFoundError as exc:
        raise CampaignError(f"{name} does not exist: {path}") from exc
    if not result.is_file():
        raise CampaignError(f"{name} must be a file: {result}")
    return result


def _invoked_executable(path: Path, name: str) -> Path:
    """Validate an executable while preserving its absolute symlink path."""
    result = path.expanduser()
    if not result.is_absolute():
        result = Path.cwd() / result
    # exists/is_file intentionally follow the link for validation, but unlike
    # resolve() the returned path retains a venv's runtime/bin/python symlink.
    if not result.exists() or not result.is_file():
        raise CampaignError(f"{name} must be an existing file: {result}")
    if not os.access(result, os.X_OK):
        raise CampaignError(f"{name} is not executable: {result}")
    return result


def _resolved_directory(path: Path, name: str) -> Path:
    try:
        result = path.expanduser().resolve(strict=True)
    except FileNotFoundError as exc:
        raise CampaignError(f"{name} does not exist: {path}") from exc
    if not result.is_dir():
        raise CampaignError(f"{name} must be a directory: {result}")
    return result


def normalized(config: CampaignConfig) -> CampaignConfig:
    if config.gpu < 0 or config.max_hours_per_pair <= 0:
        raise CampaignError("GPU must be non-negative and max hours must be positive")
    if not config.pairs:
        raise CampaignError("campaign requires at least one pair")
    for source, target in config.pairs:
        if source not in MODEL_IDS or target not in MODEL_IDS or source == target:
            raise CampaignError(f"invalid pair {source}:{target}")
    if not config.engineering and any(
        value is not None
        for value in (config.phase1_steps, config.phase2_steps, config.eval_limit_per_task)
    ):
        raise CampaignError("reduced steps/evaluation require --engineering")
    if config.engineering:
        for name, value in (
            ("phase1_steps", config.phase1_steps),
            ("phase2_steps", config.phase2_steps),
            ("eval_limit_per_task", config.eval_limit_per_task),
        ):
            if value is not None and value <= 0:
                raise CampaignError(f"{name} must be positive")
    models = _resolved_file(config.models, "models manifest")
    try:
        model_records = json.loads(models.read_text())
    except json.JSONDecodeError as exc:
        raise CampaignError(f"models manifest is invalid JSON: {models}") from exc
    for size in {size for pair in config.pairs for size in pair}:
        model_id = MODEL_IDS[size]
        record = model_records.get(model_id) if isinstance(model_records, dict) else None
        if not isinstance(record, dict) or not record.get("revision") or not record.get("path"):
            raise CampaignError(f"models manifest lacks pinned revision/path for {model_id}")
        checkpoint = _resolved_directory(Path(str(record["path"])), f"checkpoint for {model_id}")
        if checkpoint.name != str(record["revision"]):
            raise CampaignError(
                f"checkpoint path for {model_id} does not end in revision {record['revision']!r}"
            )
    data = _resolved_directory(config.data, "data directory")
    _resolved_file(data / "manifest.json", "data manifest")
    gpu_job = _resolved_file(config.gpu_job, "GPU job wrapper")
    python = _invoked_executable(config.python, "Python executable")
    output = config.output.expanduser().resolve()
    return CampaignConfig(
        **{
            **config.__dict__,
            "models": models,
            "data": data,
            "output": output,
            "gpu_job": gpu_job,
            "python": python,
        }
    )


def campaign_manifest(config: CampaignConfig) -> dict[str, Any]:
    source_dir = Path(__file__).resolve().parent
    source_hashes = {
        path.name: sha256(path) for path in sorted(source_dir.glob("*.py"))
    }
    return {
        "schema": SCHEMA,
        "models": {"path": str(config.models), "sha256": sha256(config.models)},
        "data": {
            "path": str(config.data),
            "manifest_sha256": sha256(config.data / "manifest.json"),
        },
        "gpu_job": {"path": str(config.gpu_job), "sha256": sha256(config.gpu_job)},
        "python": str(config.python),
        "gpu": config.gpu,
        "max_hours_per_pair": config.max_hours_per_pair,
        "pairs": [list(pair) for pair in config.pairs],
        "engineering": config.engineering,
        "phase1_steps": config.phase1_steps,
        "phase2_steps": config.phase2_steps,
        "eval_limit_per_task": config.eval_limit_per_task,
        "source_sha256": source_hashes,
    }


def prepare_campaign(config: CampaignConfig) -> dict[str, Any]:
    config.output.mkdir(parents=True, exist_ok=True)
    manifest = campaign_manifest(config)
    path = config.output / "campaign-manifest.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if not config.resume:
            raise CampaignError("existing campaign requires --resume")
        if previous != manifest:
            raise CampaignError("resume requires an identical campaign manifest")
    else:
        if config.resume:
            raise CampaignError("cannot resume a campaign without its manifest")
        write_json(path, manifest)
    return manifest


def pair_name(pair: tuple[str, str]) -> str:
    return f"qwen3-{pair[0]}b-to-{pair[1]}b"


def completion_state(pair_output: Path, *, engineering: bool) -> str:
    """Return ``complete``, ``incomplete``, or ``invalid`` for a pair output."""
    progress_path = pair_output / "progress.json"
    evaluation_path = pair_output / "evaluation.json"
    if not progress_path.exists() and not evaluation_path.exists():
        return "incomplete"
    try:
        progress = json.loads(progress_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return "invalid"
    if progress.get("phase") != "complete":
        return "incomplete"
    try:
        evaluation = json.loads(evaluation_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return "invalid"
    if evaluation.get("engineering") is not engineering:
        return "invalid"
    if not engineering and evaluation.get("engineering") is not False:
        return "invalid"
    if not isinstance(evaluation.get("results"), dict) or not evaluation["results"]:
        return "invalid"
    return "complete"


def next_lease_dir(output: Path, name: str) -> Path:
    lease_root = output / "leases"
    lease_root.mkdir(parents=True, exist_ok=True)
    attempts = []
    prefix = name + "-attempt-"
    for path in lease_root.glob(prefix + "*"):
        try:
            attempts.append(int(path.name.removeprefix(prefix)))
        except ValueError:
            continue
    attempt = max(attempts, default=0) + 1
    result = lease_root / f"{prefix}{attempt:04d}"
    result.mkdir()
    return result


def training_command(
    config: CampaignConfig,
    pair: tuple[str, str],
    pair_output: Path,
    *,
    resume_pair: bool,
) -> list[str]:
    command = [
        str(config.python),
        "-m",
        "dense_latent_replication.train",
        "--models",
        str(config.models),
        "--data",
        str(config.data),
        "--output",
        str(pair_output),
        "--source",
        MODEL_IDS[pair[0]],
        "--target",
        MODEL_IDS[pair[1]],
        "--device",
        "cuda:0",
    ]
    if resume_pair:
        command.append("--resume")
    if config.engineering:
        command.append("--engineering")
        if config.phase1_steps is not None:
            command.extend(("--phase1-steps", str(config.phase1_steps)))
        if config.phase2_steps is not None:
            command.extend(("--phase2-steps", str(config.phase2_steps)))
        if config.eval_limit_per_task is not None:
            command.extend(("--eval-limit-per-task", str(config.eval_limit_per_task)))
    return command


def wrapper_command(config: CampaignConfig, lease: Path, training: list[str]) -> list[str]:
    return [
        str(config.python),
        str(config.gpu_job),
        "--gpus",
        str(config.gpu),
        "--run-dir",
        str(lease),
        "--max-hours",
        str(config.max_hours_per_pair),
        "--",
        *training,
    ]


def run_campaign(config: CampaignConfig) -> None:
    config = normalized(config)
    manifest = prepare_campaign(config)
    status_path = config.output / "campaign-status.json"
    events_path = config.output / "campaign-events.jsonl"
    child: subprocess.Popen[Any] | None = None
    termination_signal: int | None = None

    def status(phase: str, **values: Any) -> None:
        row = {
            "schema": SCHEMA,
            "phase": phase,
            "time": time.time(),
            "pid": os.getpid(),
            **values,
        }
        write_json(status_path, row)
        append_jsonl(events_path, row)

    previous_handlers = {
        signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)
    }

    def terminate(signum: int, _frame: Any) -> None:
        nonlocal termination_signal
        termination_signal = signum
        status("termination-requested", signal=signum, child_pid=child.pid if child else None)
        if child is not None and child.poll() is None:
            child.terminate()

    for signum in previous_handlers:
        signal.signal(signum, terminate)
    try:
        status("campaign-started", manifest=manifest)
        pair_root = config.output / "pairs"
        pair_root.mkdir(exist_ok=True)
        for index, pair in enumerate(config.pairs):
            if termination_signal is not None:
                raise CampaignError(f"campaign terminated by signal {termination_signal}")
            name = pair_name(pair)
            pair_output = pair_root / name
            state = completion_state(pair_output, engineering=config.engineering)
            if state == "complete":
                status("pair-skipped-complete", pair=name, index=index)
                continue
            if state == "invalid":
                raise CampaignError(f"pair has invalid completion artifacts: {name}")
            resume_pair = (pair_output / "latest.pt").is_file()
            if pair_output.exists() and any(pair_output.iterdir()) and not resume_pair:
                raise CampaignError(
                    f"incomplete pair has no resumable latest.pt; refusing retry: {name}"
                )
            pair_output.mkdir(parents=True, exist_ok=True)
            lease = next_lease_dir(config.output, name)
            training = training_command(config, pair, pair_output, resume_pair=resume_pair)
            command = wrapper_command(config, lease, training)
            status(
                "pair-launching",
                pair=name,
                index=index,
                lease=str(lease),
                resume_pair=resume_pair,
                command=command,
                training_command=training,
            )
            child = subprocess.Popen(command)
            status("pair-running", pair=name, index=index, child_pid=child.pid, command=command)
            code = child.wait()
            child = None
            if termination_signal is not None:
                raise CampaignError(f"campaign terminated by signal {termination_signal}")
            if code != 0:
                status("pair-failed", pair=name, index=index, exit_code=code, lease=str(lease))
                raise CampaignError(f"pair {name} failed with exit code {code}")
            if completion_state(pair_output, engineering=config.engineering) != "complete":
                status("pair-unverifiable", pair=name, index=index, lease=str(lease))
                raise CampaignError(f"pair {name} exited zero without valid completion artifacts")
            status("pair-complete", pair=name, index=index, lease=str(lease))
        status("complete", pairs=[pair_name(pair) for pair in config.pairs])
    except BaseException as error:
        status("failed", error=repr(error))
        raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--models", type=Path, required=True)
    result.add_argument("--data", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--gpu-job", type=Path, required=True)
    result.add_argument("--gpu", type=int, default=3)
    result.add_argument("--python", type=Path, default=Path(sys.executable))
    result.add_argument("--max-hours-per-pair", type=float, required=True)
    result.add_argument("--pairs", type=parse_pairs, default=DEFAULT_PAIRS)
    result.add_argument("--resume", action="store_true")
    result.add_argument("--engineering", action="store_true")
    result.add_argument("--phase1-steps", type=int)
    result.add_argument("--phase2-steps", type=int)
    result.add_argument("--eval-limit-per-task", type=int)
    return result


def main() -> None:
    args = parser().parse_args()
    config = CampaignConfig(
        models=args.models,
        data=args.data,
        output=args.output,
        gpu_job=args.gpu_job,
        python=args.python,
        gpu=args.gpu,
        max_hours_per_pair=args.max_hours_per_pair,
        pairs=args.pairs,
        resume=args.resume,
        engineering=args.engineering,
        phase1_steps=args.phase1_steps,
        phase2_steps=args.phase2_steps,
        eval_limit_per_task=args.eval_limit_per_task,
    )
    try:
        run_campaign(config)
    except CampaignError as error:
        print(f"campaign failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
