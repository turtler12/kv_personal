"""Run one admitted GPU stage without replaying earlier campaign phases."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import traceback
from typing import Any, Callable, Sequence


SHARED_LOCK = Path("/home/ubuntu/cross-family-scale72-20261003/h100-campaign.lock")
PHASES = ("train", "evaluate", "evaluate-natural", "natural-native")
DEVICE_PAIRS = ("0,1", "2,3")


class StageFailure(RuntimeError):
    """Raised when admission or the owned stage process fails."""


@dataclass(frozen=True)
class StageConfig:
    root: Path
    source_version: str
    attempt_name: str
    phase: str
    devices: str
    checkpoint: Path | None = None
    mode: str = "affine"
    natural_bundle: Path | None = None
    steps: int = 256
    learning_rate: float = 1e-4
    split: str = "dev"
    count: int = 64
    budgets: tuple[int, ...] = (16_384, 32_768)
    training_budgets: tuple[int, ...] | None = None
    training_index_policy: str | None = None
    seed: int = 20261007


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _inside(root: Path, candidate: Path, label: str) -> Path:
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise StageFailure(f"{label} must remain inside dedicated root {root}") from exc
    return resolved


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_source(root: Path, source_version: str) -> Path:
    """Verify the immutable deployed source manifest before command construction."""

    if not re.fullmatch(r"src-v\d{3,}", source_version):
        raise StageFailure("source-version must match src-vNNN")
    declared_source = root / source_version
    if declared_source.is_symlink():
        raise StageFailure(f"source version cannot be a symlink: {declared_source}")
    source = _inside(root, declared_source, "source version")
    if not source.is_dir():
        raise StageFailure(f"source version is not an immutable directory: {source}")
    manifest_path = source / "deployment.json"
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise StageFailure("source version lacks a valid deployment.json") from exc
    if manifest.get("version") != source_version:
        raise StageFailure("deployment manifest version does not match source-version")
    files = manifest.get("files")
    if not isinstance(files, dict) or "experiment.py" not in files:
        raise StageFailure("deployment manifest does not bind experiment.py")
    for filename, expected in files.items():
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise StageFailure(f"unsafe deployed filename: {filename!r}")
        path = source / filename
        if not path.is_file() or _sha256(path) != expected:
            raise StageFailure(f"immutable source verification failed: {filename}")
    return source


def validate_config(config: StageConfig) -> tuple[Path, Path, Path]:
    root = config.root.resolve()
    if not root.is_dir() or config.root.is_symlink():
        raise StageFailure("root must be an existing dedicated non-symlink directory")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", config.attempt_name):
        raise StageFailure("attempt-name must be a safe unique path component")
    if config.phase not in PHASES:
        raise StageFailure(f"phase must be one of {PHASES}")
    if config.devices not in DEVICE_PAIRS:
        raise StageFailure("devices must be exactly 0,1 or 2,3")
    if config.mode not in {"affine", "residual", "joint"}:
        raise StageFailure("mode must be affine, residual, or joint")
    if config.split not in {"dev", "final"}:
        raise StageFailure("split must be dev or final")
    if config.steps <= 0 or config.learning_rate <= 0 or config.count <= 0:
        raise StageFailure("steps, learning rate, and count must be positive")
    if config.seed < 0 or not config.budgets or any(value <= 0 for value in config.budgets):
        raise StageFailure("seed must be non-negative and budgets must be positive")
    if config.training_budgets is not None:
        if config.phase != "train":
            raise StageFailure("training-budgets may be set only for the train phase")
        if not config.training_budgets or any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in config.training_budgets
        ):
            raise StageFailure("training-budgets must contain positive integers")
    if config.training_index_policy is not None:
        if config.phase != "train":
            raise StageFailure("training-index-policy may be set only for the train phase")
        if config.training_index_policy not in {"sequential", "per-budget"}:
            raise StageFailure("training-index-policy must be sequential or per-budget")
    if config.phase in {"train", "evaluate", "evaluate-natural"} and config.checkpoint is None:
        raise StageFailure(f"{config.phase} requires --checkpoint")
    if config.phase in {"evaluate-natural", "natural-native"} and config.natural_bundle is None:
        raise StageFailure(f"{config.phase} requires --natural-bundle")

    try:
        bootstrap = json.loads((root / "bootstrap.json").read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise StageFailure("dedicated runtime bootstrap receipt is unavailable") from exc
    if bootstrap.get("status") != "complete":
        raise StageFailure("isolated runtime bootstrap has not completed")
    python = root / "runtime/bin/python"
    if not python.is_file():
        raise StageFailure("isolated runtime python is missing")
    source = validate_source(root, config.source_version)
    for label, path in (("checkpoint", config.checkpoint), ("natural bundle", config.natural_bundle)):
        if path is not None:
            resolved = _inside(root, path, label)
            if not resolved.exists():
                raise StageFailure(f"{label} does not exist: {resolved}")
            if label == "checkpoint" and not resolved.is_file():
                raise StageFailure("checkpoint must be a file")
            if label == "natural bundle" and not resolved.is_dir():
                raise StageFailure("natural bundle must be a directory")
    attempt = _inside(root, root / "runs/stages" / config.attempt_name, "attempt output")
    return root, source, attempt


def build_command(config: StageConfig, root: Path, source: Path, attempt: Path) -> list[str]:
    command = [
        str(root / "runtime/bin/python"),
        "-u",
        str(source / "experiment.py"),
        config.phase,
        "--root",
        str(root),
        "--output",
        str(attempt / "result"),
        "--mode",
        config.mode,
        "--steps",
        str(config.steps),
        "--learning-rate",
        str(config.learning_rate),
        "--split",
        config.split,
        "--cases",
        str(config.count),
        "--budgets",
        *(str(value) for value in config.budgets),
        "--seed",
        str(config.seed),
    ]
    if config.checkpoint is not None:
        command.extend(["--checkpoint", str(config.checkpoint.resolve())])
    if config.natural_bundle is not None:
        command.extend(["--natural-bundle", str(config.natural_bundle.resolve())])
    if config.training_budgets is not None:
        command.extend(
            ["--training-budgets", *(str(value) for value in config.training_budgets)]
        )
    if config.training_index_policy is not None:
        command.extend(["--training-index-policy", config.training_index_policy])
    return command


def _selected_gpu_uuids(
    devices: str, check_output: Callable[..., str]
) -> dict[int, str]:
    listing = check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
    )
    by_index: dict[int, str] = {}
    for line in listing.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 2:
            raise StageFailure(f"malformed nvidia-smi GPU row: {line!r}")
        by_index[int(fields[0])] = fields[1]
    requested = {int(value) for value in devices.split(",")}
    if not requested <= {0, 1, 2, 3} or not requested <= by_index.keys():
        raise StageFailure("selected devices are not present in authorized GPUs 0-3")
    return {index: by_index[index] for index in sorted(requested)}


def foreign_compute_processes(
    devices: str, check_output: Callable[..., str] = subprocess.check_output
) -> list[dict[str, Any]]:
    """Return compute jobs on the selected pair; GPUs 4-7 are never selected."""

    selected = _selected_gpu_uuids(devices, check_output)
    uuid_to_index = {uuid: index for index, uuid in selected.items()}
    listing = check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name",
            "--format=csv,noheader",
        ],
        text=True,
    )
    processes: list[dict[str, Any]] = []
    for line in listing.splitlines():
        fields = [field.strip() for field in line.split(",", 2)]
        if len(fields) != 3 or fields[0] not in uuid_to_index:
            continue
        processes.append(
            {"gpu": uuid_to_index[fields[0]], "gpu_uuid": fields[0], "pid": int(fields[1]), "name": fields[2]}
        )
    return processes


def run_stage(
    config: StageConfig,
    *,
    shared_lock: Path = SHARED_LOCK,
    popen_factory: Callable[..., Any] = subprocess.Popen,
    check_output: Callable[..., str] = subprocess.check_output,
) -> dict[str, Any]:
    """Acquire both leases, admit one stage, and return its final receipt."""

    root, source, attempt = validate_config(config)
    attempt.parent.mkdir(parents=True, exist_ok=True)
    try:
        attempt.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise StageFailure(f"attempt output already exists: {attempt}") from exc
    command = build_command(config, root, source, attempt)
    status_path = attempt / "status.json"
    log_temporary = attempt / ".stage.log.tmp"
    log_final = attempt / "stage.log"
    child: Any | None = None

    def status(stage: str, **fields: Any) -> dict[str, Any]:
        value = {
            "stage": stage,
            "time": time.time(),
            "supervisor_pid": os.getpid(),
            "attempt": config.attempt_name,
            "source_version": config.source_version,
            "phase": config.phase,
            "devices": config.devices,
            "protected_devices": [4, 5, 6, 7],
            "command": command,
            **fields,
        }
        _atomic_json(status_path, value)
        return value

    status("waiting-for-campaign-supervisor-lock")
    try:
        with (root / "campaign-supervisor.lock").open("a") as campaign_lock:
            fcntl.flock(campaign_lock, fcntl.LOCK_EX)
            if not shared_lock.exists():
                raise StageFailure(f"expected shared H100 campaign lock is absent: {shared_lock}")
            status("waiting-for-shared-h100-lock", shared_lock=str(shared_lock))
            with shared_lock.open("a") as shared:
                fcntl.flock(shared, fcntl.LOCK_EX)
                busy = foreign_compute_processes(config.devices, check_output)
                if busy:
                    raise StageFailure(f"foreign compute processes occupy selected devices: {busy}")
                status("admitted", selected_devices=[int(x) for x in config.devices.split(",")])
                environment = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=config.devices,
                    TOKENIZERS_PARALLELISM="false",
                    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                )
                with log_temporary.open("x") as log:
                    child = popen_factory(
                        command,
                        cwd=source,
                        env=environment,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                    status("running", child_pid=child.pid)
                    returncode = child.wait()
                    log.flush()
                    os.fsync(log.fileno())
                log_temporary.replace(log_final)
                receipt = status("complete" if returncode == 0 else "failed", child_pid=child.pid, returncode=returncode, log=str(log_final))
                if returncode:
                    raise StageFailure(
                        f"owned stage failed with exit code {returncode}; output preserved at {attempt}"
                    )
                return receipt
    except BaseException as exc:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        if log_temporary.exists() and not log_final.exists():
            log_temporary.replace(log_final)
        status(
            "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed",
            child_pid=getattr(child, "pid", None),
            returncode=child.poll() if child is not None else None,
            error=traceback.format_exc(),
            log=str(log_final) if log_final.exists() else None,
        )
        raise


def parse_args(argv: Sequence[str] | None = None) -> StageConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-version", required=True)
    parser.add_argument("--unique-attempt-name", required=True)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--devices", choices=DEVICE_PAIRS, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--mode", choices=("affine", "residual", "joint"), default="affine")
    parser.add_argument("--natural-bundle", type=Path)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--split", choices=("dev", "final"), default="dev")
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--budgets", type=int, nargs="+", default=[16_384, 32_768])
    parser.add_argument("--training-budgets", type=int, nargs="+")
    parser.add_argument(
        "--training-index-policy", choices=("sequential", "per-budget")
    )
    parser.add_argument("--seed", type=int, default=20261007)
    args = parser.parse_args(argv)
    return StageConfig(
        root=args.root,
        source_version=args.source_version,
        attempt_name=args.unique_attempt_name,
        phase=args.phase,
        devices=args.devices,
        checkpoint=args.checkpoint,
        mode=args.mode,
        natural_bundle=args.natural_bundle,
        steps=args.steps,
        learning_rate=args.lr,
        split=args.split,
        count=args.count,
        budgets=tuple(args.budgets),
        training_budgets=(
            tuple(args.training_budgets) if args.training_budgets is not None else None
        ),
        training_index_policy=args.training_index_policy,
        seed=args.seed,
    )


def main(argv: Sequence[str] | None = None) -> int:
    run_stage(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
