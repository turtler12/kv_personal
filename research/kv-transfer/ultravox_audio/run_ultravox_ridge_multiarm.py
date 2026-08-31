"""Fail-closed, resumable multi-arm Ultravox ridge sweep.

This runner is deliberately limited to the frozen OpenBookQA development split.
It reuses one training-cache load and one 8B evaluator load, while committing the
fit and evaluation of each arm as separate, checksummed stages.  A stage seal is
written only after a second process-group-aware GPU ownership observation proves
that the campaign's parent guard is still alive and no contention marker exists.

The module keeps heavyweight GPU imports inside ``run`` so its safety protocol
can be exercised with CPU-only tests.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

SCHEMA_VERSION = "ultravox-ridge-multiarm/v1"
SEAL_VERSION = "ultravox-ridge-stage-seal/v1"
INPUT_MANIFEST_VERSION = "ultravox-ridge-input-manifest/v1"
TRAIN_INDICES = tuple(range(0, 320))
EVAL_INDICES = tuple(range(320, 384))
# The already-completed canonical K=2, lambda=10 arm is intentionally excluded.
ARMS = (
    (1, 1.0),
    (1, 10.0),
    (1, 100.0),
    (2, 1.0),
    (2, 100.0),
    (4, 1.0),
    (4, 10.0),
    (4, 100.0),
)
MAX_GUARD_POLL_SECONDS = 3.0
SOURCE_MODEL_ID = "fixie-ai/ultravox-v0_5-llama-3_3-70b"
SOURCE_REVISION = "adbc4202680235e7d9b7666a5a6de3e666c36eec"
TARGET_MODEL_ID = "fixie-ai/ultravox-v0_5-llama-3_1-8b"
TARGET_REVISION = "94aa77f70ca548e669ea61f737e159b2fddbb7f7"
TARGET_BACKBONE_REVISION = "d10aef7999a2b5ba950ab3974312feeedbfe0b77"


class SafetyViolation(RuntimeError):
    """Raised when a stage cannot be proven safe to keep."""


@dataclass(frozen=True)
class ProbeObservation:
    observed_at_utc: str
    monotonic_seconds: float
    compute_pids: tuple[int, ...]
    scheduler_pids: tuple[int, ...]
    parent_guard_pid: int
    owner_pgid: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "observed_at_utc": self.observed_at_utc,
            "monotonic_seconds": self.monotonic_seconds,
            "compute_pids": list(self.compute_pids),
            "scheduler_pids": list(self.scheduler_pids),
            "parent_guard_pid": self.parent_guard_pid,
            "owner_pgid": self.owner_pgid,
        }


Probe = Callable[[], ProbeObservation]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(
    path: Path, *, base: Path | None = None, hash_contents: bool = True
) -> dict[str, Any]:
    stat = path.stat()
    name = str(path.relative_to(base)) if base is not None else str(path.resolve())
    record: dict[str, Any] = {
        "path": name,
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if hash_contents:
        record["sha256"] = sha256_file(path)
    return record


def fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, sort_keys=True).encode() + b"\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with (
            source.open("rb") as read_handle,
            os.fdopen(descriptor, "wb") as write_handle,
        ):
            shutil.copyfileobj(read_handle, write_handle, length=1024 * 1024)
            write_handle.flush()
            os.fsync(write_handle.fileno())
        os.replace(temporary, destination)
        fsync_directory(destination.parent)
    finally:
        temporary.unlink(missing_ok=True)


def arm_name(k: int, ridge_lambda: float) -> str:
    return f"normalized-k{k}-ridge-{ridge_lambda:g}-train0-319-eval320-383"


def validate_frozen_protocol() -> None:
    if TRAIN_INDICES != tuple(range(0, 320)) or EVAL_INDICES != tuple(range(320, 384)):
        raise SafetyViolation("the runner is not using the frozen development split")
    if set(TRAIN_INDICES) & set(EVAL_INDICES):
        raise SafetyViolation("training and selection rows overlap")
    if max((*TRAIN_INDICES, *EVAL_INDICES)) >= 384:
        raise SafetyViolation("rows 384 and above are forbidden in the ridge sweep")
    if len(set(ARMS)) != len(ARMS) or (2, 10.0) in ARMS:
        raise SafetyViolation("the fixed candidate set is invalid")


def _required_cache_paths(
    source_root: Path, target_root: Path
) -> list[tuple[str, Path]]:
    records: list[tuple[str, Path]] = []
    for label, root in (("source", source_root), ("target", target_root)):
        for index in (*TRAIN_INDICES, *EVAL_INDICES):
            records.append(
                (
                    f"{label}/sample-{index:03d}.safetensors",
                    root / f"sample-{index:03d}.safetensors",
                )
            )
    return records


def safetensors_metadata(path: Path) -> dict[str, str]:
    """Read only a safetensors header and return its string metadata."""

    with path.open("rb") as handle:
        encoded_length = handle.read(8)
        if len(encoded_length) != 8:
            raise SafetyViolation(f"cache is not a safetensors file: {path}")
        header_length = int.from_bytes(encoded_length, "little")
        if header_length <= 0 or header_length > 100 * 1024 * 1024:
            raise SafetyViolation(f"cache has an invalid safetensors header: {path}")
        header = handle.read(header_length)
    try:
        payload = json.loads(header)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SafetyViolation(f"cache has malformed safetensors metadata: {path}") from exc
    metadata = payload.get("__metadata__")
    if not isinstance(metadata, dict) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in metadata.items()
    ):
        raise SafetyViolation(f"cache has no string safetensors metadata: {path}")
    return metadata


def validate_cache_provenance(source_root: Path, target_root: Path) -> None:
    """Prove every allowed cache row has the expected role, pin, and pairing."""

    for index in (*TRAIN_INDICES, *EVAL_INDICES):
        source_path = source_root / f"sample-{index:03d}.safetensors"
        target_path = target_root / f"sample-{index:03d}.safetensors"
        source = safetensors_metadata(source_path)
        target = safetensors_metadata(target_path)
        expected_source = {
            "source_model": SOURCE_MODEL_ID,
            "source_revision": SOURCE_REVISION,
            "source_quantization": "nf4",
            "sample_index": str(index),
            "key_space": "content_pre_rope",
        }
        expected_target = {
            "target_model": TARGET_MODEL_ID,
            "target_revision": TARGET_REVISION,
            "sample_index": str(index),
            "key_space": "content_pre_rope",
        }
        if any(source.get(key) != value for key, value in expected_source.items()):
            raise SafetyViolation(f"source cache provenance is invalid: {source_path}")
        if any(target.get(key) != value for key, value in expected_target.items()):
            raise SafetyViolation(f"target cache provenance is invalid: {target_path}")
        try:
            source_length = int(source["sequence_length"])
            target_length = int(target["sequence_length"])
        except (KeyError, TypeError, ValueError) as exc:
            raise SafetyViolation(
                f"cache sequence-length metadata is invalid for row {index}"
            ) from exc
        if source_length <= 0 or source_length != target_length:
            raise SafetyViolation(
                f"source and target cache metadata do not pair for row {index}"
            )


def validate_baseline_provenance(baseline_path: Path) -> None:
    try:
        baseline = json.loads(baseline_path.read_text())
    except json.JSONDecodeError as exc:
        raise SafetyViolation("native 8B baseline JSON is malformed") from exc
    if (
        baseline.get("wrapper_revision") != TARGET_REVISION
        or baseline.get("runtime_backbone_revision") != TARGET_BACKBONE_REVISION
    ):
        raise SafetyViolation("native 8B baseline model pins do not match the target")
    rows = baseline.get("results")
    if not isinstance(rows, list) or len(rows) < len(TRAIN_INDICES) + len(EVAL_INDICES):
        raise SafetyViolation("native 8B baseline does not cover rows 0 through 383")
    for index in (*TRAIN_INDICES, *EVAL_INDICES):
        row = rows[index]
        if not isinstance(row, dict) or row.get("index") != index:
            raise SafetyViolation(f"native 8B baseline row {index} is misindexed")


def build_or_validate_input_manifest(
    manifest_path: Path, source_root: Path, target_root: Path, baseline_path: Path
) -> dict[str, Any]:
    """Create content hashes once, then fail closed on any metadata drift."""

    expected_paths = _required_cache_paths(source_root, target_root)
    missing = [str(path) for _, path in expected_paths if not path.is_file()]
    if not baseline_path.is_file():
        missing.append(str(baseline_path))
    if missing:
        raise SafetyViolation(f"required frozen inputs are missing: {missing[:3]}")

    validate_cache_provenance(source_root, target_root)
    validate_baseline_provenance(baseline_path)

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("schema_version") != INPUT_MANIFEST_VERSION:
            raise SafetyViolation("input manifest schema does not match")
        expected_names = [name for name, _ in expected_paths]
        records = manifest.get("cache_files")
        if (
            not isinstance(records, list)
            or [item.get("path") for item in records] != expected_names
        ):
            raise SafetyViolation(
                "input manifest does not cover exactly rows 0 through 383"
            )
        for record, (_, path) in zip(records, expected_paths, strict=True):
            stat = path.stat()
            if (
                record.get("bytes") != stat.st_size
                or record.get("mtime_ns") != stat.st_mtime_ns
            ):
                raise SafetyViolation(
                    f"frozen cache changed after manifest creation: {path}"
                )
        baseline = manifest.get("baseline")
        baseline_stat = baseline_path.stat()
        if not isinstance(baseline, dict) or baseline.get("path") != str(
            baseline_path.resolve()
        ):
            raise SafetyViolation(
                "baseline path differs from the frozen input manifest"
            )
        if (
            baseline.get("bytes") != baseline_stat.st_size
            or baseline.get("mtime_ns") != baseline_stat.st_mtime_ns
        ):
            raise SafetyViolation("baseline changed after input manifest creation")
        if baseline.get("sha256") != sha256_file(baseline_path):
            raise SafetyViolation(
                "baseline digest differs from the frozen input manifest"
            )
        return manifest

    cache_files = []
    for name, path in expected_paths:
        record = file_record(path)
        record["path"] = name
        cache_files.append(record)
    manifest = {
        "schema_version": INPUT_MANIFEST_VERSION,
        "created_at_utc": utc_now(),
        "source_root": str(source_root.resolve()),
        "target_root": str(target_root.resolve()),
        "cache_files": cache_files,
        "baseline": file_record(baseline_path),
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def _model_identity(model_path: Path) -> dict[str, Any]:
    if not model_path.is_dir():
        raise SafetyViolation(f"8B evaluator directory does not exist: {model_path}")
    records = []
    for path in sorted(model_path.rglob("*")):
        if path.is_file():
            stat = path.stat()
            records.append(
                {
                    "path": str(path.relative_to(model_path)),
                    "bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
            )
    if not records:
        raise SafetyViolation("8B evaluator directory is empty")
    return {
        "path": str(model_path.resolve()),
        "model_id": TARGET_MODEL_ID,
        "revision": TARGET_REVISION,
        "file_inventory_sha256": sha256_bytes(stable_json_bytes(records)),
        "file_count": len(records),
    }


def campaign_config(
    *,
    source_root: Path,
    target_root: Path,
    baseline_path: Path,
    model_path: Path,
    input_manifest_path: Path,
    output_root: Path,
    checkpoint_root: Path,
    contention_marker: Path,
    guard_poll_seconds: float,
    device: str,
) -> dict[str, Any]:
    script_path = Path(__file__).resolve()
    return {
        "schema_version": SCHEMA_VERSION,
        "runner_sha256": sha256_file(script_path),
        "source_root": str(source_root.resolve()),
        "target_root": str(target_root.resolve()),
        "baseline_path": str(baseline_path.resolve()),
        "input_manifest_path": str(input_manifest_path.resolve()),
        "input_manifest_sha256": sha256_file(input_manifest_path),
        "output_root": str(output_root.resolve()),
        "checkpoint_root": str(checkpoint_root.resolve()),
        "contention_marker": str(contention_marker.resolve()),
        "guard_poll_seconds": guard_poll_seconds,
        "device": device,
        "train_indices": list(TRAIN_INDICES),
        "eval_indices": list(EVAL_INDICES),
        "arms": [{"k": k, "ridge_lambda": ridge_lambda} for k, ridge_lambda in ARMS],
        "source_model": f"{SOURCE_MODEL_ID}@{SOURCE_REVISION}",
        "target_model": f"{TARGET_MODEL_ID}@{TARGET_REVISION}",
        "evaluator": _model_identity(model_path),
    }


def config_digest(config: dict[str, Any]) -> str:
    return sha256_bytes(stable_json_bytes(config))


def install_or_validate_campaign_config(path: Path, config: dict[str, Any]) -> str:
    digest = config_digest(config)
    if path.exists():
        existing = json.loads(path.read_text())
        if config_digest(existing) != digest:
            raise SafetyViolation(
                "checkpoint campaign configuration changed; refusing mixed-stage resume"
            )
    else:
        write_json_atomic(path, config)
    return digest


def _parse_pid_lines(output: str, command_name: str) -> tuple[int, ...]:
    pids = []
    for raw in output.splitlines():
        value = raw.strip()
        if not value:
            continue
        if not value.isdigit():
            raise SafetyViolation(f"unexpected {command_name} output: {value!r}")
        pids.append(int(value))
    return tuple(sorted(set(pids)))


def system_probe(parent_guard_pid: int, owner_pgid: int) -> ProbeObservation:
    if parent_guard_pid <= 0 or parent_guard_pid == os.getpid():
        raise SafetyViolation("a distinct positive parent guard PID is required")
    try:
        if os.getpgid(parent_guard_pid) != owner_pgid:
            raise SafetyViolation("parent guard left the campaign process group")
    except ProcessLookupError as exc:
        raise SafetyViolation("parent exclusivity guard is no longer alive") from exc

    compute = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
    )
    if compute.returncode != 0:
        raise SafetyViolation(
            f"nvidia-smi ownership query failed: {compute.stderr.strip()}"
        )
    compute_pids = _parse_pid_lines(compute.stdout, "nvidia-smi")
    for pid in compute_pids:
        try:
            process_pgid = os.getpgid(pid)
        except ProcessLookupError as exc:
            raise SafetyViolation(
                f"compute PID {pid} disappeared before ownership verification"
            ) from exc
        if process_pgid != owner_pgid:
            raise SafetyViolation(
                f"foreign compute PID {pid} entered the guarded window"
            )

    schedulers = subprocess.run(
        ["pgrep", "-f", "^bash -s$"],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
    )
    if schedulers.returncode not in (0, 1):
        raise SafetyViolation(
            f"scheduler ownership query failed: {schedulers.stderr.strip()}"
        )
    scheduler_pids = (
        _parse_pid_lines(schedulers.stdout, "pgrep")
        if schedulers.returncode == 0
        else ()
    )
    if scheduler_pids:
        raise SafetyViolation(
            f"external scheduler PIDs entered the guarded window: {scheduler_pids}"
        )

    try:
        if os.getpgid(parent_guard_pid) != owner_pgid:
            raise SafetyViolation("parent guard left the campaign process group")
    except ProcessLookupError as exc:
        raise SafetyViolation("parent exclusivity guard died during ownership query") from exc

    return ProbeObservation(
        observed_at_utc=utc_now(),
        monotonic_seconds=time.monotonic(),
        compute_pids=compute_pids,
        scheduler_pids=scheduler_pids,
        parent_guard_pid=parent_guard_pid,
        owner_pgid=owner_pgid,
    )


class GuardWitness:
    """Continuously latch ownership failures and produce per-stage evidence."""

    def __init__(
        self,
        *,
        probe: Probe,
        contention_marker: Path,
        poll_seconds: float,
        terminate_on_violation: bool = True,
    ) -> None:
        if poll_seconds <= 0 or poll_seconds > MAX_GUARD_POLL_SECONDS:
            raise SafetyViolation(
                f"guard polling must be in (0, {MAX_GUARD_POLL_SECONDS}] seconds"
            )
        self.probe = probe
        self.contention_marker = contention_marker
        self.poll_seconds = poll_seconds
        self.terminate_on_violation = terminate_on_violation
        self._observations: list[ProbeObservation] = []
        self._violation: str | None = None
        self._lock = threading.Lock()
        self._observe_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.window_id = uuid.uuid4().hex

    def _record_violation(self, message: str) -> None:
        should_terminate = False
        with self._lock:
            if self._violation is None:
                self._violation = message
                should_terminate = self.terminate_on_violation
        if should_terminate:
            payload = f"{utc_now()} ridge_witness_violation={message} window_id={self.window_id}\n"
            try:
                descriptor = os.open(
                    self.contention_marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
                )
                with os.fdopen(descriptor, "w") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
            except FileExistsError:
                pass
            os.kill(os.getpid(), signal.SIGTERM)

    def observe(self) -> ProbeObservation:
        # The watchdog and the main stage boundary may sample concurrently.
        # Serialize the complete marker/query/record transaction so evidence is
        # chronological and no stale pre-marker query can be used as a seal.
        with self._observe_lock:
            return self._observe_once()

    def _observe_once(self) -> ProbeObservation:
        if self.contention_marker.exists():
            self._record_violation("contention marker exists")
        with self._lock:
            violation = self._violation
        if violation is not None:
            raise SafetyViolation(violation)
        try:
            observation = self.probe()
        except Exception as exc:
            self._record_violation(str(exc))
            raise SafetyViolation(str(exc)) from exc
        if self.contention_marker.exists():
            self._record_violation("contention marker appeared during ownership query")
            raise SafetyViolation("contention marker appeared during ownership query")
        unsafe_gap: str | None = None
        with self._lock:
            if self._observations:
                gap = (
                    observation.monotonic_seconds
                    - self._observations[-1].monotonic_seconds
                )
                if gap > MAX_GUARD_POLL_SECONDS:
                    unsafe_gap = (
                        f"GPU ownership observations had an unsafe {gap:.3f}s gap"
                    )
            if unsafe_gap is None:
                self._observations.append(observation)
        if unsafe_gap is not None:
            self._record_violation(unsafe_gap)
            raise SafetyViolation(unsafe_gap)
        return observation

    def _watch(self) -> None:
        while not self._stop.wait(self.poll_seconds):
            try:
                self.observe()
            except SafetyViolation:
                return

    def start(self) -> None:
        self.observe()
        self._thread = threading.Thread(
            target=self._watch, name="ridge-guard-witness", daemon=True
        )
        self._thread.start()

    def begin_stage(self) -> int:
        self.observe()
        with self._lock:
            return len(self._observations) - 1

    def receipt(self, stage_start: int) -> dict[str, Any]:
        self.observe()
        with self._lock:
            if self._violation is not None:
                raise SafetyViolation(self._violation)
            observations = self._observations[stage_start:]
        if len(observations) < 2:
            raise SafetyViolation(
                "a stage needs at least two clean ownership observations"
            )
        return {
            "window_id": self.window_id,
            "poll_seconds": self.poll_seconds,
            "maximum_allowed_gap_seconds": MAX_GUARD_POLL_SECONDS,
            "observation_count": len(observations),
            "observations": [item.to_dict() for item in observations],
            "contention_marker": str(self.contention_marker.resolve()),
            "clean_at_seal": True,
        }

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.poll_seconds * 2))


def validate_guard_receipt(receipt: Any) -> None:
    if not isinstance(receipt, dict) or receipt.get("clean_at_seal") is not True:
        raise SafetyViolation("stage seal has no clean guard receipt")
    try:
        poll_seconds = float(receipt["poll_seconds"])
        maximum_gap = float(receipt["maximum_allowed_gap_seconds"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SafetyViolation("stage guard timing evidence is malformed") from exc
    if (
        poll_seconds <= 0
        or poll_seconds > MAX_GUARD_POLL_SECONDS
        or maximum_gap != MAX_GUARD_POLL_SECONDS
    ):
        raise SafetyViolation("stage guard timing evidence weakens the live guard")
    if not isinstance(receipt.get("window_id"), str) or not receipt["window_id"]:
        raise SafetyViolation("stage guard window identity is missing")
    observations = receipt.get("observations")
    if not isinstance(observations, list) or len(observations) < 2:
        raise SafetyViolation("stage guard receipt is incomplete")
    if receipt.get("observation_count") != len(observations):
        raise SafetyViolation("stage guard observation count is inconsistent")
    previous: float | None = None
    guard_pids: set[int] = set()
    owner_pgids: set[int] = set()
    for item in observations:
        if item.get("scheduler_pids"):
            raise SafetyViolation("sealed stage records an external scheduler")
        if not isinstance(item.get("compute_pids"), list):
            raise SafetyViolation(
                "sealed stage has malformed compute ownership evidence"
            )
        current = float(item["monotonic_seconds"])
        if previous is not None:
            if current < previous:
                raise SafetyViolation(
                    "sealed stage guard observations are out of order"
                )
            if current - previous > MAX_GUARD_POLL_SECONDS:
                raise SafetyViolation(
                    "sealed stage has an unsafe ownership observation gap"
                )
        previous = current
        guard_pids.add(int(item["parent_guard_pid"]))
        owner_pgids.add(int(item["owner_pgid"]))
        if min(guard_pids) <= 0 or min(owner_pgids) <= 0:
            raise SafetyViolation("sealed stage has invalid guard process evidence")
    if len(guard_pids) != 1 or len(owner_pgids) != 1:
        raise SafetyViolation("sealed stage crosses guard process identities")


def stage_artifact_record(path: Path) -> dict[str, Any]:
    return {
        "name": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def commit_stage(
    *,
    stage_root: Path,
    arm: str,
    config_sha256: str,
    artifacts: Sequence[Path],
    guard_receipt: dict[str, Any],
    metadata: dict[str, Any],
) -> Path:
    """Atomically publish a checksummed directory, with its seal written last."""

    validate_guard_receipt(guard_receipt)
    destination = stage_root / arm
    if destination.exists():
        raise SafetyViolation(
            f"refusing to overwrite existing sealed stage: {destination}"
        )
    stage_root.mkdir(parents=True, exist_ok=True)
    attempt = stage_root / f".{arm}.attempt-{uuid.uuid4().hex}"
    attempt.mkdir(parents=True, exist_ok=False)
    try:
        moved = []
        for artifact in artifacts:
            target = attempt / artifact.name
            os.replace(artifact, target)
            fsync_file(target)
            moved.append(target)
        seal = {
            "schema_version": SEAL_VERSION,
            "stage": stage_root.name,
            "arm": arm,
            "config_sha256": config_sha256,
            "sealed_at_utc": utc_now(),
            "artifacts": [stage_artifact_record(path) for path in moved],
            "guard_receipt": guard_receipt,
            "metadata": metadata,
        }
        write_json_atomic(attempt / "seal.json", seal)
        fsync_directory(attempt)
        os.rename(attempt, destination)
        fsync_directory(stage_root)
        return destination
    except Exception:
        shutil.rmtree(attempt, ignore_errors=True)
        raise


def validate_stage(
    stage_dir: Path, *, arm: str, config_sha256: str, required: Iterable[str]
) -> dict[str, Any] | None:
    if not stage_dir.exists():
        return None
    seal_path = stage_dir / "seal.json"
    if not seal_path.is_file():
        raise SafetyViolation(f"unsealed checkpoint stage exists: {stage_dir}")
    seal = json.loads(seal_path.read_text())
    if seal.get("schema_version") != SEAL_VERSION or seal.get("arm") != arm:
        raise SafetyViolation(f"checkpoint seal identity is invalid: {stage_dir}")
    if seal.get("config_sha256") != config_sha256:
        raise SafetyViolation(
            f"checkpoint belongs to a different campaign config: {stage_dir}"
        )
    validate_guard_receipt(seal.get("guard_receipt"))
    artifact_records = seal.get("artifacts")
    if not isinstance(artifact_records, list):
        raise SafetyViolation(f"checkpoint artifact manifest is malformed: {stage_dir}")
    by_name = {record.get("name"): record for record in artifact_records}
    if len(by_name) != len(artifact_records) or set(by_name) != set(required):
        raise SafetyViolation(f"checkpoint artifact set is not exact: {stage_dir}")
    for name in required:
        path = stage_dir / name
        record = by_name[name]
        if (
            not path.is_file()
            or path.stat().st_size != record.get("bytes")
            or sha256_file(path) != record.get("sha256")
        ):
            raise SafetyViolation(f"checkpoint artifact failed verification: {path}")
    return seal


def validate_result_payload(
    path: Path, *, arm: str, output_mapper: Path
) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if payload.get("arm") != arm:
        raise SafetyViolation("evaluation result arm does not match its seal")
    if payload.get("train_indices") != list(TRAIN_INDICES) or payload.get(
        "eval_indices"
    ) != list(EVAL_INDICES):
        raise SafetyViolation(
            "evaluation result uses rows outside the frozen development split"
        )
    rows = payload.get("results")
    if not isinstance(rows, list) or [row.get("index") for row in rows] != list(
        EVAL_INDICES
    ):
        raise SafetyViolation(
            "evaluation result does not contain exactly selection rows 320 through 383"
        )
    if payload.get("mapper_path") != str(output_mapper):
        raise SafetyViolation(
            "evaluation result mapper path is not the atomic published output"
        )
    return payload


def validate_loaded_mapper_artifact(
    artifact: Any, *, k: int, ridge_lambda: float, expected_digest: str
) -> None:
    identity = (
        artifact.source_model_id,
        artifact.source_revision,
        artifact.target_model_id,
        artifact.target_revision,
    )
    expected_identity = (
        SOURCE_MODEL_ID,
        SOURCE_REVISION,
        TARGET_MODEL_ID,
        TARGET_REVISION,
    )
    if identity != expected_identity:
        raise SafetyViolation("loaded mapper source/target model pins are invalid")
    expected_metadata = {
        "k": str(k),
        "ridge_lambda": str(ridge_lambda),
        "solve_dtype": "float32",
        "standardize": "true",
    }
    if artifact.metadata != expected_metadata:
        raise SafetyViolation("loaded mapper fitting semantics do not match its arm")
    if artifact.digest() != expected_digest:
        raise SafetyViolation("serialized mapper digest differs from the fitted mapper")


def materialize_completed_arm(
    *,
    fit_dir: Path,
    evaluation_dir: Path,
    output_root: Path,
    arm: str,
    config_sha256: str,
    contention_marker: Path,
) -> None:
    if contention_marker.exists():
        raise SafetyViolation("refusing output materialization after contention")
    validate_stage(
        fit_dir,
        arm=arm,
        config_sha256=config_sha256,
        required=("mapper.safetensors", "fit.json"),
    )
    evaluation_seal = validate_stage(
        evaluation_dir, arm=arm, config_sha256=config_sha256, required=("result.json",)
    )
    if evaluation_seal is None:
        return
    expected_fit_seal = sha256_file(fit_dir / "seal.json")
    if evaluation_seal.get("metadata", {}).get("fit_seal_sha256") != expected_fit_seal:
        raise SafetyViolation(
            "evaluation checkpoint does not bind the verified fit checkpoint"
        )
    output_mapper = output_root / f"{arm}.safetensors"
    validate_result_payload(
        evaluation_dir / "result.json", arm=arm, output_mapper=output_mapper
    )
    atomic_copy(fit_dir / "mapper.safetensors", output_mapper)
    if contention_marker.exists():
        raise SafetyViolation("contention appeared during output materialization")
    atomic_copy(evaluation_dir / "result.json", output_root / f"{arm}.json")
    if contention_marker.exists():
        raise SafetyViolation("contention appeared during output materialization")


def progress(percent: int, message: str) -> None:
    print(
        "JCODE_PROGRESS " + json.dumps({"percent": percent, "message": message}),
        flush=True,
    )


def install_awq_transformers_compat(transformers_module: Any) -> bool:
    activations = transformers_module.activations
    if hasattr(activations, "PytorchGELUTanh"):
        return False
    if not hasattr(activations, "GELUTanh"):
        raise RuntimeError("Transformers exposes neither GELUTanh compatibility class")
    activations.PytorchGELUTanh = activations.GELUTanh
    return True


def extract_choice(text: str) -> str | None:
    match = re.search(r"(?:^|\b)([ABCD])(?:\b|[.)])", text.strip().upper())
    return match.group(1) if match else None


def normalized_scores(layer_pair_score: Any) -> tuple[Any, ...]:
    scores = []
    for target in range(32):
        target_depth = target / 31
        for source in range(80):
            score = -abs(source / 79 - target_depth)
            scores.append(layer_pair_score(source, target, score, score, score))
    return tuple(scores)


def run(args: argparse.Namespace) -> None:
    validate_frozen_protocol()
    source_root = args.source_root.resolve()
    target_root = args.target_root.resolve()
    baseline_path = args.baseline_path.resolve()
    model_path = args.model_path.resolve()
    output_root = args.output_root.resolve()
    checkpoint_root = args.checkpoint_root.resolve()
    contention_marker = args.contention_marker.resolve()
    if (
        checkpoint_root == output_root
        or checkpoint_root in output_root.parents
        or output_root in checkpoint_root.parents
    ):
        raise SafetyViolation(
            "checkpoint root and quarantined output root must be disjoint"
        )
    output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root.mkdir(parents=True, exist_ok=True)

    lock_handle = (checkpoint_root / ".runner.lock").open("a+")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise SafetyViolation(
            "another multi-arm runner owns this checkpoint root"
        ) from exc

    input_manifest_path = checkpoint_root / "input-manifest.json"
    build_or_validate_input_manifest(
        input_manifest_path, source_root, target_root, baseline_path
    )
    config = campaign_config(
        source_root=source_root,
        target_root=target_root,
        baseline_path=baseline_path,
        model_path=model_path,
        input_manifest_path=input_manifest_path,
        output_root=output_root,
        checkpoint_root=checkpoint_root,
        contention_marker=contention_marker,
        guard_poll_seconds=args.guard_poll_seconds,
        device=args.device,
    )
    config_sha256 = install_or_validate_campaign_config(
        checkpoint_root / "campaign-config.json", config
    )
    fit_root = checkpoint_root / "fits"
    evaluation_root = checkpoint_root / "evaluations"
    if args.preflight_only:
        progress(100, "CPU-only input manifest and campaign configuration verified")
        lock_handle.close()
        return
    if contention_marker.exists():
        raise SafetyViolation("contention marker predates checkpoint reuse")

    completed: set[str] = set()
    fits: set[str] = set()
    for k, ridge_lambda in ARMS:
        arm = arm_name(k, ridge_lambda)
        fit_dir = fit_root / arm
        evaluation_dir = evaluation_root / arm
        fit_seal = validate_stage(
            fit_dir,
            arm=arm,
            config_sha256=config_sha256,
            required=("mapper.safetensors", "fit.json"),
        )
        if fit_seal is not None:
            fits.add(arm)
        evaluation_seal = validate_stage(
            evaluation_dir,
            arm=arm,
            config_sha256=config_sha256,
            required=("result.json",),
        )
        if evaluation_seal is not None:
            if fit_seal is None:
                raise SafetyViolation(f"evaluation exists without its fit stage: {arm}")
            materialize_completed_arm(
                fit_dir=fit_dir,
                evaluation_dir=evaluation_dir,
                output_root=output_root,
                arm=arm,
                config_sha256=config_sha256,
                contention_marker=contention_marker,
            )
            completed.add(arm)
        elif (output_root / f"{arm}.json").exists():
            raise SafetyViolation(
                f"unsealed output JSON exists for incomplete arm: {arm}"
            )

    if len(completed) == len(ARMS):
        if contention_marker.exists():
            raise SafetyViolation("contention appeared during checkpoint reuse")
        progress(
            100,
            "all eight ridge arms verified and materialized from sealed checkpoints",
        )
        lock_handle.close()
        return
    owner_pgid = os.getpgrp()
    if os.getpgid(args.parent_guard_pid) != owner_pgid:
        raise SafetyViolation("parent guard is not in the campaign process group")
    witness = GuardWitness(
        probe=lambda: system_probe(args.parent_guard_pid, owner_pgid),
        contention_marker=contention_marker,
        poll_seconds=args.guard_poll_seconds,
    )
    witness.start()

    try:
        import torch
        import transformers
        from safetensors.torch import load_file

        from router.research.real_kv_transfer.cache_adapter import create_dynamic_cache
        from router.research.real_kv_transfer.layer_selection import LayerPairScore
        from router.research.real_kv_transfer.mapper import (
            CacheLayer,
            fit_transfer_map,
            load_mapper_artifact,
            map_source_cache_to_target_cache,
            save_mapper_artifact,
        )
        from router.research.real_kv_transfer.modeling import QwenRotaryAdapter

        device = args.device

        def load_one(path: Path, layer_count: int, selected_device: str):
            tensors = load_file(path)
            keys = torch.stack(
                [tensors[f"layers.{i}.key_content"] for i in range(layer_count)]
            ).to(selected_device)
            values = torch.stack(
                [tensors[f"layers.{i}.value"] for i in range(layer_count)]
            ).to(selected_device)
            return keys, values, tensors["boundary_token_id"].to(selected_device)

        def load_concat(root: Path, layer_count: int, indices: Sequence[int]):
            keys, values, lengths = [], [], []
            for index in indices:
                key, value, _ = load_one(
                    root / f"sample-{index:03d}.safetensors", layer_count, "cpu"
                )
                keys.append(key)
                values.append(value)
                lengths.append(int(key.shape[-2]))
            return (
                torch.cat(keys, dim=3).to(device),
                torch.cat(values, dim=3).to(device),
                lengths,
            )

        missing_fits = [
            (k, value) for k, value in ARMS if arm_name(k, value) not in fits
        ]
        if missing_fits:
            progress(5, "loading paired rows 0-319 once for all missing ridge fits")
            source_keys, source_values, source_lengths = load_concat(
                source_root, 80, TRAIN_INDICES
            )
            target_keys, target_values, target_lengths = load_concat(
                target_root, 32, TRAIN_INDICES
            )
            if source_lengths != target_lengths:
                raise SafetyViolation(
                    "source and target training prefix lengths differ"
                )
            for ordinal, (k, ridge_lambda) in enumerate(missing_fits):
                arm = arm_name(k, ridge_lambda)
                stage_start = witness.begin_stage()
                torch.cuda.synchronize()
                started = time.perf_counter()
                artifact = fit_transfer_map(
                    source_keys,
                    source_values,
                    target_keys,
                    target_values,
                    layer_scores=normalized_scores(LayerPairScore),
                    k=k,
                    ridge_lambda=ridge_lambda,
                    solve_dtype="float32",
                    standardize=True,
                    source_model_id=SOURCE_MODEL_ID,
                    source_revision=SOURCE_REVISION,
                    target_model_id=TARGET_MODEL_ID,
                    target_revision=TARGET_REVISION,
                )
                torch.cuda.synchronize()
                fit_seconds = time.perf_counter() - started
                staging = checkpoint_root / f".fit-output-{uuid.uuid4().hex}"
                staging.mkdir()
                mapper_path = staging / "mapper.safetensors"
                fit_json_path = staging / "fit.json"
                save_mapper_artifact(artifact, mapper_path)
                write_json_atomic(
                    fit_json_path,
                    {
                        "arm": arm,
                        "k": k,
                        "ridge_lambda": ridge_lambda,
                        "fit_seconds": fit_seconds,
                        "training_positions": sum(source_lengths),
                        "mapper_digest": artifact.digest(),
                    },
                )
                receipt = witness.receipt(stage_start)
                commit_stage(
                    stage_root=fit_root,
                    arm=arm,
                    config_sha256=config_sha256,
                    artifacts=(mapper_path, fit_json_path),
                    guard_receipt=receipt,
                    metadata={
                        "kind": "ridge_fit",
                        "k": k,
                        "ridge_lambda": ridge_lambda,
                    },
                )
                shutil.rmtree(staging, ignore_errors=True)
                fits.add(arm)
                del artifact
                torch.cuda.empty_cache()
                progress(
                    10 + int(40 * (ordinal + 1) / len(missing_fits)),
                    f"sealed fit {ordinal + 1}/{len(missing_fits)}",
                )
            del source_keys, source_values, target_keys, target_values
            torch.cuda.empty_cache()

        progress(55, "loading the frozen Ultravox 8B evaluator once")
        install_awq_transformers_compat(transformers)
        device_index = int(device.split(":", 1)[1])
        model = transformers.AutoModel.from_pretrained(
            str(model_path),
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            device_map={"": device_index},
            attn_implementation="sdpa",
        ).eval()
        processor = transformers.AutoProcessor.from_pretrained(
            str(model_path), trust_remote_code=True, local_files_only=True
        )
        adapter = QwenRotaryAdapter(model.language_model)
        baseline = json.loads(baseline_path.read_text())

        def make_cache(layers: Sequence[Any]):
            return create_dynamic_cache(
                tuple((layer.keys, layer.values) for layer in layers)
            )

        def rollout(layers: Sequence[Any], boundary: Any, max_tokens: int = 16):
            cache = make_cache(layers)
            prefix = int(layers[0].keys.shape[-2])
            token = boundary
            generated = []
            torch.cuda.synchronize()
            started = time.perf_counter()
            for offset in range(max_tokens):
                position = token.new_full((1,), prefix + offset)
                with torch.inference_mode():
                    output = model.language_model(
                        input_ids=token,
                        past_key_values=cache,
                        cache_position=position,
                        position_ids=position.unsqueeze(0),
                        use_cache=True,
                        return_dict=True,
                    )
                cache = output.past_key_values
                token = output.logits[..., -1, :].argmax(dim=-1, keepdim=True)
                generated.append(int(token.item()))
                if int(token.item()) == processor.tokenizer.eos_token_id:
                    break
            torch.cuda.synchronize()
            return generated, time.perf_counter() - started

        pending = [
            (k, value) for k, value in ARMS if arm_name(k, value) not in completed
        ]
        for arm_ordinal, (k, ridge_lambda) in enumerate(pending):
            arm = arm_name(k, ridge_lambda)
            stage_start = witness.begin_stage()
            fit_dir = fit_root / arm
            fit_metadata = json.loads((fit_dir / "fit.json").read_text())
            artifact = load_mapper_artifact(
                fit_dir / "mapper.safetensors", device=device
            )
            validate_loaded_mapper_artifact(
                artifact,
                k=k,
                ridge_lambda=ridge_lambda,
                expected_digest=fit_metadata["mapper_digest"],
            )
            results = []
            for index in EVAL_INDICES:
                source_k, source_v, boundary = load_one(
                    source_root / f"sample-{index:03d}.safetensors", 80, device
                )
                target_k, _target_v, target_boundary = load_one(
                    target_root / f"sample-{index:03d}.safetensors", 32, device
                )
                if (
                    int(boundary.item()) != int(target_boundary.item())
                    or source_k.shape[-2] != target_k.shape[-2]
                ):
                    raise SafetyViolation(
                        f"source and target boundary mismatch for sample {index}"
                    )
                source_layers = tuple(
                    CacheLayer(source_k[layer], source_v[layer]) for layer in range(80)
                )
                positions = torch.arange(source_k.shape[-2], device=device)
                torch.cuda.synchronize()
                map_started = time.perf_counter()
                mapped = map_source_cache_to_target_cache(
                    source_layers, artifact, positions=positions, target_rope=adapter
                )
                torch.cuda.synchronize()
                mapping_seconds = time.perf_counter() - map_started
                token_ids, decode_seconds = rollout(mapped, boundary)
                output = processor.tokenizer.decode(
                    token_ids, skip_special_tokens=True
                ).strip()
                predicted = extract_choice(output)
                reference = baseline["results"][index]["reference"]
                results.append(
                    {
                        "index": index,
                        "reference": reference,
                        "predicted": predicted,
                        "correct": predicted == reference,
                        "native_8b_predicted": baseline["results"][index]["predicted"],
                        "native_8b_correct": baseline["results"][index]["correct"],
                        "output": output,
                        "token_ids": token_ids,
                        "mapping_seconds": mapping_seconds,
                        "decode_seconds": decode_seconds,
                        "prefix_positions": int(source_k.shape[-2]),
                    }
                )
                del source_k, source_v, target_k, source_layers, mapped
                torch.cuda.empty_cache()

            output_mapper = output_root / f"{arm}.safetensors"
            result_payload = {
                "arm": arm,
                "train_indices": list(TRAIN_INDICES),
                "eval_indices": list(EVAL_INDICES),
                "fit_seconds": fit_metadata["fit_seconds"],
                "training_positions": fit_metadata["training_positions"],
                "mapper_path": str(output_mapper),
                "mapper_digest": fit_metadata["mapper_digest"],
                "heldout_accuracy": sum(row["correct"] for row in results)
                / len(results),
                "native_8b_heldout_accuracy": sum(
                    row["native_8b_correct"] for row in results
                )
                / len(results),
                "results": results,
            }
            staging = checkpoint_root / f".evaluation-output-{uuid.uuid4().hex}"
            staging.mkdir()
            result_path = staging / "result.json"
            write_json_atomic(result_path, result_payload)
            torch.cuda.synchronize()
            receipt = witness.receipt(stage_start)
            evaluation_dir = commit_stage(
                stage_root=evaluation_root,
                arm=arm,
                config_sha256=config_sha256,
                artifacts=(result_path,),
                guard_receipt=receipt,
                metadata={
                    "kind": "heldout_evaluation",
                    "fit_seal_sha256": sha256_file(fit_dir / "seal.json"),
                    "row_count": len(results),
                },
            )
            shutil.rmtree(staging, ignore_errors=True)
            materialize_completed_arm(
                fit_dir=fit_dir,
                evaluation_dir=evaluation_dir,
                output_root=output_root,
                arm=arm,
                config_sha256=config_sha256,
                contention_marker=contention_marker,
            )
            completed.add(arm)
            del artifact
            torch.cuda.empty_cache()
            progress(
                55 + int(45 * (arm_ordinal + 1) / len(pending)),
                f"sealed evaluation {arm_ordinal + 1}/{len(pending)}",
            )

        if len(completed) != len(ARMS):
            raise SafetyViolation(
                "not all fixed arms reached a verified evaluation seal"
            )
        print(
            "JCODE_CHECKPOINT "
            + json.dumps(
                {
                    "message": "all eight multi-arm ridge candidates complete",
                    "arms": len(completed),
                }
            ),
            flush=True,
        )
    finally:
        witness.stop()
        lock_handle.close()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    root = Path.home() / "ultravox_campaign"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(
            os.environ.get("SOURCE_ROOT", root / "source-70b-nf4-openbookqa-dev")
        ),
    )
    parser.add_argument(
        "--target-root",
        type=Path,
        default=Path(os.environ.get("TARGET_ROOT", root / "target-8b-openbookqa-dev")),
    )
    parser.add_argument(
        "--baseline-path",
        type=Path,
        default=Path(
            os.environ.get("BASELINE_PATH", root / "native-8b-openbookqa-dev.json")
        ),
    )
    parser.add_argument("--model-path", type=Path, default=root / "patched-8b")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--contention-marker", type=Path, required=True)
    parser.add_argument("--parent-guard-pid", type=int, required=True)
    parser.add_argument("--guard-poll-seconds", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:0", choices=("cuda:0",))
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="hash and pin inputs without importing torch, Transformers, or touching a GPU",
    )
    args = parser.parse_args(argv)
    if args.guard_poll_seconds <= 0 or args.guard_poll_seconds > MAX_GUARD_POLL_SECONDS:
        parser.error(f"--guard-poll-seconds must be in (0, {MAX_GUARD_POLL_SECONDS}]")
    return args


if __name__ == "__main__":
    run(parse_args())
