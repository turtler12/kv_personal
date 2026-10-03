from __future__ import annotations

import importlib.util
import hashlib
import json
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUN = load("test_diversity_capture_run", HERE / "capture_run.py")
LAUNCH = load("test_diversity_capture_launch", HERE / "launch.py")


def cases() -> list[dict[str, Any]]:
    return [{"id": f"case-{index:03d}", "source_prefix_tokens": 100 + index,
             "target_prefix_tokens": 90 + index} for index in range(256)]


def bounds(values: list[dict[str, Any]]) -> dict[str, Any]:
    shards = []
    for index, case in enumerate(values):
        raw = 2 * case["target_prefix_tokens"] * (22 * 512 + 36 * 2048)
        serialized = raw + 1024**2
        shards.append({"index": index, "case_id": case["id"],
                       "source_tokens": case["source_prefix_tokens"],
                       "target_tokens": case["target_prefix_tokens"], "raw_tensor_bytes": raw,
                       "serialized_raw_max_bytes": serialized,
                       "compressed_max_bytes": RUN.compress_bound(serialized)})
    total = sum(item["compressed_max_bytes"] for item in shards)
    raw_max = max(item["serialized_raw_max_bytes"] for item in shards)
    compressed_max = max(item["compressed_max_bytes"] for item in shards)
    logs = 100_000_000
    phase = RUN.RESERVE + total + raw_max + RUN.CHECKPOINT_BYTES + RUN.HEADROOM + logs
    return {"shards": shards, "totals": {"compressed_corpus_max_bytes": total,
            "max_raw_spool_bytes": raw_max, "max_compressed_partial_bytes": compressed_max,
            "logs_manifests_max_bytes": logs, "phase_peak_bytes": phase}}


def test_old_driver_binding_is_verified_before_import(tmp_path: Path) -> None:
    path = tmp_path / "old.py"
    path.write_text("raise RuntimeError('must not import')\n")
    binding = {"path": str(path), "bytes": path.stat().st_size,
               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    assert RUN.verify_file_binding(binding, "old") == path
    binding["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="binding changed"):
        RUN.verify_file_binding(binding, "old")
    with pytest.raises(ValueError, match="binding changed"):
        LAUNCH.verify_file_binding(binding, "old")


def test_capture_bounds_exact_formula_and_geometry() -> None:
    values = cases()
    frozen = bounds(values)
    totals = RUN.validate_capture_bounds(values, frozen, (22, 512, 36, 2048))
    assert totals["phase_peak_bytes"] == frozen["totals"]["phase_peak_bytes"]
    frozen["shards"][7]["serialized_raw_max_bytes"] -= 1024**2
    with pytest.raises(ValueError, match="index 7"):
        RUN.validate_capture_bounds(values, frozen, (22, 512, 36, 2048))


def test_compress_bound_matches_zlib_upper_bound_examples() -> None:
    import zlib

    for size in (0, 1, 1024, 2_000_000):
        assert len(zlib.compress(os.urandom(size), level=1)) <= RUN.compress_bound(size)


def test_token_identity_hash_uses_compact_flat_json() -> None:
    assert RUN.token_ids_sha256([1, 22, 333]) == hashlib.sha256(b"[1,22,333]").hexdigest()


def test_capture_storage_preflight_compacts_backing_storage_and_rejects_nonfinite() -> None:
    class Storage:
        def __init__(self, size: int) -> None:
            self.size = size

        def nbytes(self) -> int:
            return self.size

    class Tensor:
        def __init__(self, storage_bytes: int, finite: bool = True) -> None:
            self.storage_bytes, self.finite = storage_bytes, finite

        def numel(self) -> int:
            return 4

        def element_size(self) -> int:
            return 2

        def is_contiguous(self) -> bool:
            return True

        def storage_offset(self) -> int:
            return 0

        def untyped_storage(self) -> Storage:
            return Storage(self.storage_bytes)

        def clone(self, *, memory_format: Any) -> Tensor:
            assert memory_format == "contiguous"
            return Tensor(8, self.finite)

    class Finite:
        def __init__(self, value: bool) -> None:
            self.value = value

        def all(self) -> Finite:
            return self

        def item(self) -> bool:
            return self.value

    class Torch:
        contiguous_format = "contiguous"

        @staticmethod
        def isfinite(tensor: Tensor) -> Finite:
            return Finite(tensor.finite)

    prepared, payload = RUN.prepare_capture_for_storage(
        {"source": Tensor(80), "target": Tensor(8)}, Torch(),
    )
    assert payload == 16 and prepared["source"].untyped_storage().nbytes() == 8
    with pytest.raises(ValueError, match="nonfinite"):
        RUN.prepare_capture_for_storage(
            {"source": Tensor(8, False), "target": Tensor(8)}, Torch(),
        )


def test_remaining_disk_admission_fails_closed(tmp_path: Path) -> None:
    frozen = bounds(cases())
    protocol = {"capture_bounds": frozen}
    required = frozen["totals"]["phase_peak_bytes"]
    assert RUN.admit_remaining(protocol, tmp_path / "future", 0, required)["required_bytes"] == required
    with pytest.raises(RuntimeError, match="admission failed"):
        RUN.admit_remaining(protocol, tmp_path / "future", 0, required - 1)
    later = RUN.admit_remaining(protocol, tmp_path / "future", 128, required)
    assert later["required_bytes"] < required


def test_execute_child_records_success_and_failure(tmp_path: Path) -> None:
    success = tmp_path / "success"
    assert RUN.execute_child({}, {}, success, lambda *_: {"captures": 256}) == 0
    assert json.loads((success / "DONE.json").read_text())["captures"] == 256
    failure = tmp_path / "failure"

    def fail(*_args: Any) -> dict[str, Any]:
        raise RuntimeError("capture failed")

    assert RUN.execute_child({}, {}, failure, fail) == 1
    assert "capture failed" in (failure / "FAILED.json").read_text()


def test_execute_child_records_committed_shard_without_retry(tmp_path: Path) -> None:
    class Committed(RuntimeError):
        committed = True
        destination = tmp_path / "capture/shards/00003.pt.zlib"
        codec_metadata = {"compressed": {"bytes": 17}}
        verified_raw_metadata = {"bytes": 19, "sha256": "a" * 64}
        reason = "metadata mismatch"

    def fail(*_args: Any) -> dict[str, Any]:
        raise Committed("published")

    output = tmp_path / "capture"
    assert RUN.execute_child({}, {}, output, fail) == 1
    record = json.loads((output / "FAILED.json").read_text())["committed_capture"]
    assert record["committed"] is True and record["retry_permitted"] is False
    assert record["destination"].endswith("00003.pt.zlib")


@pytest.mark.parametrize("failure", ["bound", "progress"])
def test_post_append_failure_records_complete_committed_entry_and_preserves_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    entry = {
        "index": 0, "case_id": "case-a", "path": "shards/00000.pt.zlib",
        "codec": {
            "raw": {"bytes": 80, "sha256": "a" * 64},
            "compressed": {"bytes": 40, "sha256": "b" * 64},
        },
        "source": {"shape": [1, 2, 3], "dtype": "torch.bfloat16"},
        "target": {"shape": [1, 2, 3], "dtype": "torch.bfloat16"},
        "source_tokens": 3, "target_tokens": 2,
    }
    if failure == "progress":
        monkeypatch.setattr(
            RUN, "append_jsonl",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("journal failed")),
        )

    def fail_after_append(_protocol: Any, _validated: Any, output: Path) -> dict[str, Any]:
        destination = output / entry["path"]
        destination.parent.mkdir()
        destination.write_bytes(b"published-shard")
        bound = {"serialized_raw_max_bytes": 79 if failure == "bound" else 80,
                 "compressed_max_bytes": 40}
        RUN.record_committed_capture(
            output, index=0, case_id="case-a", entry=entry, bound=bound,
            admission={"free_bytes": 1}, metadata_max_bytes=1_000_000,
        )
        pytest.fail("post-append failure was accepted")

    output = tmp_path / failure
    assert RUN.execute_child({}, {}, output, fail_after_append) == 1
    destination = output / entry["path"]
    assert destination.read_bytes() == b"published-shard"
    committed = json.loads((output / "FAILED.json").read_text())["committed_capture"]
    assert committed["destination"] == str(destination)
    assert committed["entry"] == entry
    assert committed["codec_metadata"] == entry["codec"]
    assert committed["verified_raw_metadata"] == entry["codec"]["raw"]
    assert committed["retry_permitted"] is False


@pytest.mark.parametrize("failure", ["parameter", "checkpoint", "budget"])
def test_final_manifest_invariant_failures_publish_nothing_and_cleanup_verification(
    tmp_path: Path, failure: str,
) -> None:
    output = tmp_path / failure
    output.mkdir()
    provisional = output / ".capture-manifest.verify.json"
    scratch = output / ".verify-spool"
    provisional.write_text("provisional")
    scratch.mkdir()
    RUN.cleanup_manifest_verification(provisional, scratch)

    class Parameter:
        requires_grad = failure == "parameter"
        grad = None
        _version = 0

    manifest = {"schema": "test", "identity": {}, "captures": []}
    payload_bytes = len((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
    budget = payload_bytes - 1 if failure == "budget" else payload_bytes
    checkpoint = tmp_path / f"{failure}-v8.pt"
    checkpoint.write_bytes(b"checkpoint")
    with pytest.raises(ValueError, match="parameters changed|checkpoint changed|storage bound"):
        RUN.publish_capture_manifest(
            output, manifest, metadata_max_bytes=budget,
            frozen_parameters=[(Parameter(), 0)], checkpoint=checkpoint,
            checkpoint_sha=lambda _path: "0" * 64 if failure == "checkpoint" else RUN.V8_SHA,
        )
    assert not (output / "capture-manifest.json").exists()
    assert not provisional.exists() and not scratch.exists()


class Process:
    def __init__(self, child: Path, error: BaseException | None = None) -> None:
        self.child, self.error = child, error
        self.terminated = False

    def wait(self, timeout: int | None = None) -> int:
        if self.error is not None and not self.terminated:
            raise self.error
        if not self.child.exists():
            self.child.mkdir()
            (self.child / "DONE.json").write_text('{"captures":256}')
            (self.child / "exit.json").write_text('{"exit_code":0,"status":"done"}')
        return 0

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.terminated = True


@pytest.mark.parametrize("error", [subprocess.TimeoutExpired("capture", 3600), KeyboardInterrupt()])
def test_orchestrate_reaps_owned_child_on_wait_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException,
) -> None:
    lock = tmp_path / "lock"
    lock.write_text("")
    descriptor = os.open(lock, os.O_RDWR)
    info = lock.stat()
    protocol = {"lock_device": info.st_dev, "lock_inode": info.st_ino}
    monkeypatch.setattr(RUN, "ROOT", Path("/"))
    monkeypatch.setattr(RUN, "CANONICAL_LOCK", lock)
    process = Process(tmp_path / "output/capture", error)
    try:
        assert RUN.orchestrate(tmp_path / "protocol.json", protocol, tmp_path / "output", descriptor,
                               lambda *_args, **_kwargs: process) == 1
        assert process.terminated and (tmp_path / "output/FAILED.json").is_file()
    finally:
        os.close(descriptor)


def test_orchestrate_requires_durable_child_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = tmp_path / "lock"
    lock.write_text("")
    descriptor = os.open(lock, os.O_RDWR)
    info = lock.stat()
    protocol = {"lock_device": info.st_dev, "lock_inode": info.st_ino}
    monkeypatch.setattr(RUN, "ROOT", Path("/"))
    monkeypatch.setattr(RUN, "CANONICAL_LOCK", lock)

    class Silent(Process):
        def wait(self, timeout: int | None = None) -> int:
            return 0

    try:
        assert RUN.orchestrate(tmp_path / "protocol.json", protocol, tmp_path / "output", descriptor,
                               lambda *_args, **_kwargs: Silent(tmp_path / "output/capture")) == 1
    finally:
        os.close(descriptor)


def test_supervisor_artifacts_are_exclusive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(LAUNCH, "HERE", tmp_path)
    with ExitStack() as stack:
        LAUNCH.reserve_artifacts(stack, "capture-v1")
    with ExitStack() as stack, pytest.raises(ValueError, match="exclusive"):
        LAUNCH.reserve_artifacts(stack, "capture-v1")


def test_launcher_admission_checks_full_phase_peak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    protocol = {"capture_bounds": {"totals": {"phase_peak_bytes": 1000}},
                "min_memory_free_percent": 70}
    monkeypatch.setattr(LAUNCH.shutil, "disk_usage", lambda _path: type("Usage", (), {"free": 999})())
    monkeypatch.setattr(LAUNCH.subprocess, "run", lambda *_args, **_kwargs: type(
        "Result", (), {"stdout": "System-wide memory free percentage: 90%"})())
    with pytest.raises(RuntimeError, match="admission failed"):
        LAUNCH.admit_capture(protocol, tmp_path / "output")


def test_supervisor_times_out_and_reaps_owned_process_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class TimedOut:
        pid = 7311
        waits = 0

        def wait(self, timeout: int | None = None) -> int:
            self.waits += 1
            if self.waits == 1:
                raise subprocess.TimeoutExpired("capture", timeout or 0)
            return 1

    class Old:
        @staticmethod
        def _process_conflicts(_patterns: list[str]) -> list[str]:
            return []

    process = TimedOut()
    alive = {"value": True}
    signals: list[tuple[int, int]] = []

    def killpg(group: int, sent: int) -> None:
        signals.append((group, sent))
        alive["value"] = False

    monkeypatch.setattr(LAUNCH.os, "killpg", killpg)
    monkeypatch.setattr(LAUNCH, "process_group_alive", lambda _group: alive["value"])
    with ExitStack() as stack:
        streams = {
            name: stack.enter_context((tmp_path / f"{name}.json").open("x"))
            for name in ("launch", "exit")
        }
        assert LAUNCH.supervise(
            process, streams, {"schema": "test", "driver_process_group": process.pid}, Old(),
            {"capture_timeout_seconds": 3600, "conflict_process_patterns": []},
        ) == 1
    assert signals == [(process.pid, LAUNCH.signal.SIGTERM)]
    exit_record = json.loads((tmp_path / "exit.json").read_text())
    assert "TimeoutExpired" in exit_record["driver_wait_error"]


def test_launch_record_failure_still_waits_for_owned_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Process:
        pid = 8123
        waited = False

        def wait(self, timeout: int | None = None) -> int:
            assert timeout == LAUNCH.SUPERVISOR_TIMEOUT_SECONDS
            self.waited = True
            return 0

    class Old:
        @staticmethod
        def _process_conflicts(_patterns: list[str]) -> list[str]:
            return []

    process = Process()
    calls = 0
    original = LAUNCH.write_record

    def fail_first(stream: Any, value: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("launch record failed")
        original(stream, value)

    monkeypatch.setattr(LAUNCH, "write_record", fail_first)
    monkeypatch.setattr(LAUNCH, "process_group_alive", lambda _group: False)
    with ExitStack() as stack:
        streams = {
            name: stack.enter_context((tmp_path / f"{name}.json").open("x"))
            for name in ("launch", "exit")
        }
        assert LAUNCH.supervise(
            process, streams, {"schema": "test", "driver_process_group": process.pid}, Old(),
            {"capture_timeout_seconds": 3600, "conflict_process_patterns": []},
        ) == 1
    assert process.waited
    assert "launch record failed" in (tmp_path / "exit.json").read_text()


def test_driver_exit_before_child_reaps_only_owned_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Process:
        pid = 9917

        @staticmethod
        def wait(timeout: int | None = None) -> int:
            return 0

    class Old:
        @staticmethod
        def _process_conflicts(_patterns: list[str]) -> list[str]:
            return []

    alive = {"value": True}
    signals: list[tuple[int, int]] = []

    def killpg(group: int, sent: int) -> None:
        signals.append((group, sent))
        alive["value"] = False

    monkeypatch.setattr(LAUNCH.os, "killpg", killpg)
    monkeypatch.setattr(LAUNCH, "process_group_alive", lambda _group: alive["value"])
    process = Process()
    with ExitStack() as stack:
        streams = {
            name: stack.enter_context((tmp_path / f"early-{name}.json").open("x"))
            for name in ("launch", "exit")
        }
        assert LAUNCH.supervise(
            process, streams, {"schema": "test", "driver_process_group": process.pid}, Old(),
            {"capture_timeout_seconds": 3600, "conflict_process_patterns": []},
        ) == 1
    assert signals == [(process.pid, LAUNCH.signal.SIGTERM)]
    assert all(group == process.pid for group, _sent in signals)
