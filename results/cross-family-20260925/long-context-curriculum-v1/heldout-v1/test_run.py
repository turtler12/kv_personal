from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def _load(name: str) -> Any:
    path = HERE / name
    spec = importlib.util.spec_from_file_location(f"test_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUN = _load("run.py")
LAUNCH = _load("launch.py")


def cases() -> list[dict[str, Any]]:
    return [
        {"id": f"case-{index}", "target_prefix_tokens": 90,
         "target_suffix_tokens": 4, "source_prefix_tokens": 75,
         "target_prefix_ids_sha256": RUN._ids_digest(list(range(90))),
         "target_suffix_ids_sha256": RUN._ids_digest([90, 91, 92, 93]),
         "target_full_ids_sha256": RUN._ids_digest(list(range(94))),
         "target_wrong_full_ids_sha256": RUN._ids_digest(list(range(100, 194))),
         "target_empty_ids_sha256": RUN._ids_digest([90, 91, 92, 93]),
         "source_prefix_ids_sha256": RUN._ids_digest(list(range(75))),
         "source_wrong_prefix_ids_sha256": RUN._ids_digest(list(range(200, 275)))}
        for index in range(768)
    ]


def hook_rows(rows: list[dict[str, Any]], arm: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    target = [
        {"arm": arm, "case_id": row["case"], "batch_size": 1,
         "input_tokens": 4, "input_ids_sha256": RUN._ids_digest([90, 91, 92, 93]),
         "has_cache": True, "cache_length": 90}
        for row in rows
    ]
    source = [
        {"arm": arm, "case_id": row["case"], "batch_size": 1, "input_tokens": 75,
         "input_ids_sha256": RUN._ids_digest(list(range(75))),
         "has_cache": False, "cache_length": None}
        for row in rows
    ]
    return target, source


def test_validate_mapped_geometry_and_rejects_prefix_forward() -> None:
    frozen = cases()
    rows = [{"case": case["id"], "arm": "mapped", "target_forward_lengths": [4],
             "generated_tokens": [], "terminated": True} for case in frozen]
    target, source = hook_rows(rows, "mapped")
    RUN._validate_arm(frozen, "mapped", "mapped", rows, target, source, [])
    target[9]["input_tokens"] = 90
    with pytest.raises(ValueError, match="journal"):
        RUN._validate_arm(frozen, "mapped", "mapped", rows, target, source, [])


def test_sourcezero_must_be_zero_before_mapper_and_in_case_order() -> None:
    frozen = cases()
    rows = [{"case": case["id"], "arm": "mapped", "target_forward_lengths": [4],
             "generated_tokens": [], "terminated": True} for case in frozen]
    target, source = hook_rows(rows, "sourcezero")
    zero = [{"arm": "sourcezero", "case_id": case["id"], "adapter_input_abs_max": 0.0} for case in frozen]
    RUN._validate_arm(frozen, "sourcezero", "mapped", rows, target, source, zero)
    zero[0]["adapter_input_abs_max"] = 1e-8
    with pytest.raises(ValueError, match="physically zero"):
        RUN._validate_arm(frozen, "sourcezero", "mapped", rows, target, source, zero)


def test_targetzero_requires_zero_content_before_cache_construction() -> None:
    frozen = cases()
    rows = [{"case": case["id"], "arm": "zero", "target_forward_lengths": [4],
             "generated_tokens": [], "terminated": True} for case in frozen]
    target, source = hook_rows(rows, "targetzero")
    audit = [{"arm": "targetzero", "case_id": case["id"], "target_content_abs_max": 0.0} for case in frozen]
    RUN._validate_arm(frozen, "targetzero", "zero", rows, target, source, [], audit)
    audit[-1]["target_content_abs_max"] = 0.25
    with pytest.raises(ValueError, match="targetzero content"):
        RUN._validate_arm(frozen, "targetzero", "zero", rows, target, source, [], audit)


def test_decode_audit_requires_generated_token_identity_and_cache_growth() -> None:
    frozen = cases()
    rows = [{"case": case["id"], "arm": "mapped", "target_forward_lengths": [4, 1],
             "generated_tokens": [777], "terminated": True} for case in frozen]
    target, source = hook_rows(rows, "mapped")
    expanded = []
    for initial in target:
        expanded.extend([initial, {"case_id": initial["case_id"], "batch_size": 1,
                                  "arm": "mapped",
                                  "input_tokens": 1, "input_ids_sha256": RUN._ids_digest([777]),
                                  "has_cache": True, "cache_length": 94}])
    RUN._validate_arm(frozen, "mapped", "mapped", rows, expanded, source, [])
    expanded[1]["cache_length"] = 93
    with pytest.raises(ValueError, match="decode token/cache"):
        RUN._validate_arm(frozen, "mapped", "mapped", rows, expanded, source, [])


def test_split_native_distinguishes_prefix_prefill_from_suffix() -> None:
    frozen = cases()
    rows = [{"case": case["id"], "arm": "split_native", "target_forward_lengths": [90, 4],
             "generated_tokens": [], "terminated": True} for case in frozen]
    target = []
    for case in frozen:
        target.extend([
            {"case_id": case["id"], "batch_size": 1, "input_tokens": 90,
             "arm": "split_native",
             "input_ids_sha256": RUN._ids_digest(list(range(90))),
             "has_cache": False, "cache_length": None},
            {"case_id": case["id"], "batch_size": 1, "input_tokens": 4,
             "arm": "split_native",
             "input_ids_sha256": RUN._ids_digest([90, 91, 92, 93]),
             "has_cache": True, "cache_length": 90},
        ])
    RUN._validate_arm(frozen, "split_native", "split_native", rows, target, [], [])
    target[1]["cache_length"] = 89
    with pytest.raises(ValueError, match="suffix cache"):
        RUN._validate_arm(frozen, "split_native", "split_native", rows, target, [], [])


def test_semantic_rows_preserve_raw_arm_without_timing_claims() -> None:
    result = list(RUN._semantic_rows([{"case": "x", "arm": "zero", "ttft_ms": 1.2,
                                      "total_ms": 2.3, "generated_tokens": [1]}], "targetzero"))
    assert result == [{"case": "x", "arm": "targetzero", "raw_arm": "zero",
                       "generated_tokens": [1], "quality_certified": False,
                       "route_qualification": False}]


def test_execute_child_preserves_failure_and_success(tmp_path: Path) -> None:
    successful = tmp_path / "success"
    assert RUN.execute_child({}, {}, successful, lambda *_: {"rows": 6144}) == 0
    assert json.loads((successful / "DONE.json").read_text())["rows"] == 6144
    assert json.loads((successful / "exit.json").read_text())["exit_code"] == 0

    failed = tmp_path / "failed"

    def boom(*_args: Any) -> dict[str, Any]:
        raise RuntimeError("finite failure")

    assert RUN.execute_child({}, {}, failed, boom) == 1
    assert "finite failure" in (failed / "FAILED.json").read_text()
    assert not (failed / "DONE.json").exists()


class FakeProcess:
    def __init__(self, child: Path, *, timeout: bool = False, durable: bool = True) -> None:
        self.child = child
        self.timeout = timeout
        self.durable = durable
        self.terminated = False
        self.killed = False

    def wait(self, timeout: int | None = None) -> int:
        if self.timeout and not self.terminated:
            raise subprocess.TimeoutExpired("child", 0 if timeout is None else timeout)
        if self.durable and not (self.child / "DONE.json").exists():
            self.child.mkdir()
            (self.child / "DONE.json").write_text('{"rows": 6144}\n')
            (self.child / "exit.json").write_text('{"exit_code": 0, "status": "done"}\n')
        return 0

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


def test_orchestrate_requires_durable_child_completion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = tmp_path / "lock"
    lock.write_text("")
    descriptor = os.open(lock, os.O_RDWR)
    stat_result = lock.stat()
    protocol = {"lock_device": stat_result.st_dev, "lock_inode": stat_result.st_ino}
    monkeypatch.setattr(RUN, "CANONICAL_LOCK", lock)
    monkeypatch.setattr(RUN, "ROOT", Path("/"))
    try:
        output = tmp_path / "good"
        assert RUN.orchestrate(tmp_path / "protocol.json", protocol, {}, output, descriptor,
                               lambda *_args, **_kwargs: FakeProcess(output / "evaluation")) == 0
        bad = tmp_path / "bad"
        assert RUN.orchestrate(tmp_path / "protocol.json", protocol, {}, bad, descriptor,
                               lambda *_args, **_kwargs: FakeProcess(bad / "evaluation", durable=False)) == 1
        assert (bad / "FAILED.json").is_file()
    finally:
        os.close(descriptor)


def test_orchestrate_terminates_only_owned_timed_out_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = tmp_path / "lock"
    lock.write_text("")
    descriptor = os.open(lock, os.O_RDWR)
    stat_result = lock.stat()
    protocol = {"lock_device": stat_result.st_dev, "lock_inode": stat_result.st_ino}
    monkeypatch.setattr(RUN, "CANONICAL_LOCK", lock)
    monkeypatch.setattr(RUN, "ROOT", Path("/"))
    process: FakeProcess | None = None

    def popen(*_args: Any, **_kwargs: Any) -> FakeProcess:
        nonlocal process
        process = FakeProcess(tmp_path / "timeout" / "evaluation", timeout=True, durable=False)
        return process

    try:
        assert RUN.orchestrate(tmp_path / "protocol.json", protocol, {}, tmp_path / "timeout",
                               descriptor, popen) == 1
        assert process is not None and process.terminated and not process.killed
    finally:
        os.close(descriptor)


@pytest.mark.parametrize("failure", [OSError("wait failed"), KeyboardInterrupt()])
def test_orchestrate_reaps_owned_child_on_unexpected_wait_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: BaseException,
) -> None:
    lock = tmp_path / "lock"
    lock.write_text("")
    descriptor = os.open(lock, os.O_RDWR)
    stat_result = lock.stat()
    protocol = {"lock_device": stat_result.st_dev, "lock_inode": stat_result.st_ino}
    monkeypatch.setattr(RUN, "CANONICAL_LOCK", lock)
    monkeypatch.setattr(RUN, "ROOT", Path("/"))

    class FailedWaitProcess(FakeProcess):
        def wait(self, timeout: int | None = None) -> int:
            if not self.terminated:
                raise failure
            return 1

    process = FailedWaitProcess(tmp_path / "failed-wait" / "evaluation", durable=False)
    try:
        result = RUN.orchestrate(tmp_path / "protocol.json", protocol, {}, tmp_path / "failed-wait",
                                 descriptor, lambda *_args, **_kwargs: process)
        assert result == 1
        assert process.terminated is True
        assert (tmp_path / "failed-wait" / "FAILED.json").is_file()
    finally:
        os.close(descriptor)


def test_supervisor_reservation_is_exclusive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(LAUNCH, "HERE", tmp_path)
    from contextlib import ExitStack

    with ExitStack() as stack:
        LAUNCH.reserve_artifacts(stack, "mps-v1")
    with ExitStack() as stack, pytest.raises(ValueError, match="exclusive"):
        LAUNCH.reserve_artifacts(stack, "mps-v1")


def test_case_tracker_rejects_extra_archived_case() -> None:
    tracker = RUN.CaseTracker([{"id": "one"}])
    tracker.clear()
    assert tracker.case["id"] == "one"
    with pytest.raises(RuntimeError, match="exceeded"):
        tracker.clear()


def test_target_hook_groups_must_follow_frozen_case_order() -> None:
    frozen = cases()
    rows = [{"case": case["id"], "arm": "mapped", "target_forward_lengths": [4],
             "generated_tokens": [], "terminated": True} for case in frozen]
    target, source = hook_rows(rows, "mapped")
    target[0], target[1] = target[1], target[0]
    with pytest.raises(ValueError, match="coverage"):
        RUN._validate_arm(frozen, "mapped", "mapped", rows, target, source, [])


def test_source_hook_rejects_cache_or_wrong_geometry() -> None:
    frozen = cases()
    rows = [{"case": case["id"], "arm": "mapped", "target_forward_lengths": [4],
             "generated_tokens": [], "terminated": True} for case in frozen]
    target, source = hook_rows(rows, "mapped")
    source[4]["has_cache"] = True
    source[4]["cache_length"] = 1
    with pytest.raises(ValueError, match="source forward geometry"):
        RUN._validate_arm(frozen, "mapped", "mapped", rows, target, source, [])


def test_model_inventory_detects_corruption(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    config = model / "config.json"
    tokenizer = model / "tokenizer.json"
    config.write_text("{}")
    tokenizer.write_text("{}")

    class Old:
        @staticmethod
        def _binding(binding: dict[str, Any], _label: str) -> Path:
            path = Path(binding["path"])
            if path.stat().st_size != binding["bytes"]:
                raise ValueError("binding changed")
            return path

    def binding(path: Path) -> dict[str, Any]:
        return {"path": str(path), "sha256": "unused", "bytes": path.stat().st_size}

    declared = {"path": str(model), "config": binding(config), "tokenizer_files": [binding(tokenizer)],
                "files": [binding(config), binding(tokenizer)]}
    RUN._validate_model(Old(), declared, "toy")
    tokenizer.write_text("corrupt")
    with pytest.raises(ValueError, match="changed"):
        RUN._validate_model(Old(), declared, "toy")


def test_load_module_registers_real_startup_modules_before_execution() -> None:
    protocol = json.loads((HERE / "protocol-v2.json").read_text())

    def path(binding: dict[str, Any]) -> Path:
        value = Path(binding["path"])
        return value if value.is_absolute() else RUN.ROOT / value

    data = RUN.load_module("heldout_startup_real_data", path(protocol["curriculum_data"]))
    helper = RUN.load_module("heldout_startup_real_helper", path(protocol["frozen_helper"]))
    scorer = RUN.load_module("heldout_startup_real_scorer", path(protocol["scorer"]))
    assert sys.modules["heldout_startup_real_data"] is data
    assert callable(data.source_zero_before_mapper)
    assert tuple(scorer.ARMS) == RUN.ARMS and tuple(scorer.BUCKETS) == RUN.BUCKETS
    implementation = helper.load_archived_implementation(protocol)
    assert callable(implementation.Experiment)
    assert callable(implementation.cache_from_content)


def test_load_module_restores_registration_after_execution_failure(tmp_path: Path) -> None:
    broken = tmp_path / "broken.py"
    broken.write_text("raise RuntimeError('broken import')\n")
    previous = ModuleType("heldout_broken_module")
    sys.modules["heldout_broken_module"] = previous
    with pytest.raises(RuntimeError, match="broken import"):
        RUN.load_module("heldout_broken_module", broken)
    assert sys.modules["heldout_broken_module"] is previous
    sys.modules.pop("heldout_new_broken_module", None)
    with pytest.raises(RuntimeError, match="broken import"):
        RUN.load_module("heldout_new_broken_module", broken)
    assert "heldout_new_broken_module" not in sys.modules


def test_checkpoint_provenance_rejects_heldout_overlap(tmp_path: Path) -> None:
    import torch

    case = {"prefix": "facts", "wrong_prefix": "wrong facts", "suffix": "question", "answer": "red"}
    fingerprint = RUN._digest({key: case[key] for key in ("prefix", "suffix", "answer")})
    checkpoint = tmp_path / "step.pt"
    torch.save({"step": 256, "rank": 64, "alignment": "overlap",
                "seen_cases": [], "seen_prefixes": []}, checkpoint)
    RUN._validate_checkpoint_provenance(checkpoint, [case])
    torch.save({"step": 256, "rank": 64, "alignment": "overlap",
                "seen_cases": [fingerprint], "seen_prefixes": []}, checkpoint)
    with pytest.raises(ValueError, match="overlaps"):
        RUN._validate_checkpoint_provenance(checkpoint, [case])


def test_prior_case_id_overlap_is_rejected(tmp_path: Path) -> None:
    prior = tmp_path / "prior.json"
    prior.write_text('[{"id":"heldout-1","prefix":"old"}]')
    manifest = {"exclusions": {"inputs": [{"path": str(prior)}]}}
    with pytest.raises(ValueError, match="case IDs overlap"):
        RUN._validate_excluded_case_ids(manifest, [{"id": "heldout-1"}])


def test_supervisor_waits_after_launch_record_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(LAUNCH.os, "fsync", lambda _fd: None)
    class BrokenLaunch:
        def write(self, _value: str) -> None:
            raise OSError("disk record failure")

        def flush(self) -> None:
            pass

        def fileno(self) -> int:
            return 1

    class ExitStream:
        def __init__(self) -> None:
            self.value = ""

        def write(self, value: str) -> None:
            self.value += value

        def flush(self) -> None:
            pass

        def fileno(self) -> int:
            return 1

    class Process:
        waited = False

        def wait(self) -> int:
            self.waited = True
            return 0

    process = Process()
    exit_stream = ExitStream()
    old = SimpleNamespace(_process_conflicts=lambda _patterns: [])
    result = LAUNCH.supervise(process, {"launch": BrokenLaunch(), "exit": exit_stream},
                              {"schema": "test"}, old, {"conflict_process_patterns": ["runner"]})
    assert process.waited is True
    assert result == 1
    assert "disk record failure" in exit_stream.value


@pytest.mark.parametrize("failure", [OSError("wait failed"), KeyboardInterrupt()])
def test_supervisor_reaps_owned_driver_on_wait_failure(
    monkeypatch: pytest.MonkeyPatch, failure: BaseException,
) -> None:
    monkeypatch.setattr(LAUNCH.os, "fsync", lambda _fd: None)

    class Stream:
        value = ""

        def write(self, value: str) -> None:
            self.value += value

        def flush(self) -> None:
            pass

        def fileno(self) -> int:
            return 1

    class Process:
        terminated = False

        def wait(self, timeout: int | None = None) -> int:
            if not self.terminated:
                raise failure
            return 1

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            raise AssertionError("terminate was sufficient")

    process = Process()
    exit_stream = Stream()
    result = LAUNCH.supervise(process, {"launch": Stream(), "exit": exit_stream}, {"schema": "test"},
                              SimpleNamespace(_process_conflicts=lambda _patterns: []),
                              {"conflict_process_patterns": ["runner"]})
    assert result == 1
    assert process.terminated is True
    assert type(failure).__name__ in exit_stream.value


def test_launcher_hash_failure_happens_before_popen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    protocol_path = tmp_path / "protocol.json"
    review_path = tmp_path / "review.json"
    protocol_path.write_text(json.dumps({
        "old_driver": {"path": "old.py"}, "runner": {"path": "runner.py"},
        "supervisor": {"path": str(Path(LAUNCH.__file__).resolve())},
    }))
    review_path.write_text('{"verdict":"APPROVE_CPU_READINESS","protocol_sha256":"x"}')

    class Old:
        @staticmethod
        def _binding(binding: dict[str, Any], _label: str) -> Path:
            return Path(binding["path"]).resolve()

        @staticmethod
        def file_sha(_path: Path) -> str:
            raise OSError("hash read failed")

    spawned = False

    def popen(*_args: Any, **_kwargs: Any) -> None:
        nonlocal spawned
        spawned = True

    monkeypatch.setattr(LAUNCH, "_module", lambda _path: Old())
    monkeypatch.setattr(LAUNCH.subprocess, "Popen", popen)
    monkeypatch.setattr(LAUNCH.sys, "argv", ["launch.py", "--protocol", str(protocol_path),
                                              "--review", str(review_path)])
    with pytest.raises(OSError, match="hash read failed"):
        LAUNCH.main()
    assert spawned is False


def test_launcher_holds_lock_until_owned_driver_reaped_and_leaves_unrelated_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = tmp_path / "runner.py"
    runner.write_text("")
    protocol_path = tmp_path / "protocol.json"
    review_path = tmp_path / "review.json"
    protocol_path.write_text(json.dumps({
        "old_driver": {"path": "old.py"}, "runner": {"path": str(runner)},
        "supervisor": {"path": str(Path(LAUNCH.__file__).resolve())},
        "output_root": "output", "conflict_process_patterns": ["heldout-runner"],
    }))
    review_path.write_text('{"verdict":"APPROVE_CPU_READINESS","protocol_sha256":"protocol-hash"}')

    class Lock:
        closed = False

        def fileno(self) -> int:
            return 7

        def close(self) -> None:
            self.closed = True

    lock = Lock()

    class Old:
        @staticmethod
        def _binding(binding: dict[str, Any], _label: str) -> Path:
            return Path(binding["path"]).resolve()

        @staticmethod
        def file_sha(path: Path) -> str:
            return "protocol-hash" if path == protocol_path else "review-hash"

        @staticmethod
        def _open_canonical_lock(_protocol: dict[str, Any]) -> Lock:
            return lock

        @staticmethod
        def _process_conflicts(_patterns: list[str]) -> list[str]:
            return []

        @staticmethod
        def _admit_resources(_protocol: dict[str, Any], _output: Path) -> dict[str, int]:
            return {"admitted": 1}

    unrelated = SimpleNamespace(terminated=False, killed=False)

    class Process:
        pid = 123
        waited = False

        def wait(self) -> int:
            assert lock.closed is False
            self.waited = True
            return 0

    process = Process()
    monkeypatch.setattr(LAUNCH, "ROOT", tmp_path)
    monkeypatch.setattr(LAUNCH, "HERE", tmp_path)
    monkeypatch.setattr(LAUNCH, "_module", lambda _path: Old())
    monkeypatch.setattr(LAUNCH.fcntl, "flock", lambda *_args: None)
    monkeypatch.setattr(LAUNCH.subprocess, "Popen", lambda *_args, **_kwargs: process)
    monkeypatch.setattr(LAUNCH.sys, "argv", ["launch.py", "--protocol", str(protocol_path),
                                              "--review", str(review_path)])
    assert LAUNCH.main() == 0
    assert process.waited is True and lock.closed is True
    assert unrelated.terminated is False and unrelated.killed is False
