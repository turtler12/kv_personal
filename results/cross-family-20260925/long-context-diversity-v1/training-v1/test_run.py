from __future__ import annotations

import hashlib
import importlib.util
import json
import signal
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


RUN = load("test_diversity_training_run", HERE / "run.py")
LAUNCH = load("test_diversity_training_launch", HERE / "launch.py")


def test_real_frozen_schedule_and_epoch_order() -> None:
    root = HERE.parent
    train = json.loads((root / "data-v1/train-cases.json").read_text())
    dev = json.loads((root / "data-v1/dev-cases.json").read_text())
    RUN.validate_case_schedule(train, dev)
    order = RUN.make_epoch_order(256, 20261005)
    assert len(order) == 2
    assert all(set(epoch) == set(range(256)) for epoch in order)
    assert order == RUN.make_epoch_order(256, 20261005)


def test_selection_rule_baseline_and_earliest_exact_ties() -> None:
    candidates = [
        {"step": step, "accuracy": 0.5, "mean_gold_first_token_nll": 1.0}
        for step in (0, 128, 256, 384, 512)
    ]
    assert RUN.select_candidate(candidates)["step"] == 0
    candidates[1]["accuracy"] = 0.6
    candidates[2]["accuracy"] = 0.6
    assert RUN.select_candidate(candidates)["step"] == 128
    candidates[2]["mean_gold_first_token_nll"] = 0.9
    assert RUN.select_candidate(candidates)["step"] == 256
    candidates[3]["accuracy"] = float("nan")
    with pytest.raises(ValueError, match="metric"):
        RUN.select_candidate(candidates)


def test_semantic_rows_and_selection_summary_require_exact_answer_and_eos() -> None:
    cases = [
        {"answer": "red", "wrong_answer": "blue"},
        {"answer": "red", "wrong_answer": "blue"},
        {"answer": "red", "wrong_answer": "blue"},
    ]
    raw = [
        {"arm": "mapped", "answer": "red", "terminated": False,
         "correct": True, "counterfactual_correct": False, "gold_first_token_nll": 3.0},
        {"arm": "mapped", "answer": "red.", "terminated": True,
         "correct": True, "counterfactual_correct": False, "gold_first_token_nll": 2.0},
        {"arm": "mapped", "answer": "red", "terminated": True,
         "correct": False, "counterfactual_correct": True, "gold_first_token_nll": 1.0},
    ]
    rows = RUN._semantic_rows(raw, cases, "mapped", "selection-step-00000-mapped")
    assert [row["correct"] for row in rows] == [False, False, True]
    assert [row["counterfactual_correct"] for row in rows] == [False, False, False]
    assert RUN._strict_summary(rows) == {
        "accuracy": 1 / 3, "mean_gold_first_token_nll": 2.0,
    }


def test_each_measurement_is_validated_immediately() -> None:
    observed: list[tuple[Any, ...]] = []

    class Scorer:
        @staticmethod
        def _validate_evidence(*args: Any) -> None:
            observed.append(args)

    cases = [{"id": "case"}]
    indexed = {"case": cases[0]}
    measurement = {"rows": []}
    RUN.validate_measurement_evidence(
        Scorer(), cases, indexed, "selection-step-00000-mapped", "mapped", measurement,
    )
    assert observed == [
        (cases, indexed, "selection-step-00000-mapped", "mapped", measurement),
    ]


def test_training_forward_evidence_requires_actual_b1_suffix_and_cache() -> None:
    expected = [
        {"query_index": index, "input_tokens": index + 2, "input_ids_sha256": f"sha-{index}"}
        for index in range(8)
    ]
    rows = [
        {"step": 7, "case_id": "case", "query_index": index, "batch_size": 1,
         "input_tokens": index + 2, "input_ids_sha256": f"sha-{index}",
         "has_cache": True, "cache_length": 1024}
        for index in range(8)
    ]
    RUN.validate_training_forwards(
        rows, [], expected, {"id": "case", "target_prefix_tokens": 1024}, 7,
    )
    rows[4]["has_cache"] = False
    with pytest.raises(ValueError, match="forward evidence"):
        RUN.validate_training_forwards(
            rows, [], expected, {"id": "case", "target_prefix_tokens": 1024}, 7,
        )
    rows[4]["has_cache"] = True
    with pytest.raises(ValueError, match="source model"):
        RUN.validate_training_forwards(
            rows, [{"case_id": "case"}], expected,
            {"id": "case", "target_prefix_tokens": 1024}, 7,
        )


def test_checkpoint_publish_is_exclusive_and_preserves_failed_partial(tmp_path: Path) -> None:
    class Experiment:
        def __init__(self, payload: bytes, fail: bool = False) -> None:
            self.payload, self.fail = payload, fail

        def save(self, path: Path, step: int) -> None:
            path.write_bytes(self.payload + str(step).encode())
            if self.fail:
                raise RuntimeError("save interrupted")

    destination = tmp_path / "step-00128.pt"
    digest = RUN.save_checkpoint_exclusive(Experiment(b"checkpoint"), destination, 128, 100)
    assert destination.is_file() and digest == hashlib.sha256(destination.read_bytes()).hexdigest()
    assert not destination.with_suffix(".pt.partial").exists()
    with pytest.raises(FileExistsError):
        RUN.save_checkpoint_exclusive(Experiment(b"other"), destination, 128, 100)

    failed = tmp_path / "step-00256.pt"
    with pytest.raises(RuntimeError, match="interrupted"):
        RUN.save_checkpoint_exclusive(Experiment(b"partial", fail=True), failed, 256, 100)
    assert not failed.exists() and failed.with_suffix(".pt.partial").read_bytes() == b"partial256"

    oversized = tmp_path / "step-00384.pt"
    with pytest.raises(ValueError, match="partial preserved"):
        RUN.save_checkpoint_exclusive(Experiment(b"x" * 100), oversized, 384, 10)
    assert not oversized.exists() and oversized.with_suffix(".pt.partial").is_file()


def test_checkpoint_postcommit_cleanup_failure_is_durable_and_not_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Experiment:
        @staticmethod
        def save(path: Path, step: int) -> None:
            path.write_bytes(b"checkpoint-" + str(step).encode())

    output = tmp_path / "execution"
    destination = output / "step-00128.pt"
    original_unlink = Path.unlink

    def fail_owned_partial(path: Path, *args: Any, **kwargs: Any) -> None:
        if path == destination.with_suffix(".pt.partial"):
            raise OSError("injected cleanup failure")
        original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_owned_partial)

    def operation() -> dict[str, Any]:
        RUN.save_checkpoint_exclusive(Experiment(), destination, 128, 1000)
        return {}

    assert RUN.execute_stage(output, operation) == 1
    failure = json.loads((output / "FAILED.json").read_text())
    committed = failure["committed_checkpoint"]
    assert committed == {
        "bytes": destination.stat().st_size,
        "committed": True,
        "destination": str(destination),
        "reason": "OSError('injected cleanup failure')",
        "retry_permitted": False,
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "step": 128,
        "temporary": str(destination.with_suffix(".pt.partial")),
    }
    assert destination.is_file() and destination.with_suffix(".pt.partial").is_file()


def test_runtime_metadata_uses_loaded_model_state_and_bound_inputs() -> None:
    class Parameter:
        def __init__(self, dtype: str, device: str = "mps") -> None:
            self.dtype, self.device, self.requires_grad = dtype, device, False

    class Model:
        training = False

        def __init__(self, model_type: str, dtype: str, attention: str) -> None:
            self.config = type("Config", (), {
                "model_type": model_type, "_attn_implementation": attention,
            })()
            self.parameter = Parameter(dtype)

        def parameters(self) -> list[Parameter]:
            return [self.parameter]

    mapper = Model("mapper", "torch.float32", "unused")
    setattr(mapper, "down", type("Down", (), {"shape": (1, 64)})())
    source = Model("llama", "torch.bfloat16", "sdpa")
    target = Model("qwen3", "torch.float16", "eager")
    exp = type("Experiment", (), {
        "source": source, "target": target, "mapper": mapper,
    })()
    binding_names = (
        "runner", "supervisor", "scorer", "microbatch_training", "capture_storage",
        "codec", "frozen_helper", "v8_checkpoint", "capture_manifest",
    )
    protocol = {
        "schema": RUN.SCHEMA,
        "models": {"source": {"path": "source", "files": []},
                   "target": {"path": "target", "files": []}},
        **{name: {"path": name, "bytes": 1, "sha256": "a" * 64} for name in binding_names},
    }
    record = RUN.runtime_metadata(
        exp, protocol, python_version="3.test", torch_version="torch.test",
        transformers_version="transformers.test",
    )
    assert record["source"] == {
        "model_type": "llama", "device": "mps", "dtype": "torch.bfloat16",
        "attention": "sdpa", "training": False, "requires_grad": False,
    }
    assert record["target"]["dtype"] == "torch.float16"
    assert record["mapper"] == {"dtype": "torch.float32", "rank": 64, "normalization": False}
    setattr(target, "training", True)
    with pytest.raises(ValueError, match="runtime contract"):
        RUN.runtime_metadata(
            exp, protocol, python_version="3.test", torch_version="torch.test",
            transformers_version="transformers.test",
        )


def budget() -> dict[str, int]:
    raw = 174_575_621
    return {
        "checkpoint_count": 4, "checkpoint_max_bytes": RUN.CHECKPOINT_MAX_BYTES,
        "decoded_spool_max_bytes": raw, "journal_max_bytes": RUN.JOURNAL_MAX_BYTES,
        "reserve_bytes": RUN.RESERVE_BYTES, "concurrency_headroom_bytes": RUN.HEADROOM_BYTES,
        "phase_peak_bytes": RUN.RESERVE_BYTES + 4 * RUN.CHECKPOINT_MAX_BYTES + raw
        + RUN.JOURNAL_MAX_BYTES + RUN.HEADROOM_BYTES,
    }


def test_training_disk_admission_tracks_remaining_checkpoints(tmp_path: Path) -> None:
    protocol = {"training_storage_budget": budget()}
    required = budget()["phase_peak_bytes"]
    first = RUN.admit_training_resources(protocol, tmp_path, 4, free_bytes=required)
    later = RUN.admit_training_resources(protocol, tmp_path, 2, free_bytes=required)
    assert first["required_bytes"] == required
    assert later["required_bytes"] == required - 2 * RUN.CHECKPOINT_MAX_BYTES
    with pytest.raises(RuntimeError, match="admission failed"):
        RUN.admit_training_resources(protocol, tmp_path, 4, free_bytes=required - 1)


def test_training_journal_bound_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    protocol = {"training_storage_budget": budget()}
    monkeypatch.setattr(RUN, "_journal_bytes", lambda _path: RUN.JOURNAL_MAX_BYTES + 1)
    with pytest.raises(RuntimeError, match="journals"):
        RUN.admit_training_resources(protocol, tmp_path, 0, free_bytes=10**12)


def test_direct_binding_tamper_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "binding.py"
    path.write_text("value = 1\n")
    binding = {"path": str(path), "bytes": path.stat().st_size,
               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    monkeypatch.setattr(RUN, "ROOT", tmp_path)
    assert RUN._direct_binding(binding, "test") == path
    path.write_text("value = 2\n")
    with pytest.raises(ValueError, match="changed"):
        RUN._direct_binding(binding, "test")


def test_case_tracker_rejects_forward_without_case_and_overrun() -> None:
    tracker = RUN.CaseTracker([{"id": "a"}])
    with pytest.raises(RuntimeError, match="no current"):
        _ = tracker.case
    tracker.clear()
    assert tracker.case["id"] == "a"
    with pytest.raises(RuntimeError, match="exceeded"):
        tracker.clear()


def test_execute_stage_records_success_and_failure(tmp_path: Path) -> None:
    success = tmp_path / "success"
    assert RUN.execute_stage(success, lambda: {"steps": 512}) == 0
    assert json.loads((success / "DONE.json").read_text())["steps"] == 512

    def fail() -> dict[str, Any]:
        raise RuntimeError("training failed")

    failure = tmp_path / "failure"
    assert RUN.execute_stage(failure, fail) == 1
    assert "training failed" in (failure / "FAILED.json").read_text()


class Child:
    def __init__(self, output: Path, error: BaseException | None = None) -> None:
        self.output, self.error = output, error
        self.terminated = False

    def wait(self, timeout: int | None = None) -> int:
        if self.error is not None and not self.terminated:
            raise self.error
        if not self.output.exists():
            self.output.mkdir()
            (self.output / "DONE.json").write_text('{"steps":512}')
            (self.output / "exit.json").write_text('{"exit_code":0,"status":"done"}')
        return 0

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.terminated = True


@pytest.mark.parametrize("error", [subprocess.TimeoutExpired("training", 43200), KeyboardInterrupt()])
def test_orchestrate_reaps_owned_child_on_wait_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException,
) -> None:
    output = tmp_path / "output"
    child = Child(output / "training", error)
    monkeypatch.setattr(RUN, "_admit_resources", lambda *_args: {"free": 1})
    assert RUN.orchestrate(tmp_path / "protocol.json", {}, output, 3,
                           lambda *_args, **_kwargs: child) == 1
    assert child.terminated and (output / "FAILED.json").is_file()


def test_orchestrate_requires_durable_child_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Silent(Child):
        def wait(self, timeout: int | None = None) -> int:
            return 0

    output = tmp_path / "output"
    monkeypatch.setattr(RUN, "_admit_resources", lambda *_args: {"free": 1})
    assert RUN.orchestrate(tmp_path / "protocol.json", {}, output, 3,
                           lambda *_args, **_kwargs: Silent(output / "training")) == 1


def test_launcher_admission_uses_full_training_phase_peak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol = {"training_storage_budget": {"phase_peak_bytes": 1000},
                "min_memory_free_percent": 70}
    monkeypatch.setattr(LAUNCH.shutil, "disk_usage", lambda _path: type("Usage", (), {"free": 999})())
    monkeypatch.setattr(LAUNCH.subprocess, "run", lambda *_args, **_kwargs: type(
        "Result", (), {"stdout": "System-wide memory free percentage: 90%"})())
    with pytest.raises(RuntimeError, match="admission failed"):
        LAUNCH.admit_training(protocol, tmp_path / "output")


def test_supervisor_reaps_only_owned_process_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Process:
        pid = 8127
        waits = 0

        def wait(self, timeout: int | None = None) -> int:
            self.waits += 1
            if self.waits == 1:
                raise subprocess.TimeoutExpired("training", timeout or 0)
            return 1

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
    with ExitStack() as stack:
        streams = {name: stack.enter_context((tmp_path / f"{name}.json").open("x"))
                   for name in ("launch", "exit")}
        process = Process()
        assert LAUNCH.supervise(
            process, streams, {"driver_process_group": process.pid}, Old(),
            {"conflict_process_patterns": []},
        ) == 1
    assert signals == [(Process.pid, signal.SIGTERM)]
