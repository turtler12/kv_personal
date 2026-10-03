from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load(name: str) -> Any:
    path = HERE / name
    spec = importlib.util.spec_from_file_location(f"recovery_test_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUN = load("run-v3.py")
LAUNCH = load("launch.py")


def budget_protocol() -> dict[str, Any]:
    return {
        "evaluation_storage_budget": {
            "reserve_bytes": RUN.RESERVE_BYTES,
            "journal_max_bytes": RUN.JOURNAL_MAX_BYTES,
            "concurrency_headroom_bytes": RUN.HEADROOM_BYTES,
            "phase_peak_bytes": RUN.PHASE_PEAK_BYTES,
        },
        "empirical_transient_margin_bytes": RUN.EMPIRICAL_TRANSIENT_MARGIN_BYTES,
        "launch_min_free_bytes": RUN.LAUNCH_MIN_FREE_BYTES,
    }


def test_stage_guard_unchanged_and_launch_margin_additive(tmp_path: Path) -> None:
    protocol = budget_protocol()
    output = tmp_path / "output"
    output.mkdir()
    (output / "journal").write_bytes(b"x" * 100)
    assert RUN.admit_resources(
        protocol, output, free_bytes=RUN.PHASE_PEAK_BYTES - 100,
    )["required_phase_peak_bytes"] == 33_554_432_000
    with pytest.raises(RuntimeError, match="transient margin"):
        RUN.admit_launch(protocol, output, free_bytes=RUN.LAUNCH_MIN_FREE_BYTES - 101)
    assert RUN.admit_launch(
        protocol, output, free_bytes=RUN.LAUNCH_MIN_FREE_BYTES - 100,
    )["launch_min_free_bytes"] == 36_401_033_216


def test_first_two_bases_define_exact_eight_parity_cases() -> None:
    cases = [
        {"id": f"{base}-{bucket}", "base_id": base, "bucket": bucket}
        for base in ("a", "b", "c") for bucket in (90, 256, 512, 1024)
    ]
    assert RUN._expected_parity_ids(cases) == [
        f"{base}-{bucket}" for base in ("a", "b") for bucket in (90, 256, 512, 1024)
    ]


def parity_fixture() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    cases = [{"id": "a", "base_id": "x"}, {"id": "b", "base_id": "y"}]
    raw = [
        {"case": case["id"], "generated_tokens": [index + 4], "terminated": True,
         "gold_first_token_nll": 0.25 + index}
        for index, case in enumerate(cases)
    ]
    target = [
        {"arm": "native", "case_id": case["id"], "batch_size": 1, "input_tokens": 9,
         "input_ids_sha256": case["id"], "has_cache": False, "cache_length": None}
        for case in cases
    ]
    return cases, raw, target, []


def test_native_and_mapped_parity_require_outputs_nll_and_original_journals() -> None:
    original = SimpleNamespace()
    cases, raw, target, source = parity_fixture()
    RUN._validate_parity(original, cases, "native", raw, target, source,
                         list(raw), list(target), list(source))
    raw[0]["generated_tokens"] = [999]
    with pytest.raises(ValueError, match="parity output"):
        RUN._validate_parity(original, cases, "native", raw, target, source,
                             parity_fixture()[1], target, source)
    cases, raw, target, source = parity_fixture()
    raw[0]["gold_first_token_nll"] = float("nan")
    with pytest.raises(ValueError, match="parity output"):
        RUN._validate_parity(SimpleNamespace(), cases, "native", raw, target, source,
                             parity_fixture()[1], target, source)
    cases, raw, target, _ = parity_fixture()
    mapped_source = [
        {"arm": "mapped", "case_id": case["id"], "batch_size": 1, "input_tokens": 7,
         "input_ids_sha256": case["id"], "has_cache": False, "cache_length": None}
        for case in cases
    ]
    mapped_target = [{**row, "arm": "mapped"} for row in target]
    RUN._validate_parity(SimpleNamespace(), cases, "mapped", raw, mapped_target, mapped_source,
                         list(raw), list(mapped_target), list(mapped_source))
    mapped_source[0]["input_tokens"] = 8
    with pytest.raises(ValueError, match="journal"):
        RUN._validate_parity(SimpleNamespace(), cases, "mapped", raw, mapped_target, mapped_source,
                             list(raw), mapped_target,
                             [{**row, "input_tokens": 7} for row in mapped_source])


def test_reused_rows_require_exact_three_arm_matrix(tmp_path: Path) -> None:
    cases = [{"id": str(index)} for index in range(768)]
    raw_paths: dict[str, Path] = {}
    done_paths: dict[str, Path] = {}
    combined: list[dict[str, Any]] = []
    for arm in RUN.COMPLETED_ARMS:
        raw = [{"case": case["id"], "arm": arm} for case in cases]
        raw_path = tmp_path / f"raw-{arm}.jsonl"
        raw_path.write_text("".join(json.dumps(row) + "\n" for row in raw))
        done_path = tmp_path / f"{arm}-DONE.json"
        done_path.write_text(json.dumps({"arm": arm, "rows": 768, "status": "done"}))
        raw_paths[arm], done_paths[arm] = raw_path, done_path
        combined.extend({**row, "semantic": True} for row in raw)
    combined_path = tmp_path / "combined.jsonl"
    combined_path.write_text("".join(json.dumps(row) + "\n" for row in combined))
    target_journal = tmp_path / "target.jsonl"
    target_journal.write_text("".join(
        json.dumps({"arm": arm}) + "\n" for arm in RUN.COMPLETED_ARMS
    ))
    source_journal = tmp_path / "source.jsonl"
    source_journal.write_text("".join(json.dumps({"arm": "mapped"}) + "\n" for _ in range(768)))
    paths = {"original_target_forwards": target_journal, "original_source_forwards": source_journal,
             "original_combined_rows": combined_path}

    class Original:
        @staticmethod
        def _validate_arm(*_args: Any) -> None:
            pass

        @staticmethod
        def _semantic_rows(raw: list[dict[str, Any]], _arm: str) -> list[dict[str, Any]]:
            return [{**row, "semantic": True} for row in raw]

    reused, _raw = RUN._validate_reused(
        Original(), cases, paths, raw_paths, done_paths, tmp_path / "original",
    )
    assert len(reused) == 2304
    with combined_path.open("a") as stream:
        stream.write(json.dumps({"case": "extra", "arm": "native"}) + "\n")
    with pytest.raises(ValueError, match="semantic rows changed|exactly three"):
        RUN._validate_reused(Original(), cases, paths, raw_paths, done_paths, tmp_path / "original")


def test_reused_rows_reject_foreign_forward_journal_arm(tmp_path: Path) -> None:
    journal = tmp_path / "target.jsonl"
    journal.write_text('{"arm":"native"}\n{"arm":"foreign"}\n')
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(ValueError, match="foreign or reordered"):
        RUN._validate_reused(
            SimpleNamespace(), [],
            {"original_target_forwards": journal, "original_source_forwards": empty,
             "original_combined_rows": empty}, {}, {}, tmp_path,
        )


def test_reused_rows_reject_remaining_arm_artifact_in_child_output(tmp_path: Path) -> None:
    (tmp_path / "raw-wrong_source-rows.jsonl").write_text("preserved partial")
    target = tmp_path / "target.jsonl"
    target.write_text('{"arm":"native"}\n{"arm":"split_native"}\n{"arm":"mapped"}\n')
    source = tmp_path / "source.jsonl"
    source.write_text("".join('{"arm":"mapped"}\n' for _ in range(768)))
    combined = tmp_path / "combined.jsonl"
    combined.write_text("")

    class Original:
        @staticmethod
        def _validate_arm(*_args: Any) -> None:
            pass

        @staticmethod
        def _semantic_rows(_raw: list[dict[str, Any]], _arm: str) -> list[dict[str, Any]]:
            return []

    raw_paths, done_paths = {}, {}
    for arm in RUN.COMPLETED_ARMS:
        raw_paths[arm] = tmp_path / f"raw-{arm}.jsonl"
        raw_paths[arm].write_text("")
        done_paths[arm] = tmp_path / f"{arm}-DONE.json"
        done_paths[arm].write_text(json.dumps({"arm": arm, "rows": 768, "status": "done"}))
    with pytest.raises(ValueError, match="unreviewed remaining arm"):
        RUN._validate_reused(
            Original(), [], {"original_target_forwards": target,
                             "original_source_forwards": source,
                             "original_combined_rows": combined},
            raw_paths, done_paths, tmp_path,
        )


def test_original_parent_child_routing_and_release_are_fail_closed(tmp_path: Path) -> None:
    parent = tmp_path / "mps-v1"
    child = parent / "evaluation"
    child.mkdir(parents=True)
    parent_failed, child_failed = parent / "FAILED.json", child / "FAILED.json"
    parent_failed.write_text("{}")
    child_failed.write_text("{}")
    paths = {"original_parent_failed": parent_failed, "original_failed": child_failed}
    protocol = {"original_output": str(child), "lock_device": 17, "lock_inode": 19}
    assert RUN._original_outputs(paths, protocol) == (parent, child)
    with pytest.raises(ValueError, match="relationship"):
        RUN._original_outputs(paths, {**protocol, "original_output": str(parent)})
    release = {
        "schema": "cross-family-heldout-failed-process-release/v1",
        "exec_exit_code": 1, "original_run_status": "failed", "new_job_launched": False,
        "original_supervisor_released_flag": False,
        "physical_owned_process_release_verified": True,
        "owned_pids": [{"pid": pid, "absent": True} for pid in (45497, 45501, 45530)],
        "canonical_lock": {"device": 17, "inode": 19,
                           "acquired_and_released_without_unlink": True},
    }
    RUN._validate_original_release(release, protocol)
    release["owned_pids"] = []
    with pytest.raises(ValueError, match="release is incomplete"):
        RUN._validate_original_release(release, protocol)


def test_bad_binding_blocks_module_import_side_effect(tmp_path: Path) -> None:
    marker = tmp_path / "imported"
    module = tmp_path / "module.py"
    module.write_text(f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n")
    binding = {"path": str(module), "bytes": module.stat().st_size, "sha256": "0" * 64}
    with pytest.raises(ValueError, match="binding changed"):
        path = RUN.binding_path(binding, "original runner")
        RUN.load_module("must_not_import", path)
    assert not marker.exists()


def test_execute_stage_preserves_success_and_failure(tmp_path: Path) -> None:
    success = tmp_path / "success"
    assert RUN.execute_stage(success, lambda: {"total_scored_rows": 6144}) == 0
    assert RUN._completed(success)
    failed = tmp_path / "failed"

    def fail() -> dict[str, Any]:
        raise RuntimeError("controlled")

    assert RUN.execute_stage(failed, fail) == 1
    assert "controlled" in (failed / "FAILED.json").read_text()


class FakeProcess:
    def __init__(self, child: Path, *, wait_error: BaseException | None = None) -> None:
        self.child = child
        self.wait_error = wait_error
        self.terminated = False
        self.killed = False

    def wait(self, timeout: int | None = None) -> int:
        if self.wait_error is not None and not self.terminated:
            raise self.wait_error
        if not self.child.exists():
            self.child.mkdir()
            (self.child / "DONE.json").write_text('{"total_scored_rows":6144}\n')
            (self.child / "exit.json").write_text('{"exit_code":0,"status":"done"}\n')
        return 0

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


def test_orchestrate_requires_completion_and_reaps_wait_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(RUN, "_admit_parent", lambda *_args: {"admitted": 1})
    good = tmp_path / "good"
    assert RUN.orchestrate(tmp_path / "protocol.json", {}, good, 7,
                           lambda *_args, **_kwargs: FakeProcess(good / "evaluation")) == 0
    bad = tmp_path / "bad"
    process = FakeProcess(bad / "evaluation", wait_error=OSError("wait failed"))
    assert RUN.orchestrate(tmp_path / "protocol.json", {}, bad, 7,
                           lambda *_args, **_kwargs: process) == 1
    assert process.terminated and not process.killed


def test_launcher_spawn_failure_is_durable_and_closes_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = tmp_path / "runner.py"
    runner.write_text("")
    protocol_path, review_path = tmp_path / "protocol.json", tmp_path / "review.json"
    protocol_path.write_text(json.dumps({
        "old_driver": {"path": "old.py"}, "runner": {"path": str(runner)},
        "supervisor": {"path": str(Path(LAUNCH.__file__).resolve())},
        "output_root": "output", "conflict_process_patterns": ["recovery"],
    }))
    review_path.write_text('{"verdict":"APPROVE_CPU_READINESS","protocol_sha256":"protocol"}')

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
            return "protocol" if path == protocol_path else "review"

        @staticmethod
        def _open_canonical_lock(_protocol: dict[str, Any]) -> Lock:
            return lock

        @staticmethod
        def _process_conflicts(_patterns: list[str]) -> list[str]:
            return []

    monkeypatch.setattr(LAUNCH, "ROOT", tmp_path)
    monkeypatch.setattr(LAUNCH, "HERE", tmp_path)
    monkeypatch.setattr(LAUNCH, "verify_file_binding", lambda *_args: tmp_path / "old.py")
    monkeypatch.setattr(LAUNCH, "_module", lambda _path: Old())
    monkeypatch.setattr(LAUNCH.fcntl, "flock", lambda *_args: None)
    monkeypatch.setattr(LAUNCH, "admit_evaluation", lambda *_args: {"admitted": 1})
    monkeypatch.setattr(LAUNCH.subprocess, "Popen",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("spawn failed")))
    monkeypatch.setattr(sys, "argv", ["launch.py", "--protocol", str(protocol_path),
                                       "--review", str(review_path)])
    assert LAUNCH.main() == 1
    launch = json.loads((tmp_path / "output-launch.json").read_text())
    exit_record = json.loads((tmp_path / "output-supervisor-exit.json").read_text())
    assert "spawn failed" in launch["spawn_error"]
    assert exit_record["exit_code"] == 1 and lock.closed


def test_launch_admission_uses_empirical_total(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(LAUNCH.shutil, "disk_usage",
                        lambda _path: SimpleNamespace(free=RUN.LAUNCH_MIN_FREE_BYTES - 1))
    monkeypatch.setattr(LAUNCH.subprocess, "run",
                        lambda *_args, **_kwargs: SimpleNamespace(stdout="System-wide memory free percentage: 99%"))
    with pytest.raises(RuntimeError, match="admission failed"):
        LAUNCH.admit_evaluation({"launch_min_free_bytes": RUN.LAUNCH_MIN_FREE_BYTES,
                                 "min_memory_free_percent": 70}, tmp_path / "output")


def test_protocol_constants_cover_only_remaining_controls() -> None:
    assert RUN.ALL_ARMS == (
        "native", "split_native", "mapped", "wrong_source", "wrong_native",
        "targetzero", "no_context", "sourcezero",
    )
    assert RUN.REMAINING_ARMS == ("wrong_source", "wrong_native", "targetzero", "no_context", "sourcezero")
    assert set(RUN.REMAINING_ARMS) & set(RUN.COMPLETED_ARMS) == set()


def test_mode_specific_output_paths_accept_only_exact_parent_or_child(tmp_path: Path) -> None:
    parent = tmp_path / "mps-v2"
    child = parent / "evaluation"
    protocol = {"output_root": str(parent)}
    RUN._validate_output_path(protocol, parent, child_mode=False)
    RUN._validate_output_path(protocol, child, child_mode=True)
    with pytest.raises(ValueError, match="parent output"):
        RUN._validate_output_path(protocol, child, child_mode=False)
    with pytest.raises(ValueError, match="child evaluation output"):
        RUN._validate_output_path(protocol, parent, child_mode=True)
    with pytest.raises(ValueError, match="child evaluation output"):
        RUN._validate_output_path(protocol, child / "mutated", child_mode=True)


def test_v3_child_conflict_pattern_is_mandatory() -> None:
    RUN._validate_conflict_patterns({
        "conflict_process_patterns": ["evaluation-recovery-v1/run-v3.py --child"],
    })
    with pytest.raises(ValueError, match="patterns"):
        RUN._validate_conflict_patterns({
            "conflict_process_patterns": ["evaluation-recovery-v1/run.py --child"],
        })


@pytest.mark.parametrize(
    ("mode", "suffix", "child_mode", "expected_code"),
    [
        ("--validate-only", "", False, 0),
        ("--run", "", False, 41),
        ("--child", "evaluation", True, 37),
    ],
)
def test_main_forwards_cli_mode_to_exact_output_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, suffix: str,
    child_mode: bool, expected_code: int,
) -> None:
    parent = tmp_path / "mps-v2"
    output = parent / suffix if suffix else parent
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps({"output_root": str(parent)}))
    observed: list[tuple[Path, bool, bool]] = []

    class Original:
        @staticmethod
        def _validate_lock_fd(_protocol: dict[str, Any], _fd: int) -> None:
            pass

    def validate(protocol: dict[str, Any], path: Path, *, child_mode: bool = False,
                 output_may_exist: bool = False) -> dict[str, Any]:
        RUN._validate_output_path(protocol, path, child_mode=child_mode)
        observed.append((path, child_mode, output_may_exist))
        return {"original": Original()}

    monkeypatch.setattr(RUN, "validate_protocol", validate)
    monkeypatch.setattr(RUN, "execute_stage", lambda *_args: 37)
    monkeypatch.setattr(RUN, "orchestrate", lambda *_args: 41)
    argv = ["run-v3.py", mode, "--protocol", str(protocol_path), "--output", str(output)]
    if mode != "--validate-only":
        argv.extend(["--lock-fd", "7"])
    monkeypatch.setattr(sys, "argv", argv)
    assert RUN.main() == expected_code
    assert observed == [(output, child_mode, child_mode)]


def test_real_completed_artifacts_replay_frozen_arm_validator() -> None:
    heldout = HERE.parent
    original = RUN.load_module("recovery_test_real_original", heldout / "run.py")
    protocol = json.loads((heldout / "protocol-v2.json").read_text())
    cases_path = Path(protocol["cases"]["path"])
    cases_path = cases_path if cases_path.is_absolute() else RUN.ROOT / cases_path
    cases = json.loads(cases_path.read_text())
    evaluated = heldout / "mps-v1/evaluation"
    paths = {
        "original_target_forwards": evaluated / "target-forwards.jsonl",
        "original_source_forwards": evaluated / "source-forwards.jsonl",
        "original_combined_rows": evaluated / "combined-rows.jsonl",
    }
    raw = {arm: evaluated / f"raw-{arm}-rows.jsonl" for arm in RUN.COMPLETED_ARMS}
    done = {arm: evaluated / f"{arm}-DONE.json" for arm in RUN.COMPLETED_ARMS}
    reused, raw_by_arm = RUN._validate_reused(original, cases, paths, raw, done, evaluated)
    assert len(reused) == 2304
    assert {arm: len(rows) for arm, rows in raw_by_arm.items()} == {
        "native": 768, "split_native": 768, "mapped": 768,
    }
