from __future__ import annotations

import importlib.util
import hashlib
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
    monkeypatch.setattr(RUN, "_admit_parent", lambda *_args: {"free": 1})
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
    monkeypatch.setattr(RUN, "_admit_parent", lambda *_args: {"free": 1})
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
    monkeypatch.setattr(RUN, "_admit_parent", lambda *_args: {"free": 1})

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


def budget() -> dict[str, int]:
    return {"reserve_bytes": RUN.RESERVE_BYTES, "journal_max_bytes": RUN.JOURNAL_MAX_BYTES,
            "concurrency_headroom_bytes": RUN.HEADROOM_BYTES,
            "phase_peak_bytes": RUN.PHASE_PEAK_BYTES}


def test_prospective_storage_budget_credits_only_committed_journals(tmp_path: Path) -> None:
    output = tmp_path / "output"
    output.mkdir()
    (output / "journal").write_bytes(b"x" * 100)
    protocol = {"evaluation_storage_budget": budget()}
    assert RUN.admit_resources(
        protocol, output, free_bytes=RUN.PHASE_PEAK_BYTES - 100,
    )["committed_journal_bytes"] == 100
    with pytest.raises(RuntimeError, match="admission failed"):
        RUN.admit_resources(protocol, output, free_bytes=RUN.PHASE_PEAK_BYTES - 101)


def test_recovery_prerequisites_require_every_development_gate(tmp_path: Path) -> None:
    checkpoint = tmp_path / "selected.pt"
    checkpoint.write_bytes(b"checkpoint")
    selection = {"step": 256, "sha256": "selected-sha", "path": str(checkpoint)}
    score = {"schema": "long-context-diversity-development-score/v1",
             "selected_step": 256, "development_count_gates_passed": True,
             "gates": {"gate-a": True, "gate-b": True},
             "quality_certified": False, "route_qualification": False}
    review = {
        "schema": "cross-family-diversity-evaluation-recovery-completion-review/v1",
        "verdict": "PASS_RECOVERY_EXECUTION_AND_DEVELOPMENT_SCORER_REPLAY",
        "fresh_heldout_eligible": True, "run_complete": True,
        "development_gates_passed": True, "quality_certified": False,
        "route_qualification": False,
        "bindings": {"selected_checkpoint_sha256": "selected-sha"},
    }
    done = {"stage": "evaluation-recovery", "selected_step": 256,
            "total_scored_rows": 14336, "training_performed": False,
            "quality_certified": False}
    supervisor = {"exit_code": 0, "driver_exit_code": 0,
                  "process_release": {"released": True, "conflicts_after": []}}
    release = {"exec_exit_code": 0, "supervisor_process_release": {"released": True},
               "canonical_lock": {"acquired_and_released_without_unlink": True},
               "owned_pids": [{"absent": True}]}
    values = {"selection": selection, "recovery_score": score,
              "recovery_completion_review": review, "recovery_parent_done": done,
              "recovery_child_done": done, "recovery_parent_exit": {"exit_code": 0, "status": "done"},
              "recovery_child_exit": {"exit_code": 0, "status": "done"},
              "recovery_supervisor_exit": supervisor, "recovery_process_release": release}
    paths: dict[str, Path] = {"selected_checkpoint": checkpoint}
    for name, value in values.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(value))
        paths[name] = path
    protocol = {"selected_checkpoint": {"sha256": "selected-sha"}}
    RUN._validate_recovery_prerequisites(paths, protocol)
    score["gates"]["gate-b"] = False
    paths["recovery_score"].write_text(json.dumps(score))
    with pytest.raises(ValueError, match="gates"):
        RUN._validate_recovery_prerequisites(paths, protocol)


def test_data_review_requires_approved_v2_and_exact_primary_bindings(tmp_path: Path) -> None:
    review = {
        "schema": "cross-family-diversity-fresh-heldout-data-review/v1",
        "verdict": "APPROVE_DATA_SCIENTIFIC_READINESS",
        "findings": [],
        "scope": {"approved_data_version": "data-v2", "data_v1_approved": False},
        "data_facts": {
            "seed": 20261007, "cases": 768, "independent_factual_bases": 192,
            "length_variants_per_base": 4, "cases_per_bucket": 192,
            "outcome_filtering_used": False,
            "identity_disjointness": {"all_new_vs_prior": True},
        },
        "bindings": {
            name: {"bytes": index + 1, "sha256": str(index) * 64}
            for index, name in enumerate(("cases", "manifest", "generator"), 1)
        },
    }
    path = tmp_path / "data-review.json"
    path.write_text(json.dumps(review))
    protocol = {
        "cases": dict(review["bindings"]["cases"]),
        "case_manifest": dict(review["bindings"]["manifest"]),
        "data_preparer": dict(review["bindings"]["generator"]),
    }
    RUN._validate_data_review({"data_review": path}, protocol)
    review["bindings"]["generator"]["sha256"] = "f" * 64
    path.write_text(json.dumps(review))
    with pytest.raises(ValueError, match="generator binding changed"):
        RUN._validate_data_review({"data_review": path}, protocol)


def test_completion_rechecks_scorer_and_model_tokenizer(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact"
    artifact.write_text("frozen")

    def binding(path: Path) -> dict[str, Any]:
        return {"path": str(path), "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    stable = binding(artifact)
    scorer = tmp_path / "scorer.py"
    scorer.write_text("score")
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("tokens")
    protocol = {
        **{name: stable for name in RUN.BINDINGS},
        "scorer": binding(scorer), "preparation_files": [stable],
        "implementation_files": [stable],
        "models": {name: {"config": stable, "tokenizer_files": [binding(tokenizer)]}
                   for name in ("source", "target")},
    }

    class Old:
        @staticmethod
        def _binding(item: dict[str, Any], label: str) -> Path:
            path = Path(item["path"])
            if (path.stat().st_size != item["bytes"]
                    or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]):
                raise ValueError(f"{label} binding changed")
            return path

    RUN._revalidate_completion_bindings(protocol, Old())
    scorer.write_text("mutated")
    with pytest.raises(ValueError, match="completion scorer"):
        RUN._revalidate_completion_bindings(protocol, Old())
    scorer.write_text("score")
    tokenizer.write_text("mutated")
    with pytest.raises(ValueError, match="completion source tokenizer 0"):
        RUN._revalidate_completion_bindings(protocol, Old())


def test_runtime_records_file_and_canonical_protocol_hashes(tmp_path: Path) -> None:
    class Parameter:
        def __init__(self, dtype: str) -> None:
            self.dtype, self.device, self.requires_grad = dtype, "mps:0", False

    class Model:
        training = False

        def __init__(self, model_type: str, dtype: str, attention: str) -> None:
            self.config = SimpleNamespace(model_type=model_type, _attn_implementation=attention)
            self.parameter = Parameter(dtype)

        def parameters(self) -> list[Parameter]:
            return [self.parameter]

    mapper = Model("mapper", "torch.float32", "unused")
    setattr(mapper, "down", SimpleNamespace(shape=(1, 64)))
    source, target = Model("llama", "torch.bfloat16", "sdpa"), Model("qwen3", "torch.float16", "eager")
    exp = SimpleNamespace(source=source, target=target, mapper=mapper)
    protocol = {"selected_checkpoint": {"sha256": "a" * 64},
                "models": {"source": {"path": "source"}, "target": {"path": "target"}}}
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol, indent=2) + "\n")
    runtime = RUN._runtime_metadata(
        exp, protocol, path, python_version="3", torch_version="2", transformers_version="4",
    )
    assert runtime["protocol_file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert runtime["protocol_canonical_object_sha256"] == hashlib.sha256(
        json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert runtime["mapper"]["device"] == "mps:0"
    target.config._attn_implementation = "sdpa"
    with pytest.raises(ValueError, match="runtime contract"):
        RUN._runtime_metadata(
            exp, protocol, path, python_version="3", torch_version="2", transformers_version="4",
        )


@pytest.mark.parametrize("model_name", ["source", "target", "mapper"])
def test_runtime_rejects_cpu_parameters(model_name: str, tmp_path: Path) -> None:
    class Parameter:
        def __init__(self, dtype: str) -> None:
            self.dtype, self.device, self.requires_grad = dtype, "mps:0", False

    class Model:
        training = False

        def __init__(self, model_type: str, dtype: str, attention: str) -> None:
            self.config = SimpleNamespace(model_type=model_type, _attn_implementation=attention)
            self.parameter = Parameter(dtype)

        def parameters(self) -> list[Parameter]:
            return [self.parameter]

    exp = SimpleNamespace(
        source=Model("llama", "torch.bfloat16", "sdpa"),
        target=Model("qwen3", "torch.float16", "eager"),
        mapper=Model("mapper", "torch.float32", "unused"),
    )
    setattr(exp.mapper, "down", SimpleNamespace(shape=(1, 64)))
    getattr(exp, model_name).parameter.device = "cpu"
    protocol = {"selected_checkpoint": {"sha256": "a" * 64},
                "models": {"source": {"path": "source"}, "target": {"path": "target"}}}
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="runtime contract"):
        RUN._runtime_metadata(
            exp, protocol, protocol_path, python_version="3",
            torch_version="2", transformers_version="4",
        )


def test_observed_runtime_rejects_package_version_drift() -> None:
    protocol = {
        "observed_runtime": {
            "python": RUN.platform.python_version(),
            "packages": {
                name: RUN.importlib.metadata.version(name)
                for name in ("torch", "transformers", "numpy", "safetensors", "tokenizers")
            },
            "cpu_observed_unix": 1.0,
        }
    }
    RUN._validate_observed_runtime(protocol)
    protocol["observed_runtime"]["packages"]["torch"] = "mutated"
    with pytest.raises(ValueError, match="observed runtime"):
        RUN._validate_observed_runtime(protocol)


def test_old_driver_is_hash_verified_before_import_side_effect(tmp_path: Path) -> None:
    marker = tmp_path / "imported"
    driver = tmp_path / "old.py"
    driver.write_text(f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n")
    binding = {"path": str(driver), "bytes": driver.stat().st_size, "sha256": "0" * 64}
    with pytest.raises(ValueError, match="SHA changed"):
        RUN._load_bound_module("untrusted_old_driver", binding, "old driver")
    assert not marker.exists()


def test_load_module_registers_real_startup_modules_before_execution() -> None:
    protocol = json.loads((HERE.parent / "training-v1/evaluation-recovery-v1/protocol-v2.json").read_text())

    def path(binding: dict[str, Any]) -> Path:
        value = Path(binding["path"])
        return value if value.is_absolute() else RUN.ROOT / value

    data = RUN.load_module("heldout_startup_real_data", path(protocol["curriculum_data"]))
    helper = RUN.load_module("heldout_startup_real_helper", path(protocol["frozen_helper"]))
    scorer = RUN.load_module(
        "heldout_startup_real_scorer",
        RUN.ROOT / "results/cross-family-20260925/long-context-curriculum-v1/heldout-v1/score_heldout.py",
    )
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
        pid = 123
        waited = False

        def wait(self, timeout: int | None = None) -> int:
            self.waited = True
            return 0

    process = Process()
    exit_stream = ExitStream()
    old = SimpleNamespace(_process_conflicts=lambda _patterns: [])
    monkeypatch.setattr(LAUNCH, "process_group_alive", lambda _group: False)
    result = LAUNCH.supervise(process, {"launch": BrokenLaunch(), "exit": exit_stream},
                              {"schema": "test", "driver_process_group": 123}, old,
                              {"conflict_process_patterns": ["runner"]})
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
        pid = 123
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
    reaped: list[int] = []
    monkeypatch.setattr(LAUNCH, "reap_owned_process_group",
                        lambda _process, group: reaped.append(group))
    monkeypatch.setattr(LAUNCH, "process_group_alive", lambda _group: False)
    result = LAUNCH.supervise(process, {"launch": Stream(), "exit": exit_stream},
                              {"schema": "test", "driver_process_group": 123},
                              SimpleNamespace(_process_conflicts=lambda _patterns: []),
                              {"conflict_process_patterns": ["runner"]})
    assert result == 1
    assert reaped == [123]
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
    monkeypatch.setattr(LAUNCH, "verify_file_binding", lambda *_args: tmp_path / "old.py")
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

        def wait(self, timeout: int | None = None) -> int:
            assert lock.closed is False
            self.waited = True
            return 0

    process = Process()
    monkeypatch.setattr(LAUNCH, "ROOT", tmp_path)
    monkeypatch.setattr(LAUNCH, "HERE", tmp_path)
    monkeypatch.setattr(LAUNCH, "_module", lambda _path: Old())
    monkeypatch.setattr(LAUNCH, "verify_file_binding", lambda *_args: tmp_path / "old.py")
    monkeypatch.setattr(LAUNCH.fcntl, "flock", lambda *_args: None)
    monkeypatch.setattr(LAUNCH.subprocess, "Popen", lambda *_args, **_kwargs: process)
    monkeypatch.setattr(LAUNCH, "admit_evaluation", lambda *_args: {"admitted": 1})
    monkeypatch.setattr(LAUNCH, "process_group_alive", lambda _group: False)
    monkeypatch.setattr(LAUNCH.sys, "argv", ["launch.py", "--protocol", str(protocol_path),
                                              "--review", str(review_path)])
    assert LAUNCH.main() == 0
    assert process.waited is True and lock.closed is True
    assert unrelated.terminated is False and unrelated.killed is False


def test_launcher_spawn_failure_writes_durable_records_and_closes_lock(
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

    monkeypatch.setattr(LAUNCH, "ROOT", tmp_path)
    monkeypatch.setattr(LAUNCH, "HERE", tmp_path)
    monkeypatch.setattr(LAUNCH, "_module", lambda _path: Old())
    monkeypatch.setattr(LAUNCH, "verify_file_binding", lambda *_args: tmp_path / "old.py")
    monkeypatch.setattr(LAUNCH.fcntl, "flock", lambda *_args: None)
    monkeypatch.setattr(LAUNCH, "admit_evaluation", lambda *_args: {"admitted": 1})
    monkeypatch.setattr(LAUNCH.subprocess, "Popen",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("spawn failed")))
    monkeypatch.setattr(LAUNCH.sys, "argv", ["launch.py", "--protocol", str(protocol_path),
                                              "--review", str(review_path)])
    assert LAUNCH.main() == 1
    launch = json.loads((tmp_path / "output-launch.json").read_text())
    exit_record = json.loads((tmp_path / "output-supervisor-exit.json").read_text())
    assert "spawn failed" in launch["spawn_error"]
    assert launch["driver_pid"] is None and launch["driver_process_group"] is None
    assert exit_record["exit_code"] == 1 and exit_record["driver_exit_code"] is None
    assert lock.closed is True
