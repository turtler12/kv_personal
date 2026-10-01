from __future__ import annotations

from contextlib import contextmanager
import copy
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, Iterator

import pytest
import torch

import runner


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def _bound(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "sha256": runner.file_sha256(path),
        "bytes": path.stat().st_size,
    }


def _protocol_fixture(tmp_path: Path) -> tuple[Path, dict[str, Any], list[Path]]:
    base_files = []
    base_bindings = {}
    for index in range(18):
        path = tmp_path / f"base-{index}.txt"
        path.write_text(f"base {index}\n")
        base_files.append(path)
        base_bindings[f"binding-{index}"] = {
            "path": str(path),
            "sha256": runner.file_sha256(path),
        }
    parent_path = tmp_path / "parent.json"
    _write_json(parent_path, {"bindings": base_bindings})
    extra_names = (
        "candidate",
        "runner",
        "tests",
        "plan",
        "selection_reference",
        "completed_raw_rows",
        "completed_score",
    )
    extra_files = []
    bindings = {f"base:{name}": dict(value) for name, value in base_bindings.items()}
    for name in extra_names:
        path = tmp_path / f"{name}.txt"
        path.write_text(f"{name}\n")
        extra_files.append(path)
        bindings[name] = _bound(path)
    bindings["parent_protocol"] = _bound(parent_path)
    historical_root = tmp_path / "historical-logits"
    historical_root.mkdir()
    cases = []
    historical_files = []
    for index, (case_id, control) in enumerate(runner.SELECTION):
        historical_logits = historical_root / f"{case_id}-{control}.pt"
        historical_logits.write_text(f"{case_id} {control}\n")
        historical_files.append(historical_logits)
        binding_name = f"historical_logit:{case_id}:{control}"
        bindings[binding_name] = _bound(historical_logits)
        cases.append(
            {
                "case": {"id": case_id},
                "control": control,
                "historical_dense": {
                    "generated_ids": [1],
                    "eos": True,
                    "answer": "answer",
                },
                "selection_metric": {
                    "first_logit_max_abs": 0.1,
                    "kl_dense_to_optimized": 0.001,
                },
                "historical_dense_logits_binding": binding_name,
                "order": [*runner.ARMS[index:], *runner.ARMS[:index]],
            }
        )
    protocol = {
        "schema": "cache-alignment-kernel-probe/v1",
        "quality_certified": False,
        "latency_certified": False,
        "promotion_allowed": False,
        "speed_gate_applied": False,
        "training_allowed": False,
        "network_allowed": False,
        "arms": list(runner.ARMS),
        "thresholds": dict(runner.THRESHOLDS),
        "inventory": {"warmups": 4, "measured_rows": 16, "cases": 4},
        "warmup_case": {"id": "warmup"},
        "cases": cases,
        "historical_logits_root": str(historical_root),
        "bindings": bindings,
        "dependency": {
            "output": str(tmp_path / "mps-v2"),
            "required_recipient_pid": 68213,
            "terminal_markers": ["DONE.json", "FAILED.json"],
        },
    }
    protocol["protocol_sha256"] = runner._canonical_sha(protocol)
    path = tmp_path / "protocol.json"
    _write_json(path, protocol)
    path.with_suffix(".json.sha256").write_text(runner.file_sha256(path) + "\n")
    return path, protocol, [*base_files, *extra_files, *historical_files]


def _authorization_files(
    tmp_path: Path, protocol_path: Path, protocol: dict[str, Any]
) -> tuple[Path, Path]:
    review = tmp_path / "review.json"
    _write_json(
        review,
        {
            "schema": "cache-alignment-kernel-probe-review/v1",
            "decision": "approved",
            "independent_review": True,
            "quality_certified": False,
            "protocol_file_sha256": runner.file_sha256(protocol_path),
            "protocol_sha256": protocol["protocol_sha256"],
        },
    )
    output = Path(protocol["dependency"]["output"])
    marker = output / "DONE.json"
    _write_json(marker, {"passed": True})
    exit_record = tmp_path / "exit.json"
    diagnostic_review = tmp_path / "diagnostic-review.json"
    _write_json(exit_record, {"exit_code": 0})
    _write_json(diagnostic_review, {"independent_review": True})
    release = tmp_path / "release.json"
    _write_json(
        release,
        {
            "schema": "counterfactual-diagnostic-experiment-release/v1",
            "evaluated": True,
            "independent_review": True,
            "experiment_process_exited": True,
            "quality_certified": False,
            "experiment_output": str(output),
            "completion_marker": str(marker),
            "completion_marker_sha256": runner.file_sha256(marker),
            "processes": {"source": 67490, "recipient": 68213, "supervisor": 67495},
            "exit_record": _bound(exit_record),
            "review": _bound(diagnostic_review),
        },
    )
    return review, release


def test_prepare_binds_base_probe_and_selected_historical_logits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_bindings = {}
    for index in range(18):
        path = tmp_path / f"prepared-base-{index}.txt"
        path.write_text(f"base {index}\n")
        base_bindings[f"binding-{index}"] = {
            "path": str(path),
            "sha256": runner.file_sha256(path),
        }
    cases = [{"id": case_id} for case_id, _ in runner.SELECTION]
    parent = tmp_path / "gpu-protocol.json"
    _write_json(
        parent,
        {
            "schema": "cache-alignment-gpu-benchmark/v1",
            "bindings": base_bindings,
            "length_cases": cases[:3],
            "heldout_cases": cases[3:],
            "excluded_warmups": [{"id": "warmup"}],
            "execution_contract": {"max_new_tokens": 8},
        },
    )
    parent.with_suffix(".json.sha256").write_text(runner.file_sha256(parent) + "\n")
    historical_root = tmp_path / "mps-v1" / "first-logits"
    historical_root.mkdir(parents=True)
    rows = []
    evidence = []
    for case_id, control in runner.SELECTION:
        logits = historical_root / f"{case_id}-{control}.pt"
        logits.write_text(f"{case_id} {control}\n")
        rows.append(
            {
                "case_id": case_id,
                "control": control,
                "arm": "dense-sequential-cold",
                "generated_ids": [1],
                "eos": True,
                "answer": "answer",
                "logits_evidence": str(logits),
                "logits_sha256": runner.file_sha256(logits),
            }
        )
        evidence.append(
            {
                "case_id": case_id,
                "control": control,
                "arm": "sparse-overlap-cold",
                "first_logit_max_abs": 0.1,
                "kl_dense_to_optimized": 0.001,
            }
        )
    extras = {}
    for name in runner.EXTRA_BINDINGS:
        path = tmp_path / f"extra-{name}.txt"
        path.write_text(f"{name}\n")
        extras[name] = path
    extras["parent_protocol"] = parent
    raw_rows = tmp_path / "raw-rows.jsonl"
    raw_rows.write_text("".join(json.dumps(row) + "\n" for row in rows))
    score = tmp_path / "score.json"
    _write_json(score, {"schema": "cache-alignment-gpu-score/v1", "passed": False, "evidence": evidence})
    extras["completed_raw_rows"] = raw_rows
    extras["completed_score"] = score
    monkeypatch.setattr(runner, "PARENT_PROTOCOL", parent)
    monkeypatch.setattr(runner, "EXTRA_BINDINGS", extras)
    monkeypatch.setattr(runner, "RESULTS", tmp_path)

    output = tmp_path / "prepared.json"
    protocol = runner.prepare_protocol(output)
    assert len(protocol["bindings"]) == 30
    assert protocol["inventory"] == {"warmups": 4, "measured_rows": 16, "cases": 4}
    assert protocol["promotion_allowed"] is False
    assert protocol["speed_gate_applied"] is False
    assert all(
        selected["historical_dense_logits_binding"].startswith("historical_logit:")
        for selected in protocol["cases"]
    )
    runner.validate_protocol(output)


def test_probe_plan_binding_is_local() -> None:
    assert runner.EXTRA_BINDINGS["plan"] == runner.HERE / "PLAN.md"


def test_execute_gpu_initializes_output_before_loading_bound_tensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from router.research.real_kv_transfer import cross_family_fast_pipeline
    from router.research.real_kv_transfer import cross_family_preprocessing

    assert cross_family_fast_pipeline is not None
    assert cross_family_preprocessing is not None
    _, protocol, _ = _protocol_fixture(tmp_path)
    output = tmp_path / "fresh-output"
    calls = {"load": 0}

    def fail_at_bound_tensor_load(*_: Any, **__: Any) -> Any:
        calls["load"] += 1
        assert output.is_dir()
        assert (output / "first-logits").is_dir()
        raise RuntimeError("intentional mocked tensor-load stop")

    fake_torch = SimpleNamespace(
        backends=SimpleNamespace(
            mps=SimpleNamespace(is_available=lambda: True),
        ),
        load=fail_at_bound_tensor_load,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    with pytest.raises(RuntimeError, match="intentional mocked tensor-load stop"):
        runner._execute_gpu(protocol, output, ModuleType("fake_benchmark"))
    assert calls == {"load": 1}


def test_schedule_has_four_warmups_and_sixteen_latin_rotated_measurements(
    tmp_path: Path,
) -> None:
    _, protocol, _ = _protocol_fixture(tmp_path)
    scheduled = runner._schedule(protocol)
    assert len(scheduled) == 20
    assert [arm for measured, _, _, arm in scheduled if not measured] == list(runner.ARMS)
    measured = [item for item in scheduled if item[0]]
    assert len(measured) == 16
    for index in range(4):
        order = [item[3] for item in measured[index * 4 : (index + 1) * 4]]
        assert order == [*runner.ARMS[index:], *runner.ARMS[:index]]


def test_alignment_override_restores_reducer_on_success_and_failure() -> None:
    def original() -> None:
        return None

    def replacement() -> None:
        return None

    module = SimpleNamespace(apply_alignment=original)
    with runner._alignment_override(module, replacement):
        assert module.apply_alignment is replacement
    assert module.apply_alignment is original
    with pytest.raises(RuntimeError, match="failure"):
        with runner._alignment_override(module, replacement):
            raise RuntimeError("failure")
    assert module.apply_alignment is original


def test_validate_rejects_bound_file_drift(tmp_path: Path) -> None:
    path, _, files = _protocol_fixture(tmp_path)
    runner.validate_protocol(path)
    files[3].write_text("changed\n")
    with pytest.raises(runner.ProbeError, match="binding changed"):
        runner.validate_protocol(path)


def test_release_requires_terminal_marker_review_and_exited_processes(
    tmp_path: Path,
) -> None:
    path, protocol, _ = _protocol_fixture(tmp_path)
    review, release = _authorization_files(tmp_path, path, protocol)
    runner._authorize_run(path, protocol, review, release, pid_alive=lambda _: False)

    with pytest.raises(runner.ProbeError, match="still active"):
        runner._authorize_run(path, protocol, review, release, pid_alive=lambda pid: pid == 68213)
    review_data = json.loads(review.read_text())
    review_data["decision"] = "rejected"
    _write_json(review, review_data)
    with pytest.raises(runner.ProbeError, match="independent probe review"):
        runner._authorize_run(path, protocol, review, release, pid_alive=lambda _: False)


def test_absent_release_blocks_before_benchmark_or_model_loader(tmp_path: Path) -> None:
    path, protocol, _ = _protocol_fixture(tmp_path)
    review, release = _authorization_files(tmp_path, path, protocol)
    release.unlink()
    calls = {"benchmark": 0, "execute": 0}

    def benchmark_loader() -> Any:
        calls["benchmark"] += 1
        return object()

    def execute(*_: Any) -> None:
        calls["execute"] += 1

    with pytest.raises(FileNotFoundError):
        runner.run_probe(
            path,
            tmp_path / "output",
            review,
            release,
            benchmark_loader=benchmark_loader,
            execute=execute,
        )
    assert calls == {"benchmark": 0, "execute": 0}


def test_drifted_historical_logits_block_before_benchmark_or_model_loader(
    tmp_path: Path,
) -> None:
    path, protocol, _ = _protocol_fixture(tmp_path)
    review, release = _authorization_files(tmp_path, path, protocol)
    historical = Path(
        protocol["bindings"][protocol["cases"][0]["historical_dense_logits_binding"]][
            "path"
        ]
    )
    historical.write_text("drifted\n")
    calls = {"benchmark": 0, "execute": 0}

    def benchmark_loader() -> Any:
        calls["benchmark"] += 1
        return object()

    def execute(*_: Any) -> None:
        calls["execute"] += 1

    with pytest.raises(runner.ProbeError, match="binding changed"):
        runner.run_probe(
            path,
            tmp_path / "output",
            review,
            release,
            benchmark_loader=benchmark_loader,
            execute=execute,
        )
    assert calls == {"benchmark": 0, "execute": 0}


def test_active_gpu_guard_blocks_before_model_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, protocol, _ = _protocol_fixture(tmp_path)
    review, release = _authorization_files(tmp_path, path, protocol)
    monkeypatch.setattr(runner, "_pid_alive", lambda _: False)
    calls = {"execute": 0}

    @contextmanager
    def lock(_: Path) -> Iterator[None]:
        yield

    benchmark = SimpleNamespace(
        exclusive_run_lock=lock,
        assert_exclusive_gpu_job=lambda: (_ for _ in ()).throw(RuntimeError("active GPU")),
    )

    def execute(*_: Any) -> None:
        calls["execute"] += 1

    def load_benchmark() -> Any:
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert os.environ["HF_DATASETS_OFFLINE"] == "1"
        assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
        assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
        return benchmark

    for name in (
        "HF_HUB_OFFLINE",
        "HF_DATASETS_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "PYTORCH_ENABLE_MPS_FALLBACK",
    ):
        monkeypatch.setenv(name, "0")

    with pytest.raises(RuntimeError, match="active GPU"):
        runner.run_probe(
            path,
            tmp_path / "output",
            review,
            release,
            benchmark_loader=load_benchmark,
            execute=execute,
        )
    assert calls["execute"] == 0


def _fake_rows(protocol: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    clears = {arm: 0 for arm in runner.ARMS}
    rows = []
    for selected in protocol["cases"]:
        selected["_historical_logits"] = [0.0, 0.0]
    for measured, case, control, arm in runner._schedule(protocol):
        clears[arm] += 1
        if not measured:
            continue
        logits = [0.0, 0.0] if arm != "current-sparse" else [0.0, 0.06]
        rows.append(
            {
                "case_id": case["id"],
                "control": control,
                "arm": arm,
                "generated_ids": [1],
                "eos": True,
                "answer": "answer",
                "pipeline_ms": 1.0,
                "suffix_tokens": 3,
                "target_forward_lengths": [3, 1],
                "target_prefix_forwarded": False,
                "raw_max_abs": 0.0,
                "raw_rms": 0.0,
                "aligned_max_abs": 0.0,
                "aligned_rms": 0.0,
                "mapped_max_abs": 0.0,
                "mapped_rms": 0.0,
                "_first_logits": logits,
            }
        )
    return rows, clears


def test_fake_resident_pipeline_covers_arms_cold_clears_outputs_and_failures(
    tmp_path: Path,
) -> None:
    _, protocol, _ = _protocol_fixture(tmp_path)
    rows, clears = _fake_rows(protocol)
    assert clears == {arm: 5 for arm in runner.ARMS}
    report = runner._score_rows(rows, protocol, torch)
    assert report["inventory"] == {"warmups": 4, "measured_rows": 16}
    assert report["passed"] is False
    assert len(report["errors"]) == 4
    assert all("current-sparse numerical gate failed" in error for error in report["errors"])
    assert all(row["target_prefix_forwarded"] is False for row in rows)


def test_score_rejects_source_only_trace_and_output_change(tmp_path: Path) -> None:
    _, protocol, _ = _protocol_fixture(tmp_path)
    rows, _ = _fake_rows(protocol)
    changed = copy.deepcopy(rows)
    changed[1]["target_prefix_forwarded"] = True
    changed[2]["generated_ids"] = [2]
    report = runner._score_rows(changed, protocol, torch)
    assert any("violated source-only trace" in error for error in report["errors"])
    assert any("changed generated_ids" in error for error in report["errors"])


@pytest.mark.parametrize(
    ("row_index", "field", "value", "message"),
    [
        (0, "pipeline_ms", 0.0, "invalid timing"),
        (0, "pipeline_ms", float("nan"), "invalid timing"),
        (0, "mapped_rms", float("nan"), "invalid mapped_rms"),
        (0, "_first_logits", [0.0, float("nan")], "logits are invalid"),
        (1, "_first_logits", [1e39, 0.0], "nonfinite KL"),
    ],
)
def test_score_fails_closed_on_invalid_numeric_evidence(
    tmp_path: Path, row_index: int, field: str, value: Any, message: str
) -> None:
    _, protocol, _ = _protocol_fixture(tmp_path)
    rows, _ = _fake_rows(protocol)
    rows[row_index][field] = value
    report = runner._score_rows(rows, protocol, torch)
    assert report["passed"] is False
    assert any(message in error for error in report["errors"])
    json.dumps(report, allow_nan=False)
