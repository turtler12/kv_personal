from __future__ import annotations

import copy
from contextlib import contextmanager
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import candidate
import runner


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def _sidecar(path: Path) -> None:
    path.with_suffix(path.suffix + ".sha256").write_text(runner.file_sha256(path) + "\n")


class CharacterTokenizer:
    def __call__(self, text: str, **_: Any) -> dict[str, Any]:
        return {
            "input_ids": list(range(len(text))),
            "offset_mapping": [(index, index + 1) for index in range(len(text))],
        }


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    selected_ids = ("test-256-02", "test-512-14", "test-1024-13", "20271021-115")
    cases = [
        {
            "id": selected_ids[index] if index < 4 else f"case-{index:03d}",
            "prefix": "abc",
            "wrong_prefix": "xyz",
            "suffix": "?",
            "empty": "?",
            "answer": "a",
            "wrong_answer": "b",
            "bucket_target_tokens": (90, 256, 512, 1024)[index % 4],
        }
        for index in range(256)
    ]
    base = {}
    for index in range(18):
        path = tmp_path / f"base-{index}.txt"
        path.write_text(f"base {index}\n")
        base[f"binding-{index}"] = runner._binding(path)
    parent = tmp_path / "parent.json"
    parent_protocol = {
        "schema": "cache-alignment-gpu-benchmark/v1",
        "bindings": base,
        "length_cases": cases[:64],
        "heldout_cases": cases[64:],
        "orders": [
            [*runner.PARENT_ARMS[index % 5 :], *runner.PARENT_ARMS[: index % 5]]
            for index in range(256)
        ],
        "thresholds": {
            "first_logit_max_abs": 0.05,
            "kl_dense_to_optimized": 1e-5,
            "paired_cold_overlap_ratio": 0.95,
        },
        "execution_contract": {"max_new_tokens": 8},
    }
    _write_json(parent, parent_protocol)
    _sidecar(parent)
    probe_bindings = {f"base:{name}": dict(record) for name, record in base.items()}
    for index in range(8):
        path = tmp_path / f"probe-extra-{index}.txt"
        path.write_text(f"extra {index}\n")
        probe_bindings[f"extra-{index}"] = runner._binding(path)
    historical_keys = (
        ("test-256-02", "mapped"),
        ("test-512-14", "mapped"),
        ("test-1024-13", "wrongsource"),
        ("20271021-115", "wrongsource"),
    )
    for index, (case_id, control) in enumerate(historical_keys):
        path = tmp_path / f"historical-{index}.pt"
        torch.save({"first_logits": torch.zeros(2)}, path)
        probe_bindings[f"historical_logit:{case_id}:{control}"] = runner._binding(path)
    assert len(probe_bindings) == 30
    probe = tmp_path / "probe.json"
    probe_payload = {"schema": "cache-alignment-kernel-probe/v1", "bindings": probe_bindings}
    probe_payload["protocol_sha256"] = runner.canonical_sha256(probe_payload)
    _write_json(probe, probe_payload)
    _sidecar(probe)
    probe_output = tmp_path / "probe-output"
    logits = probe_output / "first-logits"
    logits.mkdir(parents=True)
    rows = []
    for index in range(16):
        tensor = logits / f"{index}.pt"
        tensor.write_text(f"tensor {index}\n")
        rows.append(
            {
                "case_id": f"selected-{index // 4}",
                "control": "mapped",
                "arm": f"arm-{index % 4}",
                "logits_evidence": str(tensor),
                "logits_sha256": runner.file_sha256(tensor),
            }
        )
    result_paths = {
        "probe_score": probe_output / "score.json",
        "probe_rows": probe_output / "raw-rows.jsonl",
        "probe_terminal": probe_output / "FAILED.json",
        "probe_exit": tmp_path / "exit.json",
        "probe_release": tmp_path / "release.json",
        "probe_independent_verification": tmp_path / "verification.json",
    }
    for name, path in result_paths.items():
        if name == "probe_rows":
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        else:
            _write_json(path, {"name": name})
    monkeypatch.setattr(runner, "PARENT_PROTOCOL", parent)
    monkeypatch.setattr(runner, "PROBE_PROTOCOL", probe)
    monkeypatch.setattr(runner, "PROBE_OUTPUT", probe_output)
    monkeypatch.setattr(runner, "PROBE_RESULTS", result_paths)
    return parent, probe


def test_prepare_runs_exact_512_preflight_and_acyclic_bindings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture(tmp_path, monkeypatch)
    output = tmp_path / "compat-protocol.json"
    protocol = runner.prepare_protocol(
        output,
        tokenizers=(CharacterTokenizer(), CharacterTokenizer()),
        candidate_module=candidate,
    )
    assert protocol["preflight"]["variant_count"] == 512
    assert len(protocol["preflight"]["rows"]) == 512
    assert protocol["preflight"]["maximum_matrix_bytes"] == 36
    assert protocol["inventory"]["measured_rows"] == 10_240
    assert protocol["inventory"]["excluded_warmups"] == 20
    assert "compat:plan" in protocol["bindings"]
    assert "compat:candidate_tests" in protocol["bindings"]
    assert all(Path(record["path"]) != output for record in protocol["bindings"].values())
    assert all(protocol[field] is False for field in runner.PERMANENT_FALSE_FIELDS)
    runner.validate_protocol(output)


def test_prepare_rejects_changed_duplicate_parent_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, probe = _fixture(tmp_path, monkeypatch)
    payload = json.loads(probe.read_text())
    name = next(iter(json.loads(runner.PARENT_PROTOCOL.read_text())["bindings"]))
    payload["bindings"][f"base:{name}"]["sha256"] = "0" * 64
    payload["protocol_sha256"] = runner.canonical_sha256(
        {key: value for key, value in payload.items() if key != "protocol_sha256"}
    )
    _write_json(probe, payload)
    _sidecar(probe)
    with pytest.raises(runner.CompatibilityError, match="bound input|duplicated"):
        runner.prepare_protocol(
            tmp_path / "out.json",
            tokenizers=(CharacterTokenizer(), CharacterTokenizer()),
            candidate_module=candidate,
        )


def test_validate_rejects_certification_or_bound_file_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture(tmp_path, monkeypatch)
    output = tmp_path / "compat-protocol.json"
    protocol = runner.prepare_protocol(
        output,
        tokenizers=(CharacterTokenizer(), CharacterTokenizer()),
        candidate_module=candidate,
    )
    changed = copy.deepcopy(protocol)
    changed["quality_certified"] = True
    changed["protocol_sha256"] = runner.canonical_sha256(
        {key: value for key, value in changed.items() if key != "protocol_sha256"}
    )
    _write_json(output, changed)
    _sidecar(output)
    with pytest.raises(runner.CompatibilityError, match="must remain false"):
        runner.validate_protocol(output)


def test_preflight_fails_entire_preparation_when_one_variant_exceeds_ceiling() -> None:
    cases = [
        {"id": f"case-{index}", "prefix": "a", "wrong_prefix": "b"}
        for index in range(256)
    ]

    class HugeTokenizer(CharacterTokenizer):
        def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
            if text == "b" and kwargs.get("return_offsets_mapping"):
                count = 1500
                return {
                    "input_ids": list(range(count)),
                    "offset_mapping": [(0, 1)] * count,
                }
            return super().__call__(text, **kwargs)

    with pytest.raises(runner.CompatibilityError, match="8 MiB"):
        runner.cpu_preflight(
            {"length_cases": cases[:64], "heldout_cases": cases[64:]},
            HugeTokenizer(),
            HugeTokenizer(),
            candidate,
        )


def test_orders_map_parent_rotations_to_honest_compatibility_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture(tmp_path, monkeypatch)
    protocol = runner.prepare_protocol(
        tmp_path / "compat.json",
        tokenizers=(CharacterTokenizer(), CharacterTokenizer()),
        candidate_module=candidate,
    )
    assert protocol["orders"][0] == list(runner.ARMS)
    assert protocol["orders"][1] == [*runner.ARMS[1:], runner.ARMS[0]]


def test_score_keeps_certification_false_and_requires_physical_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture(tmp_path, monkeypatch)
    protocol = runner.prepare_protocol(
        tmp_path / "compat.json",
        tokenizers=(CharacterTokenizer(), CharacterTokenizer()),
        candidate_module=candidate,
    )
    rows = []
    mapped = {"mapped", "sourcezero", "targetzero", "wrongsource"}
    preflight = {
        (row["case_id"], row["variant"]): row for row in protocol["preflight"]["rows"]
    }
    for case_index, case_id in enumerate(protocol["case_ids"]):
        for control in runner.CONTROLS:
            for arm in runner.ARMS:
                constructor = "dense" if arm.startswith("dense-construction-") else "sparse"
                reducer = "dense-gemm" if constructor == "dense" else "sparse-to-dense-gemm"
                physical = control in mapped
                plan = preflight[(case_id, "wrong" if control == "wrongsource" else "original")]
                sparse_bytes = plan["sparse_plan_bytes"] if constructor == "sparse" else None
                plan_storage = (
                    {
                        "unique_storages": [
                            {"storage_key": ["cpu", 1, sparse_bytes], "bytes": sparse_bytes}
                        ]
                    }
                    if constructor == "sparse"
                    else None
                )
                rows.append(
                    {
                        "case_id": case_id,
                        "case_index": case_index,
                        "control": control,
                        "arm": arm,
                        "first_logits": [0.0, 0.0],
                        "execution_order_index": protocol["orders"][case_index].index(arm),
                        "alignment_applied": physical,
                        "alignment_constructor": constructor if physical else "none",
                        "alignment_reducer": reducer if physical else "none",
                        "alignment_call_count": 1 if physical else 0,
                        "matrix_metadata": (
                            {
                                "target_tokens": plan["target_tokens"],
                                "source_tokens": plan["source_tokens"],
                                "shape": [plan["target_tokens"], plan["source_tokens"]],
                                "dtype": plan["weight_dtype"],
                                "element_size": plan["element_size"],
                                "matrix_bytes": plan["matrix_bytes"],
                                "sparse_plan_bytes": sparse_bytes,
                                "accounted_live_bytes": plan["matrix_bytes"] + (sparse_bytes or 0),
                                "matrix_byte_limit": runner.MATRIX_BYTE_LIMIT,
                                "preflight_variant_digest": plan["variant_digest"],
                                "plan_storage": plan_storage,
                                "runtime_plan_digest": (
                                    plan["plan_digest"] if constructor == "sparse" else None
                                ),
                            }
                            if physical
                            else None
                        ),
                        "aligned_zero_evidence": (
                            {
                                "nonzero_count": 0 if control == "sourcezero" else 1,
                                "l2_norm": 0.0 if control == "sourcezero" else 1.0,
                            }
                            if physical
                            else None
                        ),
                        "mapped_zero_evidence": (
                            {
                                "nonzero_count": 0 if control == "targetzero" else 1,
                                "l2_norm": 0.0 if control == "targetzero" else 1.0,
                            }
                            if physical
                            else None
                        ),
                    }
                )

    benchmark = SimpleNamespace(
        score_rows=lambda *_: {
            "schema": "cache-alignment-gpu-score/v1",
            "passed": True,
            "errors": [],
            "speed": {str(bucket): {"passed": True} for bucket in (256, 512, 1024)},
            "evidence": [],
        }
    )
    report = runner.score_rows(rows, protocol, benchmark)
    assert report["compatibility_accepted"] is True
    assert all(report[field] is False for field in runner.PERMANENT_FALSE_FIELDS)
    rows[0]["alignment_call_count"] = 2
    failed = runner.score_rows(rows, protocol, benchmark)
    assert failed["compatibility_preservation_passed"] is False
    assert failed["compatibility_accepted"] is False

    for row in rows:
        if row["control"] == "sourcezero":
            row["aligned_zero_evidence"] = {"nonzero_count": 1, "l2_norm": 1.0}
    zero_failed = runner.score_rows(rows, protocol, benchmark)
    assert any("sourcezero aligned content is not exactly zero" in error
               for error in zero_failed["errors"])
    assert zero_failed["compatibility_preservation_passed"] is False

    historical_row = next(
        row for row in rows
        if row["case_id"] == "test-256-02"
        and row["control"] == "mapped"
        and row["arm"] == runner.ARMS[0]
    )
    historical_row["first_logits"] = [0.0, 0.1]
    historical_failed = runner.score_rows(rows, protocol, benchmark)
    assert any("historical full-logit gate failed" in error
               for error in historical_failed["errors"])
    assert historical_failed["compatibility_preservation_passed"] is False


def test_full_execution_schedule_is_20_warmups_and_10240_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture(tmp_path, monkeypatch)
    protocol = runner.prepare_protocol(
        tmp_path / "compat.json",
        tokenizers=(CharacterTokenizer(), CharacterTokenizer()),
        candidate_module=candidate,
    )
    parent = json.loads(runner.PARENT_PROTOCOL.read_text())
    parent["excluded_warmups"] = [
        {"id": f"warmup-{bucket}"} for bucket in (90, 256, 512, 1024)
    ]
    assert len(runner.warmup_schedule(parent)) == 20
    groups = list(runner.measured_groups(parent, protocol))
    assert len(groups) == 256 * 8
    assert sum(len(order) for _, _, _, order in groups) == 10_240
    assert all(set(order) == set(runner.ARMS) for _, _, _, order in groups)


def _authorization_files(
    tmp_path: Path, protocol_path: Path, protocol: dict[str, Any]
) -> tuple[Path, Path]:
    marker = tmp_path / "native" / "DONE.json"
    raw_rows = tmp_path / "native-raw-rows.jsonl"
    score = tmp_path / "native-score.json"
    exit_record = tmp_path / "native-exit.json"
    native_review = tmp_path / "native-review.json"
    _write_json(marker, {"complete": True})
    raw_rows.write_text(json.dumps({"case_id": "fixture"}) + "\n")
    _write_json(score, {"passed": False})
    _write_json(exit_record, {"exit_code": 0})
    _write_json(native_review, {"independent_review": True})
    release = tmp_path / "native-release.json"
    _write_json(
        release,
        {
            "schema": runner.NATIVE_RELEASE_SCHEMA,
            "evaluation_valid": True,
            "independent_review": True,
            "processes_verified_exited": True,
            **{field: False for field in runner.PERMANENT_FALSE_FIELDS},
            "raw_rows": runner._binding(raw_rows),
            "score": runner._binding(score),
            "exit_marker": runner._binding(marker),
            "exit_record": runner._binding(exit_record),
            "review": runner._binding(native_review),
            "processes": {"source": 41001, "recipient": 41002, "supervisor": 41003},
        },
    )
    review = tmp_path / "review.json"
    _write_json(
        review,
        {
            "schema": "compat-dense-benchmark-review/v1",
            "decision": "approved",
            "independent_review": True,
            "quality_certified": False,
            "protocol_file_sha256": runner.file_sha256(protocol_path),
            "protocol_sha256": protocol["protocol_sha256"],
            "native_parity_release": {
                "path": str(release.resolve()),
                "sha256": runner.file_sha256(release),
                "schema": runner.NATIVE_RELEASE_SCHEMA,
            },
        },
    )
    return review, release


def test_run_path_authorizes_release_locks_and_executes_without_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture(tmp_path, monkeypatch)
    protocol_path = tmp_path / "compat.json"
    protocol = runner.prepare_protocol(
        protocol_path,
        tokenizers=(CharacterTokenizer(), CharacterTokenizer()),
        candidate_module=candidate,
    )
    review, release = _authorization_files(tmp_path, protocol_path, protocol)
    monkeypatch.setattr(runner, "_pid_alive", lambda _: False)
    calls: list[str] = []

    @contextmanager
    def lock(_: Path) -> Any:
        calls.append("lock-enter")
        yield
        calls.append("lock-exit")

    benchmark = SimpleNamespace(
        exclusive_run_lock=lock,
        assert_exclusive_gpu_job=lambda: calls.append("guard"),
    )

    def execute(*_: Any) -> None:
        calls.append("execute")
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"

    runner.run_benchmark(
        protocol_path,
        tmp_path / "mps-output",
        review,
        release,
        benchmark_loader=lambda: benchmark,
        execute=execute,
    )
    assert calls == ["lock-enter", "guard", "execute", "lock-exit"]


def test_run_path_rejects_native_release_before_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture(tmp_path, monkeypatch)
    protocol_path = tmp_path / "compat.json"
    protocol = runner.prepare_protocol(
        protocol_path,
        tokenizers=(CharacterTokenizer(), CharacterTokenizer()),
        candidate_module=candidate,
    )
    review, release = _authorization_files(tmp_path, protocol_path, protocol)
    payload = json.loads(release.read_text())
    payload["processes_verified_exited"] = False
    _write_json(release, payload)
    review_payload = json.loads(review.read_text())
    review_payload["native_parity_release"]["sha256"] = runner.file_sha256(release)
    _write_json(review, review_payload)
    called = {"loader": 0}

    def loader() -> Any:
        called["loader"] += 1
        return object()

    with pytest.raises(runner.CompatibilityError, match="release is absent or invalid"):
        runner.run_benchmark(
            protocol_path,
            tmp_path / "mps-output",
            review,
            release,
            benchmark_loader=loader,
        )
    assert called == {"loader": 0}


@pytest.mark.parametrize("artifact", ["raw_rows", "score"])
@pytest.mark.parametrize("failure", ["missing", "drifted"])
def test_run_path_rejects_missing_or_drifted_release_results_before_loader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact: str,
    failure: str,
) -> None:
    _fixture(tmp_path, monkeypatch)
    protocol_path = tmp_path / "compat.json"
    protocol = runner.prepare_protocol(
        protocol_path,
        tokenizers=(CharacterTokenizer(), CharacterTokenizer()),
        candidate_module=candidate,
    )
    review, release = _authorization_files(tmp_path, protocol_path, protocol)
    payload = json.loads(release.read_text())
    if failure == "missing":
        payload.pop(artifact)
    else:
        Path(payload[artifact]["path"]).write_text("changed after release\n")
    _write_json(release, payload)
    review_payload = json.loads(review.read_text())
    review_payload["native_parity_release"]["sha256"] = runner.file_sha256(release)
    _write_json(review, review_payload)
    called = {"loader": 0}

    def loader() -> Any:
        called["loader"] += 1
        return object()

    with pytest.raises(runner.CompatibilityError, match=artifact):
        runner.run_benchmark(
            protocol_path,
            tmp_path / "mps-output",
            review,
            release,
            benchmark_loader=loader,
        )
    assert called == {"loader": 0}


def test_run_path_rejects_caller_substituted_release_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture(tmp_path, monkeypatch)
    protocol_path = tmp_path / "compat.json"
    protocol = runner.prepare_protocol(
        protocol_path,
        tokenizers=(CharacterTokenizer(), CharacterTokenizer()),
        candidate_module=candidate,
    )
    review, release = _authorization_files(tmp_path, protocol_path, protocol)
    payload = json.loads(release.read_text())
    payload["schema"] = "caller-selected-release/v1"
    _write_json(release, payload)
    review_payload = json.loads(review.read_text())
    review_payload["native_parity_release"]["sha256"] = runner.file_sha256(release)
    _write_json(review, review_payload)
    with pytest.raises(runner.CompatibilityError, match="release is absent or invalid"):
        runner.run_benchmark(
            protocol_path,
            tmp_path / "mps-output",
            review,
            release,
            benchmark_loader=lambda: object(),
        )


def test_run_path_retains_failed_marker_from_execution_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture(tmp_path, monkeypatch)
    protocol_path = tmp_path / "compat.json"
    protocol = runner.prepare_protocol(
        protocol_path,
        tokenizers=(CharacterTokenizer(), CharacterTokenizer()),
        candidate_module=candidate,
    )
    review, release = _authorization_files(tmp_path, protocol_path, protocol)
    monkeypatch.setattr(runner, "_pid_alive", lambda _: False)

    @contextmanager
    def lock(_: Path) -> Any:
        yield

    benchmark = SimpleNamespace(
        exclusive_run_lock=lock,
        assert_exclusive_gpu_job=lambda: None,
    )
    output = tmp_path / "mps-output"
    with pytest.raises(RuntimeError, match="physical failure"):
        runner.run_benchmark(
            protocol_path,
            output,
            review,
            release,
            benchmark_loader=lambda: benchmark,
            execute=lambda *_: (_ for _ in ()).throw(RuntimeError("physical failure")),
        )
    marker = json.loads((output / "FAILED.json").read_text())
    assert marker["compatibility_accepted"] is False
    assert marker["error_type"] == "RuntimeError"
    assert all(marker[field] is False for field in runner.PERMANENT_FALSE_FIELDS)
