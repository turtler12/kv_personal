"""Hostile CPU tests for retrieved routing comparison publication."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Callable

import pytest


HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P = _load("routing_comparison_publisher", HERE / "run_comparison.py")
FIXTURES = _load("routing_comparator_fixtures", HERE / "test_compare_routing.py")
PROTOCOL = HERE / "training-protocol-v3.json"
CONTRACT = HERE / "decision-contract-v1.json"
PREPARED = HERE / "prepared-v4.json"


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def _optimizer(arm: str) -> dict[str, Any]:
    groups = [{"name": "base_adapter", "lr": 3e-5, "weight_decay": 0.01, "parameter_count": 99}]
    if arm == "routed":
        groups.append({
            "name": "source_layer_router", "lr": 3e-3,
            "weight_decay": 0.0, "parameter_count": 1_152,
        })
    return {
        "name": "AdamW", "eps": 1e-6, "foreach": False,
        "base_lr": 3e-5, "base_weight_decay": 0.01,
        "router_lr": 3e-3 if arm == "routed" else None,
        "router_weight_decay": 0.0 if arm == "routed" else None,
        "parameter_groups": groups,
    }


def _initial(prepared: dict[str, Any]) -> dict[str, Any]:
    ids = []
    for category in ("comparison", "lookup", "prose", "relation"):
        case_id = next(
            row["case_id"] for row in prepared["pairs"]
            if row["split"] == "optimization" and row["category"] == category
        )
        ids.extend((f"{case_id}:original", f"{case_id}:counterfactual"))
    return {
        "directions": 8, "cache_exact": True,
        "rows": [{
            "direction_id": direction_id, "cache_exact": True,
            "candidate_own_nll": 0.5,
            "parent_replay_deferred_until_postfreeze_diagnostic": True,
            "parent_own_nll": 0.5, "absolute_nll_delta": 0.0,
        } for direction_id in ids],
    }


def _stage_initial(replay: dict[str, Any]) -> dict[str, Any]:
    return {
        "directions": replay["directions"], "cache_exact": replay["cache_exact"],
        "rows": [{
            key: value for key, value in row.items()
            if key not in {"parent_own_nll", "absolute_nll_delta"}
        } for row in replay["rows"]],
    }


def _checkpoint(arm: str) -> dict[str, Any]:
    return {
        "path": f"/remote/{arm}/endpoint.pt", "sha256": arm[0] * 64,
        "bytes": 123, "schema": "learned-source-layer-routing-endpoint/v1",
        "step": 128, "arm": arm, "parent_checkpoint_sha256": P.PARENT_SHA256,
        "source_identity": P.SOURCE_IDENTITY, "target_identity": P.TARGET_IDENTITY,
    }


def _build(tmp_path: Path) -> dict[str, Path]:
    contract, parent, fixed, routed, fixed_rows, routed_rows, fixed_route, routed_route, prepared = FIXTURES._fixture()
    del contract
    protocol = json.loads(PROTOCOL.read_text())
    root = tmp_path / "run"
    root.mkdir(parents=True)
    protocol_binding = P.binding(PROTOCOL)
    runtime_plan = {
        "bindings": {
            "checkpoint": protocol["inputs"]["parent_checkpoint"],
            "protocol": protocol_binding,
            "routing_decision_contract": protocol["inputs"]["decision_contract"],
        },
        "training_allowed": True,
        "paired_source_training": {
            "experiment": "learned-source-layer-routing", "updates_per_arm": 128,
            "expected_recipient_forwards": 2_832, "seed": 2_026_093_001,
            "protocol_sha256": P.PROTOCOL_SHA256, "prepared_sha256": P.PREPARED_SHA256,
        },
    }
    runtime_plan["plan_sha256"] = P.canonical_sha256(runtime_plan)
    _write(root / "runtime-plan.json", runtime_plan)
    parent_manifest = {"sha256": "p" * 64, "finite": True}
    initials = {arm: _initial(prepared) for arm in P.ARMS}
    training: dict[str, Any] = {}
    for arm, rows, route in (
        ("fixed", fixed_rows, fixed_route), ("routed", routed_rows, routed_route)
    ):
        before = {"sha256": f"{arm}-before"}
        after = {"sha256": f"{arm}-after"}
        training[arm] = {
            "updates": 128, "teacher_forwards": 256, "mapped_forwards": 512,
            "fresh_optimizer": True, "optimizer": _optimizer(arm),
            "parent_parameter_manifest": parent_manifest,
            "adapter_before": before, "adapter_after": after,
            "route_audit": route, "checkpoint": _checkpoint(arm),
        }
        _jsonl(root / arm / "training.jsonl", rows)
        _write(root / arm / "stage-result.json", {
            "schema": "learned-source-layer-routing-training-stage-result/v1",
            "arm": arm, **training[arm], "initial_replay": _stage_initial(initials[arm]),
            "quality_certified": False, "promotion_allowed": False,
        })
    diagnostic_rows = parent + fixed + routed
    endpoint_evidence = {
        "parent": {
            "fixed": True, "role": "parent", "step": 116, "arm": "broad",
            "sha256": P.PARENT_SHA256, "parameter_manifest": {"sha256": "parent-routed"},
        },
        **{
            arm: {
                "fixed": True, "role": arm, "step": 128, "arm": arm,
                "sha256": training[arm]["checkpoint"]["sha256"],
                "parameter_manifest": training[arm]["adapter_after"],
            } for arm in P.ARMS
        },
    }
    diagnostic = {
        "schema": "learned-source-layer-routing-diagnostic/v1", "rows": 384,
        "directions": 128, "checkpoint_roles": list(P.ROLES),
        "rows_by_role": {role: 128 for role in P.ROLES},
        "teacher_references": 128, "teacher_forwards": 128,
        "mapped_forwards": 1_152, "mapped_forwards_per_direction_role": 3,
        "internal_validation_read_after_endpoints_fixed": True,
        "endpoint_evidence": endpoint_evidence,
        "quality_certified": False, "promotion_allowed": False,
    }
    _jsonl(root / "diagnostic" / "diagnostic.jsonl", diagnostic_rows)
    _write(root / "diagnostic" / "diagnostic-summary.json", diagnostic)
    teacher_records = {}
    teacher_verification_records = {}
    for ordinal, pair in enumerate(prepared["pairs"]):
        for variant_offset, variant in enumerate(("original", "counterfactual")):
            index = ordinal * 2 + variant_offset
            key = f"{pair['case_id']}:{variant}:teacher"
            record = {
                "path": f"/remote/newrun-v3/diagnostic/teacher-references/{index:03d}.pt",
                "sha256": f"{index:064x}", "bytes": 1_000 + index,
                "shape": [1, pair["variants"][variant]["answer_boundary"]["count"] + 1, 32_064],
                "dtype": "torch.float32",
            }
            teacher_records[key] = record
            teacher_verification_records[key] = {
                "path": record["path"], "sha256": record["sha256"],
                "bytes": record["bytes"], "regular_file": True,
                "hash_match": True, "size_match": True,
            }
    teacher_index_path = root / "diagnostic" / "teacher-index.json"
    _write(teacher_index_path, {
        "schema": "learned-source-layer-routing-teacher-references/v1",
        "references": 128, "records": teacher_records,
        "shared_across_checkpoint_roles": list(P.ROLES), "quality_certified": False,
    })
    purposes = P._expected_purposes(prepared)
    journal = []
    for purpose in purposes:
        fields = purpose.split(":")
        if fields[0].startswith("step-"):
            case_id = prepared["schedules"]["fixed"][int(fields[0][5:]) - 1]
            variant = fields[1]
        else:
            case_id, variant = fields[2], fields[3]
        input_tokens, cache_length = P._journal_geometry(purpose, prepared)
        input_ids = [1] * input_tokens
        journal.append({
            "execution_id": purpose, "purpose": purpose, "input_tokens": input_tokens,
            "input_ids_sha256": P.canonical_sha256([input_ids]),
            "input_ids": input_ids, "case_id": case_id,
            "variant": variant, "cache_length": cache_length, "cache_present": True,
            "sourcezero_before_adapter": purpose.endswith(":sourcezero"),
        })
    _jsonl(root / "mapped-forward-journal.jsonl", journal)
    sizes = [
        __import__("math").prod(variant["source_geometry"]["content_shape"]) * 4
        for pair in prepared["pairs"] for variant in pair["variants"].values()
    ]
    execution = {
        "schema": "learned-source-layer-routing-recipient-study/v1",
        "prepared_sha256": P.PREPARED_SHA256,
        "capture_verification": {
            "captures": 128, "cases": 64,
            "raw_content_bytes": prepared["source_capture_contract"]["raw_source_capture_bytes"],
            "maximum_one_capture_bytes": max(sizes), "maximum_open_pairs": 1,
        },
        "training": training, "initial_replay": initials, "diagnostic": diagnostic,
        "recipient_parameter_manifest": {"sha256": "recipient"},
        "recipient_unchanged": True,
        "source_tensors_verified_immutable_per_forward": True,
        "forward_audit": {
            "forward_calls": 2_832, "teacher_training_calls": 640,
            "mapped_training_calls": 1_024, "mapped_evaluation_calls": 1_168,
            "native_evaluation_calls": 0, "cached_gradient_calls": 1_024,
            "cached_evaluation_calls": 1_168, "uncached_calls": 640,
            "mapped_hook_rows": 2_192, "sourcezero_rows": 384,
            "cache_connected_tensors": 65_536, "cache_total_tensors": 65_536,
        },
        "quality_certified": False, "promotion_allowed": False,
    }
    _write(root / "execution-result.json", execution)
    result = {**execution, "final_cleanup": {
        "allocated_after_cublas_clear": 0, "reserved_after_cleanup": 0,
    }}
    _write(root / "result.json", result)
    pid, monitor = 1234, 5678
    _write(root / "RUN.json", {"pid": pid, "protocol_sha256": P.PROTOCOL_SHA256})
    _write(root / "DONE.json", {
        "pid": pid, "protocol_sha256": P.PROTOCOL_SHA256,
        "result_sha256": P.sha256(root / "result.json"),
        "quality_certified": False, "promotion_allowed": False,
    })
    exit_path = tmp_path / "run.exit.json"
    _write(exit_path, {
        "pid": pid, "monitor_pid": monitor, "protocol_sha256": P.PROTOCOL_SHA256,
        "returncode": 0, "driver_running": False, "error": None,
    })
    release_path = tmp_path / "release.json"
    _write(release_path, {
        "schema": "learned-source-layer-routing-training-release/v1",
        "host_scope": "remote_execution_host", "protocol_sha256": P.PROTOCOL_SHA256,
        "run_pid": pid, "monitor_pid": monitor, "returncode": 0,
        "driver_running": False, "run_process_absent": True,
        "monitor_process_absent": True, "allocated_after_cublas_clear": 0,
        "reserved_after_cleanup": 0, "strict_zero_cleanup": True,
        "gpu_lane_released": True, "lock_device": 64_769,
        "lock_inode": 19_190_451, "lock_free": True,
        "quality_certified": False, "evidence_unix": 1.0,
    })
    teacher_receipt_path = tmp_path / "teacher-verification.json"
    _write(teacher_receipt_path, {
        "schema": "learned-source-layer-routing-teacher-reference-verification/v1",
        "host_scope": "remote_execution_host", "protocol_sha256": P.PROTOCOL_SHA256,
        "teacher_index_sha256": P.sha256(teacher_index_path), "references": 128,
        "records": teacher_verification_records, "all_regular_files": True,
        "all_hashes_match": True, "all_sizes_match": True,
        "quality_certified": False, "evidence_unix": 1.0,
    })
    return {
        "root": root, "exit": exit_path, "release": release_path,
        "teacher_receipt": teacher_receipt_path, "output": tmp_path / "comparison.json",
    }


def _publish(paths: dict[str, Path]) -> dict[str, Any]:
    return P.publish_comparison(
        paths["root"], PROTOCOL, CONTRACT, PREPARED, paths["exit"],
        paths["release"], paths["teacher_receipt"], paths["output"],
    )


def test_publishes_supported_comparison_with_retired_internal_validation(tmp_path: Path) -> None:
    paths = _build(tmp_path)
    report = _publish(paths)
    assert report["classification"] == "mechanism-supported"
    assert report["quality_certified"] is False
    assert report["promotion_allowed"] is False
    assert report["internal_validation_retired"] is True
    assert report["execution_independent_acceptance_pending"] is True
    assert report["execution_validation"]["physical_endpoint_files_retrieved"] is False
    assert report["bindings"]["mapped_forward_journal"]["sha256"] == P.sha256(
        paths["root"] / "mapped-forward-journal.jsonl"
    )
    with pytest.raises(P.ComparisonPublishError, match="already exists"):
        _publish(paths)


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda paths: (paths["root"] / "DONE.json").unlink(), "regular file missing"),
        (lambda paths: _mutate(paths["root"] / "DONE.json", "result_sha256", "f" * 64), "lifecycle"),
        (lambda paths: _mutate(paths["root"] / "result.json", "forward_audit.forward_calls", 2_831), "lifecycle"),
        (lambda paths: _drop_jsonl(paths["root"] / "diagnostic" / "diagnostic.jsonl"), "denominator"),
        (lambda paths: _drop_jsonl(paths["root"] / "fixed" / "training.jsonl"), "stage evidence"),
        (lambda paths: _mutate(paths["release"], "strict_zero_cleanup", False), "release"),
        (lambda paths: _mutate(paths["teacher_receipt"], "all_hashes_match", False), "teacher reference"),
        (lambda paths: _mutate(paths["root"] / "runtime-plan.json", "training_allowed", False), "runtime plan"),
        (lambda paths: _drop_jsonl(paths["root"] / "mapped-forward-journal.jsonl"), "journal"),
    ],
)
def test_hostile_lifecycle_hash_count_and_denominator_mutations_fail_closed(
    tmp_path: Path, mutation: Callable[[dict[str, Path]], None], match: str,
) -> None:
    paths = _build(tmp_path)
    mutation(paths)
    with pytest.raises((P.ComparisonPublishError, FileNotFoundError), match=match):
        _publish(paths)
    assert not paths["output"].exists()


def _mutate(path: Path, dotted: str, value: Any) -> None:
    record = json.loads(path.read_text())
    target = record
    fields = dotted.split(".")
    for field in fields[:-1]:
        target = target[field]
    target[fields[-1]] = value
    _write(path, record)


def _drop_jsonl(path: Path) -> None:
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")


def test_failed_marker_and_capture_or_checkpoint_crosslink_fail_closed(tmp_path: Path) -> None:
    paths = _build(tmp_path)
    _write(paths["root"] / "FAILED.json", {"error": "coexisting"})
    with pytest.raises(P.ComparisonPublishError, match="FAILED"):
        _publish(paths)

    paths = _build(tmp_path / "capture")
    _mutate_execution(paths, "capture_verification.captures", 127)
    with pytest.raises(P.ComparisonPublishError, match="capture verification"):
        _publish(paths)

    paths = _build(tmp_path / "endpoint")
    _mutate(paths["root"] / "fixed" / "stage-result.json", "checkpoint.source_identity", "wrong")
    _mutate_execution(paths, "training.fixed.checkpoint.source_identity", "wrong")
    with pytest.raises(P.ComparisonPublishError, match="checkpoint binding"):
        _publish(paths)


def _refresh_result_hash(paths: dict[str, Path]) -> None:
    _mutate(paths["root"] / "DONE.json", "result_sha256", P.sha256(paths["root"] / "result.json"))


def _mutate_execution(paths: dict[str, Path], dotted: str, value: Any) -> None:
    _mutate(paths["root"] / "execution-result.json", dotted, value)
    _mutate(paths["root"] / "result.json", dotted, value)
    _refresh_result_hash(paths)


def test_comparator_retains_ownership_of_objective_and_inventory_validity(tmp_path: Path) -> None:
    paths = _build(tmp_path)
    training = [json.loads(line) for line in (paths["root"] / "routed" / "training.jsonl").read_text().splitlines()]
    training[0]["original"]["loss"] = 999.0
    _jsonl(paths["root"] / "routed" / "training.jsonl", training)
    report = _publish(paths)
    assert report["classification"] == "invalid"
    assert report["comparison"]["valid"] is False
    assert report["quality_certified"] is False


def test_journal_rejects_flat_hash_and_prepared_geometry_mismatch(tmp_path: Path) -> None:
    paths = _build(tmp_path)
    journal_path = paths["root"] / "mapped-forward-journal.jsonl"
    rows = [json.loads(line) for line in journal_path.read_text().splitlines()]
    prepared = json.loads(PREPARED.read_text())
    first_pair = next(pair for pair in prepared["pairs"] if pair["case_id"] == rows[0]["case_id"])
    first_variant = first_pair["variants"][rows[0]["variant"]]
    assert rows[0]["input_tokens"] == (
        first_variant["target_geometry"]["suffix_ids"]["count"]
        + first_variant["answer_boundary"]["count"]
    )
    rows[0]["input_ids_sha256"] = P.canonical_sha256(rows[0]["input_ids"])
    _jsonl(journal_path, rows)
    with pytest.raises(P.ComparisonPublishError, match="journal"):
        _publish(paths)

    paths = _build(tmp_path / "old-boundary-semantics")
    journal_path = paths["root"] / "mapped-forward-journal.jsonl"
    rows = [json.loads(line) for line in journal_path.read_text().splitlines()]
    rows[0]["input_ids"] = rows[0]["input_ids"][:-1]
    rows[0]["input_tokens"] -= 1
    rows[0]["input_ids_sha256"] = P.canonical_sha256([rows[0]["input_ids"]])
    _jsonl(journal_path, rows)
    with pytest.raises(P.ComparisonPublishError, match="journal"):
        _publish(paths)

    paths = _build(tmp_path / "geometry")
    journal_path = paths["root"] / "mapped-forward-journal.jsonl"
    rows = [json.loads(line) for line in journal_path.read_text().splitlines()]
    rows[0]["cache_length"] += 1
    _jsonl(journal_path, rows)
    with pytest.raises(P.ComparisonPublishError, match="journal"):
        _publish(paths)


def test_initial_replay_matches_actual_pre_and_postdiagnostic_serialization(tmp_path: Path) -> None:
    paths = _build(tmp_path)
    stage_path = paths["root"] / "fixed" / "stage-result.json"
    result_path = paths["root"] / "result.json"
    stage = json.loads(stage_path.read_text())
    result = json.loads(result_path.read_text())
    assert "parent_own_nll" not in stage["initial_replay"]["rows"][0]
    assert result["initial_replay"]["fixed"]["rows"][0]["parent_own_nll"] == 0.5
    assert _publish(paths)["classification"] == "mechanism-supported"

    paths = _build(tmp_path / "invalid")
    stage_path = paths["root"] / "fixed" / "stage-result.json"
    stage = json.loads(stage_path.read_text())
    result = json.loads((paths["root"] / "result.json").read_text())
    stage["initial_replay"] = result["initial_replay"]["fixed"]
    _write(stage_path, stage)
    with pytest.raises(P.ComparisonPublishError, match="initial replay"):
        _publish(paths)
