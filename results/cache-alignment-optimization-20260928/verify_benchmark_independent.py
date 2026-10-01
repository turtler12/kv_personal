#!/usr/bin/env python3
"""Independent CPU verifier for the completed cache-alignment benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

PROTOCOL_SHA256 = "a65a0874864013ebc5c6a3ae4611976e12b825a4b407769ecb5ee65a86a45741"
ARMS = (
    "dense-sequential-cold",
    "sparse-sequential-cold",
    "sparse-overlap-cold",
    "dense-metadata-hit",
    "sparse-metadata-hit",
)
CONTROLS = (
    "mapped",
    "native",
    "split_native",
    "wrong_native",
    "no_context",
    "sourcezero",
    "targetzero",
    "wrongsource",
)
OPTIMIZED_ARMS = ARMS[1:]
SUFFIX_ONLY_CONTROLS = {"mapped", "sourcezero", "targetzero", "wrongsource"}
PREFIX_CONTROLS = {"native", "split_native", "wrong_native"}
BUCKETS = (256, 512, 1024)
EXPECTED_ROWS = 10_240
EXPECTED_COMPARISONS = 8_192
EXPECTED_HISTORIC = 1_728
TORCH_NUM_THREADS = 8


class VerificationError(RuntimeError):
    pass


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def read_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise VerificationError(f"cannot read {label}: {error}") from error
    if not isinstance(value, dict):
        raise VerificationError(f"{label} must be an object")
    return value


def write_new_durable(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def require_exited(pid: int) -> None:
    if isinstance(pid, bool) or pid <= 1:
        raise VerificationError("expected PID must be an integer greater than one")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    except PermissionError as error:
        raise VerificationError(f"cannot prove benchmark PID {pid} exited") from error
    raise VerificationError(f"benchmark PID {pid} is still active; partial scoring forbidden")


def bind_file(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise VerificationError(f"not a file: {resolved}")
    return {
        "path": str(resolved),
        "sha256": file_sha256(resolved),
        "bytes": resolved.stat().st_size,
    }


def append_error(errors: list[str], message: str) -> None:
    errors.append(message)


def validate_protocol(protocol_path: Path, errors: list[str]) -> dict[str, Any]:
    protocol_binding = bind_file(protocol_path)
    if protocol_binding["sha256"] != PROTOCOL_SHA256:
        raise VerificationError("frozen GPU protocol hash changed")
    sidecar = protocol_path.with_suffix(protocol_path.suffix + ".sha256")
    sidecar_binding = bind_file(sidecar)
    if sidecar.read_text().strip() != PROTOCOL_SHA256:
        raise VerificationError("frozen GPU protocol sidecar changed")
    protocol = read_object(protocol_path, "GPU protocol")
    if (
        protocol.get("schema") != "cache-alignment-gpu-benchmark/v1"
        or tuple(protocol.get("arms", ())) != ARMS
        or tuple(protocol.get("controls", ())) != CONTROLS
        or protocol.get("quality_certified") is not False
        or protocol.get("training_allowed") is not False
        or protocol.get("network_allowed") is not False
    ):
        raise VerificationError("frozen GPU protocol contract changed")
    bindings = protocol.get("bindings")
    if not isinstance(bindings, dict) or len(bindings) != 18:
        raise VerificationError("frozen protocol binding inventory changed")
    for name, record in bindings.items():
        if not isinstance(record, dict) or set(record) != {"path", "sha256"}:
            append_error(errors, f"invalid frozen binding record: {name}")
            continue
        path = Path(str(record["path"]))
        if not path.is_absolute() or not path.is_file():
            append_error(errors, f"frozen binding missing: {name}")
        elif file_sha256(path) != record["sha256"]:
            append_error(errors, f"frozen binding changed: {name}")
    return {
        "value": protocol,
        "binding": protocol_binding,
        "sidecar": sidecar_binding,
    }


def read_rows(path: Path, errors: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                append_error(errors, f"blank raw row line: {line_number}")
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise VerificationError(f"invalid raw row {line_number}: {error}") from error
            if not isinstance(row, dict):
                raise VerificationError(f"raw row {line_number} is not an object")
            rows.append(row)
    if len(rows) != EXPECTED_ROWS:
        append_error(errors, f"raw row count {len(rows)} != {EXPECTED_ROWS}")
    return rows


def finite_positive(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0
    )


def validate_summary_errors(row: dict[str, Any], label: str, errors: list[str]) -> None:
    for field in ("raw", "aligned", "mapped"):
        maximum = row.get(f"{field}_max_abs")
        rms = row.get(f"{field}_rms")
        valid = all(
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
            and value >= 0
            for value in (maximum, rms)
        )
        if not valid:
            append_error(errors, f"{label} invalid {field} tensor-error summary")
            continue
        assert isinstance(maximum, (int, float))
        assert isinstance(rms, (int, float))
        if float(rms) > float(maximum):
            append_error(errors, f"{label} invalid {field} tensor-error summary")
        elif (maximum == 0) != (rms == 0):
            append_error(errors, f"{label} inconsistent zero {field} tensor-error summary")


def validate_row_metadata(
    rows: list[dict[str, Any]],
    protocol: dict[str, Any],
    gate_errors: list[str],
    audit_errors: list[str],
) -> tuple[
    dict[tuple[str, str, str], dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    cases = protocol["length_cases"] + protocol["heldout_cases"]
    case_by_id = {case["id"]: case for case in cases}
    if len(cases) != 256 or len(case_by_id) != 256:
        append_error(audit_errors, "protocol does not contain 256 unique cases")
    expected = {
        (case_id, control, arm)
        for case_id in case_by_id
        for control in CONTROLS
        for arm in ARMS
    }
    indexed: dict[tuple[str, str, str], dict[str, Any]] = {}
    duplicate = False
    for number, row in enumerate(rows, 1):
        key = (row.get("case_id"), row.get("control"), row.get("arm"))
        if not all(isinstance(item, str) for item in key):
            append_error(audit_errors, f"row {number} has invalid key")
            continue
        typed_key = (str(key[0]), str(key[1]), str(key[2]))
        if typed_key in indexed:
            duplicate = True
        indexed[typed_key] = row
        if not finite_positive(row.get("pipeline_ms")):
            append_error(
                gate_errors,
                f"non-positive or non-finite timing for {row.get('case_id')}",
            )
        validate_summary_errors(row, repr(typed_key), audit_errors)
    if duplicate:
        append_error(gate_errors, "duplicate benchmark rows")
    missing = expected.difference(indexed)
    extra = set(indexed).difference(expected)
    if missing:
        append_error(gate_errors, f"missing {len(missing)} expected benchmark rows")
    if extra:
        append_error(gate_errors, f"found {len(extra)} unexpected benchmark rows")

    parity_fields = (
        "generated_ids",
        "eos",
        "answer",
        "normalized",
        "gold",
        "correct_original",
        "correct_counterfactual",
        "control_classification",
        "target_forward_lengths",
        "target_prefix_forwarded",
    )
    for case_id, case in case_by_id.items():
        for control in CONTROLS:
            dense = indexed.get((case_id, control, ARMS[0]))
            if dense is None:
                continue
            counterfactual = control in {"wrongsource", "wrong_native"}
            expected_gold = case.get("wrong_answer") if counterfactual else case.get("answer")
            normalized = str(dense.get("answer", "")).lower().strip(". !\n")
            expected_prefix = control in PREFIX_CONTROLS
            if dense.get("gold") != expected_gold:
                append_error(gate_errors, f"{case_id}/{control} has wrong frozen gold")
            if dense.get("control_classification") != (
                "counterfactual" if counterfactual else "original"
            ):
                append_error(
                    gate_errors,
                    f"{case_id}/{control} has wrong control classification",
                )
            if dense.get("normalized") != normalized:
                append_error(
                    gate_errors,
                    f"{case_id}/{control} has inconsistent normalization",
                )
            if dense.get("correct_original") != (
                dense.get("eos") is True and normalized == case.get("answer")
            ):
                append_error(
                    gate_errors,
                    f"{case_id}/{control} has wrong original classification",
                )
            if dense.get("correct_counterfactual") != (
                dense.get("eos") is True and normalized == case.get("wrong_answer")
            ):
                append_error(
                    gate_errors,
                    f"{case_id}/{control} has wrong counterfactual classification",
                )
            if dense.get("target_prefix_forwarded") is not expected_prefix:
                append_error(
                    audit_errors,
                    f"{case_id}/{control} target-prefix provenance is inconsistent",
                )
            if control in SUFFIX_ONLY_CONTROLS:
                trace = dense.get("target_forward_lengths")
                suffix = dense.get("suffix_tokens")
                if (
                    not isinstance(trace, list)
                    or not trace
                    or trace[0] != suffix
                    or any(value != 1 for value in trace[1:])
                    or dense.get("target_prefix_forwarded") is not False
                ):
                    append_error(gate_errors, f"{case_id}/{control} replayed receiver prefix")
            for arm in OPTIMIZED_ARMS:
                optimized = indexed.get((case_id, control, arm))
                if optimized is None:
                    continue
                for field in parity_fields:
                    if optimized.get(field) != dense.get(field):
                        append_error(
                            gate_errors,
                            f"{case_id}/{control}/{arm} differs in {field}",
                        )
                if control not in SUFFIX_ONLY_CONTROLS:
                    for field in ("raw", "aligned", "mapped"):
                        if (
                            optimized.get(f"{field}_max_abs") != 0
                            or optimized.get(f"{field}_rms") != 0
                        ):
                            append_error(
                                audit_errors,
                                f"{case_id}/{control}/{arm} nonzero empty {field} error",
                            )
            for field in ("raw", "aligned", "mapped"):
                if dense.get(f"{field}_max_abs") != 0 or dense.get(f"{field}_rms") != 0:
                    append_error(
                        audit_errors,
                        f"{case_id}/{control}/dense nonzero {field} self-error",
                    )
    return indexed, case_by_id


def validate_historic(
    indexed: dict[tuple[str, str, str], dict[str, Any]],
    protocol: dict[str, Any],
    gate_errors: list[str],
    audit_errors: list[str],
) -> None:
    historic = protocol.get("historic_outputs")
    if not isinstance(historic, list) or len(historic) != EXPECTED_HISTORIC:
        append_error(audit_errors, "historical output inventory is not exactly 1728 rows")
        return
    keys = [(item.get("case_id"), item.get("control")) for item in historic]
    if len(set(keys)) != EXPECTED_HISTORIC:
        append_error(audit_errors, "historical output keys are not unique")
    for item in historic:
        dense = indexed.get((item.get("case_id"), item.get("control"), ARMS[0]))
        if dense is None:
            append_error(
                gate_errors,
                f"missing dense historical comparison {item.get('case_id')}/{item.get('control')}",
            )
            continue
        for field in ("generated_ids", "eos", "answer"):
            if dense.get(field) != item.get(field):
                append_error(
                    gate_errors,
                    f"new dense differs from frozen row for "
                    f"{item.get('case_id')}/{item.get('control')}/{field}",
                )


def safe_evidence_path(row: dict[str, Any], root: Path) -> Path:
    value = row.get("logits_evidence")
    if not isinstance(value, str):
        raise VerificationError("row lacks logits_evidence path")
    path = Path(value).resolve(strict=True)
    try:
        path.relative_to(root)
    except ValueError as error:
        raise VerificationError(f"logit evidence escapes output: {path}") from error
    return path


def load_logits(path: Path, expected_sha: Any) -> tuple[Any, dict[str, Any]]:
    import torch

    binding = bind_file(path)
    if binding["sha256"] != expected_sha:
        raise VerificationError(f"logit evidence hash changed: {path}")
    value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, dict) or "first_logits" not in value:
        raise VerificationError(f"invalid logit evidence payload: {path}")
    tensor = value["first_logits"].detach().to(device="cpu", dtype=torch.float32).flatten()
    if tensor.numel() == 0 or not bool(torch.isfinite(tensor).all()):
        raise VerificationError(f"non-finite or empty logits: {path}")
    return tensor, binding


def compare_logits_1d(reference: Any, actual: Any) -> tuple[float, float]:
    import torch

    dense = reference.detach().to(device="cpu", dtype=torch.float32).flatten()
    optimized = actual.detach().to(device="cpu", dtype=torch.float32).flatten()
    if dense.shape != optimized.shape or dense.numel() == 0:
        raise VerificationError("comparison logits must have equal nonzero shape")
    if not bool(torch.isfinite(dense).all() and torch.isfinite(optimized).all()):
        raise VerificationError("comparison logits must be finite")
    maximum = (optimized - dense).abs().max()
    dense_log = dense.log_softmax(-1)
    optimized_log = optimized.log_softmax(-1)
    kl = torch.sum(dense_log.exp() * (dense_log - optimized_log)).clamp_min(0)
    if not bool(torch.isfinite(maximum) and torch.isfinite(kl)):
        raise VerificationError("logit comparison result is non-finite")
    return float(maximum), float(kl)


def verify_logits(
    indexed: dict[tuple[str, str, str], dict[str, Any]],
    case_ids: Iterable[str],
    output: Path,
    gate_errors: list[str],
    audit_errors: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch

    torch.set_num_threads(TORCH_NUM_THREADS)
    if torch.get_num_threads() != TORCH_NUM_THREADS:
        raise VerificationError("cannot pin independent CPU verifier to eight threads")
    evidence_root = (output / "first-logits").resolve(strict=True)
    evidence: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []
    seen: set[Path] = set()
    common_size: int | None = None
    for case_id in case_ids:
        for control in CONTROLS:
            group = [indexed.get((case_id, control, arm)) for arm in ARMS]
            if any(row is None for row in group):
                continue
            tensors = []
            valid_group = True
            for arm, row in zip(ARMS, group, strict=True):
                assert row is not None
                try:
                    path = safe_evidence_path(row, evidence_root)
                    if path in seen:
                        raise VerificationError(f"reused logit evidence path: {path}")
                    seen.add(path)
                    tensor, binding = load_logits(path, row.get("logits_sha256"))
                    binding["relative_path"] = str(path.relative_to(evidence_root))
                    manifest.append(binding)
                    if common_size is None:
                        common_size = int(tensor.numel())
                    if tensor.numel() != common_size:
                        raise VerificationError(f"logit vector shape changed: {path}")
                    tensors.append(tensor)
                except (OSError, RuntimeError, VerificationError, ValueError) as error:
                    append_error(audit_errors, f"{case_id}/{control}/{arm}: {error}")
                    valid_group = False
            if not valid_group or len(tensors) != len(ARMS):
                continue
            dense = tensors[0]
            for index, (arm, optimized) in enumerate(
                zip(OPTIMIZED_ARMS, tensors[1:], strict=True)
            ):
                try:
                    difference, kl = compare_logits_1d(dense, optimized)
                except VerificationError as error:
                    append_error(
                        audit_errors,
                        f"{case_id}/{control}/{arm} {error}",
                    )
                    continue
                row = group[index + 1]
                assert row is not None
                item = {
                    "case_id": case_id,
                    "control": control,
                    "arm": arm,
                    "first_logit_max_abs": difference,
                    "kl_dense_to_optimized": kl,
                    "logits_sha256": row["logits_sha256"],
                }
                for field in ("raw", "aligned", "mapped"):
                    item[f"{field}_max_abs"] = float(row[f"{field}_max_abs"])
                    item[f"{field}_rms"] = float(row[f"{field}_rms"])
                evidence.append(item)
                if item["first_logit_max_abs"] > 0.05 or item["kl_dense_to_optimized"] > 1e-5:
                    append_error(
                        gate_errors,
                        f"{case_id}/{control}/{arm} numerical gate failed",
                    )
    if len(seen) != EXPECTED_ROWS:
        append_error(
            audit_errors,
            f"full-logit evidence count {len(seen)} != {EXPECTED_ROWS}",
        )
    if len(evidence) != EXPECTED_COMPARISONS:
        append_error(
            audit_errors,
            f"numerical comparison count {len(evidence)} != {EXPECTED_COMPARISONS}",
        )
    on_disk = {path.resolve() for path in evidence_root.glob("*.pt")}
    if on_disk != seen:
        append_error(
            audit_errors,
            f"logit directory has {len(on_disk.symmetric_difference(seen))} unbound/missing files",
        )
    manifest.sort(key=lambda item: item["relative_path"])
    return evidence, {
        "count": len(manifest),
        "bytes": sum(int(item["bytes"]) for item in manifest),
        "manifest_sha256": canonical_sha256(manifest),
        "vector_size": common_size,
        "torch_num_threads": torch.get_num_threads(),
    }


def recompute_speed(
    indexed: dict[tuple[str, str, str], dict[str, Any]],
    protocol: dict[str, Any],
    gate_errors: list[str],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for bucket in BUCKETS:
        ids = [
            case["id"]
            for case in protocol["length_cases"]
            if case.get("bucket_target_tokens") == bucket
        ]
        ratios = []
        for case_id in ids:
            dense = indexed.get((case_id, "mapped", ARMS[0]))
            optimized = indexed.get((case_id, "mapped", "sparse-overlap-cold"))
            if dense is not None and optimized is not None and finite_positive(dense.get("pipeline_ms")):
                ratios.append(float(optimized["pipeline_ms"]) / float(dense["pipeline_ms"]))
        median = statistics.median(ratios) if ratios else None
        passed = len(ids) == 16 and len(ratios) == 16 and median is not None and median < 0.95
        result[str(bucket)] = {
            "count": len(ratios),
            "expected_count": len(ids),
            "median_paired_ratio": median,
            "passed": passed,
        }
        if not passed:
            append_error(gate_errors, f"bucket {bucket} speed gate failed")
    return result


def compare_frozen_score(
    score: dict[str, Any],
    rows_sha: str,
    speed: dict[str, Any],
    evidence: list[dict[str, Any]],
    audit_errors: list[str],
) -> None:
    if score.get("schema") != "cache-alignment-gpu-score/v1":
        append_error(audit_errors, "frozen score schema changed")
    if score.get("rows_sha256") != rows_sha:
        append_error(audit_errors, "frozen score raw-row hash differs")
    if score.get("speed") != speed:
        append_error(audit_errors, "frozen score speed result differs")
    frozen_evidence = score.get("evidence")
    if not isinstance(frozen_evidence, list) or len(frozen_evidence) != len(evidence):
        append_error(audit_errors, "frozen score evidence inventory differs")
    else:
        for frozen, independent in zip(frozen_evidence, evidence, strict=True):
            for field in ("case_id", "control", "arm", "logits_sha256"):
                if frozen.get(field) != independent[field]:
                    append_error(audit_errors, f"frozen score evidence differs in {field}")
                    break
            for field in ("first_logit_max_abs", "kl_dense_to_optimized"):
                value = frozen.get(field)
                if not isinstance(value, (int, float)) or not math.isclose(
                    float(value), independent[field], rel_tol=1e-6, abs_tol=1e-9
                ):
                    append_error(audit_errors, f"frozen score evidence differs in {field}")
                    break
            for field in (
                "raw_max_abs",
                "raw_rms",
                "aligned_max_abs",
                "aligned_rms",
                "mapped_max_abs",
                "mapped_rms",
            ):
                value = frozen.get(field)
                if not isinstance(value, (int, float)) or not math.isclose(
                    float(value), independent[field], rel_tol=1e-12, abs_tol=1e-12
                ):
                    append_error(audit_errors, f"frozen score evidence differs in {field}")
                    break


def terminal_binding(output: Path) -> tuple[str, dict[str, Any], dict[str, Any]]:
    present = [name for name in ("DONE.json", "FAILED.json") if (output / name).is_file()]
    if len(present) != 1:
        raise VerificationError("completed output must have exactly one terminal marker")
    name = present[0]
    binding = bind_file(output / name)
    marker = read_object(output / name, "terminal marker")
    return name, binding, marker


def validate_terminal_result(
    terminal_name: str,
    marker: dict[str, Any],
    score: dict[str, Any] | None,
    raw_count: int,
    audit_errors: list[str],
) -> None:
    if score is None:
        append_error(audit_errors, "terminal result cannot be bound without score.json")
        return
    passed = score.get("passed") is True
    if terminal_name == "DONE.json":
        if marker.get("passed") is not True or marker.get("rows") != raw_count or not passed:
            append_error(audit_errors, "DONE marker differs from full frozen score")
        return
    if (
        marker.get("passed") is not False
        or marker.get("error_type") != "RuntimeError"
        or marker.get("error") != "benchmark preservation or speed gates failed"
        or passed
        or raw_count != EXPECTED_ROWS
    ):
        append_error(audit_errors, "FAILED marker is not the frozen gate-failure terminal")


def publish_review_and_release(
    review: dict[str, Any],
    release: dict[str, Any],
    review_path: Path,
    release_path: Path,
) -> dict[str, Any] | None:
    write_new_durable(review_path, review)
    if review["audit_errors"]:
        return None
    release["review"] = bind_file(review_path)
    write_new_durable(release_path, release)
    return release


def verify(
    *, protocol_path: Path, output: Path, expected_pid: int, review_path: Path, release_path: Path
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if review_path.exists() or release_path.exists():
        raise VerificationError("review/release artifact already exists")
    require_exited(expected_pid)
    output = output.resolve(strict=True)
    audit_errors: list[str] = []
    gate_errors: list[str] = []
    verifier_paths = {
        "independent_verifier": Path(__file__).resolve(),
        "independent_verifier_tests": Path(__file__).with_name(
            "test_verify_benchmark_independent.py"
        ).resolve(),
    }
    verifier_bindings = {
        name: bind_file(path) for name, path in verifier_paths.items()
    }
    frozen = validate_protocol(protocol_path.resolve(strict=True), audit_errors)
    protocol = frozen["value"]
    terminal_name, terminal, marker = terminal_binding(output)
    raw_path = output / "raw-rows.jsonl"
    score_path = output / "score.json"
    raw_binding = bind_file(raw_path)
    rows = read_rows(raw_path, audit_errors)
    indexed, cases = validate_row_metadata(rows, protocol, gate_errors, audit_errors)
    validate_historic(indexed, protocol, gate_errors, audit_errors)
    evidence, evidence_manifest = verify_logits(
        indexed, cases, output, gate_errors, audit_errors
    )
    speed = recompute_speed(indexed, protocol, gate_errors)
    rows_sha = canonical_sha256(rows)
    score_binding: dict[str, Any] | None = None
    score: dict[str, Any] | None = None
    if score_path.is_file():
        score_binding = bind_file(score_path)
        score = read_object(score_path, "frozen score")
        compare_frozen_score(score, rows_sha, speed, evidence, audit_errors)
    else:
        append_error(audit_errors, "completed benchmark lacks score.json")
    validate_terminal_result(terminal_name, marker, score, len(rows), audit_errors)
    snapshots = {}
    snapshot_root = output / "snapshots"
    expected_snapshots = {
        "prepared-protocol.json": frozen["binding"]["sha256"],
        "prepared-protocol.json.sha256": frozen["sidecar"]["sha256"],
        "benchmark_gpu.py": protocol["bindings"]["benchmark_gpu"]["sha256"],
        "fast_pipeline.py": protocol["bindings"]["fast_pipeline"]["sha256"],
        "preprocessing.py": protocol["bindings"]["preprocessing"]["sha256"],
        "sparse_alignment.py": protocol["bindings"]["sparse_alignment"]["sha256"],
        "dense_alignment.py": protocol["bindings"]["dense_alignment"]["sha256"],
    }
    for name, expected_sha in expected_snapshots.items():
        try:
            record = bind_file(snapshot_root / name)
            snapshots[name] = record
            if record["sha256"] != expected_sha:
                append_error(audit_errors, f"snapshot differs: {name}")
        except (OSError, VerificationError) as error:
            append_error(audit_errors, f"snapshot missing: {name}: {error}")
    frozen_errors = score.get("errors") if score else None
    if not isinstance(frozen_errors, list):
        append_error(audit_errors, "frozen score errors are missing")
    elif not all(isinstance(error, str) for error in frozen_errors):
        append_error(audit_errors, "frozen score errors are not strings")
    elif score is not None and score.get("passed") is not (frozen_errors == []):
        append_error(audit_errors, "frozen score passed flag disagrees with its errors")
    elif Counter(frozen_errors) != Counter(gate_errors):
        append_error(
            audit_errors,
            "independent benchmark gate failures differ from frozen score errors",
        )
    for name, path in verifier_paths.items():
        if bind_file(path) != verifier_bindings[name]:
            append_error(audit_errors, f"independent verifier changed during audit: {name}")
    benchmark_passed = (
        not audit_errors
        and not gate_errors
        and score is not None
        and score.get("passed") is True
    )
    review = {
        "schema": "cache-alignment-benchmark-independent-review/v1",
        "independent_review": True,
        "evaluated": True,
        "benchmark_process_exited": True,
        "expected_pid": expected_pid,
        "experiment_output": str(output),
        "benchmark_passed": benchmark_passed,
        "quality_certified": False,
        "long_qualified": False,
        "audit_errors": audit_errors,
        "benchmark_gate_failures": gate_errors,
        "counts": {
            "rows": len(rows),
            "cases": len(cases),
            "historic": len(protocol.get("historic_outputs", [])),
            "numerical_comparisons": len(evidence),
        },
        "speed": speed,
        "rows_sha256": rows_sha,
        "evidence": evidence_manifest,
        "bindings": {
            "protocol": frozen["binding"],
            "protocol_sidecar": frozen["sidecar"],
            "raw_rows": raw_binding,
            "score": score_binding,
            "completion_marker": terminal,
            "snapshots": snapshots,
            **verifier_bindings,
        },
        "criteria": {
            "first_logit_max_abs": 0.05,
            "kl_dense_to_optimized": 1e-5,
            "paired_cold_overlap_ratio_strictly_below": 0.95,
            "full_rows": EXPECTED_ROWS,
            "historical_rows": EXPECTED_HISTORIC,
        },
    }
    release = {
        "schema": "cache-alignment-experiment-release/v1",
        "independent_review": True,
        "evaluated": True,
        "benchmark_process_exited": True,
        "experiment_output": str(output),
        "completion_marker": terminal_name,
        "completion_marker_sha256": terminal["sha256"],
        "benchmark_passed": benchmark_passed,
        "quality_certified": False,
        "long_qualified": False,
    }
    return review, publish_review_and_release(
        review, release, review_path, release_path
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-pid", type=int, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    args = parser.parse_args()
    try:
        _, release = verify(
            protocol_path=args.protocol,
            output=args.output,
            expected_pid=args.expected_pid,
            review_path=args.review,
            release_path=args.release,
        )
    except BaseException as error:
        print(f"independent verifier: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0 if release is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
