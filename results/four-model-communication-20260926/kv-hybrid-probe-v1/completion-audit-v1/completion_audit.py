#!/usr/bin/env python3
"""Read-only completion audit for the post-measurement hybrid-probe failure."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Sequence, cast

SCHEMA = "kv-hybrid-probe-completion-audit/v1"
SCIENCE_SCHEMA = "kv-hybrid-science-result/v1"
CASE_SCHEMA = "kv-hybrid-case-evidence/v1"
EXPECTED_FAILURE = "binding must have exactly path, sha256, and bytes"
APPROVED_PROTOCOL_SHA256 = "e8e722ed6aa89c480ce3558d7757e003b87ff5803cc632621cf8c33bd37c3ecf"
APPROVED_SCORER_SHA256 = "f2247d99da84db37e342b4a78555f0699c780e7197f423e205d64732388dc585"
ARMS = {
    "split_native", "mapped", "source_zero",
    "oracle_native_k_mapped_v", "oracle_mapped_k_native_v",
}


class AuditError(ValueError):
    """The preserved run does not satisfy the completion-audit contract."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read(path: Path) -> Any:
    return json.loads(path.read_text())


def parse_maps(values: Sequence[str]) -> tuple[tuple[PurePosixPath, Path], ...]:
    mappings = []
    for value in values:
        remote, separator, local = value.partition("=")
        remote_path = PurePosixPath(remote)
        local_path = Path(local).resolve()
        if not separator or not remote_path.is_absolute() or not local_path.is_absolute():
            raise AuditError("path maps must be REMOTE_ABSOLUTE=LOCAL_ABSOLUTE")
        mappings.append((remote_path, local_path))
    if not mappings:
        raise AuditError("at least one explicit remote-to-local path map is required")
    return tuple(sorted(mappings, key=lambda item: len(item[0].parts), reverse=True))


def resolve_remote(path_value: str, mappings: Sequence[tuple[PurePosixPath, Path]]) -> Path:
    remote = PurePosixPath(path_value)
    if not remote.is_absolute():
        raise AuditError(f"remote evidence path is not absolute: {path_value}")
    for prefix, local in mappings:
        try:
            relative = remote.relative_to(prefix)
        except ValueError:
            continue
        candidate = local.joinpath(*relative.parts).resolve()
        if not candidate.is_relative_to(local):
            raise AuditError("mapped path escaped its local evidence root")
        return candidate
    raise AuditError(f"no explicit local mapping for remote path: {path_value}")


def _bound_path(
    record: Any,
    mappings: Sequence[tuple[PurePosixPath, Path]],
    *,
    require_bytes: bool,
) -> Path:
    required = {"path", "sha256", "bytes"} if require_bytes else {"path", "sha256"}
    if not isinstance(record, Mapping) or set(record) != required:
        raise AuditError(f"bound record must contain exactly {sorted(required)}")
    path = resolve_remote(str(record["path"]), mappings)
    if path.is_symlink() or not path.is_file():
        raise AuditError(f"bound evidence is not a regular file: {path}")
    if require_bytes and path.stat().st_size != record["bytes"]:
        raise AuditError(f"bound evidence byte count changed: {path}")
    if sha256(path) != record["sha256"]:
        raise AuditError(f"bound evidence hash changed: {path}")
    return path


def _jsonl(path: Path) -> list[Mapping[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        value = json.loads(line)
        if not isinstance(value, Mapping):
            raise AuditError(f"JSONL row is not an object: {path}:{line_number}")
        rows.append(value)
    return rows


def _prefix_hashes(raw_path: Path) -> list[str]:
    lines = raw_path.read_bytes().splitlines(keepends=True)
    if len(lines) != 80 or any(not line.endswith(b"\n") for line in lines):
        raise AuditError("raw rows must contain exactly 80 newline-terminated records")
    return [hashlib.sha256(b"".join(lines[:end])).hexdigest() for end in range(10, 81, 10)]


def validate_case_evidence(
    run_root: Path,
    science: Mapping[str, Any],
    mappings: Sequence[tuple[PurePosixPath, Path]],
    expected_case_ids: Sequence[str],
) -> list[dict[str, Any]]:
    records = science.get("case_evidence_files")
    if not isinstance(records, list) or len(records) != 8:
        raise AuditError("science result must bind exactly eight case evidence files")
    expected = list(expected_case_ids)
    if science.get("case_ids") != expected or len(set(expected)) != 8:
        raise AuditError("science case inventory differs from the protocol")
    raw_path = run_root / "raw-rows.jsonl"
    prefix_hashes = _prefix_hashes(raw_path)
    observed_paths: set[Path] = set()
    result = []
    for index, (case_id, record) in enumerate(zip(expected, records, strict=True)):
        if not isinstance(record, Mapping) or set(record) != {"case_id", "path", "sha256", "bytes"}:
            raise AuditError("case evidence record must use the actual four-key producer shape")
        if record["case_id"] != case_id:
            raise AuditError("case evidence record case_id is out of order or incorrect")
        path = _bound_path(
            {key: record[key] for key in ("path", "sha256", "bytes")},
            mappings,
            require_bytes=True,
        )
        expected_path = (run_root / "case-evidence" / f"{case_id}.json").resolve()
        if path != expected_path or path in observed_paths:
            raise AuditError("case evidence path does not match its case filename")
        observed_paths.add(path)
        evidence = _read(path)
        if (
            not isinstance(evidence, Mapping)
            or evidence.get("schema") != CASE_SCHEMA
            or evidence.get("case_id") != case_id
            or evidence.get("row_count") != 10
            or set(evidence.get("arms", ())) != ARMS
            or evidence.get("raw_rows_sha256_through_case") != prefix_hashes[index]
            or any(evidence.get(flag) is not False for flag in
                   ("quality_certified", "promotion_allowed", "training_allowed"))
        ):
            raise AuditError(f"case evidence content is invalid: {case_id}")
        result.append({
            "case_id": case_id,
            "path": str(path),
            "sha256": record["sha256"],
            "bytes": record["bytes"],
            "raw_rows_sha256_through_case": prefix_hashes[index],
        })
    actual = {path.resolve() for path in (run_root / "case-evidence").glob("*.json")}
    if actual != observed_paths:
        raise AuditError("case evidence directory has missing or extra files")
    return result


def _load_scorer(path: Path) -> Callable[..., Mapping[str, Any]]:
    spec = importlib.util.spec_from_file_location("completion_audit_hybrid_score", path)
    if spec is None or spec.loader is None:
        raise AuditError("cannot load bound hybrid scorer")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    score = getattr(module, "score_probe", None)
    if not callable(score):
        raise AuditError("bound hybrid scorer lacks score_probe")
    return cast(Callable[..., Mapping[str, Any]], score)


def audit(
    run_root: Path,
    exit_record_path: Path,
    protocol_path: Path,
    mappings: Sequence[tuple[PurePosixPath, Path]],
    *,
    scorer_loader: Callable[[Path], Callable[..., Mapping[str, Any]]] = _load_scorer,
) -> dict[str, Any]:
    run_root = run_root.resolve()
    protocol_path = protocol_path.resolve()
    protocol_sha = sha256(protocol_path)
    if protocol_sha != APPROVED_PROTOCOL_SHA256:
        raise AuditError("protocol is not the exact approved launched protocol")
    protocol = _read(protocol_path)
    if protocol.get("schema") != "kv-hybrid-probe/v1":
        raise AuditError("protocol schema changed")
    if any(protocol.get(flag) is not False for flag in
           ("quality_certified", "promotion_allowed", "training_allowed", "network_allowed")):
        raise AuditError("protocol claim scope changed")
    checked_bindings = []
    for group_name in ("bindings", "code_files"):
        group = protocol.get(group_name)
        if not isinstance(group, Mapping):
            raise AuditError(f"protocol {group_name} missing")
        for name, record in group.items():
            path = _bound_path(record, mappings, require_bytes=True)
            checked_bindings.append({"name": f"{group_name}.{name}", "path": str(path),
                                     "sha256": record["sha256"], "bytes": record["bytes"]})

    raw_path = run_root / "raw-rows.jsonl"
    science_path = run_root / "science-result.json"
    failed_path = run_root / "FAILED.json"
    run_path = run_root / "RUN.json"
    for path in (raw_path, science_path, run_path, failed_path, exit_record_path):
        if path.is_symlink() or not path.is_file():
            raise AuditError(f"required completion evidence missing: {path}")
    if any((run_root / name).exists() for name in ("DONE.json", "score.json", "scientific-result.json")):
        raise AuditError("failed integration run unexpectedly contains success evidence")

    science = _read(science_path)
    expected_cases = protocol.get("case_ids")
    if (
        not isinstance(science, Mapping)
        or science.get("schema") != SCIENCE_SCHEMA
        or science.get("physical_rows") != 80
        or science.get("baseline_rows") != 48
        or science.get("oracle_rows") != 32
        or not isinstance(expected_cases, list)
        or science.get("case_ids") != expected_cases
        or any(science.get(flag) is not False for flag in
               ("quality_certified", "promotion_allowed", "training_allowed"))
        or resolve_remote(str(science.get("raw_rows")), mappings) != raw_path
        or science.get("raw_rows_sha256") != sha256(raw_path)
    ):
        raise AuditError("science result does not bind the complete raw measurement artifact")
    rows = _jsonl(raw_path)
    if len(rows) != 80:
        raise AuditError("raw measurement inventory is not 80 rows")
    cases = validate_case_evidence(run_root, science, mappings, expected_cases)

    failed = _read(failed_path)
    run = _read(run_path)
    exit_record = _read(exit_record_path)
    pid = run.get("pid")
    if (
        run.get("schema") != "kv-hybrid-probe/v1/run"
        or isinstance(pid, bool)
        or not isinstance(pid, int)
        or pid <= 0
        or run.get("protocol_sha256") != protocol_sha
        or failed.get("schema") != "kv-hybrid-probe/v1/failed"
        or failed.get("pid") != pid
        or failed.get("error_type") != "ValueError"
        or failed.get("error") != EXPECTED_FAILURE
        or failed.get("quality_certified") is not False
        or failed.get("promotion_allowed") is not False
        or exit_record.get("schema") != "kv-hybrid-probe-exit/v1"
        or exit_record.get("pid") != pid
        or exit_record.get("plan_file_sha256") != protocol_sha
        or exit_record.get("returncode") != 1
        or exit_record.get("driver_running_at_monitor_exit") is not False
        or exit_record.get("monitor_error") is not None
        or exit_record.get("quality_certified") is not False
    ):
        raise AuditError("terminal evidence is not the expected post-measurement integration failure")

    base_plan_path = next(
        Path(item["path"]) for item in checked_bindings if item["name"] == "bindings.base_plan"
    )
    base_plan = _read(base_plan_path)
    plan_bindings = base_plan.get("bindings")
    if not isinstance(plan_bindings, Mapping):
        raise AuditError("base plan bindings missing")
    selection_path = _bound_path(plan_bindings["selection"], mappings, require_bytes=False)
    tokenization_path = _bound_path(plan_bindings["tokenization"], mappings, require_bytes=False)
    previous_rows_path = next(
        Path(item["path"]) for item in checked_bindings if item["name"] == "bindings.previous_rows"
    )
    previous_score_path = next(
        Path(item["path"]) for item in checked_bindings if item["name"] == "bindings.previous_score"
    )
    scorer_path = next(
        Path(item["path"]) for item in checked_bindings if item["name"] == "code_files.hybrid_score.py"
    )
    if sha256(scorer_path) != APPROVED_SCORER_SHA256:
        raise AuditError("hybrid scorer is not the exact approved frozen scorer")
    score_probe = scorer_loader(scorer_path)
    score = score_probe(
        rows,
        _jsonl(previous_rows_path),
        _read(selection_path),
        _read(tokenization_path),
        _read(previous_score_path),
    )
    if (
        score.get("schema") != "kv-hybrid-probe-report/v1"
        or any(score.get(flag) is not False for flag in
               ("quality_certified", "promotion_allowed", "training_allowed"))
    ):
        raise AuditError("unmodified scorer returned an invalid report")

    logs = []
    for name in ("cuda-runtime-evidence.jsonl", "cuda-memory.jsonl"):
        path = run_root / name
        if path.is_symlink() or not path.is_file():
            raise AuditError(f"runtime log is not a regular file: {name}")
        values = _jsonl(path)
        if not values:
            raise AuditError(f"runtime log is empty: {name}")
        logs.append({"path": str(path), "sha256": sha256(path),
                     "bytes": path.stat().st_size, "rows": len(values)})
    return {
        "schema": SCHEMA,
        "evaluation_valid": True,
        "terminal_status": "FAILED-post-measurement-integration",
        "failure": {"error_type": "ValueError", "error": EXPECTED_FAILURE,
                    "exit_returncode": 1,
                    "run_record": {"path": str(run_path), "sha256": sha256(run_path),
                                   "bytes": run_path.stat().st_size},
                    "failed_record": {"path": str(failed_path),
                                      "sha256": sha256(failed_path),
                                      "bytes": failed_path.stat().st_size},
                    "exit_record": {"path": str(exit_record_path.resolve()),
                                    "sha256": sha256(exit_record_path),
                                    "bytes": exit_record_path.stat().st_size}},
        "inventory": {"rows": 80, "baseline_rows": 48, "oracle_rows": 32,
                      "cases": 8, "case_evidence_files": len(cases)},
        "raw_rows": {"path": str(raw_path), "sha256": sha256(raw_path),
                     "bytes": raw_path.stat().st_size},
        "science_result": {"path": str(science_path), "sha256": sha256(science_path),
                           "bytes": science_path.stat().st_size},
        "score": score,
        "case_evidence": cases,
        "runtime_logs": logs,
        "final_cleanup_verified": False,
        "quality_certified": False,
        "promotion_allowed": False,
        "training_allowed": False,
        "protocol": {"path": str(protocol_path), "sha256": sha256(protocol_path),
                     "bindings_verified": checked_bindings},
        "path_mappings": [
            {"remote": str(remote), "local": str(local)} for remote, local in mappings
        ],
        "interpretation": (
            "All measurements pass the frozen scorer, but the launched driver failed "
            "after measurement on the four-key case-evidence integration bug. This "
            "audit does not claim successful driver cleanup or terminal DONE."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--exit-record", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--map", action="append", default=[], dest="maps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(
        args.run_root, args.exit_record, args.protocol, parse_maps(args.maps)
    )
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
