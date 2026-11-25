#!/usr/bin/env python3
"""Build and validate the checksum-pinned local flagship release report.

This module is deliberately read-only apart from writing the requested report. It does
not import runners, contact a network, inspect live GPUs, or launch a model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

FORMAT = "qwen38-flagship-fail-closed-release-v1"
ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / "campaigns/qwen38_flagship_hillclimb_20261122"
GAP_PATH = CAMPAIGN / "COMPETITOR_GAP_REPORT_ROUTED_20261124.json"
MRCR_NO_GO_PATH = CAMPAIGN / "MRCR_NEXT_PROMOTION_DECISION_20261125.json"
MRCR_COMPARABILITY_PATH = CAMPAIGN / "MRCR_TARGET_COMPARABILITY_AUDIT_20261125.md"
TARGETS_PATH = CAMPAIGN / "qwen38_competitor_targets_frozen_20261122.json"
REPORT_PATH = CAMPAIGN / "FLAGSHIP_RELEASE_REPORT_20261125.json"
MATH_ROUTE_PATH = Path(
    "/Users/medha/.jcode/scratch/qwen38-lambda-math500-thinking-route-v4/"
    "math500-thinking-route-input-88d23c61f9e75d84f2a7cc4bfb5d61d6ff3854a3fc3225825603f50ab997993d.json"
)
MATH_ROUTE_SHA256 = "3d961b423e1038370705a0e8a291c7cfad27459edc3ee1a1f312c74c4dcaff79"

# This is a transcription only of the final coordinator-observed GPU state. The MATH
# route is loaded and validated from its exact checksum-pinned portable route file.
COORDINATOR_EVIDENCE: dict[str, Any] = {
    "evidence_kind": "coordinator-final-gpu-state-transcription",
    "recorded_at": "2026-11-25T07:31:22.962Z",
    "preserved_gpu_state": {
        "gpu0": {"state": "idle", "work_preserved": True},
        "gpu1": {"protected_compute_pid": 20268, "pid_preserved": True},
    },
}


class ReportError(RuntimeError):
    """Release evidence or report content failed closed."""


def canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def object_sha256(value: object) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ReportError(f"evidence must be a regular non-symlink file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReportError(f"cannot load JSON evidence {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ReportError(f"JSON evidence must be an object: {path}")
    return value


def evidence_pin(path: Path) -> dict[str, str]:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": file_sha256(path)}


def absolute_evidence_pin(path: Path, expected_sha256: str) -> dict[str, str]:
    actual = file_sha256(path)
    if actual != expected_sha256:
        raise ReportError(
            f"evidence SHA256 mismatch for {path}: expected {expected_sha256}, got {actual}"
        )
    return {"path": str(path), "sha256": actual}


def verified_math_route() -> dict[str, Any]:
    route = load_object(MATH_ROUTE_PATH)
    expected = {
        "format": "qwen38-math500-thinking-full-route-input-v1",
        "route": "math500-thinking-full-500",
        "candidate": "thinking",
        "correct": 484,
        "population_n": 500,
        "strict_score": "484/500",
        "frozen_target": "0.965",
        "scorer": "math500@v1",
        "strictly_exceeds_target": True,
        "result_key": "c241f07a0180e72e",
        "ordered_ids_sha256": "13dfa32c8227e8d28f5c0a2b353e801aab1bae95b51c5c9149dc6b1dbf5d914c",
    }
    absolute_evidence_pin(MATH_ROUTE_PATH, MATH_ROUTE_SHA256)
    for key, value in expected.items():
        if route.get(key) != value:
            raise ReportError(f"verified MATH route field mismatch: {key}")
    return route


def build_report() -> dict[str, Any]:
    gap = load_object(GAP_PATH)
    no_go = load_object(MRCR_NO_GO_PATH)
    targets = load_object(TARGETS_PATH)
    math_route = verified_math_route()
    rows = gap.get("gaps")
    target_map = targets.get("targets")
    if not isinstance(target_map, Mapping) or len(target_map) != 13:
        raise ReportError("frozen target evidence must contain exactly 13 targets")
    if not isinstance(rows, list) or len(rows) != 13:
        raise ReportError("routed gap evidence must contain exactly 13 outcomes")
    if no_go.get("decision") != "no_candidate":
        raise ReportError("MRCR decision is not the required no-candidate result")

    outcomes: list[dict[str, Any]] = []
    for raw in rows:
        if not isinstance(raw, Mapping):
            raise ReportError("malformed target outcome")
        row = dict(raw)
        eval_id = row.get("eval_id")
        if eval_id not in target_map:
            raise ReportError(f"routed outcome is absent from frozen targets: {eval_id}")
        if eval_id == "parity_math500@off":
            row.update({
                "status": "pass",
                "source": "0.968",
                "target": math_route["frozen_target"],
                "delta": format(Decimal("0.968") - Decimal(math_route["frozen_target"]), "f"),
                "deficit": "0",
                "route": math_route["route"],
                "strict_score": math_route["strict_score"],
                "evidence": "verified_math_route",
            })
        if eval_id == "parity_mrcr200@off":
            row.update({
                "status": "blocked_not_comparable",
                "comparable": False,
                "promotion_decision": "no_candidate",
                "release_effect": "fail_closed",
            })
        else:
            row["comparable"] = True
        outcomes.append(row)

    comparable = [row for row in outcomes if row["comparable"]]
    comparable_passed = sum(row["status"] == "pass" for row in comparable)
    if len(comparable) != 12 or comparable_passed != 12:
        raise ReportError("release requires exactly 12/12 comparable target passes")

    coordinator_sha = object_sha256(COORDINATOR_EVIDENCE)
    return {
        "format": FORMAT,
        "created_at": "2026-11-25T07:31:22.962Z",
        "release_status": "blocked_fail_closed",
        "local_only": True,
        "remote_access_performed": False,
        "model_launch_performed": False,
        "publication_performed": False,
        "claim": {
            "comparable_targets_passed": 12,
            "comparable_targets_total": 12,
            "all_declared_targets": 13,
            "claim_13_of_13": False,
            "explicit_refusal": "Refuse to claim 13/13: MRCR is not demonstrably comparable and its retry search produced no promotable candidate.",
        },
        "math_route": {
            **math_route,
            "score": "0.968",
            "verified": True,
        },
        "mrcr": {
            "decision": "no_candidate",
            "target_comparable": False,
            "target_value_not_proven_wrong": True,
            "release_action": "block rather than count MRCR as a pass or loss",
        },
        "target_outcomes": outcomes,
        "final_preserved_state": COORDINATOR_EVIDENCE["preserved_gpu_state"],
        "evidence": {
            "verified_math_route": absolute_evidence_pin(
                MATH_ROUTE_PATH, MATH_ROUTE_SHA256
            ),
            "coordinator_gpu_evidence": {
                "sha256": coordinator_sha,
                "canonical_payload": COORDINATOR_EVIDENCE,
            },
            "routed_gap_report": evidence_pin(GAP_PATH),
            "frozen_targets": evidence_pin(TARGETS_PATH),
            "mrcr_no_go": evidence_pin(MRCR_NO_GO_PATH),
            "mrcr_comparability_audit": evidence_pin(MRCR_COMPARABILITY_PATH),
        },
        "safety": {
            "fail_closed": True,
            "network_forbidden": True,
            "model_launch_forbidden": True,
            "live_gpu_probe_not_performed": True,
        },
    }


def validate_report(report: Mapping[str, Any]) -> None:
    if report.get("format") != FORMAT or report.get("release_status") != "blocked_fail_closed":
        raise ReportError("wrong report format or release status")
    for key in ("local_only",):
        if report.get(key) is not True:
            raise ReportError(f"{key} must be true")
    for key in ("remote_access_performed", "model_launch_performed", "publication_performed"):
        if report.get(key) is not False:
            raise ReportError(f"{key} must be false")

    claim = report.get("claim")
    if not isinstance(claim, Mapping) or claim.get("claim_13_of_13") is not False:
        raise ReportError("report must explicitly refuse a 13/13 claim")
    if (claim.get("comparable_targets_passed"), claim.get("comparable_targets_total")) != (12, 12):
        raise ReportError("report must state exactly 12/12 comparable outcomes")
    refusal = claim.get("explicit_refusal")
    if not isinstance(refusal, str) or "Refuse to claim 13/13" not in refusal:
        raise ReportError("report lacks explicit 13/13 refusal text")

    evidence = report.get("evidence")
    if not isinstance(evidence, Mapping):
        raise ReportError("report lacks evidence pins")
    coordinator = evidence.get("coordinator_gpu_evidence")
    if not isinstance(coordinator, Mapping):
        raise ReportError("report lacks coordinator GPU evidence")
    payload = coordinator.get("canonical_payload")
    if coordinator.get("sha256") != object_sha256(payload):
        raise ReportError("coordinator GPU evidence SHA256 mismatch")
    if payload != COORDINATOR_EVIDENCE:
        raise ReportError("coordinator GPU evidence content drift")

    math_pin = evidence.get("verified_math_route")
    if not isinstance(math_pin, Mapping):
        raise ReportError("report lacks verified MATH route pin")
    if math_pin.get("path") != str(MATH_ROUTE_PATH) or math_pin.get("sha256") != MATH_ROUTE_SHA256:
        raise ReportError("verified MATH route pin mismatch")
    route = verified_math_route()

    pins = {
        "routed_gap_report": GAP_PATH,
        "frozen_targets": TARGETS_PATH,
        "mrcr_no_go": MRCR_NO_GO_PATH,
        "mrcr_comparability_audit": MRCR_COMPARABILITY_PATH,
    }
    for label, path in pins.items():
        pin = evidence.get(label)
        if not isinstance(pin, Mapping) or pin.get("sha256") != file_sha256(path):
            raise ReportError(f"{label} SHA256 mismatch")
        if pin.get("path") != path.relative_to(ROOT).as_posix():
            raise ReportError(f"{label} path mismatch")

    outcomes = report.get("target_outcomes")
    if not isinstance(outcomes, list) or len(outcomes) != 13:
        raise ReportError("report must record all 13 target outcomes")
    ids = [row.get("eval_id") for row in outcomes if isinstance(row, Mapping)]
    if len(ids) != 13 or len(set(ids)) != 13:
        raise ReportError("target outcome identities must be complete and unique")
    comparable = [row for row in outcomes if isinstance(row, Mapping) and row.get("comparable") is True]
    if len(comparable) != 12 or any(row.get("status") != "pass" for row in comparable):
        raise ReportError("all and only 12 comparable targets must pass")
    mrcr = next((row for row in outcomes if row.get("eval_id") == "parity_mrcr200@off"), None)
    if not isinstance(mrcr, Mapping) or mrcr.get("status") != "blocked_not_comparable":
        raise ReportError("MRCR must remain blocked as not comparable")

    math = report.get("math_route")
    if (
        not isinstance(math, Mapping)
        or math.get("strict_score") != "484/500"
        or math.get("correct") != 484
        or math.get("score") != "0.968"
        or math.get("verified") is not True
        or any(math.get(key) != value for key, value in route.items())
    ):
        raise ReportError("verified MATH route was not preserved")
    state = report.get("final_preserved_state")
    if not isinstance(state, Mapping):
        raise ReportError("final preserved GPU state is missing")
    gpu0, gpu1 = state.get("gpu0"), state.get("gpu1")
    if not isinstance(gpu0, Mapping) or gpu0.get("state") != "idle":
        raise ReportError("GPU0 final idle state is not preserved")
    if not isinstance(gpu1, Mapping) or gpu1.get("protected_compute_pid") != 20268 or gpu1.get("pid_preserved") is not True:
        raise ReportError("GPU1 PID 20268 final state is not preserved")


def write_once(path: Path, report: Mapping[str, Any]) -> None:
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError as exc:
        if path.is_symlink() or path.read_text() != encoded:
            raise ReportError(f"refusing to clobber release report: {path}") from exc
        return
    with os.fdopen(fd, "w") as handle:
        handle.write(encoded)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=REPORT_PATH)
    parser.add_argument("--validate", type=Path)
    args = parser.parse_args()
    if args.validate is not None:
        validate_report(load_object(args.validate))
        return 0
    report = build_report()
    validate_report(report)
    write_once(args.output, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
