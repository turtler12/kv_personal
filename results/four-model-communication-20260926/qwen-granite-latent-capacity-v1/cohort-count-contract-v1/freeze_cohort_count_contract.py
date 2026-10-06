"""Exact-receipt count interpretation for the immutable cohort freezer."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import types
from typing import Any

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ORIGINAL = STUDY / "cohort-v1"
RECEIPT = (
    STUDY
    / "availability-identity-contract-v1/availability-audit-independent-acceptance-v1.json"
)
RECEIPT_SHA = "bd7f0a755207b5935f629e43cac38fe651c5e1d075dc37e76eff85d373b7261f"
FREEZER_SHA = "ac61f3cdcf3ee1a40ee61b18fb65305faf8c8854d1210aa7f0035d0762317978"
ORIGINAL_REVIEW_SHA = "710f26ac71f0084a3b1b92383bcbedd6e4abdff14ce08f36621c874000cef021"
FAILURE_EVIDENCE_SHA = (
    "998207e08858b8e2083945c66bde66dfe085126c11c0a21bcbeda7067e79971d"
)
OUTPUT = HERE / "data-v1/cases-v1.json"
FAILURE = HERE / "data-v1/cohort-freeze-failure-v1.json"
CLAIM = HERE / "data-v1/cohort-freeze-v1.claim"
FLAGS = dict.fromkeys(
    (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    ),
    False,
)
SCHEMA = "qwen-granite-latent-capacity-availability-audit-independent-acceptance/v1"


def snapshot(path: Path) -> tuple[bytes, dict[str, Any]]:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular metadata file required")
        with os.fdopen(os.dup(fd), "rb") as stream:
            raw = stream.read()
        after, current = os.fstat(fd), path.lstat()
        identities = {
            (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
            for s in (before, after, current)
        }
        if len(identities) != 1 or len(raw) != before.st_size:
            raise ValueError("metadata changed during snapshot")
    finally:
        os.close(fd)
    return raw, {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def load_freezer() -> Any:
    path = ORIGINAL / "freeze_cohort.py"
    raw, binding = snapshot(path)
    if binding["sha256"] != FREEZER_SHA:
        raise ValueError("original freezer changed")
    module = types.ModuleType("latent_capacity_count_contract_original_freezer")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def parse_exact_count_receipt(path: Path, raw: bytes, fallback: Any) -> Any:
    if path != RECEIPT:
        return fallback(path, raw)
    if hashlib.sha256(raw).hexdigest() != RECEIPT_SHA:
        raise ValueError("accepted availability receipt changed")
    value = json.loads(raw)
    if (
        value.get("schema") != SCHEMA
        or value.get("verdict") != "ACCEPT_FROZEN_LATENT_CAPACITY_ELIGIBILITY_INVENTORY"
        or value.get("approved") is not True
        or type(value.get("unique_underlying_case_ids")) is not int
        or value["unique_underlying_case_ids"] != 2020
        or type(value.get("unique_articles")) is not int
        or value["unique_articles"] != value["unique_underlying_case_ids"]
    ):
        raise ValueError("accepted availability count contract changed")
    remaining = dict(value)
    del remaining["unique_underlying_case_ids"]
    return fallback(path, (json.dumps(remaining, sort_keys=True) + "\n").encode())


def repair_bindings() -> dict[str, dict[str, Any]]:
    paths = {
        "producer": HERE / "freeze_cohort_count_contract.py",
        "tests": HERE / "test_freeze_cohort_count_contract.py",
        "amendment": HERE / "COUNT-CONTRACT-AMENDMENT.md",
        "amendment_review": HERE / "amendment-independent-review-v1.json",
        "original_freezer": ORIGINAL / "freeze_cohort.py",
        "original_review": ORIGINAL / "freezer-code-review-v1.json",
        "original_failure_evidence": ORIGINAL / "execution-failure-v1/evidence.json",
        "accepted_receipt": RECEIPT,
    }
    return {name: snapshot(path)[1] for name, path in paths.items()}


def validate_repair(freezer: Any) -> dict[str, Any]:
    bindings = repair_bindings()
    for name, digest in (
        ("original_freezer", FREEZER_SHA),
        ("original_review", ORIGINAL_REVIEW_SHA),
        ("original_failure_evidence", FAILURE_EVIDENCE_SHA),
        ("accepted_receipt", RECEIPT_SHA),
    ):
        if bindings[name]["sha256"] != digest:
            raise ValueError("fixed repair lineage changed: " + name)
    amendment_review = json.loads(
        snapshot(HERE / "amendment-independent-review-v1.json")[0]
    )
    if (
        amendment_review.get("approved") is not True
        or amendment_review.get("verdict")
        != "APPROVE_EXACT_RECEIPT_COUNT_CONTRACT_REPAIR"
        or amendment_review.get("amendment") != bindings["amendment"]
        or any(amendment_review.get(k) is not False for k in FLAGS)
    ):
        raise ValueError("count-contract amendment approval changed")
    raw, review_binding = snapshot(HERE / "code-review-v1.json")
    review = json.loads(raw)
    if (
        review.get("approved") is not True
        or review.get("verdict") != "APPROVE_ONE_COUNT_CONTRACT_COHORT_FREEZE"
        or review.get("files") != bindings
        or any(review.get(k) is not False for k in FLAGS)
    ):
        raise ValueError("count-contract code approval changed")
    evidence = json.loads(snapshot(ORIGINAL / "execution-failure-v1/evidence.json")[0])
    if (
        evidence.get("exit_code") != 1
        or evidence.get("selection_published") is not False
    ):
        raise ValueError("original failure state changed")
    for binding in evidence["files"].values():
        if snapshot(Path(binding["path"]))[1] != binding:
            raise ValueError("original failure evidence changed")
    if (ORIGINAL / "data-v1/cases-v1.json").exists():
        raise ValueError("original selection unexpectedly exists")
    return {"bindings": bindings, "code_review": review_binding}


def acquire_claim(freezer: Any, path: Path, output: Path, failure: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    value = {
        "schema": "qwen-granite-latent-capacity-count-contract-freeze-claim/v1",
        "pid": os.getpid(),
        "argv": list(sys.argv),
        "producer": snapshot(Path(__file__).resolve())[1],
        "output": str(output),
        "failure_output": str(failure),
        "claim_acquired_before_phase_checks": True,
        **FLAGS,
    }
    fd = os.open(
        path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644
    )
    try:
        freezer._write_all(
            fd, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
        )
        os.fsync(fd)
    finally:
        os.close(fd)
    directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def run(
    *, output: Path = OUTPUT, failure: Path = FAILURE, claim: Path = CLAIM
) -> dict[str, Any]:
    freezer = load_freezer()
    acquire_claim(freezer, claim, output, failure)
    try:
        if output.exists() or failure.exists():
            raise ValueError("count-contract output already exists")
        repair = validate_repair(freezer)
        auditor = freezer._compile(
            snapshot(freezer.AUDITOR),
            freezer.AUDITOR,
            "latent_capacity_exact_receipt_auditor",
            freezer.FIXED_SHA256["prepare_availability_identity_contract.py"],
        )
        fallback = auditor.identities_from_raw
        auditor.identities_from_raw = lambda path, raw: parse_exact_count_receipt(
            path, raw, fallback
        )
        before = auditor.exposure_inventory()
        validated = freezer.validate_prerequisites(current_exposure=before)
        payload = freezer.finalize(validated)
        if auditor.exposure_inventory() != before:
            raise ValueError(
                "current exposure closure changed during repaired cohort freeze"
            )
        if (
            repair_bindings() != repair["bindings"]
            or snapshot(HERE / "code-review-v1.json")[1] != repair["code_review"]
        ):
            raise ValueError("repair lineage changed during cohort freeze")
        payload["count_contract_repair"] = repair
        del payload["payload_sha256"]
        payload["payload_sha256"] = freezer.canonical(payload)
        freezer._publish(output, payload)
        return payload
    except BaseException as error:
        if not output.exists() and not failure.exists():
            freezer._publish(
                failure,
                {
                    "schema": "qwen-granite-latent-capacity-count-contract-freeze-failure/v1",
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "selection_published": False,
                    "tensor_values_read": False,
                    "model_forward_performed": False,
                    "gpu_used": False,
                    "network_used": False,
                    **FLAGS,
                },
            )
        raise


if __name__ == "__main__":
    run()
