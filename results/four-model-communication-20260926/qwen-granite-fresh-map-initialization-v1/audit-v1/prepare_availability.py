"""Prospective wrapper over the accepted direct-map CPU availability audit.

The wrapper changes only the study/output bindings.  The accepted exposure parser,
neutral 3,513-row inventory, dependency snapshot, refilter, and feasibility logic
are executed from exact pinned source bytes after an independent review receipt is
installed.  Importing this module performs no audit or selection.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
from typing import Any, Iterable, Mapping

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RESULTS = STUDY.parent
OLD = RESULTS / "qwen-granite-direct-map-quality-v1/audit-contract-v2"
OLD_DRIVER = OLD / "prepare_availability.py"
SELF = Path(__file__)
TEST = HERE / "test_prepare_availability.py"
CODE_REVIEW = HERE / "audit-code-review-v1.json"
PROPOSAL = STUDY / "PROPOSAL.md"
PROPOSAL_REVIEW = STUDY / "proposal-independent-review-v1.json"
CONTRACT = STUDY / "prospective-selection-contract-candidate-v1.json"
SEEDS = STUDY / "selection-seeds-candidate-v1.json"
OUTPUT = HERE / "availability-audit-v1.json"
FAILURE = HERE / "availability-audit-failure-v1.json"
CLAIM = HERE / "availability-audit-v1.claim"
SCHEMA = "qwen-granite-fresh-map-initialization-availability-audit/v1"
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}
PINNED = {
    "old_driver": (
        OLD_DRIVER,
        23227,
        "3330f743401c77573b756df5650f425487cf2fc4701bcb9f142810c29c5d0083",
    ),
    "old_tests": (
        OLD / "test_prepare_availability.py",
        10997,
        "3590aee3f4f257bf07e1bdcc9364cc7cef4e496e89747bd05b176184f86a8735",
    ),
    "old_review": (
        OLD / "code-review-v1.json",
        1847,
        "fc59a01bb5c72212e592e9b09aedc415b9228e955e1335d3ad7107358ab338fb",
    ),
    "proposal": (
        PROPOSAL,
        16767,
        "5890b84c99221e567396f51ac9f245aecf51a075f6391cce77e914c041102759",
    ),
    "proposal_review": (
        PROPOSAL_REVIEW,
        1251,
        "80ae41985e98ed4b5fcdafc55354ddabf5fbefc153029c568a66f750936ec01e",
    ),
    "selection_contract_candidate": (
        CONTRACT,
        2908,
        "cd724c51ddf2aa848dda705723f092bf9af11be4a166364d7ab793e528e45a82",
    ),
    "selection_seeds_candidate": (
        SEEDS,
        1399,
        "c4363280048b62181c260e72456a12ff49b3912e8b5065a7e136d8c09fca5572",
    ),
}


class AuditError(RuntimeError):
    pass


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def read_regular(path: Path) -> tuple[bytes, dict[str, Any], tuple[int, int, int, int]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise AuditError(f"regular nonsymlink input required: {path}")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()
    raw = b"".join(chunks)
    if (
        _identity(before) != _identity(after)
        or _identity(after) != _identity(current)
        or len(raw) != after.st_size
    ):
        raise AuditError(f"input changed during read: {path}")
    return (
        raw,
        {
            "path": str(path.resolve()),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        _identity(after),
    )


def snapshot_pins() -> tuple[
    dict[str, bytes], dict[str, dict[str, Any]], dict[str, tuple[int, int, int, int]]
]:
    raws: dict[str, bytes] = {}
    bindings: dict[str, dict[str, Any]] = {}
    identities: dict[str, tuple[int, int, int, int]] = {}
    for name, (path, size, digest) in PINNED.items():
        raw, binding, identity = read_regular(path)
        if binding["bytes"] != size or binding["sha256"] != digest:
            raise AuditError("pinned prerequisite changed: " + name)
        raws[name], bindings[name], identities[name] = raw, binding, identity
    return raws, bindings, identities


def snapshot_reviewed_code() -> tuple[
    dict[str, dict[str, Any]], dict[str, tuple[int, int, int, int]]
]:
    raws: dict[str, bytes] = {}
    bindings: dict[str, dict[str, Any]] = {}
    identities: dict[str, tuple[int, int, int, int]] = {}
    for name, path in (("wrapper", SELF), ("tests", TEST), ("review", CODE_REVIEW)):
        raw, binding, identity = read_regular(path)
        raws[name], bindings[name], identities[name] = raw, binding, identity
    try:
        review = json.loads(raws["review"])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuditError("independent audit code review is invalid JSON") from error
    if (
        review.get("schema")
        != "qwen-granite-fresh-map-initialization-audit-code-review/v1"
        or review.get("verdict") != "APPROVE_ONE_CPU_OUTCOME_BLIND_AVAILABILITY_AUDIT"
        or review.get("approved") is not True
        or review.get("files")
        != {SELF.name: bindings["wrapper"], TEST.name: bindings["tests"]}
        or any(review.get(key) is not False for key in FLAGS)
    ):
        raise AuditError("independent audit code review contract changed")
    return bindings, identities


def _revalidate(
    bindings: Mapping[str, Mapping[str, Any]],
    identities: Mapping[str, tuple[int, int, int, int]],
) -> None:
    for name, binding in bindings.items():
        if _identity(Path(str(binding["path"])).lstat()) != identities[name]:
            raise AuditError("bound prerequisite changed before publication: " + name)


def _load_old(raw: bytes) -> Any:
    spec = importlib.util.spec_from_loader(
        "fresh_map_pinned_direct_map_auditor", loader=None
    )
    if spec is None:
        raise AuditError("cannot create pinned auditor module")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(OLD_DRIVER)
    sys.modules[spec.name] = module
    exec(compile(raw, str(OLD_DRIVER), "exec"), module.__dict__)
    return module


def patch_old(
    module: Any,
    pinned_bindings: Mapping[str, Mapping[str, Any]],
    pinned_identities: Mapping[str, tuple[int, int, int, int]],
    code_bindings: Mapping[str, Mapping[str, Any]],
    code_identities: Mapping[str, tuple[int, int, int, int]],
) -> None:
    old_patch = module.patch_original

    def patch_original(*args: Any, **kwargs: Any) -> None:
        old_patch(*args, **kwargs)
        original = args[0]
        old_build = original.build_payload
        old_revalidate = original._revalidate_identities

        def build_payload(*build_args: Any, **build_kwargs: Any) -> dict[str, Any]:
            payload = old_build(*build_args, **build_kwargs)
            payload["schema"] = SCHEMA
            payload["state"] = "DEV_ELIGIBILITY_FROZEN_SELECTION_NOT_PERFORMED"
            payload["input_bindings"]["fresh_map_initialization_study"] = {
                "proposal": dict(pinned_bindings["proposal"]),
                "proposal_review": dict(pinned_bindings["proposal_review"]),
                "selection_contract_candidate": dict(
                    pinned_bindings["selection_contract_candidate"]
                ),
                "selection_seeds_candidate": dict(
                    pinned_bindings["selection_seeds_candidate"]
                ),
                "audit_wrapper_code": dict(code_bindings),
                "accepted_audit_kernel": {
                    name: dict(pinned_bindings[name])
                    for name in ("old_driver", "old_tests", "old_review")
                },
                "exposure_parser_changed": False,
                "exposure_exemptions_added": False,
            }
            payload.pop("payload_sha256", None)
            payload["payload_sha256"] = original.canonical(payload)
            return payload

        def revalidate(
            bindings: Mapping[str, Mapping[str, Any]],
            identities: Mapping[str, tuple[int, int, int, int]],
        ) -> None:
            old_revalidate(bindings, identities)
            _revalidate(pinned_bindings, pinned_identities)
            _revalidate(code_bindings, code_identities)

        original.build_payload = build_payload
        original._revalidate_identities = revalidate

    module.patch_original = patch_original


def prepare_module() -> Any:
    raws, bindings, identities = snapshot_pins()
    code_bindings, code_identities = snapshot_reviewed_code()
    module = _load_old(raws["old_driver"])
    patch_old(module, bindings, identities, code_bindings, code_identities)
    _revalidate(bindings, identities)
    _revalidate(code_bindings, code_identities)
    return module


def run(
    *, output: Path = OUTPUT, failure: Path = FAILURE, claim: Path = CLAIM
) -> dict[str, Any]:
    return prepare_module().run(output=output, failure=failure, claim=claim)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--failure-output", type=Path, required=True)
    parser.add_argument("--claim", type=Path, required=True)
    args = parser.parse_args(list(argv) if argv is not None else None)
    run(output=args.output, failure=args.failure_output, claim=args.claim)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
