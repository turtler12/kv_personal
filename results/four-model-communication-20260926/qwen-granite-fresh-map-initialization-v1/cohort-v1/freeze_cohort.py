"""Prospective DEV64 freezer glue for the fresh-map initialization study.

The pure accepted finalizer is reused after a new audit, acceptance receipt, exact
current exposure replay, and independent code reviews are supplied.  This module
does not perform the audit and has no executable CLI until those prerequisites
exist.
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import time
from collections.abc import Callable
from typing import Any, Mapping

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RESULTS = STUDY.parent
BASE = RESULTS / "qwen-granite-cache-supervision-v1/cohort-v1"
BASE_FREEZER = BASE / "freeze_cohort.py"
SELECTOR = HERE / "select_frozen_cohort.py"
SELECTOR_TESTS = HERE / "test_select_frozen_cohort.py"
FREEZER = Path(__file__)
FREEZER_TESTS = HERE / "test_freeze_cohort.py"
PROPOSAL = STUDY / "PROPOSAL.md"
PROPOSAL_REVIEW = STUDY / "proposal-independent-review-v1.json"
CONTRACT = STUDY / "prospective-selection-contract-candidate-v1.json"
SEEDS = STUDY / "selection-seeds-candidate-v1.json"
AUDITOR = STUDY / "audit-v2/prepare_availability.py"
AUDITOR_TESTS = STUDY / "audit-v2/test_prepare_availability.py"
AUDITOR_REVIEW = STUDY / "audit-v2/audit-v2-code-review-v1.json"
AUDIT = STUDY / "audit-v2/availability-audit-v2.json"
AUDIT_ACCEPTANCE = STUDY / "audit-v2/availability-independent-acceptance-v1.json"
CONTRACT_REVIEW = STUDY / "selection-contract-independent-review-v1.json"
SELECTOR_REVIEW = HERE / "selector-code-review-v1.json"
FREEZER_REVIEW = HERE / "freezer-code-review-v1.json"
OUTPUT = HERE / "data-v1/cases-v1.json"
FAILURE = HERE / "data-v1/cohort-freeze-failure-v1.json"
CLAIM = HERE / "data-v1/cohort-freeze-v1.claim"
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
FIXED = {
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
    "contract": (
        CONTRACT,
        2908,
        "cd724c51ddf2aa848dda705723f092bf9af11be4a166364d7ab793e528e45a82",
    ),
    "seeds": (
        SEEDS,
        1399,
        "c4363280048b62181c260e72456a12ff49b3912e8b5065a7e136d8c09fca5572",
    ),
    "selector": (
        SELECTOR,
        6786,
        "7d608da0bae9429178b7d99b2740e18cec375f6430a247463f9b13df122b9edb",
    ),
    "selector_tests": (
        SELECTOR_TESTS,
        2444,
        "5d9c502eff79d66325d9c34e68d8e95296d81f238b41172ef5d0b1b2f0513910",
    ),
    "auditor": (
        AUDITOR,
        14985,
        "d53de23c9e9f7045ea62eb7d61c4862186509124a6c0a1d08337623c93b3e7f7",
    ),
    "auditor_tests": (
        AUDITOR_TESTS,
        7016,
        "cfa270dab8938d6fd0be6231f0c19226e0b0bb17a3932649c794ab479a50ddb8",
    ),
    "base_freezer": (
        BASE_FREEZER,
        32355,
        "9b5756973f67c66cddd3bad51266ea1b48dd3f6e773579b000e31a0eb5525212",
    ),
}


class FreezeError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def read_regular(path: Path) -> tuple[bytes, dict[str, Any], tuple[int, int, int, int]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise FreezeError(f"regular nonsymlink input required: {path}")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()
    raw = b"".join(chunks)
    if _identity(before) != _identity(after) or _identity(after) != _identity(current):
        raise FreezeError(f"input changed during read: {path}")
    return (
        raw,
        {
            "path": str(path.resolve()),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        _identity(after),
    )


def _compile(path: Path, raw: bytes, name: str) -> Any:
    spec = importlib.util.spec_from_loader(name, loader=None)
    if spec is None:
        raise FreezeError("cannot create reviewed module")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules[spec.name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def snapshot_fixed() -> tuple[
    dict[str, bytes], dict[str, dict[str, Any]], dict[str, tuple[int, int, int, int]]
]:
    raws: dict[str, bytes] = {}
    bindings: dict[str, dict[str, Any]] = {}
    identities: dict[str, tuple[int, int, int, int]] = {}
    for name, (path, size, digest) in FIXED.items():
        raw, binding, identity = read_regular(path)
        if binding["bytes"] != size or binding["sha256"] != digest:
            raise FreezeError("fixed freezer prerequisite changed: " + name)
        raws[name], bindings[name], identities[name] = raw, binding, identity
    return raws, bindings, identities


def validate_audit_acceptance(
    audit: Mapping[str, Any],
    acceptance: Mapping[str, Any],
    *,
    audit_binding: Mapping[str, Any],
) -> None:
    inventory = audit.get("inventory")
    rows = (
        inventory.get("eligible_candidates") if isinstance(inventory, Mapping) else None
    )
    closure = audit.get("exposure_closure")
    raw_feasibility = audit.get("feasibility")
    feasibility = raw_feasibility if isinstance(raw_feasibility, Mapping) else {}
    if (
        audit.get("schema")
        != "qwen-granite-fresh-map-initialization-availability-audit/v1"
        or not isinstance(rows, list)
        or len(rows) < 64
        or not isinstance(closure, Mapping)
        or closure.get("future_selector_requires_exact_current_closure") is not True
        or closure.get("outcome_fields_used") is not False
        or feasibility.get("globally_article_disjoint_assignment_exists") is not True
        or feasibility.get("required_cases") != 64
        or feasibility.get("required_per_bucket") != 32
        or feasibility.get("required_per_bucket_quartile") != 8
        or audit.get("selection_performed") is not False
        or any(audit.get(key) is not False for key in FLAGS)
        or acceptance.get("schema")
        != "qwen-granite-fresh-map-initialization-availability-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_SUFFICIENT_OUTCOME_BLIND_AVAILABILITY"
        or acceptance.get("approved") is not True
        or acceptance.get("audit") != audit_binding
        or acceptance.get("eligible_rows") != len(rows)
        or acceptance.get("counts") != audit.get("counts")
        or acceptance.get("feasibility") != feasibility
        or acceptance.get("exposed_article_count") != closure.get("article_count")
        or acceptance.get("exposed_case_count") != closure.get("case_count")
        or acceptance.get("exposure_inputs_sha256") != closure.get("inputs_sha256")
        or acceptance.get("selection_performed") is not False
        or any(acceptance.get(key) is not False for key in FLAGS)
    ):
        raise FreezeError("new availability audit acceptance changed")


def validate_current_exposure(
    audit: Mapping[str, Any],
    exposure: tuple[set[str], set[str], list[dict[str, Any]], list[dict[str, Any]]],
) -> None:
    articles, cases, inputs, _audit_only = exposure
    closure = audit["exposure_closure"]
    if (
        closure.get("article_count") != len(articles)
        or closure.get("case_count") != len(cases)
        or closure.get("inputs") != inputs
        or closure.get("inputs_sha256") != canonical(inputs)
    ):
        raise FreezeError("current exposure closure differs from accepted audit")


class _SelectorProxy:
    def __init__(self, selector: Any) -> None:
        self.selector = selector
        self.BUCKETS = selector.BUCKETS

    def select(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        selected = dict(self.selector.select(*args, **kwargs))
        selected.pop("prospective_contract", None)
        selected.pop("prospective_seeds", None)
        selected["schema"] = "qwen-granite-cache-supervision-selected-cohort/v1"
        selected.pop("payload_sha256", None)
        return selected


def finalize(validated: Mapping[str, Any]) -> dict[str, Any]:
    base = validated["base_freezer"]
    aliases = {
        "PROPOSAL.md": validated["bindings"]["proposal"],
        "proposal-independent-review-v1.json": validated["bindings"]["proposal_review"],
        "availability-audit-v1.json": validated["bindings"]["audit"],
        "availability-audit-independent-acceptance-v1.json": validated["bindings"][
            "audit_acceptance"
        ],
        "prospective-selection-contract-v1.json": validated["bindings"]["contract"],
        "selection-contract-independent-review-v1.json": validated["bindings"][
            "contract_review"
        ],
        "prepare_availability_count_contract_v2.py": validated["bindings"]["auditor"],
        "test_prepare_availability_count_contract_v2.py": validated["bindings"][
            "auditor_tests"
        ],
        "count-contract-code-review-v1.json": validated["bindings"]["auditor_review"],
        "kernel-select_frozen_cohort.py": validated["bindings"]["selector"],
        "kernel-selector-code-review-v1.json": validated["bindings"]["selector_review"],
        "select_frozen_cohort.py": validated["bindings"]["selector"],
        "selector-code-review-v1.json": validated["bindings"]["selector_review"],
        "freezer-code-review-v1.json": validated["bindings"]["freezer_review"],
    }
    base_validated = {
        "audit": validated["audit"],
        "exposure": validated["exposure"],
        "selector": _SelectorProxy(validated["selector"]),
        "bindings": aliases,
    }
    payload = base.finalize(base_validated)
    payload["schema"] = "qwen-granite-fresh-map-initialization-cases/v1"
    payload["prospective_selection_seeds"] = validated["bindings"]["seeds"]
    payload["cohort_freezer"] = validated["bindings"]["freezer"]
    payload["cohort_freezer_tests"] = validated["bindings"]["freezer_tests"]
    payload.pop("payload_sha256", None)
    payload["payload_sha256"] = canonical(payload)
    return payload


def _write_all(descriptor: int, raw: bytes) -> None:
    offset = 0
    while offset < len(raw):
        written = os.write(descriptor, raw[offset:])
        if written <= 0:
            raise OSError("short write")
        offset += written


def _rename_noreplace(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if os.uname().sysname == "Darwin":
        function, arguments = (
            getattr(libc, "renamex_np", None),
            (os.fsencode(source), os.fsencode(destination), 4),
        )
    else:
        function, arguments = (
            getattr(libc, "renameat2", None),
            (-100, os.fsencode(source), -100, os.fsencode(destination), 1),
        )
    if function is None or function(*arguments) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(destination))


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def rollback_owned_file(path: Path, owned: tuple[int, int, int, int]) -> None:
    """Remove only the published inode, preserving any raced replacement."""

    quarantine = path.with_name(f".{path.name}.rollback-{os.getpid()}-{time.time_ns()}")
    try:
        _rename_noreplace(path, quarantine)
    except FileNotFoundError:
        return
    moved = _identity(quarantine.lstat())
    if moved != owned:
        try:
            _rename_noreplace(quarantine, path)
        except OSError as restore_error:
            raise FreezeError(
                "raced replacement preserved in rollback quarantine"
            ) from restore_error
        raise FreezeError("refusing to remove raced replacement publication")
    quarantine.unlink()
    _fsync_directory(path.parent)


def publish_exclusive(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.tmp-"
    )
    temporary = Path(temporary_name)
    try:
        _write_all(descriptor, raw)
        os.fsync(descriptor)
        owned = _identity(os.fstat(descriptor))
        os.close(descriptor)
        descriptor = -1
        linked = False
        try:
            os.link(temporary, path)
            linked = True
            _fsync_directory(path.parent)
            published, _, identity = read_regular(path)
            if published != raw or identity != owned:
                raise FreezeError("published cohort bytes or identity changed")
        except BaseException:
            if linked:
                rollback_owned_file(path, owned)
            raise
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)


def acquire_claim(path: Path, *, output: Path, failure: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        json.dumps(
            {
                "schema": "qwen-granite-fresh-map-initialization-cohort-freeze-claim/v1",
                "pid": os.getpid(),
                "output": str(output.absolute()),
                "failure_output": str(failure.absolute()),
                "claim_acquired_before_selection": True,
                "tensor_values_read": False,
                "model_forward_performed": False,
                "gpu_used": False,
                "network_used": False,
                **FLAGS,
            },
            sort_keys=True,
        )
        + "\n"
    ).encode()
    try:
        descriptor = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o644,
        )
    except FileExistsError as error:
        raise FreezeError("one-shot cohort freeze claim already exists") from error
    try:
        _write_all(descriptor, raw)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def freeze_once(
    validated: Mapping[str, Any],
    *,
    exposure_after: Callable[
        [], tuple[set[str], set[str], list[dict[str, Any]], list[dict[str, Any]]]
    ],
    dependency_after: Callable[[], Mapping[str, Any]],
    output: Path,
    failure: Path,
    claim: Path,
) -> dict[str, Any]:
    """Finalize and publish only across a stable reviewed metadata closure."""
    acquire_claim(claim, output=output, failure=failure)
    try:
        if output.exists() or failure.exists():
            raise FreezeError("one-shot cohort freeze output already exists")
        if not callable(exposure_after) or not callable(dependency_after):
            raise FreezeError("fresh after-finalize closure callbacks required")
        if (
            validated.get("prerequisite_validation_schema")
            != "qwen-granite-fresh-map-initialization-cohort-prerequisites/v1"
        ):
            raise FreezeError("reviewed cohort prerequisites were not validated")
        validate_current_exposure(validated["audit"], validated["exposure"])
        payload = finalize(validated)
        observed_exposure = exposure_after()
        if observed_exposure != validated["exposure"]:
            raise FreezeError("current exposure closure changed during cohort freeze")
        observed_dependency = dependency_after()
        if observed_dependency != validated["dependency_before"]:
            raise FreezeError("runtime dependency closure changed during cohort freeze")
        for name, identity in validated["fixed_identities"].items():
            path = Path(str(validated["fixed_bindings"][name]["path"]))
            if _identity(path.lstat()) != identity:
                raise FreezeError(
                    "fixed prerequisite changed before publication: " + name
                )
        publish_exclusive(output, payload)
        return payload
    except BaseException as error:
        receipt = {
            "schema": "qwen-granite-fresh-map-initialization-cohort-freeze-failure/v1",
            "error_type": type(error).__name__,
            "error_message": str(error),
            "selection_published": output.exists(),
            "tensor_values_read": False,
            "model_forward_performed": False,
            "gpu_used": False,
            "network_used": False,
            **FLAGS,
        }
        if not output.exists() and not failure.exists():
            publish_exclusive(failure, receipt)
        raise


def load_pure_dependencies() -> tuple[Any, Any, dict[str, dict[str, Any]]]:
    raws, bindings, _ = snapshot_fixed()
    selector = _compile(SELECTOR, raws["selector"], "fresh_map_selector_for_freezer")
    base = _compile(
        BASE_FREEZER, raws["base_freezer"], "fresh_map_accepted_pure_finalizer"
    )
    return selector, base, bindings
