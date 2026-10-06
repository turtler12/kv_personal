"""One-shot freezer around the accepted selector and pure cohort finalizer."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
from typing import Any, Iterable, Mapping

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RESULTS = STUDY.parent
AUDIT_DIR = STUDY / "audit-contract-v2"
BASE = RESULTS / "qwen-granite-cache-supervision-v1/cohort-v1"

PROPOSAL = STUDY / "PROPOSAL.md"
PROPOSAL_REVIEW = STUDY / "proposal-independent-review-v1.json"
AUDITOR = AUDIT_DIR / "prepare_availability.py"
AUDITOR_TESTS = AUDIT_DIR / "test_prepare_availability.py"
AUDITOR_REVIEW = AUDIT_DIR / "code-review-v1.json"
AUDIT = AUDIT_DIR / "availability-audit-v2.json"
AUDIT_ACCEPTANCE = AUDIT_DIR / "availability-independent-acceptance-v1.json"
CONTRACT = STUDY / "prospective-selection-contract-v1.json"
CONTRACT_REVIEW = STUDY / "selection-contract-independent-review-v1.json"
SEED_DECISION = STUDY / "selection-seeds-v1.json"
BASE_SELECTOR = BASE / "select_frozen_cohort.py"
BASE_SELECTOR_TESTS = BASE / "test_select_frozen_cohort.py"
BASE_SELECTOR_REVIEW = BASE / "selector-code-review-v1.json"
BASE_FREEZER = BASE / "freeze_cohort.py"
BASE_FREEZER_TESTS = BASE / "test_freeze_cohort.py"
BASE_FREEZER_REVIEW = BASE / "freezer-code-review-v1.json"
SELECTOR = HERE / "select_frozen_cohort.py"
SELECTOR_TESTS = HERE / "test_select_frozen_cohort.py"
SELECTOR_REVIEW = HERE / "selector-code-review-v1.json"
FREEZER = HERE / "freeze_cohort.py"
FREEZER_TESTS = HERE / "test_freeze_cohort.py"
FREEZER_REVIEW = HERE / "freezer-code-review-v1.json"
OUTPUT = HERE / "data-v1/cases-v1.json"
FAILURE = HERE / "data-v1/cohort-freeze-failure-v1.json"
CLAIM_NAME = "cohort-freeze-v1.claim"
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
FIXED_SHA256 = {
    "PROPOSAL.md": "4da9de447b331cc6326f4a5bc9d9ae9434b41fdc735f781ba018f7f4776b4797",
    "proposal-independent-review-v1.json": "9e258a0f7855bdb81d3f04dd5cc1d9a399ec5104237291d6c9f42310ced60a06",
    "prepare_availability.py": "3330f743401c77573b756df5650f425487cf2fc4701bcb9f142810c29c5d0083",
    "test_prepare_availability.py": "3590aee3f4f257bf07e1bdcc9364cc7cef4e496e89747bd05b176184f86a8735",
    "audit-code-review-v1.json": "fc59a01bb5c72212e592e9b09aedc415b9228e955e1335d3ad7107358ab338fb",
    "availability-audit-v2.json": "4cf78975e49ce80c9547a9682f00b979d8e37eff27bb9d7c79bb17310144a582",
    "availability-independent-acceptance-v1.json": "6c1953db489acde58bea9205c25fc12c74e7900daa1f4d8b21bdb4211f8d7e56",
    "prospective-selection-contract-v1.json": "cf2a938ae612cfc494ad50b1f31cb9b03c470a2d87f03d763928dfcd33932458",
    "selection-contract-independent-review-v1.json": "c802715df48b3b9cd510ee9e824030b75c366d6982520d1218e832c66cc6abf1",
    "selection-seeds-v1.json": "7a947d7be5cb7d40d9863fc87addda18b9998d38217ddaea6ca2ae0720c28467",
    "base-select_frozen_cohort.py": "7b3baf21e4568dc6f33667352257d34f17e3994fd73b06f671a78c9c20af716c",
    "base-test_select_frozen_cohort.py": "92f01a4b590b6ab72f71c9ab421a43209f31add976e785b3c5b88dee994503cf",
    "base-selector-code-review-v1.json": "6d7cdb19281d635535feb7da340a39193323d703bc8e14ceeb39158b2fe297af",
    "base-freeze_cohort.py": "9b5756973f67c66cddd3bad51266ea1b48dd3f6e773579b000e31a0eb5525212",
    "base-test_freeze_cohort.py": "70fbc248b1c6a71edebdbb658faac966daf5352038afd455775d12ba654161d1",
    "base-freezer-code-review-v1.json": "a173bd2b39a9055a59fa934304402e25737ea8db1a43e68ae6d980b7a9a5504d",
}
REVIEWED_FILES = set(FIXED_SHA256) | {
    "select_frozen_cohort.py",
    "test_select_frozen_cohort.py",
    "selector-code-review-v1.json",
    "freeze_cohort.py",
    "test_freeze_cohort.py",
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
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise FreezeError(f"regular nonsymlink input required: {path}") from error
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
    if (
        _identity(before) != _identity(after)
        or _identity(after) != _identity(current)
        or len(raw) != after.st_size
    ):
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


class Snapshots:
    def __init__(self) -> None:
        self.values: dict[str, tuple[bytes, dict[str, Any]]] = {}
        self.identities: dict[str, tuple[int, int, int, int]] = {}

    def get(self, path: Path) -> tuple[bytes, dict[str, Any]]:
        lexical = os.path.abspath(os.fspath(path))
        if lexical not in self.values:
            raw, binding, identity = read_regular(Path(lexical))
            self.values[lexical] = raw, binding
            self.identities[lexical] = identity
        return self.values[lexical]

    def revalidate(self) -> None:
        for lexical, expected in self.identities.items():
            current = Path(lexical).lstat()
            if not stat.S_ISREG(current.st_mode) or _identity(current) != expected:
                raise FreezeError("snapshotted input changed: " + lexical)


def configured_paths(overrides: Mapping[str, Path] | None = None) -> dict[str, Path]:
    paths = {
        "PROPOSAL.md": PROPOSAL,
        "proposal-independent-review-v1.json": PROPOSAL_REVIEW,
        "prepare_availability.py": AUDITOR,
        "test_prepare_availability.py": AUDITOR_TESTS,
        "audit-code-review-v1.json": AUDITOR_REVIEW,
        "availability-audit-v2.json": AUDIT,
        "availability-independent-acceptance-v1.json": AUDIT_ACCEPTANCE,
        "prospective-selection-contract-v1.json": CONTRACT,
        "selection-contract-independent-review-v1.json": CONTRACT_REVIEW,
        "selection-seeds-v1.json": SEED_DECISION,
        "base-select_frozen_cohort.py": BASE_SELECTOR,
        "base-test_select_frozen_cohort.py": BASE_SELECTOR_TESTS,
        "base-selector-code-review-v1.json": BASE_SELECTOR_REVIEW,
        "base-freeze_cohort.py": BASE_FREEZER,
        "base-test_freeze_cohort.py": BASE_FREEZER_TESTS,
        "base-freezer-code-review-v1.json": BASE_FREEZER_REVIEW,
        "select_frozen_cohort.py": SELECTOR,
        "test_select_frozen_cohort.py": SELECTOR_TESTS,
        "selector-code-review-v1.json": SELECTOR_REVIEW,
        "freeze_cohort.py": FREEZER,
        "test_freeze_cohort.py": FREEZER_TESTS,
        "freezer-code-review-v1.json": FREEZER_REVIEW,
    }
    if overrides:
        paths.update(overrides)
    return paths


def review_bindings(
    paths: Mapping[str, Path] | None = None,
) -> dict[str, dict[str, Any]]:
    configured = configured_paths(paths)
    snapshots = Snapshots()
    return {name: snapshots.get(configured[name])[1] for name in sorted(REVIEWED_FILES)}


def _compile(snapshot: tuple[bytes, dict[str, Any]], path: Path, name: str) -> Any:
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(snapshot[0], str(path), "exec"), module.__dict__)
    return module


def _json(snapshot: tuple[bytes, dict[str, Any]], name: str) -> dict[str, Any]:
    try:
        value = json.loads(snapshot[0])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FreezeError("invalid JSON prerequisite: " + name) from error
    if not isinstance(value, dict):
        raise FreezeError("JSON object prerequisite required: " + name)
    return value


def _false(value: Mapping[str, Any]) -> bool:
    return all(value.get(key) is False for key in FLAGS)


def _validate_review(
    review: Mapping[str, Any],
    *,
    schema: str,
    verdict: str,
    files: set[str],
    bindings: Mapping[str, Mapping[str, Any]],
) -> None:
    if (
        set(review) != {"schema", "verdict", "approved", "reviewed_by", "files", *FLAGS}
        or review.get("schema") != schema
        or review.get("verdict") != verdict
        or review.get("approved") is not True
        or not isinstance(review.get("reviewed_by"), str)
        or not review["reviewed_by"]
        or set(review.get("files", {})) != files
        or any(review["files"].get(name) != bindings[name] for name in files)
        or not _false(review)
    ):
        raise FreezeError("cohort code review changed")


def _validate_contracts(
    values: Mapping[str, Mapping[str, Any]], bindings: Mapping[str, Mapping[str, Any]]
) -> None:
    proposal_review = values["proposal-independent-review-v1.json"]
    contract = values["prospective-selection-contract-v1.json"]
    contract_review = values["selection-contract-independent-review-v1.json"]
    seed = values["selection-seeds-v1.json"]
    acceptance = values["availability-independent-acceptance-v1.json"]
    audit = values["availability-audit-v2.json"]
    if (
        proposal_review.get("schema_version") != 1
        or proposal_review.get("verdict") != "APPROVE_PROSPECTIVE_CPU_PREFLIGHT"
        or proposal_review.get("proposal") != bindings["PROPOSAL.md"]
        or proposal_review.get("gpu_authorized_by_this_receipt") is not False
        or not _false(proposal_review)
        or contract.get("schema")
        != "qwen-granite-direct-map-quality-prospective-selection-contract/v1"
        or contract.get("selection_seed") != 2026100308
        or contract.get("runtime_seed") != 2026100222
        or contract.get("phase_order", {}).get("actual_selection_allowed") is not False
        or not _false(contract)
        or contract_review.get("schema")
        != "qwen-granite-direct-map-quality-selection-contract-independent-review/v1"
        or contract_review.get("verdict")
        != "APPROVE_REUSED_OUTCOME_BLIND_DEV64_SELECTION_CONTRACT"
        or contract_review.get("approved") is not True
        or contract_review.get("contract")
        != bindings["prospective-selection-contract-v1.json"]
        or contract_review.get("seed_decision") != bindings["selection-seeds-v1.json"]
        or not _false(contract_review)
        or seed.get("availability_result_read") is not False
        or seed.get("selection_performed") is not False
        or seed.get("selection_seed") != 2026100308
        or seed.get("runtime_seed") != 2026100222
        or not _false(seed)
        or audit.get("schema")
        != "qwen-granite-direct-map-quality-availability-audit/v1"
        or audit.get("selection_performed") is not False
        or audit.get("data_selected") is not False
        or audit.get("feasibility", {}).get(
            "globally_article_disjoint_assignment_exists"
        )
        is not True
        or len(audit.get("inventory", {}).get("eligible_candidates", [])) != 3396
        or not _false(audit)
        or acceptance.get("schema")
        != "qwen-granite-direct-map-quality-availability-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_SUFFICIENT_OUTCOME_BLIND_AVAILABILITY"
        or acceptance.get("approved") is not True
        or acceptance.get("audit") != bindings["availability-audit-v2.json"]
        or acceptance.get("eligible_rows") != 3396
        or acceptance.get("global_case_article_disjoint_64_feasible") is not True
        or acceptance.get("selection_performed") is not False
        or not _false(acceptance)
    ):
        raise FreezeError("proposal, audit, or selection contract changed")


def _configure_auditor(
    audit_module: Any,
    audit_binding: Mapping[str, Any],
    acceptance_binding: Mapping[str, Any],
) -> tuple[Any, Any, bytes, dict[str, Any]]:
    original_raws, _, _ = audit_module._snapshot_exact(audit_module.ORIGINAL_LINEAGE)
    h_raws, _, _ = audit_module._snapshot_exact(audit_module.H_LINEAGE)
    original = audit_module._load_original(original_raws["driver"])
    raws, bindings, _ = original.snapshot_inputs()
    identity_auditor, validator, compatibility, legacy_count, _grouped, accepted = (
        original._validate_lineage(raws, bindings)
    )
    original._configure_exposure_parser(
        identity_auditor,
        compatibility,
        legacy_count,
        Path(str(bindings["accepted_inventory"]["path"])),
        str(bindings["accepted_inventory"]["sha256"]),
    )
    fallback = identity_auditor.identities_from_raw

    def layer_fallback(path: Path, raw: bytes):
        return audit_module.parse_layer_source_document(path, raw, fallback)

    def repaired(path: Path, raw: bytes):
        return audit_module.parse_primary_capacity_audit(
            path, raw, layer_fallback, expected_raw=h_raws["primary_capacity_audit"]
        )

    exact = {
        str(Path(str(audit_binding["path"])).resolve()): dict(audit_binding),
        str(Path(str(acceptance_binding["path"])).resolve()): dict(acceptance_binding),
    }

    def identities(path: Path, raw: bytes):
        expected = exact.get(str(path.resolve()))
        if expected is not None:
            if (
                len(raw) != expected["bytes"]
                or hashlib.sha256(raw).hexdigest() != expected["sha256"]
            ):
                raise FreezeError("exact accepted audit-only input changed")
            return set(), set(), True
        return repaired(path, raw)

    identity_auditor.identities_from_raw = identities
    dependency = validator.snapshot_runtime_dependencies(
        raws["runtime_dependency_manifest"]
    )
    if (
        dependency
        != accepted["dependency_receipt"]["current_runtime_dependency_closure"]
    ):
        raise FreezeError("runtime dependency closure changed")
    return identity_auditor, validator, raws["runtime_dependency_manifest"], dependency


def _validate_exposure(
    audit: Mapping[str, Any],
    bindings: Mapping[str, Mapping[str, Any]],
    exposure: tuple[Any, ...],
) -> None:
    articles, cases, inputs, audit_only = exposure
    closure = audit.get("exposure_closure")
    exact = {
        (bindings[name]["path"], bindings[name]["bytes"], bindings[name]["sha256"])
        for name in (
            "availability-audit-v2.json",
            "availability-independent-acceptance-v1.json",
        )
    }
    observed = {
        (row.get("path"), row.get("bytes"), row.get("sha256"))
        for row in audit_only
        if row.get("parse_status") == "audit_only_not_exposure"
    }
    if (
        not isinstance(closure, Mapping)
        or closure.get("article_count") != len(articles)
        or closure.get("case_count") != len(cases)
        or closure.get("inputs") != inputs
        or closure.get("inputs_sha256") != canonical(inputs)
        or closure.get("future_selector_requires_exact_current_closure") is not True
        or closure.get("outcome_fields_used") is not False
        or not exact <= observed
    ):
        raise FreezeError("current exposure closure differs from accepted audit")


class _SelectorProxy:
    def __init__(self, selector: Any) -> None:
        self.selector = selector
        self.BUCKETS = selector.BUCKETS

    def select(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        selected = self.selector.select(*args, **kwargs)
        adapted = dict(selected)
        adapted["schema"] = "qwen-granite-cache-supervision-selected-cohort/v1"
        return adapted


def validate_prerequisites(
    *,
    paths: Mapping[str, Path] | None = None,
    current_exposure: tuple[Any, ...] | None = None,
) -> dict[str, Any]:
    configured = configured_paths(paths)
    snapshots = Snapshots()
    captured = {name: snapshots.get(path) for name, path in configured.items()}
    bindings = {name: value[1] for name, value in captured.items()}
    for name, digest in FIXED_SHA256.items():
        if bindings[name]["sha256"] != digest:
            raise FreezeError("fixed prerequisite changed: " + name)
    values = {
        name: _json(captured[name], name)
        for name in configured
        if name.endswith(".json")
    }
    _validate_contracts(values, bindings)
    _validate_review(
        values["selector-code-review-v1.json"],
        schema="qwen-granite-direct-map-quality-selector-code-review/v1",
        verdict="APPROVE_REUSED_OUTCOME_BLIND_DEV64_SELECTOR_WRAPPER",
        files={"select_frozen_cohort.py", "test_select_frozen_cohort.py"},
        bindings=bindings,
    )
    _validate_review(
        values["freezer-code-review-v1.json"],
        schema="qwen-granite-direct-map-quality-cohort-freezer-code-review/v1",
        verdict="APPROVE_ONE_SHOT_DIRECT_MAP_DEV64_COHORT_FREEZER",
        files=REVIEWED_FILES,
        bindings=bindings,
    )
    audit_module = _compile(
        captured["prepare_availability.py"],
        configured["prepare_availability.py"],
        "direct_map_auditor_for_freezer",
    )
    selector = _compile(
        captured["select_frozen_cohort.py"],
        configured["select_frozen_cohort.py"],
        "direct_map_selector_for_freezer",
    )
    base_freezer = _compile(
        captured["base-freeze_cohort.py"],
        configured["base-freeze_cohort.py"],
        "accepted_cache_supervision_freezer",
    )
    audit = values["availability-audit-v2.json"]
    selector.validate_inventory(audit["inventory"])
    auditor, dependency_validator, dependency_raw, dependency = _configure_auditor(
        audit_module,
        bindings["availability-audit-v2.json"],
        bindings["availability-independent-acceptance-v1.json"],
    )
    if (
        audit.get("dependency_receipt", {}).get("current_runtime_dependency_closure")
        != dependency
    ):
        raise FreezeError("accepted runtime dependency closure changed")
    exposure = (
        current_exposure
        if current_exposure is not None
        else auditor.exposure_inventory(results_root=RESULTS)
    )
    _validate_exposure(audit, bindings, exposure)
    return {
        "audit": audit,
        "acceptance": values["availability-independent-acceptance-v1.json"],
        "auditor": auditor,
        "dependency_validator": dependency_validator,
        "dependency_raw": dependency_raw,
        "dependency": dependency,
        "selector": _SelectorProxy(selector),
        "base_freezer": base_freezer,
        "bindings": bindings,
        "snapshots": snapshots,
        "exposure": exposure,
    }


def finalize(validated: Mapping[str, Any]) -> dict[str, Any]:
    base_bindings = {
        "PROPOSAL.md": validated["bindings"]["PROPOSAL.md"],
        "proposal-independent-review-v1.json": validated["bindings"][
            "proposal-independent-review-v1.json"
        ],
        "availability-audit-v1.json": validated["bindings"][
            "availability-audit-v2.json"
        ],
        "availability-audit-independent-acceptance-v1.json": validated["bindings"][
            "availability-independent-acceptance-v1.json"
        ],
        "prospective-selection-contract-v1.json": validated["bindings"][
            "prospective-selection-contract-v1.json"
        ],
        "selection-contract-independent-review-v1.json": validated["bindings"][
            "selection-contract-independent-review-v1.json"
        ],
        "prepare_availability_count_contract_v2.py": validated["bindings"][
            "prepare_availability.py"
        ],
        "test_prepare_availability_count_contract_v2.py": validated["bindings"][
            "test_prepare_availability.py"
        ],
        "count-contract-code-review-v1.json": validated["bindings"][
            "audit-code-review-v1.json"
        ],
        "kernel-select_frozen_cohort.py": validated["bindings"][
            "base-select_frozen_cohort.py"
        ],
        "kernel-selector-code-review-v1.json": validated["bindings"][
            "base-selector-code-review-v1.json"
        ],
        "select_frozen_cohort.py": validated["bindings"]["select_frozen_cohort.py"],
        "selector-code-review-v1.json": validated["bindings"][
            "selector-code-review-v1.json"
        ],
        "freezer-code-review-v1.json": validated["bindings"][
            "freezer-code-review-v1.json"
        ],
    }
    base_validated = {
        **validated,
        "bindings": base_bindings,
    }
    payload = validated["base_freezer"].finalize(base_validated)
    payload["schema"] = "qwen-granite-direct-map-quality-cases/v1"
    payload["selection_seed_decision"] = validated["bindings"][
        "selection-seeds-v1.json"
    ]
    payload["cohort_freezer"] = validated["bindings"]["freeze_cohort.py"]
    payload["cohort_freezer_tests"] = validated["bindings"]["test_freeze_cohort.py"]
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


def _publish(path: Path, value: Mapping[str, Any]) -> tuple[int, int, int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.tmp-"
    )
    temporary = Path(temporary_name)
    try:
        try:
            os.fchmod(descriptor, 0o644)
            _write_all(descriptor, raw)
            os.fsync(descriptor)
            owned = _identity(os.fstat(descriptor))
        finally:
            os.close(descriptor)
        try:
            os.link(temporary, path)
            directory = os.open(
                path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            )
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            published_raw, _, published_identity = read_regular(path)
            if published_identity != owned or published_raw != raw:
                raise FreezeError("published cohort bytes or identity changed")
        except BaseException:
            try:
                if _identity(path.lstat()) == owned:
                    path.unlink()
            except FileNotFoundError:
                pass
            raise
        return owned
    finally:
        temporary.unlink(missing_ok=True)


def _acquire_claim(path: Path, *, output: Path, failure: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    producer = read_regular(FREEZER)[1]
    value = {
        "schema": "qwen-granite-direct-map-quality-cohort-freeze-claim/v1",
        "pid": os.getpid(),
        "argv": list(sys.argv),
        "output": str(output.absolute()),
        "failure_output": str(failure.absolute()),
        "producer": producer,
        "claim_acquired_before_phase_checks": True,
        "tensor_values_read": False,
        "model_forward_performed": False,
        "gpu_used": False,
        "network_used": False,
        **FLAGS,
    }
    raw = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    try:
        descriptor = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o644,
        )
    except FileExistsError as exc:
        raise FreezeError("one-shot cohort freeze claim already exists") from exc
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


def run(
    *, output: Path = OUTPUT, failure: Path = FAILURE, claim: Path | None = None
) -> dict[str, Any]:
    claim_path = claim if claim is not None else output.parent / CLAIM_NAME
    _acquire_claim(claim_path, output=output, failure=failure)
    try:
        if output.exists() or failure.exists():
            raise FreezeError("one-shot cohort freeze output already exists")
        validated = validate_prerequisites()
        payload = finalize(validated)
        after = validated["auditor"].exposure_inventory(results_root=RESULTS)
        if after != validated["exposure"]:
            raise FreezeError("current exposure closure changed during cohort freeze")
        dependency_after = validated[
            "dependency_validator"
        ].snapshot_runtime_dependencies(validated["dependency_raw"])
        if dependency_after != validated["dependency"]:
            raise FreezeError("runtime dependencies changed during cohort freeze")
        validated["snapshots"].revalidate()
        _publish(output, payload)
        return payload
    except BaseException as error:
        receipt = {
            "schema": "qwen-granite-direct-map-quality-cohort-freeze-failure/v1",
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
            _publish(failure, receipt)
        raise


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--failure-output", type=Path, default=FAILURE)
    args = parser.parse_args(list(argv) if argv is not None else None)
    run(output=args.output, failure=args.failure_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
