"""Validate and run the one-shot DEV64 freezer from fresh scan callbacks.

The callbacks are deliberately retained through finalization.  The freezer calls
them again only after deterministic selection has completed, preventing a caller
from supplying a precomputed "after" value that cannot observe selection-time
metadata drift.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
from typing import Any


Exposure = tuple[set[str], set[str], list[dict[str, Any]], list[dict[str, Any]]]
ExposureScan = Callable[[], Exposure]
DependencyScan = Callable[[], Mapping[str, Any]]

PREREQUISITE_SCHEMA = "qwen-granite-fresh-map-initialization-cohort-prerequisites/v1"
CONTRACT_REVIEW_SCHEMA = (
    "qwen-granite-fresh-map-initialization-selection-contract-review/v1"
)
CONTRACT_REVIEW_VERDICT = "APPROVE_PROSPECTIVE_OUTCOME_BLIND_DEV64_CONTRACT"
SELECTOR_REVIEW_SCHEMA = "qwen-granite-fresh-map-initialization-selector-code-review/v1"
SELECTOR_REVIEW_VERDICT = "APPROVE_FIXED_OUTCOME_BLIND_DEV64_SELECTOR"
FREEZER_REVIEW_SCHEMA = (
    "qwen-granite-fresh-map-initialization-cohort-freezer-code-review/v1"
)
FREEZER_REVIEW_VERDICT = "APPROVE_ONE_SHOT_DEV64_COHORT_FREEZER"
HERE = Path(__file__).resolve().parent
BOOTSTRAP_FLAGS = (
    "quality_certified",
    "qualification_allowed",
    "route_qualified",
    "promotion_allowed",
    "winner_selected",
)


def _bootstrap_read(path: Path) -> tuple[bytes, dict[str, Any]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise RuntimeError("regular reviewed source required: " + str(path))
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()

    def identity(row: os.stat_result) -> tuple[int, int, int, int]:
        return row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns

    if identity(before) != identity(after) or identity(after) != identity(current):
        raise RuntimeError("reviewed source changed during read: " + str(path))
    raw = b"".join(chunks)
    return raw, {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _bootstrap_compile(path: Path, raw: bytes, name: str) -> Any:
    spec = importlib.util.spec_from_loader(name, loader=None)
    if spec is None:
        raise RuntimeError("cannot compile reviewed source")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def load_reviewed_modules() -> tuple[Any, Any]:
    """Compile the freezer and harness from bytes bound by the final review."""

    paths = {
        "freeze_cohort.py": HERE / "freeze_cohort.py",
        "test_freeze_cohort.py": HERE / "test_freeze_cohort.py",
        "prepare_freeze_prerequisites.py": HERE / "prepare_freeze_prerequisites.py",
    }
    raws: dict[str, bytes] = {}
    bindings: dict[str, dict[str, Any]] = {}
    for name, path in paths.items():
        raws[name], bindings[name] = _bootstrap_read(path)
    review_raw, _ = _bootstrap_read(HERE / "freezer-code-review-v1.json")
    try:
        review = json.loads(review_raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("invalid freezer review JSON") from error
    if (
        not isinstance(review, dict)
        or review.get("schema") != FREEZER_REVIEW_SCHEMA
        or review.get("verdict") != FREEZER_REVIEW_VERDICT
        or review.get("approved") is not True
        or not isinstance(review.get("reviewed_by"), str)
        or not review["reviewed_by"]
        or review.get("files") != bindings
        or any(review.get(key) is not False for key in BOOTSTRAP_FLAGS)
    ):
        raise RuntimeError("final freezer review does not bind executable bytes")
    freezer = _bootstrap_compile(
        paths["freeze_cohort.py"],
        raws["freeze_cohort.py"],
        "fresh_map_reviewed_freezer_entrypoint",
    )
    harness = _bootstrap_compile(
        paths["prepare_freeze_prerequisites.py"],
        raws["prepare_freeze_prerequisites.py"],
        "fresh_map_reviewed_prerequisite_entrypoint",
    )
    return freezer, harness


def configured_paths(freezer: Any) -> dict[str, Path]:
    return {
        "audit": freezer.AUDIT,
        "audit_acceptance": freezer.AUDIT_ACCEPTANCE,
        "contract_review": freezer.CONTRACT_REVIEW,
        "auditor_review": freezer.AUDITOR_REVIEW,
        "selector_review": freezer.SELECTOR_REVIEW,
        "freezer_review": freezer.FREEZER_REVIEW,
        "freezer": freezer.FREEZER,
        "freezer_tests": freezer.FREEZER_TESTS,
        "prerequisite_harness": Path(__file__),
    }


def _json(raw: bytes, name: str, freezer: Any) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise freezer.FreezeError("invalid JSON prerequisite: " + name) from error
    if not isinstance(value, dict):
        raise freezer.FreezeError("JSON object prerequisite required: " + name)
    return value


def _false_flags(value: Mapping[str, Any], freezer: Any) -> bool:
    return all(value.get(key) is False for key in freezer.FLAGS)


def _validate_file_review(
    review: Mapping[str, Any],
    *,
    schema: str,
    verdict: str,
    files: set[str],
    bindings: Mapping[str, Mapping[str, Any]],
    freezer: Any,
) -> None:
    if (
        review.get("schema") != schema
        or review.get("verdict") != verdict
        or review.get("approved") is not True
        or not isinstance(review.get("reviewed_by"), str)
        or not review["reviewed_by"]
        or set(review.get("files", {})) != files
        or any(review["files"].get(name) != bindings[name] for name in files)
        or (
            "selection_performed" in review
            and review.get("selection_performed") is not False
        )
        or not _false_flags(review, freezer)
    ):
        raise freezer.FreezeError("independent cohort code review changed")


def _validate_proposal_and_contract(
    values: Mapping[str, Mapping[str, Any]],
    bindings: Mapping[str, Mapping[str, Any]],
    freezer: Any,
) -> None:
    proposal = values["proposal_review"]
    contract = values["contract"]
    seeds = values["seeds"]
    review = values["contract_review"]
    if (
        proposal.get("schema")
        != "fresh-map-initialization-proposal-independent-review/v1"
        or proposal.get("verdict") != "APPROVE_BOUNDED_PROSPECTIVE_PROPOSAL"
        or proposal.get("approved") is not True
        or proposal.get("proposal") != bindings["proposal"]
        or proposal.get("gpu_launched") is not False
        or proposal.get("payload_created") is not False
        or contract.get("schema")
        != "qwen-granite-fresh-map-initialization-prospective-selection-contract/v1"
        or contract.get("proposal") != bindings["proposal"]
        or contract.get("proposal_review") != bindings["proposal_review"]
        or contract.get("selection_performed") is not False
        or contract.get("data_selected") is not False
        or seeds.get("schema")
        != "qwen-granite-fresh-map-initialization-prospective-selection-seeds/v1"
        or seeds.get("selection_performed") is not False
        or review.get("schema") != CONTRACT_REVIEW_SCHEMA
        or review.get("verdict") != CONTRACT_REVIEW_VERDICT
        or review.get("approved") is not True
        or not isinstance(review.get("reviewed_by"), str)
        or not review["reviewed_by"]
        or review.get("contract") != bindings["contract"]
        or review.get("seeds") != bindings["seeds"]
        or review.get("selection_performed") is not False
        or not _false_flags(contract, freezer)
        or not _false_flags(seeds, freezer)
        or not _false_flags(review, freezer)
    ):
        raise freezer.FreezeError("proposal or selection contract review changed")


def _validate_audit_only_context(
    exposure: Exposure,
    *,
    audit_binding: Mapping[str, Any],
    acceptance_binding: Mapping[str, Any],
    freezer: Any,
) -> None:
    observed = {
        (row.get("path"), row.get("bytes"), row.get("sha256"))
        for row in exposure[3]
        if row.get("parse_status") == "audit_only_not_exposure"
    }
    required = {
        (audit_binding["path"], audit_binding["bytes"], audit_binding["sha256"]),
        (
            acceptance_binding["path"],
            acceptance_binding["bytes"],
            acceptance_binding["sha256"],
        ),
    }
    if not required <= observed:
        raise freezer.FreezeError(
            "accepted audit context is not exact audit-only input"
        )


def prepare(
    freezer: Any,
    *,
    exposure_scan: ExposureScan,
    dependency_scan: DependencyScan,
    paths: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """Snapshot exact prerequisites and run the pre-selection CPU closures."""

    if not callable(exposure_scan) or not callable(dependency_scan):
        raise freezer.FreezeError("fresh exposure and dependency callbacks required")
    fixed_raws, fixed_bindings, fixed_identities = freezer.snapshot_fixed()
    configured = configured_paths(freezer)
    if paths:
        configured.update(paths)
    dynamic_raws: dict[str, bytes] = {}
    dynamic_bindings: dict[str, dict[str, Any]] = {}
    dynamic_identities: dict[str, tuple[int, int, int, int]] = {}
    for name, path in configured.items():
        raw, binding, identity = freezer.read_regular(path)
        dynamic_raws[name] = raw
        dynamic_bindings[name] = binding
        dynamic_identities[name] = identity

    bindings = {**fixed_bindings, **dynamic_bindings}
    values = {
        "proposal_review": _json(
            fixed_raws["proposal_review"], "proposal review", freezer
        ),
        "contract": _json(fixed_raws["contract"], "selection contract", freezer),
        "seeds": _json(fixed_raws["seeds"], "selection seeds", freezer),
        "audit": _json(dynamic_raws["audit"], "availability audit", freezer),
        "audit_acceptance": _json(
            dynamic_raws["audit_acceptance"], "audit acceptance", freezer
        ),
        "contract_review": _json(
            dynamic_raws["contract_review"], "contract review", freezer
        ),
        "auditor_review": _json(
            dynamic_raws["auditor_review"], "auditor review", freezer
        ),
        "selector_review": _json(
            dynamic_raws["selector_review"], "selector review", freezer
        ),
        "freezer_review": _json(
            dynamic_raws["freezer_review"], "freezer review", freezer
        ),
    }
    _validate_proposal_and_contract(values, bindings, freezer)
    _validate_file_review(
        values["auditor_review"],
        schema="qwen-granite-fresh-map-initialization-audit-code-review/v1",
        verdict="APPROVE_ONE_CPU_OUTCOME_BLIND_AVAILABILITY_AUDIT",
        files={"prepare_availability.py", "test_prepare_availability.py"},
        bindings={
            "prepare_availability.py": fixed_bindings["auditor"],
            "test_prepare_availability.py": fixed_bindings["auditor_tests"],
        },
        freezer=freezer,
    )
    _validate_file_review(
        values["selector_review"],
        schema=SELECTOR_REVIEW_SCHEMA,
        verdict=SELECTOR_REVIEW_VERDICT,
        files={"select_frozen_cohort.py", "test_select_frozen_cohort.py"},
        bindings={
            "select_frozen_cohort.py": fixed_bindings["selector"],
            "test_select_frozen_cohort.py": fixed_bindings["selector_tests"],
        },
        freezer=freezer,
    )
    _validate_file_review(
        values["freezer_review"],
        schema=FREEZER_REVIEW_SCHEMA,
        verdict=FREEZER_REVIEW_VERDICT,
        files={
            "freeze_cohort.py",
            "test_freeze_cohort.py",
            "prepare_freeze_prerequisites.py",
        },
        bindings={
            "freeze_cohort.py": dynamic_bindings["freezer"],
            "test_freeze_cohort.py": dynamic_bindings["freezer_tests"],
            "prepare_freeze_prerequisites.py": dynamic_bindings["prerequisite_harness"],
        },
        freezer=freezer,
    )

    audit = values["audit"]
    acceptance = values["audit_acceptance"]
    freezer.validate_audit_acceptance(
        audit, acceptance, audit_binding=dynamic_bindings["audit"]
    )
    selector = freezer._compile(
        freezer.SELECTOR, fixed_raws["selector"], "fresh_map_reviewed_selector"
    )
    base = freezer._compile(
        freezer.BASE_FREEZER,
        fixed_raws["base_freezer"],
        "fresh_map_reviewed_pure_finalizer",
    )
    selector.validate_inventory(audit["inventory"])
    exposure = exposure_scan()
    freezer.validate_current_exposure(audit, exposure)
    _validate_audit_only_context(
        exposure,
        audit_binding=dynamic_bindings["audit"],
        acceptance_binding=dynamic_bindings["audit_acceptance"],
        freezer=freezer,
    )
    observed_dependency = dependency_scan()
    if not isinstance(observed_dependency, Mapping):
        raise freezer.FreezeError("runtime dependency callback changed")
    dependency_before = dict(observed_dependency)
    accepted_dependency = audit.get("dependency_receipt", {}).get(
        "current_runtime_dependency_closure"
    )
    if not dependency_before or dependency_before != accepted_dependency:
        raise freezer.FreezeError("runtime dependency closure changed")

    return {
        "prerequisite_validation_schema": PREREQUISITE_SCHEMA,
        "audit": audit,
        "acceptance": acceptance,
        "exposure": exposure,
        "dependency_before": dependency_before,
        "selector": selector,
        "base_freezer": base,
        "bindings": bindings,
        "fixed_bindings": bindings,
        "fixed_identities": {**fixed_identities, **dynamic_identities},
    }


def prepare_and_freeze(
    freezer: Any,
    *,
    exposure_scan: ExposureScan,
    dependency_scan: DependencyScan,
    output: Path,
    failure: Path,
    claim: Path,
    paths: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """Validate before selection, then rescan through callbacks after selection."""

    validated = prepare(
        freezer,
        exposure_scan=exposure_scan,
        dependency_scan=dependency_scan,
        paths=paths,
    )
    return freezer.freeze_once(
        validated,
        exposure_after=exposure_scan,
        dependency_after=dependency_scan,
        output=output,
        failure=failure,
        claim=claim,
    )


def trusted_scan_callbacks(
    freezer: Any,
) -> tuple[ExposureScan, DependencyScan]:
    """Reconstruct the reviewed metadata scanners without running selection."""

    audit_raw, audit_binding, audit_identity = freezer.read_regular(freezer.AUDIT)
    acceptance_raw, acceptance_binding, acceptance_identity = freezer.read_regular(
        freezer.AUDIT_ACCEPTANCE
    )
    del audit_raw, acceptance_raw
    auditor_raw, _, _ = freezer.read_regular(freezer.AUDITOR)
    wrapper = freezer._compile(
        freezer.AUDITOR,
        auditor_raw,
        "fresh_map_prerequisite_audit_wrapper",
    )
    contract = wrapper.prepare_module()
    additive_bindings, additive_identities = contract.snapshot_additive_lineage()
    original_raws, original_bindings, original_identities = contract._snapshot_exact(
        contract.ORIGINAL_LINEAGE
    )
    h_raws, h_bindings, h_identities = contract._snapshot_exact(contract.H_LINEAGE)
    layer_raws, layer_bindings, layer_identities = contract._snapshot_exact(
        contract.LAYER_LINEAGE
    )
    contract._validate_original(original_raws)
    contract._validate_h_lineage(h_raws, h_bindings)
    contract._validate_layer_lineage(layer_raws, layer_bindings)
    original = contract._load_original(original_raws["driver"])
    contract.patch_original(
        original,
        original_bindings,
        original_identities,
        h_raws,
        h_bindings,
        h_identities,
        layer_bindings,
        layer_identities,
        additive_bindings,
        additive_identities,
    )
    raws, bindings, input_identities = original.snapshot_inputs()
    auditor, validator, compatibility, legacy_count, _grouped, _accepted = (
        original._validate_lineage(raws, bindings)
    )
    original._configure_exposure_parser(
        auditor,
        compatibility,
        legacy_count,
        Path(str(bindings["accepted_inventory"]["path"])),
        str(bindings["accepted_inventory"]["sha256"]),
    )
    fallback = auditor.identities_from_raw
    audit_only = {
        str(Path(str(audit_binding["path"])).resolve()): dict(audit_binding),
        str(Path(str(acceptance_binding["path"])).resolve()): dict(acceptance_binding),
    }

    def parse_identities(path: Path, raw: bytes) -> tuple[set[str], set[str], bool]:
        expected = audit_only.get(str(path.resolve()))
        if expected is not None:
            if (
                len(raw) != expected["bytes"]
                or hashlib.sha256(raw).hexdigest() != expected["sha256"]
            ):
                raise freezer.FreezeError("exact accepted audit-only input changed")
            return set(), set(), True
        return fallback(path, raw)

    auditor.identities_from_raw = parse_identities
    dependency_raw = raws["runtime_dependency_manifest"]

    def revalidate() -> None:
        original._revalidate_identities(bindings, input_identities)
        if freezer._identity(freezer.AUDIT.lstat()) != audit_identity:
            raise freezer.FreezeError("accepted audit changed during cohort freeze")
        if freezer._identity(freezer.AUDIT_ACCEPTANCE.lstat()) != acceptance_identity:
            raise freezer.FreezeError(
                "accepted audit acceptance changed during cohort freeze"
            )

    def exposure_scan() -> Exposure:
        value = auditor.exposure_inventory(results_root=freezer.RESULTS)
        revalidate()
        return value

    def dependency_scan() -> Mapping[str, Any]:
        value = validator.snapshot_runtime_dependencies(dependency_raw)
        revalidate()
        return value

    return exposure_scan, dependency_scan


def _run_actual_with_reviewed(
    freezer: Any,
    *,
    output: Path,
    failure: Path,
    claim: Path,
) -> dict[str, Any]:
    """Run the reviewed metadata-only prerequisite scan and one-shot freezer."""

    exposure_scan, dependency_scan = trusted_scan_callbacks(freezer)
    return prepare_and_freeze(
        freezer,
        exposure_scan=exposure_scan,
        dependency_scan=dependency_scan,
        output=output,
        failure=failure,
        claim=claim,
    )


def run_actual(
    freezer: Any,
    *,
    output: Path,
    failure: Path,
    claim: Path,
) -> dict[str, Any]:
    """Bootstrap only the final independently reviewed executable bytes."""

    del freezer
    reviewed_freezer, reviewed_harness = load_reviewed_modules()
    return reviewed_harness._run_actual_with_reviewed(
        reviewed_freezer,
        output=output,
        failure=failure,
        claim=claim,
    )
