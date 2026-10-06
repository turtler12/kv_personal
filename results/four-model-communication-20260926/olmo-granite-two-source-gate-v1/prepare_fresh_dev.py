"""Prepare the prospective two-source-gate DEV64 using metadata only.

The command deliberately reuses the independently accepted selected-layer
fresh-DEV selector.  It discovers the exposure union at execution time and
does not read tensor values, model outputs, or outcome metrics.
"""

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
RESULTS = HERE.parent
PLAN = HERE / "PLAN.md"
INPUTS = HERE / "prospective-inputs-v1.json"
PLAN_APPROVAL = HERE / "prospective-plan-review-v1.json"
TESTS = HERE / "test_prepare_fresh_dev.py"
OUTPUT = HERE / "data-v1/fresh-dev-cases-v1.json"
PREDECESSOR = RESULTS / "olmo-granite-selected-layer-comparison-v1"
PREDECESSOR_PREPARER = PREDECESSOR / "prepare_fresh_dev_repair.py"
PREDECESSOR_TESTS = PREDECESSOR / "test_prepare_fresh_dev_repair.py"
PREDECESSOR_REVIEW = PREDECESSOR / "fresh-dev-preparer-repair-review-v1.json"
PREDECESSOR_CANDIDATE = PREDECESSOR / "fresh-dev-candidate-repair-v1.json"

SCHEMA = "olmo-granite-two-source-gate-fresh-dev-preparation/v1"
REVIEW_SCHEMA = "olmo-granite-two-source-gate-fresh-dev-preparer-review/v1"
REVIEW_VERDICT = "APPROVE_METADATA_ONLY_FRESH_DEV_PREPARER"
PLAN_REVIEW_SCHEMA = "olmo-granite-two-source-gate-plan-review/v1"
PLAN_REVIEW_VERDICT = "APPROVE_FIXED_TWO_SOURCE_GATE_PLAN"
PREDECESSOR_SCHEMA = "olmo-granite-selected-layer-fresh-dev-preparation/v1"
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
SELECTION_SEED = 2026100306
ADDITIONAL_EMPTY_RELATIVE_PATHS = (
    Path(
        "native-roster-preflight-v1/failed-parity-gh200-v1/"
        "parity-v1/resource-observations.jsonl"
    ),
    Path(
        "native-roster-preflight-v1/failed-parity-h100-v1/"
        "parity-v1/resource-observations.jsonl"
    ),
)
CASE_KEYS = {
    "case_id",
    "source_case_id",
    "donor_case_id",
    "wrong_source_case_id",
}
CASE_LIST_KEYS = {
    "case_ids",
    "candidate_case_ids",
    "training_case_ids",
    "validation_case_ids",
    "dev_case_ids",
    "training_ids",
    "validation_ids",
    "dev_ids",
    "selected_ids",
    "ordered_case_ids",
    "initialization_ids",
}


class PreparationError(RuntimeError):
    """A reviewed metadata or deterministic-selection invariant changed."""


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def read_regular(path: Path) -> tuple[bytes, dict[str, Any]]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError as error:
        raise PreparationError(f"missing input: {path}") from error
    except OSError as error:
        raise PreparationError(f"input is not a regular nonsymlink: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise PreparationError(f"input is not a regular nonsymlink: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    try:
        path_after = path.lstat()
    except FileNotFoundError as error:
        raise PreparationError(f"input changed during read: {path}") from error
    identity = (before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size)
    observed_after = (after.st_dev, after.st_ino, after.st_mtime_ns, after.st_size)
    current_path = (
        path_after.st_dev,
        path_after.st_ino,
        path_after.st_mtime_ns,
        path_after.st_size,
    )
    if identity != observed_after or identity != current_path or path.is_symlink():
        raise PreparationError(f"input changed during read: {path}")
    return raw, {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read_json(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    raw, observed = read_regular(path)
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise PreparationError(f"invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise PreparationError(f"input is not a JSON object: {path}")
    return value, observed


def binding(path: Path) -> dict[str, Any]:
    return read_regular(path)[1]


def same_content(value: Any, observed: Mapping[str, Any]) -> bool:
    return (
        isinstance(value, Mapping)
        and value.get("bytes") == observed["bytes"]
        and value.get("sha256") == observed["sha256"]
    )


def false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise PreparationError(f"{label} flags changed")


def read_evidence(
    inputs: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, bytes]]:
    evidence = inputs.get("accepted_evidence_bindings")
    if not isinstance(evidence, Mapping) or len(evidence) != 51:
        raise PreparationError("accepted evidence inventory changed")
    observed_bindings: dict[str, dict[str, Any]] = {}
    raw_inputs: dict[str, bytes] = {}
    workspace = RESULTS.parent.parent
    for name, expected in sorted(evidence.items()):
        if not isinstance(expected, Mapping):
            raise PreparationError(f"accepted evidence binding changed: {name}")
        path = Path(str(expected.get("path")))
        if not path.is_absolute():
            path = workspace / path
        raw, observed = read_regular(path)
        if not same_content(expected, observed):
            raise PreparationError(f"accepted evidence changed: {name}")
        observed_bindings[name] = observed
        raw_inputs[name] = raw
    return observed_bindings, raw_inputs


def observed_evidence_bindings(inputs: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return read_evidence(inputs)[0]


def additional_empty_bindings() -> list[dict[str, Any]]:
    records = []
    for relative in ADDITIONAL_EMPTY_RELATIVE_PATHS:
        raw, observed = read_regular(RESULTS / relative)
        if raw != b"":
            raise PreparationError(f"reviewed empty metadata changed: {relative}")
        records.append(
            {
                **observed,
                "reason": "historical_empty_resource_observation_log_no_rows",
            }
        )
    return records


def _load_exact_module(path: Path, raw: bytes) -> Any:
    name = "two_source_gate_reviewed_fresh_dev_preparer"
    module = types.ModuleType(name)
    module.__file__ = str(path)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        exec(compile(raw, str(path), "exec"), module.__dict__)
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


def _case_identities(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        row_id = value.get("id")
        if (
            isinstance(row_id, str)
            and row_id
            and (
                "article_sha256" in value
                or "render_checks" in value
                or "prefix_bucket" in value
            )
        ):
            found.add(row_id)
        for key, child in value.items():
            if key in CASE_KEYS and isinstance(child, str) and child:
                found.add(child)
            elif (
                key in CASE_LIST_KEYS or key.endswith("_case_ids")
            ) and isinstance(child, list):
                found.update(item for item in child if isinstance(item, str) and item)
            elif isinstance(child, (Mapping, list)):
                found.update(_case_identities(child))
    elif isinstance(value, list):
        for child in value:
            if isinstance(child, (Mapping, list)):
                found.update(_case_identities(child))
    return found


def _article_identities(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            if (
                (key.endswith("article_sha256") or key == "article_identity")
                and isinstance(child, str)
                and len(child) == 64
            ):
                found.add(child)
            elif (
                (key.endswith("article_sha256s") or key == "article_identities")
                and isinstance(child, list)
            ):
                found.update(
                    item for item in child if isinstance(item, str) and len(item) == 64
                )
            elif isinstance(child, (Mapping, list)):
                found.update(_article_identities(child))
    elif isinstance(value, list):
        for child in value:
            if isinstance(child, (Mapping, list)):
                found.update(_article_identities(child))
    return found


def _cases_from_raw(path: Path, raw: bytes) -> set[str]:
    try:
        if path.suffix.lower() == ".jsonl":
            found: set[str] = set()
            for number, line in enumerate(raw.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    found.update(_case_identities(json.loads(line)))
                except json.JSONDecodeError as error:
                    raise PreparationError(f"invalid JSONL {path}:{number}") from error
            return found
        return _case_identities(json.loads(raw))
    except json.JSONDecodeError as error:
        raise PreparationError(f"invalid JSON exposure input: {path}") from error


def exposure_inventory(
    base: Any, additional_empty: Iterable[Mapping[str, Any]] = ()
) -> tuple[set[str], set[str], list[dict[str, Any]]]:
    """Read each recorded metadata file once and retain identity fields only."""
    articles: set[str] = set()
    cases: set[str] = set()
    inputs: list[dict[str, Any]] = []
    quarantined = {
        str(Path(row["path"]).resolve()): row
        for row in base.quarantined_legacy_bindings(RESULTS)
    }
    for row in additional_empty:
        path = str(Path(str(row.get("path"))).resolve())
        if path in quarantined:
            raise PreparationError("duplicate reviewed empty exposure metadata")
        quarantined[path] = dict(row)
    for path in sorted(RESULTS.rglob("*")):
        if path.suffix.lower() in {".json", ".jsonl"} and path.is_symlink():
            raise PreparationError(f"symlinked exposure metadata: {path}")
        if (
            not path.is_file()
            or path.suffix.lower() not in {".json", ".jsonl"}
            or path == OUTPUT
        ):
            continue
        raw, observed = read_regular(path)
        if not raw.strip():
            quarantine = quarantined.get(observed["path"])
            if (
                quarantine is None
                or observed["bytes"] != quarantine["bytes"]
                or observed["sha256"] != quarantine["sha256"]
            ):
                raise PreparationError(f"unreviewed empty exposure metadata: {path}")
            inputs.append(
                {
                    **quarantine,
                    "article_count": 0,
                    "case_count": 0,
                    "parse_status": "quarantined_exact_zero_byte_legacy",
                }
            )
            continue
        found_articles = base.identities_from_raw(path, raw)
        found_cases = _cases_from_raw(path, raw)
        if found_articles or found_cases:
            articles.update(found_articles)
            cases.update(found_cases)
            inputs.append(
                {
                    **observed,
                    "article_count": len(found_articles),
                    "case_count": len(found_cases),
                }
            )
    if not articles or not cases or not inputs:
        raise PreparationError("recorded case/article exposure inventory is empty")
    return articles, cases, inputs


def validate_inputs(review_path: Path, review_sha256: str) -> dict[str, Any]:
    plan_binding = binding(PLAN)
    inputs, inputs_binding = read_json(INPUTS)
    approval, approval_binding = read_json(PLAN_APPROVAL)
    review, review_binding = read_json(review_path)
    predecessor_raw, predecessor_binding = read_regular(PREDECESSOR_PREPARER)
    predecessor_test_binding = binding(PREDECESSOR_TESTS)
    predecessor_review, predecessor_review_binding = read_json(PREDECESSOR_REVIEW)
    predecessor_candidate, predecessor_candidate_binding = read_json(
        PREDECESSOR_CANDIDATE
    )
    preparer_binding = binding(Path(__file__))
    tests_binding = binding(TESTS)
    additional_empty = additional_empty_bindings()
    evidence = inputs["accepted_evidence_bindings"]
    evidence_bindings, evidence_raw = read_evidence(inputs)
    accepted_articles: set[str] = set()
    accepted_cases: set[str] = set()
    for name, expected in sorted(evidence.items()):
        path = Path(str(expected.get("path")))
        if not path.is_absolute():
            path = RESULTS.parent.parent / path
        raw = evidence_raw[name]
        if path.suffix.lower() in {".json", ".jsonl"} and raw.strip():
            if path.suffix.lower() == ".jsonl":
                values = [json.loads(line) for line in raw.splitlines() if line.strip()]
            else:
                values = json.loads(raw)
            accepted_articles.update(_article_identities(values))
            accepted_cases.update(_case_identities(values))

    if (
        approval.get("schema") != PLAN_REVIEW_SCHEMA
        or approval.get("verdict") != PLAN_REVIEW_VERDICT
        or approval.get("approved") is not True
        or not same_content(approval.get("plan"), plan_binding)
        or not same_content(approval.get("prospective_inputs"), inputs_binding)
    ):
        raise PreparationError("prospective plan was not independently approved")
    false_flags(approval, "prospective plan review")
    if (
        inputs.get("schema")
        != "olmo-granite-two-source-gate-prospective-inputs/v1"
        or inputs.get("fresh_dev", {}).get("cases") != 64
        or inputs.get("fresh_dev", {}).get("cases_per_bucket_quartile") != 8
        or inputs.get("fresh_dev", {}).get("selection_status") != "NOT_SELECTED"
        or inputs.get("fresh_dev", {}).get("selection_seed") != SELECTION_SEED
    ):
        raise PreparationError("prospective fresh-DEV contract changed")
    false_flags(inputs.get("flags", {}), "prospective inputs")

    if (
        predecessor_review.get("schema")
        != "olmo-granite-selected-layer-fresh-dev-preparer-repair-review/v1"
        or predecessor_review.get("verdict")
        != "APPROVE_METADATA_ONLY_FRESH_DEV_PREPARER_REPAIR"
        or predecessor_review.get("approved") is not True
        or not same_content(
            predecessor_review.get("repair_preparer"), predecessor_binding
        )
        or not same_content(
            predecessor_review.get("repair_tests"), predecessor_test_binding
        )
    ):
        raise PreparationError("accepted predecessor preparer changed")
    false_flags(predecessor_review, "predecessor preparer review")
    dependencies = predecessor_candidate.get("dependencies")
    if (
        predecessor_candidate.get("schema") != PREDECESSOR_SCHEMA
        or predecessor_candidate.get("final_dev_frozen") is not False
        or predecessor_candidate.get("selection_outcome_blind") is not True
        or predecessor_candidate.get("model_forward_performed") is not False
        or predecessor_candidate.get("tensor_file_read") is not False
        or not isinstance(dependencies, Mapping)
        or not same_content(dependencies.get("repair_preparer"), predecessor_binding)
        or not same_content(dependencies.get("repair_tests"), predecessor_test_binding)
        or not same_content(
            dependencies.get("code_review"), predecessor_review_binding
        )
        or not isinstance(dependencies.get("reviewed_selection_dependencies"), Mapping)
    ):
        raise PreparationError("accepted predecessor candidate changed")
    false_flags(predecessor_candidate, "predecessor candidate")

    expected_review_keys = {
        "schema",
        "verdict",
        "approved",
        "preparer",
        "tests",
        "plan",
        "prospective_inputs",
        "prospective_plan_review",
        "predecessor_preparer",
        "predecessor_tests",
        "predecessor_review",
        "predecessor_candidate",
        "additional_quarantined_empty_metadata",
        "accepted_evidence_bindings",
        *FLAGS,
    }
    if (
        review_binding["sha256"] != review_sha256
        or set(review) != expected_review_keys
        or review.get("schema") != REVIEW_SCHEMA
        or review.get("verdict") != REVIEW_VERDICT
        or review.get("approved") is not True
        or not same_content(review.get("preparer"), preparer_binding)
        or not same_content(review.get("tests"), tests_binding)
        or not same_content(review.get("plan"), plan_binding)
        or not same_content(review.get("prospective_inputs"), inputs_binding)
        or not same_content(
            review.get("prospective_plan_review"), approval_binding
        )
        or not same_content(review.get("predecessor_preparer"), predecessor_binding)
        or not same_content(
            review.get("predecessor_tests"), predecessor_test_binding
        )
        or not same_content(
            review.get("predecessor_review"), predecessor_review_binding
        )
        or not same_content(
            review.get("predecessor_candidate"), predecessor_candidate_binding
        )
        or review.get("additional_quarantined_empty_metadata") != additional_empty
        or review.get("accepted_evidence_bindings") != evidence_bindings
    ):
        raise PreparationError("fresh-DEV preparer was not independently reviewed")
    false_flags(review, "fresh-DEV preparer review")
    return {
        "module": _load_exact_module(PREDECESSOR_PREPARER, predecessor_raw),
        "reviewed_selection_dependencies": dict(
            dependencies["reviewed_selection_dependencies"]
        ),
        "additional_quarantined_empty_metadata": additional_empty,
        "accepted_articles": accepted_articles,
        "accepted_cases": accepted_cases,
        "receipt": {
            "plan": plan_binding,
            "prospective_inputs": inputs_binding,
            "prospective_plan_review": approval_binding,
            "preparer": preparer_binding,
            "tests": tests_binding,
            "preparer_review": review_binding,
            "predecessor_preparer": predecessor_binding,
            "predecessor_tests": predecessor_test_binding,
            "predecessor_review": predecessor_review_binding,
            "predecessor_candidate": predecessor_candidate_binding,
            "additional_quarantined_empty_metadata": additional_empty,
            "accepted_evidence_bindings": evidence_bindings,
        },
    }


def build_payload(validated: Mapping[str, Any]) -> dict[str, Any]:
    """Run the accepted selector once with a newly discovered exposure union."""
    module = validated["module"]
    exposed_articles, exposed_cases, exposure_inputs = exposure_inventory(
        module, validated["additional_quarantined_empty_metadata"]
    )
    if not set(validated["accepted_articles"]) <= exposed_articles:
        raise PreparationError("accepted article cohort missing from exposure union")
    if not set(validated["accepted_cases"]) <= exposed_cases:
        raise PreparationError("accepted case cohort missing from exposure union")
    module.SELECTION_SEED = SELECTION_SEED
    predecessor_payload = module.prepare(
        calibration={"not_applicable": True},
        provenance={
            "reviewed_selection_dependencies": validated[
                "reviewed_selection_dependencies"
            ]
        },
        exposure_override=(exposed_articles, exposure_inputs),
    )
    if (
        predecessor_payload.get("schema") != PREDECESSOR_SCHEMA
        or predecessor_payload.get("selection_seed") != SELECTION_SEED
        or predecessor_payload.get("selection_outcome_blind") is not True
        or predecessor_payload.get("model_forward_performed") is not False
        or predecessor_payload.get("tensor_file_read") is not False
        or predecessor_payload.get("source_or_native_values_loaded") is not False
        or predecessor_payload.get("candidate_overlap_with_recorded_exposures") != 0
        or len(predecessor_payload.get("cases", [])) != 64
    ):
        raise PreparationError("accepted selector returned an invalid candidate")
    false_flags(predecessor_payload, "fresh-DEV candidate")
    selected_ids = [str(row.get("id")) for row in predecessor_payload["cases"]]
    if any(case_id in exposed_cases for case_id in selected_ids):
        raise PreparationError("fresh DEV overlaps a recorded case identity")
    payload = dict(predecessor_payload)
    payload["schema"] = SCHEMA
    payload["selection_seed"] = SELECTION_SEED
    payload["selection_order_algorithm"] = (
        "sha256('2026100306:fresh-dev-order:'+case_id), then case_id"
    )
    payload.pop("calibration", None)
    payload["preparation_receipt"] = dict(validated["receipt"])
    payload["preparation_receipt"]["exposure_closure"] = {
        "recorded_exposed_articles": payload["recorded_exposed_articles"],
        "recorded_exposed_articles_sha256": payload[
            "recorded_exposed_articles_sha256"
        ],
        "recorded_exposed_cases": len(exposed_cases),
        "recorded_exposed_cases_sha256": canonical(sorted(exposed_cases)),
        "inputs": payload["exposure_manifest_inputs"],
        "inputs_sha256": canonical(payload["exposure_manifest_inputs"]),
        "includes_all_recorded_metadata_through_execution": True,
    }
    payload["dependencies"] = {
        "selection_dependency_closure": predecessor_payload["dependencies"][
            "selection_dependency_closure"
        ],
        "candidate_availability": predecessor_payload["dependencies"][
            "candidate_availability"
        ],
        **dict(validated["receipt"]),
    }
    payload["payload_sha256"] = canonical(
        {key: value for key, value in payload.items() if key != "payload_sha256"}
    )
    return payload


def write_once(path: Path, payload: Mapping[str, Any]) -> None:
    if path != OUTPUT:
        raise PreparationError(f"output must be exactly {OUTPUT}")
    serialized = (
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    if json.loads(serialized) != payload:
        raise PreparationError("serialized candidate changed")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except FileExistsError as error:
        raise PreparationError(f"output already exists: {path}") from error
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preparer-review", type=Path, required=True)
    parser.add_argument("--preparer-review-sha256", required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    validated = validate_inputs(args.preparer_review, args.preparer_review_sha256)
    if args.validate_only:
        print(
            json.dumps(
                {
                    "schema": "olmo-granite-two-source-gate-fresh-dev-preflight/v1",
                    "validated": True,
                    "selection_performed": False,
                    "tensor_values_read": 0,
                    "model_forward_performed": False,
                    "gpu_used": False,
                    "network_used": False,
                    "preparation_receipt": validated["receipt"],
                    **FLAGS,
                },
                sort_keys=True,
            )
        )
        return 0
    payload = build_payload(validated)
    write_once(args.output, payload)
    print(json.dumps({"output": str(args.output), "cases": 64}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
