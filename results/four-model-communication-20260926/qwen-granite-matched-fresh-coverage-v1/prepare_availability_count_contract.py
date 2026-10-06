"""Additive count-field contract for the reviewed availability auditor.

The original auditor remains immutable. This module loads its exact reviewed
bytes and adds only exact-schema normalization for documented nonnegative
integer summary counts and one grouped case-ID map whose IDs remain exposed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
from typing import Any, Iterable, Mapping


HERE = Path(__file__).resolve().parent
BASE_PATH = HERE / "prepare_availability.py"
BASE_TESTS = HERE / "test_prepare_availability.py"
BASE_REVIEW = HERE / "availability-code-review-v1.json"
PLAN = HERE / "PLAN.md"
CLARIFICATION = HERE / "IDENTITY-EXTRACTION-CLARIFICATION.md"
ORIGINAL_FAILURE = HERE / "data-audit-v1/availability-audit-failure-v1.json"
GROUPED_ID_PROVENANCE = (
    HERE.parent
    / "natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/comparison-v1.json",
    HERE.parent
    / (
        "natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/"
        "descriptive-comparison-v1.json"
    ),
)

BASE_SHA256 = "cd4b1144559ad8de7fd068b212066ed3beb64d8e7a6aedd08421f178124c75ff"
BASE_TESTS_SHA256 = "3442597d30ff21a4caf064736bc7943b22bf3393bcc809fbcb4d57c0866b5c6a"
BASE_REVIEW_SHA256 = "1e69e25175fd6be596fbe6b4f4d6affd16c661db709a0ceef5b09125fe1cfdd1"
PLAN_SHA256 = "a55bd4d7e502d457cc3c2c7d5a01cfad3ca1a4b9d0969af37204ac95f7228901"
CLARIFICATION_SHA256 = "6f44b3b7f2da8dba1b203a59e792d2c99ad8ae67f834bf7508327b4b2d71cb1f"
ORIGINAL_FAILURE_SHA256 = "388f6fd3224bc6544dd3e2ae8532fbf8d8e2d62635ad7ea562a831cc34495901"
GROUPED_ID_PROVENANCE_SHA256 = (
    "7a5b840a8a6d14ba7215d2fb7496da958623ae3f87b995a853e9794e66e407f0"
)

# These are exact schema/key pairs observed in historical metadata.  No suffix
# rule is relaxed.  A key under another schema, a negative value, a bool, or a
# noninteger remains ambiguous and fails through the original parser rule.
NONNEGATIVE_CASE_COUNT_FIELDS = {
    ("learned-source-layer-routing-corpus-audit/v4", "unique_exposed_case_ids"),
    ("native-comparison-calibration/v1", "unique_prior_case_ids"),
    ("four-model-native-roster-preflight-data/v1", "unique_prior_case_ids"),
    ("learned-source-layer-routing-data-capture-review/v1", "prior_unique_case_ids"),
    ("mesh-interim-development-review/v1", "identical_case_ids"),
    ("natural-distillation-pilot-independent-launch-readiness/v1", "training_ids"),
    ("natural-distillation-pilot-independent-launch-readiness/v1", "validation_ids"),
}
NONNEGATIVE_ARTICLE_COUNT_FIELDS = {
    ("olmo-granite-coverage-extension-exclusion-registry/v1", "article_identities"),
    ("olmo-granite-next-dev-exposure-closure/v1", "article_identities"),
    ("qwen-granite-coverage-960-exclusion-registry/v1", "article_identities"),
    ("qwen-granite-coverage-extension-exclusion-registry/v1", "article_identities"),
}
GROUPED_CASE_ID_FIELDS = {
    (
        "natural-objective-ablation-descriptive-comparison/v1",
        "original_strict_parity_failure_case_ids",
    )
}


class CountContractError(RuntimeError):
    pass


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)


def read_exact(path: Path) -> tuple[bytes, dict[str, Any]]:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise CountContractError(f"regular nonsymlink input required: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise CountContractError(f"regular nonsymlink input required: {path}")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()
        if (
            _identity(before) != _identity(after)
            or _identity(after) != _identity(current)
            or len(raw) != after.st_size
        ):
            raise CountContractError(f"input changed during read: {path}")
    finally:
        os.close(descriptor)
    return raw, {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _load_base() -> Any:
    raw, before = read_exact(BASE_PATH)
    if before["sha256"] != BASE_SHA256:
        raise CountContractError("reviewed availability auditor changed")
    spec = importlib.util.spec_from_loader("matched_fresh_count_contract_base", loader=None)
    if spec is None:
        raise CountContractError("cannot create reviewed auditor module")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(BASE_PATH)
    sys.modules[spec.name] = module
    exec(compile(raw, str(BASE_PATH), "exec"), module.__dict__)
    if read_exact(BASE_PATH)[1] != before:
        raise CountContractError("reviewed availability auditor changed during import")
    return module


BASE = _load_base()


def _documented_count(schema: str | None, key: str, value: Any) -> bool:
    return (
        (
            (schema, key) in NONNEGATIVE_CASE_COUNT_FIELDS
            or (schema, key) in NONNEGATIVE_ARTICLE_COUNT_FIELDS
        )
        and type(value) is int
        and value >= 0
    )


def _grouped_case_ids(schema: str | None, key: str, value: Any) -> set[str] | None:
    if (schema, key) not in GROUPED_CASE_ID_FIELDS:
        return None
    if not isinstance(value, Mapping) or not value:
        raise BASE.AuditError("ambiguous grouped case identity map: " + key)
    result: set[str] = set()
    for group, identifiers in value.items():
        if (
            not isinstance(group, str)
            or not group
            or not isinstance(identifiers, list)
            or not identifiers
            or any(not isinstance(item, str) or not item for item in identifiers)
        ):
            raise BASE.AuditError("ambiguous grouped case identity map: " + key)
        result.update(identifiers)
    return result


def _identities(value: Any, document_schema: str | None) -> tuple[set[str], set[str]]:
    articles: set[str] = set()
    cases: set[str] = set()
    if isinstance(value, Mapping):
        local_schema = value.get("schema")
        if isinstance(local_schema, str):
            document_schema = local_schema
        if "eligible_candidates" in value or "inventories" in value:
            raise BASE.AuditError("unknown eligible-inventory schema")
        if isinstance(value.get("id"), str) and any(
            key in value for key in ("article_sha256", "render_checks", "prefix_bucket")
        ):
            cases.add(str(value["id"]))
        for key, child in value.items():
            if key in BASE.ARTICLE_KEYS:
                if child is not None and not BASE._sha256(child):
                    raise BASE.AuditError("ambiguous article identity field: " + key)
                if BASE._sha256(child):
                    articles.add(str(child))
            elif key in BASE.ARTICLE_LIST_KEYS or key.endswith("article_sha256s"):
                if _documented_count(document_schema, key, child):
                    continue
                if not isinstance(child, list) or any(
                    not BASE._sha256(item) for item in child
                ):
                    raise BASE.AuditError("ambiguous article identity list: " + key)
                articles.update(str(item) for item in child)
            elif "article" in key and BASE._sha256(child):
                if not key.endswith(
                    (
                        "_digest",
                        "_articles_sha256",
                        "_identities_sha256",
                        "_hashes_sha256",
                        "_list_sha256",
                    )
                ):
                    raise BASE.AuditError("unknown article identity field: " + key)
            elif key in BASE.CASE_KEYS and isinstance(child, str) and child:
                cases.add(child)
            elif key in BASE.CASE_LIST_KEYS or key.endswith("_case_ids"):
                grouped = _grouped_case_ids(document_schema, key, child)
                if grouped is not None:
                    cases.update(grouped)
                    continue
                if _documented_count(document_schema, key, child):
                    continue
                if not isinstance(child, list) or any(
                    not isinstance(item, str) or not item for item in child
                ):
                    raise BASE.AuditError("ambiguous case identity list: " + key)
                cases.update(child)
            elif isinstance(child, (Mapping, list)):
                child_articles, child_cases = _identities(child, document_schema)
                articles.update(child_articles)
                cases.update(child_cases)
    elif isinstance(value, list):
        for child in value:
            if isinstance(child, (Mapping, list)):
                child_articles, child_cases = _identities(child, document_schema)
                articles.update(child_articles)
                cases.update(child_cases)
    return articles, cases


def identities(value: Any) -> tuple[set[str], set[str]]:
    return _identities(value, None)


def identities_from_raw(path: Path, raw: bytes) -> tuple[set[str], set[str], bool]:
    try:
        if path.suffix.lower() == ".jsonl":
            articles: set[str] = set()
            cases: set[str] = set()
            for line in raw.splitlines():
                if not line.strip():
                    continue
                value = json.loads(line)
                child_articles, child_cases = identities(value)
                articles.update(child_articles)
                cases.update(child_cases)
            return articles, cases, False
        value = json.loads(raw)
        if BASE.validate_audit_only_envelope(value):
            return set(), set(), True
        found_articles, found_cases = identities(value)
        return found_articles, found_cases, False
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BASE.AuditError(f"invalid exposure metadata: {path}") from error


# The reviewed auditor's functions resolve these names in its module globals.
# Replacing only these two seams retains every other reviewed behavior byte for byte.
BASE.identities = identities
BASE.identities_from_raw = identities_from_raw

AuditError = BASE.AuditError
AUDIT_SCHEMA = BASE.AUDIT_SCHEMA
FAILURE_SCHEMA = BASE.FAILURE_SCHEMA
FLAGS = BASE.FLAGS
canonical = BASE.canonical
validate_inputs = BASE.validate_inputs
validate_audit_only_envelope = BASE.validate_audit_only_envelope
exposure_inventory = BASE.exposure_inventory
exposure_snapshots_equal = BASE.exposure_snapshots_equal
enumerate_candidates = BASE.enumerate_candidates
build_payload = BASE.build_payload
freeze_inventory = BASE.freeze_inventory
prospective_hash = BASE.prospective_hash


def validate_retry_lineage() -> dict[str, dict[str, Any]]:
    expected = {
        "prepare_availability.py": (BASE_PATH, BASE_SHA256),
        "test_prepare_availability.py": (BASE_TESTS, BASE_TESTS_SHA256),
        "availability-code-review-v1.json": (BASE_REVIEW, BASE_REVIEW_SHA256),
        "PLAN.md": (PLAN, PLAN_SHA256),
        "IDENTITY-EXTRACTION-CLARIFICATION.md": (
            CLARIFICATION,
            CLARIFICATION_SHA256,
        ),
        "availability-audit-failure-v1.json": (
            ORIGINAL_FAILURE,
            ORIGINAL_FAILURE_SHA256,
        ),
    }
    for number, path in enumerate(GROUPED_ID_PROVENANCE, 1):
        expected[f"grouped-case-id-provenance-{number}.json"] = (
            path,
            GROUPED_ID_PROVENANCE_SHA256,
        )
    observed: dict[str, dict[str, Any]] = {}
    raw_by_name: dict[str, bytes] = {}
    for name, (path, digest) in expected.items():
        raw, record = read_exact(path)
        if record["sha256"] != digest:
            raise CountContractError("retry lineage changed: " + name)
        observed[name] = record
        raw_by_name[name] = raw
    failure = json.loads(raw_by_name["availability-audit-failure-v1.json"])
    if (
        failure.get("schema") != FAILURE_SCHEMA
        or failure.get("error_type") != "AuditError"
        or failure.get("error_message")
        != "ambiguous case identity list: unique_exposed_case_ids"
        or failure.get("output_created") is not False
        or failure.get("selection_performed") is not False
    ):
        raise CountContractError("original failure contract changed")
    for number, _path in enumerate(GROUPED_ID_PROVENANCE, 1):
        value = json.loads(raw_by_name[f"grouped-case-id-provenance-{number}.json"])
        grouped = value.get("original_strict_parity_failure_case_ids")
        extracted = _grouped_case_ids(value.get("schema"), "original_strict_parity_failure_case_ids", grouped)
        if extracted != {"wikitext-train-ca15696364a5ca41a975a63b"}:
            raise CountContractError("grouped case-ID provenance changed")
    return observed


def run(*, output: Path, failure: Path) -> dict[str, Any]:
    validate_retry_lineage()
    return BASE.run(output=output, failure=failure)


def main(argv: Iterable[str] | None = None) -> int:
    parser = BASE.argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--failure-output", type=Path, required=True)
    args = parser.parse_args(list(argv) if argv is not None else None)
    run(output=args.output, failure=args.failure_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
