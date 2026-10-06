"""Freeze metadata-only DEV/TRAIN eligibility inventories for later selection."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
WORKSPACE = RESULTS.parent.parent
PLAN = HERE / "PLAN.md"
INPUTS = HERE / "prospective-inputs-v1.json"
PLAN_REVIEW = HERE / "prospective-plan-review-v1.json"
IDENTITY_CLARIFICATION = HERE / "IDENTITY-EXTRACTION-CLARIFICATION.md"
OUTPUT = HERE / "data-audit-v1/availability-audit-v1.json"
FAILURE = HERE / "data-audit-v1/availability-audit-failure-v1.json"

PLAN_SHA256 = "a55bd4d7e502d457cc3c2c7d5a01cfad3ca1a4b9d0969af37204ac95f7228901"
INPUTS_SHA256 = "00db67450e8f04b9fadca7de6d0b1774afa29ff2a1eefa76353a8852d40cdb5e"
REVIEW_SHA256 = "b0a8ad66008107dd45c708120fc50418a084ead25434a77f185990e3cb3154d5"
IDENTITY_CLARIFICATION_BYTES = 3408
IDENTITY_CLARIFICATION_SHA256 = (
    "6f44b3b7f2da8dba1b203a59e792d2c99ad8ae67f834bf7508327b4b2d71cb1f"
)
SELECTION_SEED = 2026100307
BUCKETS = ("approximately-256", "approximately-512")
BUCKET_PREFIX_CHARS = {
    "approximately-256": 1200,
    "approximately-512": 2400,
}
STRATA = ("q1", "q2", "q3", "q4")
SPLITS = {
    "dev": "candidate_validation",
    "train": "training",
}
AVAILABLE_BY_SPLIT_PREFIX = {
    "dev": {1200: 4126, 2400: 3940},
    "train": {1200: 19436, 2400: 18604},
}
AUDIT_SCHEMA = "qwen-granite-matched-fresh-coverage-availability-audit/v1"
FAILURE_SCHEMA = (
    "qwen-granite-matched-fresh-coverage-availability-audit-failure/v1"
)
AUDIT_ONLY_SCHEMAS = {AUDIT_SCHEMA}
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
REVIEWED_EMPTY_RELATIVE_PATHS = (
    Path("qwen-granite-adapter-fit-v1/local-render-preflight-v1.json"),
    Path(
        "native-roster-preflight-v1/failed-parity-gh200-v1/parity-v1/"
        "resource-observations.jsonl"
    ),
    Path(
        "native-roster-preflight-v1/failed-parity-h100-v1/parity-v1/"
        "resource-observations.jsonl"
    ),
    Path("layer-correspondence-audit-v2/collection-h100-receipt-v1.json"),
    Path("qwen-phi-selected-layer-comparison-v1/candidate-v4/local-preflight-v1.json"),
    Path(
        "qwen-phi-selected-layer-comparison-v1/candidate-v3/"
        "remote-preflight-gh200-v1.json"
    ),
    Path("olmo-granite-coverage-extension-v1/capture-v1/upload-command-v1.json"),
)

CASE_KEYS = {"id", "case_id", "source_case_id", "donor_case_id", "wrong_source_case_id"}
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
    "operative_training_ids",
}
ARTICLE_KEYS = {
    "article_sha256",
    "case_article_sha256",
    "donor_article_sha256",
    "wrong_source_article_sha256",
    "source_article_sha256",
}
ARTICLE_LIST_KEYS = {
    "article_sha256s",
    "candidate_article_sha256s",
    "historical_article_sha256s",
    "exposed_article_sha256s",
    "article_identities",
}


class AuditError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)


def read_regular(path: Path) -> tuple[bytes, dict[str, Any]]:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise AuditError(f"regular nonsymlink input required: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise AuditError(f"regular nonsymlink input required: {path}")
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
            raise AuditError(f"input changed during read: {path}")
    finally:
        os.close(descriptor)
    return raw, {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read_json(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    raw, observed = read_regular(path)
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuditError(f"invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise AuditError(f"JSON object required: {path}")
    return value, observed


def _same(declared: Any, observed: Mapping[str, Any]) -> bool:
    return isinstance(declared, Mapping) and all(
        declared.get(key) == observed[key] for key in ("bytes", "sha256")
    )


def _false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not False for key in FLAGS):
        raise AuditError(label + " flags changed")


def _sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def validate_inputs(
    *,
    plan_path: Path = PLAN,
    inputs_path: Path = INPUTS,
    review_path: Path = PLAN_REVIEW,
    clarification_path: Path = IDENTITY_CLARIFICATION,
) -> dict[str, Any]:
    _, plan_binding = read_regular(plan_path)
    inputs, inputs_binding = read_json(inputs_path)
    review, review_binding = read_json(review_path)
    _, clarification_binding = read_regular(clarification_path)
    if plan_binding["sha256"] != PLAN_SHA256:
        raise AuditError("approved plan changed")
    if inputs_binding["sha256"] != INPUTS_SHA256:
        raise AuditError("approved prospective inputs changed")
    if review_binding["sha256"] != REVIEW_SHA256:
        raise AuditError("prospective review changed")
    if (
        clarification_binding["bytes"] != IDENTITY_CLARIFICATION_BYTES
        or clarification_binding["sha256"] != IDENTITY_CLARIFICATION_SHA256
    ):
        raise AuditError("identity extraction clarification changed")
    expected_review = {
        "schema",
        "verdict",
        "approved",
        "reviewed_by",
        "scope",
        "plan",
        "prospective_inputs",
        *FLAGS,
    }
    if (
        set(review) != expected_review
        or review.get("schema")
        != "qwen-granite-matched-fresh-coverage-prospective-plan-review/v1"
        or review.get("verdict") != "APPROVE_FIXED_MATCHED_FRESH_COVERAGE_PLAN"
        or review.get("approved") is not True
        or not _same(review.get("plan"), plan_binding)
        or not _same(review.get("prospective_inputs"), inputs_binding)
    ):
        raise AuditError("prospective review contract changed")
    _false_flags(review, "prospective review")
    if (
        inputs.get("schema")
        != "qwen-granite-matched-fresh-coverage-prospective-inputs/v1"
        or inputs.get("state") != "PROSPECTIVE_PLAN_ONLY_EXECUTION_BLOCKED"
        or inputs.get("data_selected") is not False
        or inputs.get("tensor_values_read") is not False
        or inputs.get("model_forward_performed") is not False
        or inputs.get("gpu_used") is not False
        or inputs.get("network_used") is not False
        or inputs.get("selection", {}).get("selection_seed") != SELECTION_SEED
        or inputs.get("selection", {}).get("dev", {}).get("split") != "dev"
        or inputs.get("selection", {}).get("dev", {}).get("study_split")
        != "candidate_validation"
        or inputs.get("selection", {}).get("train", {}).get("split") != "train"
        or inputs.get("selection", {}).get("train", {}).get("study_split")
        != "training"
    ):
        raise AuditError("prospective input contract changed")
    _false_flags(inputs, "prospective inputs")
    declared = inputs.get("accepted_evidence_bindings")
    if not isinstance(declared, Mapping) or len(declared) != 45:
        raise AuditError("exact 45-file lineage inventory required")
    lineage: dict[str, dict[str, Any]] = {}
    for name, raw_record in declared.items():
        if not isinstance(name, str) or not isinstance(raw_record, Mapping):
            raise AuditError("lineage binding changed")
        path = Path(str(raw_record.get("path")))
        if not path.is_absolute():
            path = WORKSPACE / path
        _, observed = read_regular(path)
        if not _same(raw_record, observed):
            raise AuditError("lineage binding changed: " + name)
        lineage[name] = observed
    return {
        "inputs": inputs,
        "bindings": {
            "plan": plan_binding,
            "prospective_inputs": inputs_binding,
            "prospective_plan_review": review_binding,
            "identity_extraction_clarification": clarification_binding,
        },
        "lineage": lineage,
        "lineage_sha256": canonical(lineage),
    }


def identities(value: Any) -> tuple[set[str], set[str]]:
    articles: set[str] = set()
    cases: set[str] = set()
    if isinstance(value, Mapping):
        if "eligible_candidates" in value or "inventories" in value:
            raise AuditError("unknown eligible-inventory schema")
        if isinstance(value.get("id"), str) and any(
            key in value for key in ("article_sha256", "render_checks", "prefix_bucket")
        ):
            cases.add(str(value["id"]))
        for key, child in value.items():
            if key in ARTICLE_KEYS:
                if child is not None and not _sha256(child):
                    raise AuditError("ambiguous article identity field: " + key)
                if _sha256(child):
                    articles.add(str(child))
            elif key in ARTICLE_LIST_KEYS or key.endswith("article_sha256s"):
                if not isinstance(child, list) or any(not _sha256(item) for item in child):
                    raise AuditError("ambiguous article identity list: " + key)
                articles.update(str(item) for item in child)
            elif "article" in key and _sha256(child):
                if not key.endswith(
                    (
                        "_digest",
                        "_articles_sha256",
                        "_identities_sha256",
                        "_hashes_sha256",
                        "_list_sha256",
                    )
                ):
                    raise AuditError("unknown article identity field: " + key)
            elif key in CASE_KEYS and isinstance(child, str) and child:
                cases.add(child)
            elif key in CASE_LIST_KEYS or key.endswith("_case_ids"):
                if not isinstance(child, list) or any(
                    not isinstance(item, str) or not item for item in child
                ):
                    raise AuditError("ambiguous case identity list: " + key)
                cases.update(child)
            elif isinstance(child, (Mapping, list)):
                child_articles, child_cases = identities(child)
                articles.update(child_articles)
                cases.update(child_cases)
    elif isinstance(value, list):
        for child in value:
            if isinstance(child, (Mapping, list)):
                child_articles, child_cases = identities(child)
                articles.update(child_articles)
                cases.update(child_cases)
    return articles, cases


def validate_audit_only_envelope(value: Any) -> bool:
    if not isinstance(value, Mapping) or value.get("schema") not in AUDIT_ONLY_SCHEMAS:
        return False
    inventory_policy = value.get("inventory_policy")
    inventories = value.get("inventories")
    body = {key: child for key, child in value.items() if key != "payload_sha256"}
    expected_top = {
        "schema",
        "state",
        "selection_seed",
        "input_bindings",
        "accepted_lineage_bindings",
        "accepted_lineage_sha256",
        "dependency_receipt",
        "exposure_closure",
        "inventories",
        "counts",
        "inventory_policy",
        "data_selected",
        "selection_performed",
        "tensor_values_read",
        "model_forward_performed",
        "gpu_used",
        "network_used",
        "outcome_values_used",
        "payload_sha256",
        *FLAGS,
    }
    if (
        set(value) != expected_top
        or value.get("state")
        != "ELIGIBILITY_INVENTORIES_FROZEN_SELECTION_NOT_PERFORMED"
        or value.get("selection_seed") != SELECTION_SEED
        or value.get("data_selected") is not False
        or value.get("selection_performed") is not False
        or value.get("tensor_values_read") is not False
        or value.get("model_forward_performed") is not False
        or value.get("gpu_used") is not False
        or value.get("network_used") is not False
        or value.get("outcome_values_used") is not False
        or any(value.get(key) is not False for key in FLAGS)
        or not isinstance(inventory_policy, Mapping)
        or inventory_policy.get("audit_only") is not True
        or inventory_policy.get("candidates_are_not_exposures") is not True
        or inventory_policy.get("selection_performed") is not False
        or not isinstance(inventories, Mapping)
        or set(inventories) != set(SPLITS)
        or value.get("payload_sha256") != canonical(body)
    ):
        raise AuditError("malformed or selected audit-only envelope")
    for split, study_split in SPLITS.items():
        inventory = inventories.get(split)
        expected_inventory = {
            "split",
            "study_split",
            "eligible_candidates",
            "eligible_case_ids_sha256",
            "eligible_inventory_sha256",
            "selection_performed",
            "cross_bucket_case_overlap",
            "cross_bucket_article_overlap",
        }
        if (
            not isinstance(inventory, Mapping)
            or set(inventory) != expected_inventory
            or inventory.get("split") != split
            or inventory.get("study_split") != study_split
            or inventory.get("selection_performed") is not False
            or not isinstance(inventory.get("eligible_candidates"), list)
            or type(inventory.get("cross_bucket_case_overlap")) is not int
            or type(inventory.get("cross_bucket_article_overlap")) is not int
            or inventory.get("cross_bucket_case_overlap", -1) < 0
            or inventory.get("cross_bucket_article_overlap", -1) < 0
        ):
            raise AuditError("malformed or selected audit-only envelope")
        for row in inventory["eligible_candidates"]:
            if (
                not isinstance(row, Mapping)
                or row.get("audit_only_eligible_candidate") is not True
                or "selected" in row
                or "selection_rank" in row
                or row.get("split") != split
                or row.get("study_split") != study_split
            ):
                raise AuditError("malformed or selected audit-only envelope")
    return True


def identities_from_raw(path: Path, raw: bytes) -> tuple[set[str], set[str], bool]:
    try:
        if path.suffix.lower() == ".jsonl":
            articles: set[str] = set()
            cases: set[str] = set()
            for number, line in enumerate(raw.splitlines(), 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                child_articles, child_cases = identities(value)
                articles.update(child_articles)
                cases.update(child_cases)
            return articles, cases, False
        value = json.loads(raw)
        audit_only = validate_audit_only_envelope(value)
        if audit_only:
            return set(), set(), True
        found_articles, found_cases = identities(value)
        return found_articles, found_cases, False
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuditError(f"invalid exposure metadata: {path}") from error


def exposure_inventory(
    *, results_root: Path = RESULTS
) -> tuple[set[str], set[str], list[dict[str, Any]], list[dict[str, Any]]]:
    articles: set[str] = set()
    cases: set[str] = set()
    exposure_inputs: list[dict[str, Any]] = []
    audit_only_inputs: list[dict[str, Any]] = []
    reviewed_empty = {
        str((results_root / relative).resolve())
        for relative in REVIEWED_EMPTY_RELATIVE_PATHS
        if (results_root / relative).exists()
    }
    for path in sorted(results_root.rglob("*")):
        if path.suffix.lower() in {".json", ".jsonl"} and path.is_symlink():
            raise AuditError(f"symlink exposure metadata forbidden: {path}")
        if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl"}:
            continue
        raw, observed = read_regular(path)
        if not raw.strip():
            if observed["path"] not in reviewed_empty:
                raise AuditError(f"empty exposure metadata forbidden: {path}")
            exposure_inputs.append(
                {
                    **observed,
                    "article_count": 0,
                    "case_count": 0,
                    "parse_status": "reviewed_exact_zero_byte",
                }
            )
            continue
        found_articles, found_cases, audit_only = identities_from_raw(path, raw)
        if audit_only:
            audit_only_inputs.append({**observed, "parse_status": "audit_only_not_exposure"})
            continue
        if found_articles or found_cases:
            articles.update(found_articles)
            cases.update(found_cases)
            exposure_inputs.append(
                {
                    **observed,
                    "article_count": len(found_articles),
                    "case_count": len(found_cases),
                }
            )
    if not articles or not cases or not exposure_inputs:
        raise AuditError("recorded exposure closure is empty")
    return articles, cases, exposure_inputs, audit_only_inputs


def exposure_snapshots_equal(
    left: tuple[set[str], set[str], list[dict[str, Any]], list[dict[str, Any]]],
    right: tuple[set[str], set[str], list[dict[str, Any]], list[dict[str, Any]]],
) -> bool:
    return all(left_item == right_item for left_item, right_item in zip(left, right, strict=True))


def _validate_candidate(row: Mapping[str, Any], split: str, bucket: str) -> dict[str, Any]:
    case_id = row.get("id")
    article = row.get("article_sha256")
    stratum = row.get("granite_prefix_quantile_stratum")
    render_checks = row.get("render_checks")
    if (
        not isinstance(case_id, str)
        or not case_id
        or not _sha256(article)
        or row.get("split") != split
        or row.get("study_split") != SPLITS[split]
        or row.get("prefix_bucket") != bucket
        or stratum not in STRATA
        or not isinstance(render_checks, Mapping)
        or not render_checks
    ):
        raise AuditError("eligible candidate schema changed")
    if any(
        key in row
        for key in (
            "selected",
            "selection_rank",
            "loss",
            "kl",
            "logits",
            "correctness",
            "tensor",
            "tensor_path",
        )
    ):
        raise AuditError("outcome or selection field in eligible candidate")
    return dict(row)


def prospective_hash(namespace: str, case_id: str) -> str:
    return hashlib.sha256(f"{SELECTION_SEED}:{namespace}:{case_id}".encode()).hexdigest()


def freeze_inventory(
    candidates: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    *,
    exposed_articles: set[str],
    exposed_cases: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    inventories: dict[str, Any] = {}
    counts: dict[str, Any] = {}
    for split in SPLITS:
        split_rows: list[dict[str, Any]] = []
        split_counts: dict[str, Any] = {}
        for bucket in BUCKETS:
            raw_rows = candidates.get(split, {}).get(bucket)
            if not isinstance(raw_rows, Sequence):
                raise AuditError("separate split/bucket inventory required")
            bucket_articles: set[str] = set()
            bucket_cases: set[str] = set()
            eligible: list[dict[str, Any]] = []
            for raw_row in raw_rows:
                if not isinstance(raw_row, Mapping):
                    raise AuditError("eligible candidate row changed")
                row = _validate_candidate(raw_row, split, bucket)
                case_id = str(row["id"])
                article = str(row["article_sha256"])
                if case_id in bucket_cases or article in bucket_articles:
                    raise AuditError("duplicate case/article within split bucket")
                bucket_cases.add(case_id)
                bucket_articles.add(article)
                if case_id in exposed_cases or article in exposed_articles:
                    continue
                row["audit_only_eligible_candidate"] = True
                row["prospective_candidate_order_sha256"] = prospective_hash(
                    "dev" if split == "dev" else "train", case_id
                )
                if split == "train":
                    row["prospective_training_order_sha256"] = prospective_hash(
                        "training-order", case_id
                    )
                eligible.append(row)
            if split == "dev":
                eligible.sort(
                    key=lambda row: (
                        STRATA.index(str(row["granite_prefix_quantile_stratum"])),
                        row["prospective_candidate_order_sha256"],
                        row["id"],
                    )
                )
            else:
                eligible.sort(
                    key=lambda row: (
                        row["prospective_candidate_order_sha256"], row["id"]
                    )
                )
            stratum_counts = {
                stratum: sum(
                    row["granite_prefix_quantile_stratum"] == stratum
                    for row in eligible
                )
                for stratum in STRATA
            }
            split_counts[bucket] = {
                "eligible": len(eligible),
                "by_quartile": stratum_counts,
            }
            split_rows.extend(eligible)
        case_occurrences: dict[str, int] = {}
        article_occurrences: dict[str, int] = {}
        for row in split_rows:
            case_id = str(row["id"])
            article = str(row["article_sha256"])
            case_occurrences[case_id] = case_occurrences.get(case_id, 0) + 1
            article_occurrences[article] = article_occurrences.get(article, 0) + 1
        inventories[split] = {
            "split": split,
            "study_split": SPLITS[split],
            "eligible_candidates": split_rows,
            "eligible_case_ids_sha256": canonical([row["id"] for row in split_rows]),
            "eligible_inventory_sha256": canonical(split_rows),
            "selection_performed": False,
            "cross_bucket_case_overlap": sum(
                count > 1 for count in case_occurrences.values()
            ),
            "cross_bucket_article_overlap": sum(
                count > 1 for count in article_occurrences.values()
            ),
        }
        counts[split] = split_counts
    dev_rows = inventories["dev"]["eligible_candidates"]
    train_rows = inventories["train"]["eligible_candidates"]
    dev_cases = {str(row["id"]) for row in dev_rows}
    train_cases = {str(row["id"]) for row in train_rows}
    dev_articles = {str(row["article_sha256"]) for row in dev_rows}
    train_articles = {str(row["article_sha256"]) for row in train_rows}
    if dev_cases & train_cases or dev_articles & train_articles:
        raise AuditError("DEV and TRAIN eligible inventories overlap")
    return inventories, counts


def _compile(path: Path, name: str) -> tuple[Any, dict[str, Any]]:
    raw, observed = read_regular(path)
    spec = importlib.util.spec_from_loader(name, loader=None)
    if spec is None:
        raise AuditError("cannot create dependency module")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module, observed


def enumerate_candidates(validated: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    selector_record = validated["inputs"]["accepted_evidence_bindings"]["coverage_960_selector"]
    selector_path = WORKSPACE / str(selector_record["path"])
    selector, selector_binding = _compile(
        selector_path, "matched_fresh_coverage_reviewed_selector"
    )
    if selector_binding != validated["lineage"]["coverage_960_selector"]:
        raise AuditError("reviewed selector changed during import")
    original, dependencies, tokenizer_proof, parquet_proof, accepted_articles = (
        selector.verified_data_dependencies()
    )
    paths = selector.dependency_paths()
    modules: dict[str, Any] = {}
    module_bindings: dict[str, dict[str, Any]] = {}
    for name, path in paths.items():
        module, observed = _compile(Path(path), "matched_fresh_coverage_" + name)
        expected = dependencies.get(name)
        if not isinstance(expected, Mapping) or not _same(expected, observed):
            raise AuditError("selection dependency changed during import: " + name)
        modules[name] = module
        module_bindings[name] = observed
    coverage = modules["coverage_prepare"]
    original_prepare = modules["original_prepare"]
    mesh_data = modules["mesh_data"]
    coverage.SEED = SELECTION_SEED
    proof = coverage.reference_quartiles(original)
    from transformers import AutoTokenizer

    tokenizers = {
        alias: AutoTokenizer.from_pretrained(
            Path(record["path"]), local_files_only=True, use_fast=True
        )
        for alias, record in original["tokenizers"].items()
    }
    parquet = [Path(record["path"]) for record in original["corpus"]["pin"]["files"]]
    pin_path = RESULTS / "data-scale-v1/corpus-pin.json"
    selector.SELECTION_SEED = SELECTION_SEED
    availability = selector.verify_candidate_pool_availability(
        mesh_data, parquet=parquet, pin_path=pin_path
    )
    candidates: dict[str, dict[str, list[dict[str, Any]]]] = {
        split: {bucket: [] for bucket in BUCKETS} for split in SPLITS
    }
    for split in SPLITS:
        for bucket, prefix_chars, lower, upper in original_prepare.BUCKETS:
            expected = AVAILABLE_BY_SPLIT_PREFIX[split][prefix_chars]
            rows = mesh_data.load_wikitext_cases(
                parquet,
                split=split,
                count=expected,
                seed=SELECTION_SEED,
                prefix_chars=prefix_chars,
                continuation_chars=2500,
                pin_path=pin_path,
            )
            for raw in rows:
                checks = original_prepare._render_checks(
                    raw, tokenizers, modules["rendering"], lower=lower, upper=upper
                )
                if checks is None:
                    continue
                row = dict(raw)
                row.update(
                    {
                        "split": split,
                        "study_split": SPLITS[split],
                        "prefix_bucket": bucket,
                        "render_checks": checks,
                    }
                )
                row["granite_prefix_quantile_stratum"] = coverage.stratum(row, proof)
                candidates[split][bucket].append(row)
    (
        post_original,
        post_dependencies,
        post_tokenizer_proof,
        post_parquet_proof,
        post_accepted_articles,
    ) = selector.verified_data_dependencies()
    if (
        post_original != original
        or post_dependencies != dependencies
        or post_tokenizer_proof != tokenizer_proof
        or post_parquet_proof != parquet_proof
        or post_accepted_articles != accepted_articles
    ):
        raise AuditError("selection dependency changed during eligibility audit")
    dependency_receipt = {
        "selector": validated["lineage"]["coverage_960_selector"],
        "dependencies": dependencies,
        "compiled_dependency_bindings": module_bindings,
        "tokenizers": tokenizer_proof,
        "parquet_files": parquet_proof,
        "candidate_pool_availability": availability,
        "accepted_article_counts": {
            name: len(values) for name, values in accepted_articles.items()
        },
        "offline_tokenizers": True,
    }
    return candidates, dependency_receipt


def build_payload(
    validated: Mapping[str, Any],
    candidates: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    *,
    exposed_articles: set[str],
    exposed_cases: set[str],
    exposure_inputs: list[dict[str, Any]],
    audit_only_inputs: list[dict[str, Any]],
    dependency_receipt: Mapping[str, Any],
) -> dict[str, Any]:
    inventories, counts = freeze_inventory(
        candidates,
        exposed_articles=exposed_articles,
        exposed_cases=exposed_cases,
    )
    payload = {
        "schema": AUDIT_SCHEMA,
        "state": "ELIGIBILITY_INVENTORIES_FROZEN_SELECTION_NOT_PERFORMED",
        "selection_seed": SELECTION_SEED,
        "input_bindings": validated["bindings"],
        "accepted_lineage_bindings": validated["lineage"],
        "accepted_lineage_sha256": validated["lineage_sha256"],
        "dependency_receipt": dict(dependency_receipt),
        "exposure_closure": {
            "article_count": len(exposed_articles),
            "case_count": len(exposed_cases),
            "inputs": exposure_inputs,
            "inputs_sha256": canonical(exposure_inputs),
            "audit_only_snapshots_ignored_as_exposure": audit_only_inputs,
            "audit_only_snapshot_policy": "SCHEMA_EXCLUDED_FROM_IDENTITIES_AND_CLOSURE",
            "future_selector_requires_exact_current_closure": True,
            "identity_extraction_only": True,
            "outcome_fields_used": False,
            "serialized_containers_may_also_hold_measurement_fields": True,
        },
        "inventories": inventories,
        "counts": counts,
        "inventory_policy": {
            "audit_only": True,
            "candidates_are_not_exposures": True,
            "dev_split": "dev",
            "dev_study_split": "candidate_validation",
            "train_split": "train",
            "train_study_split": "training",
            "dev_required_per_bucket_quartile": 8,
            "train_required_per_bucket": 480,
            "selection_performed": False,
        },
        "data_selected": False,
        "selection_performed": False,
        "tensor_values_read": False,
        "model_forward_performed": False,
        "gpu_used": False,
        "network_used": False,
        "outcome_values_used": False,
        **FLAGS,
    }
    payload["payload_sha256"] = canonical(payload)
    return payload


def _write_all(descriptor: int, raw: bytes) -> None:
    offset = 0
    while offset < len(raw):
        written = os.write(descriptor, raw[offset:])
        if written <= 0:
            raise OSError("short write")
        offset += written


def _exclusive_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    descriptor, temporary_raw = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.tmp-"
    )
    temporary = Path(temporary_raw)
    try:
        try:
            os.fchmod(descriptor, 0o644)
            _write_all(descriptor, raw)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.link(temporary, path)
        os.unlink(temporary)
        directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary.exists():
            temporary.unlink()


def run(*, output: Path = OUTPUT, failure: Path = FAILURE) -> dict[str, Any]:
    if output.exists() or failure.exists():
        raise AuditError("one-shot availability audit output already exists")
    validated: dict[str, Any] | None = None
    try:
        validated = validate_inputs()
        initial_exposure = exposure_inventory()
        exposed_articles, exposed_cases, exposure_inputs, audit_only_inputs = initial_exposure
        candidates, dependency_receipt = enumerate_candidates(validated)
        final_exposure = exposure_inventory()
        (
            post_exposed_articles,
            post_exposed_cases,
            post_exposure_inputs,
            post_audit_only_inputs,
        ) = final_exposure
        if not exposure_snapshots_equal(initial_exposure, final_exposure):
            raise AuditError("exposure closure changed during eligibility audit")
        payload = build_payload(
            validated,
            candidates,
            exposed_articles=post_exposed_articles,
            exposed_cases=post_exposed_cases,
            exposure_inputs=post_exposure_inputs,
            audit_only_inputs=post_audit_only_inputs,
            dependency_receipt=dependency_receipt,
        )
        _exclusive_json(output, payload)
        return payload
    except Exception as error:
        failure_payload = {
            "schema": FAILURE_SCHEMA,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "selection_performed": False,
            "output_created": output.exists(),
            "input_bindings": validated["bindings"] if validated is not None else None,
            "data_selected": False,
            "tensor_values_read": False,
            "model_forward_performed": False,
            "gpu_used": False,
            "network_used": False,
            **FLAGS,
        }
        if not output.exists() and not failure.exists():
            _exclusive_json(failure, failure_payload)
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
