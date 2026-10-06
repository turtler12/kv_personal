"""Freeze the repeat-pass DEV64 from metadata and pinned local corpus assets only."""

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
WORKSPACE = RESULTS.parent.parent
PLAN = HERE / "PLAN.md"
INPUTS = HERE / "prospective-inputs-v1.json"
PLAN_REVIEW = HERE / "prospective-plan-review-v1.json"
TESTS = HERE / "test_prepare_fresh_dev.py"
OUTPUT = HERE / "data-v1/fresh-dev-cases-v1.json"
COVERAGE = RESULTS / "qwen-granite-coverage-960-v1"
QWEN_PREPARER = COVERAGE / "prepare_data.py"
QWEN_TESTS = COVERAGE / "test_prepare_data.py"
CURRENT_H_CASES = (
    RESULTS / "olmo-granite-cache-supervision-v1/data-v1/fresh-dev-cases-v1.json"
)
CURRENT_H_ACCEPTANCE = (
    RESULTS
    / "olmo-granite-cache-supervision-v1/data-v1/fresh-dev-independent-acceptance-v1.json"
)

SELECTION_SEED = 2026100305
BUCKETS = ("approximately-256", "approximately-512")
STRATA = ("q1", "q2", "q3", "q4")
DEV_PER_STRATUM = 8
DEV_CASES = 64
DEV_CANDIDATE_POOL = 3900
TRAIN_CASES = 960
TRAIN_ORDER_SHA256 = "d015c4ba5e8a7ba66032ac9854c384211aebdf4f15640afefdbcac63508fd7a5"
QWEN_PREPARER_SHA256 = (
    "0b20903b5d98301e0018ce48473ff9c4a177c32a51984aa33cf40084f8f93b1e"
)
DEPENDENCY_PINS = {
    "coverage_prepare": "dc75205258feade1dbaa38da88d297ab616c83a7f06cd65d89ac2feae4dc3a8e",
    "original_prepare": "f349d948d0446856be096b4f1aab774c5933efbe75d62ad6b9832cfc7e13ec42",
    "rendering": "267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded",
    "mesh_data": "3894321461ef97b6febf3d3046a5c0beb3d5563f5bfbbf5a57dbec3c5cbb5c40",
}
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
EMPTY_RELATIVE_PATHS = (
    Path("qwen-granite-adapter-fit-v1/local-render-preflight-v1.json"),
    Path(
        "native-roster-preflight-v1/failed-parity-gh200-v1/parity-v1/resource-observations.jsonl"
    ),
    Path(
        "native-roster-preflight-v1/failed-parity-h100-v1/parity-v1/resource-observations.jsonl"
    ),
    Path("layer-correspondence-audit-v2/collection-h100-receipt-v1.json"),
    Path("qwen-phi-selected-layer-comparison-v1/candidate-v4/local-preflight-v1.json"),
    Path(
        "qwen-phi-selected-layer-comparison-v1/candidate-v3/remote-preflight-gh200-v1.json"
    ),
    Path("olmo-granite-coverage-extension-v1/capture-v1/upload-command-v1.json"),
)


class PreparationError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def read_regular(path: Path) -> tuple[bytes, dict[str, Any]]:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise PreparationError(f"regular nonsymlink input required: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise PreparationError(f"regular nonsymlink input required: {path}")
        chunks = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise PreparationError(f"input changed during read: {path}")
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
    except json.JSONDecodeError as error:
        raise PreparationError(f"invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise PreparationError(f"JSON object required: {path}")
    return value, observed


def same(value: Any, observed: Mapping[str, Any]) -> bool:
    return isinstance(value, Mapping) and all(
        value.get(key) == observed[key] for key in ("bytes", "sha256")
    )


def false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not False for key in FLAGS):
        raise PreparationError(label + " flags changed")


def is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def identities(value: Any) -> tuple[set[str], set[str]]:
    articles: set[str] = set()
    cases: set[str] = set()
    if isinstance(value, Mapping):
        if isinstance(value.get("id"), str) and any(
            key in value for key in ("article_sha256", "render_checks", "prefix_bucket")
        ):
            cases.add(value["id"])
        for key, child in value.items():
            if key in ARTICLE_KEYS:
                if child is not None and not is_sha256(child):
                    raise PreparationError("ambiguous article identity field: " + key)
                if is_sha256(child):
                    articles.add(str(child))
            elif (
                key in ARTICLE_LIST_KEYS or key.endswith("article_sha256s")
            ) and isinstance(child, list):
                if any(not is_sha256(item) for item in child):
                    raise PreparationError("ambiguous article identity list: " + key)
                articles.update(str(item) for item in child)
            elif "article" in key and is_sha256(child):
                if not key.endswith(
                    (
                        "_digest",
                        "_articles_sha256",
                        "_identities_sha256",
                        "_hashes_sha256",
                        "_list_sha256",
                    )
                ):
                    raise PreparationError("unknown article identity field: " + key)
            elif key in CASE_KEYS and isinstance(child, str) and child:
                cases.add(child)
            elif (key in CASE_LIST_KEYS or key.endswith("_case_ids")) and isinstance(
                child, list
            ):
                if any(not isinstance(item, str) or not item for item in child):
                    raise PreparationError("ambiguous case identity list: " + key)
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


def identities_from_raw(path: Path, raw: bytes) -> tuple[set[str], set[str]]:
    try:
        if path.suffix.lower() == ".jsonl":
            articles: set[str] = set()
            cases: set[str] = set()
            for number, line in enumerate(raw.splitlines(), 1):
                if not line.strip():
                    continue
                child_articles, child_cases = identities(json.loads(line))
                articles.update(child_articles)
                cases.update(child_cases)
            return articles, cases
        return identities(json.loads(raw))
    except json.JSONDecodeError as error:
        raise PreparationError(f"invalid exposure metadata: {path}") from error


def exposure_inventory() -> tuple[set[str], set[str], list[dict[str, Any]]]:
    articles: set[str] = set()
    cases: set[str] = set()
    inputs = []
    empty = {
        str((RESULTS / relative).resolve()): read_regular(RESULTS / relative)[1]
        for relative in EMPTY_RELATIVE_PATHS
    }
    for path in sorted(RESULTS.rglob("*")):
        if path.suffix.lower() in {".json", ".jsonl"} and path.is_symlink():
            raise PreparationError(f"symlink exposure metadata forbidden: {path}")
        if (
            not path.is_file()
            or path.suffix.lower() not in {".json", ".jsonl"}
            or path == OUTPUT
        ):
            continue
        raw, observed = read_regular(path)
        if not raw.strip():
            if empty.get(observed["path"]) != observed:
                raise PreparationError(f"unreviewed empty exposure metadata: {path}")
            inputs.append(
                {
                    **observed,
                    "article_count": 0,
                    "case_count": 0,
                    "parse_status": "reviewed_exact_zero_byte",
                }
            )
            continue
        found_articles, found_cases = identities_from_raw(path, raw)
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
        raise PreparationError("recorded exposure closure is empty")
    return articles, cases, inputs


def compile_module(name: str, path: Path, raw: bytes) -> Any:
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def validate_h_cohort(
    candidate: Mapping[str, Any],
    acceptance: Mapping[str, Any],
    candidate_binding: Mapping[str, Any],
) -> set[str]:
    rows = candidate.get("cases")
    case_ids = candidate.get("case_ids")
    article_ids = candidate.get("article_sha256s")
    if (
        candidate.get("schema")
        != "olmo-granite-cache-supervision-fresh-dev-preparation/v1"
        or not isinstance(rows, list)
        or not isinstance(case_ids, list)
        or not isinstance(article_ids, list)
        or len(rows) != 64
        or case_ids != [row.get("id") for row in rows]
        or article_ids != [row.get("article_sha256") for row in rows]
        or len(set(case_ids)) != 64
        or len(set(article_ids)) != 64
        or candidate.get("selection_outcome_blind") is not True
        or candidate.get("model_forward_performed") is not False
        or candidate.get("tensor_file_read") is not False
        or candidate.get("source_or_native_values_loaded") is not False
        or acceptance.get("schema")
        != "olmo-granite-cache-supervision-fresh-dev-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or acceptance.get("approved") is not True
        or acceptance.get("cases") != 64
        or acceptance.get("final_dev_frozen") is not True
        or not same(acceptance.get("candidate"), candidate_binding)
    ):
        raise PreparationError("accepted cache-supervision H cohort changed")
    false_flags(candidate, "H candidate")
    false_flags(acceptance, "H acceptance")
    return {str(item) for item in article_ids}


def validate_train_contract(
    cases: Mapping[str, Any], source_manifest: Mapping[str, Any]
) -> dict[str, Any]:
    training = cases.get("training_cases")
    ids = cases.get("training_ids")
    order = cases.get("training_order")
    records = source_manifest.get("records")
    if (
        cases.get("schema") != "qwen-granite-coverage-960-cases/v1"
        or not isinstance(training, list)
        or not isinstance(ids, list)
        or len(training) != TRAIN_CASES
        or ids != [row.get("id") for row in training]
        or not isinstance(order, list)
        or len(order) != TRAIN_CASES
        or [row.get("step") for row in order] != list(range(1, TRAIN_CASES + 1))
        or [row.get("case_id") for row in order] != cases.get("operative_training_ids")
        or cases.get("training_order_sha256") != TRAIN_ORDER_SHA256
        or canonical(order) != TRAIN_ORDER_SHA256
        or not isinstance(records, list)
        or len(records) != 1024
    ):
        raise PreparationError("accepted coverage-960 TRAIN order changed")
    by_id = {row.get("case_id"): row for row in records}
    if any(
        case_id not in by_id or by_id[case_id].get("study_split") != "training"
        for case_id in ids
    ):
        raise PreparationError("accepted coverage-960 source manifest changed")
    return {
        "cases": TRAIN_CASES,
        "training_order_sha256": TRAIN_ORDER_SHA256,
        "training_ids_sha256": canonical(ids),
    }


def validate_inputs(review_path: Path, review_sha256: str) -> dict[str, Any]:
    _, plan_binding = read_regular(PLAN)
    inputs, inputs_binding = read_json(INPUTS)
    approval, approval_binding = read_json(PLAN_REVIEW)
    review, review_binding = read_json(review_path)
    preparer_binding = read_regular(Path(__file__))[1]
    tests_binding = read_regular(TESTS)[1]
    qwen_raw, qwen_binding = read_regular(QWEN_PREPARER)
    qwen_tests_binding = read_regular(QWEN_TESTS)[1]
    if hashlib.sha256(qwen_raw).hexdigest() != QWEN_PREPARER_SHA256:
        raise PreparationError("accepted Qwen preparer changed")
    if (
        approval_binding["sha256"]
        != "fa9b29d39c3f6fd410c9936af940f2a173df52d977da825d4ef0e2240bfeee3a"
        or approval.get("schema") != "qwen-granite-repeat-pass-plan-review/v1"
        or approval.get("verdict") != "APPROVE_FIXED_REPEAT_PASS_PLAN"
        or approval.get("approved") is not True
        or approval.get("data_selected") is not False
        or approval.get("implementation_frozen") is not False
        or not same(approval.get("plan"), plan_binding)
        or not same(approval.get("prospective_inputs"), inputs_binding)
    ):
        raise PreparationError("prospective plan approval changed")
    false_flags(approval, "plan review")
    new_dev = inputs.get("new_dev", {})
    if (
        inputs.get("schema") != "qwen-granite-repeat-pass-prospective-inputs/v1"
        or inputs.get("data_selected") is not False
        or inputs.get("tensor_values_read") is not False
        or inputs.get("model_forward_performed") is not False
        or inputs.get("gpu_used") is not False
        or inputs.get("network_used") is not False
        or new_dev.get("selection_seed") != SELECTION_SEED
        or new_dev.get("cases") != DEV_CASES
        or new_dev.get("cases_per_bucket_quartile") != DEV_PER_STRATUM
        or new_dev.get("status") != "NOT_SELECTED"
        or inputs.get("fixed_training", {}).get("cases") != TRAIN_CASES
        or inputs.get("fixed_training", {}).get("schedule_sha256") != TRAIN_ORDER_SHA256
    ):
        raise PreparationError("prospective input contract changed")
    false_flags(inputs, "prospective inputs")
    declared = inputs.get("accepted_evidence_bindings")
    if not isinstance(declared, Mapping):
        raise PreparationError("accepted evidence inventory missing")
    evidence: dict[str, dict[str, Any]] = {}
    values: dict[str, dict[str, Any]] = {}
    for name, raw_record in declared.items():
        if not isinstance(name, str) or not isinstance(raw_record, Mapping):
            raise PreparationError("accepted evidence binding changed")
        path = Path(str(raw_record.get("path")))
        if path.suffix == ".json":
            value, observed = read_json(path)
            values[name] = value
        else:
            _, observed = read_regular(path)
        if not same(raw_record, observed) or str(path.resolve()) != observed["path"]:
            raise PreparationError("accepted evidence changed: " + name)
        evidence[name] = observed
    h_articles = validate_h_cohort(
        values["cache_supervision_h_fresh_dev_cases"],
        values["cache_supervision_h_fresh_dev_acceptance"],
        evidence["cache_supervision_h_fresh_dev_cases"],
    )
    train = validate_train_contract(
        values["coverage_960_cases"], values["coverage_960_source_manifest"]
    )
    train_articles = {
        row.get("article_sha256")
        for row in values["coverage_960_cases"]["training_cases"]
    }
    if len(train_articles) != TRAIN_CASES or any(
        not is_sha256(article) for article in train_articles
    ):
        raise PreparationError("accepted coverage-960 TRAIN articles changed")
    expected_review = {
        "schema",
        "verdict",
        "approved",
        "preparer",
        "tests",
        "plan",
        "prospective_inputs",
        "prospective_plan_review",
        "qwen_preparer",
        "qwen_tests",
        *FLAGS,
    }
    if (
        review_binding["sha256"] != review_sha256
        or set(review) != expected_review
        or review.get("schema")
        != "qwen-granite-repeat-pass-fresh-dev-preparer-review/v1"
        or review.get("verdict")
        != "APPROVE_METADATA_ONLY_REPEAT_PASS_FRESH_DEV_PREPARER"
        or review.get("approved") is not True
        or not same(review.get("preparer"), preparer_binding)
        or not same(review.get("tests"), tests_binding)
        or not same(review.get("plan"), plan_binding)
        or not same(review.get("prospective_inputs"), inputs_binding)
        or not same(review.get("prospective_plan_review"), approval_binding)
        or not same(review.get("qwen_preparer"), qwen_binding)
        or not same(review.get("qwen_tests"), qwen_tests_binding)
    ):
        raise PreparationError("fresh-DEV preparer review changed")
    false_flags(review, "preparer review")
    return {
        "qwen": compile_module(
            "repeat_pass_reviewed_qwen_preparer", QWEN_PREPARER, qwen_raw
        ),
        "h_articles": h_articles,
        "train": train,
        "train_articles": train_articles,
        "receipt": {
            "plan": plan_binding,
            "prospective_inputs": inputs_binding,
            "prospective_plan_review": approval_binding,
            "preparer": preparer_binding,
            "tests": tests_binding,
            "preparer_review": review_binding,
            "qwen_preparer": qwen_binding,
            "qwen_tests": qwen_tests_binding,
            "accepted_evidence": evidence,
        },
    }


def selection_dependencies(qwen: Any) -> dict[str, Any]:
    paths = qwen.dependency_paths()
    modules = {}
    for name, expected_sha in DEPENDENCY_PINS.items():
        path = Path(paths[name])
        raw, observed = read_regular(path)
        if observed["sha256"] != expected_sha:
            raise PreparationError("selection dependency changed: " + name)
        modules[name] = compile_module("repeat_pass_" + name, path, raw)
    original, dependencies, tokenizers_proof, parquet_proof, accepted_articles = (
        qwen.verified_data_dependencies()
    )
    for name, path in paths.items():
        if read_regular(Path(path))[1]["sha256"] != DEPENDENCY_PINS[name]:
            raise PreparationError("selection dependency changed during verification")
    return {
        "modules": modules,
        "original": original,
        "dependencies": dependencies,
        "tokenizers_proof": tokenizers_proof,
        "parquet_proof": parquet_proof,
        "accepted_articles": accepted_articles,
    }


def select_dev(
    validated: Mapping[str, Any],
    exposed_articles: set[str],
    resolved: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    qwen = validated["qwen"]
    if resolved is None:
        resolved = selection_dependencies(qwen)
    modules = resolved["modules"]
    qwen.SELECTION_SEED = SELECTION_SEED
    modules["coverage_prepare"].SEED = SELECTION_SEED
    proof = modules["coverage_prepare"].reference_quartiles(resolved["original"])
    from transformers import AutoTokenizer

    tokenizers = {
        alias: AutoTokenizer.from_pretrained(
            Path(record["path"]), local_files_only=True, use_fast=True
        )
        for alias, record in resolved["original"]["tokenizers"].items()
    }
    parquet = [
        Path(record["path"])
        for record in resolved["original"]["corpus"]["pin"]["files"]
    ]
    dev = qwen.select_matched_prefix_pools(
        modules["coverage_prepare"],
        split="dev",
        study_split="candidate_validation",
        per_stratum=DEV_PER_STRATUM,
        candidate_pools={1200: DEV_CANDIDATE_POOL, 2400: DEV_CANDIDATE_POOL},
        proof=proof,
        parquet=parquet,
        pin_path=RESULTS / "data-scale-v1/corpus-pin.json",
        mesh_data=modules["mesh_data"],
        rendering=modules["rendering"],
        tokenizers=tokenizers,
        original_prepare=modules["original_prepare"],
        unavailable=exposed_articles,
    )
    return dev, {
        "selection_dependencies": resolved["dependencies"],
        "tokenizers": resolved["tokenizers_proof"],
        "parquet_files": resolved["parquet_proof"],
        "granite_prefix_quartile_matching": proof,
    }


def build_payload(validated: Mapping[str, Any]) -> dict[str, Any]:
    exposed_articles, exposed_cases, exposure_inputs = exposure_inventory()
    resolved = selection_dependencies(validated["qwen"])
    accepted_articles = resolved.get("accepted_articles")
    required_articles = {
        "accepted fit": accepted_articles.get("fit")
        if isinstance(accepted_articles, Mapping)
        else None,
        "accepted generalization": accepted_articles.get("generalization")
        if isinstance(accepted_articles, Mapping)
        else None,
        "accepted extension": accepted_articles.get("extension")
        if isinstance(accepted_articles, Mapping)
        else None,
        "fixed TRAIN960": validated.get("train_articles"),
        "current H cohort": validated.get("h_articles"),
    }
    for label, articles in required_articles.items():
        if not isinstance(articles, set) or not articles or not articles <= exposed_articles:
            raise PreparationError(label + " missing from exposure closure")
    before = set(exposed_articles)
    rows, dependencies = select_dev(validated, exposed_articles, resolved)
    if (
        len(rows) != DEV_CASES
        or len({row.get("id") for row in rows}) != DEV_CASES
        or len({row.get("article_sha256") for row in rows}) != DEV_CASES
        or any(row.get("id") in exposed_cases for row in rows)
        or any(row.get("article_sha256") in before for row in rows)
        or any(
            row.get("split") != "dev"
            or row.get("study_split") != "candidate_validation"
            for row in rows
        )
    ):
        raise PreparationError("fresh DEV identity or exposure contract changed")
    for bucket in BUCKETS:
        for stratum in STRATA:
            if (
                sum(
                    row.get("prefix_bucket") == bucket
                    and row.get("granite_prefix_quantile_stratum") == stratum
                    for row in rows
                )
                != DEV_PER_STRATUM
            ):
                raise PreparationError("fresh DEV balance changed")
    case_ids = [row["id"] for row in rows]
    article_ids = [row["article_sha256"] for row in rows]
    wrong_source: dict[str, str] = {}
    evidence = []
    for bucket in BUCKETS:
        bucket_rows = [row for row in rows if row["prefix_bucket"] == bucket]
        for index, row in enumerate(bucket_rows):
            donor = bucket_rows[(index + 1) % len(bucket_rows)]
            wrong_source[row["id"]] = donor["id"]
            evidence.append(
                {
                    "case_id": row["id"],
                    "case_article_sha256": row["article_sha256"],
                    "donor_case_id": donor["id"],
                    "donor_article_sha256": donor["article_sha256"],
                    "prefix_bucket": bucket,
                    "method": "cyclic_next_within_bucket_in_frozen_dev_order",
                }
            )
    payload = {
        "schema": "qwen-granite-repeat-pass-fresh-dev-preparation/v1",
        "selection_seed": SELECTION_SEED,
        "cases": rows,
        "case_ids": case_ids,
        "case_ids_sha256": canonical(case_ids),
        "article_sha256s": article_ids,
        "article_sha256s_digest": canonical(article_ids),
        "counts": {
            bucket: {stratum: DEV_PER_STRATUM for stratum in STRATA}
            for bucket in BUCKETS
        },
        "wrong_source_ids": wrong_source,
        "wrong_source_evidence": evidence,
        "recorded_exposed_articles": len(before),
        "recorded_exposed_articles_sha256": canonical(sorted(before)),
        "recorded_exposed_cases": len(exposed_cases),
        "recorded_exposed_cases_sha256": canonical(sorted(exposed_cases)),
        "candidate_overlap_with_recorded_exposures": 0,
        "exposure_manifest_inputs": exposure_inputs,
        "exposure_manifest_inputs_sha256": canonical(exposure_inputs),
        "accepted_train_reuse": validated["train"],
        "dependencies": {**dependencies, **validated["receipt"]},
        "selection_outcome_blind": True,
        "availability_only": True,
        "tensor_values_read": False,
        "model_forward_performed": False,
        "gpu_used": False,
        "network_used": False,
        "final_dev_frozen": False,
        **FLAGS,
    }
    payload["payload_sha256"] = canonical(payload)
    return payload


def write_once(path: Path, payload: Mapping[str, Any]) -> None:
    if path != OUTPUT:
        raise PreparationError(f"output must be exactly {OUTPUT}")
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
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
    parser.add_argument("action", choices=("validate", "select"))
    parser.add_argument("--preparer-review", type=Path, required=True)
    parser.add_argument("--preparer-review-sha256", required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    validated = validate_inputs(args.preparer_review, args.preparer_review_sha256)
    if args.action == "validate":
        print(
            json.dumps(
                {
                    "schema": "qwen-granite-repeat-pass-fresh-dev-preflight/v1",
                    "validated": True,
                    "selection_performed": False,
                    "tensor_values_read": False,
                    "model_forward_performed": False,
                    "gpu_used": False,
                    "network_used": False,
                    "receipt": validated["receipt"],
                    **FLAGS,
                },
                sort_keys=True,
            )
        )
        return 0
    payload = build_payload(validated)
    write_once(args.output, payload)
    print(json.dumps({"output": str(args.output), "cases": DEV_CASES}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
