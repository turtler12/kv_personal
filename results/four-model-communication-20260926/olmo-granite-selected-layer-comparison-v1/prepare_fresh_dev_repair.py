"""Repair the metadata-only prospective fresh DEV64 preparation.

The command is CPU and metadata only.  It discovers every recorded article
exposure at execution time, so a Qwen-to-Granite coverage freeze that lands
before this command is automatically excluded.  It never reads tensor files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import types
from typing import Any, Iterable, Mapping, Sequence


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
WORKSPACE = RESULTS.parent.parent
SELECTION_SEED = 2026100304
BUCKETS = ("approximately-256", "approximately-512")
STRATA = ("q1", "q2", "q3", "q4")
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
PLAN_SHA256 = "fba546d39679ced6915100f21d7037bdb4ff262ed8a7a6da7fea135c689442dc"
INPUTS_SHA256 = "9759f83abf7d94e725261ec952a1c1cb3c889092138f02110573f44478028ec2"
ACCEPTANCE_SCHEMA = "olmo-granite-selected-layer-calibration-independent-acceptance/v1"
ACCEPTANCE_VERDICT = "ACCEPT_VALID_TRAIN_ONLY_LAYER_CALIBRATION"
MAP_SCHEMA = "olmo-granite-selected-layer-frozen-mapping/v1"
RESULT_SCHEMA = "olmo-granite-selected-layer-calibration-result/v1"
PHYSICAL_SCHEMA = "olmo-granite-selected-layer-calibration-physical-closure/v1"
PHYSICAL_VERDICT = "PASS_SELECTED_LAYER_CALIBRATION_PHYSICAL_CLOSURE"
CALIBRATION_CONFIG_SHA256 = (
    "a3386a61b9bffd7d87daffdaf46dd8858069d2d1e3d9083fc178160b710f035a"
)
TEXT_SUFFIXES = {".json", ".jsonl"}
TOKENIZER_ALIASES = ("granite", "olmo2", "phi3", "qwen3")
QUARANTINED_LEGACY_RELATIVE_PATHS = (
    Path("layer-correspondence-audit-v2/collection-h100-receipt-v1.json"),
    Path("olmo-granite-coverage-extension-v1/capture-v1/upload-command-v1.json"),
    Path("qwen-granite-adapter-fit-v1/local-render-preflight-v1.json"),
    Path(
        "qwen-phi-selected-layer-comparison-v1/candidate-v3/"
        "remote-preflight-gh200-v1.json"
    ),
    Path(
        "qwen-phi-selected-layer-comparison-v1/candidate-v4/"
        "local-preflight-v1.json"
    ),
)
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
SINGULAR_ARTICLE_KEYS = {
    "article_sha256",
    "case_article_sha256",
    "donor_article_sha256",
    "wrong_source_article_sha256",
    "source_article_sha256",
}
PLURAL_ARTICLE_KEYS = {
    "article_sha256s",
    "candidate_article_sha256s",
    "historical_article_sha256s",
    "exposed_article_sha256s",
    "article_identities",
}
SOURCE_SERIALIZED_LIMIT = 64 << 30
NATIVE_SERIALIZED_LIMIT = 1 << 30
DEV_CANDIDATE_COUNT = 3900
DEV_AVAILABLE_BY_PREFIX_CHARS = {1200: 4126, 2400: 3940}
SELECTION_DEPENDENCY_SHA256 = {
    "selector": "dc75205258feade1dbaa38da88d297ab616c83a7f06cd65d89ac2feae4dc3a8e",
    "original_prepare": "f349d948d0446856be096b4f1aab774c5933efbe75d62ad6b9832cfc7e13ec42",
    "rendering": "267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded",
    "mesh_data": "3894321461ef97b6febf3d3046a5c0beb3d5563f5bfbbf5a57dbec3c5cbb5c40",
    "corpus_pin": "08dadaa3bd40a62da2b2a559fda0de089f2b29a3d3bee536d2306417b93080b4",
    "original_cases": "cbc28bfdf20d7b6b39c4de42dec348c81ed1cb11a2d60d65b66a327eb81c8a3f",
}


class PreparationError(RuntimeError):
    """A prospective selection prerequisite or invariant changed."""


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _regular(path: Path) -> None:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError as error:
        raise PreparationError(f"missing input: {path}") from error
    if path.is_symlink() or not stat.S_ISREG(mode):
        raise PreparationError(f"input is not a regular nonsymlink: {path}")


def read_regular(path: Path) -> tuple[bytes, dict[str, Any]]:
    _regular(path)
    raw = path.read_bytes()
    return raw, {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read_once(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    raw, observed = read_regular(path)
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise PreparationError(f"invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise PreparationError(f"input is not a JSON object: {path}")
    return value, observed


def binding(path: Path) -> dict[str, Any]:
    _, observed = read_regular(path)
    return observed


def parquet_binding(path: Path) -> dict[str, Any]:
    """Hash an accepted HF-cache parquet link with a stable resolved target."""
    try:
        link_before = path.readlink()
    except OSError as error:
        raise PreparationError(f"parquet is not an accepted symlink: {path}") from error
    resolved = path.resolve(strict=True)
    raw, observed = read_regular(resolved)
    if path.readlink() != link_before or path.resolve(strict=True) != resolved:
        raise PreparationError(f"parquet symlink changed during read: {path}")
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": observed["sha256"],
        "resolved_path": str(resolved),
        "symlink_target": str(link_before),
    }


def tokenizer_file_binding(path: Path) -> dict[str, Any]:
    """Bind either a regular tokenizer file or an accepted HF-cache link/blob."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError as error:
        raise PreparationError(f"missing tokenizer file: {path}") from error
    if stat.S_ISREG(mode):
        raw, observed = read_regular(path)
        return {"name": path.name, "bytes": len(raw), "sha256": observed["sha256"]}
    if not stat.S_ISLNK(mode):
        raise PreparationError(f"tokenizer file is not regular or symlink: {path}")
    link_before = path.readlink()
    resolved = path.resolve(strict=True)
    raw, observed = read_regular(resolved)
    if path.readlink() != link_before or path.resolve(strict=True) != resolved:
        raise PreparationError(f"tokenizer symlink changed during read: {path}")
    return {
        "name": path.name,
        "bytes": len(raw),
        "sha256": observed["sha256"],
        "resolved_path": str(resolved),
        "symlink_target": str(link_before),
    }


def same_content(record: Any, observed: Mapping[str, Any]) -> bool:
    return (
        isinstance(record, Mapping)
        and record.get("bytes") == observed["bytes"]
        and record.get("sha256") == observed["sha256"]
    )


def false_flags(record: Mapping[str, Any], label: str) -> None:
    if any(record.get(key) is not expected for key, expected in FLAGS.items()):
        raise PreparationError(f"{label} flags changed")


def validate_provenance(
    plan_approval_path: Path,
    plan_approval_sha256: str,
    code_review_path: Path,
    code_review_sha256: str,
) -> dict[str, Any]:
    plan_binding = binding(HERE / "PLAN.md")
    inputs_binding = binding(HERE / "prospective-inputs-v1.json")
    approval, approval_binding = read_once(plan_approval_path)
    review, review_binding = read_once(code_review_path)
    preparer_binding = binding(Path(__file__))
    tests_binding = binding(HERE / "test_prepare_fresh_dev_repair.py")
    original_preparer_binding = binding(HERE / "prepare_fresh_dev.py")
    original_tests_binding = binding(HERE / "test_prepare_fresh_dev.py")
    original_review_path = HERE / "fresh-dev-preparer-review-v1.json"
    original_review, original_review_binding = read_once(original_review_path)
    failure_path = HERE / "fresh-dev-preparation-failure-v1.json"
    failure, failure_binding = read_once(failure_path)
    quarantine_records = quarantined_legacy_bindings()
    legacy_binding = quarantine_records[0]
    if plan_binding["sha256"] != PLAN_SHA256 or inputs_binding["sha256"] != INPUTS_SHA256:
        raise PreparationError("approved plan or prospective inputs changed")
    if approval_binding["sha256"] != plan_approval_sha256:
        raise PreparationError("prospective plan approval pin changed")
    if (
        approval.get("schema")
        != "olmo-granite-selected-layer-prospective-plan-review/v1"
        or approval.get("verdict") != "APPROVE_FIXED_SELECTED_LAYER_STUDY_PLAN"
        or approval.get("approved") is not True
        or not same_content(approval.get("plan"), plan_binding)
        or not same_content(approval.get("prospective_inputs"), inputs_binding)
    ):
        raise PreparationError("prospective plan approval changed")
    false_flags(approval, "prospective plan approval")
    if review_binding["sha256"] != code_review_sha256:
        raise PreparationError("fresh DEV preparer review pin changed")
    if (
        original_review.get("schema")
        != "olmo-granite-selected-layer-fresh-dev-preparer-review/v1"
        or original_review.get("verdict")
        != "APPROVE_METADATA_ONLY_FRESH_DEV_PREPARER"
        or original_review.get("approved") is not True
        or not same_content(original_review.get("preparer"), original_preparer_binding)
        or not same_content(original_review.get("tests"), original_tests_binding)
    ):
        raise PreparationError("original fresh DEV preparer review changed")
    false_flags(original_review, "original fresh DEV preparer review")
    if (
        failure.get("schema")
        != "olmo-granite-selected-layer-fresh-dev-preparation-failure/v1"
        or failure.get("returncode") != 1
        or failure.get("stage") != "exposure_inventory_before_selection"
        or failure.get("selector_executed") is not False
        or failure.get("candidate_output_exists") is not False
        or failure.get("tensor_values_loaded") != 0
        or failure.get("gpu_used") is not False
        or failure.get("model_forward_performed") is not False
        or not same_content(failure.get("preparer"), original_preparer_binding)
        or not same_content(failure.get("review"), original_review_binding)
        or not same_content(failure.get("invalid_input"), legacy_binding)
    ):
        raise PreparationError("original fresh DEV failure evidence changed")
    false_flags(failure, "original fresh DEV failure evidence")
    expected_keys = {
        "schema", "verdict", "approved", "repair_preparer", "repair_tests",
        "original_preparer", "original_tests", "original_review",
        "preparation_failure", "quarantined_legacy_receipts", "plan",
        "prospective_inputs", "prospective_plan_review", "dependencies",
        "tokenizers", "parquet_files", *FLAGS,
    }
    if (
        set(review) != expected_keys
        or review.get("schema")
        != "olmo-granite-selected-layer-fresh-dev-preparer-repair-review/v1"
        or review.get("verdict")
        != "APPROVE_METADATA_ONLY_FRESH_DEV_PREPARER_REPAIR"
        or review.get("approved") is not True
        or not same_content(review.get("repair_preparer"), preparer_binding)
        or not same_content(review.get("repair_tests"), tests_binding)
        or not same_content(review.get("original_preparer"), original_preparer_binding)
        or not same_content(review.get("original_tests"), original_tests_binding)
        or not same_content(review.get("original_review"), original_review_binding)
        or not same_content(review.get("preparation_failure"), failure_binding)
        or review.get("quarantined_legacy_receipts") != quarantine_records
        or not same_content(review.get("plan"), plan_binding)
        or not same_content(review.get("prospective_inputs"), inputs_binding)
        or not same_content(review.get("prospective_plan_review"), approval_binding)
    ):
        raise PreparationError("fresh DEV preparer was not independently approved")
    dependencies = review.get("dependencies")
    tokenizers = review.get("tokenizers")
    parquet_files = review.get("parquet_files")
    if (
        not isinstance(dependencies, Mapping)
        or set(dependencies) != set(SELECTION_DEPENDENCY_SHA256)
        or any(
            not isinstance(dependencies[name], Mapping)
            or dependencies[name].get("sha256") != expected
            for name, expected in SELECTION_DEPENDENCY_SHA256.items()
        )
        or not isinstance(tokenizers, Mapping)
        or set(tokenizers) != set(TOKENIZER_ALIASES)
        or not isinstance(parquet_files, list)
        or len(parquet_files) != 2
    ):
        raise PreparationError("fresh DEV reviewed selection dependencies changed")
    false_flags(review, "fresh DEV preparer review")
    return {
        "plan": plan_binding,
        "prospective_inputs": inputs_binding,
        "prospective_plan_review": approval_binding,
        "repair_preparer": preparer_binding,
        "repair_tests": tests_binding,
        "original_preparer": original_preparer_binding,
        "original_tests": original_tests_binding,
        "original_review": original_review_binding,
        "preparation_failure": failure_binding,
        "quarantined_legacy_receipts": quarantine_records,
        "code_review": review_binding,
        "code_review_components": {
            key: dict(review[key])
            for key in (
                "repair_preparer", "repair_tests", "original_preparer",
                "original_tests", "original_review", "preparation_failure",
                "plan", "prospective_inputs",
                "prospective_plan_review",
            )
        } | {"quarantined_legacy_receipts": [dict(row) for row in quarantine_records]},
        "reviewed_selection_dependencies": {
            "dependencies": {key: dict(value) for key, value in dependencies.items()},
            "tokenizers": {
                key: dict(value) for key, value in tokenizers.items()
            },
            "parquet_files": [dict(value) for value in parquet_files],
        },
    }


def validate_calibration_gate(
    acceptance_path: Path,
    acceptance_sha256: str,
    result_path: Path,
    result_sha256: str,
    physical_path: Path,
    physical_sha256: str,
    frozen_map_path: Path,
    frozen_map_sha256: str,
) -> dict[str, Any]:
    """Validate exact independently accepted calibration and frozen map bytes."""
    acceptance, acceptance_binding = read_once(acceptance_path)
    result, result_binding = read_once(result_path)
    physical, physical_binding = read_once(physical_path)
    frozen, frozen_binding = read_once(frozen_map_path)
    if acceptance_binding["sha256"] != acceptance_sha256:
        raise PreparationError("calibration acceptance pin changed")
    if result_binding["sha256"] != result_sha256:
        raise PreparationError("calibration result pin changed")
    if physical_binding["sha256"] != physical_sha256:
        raise PreparationError("calibration physical-closure pin changed")
    if frozen_binding["sha256"] != frozen_map_sha256:
        raise PreparationError("frozen mapping pin changed")
    if (
        acceptance.get("schema") != ACCEPTANCE_SCHEMA
        or acceptance.get("verdict") != ACCEPTANCE_VERDICT
        or acceptance.get("approved") is not True
        or acceptance.get("config_sha256") != CALIBRATION_CONFIG_SHA256
        or not same_content(acceptance.get("result"), result_binding)
        or not same_content(acceptance.get("physical_closure"), physical_binding)
    ):
        raise PreparationError("calibration was not independently accepted")
    false_flags(acceptance, "calibration acceptance")
    if (
        result.get("schema") != RESULT_SCHEMA
        or result.get("config_sha256") != CALIBRATION_CONFIG_SHA256
        or result.get("cases") != 128
        or result.get("target_prefix_forwards") != 128
        or result.get("suffix_forwards") != 0
        or result.get("tensor_files_created") != 0
        or result.get("training_performed") is not False
        or result.get("dev_evaluation_performed") is not False
    ):
        raise PreparationError("calibration result schema changed")
    if not same_content(result.get("frozen_mapping"), frozen_binding):
        raise PreparationError("calibration result does not bind the frozen mapping")
    false_flags(result, "calibration result")
    if (
        physical.get("schema") != PHYSICAL_SCHEMA
        or physical.get("verdict") != PHYSICAL_VERDICT
        or not same_content(physical.get("result"), result_binding)
        or physical.get("config", {}).get("sha256") != CALIBRATION_CONFIG_SHA256
        or physical.get("source_files_statted") != 128
        or physical.get("historical_source_files_rehashed") != 0
        or physical.get("historical_tensor_files_rehashed") != 0
        or physical.get("tensor_files_created") != 0
        or physical.get("strict_zero_cleanup") is not True
        or physical.get("contains_tensors") is not False
    ):
        raise PreparationError("calibration physical closure changed")
    false_flags(physical, "calibration physical closure")
    if frozen.get("schema") != MAP_SCHEMA:
        raise PreparationError("frozen mapping schema changed")
    false_flags(frozen, "frozen mapping")
    mapping = frozen.get("mapping")
    if not isinstance(mapping, Mapping):
        raise PreparationError("primary mapping is missing")
    values = mapping.get("source_by_target")
    if (
        not isinstance(values, list)
        or len(values) != 40
        or any(type(value) is not int or not 0 <= value < 32 for value in values)
        or values != sorted(values)
        or mapping.get("source_layers") != 32
        or mapping.get("target_layers") != 40
        or mapping.get("strategy") != "monotone_maximum_sum"
        or mapping.get("train_documents") != 32
    ):
        raise PreparationError("frozen primary mapping changed")
    return {
        "acceptance": acceptance_binding,
        "result": result_binding,
        "physical_closure": physical_binding,
        "frozen_mapping": frozen_binding,
        "primary_monotone": values,
        "primary_monotone_sha256": canonical(values),
    }


def load_module_bytes(path: Path, name: str, raw: bytes) -> Any:
    """Import already verified bytes so helper semantics match the reviewed hash."""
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


def selection_paths(results: Path = RESULTS) -> dict[str, Path]:
    original_root = results / "phi-granite-natural-pilot-v1"
    return {
        "selector": results / "phi-granite-pure-kl-coverage-v1/prepare_data.py",
        "original_prepare": original_root / "prepare_data.py",
        "rendering": original_root / "mesh_rendering.py",
        "mesh_data": WORKSPACE / "research/router/research/real_kv_transfer/mesh_data.py",
        "corpus_pin": results / "data-scale-v1/corpus-pin.json",
        "original_cases": original_root / "cases-v1.json",
    }


def verify_selection_dependencies(
    provenance: Mapping[str, Any], results: Path = RESULTS
) -> tuple[dict[str, Any], dict[str, bytes], dict[str, Any]]:
    reviewed = provenance.get("reviewed_selection_dependencies")
    if not isinstance(reviewed, Mapping):
        raise PreparationError("reviewed selection dependency closure is missing")
    expected_dependencies = reviewed.get("dependencies")
    expected_tokenizers = reviewed.get("tokenizers")
    expected_parquet = reviewed.get("parquet_files")
    if (
        not isinstance(expected_dependencies, Mapping)
        or not isinstance(expected_tokenizers, Mapping)
        or not isinstance(expected_parquet, list)
    ):
        raise PreparationError("reviewed selection dependency closure changed")
    paths = selection_paths(results)
    raw_assets: dict[str, bytes] = {}
    observed_dependencies: dict[str, Any] = {}
    for name, path in paths.items():
        raw, observed = read_regular(path)
        expected = expected_dependencies.get(name)
        if (
            not isinstance(expected, Mapping)
            or Path(str(expected.get("path"))).resolve() != path.resolve()
            or not same_content(expected, observed)
            or observed["sha256"] != SELECTION_DEPENDENCY_SHA256[name]
        ):
            raise PreparationError(f"reviewed selection dependency changed: {name}")
        raw_assets[name] = raw
        observed_dependencies[name] = observed
    try:
        original = json.loads(raw_assets["original_cases"])
        corpus_pin = json.loads(raw_assets["corpus_pin"])
    except json.JSONDecodeError as error:
        raise PreparationError("accepted corpus metadata is invalid") from error
    if not isinstance(original, Mapping) or not isinstance(corpus_pin, Mapping):
        raise PreparationError("accepted corpus metadata changed")
    if original.get("corpus", {}).get("pin") != corpus_pin:
        raise PreparationError("corpus pin differs from accepted original cases")
    accepted_tokenizers = original.get("tokenizers")
    if not isinstance(accepted_tokenizers, Mapping):
        raise PreparationError("accepted tokenizer inventory is missing")
    observed_tokenizers: dict[str, Any] = {}
    for alias in TOKENIZER_ALIASES:
        expected = expected_tokenizers.get(alias)
        accepted = accepted_tokenizers.get(alias)
        if expected != accepted or not isinstance(expected, Mapping):
            raise PreparationError(f"reviewed tokenizer inventory changed: {alias}")
        root = Path(str(expected.get("path")))
        files = expected.get("files")
        if not isinstance(files, list):
            raise PreparationError(f"reviewed tokenizer files changed: {alias}")
        observed_files = []
        for record in files:
            if not isinstance(record, Mapping):
                raise PreparationError(f"reviewed tokenizer row changed: {alias}")
            path = root / str(record.get("name"))
            observed = tokenizer_file_binding(path)
            if (
                observed["bytes"] != record.get("bytes")
                or observed["sha256"] != record.get("sha256")
            ):
                raise PreparationError(f"tokenizer pin changed: {alias}/{path.name}")
            observed_files.append(observed)
        observed_tokenizers[alias] = {"path": str(root), "files": observed_files}
    accepted_parquet = corpus_pin.get("files")
    if expected_parquet != accepted_parquet:
        raise PreparationError("reviewed parquet inventory changed")
    observed_parquet = []
    for record in expected_parquet:
        if not isinstance(record, Mapping):
            raise PreparationError("reviewed parquet row changed")
        observed = parquet_binding(Path(str(record.get("path"))))
        if not same_content(record, observed):
            raise PreparationError("corpus parquet pin changed")
        observed_parquet.append(observed)
    closure = {
        "dependencies": observed_dependencies,
        "tokenizers": observed_tokenizers,
        "parquet_files": observed_parquet,
    }
    return dict(original), raw_assets, closure


def verify_dependency_bracket(before: Mapping[str, Any]) -> None:
    for name, record in before["dependencies"].items():
        if binding(Path(record["path"])) != record:
            raise PreparationError(f"selection dependency changed during use: {name}")
    for alias, tokenizer in before["tokenizers"].items():
        root = Path(tokenizer["path"])
        for record in tokenizer["files"]:
            observed = tokenizer_file_binding(root / record["name"])
            if observed != record:
                raise PreparationError(f"tokenizer changed during use: {alias}/{record['name']}")
    for record in before["parquet_files"]:
        if parquet_binding(Path(record["path"])) != record:
            raise PreparationError("corpus parquet changed during use")


def verify_candidate_availability(
    mesh_data: Any,
    *,
    parquet_paths: Sequence[Path],
    pin_path: Path,
) -> dict[str, Any]:
    """Replay the exact pinned DEV pool count without freezing any cohort."""
    observed: dict[str, int] = {}
    for prefix_chars, expected in DEV_AVAILABLE_BY_PREFIX_CHARS.items():
        try:
            mesh_data.load_wikitext_cases(
                parquet_paths,
                split="dev",
                count=5000,
                seed=SELECTION_SEED,
                prefix_chars=prefix_chars,
                continuation_chars=2500,
                pin_path=pin_path,
            )
        except ValueError as error:
            match = re.fullmatch(
                r"requested 5000 unique dev articles, found ([0-9]+)", str(error)
            )
            if match is None:
                raise PreparationError("DEV candidate availability preflight changed") from error
            count = int(match.group(1))
        else:
            raise PreparationError("DEV candidate pool unexpectedly reached 5000")
        if count != expected or count < DEV_CANDIDATE_COUNT:
            raise PreparationError("DEV candidate availability changed")
        observed[str(prefix_chars)] = count
    return {
        "schema": "olmo-granite-selected-layer-dev-availability-preflight/v1",
        "split": "dev",
        "seed": SELECTION_SEED,
        "continuation_chars": 2500,
        "requested_for_selection_per_bucket": DEV_CANDIDATE_COUNT,
        "eligible_by_prefix_chars": observed,
        "cohort_selected": False,
        **FLAGS,
    }


def _article(value: Any) -> str | None:
    if (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    ):
        return value
    return None


def article_identities(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key in SINGULAR_ARTICLE_KEYS:
                observed = _article(child)
                if observed is not None:
                    found.add(observed)
            elif (
                key in PLURAL_ARTICLE_KEYS or key.endswith("article_sha256s")
            ) and isinstance(child, list):
                found.update(
                    observed
                    for item in child
                    if (observed := _article(item)) is not None
                )
            elif isinstance(child, (Mapping, list)):
                found.update(article_identities(child))
    elif isinstance(value, list):
        for child in value:
            if isinstance(child, (Mapping, list)):
                found.update(article_identities(child))
    return found


def identities_from_raw(path: Path, raw: bytes) -> set[str]:
    try:
        if path.suffix.lower() == ".jsonl":
            found: set[str] = set()
            for number, line in enumerate(raw.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as error:
                    raise PreparationError(f"invalid JSONL {path}:{number}") from error
                found.update(article_identities(value))
            return found
        return article_identities(json.loads(raw))
    except json.JSONDecodeError as error:
        raise PreparationError(f"invalid JSON exposure input: {path}") from error
    except UnicodeError as error:
        raise PreparationError(f"undecodable exposure input: {path}") from error


def quarantined_legacy_bindings(results: Path = RESULTS) -> list[dict[str, Any]]:
    """Return the exhaustive reviewed empty legacy parse exceptions."""
    records = []
    for relative in QUARANTINED_LEGACY_RELATIVE_PATHS:
        path = results / relative
        raw, observed = read_regular(path)
        if raw != b"" or observed["sha256"] != EMPTY_SHA256:
            raise PreparationError(f"quarantined legacy receipt changed: {relative}")
        records.append(
            {
                **observed,
                "reason": "historical_zero_byte_metadata_placeholder",
            }
        )
    return records


def exposure_inventory(
    results: Path = RESULTS, current: Path = HERE
) -> tuple[set[str], list[dict[str, Any]]]:
    """Discover all recorded article identities, including current-study inputs."""
    articles: set[str] = set()
    inputs: list[dict[str, Any]] = []
    quarantined = {
        Path(row["path"]): row for row in quarantined_legacy_bindings(results)
    }
    _ = current  # Retained for call compatibility; current-study evidence is exposure too.
    for path in sorted(results.rglob("*")):
        if (
            not path.is_file()
            or path.is_symlink()
            or path.suffix.lower() not in TEXT_SUFFIXES
        ):
            continue
        try:
            raw, observed = read_regular(path)
        except OSError as error:
            raise PreparationError(f"cannot read exposure input: {path}") from error
        quarantine = quarantined.get(Path(observed["path"]))
        if quarantine is not None:
            if observed["bytes"] != 0 or observed["sha256"] != EMPTY_SHA256:
                raise PreparationError("quarantined legacy receipt changed during scan")
            inputs.append(
                {
                    **quarantine,
                    "article_count": 0,
                    "parse_status": "quarantined_exact_zero_byte_legacy",
                }
            )
            continue
        found = identities_from_raw(path, raw)
        if found:
            articles.update(found)
            inputs.append(
                {
                    **observed,
                    "article_count": len(found),
                }
            )
    if not articles or not inputs:
        raise PreparationError("recorded exposure inventory is empty")
    return articles, inputs


def deterministic_order(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in sorted(
            rows,
            key=lambda row: (
                hashlib.sha256(
                    f"{SELECTION_SEED}:fresh-dev-order:{row['id']}".encode()
                ).hexdigest(),
                str(row["id"]),
            ),
        )
    ]


def wrong_source(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    donors: dict[str, str] = {}
    evidence: list[dict[str, Any]] = []
    for bucket in BUCKETS:
        group = [row for row in rows if row.get("prefix_bucket") == bucket]
        if len(group) != 32:
            raise PreparationError(f"DEV bucket count changed: {bucket}")
        for index, row in enumerate(group):
            donor = group[(index + 1) % len(group)]
            if row["id"] == donor["id"] or row["article_sha256"] == donor["article_sha256"]:
                raise PreparationError("wrong-source derangement is not article-disjoint")
            donors[str(row["id"])] = str(donor["id"])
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
    evidence_by_id = {row["case_id"]: row for row in evidence}
    return donors, [evidence_by_id[str(row["id"])] for row in rows]


def validate_cases(rows: Sequence[Mapping[str, Any]], exposed: set[str]) -> None:
    if len(rows) != 64:
        raise PreparationError("fresh DEV case count changed")
    ids = [row.get("id") for row in rows]
    articles = [row.get("article_sha256") for row in rows]
    if len(set(ids)) != 64 or len(set(articles)) != 64:
        raise PreparationError("fresh DEV cases or articles are not unique")
    if any(article in exposed for article in articles):
        raise PreparationError("fresh DEV overlaps recorded article exposure")
    if any(
        row.get("split") != "dev"
        or row.get("study_split") != "candidate_validation"
        for row in rows
    ):
        raise PreparationError("fresh DEV split labels changed")
    for bucket in BUCKETS:
        for stratum in STRATA:
            count = sum(
                row.get("prefix_bucket") == bucket
                and row.get("granite_prefix_quantile_stratum") == stratum
                for row in rows
            )
            if count != 8:
                raise PreparationError(f"fresh DEV balance changed: {bucket}/{stratum}")
    for row in rows:
        render_checks = row.get("render_checks")
        if not isinstance(render_checks, Mapping) or set(render_checks) != set(
            TOKENIZER_ALIASES
        ):
            raise PreparationError("fresh DEV four-model rendering metadata changed")
        olmo = row.get("render_checks", {}).get("olmo2", {})
        granite = row.get("render_checks", {}).get("granite", {})
        if (
            type(olmo.get("prefix_tokens")) is not int
            or olmo["prefix_tokens"] <= 0
            or type(granite.get("prefix_tokens")) is not int
            or granite["prefix_tokens"] <= 0
        ):
            raise PreparationError("fresh DEV rendering metadata changed")


def tensor_budget(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    source_tokens = sum(int(row["render_checks"]["olmo2"]["prefix_tokens"]) for row in rows)
    source_raw = source_tokens * 32 * 8192 * 4
    native_raw = 64 * 64 * 49159 * 4
    source_serialized = math.ceil(source_raw * 1.10) + 64 * (2 << 20)
    native_serialized = math.ceil(native_raw * 1.10) + 64 * (2 << 20)
    if source_serialized > SOURCE_SERIALIZED_LIMIT:
        raise PreparationError("fresh DEV source tensor projection exceeds approved cap")
    if native_serialized > NATIVE_SERIALIZED_LIMIT:
        raise PreparationError("native-reference tensor projection exceeds approved cap")
    return {
        "source_capture_files": 64,
        "source_layers": 32,
        "source_width": 8192,
        "source_prefix_tokens": source_tokens,
        "source_capture_raw_bytes": source_raw,
        "source_capture_serialized_bytes_upper_bound": source_serialized,
        "source_capture_serialized_bytes_maximum": SOURCE_SERIALIZED_LIMIT,
        "native_reference_files": 64,
        "native_reference_shape": [1, 64, 49159],
        "native_reference_raw_bytes": native_raw,
        "native_reference_serialized_bytes_upper_bound": native_serialized,
        "native_reference_bytes_maximum": NATIVE_SERIALIZED_LIMIT,
        "planned_tensor_files_to_stat": 128,
        "historical_tensor_files_hashed": 0,
        "tensor_values_loaded": 0,
    }


def build_payload(
    rows: Sequence[Mapping[str, Any]],
    *,
    exposed: set[str],
    exposure_inputs: Sequence[Mapping[str, Any]],
    quartile_proof: Mapping[str, Any],
    calibration: Mapping[str, Any],
    dependencies: Mapping[str, Any],
) -> dict[str, Any]:
    ordered = deterministic_order(rows)
    validate_cases(ordered, exposed)
    wrong, evidence = wrong_source(ordered)
    payload: dict[str, Any] = {
        "schema": "olmo-granite-selected-layer-fresh-dev-preparation/v1",
        "selection_seed": SELECTION_SEED,
        "cases": ordered,
        "case_ids": [row["id"] for row in ordered],
        "case_ids_sha256": canonical([row["id"] for row in ordered]),
        "article_sha256s": [row["article_sha256"] for row in ordered],
        "article_sha256s_digest": canonical([row["article_sha256"] for row in ordered]),
        "counts": {
            bucket: {
                stratum: sum(
                    row["prefix_bucket"] == bucket
                    and row["granite_prefix_quantile_stratum"] == stratum
                    for row in ordered
                )
                for stratum in STRATA
            }
            for bucket in BUCKETS
        },
        "granite_prefix_quartile_matching": dict(quartile_proof),
        "wrong_source_ids": wrong,
        "wrong_source_evidence": evidence,
        "recorded_exposed_articles": len(exposed),
        "recorded_exposed_articles_sha256": canonical(sorted(exposed)),
        "exposure_manifest_inputs": [dict(row) for row in exposure_inputs],
        "candidate_overlap_with_recorded_exposures": 0,
        "calibration": dict(calibration),
        "dependencies": dict(dependencies),
        "tensor_budget": tensor_budget(ordered),
        "selection_order_algorithm": (
            "sha256('2026100304:fresh-dev-order:'+case_id), then case_id"
        ),
        "wrong_source_algorithm": "cyclic_next_within_bucket_in_frozen_dev_order",
        "selection_outcome_blind": True,
        "availability_only": True,
        "model_forward_performed": False,
        "gpu_used": False,
        "network_used": False,
        "tensor_file_read": False,
        "source_or_native_values_loaded": False,
        "final_dev_frozen": False,
        **FLAGS,
    }
    payload["payload_sha256"] = canonical(payload)
    return payload


def prepare(
    *,
    calibration: Mapping[str, Any],
    provenance: Mapping[str, Any],
    results: Path = RESULTS,
    current: Path = HERE,
    selected_rows: Sequence[Mapping[str, Any]] | None = None,
    exposure_override: tuple[set[str], Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run established CPU selection after a caller has validated calibration."""
    paths = selection_paths(results)
    original, raw_assets, selection_closure = verify_selection_dependencies(
        provenance, results
    )
    exposed, exposure_inputs = (
        exposure_override
        if exposure_override is not None
        else exposure_inventory(results, current)
    )
    selector = load_module_bytes(
        paths["selector"], "selected_layer_fresh_dev_selector", raw_assets["selector"]
    )
    proof = selector.reference_quartiles(original)
    if selected_rows is None:
        original_prepare = load_module_bytes(
            paths["original_prepare"],
            "selected_layer_fresh_dev_original",
            raw_assets["original_prepare"],
        )
        rendering = load_module_bytes(
            paths["rendering"],
            "selected_layer_fresh_dev_rendering",
            raw_assets["rendering"],
        )
        mesh = load_module_bytes(
            paths["mesh_data"],
            "selected_layer_fresh_dev_mesh",
            raw_assets["mesh_data"],
        )
        from transformers import AutoTokenizer

        parquet_paths = [
            Path(row["path"]) for row in selection_closure["parquet_files"]
        ]
        availability = verify_candidate_availability(
            mesh, parquet_paths=parquet_paths, pin_path=paths["corpus_pin"]
        )

        tokenizers = {
            alias: AutoTokenizer.from_pretrained(
                original["tokenizers"][alias]["path"],
                local_files_only=True,
                use_fast=True,
            )
            for alias in TOKENIZER_ALIASES
        }
        selector.SEED = SELECTION_SEED
        selected = selector.select_matched(
            split="dev",
            study_split="candidate_validation",
            per_stratum=8,
            candidate_count=DEV_CANDIDATE_COUNT,
            proof=proof,
            parquet_paths=parquet_paths,
            pin_path=paths["corpus_pin"],
            mesh_data=mesh,
            rendering=rendering,
            tokenizers=tokenizers,
            original_prepare=original_prepare,
            unavailable=set(exposed),
        )
    else:
        selected = [dict(row) for row in selected_rows]
        availability = {
            "schema": "olmo-granite-selected-layer-dev-availability-preflight/v1",
            "synthetic_test_only": True,
            "cohort_selected": False,
            **FLAGS,
        }
    verify_dependency_bracket(selection_closure)
    dependencies = {
        "selection_dependency_closure": selection_closure,
        "candidate_availability": availability,
        **json.loads(json.dumps(provenance, sort_keys=True, allow_nan=False)),
    }
    return build_payload(
        selected,
        exposed=exposed,
        exposure_inputs=exposure_inputs,
        quartile_proof=proof,
        calibration=calibration,
        dependencies=dependencies,
    )


def write_once(path: Path, payload: Mapping[str, Any]) -> None:
    serialized = (
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    parsed = json.loads(serialized)
    if parsed != payload:
        raise PreparationError("serialized fresh DEV payload changed")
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
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-acceptance", type=Path, required=True)
    parser.add_argument("--calibration-acceptance-sha256", required=True)
    parser.add_argument("--calibration-result", type=Path, required=True)
    parser.add_argument("--calibration-result-sha256", required=True)
    parser.add_argument("--calibration-physical-closure", type=Path, required=True)
    parser.add_argument("--calibration-physical-closure-sha256", required=True)
    parser.add_argument("--frozen-map", type=Path, required=True)
    parser.add_argument("--frozen-map-sha256", required=True)
    parser.add_argument("--plan-approval", type=Path, required=True)
    parser.add_argument("--plan-approval-sha256", required=True)
    parser.add_argument("--code-review", type=Path, required=True)
    parser.add_argument("--code-review-sha256", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    calibration = validate_calibration_gate(
        args.calibration_acceptance,
        args.calibration_acceptance_sha256,
        args.calibration_result,
        args.calibration_result_sha256,
        args.calibration_physical_closure,
        args.calibration_physical_closure_sha256,
        args.frozen_map,
        args.frozen_map_sha256,
    )
    provenance = validate_provenance(
        args.plan_approval,
        args.plan_approval_sha256,
        args.code_review,
        args.code_review_sha256,
    )
    if args.validate_only:
        print(
            json.dumps(
                {
                    "validated": True,
                    "calibration": calibration,
                    "provenance": provenance,
                },
                sort_keys=True,
            )
        )
        return 0
    if args.output is None:
        parser.error("--output is required unless --validate-only is set")
    payload = prepare(calibration=calibration, provenance=provenance)
    write_once(args.output, payload)
    print(json.dumps({"output": str(args.output), "cases": 64}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
