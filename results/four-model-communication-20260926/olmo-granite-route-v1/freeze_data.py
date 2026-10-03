"""Freeze the preselected OLMo2-to-Granite route cohort after fit acceptance.

This command never selects cases.  It validates and copies the exact historical
TRAIN order and the exact outcome-blind candidate order frozen by the data
audit.  No output directory is created until the independent positive-fit gate
and every immutable input binding have passed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
from typing import Any, Callable, Mapping, Sequence


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
TRAIN_DATA = (
    RESULTS
    / "phi-granite-selected-layer-comparison-v1"
    / "admission-retry-v1"
    / "upload-v1"
    / "cases-v1.json"
)
AUDIT = (
    RESULTS
    / "olmo-granite-source-capacity-v1"
    / "next-data-audit-v1"
    / "candidate-selection-audit-v1.json"
)
EXPOSURE = (
    RESULTS
    / "olmo-granite-source-capacity-v1"
    / "next-data-audit-v1"
    / "exposure-closure-v1"
    / "exposure-closure-v1.json"
)
EXPOSURE_REVIEW = EXPOSURE.with_name("independent-review-v1.json")
RENDERING = RESULTS / "phi-granite-natural-pilot-v1" / "mesh_rendering.py"

TRAIN_DATA_SHA256 = "4a7dec2fd5f1fc533b451fc86745c763a4c7f456cd18c6407edafe3f4c66d54b"
AUDIT_SHA256 = "52154a2ee4a36072bceedd7e70b0d2bf48cd346e9215c87b868983d1d59862ce"
EXPOSURE_SHA256 = "751de5416737a9979cf0bf23a01d985323414f28b788959aee0b370133bf466e"
EXPOSURE_REVIEW_SHA256 = "59f78a0c4115e2dcb65dc6a77bcaee77571f059ea90e35356360ce529c5ba217"
FIT_ACCEPTANCE_SCHEMA = "olmo-granite-adapter-fit-independent-acceptance/v1"
FIT_ACCEPTANCE_VERDICT = "ACCEPT_VALID_BOUNDED_TRAIN_FIT"
# Replaced once the independent acceptance is immutable.  Keeping this closed
# prevents a caller from blessing an arbitrary acceptance with its own hash.
FIT_ACCEPTANCE_SHA256 = "e1327b930c8384630334c6af373e79be013fd3c4939305ba4500c43bb9b45f7f"
POSITIVE_FIT = {"FIT_IMPROVED", "FIT_AT_NUMERICAL_FLOOR"}
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
ALIASES = ("olmo2", "granite")
BUCKETS = ("approximately-256", "approximately-512")
STRATA = ("q1", "q2", "q3", "q4")


class FreezeError(RuntimeError):
    """A prospective route-data binding or invariant changed."""


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise FreezeError(f"{path} is not a JSON object")
    return value


def require_binding(path: Path, expected: str) -> dict[str, Any]:
    observed = binding(path)
    if observed["sha256"] != expected:
        raise FreezeError(f"immutable input changed: {path}")
    return observed


def validate_local_evidence_binding(
    record: Mapping[str, Any], *, base: Path, name: str
) -> tuple[Path, dict[str, Any]]:
    if not all(key in record for key in ("path", "bytes", "sha256")):
        raise FreezeError(f"fit acceptance {name} binding is incomplete")
    raw_path = Path(str(record["path"]))
    path = raw_path if raw_path.is_absolute() else base / raw_path
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError as error:
        raise FreezeError(f"fit acceptance {name} evidence is missing") from error
    if path.is_symlink() or not stat.S_ISREG(mode):
        raise FreezeError(f"fit acceptance {name} evidence is not a regular nonsymlink")
    observed = binding(path)
    if observed["bytes"] != record["bytes"] or observed["sha256"] != record["sha256"]:
        raise FreezeError(f"fit acceptance {name} evidence binding changed")
    return path, observed


def validate_fit_gate(
    acceptance_path: Path,
    acceptance_sha256: str,
    config_path: Path,
    config_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    if FIT_ACCEPTANCE_SHA256 == "NOT_FROZEN":
        raise FreezeError("independent fit acceptance pin is not frozen")
    if acceptance_sha256 != FIT_ACCEPTANCE_SHA256:
        raise FreezeError("independent fit acceptance pin changed")
    acceptance_binding = require_binding(acceptance_path, acceptance_sha256)
    config_binding = require_binding(config_path, config_sha256)
    acceptance = read_json(acceptance_path)
    config = read_json(config_path)
    if acceptance.get("schema") != FIT_ACCEPTANCE_SCHEMA:
        raise FreezeError("fit acceptance schema changed")
    if acceptance.get("verdict") != FIT_ACCEPTANCE_VERDICT:
        raise FreezeError("fit was not independently accepted as positive")
    if acceptance.get("classification") not in POSITIVE_FIT:
        raise FreezeError("fit classification is not prospectively positive")
    if config.get("schema") != "olmo-granite-adapter-fit-config/v1":
        raise FreezeError("fit config schema changed")
    if acceptance.get("approved") is not True:
        raise FreezeError("fit acceptance is not approved")
    if acceptance.get("config_sha256") != config_binding["sha256"]:
        raise FreezeError("fit acceptance does not bind the exact fit config")
    result_record = acceptance.get("result")
    physical_record = acceptance.get("physical_closure")
    if not isinstance(result_record, Mapping) or not isinstance(physical_record, Mapping):
        raise FreezeError("fit acceptance evidence bindings are incomplete")
    result_path, result_binding = validate_local_evidence_binding(
        result_record, base=acceptance_path.parent, name="result"
    )
    physical_path, physical_binding = validate_local_evidence_binding(
        physical_record, base=acceptance_path.parent, name="physical_closure"
    )
    result = read_json(result_path)
    physical = read_json(physical_path)
    if result.get("schema") != "olmo-granite-adapter-fit-result/v1":
        raise FreezeError("accepted fit result schema changed")
    if result.get("config_sha256") != config_binding["sha256"]:
        raise FreezeError("accepted fit result config changed")
    result_gate = result.get("fit_gate")
    if not isinstance(result_gate, Mapping):
        raise FreezeError("accepted fit result gate is missing")
    if result_gate.get("passed") is not True or result_gate.get("classification") not in POSITIVE_FIT:
        raise FreezeError("accepted fit result gate is not positive")
    if result_gate.get("classification") != acceptance.get("classification"):
        raise FreezeError("acceptance/result fit classification changed")
    if physical.get("schema") != "olmo-granite-adapter-fit-physical-closure/v1":
        raise FreezeError("fit physical closure schema changed")
    if physical.get("verdict") != "PASS_ADAPTER_FIT_PHYSICAL_CLOSURE":
        raise FreezeError("fit physical closure did not pass")
    if physical.get("classification") != acceptance.get("classification"):
        raise FreezeError("acceptance/physical fit classification changed")
    physical_config = physical.get("config")
    physical_result = physical.get("result")
    if not isinstance(physical_config, Mapping) or not isinstance(physical_result, Mapping):
        raise FreezeError("fit physical closure evidence is incomplete")
    if (
        physical_config.get("bytes") != config_binding["bytes"]
        or physical_config.get("sha256") != config_binding["sha256"]
    ):
        raise FreezeError("fit physical closure config changed")
    if (
        physical_result.get("bytes") != result_binding["bytes"]
        or physical_result.get("sha256") != result_binding["sha256"]
    ):
        raise FreezeError("fit physical closure result changed")
    for key, expected in FLAGS.items():
        for label, record in (
            ("acceptance", acceptance),
            ("result", result),
            ("physical closure", physical),
        ):
            if record.get(key) is not expected:
                raise FreezeError(f"fit {label} {key} changed")
    return acceptance, config, acceptance_binding, config_binding


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise FreezeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    return module


def _ids_summary(ids: Sequence[int]) -> dict[str, Any]:
    values = [int(value) for value in ids]
    return {"count": len(values), "sha256": canonical(values)}


def _render_summary(rendered: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "prefix_ids": _ids_summary(rendered["prefix_ids"]),
        "continuation_ids": _ids_summary(rendered["continuation_ids"]),
        "target_ids": _ids_summary(rendered["target_ids"]),
        "prefix_tokens": int(rendered["prefix_tokens"]),
        "total_tokens_through_targets": int(rendered["prefix_tokens"])
        + len(rendered["continuation_ids"]),
        "split_character": int(rendered["split_character"]),
        "prefix_sha256": str(rendered["prefix_sha256"]),
        "continuation_sha256": str(rendered["continuation_sha256"]),
    }


def validate_renders(rows: Sequence[Mapping[str, Any]], train: Mapping[str, Any]) -> None:
    from transformers import AutoTokenizer

    rendering = _load_module(RENDERING, "olmo_granite_route_rendering")
    tokenizers = {
        alias: AutoTokenizer.from_pretrained(
            train["tokenizers"][alias]["path"], local_files_only=True, use_fast=True
        )
        for alias in ALIASES
    }
    for row in rows:
        for alias in ALIASES:
            observed = _render_summary(
                rendering.render_natural(tokenizers[alias], row, scored_tokens=64)
            )
            if observed != row["render_checks"][alias]:
                raise FreezeError(f"render changed for {row['id']}:{alias}")


def validate_fixed_inputs(
    train: Mapping[str, Any],
    audit: Mapping[str, Any],
    exposure: Mapping[str, Any],
    review: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if train.get("schema") != "phi-granite-selected-layer-comparison-cases/v1":
        raise FreezeError("TRAIN data schema changed")
    all_rows = train.get("cases")
    if not isinstance(all_rows, list) or len(all_rows) != 2112:
        raise FreezeError("frozen 2112-case inventory changed")
    by_id = {str(row["id"]): row for row in all_rows}
    if len(by_id) != 2112:
        raise FreezeError("frozen case IDs are not unique")
    order = train.get("training_order")
    if not isinstance(order, list) or len(order) != 2048:
        raise FreezeError("TRAIN order changed")
    if canonical(order) != train.get("training_order_sha256"):
        raise FreezeError("TRAIN order digest changed")
    ordered_train: list[dict[str, Any]] = []
    for expected_step, item in enumerate(order, 1):
        if int(item.get("step", -1)) != expected_step or int(item.get("epoch", -1)) != 1:
            raise FreezeError("TRAIN order step/epoch changed")
        row = by_id.get(str(item.get("case_id")))
        if row is None or row.get("split") != "train" or row.get("study_split") != "training":
            raise FreezeError("TRAIN order references a non-TRAIN row")
        ordered_train.append(dict(row))
    if len({row["id"] for row in ordered_train}) != 2048:
        raise FreezeError("TRAIN order is not a 2048-case permutation")
    initialization_ids = train.get("initialization_ids")
    if not isinstance(initialization_ids, list) or len(initialization_ids) != 16:
        raise FreezeError("initialization cohort changed")
    if len(set(initialization_ids)) != 16 or not set(initialization_ids) <= set(by_id):
        raise FreezeError("initialization cohort is not a unique TRAIN subset")
    if any(by_id[case_id].get("study_split") != "training" for case_id in initialization_ids):
        raise FreezeError("initialization cohort references a non-TRAIN row")
    if canonical(initialization_ids) != train.get("initialization_ids_sha256"):
        raise FreezeError("initialization cohort digest changed")

    if audit.get("schema") != "olmo-granite-next-dev-candidate-selection-audit/v1":
        raise FreezeError("candidate audit schema changed")
    candidates = audit.get("candidate_cases")
    if not isinstance(candidates, list) or len(candidates) != 64:
        raise FreezeError("candidate audit no longer contains 64 rows")
    candidate_rows = [dict(row) for row in candidates]
    candidate_ids = [str(row["id"]) for row in candidate_rows]
    articles = [str(row["article_sha256"]) for row in candidate_rows]
    if canonical(candidate_ids) != audit.get("candidate_case_ids_sha256"):
        raise FreezeError("candidate order changed")
    if canonical(articles) != audit.get("candidate_article_list_sha256"):
        raise FreezeError("candidate article order changed")
    if len(set(candidate_ids)) != 64 or len(set(articles)) != 64:
        raise FreezeError("candidate IDs/articles are not unique")
    counts = {
        bucket: {
            label: sum(
                row.get("prefix_bucket") == bucket
                and row.get("granite_prefix_quantile_stratum") == label
                for row in candidate_rows
            )
            for label in STRATA
        }
        for bucket in BUCKETS
    }
    if counts != audit.get("counts") or any(
        count != 8 for bucket in counts.values() for count in bucket.values()
    ):
        raise FreezeError("candidate quartile/bucket balance changed")
    if any(
        row.get("split") != "dev" or row.get("study_split") != "candidate_validation"
        for row in candidate_rows
    ):
        raise FreezeError("candidate split labels changed")

    if exposure.get("schema") != "olmo-granite-next-dev-exposure-closure/v1":
        raise FreezeError("exposure closure schema changed")
    if exposure.get("candidate_cases_preserved_in_exact_order") is not True:
        raise FreezeError("exposure closure did not preserve candidate order")
    if exposure.get("candidate_case_ids") != candidate_ids:
        raise FreezeError("exposure closure candidate IDs changed")
    if exposure.get("candidate_article_sha256s") != articles:
        raise FreezeError("exposure closure candidate articles changed")
    if exposure.get("candidate_historical_overlap_count") != 0:
        raise FreezeError("candidate cohort overlaps historical exposure")
    historical_count = exposure.get("historical_article_identities")
    if historical_count != 13076:
        raise FreezeError("historical exposure inventory changed")
    historical_digest = exposure.get("historical_article_identities_sha256")
    if not isinstance(historical_digest, str) or len(historical_digest) != 64:
        raise FreezeError("historical exposure digest changed")

    if review.get("schema") != "olmo-granite-fresh-dev-exposure-independent-review/v1":
        raise FreezeError("exposure review schema changed")
    if review.get("verdict") != "APPROVE_PROVENANCE_PREREQUISITE":
        raise FreezeError("exposure review is not approved")
    receipt = review.get("receipt")
    if not isinstance(receipt, Mapping) or receipt.get("sha256") != EXPOSURE_SHA256:
        raise FreezeError("exposure review does not bind the closure")
    if review.get("final_route_data_frozen") is not False:
        raise FreezeError("exposure review prospective state changed")

    schedule = [
        {"step": index, "epoch": 1, "case_id": row["id"]}
        for index, row in enumerate(ordered_train, 1)
    ]
    if schedule != order:
        raise FreezeError("normalized route schedule differs from frozen TRAIN order")
    return ordered_train, candidate_rows, schedule


def build_payloads(
    *,
    acceptance: Mapping[str, Any],
    config: Mapping[str, Any],
    acceptance_binding: Mapping[str, Any],
    config_binding: Mapping[str, Any],
    fixed_bindings: Mapping[str, Mapping[str, Any]],
    train: Mapping[str, Any],
    audit: Mapping[str, Any],
    exposure: Mapping[str, Any],
    review: Mapping[str, Any],
    render_validator: Callable[[Sequence[Mapping[str, Any]], Mapping[str, Any]], None],
) -> dict[str, dict[str, Any]]:
    ordered_train, candidates, schedule = validate_fixed_inputs(train, audit, exposure, review)
    render_validator([*ordered_train, *candidates], train)
    cases = {
        "schema": "olmo-granite-route-cases/v1",
        "training_cases": ordered_train,
        "validation_cases": candidates,
        "training_order": schedule,
        "initialization_ids": train["initialization_ids"],
        "initialization_ids_sha256": train["initialization_ids_sha256"],
        "training_ids": [row["id"] for row in ordered_train],
        "validation_ids": [row["id"] for row in candidates],
        "training_order_sha256": canonical(schedule),
        "validation_order_sha256": canonical([row["id"] for row in candidates]),
        "training_cases_sha256": canonical(ordered_train),
        "validation_cases_sha256": canonical(candidates),
        "scored_tokens": 64,
        "selection_reperformed": False,
        "selection_outcome_blind": True,
        **FLAGS,
    }
    exclusions = {
        "schema": "olmo-granite-route-exclusions/v1",
        "historical_article_identities": exposure["historical_article_identities"],
        "historical_article_identities_sha256": exposure["historical_article_identities_sha256"],
        "validation_article_sha256s": [row["article_sha256"] for row in candidates],
        "validation_historical_overlap": [],
        "exposure_closure": dict(fixed_bindings["exposure_closure"]),
        "exposure_review": dict(fixed_bindings["exposure_review"]),
        **FLAGS,
    }
    construction = {
        "schema": "olmo-granite-route-data-construction/v1",
        "fit_acceptance": dict(acceptance_binding),
        "fit_config": dict(config_binding),
        "fit_classification": acceptance["classification"],
        "fixed_inputs": {key: dict(value) for key, value in fixed_bindings.items()},
        "source_fit_config_schema": config["schema"],
        "training_cases": 2048,
        "validation_cases": 64,
        "selection_reperformed": False,
        "model_forward_performed": False,
        "gpu_used": False,
        "network_used": False,
        "render_aliases": list(ALIASES),
        "tokenizers": {alias: train["tokenizers"][alias] for alias in ALIASES},
        "corpus": train["corpus"],
        **FLAGS,
    }
    readiness = {
        "schema": "olmo-granite-route-data-readiness/v1",
        "verdict": "PASS_POSITIVE_FIT_GATED_DATA_FREEZE",
        "fit_acceptance": dict(acceptance_binding),
        "fit_config": dict(config_binding),
        "positive_fit_classification": acceptance["classification"],
        "cases_sha256": canonical(cases),
        "exclusions_sha256": canonical(exclusions),
        "construction_sha256": canonical(construction),
        "exact_training_order_preserved": True,
        "exact_candidate_order_preserved": True,
        "candidate_selection_reperformed": False,
        "launch_approved": False,
        **FLAGS,
    }
    return {
        "cases-v1.json": cases,
        "exclusions-v1.json": exclusions,
        "data-construction-v1.json": construction,
        "data-readiness-v1.json": readiness,
    }


def write_atomic(output: Path, payloads: Mapping[str, Mapping[str, Any]]) -> None:
    if output.exists():
        raise FreezeError(f"refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        for name, payload in payloads.items():
            path = staging / name
            with path.open("x") as stream:
                json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
        os.rename(staging, output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def freeze(
    *,
    fit_acceptance: Path,
    fit_acceptance_sha256: str,
    fit_config: Path,
    fit_config_sha256: str,
    output: Path,
    render_validator: Callable[[Sequence[Mapping[str, Any]], Mapping[str, Any]], None] = validate_renders,
) -> dict[str, dict[str, Any]]:
    if output.exists():
        raise FreezeError(f"refusing to overwrite {output}")
    acceptance, config, acceptance_binding, config_binding = validate_fit_gate(
        fit_acceptance, fit_acceptance_sha256, fit_config, fit_config_sha256
    )
    fixed_bindings = {
        "training_data": require_binding(TRAIN_DATA, TRAIN_DATA_SHA256),
        "candidate_audit": require_binding(AUDIT, AUDIT_SHA256),
        "exposure_closure": require_binding(EXPOSURE, EXPOSURE_SHA256),
        "exposure_review": require_binding(EXPOSURE_REVIEW, EXPOSURE_REVIEW_SHA256),
        "rendering": binding(RENDERING),
    }
    payloads = build_payloads(
        acceptance=acceptance,
        config=config,
        acceptance_binding=acceptance_binding,
        config_binding=config_binding,
        fixed_bindings=fixed_bindings,
        train=read_json(TRAIN_DATA),
        audit=read_json(AUDIT),
        exposure=read_json(EXPOSURE),
        review=read_json(EXPOSURE_REVIEW),
        render_validator=render_validator,
    )
    write_atomic(output, payloads)
    return payloads


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-acceptance", type=Path, required=True)
    parser.add_argument("--fit-acceptance-sha256", required=True)
    parser.add_argument("--fit-config", type=Path, required=True)
    parser.add_argument("--fit-config-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payloads = freeze(
        fit_acceptance=args.fit_acceptance,
        fit_acceptance_sha256=args.fit_acceptance_sha256,
        fit_config=args.fit_config,
        fit_config_sha256=args.fit_config_sha256,
        output=args.output,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "files": sorted(payloads),
                "training_cases": 2048,
                "validation_cases": 64,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
