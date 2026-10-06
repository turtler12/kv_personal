"""Select a fresh, balanced Qwen-to-Granite extension cohort without model use."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent.parent
WORKSPACE = RESULTS.parent.parent
SELECTION_SEED = 2026100303
RUNTIME_SEED = 2026100222
BUCKETS = ("approximately-256", "approximately-512")
STRATA = ("q1", "q2", "q3", "q4")
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
PINS = {
    "coverage_prepare": "dc75205258feade1dbaa38da88d297ab616c83a7f06cd65d89ac2feae4dc3a8e",
    "original_prepare": "f349d948d0446856be096b4f1aab774c5933efbe75d62ad6b9832cfc7e13ec42",
    "rendering": "267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded",
    "mesh_data": "3894321461ef97b6febf3d3046a5c0beb3d5563f5bfbbf5a57dbec3c5cbb5c40",
    "exposure_closure": "751de5416737a9979cf0bf23a01d985323414f28b788959aee0b370133bf466e",
}
SINGULAR_KEYS = {
    "article_sha256", "case_article_sha256", "donor_article_sha256",
    "wrong_source_article_sha256", "source_article_sha256",
}
PLURAL_KEYS = {
    "article_sha256s", "candidate_article_sha256s", "historical_article_sha256s",
    "exposed_article_sha256s", "article_identities",
}


class AuditError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {"path": str(path.resolve()), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AuditError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def article(value: Any) -> str | None:
    if isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value):
        return value
    return None


def exact_int(value: Mapping[str, Any], key: str) -> int:
    observed = value.get(key)
    if type(observed) is not int:
        raise AuditError(f"integer field changed: {key}")
    return observed


def article_identities(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key in SINGULAR_KEYS:
                item = article(child)
                if item is not None:
                    found.add(item)
            elif (key in PLURAL_KEYS or key.endswith("article_sha256s")) and isinstance(child, list):
                found.update(item for raw in child if (item := article(raw)) is not None)
            elif isinstance(child, (Mapping, list)):
                found.update(article_identities(child))
    elif isinstance(value, list):
        for child in value:
            if isinstance(child, (Mapping, list)):
                found.update(article_identities(child))
    return found


def identities_from_path(path: Path) -> set[str]:
    if path.suffix == ".jsonl":
        found: set[str] = set()
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    found.update(article_identities(json.loads(line)))
                except json.JSONDecodeError as error:
                    raise AuditError(f"invalid JSONL {path}:{number}") from error
        return found
    return article_identities(json.loads(path.read_text()))


def exposure_registry() -> tuple[set[str], list[dict[str, Any]]]:
    exposed: set[str] = set()
    dependencies: list[dict[str, Any]] = []
    for path in sorted((*RESULTS.rglob("*.json"), *RESULTS.rglob("*.jsonl"))):
        resolved = path.resolve()
        if not path.is_file() or path.is_symlink() or HERE in resolved.parents:
            continue
        # Avoid parsing files that cannot contain an explicit article identity.
        raw = path.read_bytes()
        if b"article_" not in raw:
            continue
        found = identities_from_path(path)
        if not found:
            continue
        exposed.update(found)
        dependencies.append({**binding(path), "article_identities": len(found)})
    if not exposed or not dependencies:
        raise AuditError("historical exposure registry is empty")
    return exposed, dependencies


def verify_tokenizers(original: Mapping[str, Any]) -> dict[str, Any]:
    verified: dict[str, Any] = {}
    for alias, record in original["tokenizers"].items():
        root = Path(record["path"])
        rows = []
        for expected in record["files"]:
            path = root / expected["name"]
            observed = binding(path)
            if observed["bytes"] != expected["bytes"] or observed["sha256"] != expected["sha256"]:
                raise AuditError(f"tokenizer pin changed: {alias}/{path.name}")
            rows.append({"name": path.name, "bytes": observed["bytes"], "sha256": observed["sha256"]})
        verified[alias] = {"path": str(root.resolve()), "files": rows}
    return verified


def verify_parquet(original: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for expected in original["corpus"]["pin"]["files"]:
        observed = binding(Path(expected["path"]))
        if observed["bytes"] != expected["bytes"] or observed["sha256"] != expected["sha256"]:
            raise AuditError("corpus parquet pin changed")
        rows.append(observed)
    return rows


def validate_selection(payload: Mapping[str, Any]) -> None:
    train = payload.get("candidate_training_cases")
    dev = payload.get("candidate_validation_cases")
    if payload.get("schema") != "qwen-granite-coverage-extension-data-availability-audit/v1" or payload.get("selection_seed") != SELECTION_SEED or payload.get("runtime_seed") != RUNTIME_SEED:
        raise AuditError("audit identity changed")
    if not isinstance(train, list) or len(train) != 512 or not isinstance(dev, list) or len(dev) != 64:
        raise AuditError("candidate inventory changed")
    all_rows = [*train, *dev]
    if len({r["id"] for r in all_rows}) != 576 or len({r["article_sha256"] for r in all_rows}) != 576:
        raise AuditError("candidate identity overlap")
    expected = {"training": 64, "candidate_validation": 8}
    for split, rows in (("training", train), ("candidate_validation", dev)):
        for bucket in BUCKETS:
            for label in STRATA:
                count = sum(r["prefix_bucket"] == bucket and r["granite_prefix_quantile_stratum"] == label for r in rows)
                if count != expected[split]:
                    raise AuditError(f"unbalanced {split}/{bucket}/{label}: {count}")
        if any(r.get("study_split") != split for r in rows):
            raise AuditError("study split changed")
    order = payload.get("training_order")
    expected_order_ids = sorted(
        (row["id"] for row in train),
        key=lambda case_id: (
            hashlib.sha256(
                f"{SELECTION_SEED}:training-order:{case_id}".encode()
            ).hexdigest(),
            case_id,
        ),
    )
    if (
        not isinstance(order, list)
        or len(order) != 512
        or [row.get("step") for row in order] != list(range(1, 513))
        or [row.get("case_id") for row in order] != expected_order_ids
        or any(row.get("epoch") != 1 for row in order)
        or payload.get("training_order_sha256") != canonical(order)
    ):
        raise AuditError("training order changed")
    wrong = payload.get("wrong_source_ids")
    evidence = payload.get("wrong_source_evidence")
    if (
        not isinstance(wrong, Mapping)
        or set(wrong) != {row["id"] for row in dev}
        or set(wrong.values()) != set(wrong)
        or any(case_id == donor_id for case_id, donor_id in wrong.items())
        or not isinstance(evidence, list)
        or len(evidence) != 64
    ):
        raise AuditError("wrong-source plan changed")
    dev_by_id = {row["id"]: row for row in dev}
    for row in evidence:
        case = dev_by_id[row["case_id"]]
        donor = dev_by_id[row["donor_case_id"]]
        if (
            wrong[case["id"]] != donor["id"]
            or case["prefix_bucket"] != donor["prefix_bucket"]
            or row.get("case_article_sha256") != case["article_sha256"]
            or row.get("donor_article_sha256") != donor["article_sha256"]
            or row.get("prefix_bucket") != case["prefix_bucket"]
            or row.get("method") != "cyclic_next_within_bucket"
        ):
            raise AuditError("wrong-source evidence changed")
    if any(payload.get(key) is not value for key, value in FLAGS.items()):
        raise AuditError("audit flags changed")
    if payload.get("availability_only") is not True or payload.get("model_forward_performed") is not False or payload.get("gpu_used") is not False or payload.get("network_used") is not False:
        raise AuditError("audit scope changed")
    projection = payload.get("storage_projection")
    if not isinstance(projection, Mapping):
        raise AuditError("storage projection changed")
    raw_prefixes = [
        row.get("render_checks", {}).get("qwen3", {}).get("prefix_tokens")
        for row in all_rows
    ]
    if any(type(value) is not int or value <= 0 for value in raw_prefixes):
        raise AuditError("Qwen prefix inventory changed")
    source_prefixes = [int(value) for value in raw_prefixes]
    qwen_tokens = exact_int(projection, "qwen_source_prefix_tokens")
    source_raw = exact_int(projection, "source_capture_raw_bytes")
    native_raw = exact_int(projection, "native_reference_raw_bytes")
    endpoint_raw = exact_int(projection, "endpoint_checkpoint_raw_bytes")
    new_raw = exact_int(projection, "new_tensor_raw_bytes")
    if (
        payload.get("selection_chronology") != ["candidate_validation", "training"]
        or payload.get("explicit_exposure_checks") != {
            "accepted_fit_articles": 20,
            "accepted_fit_overlap": 0,
            "prior_generalization_articles": 64,
            "prior_generalization_overlap": 0,
            "all_recorded_studies_excluded": True,
        }
        or payload.get("source_prefix_tokens_total") != projection.get("qwen_source_prefix_tokens")
        or qwen_tokens != sum(source_prefixes)
        or projection.get("minimum_prefix_tokens") != min(source_prefixes)
        or projection.get("maximum_prefix_tokens") != max(source_prefixes)
        or payload.get("projected_new_tensor_raw_bytes") != projection.get("new_tensor_raw_bytes")
        or projection.get("new_tensor_files") != 641
        or projection.get("source_capture_files") != 576
        or projection.get("native_reference_files") != 64
        or projection.get("endpoint_checkpoint_files") != 1
        or source_raw != qwen_tokens * 36 * 2048 * 4
        or native_raw != 64 * 64 * 49159 * 4
        or endpoint_raw != 278_282_560
        or projection.get("endpoint_parameters") != 69_079_040
        or projection.get("native_reference_shape") != [1, 64, 49159]
        or projection.get("optimizer_checkpoint_files") != 0
        or projection.get("runtime_adamw_parameter_gradient_two_moment_bytes")
        != 1_105_264_640
        or new_raw != source_raw + native_raw + endpoint_raw
        or projection.get("serialized_tensor_bytes_upper_bound")
        != math.ceil(new_raw * 1.10) + 641 * (2 << 20)
    ):
        raise AuditError("storage projection changed")
    body = {key: value for key, value in payload.items() if key != "payload_sha256"}
    if payload.get("payload_sha256") != canonical(body):
        raise AuditError("audit payload digest changed")


def audit() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    natural = RESULTS / "phi-granite-natural-pilot-v1"
    coverage_path = RESULTS / "phi-granite-pure-kl-coverage-v1/prepare_data.py"
    original_prepare_path = natural / "prepare_data.py"
    rendering_path = natural / "mesh_rendering.py"
    mesh_data_path = WORKSPACE / "research/router/research/real_kv_transfer/mesh_data.py"
    closure_path = RESULTS / "olmo-granite-source-capacity-v1/next-data-audit-v1/exposure-closure-v1/exposure-closure-v1.json"
    paths = {
        "coverage_prepare": coverage_path,
        "original_prepare": original_prepare_path,
        "rendering": rendering_path,
        "mesh_data": mesh_data_path,
        "exposure_closure": closure_path,
    }
    dependencies = {}
    for name, path in paths.items():
        observed = binding(path)
        if observed["sha256"] != PINS[name]:
            raise AuditError(f"dependency changed: {name}")
        dependencies[name] = observed
    original_path = natural / "cases-v1.json"
    original = json.loads(original_path.read_text())
    dependencies["original_cases"] = binding(original_path)
    fit_path = RESULTS / "qwen-granite-adapter-fit-v1/cases-v1.json"
    generalization_path = RESULTS / "qwen-granite-generalization-v1/upload-v1/cases-v1.json"
    dependencies["accepted_qwen_granite_fit_cases"] = binding(fit_path)
    dependencies["accepted_qwen_granite_generalization_cases"] = binding(generalization_path)
    fit_articles = article_identities(json.loads(fit_path.read_text()))
    generalization = json.loads(generalization_path.read_text())
    generalization_articles = {
        row["article_sha256"] for row in generalization["validation_cases"]
    }
    if len(fit_articles) != 20 or len(generalization_articles) != 64:
        raise AuditError("accepted Qwen-to-Granite exposure inventory changed")
    tokenizers_proof = verify_tokenizers(original)
    parquet_proof = verify_parquet(original)
    exposed, exposure_inputs = exposure_registry()
    exposure_before = set(exposed)
    if not fit_articles <= exposure_before or not generalization_articles <= exposure_before:
        raise AuditError("explicit Qwen-to-Granite exposure missing from registry")

    coverage = load(coverage_path, "coverage_extension_prepare")
    original_prepare = load(original_prepare_path, "coverage_extension_original_prepare")
    mesh_data = load(mesh_data_path, "coverage_extension_mesh_data")
    rendering = load(rendering_path, "coverage_extension_rendering")
    coverage.SEED = SELECTION_SEED
    proof = coverage.reference_quartiles(original)
    from transformers import AutoTokenizer
    tokenizers = {alias: AutoTokenizer.from_pretrained(Path(record["path"]), local_files_only=True, use_fast=True) for alias, record in original["tokenizers"].items()}
    parquet = [Path(record["path"]) for record in original["corpus"]["pin"]["files"]]
    pin_path = RESULTS / "data-scale-v1/corpus-pin.json"
    dependencies["corpus_pin"] = binding(pin_path)
    # Freeze scarce held-out articles first. The corpus split is already
    # article-disjoint, but this chronology prevents any later TRAIN expansion
    # from consuming a selected DEV identity.
    dev = coverage.select_matched(
        split="dev", study_split="candidate_validation", per_stratum=8,
        candidate_count=3900, proof=proof, parquet_paths=parquet,
        pin_path=pin_path, mesh_data=mesh_data, rendering=rendering,
        tokenizers=tokenizers, original_prepare=original_prepare, unavailable=exposed,
    )
    training = coverage.select_matched(
        split="train", study_split="training", per_stratum=64,
        candidate_count=18000, proof=proof, parquet_paths=parquet,
        pin_path=pin_path, mesh_data=mesh_data, rendering=rendering,
        tokenizers=tokenizers, original_prepare=original_prepare, unavailable=exposed,
    )
    selected_articles = {row["article_sha256"] for row in (*training, *dev)}
    if selected_articles & exposure_before:
        raise AuditError("selected article was historically exposed")
    source_prefixes = [int(row["render_checks"]["qwen3"]["prefix_tokens"]) for row in (*training, *dev)]
    training_order = sorted(
        ({"step": index, "epoch": 1, "case_id": row["id"]} for index, row in enumerate(training, 1)),
        key=lambda row: (hashlib.sha256(f"{SELECTION_SEED}:training-order:{row['case_id']}".encode()).hexdigest(), row["case_id"]),
    )
    training_order = [
        {"step": index, "epoch": 1, "case_id": row["case_id"]}
        for index, row in enumerate(training_order, 1)
    ]
    wrong_source_ids: dict[str, str] = {}
    wrong_source_evidence = []
    for bucket in BUCKETS:
        bucket_rows = [row for row in dev if row["prefix_bucket"] == bucket]
        for index, row in enumerate(bucket_rows):
            donor = bucket_rows[(index + 1) % len(bucket_rows)]
            wrong_source_ids[row["id"]] = donor["id"]
            wrong_source_evidence.append({
                "case_id": row["id"], "case_article_sha256": row["article_sha256"],
                "donor_case_id": donor["id"], "donor_article_sha256": donor["article_sha256"],
                "prefix_bucket": bucket, "method": "cyclic_next_within_bucket",
            })
    source_raw = sum(source_prefixes) * 36 * 2048 * 4
    native_raw = 64 * 64 * 49159 * 4
    endpoint_raw = 278_282_560
    new_raw = source_raw + native_raw + endpoint_raw
    new_files = 576 + 64 + 1
    serialized_upper = math.ceil(new_raw * 1.10) + new_files * (2 << 20)
    payload: dict[str, Any] = {
        "schema": "qwen-granite-coverage-extension-data-availability-audit/v1",
        "selection_seed": SELECTION_SEED,
        "runtime_seed": RUNTIME_SEED,
        "candidate_training_cases": training,
        "candidate_training_count": 512,
        "training_candidate_ids": [r["id"] for r in training],
        "training_candidate_ids_sha256": canonical([r["id"] for r in training]),
        "training_order": training_order,
        "training_order_sha256": canonical(training_order),
        "candidate_validation_cases": dev,
        "candidate_validation_count": 64,
        "dev_candidate_ids": [r["id"] for r in dev],
        "dev_candidate_ids_sha256": canonical([r["id"] for r in dev]),
        "wrong_source_ids": wrong_source_ids,
        "wrong_source_evidence": wrong_source_evidence,
        "granite_prefix_quartile_matching": proof,
        "exposed_article_count_before_selection": len(exposure_before),
        "exposed_article_identities_sha256": canonical(sorted(exposure_before)),
        "candidate_article_overlap_with_exposures": 0,
        "explicit_exposure_checks": {
            "accepted_fit_articles": 20,
            "accepted_fit_overlap": 0,
            "prior_generalization_articles": 64,
            "prior_generalization_overlap": 0,
            "all_recorded_studies_excluded": True,
        },
        "selection_chronology": ["candidate_validation", "training"],
        "storage_projection": {
            "cases": 576,
            "source_capture_files": 576,
            "source_layers": 36,
            "source_width": 2048,
            "bytes_per_value": 4,
            "minimum_prefix_tokens": min(source_prefixes),
            "maximum_prefix_tokens": max(source_prefixes),
            "qwen_source_prefix_tokens": sum(source_prefixes),
            "source_capture_raw_bytes": source_raw,
            "native_reference_files": 64,
            "native_reference_shape": [1, 64, 49159],
            "native_reference_raw_bytes": native_raw,
            "endpoint_checkpoint_files": 1,
            "endpoint_parameters": 69_079_040,
            "endpoint_checkpoint_raw_bytes": endpoint_raw,
            "new_tensor_files": new_files,
            "new_tensor_raw_bytes": new_raw,
            "serialized_tensor_bytes_upper_bound": serialized_upper,
            "serialization_formula": "ceil(raw_bytes*1.10)+new_tensor_files*2MiB",
            "optimizer_checkpoint_files": 0,
            "runtime_adamw_parameter_gradient_two_moment_bytes": 1_105_264_640,
        },
        "source_prefix_tokens_total": sum(source_prefixes),
        "projected_new_tensor_raw_bytes": new_raw,
        "candidate_order_deterministic": True,
        "selection_outcome_blind": True,
        "outcome_fields_read_for_selection": False,
        "availability_only": True,
        "model_forward_performed": False,
        "dev_evaluation_performed": False,
        "tensor_cache_read": False,
        "gpu_used": False,
        "network_used": False,
        **FLAGS,
    }
    payload["payload_sha256"] = canonical(payload)
    validate_selection(payload)
    registry = {
        "schema": "qwen-granite-coverage-extension-exclusion-registry/v1",
        "selection_seed": SELECTION_SEED,
        "article_sha256s": sorted(exposure_before),
        "article_count": len(exposure_before),
        "article_sha256s_digest": canonical(sorted(exposure_before)),
        "identity_input_files": exposure_inputs,
        "identity_input_file_count": len(exposure_inputs),
        "singular_identity_keys": sorted(SINGULAR_KEYS),
        "plural_identity_keys": sorted(PLURAL_KEYS),
        **FLAGS,
    }
    dependency_receipt = {
        "schema": "qwen-granite-coverage-extension-data-audit-dependencies/v1",
        "selection_seed": SELECTION_SEED,
        "runtime_seed": RUNTIME_SEED,
        "dependencies": dependencies,
        "tokenizers": tokenizers_proof,
        "parquet_files": parquet_proof,
        "exclusion_registry_input_count": len(exposure_inputs),
        **FLAGS,
    }
    return payload, registry, dependency_receipt


def write_once(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-directory", type=Path, default=HERE)
    args = parser.parse_args(list(argv) if argv is not None else None)
    payload, registry, dependencies = audit()
    args.output_directory.mkdir(parents=True, exist_ok=True)
    write_once(args.output_directory / "candidate-selection-audit-v1.json", payload)
    write_once(args.output_directory / "exclusion-registry-v1.json", registry)
    write_once(args.output_directory / "dependency-bindings-v1.json", dependencies)
    print(json.dumps({"training": 512, "dev": 64, "excluded": registry["article_count"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
