"""Audit availability of a fresh, balanced OLMo-to-Granite extension cohort."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent.parent
WORKSPACE = RESULTS.parent.parent
SELECTION_SEED = 2026100301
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
    if payload.get("schema") != "olmo-granite-coverage-extension-data-availability-audit/v1" or payload.get("selection_seed") != SELECTION_SEED or payload.get("runtime_seed") != RUNTIME_SEED:
        raise AuditError("audit identity changed")
    if not isinstance(train, list) or len(train) != 2048 or not isinstance(dev, list) or len(dev) != 64:
        raise AuditError("candidate inventory changed")
    all_rows = [*train, *dev]
    if len({r["id"] for r in all_rows}) != 2112 or len({r["article_sha256"] for r in all_rows}) != 2112:
        raise AuditError("candidate identity overlap")
    expected = {"training": 256, "candidate_validation": 8}
    for split, rows in (("training", train), ("candidate_validation", dev)):
        for bucket in BUCKETS:
            for label in STRATA:
                count = sum(r["prefix_bucket"] == bucket and r["granite_prefix_quantile_stratum"] == label for r in rows)
                if count != expected[split]:
                    raise AuditError(f"unbalanced {split}/{bucket}/{label}: {count}")
        if any(r.get("study_split") != split for r in rows):
            raise AuditError("study split changed")
    if any(payload.get(key) is not value for key, value in FLAGS.items()):
        raise AuditError("audit flags changed")
    if payload.get("availability_only") is not True or payload.get("model_forward_performed") is not False or payload.get("gpu_used") is not False or payload.get("network_used") is not False:
        raise AuditError("audit scope changed")
    projection = payload.get("source_capture_projection")
    if (
        not isinstance(projection, Mapping)
        or payload.get("source_prefix_tokens_total") != projection.get("total_prefix_tokens")
        or payload.get("projected_source_capture_raw_bytes") != projection.get("projected_tensor_bytes")
    ):
        raise AuditError("source capture projection changed")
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
    tokenizers_proof = verify_tokenizers(original)
    parquet_proof = verify_parquet(original)
    exposed, exposure_inputs = exposure_registry()
    exposure_before = set(exposed)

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
        split="train", study_split="training", per_stratum=256,
        candidate_count=18000, proof=proof, parquet_paths=parquet,
        pin_path=pin_path, mesh_data=mesh_data, rendering=rendering,
        tokenizers=tokenizers, original_prepare=original_prepare, unavailable=exposed,
    )
    selected_articles = {row["article_sha256"] for row in (*training, *dev)}
    if selected_articles & exposure_before:
        raise AuditError("selected article was historically exposed")
    source_prefixes = [int(row["render_checks"]["olmo2"]["prefix_tokens"]) for row in (*training, *dev)]
    payload: dict[str, Any] = {
        "schema": "olmo-granite-coverage-extension-data-availability-audit/v1",
        "selection_seed": SELECTION_SEED,
        "runtime_seed": RUNTIME_SEED,
        "candidate_training_cases": training,
        "candidate_training_count": 2048,
        "training_candidate_ids": [r["id"] for r in training],
        "training_candidate_ids_sha256": canonical([r["id"] for r in training]),
        "candidate_validation_cases": dev,
        "candidate_validation_count": 64,
        "dev_candidate_ids": [r["id"] for r in dev],
        "dev_candidate_ids_sha256": canonical([r["id"] for r in dev]),
        "granite_prefix_quartile_matching": proof,
        "exposed_article_count_before_selection": len(exposure_before),
        "exposed_article_identities_sha256": canonical(sorted(exposure_before)),
        "candidate_article_overlap_with_exposures": 0,
        "selection_chronology": ["candidate_validation", "training"],
        "source_capture_projection": {
            "cases": 2112,
            "source_layers": 32,
            "source_width": 8192,
            "bytes_per_value": 4,
            "minimum_prefix_tokens": min(source_prefixes),
            "maximum_prefix_tokens": max(source_prefixes),
            "total_prefix_tokens": sum(source_prefixes),
            "projected_tensor_bytes": sum(source_prefixes) * 32 * 8192 * 4,
        },
        "source_prefix_tokens_total": sum(source_prefixes),
        "projected_source_capture_raw_bytes": sum(source_prefixes) * 32 * 8192 * 4,
        "candidate_order_deterministic": True,
        "selection_outcome_blind": True,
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
        "schema": "olmo-granite-coverage-extension-exclusion-registry/v1",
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
        "schema": "olmo-granite-coverage-extension-data-audit-dependencies/v1",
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
    print(json.dumps({"training": 2048, "dev": 64, "excluded": registry["article_count"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
