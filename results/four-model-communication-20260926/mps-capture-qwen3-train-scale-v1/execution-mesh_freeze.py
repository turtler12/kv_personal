"""Build an immutable, leakage-audited final protocol for mesh acceptance."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

try:
    from .mesh_acceptance import expected_routes
    from .mesh_rendering import render_case, render_natural
    from .mesh_manifest import verify_model_spec
    from .mesh_mixer import MIXER_CONFIG
except ImportError:  # pragma: no cover - standalone module loading
    from mesh_acceptance import expected_routes
    from mesh_rendering import render_case, render_natural
    from mesh_manifest import verify_model_spec
    from mesh_mixer import MIXER_CONFIG


SCHEMA_VERSION = "four-model-mesh-frozen-protocol/v1"


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_sha(value: Any) -> str:
    return _sha_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _model_fingerprints(manifest: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    if manifest.get("require_model_integrity") is not True:
        raise ValueError("manifest must require frozen model integrity")
    models = manifest.get("models")
    if not isinstance(models, Mapping) or len(models) != 4:
        raise ValueError("manifest must contain exactly four models")
    result: dict[str, dict[str, str]] = {}
    identities: set[str] = set()
    model_types: set[str] = set()
    for alias, spec in models.items():
        if not isinstance(alias, str) or not isinstance(spec, Mapping):
            raise ValueError("manifest model entries are invalid")
        identity, model_type = spec.get("identity"), spec.get("model_type")
        artifact_manifest = spec.get("artifact_manifest")
        files = artifact_manifest.get("files") if isinstance(artifact_manifest, Mapping) else None
        artifacts = (
            {str(item.get("path")): item.get("sha256") for item in files}
            if isinstance(files, list) and all(isinstance(item, Mapping) for item in files)
            else None
        )
        if (
            not isinstance(identity, str)
            or "@" not in identity
            or not isinstance(model_type, str)
            or not model_type
            or not isinstance(artifacts, Mapping)
            or not artifacts
            or any(not isinstance(name, str) or not _is_sha(digest) for name, digest in artifacts.items())
            or not _is_sha(artifact_manifest.get("manifest_sha256") if isinstance(artifact_manifest, Mapping) else None)
        ):
            raise ValueError(f"model {alias} lacks pinned identity/type/artifact fingerprints")
        identities.add(identity)
        model_types.add(model_type)
        assert isinstance(artifact_manifest, Mapping)
        result[alias] = {
            **dict(sorted((str(name), str(digest)) for name, digest in artifacts.items())),
            "artifact_manifest": str(artifact_manifest["manifest_sha256"]),
        }
    if len(identities) != 4 or len(model_types) != 4:
        raise ValueError("manifest model identities and types must be distinct")
    return result


def _checkpoint_entry(
    source: str,
    target: str,
    mapping: Mapping[str, Any],
    models: Mapping[str, Any],
    expected_execution_sources: Mapping[str, str],
) -> dict[str, Any]:
    edge_id = f"{source}->{target}"
    raw = mapping.get(edge_id)
    if not isinstance(raw, Mapping):
        raise ValueError(f"missing selected checkpoint mapping for {edge_id}")
    checkpoint_path = Path(str(raw.get("checkpoint")))
    selection_path = Path(str(raw.get("selection")))
    try:
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f"cannot load selected checkpoint for {edge_id}: {exc}") from exc
    schema = saved.get("schema") if isinstance(saved, dict) else None
    if schema not in {
        "mesh-directed-adapter/v1",
        "mesh-directed-adapter/v2",
        "mesh-directed-adapter/v3",
    }:
        raise ValueError(f"selected checkpoint for {edge_id} has invalid schema")
    try:
        selection = json.loads(selection_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read selection evidence for {edge_id}: {exc}") from exc
    provenance = saved.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError(f"checkpoint {edge_id} lacks provenance")
    seen_documents, seen_articles = provenance.get("seen_documents"), provenance.get("seen_articles")
    source_artifacts = models[source].get("artifact_manifest", {}).get("manifest_sha256")
    target_artifacts = models[target].get("artifact_manifest", {}).get("manifest_sha256")
    if (
        provenance.get("source_identity") != models[source]["identity"]
        or provenance.get("target_identity") != models[target]["identity"]
        or provenance.get("source_artifacts_sha256") != source_artifacts
        or provenance.get("target_artifacts_sha256") != target_artifacts
        or not isinstance(seen_documents, list)
        or not isinstance(seen_articles, list)
        or any(not _is_sha(value) for value in [*seen_documents, *seen_articles])
        or len(set(seen_documents)) != len(seen_documents)
        or len(set(seen_articles)) != len(seen_articles)
    ):
        raise ValueError(f"checkpoint {edge_id} provenance is incomplete or mismatched")
    if (
        not isinstance(selection, dict)
        or selection.get("step") != saved.get("step")
        or not isinstance(selection.get("rule"), str)
        or not selection["rule"]
        or "score" not in selection
    ):
        raise ValueError(f"checkpoint {edge_id} is not bound to vetted selection evidence")
    parent_hash = provenance.get("parent_checkpoint_sha256")
    if parent_hash is not None and not _is_sha(parent_hash):
        raise ValueError(f"checkpoint {edge_id} parent lineage hash is invalid")
    execution_sources = provenance.get("execution_sources")
    if execution_sources is not None and (
        not isinstance(execution_sources, Mapping)
        or not execution_sources
        or any(
            not isinstance(name, str)
            or Path(name).name != name
            or not name.startswith("mesh_")
            or not name.endswith(".py")
            or not _is_sha(digest)
            for name, digest in execution_sources.items()
        )
    ):
        raise ValueError(f"checkpoint {edge_id} execution source provenance is invalid")
    if isinstance(execution_sources, Mapping) and dict(execution_sources) != dict(
        expected_execution_sources
    ):
        raise ValueError(f"checkpoint {edge_id} execution sources differ from frozen files")
    migration = provenance.get("migration")
    if migration is not None and migration not in {
        "v1-to-v2-zero-geometry",
        "v2-to-v3-zero-mixer",
    }:
        raise ValueError(f"checkpoint {edge_id} migration provenance is invalid")
    position_schema = saved.get("position_feature_schema")
    position_width = saved.get("position_feature_width")
    if schema in {"mesh-directed-adapter/v2", "mesh-directed-adapter/v3"} and (
        position_schema != "mesh-alignment-geometry/v1"
        or position_width != 8
        or not isinstance(execution_sources, Mapping)
    ):
        version = "v3" if schema.endswith("/v3") else "v2"
        raise ValueError(f"checkpoint {edge_id} has invalid {version} position/source metadata")
    mixer_config = saved.get("mixer_config")
    if schema == "mesh-directed-adapter/v3" and mixer_config != MIXER_CONFIG:
        raise ValueError(f"checkpoint {edge_id} has invalid v3 mixer config")
    return {
        "source_model_id": source,
        "target_model_id": target,
        "source_artifacts_sha256": source_artifacts,
        "target_artifacts_sha256": target_artifacts,
        "checkpoint_sha256": _file_sha(checkpoint_path),
        "selection_sha256": _file_sha(selection_path),
        "step": saved["step"],
        "seen_documents": sorted(seen_documents),
        "seen_articles": sorted(seen_articles),
        "parent_checkpoint_sha256": parent_hash,
        "checkpoint_schema": schema,
        "position_feature_schema": position_schema,
        "position_feature_width": position_width,
        "execution_sources": (
            dict(sorted(execution_sources.items()))
            if isinstance(execution_sources, Mapping) else None
        ),
        "migration": migration,
        "mixer_config": (
            json.loads(json.dumps(mixer_config, sort_keys=True))
            if schema == "mesh-directed-adapter/v3" else None
        ),
    }


def _validate_receiver_facts(
    receivers: Any, aliases: set[str], *, natural: bool
) -> None:
    if not isinstance(receivers, Mapping) or set(receivers) != aliases:
        raise ValueError("case receiver facts must cover the frozen roster")
    for variants in receivers.values():
        if natural:
            variants = {"natural": variants}
        if not isinstance(variants, Mapping) or set(variants) != (
            {"natural"} if natural else {"original", "counterfactual"}
        ):
            raise ValueError("case receiver variants are incomplete")
        for facts in variants.values():
            if not isinstance(facts, Mapping):
                raise ValueError("receiver token facts must be objects")
            hash_field = "suffix_input_ids_sha256"
            count_field = "suffix_input_count"
            if (
                isinstance(facts.get("prefix_tokens"), bool)
                or not isinstance(facts.get("prefix_tokens"), int)
                or facts["prefix_tokens"] <= 0
                or not _is_sha(facts.get(hash_field))
                or isinstance(facts.get(count_field), bool)
                or not isinstance(facts.get(count_field), int)
                or facts[count_field] <= 0
            ):
                raise ValueError("receiver prefix/suffix token facts are invalid")
            if natural and (
                facts[count_field] != 64
                or facts.get("target_token_count") != 64
                or not _is_sha(facts.get("target_ids_sha256"))
            ):
                raise ValueError("natural receiver facts must declare 64 scored suffix tokens")


def _freeze_cases(
    exact_cases: Sequence[Mapping[str, Any]],
    natural_cases: Sequence[Mapping[str, Any]],
    aliases: set[str],
) -> tuple[dict[str, Any], dict[str, Any], set[str], set[str], set[str]]:
    exact: list[dict[str, Any]] = []
    exact_ids: set[str] = set()
    test_documents: set[str] = set()
    for case in exact_cases:
        required = {
            "case_id", "category", "record_count", "document_sha256",
            "counterfactual_document_sha256", "answer", "counterfactual_answer", "receivers",
        }
        if not isinstance(case, Mapping) or not required <= set(case):
            raise ValueError("exact case is missing frozen fields")
        case_id = case["case_id"]
        if not isinstance(case_id, str) or not case_id or case_id in exact_ids:
            raise ValueError("exact case IDs must be unique")
        if not _is_sha(case["document_sha256"]) or not _is_sha(case["counterfactual_document_sha256"]):
            raise ValueError("exact case document fingerprints are invalid")
        _validate_receiver_facts(case["receivers"], aliases, natural=False)
        exact_ids.add(case_id)
        test_documents.update((case["document_sha256"], case["counterfactual_document_sha256"]))
        exact.append(json.loads(json.dumps(dict(case), sort_keys=True)))

    natural: list[dict[str, Any]] = []
    natural_ids: set[str] = set()
    test_articles: set[str] = set()
    for case in natural_cases:
        required = {
            "document_id", "article_sha256", "document_sha256", "training_document_sha256",
            "continuation_sha256", "receivers"
        }
        if not isinstance(case, Mapping) or not required <= set(case):
            raise ValueError("natural case is missing frozen fields")
        document_id = case["document_id"]
        if not isinstance(document_id, str) or not document_id or document_id in natural_ids:
            raise ValueError("natural document IDs must be unique")
        if any(not _is_sha(case[field]) for field in required - {"document_id", "receivers"}):
            raise ValueError("natural case fingerprints are invalid")
        _validate_receiver_facts(case["receivers"], aliases, natural=True)
        natural_ids.add(document_id)
        test_documents.add(case["training_document_sha256"])
        test_articles.add(case["article_sha256"])
        natural.append(json.loads(json.dumps(dict(case), sort_keys=True)))
    return (
        {"sha256": _canonical_sha(exact), "cases": exact},
        {"sha256": _canonical_sha(natural), "cases": natural},
        exact_ids | natural_ids,
        test_documents,
        test_articles,
    )


def render_case_manifests(
    manifest: Mapping[str, Any],
    raw_exact: Sequence[Mapping[str, Any]],
    raw_natural: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Render raw held-out cases with four verified local tokenizers."""

    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]

    models = manifest.get("models")
    if not isinstance(models, Mapping) or len(models) != 4:
        raise ValueError("manifest must contain exactly four models")
    tokenizers: dict[str, Any] = {}
    for alias, raw_spec in models.items():
        if not isinstance(alias, str) or not isinstance(raw_spec, Mapping):
            raise ValueError("manifest model entries are invalid")
        spec = verify_model_spec(raw_spec)
        tokenizers[alias] = AutoTokenizer.from_pretrained(
            spec["path"], local_files_only=True, use_fast=True
        )

    exact: list[dict[str, Any]] = []
    for case in raw_exact:
        answer, counter_answer = case.get("answer"), case.get("counterfactual_answer")
        if not isinstance(answer, str) or not answer or not isinstance(counter_answer, str) or not counter_answer:
            raise ValueError("raw exact cases require answer and counterfactual_answer")
        receivers = {}
        for alias, tokenizer in tokenizers.items():
            variants = {}
            for variant, counterfactual in (("original", False), ("counterfactual", True)):
                rendered = render_case(tokenizer, case, counterfactual=counterfactual)
                suffix_ids = rendered["suffix_ids"]
                variants[variant] = {
                    "prefix_tokens": len(rendered["prefix_ids"]),
                    "suffix_input_ids_sha256": _canonical_sha([suffix_ids]),
                    "suffix_input_count": len(suffix_ids),
                }
            receivers[alias] = variants
        exact.append({
            "case_id": case["id"],
            "category": case["category"],
            "record_count": len(case["records"]),
            "document_sha256": _canonical_sha(case["document"]),
            "counterfactual_document_sha256": _canonical_sha(case["counterfactual_document"]),
            "answer": answer,
            "counterfactual_answer": counter_answer,
            "receivers": receivers,
        })

    natural: list[dict[str, Any]] = []
    for case in raw_natural:
        receivers = {}
        for alias, tokenizer in tokenizers.items():
            rendered = render_natural(tokenizer, case, scored_tokens=64)
            inputs, targets = rendered["continuation_ids"][:-1], rendered["target_ids"]
            receivers[alias] = {
                "prefix_tokens": len(rendered["prefix_ids"]),
                "suffix_input_ids_sha256": _canonical_sha([inputs]),
                "suffix_input_count": len(inputs),
                "target_ids_sha256": _canonical_sha([targets]),
                "target_token_count": len(targets),
            }
        natural.append({
            "document_id": case["id"],
            "article_sha256": case["article_sha256"],
            "document_sha256": case["document_sha256"],
            "training_document_sha256": _canonical_sha(case["document"]),
            "continuation_sha256": case["continuation_sha256"],
            "receivers": receivers,
        })
    return exact, natural


def build_frozen_protocol(
    *,
    manifest: Mapping[str, Any],
    checkpoint_mapping: Mapping[str, Any],
    exact_cases: Sequence[Mapping[str, Any]],
    natural_cases: Sequence[Mapping[str, Any]],
    proof_cases: Sequence[Mapping[str, Any]],
    source_paths: Sequence[str | Path],
) -> dict[str, Any]:
    """Freeze selected edges and untouched renderer-derived final cases."""

    artifacts = _model_fingerprints(manifest)
    models = manifest["models"]
    aliases = tuple(models)
    source_hashes = {}
    execution_source_hashes = {}
    for raw_path in source_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = _file_sha(path)
        source_hashes[str(path)] = digest
        if path.name.startswith("mesh_") and path.name.endswith(".py"):
            if path.name in execution_source_hashes:
                raise ValueError(f"duplicate implementation source basename: {path.name}")
            execution_source_hashes[path.name] = digest
    if not source_hashes:
        raise ValueError("at least one implementation source hash is required")
    edges = {
        f"{source}->{target}": _checkpoint_entry(
            source, target, checkpoint_mapping, models, execution_source_hashes
        )
        for source in aliases
        for target in aliases
        if source != target
    }
    frozen_exact, frozen_natural, quality_ids, test_documents, test_articles = _freeze_cases(
        exact_cases, natural_cases, set(aliases)
    )
    for edge_id, edge in edges.items():
        if set(edge["seen_documents"]) & test_documents:
            raise ValueError(f"selected checkpoint {edge_id} has seen a final test document")
        if set(edge["seen_articles"]) & test_articles:
            raise ValueError(f"selected checkpoint {edge_id} has seen a final test article")

    proof_by_route: dict[str, str] = {}
    for item in proof_cases:
        if not isinstance(item, Mapping):
            raise ValueError("proof cases must be objects")
        route_id, case_id = item.get("route_id"), item.get("case_id")
        if not isinstance(route_id, str) or not isinstance(case_id, str) or not case_id:
            raise ValueError("proof case route_id/case_id is invalid")
        if route_id in proof_by_route:
            raise ValueError(f"duplicate proof case for {route_id}")
        if case_id in quality_ids:
            raise ValueError(f"proof case {case_id} is present in final quality cases")
        proof_by_route[route_id] = case_id

    routes = {}
    expected = expected_routes(aliases)
    if set(proof_by_route) != set(expected):
        raise ValueError("proof cases must cover exactly all 48 frozen routes")
    for route_id, route in expected.items():
        path = route["path"]
        edge_hashes = [edges[f"{source}->{target}"]["checkpoint_sha256"] for source, target in zip(path[:-1], path[1:], strict=True)]
        routes[route_id] = {
            "path": path,
            "edge_checkpoint_sha256s": edge_hashes,
            "proof_case_id": proof_by_route[route_id],
        }
    protocol = {
        "schema_version": SCHEMA_VERSION,
        "manifest_sha256": _canonical_sha(manifest),
        "models": {
            alias: {
                "identity": models[alias]["identity"],
                "model_type": models[alias]["model_type"],
                "artifact_fingerprints": artifacts[alias],
            }
            for alias in aliases
        },
        "edges": edges,
        "routes": routes,
        "exact_cases": frozen_exact,
        "natural_cases": frozen_natural,
        "source_sha256": dict(sorted(source_hashes.items())),
    }
    protocol["protocol_sha256"] = _canonical_sha(protocol)
    return protocol


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--exact-cases", type=Path, required=True)
    parser.add_argument("--natural-cases", type=Path, required=True)
    parser.add_argument("--proof-cases", type=Path, required=True)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument(
        "--pre-rendered-cases", action="store_true",
        help="treat exact/natural case JSON as already rendered frozen manifests",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text())
    exact_cases = json.loads(args.exact_cases.read_text())
    natural_cases = json.loads(args.natural_cases.read_text())
    if not args.pre_rendered_cases:
        exact_cases, natural_cases = render_case_manifests(
            manifest, exact_cases, natural_cases
        )
    protocol = build_frozen_protocol(
        manifest=manifest,
        checkpoint_mapping=json.loads(args.checkpoints.read_text()),
        exact_cases=exact_cases,
        natural_cases=natural_cases,
        proof_cases=json.loads(args.proof_cases.read_text()),
        source_paths=args.source,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    except FileExistsError:
        raise FileExistsError(f"refusing to overwrite frozen protocol: {args.output}") from None
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
