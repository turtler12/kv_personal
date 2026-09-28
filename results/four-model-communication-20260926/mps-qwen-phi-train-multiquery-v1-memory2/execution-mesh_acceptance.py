"""Fail-closed acceptance statistics for the four-model communication mesh."""

from __future__ import annotations

import math
import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

try:
    from .mesh_data import CATEGORIES, score_answer
except ImportError:  # pragma: no cover - standalone script/module loading
    from mesh_data import CATEGORIES, score_answer


SCHEMA_VERSION = "four-model-mesh-acceptance/v2"
MODEL_IDS = ("tinyllama", "qwen3", "phi3", "stablelm")
ORIGINAL_ARMS = (
    "native", "split_native", "mapped", "no_context", "zero", "zero_source",
    "wrong_source",
)
COUNTERFACTUAL_ARMS = ("native", "split_native", "mapped")
CHANNEL_KINDS = {"learned_cache", "approved_learned_latent"}
MODEL_REPOSITORIES = {
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "qwen3": "Qwen/Qwen3-4B-Instruct-2507",
    "phi3": "microsoft/Phi-3.5-mini-instruct",
    "stablelm": "stabilityai/stablelm-2-zephyr-1_6b",
}


@dataclass(frozen=True, slots=True)
class AcceptancePolicy:
    """Frozen quality policy. Any override is an explicitly unqualified smoke."""

    cases_per_category: int = 2048
    nll_documents_per_route: int = 2048
    scored_nll_tokens: int = 64
    retention_limit: float = 0.01
    control_limit: float = 0.20
    nll_limit: float = 0.02
    retention_alpha: float = 0.0125 / 384
    control_alpha: float = 0.0125 / 768
    nll_alpha: float = 0.0125 / 48
    source_benefit_alpha: float = 0.0125 / 48
    bootstrap_seed: int = 20260926
    bootstrap_resamples: int = 100_000
    qualified: bool = True


DEFAULT_POLICY = AcceptancePolicy()


def smoke_policy(
    *, cases_per_category: int = 8, nll_documents_per_route: int = 8, resamples: int = 1_000
) -> AcceptancePolicy:
    """Return a small, always-unqualified policy for tests and numerical smoke."""

    if cases_per_category < 1 or nll_documents_per_route < 1 or resamples < 100:
        raise ValueError("smoke sample sizes must be positive and resamples at least 100")
    return replace(
        DEFAULT_POLICY,
        cases_per_category=cases_per_category,
        nll_documents_per_route=nll_documents_per_route,
        bootstrap_resamples=resamples,
        qualified=False,
    )


def expected_routes(model_ids: Sequence[str] = MODEL_IDS) -> dict[str, dict[str, Any]]:
    """Return the exact 12 direct, 24 two-hop, and 12 round-trip route set."""

    ids = tuple(model_ids)
    if len(ids) != 4 or len(set(ids)) != 4:
        raise ValueError("exactly four distinct model IDs are required")
    routes: dict[str, dict[str, Any]] = {}
    for source in ids:
        for receiver in ids:
            if source == receiver:
                continue
            path = [source, receiver]
            route_id = f"direct:{source}->{receiver}"
            routes[route_id] = {"route_id": route_id, "route_kind": "direct", "path": path}
            for intermediate in ids:
                if intermediate in {source, receiver}:
                    continue
                path = [source, intermediate, receiver]
                route_id = f"two_hop:{source}->{intermediate}->{receiver}"
                routes[route_id] = {
                    "route_id": route_id,
                    "route_kind": "two_hop",
                    "path": path,
                }
            path = [source, receiver, source]
            route_id = f"roundtrip:{source}->{receiver}->{source}"
            routes[route_id] = {
                "route_id": route_id,
                "route_kind": "roundtrip",
                "path": path,
            }
    return routes


def _log_binomial_cdf(x: int, n: int, p: float) -> float:
    if x < 0:
        return -math.inf
    if x >= n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return -math.inf
    terms = [
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
        for k in range(x + 1)
    ]
    largest = max(terms)
    return largest + math.log(sum(math.exp(value - largest) for value in terms))


def clopper_pearson_upper(successes: int, trials: int, alpha: float) -> float:
    """Exact one-sided binomial upper confidence bound without SciPy."""

    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError("require 0 <= successes <= trials and trials > 0")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one")
    if successes == trials:
        return 1.0
    target = math.log(alpha)
    low, high = 0.0, 1.0
    for _ in range(100):
        midpoint = (low + high) / 2.0
        if _log_binomial_cdf(successes, trials, midpoint) > target:
            low = midpoint
        else:
            high = midpoint
    return high


def _finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _validate_frozen_protocol(
    protocol: Mapping[str, Any] | None,
    manifest: Mapping[str, Any] | None,
    model_ids: Sequence[str],
) -> tuple[list[str], dict[str, Any]]:
    if protocol is None:
        return ["default acceptance requires a frozen protocol"], {}
    errors: list[str] = []
    if protocol.get("schema_version") != "four-model-mesh-frozen-protocol/v2":
        errors.append("frozen protocol schema is invalid")
    body = dict(protocol)
    claimed = body.pop("protocol_sha256", None)
    if not _is_sha256(claimed) or claimed != _canonical_sha(body):
        errors.append("frozen protocol digest is invalid")
    if manifest is None:
        errors.append("frozen protocol requires its frozen model manifest")
    elif (
        manifest.get("require_model_integrity") is not True
        or protocol.get("manifest_sha256") != _canonical_sha(manifest)
    ):
        errors.append("frozen protocol model manifest binding is invalid")

    aliases = tuple(model_ids)
    protocol_models = protocol.get("models")
    if not isinstance(protocol_models, Mapping) or set(protocol_models) != set(aliases):
        errors.append("frozen protocol model roster is invalid")
        protocol_models = {}
    else:
        for alias, spec in protocol_models.items():
            fingerprints = spec.get("artifact_fingerprints") if isinstance(spec, Mapping) else None
            frozen_spec = manifest.get("models", {}).get(alias, {}) if manifest is not None else {}
            frozen_artifact = frozen_spec.get("artifact_manifest", {}).get("manifest_sha256")
            if (
                not isinstance(fingerprints, Mapping)
                or not _is_sha256(fingerprints.get("artifact_manifest"))
                or spec.get("identity") != frozen_spec.get("identity")
                or spec.get("model_type") != frozen_spec.get("model_type")
                or fingerprints.get("artifact_manifest") != frozen_artifact
            ):
                errors.append(f"frozen protocol model {alias} lacks artifact fingerprints")
    expected = expected_routes(aliases)
    edges = protocol.get("edges")
    routes = protocol.get("routes")
    required_edges = {f"{a}->{b}" for a in aliases for b in aliases if a != b}
    if not isinstance(edges, Mapping) or set(edges) != required_edges:
        errors.append("frozen protocol must contain exactly 12 directed edges")
        edges = {}
    if not isinstance(routes, Mapping) or set(routes) != set(expected):
        errors.append("frozen protocol must contain exactly the canonical 48 routes")
        routes = {}
    for edge_id, edge in edges.items():
        source, target = edge_id.split("->", 1)
        if (
            not isinstance(edge, Mapping)
            or edge.get("source_model_id") != source
            or edge.get("target_model_id") != target
            or not _is_sha256(edge.get("checkpoint_sha256"))
            or not _is_sha256(edge.get("selection_sha256"))
            or not isinstance(edge.get("seen_documents"), list)
            or not isinstance(edge.get("seen_articles"), list)
            or any(not _is_sha256(value) for value in [*edge.get("seen_documents", []), *edge.get("seen_articles", [])])
            or edge.get("source_artifacts_sha256")
            != protocol_models.get(source, {}).get("artifact_fingerprints", {}).get(
                "artifact_manifest"
            )
            or edge.get("target_artifacts_sha256")
            != protocol_models.get(target, {}).get("artifact_fingerprints", {}).get(
                "artifact_manifest"
            )
        ):
            errors.append(f"frozen edge {edge_id} is invalid")
    for route_id, wanted in expected.items():
        route = routes.get(route_id)
        hashes = (
            [edges.get(f"{a}->{b}", {}).get("checkpoint_sha256") for a, b in zip(wanted["path"][:-1], wanted["path"][1:], strict=True)]
            if edges else []
        )
        if (
            not isinstance(route, Mapping)
            or route.get("path") != wanted["path"]
            or route.get("edge_checkpoint_sha256s") != hashes
            or not isinstance(route.get("proof_case_id"), str)
            or not route.get("proof_case_id")
        ):
            errors.append(f"frozen route {route_id} is invalid")

    exact_container, natural_container = protocol.get("exact_cases"), protocol.get("natural_cases")
    exact_digest = exact_container.get("sha256") if isinstance(exact_container, Mapping) else None
    natural_digest = natural_container.get("sha256") if isinstance(natural_container, Mapping) else None
    exact_cases = exact_container.get("cases") if isinstance(exact_container, Mapping) else None
    natural_cases = natural_container.get("cases") if isinstance(natural_container, Mapping) else None
    if (
        not isinstance(exact_cases, list)
        or exact_digest != _canonical_sha(exact_cases)
        or not isinstance(natural_cases, list)
        or natural_digest != _canonical_sha(natural_cases)
    ):
        errors.append("frozen case manifests or digests are invalid")
        exact_cases, natural_cases = [], []
    exact_by_id = {
        item.get("case_id"): item for item in exact_cases if isinstance(item, Mapping)
    }
    natural_by_id = {
        item.get("document_id"): item for item in natural_cases if isinstance(item, Mapping)
    }
    if len(exact_by_id) != len(exact_cases) or len(natural_by_id) != len(natural_cases):
        errors.append("frozen quality case IDs must be unique")
    for case_id, item in exact_by_id.items():
        receivers = item.get("receivers")
        if (
            not isinstance(case_id, str)
            or item.get("category") not in CATEGORIES
            or item.get("record_count") not in {8, 16, 32}
            or not _is_sha256(item.get("document_sha256"))
            or not _is_sha256(item.get("counterfactual_document_sha256"))
            or not isinstance(item.get("answer"), str)
            or not item.get("answer")
            or not isinstance(item.get("counterfactual_answer"), str)
            or not item.get("counterfactual_answer")
            or item.get("answer") == item.get("counterfactual_answer")
            or not isinstance(receivers, Mapping)
            or set(receivers) != set(aliases)
        ):
            errors.append(f"frozen exact case {case_id!r} is invalid")
            continue
        for variants in receivers.values():
            if not isinstance(variants, Mapping) or set(variants) != {"original", "counterfactual"}:
                errors.append(f"frozen exact case {case_id!r} receiver variants are invalid")
                continue
            for facts in variants.values():
                if not _valid_token_facts(facts):
                    errors.append(f"frozen exact case {case_id!r} token facts are invalid")
    for document_id, item in natural_by_id.items():
        receivers = item.get("receivers")
        if (
            not isinstance(document_id, str)
            or any(not _is_sha256(item.get(field)) for field in (
                "article_sha256", "document_sha256", "training_document_sha256",
                "continuation_sha256"
            ))
            or not isinstance(receivers, Mapping)
            or set(receivers) != set(aliases)
        ):
            errors.append(f"frozen natural case {document_id!r} is invalid")
            continue
        for facts in receivers.values():
            if (
                not _valid_token_facts(facts)
                or facts.get("suffix_input_count") != 64
                or facts.get("target_token_count") != 64
                or not _is_sha256(facts.get("target_ids_sha256"))
            ):
                errors.append(f"frozen natural case {document_id!r} token facts are invalid")
    quality_ids = set(exact_by_id) | set(natural_by_id)
    proof_ids = [route.get("proof_case_id") for route in routes.values() if isinstance(route, Mapping)]
    if len(proof_ids) != len(set(proof_ids)) or quality_ids.intersection(proof_ids):
        errors.append("transport proof cases must be unique and excluded from quality cases")
    test_documents = {
        value
        for item in exact_cases
        if isinstance(item, Mapping)
        for value in (item.get("document_sha256"), item.get("counterfactual_document_sha256"))
    } | {
        item.get("training_document_sha256")
        for item in natural_cases if isinstance(item, Mapping)
    }
    test_articles = {
        item.get("article_sha256") for item in natural_cases if isinstance(item, Mapping)
    }
    for edge_id, edge in edges.items():
        if set(edge.get("seen_documents", [])).intersection(test_documents):
            errors.append(f"frozen edge {edge_id} has seen a final test document")
        if set(edge.get("seen_articles", [])).intersection(test_articles):
            errors.append(f"frozen edge {edge_id} has seen a final test article")
    source_hashes = protocol.get("source_sha256")
    if (
        not isinstance(source_hashes, Mapping)
        or not source_hashes
        or any(not isinstance(path, str) or not _is_sha256(digest) for path, digest in source_hashes.items())
    ):
        errors.append("frozen protocol implementation source hashes are invalid")
    return errors, {
        "routes": routes,
        "exact": exact_by_id,
        "natural": natural_by_id,
        "models": protocol_models,
        "quality_ids": quality_ids,
    }


def _valid_token_facts(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and isinstance(value.get("prefix_tokens"), int)
        and not isinstance(value.get("prefix_tokens"), bool)
        and value.get("prefix_tokens", 0) > 0
        and isinstance(value.get("suffix_input_count"), int)
        and not isinstance(value.get("suffix_input_count"), bool)
        and value.get("suffix_input_count", 0) > 0
        and _is_sha256(value.get("suffix_input_ids_sha256"))
    )


def _invalid(errors: Sequence[str], policy: AcceptancePolicy) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "passed": False,
        "qualified": False,
        "outcome": "invalid_experiment",
        "validation_errors": list(errors),
        "policy": asdict(policy),
        "gates": [],
    }


def _validate_models(
    models: Sequence[Mapping[str, Any]], frozen_manifest: Mapping[str, Any] | None = None
) -> tuple[list[str], dict[str, Mapping[str, Any]]]:
    errors: list[str] = []
    by_id: dict[str, Mapping[str, Any]] = {}
    for model in models:
        model_id = model.get("model_id")
        if model_id in by_id:
            errors.append(f"duplicate model_id {model_id!r}")
        elif isinstance(model_id, str):
            by_id[model_id] = model
        else:
            errors.append("model_id must be a string")
    frozen_models = frozen_manifest.get("models") if frozen_manifest is not None else None
    if frozen_manifest is not None and (
        not isinstance(frozen_models, Mapping) or len(frozen_models) != 4
    ):
        errors.append("frozen manifest must contain exactly four models")
        frozen_models = {}
    expected_ids = (
        set(frozen_models) if isinstance(frozen_models, Mapping) else set(MODEL_IDS)
    )
    if set(by_id) != expected_ids:
        errors.append(f"model IDs must be exactly {sorted(expected_ids)}")
    types = [model.get("model_type") for model in by_id.values()]
    if len(types) != 4 or any(not isinstance(value, str) or not value for value in types):
        errors.append("every model requires a non-empty model_type")
    elif len(set(types)) != 4:
        errors.append("the four model_type values must be distinct")
    frozen_types: set[str] = set()
    frozen_identities: set[str] = set()
    for model_id, model in by_id.items():
        snapshot = model.get("snapshot")
        if frozen_manifest is None:
            if model_id not in MODEL_REPOSITORIES:
                errors.append(f"model {model_id} is not in the compatibility roster")
                continue
            expected_identity = f"{MODEL_REPOSITORIES[model_id]}@"
            revision = snapshot.removeprefix(expected_identity) if isinstance(snapshot, str) else ""
            identity_matches = isinstance(snapshot, str) and snapshot.startswith(expected_identity)
        else:
            spec = frozen_models.get(model_id) if isinstance(frozen_models, Mapping) else None
            expected_snapshot = spec.get("identity") if isinstance(spec, Mapping) else None
            expected_type = spec.get("model_type") if isinstance(spec, Mapping) else None
            identity_matches = snapshot == expected_snapshot
            revision = str(snapshot).rsplit("@", 1)[-1] if isinstance(snapshot, str) else ""
            if model.get("model_type") != expected_type:
                errors.append(f"model {model_id} model_type differs from frozen manifest")
            if isinstance(expected_type, str):
                frozen_types.add(expected_type)
            if isinstance(expected_snapshot, str):
                frozen_identities.add(expected_snapshot)
        if (
            not isinstance(snapshot, str)
            or not identity_matches
            or "@" not in snapshot
            or "/" not in snapshot.rsplit("@", 1)[0]
            or len(revision) not in {40, 64}
            or any(character not in "0123456789abcdef" for character in revision.lower())
        ):
            errors.append(f"model {model_id} snapshot must be canonical repo@revision")
    if frozen_manifest is not None and (len(frozen_types) != 4 or len(frozen_identities) != 4):
        errors.append("frozen manifest models must have four distinct types and identities")
    return errors, by_id


def _validate_routes(
    routes: Sequence[Mapping[str, Any]], model_ids: Sequence[str]
) -> tuple[list[str], dict[str, Mapping[str, Any]]]:
    errors: list[str] = []
    expected = expected_routes(model_ids)
    by_id: dict[str, Mapping[str, Any]] = {}
    for route in routes:
        route_id = route.get("route_id")
        if not isinstance(route_id, str):
            errors.append("route_id must be a string")
            continue
        if route_id in by_id:
            errors.append(f"duplicate route {route_id}")
            continue
        by_id[route_id] = route
    missing, extra = set(expected) - set(by_id), set(by_id) - set(expected)
    if missing or extra:
        errors.append(f"route matrix differs: missing={sorted(missing)}, extra={sorted(extra)}")
    for route_id in sorted(set(expected) & set(by_id)):
        route, wanted = by_id[route_id], expected[route_id]
        if route.get("route_kind") != wanted["route_kind"] or route.get("path") != wanted["path"]:
            errors.append(f"route {route_id} kind/path does not match the canonical matrix")
        kinds = route.get("channel_kinds")
        if (
            not isinstance(kinds, list)
            or len(kinds) != len(wanted["path"]) - 1
            or any(kind not in CHANNEL_KINDS for kind in kinds)
        ):
            errors.append(f"route {route_id} has unsupported or incomplete channel kinds")
        if route.get("enabled") is not True or route.get("native_fallback") is not False:
            errors.append(f"route {route_id} must be enabled with native_fallback=false")
    return errors, by_id


def _expected_arms(variant: str) -> tuple[str, ...]:
    if variant == "original":
        return ORIGINAL_ARMS
    if variant == "counterfactual":
        return COUNTERFACTUAL_ARMS
    raise ValueError(f"unknown variant {variant!r}")


def _validate_trace(
    row: Mapping[str, Any],
    route: Mapping[str, Any],
    *,
    token_facts: Mapping[str, Any] | None = None,
    edge_checkpoint_sha256s: Sequence[str] | None = None,
    model_artifacts_sha256: str | None = None,
) -> list[str]:
    errors: list[str] = []
    trace = row.get("forward_trace")
    if not isinstance(trace, list):
        return ["forward_trace must be a list"]
    transfer_trace = row.get("transfer_trace")
    if not isinstance(transfer_trace, list):
        return ["transfer_trace must be a list"]
    arm = row.get("arm")
    learned = arm in {"mapped", "wrong_source", "zero_source"}
    if learned:
        final_model = route["path"][-1]
        if not trace:
            errors.append("learned forward_trace must contain final receiver calls")
        for stage_index, stage in enumerate(trace):
            if not isinstance(stage, Mapping):
                errors.append("forward_trace stages must be objects")
                continue
            if (
                stage.get("model_id") != final_model
                or stage.get("used_native_prefix") is not False
                or stage.get("generated_native_prefix") is not False
                or stage.get("prefix_tokens_forwarded") != 0
                or not isinstance(stage.get("input_tokens"), int)
                or stage.get("input_tokens", 0) <= 0
            ):
                errors.append("learned trace used an unexpected model or native prefix")
            if token_facts is not None:
                expected_count = (
                    token_facts.get("suffix_input_count") if stage_index == 0 else 1
                )
                expected_cache = token_facts.get("prefix_tokens")
                if stage_index:
                    previous = trace[stage_index - 1]
                    if isinstance(previous, Mapping):
                        previous_cache = previous.get("cache_seq_length")
                        previous_count = previous.get("input_tokens")
                        if isinstance(previous_cache, int) and isinstance(previous_count, int):
                            expected_cache = previous_cache + previous_count
                if (
                    stage.get("cache_present") is not True
                    or stage.get("cache_seq_length") != expected_cache
                    or stage.get("input_tokens") != expected_count
                    or stage.get("model_artifacts_sha256") != model_artifacts_sha256
                    or not _is_sha256(stage.get("input_ids_sha256"))
                    or (
                        stage_index == 0
                        and stage.get("input_ids_sha256")
                        != token_facts.get("suffix_input_ids_sha256")
                    )
                ):
                    errors.append(f"forward_trace stage {stage_index} differs from frozen token facts")
        edges = list(zip(route["path"][:-1], route["path"][1:], strict=True))
        if len(transfer_trace) != len(edges):
            errors.append("transfer_trace does not contain exactly one entry per route edge")
        for edge_index, ((source, target), transfer) in enumerate(
            zip(edges, transfer_trace, strict=False)
        ):
            if not isinstance(transfer, Mapping):
                errors.append(f"transfer_trace edge {edge_index} must be an object")
                continue
            hash_fields = ("adapter_sha256", "source_cache_sha256", "target_cache_sha256")
            hashes_valid = all(_is_sha256(transfer.get(field)) for field in hash_fields)
            if (
                transfer.get("source_model_id") != source
                or transfer.get("target_model_id") != target
                or transfer.get("source_rope_removed") is not True
                or transfer.get("semantic_alignment_applied") is not True
                or transfer.get("target_rope_applied") is not True
                or transfer.get("intermediate_lm_forwarded") is not False
                or not hashes_valid
            ):
                errors.append(f"transfer_trace edge {edge_index} lacks cache-conversion evidence")
            expected_intervention = (
                "zero_content" if arm == "zero_source" and edge_index == 0 else "none"
            )
            if transfer.get("source_cache_intervention") != expected_intervention:
                errors.append(
                    f"transfer_trace edge {edge_index} has wrong source cache intervention"
                )
            if edge_checkpoint_sha256s is not None and edge_index < len(edge_checkpoint_sha256s):
                wanted = edge_checkpoint_sha256s[edge_index]
                if transfer.get("adapter_sha256") != wanted or transfer.get("checkpoint_sha256") != wanted:
                    errors.append(f"transfer_trace edge {edge_index} uses an unfrozen checkpoint")
            if (
                edge_checkpoint_sha256s is not None
                and edge_index
                and isinstance(transfer_trace[edge_index - 1], Mapping)
            ):
                if transfer_trace[edge_index - 1].get("target_cache_sha256") != transfer.get("source_cache_sha256"):
                    errors.append(f"transfer_trace edge {edge_index} breaks cache continuity")
    elif transfer_trace:
        errors.append("non-learned rows must not claim cache-transfer edges")
    if learned and (row.get("target_context_prefilled") is not False or row.get("native_fallback") is not False):
        errors.append("learned row used target context prefill or native fallback")
    return errors


def _validate_exact_rows(
    rows: Sequence[Mapping[str, Any]],
    routes: Mapping[str, Mapping[str, Any]],
    policy: AcceptancePolicy,
    frozen: Mapping[str, Any] | None = None,
) -> tuple[list[str], dict[tuple[str, str, str, str], Mapping[str, Any]]]:
    errors: list[str] = []
    indexed: dict[tuple[str, str, str, str], Mapping[str, Any]] = {}
    required = {
        "route_id", "case_id", "category", "record_count", "variant", "arm",
        "response", "gold", "terminated", "source_model_id", "receiver_model_id",
        "measurement_id", "producer_process_id", "receiver_process_id",
        "target_context_prefilled", "native_fallback", "forward_trace", "transfer_trace",
    }
    for index, row in enumerate(rows):
        missing = required - set(row)
        if missing:
            errors.append(f"exact row {index} missing {sorted(missing)}")
            continue
        route_id, case_id = row["route_id"], row["case_id"]
        variant, arm = row["variant"], row["arm"]
        if route_id not in routes:
            errors.append(f"exact row {index} has unknown route {route_id!r}")
            continue
        try:
            allowed_arms = _expected_arms(str(variant))
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if arm not in allowed_arms:
            errors.append(f"exact row {index} arm {arm!r} is invalid for {variant}")
            continue
        if row["category"] not in CATEGORIES or row["record_count"] not in {8, 16, 32}:
            errors.append(f"exact row {index} has invalid category or record_count")
        for field in ("case_id", "response", "gold", "measurement_id"):
            if not isinstance(row[field], str) or (field != "response" and not row[field]):
                errors.append(f"exact row {index} {field} must be a string")
        if not isinstance(row["terminated"], bool):
            errors.append(f"exact row {index} terminated must be boolean")
        if not isinstance(row["producer_process_id"], int) or not isinstance(
            row["receiver_process_id"], int
        ):
            errors.append(f"exact row {index} process IDs must be integers")
        for field in ("target_context_prefilled", "native_fallback"):
            if not isinstance(row[field], bool):
                errors.append(f"exact row {index} {field} must be boolean")
        route = routes[str(route_id)]
        final_model, source_model = route["path"][-1], route["path"][0]
        if row["receiver_model_id"] != final_model:
            errors.append(f"exact row {index} receiver_model_id is mislabeled")
        expected_source = final_model if arm in {"native", "split_native"} else source_model
        if row["source_model_id"] != expected_source:
            errors.append(f"exact row {index} source_model_id is mislabeled for {arm}")
        frozen_case = frozen.get(str(case_id)) if frozen is not None else None
        if frozen is not None:
            if not isinstance(frozen_case, Mapping):
                errors.append(f"exact row {index} is absent from the frozen case manifest")
            elif (
                row["category"] != frozen_case.get("category")
                or row["record_count"] != frozen_case.get("record_count")
            ):
                errors.append(f"exact row {index} differs from frozen case metadata")
            else:
                wanted_gold = frozen_case.get(
                    "counterfactual_answer" if variant == "counterfactual" else "answer"
                )
                if row["gold"] != wanted_gold:
                    errors.append(f"exact row {index} gold differs from frozen answer")
        facts_variant = "counterfactual" if arm == "wrong_source" else str(variant)
        receiver_facts = (
            frozen_case.get("receivers", {}).get(final_model, {}).get(facts_variant)
            if isinstance(frozen_case, Mapping) else None
        )
        frozen_route = route.get("_frozen", {})
        errors.extend(
            f"exact row {index}: {message}"
            for message in _validate_trace(
                row,
                route,
                token_facts=receiver_facts,
                edge_checkpoint_sha256s=frozen_route.get("edge_checkpoint_sha256s"),
                model_artifacts_sha256=route.get("_model_artifacts_sha256"),
            )
        )
        key = (str(route_id), str(case_id), str(variant), str(arm))
        if key in indexed:
            errors.append(f"duplicate exact row {key}")
        indexed[key] = row

    reference_cases: dict[str, set[str]] = {}
    reference_metadata: dict[tuple[str, str], tuple[str, int, str, str]] = {}
    for route_id in routes:
        for category in CATEGORIES:
            case_ids = {
                case_id
                for rid, case_id, variant, arm in indexed
                if rid == route_id and category == indexed[(rid, case_id, variant, arm)]["category"]
            }
            if len(case_ids) != policy.cases_per_category:
                errors.append(
                    f"route {route_id} category {category} has {len(case_ids)} cases; "
                    f"expected {policy.cases_per_category}"
                )
            if category not in reference_cases:
                reference_cases[category] = case_ids
            elif case_ids != reference_cases[category]:
                errors.append(f"route {route_id} category {category} uses a different frozen case set")
            record_counts = [
                sum(
                    1
                    for case_id in case_ids
                    if indexed.get((route_id, case_id, "original", "native"), {}).get("record_count")
                    == count
                )
                for count in (8, 16, 32)
            ]
            if record_counts and max(record_counts) - min(record_counts) > 1:
                errors.append(f"route {route_id} category {category} record counts are unbalanced")
            for case_id in case_ids:
                for variant in ("original", "counterfactual"):
                    actual = {
                        arm for rid, cid, var, arm in indexed if (rid, cid, var) == (route_id, case_id, variant)
                    }
                    expected = set(_expected_arms(variant))
                    if actual != expected:
                        errors.append(
                            f"case {route_id}/{case_id}/{variant} arms differ: "
                            f"missing={sorted(expected-actual)}, extra={sorted(actual-expected)}"
                        )
                original_native = indexed.get((route_id, case_id, "original", "native"))
                counter_native = indexed.get((route_id, case_id, "counterfactual", "native"))
                if original_native is None or counter_native is None:
                    continue
                original_gold = original_native.get("gold")
                counter_gold = counter_native.get("gold")
                if original_gold == counter_gold:
                    errors.append(f"case {route_id}/{case_id} counterfactual gold did not change")
                metadata = (
                    category,
                    int(original_native["record_count"]),
                    str(original_gold),
                    str(counter_gold),
                )
                metadata_key = (category, case_id)
                if metadata_key not in reference_metadata:
                    reference_metadata[metadata_key] = metadata
                elif reference_metadata[metadata_key] != metadata:
                    errors.append(f"route {route_id}/{case_id} differs from frozen case metadata")
                for variant in ("original", "counterfactual"):
                    golds = {
                        indexed[(route_id, case_id, variant, arm)]["gold"]
                        for arm in _expected_arms(variant)
                        if (route_id, case_id, variant, arm) in indexed
                    }
                    if len(golds) != 1:
                        errors.append(f"case {route_id}/{case_id}/{variant} has inconsistent gold")
                    native = indexed.get((route_id, case_id, variant, "native"))
                    split = indexed.get((route_id, case_id, variant, "split_native"))
                    if native and split and (
                        native["response"] != split["response"]
                        or native["terminated"] != split["terminated"]
                    ):
                        errors.append(f"case {route_id}/{case_id}/{variant} split_native differs")
                wrong_source = indexed.get((route_id, case_id, "original", "wrong_source"))
                counter_mapped = indexed.get((route_id, case_id, "counterfactual", "mapped"))
                if wrong_source and counter_mapped and any(
                    wrong_source[field] != counter_mapped[field]
                    for field in (
                        "response",
                        "terminated",
                        "measurement_id",
                        "producer_process_id",
                        "receiver_process_id",
                        "forward_trace",
                        "transfer_trace",
                    )
                ):
                    errors.append(
                        f"case {route_id}/{case_id} wrong_source must reference the "
                        "counterfactual mapped execution"
                    )
    if frozen is not None:
        observed_cases = {case_id for _, case_id, _, _ in indexed}
        if observed_cases != set(frozen):
            errors.append("exact rows do not use exactly the frozen case manifest")
    return errors, indexed


def _validate_transport(
    evidence: Sequence[Mapping[str, Any]],
    routes: Mapping[str, Mapping[str, Any]],
    frozen: Mapping[str, Any] | None = None,
) -> list[str]:
    errors: list[str] = []
    by_route: dict[str, Mapping[str, Any]] = {}
    for item in evidence:
        route_id = item.get("route_id")
        if not isinstance(route_id, str) or route_id in by_route:
            errors.append(f"invalid or duplicate transport evidence route {route_id!r}")
            continue
        by_route[route_id] = item
    if set(by_route) != set(routes):
        errors.append(
            f"transport evidence route set differs: missing={sorted(set(routes)-set(by_route))}, "
            f"extra={sorted(set(by_route)-set(routes))}"
        )
    for route_id, item in by_route.items():
        if item.get("transport_verified") is not True:
            errors.append(f"route {route_id} transport is not verified")
        producer, receiver = item.get("producer_process_id"), item.get("receiver_process_id")
        if not isinstance(producer, int) or not isinstance(receiver, int) or producer == receiver:
            errors.append(f"route {route_id} lacks independent receiver-process evidence")
        left, right = item.get("in_memory_output_sha256"), item.get("loaded_output_sha256")
        if not isinstance(left, str) or len(left) != 64 or left != right:
            errors.append(f"route {route_id} serialized output differs from in-memory output")
        message_hash = item.get("serialized_message_sha256")
        if not isinstance(message_hash, str) or len(message_hash) != 64:
            errors.append(f"route {route_id} has invalid serialized message hash")
        if not isinstance(item.get("excluded_case_id"), str) or not item.get("excluded_case_id"):
            errors.append(f"route {route_id} lacks an excluded transport case ID")
        if frozen is not None and route_id in frozen:
            binding = frozen[route_id]
            edge_hashes = binding.get("edge_checkpoint_sha256s")
            if item.get("excluded_case_id") != binding.get("proof_case_id"):
                errors.append(f"route {route_id} used the wrong frozen transport proof case")
            if item.get("edge_checkpoint_sha256s") != edge_hashes:
                errors.append(f"route {route_id} proof checkpoint chain differs from frozen protocol")
            proof_row = dict(item)
            proof_row["arm"] = "mapped"
            proof_row["forward_trace"] = []
            trace_errors = _validate_transfer_only(
                proof_row.get("transfer_trace"), routes[route_id], edge_hashes
            )
            errors.extend(f"route {route_id} proof: {message}" for message in trace_errors)
            cache_hash = item.get("final_cache_sha256")
            if (
                not _is_sha256(cache_hash)
                or cache_hash != item.get("in_memory_cache_sha256")
                or cache_hash != item.get("loaded_cache_sha256")
            ):
                errors.append(f"route {route_id} serialized cache differs from in-memory cache")
            if item.get("quality_certified") is not False:
                errors.append(f"route {route_id} proof must not pre-claim quality certification")
    return errors


def _validate_transfer_only(
    transfer_trace: Any,
    route: Mapping[str, Any],
    edge_hashes: Sequence[str] | None,
) -> list[str]:
    row = {
        "arm": "mapped",
        "forward_trace": [{
            "model_id": route["path"][-1], "used_native_prefix": False,
            "generated_native_prefix": False, "prefix_tokens_forwarded": 0,
            "input_tokens": 1,
        }],
        "transfer_trace": transfer_trace,
        "target_context_prefilled": False,
        "native_fallback": False,
    }
    return [
        error for error in _validate_trace(
            row, route, edge_checkpoint_sha256s=edge_hashes
        ) if "forward_trace" not in error and "unexpected model" not in error
    ]


def _validate_nll_rows(
    rows: Sequence[Mapping[str, Any]], routes: Mapping[str, Mapping[str, Any]], policy: AcceptancePolicy,
    frozen: Mapping[str, Any] | None = None,
) -> tuple[list[str], dict[str, list[Mapping[str, Any]]]]:
    errors: list[str] = []
    by_route: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    required = {
        "route_id", "document_id", "article_sha256", "document_sha256",
        "continuation_sha256", "scored_tokens", "native_nll", "mapped_nll",
        "zero_source_nll", "zero_source_forward_trace", "zero_source_transfer_trace",
        "producer_process_id", "receiver_process_id",
        "target_context_prefilled", "native_fallback", "forward_trace", "transfer_trace",
    }
    for index, row in enumerate(rows):
        missing = required - set(row)
        if missing:
            errors.append(f"NLL row {index} missing {sorted(missing)}")
            continue
        route_id = row["route_id"]
        if route_id not in routes:
            errors.append(f"NLL row {index} has unknown route")
            continue
        key = (str(route_id), str(row["document_id"]))
        if key in seen:
            errors.append(f"duplicate NLL row {key}")
        seen.add(key)
        if row["scored_tokens"] != policy.scored_nll_tokens:
            errors.append(f"NLL row {index} must score exactly {policy.scored_nll_tokens} tokens")
        if (
            not _finite_number(row["native_nll"])
            or not _finite_number(row["mapped_nll"])
            or not _finite_number(row["zero_source_nll"])
        ):
            errors.append(f"NLL row {index} contains non-finite NLL")
        for field in ("article_sha256", "document_sha256", "continuation_sha256"):
            value = row[field]
            if not isinstance(value, str) or len(value) != 64:
                errors.append(f"NLL row {index} has invalid {field}")
        if not isinstance(row["producer_process_id"], int) or not isinstance(
            row["receiver_process_id"], int
        ):
            errors.append(f"NLL row {index} process IDs must be integers")
        if row["target_context_prefilled"] is not False or row["native_fallback"] is not False:
            errors.append(f"NLL row {index} used target prefill or fallback")
        trace_row = dict(row)
        trace_row["arm"] = "mapped"
        frozen_case = frozen.get(str(row["document_id"])) if frozen is not None else None
        if frozen is not None:
            if not isinstance(frozen_case, Mapping):
                errors.append(f"NLL row {index} is absent from the frozen case manifest")
            elif any(row[field] != frozen_case.get(field) for field in (
                "article_sha256", "document_sha256", "continuation_sha256"
            )):
                errors.append(f"NLL row {index} differs from frozen document fingerprints")
        receiver = routes[str(route_id)]["path"][-1]
        token_facts = (
            frozen_case.get("receivers", {}).get(receiver)
            if isinstance(frozen_case, Mapping) else None
        )
        if frozen is not None and isinstance(token_facts, Mapping):
            if row.get("target_ids_sha256") != token_facts.get("target_ids_sha256"):
                errors.append(f"NLL row {index} target IDs differ from frozen labels")
        errors.extend(
            f"NLL row {index}: {message}"
            for message in _validate_trace(
                trace_row,
                routes[str(route_id)],
                token_facts=token_facts,
                edge_checkpoint_sha256s=routes[str(route_id)].get("_frozen", {}).get(
                    "edge_checkpoint_sha256s"
                ),
                model_artifacts_sha256=routes[str(route_id)].get(
                    "_model_artifacts_sha256"
                ),
            )
        )
        zero_trace_row = dict(row)
        zero_trace_row.update(
            arm="zero_source",
            forward_trace=row["zero_source_forward_trace"],
            transfer_trace=row["zero_source_transfer_trace"],
        )
        errors.extend(
            f"NLL row {index} zero-source: {message}"
            for message in _validate_trace(
                zero_trace_row,
                routes[str(route_id)],
                token_facts=token_facts,
                edge_checkpoint_sha256s=routes[str(route_id)].get("_frozen", {}).get(
                    "edge_checkpoint_sha256s"
                ),
                model_artifacts_sha256=routes[str(route_id)].get(
                    "_model_artifacts_sha256"
                ),
            )
        )
        by_route[str(route_id)].append(row)
    article_sets: list[set[str]] = []
    for route_id in routes:
        route_rows = by_route.get(route_id, [])
        if len(route_rows) != policy.nll_documents_per_route:
            errors.append(
                f"route {route_id} has {len(route_rows)} NLL documents; "
                f"expected {policy.nll_documents_per_route}"
            )
        article_sets.append({str(row["article_sha256"]) for row in route_rows})
        if len(article_sets[-1]) != len(route_rows):
            errors.append(f"route {route_id} NLL rows are not article-disjoint")
    if article_sets and any(values != article_sets[0] for values in article_sets[1:]):
        errors.append("NLL routes do not use the identical frozen article set")
    if frozen is not None:
        observed_documents = {str(row["document_id"]) for row in rows if "document_id" in row}
        if observed_documents != set(frozen):
            errors.append("NLL rows do not use exactly the frozen natural case manifest")
    return errors, by_route


def _bootstrap_upper(
    deltas: Sequence[float], *, seed: int, resamples: int, alpha: float
) -> dict[str, Any]:
    import numpy as np

    values = np.asarray(deltas, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("bootstrap deltas must be a non-empty finite vector")
    rng = np.random.default_rng(seed)
    means = np.empty(resamples, dtype=np.float64)
    chunk = min(2_000, resamples)
    for start in range(0, resamples, chunk):
        stop = min(start + chunk, resamples)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        means[start:stop] = values[indices].mean(axis=1)
    means.sort()
    rank = math.ceil((1.0 - alpha) * (resamples + 1)) - 1
    if rank >= resamples:
        return {
            "upper": math.inf,
            "rank": rank,
            "mc_probability_resolution": 1.0 / (resamples + 1),
            "mc_value_resolution": math.inf,
            "resolution_sufficient": False,
        }
    upper = float(means[rank])
    neighbor = float(means[min(rank + 1, resamples - 1)])
    previous = float(means[max(rank - 1, 0)])
    return {
        "upper": upper,
        "rank": rank,
        "mc_probability_resolution": 1.0 / (resamples + 1),
        "mc_value_resolution": max(neighbor - upper, upper - previous),
        "resolution_sufficient": True,
    }


def build_acceptance_report(
    *,
    models: Sequence[Mapping[str, Any]],
    routes: Sequence[Mapping[str, Any]],
    exact_rows: Sequence[Mapping[str, Any]],
    nll_rows: Sequence[Mapping[str, Any]],
    transport_evidence: Sequence[Mapping[str, Any]],
    policy: AcceptancePolicy = DEFAULT_POLICY,
    frozen_manifest: Mapping[str, Any] | None = None,
    frozen_protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate all mesh artifacts and evaluate multiplicity-corrected gates."""

    errors, model_map = _validate_models(models, frozen_manifest)
    if model_map:
        route_model_ids = tuple(model_map)
    elif frozen_manifest is not None and isinstance(frozen_manifest.get("models"), Mapping):
        route_model_ids = tuple(frozen_manifest["models"])
    else:
        route_model_ids = MODEL_IDS
    route_errors, route_map = _validate_routes(routes, route_model_ids)
    errors.extend(route_errors)
    frozen: dict[str, Any] = {}
    if frozen_protocol is not None or policy == DEFAULT_POLICY:
        protocol_errors, frozen = _validate_frozen_protocol(
            frozen_protocol, frozen_manifest, route_model_ids
        )
        errors.extend(protocol_errors)
        if not protocol_errors and frozen:
            route_map = {
                route_id: dict(route) | {
                    "_frozen": frozen["routes"][route_id],
                    "_model_artifacts_sha256": frozen["models"][route["path"][-1]][
                        "artifact_fingerprints"
                    ]["artifact_manifest"],
                }
                for route_id, route in route_map.items()
            }
    if not route_errors:
        exact_errors, indexed = _validate_exact_rows(
            exact_rows, route_map, policy, frozen.get("exact")
        )
        nll_errors, nll_by_route = _validate_nll_rows(
            nll_rows, route_map, policy, frozen.get("natural")
        )
        errors.extend(exact_errors)
        errors.extend(nll_errors)
        errors.extend(_validate_transport(
            transport_evidence, route_map, frozen.get("routes")
        ))
    else:
        indexed, nll_by_route = {}, {}
    if errors:
        return _invalid(errors, policy)

    gates: list[dict[str, Any]] = []
    for route_id in sorted(route_map):
        for category in CATEGORIES:
            case_ids = sorted(
                {
                    case_id
                    for rid, case_id, variant, arm in indexed
                    if rid == route_id
                    and variant == "original"
                    and arm == "native"
                    and indexed[(rid, case_id, variant, arm)]["category"] == category
                }
            )
            for variant in ("original", "counterfactual"):
                native_correct = []
                mapped_correct = []
                for case_id in case_ids:
                    native = indexed[(route_id, case_id, variant, "native")]
                    mapped = indexed[(route_id, case_id, variant, "mapped")]
                    native_correct.append(score_answer(str(native["response"]), str(native["gold"]), bool(native["terminated"])))
                    mapped_correct.append(score_answer(str(mapped["response"]), str(mapped["gold"]), bool(mapped["terminated"])))
                trials = sum(native_correct)
                losses = sum(n_ok and not m_ok for n_ok, m_ok in zip(native_correct, mapped_correct, strict=True))
                bound = clopper_pearson_upper(losses, trials, policy.retention_alpha) if trials else 1.0
                deficit = sum(native_correct) / len(case_ids) - sum(mapped_correct) / len(case_ids)
                native_accuracy = sum(native_correct) / len(case_ids)
                passed = (
                    native_accuracy >= 0.90
                    and bound <= policy.retention_limit
                    and deficit <= policy.retention_limit
                )
                gates.append(
                    {
                        "name": "retention",
                        "route_id": route_id,
                        "category": category,
                        "variant": variant,
                        "passed": passed,
                        "native_correct_trials": trials,
                        "conditional_losses": losses,
                        "native_accuracy": native_accuracy,
                        "cp_upper": bound,
                        "net_deficit": deficit,
                    }
                )
            for arm in ("no_context", "zero", "zero_source", "wrong_source"):
                successes = 0
                for case_id in case_ids:
                    row = indexed[(route_id, case_id, "original", arm)]
                    successes += score_answer(str(row["response"]), str(row["gold"]), bool(row["terminated"]))
                bound = clopper_pearson_upper(successes, len(case_ids), policy.control_alpha)
                gates.append(
                    {
                        "name": "control",
                        "route_id": route_id,
                        "category": category,
                        "arm": arm,
                        "passed": bound <= policy.control_limit,
                        "successes": successes,
                        "trials": len(case_ids),
                        "cp_upper": bound,
                    }
                )

    for route_index, route_id in enumerate(sorted(route_map)):
        rows = nll_by_route[route_id]
        deltas = [float(row["mapped_nll"]) - float(row["native_nll"]) for row in rows]
        point = sum(deltas) / len(deltas)
        bootstrap = _bootstrap_upper(
            deltas,
            seed=policy.bootstrap_seed + route_index,
            resamples=policy.bootstrap_resamples,
            alpha=policy.nll_alpha,
        )
        near_boundary = (
            bootstrap["resolution_sufficient"]
            and bootstrap["upper"] <= policy.nll_limit
            and policy.nll_limit - bootstrap["upper"] <= bootstrap["mc_value_resolution"]
        )
        gates.append(
            {
                "name": "natural_nll",
                "route_id": route_id,
                "passed": (
                    point <= policy.nll_limit
                    and bootstrap["upper"] <= policy.nll_limit
                    and bootstrap["resolution_sufficient"]
                    and not near_boundary
                ),
                "point_delta": point,
                "bootstrap": bootstrap,
                "near_boundary": near_boundary,
            }
        )
        source_benefit_deltas = [
            float(row["mapped_nll"]) - float(row["zero_source_nll"])
            for row in rows
        ]
        source_benefit_point = sum(source_benefit_deltas) / len(source_benefit_deltas)
        source_benefit_bootstrap = _bootstrap_upper(
            source_benefit_deltas,
            seed=policy.bootstrap_seed + len(route_map) + route_index,
            resamples=policy.bootstrap_resamples,
            alpha=policy.source_benefit_alpha,
        )
        source_near_boundary = (
            source_benefit_bootstrap["resolution_sufficient"]
            and source_benefit_bootstrap["upper"] < 0.0
            and -source_benefit_bootstrap["upper"]
            <= source_benefit_bootstrap["mc_value_resolution"]
        )
        gates.append(
            {
                "name": "source_cache_benefit",
                "route_id": route_id,
                "passed": (
                    source_benefit_point < 0.0
                    and source_benefit_bootstrap["upper"] < 0.0
                    and source_benefit_bootstrap["resolution_sufficient"]
                    and not source_near_boundary
                ),
                "point_delta": source_benefit_point,
                "bootstrap": source_benefit_bootstrap,
                "near_boundary": source_near_boundary,
            }
        )

    statistical_pass = all(gate["passed"] for gate in gates)
    qualified = (
        policy == DEFAULT_POLICY
        and policy.qualified
        and frozen_protocol is not None
        and not errors
    )
    passed = statistical_pass and qualified
    return {
        "schema_version": SCHEMA_VERSION,
        "passed": passed,
        "qualified": qualified,
        "outcome": "pass" if passed else ("smoke_unqualified" if statistical_pass else "fail"),
        "validation_errors": [],
        "policy": asdict(policy),
        "route_counts": {"direct": 12, "two_hop": 24, "roundtrip": 12, "total": 48},
        "gates": gates,
    }
