"""Tests for strict four-model mesh acceptance."""

from __future__ import annotations

import math
import hashlib
import json
from dataclasses import replace
from typing import Any

from router.research.real_kv_transfer.mesh_acceptance import (
    COUNTERFACTUAL_ARMS,
    AcceptancePolicy,
    MODEL_IDS,
    ORIGINAL_ARMS,
    build_acceptance_report,
    clopper_pearson_upper,
    expected_routes,
    smoke_policy,
)

Fixture = tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    AcceptancePolicy,
]


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _fixture() -> Fixture:
    models = [
        {
            "model_id": model_id,
            "model_type": f"type-{model_id}",
            "snapshot": {
                "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0@",
                "qwen3": "Qwen/Qwen3-4B-Instruct-2507@",
                "phi3": "microsoft/Phi-3.5-mini-instruct@",
                "stablelm": "stabilityai/stablelm-2-zephyr-1_6b@",
            }[model_id]
            + "d" * 40,
        }
        for model_id in MODEL_IDS
    ]
    routes = []
    for route in expected_routes().values():
        routes.append(
            route
            | {
                "channel_kinds": ["learned_cache"] * (len(route["path"]) - 1),
                "enabled": True,
                "native_fallback": False,
            }
        )
    exact_rows = []
    categories = ("lookup", "prose", "relation", "comparison")
    for route in routes:
        source, receiver = route["path"][0], route["path"][-1]
        learned_trace = [
            {
                "model_id": receiver,
                "process_id": 100,
                "input_tokens": input_tokens,
                "prefix_tokens_forwarded": 0,
                "used_native_prefix": False,
                "generated_native_prefix": False,
            }
            for input_tokens in (4, 1)
        ]
        transfer_trace = [
            {
                "source_model_id": edge_source,
                "target_model_id": edge_target,
                "adapter_sha256": "1" * 64,
                "source_cache_sha256": "2" * 64,
                "target_cache_sha256": "3" * 64,
                "source_rope_removed": True,
                "semantic_alignment_applied": True,
                "target_rope_applied": True,
                "intermediate_lm_forwarded": False,
                "source_cache_intervention": "none",
            }
            for edge_source, edge_target in zip(
                route["path"][:-1], route["path"][1:], strict=True
            )
        ]
        for category in categories:
            for index in range(8):
                case_id = f"{category}-{index}"
                for variant, arms, gold in (
                    ("original", ORIGINAL_ARMS, "amber"),
                    ("counterfactual", COUNTERFACTUAL_ARMS, "azure"),
                ):
                    for arm in arms:
                        if arm in {"no_context", "zero", "zero_source"}:
                            response = ""
                        elif arm == "wrong_source":
                            response = "azure"
                        else:
                            response = gold
                        exact_rows.append(
                            {
                                "route_id": route["route_id"],
                                "case_id": case_id,
                                "category": category,
                                "record_count": (8, 16, 32)[index % 3],
                                "variant": variant,
                                "arm": arm,
                                "response": response,
                                "gold": gold,
                                "terminated": True,
                                "source_model_id": receiver if arm in {"native", "split_native"} else source,
                                "receiver_model_id": receiver,
                                "measurement_id": (
                                    f"{route['route_id']}:{case_id}:counterfactual:mapped"
                                    if arm == "wrong_source"
                                    else f"{route['route_id']}:{case_id}:{variant}:{arm}"
                                ),
                                "producer_process_id": 100,
                                "receiver_process_id": 100,
                                "target_context_prefilled": arm in {"native", "split_native"},
                                "native_fallback": False,
                                "forward_trace": learned_trace if arm in {"mapped", "wrong_source", "zero_source"} else [],
                                "transfer_trace": (
                                    [
                                        dict(edge) | {
                                            "source_cache_intervention": (
                                                "zero_content" if edge_index == 0 else "none"
                                            )
                                        }
                                        for edge_index, edge in enumerate(transfer_trace)
                                    ]
                                    if arm == "zero_source"
                                    else transfer_trace if arm in {"mapped", "wrong_source"}
                                    else []
                                ),
                            }
                        )
    nll_rows = []
    evidence = []
    digest = "a" * 64
    for route in routes:
        trace = [
            {
                "model_id": route["path"][-1],
                "process_id": 200,
                "input_tokens": input_tokens,
                "prefix_tokens_forwarded": 0,
                "used_native_prefix": False,
                "generated_native_prefix": False,
            }
            for input_tokens in (64, 1)
        ]
        transfer_trace = [
            {
                "source_model_id": edge_source,
                "target_model_id": edge_target,
                "adapter_sha256": "4" * 64,
                "source_cache_sha256": "5" * 64,
                "target_cache_sha256": "6" * 64,
                "source_rope_removed": True,
                "semantic_alignment_applied": True,
                "target_rope_applied": True,
                "intermediate_lm_forwarded": False,
                "source_cache_intervention": "none",
            }
            for edge_source, edge_target in zip(
                route["path"][:-1], route["path"][1:], strict=True
            )
        ]
        for index in range(8):
            nll_rows.append(
                {
                    "route_id": route["route_id"],
                    "document_id": f"doc-{index}",
                    "article_sha256": f"{index:064x}",
                    "document_sha256": f"{index + 100:064x}",
                    "continuation_sha256": f"{index + 200:064x}",
                    "scored_tokens": 64,
                    "native_nll": 2.0,
                    "mapped_nll": 2.0,
                    "zero_source_nll": 2.1,
                    "producer_process_id": 200,
                    "receiver_process_id": 200,
                    "target_context_prefilled": False,
                    "native_fallback": False,
                    "forward_trace": trace,
                    "transfer_trace": transfer_trace,
                    "zero_source_forward_trace": trace,
                    "zero_source_transfer_trace": [
                        dict(edge) | {
                            "source_cache_intervention": (
                                "zero_content" if edge_index == 0 else "none"
                            )
                        }
                        for edge_index, edge in enumerate(transfer_trace)
                    ],
                }
            )
        evidence.append(
            {
                "route_id": route["route_id"],
                "producer_process_id": 300,
                "receiver_process_id": 301,
                "transport_verified": True,
                "serialized_message_sha256": digest,
                "in_memory_output_sha256": digest,
                "loaded_output_sha256": digest,
                "excluded_case_id": "transport-excluded-0",
            }
        )
    policy = replace(
        smoke_policy(cases_per_category=8, nll_documents_per_route=8, resamples=1_000),
        retention_limit=0.25,
        control_limit=0.40,
        retention_alpha=0.20,
        control_alpha=0.20,
        nll_alpha=0.05,
        source_benefit_alpha=0.05,
    )
    return models, routes, exact_rows, nll_rows, evidence, policy


def _report(parts: Fixture) -> dict[str, Any]:
    models, routes, exact_rows, nll_rows, evidence, policy = parts
    return build_acceptance_report(
        models=models,
        routes=routes,
        exact_rows=exact_rows,
        nll_rows=nll_rows,
        transport_evidence=evidence,
        policy=policy,
    )


def _frozen_report_parts() -> tuple[Fixture, dict[str, Any], dict[str, Any]]:
    parts = _fixture()
    models, routes, exact_rows, nll_rows, evidence, _ = parts
    artifact_hashes = {model["model_id"]: _digest(model["model_id"]) for model in models}
    manifest = {
        "require_model_integrity": True,
        "models": {
            model["model_id"]: {
                "identity": model["snapshot"],
                "model_type": model["model_type"],
                "artifact_manifest": {"manifest_sha256": artifact_hashes[model["model_id"]]},
            }
            for model in models
        },
    }
    edges = {}
    for source in MODEL_IDS:
        for target in MODEL_IDS:
            if source == target:
                continue
            edge_id = f"{source}->{target}"
            edges[edge_id] = {
                "source_model_id": source,
                "target_model_id": target,
                "source_artifacts_sha256": artifact_hashes[source],
                "target_artifacts_sha256": artifact_hashes[target],
                "checkpoint_sha256": _digest(edge_id),
                "selection_sha256": _digest(f"selection:{edge_id}"),
                "seen_documents": [],
                "seen_articles": [],
            }
    exact_cases = []
    for category in ("lookup", "prose", "relation", "comparison"):
        for index in range(8):
            exact_cases.append({
                "case_id": f"{category}-{index}",
                "category": category,
                "record_count": (8, 16, 32)[index % 3],
                "document_sha256": _digest(f"{category}-{index}-original"),
                "counterfactual_document_sha256": _digest(f"{category}-{index}-counter"),
                "answer": "amber",
                "counterfactual_answer": "azure",
                "receivers": {
                    alias: {
                        variant: {
                            "prefix_tokens": 20,
                            "suffix_input_ids_sha256": _digest([[1, 2, 3, 4]]),
                            "suffix_input_count": 4,
                        }
                        for variant in ("original", "counterfactual")
                    }
                    for alias in MODEL_IDS
                },
            })
    natural_cases = [{
        "document_id": f"doc-{index}",
        "article_sha256": f"{index:064x}",
        "document_sha256": f"{index + 100:064x}",
        "training_document_sha256": _digest(f"training-doc-{index}"),
        "continuation_sha256": f"{index + 200:064x}",
        "receivers": {
            alias: {
                "prefix_tokens": 30,
                "suffix_input_ids_sha256": _digest([[index] * 64]),
                "suffix_input_count": 64,
                "target_token_count": 64,
                "target_ids_sha256": _digest([[index + 1] * 64]),
            }
            for alias in MODEL_IDS
        },
    } for index in range(8)]
    protocol_routes = {}
    route_by_id = {route["route_id"]: route for route in routes}
    for route_id, route in route_by_id.items():
        edge_hashes = [
            edges[f"{source}->{target}"]["checkpoint_sha256"]
            for source, target in zip(route["path"][:-1], route["path"][1:], strict=True)
        ]
        protocol_routes[route_id] = {
            "path": route["path"],
            "edge_checkpoint_sha256s": list(edge_hashes),
            "proof_case_id": f"proof:{route_id}",
        }

        def transfer_trace(*, zero_source: bool = False) -> list[dict[str, Any]]:
            trace = []
            for edge_index, (source, target) in enumerate(
                zip(route["path"][:-1], route["path"][1:], strict=True)
            ):
                trace.append({
                    "source_model_id": source,
                    "target_model_id": target,
                    "adapter_sha256": edge_hashes[edge_index],
                    "checkpoint_sha256": edge_hashes[edge_index],
                    "source_cache_sha256": _digest(f"{route_id}:cache:{edge_index}"),
                    "target_cache_sha256": _digest(f"{route_id}:cache:{edge_index + 1}"),
                    "source_rope_removed": True,
                    "semantic_alignment_applied": True,
                    "target_rope_applied": True,
                    "intermediate_lm_forwarded": False,
                    "source_cache_intervention": (
                        "zero_content" if zero_source and edge_index == 0 else "none"
                    ),
                })
            return trace

        for row in exact_rows:
            if row["route_id"] == route_id and row["arm"] in {
                "mapped", "wrong_source", "zero_source"
            }:
                row["transfer_trace"] = transfer_trace(
                    zero_source=row["arm"] == "zero_source"
                )
                row["forward_trace"] = [
                    dict(row["forward_trace"][0]) | {
                        "cache_present": True,
                        "cache_seq_length": 20,
                        "input_ids_sha256": _digest([[1, 2, 3, 4]]),
                        "model_artifacts_sha256": artifact_hashes[route["path"][-1]],
                    },
                    dict(row["forward_trace"][1]) | {
                        "cache_present": True,
                        "cache_seq_length": 24,
                        "input_ids_sha256": _digest([[5]]),
                        "model_artifacts_sha256": artifact_hashes[route["path"][-1]],
                    },
                ]
        for row in nll_rows:
            if row["route_id"] == route_id:
                index = int(row["document_id"].split("-")[-1])
                row["transfer_trace"] = transfer_trace()
                row["zero_source_transfer_trace"] = transfer_trace(zero_source=True)
                row["target_ids_sha256"] = _digest([[index + 1] * 64])
                row["forward_trace"] = [
                    dict(row["forward_trace"][0]) | {
                        "cache_present": True,
                        "cache_seq_length": 30,
                        "input_ids_sha256": _digest([[index] * 64]),
                        "model_artifacts_sha256": artifact_hashes[route["path"][-1]],
                    },
                    dict(row["forward_trace"][1]) | {
                        "cache_present": True,
                        "cache_seq_length": 94,
                        "input_ids_sha256": _digest([[5]]),
                        "model_artifacts_sha256": artifact_hashes[route["path"][-1]],
                    },
                ]
                row["zero_source_forward_trace"] = [
                    dict(stage) for stage in row["forward_trace"]
                ]
        proof = next(item for item in evidence if item["route_id"] == route_id)
        final_cache = transfer_trace()[-1]["target_cache_sha256"]
        proof.update({
            "excluded_case_id": f"proof:{route_id}",
            "edge_checkpoint_sha256s": list(edge_hashes),
            "transfer_trace": transfer_trace(),
            "final_cache_sha256": final_cache,
            "in_memory_cache_sha256": final_cache,
            "loaded_cache_sha256": final_cache,
            "quality_certified": False,
        })
    protocol = {
        "schema_version": "four-model-mesh-frozen-protocol/v2",
        "manifest_sha256": _digest(manifest),
        "models": {
            alias: {
                "identity": manifest["models"][alias]["identity"],
                "model_type": manifest["models"][alias]["model_type"],
                "artifact_fingerprints": {"artifact_manifest": artifact_hashes[alias]},
            }
            for alias in MODEL_IDS
        },
        "edges": edges,
        "routes": protocol_routes,
        "exact_cases": {"sha256": _digest(exact_cases), "cases": exact_cases},
        "natural_cases": {"sha256": _digest(natural_cases), "cases": natural_cases},
        "source_sha256": {"mesh.py": _digest("source")},
    }
    protocol["protocol_sha256"] = _digest(protocol)
    return parts, manifest, protocol


def _report_frozen(parts: Fixture, manifest: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    models, routes, exact_rows, nll_rows, evidence, policy = parts
    return build_acceptance_report(
        models=models, routes=routes, exact_rows=exact_rows, nll_rows=nll_rows,
        transport_evidence=evidence, policy=policy, frozen_manifest=manifest,
        frozen_protocol=protocol,
    )


def test_expected_route_matrix_is_exact() -> None:
    routes = expected_routes()
    assert len(routes) == 48
    kinds = [route["route_kind"] for route in routes.values()]
    assert kinds.count("direct") == 12
    assert kinds.count("two_hop") == 24
    assert kinds.count("roundtrip") == 12


def test_frozen_manifest_accepts_a_replacement_roster_without_legacy_alias_coupling() -> None:
    aliases = ("smollm2", "qwen3", "phi3", "stablelm")
    manifest = {
        "models": {
            alias: {
                "identity": f"organization/{alias}@{'a' * 40}",
                "model_type": f"architecture-{index}",
            }
            for index, alias in enumerate(aliases)
        }
    }
    models = [
        {
            "model_id": alias,
            "snapshot": manifest["models"][alias]["identity"],
            "model_type": manifest["models"][alias]["model_type"],
        }
        for alias in aliases
    ]
    routes = [
        route
        | {
            "channel_kinds": ["learned_cache"] * (len(route["path"]) - 1),
            "enabled": True,
            "native_fallback": False,
        }
        for route in expected_routes(aliases).values()
    ]
    report = build_acceptance_report(
        models=models,
        routes=routes,
        exact_rows=[],
        nll_rows=[],
        transport_evidence=[],
        frozen_manifest=manifest,
    )
    assert report["outcome"] == "invalid_experiment"
    assert not any("model IDs must be exactly" in error for error in report["validation_errors"])
    assert not any("snapshot must be canonical" in error for error in report["validation_errors"])


def test_moderate_valid_fixture_is_explicitly_unqualified() -> None:
    report = _report(_fixture())
    assert report["outcome"] == "smoke_unqualified"
    assert report["qualified"] is False
    assert report["passed"] is False
    assert report["validation_errors"] == []
    assert all(gate["passed"] for gate in report["gates"])


def test_default_policy_fails_incomplete_experiment() -> None:
    report = build_acceptance_report(
        models=[], routes=[], exact_rows=[], nll_rows=[], transport_evidence=[]
    )
    assert report["outcome"] == "invalid_experiment"
    assert report["passed"] is False


def test_missing_route_and_truncated_case_fail_closed() -> None:
    models, routes, exact_rows, nll_rows, evidence, policy = _fixture()
    report = _report((models, routes[1:], exact_rows, nll_rows, evidence, policy))
    assert report["outcome"] == "invalid_experiment"
    assert any("route matrix differs" in error for error in report["validation_errors"])

    models, routes, exact_rows, nll_rows, evidence, policy = _fixture()
    exact_rows.pop()
    report = _report((models, routes, exact_rows, nll_rows, evidence, policy))
    assert report["outcome"] == "invalid_experiment"
    assert any("arms differ" in error for error in report["validation_errors"])


def test_mislabeled_baseline_and_native_fallback_fail_closed() -> None:
    models, routes, exact_rows, nll_rows, evidence, policy = _fixture()
    native = next(row for row in exact_rows if row["arm"] == "native")
    native["source_model_id"] = "tinyllama" if native["receiver_model_id"] != "tinyllama" else "qwen3"
    report = _report((models, routes, exact_rows, nll_rows, evidence, policy))
    assert any("source_model_id is mislabeled" in error for error in report["validation_errors"])

    models, routes, exact_rows, nll_rows, evidence, policy = _fixture()
    mapped = next(row for row in exact_rows if row["arm"] == "mapped")
    mapped["native_fallback"] = True
    report = _report((models, routes, exact_rows, nll_rows, evidence, policy))
    assert any("native fallback" in error for error in report["validation_errors"])


def test_nonfinite_nll_and_wrong_counterfactual_fail() -> None:
    models, routes, exact_rows, nll_rows, evidence, policy = _fixture()
    nll_rows[0]["mapped_nll"] = math.nan
    report = _report((models, routes, exact_rows, nll_rows, evidence, policy))
    assert any("non-finite" in error for error in report["validation_errors"])

    models, routes, exact_rows, nll_rows, evidence, policy = _fixture()
    counter = next(
        row for row in exact_rows if row["variant"] == "counterfactual" and row["arm"] == "mapped"
    )
    wrong = next(
        row
        for row in exact_rows
        if row["route_id"] == counter["route_id"]
        and row["case_id"] == counter["case_id"]
        and row["variant"] == "original"
        and row["arm"] == "wrong_source"
    )
    counter["response"] = "coral"
    wrong["response"] = "coral"
    strict_smoke = replace(policy, retention_limit=0.01)
    report = _report((models, routes, exact_rows, nll_rows, evidence, strict_smoke))
    assert report["outcome"] == "fail"
    assert any(not gate["passed"] for gate in report["gates"] if gate["name"] == "retention")


def test_wrong_control_statistics_fail_and_claimed_fields_cannot_override() -> None:
    models, routes, exact_rows, nll_rows, evidence, policy = _fixture()
    for row in exact_rows:
        if row["route_id"] == routes[0]["route_id"] and row["category"] == "lookup" and row["arm"] == "zero":
            row["response"] = row["gold"]
    report = _report((models, routes, exact_rows, nll_rows, evidence, policy))
    assert report["outcome"] == "fail"
    assert any(
        gate["name"] == "control" and gate.get("arm") == "zero" and not gate["passed"]
        for gate in report["gates"]
    )


def test_independent_process_evidence_is_required() -> None:
    models, routes, exact_rows, nll_rows, evidence, policy = _fixture()
    evidence[0]["receiver_process_id"] = evidence[0]["producer_process_id"]
    report = _report((models, routes, exact_rows, nll_rows, evidence, policy))
    assert report["outcome"] == "invalid_experiment"
    assert any("independent receiver-process" in error for error in report["validation_errors"])


def test_learned_trace_allows_decode_calls_but_rejects_intermediate_lm_forwards() -> None:
    models, routes, exact_rows, nll_rows, evidence, policy = _fixture()
    mapped = next(
        row
        for row in exact_rows
        if row["arm"] == "mapped" and row["route_id"].startswith("two_hop:")
    )
    mapped["forward_trace"][0]["model_id"] = routes[0]["path"][0]
    report = _report((models, routes, exact_rows, nll_rows, evidence, policy))
    assert report["outcome"] == "invalid_experiment"
    assert any("unexpected model" in error for error in report["validation_errors"])


def test_transfer_trace_requires_every_real_cache_conversion_edge() -> None:
    models, routes, exact_rows, nll_rows, evidence, policy = _fixture()
    mapped = next(
        row
        for row in exact_rows
        if row["arm"] == "mapped" and row["route_id"].startswith("two_hop:")
    )
    mapped["transfer_trace"].pop()
    report = _report((models, routes, exact_rows, nll_rows, evidence, policy))
    assert report["outcome"] == "invalid_experiment"
    assert any("one entry per route edge" in error for error in report["validation_errors"])


def test_clopper_pearson_exact_zero_success_formula() -> None:
    observed = clopper_pearson_upper(0, 64, 0.2)
    expected = 1.0 - 0.2 ** (1.0 / 64)
    assert abs(observed - expected) < 1e-12


def test_frozen_protocol_binds_real_forward_and_transport_evidence() -> None:
    parts, manifest, protocol = _frozen_report_parts()
    report = _report_frozen(parts, manifest, protocol)
    assert report["outcome"] == "smoke_unqualified"
    assert report["validation_errors"] == []


def test_pre_source_ablation_protocol_schema_is_rejected() -> None:
    parts, manifest, protocol = _frozen_report_parts()
    protocol["schema_version"] = "four-model-mesh-frozen-protocol/v1"
    protocol.pop("protocol_sha256")
    protocol["protocol_sha256"] = _digest(protocol)
    report = _report_frozen(parts, manifest, protocol)
    assert report["outcome"] == "invalid_experiment"
    assert any("protocol schema" in error for error in report["validation_errors"])


def test_frozen_protocol_rejects_checkpoint_and_cache_chain_substitution() -> None:
    parts, manifest, protocol = _frozen_report_parts()
    mapped = next(row for row in parts[2] if row["arm"] == "mapped")
    mapped["transfer_trace"][0]["checkpoint_sha256"] = "f" * 64
    report = _report_frozen(parts, manifest, protocol)
    assert any("unfrozen checkpoint" in error for error in report["validation_errors"])

    parts, manifest, protocol = _frozen_report_parts()
    two_hop = next(
        row for row in parts[2]
        if row["arm"] == "mapped" and row["route_id"].startswith("two_hop:")
    )
    two_hop["transfer_trace"][1]["source_cache_sha256"] = "e" * 64
    report = _report_frozen(parts, manifest, protocol)
    assert any("breaks cache continuity" in error for error in report["validation_errors"])


def test_frozen_protocol_rejects_hook_token_and_artifact_mismatch() -> None:
    parts, manifest, protocol = _frozen_report_parts()
    mapped = next(row for row in parts[2] if row["arm"] == "mapped")
    mapped["forward_trace"][0]["cache_seq_length"] += 1
    report = _report_frozen(parts, manifest, protocol)
    assert any("frozen token facts" in error for error in report["validation_errors"])


def test_frozen_protocol_rejects_gold_and_nll_label_substitution() -> None:
    parts, manifest, protocol = _frozen_report_parts()
    parts[2][0]["gold"] = "substituted"
    report = _report_frozen(parts, manifest, protocol)
    assert any("gold differs from frozen answer" in error for error in report["validation_errors"])

    parts, manifest, protocol = _frozen_report_parts()
    parts[3][0]["target_ids_sha256"] = "f" * 64
    report = _report_frozen(parts, manifest, protocol)
    assert any("target IDs differ from frozen labels" in error for error in report["validation_errors"])

    parts, manifest, protocol = _frozen_report_parts()
    nll = parts[3][0]
    nll["forward_trace"][0]["model_artifacts_sha256"] = "0" * 64
    report = _report_frozen(parts, manifest, protocol)
    assert any("frozen token facts" in error for error in report["validation_errors"])


def test_frozen_protocol_rejects_proof_case_or_checkpoint_mismatch() -> None:
    parts, manifest, protocol = _frozen_report_parts()
    parts[4][0]["excluded_case_id"] = "not-the-frozen-proof"
    parts[4][1]["edge_checkpoint_sha256s"][0] = "f" * 64
    report = _report_frozen(parts, manifest, protocol)
    assert any("wrong frozen transport proof case" in error for error in report["validation_errors"])
    assert any("proof checkpoint chain differs" in error for error in report["validation_errors"])


def test_default_policy_without_frozen_protocol_is_never_qualified() -> None:
    report = build_acceptance_report(
        models=[], routes=[], exact_rows=[], nll_rows=[], transport_evidence=[]
    )
    assert report["qualified"] is False
    assert any("requires a frozen protocol" in error for error in report["validation_errors"])


def test_source_ablation_controls_are_required_and_intervention_bound() -> None:
    parts = _fixture()
    parts[2].remove(next(row for row in parts[2] if row["arm"] == "zero_source"))
    report = _report(parts)
    assert any("arms differ" in error for error in report["validation_errors"])

    parts = _fixture()
    zero_source = next(row for row in parts[2] if row["arm"] == "zero_source")
    zero_source["transfer_trace"][0]["source_cache_intervention"] = "none"
    report = _report(parts)
    assert any("wrong source cache intervention" in error for error in report["validation_errors"])

    parts = _fixture()
    mapped = next(row for row in parts[2] if row["arm"] == "mapped")
    mapped["transfer_trace"][0]["source_cache_intervention"] = "zero_content"
    report = _report(parts)
    assert any("wrong source cache intervention" in error for error in report["validation_errors"])


def test_source_ablation_rejects_prefill_and_missing_natural_control() -> None:
    parts, manifest, protocol = _frozen_report_parts()
    zero_source = next(row for row in parts[2] if row["arm"] == "zero_source")
    zero_source["forward_trace"][0]["cache_present"] = False
    zero_source["forward_trace"][0]["prefix_tokens_forwarded"] = 20
    report = _report_frozen(parts, manifest, protocol)
    assert any("frozen token facts" in error for error in report["validation_errors"])
    assert any("native prefix" in error for error in report["validation_errors"])

    parts = _fixture()
    parts[3][0].pop("zero_source_transfer_trace")
    report = _report(parts)
    assert any("zero_source_transfer_trace" in error for error in report["validation_errors"])

def test_source_cache_benefit_gate_fails_when_control_is_not_worse() -> None:
    parts = _fixture()
    for row in parts[3]:
        row["zero_source_nll"] = row["mapped_nll"] - 0.1
    report = _report(parts)
    assert report["outcome"] == "fail"
    assert any(
        gate["name"] == "source_cache_benefit" and not gate["passed"]
        for gate in report["gates"]
    )

    parts = _fixture()
    for row in parts[3]:
        row["zero_source_nll"] = row["mapped_nll"]
    report = _report(parts)
    assert report["outcome"] == "fail"
    assert report["validation_errors"] == []
    assert any(
        gate["name"] == "source_cache_benefit" and not gate["passed"]
        for gate in report["gates"]
    )
