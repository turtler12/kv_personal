#!/usr/bin/env python3
"""Prepare and score counterfactual-logit protocol v2 using only stdlib."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


SCHEMA = "counterfactual-logit-diagnostic/v4"
ROW_SCHEMA = "counterfactual-logit-measurement/v2"
TOKENIZATION_SCHEMA = "counterfactual-logit-tokenization/v1"
CATEGORIES = ("comparison", "lookup", "prose", "relation")
PRIMARY_ARMS = ("split_native", "mapped", "source_zero")
AUXILIARY_ARMS = ("full_native", "zero_target", "no_context")
VARIANTS = ("original", "counterfactual")
PRIMARY_EOS_ID = 32007
PAD_TOKEN_ID = 32000
SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
TARGET_IDENTITY = (
    "microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77"
)
NORM_SPECS = {
    "source": (SOURCE_IDENTITY, 36),
    "mapped": (TARGET_IDENTITY, 32),
    "zero": (TARGET_IDENTITY, 32),
}
EXPECTED_HASHES = {
    "dataset_manifest": "2511eea3a7ac9e6294c1a09b70204be9fc40d0567e8a6a72dcdcca2a20c18977",
    "cases": "e973dbe1783b53783c852efefacd54a0b67cf599d32471538088d7831d351c2d",
    "checkpoint": "222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137",
}
THRESHOLDS = {
    "native_original_min": 0.10,
    "native_counterfactual_max": -0.10,
    "native_signal_min": 0.20,
    "norm_source_min": 0.001,
    "minimum_eligible_total": 24,
    "minimum_eligible_per_category": 4,
    "r_aligned_min": 0.25,
    "r_weak_abs_max": 0.10,
    "r_reversed_max": -0.25,
    "e_attenuated_max": 0.05,
    "e_retained_min": 0.20,
    "aggregate_aligned_median_min": 0.25,
    "aggregate_aligned_fraction_min": 0.75,
    "aggregate_reversed_median_max": -0.25,
    "aggregate_reversed_fraction_min": 0.50,
    "aggregate_weak_category_abs_median_max": 0.15,
    "aggregate_weak_fraction_min": 0.75,
    "aggregate_effect_fraction_min": 0.75,
    "generation_mismatch_exact_eos_fraction_max": 0.50,
    "logp_positive_tolerance": 1e-7,
    "native_parity_token_logp_max_abs": 0.01,
    "native_parity_preference_delta_max": 0.02,
    "norm_triangle_relative_tolerance": 1e-5,
    "norm_denominator_floor": 1e-12,
}


class ContractError(ValueError):
    """Raised when immutable evidence violates the protocol contract."""


def canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    ).encode()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def tokenization_canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def token_ids_sha256(ids: Iterable[int]) -> str:
    return tokenization_canonical_sha256(list(ids))


def _root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_inputs() -> dict[str, Path]:
    root = _root()
    return {
        "dataset_manifest": root / "data-scale-v1" / "manifest.json",
        "cases": root / "data-scale-v1" / "dev-exact.json",
        "checkpoint": root
        / "mps-qwen-phi-train-multiquery-v1-memory4"
        / "step-04608.pt",
    }


def select_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ids = [case.get("id") for case in cases]
    if len(ids) != len(set(ids)):
        raise ContractError("source cases contain duplicate IDs")
    selected = []
    for category in CATEGORIES:
        matches = sorted(
            (case for case in cases if case.get("category") == category),
            key=lambda case: case["id"],
        )
        if len(matches) < 8:
            raise ContractError(f"category {category!r} has fewer than eight cases")
        selected.extend(matches[:8])
    return selected


def _inventory(
    case_ids: list[str], arms: tuple[str, ...], inventory: str
) -> list[dict[str, str]]:
    return [
        {"inventory": inventory, "case_id": case_id, "arm": arm, "variant": variant}
        for case_id in case_ids
        for arm in arms
        for variant in VARIANTS
    ]


def _aliases(case_ids: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "case_id": case_id,
            "alias": "wrong_source",
            "target": {
                "inventory": "primary",
                "case_id": case_id,
                "arm": "mapped",
                "variant": "counterfactual",
            },
            "physical_rerun": False,
        }
        for case_id in case_ids
    ]


def _write_new_json(path: Path, value: Any) -> None:
    if path.exists():
        raise ContractError(f"refusing to overwrite immutable file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_bytes(value))


def _read_hashed_json(
    path: Path, hash_field: str, *, tokenization_scheme: bool = False
) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ContractError(f"{path} must contain a JSON object")
    saved = value.pop(hash_field, None)
    expected = (
        tokenization_canonical_sha256(value)
        if tokenization_scheme
        else canonical_sha256(value)
    )
    if saved != expected:
        raise ContractError(f"{path.name} internal content hash mismatch")
    value[hash_field] = saved
    return value


def _token_cases(tokenization: dict[str, Any]) -> dict[str, dict[str, Any]]:
    cases = tokenization.get("cases")
    if not isinstance(cases, list):
        raise ContractError("tokenization cases must be a list")
    result: dict[str, dict[str, Any]] = {}
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("case_id"), str):
            raise ContractError("tokenization case IDs must be unique and present")
        case_id = case["case_id"]
        if case_id in result:
            raise ContractError("tokenization case IDs must be unique and present")
        result[case_id] = case
    return result


def prepare_protocol(
    selection_path: Path,
    protocol_path: Path,
    tokenization_path: Path,
    *,
    inputs: dict[str, Path] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    bound = default_inputs() if inputs is None else inputs
    actual_hashes = {name: file_sha256(path) for name, path in bound.items()}
    if actual_hashes != EXPECTED_HASHES:
        raise ContractError(f"input hash mismatch: {actual_hashes!r}")
    manifest = json.loads(bound["dataset_manifest"].read_text())
    if manifest.get("quality_certified") is not False:
        raise ContractError("dataset manifest must remain uncertified")
    source_cases = json.loads(bound["cases"].read_text())
    if not isinstance(source_cases, list) or len(source_cases) != 128:
        raise ContractError("dev-exact must contain exactly 128 cases")
    selected = select_cases(source_cases)
    tokenization = _read_hashed_json(
        tokenization_path, "tokenization_sha256", tokenization_scheme=True
    )
    _validate_tokenization(tokenization, selected)
    bindings = {
        name: {"path": str(path), "sha256": actual_hashes[name]}
        for name, path in bound.items()
    }
    bindings["tokenization"] = {
        "path": str(tokenization_path),
        "sha256": file_sha256(tokenization_path),
    }
    selection_body = {
        "schema": f"{SCHEMA}/selection",
        "quality_certified": False,
        "promotion_allowed": False,
        "selection_rule": {
            "categories": list(CATEGORIES),
            "per_category": 8,
            "order": "fixed-category-order then lexicographic-case-id",
            "outcome_filtering": False,
        },
        "bindings": bindings,
        "cases": selected,
    }
    selection = {**selection_body, "selection_sha256": canonical_sha256(selection_body)}
    case_ids = [case["id"] for case in selected]
    primary = _inventory(case_ids, PRIMARY_ARMS, "primary")
    auxiliary = _inventory(case_ids, AUXILIARY_ARMS, "auxiliary")
    protocol_body = {
        "schema": f"{SCHEMA}/protocol",
        "quality_certified": False,
        "promotion_allowed": False,
        "runtime_implemented": False,
        "selection": {
            "path": str(selection_path),
            "sha256": canonical_sha256(selection),
        },
        "tokenization": {
            "path": str(tokenization_path),
            "sha256": file_sha256(tokenization_path),
            "content_sha256": tokenization["tokenization_sha256"],
        },
        "bindings": bindings,
        "runtime": tokenization["runtime"],
        "inventory": {
            "primary": primary,
            "auxiliary": auxiliary,
            "control_roles": {
                "split_native": {"inventory": "primary", "arm": "split_native"},
                "full_native": {"inventory": "auxiliary", "arm": "full_native"},
                "zero_target": {"inventory": "auxiliary", "arm": "zero_target"},
                "no_context": {"inventory": "auxiliary", "arm": "no_context"},
            },
            "aliases": _aliases(case_ids),
            "expected_physical_rows": len(primary) + len(auxiliary),
            "expected_primary_rows": len(primary),
            "expected_auxiliary_rows": len(auxiliary),
            "expected_alias_rows": 0,
        },
        "thresholds": THRESHOLDS,
        "interpretation_limits": [
            "Two-gold preference is not overall decoder preference.",
            "The counterfactual switches a whole fact document jointly, not only the queried fact.",
            "Near-zero effect does not establish that information was erased.",
            "Recorded CPU evidence does not prove runtime tensor zeroing or cache immutability.",
            "This diagnostic cannot quality-certify or authorize promotion.",
        ],
    }
    protocol = {**protocol_body, "protocol_sha256": canonical_sha256(protocol_body)}
    _write_new_json(selection_path, selection)
    _write_new_json(protocol_path, protocol)
    return selection, protocol


def _validate_tokenization(
    tokenization: dict[str, Any], selected: list[dict[str, Any]]
) -> None:
    if tokenization.get("schema") != TOKENIZATION_SCHEMA:
        raise ContractError("tokenization schema mismatch")
    runtime = tokenization.get("runtime")
    required_runtime = {
        "vocab_size",
        "primary_eos_id",
        "pad_token_id",
        "generation_stop_ids",
        "accepted_stop_ids",
        "pad_stop_counts_as_eos",
        "dtype",
        "source_identity",
        "target_identity",
    }
    if not isinstance(runtime, dict) or not required_runtime <= set(runtime):
        raise ContractError("tokenization runtime facts mismatch")
    if (
        runtime["primary_eos_id"] != PRIMARY_EOS_ID
        or runtime["pad_token_id"] != PAD_TOKEN_ID
    ):
        raise ContractError("tokenization EOS/pad facts mismatch")
    stops = runtime["accepted_stop_ids"]
    if (
        not isinstance(stops, list)
        or not stops
        or len(stops) != len(set(stops))
        or PAD_TOKEN_ID in stops
        or PRIMARY_EOS_ID not in stops
    ):
        raise ContractError(
            "accepted stop set must include primary EOS and exclude pad"
        )
    vocab_size = runtime["vocab_size"]
    generation_stops = runtime["generation_stop_ids"]
    if generation_stops != [32007, 32001, 32000] or stops != [32007, 32001]:
        raise ContractError("generation and diagnostic stop-token ordering mismatch")
    if runtime["pad_stop_counts_as_eos"] is not False or runtime["dtype"] != "float16":
        raise ContractError("pad/EOS or runtime dtype facts mismatch")
    if (
        runtime["source_identity"] != SOURCE_IDENTITY
        or runtime["target_identity"] != TARGET_IDENTITY
    ):
        raise ContractError("runtime model identity mismatch")
    if not isinstance(vocab_size, int) or vocab_size != 32064:
        raise ContractError("invalid target vocabulary size")
    token_cases = _token_cases(tokenization)
    expected_ids = [case["id"] for case in selected]
    if list(token_cases) != expected_ids:
        raise ContractError(
            "tokenization cases do not match deterministic selection order"
        )
    for selected_case in selected:
        case = token_cases[selected_case["id"]]
        if case.get("category") != selected_case["category"]:
            raise ContractError("tokenization category mismatch")
        if set(case.get("gold", {})) != set(VARIANTS) or set(
            case.get("geometry", {})
        ) != set(VARIANTS):
            raise ContractError("tokenization case missing gold or geometry variants")
        for variant in VARIANTS:
            gold = case["gold"][variant]
            ids = _token_ids(gold.get("content_ids"), "tokenization gold")
            if (
                not ids
                or gold.get("content_count") != len(ids)
                or gold.get("content_sha256") != token_ids_sha256(ids)
            ):
                raise ContractError("tokenization gold content mismatch")
            _validate_vocab(ids, vocab_size, "tokenization gold")
            if any(token in generation_stops for token in ids):
                raise ContractError(
                    "tokenization gold content contains a stop or pad token"
                )
            geometry = case["geometry"][variant]
            if set(geometry) != {"source", "target"}:
                raise ContractError(
                    "tokenization geometry must separate source and target"
                )
            for side in ("source", "target"):
                _validate_geometry(
                    geometry[side], f"tokenization {variant} {side}", side
                )
        for name in ("suffix", "no_context_suffix"):
            value = case.get(name)
            if not isinstance(value, dict):
                raise ContractError(f"tokenization missing {name}")
            ids = _token_ids(value.get("ids"), name)
            if value.get("count") != len(ids) or value.get(
                "sha256"
            ) != token_ids_sha256(ids):
                raise ContractError(f"tokenization {name} mismatch")
            _validate_vocab(ids, vocab_size, name)


def _validate_protocol_shape(
    protocol: dict[str, Any],
    selection: dict[str, Any],
    tokenization: dict[str, Any],
    source_cases: list[dict[str, Any]],
) -> None:
    if (
        protocol.get("schema") != f"{SCHEMA}/protocol"
        or selection.get("schema") != f"{SCHEMA}/selection"
    ):
        raise ContractError("v2 protocol/selection schema mismatch")
    for value in (protocol, selection):
        if (
            value.get("quality_certified") is not False
            or value.get("promotion_allowed") is not False
        ):
            raise ContractError("diagnostic must remain uncertified and non-promotable")
    if protocol.get("runtime_implemented") is not False:
        raise ContractError("runtime must remain explicitly unimplemented")
    bindings = protocol.get("bindings")
    if not isinstance(bindings, dict) or set(bindings) != {
        *EXPECTED_HASHES,
        "tokenization",
    }:
        raise ContractError("protocol binding inventory mismatch")
    if any(
        bindings[name].get("sha256") != expected
        for name, expected in EXPECTED_HASHES.items()
    ):
        raise ContractError("frozen source binding hash mismatch")
    if selection.get("bindings") != bindings:
        raise ContractError("selection and protocol bindings disagree")
    reconstructed = select_cases(source_cases)
    if selection.get("cases") != reconstructed:
        raise ContractError("selection does not reconstruct from all 128 bound cases")
    _validate_tokenization(tokenization, reconstructed)
    case_ids = [case["id"] for case in reconstructed]
    expected_inventory = {
        "primary": _inventory(case_ids, PRIMARY_ARMS, "primary"),
        "auxiliary": _inventory(case_ids, AUXILIARY_ARMS, "auxiliary"),
        "control_roles": {
            "split_native": {"inventory": "primary", "arm": "split_native"},
            "full_native": {"inventory": "auxiliary", "arm": "full_native"},
            "zero_target": {"inventory": "auxiliary", "arm": "zero_target"},
            "no_context": {"inventory": "auxiliary", "arm": "no_context"},
        },
        "aliases": _aliases(case_ids),
        "expected_physical_rows": 384,
        "expected_primary_rows": 192,
        "expected_auxiliary_rows": 192,
        "expected_alias_rows": 0,
    }
    if protocol.get("inventory") != expected_inventory:
        raise ContractError("protocol inventory, controls, or aliases mismatch")
    thresholds = protocol.get("thresholds")
    if not isinstance(thresholds, dict) or set(thresholds) != set(THRESHOLDS):
        raise ContractError("classifier threshold inventory mismatch")
    for name, value in thresholds.items():
        _finite(value, f"threshold {name}")
    if protocol.get("runtime") != tokenization["runtime"]:
        raise ContractError("protocol runtime facts differ from tokenization binding")


def load_protocol(
    protocol_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol = _read_hashed_json(protocol_path, "protocol_sha256")
    selection_ref = protocol["selection"]
    selection_path = Path(selection_ref["path"])
    if file_sha256(selection_path) != selection_ref["sha256"]:
        raise ContractError("selection file hash mismatch")
    selection = _read_hashed_json(selection_path, "selection_sha256")
    token_ref = protocol["tokenization"]
    token_path = Path(token_ref["path"])
    if file_sha256(token_path) != token_ref["sha256"]:
        raise ContractError("tokenization file hash mismatch")
    tokenization = _read_hashed_json(
        token_path, "tokenization_sha256", tokenization_scheme=True
    )
    if tokenization["tokenization_sha256"] != token_ref["content_sha256"]:
        raise ContractError("tokenization content fingerprint mismatch")
    for name, binding in protocol["bindings"].items():
        if file_sha256(Path(binding["path"])) != binding["sha256"]:
            raise ContractError(f"bound input changed: {name}")
    source_cases = json.loads(Path(protocol["bindings"]["cases"]["path"]).read_text())
    if not isinstance(source_cases, list) or len(source_cases) != 128:
        raise ContractError("bound source case inventory changed")
    _validate_protocol_shape(protocol, selection, tokenization, source_cases)
    return protocol, selection, tokenization


def _finite(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ContractError(f"{label} must be finite")
    return float(value)


def _token_ids(value: Any, label: str) -> list[int]:
    if not isinstance(value, list) or any(
        isinstance(item, bool) or not isinstance(item, int) for item in value
    ):
        raise ContractError(f"{label} must be integer token IDs")
    return value


def _validate_vocab(ids: Iterable[int], vocab_size: int, label: str) -> None:
    if any(token < 0 or token >= vocab_size for token in ids):
        raise ContractError(f"{label} contains an out-of-vocabulary token")


def _validate_geometry(geometry: Any, label: str, side: str | None = None) -> None:
    if not isinstance(geometry, dict):
        raise ContractError(f"{label} must be an object")
    saved = geometry.get("geometry_sha256")
    body = {key: value for key, value in geometry.items() if key != "geometry_sha256"}
    if saved != tokenization_canonical_sha256(body):
        raise ContractError(f"{label} digest mismatch")
    required = {
        "cache_shape",
        "prefix_token_count",
        "dtype",
        "token_positions",
        "token_positions_sha256",
        "semantic_coordinates_sha256",
        "prefix_ids",
        "prefix_ids_sha256",
        "question_suffix_ids",
        "question_suffix_sha256",
        "empty_ids",
        "empty_ids_sha256",
        "content_shape",
        "content_dtype",
    }
    if not required <= set(body):
        raise ContractError(f"{label} missing required geometry fields")
    shape = body["cache_shape"]
    positions = body["token_positions"]
    if (
        not isinstance(shape, list)
        or not shape
        or any(not isinstance(x, int) or x <= 0 for x in shape)
    ):
        raise ContractError(f"{label} cache shape invalid")
    if (
        not isinstance(body["prefix_token_count"], int)
        or body["prefix_token_count"] <= 0
    ):
        raise ContractError(f"{label} prefix count invalid")
    if (
        not isinstance(positions, list)
        or len(positions) != body["prefix_token_count"]
        or any(not isinstance(x, int) for x in positions)
    ):
        raise ContractError(f"{label} token positions invalid")
    if body["token_positions_sha256"] != token_ids_sha256(positions):
        raise ContractError(f"{label} token-position hash mismatch")
    for ids_field, hash_field in (
        ("prefix_ids", "prefix_ids_sha256"),
        ("question_suffix_ids", "question_suffix_sha256"),
        ("empty_ids", "empty_ids_sha256"),
    ):
        ids = _token_ids(body[ids_field], f"{label} {ids_field}")
        if body[hash_field] != token_ids_sha256(ids):
            raise ContractError(f"{label} {ids_field} hash mismatch")
    for field in ("dtype", "semantic_coordinates_sha256"):
        if not isinstance(body[field], str) or not body[field]:
            raise ContractError(f"{label} {field} invalid")
    if side is not None:
        specs = {
            "source": {"layers": 36, "heads": 8, "head_dim": 128, "width": 2048},
            "target": {"layers": 32, "heads": 32, "head_dim": 96, "width": 6144},
        }
        if side not in specs:
            raise ContractError(f"{label} has unknown geometry side")
        spec = specs[side]
        expected_cache = [
            2,
            spec["layers"],
            1,
            spec["heads"],
            body["prefix_token_count"],
            spec["head_dim"],
        ]
        expected_content = [spec["layers"], body["prefix_token_count"], spec["width"]]
        if (
            body["cache_shape"] != expected_cache
            or body["content_shape"] != expected_content
        ):
            raise ContractError(f"{label} model geometry shape mismatch")
        if body["dtype"] != "float16" or body["content_dtype"] != "float32":
            raise ContractError(f"{label} geometry dtype mismatch")


def relative_norm(
    diff_norm: float, a_norm: float, b_norm: float, denominator_floor: float = 1e-12
) -> float:
    values = (diff_norm, a_norm, b_norm)
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ContractError("norm inputs must be finite and nonnegative")
    return diff_norm / max((a_norm + b_norm) / 2.0, denominator_floor)


def _validate_norm_components(
    components: dict[str, float], relative_tolerance: float, label: str
) -> None:
    diff_norm = components["diff_norm"]
    a_norm = components["a_norm"]
    b_norm = components["b_norm"]
    if a_norm == 0.0 and b_norm == 0.0:
        if diff_norm != 0.0:
            raise ContractError(f"{label} zero norms require exactly zero difference")
        return
    tolerance = relative_tolerance * max(a_norm + b_norm, diff_norm, 1e-12)
    if diff_norm + tolerance < abs(a_norm - b_norm):
        raise ContractError(f"{label} violates Frobenius lower triangle bound")
    if diff_norm > a_norm + b_norm + tolerance:
        raise ContractError(f"{label} violates Frobenius upper triangle bound")


def _validate_norm_block(
    block: Any,
    name: str,
    triangle_relative_tolerance: float = 1e-5,
    denominator_floor: float = 1e-12,
) -> float:
    model, count = NORM_SPECS[name]
    if (
        not isinstance(block, dict)
        or block.get("model") != model
        or block.get("layer_count") != count
    ):
        raise ContractError(f"{name} norm model/layer count mismatch")
    if block.get("accumulation_dtype") != "float32":
        raise ContractError(f"{name} norms lack FP32 accumulation evidence")
    layers = block.get("ordered_layers")
    if not isinstance(layers, list) or len(layers) != count:
        raise ContractError(f"{name} norms must have {count} ordered layers")
    sums = {key: 0.0 for key in ("diff_norm", "a_norm", "b_norm")}
    for index, layer in enumerate(layers):
        if not isinstance(layer, dict) or layer.get("layer") != index:
            raise ContractError(f"{name} norm layers are not ordered")
        components = {
            key: _finite(layer.get(key), f"{name} layer {index} {key}") for key in sums
        }
        if any(value < 0 for value in components.values()):
            raise ContractError(f"{name} norm components must be nonnegative")
        _validate_norm_components(
            components, triangle_relative_tolerance, f"{name} layer {index}"
        )
        expected = relative_norm(
            components["diff_norm"],
            components["a_norm"],
            components["b_norm"],
            denominator_floor,
        )
        if not math.isclose(
            _finite(layer.get("r"), f"{name} layer {index} r"),
            expected,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ContractError(f"{name} layer relative norm mismatch")
        for key, value in components.items():
            sums[key] += value * value
    aggregate = block.get("aggregate")
    if not isinstance(aggregate, dict):
        raise ContractError(f"{name} aggregate norms missing")
    components = {
        key: _finite(aggregate.get(key), f"{name} aggregate {key}") for key in sums
    }
    for key, squared_sum in sums.items():
        if not math.isclose(
            components[key], math.sqrt(squared_sum), rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ContractError(f"{name} aggregate {key} is not sqrt(sum(layer^2))")
    _validate_norm_components(
        components, triangle_relative_tolerance, f"{name} aggregate"
    )
    expected = relative_norm(
        components["diff_norm"],
        components["a_norm"],
        components["b_norm"],
        denominator_floor,
    )
    recorded = _finite(aggregate.get("r"), f"{name} aggregate r")
    if not math.isclose(recorded, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise ContractError(f"{name} aggregate relative norm mismatch")
    return recorded


def _validate_cache_evidence(
    evidence: Any, row_artifact: dict[str, str], label: str
) -> str:
    if not isinstance(evidence, dict):
        raise ContractError(f"{label} cache evidence missing")
    pairs = (
        ("artifact_id_before", "artifact_id_after"),
        ("artifact_sha256_before", "artifact_sha256_after"),
        ("prefix_sha256_before", "prefix_sha256_after"),
    )
    for before, after in pairs:
        if (
            not isinstance(evidence.get(before), str)
            or not evidence[before]
            or evidence.get(after) != evidence[before]
        ):
            raise ContractError(f"{label} immutable cache proof failed for {before}")
    expected = {
        "artifact_id_before": row_artifact["artifact_id"],
        "artifact_sha256_before": row_artifact["artifact_sha256"],
        "prefix_sha256_before": row_artifact["prefix_sha256"],
    }
    if any(evidence.get(key) != value for key, value in expected.items()):
        raise ContractError(f"{label} does not use the row-bound cache artifact")
    return evidence["artifact_id_before"]


def _validate_forward_calls(
    trace: dict[str, Any],
    expected_inputs: list[list[int]],
    *,
    initially_cached: bool,
    initial_prefix_tokens: int,
    initial_cache_length: int,
    source_only: bool,
    label: str,
) -> None:
    calls = trace.get("forward_calls")
    if not isinstance(calls, list) or len(calls) != len(expected_inputs):
        raise ContractError(f"{label} forward-call count mismatch")
    if trace.get("initial_cache_length") != initial_cache_length:
        raise ContractError(f"{label} initial cache length mismatch")
    for index, (call, expected_ids) in enumerate(
        zip(calls, expected_inputs, strict=True)
    ):
        if not isinstance(call, dict) or call.get("call_index") != index:
            raise ContractError(f"{label} forward-call order mismatch")
        ids = _token_ids(call.get("input_ids"), f"{label} input_ids")
        if ids != expected_ids or call.get("input_sha256") != token_ids_sha256(ids):
            raise ContractError(f"{label} forward-call input mismatch")
        expected_before = initially_cached if index == 0 else True
        expected_prefix = initial_prefix_tokens if index == 0 else 0
        if (
            call.get("cache_present_before") is not expected_before
            or call.get("cache_present_after") is not True
            or call.get("prefix_tokens_forwarded") != expected_prefix
            or call.get("source_only") is not source_only
        ):
            raise ContractError(f"{label} forward-call cache/source-only mismatch")


def _validate_execution_records(
    row: dict[str, Any],
    instance_ids: list[str],
    fresh_cache_ids: list[str],
    trace_ids: list[str],
    artifact_registry: dict[str, tuple[str, str]],
) -> None:
    executions = row.get("executions")
    expected = {"teacher-original", "teacher-counterfactual", "generation"}
    if not isinstance(executions, dict) or set(executions) != expected:
        raise ContractError("row must contain exactly three keyed execution records")
    arm = row["arm"]
    cached_arms = {"split_native", "mapped", "source_zero", "zero_target"}
    initially_cached = arm in cached_arms
    row_artifact_value = row.get("row_cache_artifact")
    row_artifact: dict[str, str] | None = None
    if initially_cached:
        if not isinstance(row_artifact_value, dict) or set(row_artifact_value) != {
            "artifact_id",
            "artifact_sha256",
            "prefix_sha256",
        }:
            raise ContractError("cached row missing exact row_cache_artifact binding")
        if any(
            not isinstance(value, str) or not value
            for value in row_artifact_value.values()
        ):
            raise ContractError("row_cache_artifact fields must be nonempty strings")
        row_artifact = {
            "artifact_id": row_artifact_value["artifact_id"],
            "artifact_sha256": row_artifact_value["artifact_sha256"],
            "prefix_sha256": row_artifact_value["prefix_sha256"],
        }
        artifact_id = row_artifact["artifact_id"]
        identity = (
            row_artifact["artifact_sha256"],
            row_artifact["prefix_sha256"],
        )
        if artifact_id in artifact_registry:
            if artifact_registry[artifact_id] != identity:
                raise ContractError(
                    "cache artifact ID reused with conflicting content identity"
                )
            raise ContractError("cache artifact ID reused across physical rows")
        artifact_registry[artifact_id] = identity
    elif row_artifact_value is not None:
        raise ContractError("uncached row cannot bind a row_cache_artifact")
    target_geometry = row["geometry"]["target"]
    suffix_ids = row["suffix"]["ids"]
    prefix_ids = target_geometry["prefix_ids"]
    initial_cache_length = (
        target_geometry["prefix_token_count"] if initially_cached else 0
    )
    for role in sorted(expected):
        execution = executions[role]
        if not isinstance(execution, dict):
            raise ContractError("execution record must be an object")
        instance_id = execution.get("instance_id")
        cache_id = execution.get("fresh_cache_id")
        if (
            not isinstance(instance_id, str)
            or not instance_id
            or not isinstance(cache_id, str)
            or not cache_id
        ):
            raise ContractError("execution instance and fresh-cache IDs are required")
        instance_ids.append(instance_id)
        fresh_cache_ids.append(cache_id)
        trace = execution.get("trace")
        if (
            not isinstance(trace, dict)
            or not isinstance(trace.get("trace_id"), str)
            or not trace["trace_id"]
        ):
            raise ContractError("per-call trace missing")
        trace_ids.append(trace["trace_id"])
        if (
            role.startswith("teacher-")
            and execution.get("instance_id")
            != row["teacher_scores"][role.removeprefix("teacher-")]["instance_id"]
        ):
            raise ContractError("teacher execution ID mismatch")
        if (
            role == "generation"
            and execution.get("instance_id") != row["generation"]["instance_id"]
        ):
            raise ContractError("generation execution ID mismatch")
        if arm in ("mapped", "source_zero"):
            required = (
                trace.get("source_only") is True,
                trace.get("cache_present") is True,
                trace.get("prefix_tokens_forwarded") == 0,
                trace.get("used_native_prefix") is False,
                trace.get("generated_native_prefix") is False,
            )
            if not all(required):
                raise ContractError(
                    "mapped/source-zero execution leaked target-native context"
                )
        elif arm == "split_native" and trace.get("cache_present") is not True:
            raise ContractError("split-native execution must use a cache")
        elif arm == "split_native":
            if (
                trace.get("prefix_tokens_forwarded") != 0
                or trace.get("used_native_prefix") is not False
                or trace.get("generated_native_prefix") is not False
            ):
                raise ContractError("split-native scoring trace semantics mismatch")
        elif arm == "full_native":
            if (
                trace.get("cache_present") is not False
                or trace.get("prefix_tokens_forwarded", 0) <= 0
                or trace.get("used_native_prefix") is not True
                or trace.get("generated_native_prefix") is not True
            ):
                raise ContractError("full-native auxiliary semantics mismatch")
        elif arm == "zero_target":
            if (
                trace.get("cache_present") is not True
                or trace.get("prefix_tokens_forwarded") != 0
                or trace.get("used_native_prefix") is not False
                or trace.get("generated_native_prefix") is not False
            ):
                raise ContractError("zero-target auxiliary semantics mismatch")
        elif arm == "no_context":
            if (
                trace.get("cache_present") is not False
                or trace.get("prefix_tokens_forwarded") != 0
                or trace.get("used_native_prefix") is not False
                or trace.get("generated_native_prefix") is not False
            ):
                raise ContractError("no-context auxiliary semantics mismatch")
        if trace.get("cache_present"):
            if row_artifact is None:
                raise ContractError("cache-present execution lacks row artifact")
            _validate_cache_evidence(
                execution.get("cache_evidence"), row_artifact, f"{arm}/{role}"
            )
        if role.startswith("teacher-"):
            teacher = role.removeprefix("teacher-")
            content = row["teacher_scores"][teacher]["content_ids"]
            initial = [*suffix_ids, *content]
            if arm == "full_native":
                initial = [*prefix_ids, *initial]
            expected_inputs = [initial]
        else:
            initial = [*suffix_ids]
            if arm == "full_native":
                initial = [*prefix_ids, *initial]
            content = row["generation"]["content_ids"]
            previous_tokens = (
                content
                if row["generation"]["actual_stop_token_id"] is not None
                else content[:-1]
            )
            expected_inputs = [initial, *[[token] for token in previous_tokens]]
        _validate_forward_calls(
            trace,
            expected_inputs,
            initially_cached=initially_cached,
            initial_prefix_tokens=len(prefix_ids) if arm == "full_native" else 0,
            initial_cache_length=initial_cache_length,
            source_only=arm in ("mapped", "source_zero"),
            label=f"{arm}/{role}",
        )
    prefill = row.get("native_prefill_trace")
    if arm == "split_native":
        if row_artifact is None:
            raise ContractError("split-native row lacks row artifact")
        if not isinstance(prefill, dict):
            raise ContractError(
                "split-native row missing separate native_prefill_trace"
            )
        if (
            not isinstance(prefill.get("trace_id"), str)
            or not prefill["trace_id"]
            or prefill.get("cache_present") is not False
            or prefill.get("prefix_tokens_forwarded") != len(prefix_ids)
            or prefill.get("used_native_prefix") is not True
            or prefill.get("generated_native_prefix") is not True
            or prefill.get("produced_artifact") != row_artifact
        ):
            raise ContractError("native prefill trace/artifact binding mismatch")
        trace_ids.append(prefill["trace_id"])
        _validate_forward_calls(
            prefill,
            [prefix_ids],
            initially_cached=False,
            initial_prefix_tokens=len(prefix_ids),
            initial_cache_length=0,
            source_only=False,
            label="split_native/native_prefill",
        )
    elif prefill is not None:
        raise ContractError("native_prefill_trace is only valid for split-native")


def _validate_gold(
    score: Any,
    expected_content: list[int],
    runtime: dict[str, Any],
    positive_tolerance: float,
    label: str,
) -> None:
    if not isinstance(score, dict):
        raise ContractError(f"{label} missing")
    content = _token_ids(score.get("content_ids"), f"{label}.content_ids")
    ids = _token_ids(score.get("ids"), f"{label}.ids")
    eos = runtime["primary_eos_id"]
    if (
        content != expected_content
        or ids != expected_content + [eos]
        or ids.count(eos) != 1
        or any(token in runtime["generation_stop_ids"] for token in content)
    ):
        raise ContractError(f"{label} must match bound gold plus exactly primary EOS")
    _validate_vocab(ids, runtime["vocab_size"], label)
    if (
        score.get("content_count") != len(content)
        or score.get("total_count") != len(ids)
        or score.get("ids_sha256") != token_ids_sha256(ids)
    ):
        raise ContractError(f"{label} counts or token hash mismatch")
    total = _finite(score.get("sum_logp"), f"{label}.sum_logp")
    mean = _finite(score.get("mean_logp"), f"{label}.mean_logp")
    per_token = score.get("token_logps")
    if not isinstance(per_token, list) or len(per_token) != len(ids):
        raise ContractError(f"{label} token log probabilities missing")
    values = [_finite(value, f"{label}.token_logps") for value in per_token]
    if (
        any(value > positive_tolerance for value in values)
        or total > positive_tolerance
        or mean > positive_tolerance
    ):
        raise ContractError(f"{label} log probability is positive")
    if not math.isclose(
        total, math.fsum(values), rel_tol=1e-12, abs_tol=1e-12
    ) or not math.isclose(mean, total / len(ids), rel_tol=1e-12, abs_tol=1e-12):
        raise ContractError(f"{label} log probability reduction mismatch")
    if not isinstance(score.get("instance_id"), str) or not score["instance_id"]:
        raise ContractError(f"{label} instance ID missing")


def _validate_generation(
    generation: Any, expected_content: list[int], runtime: dict[str, Any], label: str
) -> tuple[bool, bool]:
    if not isinstance(generation, dict):
        raise ContractError(f"{label} missing")
    content = _token_ids(generation.get("content_ids"), f"{label}.content_ids")
    _validate_vocab(content, runtime["vocab_size"], label)
    if any(token in runtime["generation_stop_ids"] for token in content):
        raise ContractError(f"{label} content contains a native halting token")
    if generation.get("content_sha256") != token_ids_sha256(content):
        raise ContractError(f"{label} content hash mismatch")
    stop = generation.get("actual_stop_token_id")
    if stop is not None and (
        isinstance(stop, bool)
        or not isinstance(stop, int)
        or stop not in runtime["generation_stop_ids"]
    ):
        raise ContractError(f"{label} invalid actual stop token")
    if stop is None and not content:
        raise ContractError(f"{label} empty capped generation is impossible")
    exact = content == expected_content
    eos = stop in runtime["accepted_stop_ids"]
    if stop == runtime["pad_token_id"] and eos:
        raise ContractError(f"{label} pad token cannot count as EOS")
    if (
        generation.get("recorded_exact") is not exact
        or generation.get("recorded_eos") is not eos
    ):
        raise ContractError(f"{label} recorded generation flags disagree with tokens")
    return exact, eos


def _key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return row["inventory"], row["case_id"], row["arm"], row["variant"]


def _expected_key(item: dict[str, str]) -> tuple[str, str, str, str]:
    return item["inventory"], item["case_id"], item["arm"], item["variant"]


def validate_rows(
    protocol: dict[str, Any],
    selection: dict[str, Any],
    tokenization: dict[str, Any],
    rows: list[dict[str, Any]],
) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    expected = {
        _expected_key(item)
        for name in ("primary", "auxiliary")
        for item in protocol["inventory"][name]
    }
    keys = [_key(row) for row in rows]
    duplicates = [key for key, count in Counter(keys).items() if count > 1]
    if duplicates:
        raise ContractError(f"duplicate measurement rows: {duplicates[:3]!r}")
    if set(keys) != expected:
        raise ContractError(
            f"measurement inventory mismatch: missing={sorted(expected - set(keys))[:3]!r}, extra={sorted(set(keys) - expected)[:3]!r}"
        )
    by_key = dict(zip(keys, rows, strict=True))
    selected = {case["id"]: case for case in selection["cases"]}
    token_cases = _token_cases(tokenization)
    runtime = protocol["runtime"]
    instance_ids: list[str] = []
    fresh_cache_ids: list[str] = []
    trace_ids: list[str] = []
    artifact_registry: dict[str, tuple[str, str]] = {}
    for key, row in by_key.items():
        inventory, case_id, arm, variant = key
        if (
            row.get("schema") != ROW_SCHEMA
            or row.get("category") != selected[case_id]["category"]
        ):
            raise ContractError(f"row schema/category mismatch for {key!r}")
        token_case = token_cases[case_id]
        expected_suffix = (
            token_case["no_context_suffix"]
            if arm == "no_context"
            else token_case["suffix"]
        )
        if row.get("suffix") != expected_suffix:
            raise ContractError(
                f"row suffix differs from tokenization binding for {key!r}"
            )
        if row.get("geometry") != token_case["geometry"][variant]:
            raise ContractError(
                f"row geometry differs from tokenization binding for {key!r}"
            )
        for side in ("source", "target"):
            _validate_geometry(row["geometry"][side], f"{key!r} {side} geometry", side)
        scores = row.get("teacher_scores")
        if not isinstance(scores, dict) or set(scores) != set(VARIANTS):
            raise ContractError("row must have exactly two teacher scores")
        for teacher in VARIANTS:
            expected_gold = token_case["gold"][teacher]["content_ids"]
            _validate_gold(
                scores[teacher],
                expected_gold,
                runtime,
                float(protocol["thresholds"]["logp_positive_tolerance"]),
                f"{key!r}/{teacher}",
            )
        expected_generation = token_case["gold"][variant]["content_ids"]
        exact, eos = _validate_generation(
            row.get("generation"), expected_generation, runtime, f"{key!r}/generation"
        )
        row["_derived_generation"] = {
            "exact": exact,
            "eos": eos,
            "exact_eos": exact and eos,
        }
        _validate_execution_records(
            row, instance_ids, fresh_cache_ids, trace_ids, artifact_registry
        )
        if inventory == "primary":
            norms = row.get("perturbation_norms")
            if not isinstance(norms, dict) or set(norms) != set(NORM_SPECS):
                raise ContractError(f"{key!r} missing independent norm blocks")
            row["_derived_norms"] = {
                name: _validate_norm_block(
                    norms[name],
                    name,
                    float(protocol["thresholds"]["norm_triangle_relative_tolerance"]),
                    float(protocol["thresholds"]["norm_denominator_floor"]),
                )
                for name in NORM_SPECS
            }
        if arm == "source_zero":
            evidence = row.get("source_zero_intervention")
            if (
                not isinstance(evidence, dict)
                or evidence.get("applied") is not True
                or evidence.get("accumulation_dtype") != "float32"
                or _finite(evidence.get("post_zero_frobenius_norm"), "source-zero norm")
                != 0.0
            ):
                raise ContractError(
                    "source-zero row lacks exact-zero intervention evidence"
                )
        elif row.get("source_zero_intervention") is not None:
            raise ContractError("source-zero evidence attached to another arm")
        if arm == "zero_target":
            evidence = row.get("zero_target_intervention")
            if (
                not isinstance(evidence, dict)
                or evidence.get("applied") is not True
                or _finite(evidence.get("post_zero_frobenius_norm"), "zero-target norm")
                != 0.0
            ):
                raise ContractError("zero-target auxiliary lacks exact-zero evidence")
        elif row.get("zero_target_intervention") is not None:
            raise ContractError("zero-target evidence attached to another arm")
    if len(instance_ids) != len(set(instance_ids)):
        raise ContractError("physical execution instance IDs were reused")
    if len(fresh_cache_ids) != len(set(fresh_cache_ids)):
        raise ContractError("fresh cache IDs were reused")
    if len(trace_ids) != len(set(trace_ids)):
        raise ContractError("per-call trace IDs were reused")
    if (set(instance_ids) | set(fresh_cache_ids)) & set(artifact_registry):
        raise ContractError("physical identity reused as immutable artifact identity")
    for case_id in selected:
        primary = [
            by_key[("primary", case_id, arm, variant)]
            for arm in PRIMARY_ARMS
            for variant in VARIANTS
        ]
        if len({canonical_sha256(row["perturbation_norms"]) for row in primary}) != 1:
            raise ContractError(f"primary norm evidence disagrees for {case_id}")
        for variant in VARIANTS:
            variant_rows = [
                by_key[("primary", case_id, arm, variant)] for arm in PRIMARY_ARMS
            ]
            if len({canonical_sha256(row["geometry"]) for row in variant_rows}) != 1:
                raise ContractError(
                    f"primary geometry changed within {variant} for {case_id}"
                )
        original = token_cases[case_id]["geometry"]["original"]
        counterfactual = token_cases[case_id]["geometry"]["counterfactual"]
        for side in ("source", "target"):
            for field in (
                "cache_shape",
                "prefix_token_count",
                "dtype",
                "token_positions",
            ):
                if original[side][field] != counterfactual[side][field]:
                    raise ContractError(
                        f"counterfactual changed {side} {field} for {case_id}"
                    )
    return by_key


def _preference(row: dict[str, Any]) -> float:
    return float(row["teacher_scores"]["original"]["mean_logp"]) - float(
        row["teacher_scores"]["counterfactual"]["mean_logp"]
    )


def _r_label(value: float, thresholds: dict[str, float]) -> str:
    if value >= thresholds["r_aligned_min"]:
        return "aligned"
    if value <= thresholds["r_reversed_max"]:
        return "reversed"
    if abs(value) <= thresholds["r_weak_abs_max"]:
        return "weak"
    return "intermediate"


def _e_label(value: float, thresholds: dict[str, float]) -> str:
    if value <= thresholds["e_attenuated_max"]:
        return "attenuated"
    if value >= thresholds["e_retained_min"]:
        return "retained"
    return "intermediate"


def _rate(rows: Iterable[dict[str, Any]], field: str) -> float:
    values = [bool(row["_derived_generation"][field]) for row in rows]
    return sum(values) / len(values)


def score_rows(
    protocol: dict[str, Any],
    selection: dict[str, Any],
    tokenization: dict[str, Any],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    by_key = validate_rows(protocol, selection, tokenization, rows)
    thresholds = {key: float(value) for key, value in protocol["thresholds"].items()}
    cases = {case["id"]: case for case in selection["cases"]}
    results = []
    eligible = []
    for case_id, case in cases.items():
        d = {
            arm: {
                variant: _preference(by_key[("primary", case_id, arm, variant)])
                for variant in VARIANTS
            }
            for arm in PRIMARY_ARMS
        }
        s_native = d["split_native"]["original"] - d["split_native"]["counterfactual"]
        s_mapped = d["mapped"]["original"] - d["mapped"]["counterfactual"]
        s_zero = d["source_zero"]["original"] - d["source_zero"]["counterfactual"]
        norms = by_key[("primary", case_id, "mapped", "original")]["_derived_norms"]
        native_rows = [
            by_key[("primary", case_id, "split_native", variant)]
            for variant in VARIANTS
        ]
        full_native_rows = [
            by_key[("auxiliary", case_id, "full_native", variant)]
            for variant in VARIANTS
        ]
        parity_logp_differences = []
        parity_preference_differences = []
        generation_matches = []
        for native_row, full_row in zip(native_rows, full_native_rows, strict=True):
            for teacher in VARIANTS:
                native_logps = native_row["teacher_scores"][teacher]["token_logps"]
                full_logps = full_row["teacher_scores"][teacher]["token_logps"]
                if len(native_logps) != len(full_logps):
                    raise ContractError("split/full-native teacher token counts differ")
                parity_logp_differences.extend(
                    abs(float(left) - float(right))
                    for left, right in zip(native_logps, full_logps, strict=True)
                )
            parity_preference_differences.append(
                abs(_preference(native_row) - _preference(full_row))
            )
            generation_matches.append(
                native_row["generation"]["content_ids"]
                == full_row["generation"]["content_ids"]
                and native_row["generation"]["actual_stop_token_id"]
                == full_row["generation"]["actual_stop_token_id"]
                and native_row["_derived_generation"]["eos"]
                == full_row["_derived_generation"]["eos"]
            )
        parity_max_logp = max(parity_logp_differences, default=0.0)
        parity_max_d = max(parity_preference_differences, default=0.0)
        parity_valid = (
            parity_max_logp <= thresholds["native_parity_token_logp_max_abs"]
            and parity_max_d <= thresholds["native_parity_preference_delta_max"]
            and all(generation_matches)
        )
        parity_reasons = []
        if parity_max_logp > thresholds["native_parity_token_logp_max_abs"]:
            parity_reasons.append("teacher-token-logp-delta")
        if parity_max_d > thresholds["native_parity_preference_delta_max"]:
            parity_reasons.append("preference-D-delta")
        if not all(generation_matches):
            parity_reasons.append("generation-content-or-stop-mismatch")
        native_valid = (
            parity_valid
            and all(row["_derived_generation"]["exact_eos"] for row in native_rows)
            and d["split_native"]["original"] >= thresholds["native_original_min"]
            and d["split_native"]["counterfactual"]
            <= thresholds["native_counterfactual_max"]
            and s_native >= thresholds["native_signal_min"]
        )
        norm_eligible = norms["source"] >= thresholds["norm_source_min"]
        item = {
            "case_id": case_id,
            "category": case["category"],
            "D": d,
            "S_native": s_native,
            "S_mapped": s_mapped,
            "S_zero": s_zero,
            "S_star": s_mapped - s_zero,
            "native_valid": native_valid,
            "native_full_parity": {
                "valid": parity_valid,
                "max_token_logp_abs": parity_max_logp,
                "max_preference_D_delta": parity_max_d,
                "generation_match": all(generation_matches),
                "reasons": parity_reasons,
            },
            "norm_eligible": norm_eligible,
            "exclusions": [],
            "R": None,
            "R_label": None,
            "E": None,
            "E_label": None,
        }
        if not native_valid:
            item["exclusions"].append("native-invalid")
        if not parity_valid:
            item["exclusions"].append("native-full-parity-failed")
        if not norm_eligible:
            item["exclusions"].append("source-perturbation-below-threshold")
        if native_valid and norm_eligible:
            ratio = (s_mapped - s_zero) / s_native
            effect = max(0.0, norms["mapped"] - norms["zero"]) / max(
                norms["source"], 1e-12
            )
            item.update(
                R=ratio,
                R_label=_r_label(ratio, thresholds),
                E=effect,
                E_label=_e_label(effect, thresholds),
            )
            eligible.append(item)
        results.append(item)
    category_counts = Counter(item["category"] for item in eligible)
    sufficient = len(eligible) >= thresholds["minimum_eligible_total"] and all(
        category_counts[category] >= thresholds["minimum_eligible_per_category"]
        for category in CATEGORIES
    )
    category_median_r = {
        category: statistics.median(
            item["R"] for item in eligible if item["category"] == category
        )
        if category_counts[category]
        else None
        for category in CATEGORIES
    }
    category_median_e = {
        category: statistics.median(
            item["E"] for item in eligible if item["category"] == category
        )
        if category_counts[category]
        else None
        for category in CATEGORIES
    }
    aggregate = {
        "sufficient": sufficient,
        "eligible_total": len(eligible),
        "eligible_by_category": {
            category: category_counts[category] for category in CATEGORIES
        },
        "excluded_total": len(results) - len(eligible),
        "exclusion_counts": dict(
            Counter(reason for item in results for reason in item["exclusions"])
        ),
        "median_R": statistics.median(item["R"] for item in eligible)
        if eligible
        else None,
        "median_E": statistics.median(item["E"] for item in eligible)
        if eligible
        else None,
        "category_median_R": category_median_r,
        "category_median_E": category_median_e,
        "R_label_fractions": {},
        "E_label_fractions": {},
        "classification": "ambiguous-insufficient" if not sufficient else "ambiguous",
        "conditional_signal_generation_mismatch": False,
        "native_full_parity_failures": sum(
            not item["native_full_parity"]["valid"] for item in results
        ),
        "native_full_parity_max_token_logp_abs": max(
            item["native_full_parity"]["max_token_logp_abs"] for item in results
        ),
        "native_full_parity_max_preference_D_delta": max(
            item["native_full_parity"]["max_preference_D_delta"] for item in results
        ),
    }
    if eligible:
        for label in ("aligned", "weak", "reversed", "intermediate"):
            aggregate["R_label_fractions"][label] = sum(
                item["R_label"] == label for item in eligible
            ) / len(eligible)
        for label in ("attenuated", "retained", "intermediate"):
            aggregate["E_label_fractions"][label] = sum(
                item["E_label"] == label for item in eligible
            ) / len(eligible)
    eligible_ids = {item["case_id"] for item in eligible}
    mapped_eligible = [
        by_key[("primary", case_id, "mapped", variant)]
        for case_id in eligible_ids
        for variant in VARIANTS
    ]
    eligible_generation = {
        "mapped_exact_rate": _rate(mapped_eligible, "exact")
        if mapped_eligible
        else None,
        "mapped_eos_rate": _rate(mapped_eligible, "eos") if mapped_eligible else None,
        "mapped_exact_eos_rate": _rate(mapped_eligible, "exact_eos")
        if mapped_eligible
        else None,
    }
    aggregate["eligible_mapped_generation"] = eligible_generation
    if sufficient:
        med_r = aggregate["median_R"]
        fractions_r = aggregate["R_label_fractions"]
        fractions_e = aggregate["E_label_fractions"]
        non_null_category_r = [
            value for value in category_median_r.values() if value is not None
        ]
        sign_conflict = any(value < 0 for value in non_null_category_r) and any(
            value > 0 for value in non_null_category_r
        )
        if not sign_conflict:
            if (
                med_r >= thresholds["aggregate_aligned_median_min"]
                and fractions_r["aligned"]
                >= thresholds["aggregate_aligned_fraction_min"]
            ):
                aggregate["classification"] = "receiver-visible-aligned"
            elif (
                med_r <= thresholds["aggregate_reversed_median_max"]
                and fractions_r["reversed"]
                >= thresholds["aggregate_reversed_fraction_min"]
            ):
                aggregate["classification"] = "directionally-wrong"
            elif (
                all(
                    abs(value) <= thresholds["aggregate_weak_category_abs_median_max"]
                    for value in non_null_category_r
                )
                and fractions_r["weak"] >= thresholds["aggregate_weak_fraction_min"]
            ):
                if (
                    fractions_e["attenuated"]
                    >= thresholds["aggregate_effect_fraction_min"]
                ):
                    aggregate["classification"] = "weak-attenuation"
                elif (
                    fractions_e["retained"]
                    >= thresholds["aggregate_effect_fraction_min"]
                ):
                    aggregate["classification"] = "weak-retained"
        mapped_exact_eos_rate = eligible_generation["mapped_exact_eos_rate"]
        if (
            aggregate["classification"] == "receiver-visible-aligned"
            and mapped_exact_eos_rate is not None
            and mapped_exact_eos_rate
            < thresholds["generation_mismatch_exact_eos_fraction_max"]
        ):
            aggregate["conditional_signal_generation_mismatch"] = True
            aggregate["classification"] += "+conditional-signal-generation-mismatch"
    generation_rates: dict[str, dict[str, float]] = defaultdict(dict)
    for inventory, arms in (("primary", PRIMARY_ARMS), ("auxiliary", AUXILIARY_ARMS)):
        for arm in arms:
            for variant in VARIANTS:
                subset = [
                    by_key[(inventory, case_id, arm, variant)] for case_id in cases
                ]
                generation_rates[f"{inventory}:{arm}:{variant}"] = {
                    field + "_rate": _rate(subset, field)
                    for field in ("exact", "eos", "exact_eos")
                }
    return {
        "schema": f"{SCHEMA}/report",
        "quality_certified": False,
        "promotion_allowed": False,
        "runtime_implemented": False,
        "protocol_sha256": protocol["protocol_sha256"],
        "aggregate": aggregate,
        "generation_rates": dict(generation_rates),
        "cases": results,
        "interpretation_limits": protocol["interpretation_limits"],
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ContractError(f"row {line_number} is not an object")
            rows.append(value)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument(
        "--selection", type=Path, default=Path(__file__).with_name("selection-v4.json")
    )
    prepare.add_argument(
        "--protocol", type=Path, default=Path(__file__).with_name("protocol-v4.json")
    )
    prepare.add_argument(
        "--tokenization",
        type=Path,
        default=Path(__file__).with_name("tokenization-v1.json"),
    )
    score = subparsers.add_parser("score")
    score.add_argument(
        "--protocol", type=Path, default=Path(__file__).with_name("protocol-v4.json")
    )
    score.add_argument("--rows", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare_protocol(
            args.selection.resolve(),
            args.protocol.resolve(),
            args.tokenization.resolve(),
        )
        return 0
    protocol, selection, tokenization = load_protocol(args.protocol)
    report = score_rows(protocol, selection, tokenization, read_jsonl(args.rows))
    args.output.write_bytes(canonical_bytes(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
